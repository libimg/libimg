use libimg_core::{ChannelLayout, ImgError, ImgResult, ResourceBudget};

#[cfg(feature = "pnm")]
use libimg_core::{
    BitDepth, ColorInfo, DecodeCapabilities, ImageSpec, PixelFormat, SampleType, SeekTier,
};
#[cfg(feature = "pnm")]
use libimg_io::SafeCursor;

#[cfg(feature = "pnm")]
use crate::{DecodedImage, preflight};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PnmKind {
    P1BitmapAscii,
    P2GrayAscii,
    P3RgbAscii,
    P4BitmapBinary,
    P5Gray,
    P6Rgb,
    P7Pam,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PnmHeaderInfo {
    pub kind: PnmKind,
    pub width: u32,
    pub height: u32,
    pub channels: u16,
    pub maxval: u32,
    pub layout: ChannelLayout,
    pub data_offset: usize,
}

pub(crate) fn parse_pnm_header(src: &[u8], budget: &ResourceBudget) -> ImgResult<PnmHeaderInfo> {
    if src.len() < 3 {
        return Err(ImgError::malformed("truncated PNM/PAM header", Some(0)));
    }
    let info = if src.starts_with(b"P1") && src[2].is_ascii_whitespace() {
        parse_pnm_bitmap_header(src, PnmKind::P1BitmapAscii, budget)
    } else if src.starts_with(b"P2") && src[2].is_ascii_whitespace() {
        parse_pnm_plain_header(src, PnmKind::P2GrayAscii, 1, ChannelLayout::Gray, budget)
    } else if src.starts_with(b"P3") && src[2].is_ascii_whitespace() {
        parse_pnm_plain_header(src, PnmKind::P3RgbAscii, 3, ChannelLayout::Rgb, budget)
    } else if src.starts_with(b"P4") && src[2].is_ascii_whitespace() {
        parse_pnm_bitmap_header(src, PnmKind::P4BitmapBinary, budget)
    } else if src.starts_with(b"P5") && src[2].is_ascii_whitespace() {
        parse_pnm_plain_header(src, PnmKind::P5Gray, 1, ChannelLayout::Gray, budget)
    } else if src.starts_with(b"P6") && src[2].is_ascii_whitespace() {
        parse_pnm_plain_header(src, PnmKind::P6Rgb, 3, ChannelLayout::Rgb, budget)
    } else if src.starts_with(b"P7") && src[2].is_ascii_whitespace() {
        parse_pam_header(src, budget)
    } else {
        Err(ImgError::unsupported(
            "expected PNM/PAM magic (P1..=P7)",
            Some(0),
        ))
    }?;
    // Enforce the metadata cap on the final header offset, including the
    // trailing numeric token and separator byte (or PAM `ENDHDR\n`).
    budget.check_metadata_bytes(info.data_offset as u64)?;
    Ok(info)
}

fn parse_pnm_bitmap_header(
    src: &[u8],
    kind: PnmKind,
    budget: &ResourceBudget,
) -> ImgResult<PnmHeaderInfo> {
    let mut pos = 2usize;
    let width = read_pnm_u32_token(src, &mut pos, budget)?;
    let height = read_pnm_u32_token(src, &mut pos, budget)?;
    budget.check_dimensions(width, height)?;
    let Some(&sep) = src.get(pos) else {
        return Err(ImgError::malformed(
            "truncated PBM header after height",
            Some(pos as u64),
        ));
    };
    if !sep.is_ascii_whitespace() {
        return Err(ImgError::malformed(
            "expected whitespace after PBM height",
            Some(pos as u64),
        ));
    }
    pos += 1;

    Ok(PnmHeaderInfo {
        kind,
        width,
        height,
        channels: 1,
        maxval: 1,
        layout: ChannelLayout::Gray,
        data_offset: pos,
    })
}

fn parse_pnm_plain_header(
    src: &[u8],
    kind: PnmKind,
    channels: u16,
    layout: ChannelLayout,
    budget: &ResourceBudget,
) -> ImgResult<PnmHeaderInfo> {
    let mut pos = 2usize;
    let width = read_pnm_u32_token(src, &mut pos, budget)?;
    let height = read_pnm_u32_token(src, &mut pos, budget)?;
    budget.check_dimensions(width, height)?;
    let maxval = read_pnm_u32_token(src, &mut pos, budget)?;
    if maxval == 0 || maxval > 65_535 {
        return Err(ImgError::malformed_bounds(
            "PNM maxval must be in 1..=65535",
            Some(pos as u64),
            65_535,
            u64::from(maxval),
        ));
    }
    // Single whitespace byte separates maxval from raw binary raster samples.
    let Some(&sep) = src.get(pos) else {
        return Err(ImgError::malformed(
            "truncated PNM header after maxval",
            Some(pos as u64),
        ));
    };
    if !sep.is_ascii_whitespace() {
        return Err(ImgError::malformed(
            "expected whitespace after PNM maxval",
            Some(pos as u64),
        ));
    }
    pos += 1;

    Ok(PnmHeaderInfo {
        kind,
        width,
        height,
        channels,
        maxval,
        layout,
        data_offset: pos,
    })
}

fn read_pnm_u32_token(src: &[u8], pos: &mut usize, budget: &ResourceBudget) -> ImgResult<u32> {
    let header_cap = usize::try_from(budget.max_metadata_bytes.min(64 * 1024)).unwrap_or(64 * 1024);
    while *pos < src.len() {
        if *pos > header_cap {
            return Err(ImgError::budget_exceeded_at(
                libimg_core::BudgetKind::MetadataBytes,
                budget.max_metadata_bytes,
                *pos as u64,
                *pos as u64,
                "PNM header exceeded metadata limit",
            ));
        }
        let b = src[*pos];
        if b.is_ascii_whitespace() {
            *pos += 1;
        } else if b == b'#' {
            while *pos < src.len() && src[*pos] != b'\n' && src[*pos] != b'\r' {
                if *pos >= header_cap {
                    return Err(ImgError::budget_exceeded_at(
                        libimg_core::BudgetKind::MetadataBytes,
                        budget.max_metadata_bytes,
                        *pos as u64,
                        *pos as u64,
                        "PNM header comment exceeded metadata limit",
                    ));
                }
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < src.len() && src[*pos].is_ascii_digit() {
        *pos += 1;
        if *pos - start > 16 {
            return Err(ImgError::malformed(
                "oversized PNM numeric token",
                Some(start as u64),
            ));
        }
    }
    if start == *pos {
        return Err(ImgError::malformed(
            "expected numeric token in PNM header",
            Some(*pos as u64),
        ));
    }
    let s = std::str::from_utf8(&src[start..*pos])
        .map_err(|_| ImgError::malformed("invalid UTF-8 in PNM header", Some(start as u64)))?;
    s.parse::<u32>()
        .map_err(|_| ImgError::malformed("invalid integer in PNM header", Some(start as u64)))
}

fn parse_pam_header(src: &[u8], budget: &ResourceBudget) -> ImgResult<PnmHeaderInfo> {
    let mut pos = 2usize;
    if src.get(pos) == Some(&b'\r') {
        pos += 1;
    }
    if src.get(pos) != Some(&b'\n') {
        return Err(ImgError::malformed(
            "PAM P7 magic must be followed by newline",
            Some(2),
        ));
    }
    pos += 1;

    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<u16> = None;
    let mut maxval: Option<u32> = None;
    let mut tupltype: Option<String> = None;
    let mut saw_endhdr = false;
    let header_cap = usize::try_from(budget.max_metadata_bytes.min(64 * 1024)).unwrap_or(64 * 1024);

    while pos < src.len() {
        if pos > header_cap {
            return Err(ImgError::budget_exceeded_at(
                libimg_core::BudgetKind::MetadataBytes,
                budget.max_metadata_bytes,
                pos as u64,
                pos as u64,
                "PAM header exceeded metadata limit",
            ));
        }
        let line_start = pos;
        let search_end = src.len().min(header_cap.saturating_add(1));
        let Some(nl_rel) = src[pos..search_end].iter().position(|&b| b == b'\n') else {
            if search_end < src.len() {
                return Err(ImgError::budget_exceeded_at(
                    libimg_core::BudgetKind::MetadataBytes,
                    budget.max_metadata_bytes,
                    search_end as u64,
                    search_end as u64,
                    "PAM header line exceeded metadata limit",
                ));
            }
            return Err(ImgError::malformed(
                "unterminated PAM header",
                Some(pos as u64),
            ));
        };
        let line_end = pos + nl_rel;
        pos = line_end + 1;

        let line_bytes = &src[line_start..line_end];
        let line_str = std::str::from_utf8(line_bytes)
            .map_err(|_| ImgError::malformed("non-UTF-8 PAM header line", Some(line_start as u64)))?
            .trim();
        if line_str.is_empty() || line_str.starts_with('#') {
            continue;
        }
        if line_str == "ENDHDR" {
            saw_endhdr = true;
            break;
        }
        let mut parts = line_str.splitn(2, char::is_whitespace);
        let key = parts.next().unwrap_or("");
        let val = parts.next().unwrap_or("").trim();
        match key {
            "WIDTH" => {
                width = Some(val.parse::<u32>().map_err(|_| {
                    ImgError::malformed("invalid PAM WIDTH", Some(line_start as u64))
                })?);
            }
            "HEIGHT" => {
                height = Some(val.parse::<u32>().map_err(|_| {
                    ImgError::malformed("invalid PAM HEIGHT", Some(line_start as u64))
                })?);
            }
            "DEPTH" => {
                depth = Some(val.parse::<u16>().map_err(|_| {
                    ImgError::malformed("invalid PAM DEPTH", Some(line_start as u64))
                })?);
            }
            "MAXVAL" => {
                maxval = Some(val.parse::<u32>().map_err(|_| {
                    ImgError::malformed("invalid PAM MAXVAL", Some(line_start as u64))
                })?);
            }
            "TUPLTYPE" => {
                tupltype = Some(val.to_owned());
            }
            _ => {
                return Err(ImgError::malformed(
                    format!("unknown PAM header directive '{key}'"),
                    Some(line_start as u64),
                ));
            }
        }
    }

    if !saw_endhdr {
        return Err(ImgError::malformed(
            "PAM header missing ENDHDR",
            Some(pos as u64),
        ));
    }
    let (Some(w), Some(h), Some(d), Some(mv)) = (width, height, depth, maxval) else {
        return Err(ImgError::malformed(
            "PAM header missing required WIDTH/HEIGHT/DEPTH/MAXVAL",
            Some(pos as u64),
        ));
    };
    budget.check_dimensions(w, h)?;
    if d == 0 {
        return Err(ImgError::malformed(
            "PAM DEPTH must be >= 1",
            Some(pos as u64),
        ));
    }
    if mv == 0 || mv > 65_535 {
        return Err(ImgError::malformed_bounds(
            "PAM MAXVAL must be in 1..=65535",
            Some(pos as u64),
            65_535,
            u64::from(mv),
        ));
    }

    let layout = match (tupltype.as_deref(), d) {
        (Some("GRAYSCALE" | "BLACKANDWHITE"), 1) | (None, 1) => ChannelLayout::Gray,
        (Some("GRAYSCALE_ALPHA"), 2) | (None, 2) => ChannelLayout::GrayAlpha,
        (Some("RGB"), 3) | (None, 3) => ChannelLayout::Rgb,
        (Some("RGB_ALPHA"), 4) | (None, 4) => ChannelLayout::Rgba,
        (_, n) => ChannelLayout::custom(n)?,
    };

    Ok(PnmHeaderInfo {
        kind: PnmKind::P7Pam,
        width: w,
        height: h,
        channels: d,
        maxval: mv,
        layout,
        data_offset: pos,
    })
}

#[cfg(feature = "pnm")]
mod codec_impl {
    use super::*;

    /// Decode a `PNM` (`P1`..=`P6`) or `PAM` (`P7`) byte slice under `budget`.
    pub fn decode_pnm(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
        let _report = preflight::check_container_preflight(src, budget)?;
        decode_pnm_preflighted(src, budget)
    }

    pub(crate) fn decode_pnm_preflighted(
        src: &[u8],
        budget: &ResourceBudget,
    ) -> ImgResult<DecodedImage> {
        let info = parse_pnm_header(src, budget)?;
        let is_u16 = info.maxval > 255;
        let sample_type = if is_u16 {
            SampleType::U16
        } else {
            SampleType::U8
        };
        let bit_depth = if is_u16 { BitDepth::B16 } else { BitDepth::B8 };
        let format = PixelFormat::new(info.layout, sample_type, bit_depth, false)?;

        let mut spec = ImageSpec::new(info.width, info.height, format)?;
        spec.color = ColorInfo::srgb();
        budget.check_spec(&spec)?;

        let expected_bytes = spec.buffer_bytes()?;
        let data = match info.kind {
            PnmKind::P1BitmapAscii => decode_p1_ascii(src, &info, expected_bytes)?,
            PnmKind::P4BitmapBinary => decode_p4_binary(src, &info, expected_bytes)?,
            PnmKind::P2GrayAscii | PnmKind::P3RgbAscii => {
                decode_ascii_samples(src, &info, is_u16, expected_bytes)?
            }
            PnmKind::P5Gray | PnmKind::P6Rgb | PnmKind::P7Pam => {
                let mut cur = SafeCursor::new(src);
                cur.seek(info.data_offset)?;
                let raw_payload = cur.read_bytes(expected_bytes)?;
                if is_u16 {
                    let mut out = Vec::with_capacity(expected_bytes);
                    for pair in raw_payload.as_chunks::<2>().0 {
                        let raw_val = u16::from_be_bytes([pair[0], pair[1]]);
                        let scaled = scale_pnm_u16(raw_val, info.maxval);
                        out.extend_from_slice(&scaled.to_ne_bytes());
                    }
                    out
                } else if info.maxval == 255 {
                    raw_payload.to_vec()
                } else {
                    raw_payload
                        .iter()
                        .map(|&b| scale_pnm_u8(u32::from(b), info.maxval))
                        .collect()
                }
            }
        };

        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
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

    #[inline]
    pub(crate) fn scale_pnm_u8(raw: u32, maxval: u32) -> u8 {
        if maxval == 255 {
            raw as u8
        } else {
            ((raw * 255 + maxval / 2) / maxval).min(255) as u8
        }
    }

    #[inline]
    pub(crate) fn scale_pnm_u16(raw: u16, maxval: u32) -> u16 {
        if maxval == 65_535 {
            raw
        } else {
            ((u32::from(raw) * 65_535 + maxval / 2) / maxval).min(65_535) as u16
        }
    }

    fn skip_pnm_ws_and_comments(src: &[u8], pos: &mut usize) {
        while *pos < src.len() {
            let b = src[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
            } else if b == b'#' {
                while *pos < src.len() && src[*pos] != b'\n' && src[*pos] != b'\r' {
                    *pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn decode_p1_ascii(
        src: &[u8],
        info: &PnmHeaderInfo,
        expected_bytes: usize,
    ) -> ImgResult<Vec<u8>> {
        let mut out = Vec::with_capacity(expected_bytes);
        let mut pos = info.data_offset;
        for _ in 0..expected_bytes {
            skip_pnm_ws_and_comments(src, &mut pos);
            let Some(&b) = src.get(pos) else {
                return Err(ImgError::malformed_bounds(
                    "truncated P1 PBM ASCII raster",
                    Some(pos as u64),
                    expected_bytes as u64,
                    out.len() as u64,
                ));
            };
            let pixel = match b {
                b'0' => 255u8,
                b'1' => 0u8,
                _ => {
                    return Err(ImgError::malformed(
                        format!("unexpected byte 0x{b:02X} in P1 PBM ASCII raster"),
                        Some(pos as u64),
                    ));
                }
            };
            pos += 1;
            out.push(pixel);
        }
        Ok(out)
    }

    fn decode_p4_binary(
        src: &[u8],
        info: &PnmHeaderInfo,
        expected_bytes: usize,
    ) -> ImgResult<Vec<u8>> {
        let w = info.width as usize;
        let h = info.height as usize;
        let row_wire_bytes = w.div_ceil(8);
        let total_wire_bytes = row_wire_bytes.checked_mul(h).ok_or_else(|| {
            ImgError::overflow("p4_wire_bytes", Some(row_wire_bytes as u64), Some(h as u64))
        })?;

        let mut cur = SafeCursor::new(src);
        cur.seek(info.data_offset)?;
        let raw_payload = cur.read_bytes(total_wire_bytes)?;

        let mut out = Vec::with_capacity(expected_bytes);
        for y in 0..h {
            let row = &raw_payload[y * row_wire_bytes..(y + 1) * row_wire_bytes];
            for x in 0..w {
                let bit = (row[x >> 3] >> (7 - (x & 7))) & 1;
                out.push(if bit == 1 { 0 } else { 255 });
            }
        }
        Ok(out)
    }

    fn decode_ascii_samples(
        src: &[u8],
        info: &PnmHeaderInfo,
        is_u16: bool,
        expected_bytes: usize,
    ) -> ImgResult<Vec<u8>> {
        let sample_count = (info.width as usize)
            .checked_mul(info.height as usize)
            .and_then(|px| px.checked_mul(usize::from(info.channels)))
            .ok_or_else(|| ImgError::overflow("pnm_ascii_samples", None, None))?;

        let mut out = Vec::with_capacity(expected_bytes);
        let mut pos = info.data_offset;
        for idx in 0..sample_count {
            skip_pnm_ws_and_comments(src, &mut pos);
            let start = pos;
            let mut val: u32 = 0;
            while pos < src.len() && src[pos].is_ascii_digit() {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u32::from(src[pos] - b'0')))
                    .ok_or_else(|| {
                        ImgError::malformed("overflow in PNM ASCII sample", Some(start as u64))
                    })?;
                pos += 1;
            }
            if pos == start {
                if pos >= src.len() {
                    return Err(ImgError::malformed_bounds(
                        "truncated PNM ASCII raster",
                        Some(pos as u64),
                        sample_count as u64,
                        idx as u64,
                    ));
                }
                return Err(ImgError::malformed(
                    format!("unexpected byte 0x{:02X} in PNM ASCII raster", src[pos]),
                    Some(pos as u64),
                ));
            }
            if val > info.maxval {
                return Err(ImgError::malformed_bounds(
                    "PNM ASCII sample exceeds maxval",
                    Some(start as u64),
                    u64::from(info.maxval),
                    u64::from(val),
                ));
            }
            if is_u16 {
                let scaled = scale_pnm_u16(val as u16, info.maxval);
                out.extend_from_slice(&scaled.to_ne_bytes());
            } else {
                out.push(scale_pnm_u8(val, info.maxval));
            }
        }
        Ok(out)
    }

    /// Encode `spec` + `data` as binary `PNM` (`P5` for Gray, `P6` for RGB) or `PAM` (`P7` for alpha/custom).
    pub fn encode_pnm(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
        match spec.format.layout {
            ChannelLayout::Gray | ChannelLayout::Rgb if !spec.format.sample_type.is_float() => {
                encode_pnm_inner(spec, data, false)
            }
            _ => encode_pam(spec, data),
        }
    }

    /// Encode `spec` + `data` explicitly as `PAM` (`P7`).
    pub fn encode_pam(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
        encode_pnm_inner(spec, data, true)
    }

    fn encode_pnm_inner(spec: &ImageSpec, data: &[u8], force_pam: bool) -> ImgResult<Vec<u8>> {
        spec.format.validate()?;
        if spec.format.is_planar {
            return Err(ImgError::unsupported(
                "PNM/PAM encoder requires interleaved pixel data",
                None,
            ));
        }
        if spec.format.sample_type.is_float() {
            return Err(ImgError::unsupported(
                "PNM/PAM only supports U8 and U16 sample types",
                None,
            ));
        }
        let expected = spec.buffer_bytes()?;
        if data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "PNM/PAM encode buffer length mismatch",
                None,
                expected as u64,
                data.len() as u64,
            ));
        }

        let maxval = match spec.format.sample_type {
            SampleType::U8 => 255u32,
            SampleType::U16 => 65_535u32,
            _ => unreachable!(),
        };
        let channels = spec.format.channel_count();

        let header = if !force_pam
            && matches!(spec.format.layout, ChannelLayout::Gray | ChannelLayout::Rgb)
        {
            let magic = match spec.format.layout {
                ChannelLayout::Gray => "P5",
                ChannelLayout::Rgb => "P6",
                _ => unreachable!(),
            };
            format!("{magic}\n{} {}\n{maxval}\n", spec.width, spec.height)
        } else {
            let tupltype = match spec.format.layout {
                ChannelLayout::Gray => "GRAYSCALE",
                ChannelLayout::GrayAlpha => "GRAYSCALE_ALPHA",
                ChannelLayout::Rgb => "RGB",
                ChannelLayout::Rgba => "RGB_ALPHA",
                _ => "CUSTOM",
            };
            format!(
                "P7\nWIDTH {}\nHEIGHT {}\nDEPTH {channels}\nMAXVAL {maxval}\nTUPLTYPE {tupltype}\nENDHDR\n",
                spec.width, spec.height
            )
        };

        let mut out = Vec::with_capacity(header.len() + expected);
        out.extend_from_slice(header.as_bytes());
        if spec.format.sample_type == SampleType::U16 {
            for pair in data.as_chunks::<2>().0 {
                let val = u16::from_ne_bytes([pair[0], pair[1]]);
                out.extend_from_slice(&val.to_be_bytes());
            }
        } else {
            out.extend_from_slice(data);
        }
        Ok(out)
    }
}

#[cfg(feature = "pnm")]
pub use codec_impl::{decode_pnm, encode_pam, encode_pnm};
#[cfg(feature = "pnm")]
pub(crate) use codec_impl::{decode_pnm_preflighted, scale_pnm_u8, scale_pnm_u16};
