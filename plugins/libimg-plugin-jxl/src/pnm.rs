// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded, lossless binary Netpbm (`P7` PAM, `P6` PPM, `P5` PGM) exchange for `djxl`/`cjxl`.
//!
//! Netpbm stores 16-bit samples (`MAXVAL > 255`) in big-endian byte order, whereas `LIPC` v1
//! transports little-endian samples. `MAXVAL == 255` (`U8`) and `MAXVAL == 65535` (`U16`) are
//! exact bit-for-bit identities; intermediate `MAXVAL` values (for example 10-bit `1023` or
//! 12-bit `4095` emitted by `djxl`) are bounds-checked and scaled linearly into `U8`/`U16`.

use std::io::{ErrorKind, Read, Write};
use std::time::Instant;

use crate::{
    IMAGE_HEADER_LEN, PluginError, READ_CHUNK, WireBudget, check_deadline, ensure_eof,
    read_exact_into_incremental,
};

/// Hard cap on a PAM/PPM/PGM header before pixel data begins.
pub const MAX_PNM_HEADER_BYTES: usize = 4096;

/// `LIPC` v1 pixel layout tags supported by PAM/PPM/PGM exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterLayout {
    Gray,
    GrayAlpha,
    Rgb,
    Rgba,
}

impl RasterLayout {
    pub fn from_wire(tag: u8) -> Result<Self, PluginError> {
        match tag {
            0 => Ok(Self::Gray),
            1 => Ok(Self::GrayAlpha),
            2 => Ok(Self::Rgb),
            3 => Ok(Self::Rgba),
            other => Err(PluginError::unsupported(format!(
                "JXL plugin does not support LIPC channel layout {other}"
            ))),
        }
    }

    pub const fn wire_tag(self) -> u8 {
        match self {
            Self::Gray => 0,
            Self::GrayAlpha => 1,
            Self::Rgb => 2,
            Self::Rgba => 3,
        }
    }

    pub const fn channels(self) -> u64 {
        match self {
            Self::Gray => 1,
            Self::GrayAlpha => 2,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    /// `LIPC` v1 alpha mode (`0 = Straight`, `2 = Opaque`).
    pub const fn default_alpha_wire(self) -> u8 {
        match self {
            Self::Gray | Self::Rgb => 2,
            Self::GrayAlpha | Self::Rgba => 0,
        }
    }

    /// Canonical filename inside the plugin's private temp directory for `cjxl` input.
    pub const fn encode_filename(self) -> &'static str {
        match self {
            Self::Gray => "input.pgm",
            Self::Rgb => "input.ppm",
            Self::GrayAlpha | Self::Rgba => "input.pam",
        }
    }
}

/// `LIPC` v1 integer sample widths supported by PAM/PPM/PGM exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterSample {
    U8,
    U16,
}

impl RasterSample {
    pub fn from_wire(tag: u8, bit_depth: u8) -> Result<Self, PluginError> {
        let sample = match tag {
            0 => Self::U8,
            1 => Self::U16,
            other => {
                return Err(PluginError::unsupported(format!(
                    "JXL plugin does not support LIPC sample type {other}"
                )));
            }
        };
        let expected = sample.bit_depth();
        if bit_depth != expected {
            return Err(PluginError::unsupported(format!(
                "JXL plugin requires full-width bit depth {expected}, got {bit_depth}"
            )));
        }
        Ok(sample)
    }

    pub const fn wire_tag(self) -> u8 {
        match self {
            Self::U8 => 0,
            Self::U16 => 1,
        }
    }

    pub const fn byte_size(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
        }
    }

    pub const fn bit_depth(self) -> u8 {
        match self {
            Self::U8 => 8,
            Self::U16 => 16,
        }
    }

    const fn maxval(self) -> u32 {
        match self {
            Self::U8 => 255,
            Self::U16 => 65_535,
        }
    }
}

/// Validated raster description for writing a Netpbm file.
#[derive(Clone, Copy)]
pub struct PnmWriteSpec {
    pub width: u32,
    pub height: u32,
    pub layout: RasterLayout,
    pub sample: RasterSample,
}

/// Decoded little-endian interleaved raster parsed from a `djxl` PAM/PPM/PGM output file.
pub struct DecodedPnm {
    pub width: u32,
    pub height: u32,
    pub layout: RasterLayout,
    pub sample: RasterSample,
    pub pixels_le: Vec<u8>,
}

/// Constraints applied before reading or allocating decoded PAM/PPM/PGM pixel bytes.
#[derive(Clone, Copy)]
pub struct PnmDecodeLimits<'a> {
    pub budget: &'a WireBudget,
    pub src_len: u64,
    pub expected_dims: (u32, u32),
    pub deadline: Instant,
}

struct PnmHeader {
    width: u32,
    height: u32,
    layout: RasterLayout,
    maxval: u32,
    data_offset: usize,
}

/// Write an interleaved little-endian raster as binary `P5` PGM, `P6` PPM, or `P7` PAM.
pub fn write_pnm<W: Write>(
    writer: &mut W,
    spec: PnmWriteSpec,
    pixels_le: &[u8],
) -> Result<(), PluginError> {
    let maxval = spec.sample.maxval();
    let header = match spec.layout {
        RasterLayout::Gray => format!("P5\n{} {}\n{maxval}\n", spec.width, spec.height),
        RasterLayout::Rgb => format!("P6\n{} {}\n{maxval}\n", spec.width, spec.height),
        RasterLayout::GrayAlpha => format!(
            "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 2\nMAXVAL {maxval}\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n",
            spec.width, spec.height
        ),
        RasterLayout::Rgba => format!(
            "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL {maxval}\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
            spec.width, spec.height
        ),
    };
    writer
        .write_all(header.as_bytes())
        .map_err(|e| PluginError::io(format!("failed to write PNM header: {e}")))?;

    match spec.sample {
        RasterSample::U8 => {
            writer
                .write_all(pixels_le)
                .map_err(|e| PluginError::io(format!("failed to write PNM pixels: {e}")))?;
        }
        RasterSample::U16 => {
            let (pairs, rem) = pixels_le.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(PluginError::malformed("odd byte length for U16 PNM write"));
            }
            let mut scratch = vec![0u8; READ_CHUNK.min(pixels_le.len())];
            let max_pairs = scratch.len() / 2;
            if max_pairs > 0 {
                for batch in pairs.chunks(max_pairs) {
                    let out_len = batch.len() * 2;
                    let dst_pairs = scratch[..out_len].as_chunks_mut::<2>().0;
                    for (dst, src) in dst_pairs.iter_mut().zip(batch) {
                        *dst = [src[1], src[0]];
                    }
                    writer
                        .write_all(&scratch[..out_len])
                        .map_err(|e| PluginError::io(format!("failed to write PNM pixels: {e}")))?;
                }
            }
        }
    }

    writer
        .flush()
        .map_err(|e| PluginError::io(format!("failed to flush PNM file: {e}")))
}

/// Read and validate a binary `P7` PAM, `P6` PPM, or `P5` PGM stream under `limits`.
pub fn read_pnm<R: Read>(
    reader: &mut R,
    limits: PnmDecodeLimits<'_>,
) -> Result<DecodedPnm, PluginError> {
    check_deadline(limits.deadline, limits.budget.max_wall_ms)?;

    let mut head_buf = [0u8; MAX_PNM_HEADER_BYTES];
    let head_len = read_up_to(reader, &mut head_buf)?;
    let head = &head_buf[..head_len];
    let hdr = parse_pnm_header(head)?;

    let sample = if hdr.maxval > 255 {
        RasterSample::U16
    } else {
        RasterSample::U8
    };

    // Enforce all budget and ratio caps BEFORE checking header-dimension agreement or allocating
    // pixel storage so oversized/ratio-bomb outputs always report STATUS_ERR_BUDGET_EXCEEDED.
    let pixels = limits.budget.check_dimensions(hdr.width, hdr.height)?;
    let pixel_len = pixels
        .checked_mul(hdr.layout.channels())
        .and_then(|v| v.checked_mul(sample.byte_size()))
        .ok_or_else(|| PluginError::budget("decoded PNM pixel byte count overflow"))?;
    limits
        .budget
        .check_decompressed_ratio(limits.src_len, pixel_len)?;
    let resp_len = (IMAGE_HEADER_LEN as u64)
        .checked_add(pixel_len)
        .ok_or_else(|| PluginError::budget("decode response length overflow"))?;
    if resp_len > limits.budget.max_response_bytes || resp_len > u64::from(u32::MAX) {
        return Err(PluginError::budget(format!(
            "decoded JXL response {resp_len} exceeds max_response_bytes {}",
            limits.budget.max_response_bytes
        )));
    }

    // `djxl` applies codestream orientation, so 90/270-degree rotations swap width and height.
    let (exp_w, exp_h) = limits.expected_dims;
    let matches_dims =
        (hdr.width == exp_w && hdr.height == exp_h) || (hdr.width == exp_h && hdr.height == exp_w);
    if !matches_dims {
        return Err(PluginError::malformed(format!(
            "djxl output dimensions {}x{} do not match JXL SizeHeader {exp_w}x{exp_h}",
            hdr.width, hdr.height
        )));
    }

    let pixel_usize = usize::try_from(pixel_len)
        .map_err(|_| PluginError::budget("decoded PNM pixel byte count exceeds usize"))?;
    let leftover = &head[hdr.data_offset..];
    if leftover.len() > pixel_usize {
        return Err(PluginError::malformed(
            "unexpected trailing bytes after PNM/PAM raster",
        ));
    }

    let mut pixels_le = Vec::new();
    if !leftover.is_empty() {
        pixels_le
            .try_reserve_exact(leftover.len())
            .map_err(|_| PluginError::io("out of memory reading PNM/PAM raster"))?;
        pixels_le.extend_from_slice(leftover);
    }
    let remaining = pixel_usize - leftover.len();
    if remaining > 0 {
        read_exact_into_incremental(
            reader,
            &mut pixels_le,
            remaining,
            Some((limits.deadline, limits.budget.max_wall_ms)),
            "PNM/PAM raster",
        )?;
    }
    ensure_eof(reader, "PNM/PAM raster")?;

    normalize_samples(&mut pixels_le, sample, hdr.maxval)?;
    check_deadline(limits.deadline, limits.budget.max_wall_ms)?;

    Ok(DecodedPnm {
        width: hdr.width,
        height: hdr.height,
        layout: hdr.layout,
        sample,
        pixels_le,
    })
}

fn read_up_to<R: Read>(reader: &mut R, dst: &mut [u8]) -> Result<usize, PluginError> {
    let mut filled = 0usize;
    while filled < dst.len() {
        match reader.read(&mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(PluginError::io(format!("failed to read PNM header: {e}"))),
        }
    }
    Ok(filled)
}

fn parse_pnm_header(head: &[u8]) -> Result<PnmHeader, PluginError> {
    match head.get(..2) {
        Some(b"P7") => parse_pam_header(head),
        Some(b"P5") => parse_p5_p6_header(head, RasterLayout::Gray),
        Some(b"P6") => parse_p5_p6_header(head, RasterLayout::Rgb),
        _ => Err(PluginError::malformed(
            "djxl output is not a binary P7 PAM, P6 PPM, or P5 PGM image",
        )),
    }
}

fn parse_p5_p6_header(head: &[u8], layout: RasterLayout) -> Result<PnmHeader, PluginError> {
    if !head.get(2).is_some_and(u8::is_ascii_whitespace) {
        return Err(PluginError::malformed("malformed P5/P6 header magic"));
    }
    let mut pos = 2usize;
    let width = read_pnm_u32_token(head, &mut pos, "width")?;
    let height = read_pnm_u32_token(head, &mut pos, "height")?;
    let maxval = read_pnm_u32_token(head, &mut pos, "maxval")?;
    if !head.get(pos).is_some_and(u8::is_ascii_whitespace) {
        return Err(PluginError::malformed(
            "missing whitespace separator after P5/P6 maxval",
        ));
    }
    pos += 1;
    validate_maxval(maxval)?;
    Ok(PnmHeader {
        width,
        height,
        layout,
        maxval,
        data_offset: pos,
    })
}

fn read_pnm_u32_token(head: &[u8], pos: &mut usize, label: &str) -> Result<u32, PluginError> {
    while *pos < head.len() {
        let b = head[*pos];
        if b.is_ascii_whitespace() {
            *pos += 1;
        } else if b == b'#' {
            while *pos < head.len() && head[*pos] != b'\n' && head[*pos] != b'\r' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < head.len() && !head[*pos].is_ascii_whitespace() && head[*pos] != b'#' {
        *pos += 1;
    }
    if *pos == start {
        return Err(PluginError::malformed(format!(
            "truncated or oversized P5/P6 header (missing {label})"
        )));
    }
    parse_ascii_u32(&head[start..*pos], label)
}

fn parse_pam_header(head: &[u8]) -> Result<PnmHeader, PluginError> {
    let mut pos = if head.starts_with(b"P7\n") {
        3usize
    } else if head.starts_with(b"P7\r\n") {
        4usize
    } else {
        return Err(PluginError::malformed("malformed P7 PAM header magic line"));
    };

    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<u32> = None;
    let mut maxval: Option<u32> = None;
    let mut tupltype: Option<&str> = None;
    let mut saw_endhdr = false;

    while pos < head.len() {
        let Some(rel_nl) = head[pos..].iter().position(|&b| b == b'\n') else {
            return Err(PluginError::malformed(
                "unterminated or oversized PAM header (missing ENDHDR)",
            ));
        };
        let raw_line = &head[pos..pos + rel_nl];
        pos += rel_nl + 1;
        let line_bytes = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let line = std::str::from_utf8(line_bytes)
            .map_err(|_| PluginError::malformed("non-UTF-8 line in PAM header"))?;
        let trimmed = line.trim_matches([' ', '\t']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "ENDHDR" {
            saw_endhdr = true;
            break;
        }
        let Some(split_at) = trimmed.find([' ', '\t']) else {
            return Err(PluginError::malformed(format!(
                "malformed PAM header line `{trimmed}`"
            )));
        };
        let key = &trimmed[..split_at];
        let val = trimmed[split_at..].trim_matches([' ', '\t']);
        match key {
            "WIDTH" => set_once_u32(&mut width, val, "WIDTH")?,
            "HEIGHT" => set_once_u32(&mut height, val, "HEIGHT")?,
            "DEPTH" => set_once_u32(&mut depth, val, "DEPTH")?,
            "MAXVAL" => set_once_u32(&mut maxval, val, "MAXVAL")?,
            "TUPLTYPE" => {
                if tupltype.is_some() {
                    return Err(PluginError::unsupported(
                        "PAM output with multiple TUPLTYPE lines (extra channels) is not supported",
                    ));
                }
                tupltype = Some(val);
            }
            other => {
                return Err(PluginError::malformed(format!(
                    "unknown PAM header keyword `{other}`"
                )));
            }
        }
    }

    if !saw_endhdr {
        return Err(PluginError::malformed(
            "PAM header missing ENDHDR within header byte cap",
        ));
    }
    let (Some(width), Some(height), Some(depth), Some(maxval)) = (width, height, depth, maxval)
    else {
        return Err(PluginError::malformed(
            "PAM header missing required WIDTH, HEIGHT, DEPTH, or MAXVAL",
        ));
    };
    if depth == 0 {
        return Err(PluginError::malformed("PAM DEPTH must be >= 1"));
    }
    validate_maxval(maxval)?;

    let layout = match (tupltype, depth) {
        (Some("GRAYSCALE" | "BLACKANDWHITE"), 1) | (None, 1) => RasterLayout::Gray,
        (Some("GRAYSCALE_ALPHA" | "BLACKANDWHITE_ALPHA"), 2) | (None, 2) => RasterLayout::GrayAlpha,
        (Some("RGB"), 3) | (None, 3) => RasterLayout::Rgb,
        (Some("RGB_ALPHA"), 4) | (None, 4) => RasterLayout::Rgba,
        (Some(tt), d) => {
            return Err(PluginError::unsupported(format!(
                "unsupported PAM TUPLTYPE `{tt}` with DEPTH {d}"
            )));
        }
        (None, d) => {
            return Err(PluginError::unsupported(format!(
                "unsupported PAM DEPTH {d}"
            )));
        }
    };

    Ok(PnmHeader {
        width,
        height,
        layout,
        maxval,
        data_offset: pos,
    })
}

fn set_once_u32(slot: &mut Option<u32>, val: &str, key: &str) -> Result<(), PluginError> {
    if slot.is_some() {
        return Err(PluginError::malformed(format!(
            "duplicate PAM header field {key}"
        )));
    }
    *slot = Some(parse_ascii_u32(val.as_bytes(), key)?);
    Ok(())
}

fn parse_ascii_u32(bytes: &[u8], label: &str) -> Result<u32, PluginError> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(PluginError::malformed(format!(
            "invalid PNM/PAM {label} token"
        )));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| PluginError::malformed(format!("invalid PNM/PAM {label} token")))?;
    text.parse::<u32>()
        .map_err(|_| PluginError::malformed(format!("PNM/PAM {label} overflows u32")))
}

fn validate_maxval(maxval: u32) -> Result<(), PluginError> {
    if maxval == 0 || maxval > 65_535 {
        return Err(PluginError::malformed(format!(
            "PNM/PAM MAXVAL {maxval} out of range 1..=65535"
        )));
    }
    Ok(())
}

fn normalize_samples(
    pixels: &mut [u8],
    sample: RasterSample,
    maxval: u32,
) -> Result<(), PluginError> {
    match sample {
        RasterSample::U8 => {
            if maxval == 255 {
                return Ok(());
            }
            for byte in pixels.iter_mut() {
                let raw = u32::from(*byte);
                if raw > maxval {
                    return Err(PluginError::malformed(format!(
                        "PNM/PAM U8 sample {raw} exceeds MAXVAL {maxval}"
                    )));
                }
                *byte = ((raw * 255 + maxval / 2) / maxval) as u8;
            }
        }
        RasterSample::U16 => {
            let pairs = pixels.as_chunks_mut::<2>().0;
            if maxval == 65_535 {
                for pair in pairs {
                    pair.swap(0, 1);
                }
            } else {
                for pair in pairs {
                    let raw = u32::from(u16::from_be_bytes(*pair));
                    if raw > maxval {
                        return Err(PluginError::malformed(format!(
                            "PNM/PAM U16 sample {raw} exceeds MAXVAL {maxval}"
                        )));
                    }
                    let scaled = ((raw * 65_535 + maxval / 2) / maxval) as u16;
                    *pair = scaled.to_le_bytes();
                }
            }
        }
    }
    Ok(())
}
