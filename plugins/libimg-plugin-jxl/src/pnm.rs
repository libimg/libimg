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
    pub const fn encode_filename(self, sample: RasterSample) -> &'static str {
        if matches!(sample, RasterSample::F32) {
            return "input.pfm";
        }
        match self {
            Self::Gray => "input.pgm",
            Self::Rgb => "input.ppm",
            Self::GrayAlpha | Self::Rgba => "input.pam",
        }
    }
}

/// `LIPC` v1 sample widths supported by PAM/PPM/PGM (`U8`/`U16`) and PFM (`F32`) exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterSample {
    U8,
    U16,
    F32,
}

impl RasterSample {
    pub fn from_wire(tag: u8, bit_depth: u8) -> Result<Self, PluginError> {
        let sample = match tag {
            0 => Self::U8,
            1 => Self::U16,
            3 => Self::F32,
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
            Self::F32 => 3,
        }
    }

    pub const fn byte_size(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::F32 => 4,
        }
    }

    pub const fn bit_depth(self) -> u8 {
        match self {
            Self::U8 => 8,
            Self::U16 => 16,
            Self::F32 => 32,
        }
    }

    const fn maxval(self) -> u32 {
        match self {
            Self::U8 => 255,
            Self::U16 => 65_535,
            Self::F32 => 0,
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
#[derive(Debug)]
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
    pub reserved_meta_bytes: u64,
    pub deadline: Instant,
}

#[derive(Clone, Copy)]
enum PnmEncoding {
    Int { maxval: u32 },
    Pfm { big_endian: bool, scale: f32 },
}

struct PnmHeader {
    width: u32,
    height: u32,
    layout: RasterLayout,
    encoding: PnmEncoding,
    data_offset: usize,
}

/// Write an interleaved little-endian raster as binary `P5` PGM, `P6` PPM, or `P7` PAM.
pub fn write_pnm<W: Write>(
    writer: &mut W,
    spec: PnmWriteSpec,
    pixels_le: &[u8],
) -> Result<(), PluginError> {
    if spec.sample == RasterSample::F32 {
        let magic = match spec.layout {
            RasterLayout::Gray => "Pf",
            RasterLayout::Rgb => "PF",
            RasterLayout::GrayAlpha | RasterLayout::Rgba => {
                return Err(PluginError::unsupported(
                    "JXL plugin F32 PFM exchange only supports Gray and Rgb layouts",
                ));
            }
        };
        let row_bytes = usize::try_from(
            u64::from(spec.width)
                .checked_mul(spec.layout.channels())
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| PluginError::budget("PFM row byte count overflow"))?,
        )
        .map_err(|_| PluginError::budget("PFM row byte count exceeds usize"))?;
        let expected = row_bytes
            .checked_mul(spec.height as usize)
            .ok_or_else(|| PluginError::budget("PFM pixel byte count overflow"))?;
        if pixels_le.len() != expected {
            return Err(PluginError::malformed("PFM pixel buffer length mismatch"));
        }
        // Negative scale `-1.0` specifies little-endian IEEE-754 f32 with unit scale.
        // PFM stores scanlines bottom-to-top, so emit rows in reverse order.
        let header = format!("{magic}\n{} {}\n-1.0\n", spec.width, spec.height);
        writer
            .write_all(header.as_bytes())
            .map_err(|e| PluginError::io(format!("failed to write PFM header: {e}")))?;
        if row_bytes > 0 {
            for row in pixels_le.chunks_exact(row_bytes).rev() {
                writer
                    .write_all(row)
                    .map_err(|e| PluginError::io(format!("failed to write PFM pixels: {e}")))?;
            }
        }
        return writer
            .flush()
            .map_err(|e| PluginError::io(format!("failed to flush PFM file: {e}")));
    }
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
        RasterSample::F32 => return Ok(()),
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

    let sample = match hdr.encoding {
        PnmEncoding::Int { maxval } if maxval > 255 => RasterSample::U16,
        PnmEncoding::Int { .. } => RasterSample::U8,
        PnmEncoding::Pfm { .. } => RasterSample::F32,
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
        .checked_add(limits.reserved_meta_bytes)
        .and_then(|v| v.checked_add(pixel_len))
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

    match hdr.encoding {
        PnmEncoding::Int { maxval } => normalize_samples(&mut pixels_le, sample, maxval)?,
        PnmEncoding::Pfm { big_endian, scale } => {
            let row_bytes = (hdr.width as usize) * (hdr.layout.channels() as usize) * 4;
            normalize_pfm(
                &mut pixels_le,
                row_bytes,
                hdr.height as usize,
                big_endian,
                scale,
            );
        }
    }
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
        Some(b"Pf") => parse_pfm_header(head, RasterLayout::Gray),
        Some(b"PF") => parse_pfm_header(head, RasterLayout::Rgb),
        _ => Err(PluginError::malformed(
            "djxl output is not a binary P7 PAM, P6 PPM, P5 PGM, or PF/Pf PFM image",
        )),
    }
}

fn parse_pfm_header(head: &[u8], layout: RasterLayout) -> Result<PnmHeader, PluginError> {
    if !head.get(2).is_some_and(u8::is_ascii_whitespace) {
        return Err(PluginError::malformed("malformed PF/Pf PFM header magic"));
    }
    let mut pos = 2usize;
    let width = read_pnm_u32_token(head, &mut pos, "width")?;
    let height = read_pnm_u32_token(head, &mut pos, "height")?;
    while pos < head.len() && head[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let start = pos;
    while pos < head.len() && !head[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos == start {
        return Err(PluginError::malformed(
            "truncated or oversized PFM header (missing scale factor)",
        ));
    }
    if !head.get(pos).is_some_and(u8::is_ascii_whitespace) {
        return Err(PluginError::malformed(
            "missing whitespace separator after PFM scale factor",
        ));
    }
    let scale_text = std::str::from_utf8(&head[start..pos])
        .map_err(|_| PluginError::malformed("invalid PFM scale factor token"))?;
    let raw_scale = scale_text
        .parse::<f32>()
        .map_err(|_| PluginError::malformed("invalid PFM scale factor token"))?;
    if !raw_scale.is_finite() || raw_scale == 0.0 {
        return Err(PluginError::malformed(
            "PFM scale factor must be finite and non-zero",
        ));
    }
    pos += 1;
    Ok(PnmHeader {
        width,
        height,
        layout,
        encoding: PnmEncoding::Pfm {
            big_endian: raw_scale > 0.0,
            scale: raw_scale.abs(),
        },
        data_offset: pos,
    })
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
        encoding: PnmEncoding::Int { maxval },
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
        encoding: PnmEncoding::Int { maxval },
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
        RasterSample::F32 => {}
    }
    Ok(())
}

/// Convert PFM bottom-to-top scanlines and optional big-endian/non-unit scale
/// into top-to-bottom little-endian IEEE-754 `f32` samples in place.
/// Leaves unit-scale (`|scale| == 1.0`) bit patterns strictly unchanged.
fn normalize_pfm(pixels: &mut [u8], row_bytes: usize, height: usize, big_endian: bool, scale: f32) {
    if row_bytes > 0 {
        for y in 0..(height / 2) {
            let top_start = y * row_bytes;
            let bot_start = (height - 1 - y) * row_bytes;
            let (head, tail) = pixels.split_at_mut(bot_start);
            head[top_start..top_start + row_bytes].swap_with_slice(&mut tail[..row_bytes]);
        }
    }
    let words = pixels.as_chunks_mut::<4>().0;
    if scale == 1.0 {
        if big_endian {
            for w in words {
                w.reverse();
            }
        }
    } else if big_endian {
        for w in words {
            *w = (f32::from_be_bytes(*w) * scale).to_le_bytes();
        }
    } else {
        for w in words {
            *w = (f32::from_le_bytes(*w) * scale).to_le_bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::time::Duration;

    fn test_budget() -> WireBudget {
        WireBudget {
            max_width: 4096,
            max_height: 4096,
            max_pixels: 16 * 1024 * 1024,
            max_response_bytes: 64 * 1024 * 1024,
            max_metadata_bytes: 1024 * 1024,
            max_frames: 8,
            max_scans: 8,
            max_decompressed_ratio: 1024,
            max_wall_ms: 5_000,
        }
    }

    #[test]
    fn pfm_rgb_and_gray_le_be_flip_and_scale() {
        let budget = test_budget();
        let deadline = Instant::now() + Duration::from_secs(5);
        // 2x2 top-to-bottom RGB f32 (includes negative, >1.0 HDR, and -0.0).
        let top_row = [0.125f32, 0.75, 1.5, 3.25, -0.0, 0.0625];
        let bot_row = [0.0f32, 0.5, 1.0, 2.5, -0.25, 10.0];
        let mut pixels_le = Vec::new();
        for v in top_row.into_iter().chain(bot_row) {
            pixels_le.extend_from_slice(&v.to_le_bytes());
        }
        let mut wire = Vec::new();
        write_pnm(
            &mut wire,
            PnmWriteSpec {
                width: 2,
                height: 2,
                layout: RasterLayout::Rgb,
                sample: RasterSample::F32,
            },
            &pixels_le,
        )
        .expect("write PF");
        assert!(wire.starts_with(b"PF\n2 2\n-1.0\n"));
        let dec_le = read_pnm(
            &mut Cursor::new(&wire),
            PnmDecodeLimits {
                budget: &budget,
                src_len: 128,
                expected_dims: (2, 2),
                reserved_meta_bytes: 0,
                deadline,
            },
        )
        .expect("read LE PF");
        assert_eq!(dec_le.layout, RasterLayout::Rgb);
        assert_eq!(dec_le.sample, RasterSample::F32);
        assert_eq!(dec_le.pixels_le, pixels_le);

        // Big-endian positive unit scale (as emitted by djxl) preserves exact bits.
        let mut be_wire = b"PF\n2 2\n1.0\n".to_vec();
        for v in bot_row.into_iter().chain(top_row) {
            be_wire.extend_from_slice(&v.to_be_bytes());
        }
        let dec_be = read_pnm(
            &mut Cursor::new(&be_wire),
            PnmDecodeLimits {
                budget: &budget,
                src_len: 128,
                expected_dims: (2, 2),
                reserved_meta_bytes: 0,
                deadline,
            },
        )
        .expect("read BE PF");
        assert_eq!(dec_be.pixels_le, pixels_le);

        // Grayscale Pf with non-unit BE scale +2.0 and 3 rows (odd height flip).
        let mut g_wire = b"Pf\n1 3\n2.0\n".to_vec();
        for v in [3.0f32, 2.0, 1.0] {
            g_wire.extend_from_slice(&v.to_be_bytes());
        }
        let dec_g = read_pnm(
            &mut Cursor::new(&g_wire),
            PnmDecodeLimits {
                budget: &budget,
                src_len: 64,
                expected_dims: (1, 3),
                reserved_meta_bytes: 0,
                deadline,
            },
        )
        .expect("read scaled Pf");
        let got: Vec<f32> = dec_g
            .pixels_le
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        assert_eq!(got, [2.0, 4.0, 6.0]);

        // Alpha F32 layouts are rejected as unsupported.
        for layout in [RasterLayout::GrayAlpha, RasterLayout::Rgba] {
            let err = write_pnm(
                &mut Vec::new(),
                PnmWriteSpec {
                    width: 1,
                    height: 1,
                    layout,
                    sample: RasterSample::F32,
                },
                &[],
            )
            .expect_err("alpha F32 must fail");
            assert_eq!(err.status, crate::STATUS_ERR_UNSUPPORTED);
        }
    }

    #[test]
    fn pfm_adversarial_headers_and_reserved_meta_budget() {
        let budget = test_budget();
        let deadline = Instant::now() + Duration::from_secs(5);
        let bad_cases: &[&[u8]] = &[
            b"PF\n1 1\n0.0\n\0\0\0\0\0\0\0\0\0\0\0\0",
            b"PF\n1 1\n-0.0\n\0\0\0\0\0\0\0\0\0\0\0\0",
            b"Pf\n1 1\nNaN\n\0\0\0\0",
            b"Pf\n1 1\ninf\n\0\0\0\0",
            b"Pf\n1 1\n-inf\n\0\0\0\0",
            b"Pf\n1 1\n1e99\n\0\0\0\0",
            b"Pf\n1 1\nabc\n\0\0\0\0",
            b"Pf\n1 1\n-1.0",
            b"Pf\n1 1\n-1.0\n\0\0\0",
            b"Pf\n1 1\n-1.0\n\0\0\0\0\x01",
            b"PFx1 1\n-1.0\n",
        ];
        for case in bad_cases {
            assert!(
                read_pnm(
                    &mut Cursor::new(*case),
                    PnmDecodeLimits {
                        budget: &budget,
                        src_len: 64,
                        expected_dims: (1, 1),
                        reserved_meta_bytes: 0,
                        deadline,
                    },
                )
                .is_err(),
                "expected rejection for {case:?}"
            );
        }

        // reserved_meta_bytes counts against max_response_bytes before allocation.
        let mut tight = budget;
        tight.max_response_bytes = (IMAGE_HEADER_LEN as u64) + 12 + 7;
        let ok_pf = b"PF\n1 1\n-1.0\n\0\0\0\0\0\0\0\0\0\0\0\0";
        let err = read_pnm(
            &mut Cursor::new(ok_pf.as_slice()),
            PnmDecodeLimits {
                budget: &tight,
                src_len: 64,
                expected_dims: (1, 1),
                reserved_meta_bytes: 8,
                deadline,
            },
        )
        .expect_err("reserved meta overflow");
        assert_eq!(err.status, crate::STATUS_ERR_BUDGET_EXCEEDED);
    }
}
