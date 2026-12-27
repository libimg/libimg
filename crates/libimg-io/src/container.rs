//! Shared, zero-`unsafe`, bounds-checked TIFF/BigTIFF and RIFF container header
//! and chunk helpers reused across `libimg-codec`, `libimg-raw`, and `libimg`.

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use crate::SafeCursor;

/// Decode a `u16` from the first 2 bytes of `b` in the requested byte order.
///
/// # Panics
///
/// Panics if `b.len() < 2`.
#[inline]
pub const fn read_u16_endian(b: &[u8], big_endian: bool) -> u16 {
    let arr = [b[0], b[1]];
    if big_endian {
        u16::from_be_bytes(arr)
    } else {
        u16::from_le_bytes(arr)
    }
}

/// Decode a `u32` from the first 4 bytes of `b` in the requested byte order.
///
/// # Panics
///
/// Panics if `b.len() < 4`.
#[inline]
pub const fn read_u32_endian(b: &[u8], big_endian: bool) -> u32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if big_endian {
        u32::from_be_bytes(arr)
    } else {
        u32::from_le_bytes(arr)
    }
}

/// Decode a `u64` from the first 8 bytes of `b` in the requested byte order.
///
/// # Panics
///
/// Panics if `b.len() < 8`.
#[inline]
pub const fn read_u64_endian(b: &[u8], big_endian: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if big_endian {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}

/// Parsed classic TIFF (version `42`) or BigTIFF (version `43`) file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiffHeader {
    /// `true` for big-endian (`MM`), `false` for little-endian (`II`).
    pub big_endian: bool,
    /// `true` for 64-bit BigTIFF (version `43`), `false` for classic TIFF (version `42`).
    pub is_bigtiff: bool,
    /// Byte offset of the root IFD (`IFD0`); may be `0` unless validated by the caller.
    pub first_ifd: u64,
}

impl TiffHeader {
    /// Header length in bytes (`8` for classic TIFF, `16` for BigTIFF).
    #[inline]
    pub const fn header_len(self) -> usize {
        if self.is_bigtiff { 16 } else { 8 }
    }

    /// Maximum inline IFD value payload width in bytes (`4` or `8`).
    #[inline]
    pub const fn inline_cap(self) -> u64 {
        if self.is_bigtiff { 8 } else { 4 }
    }

    /// Wire width of an IFD entry count field in bytes (`2` or `8`).
    #[inline]
    pub const fn count_len(self) -> usize {
        if self.is_bigtiff { 8 } else { 2 }
    }

    /// Wire width of a single IFD directory entry in bytes (`12` or `20`).
    #[inline]
    pub const fn entry_len(self) -> usize {
        if self.is_bigtiff { 20 } else { 12 }
    }

    /// Wire width of a file/next-IFD offset field in bytes (`4` or `8`).
    #[inline]
    pub const fn offset_len(self) -> usize {
        if self.is_bigtiff { 8 } else { 4 }
    }
}

/// Result of parsing the leading 8 bytes of a TIFF/BigTIFF header without
/// over-reading classic TIFF streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiffHeaderPrefix {
    /// Complete classic TIFF-42 header.
    Classic(TiffHeader),
    /// Validated BigTIFF-43 preamble (`offset_size == 8`, `reserved == 0`);
    /// caller must read the following 8 bytes for `first_ifd`.
    BigTiff { big_endian: bool },
}

/// Parse the leading 8 bytes of a classic TIFF (`42`) or BigTIFF (`43`) header.
pub fn parse_tiff_header_prefix(head: &[u8; 8]) -> ImgResult<TiffHeaderPrefix> {
    let big_endian = match &head[..2] {
        b"II" => false,
        b"MM" => true,
        _ => return Err(ImgError::malformed("invalid TIFF byte order", Some(0))),
    };
    let version = read_u16_endian(&head[2..4], big_endian);
    match version {
        42 => Ok(TiffHeaderPrefix::Classic(TiffHeader {
            big_endian,
            is_bigtiff: false,
            first_ifd: u64::from(read_u32_endian(&head[4..8], big_endian)),
        })),
        43 => {
            let offset_size = read_u16_endian(&head[4..6], big_endian);
            let reserved = read_u16_endian(&head[6..8], big_endian);
            if offset_size != 8 || reserved != 0 {
                return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
            }
            Ok(TiffHeaderPrefix::BigTiff { big_endian })
        }
        other => Err(ImgError::malformed(
            format!("unsupported TIFF version {other}"),
            Some(2),
        )),
    }
}

/// Parse a classic TIFF (`42`) or BigTIFF (`43`) header from `src`, rejecting
/// truncated buffers, invalid byte orders, unsupported versions, and malformed
/// BigTIFF preambles.
///
/// Note: callers decide whether `first_ifd == 0` or `first_ifd < header_len()`
/// is rejected immediately (e.g. `preflight` vs. `exif`).
pub fn parse_tiff_header(src: &[u8]) -> ImgResult<TiffHeader> {
    let mut cur = SafeCursor::new(src);
    let endian = cur.read_array::<2>()?;
    let big_endian = match &endian {
        b"II" => false,
        b"MM" => true,
        _ => return Err(ImgError::malformed("invalid TIFF byte order", Some(0))),
    };
    let version = read_u16_endian(&cur.read_array::<2>()?, big_endian);
    match version {
        42 => {
            let first_ifd = u64::from(read_u32_endian(&cur.read_array::<4>()?, big_endian));
            Ok(TiffHeader {
                big_endian,
                is_bigtiff: false,
                first_ifd,
            })
        }
        43 => {
            let offset_size = read_u16_endian(&cur.read_array::<2>()?, big_endian);
            let reserved = read_u16_endian(&cur.read_array::<2>()?, big_endian);
            if offset_size != 8 || reserved != 0 {
                return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
            }
            let first_ifd = read_u64_endian(&cur.read_array::<8>()?, big_endian);
            Ok(TiffHeader {
                big_endian,
                is_bigtiff: true,
                first_ifd,
            })
        }
        other => Err(ImgError::malformed(
            format!("unsupported TIFF version {other}"),
            Some(2),
        )),
    }
}

/// Element byte width for a TIFF 6.0 / BigTIFF IFD field type code.
///
/// Unknown field types return `1` as a conservative non-zero unit width,
/// matching existing preflight and RAW metadata accounting.
#[inline]
pub const fn tiff_field_type_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => 1,
    }
}

/// Parsed 12-byte little-endian `RIFF` container header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiffHeader {
    /// 4-byte form type following the `RIFF` payload size (e.g. `b"WEBP"`).
    pub form_type: [u8; 4],
    /// Declared `RIFF` payload size in bytes (includes the 4-byte `form_type`).
    pub payload_size: u32,
    /// Absolute byte offset where the declared `RIFF` payload ends (`payload_size + 8`).
    pub end_offset: u64,
}

/// Single validated `RIFF` subchunk slice with even-byte-padded advance offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiffChunk<'a> {
    /// Stream offset of the 8-byte chunk header.
    pub offset: u64,
    /// 4-byte chunk identifier.
    pub fourcc: [u8; 4],
    /// Unpadded chunk payload bytes.
    pub payload: &'a [u8],
    /// Stream offset of the first payload byte (`offset + 8`).
    pub payload_offset: u64,
    /// Next slice index after the payload and optional 1-byte even-alignment
    /// pad, clamped to the enclosing `end` boundary.
    pub next_offset: usize,
}

/// Return `true` when `head` starts with a 12-byte `RIFF` header carrying `form_type`.
#[inline]
pub fn is_riff_form(head: &[u8], form_type: &[u8; 4]) -> bool {
    head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == form_type
}

/// Parse and validate a 12-byte `RIFF` container header from `src`.
///
/// When `is_complete` is `true`, rejects containers whose declared
/// `payload_size + 8` exceeds `src.len()`.
pub fn parse_riff_header(
    src: &[u8],
    expected_form: Option<&[u8; 4]>,
    is_complete: bool,
) -> ImgResult<RiffHeader> {
    let mut cur = SafeCursor::new(src);
    let riff = cur.read_array::<4>()?;
    let payload_size = cur.read_u32_le()?;
    let form_type = cur.read_array::<4>()?;
    if &riff != b"RIFF" || expected_form.is_some_and(|want| &form_type != want) {
        return Err(ImgError::malformed(
            "invalid RIFF container header",
            Some(0),
        ));
    }
    if payload_size < 4 {
        return Err(ImgError::malformed_bounds(
            "RIFF chunk size smaller than 4-byte form type",
            Some(4),
            4,
            u64::from(payload_size),
        ));
    }
    let end_offset = u64::from(payload_size) + 8;
    if is_complete && end_offset > src.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated RIFF payload",
            Some(4),
            end_offset,
            src.len() as u64,
        ));
    }
    Ok(RiffHeader {
        form_type,
        payload_size,
        end_offset,
    })
}

/// Read the next `RIFF` subchunk within `src[pos..end]`, enforcing
/// `budget.check_chunk_bytes` and clamping the optional odd-length pad byte to `end`.
pub fn next_riff_chunk<'a>(
    src: &'a [u8],
    pos: usize,
    end: usize,
    base_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<RiffChunk<'a>> {
    if end > src.len() || pos > end {
        return Err(ImgError::malformed_bounds(
            "RIFF chunk scan range exceeds buffer",
            Some(base_offset.saturating_add(pos as u64)),
            end as u64,
            src.len() as u64,
        ));
    }
    let avail = end - pos;
    let offset = base_offset.saturating_add(pos as u64);
    if avail < 8 {
        return Err(ImgError::malformed_bounds(
            "truncated RIFF subchunk header",
            Some(offset),
            8,
            avail as u64,
        ));
    }
    let fourcc = [src[pos], src[pos + 1], src[pos + 2], src[pos + 3]];
    let size = u32::from_le_bytes([src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]]);
    let size_u64 = u64::from(size);
    budget.check_chunk_bytes(size_u64)?;
    let payload_start = pos + 8;
    let payload_avail = end - payload_start;
    let payload_offset = base_offset.saturating_add(payload_start as u64);
    if size_u64 > payload_avail as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated RIFF subchunk",
            Some(payload_offset),
            size_u64,
            payload_avail as u64,
        ));
    }
    let size_usize = size as usize;
    let payload = &src[payload_start..payload_start + size_usize];
    let padded = size_usize.saturating_add(size_usize & 1);
    let next_offset = payload_start + padded.min(payload_avail);
    Ok(RiffChunk {
        offset,
        fourcc,
        payload,
        payload_offset,
        next_offset,
    })
}
