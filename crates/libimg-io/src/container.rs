//! Shared, zero-`unsafe`, bounds-checked TIFF/BigTIFF and RIFF container header
//! and chunk helpers reused across `libimg-codec`, `libimg-raw`, and `libimg`.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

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

/// Convert IEEE 754 binary16 bits to binary32 bits, preserving `-0.0`,
/// subnormals, `±Inf`, and `NaN` payloads.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let abs = u32::from(h & 0x7fff);
    let m = abs << 13;
    // Fast path for normal binary16 values (`0x0400..0x7c00`).
    if abs.wrapping_sub(0x0400) < 0x7800 {
        sign | (m + 0x3800_0000)
    } else if abs < 0x0400 {
        // Zero and subnormals (`0..=1023`): exact via `2^-14 * (1 + m/1024) - 2^-14`.
        sign | (f32::from_bits(0x3880_0000 | m) - f32::from_bits(0x3880_0000)).to_bits()
    } else {
        // Inf or NaN (preserves exact signaling/quiet payload).
        sign | (m + 0x7000_0000)
    }
}

/// Convert IEEE 754 binary16 bits to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    f32::from_bits(f16_to_f32_bits(h))
}

/// Convert IEEE 754 binary32 to binary16 bits using round-to-nearest-ties-to-even.
#[inline]
pub fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    // Fast path for normal binary16 range (`[2^-14, 2^16)`); values >= 65520
    // naturally round up to `0x7c00` (`Inf`).
    if abs.wrapping_sub(0x3880_0000) < (0x4780_0000 - 0x3880_0000) {
        let odd = (abs >> 13) & 1;
        let rounded = abs + 0x0000_0fff + odd;
        return sign | (((rounded - 0x3800_0000) >> 13) as u16);
    }
    if abs < 0x3880_0000 {
        if abs < 0x3300_0000 {
            return sign;
        }
        let exp = abs >> 23; // 102..=112
        let mant = (abs & 0x007f_ffff) | 0x0080_0000;
        let shift = (113 - exp) + 13; // 14..=24
        let round_bit = 1u32 << (shift - 1);
        let odd = (mant >> shift) & 1;
        let rounded = (mant + round_bit - 1 + odd) >> shift;
        sign | (rounded as u16)
    } else if abs > 0x7f80_0000 {
        let payload = ((abs >> 13) & 0x03ff) as u16;
        sign | 0x7e00 | payload
    } else {
        sign | 0x7c00
    }
}

/// Convert Adobe DNG 1.4 / TIFF Technical Note 3 24-bit floating-point bits
/// (`1` sign bit, `7` exponent bits with bias `63`, `16` significand bits) to
/// IEEE 754 binary32 bits, preserving `-0.0`, subnormals, `±Inf`, and `NaN` payloads.
#[inline]
pub fn f24_to_f32_bits(h: u32) -> u32 {
    let sign = (h & 0x0080_0000) << 8;
    let abs = h & 0x007f_ffff;
    let m = abs << 7;
    if abs.wrapping_sub(0x0001_0000) < 0x007e_0000 {
        sign | (m + 0x2000_0000)
    } else if abs < 0x0001_0000 {
        // Zero and subnormals (`0..=65535`): exact via `2^-62 * (1 + m/65536) - 2^-62`.
        sign | (f32::from_bits(0x2080_0000 | m) - f32::from_bits(0x2080_0000)).to_bits()
    } else {
        sign | (m + 0x4000_0000)
    }
}

/// Convert Adobe DNG 1.4 / TIFF Technical Note 3 24-bit floating-point bits to `f32`.
#[inline]
pub fn f24_to_f32(h: u32) -> f32 {
    f32::from_bits(f24_to_f32_bits(h))
}

/// Convert IEEE 754 binary32 to 24-bit floating-point bits (`1/7/16`, bias `63`)
/// using round-to-nearest-ties-to-even (stored in the low 24 bits of the returned `u32`).
#[inline]
pub fn f32_to_f24_bits(f: f32) -> u32 {
    let bits = f.to_bits();
    let sign = (bits >> 8) & 0x0080_0000;
    let abs = bits & 0x7fff_ffff;
    if abs.wrapping_sub(0x2080_0000) < (0x5f80_0000 - 0x2080_0000) {
        let odd = (abs >> 7) & 1;
        let rounded = abs + 0x3f + odd;
        return sign | ((rounded - 0x2000_0000) >> 7);
    }
    if abs < 0x2080_0000 {
        if abs < 0x1800_0000 {
            return sign;
        }
        let exp = abs >> 23; // 48..=64
        let mant = (abs & 0x007f_ffff) | 0x0080_0000;
        let shift = (65 - exp) + 7; // 8..=24
        let round_bit = 1u32 << (shift - 1);
        let odd = (mant >> shift) & 1;
        let rounded = (mant + round_bit - 1 + odd) >> shift;
        sign | rounded
    } else if abs > 0x7f80_0000 {
        let payload = (abs >> 7) & 0x0000_ffff;
        sign | 0x007f_8000 | payload
    } else {
        sign | 0x007f_0000
    }
}

/// Decode `dst.len()` IEEE floating-point samples (`16`, `24`, or `32` bits) from
/// `src` (in `big_endian` byte order) into `dst`.
pub fn decode_tiff_float_samples(
    src: &[u8],
    bits_per_sample: u16,
    big_endian: bool,
    dst: &mut [f32],
    simd_enabled: bool,
) -> ImgResult<()> {
    let bps = match bits_per_sample {
        16 => 2usize,
        24 => 3,
        32 => 4,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported TIFF floating-point bit depth {other}"),
                None,
            ));
        }
    };
    let needed = dst.len().checked_mul(bps).ok_or_else(|| {
        ImgError::overflow(
            "tiff_float_decode_bytes",
            Some(dst.len() as u64),
            Some(bps as u64),
        )
    })?;
    if src.len() < needed {
        return Err(ImgError::malformed_bounds(
            "truncated TIFF floating-point sample buffer",
            None,
            needed as u64,
            src.len() as u64,
        ));
    }
    let src = &src[..needed];
    match bps {
        2 => {
            let pairs = src.as_chunks::<2>().0;
            #[cfg(feature = "simd")]
            if simd_enabled {
                let mut h_buf = [0u16; 64];
                let mut f_buf = [0u32; 64];
                let mut i = 0usize;
                while i < dst.len() {
                    let take = (dst.len() - i).min(64);
                    for (slot, p) in h_buf[..take].iter_mut().zip(&pairs[i..i + take]) {
                        *slot = read_u16_endian(p, big_endian);
                    }
                    libimg_simd::exr_f16_to_f32_bits(&h_buf[..take], &mut f_buf[..take]);
                    for (out, &bits) in dst[i..i + take].iter_mut().zip(&f_buf[..take]) {
                        *out = f32::from_bits(bits);
                    }
                    i += take;
                }
                return Ok(());
            }
            #[cfg(not(feature = "simd"))]
            let _ = simd_enabled;
            for (out, p) in dst.iter_mut().zip(pairs) {
                *out = f16_to_f32(read_u16_endian(p, big_endian));
            }
        }
        3 => {
            let triples = src.as_chunks::<3>().0;
            if big_endian {
                for (out, t) in dst.iter_mut().zip(triples) {
                    let v = (u32::from(t[0]) << 16) | (u32::from(t[1]) << 8) | u32::from(t[2]);
                    *out = f24_to_f32(v);
                }
            } else {
                for (out, t) in dst.iter_mut().zip(triples) {
                    let v = u32::from(t[0]) | (u32::from(t[1]) << 8) | (u32::from(t[2]) << 16);
                    *out = f24_to_f32(v);
                }
            }
        }
        _ => {
            let quads = src.as_chunks::<4>().0;
            for (out, q) in dst.iter_mut().zip(quads) {
                *out = f32::from_bits(read_u32_endian(q, big_endian));
            }
        }
    }
    Ok(())
}

/// Encode `src` `f32` samples as `16`, `24`, or `32`-bit IEEE floating-point bytes
/// in `big_endian` byte order into `dst` (must have exact length `src.len() * (bits / 8)`).
pub fn encode_tiff_float_samples(
    src: &[f32],
    bits_per_sample: u16,
    big_endian: bool,
    dst: &mut [u8],
    simd_enabled: bool,
) -> ImgResult<()> {
    let bps = match bits_per_sample {
        16 => 2usize,
        24 => 3,
        32 => 4,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported TIFF floating-point bit depth {other}"),
                None,
            ));
        }
    };
    let expected = src.len().checked_mul(bps).ok_or_else(|| {
        ImgError::overflow(
            "tiff_float_encode_bytes",
            Some(src.len() as u64),
            Some(bps as u64),
        )
    })?;
    if dst.len() != expected {
        return Err(ImgError::malformed_bounds(
            "TIFF floating-point encode buffer length mismatch",
            None,
            expected as u64,
            dst.len() as u64,
        ));
    }
    match bps {
        2 => {
            let pairs = dst.as_chunks_mut::<2>().0;
            #[cfg(feature = "simd")]
            if simd_enabled {
                let mut h_buf = [0u16; 64];
                let mut i = 0usize;
                while i < src.len() {
                    let take = (src.len() - i).min(64);
                    libimg_simd::exr_f32_to_f16_bits(&src[i..i + take], &mut h_buf[..take]);
                    for (out, &h) in pairs[i..i + take].iter_mut().zip(&h_buf[..take]) {
                        *out = if big_endian {
                            h.to_be_bytes()
                        } else {
                            h.to_le_bytes()
                        };
                    }
                    i += take;
                }
                return Ok(());
            }
            #[cfg(not(feature = "simd"))]
            let _ = simd_enabled;
            for (out, &v) in pairs.iter_mut().zip(src) {
                let h = f32_to_f16_bits(v);
                *out = if big_endian {
                    h.to_be_bytes()
                } else {
                    h.to_le_bytes()
                };
            }
        }
        3 => {
            let triples = dst.as_chunks_mut::<3>().0;
            if big_endian {
                for (out, &v) in triples.iter_mut().zip(src) {
                    let b = f32_to_f24_bits(v);
                    *out = [(b >> 16) as u8, (b >> 8) as u8, b as u8];
                }
            } else {
                for (out, &v) in triples.iter_mut().zip(src) {
                    let b = f32_to_f24_bits(v);
                    *out = [b as u8, (b >> 8) as u8, (b >> 16) as u8];
                }
            }
        }
        _ => {
            let quads = dst.as_chunks_mut::<4>().0;
            for (out, &v) in quads.iter_mut().zip(src) {
                let b = v.to_bits();
                *out = if big_endian {
                    b.to_be_bytes()
                } else {
                    b.to_le_bytes()
                };
            }
        }
    }
    Ok(())
}

/// Supported TIFF `Predictor` tag (`317`) values (TIFF 6.0 §14 & Adobe TIFF TN3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiffPredictor {
    /// `Predictor = 1`: no prediction scheme.
    None,
    /// `Predictor = 2`: horizontal differencing (`8`, `16`, or `32`-bit samples).
    Horizontal,
    /// `Predictor = 3`: floating-point byte-plane shuffle + byte-wise horizontal
    /// differencing (`16`, `24`, or `32`-bit samples).
    FloatingPoint,
}

impl TiffPredictor {
    /// Parse a TIFF `Predictor` tag (`317`) and validate compatibility with `bits_per_sample`.
    pub fn from_tag(code: u16, bits_per_sample: u16) -> ImgResult<Self> {
        match code {
            1 => Ok(Self::None),
            2 => match bits_per_sample {
                8 | 16 | 32 => Ok(Self::Horizontal),
                other => Err(ImgError::unsupported(
                    format!("TIFF horizontal predictor is unsupported for {other}-bit samples"),
                    None,
                )),
            },
            3 => match bits_per_sample {
                16 | 24 | 32 => Ok(Self::FloatingPoint),
                other => Err(ImgError::unsupported(
                    format!("TIFF floating-point predictor is unsupported for {other}-bit samples"),
                    None,
                )),
            },
            other => Err(ImgError::unsupported(
                format!("unsupported TIFF predictor {other}"),
                None,
            )),
        }
    }

    /// Return the numeric TIFF `Predictor` tag code (`1`, `2`, or `3`).
    #[inline]
    pub const fn tiff_code(self) -> u16 {
        match self {
            Self::None => 1,
            Self::Horizontal => 2,
            Self::FloatingPoint => 3,
        }
    }
}

/// Geometry and sample encoding of a single TIFF/DNG strip or tile buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiffPredictorLayout {
    /// Width of each row in pixels.
    pub row_width: usize,
    /// Number of rows in the buffer.
    pub rows: usize,
    /// Samples per pixel within this chunk (`samples_per_pixel` for chunky, `1` for planar).
    pub stride_samples: usize,
    /// Sample width in bits (`1`/`8`/`16`/`24`/`32`).
    pub bits_per_sample: u16,
    /// Predictor mode (`1`/`2`/`3`).
    pub predictor: TiffPredictor,
    /// Wire byte order (`true` for `MM`, `false` for `II`).
    pub big_endian: bool,
}

/// Swap `16`, `24`, or `32`-bit samples in `buf` between `big_endian` wire order
/// and native endianness in place (no-op when byte orders already match).
#[inline]
pub fn tiff_swap_endian_if_needed(buf: &mut [u8], bits_per_sample: u16, big_endian: bool) {
    if big_endian == cfg!(target_endian = "big") {
        return;
    }
    match bits_per_sample {
        16 => {
            for pair in buf.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
        }
        24 => {
            for triple in buf.as_chunks_mut::<3>().0 {
                triple.swap(0, 2);
            }
        }
        32 => {
            for quad in buf.as_chunks_mut::<4>().0 {
                quad.reverse();
            }
        }
        _ => {}
    }
}

/// Validate `layout` for `Predictor = 2` or `3` against `buf_len`, returning
/// `(bytes_per_sample, row_bytes)`.
pub fn validate_tiff_predictor_buf(
    layout: TiffPredictorLayout,
    buf_len: usize,
) -> ImgResult<(usize, usize)> {
    let bps = match layout.predictor {
        TiffPredictor::Horizontal => match layout.bits_per_sample {
            8 => 1usize,
            16 => 2,
            32 => 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("TIFF horizontal predictor is unsupported for {other}-bit samples"),
                    None,
                ));
            }
        },
        TiffPredictor::FloatingPoint => match layout.bits_per_sample {
            16 => 2usize,
            24 => 3,
            32 => 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("TIFF floating-point predictor is unsupported for {other}-bit samples"),
                    None,
                ));
            }
        },
        TiffPredictor::None => {
            return Err(ImgError::malformed(
                "validate_tiff_predictor_buf requires Predictor 2 or 3",
                None,
            ));
        }
    };
    if layout.stride_samples == 0 && layout.row_width > 0 && layout.rows > 0 {
        return Err(ImgError::malformed(
            "TIFF predictor stride_samples must be > 0",
            None,
        ));
    }
    let row_samples = layout
        .row_width
        .checked_mul(layout.stride_samples)
        .ok_or_else(|| {
            ImgError::overflow(
                "tiff_predictor_row_samples",
                Some(layout.row_width as u64),
                Some(layout.stride_samples as u64),
            )
        })?;
    let row_bytes = row_samples.checked_mul(bps).ok_or_else(|| {
        ImgError::overflow(
            "tiff_predictor_row_bytes",
            Some(row_samples as u64),
            Some(bps as u64),
        )
    })?;
    let expected = row_bytes.checked_mul(layout.rows).ok_or_else(|| {
        ImgError::overflow(
            "tiff_predictor_buf_bytes",
            Some(row_bytes as u64),
            Some(layout.rows as u64),
        )
    })?;
    if buf_len != expected {
        return Err(ImgError::malformed_bounds(
            "TIFF predictor buffer byte count does not match row geometry",
            None,
            expected as u64,
            buf_len as u64,
        ));
    }
    Ok((bps, row_bytes))
}

fn ensure_row_scratch(
    row_scratch: &mut Vec<u8>,
    row_bytes: usize,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if row_scratch.len() < row_bytes {
        budget.check_alloc_bytes(row_bytes as u64)?;
        let extra = row_bytes - row_scratch.len();
        if row_bytes > row_scratch.capacity() && row_scratch.try_reserve_exact(extra).is_err() {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                row_bytes as u64,
            ));
        }
        row_scratch.resize(row_bytes, 0);
    }
    Ok(())
}

/// Undo horizontal differencing (`Predictor = 2`) in place on a row of unpacked
/// `u16` samples (used for packed `9..=15`-bit DNG rows with modulo-`2^16` wrap).
#[inline]
pub fn tiff_unpredict_horizontal_u16_row(row: &mut [u16], stride_samples: usize) {
    if stride_samples == 0 {
        return;
    }
    for i in stride_samples..row.len() {
        row[i] = row[i].wrapping_add(row[i - stride_samples]);
    }
}

/// Apply horizontal differencing (`Predictor = 2`) in place on a row of unpacked
/// `u16` samples (exact inverse of [`tiff_unpredict_horizontal_u16_row`]).
#[inline]
pub fn tiff_predict_horizontal_u16_row(row: &mut [u16], stride_samples: usize) {
    if stride_samples == 0 {
        return;
    }
    for i in (stride_samples..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - stride_samples]);
    }
}

#[inline]
fn unpredict_horizontal_row_scalar(row: &mut [u8], bps: usize, stride: usize) {
    match (bps, stride) {
        (1, 1) => {
            let mut acc = 0u8;
            for b in row.iter_mut() {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        (1, _) => {
            for i in stride..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride]);
            }
        }
        (2, 1) => {
            let mut acc = 0u16;
            for s in row.as_chunks_mut::<2>().0 {
                acc = acc.wrapping_add(u16::from_ne_bytes(*s));
                *s = acc.to_ne_bytes();
            }
        }
        (2, _) => {
            let samples = row.as_chunks_mut::<2>().0;
            for i in stride..samples.len() {
                let prev = u16::from_ne_bytes(samples[i - stride]);
                let cur = u16::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_add(prev).to_ne_bytes();
            }
        }
        (_, 1) => {
            let mut acc = 0u32;
            for s in row.as_chunks_mut::<4>().0 {
                acc = acc.wrapping_add(u32::from_ne_bytes(*s));
                *s = acc.to_ne_bytes();
            }
        }
        _ => {
            let samples = row.as_chunks_mut::<4>().0;
            for i in stride..samples.len() {
                let prev = u32::from_ne_bytes(samples[i - stride]);
                let cur = u32::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_add(prev).to_ne_bytes();
            }
        }
    }
}

#[inline]
fn predict_horizontal_row_scalar(row: &mut [u8], bps: usize, stride: usize) {
    match bps {
        1 => {
            for i in (stride..row.len()).rev() {
                row[i] = row[i].wrapping_sub(row[i - stride]);
            }
        }
        2 => {
            let samples = row.as_chunks_mut::<2>().0;
            for i in (stride..samples.len()).rev() {
                let prev = u16::from_ne_bytes(samples[i - stride]);
                let cur = u16::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_sub(prev).to_ne_bytes();
            }
        }
        _ => {
            let samples = row.as_chunks_mut::<4>().0;
            for i in (stride..samples.len()).rev() {
                let prev = u32::from_ne_bytes(samples[i - stride]);
                let cur = u32::from_ne_bytes(samples[i]);
                samples[i] = cur.wrapping_sub(prev).to_ne_bytes();
            }
        }
    }
}

#[inline]
fn unpredict_fp_row_scalar(row: &mut [u8], scratch: &mut [u8], bps: usize, stride: usize) {
    let row_bytes = row.len();
    let row_samples = row_bytes / bps;
    if stride == 1 {
        let mut acc = 0u8;
        for (d, &s) in scratch.iter_mut().zip(row.iter()) {
            acc = acc.wrapping_add(s);
            *d = acc;
        }
    } else {
        scratch.copy_from_slice(row);
        for i in stride..row_bytes {
            scratch[i] = scratch[i].wrapping_add(scratch[i - stride]);
        }
    }
    match bps {
        2 => {
            let p0 = &scratch[..row_samples];
            let p1 = &scratch[row_samples..row_bytes];
            for (s, dst) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *dst = u16::from_be_bytes([p0[s], p1[s]]).to_ne_bytes();
            }
        }
        3 => {
            let p0 = &scratch[..row_samples];
            let p1 = &scratch[row_samples..2 * row_samples];
            let p2 = &scratch[2 * row_samples..row_bytes];
            for (s, dst) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *dst = if cfg!(target_endian = "big") {
                    [p0[s], p1[s], p2[s]]
                } else {
                    [p2[s], p1[s], p0[s]]
                };
            }
        }
        _ => {
            let p0 = &scratch[..row_samples];
            let p1 = &scratch[row_samples..2 * row_samples];
            let p2 = &scratch[2 * row_samples..3 * row_samples];
            let p3 = &scratch[3 * row_samples..row_bytes];
            for (s, dst) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *dst = u32::from_be_bytes([p0[s], p1[s], p2[s], p3[s]]).to_ne_bytes();
            }
        }
    }
}

#[inline]
fn predict_fp_row_scalar(row: &mut [u8], scratch: &mut [u8], bps: usize, stride: usize) {
    let row_bytes = row.len();
    let row_samples = row_bytes / bps;
    match bps {
        2 => {
            let (p0, p1) = scratch.split_at_mut(row_samples);
            for (s, src) in row.as_chunks::<2>().0.iter().enumerate() {
                let be = u16::from_ne_bytes(*src).to_be_bytes();
                p0[s] = be[0];
                p1[s] = be[1];
            }
        }
        3 => {
            let (p0, rest) = scratch.split_at_mut(row_samples);
            let (p1, p2) = rest.split_at_mut(row_samples);
            for (s, src) in row.as_chunks::<3>().0.iter().enumerate() {
                if cfg!(target_endian = "big") {
                    p0[s] = src[0];
                    p1[s] = src[1];
                    p2[s] = src[2];
                } else {
                    p0[s] = src[2];
                    p1[s] = src[1];
                    p2[s] = src[0];
                }
            }
        }
        _ => {
            let (p0, rest) = scratch.split_at_mut(row_samples);
            let (p1, rest) = rest.split_at_mut(row_samples);
            let (p2, p3) = rest.split_at_mut(row_samples);
            for (s, src) in row.as_chunks::<4>().0.iter().enumerate() {
                let be = u32::from_ne_bytes(*src).to_be_bytes();
                p0[s] = be[0];
                p1[s] = be[1];
                p2[s] = be[2];
                p3[s] = be[3];
            }
        }
    }
    let head = stride.min(row_bytes);
    row[..head].copy_from_slice(&scratch[..head]);
    for i in head..row_bytes {
        row[i] = scratch[i].wrapping_sub(scratch[i - stride]);
    }
}

/// Undo TIFF predictor (`1`/`2`/`3`) and convert `buf` into native-endian samples in place.
///
/// For `Predictor = 3` (Adobe TIFF Technical Note 3), performs byte-wise horizontal prefix
/// summation with stride `layout.stride_samples` followed by big-endian byte-plane unshuffling
/// (independent of `layout.big_endian`). When `simd_enabled` is `true` and `libimg-io` is
/// compiled with `feature = "simd"`, dispatches row kernels to `libimg-simd`.
pub fn tiff_unpredict_and_fix_endian(
    buf: &mut [u8],
    layout: TiffPredictorLayout,
    row_scratch: &mut Vec<u8>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    match layout.predictor {
        TiffPredictor::None => {
            #[cfg(feature = "simd")]
            if simd_enabled && layout.bits_per_sample == 16 && layout.big_endian {
                libimg_simd::swap_u16_be_ne(buf);
                return Ok(());
            }
            tiff_swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            Ok(())
        }
        TiffPredictor::Horizontal => {
            let (bps, row_bytes) = validate_tiff_predictor_buf(layout, buf.len())?;
            if row_bytes == 0 || layout.rows == 0 {
                return Ok(());
            }
            #[cfg(feature = "simd")]
            if simd_enabled && bps == 2 && layout.big_endian {
                libimg_simd::swap_u16_be_ne(buf);
            } else {
                tiff_swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            }
            #[cfg(not(feature = "simd"))]
            tiff_swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            let stride = layout.stride_samples;
            for row in buf.chunks_exact_mut(row_bytes) {
                #[cfg(feature = "simd")]
                if simd_enabled {
                    libimg_simd::tiff_unpredict_horizontal_row(row, bps, stride);
                    continue;
                }
                #[cfg(not(feature = "simd"))]
                let _ = simd_enabled;
                unpredict_horizontal_row_scalar(row, bps, stride);
            }
            Ok(())
        }
        TiffPredictor::FloatingPoint => {
            let (bps, row_bytes) = validate_tiff_predictor_buf(layout, buf.len())?;
            if row_bytes == 0 || layout.rows == 0 {
                return Ok(());
            }
            ensure_row_scratch(row_scratch, row_bytes, budget)?;
            let scratch = &mut row_scratch[..row_bytes];
            let stride = layout.stride_samples;
            for row in buf.chunks_exact_mut(row_bytes) {
                #[cfg(feature = "simd")]
                if simd_enabled {
                    libimg_simd::tiff_unpredict_fp_row(row, scratch, bps, stride);
                    continue;
                }
                #[cfg(not(feature = "simd"))]
                let _ = simd_enabled;
                unpredict_fp_row_scalar(row, scratch, bps, stride);
            }
            Ok(())
        }
    }
}

/// Apply TIFF predictor (`1`/`2`/`3`) to native-endian samples in `buf` and convert to
/// `layout.big_endian` wire order in place (exact inverse of [`tiff_unpredict_and_fix_endian`]).
pub fn tiff_predict_and_fix_endian(
    buf: &mut [u8],
    layout: TiffPredictorLayout,
    row_scratch: &mut Vec<u8>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    match layout.predictor {
        TiffPredictor::None => {
            #[cfg(feature = "simd")]
            if simd_enabled && layout.bits_per_sample == 16 && layout.big_endian {
                libimg_simd::swap_u16_be_ne(buf);
                return Ok(());
            }
            tiff_swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            Ok(())
        }
        TiffPredictor::Horizontal => {
            let (bps, row_bytes) = validate_tiff_predictor_buf(layout, buf.len())?;
            if row_bytes == 0 || layout.rows == 0 {
                return Ok(());
            }
            let stride = layout.stride_samples;
            for row in buf.chunks_exact_mut(row_bytes) {
                #[cfg(feature = "simd")]
                if simd_enabled {
                    libimg_simd::tiff_predict_horizontal_row(row, bps, stride);
                    continue;
                }
                #[cfg(not(feature = "simd"))]
                let _ = simd_enabled;
                predict_horizontal_row_scalar(row, bps, stride);
            }
            #[cfg(feature = "simd")]
            if simd_enabled && bps == 2 && layout.big_endian {
                libimg_simd::swap_u16_be_ne(buf);
            } else {
                tiff_swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            }
            #[cfg(not(feature = "simd"))]
            tiff_swap_endian_if_needed(buf, layout.bits_per_sample, layout.big_endian);
            Ok(())
        }
        TiffPredictor::FloatingPoint => {
            let (bps, row_bytes) = validate_tiff_predictor_buf(layout, buf.len())?;
            if row_bytes == 0 || layout.rows == 0 {
                return Ok(());
            }
            ensure_row_scratch(row_scratch, row_bytes, budget)?;
            let scratch = &mut row_scratch[..row_bytes];
            let stride = layout.stride_samples;
            for row in buf.chunks_exact_mut(row_bytes) {
                #[cfg(feature = "simd")]
                if simd_enabled {
                    libimg_simd::tiff_predict_fp_row(row, scratch, bps, stride);
                    continue;
                }
                #[cfg(not(feature = "simd"))]
                let _ = simd_enabled;
                predict_fp_row_scalar(row, scratch, bps, stride);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_and_f24_ieee_roundtrip_and_edge_cases() {
        for h in 0u16..=u16::MAX {
            let f = f16_to_f32(h);
            let back = f32_to_f16_bits(f);
            if (h & 0x7fff) > 0x7c00 {
                assert!(f.is_nan());
                assert_eq!(back, h | 0x0200);
            } else {
                assert_eq!(back, h, "f16 roundtrip failed for {h:#06x}");
            }
        }

        // All 24-bit zeros & subnormals (both signs).
        for sign in [0u32, 0x0080_0000] {
            for m in 0u32..=0xffff {
                let h = sign | m;
                let f = f24_to_f32(h);
                assert_eq!(f32_to_f24_bits(f), h, "f24 subnormal {h:#08x}");
            }
            for exp in 1u32..=126 {
                for m in [0u32, 1, 2, 0x00ff, 0x7fff, 0x8000, 0xfffe, 0xffff] {
                    let h = sign | (exp << 16) | m;
                    let f = f24_to_f32(h);
                    assert!(f.is_finite());
                    assert_eq!(f32_to_f24_bits(f), h, "f24 normal {h:#08x}");
                }
            }
            let inf = sign | 0x007f_0000;
            assert!(f24_to_f32(inf).is_infinite());
            assert_eq!(f32_to_f24_bits(f24_to_f32(inf)), inf);
            for m in [1u32, 0x1234, 0x8000, 0xffff] {
                let nan = sign | 0x007f_0000 | m;
                let f = f24_to_f32(nan);
                assert!(f.is_nan());
                assert_eq!(f32_to_f24_bits(f), nan | 0x0000_8000);
            }
        }
        assert_eq!(f24_to_f32(0x3f_0000), 1.0);
        assert_eq!(f24_to_f32(0xbf_0000), -1.0);
        assert_eq!(f24_to_f32(0x80_0000).to_bits(), (-0.0_f32).to_bits());
        // Round-to-nearest-ties-to-even at subnormal & normal boundaries.
        assert_eq!(f32_to_f24_bits(f32::from_bits(0x1800_0000)), 0);
        assert_eq!(f32_to_f24_bits(f32::from_bits(0x1800_0001)), 1);
        assert_eq!(f32_to_f24_bits(f32::from_bits(0x207f_ffff)), 0x0001_0000);
        assert_eq!(f32_to_f24_bits(f32::from_bits(0x5f7f_ffc0)), 0x007f_0000);
        assert_eq!(f32_to_f24_bits(f32::from_bits(0x5f7f_ffbf)), 0x007e_ffff);
        assert_eq!(f32_to_f24_bits(1.0e30), 0x007f_0000);
    }

    #[test]
    fn tiff_predictors_roundtrip_and_reject_bad_geometry() {
        let budget = ResourceBudget::default();
        let mut scratch = Vec::new();
        for (pred, bits_list) in [
            (TiffPredictor::None, &[8u16, 16, 24, 32][..]),
            (TiffPredictor::Horizontal, &[8, 16, 32][..]),
            (TiffPredictor::FloatingPoint, &[16, 24, 32][..]),
        ] {
            for &bits in bits_list {
                let bps = usize::from(bits / 8);
                for stride in [1usize, 3, 4] {
                    for big_endian in [false, true] {
                        let (w, h) = (37usize, 3usize);
                        let orig: Vec<u8> = (0..w * h * stride * bps)
                            .map(|i| ((i * 73 + 19) & 0xff) as u8)
                            .collect();
                        let layout = TiffPredictorLayout {
                            row_width: w,
                            rows: h,
                            stride_samples: stride,
                            bits_per_sample: bits,
                            predictor: pred,
                            big_endian,
                        };
                        let mut safe_buf = orig.clone();
                        let mut simd_buf = orig.clone();
                        tiff_predict_and_fix_endian(
                            &mut safe_buf,
                            layout,
                            &mut scratch,
                            &budget,
                            false,
                        )
                        .unwrap();
                        tiff_predict_and_fix_endian(
                            &mut simd_buf,
                            layout,
                            &mut scratch,
                            &budget,
                            true,
                        )
                        .unwrap();
                        assert_eq!(safe_buf, simd_buf);
                        tiff_unpredict_and_fix_endian(
                            &mut safe_buf,
                            layout,
                            &mut scratch,
                            &budget,
                            false,
                        )
                        .unwrap();
                        tiff_unpredict_and_fix_endian(
                            &mut simd_buf,
                            layout,
                            &mut scratch,
                            &budget,
                            true,
                        )
                        .unwrap();
                        assert_eq!(safe_buf, orig);
                        assert_eq!(simd_buf, orig);
                    }
                }
            }
        }

        // Mismatched row byte count and zero stride rejected cleanly.
        let bad_layout = TiffPredictorLayout {
            row_width: 4,
            rows: 2,
            stride_samples: 3,
            bits_per_sample: 24,
            predictor: TiffPredictor::FloatingPoint,
            big_endian: false,
        };
        let mut wrong = vec![0u8; 4 * 2 * 3 * 3 - 1];
        assert!(
            tiff_unpredict_and_fix_endian(&mut wrong, bad_layout, &mut scratch, &budget, false)
                .is_err()
        );
        let mut too_long = vec![0u8; 4 * 2 * 3 * 3 + 1];
        assert!(
            tiff_unpredict_and_fix_endian(&mut too_long, bad_layout, &mut scratch, &budget, false)
                .is_err()
        );
        let tight = ResourceBudget {
            max_live_bytes: 16,
            ..ResourceBudget::default()
        };
        let mut ok_buf = vec![0u8; 4 * 2 * 3 * 3];
        let mut fresh_scratch = Vec::new();
        assert!(
            tiff_unpredict_and_fix_endian(
                &mut ok_buf,
                bad_layout,
                &mut fresh_scratch,
                &tight,
                false
            )
            .is_err()
        );
        assert!(TiffPredictor::from_tag(2, 24).is_err());
        assert!(TiffPredictor::from_tag(3, 8).is_err());
        assert!(TiffPredictor::from_tag(4, 16).is_err());
    }
}
