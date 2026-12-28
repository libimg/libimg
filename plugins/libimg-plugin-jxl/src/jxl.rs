// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust, clean-room JPEG XL header and container inspection (ISO/IEC 18181-1 / 18181-2).
//!
//! Handles both bare `0xFF 0x0A` codestreams and ISOBMFF `JXL ` containers (`jxlc` and
//! sequential `jxlp` partial codestream boxes) without allocating pixel buffers or spawning
//! external tools.

use std::collections::BTreeSet;
use std::time::Instant;

use crate::{PluginError, WireBudget, check_deadline};

/// Two-byte bare JPEG XL codestream signature (ISO/IEC 18181-1 §A.1).
pub const JXL_CODESTREAM_MAGIC: [u8; 2] = [0xFF, 0x0A];

/// Twelve-byte ISO BMFF JPEG XL container signature box (ISO/IEC 18181-2 §A.2.1).
pub const JXL_CONTAINER_MAGIC: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// `LIPC` v1 wire tag for `ContainerKind::Jxl`.
pub const CONTAINER_KIND_JXL: u8 = 8;

/// Maximum ISOBMFF boxes inspected per container (matches `ResourceBudget::default()`).
const MAX_CONTAINER_BOXES: u64 = 2048;

/// Maximum nested ISOBMFF box depth (matches `ResourceBudget::strict()`).
const MAX_CONTAINER_DEPTH: u32 = 32;

/// Standard 20-byte ISO/IEC 18181-2 `ftyp` box (`jxl `, minor 0, compat `jxl `).
const JXL_FTYP_BOX: [u8; 20] = [
    0x00, 0x00, 0x00, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0x00, 0x00, 0x00, 0x00,
    b'j', b'x', b'l', b' ',
];

/// Maximum codestream prefix bytes accumulated across `jxlc`/`jxlp` to parse `SizeHeader`
/// (at most 11 bytes) and `ImageMetadata` (ISO/IEC 18181-1 §A.3).
const MAX_CODESTREAM_PREFIX: usize = 512;

/// Cap on extra channels walked while inspecting `ImageMetadata` from the bounded prefix.
const MAX_PREFIX_EXTRA_CHANNELS: u32 = 256;

/// Conservative 4-byte-per-pixel estimate matching host `preflight_jxl_codestream`.
const PREFLIGHT_ESTIMATED_BPP: u64 = 4;

/// Inspection strictness for [`inspect_jxl`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScanMode {
    /// Prefix-tolerant `OP_PREFLIGHT` (may receive a leading `<= 64 KiB` header window).
    /// Checks `pixels * 4 <= budget.max_response_bytes` when dimensions are present.
    Preflight,
    /// Complete-stream `OP_DECODE` pre-check (rejects truncated boxes, missing `ftyp`,
    /// missing codestream, and unterminated `jxlp` sequences). Caller enforces the exact
    /// 1 B/px pre-spawn and post-spawn `max_response_bytes` and ratio bounds.
    Decode,
    /// Complete-stream verification of `cjxl`-produced output bytes.
    VerifyEncoded,
}

impl ScanMode {
    const fn is_complete(self) -> bool {
        !matches!(self, Self::Preflight)
    }

    const fn check_estimated_live(self) -> bool {
        matches!(self, Self::Preflight)
    }
}

/// Parsed subset of ISO/IEC 18181-1 §A.3 `ImageMetadata`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlImageMetadata {
    /// EXIF-compatible orientation in `1..=8`.
    pub orientation: u8,
    pub have_animation: bool,
    pub is_float: bool,
    pub bits_per_sample: u8,
    pub exp_bits: u8,
    pub has_alpha: bool,
    pub is_gray: bool,
    pub xyb_encoded: bool,
    pub want_icc: bool,
}

/// Summary returned by [`inspect_jxl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlInspection {
    pub dims: Option<(u32, u32)>,
    pub image_meta: Option<JxlImageMetadata>,
    /// Byte range `(start, end)` inside `src` of the first top-level uncompressed
    /// `Exif` box TIFF payload (after the 4-byte `tiff_header_offset` and padding).
    pub exif_range: Option<(usize, usize)>,
    pub estimated_live_bytes: u64,
    pub metadata_bytes: u64,
    pub boxes_inspected: u64,
    pub has_gain_map: bool,
}

/// Return `true` when `head` begins with either the bare JXL codestream or `JXL ` container magic.
pub fn is_jxl_magic(head: &[u8]) -> bool {
    head.starts_with(&JXL_CODESTREAM_MAGIC) || head.starts_with(&JXL_CONTAINER_MAGIC)
}

/// Inspect a bare JXL codestream or ISOBMFF `JXL ` container under `budget` and `deadline`.
pub fn inspect_jxl(
    src: &[u8],
    budget: &WireBudget,
    mode: ScanMode,
    deadline: Instant,
) -> Result<JxlInspection, PluginError> {
    check_deadline(deadline, budget.max_wall_ms)?;
    if src.starts_with(&JXL_CONTAINER_MAGIC) {
        return inspect_container(src, budget, mode, deadline);
    }
    if src.starts_with(&JXL_CODESTREAM_MAGIC) {
        let (width, height) = match parse_size_header(src) {
            Ok(dims) => dims,
            Err(SizeHeaderError::Truncated) => {
                return Err(PluginError::malformed(
                    "truncated JXL codestream SizeHeader",
                ));
            }
            Err(SizeHeaderError::InvalidMagic) => {
                return Err(PluginError::malformed("invalid JXL codestream signature"));
            }
            Err(SizeHeaderError::Overflow) => {
                return Err(PluginError::budget("JXL SizeHeader dimension overflow"));
            }
        };
        let estimated_live_bytes = validate_dims(width, height, budget, mode)?;
        let prefix_len = src.len().min(MAX_CODESTREAM_PREFIX);
        let image_meta = parse_codestream_image_metadata(&src[..prefix_len]);
        return Ok(JxlInspection {
            dims: Some((width, height)),
            image_meta,
            exif_range: None,
            estimated_live_bytes,
            metadata_bytes: 0,
            boxes_inspected: 1,
            has_gain_map: false,
        });
    }
    Err(PluginError::malformed(
        "input is neither a bare JXL codestream nor a JXL ISOBMFF container",
    ))
}

fn validate_dims(
    width: u32,
    height: u32,
    budget: &WireBudget,
    mode: ScanMode,
) -> Result<u64, PluginError> {
    let pixels = budget.check_dimensions(width, height)?;
    let estimated = pixels
        .checked_mul(PREFLIGHT_ESTIMATED_BPP)
        .ok_or_else(|| PluginError::budget("JXL estimated live byte count overflow"))?;
    if mode.check_estimated_live() && estimated > budget.max_response_bytes {
        return Err(PluginError::budget(format!(
            "JXL estimated live bytes {estimated} exceed max_response_bytes {}",
            budget.max_response_bytes
        )));
    }
    Ok(estimated)
}

enum SizeHeaderError {
    InvalidMagic,
    Truncated,
    Overflow,
}

/// Parse a bare JXL `0xFF 0x0A` signature and `SizeHeader` (ISO/IEC 18181-1 §A.2).
fn parse_size_header(src: &[u8]) -> Result<(u32, u32), SizeHeaderError> {
    if let Some(&b0) = src.first()
        && b0 != JXL_CODESTREAM_MAGIC[0]
    {
        return Err(SizeHeaderError::InvalidMagic);
    }
    if let Some(&b1) = src.get(1)
        && b1 != JXL_CODESTREAM_MAGIC[1]
    {
        return Err(SizeHeaderError::InvalidMagic);
    }
    if src.len() < 4 {
        return Err(SizeHeaderError::Truncated);
    }

    let mut br = LsbBitReader::new(&src[2..]);
    read_size_header_bits(&mut br)
}

fn read_size_header_bits(br: &mut LsbBitReader<'_>) -> Result<(u32, u32), SizeHeaderError> {
    let div8 = br.read_bits(1)? == 1;
    let height = if div8 {
        (br.read_bits(5)? + 1) * 8
    } else {
        read_jxl_u32(br, [9, 13, 18, 30])?
    };
    let ratio = br.read_bits(3)?;
    let width_u64 = match ratio {
        0 => {
            if div8 {
                u64::from((br.read_bits(5)? + 1) * 8)
            } else {
                u64::from(read_jxl_u32(br, [9, 13, 18, 30])?)
            }
        }
        1 => u64::from(height),
        2 => u64::from(height) * 12 / 10,
        3 => u64::from(height) * 4 / 3,
        4 => u64::from(height) * 3 / 2,
        5 => u64::from(height) * 16 / 9,
        6 => u64::from(height) * 5 / 4,
        _ => u64::from(height) * 2,
    };
    let width = u32::try_from(width_u64).map_err(|_| SizeHeaderError::Overflow)?;
    Ok((width, height))
}

fn read_jxl_u32(br: &mut LsbBitReader<'_>, bits: [u8; 4]) -> Result<u32, SizeHeaderError> {
    let sel = br.read_bits(2)? as usize;
    let val = br.read_bits(bits[sel])?;
    val.checked_add(1).ok_or(SizeHeaderError::Overflow)
}

/// General ISO/IEC 18181-1 `U32(d0, d1, d2, d3)` where each entry is `(offset, extra_bits)`.
fn read_u32_dist(br: &mut LsbBitReader<'_>, dist: [(u32, u8); 4]) -> Option<u32> {
    let sel = br.read_bits(2).ok()? as usize;
    let (offset, bits) = dist[sel];
    let extra = if bits == 0 {
        0
    } else {
        br.read_bits(bits).ok()?
    };
    offset.checked_add(extra)
}

fn read_enum(br: &mut LsbBitReader<'_>) -> Option<u32> {
    read_u32_dist(br, [(0, 0), (1, 0), (2, 4), (18, 6)])
}

fn read_u64_jxl(br: &mut LsbBitReader<'_>) -> Option<u64> {
    match br.read_bits(2).ok()? {
        0 => Some(0),
        1 => Some(1 + u64::from(br.read_bits(4).ok()?)),
        2 => Some(17 + u64::from(br.read_bits(8).ok()?)),
        _ => {
            let mut val = u64::from(br.read_bits(12).ok()?);
            let mut shift = 12u32;
            while br.read_bool()? {
                if shift == 60 {
                    val |= u64::from(br.read_bits(4).ok()?) << 60;
                    break;
                }
                val |= u64::from(br.read_bits(8).ok()?) << shift;
                shift += 8;
            }
            Some(val)
        }
    }
}

/// Parse ISO/IEC 18181-1 §A.3.3 `BitDepth`, returning `(is_float, bits_per_sample, exp_bits)`.
fn read_bit_depth(br: &mut LsbBitReader<'_>) -> Option<(bool, u8, u8)> {
    let is_float = br.read_bool()?;
    if is_float {
        let bps = read_u32_dist(br, [(32, 0), (16, 0), (24, 0), (1, 6)])?;
        let exp = 1 + br.read_bits(4).ok()?;
        if bps > 32 || !(2..=8).contains(&exp) || bps < exp + 3 {
            return None;
        }
        Some((true, bps as u8, exp as u8))
    } else {
        let bps = read_u32_dist(br, [(8, 0), (10, 0), (12, 0), (1, 6)])?;
        if !(1..=31).contains(&bps) {
            return None;
        }
        Some((false, bps as u8, 0))
    }
}

fn skip_custom_xy(br: &mut LsbBitReader<'_>) -> Option<()> {
    const DIST: [(u32, u8); 4] = [(0, 19), (524_288, 19), (1_048_576, 20), (2_097_152, 21)];
    let _ = read_u32_dist(br, DIST)?;
    let _ = read_u32_dist(br, DIST)?;
    Some(())
}

fn skip_preview_header(br: &mut LsbBitReader<'_>) -> Option<()> {
    let div8 = br.read_bool()?;
    let read_dim = |b: &mut LsbBitReader<'_>| {
        if div8 {
            read_u32_dist(b, [(16, 0), (32, 0), (1, 5), (33, 9)])
        } else {
            read_u32_dist(b, [(1, 6), (65, 8), (321, 10), (1345, 12)])
        }
    };
    let _ = read_dim(br)?;
    let ratio = br.read_bits(3).ok()?;
    if ratio == 0 {
        let _ = read_dim(br)?;
    }
    Some(())
}

/// Best-effort clean-room parser for ISO/IEC 18181-1 §A.3 `ImageMetadata` immediately
/// following the `0xFF 0x0A` signature and `SizeHeader`.
///
/// Returns `None` when the prefix is truncated (for example a `SizeHeader`-only probe
/// window), carries unknown extensions, or fails strict field/enum validation (leaving
/// full codestream rejection to `djxl`).
fn parse_codestream_image_metadata(src: &[u8]) -> Option<JxlImageMetadata> {
    if src.len() < 4 || !src.starts_with(&JXL_CODESTREAM_MAGIC) {
        return None;
    }
    let mut br = LsbBitReader::new(&src[2..]);
    let _ = read_size_header_bits(&mut br).ok()?;

    let all_default = br.read_bool()?;
    if all_default {
        // Require at least the trailing `default_transform` bit so a bare
        // `SizeHeader`-only prefix is not misclassified.
        let _ = br.read_bool()?;
        return Some(JxlImageMetadata {
            orientation: 1,
            have_animation: false,
            is_float: false,
            bits_per_sample: 8,
            exp_bits: 0,
            has_alpha: false,
            is_gray: false,
            xyb_encoded: true,
            want_icc: false,
        });
    }

    let extra_fields = br.read_bool()?;
    let mut orientation = 1u8;
    let mut have_animation = false;
    if extra_fields {
        orientation = (br.read_bits(3).ok()? as u8) + 1;
        if br.read_bool()? {
            let _ = read_size_header_bits(&mut br).ok()?;
        }
        if br.read_bool()? {
            skip_preview_header(&mut br)?;
        }
        have_animation = br.read_bool()?;
        if have_animation {
            let _tps_num = read_u32_dist(&mut br, [(100, 0), (1000, 0), (1, 10), (1, 30)])?;
            let _tps_den = read_u32_dist(&mut br, [(1, 0), (1001, 0), (1, 8), (1, 10)])?;
            let _num_loops = read_u32_dist(&mut br, [(0, 0), (0, 3), (0, 16), (0, 32)])?;
            let _have_timecodes = br.read_bool()?;
        }
    }

    let (is_float, bits_per_sample, exp_bits) = read_bit_depth(&mut br)?;
    let _modular_16bit_buffers = br.read_bool()?;

    let num_extra = read_u32_dist(&mut br, [(0, 0), (1, 0), (2, 4), (1, 12)])?;
    if num_extra > MAX_PREFIX_EXTRA_CHANNELS {
        return None;
    }
    let mut has_alpha = false;
    for _ in 0..num_extra {
        if br.read_bool()? {
            has_alpha = true;
            continue;
        }
        let ec_type = read_enum(&mut br)?;
        if !matches!(ec_type, 0..=6 | 15 | 16) {
            return None;
        }
        let _ = read_bit_depth(&mut br)?;
        let dim_shift = read_u32_dist(&mut br, [(0, 0), (3, 0), (4, 0), (1, 3)])?;
        if dim_shift > 4 {
            return None;
        }
        let name_len = read_u32_dist(&mut br, [(0, 0), (0, 4), (16, 5), (48, 10)])?;
        br.skip_bits(usize::try_from(name_len).ok()?.checked_mul(8)?)?;
        match ec_type {
            0 => {
                let _alpha_associated = br.read_bool()?;
                has_alpha = true;
            }
            2 => br.skip_bits(64)?,
            5 => {
                let _cfa_channel = read_u32_dist(&mut br, [(1, 0), (0, 2), (3, 4), (19, 8)])?;
            }
            _ => {}
        }
    }

    let xyb_encoded = br.read_bool()?;

    // ColourEncoding (ISO/IEC 18181-1 §A.3.5).
    let ce_all_default = br.read_bool()?;
    let (want_icc, is_gray) = if ce_all_default {
        (false, false)
    } else {
        let want_icc = br.read_bool()?;
        let colour_space = read_enum(&mut br)?;
        if colour_space > 3 {
            return None;
        }
        if !want_icc {
            if colour_space != 2 {
                let white_point = read_enum(&mut br)?;
                match white_point {
                    1 | 10 | 11 => {}
                    2 => skip_custom_xy(&mut br)?,
                    _ => return None,
                }
                if colour_space != 1 {
                    let primaries = read_enum(&mut br)?;
                    match primaries {
                        1 | 9 | 11 => {}
                        2 => {
                            skip_custom_xy(&mut br)?;
                            skip_custom_xy(&mut br)?;
                            skip_custom_xy(&mut br)?;
                        }
                        _ => return None,
                    }
                }
            }
            if br.read_bool()? {
                let gamma = br.read_bits(24).ok()?;
                if !(1..=10_000_000).contains(&gamma) {
                    return None;
                }
            } else {
                let tf = read_enum(&mut br)?;
                if !matches!(tf, 1 | 2 | 8 | 13 | 16 | 17 | 18) {
                    return None;
                }
            }
            let rendering_intent = read_enum(&mut br)?;
            if rendering_intent > 3 {
                return None;
            }
        }
        (want_icc, colour_space == 1)
    };

    if extra_fields && !br.read_bool()? {
        // ToneMapping (ISO/IEC 18181-1 §A.3.6): intensity_target, min_nits,
        // relative_to_max_display, linear_below.
        br.skip_bits(32)?;
        let _ = br.read_bool()?;
        br.skip_bits(16)?;
    }

    // Extensions (ISO/IEC 18181-1 §A.3.7): reject non-zero unknown extensions.
    let extensions = read_u64_jxl(&mut br)?;
    if extensions != 0 {
        return None;
    }

    // Require `default_transform` bit to be present.
    let _default_transform = br.read_bool()?;

    Some(JxlImageMetadata {
        orientation,
        have_animation,
        is_float,
        bits_per_sample,
        exp_bits,
        has_alpha,
        is_gray,
        xyb_encoded,
        want_icc,
    })
}

/// Attach a raw TIFF `exif` payload as an ISO/IEC 18181-2 `Exif` box (`tiff_header_offset = 0`).
///
/// Bare `0xFF 0x0A` codestreams are wrapped in `JXL ` + `ftyp` + `jxlc` + `Exif`.
/// Existing `JXL ` containers have any trailing open-ended (`size == 0`) box closed to
/// its exact byte length before appending the `Exif` box.
pub fn attach_exif_box(
    mut encoded: Vec<u8>,
    exif: &[u8],
    max_output_bytes: u64,
) -> Result<Vec<u8>, PluginError> {
    if exif.is_empty() {
        return Ok(encoded);
    }
    let cap = max_output_bytes.min(u64::from(u32::MAX));
    let exif_box_len = (exif.len() as u64)
        .checked_add(12)
        .ok_or_else(|| PluginError::budget("JXL Exif box length overflow"))?;
    let exif_box_u32 = u32::try_from(exif_box_len)
        .map_err(|_| PluginError::budget("JXL Exif box exceeds u32::MAX"))?;

    if encoded.starts_with(&JXL_CODESTREAM_MAGIC) {
        let jxlc_len = (encoded.len() as u64)
            .checked_add(8)
            .ok_or_else(|| PluginError::budget("JXL jxlc box length overflow"))?;
        let total = (JXL_CONTAINER_MAGIC.len() as u64 + JXL_FTYP_BOX.len() as u64)
            .checked_add(jxlc_len)
            .and_then(|v| v.checked_add(exif_box_len))
            .ok_or_else(|| PluginError::budget("JXL container length overflow"))?;
        if total > cap {
            return Err(PluginError::budget(format!(
                "encoded JXL container with Exif ({total} bytes) exceeds cap {cap}"
            )));
        }
        let jxlc_u32 = u32::try_from(jxlc_len)
            .map_err(|_| PluginError::budget("JXL jxlc box exceeds u32::MAX"))?;
        let total_usize = usize::try_from(total)
            .map_err(|_| PluginError::budget("JXL container length exceeds usize"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(total_usize)
            .map_err(|_| PluginError::io("out of memory wrapping JXL Exif container"))?;
        out.extend_from_slice(&JXL_CONTAINER_MAGIC);
        out.extend_from_slice(&JXL_FTYP_BOX);
        out.extend_from_slice(&jxlc_u32.to_be_bytes());
        out.extend_from_slice(b"jxlc");
        out.extend_from_slice(&encoded);
        out.extend_from_slice(&exif_box_u32.to_be_bytes());
        out.extend_from_slice(b"Exif");
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(exif);
        return Ok(out);
    }

    if !encoded.starts_with(&JXL_CONTAINER_MAGIC) {
        return Err(PluginError::malformed(
            "cannot attach Exif box to non-JXL payload",
        ));
    }

    let total = (encoded.len() as u64)
        .checked_add(exif_box_len)
        .ok_or_else(|| PluginError::budget("JXL container length overflow"))?;
    if total > cap {
        return Err(PluginError::budget(format!(
            "encoded JXL container with Exif ({total} bytes) exceeds cap {cap}"
        )));
    }

    // Walk top-level boxes so a trailing size-0 (extend-to-EOF) box does not swallow `Exif`.
    let mut off = 0usize;
    let len = encoded.len();
    while off < len {
        let Some(hdr) = encoded.get(off..off + 8) else {
            return Err(PluginError::malformed(
                "truncated top-level box header in encoded JXL container",
            ));
        };
        let raw_size = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        if raw_size == 0 {
            let exact = u32::try_from(len - off)
                .map_err(|_| PluginError::budget("JXL EOF box exceeds u32::MAX"))?;
            encoded[off..off + 4].copy_from_slice(&exact.to_be_bytes());
            break;
        }
        let box_len = if raw_size == 1 {
            let Some(ext) = encoded.get(off + 8..off + 16) else {
                return Err(PluginError::malformed(
                    "truncated extended-size box header in encoded JXL container",
                ));
            };
            let big = u64::from_be_bytes([
                ext[0], ext[1], ext[2], ext[3], ext[4], ext[5], ext[6], ext[7],
            ]);
            if big < 16 {
                return Err(PluginError::malformed(
                    "invalid extended-size box length in encoded JXL container",
                ));
            }
            usize::try_from(big)
                .map_err(|_| PluginError::malformed("JXL box length exceeds container"))?
        } else if raw_size < 8 {
            return Err(PluginError::malformed(
                "invalid box length in encoded JXL container",
            ));
        } else {
            raw_size as usize
        };
        let Some(next) = off.checked_add(box_len) else {
            return Err(PluginError::malformed("JXL box offset overflow"));
        };
        if next > len {
            return Err(PluginError::malformed(
                "truncated top-level box in encoded JXL container",
            ));
        }
        off = next;
    }

    let add_usize = usize::try_from(exif_box_len)
        .map_err(|_| PluginError::budget("JXL Exif box length exceeds usize"))?;
    encoded
        .try_reserve_exact(add_usize)
        .map_err(|_| PluginError::io("out of memory appending JXL Exif box"))?;
    encoded.extend_from_slice(&exif_box_u32.to_be_bytes());
    encoded.extend_from_slice(b"Exif");
    encoded.extend_from_slice(&[0u8; 4]);
    encoded.extend_from_slice(exif);
    Ok(encoded)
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

    fn read_bits(&mut self, count: u8) -> Result<u32, SizeHeaderError> {
        let mut out = 0u32;
        for shift in 0..count {
            let Some(&byte) = self.data.get(self.byte_idx) else {
                return Err(SizeHeaderError::Truncated);
            };
            let bit = u32::from((byte >> self.bit_pos) & 1);
            out |= bit << shift;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_idx += 1;
            }
        }
        Ok(out)
    }

    fn read_bool(&mut self) -> Option<bool> {
        Some(self.read_bits(1).ok()? == 1)
    }

    fn skip_bits(&mut self, count: usize) -> Option<()> {
        let cur = self
            .byte_idx
            .checked_mul(8)?
            .checked_add(usize::from(self.bit_pos))?;
        let next = cur.checked_add(count)?;
        let total = self.data.len().checked_mul(8)?;
        if next > total {
            return None;
        }
        self.byte_idx = next / 8;
        self.bit_pos = (next % 8) as u8;
        Some(())
    }
}

struct BoxGuard {
    steps: u64,
    depth: u32,
    visited: BTreeSet<u64>,
}

impl BoxGuard {
    const fn new() -> Self {
        Self {
            steps: 0,
            depth: 0,
            visited: BTreeSet::new(),
        }
    }

    fn enter_box(
        &mut self,
        offset: u64,
        box_size: u64,
        header_bytes: u64,
    ) -> Result<(), PluginError> {
        if box_size < header_bytes {
            return Err(PluginError::malformed(format!(
                "JXL container box at offset {offset} smaller than header ({box_size} < {header_bytes})"
            )));
        }
        if offset.checked_add(box_size).is_none() {
            return Err(PluginError::malformed(format!(
                "JXL container box end offset overflow at offset {offset}"
            )));
        }
        let next_depth = self
            .depth
            .checked_add(1)
            .ok_or_else(|| PluginError::budget("JXL container nesting depth overflow"))?;
        if next_depth > MAX_CONTAINER_DEPTH {
            return Err(PluginError::budget(format!(
                "JXL container nesting depth {next_depth} exceeds limit {MAX_CONTAINER_DEPTH}"
            )));
        }
        if self.visited.contains(&offset) {
            return Err(PluginError::malformed(format!(
                "JXL container box cycle detected at offset {offset}"
            )));
        }
        let next_steps = self.steps.saturating_add(1);
        if next_steps > MAX_CONTAINER_BOXES {
            return Err(PluginError::budget(format!(
                "JXL container box count {next_steps} exceeds limit {MAX_CONTAINER_BOXES}"
            )));
        }
        self.visited.insert(offset);
        self.steps = next_steps;
        self.depth = next_depth;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
}

struct ContainerState<'a> {
    budget: &'a WireBudget,
    mode: ScanMode,
    deadline: Instant,
    guard: BoxGuard,
    saw_ftyp: bool,
    saw_jxll: bool,
    saw_jbrd: bool,
    saw_jxlc: bool,
    saw_jxlp: bool,
    jxlp_finished: bool,
    next_jxlp_idx: u32,
    in_meta: bool,
    in_metadata: bool,
    cs_prefix: Vec<u8>,
    dims: Option<(u32, u32)>,
    exif_range: Option<(usize, usize)>,
    estimated_live_bytes: u64,
    metadata_bytes: u64,
    has_gain_map: bool,
}

impl<'a> ContainerState<'a> {
    fn new(budget: &'a WireBudget, mode: ScanMode, deadline: Instant) -> Self {
        Self {
            budget,
            mode,
            deadline,
            guard: BoxGuard::new(),
            saw_ftyp: false,
            saw_jxll: false,
            saw_jbrd: false,
            saw_jxlc: false,
            saw_jxlp: false,
            jxlp_finished: false,
            next_jxlp_idx: 0,
            in_meta: false,
            in_metadata: false,
            cs_prefix: Vec::new(),
            dims: None,
            exif_range: None,
            estimated_live_bytes: 0,
            metadata_bytes: 0,
            has_gain_map: false,
        }
    }

    fn charge_metadata(&mut self, bytes: u64) -> Result<(), PluginError> {
        if self.in_metadata || bytes == 0 {
            return Ok(());
        }
        let next = self
            .metadata_bytes
            .checked_add(bytes)
            .ok_or_else(|| PluginError::budget("JXL container metadata byte count overflow"))?;
        if next > self.budget.max_metadata_bytes {
            return Err(PluginError::budget(format!(
                "JXL metadata bytes {next} exceed max_metadata_bytes {}",
                self.budget.max_metadata_bytes
            )));
        }
        self.metadata_bytes = next;
        Ok(())
    }

    fn feed_codestream(&mut self, chunk: &[u8], codestream_ended: bool) -> Result<(), PluginError> {
        let room = MAX_CODESTREAM_PREFIX.saturating_sub(self.cs_prefix.len());
        if room > 0 && !chunk.is_empty() {
            let take = chunk.len().min(room);
            self.cs_prefix.extend_from_slice(&chunk[..take]);
        }
        if self.dims.is_some() {
            return Ok(());
        }
        match parse_size_header(&self.cs_prefix) {
            Ok((width, height)) => {
                let est = validate_dims(width, height, self.budget, self.mode)?;
                self.dims = Some((width, height));
                self.estimated_live_bytes = self.estimated_live_bytes.max(est);
                Ok(())
            }
            Err(SizeHeaderError::InvalidMagic) => Err(PluginError::malformed(
                "JXL container codestream missing 0xFF 0x0A signature",
            )),
            Err(SizeHeaderError::Overflow) => {
                Err(PluginError::budget("JXL SizeHeader dimension overflow"))
            }
            Err(SizeHeaderError::Truncated) if codestream_ended => Err(PluginError::malformed(
                "truncated JXL SizeHeader inside container codestream",
            )),
            Err(SizeHeaderError::Truncated) => Ok(()),
        }
    }
}

struct BoxView<'a> {
    offset: u64,
    payload_offset: u64,
    box_type: [u8; 4],
    payload_len: u64,
    avail: &'a [u8],
    size_known: bool,
    complete: bool,
}

fn inspect_container(
    src: &[u8],
    budget: &WireBudget,
    mode: ScanMode,
    deadline: Instant,
) -> Result<JxlInspection, PluginError> {
    let mut state = ContainerState::new(budget, mode, deadline);
    scan_boxes(src, 0, mode.is_complete(), &mut state)?;

    if mode.is_complete() {
        if !state.saw_ftyp {
            return Err(PluginError::malformed("JXL container missing ftyp box"));
        }
        if !state.saw_jxlc && !state.saw_jxlp {
            return Err(PluginError::malformed(
                "JXL container missing jxlc or jxlp codestream box",
            ));
        }
        if state.saw_jxlp && !state.jxlp_finished {
            return Err(PluginError::malformed(
                "unterminated JXL jxlp sequence (missing final-box flag)",
            ));
        }
        if state.dims.is_none() {
            return Err(PluginError::malformed(
                "truncated JXL SizeHeader inside container codestream",
            ));
        }
    }

    let image_meta = if state.dims.is_some() {
        parse_codestream_image_metadata(&state.cs_prefix)
    } else {
        None
    };
    Ok(JxlInspection {
        dims: state.dims,
        image_meta,
        exif_range: state.exif_range,
        estimated_live_bytes: state.estimated_live_bytes,
        metadata_bytes: state.metadata_bytes,
        boxes_inspected: state.guard.steps,
        has_gain_map: state.has_gain_map,
    })
}

fn scan_boxes(
    buf: &[u8],
    base_offset: u64,
    is_complete: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    let mut pos = 0usize;
    while pos < buf.len() {
        if state.guard.steps.is_multiple_of(256) {
            check_deadline(state.deadline, state.budget.max_wall_ms)?;
        }
        let rem = &buf[pos..];
        if rem.len() < 8 {
            if is_complete {
                return Err(PluginError::malformed("truncated JXL container box header"));
            }
            break;
        }
        let box_offset = base_offset
            .checked_add(pos as u64)
            .ok_or_else(|| PluginError::malformed("JXL container box offset overflow"))?;
        let size32 = u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]);
        let box_type = [rem[4], rem[5], rem[6], rem[7]];

        let (box_size, header_len) = if size32 == 1 {
            if rem.len() < 16 {
                if is_complete {
                    return Err(PluginError::malformed(
                        "truncated JXL container extended box size",
                    ));
                }
                break;
            }
            let large = u64::from_be_bytes([
                rem[8], rem[9], rem[10], rem[11], rem[12], rem[13], rem[14], rem[15],
            ]);
            (large, 16usize)
        } else if size32 == 0 {
            (rem.len() as u64, 8usize)
        } else {
            (u64::from(size32), 8usize)
        };

        state
            .guard
            .enter_box(box_offset, box_size, header_len as u64)?;
        let payload_len = box_size - header_len as u64;
        let after_hdr = &rem[header_len..];
        let truncated = (after_hdr.len() as u64) < payload_len;
        if truncated && is_complete {
            state.guard.leave();
            return Err(PluginError::malformed(format!(
                "truncated JXL container box payload at offset {box_offset} (expected {payload_len}, available {})",
                after_hdr.len()
            )));
        }

        let avail_len = if truncated {
            after_hdr.len()
        } else {
            usize::try_from(payload_len)
                .map_err(|_| PluginError::malformed("JXL container box length exceeds usize"))?
        };
        let size_known = size32 != 0 || is_complete;
        let view = BoxView {
            offset: box_offset,
            payload_offset: box_offset + header_len as u64,
            box_type,
            payload_len,
            avail: &after_hdr[..avail_len],
            size_known,
            complete: !truncated && size_known,
        };

        let res = inspect_box(&view, state);
        state.guard.leave();
        res?;

        if truncated || size32 == 0 {
            break;
        }
        pos += header_len + avail_len;
    }
    Ok(())
}

fn inspect_box(view: &BoxView<'_>, state: &mut ContainerState<'_>) -> Result<(), PluginError> {
    let top_level = state.guard.depth == 1;
    if top_level && view.offset > 0 && !state.saw_ftyp && &view.box_type != b"ftyp" {
        return Err(PluginError::malformed(
            "JXL container must place ftyp box immediately after signature box",
        ));
    }

    match &view.box_type {
        b"JXL " => {
            if !top_level || view.offset != 0 {
                return Err(PluginError::malformed(
                    "unexpected duplicate or nested JXL signature box",
                ));
            }
        }
        b"ftyp" => inspect_ftyp(view, top_level, state)?,
        b"jxll" => {
            if !top_level || state.saw_jxll {
                return Err(PluginError::malformed(
                    "unexpected duplicate or nested JXL jxll box",
                ));
            }
            if view.size_known && view.payload_len != 1 {
                return Err(PluginError::malformed(
                    "JXL jxll codestream level box must have a 1-byte payload",
                ));
            }
            if let Some(&0) = view.avail.first() {
                return Err(PluginError::malformed("invalid JXL jxll level 0"));
            }
            state.saw_jxll = true;
        }
        b"jxlc" => inspect_jxlc(view, top_level, state)?,
        b"jxlp" => inspect_jxlp(view, top_level, state)?,
        b"Exif" => {
            state.charge_metadata(view.payload_len)?;
            if view.size_known && view.payload_len < 4 {
                return Err(PluginError::malformed("truncated JXL Exif box"));
            }
            if view.size_known && view.avail.len() >= 4 {
                let tiff_off = u32::from_be_bytes([
                    view.avail[0],
                    view.avail[1],
                    view.avail[2],
                    view.avail[3],
                ]);
                let tiff_start_rel = 4u64 + u64::from(tiff_off);
                if tiff_start_rel > view.payload_len {
                    return Err(PluginError::malformed(
                        "JXL Exif tiff_header_offset exceeds box payload",
                    ));
                }
                if top_level
                    && view.complete
                    && state.exif_range.is_none()
                    && tiff_start_rel < view.payload_len
                    && let (Some(s), Some(e)) = (
                        view.payload_offset
                            .checked_add(tiff_start_rel)
                            .and_then(|v| usize::try_from(v).ok()),
                        view.payload_offset
                            .checked_add(view.payload_len)
                            .and_then(|v| usize::try_from(v).ok()),
                    )
                {
                    state.exif_range = Some((s, e));
                }
            }
        }
        b"brob" => {
            state.charge_metadata(view.payload_len)?;
            if view.size_known && view.payload_len < 4 {
                return Err(PluginError::malformed("truncated JXL brob box"));
            }
            if view.avail.len() >= 4 {
                let inner = &view.avail[..4];
                if matches!(
                    inner,
                    b"brob" | b"jxlc" | b"jxlp" | b"JXL " | b"ftyp" | b"jxll"
                ) {
                    return Err(PluginError::malformed(
                        "JXL brob box wraps forbidden or recursive box type",
                    ));
                }
            }
        }
        b"xml " => {
            state.charge_metadata(view.payload_len)?;
        }
        b"jbrd" => {
            if top_level {
                if state.saw_jbrd {
                    return Err(PluginError::malformed(
                        "duplicate JXL jbrd box in container",
                    ));
                }
                state.saw_jbrd = true;
            }
            state.charge_metadata(view.payload_len)?;
        }
        b"jhgm" => {
            state.charge_metadata(view.payload_len)?;
            state.has_gain_map = true;
        }
        b"colr" => {
            if view.avail.len() >= 4 && matches!(&view.avail[..4], b"prof" | b"rICC") {
                state.charge_metadata(view.payload_len.saturating_sub(4))?;
            }
        }
        b"jumb" => {
            state.charge_metadata(view.payload_len)?;
            let prev = state.in_metadata;
            state.in_metadata = true;
            let res = scan_boxes(view.avail, view.payload_offset, view.complete, state);
            state.in_metadata = prev;
            res?;
        }
        b"ispe" => {
            if view.size_known && view.payload_len < 12 {
                return Err(PluginError::malformed("truncated ISOBMFF ispe box"));
            }
            if view.avail.len() >= 12 {
                let w = u32::from_be_bytes([
                    view.avail[4],
                    view.avail[5],
                    view.avail[6],
                    view.avail[7],
                ]);
                let h = u32::from_be_bytes([
                    view.avail[8],
                    view.avail[9],
                    view.avail[10],
                    view.avail[11],
                ]);
                let _ = validate_dims(w, h, state.budget, state.mode)?;
            }
        }
        b"meta" => {
            if state.in_meta {
                return Err(PluginError::malformed(format!(
                    "nested ISOBMFF meta box cycle at offset {}",
                    view.offset
                )));
            }
            if view.size_known && view.payload_len < 4 {
                return Err(PluginError::malformed("truncated ISOBMFF meta box"));
            }
            if view.avail.len() >= 4 {
                state.in_meta = true;
                let res = scan_boxes(
                    &view.avail[4..],
                    view.payload_offset + 4,
                    view.complete,
                    state,
                );
                state.in_meta = false;
                res?;
            }
        }
        b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"tref" | b"iprp" | b"ipco"
        | b"dinf" | b"udta" => {
            scan_boxes(view.avail, view.payload_offset, view.complete, state)?;
        }
        _ => {}
    }
    Ok(())
}

fn inspect_ftyp(
    view: &BoxView<'_>,
    top_level: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    if !top_level || state.saw_ftyp {
        return Err(PluginError::malformed(
            "unexpected duplicate or nested ftyp box in JXL container",
        ));
    }
    if view.size_known && (view.payload_len < 8 || !view.payload_len.is_multiple_of(4)) {
        return Err(PluginError::malformed("invalid JXL ftyp box length"));
    }
    if view.complete {
        let major = &view.avail[..4];
        let compat = view.avail[8..].as_chunks::<4>().0;
        if major != b"jxl " && !compat.contains(b"jxl ") {
            return Err(PluginError::malformed(
                "JXL container ftyp box missing 'jxl ' brand",
            ));
        }
    }
    state.saw_ftyp = true;
    Ok(())
}

fn inspect_jxlc(
    view: &BoxView<'_>,
    top_level: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    if !top_level {
        return Err(PluginError::malformed("unexpected nested jxlc box"));
    }
    if state.saw_jxlc {
        return Err(PluginError::malformed(
            "duplicate jxlc box in JXL container",
        ));
    }
    if state.saw_jxlp {
        return Err(PluginError::malformed(
            "JXL container cannot mix jxlc and jxlp boxes",
        ));
    }
    state.saw_jxlc = true;
    state.feed_codestream(view.avail, view.complete)
}

fn inspect_jxlp(
    view: &BoxView<'_>,
    top_level: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    if !top_level {
        return Err(PluginError::malformed("unexpected nested jxlp box"));
    }
    if state.saw_jxlc {
        return Err(PluginError::malformed(
            "JXL container cannot mix jxlc and jxlp boxes",
        ));
    }
    if state.jxlp_finished {
        return Err(PluginError::malformed(
            "unexpected jxlp box after final jxlp box",
        ));
    }
    if view.size_known && view.payload_len < 4 {
        return Err(PluginError::malformed("truncated JXL jxlp box"));
    }
    if view.avail.len() < 4 {
        return Ok(());
    }
    let raw_idx = u32::from_be_bytes([view.avail[0], view.avail[1], view.avail[2], view.avail[3]]);
    let is_last = (raw_idx & 0x8000_0000) != 0;
    let idx = raw_idx & 0x7FFF_FFFF;
    if idx != state.next_jxlp_idx {
        return Err(PluginError::malformed(format!(
            "out-of-order or duplicate JXL jxlp index {idx} (expected {})",
            state.next_jxlp_idx
        )));
    }
    state.next_jxlp_idx = idx
        .checked_add(1)
        .ok_or_else(|| PluginError::malformed("JXL jxlp index overflow"))?;
    state.saw_jxlp = true;
    if is_last {
        state.jxlp_finished = true;
    }
    state.feed_codestream(&view.avail[4..], is_last && view.complete)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    struct BitWriter {
        bytes: Vec<u8>,
        bit: u8,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit: 0,
            }
        }
        fn push(&mut self, v: u32, n: u8) {
            for i in 0..n {
                if self.bit == 0 {
                    self.bytes.push(0);
                }
                let last = self.bytes.len() - 1;
                self.bytes[last] |= (((v >> i) & 1) as u8) << self.bit;
                self.bit = (self.bit + 1) & 7;
            }
        }
        fn finish(self) -> Vec<u8> {
            let mut out = vec![0xFF, 0x0A];
            out.extend_from_slice(&self.bytes);
            out
        }
    }

    fn test_budget() -> WireBudget {
        WireBudget {
            max_width: 8192,
            max_height: 8192,
            max_pixels: 64 * 1024 * 1024,
            max_response_bytes: 256 * 1024 * 1024,
            max_metadata_bytes: 1024 * 1024,
            max_frames: 8,
            max_scans: 8,
            max_decompressed_ratio: 1024,
            max_wall_ms: 5_000,
        }
    }

    fn make_box(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(payload);
        out
    }

    fn build_cs(
        orientation: u8,
        anim: bool,
        is_float: bool,
        has_alpha: bool,
        want_icc: bool,
        is_gray: bool,
    ) -> Vec<u8> {
        let mut bw = BitWriter::new();
        // SizeHeader: div8=1, h=16 (1), ratio=1 (16x16)
        bw.push(1, 1);
        bw.push(1, 5);
        bw.push(1, 3);
        // ImageMetadata: all_default=0
        bw.push(0, 1);
        let extra = orientation != 1 || anim;
        bw.push(u32::from(extra), 1);
        if extra {
            bw.push(u32::from(orientation - 1), 3);
            bw.push(0, 1); // have_intrinsic_size
            bw.push(0, 1); // have_preview
            bw.push(u32::from(anim), 1);
            if anim {
                bw.push(0, 2); // tps_num = 100
                bw.push(0, 2); // tps_den = 1
                bw.push(0, 2); // num_loops = 0
                bw.push(0, 1); // have_timecodes = 0
            }
        }
        if is_float {
            bw.push(1, 1); // floating_point_sample
            bw.push(0, 2); // bps = 32
            bw.push(7, 4); // exp_bits = 8
        } else {
            bw.push(0, 1);
            bw.push(0, 2); // bps = 8
        }
        bw.push(1, 1); // modular_16bit_buffers
        if has_alpha {
            bw.push(1, 2); // num_extra = 1
            bw.push(1, 1); // d_alpha = 1
        } else {
            bw.push(0, 2); // num_extra = 0
        }
        bw.push(0, 1); // xyb_encoded = false
        if want_icc {
            bw.push(0, 1); // ce_all_default = 0
            bw.push(1, 1); // want_icc = 1
            bw.push(u32::from(is_gray), 2); // colour_space: 0=RGB, 1=Grey
        } else if is_gray {
            bw.push(0, 1); // ce_all_default = 0
            bw.push(0, 1); // want_icc = 0
            bw.push(1, 2); // Grey
            bw.push(1, 2); // white_point = D65 (1)
            bw.push(0, 1); // have_gamma = 0
            bw.push(2, 2); // tf enum sel 2 (2 + u(4))
            bw.push(11, 4); // 13 = sRGB
            bw.push(1, 2); // rendering_intent = Relative (1)
        } else {
            bw.push(1, 1); // ce_all_default = 1
        }
        if extra {
            bw.push(1, 1); // tone_mapping all_default = 1
        }
        bw.push(0, 2); // extensions = 0
        bw.push(1, 1); // default_transform = 1
        bw.finish()
    }

    #[test]
    fn image_metadata_parses_bare_and_single_byte_split_jxlp() {
        let budget = test_budget();
        let deadline = Instant::now() + Duration::from_secs(5);
        let cs = build_cs(6, false, true, false, true, true);
        let bare = inspect_jxl(&cs, &budget, ScanMode::Decode, deadline).expect("bare");
        assert_eq!(bare.dims, Some((16, 16)));
        assert_eq!(
            bare.image_meta,
            Some(JxlImageMetadata {
                orientation: 6,
                have_animation: false,
                is_float: true,
                bits_per_sample: 32,
                exp_bits: 8,
                has_alpha: false,
                is_gray: true,
                xyb_encoded: false,
                want_icc: true,
            })
        );

        // Split across 1-byte jxlp boxes (plus an empty jxlp box in the middle).
        let mut container = Vec::new();
        container.extend_from_slice(&JXL_CONTAINER_MAGIC);
        container.extend_from_slice(&JXL_FTYP_BOX);
        container.extend_from_slice(&make_box(b"jxll", &[10]));
        let mut idx = 0u32;
        for (i, &b) in cs.iter().enumerate() {
            if i == 3 {
                container.extend_from_slice(&make_box(b"jxlp", &idx.to_be_bytes()));
                idx += 1;
            }
            let last = i + 1 == cs.len();
            let raw_idx = if last { idx | 0x8000_0000 } else { idx };
            let mut p = raw_idx.to_be_bytes().to_vec();
            p.push(b);
            container.extend_from_slice(&make_box(b"jxlp", &p));
            idx += 1;
        }
        let split = inspect_jxl(&container, &budget, ScanMode::Decode, deadline).expect("split");
        assert_eq!(split.image_meta, bare.image_meta);

        // Animated + alpha + non-ICC gray.
        let anim_cs = build_cs(3, true, false, true, false, true);
        let anim = inspect_jxl(&anim_cs, &budget, ScanMode::Decode, deadline).expect("anim");
        let m = anim.image_meta.expect("anim meta");
        assert_eq!(m.orientation, 3);
        assert!(m.have_animation && m.has_alpha && m.is_gray && !m.is_float && !m.want_icc);
    }

    #[test]
    fn attach_exif_wraps_bare_closes_eof_box_and_rejects_dup_jxll_jbrd() {
        let budget = test_budget();
        let deadline = Instant::now() + Duration::from_secs(5);
        let cs = build_cs(1, false, false, false, false, false);
        let exif = b"II*\0\x08\0\0\0\0\0";

        let wrapped = attach_exif_box(cs.clone(), exif, 4096).expect("wrap bare");
        let rep = inspect_jxl(&wrapped, &budget, ScanMode::Decode, deadline).expect("inspect");
        let (s, e) = rep.exif_range.expect("exif range");
        assert_eq!(&wrapped[s..e], exif);

        // Budget cap respected.
        let err = attach_exif_box(cs.clone(), exif, (wrapped.len() - 1) as u64).expect_err("cap");
        assert_eq!(err.status, crate::STATUS_ERR_BUDGET_EXCEEDED);

        // Container ending in open-ended size=0 jxlc box gets closed before Exif append.
        let mut eof_c = Vec::new();
        eof_c.extend_from_slice(&JXL_CONTAINER_MAGIC);
        eof_c.extend_from_slice(&JXL_FTYP_BOX);
        eof_c.extend_from_slice(&0u32.to_be_bytes());
        eof_c.extend_from_slice(b"jxlc");
        eof_c.extend_from_slice(&cs);
        let appended = attach_exif_box(eof_c, exif, 4096).expect("append eof");
        let rep2 = inspect_jxl(&appended, &budget, ScanMode::Decode, deadline).expect("inspect2");
        let (s2, e2) = rep2.exif_range.expect("exif range 2");
        assert_eq!(&appended[s2..e2], exif);

        // Duplicate/nested jxll and duplicate top-level jbrd rejected.
        for extra in [
            vec![make_box(b"jxll", &[5]), make_box(b"jxll", &[10])],
            vec![make_box(b"jumb", &make_box(b"jxll", &[5]))],
            vec![make_box(b"jbrd", b"A"), make_box(b"jbrd", b"B")],
        ] {
            let mut bad = Vec::new();
            bad.extend_from_slice(&JXL_CONTAINER_MAGIC);
            bad.extend_from_slice(&JXL_FTYP_BOX);
            for b in extra {
                bad.extend_from_slice(&b);
            }
            bad.extend_from_slice(&make_box(b"jxlc", &cs));
            let err = inspect_jxl(&bad, &budget, ScanMode::Decode, deadline).expect_err("bad");
            assert_eq!(err.status, crate::STATUS_ERR_MALFORMED);
        }
    }
}
