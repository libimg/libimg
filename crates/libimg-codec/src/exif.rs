//! Bounded, zero-`unsafe` EXIF / TIFF IFD0 metadata and [`Orientation`] helpers.
//!
//! All parsers reject integer overflow, out-of-bounds offsets, and IFD cycles without
//! panicking or allocating unbounded memory. Canonical EXIF payloads stored in
//! [`libimg_core::ImageSpec::exif`] begin directly with the TIFF byte-order header
//! (`II` or `MM`), without JPEG's `Exif\0\0` or HEIF's 4-byte offset preamble.

#[cfg(any(feature = "png", feature = "webp", feature = "avif", feature = "jpeg"))]
use std::borrow::Cow;
use std::sync::Arc;

use libimg_core::{ImgError, ImgResult, Orientation, ResourceBudget};
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
use libimg_io::CycleGuard;
use libimg_io::container::TiffHeader;

/// JPEG APP1 EXIF preamble (`"Exif\0\0"`).
pub const JPEG_EXIF_PREFIX: &[u8] = b"Exif\0\0";

/// TIFF / EXIF `Orientation` tag (`0x0112`).
pub const TAG_ORIENTATION: u16 = 0x0112;
/// TIFF / EXIF `ExifIFD` pointer tag (`0x8769`).
pub const TAG_EXIF_IFD: u16 = 0x8769;
/// TIFF / EXIF `GPSInfoIFD` pointer tag (`0x8825`).
pub const TAG_GPS_IFD: u16 = 0x8825;

const TIFF_TYPE_SHORT: u16 = 3;
const TIFF_TYPE_LONG: u16 = 4;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_BYTE: u16 = 1;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_ASCII: u16 = 2;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_RATIONAL: u16 = 5;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_SBYTE: u16 = 6;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_UNDEFINED: u16 = 7;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_SSHORT: u16 = 8;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_SLONG: u16 = 9;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_SRATIONAL: u16 = 10;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_FLOAT: u16 = 11;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_DOUBLE: u16 = 12;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_IFD: u16 = 13;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_LONG8: u16 = 16;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_SLONG8: u16 = 17;
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
const TIFF_TYPE_IFD8: u16 = 18;

/// Strip an optional leading JPEG `Exif\0\0` preamble from an EXIF payload.
#[inline]
pub fn strip_exif_prefix(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(JPEG_EXIF_PREFIX).unwrap_or(bytes)
}

/// Unwrap an ISO/IEC 23008-12 (HEIF/AVIF) `Exif` item payload by skipping its 4-byte
/// big-endian `exif_tiff_header_offset` and any preceding preamble bytes.
pub fn unwrap_heif_exif(bytes: &[u8]) -> ImgResult<&[u8]> {
    if bytes.len() < 4 {
        return Err(ImgError::malformed(
            "AVIF Exif item shorter than 4-byte TIFF header offset",
            Some(0),
        ));
    }
    let tiff_off = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let start = 4u64.checked_add(u64::from(tiff_off)).ok_or_else(|| {
        ImgError::overflow("heif_exif_offset", Some(4), Some(u64::from(tiff_off)))
    })?;
    if start > bytes.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "AVIF Exif TIFF header offset exceeds item length",
            Some(0),
            bytes.len() as u64,
            start,
        ));
    }
    Ok(&bytes[start as usize..])
}

/// Build a minimal 26-byte classic little-endian TIFF EXIF payload containing only
/// IFD0 `Orientation` (`0x0112`).
pub fn build_minimal_exif_orientation(orientation: Orientation) -> Vec<u8> {
    let mut out = Vec::with_capacity(26);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
    out.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
    out.extend_from_slice(&TAG_ORIENTATION.to_le_bytes());
    out.extend_from_slice(&TIFF_TYPE_SHORT.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&orientation.to_exif().to_le_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    out
}

/// Parse the EXIF/TIFF IFD0 `Orientation` tag (`0x0112`) without allocating.
///
/// Accepts raw classic TIFF (`42`) or BigTIFF (`43`) headers, little- or big-endian, with an
/// optional leading `Exif\0\0` prefix. Never follows `next_ifd` (immune to IFD0 cycles) and
/// returns `None` for missing tags, invalid values (`0` or `> 8`), truncated/OOB offsets, or
/// IFDs exceeding `max_ifd_entries`.
pub fn parse_exif_orientation(bytes: &[u8], max_ifd_entries: u32) -> Option<Orientation> {
    let tiff = strip_exif_prefix(bytes);
    let hdr = parse_tiff_header(tiff)?;
    let slot = find_orientation_slot(tiff, hdr, max_ifd_entries)?;
    Orientation::from_exif(slot.raw_value)
}

/// Return a copy of `exif` (stripped of any leading `Exif\0\0`) whose IFD0 `Orientation` tag
/// (`0x0112`) is set to `orientation`, preserving all other tags and absolute offsets.
///
/// - If `0x0112` is already present with `orientation`, returns `exif` unchanged.
/// - If `0x0112` is present with a different value, overwrites its inline value in place.
/// - If `0x0112` is absent and `orientation == Orientation::Normal`, returns `exif` unchanged
///   (absent `0x0112` means `Normal` in TIFF/EXIF).
/// - If `0x0112` is absent and `orientation != Orientation::Normal` on a valid classic TIFF
///   payload, appends a relocated IFD0 containing the inserted `0x0112` entry in sorted tag
///   order and updates the header's 4-byte `ifd0_offset`, leaving all existing value offsets
///   intact.
/// - Enforces `budget.check_metadata_bytes` and `budget.check_alloc_bytes` before allocating.
pub fn set_exif_orientation(
    exif: &[u8],
    orientation: Orientation,
    budget: &ResourceBudget,
) -> ImgResult<Arc<[u8]>> {
    let tiff = strip_exif_prefix(exif);
    let len_u64 = tiff.len() as u64;
    budget.check_metadata_bytes(len_u64)?;
    budget.check_alloc_bytes(len_u64)?;

    let Some(hdr) = parse_tiff_header(tiff) else {
        return Ok(Arc::from(tiff));
    };

    if let Some(slot) = find_orientation_slot(tiff, hdr, budget.max_ifd_entries) {
        let target = orientation.to_exif();
        if slot.raw_value == target {
            return Ok(Arc::from(tiff));
        }
        let mut out = tiff.to_vec();
        write_orientation_slot(&mut out, hdr.big_endian, slot, target);
        return Ok(Arc::from(out));
    }

    if orientation.is_identity() || hdr.is_bigtiff {
        return Ok(Arc::from(tiff));
    }

    // Relocate classic TIFF IFD0 to EOF with `0x0112` inserted in sorted tag order so every
    // existing absolute offset (including ExifIFD, GPSIFD, and MakerNote) stays valid.
    let Some(relocated) = relocate_classic_ifd0_with_orientation(tiff, hdr, orientation, budget)?
    else {
        return Ok(Arc::from(tiff));
    };
    Ok(Arc::from(relocated))
}

/// Prepare the canonical raw-TIFF EXIF payload to write during image encoding (PNG/WebP/AVIF).
///
/// Synthesizes a minimal 26-byte EXIF blob only when `exif` is `None` and `orientation` is a
/// non-identity value (`2..=8`), and updates `0x0112` when `exif` and `orientation` disagree.
#[cfg(any(feature = "png", feature = "webp", feature = "avif"))]
pub(crate) fn prepare_exif_for_encode(
    exif: Option<&[u8]>,
    orientation: Option<Orientation>,
) -> ImgResult<Option<Cow<'_, [u8]>>> {
    prepare_exif_for_encode_with_budget(exif, orientation, &ResourceBudget::default())
}

/// Budget-checked variant of [`prepare_exif_for_encode`] enforcing the caller's
/// `max_metadata_bytes`, `max_live_bytes`, and `max_ifd_entries` before allocating.
#[cfg(any(feature = "png", feature = "webp", feature = "avif", feature = "jpeg"))]
pub(crate) fn prepare_exif_for_encode_with_budget<'a>(
    exif: Option<&'a [u8]>,
    orientation: Option<Orientation>,
    budget: &ResourceBudget,
) -> ImgResult<Option<Cow<'a, [u8]>>> {
    let synth = |o: Orientation| -> ImgResult<Option<Cow<'a, [u8]>>> {
        if o.is_identity() {
            return Ok(None);
        }
        budget.check_metadata_bytes(26)?;
        budget.check_alloc_bytes(26)?;
        Ok(Some(Cow::Owned(build_minimal_exif_orientation(o))))
    };
    match (exif, orientation) {
        (None, None) => Ok(None),
        (None, Some(o)) => synth(o),
        (Some(raw), None) => {
            let stripped = strip_exif_prefix(raw);
            if stripped.is_empty() {
                Ok(None)
            } else {
                budget.check_metadata_bytes(stripped.len() as u64)?;
                Ok(Some(Cow::Borrowed(stripped)))
            }
        }
        (Some(raw), Some(o)) => {
            let stripped = strip_exif_prefix(raw);
            if stripped.is_empty() {
                return synth(o);
            }
            budget.check_metadata_bytes(stripped.len() as u64)?;
            let current = parse_exif_orientation(stripped, budget.max_ifd_entries);
            if current == Some(o) || (current.is_none() && o.is_identity()) {
                return Ok(Some(Cow::Borrowed(stripped)));
            }
            let updated = set_exif_orientation(stripped, o, budget)?;
            Ok(Some(Cow::Owned(updated.to_vec())))
        }
    }
}

/// Parsed `(orientation, raw_tiff_exif_blob)` pair returned by bounded codec extractors.
#[cfg(any(
    feature = "jpeg",
    feature = "png",
    feature = "webp",
    feature = "avif",
    feature = "tiff",
    feature = "dng",
    feature = "raw",
    feature = "psd"
))]
pub(crate) type ParsedExif = (Option<Orientation>, Option<Arc<[u8]>>);

/// Validate and copy a raw EXIF blob under `budget`, returning `(orientation, exif_arc)`.
#[cfg(any(
    feature = "jpeg",
    feature = "png",
    feature = "webp",
    feature = "avif",
    feature = "psd"
))]
pub(crate) fn copy_exif_bounded(
    raw: &[u8],
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<ParsedExif> {
    let stripped = strip_exif_prefix(raw);
    if stripped.is_empty() {
        return Ok((None, None));
    }
    let len_u64 = stripped.len() as u64;
    let total_meta = prior_meta_bytes.checked_add(len_u64).ok_or_else(|| {
        ImgError::overflow("exif_metadata_bytes", Some(prior_meta_bytes), Some(len_u64))
    })?;
    budget.check_metadata_bytes(total_meta)?;
    budget.check_alloc_bytes(len_u64)?;
    let orientation = parse_exif_orientation(stripped, budget.max_ifd_entries);
    Ok((orientation, Some(Arc::from(stripped))))
}

#[derive(Debug, Clone, Copy)]
struct OrientationSlot {
    value_offset: usize,
    field_type: u16,
    raw_value: u16,
}

fn parse_tiff_header(tiff: &[u8]) -> Option<TiffHeader> {
    let hdr = libimg_io::container::parse_tiff_header(tiff).ok()?;
    (hdr.first_ifd >= hdr.header_len() as u64).then_some(hdr)
}

fn find_orientation_slot(
    tiff: &[u8],
    hdr: TiffHeader,
    max_ifd_entries: u32,
) -> Option<OrientationSlot> {
    let ifd_off = usize::try_from(hdr.first_ifd).ok()?;
    if ifd_off < hdr.header_len() {
        return None;
    }
    let (count, entries_start, entry_len) = if hdr.is_bigtiff {
        let end = ifd_off.checked_add(8)?;
        if end > tiff.len() {
            return None;
        }
        let c = read_u64(&tiff[ifd_off..end], hdr.big_endian);
        (u32::try_from(c).ok()?, end, 20usize)
    } else {
        let end = ifd_off.checked_add(2)?;
        if end > tiff.len() {
            return None;
        }
        let c = u32::from(read_u16(&tiff[ifd_off..end], hdr.big_endian));
        (c, end, 12usize)
    };
    if count > max_ifd_entries {
        return None;
    }
    for i in 0..count as usize {
        let off = entries_start.checked_add(i.checked_mul(entry_len)?)?;
        let end = off.checked_add(entry_len)?;
        if end > tiff.len() {
            break;
        }
        let tag = read_u16(&tiff[off..off + 2], hdr.big_endian);
        if tag != TAG_ORIENTATION {
            continue;
        }
        let field_type = read_u16(&tiff[off + 2..off + 4], hdr.big_endian);
        let (val_count, value_offset) = if hdr.is_bigtiff {
            (read_u64(&tiff[off + 4..off + 12], hdr.big_endian), off + 12)
        } else {
            (
                u64::from(read_u32(&tiff[off + 4..off + 8], hdr.big_endian)),
                off + 8,
            )
        };
        if val_count != 1 {
            return None;
        }
        let raw_value = match field_type {
            TIFF_TYPE_SHORT => read_u16(&tiff[value_offset..value_offset + 2], hdr.big_endian),
            TIFF_TYPE_LONG => {
                let v = read_u32(&tiff[value_offset..value_offset + 4], hdr.big_endian);
                u16::try_from(v).unwrap_or(0)
            }
            _ => return None,
        };
        return Some(OrientationSlot {
            value_offset,
            field_type,
            raw_value,
        });
    }
    None
}

fn write_orientation_slot(out: &mut [u8], big_endian: bool, slot: OrientationSlot, value: u16) {
    match slot.field_type {
        TIFF_TYPE_SHORT => {
            let bytes = if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            out[slot.value_offset..slot.value_offset + 2].copy_from_slice(&bytes);
        }
        TIFF_TYPE_LONG => {
            let bytes = if big_endian {
                u32::from(value).to_be_bytes()
            } else {
                u32::from(value).to_le_bytes()
            };
            out[slot.value_offset..slot.value_offset + 4].copy_from_slice(&bytes);
        }
        _ => {}
    }
}

fn relocate_classic_ifd0_with_orientation(
    tiff: &[u8],
    hdr: TiffHeader,
    orientation: Orientation,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    let Ok(ifd_off) = usize::try_from(hdr.first_ifd) else {
        return Ok(None);
    };
    let Some(count_end) = ifd_off.checked_add(2) else {
        return Ok(None);
    };
    if count_end > tiff.len() {
        return Ok(None);
    }
    let count = read_u16(&tiff[ifd_off..count_end], hdr.big_endian);
    if u32::from(count) > budget.max_ifd_entries {
        return Ok(None);
    }
    let Some(entries_end) = count_end.checked_add(usize::from(count) * 12) else {
        return Ok(None);
    };
    let Some(ifd_end) = entries_end.checked_add(4) else {
        return Ok(None);
    };
    if ifd_end > tiff.len() {
        return Ok(None);
    }
    // Count any existing (malformed) `0x0112` entries so we replace them rather than inserting
    // a duplicate after them that `find_orientation_slot` would never reach.
    let mut existing_orient = 0u16;
    for i in 0..usize::from(count) {
        let e = &tiff[count_end + i * 12..count_end + i * 12 + 2];
        if read_u16(e, hdr.big_endian) == TAG_ORIENTATION {
            existing_orient += 1;
        }
    }
    let Some(new_count) = (count - existing_orient).checked_add(1) else {
        return Ok(None);
    };
    let next_ifd = &tiff[entries_end..ifd_end];
    let pad = tiff.len() & 1;
    let new_ifd_off = tiff
        .len()
        .checked_add(pad)
        .ok_or_else(|| ImgError::overflow("exif_relocate_offset", None, None))?;
    let Ok(new_ifd_off_u32) = u32::try_from(new_ifd_off) else {
        return Ok(None);
    };
    let new_ifd_len = 2usize + usize::from(new_count) * 12 + 4;
    let total_len = new_ifd_off
        .checked_add(new_ifd_len)
        .ok_or_else(|| ImgError::overflow("exif_relocate_len", None, None))?;
    budget.check_metadata_bytes(total_len as u64)?;
    budget.check_alloc_bytes(total_len as u64)?;

    let mut new_entry = [0u8; 12];
    if hdr.big_endian {
        new_entry[0..2].copy_from_slice(&TAG_ORIENTATION.to_be_bytes());
        new_entry[2..4].copy_from_slice(&TIFF_TYPE_SHORT.to_be_bytes());
        new_entry[4..8].copy_from_slice(&1u32.to_be_bytes());
        new_entry[8..10].copy_from_slice(&orientation.to_exif().to_be_bytes());
    } else {
        new_entry[0..2].copy_from_slice(&TAG_ORIENTATION.to_le_bytes());
        new_entry[2..4].copy_from_slice(&TIFF_TYPE_SHORT.to_le_bytes());
        new_entry[4..8].copy_from_slice(&1u32.to_le_bytes());
        new_entry[8..10].copy_from_slice(&orientation.to_exif().to_le_bytes());
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(tiff);
    if pad == 1 {
        out.push(0);
    }
    let off_bytes = if hdr.big_endian {
        new_ifd_off_u32.to_be_bytes()
    } else {
        new_ifd_off_u32.to_le_bytes()
    };
    out[4..8].copy_from_slice(&off_bytes);
    let cnt_bytes = if hdr.big_endian {
        new_count.to_be_bytes()
    } else {
        new_count.to_le_bytes()
    };
    out.extend_from_slice(&cnt_bytes);

    let mut inserted = false;
    for i in 0..usize::from(count) {
        let e = &tiff[count_end + i * 12..count_end + (i + 1) * 12];
        let tag = read_u16(&e[0..2], hdr.big_endian);
        if tag == TAG_ORIENTATION {
            if !inserted {
                out.extend_from_slice(&new_entry);
                inserted = true;
            }
            continue;
        }
        if !inserted && tag > TAG_ORIENTATION {
            out.extend_from_slice(&new_entry);
            inserted = true;
        }
        out.extend_from_slice(e);
    }
    if !inserted {
        out.extend_from_slice(&new_entry);
    }
    out.extend_from_slice(next_ifd);
    Ok(Some(out))
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn is_preserved_ifd0_exif_tag(tag: u16) -> bool {
    matches!(
        tag,
        0x010E // ImageDescription
            | 0x010F // Make
            | 0x0110 // Model
            | TAG_ORIENTATION // Orientation (0x0112)
            | 0x0131 // Software
            | 0x0132 // DateTime
            | 0x013B // Artist
            | 0x8298 // Copyright
    )
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn tiff_type_unit_size(field_type: u16) -> Option<usize> {
    match field_type {
        TIFF_TYPE_BYTE | TIFF_TYPE_ASCII | TIFF_TYPE_SBYTE | TIFF_TYPE_UNDEFINED => Some(1),
        TIFF_TYPE_SHORT | TIFF_TYPE_SSHORT => Some(2),
        TIFF_TYPE_LONG | TIFF_TYPE_SLONG | TIFF_TYPE_FLOAT | TIFF_TYPE_IFD => Some(4),
        TIFF_TYPE_RATIONAL | TIFF_TYPE_SRATIONAL | TIFF_TYPE_DOUBLE | TIFF_TYPE_LONG8
        | TIFF_TYPE_SLONG8 | TIFF_TYPE_IFD8 => Some(8),
        _ => None,
    }
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn is_classic_value_type(field_type: u16) -> bool {
    matches!(field_type, TIFF_TYPE_BYTE..=TIFF_TYPE_DOUBLE)
}

/// Convert raw TIFF value bytes between `src_be` and `dst_be` endianness.
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn swap_value_endianness_in_place(field_type: u16, buf: &mut [u8], src_be: bool, dst_be: bool) {
    if src_be == dst_be {
        return;
    }
    let swap_width = match field_type {
        TIFF_TYPE_SHORT | TIFF_TYPE_SSHORT => 2,
        TIFF_TYPE_LONG | TIFF_TYPE_SLONG | TIFF_TYPE_FLOAT | TIFF_TYPE_IFD | TIFF_TYPE_RATIONAL
        | TIFF_TYPE_SRATIONAL => 4,
        TIFF_TYPE_DOUBLE | TIFF_TYPE_LONG8 | TIFF_TYPE_SLONG8 | TIFF_TYPE_IFD8 => 8,
        _ => 1,
    };
    if swap_width > 1 {
        for chunk in buf.chunks_exact_mut(swap_width) {
            chunk.reverse();
        }
    }
}

#[cfg(feature = "tiff")]
fn convert_value_endianness(field_type: u16, src: &[u8], src_be: bool, dst_be: bool) -> Vec<u8> {
    let mut out = src.to_vec();
    swap_value_endianness_in_place(field_type, &mut out, src_be, dst_be);
    out
}

#[cfg(feature = "tiff")]
#[derive(Debug, Clone)]
pub(crate) struct RawTiffTag {
    pub tag: u16,
    pub field_type: u16,
    pub bytes: Vec<u8>,
}

#[cfg(feature = "tiff")]
#[derive(Debug, Clone, Default)]
pub(crate) struct ParsedExifTags {
    pub ifd0: Vec<RawTiffTag>,
    pub exif_ifd: Vec<RawTiffTag>,
    pub gps_ifd: Vec<RawTiffTag>,
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
#[derive(Clone, Copy)]
struct BorrowedTag<'a> {
    tag: u16,
    field_type: u16,
    count: u32,
    bytes: &'a [u8],
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
type RawIfdEntry<'a> = (u16, u16, u64, &'a [u8]);

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn read_ifd_entry_slice<'a>(
    src: &'a [u8],
    hdr: TiffHeader,
    entry: &'a [u8],
    entry_off: u64,
) -> ImgResult<Option<RawIfdEntry<'a>>> {
    let tag = read_u16(&entry[0..2], hdr.big_endian);
    let field_type = read_u16(&entry[2..4], hdr.big_endian);
    let Some(unit) = tiff_type_unit_size(field_type) else {
        return Ok(None);
    };
    let (count, inline) = if hdr.is_bigtiff {
        (read_u64(&entry[4..12], hdr.big_endian), &entry[12..20])
    } else {
        (
            u64::from(read_u32(&entry[4..8], hdr.big_endian)),
            &entry[8..12],
        )
    };
    let byte_len = count
        .checked_mul(unit as u64)
        .ok_or_else(|| ImgError::overflow("exif_tag_bytes", Some(count), Some(unit as u64)))?;
    if byte_len <= inline.len() as u64 {
        return Ok(Some((tag, field_type, count, &inline[..byte_len as usize])));
    }
    let val_off = if hdr.is_bigtiff {
        read_u64(inline, hdr.big_endian)
    } else {
        u64::from(read_u32(inline, hdr.big_endian))
    };
    let val_end = val_off
        .checked_add(byte_len)
        .ok_or_else(|| ImgError::overflow("exif_tag_end", Some(val_off), Some(byte_len)))?;
    if val_end > src.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "EXIF/TIFF tag value offset exceeds buffer length",
            Some(entry_off),
            src.len() as u64,
            val_end,
        ));
    }
    Ok(Some((
        tag,
        field_type,
        count,
        &src[val_off as usize..val_end as usize],
    )))
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn read_ifd_bounds(
    src: &[u8],
    hdr: TiffHeader,
    ifd_off: u64,
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<(u32, usize, usize, u64)> {
    let off = usize::try_from(ifd_off).map_err(|_| {
        ImgError::malformed_bounds(
            "TIFF IFD offset exceeds buffer",
            Some(ifd_off),
            src.len() as u64,
            ifd_off,
        )
    })?;
    let (count, entries_start, entry_len, next_len) = if hdr.is_bigtiff {
        let end = off
            .checked_add(8)
            .ok_or_else(|| ImgError::overflow("tiff_ifd_count_end", Some(ifd_off), Some(8)))?;
        if end > src.len() {
            return Err(ImgError::malformed(
                "truncated BigTIFF IFD header",
                Some(ifd_off),
            ));
        }
        let c = read_u64(&src[off..end], hdr.big_endian);
        let c32 = u32::try_from(c).map_err(|_| {
            ImgError::budget_exceeded(
                libimg_core::BudgetKind::IfdEntries,
                u64::from(budget.max_ifd_entries),
                c,
            )
        })?;
        (c32, end, 20usize, 8usize)
    } else {
        let end = off
            .checked_add(2)
            .ok_or_else(|| ImgError::overflow("tiff_ifd_count_end", Some(ifd_off), Some(2)))?;
        if end > src.len() {
            return Err(ImgError::malformed(
                "truncated TIFF IFD header",
                Some(ifd_off),
            ));
        }
        (
            u32::from(read_u16(&src[off..end], hdr.big_endian)),
            end,
            12usize,
            4usize,
        )
    };
    *total_entries = total_entries.checked_add(count).ok_or_else(|| {
        ImgError::overflow(
            "exif_total_ifd_entries",
            Some(u64::from(*total_entries)),
            Some(u64::from(count)),
        )
    })?;
    budget.check_ifd_entries(*total_entries)?;

    let entries_bytes = (count as usize)
        .checked_mul(entry_len)
        .ok_or_else(|| ImgError::overflow("exif_ifd_entries_bytes", None, None))?;
    let entries_end = entries_start
        .checked_add(entries_bytes)
        .ok_or_else(|| ImgError::overflow("exif_ifd_entries_end", None, None))?;
    let next_end = entries_end
        .checked_add(next_len)
        .ok_or_else(|| ImgError::overflow("exif_ifd_next_end", None, None))?;
    if next_end > src.len() {
        return Err(ImgError::malformed_bounds(
            "TIFF IFD extends past buffer length",
            Some(ifd_off),
            src.len() as u64,
            next_end as u64,
        ));
    }
    let next_ifd = if hdr.is_bigtiff {
        read_u64(&src[entries_end..next_end], hdr.big_endian)
    } else {
        u64::from(read_u32(&src[entries_end..next_end], hdr.big_endian))
    };
    Ok((count, entries_start, entry_len, next_ifd))
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn read_ifd_pointer(field_type: u16, count: u64, bytes: &[u8], big_endian: bool) -> Option<u64> {
    if count != 1 {
        return None;
    }
    match field_type {
        TIFF_TYPE_LONG | TIFF_TYPE_IFD if bytes.len() == 4 => {
            let v = u64::from(read_u32(bytes, big_endian));
            (v != 0).then_some(v)
        }
        TIFF_TYPE_LONG8 | TIFF_TYPE_IFD8 if bytes.len() == 8 => {
            let v = read_u64(bytes, big_endian);
            (v != 0).then_some(v)
        }
        _ => None,
    }
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn collect_sub_ifd<'a>(
    src: &'a [u8],
    hdr: TiffHeader,
    ifd_off: u64,
    guard: &mut CycleGuard,
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<Vec<BorrowedTag<'a>>> {
    guard.enter(ifd_off)?;
    let res = (|| {
        let (count, entries_start, entry_len, _next) =
            read_ifd_bounds(src, hdr, ifd_off, total_entries, budget)?;
        let mut tags = Vec::new();
        for i in 0..count as usize {
            let off = entries_start + i * entry_len;
            let entry = &src[off..off + entry_len];
            let Some((tag, field_type, val_count, bytes)) =
                read_ifd_entry_slice(src, hdr, entry, off as u64)?
            else {
                continue;
            };
            // Skip nested sub-IFD pointer tags (SubIFDs/ExifIFD/GPSIFD/InteropIFD) whose offsets
            // would dangle when repacked into a standalone EXIF block, and keep classic TIFF
            // value types only.
            if crate::preflight::tiff_is_subifd_ptr(tag) || !is_classic_value_type(field_type) {
                continue;
            }
            let Ok(count32) = u32::try_from(val_count) else {
                continue;
            };
            budget.check_metadata_bytes(bytes.len() as u64)?;
            tags.push(BorrowedTag {
                tag,
                field_type,
                count: count32,
                bytes,
            });
        }
        sort_by_u16_stable(&mut tags, |t| t.tag);
        tags.dedup_by_key(|t| t.tag);
        Ok(tags)
    })();
    guard.leave();
    res
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn classic_ifd_serialized_size(
    tags: &[BorrowedTag<'_>],
    extra_ptr_entries: usize,
) -> ImgResult<u64> {
    let entry_count = tags
        .len()
        .checked_add(extra_ptr_entries)
        .ok_or_else(|| ImgError::overflow("exif_ifd_count", None, None))?;
    if entry_count > usize::from(u16::MAX) {
        return Err(ImgError::malformed(
            "EXIF IFD exceeds classic TIFF 65535 entry limit",
            None,
        ));
    }
    let mut size = 2u64 + (entry_count as u64) * 12 + 4;
    for t in tags {
        if t.bytes.len() > 4 {
            let padded = (t.bytes.len() as u64)
                .checked_add((t.bytes.len() & 1) as u64)
                .ok_or_else(|| ImgError::overflow("exif_val_pad", None, None))?;
            size = size
                .checked_add(padded)
                .ok_or_else(|| ImgError::overflow("exif_ifd_size", Some(size), Some(padded)))?;
        }
    }
    Ok(size)
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn write_classic_ifd_le(
    out: &mut Vec<u8>,
    tags: &[BorrowedTag<'_>],
    extra_ptrs: &[(u16, u32)],
    src_be: bool,
) {
    enum EntryVal<'a> {
        Borrowed(&'a [u8]),
        PtrLe([u8; 4]),
    }
    let mut merged: Vec<(u16, u16, u32, EntryVal<'_>)> =
        Vec::with_capacity(tags.len() + extra_ptrs.len());
    for t in tags {
        merged.push((t.tag, t.field_type, t.count, EntryVal::Borrowed(t.bytes)));
    }
    for &(tag, off) in extra_ptrs {
        merged.push((tag, TIFF_TYPE_LONG, 1, EntryVal::PtrLe(off.to_le_bytes())));
    }
    sort_by_u16_stable(&mut merged, |e| e.0);

    // Two-pass write directly into `out` so peak value memory stays 1x `total_size`.
    let ifd_start = out.len();
    let count = merged.len() as u16;
    out.extend_from_slice(&count.to_le_bytes());
    let mut data_cursor = ifd_start + 2 + merged.len() * 12 + 4;
    for &(tag, field_type, val_count, ref val) in &merged {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&field_type.to_le_bytes());
        out.extend_from_slice(&val_count.to_le_bytes());
        match val {
            EntryVal::PtrLe(bytes) => out.extend_from_slice(bytes),
            EntryVal::Borrowed(bytes) if bytes.len() <= 4 => {
                let mut inline = [0u8; 4];
                inline[..bytes.len()].copy_from_slice(bytes);
                swap_value_endianness_in_place(
                    field_type,
                    &mut inline[..bytes.len()],
                    src_be,
                    false,
                );
                out.extend_from_slice(&inline);
            }
            EntryVal::Borrowed(bytes) => {
                out.extend_from_slice(&(data_cursor as u32).to_le_bytes());
                data_cursor += bytes.len() + (bytes.len() & 1);
            }
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    for &(_, field_type, _, ref val) in &merged {
        if let EntryVal::Borrowed(bytes) = val
            && bytes.len() > 4
        {
            let start = out.len();
            out.extend_from_slice(bytes);
            swap_value_endianness_in_place(field_type, &mut out[start..], src_be, false);
            if (bytes.len() & 1) == 1 {
                out.push(0);
            }
        }
    }
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
struct BorrowedExif<'a> {
    hdr: TiffHeader,
    orientation: Option<Orientation>,
    ifd0: Vec<BorrowedTag<'a>>,
    exif_ifd: Vec<BorrowedTag<'a>>,
    gps_ifd: Vec<BorrowedTag<'a>>,
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn scan_tiff_page_exif<'a>(
    src: &'a [u8],
    page_index: usize,
    budget: &ResourceBudget,
) -> ImgResult<Option<BorrowedExif<'a>>> {
    let Some(hdr) = parse_tiff_header(src) else {
        return Ok(None);
    };
    let mut guard = CycleGuard::from_budget(budget);
    let mut total_entries = 0u32;
    let mut cur_ifd = hdr.first_ifd;
    let mut page = 0usize;
    let (count, entries_start, entry_len) = loop {
        if cur_ifd == 0 {
            return Ok(None);
        }
        guard.visit_offset(cur_ifd)?;
        let (c, start, elen, next) =
            read_ifd_bounds(src, hdr, cur_ifd, &mut total_entries, budget)?;
        if page == page_index {
            break (c, start, elen);
        }
        page += 1;
        cur_ifd = next;
    };

    let mut orientation = None;
    let mut ifd0 = Vec::new();
    let mut exif_ptr = None;
    let mut gps_ptr = None;

    for i in 0..count as usize {
        let off = entries_start + i * entry_len;
        let entry = &src[off..off + entry_len];
        let tag = read_u16(&entry[0..2], hdr.big_endian);
        if !is_preserved_ifd0_exif_tag(tag) && tag != TAG_EXIF_IFD && tag != TAG_GPS_IFD {
            continue;
        }
        let Some((tag, field_type, val_count, bytes)) =
            read_ifd_entry_slice(src, hdr, entry, off as u64)?
        else {
            continue;
        };
        if tag == TAG_EXIF_IFD {
            exif_ptr = read_ifd_pointer(field_type, val_count, bytes, hdr.big_endian);
            continue;
        }
        if tag == TAG_GPS_IFD {
            gps_ptr = read_ifd_pointer(field_type, val_count, bytes, hdr.big_endian);
            continue;
        }
        if tag == TAG_ORIENTATION && val_count == 1 {
            let raw = match field_type {
                TIFF_TYPE_SHORT if bytes.len() == 2 => read_u16(bytes, hdr.big_endian),
                TIFF_TYPE_LONG if bytes.len() == 4 => {
                    u16::try_from(read_u32(bytes, hdr.big_endian)).unwrap_or(0)
                }
                _ => 0,
            };
            orientation = Orientation::from_exif(raw);
        }
        if !is_classic_value_type(field_type) {
            continue;
        }
        let Ok(count32) = u32::try_from(val_count) else {
            continue;
        };
        budget.check_metadata_bytes(bytes.len() as u64)?;
        ifd0.push(BorrowedTag {
            tag,
            field_type,
            count: count32,
            bytes,
        });
    }
    sort_by_u16_stable(&mut ifd0, |t| t.tag);
    ifd0.dedup_by_key(|t| t.tag);

    let exif_ifd = if let Some(ptr) = exif_ptr {
        collect_sub_ifd(src, hdr, ptr, &mut guard, &mut total_entries, budget)?
    } else {
        Vec::new()
    };
    let gps_ifd = if let Some(ptr) = gps_ptr {
        collect_sub_ifd(src, hdr, ptr, &mut guard, &mut total_entries, budget)?
    } else {
        Vec::new()
    };

    Ok(Some(BorrowedExif {
        hdr,
        orientation,
        ifd0,
        exif_ifd,
        gps_ifd,
    }))
}

/// Extract `Orientation` and a self-contained classic little-endian TIFF EXIF blob (IFD0
/// descriptive/orientation tags + `ExifIFD` + `GPSIFD`) from a TIFF or DNG page under `budget`.
///
/// Returns `(None, None)` when the page carries no EXIF/orientation tags. Checks cumulative
/// `budget.check_metadata_bytes` and `budget.check_alloc_bytes` before allocating the blob.
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
pub(crate) fn extract_tiff_exif_and_orientation(
    src: &[u8],
    page_index: usize,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<ParsedExif> {
    let Some(scanned) = scan_tiff_page_exif(src, page_index, budget)? else {
        return Ok((None, None));
    };
    if scanned.ifd0.is_empty() && scanned.exif_ifd.is_empty() && scanned.gps_ifd.is_empty() {
        return Ok((scanned.orientation, None));
    }

    let (ifd0_size, exif_size, total_size, extra_ptrs_count) =
        borrowed_exif_serialized_size(&scanned, budget)?;

    let total_meta = prior_meta_bytes.checked_add(total_size).ok_or_else(|| {
        ImgError::overflow(
            "tiff_exif_metadata_bytes",
            Some(prior_meta_bytes),
            Some(total_size),
        )
    })?;
    budget.check_metadata_bytes(total_meta)?;
    budget.check_alloc_bytes(total_size)?;

    let mut extra_ptrs = Vec::with_capacity(extra_ptrs_count);
    let mut cursor = 8u64 + ifd0_size;
    if !scanned.exif_ifd.is_empty() {
        extra_ptrs.push((TAG_EXIF_IFD, cursor as u32));
        cursor += exif_size;
    }
    if !scanned.gps_ifd.is_empty() {
        extra_ptrs.push((TAG_GPS_IFD, cursor as u32));
    }

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    write_classic_ifd_le(&mut out, &scanned.ifd0, &extra_ptrs, scanned.hdr.big_endian);
    if !scanned.exif_ifd.is_empty() {
        write_classic_ifd_le(&mut out, &scanned.exif_ifd, &[], scanned.hdr.big_endian);
    }
    if !scanned.gps_ifd.is_empty() {
        write_classic_ifd_le(&mut out, &scanned.gps_ifd, &[], scanned.hdr.big_endian);
    }
    Ok((scanned.orientation, Some(Arc::from(out))))
}

/// Compute `(ifd0_size, exif_size, total_size, extra_ptrs_count)` for a scanned EXIF tree
/// without copying any tag values (catching overlapping-tag amplification before allocation).
#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn borrowed_exif_serialized_size(
    scanned: &BorrowedExif<'_>,
    budget: &ResourceBudget,
) -> ImgResult<(u64, u64, u64, usize)> {
    let extra_ptrs_count =
        usize::from(!scanned.exif_ifd.is_empty()) + usize::from(!scanned.gps_ifd.is_empty());
    let ifd0_size = classic_ifd_serialized_size(&scanned.ifd0, extra_ptrs_count)?;
    let exif_size = if scanned.exif_ifd.is_empty() {
        0
    } else {
        classic_ifd_serialized_size(&scanned.exif_ifd, 0)?
    };
    let gps_size = if scanned.gps_ifd.is_empty() {
        0
    } else {
        classic_ifd_serialized_size(&scanned.gps_ifd, 0)?
    };
    let total_size = 8u64
        .checked_add(ifd0_size)
        .and_then(|v| v.checked_add(exif_size))
        .and_then(|v| v.checked_add(gps_size))
        .ok_or_else(|| ImgError::overflow("tiff_exif_total_size", None, None))?;
    budget.check_metadata_bytes(total_size)?;
    budget.check_alloc_bytes(total_size)?;
    if total_size > u64::from(u32::MAX) {
        return Err(ImgError::malformed(
            "extracted TIFF EXIF payload exceeds 4 GiB classic TIFF limit",
            None,
        ));
    }
    Ok((ifd0_size, exif_size, total_size, extra_ptrs_count))
}

/// Validate and compute the expanded serialized byte size of a raw EXIF blob for TIFF encoding
/// without copying tag values, enforcing `budget.check_metadata_bytes` and
/// `budget.check_alloc_bytes` against overlapping-tag amplification.
#[cfg(feature = "tiff")]
pub(crate) fn estimate_exif_tiff_encode_bytes(
    exif: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<u64> {
    let tiff = strip_exif_prefix(exif);
    budget.check_metadata_bytes(tiff.len() as u64)?;
    let Some(scanned) = scan_tiff_page_exif(tiff, 0, budget)? else {
        return Ok(0);
    };
    if scanned.ifd0.is_empty() && scanned.exif_ifd.is_empty() && scanned.gps_ifd.is_empty() {
        return Ok(0);
    }
    let (_, _, total_size, _) = borrowed_exif_serialized_size(&scanned, budget)?;
    Ok(total_size)
}

/// Parse a raw EXIF blob into native-endian IFD0 / `ExifIFD` / `GPSIFD` tags for `encode_tiff`,
/// enforcing `budget.check_metadata_bytes` and `budget.check_alloc_bytes` on the cumulative
/// expanded size before copying any tag values.
#[cfg(feature = "tiff")]
pub(crate) fn parse_exif_for_tiff_encode(
    exif: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<Option<ParsedExifTags>> {
    let tiff = strip_exif_prefix(exif);
    budget.check_metadata_bytes(tiff.len() as u64)?;
    let Some(scanned) = scan_tiff_page_exif(tiff, 0, budget)? else {
        return Ok(None);
    };
    if scanned.ifd0.is_empty() && scanned.exif_ifd.is_empty() && scanned.gps_ifd.is_empty() {
        return Ok(None);
    }
    let _ = borrowed_exif_serialized_size(&scanned, budget)?;
    let dst_be = cfg!(target_endian = "big");
    let convert = |list: Vec<BorrowedTag<'_>>| -> Vec<RawTiffTag> {
        list.into_iter()
            .map(|t| RawTiffTag {
                tag: t.tag,
                field_type: t.field_type,
                bytes: convert_value_endianness(
                    t.field_type,
                    t.bytes,
                    scanned.hdr.big_endian,
                    dst_be,
                ),
            })
            .collect()
    };
    Ok(Some(ParsedExifTags {
        ifd0: convert(scanned.ifd0),
        exif_ifd: convert(scanned.exif_ifd),
        gps_ifd: convert(scanned.gps_ifd),
    }))
}

#[inline]
fn read_u16(b: &[u8], big_endian: bool) -> u16 {
    if big_endian {
        u16::from_be_bytes([b[0], b[1]])
    } else {
        u16::from_le_bytes([b[0], b[1]])
    }
}

#[inline]
fn read_u32(b: &[u8], big_endian: bool) -> u32 {
    if big_endian {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn read_u64(b: &[u8], big_endian: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if big_endian {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}

#[cfg(all(
    any(target_arch = "wasm32", test),
    any(feature = "tiff", feature = "dng", feature = "raw")
))]
fn radix_order_u16(keys: &[u16]) -> Vec<usize> {
    let n = keys.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut nxt = vec![0usize; n];
    for shift in [0u32, 8] {
        let mut counts = [0usize; 256];
        for &idx in &cur {
            counts[usize::from((keys[idx] >> shift) as u8)] += 1;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &idx in &cur {
            let b = usize::from((keys[idx] >> shift) as u8);
            nxt[counts[b]] = idx;
            counts[b] += 1;
        }
        core::mem::swap(&mut cur, &mut nxt);
    }
    cur
}

#[cfg(all(
    any(target_arch = "wasm32", test),
    any(feature = "tiff", feature = "dng", feature = "raw")
))]
fn apply_radix_sort_u16<T>(items: &mut [T], key: impl Fn(&T) -> u16) {
    if items.len() <= 1 {
        return;
    }
    let keys: Vec<u16> = items.iter().map(key).collect();
    let mut order = radix_order_u16(&keys);
    for i in 0..items.len() {
        let mut cur = i;
        while order[cur] != i {
            let nxt = order[cur];
            items.swap(cur, nxt);
            order[cur] = cur;
            cur = nxt;
        }
        order[cur] = cur;
    }
}

#[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
fn sort_by_u16_stable<T>(items: &mut [T], key: impl Fn(&T) -> u16) {
    #[cfg(not(target_arch = "wasm32"))]
    items.sort_by_key(key);
    #[cfg(target_arch = "wasm32")]
    apply_radix_sort_u16(items, key);
}

#[cfg(all(test, any(feature = "tiff", feature = "dng", feature = "raw")))]
mod radix_sort_tests {
    use super::apply_radix_sort_u16;

    #[test]
    fn radix_sort_u16_matches_stable_sort_with_duplicates() {
        for n in [0usize, 1, 2, 3, 17, 257, 1024] {
            let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ (n as u64);
            let mut got: Vec<(u16, usize)> = (0..n)
                .map(|i| {
                    st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let k = if i % 5 == 0 {
                        ((st >> 32) as u16) & 0x0303
                    } else {
                        (st >> 48) as u16
                    };
                    (k, i)
                })
                .collect();
            let mut want = got.clone();
            want.sort_by_key(|e| e.0);
            apply_radix_sort_u16(&mut got, |e| e.0);
            assert_eq!(got, want, "n={n}");
        }
    }
}
