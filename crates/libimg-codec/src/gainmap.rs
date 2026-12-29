//! Bounded, zero-`unsafe` ISO/TS 21496-1 / UltraHDR gain-map types, parsers, and JPEG helpers.

use std::collections::HashSet;
use std::sync::Arc;

use libimg_core::{ImgError, ImgResult, ResourceBudget};
use libimg_io::SafeCursor;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// JPEG APP2 ISO/TS 21496-1 gain-map namespace prefix (including trailing NUL).
pub const ISO_21496_1_URN: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
/// AVIF / HEIF `auxC` URN identifying an HDR gain-map auxiliary image item.
pub const AVIF_GAIN_MAP_AUX_URN: &str = "urn:com:photo:aux:hdrgainmap";
/// JPEG APP1 standard XMP namespace prefix (including trailing NUL).
pub const JPEG_XMP_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
/// JPEG APP2 Multi-Picture Format (CIPA DC-007) prefix (including trailing NUL).
pub const JPEG_MPF_PREFIX: &[u8] = b"MPF\0";
/// JPEG APP2 ICC profile prefix (including trailing NUL).
pub const JPEG_ICC_PREFIX: &[u8] = b"ICC_PROFILE\0";

/// Classification of the metadata accompanying a [`GainMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GainMapKind {
    /// ISO/TS 21496-1 binary gain-map metadata (JPEG APP2, AVIF `tmap`, or JXL `jhgm`).
    Iso21496,
    /// UltraHDR / Adobe XMP `hdrgm` gain-map metadata (without ISO 21496-1 binary payload).
    UltraHdrXmp,
    /// Auxiliary HDR gain-map item (`urn:com:photo:aux:hdrgainmap`) without `tmap`/XMP metadata.
    Auxiliary,
}

/// Encoded bitstream format of [`GainMap::image_data`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GainMapImageFormat {
    /// Complete secondary JPEG bitstream (from an MPF UltraHDR / ISO 21496-1 JPEG).
    Jpeg,
    /// Raw AV1 (`av01`) item payload (from an AVIF gain-map auxiliary / `tmap` item).
    Av1,
    /// Bare JPEG XL codestream (from a JXL `jhgm` HDR gain-map box).
    #[cfg(any(feature = "jxl", not(target_arch = "wasm32")))]
    Jxl,
}

mod serde_arc_bytes {
    use super::*;

    pub fn serialize<S: Serializer>(val: &Arc<[u8]>, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(val.as_ref())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<[u8]>, D::Error> {
        let v: Vec<u8> = Vec::deserialize(d)?;
        Ok(Arc::from(v))
    }
}

mod serde_opt_arc_bytes {
    use super::*;

    pub fn serialize<S: Serializer>(val: &Option<Arc<[u8]>>, s: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(b) => s.serialize_some(b.as_ref()),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Arc<[u8]>>, D::Error> {
        let v: Option<Vec<u8>> = Option::deserialize(d)?;
        Ok(v.map(Arc::from))
    }
}

/// Preserved HDR gain-map payload from a JPEG (MPF), AVIF (`tmap`/`auxl`), or JXL (`jhgm`).
///
/// Cloning is `O(1)` because all byte buffers are stored in [`Arc<[u8]>`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GainMap {
    /// Metadata kind describing how this gain map was signaled.
    pub kind: GainMapKind,
    /// Encoded format of [`Self::image_data`].
    pub image_format: GainMapImageFormat,
    /// Raw encoded secondary gain-map image bytes.
    #[serde(with = "serde_arc_bytes")]
    pub image_data: Arc<[u8]>,
    /// Gain-map width in pixels when known from the secondary header or AVIF `ispe`.
    pub width: Option<u32>,
    /// Gain-map height in pixels when known from the secondary header or AVIF `ispe`.
    pub height: Option<u32>,
    /// Raw ISO/TS 21496-1 `GainMapMetadata` bytes starting at `minimum_version: u16`
    /// (without the JPEG APP2 URN prefix or AVIF `tmap` 1-byte version prefix).
    #[serde(with = "serde_opt_arc_bytes", default)]
    pub iso_21496: Option<Arc<[u8]>>,
    /// Raw XMP packet bytes containing `hdrgm` metadata (from the gain-map image or item).
    #[serde(with = "serde_opt_arc_bytes", default)]
    pub xmp: Option<Arc<[u8]>>,
    /// Optional primary-image XMP packet (e.g. UltraHDR `Container:Directory` + `hdrgm:Version`).
    #[serde(with = "serde_opt_arc_bytes", default)]
    pub primary_xmp: Option<Arc<[u8]>>,
    /// Optional raw AVIF `av1C` codec configuration property bytes for the gain-map `av01` item.
    #[serde(with = "serde_opt_arc_bytes", default)]
    pub av1c: Option<Arc<[u8]>>,
}

impl GainMap {
    /// Total size of attached metadata blobs (`iso_21496`, `xmp`, `primary_xmp`, `av1c`) in bytes.
    pub fn metadata_bytes(&self) -> u64 {
        let len = |o: &Option<Arc<[u8]>>| o.as_ref().map_or(0u64, |b| b.len() as u64);
        len(&self.iso_21496)
            .saturating_add(len(&self.xmp))
            .saturating_add(len(&self.primary_xmp))
            .saturating_add(len(&self.av1c))
    }

    /// Total size of `image_data` plus attached metadata blobs in bytes.
    pub fn total_bytes(&self) -> u64 {
        (self.image_data.len() as u64).saturating_add(self.metadata_bytes())
    }

    /// Parse [`Self::iso_21496`] into structured [`Iso21496Metadata`], if present.
    pub fn parse_iso_21496(&self) -> ImgResult<Option<Iso21496Metadata>> {
        self.iso_21496.as_deref().map(parse_iso_21496_1).transpose()
    }
}

/// Per-channel rational parameters of an ISO/TS 21496-1 gain map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Iso21496Channel {
    pub gain_map_min_n: i32,
    pub gain_map_min_d: u32,
    pub gain_map_max_n: i32,
    pub gain_map_max_d: u32,
    pub gamma_n: u32,
    pub gamma_d: u32,
    pub base_offset_n: i32,
    pub base_offset_d: u32,
    pub alternate_offset_n: i32,
    pub alternate_offset_d: u32,
}

/// Parsed ISO/TS 21496-1 version-0 binary gain-map metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Iso21496Metadata {
    pub minimum_version: u16,
    pub writer_version: u16,
    pub is_multichannel: bool,
    pub use_base_color_space: bool,
    pub base_hdr_headroom_n: u32,
    pub base_hdr_headroom_d: u32,
    pub alternate_hdr_headroom_n: u32,
    pub alternate_hdr_headroom_d: u32,
    /// Either 1 channel (single-channel) or 3 channels (RGB multichannel).
    pub channels: Vec<Iso21496Channel>,
}

/// Parse an ISO/TS 21496-1 binary `GainMapMetadata` payload (starting at `minimum_version`).
///
/// Rejects `minimum_version != 0` with [`ImgError::UnsupportedFeature`], and truncated payloads,
/// zero denominators, or zero `gamma_n` with [`ImgError::MalformedContainer`].
pub fn parse_iso_21496_1(bytes: &[u8]) -> ImgResult<Iso21496Metadata> {
    let mut cur = SafeCursor::new(bytes);
    if bytes.len() >= 2 {
        let minimum_version = u16::from_be_bytes([bytes[0], bytes[1]]);
        if minimum_version != 0 {
            return Err(ImgError::unsupported(
                format!("unsupported ISO 21496-1 minimum_version {minimum_version}"),
                Some(0),
            ));
        }
    }
    if bytes.len() < 21 {
        return Err(ImgError::malformed_bounds(
            "ISO 21496-1 gain-map metadata shorter than 21-byte header",
            Some(0),
            21,
            bytes.len() as u64,
        ));
    }
    let minimum_version = cur.read_u16_be()?;
    let writer_version = cur.read_u16_be()?;
    let flags = cur.read_u8()?;
    let is_multichannel = (flags & 0x80) != 0;
    let use_base_color_space = (flags & 0x40) != 0;
    let base_hdr_headroom_n = cur.read_u32_be()?;
    let base_hdr_headroom_d = cur.read_u32_be()?;
    let alternate_hdr_headroom_n = cur.read_u32_be()?;
    let alternate_hdr_headroom_d = cur.read_u32_be()?;
    if base_hdr_headroom_d == 0 || alternate_hdr_headroom_d == 0 {
        return Err(ImgError::malformed(
            "ISO 21496-1 HDR headroom denominator must be non-zero",
            Some(5),
        ));
    }
    let channel_count = if is_multichannel { 3usize } else { 1usize };
    let needed = 21usize + channel_count * 40;
    if bytes.len() < needed {
        return Err(ImgError::malformed_bounds(
            "truncated ISO 21496-1 gain-map channel parameters",
            Some(21),
            needed as u64,
            bytes.len() as u64,
        ));
    }
    let mut channels = Vec::with_capacity(channel_count);
    for _ in 0..channel_count {
        let ch_off = cur.stream_offset();
        let gain_map_min_n = cur.read_u32_be()? as i32;
        let gain_map_min_d = cur.read_u32_be()?;
        let gain_map_max_n = cur.read_u32_be()? as i32;
        let gain_map_max_d = cur.read_u32_be()?;
        let gamma_n = cur.read_u32_be()?;
        let gamma_d = cur.read_u32_be()?;
        let base_offset_n = cur.read_u32_be()? as i32;
        let base_offset_d = cur.read_u32_be()?;
        let alternate_offset_n = cur.read_u32_be()? as i32;
        let alternate_offset_d = cur.read_u32_be()?;
        if gain_map_min_d == 0
            || gain_map_max_d == 0
            || gamma_d == 0
            || gamma_n == 0
            || base_offset_d == 0
            || alternate_offset_d == 0
        {
            return Err(ImgError::malformed(
                "ISO 21496-1 channel parameter has zero denominator or zero gamma",
                Some(ch_off),
            ));
        }
        channels.push(Iso21496Channel {
            gain_map_min_n,
            gain_map_min_d,
            gain_map_max_n,
            gain_map_max_d,
            gamma_n,
            gamma_d,
            base_offset_n,
            base_offset_d,
            alternate_offset_n,
            alternate_offset_d,
        });
    }
    Ok(Iso21496Metadata {
        minimum_version,
        writer_version,
        is_multichannel,
        use_base_color_space,
        base_hdr_headroom_n,
        base_hdr_headroom_d,
        alternate_hdr_headroom_n,
        alternate_hdr_headroom_d,
        channels,
    })
}

/// Returns `true` when an XMP packet signals UltraHDR / `hdrgm` or a `GainMap` directory item.
pub(crate) fn xmp_indicates_gain_map(xmp: &[u8]) -> bool {
    contains_bytes(xmp, b"http://ns.adobe.com/hdr-gain-map/1.0/")
        || contains_bytes(xmp, b"hdrgm:Version")
        || contains_bytes(xmp, b"hdrgm:GainMapMax")
        || contains_bytes(xmp, b"Item:Semantic=\"GainMap\"")
        || contains_bytes(xmp, b"Item:Semantic='GainMap'")
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Single MP Entry parsed from a JPEG APP2 `MPF\0` MP Index IFD (CIPA DC-007 §5.2.3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MpfEntry {
    pub size: u32,
    pub abs_offset: u64,
}

/// Parse the MP Index IFD from a JPEG APP2 `MPF\0` payload (including the `MPF\0` prefix).
///
/// `mpf_payload_offset` is the byte offset of `MPF\0` within the enclosing JPEG file;
/// non-primary entry offsets are resolved relative to `mpf_payload_offset + 4`.
pub(crate) fn parse_mpf_entries(
    mpf_payload: &[u8],
    mpf_payload_offset: u64,
    max_entries: u32,
) -> ImgResult<Vec<MpfEntry>> {
    let Some(tiff) = mpf_payload.strip_prefix(JPEG_MPF_PREFIX) else {
        return Err(ImgError::malformed(
            "MPF segment missing MPF\\0 prefix",
            None,
        ));
    };
    if tiff.len() < 8 {
        return Err(ImgError::malformed("truncated MPF TIFF header", None));
    }
    let be = match &tiff[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return Err(ImgError::malformed("invalid MPF byte order", None)),
    };
    let r16 = |b: &[u8]| {
        if be {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        }
    };
    let r32 = |b: &[u8]| {
        if be {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }
    };
    if r16(&tiff[2..4]) != 42 {
        return Err(ImgError::malformed("invalid MPF TIFF magic", None));
    }
    let ifd_off = r32(&tiff[4..8]) as usize;
    let count_end = ifd_off
        .checked_add(2)
        .ok_or_else(|| ImgError::overflow("mpf_ifd_off", None, None))?;
    if ifd_off < 8 || count_end > tiff.len() {
        return Err(ImgError::malformed("MPF IFD offset out of bounds", None));
    }
    let tag_count = r16(&tiff[ifd_off..count_end]);
    if u32::from(tag_count) > max_entries {
        return Err(ImgError::malformed_bounds(
            "MPF IFD entry count exceeds limit",
            None,
            u64::from(max_entries),
            u64::from(tag_count),
        ));
    }
    let entries_end = count_end
        .checked_add(usize::from(tag_count) * 12)
        .ok_or_else(|| ImgError::overflow("mpf_ifd_end", None, None))?;
    if entries_end > tiff.len() {
        return Err(ImgError::malformed("truncated MPF IFD entries", None));
    }

    let mut num_images: Option<u32> = None;
    let mut mp_entry_slice: Option<&[u8]> = None;
    for i in 0..usize::from(tag_count) {
        let e = &tiff[count_end + i * 12..count_end + (i + 1) * 12];
        let tag = r16(&e[0..2]);
        let ftype = r16(&e[2..4]);
        let count = r32(&e[4..8]);
        match tag {
            0xB001 if ftype == 4 && count == 1 => {
                num_images = Some(r32(&e[8..12]));
            }
            0xB002 if ftype == 7 => {
                let byte_len = count as usize;
                if byte_len == 0 || !byte_len.is_multiple_of(16) {
                    return Err(ImgError::malformed(
                        "MPF MPEntry byte count must be a non-zero multiple of 16",
                        None,
                    ));
                }
                let val_off = r32(&e[8..12]) as usize;
                let val_end = val_off
                    .checked_add(byte_len)
                    .ok_or_else(|| ImgError::overflow("mpf_entry_end", None, None))?;
                if val_end > tiff.len() {
                    return Err(ImgError::malformed("MPF MPEntry out of bounds", None));
                }
                mp_entry_slice = Some(&tiff[val_off..val_end]);
            }
            _ => {}
        }
    }

    let Some(raw) = mp_entry_slice else {
        return Ok(Vec::new());
    };
    let actual_count = raw.len() / 16;
    let declared = num_images.map_or(actual_count, |n| n as usize);
    if declared != actual_count {
        return Err(ImgError::malformed(
            "MPF NumberOfImages does not match MPEntry count",
            None,
        ));
    }
    if actual_count > max_entries as usize {
        return Err(ImgError::malformed_bounds(
            "MPF image count exceeds limit",
            None,
            u64::from(max_entries),
            actual_count as u64,
        ));
    }

    let tiff_base = mpf_payload_offset
        .checked_add(4)
        .ok_or_else(|| ImgError::overflow("mpf_tiff_base", Some(mpf_payload_offset), Some(4)))?;
    let mut out = Vec::with_capacity(actual_count);
    for i in 0..actual_count {
        let rec = &raw[i * 16..(i + 1) * 16];
        let size = r32(&rec[4..8]);
        let rel_off = r32(&rec[8..12]);
        let abs_offset = if i == 0 {
            0
        } else {
            tiff_base.checked_add(u64::from(rel_off)).ok_or_else(|| {
                ImgError::overflow(
                    "mpf_entry_abs_offset",
                    Some(tiff_base),
                    Some(u64::from(rel_off)),
                )
            })?
        };
        out.push(MpfEntry { size, abs_offset });
    }
    Ok(out)
}

/// Fixed byte length of the 2-image MPF APP2 segment produced by [`build_mpf_app2_segment`].
#[cfg(feature = "jpeg")]
pub(crate) const MPF_APP2_SEGMENT_LEN: usize = 90;

/// Build a fixed-size 90-byte big-endian JPEG APP2 `MPF\0` segment referencing a primary JPEG
/// and one secondary gain-map JPEG (CIPA DC-007 §5.2).
///
/// `secondary_offset_from_mpf_tiff` is relative to byte 8 of this segment (immediately after
/// `FF E2 <len:2> MPF\0`).
#[cfg(feature = "jpeg")]
pub(crate) fn build_mpf_app2_segment(
    primary_size: u32,
    secondary_size: u32,
    secondary_offset_from_mpf_tiff: u32,
) -> [u8; MPF_APP2_SEGMENT_LEN] {
    let mut buf = [0u8; MPF_APP2_SEGMENT_LEN];
    buf[0..2].copy_from_slice(&[0xFF, 0xE2]);
    buf[2..4].copy_from_slice(&88u16.to_be_bytes()); // length excluding FF E2
    buf[4..8].copy_from_slice(JPEG_MPF_PREFIX);
    // TIFF header at offset 8 (relative 0)
    buf[8..10].copy_from_slice(b"MM");
    buf[10..12].copy_from_slice(&42u16.to_be_bytes());
    buf[12..16].copy_from_slice(&8u32.to_be_bytes());
    // MP Index IFD at offset 16 (relative 8): 3 entries
    buf[16..18].copy_from_slice(&3u16.to_be_bytes());
    // Tag 0xB000: MPFVersion = UNDEFINED[4] "0100"
    buf[18..20].copy_from_slice(&0xB000u16.to_be_bytes());
    buf[20..22].copy_from_slice(&7u16.to_be_bytes());
    buf[22..26].copy_from_slice(&4u32.to_be_bytes());
    buf[26..30].copy_from_slice(b"0100");
    // Tag 0xB001: NumberOfImages = LONG[1] 2
    buf[30..32].copy_from_slice(&0xB001u16.to_be_bytes());
    buf[32..34].copy_from_slice(&4u16.to_be_bytes());
    buf[34..38].copy_from_slice(&1u32.to_be_bytes());
    buf[38..42].copy_from_slice(&2u32.to_be_bytes());
    // Tag 0xB002: MPEntry = UNDEFINED[32] at relative offset 8 + 2 + 36 + 4 = 50
    buf[42..44].copy_from_slice(&0xB002u16.to_be_bytes());
    buf[44..46].copy_from_slice(&7u16.to_be_bytes());
    buf[46..50].copy_from_slice(&32u32.to_be_bytes());
    buf[50..54].copy_from_slice(&50u32.to_be_bytes());
    // Next IFD = 0 (bytes 54..58 already zero)
    // Entry 0 (primary baseline MP JPEG, representative image flag 0x2000_0000 | 0x0003_0000)
    buf[58..62].copy_from_slice(&0x2003_0000u32.to_be_bytes());
    buf[62..66].copy_from_slice(&primary_size.to_be_bytes());
    buf[66..70].copy_from_slice(&0u32.to_be_bytes());
    // Entry 1 (secondary JPEG, undefined MP type 0x0000_0000)
    buf[74..78].copy_from_slice(&0x0000_0000u32.to_be_bytes());
    buf[78..82].copy_from_slice(&secondary_size.to_be_bytes());
    buf[82..86].copy_from_slice(&secondary_offset_from_mpf_tiff.to_be_bytes());
    buf
}

/// Zero-allocation check for whether a secondary JPEG's leading APP markers signal a gain map,
/// charging every inspected marker and byte against shared caller-supplied budgets.
fn jpeg_header_signals_gain_map(
    jpeg: &[u8],
    remaining_markers: &mut u32,
    remaining_bytes: &mut u64,
) -> bool {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return false;
    }
    let mut pos = 2usize;
    while pos + 1 < jpeg.len() && *remaining_markers > 0 && *remaining_bytes > 0 {
        if jpeg[pos] != 0xFF {
            return false;
        }
        while pos < jpeg.len() && jpeg[pos] == 0xFF {
            if *remaining_bytes == 0 {
                return false;
            }
            *remaining_bytes -= 1;
            pos += 1;
        }
        if pos >= jpeg.len() || *remaining_bytes == 0 {
            return false;
        }
        let marker = jpeg[pos];
        *remaining_bytes -= 1;
        pos += 1;
        *remaining_markers -= 1;
        if marker == 0xDA || marker == 0xD9 {
            return false;
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > jpeg.len() || *remaining_bytes < 2 {
            return false;
        }
        *remaining_bytes -= 2;
        let seg_len = usize::from(u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]));
        if seg_len < 2 {
            return false;
        }
        let payload_start = pos + 2;
        let Some(payload_end) = pos.checked_add(seg_len) else {
            return false;
        };
        if payload_end > jpeg.len() {
            return false;
        }
        let payload = &jpeg[payload_start..payload_end];
        if marker == 0xE2 {
            let prefix_len = payload.len().min(ISO_21496_1_URN.len()) as u64;
            if *remaining_bytes < prefix_len {
                return false;
            }
            *remaining_bytes -= prefix_len;
            if payload.starts_with(ISO_21496_1_URN) {
                return true;
            }
        } else if marker == 0xE1 {
            let prefix_len = payload.len().min(JPEG_XMP_PREFIX.len()) as u64;
            if *remaining_bytes < prefix_len {
                return false;
            }
            *remaining_bytes -= prefix_len;
            if let Some(xmp) = payload.strip_prefix(JPEG_XMP_PREFIX) {
                let xmp_len = xmp.len() as u64;
                if xmp_len <= *remaining_bytes {
                    *remaining_bytes -= xmp_len;
                    if xmp_indicates_gain_map(xmp) {
                        return true;
                    }
                }
            }
        }
        pos = payload_end;
    }
    false
}

/// Candidate result from scanning MPF secondary entries (`entries[1..]`).
pub(crate) struct MpfSecondaryScan<'a> {
    pub signaled: Option<(u64, &'a [u8])>,
    #[cfg(feature = "jpeg")]
    pub first_unsignaled: Option<(u64, &'a [u8])>,
    #[cfg(feature = "jpeg")]
    pub first_oob_err: Option<ImgError>,
}

/// Scan `entries[1..]` for the first in-bounds secondary JPEG whose leading APP markers signal a
/// gain map. Deduplicates repeated `(abs_offset, size)` spans and bounds cumulative inspected
/// markers (`budget.max_ifd_entries`) and bytes (`min(src.len(), max(max_metadata_bytes, 64 KiB))`)
/// so repeated/overlapping MPF entries cannot trigger `O(N^2)` scanning.
pub(crate) fn find_mpf_gain_map_secondary<'a>(
    src: &'a [u8],
    eoi_end: u64,
    entries: &[MpfEntry],
    budget: &ResourceBudget,
) -> MpfSecondaryScan<'a> {
    let mut rem_markers = budget.max_ifd_entries;
    let mut rem_bytes = (src.len() as u64).min(budget.max_metadata_bytes.max(65_536));
    let dedup = entries.len() > 2;
    // On 32-bit targets `end <= src.len() <= u32::MAX`, so `(abs_offset, size)` packs losslessly
    // into `u64` and reuses the `HashSet<u64>` monomorphization shared with `CycleGuard`.
    #[cfg(target_pointer_width = "32")]
    let mut seen_spans: HashSet<u64> = HashSet::new();
    #[cfg(not(target_pointer_width = "32"))]
    let mut seen_spans: HashSet<(u64, u32)> = HashSet::new();
    let mut out = MpfSecondaryScan {
        signaled: None,
        #[cfg(feature = "jpeg")]
        first_unsignaled: None,
        #[cfg(feature = "jpeg")]
        first_oob_err: None,
    };

    for entry in entries.iter().skip(1) {
        if entry.size == 0 {
            continue;
        }
        let Some(end) = entry.abs_offset.checked_add(u64::from(entry.size)) else {
            #[cfg(feature = "jpeg")]
            if out.first_oob_err.is_none() {
                out.first_oob_err = Some(ImgError::overflow(
                    "mpf_secondary_end",
                    Some(entry.abs_offset),
                    Some(u64::from(entry.size)),
                ));
            }
            continue;
        };
        if entry.abs_offset < eoi_end || end > src.len() as u64 {
            #[cfg(feature = "jpeg")]
            if out.first_oob_err.is_none() {
                out.first_oob_err = Some(ImgError::malformed_bounds(
                    "JPEG MPF gain-map secondary image overlaps primary or exceeds file bounds",
                    Some(entry.abs_offset),
                    src.len() as u64,
                    end,
                ));
            }
            continue;
        }
        #[cfg(target_pointer_width = "32")]
        let span_key = (entry.abs_offset << 32) | u64::from(entry.size);
        #[cfg(not(target_pointer_width = "32"))]
        let span_key = (entry.abs_offset, entry.size);
        if dedup && !seen_spans.insert(span_key) {
            continue;
        }
        let sec_slice = &src[entry.abs_offset as usize..end as usize];
        if jpeg_header_signals_gain_map(sec_slice, &mut rem_markers, &mut rem_bytes) {
            out.signaled = Some((entry.abs_offset, sec_slice));
            break;
        }
        #[cfg(feature = "jpeg")]
        if out.first_unsignaled.is_none() {
            out.first_unsignaled = Some((entry.abs_offset, sec_slice));
        }
    }
    out
}

/// Borrowed metadata segments discovered in a single JPEG bitstream (up to its `EOI`).
#[cfg(feature = "jpeg")]
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct JpegMetaScan<'a> {
    pub exif: Option<&'a [u8]>,
    pub iso_21496: Option<&'a [u8]>,
    pub gain_map_xmp: Option<&'a [u8]>,
    pub mpf: Option<(&'a [u8], u64)>,
    pub eoi_end: usize,
}

#[cfg(all(test, feature = "jpeg"))]
thread_local! {
    pub(crate) static JPEG_META_SCAN_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Scan a JPEG bitstream's markers up to its primary `EOI`, recording borrowed APP1/APP2
/// metadata slices without allocating.
#[cfg(feature = "jpeg")]
pub(crate) fn scan_jpeg_metadata<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<JpegMetaScan<'a>> {
    #[cfg(test)]
    JPEG_META_SCAN_CALLS.with(|c| c.set(c.get() + 1));
    if src.len() < 4 || src[0] != 0xFF || src[1] != 0xD8 {
        return Err(ImgError::malformed("JPEG missing SOI marker", Some(0)));
    }
    let mut scan = JpegMetaScan::default();
    let mut pos = 2usize;
    let mut markers = 0u32;
    while pos < src.len() {
        if src[pos] != 0xFF {
            return Err(ImgError::malformed(
                "expected JPEG marker prefix 0xFF",
                Some(pos as u64),
            ));
        }
        while pos < src.len() && src[pos] == 0xFF {
            pos += 1;
        }
        if pos >= src.len() {
            return Err(ImgError::malformed(
                "truncated JPEG marker stream",
                Some(pos as u64),
            ));
        }
        let marker = src[pos];
        pos += 1;
        if marker == 0xD9 {
            scan.eoi_end = pos;
            return Ok(scan);
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        markers = markers.saturating_add(1);
        budget.check_ifd_entries(markers)?;
        if pos + 2 > src.len() {
            return Err(ImgError::malformed(
                "truncated JPEG segment length",
                Some(pos as u64),
            ));
        }
        let seg_len = usize::from(u16::from_be_bytes([src[pos], src[pos + 1]]));
        if seg_len < 2 {
            return Err(ImgError::malformed(
                "JPEG marker segment length < 2",
                Some(pos as u64),
            ));
        }
        let payload_start = pos + 2;
        let payload_end = pos.checked_add(seg_len).ok_or_else(|| {
            ImgError::overflow("jpeg_seg_end", Some(pos as u64), Some(seg_len as u64))
        })?;
        if payload_end > src.len() {
            return Err(ImgError::malformed(
                "JPEG marker segment exceeds buffer",
                Some(pos as u64),
            ));
        }
        let payload = &src[payload_start..payload_end];
        match marker {
            0xE1 => {
                if scan.exif.is_none()
                    && let Some(exif) = payload.strip_prefix(crate::exif::JPEG_EXIF_PREFIX)
                {
                    scan.exif = Some(exif);
                } else if scan.gain_map_xmp.is_none()
                    && let Some(xmp) = payload.strip_prefix(JPEG_XMP_PREFIX)
                    && xmp_indicates_gain_map(xmp)
                {
                    scan.gain_map_xmp = Some(xmp);
                }
            }
            0xE2 => {
                if scan.iso_21496.is_none()
                    && let Some(iso) = payload.strip_prefix(ISO_21496_1_URN)
                {
                    scan.iso_21496 = Some(iso);
                } else if scan.mpf.is_none() && payload.starts_with(JPEG_MPF_PREFIX) {
                    scan.mpf = Some((payload, payload_start as u64));
                }
            }
            _ => {}
        }
        pos = payload_end;
        if marker == 0xDA {
            // Skip entropy-coded scan data until the next non-stuffed, non-RST marker.
            let Some((rel, true)) = crate::preflight::skip_jpeg_entropy_to_marker(&src[pos..])
            else {
                return Err(ImgError::malformed(
                    "truncated JPEG entropy scan missing EOI",
                    Some(src.len() as u64),
                ));
            };
            pos += rel;
        }
    }
    Err(ImgError::malformed(
        "JPEG missing EOI marker",
        Some(src.len() as u64),
    ))
}

/// Extract a validated, budget-checked [`GainMap`] from a JPEG container (MPF secondary image
/// paired with ISO/TS 21496-1 APP2 and/or UltraHDR XMP `hdrgm`).
#[cfg(feature = "jpeg")]
pub(crate) fn extract_jpeg_gain_map(
    src: &[u8],
    primary: &JpegMetaScan<'_>,
    prior_meta_bytes: u64,
    held_live_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Option<GainMap>> {
    let Some((mpf_payload, mpf_offset)) = primary.mpf else {
        return Ok(None);
    };
    let primary_signals = primary.iso_21496.is_some() || primary.gain_map_xmp.is_some();
    let entries = match parse_mpf_entries(mpf_payload, mpf_offset, budget.max_ifd_entries) {
        Ok(e) => e,
        Err(err) if primary_signals => return Err(err),
        Err(_) => return Ok(None),
    };
    if entries.len() < 2 {
        return Ok(None);
    }

    // Prefer the first in-bounds secondary entry that explicitly signals a gain map (so 3+ entry
    // MPF JPEGs with a leading thumbnail/depth map do not pick the wrong entry). Only when
    // `primary_signals` is true and no entry signaled do we surface an OOB error or fall back to
    // the first unsignaled secondary entry.
    let mpf_scan = find_mpf_gain_map_secondary(src, primary.eoi_end as u64, &entries, budget);
    let (sec_offset, sec_slice) = if let Some(hit) = mpf_scan.signaled {
        hit
    } else if primary_signals {
        if let Some(err) = mpf_scan.first_oob_err {
            return Err(err);
        }
        let Some(fallback) = mpf_scan.first_unsignaled else {
            return Ok(None);
        };
        fallback
    } else {
        return Ok(None);
    };

    // Enforce chunk, container preflight (dimensions/live bytes/metadata), and cumulative
    // live-byte + metadata budgets BEFORE copying the secondary gain-map image.
    let sec_len = sec_slice.len() as u64;
    budget.check_chunk_bytes(sec_len)?;
    let sec_report = crate::preflight::check_container_preflight(sec_slice, budget)?;
    if sec_report.container != crate::ContainerKind::Jpeg {
        return Err(ImgError::malformed(
            "JPEG MPF gain-map secondary image is not a JPEG container",
            Some(sec_offset),
        ));
    }
    let sec_scan = scan_jpeg_metadata(sec_slice, budget)?;

    // Prefer full ISO 21496-1 metadata from the secondary JPEG; fall back to primary if it
    // carries a full payload (not merely the 4-byte version-only primary stub).
    let iso_bytes = sec_scan
        .iso_21496
        .or_else(|| primary.iso_21496.filter(|b| b.len() > 4));
    if let Some(iso) = iso_bytes {
        let _ = parse_iso_21496_1(iso)?;
    } else if let Some(stub) = primary.iso_21496 {
        if stub.len() < 4 {
            return Err(ImgError::malformed_bounds(
                "JPEG primary ISO 21496-1 APP2 version header shorter than 4 bytes",
                None,
                4,
                stub.len() as u64,
            ));
        }
        let min_ver = u16::from_be_bytes([stub[0], stub[1]]);
        if min_ver != 0 {
            return Err(ImgError::unsupported(
                format!("unsupported ISO 21496-1 minimum_version {min_ver}"),
                None,
            ));
        }
    }
    let xmp_bytes = sec_scan.gain_map_xmp;
    let primary_xmp_bytes = primary.gain_map_xmp;
    let kind = if iso_bytes.is_some() || primary.iso_21496.is_some() {
        GainMapKind::Iso21496
    } else if xmp_bytes.is_some() || primary_xmp_bytes.is_some() {
        GainMapKind::UltraHdrXmp
    } else {
        return Ok(None);
    };

    let gm_meta_bytes = (iso_bytes.map_or(0, <[u8]>::len) as u64)
        .checked_add(xmp_bytes.map_or(0, <[u8]>::len) as u64)
        .and_then(|v| v.checked_add(primary_xmp_bytes.map_or(0, <[u8]>::len) as u64))
        .ok_or_else(|| ImgError::overflow("jpeg_gainmap_meta_bytes", None, None))?;
    let total_meta = prior_meta_bytes
        .checked_add(gm_meta_bytes)
        .ok_or_else(|| ImgError::overflow("jpeg_total_meta_bytes", None, None))?;
    budget.check_metadata_bytes(total_meta)?;

    let total_live = held_live_bytes
        .checked_add(sec_len)
        .and_then(|v| v.checked_add(gm_meta_bytes))
        .ok_or_else(|| ImgError::overflow("jpeg_gainmap_live_bytes", None, None))?;
    budget.check_alloc_bytes(total_live)?;

    Ok(Some(GainMap {
        kind,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(sec_slice),
        width: sec_report.width,
        height: sec_report.height,
        iso_21496: iso_bytes.map(Arc::from),
        xmp: xmp_bytes.map(Arc::from),
        primary_xmp: primary_xmp_bytes.map(Arc::from),
        av1c: None,
    }))
}
