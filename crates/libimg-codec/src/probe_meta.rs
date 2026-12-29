//! Zero-pixel, `ResourceBudget`-bounded container metadata extraction and
//! structured EXIF / XMP summary parsing (JPEG, PNG, WebP, TIFF/DNG/RAW,
//! AVIF/ISOBMFF, and JXL).
//!
//! Skips image entropy, `IDAT`, `VP8`/`VP8L`/`ANMF`, `mdat`, and TIFF/RAW pixel
//! strips/tiles via positional [`ByteSource`] range reads. Never decodes pixels.
//!
//! Gated to `not(target_arch = "wasm32")` so `minimal` and `web_default` WASM
//! bundles remain byte-identical (`+0 B`).

use std::collections::BTreeSet;

use libimg_core::{
    BudgetKind, Cicp, CrsSettings, ImgError, ImgResult, IoErrorKind, Orientation, Primaries,
    ResourceBudget, TransferFn, XmpDocument,
};
use libimg_io::container::{TiffHeader, parse_tiff_header};
use libimg_io::deflate::decompress_zlib_with_budget;
use libimg_io::isobmff::{
    IsobmffMeta, ItemProperty, guard_from_budget, parse_meta_box, read_box_span_at,
};
use libimg_io::{ByteSource, CycleGuard, SliceSource};
use serde::{Deserialize, Serialize};

use crate::exif::{
    JPEG_EXIF_PREFIX, TAG_EXIF_IFD, TAG_GPS_IFD, TAG_ORIENTATION, strip_exif_prefix,
    unwrap_heif_exif,
};
use crate::gainmap::{JPEG_ICC_PREFIX, JPEG_MPF_PREFIX, JPEG_XMP_PREFIX, parse_mpf_entries};
use crate::preflight::{ContainerKind, sniff_container};
use crate::ultrahdr::{GainMapParams, parse_hdrgm_xmp};

const MAX_PROBE_SEGMENTS: u32 = 4_096;
const MAX_EXIF_STRING_BYTES: usize = 1_024;
const MAX_MPF_SECONDARY_PROBES: usize = 4;
const MAX_JXL_HEADER_PREFIX_BYTES: u64 = 256 * 1024;
const PNG_XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp";
const JXL_CONTAINER_SIG: &[u8; 12] = b"\x00\x00\x00\x0cJXL \r\n\x87\n";
const RAF_MAGIC: &[u8; 16] = b"FUJIFILMCCD-RAW ";

// TIFF / EXIF tag IDs (TIFF 6.0, CIPA DC-008 EXIF 2.32/3.0, Adobe DNG 1.7).
const TAG_MAKE: u16 = 0x010F;
const TAG_MODEL: u16 = 0x0110;
const TAG_DATE_TIME: u16 = 0x0132;
const TAG_XML_PACKET: u16 = 0x02BC;
const TAG_ICC_PROFILE: u16 = 0x8773;
const TAG_CAMERA_SERIAL_DNG: u16 = 0xC62F;

const TAG_EXPOSURE_TIME: u16 = 0x829A;
const TAG_F_NUMBER: u16 = 0x829D;
const TAG_ISO_SENSITIVITY: u16 = 0x8827;
const TAG_RECOMMENDED_EXPOSURE_INDEX: u16 = 0x8832;
const TAG_ISO_SPEED: u16 = 0x8833;
const TAG_DATE_TIME_ORIGINAL: u16 = 0x9003;
const TAG_DATE_TIME_DIGITIZED: u16 = 0x9004;
const TAG_OFFSET_TIME: u16 = 0x9010;
const TAG_OFFSET_TIME_ORIGINAL: u16 = 0x9011;
const TAG_SHUTTER_SPEED_VALUE: u16 = 0x9201;
const TAG_APERTURE_VALUE: u16 = 0x9202;
const TAG_EXPOSURE_BIAS_VALUE: u16 = 0x9204;
const TAG_FOCAL_LENGTH: u16 = 0x920A;
const TAG_SUBSEC_TIME: u16 = 0x9290;
const TAG_SUBSEC_TIME_ORIGINAL: u16 = 0x9291;
const TAG_BODY_SERIAL_NUMBER: u16 = 0xA431;
const TAG_LENS_MAKE: u16 = 0xA433;
const TAG_LENS_MODEL: u16 = 0xA434;
const TAG_LENS_SERIAL_NUMBER: u16 = 0xA435;

const TAG_GPS_LAT_REF: u16 = 0x0001;
const TAG_GPS_LAT: u16 = 0x0002;
const TAG_GPS_LON_REF: u16 = 0x0003;
const TAG_GPS_LON: u16 = 0x0004;
const TAG_GPS_ALT_REF: u16 = 0x0005;
const TAG_GPS_ALT: u16 = 0x0006;

/// Which metadata families [`probe_container_metadata`] should extract.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MetadataProbeOptions {
    /// Extract and parse EXIF capture metadata into [`ExifSummary`].
    pub exif: bool,
    /// Extract raw ICC profile bytes and/or container CICP signaling.
    pub icc: bool,
    /// Extract and parse XMP metadata (plus `hdrgm:` gain-map XMP when present).
    pub xmp: bool,
}

impl MetadataProbeOptions {
    /// Request all three metadata families (EXIF, ICC/CICP, and XMP).
    #[inline]
    pub const fn all() -> Self {
        Self {
            exif: true,
            icc: true,
            xmp: true,
        }
    }

    /// Returns `true` when at least one metadata family is requested.
    #[inline]
    pub const fn any(self) -> bool {
        self.exif || self.icc || self.xmp
    }
}

/// Validated WGS-84-style EXIF GPS coordinates in signed decimal degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExifGps {
    /// Latitude in `[-90.0, 90.0]` (negative for South).
    pub latitude: f64,
    /// Longitude in `[-180.0, 180.0]` (negative for West).
    pub longitude: f64,
    /// Altitude in meters relative to sea level (negative when `GPSAltitudeRef == 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub altitude_m: Option<f64>,
}

/// Structured, zero-pixel EXIF capture metadata summary.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExifSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub make: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_make: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial_number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_serial_number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iso: Option<u32>,
    /// Exposure duration in seconds (`ExposureTime`, or `2^-ShutterSpeedValue`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shutter_speed_s: Option<f64>,
    /// Human/exact rational shutter string when `ExposureTime` is present (e.g. `"1/500"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_time: Option<String>,
    /// Aperture f-number (`FNumber`, or `2^(ApertureValue / 2)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture_f_number: Option<f64>,
    /// Exposure compensation in EV stops (`ExposureBiasValue`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_bias_ev: Option<f64>,
    /// Focal length in millimeters (`FocalLength`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_length_mm: Option<f64>,
    /// Capture timestamp (`DateTimeOriginal`, falling back to `DateTimeDigitized` / `DateTime`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_time: Option<String>,
    /// Fractional-second digits (`SubSecTimeOriginal` / `SubSecTime`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsec_time: Option<String>,
    /// UTC offset string (`OffsetTimeOriginal` / `OffsetTime`, e.g. `"-08:00"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset_time: Option<String>,
    /// Validated GPS coordinates when both latitude and longitude are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gps: Option<ExifGps>,
    /// Display orientation (`1..=8`, tag `0x0112`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<Orientation>,
}

impl ExifSummary {
    /// Returns `true` when no EXIF fields were populated.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Structured summary of an embedded XMP packet (and optional `hdrgm:` gain-map XMP).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct XmpSummary {
    /// Raw byte length of the primary XMP packet (or `hdrgm:` packet if no primary XMP).
    pub byte_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rating: Option<i8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub urgency: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub creators: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rights: Option<String>,
    /// `dc:subject` flat keywords.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<String>,
    /// `lr:hierarchicalSubject` pipe-delimited keywords.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hierarchical_subjects: Vec<String>,
    /// Mapped `crs:` Camera Raw Settings (omitted when all fields are default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crs: Option<CrsSettings>,
    /// Parsed Adobe `hdrgm:` gain-map parameters (from primary or secondary gain-map XMP).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdrgm: Option<GainMapParams>,
}

/// Zero-pixel metadata extracted from an image container by [`probe_container_metadata`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContainerMetadata {
    /// Parsed EXIF capture metadata (when `opts.exif` and EXIF is present).
    pub exif: Option<ExifSummary>,
    /// Raw embedded ICC profile bytes (when `opts.icc` and an ICC profile is present).
    pub icc_profile: Option<Vec<u8>>,
    /// Optional container-level ICC profile name (e.g. PNG `iCCP` keyword).
    pub icc_name: Option<String>,
    /// Container-level ITU-T H.273 CICP descriptor (PNG `cICP`/`sRGB`, AVIF `nclx`, JXL header).
    pub cicp: Option<Cicp>,
    /// Container-level primaries hint when known without an ICC profile (e.g. JXL header).
    pub primaries: Option<Primaries>,
    /// Container-level transfer hint when known without an ICC profile (e.g. JXL header).
    pub transfer: Option<TransferFn>,
    /// Parsed XMP summary (when `opts.xmp` and XMP is present).
    pub xmp: Option<XmpSummary>,
    /// Total bytes read from the source during metadata probing.
    pub bytes_read: u64,
}

struct MetaReader<'a, S: ?Sized> {
    source: &'a S,
    budget: &'a ResourceBudget,
    bytes_read: u64,
    range_requests: u64,
    meta_bytes: u64,
}

impl<'a, S: ByteSource + ?Sized> MetaReader<'a, S> {
    fn new(source: &'a S, budget: &'a ResourceBudget) -> Self {
        Self {
            source,
            budget,
            bytes_read: 0,
            range_requests: 0,
            meta_bytes: 0,
        }
    }

    fn charge_meta(&mut self, add: u64) -> ImgResult<()> {
        let next = self.meta_bytes.checked_add(add).ok_or_else(|| {
            ImgError::overflow("probe_meta_bytes", Some(self.meta_bytes), Some(add))
        })?;
        self.budget.check_metadata_bytes(next)?;
        self.budget.check_alloc_bytes(next)?;
        self.meta_bytes = next;
        Ok(())
    }

    fn alloc_buf(&self, len: usize) -> ImgResult<Vec<u8>> {
        let len_u64 = len as u64;
        self.budget.check_alloc_bytes(len_u64)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, self.budget.max_live_bytes, len_u64)
        })?;
        buf.resize(len, 0);
        Ok(buf)
    }

    fn read_up_to(&mut self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let next_bytes = self
            .bytes_read
            .checked_add(dst.len() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "probe_bytes_read",
                    Some(self.bytes_read),
                    Some(dst.len() as u64),
                )
            })?;
        self.budget.check_bytes_read(next_bytes)?;
        let mut filled = 0usize;
        while filled < dst.len() {
            let next_req = self.range_requests.saturating_add(1);
            if next_req > self.budget.max_range_requests {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::RangeRequests,
                    self.budget.max_range_requests,
                    next_req,
                ));
            }
            self.range_requests = next_req;
            let cur = offset.checked_add(filled as u64).ok_or_else(|| {
                ImgError::overflow("probe_read_offset", Some(offset), Some(filled as u64))
            })?;
            match self.source.read_at(cur, &mut dst[filled..]) {
                Ok(0) => break,
                Ok(n) => {
                    if n > dst.len() - filled {
                        return Err(ImgError::malformed(
                            "ByteSource returned more bytes than destination slice",
                            Some(cur),
                        ));
                    }
                    filled += n;
                    self.bytes_read = self.bytes_read.saturating_add(n as u64);
                }
                Err(ImgError::IoError {
                    io_kind: IoErrorKind::Interrupted,
                    ..
                }) => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(filled)
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> ImgResult<()> {
        let n = self.read_up_to(offset, dst)?;
        if n < dst.len() {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                message: format!(
                    "unexpected EOF probing metadata at offset {} (needed {} bytes)",
                    offset.saturating_add(n as u64),
                    dst.len() - n
                ),
                offset: Some(offset.saturating_add(n as u64)),
            });
        }
        Ok(())
    }

    fn read_meta_vec(&mut self, offset: u64, len: u64) -> ImgResult<Vec<u8>> {
        self.charge_meta(len)?;
        let n = usize::try_from(len)
            .map_err(|_| ImgError::overflow("probe_meta_len", Some(len), None))?;
        let mut buf = self.alloc_buf(n)?;
        self.read_exact_at(offset, &mut buf)?;
        Ok(buf)
    }
}

fn read_u16_e(b: &[u8], be: bool) -> u16 {
    if be {
        u16::from_be_bytes([b[0], b[1]])
    } else {
        u16::from_le_bytes([b[0], b[1]])
    }
}

fn read_u32_e(b: &[u8], be: bool) -> u32 {
    if be {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

fn read_i32_e(b: &[u8], be: bool) -> i32 {
    if be {
        i32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

fn read_u64_e(b: &[u8], be: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if be {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}

fn tiff_type_size(ftype: u16) -> Option<u64> {
    match ftype {
        1 | 2 | 6 | 7 | 129 => Some(1), // BYTE, ASCII, SBYTE, UNDEFINED, UTF-8 (EXIF 3.0)
        3 | 8 => Some(2),               // SHORT, SSHORT
        4 | 9 | 11 | 13 => Some(4),     // LONG, SLONG, FLOAT, IFD
        5 | 10 | 12 | 16 | 17 | 18 => Some(8), // RATIONAL, SRATIONAL, DOUBLE, LONG8, SLONG8, IFD8
        _ => None,
    }
}

fn parse_tiff_or_raw_header(head: &[u8]) -> Option<TiffHeader> {
    if let Ok(h) = parse_tiff_header(head) {
        return Some(h);
    }
    if head.len() >= 8 {
        let be = match &head[0..2] {
            b"II" => false,
            b"MM" => true,
            _ => return None,
        };
        let magic = read_u16_e(&head[2..4], be);
        // Olympus ORF (`0x4F52`, `0x5352`) and Panasonic RW2 (`0x0055`) share
        // the classic 8-byte TIFF IFD header layout.
        if matches!(magic, 0x4F52 | 0x5352 | 0x0055) {
            return Some(TiffHeader {
                big_endian: be,
                is_bigtiff: false,
                first_ifd: u64::from(read_u32_e(&head[4..8], be)),
            });
        }
    }
    None
}

#[derive(Clone, Copy)]
struct IfdEntry {
    tag: u16,
    ftype: u16,
    count: u64,
    inline: [u8; 8],
}

impl IfdEntry {
    fn byte_len(self) -> Option<u64> {
        tiff_type_size(self.ftype)?.checked_mul(self.count)
    }

    fn value_offset(self, hdr: TiffHeader) -> u64 {
        if hdr.is_bigtiff {
            read_u64_e(&self.inline, hdr.big_endian)
        } else {
            u64::from(read_u32_e(&self.inline[..4], hdr.big_endian))
        }
    }
}

fn read_ifd_entries<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    ifd_rel: u64,
) -> ImgResult<Vec<IfdEntry>> {
    let clen = hdr.count_len();
    let abs = tiff_base
        .checked_add(ifd_rel)
        .ok_or_else(|| ImgError::overflow("exif_ifd_off", Some(tiff_base), Some(ifd_rel)))?;
    if let Some(lim) = tiff_limit
        && abs.saturating_add(clen as u64) > lim
    {
        return Err(ImgError::malformed(
            "TIFF/EXIF IFD offset past end",
            Some(abs),
        ));
    }
    let mut cbuf = [0u8; 8];
    reader.read_exact_at(abs, &mut cbuf[..clen])?;
    let count_u64 = if hdr.is_bigtiff {
        read_u64_e(&cbuf, hdr.big_endian)
    } else {
        u64::from(read_u16_e(&cbuf[..2], hdr.big_endian))
    };
    let count = u32::try_from(count_u64).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::IfdEntries,
            u64::from(reader.budget.max_ifd_entries),
            count_u64,
        )
    })?;
    reader.budget.check_ifd_entries(count)?;

    let elen = hdr.entry_len();
    let table_bytes = (count as u64) * (elen as u64);
    let table_abs = abs
        .checked_add(clen as u64)
        .ok_or_else(|| ImgError::overflow("exif_ifd_table", Some(abs), None))?;
    if let Some(lim) = tiff_limit
        && table_abs.checked_add(table_bytes).is_none_or(|e| e > lim)
    {
        return Err(ImgError::malformed(
            "TIFF/EXIF IFD table truncated",
            Some(table_abs),
        ));
    }
    let table_len = usize::try_from(table_bytes)
        .map_err(|_| ImgError::overflow("exif_ifd_table_usize", Some(table_bytes), None))?;
    let mut raw = reader.alloc_buf(table_len)?;
    reader.read_exact_at(table_abs, &mut raw)?;

    let mut out = Vec::new();
    out.try_reserve_exact(count as usize).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            reader.budget.max_live_bytes,
            (count as u64) * (size_of::<IfdEntry>() as u64),
        )
    })?;
    for i in 0..count as usize {
        let e = &raw[i * elen..(i + 1) * elen];
        let tag = read_u16_e(&e[0..2], hdr.big_endian);
        let ftype = read_u16_e(&e[2..4], hdr.big_endian);
        let mut inline = [0u8; 8];
        let ec = if hdr.is_bigtiff {
            inline.copy_from_slice(&e[12..20]);
            read_u64_e(&e[4..12], hdr.big_endian)
        } else {
            inline[..4].copy_from_slice(&e[8..12]);
            u64::from(read_u32_e(&e[4..8], hdr.big_endian))
        };
        out.push(IfdEntry {
            tag,
            ftype,
            count: ec,
            inline,
        });
    }
    Ok(out)
}

fn read_entry_bytes<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    entry: IfdEntry,
    max_len: u64,
) -> ImgResult<Option<Vec<u8>>> {
    let Some(blen) = entry.byte_len() else {
        return Ok(None);
    };
    if blen == 0 {
        return Ok(None);
    }
    if blen > max_len {
        return Ok(None);
    }
    if blen <= hdr.inline_cap() {
        return Ok(Some(entry.inline[..blen as usize].to_vec()));
    }
    let rel = entry.value_offset(hdr);
    let Some(abs) = tiff_base.checked_add(rel) else {
        return Ok(None);
    };
    if let Some(lim) = tiff_limit
        && abs.checked_add(blen).is_none_or(|e| e > lim)
    {
        return Ok(None);
    }
    reader.read_meta_vec(abs, blen).map(Some)
}

fn decode_exif_string(raw: &[u8]) -> Option<String> {
    let slice = match raw.iter().position(|&b| b == 0) {
        Some(i) => &raw[..i],
        None => raw,
    };
    let lossy = String::from_utf8_lossy(slice);
    let cleaned: String = lossy.trim().chars().filter(|c| !c.is_control()).collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn read_entry_string<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    entry: IfdEntry,
) -> ImgResult<Option<String>> {
    if !matches!(entry.ftype, 2 | 129) {
        return Ok(None);
    }
    let Some(blen) = entry.byte_len() else {
        return Ok(None);
    };
    if blen == 0 {
        return Ok(None);
    }
    let take = blen.min(MAX_EXIF_STRING_BYTES as u64);
    let bytes = if blen <= hdr.inline_cap() {
        entry.inline[..take as usize].to_vec()
    } else {
        let Some(abs) = tiff_base.checked_add(entry.value_offset(hdr)) else {
            return Ok(None);
        };
        if let Some(lim) = tiff_limit
            && abs.checked_add(take).is_none_or(|e| e > lim)
        {
            return Ok(None);
        }
        reader.read_meta_vec(abs, take)?
    };
    Ok(decode_exif_string(&bytes))
}

fn read_entry_u64_first<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    entry: IfdEntry,
) -> ImgResult<Option<u64>> {
    if entry.count == 0 {
        return Ok(None);
    }
    let elem_len = match entry.ftype {
        1 => 1u64,
        3 => 2u64,
        4 | 13 => 4u64,
        16 | 18 => 8u64,
        _ => return Ok(None),
    };
    let Some(total) = entry.byte_len() else {
        return Ok(None);
    };
    let mut buf = [0u8; 8];
    if total <= hdr.inline_cap() {
        buf[..elem_len as usize].copy_from_slice(&entry.inline[..elem_len as usize]);
    } else {
        let Some(abs) = tiff_base.checked_add(entry.value_offset(hdr)) else {
            return Ok(None);
        };
        if let Some(lim) = tiff_limit
            && abs.checked_add(elem_len).is_none_or(|e| e > lim)
        {
            return Ok(None);
        }
        reader.read_exact_at(abs, &mut buf[..elem_len as usize])?;
    }
    let v = match elem_len {
        1 => u64::from(buf[0]),
        2 => u64::from(read_u16_e(&buf[..2], hdr.big_endian)),
        4 => u64::from(read_u32_e(&buf[..4], hdr.big_endian)),
        _ => read_u64_e(&buf, hdr.big_endian),
    };
    Ok(Some(v))
}

fn read_entry_rational<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    entry: IfdEntry,
) -> ImgResult<Option<(u32, u32)>> {
    if entry.ftype != 5 || entry.count == 0 {
        return Ok(None);
    }
    let Some(bytes) = read_entry_bytes(reader, hdr, tiff_base, tiff_limit, entry, 64)? else {
        return Ok(None);
    };
    if bytes.len() < 8 {
        return Ok(None);
    }
    let num = read_u32_e(&bytes[0..4], hdr.big_endian);
    let den = read_u32_e(&bytes[4..8], hdr.big_endian);
    if den == 0 {
        return Ok(None);
    }
    Ok(Some((num, den)))
}

fn read_entry_srational<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    entry: IfdEntry,
) -> ImgResult<Option<f64>> {
    if !matches!(entry.ftype, 5 | 10) || entry.count == 0 {
        return Ok(None);
    }
    let Some(bytes) = read_entry_bytes(reader, hdr, tiff_base, tiff_limit, entry, 64)? else {
        return Ok(None);
    };
    if bytes.len() < 8 {
        return Ok(None);
    }
    let val = if entry.ftype == 10 {
        let num = read_i32_e(&bytes[0..4], hdr.big_endian);
        let den = read_i32_e(&bytes[4..8], hdr.big_endian);
        if den == 0 {
            return Ok(None);
        }
        f64::from(num) / f64::from(den)
    } else {
        let num = read_u32_e(&bytes[0..4], hdr.big_endian);
        let den = read_u32_e(&bytes[4..8], hdr.big_endian);
        if den == 0 {
            return Ok(None);
        }
        f64::from(num) / f64::from(den)
    };
    Ok(val.is_finite().then_some(val))
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn format_exposure_time(num: u32, den: u32) -> String {
    if num == 0 {
        return "0".to_owned();
    }
    let g = gcd_u32(num, den).max(1);
    let n = num / g;
    let d = den / g;
    if d == 1 {
        format!("{n}")
    } else {
        format!("{n}/{d}")
    }
}

fn parse_gps_dms(bytes: &[u8], be: bool) -> Option<f64> {
    if bytes.len() < 24 {
        return None;
    }
    let mut parts = [0.0f64; 3];
    for (i, slot) in parts.iter_mut().enumerate() {
        let off = i * 8;
        let num = read_u32_e(&bytes[off..off + 4], be);
        let den = read_u32_e(&bytes[off + 4..off + 8], be);
        if den == 0 {
            return None;
        }
        let v = f64::from(num) / f64::from(den);
        if !v.is_finite() {
            return None;
        }
        *slot = v;
    }
    let deg = parts[0] + parts[1] / 60.0 + parts[2] / 3600.0;
    deg.is_finite().then_some(deg)
}

fn parse_gps_ifd<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    hdr: TiffHeader,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    entries: &[IfdEntry],
) -> ImgResult<Option<ExifGps>> {
    let mut lat_ref: Option<String> = None;
    let mut lon_ref: Option<String> = None;
    let mut lat_abs: Option<f64> = None;
    let mut lon_abs: Option<f64> = None;
    let mut alt_ref: u8 = 0;
    let mut alt_abs: Option<f64> = None;

    for &e in entries {
        match e.tag {
            TAG_GPS_LAT_REF => {
                lat_ref = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_GPS_LON_REF => {
                lon_ref = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_GPS_LAT if e.ftype == 5 && e.count == 3 => {
                if let Some(b) = read_entry_bytes(reader, hdr, tiff_base, tiff_limit, e, 24)? {
                    lat_abs = parse_gps_dms(&b, hdr.big_endian);
                }
            }
            TAG_GPS_LON if e.ftype == 5 && e.count == 3 => {
                if let Some(b) = read_entry_bytes(reader, hdr, tiff_base, tiff_limit, e, 24)? {
                    lon_abs = parse_gps_dms(&b, hdr.big_endian);
                }
            }
            TAG_GPS_ALT_REF => {
                if let Some(v) = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)? {
                    alt_ref = (v & 0xFF) as u8;
                }
            }
            TAG_GPS_ALT => {
                if let Some((n, d)) = read_entry_rational(reader, hdr, tiff_base, tiff_limit, e)? {
                    let v = f64::from(n) / f64::from(d);
                    if v.is_finite() {
                        alt_abs = Some(v);
                    }
                }
            }
            _ => {}
        }
    }

    let (Some(lat), Some(lon)) = (lat_abs, lon_abs) else {
        return Ok(None);
    };
    let lat_sign = match lat_ref.as_deref() {
        Some(s) if s.eq_ignore_ascii_case("S") => -1.0,
        Some(s) if s.eq_ignore_ascii_case("N") => 1.0,
        _ => return Ok(None),
    };
    let lon_sign = match lon_ref.as_deref() {
        Some(s) if s.eq_ignore_ascii_case("W") => -1.0,
        Some(s) if s.eq_ignore_ascii_case("E") => 1.0,
        _ => return Ok(None),
    };
    let latitude = lat * lat_sign;
    let longitude = lon * lon_sign;
    if !(-90.0..=90.0).contains(&latitude) || !(-180.0..=180.0).contains(&longitude) {
        return Ok(None);
    }
    let altitude_m = alt_abs.map(|a| if matches!(alt_ref, 1 | 3) { -a } else { a });
    Ok(Some(ExifGps {
        latitude,
        longitude,
        altitude_m,
    }))
}

fn probe_tiff_tree<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    tiff_base: u64,
    tiff_limit: Option<u64>,
    opts: MetadataProbeOptions,
    out: &mut ContainerMetadata,
) -> ImgResult<()> {
    let mut hbuf = [0u8; 16];
    let want = tiff_limit.map_or(16usize, |lim| {
        lim.saturating_sub(tiff_base).min(16) as usize
    });
    if want < 8 {
        return Ok(());
    }
    let n = reader.read_up_to(tiff_base, &mut hbuf[..want])?;
    let Some(hdr) = parse_tiff_or_raw_header(&hbuf[..n]) else {
        return Ok(());
    };
    if hdr.first_ifd == 0 {
        return Ok(());
    }

    let mut guard = CycleGuard::new(
        reader.budget.max_ifd_entries,
        reader.budget.max_recursion_depth,
    );
    guard.visit_offset(hdr.first_ifd)?;
    let ifd0 = read_ifd_entries(reader, hdr, tiff_base, tiff_limit, hdr.first_ifd)?;

    let mut summary = ExifSummary::default();
    let mut dt_fallback: Option<String> = None;
    let mut dt_digitized: Option<String> = None;
    let mut dng_serial: Option<String> = None;
    let mut exif_ifd_off: Option<u64> = None;
    let mut gps_ifd_off: Option<u64> = None;
    let max_meta = reader.budget.max_metadata_bytes;

    for &e in &ifd0 {
        match e.tag {
            TAG_MAKE if opts.exif => {
                summary.make = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_MODEL if opts.exif => {
                summary.model = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_ORIENTATION if opts.exif => {
                if let Some(v) = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)?
                    && let Ok(u) = u16::try_from(v)
                {
                    summary.orientation = Orientation::from_exif(u);
                }
            }
            TAG_DATE_TIME if opts.exif => {
                dt_fallback = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_CAMERA_SERIAL_DNG if opts.exif => {
                dng_serial = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_EXIF_IFD if opts.exif => {
                exif_ifd_off = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_GPS_IFD if opts.exif => {
                gps_ifd_off = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)?;
            }
            TAG_ICC_PROFILE if opts.icc && out.icc_profile.is_none() => {
                if let Some(blen) = e.byte_len() {
                    reader.budget.check_metadata_bytes(blen)?;
                    out.icc_profile =
                        read_entry_bytes(reader, hdr, tiff_base, tiff_limit, e, max_meta)?;
                }
            }
            TAG_XML_PACKET if opts.xmp && out.xmp.is_none() => {
                if let Some(blen) = e.byte_len() {
                    reader.budget.check_metadata_bytes(blen)?;
                    if let Some(raw) =
                        read_entry_bytes(reader, hdr, tiff_base, tiff_limit, e, max_meta)?
                    {
                        out.xmp = Some(parse_xmp_summary(&raw, reader.budget)?);
                    }
                }
            }
            _ => {}
        }
    }

    if opts.exif
        && let Some(off) = exif_ifd_off
        && off != 0
    {
        guard.visit_offset(off)?;
        let entries = read_ifd_entries(reader, hdr, tiff_base, tiff_limit, off)?;
        let mut iso_speed: Option<u32> = None;
        let mut iso_rei: Option<u32> = None;
        let mut tv_apex: Option<f64> = None;
        let mut av_apex: Option<f64> = None;
        let mut subsec_fb: Option<String> = None;
        let mut offset_fb: Option<String> = None;

        for &e in &entries {
            match e.tag {
                TAG_EXPOSURE_TIME => {
                    if let Some((num, den)) =
                        read_entry_rational(reader, hdr, tiff_base, tiff_limit, e)?
                    {
                        let s = f64::from(num) / f64::from(den);
                        if s.is_finite() && s >= 0.0 {
                            summary.shutter_speed_s = Some(s);
                            summary.exposure_time = Some(format_exposure_time(num, den));
                        }
                    }
                }
                TAG_F_NUMBER => {
                    if let Some((num, den)) =
                        read_entry_rational(reader, hdr, tiff_base, tiff_limit, e)?
                    {
                        let f = f64::from(num) / f64::from(den);
                        if f.is_finite() && f > 0.0 {
                            summary.aperture_f_number = Some(f);
                        }
                    }
                }
                TAG_ISO_SENSITIVITY => {
                    if let Some(v) = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)? {
                        summary.iso = u32::try_from(v).ok().filter(|&x| x > 0);
                    }
                }
                TAG_ISO_SPEED => {
                    if let Some(v) = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)? {
                        iso_speed = u32::try_from(v).ok().filter(|&x| x > 0);
                    }
                }
                TAG_RECOMMENDED_EXPOSURE_INDEX => {
                    if let Some(v) = read_entry_u64_first(reader, hdr, tiff_base, tiff_limit, e)? {
                        iso_rei = u32::try_from(v).ok().filter(|&x| x > 0);
                    }
                }
                TAG_DATE_TIME_ORIGINAL => {
                    summary.capture_time =
                        read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_DATE_TIME_DIGITIZED => {
                    dt_digitized = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_SUBSEC_TIME_ORIGINAL => {
                    summary.subsec_time = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_SUBSEC_TIME => {
                    subsec_fb = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_OFFSET_TIME_ORIGINAL => {
                    summary.offset_time = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_OFFSET_TIME => {
                    offset_fb = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_SHUTTER_SPEED_VALUE => {
                    tv_apex = read_entry_srational(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_APERTURE_VALUE => {
                    av_apex = read_entry_srational(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_EXPOSURE_BIAS_VALUE => {
                    summary.exposure_bias_ev =
                        read_entry_srational(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_FOCAL_LENGTH => {
                    if let Some((num, den)) =
                        read_entry_rational(reader, hdr, tiff_base, tiff_limit, e)?
                    {
                        let fl = f64::from(num) / f64::from(den);
                        if fl.is_finite() && fl > 0.0 {
                            summary.focal_length_mm = Some(fl);
                        }
                    }
                }
                TAG_BODY_SERIAL_NUMBER => {
                    summary.serial_number =
                        read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_LENS_MAKE => {
                    summary.lens_make = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_LENS_MODEL => {
                    summary.lens_model = read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                TAG_LENS_SERIAL_NUMBER => {
                    summary.lens_serial_number =
                        read_entry_string(reader, hdr, tiff_base, tiff_limit, e)?;
                }
                _ => {}
            }
        }

        if (summary.iso.is_none() || summary.iso == Some(65_535))
            && let Some(hi) = iso_speed.or(iso_rei)
        {
            summary.iso = Some(hi);
        }
        if summary.shutter_speed_s.is_none()
            && let Some(tv) = tv_apex
            && (-64.0..=64.0).contains(&tv)
        {
            let s = (-tv).exp2();
            if s.is_finite() {
                summary.shutter_speed_s = Some(s);
            }
        }
        if summary.aperture_f_number.is_none()
            && let Some(av) = av_apex
            && (-16.0..=32.0).contains(&av)
        {
            let f = (av * 0.5).exp2();
            if f.is_finite() && f > 0.0 {
                summary.aperture_f_number = Some(f);
            }
        }
        if summary.subsec_time.is_none() {
            summary.subsec_time = subsec_fb;
        }
        if summary.offset_time.is_none() {
            summary.offset_time = offset_fb;
        }
    }

    if opts.exif
        && let Some(off) = gps_ifd_off
        && off != 0
    {
        guard.visit_offset(off)?;
        let entries = read_ifd_entries(reader, hdr, tiff_base, tiff_limit, off)?;
        summary.gps = parse_gps_ifd(reader, hdr, tiff_base, tiff_limit, &entries)?;
    }

    if opts.exif {
        if summary.capture_time.is_none() {
            summary.capture_time = dt_digitized.or(dt_fallback);
        }
        if summary.serial_number.is_none() {
            summary.serial_number = dng_serial;
        }
        if !summary.is_empty() && out.exif.is_none() {
            out.exif = Some(summary);
        }
    }
    Ok(())
}

/// Parse an EXIF TIFF payload (with or without a leading JPEG `Exif\0\0`
/// prefix) into a structured [`ExifSummary`] under `budget`.
pub fn parse_exif_summary(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<ExifSummary> {
    budget.validate()?;
    budget.check_metadata_bytes(bytes.len() as u64)?;
    let tiff = strip_exif_prefix(bytes);
    let src = SliceSource::new(tiff);
    let mut reader = MetaReader::new(&src, budget);
    let mut out = ContainerMetadata::default();
    probe_tiff_tree(
        &mut reader,
        0,
        Some(tiff.len() as u64),
        MetadataProbeOptions {
            exif: true,
            icc: false,
            xmp: false,
        },
        &mut out,
    )?;
    Ok(out.exif.unwrap_or_else(ExifSummary::default))
}

/// Parse a UTF-8 XMP packet into a structured [`XmpSummary`] under `budget`,
/// including mapped `crs:` settings and Adobe `hdrgm:` gain-map parameters.
pub fn parse_xmp_summary(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<XmpSummary> {
    let doc = XmpDocument::parse(bytes, budget)?;
    let has_hdrgm_ns = bytes
        .windows(b"hdr-gain-map".len())
        .any(|w| w == b"hdr-gain-map");
    let hdrgm = if has_hdrgm_ns {
        parse_hdrgm_xmp(bytes, budget).ok()
    } else {
        None
    };
    let crs = (doc.crs != CrsSettings::default()).then_some(doc.crs);
    Ok(XmpSummary {
        byte_len: bytes.len(),
        rating: doc.metadata.rating,
        label: doc.metadata.label,
        urgency: doc.metadata.urgency,
        title: doc.metadata.title,
        description: doc.metadata.description,
        creators: doc.metadata.creators,
        rights: doc.metadata.rights,
        subjects: doc.metadata.keywords,
        hierarchical_subjects: doc.metadata.hierarchical_keywords,
        crs,
        hdrgm,
    })
}

fn attach_hdrgm_xmp(out: &mut ContainerMetadata, raw: &[u8], budget: &ResourceBudget) {
    if !raw
        .windows(b"hdr-gain-map".len())
        .any(|w| w == b"hdr-gain-map")
    {
        return;
    }
    if let Ok(params) = parse_hdrgm_xmp(raw, budget) {
        if let Some(ref mut xmp) = out.xmp {
            if xmp.hdrgm.is_none() {
                xmp.hdrgm = Some(params);
            }
        } else {
            out.xmp = Some(XmpSummary {
                byte_len: raw.len(),
                hdrgm: Some(params),
                ..XmpSummary::default()
            });
        }
    }
}

fn probe_jpeg_markers<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    base: u64,
    limit: Option<u64>,
    opts: MetadataProbeOptions,
    follow_mpf: bool,
    out: &mut ContainerMetadata,
) -> ImgResult<()> {
    let mut soi = [0u8; 2];
    if reader.read_up_to(base, &mut soi)? < 2 || soi != [0xFF, 0xD8] {
        return Ok(());
    }
    let mut pos = base + 2;
    let mut icc_chunks: Vec<Option<Vec<u8>>> = Vec::new();
    let mut icc_expected: Option<u8> = None;
    let mut icc_total = 0usize;
    let mut mpf_payload: Option<(u64, Vec<u8>)> = None;

    for _ in 0..MAX_PROBE_SEGMENTS {
        if limit.is_some_and(|lim| pos.saturating_add(2) > lim) {
            break;
        }
        let mut hdr = [0u8; 4];
        let want = limit.map_or(4usize, |lim| lim.saturating_sub(pos).min(4) as usize);
        let got = reader.read_up_to(pos, &mut hdr[..want])?;
        if got < 2 || hdr[0] != 0xFF {
            break;
        }
        let mut marker = hdr[1];
        let mut mpos = pos + 2;
        if marker == 0xFF {
            // Skip up to 64 fill 0xFF bytes cleanly.
            let mut skipped = false;
            for _ in 0..64 {
                if limit.is_some_and(|lim| mpos >= lim) {
                    break;
                }
                let mut b = [0u8; 1];
                if reader.read_up_to(mpos, &mut b)? == 0 {
                    break;
                }
                mpos += 1;
                if b[0] != 0xFF {
                    marker = b[0];
                    skipped = true;
                    break;
                }
            }
            if !skipped {
                break;
            }
        }
        // Stop before SOS entropy data (0xDA) or EOI (0xD9).
        if matches!(marker, 0xDA | 0xD9 | 0x00) {
            break;
        }
        // Standalone markers without length field (TEM, RST0..RST7, SOI).
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            pos = mpos;
            continue;
        }
        let seg_len = if mpos == pos + 2 && got == 4 {
            u16::from_be_bytes([hdr[2], hdr[3]])
        } else {
            if limit.is_some_and(|lim| mpos.saturating_add(2) > lim) {
                break;
            }
            let mut lb = [0u8; 2];
            if reader.read_up_to(mpos, &mut lb)? < 2 {
                break;
            }
            u16::from_be_bytes(lb)
        };
        if seg_len < 2 {
            return Err(ImgError::malformed(
                "JPEG marker segment length < 2",
                Some(pos),
            ));
        }
        let payload_off = mpos + 2;
        let payload_len = u64::from(seg_len - 2);
        let Some(next_pos) = payload_off.checked_add(payload_len) else {
            break;
        };
        if limit.is_some_and(|lim| next_pos > lim) {
            break;
        }

        if marker == 0xE1 && (opts.exif || opts.xmp) {
            let peek_len = payload_len.min(JPEG_XMP_PREFIX.len() as u64) as usize;
            let mut peek = [0u8; 32];
            reader.read_exact_at(payload_off, &mut peek[..peek_len])?;
            if opts.exif && out.exif.is_none() && peek[..peek_len].starts_with(JPEG_EXIF_PREFIX) {
                let payload = reader.read_meta_vec(payload_off, payload_len)?;
                let summary = parse_exif_summary(&payload, reader.budget)?;
                if !summary.is_empty() {
                    out.exif = Some(summary);
                }
            } else if opts.xmp && peek[..peek_len].starts_with(JPEG_XMP_PREFIX) {
                let xmp_off = payload_off + JPEG_XMP_PREFIX.len() as u64;
                let xmp_len = payload_len - JPEG_XMP_PREFIX.len() as u64;
                if out.xmp.is_none() {
                    let raw = reader.read_meta_vec(xmp_off, xmp_len)?;
                    out.xmp = Some(parse_xmp_summary(&raw, reader.budget)?);
                } else if out.xmp.as_ref().is_some_and(|x| x.hdrgm.is_none()) {
                    let raw = reader.read_meta_vec(xmp_off, xmp_len)?;
                    attach_hdrgm_xmp(out, &raw, reader.budget);
                }
            }
        } else if marker == 0xE2 && (opts.icc || (opts.xmp && follow_mpf)) {
            let peek_len = payload_len.min(14) as usize;
            let mut peek = [0u8; 14];
            reader.read_exact_at(payload_off, &mut peek[..peek_len])?;
            if opts.icc
                && out.icc_profile.is_none()
                && peek_len == 14
                && peek[..12] == *JPEG_ICC_PREFIX
            {
                let seq = peek[12];
                let count = peek[13];
                if count > 0 && (1..=count).contains(&seq) {
                    if icc_expected.is_none() {
                        icc_expected = Some(count);
                        icc_chunks = vec![None; usize::from(count)];
                    }
                    if icc_expected == Some(count) && icc_chunks[usize::from(seq - 1)].is_none() {
                        let chunk = reader.read_meta_vec(payload_off + 14, payload_len - 14)?;
                        icc_total = icc_total.saturating_add(chunk.len());
                        icc_chunks[usize::from(seq - 1)] = Some(chunk);
                    }
                }
            } else if opts.xmp
                && follow_mpf
                && mpf_payload.is_none()
                && peek[..peek_len].starts_with(JPEG_MPF_PREFIX)
            {
                let raw = reader.read_meta_vec(payload_off, payload_len)?;
                mpf_payload = Some((payload_off, raw));
            }
        }

        pos = next_pos;
    }

    if opts.icc
        && out.icc_profile.is_none()
        && icc_expected.is_some()
        && icc_chunks.iter().all(Option::is_some)
        && icc_total > 0
    {
        reader.budget.check_metadata_bytes(icc_total as u64)?;
        if icc_chunks.len() == 1 {
            out.icc_profile = icc_chunks.into_iter().next().flatten();
        } else {
            let peak = reader.meta_bytes.saturating_add(icc_total as u64);
            reader.budget.check_alloc_bytes(peak)?;
            let mut joined = Vec::new();
            joined.try_reserve_exact(icc_total).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, reader.budget.max_live_bytes, peak)
            })?;
            for chunk in icc_chunks.into_iter().flatten() {
                joined.extend_from_slice(&chunk);
            }
            out.icc_profile = Some(joined);
        }
    }

    // For UltraHDR JPEGs, `hdrgm:` XMP lives in the MPF secondary JPEG's APP1.
    if opts.xmp
        && follow_mpf
        && out.xmp.as_ref().is_none_or(|x| x.hdrgm.is_none())
        && let Some((mpf_off, raw_mpf)) = mpf_payload
        && let Ok(entries) = parse_mpf_entries(&raw_mpf, mpf_off, reader.budget.max_ifd_entries)
    {
        for entry in entries.into_iter().skip(1).take(MAX_MPF_SECONDARY_PROBES) {
            if entry.size < 4 || entry.abs_offset <= pos {
                continue;
            }
            let Some(sec_end) = entry.abs_offset.checked_add(u64::from(entry.size)) else {
                continue;
            };
            if limit.is_some_and(|lim| sec_end > lim) {
                continue;
            }
            let mut sec_out = ContainerMetadata::default();
            let sec_opts = MetadataProbeOptions {
                exif: false,
                icc: false,
                xmp: true,
            };
            if probe_jpeg_markers(
                reader,
                entry.abs_offset,
                Some(sec_end),
                sec_opts,
                false,
                &mut sec_out,
            )
            .is_ok()
                && let Some(sec_xmp) = sec_out.xmp
                && let Some(hdrgm) = sec_xmp.hdrgm
            {
                if let Some(ref mut xmp) = out.xmp {
                    xmp.hdrgm = Some(hdrgm);
                } else {
                    out.xmp = Some(sec_xmp);
                }
                break;
            }
        }
    }

    Ok(())
}

fn probe_png<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    limit: Option<u64>,
    opts: MetadataProbeOptions,
    out: &mut ContainerMetadata,
) -> ImgResult<()> {
    let mut pos = 8u64;
    let mut saw_srgb = false;
    let max_meta_usize = usize::try_from(reader.budget.max_metadata_bytes).unwrap_or(usize::MAX);

    for _ in 0..MAX_PROBE_SEGMENTS {
        if limit.is_some_and(|lim| pos.saturating_add(12) > lim) {
            break;
        }
        let mut ch = [0u8; 8];
        if reader.read_up_to(pos, &mut ch)? < 8 {
            break;
        }
        let len = u64::from(u32::from_be_bytes([ch[0], ch[1], ch[2], ch[3]]));
        let ctype = [ch[4], ch[5], ch[6], ch[7]];
        let data_off = pos + 8;
        let Some(next_pos) = data_off.checked_add(len).and_then(|v| v.checked_add(4)) else {
            break;
        };
        if limit.is_some_and(|lim| next_pos > lim) {
            break;
        }
        if &ctype == b"IEND" {
            break;
        }
        match &ctype {
            b"eXIf" if opts.exif && out.exif.is_none() => {
                let raw = reader.read_meta_vec(data_off, len)?;
                let summary = parse_exif_summary(&raw, reader.budget)?;
                if !summary.is_empty() {
                    out.exif = Some(summary);
                }
            }
            b"cICP" if opts.icc && len == 4 && out.cicp.is_none() => {
                let mut b = [0u8; 4];
                reader.read_exact_at(data_off, &mut b)?;
                if b[3] <= 1 {
                    out.cicp = Some(Cicp {
                        color_primaries: b[0],
                        transfer_characteristics: b[1],
                        matrix_coefficients: b[2],
                        full_range: b[3] == 1,
                    });
                }
            }
            b"sRGB" if opts.icc && len == 1 => {
                saw_srgb = true;
            }
            b"iCCP" if opts.icc && out.icc_profile.is_none() => {
                let raw = reader.read_meta_vec(data_off, len)?;
                if let Some(nul) = raw.iter().position(|&b| b == 0)
                    && nul + 2 <= raw.len()
                    && raw[nul + 1] == 0
                {
                    out.icc_name = decode_exif_string(&raw[..nul]);
                    let rem = max_meta_usize.saturating_sub(reader.meta_bytes as usize);
                    let icc = decompress_zlib_with_budget(&raw[nul + 2..], rem, reader.budget)?;
                    reader.charge_meta(icc.len() as u64)?;
                    if !icc.is_empty() {
                        out.icc_profile = Some(icc);
                    }
                }
            }
            b"iTXt" if opts.xmp && out.xmp.is_none() && len > PNG_XMP_KEYWORD.len() as u64 => {
                let mut kw = [0u8; 18];
                reader.read_exact_at(data_off, &mut kw)?;
                if &kw[..17] == PNG_XMP_KEYWORD && kw[17] == 0 {
                    let raw = reader.read_meta_vec(data_off, len)?;
                    if raw.len() >= 22 {
                        let comp_flag = raw[18];
                        let comp_method = raw[19];
                        let rest = &raw[20..];
                        if let Some(lang_end) = rest.iter().position(|&b| b == 0)
                            && let Some(tkw_rel) = rest[lang_end + 1..].iter().position(|&b| b == 0)
                        {
                            let text = &rest[lang_end + 1 + tkw_rel + 1..];
                            if comp_flag == 0 {
                                out.xmp = Some(parse_xmp_summary(text, reader.budget)?);
                            } else if comp_flag == 1 && comp_method == 0 {
                                let rem = max_meta_usize.saturating_sub(reader.meta_bytes as usize);
                                let xml = decompress_zlib_with_budget(text, rem, reader.budget)?;
                                reader.charge_meta(xml.len() as u64)?;
                                out.xmp = Some(parse_xmp_summary(&xml, reader.budget)?);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        pos = next_pos;
    }

    if opts.icc && out.cicp.is_none() && out.icc_profile.is_none() && saw_srgb {
        out.cicp = Some(Cicp::SRGB);
    }
    Ok(())
}

fn probe_webp<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    head: &[u8],
    limit: Option<u64>,
    opts: MetadataProbeOptions,
    out: &mut ContainerMetadata,
) -> ImgResult<()> {
    if head.len() < 12 || &head[0..4] != b"RIFF" || &head[8..12] != b"WEBP" {
        return Ok(());
    }
    let riff_size = u64::from(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
    let riff_end = 8u64.saturating_add(riff_size);
    let end = limit.map_or(riff_end, |lim| lim.min(riff_end));
    let mut pos = 12u64;

    for _ in 0..MAX_PROBE_SEGMENTS {
        if pos.saturating_add(8) > end {
            break;
        }
        let mut ch = [0u8; 8];
        if reader.read_up_to(pos, &mut ch)? < 8 {
            break;
        }
        let fourcc = [ch[0], ch[1], ch[2], ch[3]];
        let size = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        let data_off = pos + 8;
        let Some(data_end) = data_off.checked_add(size) else {
            break;
        };
        if data_end > end {
            break;
        }
        match &fourcc {
            b"EXIF" if opts.exif && out.exif.is_none() => {
                let raw = reader.read_meta_vec(data_off, size)?;
                let summary = parse_exif_summary(&raw, reader.budget)?;
                if !summary.is_empty() {
                    out.exif = Some(summary);
                }
            }
            b"ICCP" if opts.icc && out.icc_profile.is_none() && size > 0 => {
                out.icc_profile = Some(reader.read_meta_vec(data_off, size)?);
            }
            b"XMP " if opts.xmp && out.xmp.is_none() && size > 0 => {
                let raw = reader.read_meta_vec(data_off, size)?;
                out.xmp = Some(parse_xmp_summary(&raw, reader.budget)?);
            }
            _ => {}
        }
        pos = data_end.saturating_add(size & 1);
    }
    Ok(())
}

fn read_isobmff_item<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    meta: &IsobmffMeta<'_>,
    item_id: u32,
    limit: Option<u64>,
) -> ImgResult<Option<Vec<u8>>> {
    let Some(loc) = meta.locations.get(&item_id) else {
        return Ok(None);
    };
    if !matches!(loc.construction_method, 0 | 1) {
        return Ok(None);
    }
    let resolve_len = |ext: &libimg_io::isobmff::ItemExtent| -> Option<u64> {
        if ext.length != 0 {
            return Some(ext.length);
        }
        match loc.construction_method {
            0 => limit
                .filter(|&lim| lim >= ext.offset)
                .map(|lim| lim - ext.offset),
            _ => meta
                .idat
                .filter(|idat| (idat.len() as u64) >= ext.offset)
                .map(|idat| (idat.len() as u64) - ext.offset),
        }
    };
    let mut total = 0u64;
    for ext in &loc.extents {
        let Some(elen) = resolve_len(ext) else {
            return Ok(None);
        };
        total = total
            .checked_add(elen)
            .ok_or_else(|| ImgError::overflow("isobmff_item_len", Some(total), Some(elen)))?;
    }
    if total == 0 {
        return Ok(None);
    }
    reader.charge_meta(total)?;
    let total_usize = usize::try_from(total)
        .map_err(|_| ImgError::overflow("isobmff_item_usize", Some(total), None))?;
    let mut buf = reader.alloc_buf(total_usize)?;
    let mut cursor = 0usize;
    for ext in &loc.extents {
        let Some(elen) = resolve_len(ext) else {
            return Ok(None);
        };
        let n = elen as usize;
        if loc.construction_method == 0 {
            if let Some(lim) = limit
                && ext.offset.checked_add(elen).is_none_or(|e| e > lim)
            {
                return Ok(None);
            }
            reader.read_exact_at(ext.offset, &mut buf[cursor..cursor + n])?;
        } else {
            let Some(idat) = meta.idat else {
                return Ok(None);
            };
            let start = usize::try_from(ext.offset).ok();
            let Some(slice) = start.and_then(|s| idat.get(s..s.checked_add(n)?)) else {
                return Ok(None);
            };
            buf[cursor..cursor + n].copy_from_slice(slice);
        }
        cursor += n;
    }
    Ok(Some(buf))
}

fn read_box_header_metered<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    offset: u64,
    limit: Option<u64>,
) -> ImgResult<Option<libimg_io::isobmff::BoxSpan>> {
    if limit.is_some_and(|lim| offset.saturating_add(8) > lim) {
        return Ok(None);
    }
    let next_req = reader.range_requests.saturating_add(1);
    if next_req > reader.budget.max_range_requests {
        return Err(ImgError::budget_exceeded(
            BudgetKind::RangeRequests,
            reader.budget.max_range_requests,
            next_req,
        ));
    }
    let hdr_reserve = limit.map_or(16, |l| l.saturating_sub(offset).min(16));
    reader
        .budget
        .check_bytes_read(reader.bytes_read.saturating_add(hdr_reserve))?;
    match read_box_span_at(reader.source, offset, limit) {
        Ok(span) => {
            reader.range_requests = next_req;
            reader.bytes_read = reader.bytes_read.saturating_add(span.header_bytes);
            Ok(Some(span))
        }
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }) => Ok(None),
        Err(e) => Err(e),
    }
}

fn probe_isobmff<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    limit: Option<u64>,
    opts: MetadataProbeOptions,
    out: &mut ContainerMetadata,
) -> ImgResult<()> {
    let mut pos = 0u64;
    let mut meta_span = None;
    for _ in 0..MAX_PROBE_SEGMENTS {
        let Some(span) = read_box_header_metered(reader, pos, limit)? else {
            break;
        };
        if &span.fourcc == b"meta" {
            meta_span = Some(span);
            break;
        }
        let Some(end) = span.end_offset() else {
            break;
        };
        if end <= pos {
            break;
        }
        pos = end;
    }

    let Some(span) = meta_span else {
        return Ok(());
    };
    let Some(body_len) = span.body_len else {
        return Ok(());
    };
    let meta_bytes = reader.read_meta_vec(span.body_offset, body_len)?;
    let mut guard = guard_from_budget(reader.budget);
    let meta = parse_meta_box(&meta_bytes, span.body_offset, reader.budget, &mut guard)?;

    let primary_id = meta.primary_item_id;
    if opts.icc
        && let Some(pid) = primary_id
        && let Some(assocs) = meta.associations.get(&pid)
    {
        for assoc in assocs {
            let idx = usize::from(assoc.index).checked_sub(1);
            let Some(prop) = idx.and_then(|i| meta.properties.get(i)) else {
                continue;
            };
            match prop {
                ItemProperty::ColrNclx(nclx) if out.cicp.is_none() => {
                    if let (Ok(cp), Ok(tc), Ok(mc)) = (
                        u8::try_from(nclx.primaries),
                        u8::try_from(nclx.transfer),
                        u8::try_from(nclx.matrix),
                    ) {
                        out.cicp = Some(Cicp {
                            color_primaries: cp,
                            transfer_characteristics: tc,
                            matrix_coefficients: mc,
                            full_range: nclx.full_range,
                        });
                    }
                }
                ItemProperty::ColrIcc(icc) if out.icc_profile.is_none() && !icc.is_empty() => {
                    out.icc_profile = Some(icc.to_vec());
                }
                _ => {}
            }
        }
    }

    if opts.exif && out.exif.is_none() {
        let exif_id = primary_id
            .and_then(|pid| {
                meta.cdsc
                    .iter()
                    .find(|&&(from, to)| to == pid && meta.item_types.get(&from) == Some(b"Exif"))
                    .map(|&(from, _)| from)
            })
            .or_else(|| {
                meta.item_types
                    .iter()
                    .find(|&(_, ty)| ty == b"Exif")
                    .map(|(&id, _)| id)
            });
        if let Some(id) = exif_id
            && let Some(raw) = read_isobmff_item(reader, &meta, id, limit)?
            && let Ok(tiff) = unwrap_heif_exif(&raw)
        {
            let summary = parse_exif_summary(tiff, reader.budget)?;
            if !summary.is_empty() {
                out.exif = Some(summary);
            }
        }
    }

    if opts.xmp {
        let mut seen = BTreeSet::new();
        // First inspect `mime` items describing the primary item.
        if let Some(pid) = primary_id {
            for &(from, to) in &meta.cdsc {
                if to == pid
                    && meta.item_types.get(&from) == Some(b"mime")
                    && seen.insert(from)
                    && let Some(raw) = read_isobmff_item(reader, &meta, from, limit)?
                    && let Ok(summary) = parse_xmp_summary(&raw, reader.budget)
                {
                    if out.xmp.is_none() {
                        out.xmp = Some(summary);
                    } else if out.xmp.as_ref().is_some_and(|x| x.hdrgm.is_none()) {
                        attach_hdrgm_xmp(out, &raw, reader.budget);
                    }
                }
            }
        }
        // Then inspect remaining `mime` items (e.g. auxiliary/tmap `hdrgm:` XMP).
        for (&id, ty) in &meta.item_types {
            if ty != b"mime" || !seen.insert(id) {
                continue;
            }
            if out.xmp.as_ref().is_some_and(|x| x.hdrgm.is_some()) {
                break;
            }
            if let Some(raw) = read_isobmff_item(reader, &meta, id, limit)? {
                if out.xmp.is_none() {
                    if let Ok(summary) = parse_xmp_summary(&raw, reader.budget) {
                        out.xmp = Some(summary);
                    }
                } else {
                    attach_hdrgm_xmp(out, &raw, reader.budget);
                }
            }
        }
    }

    Ok(())
}

fn probe_jxl<S: ByteSource + ?Sized>(
    reader: &mut MetaReader<'_, S>,
    head: &[u8],
    limit: Option<u64>,
    opts: MetadataProbeOptions,
    out: &mut ContainerMetadata,
) -> ImgResult<()> {
    let mut cs_span: Option<(u64, Option<u64>)> = None;

    if head.starts_with(JXL_CONTAINER_SIG) {
        let mut pos = 0u64;
        for _ in 0..MAX_PROBE_SEGMENTS {
            let Some(span) = read_box_header_metered(reader, pos, limit)? else {
                break;
            };
            match &span.fourcc {
                b"Exif" if opts.exif && out.exif.is_none() => {
                    if let Some(blen) = span.body_len {
                        let raw = reader.read_meta_vec(span.body_offset, blen)?;
                        if let Ok(tiff) = unwrap_heif_exif(&raw) {
                            let summary = parse_exif_summary(tiff, reader.budget)?;
                            if !summary.is_empty() {
                                out.exif = Some(summary);
                            }
                        }
                    }
                }
                b"xml " if opts.xmp => {
                    if let Some(blen) = span.body_len
                        && (out.xmp.is_none()
                            || out.xmp.as_ref().is_some_and(|x| x.hdrgm.is_none()))
                    {
                        let raw = reader.read_meta_vec(span.body_offset, blen)?;
                        if out.xmp.is_none() {
                            out.xmp = Some(parse_xmp_summary(&raw, reader.budget)?);
                        } else {
                            attach_hdrgm_xmp(out, &raw, reader.budget);
                        }
                    }
                }
                b"colr" if opts.icc && out.icc_profile.is_none() => {
                    if let Some(blen) = span.body_len
                        && blen > 4
                    {
                        let raw = reader.read_meta_vec(span.body_offset, blen)?;
                        if &raw[..4] == b"prof" || &raw[..4] == b"rICC" {
                            out.icc_profile = Some(raw[4..].to_vec());
                        }
                    }
                }
                b"jxlc" if cs_span.is_none() => {
                    cs_span = Some((span.body_offset, span.body_len));
                }
                b"jxlp" if cs_span.is_none() && span.body_len.is_none_or(|l| l > 4) => {
                    cs_span = span
                        .body_offset
                        .checked_add(4)
                        .map(|off| (off, span.body_len.map(|l| l - 4)));
                }
                _ => {}
            }
            let Some(end) = span.end_offset() else {
                break;
            };
            if end <= pos {
                break;
            }
            pos = end;
        }
    } else if head.starts_with(&[0xFF, 0x0A]) {
        cs_span = Some((0, limit));
    }

    #[cfg(feature = "jxl")]
    if opts.icc
        && let Some((cs_off, cs_len)) = cs_span
    {
        let rem_read = reader
            .budget
            .max_bytes_read
            .saturating_sub(reader.bytes_read);
        let cap = MAX_JXL_HEADER_PREFIX_BYTES
            .min(reader.budget.max_metadata_bytes)
            .min(rem_read);
        let want = cs_len.map_or(cap, |l| l.min(cap)) as usize;
        if want >= 2 {
            let mut prefix = reader.alloc_buf(want)?;
            let got = reader.read_up_to(cs_off, &mut prefix)?;
            prefix.truncate(got);
            let total_cs = cs_len.or(limit).unwrap_or(got as u64);
            if let Ok(color) =
                crate::jxl_codec::probe_codestream_color(&prefix, total_cs, reader.budget)
            {
                if out.icc_profile.is_none()
                    && let Some(icc) = color.icc_profile
                {
                    reader.charge_meta(icc.len() as u64)?;
                    out.icc_profile = Some(icc.to_vec());
                }
                if out.cicp.is_none() {
                    out.cicp = color.cicp;
                }
                if color.primaries != Primaries::Unspecified {
                    out.primaries = Some(color.primaries);
                }
                if color.transfer != TransferFn::Unspecified {
                    out.transfer = Some(color.transfer);
                }
            }
        }
    }
    #[cfg(not(feature = "jxl"))]
    let _ = (cs_span, MAX_JXL_HEADER_PREFIX_BYTES);

    Ok(())
}

/// Extract zero-pixel EXIF, ICC/CICP, and/or XMP metadata from an in-memory
/// byte slice under `budget`.
pub fn probe_container_metadata_bytes(
    bytes: &[u8],
    opts: MetadataProbeOptions,
    budget: &ResourceBudget,
) -> ImgResult<ContainerMetadata> {
    let src = SliceSource::new(bytes);
    probe_container_metadata(&src, opts, budget)
}

/// Extract zero-pixel EXIF, ICC/CICP, and/or XMP metadata from a seekable
/// [`ByteSource`] under `budget` without decoding pixel payloads.
pub fn probe_container_metadata<S: ByteSource + ?Sized>(
    source: &S,
    opts: MetadataProbeOptions,
    budget: &ResourceBudget,
) -> ImgResult<ContainerMetadata> {
    budget.validate()?;
    if !opts.any() {
        return Ok(ContainerMetadata::default());
    }
    if !source.is_seekable() {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            message: "probe_container_metadata requires a seekable ByteSource".to_owned(),
            offset: None,
        });
    }

    let limit = source.len();
    let mut reader = MetaReader::new(source, budget);
    let mut head = [0u8; 96];
    let want = limit.map_or(head.len(), |l| l.min(head.len() as u64) as usize);
    let got = reader.read_up_to(0, &mut head[..want])?;
    let head = &head[..got];
    if head.is_empty() {
        return Err(ImgError::malformed("empty byte source", Some(0)));
    }

    let mut out = ContainerMetadata::default();
    let kind = sniff_container(head);
    match kind {
        ContainerKind::Jpeg => {
            probe_jpeg_markers(&mut reader, 0, limit, opts, true, &mut out)?;
        }
        ContainerKind::Png => {
            probe_png(&mut reader, limit, opts, &mut out)?;
        }
        ContainerKind::Webp => {
            probe_webp(&mut reader, head, limit, opts, &mut out)?;
        }
        ContainerKind::Tiff => {
            probe_tiff_tree(&mut reader, 0, limit, opts, &mut out)?;
        }
        ContainerKind::Raw => {
            if head.len() >= 92 && head.starts_with(RAF_MAGIC) {
                let jpg_off =
                    u64::from(u32::from_be_bytes([head[84], head[85], head[86], head[87]]));
                let jpg_len =
                    u64::from(u32::from_be_bytes([head[88], head[89], head[90], head[91]]));
                if jpg_len >= 4
                    && let Some(jpg_end) = jpg_off.checked_add(jpg_len)
                    && limit.is_none_or(|lim| jpg_end <= lim)
                {
                    probe_jpeg_markers(&mut reader, jpg_off, Some(jpg_end), opts, false, &mut out)?;
                }
            } else if parse_tiff_or_raw_header(head).is_some() {
                probe_tiff_tree(&mut reader, 0, limit, opts, &mut out)?;
            }
        }
        ContainerKind::Isobmff => {
            probe_isobmff(&mut reader, limit, opts, &mut out)?;
        }
        ContainerKind::Jxl => {
            probe_jxl(&mut reader, head, limit, opts, &mut out)?;
        }
        _ => {}
    }

    out.bytes_read = reader.bytes_read;
    Ok(out)
}
