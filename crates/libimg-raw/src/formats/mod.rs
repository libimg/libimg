//! Clean-room vendor camera RAW container sniffing, preflight, and decoding
//! (`CR2`, `CR3`, `NEF`, `ARW`, `ORF`, `RW2`, `RAF`, `PEF`, `SRW`, `RWL`, `3FR`,
//! `MOS`, `ERF`, `MRW`).
//!
//! All parsers are authored strictly from public container/tag specifications
//! (TIFF 6.0, TIFF/EP, ISO/IEC 14496-12 ISOBMFF, ITU-T T.81 lossless JPEG, and
//! public vendor header/tag documentation) and reuse `libimg-io::isobmff`,
//! `TiffReaderCtx`, `SafeCursor`, `CycleGuard`, `MeteredSource`, and `ljpeg`.
//! Zero third-party color matrices are embedded; fixed Huffman prefix tables are
//! limited to those independently recovered from CC0-1.0 camera bitstreams.

mod arw;
mod cr2;
mod cr3;
mod erf;
mod mos;
mod mrw;
mod nef;
mod orf;
mod pef;
mod preview;
mod raf;
mod rw2;
mod srw;
mod three_fr;

pub use preview::{
    MAX_RAW_PREVIEWS, RawPreview, RawPreviewContainer, RawPreviewEntry, RawPreviewKind,
    RawPreviewSelection, extract_raw_preview, extract_raw_preview_entry, extract_raw_preview_with,
    list_raw_previews,
};

use std::borrow::Cow;

use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, DecodeCapabilities, ImgError, ImgResult, IoErrorKind,
    ResourceBudget, SeekTier,
};
use libimg_io::{ByteSource, CycleGuard, IoMeter, MeteredSource, SafeCursor, SliceSource};
use serde::{Deserialize, Serialize};

use crate::dng::{
    DngCompression, DngMetadata, DngWriteOptions, ParsedIfd, RawTagEntry, RefByteSource,
    TiffReaderCtx, cfa_bytes_to_pattern, encode_dng_with_cfa, ljpeg, read_chunk_bytes,
    read_u16_from, read_u32_from, reject_overlapping_chunk_ranges, tiff_cur_u16,
};
use crate::unpack::{
    RawMosaicBuffer, RawPackFormat, XTransPattern, shift_bayer_pattern, unpack_packed_rows,
};

// Standard TIFF 6.0 / TIFF-EP / EXIF / DNG tag IDs used across vendor RAW containers.
pub(super) const TAG_NEW_SUBFILE_TYPE: u16 = 254;
pub(super) const TAG_IMAGE_WIDTH: u16 = 256;
pub(super) const TAG_IMAGE_LENGTH: u16 = 257;
pub(super) const TAG_BITS_PER_SAMPLE: u16 = 258;
pub(super) const TAG_COMPRESSION: u16 = 259;
pub(super) const TAG_PHOTOMETRIC: u16 = 262;
pub(super) const TAG_MAKE: u16 = 271;
pub(super) const TAG_MODEL: u16 = 272;
pub(super) const TAG_STRIP_OFFSETS: u16 = 273;
pub(super) const TAG_ORIENTATION: u16 = 274;
pub(super) const TAG_SAMPLES_PER_PIXEL: u16 = 277;
pub(super) const TAG_ROWS_PER_STRIP: u16 = 278;
pub(super) const TAG_STRIP_BYTE_COUNTS: u16 = 279;
pub(super) const TAG_TILE_WIDTH: u16 = 322;
pub(super) const TAG_TILE_LENGTH: u16 = 323;
pub(super) const TAG_TILE_OFFSETS: u16 = 324;
pub(super) const TAG_TILE_BYTE_COUNTS: u16 = 325;
pub(super) const TAG_SUB_IFDS: u16 = 330;
pub(super) const TAG_JPEG_TABLES: u16 = 347;
pub(super) const TAG_CFA_REPEAT_DIM: u16 = 33421;
pub(super) const TAG_CFA_PATTERN: u16 = 33422;
pub(super) const TAG_EXIF_IFD: u16 = 0x8769;
pub(super) const TAG_MAKER_NOTE: u16 = 0x927C;
pub(super) const TAG_DNG_VERSION: u16 = 50706;
pub(super) const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
pub(super) const TAG_LINEARIZATION_TABLE: u16 = 50712;
pub(super) const TAG_BLACK_LEVEL: u16 = 50714;
pub(super) const TAG_WHITE_LEVEL: u16 = 50717;
pub(super) const TAG_DEFAULT_CROP_ORIGIN: u16 = 50719;
pub(super) const TAG_DEFAULT_CROP_SIZE: u16 = 50720;
pub(super) const TAG_COLOR_MATRIX_1: u16 = 50721;
pub(super) const TAG_AS_SHOT_NEUTRAL: u16 = 50728;
pub(super) const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
pub(super) const TAG_ACTIVE_AREA: u16 = 50829;
pub(super) const TAG_EXIF_COLOR_SPACE: u16 = 0xA001;
pub(super) const TAG_EXIF_BODY_SERIAL: u16 = 0xA431;
pub(super) const TAG_EXIF_LENS_SPEC: u16 = 0xA432;

// Vendor-specific TIFF tag & compression identifiers.
pub(super) const TAG_CR2_SLICE_INFO: u16 = 0xC640;
pub(super) const TAG_NEF_COMPRESSION: u16 = 0x0093;
pub(super) const TAG_NEF_LINEARIZATION: u16 = 0x0096;
pub(super) const TAG_SONY_RAW_FILE_TYPE: u16 = 0x7000;
pub(super) const TAG_SONY_TONE_CURVE: u16 = 0x7010;
pub(super) const TAG_SONY_RAW_IMAGE_SIZE: u16 = 0x7038;
pub(super) const TAG_SONY_SR2_SUBIFD_OFFSET: u16 = 0x7200;
pub(super) const TAG_SONY_SR2_SUBIFD_LENGTH: u16 = 0x7201;
pub(super) const TAG_SONY_SR2_SUBIFD_KEY: u16 = 0x7221;
pub(super) const TAG_SONY_BLACK_LEVEL: u16 = 0x7310;
pub(super) const TAG_SONY_WB_RGGB: u16 = 0x7313;
pub(super) const TAG_SONY_SR2_DATA_IFD: u16 = 0x74C0;
pub(super) const TAG_SONY_CROP_TOP_LEFT: u16 = 0x74C7;
pub(super) const TAG_SONY_CROP_SIZE: u16 = 0x74C8;
pub(super) const TAG_SONY_COLOR_MODE: u16 = 0x7770;
pub(super) const TAG_SONY_COLOR_MATRIX: u16 = 0x7800;
pub(super) const TAG_SONY_DISPLAY_CURVE_X: u16 = 0x7805;
pub(super) const TAG_SONY_DISPLAY_CURVE_Y: u16 = 0x7806;
pub(super) const TAG_SONY_WHITE_LEVEL: u16 = 0x787F;
pub(super) const TAG_SONY_SR2_PRIVATE: u16 = 0xC634;

/// Uniform entry count (`0..=1024` over `[0.0, 1.0]`) of a resampled Sony
/// `SR2SubIFD` `0x7805`/`0x7806` linear-to-linear display tone curve stored in
/// [`CameraRawMetadata::contrast_curve`].
pub const SONY_DISPLAY_CURVE_LUT_LEN: usize = 1025;
pub(super) const TAG_EXIF_CFA_PATTERN: u16 = 0xA302;
pub(super) const TAG_LEAF_DATA: u16 = 0x8606;

pub(super) const PHOTOMETRIC_CFA: u64 = 32803;
pub(super) const COMPRESSION_UNCOMPRESSED: u64 = 1;
pub(super) const COMPRESSION_OLD_JPEG: u64 = 6;
pub(super) const COMPRESSION_JPEG: u64 = 7;
pub(super) const COMPRESSION_LEAF_MOS: u64 = 99;
pub(super) const COMPRESSION_SONY_ARW_V2_ALT: u64 = 32766;
pub(super) const COMPRESSION_SONY_ARW: u64 = 32767;
pub(super) const COMPRESSION_PACKED_RAW: u64 = 32769;
pub(super) const COMPRESSION_SAMSUNG_SRW_V1: u64 = 32770;
pub(super) const COMPRESSION_SAMSUNG_SRW_V2: u64 = 32772;
pub(super) const COMPRESSION_PACKBITS_OR_RAW: u64 = 32773;
pub(super) const COMPRESSION_NIKON_NEF: u64 = 34713;
pub(super) const COMPRESSION_FUJI_RAF: u64 = 65000;
pub(super) const COMPRESSION_PENTAX_PEF: u64 = 65535;

pub(super) const TYPE_BYTE: u16 = 1;
pub(super) const TYPE_ASCII: u16 = 2;
pub(super) const TYPE_SHORT: u16 = 3;
pub(super) const TYPE_LONG: u16 = 4;
pub(super) const TYPE_RATIONAL: u16 = 5;
pub(super) const TYPE_UNDEFINED: u16 = 7;
pub(super) const TYPE_SSHORT: u16 = 8;
pub(super) const TYPE_SLONG: u16 = 9;
pub(super) const TYPE_IFD: u16 = 13;

pub(super) const RATIO_CHECK_MIN_BYTES: u64 = 64 * 1024;
pub(super) const MAX_CURVE_ENTRIES: usize = 65_536;
pub(super) const RAF_MAGIC_PREFIX: &[u8; 15] = b"FUJIFILMCCD-RAW";
pub(super) const RAF_MAGIC: &[u8; 16] = b"FUJIFILMCCD-RAW ";

/// Supported clean-room vendor camera RAW container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraRawFormat {
    /// Canon CR2 (TIFF + `CR\x02\x00` header, `0xC640` SliceInfo, lossless LJPEG-92).
    Cr2,
    /// Canon CR3 (ISOBMFF `ftyp 'crx '`, `CMT1..CMT4`/`CTBO`, `CRAW`/`CMP1` lossless CRX).
    Cr3,
    /// Nikon NEF (TIFF/EP uncompressed, packed 12/14-bit, LJPEG-92 / DHT+curve).
    Nef,
    /// Sony ARW (ARW2 16B/16px delta-packed, TIFF/SR2 uncompressed/packed, LJPEG-92).
    Arw,
    /// Olympus / OM System ORF (`IIRO`/`IIRS`/`MMOR` TIFF, 12/14-bit packed & compressed).
    Orf,
    /// Panasonic RW2 (`0x0055` magic TIFF, uncompressed/packed & V4–V7).
    Rw2,
    /// Fujifilm RAF (`FUJIFILMCCD-RAW ` header, Bayer & 6×6 X-Trans).
    Raf,
    /// Pentax / Ricoh PEF (TIFF/EP 12-bit packed `32773` & 12/14-bit lossless `65535`).
    Pef,
    /// Samsung SRW (TIFF `32769` unpacked LE, `32770` packed 12-bit, `32772` lossless 12-bit).
    Srw,
    /// Leica RWL (`0x0055` magic Panasonic-derived TIFF with Leica `Make`).
    Rwl,
    /// Hasselblad 3FR (TIFF/EP 16-bit lossless JPEG `Ss = 8` paired / standard LJPEG-92).
    #[serde(rename = "3fr")]
    ThreeFr,
    /// Leaf MOS (TIFF + `0x8606` `PKTS`, `Compression = 99` LJPEG-92 with `DRI`).
    Mos,
    /// Epson ERF (TIFF/EP 12-bit 10-pixels-per-16-bytes packed `32769`).
    Erf,
    /// Minolta / Konica Minolta MRW (`\0MRM` container, `0x52` unpacked BE & `0x59` packed 12-bit).
    Mrw,
}

impl CameraRawFormat {
    /// Canonical lowercase extension / short identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cr2 => "cr2",
            Self::Cr3 => "cr3",
            Self::Nef => "nef",
            Self::Arw => "arw",
            Self::Orf => "orf",
            Self::Rw2 => "rw2",
            Self::Raf => "raf",
            Self::Pef => "pef",
            Self::Srw => "srw",
            Self::Rwl => "rwl",
            Self::ThreeFr => "3fr",
            Self::Mos => "mos",
            Self::Erf => "erf",
            Self::Mrw => "mrw",
        }
    }

    /// Built-in generic clean-room [`crate::CameraProfile`] ID for this format and CFA layout.
    #[inline]
    pub const fn default_profile_id(self, cfa_pattern: CfaPattern) -> &'static str {
        match self {
            Self::Cr2 => "cr2_generic_bayer",
            Self::Cr3 => "cr3_generic_bayer",
            Self::Nef => "nef_generic_bayer",
            Self::Arw => "arw_generic_bayer",
            Self::Orf => "orf_generic_bayer",
            Self::Rw2 => "rw2_generic_bayer",
            Self::Raf => match cfa_pattern {
                CfaPattern::XTrans6x6 => "raf_generic_xtrans",
                _ => "raf_generic_bayer",
            },
            Self::Pef => "pef_generic_bayer",
            Self::Srw => "srw_generic_bayer",
            Self::Rwl => "rwl_generic_bayer",
            Self::ThreeFr => "3fr_generic_bayer",
            Self::Mos => "mos_generic_bayer",
            Self::Erf => "erf_generic_bayer",
            Self::Mrw => "mrw_generic_bayer",
        }
    }
}

/// Metadata extracted during header-only vendor camera RAW preflight or decode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraRawMetadata {
    pub format: CameraRawFormat,
    /// Decoded output mosaic width (after any validated sensor crop).
    pub width: u32,
    /// Decoded output mosaic height (after any validated sensor crop).
    pub height: u32,
    pub bit_depth: BitDepth,
    pub cfa_pattern: CfaPattern,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtrans_pattern: Option<XTransPattern>,
    pub compression: u32,
    pub make: Option<String>,
    pub model: Option<String>,
    pub unique_camera_model: Option<String>,
    pub orientation: Option<u16>,
    pub black_level: Option<[f32; 4]>,
    pub white_level: Option<[f32; 4]>,
    pub as_shot_neutral: Option<[f32; 3]>,
    pub color_matrix_1: Option<[[f32; 3]; 3]>,
    pub calibration_illuminant1: Option<u16>,
    /// Optional validated active sensor rectangle `[top, left, bottom, right]` in decoded mosaic
    /// coordinates (DNG `ActiveArea` `50829` convention).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_area: Option<[u32; 4]>,
    /// Optional validated default crop rectangle `[x, y, width, height]` relative to
    /// [`Self::active_area`] (or the full mosaic when `active_area` is `None`), from
    /// `DefaultCropOrigin`/`DefaultCropSize` (`50719`/`50720`) or vendor crop tags
    /// (e.g. Sony `0x74C7`/`0x74C8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_crop: Option<[u32; 4]>,
    /// Optional camera body serial number (e.g. Nikon MakerNote `0x001D`, Fuji `0x0010`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial_number: Option<String>,
    /// Optional vendor/EXIF color-space tag (`1` = sRGB, `2` = Adobe RGB; e.g. Nikon `0x001E`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<u16>,
    /// Optional lens specification `[min_focal_mm, max_focal_mm, max_ap_min, max_ap_max]`
    /// (DNG `LensInfo` convention; e.g. Nikon `0x0084`, Fuji `0x1404..=0x1407`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_info: Option<[f32; 4]>,
    /// Optional bounded vendor contrast/tone curve samples (e.g. Nikon MakerNote `0x008C`,
    /// or Sony `SR2SubIFD` `0x7805`/`0x7806` resampled to a [`SONY_DISPLAY_CURVE_LUT_LEN`]-entry
    /// uniform linear-to-linear `0..=65535` LUT over `[0.0, 1.0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contrast_curve: Option<Vec<u16>>,
    /// Optional vendor dynamic-range value (e.g. Fuji `0x1403`/`0x140B` percent or `0x1400` mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_range: Option<u16>,
    pub estimated_live_bytes: u64,
    pub metadata_bytes: u64,
    pub frames: u32,
    pub chunks_inspected: u32,
}

/// Lightweight prefix-preflight summary returned by [`preflight_camera_raw_prefix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraRawPreflight {
    pub format: Option<CameraRawFormat>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub estimated_live_bytes: u64,
    pub metadata_bytes: u64,
    pub frames: u32,
    pub chunks_inspected: u32,
    pub orientation: Option<u16>,
}

impl From<&CameraRawMetadata> for CameraRawPreflight {
    fn from(meta: &CameraRawMetadata) -> Self {
        Self {
            format: Some(meta.format),
            width: Some(meta.width),
            height: Some(meta.height),
            estimated_live_bytes: meta.estimated_live_bytes,
            metadata_bytes: meta.metadata_bytes,
            frames: meta.frames.max(1),
            chunks_inspected: meta.chunks_inspected,
            orientation: meta.orientation,
        }
    }
}

/// Decoded vendor camera RAW CFA mosaic paired with its extracted [`CameraRawMetadata`].
#[derive(Debug, Clone, PartialEq)]
pub struct CameraRawImage {
    pub metadata: CameraRawMetadata,
    pub mosaic: RawMosaicBuffer,
}

/// Return `true` if `head` starts with a non-standard-TIFF camera RAW magic
/// (Canon CR3 `ftyp 'crx '`, Olympus ORF `IIRO`/`IIRS`/`MMOR`, Panasonic RW2
/// `0x0055`, or Fujifilm RAF).
#[inline]
pub fn has_non_tiff_camera_raw_magic(head: &[u8]) -> bool {
    sniff_non_tiff_magic(head).is_some()
}

#[inline]
fn sniff_non_tiff_magic(head: &[u8]) -> Option<CameraRawFormat> {
    if head.len() >= 4 {
        match &head[0..4] {
            b"IIRO" | b"IIRS" | b"MMOR" => return Some(CameraRawFormat::Orf),
            [b'I', b'I', 0x55, 0x00] | [b'M', b'M', 0x00, 0x55] => {
                return Some(CameraRawFormat::Rw2);
            }
            b"\0MRM" => return Some(CameraRawFormat::Mrw),
            _ => {}
        }
    }
    if head.starts_with(RAF_MAGIC_PREFIX) {
        return Some(CameraRawFormat::Raf);
    }
    if cr3::is_cr3_magic(head) {
        return Some(CameraRawFormat::Cr3);
    }
    None
}

#[derive(Default)]
struct TiffSniffResult {
    format: Option<CameraRawFormat>,
    may_be_raw_past_prefix: bool,
}

/// Sniff a byte slice for any of the supported vendor camera RAW formats.
///
/// Standard TIFF containers carrying `DNGVersion` (`50706`) return `None` so they
/// continue routing to the DNG decoder.
pub fn sniff_camera_raw(src: &[u8]) -> Option<CameraRawFormat> {
    if let Some(fmt) = sniff_non_tiff_magic(src) {
        if fmt == CameraRawFormat::Rw2 && sniff_rw2_is_leica(src) {
            return Some(CameraRawFormat::Rwl);
        }
        return Some(fmt);
    }
    sniff_tiff_camera_raw(src).format
}

pub(super) fn is_leica_make(make: Option<&str>) -> bool {
    make.is_some_and(|m| m.trim().to_ascii_uppercase().contains("LEICA"))
}

fn sniff_rw2_is_leica(src: &[u8]) -> bool {
    if src.len() < 10 {
        return false;
    }
    let big_endian = &src[0..2] == b"MM";
    let off = read_u32_from(&src[4..8], big_endian) as usize;
    if off < 8 {
        return false;
    }
    let Some(cnt_b) = src.get(off..off.saturating_add(2)) else {
        return false;
    };
    let cnt = usize::from(read_u16_from(cnt_b, big_endian)).min(256);
    for i in 0..cnt {
        let Some(e) = src.get(off + 2 + i * 12..off + 14 + i * 12) else {
            break;
        };
        if read_u16_from(&e[0..2], big_endian) != TAG_MAKE {
            continue;
        }
        let ftype = read_u16_from(&e[2..4], big_endian);
        let fcount = read_u32_from(&e[4..8], big_endian) as usize;
        if ftype != TYPE_ASCII || fcount == 0 || fcount > 128 {
            return false;
        }
        let bytes = if fcount <= 4 {
            Some(&e[8..8 + fcount])
        } else {
            let m_off = read_u32_from(&e[8..12], big_endian) as usize;
            src.get(m_off..m_off.saturating_add(fcount))
        };
        return bytes.is_some_and(|b| {
            let s = String::from_utf8_lossy(b.split(|&c| c == 0).next().unwrap_or(&[]));
            is_leica_make(Some(&s))
        });
    }
    false
}

/// Return `true` if `src` is recognized as a vendor camera RAW container
/// (`CR2`, `CR3`, `NEF`, `ARW`, `ORF`, `RW2`, or `RAF`).
#[inline]
pub fn looks_like_camera_raw(src: &[u8]) -> bool {
    sniff_camera_raw(src).is_some()
}

/// Return `true` if a potentially truncated prefix `head` either already matches
/// [`looks_like_camera_raw`] or is a standard TIFF without `DNGVersion` whose
/// vendor `Make` or trailing IFD/SubIFD offset suggests a RAW SubIFD past `head`.
pub fn may_be_camera_raw_prefix(head: &[u8]) -> bool {
    if has_non_tiff_camera_raw_magic(head) {
        return true;
    }
    let res = sniff_tiff_camera_raw(head);
    res.format.is_some() || res.may_be_raw_past_prefix
}

fn sniff_tiff_camera_raw(src: &[u8]) -> TiffSniffResult {
    if src.len() < 8 {
        return TiffSniffResult::default();
    }
    let big_endian = match &src[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return TiffSniffResult::default(),
    };
    if read_u16_from(&src[2..4], big_endian) != 42 {
        return TiffSniffResult::default();
    }
    let first_ifd = u64::from(read_u32_from(&src[4..8], big_endian));
    // Canon CR2 16-byte header signature: `CR\x02\x00` at bytes 8..12.
    // Still walk IFDs when in-bounds so an explicit `DNGVersion` (50706) wins.
    let has_cr2_magic = src.len() >= 12 && &src[8..12] == b"CR\x02\x00";
    if first_ifd < 8 || (has_cr2_magic && first_ifd < 16) {
        return TiffSniffResult {
            format: has_cr2_magic.then_some(CameraRawFormat::Cr2),
            may_be_raw_past_prefix: false,
        };
    }
    if first_ifd >= src.len() as u64 {
        return TiffSniffResult {
            format: has_cr2_magic.then_some(CameraRawFormat::Cr2),
            may_be_raw_past_prefix: !has_cr2_magic,
        };
    }

    let probe_budget = ResourceBudget {
        max_ifd_entries: ResourceBudget::default().max_ifd_entries,
        max_frames: 64,
        ..ResourceBudget::strict()
    };
    let mut guard = CycleGuard::from_budget(&probe_budget);
    let mut total_entries = 0u32;
    let mut visited_ifds = 0u32;
    let mut queue = vec![first_ifd];

    let mut saw_dng = false;
    let mut saw_cr2_tag = false;
    let mut saw_nef_tag = false;
    let mut saw_sony_tag = false;
    let mut saw_sony_alt_comp = false;
    let mut saw_leaf_tag = false;
    let mut saw_leaf_comp = false;
    let mut saw_srw_comp = false;
    let mut saw_pef_comp = false;
    let mut saw_packed_or_32773 = false;
    let mut saw_cfa = false;
    let mut saw_cfa_tag = false;
    let mut saw_truncated_ifd = false;
    let mut saw_truncated_make = false;
    let mut make_hint: Option<CameraRawFormat> = None;

    while let Some(ifd_off) = queue.pop() {
        if visited_ifds >= probe_budget.max_frames {
            break;
        }
        if ifd_off < 8 {
            continue;
        }
        if ifd_off >= src.len() as u64 {
            saw_truncated_ifd = true;
            continue;
        }
        if guard.visit_offset(ifd_off).is_err() {
            continue;
        }
        visited_ifds += 1;
        let Ok(off) = usize::try_from(ifd_off) else {
            continue;
        };
        let Some(cnt_bytes) = src.get(off..off.saturating_add(2)) else {
            saw_truncated_ifd = true;
            continue;
        };
        let cnt = u32::from(read_u16_from(cnt_bytes, big_endian));
        total_entries = total_entries.saturating_add(cnt);
        if total_entries > probe_budget.max_ifd_entries {
            break;
        }
        let Some(table_end) = off
            .checked_add(2)
            .and_then(|s| s.checked_add((cnt as usize).checked_mul(12)?))
        else {
            continue;
        };
        let Some(next_end) = table_end.checked_add(4) else {
            continue;
        };
        if next_end > src.len() {
            saw_truncated_ifd = true;
            continue;
        }
        for i in 0..(cnt as usize) {
            let e = &src[off + 2 + i * 12..off + 14 + i * 12];
            let tag = read_u16_from(&e[0..2], big_endian);
            let ftype = read_u16_from(&e[2..4], big_endian);
            let fcount = read_u32_from(&e[4..8], big_endian);
            let val = &e[8..12];
            match tag {
                TAG_DNG_VERSION => saw_dng = true,
                TAG_CR2_SLICE_INFO => saw_cr2_tag = true,
                TAG_NEF_COMPRESSION | TAG_NEF_LINEARIZATION => saw_nef_tag = true,
                TAG_SONY_RAW_FILE_TYPE
                | TAG_SONY_TONE_CURVE
                | TAG_SONY_RAW_IMAGE_SIZE
                | TAG_SONY_SR2_SUBIFD_OFFSET
                | TAG_SONY_SR2_SUBIFD_LENGTH
                | TAG_SONY_SR2_SUBIFD_KEY
                | TAG_SONY_BLACK_LEVEL
                | TAG_SONY_WB_RGGB
                | TAG_SONY_CROP_TOP_LEFT
                | TAG_SONY_CROP_SIZE
                | TAG_SONY_WHITE_LEVEL => saw_sony_tag = true,
                TAG_LEAF_DATA => saw_leaf_tag = true,
                TAG_CFA_PATTERN => saw_cfa_tag = true,
                TAG_COMPRESSION if fcount == 1 => {
                    if let Some(c) = sniff_inline_u64(ftype, val, big_endian) {
                        match c {
                            COMPRESSION_NIKON_NEF => saw_nef_tag = true,
                            COMPRESSION_SONY_ARW => saw_sony_tag = true,
                            COMPRESSION_SONY_ARW_V2_ALT => saw_sony_alt_comp = true,
                            COMPRESSION_LEAF_MOS => saw_leaf_comp = true,
                            COMPRESSION_SAMSUNG_SRW_V1 | COMPRESSION_SAMSUNG_SRW_V2 => {
                                saw_srw_comp = true;
                            }
                            COMPRESSION_PENTAX_PEF => saw_pef_comp = true,
                            COMPRESSION_PACKED_RAW | COMPRESSION_PACKBITS_OR_RAW => {
                                saw_packed_or_32773 = true;
                            }
                            _ => {}
                        }
                    }
                }
                TAG_PHOTOMETRIC if fcount == 1 => {
                    if sniff_inline_u64(ftype, val, big_endian) == Some(PHOTOMETRIC_CFA) {
                        saw_cfa = true;
                    }
                }
                TAG_MAKE if ftype == TYPE_ASCII && fcount > 0 && fcount <= 128 => {
                    let bytes = if fcount <= 4 {
                        Some(&val[..fcount as usize])
                    } else {
                        let m_off = read_u32_from(val, big_endian) as usize;
                        src.get(m_off..m_off.saturating_add(fcount as usize))
                    };
                    if let Some(b) = bytes {
                        let s = String::from_utf8_lossy(b.split(|&c| c == 0).next().unwrap_or(&[]));
                        make_hint = make_hint.or_else(|| classify_tiff_make(&s));
                    } else {
                        saw_truncated_make = true;
                    }
                }
                TAG_SUB_IFDS
                    if matches!(ftype, TYPE_LONG | TYPE_IFD) && fcount > 0 && fcount <= 32 =>
                {
                    if fcount == 1 {
                        let p = u64::from(read_u32_from(val, big_endian));
                        if p != 0 {
                            queue.push(p);
                        }
                    } else {
                        let p_off = read_u32_from(val, big_endian) as usize;
                        let p_len = (fcount as usize) * 4;
                        if let Some(slice) = src.get(p_off..p_off.saturating_add(p_len)) {
                            let (words, _) = slice.as_chunks::<4>();
                            for w in words {
                                let p = u64::from(read_u32_from(w, big_endian));
                                if p != 0 {
                                    queue.push(p);
                                }
                            }
                        } else {
                            saw_truncated_ifd = true;
                        }
                    }
                }
                _ => {}
            }
        }
        let next_ifd = u64::from(read_u32_from(&src[table_end..next_end], big_endian));
        if next_ifd != 0 {
            queue.push(next_ifd);
        }
    }

    if saw_dng {
        return TiffSniffResult::default();
    }
    let format = if has_cr2_magic || saw_cr2_tag {
        Some(CameraRawFormat::Cr2)
    } else if saw_nef_tag {
        Some(CameraRawFormat::Nef)
    } else if saw_sony_tag || (saw_sony_alt_comp && make_hint == Some(CameraRawFormat::Arw)) {
        Some(CameraRawFormat::Arw)
    } else if saw_leaf_tag && (saw_leaf_comp || saw_cfa) {
        Some(CameraRawFormat::Mos)
    } else if saw_pef_comp && make_hint == Some(CameraRawFormat::Pef) {
        Some(CameraRawFormat::Pef)
    } else if make_hint == Some(CameraRawFormat::Srw)
        && (saw_srw_comp || (saw_cfa_tag && saw_packed_or_32773))
    {
        Some(CameraRawFormat::Srw)
    } else if saw_cfa {
        make_hint
    } else {
        None
    };
    let needs_make = saw_cfa
        || saw_sony_alt_comp
        || saw_srw_comp
        || saw_pef_comp
        || (saw_cfa_tag && saw_packed_or_32773);
    let may_be_raw_past_prefix =
        format.is_none() && (saw_truncated_ifd || (saw_truncated_make && needs_make));
    TiffSniffResult {
        format,
        may_be_raw_past_prefix,
    }
}

#[inline]
fn is_cr2_signature(sig: &[u8], first_ifd: u64) -> bool {
    sig.len() >= 4
        && &sig[0..2] == b"CR"
        && (&sig[2..4] == b"\x02\x00" || (first_ifd >= 16 && sig[2] <= 9 && sig[3] == 0))
}

fn sniff_inline_u64(ftype: u16, val: &[u8], big_endian: bool) -> Option<u64> {
    match ftype {
        TYPE_SHORT => Some(u64::from(read_u16_from(&val[0..2], big_endian))),
        TYPE_LONG | TYPE_IFD => Some(u64::from(read_u32_from(&val[0..4], big_endian))),
        _ => None,
    }
}

pub(super) fn classify_tiff_make(make: &str) -> Option<CameraRawFormat> {
    let upper = make.trim().to_ascii_uppercase();
    if upper.contains("CANON") {
        Some(CameraRawFormat::Cr2)
    } else if upper.contains("NIKON") {
        Some(CameraRawFormat::Nef)
    } else if upper.contains("SONY") {
        Some(CameraRawFormat::Arw)
    } else if upper.contains("PENTAX") || upper.contains("RICOH") {
        Some(CameraRawFormat::Pef)
    } else if upper.contains("SAMSUNG") {
        Some(CameraRawFormat::Srw)
    } else if upper.contains("HASSELBLAD") {
        Some(CameraRawFormat::ThreeFr)
    } else if upper.contains("EPSON") {
        Some(CameraRawFormat::Erf)
    } else if upper.contains("LEAF") {
        Some(CameraRawFormat::Mos)
    } else {
        None
    }
}

/// Inspect a vendor camera RAW container over any [`ByteSource`] using range reads and
/// strict `CycleGuard` + [`ResourceBudget`] validation without allocating a mosaic buffer.
pub fn preflight_camera_raw_source<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<CameraRawMetadata> {
    budget.validate()?;
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let plan = inspect_camera_raw_source(&metered, budget)?;
    Ok(plan.metadata)
}

/// Preflight a possibly-incomplete leading byte prefix of a vendor camera RAW container.
///
/// When `is_complete` is `false`, offsets pointing past `src.len()` are not treated as
/// truncation errors (returning an incomplete report if required header bytes lie beyond
/// the prefix), while all budget, cycle, depth, and structural checks inside `src` are
/// still strictly enforced.
pub fn preflight_camera_raw_prefix(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<CameraRawPreflight> {
    budget.validate()?;
    if is_complete {
        let slice_src = SliceSource::new(src);
        let meta = preflight_camera_raw_source(&slice_src, budget)?;
        return Ok(CameraRawPreflight::from(&meta));
    }
    let prefix = PrefixByteSource(src);
    let metered = MeteredSource::with_budget(prefix, budget.clone());
    match inspect_camera_raw_source(&metered, budget) {
        Ok(plan) => Ok(CameraRawPreflight::from(&plan.metadata)),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }) => Ok(CameraRawPreflight {
            format: sniff_camera_raw(src),
            width: None,
            height: None,
            estimated_live_bytes: 0,
            metadata_bytes: 0,
            frames: 1,
            chunks_inspected: 0,
            orientation: None,
        }),
        Err(err) => Err(err),
    }
}

/// Fallible per-band worker closure invoked by [`RawBandExecutor`].
pub type RawBandTask<'a> = dyn Fn(usize, &mut [u16]) -> ImgResult<()> + Send + Sync + 'a;

/// Caller-supplied parallel dispatcher over disjoint mutable `u16` output bands
/// (e.g. bridged to `libimg_hal::TileExecutor` / `RayonExecutor` without adding
/// a thread-pool dependency to `libimg-raw`).
pub type RawBandExecutor<'a> =
    dyn Fn(&mut [&mut [u16]], &RawBandTask<'_>) -> ImgResult<()> + Sync + 'a;

/// Fallible per-band worker closure invoked by [`RawF32BandExecutor`].
pub type RawF32BandTask<'a> = dyn Fn(usize, &mut [f32]) -> ImgResult<()> + Send + Sync + 'a;

/// Caller-supplied parallel dispatcher over disjoint mutable `f32` output bands
/// (e.g. for floating-point DNG multi-tile/multi-strip decode bridged to
/// `libimg_hal::TileExecutor` / `RayonExecutor`).
pub type RawF32BandExecutor<'a> =
    dyn Fn(&mut [&mut [f32]], &RawF32BandTask<'_>) -> ImgResult<()> + Sync + 'a;

/// Decode a vendor camera RAW container from any [`ByteSource`] with strict preflight bounds.
pub fn decode_camera_raw_source<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<CameraRawImage> {
    decode_camera_raw_source_with_bands(source, budget, false, 1, None)
}

/// Decode a vendor camera RAW container from any [`ByteSource`] with explicit runtime SIMD opt-in.
///
/// When `simd_enabled` is `true` and `libimg-raw` is compiled with the `simd` feature, eligible
/// paths (such as Sony ARW2 delta-block unpacking) dispatch to `libimg-simd`; otherwise they use
/// the bit-exact safe fallback.
pub fn decode_camera_raw_source_with_simd<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<CameraRawImage> {
    decode_camera_raw_source_with_bands(source, budget, simd_enabled, 1, None)
}

/// Decode a vendor camera RAW container from any [`ByteSource`] with explicit runtime SIMD opt-in
/// and an optional bounded parallel band dispatcher for seekable multi-tile/multi-strip/multi-plane
/// formats (Canon CR3, Nikon NEF, Sony ARW, Olympus ORF, Panasonic RW2, and Fujifilm RAF).
///
/// Active concurrency is clamped to `max_workers.max(1)` and to the number of concurrent chunk
/// scratch buffers that fit inside `budget.max_live_bytes` alongside the output mosaic.
pub fn decode_camera_raw_source_with_bands<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
    simd_enabled: bool,
    max_workers: usize,
    executor: Option<&RawBandExecutor<'_>>,
) -> ImgResult<CameraRawImage> {
    budget.validate()?;
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let plan = inspect_camera_raw_source(&metered, budget)?;
    // Enforce cumulative max_bytes_read before any decoder allocates its mosaic or chunk buffer.
    let projected_reads = metered
        .meter()
        .bytes_read()
        .saturating_add(plan.kind.remaining_payload_bytes());
    budget.check_bytes_read(projected_reads)?;
    let src: &dyn ByteSource = &metered;
    let exec = RawExec {
        simd_enabled,
        max_workers: max_workers.max(1),
        executor,
        direct: source
            .is_seekable()
            .then(|| source.as_slice())
            .flatten()
            .map(|bytes| (bytes, metered.meter())),
    };
    let mosaic = match plan.kind {
        RawPlanKind::Cr2(p) => cr2::decode(src, &plan.metadata, p, budget)?,
        RawPlanKind::Cr3(p) => cr3::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Nef(p) => nef::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Arw(p) => arw::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Orf(p) => orf::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Rw2(p) => rw2::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Raf(p) => raf::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Pef(p) => pef::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Srw(p) => srw::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::ThreeFr(p) => three_fr::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Mos(p) => mos::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Erf(p) => erf::decode(src, &plan.metadata, p, budget, exec)?,
        RawPlanKind::Mrw(p) => mrw::decode(src, &plan.metadata, p, budget, exec)?,
    };
    Ok(CameraRawImage {
        metadata: plan.metadata,
        mosaic,
    })
}

/// Decode a specific full-resolution RAW frame from a Canon CR3 container (e.g. `frame_index = 0`
/// for the primary combined A+B frame and `frame_index = 1` for the secondary DualPixel sub-frame
/// when `metadata.frames == 2`).
pub fn decode_cr3_frame_source<S: ByteSource + ?Sized>(
    source: &S,
    frame_index: u32,
    budget: &ResourceBudget,
) -> ImgResult<CameraRawImage> {
    budget.validate()?;
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let src: &dyn ByteSource = &metered;
    if let Some(len) = src.len()
        && len < 8
    {
        return Err(ImgError::malformed_bounds(
            "camera RAW container smaller than 8-byte header",
            Some(0),
            8,
            len,
        ));
    }
    let mut hdr = [0u8; 8];
    src.read_exact_at(0, &mut hdr)?;
    if &hdr[4..8] != b"ftyp" {
        return Err(ImgError::unsupported(
            "decode_cr3_frame_source expected Canon CR3 input",
            Some(0),
        ));
    }
    let plan = cr3::inspect_frame(src, hdr, frame_index, budget)?;
    let projected_reads = metered
        .meter()
        .bytes_read()
        .saturating_add(plan.kind.remaining_payload_bytes());
    budget.check_bytes_read(projected_reads)?;
    let RawPlanKind::Cr3(p) = plan.kind else {
        return Err(ImgError::unsupported(
            "decode_cr3_frame_source expected Canon CR3 input",
            Some(0),
        ));
    };
    let mosaic = cr3::decode(src, &plan.metadata, p, budget, RawExec::SEQUENTIAL)?;
    Ok(CameraRawImage {
        metadata: plan.metadata,
        mosaic,
    })
}

/// Decode a spatial ROI `rect = (x, y, width, height)` from a vendor camera RAW
/// [`ByteSource`], shifting the CFA pattern for odd offsets.
///
/// For tiled Canon CR3 containers, only the compact `mdat` tile/plane/band header block and
/// the payloads of tiles (and for single-level CRX, planes) overlapping `rect` are read.
/// For Sony ARW, Nikon NEF, Olympus ORF, Panasonic RW2, and Fujifilm RAF containers, only tiles,
/// strips, `0x4000` packets, or rows intersecting `rect` are read and decoded.
/// Canon CR2 decodes under `budget` and crops to `rect`.
pub fn decode_camera_raw_roi_source<S: ByteSource + ?Sized>(
    source: &S,
    rect: (u32, u32, u32, u32),
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    budget.validate()?;
    let (rx, ry, rw, rh) = rect;
    if rw == 0 || rh == 0 {
        return Err(ImgError::malformed(
            "camera RAW ROI width and height must be strictly positive",
            None,
        ));
    }
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let plan = inspect_camera_raw_source(&metered, budget)?;
    let rx_end = rx.checked_add(rw).ok_or_else(|| {
        ImgError::overflow("raw_roi_x_end", Some(u64::from(rx)), Some(u64::from(rw)))
    })?;
    let ry_end = ry.checked_add(rh).ok_or_else(|| {
        ImgError::overflow("raw_roi_y_end", Some(u64::from(ry)), Some(u64::from(rh)))
    })?;
    if rx_end > plan.metadata.width || ry_end > plan.metadata.height {
        return Err(ImgError::malformed_bounds(
            "camera RAW ROI exceeds decoded mosaic dimensions",
            None,
            u64::from(plan.metadata.width.max(plan.metadata.height)),
            u64::from(rx_end.max(ry_end)),
        ));
    }
    let src: &dyn ByteSource = &metered;
    let already_read = metered.meter().bytes_read();
    let full = match plan.kind {
        RawPlanKind::Cr3(p) => {
            return cr3::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Nef(p) => {
            return nef::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Arw(p) => {
            return arw::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Orf(p) => {
            return orf::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Rw2(p) => {
            return rw2::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Raf(p) => {
            return raf::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Pef(p) => {
            return pef::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Srw(p) => {
            return srw::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::ThreeFr(p) => {
            return three_fr::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Mos(p) => {
            return mos::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Erf(p) => {
            return erf::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Mrw(p) => {
            return mrw::decode_roi(src, &plan.metadata, &p, rect, already_read, budget);
        }
        RawPlanKind::Cr2(p) => {
            let projected_reads = already_read.saturating_add(p.remaining_payload_bytes());
            budget.check_bytes_read(projected_reads)?;
            cr2::decode(src, &plan.metadata, p, budget)?
        }
    };
    let crop = CropRect {
        left: rx,
        top: ry,
        width: rw,
        height: rh,
    };
    let (cfa, xp) = shift_cfa_for_crop(
        plan.metadata.cfa_pattern,
        plan.metadata.xtrans_pattern,
        crop,
    )?;
    let cropped = crop_samples(
        full.samples,
        plan.metadata.width,
        plan.metadata.height,
        Some(crop),
        budget,
    )?;
    let mut roi_meta = plan.metadata;
    roi_meta.width = rw;
    roi_meta.height = rh;
    roi_meta.cfa_pattern = cfa;
    roi_meta.xtrans_pattern = xp;
    build_mosaic(&roi_meta, cropped, full.capabilities.seek_tier, None)
}

/// Decode a vendor camera RAW container from an in-memory byte slice.
pub fn decode_camera_raw(src: &[u8], budget: &ResourceBudget) -> ImgResult<CameraRawImage> {
    decode_camera_raw_with_simd(src, budget, false)
}

/// Decode a vendor camera RAW container from an in-memory byte slice with explicit runtime SIMD
/// opt-in (see [`decode_camera_raw_source_with_simd`]).
pub fn decode_camera_raw_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<CameraRawImage> {
    budget.validate()?;
    budget.check_bytes_read(src.len() as u64)?;
    decode_camera_raw_source_with_simd(&SliceSource::new(src), budget, simd_enabled)
}

fn default_lossless_dng_options(width: u32) -> DngWriteOptions {
    DngWriteOptions {
        compression: DngCompression::LosslessJpeg,
        ljpeg_predictor: 1,
        ljpeg_two_component: width.is_multiple_of(2),
        ljpeg_point_transform: 0,
        ..DngWriteOptions::default()
    }
}

fn shift_bayer_quad(quad: [f32; 4], dx: u32, dy: u32) -> [f32; 4] {
    let sx = (dx & 1) as usize;
    let sy = (dy & 1) as usize;
    [
        quad[sy * 2 + sx],
        quad[sy * 2 + (sx ^ 1)],
        quad[(sy ^ 1) * 2 + sx],
        quad[(sy ^ 1) * 2 + (sx ^ 1)],
    ]
}

fn synthesize_unique_camera_model(
    make: Option<&str>,
    model: Option<&str>,
    explicit: Option<&str>,
) -> Option<String> {
    if let Some(ucm) = explicit {
        return Some(ucm.to_owned());
    }
    match (make, model) {
        (Some(mk), Some(md)) => {
            if md.len() >= mk.len()
                && md.is_char_boundary(mk.len())
                && md[..mk.len()].eq_ignore_ascii_case(mk)
            {
                Some(md.to_owned())
            } else {
                Some(format!("{mk} {md}"))
            }
        }
        (None, Some(md)) => Some(md.to_owned()),
        (Some(mk), None) => Some(mk.to_owned()),
        (None, None) => None,
    }
}

/// Convert a decoded Bayer or 6×6 X-Trans [`CameraRawImage`] into a lossless DNG 1.4/1.7 byte
/// stream using explicit [`DngWriteOptions`], preserving the decoded sensor mosaic and calibrated
/// metadata (`Make`, `Model`, `UniqueCameraModel`, `Orientation`, `BlackLevel`, `WhiteLevel`,
/// `AsShotNeutral`, `ColorMatrix1`, `CalibrationIlluminant1`, `ActiveArea`, and `DefaultCrop`).
///
/// Rejects lossy `ljpeg_point_transform != 0`, unsupported CFA layouts (such as `FourColor`), and
/// metadata/mosaic dimension, bit-depth, or CFA mismatches. Because DNG 1.4 stores a single scalar
/// `WhiteLevel` for CFA (`SamplesPerPixel = 1`), non-uniform per-channel white levels
/// (such as Sony RGB `0x787F`) are collapsed to the conservative floored minimum across the four
/// channels without altering any pixel sample. When `active_area` has a non-zero `left` or `top`
/// origin, the written `CFAPattern` (2×2 Bayer or 6×6 X-Trans) and `BlackLevel` are shifted to
/// anchor at `ActiveArea`'s top-left corner per the DNG specification.
pub fn raw_to_dng_with_options(
    raw: &CameraRawImage,
    options: &DngWriteOptions,
) -> ImgResult<Vec<u8>> {
    raw_to_dng_with_options_inner(raw, options, None)
}

fn raw_to_dng_with_options_inner(
    raw: &CameraRawImage,
    options: &DngWriteOptions,
    budget: Option<(&ResourceBudget, u64)>,
) -> ImgResult<Vec<u8>> {
    if options.compression == DngCompression::LosslessJpeg && options.ljpeg_point_transform != 0 {
        return Err(ImgError::malformed(
            "lossless RAW-to-DNG conversion requires ljpeg_point_transform == 0",
            None,
        ));
    }
    let meta = &raw.metadata;
    let mosaic = &raw.mosaic;
    if meta.width != mosaic.width() || meta.height != mosaic.height() {
        return Err(ImgError::malformed(
            format!(
                "RAW metadata dimensions ({}x{}) do not match mosaic ({}x{})",
                meta.width,
                meta.height,
                mosaic.width(),
                mosaic.height()
            ),
            None,
        ));
    }
    if meta.bit_depth != mosaic.bit_depth() {
        return Err(ImgError::malformed(
            format!(
                "RAW metadata bit depth ({}) does not match mosaic ({})",
                meta.bit_depth.bits(),
                mosaic.bit_depth().bits()
            ),
            None,
        ));
    }
    let mosaic_pattern = mosaic.pattern()?;
    if meta.cfa_pattern != mosaic_pattern {
        return Err(ImgError::malformed(
            format!(
                "RAW metadata CFA pattern ({:?}) does not match mosaic ({:?})",
                meta.cfa_pattern, mosaic_pattern
            ),
            None,
        ));
    }
    let mut dng_meta = DngMetadata::from_mosaic(mosaic)?;
    let (mut cfa, mut black_level) = (mosaic_pattern, meta.black_level.or(dng_meta.black_level));
    let mut xtrans = mosaic.xtrans_pattern();
    if mosaic_pattern == CfaPattern::XTrans6x6
        && let (Some(mx), Some(bx)) = (meta.xtrans_pattern, xtrans)
        && mx != bx
    {
        return Err(ImgError::malformed(
            "RAW metadata X-Trans 6x6 pattern does not match mosaic",
            None,
        ));
    }
    if let Some([top, left, _, _]) = meta.active_area {
        if cfa == CfaPattern::XTrans6x6 {
            if left != 0 || top != 0 {
                xtrans = Some(xtrans.unwrap_or(XTransPattern::STANDARD).shifted(left, top));
                if (top & 1) != 0 {
                    black_level = black_level.map(|mut q| {
                        q.swap(1, 2);
                        q
                    });
                }
            }
        } else if ((left | top) & 1) != 0 {
            cfa = shift_bayer_pattern(cfa, left, top)?;
            black_level = black_level.map(|q| shift_bayer_quad(q, left, top));
        }
    }
    let white_level = match meta.white_level {
        Some(wl) => {
            let mut min_w = f32::INFINITY;
            for v in wl {
                if !v.is_finite() || v < 0.0 || v > u32::MAX as f32 {
                    return Err(ImgError::malformed(
                        "RAW WhiteLevel must be finite and in 0..=u32::MAX for DNG conversion",
                        None,
                    ));
                }
                min_w = min_w.min(v);
            }
            Some([min_w.floor(); 4])
        }
        None => dng_meta.white_level,
    };
    dng_meta.dng_version = options.dng_version;
    dng_meta.make = meta.make.clone();
    dng_meta.model = meta.model.clone();
    dng_meta.unique_camera_model = synthesize_unique_camera_model(
        meta.make.as_deref(),
        meta.model.as_deref(),
        meta.unique_camera_model.as_deref(),
    );
    dng_meta.active_area = meta.active_area;
    dng_meta.default_crop = meta.default_crop;
    dng_meta.orientation = meta.orientation;
    dng_meta.cfa_pattern = cfa;
    dng_meta.xtrans_pattern = xtrans;
    dng_meta.compression = options.compression;
    dng_meta.predictor = options.tiff_predictor;
    dng_meta.endianness = options.endianness;
    dng_meta.black_level = black_level;
    dng_meta.white_level = white_level;
    if let Some(neutral) = meta.as_shot_neutral {
        dng_meta.as_shot_neutral = Some(neutral);
    }
    if let Some(cm1) = meta.color_matrix_1 {
        dng_meta.color_matrix_1 = Some(cm1);
    }
    if let Some(illum) = meta.calibration_illuminant1 {
        dng_meta.calibration_illuminant1 = Some(illum);
    }
    encode_dng_with_cfa(mosaic, cfa, &dng_meta, options, budget)
}

/// Convert a decoded Bayer [`CameraRawImage`] into a lossless LJPEG-92 DNG 1.4 byte stream
/// (`Pt = 0`, predictor `1`, 2-component interleaved for even widths).
pub fn raw_mosaic_to_dng(raw: &CameraRawImage) -> ImgResult<Vec<u8>> {
    let options = default_lossless_dng_options(raw.mosaic.width());
    raw_to_dng_with_options(raw, &options)
}

fn decode_vendor_only(
    src: &[u8],
    expected: CameraRawFormat,
    fn_name: &str,
    label: &str,
    budget: &ResourceBudget,
) -> ImgResult<CameraRawImage> {
    if let Some(fmt) = sniff_camera_raw(src)
        && fmt != expected
    {
        return Err(ImgError::unsupported(
            format!("{fn_name} expected {label} input, got {}", fmt.as_str()),
            Some(0),
        ));
    }
    let raw = decode_camera_raw(src, budget)?;
    if raw.metadata.format != expected {
        return Err(ImgError::unsupported(
            format!(
                "{fn_name} expected {label} input, got {}",
                raw.metadata.format.as_str()
            ),
            Some(0),
        ));
    }
    Ok(raw)
}

fn vendor_raw_to_dng_with_options(
    src: &[u8],
    expected: CameraRawFormat,
    fn_name: &str,
    label: &str,
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    if options.compression == DngCompression::LosslessJpeg && options.ljpeg_point_transform != 0 {
        return Err(ImgError::malformed(
            "lossless RAW-to-DNG conversion requires ljpeg_point_transform == 0",
            None,
        ));
    }
    if let Some((tw, th)) = options.tile_size {
        if tw == 0 || th == 0 {
            return Err(ImgError::malformed(
                "DNG tile dimensions must be strictly positive",
                None,
            ));
        }
        check_mosaic_bytes(tw, th, budget)?;
    }
    let raw = decode_vendor_only(src, expected, fn_name, label, budget)?;
    let mosaic_bytes = (raw.mosaic.samples.len() as u64).saturating_mul(2);
    if let Some((tw, th)) = options.tile_size {
        let tile_bytes = check_mosaic_bytes(tw, th, budget)?;
        let tiles = u64::from(raw.metadata.width.div_ceil(tw))
            .saturating_mul(u64::from(raw.metadata.height.div_ceil(th)));
        budget.check_tile_count(tiles)?;
        budget.check_alloc_bytes(mosaic_bytes.saturating_add(tile_bytes))?;
    }
    if options.compression == DngCompression::Uncompressed {
        budget.check_alloc_bytes(mosaic_bytes.saturating_mul(2))?;
    }
    let encoded = raw_to_dng_with_options_inner(&raw, options, Some((budget, mosaic_bytes)))?;
    budget.check_alloc_bytes(mosaic_bytes.saturating_add(encoded.len() as u64))?;
    Ok(encoded)
}

fn vendor_raw_to_dng(
    src: &[u8],
    expected: CameraRawFormat,
    fn_name: &str,
    label: &str,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    let raw = decode_vendor_only(src, expected, fn_name, label, budget)?;
    let mosaic_bytes = (raw.mosaic.samples.len() as u64).saturating_mul(2);
    let options = default_lossless_dng_options(raw.mosaic.width());
    let encoded = raw_to_dng_with_options_inner(&raw, &options, Some((budget, mosaic_bytes)))?;
    budget.check_alloc_bytes(mosaic_bytes.saturating_add(encoded.len() as u64))?;
    Ok(encoded)
}

/// Decode a Sony ARW / SR2 container under `budget` and encode it as a lossless DNG 1.4/1.7
/// byte stream with explicit [`DngWriteOptions`].
pub fn arw_to_dng_with_options(
    src: &[u8],
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng_with_options(
        src,
        CameraRawFormat::Arw,
        "arw_to_dng",
        "Sony ARW",
        options,
        budget,
    )
}

/// Decode a Sony ARW / SR2 container under `budget` and encode it as a lossless LJPEG-92 DNG 1.4
/// byte stream preserving its decoded mosaic and calibrated metadata.
pub fn arw_to_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng(src, CameraRawFormat::Arw, "arw_to_dng", "Sony ARW", budget)
}

/// Decode a Fujifilm RAF container (Bayer or 6×6 X-Trans) under `budget` and encode it as a
/// lossless DNG 1.4/1.7 byte stream with explicit [`DngWriteOptions`], writing a 2×2 Bayer or
/// 6×6 X-Trans `CFAPattern` (`33421`/`33422`).
pub fn raf_to_dng_with_options(
    src: &[u8],
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng_with_options(
        src,
        CameraRawFormat::Raf,
        "raf_to_dng",
        "Fujifilm RAF",
        options,
        budget,
    )
}

/// Decode a Fujifilm RAF container (Bayer or 6×6 X-Trans) under `budget` and encode it as a
/// lossless LJPEG-92 DNG 1.4 byte stream preserving its decoded mosaic and calibrated metadata.
pub fn raf_to_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng(
        src,
        CameraRawFormat::Raf,
        "raf_to_dng",
        "Fujifilm RAF",
        budget,
    )
}

/// Decode a Nikon NEF container under `budget` and encode it as a lossless DNG 1.4/1.7 byte
/// stream with explicit [`DngWriteOptions`].
pub fn nef_to_dng_with_options(
    src: &[u8],
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng_with_options(
        src,
        CameraRawFormat::Nef,
        "nef_to_dng",
        "Nikon NEF",
        options,
        budget,
    )
}

/// Decode a Nikon NEF container under `budget` and encode it as a lossless LJPEG-92 DNG 1.4
/// byte stream preserving its decoded mosaic and calibrated metadata.
pub fn nef_to_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng(src, CameraRawFormat::Nef, "nef_to_dng", "Nikon NEF", budget)
}

/// Decode a Canon CR3 container under `budget` and encode it as a lossless DNG 1.4/1.7 byte
/// stream with explicit [`DngWriteOptions`].
pub fn cr3_to_dng_with_options(
    src: &[u8],
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng_with_options(
        src,
        CameraRawFormat::Cr3,
        "cr3_to_dng",
        "Canon CR3",
        options,
        budget,
    )
}

/// Decode a Canon CR3 container under `budget` and encode it as a lossless LJPEG-92 DNG 1.4
/// byte stream preserving its decoded mosaic and calibrated metadata.
pub fn cr3_to_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng(src, CameraRawFormat::Cr3, "cr3_to_dng", "Canon CR3", budget)
}

/// Decode an Olympus / OM System ORF container under `budget` and encode it as a lossless
/// DNG 1.4/1.7 byte stream with explicit [`DngWriteOptions`].
pub fn orf_to_dng_with_options(
    src: &[u8],
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng_with_options(
        src,
        CameraRawFormat::Orf,
        "orf_to_dng",
        "Olympus ORF",
        options,
        budget,
    )
}

/// Decode an Olympus / OM System ORF container under `budget` and encode it as a lossless
/// LJPEG-92 DNG 1.4 byte stream preserving its decoded mosaic and calibrated metadata.
pub fn orf_to_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng(
        src,
        CameraRawFormat::Orf,
        "orf_to_dng",
        "Olympus ORF",
        budget,
    )
}

/// Decode a Panasonic RW2 container under `budget` and encode it as a lossless DNG 1.4/1.7 byte
/// stream with explicit [`DngWriteOptions`].
pub fn rw2_to_dng_with_options(
    src: &[u8],
    options: &DngWriteOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng_with_options(
        src,
        CameraRawFormat::Rw2,
        "rw2_to_dng",
        "Panasonic RW2",
        options,
        budget,
    )
}

/// Decode a Panasonic RW2 container under `budget` and encode it as a lossless LJPEG-92 DNG 1.4
/// byte stream preserving its decoded mosaic and calibrated metadata.
pub fn rw2_to_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    vendor_raw_to_dng(
        src,
        CameraRawFormat::Rw2,
        "rw2_to_dng",
        "Panasonic RW2",
        budget,
    )
}

macro_rules! define_vendor_to_dng {
    ($fn_name:ident, $fn_opts:ident, $fmt:expr, $label:literal) => {
        #[doc = concat!("Decode a ", $label, " container under `budget` and encode it as a lossless DNG 1.4/1.7 byte stream with explicit [`DngWriteOptions`].")]
        pub fn $fn_opts(
            src: &[u8],
            options: &DngWriteOptions,
            budget: &ResourceBudget,
        ) -> ImgResult<Vec<u8>> {
            vendor_raw_to_dng_with_options(src, $fmt, stringify!($fn_name), $label, options, budget)
        }

        #[doc = concat!("Decode a ", $label, " container under `budget` and encode it as a lossless LJPEG-92 DNG 1.4 byte stream preserving its decoded mosaic and calibrated metadata.")]
        pub fn $fn_name(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
            vendor_raw_to_dng(src, $fmt, stringify!($fn_name), $label, budget)
        }
    };
}

define_vendor_to_dng!(
    cr2_to_dng,
    cr2_to_dng_with_options,
    CameraRawFormat::Cr2,
    "Canon CR2"
);
define_vendor_to_dng!(
    pef_to_dng,
    pef_to_dng_with_options,
    CameraRawFormat::Pef,
    "Pentax PEF"
);
define_vendor_to_dng!(
    srw_to_dng,
    srw_to_dng_with_options,
    CameraRawFormat::Srw,
    "Samsung SRW"
);
define_vendor_to_dng!(
    rwl_to_dng,
    rwl_to_dng_with_options,
    CameraRawFormat::Rwl,
    "Leica RWL"
);
define_vendor_to_dng!(
    three_fr_to_dng,
    three_fr_to_dng_with_options,
    CameraRawFormat::ThreeFr,
    "Hasselblad 3FR"
);
define_vendor_to_dng!(
    mos_to_dng,
    mos_to_dng_with_options,
    CameraRawFormat::Mos,
    "Leaf MOS"
);
define_vendor_to_dng!(
    erf_to_dng,
    erf_to_dng_with_options,
    CameraRawFormat::Erf,
    "Epson ERF"
);
define_vendor_to_dng!(
    mrw_to_dng,
    mrw_to_dng_with_options,
    CameraRawFormat::Mrw,
    "Minolta MRW"
);

struct RawPlan {
    metadata: CameraRawMetadata,
    kind: RawPlanKind,
}

enum RawPlanKind {
    Cr2(cr2::Cr2Plan),
    Cr3(cr3::Cr3Plan),
    Nef(nef::NefPlan),
    Arw(arw::ArwPlan),
    Orf(orf::OrfPlan),
    Rw2(rw2::Rw2Plan),
    Raf(raf::RafPlan),
    Pef(pef::PefPlan),
    Srw(srw::SrwPlan),
    ThreeFr(three_fr::ThreeFrPlan),
    Mos(mos::MosPlan),
    Erf(erf::ErfPlan),
    Mrw(mrw::MrwPlan),
}

impl RawPlanKind {
    fn remaining_payload_bytes(&self) -> u64 {
        match self {
            Self::Cr2(p) => p.remaining_payload_bytes(),
            Self::Cr3(p) => p.payload_bytes(),
            Self::Nef(p) => p.payload_bytes(),
            Self::Arw(p) => p.payload_bytes(),
            Self::Orf(p) => p.payload_bytes(),
            Self::Rw2(p) => p.payload_bytes(),
            Self::Raf(p) => p.payload_bytes(),
            Self::Pef(p) => p.payload_bytes(),
            Self::Srw(p) => p.payload_bytes(),
            Self::ThreeFr(p) => p.payload_bytes(),
            Self::Mos(p) => p.payload_bytes(),
            Self::Erf(p) => p.payload_bytes(),
            Self::Mrw(p) => p.payload_bytes(),
        }
    }
}

fn inspect_camera_raw_source(
    source: &dyn ByteSource,
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let source_len = source.len();
    if let Some(len) = source_len
        && len < 8
    {
        return Err(ImgError::malformed_bounds(
            "camera RAW container smaller than 8-byte header",
            Some(0),
            8,
            len,
        ));
    }
    let mut hdr = [0u8; 8];
    source.read_exact_at(0, &mut hdr)?;

    if &hdr[0..8] == b"FUJIFILM" {
        return raf::inspect(source, hdr, budget);
    }
    if &hdr[4..8] == b"ftyp" {
        return cr3::inspect(source, hdr, budget);
    }
    if &hdr[0..4] == b"\0MRM" {
        return mrw::inspect(source, hdr, budget);
    }

    let big_endian = match &hdr[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => {
            return Err(ImgError::malformed(
                "unrecognized camera RAW container header",
                Some(0),
            ));
        }
    };
    let version = read_u16_from(&hdr[2..4], big_endian);
    let first_ifd = u64::from(read_u32_from(&hdr[4..8], big_endian));

    match (big_endian, version) {
        (false, 0x4F52 | 0x5352) | (true, 0x4F52) => {
            orf::inspect(source, big_endian, version == 0x5352, first_ifd, budget)
        }
        (_, 0x0055) => rw2::inspect(source, big_endian, first_ifd, budget),
        (_, 42) => inspect_tiff42_raw(source, big_endian, first_ifd, budget),
        _ => Err(ImgError::unsupported(
            format!("unsupported camera RAW TIFF magic 0x{version:04X}"),
            Some(2),
        )),
    }
}

fn inspect_tiff42_raw<S: ByteSource + ?Sized>(
    source: &S,
    big_endian: bool,
    first_ifd: u64,
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let source_len = source.len();
    let mut ext = [0u8; 8];
    let mut ext_len = 0usize;
    let can_read_cr2 = source_len.is_none_or(|len| len >= 16);
    if can_read_cr2 {
        source.read_exact_at(8, &mut ext)?;
        ext_len = 8;
        if is_cr2_signature(&ext[0..4], first_ifd) {
            if ext[2] != 2 || ext[3] != 0 {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported Canon CR2 header version {}.{} (expected 2.0)",
                        ext[2], ext[3]
                    ),
                    Some(10),
                ));
            }
            let raw_ifd_offset = u64::from(read_u32_from(&ext[4..8], big_endian));
            return cr2::inspect_with_header(source, big_endian, first_ifd, raw_ifd_offset, budget);
        }
    } else if let Some(len) = source_len
        && len >= 12
    {
        source.read_exact_at(8, &mut ext[..4])?;
        ext_len = 4;
        if is_cr2_signature(&ext[0..4], first_ifd) {
            return Err(ImgError::malformed_bounds(
                "truncated Canon CR2 16-byte header",
                Some(0),
                16,
                len,
            ));
        }
    }

    // Reuse the peeked `8..8+ext_len` bytes so classic TIFFs with `first_ifd == 8` do not
    // incur a duplicate read against `MeteredSource`.
    let cached = CachedSpanSource::new(source, 8, &ext[..ext_len]);
    let ctx = TiffReaderCtx {
        source: &cached as &dyn ByteSource,
        header_bytes: 8,
        source_len,
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    reject_dng_version(&walk)?;

    let fmt = classify_walked_tiff(&ctx, &walk)?;
    match fmt {
        CameraRawFormat::Cr2 => cr2::inspect_walked(&ctx, &mut walk, None),
        CameraRawFormat::Nef => nef::inspect_walked(&ctx, &mut walk),
        CameraRawFormat::Arw => arw::inspect_walked(&ctx, &mut walk),
        CameraRawFormat::Pef => pef::inspect_walked(&ctx, &mut walk),
        CameraRawFormat::Srw => srw::inspect_walked(&ctx, &mut walk),
        CameraRawFormat::ThreeFr => three_fr::inspect_walked(&ctx, &mut walk),
        CameraRawFormat::Mos => mos::inspect_walked(&ctx, &mut walk),
        CameraRawFormat::Erf => erf::inspect_walked(&ctx, &mut walk),
        _ => Err(ImgError::unsupported(
            "TIFF container is not a recognized vendor camera RAW format",
            Some(0),
        )),
    }
}

fn classify_walked_tiff<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &TiffWalk,
) -> ImgResult<CameraRawFormat> {
    let mut saw_cr2 = false;
    let mut saw_nef = false;
    let mut saw_sony = false;
    let mut saw_sony_alt = false;
    let mut saw_leaf_tag = false;
    let mut saw_leaf_comp = false;
    let mut saw_srw_comp = false;
    let mut saw_pef_comp = false;
    let mut saw_packed_or_32773 = false;
    let mut saw_cfa = false;
    let mut saw_cfa_tag = false;

    for (_, ifd) in &walk.ifds {
        let tags = &ifd.raw_tags;
        if tags.contains_key(&TAG_CR2_SLICE_INFO) {
            saw_cr2 = true;
        }
        if tags.contains_key(&TAG_NEF_COMPRESSION) || tags.contains_key(&TAG_NEF_LINEARIZATION) {
            saw_nef = true;
        }
        if tags.contains_key(&TAG_SONY_RAW_FILE_TYPE)
            || tags.contains_key(&TAG_SONY_TONE_CURVE)
            || tags.contains_key(&TAG_SONY_RAW_IMAGE_SIZE)
            || tags.contains_key(&TAG_SONY_SR2_SUBIFD_OFFSET)
            || tags.contains_key(&TAG_SONY_SR2_SUBIFD_LENGTH)
            || tags.contains_key(&TAG_SONY_SR2_SUBIFD_KEY)
            || tags.contains_key(&TAG_SONY_BLACK_LEVEL)
            || tags.contains_key(&TAG_SONY_WB_RGGB)
            || tags.contains_key(&TAG_SONY_CROP_TOP_LEFT)
            || tags.contains_key(&TAG_SONY_CROP_SIZE)
            || tags.contains_key(&TAG_SONY_WHITE_LEVEL)
        {
            saw_sony = true;
        }
        if tags.contains_key(&TAG_LEAF_DATA) {
            saw_leaf_tag = true;
        }
        if tags.contains_key(&TAG_CFA_PATTERN) {
            saw_cfa_tag = true;
        }
        if let Some(c) = ctx.optional_tag_u64(ifd, TAG_COMPRESSION)? {
            match c {
                COMPRESSION_NIKON_NEF => saw_nef = true,
                COMPRESSION_SONY_ARW => saw_sony = true,
                COMPRESSION_SONY_ARW_V2_ALT => saw_sony_alt = true,
                COMPRESSION_LEAF_MOS => saw_leaf_comp = true,
                COMPRESSION_SAMSUNG_SRW_V1 | COMPRESSION_SAMSUNG_SRW_V2 => saw_srw_comp = true,
                COMPRESSION_PENTAX_PEF => saw_pef_comp = true,
                COMPRESSION_PACKED_RAW | COMPRESSION_PACKBITS_OR_RAW => saw_packed_or_32773 = true,
                _ => {}
            }
        }
        if ctx.optional_tag_u64(ifd, TAG_PHOTOMETRIC)? == Some(PHOTOMETRIC_CFA) {
            saw_cfa = true;
        }
    }

    if saw_cr2 {
        return Ok(CameraRawFormat::Cr2);
    }
    if saw_nef {
        return Ok(CameraRawFormat::Nef);
    }
    if saw_sony {
        return Ok(CameraRawFormat::Arw);
    }
    if saw_leaf_tag && (saw_leaf_comp || saw_cfa) {
        return Ok(CameraRawFormat::Mos);
    }
    let needs_make = saw_sony_alt
        || saw_cfa
        || saw_srw_comp
        || saw_pef_comp
        || (saw_cfa_tag && saw_packed_or_32773);
    let mut make_hint = None;
    if needs_make {
        for (_, ifd) in &walk.ifds {
            if let Some(make) = ctx.read_optional_ascii(ifd, TAG_MAKE)?
                && let Some(hint) = classify_tiff_make(&make)
            {
                make_hint = Some(hint);
                break;
            }
        }
    }
    if saw_sony_alt && make_hint == Some(CameraRawFormat::Arw) {
        Ok(CameraRawFormat::Arw)
    } else if saw_pef_comp && make_hint == Some(CameraRawFormat::Pef) {
        Ok(CameraRawFormat::Pef)
    } else if make_hint == Some(CameraRawFormat::Srw)
        && (saw_srw_comp || (saw_cfa_tag && saw_packed_or_32773))
    {
        Ok(CameraRawFormat::Srw)
    } else if saw_cfa && let Some(fmt) = make_hint {
        Ok(fmt)
    } else {
        Err(ImgError::unsupported(
            "TIFF container is not a recognized vendor camera RAW format (expected CR2, NEF, ARW, PEF, SRW, 3FR, MOS, or ERF)",
            Some(0),
        ))
    }
}

/// Prefix-only [`ByteSource`] reporting unknown total length so out-of-prefix payload
/// offsets are not rejected as truncated during streaming prefix preflight.
struct PrefixByteSource<'a>(&'a [u8]);

impl ByteSource for PrefixByteSource<'_> {
    fn len(&self) -> Option<u64> {
        None
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= self.0.len() {
            return Ok(0);
        }
        let avail = &self.0[off..];
        let n = avail.len().min(dst.len());
        dst[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }
}

/// [`ByteSource`] overlay that serves a single already-peeked `[base, base + data.len())`
/// span from memory so `MeteredSource` is not charged twice for header/SOF3 peeks.
pub(super) struct CachedSpanSource<'a, S: ByteSource + ?Sized> {
    inner: &'a S,
    base: u64,
    data: &'a [u8],
}

impl<'a, S: ByteSource + ?Sized> CachedSpanSource<'a, S> {
    pub(super) fn new(inner: &'a S, base: u64, data: &'a [u8]) -> Self {
        Self { inner, base, data }
    }
}

impl<S: ByteSource + ?Sized> ByteSource for CachedSpanSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.inner.len()
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if self.data.is_empty() || dst.is_empty() {
            return self.inner.read_at(offset, dst);
        }
        let end = self.base.saturating_add(self.data.len() as u64);
        if offset >= self.base && offset < end {
            let start = (offset - self.base) as usize;
            let avail = &self.data[start..];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            return Ok(n);
        }
        if offset < self.base {
            let cap = usize::try_from(self.base - offset)
                .unwrap_or(usize::MAX)
                .min(dst.len());
            return self.inner.read_at(offset, &mut dst[..cap]);
        }
        self.inner.read_at(offset, dst)
    }
}

/// Bounded window over an underlying [`ByteSource`] (used for RAF embedded TIFF containers).
pub(super) struct SubSliceSource<'a, S: ByteSource + ?Sized> {
    inner: &'a S,
    base: u64,
    len: u64,
}

impl<'a, S: ByteSource + ?Sized> SubSliceSource<'a, S> {
    pub(super) fn new(inner: &'a S, base: u64, len: u64) -> Self {
        Self { inner, base, len }
    }
}

impl<S: ByteSource + ?Sized> ByteSource for SubSliceSource<'_, S> {
    fn len(&self) -> Option<u64> {
        // Propagate unknown backing length so `read_chunk_bytes` probes before allocating
        // during incomplete prefix preflight; `read_at` still clamps strictly to `self.len`.
        self.inner.len().map(|_| self.len)
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if offset >= self.len {
            return Ok(0);
        }
        let rem = self.len - offset;
        let cap = usize::try_from(rem).unwrap_or(usize::MAX).min(dst.len());
        let abs = self.base.checked_add(offset).ok_or_else(|| {
            ImgError::overflow("raw_subslice_offset", Some(self.base), Some(offset))
        })?;
        self.inner.read_at(abs, &mut dst[..cap])
    }
}

/// Unstuffed left-aligned `u64`-buffered MSB-first bit reader with strict EOF detection.
pub(super) struct MsbBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Valid bits occupy the top `bits_left` positions; lower `64 - bits_left` bits are always `0`.
    buf: u64,
    bits_left: u32,
    label: &'static str,
}

impl<'a> MsbBitReader<'a> {
    pub(super) fn new(data: &'a [u8], label: &'static str) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits_left: 0,
            label,
        }
    }

    #[cold]
    #[inline(never)]
    fn err_truncated(&self) -> ImgError {
        ImgError::malformed(
            format!("truncated {} bitstream", self.label),
            Some(self.pos as u64),
        )
    }

    #[cold]
    #[inline(never)]
    fn err_bit_count(&self, count: u8) -> ImgError {
        ImgError::malformed(
            format!("{} bit count {count} exceeds 32", self.label),
            Some(self.pos as u64),
        )
    }

    #[cold]
    #[inline(never)]
    fn err_unary(&self, max_zeros: u32) -> ImgError {
        if self.bits_left > max_zeros {
            ImgError::malformed(
                format!(
                    "{} Golomb-Rice zero run exceeds limit {max_zeros}",
                    self.label
                ),
                Some(self.pos as u64),
            )
        } else {
            self.err_truncated()
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_tail(&mut self) {
        while self.bits_left <= 56 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << (56 - self.bits_left);
            self.pos += 1;
            self.bits_left += 8;
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn refill(&mut self) {
        if self.bits_left <= 56 {
            if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
                let word = u64::from_be_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let take = (64 - self.bits_left) >> 3;
                let added = take * 8;
                let masked = word & (!0u64 << (64 - added));
                self.buf |= masked >> self.bits_left;
                self.pos += take as usize;
                self.bits_left += added;
                return;
            }
            self.refill_tail();
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn peek_buf(&mut self, min_bits: u32) -> (u64, u32) {
        if self.bits_left < min_bits {
            self.refill();
        }
        (self.buf, self.bits_left)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn consume(&mut self, n: u32) {
        debug_assert!(n <= self.bits_left && n < 64);
        self.buf <<= n;
        self.bits_left -= n;
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn read_bit(&mut self) -> ImgResult<u8> {
        if self.bits_left == 0 {
            self.refill();
            if self.bits_left == 0 {
                return Err(self.err_truncated());
            }
        }
        let bit = (self.buf >> 63) as u8;
        self.buf <<= 1;
        self.bits_left -= 1;
        Ok(bit)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn read_bits(&mut self, count: u8) -> ImgResult<u32> {
        if count == 0 {
            return Ok(0);
        }
        let n = u32::from(count);
        if n > 32 {
            return Err(self.err_bit_count(count));
        }
        if self.bits_left < n {
            self.refill();
            if self.bits_left < n {
                return Err(self.err_truncated());
            }
        }
        let val = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.bits_left -= n;
        Ok(val)
    }

    /// Count consecutive `0` bits and consume the terminating `1` bit, rejecting runs strictly
    /// longer than `max_zeros` (requires `max_zeros <= 56`, matching `refill()`'s 57-bit floor)
    /// or premature EOF.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn read_unary_zeros(&mut self, max_zeros: u32) -> ImgResult<u32> {
        debug_assert!(max_zeros <= 56);
        let mut zeros = self.buf.leading_zeros();
        if zeros >= self.bits_left && self.bits_left <= max_zeros {
            self.refill();
            zeros = self.buf.leading_zeros();
        }
        if zeros <= max_zeros && zeros < self.bits_left {
            let take = zeros + 1;
            self.buf <<= take;
            self.bits_left -= take;
            return Ok(zeros);
        }
        Err(self.err_unary(max_zeros))
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn data(&self) -> &'a [u8] {
        self.data
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn state(&self) -> (usize, u64, u32) {
        (self.pos, self.buf, self.bits_left)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn set_state(&mut self, pos: usize, buf: u64, bits_left: u32) {
        debug_assert!(pos <= self.data.len() && bits_left <= 64);
        self.pos = pos;
        self.buf = if bits_left == 0 {
            0
        } else {
            buf & (!0u64 << (64 - bits_left))
        };
        self.bits_left = bits_left;
    }

    #[inline]
    pub(super) fn remaining_bytes(&self) -> usize {
        self.data.len().saturating_sub(self.pos) + (self.bits_left as usize) / 8
    }

    #[inline]
    pub(super) fn remaining_all_zero(&self, max_pad_bytes: usize) -> bool {
        self.remaining_bytes() <= max_pad_bytes
            && self.buf == 0
            && self.data[self.pos..].iter().all(|&b| b == 0)
    }
}

pub(super) struct TiffWalk {
    /// All parsed top-level IFDs and SubIFDs paired with their file offset (`ifds[0]` is IFD0).
    pub(super) ifds: Vec<(u64, ParsedIfd)>,
    pub(super) guard: CycleGuard,
    pub(super) total_entries: u32,
    pub(super) metadata_bytes: u64,
    pub(super) frames: u32,
}

impl TiffWalk {
    pub(super) fn ifd0(&self) -> &ParsedIfd {
        &self.ifds[0].1
    }

    pub(super) fn find_by_offset(&self, offset: u64) -> Option<usize> {
        self.ifds.iter().position(|(off, _)| *off == offset)
    }
}

pub(super) fn reject_dng_version(walk: &TiffWalk) -> ImgResult<()> {
    if walk
        .ifds
        .iter()
        .any(|(_, ifd)| ifd.raw_tags.contains_key(&TAG_DNG_VERSION))
    {
        return Err(ImgError::unsupported(
            "DNG container should be decoded via decode_dng rather than decode_camera_raw",
            Some(0),
        ));
    }
    Ok(())
}

pub(super) fn walk_tiff_ifds<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    first_ifd: u64,
) -> ImgResult<TiffWalk> {
    walk_tiff_ifds_seeded(ctx, first_ifd, 0, 0, 0)
}

pub(super) fn walk_tiff_ifds_seeded<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    first_ifd: u64,
    initial_depth: u32,
    initial_entries: u32,
    initial_metadata_bytes: u64,
) -> ImgResult<TiffWalk> {
    ctx.budget.check_depth(initial_depth)?;
    ctx.budget.check_ifd_entries(initial_entries)?;
    ctx.budget.check_metadata_bytes(initial_metadata_bytes)?;
    if first_ifd < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "camera RAW first IFD offset overlaps header",
            Some(first_ifd),
            ctx.header_bytes,
            first_ifd,
        ));
    }
    let mut walk = TiffWalk {
        ifds: Vec::new(),
        guard: CycleGuard::from_budget(ctx.budget),
        total_entries: initial_entries,
        metadata_bytes: initial_metadata_bytes,
        frames: 0,
    };
    let mut cur = first_ifd;
    while cur != 0 {
        if cur < ctx.header_bytes {
            return Err(ImgError::malformed_bounds(
                "camera RAW IFD offset overlaps header",
                Some(cur),
                ctx.header_bytes,
                cur,
            ));
        }
        walk.guard.visit_offset(cur)?;
        walk.frames = walk.frames.saturating_add(1);
        ctx.budget.check_frames(walk.frames)?;
        let parsed = ctx.read_ifd(cur, &mut walk.total_entries, &mut walk.metadata_bytes)?;
        ctx.check_ifd_dimensions(&parsed)?;
        let sub_tag = parsed.raw_tags.get(&TAG_SUB_IFDS).cloned();
        let next = parsed.next_ifd;
        walk.ifds.push((cur, parsed));
        if let Some(tag) = sub_tag {
            visit_subifds_tracked(ctx, &tag, initial_depth, &mut walk)?;
        }
        cur = next;
    }
    Ok(walk)
}

fn visit_subifds_tracked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    sub_tag: &RawTagEntry,
    initial_depth: u32,
    walk: &mut TiffWalk,
) -> ImgResult<()> {
    if !matches!(sub_tag.field_type, TYPE_LONG | TYPE_IFD) {
        return Err(ImgError::malformed(
            format!("unexpected RAW SubIFDs field type {}", sub_tag.field_type),
            None,
        ));
    }
    let projected = walk
        .total_entries
        .saturating_add(u32::try_from(sub_tag.count).unwrap_or(u32::MAX));
    ctx.budget.check_ifd_entries(projected)?;
    let ptrs = ctx.read_tag_u64_vec(sub_tag)?;
    for sub_off in ptrs {
        if sub_off == 0 {
            continue;
        }
        if sub_off < ctx.header_bytes {
            return Err(ImgError::malformed_bounds(
                "RAW SubIFD offset overlaps header",
                Some(sub_off),
                ctx.header_bytes,
                sub_off,
            ));
        }
        let next_depth = initial_depth
            .saturating_add(walk.guard.depth())
            .saturating_add(1);
        ctx.budget.check_depth(next_depth)?;
        walk.guard.enter(sub_off)?;
        let res = (|| -> ImgResult<()> {
            let mut cur = sub_off;
            let mut first = true;
            while cur != 0 {
                if !first {
                    if cur < ctx.header_bytes {
                        return Err(ImgError::malformed_bounds(
                            "RAW SubIFD offset overlaps header",
                            Some(cur),
                            ctx.header_bytes,
                            cur,
                        ));
                    }
                    walk.guard.visit_offset(cur)?;
                }
                first = false;
                walk.frames = walk.frames.saturating_add(1);
                ctx.budget.check_frames(walk.frames)?;
                let parsed =
                    ctx.read_ifd(cur, &mut walk.total_entries, &mut walk.metadata_bytes)?;
                ctx.check_ifd_dimensions(&parsed)?;
                let nested = parsed.raw_tags.get(&TAG_SUB_IFDS).cloned();
                let next = parsed.next_ifd;
                walk.ifds.push((cur, parsed));
                if let Some(tag) = nested {
                    visit_subifds_tracked(ctx, &tag, initial_depth, walk)?;
                }
                cur = next;
            }
            Ok(())
        })();
        walk.guard.leave();
        res?;
    }
    Ok(())
}

/// Read the optional EXIF IFD (`0x8769`), strictly bounded by `CycleGuard`, `check_depth`,
/// `check_ifd_entries`, and `check_metadata_bytes`.
pub(super) fn read_exif_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<Option<ParsedIfd>> {
    let Some(exif_off) = ctx.optional_tag_u64(walk.ifd0(), TAG_EXIF_IFD)? else {
        return Ok(None);
    };
    if exif_off == 0 {
        return Ok(None);
    }
    if exif_off < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "EXIF IFD offset overlaps TIFF header",
            Some(exif_off),
            ctx.header_bytes,
            exif_off,
        ));
    }
    ctx.budget.check_depth(1)?;
    walk.guard.enter(exif_off)?;
    let res = ctx.read_ifd(exif_off, &mut walk.total_entries, &mut walk.metadata_bytes);
    walk.guard.leave();
    res.map(Some)
}

/// Read the optional EXIF IFD (`0x8769`) and extract its `MakerNote` (`0x927C`) payload,
/// strictly bounded by `CycleGuard`, `check_depth`, `check_ifd_entries`, and `check_metadata_bytes`.
pub(super) fn read_exif_makernote<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<Option<Vec<u8>>> {
    let Some(exif_ifd) = read_exif_ifd(ctx, walk)? else {
        return Ok(None);
    };
    let Some(mn_tag) = exif_ifd.raw_tags.get(&TAG_MAKER_NOTE) else {
        return Ok(None);
    };
    ctx.budget.check_metadata_bytes(mn_tag.payload_bytes)?;
    ctx.read_tag_bytes(mn_tag).map(Some)
}

/// Parse a single embedded TIFF IFD inside an already-bounded `MakerNote` slice.
pub(super) fn parse_embedded_ifd(
    slice: &[u8],
    header_bytes: u64,
    ifd_offset: u64,
    big_endian: bool,
    depth: u32,
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<ParsedIfd> {
    budget.check_depth(depth)?;
    if ifd_offset < header_bytes {
        return Err(ImgError::malformed_bounds(
            "embedded MakerNote IFD offset overlaps header",
            Some(ifd_offset),
            header_bytes,
            ifd_offset,
        ));
    }
    let src = SliceSource::new(slice);
    let ctx = TiffReaderCtx {
        source: &src as &dyn ByteSource,
        header_bytes,
        source_len: Some(slice.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    // MakerNote bytes were already accounted against `metadata_bytes` when reading the EXIF IFD;
    // still bound internal overlapping tag payloads against `max_metadata_bytes`.
    let mut local_meta = 0u64;
    ctx.read_ifd(ifd_offset, total_entries, &mut local_meta)
}

/// Select the primary RAW image IFD: prefer `Photometric == CFA` or vendor RAW compression,
/// then `NewSubfileType == 0`, then largest pixel area.
pub(super) fn select_raw_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &TiffWalk,
    vendor_compressions: &[u64],
) -> ImgResult<usize> {
    let mut best: Option<(usize, (u8, u8, u64))> = None;
    for (idx, (_, ifd)) in walk.ifds.iter().enumerate() {
        let has_data = ifd.raw_tags.contains_key(&TAG_STRIP_OFFSETS)
            || ifd.raw_tags.contains_key(&TAG_TILE_OFFSETS);
        if !has_data {
            continue;
        }
        let photo = ctx.optional_tag_u64(ifd, TAG_PHOTOMETRIC)?;
        let comp = ctx.optional_tag_u64(ifd, TAG_COMPRESSION)?;
        let subfile = ctx
            .optional_tag_u64(ifd, TAG_NEW_SUBFILE_TYPE)?
            .unwrap_or(0);
        // Tier explicit CFA, CR2 SliceInfo, and vendor-specific compressions above generic
        // JPEG (6/7) so a full-res JPEG preview cannot outrank a CFA IFD.
        let is_raw_kind: u8 = if photo == Some(PHOTOMETRIC_CFA)
            || ifd.raw_tags.contains_key(&TAG_CR2_SLICE_INFO)
            || comp.is_some_and(|c| {
                vendor_compressions.contains(&c)
                    && !matches!(c, COMPRESSION_OLD_JPEG | COMPRESSION_JPEG)
            }) {
            2
        } else if comp.is_some_and(|c| vendor_compressions.contains(&c)) {
            1
        } else {
            0
        };
        let is_full_res = u8::from(subfile == 0);
        let w = ctx.optional_tag_u64(ifd, TAG_IMAGE_WIDTH)?.unwrap_or(0);
        let h = ctx.optional_tag_u64(ifd, TAG_IMAGE_LENGTH)?.unwrap_or(0);
        let area = w.saturating_mul(h);
        let score = (is_raw_kind, is_full_res, area);
        if best.is_none_or(|(_, prev)| score > prev) {
            best = Some((idx, score));
        }
    }
    best.map(|(idx, _)| idx).ok_or_else(|| {
        ImgError::malformed(
            "camera RAW container has no IFD with strip or tile data",
            None,
        )
    })
}

pub(super) fn required_u32<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag: u16,
    name: &str,
) -> ImgResult<u32> {
    let val = ctx.optional_tag_u64(ifd, tag)?.ok_or_else(|| {
        ImgError::malformed(
            format!("camera RAW IFD missing required {name} ({tag})"),
            None,
        )
    })?;
    u32::try_from(val).map_err(|_| {
        ImgError::malformed(format!("camera RAW {name} value {val} exceeds u32"), None)
    })
}

pub(super) fn validate_bit_depth(bits: u64, label: &str) -> ImgResult<BitDepth> {
    if !(8..=16).contains(&bits) {
        return Err(ImgError::malformed_bounds(
            format!("{label} bit depth must be in 8..=16"),
            None,
            16,
            bits,
        ));
    }
    BitDepth::new(bits as u8)
}

pub(super) fn check_mosaic_bytes(
    width: u32,
    height: u32,
    budget: &ResourceBudget,
) -> ImgResult<u64> {
    let px = budget.check_dimensions(width, height)?;
    let raw_bytes = px
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("raw_mosaic_bytes", Some(px), Some(2)))?;
    budget.check_alloc_bytes(raw_bytes)?;
    Ok(raw_bytes)
}

pub(super) fn parse_orientation<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<Option<u16>> {
    let val = match ctx.optional_tag_u64(ifd0, TAG_ORIENTATION)? {
        Some(v) => Some(v),
        None => ctx.optional_tag_u64(raw_ifd, TAG_ORIENTATION)?,
    };
    Ok(val.filter(|v| (1..=8).contains(v)).map(|v| v as u16))
}

pub(super) fn read_cfa_pattern<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
    allow_xtrans: bool,
) -> ImgResult<(CfaPattern, Option<XTransPattern>)> {
    let repeat_tag = raw_ifd
        .raw_tags
        .get(&TAG_CFA_REPEAT_DIM)
        .or_else(|| ifd0.raw_tags.get(&TAG_CFA_REPEAT_DIM));
    let repeat = if let Some(tag) = repeat_tag {
        let dims = ctx.read_tag_u64_vec(tag)?;
        if dims.len() != 2 {
            return Err(ImgError::malformed_bounds(
                "CFARepeatPatternDim must contain 2 entries",
                None,
                2,
                dims.len() as u64,
            ));
        }
        Some((dims[0], dims[1]))
    } else {
        None
    };

    let Some(pat_tag) = raw_ifd
        .raw_tags
        .get(&TAG_CFA_PATTERN)
        .or_else(|| ifd0.raw_tags.get(&TAG_CFA_PATTERN))
    else {
        return match repeat {
            None | Some((2, 2)) => Ok((CfaPattern::Rggb, None)),
            Some((6, 6)) if allow_xtrans => {
                Ok((CfaPattern::XTrans6x6, Some(XTransPattern::STANDARD)))
            }
            Some(r) => Err(ImgError::unsupported(
                format!("unsupported CFARepeatPatternDim {r:?}"),
                None,
            )),
        };
    };
    let bytes = ctx.read_tag_bytes(pat_tag)?;
    if allow_xtrans && (bytes.len() == 36 || repeat == Some((6, 6))) {
        if let Some(r) = repeat
            && r != (6, 6)
        {
            return Err(ImgError::malformed(
                format!("X-Trans CFAPattern expects CFARepeatPatternDim (6, 6), got {r:?}"),
                None,
            ));
        }
        let xp = XTransPattern::from_rgb_bytes(&bytes)?;
        return Ok((CfaPattern::XTrans6x6, Some(xp)));
    }
    if let Some(r) = repeat
        && r != (2, 2)
    {
        return Err(ImgError::unsupported(
            format!("unsupported CFARepeatPatternDim {r:?}"),
            None,
        ));
    }
    Ok((cfa_bytes_to_pattern(&bytes)?, None))
}

pub(super) struct CommonMeta {
    pub(super) make: Option<String>,
    pub(super) model: Option<String>,
    pub(super) unique_camera_model: Option<String>,
    pub(super) orientation: Option<u16>,
    pub(super) black_level: Option<[f32; 4]>,
    pub(super) white_level: Option<[f32; 4]>,
    pub(super) as_shot_neutral: Option<[f32; 3]>,
    pub(super) color_matrix_1: Option<[[f32; 3]; 3]>,
    pub(super) calibration_illuminant1: Option<u16>,
}

pub(super) fn read_common_meta<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<CommonMeta> {
    let make = match ctx.read_optional_ascii(ifd0, TAG_MAKE)? {
        Some(v) => Some(v),
        None => ctx.read_optional_ascii(raw_ifd, TAG_MAKE)?,
    };
    let model = match ctx.read_optional_ascii(ifd0, TAG_MODEL)? {
        Some(v) => Some(v),
        None => ctx.read_optional_ascii(raw_ifd, TAG_MODEL)?,
    };
    let unique_camera_model = match ctx.read_optional_ascii(ifd0, TAG_UNIQUE_CAMERA_MODEL)? {
        Some(v) => Some(v),
        None => ctx.read_optional_ascii(raw_ifd, TAG_UNIQUE_CAMERA_MODEL)?,
    };
    let orientation = parse_orientation(ctx, raw_ifd, ifd0)?;
    let black_level = ctx.read_optional_quad_f32(raw_ifd, ifd0, TAG_BLACK_LEVEL)?;
    let white_level = ctx.read_optional_quad_f32(raw_ifd, ifd0, TAG_WHITE_LEVEL)?;
    let as_shot_neutral = ctx.read_optional_triple_f32(raw_ifd, ifd0, TAG_AS_SHOT_NEUTRAL)?;
    let color_matrix_1 = ctx.read_optional_matrix_3x3(raw_ifd, ifd0, TAG_COLOR_MATRIX_1)?;
    let calibration_illuminant1 =
        match ctx.optional_tag_u64(raw_ifd, TAG_CALIBRATION_ILLUMINANT_1)? {
            Some(v) => u16::try_from(v).ok(),
            None => ctx
                .optional_tag_u64(ifd0, TAG_CALIBRATION_ILLUMINANT_1)?
                .and_then(|v| u16::try_from(v).ok()),
        };
    Ok(CommonMeta {
        make,
        model,
        unique_camera_model,
        orientation,
        black_level,
        white_level,
        as_shot_neutral,
        color_matrix_1,
        calibration_illuminant1,
    })
}

pub(super) fn read_linearization_table<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<Option<Vec<u16>>> {
    let Some(tag) = raw_ifd
        .raw_tags
        .get(&TAG_LINEARIZATION_TABLE)
        .or_else(|| ifd0.raw_tags.get(&TAG_LINEARIZATION_TABLE))
    else {
        return Ok(None);
    };
    if tag.count == 0 || tag.count > MAX_CURVE_ENTRIES as u64 {
        return Err(ImgError::malformed_bounds(
            "LinearizationTable entry count must be in 1..=65536",
            None,
            MAX_CURVE_ENTRIES as u64,
            tag.count,
        ));
    }
    if tag.field_type != TYPE_SHORT {
        return Err(ImgError::malformed(
            format!(
                "LinearizationTable must have SHORT field type, got {}",
                tag.field_type
            ),
            None,
        ));
    }
    ctx.budget.check_metadata_bytes(tag.payload_bytes)?;
    let raw = ctx.read_tag_bytes(tag)?;
    let mut cur = SafeCursor::new(&raw);
    let mut out = Vec::with_capacity(tag.count as usize);
    for _ in 0..tag.count {
        out.push(tiff_cur_u16(&mut cur, ctx.big_endian)?);
    }
    Ok(Some(out))
}

pub(super) fn apply_curve(samples: &mut [u16], curve: &[u16], mask: u16) {
    if curve.is_empty() {
        return;
    }
    let last = curve.len() - 1;
    for s in samples {
        *s = curve[usize::from(*s).min(last)] & mask;
    }
}

pub(super) fn wb_rgb_gains_to_neutral(r: f32, g: f32, b: f32) -> Option<[f32; 3]> {
    if !r.is_finite() || !g.is_finite() || !b.is_finite() || r <= 0.0 || g <= 0.0 || b <= 0.0 {
        return None;
    }
    let nr = g / r;
    let nb = g / b;
    if nr.is_finite() && nb.is_finite() && nr > 0.0 && nb > 0.0 {
        Some([nr, 1.0, nb])
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct StripChunk {
    pub(super) rows: u32,
    pub(super) offset: u64,
    pub(super) byte_count: u64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TileChunk {
    pub(super) dst_x: u32,
    pub(super) dst_y: u32,
    pub(super) tile_w: u32,
    pub(super) tile_h: u32,
    pub(super) valid_w: u32,
    pub(super) valid_h: u32,
    pub(super) offset: u64,
    pub(super) byte_count: u64,
}

pub(super) struct ChunkBoundsSpec {
    pub(super) header_bytes: u64,
    pub(super) source_len: Option<u64>,
    pub(super) expected_raw_bytes: u64,
    pub(super) total_image_raw_bytes: u64,
    pub(super) is_compressed: bool,
}

pub(super) fn validate_raw_chunk(
    offset: u64,
    byte_count: u64,
    spec: &ChunkBoundsSpec,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if offset < spec.header_bytes {
        return Err(ImgError::malformed_bounds(
            "camera RAW chunk offset overlaps container header",
            Some(offset),
            spec.header_bytes,
            offset,
        ));
    }
    if byte_count == 0 {
        return Err(ImgError::malformed(
            "camera RAW chunk byte count must be non-zero",
            Some(offset),
        ));
    }
    budget.check_chunk_bytes(byte_count)?;
    budget.check_alloc_bytes(byte_count)?;
    let end = offset
        .checked_add(byte_count)
        .ok_or_else(|| ImgError::overflow("raw_chunk_end", Some(offset), Some(byte_count)))?;
    if let Some(total) = spec.source_len
        && end > total
    {
        return Err(ImgError::malformed_bounds(
            "camera RAW chunk extends past end of container",
            Some(offset),
            total,
            end,
        ));
    }
    if spec.is_compressed
        && spec.total_image_raw_bytes.max(spec.expected_raw_bytes) > RATIO_CHECK_MIN_BYTES
    {
        budget.check_decompressed_ratio(byte_count, spec.expected_raw_bytes)?;
    }
    Ok(())
}

fn check_chunk_table_alloc(
    count: u64,
    entry_bytes: usize,
    companion_bytes: usize,
    off_payload: u64,
    cnt_payload: u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    // Cover peak live memory across:
    //   1. reading `offsets` (`off_payload + 8 * count`)
    //   2. reading `counts` while `offsets` is live (`16 * count + cnt_payload`)
    //   3. building the chunk table while `offsets`+`counts` (16 B/entry) or the
    //      post-drop overlap `intervals` (16 B/entry) or a packed-mode table is live.
    let pair_bytes = count
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("raw_chunk_pair_bytes", Some(count), Some(16)))?;
    let per_entry = (entry_bytes.max(1) as u64).saturating_add(companion_bytes.max(16) as u64);
    let table_peak = count
        .checked_mul(per_entry)
        .ok_or_else(|| ImgError::overflow("raw_chunk_table_bytes", Some(count), Some(per_entry)))?;
    let read_off_peak = (pair_bytes / 2).saturating_add(off_payload);
    let read_cnt_peak = pair_bytes.saturating_add(cnt_payload);
    budget.check_alloc_bytes(table_peak.max(read_off_peak).max(read_cnt_peak))
}

pub(super) fn read_strip_tables<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    expected_count: Option<u64>,
) -> ImgResult<(Vec<u64>, Vec<u64>)> {
    let off_tag = ifd
        .raw_tags
        .get(&TAG_STRIP_OFFSETS)
        .ok_or_else(|| ImgError::malformed("camera RAW IFD missing StripOffsets (273)", None))?;
    let cnt_tag = ifd
        .raw_tags
        .get(&TAG_STRIP_BYTE_COUNTS)
        .ok_or_else(|| ImgError::malformed("camera RAW IFD missing StripByteCounts (279)", None))?;
    ctx.budget.check_tile_count(off_tag.count)?;
    if off_tag.count == 0 || off_tag.count != cnt_tag.count {
        return Err(ImgError::malformed_bounds(
            "StripOffsets and StripByteCounts must be non-empty and equal in length",
            None,
            off_tag.count,
            cnt_tag.count,
        ));
    }
    if let Some(expected) = expected_count
        && off_tag.count != expected
    {
        return Err(ImgError::malformed_bounds(
            "StripOffsets count does not match height / RowsPerStrip",
            None,
            expected,
            off_tag.count,
        ));
    }
    check_chunk_table_alloc(
        off_tag.count,
        size_of::<StripChunk>(),
        size_of::<(StripChunk, RawPackFormat)>(),
        off_tag.payload_bytes,
        cnt_tag.payload_bytes,
        ctx.budget,
    )?;
    let offsets = ctx.read_tag_u64_vec(off_tag)?;
    let counts = ctx.read_tag_u64_vec(cnt_tag)?;
    Ok((offsets, counts))
}

pub(super) fn collect_strips<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    width: u32,
    height: u32,
    total_image_raw_bytes: u64,
    is_compressed: bool,
) -> ImgResult<Vec<StripChunk>> {
    collect_strips_with_tables(
        ctx,
        ifd,
        width,
        height,
        total_image_raw_bytes,
        is_compressed,
        None,
    )
}

pub(super) fn collect_strips_with_tables<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    width: u32,
    height: u32,
    total_image_raw_bytes: u64,
    is_compressed: bool,
    preloaded: Option<(Vec<u64>, Vec<u64>)>,
) -> ImgResult<Vec<StripChunk>> {
    let rps_raw = ctx
        .optional_tag_u64(ifd, TAG_ROWS_PER_STRIP)?
        .unwrap_or(u64::from(height));
    if rps_raw == 0 {
        return Err(ImgError::malformed("RowsPerStrip must be non-zero", None));
    }
    let rps = rps_raw.min(u64::from(height)) as u32;
    let expected_strips = height.div_ceil(rps);
    let (offsets, counts) = match preloaded {
        Some((offsets, counts)) => {
            if offsets.len() as u64 != u64::from(expected_strips) {
                return Err(ImgError::malformed_bounds(
                    "StripOffsets count does not match height / RowsPerStrip",
                    None,
                    u64::from(expected_strips),
                    offsets.len() as u64,
                ));
            }
            (offsets, counts)
        }
        None => read_strip_tables(ctx, ifd, Some(u64::from(expected_strips)))?,
    };
    let mut strips = Vec::with_capacity(expected_strips as usize);
    for (i, (&offset, &byte_count)) in offsets.iter().zip(&counts).enumerate() {
        let y0 = (i as u32) * rps;
        let rows = rps.min(height - y0);
        let expected_raw_bytes = u64::from(width)
            .checked_mul(u64::from(rows))
            .and_then(|p| p.checked_mul(2))
            .ok_or_else(|| ImgError::overflow("raw_strip_bytes", Some(u64::from(width)), None))?;
        validate_raw_chunk(
            offset,
            byte_count,
            &ChunkBoundsSpec {
                header_bytes: ctx.header_bytes,
                source_len: ctx.source_len,
                expected_raw_bytes,
                total_image_raw_bytes,
                is_compressed,
            },
            ctx.budget,
        )?;
        strips.push(StripChunk {
            rows,
            offset,
            byte_count,
        });
    }
    drop(offsets);
    drop(counts);
    reject_overlapping_chunk_ranges(
        strips.iter().map(|s| (s.offset, s.byte_count)),
        strips.len(),
        "overlapping camera RAW strip byte ranges",
    )?;
    Ok(strips)
}

pub(super) fn collect_tiles<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    width: u32,
    height: u32,
    total_image_raw_bytes: u64,
    is_compressed: bool,
) -> ImgResult<(u32, u32, Vec<TileChunk>)> {
    let tile_w = required_u32(ctx, ifd, TAG_TILE_WIDTH, "TileWidth")?;
    let tile_h = required_u32(ctx, ifd, TAG_TILE_LENGTH, "TileLength")?;
    if tile_w == 0 || tile_h == 0 {
        return Err(ImgError::malformed(
            "TileWidth/TileLength must be non-zero",
            None,
        ));
    }
    let tile_raw_bytes = check_mosaic_bytes(tile_w, tile_h, ctx.budget)?;
    let cols = width.div_ceil(tile_w);
    let rows = height.div_ceil(tile_h);
    let expected = u64::from(cols)
        .checked_mul(u64::from(rows))
        .ok_or_else(|| ImgError::overflow("raw_tile_count", Some(u64::from(cols)), None))?;
    ctx.budget.check_tile_count(expected)?;

    let off_tag = ifd
        .raw_tags
        .get(&TAG_TILE_OFFSETS)
        .ok_or_else(|| ImgError::malformed("camera RAW IFD missing TileOffsets (324)", None))?;
    let cnt_tag = ifd
        .raw_tags
        .get(&TAG_TILE_BYTE_COUNTS)
        .ok_or_else(|| ImgError::malformed("camera RAW IFD missing TileByteCounts (325)", None))?;
    if off_tag.count != expected || cnt_tag.count != expected {
        return Err(ImgError::malformed_bounds(
            "TileOffsets/TileByteCounts count does not match tile grid",
            None,
            expected,
            off_tag.count.min(cnt_tag.count),
        ));
    }
    check_chunk_table_alloc(
        expected,
        size_of::<TileChunk>(),
        16,
        off_tag.payload_bytes,
        cnt_tag.payload_bytes,
        ctx.budget,
    )?;
    let offsets = ctx.read_tag_u64_vec(off_tag)?;
    let counts = ctx.read_tag_u64_vec(cnt_tag)?;
    let mut tiles = Vec::with_capacity(expected as usize);
    for ty in 0..rows {
        for tx in 0..cols {
            let idx = (ty as usize) * (cols as usize) + (tx as usize);
            let offset = offsets[idx];
            let byte_count = counts[idx];
            validate_raw_chunk(
                offset,
                byte_count,
                &ChunkBoundsSpec {
                    header_bytes: ctx.header_bytes,
                    source_len: ctx.source_len,
                    expected_raw_bytes: tile_raw_bytes,
                    total_image_raw_bytes,
                    is_compressed,
                },
                ctx.budget,
            )?;
            let dst_x = tx * tile_w;
            let dst_y = ty * tile_h;
            tiles.push(TileChunk {
                dst_x,
                dst_y,
                tile_w,
                tile_h,
                valid_w: tile_w.min(width - dst_x),
                valid_h: tile_h.min(height - dst_y),
                offset,
                byte_count,
            });
        }
    }
    drop(offsets);
    drop(counts);
    reject_overlapping_chunk_ranges(
        tiles.iter().map(|t| (t.offset, t.byte_count)),
        tiles.len(),
        "overlapping camera RAW tile byte ranges",
    )?;
    Ok((cols, rows, tiles))
}

/// Select the unpacked 16-bit or packed 12/14-bit [`RawPackFormat`] matching `byte_count`.
pub(super) fn select_pack_format(
    width: u32,
    rows: u32,
    bit_depth: u8,
    big_endian: bool,
    byte_count: u64,
    packed_only: bool,
) -> ImgResult<RawPackFormat> {
    let unpacked = if big_endian {
        RawPackFormat::Unpacked16Be { bit_depth }
    } else {
        RawPackFormat::Unpacked16Le { bit_depth }
    };
    let unpacked_bytes = (unpacked.min_row_bytes(width)? as u64)
        .checked_mul(u64::from(rows))
        .ok_or_else(|| ImgError::overflow("raw_unpacked_bytes", None, None))?;
    if !packed_only && byte_count >= unpacked_bytes {
        return Ok(unpacked);
    }
    let packed = match (bit_depth, big_endian) {
        (12, true) => Some(RawPackFormat::Packed12Be),
        (12, false) => Some(RawPackFormat::Packed12Le),
        (14, true) => Some(RawPackFormat::Packed14Be),
        (14, false) => Some(RawPackFormat::Packed14Le),
        _ => None,
    };
    if let Some(pk) = packed {
        let packed_bytes = (pk.min_row_bytes(width)? as u64)
            .checked_mul(u64::from(rows))
            .ok_or_else(|| ImgError::overflow("raw_packed_bytes", None, None))?;
        if byte_count >= packed_bytes {
            return Ok(pk);
        }
        return Err(ImgError::malformed_bounds(
            "camera RAW strip smaller than expected packed pixel bytes",
            None,
            packed_bytes,
            byte_count,
        ));
    }
    if packed_only {
        return Err(ImgError::unsupported(
            format!("packed RAW supports 12-bit or 14-bit samples, got {bit_depth}-bit"),
            None,
        ));
    }
    Err(ImgError::malformed_bounds(
        "camera RAW strip smaller than expected unpacked 16-bit pixel bytes",
        None,
        unpacked_bytes,
        byte_count,
    ))
}

pub(super) fn sum_byte_counts<I: IntoIterator<Item = u64>>(counts: I) -> u64 {
    counts.into_iter().fold(0u64, u64::saturating_add)
}

pub(super) fn check_total_bytes_read<I: IntoIterator<Item = u64>>(
    counts: I,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.check_bytes_read(sum_byte_counts(counts))
}

/// Two-row `i32` predictor scratch allocated inside `dng::ljpeg::decode_ljpeg`.
#[inline]
pub(super) const fn ljpeg_row_scratch_bytes(width: u32) -> u64 {
    (width as u64).saturating_mul(8)
}

pub(super) fn decode_packed_strips<S: ByteSource + ?Sized>(
    source: &S,
    width: u32,
    height: u32,
    strips: &[(StripChunk, RawPackFormat)],
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let raw_bytes = check_mosaic_bytes(width, height, budget)?;
    check_total_bytes_read(strips.iter().map(|(s, _)| s.byte_count), budget)?;
    let max_chunk = strips.iter().map(|(s, _)| s.byte_count).max().unwrap_or(0);
    budget.check_alloc_bytes(raw_bytes.saturating_add(max_chunk))?;
    let px = usize::try_from(raw_bytes / 2)
        .map_err(|_| ImgError::overflow("raw_pixels_usize", Some(raw_bytes / 2), None))?;
    let mut samples = Vec::new();
    for &(strip, pack) in strips {
        let buf = read_chunk_bytes(source, strip.offset, strip.byte_count, budget)?;
        if samples.capacity() == 0 {
            samples.reserve_exact(px);
        }
        let stride = pack.min_row_bytes(width)?;
        unpack_packed_rows(
            &buf,
            width as usize,
            strip.rows as usize,
            pack,
            stride,
            &mut samples,
        )?;
    }
    Ok(samples)
}

pub(super) fn decode_ljpeg_strips<S: ByteSource + ?Sized>(
    source: &S,
    width: u32,
    height: u32,
    strips: &[StripChunk],
    mask: u16,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let raw_bytes = check_mosaic_bytes(width, height, budget)?;
    check_total_bytes_read(strips.iter().map(|s| s.byte_count), budget)?;
    let row_scratch = ljpeg_row_scratch_bytes(width);
    let max_chunk = strips.iter().map(|s| s.byte_count).max().unwrap_or(0);
    budget.check_alloc_bytes(
        raw_bytes
            .saturating_add(max_chunk)
            .saturating_add(row_scratch),
    )?;
    let px = usize::try_from(raw_bytes / 2)
        .map_err(|_| ImgError::overflow("raw_pixels_usize", Some(raw_bytes / 2), None))?;
    if strips.len() == 1 {
        let s = strips[0];
        let buf = read_chunk_bytes(source, s.offset, s.byte_count, budget)?;
        let mut decoded =
            crate::dng::ljpeg::decode_ljpeg(&buf, width as usize, s.rows as usize, budget)?;
        if mask != u16::MAX {
            for v in &mut decoded {
                *v &= mask;
            }
        }
        return Ok(decoded);
    }
    let max_strip_scratch = strips
        .iter()
        .map(|s| {
            let strip_raw = u64::from(width)
                .saturating_mul(u64::from(s.rows))
                .saturating_mul(2);
            s.byte_count
                .saturating_add(strip_raw)
                .saturating_add(row_scratch)
        })
        .max()
        .unwrap_or(0);
    budget.check_alloc_bytes(raw_bytes.saturating_add(max_strip_scratch))?;
    let mut samples = Vec::new();
    for &s in strips {
        let buf = read_chunk_bytes(source, s.offset, s.byte_count, budget)?;
        let decoded =
            crate::dng::ljpeg::decode_ljpeg(&buf, width as usize, s.rows as usize, budget)?;
        drop(buf);
        if samples.capacity() == 0 {
            samples.reserve_exact(px);
        }
        for v in decoded {
            samples.push(v & mask);
        }
    }
    Ok(samples)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CropRect {
    pub(super) left: u32,
    pub(super) top: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

pub(super) fn shift_cfa_for_crop(
    pattern: CfaPattern,
    xtrans: Option<XTransPattern>,
    crop: CropRect,
) -> ImgResult<(CfaPattern, Option<XTransPattern>)> {
    if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans.unwrap_or(XTransPattern::STANDARD);
        Ok((CfaPattern::XTrans6x6, Some(xp.shifted(crop.left, crop.top))))
    } else {
        Ok((shift_bayer_pattern(pattern, crop.left, crop.top)?, None))
    }
}

pub(super) fn crop_samples(
    samples: Vec<u16>,
    sensor_w: u32,
    sensor_h: u32,
    crop: Option<CropRect>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let Some(c) = crop else {
        return Ok(samples);
    };
    if c.left == 0 && c.top == 0 && c.width == sensor_w && c.height == sensor_h {
        return Ok(samples);
    }
    let src_bytes = (samples.len() as u64).saturating_mul(2);
    let dst_bytes = check_mosaic_bytes(c.width, c.height, budget)?;
    budget.check_alloc_bytes(src_bytes.saturating_add(dst_bytes))?;
    let mut out = Vec::with_capacity((c.width as usize) * (c.height as usize));
    let sw = sensor_w as usize;
    let left = c.left as usize;
    let cw = c.width as usize;
    for y in 0..(c.height as usize) {
        let start = (c.top as usize + y) * sw + left;
        out.extend_from_slice(&samples[start..start + cw]);
    }
    Ok(out)
}

pub(super) fn build_mosaic(
    meta: &CameraRawMetadata,
    samples: Vec<u16>,
    seek_tier: SeekTier,
    tile_grid: Option<(u32, u32)>,
) -> ImgResult<RawMosaicBuffer> {
    let mut mosaic = if meta.cfa_pattern == CfaPattern::XTrans6x6 {
        let xp = meta.xtrans_pattern.unwrap_or(XTransPattern::STANDARD);
        RawMosaicBuffer::new_xtrans(meta.width, meta.height, xp, meta.bit_depth, samples)?
    } else {
        RawMosaicBuffer::new(
            meta.width,
            meta.height,
            meta.cfa_pattern,
            meta.bit_depth,
            samples,
        )?
    };
    let mut caps = DecodeCapabilities {
        seek_tier,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: meta.bit_depth.bits(),
        min_working_set_bytes: meta.estimated_live_bytes,
        ..DecodeCapabilities::default()
    };
    if let Some((cols, rows)) = tile_grid {
        caps = caps.with_normalized_tile_grid(cols, rows);
    }
    mosaic.capabilities = caps;
    Ok(mosaic)
}

pub(super) fn check_dim_u64(val: u64, kind: BudgetKind, limit: u32) -> ImgResult<u32> {
    u32::try_from(val).map_err(|_| ImgError::budget_exceeded(kind, u64::from(limit), val))
}

// ---------------------------------------------------------------------------
// Shared metadata crop/ASCII helpers and seekable/parallel tile & strip decode
// ---------------------------------------------------------------------------

pub(super) type PartialCrop = (Option<[u32; 2]>, Option<[u32; 2]>);

pub(super) fn read_bounded_ascii<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag_id: u16,
    max_bytes: u64,
    label: &str,
) -> ImgResult<Option<String>> {
    let Some(tag) = ifd.raw_tags.get(&tag_id) else {
        return Ok(None);
    };
    if !matches!(tag.field_type, TYPE_ASCII | TYPE_BYTE | TYPE_UNDEFINED) {
        return Ok(None);
    }
    if tag.payload_bytes > max_bytes {
        return Err(ImgError::malformed_bounds(
            format!("{label} exceeds {max_bytes} bytes"),
            None,
            max_bytes,
            tag.payload_bytes,
        ));
    }
    ctx.budget.check_metadata_bytes(tag.payload_bytes)?;
    let bytes = ctx.read_tag_bytes(tag)?;
    let raw = bytes.split(|&b| b == 0).next().unwrap_or(&[]);
    let s = String::from_utf8_lossy(raw).trim().to_owned();
    Ok((!s.is_empty()).then_some(s))
}

/// Read an EXIF `LensSpecification` (`0xA432`) or compatible 4-entry `RATIONAL` quad
/// `[min_focal_mm, max_focal_mm, max_ap_min, max_ap_max]`. Maps `0/0` (unknown/manual lens)
/// to `0.0` while rejecting `n/0` (`n != 0`) and non-finite values.
pub(super) fn read_exif_lens_spec<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag_id: u16,
    label: &str,
) -> ImgResult<Option<[f32; 4]>> {
    let Some(tag) = ifd.raw_tags.get(&tag_id) else {
        return Ok(None);
    };
    if tag.field_type != TYPE_RATIONAL || tag.count != 4 {
        return Ok(None);
    }
    let bytes = ctx.read_tag_bytes(tag)?;
    if bytes.len() != 32 {
        return Err(ImgError::malformed_bounds(
            format!("{label} must be 32 bytes"),
            None,
            32,
            bytes.len() as u64,
        ));
    }
    let mut out = [0.0f32; 4];
    for (i, dst) in out.iter_mut().enumerate() {
        let num = read_u32_from(&bytes[i * 8..i * 8 + 4], ctx.big_endian);
        let den = read_u32_from(&bytes[i * 8 + 4..i * 8 + 8], ctx.big_endian);
        if den == 0 {
            if num == 0 {
                *dst = 0.0;
                continue;
            }
            return Err(ImgError::malformed(
                format!("{label} RATIONAL has zero denominator"),
                None,
            ));
        }
        let v = (f64::from(num) / f64::from(den)) as f32;
        if !v.is_finite() || v < 0.0 {
            return Err(ImgError::malformed(
                format!("{label} entry {v} is out of range"),
                None,
            ));
        }
        *dst = v;
    }
    Ok(Some(out))
}

const MAX_EMBEDDED_JPEG_MARKERS: usize = 32;
const MAX_EMBEDDED_JPEG_FILL_BYTES: usize = 16;

/// Scan the leading markers of an embedded JPEG preview for an `APP1` `Exif\0\0` TIFF payload
/// without reading the compressed JPEG image body.
pub(super) fn read_jpeg_app1_exif_tiff<S: ByteSource + ?Sized>(
    source: &S,
    jpeg_off: u64,
    jpeg_len: u64,
    is_prefix: bool,
    total_meta_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    if jpeg_len < 4 {
        return Ok(None);
    }
    let Some(jpeg_end) = jpeg_off.checked_add(jpeg_len) else {
        return Err(ImgError::overflow(
            "embedded_jpeg_end",
            Some(jpeg_off),
            Some(jpeg_len),
        ));
    };
    let read_opt = |off: u64, dst: &mut [u8]| -> ImgResult<bool> {
        match source.read_exact_at(off, dst) {
            Ok(()) => Ok(true),
            Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                ..
            }) if is_prefix => Ok(false),
            Err(err) => Err(err),
        }
    };

    let mut soi = [0u8; 2];
    if !read_opt(jpeg_off, &mut soi)? || soi != [0xFF, 0xD8] {
        return Ok(None);
    }
    let mut pos = jpeg_off + 2;
    for _ in 0..MAX_EMBEDDED_JPEG_MARKERS {
        if pos + 2 > jpeg_end {
            break;
        }
        let mut mk = [0u8; 2];
        if !read_opt(pos, &mut mk)? || mk[0] != 0xFF {
            break;
        }
        pos += 2;
        let mut code = mk[1];
        let mut fills = 0usize;
        while code == 0xFF && fills < MAX_EMBEDDED_JPEG_FILL_BYTES && pos < jpeg_end {
            let mut b = [0u8; 1];
            if !read_opt(pos, &mut b)? {
                return Ok(None);
            }
            code = b[0];
            pos += 1;
            fills += 1;
        }
        match code {
            0x00 | 0xFF | 0xD9 | 0xDA | 0xC0..=0xC3 => break,
            0x01 | 0xD0..=0xD8 => continue,
            _ => {}
        }
        if pos + 2 > jpeg_end {
            break;
        }
        let mut len_buf = [0u8; 2];
        if !read_opt(pos, &mut len_buf)? {
            break;
        }
        let seg_len = u64::from(u16::from_be_bytes(len_buf));
        if seg_len < 2 || pos.saturating_add(seg_len) > jpeg_end {
            break;
        }
        if code == 0xE1 && seg_len >= 16 {
            let mut sig = [0u8; 6];
            if !read_opt(pos + 2, &mut sig)? {
                break;
            }
            if &sig == b"Exif\0\0" {
                let tiff_len = seg_len - 8;
                let next_meta = total_meta_bytes.saturating_add(tiff_len);
                budget.check_metadata_bytes(next_meta)?;
                let tiff_buf = match read_chunk_bytes(source, pos + 8, tiff_len, budget) {
                    Ok(b) => b,
                    Err(ImgError::IoError {
                        io_kind: IoErrorKind::UnexpectedEof,
                        ..
                    }) if is_prefix => return Ok(None),
                    Err(err) => return Err(err),
                };
                *total_meta_bytes = next_meta;
                return Ok(Some(tiff_buf));
            }
        }
        pos += seg_len;
    }
    Ok(None)
}

pub(super) fn read_active_area_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    fmt: &str,
) -> ImgResult<Option<[u32; 4]>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_ACTIVE_AREA) else {
        return Ok(None);
    };
    if tag.count != 4 {
        return Err(ImgError::malformed_bounds(
            format!("{fmt} ActiveArea (50829) must contain 4 entries"),
            None,
            4,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    let mut out = [0u32; 4];
    for (dst, &v) in out.iter_mut().zip(&vals) {
        *dst = u32::try_from(v).map_err(|_| {
            ImgError::malformed(format!("{fmt} ActiveArea entry overflows u32"), None)
        })?;
    }
    Ok(Some(out))
}

pub(super) fn read_partial_crop_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    fmt: &str,
) -> ImgResult<Option<PartialCrop>> {
    let origin = ifd
        .raw_tags
        .get(&TAG_DEFAULT_CROP_ORIGIN)
        .map(|t| read_u32_pair_tag(ctx, t, fmt, "DefaultCropOrigin"))
        .transpose()?;
    let size = ifd
        .raw_tags
        .get(&TAG_DEFAULT_CROP_SIZE)
        .map(|t| read_u32_pair_tag(ctx, t, fmt, "DefaultCropSize"))
        .transpose()?;
    Ok((origin.is_some() || size.is_some()).then_some((origin, size)))
}

pub(super) fn read_u32_pair_tag<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    tag: &RawTagEntry,
    fmt: &str,
    label: &str,
) -> ImgResult<[u32; 2]> {
    if tag.count != 2 {
        return Err(ImgError::malformed_bounds(
            format!("{fmt} {label} must contain 2 entries"),
            None,
            2,
            tag.count,
        ));
    }
    if tag.field_type == TYPE_RATIONAL {
        let vals = ctx.read_tag_f32_vec(tag)?;
        let mut out = [0u32; 2];
        for (dst, &v) in out.iter_mut().zip(&vals) {
            if !v.is_finite() || v < 0.0 || v > u32::MAX as f32 || (v - v.round()).abs() > 1e-4 {
                return Err(ImgError::malformed(
                    format!("{fmt} {label} RATIONAL must be a non-negative integer"),
                    None,
                ));
            }
            *dst = v.round() as u32;
        }
        return Ok(out);
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    let a = u32::try_from(vals[0])
        .map_err(|_| ImgError::malformed(format!("{fmt} {label} overflows u32"), None))?;
    let b = u32::try_from(vals[1])
        .map_err(|_| ImgError::malformed(format!("{fmt} {label} overflows u32"), None))?;
    Ok([a, b])
}

pub(super) fn validate_active_area(
    area: Option<[u32; 4]>,
    width: u32,
    height: u32,
    fmt: &str,
) -> ImgResult<Option<[u32; 4]>> {
    let Some([top, left, bottom, right]) = area else {
        return Ok(None);
    };
    if top >= bottom || bottom > height || left >= right || right > width {
        return Err(ImgError::malformed_bounds(
            format!(
                "{fmt} ActiveArea [{top}, {left}, {bottom}, {right}] invalid for {width}x{height}"
            ),
            None,
            u64::from(width.max(height)),
            u64::from(bottom.max(right)),
        ));
    }
    Ok(Some([top, left, bottom, right]))
}

pub(super) fn validate_default_crop(
    dng_crop: Option<PartialCrop>,
    vendor_crop: Option<[u32; 4]>,
    active_area: Option<[u32; 4]>,
    dims: (u32, u32),
    fmt: &str,
    vendor_label: &str,
) -> ImgResult<Option<[u32; 4]>> {
    let (width, height) = dims;
    let [aa_top, aa_left, aa_bottom, aa_right] = active_area.unwrap_or([0, 0, height, width]);
    let (aa_w, aa_h) = (aa_right - aa_left, aa_bottom - aa_top);
    if let Some((origin, size)) = dng_crop {
        let [x, y] = origin.unwrap_or([0, 0]);
        let [w, h] = size.unwrap_or([aa_w.saturating_sub(x), aa_h.saturating_sub(y)]);
        let xe = x.checked_add(w);
        let ye = y.checked_add(h);
        if w == 0 || h == 0 || xe.is_none_or(|v| v > aa_w) || ye.is_none_or(|v| v > aa_h) {
            return Err(ImgError::malformed_bounds(
                format!("{fmt} DefaultCrop [{x}, {y}, {w}, {h}] invalid for {aa_w}x{aa_h}"),
                None,
                u64::from(aa_w.max(aa_h)),
                u64::from(x.saturating_add(w).max(y.saturating_add(h))),
            ));
        }
        return Ok(Some([x, y, w, h]));
    }
    if let Some([x, y, w, h]) = vendor_crop {
        let xe = x.checked_add(w);
        let ye = y.checked_add(h);
        if w == 0
            || h == 0
            || x < aa_left
            || y < aa_top
            || xe.is_none_or(|v| v > aa_right)
            || ye.is_none_or(|v| v > aa_bottom)
        {
            return Err(ImgError::malformed_bounds(
                format!(
                    "{fmt} {vendor_label} [{x}, {y}, {w}, {h}] outside active [{aa_top}, {aa_left}, {aa_bottom}, {aa_right}]"
                ),
                None,
                u64::from(aa_right.max(aa_bottom)),
                u64::from(x.saturating_add(w).max(y.saturating_add(h))),
            ));
        }
        return Ok(Some([x - aa_left, y - aa_top, w, h]));
    }
    Ok(None)
}

#[derive(Clone, Copy)]
pub(super) struct RawExec<'a> {
    pub(super) simd_enabled: bool,
    pub(super) max_workers: usize,
    pub(super) executor: Option<&'a RawBandExecutor<'a>>,
    /// Zero-copy backing slice + internal [`IoMeter`] when the caller passed a seekable
    /// contiguous-memory source (`SliceSource`/`MemorySource`). Remains `None` for
    /// caller-wrapped [`MeteredSource`]s and non-seekable streams so external metering is exact.
    pub(super) direct: Option<(&'a [u8], &'a IoMeter)>,
}

impl RawExec<'_> {
    pub(super) const SEQUENTIAL: Self = Self {
        simd_enabled: false,
        max_workers: 1,
        executor: None,
        direct: None,
    };

    pub(super) fn active_workers(
        self,
        items: usize,
        out_bytes: u64,
        per_worker_scratch: u64,
        budget: &ResourceBudget,
    ) -> usize {
        if self.executor.is_none() || self.max_workers <= 1 || items <= 1 {
            return 1;
        }
        let avail = budget.max_live_bytes.saturating_sub(out_bytes);
        let budget_cap = avail
            .checked_div(per_worker_scratch)
            .and_then(|q| usize::try_from(q.max(1)).ok())
            .unwrap_or(self.max_workers);
        self.max_workers.min(budget_cap).min(items).max(1)
    }
}

#[derive(Clone, Copy)]
pub(super) struct TileGrid {
    pub(super) cols: u32,
    pub(super) rows: u32,
    pub(super) tile_w: u32,
    pub(super) tile_h: u32,
}

pub(super) fn tile_grid_from(
    cols: u32,
    rows: u32,
    tiles: &[TileChunk],
    fmt: &str,
) -> ImgResult<TileGrid> {
    let first = tiles
        .first()
        .ok_or_else(|| ImgError::malformed(format!("{fmt} tile grid is empty"), None))?;
    Ok(TileGrid {
        cols,
        rows,
        tile_w: first.tile_w,
        tile_h: first.tile_h,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Region {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) w: u32,
    pub(super) h: u32,
}

impl Region {
    pub(super) fn from_rect(rect: (u32, u32, u32, u32)) -> ImgResult<Self> {
        let (x, y, w, h) = rect;
        if w == 0 || h == 0 {
            return Err(ImgError::malformed(
                "camera RAW ROI width and height must be strictly positive",
                None,
            ));
        }
        x.checked_add(w).ok_or_else(|| {
            ImgError::overflow("raw_roi_x_end", Some(u64::from(x)), Some(u64::from(w)))
        })?;
        y.checked_add(h).ok_or_else(|| {
            ImgError::overflow("raw_roi_y_end", Some(u64::from(y)), Some(u64::from(h)))
        })?;
        Ok(Self { x, y, w, h })
    }

    #[inline]
    pub(super) fn x_end(self) -> u32 {
        self.x + self.w
    }

    #[inline]
    pub(super) fn y_end(self) -> u32 {
        self.y + self.h
    }
}

#[derive(Clone, Copy)]
pub(super) struct DecodeCtx<'a> {
    pub(super) source: &'a dyn ByteSource,
    pub(super) budget: &'a ResourceBudget,
    pub(super) already_read: u64,
    pub(super) mask: u16,
    pub(super) exec: RawExec<'a>,
}

impl<'a> DecodeCtx<'a> {
    /// Borrow `[offset, offset + byte_count)` zero-copy when backed by a contiguous seekable
    /// in-memory source (enforcing identical chunk, alloc, range-request, EOF, and cumulative
    /// `bytes_read` checks and recording into the internal [`IoMeter`]), otherwise read into an
    /// owned buffer via [`read_chunk_bytes`].
    pub(super) fn borrow_chunk(&self, offset: u64, byte_count: u64) -> ImgResult<Cow<'a, [u8]>> {
        let Some((bytes, meter)) = self.exec.direct else {
            return read_chunk_bytes(self.source, offset, byte_count, self.budget).map(Cow::Owned);
        };
        if byte_count > self.budget.max_chunk_bytes {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::ChunkBytes,
                self.budget.max_chunk_bytes,
                byte_count,
                offset,
                "DNG read exceeds max_chunk_bytes",
            ));
        }
        self.budget.check_bytes_read(byte_count)?;
        self.budget.check_alloc_bytes(byte_count)?;
        let end = offset
            .checked_add(byte_count)
            .ok_or_else(|| ImgError::overflow("dng_read_end", Some(offset), Some(byte_count)))?;
        let total = bytes.len() as u64;
        if end > total {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                message: format!("read [{offset}, {end}) exceeds source length {total}"),
                offset: Some(offset),
            });
        }
        if byte_count == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        let next_req = meter.range_requests().saturating_add(1);
        self.budget.check_range_requests(next_req)?;
        let used = meter.bytes_read();
        let next_used = used.saturating_add(byte_count);
        if next_used > self.budget.max_bytes_read {
            return Err(ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                self.budget.max_bytes_read,
                next_used,
            ));
        }
        meter.record_read(offset, byte_count);
        Ok(Cow::Borrowed(&bytes[offset as usize..end as usize]))
    }
}

pub(super) fn alloc_px_count(out_bytes: u64) -> ImgResult<usize> {
    usize::try_from(out_bytes / 2)
        .map_err(|_| ImgError::overflow("raw_pixels_usize", Some(out_bytes / 2), None))
}

pub(super) fn split_row_bands<'a>(
    mut buf: &'a mut [u16],
    row_len: usize,
    heights: &[u32],
) -> Vec<&'a mut [u16]> {
    let mut bands = Vec::with_capacity(heights.len());
    for &h in heights {
        let (head, tail) = buf.split_at_mut((h as usize) * row_len);
        bands.push(head);
        buf = tail;
    }
    bands
}

pub(super) trait TileDecoder: Sync {
    fn chunk(&self, idx: usize) -> TileChunk;
    fn scratch_bytes(&self, t: TileChunk) -> u64;
    /// `true` when `decode_one_into` decodes directly into `dst` without allocating a second
    /// full-tile `Vec<u16>`.
    fn decodes_in_place(&self) -> bool;
    fn decode_one(
        &self,
        idx: usize,
        source: &dyn ByteSource,
        mask: u16,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u16>>;
    fn decode_one_into(
        &self,
        idx: usize,
        source: &dyn ByteSource,
        mask: u16,
        dst: &mut [u16],
        budget: &ResourceBudget,
    ) -> ImgResult<()>;
}

#[derive(Clone, Copy)]
pub(super) enum TileSlice<'a> {
    Ljpeg(&'a [TileChunk]),
    LjpegBayerQuad(&'a [TileChunk]),
    Packed(&'a [(TileChunk, RawPackFormat)]),
}

impl TileDecoder for TileSlice<'_> {
    #[inline]
    fn chunk(&self, idx: usize) -> TileChunk {
        match *self {
            Self::Ljpeg(ts) | Self::LjpegBayerQuad(ts) => ts[idx],
            Self::Packed(ts) => ts[idx].0,
        }
    }

    #[inline]
    fn scratch_bytes(&self, t: TileChunk) -> u64 {
        let tile_raw = u64::from(t.tile_w)
            .saturating_mul(u64::from(t.tile_h))
            .saturating_mul(2);
        let extra = match *self {
            Self::Ljpeg(_) => ljpeg_row_scratch_bytes(t.tile_w),
            Self::LjpegBayerQuad(_) => {
                ljpeg_row_scratch_bytes(t.tile_w).saturating_add(u64::from(t.tile_w) * 4)
            }
            Self::Packed(_) => 0,
        };
        t.byte_count.saturating_add(tile_raw).saturating_add(extra)
    }

    #[inline]
    fn decodes_in_place(&self) -> bool {
        matches!(self, Self::Ljpeg(_) | Self::LjpegBayerQuad(_))
    }

    fn decode_one(
        &self,
        idx: usize,
        source: &dyn ByteSource,
        _mask: u16,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u16>> {
        match *self {
            Self::Ljpeg(ts) => {
                let t = ts[idx];
                let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
                ljpeg::decode_ljpeg(&buf, t.tile_w as usize, t.tile_h as usize, budget)
            }
            Self::LjpegBayerQuad(ts) => {
                let t = ts[idx];
                let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
                ljpeg::decode_ljpeg_bayer_quad(&buf, t.tile_w as usize, t.tile_h as usize, budget)
            }
            Self::Packed(ts) => {
                let (t, pack) = ts[idx];
                let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
                let stride = pack.min_row_bytes(t.tile_w)?;
                let tile_px = alloc_px_count(check_mosaic_bytes(t.tile_w, t.tile_h, budget)?)?;
                let mut dec = Vec::with_capacity(tile_px);
                unpack_packed_rows(
                    &buf,
                    t.tile_w as usize,
                    t.tile_h as usize,
                    pack,
                    stride,
                    &mut dec,
                )?;
                Ok(dec)
            }
        }
    }

    fn decode_one_into(
        &self,
        idx: usize,
        source: &dyn ByteSource,
        mask: u16,
        dst: &mut [u16],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        match *self {
            Self::Ljpeg(ts) => {
                let t = ts[idx];
                let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
                ljpeg::decode_ljpeg_into(
                    &buf,
                    t.tile_w as usize,
                    t.tile_h as usize,
                    mask,
                    dst,
                    budget,
                )
            }
            Self::LjpegBayerQuad(ts) => {
                let t = ts[idx];
                let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
                ljpeg::decode_ljpeg_bayer_quad_into(
                    &buf,
                    t.tile_w as usize,
                    t.tile_h as usize,
                    mask,
                    dst,
                    budget,
                )
            }
            Self::Packed(_) => {
                let dec = self.decode_one(idx, source, mask, budget)?;
                dst.copy_from_slice(&dec);
                Ok(())
            }
        }
    }
}

pub(super) fn blit_tile_into_band(
    dec: &[u16],
    t: TileChunk,
    roi: Region,
    band_y0: u32,
    mask: u16,
    band: &mut [u16],
) {
    let ix0 = t.dst_x.max(roi.x);
    let iy0 = t.dst_y.max(roi.y);
    let ix1 = (t.dst_x + t.valid_w).min(roi.x_end());
    let iy1 = (t.dst_y + t.valid_h).min(roi.y_end());
    if ix0 >= ix1 || iy0 >= iy1 {
        return;
    }
    let tw = t.tile_w as usize;
    let rw = roi.w as usize;
    let copy_w = (ix1 - ix0) as usize;
    for y in iy0..iy1 {
        let src_off = ((y - t.dst_y) as usize) * tw + (ix0 - t.dst_x) as usize;
        let dst_off = ((y - band_y0) as usize) * rw + (ix0 - roi.x) as usize;
        for x in 0..copy_w {
            band[dst_off + x] = dec[src_off + x] & mask;
        }
    }
}

pub(super) fn decode_tiles_region<T: TileDecoder>(
    dctx: DecodeCtx<'_>,
    grid: TileGrid,
    tiles: &T,
    roi: Region,
) -> ImgResult<(Vec<u16>, u64)> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let tx0 = roi.x / grid.tile_w;
    let tx1 = (roi.x_end() - 1) / grid.tile_w;
    let ty0 = roi.y / grid.tile_h;
    let ty1 = (roi.y_end() - 1) / grid.tile_h;
    let cols = grid.cols as usize;

    let mut roi_payload = 0u64;
    let mut max_scratch = 0u64;
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            let t = tiles.chunk((ty as usize) * cols + (tx as usize));
            roi_payload = roi_payload.saturating_add(t.byte_count);
            max_scratch = max_scratch.max(tiles.scratch_bytes(t));
        }
    }
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_scratch))?;
    let px = alloc_px_count(out_bytes)?;

    let ty_count = (ty1 - ty0 + 1) as usize;
    let tx_count = (tx1 - tx0 + 1) as usize;
    let row_workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(ty_count, out_bytes, max_scratch, dctx.budget)
    } else {
        1
    };

    if row_workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let mut row_starts = Vec::with_capacity(ty_count);
        let mut row_heights = Vec::with_capacity(ty_count);
        for ty in ty0..=ty1 {
            let by0 = (ty * grid.tile_h).max(roi.y);
            let by1 = (ty * grid.tile_h)
                .saturating_add(grid.tile_h)
                .min(roi.y_end());
            row_starts.push(by0);
            row_heights.push(by1 - by0);
        }
        let mut bands = split_row_bands(&mut out, roi.w as usize, &row_heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + row_workers).min(bands.len());
            let batch_starts = &row_starts[base..end];
            run(&mut bands[base..end], &|i, band| {
                let ty = ty0 + (base + i) as u32;
                let by0 = batch_starts[i];
                for tx in tx0..=tx1 {
                    let idx = (ty as usize) * cols + (tx as usize);
                    let t = tiles.chunk(idx);
                    let dec = tiles.decode_one(idx, dctx.source, dctx.mask, dctx.budget)?;
                    blit_tile_into_band(&dec, t, roi, by0, dctx.mask, band);
                }
                Ok(())
            })?;
            base = end;
        }
        return Ok((out, max_scratch));
    }

    // Single tile row with multiple columns: dispatch bounded batches into reusable tile slots.
    if ty_count == 1
        && dctx.source.is_seekable()
        && let Some(run) = dctx.exec.executor
    {
        let tile_raw = check_mosaic_bytes(grid.tile_w, grid.tile_h, dctx.budget)?;
        let tile_px = alloc_px_count(tile_raw)?;
        let extra_slot = if tiles.decodes_in_place() {
            0
        } else {
            tile_raw
        };
        let col_workers = dctx.exec.active_workers(
            tx_count,
            out_bytes,
            max_scratch.saturating_add(extra_slot),
            dctx.budget,
        );
        if col_workers > 1 {
            let mut out = vec![0u16; px];
            let mut slots = vec![vec![0u16; tile_px]; col_workers];
            let mut base = 0usize;
            while base < tx_count {
                let batch = (tx_count - base).min(col_workers);
                {
                    let mut refs: Vec<&mut [u16]> =
                        slots[..batch].iter_mut().map(Vec::as_mut_slice).collect();
                    run(&mut refs, &|i, slot| {
                        let tx = tx0 + (base + i) as u32;
                        let idx = (ty0 as usize) * cols + (tx as usize);
                        tiles.decode_one_into(idx, dctx.source, dctx.mask, slot, dctx.budget)
                    })?;
                }
                for (i, slot) in slots[..batch].iter().enumerate() {
                    let tx = tx0 + (base + i) as u32;
                    let t = tiles.chunk((ty0 as usize) * cols + (tx as usize));
                    blit_tile_into_band(slot, t, roi, roi.y, dctx.mask, &mut out);
                }
                base += batch;
            }
            return Ok((out, max_scratch));
        }
    }

    let mut out = Vec::new();
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            let idx = (ty as usize) * cols + (tx as usize);
            let t = tiles.chunk(idx);
            let dec = tiles.decode_one(idx, dctx.source, dctx.mask, dctx.budget)?;
            if out.is_empty() {
                out = vec![0u16; px];
            }
            blit_tile_into_band(&dec, t, roi, roi.y, dctx.mask, &mut out);
        }
    }
    Ok((out, max_scratch))
}

#[derive(Clone, Copy)]
pub(super) struct StripSpan {
    pub(super) idx: usize,
    pub(super) strip_y0: u32,
    pub(super) iy0: u32,
    pub(super) iy1: u32,
}

pub(super) fn intersecting_strips<I: IntoIterator<Item = u32>>(
    rows_iter: I,
    roi: Region,
) -> Vec<StripSpan> {
    let mut spans = Vec::new();
    let mut y0 = 0u32;
    for (idx, rows) in rows_iter.into_iter().enumerate() {
        let y1 = y0.saturating_add(rows);
        let iy0 = y0.max(roi.y);
        let iy1 = y1.min(roi.y_end());
        if iy0 < iy1 {
            spans.push(StripSpan {
                idx,
                strip_y0: y0,
                iy0,
                iy1,
            });
        }
        y0 = y1;
        if y0 >= roi.y_end() {
            break;
        }
    }
    spans
}

pub(super) fn copy_strip_rows(
    dec: &[u16],
    full_w: usize,
    span: StripSpan,
    roi: Region,
    mask: u16,
    dst: &mut [u16],
) {
    let rw = roi.w as usize;
    let rx = roi.x as usize;
    for y in span.iy0..span.iy1 {
        let src_off = ((y - span.strip_y0) as usize) * full_w + rx;
        let dst_off = ((y - span.iy0) as usize) * rw;
        for x in 0..rw {
            dst[dst_off + x] = dec[src_off + x] & mask;
        }
    }
}

pub(super) fn decode_packed_strips_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    full_h: u32,
    strips: &[(StripChunk, RawPackFormat)],
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|(s, _)| s.rows), roi);
    let is_full = roi.x == 0 && roi.y == 0 && roi.w == full_w && roi.h == full_h;
    let seek_rows = !is_full && dctx.source.is_seekable();
    let span_read = |sp: StripSpan| -> ImgResult<(u64, u64, usize, usize)> {
        let (s, pack) = strips[sp.idx];
        let stride = pack.min_row_bytes(full_w)?;
        let skip_rows = (sp.iy0 - sp.strip_y0) as usize;
        let take_rows = (sp.iy1 - sp.iy0) as usize;
        if seek_rows {
            let off = s.offset + (skip_rows as u64) * (stride as u64);
            let len = (take_rows as u64) * (stride as u64);
            Ok((off, len, stride, 0))
        } else {
            Ok((s.offset, s.byte_count, stride, skip_rows * stride))
        }
    };
    let mut roi_payload = 0u64;
    let mut max_chunk_plus_row = 0u64;
    for &sp in &spans {
        let (_, len, _, _) = span_read(sp)?;
        roi_payload = roi_payload.saturating_add(len);
        let rows = u64::from(sp.iy1 - sp.iy0);
        let need = len.saturating_add(u64::from(full_w).saturating_mul(rows).saturating_mul(2));
        max_chunk_plus_row = max_chunk_plus_row.max(need);
    }
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;

    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_chunk_plus_row, dctx.budget)
    } else {
        1
    };
    if is_full && workers == 1 {
        let max_chunk = strips.iter().map(|(s, _)| s.byte_count).max().unwrap_or(0);
        dctx.budget
            .check_alloc_bytes(out_bytes.saturating_add(max_chunk))?;
        let px = alloc_px_count(out_bytes)?;
        let mut samples = Vec::new();
        for &(strip, pack) in strips {
            let buf = dctx.borrow_chunk(strip.offset, strip.byte_count)?;
            if samples.capacity() == 0 {
                samples.reserve_exact(px);
            }
            let stride = pack.min_row_bytes(full_w)?;
            unpack_packed_rows(
                &buf,
                full_w as usize,
                strip.rows as usize,
                pack,
                stride,
                &mut samples,
            )?;
        }
        return Ok(samples);
    }

    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_chunk_plus_row))?;
    let px = alloc_px_count(out_bytes)?;
    let fw = full_w as usize;
    let decode_span = |sp: StripSpan, dst: &mut [u16]| -> ImgResult<()> {
        let (_, pack) = strips[sp.idx];
        let (off, len, stride, buf_off) = span_read(sp)?;
        let buf = dctx.borrow_chunk(off, len)?;
        let take_rows = (sp.iy1 - sp.iy0) as usize;
        let mut dec = Vec::with_capacity(fw * take_rows);
        unpack_packed_rows(&buf[buf_off..], fw, take_rows, pack, stride, &mut dec)?;
        let local = StripSpan {
            strip_y0: sp.iy0,
            ..sp
        };
        copy_strip_rows(&dec, fw, local, roi, dctx.mask, dst);
        Ok(())
    };

    if workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
        let mut bands = split_row_bands(&mut out, roi.w as usize, &heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + workers).min(bands.len());
            let batch = &spans[base..end];
            run(&mut bands[base..end], &|i, band| {
                decode_span(batch[i], band)
            })?;
            base = end;
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    let rw = roi.w as usize;
    for sp in spans {
        let (_, pack) = strips[sp.idx];
        let (off, len, stride, buf_off) = span_read(sp)?;
        let buf = dctx.borrow_chunk(off, len)?;
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let take_rows = (sp.iy1 - sp.iy0) as usize;
        let mut dec = Vec::with_capacity(fw * take_rows);
        unpack_packed_rows(&buf[buf_off..], fw, take_rows, pack, stride, &mut dec)?;
        let local = StripSpan {
            strip_y0: sp.iy0,
            ..sp
        };
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        copy_strip_rows(&dec, fw, local, roi, dctx.mask, &mut out[d0..d1]);
    }
    Ok(out)
}

pub(super) fn decode_ljpeg_strips_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    full_h: u32,
    strips: &[StripChunk],
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|s| s.rows), roi);
    let roi_payload = sum_byte_counts(spans.iter().map(|sp| strips[sp.idx].byte_count));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;

    let max_scratch = spans
        .iter()
        .map(|sp| {
            let s = strips[sp.idx];
            let strip_raw = u64::from(full_w)
                .saturating_mul(u64::from(s.rows))
                .saturating_mul(2);
            s.byte_count
                .saturating_add(strip_raw)
                .saturating_add(ljpeg_row_scratch_bytes(full_w))
        })
        .max()
        .unwrap_or(0);
    let is_full = roi.x == 0 && roi.y == 0 && roi.w == full_w && roi.h == full_h;
    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_scratch, dctx.budget)
    } else {
        1
    };
    if is_full && workers == 1 {
        return decode_ljpeg_strips(dctx.source, full_w, full_h, strips, dctx.mask, dctx.budget);
    }

    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_scratch))?;
    let px = alloc_px_count(out_bytes)?;
    let fw = full_w as usize;
    if workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
        let mut bands = split_row_bands(&mut out, roi.w as usize, &heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + workers).min(bands.len());
            let batch = &spans[base..end];
            run(&mut bands[base..end], &|i, band| {
                let sp = batch[i];
                let s = strips[sp.idx];
                let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
                let dec = ljpeg::decode_ljpeg(&buf, fw, s.rows as usize, dctx.budget)?;
                copy_strip_rows(&dec, fw, sp, roi, dctx.mask, band);
                Ok(())
            })?;
            base = end;
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    let rw = roi.w as usize;
    for sp in spans {
        let s = strips[sp.idx];
        let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
        let dec = ljpeg::decode_ljpeg(&buf, fw, s.rows as usize, dctx.budget)?;
        drop(buf);
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        copy_strip_rows(&dec, fw, sp, roi, dctx.mask, &mut out[d0..d1]);
    }
    Ok(out)
}

#[derive(Default)]
pub(super) struct ExifCommonMeta {
    pub(super) serial_number: Option<String>,
    pub(super) color_space: Option<u16>,
    pub(super) lens_info: Option<[f32; 4]>,
    pub(super) cfa_pattern: Option<CfaPattern>,
}

/// Extract common EXIF tags (`0xA001` ColorSpace, `0xA302` CFAPattern, `0xA431` BodySerialNumber,
/// `0xA432` LensSpecification) from an already-parsed EXIF IFD.
pub(super) fn read_exif_common<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    exif: &ParsedIfd,
    label: &str,
) -> ImgResult<ExifCommonMeta> {
    const MAX_EXIF_SERIAL_BYTES: u64 = 128;
    let serial_number = read_bounded_ascii(
        ctx,
        exif,
        TAG_EXIF_BODY_SERIAL,
        MAX_EXIF_SERIAL_BYTES,
        label,
    )?;
    let color_space = ctx
        .optional_tag_u64(exif, TAG_EXIF_COLOR_SPACE)?
        .filter(|&v| matches!(v, 1 | 2 | 0xFFFF))
        .map(|v| v as u16);
    let lens_info = read_exif_lens_spec(ctx, exif, TAG_EXIF_LENS_SPEC, label)?;
    let cfa_pattern = if let Some(tag) = exif.raw_tags.get(&TAG_EXIF_CFA_PATTERN)
        && tag.payload_bytes == 8
    {
        let bytes = ctx.read_tag_bytes(tag)?;
        // EXIF 0xA302 encodes (cols, rows) as u16; some LE cameras (e.g. Pentax K-1 II) emit
        // big-endian `[0, 2, 0, 2]`.
        if matches!(&bytes[0..4], [0, 2, 0, 2] | [2, 0, 2, 0]) {
            Some(cfa_bytes_to_pattern(&bytes[4..8])?)
        } else {
            None
        }
    } else {
        None
    };
    Ok(ExifCommonMeta {
        serial_number,
        color_space,
        lens_info,
        cfa_pattern,
    })
}

/// Read a file-relative MakerNote IFD at `ifd_off` with `CycleGuard` and `check_depth(2)`,
/// bounding internal tag payloads against `max_metadata_bytes` without double-counting the
/// enclosing `0x927C` MakerNote payload already tracked on `walk.metadata_bytes`.
pub(super) fn read_makernote_ifd_at<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
    ifd_off: u64,
    big_endian: bool,
    label: &str,
) -> ImgResult<ParsedIfd> {
    if ifd_off < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            format!("{label} IFD offset overlaps TIFF header"),
            Some(ifd_off),
            ctx.header_bytes,
            ifd_off,
        ));
    }
    ctx.budget.check_depth(2)?;
    let mn_ctx = TiffReaderCtx {
        source: ctx.source,
        header_bytes: ctx.header_bytes,
        source_len: ctx.source_len,
        big_endian,
        is_bigtiff: false,
        budget: ctx.budget,
    };
    walk.guard.enter(ifd_off)?;
    let mut local_meta = 0u64;
    let res = mn_ctx.read_ifd(ifd_off, &mut walk.total_entries, &mut local_meta);
    walk.guard.leave();
    res
}

/// Map a `[R, G1, G2, B]` per-channel quad into the mosaic's 2×2 Bayer phase order
/// `[(0,0), (0,1), (1,0), (1,1)]`.
#[inline]
pub(super) fn rggb_to_bayer_quad([r, g1, g2, b]: [f32; 4], cfa: CfaPattern) -> [f32; 4] {
    match cfa {
        CfaPattern::Rggb => [r, g1, g2, b],
        CfaPattern::Grbg => [g1, r, b, g2],
        CfaPattern::Gbrg => [g1, b, r, g2],
        CfaPattern::Bggr => [b, g1, g2, r],
        _ => [r, g1, g2, b],
    }
}

/// Build a full-frame or ROI [`RawMosaicBuffer`] with CFA phase shifted to `(roi.x, roi.y)`
/// and `supports_roi = true`.
pub(super) fn build_roi_mosaic(
    meta: &CameraRawMetadata,
    roi: Region,
    samples: Vec<u16>,
    seek_tier: SeekTier,
) -> ImgResult<RawMosaicBuffer> {
    let mut mosaic = if roi.x == 0 && roi.y == 0 && roi.w == meta.width && roi.h == meta.height {
        build_mosaic(meta, samples, seek_tier, None)?
    } else {
        let crop = CropRect {
            left: roi.x,
            top: roi.y,
            width: roi.w,
            height: roi.h,
        };
        let (cfa, xp) = shift_cfa_for_crop(meta.cfa_pattern, meta.xtrans_pattern, crop)?;
        let mut roi_meta = meta.clone();
        roi_meta.width = roi.w;
        roi_meta.height = roi.h;
        roi_meta.cfa_pattern = cfa;
        roi_meta.xtrans_pattern = xp;
        roi_meta.estimated_live_bytes = u64::from(roi.w)
            .saturating_mul(u64::from(roi.h))
            .saturating_mul(2);
        build_mosaic(&roi_meta, samples, seek_tier, None)?
    };
    mosaic.capabilities.supports_roi = true;
    Ok(mosaic)
}

/// Single-lookup 12-bit prefix-free Huffman + ITU-T T.81 sign-extension table supporting
/// arbitrary (including non-canonical) codes of length `1..=12` and categories `0..=15`.
///
/// Packed `u64` layout (`0` = unassigned/invalid prefix):
/// - bits `0..6`: `total = code_len + ssss` (`1..=27`)
/// - bits `8..14`: `code_len` (`1..=12`)
/// - bits `16..22`: `63 - ssss` (`48..=63`)
/// - bits `32..64`: signed `i32` bias (`0` for `ssss == 0`, else `(-1 << ssss) + 1`)
pub(super) struct PrefixHuff12 {
    lut: Box<[u64; 4096]>,
}

impl PrefixHuff12 {
    pub(super) fn build(
        entries: &[(u8, u16, u8)],
        require_complete: bool,
        label: &str,
    ) -> ImgResult<Self> {
        let mut lut = Box::new([0u64; 4096]);
        let mut covered = 0usize;
        for &(ssss, code, len) in entries {
            if !(1..=12).contains(&len) || ssss > 15 || code >= (1u16 << len) {
                return Err(ImgError::malformed(
                    format!("{label} invalid entry (sym={ssss}, code=0x{code:X}, len={len})"),
                    None,
                ));
            }
            let total = u64::from(len) + u64::from(ssss);
            let bias: i32 = if ssss == 0 { 0 } else { (-1i32 << ssss) + 1 };
            let packed = total
                | (u64::from(len) << 8)
                | (u64::from(63 - ssss) << 16)
                | (u64::from(bias as u32) << 32);
            let shift = 12 - usize::from(len);
            let base = usize::from(code) << shift;
            let span = 1usize << shift;
            for slot in &mut lut[base..base + span] {
                if *slot != 0 {
                    return Err(ImgError::malformed(
                        format!("{label} contains overlapping Huffman prefixes"),
                        None,
                    ));
                }
                *slot = packed;
            }
            covered += span;
        }
        if require_complete && covered != 4096 {
            return Err(ImgError::malformed(
                format!("{label} is incomplete ({covered}/4096 slots covered)"),
                None,
            ));
        }
        Ok(Self { lut })
    }

    #[cold]
    #[inline(never)]
    fn err_decode(entry: u64, bits_left: u32, label: &str) -> ImgError {
        if entry != 0 || bits_left < 12 {
            ImgError::malformed(format!("truncated {label} bitstream"), None)
        } else {
            ImgError::malformed(format!("invalid {label} Huffman prefix"), None)
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    pub(super) fn decode_diff(&self, br: &mut MsbBitReader<'_>, label: &str) -> ImgResult<i32> {
        let (buf, left) = br.peek_buf(27);
        let entry = self.lut[(buf >> 52) as usize];
        let total = (entry as u32) & 0x3F;
        if entry == 0 || left < total {
            return Err(Self::err_decode(entry, left, label));
        }
        br.consume(total);
        let shifted = buf.wrapping_shl((entry >> 8) as u32);
        let raw = ((shifted >> 1).wrapping_shr((entry >> 16) as u32)) as i32;
        let neg_mask = !((shifted as i64) >> 63) as i32;
        Ok(raw + (neg_mask & ((entry as i64) >> 32) as i32))
    }
}

/// Decode unstuffed 2×2-`vpred` Huffman DPCM strips (shared by Pentax PEF `65535` and
/// Samsung SRW `32772`) directly into the requested `roi`, stopping at `sp.iy1` without
/// allocating a full-frame scratch buffer.
pub(super) fn decode_vpred_dpcm_strips_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    strips: &[StripChunk],
    tbl: &PrefixHuff12,
    vpred_init: [[i32; 2]; 2],
    roi: Region,
    label: &'static str,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|s| s.rows), roi);
    let roi_payload = sum_byte_counts(spans.iter().map(|sp| strips[sp.idx].byte_count));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;
    let max_chunk = spans
        .iter()
        .map(|sp| strips[sp.idx].byte_count)
        .max()
        .unwrap_or(0);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_chunk))?;
    let px = alloc_px_count(out_bytes)?;
    let fw = full_w as usize;
    let rw = roi.w as usize;
    let rx = roi.x as usize;
    let rx_end = rx + rw;
    let full_row = rx == 0 && roi.w == full_w;
    let max_val = i32::from(dctx.mask);

    let decode_buf = |buf: &[u8], sp: StripSpan, dst: &mut [u16]| -> ImgResult<()> {
        let mut br = MsbBitReader::new(buf, label);
        let mut vpred = vpred_init;
        let skip_rows = (sp.iy0 - sp.strip_y0) as usize;
        let end_row = (sp.iy1 - sp.strip_y0) as usize;
        for y in 0..end_row {
            let ry = y & 1;
            let mut hpred = vpred[ry];
            if y >= skip_rows && full_row {
                let row = &mut dst[(y - skip_rows) * rw..(y - skip_rows + 1) * rw];
                for (x, slot) in row.iter_mut().enumerate() {
                    let diff = tbl.decode_diff(&mut br, label)?;
                    let cx = x & 1;
                    let val = hpred[cx].saturating_add(diff);
                    if val < 0 || val > max_val {
                        return Err(ImgError::malformed(
                            format!("{label} sample {val} out of range 0..={max_val}"),
                            None,
                        ));
                    }
                    hpred[cx] = val;
                    if x < 2 {
                        vpred[ry][cx] = val;
                    }
                    *slot = val as u16;
                }
            } else if y >= skip_rows {
                let row = &mut dst[(y - skip_rows) * rw..(y - skip_rows + 1) * rw];
                for x in 0..fw {
                    let diff = tbl.decode_diff(&mut br, label)?;
                    let cx = x & 1;
                    let val = hpred[cx].saturating_add(diff);
                    if val < 0 || val > max_val {
                        return Err(ImgError::malformed(
                            format!("{label} sample {val} out of range 0..={max_val}"),
                            None,
                        ));
                    }
                    hpred[cx] = val;
                    if x < 2 {
                        vpred[ry][cx] = val;
                    }
                    if x >= rx && x < rx_end {
                        row[x - rx] = val as u16;
                    }
                }
            } else {
                for vp in vpred[ry].iter_mut().take(fw) {
                    let diff = tbl.decode_diff(&mut br, label)?;
                    let val = vp.saturating_add(diff);
                    if val < 0 || val > max_val {
                        return Err(ImgError::malformed(
                            format!("{label} sample {val} out of range 0..={max_val}"),
                            None,
                        ));
                    }
                    *vp = val;
                }
                for _ in 2..fw {
                    let _ = tbl.decode_diff(&mut br, label)?;
                }
            }
        }
        Ok(())
    };

    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_chunk, dctx.budget)
    } else {
        1
    };
    if workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
        let mut bands = split_row_bands(&mut out, rw, &heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + workers).min(bands.len());
            let batch = &spans[base..end];
            run(&mut bands[base..end], &|i, band| {
                let sp = batch[i];
                let s = strips[sp.idx];
                let buf = dctx.borrow_chunk(s.offset, s.byte_count)?;
                decode_buf(&buf, sp, band)
            })?;
            base = end;
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for sp in spans {
        let s = strips[sp.idx];
        let buf = dctx.borrow_chunk(s.offset, s.byte_count)?;
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        decode_buf(&buf, sp, &mut out[d0..d1])?;
    }
    Ok(out)
}
