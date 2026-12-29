//! Clean-room, `ResourceBudget`-bounded ZIP / Capture One `.eip` container
//! span inspector (PKWARE APPNOTE.TXT / ISO/IEC 21320-1).
//!
//! Reads only the End of Central Directory (and optional ZIP64 locator/record),
//! the Central Directory, and each entry's Local File Header via bounded
//! positional [`ByteSource`] range reads — never decompressing or reading entry
//! payloads. Fails closed on:
//!
//! - Path traversal (`..`, `.`), absolute paths, backslashes, Windows drive
//!   prefixes, NUL/control bytes, non-UTF-8 names, empty segments, duplicate
//!   normalized paths, and file-vs-directory prefix collisions.
//! - Unix symlinks (`S_IFLNK`) and special files (FIFOs, sockets, char/block
//!   devices), plus Windows/NTFS reparse points (`0x0400`).
//! - Size and compression-ratio zip bombs (per-entry, cumulative, and
//!   whole-archive) under [`ResourceBudget`] and [`ZipInspectOptions`].
//! - Overlapping local-header / compressed-payload spans (Fifield bombs),
//!   entries extending into the central directory, and overflowing offsets.
//! - Multi-disk archives, truncated/malformed extra fields, CD/LFH header
//!   mismatches (including filename spoofing), `Stored` size mismatches, and
//!   encrypted entries (unless explicitly permitted by [`ZipInspectOptions`]).
//!
//! Gated to `not(target_arch = "wasm32")` so `minimal` and `web_default` WASM
//! bundles remain byte-identical (`+0 B`).

use std::collections::BTreeMap;

use libimg_core::{BudgetKind, ImgError, ImgResult, IoErrorKind, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::coalesce::ByteRange;
use crate::cursor::SafeCursor;
use crate::source::{ByteSource, SliceSource};

const SIG_LFH: u32 = 0x0403_4b50;
const SIG_CDFH: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const SIG_ZIP64_EOCD: u32 = 0x0606_4b50;
const SIG_ZIP64_LOCATOR: u32 = 0x0706_4b50;

const EOCD_FIXED_LEN: u64 = 22;
const MAX_EOCD_COMMENT_LEN: u64 = 65_535;
const ZIP64_LOCATOR_LEN: u64 = 20;
const ZIP64_EOCD_FIXED_LEN: u64 = 56;
const CDFH_FIXED_LEN: u64 = 46;
const LFH_FIXED_LEN: u64 = 30;
const EXTRA_ID_ZIP64: u16 = 0x0001;

const FLAG_ENCRYPTED: u16 = 0x0001;
const FLAG_DATA_DESCRIPTOR: u16 = 0x0008;
const FLAG_STRONG_ENCRYPTION: u16 = 0x0040;

const HOST_OS_MSDOS: u8 = 0;
const HOST_OS_UNIX: u8 = 3;
const HOST_OS_NTFS: u8 = 10;
const HOST_OS_OSX: u8 = 19;

const S_IFMT: u32 = 0o170_000;
const S_IFDIR: u32 = 0o040_000;
const S_IFREG: u32 = 0o100_000;
const S_IFLNK: u32 = 0o120_000;

const DOS_ATTR_DIRECTORY: u32 = 0x0010;
const WIN_ATTR_REPARSE_POINT: u32 = 0x0400;

/// Default maximum entry count accepted by [`ZipInspectOptions`].
pub const DEFAULT_MAX_ZIP_ENTRIES: u32 = 4_096;
/// Hard upper bound on entry count regardless of [`ZipInspectOptions`].
pub const MAX_ZIP_ENTRIES: u32 = 65_536;
/// Hard upper bound on central-directory byte size (`16 MiB`).
pub const MAX_ZIP_CD_BYTES: u64 = 16 * 1024 * 1024;
/// Hard upper bound on a single entry filename in bytes.
pub const MAX_ZIP_NAME_BYTES: usize = 4_096;

/// ZIP compression method identifier (APPNOTE §4.4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZipCompression {
    /// Method `0`: uncompressed (`compressed_size == uncompressed_size`).
    Stored,
    /// Method `8`: RFC 1951 DEFLATE.
    Deflate,
    /// Any other method code (recorded without decompressing).
    Other(u16),
}

impl ZipCompression {
    /// Construct from a raw 16-bit APPNOTE compression method code.
    #[inline]
    pub const fn from_raw(code: u16) -> Self {
        match code {
            0 => Self::Stored,
            8 => Self::Deflate,
            other => Self::Other(other),
        }
    }

    /// Return the raw 16-bit APPNOTE compression method code.
    #[inline]
    pub const fn raw_code(self) -> u16 {
        match self {
            Self::Stored => 0,
            Self::Deflate => 8,
            Self::Other(code) => code,
        }
    }
}

/// Advisory classification of an entry inside a Capture One `.eip` archive
/// based strictly on its validated path/extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EipEntryRole {
    /// Directory entry.
    Directory,
    /// Package manifest (`Manifest.xml` at archive root or nested).
    Manifest,
    /// Camera RAW or TIFF original payload (e.g. `.iiq`, `.dng`, `.cr3`, `.nef`).
    RawImage,
    /// Capture One XML adjustment sidecar (`.cos`).
    Settings,
    /// Capture One layer mask sidecar (`.comask`).
    Mask,
    /// Embedded ICC color profile (`.icc` / `.icm`).
    ColorProfile,
    /// Lens Cast Calibration profile (`.lcc`).
    LensCast,
    /// XMP metadata sidecar (`.xmp`).
    SidecarXmp,
    /// Any other archive member.
    Other,
}

/// Options tightening [`inspect_zip_source_with_options`] alongside [`ResourceBudget`].
///
/// Options can only tighten, never relax, the limits in [`ResourceBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZipInspectOptions {
    /// Maximum number of central-directory entries (must be in `1..=MAX_ZIP_ENTRIES`).
    pub max_entries: u32,
    /// Optional stricter ceiling on cumulative uncompressed bytes across all
    /// entries (always intersected with `budget.max_total_bytes`).
    pub max_total_uncompressed_bytes: Option<u64>,
    /// Optional stricter ceiling on per-entry and cumulative compression ratio
    /// (always intersected with `budget.max_decompressed_ratio`).
    pub max_compression_ratio: Option<u32>,
    /// When `true` (default), reject entries with traditional or strong
    /// encryption flags set.
    pub reject_encrypted: bool,
}

impl Default for ZipInspectOptions {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_ZIP_ENTRIES,
            max_total_uncompressed_bytes: None,
            max_compression_ratio: None,
            reject_encrypted: true,
        }
    }
}

impl ZipInspectOptions {
    /// Validate that option bounds are strictly positive and within hard caps.
    pub fn validate(&self) -> ImgResult<()> {
        if self.max_entries == 0 || self.max_entries > MAX_ZIP_ENTRIES {
            return Err(ImgError::malformed_bounds(
                "ZipInspectOptions::max_entries out of range 1..=MAX_ZIP_ENTRIES",
                None,
                u64::from(MAX_ZIP_ENTRIES),
                u64::from(self.max_entries),
            ));
        }
        if self.max_total_uncompressed_bytes == Some(0) {
            return Err(ImgError::malformed(
                "ZipInspectOptions::max_total_uncompressed_bytes must be non-zero",
                None,
            ));
        }
        if self.max_compression_ratio == Some(0) {
            return Err(ImgError::malformed(
                "ZipInspectOptions::max_compression_ratio must be non-zero",
                None,
            ));
        }
        Ok(())
    }
}

/// Validated metadata and byte spans for a single ZIP / `.eip` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZipEntrySpan {
    /// Validated relative UTF-8 path (trailing `/` preserved for directories).
    pub name: String,
    /// `true` for directory entries (`compressed_size == uncompressed_size == 0`).
    pub is_dir: bool,
    /// Compression method declared identically in CDFH and LFH.
    pub compression: ZipCompression,
    /// CRC-32 declared in the Central Directory (not verified against payload bytes).
    pub crc32: u32,
    /// Compressed payload length in bytes.
    pub compressed_size: u64,
    /// Declared uncompressed payload length in bytes.
    pub uncompressed_size: u64,
    /// Exact byte span of the Local File Header (fixed 30 B + name + extra).
    pub local_header_range: ByteRange,
    /// Exact byte span of the entry's raw (compressed or stored) payload bytes.
    pub data_range: ByteRange,
    /// General-purpose bit flag from the Central Directory.
    pub flags: u16,
    /// `true` when bit 0 or bit 6 (encryption) is set, or method is WinZip AES (`99`).
    pub is_encrypted: bool,
    /// `true` when bit 3 (trailing data descriptor) is set.
    pub has_data_descriptor: bool,
    /// `version made by` from the Central Directory.
    pub version_made_by: u16,
    /// `version needed to extract` from the Central Directory.
    pub version_needed: u16,
}

impl ZipEntrySpan {
    /// Returns `true` when this is an uncompressed (`Stored`) non-directory entry
    /// whose raw bytes can be range-read directly from [`Self::data_range`].
    #[inline]
    pub const fn is_stored(&self) -> bool {
        !self.is_dir && matches!(self.compression, ZipCompression::Stored)
    }

    /// Classify this entry's advisory role in a Capture One `.eip` archive.
    pub fn eip_role(&self) -> EipEntryRole {
        if self.is_dir {
            return EipEntryRole::Directory;
        }
        let file_name = self.name.rsplit('/').next().unwrap_or(&self.name);
        if file_name.eq_ignore_ascii_case("manifest.xml") {
            return EipEntryRole::Manifest;
        }
        let Some((_, ext)) = file_name.rsplit_once('.') else {
            return EipEntryRole::Other;
        };
        let lower = ext.to_ascii_lowercase();
        match lower.as_str() {
            "cos" => EipEntryRole::Settings,
            "comask" => EipEntryRole::Mask,
            "icc" | "icm" => EipEntryRole::ColorProfile,
            "lcc" => EipEntryRole::LensCast,
            "xmp" => EipEntryRole::SidecarXmp,
            "iiq" | "dng" | "cr2" | "cr3" | "nef" | "arw" | "orf" | "rw2" | "raf" | "pef"
            | "srw" | "rwl" | "3fr" | "mos" | "erf" | "mrw" | "fff" | "tif" | "tiff" => {
                EipEntryRole::RawImage
            }
            _ => EipEntryRole::Other,
        }
    }
}

/// Validated, non-overlapping index of a ZIP / `.eip` archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZipArchiveIndex {
    /// Total archive byte length reported by the [`ByteSource`].
    pub archive_len: u64,
    /// `true` when the archive uses ZIP64 EOCD records or ZIP64 extra fields.
    pub is_zip64: bool,
    /// Byte offset of the classic 22-byte EOCD record.
    pub eocd_offset: u64,
    /// Length of the trailing EOCD archive comment in bytes.
    pub comment_len: u16,
    /// Exact byte span of the Central Directory.
    pub central_dir_range: ByteRange,
    /// Sum of `compressed_size` across all entries.
    pub total_compressed_bytes: u64,
    /// Sum of `uncompressed_size` across all entries.
    pub total_uncompressed_bytes: u64,
    /// Validated entries in Central Directory order.
    pub entries: Vec<ZipEntrySpan>,
}

impl ZipArchiveIndex {
    /// Return the first entry matching `role` (in Central Directory order).
    pub fn find_eip_role(&self, role: EipEntryRole) -> Option<&ZipEntrySpan> {
        self.entries.iter().find(|e| e.eip_role() == role)
    }

    /// Look up an entry by exact validated path name.
    pub fn get(&self, name: &str) -> Option<&ZipEntrySpan> {
        self.entries.iter().find(|e| e.name == name)
    }
}

struct ZipReader<'a, S: ?Sized> {
    source: &'a S,
    budget: &'a ResourceBudget,
    bytes_read: u64,
    range_requests: u64,
    live_bytes: u64,
}

impl<'a, S: ByteSource + ?Sized> ZipReader<'a, S> {
    fn new(source: &'a S, budget: &'a ResourceBudget) -> Self {
        Self {
            source,
            budget,
            bytes_read: 0,
            range_requests: 0,
            live_bytes: 0,
        }
    }

    fn charge_live(&mut self, add: u64) -> ImgResult<()> {
        let next = self.live_bytes.checked_add(add).ok_or_else(|| {
            ImgError::overflow("zip_live_bytes", Some(self.live_bytes), Some(add))
        })?;
        self.budget.check_alloc_bytes(next)?;
        self.live_bytes = next;
        Ok(())
    }

    fn release_live(&mut self, sub: u64) {
        self.live_bytes = self.live_bytes.saturating_sub(sub);
    }

    fn alloc_bytes(&mut self, len: usize) -> ImgResult<Vec<u8>> {
        let len_u64 = len as u64;
        self.charge_live(len_u64)?;
        let mut buf = Vec::new();
        if buf.try_reserve_exact(len).is_err() {
            self.release_live(len_u64);
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.budget.max_live_bytes,
                self.live_bytes.saturating_add(len_u64),
            ));
        }
        buf.resize(len, 0);
        Ok(buf)
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> ImgResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let next_bytes = self
            .bytes_read
            .checked_add(dst.len() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "zip_bytes_read",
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
            let cur_off = offset.checked_add(filled as u64).ok_or_else(|| {
                ImgError::overflow("zip_read_offset", Some(offset), Some(filled as u64))
            })?;
            match self.source.read_at(cur_off, &mut dst[filled..]) {
                Ok(0) => {
                    return Err(ImgError::IoError {
                        io_kind: IoErrorKind::UnexpectedEof,
                        message: format!(
                            "unexpected EOF reading ZIP at offset {cur_off} (needed {} bytes)",
                            dst.len() - filled
                        ),
                        offset: Some(cur_off),
                    });
                }
                Ok(n) => {
                    if n > dst.len() - filled {
                        return Err(ImgError::malformed(
                            "ByteSource returned more bytes than destination slice",
                            Some(cur_off),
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
        Ok(())
    }
}

struct EocdInfo {
    eocd_offset: u64,
    comment_len: u16,
    cd_offset: u64,
    cd_size: u64,
    total_entries: u64,
    is_zip64: bool,
}

fn locate_eocd<S: ByteSource + ?Sized>(
    reader: &mut ZipReader<'_, S>,
    total_len: u64,
) -> ImgResult<EocdInfo> {
    if total_len < EOCD_FIXED_LEN {
        return Err(ImgError::malformed(
            "ZIP archive shorter than 22-byte EOCD record",
            Some(0),
        ));
    }
    // Fast path: most ZIP / .eip archives have no trailing comment, so probe
    // only the final 22-byte EOCD (+ 20-byte optional ZIP64 locator) first to
    // avoid reading into the preceding entry's payload.
    let sig_bytes = SIG_EOCD.to_le_bytes();
    let fast_len_u64 = total_len.min(EOCD_FIXED_LEN + ZIP64_LOCATOR_LEN);
    let fast_len = fast_len_u64 as usize;
    let mut fast_buf = [0u8; (EOCD_FIXED_LEN + ZIP64_LOCATOR_LEN) as usize];
    reader.read_exact_at(total_len - fast_len_u64, &mut fast_buf[..fast_len])?;
    let fast_eocd_rel = fast_len - EOCD_FIXED_LEN as usize;
    let fast_hit = fast_buf[fast_eocd_rel..fast_eocd_rel + 4] == sig_bytes
        && u16::from_le_bytes([fast_buf[fast_eocd_rel + 20], fast_buf[fast_eocd_rel + 21]]) == 0;

    let (eocd_offset, eocd_bytes, raw_locator) = if fast_hit {
        let mut eb = [0u8; EOCD_FIXED_LEN as usize];
        eb.copy_from_slice(&fast_buf[fast_eocd_rel..fast_len]);
        let loc = if fast_eocd_rel >= ZIP64_LOCATOR_LEN as usize
            && fast_buf[fast_eocd_rel - ZIP64_LOCATOR_LEN as usize
                ..fast_eocd_rel - ZIP64_LOCATOR_LEN as usize + 4]
                == SIG_ZIP64_LOCATOR.to_le_bytes()
        {
            let mut arr = [0u8; 20];
            arr.copy_from_slice(
                &fast_buf[fast_eocd_rel - ZIP64_LOCATOR_LEN as usize..fast_eocd_rel],
            );
            Some(arr)
        } else {
            None
        };
        (total_len - EOCD_FIXED_LEN, eb, loc)
    } else {
        let tail_cap = EOCD_FIXED_LEN + MAX_EOCD_COMMENT_LEN + ZIP64_LOCATOR_LEN;
        let tail_len_u64 = total_len.min(tail_cap);
        let tail_len = usize::try_from(tail_len_u64)
            .map_err(|_| ImgError::overflow("zip_tail_len", Some(tail_len_u64), None))?;
        let tail_start = total_len - tail_len_u64;
        let mut tail = reader.alloc_bytes(tail_len)?;
        reader.read_exact_at(tail_start, &mut tail)?;

        let min_eocd_off = total_len.saturating_sub(EOCD_FIXED_LEN + MAX_EOCD_COMMENT_LEN);
        let min_rel = (min_eocd_off - tail_start) as usize;
        let max_rel = tail_len - EOCD_FIXED_LEN as usize;

        let mut found_rel = None;
        for rel in (min_rel..=max_rel).rev() {
            if tail[rel..rel + 4] == sig_bytes {
                let comment_len = u16::from_le_bytes([tail[rel + 20], tail[rel + 21]]);
                let eocd_off = tail_start + rel as u64;
                if eocd_off
                    .checked_add(EOCD_FIXED_LEN)
                    .and_then(|v| v.checked_add(u64::from(comment_len)))
                    == Some(total_len)
                {
                    found_rel = Some(rel);
                    break;
                }
            }
        }

        let Some(rel) = found_rel else {
            reader.release_live(tail_len_u64);
            return Err(ImgError::malformed(
                "ZIP End of Central Directory (EOCD) record not found or has trailing bytes",
                Some(total_len),
            ));
        };
        let mut eb = [0u8; EOCD_FIXED_LEN as usize];
        eb.copy_from_slice(&tail[rel..rel + EOCD_FIXED_LEN as usize]);
        let loc = if rel >= ZIP64_LOCATOR_LEN as usize
            && tail[rel - ZIP64_LOCATOR_LEN as usize..rel - ZIP64_LOCATOR_LEN as usize + 4]
                == SIG_ZIP64_LOCATOR.to_le_bytes()
        {
            let lstart = rel - ZIP64_LOCATOR_LEN as usize;
            let mut arr = [0u8; 20];
            arr.copy_from_slice(&tail[lstart..rel]);
            Some(arr)
        } else {
            None
        };
        drop(tail);
        reader.release_live(tail_len_u64);
        (tail_start + rel as u64, eb, loc)
    };

    let mut cur = SafeCursor::new(&eocd_bytes);
    let _sig = cur.read_u32_le()?;
    let disk_no = cur.read_u16_le()?;
    let cd_disk = cur.read_u16_le()?;
    let entries_on_disk = cur.read_u16_le()?;
    let total_entries_16 = cur.read_u16_le()?;
    let cd_size_32 = cur.read_u32_le()?;
    let cd_offset_32 = cur.read_u32_le()?;
    let comment_len = cur.read_u16_le()?;

    let needs_zip64 = disk_no == u16::MAX
        || cd_disk == u16::MAX
        || entries_on_disk == u16::MAX
        || total_entries_16 == u16::MAX
        || cd_size_32 == u32::MAX
        || cd_offset_32 == u32::MAX;

    // Ignore coincidental `PK\x06\x07` bytes inside the last CDFH when a
    // classic EOCD already claims the central directory ends right at EOCD.
    let classic_cd_abuts =
        u64::from(cd_offset_32).checked_add(u64::from(cd_size_32)) == Some(eocd_offset);
    let locator_bytes = if needs_zip64 || !classic_cd_abuts {
        raw_locator
    } else {
        None
    };

    if needs_zip64 && locator_bytes.is_none() {
        return Err(ImgError::malformed(
            "ZIP EOCD contains ZIP64 sentinel without a preceding ZIP64 EOCD locator",
            Some(eocd_offset),
        ));
    }

    if let Some(loc) = locator_bytes {
        let loc_offset = eocd_offset - ZIP64_LOCATOR_LEN;
        let mut lcur = SafeCursor::new(&loc);
        let _lsig = lcur.read_u32_le()?;
        let z64_disk = lcur.read_u32_le()?;
        let z64_eocd_offset = lcur.read_u64_le()?;
        let total_disks = lcur.read_u32_le()?;
        if z64_disk != 0 || (total_disks != 1 && total_disks != 0) {
            return Err(ImgError::unsupported(
                "multi-disk ZIP64 archives are not supported",
                None,
            ));
        }
        let min_end = z64_eocd_offset
            .checked_add(ZIP64_EOCD_FIXED_LEN)
            .ok_or_else(|| ImgError::overflow("zip64_eocd_end", Some(z64_eocd_offset), None))?;
        if min_end > loc_offset {
            return Err(ImgError::malformed(
                "ZIP64 EOCD offset out of bounds or overlaps locator",
                Some(loc_offset),
            ));
        }
        let mut zbuf = [0u8; ZIP64_EOCD_FIXED_LEN as usize];
        reader.read_exact_at(z64_eocd_offset, &mut zbuf)?;
        let mut zcur = SafeCursor::new(&zbuf);
        let zsig = zcur.read_u32_le()?;
        if zsig != SIG_ZIP64_EOCD {
            return Err(ImgError::malformed(
                "invalid ZIP64 EOCD signature",
                Some(z64_eocd_offset),
            ));
        }
        let z64_rec_size = zcur.read_u64_le()?;
        if z64_rec_size < 44 {
            return Err(ImgError::malformed(
                "ZIP64 EOCD record size smaller than 44 bytes",
                Some(z64_eocd_offset),
            ));
        }
        let z64_end = z64_eocd_offset
            .checked_add(12)
            .and_then(|v| v.checked_add(z64_rec_size))
            .ok_or_else(|| {
                ImgError::overflow("zip64_eocd_size", Some(z64_eocd_offset), Some(z64_rec_size))
            })?;
        if z64_end != loc_offset {
            return Err(ImgError::malformed(
                "ZIP64 EOCD record does not end immediately before ZIP64 locator",
                Some(z64_eocd_offset),
            ));
        }
        let _ver_made = zcur.read_u16_le()?;
        let _ver_needed = zcur.read_u16_le()?;
        let z_disk = zcur.read_u32_le()?;
        let z_cd_disk = zcur.read_u32_le()?;
        let z_entries_disk = zcur.read_u64_le()?;
        let z_total_entries = zcur.read_u64_le()?;
        let z_cd_size = zcur.read_u64_le()?;
        let z_cd_offset = zcur.read_u64_le()?;

        if z_disk != 0 || z_cd_disk != 0 || z_entries_disk != z_total_entries {
            return Err(ImgError::unsupported(
                "multi-disk ZIP64 archives are not supported",
                None,
            ));
        }
        if (disk_no != u16::MAX && u32::from(disk_no) != z_disk)
            || (cd_disk != u16::MAX && u32::from(cd_disk) != z_cd_disk)
            || (entries_on_disk != u16::MAX && u64::from(entries_on_disk) != z_entries_disk)
            || (total_entries_16 != u16::MAX && u64::from(total_entries_16) != z_total_entries)
            || (cd_size_32 != u32::MAX && u64::from(cd_size_32) != z_cd_size)
            || (cd_offset_32 != u32::MAX && u64::from(cd_offset_32) != z_cd_offset)
        {
            return Err(ImgError::malformed(
                "ZIP EOCD and ZIP64 EOCD fields disagree",
                Some(z64_eocd_offset),
            ));
        }
        let cd_end = z_cd_offset.checked_add(z_cd_size).ok_or_else(|| {
            ImgError::overflow("zip64_cd_end", Some(z_cd_offset), Some(z_cd_size))
        })?;
        if cd_end != z64_eocd_offset {
            return Err(ImgError::malformed(
                "ZIP64 central directory does not end immediately before ZIP64 EOCD",
                Some(z64_eocd_offset),
            ));
        }
        return Ok(EocdInfo {
            eocd_offset,
            comment_len,
            cd_offset: z_cd_offset,
            cd_size: z_cd_size,
            total_entries: z_total_entries,
            is_zip64: true,
        });
    }

    if disk_no != 0 || cd_disk != 0 || entries_on_disk != total_entries_16 {
        return Err(ImgError::unsupported(
            "multi-disk ZIP archives are not supported",
            None,
        ));
    }
    let cd_offset = u64::from(cd_offset_32);
    let cd_size = u64::from(cd_size_32);
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| ImgError::overflow("zip_cd_end", Some(cd_offset), Some(cd_size)))?;
    if cd_end != eocd_offset {
        return Err(ImgError::malformed(
            "ZIP central directory does not end immediately before EOCD",
            Some(eocd_offset),
        ));
    }
    Ok(EocdInfo {
        eocd_offset,
        comment_len,
        cd_offset,
        cd_size,
        total_entries: u64::from(total_entries_16),
        is_zip64: false,
    })
}

struct Zip64Fields {
    uncompressed: u64,
    compressed: u64,
    offset: u64,
    disk: u32,
    used_zip64: bool,
}

fn parse_extra_fields(
    extra: &[u8],
    raw_uncomp: u32,
    raw_comp: u32,
    raw_offset: Option<u32>,
    raw_disk: Option<u16>,
    record_offset: u64,
) -> ImgResult<Zip64Fields> {
    let mut cur = SafeCursor::new(extra);
    let mut z64_slice: Option<&[u8]> = None;
    while cur.remaining() > 0 {
        if cur.remaining() < 4 {
            return Err(ImgError::malformed(
                "truncated ZIP extra-field header",
                Some(record_offset),
            ));
        }
        let id = cur.read_u16_le()?;
        let len = usize::from(cur.read_u16_le()?);
        let body = cur.read_bytes(len).map_err(|_| {
            ImgError::malformed("truncated ZIP extra-field payload", Some(record_offset))
        })?;
        if id == EXTRA_ID_ZIP64 {
            if z64_slice.is_some() {
                return Err(ImgError::malformed(
                    "duplicate ZIP64 extended information extra field",
                    Some(record_offset),
                ));
            }
            z64_slice = Some(body);
        }
    }

    let need_uncomp = raw_uncomp == u32::MAX;
    let need_comp = raw_comp == u32::MAX;
    let need_off = raw_offset == Some(u32::MAX);
    let need_disk = raw_disk == Some(u16::MAX);
    let any_needed = need_uncomp || need_comp || need_off || need_disk;
    // Per APPNOTE §4.5.3, a ZIP64 extra field inside a Local File Header MUST
    // include both original (uncompressed) and compressed 64-bit size fields.
    let is_lfh = raw_offset.is_none() && raw_disk.is_none();
    let read_uncomp = need_uncomp || (is_lfh && need_comp);
    let read_comp = need_comp || (is_lfh && need_uncomp);

    if !any_needed {
        return Ok(Zip64Fields {
            uncompressed: u64::from(raw_uncomp),
            compressed: u64::from(raw_comp),
            offset: u64::from(raw_offset.unwrap_or(0)),
            disk: u32::from(raw_disk.unwrap_or(0)),
            used_zip64: false,
        });
    }

    let Some(body) = z64_slice else {
        return Err(ImgError::malformed(
            "ZIP header has 0xFFFFFFFF/0xFFFF sentinel without ZIP64 extra field",
            Some(record_offset),
        ));
    };
    let mut zcur = SafeCursor::new(body);
    let uncompressed = if read_uncomp {
        zcur.read_u64_le().map_err(|_| {
            ImgError::malformed(
                "ZIP64 extra field missing uncompressed size",
                Some(record_offset),
            )
        })?
    } else {
        u64::from(raw_uncomp)
    };
    let compressed = if read_comp {
        zcur.read_u64_le().map_err(|_| {
            ImgError::malformed(
                "ZIP64 extra field missing compressed size",
                Some(record_offset),
            )
        })?
    } else {
        u64::from(raw_comp)
    };
    let offset = if need_off {
        zcur.read_u64_le().map_err(|_| {
            ImgError::malformed(
                "ZIP64 extra field missing local header offset",
                Some(record_offset),
            )
        })?
    } else {
        u64::from(raw_offset.unwrap_or(0))
    };
    let disk = if need_disk {
        zcur.read_u32_le().map_err(|_| {
            ImgError::malformed("ZIP64 extra field missing disk start", Some(record_offset))
        })?
    } else {
        u32::from(raw_disk.unwrap_or(0))
    };

    Ok(Zip64Fields {
        uncompressed,
        compressed,
        offset,
        disk,
        used_zip64: true,
    })
}

fn validate_entry_path(
    raw: &[u8],
    max_depth: u32,
    record_offset: u64,
) -> ImgResult<(&str, &str, bool)> {
    if raw.is_empty() {
        return Err(ImgError::malformed(
            "ZIP entry path must not be empty",
            Some(record_offset),
        ));
    }
    if raw.len() > MAX_ZIP_NAME_BYTES {
        return Err(ImgError::malformed_bounds(
            "ZIP entry path exceeds maximum length",
            Some(record_offset),
            MAX_ZIP_NAME_BYTES as u64,
            raw.len() as u64,
        ));
    }
    if raw.contains(&0) {
        return Err(ImgError::malformed(
            "ZIP entry path contains NUL byte",
            Some(record_offset),
        ));
    }
    if raw.iter().any(|&b| b < 0x20 || b == 0x7F) {
        return Err(ImgError::malformed(
            "ZIP entry path contains ASCII control character",
            Some(record_offset),
        ));
    }
    if raw.contains(&b'\\') {
        return Err(ImgError::malformed(
            "ZIP entry path contains backslash separator",
            Some(record_offset),
        ));
    }
    if raw[0] == b'/' {
        return Err(ImgError::malformed(
            "ZIP entry path must be relative (leading '/' rejected)",
            Some(record_offset),
        ));
    }
    if raw.len() >= 2 && raw[0].is_ascii_alphabetic() && raw[1] == b':' {
        return Err(ImgError::malformed(
            "ZIP entry path contains Windows drive prefix",
            Some(record_offset),
        ));
    }
    let name = std::str::from_utf8(raw).map_err(|_| {
        ImgError::malformed("ZIP entry path is not valid UTF-8", Some(record_offset))
    })?;
    let (norm, trailing_slash) = match name.strip_suffix('/') {
        Some(stripped) => (stripped, true),
        None => (name, false),
    };
    if norm.is_empty() {
        return Err(ImgError::malformed(
            "ZIP entry path is empty after stripping trailing '/'",
            Some(record_offset),
        ));
    }
    let mut depth = 0u32;
    for comp in norm.split('/') {
        if comp.is_empty() {
            return Err(ImgError::malformed(
                "ZIP entry path contains empty component ('//')",
                Some(record_offset),
            ));
        }
        if comp == "." || comp == ".." {
            return Err(ImgError::malformed(
                "ZIP entry path contains traversal component ('.' or '..')",
                Some(record_offset),
            ));
        }
        depth = depth.saturating_add(1);
        if depth > max_depth {
            return Err(ImgError::budget_exceeded(
                BudgetKind::RecursionDepth,
                u64::from(max_depth),
                u64::from(depth),
            ));
        }
    }
    Ok((name, norm, trailing_slash))
}

fn classify_and_check_attrs(
    version_made_by: u16,
    external_attrs: u32,
    trailing_slash: bool,
    record_offset: u64,
) -> ImgResult<bool> {
    let host_os = (version_made_by >> 8) as u8;
    let unix_type = (external_attrs >> 16) & S_IFMT;
    let dos_attrs = external_attrs & 0xFFFF;

    if matches!(host_os, HOST_OS_UNIX | HOST_OS_OSX) {
        if unix_type != 0 {
            if unix_type == S_IFLNK {
                return Err(ImgError::malformed(
                    "ZIP symlink entry (S_IFLNK) is forbidden",
                    Some(record_offset),
                ));
            }
            if unix_type != S_IFREG && unix_type != S_IFDIR {
                return Err(ImgError::malformed(
                    format!("ZIP special file entry (mode type 0o{unix_type:o}) is forbidden"),
                    Some(record_offset),
                ));
            }
            if unix_type == S_IFREG && trailing_slash {
                return Err(ImgError::malformed(
                    "ZIP entry marked regular file has trailing '/'",
                    Some(record_offset),
                ));
            }
        }
    } else if matches!(host_os, HOST_OS_MSDOS | HOST_OS_NTFS) {
        if dos_attrs & WIN_ATTR_REPARSE_POINT != 0 {
            return Err(ImgError::malformed(
                "ZIP Windows reparse-point / symlink entry is forbidden",
                Some(record_offset),
            ));
        }
        if unix_type == S_IFLNK {
            return Err(ImgError::malformed(
                "ZIP symlink entry (S_IFLNK) is forbidden",
                Some(record_offset),
            ));
        }
    } else if unix_type == S_IFLNK {
        return Err(ImgError::malformed(
            "ZIP symlink entry (S_IFLNK) is forbidden",
            Some(record_offset),
        ));
    }

    let is_dir = trailing_slash
        || (matches!(host_os, HOST_OS_UNIX | HOST_OS_OSX) && unix_type == S_IFDIR)
        || (matches!(host_os, HOST_OS_MSDOS | HOST_OS_NTFS)
            && (dos_attrs & DOS_ATTR_DIRECTORY != 0));
    Ok(is_dir)
}

fn check_ratio(compressed: u64, uncompressed: u64, max_ratio: u32) -> ImgResult<()> {
    if uncompressed == 0 {
        return Ok(());
    }
    if compressed == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::DecompressedRatio,
            u64::from(max_ratio),
            u64::MAX,
        ));
    }
    let allowed = u128::from(compressed) * u128::from(max_ratio);
    if u128::from(uncompressed) > allowed {
        return Err(ImgError::budget_exceeded(
            BudgetKind::DecompressedRatio,
            u64::from(max_ratio),
            uncompressed.div_ceil(compressed),
        ));
    }
    Ok(())
}

struct PendingCdEntry {
    name: String,
    is_dir: bool,
    method: u16,
    flags: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    version_made_by: u16,
    version_needed: u16,
}

/// Inspect an in-memory ZIP / `.eip` archive with default [`ZipInspectOptions`].
pub fn inspect_zip_bytes(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<ZipArchiveIndex> {
    let src = SliceSource::new(bytes);
    inspect_zip_source_with_options(&src, ZipInspectOptions::default(), budget)
}

/// Inspect a seekable ZIP / `.eip` [`ByteSource`] with default [`ZipInspectOptions`].
pub fn inspect_zip_source<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<ZipArchiveIndex> {
    inspect_zip_source_with_options(source, ZipInspectOptions::default(), budget)
}

/// Inspect a seekable ZIP / `.eip` [`ByteSource`] under `options` and `budget`,
/// returning validated, non-overlapping local-header and payload byte spans
/// without reading or decompressing any entry payload.
pub fn inspect_zip_source_with_options<S: ByteSource + ?Sized>(
    source: &S,
    options: ZipInspectOptions,
    budget: &ResourceBudget,
) -> ImgResult<ZipArchiveIndex> {
    budget.validate()?;
    options.validate()?;
    if !source.is_seekable() {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            message: "ZIP inspection requires a seekable ByteSource".to_owned(),
            offset: None,
        });
    }
    let total_len = source.len().ok_or_else(|| ImgError::IoError {
        io_kind: IoErrorKind::NonSeekable,
        message: "ZIP inspection requires a ByteSource with known length".to_owned(),
        offset: None,
    })?;

    let max_ratio = options
        .max_compression_ratio
        .map_or(budget.max_decompressed_ratio, |r| {
            r.min(budget.max_decompressed_ratio)
        });
    let max_total_uncomp = options
        .max_total_uncompressed_bytes
        .map_or(budget.max_total_bytes, |m| m.min(budget.max_total_bytes));

    let mut reader = ZipReader::new(source, budget);
    let eocd = locate_eocd(&mut reader, total_len)?;

    if eocd.total_entries > u64::from(options.max_entries) {
        return Err(ImgError::budget_exceeded(
            BudgetKind::IfdEntries,
            u64::from(options.max_entries),
            eocd.total_entries,
        ));
    }
    let min_cd_bytes = eocd
        .total_entries
        .checked_mul(CDFH_FIXED_LEN)
        .ok_or_else(|| ImgError::overflow("zip_min_cd_bytes", Some(eocd.total_entries), None))?;
    if eocd.cd_size < min_cd_bytes {
        return Err(ImgError::malformed_bounds(
            "ZIP central directory smaller than declared entry count",
            Some(eocd.cd_offset),
            min_cd_bytes,
            eocd.cd_size,
        ));
    }
    let cd_cap = budget.max_metadata_bytes.min(MAX_ZIP_CD_BYTES);
    if eocd.cd_size > cd_cap {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            cd_cap,
            eocd.cd_size,
        ));
    }
    let cd_len = usize::try_from(eocd.cd_size)
        .map_err(|_| ImgError::overflow("zip_cd_len", Some(eocd.cd_size), None))?;
    let entry_count = usize::try_from(eocd.total_entries)
        .map_err(|_| ImgError::overflow("zip_entry_count", Some(eocd.total_entries), None))?;

    let mut cd_buf = reader.alloc_bytes(cd_len)?;
    reader.read_exact_at(eocd.cd_offset, &mut cd_buf)?;

    let pending_vec_bytes = (entry_count as u64)
        .checked_mul(size_of::<PendingCdEntry>() as u64)
        .ok_or_else(|| ImgError::overflow("zip_pending_bytes", Some(entry_count as u64), None))?;
    reader.charge_live(pending_vec_bytes)?;
    let mut pending = Vec::new();
    pending.try_reserve_exact(entry_count).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            reader.live_bytes,
        )
    })?;

    // Maps normalized path (no trailing '/') -> is_dir.
    let mut seen_paths: BTreeMap<String, bool> = BTreeMap::new();
    let mut seen_paths_bytes = 0u64;
    let mut total_compressed = 0u64;
    let mut total_uncompressed = 0u64;
    let mut is_zip64 = eocd.is_zip64;

    let mut cur = SafeCursor::new(&cd_buf);
    for _ in 0..entry_count {
        let rec_off = eocd.cd_offset + cur.pos() as u64;
        if (cur.remaining() as u64) < CDFH_FIXED_LEN {
            return Err(ImgError::malformed(
                "truncated ZIP central directory file header",
                Some(rec_off),
            ));
        }
        let sig = cur.read_u32_le()?;
        if sig != SIG_CDFH {
            return Err(ImgError::malformed(
                "invalid ZIP central directory file header signature",
                Some(rec_off),
            ));
        }
        let version_made_by = cur.read_u16_le()?;
        let version_needed = cur.read_u16_le()?;
        let flags = cur.read_u16_le()?;
        let method = cur.read_u16_le()?;
        let _mod_time = cur.read_u16_le()?;
        let _mod_date = cur.read_u16_le()?;
        let crc32 = cur.read_u32_le()?;
        let raw_comp = cur.read_u32_le()?;
        let raw_uncomp = cur.read_u32_le()?;
        let name_len = usize::from(cur.read_u16_le()?);
        let extra_len = usize::from(cur.read_u16_le()?);
        let comment_len = usize::from(cur.read_u16_le()?);
        let raw_disk = cur.read_u16_le()?;
        let _internal_attrs = cur.read_u16_le()?;
        let external_attrs = cur.read_u32_le()?;
        let raw_lfh_off = cur.read_u32_le()?;

        let raw_name = cur.read_bytes(name_len).map_err(|_| {
            ImgError::malformed("truncated ZIP central directory filename", Some(rec_off))
        })?;
        let extra = cur.read_bytes(extra_len).map_err(|_| {
            ImgError::malformed("truncated ZIP central directory extra field", Some(rec_off))
        })?;
        let _comment = cur.read_bytes(comment_len).map_err(|_| {
            ImgError::malformed("truncated ZIP central directory comment", Some(rec_off))
        })?;

        // WinZip AES (method 99) is encrypted even if general-purpose bit 0 is unset.
        let is_encrypted = (flags & (FLAG_ENCRYPTED | FLAG_STRONG_ENCRYPTION)) != 0 || method == 99;
        if is_encrypted && options.reject_encrypted {
            return Err(ImgError::unsupported(
                "encrypted ZIP entries are rejected by policy",
                None,
            ));
        }

        let z64 = parse_extra_fields(
            extra,
            raw_uncomp,
            raw_comp,
            Some(raw_lfh_off),
            Some(raw_disk),
            rec_off,
        )?;
        is_zip64 |= z64.used_zip64;
        if z64.disk != 0 {
            return Err(ImgError::unsupported(
                "multi-disk ZIP entry is not supported",
                None,
            ));
        }

        let (name, norm, trailing_slash) =
            validate_entry_path(raw_name, budget.max_recursion_depth, rec_off)?;
        let is_dir =
            classify_and_check_attrs(version_made_by, external_attrs, trailing_slash, rec_off)?;

        if is_dir && (z64.compressed != 0 || z64.uncompressed != 0) {
            return Err(ImgError::malformed(
                "ZIP directory entry must have zero compressed and uncompressed size",
                Some(rec_off),
            ));
        }
        if method == 0
            && ((!is_encrypted && z64.compressed != z64.uncompressed)
                || (is_encrypted && z64.compressed < z64.uncompressed))
        {
            return Err(ImgError::malformed(
                "ZIP Stored entry has mismatched compressed and uncompressed sizes",
                Some(rec_off),
            ));
        }

        // Per-entry size and ratio guards.
        budget.check_chunk_bytes(z64.compressed)?;
        budget.check_chunk_bytes(z64.uncompressed)?;
        budget.check_alloc_bytes(z64.uncompressed)?;
        check_ratio(z64.compressed, z64.uncompressed, max_ratio)?;

        // Cumulative size guards.
        total_compressed = total_compressed
            .checked_add(z64.compressed)
            .ok_or_else(|| {
                ImgError::overflow(
                    "zip_total_compressed",
                    Some(total_compressed),
                    Some(z64.compressed),
                )
            })?;
        if total_compressed > eocd.cd_offset {
            return Err(ImgError::malformed_bounds(
                "ZIP cumulative compressed bytes exceed archive body before central directory",
                Some(rec_off),
                eocd.cd_offset,
                total_compressed,
            ));
        }
        total_uncompressed = total_uncompressed
            .checked_add(z64.uncompressed)
            .ok_or_else(|| {
                ImgError::budget_exceeded(BudgetKind::TotalBytes, max_total_uncomp, u64::MAX)
            })?;
        if total_uncompressed > max_total_uncomp {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                max_total_uncomp,
                total_uncompressed,
            ));
        }

        // Duplicate normalized path check.
        if seen_paths.contains_key(norm) {
            return Err(ImgError::malformed(
                format!("duplicate ZIP entry path '{norm}'"),
                Some(rec_off),
            ));
        }
        let path_cost = (norm.len() as u64).saturating_add(size_of::<(String, bool)>() as u64);
        reader.charge_live(path_cost)?;
        seen_paths_bytes = seen_paths_bytes.saturating_add(path_cost);
        seen_paths.insert(norm.to_owned(), is_dir);

        // Quick LFH offset bound check before issuing any range read.
        let lfh_min_end = z64
            .offset
            .checked_add(LFH_FIXED_LEN)
            .and_then(|v| v.checked_add(name_len as u64))
            .and_then(|v| v.checked_add(z64.compressed))
            .ok_or_else(|| ImgError::overflow("zip_lfh_end", Some(z64.offset), None))?;
        if lfh_min_end > eocd.cd_offset {
            return Err(ImgError::malformed_bounds(
                "ZIP entry local header or payload extends past central directory start",
                Some(rec_off),
                eocd.cd_offset,
                lfh_min_end,
            ));
        }

        reader.charge_live(name.len() as u64)?;
        pending.push(PendingCdEntry {
            name: name.to_owned(),
            is_dir,
            method,
            flags,
            crc32,
            compressed_size: z64.compressed,
            uncompressed_size: z64.uncompressed,
            local_header_offset: z64.offset,
            version_made_by,
            version_needed,
        });
    }

    if cur.remaining() != 0 {
        return Err(ImgError::malformed(
            "trailing unparsed bytes inside ZIP central directory",
            Some(eocd.cd_offset + cur.pos() as u64),
        ));
    }
    drop(cd_buf);
    reader.release_live(eocd.cd_size);

    // Reject file-vs-directory prefix collisions (e.g. file "a" and entry "a/b").
    for norm in seen_paths.keys() {
        let mut slash_pos = 0usize;
        while let Some(rel) = norm[slash_pos..].find('/') {
            let prefix = &norm[..slash_pos + rel];
            if seen_paths.get(prefix) == Some(&false) {
                return Err(ImgError::malformed(
                    format!("ZIP path '{norm}' conflicts with non-directory entry '{prefix}'"),
                    None,
                ));
            }
            slash_pos += rel + 1;
        }
    }
    drop(seen_paths);
    reader.release_live(seen_paths_bytes);

    // Cumulative and whole-archive ratio checks.
    check_ratio(total_compressed, total_uncompressed, max_ratio)?;
    check_ratio(total_len, total_uncompressed, max_ratio)?;

    // Validate every Local File Header and compute exact payload spans.
    let entries_vec_bytes = (entry_count as u64)
        .checked_mul(size_of::<ZipEntrySpan>() as u64)
        .ok_or_else(|| ImgError::overflow("zip_entries_bytes", Some(entry_count as u64), None))?;
    let spans_vec_bytes = (entry_count as u64)
        .checked_mul(size_of::<(u64, u64, usize)>() as u64)
        .ok_or_else(|| ImgError::overflow("zip_spans_bytes", Some(entry_count as u64), None))?;
    reader.charge_live(entries_vec_bytes.saturating_add(spans_vec_bytes))?;
    let mut entries = Vec::new();
    entries.try_reserve_exact(entry_count).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            reader.live_bytes,
        )
    })?;
    let mut spans: Vec<(u64, u64, usize)> = Vec::new();
    spans.try_reserve_exact(entry_count).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            reader.live_bytes,
        )
    })?;

    let mut lfh_extra_total = 0u64;
    let max_meta_cap = budget.max_metadata_bytes.min(MAX_ZIP_CD_BYTES);
    for (idx, cd) in pending.into_iter().enumerate() {
        let mut lfh_hdr = [0u8; LFH_FIXED_LEN as usize];
        reader.read_exact_at(cd.local_header_offset, &mut lfh_hdr)?;
        let mut lcur = SafeCursor::new(&lfh_hdr);
        let sig = lcur.read_u32_le()?;
        if sig != SIG_LFH {
            return Err(ImgError::malformed(
                "invalid ZIP local file header signature",
                Some(cd.local_header_offset),
            ));
        }
        let _lfh_ver = lcur.read_u16_le()?;
        let lfh_flags = lcur.read_u16_le()?;
        let lfh_method = lcur.read_u16_le()?;
        let _lfh_time = lcur.read_u16_le()?;
        let _lfh_date = lcur.read_u16_le()?;
        let lfh_crc32 = lcur.read_u32_le()?;
        let lfh_raw_comp = lcur.read_u32_le()?;
        let lfh_raw_uncomp = lcur.read_u32_le()?;
        let lfh_name_len = usize::from(lcur.read_u16_le()?);
        let lfh_extra_len = usize::from(lcur.read_u16_le()?);

        if lfh_method != cd.method {
            return Err(ImgError::malformed(
                "ZIP local file header compression method disagrees with central directory",
                Some(cd.local_header_offset),
            ));
        }
        let flag_mask = FLAG_ENCRYPTED | FLAG_DATA_DESCRIPTOR | FLAG_STRONG_ENCRYPTION;
        if (lfh_flags & flag_mask) != (cd.flags & flag_mask) {
            return Err(ImgError::malformed(
                "ZIP local file header flags disagree with central directory",
                Some(cd.local_header_offset),
            ));
        }
        if lfh_name_len != cd.name.len() {
            return Err(ImgError::malformed(
                "ZIP local file header filename length disagrees with central directory",
                Some(cd.local_header_offset),
            ));
        }

        let var_len = lfh_name_len + lfh_extra_len;
        let lfh_total_len = LFH_FIXED_LEN + var_len as u64;
        let data_offset = cd
            .local_header_offset
            .checked_add(lfh_total_len)
            .ok_or_else(|| {
                ImgError::overflow("zip_data_offset", Some(cd.local_header_offset), None)
            })?;
        let data_end = data_offset.checked_add(cd.compressed_size).ok_or_else(|| {
            ImgError::overflow("zip_data_end", Some(data_offset), Some(cd.compressed_size))
        })?;
        if data_end > eocd.cd_offset {
            return Err(ImgError::malformed_bounds(
                "ZIP entry payload overlaps or extends past central directory",
                Some(cd.local_header_offset),
                eocd.cd_offset,
                data_end,
            ));
        }

        lfh_extra_total = lfh_extra_total.saturating_add(lfh_extra_len as u64);
        let combined_meta = eocd.cd_size.saturating_add(lfh_extra_total);
        if combined_meta > max_meta_cap {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                max_meta_cap,
                combined_meta,
            ));
        }

        let mut var_buf = reader.alloc_bytes(var_len)?;
        reader.read_exact_at(cd.local_header_offset + LFH_FIXED_LEN, &mut var_buf)?;
        if &var_buf[..lfh_name_len] != cd.name.as_bytes() {
            return Err(ImgError::malformed(
                "ZIP local file header filename disagrees with central directory",
                Some(cd.local_header_offset),
            ));
        }
        let has_data_descriptor = (cd.flags & FLAG_DATA_DESCRIPTOR) != 0;
        let lfh_z64 = parse_extra_fields(
            &var_buf[lfh_name_len..],
            lfh_raw_uncomp,
            lfh_raw_comp,
            None,
            None,
            cd.local_header_offset,
        )?;
        is_zip64 |= lfh_z64.used_zip64;
        drop(var_buf);
        reader.release_live(var_len as u64);

        if !has_data_descriptor
            && (lfh_crc32 != cd.crc32
                || lfh_z64.compressed != cd.compressed_size
                || lfh_z64.uncompressed != cd.uncompressed_size)
        {
            return Err(ImgError::malformed(
                "ZIP local file header CRC-32 or sizes disagree with central directory",
                Some(cd.local_header_offset),
            ));
        }

        let local_header_range = ByteRange::new(cd.local_header_offset, lfh_total_len)?;
        let data_range = ByteRange::new(data_offset, cd.compressed_size)?;
        spans.push((cd.local_header_offset, data_end, idx));
        entries.push(ZipEntrySpan {
            name: cd.name,
            is_dir: cd.is_dir,
            compression: ZipCompression::from_raw(cd.method),
            crc32: cd.crc32,
            compressed_size: cd.compressed_size,
            uncompressed_size: cd.uncompressed_size,
            local_header_range,
            data_range,
            flags: cd.flags,
            is_encrypted: (cd.flags & (FLAG_ENCRYPTED | FLAG_STRONG_ENCRYPTION)) != 0
                || cd.method == 99,
            has_data_descriptor,
            version_made_by: cd.version_made_by,
            version_needed: cd.version_needed,
        });
    }
    reader.release_live(pending_vec_bytes);

    // Reject overlapping local headers or compressed payloads (Fifield bombs).
    // Every span has length >= LFH_FIXED_LEN (30), so duplicate offsets for
    // zero-byte entries are also caught.
    spans.sort_unstable_by_key(|&(start, end, idx)| (start, end, idx));
    for pair in spans.windows(2) {
        let (_prev_start, prev_end, prev_idx) = pair[0];
        let (curr_start, _curr_end, curr_idx) = pair[1];
        if curr_start < prev_end {
            return Err(ImgError::malformed(
                format!(
                    "overlapping ZIP entries: entry {prev_idx} ends at {prev_end}, entry {curr_idx} starts at {curr_start}"
                ),
                Some(curr_start),
            ));
        }
    }

    Ok(ZipArchiveIndex {
        archive_len: total_len,
        is_zip64,
        eocd_offset: eocd.eocd_offset,
        comment_len: eocd.comment_len,
        central_dir_range: ByteRange::new(eocd.cd_offset, eocd.cd_size)?,
        total_compressed_bytes: total_compressed,
        total_uncompressed_bytes: total_uncompressed,
        entries,
    })
}
