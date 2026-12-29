//! Zero-pixel embedded RAW preview/thumbnail discovery and extraction via
//! bounded [`ByteSource`] range reads.
//!
//! Covers `DNG` plus all 14 [`CameraRawFormat`] families (`CR2`, `CR3`, `NEF`,
//! `ARW`, `ORF`, `RW2`, `RAF`, `PEF`, `SRW`, `RWL`, `3FR`, `MOS`, `ERF`,
//! `MRW`) without ever decoding or demosaicing RAW mosaic pixels:
//! - Standard TIFF / BigTIFF / DNG / `CR2` / `NEF` / `ARW` / `PEF` / `SRW` /
//!   `3FR` / `ERF`: `JPEGInterchangeFormat` (`513`/`514`), single-strip
//!   `Compression = 6 | 7` JPEGs (verified via `SOF0`/`SOF1`/`SOF2` so
//!   lossless `SOF3` LJPEG-92 RAW strips are never mistaken for previews), and
//!   single-strip uncompressed `RGB8` thumbnails (`Compression = 1`,
//!   `Photometric = 2`, `SamplesPerPixel = 3`, `BitsPerSample = 8`).
//! - `NEF` MakerNote (`Nikon\0` v3): embedded `PreviewIFD` (`0x0011`, tags
//!   `513`/`514`) via [`SubSliceSource`].
//! - `ORF` (`IIRO`/`IIRS`/`MMOR`): `OLYMPUS\0` / `OM SYSTEM\0\0\0` MakerNote
//!   `ThumbnailImage` (`0x0100`) and `CameraSettings` (`0x2020`)
//!   `PreviewImageValid`/`Start`/`Length` (`0x0100`/`0x0101`/`0x0102`).
//! - `RW2` / `RWL` (`0x0055`): `JpgFromRaw` (`0x002E`).
//! - `RAF` (`FUJIFILMCCD-RAW `): header JPEG span at bytes `84..92`.
//! - `CR3` (ISOBMFF `ftyp` `crx `): top-level preview `uuid`
//!   (`eaf42b5e-1c98-4b88-b9fb-b7dc406e4d16`) `PRVW`, `moov` Canon metadata
//!   `uuid` `THMB` + `CMT1` orientation, and single-sample JPEG `trak`
//!   (`stco`/`co64` + `stsz`).
//! - `MOS`: Leaf `0x8606` `PKTS` top-level `JPEG_preview_data` record.
//! - `MRW` (`\0MRM`): `\0TTW` embedded TIFF plus Minolta MakerNote `0x0081`
//!   and `0x0088`/`0x0089` (with `soi_byte_fixup` for non-`0xFF` leading byte
//!   followed by `0xD8 0xFF`).

use std::sync::atomic::{AtomicU64, Ordering};

use libimg_core::{BudgetKind, ImgError, ImgResult, IoErrorKind, Orientation, ResourceBudget};
use libimg_io::isobmff::{ftyp_brand_slice, read_box_span_at};
use libimg_io::{ByteRange, ByteSource, CycleGuard, SliceSource};
use serde::{Deserialize, Serialize};

use crate::dng::{ParsedIfd, RawTagEntry, TiffReaderCtx, read_u16_from, read_u32_from};

use super::{
    COMPRESSION_JPEG, COMPRESSION_OLD_JPEG, COMPRESSION_UNCOMPRESSED, CameraRawFormat,
    SubSliceSource, TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_DNG_VERSION, TAG_IMAGE_LENGTH,
    TAG_IMAGE_WIDTH, TAG_LEAF_DATA, TAG_MAKE, TAG_MAKER_NOTE, TAG_ORIENTATION, TAG_PHOTOMETRIC,
    TAG_SAMPLES_PER_PIXEL, TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TiffWalk, classify_tiff_make,
    is_leica_make, parse_embedded_ifd, read_exif_ifd, read_jpeg_app1_exif_tiff, walk_tiff_ifds,
};

const TAG_JPEG_IF_OFFSET: u16 = 513;
const TAG_JPEG_IF_BYTE_COUNT: u16 = 514;
const TAG_RW2_JPG_FROM_RAW: u16 = 0x002E;
const TAG_NIKON_PREVIEW_IFD: u16 = 0x0011;
const TAG_OLY_THUMBNAIL: u16 = 0x0100;
const TAG_OLY_CAMERA_SETTINGS: u16 = 0x2020;
const TAG_OLY_PREVIEW_VALID: u16 = 0x0100;
const TAG_OLY_PREVIEW_START: u16 = 0x0101;
const TAG_OLY_PREVIEW_LENGTH: u16 = 0x0102;
const TAG_MRW_THUMB_DATA: u16 = 0x0081;
const TAG_MRW_THUMB_OFFSET: u16 = 0x0088;
const TAG_MRW_THUMB_LENGTH: u16 = 0x0089;

const PHOTOMETRIC_RGB: u64 = 2;
const PHOTOMETRIC_CFA: u64 = 32803;
const PHOTOMETRIC_LINEAR_RAW: u64 = 34892;

const RAF_MAGIC: &[u8; 16] = b"FUJIFILMCCD-RAW ";
const RAF_HEADER_MIN: u64 = 108;
const MAX_MRW_BLOCKS: u32 = 64;
const PKTS_HEADER_BYTES: u64 = 52;
const MAX_PKTS_NODES: u32 = 128;
const MAX_CR3_TOP_BOXES: u32 = 64;
const MAX_CR3_CHILD_BOXES: u32 = 256;
const MAX_CR3_MOOV_BYTES: u64 = 4 * 1024 * 1024;
const MAX_JPEG_PREVIEW_MARKERS: u32 = 64;
const JPEG_PEEK_WINDOW: usize = 2048;
/// Maximum number of embedded preview entries returned by [`list_raw_previews`].
pub const MAX_RAW_PREVIEWS: usize = 32;

const CANON_META_UUID: [u8; 16] = [
    0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a, 0x48,
];
const CANON_PRVW_UUID: [u8; 16] = [
    0xea, 0xf4, 0x2b, 0x5e, 0x1c, 0x98, 0x4b, 0x88, 0xb9, 0xfb, 0xb7, 0xdc, 0x40, 0x6e, 0x4d, 0x16,
];

/// Identified RAW container family for an embedded preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawPreviewContainer {
    Dng,
    Cr2,
    Cr3,
    Nef,
    Arw,
    Orf,
    Rw2,
    Raf,
    Pef,
    Srw,
    Rwl,
    #[serde(rename = "3fr")]
    ThreeFr,
    Mos,
    Erf,
    Mrw,
    /// Generic TIFF/EP container without a `DNGVersion` tag or recognized vendor `Make`.
    Tiff,
}

impl From<CameraRawFormat> for RawPreviewContainer {
    fn from(fmt: CameraRawFormat) -> Self {
        match fmt {
            CameraRawFormat::Cr2 => Self::Cr2,
            CameraRawFormat::Cr3 => Self::Cr3,
            CameraRawFormat::Nef => Self::Nef,
            CameraRawFormat::Arw => Self::Arw,
            CameraRawFormat::Orf => Self::Orf,
            CameraRawFormat::Rw2 => Self::Rw2,
            CameraRawFormat::Raf => Self::Raf,
            CameraRawFormat::Pef => Self::Pef,
            CameraRawFormat::Srw => Self::Srw,
            CameraRawFormat::Rwl => Self::Rwl,
            CameraRawFormat::ThreeFr => Self::ThreeFr,
            CameraRawFormat::Mos => Self::Mos,
            CameraRawFormat::Erf => Self::Erf,
            CameraRawFormat::Mrw => Self::Mrw,
        }
    }
}

/// Wire encoding of an embedded preview payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawPreviewKind {
    /// Baseline, extended-sequential, or progressive 8-bit JPEG (`SOF0`/`SOF1`/`SOF2`).
    Jpeg,
    /// Uncompressed interleaved 8-bit RGB thumbnail (`width * height * 3` bytes).
    Rgb8,
}

/// Metadata and file-relative byte span for an embedded RAW preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawPreviewEntry {
    /// Container family that produced this entry.
    pub container: RawPreviewContainer,
    /// Payload encoding (`Jpeg` or `Rgb8`).
    pub kind: RawPreviewKind,
    /// Absolute byte offset within the [`ByteSource`].
    pub offset: u64,
    /// Payload byte length.
    pub byte_len: u64,
    /// Preview width in pixels when known from the JPEG `SOF` or TIFF IFD.
    pub width: Option<u32>,
    /// Preview height in pixels when known from the JPEG `SOF` or TIFF IFD.
    pub height: Option<u32>,
    /// EXIF/TIFF display orientation (`1..=8`) when present.
    pub orientation: Option<Orientation>,
    /// `true` for Minolta MRW MakerNote JPEGs whose first byte on disk is
    /// non-`0xFF` followed by `0xD8 0xFF`; [`extract_raw_preview_entry`]
    /// normalizes `bytes[0]` to `0xFF` in the returned copy.
    pub soi_byte_fixup: bool,
}

impl RawPreviewEntry {
    /// Return the checked [`ByteRange`] covering this preview (suitable for
    /// registering directly with `libimg_io::MultiSink::add_range_tap`).
    pub fn byte_range(&self) -> ImgResult<ByteRange> {
        ByteRange::new(self.offset, self.byte_len)
    }

    /// Pixel count (`width * height`) when both dimensions are known.
    #[inline]
    pub fn pixels(&self) -> Option<u64> {
        Some(u64::from(self.width?) * u64::from(self.height?))
    }

    /// Longer edge (`max(width, height)`) when both dimensions are known.
    #[inline]
    pub fn max_edge(&self) -> Option<u32> {
        Some(self.width?.max(self.height?))
    }
}

/// Selection policy for [`extract_raw_preview_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawPreviewSelection {
    /// Largest preview by pixel count (tie-break: `Jpeg` over `Rgb8`, larger
    /// `byte_len`, lowest `offset`).
    #[default]
    Largest,
    /// Largest `Jpeg` preview only (returns `Ok(None)` if only `Rgb8` exists).
    LargestJpeg,
    /// Smallest preview by pixel count (tie-break: `Jpeg` over `Rgb8`, smaller
    /// `byte_len`, lowest `offset`).
    Smallest,
    /// Smallest preview whose `max(width, height) >= min_edge` (preferring
    /// `Jpeg` on ties), falling back to [`Self::Largest`] if none meets it.
    AtLeast { min_edge: u32 },
}

/// Extracted embedded RAW preview bytes and descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawPreview {
    /// Preview descriptor (span, dimensions, encoding, orientation).
    pub entry: RawPreviewEntry,
    /// Raw embedded preview bytes (never demosaiced; for `soi_byte_fixup`
    /// JPEGs, `bytes[0]` is normalized to `0xFF`).
    pub bytes: Vec<u8>,
}

struct BudgetedSource<'a, S: ?Sized> {
    inner: &'a S,
    max_bytes: u64,
    max_requests: u64,
    bytes_read: AtomicU64,
    requests: AtomicU64,
}

impl<'a, S: ?Sized> BudgetedSource<'a, S> {
    fn new(inner: &'a S, budget: &ResourceBudget) -> Self {
        Self {
            inner,
            max_bytes: budget.max_bytes_read,
            max_requests: budget.max_range_requests,
            bytes_read: AtomicU64::new(0),
            requests: AtomicU64::new(0),
        }
    }

    fn remaining_bytes(&self) -> u64 {
        self.max_bytes
            .saturating_sub(self.bytes_read.load(Ordering::Relaxed))
    }

    fn check_remaining(&self, need: u64, offset: u64, msg: &'static str) -> ImgResult<()> {
        if need > self.remaining_bytes() {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::BytesRead,
                self.max_bytes,
                self.bytes_read.load(Ordering::Relaxed).saturating_add(need),
                offset,
                msg,
            ));
        }
        Ok(())
    }
}

impl<S: ByteSource + ?Sized> ByteSource for BudgetedSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.inner.len()
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        let req = self
            .requests
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        if req > self.max_requests {
            return Err(ImgError::budget_exceeded(
                BudgetKind::RangeRequests,
                self.max_requests,
                req,
            ));
        }
        let cur = self.bytes_read.load(Ordering::Relaxed);
        let projected = cur.saturating_add(dst.len() as u64);
        if projected > self.max_bytes {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::BytesRead,
                self.max_bytes,
                projected,
                offset,
                "embedded RAW preview read exceeded max_bytes_read",
            ));
        }
        let n = self.inner.read_at(offset, dst)?;
        let after = self
            .bytes_read
            .fetch_add(n as u64, Ordering::Relaxed)
            .saturating_add(n as u64);
        if after > self.max_bytes {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::BytesRead,
                self.max_bytes,
                after,
                offset,
                "embedded RAW preview read exceeded max_bytes_read",
            ));
        }
        Ok(n)
    }
}

fn alloc_zeroed(len: usize, label: &str) -> ImgResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| ImgError::IoError {
        io_kind: IoErrorKind::OutOfMemory,
        message: format!("failed to allocate {len} bytes for {label}"),
        offset: None,
    })?;
    buf.resize(len, 0);
    Ok(buf)
}

fn check_span(offset: u64, byte_len: u64, source_len: Option<u64>, label: &str) -> ImgResult<u64> {
    let end = offset
        .checked_add(byte_len)
        .ok_or_else(|| ImgError::overflow("raw_preview_span_end", Some(offset), Some(byte_len)))?;
    if let Some(total) = source_len
        && end > total
    {
        return Err(ImgError::malformed_bounds(
            format!("{label} extends past container length"),
            Some(offset),
            total,
            end,
        ));
    }
    Ok(end)
}

#[derive(Clone, Copy)]
enum JpegPeek {
    /// Confirmed 8-bit baseline/extended/progressive JPEG with `SOF` dimensions.
    Preview {
        width: u32,
        height: u32,
        soi_fixup: bool,
    },
    /// Valid `SOI` whose `SOF` was not reached within the marker limit (and not `SOF3`).
    UnknownDims { soi_fixup: bool },
    /// Not a displayable preview JPEG (e.g. `SOF3` lossless RAW or non-JPEG magic).
    NotPreview,
}

/// Peek only the JPEG marker headers of `[offset, offset + byte_len)` using
/// small buffered windows (never reading entropy-coded scan bytes).
fn peek_jpeg_header<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    offset: u64,
    byte_len: u64,
    allow_soi_fixup: bool,
) -> ImgResult<JpegPeek> {
    if byte_len < 4 {
        return Ok(JpegPeek::NotPreview);
    }
    let end = offset
        .checked_add(byte_len)
        .ok_or_else(|| ImgError::overflow("jpeg_peek_end", Some(offset), Some(byte_len)))?;

    let mut win = [0u8; JPEG_PEEK_WINDOW];
    let mut win_start = 0u64;
    let mut win_len = 0usize;

    let ensure = |pos: u64,
                  need: usize,
                  win: &mut [u8; JPEG_PEEK_WINDOW],
                  win_start: &mut u64,
                  win_len: &mut usize|
     -> ImgResult<bool> {
        let Some(req_end) = pos.checked_add(need as u64) else {
            return Ok(false);
        };
        if req_end > end {
            return Ok(false);
        }
        if pos >= *win_start && req_end <= *win_start + (*win_len as u64) {
            return Ok(true);
        }
        let avail = end - pos;
        let want = if source.remaining_bytes() >= JPEG_PEEK_WINDOW as u64 {
            (JPEG_PEEK_WINDOW as u64).min(avail) as usize
        } else {
            need
        };
        source.read_exact_at(pos, &mut win[..want])?;
        *win_start = pos;
        *win_len = want;
        Ok(true)
    };

    if !ensure(offset, 4, &mut win, &mut win_start, &mut win_len)? {
        return Ok(JpegPeek::NotPreview);
    }
    let soi_fixup = if win[0] == 0xFF && win[1] == 0xD8 && win[2] == 0xFF {
        false
    } else if allow_soi_fixup && win[1] == 0xD8 && win[2] == 0xFF {
        true
    } else {
        return Ok(JpegPeek::NotPreview);
    };

    let mut pos = offset + 2;
    for _ in 0..MAX_JPEG_PREVIEW_MARKERS {
        if !ensure(pos, 2, &mut win, &mut win_start, &mut win_len)? {
            return Ok(JpegPeek::NotPreview);
        }
        let rel = (pos - win_start) as usize;
        if win[rel] != 0xFF {
            return Ok(JpegPeek::NotPreview);
        }
        let mut marker = win[rel + 1];
        pos += 2;
        let mut fill = 0u32;
        while marker == 0xFF {
            fill += 1;
            if fill > 16 || !ensure(pos, 1, &mut win, &mut win_start, &mut win_len)? {
                return Ok(JpegPeek::NotPreview);
            }
            marker = win[(pos - win_start) as usize];
            pos += 1;
        }
        match marker {
            0x01 | 0xD0..=0xD7 => continue,
            0xD9 | 0xDA => return Ok(JpegPeek::UnknownDims { soi_fixup }),
            // Baseline (SOF0), extended sequential (SOF1), progressive (SOF2).
            0xC0..=0xC2 => {
                if !ensure(pos, 8, &mut win, &mut win_start, &mut win_len)? {
                    return Ok(JpegPeek::NotPreview);
                }
                let r = (pos - win_start) as usize;
                let seg_len = u16::from_be_bytes([win[r], win[r + 1]]);
                let precision = win[r + 2];
                let height = u32::from(u16::from_be_bytes([win[r + 3], win[r + 4]]));
                let width = u32::from(u16::from_be_bytes([win[r + 5], win[r + 6]]));
                let comps = win[r + 7];
                if seg_len < 8 + 3 * u16::from(comps)
                    || precision != 8
                    || !matches!(comps, 1 | 3)
                    || width == 0
                    || height == 0
                {
                    return Ok(JpegPeek::NotPreview);
                }
                return Ok(JpegPeek::Preview {
                    width,
                    height,
                    soi_fixup,
                });
            }
            // Lossless JPEG (SOF3, e.g. CR2/DNG RAW) and other non-preview SOF markers.
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return Ok(JpegPeek::NotPreview),
            _ => {
                if !ensure(pos, 2, &mut win, &mut win_start, &mut win_len)? {
                    return Ok(JpegPeek::NotPreview);
                }
                let r = (pos - win_start) as usize;
                let seg_len = u64::from(u16::from_be_bytes([win[r], win[r + 1]]));
                if seg_len < 2 {
                    return Ok(JpegPeek::NotPreview);
                }
                let Some(next) = pos.checked_add(seg_len) else {
                    return Ok(JpegPeek::NotPreview);
                };
                if next > end {
                    return Ok(JpegPeek::NotPreview);
                }
                pos = next;
            }
        }
    }
    Ok(JpegPeek::UnknownDims { soi_fixup })
}

struct PreviewCollector<'a, S: ?Sized> {
    source: &'a BudgetedSource<'a, S>,
    budget: &'a ResourceBudget,
    container: RawPreviewContainer,
    entries: Vec<RawPreviewEntry>,
}

struct JpegCandidate<'a> {
    offset: u64,
    byte_len: u64,
    hint_dims: Option<(u32, u32)>,
    orientation: Option<Orientation>,
    allow_soi_fixup: bool,
    /// When `true`, check `budget.check_chunk_bytes` immediately before peeking
    /// (for explicit preview tags). When `false` (e.g. TIFF `Compression=6/7`
    /// strips or CR3 tracks that may be RAW streams), peek `SOF` first so a
    /// large RAW strip is skipped without failing a tight preview chunk budget.
    strict_chunk_first: bool,
    label: &'a str,
}

impl<S: ByteSource + ?Sized> PreviewCollector<'_, S> {
    fn push_unique(&mut self, entry: RawPreviewEntry) {
        if self.entries.len() >= MAX_RAW_PREVIEWS {
            return;
        }
        if self
            .entries
            .iter()
            .any(|e| e.offset == entry.offset && e.byte_len == entry.byte_len)
        {
            return;
        }
        self.entries.push(entry);
    }

    fn try_add_jpeg(&mut self, cand: JpegCandidate<'_>) -> ImgResult<()> {
        if cand.byte_len == 0 || self.entries.len() >= MAX_RAW_PREVIEWS {
            return Ok(());
        }
        check_span(cand.offset, cand.byte_len, self.source.len(), cand.label)?;
        if cand.strict_chunk_first {
            self.budget.check_chunk_bytes(cand.byte_len)?;
        }
        let peek = peek_jpeg_header(
            self.source,
            cand.offset,
            cand.byte_len,
            cand.allow_soi_fixup,
        )?;
        let (width, height, soi_byte_fixup) = match peek {
            JpegPeek::Preview {
                width,
                height,
                soi_fixup,
            } => (Some(width), Some(height), soi_fixup),
            JpegPeek::UnknownDims { soi_fixup } => (
                cand.hint_dims.map(|d| d.0),
                cand.hint_dims.map(|d| d.1),
                soi_fixup,
            ),
            JpegPeek::NotPreview => return Ok(()),
        };
        if !cand.strict_chunk_first {
            self.budget.check_chunk_bytes(cand.byte_len)?;
        }
        if let (Some(w), Some(h)) = (width, height) {
            self.budget.check_dimensions(w, h)?;
        }
        self.push_unique(RawPreviewEntry {
            container: self.container,
            kind: RawPreviewKind::Jpeg,
            offset: cand.offset,
            byte_len: cand.byte_len,
            width,
            height,
            orientation: cand.orientation,
            soi_byte_fixup,
        });
        Ok(())
    }
}

fn read_ifd_orientation<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<Orientation>> {
    Ok(ctx
        .optional_tag_u64(ifd, TAG_ORIENTATION)?
        .and_then(|v| u16::try_from(v).ok())
        .and_then(Orientation::from_exif))
}

fn read_jpeg_exif_orientation<S: ByteSource + ?Sized>(
    source: &S,
    jpeg_off: u64,
    jpeg_len: u64,
    total_meta: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<Option<Orientation>> {
    let Some(tiff) =
        read_jpeg_app1_exif_tiff(source, jpeg_off, jpeg_len, true, total_meta, budget)?
    else {
        return Ok(None);
    };
    if tiff.len() < 8 {
        return Ok(None);
    }
    let big_endian = match &tiff[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return Ok(None),
    };
    if read_u16_from(&tiff[2..4], big_endian) != 42 {
        return Ok(None);
    }
    let first_ifd = u64::from(read_u32_from(&tiff[4..8], big_endian));
    let mut entries = 0u32;
    let Ok(ifd) = parse_embedded_ifd(&tiff, 8, first_ifd, big_endian, 1, &mut entries, budget)
    else {
        return Ok(None);
    };
    let slice = SliceSource::new(&tiff);
    let ctx = TiffReaderCtx {
        source: &slice,
        header_bytes: 8,
        source_len: Some(tiff.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    read_ifd_orientation(&ctx, &ifd)
}

fn collect_tiff_ifd_previews<S: ByteSource + ?Sized, T: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, T>,
    walk: &TiffWalk,
    base_offset: u64,
    default_orient: Option<Orientation>,
    col: &mut PreviewCollector<'_, S>,
) -> ImgResult<()> {
    for (_, ifd) in &walk.ifds {
        let orient = read_ifd_orientation(ctx, ifd)?.or(default_orient);
        let w = ctx
            .optional_tag_u64(ifd, TAG_IMAGE_WIDTH)?
            .and_then(|v| u32::try_from(v).ok());
        let h = ctx
            .optional_tag_u64(ifd, TAG_IMAGE_LENGTH)?
            .and_then(|v| u32::try_from(v).ok());
        let hint_dims = match (w, h) {
            (Some(w), Some(h)) if w > 0 && h > 0 => Some((w, h)),
            _ => None,
        };

        // 1. Standard TIFF/EXIF JPEGInterchangeFormat (513) + Length (514).
        if let (Some(rel_off), Some(len)) = (
            ctx.optional_tag_u64(ifd, TAG_JPEG_IF_OFFSET)?,
            ctx.optional_tag_u64(ifd, TAG_JPEG_IF_BYTE_COUNT)?,
        ) && len > 0
        {
            if rel_off < ctx.header_bytes {
                return Err(ImgError::malformed_bounds(
                    "JPEGInterchangeFormat offset overlaps TIFF header",
                    Some(rel_off),
                    ctx.header_bytes,
                    rel_off,
                ));
            }
            check_span(rel_off, len, ctx.source_len, "JPEGInterchangeFormat")?;
            let abs_off = base_offset.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow("preview_abs_offset", Some(base_offset), Some(rel_off))
            })?;
            col.try_add_jpeg(JpegCandidate {
                offset: abs_off,
                byte_len: len,
                hint_dims,
                orientation: orient,
                allow_soi_fixup: false,
                strict_chunk_first: true,
                label: "JPEGInterchangeFormat",
            })?;
        }

        // 2. Single-strip JPEG (Compression 6/7, non-CFA) or uncompressed RGB8 thumbnail.
        let comp = ctx.optional_tag_u64(ifd, TAG_COMPRESSION)?;
        let photo = ctx.optional_tag_u64(ifd, TAG_PHOTOMETRIC)?;
        if matches!(photo, Some(PHOTOMETRIC_CFA | PHOTOMETRIC_LINEAR_RAW)) {
            continue;
        }
        let (Some(off_tag), Some(cnt_tag)) = (
            ifd.raw_tags.get(&TAG_STRIP_OFFSETS),
            ifd.raw_tags.get(&TAG_STRIP_BYTE_COUNTS),
        ) else {
            continue;
        };
        if off_tag.count != 1 || cnt_tag.count != 1 {
            continue;
        }
        let (Some(rel_off), Some(len)) = (
            ctx.optional_tag_u64(ifd, TAG_STRIP_OFFSETS)?,
            ctx.optional_tag_u64(ifd, TAG_STRIP_BYTE_COUNTS)?,
        ) else {
            continue;
        };
        if len == 0 {
            continue;
        }
        if matches!(comp, Some(COMPRESSION_OLD_JPEG | COMPRESSION_JPEG)) {
            if rel_off < ctx.header_bytes {
                return Err(ImgError::malformed_bounds(
                    "TIFF JPEG strip offset overlaps header",
                    Some(rel_off),
                    ctx.header_bytes,
                    rel_off,
                ));
            }
            check_span(rel_off, len, ctx.source_len, "TIFF JPEG strip")?;
            let abs_off = base_offset.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow("preview_strip_offset", Some(base_offset), Some(rel_off))
            })?;
            col.try_add_jpeg(JpegCandidate {
                offset: abs_off,
                byte_len: len,
                hint_dims,
                orientation: orient,
                allow_soi_fixup: false,
                strict_chunk_first: false,
                label: "TIFF JPEG strip",
            })?;
        } else if comp == Some(COMPRESSION_UNCOMPRESSED)
            && photo == Some(PHOTOMETRIC_RGB)
            && let Some((tw, th)) = hint_dims
        {
            let spp = ctx.optional_tag_u64(ifd, TAG_SAMPLES_PER_PIXEL)?;
            if spp != Some(3) {
                continue;
            }
            let bps_ok = match ifd.raw_tags.get(&TAG_BITS_PER_SAMPLE) {
                Some(tag) if tag.count == 1 || tag.count == 3 => {
                    ctx.read_tag_u64_vec(tag)?.iter().all(|&b| b == 8)
                }
                _ => false,
            };
            if !bps_ok {
                continue;
            }
            let expected = u64::from(tw)
                .checked_mul(u64::from(th))
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "rgb8_preview_bytes",
                        Some(u64::from(tw)),
                        Some(u64::from(th)),
                    )
                })?;
            if len != expected {
                continue;
            }
            if rel_off < ctx.header_bytes {
                return Err(ImgError::malformed_bounds(
                    "TIFF RGB8 preview offset overlaps header",
                    Some(rel_off),
                    ctx.header_bytes,
                    rel_off,
                ));
            }
            check_span(rel_off, len, ctx.source_len, "TIFF RGB8 preview")?;
            col.budget.check_dimensions(tw, th)?;
            col.budget.check_chunk_bytes(len)?;
            let abs_off = base_offset.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow("preview_rgb8_offset", Some(base_offset), Some(rel_off))
            })?;
            col.push_unique(RawPreviewEntry {
                container: col.container,
                kind: RawPreviewKind::Rgb8,
                offset: abs_off,
                byte_len: len,
                width: Some(tw),
                height: Some(th),
                orientation: orient,
                soi_byte_fixup: false,
            });
        }
    }
    Ok(())
}

fn collect_rw2_preview<S: ByteSource + ?Sized>(
    ifd0: &ParsedIfd,
    orient: Option<Orientation>,
    total_meta: &mut u64,
    col: &mut PreviewCollector<'_, S>,
) -> ImgResult<()> {
    let Some(tag) = ifd0.raw_tags.get(&TAG_RW2_JPG_FROM_RAW) else {
        return Ok(());
    };
    if tag.payload_bytes <= 4 {
        return Ok(());
    }
    let off = tag.out_of_line_offset;
    let len = tag.payload_bytes;
    if off < 8 {
        return Err(ImgError::malformed_bounds(
            "RW2 JpgFromRaw offset overlaps header",
            Some(off),
            8,
            off,
        ));
    }
    check_span(off, len, col.source.len(), "RW2 JpgFromRaw")?;
    col.budget.check_chunk_bytes(len)?;
    let orientation = match orient {
        Some(o) => Some(o),
        None => read_jpeg_exif_orientation(col.source, off, len, total_meta, col.budget)?,
    };
    col.try_add_jpeg(JpegCandidate {
        offset: off,
        byte_len: len,
        hint_dims: None,
        orientation,
        allow_soi_fixup: false,
        strict_chunk_first: true,
        label: "RW2 JpgFromRaw",
    })
}

fn collect_leaf_pkts_preview<S: ByteSource + ?Sized>(
    tag: &RawTagEntry,
    orient: Option<Orientation>,
    col: &mut PreviewCollector<'_, S>,
) -> ImgResult<()> {
    if tag.payload_bytes < PKTS_HEADER_BYTES {
        return Ok(());
    }
    let start = tag.out_of_line_offset;
    let end = check_span(start, tag.payload_bytes, col.source.len(), "Leaf PKTS")?;
    let mut off = start;
    let mut hdr = [0u8; PKTS_HEADER_BYTES as usize];
    for _ in 0..MAX_PKTS_NODES {
        let Some(body_off) = off.checked_add(PKTS_HEADER_BYTES) else {
            break;
        };
        if body_off > end {
            break;
        }
        col.source.read_exact_at(off, &mut hdr)?;
        if &hdr[0..4] != b"PKTS" {
            break;
        }
        let rec_len = u64::from(u32::from_be_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]));
        let next = body_off
            .checked_add(rec_len)
            .ok_or_else(|| ImgError::overflow("leaf_pkts_end", Some(body_off), Some(rec_len)))?;
        if next > end {
            return Err(ImgError::malformed_bounds(
                "Leaf PKTS record extends past tag payload",
                Some(off),
                end,
                next,
            ));
        }
        let name_end = hdr[8..48].iter().position(|&b| b == 0).unwrap_or(40);
        if &hdr[8..8 + name_end] == b"JPEG_preview_data" {
            col.try_add_jpeg(JpegCandidate {
                offset: body_off,
                byte_len: rec_len,
                hint_dims: None,
                orientation: orient,
                allow_soi_fixup: false,
                strict_chunk_first: true,
                label: "Leaf JPEG_preview_data",
            })?;
        }
        off = next;
    }
    Ok(())
}

fn collect_olympus_mn_previews<S: ByteSource + ?Sized>(
    mn_tag: &RawTagEntry,
    walk: &mut TiffWalk,
    orient: Option<Orientation>,
    col: &mut PreviewCollector<'_, S>,
) -> ImgResult<()> {
    if mn_tag.payload_bytes < 16 {
        return Ok(());
    }
    let mn_off = mn_tag.out_of_line_offset;
    let mn_len = mn_tag.payload_bytes;
    check_span(mn_off, mn_len, col.source.len(), "Olympus MakerNote")?;
    let mut hdr = [0u8; 16];
    col.source.read_exact_at(mn_off, &mut hdr)?;
    let (hdr_bytes, big_endian) = if &hdr[0..8] == b"OLYMPUS\0" {
        match &hdr[8..10] {
            b"II" => (12u64, false),
            b"MM" => (12u64, true),
            _ => return Ok(()),
        }
    } else if &hdr[0..12] == b"OM SYSTEM\0\0\0" {
        match &hdr[12..14] {
            b"II" => (16u64, false),
            b"MM" => (16u64, true),
            _ => return Ok(()),
        }
    } else {
        return Ok(());
    };

    col.budget.check_depth(2)?;
    let sub = SubSliceSource::new(col.source, mn_off, mn_len);
    let mn_ctx = TiffReaderCtx {
        source: &sub,
        header_bytes: hdr_bytes,
        source_len: Some(mn_len),
        big_endian,
        is_bigtiff: false,
        budget: col.budget,
    };
    let mut guard = CycleGuard::new(col.budget.max_recursion_depth, 8);
    guard.enter(hdr_bytes)?;
    let mn_ifd = mn_ctx.read_ifd(hdr_bytes, &mut walk.total_entries, &mut walk.metadata_bytes)?;

    if let Some(thumb) = mn_ifd.raw_tags.get(&TAG_OLY_THUMBNAIL)
        && thumb.payload_bytes > 4
    {
        check_span(
            thumb.out_of_line_offset,
            thumb.payload_bytes,
            Some(mn_len),
            "Olympus ThumbnailImage",
        )?;
        col.try_add_jpeg(JpegCandidate {
            offset: mn_off + thumb.out_of_line_offset,
            byte_len: thumb.payload_bytes,
            hint_dims: None,
            orientation: orient,
            allow_soi_fixup: false,
            strict_chunk_first: true,
            label: "Olympus ThumbnailImage",
        })?;
    }

    if let Some(cs_off) = mn_ctx.optional_tag_u64(&mn_ifd, TAG_OLY_CAMERA_SETTINGS)?
        && cs_off >= hdr_bytes
        && cs_off < mn_len
    {
        col.budget.check_depth(3)?;
        guard.enter(cs_off)?;
        let cs_ifd = mn_ctx.read_ifd(cs_off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
        guard.leave();
        let valid = mn_ctx
            .optional_tag_u64(&cs_ifd, TAG_OLY_PREVIEW_VALID)?
            .unwrap_or(0);
        if valid == 1
            && let (Some(rel_start), Some(len)) = (
                mn_ctx.optional_tag_u64(&cs_ifd, TAG_OLY_PREVIEW_START)?,
                mn_ctx.optional_tag_u64(&cs_ifd, TAG_OLY_PREVIEW_LENGTH)?,
            )
            && len > 0
        {
            let abs_off = mn_off.checked_add(rel_start).ok_or_else(|| {
                ImgError::overflow("orf_preview_offset", Some(mn_off), Some(rel_start))
            })?;
            col.try_add_jpeg(JpegCandidate {
                offset: abs_off,
                byte_len: len,
                hint_dims: None,
                orientation: orient,
                allow_soi_fixup: false,
                strict_chunk_first: true,
                label: "Olympus PreviewImage",
            })?;
        }
    }
    guard.leave();
    Ok(())
}

fn collect_nikon_mn_preview<S: ByteSource + ?Sized>(
    mn_tag: &RawTagEntry,
    walk: &mut TiffWalk,
    orient: Option<Orientation>,
    col: &mut PreviewCollector<'_, S>,
) -> ImgResult<()> {
    if mn_tag.payload_bytes < 18 {
        return Ok(());
    }
    let mn_off = mn_tag.out_of_line_offset;
    let mn_len = mn_tag.payload_bytes;
    check_span(mn_off, mn_len, col.source.len(), "Nikon MakerNote")?;
    let mut hdr = [0u8; 18];
    col.source.read_exact_at(mn_off, &mut hdr)?;
    if &hdr[0..6] != b"Nikon\0" {
        return Ok(());
    }
    let big_endian = match &hdr[10..12] {
        b"II" => false,
        b"MM" => true,
        _ => return Ok(()),
    };
    if read_u16_from(&hdr[12..14], big_endian) != 42 {
        return Ok(());
    }
    let first_ifd = u64::from(read_u32_from(&hdr[14..18], big_endian));
    let tiff_base = mn_off + 10;
    let tiff_len = mn_len - 10;
    if first_ifd < 8 || first_ifd >= tiff_len {
        return Ok(());
    }
    col.budget.check_depth(2)?;
    let sub = SubSliceSource::new(col.source, tiff_base, tiff_len);
    let mn_ctx = TiffReaderCtx {
        source: &sub,
        header_bytes: 8,
        source_len: Some(tiff_len),
        big_endian,
        is_bigtiff: false,
        budget: col.budget,
    };
    let mut guard = CycleGuard::new(col.budget.max_recursion_depth, 8);
    guard.enter(first_ifd)?;
    let mn_ifd = mn_ctx.read_ifd(first_ifd, &mut walk.total_entries, &mut walk.metadata_bytes)?;
    if let Some(prev_off) = mn_ctx.optional_tag_u64(&mn_ifd, TAG_NIKON_PREVIEW_IFD)?
        && prev_off >= 8
        && prev_off < tiff_len
    {
        col.budget.check_depth(3)?;
        guard.enter(prev_off)?;
        let prev_ifd =
            mn_ctx.read_ifd(prev_off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
        guard.leave();
        if let (Some(rel_off), Some(len)) = (
            mn_ctx.optional_tag_u64(&prev_ifd, TAG_JPEG_IF_OFFSET)?,
            mn_ctx.optional_tag_u64(&prev_ifd, TAG_JPEG_IF_BYTE_COUNT)?,
        ) && len > 0
        {
            let abs_off = tiff_base.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow("nikon_preview_offset", Some(tiff_base), Some(rel_off))
            })?;
            col.try_add_jpeg(JpegCandidate {
                offset: abs_off,
                byte_len: len,
                hint_dims: None,
                orientation: orient,
                allow_soi_fixup: false,
                strict_chunk_first: true,
                label: "Nikon PreviewIFD JPEG",
            })?;
        }
    }
    guard.leave();
    Ok(())
}

fn collect_mrw_mn_preview<S: ByteSource + ?Sized, T: ByteSource + ?Sized>(
    ttw_ctx: &TiffReaderCtx<'_, T>,
    ttw_base: u64,
    mn_tag: &RawTagEntry,
    walk: &mut TiffWalk,
    orient: Option<Orientation>,
    col: &mut PreviewCollector<'_, S>,
) -> ImgResult<()> {
    if mn_tag.payload_bytes < 6 || mn_tag.out_of_line_offset < ttw_ctx.header_bytes {
        return Ok(());
    }
    let mn_off = mn_tag.out_of_line_offset;
    check_span(
        mn_off,
        mn_tag.payload_bytes,
        ttw_ctx.source_len,
        "MRW MakerNote",
    )?;
    col.budget.check_depth(2)?;
    walk.guard.enter(mn_off)?;
    let res = ttw_ctx.read_ifd(mn_off, &mut walk.total_entries, &mut walk.metadata_bytes);
    walk.guard.leave();
    let mn_ifd = res?;

    if let Some(tag) = mn_ifd.raw_tags.get(&TAG_MRW_THUMB_DATA)
        && tag.payload_bytes > 4
    {
        check_span(
            tag.out_of_line_offset,
            tag.payload_bytes,
            ttw_ctx.source_len,
            "MRW MakerNote 0x0081",
        )?;
        col.try_add_jpeg(JpegCandidate {
            offset: ttw_base + tag.out_of_line_offset,
            byte_len: tag.payload_bytes,
            hint_dims: None,
            orientation: orient,
            allow_soi_fixup: true,
            strict_chunk_first: true,
            label: "MRW MakerNote 0x0081",
        })?;
    }
    if let (Some(rel_off), Some(len)) = (
        ttw_ctx.optional_tag_u64(&mn_ifd, TAG_MRW_THUMB_OFFSET)?,
        ttw_ctx.optional_tag_u64(&mn_ifd, TAG_MRW_THUMB_LENGTH)?,
    ) && len > 0
    {
        check_span(rel_off, len, ttw_ctx.source_len, "MRW MakerNote 0x0088")?;
        col.try_add_jpeg(JpegCandidate {
            offset: ttw_base + rel_off,
            byte_len: len,
            hint_dims: None,
            orientation: orient,
            allow_soi_fixup: true,
            strict_chunk_first: true,
            label: "MRW MakerNote 0x0088",
        })?;
    }
    Ok(())
}

fn parse_tiff_previews<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    head8: &[u8; 8],
    budget: &ResourceBudget,
) -> ImgResult<Vec<RawPreviewEntry>> {
    let big_endian = &head8[0..2] == b"MM";
    let magic = read_u16_from(&head8[2..4], big_endian);
    let (header_bytes, is_bigtiff, first_ifd) = match magic {
        0x002A | 0x0055 | 0x4F52 | 0x5352 => (
            8u64,
            false,
            u64::from(read_u32_from(&head8[4..8], big_endian)),
        ),
        0x002B => {
            let off_sz = read_u16_from(&head8[4..6], big_endian);
            let reserved = read_u16_from(&head8[6..8], big_endian);
            if off_sz != 8 || reserved != 0 {
                return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
            }
            let mut off_buf = [0u8; 8];
            source.read_exact_at(8, &mut off_buf)?;
            let first = if big_endian {
                u64::from_be_bytes(off_buf)
            } else {
                u64::from_le_bytes(off_buf)
            };
            (16u64, true, first)
        }
        _ => {
            return Err(ImgError::unsupported(
                format!("unsupported TIFF/RAW magic {magic:#06x}"),
                Some(2),
            ));
        }
    };

    let mut is_cr2 = false;
    if magic == 0x002A && first_ifd >= 16 && source.len().is_none_or(|l| l >= 12) {
        let mut cr = [0u8; 2];
        if source.read_exact_at(8, &mut cr).is_ok() && &cr == b"CR" {
            is_cr2 = true;
        }
    }

    let ctx = TiffReaderCtx {
        source,
        header_bytes,
        source_len: source.len(),
        big_endian,
        is_bigtiff,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    let make = ctx.read_optional_ascii(walk.ifd0(), TAG_MAKE)?;
    let has_dng = walk
        .ifds
        .iter()
        .any(|(_, ifd)| ifd.raw_tags.contains_key(&TAG_DNG_VERSION));
    let leaf_tag = walk
        .ifds
        .iter()
        .find_map(|(_, ifd)| ifd.raw_tags.get(&TAG_LEAF_DATA).cloned());

    let container = match magic {
        0x4F52 | 0x5352 => RawPreviewContainer::Orf,
        0x0055 => {
            if is_leica_make(make.as_deref()) {
                RawPreviewContainer::Rwl
            } else {
                RawPreviewContainer::Rw2
            }
        }
        _ if has_dng => RawPreviewContainer::Dng,
        _ if is_cr2 => RawPreviewContainer::Cr2,
        _ if leaf_tag.is_some() => RawPreviewContainer::Mos,
        _ => make
            .as_deref()
            .and_then(classify_tiff_make)
            .map_or(RawPreviewContainer::Tiff, RawPreviewContainer::from),
    };

    let default_orient = read_ifd_orientation(&ctx, walk.ifd0())?;
    let mut col = PreviewCollector {
        source,
        budget,
        container,
        entries: Vec::new(),
    };

    if magic == 0x0055 {
        let TiffWalk {
            ref ifds,
            ref mut metadata_bytes,
            ..
        } = walk;
        collect_rw2_preview(&ifds[0].1, default_orient, metadata_bytes, &mut col)?;
    }
    collect_tiff_ifd_previews(&ctx, &walk, 0, default_orient, &mut col)?;

    if let Some(ref tag) = leaf_tag {
        collect_leaf_pkts_preview(tag, default_orient, &mut col)?;
    }

    if matches!(
        container,
        RawPreviewContainer::Orf | RawPreviewContainer::Nef
    ) && let Some(exif_ifd) = read_exif_ifd(&ctx, &mut walk)?
        && let Some(mn_tag) = exif_ifd.raw_tags.get(&TAG_MAKER_NOTE)
    {
        match container {
            RawPreviewContainer::Orf => {
                collect_olympus_mn_previews(mn_tag, &mut walk, default_orient, &mut col)?;
            }
            RawPreviewContainer::Nef => {
                collect_nikon_mn_preview(mn_tag, &mut walk, default_orient, &mut col)?;
            }
            _ => {}
        }
    }

    Ok(col.entries)
}

fn parse_raf_previews<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<RawPreviewEntry>> {
    let mut hdr = [0u8; RAF_HEADER_MIN as usize];
    source.read_exact_at(0, &mut hdr)?;
    if &hdr[0..16] != RAF_MAGIC {
        return Err(ImgError::malformed("invalid RAF magic header", Some(0)));
    }
    let jpeg_off = u64::from(u32::from_be_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]));
    let jpeg_len = u64::from(u32::from_be_bytes([hdr[88], hdr[89], hdr[90], hdr[91]]));
    if jpeg_len == 0 {
        return Ok(Vec::new());
    }
    if jpeg_off < RAF_HEADER_MIN {
        return Err(ImgError::malformed_bounds(
            "RAF embedded JPEG offset overlaps header",
            Some(jpeg_off),
            RAF_HEADER_MIN,
            jpeg_off,
        ));
    }
    check_span(jpeg_off, jpeg_len, source.len(), "RAF embedded JPEG")?;
    budget.check_chunk_bytes(jpeg_len)?;
    let mut total_meta = 0u64;
    let orientation =
        read_jpeg_exif_orientation(source, jpeg_off, jpeg_len, &mut total_meta, budget)?;
    let mut col = PreviewCollector {
        source,
        budget,
        container: RawPreviewContainer::Raf,
        entries: Vec::new(),
    };
    col.try_add_jpeg(JpegCandidate {
        offset: jpeg_off,
        byte_len: jpeg_len,
        hint_dims: None,
        orientation,
        allow_soi_fixup: false,
        strict_chunk_first: true,
        label: "RAF embedded JPEG",
    })?;
    Ok(col.entries)
}

fn parse_mrw_previews<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    head8: &[u8; 8],
    budget: &ResourceBudget,
) -> ImgResult<Vec<RawPreviewEntry>> {
    let mrm_len = u64::from(u32::from_be_bytes([head8[4], head8[5], head8[6], head8[7]]));
    let mrm_end = check_span(8, mrm_len, source.len(), "MRW header block")?;
    let mut pos = 8u64;
    let mut ttw: Option<(u64, u64)> = None;
    for _ in 0..MAX_MRW_BLOCKS {
        if pos == mrm_end {
            break;
        }
        let Some(body_off) = pos.checked_add(8) else {
            return Err(ImgError::overflow("mrw_block_hdr", Some(pos), Some(8)));
        };
        if body_off > mrm_end {
            return Err(ImgError::malformed_bounds(
                "truncated MRW block header",
                Some(pos),
                mrm_end,
                body_off,
            ));
        }
        let mut bh = [0u8; 8];
        source.read_exact_at(pos, &mut bh)?;
        let blen = u64::from(u32::from_be_bytes([bh[4], bh[5], bh[6], bh[7]]));
        let next = check_span(body_off, blen, Some(mrm_end), "MRW sub-block")?;
        if &bh[0..4] == b"\0TTW" && ttw.is_none() {
            ttw = Some((body_off, blen));
        }
        pos = next;
    }
    let Some((ttw_off, ttw_len)) = ttw else {
        return Ok(Vec::new());
    };
    if ttw_len < 8 {
        return Err(ImgError::malformed(
            "truncated MRW TTW TIFF header",
            Some(ttw_off),
        ));
    }
    let mut th = [0u8; 8];
    source.read_exact_at(ttw_off, &mut th)?;
    let big_endian = match &th[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => {
            return Err(ImgError::malformed(
                "invalid MRW TTW byte order",
                Some(ttw_off),
            ));
        }
    };
    if read_u16_from(&th[2..4], big_endian) != 42 {
        return Err(ImgError::malformed(
            "invalid MRW TTW TIFF magic",
            Some(ttw_off + 2),
        ));
    }
    let first_ifd = u64::from(read_u32_from(&th[4..8], big_endian));
    let sub = SubSliceSource::new(source, ttw_off, ttw_len);
    let ctx = TiffReaderCtx {
        source: &sub,
        header_bytes: 8,
        source_len: Some(ttw_len),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    let orient = read_ifd_orientation(&ctx, walk.ifd0())?;
    let mut col = PreviewCollector {
        source,
        budget,
        container: RawPreviewContainer::Mrw,
        entries: Vec::new(),
    };
    collect_tiff_ifd_previews(&ctx, &walk, ttw_off, orient, &mut col)?;
    if let Some(exif_ifd) = read_exif_ifd(&ctx, &mut walk)?
        && let Some(mn_tag) = exif_ifd.raw_tags.get(&TAG_MAKER_NOTE)
    {
        collect_mrw_mn_preview(&ctx, ttw_off, mn_tag, &mut walk, orient, &mut col)?;
    }
    Ok(col.entries)
}

fn find_child_box(
    buf: &[u8],
    start: usize,
    end: usize,
    want: &[u8; 4],
    boxes: &mut u32,
) -> ImgResult<Option<(usize, usize)>> {
    let src = SliceSource::new(buf);
    let mut pos = start as u64;
    let limit = end as u64;
    while pos < limit {
        *boxes = boxes.saturating_add(1);
        if *boxes > MAX_CR3_CHILD_BOXES {
            return Err(ImgError::malformed_bounds(
                "too many CR3 moov child boxes",
                Some(pos),
                u64::from(MAX_CR3_CHILD_BOXES),
                u64::from(*boxes),
            ));
        }
        let span = read_box_span_at(&src, pos, Some(limit))?;
        let Some(box_end) = span.end_offset() else {
            break;
        };
        if &span.fourcc == want {
            return Ok(Some((span.body_offset as usize, box_end as usize)));
        }
        pos = box_end;
    }
    Ok(None)
}

fn parse_cr3_stbl_single_sample(
    moov: &[u8],
    start: usize,
    end: usize,
    boxes: &mut u32,
) -> ImgResult<Option<(u64, u64)>> {
    let src = SliceSource::new(moov);
    let mut pos = start as u64;
    let limit = end as u64;
    let mut offset: Option<u64> = None;
    let mut size: Option<u64> = None;
    while pos < limit {
        *boxes = boxes.saturating_add(1);
        if *boxes > MAX_CR3_CHILD_BOXES {
            return Err(ImgError::malformed_bounds(
                "too many CR3 stbl boxes",
                Some(pos),
                u64::from(MAX_CR3_CHILD_BOXES),
                u64::from(*boxes),
            ));
        }
        let span = read_box_span_at(&src, pos, Some(limit))?;
        let Some(box_end) = span.end_offset() else {
            break;
        };
        let body = &moov[span.body_offset as usize..box_end as usize];
        match &span.fourcc {
            b"co64" if body.len() >= 16 => {
                let cnt = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                if cnt == 1 {
                    offset = Some(u64::from_be_bytes(body[8..16].try_into().unwrap()));
                }
            }
            b"stco" if body.len() >= 12 => {
                let cnt = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                if cnt == 1 {
                    offset = Some(u64::from(u32::from_be_bytes([
                        body[8], body[9], body[10], body[11],
                    ])));
                }
            }
            b"stsz" if body.len() >= 12 => {
                let sample_size = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let cnt = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                if cnt == 1 {
                    if sample_size > 0 {
                        size = Some(u64::from(sample_size));
                    } else if body.len() >= 16 {
                        size = Some(u64::from(u32::from_be_bytes([
                            body[12], body[13], body[14], body[15],
                        ])));
                    }
                }
            }
            _ => {}
        }
        pos = box_end;
    }
    Ok(offset.zip(size))
}

fn parse_cr3_cmt1_orientation(body: &[u8], budget: &ResourceBudget) -> Option<Orientation> {
    if body.len() < 8 {
        return None;
    }
    let big_endian = match &body[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return None,
    };
    if read_u16_from(&body[2..4], big_endian) != 42 {
        return None;
    }
    let first_ifd = u64::from(read_u32_from(&body[4..8], big_endian));
    let mut entries = 0u32;
    let ifd = parse_embedded_ifd(body, 8, first_ifd, big_endian, 1, &mut entries, budget).ok()?;
    let src = SliceSource::new(body);
    let ctx = TiffReaderCtx {
        source: &src,
        header_bytes: 8,
        source_len: Some(body.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    read_ifd_orientation(&ctx, &ifd).ok().flatten()
}

fn parse_cr3_previews<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<RawPreviewEntry>> {
    let source_len = source.len();
    let ftyp = read_box_span_at(source, 0, source_len)?;
    let Some(ftyp_len) = ftyp.body_len else {
        return Err(ImgError::malformed("CR3 ftyp box missing length", Some(0)));
    };
    if &ftyp.fourcc != b"ftyp" || !(8..=256).contains(&ftyp_len) {
        return Err(ImgError::unsupported(
            "not a CR3 ISOBMFF container",
            Some(0),
        ));
    }
    let mut ftyp_full = alloc_zeroed((ftyp.body_offset + ftyp_len) as usize, "CR3 ftyp")?;
    source.read_exact_at(0, &mut ftyp_full)?;
    let is_cr3 = ftyp_brand_slice(&ftyp_full).is_some_and(|(major, compat)| {
        major == b"crx " || compat.as_chunks::<4>().0.contains(b"crx ")
    });
    if !is_cr3 {
        return Err(ImgError::unsupported(
            "ISOBMFF container is not CR3",
            Some(0),
        ));
    }

    let mut orientation: Option<Orientation> = None;
    let mut pending: Vec<JpegCandidate<'static>> = Vec::new();
    let mut pos = ftyp.body_offset + ftyp_len;
    let mut seen_moov = false;

    for _ in 0..MAX_CR3_TOP_BOXES {
        if let Some(total) = source_len
            && pos >= total
        {
            break;
        }
        let span = match read_box_span_at(source, pos, source_len) {
            Ok(s) => s,
            Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                ..
            }) if source_len.is_none() => break,
            Err(e) => return Err(e),
        };
        let Some(body_len) = span.body_len else {
            break;
        };
        let Some(box_end) = span.end_offset() else {
            break;
        };
        match &span.fourcc {
            b"moov" if !seen_moov => {
                seen_moov = true;
                budget.check_metadata_bytes(body_len)?;
                if body_len > MAX_CR3_MOOV_BYTES {
                    return Err(ImgError::budget_exceeded_at(
                        BudgetKind::MetadataBytes,
                        MAX_CR3_MOOV_BYTES,
                        body_len,
                        span.offset,
                        "CR3 moov box exceeds preview cap",
                    ));
                }
                budget.check_alloc_bytes(body_len)?;
                source.check_remaining(
                    body_len,
                    span.body_offset,
                    "CR3 moov box exceeds remaining read budget",
                )?;
                let mut moov = alloc_zeroed(body_len as usize, "CR3 moov")?;
                source.read_exact_at(span.body_offset, &mut moov)?;
                let msrc = SliceSource::new(&moov);
                let mut mpos = 0u64;
                let mut boxes = 0u32;
                while mpos < body_len {
                    boxes = boxes.saturating_add(1);
                    if boxes > MAX_CR3_CHILD_BOXES {
                        return Err(ImgError::malformed_bounds(
                            "too many CR3 moov boxes",
                            Some(span.body_offset + mpos),
                            u64::from(MAX_CR3_CHILD_BOXES),
                            u64::from(boxes),
                        ));
                    }
                    let ch = read_box_span_at(&msrc, mpos, Some(body_len))?;
                    let Some(ch_end) = ch.end_offset() else {
                        break;
                    };
                    let cbody = &moov[ch.body_offset as usize..ch_end as usize];
                    if &ch.fourcc == b"uuid" && cbody.len() >= 16 && cbody[..16] == CANON_META_UUID
                    {
                        let mut upos = ch.body_offset + 16;
                        while upos < ch_end {
                            boxes = boxes.saturating_add(1);
                            if boxes > MAX_CR3_CHILD_BOXES {
                                break;
                            }
                            let ub = read_box_span_at(&msrc, upos, Some(ch_end))?;
                            let Some(ub_end) = ub.end_offset() else {
                                break;
                            };
                            let ubody = &moov[ub.body_offset as usize..ub_end as usize];
                            if &ub.fourcc == b"CMT1" && orientation.is_none() {
                                orientation = parse_cr3_cmt1_orientation(ubody, budget);
                            } else if &ub.fourcc == b"THMB" && ubody.len() >= 14 {
                                let hdr_len = if ubody[0] == 0 { 16usize } else { 14usize };
                                if ubody.len() >= hdr_len {
                                    let w = u32::from(u16::from_be_bytes([ubody[4], ubody[5]]));
                                    let h = u32::from(u16::from_be_bytes([ubody[6], ubody[7]]));
                                    let jlen = u64::from(u32::from_be_bytes([
                                        ubody[8], ubody[9], ubody[10], ubody[11],
                                    ]));
                                    let joff = span.body_offset + ub.body_offset + hdr_len as u64;
                                    check_span(
                                        joff,
                                        jlen,
                                        Some(span.body_offset + ub_end),
                                        "CR3 THMB JPEG",
                                    )?;
                                    let hint = (w > 0 && h > 0).then_some((w, h));
                                    pending.push(JpegCandidate {
                                        offset: joff,
                                        byte_len: jlen,
                                        hint_dims: hint,
                                        orientation: None,
                                        allow_soi_fixup: false,
                                        strict_chunk_first: true,
                                        label: "CR3 THMB",
                                    });
                                }
                            }
                            upos = ub_end;
                        }
                    } else if &ch.fourcc == b"trak"
                        && let Some((ms, me)) = find_child_box(
                            &moov,
                            ch.body_offset as usize,
                            ch_end as usize,
                            b"mdia",
                            &mut boxes,
                        )?
                        && let Some((is, ie)) = find_child_box(&moov, ms, me, b"minf", &mut boxes)?
                        && let Some((ss, se)) = find_child_box(&moov, is, ie, b"stbl", &mut boxes)?
                        && let Some((toff, tlen)) =
                            parse_cr3_stbl_single_sample(&moov, ss, se, &mut boxes)?
                        && tlen > 0
                    {
                        pending.push(JpegCandidate {
                            offset: toff,
                            byte_len: tlen,
                            hint_dims: None,
                            orientation: None,
                            allow_soi_fixup: false,
                            strict_chunk_first: false,
                            label: "CR3 track JPEG",
                        });
                    }
                    mpos = ch_end;
                }
            }
            b"uuid" if body_len >= 48 => {
                let mut uhdr = [0u8; 48];
                source.read_exact_at(span.body_offset, &mut uhdr)?;
                if uhdr[..16] == CANON_PRVW_UUID && &uhdr[28..32] == b"PRVW" {
                    let prvw_sz =
                        u64::from(u32::from_be_bytes([uhdr[24], uhdr[25], uhdr[26], uhdr[27]]));
                    let prvw_off = span.body_offset + 24;
                    if prvw_sz < 24 {
                        return Err(ImgError::malformed(
                            "truncated CR3 PRVW box",
                            Some(prvw_off),
                        ));
                    }
                    let prvw_end = check_span(prvw_off, prvw_sz, Some(box_end), "CR3 PRVW box")?;
                    let w = u32::from(u16::from_be_bytes([uhdr[38], uhdr[39]]));
                    let h = u32::from(u16::from_be_bytes([uhdr[40], uhdr[41]]));
                    let jlen =
                        u64::from(u32::from_be_bytes([uhdr[44], uhdr[45], uhdr[46], uhdr[47]]));
                    let joff = prvw_off + 24;
                    check_span(joff, jlen, Some(prvw_end), "CR3 PRVW JPEG")?;
                    let hint = (w > 0 && h > 0).then_some((w, h));
                    pending.push(JpegCandidate {
                        offset: joff,
                        byte_len: jlen,
                        hint_dims: hint,
                        orientation: None,
                        allow_soi_fixup: false,
                        strict_chunk_first: true,
                        label: "CR3 PRVW",
                    });
                }
            }
            _ => {}
        }
        pos = box_end;
    }

    let mut col = PreviewCollector {
        source,
        budget,
        container: RawPreviewContainer::Cr3,
        entries: Vec::new(),
    };
    for mut cand in pending {
        cand.orientation = orientation;
        col.try_add_jpeg(cand)?;
    }
    Ok(col.entries)
}

fn list_raw_previews_budgeted<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<RawPreviewEntry>> {
    let mut head8 = [0u8; 8];
    source.read_exact_at(0, &mut head8)?;
    if &head8 == b"FUJIFILM" {
        parse_raf_previews(source, budget)
    } else if &head8[0..4] == b"\0MRM" {
        parse_mrw_previews(source, &head8, budget)
    } else if &head8[4..8] == b"ftyp" {
        parse_cr3_previews(source, budget)
    } else if matches!(&head8[0..2], b"II" | b"MM") {
        parse_tiff_previews(source, &head8, budget)
    } else {
        Err(ImgError::unsupported(
            "unrecognized RAW container header for preview extraction",
            Some(0),
        ))
    }
}

fn select_preview(
    entries: &[RawPreviewEntry],
    selection: RawPreviewSelection,
) -> Option<RawPreviewEntry> {
    let largest_key = |e: &RawPreviewEntry| {
        (
            e.pixels().unwrap_or(0),
            u8::from(e.kind == RawPreviewKind::Jpeg),
            e.byte_len,
            std::cmp::Reverse(e.offset),
        )
    };
    let smallest_key = |e: &RawPreviewEntry| {
        (
            e.pixels().unwrap_or(u64::MAX),
            u8::from(e.kind != RawPreviewKind::Jpeg),
            e.byte_len,
            e.offset,
        )
    };
    match selection {
        RawPreviewSelection::Largest => entries.iter().copied().max_by_key(largest_key),
        RawPreviewSelection::LargestJpeg => entries
            .iter()
            .copied()
            .filter(|e| e.kind == RawPreviewKind::Jpeg)
            .max_by_key(largest_key),
        RawPreviewSelection::Smallest => entries.iter().copied().min_by_key(smallest_key),
        RawPreviewSelection::AtLeast { min_edge } => entries
            .iter()
            .copied()
            .filter(|e| e.max_edge().is_some_and(|m| m >= min_edge))
            .min_by_key(smallest_key)
            .or_else(|| entries.iter().copied().max_by_key(largest_key)),
    }
}

fn read_preview_entry_budgeted<S: ByteSource + ?Sized>(
    source: &BudgetedSource<'_, S>,
    entry: &RawPreviewEntry,
    budget: &ResourceBudget,
) -> ImgResult<RawPreview> {
    if entry.byte_len == 0 {
        return Err(ImgError::malformed(
            "embedded RAW preview length must be non-zero",
            Some(entry.offset),
        ));
    }
    check_span(
        entry.offset,
        entry.byte_len,
        source.len(),
        "embedded RAW preview",
    )?;
    budget.check_chunk_bytes(entry.byte_len)?;
    budget.check_alloc_bytes(entry.byte_len)?;
    if let (Some(w), Some(h)) = (entry.width, entry.height) {
        budget.check_dimensions(w, h)?;
    }
    match entry.kind {
        RawPreviewKind::Jpeg if entry.byte_len < 4 => {
            return Err(ImgError::malformed(
                "embedded JPEG preview shorter than 4 bytes",
                Some(entry.offset),
            ));
        }
        RawPreviewKind::Rgb8 => {
            let (Some(w), Some(h)) = (entry.width, entry.height) else {
                return Err(ImgError::malformed(
                    "RGB8 preview entry requires width and height",
                    Some(entry.offset),
                ));
            };
            let expected = u64::from(w)
                .checked_mul(u64::from(h))
                .and_then(|p| p.checked_mul(3))
                .ok_or_else(|| {
                    ImgError::overflow("rgb8_preview_len", Some(u64::from(w)), Some(u64::from(h)))
                })?;
            if entry.byte_len != expected {
                return Err(ImgError::malformed_bounds(
                    "RGB8 preview byte_len does not match width * height * 3",
                    Some(entry.offset),
                    expected,
                    entry.byte_len,
                ));
            }
        }
        RawPreviewKind::Jpeg => {}
    }
    source.check_remaining(
        entry.byte_len,
        entry.offset,
        "embedded RAW preview exceeds remaining read budget",
    )?;
    let len = usize::try_from(entry.byte_len)
        .map_err(|_| ImgError::overflow("raw_preview_usize", Some(entry.byte_len), None))?;
    let mut bytes = alloc_zeroed(len, "embedded RAW preview")?;
    source.read_exact_at(entry.offset, &mut bytes)?;
    if entry.kind == RawPreviewKind::Jpeg {
        if entry.soi_byte_fixup && bytes[1] == 0xD8 && bytes[2] == 0xFF {
            bytes[0] = 0xFF;
        }
        if bytes[0] != 0xFF || bytes[1] != 0xD8 || bytes[2] != 0xFF {
            return Err(ImgError::malformed(
                "embedded JPEG preview missing SOI marker",
                Some(entry.offset),
            ));
        }
    }
    Ok(RawPreview {
        entry: *entry,
        bytes,
    })
}

/// Discover all embedded preview/thumbnail descriptors in a RAW container
/// using bounded [`ByteSource`] range reads without reading preview payloads or
/// decoding any RAW mosaic pixels.
pub fn list_raw_previews<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<Vec<RawPreviewEntry>> {
    budget.validate()?;
    let wrapped = BudgetedSource::new(source, budget);
    list_raw_previews_budgeted(&wrapped, budget)
}

/// Extract the largest embedded preview from a RAW container via bounded
/// [`ByteSource`] range reads without decoding or demosaicing RAW pixels.
///
/// Returns `Ok(None)` when the container is valid and carries no embedded
/// preview (e.g. minimal CinemaDNG frames).
pub fn extract_raw_preview<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<Option<RawPreview>> {
    extract_raw_preview_with(source, RawPreviewSelection::Largest, budget)
}

/// Extract an embedded preview chosen by `selection` from a RAW container via
/// bounded [`ByteSource`] range reads without decoding RAW pixels.
pub fn extract_raw_preview_with<S: ByteSource + ?Sized>(
    source: &S,
    selection: RawPreviewSelection,
    budget: &ResourceBudget,
) -> ImgResult<Option<RawPreview>> {
    budget.validate()?;
    let wrapped = BudgetedSource::new(source, budget);
    let entries = list_raw_previews_budgeted(&wrapped, budget)?;
    let Some(chosen) = select_preview(&entries, selection) else {
        return Ok(None);
    };
    read_preview_entry_budgeted(&wrapped, &chosen, budget).map(Some)
}

/// Read the bytes of a previously discovered [`RawPreviewEntry`], re-checking
/// all bounds and [`ResourceBudget`] limits.
pub fn extract_raw_preview_entry<S: ByteSource + ?Sized>(
    source: &S,
    entry: &RawPreviewEntry,
    budget: &ResourceBudget,
) -> ImgResult<RawPreview> {
    budget.validate()?;
    let wrapped = BudgetedSource::new(source, budget);
    read_preview_entry_budgeted(&wrapped, entry, budget)
}
