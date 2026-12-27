use libimg_core::{BudgetKind, ImgError, ImgResult, Orientation, ResourceBudget};
use libimg_io::{ByteSource, CycleGuard, SafeCursor};
use serde::{Deserialize, Serialize};

/// Bounded header window read from non-slice [`ByteSource`] implementations during preflight.
pub const PREFLIGHT_HEADER_WINDOW: usize = 64 * 1024;

/// Identified container family during adversarial header preflight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerKind {
    Png,
    Jpeg,
    Tiff,
    Gif,
    Webp,
    Isobmff,
    OpenExr,
    Jxl,
    Pnm,
    Qoi,
    Bmp,
    Tga,
    Hdr,
    Ico,
    Farbfeld,
    Dds,
    Psd,
    Raw,
    Unknown,
}

/// Summary produced by [`check_container_preflight`] without allocating pixel buffers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub container: ContainerKind,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub estimated_live_bytes: u64,
    pub frames: u32,
    pub progressive_scans: u32,
    pub metadata_bytes: u64,
    pub chunks_or_boxes_inspected: u64,
    /// Optional EXIF/TIFF IFD0 display orientation (`1..=8`) detected during header preflight.
    #[serde(default)]
    pub orientation: Option<Orientation>,
    /// `true` when the container signals an ISO/TS 21496-1 or UltraHDR gain map.
    #[serde(default)]
    pub has_gain_map: bool,
}

/// Maximum declared PNG `iCCP` size eagerly inflated in-place during a decode-bound preflight
/// pass (reusing the `libimg_io::deflate::Decompressor` already created for the 128-byte header check).
#[cfg(feature = "png")]
const MAX_EAGER_ICCP_BYTES: u64 = 64 * 1024;

/// PNG ancillary metadata spans and optional eagerly inflated `iCCP` captured during a
/// decode-bound preflight pass so `decode_png` avoids re-walking chunks or re-inflating `iCCP`.
#[cfg(feature = "png")]
#[derive(Debug, Default)]
pub(crate) struct PngPreflightHints {
    pub(crate) scanned: bool,
    pub(crate) iccp_span: Option<(usize, usize)>,
    pub(crate) iccp_inflated: Option<Vec<u8>>,
    pub(crate) exif_span: Option<(usize, usize)>,
}

/// JPEG APP1/APP2 metadata spans and primary `EOI` offset captured during a decode-bound
/// preflight pass so `decode_jpeg` and `embed_jpeg_metadata` avoid re-scanning entropy data.
#[cfg(feature = "jpeg")]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct JpegPreflightHints {
    pub(crate) scanned: bool,
    pub(crate) exif_span: Option<(usize, usize)>,
    pub(crate) iso_21496_span: Option<(usize, usize)>,
    pub(crate) gain_map_xmp_span: Option<(usize, usize)>,
    pub(crate) mpf_span: Option<(usize, usize)>,
    pub(crate) eoi_end: usize,
}

#[cfg(feature = "jpeg")]
impl JpegPreflightHints {
    #[inline]
    pub(crate) fn to_meta_scan(self, src: &[u8]) -> crate::gainmap::JpegMetaScan<'_> {
        crate::gainmap::JpegMetaScan {
            exif: self.exif_span.map(|(s, e)| &src[s..e]),
            iso_21496: self.iso_21496_span.map(|(s, e)| &src[s..e]),
            gain_map_xmp: self.gain_map_xmp_span.map(|(s, e)| &src[s..e]),
            mpf: self.mpf_span.map(|(s, e)| (&src[s..e], s as u64)),
            eoi_end: self.eoi_end,
        }
    }
}

/// Internal side-channel captured only by decode-bound preflight (`check_container_preflight_with_hints`).
/// Standalone [`check_container_preflight`] / `probe` passes `None` and stays zero-allocation.
#[derive(Debug, Default)]
pub(crate) struct PreflightHints {
    #[cfg(feature = "png")]
    pub(crate) png: PngPreflightHints,
    #[cfg(feature = "jpeg")]
    pub(crate) jpeg: JpegPreflightHints,
    #[cfg(feature = "raw")]
    pub(crate) tiff_is_camera_raw: bool,
}

/// Inspect a container byte slice using [`SafeCursor`], [`CycleGuard`], and [`ResourceBudget`]
/// before any decoder allocates pixel, coefficient, or metadata buffers.
///
/// Enforces adversarial bomb classes `B1–B10` in `< 100 µs` and `< 64 KiB` live memory.
pub fn check_container_preflight(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    check_container_prefix_preflight(src, true, budget)
}

/// Run complete [`check_container_preflight`] while capturing [`PreflightHints`] for an immediate
/// decode of the same `(src, budget)`.
pub(crate) fn check_container_preflight_with_hints(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<(PreflightReport, PreflightHints)> {
    let mut hints = PreflightHints::default();
    let report = check_container_prefix_preflight_inner(src, true, budget, Some(&mut hints))?;
    Ok((report, hints))
}

/// Inspect either a complete container (`is_complete = true`) or a leading header window
/// (`is_complete = false`) using [`SafeCursor`], [`CycleGuard`], and [`ResourceBudget`].
///
/// When `is_complete` is `false`, header dimensions, live byte budgets, chunk limits, and
/// cycle checks are enforced on everything inside `src`, while EOF/trailing-marker checks are
/// deferred until the full payload is assembled.
pub fn check_container_prefix_preflight(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    check_container_prefix_preflight_inner(src, is_complete, budget, None)
}

#[cfg(test)]
thread_local! {
    static PREFLIGHT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn check_container_prefix_preflight_inner(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
    hints: Option<&mut PreflightHints>,
) -> ImgResult<PreflightReport> {
    #[cfg(test)]
    PREFLIGHT_CALLS.with(|c| c.set(c.get() + 1));
    #[cfg(not(any(feature = "png", feature = "jpeg", feature = "raw")))]
    let _ = hints;
    budget.validate()?;
    if src.is_empty() {
        return Err(ImgError::malformed("empty input buffer", Some(0)));
    }
    budget.check_bytes_read(src.len() as u64)?;

    let sniffed = sniff_container(src);
    // TGA v2 detection relies on the trailing 26-byte footer, which is only authoritative on a
    // complete buffer.
    let container = if !is_complete && sniffed == ContainerKind::Tga {
        ContainerKind::Unknown
    } else {
        sniffed
    };
    match container {
        #[cfg(feature = "png")]
        ContainerKind::Png => {
            preflight_png_inner(src, is_complete, budget, hints.map(|h| &mut h.png))
        }
        #[cfg(not(feature = "png"))]
        ContainerKind::Png => preflight_png(src, is_complete, budget),
        #[cfg(feature = "jpeg")]
        ContainerKind::Jpeg => preflight_jpeg(src, is_complete, budget, hints.map(|h| &mut h.jpeg)),
        #[cfg(not(feature = "jpeg"))]
        ContainerKind::Jpeg => preflight_jpeg(src, is_complete, budget),
        ContainerKind::Tiff => {
            let report = preflight_tiff(src, is_complete, budget)?;
            #[cfg(feature = "raw")]
            if libimg_raw::looks_like_camera_raw(src) {
                if let Some(h) = hints {
                    h.tiff_is_camera_raw = true;
                }
                let raw = libimg_raw::preflight_camera_raw_prefix(src, is_complete, budget)?;
                return merge_tiff_raw_preflight(report, raw, budget);
            }
            Ok(report)
        }
        ContainerKind::Gif => preflight_gif(src, is_complete, budget),
        ContainerKind::Webp => preflight_webp(src, is_complete, budget),
        ContainerKind::Isobmff => preflight_isobmff(src, is_complete, budget),
        ContainerKind::OpenExr => preflight_openexr(src, is_complete, budget),
        ContainerKind::Jxl => preflight_jxl(src, is_complete, budget),
        ContainerKind::Pnm => preflight_pnm(src, is_complete, budget),
        ContainerKind::Qoi => preflight_qoi(src, is_complete, budget),
        ContainerKind::Bmp => preflight_bmp(src, is_complete, budget),
        ContainerKind::Tga => preflight_tga(src, is_complete, budget),
        ContainerKind::Hdr => preflight_hdr(src, is_complete, budget),
        ContainerKind::Ico => preflight_ico(src, is_complete, budget),
        ContainerKind::Farbfeld => preflight_farbfeld(src, is_complete, budget),
        ContainerKind::Dds => preflight_dds(src, is_complete, budget),
        ContainerKind::Psd => preflight_psd(src, is_complete, budget),
        #[cfg(feature = "raw")]
        ContainerKind::Raw => preflight_raw(src, is_complete, budget),
        #[cfg(not(feature = "raw"))]
        ContainerKind::Raw => Ok(unknown_preflight_report()),
        ContainerKind::Unknown => Ok(unknown_preflight_report()),
    }
}

#[inline]
const fn unknown_preflight_report() -> PreflightReport {
    PreflightReport {
        container: ContainerKind::Unknown,
        width: None,
        height: None,
        estimated_live_bytes: 0,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: 0,
        chunks_or_boxes_inspected: 0,
        orientation: None,
        has_gain_map: false,
    }
}

#[cfg(feature = "raw")]
fn preflight_raw(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let raw = libimg_raw::preflight_camera_raw_prefix(src, is_complete, budget)?;
    if let (Some(w), Some(h)) = (raw.width, raw.height) {
        budget.check_dimensions(w, h)?;
    }
    budget.check_alloc_bytes(raw.estimated_live_bytes)?;
    budget.check_metadata_bytes(raw.metadata_bytes)?;
    budget.check_frames(raw.frames)?;
    Ok(PreflightReport {
        container: ContainerKind::Raw,
        width: raw.width,
        height: raw.height,
        estimated_live_bytes: raw.estimated_live_bytes,
        frames: raw.frames,
        progressive_scans: 0,
        metadata_bytes: raw.metadata_bytes,
        chunks_or_boxes_inspected: u64::from(raw.chunks_inspected),
        orientation: raw.orientation.and_then(Orientation::from_exif),
        has_gain_map: false,
    })
}

#[cfg(feature = "raw")]
fn merge_tiff_raw_preflight(
    mut report: PreflightReport,
    raw: libimg_raw::CameraRawPreflight,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if let (Some(w), Some(h)) = (raw.width, raw.height) {
        budget.check_dimensions(w, h)?;
        report.width = Some(w);
        report.height = Some(h);
    }
    report.estimated_live_bytes = report.estimated_live_bytes.max(raw.estimated_live_bytes);
    report.metadata_bytes = report.metadata_bytes.max(raw.metadata_bytes);
    report.chunks_or_boxes_inspected = report
        .chunks_or_boxes_inspected
        .max(u64::from(raw.chunks_inspected));
    if report.orientation.is_none() {
        report.orientation = raw.orientation.and_then(Orientation::from_exif);
    }
    budget.check_alloc_bytes(report.estimated_live_bytes)?;
    budget.check_metadata_bytes(report.metadata_bytes)?;
    Ok(report)
}

/// Bounded preflight over an arbitrary [`ByteSource`].
///
/// Uses zero-copy `as_slice()` when resident, or reads at most [`PREFLIGHT_HEADER_WINDOW`] bytes
/// (clamped to `budget.max_bytes_read`) before any full-stream fetch.
pub fn check_source_preflight<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    budget.validate()?;
    if let Some(total) = source.len() {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)));
        }
        budget.check_bytes_read(total)?;
    }
    if let Some(slice) = source.as_slice() {
        return check_container_prefix_preflight(slice, true, budget);
    }
    let window_cap = usize::try_from(budget.max_bytes_read.min(PREFLIGHT_HEADER_WINDOW as u64))
        .unwrap_or(PREFLIGHT_HEADER_WINDOW);
    let to_read = source.len().map_or(window_cap, |n| {
        usize::try_from(n).unwrap_or(window_cap).min(window_cap)
    });
    let mut buf = vec![0u8; to_read];
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = source.read_at(filled as u64, &mut buf[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    buf.truncate(filled);
    let is_complete =
        filled < window_cap || source.len().is_some_and(|total| (filled as u64) >= total);
    check_container_prefix_preflight(&buf, is_complete, budget)
}

/// Identify container family from leading magic bytes without panicking on short slices.
pub fn sniff_container(head: &[u8]) -> ContainerKind {
    if head.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        ContainerKind::Png
    } else if head.starts_with(&[0xFF, 0xD8]) {
        ContainerKind::Jpeg
    } else if head.starts_with(b"II\x2A\x00")
        || head.starts_with(b"MM\x00\x2A")
        || head.starts_with(b"II\x2B\x00")
        || head.starts_with(b"MM\x00\x2B")
    {
        ContainerKind::Tiff
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        ContainerKind::Gif
    } else if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        ContainerKind::Webp
    } else if head.starts_with(&[0xFF, 0x0A])
        || head.starts_with(&[
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ])
    {
        ContainerKind::Jxl
    } else if head.len() >= 12 && &head[4..8] == b"ftyp" {
        ContainerKind::Isobmff
    } else if head.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        ContainerKind::OpenExr
    } else if head.starts_with(b"qoif") {
        ContainerKind::Qoi
    } else if matches!(head.get(..2), Some([b'P', b'1'..=b'7']))
        && head.get(2).is_some_and(|b| b.is_ascii_whitespace())
    {
        ContainerKind::Pnm
    } else if head.starts_with(b"BM") {
        ContainerKind::Bmp
    } else if head.starts_with(b"#?RADIANCE") || head.starts_with(b"#?RGBE") {
        ContainerKind::Hdr
    } else if head.starts_with(&[0x00, 0x00, 0x01, 0x00]) {
        ContainerKind::Ico
    } else if head.starts_with(b"farbfeld") {
        ContainerKind::Farbfeld
    } else if head.starts_with(b"DDS ") {
        ContainerKind::Dds
    } else if head.starts_with(b"8BPS") {
        ContainerKind::Psd
    } else if is_non_tiff_raw_magic(head) {
        ContainerKind::Raw
    } else if head.len() >= 44 && head.ends_with(b"TRUEVISION-XFILE.\0") {
        ContainerKind::Tga
    } else {
        ContainerKind::Unknown
    }
}

#[inline]
fn is_non_tiff_raw_magic(head: &[u8]) -> bool {
    #[cfg(feature = "raw")]
    {
        libimg_raw::has_non_tiff_camera_raw_magic(head)
    }
    #[cfg(not(feature = "raw"))]
    {
        let _ = head;
        false
    }
}

fn ftyp_brand_slice(head: &[u8]) -> Option<(&[u8], &[u8])> {
    if head.len() < 12 || &head[4..8] != b"ftyp" {
        return None;
    }
    let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let (brand_off, ftyp_end) = if size32 == 1 {
        if head.len() < 20 {
            return None;
        }
        let large = u64::from_be_bytes([
            head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
        ]);
        if large < 20 {
            return None;
        }
        (16usize, usize::try_from(large).unwrap_or(head.len()))
    } else if size32 == 0 {
        (8usize, head.len())
    } else if size32 < 12 {
        return None;
    } else {
        (8usize, size32 as usize)
    };
    let end = ftyp_end.min(head.len()).min(brand_off.saturating_add(512));
    let major = head.get(brand_off..brand_off + 4)?;
    let compat = head.get(brand_off + 8..end).unwrap_or(&[]);
    Some((major, compat))
}

#[inline]
fn is_hevc_brand(brand: &[u8]) -> bool {
    matches!(
        brand,
        b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"hevm" | b"hevs"
    )
}

/// Return `true` when an ISOBMFF `ftyp` header carries an AVIF- or ISO/IEC 23001-17
/// `unci`-routable brand (`avif`, `avis`, or `mif1`/`msf1`/`unif` without HEIC/HEVC-only brands).
pub fn is_avif_brand(head: &[u8]) -> bool {
    let Some((major, compat)) = ftyp_brand_slice(head) else {
        return false;
    };
    if major == b"avif" || major == b"avis" {
        return true;
    }
    if is_hevc_brand(major) {
        return false;
    }
    let mut has_avif = false;
    let mut has_unif = false;
    let mut has_heic = false;
    for brand in compat.as_chunks::<4>().0 {
        if brand == b"avif" || brand == b"avis" {
            has_avif = true;
        } else if brand == b"unif" {
            has_unif = true;
        } else if is_hevc_brand(brand) {
            has_heic = true;
        }
    }
    has_avif || (!has_heic && (matches!(major, b"mif1" | b"msf1" | b"unif") || has_unif))
}

/// Return `true` when an ISOBMFF `ftyp` header advertises an image-sequence brand (`avis`/`msf1`).
#[cfg(feature = "avif")]
pub(crate) fn has_avis_brand(head: &[u8]) -> bool {
    let Some((major, compat)) = ftyp_brand_slice(head) else {
        return false;
    };
    matches!(major, b"avis" | b"msf1")
        || compat
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| matches!(b, b"avis" | b"msf1"))
}

fn preflight_png(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    preflight_png_inner(
        src,
        is_complete,
        budget,
        #[cfg(feature = "png")]
        None,
    )
}

fn preflight_png_inner(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
    #[cfg(feature = "png")] mut hints: Option<&mut PngPreflightHints>,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let sig = cur.read_array::<8>()?;
    if sig != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err(ImgError::malformed("invalid PNG signature", Some(0)));
    }

    let ihdr_len = cur.read_u32_be()?;
    let ihdr_type = cur.read_array::<4>()?;
    if &ihdr_type != b"IHDR" || ihdr_len != 13 {
        return Err(ImgError::malformed(
            "PNG must start with 13-byte IHDR chunk",
            Some(8),
        ));
    }
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    let bit_depth = cur.read_u8()?;
    let color_type = cur.read_u8()?;
    let compression = cur.read_u8()?;
    let filter = cur.read_u8()?;
    let interlace = cur.read_u8()?;
    let _ihdr_crc = cur.read_u32_be()?;

    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(ImgError::malformed(
            "invalid PNG IHDR compression/filter/interlace method",
            Some(8),
        ));
    }

    let samples_per_pixel: u64 = match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) => 1,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => {
            return Err(ImgError::malformed(
                format!("invalid PNG color_type={color_type} bit_depth={bit_depth}"),
                Some(8),
            ));
        }
    };

    budget.check_dimensions(width, height)?;

    // Account for expanded RGBA/RGB/Gray decoded buffer and raw filtered scanlines.
    let decoded_channels: u64 = match color_type {
        0 => 1,
        2 => 3,
        3 => 4, // worst-case RGBA with tRNS
        4 => 2,
        6 => 4,
        _ => 4,
    };
    let sample_bytes: u64 = if bit_depth == 16 { 2 } else { 1 };
    let decoded_live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(decoded_channels))
        .and_then(|c| c.checked_mul(sample_bytes))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_decoded_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(decoded_live_bytes)?;

    let bits_per_pixel = samples_per_pixel
        .checked_mul(u64::from(bit_depth))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_bpp",
                Some(samples_per_pixel),
                Some(u64::from(bit_depth)),
            )
        })?;
    let raw_row_bits = u64::from(width)
        .checked_mul(bits_per_pixel)
        .ok_or_else(|| {
            ImgError::overflow("png_row_bits", Some(u64::from(width)), Some(bits_per_pixel))
        })?;
    let raw_row_bytes = raw_row_bits
        .div_ceil(8)
        .checked_add(1)
        .ok_or_else(|| ImgError::overflow("png_row_bytes", Some(raw_row_bits), Some(1)))?;
    let raw_uncompressed_bytes = raw_row_bytes
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_raw_bytes",
                Some(raw_row_bytes),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(raw_uncompressed_bytes)?;

    let mut chunk_steps: u64 = 1; // IHDR counted above
    let mut non_data_chunks: u32 = 0;

    let mut idat_bytes = 0u64;
    let mut fdat_bytes = 0u64;
    let mut metadata_bytes = 0u64;
    let mut declared_frames: Option<u32> = None;
    let mut fctl_frames = 0u32;
    let mut saw_iend = false;
    #[cfg(feature = "png")]
    let mut saw_idat = false;
    let mut orientation: Option<Orientation> = None;

    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let chunk_offset = cur.stream_offset();
        chunk_steps = chunk_steps.saturating_add(1);
        let chunk_len = cur.read_u32_be()?;
        let chunk_type = cur.read_array::<4>()?;
        let chunk_len_u64 = u64::from(chunk_len);
        budget.check_chunk_bytes(chunk_len_u64)?;

        let is_data_chunk = matches!(&chunk_type, b"IDAT" | b"fdAT") && chunk_len > 0;
        if !is_data_chunk {
            non_data_chunks = non_data_chunks.saturating_add(1);
            budget.check_ifd_entries(non_data_chunks)?;
        }

        let chunk_len_usize = usize::try_from(chunk_len)
            .map_err(|_| ImgError::overflow("png_chunk_len_usize", Some(chunk_len_u64), None))?;
        let payload_and_crc = chunk_len_usize
            .checked_add(4)
            .ok_or_else(|| ImgError::overflow("png_chunk_crc", Some(chunk_len_u64), Some(4)))?;
        if cur.remaining() < payload_and_crc {
            if !is_complete {
                break;
            }
            return Err(ImgError::malformed_bounds(
                "truncated PNG chunk payload",
                Some(chunk_offset),
                payload_and_crc as u64,
                cur.remaining() as u64,
            ));
        }

        #[cfg(feature = "png")]
        let payload_start = cur.stream_offset() as usize;
        let mut payload = cur.sub_cursor(chunk_len_usize)?;
        let _crc = cur.read_u32_be()?;

        match &chunk_type {
            b"IDAT" => {
                #[cfg(feature = "png")]
                {
                    saw_idat = true;
                }
                idat_bytes = idat_bytes.checked_add(chunk_len_u64).ok_or_else(|| {
                    ImgError::overflow("png_idat_bytes", Some(idat_bytes), Some(chunk_len_u64))
                })?;
            }
            b"fdAT" => {
                if chunk_len < 4 {
                    return Err(ImgError::malformed(
                        "APNG fdAT chunk shorter than 4-byte sequence number",
                        Some(chunk_offset),
                    ));
                }
                let data_bytes = chunk_len_u64 - 4;
                fdat_bytes = fdat_bytes.checked_add(data_bytes).ok_or_else(|| {
                    ImgError::overflow("png_fdat_bytes", Some(fdat_bytes), Some(data_bytes))
                })?;
            }
            b"acTL" => {
                if chunk_len != 8 {
                    return Err(ImgError::malformed(
                        "APNG acTL chunk must be 8 bytes",
                        Some(chunk_offset),
                    ));
                }
                let num_frames = payload.read_u32_be()?;
                let _num_plays = payload.read_u32_be()?;
                if num_frames == 0 {
                    return Err(ImgError::malformed(
                        "APNG acTL num_frames must be >= 1",
                        Some(chunk_offset),
                    ));
                }
                budget.check_frames(num_frames)?;
                declared_frames = Some(num_frames);
            }
            b"fcTL" => {
                if chunk_len != 26 {
                    return Err(ImgError::malformed(
                        "APNG fcTL chunk must be 26 bytes",
                        Some(chunk_offset),
                    ));
                }
                let _seq = payload.read_u32_be()?;
                let fw = payload.read_u32_be()?;
                let fh = payload.read_u32_be()?;
                let x_off = payload.read_u32_be()?;
                let y_off = payload.read_u32_be()?;
                let _delay_num = payload.read_u16_be()?;
                let _delay_den = payload.read_u16_be()?;
                let _dispose = payload.read_u8()?;
                let _blend = payload.read_u8()?;
                if fw == 0
                    || fh == 0
                    || x_off.checked_add(fw).is_none_or(|end_x| end_x > width)
                    || y_off.checked_add(fh).is_none_or(|end_y| end_y > height)
                {
                    return Err(ImgError::malformed(
                        "APNG fcTL frame rectangle out of canvas bounds",
                        Some(chunk_offset),
                    ));
                }
                fctl_frames = fctl_frames.saturating_add(1);
                budget.check_frames(fctl_frames)?;
            }
            b"IEND" => {
                if chunk_len != 0 {
                    return Err(ImgError::malformed(
                        "PNG IEND chunk must be empty",
                        Some(chunk_offset),
                    ));
                }
                saw_iend = true;
                break;
            }
            other => {
                if other == b"iCCP" {
                    #[cfg(feature = "png")]
                    let capture = if !saw_idat
                        && let Some(h) = hints.as_deref_mut()
                        && h.iccp_span.is_none()
                    {
                        h.iccp_span = Some((payload_start, payload_start + chunk_len_usize));
                        Some(&mut h.iccp_inflated)
                    } else {
                        None
                    };
                    validate_png_iccp_header(
                        &mut payload,
                        chunk_offset,
                        budget,
                        #[cfg(feature = "png")]
                        capture,
                    )?;
                }
                metadata_bytes = metadata_bytes.checked_add(chunk_len_u64).ok_or_else(|| {
                    ImgError::overflow(
                        "png_metadata_bytes",
                        Some(metadata_bytes),
                        Some(chunk_len_u64),
                    )
                })?;
                budget.check_metadata_bytes(metadata_bytes)?;
                if other == b"eXIf" {
                    #[cfg(feature = "png")]
                    if let Some(h) = hints.as_deref_mut() {
                        h.exif_span
                            .get_or_insert((payload_start, payload_start + chunk_len_usize));
                    }
                    if orientation.is_none() {
                        let exif_bytes = payload.peek_bytes(payload.remaining())?;
                        orientation =
                            crate::exif::parse_exif_orientation(exif_bytes, budget.max_ifd_entries);
                    }
                }
            }
        }
    }

    #[cfg(feature = "png")]
    if let Some(h) = hints {
        h.scanned = is_complete;
    }

    let frames = declared_frames.unwrap_or(0).max(fctl_frames).max(1);
    budget.check_frames(frames)?;
    let per_frame_live = decoded_live_bytes.max(raw_uncompressed_bytes);
    let total_live_bytes = if frames > 1 {
        per_frame_live
            .checked_mul(u64::from(frames))
            .ok_or_else(|| {
                ImgError::overflow(
                    "png_apng_live_bytes",
                    Some(per_frame_live),
                    Some(u64::from(frames)),
                )
            })?
    } else {
        per_frame_live
    };
    budget.check_alloc_bytes(total_live_bytes)?;

    if is_complete {
        if !saw_iend {
            return Err(ImgError::malformed(
                "truncated PNG missing IEND",
                Some(src.len() as u64),
            ));
        }
        if idat_bytes == 0 {
            return Err(ImgError::malformed("PNG missing IDAT payload", Some(8)));
        }
        // Enforce B1 high-ratio DEFLATE bomb guard separately on frame-0 IDAT and extra APNG fdAT frames
        // so a 100 B frame-0 IDAT bomb cannot be diluted by a large frame-1 fdAT payload.
        if raw_uncompressed_bytes > 64 * 1024 {
            budget.check_decompressed_ratio(idat_bytes, raw_uncompressed_bytes)?;
        }
        if fdat_bytes > 0 && frames > 1 {
            let remaining_raw = raw_uncompressed_bytes
                .checked_mul(u64::from(frames - 1))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "png_fdat_raw_bytes",
                        Some(raw_uncompressed_bytes),
                        Some(u64::from(frames - 1)),
                    )
                })?;
            if remaining_raw > 64 * 1024 {
                budget.check_decompressed_ratio(fdat_bytes, remaining_raw)?;
            }
        }
    }

    Ok(PreflightReport {
        container: ContainerKind::Png,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: total_live_bytes,
        frames,
        progressive_scans: 0,
        metadata_bytes,
        chunks_or_boxes_inspected: chunk_steps,
        orientation,
        has_gain_map: false,
    })
}

fn validate_png_iccp_header(
    payload: &mut SafeCursor<'_>,
    chunk_offset: u64,
    budget: &ResourceBudget,
    #[cfg(feature = "png")] capture: Option<&mut Option<Vec<u8>>>,
) -> ImgResult<()> {
    // PNG iCCP: 1..=79 byte Latin-1 profile name + NUL + 1-byte compression method (0 = zlib) + stream.
    let mut name_len = 0usize;
    let mut found_nul = false;
    for _ in 0..80 {
        if payload.is_empty() {
            break;
        }
        let b = payload.read_u8()?;
        if b == 0 {
            found_nul = true;
            break;
        }
        name_len += 1;
    }
    if !found_nul || name_len == 0 || payload.is_empty() {
        return Err(ImgError::malformed(
            "invalid PNG iCCP profile name or missing compression method",
            Some(chunk_offset),
        ));
    }
    let compression = payload.read_u8()?;
    if compression != 0 {
        return Err(ImgError::malformed(
            format!("unsupported PNG iCCP compression method {compression}"),
            Some(chunk_offset),
        ));
    }
    let zslice = payload.remaining_slice();
    #[cfg(feature = "png")]
    if !zslice.is_empty() {
        // ICC.1 / ISO 15076-1 headers are 128 bytes; shorter test payloads are not ICC headers.
        fn pump_iccp(
            dec: &mut libimg_io::deflate::Decompressor,
            zslice: &[u8],
            in_pos: &mut usize,
            out: &mut [u8],
            out_len: &mut usize,
        ) -> bool {
            while *out_len < out.len() && !dec.is_done() {
                match dec.read(&zslice[*in_pos..], out, *out_len, false) {
                    Ok((0, 0)) => break,
                    Err(_) => return false,
                    Ok((consumed, produced)) => {
                        *in_pos += consumed;
                        *out_len += produced;
                    }
                }
            }
            true
        }
        let mut dec = libimg_io::deflate::Decompressor::new_zlib();
        let mut hdr = [0u8; 128];
        let mut in_pos = 0usize;
        let mut read_len = 0usize;
        let stream_ok = pump_iccp(&mut dec, zslice, &mut in_pos, &mut hdr, &mut read_len);
        if read_len > 0 {
            budget.check_metadata_bytes(read_len as u64)?;
        }
        let declared_icc_bytes = if read_len >= 128 {
            let declared = u64::from(u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
            budget.check_metadata_bytes(declared)?;
            Some(declared)
        } else {
            None
        };
        if stream_ok
            && budget.max_metadata_bytes > 0
            && let Some(slot) = capture
        {
            let max_meta = budget.max_metadata_bytes.min(budget.max_live_bytes);
            if dec.is_done() {
                if (read_len as u64) <= max_meta {
                    *slot = Some(hdr[..read_len].to_vec());
                }
            } else if let Some(declared) = declared_icc_bytes
                && declared >= read_len as u64
                && declared <= max_meta.min(MAX_EAGER_ICCP_BYTES)
            {
                // `+ 1` lets the loop detect under-declared streams exceeding `declared`
                // while keeping eager inflation capped at `<= max_meta + 1`.
                let cap = (declared as usize) + 1;
                let mut out = vec![0u8; cap];
                out[..read_len].copy_from_slice(&hdr[..read_len]);
                let mut out_len = read_len;
                let tail_ok = pump_iccp(&mut dec, zslice, &mut in_pos, &mut out, &mut out_len);
                if tail_ok && dec.is_done() && (out_len as u64) <= max_meta {
                    out.truncate(out_len);
                    *slot = Some(out);
                }
            }
        }
    }
    #[cfg(not(feature = "png"))]
    let _ = (zslice, budget);
    Ok(())
}

/// Return the index of the first `0xFF` byte in `bytes` using 16-byte SWAR (two `u64` lanes).
#[inline]
fn find_byte_ff(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let (chunks, tail) = bytes.as_chunks::<16>();
    for (i, chunk) in chunks.iter().enumerate() {
        let w0 = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let w1 = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        // `(!w).wrapping_sub(LO) & w & HI` sets bit 7 of the lowest `0xFF` byte and is zero when
        // no byte is `0xFF`; `trailing_zeros() >> 3` returns its index on little-endian words.
        let m0 = (!w0).wrapping_sub(LO) & w0 & HI;
        let m1 = (!w1).wrapping_sub(LO) & w1 & HI;
        if (m0 | m1) != 0 {
            let off = if m0 != 0 {
                (m0.trailing_zeros() >> 3) as usize
            } else {
                8 + (m1.trailing_zeros() >> 3) as usize
            };
            return Some(i * 16 + off);
        }
    }
    let base = chunks.len() * 16;
    tail.iter().position(|&b| b == 0xFF).map(|rel| base + rel)
}

/// Scan a JPEG byte-stuffed entropy slice for the next non-stuffed (`0x00`), non-RST
/// (`0xD0..=0xD7`) marker prefix.
///
/// Returns `Some((ff_pos, true))` when a marker byte follows the `0xFF` fill run starting at
/// `ff_pos`, `Some((ff_pos, false))` when a trailing run of `0xFF` bytes reaches EOF, or `None`
/// if no marker prefix remains.
pub(crate) fn skip_jpeg_entropy_to_marker(rem: &[u8]) -> Option<(usize, bool)> {
    let mut idx = 0usize;
    while idx < rem.len() {
        let rel = find_byte_ff(&rem[idx..])?;
        let ff_pos = idx + rel;
        let mut after = ff_pos + 1;
        while after < rem.len() && rem[after] == 0xFF {
            after += 1;
        }
        if after >= rem.len() {
            return Some((ff_pos, false));
        }
        let next_byte = rem[after];
        if next_byte == 0x00 || (0xD0..=0xD7).contains(&next_byte) {
            idx = after + 1;
            continue;
        }
        return Some((ff_pos, true));
    }
    None
}

fn preflight_jpeg(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
    #[cfg(feature = "jpeg")] mut hints: Option<&mut JpegPreflightHints>,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    if cur.read_u8()? != 0xFF || cur.read_u8()? != 0xD8 {
        return Err(ImgError::malformed("invalid JPEG SOI marker", Some(0)));
    }

    let mut marker_steps: u64 = 0;
    let mut non_rst_markers: u32 = 0;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut components: Option<u8> = None;
    let mut max_v_samp: u32 = 1;
    let mut is_progressive = false;
    let mut scans = 0u32;
    let mut metadata_bytes = 0u64;
    let mut saw_eoi = false;
    let mut orientation: Option<Orientation> = None;
    let mut has_gain_map = false;
    let mut mpf_span: Option<(usize, usize)> = None;

    while !cur.is_empty() {
        let marker_offset = cur.stream_offset();
        // Skip 0xFF marker fill bytes safely, bounded by remaining slice length.
        let mut b = cur.read_u8()?;
        if b != 0xFF {
            return Err(ImgError::malformed(
                format!("expected JPEG marker 0xFF, got 0x{b:02X}"),
                Some(marker_offset),
            ));
        }
        while b == 0xFF {
            if cur.is_empty() {
                if !is_complete {
                    break;
                }
                return Err(ImgError::malformed(
                    "truncated JPEG marker stream",
                    Some(cur.stream_offset()),
                ));
            }
            b = cur.read_u8()?;
        }
        if b == 0xFF {
            break;
        }

        let marker = b;
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8 {
            continue;
        }
        if marker == 0xD9 {
            saw_eoi = true;
            break;
        }

        marker_steps = marker_steps.saturating_add(1);
        non_rst_markers = non_rst_markers.saturating_add(1);
        budget.check_ifd_entries(non_rst_markers)?;
        if !is_complete && cur.remaining() < 2 {
            break;
        }
        let seg_len = cur.read_u16_be()?;
        if seg_len < 2 {
            return Err(ImgError::malformed_bounds(
                "JPEG marker segment length < 2",
                Some(marker_offset),
                2,
                u64::from(seg_len),
            ));
        }
        let payload_len = usize::from(seg_len - 2);
        if !is_complete && cur.remaining() < payload_len {
            break;
        }
        let mut seg = cur.sub_cursor(payload_len)?;

        // SOF0..=SOF15 excluding DHT(0xC4), JPG(0xC8), DAC(0xCC)
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            if payload_len < 6 {
                return Err(ImgError::malformed(
                    "truncated JPEG SOF segment",
                    Some(marker_offset),
                ));
            }
            let precision = seg.read_u8()?;
            if !matches!(precision, 8 | 12 | 16) {
                return Err(ImgError::malformed(
                    format!("unsupported JPEG SOF precision {precision}"),
                    Some(marker_offset),
                ));
            }
            let h = u32::from(seg.read_u16_be()?);
            let w = u32::from(seg.read_u16_be()?);
            let comps = seg.read_u8()?;
            if comps == 0 || comps > 4 {
                return Err(ImgError::malformed(
                    format!("invalid JPEG component count {comps}"),
                    Some(marker_offset),
                ));
            }
            let expected_len = 6usize + 3usize * usize::from(comps);
            if payload_len != expected_len {
                return Err(ImgError::malformed_bounds(
                    "JPEG SOF payload length mismatch",
                    Some(marker_offset),
                    expected_len as u64,
                    payload_len as u64,
                ));
            }
            let mut hv_sum = 0u16;
            let mut sof_max_v = 1u32;
            for _ in 0..comps {
                let _cid = seg.read_u8()?;
                let hv = seg.read_u8()?;
                let h_samp = hv >> 4;
                let v_samp = hv & 0x0F;
                if !(1..=4).contains(&h_samp) || !(1..=4).contains(&v_samp) {
                    return Err(ImgError::malformed(
                        "invalid JPEG component sampling factor",
                        Some(marker_offset),
                    ));
                }
                hv_sum = hv_sum.saturating_add(u16::from(h_samp) * u16::from(v_samp));
                sof_max_v = sof_max_v.max(u32::from(v_samp));
                let _qt = seg.read_u8()?;
            }
            if comps > 1 && hv_sum > 10 {
                return Err(ImgError::malformed(
                    format!("JPEG MCU sampling factor sum {hv_sum} exceeds ITU-T T.81 limit 10"),
                    Some(marker_offset),
                ));
            }
            budget.check_dimensions(w, h)?;
            is_progressive = matches!(marker, 0xC2 | 0xC6 | 0xCA | 0xCE);
            width = Some(w);
            height = Some(h);
            components = Some(comps);
            max_v_samp = sof_max_v;
        } else if marker == 0xDD {
            if payload_len != 2 {
                return Err(ImgError::malformed(
                    "JPEG DRI marker segment must have length 4",
                    Some(marker_offset),
                ));
            }
            let _dri = seg.read_u16_be()?;
        } else if (0xE0..=0xEF).contains(&marker) || marker == 0xFE {
            metadata_bytes = metadata_bytes
                .checked_add(payload_len as u64)
                .ok_or_else(|| {
                    ImgError::overflow(
                        "jpeg_metadata_bytes",
                        Some(metadata_bytes),
                        Some(payload_len as u64),
                    )
                })?;
            budget.check_metadata_bytes(metadata_bytes)?;
            if marker == 0xE1 {
                let bytes = seg.peek_bytes(payload_len)?;
                if let Some(exif) = bytes.strip_prefix(crate::exif::JPEG_EXIF_PREFIX) {
                    #[cfg(feature = "jpeg")]
                    if let Some(h) = hints.as_deref_mut() {
                        let start =
                            seg.stream_offset() as usize + crate::exif::JPEG_EXIF_PREFIX.len();
                        h.exif_span.get_or_insert((start, start + exif.len()));
                    }
                    if orientation.is_none() {
                        orientation =
                            crate::exif::parse_exif_orientation(exif, budget.max_ifd_entries);
                    }
                } else if let Some(xmp) = bytes.strip_prefix(crate::gainmap::JPEG_XMP_PREFIX) {
                    #[cfg(feature = "jpeg")]
                    let need_xmp_hint = hints
                        .as_ref()
                        .is_some_and(|h| h.gain_map_xmp_span.is_none());
                    #[cfg(not(feature = "jpeg"))]
                    let need_xmp_hint = false;
                    if (!has_gain_map || need_xmp_hint)
                        && crate::gainmap::xmp_indicates_gain_map(xmp)
                    {
                        has_gain_map = true;
                        #[cfg(feature = "jpeg")]
                        if let Some(h) = hints.as_deref_mut() {
                            let start = seg.stream_offset() as usize
                                + crate::gainmap::JPEG_XMP_PREFIX.len();
                            h.gain_map_xmp_span
                                .get_or_insert((start, start + xmp.len()));
                        }
                    }
                }
            } else if marker == 0xE2 {
                let bytes = seg.peek_bytes(payload_len)?;
                if let Some(iso) = bytes.strip_prefix(crate::gainmap::ISO_21496_1_URN) {
                    has_gain_map = true;
                    #[cfg(feature = "jpeg")]
                    if let Some(h) = hints.as_deref_mut() {
                        let start =
                            seg.stream_offset() as usize + crate::gainmap::ISO_21496_1_URN.len();
                        h.iso_21496_span.get_or_insert((start, start + iso.len()));
                    }
                    #[cfg(not(feature = "jpeg"))]
                    let _ = iso;
                } else if mpf_span.is_none() && bytes.starts_with(crate::gainmap::JPEG_MPF_PREFIX) {
                    let start = seg.stream_offset() as usize;
                    mpf_span = Some((start, start + payload_len));
                }
            }
        } else if marker == 0xDA {
            // SOS: validate scan count against max_scans (B3).
            if payload_len < 4 {
                return Err(ImgError::malformed(
                    "truncated JPEG SOS header",
                    Some(marker_offset),
                ));
            }
            let ns = seg.read_u8()?;
            let expected_sos = 1usize + 2usize * usize::from(ns) + 3usize;
            if ns == 0 || payload_len != expected_sos || components.is_some_and(|c| ns > c) {
                return Err(ImgError::malformed(
                    "invalid JPEG SOS component count/length",
                    Some(marker_offset),
                ));
            }
            scans = scans.saturating_add(1);
            budget.check_scans(scans)?;

            // Advance through byte-stuffed entropy stream until next non-stuffed, non-RST marker.
            // A trailing 0xFF run at EOF also leaves the cursor at `ff_pos` so the outer loop
            // reports truncation (when `is_complete`) or exits cleanly (on a prefix).
            if let Some((ff_pos, _has_marker)) = skip_jpeg_entropy_to_marker(cur.remaining_slice())
            {
                cur.skip(ff_pos)?;
            } else if !is_complete {
                break;
            } else {
                return Err(ImgError::malformed(
                    "truncated JPEG entropy scan missing EOI",
                    Some(src.len() as u64),
                ));
            }
        }
    }

    if !is_complete && (width.is_none() || height.is_none() || components.is_none()) {
        return Ok(PreflightReport {
            container: ContainerKind::Jpeg,
            width,
            height,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: scans,
            metadata_bytes,
            chunks_or_boxes_inspected: marker_steps,
            orientation,
            has_gain_map,
        });
    }

    let (Some(w), Some(h), Some(comps)) = (width, height, components) else {
        return Err(ImgError::malformed(
            "JPEG missing SOF header",
            Some(src.len() as u64),
        ));
    };
    if is_complete && (scans == 0 || !saw_eoi) {
        return Err(ImgError::malformed(
            "truncated JPEG missing SOS or EOI",
            Some(src.len() as u64),
        ));
    }

    let out_comps = if comps == 1 { 1u64 } else { 3u64 };
    let mut estimated_live = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(out_comps))
        .ok_or_else(|| {
            ImgError::overflow("jpeg_output_bytes", Some(u64::from(w)), Some(u64::from(h)))
        })?;

    let padded_w = u64::from(w.div_ceil(8))
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("jpeg_mcu_w", Some(u64::from(w)), Some(8)))?;
    let padded_h = u64::from(h.div_ceil(8))
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("jpeg_mcu_h", Some(u64::from(h)), Some(8)))?;
    // Account for MCU IDCT strip + YCbCr/chroma-upsample scratch per row strip.
    let mcu_strip_h = u64::from(max_v_samp).saturating_mul(8);
    let mcu_scratch_bytes = padded_w
        .checked_mul(mcu_strip_h)
        .and_then(|px| px.checked_mul(u64::from(comps).saturating_mul(2).saturating_add(out_comps)))
        .ok_or_else(|| ImgError::overflow("jpeg_mcu_scratch", Some(padded_w), Some(mcu_strip_h)))?;
    estimated_live = estimated_live
        .checked_add(mcu_scratch_bytes)
        .ok_or_else(|| {
            ImgError::overflow(
                "jpeg_live_plus_mcu",
                Some(estimated_live),
                Some(mcu_scratch_bytes),
            )
        })?;

    if is_progressive {
        let jcoef_bytes = padded_w
            .checked_mul(padded_h)
            .and_then(|px| px.checked_mul(u64::from(comps)))
            .and_then(|s| s.checked_mul(2))
            .ok_or_else(|| {
                ImgError::overflow("jpeg_jcoef_bytes", Some(padded_w), Some(padded_h))
            })?;
        estimated_live = estimated_live.checked_add(jcoef_bytes).ok_or_else(|| {
            ImgError::overflow(
                "jpeg_total_live_bytes",
                Some(estimated_live),
                Some(jcoef_bytes),
            )
        })?;
    }
    budget.check_alloc_bytes(estimated_live)?;

    if !has_gain_map
        && saw_eoi
        && let Some((mpf_start, mpf_end)) = mpf_span
        && let Ok(entries) = crate::gainmap::parse_mpf_entries(
            &src[mpf_start..mpf_end],
            mpf_start as u64,
            budget.max_ifd_entries,
        )
    {
        has_gain_map =
            crate::gainmap::find_mpf_gain_map_secondary(src, cur.stream_offset(), &entries, budget)
                .signaled
                .is_some();
    }

    #[cfg(feature = "jpeg")]
    if is_complete
        && saw_eoi
        && let Some(h) = hints
    {
        h.mpf_span = mpf_span;
        h.eoi_end = cur.stream_offset() as usize;
        h.scanned = true;
    }

    Ok(PreflightReport {
        container: ContainerKind::Jpeg,
        width: Some(w),
        height: Some(h),
        estimated_live_bytes: estimated_live,
        frames: 1,
        progressive_scans: scans,
        metadata_bytes,
        chunks_or_boxes_inspected: marker_steps,
        orientation,
        has_gain_map,
    })
}

fn preflight_tiff(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let endian = cur.read_array::<2>()?;
    let big_endian = match &endian {
        b"II" => false,
        b"MM" => true,
        _ => return Err(ImgError::malformed("invalid TIFF byte order", Some(0))),
    };

    let version = tiff_read_u16(&mut cur, big_endian)?;
    let is_bigtiff = match version {
        42 => false,
        43 => true,
        _ => {
            return Err(ImgError::malformed(
                format!("unsupported TIFF version {version}"),
                Some(2),
            ));
        }
    };

    let first_ifd = if is_bigtiff {
        let offset_size = tiff_read_u16(&mut cur, big_endian)?;
        let reserved = tiff_read_u16(&mut cur, big_endian)?;
        if offset_size != 8 || reserved != 0 {
            return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
        }
        tiff_read_u64(&mut cur, big_endian)?
    } else {
        u64::from(tiff_read_u32(&mut cur, big_endian)?)
    };
    if first_ifd == 0 {
        return Err(ImgError::malformed(
            "TIFF has null root IFD offset",
            Some(4),
        ));
    }
    if !is_complete && first_ifd >= src.len() as u64 {
        return Ok(PreflightReport {
            container: ContainerKind::Tiff,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 0,
            orientation: None,
            has_gain_map: false,
        });
    }

    let mut state = TiffScanState {
        src,
        is_complete,
        budget,
        big_endian,
        is_bigtiff,
        guard: CycleGuard::from_budget(budget),
        total_entries: 0,
        best_w: None,
        best_h: None,
        best_live: 0,
        metadata_bytes: 0,
        frames: 0,
    };

    scan_tiff_ifd_chain(&mut state, first_ifd, false)?;

    let orientation = crate::exif::parse_exif_orientation(src, budget.max_ifd_entries);

    Ok(PreflightReport {
        container: ContainerKind::Tiff,
        width: state.best_w,
        height: state.best_h,
        estimated_live_bytes: state.best_live,
        frames: state.frames.max(1),
        progressive_scans: 0,
        metadata_bytes: state.metadata_bytes,
        chunks_or_boxes_inspected: state.guard.steps(),
        orientation,
        has_gain_map: false,
    })
}

struct TiffScanState<'a> {
    src: &'a [u8],
    is_complete: bool,
    budget: &'a ResourceBudget,
    big_endian: bool,
    is_bigtiff: bool,
    guard: CycleGuard,
    total_entries: u32,
    best_w: Option<u32>,
    best_h: Option<u32>,
    best_live: u64,
    metadata_bytes: u64,
    frames: u32,
}

fn tiff_read_u16(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u16> {
    if big_endian {
        cur.read_u16_be()
    } else {
        cur.read_u16_le()
    }
}

fn tiff_read_u32(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u32> {
    if big_endian {
        cur.read_u32_be()
    } else {
        cur.read_u32_le()
    }
}

fn tiff_read_u64(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u64> {
    if big_endian {
        cur.read_u64_be()
    } else {
        cur.read_u64_le()
    }
}

fn scan_tiff_ifd_chain(
    state: &mut TiffScanState<'_>,
    mut ifd_offset: u64,
    is_sub_ifd: bool,
) -> ImgResult<()> {
    let mut cur = SafeCursor::new(state.src);
    while ifd_offset != 0 {
        if !state.is_complete && ifd_offset >= state.src.len() as u64 {
            break;
        }
        if is_sub_ifd {
            state.guard.enter(ifd_offset)?;
        } else {
            state.guard.visit_offset(ifd_offset)?;
        }

        let res = scan_single_tiff_ifd(state, &mut cur, ifd_offset, is_sub_ifd);
        if is_sub_ifd {
            state.guard.leave();
        }
        ifd_offset = res?;
    }
    Ok(())
}

#[inline]
pub(crate) fn tiff_field_type_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => 1,
    }
}

#[inline]
pub(crate) fn tiff_is_strip_or_tile_array(tag: u16) -> bool {
    matches!(tag, 273 | 279 | 324 | 325)
}

#[inline]
pub(crate) fn tiff_is_subifd_ptr(tag: u16) -> bool {
    matches!(tag, 330 | 34665 | 34853 | 40965)
}

fn scan_single_tiff_ifd(
    state: &mut TiffScanState<'_>,
    cur: &mut SafeCursor<'_>,
    ifd_offset: u64,
    is_sub_ifd: bool,
) -> ImgResult<u64> {
    let off_usize = usize::try_from(ifd_offset)
        .map_err(|_| ImgError::overflow("tiff_ifd_offset", Some(ifd_offset), None))?;
    cur.seek(off_usize)?;

    let count_width = if state.is_bigtiff { 8usize } else { 2usize };
    if !state.is_complete && cur.remaining() < count_width {
        return Ok(0);
    }

    let entry_count = if state.is_bigtiff {
        let cnt = tiff_read_u64(cur, state.big_endian)?;
        u32::try_from(cnt).map_err(|_| {
            ImgError::budget_exceeded_at(
                BudgetKind::IfdEntries,
                u64::from(state.budget.max_ifd_entries),
                cnt,
                ifd_offset,
                "BigTIFF IFD entry count overflow",
            )
        })?
    } else {
        u32::from(tiff_read_u16(cur, state.big_endian)?)
    };

    state.total_entries = state
        .total_entries
        .checked_add(entry_count)
        .ok_or_else(|| {
            ImgError::overflow(
                "tiff_total_ifd_entries",
                Some(u64::from(state.total_entries)),
                Some(u64::from(entry_count)),
            )
        })?;
    state.budget.check_ifd_entries(state.total_entries)?;

    if !is_sub_ifd {
        state.frames = state.frames.saturating_add(1);
        state.budget.check_frames(state.frames)?;
    }

    let entry_wire_bytes = if state.is_bigtiff { 20usize } else { 12usize };
    let mut cur_w: Option<u32> = None;
    let mut cur_h: Option<u32> = None;
    let mut spp: u32 = 1;
    let mut bps: u32 = 8;
    let mut sub_ifds: Vec<u64> = Vec::new();

    for _ in 0..entry_count {
        if !state.is_complete && cur.remaining() < entry_wire_bytes {
            break;
        }
        let entry_off = cur.stream_offset();
        let tag = tiff_read_u16(cur, state.big_endian)?;
        let field_type = tiff_read_u16(cur, state.big_endian)?;
        let count = if state.is_bigtiff {
            tiff_read_u64(cur, state.big_endian)?
        } else {
            u64::from(tiff_read_u32(cur, state.big_endian)?)
        };
        let inline_cap: u64 = if state.is_bigtiff { 8 } else { 4 };
        let raw_val_bytes = if state.is_bigtiff {
            cur.read_array::<8>()?.to_vec()
        } else {
            cur.read_array::<4>()?.to_vec()
        };

        let type_size = tiff_field_type_size(field_type);
        let payload_bytes = count.checked_mul(type_size).ok_or_else(|| {
            ImgError::overflow("tiff_tag_payload_bytes", Some(count), Some(type_size))
        })?;

        let read_offset_u64 = || -> u64 {
            match (state.big_endian, state.is_bigtiff) {
                (true, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_be_bytes(arr)
                }
                (false, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_le_bytes(arr)
                }
                (true, false) => u64::from(u32::from_be_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
                (false, false) => u64::from(u32::from_le_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
            }
        };
        let read_inline_u64 = || -> u64 {
            match (field_type, state.big_endian, state.is_bigtiff) {
                (1 | 6, _, _) => u64::from(raw_val_bytes[0]),
                (3 | 8, true, _) => {
                    u64::from(u16::from_be_bytes([raw_val_bytes[0], raw_val_bytes[1]]))
                }
                (3 | 8, false, _) => {
                    u64::from(u16::from_le_bytes([raw_val_bytes[0], raw_val_bytes[1]]))
                }
                (16..=18, true, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_be_bytes(arr)
                }
                (16..=18, false, true) => {
                    let arr: [u8; 8] = raw_val_bytes[..8].try_into().unwrap_or([0; 8]);
                    u64::from_le_bytes(arr)
                }
                (_, true, _) => u64::from(u32::from_be_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
                (_, false, _) => u64::from(u32::from_le_bytes([
                    raw_val_bytes[0],
                    raw_val_bytes[1],
                    raw_val_bytes[2],
                    raw_val_bytes[3],
                ])),
            }
        };
        let read_dim_u32 = |kind: BudgetKind, limit: u32| -> ImgResult<u32> {
            let v = read_inline_u64();
            u32::try_from(v).map_err(|_| {
                ImgError::budget_exceeded_at(
                    kind,
                    u64::from(limit),
                    v,
                    entry_off,
                    "TIFF dimension exceeds u32",
                )
            })
        };

        let tiff_header_bytes: u64 = if state.is_bigtiff { 16 } else { 8 };
        let is_strip_or_tile_array = tiff_is_strip_or_tile_array(tag);
        let is_subifd_ptr = tiff_is_subifd_ptr(tag);

        if is_strip_or_tile_array {
            state.budget.check_tile_count(count)?;
        }

        let mut out_of_line_in_window = true;
        if payload_bytes > inline_cap {
            let data_off = read_offset_u64();
            if data_off < tiff_header_bytes {
                return Err(ImgError::malformed_bounds(
                    format!("TIFF tag {tag} out-of-line offset overlaps TIFF header"),
                    Some(entry_off),
                    tiff_header_bytes,
                    data_off,
                ));
            }
            let end = data_off.checked_add(payload_bytes).ok_or_else(|| {
                ImgError::overflow("tiff_tag_offset_end", Some(data_off), Some(payload_bytes))
            })?;
            if end > state.src.len() as u64 {
                if !state.is_complete {
                    out_of_line_in_window = false;
                } else {
                    return Err(ImgError::malformed_bounds(
                        format!("TIFF tag {tag} payload exceeds file bounds"),
                        Some(entry_off),
                        state.src.len() as u64,
                        end,
                    ));
                }
            }
            if !is_strip_or_tile_array && !is_subifd_ptr {
                state.budget.check_metadata_bytes(payload_bytes)?;
                state.metadata_bytes =
                    state
                        .metadata_bytes
                        .checked_add(payload_bytes)
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "tiff_metadata_bytes",
                                Some(state.metadata_bytes),
                                Some(payload_bytes),
                            )
                        })?;
                state.budget.check_metadata_bytes(state.metadata_bytes)?;
            }
        }

        match tag {
            256 => cur_w = Some(read_dim_u32(BudgetKind::Width, state.budget.max_width)?),
            257 => cur_h = Some(read_dim_u32(BudgetKind::Height, state.budget.max_height)?),
            258 => {
                if count == 1 {
                    bps = read_inline_u64().clamp(1, 64) as u32;
                } else if payload_bytes <= inline_cap {
                    let elems = count.min(inline_cap / type_size.max(1));
                    let mut max_bps = 1u32;
                    for i in 0..elems as usize {
                        let v = if type_size == 2 {
                            let off = i * 2;
                            if state.big_endian {
                                u32::from(u16::from_be_bytes([
                                    raw_val_bytes[off],
                                    raw_val_bytes[off + 1],
                                ]))
                            } else {
                                u32::from(u16::from_le_bytes([
                                    raw_val_bytes[off],
                                    raw_val_bytes[off + 1],
                                ]))
                            }
                        } else {
                            u32::from(raw_val_bytes[i])
                        };
                        max_bps = max_bps.max(v.clamp(1, 64));
                    }
                    bps = max_bps;
                } else if out_of_line_in_window && count <= 64 {
                    let off = usize::try_from(read_offset_u64())
                        .map_err(|_| ImgError::overflow("tiff_bps_table", None, None))?;
                    let mut bps_cur = SafeCursor::new(state.src);
                    bps_cur.seek(off)?;
                    let mut max_bps = 1u32;
                    for _ in 0..count {
                        let v = if type_size == 2 {
                            u32::from(tiff_read_u16(&mut bps_cur, state.big_endian)?)
                        } else {
                            u32::from(bps_cur.read_u8()?)
                        };
                        max_bps = max_bps.max(v.clamp(1, 64));
                    }
                    bps = max_bps;
                }
            }
            277 => spp = read_inline_u64().clamp(1, 64) as u32,
            330 | 34665 | 34853 | 40965 if count > 0 => {
                if !matches!(field_type, 4 | 13 | 16 | 18) {
                    return Err(ImgError::malformed(
                        "invalid TIFF SubIFD pointer field type",
                        Some(entry_off),
                    ));
                }
                let check_sub_off = |sub_off: u64| -> ImgResult<()> {
                    if sub_off < tiff_header_bytes {
                        return Err(ImgError::malformed_bounds(
                            "TIFF SubIFD offset overlaps TIFF header",
                            Some(entry_off),
                            tiff_header_bytes,
                            sub_off,
                        ));
                    }
                    Ok(())
                };
                if payload_bytes <= inline_cap {
                    let mut sub_cur = SafeCursor::new(&raw_val_bytes[..payload_bytes as usize]);
                    for _ in 0..count {
                        let sub_off = if type_size == 8 {
                            tiff_read_u64(&mut sub_cur, state.big_endian)?
                        } else {
                            u64::from(tiff_read_u32(&mut sub_cur, state.big_endian)?)
                        };
                        if sub_off != 0 {
                            check_sub_off(sub_off)?;
                            let projected = state
                                .total_entries
                                .saturating_add(u32::try_from(sub_ifds.len()).unwrap_or(u32::MAX))
                                .saturating_add(1);
                            state.budget.check_ifd_entries(projected)?;
                            sub_ifds.push(sub_off);
                        }
                    }
                } else {
                    let projected = u64::from(state.total_entries)
                        .saturating_add(sub_ifds.len() as u64)
                        .saturating_add(count);
                    if count > u64::from(state.budget.max_ifd_entries)
                        || projected > u64::from(state.budget.max_ifd_entries)
                    {
                        return Err(ImgError::budget_exceeded_at(
                            BudgetKind::IfdEntries,
                            u64::from(state.budget.max_ifd_entries),
                            projected.max(count),
                            entry_off,
                            "too many SubIFD offsets",
                        ));
                    }
                    if out_of_line_in_window {
                        let off = usize::try_from(read_offset_u64())
                            .map_err(|_| ImgError::overflow("tiff_subifd_table", None, None))?;
                        let mut sub_cur = SafeCursor::new(state.src);
                        sub_cur.seek(off)?;
                        for _ in 0..count {
                            let sub_off = if type_size == 8 {
                                tiff_read_u64(&mut sub_cur, state.big_endian)?
                            } else {
                                u64::from(tiff_read_u32(&mut sub_cur, state.big_endian)?)
                            };
                            if sub_off != 0 {
                                check_sub_off(sub_off)?;
                                sub_ifds.push(sub_off);
                            }
                        }
                    }
                }
            }
            51008 | 51009 | 51022 => {
                if payload_bytes < 4 {
                    return Err(ImgError::malformed_bounds(
                        "DNG OpcodeList tag shorter than 4-byte opcode_count header",
                        Some(entry_off),
                        4,
                        payload_bytes,
                    ));
                }
                let count_and_off = if payload_bytes <= inline_cap {
                    Some((
                        u32::from_be_bytes([
                            raw_val_bytes[0],
                            raw_val_bytes[1],
                            raw_val_bytes[2],
                            raw_val_bytes[3],
                        ]),
                        entry_off,
                    ))
                } else if out_of_line_in_window {
                    let off = usize::try_from(read_offset_u64())
                        .map_err(|_| ImgError::overflow("dng_opcode_offset", None, None))?;
                    let mut op_cur = SafeCursor::new(state.src);
                    op_cur.seek(off)?;
                    Some((op_cur.read_u32_be()?, off as u64))
                } else {
                    None
                };
                if let Some((opcode_count, err_off)) = count_and_off {
                    let min_needed = u64::from(opcode_count)
                        .checked_mul(16)
                        .and_then(|v| v.checked_add(4))
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "dng_opcode_count",
                                Some(u64::from(opcode_count)),
                                Some(16),
                            )
                        })?;
                    if min_needed > payload_bytes {
                        return Err(ImgError::malformed_bounds(
                            "DNG OpcodeList opcode_count exceeds tag payload size",
                            Some(err_off),
                            payload_bytes,
                            min_needed,
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    if let (Some(w), Some(h)) = (cur_w, cur_h) {
        state.budget.check_dimensions(w, h)?;
        let sample_bytes = u64::from(bps).div_ceil(8);
        let live = u64::from(w)
            .checked_mul(u64::from(h))
            .and_then(|px| px.checked_mul(u64::from(spp)))
            .and_then(|c| c.checked_mul(sample_bytes))
            .ok_or_else(|| {
                ImgError::overflow("tiff_live_bytes", Some(u64::from(w)), Some(u64::from(h)))
            })?;
        state.budget.check_alloc_bytes(live)?;
        if state.best_w.is_none() || live > state.best_live {
            state.best_w = Some(w);
            state.best_h = Some(h);
            state.best_live = live;
        }
    }

    let next_ifd_width = if state.is_bigtiff { 8usize } else { 4usize };
    let next_ifd = if !state.is_complete && cur.remaining() < next_ifd_width {
        0
    } else if state.is_bigtiff {
        tiff_read_u64(cur, state.big_endian)?
    } else {
        u64::from(tiff_read_u32(cur, state.big_endian)?)
    };

    for sub_off in sub_ifds {
        scan_tiff_ifd_chain(state, sub_off, true)?;
    }

    Ok(next_ifd)
}

fn preflight_gif(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let sig = cur.read_array::<6>()?;
    if &sig != b"GIF87a" && &sig != b"GIF89a" {
        return Err(ImgError::malformed("invalid GIF signature", Some(0)));
    }
    let width = u32::from(cur.read_u16_le()?);
    let height = u32::from(cur.read_u16_le()?);
    let packed = cur.read_u8()?;
    let _bg = cur.read_u8()?;
    let _aspect = cur.read_u8()?;

    budget.check_dimensions(width, height)?;
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            ImgError::overflow(
                "gif_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        cur.skip(gct_entries * 3)?;
    }

    let mut gif_steps: u64 = 0;
    let mut non_subblock_blocks: u32 = 0;
    let mut frames = 0u32;
    let mut saw_trailer = false;

    let max_gif_blocks = budget
        .max_ifd_entries
        .max(budget.max_frames.saturating_mul(2));
    while !cur.is_empty() {
        let off = cur.stream_offset();
        gif_steps = gif_steps.saturating_add(1);
        non_subblock_blocks = non_subblock_blocks.saturating_add(1);
        if non_subblock_blocks > max_gif_blocks {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::IfdEntries,
                u64::from(max_gif_blocks),
                u64::from(non_subblock_blocks),
                off,
                "GIF block count exceeds budget",
            ));
        }
        let intro = cur.read_u8()?;
        match intro {
            0x3B => {
                saw_trailer = true;
                break;
            }
            0x2C => {
                // Image Descriptor
                if !is_complete && cur.remaining() < 9 {
                    break;
                }
                let left = u32::from(cur.read_u16_le()?);
                let top = u32::from(cur.read_u16_le()?);
                let fw = u32::from(cur.read_u16_le()?);
                let fh = u32::from(cur.read_u16_le()?);
                let lpacked = cur.read_u8()?;
                if fw == 0
                    || fh == 0
                    || left.checked_add(fw).is_none_or(|x| x > width)
                    || top.checked_add(fh).is_none_or(|y| y > height)
                {
                    return Err(ImgError::malformed(
                        "GIF frame rectangle out of logical screen bounds",
                        Some(off),
                    ));
                }
                frames = frames.saturating_add(1);
                budget.check_frames(frames)?;
                if (lpacked & 0x80) != 0 {
                    let lct_entries = 1usize << ((lpacked & 0x07) + 1);
                    if !is_complete && cur.remaining() < lct_entries * 3 {
                        break;
                    }
                    cur.skip(lct_entries * 3)?;
                }
                if !is_complete && cur.is_empty() {
                    break;
                }
                let _lzw_min_code = cur.read_u8()?;
                if !skip_gif_sub_blocks(&mut cur, &mut gif_steps, is_complete)? {
                    break;
                }
            }
            0x21 => {
                if !is_complete && cur.is_empty() {
                    break;
                }
                let _label = cur.read_u8()?;
                if !skip_gif_sub_blocks(&mut cur, &mut gif_steps, is_complete)? {
                    break;
                }
            }
            other => {
                return Err(ImgError::malformed(
                    format!("unexpected GIF block introducer 0x{other:02X}"),
                    Some(off),
                ));
            }
        }
    }

    if !is_complete {
        return Ok(PreflightReport {
            container: ContainerKind::Gif,
            width: Some(width),
            height: Some(height),
            estimated_live_bytes: live_bytes,
            frames: frames.max(1),
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: gif_steps,
            orientation: None,
            has_gain_map: false,
        });
    }

    if !saw_trailer || frames == 0 {
        return Err(ImgError::malformed(
            "truncated GIF missing frame or trailer",
            Some(src.len() as u64),
        ));
    }

    Ok(PreflightReport {
        container: ContainerKind::Gif,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames,
        progressive_scans: 0,
        metadata_bytes: 0,
        chunks_or_boxes_inspected: gif_steps,
        orientation: None,
        has_gain_map: false,
    })
}

fn skip_gif_sub_blocks(
    cur: &mut SafeCursor<'_>,
    steps: &mut u64,
    is_complete: bool,
) -> ImgResult<bool> {
    loop {
        if !is_complete && cur.is_empty() {
            return Ok(false);
        }
        *steps = steps.saturating_add(1);
        let len = cur.read_u8()?;
        if len == 0 {
            return Ok(true);
        }
        if !is_complete && cur.remaining() < usize::from(len) {
            return Ok(false);
        }
        cur.skip(usize::from(len))?;
    }
}

fn preflight_isobmff(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let mut guard = CycleGuard::from_budget(budget);
    let mut state = IsobmffScanState::default();
    scan_isobmff_boxes(&mut cur, budget, &mut guard, &mut state, is_complete)?;
    if !state.saw_ftyp {
        return Err(ImgError::malformed(
            "ISOBMFF container missing ftyp box",
            Some(0),
        ));
    }
    if state.has_high_bitdepth && state.estimated_live_bytes > 0 {
        let hi_live = state.estimated_live_bytes.checked_mul(2).ok_or_else(|| {
            ImgError::overflow(
                "isobmff_high_bitdepth_live_bytes",
                Some(state.estimated_live_bytes),
                Some(2),
            )
        })?;
        budget.check_alloc_bytes(hi_live)?;
        state.estimated_live_bytes = hi_live;
    }
    if is_complete && state.estimated_live_bytes > 64 * 1024 {
        budget.check_decompressed_ratio(src.len() as u64, state.estimated_live_bytes)?;
    }
    check_iref_acyclic(
        &mut state.dimg_edges,
        budget.max_recursion_depth,
        state.iref_offset,
        guard.steps(),
    )?;
    check_iref_acyclic(
        &mut state.auxl_edges,
        budget.max_recursion_depth,
        state.iref_offset,
        guard.steps(),
    )?;
    let orientation = if let (Some(exif_id), Some((iloc_start, iloc_end))) =
        (state.exif_item_id, state.iloc_span)
    {
        let idat = state.idat_span.map(|(s, e)| &src[s..e]);
        probe_isobmff_exif_orientation(src, idat, &src[iloc_start..iloc_end], exif_id, budget)
    } else {
        None
    };
    Ok(PreflightReport {
        container: ContainerKind::Isobmff,
        width: state.width,
        height: state.height,
        estimated_live_bytes: state.estimated_live_bytes,
        frames: state.frames.max(1),
        progressive_scans: 0,
        metadata_bytes: state.metadata_bytes,
        chunks_or_boxes_inspected: guard.steps(),
        orientation,
        has_gain_map: state.has_gain_map,
    })
}

#[derive(Default)]
struct IsobmffScanState {
    saw_ftyp: bool,
    in_meta: bool,
    in_stsd: bool,
    has_high_bitdepth: bool,
    has_gain_map: bool,
    exif_item_id: Option<u32>,
    iloc_span: Option<(usize, usize)>,
    idat_span: Option<(usize, usize)>,
    width: Option<u32>,
    height: Option<u32>,
    estimated_live_bytes: u64,
    frames: u32,
    metadata_bytes: u64,
    jxl_header_checked: bool,
    iref_offset: u64,
    total_iloc_items: u32,
    total_iloc_extents: u32,
    total_iref_refs: u32,
    dimg_edges: Vec<(u32, u32)>,
    auxl_edges: Vec<(u32, u32)>,
}

fn record_isobmff_dims(
    w: u32,
    h: u32,
    budget: &ResourceBudget,
    state: &mut IsobmffScanState,
) -> ImgResult<()> {
    budget.check_dimensions(w, h)?;
    let live = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            ImgError::overflow("ispe_live_bytes", Some(u64::from(w)), Some(u64::from(h)))
        })?;
    budget.check_alloc_bytes(live)?;
    state.width = Some(state.width.map_or(w, |cur_w| cur_w.max(w)));
    state.height = Some(state.height.map_or(h, |cur_h| cur_h.max(h)));
    state.estimated_live_bytes = state.estimated_live_bytes.max(live);
    Ok(())
}

fn check_isobmff_table_bytes(
    count: u32,
    stride: u64,
    extra: u64,
    remaining: usize,
    box_offset: u64,
) -> ImgResult<()> {
    let needed = u64::from(count)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(extra))
        .ok_or_else(|| {
            ImgError::overflow("isobmff_table_bytes", Some(u64::from(count)), Some(stride))
        })?;
    if needed > remaining as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated ISOBMFF table box",
            Some(box_offset),
            needed,
            remaining as u64,
        ));
    }
    Ok(())
}

fn scan_isobmff_boxes(
    cur: &mut SafeCursor<'_>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    state: &mut IsobmffScanState,
    is_complete: bool,
) -> ImgResult<()> {
    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let box_offset = cur.stream_offset();
        let size32 = cur.read_u32_be()?;
        let box_type = cur.read_array::<4>()?;
        let (box_size, header_bytes) = if size32 == 1 {
            if !is_complete && cur.remaining() < 8 {
                break;
            }
            let large = cur.read_u64_be()?;
            (large, 16u64)
        } else if size32 == 0 {
            let rem = (cur.remaining() as u64).checked_add(8).ok_or_else(|| {
                ImgError::overflow(
                    "isobmff_eof_box_size",
                    Some(cur.remaining() as u64),
                    Some(8),
                )
            })?;
            (rem, 8u64)
        } else {
            (u64::from(size32), 8u64)
        };

        let _box_end = guard.enter_box(box_offset, box_size, header_bytes)?;
        let payload_u64 = box_size - header_bytes;
        if (cur.remaining() as u64) < payload_u64 {
            guard.leave();
            if !is_complete {
                break;
            }
            return Err(ImgError::malformed_bounds(
                "truncated ISOBMFF box payload",
                Some(box_offset),
                payload_u64,
                cur.remaining() as u64,
            ));
        }
        let payload_len = usize::try_from(payload_u64)
            .map_err(|_| ImgError::overflow("isobmff_payload_usize", Some(payload_u64), None))?;
        let mut payload = cur.sub_cursor(payload_len)?;

        match &box_type {
            b"ftyp" => {
                if payload_len < 4 {
                    guard.leave();
                    return Err(ImgError::malformed("truncated ftyp box", Some(box_offset)));
                }
                state.saw_ftyp = true;
            }
            b"ispe" => {
                if payload_len < 12 {
                    guard.leave();
                    return Err(ImgError::malformed("truncated ispe box", Some(box_offset)));
                }
                let _ver_flags = payload.read_u32_be()?;
                let w = payload.read_u32_be()?;
                let h = payload.read_u32_be()?;
                record_isobmff_dims(w, h, budget, state)?;
            }
            b"grid" => {
                if payload_len < 8 {
                    guard.leave();
                    return Err(ImgError::malformed(
                        "truncated AVIF/HEIF grid box",
                        Some(box_offset),
                    ));
                }
                let _ver = payload.read_u8()?;
                let flags = payload.read_u8()?;
                let rows_m1 = u64::from(payload.read_u8()?);
                let cols_m1 = u64::from(payload.read_u8()?);
                let tiles = (rows_m1 + 1) * (cols_m1 + 1);
                budget.check_tile_count(tiles)?;
                let (w, h) = if (flags & 1) == 0 {
                    (
                        u32::from(payload.read_u16_be()?),
                        u32::from(payload.read_u16_be()?),
                    )
                } else {
                    if payload.remaining() < 8 {
                        guard.leave();
                        return Err(ImgError::malformed(
                            "truncated 32-bit grid box",
                            Some(box_offset),
                        ));
                    }
                    (payload.read_u32_be()?, payload.read_u32_be()?)
                };
                budget.check_dimensions(w, h)?;
                let live = u64::from(w)
                    .checked_mul(u64::from(h))
                    .and_then(|px| px.checked_mul(4))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "grid_live_bytes",
                            Some(u64::from(w)),
                            Some(u64::from(h)),
                        )
                    })?;
                budget.check_alloc_bytes(live)?;
                state.width = Some(w);
                state.height = Some(h);
                state.estimated_live_bytes = state.estimated_live_bytes.max(live);
            }
            b"iloc" => {
                if state.iloc_span.is_none() {
                    let start = payload.stream_offset() as usize;
                    state.iloc_span = Some((start, start + payload_len));
                }
                check_isobmff_iloc(&mut payload, budget, state)?;
            }
            b"idat" => {
                if state.idat_span.is_none() {
                    let start = payload.stream_offset() as usize;
                    state.idat_span = Some((start, start + payload_len));
                }
            }
            b"iinf" => {
                let bytes = payload.peek_bytes(payload_len)?;
                scan_isobmff_iinf_flags(bytes, budget.max_ifd_entries, state);
            }
            b"stsz" => {
                if payload_len < 12 {
                    return Err(ImgError::malformed("truncated stsz box", Some(box_offset)));
                }
                let _ver_flags = payload.read_u32_be()?;
                let sample_size = payload.read_u32_be()?;
                let sample_count = payload.read_u32_be()?;
                if sample_count > 0 {
                    budget.check_frames(sample_count)?;
                    state.frames = state.frames.max(sample_count);
                }
                if sample_size == 0 {
                    check_isobmff_table_bytes(sample_count, 4, 0, payload.remaining(), box_offset)?;
                }
            }
            b"stts" => {
                if payload_len < 8 {
                    return Err(ImgError::malformed("truncated stts box", Some(box_offset)));
                }
                let _ver_flags = payload.read_u32_be()?;
                let entry_count = payload.read_u32_be()?;
                if entry_count > 0 {
                    budget.check_frames(entry_count)?;
                }
                check_isobmff_table_bytes(entry_count, 8, 0, payload.remaining(), box_offset)?;
                let mut total = 0u32;
                for _ in 0..entry_count {
                    let sc = payload.read_u32_be()?;
                    let _delta = payload.read_u32_be()?;
                    total = total.checked_add(sc).ok_or_else(|| {
                        ImgError::overflow(
                            "stts_sample_count",
                            Some(u64::from(total)),
                            Some(u64::from(sc)),
                        )
                    })?;
                    if total > 0 {
                        budget.check_frames(total)?;
                    }
                }
            }
            b"stsc" | b"stco" | b"co64" => {
                if payload_len < 8 {
                    return Err(ImgError::malformed(
                        "truncated ISOBMFF sample table box",
                        Some(box_offset),
                    ));
                }
                let _ver_flags = payload.read_u32_be()?;
                let entry_count = payload.read_u32_be()?;
                if entry_count > 0 {
                    budget.check_frames(entry_count)?;
                }
                let stride = match &box_type {
                    b"stsc" => 12,
                    b"co64" => 8,
                    _ => 4,
                };
                check_isobmff_table_bytes(entry_count, stride, 0, payload.remaining(), box_offset)?;
            }
            b"elst" => {
                if payload_len < 8 {
                    return Err(ImgError::malformed("truncated elst box", Some(box_offset)));
                }
                let ver = payload.read_u8()?;
                payload.skip(3)?;
                let entry_count = payload.read_u32_be()?;
                budget.check_ifd_entries(entry_count)?;
                if let Some(stride) = match ver {
                    0 => Some(12),
                    1 => Some(20),
                    _ => None,
                } {
                    check_isobmff_table_bytes(
                        entry_count,
                        stride,
                        0,
                        payload.remaining(),
                        box_offset,
                    )?;
                }
            }
            b"stsd" => {
                if payload_len < 8 {
                    return Err(ImgError::malformed("truncated stsd box", Some(box_offset)));
                }
                let _ver_flags = payload.read_u32_be()?;
                let entry_count = payload.read_u32_be()?;
                budget.check_ifd_entries(entry_count)?;
                check_isobmff_table_bytes(entry_count, 8, 0, payload.remaining(), box_offset)?;
                let prev = state.in_stsd;
                state.in_stsd = true;
                let res = scan_isobmff_boxes(&mut payload, budget, guard, state, true);
                state.in_stsd = prev;
                res?;
            }
            b"av01" if state.in_stsd => {
                if payload_len < 78 {
                    return Err(ImgError::malformed(
                        "truncated av01 sample entry",
                        Some(box_offset),
                    ));
                }
                payload.skip(24)?;
                let w = u32::from(payload.read_u16_be()?);
                let h = u32::from(payload.read_u16_be()?);
                payload.skip(50)?;
                if w > 0 && h > 0 {
                    record_isobmff_dims(w, h, budget, state)?;
                }
                state.in_stsd = false;
                let res = scan_isobmff_boxes(&mut payload, budget, guard, state, true);
                state.in_stsd = true;
                res?;
            }
            b"cmpd" => {
                if payload_len < 4 {
                    return Err(ImgError::malformed("truncated cmpd box", Some(box_offset)));
                }
                let count = payload.read_u32_be()?;
                budget.check_ifd_entries(count)?;
                check_isobmff_table_bytes(count, 2, 0, payload.remaining(), box_offset)?;
            }
            b"uncC" => {
                if payload_len < 8 {
                    return Err(ImgError::malformed("truncated uncC box", Some(box_offset)));
                }
                let ver = payload.read_u8()?;
                payload.skip(7)?;
                if ver == 0 {
                    let count = payload.read_u32_be()?;
                    budget.check_ifd_entries(count)?;
                    check_isobmff_table_bytes(count, 5, 24, payload.remaining(), box_offset)?;
                    for _ in 0..count {
                        let entry = payload.read_array::<5>()?;
                        if entry[2] >= 8 {
                            state.has_high_bitdepth = true;
                        }
                    }
                    payload.skip(16)?;
                    let cols = u64::from(payload.read_u32_be()?) + 1;
                    let rows = u64::from(payload.read_u32_be()?) + 1;
                    let tiles = cols.checked_mul(rows).ok_or_else(|| {
                        ImgError::overflow("uncc_tile_count", Some(cols), Some(rows))
                    })?;
                    budget.check_tile_count(tiles)?;
                }
            }
            b"jxlc" | b"jxlp" => {
                let slice = if &box_type == b"jxlp" {
                    if payload_len < 4 {
                        guard.leave();
                        return Err(ImgError::malformed("truncated jxlp box", Some(box_offset)));
                    }
                    let _seq = payload.read_u32_be()?;
                    payload.remaining_slice()
                } else {
                    payload.as_slice()
                };
                if !state.jxl_header_checked && slice.starts_with(&[0xFF, 0x0A]) {
                    let jxl_rep = preflight_jxl_codestream(slice, budget)?;
                    state.width = jxl_rep.width;
                    state.height = jxl_rep.height;
                    state.estimated_live_bytes =
                        state.estimated_live_bytes.max(jxl_rep.estimated_live_bytes);
                    state.jxl_header_checked = true;
                }
            }
            b"av1C" => {
                if payload_len >= 4 {
                    let rec = payload.peek_bytes(4)?;
                    if (rec[2] & 0x60) != 0 {
                        state.has_high_bitdepth = true;
                    }
                }
            }
            b"colr" => {
                if payload_len >= 4 {
                    let ctype = payload.peek_bytes(4)?;
                    if ctype == b"prof" || ctype == b"rICC" {
                        state.metadata_bytes = state
                            .metadata_bytes
                            .saturating_add(payload_u64.saturating_sub(4));
                        budget.check_metadata_bytes(state.metadata_bytes)?;
                    }
                }
            }
            b"auxC" => {
                state.metadata_bytes = state
                    .metadata_bytes
                    .saturating_add(payload_u64.saturating_sub(4));
                budget.check_metadata_bytes(state.metadata_bytes)?;
                if payload_len > 4 {
                    let raw = payload.peek_bytes(payload_len)?;
                    let urn_bytes = &raw[4..];
                    let end = urn_bytes
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(urn_bytes.len());
                    if &urn_bytes[..end] == crate::gainmap::AVIF_GAIN_MAP_AUX_URN.as_bytes() {
                        state.has_gain_map = true;
                    }
                }
            }
            b"auxi" => {
                state.metadata_bytes = state
                    .metadata_bytes
                    .saturating_add(payload_u64.saturating_sub(4));
                budget.check_metadata_bytes(state.metadata_bytes)?;
            }
            b"Exif" | b"xml " => {
                state.metadata_bytes = state.metadata_bytes.saturating_add(payload_u64);
                budget.check_metadata_bytes(state.metadata_bytes)?;
            }
            b"meta" => {
                if state.in_meta {
                    let step = guard.steps();
                    let depth = guard.depth();
                    guard.leave();
                    return Err(ImgError::CycleDetected {
                        offset: box_offset,
                        step,
                        depth,
                        limit: Some(u64::from(budget.max_recursion_depth)),
                    });
                }
                if payload_len >= 4 {
                    let _fullbox_header = payload.read_u32_be()?;
                    state.in_meta = true;
                    let res = scan_isobmff_boxes(&mut payload, budget, guard, state, true);
                    state.in_meta = false;
                    res?;
                }
            }
            b"iref" => {
                check_isobmff_iref(&mut payload, box_offset, budget, guard, state)?;
            }
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"tref" | b"iprp"
            | b"ipco" | b"dinf" | b"udta" => {
                let prev_stsd = state.in_stsd;
                state.in_stsd = false;
                let res = scan_isobmff_boxes(&mut payload, budget, guard, state, true);
                state.in_stsd = prev_stsd;
                res?;
            }
            _ => {}
        }

        guard.leave();
        if size32 == 0 {
            break;
        }
    }
    Ok(())
}

fn scan_isobmff_iinf_flags(body: &[u8], max_entries: u32, state: &mut IsobmffScanState) {
    if body.len() < 6 {
        return;
    }
    let version = body[0];
    let (count, mut pos) = if version == 0 {
        (u32::from(u16::from_be_bytes([body[4], body[5]])), 6usize)
    } else if version == 1 && body.len() >= 8 {
        (
            u32::from_be_bytes([body[4], body[5], body[6], body[7]]),
            8usize,
        )
    } else {
        return;
    };
    let limit = count.min(max_entries);
    for _ in 0..limit {
        if pos + 8 > body.len() {
            break;
        }
        let size32 = u32::from_be_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]);
        let fourcc = &body[pos + 4..pos + 8];
        let (box_len, hdr_len) = if size32 == 1 {
            if pos + 16 > body.len() {
                break;
            }
            let Ok(sz) = usize::try_from(u64::from_be_bytes([
                body[pos + 8],
                body[pos + 9],
                body[pos + 10],
                body[pos + 11],
                body[pos + 12],
                body[pos + 13],
                body[pos + 14],
                body[pos + 15],
            ])) else {
                break;
            };
            (sz, 16usize)
        } else if size32 == 0 {
            (body.len() - pos, 8usize)
        } else {
            (size32 as usize, 8usize)
        };
        if box_len < hdr_len {
            break;
        }
        let Some(end) = pos.checked_add(box_len) else {
            break;
        };
        if end > body.len() {
            break;
        }
        if fourcc == b"infe" {
            let infe = &body[pos + hdr_len..end];
            if infe.len() >= 4 {
                let iv = infe[0];
                let parsed = if iv == 2 && infe.len() >= 12 {
                    Some((
                        u32::from(u16::from_be_bytes([infe[4], infe[5]])),
                        &infe[8..12],
                    ))
                } else if iv == 3 && infe.len() >= 14 {
                    Some((
                        u32::from_be_bytes([infe[4], infe[5], infe[6], infe[7]]),
                        &infe[10..14],
                    ))
                } else {
                    None
                };
                if let Some((item_id, item_type)) = parsed {
                    if item_type == b"tmap" {
                        state.has_gain_map = true;
                    } else if item_type == b"Exif" && state.exif_item_id.is_none() {
                        state.exif_item_id = Some(item_id);
                    }
                }
            }
        }
        pos = end;
    }
}

fn probe_isobmff_exif_orientation(
    src: &[u8],
    idat: Option<&[u8]>,
    iloc: &[u8],
    exif_id: u32,
    budget: &ResourceBudget,
) -> Option<Orientation> {
    let mut cur = SafeCursor::new(iloc);
    let version = cur.read_u8().ok()?;
    let _flags = cur.read_array::<3>().ok()?;
    let sizes1 = cur.read_u8().ok()?;
    let sizes2 = cur.read_u8().ok()?;
    let offset_size = sizes1 >> 4;
    let length_size = sizes1 & 0x0F;
    let base_offset_size = sizes2 >> 4;
    let index_size = if version == 1 || version == 2 {
        sizes2 & 0x0F
    } else {
        0
    };
    let read_sz = |c: &mut SafeCursor<'_>, sz: u8| -> Option<u64> {
        match sz {
            0 => Some(0),
            4 => c.read_u32_be().ok().map(u64::from),
            8 => c.read_u64_be().ok(),
            _ => None,
        }
    };
    let item_count = if version < 2 {
        u32::from(cur.read_u16_be().ok()?)
    } else if version == 2 {
        cur.read_u32_be().ok()?
    } else {
        return None;
    };
    for _ in 0..item_count.min(budget.max_ifd_entries) {
        let item_id = if version < 2 {
            u32::from(cur.read_u16_be().ok()?)
        } else {
            cur.read_u32_be().ok()?
        };
        let construction_method = if version == 1 || version == 2 {
            cur.read_u16_be().ok()? & 0x000F
        } else {
            0
        };
        let data_ref_idx = cur.read_u16_be().ok()?;
        let base_off = read_sz(&mut cur, base_offset_size)?;
        let extent_count = cur.read_u16_be().ok()?;
        if item_id != exif_id {
            let stride =
                usize::from(index_size) + usize::from(offset_size) + usize::from(length_size);
            cur.skip(usize::from(extent_count).checked_mul(stride)?)
                .ok()?;
            continue;
        }
        if data_ref_idx != 0 {
            return None;
        }
        let backing = match construction_method {
            0 => src,
            1 => idat?,
            _ => return None,
        };
        if extent_count == 1 {
            let _idx = read_sz(&mut cur, index_size)?;
            let off = base_off.checked_add(read_sz(&mut cur, offset_size)?)?;
            let len = read_sz(&mut cur, length_size)?;
            if len > budget.max_metadata_bytes {
                return None;
            }
            let end = off.checked_add(len)?;
            let slice = backing.get(usize::try_from(off).ok()?..usize::try_from(end).ok()?)?;
            let tiff = crate::exif::unwrap_heif_exif(slice).ok()?;
            return crate::exif::parse_exif_orientation(tiff, budget.max_ifd_entries);
        }
        // Some AVIF muxers write a 2-extent Exif item: 4-byte `[0, 0, 0, 0]` offset + TIFF body.
        if extent_count == 2 {
            let _i0 = read_sz(&mut cur, index_size)?;
            let o0 = base_off.checked_add(read_sz(&mut cur, offset_size)?)?;
            let l0 = read_sz(&mut cur, length_size)?;
            let _i1 = read_sz(&mut cur, index_size)?;
            let o1 = base_off.checked_add(read_sz(&mut cur, offset_size)?)?;
            let l1 = read_sz(&mut cur, length_size)?;
            if l0 != 4 || l0.checked_add(l1)? > budget.max_metadata_bytes {
                return None;
            }
            let hdr = backing
                .get(usize::try_from(o0).ok()?..usize::try_from(o0.checked_add(l0)?).ok()?)?;
            let body = backing
                .get(usize::try_from(o1).ok()?..usize::try_from(o1.checked_add(l1)?).ok()?)?;
            let skip = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
            let tiff = body.get(skip..)?;
            return crate::exif::parse_exif_orientation(tiff, budget.max_ifd_entries);
        }
        return None;
    }
    None
}

fn check_isobmff_iloc(
    payload: &mut SafeCursor<'_>,
    budget: &ResourceBudget,
    state: &mut IsobmffScanState,
) -> ImgResult<()> {
    if payload.remaining() < 6 {
        return Err(ImgError::malformed(
            "truncated iloc box",
            Some(payload.stream_offset()),
        ));
    }
    let version = payload.read_u8()?;
    let _flags = payload.read_array::<3>()?;
    let sizes1 = payload.read_u8()?;
    let sizes2 = payload.read_u8()?;
    let offset_size = sizes1 >> 4;
    let length_size = sizes1 & 0x0F;
    let base_offset_size = sizes2 >> 4;
    let index_size = if version == 1 || version == 2 {
        sizes2 & 0x0F
    } else {
        0
    };
    for sz in [offset_size, length_size, base_offset_size, index_size] {
        if !matches!(sz, 0 | 4 | 8) {
            return Err(ImgError::malformed(
                format!("invalid iloc field size {sz}"),
                Some(payload.stream_offset()),
            ));
        }
    }
    let item_count = if version < 2 {
        u32::from(payload.read_u16_be()?)
    } else if version == 2 {
        payload.read_u32_be()?
    } else {
        return Err(ImgError::malformed(
            "unsupported iloc version",
            Some(payload.stream_offset()),
        ));
    };
    state.total_iloc_items = state
        .total_iloc_items
        .checked_add(item_count)
        .ok_or_else(|| {
            ImgError::budget_exceeded(
                BudgetKind::IfdEntries,
                u64::from(budget.max_ifd_entries),
                u64::from(u32::MAX),
            )
        })?;
    budget.check_ifd_entries(state.total_iloc_items)?;
    for _ in 0..item_count {
        let _item_id = if version < 2 {
            u32::from(payload.read_u16_be()?)
        } else {
            payload.read_u32_be()?
        };
        if version == 1 || version == 2 {
            let _construction_method = payload.read_u16_be()?;
        }
        let _dref = payload.read_u16_be()?;
        let base_offset = read_sized_uint(payload, base_offset_size)?;
        let extent_count = payload.read_u16_be()?;
        state.total_iloc_extents = state
            .total_iloc_extents
            .checked_add(u32::from(extent_count))
            .ok_or_else(|| {
                ImgError::budget_exceeded(
                    BudgetKind::IfdEntries,
                    u64::from(budget.max_ifd_entries),
                    u64::from(u32::MAX),
                )
            })?;
        budget.check_ifd_entries(state.total_iloc_extents)?;
        for _ in 0..extent_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _ = read_sized_uint(payload, index_size)?;
            }
            let ext_off = read_sized_uint(payload, offset_size)?;
            let ext_len = read_sized_uint(payload, length_size)?;
            let abs_off = base_offset.checked_add(ext_off).ok_or_else(|| {
                ImgError::overflow("iloc_base_plus_extent", Some(base_offset), Some(ext_off))
            })?;
            let _end = abs_off.checked_add(ext_len).ok_or_else(|| {
                ImgError::overflow("iloc_extent_end", Some(abs_off), Some(ext_len))
            })?;
        }
    }
    Ok(())
}

fn read_sized_uint(cur: &mut SafeCursor<'_>, size_bytes: u8) -> ImgResult<u64> {
    match size_bytes {
        0 => Ok(0),
        4 => Ok(u64::from(cur.read_u32_be()?)),
        8 => cur.read_u64_be(),
        other => Err(ImgError::malformed(
            format!("invalid sized uint width {other}"),
            Some(cur.stream_offset()),
        )),
    }
}

/// Scanlines per OpenEXR scanline block for a given `compression` byte code.
pub(crate) const fn openexr_lines_per_chunk(compression: u8) -> u32 {
    match compression {
        0..=2 => 1,
        3 | 5 => 16,
        4 | 6 | 7 | 8 | 11 => 32,
        9 | 10 | 12 => 256,
        _ => 1,
    }
}

fn openexr_num_levels(dim: u32, round_up: bool) -> u32 {
    let mut x = dim;
    let mut y = 0u32;
    let mut rem = 0u32;
    while x > 1 {
        if (x & 1) != 0 {
            rem = 1;
        }
        y += 1;
        x >>= 1;
    }
    if round_up { y + rem + 1 } else { y + 1 }
}

fn openexr_level_size(dim: u32, level: u32, round_up: bool) -> u64 {
    let d = u64::from(dim);
    let b = 1u64 << level;
    let mut s = d / b;
    if round_up && s * b < d {
        s += 1;
    }
    s.max(1)
}

/// Compute the total tile chunk count across all resolution levels for an
/// OpenEXR `tiledesc` (`ONE_LEVEL = 0`, `MIPMAP_LEVELS = 1`, `RIPMAP_LEVELS = 2`;
/// `ROUND_DOWN = 0`, `ROUND_UP = 1`).
pub(crate) fn openexr_tile_chunk_count(
    width: u32,
    height: u32,
    tx: u32,
    ty: u32,
    mode: u8,
) -> ImgResult<u64> {
    if tx == 0 || ty == 0 {
        return Err(ImgError::malformed(
            "OpenEXR tile size must be non-zero",
            None,
        ));
    }
    let level_mode = mode & 0x0F;
    let round_mode = (mode >> 4) & 0x0F;
    let round_up = match round_mode {
        0 => false,
        1 => true,
        _ => {
            return Err(ImgError::malformed(
                format!("invalid OpenEXR tile rounding mode {round_mode}"),
                None,
            ));
        }
    };
    let tx64 = u64::from(tx);
    let ty64 = u64::from(ty);
    match level_mode {
        0 => {
            let cols = u64::from(width.div_ceil(tx));
            let rows = u64::from(height.div_ceil(ty));
            cols.checked_mul(rows)
                .ok_or_else(|| ImgError::overflow("exr_tile_chunk_count", Some(cols), Some(rows)))
        }
        1 => {
            let levels = openexr_num_levels(width.max(height), round_up);
            let mut total = 0u64;
            for lvl in 0..levels {
                let cols = openexr_level_size(width, lvl, round_up).div_ceil(tx64);
                let rows = openexr_level_size(height, lvl, round_up).div_ceil(ty64);
                let count = cols.checked_mul(rows).ok_or_else(|| {
                    ImgError::overflow("exr_tile_chunk_count", Some(cols), Some(rows))
                })?;
                total = total.checked_add(count).ok_or_else(|| {
                    ImgError::overflow("exr_tile_chunk_count", Some(total), Some(count))
                })?;
            }
            Ok(total)
        }
        2 => {
            let nx = openexr_num_levels(width, round_up);
            let ny = openexr_num_levels(height, round_up);
            let mut sum_x = 0u64;
            for lx in 0..nx {
                let cols = openexr_level_size(width, lx, round_up).div_ceil(tx64);
                sum_x = sum_x.checked_add(cols).ok_or_else(|| {
                    ImgError::overflow("exr_tile_chunk_count", Some(sum_x), Some(cols))
                })?;
            }
            let mut sum_y = 0u64;
            for ly in 0..ny {
                let rows = openexr_level_size(height, ly, round_up).div_ceil(ty64);
                sum_y = sum_y.checked_add(rows).ok_or_else(|| {
                    ImgError::overflow("exr_tile_chunk_count", Some(sum_y), Some(rows))
                })?;
            }
            sum_x
                .checked_mul(sum_y)
                .ok_or_else(|| ImgError::overflow("exr_tile_chunk_count", Some(sum_x), Some(sum_y)))
        }
        _ => Err(ImgError::malformed(
            format!("invalid OpenEXR tile level mode {level_mode}"),
            None,
        )),
    }
}

struct ExrPreflightPart {
    width: u32,
    height: u32,
    live_bytes: u64,
    chunk_count: u64,
    increasing_y: bool,
}

enum ExrPreflightPartOutcome {
    Part(ExrPreflightPart),
    Incomplete(Option<(u32, u32, u64)>),
}

fn preflight_openexr_report(
    dims: Option<(u32, u32, u64)>,
    metadata_bytes: u64,
    steps: u64,
) -> PreflightReport {
    let (width, height, estimated_live_bytes) = match dims {
        Some((w, h, bytes)) => (Some(w), Some(h), bytes),
        None => (None, None, 0),
    };
    PreflightReport {
        container: ContainerKind::OpenExr,
        width,
        height,
        estimated_live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes,
        chunks_or_boxes_inspected: steps,
        orientation: None,
        has_gain_map: false,
    }
}

fn preflight_openexr_part(
    cur: &mut SafeCursor<'_>,
    is_complete: bool,
    flags: (bool, bool, bool),
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    metadata_bytes: &mut u64,
) -> ImgResult<ExrPreflightPartOutcome> {
    let (single_tile, is_non_image, is_multipart) = flags;
    let mut data_window: Option<(i32, i32, i32, i32)> = None;
    let mut display_window: Option<(i32, i32, i32, i32)> = None;
    let mut bpp: u64 = 0;
    let mut compression: Option<u8> = None;
    let mut line_order: Option<u8> = None;
    let mut tile_desc: Option<(u32, u32, u8)> = None;
    let mut part_type: Option<(bool, bool)> = None; // (is_tiled, is_deep)
    let mut declared_chunks: Option<u64> = None;
    let mut saw_header_end = false;

    loop {
        if !is_complete && cur.is_empty() {
            return Ok(ExrPreflightPartOutcome::Incomplete(None));
        }
        guard.visit_offset(cur.stream_offset())?;
        let name = match read_c_string_bounded(cur, 255) {
            Ok(n) => n,
            Err(_) if !is_complete => return Ok(ExrPreflightPartOutcome::Incomplete(None)),
            Err(e) => return Err(e),
        };
        if name.is_empty() {
            saw_header_end = true;
            break;
        }
        if !is_complete && cur.is_empty() {
            return Ok(ExrPreflightPartOutcome::Incomplete(None));
        }
        let attr_type = match read_c_string_bounded(cur, 255) {
            Ok(t) => t,
            Err(_) if !is_complete => break,
            Err(e) => return Err(e),
        };
        if !is_complete && cur.remaining() < 4 {
            break;
        }
        let attr_size = cur.read_u32_le()?;
        let attr_size_u64 = u64::from(attr_size);
        budget.check_chunk_bytes(attr_size_u64)?;
        *metadata_bytes = metadata_bytes.checked_add(attr_size_u64).ok_or_else(|| {
            ImgError::overflow(
                "exr_metadata_bytes",
                Some(*metadata_bytes),
                Some(attr_size_u64),
            )
        })?;
        budget.check_metadata_bytes(*metadata_bytes)?;

        if (cur.remaining() as u64) < attr_size_u64 {
            if !is_complete {
                break;
            }
            return Err(ImgError::malformed_bounds(
                "truncated OpenEXR attribute payload",
                Some(cur.stream_offset()),
                attr_size_u64,
                cur.remaining() as u64,
            ));
        }
        let attr_len = usize::try_from(attr_size)
            .map_err(|_| ImgError::overflow("exr_attr_size_usize", Some(attr_size_u64), None))?;
        let mut attr_cur = cur.sub_cursor(attr_len)?;

        match (name.as_slice(), attr_type.as_slice()) {
            (b"dataWindow", b"box2i") => {
                if attr_len != 16 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR dataWindow size",
                        Some(attr_cur.stream_offset()),
                    ));
                }
                let x_min = attr_cur.read_i32_le()?;
                let y_min = attr_cur.read_i32_le()?;
                let x_max = attr_cur.read_i32_le()?;
                let y_max = attr_cur.read_i32_le()?;
                data_window = Some((x_min, y_min, x_max, y_max));
            }
            (b"displayWindow", b"box2i") => {
                if attr_len != 16 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR displayWindow size",
                        Some(attr_cur.stream_offset()),
                    ));
                }
                let x_min = attr_cur.read_i32_le()?;
                let y_min = attr_cur.read_i32_le()?;
                let x_max = attr_cur.read_i32_le()?;
                let y_max = attr_cur.read_i32_le()?;
                display_window = Some((x_min, y_min, x_max, y_max));
            }
            (b"channels", b"chlist") => {
                let mut ch_bpp = 0u64;
                while !attr_cur.is_empty() {
                    let ch_name = read_c_string_bounded(&mut attr_cur, 255)?;
                    if ch_name.is_empty() {
                        break;
                    }
                    let pixel_type = attr_cur.read_i32_le()?;
                    let _p_linear = attr_cur.read_u8()?;
                    let _reserved = attr_cur.read_array::<3>()?;
                    let _x_samp = attr_cur.read_i32_le()?;
                    let _y_samp = attr_cur.read_i32_le()?;
                    let ch_bytes = match pixel_type {
                        0 | 2 => 4u64, // UINT or FLOAT
                        1 => 2u64,     // HALF
                        other => {
                            return Err(ImgError::malformed(
                                format!("invalid OpenEXR channel pixel type {other}"),
                                Some(attr_cur.stream_offset()),
                            ));
                        }
                    };
                    ch_bpp = ch_bpp.checked_add(ch_bytes).ok_or_else(|| {
                        ImgError::overflow("exr_bpp", Some(ch_bpp), Some(ch_bytes))
                    })?;
                }
                bpp = ch_bpp;
            }
            (b"compression", b"compression") => {
                if attr_len != 1 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR compression attribute",
                        None,
                    ));
                }
                compression = Some(attr_cur.read_u8()?);
            }
            (b"lineOrder", b"lineOrder") => {
                if attr_len != 1 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR lineOrder attribute",
                        None,
                    ));
                }
                line_order = Some(attr_cur.read_u8()?);
            }
            (b"tiles", b"tiledesc") => {
                if attr_len != 9 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR tiledesc attribute",
                        None,
                    ));
                }
                let x_size = attr_cur.read_u32_le()?;
                let y_size = attr_cur.read_u32_le()?;
                let mode = attr_cur.read_u8()?;
                if x_size == 0 || y_size == 0 {
                    return Err(ImgError::malformed(
                        "OpenEXR tile size must be non-zero",
                        None,
                    ));
                }
                tile_desc = Some((x_size, y_size, mode));
            }
            (b"type", b"string") => {
                let ty_bytes = attr_cur.read_slice_at(0, attr_len)?;
                part_type = Some(match ty_bytes {
                    b"scanlineimage" => (false, false),
                    b"tiledimage" => (true, false),
                    b"deepscanline" => (false, true),
                    b"deeptile" => (true, true),
                    _ => {
                        return Err(ImgError::unsupported(
                            "unsupported OpenEXR part type attribute",
                            Some(attr_cur.stream_offset()),
                        ));
                    }
                });
            }
            (b"chunkCount", b"int") => {
                if attr_len != 4 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR chunkCount attribute",
                        None,
                    ));
                }
                let cc = attr_cur.read_i32_le()?;
                if cc < 0 {
                    return Err(ImgError::malformed(
                        "negative OpenEXR chunkCount attribute",
                        None,
                    ));
                }
                declared_chunks = Some(cc as u64);
            }
            _ => {}
        }
    }

    if !is_complete && data_window.is_none() {
        return Ok(ExrPreflightPartOutcome::Incomplete(None));
    }

    let Some((x_min, y_min, x_max, y_max)) = data_window else {
        return Err(ImgError::malformed("OpenEXR missing dataWindow", Some(8)));
    };
    let w_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let h_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    if w_i64 <= 0 || h_i64 <= 0 {
        return Err(ImgError::malformed(
            "OpenEXR dataWindow has non-positive dimensions",
            Some(8),
        ));
    }
    let width = u32::try_from(w_i64).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::Width, u64::from(budget.max_width), w_i64 as u64)
    })?;
    let height = u32::try_from(h_i64).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::Height,
            u64::from(budget.max_height),
            h_i64 as u64,
        )
    })?;
    budget.check_dimensions(width, height)?;
    if let Some((dx_min, dy_min, dx_max, dy_max)) = display_window {
        let dw_i64 = i64::from(dx_max) - i64::from(dx_min) + 1;
        let dh_i64 = i64::from(dy_max) - i64::from(dy_min) + 1;
        if dw_i64 <= 0 || dh_i64 <= 0 {
            return Err(ImgError::malformed(
                "OpenEXR displayWindow has non-positive dimensions",
                Some(8),
            ));
        }
        let dw = u32::try_from(dw_i64).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::Width,
                u64::from(budget.max_width),
                dw_i64 as u64,
            )
        })?;
        let dh = u32::try_from(dh_i64).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::Height,
                u64::from(budget.max_height),
                dh_i64 as u64,
            )
        })?;
        budget.check_dimensions(dw, dh)?;
        let disp_rgba_f32 = u64::from(dw)
            .checked_mul(u64::from(dh))
            .and_then(|px| px.checked_mul(16))
            .ok_or_else(|| {
                ImgError::overflow(
                    "exr_display_bytes",
                    Some(u64::from(dw)),
                    Some(u64::from(dh)),
                )
            })?;
        budget.check_alloc_bytes(disp_rgba_f32)?;
    }

    let effective_bpp = bpp.max(4);
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(effective_bpp))
        .ok_or_else(|| {
            ImgError::overflow(
                "exr_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    if !is_complete && !saw_header_end {
        return Ok(ExrPreflightPartOutcome::Incomplete(Some((
            width, height, live_bytes,
        ))));
    }

    let (is_tiled, is_deep) = match part_type {
        Some(pt) => pt,
        None => {
            if is_multipart || is_non_image {
                return Err(ImgError::malformed(
                    "OpenEXR multipart/deep header missing type attribute",
                    None,
                ));
            }
            (single_tile, false)
        }
    };

    let computed_chunks: u64 = if is_tiled {
        let Some((tx, ty, mode)) = tile_desc else {
            return Err(ImgError::malformed(
                "tiled OpenEXR missing tiles attribute",
                None,
            ));
        };
        openexr_tile_chunk_count(width, height, tx, ty, mode)?
    } else {
        let lines_per_chunk = openexr_lines_per_chunk(compression.unwrap_or(0));
        u64::from(height.div_ceil(lines_per_chunk))
    };

    let chunk_count = match declared_chunks {
        Some(cc) => {
            if cc != computed_chunks {
                return Err(ImgError::malformed_bounds(
                    "OpenEXR chunkCount does not match header geometry",
                    None,
                    computed_chunks,
                    cc,
                ));
            }
            cc
        }
        None => {
            if is_multipart || is_deep {
                return Err(ImgError::malformed(
                    "OpenEXR multipart/deep header missing chunkCount attribute",
                    None,
                ));
            }
            computed_chunks
        }
    };

    Ok(ExrPreflightPartOutcome::Part(ExrPreflightPart {
        width,
        height,
        live_bytes,
        chunk_count,
        increasing_y: line_order.unwrap_or(0) == 0,
    }))
}

fn preflight_openexr(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let magic = cur.read_array::<4>()?;
    if magic != [0x76, 0x2F, 0x31, 0x01] {
        return Err(ImgError::malformed("invalid OpenEXR magic", Some(0)));
    }
    let version_field = cur.read_u32_le()?;
    let version = version_field & 0xFF;
    if version != 2 {
        return Err(ImgError::malformed(
            format!("unsupported OpenEXR version {version}"),
            Some(4),
        ));
    }
    let single_tile = (version_field & 0x200) != 0;
    let is_non_image = (version_field & 0x800) != 0;
    let is_multipart = (version_field & 0x1000) != 0;
    if single_tile && (is_non_image || is_multipart) {
        return Err(ImgError::malformed(
            "OpenEXR single-tile flag cannot combine with deep or multipart flags",
            Some(4),
        ));
    }

    let mut guard = CycleGuard::from_budget(budget);
    let mut metadata_bytes = 0u64;
    let flags = (single_tile, is_non_image, is_multipart);

    let mut first_dims: Option<(u32, u32, u64)> = None;
    let mut total_chunks = 0u64;
    let mut parts: Vec<(u64, bool)> = Vec::new();

    if is_multipart {
        loop {
            if cur.is_empty() {
                if !is_complete {
                    return Ok(preflight_openexr_report(
                        first_dims,
                        metadata_bytes,
                        guard.steps(),
                    ));
                }
                return Err(ImgError::malformed(
                    "truncated OpenEXR multipart header list",
                    Some(cur.stream_offset()),
                ));
            }
            if src[cur.stream_offset() as usize] == 0 {
                let _ = cur.read_u8()?;
                break;
            }
            let next_count = u32::try_from(parts.len() + 1).map_err(|_| {
                ImgError::budget_exceeded(
                    BudgetKind::Frames,
                    u64::from(budget.max_frames),
                    (parts.len() as u64) + 1,
                )
            })?;
            budget.check_frames(next_count)?;
            match preflight_openexr_part(
                &mut cur,
                is_complete,
                flags,
                budget,
                &mut guard,
                &mut metadata_bytes,
            )? {
                ExrPreflightPartOutcome::Incomplete(dims) => {
                    return Ok(preflight_openexr_report(
                        first_dims.or(dims),
                        metadata_bytes,
                        guard.steps(),
                    ));
                }
                ExrPreflightPartOutcome::Part(part) => {
                    first_dims.get_or_insert((part.width, part.height, part.live_bytes));
                    total_chunks = total_chunks.checked_add(part.chunk_count).ok_or_else(|| {
                        ImgError::overflow(
                            "exr_total_chunks",
                            Some(total_chunks),
                            Some(part.chunk_count),
                        )
                    })?;
                    budget.check_tile_count(total_chunks)?;
                    let parts_bytes = ((parts.len() + 1) as u64) * 16;
                    budget.check_alloc_bytes(parts_bytes)?;
                    parts.try_reserve(1).map_err(|_| {
                        ImgError::budget_exceeded(
                            BudgetKind::LiveBytes,
                            budget.max_live_bytes,
                            parts_bytes,
                        )
                    })?;
                    parts.push((part.chunk_count, part.increasing_y));
                }
            }
        }
        if parts.is_empty() {
            return Err(ImgError::malformed(
                "OpenEXR multipart file contains zero parts",
                Some(cur.stream_offset()),
            ));
        }
    } else {
        match preflight_openexr_part(
            &mut cur,
            is_complete,
            flags,
            budget,
            &mut guard,
            &mut metadata_bytes,
        )? {
            ExrPreflightPartOutcome::Incomplete(dims) => {
                return Ok(preflight_openexr_report(
                    dims,
                    metadata_bytes,
                    guard.steps(),
                ));
            }
            ExrPreflightPartOutcome::Part(part) => {
                first_dims = Some((part.width, part.height, part.live_bytes));
                total_chunks = part.chunk_count;
                budget.check_tile_count(total_chunks)?;
                parts.try_reserve_exact(1).map_err(|_| {
                    ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, 16)
                })?;
                parts.push((part.chunk_count, part.increasing_y));
            }
        }
    }

    // Validate chunk offset table bounds & per-part monotonicity (B8/B9).
    let table_bytes = total_chunks
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("exr_chunk_table_bytes", Some(total_chunks), Some(8)))?;
    if !is_complete {
        return Ok(preflight_openexr_report(
            first_dims,
            metadata_bytes,
            guard.steps(),
        ));
    }
    if (cur.remaining() as u64) < table_bytes {
        return Err(ImgError::malformed_bounds(
            "truncated OpenEXR chunk offset table",
            Some(cur.stream_offset()),
            table_bytes,
            cur.remaining() as u64,
        ));
    }
    let table_end = cur.stream_offset().saturating_add(table_bytes);
    for (chunk_count, increasing_y) in parts {
        let mut prev_chunk_off = 0u64;
        for idx in 0..chunk_count {
            let off = cur.read_u64_le()?;
            if off < table_end
                || off >= src.len() as u64
                || (increasing_y && idx > 0 && off <= prev_chunk_off)
            {
                return Err(ImgError::malformed(
                    format!("corrupt OpenEXR chunk offset {off} at chunk {idx}"),
                    Some(cur.stream_offset()),
                ));
            }
            prev_chunk_off = off;
        }
    }

    Ok(preflight_openexr_report(
        first_dims,
        metadata_bytes,
        guard.steps(),
    ))
}

fn read_c_string_bounded(cur: &mut SafeCursor<'_>, max_len: usize) -> ImgResult<Vec<u8>> {
    let mut out = Vec::new();
    for _ in 0..=max_len {
        let b = cur.read_u8()?;
        if b == 0 {
            return Ok(out);
        }
        out.push(b);
    }
    Err(ImgError::malformed(
        "unterminated OpenEXR header string",
        Some(cur.stream_offset()),
    ))
}

fn preflight_jxl(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if src.starts_with(&[
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ]) {
        let mut cur = SafeCursor::new(src);
        let mut guard = CycleGuard::from_budget(budget);
        let mut state = IsobmffScanState {
            saw_ftyp: true,
            ..IsobmffScanState::default()
        };
        scan_isobmff_boxes(&mut cur, budget, &mut guard, &mut state, is_complete)?;
        return Ok(PreflightReport {
            container: ContainerKind::Jxl,
            width: state.width,
            height: state.height,
            estimated_live_bytes: state.estimated_live_bytes,
            frames: state.frames.max(1),
            progressive_scans: 0,
            metadata_bytes: state.metadata_bytes,
            chunks_or_boxes_inspected: guard.steps(),
            orientation: None,
            has_gain_map: false,
        });
    }
    preflight_jxl_codestream(src, budget)
}

fn preflight_jxl_codestream(src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport> {
    if src.len() < 4 || !src.starts_with(&[0xFF, 0x0A]) {
        return Err(ImgError::malformed(
            "truncated or invalid JXL codestream",
            Some(0),
        ));
    }
    let mut br = LsbBitReader::new(&src[2..]);
    let div8 = br.read_bits(1)? == 1;
    let height = if div8 {
        (br.read_bits(5)? + 1) * 8
    } else {
        read_jxl_u32(&mut br, [9, 13, 18, 30], [1, 1, 1, 1])?
    };
    let ratio = br.read_bits(3)?;
    let width = match ratio {
        0 => {
            if div8 {
                (br.read_bits(5)? + 1) * 8
            } else {
                read_jxl_u32(&mut br, [9, 13, 18, 30], [1, 1, 1, 1])?
            }
        }
        1 => height,
        2 => (u64::from(height) * 12 / 10) as u32,
        3 => (u64::from(height) * 4 / 3) as u32,
        4 => (u64::from(height) * 3 / 2) as u32,
        5 => (u64::from(height) * 16 / 9) as u32,
        6 => (u64::from(height) * 5 / 4) as u32,
        7 => u64::from(height).saturating_mul(2).min(u64::from(u32::MAX)) as u32,
        _ => height,
    };

    budget.check_dimensions(width, height)?;
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            ImgError::overflow(
                "jxl_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;

    Ok(PreflightReport {
        container: ContainerKind::Jxl,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: 0,
        chunks_or_boxes_inspected: 1,
        orientation: None,
        has_gain_map: false,
    })
}

fn read_jxl_u32(br: &mut LsbBitReader<'_>, bits: [u8; 4], offsets: [u32; 4]) -> ImgResult<u32> {
    let sel = br.read_bits(2)? as usize;
    let val = br.read_bits(bits[sel])?;
    val.checked_add(offsets[sel]).ok_or_else(|| {
        ImgError::overflow(
            "jxl_u32",
            Some(u64::from(val)),
            Some(u64::from(offsets[sel])),
        )
    })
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

    fn read_bits(&mut self, n: u8) -> ImgResult<u32> {
        let mut out = 0u32;
        for shift in 0..n {
            if self.byte_idx >= self.data.len() {
                return Err(ImgError::malformed(
                    "truncated JXL SizeHeader bitstream",
                    Some(self.byte_idx as u64),
                ));
            }
            let bit = u32::from((self.data[self.byte_idx] >> self.bit_pos) & 1);
            out |= bit << shift;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_idx += 1;
            }
        }
        Ok(out)
    }
}

fn preflight_pnm(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let info = crate::pnm::parse_pnm_header(src, budget)?;
    let sample_bytes = if info.maxval > 255 { 2u64 } else { 1u64 };
    let expected_bytes = u64::from(info.width)
        .checked_mul(u64::from(info.height))
        .and_then(|px| px.checked_mul(u64::from(info.channels)))
        .and_then(|c| c.checked_mul(sample_bytes))
        .ok_or_else(|| {
            ImgError::overflow(
                "pnm_payload_bytes",
                Some(u64::from(info.width)),
                Some(u64::from(info.height)),
            )
        })?;
    budget.check_alloc_bytes(expected_bytes)?;

    if is_complete {
        let min_wire_bytes = match info.kind {
            crate::pnm::PnmKind::P5Gray
            | crate::pnm::PnmKind::P6Rgb
            | crate::pnm::PnmKind::P7Pam => expected_bytes,
            crate::pnm::PnmKind::P4BitmapBinary => u64::from(info.width)
                .div_ceil(8)
                .checked_mul(u64::from(info.height))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "p4_wire_bytes",
                        Some(u64::from(info.width)),
                        Some(u64::from(info.height)),
                    )
                })?,
            crate::pnm::PnmKind::P1BitmapAscii
            | crate::pnm::PnmKind::P2GrayAscii
            | crate::pnm::PnmKind::P3RgbAscii => {
                if expected_bytes > 0 {
                    1
                } else {
                    0
                }
            }
        };
        let available = (src.len().saturating_sub(info.data_offset)) as u64;
        if available < min_wire_bytes {
            return Err(ImgError::malformed_bounds(
                "truncated PNM/PAM raster payload",
                Some(info.data_offset as u64),
                min_wire_bytes,
                available,
            ));
        }
    }
    Ok(PreflightReport {
        container: ContainerKind::Pnm,
        width: Some(info.width),
        height: Some(info.height),
        estimated_live_bytes: expected_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: info.data_offset as u64,
        chunks_or_boxes_inspected: 1,
        orientation: None,
        has_gain_map: false,
    })
}

fn preflight_qoi(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let magic = cur.read_array::<4>()?;
    if &magic != b"qoif" {
        return Err(ImgError::malformed("invalid QOI magic", Some(0)));
    }
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    let channels = cur.read_u8()?;
    let colorspace = cur.read_u8()?;
    if !matches!(channels, 3 | 4) {
        return Err(ImgError::malformed(
            format!("invalid QOI channel count {channels}"),
            Some(12),
        ));
    }
    if colorspace > 1 {
        return Err(ImgError::malformed(
            format!("invalid QOI colorspace {colorspace}"),
            Some(13),
        ));
    }
    budget.check_dimensions(width, height)?;
    let live_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(u64::from(channels)))
        .ok_or_else(|| {
            ImgError::overflow(
                "qoi_live_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    budget.check_alloc_bytes(live_bytes)?;
    budget.check_metadata_bytes(14)?;

    if is_complete && (src.len() < 14 + 8 || src[src.len() - 8..] != [0, 0, 0, 0, 0, 0, 0, 1]) {
        return Err(ImgError::malformed(
            "truncated QOI stream or missing 8-byte end marker",
            Some(src.len() as u64),
        ));
    }

    Ok(PreflightReport {
        container: ContainerKind::Qoi,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: 14,
        chunks_or_boxes_inspected: 1,
        orientation: None,
        has_gain_map: false,
    })
}

fn parse_webp_vp8_dims(payload: &[u8], offset: u64) -> ImgResult<(u32, u32)> {
    if payload.len() < 10 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8 chunk smaller than 10-byte frame header",
            Some(offset),
            10,
            payload.len() as u64,
        ));
    }
    if (payload[0] & 1) != 0 {
        return Err(ImgError::unsupported(
            "WebP VP8 non-keyframe is not supported",
            Some(offset),
        ));
    }
    if payload[3..6] != [0x9D, 0x01, 0x2A] {
        return Err(ImgError::malformed(
            "invalid WebP VP8 keyframe start code",
            Some(offset),
        ));
    }
    let width = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
    let height = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
    Ok((width, height))
}

fn parse_webp_vp8l_header(payload: &[u8], offset: u64) -> ImgResult<(u32, u32, bool)> {
    if payload.len() < 5 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8L chunk smaller than 5-byte header",
            Some(offset),
            5,
            payload.len() as u64,
        ));
    }
    if payload[0] != 0x2F {
        return Err(ImgError::malformed(
            "invalid WebP VP8L signature",
            Some(offset),
        ));
    }
    let header = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let version = header >> 29;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported WebP VP8L version {version}"),
            Some(offset),
        ));
    }
    let width = (header & 0x3FFF) + 1;
    let height = ((header >> 14) & 0x3FFF) + 1;
    let has_alpha = ((header >> 28) & 1) != 0;
    Ok((width, height, has_alpha))
}

fn validate_webp_inner_bitstream(
    fourcc: &[u8; 4],
    payload: &[u8],
    offset: u64,
    expected_w: u32,
    expected_h: u32,
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    match fourcc {
        b"VP8 " => {
            if !is_complete && payload.len() < 10 {
                return Ok(());
            }
            let (iw, ih) = parse_webp_vp8_dims(payload, offset)?;
            budget.check_dimensions(iw, ih)?;
            if (iw, ih) != (expected_w, expected_h) {
                return Err(ImgError::malformed(
                    format!(
                        "WebP inner VP8 dimensions {iw}x{ih} do not match container/frame {expected_w}x{expected_h}"
                    ),
                    Some(offset),
                ));
            }
        }
        b"VP8L" => {
            if !is_complete && payload.len() < 5 {
                return Ok(());
            }
            let (iw, ih, _) = parse_webp_vp8l_header(payload, offset)?;
            budget.check_dimensions(iw, ih)?;
            if (iw, ih) != (expected_w, expected_h) {
                return Err(ImgError::malformed(
                    format!(
                        "WebP inner VP8L dimensions {iw}x{ih} do not match container/frame {expected_w}x{expected_h}"
                    ),
                    Some(offset),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn preflight_webp(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let mut cur = SafeCursor::new(src);
    let riff = cur.read_array::<4>()?;
    let riff_size = cur.read_u32_le()?;
    let webp = cur.read_array::<4>()?;
    if &riff != b"RIFF" || &webp != b"WEBP" {
        return Err(ImgError::malformed(
            "invalid WebP RIFF/WEBP header",
            Some(0),
        ));
    }
    if riff_size < 4 {
        return Err(ImgError::malformed_bounds(
            "WebP RIFF chunk size smaller than 4-byte WEBP form type",
            Some(4),
            4,
            u64::from(riff_size),
        ));
    }
    if is_complete && (u64::from(riff_size) + 8) > src.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated WebP RIFF payload",
            Some(4),
            u64::from(riff_size) + 8,
            src.len() as u64,
        ));
    }

    let mut guard = CycleGuard::from_budget(budget);
    if !is_complete && cur.remaining() < 8 {
        return Ok(PreflightReport {
            container: ContainerKind::Webp,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 0,
            orientation: None,
            has_gain_map: false,
        });
    }

    guard.visit_offset(cur.stream_offset())?;
    let first_fourcc = cur.read_array::<4>()?;
    let first_size = cur.read_u32_le()?;
    let first_size_u64 = u64::from(first_size);
    budget.check_chunk_bytes(first_size_u64)?;

    match &first_fourcc {
        b"VP8 " => {
            if first_size < 10 {
                return Err(ImgError::malformed_bounds(
                    "WebP VP8 chunk smaller than 10-byte frame header",
                    Some(cur.stream_offset()),
                    10,
                    first_size_u64,
                ));
            }
            if is_complete && (cur.remaining() as u64) < first_size_u64 {
                return Err(ImgError::malformed_bounds(
                    "truncated WebP VP8 chunk",
                    Some(cur.stream_offset()),
                    first_size_u64,
                    cur.remaining() as u64,
                ));
            }
            if !is_complete && cur.remaining() < 10 {
                return Ok(PreflightReport {
                    container: ContainerKind::Webp,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: guard.steps(),
                    orientation: None,
                    has_gain_map: false,
                });
            }
            let header = cur.read_array::<10>()?;
            let (width, height) = parse_webp_vp8_dims(&header, cur.stream_offset())?;
            budget.check_dimensions(width, height)?;
            let live_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(3))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "webp_live_bytes",
                        Some(u64::from(width)),
                        Some(u64::from(height)),
                    )
                })?;
            budget.check_alloc_bytes(live_bytes)?;
            Ok(PreflightReport {
                container: ContainerKind::Webp,
                width: Some(width),
                height: Some(height),
                estimated_live_bytes: live_bytes,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: guard.steps(),
                orientation: None,
                has_gain_map: false,
            })
        }
        b"VP8L" => {
            if first_size < 5 {
                return Err(ImgError::malformed_bounds(
                    "WebP VP8L chunk smaller than 5-byte header",
                    Some(cur.stream_offset()),
                    5,
                    first_size_u64,
                ));
            }
            if is_complete && (cur.remaining() as u64) < first_size_u64 {
                return Err(ImgError::malformed_bounds(
                    "truncated WebP VP8L chunk",
                    Some(cur.stream_offset()),
                    first_size_u64,
                    cur.remaining() as u64,
                ));
            }
            if !is_complete && cur.remaining() < 5 {
                return Ok(PreflightReport {
                    container: ContainerKind::Webp,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: guard.steps(),
                    orientation: None,
                    has_gain_map: false,
                });
            }
            let header = cur.read_array::<5>()?;
            let (width, height, has_alpha) = parse_webp_vp8l_header(&header, cur.stream_offset())?;
            budget.check_dimensions(width, height)?;
            let bpp = if has_alpha { 4u64 } else { 3u64 };
            let live_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(bpp))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "webp_live_bytes",
                        Some(u64::from(width)),
                        Some(u64::from(height)),
                    )
                })?;
            budget.check_alloc_bytes(live_bytes)?;
            Ok(PreflightReport {
                container: ContainerKind::Webp,
                width: Some(width),
                height: Some(height),
                estimated_live_bytes: live_bytes,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: guard.steps(),
                orientation: None,
                has_gain_map: false,
            })
        }
        b"VP8X" => {
            if first_size != 10 {
                return Err(ImgError::malformed_bounds(
                    "WebP VP8X chunk must be 10 bytes",
                    Some(cur.stream_offset()),
                    10,
                    first_size_u64,
                ));
            }
            if !is_complete && cur.remaining() < 10 {
                return Ok(PreflightReport {
                    container: ContainerKind::Webp,
                    width: None,
                    height: None,
                    estimated_live_bytes: 0,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: guard.steps(),
                    orientation: None,
                    has_gain_map: false,
                });
            }
            let flags = cur.read_u32_le()?;
            let has_alpha = (flags & 0x10) != 0;
            let is_anim = (flags & 0x02) != 0;
            let w_bytes = cur.read_array::<3>()?;
            let h_bytes = cur.read_array::<3>()?;
            let width = (u32::from(w_bytes[0])
                | (u32::from(w_bytes[1]) << 8)
                | (u32::from(w_bytes[2]) << 16))
                + 1;
            let height = (u32::from(h_bytes[0])
                | (u32::from(h_bytes[1]) << 8)
                | (u32::from(h_bytes[2]) << 16))
                + 1;
            budget.check_dimensions(width, height)?;
            let bpp = if has_alpha || is_anim { 4u64 } else { 3u64 };
            let live_bytes = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(bpp))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "webp_live_bytes",
                        Some(u64::from(width)),
                        Some(u64::from(height)),
                    )
                })?;
            budget.check_alloc_bytes(live_bytes)?;

            let mut metadata_bytes = 0u64;
            let mut frames = 0u32;
            let mut saw_image_data = false;
            let mut orientation: Option<Orientation> = None;

            let max_end = u64::from(riff_size).saturating_add(8).min(src.len() as u64);
            while cur.stream_offset() < max_end {
                let avail_in_riff = max_end.saturating_sub(cur.stream_offset());
                if avail_in_riff < 8 {
                    if !is_complete {
                        break;
                    }
                    return Err(ImgError::malformed_bounds(
                        "truncated WebP subchunk header",
                        Some(cur.stream_offset()),
                        8,
                        avail_in_riff,
                    ));
                }
                guard.visit_offset(cur.stream_offset())?;
                let fourcc = cur.read_array::<4>()?;
                let size = cur.read_u32_le()?;
                let size_u64 = u64::from(size);
                budget.check_chunk_bytes(size_u64)?;
                if matches!(&fourcc, b"ICCP" | b"EXIF" | b"XMP ") {
                    metadata_bytes = metadata_bytes.checked_add(size_u64).ok_or_else(|| {
                        ImgError::overflow(
                            "webp_metadata_bytes",
                            Some(metadata_bytes),
                            Some(size_u64),
                        )
                    })?;
                    budget.check_metadata_bytes(metadata_bytes)?;
                }
                let payload_avail = max_end.saturating_sub(cur.stream_offset());
                if payload_avail < size_u64 {
                    if !is_complete {
                        break;
                    }
                    return Err(ImgError::malformed_bounds(
                        "truncated WebP subchunk",
                        Some(cur.stream_offset()),
                        size_u64,
                        payload_avail,
                    ));
                }
                let padded = size_u64 + (size_u64 & 1);
                let payload_off = cur.stream_offset() as usize;
                let payload_slice = &src[payload_off..payload_off + size_u64 as usize];
                if &fourcc == b"EXIF" && orientation.is_none() {
                    orientation =
                        crate::exif::parse_exif_orientation(payload_slice, budget.max_ifd_entries);
                }
                match &fourcc {
                    b"ANMF" => {
                        if size < 16 {
                            return Err(ImgError::malformed_bounds(
                                "WebP ANMF chunk smaller than 16-byte frame header",
                                Some(cur.stream_offset()),
                                16,
                                size_u64,
                            ));
                        }
                        frames = frames.saturating_add(1);
                        budget.check_frames(frames)?;
                        let header_slice = &payload_slice[..16];
                        let fx = (u32::from(header_slice[0])
                            | (u32::from(header_slice[1]) << 8)
                            | (u32::from(header_slice[2]) << 16))
                            * 2;
                        let fy = (u32::from(header_slice[3])
                            | (u32::from(header_slice[4]) << 8)
                            | (u32::from(header_slice[5]) << 16))
                            * 2;
                        let fw = (u32::from(header_slice[6])
                            | (u32::from(header_slice[7]) << 8)
                            | (u32::from(header_slice[8]) << 16))
                            + 1;
                        let fh = (u32::from(header_slice[9])
                            | (u32::from(header_slice[10]) << 8)
                            | (u32::from(header_slice[11]) << 16))
                            + 1;
                        budget.check_dimensions(fw, fh)?;
                        if fx.checked_add(fw).is_none_or(|x| x > width)
                            || fy.checked_add(fh).is_none_or(|y| y > height)
                        {
                            return Err(ImgError::malformed(
                                "WebP ANMF frame rectangle exceeds canvas bounds",
                                Some(cur.stream_offset()),
                            ));
                        }
                        // Inspect nested frame bitstream ([ALPH +] VP8 / VP8L) before decoder runs.
                        let mut anmf_pos = 16usize;
                        if payload_slice.len().saturating_sub(anmf_pos) >= 8 {
                            let sub_tag: [u8; 4] = payload_slice[anmf_pos..anmf_pos + 4]
                                .try_into()
                                .unwrap_or([0; 4]);
                            let sub_len = u32::from_le_bytes([
                                payload_slice[anmf_pos + 4],
                                payload_slice[anmf_pos + 5],
                                payload_slice[anmf_pos + 6],
                                payload_slice[anmf_pos + 7],
                            ]);
                            let sub_len_u64 = u64::from(sub_len);
                            budget.check_chunk_bytes(sub_len_u64)?;
                            anmf_pos += 8;
                            let sub_avail = payload_slice.len().saturating_sub(anmf_pos);
                            let sub_padded =
                                (sub_len as usize).saturating_add((sub_len as usize) & 1);
                            if (sub_avail as u64) < sub_len_u64 {
                                if is_complete {
                                    return Err(ImgError::malformed_bounds(
                                        "truncated WebP ANMF nested frame chunk",
                                        Some(cur.stream_offset() + anmf_pos as u64),
                                        sub_len_u64,
                                        sub_avail as u64,
                                    ));
                                }
                            } else if &sub_tag == b"ALPH" {
                                anmf_pos = anmf_pos.saturating_add(sub_padded);
                                if payload_slice.len().saturating_sub(anmf_pos) >= 8 {
                                    let img_tag: [u8; 4] = payload_slice[anmf_pos..anmf_pos + 4]
                                        .try_into()
                                        .unwrap_or([0; 4]);
                                    let img_len = u32::from_le_bytes([
                                        payload_slice[anmf_pos + 4],
                                        payload_slice[anmf_pos + 5],
                                        payload_slice[anmf_pos + 6],
                                        payload_slice[anmf_pos + 7],
                                    ]);
                                    budget.check_chunk_bytes(u64::from(img_len))?;
                                    if &img_tag != b"VP8 " {
                                        return Err(ImgError::malformed(
                                            "WebP ANMF ALPH must be followed by VP8 chunk",
                                            Some(cur.stream_offset() + anmf_pos as u64),
                                        ));
                                    }
                                    anmf_pos += 8;
                                    let img_avail = payload_slice.len().saturating_sub(anmf_pos);
                                    if (img_avail as u64) < u64::from(img_len) {
                                        if is_complete {
                                            return Err(ImgError::malformed_bounds(
                                                "truncated WebP ANMF VP8 chunk after ALPH",
                                                Some(cur.stream_offset() + anmf_pos as u64),
                                                u64::from(img_len),
                                                img_avail as u64,
                                            ));
                                        }
                                    } else {
                                        validate_webp_inner_bitstream(
                                            &img_tag,
                                            &payload_slice[anmf_pos..anmf_pos + img_len as usize],
                                            cur.stream_offset() + anmf_pos as u64,
                                            fw,
                                            fh,
                                            is_complete,
                                            budget,
                                        )?;
                                    }
                                } else if is_complete {
                                    return Err(ImgError::malformed(
                                        "WebP ANMF ALPH missing following VP8 chunk",
                                        Some(cur.stream_offset() + anmf_pos as u64),
                                    ));
                                }
                            } else {
                                validate_webp_inner_bitstream(
                                    &sub_tag,
                                    &payload_slice[anmf_pos..anmf_pos + sub_len as usize],
                                    cur.stream_offset() + anmf_pos as u64,
                                    fw,
                                    fh,
                                    is_complete,
                                    budget,
                                )?;
                            }
                        } else if is_complete {
                            return Err(ImgError::malformed(
                                "WebP ANMF missing nested frame chunk",
                                Some(cur.stream_offset()),
                            ));
                        }
                        saw_image_data = true;
                    }
                    b"VP8 " | b"VP8L" => {
                        validate_webp_inner_bitstream(
                            &fourcc,
                            payload_slice,
                            cur.stream_offset(),
                            width,
                            height,
                            is_complete,
                            budget,
                        )?;
                        saw_image_data = true;
                    }
                    _ => {}
                }
                let advance = usize::try_from(padded.min(payload_avail))
                    .map_err(|_| ImgError::overflow("webp_chunk_advance", Some(padded), None))?;
                cur.skip(advance)?;
            }

            if is_complete && !saw_image_data {
                return Err(ImgError::malformed(
                    "WebP VP8X container missing VP8/VP8L/ANMF image data",
                    Some(cur.stream_offset()),
                ));
            }

            Ok(PreflightReport {
                container: ContainerKind::Webp,
                width: Some(width),
                height: Some(height),
                estimated_live_bytes: live_bytes,
                frames: frames.max(1),
                progressive_scans: 0,
                metadata_bytes,
                chunks_or_boxes_inspected: guard.steps(),
                orientation,
                has_gain_map: false,
            })
        }
        other => Err(ImgError::malformed(
            format!("unexpected WebP first chunk {other:?}"),
            Some(12),
        )),
    }
}

/// Hard cap on tracked `iref` edges during preflight so live memory stays strictly `< 64 KiB`.
const MAX_PREFLIGHT_IREF_EDGES: usize = 2_048;

fn check_isobmff_iref(
    payload: &mut SafeCursor<'_>,
    iref_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    state: &mut IsobmffScanState,
) -> ImgResult<()> {
    if payload.remaining() < 4 {
        return Err(ImgError::malformed(
            "truncated ISOBMFF iref FullBox header",
            Some(iref_offset),
        ));
    }
    let version = payload.read_u8()?;
    let _flags = payload.read_array::<3>()?;
    if version > 1 {
        return Err(ImgError::malformed(
            format!("unsupported ISOBMFF iref version {version}"),
            Some(iref_offset),
        ));
    }
    state.iref_offset = iref_offset;
    while !payload.is_empty() {
        let ref_offset = payload.stream_offset();
        let size32 = payload.read_u32_be()?;
        let ref_type = payload.read_array::<4>()?;
        let (box_size, header_bytes) = if size32 == 1 {
            (payload.read_u64_be()?, 16u64)
        } else if size32 == 0 {
            let rem = (payload.remaining() as u64).checked_add(8).ok_or_else(|| {
                ImgError::overflow(
                    "iref_eof_box_size",
                    Some(payload.remaining() as u64),
                    Some(8),
                )
            })?;
            (rem, 8u64)
        } else {
            (u64::from(size32), 8u64)
        };
        let _end = guard.enter_box(ref_offset, box_size, header_bytes)?;
        let body_u64 = box_size - header_bytes;
        if (payload.remaining() as u64) < body_u64 {
            guard.leave();
            return Err(ImgError::malformed_bounds(
                "truncated ISOBMFF iref entry payload",
                Some(ref_offset),
                body_u64,
                payload.remaining() as u64,
            ));
        }
        let body_len = usize::try_from(body_u64)
            .map_err(|_| ImgError::overflow("iref_body_usize", Some(body_u64), None))?;
        let mut entry = payload.sub_cursor(body_len)?;
        let from_id = if version == 0 {
            u32::from(entry.read_u16_be()?)
        } else {
            entry.read_u32_be()?
        };
        let ref_count = entry.read_u16_be()?;
        state.total_iref_refs = state
            .total_iref_refs
            .checked_add(u32::from(ref_count))
            .ok_or_else(|| {
                ImgError::budget_exceeded(
                    BudgetKind::IfdEntries,
                    u64::from(budget.max_ifd_entries),
                    u64::from(u32::MAX),
                )
            })?;
        budget.check_ifd_entries(state.total_iref_refs)?;
        for _ in 0..ref_count {
            let to_id = if version == 0 {
                u32::from(entry.read_u16_be()?)
            } else {
                entry.read_u32_be()?
            };
            if from_id == to_id {
                let step = guard.steps();
                let depth = guard.depth();
                guard.leave();
                return Err(ImgError::CycleDetected {
                    offset: ref_offset,
                    step,
                    depth,
                    limit: Some(u64::from(budget.max_recursion_depth)),
                });
            }
            // Track `dimg` and `auxl` separately so valid premultiplied AVIFs
            // (`auxl: alpha -> primary` plus `prem: primary -> alpha`) are not flagged.
            // Fail closed past `MAX_PREFLIGHT_IREF_EDGES` even if a caller raises
            // `max_ifd_entries`, keeping preflight memory strictly `< 64 KiB`.
            let edge_list = match &ref_type {
                b"dimg" => Some(&mut state.dimg_edges),
                b"auxl" => Some(&mut state.auxl_edges),
                _ => None,
            };
            if let Some(list) = edge_list {
                if list.len() >= MAX_PREFLIGHT_IREF_EDGES {
                    guard.leave();
                    return Err(ImgError::budget_exceeded_at(
                        BudgetKind::IfdEntries,
                        MAX_PREFLIGHT_IREF_EDGES as u64,
                        (list.len() as u64).saturating_add(1),
                        ref_offset,
                        "ISOBMFF iref edge count exceeds preflight tracking cap",
                    ));
                }
                list.push((from_id, to_id));
            }
        }
        guard.leave();
        if size32 == 0 {
            break;
        }
    }
    Ok(())
}

/// Iterative 3-color DFS over a bounded directed edge list to reject `iref` cycles and
/// chains deeper than `max_depth` without recursive stack growth.
fn check_iref_acyclic(
    edges: &mut Vec<(u32, u32)>,
    max_depth: u32,
    offset: u64,
    base_step: u64,
) -> ImgResult<()> {
    if edges.is_empty() {
        return Ok(());
    }
    libimg_core::sort_unstable_compact(edges);
    edges.dedup();

    // Compact table of unique source nodes with their `(start, end)` slice in `edges`
    // (`edges.len() <= MAX_PREFLIGHT_IREF_EDGES <= u16::MAX`).
    let mut sources: Vec<(u32, u16, u16)> = Vec::new();
    let mut i = 0usize;
    while i < edges.len() {
        let from = edges[i].0;
        let start = i;
        while i < edges.len() && edges[i].0 == from {
            i += 1;
        }
        sources.push((from, start as u16, i as u16));
    }

    // 0 = unvisited, 1 = on active stack, 2 = finished.
    let mut color = vec![0u8; sources.len()];
    // Longest source-node chain starting at each node (1 = points only to leaves),
    // memoized so decreasing-ID chains cannot bypass `max_depth` via `color == 2`.
    let mut height = vec![1u16; sources.len()];
    let mut stack: Vec<(usize, u16)> = Vec::new();
    let mut step = base_step;

    for root in 0..sources.len() {
        if color[root] != 0 {
            continue;
        }
        color[root] = 1;
        stack.push((root, sources[root].1));
        while let Some((node_idx, edge_idx)) = stack.last_mut() {
            let cur_node = *node_idx;
            let end = sources[cur_node].2;
            if *edge_idx >= end {
                color[cur_node] = 2;
                let child_h = height[cur_node];
                stack.pop();
                if let Some(&(parent_idx, _)) = stack.last() {
                    let cand = child_h.saturating_add(1);
                    if u32::from(cand) > max_depth {
                        return Err(ImgError::budget_exceeded_at(
                            BudgetKind::RecursionDepth,
                            u64::from(max_depth),
                            u64::from(cand),
                            offset,
                            "ISOBMFF iref reference chain exceeds max_recursion_depth",
                        ));
                    }
                    height[parent_idx] = height[parent_idx].max(cand);
                }
                continue;
            }
            let to_id = edges[*edge_idx as usize].1;
            *edge_idx += 1;
            step = step.saturating_add(1);
            if let Ok(next_idx) = sources.binary_search_by_key(&to_id, |&(id, _, _)| id) {
                match color[next_idx] {
                    1 => {
                        return Err(ImgError::CycleDetected {
                            offset,
                            step,
                            depth: stack.len() as u32,
                            limit: Some(u64::from(max_depth)),
                        });
                    }
                    0 => {
                        let next_depth = (stack.len() as u32).saturating_add(1);
                        if next_depth > max_depth {
                            return Err(ImgError::budget_exceeded_at(
                                BudgetKind::RecursionDepth,
                                u64::from(max_depth),
                                u64::from(next_depth),
                                offset,
                                "ISOBMFF iref reference chain exceeds max_recursion_depth",
                            ));
                        }
                        color[next_idx] = 1;
                        stack.push((next_idx, sources[next_idx].1));
                    }
                    _ => {
                        let child_h = height[next_idx];
                        let chain_depth = (stack.len() as u32).saturating_add(u32::from(child_h));
                        if chain_depth > max_depth {
                            return Err(ImgError::budget_exceeded_at(
                                BudgetKind::RecursionDepth,
                                u64::from(max_depth),
                                u64::from(chain_depth),
                                offset,
                                "ISOBMFF iref reference chain exceeds max_recursion_depth",
                            ));
                        }
                        height[cur_node] = height[cur_node].max(child_h.saturating_add(1));
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// BMP, TGA, Radiance HDR, and ICO header parsers & preflight guards
// ============================================================================

/// BMP compression mode validated during preflight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BmpCompression {
    Rgb,
    Rle8,
    Rle4,
    Bitfields,
    AlphaBitfields,
}

/// Validated BMP DIB header shared between [`preflight_bmp`], [`preflight_ico`], and `bmp_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BmpDibHeader {
    pub width: u32,
    pub height: u32,
    pub bpp: u16,
    pub compression: BmpCompression,
    pub palette_offset: usize,
    pub palette_entry_size: usize,
    pub palette_count: u32,
    pub explicit_clr_used: bool,
    pub has_alpha: bool,
    pub row_stride: u64,
    pub metadata_bytes: u64,
    #[cfg(feature = "bmp")]
    pub top_down: bool,
    #[cfg(feature = "bmp")]
    pub masks: [u32; 4],
}

fn validate_bmp_mask(mask: u32, bpp: u16, offset: u64) -> ImgResult<()> {
    if mask == 0 {
        return Ok(());
    }
    if bpp == 16 && mask > 0xFFFF {
        return Err(ImgError::malformed(
            format!("16-bpp BMP bitfield mask 0x{mask:08X} exceeds 16 bits"),
            Some(offset),
        ));
    }
    let shifted = mask >> mask.trailing_zeros();
    if shifted & shifted.wrapping_add(1) != 0 {
        return Err(ImgError::malformed(
            format!("non-contiguous BMP bitfield mask 0x{mask:08X}"),
            Some(offset),
        ));
    }
    Ok(())
}

/// Parse and validate a BMP DIB header starting at `dib[0]` (stream offset `base_offset`).
///
/// When `is_ico` is `true`, the DIB stores doubled height (`2 * h` for XOR + AND masks) and must
/// be strictly positive and even; the returned `height` is the single-image height `h`.
pub(crate) fn parse_bmp_dib_header(
    dib: &[u8],
    base_offset: u64,
    is_ico: bool,
    budget: &ResourceBudget,
) -> ImgResult<BmpDibHeader> {
    let mut cur = SafeCursor::with_base_offset(dib, base_offset);
    let dib_size = cur.read_u32_le()?;
    if !matches!(dib_size, 12 | 40 | 52 | 56 | 108 | 124) {
        if dib_size < 12 {
            return Err(ImgError::malformed_bounds(
                "BMP DIB header size too small",
                Some(base_offset),
                12,
                u64::from(dib_size),
            ));
        }
        return Err(ImgError::unsupported(
            format!("unsupported BMP DIB header size {dib_size}"),
            Some(base_offset),
        ));
    }
    let dib_len = dib_size as usize;
    if dib.len() < dib_len {
        return Err(ImgError::malformed_bounds(
            "truncated BMP DIB header",
            Some(base_offset),
            u64::from(dib_size),
            dib.len() as u64,
        ));
    }

    let (
        width,
        height,
        top_down,
        bpp,
        compression,
        clr_used,
        palette_entry_size,
        mut metadata_bytes,
    ) = if dib_size == 12 {
        let w = u32::from(cur.read_u16_le()?);
        let raw_h = u32::from(cur.read_u16_le()?);
        let planes = cur.read_u16_le()?;
        let bpp = cur.read_u16_le()?;
        if planes != 1 {
            return Err(ImgError::malformed(
                format!("invalid BMP planes count {planes} (expected 1)"),
                Some(base_offset + 8),
            ));
        }
        let h = if is_ico {
            if raw_h == 0 || raw_h % 2 != 0 {
                return Err(ImgError::malformed(
                    format!("ICO BMP DIB height must be positive and even, got {raw_h}"),
                    Some(base_offset + 6),
                ));
            }
            raw_h / 2
        } else {
            raw_h
        };
        (w, h, false, bpp, BmpCompression::Rgb, 0u32, 3usize, 0u64)
    } else {
        let raw_w = cur.read_i32_le()?;
        let raw_h = cur.read_i32_le()?;
        let planes = cur.read_u16_le()?;
        let bpp = cur.read_u16_le()?;
        let comp_raw = cur.read_u32_le()?;
        let _image_size = cur.read_u32_le()?;
        let _x_ppm = cur.read_i32_le()?;
        let _y_ppm = cur.read_i32_le()?;
        let clr_used = cur.read_u32_le()?;
        let _clr_important = cur.read_u32_le()?;

        if raw_w <= 0 {
            return Err(ImgError::malformed(
                format!("BMP width must be strictly positive, got {raw_w}"),
                Some(base_offset + 4),
            ));
        }
        let (h, top_down) = if is_ico {
            if raw_h <= 0 || raw_h % 2 != 0 {
                return Err(ImgError::malformed(
                    format!("ICO BMP DIB height must be positive and even, got {raw_h}"),
                    Some(base_offset + 8),
                ));
            }
            ((raw_h as u32) / 2, false)
        } else {
            if raw_h == 0 {
                return Err(ImgError::malformed(
                    "BMP height must be non-zero",
                    Some(base_offset + 8),
                ));
            }
            let abs_h = raw_h.checked_abs().ok_or_else(|| {
                ImgError::overflow("bmp_height_abs", Some(raw_h as u32 as u64), None)
            })?;
            (abs_h as u32, raw_h < 0)
        };
        if planes != 1 {
            return Err(ImgError::malformed(
                format!("invalid BMP planes count {planes} (expected 1)"),
                Some(base_offset + 12),
            ));
        }
        let compression = match comp_raw {
            0 => BmpCompression::Rgb,
            1 => BmpCompression::Rle8,
            2 => BmpCompression::Rle4,
            3 => BmpCompression::Bitfields,
            6 => BmpCompression::AlphaBitfields,
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported BMP compression mode {other}"),
                    Some(base_offset + 16),
                ));
            }
        };
        let meta = if dib_size == 124 {
            let profile_size = u32::from_le_bytes([dib[116], dib[117], dib[118], dib[119]]);
            u64::from(profile_size)
        } else {
            0
        };
        (
            raw_w as u32,
            h,
            top_down,
            bpp,
            compression,
            clr_used,
            4usize,
            meta,
        )
    };

    if !matches!(bpp, 1 | 4 | 8 | 16 | 24 | 32) {
        return Err(ImgError::malformed(
            format!("invalid or unsupported BMP bit count {bpp}"),
            Some(base_offset),
        ));
    }
    match compression {
        BmpCompression::Rgb => {}
        BmpCompression::Rle8 => {
            if bpp != 8 || top_down || is_ico {
                return Err(ImgError::malformed(
                    "BMP BI_RLE8 requires bottom-up 8-bpp standalone BMP",
                    Some(base_offset + 16),
                ));
            }
        }
        BmpCompression::Rle4 => {
            if bpp != 4 || top_down || is_ico {
                return Err(ImgError::malformed(
                    "BMP BI_RLE4 requires bottom-up 4-bpp standalone BMP",
                    Some(base_offset + 16),
                ));
            }
        }
        BmpCompression::Bitfields | BmpCompression::AlphaBitfields => {
            if !matches!(bpp, 16 | 32) {
                return Err(ImgError::malformed(
                    format!("BMP BI_BITFIELDS requires 16 or 32 bpp, got {bpp}"),
                    Some(base_offset + 16),
                ));
            }
        }
    }

    // Reject palette bombs (biClrUsed > 256, or > 1<<bpp for indexed formats).
    let (palette_count, explicit_clr_used) = if bpp <= 8 {
        let max_pal = 1u32 << bpp;
        if clr_used > max_pal {
            return Err(ImgError::malformed_bounds(
                "BMP biClrUsed exceeds maximum palette entries for bit depth",
                Some(base_offset + 32),
                u64::from(max_pal),
                u64::from(clr_used),
            ));
        }
        if clr_used == 0 {
            (max_pal, false)
        } else {
            (clr_used, true)
        }
    } else {
        if clr_used > 256 {
            return Err(ImgError::malformed_bounds(
                "BMP biClrUsed exceeds 256-entry palette cap",
                Some(base_offset + 32),
                256,
                u64::from(clr_used),
            ));
        }
        (clr_used, clr_used > 0)
    };

    let mut palette_offset = dib_len;
    let masks = match compression {
        BmpCompression::Bitfields | BmpCompression::AlphaBitfields => {
            let need_alpha_ext = compression == BmpCompression::AlphaBitfields;
            let (r, g, b, a) = if dib_size == 40 {
                let extra = if need_alpha_ext { 16usize } else { 12usize };
                if dib.len() < 40 + extra {
                    return Err(ImgError::malformed_bounds(
                        "truncated BMP bitfield masks",
                        Some(base_offset + 40),
                        (40 + extra) as u64,
                        dib.len() as u64,
                    ));
                }
                palette_offset = 40 + extra;
                let r = u32::from_le_bytes([dib[40], dib[41], dib[42], dib[43]]);
                let g = u32::from_le_bytes([dib[44], dib[45], dib[46], dib[47]]);
                let b = u32::from_le_bytes([dib[48], dib[49], dib[50], dib[51]]);
                let a = if need_alpha_ext {
                    u32::from_le_bytes([dib[52], dib[53], dib[54], dib[55]])
                } else {
                    0
                };
                (r, g, b, a)
            } else if dib_size == 52 {
                let r = u32::from_le_bytes([dib[40], dib[41], dib[42], dib[43]]);
                let g = u32::from_le_bytes([dib[44], dib[45], dib[46], dib[47]]);
                let b = u32::from_le_bytes([dib[48], dib[49], dib[50], dib[51]]);
                (r, g, b, 0)
            } else {
                let r = u32::from_le_bytes([dib[40], dib[41], dib[42], dib[43]]);
                let g = u32::from_le_bytes([dib[44], dib[45], dib[46], dib[47]]);
                let b = u32::from_le_bytes([dib[48], dib[49], dib[50], dib[51]]);
                let a = u32::from_le_bytes([dib[52], dib[53], dib[54], dib[55]]);
                (r, g, b, a)
            };
            for m in [r, g, b, a] {
                validate_bmp_mask(m, bpp, base_offset + 40)?;
            }
            [r, g, b, a]
        }
        BmpCompression::Rgb if bpp == 16 => [0x7C00, 0x03E0, 0x001F, 0],
        BmpCompression::Rgb if bpp == 32 => [
            0x00FF_0000,
            0x0000_FF00,
            0x0000_00FF,
            if is_ico { 0xFF00_0000 } else { 0 },
        ],
        _ => [0, 0, 0, 0],
    };

    let has_alpha = is_ico || masks[3] != 0;
    let palette_bytes = u64::from(palette_count) * (palette_entry_size as u64);
    metadata_bytes = metadata_bytes.saturating_add(palette_bytes);
    budget.check_metadata_bytes(metadata_bytes)?;

    let pixels = budget.check_dimensions(width, height)?;
    let out_bpp = if has_alpha { 4u64 } else { 3u64 };
    let live_bytes = pixels
        .checked_mul(out_bpp)
        .ok_or_else(|| ImgError::overflow("bmp_live_bytes", Some(pixels), Some(out_bpp)))?;
    budget.check_alloc_bytes(live_bytes)?;

    let row_bits = u64::from(width)
        .checked_mul(u64::from(bpp))
        .ok_or_else(|| {
            ImgError::overflow("bmp_row_bits", Some(u64::from(width)), Some(u64::from(bpp)))
        })?;
    let row_stride = row_bits
        .div_ceil(32)
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("bmp_row_stride", Some(row_bits), Some(4)))?;

    Ok(BmpDibHeader {
        width,
        height,
        bpp,
        compression,
        palette_offset,
        palette_entry_size,
        palette_count,
        explicit_clr_used,
        has_alpha,
        row_stride,
        metadata_bytes,
        #[cfg(feature = "bmp")]
        top_down,
        #[cfg(feature = "bmp")]
        masks,
    })
}

fn preflight_bmp(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if src.len() < 18 {
        if !is_complete {
            return Ok(PreflightReport {
                container: ContainerKind::Bmp,
                width: None,
                height: None,
                estimated_live_bytes: 0,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: 0,
                orientation: None,
                has_gain_map: false,
            });
        }
        return Err(ImgError::malformed_bounds(
            "truncated BMP header",
            Some(0),
            18,
            src.len() as u64,
        ));
    }
    if &src[0..2] != b"BM" {
        return Err(ImgError::malformed("invalid BMP signature", Some(0)));
    }
    let data_offset = u64::from(u32::from_le_bytes([src[10], src[11], src[12], src[13]]));
    let dib_size = u32::from_le_bytes([src[14], src[15], src[16], src[17]]);
    if !is_complete && matches!(dib_size, 12 | 40 | 52 | 56 | 108 | 124) {
        let need = 14 + dib_size as usize;
        let need_masks = dib_size == 40
            && src.len() >= 34
            && matches!(
                u32::from_le_bytes([src[30], src[31], src[32], src[33]]),
                3 | 6
            );
        if src.len() < need || (need_masks && src.len() < need + 16) {
            return Ok(PreflightReport {
                container: ContainerKind::Bmp,
                width: None,
                height: None,
                estimated_live_bytes: 0,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: 1,
                orientation: None,
                has_gain_map: false,
            });
        }
    }
    let hdr = parse_bmp_dib_header(&src[14..], 14, false, budget)?;
    let min_data_off = 14u64 + hdr.palette_offset as u64;
    if data_offset < min_data_off {
        return Err(ImgError::malformed_bounds(
            "BMP pixel data offset overlaps header",
            Some(10),
            min_data_off,
            data_offset,
        ));
    }
    if hdr.explicit_clr_used && hdr.bpp <= 8 {
        let needed_pal =
            min_data_off + u64::from(hdr.palette_count) * hdr.palette_entry_size as u64;
        if data_offset < needed_pal {
            return Err(ImgError::malformed_bounds(
                "BMP pixel data offset overlaps declared palette",
                Some(10),
                needed_pal,
                data_offset,
            ));
        }
    }
    let out_bpp = if hdr.has_alpha { 4u64 } else { 3u64 };
    let live_bytes = u64::from(hdr.width) * u64::from(hdr.height) * out_bpp;

    if is_complete {
        if data_offset > src.len() as u64 {
            return Err(ImgError::malformed_bounds(
                "BMP pixel data offset past end of input",
                Some(10),
                src.len() as u64,
                data_offset,
            ));
        }
        let avail = (src.len() as u64) - data_offset;
        match hdr.compression {
            BmpCompression::Rle8 | BmpCompression::Rle4 => {
                if live_bytes > 64 * 1024 {
                    budget.check_decompressed_ratio(avail, live_bytes)?;
                }
            }
            BmpCompression::Rgb | BmpCompression::Bitfields | BmpCompression::AlphaBitfields => {
                let required = hdr
                    .row_stride
                    .checked_mul(u64::from(hdr.height))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "bmp_raw_bytes",
                            Some(hdr.row_stride),
                            Some(u64::from(hdr.height)),
                        )
                    })?;
                if avail < required {
                    return Err(ImgError::malformed_bounds(
                        "truncated BMP pixel payload",
                        Some(data_offset),
                        required,
                        avail,
                    ));
                }
            }
        }
    }

    Ok(PreflightReport {
        container: ContainerKind::Bmp,
        width: Some(hdr.width),
        height: Some(hdr.height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: hdr.metadata_bytes,
        chunks_or_boxes_inspected: 2,
        orientation: None,
        has_gain_map: false,
    })
}

/// Validated TGA 18-byte header shared between [`preflight_tga`] and `tga_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TgaHeader {
    pub width: u32,
    pub height: u32,
    pub is_rle: bool,
    pub bytes_per_src_pixel: usize,
    pub out_channels: usize,
    pub data_offset: usize,
    pub metadata_bytes: u64,
    #[cfg(feature = "tga")]
    pub is_color_mapped: bool,
    #[cfg(feature = "tga")]
    pub is_grayscale: bool,
    #[cfg(feature = "tga")]
    pub cmap_offset: usize,
    #[cfg(feature = "tga")]
    pub cmap_origin: u16,
    #[cfg(feature = "tga")]
    pub cmap_len: u16,
    #[cfg(feature = "tga")]
    pub cmap_depth: u8,
    #[cfg(feature = "tga")]
    pub pixel_depth: u8,
    #[cfg(feature = "tga")]
    pub right_to_left: bool,
    #[cfg(feature = "tga")]
    pub top_to_bottom: bool,
}

pub(crate) fn parse_tga_header(src: &[u8], budget: &ResourceBudget) -> ImgResult<TgaHeader> {
    if src.len() < 18 {
        return Err(ImgError::malformed_bounds(
            "truncated TGA header",
            Some(0),
            18,
            src.len() as u64,
        ));
    }
    let mut cur = SafeCursor::new(src);
    let id_len = cur.read_u8()?;
    let color_map_type = cur.read_u8()?;
    let image_type = cur.read_u8()?;
    let cmap_origin = cur.read_u16_le()?;
    let cmap_len = cur.read_u16_le()?;
    let cmap_depth = cur.read_u8()?;
    let _x_origin = cur.read_u16_le()?;
    let _y_origin = cur.read_u16_le()?;
    let width = u32::from(cur.read_u16_le()?);
    let height = u32::from(cur.read_u16_le()?);
    let pixel_depth = cur.read_u8()?;
    let descriptor = cur.read_u8()?;

    if color_map_type > 1 {
        return Err(ImgError::malformed(
            format!("invalid TGA color_map_type {color_map_type}"),
            Some(1),
        ));
    }
    let (is_color_mapped, is_grayscale, is_rle) = match image_type {
        1 => (true, false, false),
        2 => (false, false, false),
        3 => (false, true, false),
        9 => (true, false, true),
        10 => (false, false, true),
        11 => (false, true, true),
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported TGA image type {other}"),
                Some(2),
            ));
        }
    };
    if (descriptor & 0xC0) != 0 {
        return Err(ImgError::unsupported(
            "unsupported interleaved TGA image descriptor",
            Some(17),
        ));
    }
    let attr_bits = descriptor & 0x0F;

    let cmap_bytes = if color_map_type == 1 {
        if cmap_len == 0 {
            if is_color_mapped {
                return Err(ImgError::malformed(
                    "color-mapped TGA has empty color map",
                    Some(5),
                ));
            }
            0usize
        } else {
            if !matches!(cmap_depth, 15 | 16 | 24 | 32) {
                return Err(ImgError::unsupported(
                    format!("unsupported TGA color map entry depth {cmap_depth}"),
                    Some(7),
                ));
            }
            if is_color_mapped && (u32::from(cmap_origin) + u32::from(cmap_len) > 256) {
                return Err(ImgError::malformed_bounds(
                    "TGA 8-bit color map exceeds 256 entries",
                    Some(5),
                    256,
                    u64::from(cmap_origin) + u64::from(cmap_len),
                ));
            }
            let entry_bytes = usize::from(cmap_depth).div_ceil(8);
            usize::from(cmap_len) * entry_bytes
        }
    } else {
        if is_color_mapped {
            return Err(ImgError::malformed(
                "color-mapped TGA missing color map (color_map_type == 0)",
                Some(1),
            ));
        }
        0usize
    };

    let (bytes_per_src_pixel, out_channels) = if is_color_mapped {
        if pixel_depth != 8 {
            return Err(ImgError::unsupported(
                format!("unsupported color-mapped TGA index depth {pixel_depth} (expected 8)"),
                Some(16),
            ));
        }
        let ch = match cmap_depth {
            15 | 16 | 24 => 3,
            32 => 4,
            _ => {
                return Err(ImgError::unsupported(
                    format!("unsupported TGA color map depth {cmap_depth}"),
                    Some(7),
                ));
            }
        };
        (1usize, ch)
    } else if is_grayscale {
        match (pixel_depth, attr_bits) {
            (8, 0 | 8) => (1usize, 1usize),
            (16, 8) => (2usize, 2usize),
            _ => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported grayscale TGA depth {pixel_depth} with {attr_bits} attribute bits"
                    ),
                    Some(16),
                ));
            }
        }
    } else {
        match (pixel_depth, attr_bits) {
            (15, 0) | (16, 0 | 1) => (2usize, 3usize),
            (24, 0) => (3usize, 3usize),
            (32, 0 | 8) => (4usize, 4usize),
            _ => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported true-color TGA depth {pixel_depth} with {attr_bits} attribute bits"
                    ),
                    Some(16),
                ));
            }
        }
    };

    let cmap_offset = 18usize + usize::from(id_len);
    let data_offset = cmap_offset + cmap_bytes;
    let metadata_bytes = (usize::from(id_len) + cmap_bytes) as u64;
    budget.check_metadata_bytes(metadata_bytes)?;

    let pixels = budget.check_dimensions(width, height)?;
    let live_bytes = pixels.checked_mul(out_channels as u64).ok_or_else(|| {
        ImgError::overflow("tga_live_bytes", Some(pixels), Some(out_channels as u64))
    })?;
    budget.check_alloc_bytes(live_bytes)?;

    Ok(TgaHeader {
        width,
        height,
        is_rle,
        bytes_per_src_pixel,
        out_channels,
        data_offset,
        metadata_bytes,
        #[cfg(feature = "tga")]
        is_color_mapped,
        #[cfg(feature = "tga")]
        is_grayscale,
        #[cfg(feature = "tga")]
        cmap_offset,
        #[cfg(feature = "tga")]
        cmap_origin,
        #[cfg(feature = "tga")]
        cmap_len,
        #[cfg(feature = "tga")]
        cmap_depth,
        #[cfg(feature = "tga")]
        pixel_depth,
        #[cfg(feature = "tga")]
        right_to_left: (descriptor & 0x10) != 0,
        #[cfg(feature = "tga")]
        top_to_bottom: (descriptor & 0x20) != 0,
    })
}

pub(crate) fn preflight_tga(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if !is_complete && src.len() < 18 {
        return Ok(PreflightReport {
            container: ContainerKind::Tga,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 0,
            orientation: None,
            has_gain_map: false,
        });
    }
    let hdr = parse_tga_header(src, budget)?;
    let pixels = u64::from(hdr.width) * u64::from(hdr.height);
    let live_bytes = pixels * (hdr.out_channels as u64);

    if is_complete {
        if hdr.data_offset > src.len() {
            return Err(ImgError::malformed_bounds(
                "truncated TGA ID or color map",
                Some(18),
                hdr.data_offset as u64,
                src.len() as u64,
            ));
        }
        let avail = (src.len() - hdr.data_offset) as u64;
        if hdr.is_rle {
            if live_bytes > 64 * 1024 {
                budget.check_decompressed_ratio(avail, live_bytes)?;
            }
        } else {
            let required = pixels
                .checked_mul(hdr.bytes_per_src_pixel as u64)
                .ok_or_else(|| {
                    ImgError::overflow(
                        "tga_raw_bytes",
                        Some(pixels),
                        Some(hdr.bytes_per_src_pixel as u64),
                    )
                })?;
            if avail < required {
                return Err(ImgError::malformed_bounds(
                    "truncated TGA pixel payload",
                    Some(hdr.data_offset as u64),
                    required,
                    avail,
                ));
            }
        }
    }

    Ok(PreflightReport {
        container: ContainerKind::Tga,
        width: Some(hdr.width),
        height: Some(hdr.height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: hdr.metadata_bytes,
        chunks_or_boxes_inspected: 1,
        orientation: None,
        has_gain_map: false,
    })
}

/// Maximum single line length accepted in a Radiance HDR header.
const MAX_HDR_LINE_BYTES: usize = 4_096;

/// Radiance HDR pixel encoding declared by `FORMAT=`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HdrEncoding {
    Rgbe,
    Xyze,
}

/// Validated Radiance HDR header shared between [`preflight_hdr`] and `hdr_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HdrHeader {
    pub width: u32,
    pub height: u32,
    pub data_offset: usize,
    pub metadata_bytes: u64,
    pub lines_inspected: u64,
    #[cfg(feature = "hdr")]
    pub encoding: HdrEncoding,
    #[cfg(feature = "hdr")]
    pub y_major: bool,
    #[cfg(feature = "hdr")]
    pub flip_x: bool,
    #[cfg(feature = "hdr")]
    pub flip_y: bool,
}

fn read_hdr_line<'a>(src: &'a [u8], pos: &mut usize) -> ImgResult<Option<&'a [u8]>> {
    let start = *pos;
    let rem = &src[start..];
    let scan_len = rem.len().min(MAX_HDR_LINE_BYTES + 1);
    if let Some(nl) = rem[..scan_len].iter().position(|&b| b == b'\n') {
        if nl > MAX_HDR_LINE_BYTES {
            return Err(ImgError::malformed_bounds(
                "Radiance HDR header line exceeds maximum length",
                Some(start as u64),
                MAX_HDR_LINE_BYTES as u64,
                nl as u64,
            ));
        }
        *pos = start + nl + 1;
        let line = &rem[..nl];
        Ok(Some(line.strip_suffix(b"\r").unwrap_or(line)))
    } else if rem.len() > MAX_HDR_LINE_BYTES {
        Err(ImgError::malformed_bounds(
            "Radiance HDR header line exceeds maximum length",
            Some(start as u64),
            MAX_HDR_LINE_BYTES as u64,
            rem.len() as u64,
        ))
    } else {
        Ok(None)
    }
}

pub(crate) fn parse_hdr_header(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<Option<HdrHeader>> {
    let mut pos = 0usize;
    let mut guard = CycleGuard::from_budget(budget);

    guard.visit_offset(0)?;
    let Some(magic) = read_hdr_line(src, &mut pos)? else {
        if !is_complete {
            return Ok(None);
        }
        return Err(ImgError::malformed(
            "truncated Radiance HDR magic line",
            Some(0),
        ));
    };
    if magic != b"#?RADIANCE" && magic != b"#?RGBE" {
        return Err(ImgError::malformed(
            "invalid Radiance HDR signature (expected #?RADIANCE or #?RGBE)",
            Some(0),
        ));
    }
    budget.check_metadata_bytes(pos as u64)?;

    let mut encoding = HdrEncoding::Rgbe;
    loop {
        let line_off = pos as u64;
        guard.visit_offset(line_off)?;
        let Some(line) = read_hdr_line(src, &mut pos)? else {
            if !is_complete {
                return Ok(None);
            }
            return Err(ImgError::malformed(
                "truncated Radiance HDR header before blank separator line",
                Some(line_off),
            ));
        };
        budget.check_metadata_bytes(pos as u64)?;
        if line.is_empty() {
            break;
        }
        if line.starts_with(b"#") {
            continue;
        }
        if let Some(eq) = line.iter().position(|&b| b == b'=') {
            let key = std::str::from_utf8(&line[..eq]).map(str::trim);
            if key == Ok("FORMAT") {
                let val = std::str::from_utf8(&line[eq + 1..])
                    .map(str::trim)
                    .map_err(|_| {
                        ImgError::malformed("non-UTF-8 Radiance HDR FORMAT line", Some(line_off))
                    })?;
                encoding = match val {
                    "32-bit_rle_rgbe" => HdrEncoding::Rgbe,
                    "32-bit_rle_xyze" => HdrEncoding::Xyze,
                    other => {
                        return Err(ImgError::unsupported(
                            format!("unsupported Radiance HDR FORMAT `{other}`"),
                            Some(line_off),
                        ));
                    }
                };
            }
        }
    }

    let res_off = pos as u64;
    guard.visit_offset(res_off)?;
    let Some(res_bytes) = read_hdr_line(src, &mut pos)? else {
        if !is_complete {
            return Ok(None);
        }
        return Err(ImgError::malformed(
            "missing Radiance HDR resolution line",
            Some(res_off),
        ));
    };
    budget.check_metadata_bytes(pos as u64)?;

    let res_str = std::str::from_utf8(res_bytes).map_err(|_| {
        ImgError::malformed("non-UTF-8 Radiance HDR resolution line", Some(res_off))
    })?;
    let mut parts = res_str.split_ascii_whitespace();
    let (Some(a1), Some(n1_s), Some(a2), Some(n2_s), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return Err(ImgError::malformed(
            "malformed Radiance HDR resolution line",
            Some(res_off),
        ));
    };
    let n1: u32 = n1_s.parse().map_err(|_| {
        ImgError::malformed("invalid Radiance HDR primary dimension", Some(res_off))
    })?;
    let n2: u32 = n2_s.parse().map_err(|_| {
        ImgError::malformed("invalid Radiance HDR secondary dimension", Some(res_off))
    })?;

    let (width, height, y_major, flip_x, flip_y) = match (a1, a2) {
        ("-Y", "+X") => (n2, n1, true, false, false),
        ("-Y", "-X") => (n2, n1, true, true, false),
        ("+Y", "+X") => (n2, n1, true, false, true),
        ("+Y", "-X") => (n2, n1, true, true, true),
        ("+X", "-Y") => (n1, n2, false, false, false),
        ("+X", "+Y") => (n1, n2, false, false, true),
        ("-X", "-Y") => (n1, n2, false, true, false),
        ("-X", "+Y") => (n1, n2, false, true, true),
        _ => {
            return Err(ImgError::malformed(
                format!("invalid Radiance HDR orientation `{a1} {a2}`"),
                Some(res_off),
            ));
        }
    };

    let pixels = budget.check_dimensions(width, height)?;
    let live_bytes = pixels
        .checked_mul(12)
        .ok_or_else(|| ImgError::overflow("hdr_live_bytes", Some(pixels), Some(12)))?;
    budget.check_alloc_bytes(live_bytes)?;

    #[cfg(not(feature = "hdr"))]
    let _ = (encoding, y_major, flip_x, flip_y);

    Ok(Some(HdrHeader {
        width,
        height,
        data_offset: pos,
        metadata_bytes: pos as u64,
        lines_inspected: guard.steps(),
        #[cfg(feature = "hdr")]
        encoding,
        #[cfg(feature = "hdr")]
        y_major,
        #[cfg(feature = "hdr")]
        flip_x,
        #[cfg(feature = "hdr")]
        flip_y,
    }))
}

fn preflight_hdr(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let Some(hdr) = parse_hdr_header(src, is_complete, budget)? else {
        let metadata_bytes = src.len() as u64;
        budget.check_metadata_bytes(metadata_bytes)?;
        return Ok(PreflightReport {
            container: ContainerKind::Hdr,
            width: None,
            height: None,
            estimated_live_bytes: 0,
            frames: 1,
            progressive_scans: 0,
            metadata_bytes,
            chunks_or_boxes_inspected: 0,
            orientation: None,
            has_gain_map: false,
        });
    };
    let live_bytes = u64::from(hdr.width) * u64::from(hdr.height) * 12;
    if is_complete && live_bytes > 64 * 1024 {
        let avail = (src.len() - hdr.data_offset) as u64;
        budget.check_decompressed_ratio(avail, live_bytes)?;
    }
    Ok(PreflightReport {
        container: ContainerKind::Hdr,
        width: Some(hdr.width),
        height: Some(hdr.height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: hdr.metadata_bytes,
        chunks_or_boxes_inspected: hdr.lines_inspected,
        orientation: None,
        has_gain_map: false,
    })
}

/// Validated `ICONDIRENTRY` record shared between [`preflight_ico`] and `ico_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IcoDirEntry {
    pub width: u32,
    pub height: u32,
    pub bits_per_pixel: u16,
    pub image_len: u32,
    pub image_offset: u32,
}

pub(crate) fn parse_ico_entry(
    cur: &mut SafeCursor<'_>,
    dir_end: u64,
    src_len: u64,
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<IcoDirEntry> {
    let entry_off = cur.stream_offset();
    let w_raw = cur.read_u8()?;
    let h_raw = cur.read_u8()?;
    let _color_count = cur.read_u8()?;
    let _reserved = cur.read_u8()?;
    let _planes = cur.read_u16_le()?;
    let bits_per_pixel = cur.read_u16_le()?;
    let image_len = cur.read_u32_le()?;
    let image_offset = cur.read_u32_le()?;

    if image_len == 0 {
        return Err(ImgError::malformed(
            "ICO directory entry has zero payload length",
            Some(entry_off + 8),
        ));
    }
    budget.check_chunk_bytes(u64::from(image_len))?;
    if u64::from(image_offset) < dir_end {
        return Err(ImgError::malformed_bounds(
            "ICO entry payload offset overlaps ICONDIR header",
            Some(entry_off + 12),
            dir_end,
            u64::from(image_offset),
        ));
    }
    let end = u64::from(image_offset)
        .checked_add(u64::from(image_len))
        .ok_or_else(|| {
            ImgError::overflow(
                "ico_entry_end",
                Some(u64::from(image_offset)),
                Some(u64::from(image_len)),
            )
        })?;
    if is_complete && end > src_len {
        return Err(ImgError::malformed_bounds(
            "ICO entry payload extends past end of input",
            Some(entry_off + 12),
            src_len,
            end,
        ));
    }
    let width = if w_raw == 0 { 256 } else { u32::from(w_raw) };
    let height = if h_raw == 0 { 256 } else { u32::from(h_raw) };
    let pixels = budget.check_dimensions(width, height)?;
    let live = pixels
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("ico_entry_live_bytes", Some(pixels), Some(4)))?;
    budget.check_alloc_bytes(live)?;

    Ok(IcoDirEntry {
        width,
        height,
        bits_per_pixel,
        image_len,
        image_offset,
    })
}

fn preflight_ico(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if src.len() < 6 {
        if !is_complete {
            return Ok(PreflightReport {
                container: ContainerKind::Ico,
                width: None,
                height: None,
                estimated_live_bytes: 0,
                frames: 1,
                progressive_scans: 0,
                metadata_bytes: 0,
                chunks_or_boxes_inspected: 0,
                orientation: None,
                has_gain_map: false,
            });
        }
        return Err(ImgError::malformed_bounds(
            "truncated ICO ICONDIR header",
            Some(0),
            6,
            src.len() as u64,
        ));
    }
    let mut cur = SafeCursor::new(src);
    let reserved = cur.read_u16_le()?;
    let image_type = cur.read_u16_le()?;
    let count = cur.read_u16_le()?;
    if reserved != 0 || image_type != 1 {
        return Err(ImgError::malformed(
            format!("invalid ICO ICONDIR header (reserved={reserved}, type={image_type})"),
            Some(0),
        ));
    }
    budget.check_frames(u32::from(count))?;
    budget.check_ifd_entries(u32::from(count))?;
    let dir_end = 6u64 + u64::from(count) * 16;
    budget.check_metadata_bytes(dir_end)?;
    if is_complete && (src.len() as u64) < dir_end {
        return Err(ImgError::malformed_bounds(
            "truncated ICO directory table",
            Some(6),
            dir_end,
            src.len() as u64,
        ));
    }

    let mut guard = CycleGuard::from_budget(budget);
    let mut best_score: Option<(u16, u64)> = None;
    let mut best_dims: Option<(u32, u32)> = None;
    let mut max_live = 0u64;
    let mut metadata_bytes = dir_end;
    let mut payload_ranges: Vec<(u64, u64)> = Vec::new();
    let mut nested_chunks = 0u64;

    for _ in 0..count {
        if !is_complete && cur.remaining() < 16 {
            break;
        }
        let entry_off = cur.stream_offset();
        guard.visit_offset(entry_off)?;
        let entry = parse_ico_entry(&mut cur, dir_end, src.len() as u64, is_complete, budget)?;
        let range_start = u64::from(entry.image_offset);
        let range_end = range_start
            .checked_add(u64::from(entry.image_len))
            .ok_or_else(|| {
                ImgError::overflow(
                    "ico_entry_range_end",
                    Some(range_start),
                    Some(u64::from(entry.image_len)),
                )
            })?;
        if count > 1 && range_end > range_start {
            let pos = payload_ranges.partition_point(|&(s, _)| s < range_start);
            let overlaps_prev = pos > 0 && payload_ranges[pos - 1].1 > range_start;
            let overlaps_next = pos < payload_ranges.len() && payload_ranges[pos].0 < range_end;
            if overlaps_prev || overlaps_next {
                return Err(ImgError::malformed(
                    "overlapping or duplicate ICO entry payload range",
                    Some(entry_off),
                ));
            }
            payload_ranges.insert(pos, (range_start, range_end));
        }
        let mut entry_w = entry.width;
        let mut entry_h = entry.height;
        let mut entry_live = u64::from(entry_w) * u64::from(entry_h) * 4;

        let start = entry.image_offset as usize;
        if start < src.len() {
            let end = start
                .saturating_add(entry.image_len as usize)
                .min(src.len());
            let entry_complete = (end - start) as u64 == u64::from(entry.image_len);
            let payload = &src[start..end];
            if payload.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
                let png_rep = preflight_png(payload, entry_complete, budget)?;
                nested_chunks = nested_chunks.saturating_add(png_rep.chunks_or_boxes_inspected);
                if let (Some(pw), Some(ph)) = (png_rep.width, png_rep.height) {
                    entry_w = pw;
                    entry_h = ph;
                }
                entry_live = entry_live.max(png_rep.estimated_live_bytes);
                metadata_bytes = metadata_bytes.saturating_add(png_rep.metadata_bytes);
                budget.check_metadata_bytes(metadata_bytes)?;
            } else if entry_complete || payload.len() >= 124 {
                let dib =
                    parse_bmp_dib_header(payload, u64::from(entry.image_offset), true, budget)?;
                entry_w = dib.width;
                entry_h = dib.height;
                entry_live = u64::from(dib.width) * u64::from(dib.height) * 4;
                metadata_bytes = metadata_bytes.saturating_add(dib.metadata_bytes);
                budget.check_metadata_bytes(metadata_bytes)?;
                if entry_complete {
                    let pal_bytes = u64::from(dib.palette_count) * (dib.palette_entry_size as u64);
                    let xor_off = (dib.palette_offset as u64) + pal_bytes;
                    let xor_bytes = dib
                        .row_stride
                        .checked_mul(u64::from(dib.height))
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "ico_xor_bytes",
                                Some(dib.row_stride),
                                Some(u64::from(dib.height)),
                            )
                        })?;
                    let xor_end = xor_off.checked_add(xor_bytes).ok_or_else(|| {
                        ImgError::overflow("ico_xor_end", Some(xor_off), Some(xor_bytes))
                    })?;
                    let and_stride = u64::from(dib.width).div_ceil(32) * 4;
                    let and_bytes =
                        and_stride
                            .checked_mul(u64::from(dib.height))
                            .ok_or_else(|| {
                                ImgError::overflow(
                                    "ico_and_bytes",
                                    Some(and_stride),
                                    Some(u64::from(dib.height)),
                                )
                            })?;
                    let min_len = if dib.bpp < 32 {
                        xor_end.checked_add(and_bytes).ok_or_else(|| {
                            ImgError::overflow("ico_dib_total", Some(xor_end), Some(and_bytes))
                        })?
                    } else {
                        xor_end
                    };
                    if (payload.len() as u64) < min_len {
                        return Err(ImgError::malformed_bounds(
                            "truncated ICO BMP DIB XOR/AND mask payload",
                            Some(u64::from(entry.image_offset)),
                            min_len,
                            payload.len() as u64,
                        ));
                    }
                }
            }
        }

        max_live = max_live.max(entry_live);
        let score = (
            entry.bits_per_pixel,
            u64::from(entry.width) * u64::from(entry.height),
        );
        if best_score.is_none_or(|cur_best| score > cur_best) {
            best_score = Some(score);
            best_dims = Some((entry_w, entry_h));
        }
    }

    Ok(PreflightReport {
        container: ContainerKind::Ico,
        width: best_dims.map(|(w, _)| w),
        height: best_dims.map(|(_, h)| h),
        estimated_live_bytes: max_live,
        frames: u32::from(count),
        progressive_scans: 0,
        metadata_bytes,
        chunks_or_boxes_inspected: guard.steps().saturating_add(nested_chunks),
        orientation: None,
        has_gain_map: false,
    })
}

#[inline(never)]
fn incomplete_header_report(
    container: ContainerKind,
    len: usize,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let metadata_bytes = len as u64;
    budget.check_metadata_bytes(metadata_bytes)?;
    Ok(PreflightReport {
        container,
        width: None,
        height: None,
        estimated_live_bytes: 0,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes,
        chunks_or_boxes_inspected: 0,
        orientation: None,
        has_gain_map: false,
    })
}

pub(crate) const FARBFELD_HEADER_BYTES: usize = 16;

#[inline(never)]
fn preflight_farbfeld(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    if src.len() < FARBFELD_HEADER_BYTES {
        if !is_complete {
            return incomplete_header_report(ContainerKind::Farbfeld, src.len(), budget);
        }
        return Err(ImgError::malformed_bounds(
            "truncated farbfeld header",
            Some(src.len() as u64),
            FARBFELD_HEADER_BYTES as u64,
            src.len() as u64,
        ));
    }
    let mut cur = SafeCursor::new(src);
    if &cur.read_array::<8>()? != b"farbfeld" {
        return Err(ImgError::malformed("invalid farbfeld magic", Some(0)));
    }
    let header_bytes = FARBFELD_HEADER_BYTES as u64;
    budget.check_metadata_bytes(header_bytes)?;
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    let pixels = budget.check_dimensions(width, height)?;
    let live_bytes = pixels
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("farbfeld_live_bytes", Some(pixels), Some(8)))?;
    budget.check_alloc_bytes(live_bytes)?;
    let expected_total = live_bytes
        .checked_add(header_bytes)
        .ok_or_else(|| ImgError::overflow("farbfeld_total_bytes", Some(live_bytes), Some(16)))?;

    if is_complete {
        let avail = (src.len() - FARBFELD_HEADER_BYTES) as u64;
        if avail < live_bytes {
            return Err(ImgError::malformed_bounds(
                "truncated farbfeld pixel payload",
                Some(header_bytes),
                live_bytes,
                avail,
            ));
        }
        if avail > live_bytes {
            return Err(ImgError::malformed_bounds(
                "trailing bytes after farbfeld pixel payload",
                Some(expected_total),
                live_bytes,
                avail,
            ));
        }
    }

    Ok(PreflightReport {
        container: ContainerKind::Farbfeld,
        width: Some(width),
        height: Some(height),
        estimated_live_bytes: live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: header_bytes,
        chunks_or_boxes_inspected: 1,
        orientation: None,
        has_gain_map: false,
    })
}

const DDS_HEADER_BYTES: usize = 128;
const DDS_DX10_HEADER_BYTES: usize = 20;
const DDSD_PITCH: u32 = 0x8;
const DDSD_MIPMAPCOUNT: u32 = 0x2_0000;
const DDSD_LINEARSIZE: u32 = 0x8_0000;
const DDSD_DEPTH: u32 = 0x80_0000;
const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_ALPHA: u32 = 0x2;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DDPF_LUMINANCE: u32 = 0x2_0000;
const DDSCAPS2_CUBEMAP: u32 = 0x200;
const DDSCAPS2_CUBEMAP_ALLFACES: u32 = 0xFC00;
const DDSCAPS2_VOLUME: u32 = 0x20_0000;
const DDS_RESOURCE_MISC_TEXTURECUBE: u32 = 0x4;

/// Validated DDS wire pixel encoding shared between [`preflight_dds`] and `dds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DdsFormat {
    Rgb8,
    Bgr8,
    Rgba8,
    Rgbx8,
    Bgra8,
    Bgrx8,
    L8,
    A8,
    R16F,
    Rgba16F,
    R32F,
    Rgba32F,
    Bc1,
    Bc2,
    Bc3,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc7,
}

impl DdsFormat {
    /// Return `(is_block_compressed, wire_bytes_per_pixel_or_4x4_block, decoded_bytes_per_pixel)`.
    const fn layout_bytes(self) -> (bool, u64, u64) {
        match self {
            Self::Rgb8 | Self::Bgr8 => (false, 3, 3),
            Self::Rgba8 | Self::Bgra8 => (false, 4, 4),
            Self::Rgbx8 | Self::Bgrx8 => (false, 4, 3),
            Self::L8 => (false, 1, 1),
            Self::A8 => (false, 1, 4),
            Self::R16F => (false, 2, 2),
            Self::Rgba16F => (false, 8, 8),
            Self::R32F => (false, 4, 4),
            Self::Rgba32F => (false, 16, 16),
            Self::Bc1 => (true, 8, 4),
            Self::Bc2 | Self::Bc3 | Self::Bc7 => (true, 16, 4),
            Self::Bc4Unorm => (true, 8, 1),
            Self::Bc4Snorm => (true, 8, 4),
            Self::Bc5Unorm => (true, 16, 3),
            Self::Bc5Snorm => (true, 16, 12),
        }
    }
}

/// Validated DDS header metadata shared between [`preflight_dds`] and `dds`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DdsHeader {
    pub width: u32,
    pub height: u32,
    pub data_offset: usize,
    pub frames: u32,
    pub subresources: u64,
    pub base_decoded_bytes: u64,
    #[cfg(feature = "dds")]
    pub format: DdsFormat,
    #[cfg(feature = "dds")]
    pub srgb: bool,
    #[cfg(feature = "dds")]
    pub alpha_mode: u8,
    #[cfg(feature = "dds")]
    pub base_row_stride: usize,
    #[cfg(feature = "dds")]
    pub base_slice_bytes: usize,
}

#[inline(never)]
fn parse_dds_dxgi_format(dxgi: u32) -> ImgResult<(DdsFormat, bool)> {
    let pair = match dxgi {
        2 => (DdsFormat::Rgba32F, false),
        10 => (DdsFormat::Rgba16F, false),
        28 => (DdsFormat::Rgba8, false),
        29 => (DdsFormat::Rgba8, true),
        41 => (DdsFormat::R32F, false),
        54 => (DdsFormat::R16F, false),
        61 => (DdsFormat::L8, false),
        65 => (DdsFormat::A8, false),
        71 => (DdsFormat::Bc1, false),
        72 => (DdsFormat::Bc1, true),
        74 => (DdsFormat::Bc2, false),
        75 => (DdsFormat::Bc2, true),
        77 => (DdsFormat::Bc3, false),
        78 => (DdsFormat::Bc3, true),
        80 => (DdsFormat::Bc4Unorm, false),
        81 => (DdsFormat::Bc4Snorm, false),
        83 => (DdsFormat::Bc5Unorm, false),
        84 => (DdsFormat::Bc5Snorm, false),
        87 => (DdsFormat::Bgra8, false),
        88 => (DdsFormat::Bgrx8, false),
        91 => (DdsFormat::Bgra8, true),
        93 => (DdsFormat::Bgrx8, true),
        98 => (DdsFormat::Bc7, false),
        99 => (DdsFormat::Bc7, true),
        _ => {
            return Err(ImgError::unsupported(
                "unsupported DDS DXGI format",
                Some(128),
            ));
        }
    };
    Ok(pair)
}

#[inline(never)]
fn parse_dds_dx9_format(
    pf_flags: u32,
    fourcc: [u8; 4],
    bit_count: u32,
    masks: [u32; 4],
) -> ImgResult<(DdsFormat, bool, u8)> {
    if pf_flags & DDPF_FOURCC != 0 {
        let out = match &fourcc {
            b"DXT1" => (DdsFormat::Bc1, true, 0),
            b"DXT2" => (DdsFormat::Bc2, true, 2),
            b"DXT3" => (DdsFormat::Bc2, true, 1),
            b"DXT4" => (DdsFormat::Bc3, true, 2),
            b"DXT5" => (DdsFormat::Bc3, true, 1),
            b"ATI1" | b"BC4U" => (DdsFormat::Bc4Unorm, false, 3),
            b"BC4S" => (DdsFormat::Bc4Snorm, false, 3),
            b"ATI2" | b"BC5U" => (DdsFormat::Bc5Unorm, false, 3),
            b"BC5S" => (DdsFormat::Bc5Snorm, false, 3),
            _ => match u32::from_le_bytes(fourcc) {
                111 => (DdsFormat::R16F, false, 3),
                113 => (DdsFormat::Rgba16F, false, 1),
                114 => (DdsFormat::R32F, false, 3),
                116 => (DdsFormat::Rgba32F, false, 1),
                _ => {
                    return Err(ImgError::unsupported(
                        "unsupported DDS FourCC format",
                        Some(84),
                    ));
                }
            },
        };
        return Ok(out);
    }

    let [rm, gm, bm, am] = masks;
    let has_alpha = pf_flags & DDPF_ALPHAPIXELS != 0;
    if pf_flags & DDPF_RGB != 0 {
        let fmt = match (bit_count, rm, gm, bm) {
            (32, 0x0000_00FF, 0x0000_FF00, 0x00FF_0000) => {
                if has_alpha && am == 0xFF00_0000 {
                    Some((DdsFormat::Rgba8, 1))
                } else if !has_alpha || am == 0 {
                    Some((DdsFormat::Rgbx8, 3))
                } else {
                    None
                }
            }
            (32, 0x00FF_0000, 0x0000_FF00, 0x0000_00FF) => {
                if has_alpha && am == 0xFF00_0000 {
                    Some((DdsFormat::Bgra8, 1))
                } else if !has_alpha || am == 0 {
                    Some((DdsFormat::Bgrx8, 3))
                } else {
                    None
                }
            }
            (24, 0x0000_00FF, 0x0000_FF00, 0x00FF_0000) if !has_alpha => Some((DdsFormat::Rgb8, 3)),
            (24, 0x00FF_0000, 0x0000_FF00, 0x0000_00FF) if !has_alpha => Some((DdsFormat::Bgr8, 3)),
            _ => None,
        };
        if let Some((f, a)) = fmt {
            return Ok((f, true, a));
        }
    } else if pf_flags & DDPF_LUMINANCE != 0 && !has_alpha && bit_count == 8 && rm == 0xFF {
        return Ok((DdsFormat::L8, true, 3));
    } else if pf_flags & DDPF_ALPHA != 0 && bit_count == 8 && am == 0xFF {
        return Ok((DdsFormat::A8, true, 1));
    }

    Err(ImgError::unsupported(
        "unsupported DDS pixel format",
        Some(80),
    ))
}

#[inline(never)]
fn check_frames_u64(budget: &ResourceBudget, count: u64) -> ImgResult<u32> {
    if count == 0 {
        return Err(ImgError::malformed(
            "frame count must be strictly positive",
            None,
        ));
    }
    if count > u64::from(budget.max_frames) {
        return Err(ImgError::budget_exceeded(
            BudgetKind::Frames,
            u64::from(budget.max_frames),
            count,
        ));
    }
    Ok(count as u32)
}

#[inline(never)]
pub(crate) fn parse_dds_header(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<Option<DdsHeader>> {
    if src.len() < DDS_HEADER_BYTES {
        if !is_complete {
            return Ok(None);
        }
        return Err(ImgError::malformed_bounds(
            "truncated DDS header",
            Some(src.len() as u64),
            DDS_HEADER_BYTES as u64,
            src.len() as u64,
        ));
    }
    let mut cur = SafeCursor::new(src);
    if &cur.read_array::<4>()? != b"DDS " {
        return Err(ImgError::malformed("invalid DDS magic", Some(0)));
    }
    let dw_size = cur.read_u32_le()?;
    if dw_size != 124 {
        return Err(ImgError::malformed_bounds(
            "invalid DDS header dwSize",
            Some(4),
            124,
            u64::from(dw_size),
        ));
    }
    let flags = cur.read_u32_le()?;
    let height = cur.read_u32_le()?;
    let width = cur.read_u32_le()?;
    let pitch_or_linear = cur.read_u32_le()?;
    let raw_depth = cur.read_u32_le()?;
    let raw_mip_count = cur.read_u32_le()?;
    cur.skip(44)?; // dwReserved1[11]

    let pf_size = cur.read_u32_le()?;
    if pf_size != 32 {
        return Err(ImgError::malformed_bounds(
            "invalid DDS pixel format dwSize",
            Some(76),
            32,
            u64::from(pf_size),
        ));
    }
    let pf_flags = cur.read_u32_le()?;
    let fourcc = cur.read_array::<4>()?;
    let bit_count = cur.read_u32_le()?;
    let masks = [
        cur.read_u32_le()?,
        cur.read_u32_le()?,
        cur.read_u32_le()?,
        cur.read_u32_le()?,
    ];
    let _caps = cur.read_u32_le()?;
    let caps2 = cur.read_u32_le()?;
    cur.skip(12)?; // dwCaps3, dwCaps4, dwReserved2

    let has_dx10 = (pf_flags & DDPF_FOURCC) != 0 && &fourcc == b"DX10";
    let data_offset = if has_dx10 {
        DDS_HEADER_BYTES + DDS_DX10_HEADER_BYTES
    } else {
        DDS_HEADER_BYTES
    };
    if src.len() < data_offset {
        if !is_complete {
            return Ok(None);
        }
        return Err(ImgError::malformed_bounds(
            "truncated DDS DX10 header",
            Some(src.len() as u64),
            data_offset as u64,
            src.len() as u64,
        ));
    }
    budget.check_metadata_bytes(data_offset as u64)?;

    let pixels = budget.check_dimensions(width, height)?;
    if flags & (DDSD_PITCH | DDSD_LINEARSIZE) != 0 {
        budget.check_chunk_bytes(u64::from(pitch_or_linear))?;
    }

    let has_depth_flag = flags & DDSD_DEPTH != 0;
    let has_volume_cap = caps2 & DDSCAPS2_VOLUME != 0;
    let (format, srgb, alpha_mode, depth, array_size, faces) = if has_dx10 {
        let dxgi = cur.read_u32_le()?;
        let resource_dim = cur.read_u32_le()?;
        let misc_flag = cur.read_u32_le()?;
        let array_size = cur.read_u32_le()?;
        let misc_flags2 = cur.read_u32_le()?;
        let alpha_bits = (misc_flags2 & 0x7) as u8;
        if alpha_bits > 4 {
            return Err(ImgError::malformed(
                "invalid DDS DX10 alpha mode",
                Some(144),
            ));
        }
        if array_size == 0 {
            return Err(ImgError::malformed(
                "DDS DX10 arraySize must be non-zero",
                Some(140),
            ));
        }
        let is_cube =
            (misc_flag & DDS_RESOURCE_MISC_TEXTURECUBE) != 0 || (caps2 & DDSCAPS2_CUBEMAP) != 0;
        let depth = match resource_dim {
            2 => {
                if height != 1 || is_cube || has_volume_cap || (has_depth_flag && raw_depth != 1) {
                    return Err(ImgError::malformed(
                        "invalid DDS DX10 1D texture dimensions",
                        Some(132),
                    ));
                }
                1
            }
            3 => {
                if has_volume_cap || (has_depth_flag && raw_depth != 1) {
                    return Err(ImgError::malformed(
                        "invalid DDS DX10 2D texture depth",
                        Some(24),
                    ));
                }
                1
            }
            4 => {
                if raw_depth == 0 {
                    return Err(ImgError::malformed(
                        "DDS 3D texture depth must be non-zero",
                        Some(24),
                    ));
                }
                if array_size != 1 || is_cube {
                    return Err(ImgError::malformed(
                        "invalid DDS DX10 3D texture array or cubemap flag",
                        Some(132),
                    ));
                }
                raw_depth
            }
            _ => {
                return Err(ImgError::malformed(
                    "invalid DDS DX10 resourceDimension",
                    Some(132),
                ));
            }
        };
        let (fmt, is_srgb) = parse_dds_dxgi_format(dxgi)?;
        let faces = if is_cube { 6u32 } else { 1u32 };
        (fmt, is_srgb, alpha_bits, depth, array_size, faces)
    } else {
        let is_cube = caps2 & DDSCAPS2_CUBEMAP != 0;
        let is_volume = has_depth_flag || has_volume_cap;
        if is_cube && is_volume {
            return Err(ImgError::malformed(
                "DDS cannot be both cubemap and volume",
                Some(112),
            ));
        }
        let depth = if is_volume {
            if raw_depth == 0 {
                return Err(ImgError::malformed(
                    "DDS volume depth must be non-zero",
                    Some(24),
                ));
            }
            raw_depth
        } else {
            1
        };
        let faces = if is_cube {
            let count = (caps2 & DDSCAPS2_CUBEMAP_ALLFACES).count_ones();
            if count == 0 {
                return Err(ImgError::malformed(
                    "DDS cubemap specifies no faces",
                    Some(112),
                ));
            }
            count
        } else {
            1
        };
        let (fmt, is_srgb, alpha_bits) = parse_dds_dx9_format(pf_flags, fourcc, bit_count, masks)?;
        (fmt, is_srgb, alpha_bits, depth, 1u32, faces)
    };

    budget.check_frames(depth)?;
    let surfaces = u64::from(array_size)
        .checked_mul(u64::from(faces))
        .ok_or_else(|| {
            ImgError::overflow(
                "dds_surfaces",
                Some(u64::from(array_size)),
                Some(u64::from(faces)),
            )
        })?;
    check_frames_u64(budget, surfaces)?;

    let mip_count = if flags & DDSD_MIPMAPCOUNT != 0 {
        if raw_mip_count == 0 {
            return Err(ImgError::malformed(
                "DDS mipmap count must be non-zero",
                Some(28),
            ));
        }
        raw_mip_count
    } else if raw_mip_count == 0 {
        1
    } else {
        raw_mip_count
    };
    budget.check_frames(mip_count)?;
    let max_mips = 1 + width.max(height).max(depth).ilog2();
    if mip_count > max_mips {
        return Err(ImgError::malformed_bounds(
            "DDS mipmap count exceeds dimension chain",
            Some(28),
            u64::from(max_mips),
            u64::from(mip_count),
        ));
    }
    let subresources = surfaces.checked_mul(u64::from(mip_count)).ok_or_else(|| {
        ImgError::overflow(
            "dds_subresources",
            Some(surfaces),
            Some(u64::from(mip_count)),
        )
    })?;
    check_frames_u64(budget, subresources)?;

    let (is_bc, wire_unit, out_bpp) = format.layout_bytes();
    let base_decoded_bytes = pixels
        .checked_mul(out_bpp)
        .ok_or_else(|| ImgError::overflow("dds_decoded_bytes", Some(pixels), Some(out_bpp)))?;
    budget.check_alloc_bytes(base_decoded_bytes)?;

    let mut chain_bytes = 0u64;
    let mut chain_slices = 0u64;
    let mut base_row_stride = 0u64;
    let mut base_slice_bytes = 0u64;
    for m in 0..mip_count {
        let mw = (width >> m).max(1);
        let mh = (height >> m).max(1);
        let md = (depth >> m).max(1);
        let (row_stride, slice_bytes) = if is_bc {
            let bw = u64::from(mw).div_ceil(4);
            let bh = u64::from(mh).div_ceil(4);
            let row = bw
                .checked_mul(wire_unit)
                .ok_or_else(|| ImgError::overflow("dds_bc_row_bytes", Some(bw), Some(wire_unit)))?;
            let slice = row
                .checked_mul(bh)
                .ok_or_else(|| ImgError::overflow("dds_bc_slice_bytes", Some(row), Some(bh)))?;
            (row, slice)
        } else {
            let tight = u64::from(mw).checked_mul(wire_unit).ok_or_else(|| {
                ImgError::overflow("dds_row_bytes", Some(u64::from(mw)), Some(wire_unit))
            })?;
            let row = if m == 0 && (flags & DDSD_PITCH) != 0 && pitch_or_linear != 0 {
                let p = u64::from(pitch_or_linear);
                if p < tight {
                    return Err(ImgError::malformed_bounds(
                        "DDS row pitch smaller than row width",
                        Some(20),
                        tight,
                        p,
                    ));
                }
                p
            } else {
                tight
            };
            let slice = row.checked_mul(u64::from(mh)).ok_or_else(|| {
                ImgError::overflow("dds_slice_bytes", Some(row), Some(u64::from(mh)))
            })?;
            (row, slice)
        };
        budget.check_chunk_bytes(slice_bytes)?;
        if m == 0 {
            base_row_stride = row_stride;
            base_slice_bytes = slice_bytes;
        }
        let mip_bytes = slice_bytes.checked_mul(u64::from(md)).ok_or_else(|| {
            ImgError::overflow("dds_mip_bytes", Some(slice_bytes), Some(u64::from(md)))
        })?;
        chain_bytes = chain_bytes.checked_add(mip_bytes).ok_or_else(|| {
            ImgError::overflow("dds_chain_bytes", Some(chain_bytes), Some(mip_bytes))
        })?;
        chain_slices = chain_slices.checked_add(u64::from(md)).ok_or_else(|| {
            ImgError::overflow("dds_chain_slices", Some(chain_slices), Some(u64::from(md)))
        })?;
    }

    let total_slices = surfaces.checked_mul(chain_slices).ok_or_else(|| {
        ImgError::overflow("dds_total_slices", Some(surfaces), Some(chain_slices))
    })?;
    let frames = check_frames_u64(budget, total_slices)?;

    let total_wire_bytes = chain_bytes.checked_mul(surfaces).ok_or_else(|| {
        ImgError::overflow("dds_total_wire_bytes", Some(chain_bytes), Some(surfaces))
    })?;
    if total_wire_bytes > budget.max_total_bytes {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            total_wire_bytes,
        ));
    }
    let expected_total = (data_offset as u64)
        .checked_add(total_wire_bytes)
        .ok_or_else(|| {
            ImgError::overflow(
                "dds_expected_total",
                Some(data_offset as u64),
                Some(total_wire_bytes),
            )
        })?;
    budget.check_bytes_read(expected_total)?;

    if is_bc && base_decoded_bytes > 64 * 1024 {
        budget.check_decompressed_ratio(base_slice_bytes, base_decoded_bytes)?;
    }
    if is_complete {
        let avail = (src.len() - data_offset) as u64;
        if avail < total_wire_bytes {
            return Err(ImgError::malformed_bounds(
                "truncated DDS pixel payload",
                Some(data_offset as u64),
                total_wire_bytes,
                avail,
            ));
        }
    }

    #[cfg(feature = "dds")]
    let base_row_stride_usize = usize::try_from(base_row_stride)
        .map_err(|_| ImgError::overflow("dds_row_stride_usize", Some(base_row_stride), None))?;
    #[cfg(feature = "dds")]
    let base_slice_bytes_usize = usize::try_from(base_slice_bytes)
        .map_err(|_| ImgError::overflow("dds_slice_bytes_usize", Some(base_slice_bytes), None))?;
    #[cfg(not(feature = "dds"))]
    let _ = (srgb, alpha_mode, base_row_stride);

    Ok(Some(DdsHeader {
        width,
        height,
        data_offset,
        frames,
        subresources,
        base_decoded_bytes,
        #[cfg(feature = "dds")]
        format,
        #[cfg(feature = "dds")]
        srgb,
        #[cfg(feature = "dds")]
        alpha_mode,
        #[cfg(feature = "dds")]
        base_row_stride: base_row_stride_usize,
        #[cfg(feature = "dds")]
        base_slice_bytes: base_slice_bytes_usize,
    }))
}

#[inline(never)]
fn preflight_dds(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let Some(hdr) = parse_dds_header(src, is_complete, budget)? else {
        return incomplete_header_report(ContainerKind::Dds, src.len(), budget);
    };
    Ok(PreflightReport {
        container: ContainerKind::Dds,
        width: Some(hdr.width),
        height: Some(hdr.height),
        estimated_live_bytes: hdr.base_decoded_bytes,
        frames: hdr.frames,
        progressive_scans: 0,
        metadata_bytes: hdr.data_offset as u64,
        chunks_or_boxes_inspected: hdr.subresources,
        orientation: None,
        has_gain_map: false,
    })
}

const PSD_HEADER_BYTES: usize = 26;
const PSD_MAX_DIM_V1: u32 = 30_000;
const PSD_MAX_DIM_V2: u32 = 300_000;
const PSD_RES_ICC_PROFILE: u16 = 1039;
const PSD_RES_EXIF_1: u16 = 1058;
const PSD_RES_EXIF_3: u16 = 1059;
pub(crate) const PSD_ZIP_WINDOW_BYTES: usize = 32 * 1024;
pub(crate) const PSD_ZIP_BUF_MAX: usize = PSD_ZIP_WINDOW_BYTES * 2;

/// Supported PSD/PSB color modes shared between [`preflight_psd`] and `psd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PsdColorMode {
    Grayscale,
    Rgb,
    Cmyk,
}

/// PSD/PSB composite image compression method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PsdCompression {
    Raw,
    Rle,
    Zip,
    ZipPred,
}

/// Validated PSD/PSB composite image data descriptor.
#[cfg(feature = "psd")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PsdImageData {
    pub compression: PsdCompression,
    pub data_offset: usize,
    pub rle_table_bytes: usize,
    pub raw_total_bytes: u64,
    pub row_bytes: usize,
    pub zip_buf_cap: usize,
}

/// Validated PSD/PSB header and section layout shared between [`preflight_psd`] and `psd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PsdHeader {
    pub width: u32,
    pub height: u32,
    pub estimated_live_bytes: u64,
    pub metadata_bytes: u64,
    pub chunks_inspected: u64,
    pub orientation: Option<Orientation>,
    #[cfg(feature = "psd")]
    pub is_psb: bool,
    #[cfg(feature = "psd")]
    pub channels: u16,
    #[cfg(feature = "psd")]
    pub depth: u16,
    #[cfg(feature = "psd")]
    pub color_mode: PsdColorMode,
    #[cfg(feature = "psd")]
    pub has_alpha: bool,
    #[cfg(feature = "psd")]
    pub icc_range: Option<(usize, usize)>,
    #[cfg(feature = "psd")]
    pub exif_range: Option<(usize, usize)>,
    #[cfg(feature = "psd")]
    pub image_data: Option<PsdImageData>,
}

#[inline(never)]
fn add_psd_meta(
    meta_total: &mut u64,
    field_len: u64,
    section_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let next = meta_total
        .checked_add(field_len)
        .and_then(|v| v.checked_add(section_len))
        .ok_or_else(|| {
            ImgError::overflow("psd_metadata_bytes", Some(*meta_total), Some(section_len))
        })?;
    budget.check_metadata_bytes(next)?;
    budget.check_chunk_bytes(section_len)?;
    *meta_total = next;
    Ok(())
}

#[inline(never)]
pub(crate) fn parse_psd_header(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<Option<PsdHeader>> {
    if src.len() < PSD_HEADER_BYTES {
        if !is_complete {
            return Ok(None);
        }
        return Err(ImgError::malformed_bounds(
            "truncated PSD header",
            Some(src.len() as u64),
            PSD_HEADER_BYTES as u64,
            src.len() as u64,
        ));
    }
    let mut cur = SafeCursor::new(src);
    if &cur.read_array::<4>()? != b"8BPS" {
        return Err(ImgError::malformed("invalid PSD magic", Some(0)));
    }
    let version = cur.read_u16_be()?;
    let is_psb = match version {
        1 => false,
        2 => true,
        _ => return Err(ImgError::malformed("invalid PSD version", Some(4))),
    };
    if cur.read_array::<6>()? != [0u8; 6] {
        return Err(ImgError::malformed(
            "non-zero PSD reserved header bytes",
            Some(6),
        ));
    }
    let channels = cur.read_u16_be()?;
    if !(1..=56).contains(&channels) {
        return Err(ImgError::malformed_bounds(
            "PSD channel count out of range 1..=56",
            Some(12),
            56,
            u64::from(channels),
        ));
    }
    let height = cur.read_u32_be()?;
    let width = cur.read_u32_be()?;
    let pixels = budget.check_dimensions(width, height)?;
    let spec_max = if is_psb {
        PSD_MAX_DIM_V2
    } else {
        PSD_MAX_DIM_V1
    };
    if width > spec_max || height > spec_max {
        return Err(ImgError::malformed_bounds(
            "PSD dimension exceeds format maximum",
            Some(14),
            u64::from(spec_max),
            u64::from(width.max(height)),
        ));
    }
    let depth = cur.read_u16_be()?;
    let bytes_per_sample: u64 = match depth {
        8 => 1,
        16 => 2,
        32 => 4,
        1 => {
            return Err(ImgError::unsupported(
                "PSD 1-bit depth is not supported",
                Some(22),
            ));
        }
        _ => return Err(ImgError::malformed("invalid PSD bit depth", Some(22))),
    };
    let raw_mode = cur.read_u16_be()?;
    let (color_mode, min_ch, base_out_ch): (PsdColorMode, u16, u64) = match raw_mode {
        1 => (PsdColorMode::Grayscale, 1, 1),
        3 => (PsdColorMode::Rgb, 3, 3),
        4 => (PsdColorMode::Cmyk, 4, 3),
        0 | 2 | 7 | 8 | 9 => {
            return Err(ImgError::unsupported(
                "unsupported PSD color mode",
                Some(24),
            ));
        }
        _ => return Err(ImgError::malformed("invalid PSD color mode", Some(24))),
    };
    if channels < min_ch {
        return Err(ImgError::malformed_bounds(
            "PSD channel count too small for color mode",
            Some(12),
            u64::from(min_ch),
            u64::from(channels),
        ));
    }
    let has_alpha = channels > min_ch;
    let out_ch = base_out_ch + u64::from(has_alpha);
    let out_bpp = out_ch * bytes_per_sample;
    let out_bytes = pixels
        .checked_mul(out_bpp)
        .ok_or_else(|| ImgError::overflow("psd_out_bytes", Some(pixels), Some(out_bpp)))?;
    budget.check_alloc_bytes(out_bytes)?;

    let row_bytes = u64::from(width)
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| {
            ImgError::overflow(
                "psd_row_bytes",
                Some(u64::from(width)),
                Some(bytes_per_sample),
            )
        })?;
    let raw_total_bytes = row_bytes
        .checked_mul(u64::from(height))
        .and_then(|p| p.checked_mul(u64::from(channels)))
        .ok_or_else(|| {
            ImgError::overflow("psd_raw_bytes", Some(pixels), Some(u64::from(channels)))
        })?;
    if raw_total_bytes > budget.max_total_bytes {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            raw_total_bytes,
        ));
    }

    let mut meta_total = PSD_HEADER_BYTES as u64;
    budget.check_metadata_bytes(meta_total)?;
    #[cfg(not(feature = "psd"))]
    let _ = color_mode;

    let mut hdr = PsdHeader {
        width,
        height,
        estimated_live_bytes: out_bytes,
        metadata_bytes: meta_total,
        chunks_inspected: 1,
        orientation: None,
        #[cfg(feature = "psd")]
        is_psb,
        #[cfg(feature = "psd")]
        channels,
        #[cfg(feature = "psd")]
        depth,
        #[cfg(feature = "psd")]
        color_mode,
        #[cfg(feature = "psd")]
        has_alpha,
        #[cfg(feature = "psd")]
        icc_range: None,
        #[cfg(feature = "psd")]
        exif_range: None,
        #[cfg(feature = "psd")]
        image_data: None,
    };

    let src_len = src.len() as u64;
    let mut pos = PSD_HEADER_BYTES;

    // Section 2: Color Mode Data (must be 0 for Grayscale/RGB/CMYK).
    if src.len() - pos < 4 {
        return if is_complete {
            Err(ImgError::malformed(
                "truncated PSD color mode section",
                Some(pos as u64),
            ))
        } else {
            Ok(Some(hdr))
        };
    }
    let cm_len = u64::from(u32::from_be_bytes([
        src[pos],
        src[pos + 1],
        src[pos + 2],
        src[pos + 3],
    ]));
    add_psd_meta(&mut meta_total, 4, cm_len, budget)?;
    hdr.metadata_bytes = meta_total;
    hdr.chunks_inspected += 1;
    if cm_len != 0 {
        return Err(ImgError::malformed_bounds(
            "non-empty PSD color mode data for non-indexed mode",
            Some(pos as u64),
            0,
            cm_len,
        ));
    }
    pos += 4;

    // Section 3: Image Resources (8BIM blocks; extract ICC 1039 and EXIF 1058/1059).
    if src.len() - pos < 4 {
        return if is_complete {
            Err(ImgError::malformed(
                "truncated PSD image resources length",
                Some(pos as u64),
            ))
        } else {
            Ok(Some(hdr))
        };
    }
    let ir_len = u64::from(u32::from_be_bytes([
        src[pos],
        src[pos + 1],
        src[pos + 2],
        src[pos + 3],
    ]));
    add_psd_meta(&mut meta_total, 4, ir_len, budget)?;
    hdr.metadata_bytes = meta_total;
    hdr.chunks_inspected += 1;
    pos += 4;
    let ir_end = (pos as u64)
        .checked_add(ir_len)
        .ok_or_else(|| ImgError::overflow("psd_resources_end", Some(pos as u64), Some(ir_len)))?;
    if is_complete && ir_end > src_len {
        return Err(ImgError::malformed_bounds(
            "truncated PSD image resources section",
            Some(pos as u64),
            ir_len,
            src_len - pos as u64,
        ));
    }

    let mut res_count = 0u32;
    let mut saw_icc = false;
    let mut saw_exif1 = false;
    let mut saw_exif3 = false;
    let mut icc_copy_len = 0u64;
    let mut exif_copy_len = 0u64;
    while (pos as u64) < ir_end {
        let b_off = pos as u64;
        if ir_end - b_off < 12 {
            return Err(ImgError::malformed(
                "truncated PSD image resource block",
                Some(b_off),
            ));
        }
        if src.len() - pos < 7 {
            return Ok(Some(hdr));
        }
        res_count = res_count.saturating_add(1);
        budget.check_ifd_entries(res_count)?;
        if &src[pos..pos + 4] != b"8BIM" {
            return Err(ImgError::malformed(
                "invalid PSD image resource signature",
                Some(b_off),
            ));
        }
        let res_id = u16::from_be_bytes([src[pos + 4], src[pos + 5]]);
        let name_len = u64::from(src[pos + 6]);
        let name_padded = (name_len + 2) & !1;
        let data_start = b_off + 6 + name_padded + 4;
        if data_start > ir_end {
            return Err(ImgError::malformed(
                "PSD image resource name exceeds section",
                Some(b_off),
            ));
        }
        if data_start > src_len {
            return Ok(Some(hdr));
        }
        let ds = data_start as usize;
        let data_len = u64::from(u32::from_be_bytes([
            src[ds - 4],
            src[ds - 3],
            src[ds - 2],
            src[ds - 1],
        ]));
        let data_padded = data_len + (data_len & 1);
        let block_end = data_start.checked_add(data_padded).ok_or_else(|| {
            ImgError::overflow("psd_resource_end", Some(data_start), Some(data_padded))
        })?;
        if block_end > ir_end {
            return Err(ImgError::malformed_bounds(
                "PSD image resource exceeds section",
                Some(b_off),
                ir_end - data_start,
                data_padded,
            ));
        }
        if block_end > src_len {
            return Ok(Some(hdr));
        }
        let dl = data_len as usize;
        let payload = &src[ds..ds + dl];
        if res_id == PSD_RES_ICC_PROFILE && dl > 0 && !saw_icc {
            if dl >= 128 {
                let declared = u64::from(u32::from_be_bytes([
                    payload[0], payload[1], payload[2], payload[3],
                ]));
                budget.check_metadata_bytes(declared)?;
            }
            saw_icc = true;
            icc_copy_len = data_len;
            #[cfg(feature = "psd")]
            {
                hdr.icc_range = Some((ds, dl));
            }
        } else if dl > 0
            && ((res_id == PSD_RES_EXIF_1 && !saw_exif1)
                || (res_id == PSD_RES_EXIF_3 && !saw_exif1 && !saw_exif3))
        {
            let stripped = crate::exif::strip_exif_prefix(payload);
            if !stripped.is_empty() {
                hdr.orientation =
                    crate::exif::parse_exif_orientation(stripped, budget.max_ifd_entries);
                exif_copy_len = stripped.len() as u64;
                #[cfg(feature = "psd")]
                {
                    hdr.exif_range = Some((ds, dl));
                }
                if res_id == PSD_RES_EXIF_1 {
                    saw_exif1 = true;
                } else {
                    saw_exif3 = true;
                }
            }
        }
        hdr.chunks_inspected += 1;
        pos = block_end as usize;
    }

    let copied_meta = icc_copy_len.checked_add(exif_copy_len).ok_or_else(|| {
        ImgError::overflow("psd_copied_meta", Some(icc_copy_len), Some(exif_copy_len))
    })?;

    // Section 4: Layer and Mask Information (skip-bounded without unpacking layer trees).
    let lm_field_len = if is_psb { 8usize } else { 4usize };
    if src.len() - pos < lm_field_len {
        return if is_complete {
            Err(ImgError::malformed(
                "truncated PSD layer and mask length",
                Some(pos as u64),
            ))
        } else {
            Ok(Some(hdr))
        };
    }
    let lm_len = if is_psb {
        u64::from_be_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
            src[pos + 4],
            src[pos + 5],
            src[pos + 6],
            src[pos + 7],
        ])
    } else {
        u64::from(u32::from_be_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
        ]))
    };
    add_psd_meta(&mut meta_total, lm_field_len as u64, lm_len, budget)?;
    hdr.metadata_bytes = meta_total;
    hdr.chunks_inspected += 1;
    pos += lm_field_len;
    let lm_end = (pos as u64)
        .checked_add(lm_len)
        .ok_or_else(|| ImgError::overflow("psd_layer_end", Some(pos as u64), Some(lm_len)))?;
    if lm_end > src_len {
        return if is_complete {
            Err(ImgError::malformed_bounds(
                "truncated PSD layer and mask section",
                Some(pos as u64),
                lm_len,
                src_len - pos as u64,
            ))
        } else {
            Ok(Some(hdr))
        };
    }
    pos = lm_end as usize;

    // Section 5: Flattened composite Image Data.
    if src.len() - pos < 2 {
        return if is_complete {
            Err(ImgError::malformed(
                "truncated PSD image data header",
                Some(pos as u64),
            ))
        } else {
            Ok(Some(hdr))
        };
    }
    let compression = match u16::from_be_bytes([src[pos], src[pos + 1]]) {
        0 => PsdCompression::Raw,
        1 => PsdCompression::Rle,
        2 => PsdCompression::Zip,
        3 => PsdCompression::ZipPred,
        _ => {
            return Err(ImgError::malformed(
                "invalid PSD compression method",
                Some(pos as u64),
            ));
        }
    };
    pos += 2;
    hdr.chunks_inspected += 1;
    let avail = (src.len() - pos) as u64;

    let (scratch_bytes, rle_table_bytes, zip_buf_cap) = match compression {
        PsdCompression::Raw => {
            if is_complete && avail < raw_total_bytes {
                return Err(ImgError::malformed_bounds(
                    "truncated PSD raw image data",
                    Some(pos as u64),
                    raw_total_bytes,
                    avail,
                ));
            }
            (0u64, 0u64, 0u64)
        }
        PsdCompression::Rle => {
            let count_size = if is_psb { 4u64 } else { 2u64 };
            let num_rows = u64::from(height)
                .checked_mul(u64::from(channels))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "psd_rle_rows",
                        Some(u64::from(height)),
                        Some(u64::from(channels)),
                    )
                })?;
            let table_bytes = num_rows.checked_mul(count_size).ok_or_else(|| {
                ImgError::overflow("psd_rle_table_bytes", Some(num_rows), Some(count_size))
            })?;
            budget.check_chunk_bytes(table_bytes)?;
            let table_end = (pos as u64).checked_add(table_bytes).ok_or_else(|| {
                ImgError::overflow("psd_rle_table_end", Some(pos as u64), Some(table_bytes))
            })?;
            budget.check_bytes_read(table_end)?;
            if is_complete {
                if avail < table_bytes {
                    return Err(ImgError::malformed_bounds(
                        "truncated PSD RLE scanline byte-count table",
                        Some(pos as u64),
                        table_bytes,
                        avail,
                    ));
                }
                let mut total_rle = 0u64;
                let table = &src[pos..pos + table_bytes as usize];
                if is_psb {
                    for (i, entry) in table.as_chunks::<4>().0.iter().enumerate() {
                        let c = u64::from(u32::from_be_bytes(*entry));
                        if c == 0 {
                            return Err(ImgError::malformed(
                                "empty PSD RLE scanline",
                                Some((pos + i * 4) as u64),
                            ));
                        }
                        total_rle = total_rle.checked_add(c).ok_or_else(|| {
                            ImgError::overflow("psd_rle_total_bytes", Some(total_rle), Some(c))
                        })?;
                    }
                } else {
                    for (i, entry) in table.as_chunks::<2>().0.iter().enumerate() {
                        let c = u64::from(u16::from_be_bytes(*entry));
                        if c == 0 {
                            return Err(ImgError::malformed(
                                "empty PSD RLE scanline",
                                Some((pos + i * 2) as u64),
                            ));
                        }
                        total_rle = total_rle.checked_add(c).ok_or_else(|| {
                            ImgError::overflow("psd_rle_total_bytes", Some(total_rle), Some(c))
                        })?;
                    }
                }
                let payload_avail = avail - table_bytes;
                if total_rle > payload_avail {
                    return Err(ImgError::malformed_bounds(
                        "truncated PSD RLE image data",
                        Some(table_end),
                        total_rle,
                        payload_avail,
                    ));
                }
                if raw_total_bytes > 64 * 1024 {
                    budget.check_decompressed_ratio(total_rle, raw_total_bytes)?;
                }
            }
            (row_bytes, table_bytes, 0u64)
        }
        PsdCompression::Zip | PsdCompression::ZipPred => {
            budget.check_chunk_bytes(avail)?;
            if is_complete {
                if avail < 6 {
                    return Err(ImgError::malformed_bounds(
                        "truncated PSD ZIP image data",
                        Some(pos as u64),
                        6,
                        avail,
                    ));
                }
                if raw_total_bytes > 64 * 1024 {
                    budget.check_decompressed_ratio(avail, raw_total_bytes)?;
                }
            }
            let zcap = raw_total_bytes
                .saturating_add(1)
                .min(PSD_ZIP_BUF_MAX as u64);
            let scratch = row_bytes.checked_add(zcap).ok_or_else(|| {
                ImgError::overflow("psd_zip_scratch", Some(row_bytes), Some(zcap))
            })?;
            (scratch, 0u64, zcap)
        }
    };

    let peak_live = out_bytes
        .checked_add(scratch_bytes)
        .and_then(|v| v.checked_add(copied_meta))
        .ok_or_else(|| {
            ImgError::overflow("psd_peak_live_bytes", Some(out_bytes), Some(scratch_bytes))
        })?;
    budget.check_alloc_bytes(peak_live)?;
    hdr.estimated_live_bytes = peak_live;

    #[cfg(feature = "psd")]
    {
        let row_bytes_usize = usize::try_from(row_bytes)
            .map_err(|_| ImgError::overflow("psd_row_bytes_usize", Some(row_bytes), None))?;
        let rle_table_usize = usize::try_from(rle_table_bytes)
            .map_err(|_| ImgError::overflow("psd_rle_table_usize", Some(rle_table_bytes), None))?;
        hdr.image_data = Some(PsdImageData {
            compression,
            data_offset: pos,
            rle_table_bytes: rle_table_usize,
            raw_total_bytes,
            row_bytes: row_bytes_usize,
            zip_buf_cap: zip_buf_cap as usize,
        });
    }
    #[cfg(not(feature = "psd"))]
    let _ = (rle_table_bytes, zip_buf_cap);

    Ok(Some(hdr))
}

#[inline(never)]
fn preflight_psd(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    let Some(hdr) = parse_psd_header(src, is_complete, budget)? else {
        return incomplete_header_report(ContainerKind::Psd, src.len(), budget);
    };
    Ok(PreflightReport {
        container: ContainerKind::Psd,
        width: Some(hdr.width),
        height: Some(hdr.height),
        estimated_live_bytes: hdr.estimated_live_bytes,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: hdr.metadata_bytes,
        chunks_or_boxes_inspected: hdr.chunks_inspected,
        orientation: hdr.orientation,
        has_gain_map: false,
    })
}

#[cfg(all(
    test,
    feature = "png",
    feature = "qoi",
    feature = "pnm",
    feature = "tiff",
    feature = "webp",
    feature = "gif",
    feature = "exr",
))]
mod preflight_count_tests {
    use super::PREFLIGHT_CALLS;
    use crate::{CodecFormat, PreflightedBytes, decode_auto, decode_format};
    use libimg_core::{ImageSpec, PixelFormat, ResourceBudget};

    fn count_preflights<T>(f: impl FnOnce() -> T) -> (usize, T) {
        PREFLIGHT_CALLS.with(|c| c.set(0));
        let out = f();
        (PREFLIGHT_CALLS.with(std::cell::Cell::get), out)
    }

    #[test]
    fn decode_auto_and_preflighted_bytes_run_preflight_once() {
        let budget = ResourceBudget::default();
        let spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
        let px = vec![
            10u8, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255,
        ];
        let f32_spec = ImageSpec::new(2, 2, PixelFormat::RGBA_F32).unwrap();
        let f32_px: Vec<u8> = [0.25_f32, 0.5, 0.75, 1.0]
            .into_iter()
            .cycle()
            .take(16)
            .flat_map(f32::to_ne_bytes)
            .collect();

        let cases = [
            (CodecFormat::Png, crate::encode_png(&spec, &px).unwrap()),
            (CodecFormat::Qoi, crate::encode_qoi(&spec, &px).unwrap()),
            (CodecFormat::Pnm, crate::encode_pnm(&spec, &px).unwrap()),
            (CodecFormat::Tiff, crate::encode_tiff(&spec, &px).unwrap()),
            (CodecFormat::Webp, crate::encode_webp(&spec, &px).unwrap()),
            (CodecFormat::Gif, crate::encode_gif(&spec, &px).unwrap()),
            (
                CodecFormat::Exr,
                crate::encode_exr(&f32_spec, &f32_px).unwrap(),
            ),
        ];

        for (fmt, bytes) in cases {
            let (n_standalone, standalone) =
                count_preflights(|| decode_format(&bytes, fmt, &budget).unwrap());
            assert_eq!(n_standalone, 1, "standalone {fmt:?} must preflight once");

            let (n_auto, (got_fmt, auto_img)) =
                count_preflights(|| decode_auto(&bytes, &budget).unwrap());
            assert_eq!(n_auto, 1, "decode_auto {fmt:?} must preflight once");
            assert_eq!(got_fmt, fmt);
            assert_eq!(auto_img.data, standalone.data);

            let (n_tok, tok_img) = count_preflights(|| {
                PreflightedBytes::check(&bytes, &budget)
                    .unwrap()
                    .decode_format(fmt)
                    .unwrap()
            });
            assert_eq!(n_tok, 1, "PreflightedBytes {fmt:?} must preflight once");
            assert_eq!(tok_img.data, standalone.data);
        }
    }
}

#[cfg(test)]
mod jpeg_scan_tests {
    use super::{find_byte_ff, skip_jpeg_entropy_to_marker};

    #[test]
    fn find_byte_ff_matches_linear_scan_across_boundaries() {
        for fill in [0x00u8, 0x01, 0x7F, 0x80, 0xFE] {
            for len in 0..=35 {
                let mut buf = vec![fill; len];
                assert_eq!(find_byte_ff(&buf), None, "fill=0x{fill:02X} len={len}");
                for pos in 0..len {
                    buf[pos] = 0xFF;
                    assert_eq!(
                        find_byte_ff(&buf),
                        Some(pos),
                        "fill=0x{fill:02X} len={len} pos={pos}"
                    );
                    if pos + 1 < len {
                        // Borrow from `0xFF` into adjacent `0xFE` must still report `pos`.
                        buf[pos + 1] = 0xFE;
                        assert_eq!(find_byte_ff(&buf), Some(pos));
                        buf[pos + 1] = 0xFF;
                        assert_eq!(find_byte_ff(&buf), Some(pos));
                        buf[pos + 1] = fill;
                    }
                    buf[pos] = fill;
                }
            }
        }
        let all_ff = [0xFFu8; 33];
        assert_eq!(find_byte_ff(&all_ff), Some(0));
        // Exhaustive check that no byte in `0x00..=0xFE` triggers a false positive.
        let non_ff: Vec<u8> = (0u8..=0xFE).collect();
        assert_eq!(find_byte_ff(&non_ff), None);
    }

    #[test]
    fn skip_jpeg_entropy_handles_stuffing_rst_fill_and_eof() {
        assert_eq!(skip_jpeg_entropy_to_marker(&[]), None);
        assert_eq!(skip_jpeg_entropy_to_marker(&[0xFE; 40]), None);
        assert_eq!(skip_jpeg_entropy_to_marker(&[0x11, 0xFF]), Some((1, false)));
        assert_eq!(
            skip_jpeg_entropy_to_marker(&[0x11, 0xFF, 0xFF, 0xFF]),
            Some((1, false))
        );

        let mut stream = vec![0xFE; 15];
        // Stuffed byte crossing a 16-byte chunk boundary + multi-fill stuffed byte.
        stream.extend_from_slice(&[0xFF, 0x00, 0x80, 0xFF, 0xFF, 0x00]);
        for rst in 0xD0u8..=0xD7 {
            stream.extend_from_slice(&[0x7F, 0xFF, rst]);
        }
        assert_eq!(skip_jpeg_entropy_to_marker(&stream), None);

        let marker_pos = stream.len();
        stream.extend_from_slice(&[0xFF, 0xFF, 0xD9, 0x00]);
        assert_eq!(
            skip_jpeg_entropy_to_marker(&stream),
            Some((marker_pos, true))
        );
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn jpeg_preflight_hints_match_scan_jpeg_metadata_edge_cases() {
        use super::check_container_preflight_with_hints;
        use crate::exif::JPEG_EXIF_PREFIX;
        use crate::gainmap::{
            ISO_21496_1_URN, JPEG_MPF_PREFIX, JPEG_XMP_PREFIX, scan_jpeg_metadata,
        };
        use libimg_core::{Orientation, ResourceBudget};

        fn push_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
            out.extend_from_slice(&[0xFF, marker]);
            out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(payload);
        }

        // First EXIF has no orientation; second EXIF carries orientation=6 (Rotate90).
        // `hints.exif_span` must keep the FIRST EXIF (matching `scan_jpeg_metadata`), while
        // `report.orientation` keeps the first parsed orientation (6).
        let mut exif1 = JPEG_EXIF_PREFIX.to_vec();
        exif1.extend_from_slice(b"no-tiff");
        let mut exif2 = JPEG_EXIF_PREFIX.to_vec();
        exif2.extend_from_slice(&[
            b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // LE TIFF header
            0x01, 0x00, // 1 IFD entry
            0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00,
            0x00, // orient=6
            0x00, 0x00, 0x00, 0x00, // next IFD = 0
        ]);
        // Place ISO 21496-1 BEFORE XMP hdrgm so `has_gain_map` is already true when XMP arrives.
        let mut iso = ISO_21496_1_URN.to_vec();
        iso.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        let mut xmp = JPEG_XMP_PREFIX.to_vec();
        xmp.extend_from_slice(b"<x hdrgm:Version=\"1.0\"/>");
        let mut mpf = JPEG_MPF_PREFIX.to_vec();
        mpf.extend_from_slice(b"II*\0");

        let mut jpg = vec![0xFF, 0xD8];
        push_seg(&mut jpg, 0xE1, &exif1);
        push_seg(&mut jpg, 0xE1, &exif2);
        push_seg(&mut jpg, 0xE2, &iso);
        push_seg(&mut jpg, 0xE1, &xmp);
        push_seg(&mut jpg, 0xE2, &mpf);
        // Duplicate ISO/XMP/MPF segments must not overwrite the first.
        let mut iso2 = ISO_21496_1_URN.to_vec();
        iso2.extend_from_slice(&[0x99]);
        push_seg(&mut jpg, 0xE2, &iso2);
        let mut xmp2 = JPEG_XMP_PREFIX.to_vec();
        xmp2.extend_from_slice(b"<x hdrgm:Version=\"2.0\"/>");
        push_seg(&mut jpg, 0xE1, &xmp2);
        let mut mpf2 = JPEG_MPF_PREFIX.to_vec();
        mpf2.extend_from_slice(b"MM\0*");
        push_seg(&mut jpg, 0xE2, &mpf2);
        // SOF2 (progressive) 1x1, 1 component, 8-bit.
        push_seg(&mut jpg, 0xC2, &[8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
        // Two SOS scans with stuffed 0xFF 0x00 and RST0/RST7 across 16-byte boundaries.
        push_seg(&mut jpg, 0xDA, &[1, 1, 0, 0, 0, 0]);
        jpg.extend_from_slice(&[0xFE; 19]);
        jpg.extend_from_slice(&[0xFF, 0x00, 0xFF, 0xD0, 0x12, 0xFF, 0xFF, 0xD7]);
        push_seg(&mut jpg, 0xDA, &[1, 1, 0, 1, 63, 0]);
        jpg.extend_from_slice(&[0x80; 23]);
        jpg.extend_from_slice(&[0xFF, 0xFF, 0xD9]);
        let expected_eoi = jpg.len();
        jpg.extend_from_slice(b"TRAILING_SECONDARY");

        let budget = ResourceBudget::default();
        let (report, hints) = check_container_preflight_with_hints(&jpg, &budget).unwrap();
        assert!(hints.jpeg.scanned);
        assert!(report.has_gain_map);
        assert_eq!(report.progressive_scans, 2);
        assert_eq!(report.orientation, Some(Orientation::Rotate90));
        let from_hints = hints.jpeg.to_meta_scan(&jpg);
        let from_scan = scan_jpeg_metadata(&jpg, &budget).unwrap();
        assert_eq!(from_hints, from_scan);
        assert_eq!(from_hints.exif, Some(b"no-tiff".as_slice()));
        assert_eq!(from_hints.iso_21496, Some([0u8; 4].as_slice()));
        assert_eq!(
            from_hints.gain_map_xmp,
            Some(b"<x hdrgm:Version=\"1.0\"/>".as_slice())
        );
        assert_eq!(from_hints.mpf.map(|(b, _)| b), Some(mpf.as_slice()));
        assert_eq!(from_hints.eoi_end, expected_eoi);
    }

    #[cfg(feature = "jpeg_encode")]
    #[test]
    fn jpeg_decode_and_embed_skip_redundant_metadata_scan() {
        use super::PREFLIGHT_CALLS;
        use crate::gainmap::JPEG_META_SCAN_CALLS;
        use crate::{
            CodecFormat, JpegMetadata, PreflightedBytes, decode_auto, decode_jpeg,
            embed_jpeg_metadata, encode_jpeg,
        };
        use libimg_core::{ImageSpec, Orientation, PixelFormat, ResourceBudget};

        fn count_both<T>(f: impl FnOnce() -> T) -> (usize, usize, T) {
            PREFLIGHT_CALLS.with(|c| c.set(0));
            JPEG_META_SCAN_CALLS.with(|c| c.set(0));
            let out = f();
            (
                PREFLIGHT_CALLS.with(std::cell::Cell::get),
                JPEG_META_SCAN_CALLS.with(std::cell::Cell::get),
                out,
            )
        }

        let budget = ResourceBudget::default();
        let spec = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
        let px: Vec<u8> = (0..8 * 8 * 3).map(|i| (i * 13) as u8).collect();
        let jpg = encode_jpeg(&spec, &px).unwrap();

        let (pf, ms, d1) = count_both(|| decode_jpeg(&jpg, &budget).unwrap());
        assert_eq!((pf, ms), (1, 0));

        let (pf, ms, (fmt, d2)) = count_both(|| decode_auto(&jpg, &budget).unwrap());
        assert_eq!((pf, ms), (1, 0));
        assert_eq!(fmt, CodecFormat::Jpeg);
        assert_eq!(d2.data, d1.data);

        let (pf, ms, d3) = count_both(|| {
            PreflightedBytes::check(&jpg, &budget)
                .unwrap()
                .decode_format(CodecFormat::Jpeg)
                .unwrap()
        });
        assert_eq!((pf, ms), (1, 0));
        assert_eq!(d3.data, d1.data);

        let (pf, ms, remuxed) = count_both(|| {
            embed_jpeg_metadata(
                &jpg,
                &JpegMetadata {
                    orientation: Some(Orientation::Rotate180),
                    ..JpegMetadata::default()
                },
                &budget,
            )
            .unwrap()
        });
        assert_eq!((pf, ms), (1, 0));
        let (pf, ms, d4) = count_both(|| decode_jpeg(&remuxed, &budget).unwrap());
        assert_eq!((pf, ms), (1, 0));
        assert_eq!(d4.spec.orientation, Some(Orientation::Rotate180));
        assert_eq!(d4.data, d1.data);
    }
}
