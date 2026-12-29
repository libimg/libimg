//! Clean-room TIFF 6.0 and BigTIFF decoder and encoder (`#![forbid(unsafe_code)]`).

mod compress;
mod decode;
mod encode;

use std::io::{self, Cursor, Seek, SeekFrom, Write};

use libimg_core::{
    BudgetKind, DecodeCapabilities, ImageSpec, ImgError, ImgResult, ResourceBudget, SampleType,
    SeekTier,
};

use self::decode::decode_page_from_slice;
pub(crate) use self::decode::{TiffChunkKind, TiffChunkTable, TiffPageInfo, TiffReader};
use self::encode::{TiffPageMeta, TiffWriter};
use crate::exif::{
    estimate_exif_tiff_encode_bytes, extract_tiff_exif_and_orientation, parse_exif_for_tiff_encode,
};
use crate::sequence::{ImageFrame, ImageSequence, LoopCount};
use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_X_RESOLUTION: u16 = 282;
const TAG_Y_RESOLUTION: u16 = 283;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_RESOLUTION_UNIT: u16 = 296;
const TAG_PAGE_NUMBER: u16 = 297;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_INK_SET: u16 = 332;
const TAG_EXTRA_SAMPLES: u16 = 338;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_XMP: u16 = 700;
const TAG_EXIF_DIRECTORY: u16 = 34665;
const TAG_ICC_PROFILE: u16 = 34675;
const TAG_GPS_DIRECTORY: u16 = 34853;

const TYPE_BYTE: u16 = 1;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_IFD: u16 = 13;
const TYPE_LONG8: u16 = 16;
const TYPE_IFD8: u16 = 18;

const PHOTO_WHITE_IS_ZERO: u16 = 0;
const PHOTO_BLACK_IS_ZERO: u16 = 1;
const PHOTO_RGB: u16 = 2;
const PHOTO_CMYK: u16 = 5;

const SAMPLE_FORMAT_UINT: u16 = 1;
const SAMPLE_FORMAT_IEEEFP: u16 = 3;

const EXTRA_SAMPLES_ASSOCIATED_ALPHA: u16 = 1;
const EXTRA_SAMPLES_UNASSOCIATED_ALPHA: u16 = 2;

const TIFF_DEFAULT_STRIP_TARGET_BYTES: u64 = 1_000_000;

#[inline]
fn tiff_type_unit_size(field_type: u16) -> Option<usize> {
    match field_type {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 | 13 => Some(4),
        5 | 10 | 12 | 16 | 17 | 18 => Some(8),
        _ => None,
    }
}

/// Lossless strip compression method for TIFF encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TiffCompression {
    /// Uncompressed strip data (TIFF `Compression` tag `1`).
    #[default]
    Uncompressed,
    /// Lempel-Ziv-Welch lossless compression (TIFF `Compression` tag `5`).
    Lzw,
    /// Zlib/Deflate lossless compression at balanced level (TIFF `Compression` tag `8`).
    Deflate,
    /// Byte-oriented PackBits run-length encoding, one row per strip (TIFF `Compression` tag
    /// `32773`).
    PackBits,
}

impl TiffCompression {
    const fn tag_value(self) -> u16 {
        match self {
            Self::Uncompressed => 1,
            Self::Lzw => 5,
            Self::Deflate => 8,
            Self::PackBits => 32773,
        }
    }
}

/// Options controlling [`encode_tiff_with_options`], [`encode_tiff_pages_with_options`], and
/// [`encode_tiff_frames_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TiffEncodeOptions {
    /// Strip compression method (default [`TiffCompression::Uncompressed`]).
    pub compression: TiffCompression,
}

/// TIFF 6.0 §16 `InkSet` tag (`332`) for `PhotometricInterpretation = 5`
/// (`Separated`) CMYK images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u16)]
pub enum TiffInkSet {
    /// Standard CMYK ink ordering (`InkSet = 1`, default).
    #[default]
    Cmyk = 1,
    /// Non-CMYK separated inks (`InkSet = 2`).
    NotCmyk = 2,
}

impl TiffInkSet {
    /// Return the TIFF 6.0 `SHORT` tag value (`1` or `2`).
    #[inline]
    pub const fn tag_value(self) -> u16 {
        self as u16
    }
}

/// Options controlling [`encode_tiff_cmyk_with_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TiffCmykOptions {
    /// Strip compression method (default [`TiffCompression::Uncompressed`]).
    pub compression: TiffCompression,
    /// Optional `InkSet` tag (`332`) emitted on the CMYK IFD (default
    /// `Some(TiffInkSet::Cmyk)`; pass `None` to omit the tag).
    pub ink_set: Option<TiffInkSet>,
    /// Optional print resolution in pixels per inch (`>= 1`). When set, emits
    /// `XResolution = ppi/1`, `YResolution = ppi/1`, and `ResolutionUnit = 2`
    /// (inch).
    pub ppi: Option<u32>,
}

impl Default for TiffCmykOptions {
    fn default() -> Self {
        Self {
            compression: TiffCompression::Uncompressed,
            ink_set: Some(TiffInkSet::Cmyk),
            ppi: None,
        }
    }
}

#[derive(Clone, Copy)]
struct TiffEncodeExtras<'a> {
    ink_set: Option<TiffInkSet>,
    ppi: Option<u32>,
    xmp: Option<&'a [u8]>,
}

impl Default for TiffEncodeExtras<'_> {
    fn default() -> Self {
        Self {
            ink_set: Some(TiffInkSet::Cmyk),
            ppi: None,
            xmp: None,
        }
    }
}

/// In-memory `Write + Seek` buffer capping output length and capacity so
/// `output + reserved_scratch <= max_live_bytes` even when compression expands incompressible data.
struct BudgetedCursor {
    inner: Cursor<Vec<u8>>,
    out_limit: u64,
    reserved_scratch: u64,
    exceeded: Option<u64>,
}

impl BudgetedCursor {
    fn new(max_live_bytes: u64, reserved_scratch: u64) -> Self {
        Self {
            inner: Cursor::new(Vec::new()),
            out_limit: max_live_bytes.saturating_sub(reserved_scratch),
            reserved_scratch,
            exceeded: None,
        }
    }

    fn record_exceeded(&mut self, end: u64) -> io::Error {
        let observed = end.saturating_add(self.reserved_scratch);
        self.exceeded.get_or_insert(observed);
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            "TIFF encoded output exceeds ResourceBudget::max_live_bytes",
        )
    }
}

impl Write for BudgetedCursor {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(observed) = self.exceeded {
            return Err(self.record_exceeded(observed.saturating_sub(self.reserved_scratch)));
        }
        let end = match self.inner.position().checked_add(buf.len() as u64) {
            Some(end) if end <= self.out_limit => end,
            Some(end) => return Err(self.record_exceeded(end)),
            None => return Err(self.record_exceeded(u64::MAX)),
        };
        let end_usize = usize::try_from(end).map_err(|_| self.record_exceeded(end))?;
        let vec = self.inner.get_mut();
        if end_usize > vec.capacity() {
            let cap_limit = usize::try_from(self.out_limit).unwrap_or(usize::MAX);
            let target = vec
                .capacity()
                .saturating_mul(2)
                .max(end_usize)
                .min(cap_limit);
            if vec.try_reserve_exact(target - vec.len()).is_err() {
                return Err(self.record_exceeded(end));
            }
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl Seek for BudgetedCursor {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Decode the primary IFD (page 0) of a TIFF or BigTIFF image gated by
/// [`preflight::check_container_preflight`] (`B1–B10`, IFD cycles) and [`ResourceBudget`].
pub fn decode_tiff(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_tiff_preflighted(src, budget, &report, false)
}

pub(crate) fn decode_tiff_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Tiff {
        return Err(ImgError::malformed(
            format!("expected TIFF container, got {:?}", report.container),
            Some(0),
        ));
    }

    let mut reader = TiffReader::open(Cursor::new(src), budget)?;
    reader.set_simd_enabled(simd_enabled);
    decode_current_page(&mut reader, src, 0, report.frames.max(1), 0, 0, budget)
}

/// Decode every IFD page in a multi-page TIFF under cumulative `budget.max_frames` and
/// `budget.max_live_bytes` limits.
pub fn decode_tiff_pages(src: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<DecodedImage>> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Tiff {
        return Err(ImgError::malformed(
            format!("expected TIFF container, got {:?}", report.container),
            Some(0),
        ));
    }

    let total_pages = report.frames.max(1);
    budget.check_frames(total_pages)?;

    let mut reader = TiffReader::open(Cursor::new(src), budget)?;
    let mut pages = Vec::new();
    let mut cumulative_bytes = 0u64;
    let mut cumulative_meta_bytes = 0u64;

    loop {
        let next_idx = u32::try_from(pages.len() + 1)
            .map_err(|_| ImgError::overflow("tiff_page_index", Some(pages.len() as u64), None))?;
        budget.check_frames(next_idx)?;

        let page_idx = pages.len();
        let page = decode_current_page(
            &mut reader,
            src,
            page_idx,
            total_pages,
            cumulative_bytes,
            cumulative_meta_bytes,
            budget,
        )?;
        let page_exif_bytes = page.spec.exif.as_ref().map_or(0u64, |b| b.len() as u64);
        let page_icc_bytes = page
            .spec
            .color
            .icc_profile
            .as_ref()
            .map_or(0u64, |b| b.len() as u64);
        let page_meta_bytes = page_exif_bytes.checked_add(page_icc_bytes).ok_or_else(|| {
            ImgError::overflow(
                "tiff_page_meta_bytes",
                Some(page_exif_bytes),
                Some(page_icc_bytes),
            )
        })?;
        cumulative_meta_bytes = cumulative_meta_bytes
            .checked_add(page_meta_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "tiff_cumulative_meta_bytes",
                    Some(cumulative_meta_bytes),
                    Some(page_meta_bytes),
                )
            })?;
        if cumulative_meta_bytes > 0 {
            budget.check_metadata_bytes(cumulative_meta_bytes)?;
        }
        cumulative_bytes = cumulative_bytes
            .checked_add(page.data.len() as u64)
            .and_then(|v| v.checked_add(page_meta_bytes))
            .ok_or_else(|| {
                ImgError::overflow(
                    "tiff_cumulative_bytes",
                    Some(cumulative_bytes),
                    Some(page.data.len() as u64),
                )
            })?;
        budget.check_alloc_bytes(cumulative_bytes)?;
        pages.push(page);

        if !reader.more_images() {
            break;
        }
        reader.next_image(budget)?;
    }

    Ok(pages)
}

/// Decode every IFD page of a TIFF or BigTIFF container into a unified [`ImageSequence`].
///
/// Sequence `(width, height)` records page 0's dimensions (matching [`ImageSequence::from_frames`]),
/// and `loop_count` is [`LoopCount::ONCE`]; individual pages may carry heterogeneous dimensions
/// and pixel formats. Advisory `PageNumber` (tag 297) values never override the actual IFD count
/// or drive buffer allocation.
pub fn decode_tiff_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<ImageSequence> {
    let pages = decode_tiff_pages(src, budget)?;
    let frames = pages.into_iter().map(ImageFrame::new).collect();
    Ok(ImageSequence::from_frames(frames)?.with_loop_count(LoopCount::ONCE))
}

/// Encode a unified [`ImageSequence`] as a multi-page uncompressed TIFF container under
/// [`ResourceBudget::default()`].
pub fn encode_tiff_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    crate::sequence::encode_frames_with_budget(
        sequence,
        crate::CodecFormat::Tiff,
        &ResourceBudget::default(),
    )
}

/// Encode a unified [`ImageSequence`] as a multi-page TIFF container using `opts` under
/// [`ResourceBudget::default()`].
pub fn encode_tiff_frames_with_options(
    sequence: &ImageSequence,
    opts: TiffEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_tiff_frames_with_budget(sequence, opts, &ResourceBudget::default())
}

fn encode_tiff_frames_with_budget(
    sequence: &ImageSequence,
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    crate::sequence::validate_encode_sequence(sequence, budget)?;
    encode_tiff_sequence_with_options_and_budget(sequence, opts, budget)
}

/// Encode one or more [`DecodedImage`] pages into a multi-page uncompressed TIFF container
/// under [`ResourceBudget::default()`] without cloning input pixel buffers.
pub fn encode_tiff_pages(pages: &[DecodedImage]) -> ImgResult<Vec<u8>> {
    encode_tiff_pages_with_options(pages, TiffEncodeOptions::default())
}

/// Encode one or more [`DecodedImage`] pages into a multi-page TIFF container using `opts`
/// under [`ResourceBudget::default()`] without cloning input pixel buffers.
pub fn encode_tiff_pages_with_options(
    pages: &[DecodedImage],
    opts: TiffEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_tiff_pages_with_budget(pages, opts, &ResourceBudget::default())
}

fn encode_tiff_pages_with_budget(
    pages: &[DecodedImage],
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    if pages.is_empty() {
        return Err(ImgError::malformed(
            "multi-page TIFF requires at least one page",
            None,
        ));
    }
    let count = u32::try_from(pages.len())
        .map_err(|_| ImgError::overflow("tiff_page_count", Some(pages.len() as u64), None))?;
    budget.check_frames(count)?;
    encode_tiff_slices_with_budget(
        pages.iter().map(|img| (&img.spec, img.data.as_slice())),
        opts,
        budget,
    )
}

/// Encode a unified [`ImageSequence`] as a multi-page uncompressed TIFF container under `budget`.
pub(crate) fn encode_tiff_sequence_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_tiff_sequence_inner::<{ !cfg!(target_arch = "wasm32") }>(
        sequence,
        TiffEncodeOptions::default(),
        budget,
    )
}

fn encode_tiff_sequence_with_options_and_budget(
    sequence: &ImageSequence,
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_tiff_sequence_inner::<true>(sequence, opts, budget)
}

fn encode_tiff_sequence_inner<const FULL: bool>(
    sequence: &ImageSequence,
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    for f in &sequence.frames {
        if f.x_offset != 0 || f.y_offset != 0 {
            return Err(ImgError::unsupported(
                format!(
                    "multi-page TIFF encoder does not support non-zero frame offsets ({}, {})",
                    f.x_offset, f.y_offset
                ),
                None,
            ));
        }
    }
    let pages: Vec<(&ImageSpec, &[u8])> = sequence
        .frames
        .iter()
        .map(|f| (&f.image.spec, f.image.data.as_slice()))
        .collect();
    encode_tiff_slices_inner::<FULL>(&pages, opts, TiffEncodeExtras::default(), budget)
}

fn encode_tiff_slices_with_budget<'a, I>(
    images: I,
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>>
where
    I: Iterator<Item = (&'a ImageSpec, &'a [u8])> + Clone,
{
    let pages: Vec<(&ImageSpec, &[u8])> = images.collect();
    encode_tiff_slices_inner::<true>(&pages, opts, TiffEncodeExtras::default(), budget)
}

fn encode_tiff_slices_inner<const FULL: bool>(
    images: &[(&ImageSpec, &[u8])],
    opts: TiffEncodeOptions,
    extras: TiffEncodeExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    if extras.ppi == Some(0) {
        return Err(ImgError::malformed(
            "TIFF print resolution (ppi) must be strictly positive",
            None,
        ));
    }
    let xmp_bytes = extras.xmp.filter(|b| !b.is_empty());
    let mut cumulative_out = 0u64;
    let mut cumulative_meta = 0u64;
    let mut max_scratch = 0u64;
    let mut page_count = 0usize;
    for &(spec, data) in images {
        let is_first = page_count == 0;
        page_count += 1;
        budget.check_spec(spec)?;
        validate_tiff_encode_input(spec, data)?;
        let page_bytes = data.len() as u64;
        let row_bytes = u64::from(spec.width)
            .checked_mul(u64::from(spec.format.channel_count()))
            .and_then(|s| s.checked_mul(spec.format.bytes_per_sample() as u64))
            .ok_or_else(|| ImgError::overflow("tiff_encode_row_bytes", None, None))?;
        let rows_per_strip = match opts.compression {
            TiffCompression::PackBits => 1,
            TiffCompression::Uncompressed | TiffCompression::Lzw | TiffCompression::Deflate => {
                TIFF_DEFAULT_STRIP_TARGET_BYTES.div_ceil(row_bytes)
            }
        };
        let strip_count = u64::from(spec.height).div_ceil(rows_per_strip);
        budget.check_tile_count(strip_count)?;
        let strip_table_bytes = if strip_count > 1 {
            strip_count
                .checked_mul(8)
                .ok_or_else(|| ImgError::overflow("tiff_strip_table_bytes", None, None))?
        } else {
            0
        };
        let exif_expanded = match spec.exif.as_deref() {
            Some(exif) => estimate_exif_tiff_encode_bytes(exif, budget)?,
            None => 0,
        };
        let page_xmp_len = if is_first {
            xmp_bytes.map_or(0u64, |b| b.len() as u64)
        } else {
            0
        };
        let meta_bytes = (spec.color.icc_profile.as_ref().map_or(0, |b| b.len()) as u64)
            .checked_add(exif_expanded)
            .and_then(|v| v.checked_add(page_xmp_len))
            .ok_or_else(|| ImgError::overflow("tiff_page_meta_bytes", None, None))?;
        cumulative_meta = cumulative_meta
            .checked_add(meta_bytes)
            .ok_or_else(|| ImgError::overflow("tiff_cumulative_meta_bytes", None, None))?;
        if cumulative_meta > 0 {
            budget.check_metadata_bytes(cumulative_meta)?;
        }
        cumulative_out = cumulative_out
            .checked_add(page_bytes)
            .and_then(|v| v.checked_add(meta_bytes))
            .and_then(|v| v.checked_add(strip_table_bytes))
            .ok_or_else(|| ImgError::overflow("tiff_encode_total_bytes", None, None))?;
        let pixel_scratch = if spec.format.sample_type != SampleType::U8 {
            page_bytes
        } else {
            0
        };
        let page_scratch = pixel_scratch
            .checked_add(exif_expanded)
            .ok_or_else(|| ImgError::overflow("tiff_encode_scratch_bytes", None, None))?;
        max_scratch = max_scratch.max(page_scratch);
    }
    let peak = cumulative_out
        .checked_add(max_scratch)
        .ok_or_else(|| ImgError::overflow("tiff_encode_peak_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let total_pages_u16 = u16::try_from(page_count).unwrap_or(0);
    let mut cur = BudgetedCursor::new(budget.max_live_bytes, max_scratch);
    let encode_res = (|| -> ImgResult<()> {
        let mut writer = TiffWriter::new(&mut cur, opts.compression)?;
        for (idx, &(spec, data)) in images.iter().enumerate() {
            let page_number = if page_count > 1 {
                u16::try_from(idx).ok().map(|p| [p, total_pages_u16])
            } else {
                None
            };
            let page_extras = TiffEncodeExtras {
                ink_set: extras.ink_set,
                ppi: extras.ppi,
                xmp: if idx == 0 { xmp_bytes } else { None },
            };
            encode_tiff_page::<_, FULL>(&mut writer, spec, data, page_number, page_extras, budget)?;
        }
        Ok(())
    })();
    if let Some(observed) = cur.exceeded {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            observed,
        ));
    }
    encode_res?;
    Ok(cur.inner.into_inner())
}

/// Encode an interleaved [`ImageSpec`] + pixel buffer into an uncompressed TIFF container under
/// [`ResourceBudget::default()`].
///
/// Supports `Gray8`, `Gray16`, `GrayAlpha8`, `GrayAlpha16`, `Rgb8`, `Rgb16`, `Rgba8`, `Rgba16`,
/// `Cmyk8`, `Cmyk16`, `Gray32F`, `GrayAlpha32F`, `Rgb32F`, and `Rgba32F`.
pub fn encode_tiff(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_tiff_slices_inner::<{ !cfg!(target_arch = "wasm32") }>(
        &[(spec, data)],
        TiffEncodeOptions::default(),
        TiffEncodeExtras::default(),
        &ResourceBudget::default(),
    )
}

/// Encode an interleaved [`ImageSpec`] + pixel buffer into a TIFF container using `opts` under
/// [`ResourceBudget::default()`].
///
/// Supports `Gray8`, `Gray16`, `GrayAlpha8`, `GrayAlpha16`, `Rgb8`, `Rgb16`, `Rgba8`, `Rgba16`,
/// `Cmyk8`, `Cmyk16`, `Gray32F`, `GrayAlpha32F`, `Rgb32F`, and `Rgba32F`.
pub fn encode_tiff_with_options(
    spec: &ImageSpec,
    data: &[u8],
    opts: TiffEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_tiff_with_budget(spec, data, opts, &ResourceBudget::default())
}

/// Encode an interleaved [`ImageSpec`] + pixel buffer into a TIFF container using `opts` under an
/// explicit [`ResourceBudget`].
///
/// Supports `Gray8`, `Gray16`, `GrayAlpha8`, `GrayAlpha16`, `Rgb8`, `Rgb16`, `Rgba8`, `Rgba16`,
/// `Cmyk8`, `Cmyk16`, `Gray32F`, `GrayAlpha32F`, `Rgb32F`, and `Rgba32F`.
pub fn encode_tiff_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_tiff_slices_with_budget(std::iter::once((spec, data)), opts, budget)
}

/// Encode an interleaved 8-bit or 16-bit CMYK [`ImageSpec`] + pixel buffer into a TIFF 6.0
/// `Separated` container (`PhotometricInterpretation = 5`, `SamplesPerPixel = 4`) under `budget`.
///
/// Preserves `spec.color.icc_profile` (tag `34675`), `spec.exif`, and `spec.orientation`, and
/// honors `opts.compression`, optional `opts.ink_set` (tag `332`), and optional `opts.ppi`
/// (`XResolution`/`YResolution` with `ResolutionUnit = 2`).
pub fn encode_tiff_cmyk_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: TiffCmykOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if spec.format.layout != libimg_core::ChannelLayout::Cmyk {
        return Err(ImgError::unsupported(
            format!(
                "encode_tiff_cmyk_with_budget requires ChannelLayout::Cmyk, got {:?}",
                spec.format.layout
            ),
            None,
        ));
    }
    encode_tiff_slices_inner::<true>(
        &[(spec, data)],
        TiffEncodeOptions {
            compression: opts.compression,
        },
        TiffEncodeExtras {
            ink_set: opts.ink_set,
            ppi: opts.ppi,
            xmp: None,
        },
        budget,
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn encode_tiff_with_xmp_and_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: TiffEncodeOptions,
    xmp: Option<&[u8]>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_tiff_slices_inner::<true>(
        &[(spec, data)],
        opts,
        TiffEncodeExtras {
            xmp,
            ..TiffEncodeExtras::default()
        },
        budget,
    )
}

fn validate_tiff_encode_input(spec: &ImageSpec, data: &[u8]) -> ImgResult<()> {
    spec.format.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "TIFF dimensions must be strictly positive",
            None,
        ));
    }
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "TIFF encoder requires interleaved pixel data",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "TIFF input pixel buffer byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    Ok(())
}

fn encode_tiff_page<W: Write + Seek, const FULL: bool>(
    writer: &mut TiffWriter<W>,
    spec: &ImageSpec,
    data: &[u8],
    page_number: Option<[u16; 2]>,
    extras: TiffEncodeExtras<'_>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let parsed_exif = match spec.exif.as_deref() {
        Some(exif) => parse_exif_for_tiff_encode(exif, budget)?,
        None => None,
    };
    let exif_ifd_offset = match parsed_exif.as_ref() {
        Some(p) => writer.write_extra_ifd(&p.exif_ifd)?,
        None => None,
    };
    let gps_ifd_offset = match parsed_exif.as_ref() {
        Some(p) => writer.write_extra_ifd(&p.gps_ifd)?,
        None => None,
    };
    let ifd0_tags = parsed_exif.as_ref().map_or(&[][..], |p| p.ifd0.as_slice());
    let has_alpha = spec.format.layout.has_alpha();
    let meta = TiffPageMeta {
        icc: spec.color.icc_profile.as_deref(),
        xmp: extras.xmp,
        ink_set: extras.ink_set,
        ppi: extras.ppi,
        alpha: has_alpha.then_some(spec.color.alpha),
        orientation: spec.orientation,
        page_number,
        ifd0_tags,
        exif_ifd_offset,
        gps_ifd_offset,
    };
    writer.write_page::<FULL>(spec, data, &meta)
}

fn decode_current_page(
    reader: &mut TiffReader<Cursor<&[u8]>>,
    src: &[u8],
    page_index: usize,
    frame_count: u32,
    prior_bytes: u64,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let (mut spec, info) = reader.inspect_page(frame_count, budget)?;
    let icc_bytes = spec
        .color
        .icc_profile
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let meta_with_icc = prior_meta_bytes.checked_add(icc_bytes).ok_or_else(|| {
        ImgError::overflow(
            "tiff_cumulative_icc_bytes",
            Some(prior_meta_bytes),
            Some(icc_bytes),
        )
    })?;
    if meta_with_icc > 0 {
        budget.check_metadata_bytes(meta_with_icc)?;
    }
    let held_with_icc = prior_bytes.checked_add(icc_bytes).ok_or_else(|| {
        ImgError::overflow("tiff_held_icc_bytes", Some(prior_bytes), Some(icc_bytes))
    })?;
    budget.check_alloc_bytes(held_with_icc)?;
    let mut exif_budget = budget.clone();
    exif_budget.max_live_bytes = budget.max_live_bytes.saturating_sub(held_with_icc);
    let (exif_orient, exif_blob) =
        extract_tiff_exif_and_orientation(src, page_index, meta_with_icc, &exif_budget)?;
    let exif_bytes = exif_blob.as_ref().map_or(0u64, |b| b.len() as u64);
    if spec.orientation.is_none() {
        spec.orientation = exif_orient;
    }
    spec.exif = exif_blob;
    let width = spec.width;
    let height = spec.height;
    let target_format = spec.format;
    budget.check_spec(&spec)?;

    let out_bytes = spec.buffer_bytes_u64()?;
    let raw_tiff_bytes = if info.is_cmyk {
        u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(4))
            .and_then(|s| s.checked_mul(target_format.bytes_per_sample() as u64))
            .ok_or_else(|| {
                ImgError::overflow(
                    "tiff_cmyk_bytes",
                    Some(u64::from(width)),
                    Some(u64::from(height)),
                )
            })?
    } else {
        out_bytes
    };
    let page_peak_bytes = out_bytes.max(raw_tiff_bytes);
    let total_need = held_with_icc
        .checked_add(exif_bytes)
        .and_then(|v| v.checked_add(page_peak_bytes))
        .ok_or_else(|| {
            ImgError::overflow(
                "tiff_cumulative_page_bytes",
                Some(held_with_icc),
                Some(page_peak_bytes),
            )
        })?;
    budget.check_alloc_bytes(total_need)?;

    let planes = match info.planar_config_tag {
        None | Some(1) => 1usize,
        Some(2) => usize::from(info.samples_per_pixel),
        Some(other) => {
            return Err(ImgError::malformed(
                format!("invalid TIFF PlanarConfiguration {other}"),
                None,
            ));
        }
    };
    let chunks_per_plane = match info.chunk_kind {
        TiffChunkKind::Strip {
            strips_per_plane, ..
        } => u64::from(strips_per_plane),
        TiffChunkKind::Tile {
            tiles_per_plane, ..
        } => u64::from(tiles_per_plane),
    };
    let expected_chunks_u64 = chunks_per_plane
        .checked_mul(planes as u64)
        .ok_or_else(|| ImgError::overflow("tiff_expected_chunks", None, None))?;
    budget.check_tile_count(expected_chunks_u64)?;
    let expected_chunks = usize::try_from(expected_chunks_u64)
        .map_err(|_| ImgError::overflow("tiff_expected_chunks", Some(expected_chunks_u64), None))?;

    let table = reader.load_chunk_table(&info, expected_chunks, budget)?;
    let data = decode_page_from_slice(src, &info, &table, reader.big_endian(), planes, budget)?;

    let mut capabilities = match info.chunk_kind {
        TiffChunkKind::Tile {
            tile_width,
            tile_height,
            cols,
            rows,
            ..
        } => DecodeCapabilities {
            seek_tier: SeekTier::TierATile2D,
            tile_shape: Some((tile_width, tile_height)),
            supports_roi: true,
            supports_streaming: false,
            max_bit_depth: target_format.bit_depth.bits(),
            min_working_set_bytes: u64::from(tile_width)
                .saturating_mul(u64::from(tile_height))
                .saturating_mul(target_format.bytes_per_pixel()? as u64),
            ..DecodeCapabilities::default()
        }
        .with_normalized_tile_grid(cols, rows),
        TiffChunkKind::Strip {
            strips_per_plane, ..
        } => DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: target_format.bit_depth.bits(),
            min_working_set_bytes: (spec.row_bytes()? as u64)
                .max(out_bytes.div_ceil(u64::from(strips_per_plane).max(1))),
            ..DecodeCapabilities::default()
        },
    };
    if info.is_cmyk || info.is_l1 {
        capabilities.supports_roi = false;
    }

    DecodedImage::new(spec, capabilities, data)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use libimg_core::PixelFormat;

    use super::*;

    #[test]
    fn compressed_encode_enforces_tight_budgets_and_expansion_cap() {
        let all = [
            TiffCompression::Uncompressed,
            TiffCompression::Lzw,
            TiffCompression::Deflate,
            TiffCompression::PackBits,
        ];

        // PackBits emits 1 row per strip, so height=16 hits max_tile_count=8 while single-strip
        // Uncompressed/Lzw/Deflate succeed.
        let spec = ImageSpec::new(32, 16, PixelFormat::GRAY8).unwrap();
        let data = vec![0x5Au8; 32 * 16];
        let tight_tiles = ResourceBudget {
            max_tile_count: 8,
            ..ResourceBudget::default()
        };
        for comp in all {
            let opts = TiffEncodeOptions { compression: comp };
            let res = encode_tiff_slices_with_budget(
                std::iter::once((&spec, data.as_slice())),
                opts,
                &tight_tiles,
            );
            if comp == TiffCompression::PackBits {
                assert!(
                    matches!(
                        res,
                        Err(ImgError::BudgetExceeded {
                            kind: BudgetKind::TileCount,
                            ..
                        })
                    ),
                    "expected TileCount for PackBits, got {res:?}"
                );
            } else {
                assert!(res.is_ok(), "expected Ok for {comp:?}, got {res:?}");
            }
        }

        // Incompressible pseudo-random input expands under LZW/Deflate/PackBits (plus IFD header);
        // BudgetedCursor rejects output exceeding max_live_bytes with BudgetKind::LiveBytes even
        // when the pre-check (raw page_bytes) passes.
        let noise_spec = ImageSpec::new(64, 64, PixelFormat::GRAY8).unwrap();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let noise: Vec<u8> = (0..64 * 64)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect();
        for comp in all {
            let opts = TiffEncodeOptions { compression: comp };
            let full = encode_tiff_with_options(&noise_spec, &noise, opts).unwrap();
            assert!(
                full.len() > noise.len(),
                "{comp:?} should exceed raw len on noise"
            );
            let one_short = ResourceBudget {
                max_live_bytes: (full.len() - 1) as u64,
                ..ResourceBudget::default()
            };
            let err = encode_tiff_slices_with_budget(
                std::iter::once((&noise_spec, noise.as_slice())),
                opts,
                &one_short,
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    ImgError::BudgetExceeded {
                        kind: BudgetKind::LiveBytes,
                        ..
                    }
                ),
                "expected LiveBytes for {comp:?}, got {err:?}"
            );
            let exact = ResourceBudget {
                max_live_bytes: full.len() as u64,
                ..ResourceBudget::default()
            };
            let ok = encode_tiff_slices_with_budget(
                std::iter::once((&noise_spec, noise.as_slice())),
                opts,
                &exact,
            )
            .unwrap();
            assert_eq!(ok, full);
        }

        // U16/F32 scratch accounting, max_frames, and max_metadata_bytes on pages & frames.
        let u16_spec = ImageSpec::new(16, 16, PixelFormat::GRAY16).unwrap();
        let u16_data = vec![0x11u8; 16 * 16 * 2]; // 512 B raw + 512 B scratch = 1024 B peak
        let tight_scratch = ResourceBudget {
            max_live_bytes: 900,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            encode_tiff_slices_with_budget(
                std::iter::once((&u16_spec, u16_data.as_slice())),
                TiffEncodeOptions {
                    compression: TiffCompression::Deflate,
                },
                &tight_scratch,
            ),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        let mut icc_spec = ImageSpec::new(8, 8, PixelFormat::GRAY8).unwrap();
        icc_spec.color.icc_profile = Some(Arc::from(vec![0u8; 64]));
        let p = DecodedImage::new(icc_spec, DecodeCapabilities::default(), vec![7u8; 64]).unwrap();
        let pages = [p.clone(), p.clone()];
        let seq = ImageSequence::from_frames(pages.iter().cloned().map(ImageFrame::new).collect())
            .unwrap();
        let tight_frames = ResourceBudget {
            max_frames: 1,
            ..ResourceBudget::default()
        };
        let tight_meta = ResourceBudget {
            max_metadata_bytes: 100,
            ..ResourceBudget::default()
        };
        for comp in all {
            let opts = TiffEncodeOptions { compression: comp };
            assert!(matches!(
                encode_tiff_pages_with_budget(&pages, opts, &tight_frames),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::Frames,
                    ..
                })
            ));
            assert!(matches!(
                encode_tiff_frames_with_budget(&seq, opts, &tight_frames),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::Frames,
                    ..
                })
            ));
            assert!(matches!(
                encode_tiff_pages_with_budget(&pages, opts, &tight_meta),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::MetadataBytes,
                    ..
                })
            ));
        }
    }
}
