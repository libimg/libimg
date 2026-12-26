use std::io::{self, Cursor, Seek, SeekFrom, Write};
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, Orientation, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use tiff::Directory;
use tiff::decoder::{ChunkType, Decoder, DecodingResult, Limits};
use tiff::encoder::colortype;
use tiff::encoder::compression::DeflateLevel;
use tiff::encoder::{Compression, DirectoryEncoder, TiffEncoder, TiffKindStandard};
use tiff::tags::{ExtraSamples, SampleFormat, Tag, Type};

use crate::exif::{
    RawTiffTag, TAG_ORIENTATION, estimate_exif_tiff_encode_bytes,
    extract_tiff_exif_and_orientation, parse_exif_for_tiff_encode,
};
use crate::sequence::{ImageFrame, ImageSequence, LoopCount};
use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

const TAG_PAGE_NUMBER: Tag = Tag::Unknown(297);
const TIFF_DEFAULT_STRIP_TARGET_BYTES: u64 = 1_000_000;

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
    fn to_tiff(self) -> Compression {
        match self {
            Self::Uncompressed => Compression::Uncompressed,
            Self::Lzw => Compression::Lzw,
            Self::Deflate => Compression::Deflate(DeflateLevel::Balanced),
            Self::PackBits => Compression::Packbits,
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
    decode_tiff_preflighted(src, budget, &report)
}

pub(crate) fn decode_tiff_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Tiff {
        return Err(ImgError::malformed(
            format!("expected TIFF container, got {:?}", report.container),
            Some(0),
        ));
    }

    let mut decoder = open_tiff_decoder(src, budget)?;
    decode_current_page(&mut decoder, src, 0, report.frames.max(1), 0, 0, budget)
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

    let mut decoder = open_tiff_decoder(src, budget)?;
    let mut pages = Vec::new();
    let mut cumulative_bytes = 0u64;
    let mut cumulative_meta_bytes = 0u64;

    loop {
        let next_idx = u32::try_from(pages.len() + 1)
            .map_err(|_| ImgError::overflow("tiff_page_index", Some(pages.len() as u64), None))?;
        budget.check_frames(next_idx)?;

        let page_idx = pages.len();
        let page = decode_current_page(
            &mut decoder,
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

        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|e| map_tiff_error(e, budget))?;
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
    encode_tiff_sequence_with_options_and_budget(sequence, TiffEncodeOptions::default(), budget)
}

fn encode_tiff_sequence_with_options_and_budget(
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
    encode_tiff_slices_with_budget(
        sequence
            .frames
            .iter()
            .map(|f| (&f.image.spec, f.image.data.as_slice())),
        opts,
        budget,
    )
}

fn encode_tiff_slices_with_budget<'a, I>(
    images: I,
    opts: TiffEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>>
where
    I: Iterator<Item = (&'a ImageSpec, &'a [u8])> + Clone,
{
    budget.validate()?;
    let mut cumulative_out = 0u64;
    let mut cumulative_meta = 0u64;
    let mut max_scratch = 0u64;
    let mut page_count = 0usize;
    for (spec, data) in images.clone() {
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
        let meta_bytes = (spec.color.icc_profile.as_ref().map_or(0, |b| b.len()) as u64)
            .checked_add(exif_expanded)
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
        let mut encoder = TiffEncoder::new(&mut cur)
            .map_err(map_tiff_encode_error)?
            .with_compression(opts.compression.to_tiff());
        for (idx, (spec, data)) in images.enumerate() {
            let page_number = if page_count > 1 {
                u16::try_from(idx).ok().map(|p| [p, total_pages_u16])
            } else {
                None
            };
            encode_tiff_page(&mut encoder, spec, data, page_number, budget)?;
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
/// `Gray32F`, `Rgb32F`, and `Rgba32F`.
pub fn encode_tiff(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_tiff_with_options(spec, data, TiffEncodeOptions::default())
}

/// Encode an interleaved [`ImageSpec`] + pixel buffer into a TIFF container using `opts` under
/// [`ResourceBudget::default()`].
///
/// Supports `Gray8`, `Gray16`, `GrayAlpha8`, `GrayAlpha16`, `Rgb8`, `Rgb16`, `Rgba8`, `Rgba16`,
/// `Gray32F`, `Rgb32F`, and `Rgba32F`.
pub fn encode_tiff_with_options(
    spec: &ImageSpec,
    data: &[u8],
    opts: TiffEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_tiff_slices_with_budget(
        std::iter::once((spec, data)),
        opts,
        &ResourceBudget::default(),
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

struct TiffPageMeta<'a> {
    icc: Option<&'a [u8]>,
    alpha: Option<AlphaMode>,
    orientation: Option<Orientation>,
    page_number: Option<[u16; 2]>,
    ifd0_tags: &'a [RawTiffTag],
    exif_ifd_offset: Option<u32>,
    gps_ifd_offset: Option<u32>,
}

fn write_raw_tags_to_dir<W: std::io::Write + std::io::Seek>(
    dir_enc: &mut DirectoryEncoder<'_, W, TiffKindStandard>,
    tags: &[RawTiffTag],
    skip_orientation: bool,
) -> ImgResult<()> {
    if tags.is_empty() {
        return Ok(());
    }
    let mut dir = Directory::empty();
    for raw in tags {
        if skip_orientation && raw.tag == TAG_ORIENTATION {
            continue;
        }
        let Some(ty) = Type::from_u16(raw.field_type) else {
            continue;
        };
        let unit = preflight::tiff_field_type_size(raw.field_type) as usize;
        if unit == 0 || !raw.bytes.len().is_multiple_of(unit) {
            continue;
        }
        let entry = dir_enc
            .write_entry_bytes(ty, &raw.bytes)
            .map_err(map_tiff_encode_error)?;
        dir.extend([(Tag::from_u16_exhaustive(raw.tag), entry)]);
    }
    dir_enc.extend_from(&dir);
    Ok(())
}

fn write_extra_exif_ifd<W: std::io::Write + std::io::Seek>(
    encoder: &mut TiffEncoder<W>,
    tags: &[RawTiffTag],
) -> ImgResult<Option<u32>> {
    if tags.is_empty() {
        return Ok(None);
    }
    let mut sub = encoder.extra_directory().map_err(map_tiff_encode_error)?;
    write_raw_tags_to_dir(&mut sub, tags, false)?;
    let off = sub.finish_with_offsets().map_err(map_tiff_encode_error)?;
    Ok(Some(off.offset))
}

fn encode_tiff_page<W: std::io::Write + std::io::Seek>(
    encoder: &mut TiffEncoder<W>,
    spec: &ImageSpec,
    data: &[u8],
    page_number: Option<[u16; 2]>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let parsed_exif = match spec.exif.as_deref() {
        Some(exif) => parse_exif_for_tiff_encode(exif, budget)?,
        None => None,
    };
    let exif_ifd_offset = match parsed_exif.as_ref() {
        Some(p) => write_extra_exif_ifd(encoder, &p.exif_ifd)?,
        None => None,
    };
    let gps_ifd_offset = match parsed_exif.as_ref() {
        Some(p) => write_extra_exif_ifd(encoder, &p.gps_ifd)?,
        None => None,
    };
    let ifd0_tags = parsed_exif.as_ref().map_or(&[][..], |p| p.ifd0.as_slice());
    let has_alpha = spec.format.layout.has_alpha();
    let meta = TiffPageMeta {
        icc: spec.color.icc_profile.as_deref(),
        alpha: has_alpha.then_some(spec.color.alpha),
        orientation: spec.orientation,
        page_number,
        ifd0_tags,
        exif_ifd_offset,
        gps_ifd_offset,
    };

    match (
        spec.format.sample_type,
        spec.format.bit_depth,
        spec.format.layout,
    ) {
        (SampleType::U8, BitDepth::B8, ChannelLayout::Gray) => {
            encode_with_colortype::<colortype::Gray8, _>(
                encoder,
                spec.width,
                spec.height,
                data,
                &meta,
            )
        }
        (SampleType::U8, BitDepth::B8, ChannelLayout::GrayAlpha) => {
            encode_with_colortype::<GrayA8, _>(encoder, spec.width, spec.height, data, &meta)
        }
        (SampleType::U8, BitDepth::B8, ChannelLayout::Rgb) => {
            encode_with_colortype::<colortype::RGB8, _>(
                encoder,
                spec.width,
                spec.height,
                data,
                &meta,
            )
        }
        (SampleType::U8, BitDepth::B8, ChannelLayout::Rgba) => {
            encode_with_colortype::<colortype::RGBA8, _>(
                encoder,
                spec.width,
                spec.height,
                data,
                &meta,
            )
        }
        (SampleType::U16, BitDepth::B16, ChannelLayout::Gray) => {
            let samples = bytes_to_u16_vec(data);
            encode_with_colortype::<colortype::Gray16, _>(
                encoder,
                spec.width,
                spec.height,
                &samples,
                &meta,
            )
        }
        (SampleType::U16, BitDepth::B16, ChannelLayout::GrayAlpha) => {
            let samples = bytes_to_u16_vec(data);
            encode_with_colortype::<GrayA16, _>(encoder, spec.width, spec.height, &samples, &meta)
        }
        (SampleType::U16, BitDepth::B16, ChannelLayout::Rgb) => {
            let samples = bytes_to_u16_vec(data);
            encode_with_colortype::<colortype::RGB16, _>(
                encoder,
                spec.width,
                spec.height,
                &samples,
                &meta,
            )
        }
        (SampleType::U16, BitDepth::B16, ChannelLayout::Rgba) => {
            let samples = bytes_to_u16_vec(data);
            encode_with_colortype::<colortype::RGBA16, _>(
                encoder,
                spec.width,
                spec.height,
                &samples,
                &meta,
            )
        }
        (SampleType::F32, BitDepth::B32, ChannelLayout::Gray) => {
            let samples = bytes_to_f32_vec(data);
            encode_with_colortype::<colortype::Gray32Float, _>(
                encoder,
                spec.width,
                spec.height,
                &samples,
                &meta,
            )
        }
        (SampleType::F32, BitDepth::B32, ChannelLayout::Rgb) => {
            let samples = bytes_to_f32_vec(data);
            encode_with_colortype::<colortype::RGB32Float, _>(
                encoder,
                spec.width,
                spec.height,
                &samples,
                &meta,
            )
        }
        (SampleType::F32, BitDepth::B32, ChannelLayout::Rgba) => {
            let samples = bytes_to_f32_vec(data);
            encode_with_colortype::<colortype::RGBA32Float, _>(
                encoder,
                spec.width,
                spec.height,
                &samples,
                &meta,
            )
        }
        (st, bd, layout) => Err(ImgError::unsupported(
            format!("TIFF encoder does not support {st:?} {bd:?}-bit {layout:?}"),
            None,
        )),
    }
}

struct GrayA8;
impl colortype::ColorType for GrayA8 {
    type Inner = u8;
    const TIFF_VALUE: tiff::tags::PhotometricInterpretation =
        tiff::tags::PhotometricInterpretation::BlackIsZero;
    const BITS_PER_SAMPLE: &'static [u16] = &[8, 8];
    const SAMPLE_FORMAT: &'static [SampleFormat] = &[SampleFormat::Uint; 2];

    fn horizontal_predict(row: &[Self::Inner], result: &mut Vec<Self::Inner>) {
        if row.len() < 2 {
            return;
        }
        result.extend_from_slice(&row[..2]);
        for (prev, cur) in row.iter().zip(&row[2..]) {
            result.push(cur.wrapping_sub(*prev));
        }
    }
}

struct GrayA16;
impl colortype::ColorType for GrayA16 {
    type Inner = u16;
    const TIFF_VALUE: tiff::tags::PhotometricInterpretation =
        tiff::tags::PhotometricInterpretation::BlackIsZero;
    const BITS_PER_SAMPLE: &'static [u16] = &[16, 16];
    const SAMPLE_FORMAT: &'static [SampleFormat] = &[SampleFormat::Uint; 2];

    fn horizontal_predict(row: &[Self::Inner], result: &mut Vec<Self::Inner>) {
        if row.len() < 2 {
            return;
        }
        result.extend_from_slice(&row[..2]);
        for (prev, cur) in row.iter().zip(&row[2..]) {
            result.push(cur.wrapping_sub(*prev));
        }
    }
}

fn encode_with_colortype<C, W>(
    encoder: &mut TiffEncoder<W>,
    width: u32,
    height: u32,
    samples: &[C::Inner],
    meta: &TiffPageMeta<'_>,
) -> ImgResult<()>
where
    C: colortype::ColorType,
    W: std::io::Write + std::io::Seek,
    [C::Inner]: tiff::encoder::TiffValue,
{
    let mut img = encoder
        .new_image::<C>(width, height)
        .map_err(map_tiff_encode_error)?;
    if let Some(alpha_mode) = meta.alpha {
        let extra = match alpha_mode {
            AlphaMode::Premultiplied => ExtraSamples::AssociatedAlpha.to_u16(),
            AlphaMode::Straight | AlphaMode::Opaque => ExtraSamples::UnassociatedAlpha.to_u16(),
        };
        img.encoder()
            .write_tag(Tag::ExtraSamples, &[extra][..])
            .map_err(map_tiff_encode_error)?;
    }
    if let Some(icc_bytes) = meta.icc {
        img.encoder()
            .write_tag(Tag::IccProfile, icc_bytes)
            .map_err(map_tiff_encode_error)?;
    }
    write_raw_tags_to_dir(img.encoder(), meta.ifd0_tags, meta.orientation.is_some())?;
    if let Some(orientation) = meta.orientation {
        img.encoder()
            .write_tag(Tag::Orientation, orientation.to_exif())
            .map_err(map_tiff_encode_error)?;
    }
    if let Some(page_number) = meta.page_number {
        img.encoder()
            .write_tag(TAG_PAGE_NUMBER, &page_number[..])
            .map_err(map_tiff_encode_error)?;
    }
    if let Some(off) = meta.exif_ifd_offset {
        img.encoder()
            .write_tag(Tag::ExifDirectory, off)
            .map_err(map_tiff_encode_error)?;
    }
    if let Some(off) = meta.gps_ifd_offset {
        img.encoder()
            .write_tag(Tag::GpsDirectory, off)
            .map_err(map_tiff_encode_error)?;
    }
    img.write_data(samples).map_err(map_tiff_encode_error)
}

fn open_tiff_decoder<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<Decoder<Cursor<&'a [u8]>>> {
    let mut limits = Limits::default();
    limits.decoding_buffer_size = usize::try_from(budget.max_live_bytes).unwrap_or(usize::MAX);
    limits.ifd_value_size = usize::try_from(budget.max_metadata_bytes).unwrap_or(usize::MAX);
    limits.intermediate_buffer_size =
        usize::try_from(budget.max_chunk_bytes.min(budget.max_live_bytes)).unwrap_or(usize::MAX);
    let decoder = Decoder::new(Cursor::new(src))
        .map_err(|e| map_tiff_error(e, budget))?
        .with_limits(limits);
    Ok(decoder)
}

pub(crate) fn inspect_tiff_page_spec<R: std::io::Read + std::io::Seek>(
    decoder: &mut Decoder<R>,
    frame_count: u32,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, bool, bool)> {
    let (width, height) = decoder
        .dimensions()
        .map_err(|e| map_tiff_error(e, budget))?;
    budget.check_dimensions(width, height)?;

    let tiff_ct = decoder.colortype().map_err(|e| map_tiff_error(e, budget))?;
    let sample_formats = decoder
        .find_tag_unsigned_vec::<u16>(Tag::SampleFormat)
        .map_err(|e| map_tiff_error(e, budget))?;
    match sample_formats {
        Some(formats) if !formats.is_empty() => {
            for sf in formats {
                validate_tiff_sample_format(sf, tiff_ct)?;
            }
        }
        _ => {
            // Per TIFF 6.0 §8, omitted SampleFormat defaults to 1 (Uint).
            validate_tiff_sample_format(SampleFormat::Uint.to_u16(), tiff_ct)?;
        }
    }
    let extra_samples = decoder
        .find_tag_unsigned_vec::<u16>(Tag::ExtraSamples)
        .map_err(|e| map_tiff_error(e, budget))?;
    let has_alpha_extra = extra_samples.as_ref().is_some_and(|vals| {
        vals.first().is_some_and(|&v| {
            v == ExtraSamples::AssociatedAlpha.to_u16()
                || v == ExtraSamples::UnassociatedAlpha.to_u16()
        })
    });
    let is_premultiplied = extra_samples
        .as_ref()
        .is_some_and(|vals| vals.first() == Some(&ExtraSamples::AssociatedAlpha.to_u16()));

    let (target_format, is_l1, is_cmyk) = map_tiff_colortype(tiff_ct, has_alpha_extra)?;
    let mut spec = ImageSpec::new(width, height, target_format)?;
    spec.frame_count = frame_count.max(1);

    let alpha_mode = if !target_format.layout.has_alpha() {
        AlphaMode::Opaque
    } else if is_premultiplied {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };
    let mut color = if target_format.sample_type == SampleType::F32 {
        ColorInfo {
            primaries: libimg_core::Primaries::Srgb,
            transfer: libimg_core::TransferFn::Linear,
            alpha: alpha_mode,
            cicp: None,
            icc_profile: None,
        }
    } else {
        let mut c = ColorInfo::srgb();
        c.alpha = alpha_mode;
        c
    };

    match decoder.get_tag_u8_vec(Tag::IccProfile) {
        Ok(icc) => {
            budget.check_metadata_bytes(icc.len() as u64)?;
            color.icc_profile = Some(Arc::from(icc));
        }
        Err(err @ tiff::TiffError::LimitsExceeded) => return Err(map_tiff_error(err, budget)),
        Err(_) => {}
    }
    spec.color = color;
    if let Ok(Some(raw_orient)) = decoder.find_tag_unsigned::<u16>(Tag::Orientation) {
        spec.orientation = Orientation::from_exif(raw_orient);
    }
    Ok((spec, is_l1, is_cmyk))
}

fn decode_current_page(
    decoder: &mut Decoder<Cursor<&[u8]>>,
    src: &[u8],
    page_index: usize,
    frame_count: u32,
    prior_bytes: u64,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let (mut spec, is_l1, is_cmyk) = inspect_tiff_page_spec(decoder, frame_count, budget)?;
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
    let raw_tiff_bytes = if is_cmyk {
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

    let chunk_type = decoder.get_chunk_type();
    let (tile_shape, chunk_count) = match chunk_type {
        ChunkType::Tile => {
            let (tw, th) = decoder.chunk_dimensions();
            let tc = u64::from(decoder.tile_count().unwrap_or(1));
            budget.check_tile_count(tc)?;
            (Some((tw, th)), tc)
        }
        ChunkType::Strip => {
            let sc = u64::from(decoder.strip_count().unwrap_or(1));
            budget.check_tile_count(sc)?;
            (None, sc)
        }
    };

    let mut buffer = DecodingResult::U8(Vec::new());
    let layout = decoder
        .read_image_to_buffer(&mut buffer)
        .map_err(|e| map_tiff_error(e, budget))?;

    if buffer.as_buffer(0).as_bytes().len() < layout.complete_len {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            layout.complete_len as u64,
        ));
    }

    let data = if layout.planes > 1 {
        if is_cmyk {
            return Err(ImgError::unsupported(
                "planar CMYK TIFF is not supported",
                None,
            ));
        }
        let plane_stride = layout
            .plane_stride
            .ok_or_else(|| ImgError::malformed("planar TIFF missing plane_stride", None))?
            .get();
        let expected_planes = usize::from(target_format.channel_count());
        let buf_view = buffer.as_buffer(0);
        let raw_bytes = buf_view.as_bytes();
        let planes: Vec<&[u8]> = raw_bytes.chunks_exact(plane_stride).collect();
        if planes.len() < expected_planes {
            return Err(ImgError::malformed(
                "planar TIFF missing channel plane data",
                None,
            ));
        }
        interleave_planar_bytes(
            width as usize,
            height as usize,
            target_format.bytes_per_sample(),
            &planes[..expected_planes],
            is_l1,
        )?
    } else {
        decode_single_plane_result(buffer, width, height, is_l1, is_cmyk)?
    };

    let mut capabilities = match chunk_type {
        ChunkType::Tile => {
            let (tw, th) = tile_shape.unwrap_or((64, 64));
            let cols = width.div_ceil(tw.max(1));
            let rows = height.div_ceil(th.max(1));
            DecodeCapabilities {
                seek_tier: SeekTier::TierATile2D,
                tile_shape: Some((tw, th)),
                supports_roi: true,
                supports_streaming: false,
                max_bit_depth: target_format.bit_depth.bits(),
                min_working_set_bytes: u64::from(tw)
                    .saturating_mul(u64::from(th))
                    .saturating_mul(target_format.bytes_per_pixel()? as u64),
                ..DecodeCapabilities::default()
            }
            .with_normalized_tile_grid(cols, rows)
        }
        ChunkType::Strip => DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: target_format.bit_depth.bits(),
            min_working_set_bytes: (spec.row_bytes()? as u64)
                .max(out_bytes.div_ceil(chunk_count.max(1))),
            ..DecodeCapabilities::default()
        },
    };
    if is_cmyk || is_l1 {
        capabilities.supports_roi = false;
    }

    DecodedImage::new(spec, capabilities, data)
}

fn validate_tiff_sample_format(sf: u16, ct: tiff::ColorType) -> ImgResult<()> {
    let bits = match ct {
        tiff::ColorType::Gray(k)
        | tiff::ColorType::GrayA(k)
        | tiff::ColorType::RGB(k)
        | tiff::ColorType::RGBA(k)
        | tiff::ColorType::CMYK(k) => k,
        tiff::ColorType::Multiband {
            bit_depth,
            num_samples: 2,
        } => bit_depth,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported TIFF color type {other:?}"),
                None,
            ));
        }
    };
    match SampleFormat::from_u16(sf) {
        Some(SampleFormat::Uint) if bits <= 16 => Ok(()),
        Some(SampleFormat::IEEEFP) if bits == 32 => Ok(()),
        _ => Err(ImgError::unsupported(
            format!("unsupported TIFF SampleFormat {sf} for {bits}-bit {ct:?}"),
            None,
        )),
    }
}

fn map_tiff_colortype(
    ct: tiff::ColorType,
    has_alpha_extra: bool,
) -> ImgResult<(PixelFormat, bool, bool)> {
    match ct {
        tiff::ColorType::Gray(1) => Ok((PixelFormat::GRAY8, true, false)),
        tiff::ColorType::Gray(8) => Ok((PixelFormat::GRAY8, false, false)),
        tiff::ColorType::Gray(16) => Ok((PixelFormat::GRAY16, false, false)),
        tiff::ColorType::GrayA(8) => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U8,
                BitDepth::B8,
                false,
            )?,
            false,
            false,
        )),
        tiff::ColorType::GrayA(16) => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U16,
                BitDepth::B16,
                false,
            )?,
            false,
            false,
        )),
        tiff::ColorType::Multiband {
            bit_depth: 8,
            num_samples: 2,
        } if has_alpha_extra => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U8,
                BitDepth::B8,
                false,
            )?,
            false,
            false,
        )),
        tiff::ColorType::Multiband {
            bit_depth: 16,
            num_samples: 2,
        } if has_alpha_extra => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U16,
                BitDepth::B16,
                false,
            )?,
            false,
            false,
        )),
        tiff::ColorType::RGB(8) => Ok((PixelFormat::RGB8, false, false)),
        tiff::ColorType::RGB(16) => Ok((
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false)?,
            false,
            false,
        )),
        tiff::ColorType::RGBA(8) => Ok((PixelFormat::RGBA8, false, false)),
        tiff::ColorType::RGBA(16) => Ok((PixelFormat::RGBA16, false, false)),
        tiff::ColorType::CMYK(8) => Ok((PixelFormat::RGB8, false, true)),
        tiff::ColorType::CMYK(16) => Ok((
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false)?,
            false,
            true,
        )),
        tiff::ColorType::Gray(32) => Ok((
            PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false)?,
            false,
            false,
        )),
        tiff::ColorType::RGB(32) => Ok((
            PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false)?,
            false,
            false,
        )),
        tiff::ColorType::RGBA(32) => Ok((PixelFormat::RGBA_F32, false, false)),
        other => Err(ImgError::unsupported(
            format!("unsupported TIFF color type {other:?}"),
            None,
        )),
    }
}

pub(crate) fn decode_single_plane_result(
    buffer: DecodingResult,
    width: u32,
    height: u32,
    is_l1: bool,
    is_cmyk: bool,
) -> ImgResult<Vec<u8>> {
    match buffer {
        DecodingResult::U8(v) if is_l1 => {
            let row_bytes = (width as usize).div_ceil(8);
            let mut out = Vec::with_capacity(width as usize * height as usize);
            for row in v.chunks_exact(row_bytes).take(height as usize) {
                for x in 0..width as usize {
                    let byte = row[x / 8];
                    let bit = (byte >> (7 - (x % 8))) & 1;
                    out.push(if bit != 0 { 255 } else { 0 });
                }
            }
            Ok(out)
        }
        DecodingResult::U8(v) if is_cmyk => {
            let mut out = Vec::with_capacity((v.len() / 4) * 3);
            for cmyk in v.as_chunks::<4>().0 {
                let c = f32::from(cmyk[0]);
                let m = f32::from(cmyk[1]);
                let y = f32::from(cmyk[2]);
                let kf = 1.0 - f32::from(cmyk[3]) / 255.0;
                out.push(((255.0 - c) * kf) as u8);
                out.push(((255.0 - m) * kf) as u8);
                out.push(((255.0 - y) * kf) as u8);
            }
            Ok(out)
        }
        DecodingResult::U16(v) if is_cmyk => {
            let mut out = Vec::with_capacity((v.len() / 4) * 6);
            for cmyk in v.as_chunks::<4>().0 {
                let c = f32::from(cmyk[0]);
                let m = f32::from(cmyk[1]);
                let y = f32::from(cmyk[2]);
                let kf = 1.0 - f32::from(cmyk[3]) / 65535.0;
                out.extend_from_slice(&(((65535.0 - c) * kf) as u16).to_ne_bytes());
                out.extend_from_slice(&(((65535.0 - m) * kf) as u16).to_ne_bytes());
                out.extend_from_slice(&(((65535.0 - y) * kf) as u16).to_ne_bytes());
            }
            Ok(out)
        }
        DecodingResult::U8(v) => Ok(v),
        mut res @ (DecodingResult::U16(_) | DecodingResult::F32(_)) => {
            Ok(res.as_buffer(0).as_bytes().to_vec())
        }
        other => {
            let kind = match other {
                DecodingResult::U8(_) => "U8",
                DecodingResult::U16(_) => "U16",
                DecodingResult::U32(_) => "U32",
                DecodingResult::U64(_) => "U64",
                DecodingResult::I8(_) => "I8",
                DecodingResult::I16(_) => "I16",
                DecodingResult::I32(_) => "I32",
                DecodingResult::I64(_) => "I64",
                DecodingResult::F16(_) => "F16",
                DecodingResult::F32(_) => "F32",
                DecodingResult::F64(_) => "F64",
            };
            Err(ImgError::unsupported(
                format!("unsupported TIFF decoded sample buffer ({kind})"),
                None,
            ))
        }
    }
}

fn interleave_planar_bytes(
    width: usize,
    height: usize,
    sample_bytes: usize,
    planes: &[&[u8]],
    is_l1: bool,
) -> ImgResult<Vec<u8>> {
    if is_l1 {
        return Err(ImgError::unsupported(
            "planar 1-bit TIFF is not supported",
            None,
        ));
    }
    let px_count = width.checked_mul(height).ok_or_else(|| {
        ImgError::overflow("tiff_planar_px", Some(width as u64), Some(height as u64))
    })?;
    let needed_plane_bytes = px_count
        .checked_mul(sample_bytes)
        .ok_or_else(|| ImgError::overflow("tiff_planar_bytes", Some(px_count as u64), None))?;
    for p in planes {
        if p.len() < needed_plane_bytes {
            return Err(ImgError::malformed_bounds(
                "planar TIFF plane shorter than image pixel count",
                None,
                needed_plane_bytes as u64,
                p.len() as u64,
            ));
        }
    }
    let mut out = Vec::with_capacity(needed_plane_bytes * planes.len());
    for idx in 0..px_count {
        let off = idx * sample_bytes;
        for plane in planes {
            out.extend_from_slice(&plane[off..off + sample_bytes]);
        }
    }
    Ok(out)
}

fn bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push(u16::from_ne_bytes([pair[0], pair[1]]));
    }
    out
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for quad in bytes.as_chunks::<4>().0 {
        out.push(f32::from_ne_bytes([quad[0], quad[1], quad[2], quad[3]]));
    }
    out
}

pub(crate) fn map_tiff_error(err: tiff::TiffError, budget: &ResourceBudget) -> ImgError {
    match err {
        tiff::TiffError::IoError(io_err) => io_err.into(),
        tiff::TiffError::LimitsExceeded => ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            budget.max_live_bytes.saturating_add(1),
        ),
        tiff::TiffError::UnsupportedError(u) => ImgError::unsupported(u.to_string(), None),
        tiff::TiffError::FormatError(f) => ImgError::malformed(f.to_string(), None),
        tiff::TiffError::IntSizeError => ImgError::overflow("tiff_int_size", None, None),
        tiff::TiffError::UsageError(u) => ImgError::malformed(u.to_string(), None),
    }
}

fn map_tiff_encode_error(err: tiff::TiffError) -> ImgError {
    match err {
        tiff::TiffError::IoError(io_err) => io_err.into(),
        tiff::TiffError::UnsupportedError(u) => ImgError::unsupported(u.to_string(), None),
        other => ImgError::malformed(other.to_string(), None),
    }
}

#[cfg(test)]
mod tests {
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
