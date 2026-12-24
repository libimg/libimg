use std::io::Cursor;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use tiff::decoder::{ChunkType, Decoder, DecodingResult, Limits};
use tiff::encoder::TiffEncoder;
use tiff::encoder::colortype;
use tiff::tags::{ExtraSamples, SampleFormat, Tag};

use crate::{ContainerKind, DecodedImage, preflight};

/// Decode the primary IFD (page 0) of a TIFF or BigTIFF image gated by
/// [`preflight::check_container_preflight`] (`B1–B10`, IFD cycles) and [`ResourceBudget`].
pub fn decode_tiff(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    if report.container != ContainerKind::Tiff {
        return Err(ImgError::malformed(
            format!("expected TIFF container, got {:?}", report.container),
            Some(0),
        ));
    }

    let mut decoder = open_tiff_decoder(src, budget)?;
    decode_current_page(&mut decoder, report.frames.max(1), 0, budget)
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

    loop {
        let next_idx = u32::try_from(pages.len() + 1)
            .map_err(|_| ImgError::overflow("tiff_page_index", Some(pages.len() as u64), None))?;
        budget.check_frames(next_idx)?;

        let page = decode_current_page(&mut decoder, total_pages, cumulative_bytes, budget)?;
        cumulative_bytes = cumulative_bytes
            .checked_add(page.data.len() as u64)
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

/// Encode an interleaved [`ImageSpec`] + pixel buffer into an uncompressed TIFF container.
///
/// Supports `Gray8`, `Gray16`, `GrayAlpha8`, `GrayAlpha16`, `Rgb8`, `Rgb16`, `Rgba8`, `Rgba16`,
/// `Gray32F`, `Rgb32F`, and `Rgba32F`.
pub fn encode_tiff(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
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

    let mut out = Vec::new();
    {
        let mut cur = Cursor::new(&mut out);
        let mut encoder = TiffEncoder::new(&mut cur).map_err(map_tiff_encode_error)?;
        let icc = spec.color.icc_profile.as_deref();

        match (
            spec.format.sample_type,
            spec.format.bit_depth,
            spec.format.layout,
        ) {
            (SampleType::U8, BitDepth::B8, ChannelLayout::Gray) => {
                encode_with_colortype::<colortype::Gray8, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    data,
                    icc,
                    None,
                )?;
            }
            (SampleType::U8, BitDepth::B8, ChannelLayout::GrayAlpha) => {
                encode_with_colortype::<GrayA8, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    data,
                    icc,
                    Some(spec.color.alpha),
                )?;
            }
            (SampleType::U8, BitDepth::B8, ChannelLayout::Rgb) => {
                encode_with_colortype::<colortype::RGB8, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    data,
                    icc,
                    None,
                )?;
            }
            (SampleType::U8, BitDepth::B8, ChannelLayout::Rgba) => {
                encode_with_colortype::<colortype::RGBA8, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    data,
                    icc,
                    Some(spec.color.alpha),
                )?;
            }
            (SampleType::U16, BitDepth::B16, ChannelLayout::Gray) => {
                let samples = bytes_to_u16_vec(data);
                encode_with_colortype::<colortype::Gray16, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    None,
                )?;
            }
            (SampleType::U16, BitDepth::B16, ChannelLayout::GrayAlpha) => {
                let samples = bytes_to_u16_vec(data);
                encode_with_colortype::<GrayA16, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    Some(spec.color.alpha),
                )?;
            }
            (SampleType::U16, BitDepth::B16, ChannelLayout::Rgb) => {
                let samples = bytes_to_u16_vec(data);
                encode_with_colortype::<colortype::RGB16, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    None,
                )?;
            }
            (SampleType::U16, BitDepth::B16, ChannelLayout::Rgba) => {
                let samples = bytes_to_u16_vec(data);
                encode_with_colortype::<colortype::RGBA16, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    Some(spec.color.alpha),
                )?;
            }
            (SampleType::F32, BitDepth::B32, ChannelLayout::Gray) => {
                let samples = bytes_to_f32_vec(data);
                encode_with_colortype::<colortype::Gray32Float, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    None,
                )?;
            }
            (SampleType::F32, BitDepth::B32, ChannelLayout::Rgb) => {
                let samples = bytes_to_f32_vec(data);
                encode_with_colortype::<colortype::RGB32Float, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    None,
                )?;
            }
            (SampleType::F32, BitDepth::B32, ChannelLayout::Rgba) => {
                let samples = bytes_to_f32_vec(data);
                encode_with_colortype::<colortype::RGBA32Float, _>(
                    &mut encoder,
                    spec.width,
                    spec.height,
                    &samples,
                    icc,
                    Some(spec.color.alpha),
                )?;
            }
            (st, bd, layout) => {
                return Err(ImgError::unsupported(
                    format!("TIFF encoder does not support {st:?} {bd:?}-bit {layout:?}"),
                    None,
                ));
            }
        }
    }
    Ok(out)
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
    icc: Option<&[u8]>,
    alpha: Option<AlphaMode>,
) -> ImgResult<()>
where
    C: colortype::ColorType,
    W: std::io::Write + std::io::Seek,
    [C::Inner]: tiff::encoder::TiffValue,
{
    let mut img = encoder
        .new_image::<C>(width, height)
        .map_err(map_tiff_encode_error)?;
    if let Some(alpha_mode) = alpha {
        let extra = match alpha_mode {
            AlphaMode::Premultiplied => ExtraSamples::AssociatedAlpha.to_u16(),
            AlphaMode::Straight | AlphaMode::Opaque => ExtraSamples::UnassociatedAlpha.to_u16(),
        };
        img.encoder()
            .write_tag(Tag::ExtraSamples, &[extra][..])
            .map_err(map_tiff_encode_error)?;
    }
    if let Some(icc_bytes) = icc {
        img.encoder()
            .write_tag(Tag::IccProfile, icc_bytes)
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

    if let Ok(icc) = decoder.get_tag_u8_vec(Tag::IccProfile) {
        budget.check_metadata_bytes(icc.len() as u64)?;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;
    Ok((spec, is_l1, is_cmyk))
}

fn decode_current_page(
    decoder: &mut Decoder<Cursor<&[u8]>>,
    frame_count: u32,
    prior_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let (spec, is_l1, is_cmyk) = inspect_tiff_page_spec(decoder, frame_count, budget)?;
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
    let total_need = prior_bytes.checked_add(page_peak_bytes).ok_or_else(|| {
        ImgError::overflow(
            "tiff_cumulative_page_bytes",
            Some(prior_bytes),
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
            for cmyk in v.chunks_exact(4) {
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
            for cmyk in v.chunks_exact(4) {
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
        DecodingResult::U16(v) => {
            let mut out = Vec::with_capacity(v.len() * 2);
            for s in v {
                out.extend_from_slice(&s.to_ne_bytes());
            }
            Ok(out)
        }
        DecodingResult::F32(v) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for s in v {
                out.extend_from_slice(&s.to_ne_bytes());
            }
            Ok(out)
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
    for pair in bytes.chunks_exact(2) {
        out.push(u16::from_ne_bytes([pair[0], pair[1]]));
    }
    out
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for quad in bytes.chunks_exact(4) {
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
