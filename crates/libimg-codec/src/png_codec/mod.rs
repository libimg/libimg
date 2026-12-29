//! Clean-room ISO/IEC 15948 (PNG) and APNG 1.0 decoder, encoder, and streaming
//! row reader/writer built on `libimg_io::deflate` under `#![forbid(unsafe_code)]`.

mod decode;
mod encode;
mod filter;

use std::io::Cursor;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::exif::{
    copy_exif_bounded, prepare_exif_for_encode, prepare_exif_for_encode_with_budget,
};
use crate::preflight::{self, PngPreflightHints};
use crate::sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, check_frame_rect,
};
use crate::{DecodedImage, PreflightReport};

use self::decode::{
    LARGE_ZBUF_CAP, SLICE_ZBUF_CAP, STREAM_ZBUF_CAP, iccp_over_budget_err, parse_fctl_payload,
};
pub(crate) use self::decode::{PngReader, PngReaderOptions};

/// Select a budget-appropriate sliding-window zlib buffer capacity for PNG decoding.
#[inline]
pub(crate) const fn zbuf_cap_for_budget(budget: &ResourceBudget) -> usize {
    if budget.max_live_bytes >= 2 * 1024 * 1024 {
        LARGE_ZBUF_CAP
    } else if budget.max_live_bytes >= 256 * 1024 {
        SLICE_ZBUF_CAP
    } else {
        STREAM_ZBUF_CAP
    }
}
use self::encode::{
    DEFAULT_IDAT_CHUNK_BYTES, FctlParams, FrameChunkMode, write_fctl_chunk, write_iend,
    write_png_header,
};
pub(crate) use self::encode::{PngEncodeHeader, PngStreamWriter};
use self::filter::{ADAM7_PASSES, adam7_pass_dims};

/// ISO/IEC 15948 §5.2 eight-byte PNG datastream signature.
pub(super) const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// ISO/IEC 15948 §7.1 maximum value of a PNG four-byte unsigned integer (`2^31 - 1`).
pub(super) const MAX_PNG_U31: u32 = 0x7FFF_FFFF;

/// ISO/IEC 15948 §11.2.2 PNG color type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PngColorType {
    Grayscale,
    Rgb,
    Indexed,
    GrayscaleAlpha,
    Rgba,
}

impl PngColorType {
    pub(super) const fn code(self) -> u8 {
        match self {
            Self::Grayscale => 0,
            Self::Rgb => 2,
            Self::Indexed => 3,
            Self::GrayscaleAlpha => 4,
            Self::Rgba => 6,
        }
    }

    pub(super) const fn samples_per_pixel(self) -> usize {
        match self {
            Self::Grayscale | Self::Indexed => 1,
            Self::GrayscaleAlpha => 2,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    pub(super) fn parse_with_depth(
        color_type: u8,
        bit_depth: u8,
    ) -> ImgResult<(Self, PngBitDepth)> {
        let depth = match bit_depth {
            1 => PngBitDepth::One,
            2 => PngBitDepth::Two,
            4 => PngBitDepth::Four,
            8 => PngBitDepth::Eight,
            16 => PngBitDepth::Sixteen,
            _ => {
                return Err(ImgError::malformed(
                    format!("invalid PNG color_type={color_type} bit_depth={bit_depth}"),
                    Some(8),
                ));
            }
        };
        let color = match (color_type, bit_depth) {
            (0, 1 | 2 | 4 | 8 | 16) => Self::Grayscale,
            (2, 8 | 16) => Self::Rgb,
            (3, 1 | 2 | 4 | 8) => Self::Indexed,
            (4, 8 | 16) => Self::GrayscaleAlpha,
            (6, 8 | 16) => Self::Rgba,
            _ => {
                return Err(ImgError::malformed(
                    format!("invalid PNG color_type={color_type} bit_depth={bit_depth}"),
                    Some(8),
                ));
            }
        };
        Ok((color, depth))
    }
}

/// ISO/IEC 15948 §11.2.2 PNG sample (or palette-index) bit depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PngBitDepth {
    One,
    Two,
    Four,
    Eight,
    Sixteen,
}

impl PngBitDepth {
    pub(super) const fn bits(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
            Self::Sixteen => 16,
        }
    }
}

/// Validated `tRNS` chunk payload (ISO/IEC 15948 §11.3.2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PngTransparency {
    None,
    Gray(u16),
    Rgb(u16, u16, u16),
    Palette(Vec<u8>),
}

/// Validated APNG `acTL` animation control chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ApngControl {
    pub(crate) num_frames: u32,
    pub(crate) num_plays: u32,
}

/// Validated PNG header and pre-`IDAT` metadata parsed by [`PngReader::read_info`].
pub(crate) struct PngInfo {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(super) color_type: PngColorType,
    pub(super) bit_depth: PngBitDepth,
    pub(crate) interlaced: bool,
    pub(super) palette: Vec<[u8; 3]>,
    pub(super) trns: PngTransparency,
    pub(crate) cicp: Option<Cicp>,
    pub(super) icc_profile: Option<Vec<u8>>,
    pub(super) exif: Option<Vec<u8>>,
    pub(crate) animation: Option<ApngControl>,
}

impl PngInfo {
    /// Expanded output `(ChannelLayout, SampleType, BitDepth)` after sub-byte, `PLTE`, and `tRNS`
    /// expansion.
    pub(crate) fn output_format(&self) -> (ChannelLayout, SampleType, BitDepth) {
        let has_trns = !matches!(self.trns, PngTransparency::None);
        let layout = match self.color_type {
            PngColorType::Grayscale => {
                if has_trns {
                    ChannelLayout::GrayAlpha
                } else {
                    ChannelLayout::Gray
                }
            }
            PngColorType::Rgb | PngColorType::Indexed => {
                if has_trns {
                    ChannelLayout::Rgba
                } else {
                    ChannelLayout::Rgb
                }
            }
            PngColorType::GrayscaleAlpha => ChannelLayout::GrayAlpha,
            PngColorType::Rgba => ChannelLayout::Rgba,
        };
        let (sample_type, bit_depth) = if self.bit_depth == PngBitDepth::Sixteen {
            (SampleType::U16, BitDepth::B16)
        } else {
            (SampleType::U8, BitDepth::B8)
        };
        (layout, sample_type, bit_depth)
    }

    /// Return `true` when unfiltered wire bytes already match the expanded layout (modulo 16-bit
    /// BE→NE byte order).
    pub(super) fn is_direct_layout(&self) -> bool {
        self.color_type != PngColorType::Indexed
            && matches!(self.bit_depth, PngBitDepth::Eight | PngBitDepth::Sixteen)
            && matches!(self.trns, PngTransparency::None)
    }

    /// ISO/IEC 15948 §9.2 filter byte stride `bpp` (rounded up to at least 1 byte).
    pub(super) fn filter_bpp(&self) -> usize {
        (self.color_type.samples_per_pixel() * usize::from(self.bit_depth.bits())).div_ceil(8)
    }

    /// Expanded output bytes per pixel.
    pub(super) fn output_bpp(&self) -> usize {
        let (layout, sample_type, _) = self.output_format();
        usize::from(layout.channel_count()) * sample_type.byte_size()
    }

    /// Unfiltered wire bytes per scanline of `width` pixels (excluding the 1-byte filter type).
    pub(super) fn raw_row_bytes(&self, width: usize) -> ImgResult<usize> {
        let bits_per_pixel =
            self.color_type.samples_per_pixel() * usize::from(self.bit_depth.bits());
        let total_bits = (width as u64)
            .checked_mul(bits_per_pixel as u64)
            .ok_or_else(|| ImgError::overflow("png_raw_row_bits", Some(width as u64), None))?;
        usize::try_from(total_bits.div_ceil(8))
            .map_err(|_| ImgError::overflow("png_raw_row_bytes", Some(total_bits), None))
    }

    /// Expanded output bytes per scanline of `width` pixels.
    pub(super) fn output_row_bytes(&self, width: usize) -> ImgResult<usize> {
        width
            .checked_mul(self.output_bpp())
            .ok_or_else(|| ImgError::overflow("png_output_row_bytes", Some(width as u64), None))
    }

    /// Expanded output buffer byte size for the full `IHDR` frame.
    pub(super) fn output_buffer_size(&self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|px| px.checked_mul(self.output_bpp()))
    }

    /// Exact expected decompressed zlib byte count (including 1 filter byte per non-empty
    /// scanline) for a `width x height` frame or APNG sub-frame.
    pub(super) fn frame_raw_bytes(&self, width: u32, height: u32) -> ImgResult<u64> {
        let w = width as usize;
        let h = height as usize;
        if !self.interlaced {
            let row = (self.raw_row_bytes(w)? as u64)
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("png_filtered_row_bytes", None, None))?;
            return row.checked_mul(u64::from(height)).ok_or_else(|| {
                ImgError::overflow("png_frame_raw_bytes", Some(row), Some(u64::from(height)))
            });
        }
        let mut total = 0u64;
        for pass in ADAM7_PASSES {
            let (pw, ph) = adam7_pass_dims(w, h, pass);
            if pw == 0 || ph == 0 {
                continue;
            }
            let row = (self.raw_row_bytes(pw)? as u64)
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("png_adam7_row_bytes", None, None))?;
            let pass_bytes = row
                .checked_mul(ph as u64)
                .ok_or_else(|| ImgError::overflow("png_adam7_pass_bytes", None, None))?;
            total = total
                .checked_add(pass_bytes)
                .ok_or_else(|| ImgError::overflow("png_adam7_raw_bytes", None, None))?;
        }
        Ok(total)
    }
}

/// Map a validated `PixelFormat` to PNG `(color_type, bit_depth)` for encoding.
pub(crate) fn encode_format_for_png(
    fmt: PixelFormat,
    label: &str,
) -> ImgResult<(PngColorType, PngBitDepth)> {
    if fmt.is_planar || fmt.sample_type.is_float() {
        return Err(ImgError::unsupported(
            format!("{label} requires interleaved U8 or U16 pixels"),
            None,
        ));
    }
    let color_type = match fmt.layout {
        ChannelLayout::Gray => PngColorType::Grayscale,
        ChannelLayout::GrayAlpha => PngColorType::GrayscaleAlpha,
        ChannelLayout::Rgb => PngColorType::Rgb,
        ChannelLayout::Rgba => PngColorType::Rgba,
        other => {
            return Err(ImgError::unsupported(
                format!("{label} does not support channel layout {other:?}"),
                None,
            ));
        }
    };
    let bit_depth = match fmt.sample_type {
        SampleType::U8 => PngBitDepth::Eight,
        SampleType::U16 => PngBitDepth::Sixteen,
        other => {
            return Err(ImgError::unsupported(
                format!("{label} does not support sample type {other:?}"),
                None,
            ));
        }
    };
    Ok((color_type, bit_depth))
}

fn build_color_info(cicp: Option<Cicp>, has_alpha: bool) -> ColorInfo {
    let alpha = if has_alpha {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    if let Some(c) = cicp {
        ColorInfo::from_cicp(c, alpha)
    } else {
        let mut c = ColorInfo::srgb();
        c.alpha = alpha;
        c
    }
}

/// Decode a PNG image using the clean-room ISO/IEC 15948 decoder gated by
/// [`preflight::check_container_preflight`] and [`ResourceBudget`] (`B1`–`B10`).
pub fn decode_png(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    decode_png_with_simd(src, budget, false)
}

pub(crate) fn decode_png_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let (report, hints) = preflight::check_container_preflight_with_hints(src, budget)?;
    decode_png_preflighted(src, budget, &report, hints.png, simd_enabled)
}

pub(crate) fn decode_png_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    hints: PngPreflightHints,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    let zbuf_cap = zbuf_cap_for_budget(budget);
    let eager_icc = if hints.scanned {
        hints.iccp_inflated
    } else {
        None
    };
    let mut reader = PngReader::read_info(
        Cursor::new(src),
        budget,
        PngReaderOptions {
            capture_iccp: eager_icc.is_none(),
            capture_exif: false,
            zbuf_cap,
            simd_enabled,
        },
    )?;

    let (width, height, frame_count, layout, sample_type, bit_depth, cicp, out_buf_bytes) = {
        let info = reader.info();
        let (layout, sample_type, bit_depth) = info.output_format();
        let frame_count = info.animation.map_or(1, |ac| ac.num_frames.max(1));
        let out_buf_bytes = info.output_buffer_size().ok_or_else(|| {
            ImgError::overflow(
                "png_output_buffer_size",
                Some(u64::from(info.width)),
                Some(u64::from(info.height)),
            )
        })?;
        (
            info.width,
            info.height,
            frame_count,
            layout,
            sample_type,
            bit_depth,
            info.cicp,
            out_buf_bytes,
        )
    };

    let format = PixelFormat::new(layout, sample_type, bit_depth, false)?;
    let mut spec = ImageSpec::new(width, height, format)?;
    spec.frame_count = frame_count.max(report.frames);

    let mut color = build_color_info(cicp, layout.has_alpha());
    let mut icc_bytes = 0u64;
    if let Some(icc) = eager_icc.or_else(|| reader.take_icc_profile()) {
        icc_bytes = icc.len() as u64;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;

    let (orientation, exif) = if hints.scanned {
        match hints.exif_span {
            Some((start, end)) => copy_exif_bounded(&src[start..end], icc_bytes, budget)?,
            None => (None, None),
        }
    } else {
        extract_png_exif_bounded_prefix(src, true, icc_bytes, budget)?
    };
    spec.orientation = orientation;
    spec.exif = exif;
    budget.check_spec(&spec)?;

    let total_frame_bytes = (out_buf_bytes as u64)
        .checked_mul(u64::from(spec.frame_count.max(1)))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_total_frame_bytes",
                Some(out_buf_bytes as u64),
                Some(u64::from(spec.frame_count)),
            )
        })?;
    budget.check_alloc_bytes(total_frame_bytes)?;
    let peak_with_scratch = (out_buf_bytes as u64)
        .checked_add((spec.row_bytes()? as u64).saturating_mul(4))
        .ok_or_else(|| ImgError::overflow("png_peak_bytes", Some(out_buf_bytes as u64), None))?;
    budget.check_alloc_bytes(peak_with_scratch)?;

    let expected = spec.buffer_bytes()?;
    let data = reader.read_frame_vec(expected)?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "decoded PNG frame byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    // Verify remaining chunks (including post-IDAT eXIf and IEND) for strict CRC-32 integrity.
    reader.finish(false)?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    Ok(DecodedImage {
        spec,
        capabilities,
        data,
        gain_map: None,
    })
}

/// Encode an interleaved `U8`/`U16` [`ImageSpec`] + buffer as a PNG byte vector.
#[cfg(target_arch = "wasm32")]
pub fn encode_png(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    let (color_type, bit_depth) = encode_format_for_png(spec.format, "PNG encoder")?;
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "PNG encode buffer length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let exif = prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)?;
    let hdr = PngEncodeHeader {
        width: spec.width,
        height: spec.height,
        color_type,
        bit_depth,
        animation: None,
        icc_profile: spec.color.icc_profile.as_deref(),
        cicp: spec.color.cicp,
        exif: exif.as_deref(),
    };
    let row_bytes = spec.row_bytes()?;
    let mut writer = PngStreamWriter::new(Vec::new(), &hdr, DEFAULT_IDAT_CHUNK_BYTES)?;
    for row in data.chunks_exact(row_bytes) {
        writer.write_row(row)?;
    }
    writer.finish()
}

/// Decode all frames of a PNG or APNG (`acTL`/`fcTL`/`fdAT`) into a unified [`ImageSequence`].
///
/// Static PNGs return a single-frame sequence with [`LoopCount::ONCE`]. Animated PNGs are
/// composited onto the full `IHDR` canvas (honoring `fcTL` sub-rectangles, `dispose_op`,
/// `blend_op`, and optional separate default `IDAT` images), enforcing `budget.check_frames`,
/// `budget.check_dimensions`, and cumulative `budget.check_alloc_bytes` (including compositing
/// and scratch buffers) before allocating frame memory.
pub fn decode_png_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<ImageSequence> {
    decode_png_frames_with_simd(src, budget, false)
}

pub(crate) fn decode_png_frames_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<ImageSequence> {
    let (report, hints) = preflight::check_container_preflight_with_hints(src, budget)?;
    if report.container != crate::ContainerKind::Png {
        return Err(ImgError::malformed(
            format!("expected PNG container, got {:?}", report.container),
            Some(0),
        ));
    }

    let zbuf_cap = zbuf_cap_for_budget(budget);
    let mut png_hints = hints.png;
    let mut reader = PngReader::read_info(
        Cursor::new(src),
        budget,
        PngReaderOptions {
            capture_iccp: !(png_hints.scanned && png_hints.iccp_inflated.is_some()),
            capture_exif: false,
            zbuf_cap,
            simd_enabled,
        },
    )?;

    let (width, height, is_animated, src_layout, sample_type, bit_depth, cicp, out_buf_bytes) = {
        let info = reader.info();
        let (src_layout, sample_type, bit_depth) = info.output_format();
        let out_buf_bytes = info.output_buffer_size().ok_or_else(|| {
            ImgError::overflow(
                "apng_output_buffer_size",
                Some(u64::from(info.width)),
                Some(u64::from(info.height)),
            )
        })?;
        (
            info.width,
            info.height,
            info.animation.is_some(),
            src_layout,
            sample_type,
            bit_depth,
            info.cicp,
            out_buf_bytes,
        )
    };
    if !is_animated {
        if png_hints.scanned && png_hints.iccp_inflated.is_none() {
            png_hints.iccp_inflated = reader.take_icc_profile();
        }
        drop(reader);
        let img = decode_png_preflighted(src, budget, &report, png_hints, simd_enabled)?;
        return Ok(ImageSequence::from_frames(vec![ImageFrame::new(img)])?
            .with_loop_count(LoopCount::ONCE));
    }
    budget.check_dimensions(width, height)?;

    let apng = scan_apng_chunks(src, width, height, budget)?;
    let num_frames = apng.num_frames;
    budget.check_frames(num_frames)?;

    let dst_layout = if apng.needs_alpha && !src_layout.has_alpha() {
        match src_layout {
            ChannelLayout::Gray => ChannelLayout::GrayAlpha,
            ChannelLayout::Rgb => ChannelLayout::Rgba,
            other => other,
        }
    } else {
        src_layout
    };

    let dst_format = PixelFormat::new(dst_layout, sample_type, bit_depth, false)?;
    let mut base_spec = ImageSpec::new(width, height, dst_format)?;
    base_spec.frame_count = num_frames;

    let mut color = build_color_info(cicp, dst_layout.has_alpha());
    let mut icc_bytes = 0u64;
    let apng_icc = (if png_hints.scanned {
        png_hints.iccp_inflated
    } else {
        None
    })
    .or_else(|| reader.take_icc_profile());
    if let Some(icc) = apng_icc {
        icc_bytes = icc.len() as u64;
        color.icc_profile = Some(Arc::from(icc));
    }
    base_spec.color = color;
    let (orientation, exif) = extract_png_exif_bounded_prefix(src, true, icc_bytes, budget)?;
    base_spec.orientation = orientation;
    base_spec.exif = exif;
    budget.check_spec(&base_spec)?;

    let canvas_bytes = base_spec.buffer_bytes()?;
    let prev_bytes = if apng.needs_prev {
        canvas_bytes as u64
    } else {
        0
    };
    let row_scratch = (base_spec.row_bytes()? as u64).saturating_mul(4);
    // Final frame moves `canvas` directly, so peak owned canvases = `num_frames * canvas_bytes`.
    let peak_live = (canvas_bytes as u64)
        .checked_mul(u64::from(num_frames))
        .and_then(|v| v.checked_add(out_buf_bytes as u64))
        .and_then(|v| v.checked_add(prev_bytes))
        .and_then(|v| v.checked_add(row_scratch))
        .ok_or_else(|| {
            ImgError::overflow(
                "apng_peak_live_bytes",
                Some(canvas_bytes as u64),
                Some(u64::from(num_frames)),
            )
        })?;
    budget.check_alloc_bytes(peak_live)?;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: canvas_bytes as u64,
        ..DecodeCapabilities::default()
    };

    let mut scratch = vec![0u8; out_buf_bytes];
    if !apng.has_fctl_before_idat {
        // Decode and validate the separate default `IDAT` image; it is excluded from the sequence.
        let _ = reader.next_frame_into(&mut scratch)?;
    }

    let mut canvas = vec![0u8; canvas_bytes];
    let mut prev_buf = if apng.needs_prev {
        vec![0u8; canvas_bytes]
    } else {
        Vec::new()
    };
    let src_bpp = usize::from(src_layout.channel_count()) * sample_type.byte_size();
    let dst_bpp = usize::from(dst_layout.channel_count()) * sample_type.byte_size();
    let mut frames = Vec::with_capacity(num_frames as usize);

    for (idx, fc) in apng.frames.iter().enumerate() {
        let (fw, fh, got) = reader.next_frame_into(&mut scratch)?;
        if fw != fc.width || fh != fc.height {
            return Err(ImgError::malformed(
                format!(
                    "APNG frame {idx} decoded dimensions {fw}x{fh} do not match fcTL {}x{}",
                    fc.width, fc.height
                ),
                None,
            ));
        }
        let expected_src = (fc.width as usize)
            .checked_mul(fc.height as usize)
            .and_then(|px| px.checked_mul(src_bpp))
            .ok_or_else(|| ImgError::overflow("apng_frame_src_bytes", None, None))?;
        if got != expected_src || got > scratch.len() {
            return Err(ImgError::malformed_bounds(
                "APNG frame decoded byte length mismatch",
                None,
                expected_src as u64,
                got as u64,
            ));
        }
        let frame_src = &scratch[..got];

        let is_last = idx + 1 == apng.frames.len();
        let save_prev = !is_last && fc.disposal == FrameDisposal::Previous && idx > 0;
        if save_prev {
            copy_apng_rect(&canvas, &mut prev_buf, width as usize, dst_bpp, fc);
        }

        composite_apng_rect(
            &mut canvas,
            width as usize,
            dst_layout,
            frame_src,
            src_layout,
            sample_type,
            fc,
        );

        let frame_data = if is_last {
            std::mem::take(&mut canvas)
        } else {
            let snap = canvas.clone();
            match fc.disposal {
                FrameDisposal::None => {}
                // Per APNG spec, `Previous` on frame 0 is treated as `Background`.
                FrameDisposal::Background => {
                    clear_apng_rect(&mut canvas, width as usize, dst_bpp, fc);
                }
                FrameDisposal::Previous => {
                    if idx == 0 {
                        clear_apng_rect(&mut canvas, width as usize, dst_bpp, fc);
                    } else {
                        restore_apng_rect(&prev_buf, &mut canvas, width as usize, dst_bpp, fc);
                    }
                }
            }
            snap
        };

        let image = DecodedImage::new(base_spec.clone(), capabilities, frame_data)?;
        frames.push(ImageFrame {
            image,
            delay_ms: fc.delay_ms,
            disposal: fc.disposal,
            blend: fc.blend,
            x_offset: 0,
            y_offset: 0,
        });
    }

    // Verify all trailing chunks through IEND and reject stray fcTL/fdAT after `num_frames`.
    reader.finish(true)?;

    let loop_count = if apng.num_plays == 0 {
        LoopCount::Infinite
    } else {
        LoopCount::Finite(apng.num_plays)
    };
    Ok(ImageSequence::new(width, height, frames)?.with_loop_count(loop_count))
}

/// Encode an [`ImageSequence`] as a PNG / APNG byte vector under [`ResourceBudget::default()`].
pub fn encode_png_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    crate::sequence::encode_frames_with_budget(
        sequence,
        crate::CodecFormat::Png,
        &ResourceBudget::default(),
    )
}

/// Encode an [`ImageSequence`] as a PNG / APNG (`acTL`/`fcTL`/`fdAT`) byte vector under `budget`.
pub(crate) fn encode_png_frames_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if sequence.frames.len() == 1 {
        let f = &sequence.frames[0];
        if f.x_offset == 0
            && f.y_offset == 0
            && f.image.width() == sequence.width
            && f.image.height() == sequence.height
            && f.delay_ms == 0
            && sequence.loop_count == LoopCount::ONCE
        {
            return encode_png(&f.image.spec, &f.image.data);
        }
    }

    let first_spec = &sequence.frames[0].image.spec;
    let fmt = first_spec.format;
    let (color_type, bit_depth) = encode_format_for_png(fmt, "APNG encoder")?;
    let is_u16 = bit_depth == PngBitDepth::Sixteen;

    let num_frames = u32::try_from(sequence.frames.len()).map_err(|_| {
        ImgError::overflow("apng_num_frames", Some(sequence.frames.len() as u64), None)
    })?;
    let num_plays = match sequence.loop_count {
        LoopCount::Infinite => 0,
        LoopCount::Finite(n) => n,
    };

    for (idx, f) in sequence.frames.iter().enumerate() {
        if f.image.spec.format != fmt {
            return Err(ImgError::unsupported(
                format!(
                    "APNG frame {idx} pixel format {:?} differs from frame 0 {:?}",
                    f.image.spec.format, fmt
                ),
                None,
            ));
        }
        check_frame_rect(
            sequence.width,
            sequence.height,
            f.x_offset,
            f.y_offset,
            f.image.width(),
            f.image.height(),
            "APNG fcTL",
        )?;
        let _ = delay_ms_to_apng_rational(f.delay_ms)?;
    }

    let f0 = &sequence.frames[0];
    let sep_def = f0.x_offset != 0
        || f0.y_offset != 0
        || f0.image.width() != sequence.width
        || f0.image.height() != sequence.height;
    let bpp = usize::from(fmt.channel_count()) * fmt.bytes_per_sample();
    let canvas_bytes = u64::from(sequence.width)
        .checked_mul(u64::from(sequence.height))
        .and_then(|px| px.checked_mul(bpp as u64))
        .ok_or_else(|| ImgError::overflow("apng_encode_canvas_bytes", None, None))?;
    if sep_def || is_u16 {
        budget.check_alloc_bytes(canvas_bytes)?;
    }

    let exif = prepare_exif_for_encode_with_budget(
        first_spec.exif.as_deref(),
        first_spec.orientation,
        budget,
    )?;
    let meta_total = (first_spec.color.icc_profile.as_ref().map_or(0, |b| b.len()) as u64)
        .checked_add(exif.as_ref().map_or(0, |b| b.len()) as u64)
        .ok_or_else(|| ImgError::overflow("apng_encode_meta_bytes", None, None))?;
    if meta_total > 0 {
        budget.check_metadata_bytes(meta_total)?;
    }

    let mut out = Vec::new();
    write_png_header(
        &mut out,
        &PngEncodeHeader {
            width: sequence.width,
            height: sequence.height,
            color_type,
            bit_depth,
            animation: Some(ApngControl {
                num_frames,
                num_plays,
            }),
            icc_profile: first_spec.color.icc_profile.as_deref(),
            cicp: first_spec.color.cicp,
            exif: exif.as_deref(),
        },
    )?;

    if sep_def {
        let canvas_row_bytes = (sequence.width as usize)
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("apng_encode_row_bytes", None, None))?;
        let blank_row = vec![0u8; canvas_row_bytes];
        let mut fw = PngStreamWriter::for_frame(
            out,
            FrameChunkMode::Idat,
            canvas_row_bytes,
            bpp,
            false,
            DEFAULT_IDAT_CHUNK_BYTES,
        );
        for _ in 0..sequence.height {
            fw.write_row(&blank_row)?;
        }
        (out, _) = fw.finish_frame()?;
    }

    let mut seq = 0u32;
    for (idx, f) in sequence.frames.iter().enumerate() {
        let (delay_num, delay_den) = delay_ms_to_apng_rational(f.delay_ms)?;
        write_fctl_chunk(
            &mut out,
            &mut seq,
            &FctlParams {
                width: f.image.width(),
                height: f.image.height(),
                x_offset: f.x_offset,
                y_offset: f.y_offset,
                delay_num,
                delay_den,
                disposal: f.disposal,
                blend: f.blend,
            },
        )?;
        let mode = if idx == 0 && !sep_def {
            FrameChunkMode::Idat
        } else {
            FrameChunkMode::Fdat { seq }
        };
        let row_bytes = f.image.spec.row_bytes()?;
        let mut fw =
            PngStreamWriter::for_frame(out, mode, row_bytes, bpp, is_u16, DEFAULT_IDAT_CHUNK_BYTES);
        for row in f.image.data.chunks_exact(row_bytes) {
            fw.write_row(row)?;
        }
        let (next_out, next_mode) = fw.finish_frame()?;
        out = next_out;
        if let FrameChunkMode::Fdat { seq: updated } = next_mode {
            seq = updated;
        }
    }

    write_iend(&mut out)?;
    Ok(out)
}

#[derive(Clone, Copy)]
pub(super) struct ApngFrameCtrl {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) x_offset: u32,
    pub(super) y_offset: u32,
    pub(super) delay_ms: u32,
    pub(super) disposal: FrameDisposal,
    pub(super) blend: FrameBlend,
}

struct ApngScan {
    num_frames: u32,
    num_plays: u32,
    has_fctl_before_idat: bool,
    needs_alpha: bool,
    needs_prev: bool,
    frames: Vec<ApngFrameCtrl>,
}

fn scan_apng_chunks(
    src: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    budget: &ResourceBudget,
) -> ImgResult<ApngScan> {
    let mut cur = libimg_io::SafeCursor::new(src);
    cur.skip(8)?;
    let mut actl: Option<(u32, u32)> = None;
    let mut saw_idat = false;
    let mut has_fctl_before_idat = false;
    let mut frames = Vec::new();
    let mut any_subrect = false;
    let mut any_bg_dispose = false;
    let mut needs_prev = false;

    while !cur.is_empty() {
        let len = cur.read_u32_be()? as usize;
        let ctype = cur.read_array::<4>()?;
        let offset = cur.stream_offset();
        let payload = cur.read_bytes(len)?;
        let _crc = cur.read_u32_be()?;
        match &ctype {
            b"IEND" => break,
            b"IDAT" => saw_idat = true,
            b"acTL" => {
                if payload.len() != 8 {
                    return Err(ImgError::malformed(
                        "invalid APNG acTL length",
                        Some(offset),
                    ));
                }
                if actl.is_some() || saw_idat {
                    return Err(ImgError::malformed(
                        "duplicate or misplaced APNG acTL chunk",
                        Some(offset),
                    ));
                }
                let num_frames =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let num_plays =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                if num_frames == 0 {
                    return Err(ImgError::malformed(
                        "APNG acTL num_frames must be >= 1",
                        Some(offset),
                    ));
                }
                budget.check_frames(num_frames)?;
                actl = Some((num_frames, num_plays));
            }
            b"fcTL" => {
                let Ok(arr): Result<&[u8; 26], _> = payload.try_into() else {
                    return Err(ImgError::malformed(
                        "invalid APNG fcTL length",
                        Some(offset),
                    ));
                };
                let next_count = u32::try_from(frames.len() + 1)
                    .map_err(|_| ImgError::overflow("apng_fctl_count", None, None))?;
                budget.check_frames(next_count)?;
                if !saw_idat {
                    has_fctl_before_idat = true;
                }
                let (_, fc) = parse_fctl_payload(arr, canvas_w, canvas_h, offset)?;
                if fc.x_offset != 0
                    || fc.y_offset != 0
                    || fc.width != canvas_w
                    || fc.height != canvas_h
                {
                    any_subrect = true;
                }
                if fc.disposal == FrameDisposal::Background {
                    any_bg_dispose = true;
                }
                if fc.disposal == FrameDisposal::Previous && !frames.is_empty() {
                    needs_prev = true;
                }
                frames.push(fc);
            }
            _ => {}
        }
    }

    let (num_frames, num_plays) =
        actl.ok_or_else(|| ImgError::malformed("APNG missing acTL chunk", None))?;
    if frames.len() != num_frames as usize {
        return Err(ImgError::malformed_bounds(
            "APNG fcTL count does not match acTL num_frames",
            None,
            u64::from(num_frames),
            frames.len() as u64,
        ));
    }
    let f0 = frames[0];
    let f0_subrect =
        f0.x_offset != 0 || f0.y_offset != 0 || f0.width != canvas_w || f0.height != canvas_h;
    let needs_alpha =
        f0_subrect || (any_subrect && (any_bg_dispose || f0.disposal == FrameDisposal::Previous));
    Ok(ApngScan {
        num_frames,
        num_plays,
        has_fctl_before_idat,
        needs_alpha,
        needs_prev,
        frames,
    })
}

fn delay_ms_to_apng_rational(delay_ms: u32) -> ImgResult<(u16, u16)> {
    if let Ok(n) = u16::try_from(delay_ms) {
        Ok((n, 1000))
    } else if delay_ms <= 655_350 {
        Ok((((delay_ms + 5) / 10) as u16, 100))
    } else if delay_ms <= 6_553_500 {
        Ok((((delay_ms + 50) / 100) as u16, 10))
    } else if delay_ms <= 65_535_000 {
        Ok((((delay_ms + 500) / 1000) as u16, 1))
    } else {
        Err(ImgError::malformed_bounds(
            "APNG frame delay exceeds 65535 seconds",
            None,
            65_535_000,
            u64::from(delay_ms),
        ))
    }
}

fn copy_apng_rect(canvas: &[u8], prev: &mut [u8], canvas_w: usize, bpp: usize, fc: &ApngFrameCtrl) {
    let row_bytes = (fc.width as usize) * bpp;
    let stride = canvas_w * bpp;
    for y in 0..fc.height as usize {
        let src_off = (fc.y_offset as usize + y) * stride + (fc.x_offset as usize) * bpp;
        let dst_off = y * row_bytes;
        prev[dst_off..dst_off + row_bytes].copy_from_slice(&canvas[src_off..src_off + row_bytes]);
    }
}

fn restore_apng_rect(
    prev: &[u8],
    canvas: &mut [u8],
    canvas_w: usize,
    bpp: usize,
    fc: &ApngFrameCtrl,
) {
    let row_bytes = (fc.width as usize) * bpp;
    let stride = canvas_w * bpp;
    for y in 0..fc.height as usize {
        let src_off = y * row_bytes;
        let dst_off = (fc.y_offset as usize + y) * stride + (fc.x_offset as usize) * bpp;
        canvas[dst_off..dst_off + row_bytes].copy_from_slice(&prev[src_off..src_off + row_bytes]);
    }
}

fn clear_apng_rect(canvas: &mut [u8], canvas_w: usize, bpp: usize, fc: &ApngFrameCtrl) {
    let row_bytes = (fc.width as usize) * bpp;
    let stride = canvas_w * bpp;
    for y in 0..fc.height as usize {
        let dst_off = (fc.y_offset as usize + y) * stride + (fc.x_offset as usize) * bpp;
        canvas[dst_off..dst_off + row_bytes].fill(0);
    }
}

fn composite_apng_rect(
    canvas: &mut [u8],
    canvas_w: usize,
    dst_layout: ChannelLayout,
    src: &[u8],
    src_layout: ChannelLayout,
    sample_type: SampleType,
    fc: &ApngFrameCtrl,
) {
    let src_has_alpha = src_layout.has_alpha();
    let dst_has_alpha = dst_layout.has_alpha();
    let src_ch = usize::from(src_layout.channel_count());
    let dst_ch = usize::from(dst_layout.channel_count());
    let color_ch = if src_has_alpha { src_ch - 1 } else { src_ch };
    let fw = fc.width as usize;
    let fh = fc.height as usize;
    let x0 = fc.x_offset as usize;
    let y0 = fc.y_offset as usize;

    // Fast path: opaque source or BlendOp::Source with identical layout.
    if src_layout == dst_layout && (fc.blend == FrameBlend::Source || !src_has_alpha) {
        let bpp = src_ch * sample_type.byte_size();
        let row_bytes = fw * bpp;
        let stride = canvas_w * bpp;
        for y in 0..fh {
            let s = y * row_bytes;
            let d = (y0 + y) * stride + x0 * bpp;
            canvas[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
        }
        return;
    }

    if sample_type == SampleType::U8 {
        for y in 0..fh {
            let s_row = y * fw * src_ch;
            let d_row = ((y0 + y) * canvas_w + x0) * dst_ch;
            for x in 0..fw {
                let sp = &src[s_row + x * src_ch..s_row + (x + 1) * src_ch];
                let dp = &mut canvas[d_row + x * dst_ch..d_row + (x + 1) * dst_ch];
                let sa = if src_has_alpha { sp[color_ch] } else { 255 };
                if fc.blend == FrameBlend::Source || sa == 255 {
                    dp[..color_ch].copy_from_slice(&sp[..color_ch]);
                    if dst_has_alpha {
                        dp[color_ch] = sa;
                    }
                } else if sa > 0 {
                    let da = u32::from(dp[color_ch]);
                    let sa32 = u32::from(sa);
                    let inv = 255 - sa32;
                    let out_a_num = sa32 * 255 + da * inv;
                    let out_a = (out_a_num + 127) / 255;
                    if out_a > 0 {
                        for c in 0..color_ch {
                            let num = u32::from(sp[c]) * sa32 * 255 + u32::from(dp[c]) * da * inv;
                            dp[c] = ((num + out_a_num / 2) / out_a_num).min(255) as u8;
                        }
                    }
                    dp[color_ch] = out_a.min(255) as u8;
                }
            }
        }
    } else {
        for y in 0..fh {
            let s_row = y * fw * src_ch * 2;
            let d_row = ((y0 + y) * canvas_w + x0) * dst_ch * 2;
            for x in 0..fw {
                let sp = &src[s_row + x * src_ch * 2..s_row + (x + 1) * src_ch * 2];
                let dp = &mut canvas[d_row + x * dst_ch * 2..d_row + (x + 1) * dst_ch * 2];
                let sa = if src_has_alpha {
                    u16::from_ne_bytes([sp[color_ch * 2], sp[color_ch * 2 + 1]])
                } else {
                    u16::MAX
                };
                if fc.blend == FrameBlend::Source || sa == u16::MAX {
                    dp[..color_ch * 2].copy_from_slice(&sp[..color_ch * 2]);
                    if dst_has_alpha {
                        dp[color_ch * 2..color_ch * 2 + 2].copy_from_slice(&sa.to_ne_bytes());
                    }
                } else if sa > 0 {
                    let da =
                        u64::from(u16::from_ne_bytes([dp[color_ch * 2], dp[color_ch * 2 + 1]]));
                    let sa64 = u64::from(sa);
                    let inv = 65_535 - sa64;
                    let out_a_num = sa64 * 65_535 + da * inv;
                    let out_a = (out_a_num + 32_767) / 65_535;
                    if out_a > 0 {
                        for c in 0..color_ch {
                            let sc = u64::from(u16::from_ne_bytes([sp[c * 2], sp[c * 2 + 1]]));
                            let dc = u64::from(u16::from_ne_bytes([dp[c * 2], dp[c * 2 + 1]]));
                            let num = sc * sa64 * 65_535 + dc * da * inv;
                            let oc = ((num + out_a_num / 2) / out_a_num).min(65_535) as u16;
                            dp[c * 2..c * 2 + 2].copy_from_slice(&oc.to_ne_bytes());
                        }
                    }
                    dp[color_ch * 2..color_ch * 2 + 2]
                        .copy_from_slice(&(out_a.min(65_535) as u16).to_ne_bytes());
                }
            }
        }
    }
}

/// Bounded `eXIf` extraction for a complete PNG or leading PNG prefix.
///
/// Checks cumulative `budget.check_metadata_bytes` and `budget.check_alloc_bytes` (including
/// `prior_meta_bytes`) before copying the `eXIf` payload.
pub(crate) fn extract_png_exif_bounded_prefix(
    src: &[u8],
    is_complete: bool,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<crate::exif::ParsedExif> {
    match find_png_chunk_prefix(src, is_complete, b"eXIf", false)? {
        Some((payload, _)) => copy_exif_bounded(payload, prior_meta_bytes, budget),
        None => Ok((None, None)),
    }
}

fn find_png_chunk_prefix<'a>(
    src: &'a [u8],
    is_complete: bool,
    target: &[u8; 4],
    stop_at_idat: bool,
) -> ImgResult<Option<(&'a [u8], u64)>> {
    if src.len() < 8 {
        return Ok(None);
    }
    let mut cur = libimg_io::SafeCursor::new(src);
    cur.skip(8)?;
    while !cur.is_empty() {
        if !is_complete && cur.remaining() < 8 {
            break;
        }
        let len = cur.read_u32_be()? as usize;
        let ctype = cur.read_array::<4>()?;
        if &ctype == b"IEND" || (stop_at_idat && &ctype == b"IDAT") {
            break;
        }
        if !is_complete && (cur.remaining() as u64) < (len as u64).saturating_add(4) {
            break;
        }
        let payload = cur.read_bytes(len)?;
        let _crc = cur.read_u32_be()?;
        if &ctype == target {
            return Ok(Some((payload, cur.stream_offset())));
        }
    }
    Ok(None)
}

/// Bounded `iCCP` extraction for a leading PNG prefix (`is_complete == false` stops cleanly when
/// a chunk spans beyond the prefix window, while still failing closed on malformed or corrupt
/// `iCCP` chunks present in `src`).
pub(crate) fn extract_png_iccp_bounded_prefix(
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
) -> ImgResult<Option<Vec<u8>>> {
    if budget.max_metadata_bytes == 0 {
        return Ok(None);
    }
    match find_png_chunk_prefix(src, is_complete, b"iCCP", true)? {
        Some((payload, err_offset)) => {
            inflate_png_iccp_payload(payload, err_offset, budget).map(Some)
        }
        None => Ok(None),
    }
}

fn inflate_png_iccp_payload(
    payload: &[u8],
    err_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let effective_cap = budget.max_metadata_bytes.min(budget.max_live_bytes);
    let max_meta = usize::try_from(effective_cap).unwrap_or(usize::MAX);
    let Some(nul) = payload.iter().position(|&b| b == 0) else {
        return Err(ImgError::malformed(
            "invalid PNG iCCP profile name",
            Some(err_offset),
        ));
    };
    if nul == 0 || nul > 79 {
        return Err(ImgError::malformed(
            "invalid PNG iCCP profile name",
            Some(err_offset),
        ));
    }
    let comp_idx = nul + 1;
    if comp_idx >= payload.len() || payload[comp_idx] != 0 {
        return Err(ImgError::malformed(
            "invalid PNG iCCP compression method",
            Some(err_offset),
        ));
    }
    let zstream = &payload[comp_idx + 1..];
    // Exact-`max_meta` streams still have their trailing Adler-32 checksum verified
    // without allocating beyond `max_meta` bytes.
    match libimg_io::deflate::decompress_zlib_bounded(zstream, max_meta) {
        Ok(out) => Ok(out),
        Err(libimg_io::deflate::DeflateError::OutputTooLarge) => {
            Err(iccp_over_budget_err(max_meta, budget))
        }
        Err(err) => Err(ImgError::malformed(
            format!("invalid PNG iCCP zlib stream: {}", err.as_str()),
            Some(err_offset),
        )),
    }
}

// Appended at EOF so `wasm32` panic-location line numbers in `minimal` and
// `web_default` builds remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
mod encode_fast;
#[cfg(not(target_arch = "wasm32"))]
pub use encode_fast::{encode_png, encode_png_with_simd};
