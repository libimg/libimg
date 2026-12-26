use std::borrow::Cow;
use std::io::Cursor;

use exr::block::{BlockIndex, UncompressedBlock, chunk::TileCoordinates};
use exr::error::{Error as ExrError, Result as ExrResult, UnitResult};
use exr::image::read::image::{LayersReader, ReadLayers};
use exr::meta::{MetaData, attribute::SampleType as ExrSampleType, header::Header};
use exr::prelude::{
    FlatSamples, Image, SpecificChannels, Text, Vec2, WritableImage, f16 as ExrF16,
};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};

use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

const ONE_F32_NE: [u8; 4] = 1.0_f32.to_ne_bytes();

/// Decode an OpenEXR image (`f16`/`f32` 1/3/4-channel) into `PixelFormat::RGBA_F32`
/// without clamping HDR values (`> 1.0`, `< 0.0`, `NaN`, `Inf`), gated by
/// [`preflight::check_container_preflight`] and [`ResourceBudget`].
pub fn decode_exr(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_exr_preflighted(src, budget, &report)
}

pub(crate) fn decode_exr_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::OpenExr {
        return Err(ImgError::malformed(
            format!("expected OpenEXR container, got {:?}", report.container),
            Some(0),
        ));
    }

    let exr_reader = exr::block::read(Cursor::new(src), false).map_err(map_exr_error)?;
    let (header_index, mode) = select_exr_header(exr_reader.headers())?;

    let header = &exr_reader.meta_data().headers[header_index];
    let display_window = header.shared_attributes.display_window;
    let width = u32::try_from(display_window.size.width()).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::Width,
            u64::from(budget.max_width),
            display_window.size.width() as u64,
        )
    })?;
    let height = u32::try_from(display_window.size.height()).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::Height,
            u64::from(budget.max_height),
            display_window.size.height() as u64,
        )
    })?;
    budget.check_dimensions(width, height)?;

    let data_w = u32::try_from(header.layer_size.width()).unwrap_or(u32::MAX);
    let data_h = u32::try_from(header.layer_size.height()).unwrap_or(u32::MAX);
    budget.check_dimensions(data_w, data_h)?;
    budget.check_tile_count(header.chunk_count as u64)?;

    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA_F32)?;
    let has_alpha = matches!(mode, ExrChannelMode::Rgba { .. });
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        // Note: OpenEXR convention stores premultiplied alpha, but `decode_exr` preserves raw
        // decoded channel values without unpremultiplying (matching `image` crate parity).
        alpha: if has_alpha {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        cicp: None,
        icc_profile: None,
    };
    budget.check_spec(&spec)?;

    let display_bytes = spec.buffer_bytes_u64()?;
    let data_bytes = u64::from(data_w)
        .checked_mul(u64::from(data_h))
        .and_then(|px| px.checked_mul(16))
        .ok_or_else(|| {
            ImgError::overflow(
                "exr_data_bytes",
                Some(u64::from(data_w)),
                Some(u64::from(data_h)),
            )
        })?;
    budget.check_alloc_bytes(display_bytes.max(data_bytes))?;

    let out_len = usize::try_from(display_bytes)
        .map_err(|_| ImgError::overflow("exr_display_bytes_usize", Some(display_bytes), None))?;
    let layer_pos = header.own_attributes.layer_position;
    let disp_pos = display_window.position;
    let offset_x = i64::from(layer_pos.x()) - i64::from(disp_pos.x());
    let offset_y = i64::from(layer_pos.y()) - i64::from(disp_pos.y());
    let exact_window = offset_x == 0 && offset_y == 0 && data_w == width && data_h == height;
    let bytes_per_pixel = header.channels.bytes_per_pixel;
    mode.validate_bounds(bytes_per_pixel)?;

    // Decode directly into a single native-endian `RGBA_F32` byte buffer through `exr`'s
    // `ReadImage` (preserving `exr`'s own threading policy: sequential without `exr/rayon`
    // and on `wasm32`, matching `image-rs` when `exr/rayon` is unified), skipping the
    // intermediate `Vec<f32>`, per-block `RecursivePixel` scratch buffer, and second copy.
    let plan = ReadDirectRgba {
        header_index,
        mode,
        bytes_per_pixel,
        disp_w: width as usize,
        disp_h: height as usize,
        out_len,
        offset_x,
        offset_y,
        exact_window,
    };
    let data = plan
        .all_attributes()
        .from_chunks(exr_reader)
        .map_err(map_exr_error)?
        .layer_data;

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 32,
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    DecodedImage::new(spec, capabilities, data)
}

/// Encode `F32` / `F16` (`Gray`, `Rgb`, `Rgba`) pixel data as an OpenEXR container,
/// preserving full HDR range (`> 1.0`, `< 0.0`, `NaN`, `Inf`).
pub fn encode_exr(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "OpenEXR dimensions must be strictly positive",
            None,
        ));
    }
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "OpenEXR encoder requires interleaved pixel data",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "OpenEXR input pixel buffer byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let w = spec.width as usize;
    let h = spec.height as usize;
    let mut out = Vec::new();
    {
        let mut cur = Cursor::new(&mut out);
        match (spec.format.sample_type, spec.format.layout) {
            (SampleType::F32, ChannelLayout::Rgba) => {
                let samples = bytes_to_f32_vec(data);
                Image::from_channels(
                    (w, h),
                    SpecificChannels::rgba(|pos: Vec2<usize>| {
                        let base = (pos.y() * w + pos.x()) * 4;
                        (
                            samples[base],
                            samples[base + 1],
                            samples[base + 2],
                            samples[base + 3],
                        )
                    }),
                )
                .write()
                .to_buffered(&mut cur)
                .map_err(map_exr_error)?;
            }
            (SampleType::F32, ChannelLayout::Rgb) => {
                let samples = bytes_to_f32_vec(data);
                Image::from_channels(
                    (w, h),
                    SpecificChannels::rgb(|pos: Vec2<usize>| {
                        let base = (pos.y() * w + pos.x()) * 3;
                        (samples[base], samples[base + 1], samples[base + 2])
                    }),
                )
                .write()
                .to_buffered(&mut cur)
                .map_err(map_exr_error)?;
            }
            (SampleType::F32, ChannelLayout::Gray) => {
                let samples = bytes_to_f32_vec(data);
                let channels = exr::prelude::AnyChannels::sort(
                    std::iter::once(exr::prelude::AnyChannel::new(
                        Text::from("Y"),
                        FlatSamples::F32(samples),
                    ))
                    .collect(),
                );
                let layer = exr::prelude::Layer::new(
                    (w, h),
                    exr::prelude::LayerAttributes::named("Y"),
                    exr::prelude::Encoding::FAST_LOSSLESS,
                    channels,
                );
                Image::from_layer(layer)
                    .write()
                    .to_buffered(&mut cur)
                    .map_err(map_exr_error)?;
            }
            (SampleType::F16, ChannelLayout::Rgba) => {
                let samples = bytes_to_exr_f16_vec(data);
                Image::from_channels(
                    (w, h),
                    SpecificChannels::rgba(|pos: Vec2<usize>| {
                        let base = (pos.y() * w + pos.x()) * 4;
                        (
                            samples[base],
                            samples[base + 1],
                            samples[base + 2],
                            samples[base + 3],
                        )
                    }),
                )
                .write()
                .to_buffered(&mut cur)
                .map_err(map_exr_error)?;
            }
            (SampleType::F16, ChannelLayout::Rgb) => {
                let samples = bytes_to_exr_f16_vec(data);
                Image::from_channels(
                    (w, h),
                    SpecificChannels::rgb(|pos: Vec2<usize>| {
                        let base = (pos.y() * w + pos.x()) * 3;
                        (samples[base], samples[base + 1], samples[base + 2])
                    }),
                )
                .write()
                .to_buffered(&mut cur)
                .map_err(map_exr_error)?;
            }
            (SampleType::F16, ChannelLayout::Gray) => {
                let samples = bytes_to_exr_f16_vec(data);
                let channels = exr::prelude::AnyChannels::sort(
                    std::iter::once(exr::prelude::AnyChannel::new(
                        Text::from("Y"),
                        FlatSamples::F16(samples),
                    ))
                    .collect(),
                );
                let layer = exr::prelude::Layer::new(
                    (w, h),
                    exr::prelude::LayerAttributes::named("Y"),
                    exr::prelude::Encoding::FAST_LOSSLESS,
                    channels,
                );
                Image::from_layer(layer)
                    .write()
                    .to_buffered(&mut cur)
                    .map_err(map_exr_error)?;
            }
            (st, layout) => {
                return Err(ImgError::unsupported(
                    format!("OpenEXR encoder does not support {st:?} {layout:?}"),
                    None,
                ));
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct ExrChannelSlot {
    /// Per-pixel byte offset of this channel within an interleaved scanline (multiply by block width).
    byte_offset: usize,
    sample_type: ExrSampleType,
}

impl ExrChannelSlot {
    #[inline]
    fn fits_in(self, bytes_per_pixel: usize) -> bool {
        self.byte_offset
            .checked_add(self.sample_type.bytes_per_sample())
            .is_some_and(|end| end <= bytes_per_pixel)
    }

    #[inline]
    fn slice(self, line: &[u8], block_w: usize, src_x0: usize, copy_w: usize) -> &[u8] {
        let bps = self.sample_type.bytes_per_sample();
        let start = self.byte_offset * block_w + src_x0 * bps;
        &line[start..start + copy_w * bps]
    }
}

#[derive(Debug, Clone, Copy)]
enum ExrChannelMode {
    Rgb {
        r: ExrChannelSlot,
        g: ExrChannelSlot,
        b: ExrChannelSlot,
    },
    Rgba {
        r: ExrChannelSlot,
        g: ExrChannelSlot,
        b: ExrChannelSlot,
        a: ExrChannelSlot,
    },
    Gray(ExrChannelSlot),
}

impl ExrChannelMode {
    fn validate_bounds(self, bytes_per_pixel: usize) -> ImgResult<()> {
        let ok = match self {
            Self::Rgb { r, g, b } => {
                r.fits_in(bytes_per_pixel)
                    && g.fits_in(bytes_per_pixel)
                    && b.fits_in(bytes_per_pixel)
            }
            Self::Rgba { r, g, b, a } => {
                r.fits_in(bytes_per_pixel)
                    && g.fits_in(bytes_per_pixel)
                    && b.fits_in(bytes_per_pixel)
                    && a.fits_in(bytes_per_pixel)
            }
            Self::Gray(y) => y.fits_in(bytes_per_pixel),
        };
        if ok {
            Ok(())
        } else {
            Err(ImgError::malformed(
                "OpenEXR channel byte offset exceeds bytes_per_pixel",
                None,
            ))
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ReadDirectRgba {
    header_index: usize,
    mode: ExrChannelMode,
    bytes_per_pixel: usize,
    disp_w: usize,
    disp_h: usize,
    out_len: usize,
    offset_x: i64,
    offset_y: i64,
    exact_window: bool,
}

struct DirectRgbaReader {
    plan: ReadDirectRgba,
    data: Vec<u8>,
}

impl<'s> ReadLayers<'s> for ReadDirectRgba {
    type Layers = Vec<u8>;
    type Reader = DirectRgbaReader;

    fn create_layers_reader(&'s self, headers: &[Header]) -> ExrResult<Self::Reader> {
        let header = headers
            .get(self.header_index)
            .ok_or(ExrError::Invalid(Cow::Borrowed(
                "missing selected OpenEXR header",
            )))?;
        if header.deep {
            return Err(ExrError::NotSupported(Cow::Borrowed(
                "deep data not supported yet",
            )));
        }
        if header
            .channels
            .list
            .iter()
            .any(|ch| ch.sampling != Vec2(1, 1))
        {
            return Err(ExrError::NotSupported(Cow::Borrowed(
                "subsampled OpenEXR channels are not supported",
            )));
        }
        Ok(DirectRgbaReader {
            plan: *self,
            // `0.0_f32` is all-zero bytes, so pixels outside `data_window` stay exact `0.0`.
            data: vec![0u8; self.out_len],
        })
    }
}

impl LayersReader for DirectRgbaReader {
    type Layers = Vec<u8>;

    fn filter_block(&self, _: &MetaData, tile: TileCoordinates, block: BlockIndex) -> bool {
        if block.layer != self.plan.header_index || tile.level_index != Vec2(0, 0) {
            return false;
        }
        if self.plan.exact_window {
            return true;
        }
        clip_axis(
            block.pixel_position.x(),
            block.pixel_size.width(),
            self.plan.offset_x,
            self.plan.disp_w,
        )
        .is_some()
            && clip_axis(
                block.pixel_position.y(),
                block.pixel_size.height(),
                self.plan.offset_y,
                self.plan.disp_h,
            )
            .is_some()
    }

    fn read_block(&mut self, _: &[Header], block: UncompressedBlock) -> UnitResult {
        if block.index.layer != self.plan.header_index || block.index.level != Vec2(0, 0) {
            return Err(ExrError::Invalid(Cow::Borrowed(
                "unexpected OpenEXR block layer or level",
            )));
        }
        let bw = block.index.pixel_size.width();
        let bh = block.index.pixel_size.height();
        let row_stride = self
            .plan
            .bytes_per_pixel
            .checked_mul(bw)
            .ok_or(ExrError::Invalid(Cow::Borrowed(
                "OpenEXR block row stride overflow",
            )))?;
        let expected_len = row_stride
            .checked_mul(bh)
            .ok_or(ExrError::Invalid(Cow::Borrowed(
                "OpenEXR block byte length overflow",
            )))?;
        if block.data.len() != expected_len {
            return Err(ExrError::Invalid(Cow::Borrowed(
                "OpenEXR block byte length mismatch",
            )));
        }

        let bx = block.index.pixel_position.x();
        let by = block.index.pixel_position.y();
        let (src_x0, dst_x0, copy_w, src_y0, dst_y0, copy_h) = if self.plan.exact_window {
            if bx.checked_add(bw).is_none_or(|end| end > self.plan.disp_w)
                || by.checked_add(bh).is_none_or(|end| end > self.plan.disp_h)
            {
                return Err(ExrError::Invalid(Cow::Borrowed(
                    "OpenEXR block exceeds display window",
                )));
            }
            (0, bx, bw, 0, by, bh)
        } else {
            let Some((sx, dx, cw)) = clip_axis(bx, bw, self.plan.offset_x, self.plan.disp_w) else {
                return Ok(());
            };
            let Some((sy, dy, ch)) = clip_axis(by, bh, self.plan.offset_y, self.plan.disp_h) else {
                return Ok(());
            };
            (sx, dx, cw, sy, dy, ch)
        };

        let dst_row_bytes = copy_w * 16;
        let disp_w = self.plan.disp_w;
        let mode = self.plan.mode;
        for dy in 0..copy_h {
            let src_off = (src_y0 + dy) * row_stride;
            let line = &block.data[src_off..src_off + row_stride];
            let dst_off = ((dst_y0 + dy) * disp_w + dst_x0) * 16;
            let dst = self.data[dst_off..dst_off + dst_row_bytes]
                .as_chunks_mut::<16>()
                .0;
            write_exr_row(line, bw, src_x0, copy_w, mode, dst);
        }
        Ok(())
    }

    fn into_layers(self) -> Self::Layers {
        self.data
    }
}

/// Intersect `[pos, pos + len)` shifted by `offset` with `[0, disp_len)`,
/// returning `(src_start, dst_start, copy_len)` when non-empty.
#[inline]
fn clip_axis(
    pos: usize,
    len: usize,
    offset: i64,
    disp_len: usize,
) -> Option<(usize, usize, usize)> {
    let start = i128::try_from(pos).ok()? + i128::from(offset);
    let end = start + i128::try_from(len).ok()?;
    let limit = i128::try_from(disp_len).ok()?;
    let clipped_start = start.max(0);
    let clipped_end = end.min(limit);
    if clipped_start >= clipped_end {
        return None;
    }
    Some((
        (clipped_start - start) as usize,
        clipped_start as usize,
        (clipped_end - clipped_start) as usize,
    ))
}

#[inline]
fn pack_rgba(r: [u8; 4], g: [u8; 4], b: [u8; 4], a: [u8; 4]) -> [u8; 16] {
    [
        r[0], r[1], r[2], r[3], g[0], g[1], g[2], g[3], b[0], b[1], b[2], b[3], a[0], a[1], a[2],
        a[3],
    ]
}

#[inline]
fn f16_ne_to_f32_ne(bytes: [u8; 2]) -> [u8; 4] {
    ExrF16::from_bits(u16::from_ne_bytes(bytes))
        .to_f32()
        .to_ne_bytes()
}

#[inline]
fn write_channel_lane<const OFFSET: usize>(
    src: &[u8],
    sample_type: ExrSampleType,
    dst: &mut [[u8; 16]],
) {
    match sample_type {
        ExrSampleType::F16 => {
            for (px, &s) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                px[OFFSET..OFFSET + 4].copy_from_slice(&f16_ne_to_f32_ne(s));
            }
        }
        ExrSampleType::F32 => {
            for (px, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                px[OFFSET..OFFSET + 4].copy_from_slice(s);
            }
        }
        ExrSampleType::U32 => {
            for (px, &s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                px[OFFSET..OFFSET + 4]
                    .copy_from_slice(&(u32::from_ne_bytes(s) as f32).to_ne_bytes());
            }
        }
    }
}

fn write_exr_row(
    line: &[u8],
    block_w: usize,
    src_x0: usize,
    copy_w: usize,
    mode: ExrChannelMode,
    dst: &mut [[u8; 16]],
) {
    match mode {
        ExrChannelMode::Rgb { r, g, b } => {
            let rs = r.slice(line, block_w, src_x0, copy_w);
            let gs = g.slice(line, block_w, src_x0, copy_w);
            let bs = b.slice(line, block_w, src_x0, copy_w);
            match (r.sample_type, g.sample_type, b.sample_type) {
                (ExrSampleType::F16, ExrSampleType::F16, ExrSampleType::F16) => {
                    for (((px, &rv), &gv), &bv) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<2>().0)
                        .zip(gs.as_chunks::<2>().0)
                        .zip(bs.as_chunks::<2>().0)
                    {
                        *px = pack_rgba(
                            f16_ne_to_f32_ne(rv),
                            f16_ne_to_f32_ne(gv),
                            f16_ne_to_f32_ne(bv),
                            ONE_F32_NE,
                        );
                    }
                }
                (ExrSampleType::F32, ExrSampleType::F32, ExrSampleType::F32) => {
                    for (((px, &rv), &gv), &bv) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<4>().0)
                        .zip(gs.as_chunks::<4>().0)
                        .zip(bs.as_chunks::<4>().0)
                    {
                        *px = pack_rgba(rv, gv, bv, ONE_F32_NE);
                    }
                }
                _ => {
                    write_channel_lane::<0>(rs, r.sample_type, dst);
                    write_channel_lane::<4>(gs, g.sample_type, dst);
                    write_channel_lane::<8>(bs, b.sample_type, dst);
                    for px in dst {
                        px[12..16].copy_from_slice(&ONE_F32_NE);
                    }
                }
            }
        }
        ExrChannelMode::Rgba { r, g, b, a } => {
            let rs = r.slice(line, block_w, src_x0, copy_w);
            let gs = g.slice(line, block_w, src_x0, copy_w);
            let bs = b.slice(line, block_w, src_x0, copy_w);
            let as_ = a.slice(line, block_w, src_x0, copy_w);
            match (r.sample_type, g.sample_type, b.sample_type, a.sample_type) {
                (
                    ExrSampleType::F16,
                    ExrSampleType::F16,
                    ExrSampleType::F16,
                    ExrSampleType::F16,
                ) => {
                    for ((((px, &rv), &gv), &bv), &av) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<2>().0)
                        .zip(gs.as_chunks::<2>().0)
                        .zip(bs.as_chunks::<2>().0)
                        .zip(as_.as_chunks::<2>().0)
                    {
                        *px = pack_rgba(
                            f16_ne_to_f32_ne(rv),
                            f16_ne_to_f32_ne(gv),
                            f16_ne_to_f32_ne(bv),
                            f16_ne_to_f32_ne(av),
                        );
                    }
                }
                (
                    ExrSampleType::F32,
                    ExrSampleType::F32,
                    ExrSampleType::F32,
                    ExrSampleType::F32,
                ) => {
                    for ((((px, &rv), &gv), &bv), &av) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<4>().0)
                        .zip(gs.as_chunks::<4>().0)
                        .zip(bs.as_chunks::<4>().0)
                        .zip(as_.as_chunks::<4>().0)
                    {
                        *px = pack_rgba(rv, gv, bv, av);
                    }
                }
                _ => {
                    write_channel_lane::<0>(rs, r.sample_type, dst);
                    write_channel_lane::<4>(gs, g.sample_type, dst);
                    write_channel_lane::<8>(bs, b.sample_type, dst);
                    write_channel_lane::<12>(as_, a.sample_type, dst);
                }
            }
        }
        ExrChannelMode::Gray(y) => {
            let ys = y.slice(line, block_w, src_x0, copy_w);
            match y.sample_type {
                ExrSampleType::F16 => {
                    for (px, &s) in dst.iter_mut().zip(ys.as_chunks::<2>().0) {
                        let v = f16_ne_to_f32_ne(s);
                        *px = pack_rgba(v, v, v, ONE_F32_NE);
                    }
                }
                ExrSampleType::F32 => {
                    for (px, &v) in dst.iter_mut().zip(ys.as_chunks::<4>().0) {
                        *px = pack_rgba(v, v, v, ONE_F32_NE);
                    }
                }
                ExrSampleType::U32 => {
                    for (px, &s) in dst.iter_mut().zip(ys.as_chunks::<4>().0) {
                        let v = (u32::from_ne_bytes(s) as f32).to_ne_bytes();
                        *px = pack_rgba(v, v, v, ONE_F32_NE);
                    }
                }
            }
        }
    }
}

fn select_exr_header(headers: &[Header]) -> ImgResult<(usize, ExrChannelMode)> {
    for (idx, header) in headers.iter().enumerate() {
        if header.deep {
            continue;
        }
        let mut r = None;
        let mut g = None;
        let mut b = None;
        let mut a = None;
        let mut y = None;
        let mut first = None;
        for (byte_offset, ch) in header.channels.channels_with_byte_offset() {
            let slot = ExrChannelSlot {
                byte_offset,
                sample_type: ch.sample_type,
            };
            first.get_or_insert(slot);
            match ch.name.bytes() {
                b"R" => {
                    r.get_or_insert(slot);
                }
                b"G" => {
                    g.get_or_insert(slot);
                }
                b"B" => {
                    b.get_or_insert(slot);
                }
                b"A" => {
                    a.get_or_insert(slot);
                }
                b"Y" => {
                    y.get_or_insert(slot);
                }
                _ => {}
            }
        }
        if let (Some(r), Some(g), Some(b)) = (r, g, b) {
            let mode = match a {
                Some(a) => ExrChannelMode::Rgba { r, g, b, a },
                None => ExrChannelMode::Rgb { r, g, b },
            };
            return Ok((idx, mode));
        }
        if let Some(y) = y {
            return Ok((idx, ExrChannelMode::Gray(y)));
        }
        if header.channels.list.len() == 1
            && let Some(slot) = first
        {
            return Ok((idx, ExrChannelMode::Gray(slot)));
        }
    }
    Err(ImgError::unsupported(
        "OpenEXR does not contain a non-deep RGB/RGBA/Gray layer",
        None,
    ))
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for quad in bytes.as_chunks::<4>().0 {
        out.push(f32::from_ne_bytes([quad[0], quad[1], quad[2], quad[3]]));
    }
    out
}

fn bytes_to_exr_f16_vec(bytes: &[u8]) -> Vec<ExrF16> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push(ExrF16::from_bits(u16::from_ne_bytes([pair[0], pair[1]])));
    }
    out
}

fn map_exr_error(err: exr::error::Error) -> ImgError {
    match err {
        exr::error::Error::Io(io_err) => io_err.into(),
        exr::error::Error::NotSupported(msg) => ImgError::unsupported(msg.to_string(), None),
        other => ImgError::malformed(other.to_string(), None),
    }
}
