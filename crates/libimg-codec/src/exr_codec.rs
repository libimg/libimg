use std::io::Cursor;

use exr::prelude::{
    FlatSamples, Image, ReadChannels, ReadLayers, SpecificChannels, Text, Vec2, WritableImage,
    f16 as ExrF16, read,
};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};

use crate::{ContainerKind, DecodedImage, preflight};

/// Decode an OpenEXR image (`f16`/`f32` 1/3/4-channel) into `PixelFormat::RGBA_F32`
/// without clamping HDR values (`> 1.0`, `< 0.0`, `NaN`, `Inf`), gated by
/// [`preflight::check_container_preflight`] and [`ResourceBudget`].
pub fn decode_exr(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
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
    let has_alpha = matches!(mode, ExrChannelMode::Rgba);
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

    let data_window_offset = header.own_attributes.layer_position - display_window.position;
    let disp_w_i32 = i32::try_from(width)
        .map_err(|_| ImgError::overflow("exr_disp_w_i32", Some(u64::from(width)), None))?;
    let disp_h_i32 = i32::try_from(height)
        .map_err(|_| ImgError::overflow("exr_disp_h_i32", Some(u64::from(height)), None))?;
    let disp_size = display_window.size;

    let rgba_f32: Vec<f32> = match mode {
        ExrChannelMode::Rgb | ExrChannelMode::Rgba => {
            let result = read()
                .no_deep_data()
                .largest_resolution_level()
                .rgba_channels(
                    move |_size, _channels| vec![0.0_f32; disp_size.area() * 4],
                    move |buffer, idx_in_data, (r, g, b, a_or_1): (f32, f32, f32, f32)| {
                        let pos = idx_in_data.to_i32() + data_window_offset;
                        if pos.x() >= 0
                            && pos.y() >= 0
                            && pos.x() < disp_w_i32
                            && pos.y() < disp_h_i32
                        {
                            let flat = pos.y() as usize * (width as usize) + pos.x() as usize;
                            let base = flat * 4;
                            buffer[base] = r;
                            buffer[base + 1] = g;
                            buffer[base + 2] = b;
                            buffer[base + 3] = a_or_1;
                        }
                    },
                )
                .first_valid_layer()
                .all_attributes()
                .from_chunks(exr_reader)
                .map_err(map_exr_error)?;
            result.layer_data.channel_data.pixels
        }
        ExrChannelMode::Gray { channel_idx } => {
            let result = read()
                .no_deep_data()
                .largest_resolution_level()
                .all_channels()
                .first_valid_layer()
                .all_attributes()
                .from_chunks(exr_reader)
                .map_err(map_exr_error)?;
            let ch = result
                .layer_data
                .channel_data
                .list
                .get(channel_idx)
                .ok_or_else(|| ImgError::malformed("missing OpenEXR grayscale channel", None))?;
            let mut out = vec![0.0_f32; disp_size.area() * 4];
            let lw = result.layer_data.size.width();
            let lh = result.layer_data.size.height();
            for y in 0..lh {
                for x in 0..lw {
                    let pos = Vec2(x, y).to_i32() + data_window_offset;
                    if pos.x() >= 0 && pos.y() >= 0 && pos.x() < disp_w_i32 && pos.y() < disp_h_i32
                    {
                        let src_idx = y * lw + x;
                        let val = flat_sample_to_f32(&ch.sample_data, src_idx)?;
                        let flat = pos.y() as usize * (width as usize) + pos.x() as usize;
                        let base = flat * 4;
                        out[base] = val;
                        out[base + 1] = val;
                        out[base + 2] = val;
                        out[base + 3] = 1.0;
                    }
                }
            }
            out
        }
    };

    let mut data = Vec::with_capacity(rgba_f32.len() * 4);
    for sample in rgba_f32 {
        data.extend_from_slice(&sample.to_ne_bytes());
    }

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
enum ExrChannelMode {
    Rgb,
    Rgba,
    Gray { channel_idx: usize },
}

fn select_exr_header(headers: &[exr::meta::header::Header]) -> ImgResult<(usize, ExrChannelMode)> {
    for (idx, header) in headers.iter().enumerate() {
        if header.deep {
            continue;
        }
        let has_rgb = ["R", "G", "B"].iter().all(|&name| {
            header
                .channels
                .find_index_of_channel(&Text::from(name))
                .is_some()
        });
        if has_rgb {
            let has_a = header
                .channels
                .find_index_of_channel(&Text::from("A"))
                .is_some();
            return Ok((
                idx,
                if has_a {
                    ExrChannelMode::Rgba
                } else {
                    ExrChannelMode::Rgb
                },
            ));
        }
        if let Some(y_idx) = header.channels.find_index_of_channel(&Text::from("Y")) {
            return Ok((idx, ExrChannelMode::Gray { channel_idx: y_idx }));
        }
        if header.channels.list.len() == 1 {
            return Ok((idx, ExrChannelMode::Gray { channel_idx: 0 }));
        }
    }
    Err(ImgError::unsupported(
        "OpenEXR does not contain a non-deep RGB/RGBA/Gray layer",
        None,
    ))
}

fn flat_sample_to_f32(samples: &FlatSamples, idx: usize) -> ImgResult<f32> {
    match samples {
        FlatSamples::F16(v) => Ok(v[idx].to_f32()),
        FlatSamples::F32(v) => Ok(v[idx]),
        FlatSamples::U32(v) => Ok(v[idx] as f32),
    }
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
