use libimg_core::{
    ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult, PixelFormat,
    Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use libimg_io::SafeCursor;

use crate::{DecodedImage, preflight};

pub(crate) const QOI_OP_INDEX: u8 = 0x00;
pub(crate) const QOI_OP_DIFF: u8 = 0x40;
pub(crate) const QOI_OP_LUMA: u8 = 0x80;
pub(crate) const QOI_OP_RUN: u8 = 0xC0;
pub(crate) const QOI_OP_RGB: u8 = 0xFE;
pub(crate) const QOI_OP_RGBA: u8 = 0xFF;
pub(crate) const QOI_MASK_2: u8 = 0xC0;
pub(crate) const QOI_PADDING: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];

#[inline]
pub(crate) const fn qoi_hash(px: [u8; 4]) -> usize {
    ((px[0] as usize) * 3 + (px[1] as usize) * 5 + (px[2] as usize) * 7 + (px[3] as usize) * 11)
        & 63
}

/// Decode a `QOI` (`qoif`) image under `budget`.
pub fn decode_qoi(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let _report = preflight::check_container_preflight(src, budget)?;
    decode_qoi_preflighted(src, budget)
}

pub(crate) fn decode_qoi_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let mut cur = SafeCursor::new(src);
    let magic = cur.read_array::<4>()?;
    if &magic != b"qoif" {
        return Err(ImgError::malformed("invalid QOI magic", Some(0)));
    }
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    let channels = cur.read_u8()?;
    let colorspace = cur.read_u8()?;

    let format = match channels {
        3 => PixelFormat::RGB8,
        4 => PixelFormat::RGBA8,
        _ => {
            return Err(ImgError::malformed(
                format!("unsupported QOI channel count {channels}"),
                Some(12),
            ));
        }
    };
    let mut spec = ImageSpec::new(width, height, format)?;
    spec.color = if colorspace == 1 {
        ColorInfo {
            primaries: Primaries::Srgb,
            transfer: TransferFn::Linear,
            ..ColorInfo::srgb()
        }
    } else {
        ColorInfo::srgb()
    };
    budget.check_spec(&spec)?;

    if src.len() < 14 + QOI_PADDING.len() {
        return Err(ImgError::malformed(
            "truncated QOI stream",
            Some(src.len() as u64),
        ));
    }
    let payload_end = src.len() - QOI_PADDING.len();
    if src[payload_end..] != QOI_PADDING {
        return Err(ImgError::malformed(
            "invalid QOI end marker",
            Some(payload_end as u64),
        ));
    }

    let out_bytes = spec.buffer_bytes()?;
    let mut out = vec![0u8; out_bytes];
    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0u8, 0u8, 255u8];
    let mut run = 0u8;

    let ch = usize::from(channels);
    let mut stream = SafeCursor::with_base_offset(&src[14..payload_end], 14);

    for pixel_out in out.chunks_exact_mut(ch) {
        if run > 0 {
            run -= 1;
        } else {
            if stream.is_empty() {
                return Err(ImgError::malformed(
                    "truncated QOI pixel stream before expected pixel count",
                    Some(stream.stream_offset()),
                ));
            }
            let b1 = stream.read_u8()?;
            if b1 == QOI_OP_RGB {
                px[0] = stream.read_u8()?;
                px[1] = stream.read_u8()?;
                px[2] = stream.read_u8()?;
            } else if b1 == QOI_OP_RGBA {
                px[0] = stream.read_u8()?;
                px[1] = stream.read_u8()?;
                px[2] = stream.read_u8()?;
                px[3] = stream.read_u8()?;
            } else {
                match b1 & QOI_MASK_2 {
                    QOI_OP_INDEX => {
                        px = index[(b1 & 0x3F) as usize];
                    }
                    QOI_OP_DIFF => {
                        px[0] = px[0].wrapping_add(((b1 >> 4) & 0x03).wrapping_sub(2));
                        px[1] = px[1].wrapping_add(((b1 >> 2) & 0x03).wrapping_sub(2));
                        px[2] = px[2].wrapping_add((b1 & 0x03).wrapping_sub(2));
                    }
                    QOI_OP_LUMA => {
                        let b2 = stream.read_u8()?;
                        let vg = (b1 & 0x3F).wrapping_sub(32);
                        px[0] = px[0]
                            .wrapping_add(vg)
                            .wrapping_add(((b2 >> 4) & 0x0F).wrapping_sub(8));
                        px[1] = px[1].wrapping_add(vg);
                        px[2] = px[2]
                            .wrapping_add(vg)
                            .wrapping_add((b2 & 0x0F).wrapping_sub(8));
                    }
                    QOI_OP_RUN => {
                        let r = b1 & 0x3F;
                        if r > 61 {
                            return Err(ImgError::malformed(
                                "invalid QOI_OP_RUN count > 62",
                                Some(stream.stream_offset()),
                            ));
                        }
                        run = r;
                    }
                    _ => unreachable!(),
                }
            }
            index[qoi_hash(px)] = px;
        }
        pixel_out.copy_from_slice(&px[..ch]);
    }

    if run != 0 || !stream.is_empty() {
        return Err(ImgError::malformed(
            "overlong final QOI_OP_RUN or trailing unconsumed bytes before QOI end marker",
            Some(stream.stream_offset()),
        ));
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCSequential,
        supports_roi: false,
        supports_streaming: true,
        max_bit_depth: 8,
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    Ok(DecodedImage {
        spec,
        capabilities,
        data: out,
        gain_map: None,
    })
}

/// Encode `RGB8` or `RGBA8` interleaved pixels to `QOI` (`qoif`).
pub fn encode_qoi(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    spec.format.validate()?;
    if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
        return Err(ImgError::unsupported(
            "QOI encoder requires interleaved U8 RGB or RGBA",
            None,
        ));
    }
    let ch: usize = match spec.format.layout {
        ChannelLayout::Rgb => 3,
        ChannelLayout::Rgba => 4,
        _ => {
            return Err(ImgError::unsupported(
                format!(
                    "QOI only supports RGB and RGBA, got {:?}",
                    spec.format.layout
                ),
                None,
            ));
        }
    };
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "QOI encode buffer length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let colorspace = u8::from(spec.color.transfer == TransferFn::Linear);
    let mut out = Vec::with_capacity(14 + expected / 2 + QOI_PADDING.len());
    out.extend_from_slice(b"qoif");
    out.extend_from_slice(&spec.width.to_be_bytes());
    out.extend_from_slice(&spec.height.to_be_bytes());
    out.push(ch as u8);
    out.push(colorspace);

    let mut index = [[0u8; 4]; 64];
    let mut prev = [0u8, 0u8, 0u8, 255u8];
    let mut run = 0u8;

    let total_pixels = data.len() / ch;
    for (idx, chunk) in data.chunks_exact(ch).enumerate() {
        let px = if ch == 4 {
            [chunk[0], chunk[1], chunk[2], chunk[3]]
        } else {
            [chunk[0], chunk[1], chunk[2], 255]
        };

        if px == prev {
            run += 1;
            if run == 62 || idx + 1 == total_pixels {
                out.push(QOI_OP_RUN | (run - 1));
                run = 0;
            }
            continue;
        }

        if run > 0 {
            out.push(QOI_OP_RUN | (run - 1));
            run = 0;
        }

        let hash = qoi_hash(px);
        if index[hash] == px {
            out.push(QOI_OP_INDEX | (hash as u8));
        } else {
            index[hash] = px;
            if px[3] == prev[3] {
                let vr = px[0].wrapping_sub(prev[0]) as i8;
                let vg = px[1].wrapping_sub(prev[1]) as i8;
                let vb = px[2].wrapping_sub(prev[2]) as i8;
                let vg_r = vr.wrapping_sub(vg);
                let vg_b = vb.wrapping_sub(vg);

                if (-2..=1).contains(&vr) && (-2..=1).contains(&vg) && (-2..=1).contains(&vb) {
                    out.push(
                        QOI_OP_DIFF
                            | (((vr + 2) as u8) << 4)
                            | (((vg + 2) as u8) << 2)
                            | ((vb + 2) as u8),
                    );
                } else if (-8..=7).contains(&vg_r)
                    && (-32..=31).contains(&vg)
                    && (-8..=7).contains(&vg_b)
                {
                    out.push(QOI_OP_LUMA | ((vg + 32) as u8));
                    out.push((((vg_r + 8) as u8) << 4) | ((vg_b + 8) as u8));
                } else {
                    out.push(QOI_OP_RGB);
                    out.extend_from_slice(&px[..3]);
                }
            } else {
                out.push(QOI_OP_RGBA);
                out.extend_from_slice(&px);
            }
        }
        prev = px;
    }

    out.extend_from_slice(&QOI_PADDING);
    Ok(out)
}
