//! Clean-room Truevision TGA decoder and encoder (uncompressed types 1/2/3 and RLE types 9/10/11,
//! 8/15/16/24/32 bpp, top/bottom and left/right origins, TGA 1.0 headerless and TGA 2.0 footer).

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_io::SafeCursor;

use crate::DecodedImage;
use crate::preflight::{TgaHeader, parse_tga_header, preflight_tga};

/// Standard 26-byte TGA 2.0 footer (zero extension & developer offsets + signature).
const TGA_V2_FOOTER: [u8; 26] = *b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0";

#[inline]
fn expand_5_to_8(v: u16) -> u8 {
    ((v * 255 + 15) / 31) as u8
}

#[inline]
fn decode_color_entry(raw: &[u8], depth: u8) -> [u8; 4] {
    match depth {
        15 | 16 => {
            let v = u16::from_le_bytes([raw[0], raw[1]]);
            let b = expand_5_to_8(v & 0x1F);
            let g = expand_5_to_8((v >> 5) & 0x1F);
            let r = expand_5_to_8((v >> 10) & 0x1F);
            [r, g, b, 255]
        }
        24 => [raw[2], raw[1], raw[0], 255],
        32 => [raw[2], raw[1], raw[0], raw[3]],
        _ => [0, 0, 0, 255],
    }
}

/// Decode a TGA image (either TGA 2.0 with `TRUEVISION-XFILE.\0` footer or headerless TGA 1.0)
/// under [`ResourceBudget`].
pub fn decode_tga(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    budget.validate()?;
    if src.is_empty() {
        return Err(ImgError::malformed("empty TGA input buffer", Some(0)));
    }
    budget.check_bytes_read(src.len() as u64)?;
    let _report = preflight_tga(src, true, budget)?;
    decode_tga_after_preflight(src, budget)
}

pub(crate) fn decode_tga_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &crate::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != crate::ContainerKind::Tga {
        // Headerless TGA 1.0 was not validated by `preflight_tga` during container sniffing.
        let _report = preflight_tga(src, true, budget)?;
    }
    decode_tga_after_preflight(src, budget)
}

fn decode_tga_after_preflight(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let hdr = parse_tga_header(src, budget)?;

    let format = match hdr.out_channels {
        1 => PixelFormat::GRAY8,
        2 => PixelFormat::new(
            ChannelLayout::GrayAlpha,
            SampleType::U8,
            BitDepth::B8,
            false,
        )?,
        3 => PixelFormat::RGB8,
        4 => PixelFormat::RGBA8,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported TGA output channel count {other}"),
                Some(16),
            ));
        }
    };
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    spec.color = ColorInfo {
        alpha: if format.layout.has_alpha() {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        ..ColorInfo::srgb()
    };
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    budget.check_alloc_bytes(out_len as u64)?;

    let palette = if hdr.is_color_mapped {
        let entry_bytes = usize::from(hdr.cmap_depth).div_ceil(8);
        let mut pal = Vec::with_capacity(usize::from(hdr.cmap_len));
        for i in 0..usize::from(hdr.cmap_len) {
            let off = hdr.cmap_offset + i * entry_bytes;
            pal.push(decode_color_entry(
                &src[off..off + entry_bytes],
                hdr.cmap_depth,
            ));
        }
        pal
    } else {
        Vec::new()
    };

    let mut out = vec![0u8; out_len];
    let pixel_src = &src[hdr.data_offset..];
    if hdr.is_rle {
        decode_tga_rle(pixel_src, &hdr, &palette, &mut out)?;
    } else {
        decode_tga_uncompressed(pixel_src, &hdr, &palette, &mut out)?;
    }

    let caps = DecodeCapabilities {
        seek_tier: if hdr.is_rle {
            SeekTier::TierCSequential
        } else {
            SeekTier::TierBStrip1D
        },
        supports_roi: false,
        supports_streaming: !hdr.is_rle && hdr.top_to_bottom && !hdr.right_to_left,
        max_bit_depth: 8,
        min_working_set_bytes: u64::from(hdr.width) * (hdr.out_channels as u64),
        ..DecodeCapabilities::default()
    };
    DecodedImage::new(spec, caps, out)
}

#[inline]
fn decode_one_pixel(
    raw: &[u8],
    hdr: &TgaHeader,
    palette: &[[u8; 4]],
    offset: u64,
) -> ImgResult<[u8; 4]> {
    if hdr.is_color_mapped {
        let idx = u16::from(raw[0]);
        let rel = idx.checked_sub(hdr.cmap_origin).ok_or_else(|| {
            ImgError::malformed_bounds(
                "TGA palette index below color map origin",
                Some(offset),
                u64::from(hdr.cmap_origin),
                u64::from(idx),
            )
        })?;
        palette.get(usize::from(rel)).copied().ok_or_else(|| {
            ImgError::malformed_bounds(
                "TGA palette index out of range",
                Some(offset),
                palette.len() as u64,
                u64::from(rel),
            )
        })
    } else if hdr.is_grayscale {
        if hdr.pixel_depth == 8 {
            Ok([raw[0], 0, 0, 255])
        } else {
            Ok([raw[0], raw[1], 0, 255])
        }
    } else {
        Ok(decode_color_entry(raw, hdr.pixel_depth))
    }
}

#[inline]
fn store_pixel(out: &mut [u8], px_idx: usize, hdr: &TgaHeader, px: [u8; 4]) {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let sy = px_idx / w;
    let sx = px_idx % w;
    let dy = if hdr.top_to_bottom { sy } else { h - 1 - sy };
    let dx = if hdr.right_to_left { w - 1 - sx } else { sx };
    let ch = hdr.out_channels;
    let off = (dy * w + dx) * ch;
    out[off..off + ch].copy_from_slice(&px[..ch]);
}

fn decode_tga_uncompressed(
    pixel_src: &[u8],
    hdr: &TgaHeader,
    palette: &[[u8; 4]],
    out: &mut [u8],
) -> ImgResult<()> {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let sbpp = hdr.bytes_per_src_pixel;
    let ch = hdr.out_channels;

    // Fast path for standard left-to-right 24/32-bpp true-color and 8/16-bpp grayscale.
    if !hdr.right_to_left && !hdr.is_color_mapped {
        if hdr.is_grayscale {
            let stride = w * ch;
            for sy in 0..h {
                let dy = if hdr.top_to_bottom { sy } else { h - 1 - sy };
                out[dy * stride..(dy + 1) * stride]
                    .copy_from_slice(&pixel_src[sy * stride..(sy + 1) * stride]);
            }
            return Ok(());
        }
        if hdr.pixel_depth == 24 {
            let stride = w * 3;
            for sy in 0..h {
                let dy = if hdr.top_to_bottom { sy } else { h - 1 - sy };
                let srow = &pixel_src[sy * stride..(sy + 1) * stride];
                let drow = &mut out[dy * stride..(dy + 1) * stride];
                for (s, d) in srow
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(drow.as_chunks_mut::<3>().0)
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            }
            return Ok(());
        }
        if hdr.pixel_depth == 32 {
            let stride = w * 4;
            for sy in 0..h {
                let dy = if hdr.top_to_bottom { sy } else { h - 1 - sy };
                let srow = &pixel_src[sy * stride..(sy + 1) * stride];
                let drow = &mut out[dy * stride..(dy + 1) * stride];
                for (s, d) in srow
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(drow.as_chunks_mut::<4>().0)
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                    d[3] = s[3];
                }
            }
            return Ok(());
        }
    }

    let base = hdr.data_offset as u64;
    for sy in 0..h {
        let dy = if hdr.top_to_bottom { sy } else { h - 1 - sy };
        let srow_off = sy * w * sbpp;
        let drow_off = dy * w * ch;
        for sx in 0..w {
            let soff = srow_off + sx * sbpp;
            let px = decode_one_pixel(
                &pixel_src[soff..soff + sbpp],
                hdr,
                palette,
                base + soff as u64,
            )?;
            let dx = if hdr.right_to_left { w - 1 - sx } else { sx };
            let doff = drow_off + dx * ch;
            out[doff..doff + ch].copy_from_slice(&px[..ch]);
        }
    }
    Ok(())
}

fn decode_tga_rle(
    pixel_src: &[u8],
    hdr: &TgaHeader,
    palette: &[[u8; 4]],
    out: &mut [u8],
) -> ImgResult<()> {
    let total_pixels = (hdr.width as usize) * (hdr.height as usize);
    let sbpp = hdr.bytes_per_src_pixel;
    let mut cur = SafeCursor::with_base_offset(pixel_src, hdr.data_offset as u64);
    let mut written = 0usize;

    while written < total_pixels {
        let pkt_off = cur.stream_offset();
        let header = cur.read_u8()?;
        let count = usize::from(header & 0x7F) + 1;
        if written + count > total_pixels {
            return Err(ImgError::malformed_bounds(
                "TGA RLE packet exceeds total pixel count",
                Some(pkt_off),
                total_pixels as u64,
                (written + count) as u64,
            ));
        }
        if (header & 0x80) != 0 {
            let raw = cur.read_bytes(sbpp)?;
            let px = decode_one_pixel(raw, hdr, palette, pkt_off + 1)?;
            for _ in 0..count {
                store_pixel(out, written, hdr, px);
                written += 1;
            }
        } else {
            let raw = cur.read_bytes(count * sbpp)?;
            for i in 0..count {
                let slice = &raw[i * sbpp..(i + 1) * sbpp];
                let px = decode_one_pixel(slice, hdr, palette, pkt_off + 1 + (i * sbpp) as u64)?;
                store_pixel(out, written, hdr, px);
                written += 1;
            }
        }
    }
    Ok(())
}

/// Encode an interleaved `U8` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as an uncompressed
/// top-to-bottom TGA 2.0 file (with trailing `TRUEVISION-XFILE.\0` footer).
pub fn encode_tga(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "TGA encoder requires non-zero dimensions",
            None,
        ));
    }
    let w_u16 = u16::try_from(spec.width).map_err(|_| {
        ImgError::malformed_bounds(
            "TGA width exceeds 65535",
            None,
            u64::from(u16::MAX),
            u64::from(spec.width),
        )
    })?;
    let h_u16 = u16::try_from(spec.height).map_err(|_| {
        ImgError::malformed_bounds(
            "TGA height exceeds 65535",
            None,
            u64::from(u16::MAX),
            u64::from(spec.height),
        )
    })?;
    if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
        return Err(ImgError::unsupported(
            format!(
                "TGA encoder requires interleaved U8 pixels, got {:?} (planar={})",
                spec.format.sample_type, spec.format.is_planar
            ),
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "TGA encoder input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let (image_type, pixel_depth, attr_bits) = match spec.format.layout {
        ChannelLayout::Gray => (3u8, 8u8, 0u8),
        ChannelLayout::GrayAlpha => (3u8, 16u8, 8u8),
        ChannelLayout::Rgb => (2u8, 24u8, 0u8),
        ChannelLayout::Rgba => (2u8, 32u8, 8u8),
        other => {
            return Err(ImgError::unsupported(
                format!("TGA encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };

    let mut out = Vec::with_capacity(18 + data.len() + TGA_V2_FOOTER.len());
    out.push(0); // id_len
    out.push(0); // color_map_type
    out.push(image_type);
    out.extend_from_slice(&[0u8; 5]); // color map spec
    out.extend_from_slice(&[0u8; 4]); // x_origin, y_origin
    out.extend_from_slice(&w_u16.to_le_bytes());
    out.extend_from_slice(&h_u16.to_le_bytes());
    out.push(pixel_depth);
    out.push(0x20 | attr_bits); // top-to-bottom, left-to-right

    match spec.format.layout {
        ChannelLayout::Gray | ChannelLayout::GrayAlpha => out.extend_from_slice(data),
        ChannelLayout::Rgb => {
            for px in data.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[2], px[1], px[0]]);
            }
        }
        ChannelLayout::Rgba => {
            for px in data.as_chunks::<4>().0 {
                out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        }
        _ => unreachable!(),
    }
    out.extend_from_slice(&TGA_V2_FOOTER);
    Ok(out)
}
