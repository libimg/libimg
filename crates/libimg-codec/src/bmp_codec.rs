//! Clean-room BMP decoder and encoder (`BM` + DIB 12/40/52/56/108/124,
//! `BI_RGB`/`BI_RLE8`/`BI_RLE4`/`BI_BITFIELDS`/`BI_ALPHABITFIELDS`, 1/4/8/16/24/32 bpp,
//! top-down and bottom-up), plus shared DIB XOR+AND helpers for `ico_codec`.

use libimg_core::{
    AlphaMode, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_io::SafeCursor;

use crate::preflight::{self, BmpCompression, BmpDibHeader, parse_bmp_dib_header};
use crate::{ContainerKind, DecodedImage};

#[derive(Clone, Copy)]
struct MaskField {
    mask: u32,
    shift: u32,
    max_val: u32,
}

impl MaskField {
    #[inline]
    fn from_mask(mask: u32) -> Self {
        if mask == 0 {
            Self {
                mask: 0,
                shift: 0,
                max_val: 0,
            }
        } else {
            let shift = mask.trailing_zeros();
            Self {
                mask,
                shift,
                max_val: mask >> shift,
            }
        }
    }

    #[inline]
    fn extract(self, raw: u32, default_if_zero: u8) -> u8 {
        if self.max_val == 0 {
            return default_if_zero;
        }
        let v = (raw & self.mask) >> self.shift;
        if self.max_val == 255 {
            v as u8
        } else {
            ((u64::from(v) * 255 + u64::from(self.max_val) / 2) / u64::from(self.max_val)) as u8
        }
    }
}

/// Decode a BMP image gated by [`preflight::check_container_preflight`] and [`ResourceBudget`].
///
/// Outputs `PixelFormat::RGBA8` when a non-zero alpha bitfield mask is present, and
/// `PixelFormat::RGB8` otherwise.
pub fn decode_bmp(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_bmp_preflighted(src, budget, &report)
}

pub(crate) fn decode_bmp_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Bmp {
        return Err(ImgError::malformed(
            format!("expected BMP container, got {:?}", report.container),
            Some(0),
        ));
    }
    let data_offset = u32::from_le_bytes([src[10], src[11], src[12], src[13]]) as usize;
    let hdr = parse_bmp_dib_header(&src[14..], 14, false, budget)?;

    let pal_start = 14 + hdr.palette_offset;
    let palette = read_palette(src, pal_start, data_offset, &hdr)?;
    let pixel_src = &src[data_offset..];

    let format = if hdr.has_alpha {
        PixelFormat::RGBA8
    } else {
        PixelFormat::RGB8
    };
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    spec.color = ColorInfo {
        alpha: if hdr.has_alpha {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        ..ColorInfo::srgb()
    };
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    budget.check_alloc_bytes(out_len as u64)?;

    let mut out = vec![0u8; out_len];
    decode_bmp_pixels(pixel_src, data_offset as u64, &hdr, &palette, &mut out)?;

    let is_rle = matches!(hdr.compression, BmpCompression::Rle8 | BmpCompression::Rle4);
    let caps = DecodeCapabilities {
        seek_tier: if is_rle {
            SeekTier::TierCSequential
        } else {
            SeekTier::TierBStrip1D
        },
        supports_roi: false,
        supports_streaming: !is_rle && hdr.top_down,
        max_bit_depth: 8,
        min_working_set_bytes: hdr.row_stride,
        ..DecodeCapabilities::default()
    };
    DecodedImage::new(spec, caps, out)
}

/// Decode an ICO-embedded BMP DIB payload (doubled height `2 * h`, XOR raster + 1-bit AND mask)
/// into `PixelFormat::RGBA8`.
#[cfg(feature = "ico")]
pub(crate) fn decode_bmp_dib_for_ico(
    dib: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let hdr = parse_bmp_dib_header(dib, base_offset, true, budget)?;
    let pal_bytes = (hdr.palette_count as usize) * hdr.palette_entry_size;
    let xor_off = hdr.palette_offset.checked_add(pal_bytes).ok_or_else(|| {
        ImgError::overflow(
            "ico_xor_offset",
            Some(hdr.palette_offset as u64),
            Some(pal_bytes as u64),
        )
    })?;
    let xor_bytes = usize::try_from(
        hdr.row_stride
            .checked_mul(u64::from(hdr.height))
            .ok_or_else(|| {
                ImgError::overflow(
                    "ico_xor_bytes",
                    Some(hdr.row_stride),
                    Some(u64::from(hdr.height)),
                )
            })?,
    )
    .map_err(|_| ImgError::overflow("ico_xor_bytes_usize", None, None))?;
    let xor_end = xor_off.checked_add(xor_bytes).ok_or_else(|| {
        ImgError::overflow("ico_xor_end", Some(xor_off as u64), Some(xor_bytes as u64))
    })?;
    if dib.len() < xor_end {
        return Err(ImgError::malformed_bounds(
            "truncated ICO BMP DIB XOR mask",
            Some(base_offset),
            xor_end as u64,
            dib.len() as u64,
        ));
    }

    let palette = read_palette(dib, hdr.palette_offset, xor_off, &hdr)?;
    let mut spec = ImageSpec::new(hdr.width, hdr.height, PixelFormat::RGBA8)?;
    spec.color = ColorInfo {
        alpha: AlphaMode::Straight,
        ..ColorInfo::srgb()
    };
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    budget.check_alloc_bytes(out_len as u64)?;

    let mut out = vec![0u8; out_len];
    decode_bmp_pixels(
        &dib[xor_off..xor_end],
        base_offset + xor_off as u64,
        &hdr,
        &palette,
        &mut out,
    )?;

    let and_stride = (u64::from(hdr.width).div_ceil(32) * 4) as usize;
    let and_bytes = and_stride.checked_mul(hdr.height as usize).ok_or_else(|| {
        ImgError::overflow(
            "ico_and_bytes",
            Some(and_stride as u64),
            Some(u64::from(hdr.height)),
        )
    })?;
    let and_slice = dib.get(xor_end..xor_end.saturating_add(and_bytes));

    let apply_and = if hdr.bpp < 32 || hdr.masks[3] == 0 {
        true
    } else {
        // For 32-bpp BGRA icons, preserve explicit alpha whenever any pixel has non-zero alpha;
        // otherwise apply the AND mask (handles both legacy RGB0 icons and fully transparent
        // icons whose AND mask is all 1s).
        !out.as_chunks::<4>().0.iter().any(|px| px[3] != 0)
    };

    if apply_and {
        match and_slice {
            Some(mask) => {
                let w = hdr.width as usize;
                let h = hdr.height as usize;
                for row in 0..h {
                    let dst_y = h - 1 - row;
                    let mask_row = &mask[row * and_stride..(row + 1) * and_stride];
                    let dst_row = &mut out[dst_y * w * 4..(dst_y + 1) * w * 4];
                    for x in 0..w {
                        let bit = (mask_row[x >> 3] >> (7 - (x & 7))) & 1;
                        dst_row[x * 4 + 3] = if bit != 0 { 0 } else { 255 };
                    }
                }
            }
            None if hdr.bpp < 32 => {
                return Err(ImgError::malformed_bounds(
                    "truncated ICO BMP DIB AND mask",
                    Some(base_offset + xor_end as u64),
                    and_bytes as u64,
                    (dib.len() - xor_end) as u64,
                ));
            }
            None => {}
        }
    }

    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 8,
        min_working_set_bytes: hdr.row_stride,
        ..DecodeCapabilities::default()
    };
    DecodedImage::new(spec, caps, out)
}

fn read_palette(
    buf: &[u8],
    pal_start: usize,
    pal_limit: usize,
    hdr: &BmpDibHeader,
) -> ImgResult<Vec<[u8; 3]>> {
    if hdr.bpp > 8 {
        return Ok(Vec::new());
    }
    let avail_bytes = pal_limit.saturating_sub(pal_start);
    let avail_entries = avail_bytes / hdr.palette_entry_size;
    let wanted = hdr.palette_count as usize;
    if hdr.explicit_clr_used && avail_entries < wanted {
        return Err(ImgError::malformed_bounds(
            "truncated BMP palette",
            Some(pal_start as u64),
            (wanted * hdr.palette_entry_size) as u64,
            avail_bytes as u64,
        ));
    }
    let count = wanted.min(avail_entries);
    if count == 0 {
        return Err(ImgError::malformed(
            "indexed BMP has empty palette",
            Some(pal_start as u64),
        ));
    }
    let mut palette = Vec::with_capacity(count);
    for i in 0..count {
        let off = pal_start + i * hdr.palette_entry_size;
        // BMP stores palette entries as BGR (or BGRX for DIB >= 40).
        palette.push([buf[off + 2], buf[off + 1], buf[off]]);
    }
    Ok(palette)
}

#[inline]
fn write_rgb_or_rgba(dst: &mut [u8], rgb: [u8; 3], alpha: u8, out_ch: usize) {
    dst[0] = rgb[0];
    dst[1] = rgb[1];
    dst[2] = rgb[2];
    if out_ch == 4 {
        dst[3] = alpha;
    }
}

fn decode_bmp_pixels(
    pixel_src: &[u8],
    base_offset: u64,
    hdr: &BmpDibHeader,
    palette: &[[u8; 3]],
    out: &mut [u8],
) -> ImgResult<()> {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let out_ch = if hdr.has_alpha { 4usize } else { 3usize };
    let dst_stride = w * out_ch;

    match hdr.compression {
        BmpCompression::Rle8 => {
            return decode_bmp_rle(pixel_src, base_offset, w, h, true, palette, out);
        }
        BmpCompression::Rle4 => {
            return decode_bmp_rle(pixel_src, base_offset, w, h, false, palette, out);
        }
        BmpCompression::Rgb | BmpCompression::Bitfields | BmpCompression::AlphaBitfields => {}
    }

    let src_stride = hdr.row_stride as usize;
    let required = src_stride.checked_mul(h).ok_or_else(|| {
        ImgError::overflow("bmp_pixel_bytes", Some(src_stride as u64), Some(h as u64))
    })?;
    if pixel_src.len() < required {
        return Err(ImgError::malformed_bounds(
            "truncated BMP pixel data",
            Some(base_offset),
            required as u64,
            pixel_src.len() as u64,
        ));
    }

    let mr = MaskField::from_mask(hdr.masks[0]);
    let mg = MaskField::from_mask(hdr.masks[1]);
    let mb = MaskField::from_mask(hdr.masks[2]);
    let ma = MaskField::from_mask(hdr.masks[3]);
    let fast_bgra32 = hdr.bpp == 32
        && hdr.masks[0] == 0x00FF_0000
        && hdr.masks[1] == 0x0000_FF00
        && hdr.masks[2] == 0x0000_00FF
        && (hdr.masks[3] == 0 || hdr.masks[3] == 0xFF00_0000);

    for row in 0..h {
        let dst_y = if hdr.top_down { row } else { h - 1 - row };
        let src_row = &pixel_src[row * src_stride..(row + 1) * src_stride];
        let dst_row = &mut out[dst_y * dst_stride..(dst_y + 1) * dst_stride];

        match hdr.bpp {
            1 => {
                for x in 0..w {
                    let idx = usize::from((src_row[x >> 3] >> (7 - (x & 7))) & 1);
                    let rgb = *palette.get(idx).ok_or_else(|| {
                        ImgError::malformed_bounds(
                            "BMP 1-bpp palette index out of range",
                            Some(base_offset + (row * src_stride + (x >> 3)) as u64),
                            palette.len() as u64,
                            idx as u64,
                        )
                    })?;
                    write_rgb_or_rgba(&mut dst_row[x * out_ch..], rgb, 255, out_ch);
                }
            }
            4 => {
                for x in 0..w {
                    let byte = src_row[x >> 1];
                    let idx = usize::from(if (x & 1) == 0 { byte >> 4 } else { byte & 0x0F });
                    let rgb = *palette.get(idx).ok_or_else(|| {
                        ImgError::malformed_bounds(
                            "BMP 4-bpp palette index out of range",
                            Some(base_offset + (row * src_stride + (x >> 1)) as u64),
                            palette.len() as u64,
                            idx as u64,
                        )
                    })?;
                    write_rgb_or_rgba(&mut dst_row[x * out_ch..], rgb, 255, out_ch);
                }
            }
            8 => {
                for (x, &b) in src_row[..w].iter().enumerate() {
                    let idx = usize::from(b);
                    let rgb = *palette.get(idx).ok_or_else(|| {
                        ImgError::malformed_bounds(
                            "BMP 8-bpp palette index out of range",
                            Some(base_offset + (row * src_stride + x) as u64),
                            palette.len() as u64,
                            idx as u64,
                        )
                    })?;
                    write_rgb_or_rgba(&mut dst_row[x * out_ch..], rgb, 255, out_ch);
                }
            }
            16 => {
                for (x, pair) in src_row[..w * 2].as_chunks::<2>().0.iter().enumerate() {
                    let raw = u32::from(u16::from_le_bytes([pair[0], pair[1]]));
                    let rgb = [mr.extract(raw, 0), mg.extract(raw, 0), mb.extract(raw, 0)];
                    let a = ma.extract(raw, 255);
                    write_rgb_or_rgba(&mut dst_row[x * out_ch..], rgb, a, out_ch);
                }
            }
            24 => {
                if out_ch == 3 {
                    for (s, d) in src_row[..w * 3]
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<3>().0)
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                    }
                } else {
                    for (s, d) in src_row[..w * 3]
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<4>().0)
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = 255;
                    }
                }
            }
            32 if fast_bgra32 => {
                if out_ch == 4 {
                    let use_alpha = hdr.masks[3] == 0xFF00_0000;
                    for (s, d) in src_row[..w * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<4>().0)
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                        d[3] = if use_alpha { s[3] } else { 255 };
                    }
                } else {
                    for (s, d) in src_row[..w * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst_row.as_chunks_mut::<3>().0)
                    {
                        d[0] = s[2];
                        d[1] = s[1];
                        d[2] = s[0];
                    }
                }
            }
            32 => {
                for (x, quad) in src_row[..w * 4].as_chunks::<4>().0.iter().enumerate() {
                    let raw = u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
                    let rgb = [mr.extract(raw, 0), mg.extract(raw, 0), mb.extract(raw, 0)];
                    let a = ma.extract(raw, 255);
                    write_rgb_or_rgba(&mut dst_row[x * out_ch..], rgb, a, out_ch);
                }
            }
            other => {
                return Err(ImgError::malformed(
                    format!("unsupported BMP bit count {other}"),
                    Some(base_offset),
                ));
            }
        }
    }
    Ok(())
}

fn decode_bmp_rle(
    pixel_src: &[u8],
    base_offset: u64,
    w: usize,
    h: usize,
    is_rle8: bool,
    palette: &[[u8; 3]],
    out: &mut [u8],
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(pixel_src, base_offset);
    let mut x = 0usize;
    let mut y = 0usize;
    let lookup = |idx: u8, off: u64| -> ImgResult<[u8; 3]> {
        palette.get(usize::from(idx)).copied().ok_or_else(|| {
            ImgError::malformed_bounds(
                "BMP RLE palette index out of range",
                Some(off),
                palette.len() as u64,
                u64::from(idx),
            )
        })
    };

    loop {
        if cur.is_empty() {
            if y == h || (y + 1 == h && x == w) {
                break;
            }
            return Err(ImgError::malformed(
                "truncated BMP RLE stream missing end-of-bitmap marker",
                Some(cur.stream_offset()),
            ));
        }
        let op_off = cur.stream_offset();
        let count = cur.read_u8()?;
        let val = cur.read_u8()?;
        if count > 0 {
            let n = usize::from(count);
            if y >= h || x.checked_add(n).is_none_or(|nx| nx > w) {
                return Err(ImgError::malformed_bounds(
                    "BMP RLE encoded run exceeds row/image bounds",
                    Some(op_off),
                    w as u64,
                    x.saturating_add(n) as u64,
                ));
            }
            let dst_y = h - 1 - y;
            let row_off = (dst_y * w + x) * 3;
            if is_rle8 {
                let rgb = lookup(val, op_off)?;
                for d in out[row_off..row_off + n * 3].as_chunks_mut::<3>().0 {
                    d.copy_from_slice(&rgb);
                }
            } else {
                let hi = lookup(val >> 4, op_off)?;
                let lo = if n > 1 {
                    lookup(val & 0x0F, op_off)?
                } else {
                    hi
                };
                for (i, d) in out[row_off..row_off + n * 3]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    d.copy_from_slice(if (i & 1) == 0 { &hi } else { &lo });
                }
            }
            x += n;
        } else {
            match val {
                0 => {
                    // End of line.
                    x = 0;
                    y += 1;
                    if y > h {
                        return Err(ImgError::malformed_bounds(
                            "BMP RLE end-of-line exceeds image height",
                            Some(op_off),
                            h as u64,
                            y as u64,
                        ));
                    }
                }
                1 => break, // End of bitmap.
                2 => {
                    // Delta escape.
                    let dx = usize::from(cur.read_u8()?);
                    let dy = usize::from(cur.read_u8()?);
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx > w || ny > h {
                        return Err(ImgError::malformed(
                            "BMP RLE delta moves cursor outside image bounds",
                            Some(op_off),
                        ));
                    }
                    x = nx;
                    y = ny;
                }
                n_u8 => {
                    // Absolute mode (3..=255 pixels), padded to 16-bit word boundary.
                    let n = usize::from(n_u8);
                    if y >= h || x.checked_add(n).is_none_or(|nx| nx > w) {
                        return Err(ImgError::malformed_bounds(
                            "BMP RLE absolute run exceeds row/image bounds",
                            Some(op_off),
                            w as u64,
                            x.saturating_add(n) as u64,
                        ));
                    }
                    let dst_y = h - 1 - y;
                    let row_off = (dst_y * w + x) * 3;
                    if is_rle8 {
                        let raw = cur.read_bytes(n)?;
                        for (i, &idx) in raw.iter().enumerate() {
                            let rgb = lookup(idx, op_off + 2 + i as u64)?;
                            out[row_off + i * 3..row_off + (i + 1) * 3].copy_from_slice(&rgb);
                        }
                        if (n & 1) != 0 {
                            cur.skip(1)?;
                        }
                    } else {
                        let byte_len = n.div_ceil(2);
                        let raw = cur.read_bytes(byte_len)?;
                        for i in 0..n {
                            let b = raw[i >> 1];
                            let idx = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
                            let rgb = lookup(idx, op_off + 2 + (i >> 1) as u64)?;
                            out[row_off + i * 3..row_off + (i + 1) * 3].copy_from_slice(&rgb);
                        }
                        if (byte_len & 1) != 0 {
                            cur.skip(1)?;
                        }
                    }
                    x += n;
                }
            }
        }
    }
    Ok(())
}

/// Encode an interleaved `U8` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as BMP.
///
/// - `Gray`: 8-bpp `BITMAPINFOHEADER` (40 B) with 256-entry grayscale palette.
/// - `Rgb`: 24-bpp `BITMAPINFOHEADER` (40 B), `BI_RGB`, bottom-up.
/// - `Rgba` / `GrayAlpha`: 32-bpp `BITMAPV4HEADER` (108 B), `BI_BITFIELDS` BGRA, bottom-up.
pub fn encode_bmp(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    validate_u8_interleaved(spec, data, "BMP")?;
    let w_i32 = i32::try_from(spec.width)
        .map_err(|_| ImgError::overflow("bmp_encode_width", Some(u64::from(spec.width)), None))?;
    let h_i32 = i32::try_from(spec.height)
        .map_err(|_| ImgError::overflow("bmp_encode_height", Some(u64::from(spec.height)), None))?;

    let w = spec.width as usize;
    let h = spec.height as usize;

    let (dib_size, bpp, compression, pal_bytes): (u32, u16, u32, u32) = match spec.format.layout {
        ChannelLayout::Gray => (40, 8, 0, 256 * 4),
        ChannelLayout::Rgb => (40, 24, 0, 0),
        ChannelLayout::Rgba | ChannelLayout::GrayAlpha => (108, 32, 3, 0),
        other => {
            return Err(ImgError::unsupported(
                format!("BMP encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };

    let row_stride = (u64::from(spec.width) * u64::from(bpp)).div_ceil(32) * 4;
    let image_size_u64 = row_stride
        .checked_mul(u64::from(spec.height))
        .ok_or_else(|| {
            ImgError::overflow(
                "bmp_encode_image_size",
                Some(row_stride),
                Some(u64::from(spec.height)),
            )
        })?;
    let data_offset = 14u32 + dib_size + pal_bytes;
    let file_size_u64 = u64::from(data_offset)
        .checked_add(image_size_u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "bmp_encode_file_size",
                Some(u64::from(data_offset)),
                Some(image_size_u64),
            )
        })?;
    let file_size = u32::try_from(file_size_u64)
        .map_err(|_| ImgError::overflow("bmp_encode_file_size_u32", Some(file_size_u64), None))?;
    let image_size = image_size_u64 as u32;

    let mut out = Vec::with_capacity(file_size as usize);
    // 14-byte BITMAPFILEHEADER.
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&data_offset.to_le_bytes());

    // Common 40-byte BITMAPINFOHEADER prefix.
    out.extend_from_slice(&dib_size.to_le_bytes());
    out.extend_from_slice(&w_i32.to_le_bytes());
    out.extend_from_slice(&h_i32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&bpp.to_le_bytes());
    out.extend_from_slice(&compression.to_le_bytes());
    out.extend_from_slice(&image_size.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes()); // x_ppm
    out.extend_from_slice(&0i32.to_le_bytes()); // y_ppm
    out.extend_from_slice(&0u32.to_le_bytes()); // clr_used
    out.extend_from_slice(&0u32.to_le_bytes()); // clr_important

    if dib_size == 108 {
        out.extend_from_slice(&0x00FF_0000u32.to_le_bytes()); // R
        out.extend_from_slice(&0x0000_FF00u32.to_le_bytes()); // G
        out.extend_from_slice(&0x0000_00FFu32.to_le_bytes()); // B
        out.extend_from_slice(&0xFF00_0000u32.to_le_bytes()); // A
        out.extend_from_slice(&0x7352_4742u32.to_le_bytes()); // LCS_sRGB ("sRGB")
        out.extend_from_slice(&[0u8; 36]); // CIEXYZTRIPLE endpoints (unused for sRGB)
        out.extend_from_slice(&[0u8; 12]); // gamma R/G/B (unused for sRGB)
    }

    if spec.format.layout == ChannelLayout::Gray {
        for i in 0..=255u8 {
            out.extend_from_slice(&[i, i, i, 0]);
        }
    }

    let stride = row_stride as usize;
    let pad_buf = [0u8; 4];
    match spec.format.layout {
        ChannelLayout::Gray => {
            let pad = stride - w;
            for y in (0..h).rev() {
                out.extend_from_slice(&data[y * w..(y + 1) * w]);
                out.extend_from_slice(&pad_buf[..pad]);
            }
        }
        ChannelLayout::Rgb => {
            let pad = stride - w * 3;
            for y in (0..h).rev() {
                for px in data[y * w * 3..(y + 1) * w * 3].as_chunks::<3>().0 {
                    out.extend_from_slice(&[px[2], px[1], px[0]]);
                }
                out.extend_from_slice(&pad_buf[..pad]);
            }
        }
        ChannelLayout::Rgba => {
            for y in (0..h).rev() {
                for px in data[y * w * 4..(y + 1) * w * 4].as_chunks::<4>().0 {
                    out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
        }
        ChannelLayout::GrayAlpha => {
            for y in (0..h).rev() {
                for px in data[y * w * 2..(y + 1) * w * 2].as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Encode an interleaved `U8` image as a 32-bpp ICO BMP DIB (`BITMAPINFOHEADER` with `2 * h`,
/// bottom-up BGRA XOR mask, and 1-bit bottom-up AND mask).
#[cfg(feature = "ico")]
pub(crate) fn encode_bmp_dib_for_ico(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    validate_u8_interleaved(spec, data, "ICO BMP")?;
    let w = spec.width as usize;
    let h = spec.height as usize;
    let xor_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("ico_enc_xor_bytes", Some(w as u64), Some(h as u64)))?;
    let and_stride = w.div_ceil(32) * 4;
    let and_bytes = and_stride.checked_mul(h).ok_or_else(|| {
        ImgError::overflow("ico_enc_and_bytes", Some(and_stride as u64), Some(h as u64))
    })?;
    let img_size = u32::try_from(xor_bytes + and_bytes)
        .map_err(|_| ImgError::overflow("ico_enc_img_size", None, None))?;
    let doubled_h = i32::try_from(u64::from(spec.height) * 2)
        .map_err(|_| ImgError::overflow("ico_enc_height", Some(u64::from(spec.height)), Some(2)))?;

    let mut out = Vec::with_capacity(40 + xor_bytes + and_bytes);
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(spec.width as i32).to_le_bytes());
    out.extend_from_slice(&doubled_h.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&img_size.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]); // ppm + clr_used + clr_important

    let mut and_mask = vec![0u8; and_bytes];
    for (row_idx, y) in (0..h).rev().enumerate() {
        let mask_row = &mut and_mask[row_idx * and_stride..(row_idx + 1) * and_stride];
        for x in 0..w {
            let [r, g, b, a] = match spec.format.layout {
                ChannelLayout::Gray => {
                    let v = data[y * w + x];
                    [v, v, v, 255]
                }
                ChannelLayout::GrayAlpha => {
                    let o = (y * w + x) * 2;
                    [data[o], data[o], data[o], data[o + 1]]
                }
                ChannelLayout::Rgb => {
                    let o = (y * w + x) * 3;
                    [data[o], data[o + 1], data[o + 2], 255]
                }
                ChannelLayout::Rgba => {
                    let o = (y * w + x) * 4;
                    [data[o], data[o + 1], data[o + 2], data[o + 3]]
                }
                other => {
                    return Err(ImgError::unsupported(
                        format!("ICO BMP encoder does not support channel layout {other:?}"),
                        None,
                    ));
                }
            };
            out.extend_from_slice(&[b, g, r, a]);
            if a == 0 {
                mask_row[x >> 3] |= 1 << (7 - (x & 7));
            }
        }
    }
    out.extend_from_slice(&and_mask);
    Ok(out)
}

fn validate_u8_interleaved(spec: &ImageSpec, data: &[u8], label: &str) -> ImgResult<()> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            format!("{label} encoder requires non-zero dimensions"),
            None,
        ));
    }
    if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
        return Err(ImgError::unsupported(
            format!(
                "{label} encoder requires interleaved U8 pixels, got {:?} (planar={})",
                spec.format.sample_type, spec.format.is_planar
            ),
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            format!("{label} encoder input byte length mismatch"),
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    Ok(())
}
