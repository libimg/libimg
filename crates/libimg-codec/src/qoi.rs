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

#[cfg(target_arch = "wasm32")]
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

#[cfg(not(target_arch = "wasm32"))]
const QOI_DELTA_LUT: [[u8; 4]; 256] = {
    let mut t = [[0u8; 4]; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        if b >= 0x40 && b < 0x80 {
            let dr = ((b >> 4) & 3).wrapping_sub(2);
            let dg = ((b >> 2) & 3).wrapping_sub(2);
            let db = (b & 3).wrapping_sub(2);
            t[i] = [dr, dg, db, 0];
        } else if b >= 0x80 && b < 0xC0 {
            let vg = (b & 0x3F).wrapping_sub(32);
            let vg8 = vg.wrapping_sub(8);
            t[i] = [vg8, vg, vg8, 0xFF];
        }
        i += 1;
    }
    t
};

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn qoi_hash_u8(r: u8, g: u8, b: u8, a: u8) -> usize {
    (r.wrapping_mul(3)
        .wrapping_add(g.wrapping_mul(5))
        .wrapping_add(b.wrapping_mul(7))
        .wrapping_add(a.wrapping_mul(11))
        & 63) as usize
}

/// Fast `#![forbid(unsafe_code)]` QOI pixel decoder specialized on `CH` (`3` or `4`).
///
/// `src` must have already been verified to end with the 8-byte `QOI_PADDING`
/// starting at `payload_end` (`payload_end + 8 == src.len()`), so every `ip < payload_end`
/// has at least 8 readable bytes ahead; any over-read into the padding is caught
/// cleanly before returning.
#[cfg(not(target_arch = "wasm32"))]
fn decode_qoi_pixels_fast<const CH: usize>(
    src: &[u8],
    payload_end: usize,
    out: &mut [u8],
) -> ImgResult<()> {
    const { assert!(CH == 3 || CH == 4) };
    let total = out.len() / CH;
    let mut index = [0u32; 64];
    let mut px = u32::from_le_bytes([0, 0, 0, 255]);
    let mut ip = 14usize;
    let mut op = 0usize;

    // Reserve 62 trailing pixels so both the longest `QOI_OP_RUN` (62) and a
    // 4-byte store for `CH == 3` (overwriting only the next pixel's first byte)
    // always stay strictly inside `out`.
    let fast_op_limit = total.saturating_sub(62);
    let mut r = 0u8;
    let mut g = 0u8;
    let mut b = 0u8;
    let mut a = 255u8;
    let mut a_hash = 255u8.wrapping_mul(11);
    if CH == 4 {
        let pixels = out.as_chunks_mut::<4>().0;
        while ip < payload_end && op < fast_op_limit {
            let Some(c) = src.get(ip..).and_then(|s| s.first_chunk::<5>()) else {
                break;
            };
            let b1 = c[0];
            if b1 == QOI_OP_RGBA {
                [r, g, b, a] = [c[1], c[2], c[3], c[4]];
                a_hash = a.wrapping_mul(11);
                px = u32::from_le_bytes([r, g, b, a]);
                let h = (r
                    .wrapping_mul(3)
                    .wrapping_add(g.wrapping_mul(5))
                    .wrapping_add(b.wrapping_mul(7))
                    .wrapping_add(a_hash)
                    & 63) as usize;
                index[h] = px;
                pixels[op] = [r, g, b, a];
                op += 1;
                ip += 5;
                continue;
            }
            if b1 == QOI_OP_RUN {
                if op == 0 {
                    index[qoi_hash_u8(r, g, b, a)] = px;
                }
                pixels[op] = [r, g, b, a];
                op += 1;
                ip += 1;
                continue;
            }
            if b1 < 0x40 {
                px = index[b1 as usize];
                if px == 0 {
                    index[0] = 0;
                }
                [r, g, b, a] = px.to_le_bytes();
                a_hash = a.wrapping_mul(11);
                pixels[op] = [r, g, b, a];
                op += 1;
                ip += 1;
                continue;
            }
            if b1.wrapping_sub(0xC1) < 61 {
                if op == 0 {
                    index[qoi_hash_u8(r, g, b, a)] = px;
                }
                let count = ((b1 & 0x3F) as usize) + 1;
                pixels[op..op + count].fill([r, g, b, a]);
                op += count;
                ip += 1;
                continue;
            }
            let d = QOI_DELTA_LUT[b1 as usize];
            let b2m = c[1] & d[3];
            let is_rgb = b1 == QOI_OP_RGB;
            r = core::hint::select_unpredictable(
                is_rgb,
                c[1],
                r.wrapping_add(d[0]).wrapping_add(b2m >> 4),
            );
            g = core::hint::select_unpredictable(is_rgb, c[2], g.wrapping_add(d[1]));
            b = core::hint::select_unpredictable(
                is_rgb,
                c[3],
                b.wrapping_add(d[2]).wrapping_add(b2m & 0x0F),
            );
            px = u32::from_le_bytes([r, g, b, a]);
            let h = (r
                .wrapping_mul(3)
                .wrapping_add(g.wrapping_mul(5))
                .wrapping_add(b.wrapping_mul(7))
                .wrapping_add(a_hash)
                & 63) as usize;
            index[h] = px;
            pixels[op] = [r, g, b, a];
            op += 1;
            let is_luma = usize::from(b1 >= 0x80) & usize::from(!is_rgb);
            ip += 1 + is_luma + usize::from(is_rgb) * 3;
        }
    } else {
        // Fast opaque-alpha RGB loop (`a == 255`, `a * 11 & 63 == 53`); bails
        // cleanly to the exact tail loop on the rare `QOI_OP_RGBA` or an
        // uninitialized `QOI_OP_INDEX` slot whose alpha is not `255`.
        let mut s = &src[14..];
        let mut bo = 0usize;
        let fast_bo_limit = out.len().saturating_sub(62 * 3 + 1);
        let mut ru = 0u32;
        let mut gu = 0u32;
        let mut bu = 0u32;
        while s.len() > 8 && bo < fast_bo_limit {
            let b1 = s[0];
            if b1.wrapping_sub(0x40) < 0x80 {
                // Branchless `DIFF` (0x40..=0x7F) and `LUMA` (0x80..=0xBF) fast path.
                let d = QOI_DELTA_LUT[b1 as usize];
                let b2m = s[1] & d[3];
                ru = ru
                    .wrapping_add(u32::from(d[0]))
                    .wrapping_add(u32::from(b2m >> 4))
                    & 0xFF;
                gu = gu.wrapping_add(u32::from(d[1])) & 0xFF;
                bu = bu
                    .wrapping_add(u32::from(d[2]))
                    .wrapping_add(u32::from(b2m & 0x0F))
                    & 0xFF;
                let h = (ru
                    .wrapping_mul(3)
                    .wrapping_add(gu.wrapping_mul(5))
                    .wrapping_add(bu.wrapping_mul(7))
                    .wrapping_add(53)
                    & 63) as usize;
                px = ru | (gu << 8) | (bu << 16) | 0xFF00_0000;
                index[h] = px;
                out[bo..bo + 4].copy_from_slice(&px.to_le_bytes());
                bo += 3;
                s = &s[1 + usize::from(b1 >> 7)..];
            } else if b1 == QOI_OP_RGB {
                ru = u32::from(s[1]);
                gu = u32::from(s[2]);
                bu = u32::from(s[3]);
                let h = (ru
                    .wrapping_mul(3)
                    .wrapping_add(gu.wrapping_mul(5))
                    .wrapping_add(bu.wrapping_mul(7))
                    .wrapping_add(53)
                    & 63) as usize;
                px = ru | (gu << 8) | (bu << 16) | 0xFF00_0000;
                index[h] = px;
                out[bo..bo + 4].copy_from_slice(&px.to_le_bytes());
                bo += 3;
                s = &s[4..];
            } else if b1 < 0x40 {
                let v = index[b1 as usize];
                if (v >> 24) != 255 {
                    break;
                }
                px = v;
                ru = v & 0xFF;
                gu = (v >> 8) & 0xFF;
                bu = (v >> 16) & 0xFF;
                out[bo..bo + 4].copy_from_slice(&v.to_le_bytes());
                bo += 3;
                s = &s[1..];
            } else if b1 != QOI_OP_RGBA {
                if bo == 0 {
                    index[53] = px;
                }
                let count = ((b1 & 0x3F) as usize) + 1;
                let end = bo + count * 3;
                let pb = px.to_le_bytes();
                let mut p = bo;
                while p < end {
                    out[p..p + 4].copy_from_slice(&pb);
                    p += 3;
                }
                bo = end;
                s = &s[1..];
            } else {
                break;
            }
        }
        ip = src.len() - s.len();
        op = bo / 3;
    }

    if ip > payload_end {
        return Err(ImgError::malformed(
            "truncated QOI pixel stream before expected pixel count",
            Some(payload_end as u64),
        ));
    }

    decode_qoi_tail::<CH>(src, ip, payload_end, &mut out[op * CH..], &mut index, px)
}

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
fn decode_qoi_tail<const CH: usize>(
    src: &[u8],
    ip: usize,
    payload_end: usize,
    out_tail: &mut [u8],
    index: &mut [u32; 64],
    px: u32,
) -> ImgResult<()> {
    let mut px_arr = px.to_le_bytes();
    let mut run = 0u8;
    let mut stream = SafeCursor::with_base_offset(&src[ip..payload_end], ip as u64);
    for pixel_out in out_tail.as_chunks_mut::<CH>().0 {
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
                px_arr[0] = stream.read_u8()?;
                px_arr[1] = stream.read_u8()?;
                px_arr[2] = stream.read_u8()?;
            } else if b1 == QOI_OP_RGBA {
                px_arr[0] = stream.read_u8()?;
                px_arr[1] = stream.read_u8()?;
                px_arr[2] = stream.read_u8()?;
                px_arr[3] = stream.read_u8()?;
            } else {
                match b1 & QOI_MASK_2 {
                    QOI_OP_INDEX => {
                        px_arr = index[(b1 & 0x3F) as usize].to_le_bytes();
                    }
                    QOI_OP_DIFF => {
                        px_arr[0] = px_arr[0].wrapping_add(((b1 >> 4) & 0x03).wrapping_sub(2));
                        px_arr[1] = px_arr[1].wrapping_add(((b1 >> 2) & 0x03).wrapping_sub(2));
                        px_arr[2] = px_arr[2].wrapping_add((b1 & 0x03).wrapping_sub(2));
                    }
                    QOI_OP_LUMA => {
                        let b2 = stream.read_u8()?;
                        let vg = (b1 & 0x3F).wrapping_sub(32);
                        px_arr[0] = px_arr[0]
                            .wrapping_add(vg)
                            .wrapping_add(((b2 >> 4) & 0x0F).wrapping_sub(8));
                        px_arr[1] = px_arr[1].wrapping_add(vg);
                        px_arr[2] = px_arr[2]
                            .wrapping_add(vg)
                            .wrapping_add((b2 & 0x0F).wrapping_sub(8));
                    }
                    _ => {
                        run = b1 & 0x3F;
                    }
                }
            }
            index[qoi_hash(px_arr)] = u32::from_le_bytes(px_arr);
        }
        pixel_out.copy_from_slice(&px_arr[..CH]);
    }

    if run != 0 || !stream.is_empty() {
        return Err(ImgError::malformed(
            "overlong final QOI_OP_RUN or trailing unconsumed bytes before QOI end marker",
            Some(stream.stream_offset()),
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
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
    if channels == 4 {
        decode_qoi_pixels_fast::<4>(src, payload_end, &mut out)?;
    } else {
        decode_qoi_pixels_fast::<3>(src, payload_end, &mut out)?;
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
