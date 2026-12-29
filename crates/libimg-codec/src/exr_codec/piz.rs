//! OpenEXR `PIZ` lossless codec: 16-bit bitmap range compression, 2D Haar
//! wavelet (14-bit signed or 16-bit modulo), and OpenEXR canonical Huffman.
//!
//! Decoding writes directly from the channel-planar wavelet buffer and compact
//! reverse LUT into the destination `RGBA_F32` image buffer, avoiding both an
//! intermediate scanline-interleaved block buffer and an in-place LUT pass.

use libimg_core::{ImgError, ImgResult};

use super::huf::{
    HufDecodeScratch, HufEncodeScratch, huf_compress_bounded, huf_decompress, huf_decompress_pair,
};
use super::{
    BlockClip, ExrChannel, ExrChannelMode, ExrChannelSlot, ExrSampleType, LiveBudget, ONE_F32_NE,
    f16_to_f32_bits, pack_rgba, try_ensure_len,
};

const USHORT_RANGE: usize = 1 << 16;
const BITMAP_SIZE: usize = USHORT_RANGE >> 3;
const W16_OFFSET: i32 = 1 << 15;
const W16_MASK: i32 = (1 << 16) - 1;

/// Reusable, [`LiveBudget`]-accounted scratch buffers for `PIZ` decoding.
#[derive(Default)]
pub(super) struct PizDecodeScratch {
    words: Vec<u16>,
    lut: Vec<u16>,
    lut_f32: Vec<u32>,
    huf: HufDecodeScratch,
}

/// Reusable scratch buffers for `PIZ` encoding.
#[derive(Default)]
pub(super) struct PizEncodeScratch {
    words: Vec<u16>,
    bitmap: Vec<u8>,
    lut: Vec<u16>,
    huf: HufEncodeScratch,
}

#[inline]
fn wenc14(a: u16, b: u16) -> (u16, u16) {
    let ai = i32::from(a as i16);
    let bi = i32::from(b as i16);
    let m = ((ai + bi) >> 1) as i16;
    let d = (ai - bi) as i16;
    (m as u16, d as u16)
}

#[inline]
fn wdec14(l: u16, h: u16) -> (u16, u16) {
    let li = i32::from(l as i16);
    let hi = i32::from(h as i16);
    let ai = li + (hi & 1) + (hi >> 1);
    (ai as i16 as u16, (ai - hi) as i16 as u16)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn wdec14_quad(p00: u16, p01: u16, p10: u16, p11: u16) -> (u16, u16, u16, u16) {
    // For every `i16` `h`, `(h & 1) + (h >> 1) == h - (h >> 1)` in exact integers,
    // so wrapping `i16` `b = l - (h >> 1); a = b + h` matches `wdec14` composition
    // bit-for-bit even on arbitrary/corrupt inputs outside the 14-bit range.
    let (a, b, c, d) = (p00 as i16, p10 as i16, p01 as i16, p11 as i16);
    let i10 = a.wrapping_sub(b >> 1);
    let i00 = i10.wrapping_add(b);
    let i11 = c.wrapping_sub(d >> 1);
    let i01 = i11.wrapping_add(d);
    let o01 = i00.wrapping_sub(i01 >> 1);
    let o00 = o01.wrapping_add(i01);
    let o11 = i10.wrapping_sub(i11 >> 1);
    let o10 = o11.wrapping_add(i11);
    (o00 as u16, o01 as u16, o10 as u16, o11 as u16)
}

#[inline]
fn wenc16(a: u16, b: u16) -> (u16, u16) {
    let ao = (i32::from(a) + W16_OFFSET) & W16_MASK;
    let mut m = (ao + i32::from(b)) >> 1;
    let d = ao - i32::from(b);
    if d < 0 {
        m = (m + W16_OFFSET) & W16_MASK;
    }
    (m as u16, (d & W16_MASK) as u16)
}

#[inline]
fn wdec16(l: u16, h: u16) -> (u16, u16) {
    let m = i32::from(l);
    let d = i32::from(h);
    let b = (m - (d >> 1)) & W16_MASK;
    let a = (d + b - W16_OFFSET) & W16_MASK;
    (a as u16, b as u16)
}

fn wav_2d_decode(
    buf: &mut [u16],
    nx: usize,
    ox: usize,
    ny: usize,
    oy: usize,
    max_val: u16,
    use_simd: bool,
) {
    let n = nx.min(ny);
    if n < 2 {
        return;
    }
    let w14 = max_val < (1 << 14);
    let mut p = 1usize;
    while p <= n / 2 {
        p <<= 1;
    }
    let mut p2 = p;
    p >>= 1;
    // Last accessed element in a row is `ox * (nx - 1)`, so slice length is
    // `ox * (nx - 1) + 1` (safe when `buf` is offset by `j = 1` for 32-bit channels).
    let row_span = ox * (nx - 1) + 1;

    while p >= 1 {
        let oy1 = oy * p;
        let oy2 = oy * p2;
        let ox1 = ox * p;
        let ox2 = ox * p2;
        let end_y = oy * (ny - p2);

        let mut py = 0usize;
        while py <= end_y {
            let (top_part, bot_part) = buf[py..].split_at_mut(oy1);
            let row0 = &mut top_part[..row_span];
            let row1 = &mut bot_part[..row_span];
            let end_x = ox * (nx - p2);
            let mut px = 0usize;

            if w14 && ox1 == 1 {
                // Finest `HALF` level (`p == 1, ox == 1`): contiguous pairs.
                #[cfg(feature = "simd")]
                if use_simd {
                    libimg_simd::exr_piz_wdec14_rows_p1(row0, row1);
                    px = row_span & !1;
                }
                #[cfg(not(feature = "simd"))]
                let _ = use_simd;
                if px == 0 {
                    let r0_pairs = row0.as_chunks_mut::<2>().0;
                    let r1_pairs = row1.as_chunks_mut::<2>().0;
                    for (a, b) in r0_pairs.iter_mut().zip(r1_pairs.iter_mut()) {
                        let (o00, o01, o10, o11) = wdec14_quad(a[0], a[1], b[0], b[1]);
                        *a = [o00, o01];
                        *b = [o10, o11];
                    }
                    px = r0_pairs.len() * 2;
                }
            } else if w14 && ox == 1 && ox1 == 2 {
                #[cfg(feature = "simd")]
                if use_simd {
                    libimg_simd::exr_piz_wdec14_rows_p2(row0, row1);
                    px = row_span & !3;
                }
                if px == 0 {
                    let r0_q = row0.as_chunks_mut::<4>().0;
                    let r1_q = row1.as_chunks_mut::<4>().0;
                    for (a, b) in r0_q.iter_mut().zip(r1_q.iter_mut()) {
                        let (o00, o01, o10, o11) = wdec14_quad(a[0], a[2], b[0], b[2]);
                        a[0] = o00;
                        a[2] = o01;
                        b[0] = o10;
                        b[2] = o11;
                    }
                    px = r0_q.len() * 4;
                }
            } else if w14 {
                while px <= end_x {
                    let (o00, o01, o10, o11) =
                        wdec14_quad(row0[px], row0[px + ox1], row1[px], row1[px + ox1]);
                    row0[px] = o00;
                    row0[px + ox1] = o01;
                    row1[px] = o10;
                    row1[px + ox1] = o11;
                    px += ox2;
                }
            } else {
                while px <= end_x {
                    let (i00, i10) = wdec16(row0[px], row1[px]);
                    let (i01, i11) = wdec16(row0[px + ox1], row1[px + ox1]);
                    let (o00, o01) = wdec16(i00, i01);
                    let (o10, o11) = wdec16(i10, i11);
                    row0[px] = o00;
                    row0[px + ox1] = o01;
                    row1[px] = o10;
                    row1[px + ox1] = o11;
                    px += ox2;
                }
            }

            if (nx & p) != 0 {
                let (a, b) = if w14 {
                    wdec14(row0[px], row1[px])
                } else {
                    wdec16(row0[px], row1[px])
                };
                row0[px] = a;
                row1[px] = b;
            }

            py += oy2;
        }

        if (ny & p) != 0 {
            let row = &mut buf[py..py + row_span];
            let end_x = ox * (nx - p2);
            let mut px = 0usize;
            if w14 {
                while px <= end_x {
                    let (a, b) = wdec14(row[px], row[px + ox1]);
                    row[px] = a;
                    row[px + ox1] = b;
                    px += ox2;
                }
            } else {
                while px <= end_x {
                    let (a, b) = wdec16(row[px], row[px + ox1]);
                    row[px] = a;
                    row[px + ox1] = b;
                    px += ox2;
                }
            }
        }

        p2 = p;
        p >>= 1;
    }
}

fn wav_2d_encode(buf: &mut [u16], nx: usize, ox: usize, ny: usize, oy: usize, max_val: u16) {
    let n = nx.min(ny);
    if n < 2 {
        return;
    }
    let w14 = max_val < (1 << 14);
    let mut p = 1usize;
    let mut p2 = 2usize;
    // Last accessed element in a row is `ox * (nx - 1)`, so slice length is
    // `ox * (nx - 1) + 1` (safe when `buf` is offset by `j = 1` for 32-bit channels).
    let row_span = ox * (nx - 1) + 1;

    while p2 <= n {
        let oy1 = oy * p;
        let oy2 = oy * p2;
        let ox1 = ox * p;
        let ox2 = ox * p2;
        let end_y = oy * (ny - p2);

        let mut py = 0usize;
        while py <= end_y {
            let (top_part, bot_part) = buf[py..].split_at_mut(oy1);
            let row0 = &mut top_part[..row_span];
            let row1 = &mut bot_part[..row_span];
            let end_x = ox * (nx - p2);
            let mut px = 0usize;
            if w14 {
                while px <= end_x {
                    let (i00, i01) = wenc14(row0[px], row0[px + ox1]);
                    let (i10, i11) = wenc14(row1[px], row1[px + ox1]);
                    let (o00, o10) = wenc14(i00, i10);
                    let (o01, o11) = wenc14(i01, i11);
                    row0[px] = o00;
                    row1[px] = o10;
                    row0[px + ox1] = o01;
                    row1[px + ox1] = o11;
                    px += ox2;
                }
            } else {
                while px <= end_x {
                    let (i00, i01) = wenc16(row0[px], row0[px + ox1]);
                    let (i10, i11) = wenc16(row1[px], row1[px + ox1]);
                    let (o00, o10) = wenc16(i00, i10);
                    let (o01, o11) = wenc16(i01, i11);
                    row0[px] = o00;
                    row1[px] = o10;
                    row0[px + ox1] = o01;
                    row1[px + ox1] = o11;
                    px += ox2;
                }
            }
            if (nx & p) != 0 {
                let (l, h) = if w14 {
                    wenc14(row0[px], row1[px])
                } else {
                    wenc16(row0[px], row1[px])
                };
                row0[px] = l;
                row1[px] = h;
            }
            py += oy2;
        }

        if (ny & p) != 0 {
            let row = &mut buf[py..py + row_span];
            let end_x = ox * (nx - p2);
            let mut px = 0usize;
            if w14 {
                while px <= end_x {
                    let (l, h) = wenc14(row[px], row[px + ox1]);
                    row[px] = l;
                    row[px + ox1] = h;
                    px += ox2;
                }
            } else {
                while px <= end_x {
                    let (l, h) = wenc16(row[px], row[px + ox1]);
                    row[px] = l;
                    row[px + ox1] = h;
                    px += ox2;
                }
            }
        }

        p = p2;
        if p > n / 2 {
            break;
        }
        p2 <<= 1;
    }
}

#[inline]
fn lut_get(lut: &[u16], idx: u16) -> u16 {
    let i = idx as usize;
    if i < lut.len() { lut[i] } else { 0 }
}

#[inline]
fn planar_row(
    words: &[u16],
    slot: ExrChannelSlot,
    bw: usize,
    bh: usize,
    sy: usize,
    src_x0: usize,
    copy_w: usize,
) -> &[u16] {
    let wps = slot.sample_type.bytes_per_sample() / 2;
    let plane_start = (slot.byte_offset / 2) * bw * bh;
    let start = plane_start + (sy * bw + src_x0) * wps;
    &words[start..start + copy_w * wps]
}

#[inline]
fn write_planar_lane<const OFFSET: usize>(
    row: &[u16],
    sample_type: ExrSampleType,
    lut: &[u16],
    dst: &mut [[u8; 16]],
) {
    write_planar_lane_at(row, sample_type, lut, dst, OFFSET);
}

#[cfg_attr(not(target_arch = "wasm32"), inline)]
fn write_planar_lane_at(
    row: &[u16],
    sample_type: ExrSampleType,
    lut: &[u16],
    dst: &mut [[u8; 16]],
    offset: usize,
) {
    match sample_type {
        ExrSampleType::Half => {
            for (px, &w) in dst.iter_mut().zip(row) {
                let bits = f16_to_f32_bits(lut_get(lut, w));
                px[offset..offset + 4].copy_from_slice(&bits.to_ne_bytes());
            }
        }
        ExrSampleType::Float => {
            for (px, &[lo, hi]) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                let bits = u32::from(lut_get(lut, lo)) | (u32::from(lut_get(lut, hi)) << 16);
                px[offset..offset + 4].copy_from_slice(&bits.to_ne_bytes());
            }
        }
        ExrSampleType::Uint => {
            for (px, &[lo, hi]) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                let val = u32::from(lut_get(lut, lo)) | (u32::from(lut_get(lut, hi)) << 16);
                px[offset..offset + 4].copy_from_slice(&(val as f32).to_ne_bytes());
            }
        }
    }
}

/// Decompress a `PIZ` block and write the clipped visible region directly into
/// the destination native-endian `RGBA_F32` image buffer `out`.
pub(super) fn decode_piz_into_rgba(
    src: &[u8],
    channels: &[ExrChannel<'_>],
    mode: ExrChannelMode,
    clip: BlockClip,
    out: &mut [u8],
    scratch: &mut PizDecodeScratch,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let (lut_len, huf_src, total_words) = prepare_piz_block(src, clip, scratch, live)?;
    huf_decompress(
        huf_src,
        &mut scratch.words[..total_words],
        &mut scratch.huf,
        live,
    )?;
    finish_piz_block(channels, mode, clip, lut_len, out, scratch, live)
}

/// Decompress two independent `PIZ` blocks (e.g. adjacent tiles) on one thread,
/// interleaving their Huffman decode loops before running inverse Haar + blit.
pub(super) fn decode_piz_pair_into_rgba(
    a: (&[u8], BlockClip, &mut PizDecodeScratch),
    b: (&[u8], BlockClip, &mut PizDecodeScratch),
    channels: &[ExrChannel<'_>],
    mode: ExrChannelMode,
    out: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let (src_a, clip_a, sc_a) = a;
    let (src_b, clip_b, sc_b) = b;
    let (lut_a, huf_a, tw_a) = prepare_piz_block(src_a, clip_a, sc_a, live)?;
    let (lut_b, huf_b, tw_b) = prepare_piz_block(src_b, clip_b, sc_b, live)?;
    huf_decompress_pair(
        (huf_a, &mut sc_a.words[..tw_a], &mut sc_a.huf),
        (huf_b, &mut sc_b.words[..tw_b], &mut sc_b.huf),
        live,
    )?;
    finish_piz_block(channels, mode, clip_a, lut_a, out, sc_a, live)?;
    finish_piz_block(channels, mode, clip_b, lut_b, out, sc_b, live)
}

fn prepare_piz_block<'a>(
    src: &'a [u8],
    clip: BlockClip,
    scratch: &mut PizDecodeScratch,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(usize, &'a [u8], usize)> {
    if src.len() < 4 {
        return Err(ImgError::malformed(
            "truncated OpenEXR PIZ bitmap header",
            Some(src.len() as u64),
        ));
    }
    let min_nz = usize::from(u16::from_le_bytes([src[0], src[1]]));
    let max_nz = usize::from(u16::from_le_bytes([src[2], src[3]]));
    if max_nz >= BITMAP_SIZE {
        return Err(ImgError::malformed(
            "OpenEXR PIZ bitmap maxNonZero out of range",
            Some(2),
        ));
    }

    let mut pos = 4usize;
    let bitmap_slice = if min_nz <= max_nz {
        let len = max_nz - min_nz + 1;
        let Some(slice) = src.get(pos..pos + len) else {
            return Err(ImgError::malformed(
                "truncated OpenEXR PIZ bitmap payload",
                Some(pos as u64),
            ));
        };
        pos += len;
        slice
    } else {
        &[]
    };

    // Count exact reverse-LUT size (0 is always implicitly included).
    let mut lut_len = 1usize;
    for (idx, &byte) in bitmap_slice.iter().enumerate() {
        let masked = if min_nz + idx == 0 { byte & !1 } else { byte };
        lut_len += masked.count_ones() as usize;
    }
    live.ensure_len(&mut scratch.lut, lut_len, 0)?;
    let lut = &mut scratch.lut[..lut_len];
    lut[0] = 0;
    let mut k = 1usize;
    for (idx, &byte) in bitmap_slice.iter().enumerate() {
        let byte_idx = min_nz + idx;
        let mut bits = if byte_idx == 0 { byte & !1 } else { byte };
        let base = (byte_idx << 3) as u16;
        while bits != 0 {
            let tz = bits.trailing_zeros() as u16;
            lut[k] = base | tz;
            k += 1;
            bits &= bits - 1;
        }
    }
    debug_assert_eq!(k, lut_len);

    let Some(len_bytes) = src.get(pos..pos + 4) else {
        return Err(ImgError::malformed(
            "truncated OpenEXR PIZ Huffman length",
            Some(pos as u64),
        ));
    };
    let huf_len =
        u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
    pos += 4;
    let Some(huf_src) = src.get(pos..pos.saturating_add(huf_len)) else {
        return Err(ImgError::malformed(
            "truncated OpenEXR PIZ Huffman payload",
            Some(pos as u64),
        ));
    };
    if huf_src.len() != huf_len {
        return Err(ImgError::malformed(
            "truncated OpenEXR PIZ Huffman payload",
            Some(pos as u64),
        ));
    }

    let total_words = clip.expected_len / 2;
    live.ensure_len(&mut scratch.words, total_words, 0)?;
    Ok((lut_len, huf_src, total_words))
}

fn finish_piz_block(
    channels: &[ExrChannel<'_>],
    mode: ExrChannelMode,
    clip: BlockClip,
    lut_len: usize,
    out: &mut [u8],
    scratch: &mut PizDecodeScratch,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let max_val = (lut_len - 1) as u16;
    let total_words = clip.expected_len / 2;
    let lut = &scratch.lut[..lut_len];
    let words = &mut scratch.words[..total_words];

    // Inverse 2D Haar wavelet only on channels referenced by `mode` (the full
    // Huffman stream is already validated and wavelet/LUT steps are infallible).
    let bw = clip.bw;
    let bh = clip.bh;
    let mut word_off = 0usize;
    for ch in channels {
        let wps = ch.sample_type.bytes_per_sample() / 2;
        let plane_words = bw * bh * wps;
        if mode.uses_byte_offset(ch.byte_offset) {
            let plane = &mut words[word_off..word_off + plane_words];
            for j in 0..wps {
                wav_2d_decode(&mut plane[j..], bw, wps, bh, wps * bw, max_val, live.simd);
            }
        }
        word_off += plane_words;
    }
    debug_assert_eq!(word_off, total_words);

    // Pre-convert the tile's compact reverse LUT from binary16 to binary32 once
    // for `HALF` RGB/RGBA blocks (with a trailing `0` sentinel for branchless
    // scalar lookup) when budget permits, avoiding per-pixel `f16 -> f32`.
    let want_lut_f32 = matches!(
        mode,
        ExrChannelMode::Rgb { r, g, b }
            if r.sample_type == ExrSampleType::Half
                && g.sample_type == ExrSampleType::Half
                && b.sample_type == ExrSampleType::Half
    ) || matches!(
        mode,
        ExrChannelMode::Rgba { r, g, b, a }
            if r.sample_type == ExrSampleType::Half
                && g.sample_type == ExrSampleType::Half
                && b.sample_type == ExrSampleType::Half
                && a.sample_type == ExrSampleType::Half
    );
    let use_lut_f32 = if !cfg!(target_arch = "wasm32")
        && want_lut_f32
        && clip.copy_w.saturating_mul(clip.copy_h).saturating_mul(3) > lut_len
    {
        let need = lut_len + 1;
        if scratch.lut_f32.len() >= need {
            true
        } else {
            let extra = (need.saturating_sub(scratch.lut_f32.capacity()) as u64)
                .saturating_mul(core::mem::size_of::<u32>() as u64);
            live.can_reserve(extra) && live.ensure_len(&mut scratch.lut_f32, need, 0).is_ok()
        }
    } else {
        false
    };
    let lut_f32 = if use_lut_f32 {
        let lf = &mut scratch.lut_f32[..lut_len + 1];
        #[cfg(feature = "simd")]
        if live.simd {
            libimg_simd::exr_f16_to_f32_bits(lut, &mut lf[..lut_len]);
        } else {
            let (sc, st) = lut.as_chunks::<8>();
            let (dc, dt) = lf[..lut_len].as_chunks_mut::<8>();
            for (d, s) in dc.iter_mut().zip(sc) {
                *d = super::f16_to_f32_bits_8(s, false);
            }
            for (d, &s) in dt.iter_mut().zip(st) {
                *d = f16_to_f32_bits(s);
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            let (sc, st) = lut.as_chunks::<8>();
            let (dc, dt) = lf[..lut_len].as_chunks_mut::<8>();
            for (d, s) in dc.iter_mut().zip(sc) {
                *d = super::f16_to_f32_bits_8(s, false);
            }
            for (d, &s) in dt.iter_mut().zip(st) {
                *d = f16_to_f32_bits(s);
            }
        }
        lf[lut_len] = 0;
        Some(&*lf)
    } else {
        None
    };

    // Emit clipped rows straight to native-endian RGBA_F32.
    let dst_row_bytes = clip.copy_w * 16;
    for dy in 0..clip.copy_h {
        let sy = clip.src_y0 + dy;
        let dst_off = ((clip.dst_y0 + dy) * clip.disp_w + clip.dst_x0) * 16;
        let dst = out[dst_off..dst_off + dst_row_bytes]
            .as_chunks_mut::<16>()
            .0;
        match mode {
            ExrChannelMode::Rgb { r, g, b } => {
                let rr = planar_row(words, r, bw, bh, sy, clip.src_x0, clip.copy_w);
                let gr = planar_row(words, g, bw, bh, sy, clip.src_x0, clip.copy_w);
                let br = planar_row(words, b, bw, bh, sy, clip.src_x0, clip.copy_w);
                if let Some(lf) = lut_f32 {
                    #[cfg(feature = "simd")]
                    if live.simd {
                        libimg_simd::exr_piz_pack_rgb_lut_f32(rr, gr, br, &lf[..lut_len], dst);
                        continue;
                    }
                    for (((px, &rv), &gv), &bv) in dst.iter_mut().zip(rr).zip(gr).zip(br) {
                        *px = pack_rgba(
                            lf[(rv as usize).min(lut_len)].to_ne_bytes(),
                            lf[(gv as usize).min(lut_len)].to_ne_bytes(),
                            lf[(bv as usize).min(lut_len)].to_ne_bytes(),
                            ONE_F32_NE,
                        );
                    }
                } else if !cfg!(target_arch = "wasm32")
                    && r.sample_type == ExrSampleType::Half
                    && g.sample_type == ExrSampleType::Half
                    && b.sample_type == ExrSampleType::Half
                {
                    let (rc, rt) = rr.as_chunks::<8>();
                    let (gc, gt) = gr.as_chunks::<8>();
                    let (bc, bt) = br.as_chunks::<8>();
                    let (dc, dt) = dst.as_chunks_mut::<8>();
                    for (((d8, r8), g8), b8) in dc.iter_mut().zip(rc).zip(gc).zip(bc) {
                        let rh = r8.map(|v| lut_get(lut, v));
                        let gh = g8.map(|v| lut_get(lut, v));
                        let bh = b8.map(|v| lut_get(lut, v));
                        let rf = super::f16_to_f32_bits_8(&rh, live.simd);
                        let gf = super::f16_to_f32_bits_8(&gh, live.simd);
                        let bf = super::f16_to_f32_bits_8(&bh, live.simd);
                        for i in 0..8 {
                            d8[i] = pack_rgba(
                                rf[i].to_ne_bytes(),
                                gf[i].to_ne_bytes(),
                                bf[i].to_ne_bytes(),
                                ONE_F32_NE,
                            );
                        }
                    }
                    for (((px, &rv), &gv), &bv) in dt.iter_mut().zip(rt).zip(gt).zip(bt) {
                        *px = pack_rgba(
                            f16_to_f32_bits(lut_get(lut, rv)).to_ne_bytes(),
                            f16_to_f32_bits(lut_get(lut, gv)).to_ne_bytes(),
                            f16_to_f32_bits(lut_get(lut, bv)).to_ne_bytes(),
                            ONE_F32_NE,
                        );
                    }
                } else {
                    write_planar_lane::<0>(rr, r.sample_type, lut, dst);
                    write_planar_lane::<4>(gr, g.sample_type, lut, dst);
                    write_planar_lane::<8>(br, b.sample_type, lut, dst);
                    for px in dst {
                        px[12..16].copy_from_slice(&ONE_F32_NE);
                    }
                }
            }
            ExrChannelMode::Rgba { r, g, b, a } => {
                let rr = planar_row(words, r, bw, bh, sy, clip.src_x0, clip.copy_w);
                let gr = planar_row(words, g, bw, bh, sy, clip.src_x0, clip.copy_w);
                let br = planar_row(words, b, bw, bh, sy, clip.src_x0, clip.copy_w);
                let ar = planar_row(words, a, bw, bh, sy, clip.src_x0, clip.copy_w);
                if let Some(lf) = lut_f32 {
                    for ((((px, &rv), &gv), &bv), &av) in
                        dst.iter_mut().zip(rr).zip(gr).zip(br).zip(ar)
                    {
                        *px = pack_rgba(
                            lf[(rv as usize).min(lut_len)].to_ne_bytes(),
                            lf[(gv as usize).min(lut_len)].to_ne_bytes(),
                            lf[(bv as usize).min(lut_len)].to_ne_bytes(),
                            lf[(av as usize).min(lut_len)].to_ne_bytes(),
                        );
                    }
                } else if !cfg!(target_arch = "wasm32")
                    && r.sample_type == ExrSampleType::Half
                    && g.sample_type == ExrSampleType::Half
                    && b.sample_type == ExrSampleType::Half
                    && a.sample_type == ExrSampleType::Half
                {
                    for ((((px, &rv), &gv), &bv), &av) in
                        dst.iter_mut().zip(rr).zip(gr).zip(br).zip(ar)
                    {
                        *px = pack_rgba(
                            f16_to_f32_bits(lut_get(lut, rv)).to_ne_bytes(),
                            f16_to_f32_bits(lut_get(lut, gv)).to_ne_bytes(),
                            f16_to_f32_bits(lut_get(lut, bv)).to_ne_bytes(),
                            f16_to_f32_bits(lut_get(lut, av)).to_ne_bytes(),
                        );
                    }
                } else {
                    write_planar_lane::<0>(rr, r.sample_type, lut, dst);
                    write_planar_lane::<4>(gr, g.sample_type, lut, dst);
                    write_planar_lane::<8>(br, b.sample_type, lut, dst);
                    write_planar_lane::<12>(ar, a.sample_type, lut, dst);
                }
            }
            ExrChannelMode::Gray(y) => {
                let yr = planar_row(words, y, bw, bh, sy, clip.src_x0, clip.copy_w);
                match y.sample_type {
                    ExrSampleType::Half => {
                        for (px, &w) in dst.iter_mut().zip(yr) {
                            let v = f16_to_f32_bits(lut_get(lut, w)).to_ne_bytes();
                            *px = pack_rgba(v, v, v, ONE_F32_NE);
                        }
                    }
                    ExrSampleType::Float => {
                        for (px, &[lo, hi]) in dst.iter_mut().zip(yr.as_chunks::<2>().0) {
                            let v = (u32::from(lut_get(lut, lo))
                                | (u32::from(lut_get(lut, hi)) << 16))
                                .to_ne_bytes();
                            *px = pack_rgba(v, v, v, ONE_F32_NE);
                        }
                    }
                    ExrSampleType::Uint => {
                        for (px, &[lo, hi]) in dst.iter_mut().zip(yr.as_chunks::<2>().0) {
                            let val =
                                u32::from(lut_get(lut, lo)) | (u32::from(lut_get(lut, hi)) << 16);
                            let v = (val as f32).to_ne_bytes();
                            *px = pack_rgba(v, v, v, ONE_F32_NE);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Compress a homogeneous-sample-type little-endian scanline-interleaved block
/// with `PIZ` into `dst`. Returns `Ok(Some(len))` strictly smaller than
/// `raw.len()`, or `Ok(None)` when the caller should store `raw` uncompressed.
pub(super) fn compress_piz(
    raw: &[u8],
    num_channels: usize,
    words_per_sample: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
    scratch: &mut PizEncodeScratch,
) -> ImgResult<Option<usize>> {
    debug_assert_eq!(dst.len(), raw.len());
    // Must be strictly smaller than `raw.len()` (at least 4B bitmap hdr + 4B len + 20B huf).
    if raw.len() <= 28 {
        return Ok(None);
    }
    let max_out = raw.len() - 1;
    let total_words = raw.len() / 2;
    let ch_row_words = width * words_per_sample;
    let ch_row_bytes = ch_row_words * 2;
    let ch_plane_words = ch_row_words * height;
    let row_stride = ch_row_bytes * num_channels;

    try_ensure_len(&mut scratch.words, total_words, 0)?;
    let words = &mut scratch.words[..total_words];

    // Transpose scanline-interleaved LE bytes into channel-planar native u16 words.
    for y in 0..height {
        let line = &raw[y * row_stride..(y + 1) * row_stride];
        for c in 0..num_channels {
            let src_row = line[c * ch_row_bytes..(c + 1) * ch_row_bytes]
                .as_chunks::<2>()
                .0;
            let dst_off = c * ch_plane_words + y * ch_row_words;
            let dst_row = &mut words[dst_off..dst_off + ch_row_words];
            for (slot, &pair) in dst_row.iter_mut().zip(src_row) {
                *slot = u16::from_le_bytes(pair);
            }
        }
    }

    // Build bitmap (0 is implicit) and forward LUT.
    try_ensure_len(&mut scratch.bitmap, BITMAP_SIZE, 0)?;
    let bitmap = &mut scratch.bitmap[..BITMAP_SIZE];
    bitmap.fill(0);
    for &w in words.iter() {
        bitmap[(w >> 3) as usize] |= 1u8 << (w & 7);
    }
    bitmap[0] &= !1;

    let mut min_nz = BITMAP_SIZE - 1;
    let mut max_nz = 0usize;
    for (i, &b) in bitmap.iter().enumerate() {
        if b != 0 {
            if i < min_nz {
                min_nz = i;
            }
            max_nz = i;
        }
    }

    let bitmap_bytes = if min_nz <= max_nz {
        max_nz - min_nz + 1
    } else {
        0
    };
    if 4 + bitmap_bytes + 4 + 20 > max_out {
        return Ok(None);
    }

    try_ensure_len(&mut scratch.lut, USHORT_RANGE, 0)?;
    let lut = &mut scratch.lut[..USHORT_RANGE];
    lut[0] = 0;
    let mut k = 1u32;
    if min_nz <= max_nz {
        for (idx, &byte) in bitmap[min_nz..=max_nz].iter().enumerate() {
            let mut bits = byte;
            let base = (min_nz + idx) << 3;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                lut[base | tz] = k as u16;
                k += 1;
                bits &= bits - 1;
            }
        }
    }
    let max_val = (k - 1) as u16;

    for slot in words.iter_mut() {
        *slot = lut[*slot as usize];
    }

    // Forward 2D Haar wavelet per channel and 16-bit sub-word.
    for c in 0..num_channels {
        let plane = &mut words[c * ch_plane_words..(c + 1) * ch_plane_words];
        for j in 0..words_per_sample {
            wav_2d_encode(
                &mut plane[j..],
                width,
                words_per_sample,
                height,
                ch_row_words,
                max_val,
            );
        }
    }

    dst[0..2].copy_from_slice(&(min_nz as u16).to_le_bytes());
    dst[2..4].copy_from_slice(&(max_nz as u16).to_le_bytes());
    let mut pos = 4usize;
    if bitmap_bytes > 0 {
        dst[pos..pos + bitmap_bytes].copy_from_slice(&bitmap[min_nz..=max_nz]);
        pos += bitmap_bytes;
    }
    let len_pos = pos;
    pos += 4;

    let Some(huf_len) = huf_compress_bounded(words, &mut dst[pos..max_out], &mut scratch.huf)?
    else {
        return Ok(None);
    };
    let Ok(huf_len_u32) = u32::try_from(huf_len) else {
        return Ok(None);
    };
    dst[len_pos..len_pos + 4].copy_from_slice(&huf_len_u32.to_le_bytes());
    Ok(Some(pos + huf_len))
}
