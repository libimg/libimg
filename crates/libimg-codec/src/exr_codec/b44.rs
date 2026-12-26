//! OpenEXR `B44` and `B44A` 4x4 lossy `HALF` block decoder.
//!
//! Non-`HALF` channels are stored verbatim in channel-planar order. `HALF`
//! channels are stored as 4x4 blocks: either a 3-byte flat-field block when
//! `b[2] >= (13 << 2)` or a 14-byte block (`s[0]` big-endian `u16`, 6-bit
//! `shift <= 12`, and fifteen 6-bit signed-biased differences). Channels with
//! `pLinear != 0` apply `8 * ln(x)` after unpacking.

use libimg_core::{ImgError, ImgResult};

use super::{ExrChannel, ExrSampleType, LiveBudget, f16_to_f32, f32_to_f16_bits};

const B44_LOG_LUT_LEN: usize = 0x8000;
const B44_LUT_PIXEL_THRESHOLD: usize = 4096;

/// Reusable, [`LiveBudget`]-accounted scratch for `B44`/`B44A` decoding.
#[derive(Default)]
pub(super) struct B44Scratch {
    /// Optional `8 * ln(half)` table for non-negative half bit patterns `0..0x8000`.
    log_lut: Vec<u16>,
}

/// Convert a `B44`-encoded `HALF` value back to perceptually linear `HALF`
/// (`pLinear != 0`), matching OpenEXR's `logTable`.
#[inline]
fn b44_to_linear_half(x: u16) -> u16 {
    if (x & 0x7c00) == 0x7c00 || x > 0x8000 {
        return 0;
    }
    if x == 0 || x == 0x8000 {
        // `8 * ln(±0.0) = -inf` in binary16.
        return 0xfc00;
    }
    f32_to_f16_bits(8.0 * f16_to_f32(x).ln())
}

#[inline]
fn b44_to_linear_lookup(x: u16, lut: &[u16]) -> u16 {
    if x > 0x8000 {
        0
    } else if x == 0x8000 {
        0xfc00
    } else if lut.len() == B44_LOG_LUT_LEN {
        lut[x as usize]
    } else {
        b44_to_linear_half(x)
    }
}

#[inline]
fn unbias_half_ordered(v: u16) -> u16 {
    if (v & 0x8000) != 0 { v & 0x7fff } else { !v }
}

#[inline]
fn unpack3(b: &[u8; 3]) -> [u16; 16] {
    let v = unbias_half_ordered(u16::from_be_bytes([b[0], b[1]]));
    [v; 16]
}

#[inline]
fn step(base: u16, delta6: u32, shift: u32, bias: u32) -> u16 {
    u32::from(base)
        .wrapping_add(delta6 << shift)
        .wrapping_sub(bias) as u16
}

#[inline]
fn unpack14(b: &[u8; 14]) -> [u16; 16] {
    let shift = u32::from(b[2] >> 2);
    debug_assert!(shift <= 12);
    let bias = 0x20u32 << shift;

    let mut s = [0u16; 16];
    s[0] = u16::from_be_bytes([b[0], b[1]]);

    let d = |hi: u8, lo: u8, sh_hi: u32, sh_lo: u32| -> u32 {
        ((u32::from(hi) << sh_hi) | (u32::from(lo) >> sh_lo)) & 0x3f
    };

    s[4] = step(s[0], d(b[2], b[3], 4, 4), shift, bias);
    s[8] = step(s[4], d(b[3], b[4], 2, 6), shift, bias);
    s[12] = step(s[8], u32::from(b[4] & 0x3f), shift, bias);

    s[1] = step(s[0], u32::from(b[5] >> 2), shift, bias);
    s[5] = step(s[4], d(b[5], b[6], 4, 4), shift, bias);
    s[9] = step(s[8], d(b[6], b[7], 2, 6), shift, bias);
    s[13] = step(s[12], u32::from(b[7] & 0x3f), shift, bias);

    s[2] = step(s[1], u32::from(b[8] >> 2), shift, bias);
    s[6] = step(s[5], d(b[8], b[9], 4, 4), shift, bias);
    s[10] = step(s[9], d(b[9], b[10], 2, 6), shift, bias);
    s[14] = step(s[13], u32::from(b[10] & 0x3f), shift, bias);

    s[3] = step(s[2], u32::from(b[11] >> 2), shift, bias);
    s[7] = step(s[6], d(b[11], b[12], 4, 4), shift, bias);
    s[11] = step(s[10], d(b[12], b[13], 2, 6), shift, bias);
    s[15] = step(s[14], u32::from(b[13] & 0x3f), shift, bias);

    for slot in &mut s {
        *slot = unbias_half_ordered(*slot);
    }
    s
}

/// Decompress a `B44` or `B44A` block directly into little-endian
/// scanline-interleaved `dst` (`height * row_stride` bytes).
pub(super) fn decompress_b44(
    src: &[u8],
    channels: &[ExrChannel<'_>],
    width: usize,
    height: usize,
    row_stride: usize,
    dst: &mut [u8],
    scratch: (&mut B44Scratch, &mut LiveBudget<'_>),
) -> ImgResult<()> {
    let (b44_scratch, live) = scratch;
    debug_assert_eq!(dst.len(), height * row_stride);

    let pixels = width * height;
    let needs_log = channels
        .iter()
        .any(|c| c.sample_type == ExrSampleType::Half && c.p_linear);
    if needs_log
        && b44_scratch.log_lut.is_empty()
        && pixels >= B44_LUT_PIXEL_THRESHOLD
        && live.can_reserve((B44_LOG_LUT_LEN * 2) as u64)
    {
        live.ensure_len(&mut b44_scratch.log_lut, B44_LOG_LUT_LEN, 0)?;
        for (i, slot) in b44_scratch.log_lut.iter_mut().enumerate() {
            *slot = b44_to_linear_half(i as u16);
        }
    }
    let lut = b44_scratch.log_lut.as_slice();

    let mut in_pos = 0usize;
    for ch in channels {
        let bps = ch.sample_type.bytes_per_sample();
        let ch_row_off = ch.byte_offset * width;
        let ch_row_bytes = width * bps;
        if ch_row_bytes == 0 || height == 0 {
            continue;
        }

        if ch.sample_type != ExrSampleType::Half {
            let total = ch_row_bytes * height;
            if src.len() - in_pos < total {
                return Err(ImgError::malformed(
                    "truncated OpenEXR B44 non-HALF channel data",
                    Some(in_pos as u64),
                ));
            }
            for y in 0..height {
                let dst_off = y * row_stride + ch_row_off;
                dst[dst_off..dst_off + ch_row_bytes]
                    .copy_from_slice(&src[in_pos..in_pos + ch_row_bytes]);
                in_pos += ch_row_bytes;
            }
            continue;
        }

        let mut y = 0usize;
        while y < height {
            let copy_h = (height - y).min(4);
            let mut x = 0usize;
            while x < width {
                let Some(head) = src.get(in_pos..in_pos + 3) else {
                    return Err(ImgError::malformed(
                        "truncated OpenEXR B44 block header",
                        Some(in_pos as u64),
                    ));
                };
                let mut block = if head[2] >= (13 << 2) {
                    let b = [head[0], head[1], head[2]];
                    in_pos += 3;
                    unpack3(&b)
                } else {
                    let Some(raw) = src.get(in_pos..in_pos + 14) else {
                        return Err(ImgError::malformed(
                            "truncated OpenEXR B44 14-byte block",
                            Some(in_pos as u64),
                        ));
                    };
                    let mut b = [0u8; 14];
                    b.copy_from_slice(raw);
                    in_pos += 14;
                    unpack14(&b)
                };

                if ch.p_linear {
                    for slot in &mut block {
                        *slot = b44_to_linear_lookup(*slot, lut);
                    }
                }

                let copy_w = (width - x).min(4);
                for dy in 0..copy_h {
                    let dst_off = (y + dy) * row_stride + ch_row_off + x * 2;
                    let row = &mut dst[dst_off..dst_off + copy_w * 2];
                    for dx in 0..copy_w {
                        let le = block[dy * 4 + dx].to_le_bytes();
                        row[dx * 2] = le[0];
                        row[dx * 2 + 1] = le[1];
                    }
                }
                x += 4;
            }
            y += 4;
        }
    }

    Ok(())
}
