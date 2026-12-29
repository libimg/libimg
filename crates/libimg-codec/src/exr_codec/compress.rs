//! OpenEXR byte-reorder/predictor, RLE, ZIPS/ZIP, and PXR24 codecs built over
//! [`libimg_io::deflate`].

use libimg_core::{ImgError, ImgResult};
use libimg_io::deflate::{CompressionLevel, compress_zlib, decompress_zlib_into};

use super::{ExrChannel, ExrSampleType};

const RLE_MIN_RUN: usize = 3;
const RLE_MAX_RUN: usize = 127;

/// Split `src` into even-indexed bytes followed by odd-indexed bytes in `dst`,
/// then apply OpenEXR's biased horizontal byte-difference predictor in place.
///
/// Caller invariant: `dst.len() == src.len()`.
pub(super) fn reorder_and_predict(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    if n == 0 {
        return;
    }
    let half = n.div_ceil(2);
    let (even, odd) = dst.split_at_mut(half);
    let (pairs, rem) = src.as_chunks::<2>();
    for (i, &[a, b]) in pairs.iter().enumerate() {
        even[i] = a;
        odd[i] = b;
    }
    if let Some(&last) = rem.first() {
        even[pairs.len()] = last;
    }

    let mut prev = dst[0];
    for slot in &mut dst[1..] {
        let cur = *slot;
        *slot = cur.wrapping_sub(prev).wrapping_add(128);
        prev = cur;
    }
}

/// Undo OpenEXR's biased horizontal byte-difference predictor in `scratch` in
/// place, then re-interleave its even and odd halves into `dst`.
///
/// Caller invariant: `scratch.len() == dst.len()`.
pub(super) fn unpredict_and_reorder(scratch: &mut [u8], dst: &mut [u8]) {
    debug_assert_eq!(scratch.len(), dst.len());
    let n = scratch.len();
    if n == 0 {
        return;
    }
    let mut prev = scratch[0];
    for slot in &mut scratch[1..] {
        let cur = prev.wrapping_add(*slot).wrapping_sub(128);
        *slot = cur;
        prev = cur;
    }

    let half = n.div_ceil(2);
    let (even, odd) = scratch.split_at(half);
    let (pairs, rem) = dst.as_chunks_mut::<2>();
    for ((pair, &a), &b) in pairs.iter_mut().zip(even.iter()).zip(odd.iter()) {
        *pair = [a, b];
    }
    if let Some(last) = rem.first_mut() {
        *last = even[half - 1];
    }
}

/// Decode a raw OpenEXR RLE stream (without predictor/reorder) into `dst`,
/// requiring the entire input to be consumed and `dst` to be filled exactly.
pub(super) fn rle_decompress_raw(src: &[u8], dst: &mut [u8]) -> ImgResult<()> {
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let in_len = src.len();
    let out_len = dst.len();

    while in_pos < in_len {
        let tag = src[in_pos] as i8;
        in_pos += 1;
        if tag < 0 {
            let count = (-i32::from(tag)) as usize;
            if in_len - in_pos < count || out_len - out_pos < count {
                return Err(ImgError::malformed(
                    "OpenEXR RLE literal run exceeds buffer bounds",
                    Some(in_pos as u64),
                ));
            }
            dst[out_pos..out_pos + count].copy_from_slice(&src[in_pos..in_pos + count]);
            in_pos += count;
            out_pos += count;
        } else {
            if in_pos >= in_len {
                return Err(ImgError::malformed(
                    "truncated OpenEXR RLE repeat run",
                    Some(in_pos as u64),
                ));
            }
            let val = src[in_pos];
            in_pos += 1;
            let count = (tag as usize) + 1;
            if out_len - out_pos < count {
                return Err(ImgError::malformed(
                    "OpenEXR RLE repeat run exceeds output length",
                    Some(in_pos as u64),
                ));
            }
            dst[out_pos..out_pos + count].fill(val);
            out_pos += count;
        }
    }

    if out_pos != out_len {
        return Err(ImgError::malformed_bounds(
            "OpenEXR RLE output length mismatch",
            None,
            out_len as u64,
            out_pos as u64,
        ));
    }
    Ok(())
}

/// Encode `src` with raw OpenEXR RLE into `dst` (which must have capacity
/// `>= max_out`), returning `Some(written)` only when `written < max_out` so
/// incompressible blocks bail out early and store raw bytes.
pub(super) fn rle_compress_raw_bounded(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let limit = dst.len();
    let n = src.len();
    let mut run_start = 0usize;
    let mut out_pos = 0usize;

    while run_start < n {
        let first = src[run_start];
        let mut run_end = run_start + 1;
        while run_end < n && src[run_end] == first && run_end - run_start - 1 < RLE_MAX_RUN {
            run_end += 1;
        }

        if run_end - run_start >= RLE_MIN_RUN {
            if out_pos + 2 >= limit {
                return None;
            }
            dst[out_pos] = (run_end - run_start - 1) as u8;
            dst[out_pos + 1] = first;
            out_pos += 2;
            run_start = run_end;
        } else {
            while run_end < n
                && run_end - run_start < RLE_MAX_RUN
                && (run_end + 2 >= n
                    || src[run_end] != src[run_end + 1]
                    || src[run_end + 1] != src[run_end + 2])
            {
                run_end += 1;
            }
            let count = run_end - run_start;
            if out_pos + 1 + count >= limit {
                return None;
            }
            dst[out_pos] = (-(count as i8)) as u8;
            dst[out_pos + 1..out_pos + 1 + count].copy_from_slice(&src[run_start..run_end]);
            out_pos += 1 + count;
            run_start = run_end;
        }
    }

    Some(out_pos)
}

/// Decompress an OpenEXR `RLE` block into `dst` using `scratch`.
pub(super) fn decompress_rle(src: &[u8], scratch: &mut [u8], dst: &mut [u8]) -> ImgResult<()> {
    debug_assert_eq!(scratch.len(), dst.len());
    rle_decompress_raw(src, scratch)?;
    unpredict_and_reorder(scratch, dst);
    Ok(())
}

/// Compress an OpenEXR `RLE` block. Returns `Some(len)` strictly smaller than
/// `src.len()`, or `None` when the block should be stored uncompressed.
pub(super) fn compress_rle(src: &[u8], scratch: &mut [u8], dst: &mut [u8]) -> Option<usize> {
    debug_assert_eq!(src.len(), scratch.len());
    debug_assert_eq!(src.len(), dst.len());
    reorder_and_predict(src, scratch);
    rle_compress_raw_bounded(scratch, dst)
}

/// Decompress an RFC 1950 zlib stream into `dst`, requiring exact length match.
pub(super) fn decompress_zlib_exact(src: &[u8], dst: &mut [u8], label: &str) -> ImgResult<()> {
    let written = decompress_zlib_into(src, dst)
        .map_err(|err| ImgError::malformed(format!("{label}: {err}"), None))?;
    if written != dst.len() {
        return Err(ImgError::malformed_bounds(
            format!("{label} decompressed length mismatch"),
            None,
            dst.len() as u64,
            written as u64,
        ));
    }
    Ok(())
}

/// Decompress an OpenEXR `ZIPS` or `ZIP` block into `dst` using `scratch`.
pub(super) fn decompress_zip(src: &[u8], scratch: &mut [u8], dst: &mut [u8]) -> ImgResult<()> {
    debug_assert_eq!(scratch.len(), dst.len());
    decompress_zlib_exact(src, scratch, "OpenEXR ZIP")?;
    unpredict_and_reorder(scratch, dst);
    Ok(())
}

/// Compress an OpenEXR `ZIPS` or `ZIP` block using `libimg_io::deflate`.
pub(super) fn compress_zip(src: &[u8], scratch: &mut [u8]) -> Vec<u8> {
    debug_assert_eq!(src.len(), scratch.len());
    reorder_and_predict(src, scratch);
    compress_zlib(scratch, CompressionLevel::Fast)
}

/// Compute the exact uncompressed PXR24 byte-plane payload length for a block
/// of size `width x height` (`UINT` = 4 B, `HALF` = 2 B, `FLOAT` = 3 B).
pub(super) fn pxr24_uncompressed_len(
    channels: &[ExrChannel<'_>],
    width: usize,
    height: usize,
) -> ImgResult<usize> {
    let mut bpp = 0usize;
    for ch in channels {
        let sz = match ch.sample_type {
            ExrSampleType::Uint => 4,
            ExrSampleType::Half => 2,
            ExrSampleType::Float => 3,
        };
        bpp = bpp.checked_add(sz).ok_or_else(|| {
            ImgError::overflow("exr_pxr24_bpp", Some(bpp as u64), Some(sz as u64))
        })?;
    }
    bpp.checked_mul(width)
        .and_then(|row| row.checked_mul(height))
        .ok_or_else(|| {
            ImgError::overflow("exr_pxr24_bytes", Some(width as u64), Some(height as u64))
        })
}

/// Decompress an OpenEXR `PXR24` block into little-endian scanline-interleaved
/// `dst`. `scratch` must have length `pxr24_uncompressed_len(channels, width, height)`.
pub(super) fn decompress_pxr24(
    src: &[u8],
    channels: &[ExrChannel<'_>],
    width: usize,
    height: usize,
    scratch: &mut [u8],
    dst: &mut [u8],
) -> ImgResult<()> {
    decompress_zlib_exact(src, scratch, "OpenEXR PXR24")?;

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    for _y in 0..height {
        for ch in channels {
            match ch.sample_type {
                ExrSampleType::Uint => {
                    let plane_len = width * 4;
                    let planes = &scratch[in_pos..in_pos + plane_len];
                    let p0 = &planes[..width];
                    let p1 = &planes[width..width * 2];
                    let p2 = &planes[width * 2..width * 3];
                    let p3 = &planes[width * 3..plane_len];
                    let out = dst[out_pos..out_pos + plane_len].as_chunks_mut::<4>().0;
                    let mut acc = 0u32;
                    for ((((slot, &b0), &b1), &b2), &b3) in
                        out.iter_mut().zip(p0).zip(p1).zip(p2).zip(p3)
                    {
                        let diff = u32::from_be_bytes([b0, b1, b2, b3]);
                        acc = acc.wrapping_add(diff);
                        *slot = acc.to_le_bytes();
                    }
                    in_pos += plane_len;
                    out_pos += plane_len;
                }
                ExrSampleType::Half => {
                    let plane_len = width * 2;
                    let planes = &scratch[in_pos..in_pos + plane_len];
                    let (p0, p1) = planes.split_at(width);
                    let out = dst[out_pos..out_pos + plane_len].as_chunks_mut::<2>().0;
                    let mut acc = 0u16;
                    for ((slot, &b0), &b1) in out.iter_mut().zip(p0).zip(p1) {
                        let diff = u16::from_be_bytes([b0, b1]);
                        acc = acc.wrapping_add(diff);
                        *slot = acc.to_le_bytes();
                    }
                    in_pos += plane_len;
                    out_pos += plane_len;
                }
                ExrSampleType::Float => {
                    let in_len = width * 3;
                    let out_len = width * 4;
                    let planes = &scratch[in_pos..in_pos + in_len];
                    let p0 = &planes[..width];
                    let p1 = &planes[width..width * 2];
                    let p2 = &planes[width * 2..in_len];
                    let out = dst[out_pos..out_pos + out_len].as_chunks_mut::<4>().0;
                    let mut acc = 0u32;
                    for (((slot, &b0), &b1), &b2) in out.iter_mut().zip(p0).zip(p1).zip(p2) {
                        let diff = u32::from_be_bytes([b0, b1, b2, 0]);
                        acc = acc.wrapping_add(diff);
                        *slot = acc.to_le_bytes();
                    }
                    in_pos += in_len;
                    out_pos += out_len;
                }
            }
        }
    }

    debug_assert_eq!(in_pos, scratch.len());
    debug_assert_eq!(out_pos, dst.len());
    Ok(())
}
