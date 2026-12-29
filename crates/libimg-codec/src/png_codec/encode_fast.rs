//! Fast non-`wasm32` ISO/IEC 15948 PNG encoder with opt-in bit-exact `libimg-simd`
//! adaptive row filtering (`None`/`Sub`/`Up`/`Avg`/`Paeth`), SIMD Adler-32 and CRC-32,
//! zero-copy `U8` previous-row borrowing, and retained-capacity `IDAT` flushing.
//!
//! Output is byte-for-byte identical to [`super::encode_png`] for both `simd_enabled = false`
//! and `simd_enabled = true`.

use libimg_core::{ImageSpec, ImgError, ImgResult};
use libimg_io::deflate::{CompressionLevel, Crc32, Encoder};

use super::encode::{DEFAULT_IDAT_CHUNK_BYTES, PngEncodeHeader, write_iend, write_png_header};
use super::filter::{filter_row_adaptive, swap_u16_be_ne_with_simd};
use super::{PngBitDepth, encode_format_for_png, prepare_exif_for_encode};

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    let (chunks, rem) = slice.as_chunks::<32>();
    for c in chunks {
        let a = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let b = u64::from_ne_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        let d = u64::from_ne_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
        let e = u64::from_ne_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
        if (a | b | d | e) != 0 {
            return false;
        }
    }
    rem.iter().all(|&b| b == 0)
}

#[inline]
fn push_idat_chunk(out: &mut Vec<u8>, payload: &[u8], simd_enabled: bool) {
    let len = payload.len() as u32;
    let mut crc = Crc32::new();
    crc.update(b"IDAT");
    if !payload.is_empty() {
        crc.update_with_simd(payload, simd_enabled);
    }
    out.reserve(12 + payload.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc.finalize().to_be_bytes());
}

#[inline]
fn emit_idat_chunks(
    out: &mut Vec<u8>,
    bytes: &[u8],
    wrote_chunk: &mut bool,
    force_nonempty: bool,
    simd_enabled: bool,
) {
    if bytes.is_empty() {
        if force_nonempty && !*wrote_chunk {
            push_idat_chunk(out, &[], simd_enabled);
            *wrote_chunk = true;
        }
        return;
    }
    for piece in bytes.chunks(DEFAULT_IDAT_CHUNK_BYTES) {
        push_idat_chunk(out, piece, simd_enabled);
        *wrote_chunk = true;
    }
}

/// Encode an interleaved `U8`/`U16` [`ImageSpec`] + buffer as a PNG byte vector.
pub fn encode_png(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_png_with_simd(spec, data, false)
}

/// Encode an interleaved `U8`/`U16` [`ImageSpec`] + buffer as a PNG byte vector, optionally
/// dispatching adaptive `None`/`Sub`/`Up`/`Avg`/`Paeth` row filtering, Adler-32, and `IDAT`
/// CRC-32 to `libimg-simd` when `simd_enabled` is `true` and `feature = "simd"` is compiled in.
///
/// Output is bit-exact with [`super::encode_png`].
pub fn encode_png_with_simd(
    spec: &ImageSpec,
    data: &[u8],
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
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
    let bpp = color_type.samples_per_pixel() * usize::from(bit_depth.bits() / 8);
    let is_u16 = bit_depth == PngBitDepth::Sixteen;

    // Start below the typical mmap threshold so highly compressible (e.g. flat UI) images avoid
    // large unused allocations; reserve the projected full output once the first IDAT flushes.
    let mut out = Vec::with_capacity((data.len() / 2).clamp(128, 64 * 1024));
    let mut reserved_bulk = false;
    write_png_header(&mut out, &hdr)?;

    #[cfg(feature = "simd")]
    let use_simd = simd_enabled;
    #[cfg(not(feature = "simd"))]
    let use_simd = {
        let _ = simd_enabled;
        false
    };

    let mut encoder = Encoder::new_zlib(CompressionLevel::Fast);
    encoder.set_simd(use_simd);

    // `filt_buf[0]` stores the filter-type byte so non-`None` rows feed `Encoder` in one call.
    let mut filt_buf = vec![0u8; row_bytes + 1];
    let mut cand_row = if use_simd {
        Vec::new()
    } else {
        vec![0u8; row_bytes]
    };
    let mut prev_be = if is_u16 {
        vec![0u8; row_bytes]
    } else {
        Vec::new()
    };
    let mut cur_be = if is_u16 {
        vec![0u8; row_bytes]
    } else {
        Vec::new()
    };

    let mut wrote_chunk = false;
    let mut prev_ne: Option<&[u8]> = None;
    let mut prev_is_zero: Option<bool> = None;
    let mut has_prev_be = false;

    for row_ne in data.chunks_exact(row_bytes) {
        // Exact tie-break match with `filter_row_adaptive`: when `row == prev`, `Up` (`2`) scores
        // `0`, and `None` (`0`) / `Sub` (`1`) score `0` iff the entire row is zero (since `Sub`
        // keeps `row[0..bpp]` unsubtracted). Byte-swapping preserves equality and all-zero status.
        if let Some(pne) = prev_ne
            && row_ne == pne
        {
            let all_zero = *prev_is_zero.get_or_insert_with(|| is_all_zero(row_ne));
            let filter = if all_zero { 0u8 } else { 2u8 };
            encoder.write(&[filter]);
            encoder.write_zeros(row_bytes);
            prev_ne = Some(row_ne);
        } else {
            prev_is_zero = None;
            let (wire_row, prev) = if is_u16 {
                cur_be.copy_from_slice(row_ne);
                swap_u16_be_ne_with_simd(&mut cur_be, use_simd);
                (cur_be.as_slice(), has_prev_be.then_some(prev_be.as_slice()))
            } else {
                (row_ne, prev_ne)
            };

            let filter = {
                #[cfg(feature = "simd")]
                {
                    if use_simd {
                        libimg_simd::png_filter_row_adaptive(
                            wire_row,
                            prev,
                            bpp,
                            &mut filt_buf[1..],
                        )
                    } else {
                        filter_row_adaptive(wire_row, prev, bpp, &mut filt_buf[1..], &mut cand_row)
                    }
                }
                #[cfg(not(feature = "simd"))]
                {
                    filter_row_adaptive(wire_row, prev, bpp, &mut filt_buf[1..], &mut cand_row)
                }
            };

            if filter == 0 {
                encoder.write(&[0]);
                encoder.write(wire_row);
            } else {
                filt_buf[0] = filter;
                encoder.write(&filt_buf);
            }

            if is_u16 {
                std::mem::swap(&mut prev_be, &mut cur_be);
                has_prev_be = true;
            }
            prev_ne = Some(row_ne);
        }

        let enc_len = encoder.output().len();
        if enc_len >= DEFAULT_IDAT_CHUNK_BYTES {
            if !reserved_bulk {
                reserved_bulk = true;
                let seen_in = encoder.total_in().max(1);
                let seen_out = enc_len as u64;
                let total_in = (data.len() as u64).saturating_add(u64::from(spec.height));
                // Project final IDAT size with ~12.5% headroom to avoid repeated reallocations.
                let proj_idat = (u128::from(total_in) * u128::from(seen_out) * 9
                    / (u128::from(seen_in) * 8))
                    .min(16 * 1024 * 1024) as usize;
                let proj = out.len().saturating_add(proj_idat).min(16 * 1024 * 1024);
                if proj > out.capacity() {
                    out.reserve(proj - out.len());
                }
            }
            emit_idat_chunks(
                &mut out,
                encoder.output(),
                &mut wrote_chunk,
                false,
                use_simd,
            );
            encoder.clear_output();
        }
    }

    let tail = encoder.finish();
    emit_idat_chunks(&mut out, &tail, &mut wrote_chunk, true, use_simd);
    write_iend(&mut out)?;
    Ok(out)
}
