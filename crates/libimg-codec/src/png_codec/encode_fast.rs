//! Fast non-`wasm32` ISO/IEC 15948 PNG encoder with opt-in bit-exact `libimg-simd`
//! adaptive row filtering (`None`/`Sub`/`Up`/`Avg`/`Paeth`), SIMD Adler-32 and CRC-32,
//! zero-copy `U8` previous-row borrowing, and retained-capacity `IDAT` flushing.
//!
//! Output is byte-for-byte identical to [`super::encode_png`] for both `simd_enabled = false`
//! and `simd_enabled = true`.

use libimg_core::{ImageSpec, ImgError, ImgResult};
use libimg_io::deflate::{CompressionLevel, Crc32, Encoder};

use crate::exif::prepare_exif_for_encode;

use super::encode::{DEFAULT_IDAT_CHUNK_BYTES, PngEncodeHeader, write_iend, write_png_header};
use super::filter::{filter_row_adaptive, swap_u16_be_ne};
use super::{PngBitDepth, encode_format_for_png};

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

    let mut out = Vec::with_capacity((data.len() / 2).clamp(128, 16 * 1024 * 1024));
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
    let mut prev_u8: Option<&[u8]> = None;
    let mut has_prev_be = false;

    for row_ne in data.chunks_exact(row_bytes) {
        let (wire_row, prev) = if is_u16 {
            cur_be.copy_from_slice(row_ne);
            swap_u16_be_ne(&mut cur_be);
            (cur_be.as_slice(), has_prev_be.then_some(prev_be.as_slice()))
        } else {
            (row_ne, prev_u8)
        };

        let filter = {
            #[cfg(feature = "simd")]
            {
                if use_simd {
                    libimg_simd::png_filter_row_adaptive(wire_row, prev, bpp, &mut filt_buf[1..])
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
        } else {
            prev_u8 = Some(row_ne);
        }

        if encoder.output().len() >= DEFAULT_IDAT_CHUNK_BYTES {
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
