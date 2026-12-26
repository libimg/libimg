//! Clean-room ISO/IEC 15948 (PNG) & APNG 1.0 chunk and streaming row encoder
//! built over `libimg_io::deflate::{Crc32, Encoder, compress_zlib}`.

use std::io::Write;

use libimg_core::{Cicp, ImgError, ImgResult};
use libimg_io::deflate::{CompressionLevel, Crc32, Encoder, compress_zlib};

use crate::sequence::{FrameBlend, FrameDisposal};

use super::filter::{filter_row_adaptive, swap_u16_be_ne};
use super::{ApngControl, MAX_PNG_U31, PNG_SIGNATURE, PngBitDepth, PngColorType};

/// Default maximum `IDAT`/`fdAT` compressed payload chunk size (64 KiB).
pub(super) const DEFAULT_IDAT_CHUNK_BYTES: usize = 64 * 1024;

/// Validated header metadata emitted before the first `IDAT` chunk.
pub(crate) struct PngEncodeHeader<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) color_type: PngColorType,
    pub(crate) bit_depth: PngBitDepth,
    pub(crate) animation: Option<ApngControl>,
    pub(crate) icc_profile: Option<&'a [u8]>,
    pub(crate) cicp: Option<Cicp>,
    pub(crate) exif: Option<&'a [u8]>,
}

/// Write a single PNG chunk (`length || type || prefix || payload || crc32`) without copying.
fn write_chunk_parts<W: Write>(
    w: &mut W,
    ctype: &[u8; 4],
    prefix: &[u8],
    payload: &[u8],
) -> ImgResult<()> {
    let total = prefix
        .len()
        .checked_add(payload.len())
        .ok_or_else(|| ImgError::overflow("png_chunk_len", None, None))?;
    if total > MAX_PNG_U31 as usize {
        return Err(ImgError::malformed_bounds(
            "PNG chunk payload exceeds 2^31 - 1 bytes",
            None,
            u64::from(MAX_PNG_U31),
            total as u64,
        ));
    }
    let len = total as u32;
    let mut crc = Crc32::new();
    crc.update(ctype);
    if !prefix.is_empty() {
        crc.update(prefix);
    }
    if !payload.is_empty() {
        crc.update(payload);
    }
    w.write_all(&len.to_be_bytes())?;
    w.write_all(ctype)?;
    if !prefix.is_empty() {
        w.write_all(prefix)?;
    }
    if !payload.is_empty() {
        w.write_all(payload)?;
    }
    w.write_all(&crc.finalize().to_be_bytes())?;
    Ok(())
}

pub(super) fn write_chunk<W: Write>(w: &mut W, ctype: &[u8; 4], payload: &[u8]) -> ImgResult<()> {
    write_chunk_parts(w, ctype, &[], payload)
}

/// Emit the PNG signature, `IHDR`, and optional `acTL`, `iCCP`, `cICP`, and `eXIf` chunks.
pub(super) fn write_png_header<W: Write>(w: &mut W, hdr: &PngEncodeHeader<'_>) -> ImgResult<()> {
    if hdr.width == 0 || hdr.height == 0 || hdr.width > MAX_PNG_U31 || hdr.height > MAX_PNG_U31 {
        return Err(ImgError::malformed(
            "PNG dimensions out of range (1..=2^31-1)",
            None,
        ));
    }
    w.write_all(&PNG_SIGNATURE)?;

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&hdr.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&hdr.height.to_be_bytes());
    ihdr[8] = hdr.bit_depth.bits();
    ihdr[9] = hdr.color_type.code();
    // ihdr[10..13] = [0 (deflate), 0 (adaptive filter method 0), 0 (non-interlaced)].
    write_chunk(w, b"IHDR", &ihdr)?;

    if let Some(ac) = hdr.animation {
        if ac.num_frames == 0 {
            return Err(ImgError::malformed(
                "APNG acTL num_frames must be >= 1",
                None,
            ));
        }
        let mut actl = [0u8; 8];
        actl[0..4].copy_from_slice(&ac.num_frames.to_be_bytes());
        actl[4..8].copy_from_slice(&ac.num_plays.to_be_bytes());
        write_chunk(w, b"acTL", &actl)?;
    }

    if let Some(icc) = hdr.icc_profile {
        let compressed = compress_zlib(icc, CompressionLevel::Default);
        write_chunk_parts(w, b"iCCP", b"ICC Profile\0\0", &compressed)?;
    }

    if let Some(cicp) = hdr.cicp {
        write_chunk(
            w,
            b"cICP",
            &[
                cicp.color_primaries,
                cicp.transfer_characteristics,
                cicp.matrix_coefficients,
                u8::from(cicp.full_range),
            ],
        )?;
    }

    if let Some(exif) = hdr.exif {
        write_chunk(w, b"eXIf", exif)?;
    }

    Ok(())
}

/// APNG `fcTL` chunk parameters for [`write_fctl_chunk`].
pub(super) struct FctlParams {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) x_offset: u32,
    pub(super) y_offset: u32,
    pub(super) delay_num: u16,
    pub(super) delay_den: u16,
    pub(super) disposal: FrameDisposal,
    pub(super) blend: FrameBlend,
}

pub(super) fn write_fctl_chunk<W: Write>(
    w: &mut W,
    seq: &mut u32,
    params: &FctlParams,
) -> ImgResult<()> {
    let mut buf = [0u8; 26];
    buf[0..4].copy_from_slice(&seq.to_be_bytes());
    *seq = seq
        .checked_add(1)
        .ok_or_else(|| ImgError::overflow("apng_encode_seq", None, None))?;
    buf[4..8].copy_from_slice(&params.width.to_be_bytes());
    buf[8..12].copy_from_slice(&params.height.to_be_bytes());
    buf[12..16].copy_from_slice(&params.x_offset.to_be_bytes());
    buf[16..20].copy_from_slice(&params.y_offset.to_be_bytes());
    buf[20..22].copy_from_slice(&params.delay_num.to_be_bytes());
    buf[22..24].copy_from_slice(&params.delay_den.to_be_bytes());
    buf[24] = match params.disposal {
        FrameDisposal::None => 0,
        FrameDisposal::Background => 1,
        FrameDisposal::Previous => 2,
    };
    buf[25] = match params.blend {
        FrameBlend::Source => 0,
        FrameBlend::Over => 1,
    };
    write_chunk(w, b"fcTL", &buf)
}

pub(super) fn write_iend<W: Write>(w: &mut W) -> ImgResult<()> {
    write_chunk(w, b"IEND", &[])
}

pub(super) enum FrameChunkMode {
    Idat,
    Fdat { seq: u32 },
}

fn emit_one_chunk<W: Write>(
    writer: &mut W,
    mode: &mut FrameChunkMode,
    wrote_chunk: &mut bool,
    piece: &[u8],
) -> ImgResult<()> {
    match mode {
        FrameChunkMode::Idat => write_chunk(writer, b"IDAT", piece)?,
        FrameChunkMode::Fdat { seq } => {
            let seq_bytes = seq.to_be_bytes();
            *seq = seq
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("apng_encode_seq", None, None))?;
            write_chunk_parts(writer, b"fdAT", &seq_bytes, piece)?;
        }
    }
    *wrote_chunk = true;
    Ok(())
}

fn emit_compressed_chunks<W: Write>(
    writer: &mut W,
    mode: &mut FrameChunkMode,
    wrote_chunk: &mut bool,
    chunk_limit: usize,
    bytes: &[u8],
    force_nonempty: bool,
) -> ImgResult<()> {
    if bytes.is_empty() {
        if force_nonempty && !*wrote_chunk {
            emit_one_chunk(writer, mode, wrote_chunk, &[])?;
        }
        return Ok(());
    }
    for piece in bytes.chunks(chunk_limit) {
        emit_one_chunk(writer, mode, wrote_chunk, piece)?;
    }
    Ok(())
}

/// Streaming row-by-row PNG/APNG frame encoder.
///
/// Filters each row incrementally (converting `U16` native-endian to big-endian per row with no
/// full-frame copy), feeds `libimg_io::deflate::Encoder`, and emits `IDAT`/`fdAT` chunks of at
/// most `chunk_limit` bytes. Never writes `IEND` in `Drop`; callers invoke [`Self::finish`] (or
/// [`Self::finish_frame`]) so every I/O error is surfaced explicitly.
pub(crate) struct PngStreamWriter<W: Write> {
    writer: W,
    encoder: Encoder,
    mode: FrameChunkMode,
    row_bytes: usize,
    bpp: usize,
    is_u16: bool,
    chunk_limit: usize,
    has_prev: bool,
    wrote_chunk: bool,
    prev_row: Vec<u8>,
    best_row: Vec<u8>,
    cand_row: Vec<u8>,
    be_row: Vec<u8>,
}

impl<W: Write> PngStreamWriter<W> {
    /// Write the PNG header chunks and initialize a streaming `IDAT` writer.
    pub(crate) fn new(
        mut writer: W,
        hdr: &PngEncodeHeader<'_>,
        chunk_limit: usize,
    ) -> ImgResult<Self> {
        write_png_header(&mut writer, hdr)?;
        let bpp = hdr.color_type.samples_per_pixel() * usize::from(hdr.bit_depth.bits() / 8);
        let row_bytes = (hdr.width as usize)
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("png_encode_row_bytes", None, None))?;
        Ok(Self::for_frame(
            writer,
            FrameChunkMode::Idat,
            row_bytes,
            bpp,
            hdr.bit_depth == PngBitDepth::Sixteen,
            chunk_limit,
        ))
    }

    pub(super) fn for_frame(
        writer: W,
        mode: FrameChunkMode,
        row_bytes: usize,
        bpp: usize,
        is_u16: bool,
        chunk_limit: usize,
    ) -> Self {
        let be_row = if is_u16 {
            vec![0u8; row_bytes]
        } else {
            Vec::new()
        };
        Self {
            writer,
            encoder: Encoder::new_zlib(CompressionLevel::Fast),
            mode,
            row_bytes,
            bpp,
            is_u16,
            chunk_limit: chunk_limit.clamp(1, (MAX_PNG_U31 - 4) as usize),
            has_prev: false,
            wrote_chunk: false,
            prev_row: vec![0u8; row_bytes],
            best_row: vec![0u8; row_bytes],
            cand_row: vec![0u8; row_bytes],
            be_row,
        }
    }

    /// Filter and compress one native-endian scanline of length `row_bytes`.
    pub(crate) fn write_row(&mut self, row_ne: &[u8]) -> ImgResult<()> {
        if row_ne.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "PNG encode row byte length mismatch",
                None,
                self.row_bytes as u64,
                row_ne.len() as u64,
            ));
        }
        let wire_row = if self.is_u16 {
            self.be_row.copy_from_slice(row_ne);
            swap_u16_be_ne(&mut self.be_row);
            self.be_row.as_slice()
        } else {
            row_ne
        };
        let prev = self.has_prev.then_some(self.prev_row.as_slice());
        let filter = filter_row_adaptive(
            wire_row,
            prev,
            self.bpp,
            &mut self.best_row,
            &mut self.cand_row,
        );
        self.encoder.write(&[filter]);
        if filter == 0 {
            self.encoder.write(wire_row);
        } else {
            self.encoder.write(&self.best_row);
        }
        if self.is_u16 {
            std::mem::swap(&mut self.prev_row, &mut self.be_row);
        } else {
            self.prev_row.copy_from_slice(row_ne);
        }
        self.has_prev = true;

        if self.encoder.output().len() >= self.chunk_limit {
            let chunk = self.encoder.take_output();
            emit_compressed_chunks(
                &mut self.writer,
                &mut self.mode,
                &mut self.wrote_chunk,
                self.chunk_limit,
                &chunk,
                false,
            )?;
        }
        Ok(())
    }

    /// Finalize the zlib stream and emit remaining `IDAT`/`fdAT` chunks without writing `IEND`.
    pub(super) fn finish_frame(self) -> ImgResult<(W, FrameChunkMode)> {
        let Self {
            mut writer,
            encoder,
            mut mode,
            chunk_limit,
            mut wrote_chunk,
            ..
        } = self;
        let tail = encoder.finish();
        emit_compressed_chunks(
            &mut writer,
            &mut mode,
            &mut wrote_chunk,
            chunk_limit,
            &tail,
            true,
        )?;
        Ok((writer, mode))
    }

    /// Finalize the `IDAT` stream, emit `IEND`, flush the underlying writer, and return it.
    pub(crate) fn finish(self) -> ImgResult<W> {
        let (mut writer, _) = self.finish_frame()?;
        write_iend(&mut writer)?;
        writer.flush()?;
        Ok(writer)
    }
}
