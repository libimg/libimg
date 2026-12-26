//! Clean-room Adobe Photoshop `PSD` (v1) and `PSB` (v2) flattened composite decoder.
//!
//! Decodes the merged `Image Data` section of `8BPS` files without unpacking layer trees:
//! - Versions: PSD v1 (32-bit layer length, 16-bit RLE row counts, max 30,000 px) and
//!   PSB v2 (64-bit layer length, 32-bit RLE row counts, max 300,000 px).
//! - Color modes: Grayscale (`Gray` / `GrayAlpha`), RGB (`Rgb` / `Rgba`), and inverted
//!   CMYK (converted to `Rgb` / `Rgba`). Extra spot/alpha channels beyond the first alpha
//!   channel are still bounds-checked and decompressed, then discarded.
//! - Sample depths: 8-bit (`U8`), 16-bit (`U16`), and 32-bit IEEE-754 float (`F32`).
//!   1-bit and unsupported color modes return `ImgError::UnsupportedFeature`.
//! - Compression: Raw (`0`), PackBits RLE (`1`), ZIP without prediction (`2`), and ZIP
//!   with horizontal prediction (`3`) via a bounded sliding-window `libimg_io::deflate` reader.
//! - Metadata: extracts embedded ICC profile (`8BIM` `1039`) and EXIF (`8BIM` `1058`,
//!   falling back to `1059`) under `ResourceBudget`.

use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};

use crate::exif::copy_exif_bounded;
use crate::preflight::{
    self, PSD_ZIP_WINDOW_BYTES, PsdColorMode, PsdCompression, PsdHeader, parse_psd_header,
};
use crate::{ContainerKind, DecodedImage};

/// Bounded sliding-window zlib reader backed by [`libimg_io::deflate::Decompressor`].
///
/// Retains the trailing 32 KiB DEFLATE history window whenever `buf` slides so
/// DEFLATE back-references remain valid while capping live scratch at `<= 64 KiB`
/// and rejecting streams whose decompressed length differs from `expected_total`.
struct PsdZipReader<'a> {
    input: &'a [u8],
    in_pos: usize,
    base_offset: u64,
    dec: libimg_io::deflate::Decompressor,
    buf: Vec<u8>,
    consumed: usize,
    filled: usize,
    total_produced: u64,
    expected_total: u64,
}

impl<'a> PsdZipReader<'a> {
    fn new(input: &'a [u8], base_offset: u64, expected_total: u64, buf_cap: usize) -> Self {
        Self {
            input,
            in_pos: 0,
            base_offset,
            dec: libimg_io::deflate::Decompressor::new_zlib(),
            buf: vec![0u8; buf_cap],
            consumed: 0,
            filled: 0,
            total_produced: 0,
            expected_total,
        }
    }

    fn refill(&mut self) -> ImgResult<usize> {
        debug_assert_eq!(self.consumed, self.filled);
        if self.dec.is_done() {
            return Ok(0);
        }
        if self.filled == self.buf.len() {
            if self.buf.len() > PSD_ZIP_WINDOW_BYTES {
                let drop = self.filled - PSD_ZIP_WINDOW_BYTES;
                self.buf.copy_within(drop..self.filled, 0);
                self.filled = PSD_ZIP_WINDOW_BYTES;
                self.consumed = PSD_ZIP_WINDOW_BYTES;
            } else {
                return Err(ImgError::malformed_bounds(
                    "PSD ZIP stream exceeds expected decompressed size",
                    Some(self.base_offset),
                    self.expected_total,
                    self.total_produced.saturating_add(1),
                ));
            }
        }
        let (read_in, produced) = self
            .dec
            .read(&self.input[self.in_pos..], &mut self.buf, self.filled, true)
            .map_err(|err| {
                ImgError::malformed(
                    format!("invalid PSD ZIP stream: {err}"),
                    Some(self.base_offset + self.in_pos as u64),
                )
            })?;
        self.in_pos += read_in;
        self.filled += produced;
        self.total_produced = self
            .total_produced
            .checked_add(produced as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "psd_zip_produced",
                    Some(self.total_produced),
                    Some(produced as u64),
                )
            })?;
        if self.total_produced > self.expected_total {
            return Err(ImgError::malformed_bounds(
                "PSD ZIP stream exceeds expected decompressed size",
                Some(self.base_offset),
                self.expected_total,
                self.total_produced,
            ));
        }
        if read_in == 0 && produced == 0 && !self.dec.is_done() {
            return Err(ImgError::malformed(
                "truncated PSD ZIP stream",
                Some(self.base_offset + self.in_pos as u64),
            ));
        }
        Ok(produced)
    }

    fn read_exact(&mut self, mut dst: &mut [u8]) -> ImgResult<()> {
        while !dst.is_empty() {
            while self.consumed == self.filled {
                if self.refill()? == 0 && self.dec.is_done() {
                    return Err(ImgError::malformed_bounds(
                        "truncated PSD ZIP decompressed payload",
                        Some(self.base_offset),
                        self.expected_total,
                        self.total_produced,
                    ));
                }
            }
            let avail = &self.buf[self.consumed..self.filled];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.consumed += n;
            dst = &mut dst[n..];
        }
        Ok(())
    }

    fn finish(&mut self, budget: &ResourceBudget) -> ImgResult<()> {
        if self.consumed != self.filled || self.total_produced != self.expected_total {
            return Err(ImgError::malformed_bounds(
                "PSD ZIP decompressed length mismatch",
                Some(self.base_offset),
                self.expected_total,
                self.total_produced,
            ));
        }
        while !self.dec.is_done() {
            let produced = self.refill()?;
            if produced > 0 {
                return Err(ImgError::malformed_bounds(
                    "PSD ZIP stream exceeds expected decompressed size",
                    Some(self.base_offset),
                    self.expected_total,
                    self.total_produced,
                ));
            }
        }
        // Re-check ratio against actual consumed zlib bytes so trailing padding cannot
        // disguise a high-ratio compressed stream.
        if self.expected_total > 64 * 1024 {
            budget.check_decompressed_ratio(self.in_pos.max(1) as u64, self.expected_total)?;
        }
        Ok(())
    }
}

/// Decode a single PackBits RLE scanline, requiring exact output length `dst.len()`.
fn decode_packbits_row(src: &[u8], dst: &mut [u8], offset: u64) -> ImgResult<()> {
    let mut i = 0usize;
    let mut o = 0usize;
    while i < src.len() {
        let code = src[i] as i8;
        i += 1;
        if code >= 0 {
            let count = (code as usize) + 1;
            if src.len() - i < count {
                return Err(ImgError::malformed_bounds(
                    "truncated PSD PackBits literal run",
                    Some(offset + i as u64),
                    count as u64,
                    (src.len() - i) as u64,
                ));
            }
            if dst.len() - o < count {
                return Err(ImgError::malformed_bounds(
                    "PSD PackBits scanline overflow",
                    Some(offset + i as u64),
                    dst.len() as u64,
                    (o + count) as u64,
                ));
            }
            dst[o..o + count].copy_from_slice(&src[i..i + count]);
            i += count;
            o += count;
        } else if code != -128 {
            let count = (1 - i16::from(code)) as usize;
            if i >= src.len() {
                return Err(ImgError::malformed_bounds(
                    "truncated PSD PackBits repeat run",
                    Some(offset + i as u64),
                    1,
                    0,
                ));
            }
            if dst.len() - o < count {
                return Err(ImgError::malformed_bounds(
                    "PSD PackBits scanline overflow",
                    Some(offset + i as u64),
                    dst.len() as u64,
                    (o + count) as u64,
                ));
            }
            dst[o..o + count].fill(src[i]);
            i += 1;
            o += count;
        }
        // code == -128 (0x80) is a PackBits no-op.
    }
    if o != dst.len() {
        return Err(ImgError::malformed_bounds(
            "short PSD PackBits scanline",
            Some(offset),
            dst.len() as u64,
            o as u64,
        ));
    }
    Ok(())
}

/// Undo PSD horizontal delta prediction in place on one scanline.
///
/// For 32-bit float rows, Adobe PSD stores byte-shuffled planes (MSB plane first)
/// followed by byte-wise horizontal differencing; [`write_plane_row`] unshuffles the
/// four byte planes directly into the output buffer without an extra allocation.
fn unpredict_row(row: &mut [u8], depth: u16) {
    match depth {
        8 | 32 => {
            let mut acc = 0u8;
            for b in row.iter_mut() {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        16 => {
            let mut acc = 0u16;
            for pair in row.as_chunks_mut::<2>().0 {
                acc = acc.wrapping_add(u16::from_be_bytes(*pair));
                *pair = acc.to_be_bytes();
            }
        }
        _ => unreachable!("validated PSD bit depth"),
    }
}

#[inline]
fn sanitize_unit_f32(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

#[inline]
fn read_f32_be(row: &[u8], width: usize, x: usize, byte_shuffled: bool) -> [u8; 4] {
    if byte_shuffled {
        [
            row[x],
            row[width + x],
            row[2 * width + x],
            row[3 * width + x],
        ]
    } else {
        let off = x * 4;
        [row[off], row[off + 1], row[off + 2], row[off + 3]]
    }
}

#[derive(Clone, Copy)]
struct PlaneTarget {
    width: usize,
    depth: u16,
    color_mode: PsdColorMode,
    out_ch: usize,
    byte_shuffled_f32: bool,
}

/// Scatter one decoded big-endian channel scanline into interleaved native-endian `out_row`.
///
/// PSD stores CMYK channels inverted (`1 - ink`, i.e. `255` = no ink, `0` = full ink), so
/// channels `0..3` are written directly into R/G/B and channel `3` (`1 - K`) multiplies
/// them in place to yield `(1 - C)(1 - K)`, `(1 - M)(1 - K)`, `(1 - Y)(1 - K)`.
fn write_plane_row(target: PlaneTarget, ch: u16, row: &[u8], out_row: &mut [u8]) {
    let w = target.width;
    let out_ch = target.out_ch;

    if target.color_mode == PsdColorMode::Cmyk && ch == 3 {
        match target.depth {
            8 => {
                for (x, &k_raw) in row[..w].iter().enumerate() {
                    let k = u16::from(k_raw);
                    let base = x * out_ch;
                    for c in &mut out_row[base..base + 3] {
                        *c = ((u16::from(*c) * k + 127) / 255) as u8;
                    }
                }
            }
            16 => {
                for (x, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                    let k = u32::from(u16::from_be_bytes(*pair));
                    let base = x * out_ch * 2;
                    for c in 0..3 {
                        let off = base + c * 2;
                        let v = u32::from(u16::from_ne_bytes([out_row[off], out_row[off + 1]]));
                        let rgb = ((v * k + 32_767) / 65_535) as u16;
                        out_row[off..off + 2].copy_from_slice(&rgb.to_ne_bytes());
                    }
                }
            }
            32 => {
                for x in 0..w {
                    let k = sanitize_unit_f32(f32::from_be_bytes(read_f32_be(
                        row,
                        w,
                        x,
                        target.byte_shuffled_f32,
                    )));
                    let base = x * out_ch * 4;
                    for c in 0..3 {
                        let off = base + c * 4;
                        let v = sanitize_unit_f32(f32::from_ne_bytes([
                            out_row[off],
                            out_row[off + 1],
                            out_row[off + 2],
                            out_row[off + 3],
                        ]));
                        out_row[off..off + 4].copy_from_slice(&(v * k).to_ne_bytes());
                    }
                }
            }
            _ => unreachable!("validated PSD bit depth"),
        }
        return;
    }

    let dst_ch = match (target.color_mode, ch) {
        (PsdColorMode::Grayscale, 0 | 1) => ch as usize,
        (PsdColorMode::Rgb, 0..=3) => ch as usize,
        (PsdColorMode::Cmyk, 0..=2) => ch as usize,
        (PsdColorMode::Cmyk, 4) => 3,
        _ => return, // Extra/spot channel: validated above, discarded.
    };

    match target.depth {
        8 => {
            for (x, &v) in row[..w].iter().enumerate() {
                out_row[x * out_ch + dst_ch] = v;
            }
        }
        16 => {
            for (x, pair) in row.as_chunks::<2>().0.iter().enumerate() {
                let off = (x * out_ch + dst_ch) * 2;
                let v = u16::from_be_bytes(*pair);
                out_row[off..off + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
        32 => {
            for x in 0..w {
                let off = (x * out_ch + dst_ch) * 4;
                let bits = u32::from_be_bytes(read_f32_be(row, w, x, target.byte_shuffled_f32));
                out_row[off..off + 4].copy_from_slice(&bits.to_ne_bytes());
            }
        }
        _ => unreachable!("validated PSD bit depth"),
    }
}

fn psd_pixel_format(hdr: &PsdHeader) -> ImgResult<PixelFormat> {
    let layout = match (hdr.color_mode, hdr.has_alpha) {
        (PsdColorMode::Grayscale, false) => ChannelLayout::Gray,
        (PsdColorMode::Grayscale, true) => ChannelLayout::GrayAlpha,
        (PsdColorMode::Rgb | PsdColorMode::Cmyk, false) => ChannelLayout::Rgb,
        (PsdColorMode::Rgb | PsdColorMode::Cmyk, true) => ChannelLayout::Rgba,
    };
    let (sample_type, bit_depth) = match hdr.depth {
        8 => (SampleType::U8, BitDepth::B8),
        16 => (SampleType::U16, BitDepth::B16),
        32 => (SampleType::F32, BitDepth::B32),
        _ => unreachable!("validated PSD bit depth"),
    };
    PixelFormat::new(layout, sample_type, bit_depth, false)
}

/// Decode the flattened composite image of a PSD (v1) or PSB (v2) file under [`ResourceBudget`].
pub fn decode_psd(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_psd_preflighted(src, budget, &report)
}

pub(crate) fn decode_psd_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Psd {
        return Err(ImgError::malformed(
            format!("expected PSD/PSB container, got {:?}", report.container),
            Some(0),
        ));
    }
    let hdr = parse_psd_header(src, true, budget)?
        .ok_or_else(|| ImgError::malformed("truncated PSD header", Some(0)))?;
    let img = hdr
        .image_data
        .ok_or_else(|| ImgError::malformed("truncated PSD image data", Some(src.len() as u64)))?;

    let format = psd_pixel_format(&hdr)?;
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    let alpha = if hdr.has_alpha {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    let mut color = if hdr.depth == 32 {
        ColorInfo {
            primaries: Primaries::Srgb,
            transfer: TransferFn::Linear,
            alpha,
            cicp: None,
            icc_profile: None,
        }
    } else {
        let mut c = ColorInfo::srgb();
        c.alpha = alpha;
        c
    };

    budget.check_spec(&spec)?;
    budget.check_alloc_bytes(hdr.estimated_live_bytes)?;

    let mut icc_len = 0u64;
    if let Some((off, len)) = hdr.icc_range {
        let icc = &src[off..off + len];
        icc_len = len as u64;
        budget.check_metadata_bytes(icc_len)?;
        budget.check_alloc_bytes(icc_len)?;
        color.icc_profile = Some(Arc::from(icc));
    }
    spec.color = color;

    if let Some((off, len)) = hdr.exif_range {
        let (orientation, exif) = copy_exif_bounded(&src[off..off + len], icc_len, budget)?;
        spec.orientation = orientation;
        spec.exif = exif;
    }

    let out_bytes = spec.buffer_bytes()?;
    let out_row_bytes = spec.row_bytes()?;
    let mut out = vec![0u8; out_bytes];

    let h = hdr.height as usize;
    let row_bytes = img.row_bytes;
    let target = PlaneTarget {
        width: hdr.width as usize,
        depth: hdr.depth,
        color_mode: hdr.color_mode,
        out_ch: format.layout.channel_count() as usize,
        byte_shuffled_f32: img.compression == PsdCompression::ZipPred && hdr.depth == 32,
    };

    match img.compression {
        PsdCompression::Raw => {
            let mut cursor = img.data_offset;
            for ch in 0..hdr.channels {
                for y in 0..h {
                    let row = &src[cursor..cursor + row_bytes];
                    cursor += row_bytes;
                    let out_row = &mut out[y * out_row_bytes..(y + 1) * out_row_bytes];
                    write_plane_row(target, ch, row, out_row);
                }
            }
        }
        PsdCompression::Rle => {
            let table = &src[img.data_offset..img.data_offset + img.rle_table_bytes];
            let mut cursor = img.data_offset + img.rle_table_bytes;
            let mut row_buf = vec![0u8; row_bytes];
            let mut row_idx = 0usize;
            for ch in 0..hdr.channels {
                for y in 0..h {
                    let count = if hdr.is_psb {
                        let t = row_idx * 4;
                        u32::from_be_bytes([table[t], table[t + 1], table[t + 2], table[t + 3]])
                            as usize
                    } else {
                        let t = row_idx * 2;
                        u16::from_be_bytes([table[t], table[t + 1]]) as usize
                    };
                    row_idx += 1;
                    let packed = &src[cursor..cursor + count];
                    decode_packbits_row(packed, &mut row_buf, cursor as u64)?;
                    cursor += count;
                    let out_row = &mut out[y * out_row_bytes..(y + 1) * out_row_bytes];
                    write_plane_row(target, ch, &row_buf, out_row);
                }
            }
        }
        PsdCompression::Zip | PsdCompression::ZipPred => {
            let predicted = img.compression == PsdCompression::ZipPred;
            let mut reader = PsdZipReader::new(
                &src[img.data_offset..],
                img.data_offset as u64,
                img.raw_total_bytes,
                img.zip_buf_cap,
            );
            let mut row_buf = vec![0u8; row_bytes];
            for ch in 0..hdr.channels {
                for y in 0..h {
                    reader.read_exact(&mut row_buf)?;
                    if predicted {
                        unpredict_row(&mut row_buf, hdr.depth);
                    }
                    let out_row = &mut out[y * out_row_bytes..(y + 1) * out_row_bytes];
                    write_plane_row(target, ch, &row_buf, out_row);
                }
            }
            reader.finish(budget)?;
        }
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierCMinusMultiPass,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: format.bit_depth.bits(),
        min_working_set_bytes: hdr.estimated_live_bytes,
        ..DecodeCapabilities::default()
    };
    DecodedImage::new(spec, capabilities, out)
}
