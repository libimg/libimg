//! Clean-room native-endian TIFF 6.0 (version `42`) single- and multi-page strip encoder.
//!
//! Writes native-endian byte order (`II` on little-endian hosts, `MM` on big-endian hosts),
//! matching [`crate::exif::parse_exif_for_tiff_encode`] and encoding interleaved `U8`/`U16`/`F32`
//! pixel buffers directly without an intermediate sample-slice copy.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::BTreeMap;

#[cfg(not(target_arch = "wasm32"))]
type IfdDir = BTreeMap<u16, EncodedEntry>;
#[cfg(target_arch = "wasm32")]
struct IfdDir(Vec<(u16, EncodedEntry)>);
#[cfg(target_arch = "wasm32")]
impl IfdDir {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn insert(&mut self, tag: u16, entry: EncodedEntry) {
        match self.0.binary_search_by_key(&tag, |&(k, _)| k) {
            Ok(i) => self.0[i].1 = entry,
            Err(i) => self.0.insert(i, (tag, entry)),
        }
    }
    fn iter(&self) -> impl Iterator<Item = (&u16, &EncodedEntry)> {
        self.0.iter().map(|(k, v)| (k, v))
    }
}
use std::io::{self, Seek, SeekFrom, Write};

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ImageSpec, ImgError, ImgResult, Orientation, SampleType,
};

use super::compress::{LZW_HASH_SLOTS, encode_deflate, encode_lzw_msb, encode_packbits};
use super::{
    EXTRA_SAMPLES_ASSOCIATED_ALPHA, EXTRA_SAMPLES_UNASSOCIATED_ALPHA, PHOTO_BLACK_IS_ZERO,
    PHOTO_CMYK, PHOTO_RGB, SAMPLE_FORMAT_IEEEFP, SAMPLE_FORMAT_UINT, TAG_BITS_PER_SAMPLE,
    TAG_COMPRESSION, TAG_EXIF_DIRECTORY, TAG_EXTRA_SAMPLES, TAG_GPS_DIRECTORY, TAG_ICC_PROFILE,
    TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_INK_SET, TAG_PAGE_NUMBER, TAG_PHOTOMETRIC,
    TAG_RESOLUTION_UNIT, TAG_ROWS_PER_STRIP, TAG_SAMPLE_FORMAT, TAG_SAMPLES_PER_PIXEL,
    TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TAG_X_RESOLUTION, TAG_XMP, TAG_Y_RESOLUTION,
    TIFF_DEFAULT_STRIP_TARGET_BYTES, TYPE_BYTE, TYPE_LONG, TYPE_RATIONAL, TYPE_SHORT,
    TiffCompression, TiffInkSet, tiff_type_unit_size,
};
use crate::exif::{RawTiffTag, TAG_ORIENTATION};

#[derive(Clone, Copy)]
struct EncodedEntry {
    field_type: u16,
    count: u32,
    raw: [u8; 4],
}

pub(super) struct TiffPageMeta<'a> {
    pub icc: Option<&'a [u8]>,
    pub xmp: Option<&'a [u8]>,
    pub ink_set: Option<TiffInkSet>,
    pub ppi: Option<u32>,
    pub alpha: Option<AlphaMode>,
    pub orientation: Option<Orientation>,
    pub page_number: Option<[u16; 2]>,
    pub ifd0_tags: &'a [RawTiffTag],
    pub exif_ifd_offset: Option<u32>,
    pub gps_ifd_offset: Option<u32>,
}

struct PageColorSpec {
    photometric: u16,
    bits_per_sample: u16,
    sample_format: u16,
    samples_per_pixel: u16,
}

fn resolve_encode_color(spec: &ImageSpec) -> ImgResult<PageColorSpec> {
    let (bits_per_sample, sample_format) = match (spec.format.sample_type, spec.format.bit_depth) {
        (SampleType::U8, BitDepth::B8) => (8, SAMPLE_FORMAT_UINT),
        (SampleType::U16, BitDepth::B16) => (16, SAMPLE_FORMAT_UINT),
        (SampleType::F32, BitDepth::B32) => (32, SAMPLE_FORMAT_IEEEFP),
        (st, bd) => {
            return Err(ImgError::unsupported(
                format!(
                    "TIFF encoder does not support {st:?} {bd:?}-bit {:?}",
                    spec.format.layout
                ),
                None,
            ));
        }
    };
    let (photometric, samples_per_pixel) = match spec.format.layout {
        ChannelLayout::Gray => (PHOTO_BLACK_IS_ZERO, 1),
        ChannelLayout::GrayAlpha => (PHOTO_BLACK_IS_ZERO, 2),
        ChannelLayout::Rgb => (PHOTO_RGB, 3),
        ChannelLayout::Rgba => (PHOTO_RGB, 4),
        ChannelLayout::Cmyk if sample_format == SAMPLE_FORMAT_UINT => (PHOTO_CMYK, 4),
        layout => {
            return Err(ImgError::unsupported(
                format!(
                    "TIFF encoder does not support {:?} {:?}-bit {layout:?}",
                    spec.format.sample_type, spec.format.bit_depth
                ),
                None,
            ));
        }
    };
    Ok(PageColorSpec {
        photometric,
        bits_per_sample,
        sample_format,
        samples_per_pixel,
    })
}

/// Sequential classic-TIFF writer emitting word-aligned values and sorted IFD entries.
pub(super) struct TiffWriter<W: Write + Seek> {
    out: W,
    end_pos: u64,
    prev_ifd_link_pos: u64,
    compression: TiffCompression,
    lzw_hash: Option<Vec<u32>>,
}

impl<W: Write + Seek> TiffWriter<W> {
    pub(super) fn new(mut out: W, compression: TiffCompression) -> ImgResult<Self> {
        let mut header = [0u8; 8];
        if cfg!(target_endian = "big") {
            header[..2].copy_from_slice(b"MM");
        } else {
            header[..2].copy_from_slice(b"II");
        }
        header[2..4].copy_from_slice(&42u16.to_ne_bytes());
        // Bytes 4..8 hold the first-IFD offset, patched when page 0's IFD is flushed.
        out.write_all(&header)?;
        Ok(Self {
            out,
            end_pos: 8,
            prev_ifd_link_pos: 4,
            compression,
            lzw_hash: None,
        })
    }

    fn align_even(&mut self) -> io::Result<u64> {
        if (self.end_pos & 1) != 0 {
            self.out.write_all(&[0u8])?;
            self.end_pos += 1;
        }
        Ok(self.end_pos)
    }

    fn write_entry_bytes(
        &mut self,
        dir: &mut IfdDir,
        tag: u16,
        field_type: u16,
        count: u32,
        bytes: &[u8],
    ) -> ImgResult<()> {
        let raw = if bytes.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..bytes.len()].copy_from_slice(bytes);
            inline
        } else {
            let off = self.align_even()?;
            let off_u32 = u32::try_from(off)
                .map_err(|_| ImgError::overflow("tiff_encode_offset_u32", Some(off), None))?;
            self.out.write_all(bytes)?;
            self.end_pos += bytes.len() as u64;
            off_u32.to_ne_bytes()
        };
        dir.insert(
            tag,
            EncodedEntry {
                field_type,
                count,
                raw,
            },
        );
        Ok(())
    }

    fn write_u16_slice(&mut self, dir: &mut IfdDir, tag: u16, vals: &[u16]) -> ImgResult<()> {
        let count = u32::try_from(vals.len())
            .map_err(|_| ImgError::overflow("tiff_tag_count_u32", Some(vals.len() as u64), None))?;
        let mut bytes = [0u8; 8];
        if vals.len() <= 4 {
            for (i, &v) in vals.iter().enumerate() {
                bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_ne_bytes());
            }
            return self.write_entry_bytes(dir, tag, TYPE_SHORT, count, &bytes[..vals.len() * 2]);
        }
        let mut buf = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            buf.extend_from_slice(&v.to_ne_bytes());
        }
        self.write_entry_bytes(dir, tag, TYPE_SHORT, count, &buf)
    }

    fn write_u32(&mut self, dir: &mut IfdDir, tag: u16, val: u32) -> ImgResult<()> {
        self.write_entry_bytes(dir, tag, TYPE_LONG, 1, &val.to_ne_bytes())
    }

    fn write_u32_slice(&mut self, dir: &mut IfdDir, tag: u16, vals: &[u32]) -> ImgResult<()> {
        let count = u32::try_from(vals.len())
            .map_err(|_| ImgError::overflow("tiff_tag_count_u32", Some(vals.len() as u64), None))?;
        if let [single] = vals {
            return self.write_u32(dir, tag, *single);
        }
        let off = self.align_even()?;
        let off_u32 = u32::try_from(off)
            .map_err(|_| ImgError::overflow("tiff_encode_offset_u32", Some(off), None))?;
        for &v in vals {
            self.out.write_all(&v.to_ne_bytes())?;
            self.end_pos += 4;
        }
        dir.insert(
            tag,
            EncodedEntry {
                field_type: TYPE_LONG,
                count,
                raw: off_u32.to_ne_bytes(),
            },
        );
        Ok(())
    }

    fn write_rational(&mut self, dir: &mut IfdDir, tag: u16, num: u32, den: u32) -> ImgResult<()> {
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&num.to_ne_bytes());
        bytes[4..].copy_from_slice(&den.to_ne_bytes());
        self.write_entry_bytes(dir, tag, TYPE_RATIONAL, 1, &bytes)
    }

    fn write_raw_tags(
        &mut self,
        dir: &mut IfdDir,
        tags: &[RawTiffTag],
        skip_orientation: bool,
    ) -> ImgResult<()> {
        for raw in tags {
            if skip_orientation && raw.tag == TAG_ORIENTATION {
                continue;
            }
            let Some(unit) = tiff_type_unit_size(raw.field_type) else {
                continue;
            };
            if !raw.bytes.len().is_multiple_of(unit) {
                continue;
            }
            let count = u32::try_from(raw.bytes.len() / unit).map_err(|_| {
                ImgError::overflow(
                    "tiff_raw_tag_count_u32",
                    Some((raw.bytes.len() / unit) as u64),
                    None,
                )
            })?;
            self.write_entry_bytes(dir, raw.tag, raw.field_type, count, &raw.bytes)?;
        }
        Ok(())
    }

    fn flush_directory(&mut self, dir: &IfdDir) -> ImgResult<(u32, u64)> {
        let entry_count = u16::try_from(dir.len()).map_err(|_| {
            ImgError::overflow("tiff_ifd_entry_count_u16", Some(dir.len() as u64), None)
        })?;
        let ifd_off = self.align_even()?;
        let ifd_off_u32 = u32::try_from(ifd_off)
            .map_err(|_| ImgError::overflow("tiff_encode_ifd_offset_u32", Some(ifd_off), None))?;

        self.out.write_all(&entry_count.to_ne_bytes())?;
        self.end_pos += 2;
        for (&tag, entry) in dir.iter() {
            let mut rec = [0u8; 12];
            rec[0..2].copy_from_slice(&tag.to_ne_bytes());
            rec[2..4].copy_from_slice(&entry.field_type.to_ne_bytes());
            rec[4..8].copy_from_slice(&entry.count.to_ne_bytes());
            rec[8..12].copy_from_slice(&entry.raw);
            self.out.write_all(&rec)?;
            self.end_pos += 12;
        }
        let next_link_pos = self.end_pos;
        self.out.write_all(&0u32.to_ne_bytes())?;
        self.end_pos += 4;
        Ok((ifd_off_u32, next_link_pos))
    }

    /// Write an unchained EXIF or GPS sub-IFD and return its file offset (or `None` if empty).
    pub(super) fn write_extra_ifd(&mut self, tags: &[RawTiffTag]) -> ImgResult<Option<u32>> {
        if tags.is_empty() {
            return Ok(None);
        }
        let mut dir = IfdDir::new();
        self.write_raw_tags(&mut dir, tags, false)?;
        let (off, _) = self.flush_directory(&dir)?;
        Ok(Some(off))
    }

    /// Encode and chain one image page into the TIFF container.
    pub(super) fn write_page<const FULL: bool>(
        &mut self,
        spec: &ImageSpec,
        data: &[u8],
        meta: &TiffPageMeta<'_>,
    ) -> ImgResult<()> {
        let color = resolve_encode_color(spec)?;
        let spp = usize::from(color.samples_per_pixel);
        let sample_bytes = usize::from(color.bits_per_sample) / 8;
        let row_bytes = (spec.width as usize) * spp * sample_bytes;
        let rows_per_strip_u64 = match self.compression {
            TiffCompression::PackBits => 1,
            TiffCompression::Uncompressed | TiffCompression::Lzw | TiffCompression::Deflate => {
                TIFF_DEFAULT_STRIP_TARGET_BYTES.div_ceil(row_bytes as u64)
            }
        };
        let rows_per_strip = rows_per_strip_u64.min(u64::from(u32::MAX)) as u32;
        let strip_count = spec.height.div_ceil(rows_per_strip) as usize;

        let mut dir = IfdDir::new();
        let bps_arr = [color.bits_per_sample; 4];
        let sf_arr = [color.sample_format; 4];
        self.write_u32(&mut dir, TAG_IMAGE_WIDTH, spec.width)?;
        self.write_u32(&mut dir, TAG_IMAGE_LENGTH, spec.height)?;
        self.write_u16_slice(&mut dir, TAG_COMPRESSION, &[self.compression.tag_value()])?;
        self.write_u16_slice(&mut dir, TAG_BITS_PER_SAMPLE, &bps_arr[..spp])?;
        self.write_u16_slice(&mut dir, TAG_PHOTOMETRIC, &[color.photometric])?;
        self.write_u32(&mut dir, TAG_ROWS_PER_STRIP, rows_per_strip)?;
        self.write_u16_slice(&mut dir, TAG_SAMPLES_PER_PIXEL, &[color.samples_per_pixel])?;
        self.write_u16_slice(&mut dir, TAG_SAMPLE_FORMAT, &sf_arr[..spp])?;
        if let Some(ppi) = meta.ppi {
            self.write_rational(&mut dir, TAG_X_RESOLUTION, ppi, 1)?;
            self.write_rational(&mut dir, TAG_Y_RESOLUTION, ppi, 1)?;
            self.write_u16_slice(&mut dir, TAG_RESOLUTION_UNIT, &[2])?;
        } else {
            self.write_rational(&mut dir, TAG_X_RESOLUTION, 1, 1)?;
            self.write_rational(&mut dir, TAG_Y_RESOLUTION, 1, 1)?;
            self.write_u16_slice(&mut dir, TAG_RESOLUTION_UNIT, &[1])?;
        }
        if color.photometric == PHOTO_CMYK
            && let Some(ink_set) = meta.ink_set
        {
            self.write_u16_slice(&mut dir, TAG_INK_SET, &[ink_set.tag_value()])?;
        }

        if let Some(alpha_mode) = meta.alpha {
            let extra = match alpha_mode {
                AlphaMode::Premultiplied => EXTRA_SAMPLES_ASSOCIATED_ALPHA,
                AlphaMode::Straight | AlphaMode::Opaque => EXTRA_SAMPLES_UNASSOCIATED_ALPHA,
            };
            self.write_u16_slice(&mut dir, TAG_EXTRA_SAMPLES, &[extra])?;
        }
        if let Some(icc_bytes) = meta.icc {
            let count = u32::try_from(icc_bytes.len()).map_err(|_| {
                ImgError::overflow("tiff_icc_len_u32", Some(icc_bytes.len() as u64), None)
            })?;
            self.write_entry_bytes(&mut dir, TAG_ICC_PROFILE, TYPE_BYTE, count, icc_bytes)?;
        }
        if let Some(xmp_bytes) = meta.xmp {
            let count = u32::try_from(xmp_bytes.len()).map_err(|_| {
                ImgError::overflow("tiff_xmp_len_u32", Some(xmp_bytes.len() as u64), None)
            })?;
            self.write_entry_bytes(&mut dir, TAG_XMP, TYPE_BYTE, count, xmp_bytes)?;
        }
        self.write_raw_tags(&mut dir, meta.ifd0_tags, meta.orientation.is_some())?;
        if let Some(orientation) = meta.orientation {
            self.write_u16_slice(&mut dir, TAG_ORIENTATION, &[orientation.to_exif()])?;
        }
        if let Some(page_number) = meta.page_number {
            self.write_u16_slice(&mut dir, TAG_PAGE_NUMBER, &page_number)?;
        }
        if let Some(off) = meta.exif_ifd_offset {
            self.write_u32(&mut dir, TAG_EXIF_DIRECTORY, off)?;
        }
        if let Some(off) = meta.gps_ifd_offset {
            self.write_u32(&mut dir, TAG_GPS_DIRECTORY, off)?;
        }

        let mut strip_offsets = Vec::with_capacity(strip_count);
        let mut strip_byte_counts = Vec::with_capacity(strip_count);
        let strip_stride = (rows_per_strip as usize)
            .min(spec.height as usize)
            .saturating_mul(row_bytes);

        for strip in data.chunks(strip_stride) {
            let off = self.align_even()?;
            let off_u32 = u32::try_from(off)
                .map_err(|_| ImgError::overflow("tiff_encode_strip_offset_u32", Some(off), None))?;
            let written = match self.compression {
                TiffCompression::Uncompressed => {
                    self.out.write_all(strip)?;
                    strip.len() as u64
                }
                TiffCompression::Lzw if FULL => {
                    let hash = self
                        .lzw_hash
                        .get_or_insert_with(|| vec![0u32; LZW_HASH_SLOTS]);
                    encode_lzw_msb(strip, hash, &mut self.out)?
                }
                TiffCompression::Deflate if FULL => encode_deflate(strip, &mut self.out)?,
                TiffCompression::PackBits if FULL => encode_packbits(strip, &mut self.out)?,
                _ => {
                    return Err(ImgError::unsupported(
                        "default TIFF encode path only supports uncompressed strips",
                        None,
                    ));
                }
            };
            self.end_pos += written;
            let bc_u32 = u32::try_from(written).map_err(|_| {
                ImgError::overflow("tiff_encode_strip_len_u32", Some(written), None)
            })?;
            strip_offsets.push(off_u32);
            strip_byte_counts.push(bc_u32);
        }

        self.write_u32_slice(&mut dir, TAG_STRIP_OFFSETS, &strip_offsets)?;
        self.write_u32_slice(&mut dir, TAG_STRIP_BYTE_COUNTS, &strip_byte_counts)?;

        let (ifd_off, next_link_pos) = self.flush_directory(&dir)?;
        self.out.seek(SeekFrom::Start(self.prev_ifd_link_pos))?;
        self.out.write_all(&ifd_off.to_ne_bytes())?;
        self.out.seek(SeekFrom::Start(self.end_pos))?;
        self.prev_ifd_link_pos = next_link_pos;
        Ok(())
    }
}
