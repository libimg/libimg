//! Clean-room TIFF 6.0 (version `42`) and BigTIFF (version `43`) reader and page decoder
//! supporting little-endian (`II`) and big-endian (`MM`) byte orders, strips and tiles,
//! `PlanarConfiguration` 1 & 2, and lazy single-pass tag reads for bounded streaming.

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, ImageSpec, ImgError, ImgResult,
    Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};
use libimg_io::CycleGuard;

use super::compress::{
    ChunkLayout, DecodeCompression, TiffPredictor, decompress_chunk, invert_white_is_zero,
    unpredict_and_fix_endian,
};
use super::{
    EXTRA_SAMPLES_ASSOCIATED_ALPHA, EXTRA_SAMPLES_UNASSOCIATED_ALPHA, PHOTO_BLACK_IS_ZERO,
    PHOTO_CMYK, PHOTO_RGB, PHOTO_WHITE_IS_ZERO, SAMPLE_FORMAT_IEEEFP, SAMPLE_FORMAT_UINT,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_EXTRA_SAMPLES, TAG_ICC_PROFILE, TAG_IMAGE_LENGTH,
    TAG_IMAGE_WIDTH, TAG_PHOTOMETRIC, TAG_PLANAR_CONFIG, TAG_PREDICTOR, TAG_ROWS_PER_STRIP,
    TAG_SAMPLE_FORMAT, TAG_SAMPLES_PER_PIXEL, TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS,
    TAG_TILE_BYTE_COUNTS, TAG_TILE_LENGTH, TAG_TILE_OFFSETS, TAG_TILE_WIDTH, TYPE_BYTE, TYPE_IFD,
    TYPE_IFD8, TYPE_LONG, TYPE_LONG8, TYPE_SHORT, TYPE_UNDEFINED, tiff_type_unit_size,
};

const IFD_STACK_BUF_BYTES: usize = 1024;
const IFD_HEAP_BUDGET_FLOOR: u64 = 4096;

/// Raw, un-dereferenced TIFF/BigTIFF IFD directory entry.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IfdEntry {
    pub tag: u16,
    pub field_type: u16,
    pub count: u64,
    pub raw: [u8; 8],
}

/// Strip or tile partitioning geometry for a single TIFF page (per plane).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TiffChunkKind {
    Strip {
        rows_per_strip: u32,
        strips_per_plane: u32,
    },
    Tile {
        tile_width: u32,
        tile_height: u32,
        cols: u32,
        rows: u32,
        tiles_per_plane: u32,
    },
}

/// Validated metadata for the current TIFF IFD page (before loading strip/tile offset arrays).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TiffPageInfo {
    pub width: u32,
    pub height: u32,
    pub bits_per_sample: u16,
    pub samples_per_pixel: u16,
    pub compression_tag: u32,
    pub predictor_tag: u16,
    pub planar_config_tag: Option<u16>,
    pub is_l1: bool,
    pub is_cmyk: bool,
    pub white_is_zero: bool,
    pub chunk_kind: TiffChunkKind,
}

/// Loaded strip/tile offset and byte-count arrays plus validated compression & predictor.
pub(crate) struct TiffChunkTable {
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
    compression: DecodeCompression,
    predictor: TiffPredictor,
}

/// Lazy, cycle-guarded TIFF / BigTIFF container reader over `R: Read + Seek`.
///
/// Never issues `SeekFrom::End`, never eagerly dereferences ancillary out-of-line tags, and
/// tracks the current stream position to skip redundant seeks.
pub(crate) struct TiffReader<R: Read + Seek> {
    reader: R,
    cur_pos: u64,
    big_endian: bool,
    is_bigtiff: bool,
    entries: Vec<IfdEntry>,
    next_ifd: u64,
    guard: CycleGuard,
    total_entries: u32,
}

impl<R: Read + Seek> TiffReader<R> {
    /// Parse the TIFF/BigTIFF header and load IFD0's raw directory entries without reading any
    /// out-of-line tag payloads.
    pub(crate) fn open(reader: R, budget: &ResourceBudget) -> ImgResult<Self> {
        let mut this = Self {
            reader,
            cur_pos: 0,
            big_endian: false,
            is_bigtiff: false,
            entries: Vec::new(),
            next_ifd: 0,
            guard: CycleGuard::from_budget(budget),
            total_entries: 0,
        };

        let mut head = [0u8; 8];
        this.read_at(0, &mut head)?;
        let big_endian = match &head[..2] {
            b"II" => false,
            b"MM" => true,
            _ => return Err(ImgError::malformed("invalid TIFF byte order", Some(0))),
        };
        let version = decode_u16(&head[2..4], big_endian);
        let (is_bigtiff, first_ifd) = match version {
            42 => (false, u64::from(decode_u32(&head[4..8], big_endian))),
            43 => {
                let offset_size = decode_u16(&head[4..6], big_endian);
                let reserved = decode_u16(&head[6..8], big_endian);
                if offset_size != 8 || reserved != 0 {
                    return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
                }
                let mut off_buf = [0u8; 8];
                this.read_at(8, &mut off_buf)?;
                (true, decode_u64(&off_buf, big_endian))
            }
            other => {
                return Err(ImgError::malformed(
                    format!("unsupported TIFF version {other}"),
                    Some(2),
                ));
            }
        };
        this.big_endian = big_endian;
        this.is_bigtiff = is_bigtiff;

        if first_ifd == 0 {
            return Err(ImgError::malformed(
                "TIFF has null root IFD offset",
                Some(4),
            ));
        }
        this.load_ifd(first_ifd, budget)?;
        Ok(this)
    }

    #[inline]
    pub(crate) fn entries(&self) -> &[IfdEntry] {
        &self.entries
    }

    #[inline]
    pub(crate) fn is_bigtiff(&self) -> bool {
        self.is_bigtiff
    }

    #[inline]
    pub(crate) fn big_endian(&self) -> bool {
        self.big_endian
    }

    #[inline]
    pub(crate) fn more_images(&self) -> bool {
        self.next_ifd != 0
    }

    #[inline]
    fn header_len(&self) -> u64 {
        if self.is_bigtiff { 16 } else { 8 }
    }

    #[inline]
    fn inline_cap(&self) -> u64 {
        if self.is_bigtiff { 8 } else { 4 }
    }

    /// Advance to the next chained IFD, rejecting cycles and enforcing `max_ifd_entries`.
    pub(crate) fn next_image(&mut self, budget: &ResourceBudget) -> ImgResult<()> {
        let next = self.next_ifd;
        if next == 0 {
            return Err(ImgError::malformed("TIFF has no subsequent IFD", None));
        }
        self.load_ifd(next, budget)
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> ImgResult<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.cur_pos != offset {
            if let Err(err) = self.reader.seek(SeekFrom::Start(offset)) {
                self.cur_pos = u64::MAX;
                return Err(err.into());
            }
            self.cur_pos = offset;
        }
        if let Err(err) = self.reader.read_exact(buf) {
            self.cur_pos = u64::MAX;
            return Err(err.into());
        }
        self.cur_pos = self.cur_pos.saturating_add(buf.len() as u64);
        Ok(())
    }

    fn load_ifd(&mut self, offset: u64, budget: &ResourceBudget) -> ImgResult<()> {
        let hdr_len = self.header_len();
        if offset < hdr_len {
            return Err(ImgError::malformed_bounds(
                "TIFF IFD offset overlaps header",
                Some(offset),
                hdr_len,
                offset,
            ));
        }
        self.guard.visit_offset(offset)?;

        let (entry_count, count_width) = if self.is_bigtiff {
            let mut buf = [0u8; 8];
            self.read_at(offset, &mut buf)?;
            let raw = decode_u64(&buf, self.big_endian);
            let cnt = u32::try_from(raw).map_err(|_| {
                ImgError::budget_exceeded_at(
                    BudgetKind::IfdEntries,
                    u64::from(budget.max_ifd_entries),
                    raw,
                    offset,
                    "BigTIFF IFD entry count overflow",
                )
            })?;
            (cnt, 8u64)
        } else {
            let mut buf = [0u8; 2];
            self.read_at(offset, &mut buf)?;
            (u32::from(decode_u16(&buf, self.big_endian)), 2u64)
        };

        let new_total = self.total_entries.checked_add(entry_count).ok_or_else(|| {
            ImgError::overflow(
                "tiff_total_ifd_entries",
                Some(u64::from(self.total_entries)),
                Some(u64::from(entry_count)),
            )
        })?;
        budget.check_ifd_entries(new_total)?;
        self.total_entries = new_total;

        let entry_wire = if self.is_bigtiff { 20usize } else { 12usize };
        let next_wire = if self.is_bigtiff { 8usize } else { 4usize };
        let table_bytes_u64 = u64::from(entry_count)
            .checked_mul(entry_wire as u64)
            .and_then(|v| v.checked_add(next_wire as u64))
            .ok_or_else(|| ImgError::overflow("tiff_ifd_table_bytes", None, None))?;
        let table_off = offset
            .checked_add(count_width)
            .ok_or_else(|| ImgError::overflow("tiff_ifd_table_offset", Some(offset), None))?;
        if table_off.checked_add(table_bytes_u64).is_none() {
            return Err(ImgError::overflow(
                "tiff_ifd_table_end",
                Some(table_off),
                Some(table_bytes_u64),
            ));
        }
        if table_bytes_u64 > IFD_HEAP_BUDGET_FLOOR {
            budget.check_alloc_bytes(table_bytes_u64)?;
        }
        let table_bytes = usize::try_from(table_bytes_u64)
            .map_err(|_| ImgError::overflow("tiff_ifd_table_bytes", Some(table_bytes_u64), None))?;

        let mut stack_buf = [0u8; IFD_STACK_BUF_BYTES];
        let mut heap_buf: Vec<u8>;
        let table = if table_bytes <= IFD_STACK_BUF_BYTES {
            &mut stack_buf[..table_bytes]
        } else {
            heap_buf = alloc_zeroed(table_bytes, budget)?;
            heap_buf.as_mut_slice()
        };
        self.read_at(table_off, table)?;

        self.entries.clear();
        let count_usize = entry_count as usize;
        if count_usize > self.entries.capacity()
            && self
                .entries
                .try_reserve_exact(count_usize - self.entries.len())
                .is_err()
        {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                (count_usize as u64).saturating_mul(std::mem::size_of::<IfdEntry>() as u64),
            ));
        }

        let be = self.big_endian;
        let entries_end = count_usize * entry_wire;
        if self.is_bigtiff {
            for rec in table[..entries_end].as_chunks::<20>().0 {
                let mut raw = [0u8; 8];
                raw.copy_from_slice(&rec[12..20]);
                self.entries.push(IfdEntry {
                    tag: decode_u16(&rec[0..2], be),
                    field_type: decode_u16(&rec[2..4], be),
                    count: decode_u64(&rec[4..12], be),
                    raw,
                });
            }
            self.next_ifd = decode_u64(&table[entries_end..], be);
        } else {
            for rec in table[..entries_end].as_chunks::<12>().0 {
                let mut raw = [0u8; 8];
                raw[..4].copy_from_slice(&rec[8..12]);
                self.entries.push(IfdEntry {
                    tag: decode_u16(&rec[0..2], be),
                    field_type: decode_u16(&rec[2..4], be),
                    count: u64::from(decode_u32(&rec[4..8], be)),
                    raw,
                });
            }
            self.next_ifd = u64::from(decode_u32(&table[entries_end..], be));
        }
        Ok(())
    }

    #[inline]
    fn find_entry(&self, tag: u16) -> Option<IfdEntry> {
        self.entries.iter().rev().find(|e| e.tag == tag).copied()
    }

    #[inline]
    fn entry_offset(&self, entry: &IfdEntry) -> u64 {
        if self.is_bigtiff {
            decode_u64(&entry.raw, self.big_endian)
        } else {
            u64::from(decode_u32(&entry.raw[..4], self.big_endian))
        }
    }

    fn unsigned_unit_size(&self, field_type: u16, tag: u16) -> ImgResult<usize> {
        match field_type {
            TYPE_BYTE => Ok(1),
            TYPE_SHORT => Ok(2),
            TYPE_LONG | TYPE_IFD => Ok(4),
            TYPE_LONG8 | TYPE_IFD8 if self.is_bigtiff => Ok(8),
            other => Err(ImgError::malformed(
                format!("TIFF tag {tag} has unexpected non-unsigned field type {other}"),
                None,
            )),
        }
    }

    fn entry_sort_offset(&self, entry: &IfdEntry) -> u64 {
        let Some(unit) = tiff_type_unit_size(entry.field_type) else {
            return 0;
        };
        match entry.count.checked_mul(unit as u64) {
            Some(len) if len > self.inline_cap() => self.entry_offset(entry),
            _ => 0,
        }
    }

    fn read_entry_raw(
        &mut self,
        entry: &IfdEntry,
        unit: usize,
        check_meta: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let byte_len = entry.count.checked_mul(unit as u64).ok_or_else(|| {
            ImgError::overflow(
                "tiff_tag_payload_bytes",
                Some(entry.count),
                Some(unit as u64),
            )
        })?;
        if byte_len <= self.inline_cap() {
            return Ok(entry.raw[..byte_len as usize].to_vec());
        }
        if check_meta {
            budget.check_metadata_bytes(byte_len)?;
        }
        budget.check_alloc_bytes(byte_len)?;
        let off = self.entry_offset(entry);
        let hdr_len = self.header_len();
        if off < hdr_len {
            return Err(ImgError::malformed_bounds(
                format!("TIFF tag {} out-of-line offset overlaps header", entry.tag),
                Some(off),
                hdr_len,
                off,
            ));
        }
        if off.checked_add(byte_len).is_none() {
            return Err(ImgError::overflow(
                "tiff_tag_payload_end",
                Some(off),
                Some(byte_len),
            ));
        }
        let len_usize = usize::try_from(byte_len)
            .map_err(|_| ImgError::overflow("tiff_tag_payload_bytes", Some(byte_len), None))?;
        let mut buf = alloc_zeroed(len_usize, budget)?;
        self.read_at(off, &mut buf)?;
        Ok(buf)
    }

    fn read_unsigned_scalar(&self, tag: u16) -> ImgResult<Option<u64>> {
        let Some(entry) = self.find_entry(tag) else {
            return Ok(None);
        };
        if entry.count != 1 {
            return Err(ImgError::malformed_bounds(
                format!("TIFF tag {tag} expected scalar count 1"),
                None,
                1,
                entry.count,
            ));
        }
        let unit = self.unsigned_unit_size(entry.field_type, tag)?;
        // Every valid unsigned scalar fits inline (<= 4 B classic, <= 8 B BigTIFF).
        Ok(Some(decode_unsigned(
            &entry.raw[..unit],
            unit,
            self.big_endian,
        )))
    }

    fn read_unsigned_u16_scalar(&self, tag: u16) -> ImgResult<Option<u16>> {
        let Some(v) = self.read_unsigned_scalar(tag)? else {
            return Ok(None);
        };
        u16::try_from(v).map(Some).map_err(|_| {
            ImgError::malformed_bounds(
                format!("TIFF tag {tag} value exceeds u16"),
                None,
                u64::from(u16::MAX),
                v,
            )
        })
    }

    fn read_unsigned_u16_vec(
        &mut self,
        entry: &IfdEntry,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u16>> {
        let unit = self.unsigned_unit_size(entry.field_type, entry.tag)?;
        let raw = self.read_entry_raw(entry, unit, true, budget)?;
        let mut out = Vec::new();
        let count = raw.len() / unit;
        if out.try_reserve_exact(count).is_err() {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                (count as u64).saturating_mul(2),
            ));
        }
        for chunk in raw.chunks_exact(unit) {
            let v = decode_unsigned(chunk, unit, self.big_endian);
            let v16 = u16::try_from(v).map_err(|_| {
                ImgError::malformed_bounds(
                    format!("TIFF tag {} element exceeds u16", entry.tag),
                    None,
                    u64::from(u16::MAX),
                    v,
                )
            })?;
            out.push(v16);
        }
        Ok(out)
    }

    fn read_unsigned_u64_vec(
        &mut self,
        entry: &IfdEntry,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u64>> {
        let unit = self.unsigned_unit_size(entry.field_type, entry.tag)?;
        let raw = self.read_entry_raw(entry, unit, false, budget)?;
        let count = raw.len() / unit;
        let vec_bytes = (count as u64).saturating_mul(8);
        if count > 1 {
            budget.check_alloc_bytes(vec_bytes)?;
        }
        let mut out = Vec::new();
        if out.try_reserve_exact(count).is_err() {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                vec_bytes,
            ));
        }
        for chunk in raw.chunks_exact(unit) {
            out.push(decode_unsigned(chunk, unit, self.big_endian));
        }
        Ok(out)
    }

    /// Inspect the current IFD's dimensions, pixel format, color/ICC/orientation metadata, and
    /// strip/tile geometry.
    ///
    /// Does not reject unknown `Compression` codes or load `StripOffsets`/`TileOffsets` yet so
    /// streaming callers can inspect `PlanarConfiguration`, `DNGVersion`, and vendor camera RAW
    /// compression hints first without redundant reads.
    pub(crate) fn inspect_page(
        &mut self,
        frame_count: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<(ImageSpec, TiffPageInfo)> {
        let raw_w = self
            .read_unsigned_scalar(TAG_IMAGE_WIDTH)?
            .ok_or_else(|| ImgError::malformed("TIFF missing required ImageWidth tag", None))?;
        let width = u32::try_from(raw_w).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::Width, u64::from(budget.max_width), raw_w)
        })?;
        let raw_h = self
            .read_unsigned_scalar(TAG_IMAGE_LENGTH)?
            .ok_or_else(|| ImgError::malformed("TIFF missing required ImageLength tag", None))?;
        let height = u32::try_from(raw_h).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::Height, u64::from(budget.max_height), raw_h)
        })?;
        budget.check_dimensions(width, height)?;

        let photometric = self
            .read_unsigned_u16_scalar(TAG_PHOTOMETRIC)?
            .ok_or_else(|| {
                ImgError::malformed("TIFF missing required PhotometricInterpretation tag", None)
            })?;
        let samples_per_pixel = self
            .read_unsigned_u16_scalar(TAG_SAMPLES_PER_PIXEL)?
            .unwrap_or(1);
        if samples_per_pixel == 0 {
            return Err(ImgError::malformed(
                "TIFF SamplesPerPixel must be >= 1",
                None,
            ));
        }
        let compression_tag = match self.read_unsigned_scalar(TAG_COMPRESSION)? {
            Some(v) => u32::try_from(v).map_err(|_| {
                ImgError::unsupported(format!("unsupported TIFF compression method {v}"), None)
            })?,
            None => 1,
        };
        let predictor_tag = self.read_unsigned_u16_scalar(TAG_PREDICTOR)?.unwrap_or(1);
        let planar_config_tag = self.read_unsigned_u16_scalar(TAG_PLANAR_CONFIG)?;
        let orientation = self
            .read_unsigned_u16_scalar(crate::exif::TAG_ORIENTATION)
            .ok()
            .flatten()
            .and_then(Orientation::from_exif);

        // Read BitsPerSample, ExtraSamples, and SampleFormat once each in ascending file offset
        // order so streaming callers never suffer duplicate reads or backward seeks.
        let mut pending: Vec<(u64, u8, IfdEntry)> = Vec::with_capacity(3);
        for (slot, tag) in [
            (0u8, TAG_BITS_PER_SAMPLE),
            (1u8, TAG_EXTRA_SAMPLES),
            (2u8, TAG_SAMPLE_FORMAT),
        ] {
            if let Some(entry) = self.find_entry(tag) {
                pending.push((self.entry_sort_offset(&entry), slot, entry));
            }
        }
        libimg_core::sort_unstable_compact_by(&mut pending, |a, b| (a.0, a.1).cmp(&(b.0, b.1)));

        let mut bps_vec: Option<Vec<u16>> = None;
        let mut extra_samples: Option<Vec<u16>> = None;
        let mut sample_formats: Option<Vec<u16>> = None;
        for (_, slot, entry) in pending {
            let vals = self.read_unsigned_u16_vec(&entry, budget)?;
            match slot {
                0 => bps_vec = Some(vals),
                1 => extra_samples = Some(vals),
                _ => sample_formats = Some(vals),
            }
        }

        let spp_usize = usize::from(samples_per_pixel);
        let bits_per_sample = match bps_vec {
            None => 1u16,
            Some(vals) => {
                let Some(&first) = vals.first() else {
                    return Err(ImgError::malformed("TIFF BitsPerSample tag is empty", None));
                };
                if vals.len() != 1 && vals.len() != spp_usize {
                    return Err(ImgError::malformed_bounds(
                        "TIFF BitsPerSample count does not match SamplesPerPixel",
                        None,
                        spp_usize as u64,
                        vals.len() as u64,
                    ));
                }
                if vals.iter().any(|&b| b != first) {
                    return Err(ImgError::unsupported(
                        format!("unsupported non-uniform TIFF BitsPerSample {vals:?}"),
                        None,
                    ));
                }
                first
            }
        };

        let has_alpha_extra = extra_samples.as_ref().is_some_and(|vals| {
            vals.first().is_some_and(|&v| {
                v == EXTRA_SAMPLES_ASSOCIATED_ALPHA || v == EXTRA_SAMPLES_UNASSOCIATED_ALPHA
            })
        });
        let is_premultiplied = extra_samples
            .as_ref()
            .is_some_and(|vals| vals.first() == Some(&EXTRA_SAMPLES_ASSOCIATED_ALPHA));

        let (target_format, is_l1, is_cmyk, white_is_zero) = map_tiff_format(
            photometric,
            samples_per_pixel,
            bits_per_sample,
            has_alpha_extra,
        )?;

        match sample_formats {
            Some(formats) if !formats.is_empty() => {
                if formats.len() != 1 && formats.len() != spp_usize {
                    return Err(ImgError::malformed_bounds(
                        "TIFF SampleFormat count does not match SamplesPerPixel",
                        None,
                        spp_usize as u64,
                        formats.len() as u64,
                    ));
                }
                for sf in formats {
                    validate_sample_format(sf, bits_per_sample)?;
                }
            }
            _ => {
                // Per TIFF 6.0 §8, omitted SampleFormat defaults to 1 (Uint).
                validate_sample_format(SAMPLE_FORMAT_UINT, bits_per_sample)?;
            }
        }

        let chunk_kind = self.parse_chunk_kind(width, height, budget)?;

        let mut spec = ImageSpec::new(width, height, target_format)?;
        spec.frame_count = frame_count.max(1);

        let alpha_mode = if !target_format.layout.has_alpha() {
            AlphaMode::Opaque
        } else if is_premultiplied {
            AlphaMode::Premultiplied
        } else {
            AlphaMode::Straight
        };
        let mut color = if target_format.sample_type == SampleType::F32 {
            ColorInfo {
                primaries: Primaries::Srgb,
                transfer: TransferFn::Linear,
                alpha: alpha_mode,
                cicp: None,
                icc_profile: None,
            }
        } else {
            let mut c = ColorInfo::srgb();
            c.alpha = alpha_mode;
            c
        };

        if let Some(icc_entry) = self.find_entry(TAG_ICC_PROFILE)
            && matches!(icc_entry.field_type, TYPE_BYTE | TYPE_UNDEFINED)
        {
            budget.check_metadata_bytes(icc_entry.count)?;
            budget.check_alloc_bytes(icc_entry.count)?;
            let icc = self.read_entry_raw(&icc_entry, 1, true, budget)?;
            color.icc_profile = Some(Arc::from(icc));
        }

        spec.color = color;
        spec.orientation = orientation;

        let info = TiffPageInfo {
            width,
            height,
            bits_per_sample,
            samples_per_pixel,
            compression_tag,
            predictor_tag,
            planar_config_tag,
            is_l1,
            is_cmyk,
            white_is_zero,
            chunk_kind,
        };
        Ok((spec, info))
    }

    fn parse_chunk_kind(
        &self,
        width: u32,
        height: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<TiffChunkKind> {
        let has_tile = self.find_entry(TAG_TILE_WIDTH).is_some()
            || self.find_entry(TAG_TILE_LENGTH).is_some()
            || self.find_entry(TAG_TILE_OFFSETS).is_some()
            || self.find_entry(TAG_TILE_BYTE_COUNTS).is_some();
        let has_strip = self.find_entry(TAG_STRIP_OFFSETS).is_some()
            || self.find_entry(TAG_STRIP_BYTE_COUNTS).is_some();

        if has_tile {
            if has_strip {
                return Err(ImgError::malformed(
                    "TIFF IFD mixes strip and tile tags",
                    None,
                ));
            }
            let raw_tw = self
                .read_unsigned_scalar(TAG_TILE_WIDTH)?
                .ok_or_else(|| ImgError::malformed("tiled TIFF missing TileWidth tag", None))?;
            let raw_th = self
                .read_unsigned_scalar(TAG_TILE_LENGTH)?
                .ok_or_else(|| ImgError::malformed("tiled TIFF missing TileLength tag", None))?;
            let tile_width = u32::try_from(raw_tw)
                .map_err(|_| ImgError::overflow("tiff_tile_width", Some(raw_tw), None))?;
            let tile_height = u32::try_from(raw_th)
                .map_err(|_| ImgError::overflow("tiff_tile_height", Some(raw_th), None))?;
            if tile_width == 0 || tile_height == 0 {
                return Err(ImgError::malformed(
                    "TIFF TileWidth and TileLength must be >= 1",
                    None,
                ));
            }
            if self.find_entry(TAG_TILE_OFFSETS).is_none()
                || self.find_entry(TAG_TILE_BYTE_COUNTS).is_none()
            {
                return Err(ImgError::malformed(
                    "tiled TIFF missing TileOffsets or TileByteCounts",
                    None,
                ));
            }
            let cols = width.div_ceil(tile_width);
            let rows = height.div_ceil(tile_height);
            let total = u64::from(cols) * u64::from(rows);
            budget.check_tile_count(total)?;
            let tiles_per_plane = u32::try_from(total)
                .map_err(|_| ImgError::overflow("tiff_tile_count", Some(total), None))?;
            return Ok(TiffChunkKind::Tile {
                tile_width,
                tile_height,
                cols,
                rows,
                tiles_per_plane,
            });
        }

        if self.find_entry(TAG_STRIP_OFFSETS).is_none()
            || self.find_entry(TAG_STRIP_BYTE_COUNTS).is_none()
        {
            return Err(ImgError::malformed(
                "TIFF missing required StripOffsets or StripByteCounts",
                None,
            ));
        }
        let rows_per_strip = match self.read_unsigned_scalar(TAG_ROWS_PER_STRIP)? {
            Some(0) => {
                return Err(ImgError::malformed("TIFF RowsPerStrip must be >= 1", None));
            }
            // TIFF 6.0 allows u32::MAX (or u64::MAX in BigTIFF) as a single-strip sentinel.
            Some(rps) => rps.min(u64::from(height)) as u32,
            None => height,
        };
        let strips_per_plane = height.div_ceil(rows_per_strip);
        budget.check_tile_count(u64::from(strips_per_plane))?;
        Ok(TiffChunkKind::Strip {
            rows_per_strip,
            strips_per_plane,
        })
    }

    /// Validate compression/predictor and load the strip or tile offset and byte-count tables
    /// in ascending file offset order.
    pub(crate) fn load_chunk_table(
        &mut self,
        info: &TiffPageInfo,
        expected_chunks: usize,
        budget: &ResourceBudget,
    ) -> ImgResult<TiffChunkTable> {
        let compression = DecodeCompression::from_tag(info.compression_tag)?;
        let predictor = TiffPredictor::from_tag(info.predictor_tag, info.bits_per_sample)?;

        let (off_tag, cnt_tag) = match info.chunk_kind {
            TiffChunkKind::Strip { .. } => (TAG_STRIP_OFFSETS, TAG_STRIP_BYTE_COUNTS),
            TiffChunkKind::Tile { .. } => (TAG_TILE_OFFSETS, TAG_TILE_BYTE_COUNTS),
        };
        let off_entry = self
            .find_entry(off_tag)
            .ok_or_else(|| ImgError::malformed("TIFF missing chunk offsets tag", None))?;
        let cnt_entry = self
            .find_entry(cnt_tag)
            .ok_or_else(|| ImgError::malformed("TIFF missing chunk byte counts tag", None))?;

        budget.check_tile_count(off_entry.count)?;
        budget.check_tile_count(cnt_entry.count)?;
        budget.check_tile_count(expected_chunks as u64)?;

        if off_entry.count < expected_chunks as u64 {
            return Err(ImgError::malformed_bounds(
                "TIFF chunk offsets array shorter than expected chunk count",
                None,
                expected_chunks as u64,
                off_entry.count,
            ));
        }
        if cnt_entry.count < expected_chunks as u64 {
            return Err(ImgError::malformed_bounds(
                "TIFF chunk byte counts array shorter than expected chunk count",
                None,
                expected_chunks as u64,
                cnt_entry.count,
            ));
        }

        let (offsets, byte_counts) =
            if self.entry_sort_offset(&off_entry) <= self.entry_sort_offset(&cnt_entry) {
                let o = self.read_unsigned_u64_vec(&off_entry, budget)?;
                let c = self.read_unsigned_u64_vec(&cnt_entry, budget)?;
                (o, c)
            } else {
                let c = self.read_unsigned_u64_vec(&cnt_entry, budget)?;
                let o = self.read_unsigned_u64_vec(&off_entry, budget)?;
                (o, c)
            };

        Ok(TiffChunkTable {
            offsets,
            byte_counts,
            compression,
            predictor,
        })
    }

    /// Read and decode a single chunky strip (`PlanarConfiguration = 1`) into final
    /// `ImageSpec`-formatted interleaved bytes (expanding 1-bit gray and converting CMYK->RGB).
    pub(crate) fn read_strip_decoded(
        &mut self,
        info: &TiffPageInfo,
        table: &TiffChunkTable,
        strip_idx: u32,
        row_scratch: &mut Vec<u8>,
        budget: &ResourceBudget,
    ) -> ImgResult<(u32, Vec<u8>)> {
        let TiffChunkKind::Strip {
            rows_per_strip,
            strips_per_plane,
        } = info.chunk_kind
        else {
            return Err(ImgError::unsupported(
                "TIFF strip streaming requires ChunkType::Strip",
                None,
            ));
        };
        if strip_idx >= strips_per_plane {
            return Err(ImgError::malformed_bounds(
                "TIFF strip index out of bounds",
                None,
                u64::from(strips_per_plane),
                u64::from(strip_idx),
            ));
        }

        let y0 = strip_idx * rows_per_strip;
        let strip_rows = rows_per_strip.min(info.height - y0);
        let stride_samples = usize::from(info.samples_per_pixel);
        let raw_row_bytes = chunk_row_bytes(info.width, stride_samples, info.bits_per_sample)?;
        let raw_bytes_u64 = raw_row_bytes
            .checked_mul(u64::from(strip_rows))
            .ok_or_else(|| ImgError::overflow("tiff_strip_bytes", None, None))?;
        budget.check_chunk_bytes(raw_bytes_u64)?;
        budget.check_alloc_bytes(raw_bytes_u64)?;
        let raw_bytes = usize::try_from(raw_bytes_u64)
            .map_err(|_| ImgError::overflow("tiff_strip_bytes", Some(raw_bytes_u64), None))?;

        let idx = strip_idx as usize;
        let off = table.offsets[idx];
        let byte_count = table.byte_counts[idx];
        if off.checked_add(byte_count).is_none() {
            return Err(ImgError::overflow(
                "tiff_strip_end",
                Some(off),
                Some(byte_count),
            ));
        }

        let mut raw = alloc_zeroed(raw_bytes, budget)?;
        if table.compression == DecodeCompression::Uncompressed {
            if byte_count < raw_bytes_u64 {
                return Err(ImgError::malformed_bounds(
                    "TIFF uncompressed strip shorter than expected",
                    Some(off),
                    raw_bytes_u64,
                    byte_count,
                ));
            }
            self.read_at(off, &mut raw)?;
        } else {
            budget.check_chunk_bytes(byte_count)?;
            budget.check_alloc_bytes(byte_count)?;
            let bc_usize = usize::try_from(byte_count)
                .map_err(|_| ImgError::overflow("tiff_strip_byte_count", Some(byte_count), None))?;
            let mut comp = alloc_zeroed(bc_usize, budget)?;
            self.read_at(off, &mut comp)?;
            decompress_chunk(table.compression, &comp, &mut raw, off)?;
        }

        unpredict_and_fix_endian(
            &mut raw,
            ChunkLayout {
                row_width: info.width as usize,
                rows: strip_rows as usize,
                stride_samples,
                bits_per_sample: info.bits_per_sample,
                predictor: table.predictor,
                big_endian: self.big_endian,
            },
            row_scratch,
            budget,
        )?;
        if info.white_is_zero {
            invert_white_is_zero(&mut raw, info.bits_per_sample, stride_samples);
        }

        let decoded = finalize_chunky_pixels(raw, info.width, strip_rows, info, budget)?;
        Ok((strip_rows, decoded))
    }
}

/// Decode a full TIFF page directly from an in-memory container slice without duplicating
/// compressed strip/tile payloads.
pub(super) fn decode_page_from_slice(
    src: &[u8],
    info: &TiffPageInfo,
    table: &TiffChunkTable,
    big_endian: bool,
    planes: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let w = info.width as usize;
    let h = info.height as usize;
    let spp = usize::from(info.samples_per_pixel);
    let mut row_scratch = Vec::new();

    if planes == 1 {
        return match info.chunk_kind {
            TiffChunkKind::Strip {
                rows_per_strip,
                strips_per_plane,
            } => decode_chunky_strips(
                src,
                info,
                table,
                big_endian,
                (rows_per_strip, strips_per_plane),
                &mut row_scratch,
                budget,
            ),
            TiffChunkKind::Tile {
                tile_width,
                tile_height,
                cols,
                rows,
                ..
            } => decode_chunky_tiles(
                src,
                info,
                table,
                big_endian,
                (tile_width, tile_height, cols, rows),
                &mut row_scratch,
                budget,
            ),
        };
    }

    // PlanarConfiguration = 2 with spp > 1: scatter each plane's strips/tiles directly into an
    // interleaved buffer (avoiding a separate full-image planar staging allocation).
    if info.is_l1 {
        return Err(ImgError::unsupported(
            "planar 1-bit TIFF is not supported",
            None,
        ));
    }
    let sample_bytes = usize::from(info.bits_per_sample) / 8;
    let total_raw_u64 = (w as u64)
        .checked_mul(h as u64)
        .and_then(|v| v.checked_mul(spp as u64))
        .and_then(|v| v.checked_mul(sample_bytes as u64))
        .ok_or_else(|| ImgError::overflow("tiff_planar_bytes", None, None))?;
    let total_raw = usize::try_from(total_raw_u64)
        .map_err(|_| ImgError::overflow("tiff_planar_bytes", Some(total_raw_u64), None))?;
    let mut interleaved = alloc_zeroed(total_raw, budget)?;

    let (chunk_w, max_chunk_h, cols, rows_grid, is_tile) = match info.chunk_kind {
        TiffChunkKind::Strip {
            rows_per_strip,
            strips_per_plane,
        } => (info.width, rows_per_strip, 1u32, strips_per_plane, false),
        TiffChunkKind::Tile {
            tile_width,
            tile_height,
            cols,
            rows,
            ..
        } => (tile_width, tile_height, cols, rows, true),
    };
    let chunk_row_b = chunk_row_bytes(chunk_w, 1, info.bits_per_sample)?;
    let max_chunk_b_u64 = chunk_row_b
        .checked_mul(u64::from(max_chunk_h))
        .ok_or_else(|| ImgError::overflow("tiff_planar_chunk_bytes", None, None))?;
    budget.check_chunk_bytes(max_chunk_b_u64)?;
    budget.check_alloc_bytes(max_chunk_b_u64)?;
    let max_chunk_b = usize::try_from(max_chunk_b_u64)
        .map_err(|_| ImgError::overflow("tiff_planar_chunk_bytes", Some(max_chunk_b_u64), None))?;
    let mut chunk_buf = alloc_zeroed(max_chunk_b, budget)?;

    let chunks_per_plane = (cols as usize) * (rows_grid as usize);
    let pixel_stride = spp * sample_bytes;
    let cw_usize = chunk_w as usize;

    for plane in 0..planes {
        for gy in 0..rows_grid {
            let y0 = gy * max_chunk_h;
            let valid_h = max_chunk_h.min(info.height - y0) as usize;
            let stored_h = if is_tile {
                max_chunk_h as usize
            } else {
                valid_h
            };
            let stored_bytes = (chunk_row_b as usize) * stored_h;
            for gx in 0..cols {
                let x0 = gx * chunk_w;
                let valid_w = chunk_w.min(info.width - x0) as usize;
                let ci = plane * chunks_per_plane + (gy as usize) * (cols as usize) + gx as usize;
                let (off, payload) = slice_chunk_payload(src, table, ci, budget)?;
                let dst = &mut chunk_buf[..stored_bytes];
                decompress_chunk(table.compression, payload, dst, off)?;
                unpredict_and_fix_endian(
                    dst,
                    ChunkLayout {
                        row_width: cw_usize,
                        rows: stored_h,
                        stride_samples: 1,
                        bits_per_sample: info.bits_per_sample,
                        predictor: table.predictor,
                        big_endian,
                    },
                    &mut row_scratch,
                    budget,
                )?;
                if info.white_is_zero && plane == 0 {
                    invert_white_is_zero(dst, info.bits_per_sample, 1);
                }

                let plane_off = plane * sample_bytes;
                for ry in 0..valid_h {
                    let src_row_off = ry * (chunk_row_b as usize);
                    let dst_row_off = ((y0 as usize + ry) * w + x0 as usize) * pixel_stride;
                    for rx in 0..valid_w {
                        let s = src_row_off + rx * sample_bytes;
                        let d = dst_row_off + rx * pixel_stride + plane_off;
                        interleaved[d..d + sample_bytes].copy_from_slice(&dst[s..s + sample_bytes]);
                    }
                }
            }
        }
    }

    finalize_chunky_pixels(interleaved, info.width, info.height, info, budget)
}

fn decode_chunky_strips(
    src: &[u8],
    info: &TiffPageInfo,
    table: &TiffChunkTable,
    big_endian: bool,
    (rows_per_strip, strips_per_plane): (u32, u32),
    row_scratch: &mut Vec<u8>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let spp = usize::from(info.samples_per_pixel);
    let raw_row_b = chunk_row_bytes(info.width, spp, info.bits_per_sample)?;
    let total_raw_u64 = raw_row_b
        .checked_mul(u64::from(info.height))
        .ok_or_else(|| ImgError::overflow("tiff_raw_image_bytes", None, None))?;
    let total_raw = usize::try_from(total_raw_u64)
        .map_err(|_| ImgError::overflow("tiff_raw_image_bytes", Some(total_raw_u64), None))?;
    let row_b = raw_row_b as usize;

    // Zero-fill-free fast path for uncompressed native-endian strips with no predictor.
    if table.compression == DecodeCompression::Uncompressed
        && table.predictor == TiffPredictor::None
        && (info.bits_per_sample <= 8 || big_endian == cfg!(target_endian = "big"))
        && !info.white_is_zero
    {
        let mut raw = alloc_uninit_cap(total_raw, budget)?;
        for si in 0..strips_per_plane {
            let y0 = si * rows_per_strip;
            let sh = rows_per_strip.min(info.height - y0) as usize;
            let need = sh * row_b;
            let (off, payload) = slice_chunk_payload(src, table, si as usize, budget)?;
            if payload.len() < need {
                return Err(ImgError::malformed_bounds(
                    "TIFF uncompressed strip shorter than expected",
                    Some(off),
                    need as u64,
                    payload.len() as u64,
                ));
            }
            raw.extend_from_slice(&payload[..need]);
        }
        return finalize_chunky_pixels(raw, info.width, info.height, info, budget);
    }

    let mut raw = alloc_zeroed(total_raw, budget)?;
    for si in 0..strips_per_plane {
        let y0 = si * rows_per_strip;
        let sh = rows_per_strip.min(info.height - y0) as usize;
        let start = (y0 as usize) * row_b;
        let end = start + sh * row_b;
        let (off, payload) = slice_chunk_payload(src, table, si as usize, budget)?;
        let dst = &mut raw[start..end];
        decompress_chunk(table.compression, payload, dst, off)?;
        unpredict_and_fix_endian(
            dst,
            ChunkLayout {
                row_width: info.width as usize,
                rows: sh,
                stride_samples: spp,
                bits_per_sample: info.bits_per_sample,
                predictor: table.predictor,
                big_endian,
            },
            row_scratch,
            budget,
        )?;
    }
    if info.white_is_zero {
        invert_white_is_zero(&mut raw, info.bits_per_sample, spp);
    }
    finalize_chunky_pixels(raw, info.width, info.height, info, budget)
}

fn decode_chunky_tiles(
    src: &[u8],
    info: &TiffPageInfo,
    table: &TiffChunkTable,
    big_endian: bool,
    (tile_w, tile_h, cols, rows): (u32, u32, u32, u32),
    row_scratch: &mut Vec<u8>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let w = info.width as usize;
    let h = info.height as usize;
    let spp = usize::from(info.samples_per_pixel);
    let tile_row_b_u64 = chunk_row_bytes(tile_w, spp, info.bits_per_sample)?;
    let tile_bytes_u64 = tile_row_b_u64
        .checked_mul(u64::from(tile_h))
        .ok_or_else(|| ImgError::overflow("tiff_tile_bytes", None, None))?;
    budget.check_chunk_bytes(tile_bytes_u64)?;
    budget.check_alloc_bytes(tile_bytes_u64)?;
    let tile_bytes = usize::try_from(tile_bytes_u64)
        .map_err(|_| ImgError::overflow("tiff_tile_bytes", Some(tile_bytes_u64), None))?;
    let tile_row_b = tile_row_b_u64 as usize;
    let mut tile_buf = alloc_zeroed(tile_bytes, budget)?;

    // For 1-bit tiled TIFFs, expand bits directly into the Gray8 output so arbitrary tile widths
    // (including non-multiples of 8) and partial edge tiles work without bit-shifting across rows.
    let out_bpp = if info.is_l1 {
        1usize
    } else {
        spp * (usize::from(info.bits_per_sample) / 8)
    };
    let out_len_u64 = (w as u64)
        .checked_mul(h as u64)
        .and_then(|v| v.checked_mul(out_bpp as u64))
        .ok_or_else(|| ImgError::overflow("tiff_tiled_out_bytes", None, None))?;
    let out_len = usize::try_from(out_len_u64)
        .map_err(|_| ImgError::overflow("tiff_tiled_out_bytes", Some(out_len_u64), None))?;
    let mut out = alloc_zeroed(out_len, budget)?;

    for ty in 0..rows {
        let y0 = ty * tile_h;
        let valid_h = tile_h.min(info.height - y0) as usize;
        for tx in 0..cols {
            let x0 = tx * tile_w;
            let valid_w = tile_w.min(info.width - x0) as usize;
            let ti = (ty as usize) * (cols as usize) + tx as usize;
            let (off, payload) = slice_chunk_payload(src, table, ti, budget)?;
            decompress_chunk(table.compression, payload, &mut tile_buf, off)?;
            unpredict_and_fix_endian(
                &mut tile_buf,
                ChunkLayout {
                    row_width: tile_w as usize,
                    rows: tile_h as usize,
                    stride_samples: spp,
                    bits_per_sample: info.bits_per_sample,
                    predictor: table.predictor,
                    big_endian,
                },
                row_scratch,
                budget,
            )?;
            if info.white_is_zero {
                invert_white_is_zero(&mut tile_buf, info.bits_per_sample, spp);
            }

            if info.is_l1 {
                for ry in 0..valid_h {
                    let src_row = &tile_buf[ry * tile_row_b..(ry + 1) * tile_row_b];
                    let dst_off = (y0 as usize + ry) * w + x0 as usize;
                    let dst_row = &mut out[dst_off..dst_off + valid_w];
                    for (rx, dst_px) in dst_row.iter_mut().enumerate() {
                        let bit = (src_row[rx / 8] >> (7 - (rx % 8))) & 1;
                        *dst_px = if bit != 0 { 255 } else { 0 };
                    }
                }
            } else {
                let copy_bytes = valid_w * out_bpp;
                for ry in 0..valid_h {
                    let src_off = ry * tile_row_b;
                    let dst_off = ((y0 as usize + ry) * w + x0 as usize) * out_bpp;
                    out[dst_off..dst_off + copy_bytes]
                        .copy_from_slice(&tile_buf[src_off..src_off + copy_bytes]);
                }
            }
        }
    }

    if info.is_l1 {
        Ok(out)
    } else {
        finalize_chunky_pixels(out, info.width, info.height, info, budget)
    }
}

fn slice_chunk_payload<'a>(
    src: &'a [u8],
    table: &TiffChunkTable,
    idx: usize,
    budget: &ResourceBudget,
) -> ImgResult<(u64, &'a [u8])> {
    let off = table.offsets[idx];
    let byte_count = table.byte_counts[idx];
    if table.compression != DecodeCompression::Uncompressed {
        budget.check_chunk_bytes(byte_count)?;
    }
    let end = off
        .checked_add(byte_count)
        .ok_or_else(|| ImgError::overflow("tiff_chunk_end", Some(off), Some(byte_count)))?;
    let src_len = src.len() as u64;
    if end > src_len {
        return Err(ImgError::malformed_bounds(
            "TIFF chunk payload extends past end of container",
            Some(off),
            end,
            src_len,
        ));
    }
    Ok((off, &src[off as usize..end as usize]))
}

fn finalize_chunky_pixels(
    raw: Vec<u8>,
    width: u32,
    height: u32,
    info: &TiffPageInfo,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if info.is_l1 {
        let w = width as usize;
        let h = height as usize;
        let row_bytes = w.div_ceil(8);
        let mut out = alloc_uninit_cap(w * h, budget)?;
        for row in raw.chunks_exact(row_bytes).take(h) {
            for x in 0..w {
                let bit = (row[x / 8] >> (7 - (x % 8))) & 1;
                out.push(if bit != 0 { 255 } else { 0 });
            }
        }
        return Ok(out);
    }
    if info.is_cmyk {
        if info.bits_per_sample == 8 {
            let mut out = alloc_uninit_cap((raw.len() / 4) * 3, budget)?;
            for cmyk in raw.as_chunks::<4>().0 {
                let c = f32::from(cmyk[0]);
                let m = f32::from(cmyk[1]);
                let y = f32::from(cmyk[2]);
                let kf = 1.0 - f32::from(cmyk[3]) / 255.0;
                out.push(((255.0 - c) * kf) as u8);
                out.push(((255.0 - m) * kf) as u8);
                out.push(((255.0 - y) * kf) as u8);
            }
            return Ok(out);
        }
        let mut out = alloc_uninit_cap((raw.len() / 8) * 6, budget)?;
        for cmyk in raw.as_chunks::<8>().0 {
            let c = f32::from(u16::from_ne_bytes([cmyk[0], cmyk[1]]));
            let m = f32::from(u16::from_ne_bytes([cmyk[2], cmyk[3]]));
            let y = f32::from(u16::from_ne_bytes([cmyk[4], cmyk[5]]));
            let k = f32::from(u16::from_ne_bytes([cmyk[6], cmyk[7]]));
            let kf = 1.0 - k / 65535.0;
            out.extend_from_slice(&(((65535.0 - c) * kf) as u16).to_ne_bytes());
            out.extend_from_slice(&(((65535.0 - m) * kf) as u16).to_ne_bytes());
            out.extend_from_slice(&(((65535.0 - y) * kf) as u16).to_ne_bytes());
        }
        return Ok(out);
    }
    Ok(raw)
}

fn chunk_row_bytes(width: u32, stride_samples: usize, bits_per_sample: u16) -> ImgResult<u64> {
    if bits_per_sample == 1 {
        return Ok(u64::from(width).div_ceil(8));
    }
    let sample_bytes = u64::from(bits_per_sample / 8);
    u64::from(width)
        .checked_mul(stride_samples as u64)
        .and_then(|v| v.checked_mul(sample_bytes))
        .ok_or_else(|| ImgError::overflow("tiff_chunk_row_bytes", Some(u64::from(width)), None))
}

fn validate_sample_format(sf: u16, bits_per_sample: u16) -> ImgResult<()> {
    match sf {
        SAMPLE_FORMAT_UINT if bits_per_sample <= 16 => Ok(()),
        SAMPLE_FORMAT_IEEEFP if bits_per_sample == 32 => Ok(()),
        _ => Err(ImgError::unsupported(
            format!("unsupported TIFF SampleFormat {sf} for {bits_per_sample}-bit samples"),
            None,
        )),
    }
}

fn map_tiff_format(
    photometric: u16,
    spp: u16,
    bps: u16,
    has_alpha_extra: bool,
) -> ImgResult<(PixelFormat, bool, bool, bool)> {
    match (photometric, spp, bps) {
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 1, 1) => Ok((
            PixelFormat::GRAY8,
            true,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 1, 8) => Ok((
            PixelFormat::GRAY8,
            false,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 1, 16) => Ok((
            PixelFormat::GRAY16,
            false,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 1, 32) => Ok((
            PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false)?,
            false,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 2, 8) if has_alpha_extra => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U8,
                BitDepth::B8,
                false,
            )?,
            false,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 2, 16) if has_alpha_extra => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::U16,
                BitDepth::B16,
                false,
            )?,
            false,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_WHITE_IS_ZERO | PHOTO_BLACK_IS_ZERO, 2, 32) if has_alpha_extra => Ok((
            PixelFormat::new(
                ChannelLayout::GrayAlpha,
                SampleType::F32,
                BitDepth::B32,
                false,
            )?,
            false,
            false,
            photometric == PHOTO_WHITE_IS_ZERO,
        )),
        (PHOTO_RGB, 3, 8) => Ok((PixelFormat::RGB8, false, false, false)),
        (PHOTO_RGB, 3, 16) => Ok((
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false)?,
            false,
            false,
            false,
        )),
        (PHOTO_RGB, 3, 32) => Ok((
            PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false)?,
            false,
            false,
            false,
        )),
        (PHOTO_RGB, 4, 8) => Ok((PixelFormat::RGBA8, false, false, false)),
        (PHOTO_RGB, 4, 16) => Ok((PixelFormat::RGBA16, false, false, false)),
        (PHOTO_RGB, 4, 32) => Ok((PixelFormat::RGBA_F32, false, false, false)),
        (PHOTO_CMYK, 4, 8) => Ok((PixelFormat::RGB8, false, true, false)),
        (PHOTO_CMYK, 4, 16) => Ok((
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false)?,
            false,
            true,
            false,
        )),
        _ => Err(ImgError::unsupported(
            format!(
                "unsupported TIFF color format (photometric={photometric}, samples={spp}, bits={bps})"
            ),
            None,
        )),
    }
}

fn alloc_uninit_cap(len: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let mut buf = Vec::new();
    if buf.try_reserve_exact(len).is_err() {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            len as u64,
        ));
    }
    Ok(buf)
}

fn alloc_zeroed(len: usize, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let mut buf = alloc_uninit_cap(len, budget)?;
    buf.resize(len, 0);
    Ok(buf)
}

#[inline]
fn decode_u16(b: &[u8], big_endian: bool) -> u16 {
    if big_endian {
        u16::from_be_bytes([b[0], b[1]])
    } else {
        u16::from_le_bytes([b[0], b[1]])
    }
}

#[inline]
fn decode_u32(b: &[u8], big_endian: bool) -> u32 {
    if big_endian {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn decode_u64(b: &[u8], big_endian: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if big_endian {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}

#[inline]
fn decode_unsigned(b: &[u8], unit: usize, big_endian: bool) -> u64 {
    match unit {
        1 => u64::from(b[0]),
        2 => u64::from(decode_u16(b, big_endian)),
        4 => u64::from(decode_u32(b, big_endian)),
        _ => decode_u64(b, big_endian),
    }
}
