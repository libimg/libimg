//! Clean-room Hasselblad 3FR container inspector and decoder.
//!
//! Supports:
//! - Standard TIFF 6.0 / TIFF-EP `Photometric = 32803` (CFA) containers from Hasselblad
//!   (without `DNGVersion`), preserving embedded DNG-style `WhiteLevel` (`50717`),
//!   `DefaultCropOrigin`/`DefaultCropSize` (`50719`/`50720`), `ColorMatrix1` (`50721`),
//!   `AsShotNeutral` (`50728`), `BlackLevel` (`50714`), `ActiveArea` (`50829`), and EXIF
//!   metadata (`0xA001`, `0xA302`, `0xA431`, `0xA432`).
//! - `Compression = 1` (uncompressed/packed 12/14/16-bit).
//! - `Compression = 7` Hasselblad lossless JPEG `SOF3` 1-component predictor `Ss = 8`:
//!   unstuffed 32-bit little-endian words read MSB-first, paired Huffman category codes
//!   `(len0, len1)` followed by paired magnitude suffixes `(bits0, bits1)` with uniform
//!   `k`-bit ITU-T T.81 sign extension for `1..=16`, resetting `[0x8000, 0x8000]` (i.e.
//!   `1 << (precision - 1)`) at the start of every row. Standard `Ss = 1..=7` LJPEG-92
//!   streams delegate directly to [`ljpeg::decode_ljpeg_into`].
//! - Handles Hasselblad firmware writing the uncompressed byte size (`width * height * 2`)
//!   into a single compressed strip's `StripByteCounts` by clamping to `source_len - offset`
//!   when the strip extends past EOF.

use libimg_core::{ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, SafeCursor};

use crate::dng::{TiffReaderCtx, ljpeg};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_JPEG, COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata, DecodeCtx,
    ExifCommonMeta, RawExec, RawPlan, RawPlanKind, Region, StripChunk, TAG_BITS_PER_SAMPLE,
    TAG_CFA_PATTERN, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_ROWS_PER_STRIP,
    TiffWalk, alloc_px_count, build_roi_mosaic, check_mosaic_bytes, collect_strips_with_tables,
    copy_strip_rows, decode_packed_strips_region, intersecting_strips, ljpeg_row_scratch_bytes,
    read_active_area_ifd, read_cfa_pattern, read_common_meta, read_exif_common, read_exif_ifd,
    read_partial_crop_ifd, read_strip_tables, required_u32, select_pack_format, select_raw_ifd,
    sum_byte_counts, validate_active_area, validate_bit_depth, validate_default_crop,
};

pub(super) struct ThreeFrPlan {
    encoding: ThreeFrEncoding,
}

enum ThreeFrEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    Ljpeg(Vec<StripChunk>),
}

impl ThreeFrPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            ThreeFrEncoding::Packed(s) => sum_byte_counts(s.iter().map(|(c, _)| c.byte_count)),
            ThreeFrEncoding::Ljpeg(s) => sum_byte_counts(s.iter().map(|c| c.byte_count)),
        }
    }
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(ctx, walk, &[COMPRESSION_JPEG])?;
    let (width, height, bit_depth, compression, has_tiff_cfa, tiff_cfa, common, raw_aa, dng_crop) = {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();
        let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "3FR ImageWidth")?;
        let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "3FR ImageLength")?;
        let bps = ctx
            .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(16);
        let bit_depth = validate_bit_depth(bps, "3FR")?;
        let compression = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_JPEG);
        let has_tiff_cfa = raw_ifd.raw_tags.contains_key(&TAG_CFA_PATTERN)
            || ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN);
        let (tiff_cfa, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
        let common = read_common_meta(ctx, raw_ifd, ifd0)?;
        let raw_aa = read_active_area_ifd(ctx, raw_ifd, "3FR")?;
        let dng_crop = read_partial_crop_ifd(ctx, raw_ifd, "3FR")?;
        (
            width,
            height,
            bit_depth,
            compression,
            has_tiff_cfa,
            tiff_cfa,
            common,
            raw_aa,
            dng_crop,
        )
    };
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;
    let is_ljpeg = match compression {
        COMPRESSION_JPEG => true,
        COMPRESSION_UNCOMPRESSED => false,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Hasselblad 3FR compression {other}"),
                None,
            ));
        }
    };

    let preloaded = if is_ljpeg {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let rps_raw = ctx
            .optional_tag_u64(raw_ifd, TAG_ROWS_PER_STRIP)?
            .unwrap_or(u64::from(height));
        if rps_raw == 0 {
            return Err(ImgError::malformed("RowsPerStrip must be non-zero", None));
        }
        let expected = u64::from(height.div_ceil(rps_raw.min(u64::from(height)) as u32));
        let (offsets, mut counts) = read_strip_tables(ctx, raw_ifd, Some(expected))?;
        // Hasselblad H3D/H4D firmware stores the uncompressed `width * height * 2` size in
        // `StripByteCounts` for its single trailing compressed LJPEG strip.
        if offsets.len() == 1
            && counts[0] == raw_bytes
            && let Some(total) = ctx.source_len
            && offsets[0] < total
            && offsets[0].saturating_add(counts[0]) > total
        {
            counts[0] = total - offsets[0];
        }
        Some((offsets, counts))
    } else {
        None
    };

    let strips = collect_strips_with_tables(
        ctx,
        &walk.ifds[raw_idx].1,
        width,
        height,
        raw_bytes,
        is_ljpeg,
        preloaded,
    )?;
    let chunks_inspected = u32::try_from(strips.len()).unwrap_or(u32::MAX);
    let encoding = if is_ljpeg {
        ThreeFrEncoding::Ljpeg(strips)
    } else {
        let mut packed = Vec::with_capacity(strips.len());
        for s in strips {
            let pack = select_pack_format(
                width,
                s.rows,
                bit_depth.bits(),
                ctx.big_endian,
                s.byte_count,
                false,
            )?;
            packed.push((s, pack));
        }
        ThreeFrEncoding::Packed(packed)
    };

    let exif_meta = match read_exif_ifd(ctx, walk)? {
        Some(exif) => read_exif_common(ctx, &exif, "3FR")?,
        None => ExifCommonMeta::default(),
    };
    let cfa_pattern = if has_tiff_cfa {
        tiff_cfa
    } else {
        exif_meta.cfa_pattern.unwrap_or(tiff_cfa)
    };
    let active_area = validate_active_area(raw_aa, width, height, "3FR")?;
    let default_crop = validate_default_crop(
        dng_crop,
        None,
        active_area,
        (width, height),
        "3FR",
        "Hasselblad crop",
    )?;

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::ThreeFr,
        width,
        height,
        bit_depth,
        cfa_pattern,
        xtrans_pattern: None,
        compression: compression as u32,
        make: common.make,
        model: common.model,
        unique_camera_model: common.unique_camera_model,
        orientation: common.orientation,
        black_level: common.black_level,
        white_level: common.white_level,
        as_shot_neutral: common.as_shot_neutral,
        color_matrix_1: common.color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: exif_meta.serial_number,
        color_space: exif_meta.color_space,
        lens_info: exif_meta.lens_info,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: raw_bytes,
        metadata_bytes: walk.metadata_bytes,
        frames: walk.frames,
        chunks_inspected,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::ThreeFr(ThreeFrPlan { encoding }),
    })
}

struct Ss8Scan {
    precision: u8,
    width: usize,
    height: usize,
    entropy_pos: usize,
    /// Packed 12-bit canonical lookup: `0` = slow path / invalid, else `(len << 8) | sym`.
    fast: Box<[u16; 4096]>,
    table: ljpeg::HuffTable,
}

/// Parse an LJPEG header; returns `Ok(Some(Ss8Scan))` for Hasselblad's 1-component `Ss = 8`
/// paired scan, or `Ok(None)` when `Ss != 8` so the caller delegates to standard `ljpeg`.
fn parse_ss8_header(src: &[u8]) -> ImgResult<Option<Ss8Scan>> {
    let mut cur = SafeCursor::new(src);
    if cur.read_array::<2>()? != [0xFF, 0xD8] {
        return Err(ImgError::malformed(
            "3FR LJPEG missing SOI (0xFFD8)",
            Some(0),
        ));
    }
    let mut raw_dhts: [Option<([u8; 16], Vec<u8>)>; 4] = [None, None, None, None];
    let mut sof: Option<(u8, usize, usize, u8, u8)> = None;
    loop {
        let mut b = cur.read_u8()?;
        while b != 0xFF {
            b = cur.read_u8()?;
        }
        let mut marker = cur.read_u8()?;
        while marker == 0xFF {
            marker = cur.read_u8()?;
        }
        if marker == 0xD9 {
            return Err(ImgError::malformed(
                "3FR LJPEG hit EOI before SOS",
                Some(cur.stream_offset()),
            ));
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        let seg_len = cur.read_u16_be()?;
        if seg_len < 2 {
            return Err(ImgError::malformed(
                "3FR LJPEG segment length < 2",
                Some(cur.stream_offset()),
            ));
        }
        let mut seg = cur.sub_cursor(usize::from(seg_len - 2))?;
        match marker {
            0xC4 => {
                while !seg.is_empty() {
                    let info = seg.read_u8()?;
                    let (tc, th) = (info >> 4, info & 0x0F);
                    if tc != 0 || th > 3 {
                        return Err(ImgError::malformed(
                            format!("3FR LJPEG invalid DHT tc={tc} th={th}"),
                            None,
                        ));
                    }
                    let bits = seg.read_array::<16>()?;
                    let count: usize = bits.iter().map(|&v| usize::from(v)).sum();
                    if count > 256 {
                        return Err(ImgError::malformed(
                            "3FR LJPEG DHT symbol count > 256",
                            None,
                        ));
                    }
                    let vals = seg.read_bytes(count)?.to_vec();
                    raw_dhts[usize::from(th)] = Some((bits, vals));
                }
            }
            0xC3 => {
                if sof.is_some() {
                    return Err(ImgError::malformed("3FR LJPEG duplicate SOF3", None));
                }
                let prec = seg.read_u8()?;
                let h = usize::from(seg.read_u16_be()?);
                let w = usize::from(seg.read_u16_be()?);
                let nf = seg.read_u8()?;
                if nf != 1 {
                    return Ok(None);
                }
                if seg.remaining() != 3 {
                    return Err(ImgError::malformed("3FR LJPEG SOF3 length mismatch", None));
                }
                let cid = seg.read_u8()?;
                let hv = seg.read_u8()?;
                let _qt = seg.read_u8()?;
                if hv != 0x11 {
                    return Err(ImgError::unsupported(
                        "3FR LJPEG SOF3 requires 1x1 sampling",
                        None,
                    ));
                }
                sof = Some((prec, w, h, nf, cid));
            }
            0xDA => {
                let Some((prec, w, h, _nf, cid)) = sof else {
                    return Ok(None);
                };
                let ns = seg.read_u8()?;
                if ns != 1 || seg.remaining() != 5 {
                    return Ok(None);
                }
                let cs = seg.read_u8()?;
                let td = seg.read_u8()? >> 4;
                let ss = seg.read_u8()?;
                let _se = seg.read_u8()?;
                let pt = seg.read_u8()? & 0x0F;
                if ss != 8 {
                    return Ok(None);
                }
                if !(8..=16).contains(&prec) || pt != 0 || cs != cid || td > 3 {
                    return Err(ImgError::malformed(
                        "3FR LJPEG Ss=8 invalid precision, point transform, or selector",
                        None,
                    ));
                }
                let (bits, vals) = raw_dhts[usize::from(td)].take().ok_or_else(|| {
                    ImgError::malformed("3FR LJPEG Ss=8 missing referenced DHT", None)
                })?;
                let table = ljpeg::HuffTable::build(&bits, vals.clone())?;
                let mut fast = Box::new([0u16; 4096]);
                let mut code = 0u32;
                let mut vi = 0usize;
                for len in 1..=12usize {
                    let span = 1usize << (12 - len);
                    for _ in 0..usize::from(bits[len - 1]) {
                        let sym = vals[vi];
                        vi += 1;
                        let packed = ((len as u16) << 8) | u16::from(sym);
                        let base = (code as usize) << (12 - len);
                        fast[base..base + span].fill(packed);
                        code += 1;
                    }
                    code <<= 1;
                }
                return Ok(Some(Ss8Scan {
                    precision: prec,
                    width: w,
                    height: h,
                    entropy_pos: src.len() - cur.remaining(),
                    fast,
                    table,
                }));
            }
            _ => {}
        }
    }
}

/// Unstuffed MSB-first bit reader over 32-bit little-endian words (Hasselblad 3FR `Ss = 8`).
struct Le32MsbReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits_left: u32,
}

impl<'a> Le32MsbReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits_left: 0,
        }
    }

    #[cold]
    #[inline(never)]
    fn err_truncated(&self) -> ImgError {
        ImgError::malformed("truncated 3FR Ss=8 bitstream", Some(self.pos as u64))
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn refill(&mut self) {
        if self.bits_left <= 32
            && let Some(chunk) = self.data.get(self.pos..self.pos + 4)
        {
            let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            self.buf |= u64::from(word) << (32 - self.bits_left);
            self.pos += 4;
            self.bits_left += 32;
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_bit(&mut self) -> ImgResult<u8> {
        if self.bits_left == 0 {
            self.refill();
            if self.bits_left == 0 {
                return Err(self.err_truncated());
            }
        }
        let b = (self.buf >> 63) as u8;
        self.buf <<= 1;
        self.bits_left -= 1;
        Ok(b)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn decode_sym(&mut self, scan: &Ss8Scan) -> ImgResult<u8> {
        if self.bits_left < 12 {
            self.refill();
        }
        let entry = scan.fast[(self.buf >> 52) as usize];
        if entry != 0 {
            let len = u32::from(entry >> 8);
            if self.bits_left >= len {
                self.buf <<= len;
                self.bits_left -= len;
                return Ok((entry & 0xFF) as u8);
            }
            return Err(self.err_truncated());
        }
        scan.table.decode_with(|| self.read_bit())
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_diff(&mut self, k: u8) -> ImgResult<i32> {
        if k == 0 {
            return Ok(0);
        }
        let n = u32::from(k);
        if self.bits_left < n {
            self.refill();
            if self.bits_left < n {
                return Err(self.err_truncated());
            }
        }
        let raw = (self.buf >> (64 - n)) as i32;
        let neg_mask = !((self.buf as i64) >> 63) as i32;
        self.buf <<= n;
        self.bits_left -= n;
        let bias = (-1i32 << n) + 1;
        Ok(raw + (neg_mask & bias))
    }
}

fn decode_ss8_region(
    src: &[u8],
    scan: &Ss8Scan,
    sp: super::StripSpan,
    roi: Region,
    mask: u16,
    dst: &mut [u16],
) -> ImgResult<()> {
    let skip_rows = (sp.iy0 - sp.strip_y0) as usize;
    let take_rows = (sp.iy1 - sp.iy0) as usize;
    let roi_x = roi.x as usize;
    let roi_w = roi.w as usize;
    if !scan.width.is_multiple_of(2) {
        return Err(ImgError::malformed(
            "3FR LJPEG Ss=8 requires even image width",
            None,
        ));
    }
    let init = 1i32 << (scan.precision - 1);
    let mut br = Le32MsbReader::new(&src[scan.entropy_pos..]);
    let full_row = roi_x == 0 && roi_w == scan.width;
    let pairs = scan.width / 2;
    let end_row = skip_rows + take_rows;
    let roi_x_end = roi_x + roi_w;

    for y in 0..end_row {
        let mut p0 = init;
        let mut p1 = init;
        if y >= skip_rows && full_row {
            let row = &mut dst[(y - skip_rows) * roi_w..(y - skip_rows + 1) * roi_w];
            let (out_pairs, _) = row.as_chunks_mut::<2>();
            for slot in out_pairs {
                br.refill();
                let l0 = br.decode_sym(scan)?;
                let l1 = br.decode_sym(scan)?;
                br.refill();
                let d0 = br.read_diff(l0)?;
                let d1 = br.read_diff(l1)?;
                p0 = (p0 + d0) & 0xFFFF;
                p1 = (p1 + d1) & 0xFFFF;
                slot[0] = (p0 as u16) & mask;
                slot[1] = (p1 as u16) & mask;
            }
        } else if y >= skip_rows {
            let row = &mut dst[(y - skip_rows) * roi_w..(y - skip_rows + 1) * roi_w];
            for i in 0..pairs {
                br.refill();
                let l0 = br.decode_sym(scan)?;
                let l1 = br.decode_sym(scan)?;
                br.refill();
                let d0 = br.read_diff(l0)?;
                let d1 = br.read_diff(l1)?;
                p0 = (p0 + d0) & 0xFFFF;
                p1 = (p1 + d1) & 0xFFFF;
                let x = i * 2;
                if x >= roi_x && x < roi_x_end {
                    row[x - roi_x] = (p0 as u16) & mask;
                }
                if x + 1 >= roi_x && x + 1 < roi_x_end {
                    row[x + 1 - roi_x] = (p1 as u16) & mask;
                }
            }
        } else {
            for _ in 0..pairs {
                br.refill();
                let l0 = br.decode_sym(scan)?;
                let l1 = br.decode_sym(scan)?;
                let need = u32::from(l0) + u32::from(l1);
                if need > 0 {
                    if br.bits_left < need {
                        br.refill();
                        if br.bits_left < need {
                            return Err(br.err_truncated());
                        }
                    }
                    br.buf <<= need;
                    br.bits_left -= need;
                }
            }
        }
    }
    Ok(())
}

fn decode_ljpeg_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    strips: &[StripChunk],
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|s| s.rows), roi);
    let roi_payload = sum_byte_counts(spans.iter().map(|sp| strips[sp.idx].byte_count));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;
    let max_chunk = spans
        .iter()
        .map(|sp| strips[sp.idx].byte_count)
        .max()
        .unwrap_or(0);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_chunk))?;
    let px = alloc_px_count(out_bytes)?;
    let fw = full_w as usize;
    let rw = roi.w as usize;
    let mut out = Vec::new();
    for sp in spans {
        let s = strips[sp.idx];
        let buf = dctx.borrow_chunk(s.offset, s.byte_count)?;
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        if let Some(scan) = parse_ss8_header(&buf)? {
            if scan.width != fw || scan.height != s.rows as usize {
                return Err(ImgError::malformed(
                    format!(
                        "3FR LJPEG Ss=8 dimensions {}x{} do not match strip {}x{}",
                        scan.width, scan.height, fw, s.rows
                    ),
                    None,
                ));
            }
            decode_ss8_region(&buf, &scan, sp, roi, dctx.mask, &mut out[d0..d1])?;
        } else if roi.x == 0
            && roi.w == full_w
            && sp.iy0 == sp.strip_y0
            && sp.iy1 - sp.iy0 == s.rows
        {
            dctx.budget.check_alloc_bytes(
                out_bytes
                    .saturating_add(s.byte_count)
                    .saturating_add(ljpeg_row_scratch_bytes(full_w)),
            )?;
            ljpeg::decode_ljpeg_into(
                &buf,
                fw,
                s.rows as usize,
                dctx.mask,
                &mut out[d0..d1],
                dctx.budget,
            )?;
        } else {
            let strip_raw = u64::from(full_w)
                .saturating_mul(u64::from(s.rows))
                .saturating_mul(2);
            dctx.budget.check_alloc_bytes(
                out_bytes
                    .saturating_add(s.byte_count)
                    .saturating_add(strip_raw)
                    .saturating_add(ljpeg_row_scratch_bytes(full_w)),
            )?;
            let mut dec = vec![0u16; fw * s.rows as usize];
            ljpeg::decode_ljpeg_into(&buf, fw, s.rows as usize, dctx.mask, &mut dec, dctx.budget)?;
            copy_strip_rows(&dec, fw, sp, roi, dctx.mask, &mut out[d0..d1]);
        }
    }
    Ok(out)
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &ThreeFrPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let (samples, seek_tier) = match &plan.encoding {
        ThreeFrEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
        ),
        ThreeFrEncoding::Ljpeg(strips) => (
            decode_ljpeg_region(dctx, meta.width, strips, roi)?,
            if strips.len() > 1 {
                SeekTier::TierBStrip1D
            } else {
                SeekTier::TierCSequential
            },
        ),
    };
    build_roi_mosaic(meta, roi, samples, seek_tier)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: ThreeFrPlan,
    budget: &ResourceBudget,
    exec: RawExec<'_>,
) -> ImgResult<RawMosaicBuffer> {
    let dctx = DecodeCtx {
        source,
        budget,
        already_read: 0,
        mask: u16::MAX >> (16 - meta.bit_depth.bits()),
        exec,
    };
    decode_region(
        dctx,
        meta,
        &plan,
        Region::from_rect((0, 0, meta.width, meta.height))?,
    )
}

pub(super) fn decode_roi(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &ThreeFrPlan,
    rect: (u32, u32, u32, u32),
    already_read: u64,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let dctx = DecodeCtx {
        source,
        budget,
        already_read,
        mask: u16::MAX >> (16 - meta.bit_depth.bits()),
        exec: RawExec::SEQUENTIAL,
    };
    decode_region(dctx, meta, plan, Region::from_rect(rect)?)
}
