//! Clean-room Fujifilm RAF container inspector and decoder.
//!
//! Supports:
//! - 108-byte RAF header (`"FUJIFILMCCD-RAW "` at `0..16`, camera string at `28..60`,
//!   JPEG offset/length at `84..92`, CFA header offset/length at `92..100`, CFA payload
//!   offset/length at `100..108`) plus optional `RAFCompression` `u32` BE at `108..112`
//!   (`0` = uncompressed; `2` = lossless and `3` = lossy return `UnsupportedFeature`).
//! - Big-endian CFA header TLV records: `0x0100` (`RawImageFullSize`), `0x0121`
//!   (`RawImageSize`), `0x0110` (`RawImageCropTopLeft`), `0x0111` (`RawImageCroppedSize`),
//!   `0x0131` (`XTransLayout`, 36 bytes `0=R, 1=G, 2=B` stored in reverse row-major order
//!   `raw[35 - i]`), and `0x2FF0` / `0x2000` (`WB_GRGBLevels` / `WB_GRGBLevelsAuto`).
//! - CFA payload either as an embedded TIFF container (`II*\0`/`MM\0*`, supporting
//!   uncompressed/packed `Compression` 1/32769 and LJPEG-92 `Compression` 7) or as raw
//!   unpacked 16-bit LE / packed 14-bit LE / packed 12-bit LE Bayer or 6×6 X-Trans data.

use libimg_core::{CfaPattern, ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, SafeCursor};

use crate::dng::{TiffReaderCtx, read_chunk_bytes, read_u16_from, read_u32_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, XTransPattern, unpack_packed_rows};

use super::{
    COMPRESSION_JPEG, COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED, CameraRawFormat,
    CameraRawMetadata, CropRect, RAF_MAGIC, RawPlan, RawPlanKind, StripChunk, SubSliceSource,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, build_mosaic,
    check_mosaic_bytes, collect_strips, crop_samples, decode_ljpeg_strips, decode_packed_strips,
    read_cfa_pattern, read_common_meta, select_pack_format, select_raw_ifd, shift_cfa_for_crop,
    validate_bit_depth, walk_tiff_ifds_seeded, wb_rgb_gains_to_neutral,
};

const RAF_HEADER_LEN: u64 = 108;
const TAG_RAF_FULL_SIZE: u16 = 0x0100;
const TAG_RAF_CROP_TOP_LEFT: u16 = 0x0110;
const TAG_RAF_CROPPED_SIZE: u16 = 0x0111;
const TAG_RAF_IMAGE_SIZE: u16 = 0x0121;
const TAG_RAF_XTRANS_LAYOUT: u16 = 0x0131;
const TAG_RAF_WB_AUTO: u16 = 0x2000;
const TAG_RAF_WB_GRGB: u16 = 0x2FF0;

pub(super) struct RafPlan {
    sensor_w: u32,
    sensor_h: u32,
    crop: Option<CropRect>,
    cfa_offset: u64,
    cfa_length: u64,
    encoding: RafEncoding,
}

impl RafPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            RafEncoding::Raw(_) => self.cfa_length,
            RafEncoding::TiffPacked(strips) => {
                super::sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
            RafEncoding::TiffLjpeg(strips) => {
                super::sum_byte_counts(strips.iter().map(|s| s.byte_count))
            }
        }
    }
}

enum RafEncoding {
    Raw(RawPackFormat),
    TiffPacked(Vec<(StripChunk, RawPackFormat)>),
    TiffLjpeg(Vec<StripChunk>),
}

#[derive(Default)]
struct RafCfaHeader {
    entry_count: u32,
    full_size: Option<(u32, u32)>,
    image_size: Option<(u32, u32)>,
    crop_top_left: Option<(u32, u32)>,
    cropped_size: Option<(u32, u32)>,
    xtrans: Option<XTransPattern>,
    wb_grgb: Option<[f32; 3]>,
    wb_auto: Option<[f32; 3]>,
}

pub(super) fn inspect<S: ByteSource + ?Sized>(
    source: &S,
    hdr_prefix: [u8; 8],
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let source_len = source.len();
    if let Some(len) = source_len
        && len < RAF_HEADER_LEN
    {
        return Err(ImgError::malformed_bounds(
            "Fujifilm RAF container smaller than 108-byte header",
            Some(0),
            RAF_HEADER_LEN,
            len,
        ));
    }
    let mut hdr = [0u8; RAF_HEADER_LEN as usize];
    hdr[..8].copy_from_slice(&hdr_prefix);
    source.read_exact_at(8, &mut hdr[8..])?;
    if &hdr[0..16] != RAF_MAGIC {
        return Err(ImgError::malformed(
            "invalid Fujifilm RAF magic (expected \"FUJIFILMCCD-RAW \")",
            Some(0),
        ));
    }

    let model_raw = hdr[28..60].split(|&b| b == 0).next().unwrap_or(&[]);
    let model_str = String::from_utf8_lossy(model_raw).trim().to_owned();
    let header_model = (!model_str.is_empty()).then_some(model_str);

    let jpeg_off = u64::from(u32::from_be_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]));
    let jpeg_len = u64::from(u32::from_be_bytes([hdr[88], hdr[89], hdr[90], hdr[91]]));
    let meta_off = u64::from(u32::from_be_bytes([hdr[92], hdr[93], hdr[94], hdr[95]]));
    let meta_len = u64::from(u32::from_be_bytes([hdr[96], hdr[97], hdr[98], hdr[99]]));
    let cfa_off = u64::from(u32::from_be_bytes([hdr[100], hdr[101], hdr[102], hdr[103]]));
    let cfa_len = u64::from(u32::from_be_bytes([hdr[104], hdr[105], hdr[106], hdr[107]]));

    if jpeg_len > 0 {
        validate_raf_section(
            "JPEG preview",
            jpeg_off,
            jpeg_len,
            source_len,
            false,
            budget,
        )?;
    }
    if meta_len < 4 {
        return Err(ImgError::malformed_bounds(
            "RAF CFA header length must be at least 4 bytes",
            Some(96),
            4,
            meta_len,
        ));
    }
    validate_raf_section("CFA header", meta_off, meta_len, source_len, true, budget)?;
    budget.check_metadata_bytes(meta_len)?;
    if cfa_len == 0 {
        return Err(ImgError::malformed(
            "RAF CFA payload length must be non-zero",
            Some(104),
        ));
    }
    validate_raf_section("CFA payload", cfa_off, cfa_len, source_len, true, budget)?;

    // Optional RAFCompression u32 BE at offset 108..112 when no section starts before 112.
    let min_section = [
        (jpeg_len > 0).then_some(jpeg_off),
        Some(meta_off),
        Some(cfa_off),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or(RAF_HEADER_LEN);
    if min_section >= 112 && source_len.is_none_or(|len| len >= 112) {
        let mut comp_buf = [0u8; 4];
        source.read_exact_at(108, &mut comp_buf)?;
        let raf_comp = u32::from_be_bytes(comp_buf);
        if matches!(raf_comp, 2 | 3) {
            return Err(ImgError::unsupported(
                format!(
                    "Fujifilm RAF compressed bitstream (RAFCompression={raf_comp}) is not supported"
                ),
                Some(108),
            ));
        }
    }

    let meta_buf = read_chunk_bytes(source, meta_off, meta_len, budget)?;
    let cfa_hdr = parse_cfa_header(&meta_buf, budget)?;
    let hdr_dims = cfa_hdr.full_size.or(cfa_hdr.image_size);
    if let Some((w, h)) = hdr_dims {
        check_mosaic_bytes(w, h, budget)?;
    }

    // Peek CFA payload head to detect an embedded TIFF container (`II*\0` / `MM\0*`).
    // Skip the peek when `cfa_len` already matches an exact raw packed/unpacked geometry
    // for the declared CFA header dimensions: this avoids both misclassifying raw pixel
    // bytes starting with `II*\0`/`MM\0*` and double-reading `cfa_off..+8` on decode.
    let matches_exact_raw =
        hdr_dims.is_some_and(|(w, h)| select_raf_raw_pack(w, h, cfa_len).is_ok());
    let mut is_embedded_tiff = None;
    if cfa_len >= 8 && !matches_exact_raw {
        let mut probe = [0u8; 8];
        match source.read_exact_at(cfa_off, &mut probe) {
            Ok(()) => match &probe[0..4] {
                [b'I', b'I', 0x2A, 0x00] => is_embedded_tiff = Some((false, probe)),
                [b'M', b'M', 0x00, 0x2A] => is_embedded_tiff = Some((true, probe)),
                _ => {}
            },
            Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                ..
            }) if source_len.is_none() => {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::UnexpectedEof,
                    message: "RAF CFA payload starts past prefix".to_owned(),
                    offset: Some(cfa_off),
                });
            }
            Err(err) => return Err(err),
        }
    }

    let mut total_meta_bytes = meta_len;
    let (
        sensor_w,
        sensor_h,
        bit_depth,
        base_cfa,
        base_xtrans,
        compression,
        encoding,
        frames,
        chunks_inspected,
        tiff_meta,
    ) = if let Some((big_endian, probe)) = is_embedded_tiff {
        budget.check_depth(1)?;
        let ver = read_u16_from(&probe[2..4], big_endian);
        if ver != 42 {
            return Err(ImgError::malformed(
                format!("invalid RAF embedded TIFF version {ver}"),
                Some(cfa_off + 2),
            ));
        }
        let first_ifd = u64::from(read_u32_from(&probe[4..8], big_endian));
        let sub = SubSliceSource::new(source, cfa_off, cfa_len);
        let ctx = TiffReaderCtx {
            source: &sub as &dyn ByteSource,
            header_bytes: 8,
            source_len: Some(cfa_len),
            big_endian,
            is_bigtiff: false,
            budget,
        };
        // Seed depth=1 (embedded inside RAF) and prior CFA-header entry/metadata totals
        // so cumulative recursion, IFD-entry, and metadata budgets apply during the walk.
        let walk = walk_tiff_ifds_seeded(&ctx, first_ifd, 1, cfa_hdr.entry_count, meta_len)?;
        total_meta_bytes = walk.metadata_bytes;
        let raw_idx = select_raw_ifd(&ctx, &walk, &[COMPRESSION_PACKED_RAW, COMPRESSION_JPEG])?;
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();

        let tw = ctx
            .optional_tag_u64(raw_ifd, TAG_IMAGE_WIDTH)?
            .and_then(|v| u32::try_from(v).ok());
        let th = ctx
            .optional_tag_u64(raw_ifd, TAG_IMAGE_LENGTH)?
            .and_then(|v| u32::try_from(v).ok());
        let (sw, sh) = match (tw, th, hdr_dims) {
            (Some(w), Some(h), _) => (w, h),
            (_, _, Some(d)) => d,
            _ => {
                return Err(ImgError::malformed(
                    "RAF embedded TIFF missing ImageWidth/ImageLength",
                    Some(cfa_off),
                ));
            }
        };
        let raw_bytes = check_mosaic_bytes(sw, sh, budget)?;
        let bps = ctx
            .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(14);
        let bd = validate_bit_depth(bps, "RAF")?;
        let comp = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_UNCOMPRESSED);
        let (enc, chunks) = match comp {
            COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW => {
                let strips = collect_strips(&ctx, raw_ifd, sw, sh, raw_bytes, false)?;
                let packed_only = comp == COMPRESSION_PACKED_RAW;
                let mut packed = Vec::with_capacity(strips.len());
                for s in strips {
                    let pack = select_pack_format(
                        sw,
                        s.rows,
                        bd.bits(),
                        big_endian,
                        s.byte_count,
                        packed_only,
                    )?;
                    packed.push((s, pack));
                }
                let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                (RafEncoding::TiffPacked(packed), n)
            }
            COMPRESSION_JPEG => {
                let strips = collect_strips(&ctx, raw_ifd, sw, sh, raw_bytes, true)?;
                let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
                (RafEncoding::TiffLjpeg(strips), n)
            }
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported RAF embedded TIFF compression {other}"),
                    Some(cfa_off),
                ));
            }
        };
        let (cfa, xp) = if let Some(xp) = cfa_hdr.xtrans {
            (CfaPattern::XTrans6x6, Some(xp))
        } else {
            read_cfa_pattern(&ctx, raw_ifd, ifd0, true)?
        };
        let common = read_common_meta(&ctx, raw_ifd, ifd0)?;
        (
            sw,
            sh,
            bd,
            cfa,
            xp,
            comp as u32,
            enc,
            walk.frames,
            chunks,
            Some(common),
        )
    } else {
        let (sw, sh) = hdr_dims.ok_or_else(|| {
            ImgError::malformed(
                "RAF CFA header missing RawImageFullSize (0x0100) / RawImageSize (0x0121)",
                Some(meta_off),
            )
        })?;
        check_mosaic_bytes(sw, sh, budget)?;
        let pack = select_raf_raw_pack(sw, sh, cfa_len)?;
        let bd = pack.bit_depth()?;
        let (cfa, xp) = match cfa_hdr.xtrans {
            Some(xp) => (CfaPattern::XTrans6x6, Some(xp)),
            None => (CfaPattern::Rggb, None),
        };
        (
            sw,
            sh,
            bd,
            cfa,
            xp,
            1u32,
            RafEncoding::Raw(pack),
            1u32,
            1u32,
            None,
        )
    };

    let sensor_raw_bytes = check_mosaic_bytes(sensor_w, sensor_h, budget)?;
    let crop = match (cfa_hdr.crop_top_left, cfa_hdr.cropped_size) {
        (Some((top, left)), Some((ch, cw))) => {
            if cw == 0 || ch == 0 {
                return Err(ImgError::malformed(
                    "RAF cropped dimensions must be non-zero",
                    None,
                ));
            }
            let right = left
                .checked_add(cw)
                .ok_or_else(|| ImgError::overflow("raf_crop_right", None, None))?;
            let bottom = top
                .checked_add(ch)
                .ok_or_else(|| ImgError::overflow("raf_crop_bottom", None, None))?;
            if right > sensor_w || bottom > sensor_h {
                return Err(ImgError::malformed(
                    format!(
                        "RAF crop ({left},{top})+{cw}x{ch} exceeds sensor {sensor_w}x{sensor_h}"
                    ),
                    None,
                ));
            }
            let c = CropRect {
                left,
                top,
                width: cw,
                height: ch,
            };
            if left != 0 || top != 0 || cw != sensor_w || ch != sensor_h {
                let crop_bytes = check_mosaic_bytes(cw, ch, budget)?;
                budget.check_alloc_bytes(sensor_raw_bytes.saturating_add(crop_bytes))?;
            }
            Some(c)
        }
        _ => None,
    };

    let (out_w, out_h) = match crop {
        Some(c) => (c.width, c.height),
        None => (sensor_w, sensor_h),
    };
    let (cfa_pattern, xtrans_pattern) = match crop {
        Some(c) => shift_cfa_for_crop(base_cfa, base_xtrans, c)?,
        None => (base_cfa, base_xtrans),
    };

    let raf_wb = cfa_hdr.wb_grgb.or(cfa_hdr.wb_auto);
    let (
        make,
        model,
        unique_camera_model,
        orientation,
        black_level,
        white_level,
        as_shot_neutral,
        color_matrix_1,
        calibration_illuminant1,
    ) = if let Some(tm) = tiff_meta {
        (
            tm.make.or_else(|| Some("FUJIFILM".to_owned())),
            tm.model.or(header_model),
            tm.unique_camera_model,
            tm.orientation,
            // Embedded TIFF/DNG 50714/50717 quads follow DNG's ActiveArea-anchored
            // convention (relative to the cropped/shifted CFA origin), so keep unshifted.
            tm.black_level,
            tm.white_level,
            tm.as_shot_neutral.or(raf_wb),
            tm.color_matrix_1,
            tm.calibration_illuminant1,
        )
    } else {
        (
            Some("FUJIFILM".to_owned()),
            header_model,
            None,
            None,
            None,
            None,
            raf_wb,
            None,
            None,
        )
    };

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Raf,
        width: out_w,
        height: out_h,
        bit_depth,
        cfa_pattern,
        xtrans_pattern,
        compression,
        make,
        model,
        unique_camera_model,
        orientation,
        black_level,
        white_level,
        as_shot_neutral,
        color_matrix_1,
        calibration_illuminant1,
        active_area: None,
        default_crop: None,
        estimated_live_bytes: sensor_raw_bytes,
        metadata_bytes: total_meta_bytes,
        frames,
        chunks_inspected,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Raf(RafPlan {
            sensor_w,
            sensor_h,
            crop,
            cfa_offset: cfa_off,
            cfa_length: cfa_len,
            encoding,
        }),
    })
}

fn validate_raf_section(
    name: &str,
    offset: u64,
    length: u64,
    source_len: Option<u64>,
    check_alloc: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if offset < RAF_HEADER_LEN {
        return Err(ImgError::malformed_bounds(
            format!("RAF {name} offset overlaps 108-byte header"),
            Some(offset),
            RAF_HEADER_LEN,
            offset,
        ));
    }
    budget.check_chunk_bytes(length)?;
    if check_alloc {
        budget.check_alloc_bytes(length)?;
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| ImgError::overflow("raf_section_end", Some(offset), Some(length)))?;
    if let Some(total) = source_len
        && end > total
    {
        return Err(ImgError::malformed_bounds(
            format!("RAF {name} extends past end of container"),
            Some(offset),
            total,
            end,
        ));
    }
    Ok(())
}

fn parse_cfa_header(buf: &[u8], budget: &ResourceBudget) -> ImgResult<RafCfaHeader> {
    let mut cur = SafeCursor::new(buf);
    let count = cur.read_u32_be()?;
    budget.check_ifd_entries(count)?;
    let mut out = RafCfaHeader {
        entry_count: count,
        ..RafCfaHeader::default()
    };
    for _ in 0..count {
        let tag = cur.read_u16_be()?;
        let len = usize::from(cur.read_u16_be()?);
        let val = cur.read_bytes(len)?;
        match tag {
            TAG_RAF_FULL_SIZE
            | TAG_RAF_IMAGE_SIZE
            | TAG_RAF_CROP_TOP_LEFT
            | TAG_RAF_CROPPED_SIZE => {
                if len != 4 {
                    return Err(ImgError::malformed_bounds(
                        format!("RAF tag 0x{tag:04X} must be 4 bytes"),
                        None,
                        4,
                        len as u64,
                    ));
                }
                let a = u32::from(u16::from_be_bytes([val[0], val[1]]));
                let b = u32::from(u16::from_be_bytes([val[2], val[3]]));
                match tag {
                    TAG_RAF_FULL_SIZE => out.full_size = Some((b, a)),
                    TAG_RAF_IMAGE_SIZE => out.image_size = Some((b, a)),
                    TAG_RAF_CROP_TOP_LEFT => out.crop_top_left = Some((a, b)),
                    _ => out.cropped_size = Some((a, b)),
                }
            }
            TAG_RAF_XTRANS_LAYOUT => {
                if len != 36 {
                    return Err(ImgError::malformed_bounds(
                        "RAF XTransLayout (0x0131) must be 36 bytes",
                        None,
                        36,
                        len as u64,
                    ));
                }
                // RAF stores the 6x6 X-Trans tile in reverse row-major order.
                let mut rev = [0u8; 36];
                for (i, dst) in rev.iter_mut().enumerate() {
                    *dst = val[35 - i];
                }
                out.xtrans = Some(XTransPattern::from_rgb_bytes(&rev)?);
            }
            TAG_RAF_WB_GRGB | TAG_RAF_WB_AUTO if len >= 8 => {
                let g1 = f32::from(u16::from_be_bytes([val[0], val[1]]));
                let r = f32::from(u16::from_be_bytes([val[2], val[3]]));
                let g2 = f32::from(u16::from_be_bytes([val[4], val[5]]));
                let b = f32::from(u16::from_be_bytes([val[6], val[7]]));
                let wb = wb_rgb_gains_to_neutral(r, 0.5 * (g1 + g2), b);
                if tag == TAG_RAF_WB_GRGB {
                    out.wb_grgb = wb;
                } else {
                    out.wb_auto = wb;
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn select_raf_raw_pack(width: u32, height: u32, cfa_len: u64) -> ImgResult<RawPackFormat> {
    let candidates = [
        RawPackFormat::Unpacked16Le { bit_depth: 16 },
        RawPackFormat::Packed14Le,
        RawPackFormat::Packed12Le,
    ];
    let mut expected_16 = 0u64;
    for (idx, pack) in candidates.into_iter().enumerate() {
        let bytes = (pack.min_row_bytes(width)? as u64)
            .checked_mul(u64::from(height))
            .ok_or_else(|| ImgError::overflow("raf_raw_bytes", None, None))?;
        if idx == 0 {
            expected_16 = bytes;
        }
        if cfa_len == bytes {
            return Ok(pack);
        }
    }
    Err(ImgError::malformed_bounds(
        "RAF CFA payload size does not match unpacked 16-bit or packed 12/14-bit geometry",
        None,
        expected_16,
        cfa_len,
    ))
}

pub(super) fn decode<S: ByteSource + ?Sized>(
    source: &S,
    meta: &CameraRawMetadata,
    plan: RafPlan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let mask = u16::MAX >> (16 - meta.bit_depth.bits());
    let (samples, seek_tier) = match plan.encoding {
        RafEncoding::Raw(pack) => {
            let raw_bytes = check_mosaic_bytes(plan.sensor_w, plan.sensor_h, budget)?;
            budget.check_bytes_read(plan.cfa_length)?;
            budget.check_alloc_bytes(raw_bytes.saturating_add(plan.cfa_length))?;
            let px = usize::try_from(raw_bytes / 2)
                .map_err(|_| ImgError::overflow("raf_pixels_usize", Some(raw_bytes / 2), None))?;
            let buf = read_chunk_bytes(source, plan.cfa_offset, plan.cfa_length, budget)?;
            let mut out = Vec::with_capacity(px);
            let stride = pack.min_row_bytes(plan.sensor_w)?;
            unpack_packed_rows(
                &buf,
                plan.sensor_w as usize,
                plan.sensor_h as usize,
                pack,
                stride,
                &mut out,
            )?;
            (out, SeekTier::TierBStrip1D)
        }
        RafEncoding::TiffPacked(strips) => {
            let sub = SubSliceSource::new(source, plan.cfa_offset, plan.cfa_length);
            (
                decode_packed_strips(
                    &sub as &dyn ByteSource,
                    plan.sensor_w,
                    plan.sensor_h,
                    &strips,
                    budget,
                )?,
                SeekTier::TierBStrip1D,
            )
        }
        RafEncoding::TiffLjpeg(strips) => {
            let sub = SubSliceSource::new(source, plan.cfa_offset, plan.cfa_length);
            (
                decode_ljpeg_strips(
                    &sub as &dyn ByteSource,
                    plan.sensor_w,
                    plan.sensor_h,
                    &strips,
                    mask,
                    budget,
                )?,
                SeekTier::TierCSequential,
            )
        }
    };
    let cropped = crop_samples(samples, plan.sensor_w, plan.sensor_h, plan.crop, budget)?;
    build_mosaic(meta, cropped, seek_tier, None)
}
