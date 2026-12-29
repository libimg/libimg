//! Clean-room Minolta / Konica Minolta MRW container inspector and decoder.
//!
//! Supports:
//! - `\0MRM` big-endian block container header with bounded traversal of `\0PRD`
//!   (picture raw dimensions, storage method `0x52` unpacked 16-bit BE and `0x59` packed
//!   12-bit MSB-first, Bayer pattern `0x0001` RGGB / `0x0004` GBRG), `\0WBG` (4-channel
//!   `[R, G1, G2, B]` white-balance gains with `1 << (6 + code)` denominators), and `\0TTW`
//!   (embedded standard TIFF container walked via [`SubSliceSource`] + [`walk_tiff_ifds`]
//!   with full `CycleGuard` and [`ResourceBudget`] enforcement).
//! - Unknown blocks (e.g. `\0RIF`, `\0PAD`) are bounds-checked and skipped without reading.
//! - Reuses [`decode_packed_strips_region`] for exact seekable row ROI.

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{TiffReaderCtx, read_u16_from, read_u32_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    CameraRawFormat, CameraRawMetadata, ChunkBoundsSpec, CommonMeta, DecodeCtx, ExifCommonMeta,
    RawExec, RawPlan, RawPlanKind, Region, StripChunk, SubSliceSource, build_roi_mosaic,
    check_mosaic_bytes, decode_packed_strips_region, read_common_meta, read_exif_common,
    read_exif_ifd, validate_bit_depth, validate_default_crop, validate_raw_chunk, walk_tiff_ifds,
    wb_rgb_gains_to_neutral,
};

const MAX_MRW_BLOCKS: u32 = 64;
const PRD_LEN: u64 = 24;
const WBG_LEN: u64 = 12;
const MRW_STORAGE_UNPACKED: u8 = 0x52;
const MRW_STORAGE_PACKED: u8 = 0x59;

pub(super) struct MrwPlan {
    strip: StripChunk,
    pack: RawPackFormat,
}

impl MrwPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        self.strip.byte_count
    }
}

struct PrdInfo {
    raw_w: u32,
    raw_h: u32,
    img_w: u32,
    img_h: u32,
    pixel_bits: u8,
    storage: u8,
    pack: RawPackFormat,
    cfa: CfaPattern,
}

pub(super) fn inspect(
    source: &dyn ByteSource,
    hdr: [u8; 8],
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let mrm_len = u64::from(u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
    budget.check_metadata_bytes(mrm_len)?;
    let data_offset = 8u64
        .checked_add(mrm_len)
        .ok_or_else(|| ImgError::overflow("mrw_data_offset", Some(8), Some(mrm_len)))?;
    let source_len = source.len();
    if let Some(total) = source_len
        && data_offset > total
    {
        return Err(ImgError::malformed_bounds(
            "MRW MRM header extends past end of container",
            Some(4),
            total,
            data_offset,
        ));
    }

    let mut pos = 8u64;
    let mut blocks = 0u32;
    let mut prd: Option<PrdInfo> = None;
    let mut wbg_neutral: Option<[f32; 3]> = None;
    let mut ttw_span: Option<(u64, u64)> = None;
    let mut bhdr = [0u8; 8];

    while pos < data_offset {
        if blocks >= MAX_MRW_BLOCKS {
            return Err(ImgError::malformed_bounds(
                "MRW header exceeds maximum block count",
                Some(pos),
                u64::from(MAX_MRW_BLOCKS),
                u64::from(blocks + 1),
            ));
        }
        if data_offset - pos < 8 {
            return Err(ImgError::malformed_bounds(
                "truncated MRW block header",
                Some(pos),
                8,
                data_offset - pos,
            ));
        }
        source.read_exact_at(pos, &mut bhdr)?;
        blocks += 1;
        let blen = u64::from(u32::from_be_bytes([bhdr[4], bhdr[5], bhdr[6], bhdr[7]]));
        let body_off = pos + 8;
        let next = body_off
            .checked_add(blen)
            .ok_or_else(|| ImgError::overflow("mrw_block_end", Some(body_off), Some(blen)))?;
        if next > data_offset {
            return Err(ImgError::malformed_bounds(
                "MRW block exceeds MRM header bounds",
                Some(pos),
                data_offset - body_off,
                blen,
            ));
        }
        match &bhdr[0..4] {
            b"\0PRD" => {
                if prd.is_some() {
                    return Err(ImgError::malformed("duplicate MRW PRD block", Some(pos)));
                }
                if blen < PRD_LEN {
                    return Err(ImgError::malformed_bounds(
                        "MRW PRD block shorter than 24 bytes",
                        Some(pos),
                        PRD_LEN,
                        blen,
                    ));
                }
                let mut buf = [0u8; PRD_LEN as usize];
                source.read_exact_at(body_off, &mut buf)?;
                prd = Some(parse_prd(&buf, pos)?);
            }
            b"\0WBG" if wbg_neutral.is_none() => {
                if blen < WBG_LEN {
                    return Err(ImgError::malformed_bounds(
                        "MRW WBG block shorter than 12 bytes",
                        Some(pos),
                        WBG_LEN,
                        blen,
                    ));
                }
                let mut buf = [0u8; WBG_LEN as usize];
                source.read_exact_at(body_off, &mut buf)?;
                wbg_neutral = parse_wbg(&buf);
            }
            b"\0TTW" if ttw_span.is_none() && blen >= 8 => {
                ttw_span = Some((body_off, blen));
            }
            _ => {}
        }
        pos = next;
    }

    let prd = prd.ok_or_else(|| ImgError::malformed("MRW container missing PRD block", Some(0)))?;
    let bit_depth = validate_bit_depth(u64::from(prd.pixel_bits), "MRW")?;
    let raw_bytes = check_mosaic_bytes(prd.raw_w, prd.raw_h, budget)?;
    let row_bytes = prd.pack.min_row_bytes(prd.raw_w)? as u64;
    let payload_bytes = row_bytes
        .checked_mul(u64::from(prd.raw_h))
        .ok_or_else(|| ImgError::overflow("mrw_payload_bytes", Some(row_bytes), None))?;
    validate_raw_chunk(
        data_offset,
        payload_bytes,
        &ChunkBoundsSpec {
            header_bytes: 8,
            source_len,
            expected_raw_bytes: raw_bytes,
            total_image_raw_bytes: raw_bytes,
            is_compressed: false,
        },
        budget,
    )?;

    let (common, exif_meta, ttw_meta_bytes, frames) = match ttw_span {
        Some((off, len)) => read_ttw(source, off, len, budget)?,
        None => (None, ExifCommonMeta::default(), 0, 1),
    };
    let metadata_bytes = mrm_len.max(ttw_meta_bytes);
    budget.check_metadata_bytes(metadata_bytes)?;

    let vendor_crop = (prd.img_w > 0
        && prd.img_h > 0
        && prd.img_w <= prd.raw_w
        && prd.img_h <= prd.raw_h
        && (prd.img_w < prd.raw_w || prd.img_h < prd.raw_h))
        .then_some([0, 0, prd.img_w, prd.img_h]);
    let default_crop = validate_default_crop(
        None,
        vendor_crop,
        None,
        (prd.raw_w, prd.raw_h),
        "MRW",
        "Minolta PRD image size",
    )?;

    let (
        make,
        model,
        unique_camera_model,
        orientation,
        black_level,
        white_level,
        tiff_neutral,
        color_matrix_1,
        calibration_illuminant1,
    ) = match common {
        Some(c) => (
            c.make,
            c.model,
            c.unique_camera_model,
            c.orientation,
            c.black_level,
            c.white_level,
            c.as_shot_neutral,
            c.color_matrix_1,
            c.calibration_illuminant1,
        ),
        None => (None, None, None, None, None, None, None, None, None),
    };

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Mrw,
        width: prd.raw_w,
        height: prd.raw_h,
        bit_depth,
        cfa_pattern: prd.cfa,
        xtrans_pattern: None,
        compression: u32::from(prd.storage),
        make,
        model,
        unique_camera_model,
        orientation,
        black_level,
        white_level,
        as_shot_neutral: tiff_neutral.or(wbg_neutral),
        color_matrix_1,
        calibration_illuminant1,
        active_area: None,
        default_crop,
        serial_number: exif_meta.serial_number,
        color_space: exif_meta.color_space,
        lens_info: exif_meta.lens_info,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: raw_bytes,
        metadata_bytes,
        frames: frames.max(1),
        chunks_inspected: 1,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Mrw(MrwPlan {
            strip: StripChunk {
                rows: prd.raw_h,
                offset: data_offset,
                byte_count: payload_bytes,
            },
            pack: prd.pack,
        }),
    })
}

fn parse_prd(buf: &[u8; 24], off: u64) -> ImgResult<PrdInfo> {
    let raw_h = u32::from(u16::from_be_bytes([buf[8], buf[9]]));
    let raw_w = u32::from(u16::from_be_bytes([buf[10], buf[11]]));
    let img_h = u32::from(u16::from_be_bytes([buf[12], buf[13]]));
    let img_w = u32::from(u16::from_be_bytes([buf[14], buf[15]]));
    let data_bits = buf[16];
    let pixel_bits = buf[17];
    let storage = buf[18];
    let pack = match (storage, data_bits, pixel_bits) {
        (MRW_STORAGE_UNPACKED, 16, 12 | 14 | 16) => RawPackFormat::Unpacked16Be {
            bit_depth: pixel_bits,
        },
        (MRW_STORAGE_PACKED, 12, 12) => RawPackFormat::Packed12Be,
        _ => {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported MRW PRD storage=0x{storage:02X} data_bits={data_bits} pixel_bits={pixel_bits}"
                ),
                Some(off),
            ));
        }
    };
    let bayer = u16::from_be_bytes([buf[22], buf[23]]);
    let cfa = match bayer {
        0x0001 => CfaPattern::Rggb,
        0x0004 => CfaPattern::Gbrg,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported MRW PRD Bayer pattern 0x{other:04X}"),
                Some(off),
            ));
        }
    };
    Ok(PrdInfo {
        raw_w,
        raw_h,
        img_w,
        img_h,
        pixel_bits,
        storage,
        pack,
        cfa,
    })
}

fn parse_wbg(buf: &[u8; 12]) -> Option<[f32; 3]> {
    let mut gains = [0.0f32; 4];
    for i in 0..4 {
        let code = buf[i];
        if code > 4 {
            return None;
        }
        let denom = (1u32 << (6 + u32::from(code))) as f32;
        let num = u16::from_be_bytes([buf[4 + i * 2], buf[5 + i * 2]]);
        if num == 0 {
            return None;
        }
        gains[i] = f32::from(num) / denom;
    }
    let g = 0.5 * (gains[1] + gains[2]);
    wb_rgb_gains_to_neutral(gains[0], g, gains[3])
}

fn read_ttw(
    source: &dyn ByteSource,
    off: u64,
    len: u64,
    budget: &ResourceBudget,
) -> ImgResult<(Option<CommonMeta>, ExifCommonMeta, u64, u32)> {
    let sub = SubSliceSource::new(source, off, len);
    let mut thdr = [0u8; 8];
    sub.read_exact_at(0, &mut thdr)?;
    let big_endian = match &thdr[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => {
            return Err(ImgError::malformed(
                "MRW TTW invalid TIFF byte order",
                Some(off),
            ));
        }
    };
    let version = read_u16_from(&thdr[2..4], big_endian);
    if version != 42 {
        return Err(ImgError::malformed(
            format!("MRW TTW invalid TIFF magic 0x{version:04X}"),
            Some(off + 2),
        ));
    }
    let first_ifd = u64::from(read_u32_from(&thdr[4..8], big_endian));
    let ctx = TiffReaderCtx {
        source: &sub as &dyn ByteSource,
        header_bytes: 8,
        source_len: sub.len(),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    let common = {
        let ifd0 = walk.ifd0();
        read_common_meta(&ctx, ifd0, ifd0)?
    };
    let exif_meta = match read_exif_ifd(&ctx, &mut walk)? {
        Some(exif) => read_exif_common(&ctx, &exif, "MRW")?,
        None => ExifCommonMeta::default(),
    };
    Ok((Some(common), exif_meta, walk.metadata_bytes, walk.frames))
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &MrwPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let strips = [(plan.strip, plan.pack)];
    let samples = decode_packed_strips_region(dctx, meta.width, meta.height, &strips, roi)?;
    build_roi_mosaic(meta, roi, samples, SeekTier::TierBStrip1D)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: MrwPlan,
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
    plan: &MrwPlan,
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
