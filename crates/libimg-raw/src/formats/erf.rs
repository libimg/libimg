//! Clean-room Epson ERF container inspector and decoder (`R-D1` / `R-D1s` / `R-D1x`).
//!
//! Supports:
//! - Standard TIFF 6.0 / TIFF-EP `Photometric = 32803` (CFA) containers from Seiko Epson.
//! - `Compression = 32769` 12-bit 10-pixels-per-16-bytes packing (15 bytes of MSB-first
//!   packed 12-bit samples + 1 trailing padding byte per 10 pixels; `width % 10 == 0`),
//!   with exact sub-strip seekable row ROI, plus standard `Compression = 1` / `32769`
//!   packed layouts.
//! - `EPSON\0\x01\0` file-relative MakerNote: `0x020B`/`0x020C` active image width/height,
//!   `0x0401` per-channel `[R, G1, G2, B]` black level, and `0x0E80` white-balance `(R, B)`
//!   pair at byte offset `48..52` (scaled by `567 / 65536` and `431 / 65536`, verified
//!   against CC0-1.0 `R-D1` and `R-D1x` fixtures), plus EXIF `0xA001`, `0xA302`, `0xA431`,
//!   `0xA432`.

use libimg_core::{ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{ParsedIfd, TiffReaderCtx, read_u16_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata,
    DecodeCtx, ExifCommonMeta, RawExec, RawPlan, RawPlanKind, Region, StripChunk,
    TAG_BITS_PER_SAMPLE, TAG_CFA_PATTERN, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH,
    TAG_MAKER_NOTE, TiffWalk, alloc_px_count, build_roi_mosaic, check_mosaic_bytes, collect_strips,
    decode_packed_strips_region, intersecting_strips, read_active_area_ifd, read_cfa_pattern,
    read_common_meta, read_exif_common, read_exif_ifd, read_makernote_ifd_at,
    read_partial_crop_ifd, required_u32, rggb_to_bayer_quad, select_pack_format, select_raw_ifd,
    sum_byte_counts, validate_active_area, validate_bit_depth, validate_default_crop,
    wb_rgb_gains_to_neutral,
};

const TAG_EPSON_IMAGE_WIDTH: u16 = 0x020B;
const TAG_EPSON_IMAGE_HEIGHT: u16 = 0x020C;
const TAG_EPSON_BLACK_LEVEL: u16 = 0x0401;
const TAG_EPSON_CAMERA_INFO: u16 = 0x0E80;
const MAX_EPSON_INFO_BYTES: u64 = 1024;
const EPSON_MN_MAGIC: &[u8; 8] = b"EPSON\0\x01\0";

pub(super) struct ErfPlan {
    encoding: ErfEncoding,
}

enum ErfEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    /// 10 MSB-first 12-bit pixels packed into 15 bytes + 1 padding byte per 16-byte block.
    Packed12In16(Vec<StripChunk>),
}

impl ErfPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            ErfEncoding::Packed(s) => sum_byte_counts(s.iter().map(|(c, _)| c.byte_count)),
            ErfEncoding::Packed12In16(s) => sum_byte_counts(s.iter().map(|c| c.byte_count)),
        }
    }
}

#[derive(Default)]
struct EpsonMnMeta {
    black_rggb: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    crop_size: Option<[u32; 2]>,
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(ctx, walk, &[COMPRESSION_PACKED_RAW])?;
    let (width, height, bit_depth, compression, has_tiff_cfa, tiff_cfa, common, raw_aa, dng_crop) = {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();
        let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "ERF ImageWidth")?;
        let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "ERF ImageLength")?;
        let bps = ctx
            .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(12);
        let bit_depth = validate_bit_depth(bps, "ERF")?;
        let compression = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_UNCOMPRESSED);
        let has_tiff_cfa = raw_ifd.raw_tags.contains_key(&TAG_CFA_PATTERN)
            || ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN);
        let (tiff_cfa, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
        let common = read_common_meta(ctx, raw_ifd, ifd0)?;
        let raw_aa = read_active_area_ifd(ctx, raw_ifd, "ERF")?;
        let dng_crop = read_partial_crop_ifd(ctx, raw_ifd, "ERF")?;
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
    if !matches!(
        compression,
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW
    ) {
        return Err(ImgError::unsupported(
            format!("unsupported Epson ERF compression {compression}"),
            None,
        ));
    }

    let strips = collect_strips(ctx, &walk.ifds[raw_idx].1, width, height, raw_bytes, false)?;
    let chunks_inspected = u32::try_from(strips.len()).unwrap_or(u32::MAX);
    let is_10_in_16 = bit_depth.bits() == 12
        && width.is_multiple_of(10)
        && strips
            .iter()
            .all(|s| s.byte_count == (u64::from(width) / 10) * 16 * u64::from(s.rows));
    let encoding = if is_10_in_16 {
        ErfEncoding::Packed12In16(strips)
    } else {
        let packed_only = compression == COMPRESSION_PACKED_RAW;
        let mut packed = Vec::with_capacity(strips.len());
        for s in strips {
            let pack = select_pack_format(
                width,
                s.rows,
                bit_depth.bits(),
                ctx.big_endian,
                s.byte_count,
                packed_only,
            )?;
            packed.push((s, pack));
        }
        ErfEncoding::Packed(packed)
    };

    let (exif_meta, mn_meta) = read_erf_exif_and_mn(ctx, walk)?;
    let cfa_pattern = if has_tiff_cfa {
        tiff_cfa
    } else {
        exif_meta.cfa_pattern.unwrap_or(tiff_cfa)
    };
    let active_area = validate_active_area(raw_aa, width, height, "ERF")?;
    let vendor_crop = mn_meta.crop_size.and_then(|[cw, ch]| {
        let (al, at, aw, ah) =
            active_area.map_or((0, 0, width, height), |[t, l, b, r]| (l, t, r - l, b - t));
        (cw > 0 && ch > 0 && cw <= aw && ch <= ah).then_some([al, at, cw, ch])
    });
    let default_crop = validate_default_crop(
        dng_crop,
        vendor_crop,
        active_area,
        (width, height),
        "ERF",
        "Epson image size",
    )?;
    let black_level = common.black_level.or_else(|| {
        mn_meta
            .black_rggb
            .map(|q| rggb_to_bayer_quad(q, cfa_pattern))
    });

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Erf,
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
        black_level,
        white_level: common.white_level,
        as_shot_neutral: common.as_shot_neutral.or(mn_meta.as_shot_neutral),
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
        kind: RawPlanKind::Erf(ErfPlan { encoding }),
    })
}

fn read_erf_exif_and_mn<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<(ExifCommonMeta, EpsonMnMeta)> {
    let Some(exif) = read_exif_ifd(ctx, walk)? else {
        return Ok((ExifCommonMeta::default(), EpsonMnMeta::default()));
    };
    let exif_meta = read_exif_common(ctx, &exif, "ERF")?;
    let Some(mn_tag) = exif.raw_tags.get(&TAG_MAKER_NOTE) else {
        return Ok((exif_meta, EpsonMnMeta::default()));
    };
    if mn_tag.payload_bytes < 14 {
        return Ok((exif_meta, EpsonMnMeta::default()));
    }
    ctx.budget.check_metadata_bytes(mn_tag.payload_bytes)?;
    let mn_off = mn_tag.out_of_line_offset;
    let mut head = [0u8; 8];
    ctx.source.read_exact_at(mn_off, &mut head)?;
    if &head != EPSON_MN_MAGIC {
        return Ok((exif_meta, EpsonMnMeta::default()));
    }
    let ifd_off = mn_off
        .checked_add(8)
        .ok_or_else(|| ImgError::overflow("erf_mn_ifd_off", Some(mn_off), Some(8)))?;
    let mn_ifd = read_makernote_ifd_at(ctx, walk, ifd_off, ctx.big_endian, "ERF MakerNote")?;
    Ok((exif_meta, extract_epson_mn(ctx, &mn_ifd)?))
}

fn extract_epson_mn<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<EpsonMnMeta> {
    let mut out = EpsonMnMeta::default();
    if let Some(tag) = ifd.raw_tags.get(&TAG_EPSON_BLACK_LEVEL)
        && tag.count == 4
    {
        let vals = ctx.read_tag_u64_vec(tag)?;
        if vals.iter().all(|&v| v <= 65535) {
            out.black_rggb = Some([
                vals[0] as f32,
                vals[1] as f32,
                vals[2] as f32,
                vals[3] as f32,
            ]);
        }
    }
    if let (Some(w), Some(h)) = (
        ctx.optional_tag_u64(ifd, TAG_EPSON_IMAGE_WIDTH)?,
        ctx.optional_tag_u64(ifd, TAG_EPSON_IMAGE_HEIGHT)?,
    ) && let (Ok(cw), Ok(ch)) = (u32::try_from(w), u32::try_from(h))
    {
        out.crop_size = Some([cw, ch]);
    }
    if let Some(tag) = ifd.raw_tags.get(&TAG_EPSON_CAMERA_INFO)
        && (52..=MAX_EPSON_INFO_BYTES).contains(&tag.payload_bytes)
    {
        let bytes = ctx.read_tag_bytes(tag)?;
        let r_raw = read_u16_from(&bytes[48..50], ctx.big_endian);
        let b_raw = read_u16_from(&bytes[50..52], ctx.big_endian);
        if r_raw > 0 && b_raw > 0 {
            let r = (f32::from(r_raw) * 567.0) / 65536.0;
            let b = (f32::from(b_raw) * 431.0) / 65536.0;
            out.as_shot_neutral = wb_rgb_gains_to_neutral(r, 1.0, b);
        }
    }
    Ok(out)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn unpack_10_in_16_block(b: &[u8; 16]) -> [u16; 10] {
    [
        (u16::from(b[0]) << 4) | u16::from(b[1] >> 4),
        (u16::from(b[1] & 0x0F) << 8) | u16::from(b[2]),
        (u16::from(b[3]) << 4) | u16::from(b[4] >> 4),
        (u16::from(b[4] & 0x0F) << 8) | u16::from(b[5]),
        (u16::from(b[6]) << 4) | u16::from(b[7] >> 4),
        (u16::from(b[7] & 0x0F) << 8) | u16::from(b[8]),
        (u16::from(b[9]) << 4) | u16::from(b[10] >> 4),
        (u16::from(b[10] & 0x0F) << 8) | u16::from(b[11]),
        (u16::from(b[12]) << 4) | u16::from(b[13] >> 4),
        (u16::from(b[13] & 0x0F) << 8) | u16::from(b[14]),
    ]
}

fn decode_10_in_16_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    strips: &[StripChunk],
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let row_bytes = (u64::from(full_w) / 10) * 16;
    let spans = intersecting_strips(strips.iter().map(|s| s.rows), roi);
    let roi_payload = sum_byte_counts(
        spans
            .iter()
            .map(|sp| u64::from(sp.iy1 - sp.iy0) * row_bytes),
    );
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;
    let max_read = spans
        .iter()
        .map(|sp| u64::from(sp.iy1 - sp.iy0) * row_bytes)
        .max()
        .unwrap_or(0);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_read))?;
    let px = alloc_px_count(out_bytes)?;
    let stride = row_bytes as usize;
    let rw = roi.w as usize;
    let rx = roi.x as usize;
    let full_row = rx == 0 && roi.w == full_w;
    let b0 = rx / 10;
    let b1 = (rx + rw).div_ceil(10);
    let mut out = Vec::new();
    for sp in spans {
        let s = strips[sp.idx];
        let skip = u64::from(sp.iy0 - sp.strip_y0);
        let take = (sp.iy1 - sp.iy0) as usize;
        let off = s.offset + skip * row_bytes;
        let len = (take as u64) * row_bytes;
        let buf = dctx.borrow_chunk(off, len)?;
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let dst_y0 = (sp.iy0 - roi.y) as usize;
        for r in 0..take {
            let src_row = &buf[r * stride..(r + 1) * stride];
            let dst_row = &mut out[(dst_y0 + r) * rw..(dst_y0 + r + 1) * rw];
            let (blocks, _) = src_row.as_chunks::<16>();
            if full_row {
                let (dst_blocks, _) = dst_row.as_chunks_mut::<10>();
                for (blk, slot) in blocks.iter().zip(dst_blocks) {
                    *slot = unpack_10_in_16_block(blk);
                }
            } else {
                for (bi, blk) in blocks[b0..b1].iter().enumerate() {
                    let vals = unpack_10_in_16_block(blk);
                    let gx = (b0 + bi) * 10;
                    let lo = rx.saturating_sub(gx);
                    let hi = (rx + rw - gx).min(10);
                    let dx = gx + lo - rx;
                    dst_row[dx..dx + (hi - lo)].copy_from_slice(&vals[lo..hi]);
                }
            }
        }
    }
    Ok(out)
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &ErfPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let samples = match &plan.encoding {
        ErfEncoding::Packed(strips) => {
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?
        }
        ErfEncoding::Packed12In16(strips) => decode_10_in_16_region(dctx, meta.width, strips, roi)?,
    };
    build_roi_mosaic(meta, roi, samples, SeekTier::TierBStrip1D)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: ErfPlan,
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
    plan: &ErfPlan,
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
