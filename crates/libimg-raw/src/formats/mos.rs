//! Clean-room Leaf MOS container inspector and decoder.
//!
//! Supports:
//! - Standard TIFF 6.0 containers carrying Leaf `PKTS` metadata tag `0x8606` (`34310`)
//!   with `Compression = 99` (ITU-T T.81 lossless JPEG-92 with `DRI` restart markers and
//!   `0`-based `SOF3` / `1`-based `SOS` component IDs) or `Compression = 1` (uncompressed /
//!   packed 12/14/16-bit).
//! - Bounded, depth-limited range-read traversal of `0x8606` `PKTS` records (skipping
//!   embedded preview blobs without reading them) to extract `NeutObj_neutrals`
//!   (`as_shot_neutral`), `CaptProf_serial_number`, `CaptProf_image_bounds`, and
//!   `CaptProf_mosaic_pattern` (plus `Make`/`Model` defaults when omitted from IFD0).

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{TiffReaderCtx, ljpeg};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_LEAF_MOS, COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata, DecodeCtx,
    ExifCommonMeta, RawExec, RawPlan, RawPlanKind, Region, StripChunk, TAG_BITS_PER_SAMPLE,
    TAG_CFA_PATTERN, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_LEAF_DATA, TiffWalk,
    alloc_px_count, build_roi_mosaic, check_mosaic_bytes, collect_strips, copy_strip_rows,
    decode_packed_strips_region, intersecting_strips, ljpeg_row_scratch_bytes,
    read_active_area_ifd, read_cfa_pattern, read_common_meta, read_exif_common, read_exif_ifd,
    read_partial_crop_ifd, required_u32, select_pack_format, select_raw_ifd, sum_byte_counts,
    validate_active_area, validate_bit_depth, validate_default_crop, wb_rgb_gains_to_neutral,
};

const PKTS_HEADER_BYTES: u64 = 52;
const MAX_PKTS_DEPTH: u32 = 6;
const MAX_PKTS_NODES: u32 = 512;
const MAX_PKTS_LEAF_BYTES: u64 = 256;
const MAX_PKTS_CONTAINER_READ: u64 = 64 * 1024;

pub(super) struct MosPlan {
    encoding: MosEncoding,
}

enum MosEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    Ljpeg(Vec<StripChunk>),
}

impl MosPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            MosEncoding::Packed(s) => sum_byte_counts(s.iter().map(|(c, _)| c.byte_count)),
            MosEncoding::Ljpeg(s) => sum_byte_counts(s.iter().map(|c| c.byte_count)),
        }
    }
}

#[derive(Default)]
struct LeafPktsMeta {
    as_shot_neutral: Option<[f32; 3]>,
    serial_number: Option<String>,
    cfa_pattern: Option<CfaPattern>,
    image_bounds: Option<[u32; 4]>, // [top, left, bottom, right]
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(ctx, walk, &[COMPRESSION_LEAF_MOS])?;
    let (
        width,
        height,
        bit_depth,
        compression,
        has_tiff_cfa,
        tiff_cfa,
        common,
        raw_aa,
        dng_crop,
        pkts_span,
    ) = {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();
        let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "MOS ImageWidth")?;
        let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "MOS ImageLength")?;
        let bps = ctx
            .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(16);
        let bit_depth = validate_bit_depth(bps, "MOS")?;
        let compression = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_LEAF_MOS);
        let has_tiff_cfa = raw_ifd.raw_tags.contains_key(&TAG_CFA_PATTERN)
            || ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN);
        let (tiff_cfa, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
        let common = read_common_meta(ctx, raw_ifd, ifd0)?;
        let raw_aa = read_active_area_ifd(ctx, raw_ifd, "MOS")?;
        let dng_crop = read_partial_crop_ifd(ctx, raw_ifd, "MOS")?;
        let pkts_span = ifd0
            .raw_tags
            .get(&TAG_LEAF_DATA)
            .or_else(|| raw_ifd.raw_tags.get(&TAG_LEAF_DATA))
            .filter(|t| t.payload_bytes >= PKTS_HEADER_BYTES)
            .map(|t| (t.out_of_line_offset, t.payload_bytes));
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
            pkts_span,
        )
    };
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;
    let is_ljpeg = match compression {
        COMPRESSION_LEAF_MOS => true,
        COMPRESSION_UNCOMPRESSED => false,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Leaf MOS compression {other}"),
                None,
            ));
        }
    };

    let raw_ifd = &walk.ifds[raw_idx].1;
    let strips = if raw_ifd.raw_tags.contains_key(&super::TAG_TILE_OFFSETS) {
        let (cols, _rows, tiles) =
            super::collect_tiles(ctx, raw_ifd, width, height, raw_bytes, is_ljpeg)?;
        if cols != 1
            || !tiles
                .iter()
                .all(|t| t.tile_w == width && t.tile_h == t.valid_h)
        {
            return Err(ImgError::unsupported(
                "unsupported multi-column or padded tiled Leaf MOS layout",
                None,
            ));
        }
        tiles
            .into_iter()
            .map(|t| StripChunk {
                rows: t.valid_h,
                offset: t.offset,
                byte_count: t.byte_count,
            })
            .collect()
    } else {
        collect_strips(ctx, raw_ifd, width, height, raw_bytes, is_ljpeg)?
    };
    let chunks_inspected = u32::try_from(strips.len()).unwrap_or(u32::MAX);
    let encoding = if is_ljpeg {
        MosEncoding::Ljpeg(strips)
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
        MosEncoding::Packed(packed)
    };

    let exif_meta = match read_exif_ifd(ctx, walk)? {
        Some(exif) => read_exif_common(ctx, &exif, "MOS")?,
        None => ExifCommonMeta::default(),
    };
    let pkts_meta = match pkts_span {
        Some((off, len)) => read_leaf_pkts(ctx, off, len)?,
        None => LeafPktsMeta::default(),
    };
    let cfa_pattern = if has_tiff_cfa {
        tiff_cfa
    } else {
        exif_meta
            .cfa_pattern
            .or(pkts_meta.cfa_pattern)
            .unwrap_or(tiff_cfa)
    };
    let active_area = validate_active_area(raw_aa, width, height, "MOS")?;
    let vendor_crop = pkts_meta.image_bounds.and_then(|[t, l, b, r]| {
        if active_area.is_some() {
            return None;
        }
        (r > l && b > t && r <= width && b <= height && (l > 0 || t > 0 || r < width || b < height))
            .then_some([l, t, r - l, b - t])
    });
    let default_crop = validate_default_crop(
        dng_crop,
        vendor_crop,
        active_area,
        (width, height),
        "MOS",
        "Leaf CaptProf_image_bounds",
    )?;

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Mos,
        width,
        height,
        bit_depth,
        cfa_pattern,
        xtrans_pattern: None,
        compression: compression as u32,
        make: common.make.or_else(|| Some("Leaf".to_owned())),
        model: common.model,
        unique_camera_model: common.unique_camera_model,
        orientation: common.orientation,
        black_level: common.black_level,
        white_level: common.white_level,
        as_shot_neutral: common.as_shot_neutral.or(pkts_meta.as_shot_neutral),
        color_matrix_1: common.color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: pkts_meta.serial_number.or(exif_meta.serial_number),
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
        kind: RawPlanKind::Mos(MosPlan { encoding }),
    })
}

fn read_leaf_pkts<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    base: u64,
    len: u64,
) -> ImgResult<LeafPktsMeta> {
    ctx.budget.check_metadata_bytes(len)?;
    let end = base
        .checked_add(len)
        .ok_or_else(|| ImgError::overflow("mos_pkts_end", Some(base), Some(len)))?;
    let mut out = LeafPktsMeta::default();
    let mut nodes = 0u32;
    let mut off = base;
    let mut hdr = [0u8; PKTS_HEADER_BYTES as usize];
    while off.saturating_add(PKTS_HEADER_BYTES) <= end && nodes < MAX_PKTS_NODES {
        ctx.source.read_exact_at(off, &mut hdr)?;
        if &hdr[0..4] != b"PKTS" {
            break;
        }
        nodes += 1;
        let name = pkts_name(&hdr[8..48]);
        let sz = u64::from(u32::from_be_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]));
        let body_off = off + PKTS_HEADER_BYTES;
        let Some(next) = body_off.checked_add(sz) else {
            return Err(ImgError::malformed(
                "MOS PKTS record size overflows",
                Some(off),
            ));
        };
        if next > end {
            return Err(ImgError::malformed_bounds(
                "MOS PKTS record exceeds tag 0x8606 bounds",
                Some(off),
                end - body_off,
                sz,
            ));
        }
        if matches!(name, "camera_profile" | "icc_camera_profile")
            && sz > 0
            && sz <= MAX_PKTS_CONTAINER_READ
        {
            let buf = crate::dng::read_chunk_bytes(ctx.source, body_off, sz, ctx.budget)?;
            walk_pkts_slice(&buf, 1, &mut nodes, ctx.budget, &mut out)?;
        } else if is_wanted_leaf_key(name) && sz <= MAX_PKTS_LEAF_BYTES {
            let buf = crate::dng::read_chunk_bytes(ctx.source, body_off, sz, ctx.budget)?;
            apply_pkts_leaf(name, &buf, &mut out);
        }
        off = next;
    }
    Ok(out)
}

fn walk_pkts_slice(
    buf: &[u8],
    depth: u32,
    nodes: &mut u32,
    budget: &ResourceBudget,
    out: &mut LeafPktsMeta,
) -> ImgResult<()> {
    if depth > MAX_PKTS_DEPTH {
        return Ok(());
    }
    budget.check_depth(depth)?;
    let mut off = 0usize;
    let hlen = PKTS_HEADER_BYTES as usize;
    while off + hlen <= buf.len() && *nodes < MAX_PKTS_NODES {
        let hdr = &buf[off..off + hlen];
        if &hdr[0..4] != b"PKTS" {
            break;
        }
        *nodes += 1;
        let name = pkts_name(&hdr[8..48]);
        let sz = u32::from_be_bytes([hdr[48], hdr[49], hdr[50], hdr[51]]) as usize;
        let body_off = off + hlen;
        let Some(next) = body_off.checked_add(sz).filter(|&n| n <= buf.len()) else {
            return Err(ImgError::malformed(
                "MOS nested PKTS record exceeds parent bounds",
                None,
            ));
        };
        let body = &buf[body_off..next];
        if body.starts_with(b"PKTS") {
            walk_pkts_slice(body, depth + 1, nodes, budget, out)?;
        } else if is_wanted_leaf_key(name) && (body.len() as u64) <= MAX_PKTS_LEAF_BYTES {
            apply_pkts_leaf(name, body, out);
        }
        off = next;
    }
    Ok(())
}

fn pkts_name(raw: &[u8]) -> &str {
    let trimmed = raw.split(|&b| b == 0).next().unwrap_or(&[]);
    std::str::from_utf8(trimmed).unwrap_or("")
}

fn is_wanted_leaf_key(name: &str) -> bool {
    matches!(
        name,
        "NeutObj_neutrals"
            | "CaptProf_serial_number"
            | "CaptProf_image_bounds"
            | "CaptProf_mosaic_pattern"
    )
}

fn apply_pkts_leaf(name: &str, body: &[u8], out: &mut LeafPktsMeta) {
    let raw = body.split(|&b| b == 0).next().unwrap_or(&[]);
    let Ok(text) = std::str::from_utf8(raw) else {
        return;
    };
    match name {
        "NeutObj_neutrals" if out.as_shot_neutral.is_none() => {
            let mut it = text
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok());
            if let (Some(n0), Some(n1), Some(n2), Some(n3)) =
                (it.next(), it.next(), it.next(), it.next())
                && n0 > 0.0
                && n1 > 0.0
                && n2 > 0.0
                && n3 > 0.0
            {
                // Leaf stores [ref, r_neutral, g_neutral, b_neutral]; gains are ref / neutral.
                out.as_shot_neutral = wb_rgb_gains_to_neutral(n0 / n1, n0 / n2, n0 / n3);
            }
        }
        "CaptProf_serial_number" if out.serial_number.is_none() => {
            if let Some(tok) = text.split_whitespace().next()
                && !tok.is_empty()
            {
                out.serial_number = Some(tok.to_owned());
            }
        }
        "CaptProf_image_bounds" if out.image_bounds.is_none() => {
            let mut it = text
                .split_whitespace()
                .filter_map(|s| s.parse::<u32>().ok());
            if let (Some(t), Some(l), Some(b), Some(r)) =
                (it.next(), it.next(), it.next(), it.next())
            {
                out.image_bounds = Some([t, l, b, r]);
            }
        }
        "CaptProf_mosaic_pattern" if out.cfa_pattern.is_none() => {
            let mut it = text.split_whitespace().filter_map(|s| s.parse::<u8>().ok());
            if let (Some(a), Some(b), Some(c), Some(d)) =
                (it.next(), it.next(), it.next(), it.next())
                && [a, b, c, d] == [1, 3, 2, 0]
            {
                out.cfa_pattern = Some(CfaPattern::Rggb);
            }
        }
        _ => {}
    }
}

fn decode_mos_ljpeg_region(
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
    let fw = full_w as usize;
    let rw = roi.w as usize;
    let max_scratch = spans
        .iter()
        .map(|sp| {
            let s = strips[sp.idx];
            let full_strip =
                roi.x == 0 && roi.w == full_w && sp.iy0 == sp.strip_y0 && sp.iy1 - sp.iy0 == s.rows;
            let extra = if full_strip {
                0
            } else {
                u64::from(full_w)
                    .saturating_mul(u64::from(s.rows))
                    .saturating_mul(2)
            };
            s.byte_count
                .saturating_add(extra)
                .saturating_add(ljpeg_row_scratch_bytes(full_w))
        })
        .max()
        .unwrap_or(0);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_scratch))?;
    let px = alloc_px_count(out_bytes)?;
    let mut out = Vec::new();
    for sp in spans {
        let s = strips[sp.idx];
        let buf = dctx.borrow_chunk(s.offset, s.byte_count)?;
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        if roi.x == 0 && roi.w == full_w && sp.iy0 == sp.strip_y0 && sp.iy1 - sp.iy0 == s.rows {
            ljpeg::decode_ljpeg_into_allow_one_based_sos(
                &buf,
                fw,
                s.rows as usize,
                dctx.mask,
                &mut out[d0..d1],
                dctx.budget,
            )?;
        } else {
            let mut dec = vec![0u16; fw * s.rows as usize];
            ljpeg::decode_ljpeg_into_allow_one_based_sos(
                &buf,
                fw,
                s.rows as usize,
                dctx.mask,
                &mut dec,
                dctx.budget,
            )?;
            copy_strip_rows(&dec, fw, sp, roi, dctx.mask, &mut out[d0..d1]);
        }
    }
    Ok(out)
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &MosPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let (samples, seek_tier) = match &plan.encoding {
        MosEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
        ),
        MosEncoding::Ljpeg(strips) => (
            decode_mos_ljpeg_region(dctx, meta.width, strips, roi)?,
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
    plan: MosPlan,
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
    plan: &MosPlan,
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
