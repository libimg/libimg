//! Clean-room Canon CR2 container inspector and decoder.
//!
//! Supports the 16-byte CR2 header (`II*\0`/`MM\0*`, IFD0 offset, `CR\x02\x00`, RAW IFD
//! offset at `0x0C`), `0xC640` `RawImageSegmentation` (`[n_minus_1, slice_w, last_slice_w]`)
//! vertical-slice unslicing, ITU-T T.81 lossless JPEG (`Compression` 6 or 7, 1/2/4
//! components, 1×1 sampling; subsampled/3-component sRAW/mRAW returns `UnsupportedFeature`),
//! and uncompressed/packed 12/14/16-bit (`Compression` 1).

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{TiffReaderCtx, ljpeg, read_chunk_bytes};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_JPEG, COMPRESSION_OLD_JPEG, COMPRESSION_UNCOMPRESSED, CachedSpanSource,
    CameraRawFormat, CameraRawMetadata, ChunkBoundsSpec, RawPlan, RawPlanKind, StripChunk,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_CR2_SLICE_INFO, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH,
    TiffWalk, build_mosaic, check_dim_u64, check_mosaic_bytes, collect_strips_with_tables,
    decode_ljpeg_strips, decode_packed_strips, read_cfa_pattern, read_common_meta,
    read_strip_tables, reject_dng_version, select_pack_format, select_raw_ifd, sum_byte_counts,
    validate_bit_depth, validate_raw_chunk, walk_tiff_ifds,
};

const MAX_SOF3_PEEK_BYTES: u64 = 4096;

#[derive(Debug, Clone, Copy)]
pub(super) struct Cr2Slices {
    /// Number of leading equal-width vertical slices (`n_minus_1`).
    leading_count: u32,
    leading_width: u32,
    last_width: u32,
}

pub(super) struct Cr2Plan {
    encoding: Cr2Encoding,
    slices: Option<Cr2Slices>,
    peeked_strip0: Option<(u64, Vec<u8>)>,
}

impl Cr2Plan {
    pub(super) fn remaining_payload_bytes(&self) -> u64 {
        let total = match &self.encoding {
            Cr2Encoding::Ljpeg(strips) => sum_byte_counts(strips.iter().map(|s| s.byte_count)),
            Cr2Encoding::Packed(strips) => {
                sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
        };
        let cached = self
            .peeked_strip0
            .as_ref()
            .map_or(0u64, |(_, head)| head.len() as u64);
        total.saturating_sub(cached)
    }
}

enum Cr2Encoding {
    Ljpeg(Vec<StripChunk>),
    Packed(Vec<(StripChunk, RawPackFormat)>),
}

pub(super) fn inspect_with_header<S: ByteSource + ?Sized>(
    source: &S,
    big_endian: bool,
    first_ifd: u64,
    raw_ifd_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    if first_ifd < 16 {
        return Err(ImgError::malformed_bounds(
            "CR2 first IFD offset overlaps 16-byte CR2 header",
            Some(first_ifd),
            16,
            first_ifd,
        ));
    }
    if raw_ifd_offset != 0 && raw_ifd_offset < 16 {
        return Err(ImgError::malformed_bounds(
            "CR2 RAW IFD offset overlaps 16-byte CR2 header",
            Some(raw_ifd_offset),
            16,
            raw_ifd_offset,
        ));
    }
    let ctx = TiffReaderCtx {
        source,
        header_bytes: 16,
        source_len: source.len(),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    reject_dng_version(&walk)?;
    let preferred_idx = if raw_ifd_offset != 0 {
        if let Some(idx) = walk.find_by_offset(raw_ifd_offset) {
            Some(idx)
        } else {
            walk.guard.visit_offset(raw_ifd_offset)?;
            walk.frames = walk.frames.saturating_add(1);
            budget.check_frames(walk.frames)?;
            let parsed = ctx.read_ifd(
                raw_ifd_offset,
                &mut walk.total_entries,
                &mut walk.metadata_bytes,
            )?;
            ctx.check_ifd_dimensions(&parsed)?;
            let idx = walk.ifds.len();
            walk.ifds.push((raw_ifd_offset, parsed));
            reject_dng_version(&walk)?;
            Some(idx)
        }
    } else {
        None
    };
    inspect_walked(&ctx, &walk, preferred_idx)
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &TiffWalk,
    preferred_idx: Option<usize>,
) -> ImgResult<RawPlan> {
    let raw_idx = match preferred_idx {
        Some(idx) => idx,
        None => select_raw_ifd(ctx, walk, &[COMPRESSION_OLD_JPEG, COMPRESSION_JPEG])?,
    };
    let raw_ifd = &walk.ifds[raw_idx].1;
    let ifd0 = walk.ifd0();

    let compression = ctx
        .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
        .unwrap_or(COMPRESSION_OLD_JPEG);
    let is_ljpeg = matches!(compression, COMPRESSION_OLD_JPEG | COMPRESSION_JPEG);
    if !is_ljpeg && compression != COMPRESSION_UNCOMPRESSED {
        return Err(ImgError::unsupported(
            format!("unsupported CR2 compression {compression}"),
            None,
        ));
    }

    let tag_w = ctx.optional_tag_u64(raw_ifd, TAG_IMAGE_WIDTH)?;
    let tag_h = ctx.optional_tag_u64(raw_ifd, TAG_IMAGE_LENGTH)?;
    let tag_bps = ctx.optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?;

    // Check explicit dimensions before peeking into any strip payload.
    if let (Some(w), Some(h)) = (tag_w, tag_h) {
        let wu = check_dim_u64(w, BudgetKind::Width, ctx.budget.max_width)?;
        let hu = check_dim_u64(h, BudgetKind::Height, ctx.budget.max_height)?;
        check_mosaic_bytes(wu, hu, ctx.budget)?;
    }

    let mut preloaded_strips = None;
    let mut peeked_strip0 = None;
    let (width, height, bps) = match (tag_w, tag_h, tag_bps) {
        (Some(w), Some(h), Some(b)) => (
            check_dim_u64(w, BudgetKind::Width, ctx.budget.max_width)?,
            check_dim_u64(h, BudgetKind::Height, ctx.budget.max_height)?,
            b,
        ),
        _ if is_ljpeg => {
            let PeekedSof3 { sof, tables, head } = peek_first_strip_sof3(ctx, raw_ifd)?;
            preloaded_strips = Some(tables);
            peeked_strip0 = Some(head);
            let sof_px_w = sof
                .width
                .checked_mul(u32::from(sof.components))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "cr2_sof3_width",
                        Some(u64::from(sof.width)),
                        Some(u64::from(sof.components)),
                    )
                })?;
            let w = match tag_w {
                Some(v) => check_dim_u64(v, BudgetKind::Width, ctx.budget.max_width)?,
                None => sof_px_w,
            };
            let h = match tag_h {
                Some(v) => check_dim_u64(v, BudgetKind::Height, ctx.budget.max_height)?,
                None => sof.height,
            };
            let b = tag_bps.unwrap_or(u64::from(sof.precision));
            (w, h, b)
        }
        (Some(w), Some(h), None) => (
            check_dim_u64(w, BudgetKind::Width, ctx.budget.max_width)?,
            check_dim_u64(h, BudgetKind::Height, ctx.budget.max_height)?,
            14,
        ),
        _ => {
            return Err(ImgError::malformed(
                "uncompressed CR2 RAW IFD missing ImageWidth or ImageLength",
                None,
            ));
        }
    };

    let bit_depth = validate_bit_depth(bps, "CR2")?;
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;
    let slices = parse_slice_info(ctx, raw_ifd, width)?;
    let strips = collect_strips_with_tables(
        ctx,
        raw_ifd,
        width,
        height,
        raw_bytes,
        is_ljpeg,
        preloaded_strips,
    )?;

    if slices.is_some() && strips.len() != 1 {
        return Err(ImgError::malformed_bounds(
            "sliced CR2 RAW IFD requires a single full-frame strip",
            None,
            1,
            strips.len() as u64,
        ));
    }
    if slices.is_some() {
        // Unslicing keeps both decoded stream and unsliced output briefly live.
        ctx.budget.check_alloc_bytes(raw_bytes.saturating_mul(2))?;
    }

    let chunks_inspected = u32::try_from(strips.len()).unwrap_or(u32::MAX);
    let encoding = if is_ljpeg {
        Cr2Encoding::Ljpeg(strips)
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
        Cr2Encoding::Packed(packed)
    };

    let (cfa_pattern, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
    let common = read_common_meta(ctx, raw_ifd, ifd0)?;
    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Cr2,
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
        active_area: None,
        default_crop: None,
        serial_number: None,
        color_space: None,
        lens_info: None,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: raw_bytes,
        metadata_bytes: walk.metadata_bytes,
        frames: walk.frames,
        chunks_inspected,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Cr2(Cr2Plan {
            encoding,
            slices,
            peeked_strip0,
        }),
    })
}

struct PeekedSof3 {
    sof: ljpeg::Sof3Header,
    tables: (Vec<u64>, Vec<u64>),
    head: (u64, Vec<u8>),
}

fn peek_first_strip_sof3<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &crate::dng::ParsedIfd,
) -> ImgResult<PeekedSof3> {
    let (offsets, counts) = read_strip_tables(ctx, raw_ifd, None)?;
    let off = offsets[0];
    let cnt = counts[0];
    validate_raw_chunk(
        off,
        cnt,
        &ChunkBoundsSpec {
            header_bytes: ctx.header_bytes,
            source_len: ctx.source_len,
            expected_raw_bytes: 0,
            total_image_raw_bytes: 0,
            is_compressed: false,
        },
        ctx.budget,
    )?;
    let peek_len = cnt.min(MAX_SOF3_PEEK_BYTES);
    let head = read_chunk_bytes(ctx.source, off, peek_len, ctx.budget)?;
    let sof = ljpeg::peek_sof3(&head)?;
    Ok(PeekedSof3 {
        sof,
        tables: (offsets, counts),
        head: (off, head),
    })
}

fn parse_slice_info<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &crate::dng::ParsedIfd,
    width: u32,
) -> ImgResult<Option<Cr2Slices>> {
    let Some(tag) = raw_ifd.raw_tags.get(&TAG_CR2_SLICE_INFO) else {
        return Ok(None);
    };
    if tag.count != 3 {
        return Err(ImgError::malformed_bounds(
            "CR2 SliceInfo (0xC640) must contain exactly 3 entries",
            None,
            3,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    let (n_minus_1, slice_w, last_w) = (vals[0], vals[1], vals[2]);
    if n_minus_1 == 0 && slice_w == 0 && last_w == 0 {
        return Ok(None);
    }
    if n_minus_1 > 0 && slice_w == 0 {
        return Err(ImgError::malformed(
            "CR2 SliceInfo leading slice width must be non-zero when slice count > 0",
            None,
        ));
    }
    if last_w == 0 {
        return Err(ImgError::malformed(
            "CR2 SliceInfo last slice width must be non-zero",
            None,
        ));
    }
    let total_slices = n_minus_1
        .checked_add(1)
        .ok_or_else(|| ImgError::overflow("cr2_slice_count", Some(n_minus_1), Some(1)))?;
    ctx.budget.check_tile_count(total_slices)?;
    let total_w = n_minus_1
        .checked_mul(slice_w)
        .and_then(|v| v.checked_add(last_w))
        .ok_or_else(|| {
            ImgError::overflow("cr2_slice_total_width", Some(n_minus_1), Some(slice_w))
        })?;
    if total_w != u64::from(width) {
        return Err(ImgError::malformed_bounds(
            "CR2 SliceInfo total width does not match image width",
            None,
            u64::from(width),
            total_w,
        ));
    }
    if n_minus_1 == 0 && last_w == u64::from(width) {
        return Ok(None);
    }
    Ok(Some(Cr2Slices {
        leading_count: u32::try_from(n_minus_1)
            .map_err(|_| ImgError::overflow("cr2_leading_count", Some(n_minus_1), None))?,
        leading_width: u32::try_from(slice_w)
            .map_err(|_| ImgError::overflow("cr2_leading_width", Some(slice_w), None))?,
        last_width: u32::try_from(last_w)
            .map_err(|_| ImgError::overflow("cr2_last_width", Some(last_w), None))?,
    }))
}

fn unslice_cr2(
    src: &[u16],
    width: u32,
    height: u32,
    slices: Cr2Slices,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let raw_bytes = check_mosaic_bytes(width, height, budget)?;
    budget.check_alloc_bytes(raw_bytes.saturating_mul(2))?;
    let w = width as usize;
    let h = height as usize;
    let total = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("cr2_unslice_pixels", None, None))?;
    if src.len() != total {
        return Err(ImgError::malformed_bounds(
            "CR2 decoded sample count mismatch before unslicing",
            None,
            total as u64,
            src.len() as u64,
        ));
    }
    let mut dst = vec![0u16; total];
    let mut src_pos = 0usize;
    let mut x_off = 0usize;
    let total_slices = slices.leading_count as usize + 1;
    for s in 0..total_slices {
        let sw = if s < slices.leading_count as usize {
            slices.leading_width as usize
        } else {
            slices.last_width as usize
        };
        for y in 0..h {
            let dst_start = y * w + x_off;
            dst[dst_start..dst_start + sw].copy_from_slice(&src[src_pos..src_pos + sw]);
            src_pos += sw;
        }
        x_off += sw;
    }
    Ok(dst)
}

pub(super) fn decode<S: ByteSource + ?Sized>(
    source: &S,
    meta: &CameraRawMetadata,
    plan: Cr2Plan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let mask = u16::MAX >> (16 - meta.bit_depth.bits());
    let (mut samples, seek_tier) = match plan.encoding {
        Cr2Encoding::Ljpeg(strips) => {
            let (peek_off, peek_bytes) = plan
                .peeked_strip0
                .as_ref()
                .map_or((0u64, &[][..]), |(off, head)| (*off, head.as_slice()));
            let cached = CachedSpanSource::new(source, peek_off, peek_bytes);
            let decoded = decode_ljpeg_strips(
                &cached as &dyn ByteSource,
                meta.width,
                meta.height,
                &strips,
                mask,
                budget,
            )?;
            drop(plan.peeked_strip0);
            (decoded, SeekTier::TierCSequential)
        }
        Cr2Encoding::Packed(strips) => (
            decode_packed_strips(source, meta.width, meta.height, &strips, budget)?,
            SeekTier::TierBStrip1D,
        ),
    };
    if let Some(slices) = plan.slices {
        samples = unslice_cr2(&samples, meta.width, meta.height, slices, budget)?;
    }
    build_mosaic(meta, samples, seek_tier, None)
}
