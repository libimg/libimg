//! Clean-room Samsung SRW container inspector and decoder.
//!
//! Supports:
//! - `Compression = 1` (standard TIFF uncompressed/packed) and `Compression = 32769`
//!   (unpacked 16-bit little-endian samples regardless of TIFF header endianness, as on
//!   `EX1` and `WB2000`).
//! - `Compression = 32770` without a non-zero `0xA010` row-offset table: 12-bit packed
//!   MSB-first when `SamplesPerPixel == 1` (`NX5`) and LSB-first when `SamplesPerPixel == 3`
//!   (`NX210`).
//! - `Compression = 32772` (12-bit lossless 2×2-`vpred` Huffman DPCM, as on `NX3000`,
//!   `NX3300`, and `NX mini`) using the 13-symbol prefix-free Huffman table independently
//!   recovered and verified across all three CC0-1.0 cameras (unassigned prefix `1101011111`
//!   fails closed as `MalformedContainer`).
//! - `Compression = 32770` with non-zero `0xA010` (Samsung V2, e.g. `NX300`) and
//!   `Compression = 32773` (Samsung V3, e.g. `NX500`) fail closed with `UnsupportedFeature`.
//! - MakerNote-relative Samsung Type 2 IFD: `0xA010` `SensorAreas`, `0xA011` `ColorSpace`,
//!   `0xA020` additive `EncryptionKey` subtracted from `0xA021` `WB_RGGBLevels` and
//!   `0xA028` `WB_RGGBLevelsBlack`, plus EXIF `0xA001`, `0xA302`, `0xA431`, `0xA432`.

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{TiffReaderCtx, read_chunk_bytes, read_u16_from, read_u32_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_PACKBITS_OR_RAW, COMPRESSION_PACKED_RAW, COMPRESSION_SAMSUNG_SRW_V1,
    COMPRESSION_SAMSUNG_SRW_V2, COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata,
    DecodeCtx, ExifCommonMeta, PrefixHuff12, RawExec, RawPlan, RawPlanKind, Region, StripChunk,
    SubSliceSource, TAG_BITS_PER_SAMPLE, TAG_CFA_PATTERN, TAG_COMPRESSION, TAG_IMAGE_LENGTH,
    TAG_IMAGE_WIDTH, TAG_MAKER_NOTE, TAG_SAMPLES_PER_PIXEL, TYPE_LONG, TYPE_SHORT, TYPE_SLONG,
    TiffWalk, build_roi_mosaic, check_mosaic_bytes, collect_strips, decode_packed_strips_region,
    decode_vpred_dpcm_strips_region, read_active_area_ifd, read_cfa_pattern, read_common_meta,
    read_exif_common, read_exif_ifd, read_partial_crop_ifd, required_u32, rggb_to_bayer_quad,
    select_pack_format, select_raw_ifd, sum_byte_counts, validate_active_area, validate_bit_depth,
    validate_default_crop, wb_rgb_gains_to_neutral,
};

const TAG_SRW_ROW_OFFSETS: u16 = 0xA010;
const TAG_SRW_MN_SENSOR_AREAS: u16 = 0xA010;
const TAG_SRW_MN_COLOR_SPACE: u16 = 0xA011;
const TAG_SRW_MN_KEY: u16 = 0xA020;
const TAG_SRW_MN_WB_RGGB: u16 = 0xA021;
const TAG_SRW_MN_BLACK_RGGB: u16 = 0xA028;

/// 13-symbol `(ssss, code, len)` prefix-free Huffman table for Samsung SRW 12-bit
/// `Compression = 32772`, independently recovered from CC0-1.0 `NX3000`, `NX3300`, and
/// `NX mini` bitstreams. The unused 10-bit prefix `0b1101011111` stays unassigned and
/// fails closed.
const SRW_32772_HUFF: [(u8, u16, u8); 13] = [
    (0, 0b110100, 6),
    (1, 0b11011, 5),
    (2, 0b1111, 4),
    (3, 0b1100, 4),
    (4, 0b000, 3),
    (5, 0b10, 2),
    (6, 0b01, 2),
    (7, 0b001, 3),
    (8, 0b1110, 4),
    (9, 0b1101010, 7),
    (10, 0b11010110, 8),
    (11, 0b110101110, 9),
    (12, 0b1101011110, 10),
];

pub(super) struct SrwPlan {
    encoding: SrwEncoding,
}

enum SrwEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    Huffman {
        strips: Vec<StripChunk>,
        table: PrefixHuff12,
    },
}

impl SrwPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            SrwEncoding::Packed(s) => sum_byte_counts(s.iter().map(|(c, _)| c.byte_count)),
            SrwEncoding::Huffman { strips, .. } => {
                sum_byte_counts(strips.iter().map(|c| c.byte_count))
            }
        }
    }
}

#[derive(Default)]
struct SamsungMnMeta {
    black_rggb: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    crop_rect: Option<[u32; 4]>, // [x, y, w, h]
    color_space: Option<u16>,
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(
        ctx,
        walk,
        &[
            COMPRESSION_SAMSUNG_SRW_V2,
            COMPRESSION_SAMSUNG_SRW_V1,
            COMPRESSION_PACKED_RAW,
            COMPRESSION_PACKBITS_OR_RAW,
        ],
    )?;
    let (
        width,
        height,
        bit_depth,
        compression,
        spp,
        row_offsets_tag,
        has_tiff_cfa,
        tiff_cfa,
        common,
        raw_aa,
        dng_crop,
    ) = {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();
        let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "SRW ImageWidth")?;
        let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "SRW ImageLength")?;
        let bps = ctx
            .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(12);
        let bit_depth = validate_bit_depth(bps, "SRW")?;
        let compression = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_UNCOMPRESSED);
        let spp = ctx
            .optional_tag_u64(raw_ifd, TAG_SAMPLES_PER_PIXEL)?
            .unwrap_or(1);
        let row_offsets_tag = ctx.optional_tag_u64(raw_ifd, TAG_SRW_ROW_OFFSETS)?;
        let has_tiff_cfa = raw_ifd.raw_tags.contains_key(&TAG_CFA_PATTERN)
            || ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN);
        let (tiff_cfa, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
        let common = read_common_meta(ctx, raw_ifd, ifd0)?;
        let raw_aa = read_active_area_ifd(ctx, raw_ifd, "SRW")?;
        let dng_crop = read_partial_crop_ifd(ctx, raw_ifd, "SRW")?;
        (
            width,
            height,
            bit_depth,
            compression,
            spp,
            row_offsets_tag,
            has_tiff_cfa,
            tiff_cfa,
            common,
            raw_aa,
            dng_crop,
        )
    };
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;

    let is_compressed = match compression {
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW => false,
        COMPRESSION_SAMSUNG_SRW_V1 => {
            if row_offsets_tag.is_some_and(|v| v != 0) {
                return Err(ImgError::unsupported(
                    "unsupported Samsung SRW V2 compressed stream (Compression=32770 with 0xA010)",
                    None,
                ));
            }
            false
        }
        COMPRESSION_SAMSUNG_SRW_V2 => {
            if bit_depth.bits() != 12 {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported Samsung SRW Compression=32772 bit depth {} (expected 12)",
                        bit_depth.bits()
                    ),
                    None,
                ));
            }
            true
        }
        COMPRESSION_PACKBITS_OR_RAW => {
            return Err(ImgError::unsupported(
                "unsupported Samsung SRW V3 compressed stream (Compression=32773)",
                None,
            ));
        }
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Samsung SRW compression {other}"),
                None,
            ));
        }
    };

    let strips = collect_strips(
        ctx,
        &walk.ifds[raw_idx].1,
        width,
        height,
        raw_bytes,
        is_compressed,
    )?;
    let chunks_inspected = u32::try_from(strips.len()).unwrap_or(u32::MAX);
    let encoding = if is_compressed {
        let table = PrefixHuff12::build(&SRW_32772_HUFF, false, "SRW 32772 Huffman")?;
        SrwEncoding::Huffman { strips, table }
    } else {
        let mut packed = Vec::with_capacity(strips.len());
        for s in strips {
            let (pack_be, packed_only) = match compression {
                // Samsung EX1 / WB2000 store unpacked 16-bit LE samples inside BE TIFFs.
                COMPRESSION_PACKED_RAW => (false, false),
                // Samsung 32770 packed 12-bit: spp=1 (NX5) is MSB-first, spp=3 (NX210) is LSB-first.
                COMPRESSION_SAMSUNG_SRW_V1 => (spp == 1, true),
                _ => (ctx.big_endian, false),
            };
            let pack = select_pack_format(
                width,
                s.rows,
                bit_depth.bits(),
                pack_be,
                s.byte_count,
                packed_only,
            )?;
            packed.push((s, pack));
        }
        SrwEncoding::Packed(packed)
    };

    let (exif_meta, mn_meta) = read_srw_exif_and_mn(ctx, walk)?;
    let mut cfa_pattern = if has_tiff_cfa {
        tiff_cfa
    } else {
        exif_meta.cfa_pattern.unwrap_or(tiff_cfa)
    };
    // Samsung NX3000, NX3300, and NX mini (Compression=32772) write a placeholder
    // `01 02 00 01` (GBRG) in TIFF tag 33422; physical sensor Bayer phases verified directly
    // from CC0-1.0 raw channel means and white-balance gains are GRBG and RGGB respectively.
    if compression == COMPRESSION_SAMSUNG_SRW_V2
        && cfa_pattern == CfaPattern::Gbrg
        && let Some(model) = common.model.as_deref()
    {
        match model.trim() {
            "NX3000" | "NX3300" => cfa_pattern = CfaPattern::Grbg,
            "NX mini" => cfa_pattern = CfaPattern::Rggb,
            _ => {}
        }
    }

    let active_area = validate_active_area(raw_aa, width, height, "SRW")?;
    let vendor_crop = mn_meta.crop_rect.and_then(|[x, y, cw, ch]| {
        if active_area.is_some() {
            return None;
        }
        (cw > 0
            && ch > 0
            && x.checked_add(cw).is_some_and(|e| e <= width)
            && y.checked_add(ch).is_some_and(|e| e <= height))
        .then_some([x, y, cw, ch])
    });
    let default_crop = validate_default_crop(
        dng_crop,
        vendor_crop,
        active_area,
        (width, height),
        "SRW",
        "Samsung SensorAreas",
    )?;
    let black_level = common.black_level.or_else(|| {
        mn_meta
            .black_rggb
            .map(|q| rggb_to_bayer_quad(q, cfa_pattern))
    });

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Srw,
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
        color_space: mn_meta.color_space.or(exif_meta.color_space),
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
        kind: RawPlanKind::Srw(SrwPlan { encoding }),
    })
}

fn read_srw_exif_and_mn<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<(ExifCommonMeta, SamsungMnMeta)> {
    let Some(exif) = read_exif_ifd(ctx, walk)? else {
        return Ok((ExifCommonMeta::default(), SamsungMnMeta::default()));
    };
    let exif_meta = read_exif_common(ctx, &exif, "SRW")?;
    let Some(mn_tag) = exif.raw_tags.get(&TAG_MAKER_NOTE) else {
        return Ok((exif_meta, SamsungMnMeta::default()));
    };
    let mn_len = mn_tag.payload_bytes;
    if mn_len < 6 {
        return Ok((exif_meta, SamsungMnMeta::default()));
    }
    ctx.budget.check_metadata_bytes(mn_len)?;
    let mn_off = mn_tag.out_of_line_offset;
    let sub = SubSliceSource::new(ctx.source, mn_off, mn_len);
    ctx.budget.check_depth(2)?;
    walk.guard.enter(mn_off)?;
    let res = parse_samsung_mn(
        &sub,
        mn_len,
        ctx.big_endian,
        &mut walk.total_entries,
        ctx.budget,
    );
    walk.guard.leave();
    Ok((exif_meta, res?))
}

/// Parse a Samsung Type 2 MakerNote-relative IFD, skipping reserved `tag == 0` slots
/// (which NX3000/NX3300/NX mini firmware emits more than once) while enforcing
/// `max_ifd_entries`, `max_metadata_bytes`, and strict MakerNote bounds.
fn parse_samsung_mn<S: ByteSource + ?Sized>(
    sub: &S,
    mn_len: u64,
    big_endian: bool,
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<SamsungMnMeta> {
    let mut cnt_b = [0u8; 2];
    sub.read_exact_at(0, &mut cnt_b)?;
    let count = u32::from(read_u16_from(&cnt_b, big_endian));
    *total_entries = total_entries.saturating_add(count);
    budget.check_ifd_entries(*total_entries)?;
    let table_bytes = u64::from(count) * 12;
    let table_end = 2u64 + table_bytes;
    if table_end > mn_len {
        return Err(ImgError::malformed_bounds(
            "SRW MakerNote IFD table exceeds MakerNote bounds",
            Some(0),
            mn_len,
            table_end,
        ));
    }
    budget.check_metadata_bytes(table_end)?;
    let table = read_chunk_bytes(sub, 2, table_bytes, budget)?;

    let mut key_entry = None;
    let mut wb_entry = None;
    let mut blk_entry = None;
    let mut area_entry = None;
    let mut cs_val = None;
    #[cfg(not(target_arch = "wasm32"))]
    let mut seen = std::collections::BTreeSet::new();
    #[cfg(target_arch = "wasm32")]
    let mut seen = std::collections::HashSet::<u64>::new();
    let (entries, _) = table.as_chunks::<12>();
    for e in entries {
        let tag = read_u16_from(&e[0..2], big_endian);
        if tag == 0 {
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let is_new = seen.insert(tag);
        #[cfg(target_arch = "wasm32")]
        let is_new = seen.insert(u64::from(tag));
        if !is_new {
            return Err(ImgError::malformed(
                format!("duplicate SRW MakerNote tag 0x{tag:04X}"),
                None,
            ));
        }
        let ftype = read_u16_from(&e[2..4], big_endian);
        let fcount = read_u32_from(&e[4..8], big_endian);
        let val_off = read_u32_from(&e[8..12], big_endian);
        match tag {
            TAG_SRW_MN_KEY => key_entry = Some((ftype, fcount, val_off)),
            TAG_SRW_MN_WB_RGGB => wb_entry = Some((ftype, fcount, val_off)),
            TAG_SRW_MN_BLACK_RGGB => blk_entry = Some((ftype, fcount, val_off)),
            TAG_SRW_MN_SENSOR_AREAS => area_entry = Some((ftype, fcount, val_off)),
            TAG_SRW_MN_COLOR_SPACE if fcount == 1 => {
                cs_val = match ftype {
                    TYPE_SHORT => Some(u64::from(read_u16_from(&e[8..10], big_endian))),
                    TYPE_LONG => Some(u64::from(val_off)),
                    _ => None,
                };
            }
            _ => {}
        }
    }

    let read_i32s = |entry: (u16, u32, u32), max_count: u32| -> ImgResult<Option<Vec<i32>>> {
        let (ftype, fcount, val_off) = entry;
        if !matches!(ftype, TYPE_LONG | TYPE_SLONG) || fcount == 0 || fcount > max_count {
            return Ok(None);
        }
        if fcount == 1 {
            return Ok(Some(vec![val_off as i32]));
        }
        let off = u64::from(val_off);
        let nbytes = u64::from(fcount) * 4;
        if off < table_end || off.saturating_add(nbytes) > mn_len {
            return Err(ImgError::malformed_bounds(
                "SRW MakerNote tag payload outside MakerNote bounds",
                Some(off),
                mn_len,
                off.saturating_add(nbytes),
            ));
        }
        let bytes = read_chunk_bytes(sub, off, nbytes, budget)?;
        let (words, _) = bytes.as_chunks::<4>();
        Ok(Some(
            words
                .iter()
                .map(|w| read_u32_from(w, big_endian) as i32)
                .collect(),
        ))
    };

    let mut out = SamsungMnMeta::default();
    let key = match key_entry {
        Some(e) => read_i32s(e, 16)?.unwrap_or_default(),
        None => Vec::new(),
    };
    let unkey = |vals: &[i32], idx: usize| -> i64 {
        i64::from(vals[idx]) - i64::from(key.get(idx).copied().unwrap_or(0))
    };
    if let Some(e) = wb_entry
        && e.1 == 4
        && let Some(vals) = read_i32s(e, 4)?
    {
        let (r, g1, g2, b) = (
            unkey(&vals, 0),
            unkey(&vals, 1),
            unkey(&vals, 2),
            unkey(&vals, 3),
        );
        if r > 0 && g1 > 0 && g2 > 0 && b > 0 {
            let g = 0.5 * (g1 as f32 + g2 as f32);
            out.as_shot_neutral = wb_rgb_gains_to_neutral(r as f32, g, b as f32);
        }
    }
    if let Some(e) = blk_entry
        && e.1 == 4
        && let Some(vals) = read_i32s(e, 4)?
    {
        let q = [
            unkey(&vals, 0),
            unkey(&vals, 1),
            unkey(&vals, 2),
            unkey(&vals, 3),
        ];
        if q.iter().all(|&v| (0..=65535).contains(&v)) {
            out.black_rggb = Some([q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]);
        }
    }
    if let Some(e) = area_entry
        && e.1 == 8
        && let Some(vals) = read_i32s(e, 8)?
        && let (Ok(l), Ok(top), Ok(r), Ok(b)) = (
            u32::try_from(vals[4]),
            u32::try_from(vals[5]),
            u32::try_from(vals[6]),
            u32::try_from(vals[7]),
        )
        && r > l
        && b > top
    {
        out.crop_rect = Some([l, top, r - l, b - top]);
    }
    if let Some(cs) = cs_val {
        // Samsung 0xA011: 0 = sRGB, 1 = Adobe RGB.
        out.color_space = match cs {
            0 => Some(1),
            1 => Some(2),
            _ => None,
        };
    }
    Ok(out)
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &SrwPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let (samples, seek_tier) = match &plan.encoding {
        SrwEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
        ),
        SrwEncoding::Huffman { strips, table } => (
            decode_vpred_dpcm_strips_region(
                dctx,
                meta.width,
                strips,
                table,
                [[0; 2]; 2],
                roi,
                "SRW 32772 Huffman DPCM",
            )?,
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
    plan: SrwPlan,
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
    plan: &SrwPlan,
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
