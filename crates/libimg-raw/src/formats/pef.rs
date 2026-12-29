//! Clean-room Pentax / Ricoh PEF container inspector and decoder.
//!
//! Supports:
//! - Standard TIFF 6.0 / TIFF-EP `Photometric = 32803` (CFA) containers from Pentax and
//!   Ricoh Imaging (without `DNGVersion`).
//! - Uncompressed / packed 12-bit & 14-bit (`Compression = 1`, `32769`, and `32773`
//!   MSB-packed 12-bit as on `*ist DS` / `K100D Super`).
//! - Lossless 12-bit and 14-bit `Compression = 65535` 2×2-`vpred` Huffman DPCM using the
//!   per-file prefix-free Huffman table embedded in Pentax MakerNote tag `0x0220`
//!   (zero hardcoded Huffman tables; validated for prefix-freedom and full 12-bit coverage).
//! - Both `AOC\0MM`/`AOC\0II` (file-relative offsets) and `PENTAX \0MM`/`PENTAX \0II`
//!   (MakerNote-relative offsets) MakerNotes: `0x0037` `ColorSpace`, `0x0039` `RawImageSize`,
//!   `0x0200` `BlackPoint`, `0x0201` `WB_RGGBLevels`, `0x0220` `HuffmanTable`, `0x0229`
//!   `SerialNumber`, plus EXIF `0xA302` `CFAPattern`, `0xA001`, `0xA431`, `0xA432`.

use libimg_core::{ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{ParsedIfd, TiffReaderCtx, read_u16_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_PACKBITS_OR_RAW, COMPRESSION_PACKED_RAW, COMPRESSION_PENTAX_PEF,
    COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata, DecodeCtx, ExifCommonMeta,
    PrefixHuff12, RawExec, RawPlan, RawPlanKind, Region, StripChunk, TAG_BITS_PER_SAMPLE,
    TAG_CFA_PATTERN, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_MAKER_NOTE, TiffWalk,
    build_roi_mosaic, check_mosaic_bytes, collect_strips, decode_packed_strips_region,
    decode_vpred_dpcm_strips_region, read_active_area_ifd, read_bounded_ascii, read_cfa_pattern,
    read_common_meta, read_exif_common, read_exif_ifd, read_makernote_ifd_at,
    read_partial_crop_ifd, required_u32, rggb_to_bayer_quad, select_pack_format, select_raw_ifd,
    sum_byte_counts, validate_active_area, validate_bit_depth, validate_default_crop,
    wb_rgb_gains_to_neutral,
};

const TAG_PENTAX_COLOR_SPACE: u16 = 0x0037;
const TAG_PENTAX_RAW_IMAGE_SIZE: u16 = 0x0039;
const TAG_PENTAX_BLACK_POINT: u16 = 0x0200;
const TAG_PENTAX_WB_RGGB: u16 = 0x0201;
const TAG_PENTAX_HUFFMAN: u16 = 0x0220;
const TAG_PENTAX_SERIAL: u16 = 0x0229;

const MAX_PEF_SERIAL_BYTES: u64 = 128;
const PEF_HUFF_HEADER_BYTES: usize = 14;
const MAX_PEF_HUFF_BYTES: u64 = 14 + 16 * 3;

pub(super) struct PefPlan {
    encoding: PefEncoding,
}

enum PefEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    Huffman {
        strips: Vec<StripChunk>,
        table: PrefixHuff12,
    },
}

impl PefPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            PefEncoding::Packed(s) => sum_byte_counts(s.iter().map(|(c, _)| c.byte_count)),
            PefEncoding::Huffman { strips, .. } => {
                sum_byte_counts(strips.iter().map(|c| c.byte_count))
            }
        }
    }
}

#[derive(Default)]
struct PentaxMnMeta {
    black_rggb: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    raw_image_size: Option<[u32; 2]>,
    color_space: Option<u16>,
    serial_number: Option<String>,
    huffman: Option<PrefixHuff12>,
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(
        ctx,
        walk,
        &[
            COMPRESSION_PENTAX_PEF,
            COMPRESSION_PACKBITS_OR_RAW,
            COMPRESSION_PACKED_RAW,
        ],
    )?;
    let (width, height, bit_depth, compression, has_tiff_cfa, tiff_cfa, common, raw_aa, dng_crop) = {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();
        let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "PEF ImageWidth")?;
        let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "PEF ImageLength")?;
        let bps = ctx
            .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(12);
        let bit_depth = validate_bit_depth(bps, "PEF")?;
        let compression = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_UNCOMPRESSED);
        let has_tiff_cfa = raw_ifd.raw_tags.contains_key(&TAG_CFA_PATTERN)
            || ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN);
        let (tiff_cfa, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
        let common = read_common_meta(ctx, raw_ifd, ifd0)?;
        let raw_aa = read_active_area_ifd(ctx, raw_ifd, "PEF")?;
        let dng_crop = read_partial_crop_ifd(ctx, raw_ifd, "PEF")?;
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
    let is_compressed = match compression {
        COMPRESSION_PENTAX_PEF => true,
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW | COMPRESSION_PACKBITS_OR_RAW => false,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Pentax PEF compression {other}"),
                None,
            ));
        }
    };

    let (exif_meta, mn_meta) = read_pef_exif_and_mn(ctx, walk, bit_depth.bits(), is_compressed)?;
    let cfa_pattern = if has_tiff_cfa {
        tiff_cfa
    } else {
        exif_meta.cfa_pattern.unwrap_or(tiff_cfa)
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
        let table = mn_meta.huffman.ok_or_else(|| {
            ImgError::unsupported(
                "compressed Pentax PEF (65535) missing embedded MakerNote Huffman table (0x0220)",
                None,
            )
        })?;
        PefEncoding::Huffman { strips, table }
    } else {
        let packed_only = matches!(
            compression,
            COMPRESSION_PACKED_RAW | COMPRESSION_PACKBITS_OR_RAW
        );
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
        PefEncoding::Packed(packed)
    };

    let active_area = validate_active_area(raw_aa, width, height, "PEF")?;
    let vendor_crop = mn_meta.raw_image_size.and_then(|[cw, ch]| {
        let (al, at, aw, ah) =
            active_area.map_or((0, 0, width, height), |[t, l, b, r]| (l, t, r - l, b - t));
        (cw > 0 && ch > 0 && cw <= aw && ch <= ah).then_some([al, at, cw, ch])
    });
    let default_crop = validate_default_crop(
        dng_crop,
        vendor_crop,
        active_area,
        (width, height),
        "PEF",
        "Pentax RawImageSize",
    )?;
    let black_level = common.black_level.or_else(|| {
        mn_meta
            .black_rggb
            .map(|q| rggb_to_bayer_quad(q, cfa_pattern))
    });

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Pef,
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
        serial_number: mn_meta.serial_number.or(exif_meta.serial_number),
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
        kind: RawPlanKind::Pef(PefPlan { encoding }),
    })
}

fn read_pef_exif_and_mn<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
    bits: u8,
    need_huffman: bool,
) -> ImgResult<(ExifCommonMeta, PentaxMnMeta)> {
    let Some(exif) = read_exif_ifd(ctx, walk)? else {
        return Ok((ExifCommonMeta::default(), PentaxMnMeta::default()));
    };
    let exif_meta = read_exif_common(ctx, &exif, "PEF")?;
    let Some(mn_tag) = exif.raw_tags.get(&TAG_MAKER_NOTE) else {
        return Ok((exif_meta, PentaxMnMeta::default()));
    };
    if mn_tag.payload_bytes < 10 {
        return Ok((exif_meta, PentaxMnMeta::default()));
    }
    ctx.budget.check_metadata_bytes(mn_tag.payload_bytes)?;
    let mn_off = mn_tag.out_of_line_offset;
    let mut head = [0u8; 6];
    ctx.source.read_exact_at(mn_off, &mut head)?;

    if &head[0..4] == b"AOC\0" {
        let mn_be = match &head[4..6] {
            b"MM" => true,
            b"II" => false,
            _ => return Ok((exif_meta, PentaxMnMeta::default())),
        };
        let ifd_off = mn_off
            .checked_add(6)
            .ok_or_else(|| ImgError::overflow("pef_aoc_ifd_off", Some(mn_off), Some(6)))?;
        let mn_ifd = read_makernote_ifd_at(ctx, walk, ifd_off, mn_be, "PEF AOC MakerNote")?;
        let mn_ctx = TiffReaderCtx {
            source: ctx.source,
            header_bytes: ctx.header_bytes,
            source_len: ctx.source_len,
            big_endian: mn_be,
            is_bigtiff: false,
            budget: ctx.budget,
        };
        let mn_meta = extract_pentax_mn(&mn_ctx, &mn_ifd, bits, need_huffman)?;
        return Ok((exif_meta, mn_meta));
    }

    if &head[0..6] == b"PENTAX" {
        let mut rest = [0u8; 4];
        ctx.source.read_exact_at(mn_off + 6, &mut rest)?;
        if &rest[0..2] != b" \0" {
            return Ok((exif_meta, PentaxMnMeta::default()));
        }
        let mn_be = match &rest[2..4] {
            b"MM" => true,
            b"II" => false,
            _ => return Ok((exif_meta, PentaxMnMeta::default())),
        };
        // `PENTAX \0MM/II` uses offsets relative to the start of the MakerNote payload.
        let sub = super::SubSliceSource::new(ctx.source, mn_off, mn_tag.payload_bytes);
        let mn_ctx = TiffReaderCtx {
            source: &sub as &dyn ByteSource,
            header_bytes: 10,
            source_len: sub.len(),
            big_endian: mn_be,
            is_bigtiff: false,
            budget: ctx.budget,
        };
        let ifd_abs = mn_off
            .checked_add(10)
            .ok_or_else(|| ImgError::overflow("pef_pentax_ifd_off", Some(mn_off), Some(10)))?;
        ctx.budget.check_depth(2)?;
        walk.guard.enter(ifd_abs)?;
        let mut local_meta = 0u64;
        let ifd_res = mn_ctx.read_ifd(10, &mut walk.total_entries, &mut local_meta);
        walk.guard.leave();
        let mn_ifd = ifd_res?;
        let mn_meta = extract_pentax_mn(&mn_ctx, &mn_ifd, bits, need_huffman)?;
        return Ok((exif_meta, mn_meta));
    }

    Ok((exif_meta, PentaxMnMeta::default()))
}

fn extract_pentax_mn<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    bits: u8,
    need_huffman: bool,
) -> ImgResult<PentaxMnMeta> {
    let mut out = PentaxMnMeta::default();
    if let Some(tag) = ifd.raw_tags.get(&TAG_PENTAX_BLACK_POINT)
        && tag.count == 4
    {
        let vals = ctx.read_tag_u64_vec(tag)?;
        out.black_rggb = Some([
            vals[0] as f32,
            vals[1] as f32,
            vals[2] as f32,
            vals[3] as f32,
        ]);
    }
    if let Some(tag) = ifd.raw_tags.get(&TAG_PENTAX_WB_RGGB)
        && tag.count == 4
    {
        let vals = ctx.read_tag_u64_vec(tag)?;
        let g = 0.5 * (vals[1] as f32 + vals[2] as f32);
        out.as_shot_neutral = wb_rgb_gains_to_neutral(vals[0] as f32, g, vals[3] as f32);
    }
    if let Some(tag) = ifd.raw_tags.get(&TAG_PENTAX_RAW_IMAGE_SIZE)
        && tag.count == 2
    {
        let vals = ctx.read_tag_u64_vec(tag)?;
        if let (Ok(w), Ok(h)) = (u32::try_from(vals[0]), u32::try_from(vals[1])) {
            out.raw_image_size = Some([w, h]);
        }
    }
    if let Some(cs) = ctx.optional_tag_u64(ifd, TAG_PENTAX_COLOR_SPACE)? {
        // Pentax 0x0037: 0 = sRGB, 1 = Adobe RGB (mapped to EXIF/DNG 1 = sRGB, 2 = Adobe RGB).
        out.color_space = match cs {
            0 => Some(1),
            1 => Some(2),
            _ => None,
        };
    }
    out.serial_number = read_bounded_ascii(
        ctx,
        ifd,
        TAG_PENTAX_SERIAL,
        MAX_PEF_SERIAL_BYTES,
        "PEF MakerNote SerialNumber",
    )?;
    if need_huffman && let Some(tag) = ifd.raw_tags.get(&TAG_PENTAX_HUFFMAN) {
        if tag.payload_bytes > MAX_PEF_HUFF_BYTES {
            return Err(ImgError::malformed_bounds(
                "PEF MakerNote HuffmanTable (0x0220) exceeds maximum size",
                None,
                MAX_PEF_HUFF_BYTES,
                tag.payload_bytes,
            ));
        }
        let bytes = ctx.read_tag_bytes(tag)?;
        out.huffman = Some(parse_pentax_huffman(&bytes, ctx.big_endian, bits)?);
    }
    Ok(out)
}

fn parse_pentax_huffman(bytes: &[u8], big_endian: bool, bits: u8) -> ImgResult<PrefixHuff12> {
    let expected_syms = usize::from(bits) + 1;
    if bytes.len() < PEF_HUFF_HEADER_BYTES {
        return Err(ImgError::malformed_bounds(
            "PEF HuffmanTable (0x0220) shorter than 14-byte header",
            None,
            PEF_HUFF_HEADER_BYTES as u64,
            bytes.len() as u64,
        ));
    }
    let body = bytes.len() - PEF_HUFF_HEADER_BYTES;
    if !body.is_multiple_of(3) {
        return Err(ImgError::malformed(
            format!(
                "PEF HuffmanTable (0x0220) invalid payload length {}",
                bytes.len()
            ),
            None,
        ));
    }
    let nsym = body / 3;
    if !(2..=16).contains(&nsym) || nsym < expected_syms {
        return Err(ImgError::malformed_bounds(
            "PEF HuffmanTable (0x0220) symbol count mismatches bit depth",
            None,
            expected_syms as u64,
            nsym as u64,
        ));
    }
    let mut entries = Vec::with_capacity(nsym);
    for sym in 0..nsym {
        let off = PEF_HUFF_HEADER_BYTES + sym * 2;
        let code12 = read_u16_from(&bytes[off..off + 2], big_endian);
        let len = bytes[PEF_HUFF_HEADER_BYTES + nsym * 2 + sym];
        if !(1..=12).contains(&len) {
            return Err(ImgError::malformed_bounds(
                "PEF HuffmanTable code length must be in 1..=12",
                None,
                12,
                u64::from(len),
            ));
        }
        let shift = 12 - len;
        let low_mask = (1u16 << shift) - 1;
        if code12 >= 4096 || (code12 & low_mask) != 0 {
            return Err(ImgError::malformed(
                format!("PEF HuffmanTable misaligned 12-bit code 0x{code12:04X} for len {len}"),
                None,
            ));
        }
        entries.push((sym as u8, code12 >> shift, len));
    }
    PrefixHuff12::build(&entries, true, "PEF HuffmanTable (0x0220)")
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &PefPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let (samples, seek_tier) = match &plan.encoding {
        PefEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
        ),
        PefEncoding::Huffman { strips, table } => (
            decode_vpred_dpcm_strips_region(
                dctx,
                meta.width,
                strips,
                table,
                [[0; 2]; 2],
                roi,
                "PEF Huffman DPCM",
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
    plan: PefPlan,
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
    plan: &PefPlan,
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
