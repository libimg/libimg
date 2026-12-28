//! Clean-room Nikon NEF container inspector and decoder.
//!
//! Supports:
//! - Standard TIFF/EP IFDs plus optional EXIF (`0x8769`) and Nikon Type 3 MakerNote
//!   (`Nikon\0\x02` + embedded 8-byte TIFF header at offset 10) for `0x0093`
//!   `NEFCompression`, `0x0096` `NEFLinearizationTable`, `0x003D` `BlackLevel`,
//!   and `0x000C` `WB_RBLevels`.
//! - Uncompressed 16-bit and packed 12/14-bit (`Compression` 1, 32769, or 34713
//!   with uncompressed/packed `NEFCompression` codes `2, 5, 6, 7, 9, 10`).
//! - Lossless LJPEG-92 (`Compression` 7, or `34713` streams starting with `0xFFD8`)
//!   with optional `0x0096` / `50712` linearization curve.
//! - `Compression` 34713 unstuffed MSB-first 2×2-`vpred` Huffman DPCM when an
//!   ITU-T T.81 `DHT` table is supplied in TIFF `JPEGTables` (`347`) alongside
//!   `0x0096` `NEFLinearizationTable` (zero embedded proprietary Huffman tables;
//!   headerless fixed-table streams return `UnsupportedFeature`).
//! - Proprietary Nikon HE/HE* TicoRAW (`NEFCompression` 13/14) and Small NEF (`8`)
//!   return typed `ImgError::UnsupportedFeature`.

use libimg_core::{ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, SafeCursor, SliceSource};

use crate::dng::{
    ParsedIfd, TiffReaderCtx, ljpeg, read_chunk_bytes, read_u16_from, read_u32_from, tiff_cur_u16,
};
use crate::unpack::{RawMosaicBuffer, RawPackFormat};

use super::{
    COMPRESSION_JPEG, COMPRESSION_NIKON_NEF, COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED,
    CameraRawFormat, CameraRawMetadata, MsbBitReader, RawPlan, RawPlanKind, StripChunk,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_JPEG_TABLES,
    TAG_NEF_COMPRESSION, TAG_NEF_LINEARIZATION, TiffWalk, apply_curve, build_mosaic,
    check_mosaic_bytes, collect_strips, decode_ljpeg_strips, decode_packed_strips,
    parse_embedded_ifd, read_cfa_pattern, read_common_meta, read_exif_makernote,
    read_linearization_table, required_u32, select_pack_format, select_raw_ifd, validate_bit_depth,
    wb_rgb_gains_to_neutral,
};

const TAG_NIKON_WB_RB_LEVELS: u16 = 0x000C;
const TAG_NIKON_BLACK_LEVEL: u16 = 0x003D;
const MAX_NEF_CURVE_ENTRIES: usize = 16_384;

#[derive(Debug, Clone)]
struct NefCurveInfo {
    vpred: [[u16; 2]; 2],
    curve: Option<Vec<u16>>,
}

#[derive(Default)]
struct NikonMakerMeta {
    nef_compression: Option<u64>,
    curve_info: Option<NefCurveInfo>,
    black_level: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
}

pub(super) struct NefPlan {
    encoding: NefEncoding,
    curve: Option<Vec<u16>>,
}

impl NefPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            NefEncoding::Packed(strips) => {
                super::sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
            NefEncoding::Ljpeg(strips) | NefEncoding::Nef34713 { strips, .. } => {
                super::sum_byte_counts(strips.iter().map(|s| s.byte_count))
            }
        }
    }
}

enum NefEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    Ljpeg(Vec<StripChunk>),
    Nef34713 {
        strips: Vec<StripChunk>,
        vpred: Option<[[u16; 2]; 2]>,
        dht: Option<Box<ljpeg::HuffTable>>,
    },
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(
        ctx,
        walk,
        &[
            COMPRESSION_NIKON_NEF,
            COMPRESSION_PACKED_RAW,
            COMPRESSION_JPEG,
        ],
    )?;
    let maker = if let Some(mn) = read_exif_makernote(ctx, walk)? {
        parse_nikon_makernote(&mn, &mut walk.total_entries, ctx.budget)?
    } else {
        NikonMakerMeta::default()
    };

    let raw_ifd = &walk.ifds[raw_idx].1;
    let ifd0 = walk.ifd0();

    let nef_comp = match maker.nef_compression {
        Some(v) => Some(v),
        None => match ctx.optional_tag_u64(raw_ifd, TAG_NEF_COMPRESSION)? {
            Some(v) => Some(v),
            None => ctx.optional_tag_u64(ifd0, TAG_NEF_COMPRESSION)?,
        },
    };
    if let Some(code) = nef_comp {
        match code {
            13 | 14 => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported proprietary codec: Nikon HE/HE* TicoRAW (NEFCompression={code})"
                    ),
                    None,
                ));
            }
            8 => {
                return Err(ImgError::unsupported(
                    "unsupported Nikon Small NEF YCbCr format (NEFCompression=8)",
                    None,
                ));
            }
            _ => {}
        }
    }

    let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "ImageWidth")?;
    let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "ImageLength")?;
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;
    let bps = ctx
        .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
        .unwrap_or(14);
    let bit_depth = validate_bit_depth(bps, "NEF")?;

    let curve_info = if let Some(info) = maker.curve_info {
        Some(info)
    } else if let Some(tag) = raw_ifd
        .raw_tags
        .get(&TAG_NEF_LINEARIZATION)
        .or_else(|| ifd0.raw_tags.get(&TAG_NEF_LINEARIZATION))
    {
        ctx.budget.check_metadata_bytes(tag.payload_bytes)?;
        let bytes = ctx.read_tag_bytes(tag)?;
        Some(parse_nef_linearization(&bytes, ctx.big_endian, ctx.budget)?)
    } else {
        None
    };

    let std_curve = read_linearization_table(ctx, raw_ifd, ifd0)?;
    let vpred = curve_info.as_ref().map(|c| c.vpred);
    let curve = curve_info.and_then(|c| c.curve).or(std_curve);

    let compression = ctx
        .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
        .unwrap_or(COMPRESSION_UNCOMPRESSED);
    let treat_as_packed = matches!(
        compression,
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW
    ) || (compression == COMPRESSION_NIKON_NEF
        && matches!(nef_comp, Some(2 | 5 | 6 | 7 | 9 | 10)));
    let packed_only = compression == COMPRESSION_PACKED_RAW
        || (compression == COMPRESSION_NIKON_NEF && matches!(nef_comp, Some(5 | 9 | 10)));

    let (encoding, chunks_inspected) = if treat_as_packed {
        let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, false)?;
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
        let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
        (NefEncoding::Packed(packed), n)
    } else if compression == COMPRESSION_JPEG {
        let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
        let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
        (NefEncoding::Ljpeg(strips), n)
    } else if compression == COMPRESSION_NIKON_NEF {
        let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
        let dht = read_optional_dht(ctx, raw_ifd, ifd0)?.map(Box::new);
        let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
        (NefEncoding::Nef34713 { strips, vpred, dht }, n)
    } else {
        return Err(ImgError::unsupported(
            format!("unsupported NEF compression {compression}"),
            None,
        ));
    };

    let (cfa_pattern, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
    let common = read_common_meta(ctx, raw_ifd, ifd0)?;
    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Nef,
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
        black_level: common.black_level.or(maker.black_level),
        white_level: common.white_level,
        as_shot_neutral: common.as_shot_neutral.or(maker.as_shot_neutral),
        color_matrix_1: common.color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
        active_area: None,
        default_crop: None,
        estimated_live_bytes: raw_bytes,
        metadata_bytes: walk.metadata_bytes,
        frames: walk.frames,
        chunks_inspected,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Nef(NefPlan { encoding, curve }),
    })
}

fn read_optional_dht<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<Option<ljpeg::HuffTable>> {
    let Some(tag) = raw_ifd
        .raw_tags
        .get(&TAG_JPEG_TABLES)
        .or_else(|| ifd0.raw_tags.get(&TAG_JPEG_TABLES))
    else {
        return Ok(None);
    };
    ctx.budget.check_metadata_bytes(tag.payload_bytes)?;
    let bytes = ctx.read_tag_bytes(tag)?;
    Ok(Some(ljpeg::parse_first_dht(&bytes)?))
}

fn parse_nikon_makernote(
    mn: &[u8],
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<NikonMakerMeta> {
    // Nikon Type 3 MakerNote: "Nikon\0\x02" + 3 version/pad bytes + embedded TIFF at +10.
    if !mn.starts_with(b"Nikon\0\x02") {
        return Ok(NikonMakerMeta::default());
    }
    if mn.len() < 18 {
        return Err(ImgError::malformed_bounds(
            "truncated Nikon Type 3 MakerNote header",
            Some(0),
            18,
            mn.len() as u64,
        ));
    }
    let tiff = &mn[10..];
    let big_endian = match &tiff[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => {
            return Err(ImgError::malformed(
                "invalid Nikon MakerNote TIFF byte order",
                Some(10),
            ));
        }
    };
    let ver = read_u16_from(&tiff[2..4], big_endian);
    if ver != 42 {
        return Err(ImgError::malformed(
            format!("invalid Nikon MakerNote TIFF version {ver}"),
            Some(12),
        ));
    }
    let ifd_off = u64::from(read_u32_from(&tiff[4..8], big_endian));
    let ifd = parse_embedded_ifd(tiff, 8, ifd_off, big_endian, 2, total_entries, budget)?;
    let src = SliceSource::new(tiff);
    let ctx = TiffReaderCtx {
        source: &src,
        header_bytes: 8,
        source_len: Some(tiff.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };

    let nef_compression = ctx.optional_tag_u64(&ifd, TAG_NEF_COMPRESSION)?;
    let curve_info = if let Some(tag) = ifd.raw_tags.get(&TAG_NEF_LINEARIZATION) {
        let bytes = ctx.read_tag_bytes(tag)?;
        Some(parse_nef_linearization(&bytes, big_endian, budget)?)
    } else {
        None
    };
    let black_level = if let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_BLACK_LEVEL) {
        let vals = ctx.read_tag_f32_vec(tag)?;
        if vals.len() >= 4 {
            Some([vals[0], vals[1], vals[2], vals[3]])
        } else {
            None
        }
    } else {
        None
    };
    let as_shot_neutral = if let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_WB_RB_LEVELS) {
        let vals = ctx.read_tag_f32_vec(tag)?;
        if vals.len() >= 4 {
            let g = 0.5 * (vals[2] + vals[3]);
            wb_rgb_gains_to_neutral(vals[0], g, vals[1])
        } else {
            None
        }
    } else {
        None
    };

    Ok(NikonMakerMeta {
        nef_compression,
        curve_info,
        black_level,
        as_shot_neutral,
    })
}

fn parse_nef_linearization(
    bytes: &[u8],
    big_endian: bool,
    budget: &ResourceBudget,
) -> ImgResult<NefCurveInfo> {
    if bytes.len() < 10 {
        return Err(ImgError::malformed_bounds(
            "NEFLinearizationTable (0x0096) smaller than 10-byte header",
            Some(0),
            10,
            bytes.len() as u64,
        ));
    }
    let mut cur = SafeCursor::new(bytes);
    let v0 = cur.read_u8()?;
    let v1 = cur.read_u8()?;
    let vpred = [
        [
            tiff_cur_u16(&mut cur, big_endian)?,
            tiff_cur_u16(&mut cur, big_endian)?,
        ],
        [
            tiff_cur_u16(&mut cur, big_endian)?,
            tiff_cur_u16(&mut cur, big_endian)?,
        ],
    ];
    let require_curve = match v0 {
        0x46 => false,
        0x44 => true,
        0x48 if matches!(v1, 0x00 | 0x10 | 0x20) => true,
        _ => {
            return Err(ImgError::unsupported(
                format!("unsupported NEFLinearizationTable version (0x{v0:02X}, 0x{v1:02X})"),
                Some(0),
            ));
        }
    };
    if !require_curve && cur.is_empty() {
        return Ok(NefCurveInfo { vpred, curve: None });
    }
    let csize = usize::from(tiff_cur_u16(&mut cur, big_endian)?);
    if csize == 0 {
        if require_curve {
            return Err(ImgError::malformed(
                "lossy NEFLinearizationTable curve count must be non-zero",
                Some(10),
            ));
        }
        return Ok(NefCurveInfo { vpred, curve: None });
    }
    if csize > MAX_NEF_CURVE_ENTRIES {
        return Err(ImgError::malformed_bounds(
            "NEFLinearizationTable curve count exceeds 16384",
            Some(10),
            MAX_NEF_CURVE_ENTRIES as u64,
            csize as u64,
        ));
    }
    let needed = csize * 2;
    budget.check_metadata_bytes(needed as u64)?;
    if cur.remaining() < needed {
        return Err(ImgError::malformed_bounds(
            "truncated NEFLinearizationTable curve entries",
            Some(cur.stream_offset()),
            needed as u64,
            cur.remaining() as u64,
        ));
    }
    let mut curve = Vec::with_capacity(csize);
    for _ in 0..csize {
        curve.push(tiff_cur_u16(&mut cur, big_endian)?);
    }
    Ok(NefCurveInfo {
        vpred,
        curve: Some(curve),
    })
}

fn decode_nef_vpred_dpcm(
    src: &[u8],
    width: usize,
    rows: usize,
    mut vpred: [[i32; 2]; 2],
    tbl: &ljpeg::HuffTable,
    max_val: i32,
    out: &mut Vec<u16>,
) -> ImgResult<()> {
    let mut br = MsbBitReader::new(src, "NEF Huffman DPCM");
    for y in 0..rows {
        let ry = y & 1;
        let mut hpred = [vpred[ry][0], vpred[ry][1]];
        for x in 0..width {
            let ssss = tbl.decode_with(|| br.read_bit())?;
            let diff = match ssss {
                0 => 0i32,
                16 => -32768i32,
                n @ 1..=15 => {
                    let bits = br.read_bits(n)? as i32;
                    let half = 1i32 << (n - 1);
                    if bits < half {
                        bits - ((1i32 << n) - 1)
                    } else {
                        bits
                    }
                }
                other => {
                    return Err(ImgError::malformed(
                        format!("NEF Huffman DPCM invalid SSSS category {other}"),
                        None,
                    ));
                }
            };
            let cx = x & 1;
            let val = if x < 2 {
                let next = vpred[ry][cx].saturating_add(diff);
                vpred[ry][cx] = next;
                hpred[cx] = next;
                next
            } else {
                let next = hpred[cx].saturating_add(diff);
                hpred[cx] = next;
                next
            };
            if val < 0 || val > max_val {
                return Err(ImgError::malformed(
                    format!("NEF Huffman DPCM sample {val} out of range 0..={max_val}"),
                    None,
                ));
            }
            out.push(val as u16);
        }
    }
    Ok(())
}

pub(super) fn decode<S: ByteSource + ?Sized>(
    source: &S,
    meta: &CameraRawMetadata,
    plan: NefPlan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let mask = u16::MAX >> (16 - meta.bit_depth.bits());
    let (mut samples, seek_tier) = match plan.encoding {
        NefEncoding::Packed(strips) => (
            decode_packed_strips(source, meta.width, meta.height, &strips, budget)?,
            SeekTier::TierBStrip1D,
        ),
        NefEncoding::Ljpeg(strips) => (
            decode_ljpeg_strips(source, meta.width, meta.height, &strips, mask, budget)?,
            SeekTier::TierCSequential,
        ),
        NefEncoding::Nef34713 { strips, vpred, dht } => {
            let raw_bytes = check_mosaic_bytes(meta.width, meta.height, budget)?;
            super::check_total_bytes_read(strips.iter().map(|s| s.byte_count), budget)?;
            let max_chunk = strips.iter().map(|s| s.byte_count).max().unwrap_or(0);
            budget.check_alloc_bytes(raw_bytes.saturating_add(max_chunk))?;
            let px = usize::try_from(raw_bytes / 2)
                .map_err(|_| ImgError::overflow("nef_pixels_usize", Some(raw_bytes / 2), None))?;
            let row_scratch = super::ljpeg_row_scratch_bytes(meta.width);
            let single_strip = strips.len() == 1;
            let mut out = Vec::new();
            for s in strips {
                let buf = read_chunk_bytes(source, s.offset, s.byte_count, budget)?;
                if buf.starts_with(&[0xFF, 0xD8, 0xFF]) {
                    if single_strip {
                        budget.check_alloc_bytes(
                            raw_bytes
                                .saturating_add(s.byte_count)
                                .saturating_add(row_scratch),
                        )?;
                        let mut dec = ljpeg::decode_ljpeg(
                            &buf,
                            meta.width as usize,
                            s.rows as usize,
                            budget,
                        )?;
                        if mask != u16::MAX {
                            for v in &mut dec {
                                *v &= mask;
                            }
                        }
                        out = dec;
                    } else {
                        let strip_raw = u64::from(meta.width)
                            .saturating_mul(u64::from(s.rows))
                            .saturating_mul(2);
                        budget.check_alloc_bytes(
                            raw_bytes
                                .saturating_add(s.byte_count)
                                .saturating_add(strip_raw)
                                .saturating_add(row_scratch),
                        )?;
                        let dec = ljpeg::decode_ljpeg(
                            &buf,
                            meta.width as usize,
                            s.rows as usize,
                            budget,
                        )?;
                        drop(buf);
                        if out.capacity() == 0 {
                            out.reserve_exact(px);
                        }
                        for v in dec {
                            out.push(v & mask);
                        }
                    }
                } else if let (Some(vp), Some(tbl)) = (vpred, dht.as_deref()) {
                    if out.capacity() == 0 {
                        out.reserve_exact(px);
                    }
                    let vp_i32 = [
                        [i32::from(vp[0][0]), i32::from(vp[0][1])],
                        [i32::from(vp[1][0]), i32::from(vp[1][1])],
                    ];
                    decode_nef_vpred_dpcm(
                        &buf,
                        meta.width as usize,
                        s.rows as usize,
                        vp_i32,
                        tbl,
                        i32::from(mask),
                        &mut out,
                    )?;
                } else {
                    return Err(ImgError::unsupported(
                        "Nikon NEF compression 34713 headerless fixed-table Huffman stream requires an embedded LJPEG-92 header or JPEGTables DHT",
                        Some(s.offset),
                    ));
                }
            }
            (out, SeekTier::TierCSequential)
        }
    };
    if let Some(curve) = &plan.curve {
        apply_curve(&mut samples, curve, mask);
    }
    build_mosaic(meta, samples, seek_tier, None)
}
