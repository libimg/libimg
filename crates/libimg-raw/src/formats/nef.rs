//! Clean-room Nikon NEF container inspector and decoder.
//!
//! Supports:
//! - Standard TIFF/EP IFDs plus optional EXIF (`0x8769`) and `CycleGuard`-protected
//!   Nikon Type 3 MakerNote (`Nikon\0\x02` + embedded 8-byte TIFF header at offset 10)
//!   for `0x000C` `WB_RBLevels` (canonical plaintext WB; `0x000D` is `ProgramShift` and
//!   is intentionally not interpreted as WB), `0x001B` `CropHiSpeed` (7-entry), `0x001D`
//!   `SerialNumber`, `0x001E` `ColorSpace` (`1` = sRGB, `2` = Adobe RGB), `0x003D`
//!   `BlackLevel`, `0x0045` `CropArea`/`CropHiSpeed` (4-entry `[x, y, w, h]` or 7-entry;
//!   validated against sensor/`ActiveArea` into `default_crop`, recognizing pre-cropped
//!   FX DX/1.2×/5:4 frames), `0x0084` `LensInfo` (`0/0` manual-lens rationals mapped to
//!   `0.0`), `0x008C` `ContrastCurve` (`<= 4096` `SHORT` / `<= 8192` `BYTE`/`UNDEFINED`),
//!   `0x0093` `NEFCompression`, `0x0096`
//!   `NEFLinearizationTable`, unencrypted `0x0097` `ColorBalance` (`0100`/`0102`/`0103`;
//!   encrypted `02xx` blobs are left undecrypted with zero embedded proprietary S-box
//!   tables), and optional `ColorMatrix1` (`50721`), alongside TIFF/DNG `ActiveArea`
//!   (`50829`) and `DefaultCropOrigin`/`DefaultCropSize` (`50719`/`50720`).
//! - Uncompressed 16-bit and packed 12/14-bit, stripped or tiled (`Compression` 1,
//!   32769, or 34713 with uncompressed/packed `NEFCompression` codes `2, 5, 6, 7, 9, 10`).
//! - Lossless LJPEG-92, stripped or tiled (`Compression` 7, or `34713` streams starting
//!   with `0xFFD8FF`) with optional `0x0096` / `50712` linearization curve.
//! - `Compression` 34713 unstuffed MSB-first 2×2-`vpred` Huffman DPCM, stripped or tiled,
//!   when an ITU-T T.81 `DHT` table is supplied in TIFF `JPEGTables` (`347`) alongside
//!   `0x0096` `NEFLinearizationTable`, or for headerless lossless `0x0096` version
//!   `(0x46, 0x30)` (12-bit 13-symbol and 14-bit 15-symbol complete canonical Huffman tables),
//!   plus 12-bit lossy `(0x44, 0x10)` / `(0x44, 0x20)` (observed categories `0..=9`) and
//!   14-bit lossy type 2 `(0x44, 0x20)` (observed categories `0..=12`, 257-knot curve),
//!   independently recovered from CC0-1.0 Nikon D2H / D70 / D200 / D300 / D3 / Z 30
//!   bitstreams (accelerated via `HuffTable`'s 10-bit fast lookup; unobserved prefixes fail
//!   closed and other headerless fixed-table streams return `UnsupportedFeature`).
//! - Seekable tile- and strip-skipping ROI decoding (`decode_roi`) with odd-origin Bayer
//!   CFA phase shifting, plus budget-capped parallel multi-tile/strip dispatch.
//! - Proprietary Nikon HE/HE* TicoRAW (`NEFCompression` 13/14) and Small NEF (`8`)
//!   return typed `ImgError::UnsupportedFeature`.

use libimg_core::{ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, CycleGuard, SafeCursor, SliceSource};

use crate::dng::{
    ParsedIfd, TiffReaderCtx, ljpeg, read_chunk_bytes, read_u16_from, read_u32_from, tiff_cur_u16,
};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, shift_bayer_pattern};

use super::{
    COMPRESSION_JPEG, COMPRESSION_NIKON_NEF, COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED,
    CameraRawFormat, CameraRawMetadata, DecodeCtx, MsbBitReader, RawExec, RawPlan, RawPlanKind,
    Region, StripChunk, StripSpan, TAG_BITS_PER_SAMPLE, TAG_COLOR_MATRIX_1, TAG_COMPRESSION,
    TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_JPEG_TABLES, TAG_NEF_COMPRESSION, TAG_NEF_LINEARIZATION,
    TAG_TILE_OFFSETS, TYPE_BYTE, TYPE_RATIONAL, TYPE_SHORT, TYPE_UNDEFINED, TiffWalk, TileChunk,
    TileDecoder, TileGrid, TileSlice, alloc_px_count, apply_curve, build_mosaic,
    check_mosaic_bytes, collect_strips, collect_tiles, copy_strip_rows, decode_ljpeg_strips_region,
    decode_packed_strips_region, decode_tiles_region, intersecting_strips, parse_embedded_ifd,
    read_active_area_ifd, read_bounded_ascii, read_cfa_pattern, read_common_meta,
    read_exif_makernote, read_linearization_table, read_partial_crop_ifd, required_u32,
    select_pack_format, select_raw_ifd, split_row_bands, tile_grid_from, validate_active_area,
    validate_bit_depth, validate_default_crop, wb_rgb_gains_to_neutral,
};

const TAG_NIKON_WB_RB_LEVELS: u16 = 0x000C;
const TAG_NIKON_CROP_HI_SPEED_STD: u16 = 0x001B;
const TAG_NIKON_SERIAL_NUMBER: u16 = 0x001D;
const TAG_NIKON_COLOR_SPACE: u16 = 0x001E;
const TAG_NIKON_BLACK_LEVEL: u16 = 0x003D;
const TAG_NIKON_CROP_AREA: u16 = 0x0045;
const TAG_NIKON_LENS_INFO: u16 = 0x0084;
const TAG_NIKON_CONTRAST_CURVE: u16 = 0x008C;
const TAG_NIKON_COLOR_BALANCE: u16 = 0x0097;

const MAX_NEF_CURVE_ENTRIES: usize = 16_384;
const MAX_NIKON_MN_IFDS: u32 = 8;
const MAX_NIKON_SERIAL_BYTES: u64 = 128;
const MAX_NIKON_QUAD_ENTRIES: u64 = 16;
const MAX_NIKON_COLOR_BALANCE_BYTES: u64 = 16_384;
const MAX_NIKON_CONTRAST_ENTRIES: u64 = 4_096;
const MAX_NIKON_CONTRAST_BYTES: u64 = 8_192;
const HUFF_FAST_PEEK_BITS: u32 = 23;

/// Canonical 15-symbol Huffman table for headerless Nikon 14-bit lossless
/// `Compression=34713` (`NEFLinearizationTable` version `0x46, 0x30`),
/// independently recovered from CC0-1.0 Nikon D3 / Z 30 camera bitstreams.
const NEF_LOSSLESS_14_BITS: [u8; 16] = [0, 1, 4, 2, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0];
const NEF_LOSSLESS_14_VALS: [u8; 15] = [7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14];

/// Complete 13-symbol canonical Huffman table (`Kraft = 1.0`) for headerless 12-bit lossless
/// Nikon `Compression=34713` (`0x0096` version `0x46, 0x30`), independently recovered from
/// CC0-1.0 Nikon D3 and D300 fixtures.
const NEF_LOSSLESS_12_BITS: [u8; 16] = [0, 1, 4, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const NEF_LOSSLESS_12_VALS: [u8; 13] = [5, 4, 6, 3, 7, 2, 8, 1, 9, 0, 10, 11, 12];

/// Observed 10-symbol canonical Huffman prefix table (`0..=9`) for headerless 12-bit lossy
/// Nikon `Compression=34713` (`0x0096` versions `0x44, 0x10` and `0x44, 0x20`), independently
/// recovered from CC0-1.0 Nikon D2H, D70, D200, and D300 fixtures. Unobserved prefix `1111111`
/// remains unassigned and fails closed.
const NEF_LOSSY_12_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const NEF_LOSSY_12_VALS: [u8; 10] = [5, 4, 3, 6, 2, 7, 1, 0, 8, 9];

/// Observed 13-symbol canonical Huffman prefix table (`0..=12`) for headerless 14-bit lossy
/// type 2 Nikon `Compression=34713` (`0x0096` version `0x44, 0x20`), independently recovered
/// from CC0-1.0 Nikon D3 and D300 fixtures. Unobserved prefix `111111111` remains unassigned
/// and fails closed.
const NEF_LOSSY_14_BITS: [u8; 16] = [0, 1, 4, 3, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const NEF_LOSSY_14_VALS: [u8; 13] = [5, 6, 4, 7, 8, 3, 9, 2, 1, 0, 10, 11, 12];

#[derive(Debug, Clone)]
struct NefCurveInfo {
    version: (u8, u8),
    vpred: [[u16; 2]; 2],
    curve: Option<Vec<u16>>,
}

#[derive(Debug, Clone, Copy)]
struct NikonCrop {
    rect: [u32; 4],
    orig: Option<(u32, u32)>,
}

#[derive(Default)]
struct NikonMakerMeta {
    nef_compression: Option<u64>,
    curve_info: Option<NefCurveInfo>,
    black_level: Option<[f32; 4]>,
    wb_rb_neutral: Option<[f32; 3]>,
    color_balance_neutral: Option<[f32; 3]>,
    color_matrix_1: Option<[[f32; 3]; 3]>,
    serial_number: Option<String>,
    color_space: Option<u16>,
    crop_area: Option<NikonCrop>,
    crop_hi_speed: Option<NikonCrop>,
    lens_info: Option<[f32; 4]>,
    contrast_curve: Option<Vec<u16>>,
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
            NefEncoding::PackedTiles { tiles, .. } => {
                super::sum_byte_counts(tiles.iter().map(|(t, _)| t.byte_count))
            }
            NefEncoding::Ljpeg(strips) | NefEncoding::Nef34713 { strips, .. } => {
                super::sum_byte_counts(strips.iter().map(|s| s.byte_count))
            }
            NefEncoding::LjpegTiles { tiles, .. } | NefEncoding::Nef34713Tiles { tiles, .. } => {
                super::sum_byte_counts(tiles.iter().map(|t| t.byte_count))
            }
        }
    }
}

enum NefEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    PackedTiles {
        grid: TileGrid,
        tiles: Vec<(TileChunk, RawPackFormat)>,
    },
    Ljpeg(Vec<StripChunk>),
    LjpegTiles {
        grid: TileGrid,
        tiles: Vec<TileChunk>,
    },
    Nef34713 {
        strips: Vec<StripChunk>,
        vpred: Option<[[u16; 2]; 2]>,
        dht: Option<Box<ljpeg::HuffTable>>,
    },
    Nef34713Tiles {
        grid: TileGrid,
        tiles: Vec<TileChunk>,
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
    let curve_version = curve_info.as_ref().map(|c| c.version);
    let vpred = curve_info.as_ref().map(|c| c.vpred);
    let mut curve = curve_info.and_then(|c| c.curve).or(std_curve);
    // Nikon lossy type 2 (`0x44, 0x20`) stores a 257-knot piecewise-linear curve spanning
    // `0..=(1 << bits)` (step 16 for 12-bit, step 64 for 14-bit).
    if curve_version == Some((0x44, 0x20))
        && matches!(bit_depth.bits(), 12 | 14)
        && let Some(knots) = curve.as_ref()
        && knots.len() == 257
    {
        let full = 1usize << bit_depth.bits();
        let step = full / 256;
        ctx.budget.check_metadata_bytes(((full + 1) * 2) as u64)?;
        let mut expanded = Vec::with_capacity(full + 1);
        let step_u = step as u32;
        for i in 0..256 {
            let a = u32::from(knots[i]);
            let b = u32::from(knots[i + 1]);
            for j in 0..step_u {
                expanded.push(((a * (step_u - j) + b * j) / step_u) as u16);
            }
        }
        expanded.push(knots[256]);
        curve = Some(expanded);
    }

    let compression = ctx
        .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
        .unwrap_or(COMPRESSION_UNCOMPRESSED);
    let is_tiled = raw_ifd.raw_tags.contains_key(&TAG_TILE_OFFSETS);
    let treat_as_packed = matches!(
        compression,
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW
    ) || (compression == COMPRESSION_NIKON_NEF
        && matches!(nef_comp, Some(2 | 5 | 6 | 7 | 9 | 10)));
    let packed_only = compression == COMPRESSION_PACKED_RAW
        || (compression == COMPRESSION_NIKON_NEF && matches!(nef_comp, Some(5 | 9 | 10)));

    let (encoding, chunks_inspected) = if treat_as_packed {
        if is_tiled {
            let (cols, rows, tiles) = collect_tiles(ctx, raw_ifd, width, height, raw_bytes, false)?;
            let grid = tile_grid_from(cols, rows, &tiles, "Nikon NEF")?;
            let mut packed = Vec::with_capacity(tiles.len());
            for t in tiles {
                let pack = select_pack_format(
                    t.tile_w,
                    t.tile_h,
                    bit_depth.bits(),
                    ctx.big_endian,
                    t.byte_count,
                    packed_only,
                )?;
                packed.push((t, pack));
            }
            let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
            (
                NefEncoding::PackedTiles {
                    grid,
                    tiles: packed,
                },
                n,
            )
        } else {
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
        }
    } else if compression == COMPRESSION_JPEG {
        if is_tiled {
            let (cols, rows, tiles) = collect_tiles(ctx, raw_ifd, width, height, raw_bytes, true)?;
            let grid = tile_grid_from(cols, rows, &tiles, "Nikon NEF")?;
            let n = u32::try_from(tiles.len()).unwrap_or(u32::MAX);
            (NefEncoding::LjpegTiles { grid, tiles }, n)
        } else {
            let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
            let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
            (NefEncoding::Ljpeg(strips), n)
        }
    } else if compression == COMPRESSION_NIKON_NEF {
        let dht = match read_optional_dht(ctx, raw_ifd, ifd0)? {
            Some(t) => Some(Box::new(t)),
            None => match (curve_version, bit_depth.bits()) {
                (Some((0x46, 0x30)), 14) => Some(Box::new(ljpeg::HuffTable::build(
                    &NEF_LOSSLESS_14_BITS,
                    NEF_LOSSLESS_14_VALS.to_vec(),
                )?)),
                (Some((0x46, 0x30)), 12) => Some(Box::new(ljpeg::HuffTable::build(
                    &NEF_LOSSLESS_12_BITS,
                    NEF_LOSSLESS_12_VALS.to_vec(),
                )?)),
                (Some((0x44, 0x10 | 0x20)), 12) => Some(Box::new(ljpeg::HuffTable::build(
                    &NEF_LOSSY_12_BITS,
                    NEF_LOSSY_12_VALS.to_vec(),
                )?)),
                (Some((0x44, 0x20)), 14) => Some(Box::new(ljpeg::HuffTable::build(
                    &NEF_LOSSY_14_BITS,
                    NEF_LOSSY_14_VALS.to_vec(),
                )?)),
                _ => None,
            },
        };
        if is_tiled {
            let (cols, rows, tiles) = collect_tiles(ctx, raw_ifd, width, height, raw_bytes, true)?;
            let grid = tile_grid_from(cols, rows, &tiles, "Nikon NEF")?;
            let n = u32::try_from(tiles.len()).unwrap_or(u32::MAX);
            (
                NefEncoding::Nef34713Tiles {
                    grid,
                    tiles,
                    vpred,
                    dht,
                },
                n,
            )
        } else {
            let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
            let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
            (NefEncoding::Nef34713 { strips, vpred, dht }, n)
        }
    } else {
        return Err(ImgError::unsupported(
            format!("unsupported NEF compression {compression}"),
            None,
        ));
    };

    let nikon_crop_area = resolve_nikon_crop(maker.crop_area, width, height, "0x0045")?;
    let nikon_crop_hs = resolve_nikon_crop(maker.crop_hi_speed, width, height, "0x001B")?;
    let nikon_crop = nikon_crop_area.or(nikon_crop_hs);
    let raw_active = match read_active_area_ifd(ctx, raw_ifd, "Nikon NEF")? {
        Some(a) => Some(a),
        None => read_active_area_ifd(ctx, ifd0, "Nikon NEF")?,
    };
    let active_area = validate_active_area(raw_active, width, height, "Nikon NEF")?;
    let dng_crop = match read_partial_crop_ifd(ctx, raw_ifd, "Nikon NEF")? {
        Some(c) => Some(c),
        None => read_partial_crop_ifd(ctx, ifd0, "Nikon NEF")?,
    };
    let default_crop = validate_default_crop(
        dng_crop,
        nikon_crop,
        active_area,
        (width, height),
        "Nikon NEF",
        "CropHiSpeed",
    )?;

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
        as_shot_neutral: common
            .as_shot_neutral
            .or(maker.wb_rb_neutral)
            .or(maker.color_balance_neutral),
        color_matrix_1: common.color_matrix_1.or(maker.color_matrix_1),
        calibration_illuminant1: common.calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: maker.serial_number,
        color_space: maker.color_space,
        lens_info: maker.lens_info,
        contrast_curve: maker.contrast_curve,
        dynamic_range: None,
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

fn resolve_nikon_crop(
    crop: Option<NikonCrop>,
    width: u32,
    height: u32,
    tag_label: &str,
) -> ImgResult<Option<[u32; 4]>> {
    let Some(NikonCrop {
        rect: [cx, cy, cw, ch],
        orig,
    }) = crop
    else {
        return Ok(None);
    };
    // On Nikon FX bodies shooting DX / 1.2x / 5:4 (and full-frame uncropped 0x001B),
    // the RAW IFD is already cropped to `crop_w x crop_h` while `orig_w x orig_h`
    // records the full sensor (already bounds-checked during parsing).
    if cw == width && ch == height && orig.is_some_and(|(ow, oh)| ow > 0 && oh > 0) {
        return Ok(None);
    }
    let xe = cx.checked_add(cw);
    let ye = cy.checked_add(ch);
    if cw == 0 || ch == 0 || xe.is_none_or(|v| v > width) || ye.is_none_or(|v| v > height) {
        return Err(ImgError::malformed_bounds(
            format!(
                "Nikon NEF CropHiSpeed ({tag_label}) [{cx}, {cy}, {cw}, {ch}] exceeds sensor {width}x{height}"
            ),
            None,
            u64::from(width.max(height)),
            u64::from(cx.saturating_add(cw).max(cy.saturating_add(ch))),
        ));
    }
    Ok(Some([cx, cy, cw, ch]))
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

fn parse_nikon_color_balance(bytes: &[u8]) -> ImgResult<Option<[f32; 3]>> {
    if bytes.len() < 4 {
        return Ok(None);
    }
    let read_be4 = |off: usize, ver: &str| -> ImgResult<[f32; 4]> {
        let need = off + 8;
        if bytes.len() < need {
            return Err(ImgError::malformed_bounds(
                format!("truncated Nikon ColorBalance (0x0097) version {ver}"),
                Some(off as u64),
                need as u64,
                bytes.len() as u64,
            ));
        }
        Ok([
            f32::from(u16::from_be_bytes([bytes[off], bytes[off + 1]])),
            f32::from(u16::from_be_bytes([bytes[off + 2], bytes[off + 3]])),
            f32::from(u16::from_be_bytes([bytes[off + 4], bytes[off + 5]])),
            f32::from(u16::from_be_bytes([bytes[off + 6], bytes[off + 7]])),
        ])
    };
    match &bytes[0..4] {
        // Plaintext WB_RBGGLevels at byte offset 72 (BE u16[4]).
        b"0100" => {
            let [r, b, g1, g2] = read_be4(72, "0100")?;
            Ok(wb_rgb_gains_to_neutral(r, 0.5 * (g1 + g2), b))
        }
        // Plaintext WB_RGGBLevels at byte offset 10 (BE u16[4]).
        b"0102" => {
            let [r, g1, g2, b] = read_be4(10, "0102")?;
            Ok(wb_rgb_gains_to_neutral(r, 0.5 * (g1 + g2), b))
        }
        // Plaintext WB_RGBGLevels at byte offset 20 (BE u16[4]).
        b"0103" => {
            let [r, g1, b, g2] = read_be4(20, "0103")?;
            Ok(wb_rgb_gains_to_neutral(r, 0.5 * (g1 + g2), b))
        }
        // Encrypted 02xx variants require proprietary substitution tables; leave undecrypted
        // and fall back to plaintext 0x000C WB_RBLevels / 50728 AsShotNeutral.
        _ => Ok(None),
    }
}

fn parse_nikon_crop_7(vals: &[u64], tag_label: &str) -> ImgResult<Option<NikonCrop>> {
    let mut v = [0u32; 7];
    for (dst, &src) in v.iter_mut().zip(vals) {
        *dst = u32::try_from(src).map_err(|_| {
            ImgError::malformed(
                format!("Nikon CropHiSpeed ({tag_label}) entry overflows u32"),
                None,
            )
        })?;
    }
    let [mode, orig_w, orig_h, crop_w, crop_h, crop_x, crop_y] = v;
    if mode == 0 && crop_w == 0 && crop_h == 0 && crop_x == 0 && crop_y == 0 {
        return Ok(None);
    }
    if crop_w == 0 || crop_h == 0 {
        return Err(ImgError::malformed(
            format!("Nikon CropHiSpeed ({tag_label}) cropped dimensions must be non-zero"),
            None,
        ));
    }
    let orig = if orig_w > 0 && orig_h > 0 {
        let xe = crop_x.checked_add(crop_w);
        let ye = crop_y.checked_add(crop_h);
        if xe.is_none_or(|e| e > orig_w) || ye.is_none_or(|e| e > orig_h) {
            return Err(ImgError::malformed_bounds(
                format!(
                    "Nikon CropHiSpeed ({tag_label}) [{crop_x}, {crop_y}, {crop_w}, {crop_h}] exceeds declared {orig_w}x{orig_h}"
                ),
                None,
                u64::from(orig_w.max(orig_h)),
                u64::from(
                    crop_x
                        .saturating_add(crop_w)
                        .max(crop_y.saturating_add(crop_h)),
                ),
            ));
        }
        Some((orig_w, orig_h))
    } else {
        None
    };
    Ok(Some(NikonCrop {
        rect: [crop_x, crop_y, crop_w, crop_h],
        orig,
    }))
}

fn parse_nikon_crop_area<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<NikonCrop>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_CROP_AREA) else {
        return Ok(None);
    };
    // Real Nikon Z-series bodies store 0x0045 (CropArea) as 4 entries `[x, y, w, h]`;
    // also accept the 7-entry CropHiSpeed layout `[mode, orig_w, orig_h, w, h, x, y]`.
    if tag.count == 4 {
        let vals = ctx.read_tag_u64_vec(tag)?;
        let mut v = [0u32; 4];
        for (dst, &src) in v.iter_mut().zip(&vals) {
            *dst = u32::try_from(src).map_err(|_| {
                ImgError::malformed("Nikon CropArea (0x0045) entry overflows u32", None)
            })?;
        }
        if v == [0, 0, 0, 0] {
            return Ok(None);
        }
        if v[2] == 0 || v[3] == 0 {
            return Err(ImgError::malformed(
                "Nikon CropArea (0x0045) cropped dimensions must be non-zero",
                None,
            ));
        }
        return Ok(Some(NikonCrop {
            rect: v,
            orig: None,
        }));
    }
    if tag.count != 7 {
        return Err(ImgError::malformed_bounds(
            "Nikon CropArea/CropHiSpeed (0x0045) must contain 4 or 7 entries",
            None,
            7,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    parse_nikon_crop_7(&vals, "0x0045")
}

fn parse_nikon_crop_hi_speed<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<NikonCrop>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_CROP_HI_SPEED_STD) else {
        return Ok(None);
    };
    if tag.count != 7 {
        return Err(ImgError::malformed_bounds(
            "Nikon CropHiSpeed (0x001B) must contain 7 entries",
            None,
            7,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    parse_nikon_crop_7(&vals, "0x001B")
}

fn parse_nikon_lens_info<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<[f32; 4]>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_LENS_INFO) else {
        return Ok(None);
    };
    if tag.count != 4 {
        return Err(ImgError::malformed_bounds(
            "Nikon LensInfo (0x0084) must contain 4 entries",
            None,
            4,
            tag.count,
        ));
    }
    let info = if tag.field_type == TYPE_RATIONAL {
        // Manual/non-CPU lenses emit `0/0` for unknown focal length or aperture;
        // map `0/0` -> `0.0` while keeping non-zero-numerator `n/0` fail-closed.
        let bytes = ctx.read_tag_bytes(tag)?;
        let mut out = [0.0f32; 4];
        let (chunks, _) = bytes.as_chunks::<8>();
        for (dst, ch) in out.iter_mut().zip(chunks) {
            let num = read_u32_from(&ch[0..4], ctx.big_endian);
            let den = read_u32_from(&ch[4..8], ctx.big_endian);
            if den == 0 {
                if num == 0 {
                    *dst = 0.0;
                } else {
                    return Err(ImgError::malformed(
                        "Nikon LensInfo (0x0084) RATIONAL has zero denominator",
                        None,
                    ));
                }
            } else {
                *dst = (f64::from(num) / f64::from(den)) as f32;
            }
        }
        out
    } else {
        let vals = ctx.read_tag_f32_vec(tag)?;
        [vals[0], vals[1], vals[2], vals[3]]
    };
    if !info.iter().all(|v| v.is_finite() && *v >= 0.0) || info[0] > info[1] {
        return Err(ImgError::malformed(
            "Nikon LensInfo (0x0084) entries must be finite, >= 0, with min_focal <= max_focal",
            None,
        ));
    }
    Ok(Some(info))
}

fn parse_nikon_contrast_curve<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    big_endian: bool,
) -> ImgResult<Option<Vec<u16>>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_CONTRAST_CURVE) else {
        return Ok(None);
    };
    if tag.count == 0 {
        return Ok(None);
    }
    let max_count = if matches!(tag.field_type, TYPE_BYTE | TYPE_UNDEFINED) {
        // Real Nikon bodies (e.g. D2H) store 0x008C as a 4160-byte UNDEFINED blob.
        MAX_NIKON_CONTRAST_BYTES
    } else {
        MAX_NIKON_CONTRAST_ENTRIES
    };
    if tag.count > max_count || tag.payload_bytes > MAX_NIKON_CONTRAST_BYTES {
        return Err(ImgError::malformed_bounds(
            "Nikon ContrastCurve (0x008C) exceeds 4096 SHORT entries / 8192 bytes",
            None,
            max_count,
            tag.count.max(tag.payload_bytes),
        ));
    }
    ctx.budget.check_metadata_bytes(tag.payload_bytes)?;
    match tag.field_type {
        TYPE_SHORT => {
            let bytes = ctx.read_tag_bytes(tag)?;
            let (pairs, _) = bytes.as_chunks::<2>();
            Ok(Some(
                pairs.iter().map(|p| read_u16_from(p, big_endian)).collect(),
            ))
        }
        TYPE_BYTE | TYPE_UNDEFINED => {
            let bytes = ctx.read_tag_bytes(tag)?;
            Ok(Some(bytes.into_iter().map(u16::from).collect()))
        }
        _ => Ok(None),
    }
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
    let mut cur = u64::from(read_u32_from(&tiff[4..8], big_endian));
    if cur < 8 {
        return Err(ImgError::malformed_bounds(
            "embedded MakerNote IFD offset overlaps header",
            Some(cur),
            8,
            cur,
        ));
    }
    let src = SliceSource::new(tiff);
    let ctx = TiffReaderCtx {
        source: &src as &dyn ByteSource,
        header_bytes: 8,
        source_len: Some(tiff.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };

    let mut guard = CycleGuard::from_budget(budget);
    let mut out = NikonMakerMeta::default();
    let mut visited = 0u32;
    while cur != 0 {
        if visited >= MAX_NIKON_MN_IFDS {
            return Err(ImgError::malformed(
                "Nikon MakerNote IFD chain exceeds maximum length",
                Some(cur),
            ));
        }
        guard.visit_offset(cur)?;
        let ifd = parse_embedded_ifd(tiff, 8, cur, big_endian, 2, total_entries, budget)?;
        visited += 1;

        if out.nef_compression.is_none() {
            out.nef_compression = ctx.optional_tag_u64(&ifd, TAG_NEF_COMPRESSION)?;
        }
        if out.curve_info.is_none()
            && let Some(tag) = ifd.raw_tags.get(&TAG_NEF_LINEARIZATION)
        {
            budget.check_metadata_bytes(tag.payload_bytes)?;
            let bytes = ctx.read_tag_bytes(tag)?;
            out.curve_info = Some(parse_nef_linearization(&bytes, big_endian, budget)?);
        }
        if out.black_level.is_none()
            && let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_BLACK_LEVEL)
        {
            if tag.count > MAX_NIKON_QUAD_ENTRIES {
                return Err(ImgError::malformed_bounds(
                    "Nikon BlackLevel (0x003D) count exceeds 16",
                    None,
                    MAX_NIKON_QUAD_ENTRIES,
                    tag.count,
                ));
            }
            let vals = ctx.read_tag_f32_vec(tag)?;
            if vals.len() >= 4 {
                let q = [vals[0], vals[1], vals[2], vals[3]];
                if !q.iter().all(|v| v.is_finite() && *v >= 0.0) {
                    return Err(ImgError::malformed(
                        "Nikon BlackLevel (0x003D) entries must be finite and >= 0",
                        None,
                    ));
                }
                out.black_level = Some(q);
            }
        }
        if out.wb_rb_neutral.is_none()
            && let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_WB_RB_LEVELS)
        {
            if tag.count > MAX_NIKON_QUAD_ENTRIES {
                return Err(ImgError::malformed_bounds(
                    "Nikon WB_RBLevels (0x000C) count exceeds 16",
                    None,
                    MAX_NIKON_QUAD_ENTRIES,
                    tag.count,
                ));
            }
            let vals = ctx.read_tag_f32_vec(tag)?;
            if vals.len() >= 4 {
                let g = 0.5 * (vals[2] + vals[3]);
                out.wb_rb_neutral = wb_rgb_gains_to_neutral(vals[0], g, vals[1]);
            }
        }
        if out.color_balance_neutral.is_none()
            && let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_COLOR_BALANCE)
        {
            if tag.payload_bytes > MAX_NIKON_COLOR_BALANCE_BYTES {
                return Err(ImgError::malformed_bounds(
                    "Nikon ColorBalance (0x0097) exceeds 16384 bytes",
                    None,
                    MAX_NIKON_COLOR_BALANCE_BYTES,
                    tag.payload_bytes,
                ));
            }
            budget.check_metadata_bytes(tag.payload_bytes)?;
            let bytes = ctx.read_tag_bytes(tag)?;
            out.color_balance_neutral = parse_nikon_color_balance(&bytes)?;
        }
        if out.serial_number.is_none() {
            out.serial_number = read_bounded_ascii(
                &ctx,
                &ifd,
                TAG_NIKON_SERIAL_NUMBER,
                MAX_NIKON_SERIAL_BYTES,
                "Nikon SerialNumber (0x001D)",
            )?;
        }
        if out.color_space.is_none()
            && let Some(tag) = ifd.raw_tags.get(&TAG_NIKON_COLOR_SPACE)
        {
            if tag.count != 1 {
                return Err(ImgError::malformed_bounds(
                    "Nikon ColorSpace (0x001E) must contain 1 entry",
                    None,
                    1,
                    tag.count,
                ));
            }
            if let Some(cs) = ctx.optional_tag_u64(&ifd, TAG_NIKON_COLOR_SPACE)?
                && matches!(cs, 1 | 2)
            {
                out.color_space = Some(cs as u16);
            }
        }
        if out.crop_area.is_none() {
            out.crop_area = parse_nikon_crop_area(&ctx, &ifd)?;
        }
        if out.crop_hi_speed.is_none() {
            out.crop_hi_speed = parse_nikon_crop_hi_speed(&ctx, &ifd)?;
        }
        if out.lens_info.is_none() {
            out.lens_info = parse_nikon_lens_info(&ctx, &ifd)?;
        }
        if out.contrast_curve.is_none() {
            out.contrast_curve = parse_nikon_contrast_curve(&ctx, &ifd, big_endian)?;
        }
        if out.color_matrix_1.is_none() {
            out.color_matrix_1 = ctx.read_optional_matrix_3x3(&ifd, &ifd, TAG_COLOR_MATRIX_1)?;
        }
        cur = ifd.next_ifd;
    }

    Ok(out)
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
    let version = (v0, v1);
    if !require_curve && cur.is_empty() {
        return Ok(NefCurveInfo {
            version,
            vpred,
            curve: None,
        });
    }
    let csize = usize::from(tiff_cur_u16(&mut cur, big_endian)?);
    if csize == 0 {
        if require_curve {
            return Err(ImgError::malformed(
                "lossy NEFLinearizationTable curve count must be non-zero",
                Some(10),
            ));
        }
        return Ok(NefCurveInfo {
            version,
            vpred,
            curve: None,
        });
    }
    // Real Nikon 12/14-bit lossless `0x0096` (`v0 = 0x46, v1 = 0x30`) carries no
    // linearization curve; the `u16` at offset 10 is the byte length of its
    // trailing metadata block (e.g. `0x0022` = 34 bytes on 14-bit D3 / Z 30, or
    // `0x0020` = 32 bytes plus 2 zero padding bytes on 12-bit D3 / D300).
    if version == (0x46, 0x30)
        && (cur.remaining() == csize
            || (cur.remaining() == csize.saturating_add(2) && bytes.ends_with(&[0, 0])))
    {
        return Ok(NefCurveInfo {
            version,
            vpred,
            curve: None,
        });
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
        version,
        vpred,
        curve: Some(curve),
    })
}

fn decode_nef_vpred_dpcm_into(
    src: &[u8],
    width: usize,
    rows: usize,
    mut vpred: [[i32; 2]; 2],
    tbl: &ljpeg::HuffTable,
    max_val: i32,
    dst: &mut [u16],
) -> ImgResult<()> {
    let mut br = MsbBitReader::new(src, "NEF Huffman DPCM");
    for y in 0..rows {
        let ry = y & 1;
        let mut hpred = [vpred[ry][0], vpred[ry][1]];
        let row_out = &mut dst[y * width..(y + 1) * width];
        for (x, slot) in row_out.iter_mut().enumerate() {
            let (bits, left) = br.peek_buf(HUFF_FAST_PEEK_BITS);
            let diff = if let Some((d, consumed)) = tbl.try_decode_diff_fast(bits, left) {
                br.consume(consumed);
                d
            } else {
                let ssss = tbl.decode_with(|| br.read_bit())?;
                match ssss {
                    0 => 0i32,
                    16 => -32768i32,
                    n @ 1..=15 => {
                        let raw = br.read_bits(n)? as i32;
                        let half = 1i32 << (n - 1);
                        if raw < half {
                            raw - ((1i32 << n) - 1)
                        } else {
                            raw
                        }
                    }
                    other => {
                        return Err(ImgError::malformed(
                            format!("NEF Huffman DPCM invalid SSSS category {other}"),
                            None,
                        ));
                    }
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
            *slot = val as u16;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Nef34713Codec<'a> {
    vpred: Option<[[u16; 2]; 2]>,
    dht: Option<&'a ljpeg::HuffTable>,
}

impl Nef34713Codec<'_> {
    fn decode_chunk_into(
        self,
        buf: &[u8],
        offset: u64,
        dims: (usize, usize),
        mask: u16,
        dst: &mut [u16],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        let (w, h) = dims;
        if buf.starts_with(&[0xFF, 0xD8, 0xFF]) {
            ljpeg::decode_ljpeg_into(buf, w, h, mask, dst, budget)
        } else if let (Some(vp), Some(tbl)) = (self.vpred, self.dht) {
            let vp_i32 = [
                [i32::from(vp[0][0]), i32::from(vp[0][1])],
                [i32::from(vp[1][0]), i32::from(vp[1][1])],
            ];
            decode_nef_vpred_dpcm_into(buf, w, h, vp_i32, tbl, i32::from(mask), dst)
        } else {
            Err(ImgError::unsupported(
                "Nikon NEF compression 34713 headerless fixed-table Huffman stream requires an embedded LJPEG-92 header or JPEGTables DHT",
                Some(offset),
            ))
        }
    }
}

struct Nef34713Tiles<'a> {
    tiles: &'a [TileChunk],
    codec: Nef34713Codec<'a>,
}

impl TileDecoder for Nef34713Tiles<'_> {
    #[inline]
    fn chunk(&self, idx: usize) -> TileChunk {
        self.tiles[idx]
    }

    #[inline]
    fn scratch_bytes(&self, t: TileChunk) -> u64 {
        let tile_raw = u64::from(t.tile_w)
            .saturating_mul(u64::from(t.tile_h))
            .saturating_mul(2);
        t.byte_count
            .saturating_add(tile_raw)
            .saturating_add(super::ljpeg_row_scratch_bytes(t.tile_w))
    }

    #[inline]
    fn decodes_in_place(&self) -> bool {
        true
    }

    fn decode_one(
        &self,
        idx: usize,
        source: &dyn ByteSource,
        mask: u16,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u16>> {
        let t = self.tiles[idx];
        let tile_px = alloc_px_count(check_mosaic_bytes(t.tile_w, t.tile_h, budget)?)?;
        let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
        let mut dec = vec![0u16; tile_px];
        self.codec.decode_chunk_into(
            &buf,
            t.offset,
            (t.tile_w as usize, t.tile_h as usize),
            mask,
            &mut dec,
            budget,
        )?;
        Ok(dec)
    }

    fn decode_one_into(
        &self,
        idx: usize,
        source: &dyn ByteSource,
        mask: u16,
        dst: &mut [u16],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        let t = self.tiles[idx];
        let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
        self.codec.decode_chunk_into(
            &buf,
            t.offset,
            (t.tile_w as usize, t.tile_h as usize),
            mask,
            dst,
            budget,
        )
    }
}

fn decode_nef34713_strips_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    full_h: u32,
    strips: &[StripChunk],
    codec: Nef34713Codec<'_>,
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|s| s.rows), roi);
    let roi_payload = super::sum_byte_counts(spans.iter().map(|sp| strips[sp.idx].byte_count));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;

    let row_scratch = super::ljpeg_row_scratch_bytes(full_w);
    let is_full = roi.x == 0 && roi.y == 0 && roi.w == full_w && roi.h == full_h;
    let max_scratch = spans
        .iter()
        .map(|sp| {
            let s = strips[sp.idx];
            let direct =
                roi.x == 0 && roi.w == full_w && sp.iy0 == sp.strip_y0 && sp.iy1 - sp.iy0 == s.rows;
            let strip_raw = if direct {
                0
            } else {
                u64::from(full_w)
                    .saturating_mul(u64::from(s.rows))
                    .saturating_mul(2)
            };
            s.byte_count
                .saturating_add(strip_raw)
                .saturating_add(row_scratch)
        })
        .max()
        .unwrap_or(0);
    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_scratch, dctx.budget)
    } else {
        1
    };

    let px = alloc_px_count(out_bytes)?;
    let fw = full_w as usize;

    // Preserve tight-budget sequential full-frame path (only charging LJPEG row scratch on SOI).
    if is_full && workers == 1 {
        let max_chunk = strips.iter().map(|s| s.byte_count).max().unwrap_or(0);
        dctx.budget
            .check_alloc_bytes(out_bytes.saturating_add(max_chunk))?;
        let mut out = Vec::new();
        let mut row_off = 0usize;
        for s in strips {
            let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
            let is_ljpeg = buf.starts_with(&[0xFF, 0xD8, 0xFF]);
            if is_ljpeg {
                dctx.budget.check_alloc_bytes(
                    out_bytes
                        .saturating_add(s.byte_count)
                        .saturating_add(row_scratch),
                )?;
            } else if codec.vpred.is_none() || codec.dht.is_none() {
                return Err(ImgError::unsupported(
                    "Nikon NEF compression 34713 headerless fixed-table Huffman stream requires an embedded LJPEG-92 header or JPEGTables DHT",
                    Some(s.offset),
                ));
            }
            if out.is_empty() {
                out = vec![0u16; px];
            }
            let len = fw * (s.rows as usize);
            codec.decode_chunk_into(
                &buf,
                s.offset,
                (fw, s.rows as usize),
                dctx.mask,
                &mut out[row_off..row_off + len],
                dctx.budget,
            )?;
            row_off += len;
        }
        return Ok(out);
    }

    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_scratch))?;
    let decode_span = |sp: StripSpan, dst: &mut [u16]| -> ImgResult<()> {
        let s = strips[sp.idx];
        let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
        let direct =
            roi.x == 0 && roi.w == full_w && sp.iy0 == sp.strip_y0 && sp.iy1 - sp.iy0 == s.rows;
        if direct {
            return codec.decode_chunk_into(
                &buf,
                s.offset,
                (fw, s.rows as usize),
                dctx.mask,
                dst,
                dctx.budget,
            );
        }
        let decode_rows = if buf.starts_with(&[0xFF, 0xD8, 0xFF]) {
            s.rows
        } else {
            sp.iy1 - sp.strip_y0
        };
        let dec_px = alloc_px_count(check_mosaic_bytes(full_w, decode_rows, dctx.budget)?)?;
        let mut dec = vec![0u16; dec_px];
        codec.decode_chunk_into(
            &buf,
            s.offset,
            (fw, decode_rows as usize),
            dctx.mask,
            &mut dec,
            dctx.budget,
        )?;
        copy_strip_rows(&dec, fw, sp, roi, dctx.mask, dst);
        Ok(())
    };

    if workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
        let mut bands = split_row_bands(&mut out, roi.w as usize, &heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + workers).min(bands.len());
            let batch = &spans[base..end];
            run(&mut bands[base..end], &|i, band| {
                decode_span(batch[i], band)
            })?;
            base = end;
        }
        return Ok(out);
    }

    let mut out = vec![0u16; px];
    let rw = roi.w as usize;
    for sp in spans {
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        decode_span(sp, &mut out[d0..d1])?;
    }
    Ok(out)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: NefPlan,
    budget: &ResourceBudget,
    exec: RawExec<'_>,
) -> ImgResult<RawMosaicBuffer> {
    decode_region(
        source,
        meta,
        &plan,
        (0, 0, meta.width, meta.height),
        0,
        budget,
        exec,
    )
}

/// Decode a spatial ROI `(x, y, width, height)` from a Nikon NEF container, fetching and
/// decoding only intersecting tiles (or strips) and shifting the Bayer CFA phase on odd
/// ROI origins.
pub(super) fn decode_roi(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &NefPlan,
    rect: (u32, u32, u32, u32),
    already_read: u64,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    decode_region(
        source,
        meta,
        plan,
        rect,
        already_read,
        budget,
        RawExec::SEQUENTIAL,
    )
}

fn decode_region(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &NefPlan,
    rect: (u32, u32, u32, u32),
    already_read: u64,
    budget: &ResourceBudget,
    exec: RawExec<'_>,
) -> ImgResult<RawMosaicBuffer> {
    let roi = Region::from_rect(rect)?;
    let mask = u16::MAX >> (16 - meta.bit_depth.bits());
    let dctx = DecodeCtx {
        source,
        budget,
        already_read,
        mask,
        exec,
    };
    let mut min_ws = None;
    let (mut samples, seek_tier, tile_grid) = match &plan.encoding {
        NefEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
            None,
        ),
        NefEncoding::PackedTiles { grid, tiles } => {
            let (out, scratch) = decode_tiles_region(dctx, *grid, &TileSlice::Packed(tiles), roi)?;
            min_ws = Some(scratch);
            (out, SeekTier::TierATile2D, Some((grid.cols, grid.rows)))
        }
        NefEncoding::Ljpeg(strips) => (
            decode_ljpeg_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierCSequential,
            None,
        ),
        NefEncoding::LjpegTiles { grid, tiles } => {
            let (out, scratch) = decode_tiles_region(dctx, *grid, &TileSlice::Ljpeg(tiles), roi)?;
            min_ws = Some(scratch);
            (out, SeekTier::TierATile2D, Some((grid.cols, grid.rows)))
        }
        NefEncoding::Nef34713 { strips, vpred, dht } => (
            decode_nef34713_strips_region(
                dctx,
                meta.width,
                meta.height,
                strips,
                Nef34713Codec {
                    vpred: *vpred,
                    dht: dht.as_deref(),
                },
                roi,
            )?,
            SeekTier::TierCSequential,
            None,
        ),
        NefEncoding::Nef34713Tiles {
            grid,
            tiles,
            vpred,
            dht,
        } => {
            let dec = Nef34713Tiles {
                tiles,
                codec: Nef34713Codec {
                    vpred: *vpred,
                    dht: dht.as_deref(),
                },
            };
            let (out, scratch) = decode_tiles_region(dctx, *grid, &dec, roi)?;
            min_ws = Some(scratch);
            (out, SeekTier::TierATile2D, Some((grid.cols, grid.rows)))
        }
    };
    if let Some(curve) = &plan.curve {
        apply_curve(&mut samples, curve, mask);
    }
    let roi_cfa = shift_bayer_pattern(meta.cfa_pattern, roi.x, roi.y)?;
    let mut roi_meta = meta.clone();
    roi_meta.width = roi.w;
    roi_meta.height = roi.h;
    roi_meta.cfa_pattern = roi_cfa;
    roi_meta.estimated_live_bytes = u64::from(roi.w)
        .saturating_mul(u64::from(roi.h))
        .saturating_mul(2);
    let mut mosaic = build_mosaic(&roi_meta, samples, seek_tier, tile_grid)?;
    if let Some(ws) = min_ws {
        mosaic.capabilities.supports_roi = true;
        mosaic.capabilities.min_working_set_bytes = ws;
    }
    Ok(mosaic)
}
