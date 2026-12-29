//! Clean-room Panasonic RW2 (`0x0055` magic TIFF) container inspector and decoder.
//!
//! Supports:
//! - Panasonic TIFF header magic `0x0055` (`II\x55\x00` / `MM\x00\x55`) and public
//!   Panasonic RAW IFD tags: `0x0002` (`SensorWidth`), `0x0003` (`SensorHeight`),
//!   `0x0004..=0x0007` (`SensorTop/Left/Bottom/RightBorder`), `0x0009`
//!   (`CFAPattern`: `1=RGGB, 2=GRBG, 3=GBRG, 4=BGGR`), `0x000A` (`BitsPerSample`),
//!   `0x001C..=0x001E` (`BlackLevelRed/Green/Blue`, plus `+15` pedestal on `V4`),
//!   `0x0024..=0x0026` (`WBRed/Green/BlueLevel`), `0x002D` (`RawFormat`),
//!   `0x002E` (`JpgFromRaw` — reads only the APP1 EXIF header for `ColorSpace`,
//!   `BodySerialNumber`, and `LensSpecification`, skipping the JPEG body),
//!   `0x002F..=0x0032` (`CropTop/Left/Bottom/Right` mapped into `default_crop`),
//!   and `0x0118` (`RawDataOffset`, falling back to `0x0111` `StripOffsets`).
//! - Uncompressed / packed 12/14/16-bit (`RawFormat` absent or `1`).
//! - `V4` (`RawFormat` `2 | 3 | 4`): 12-bit 16-byte / 14-pixel delta-packed `u128` LE packets
//!   (`width % 14 == 0`) read MSB-first inside `0x4000`-byte sections rotated at `0x1FF8`
//!   (`chunk[0x1FF8..0x4000] ++ chunk[0..0x1FF8]`).
//! - `V5` (`RawFormat` `5`): 16-byte `u128` LE packets read LSB-first inside `0x4000`-byte
//!   sections rotated at `0x1FF8`: 10 × 12-bit pixels (`width % 10 == 0`) or 9 × 14-bit pixels
//!   (`width % 9 == 0`).
//! - `V6` (`RawFormat` `6`): 14-bit 16-byte / 11-pixel delta-packed `u128` LE packets
//!   (`width % 11 == 0`): `p0` (14b), `p1` (14b), three groups of `(scale: 2b, 3 × delta: 10b)`,
//!   4 low pad bits, and `-15` output pedestal matching `BlackLevel` tags.
//! - `V7` (`RawFormat` `7`): 14-bit 16-byte / 9-pixel LSB-first packed `u128` LE packets
//!   (`width % 9 == 0`).
//! - `V8` (`RawFormat` `8`): 2D-tiled lossless 12/14/16-bit Huffman + 2×2 DPCM (`0x0040`
//!   Huffman table sliced to `0..=bits`, `0x0044` tile offsets, `0x0045` tile `(x, y)` origins,
//!   `0x0046` exact tile bit counts, `0x0047` tile widths, `0x0048` tile heights), decoded with
//!   a bit-reversed-byte 64-bit MSB reader and 12-bit flat LUT (17-entry fallback for 13..=16-bit
//!   codes) in `(0,0), (1,0), (0,1), (1,1)` quad order.
//! - Seekable ROI ([`decode_roi`]) and bounded parallel row-band (`V4`–`V7`) / tile (`V8`)
//!   decode via `RawExec`, decoding directly into the cropped output mosaic without allocating
//!   a duplicate full-sensor buffer.

use libimg_core::{
    BudgetKind, CfaPattern, ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier,
};
use libimg_io::container::parse_tiff_header;
use libimg_io::{ByteSource, CycleGuard, SliceSource};

use crate::dng::{ParsedIfd, TiffReaderCtx, read_chunk_bytes};
use crate::unpack::{
    RawMosaicBuffer, RawPackFormat, bayer_channel_at, try_alloc_vec_cap, try_alloc_vec_filled,
    unpack_packed_rows,
};

use super::{
    CameraRawFormat, CameraRawMetadata, ChunkBoundsSpec, CropRect, DecodeCtx,
    RATIO_CHECK_MIN_BYTES, RawExec, RawPlan, RawPlanKind, Region, TAG_BITS_PER_SAMPLE,
    TAG_CFA_PATTERN, TAG_EXIF_BODY_SERIAL, TAG_EXIF_COLOR_SPACE, TAG_EXIF_IFD, TAG_EXIF_LENS_SPEC,
    TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, alloc_px_count,
    build_mosaic, check_dim_u64, check_mosaic_bytes, read_active_area_ifd, read_bounded_ascii,
    read_cfa_pattern, read_common_meta, read_exif_lens_spec, read_jpeg_app1_exif_tiff,
    read_partial_crop_ifd, select_pack_format, shift_cfa_for_crop, split_row_bands,
    sum_byte_counts, validate_active_area, validate_bit_depth, validate_default_crop,
    validate_raw_chunk, walk_tiff_ifds, wb_rgb_gains_to_neutral,
};

const TAG_RW2_SENSOR_WIDTH: u16 = 0x0002;
const TAG_RW2_SENSOR_HEIGHT: u16 = 0x0003;
const TAG_RW2_TOP_BORDER: u16 = 0x0004;
const TAG_RW2_LEFT_BORDER: u16 = 0x0005;
const TAG_RW2_BOTTOM_BORDER: u16 = 0x0006;
const TAG_RW2_RIGHT_BORDER: u16 = 0x0007;
const TAG_RW2_CFA_PATTERN: u16 = 0x0009;
const TAG_RW2_BITS_PER_SAMPLE: u16 = 0x000A;
const TAG_RW2_BLACK_RED: u16 = 0x001C;
const TAG_RW2_BLACK_GREEN: u16 = 0x001D;
const TAG_RW2_BLACK_BLUE: u16 = 0x001E;
const TAG_RW2_WB_RED: u16 = 0x0024;
const TAG_RW2_WB_GREEN: u16 = 0x0025;
const TAG_RW2_WB_BLUE: u16 = 0x0026;
const TAG_RW2_RAW_FORMAT: u16 = 0x002D;
const TAG_RW2_JPG_FROM_RAW: u16 = 0x002E;
const TAG_RW2_CROP_TOP: u16 = 0x002F;
const TAG_RW2_CROP_LEFT: u16 = 0x0030;
const TAG_RW2_CROP_BOTTOM: u16 = 0x0031;
const TAG_RW2_CROP_RIGHT: u16 = 0x0032;
const TAG_RW2_V8_HUFF: u16 = 0x0040;
const TAG_RW2_V8_OFFSETS: u16 = 0x0044;
const TAG_RW2_V8_ORIGINS: u16 = 0x0045;
const TAG_RW2_V8_BIT_COUNTS: u16 = 0x0046;
const TAG_RW2_V8_WIDTHS: u16 = 0x0047;
const TAG_RW2_V8_HEIGHTS: u16 = 0x0048;
const TAG_RW2_RAW_DATA_OFFSET: u16 = 0x0118;

const RW2_SECTION_BYTES: usize = 0x4000;
const RW2_SECTION_SPLIT: usize = 0x1FF8;
const RW2_SECTION_TAIL: usize = RW2_SECTION_BYTES - RW2_SECTION_SPLIT; // 0x2008
const RW2_V4_BLACK_PEDESTAL: f32 = 15.0;
const RW2_V6_SAMPLE_PEDESTAL: i32 = 15;
const RW2_V8_MAX_TILES: usize = 256;
const RW2_V8_MAX_TAG_BYTES: u64 = 4096;
const RW2_V8_LUT_BITS: u32 = 12;
const RW2_V8_LUT_SIZE: usize = 1 << RW2_V8_LUT_BITS;
const RW2_V8_MAX_SYMS: usize = 17;
const MAX_RW2_SERIAL_BYTES: u64 = 128;
/// Target input chunk size per parallel/sequential row band for V4–V7 (keeps RSS low and cache hot).
const RW2_BAND_TARGET_BYTES: u64 = 2 * 1024 * 1024;

pub(super) struct Rw2Plan {
    sensor_w: u32,
    crop_left: u32,
    crop_top: u32,
    encoding: Rw2Encoding,
}

impl Rw2Plan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            Rw2Encoding::Packed { byte_count, .. } | Rw2Encoding::Packets { byte_count, .. } => {
                *byte_count
            }
            Rw2Encoding::V8(v8) => sum_byte_counts(v8.tiles.iter().map(|t| t.byte_count)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rw2PacketKind {
    V4,
    V5 { bits: u8 },
    V6,
    V7,
}

impl Rw2PacketKind {
    const fn pixels_per_block(self) -> u32 {
        match self {
            Self::V4 => 14,
            Self::V5 { bits: 12 } => 10,
            Self::V5 { .. } | Self::V7 => 9,
            Self::V6 => 11,
        }
    }

    const fn is_rotated(self) -> bool {
        matches!(self, Self::V4 | Self::V5 { .. })
    }
}

#[derive(Clone, Copy)]
struct Rw2V8Tile {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    offset: u64,
    bit_count: u64,
    byte_count: u64,
}

struct Rw2V8Huff {
    /// Entry `0` = miss (check `long` or invalid); otherwise `(len << 8) | sym` with `1 <= len <= 12`.
    lut: Box<[u16; RW2_V8_LUT_SIZE]>,
    /// `(len, code, sym)` for codes with `13 <= len <= 16`.
    long: Vec<(u8, u16, u8)>,
}

struct Rw2V8Plan {
    huff: Rw2V8Huff,
    tiles: Vec<Rw2V8Tile>,
}

enum Rw2Encoding {
    Packed {
        offset: u64,
        byte_count: u64,
        pack: RawPackFormat,
    },
    Packets {
        offset: u64,
        byte_count: u64,
        kind: Rw2PacketKind,
    },
    V8(Rw2V8Plan),
}

#[derive(Default)]
struct Rw2ExifMeta {
    serial_number: Option<String>,
    color_space: Option<u16>,
    lens_info: Option<[f32; 4]>,
}

pub(super) fn inspect<S: ByteSource + ?Sized>(
    source: &S,
    big_endian: bool,
    first_ifd: u64,
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let source_len = source.len();
    let ctx = TiffReaderCtx {
        source,
        header_bytes: 8,
        source_len,
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    let ifd0 = &walk.ifds[0].1;

    let w_raw = match ctx.optional_tag_u64(ifd0, TAG_RW2_SENSOR_WIDTH)? {
        Some(v) => v,
        None => ctx
            .optional_tag_u64(ifd0, TAG_IMAGE_WIDTH)?
            .ok_or_else(|| ImgError::malformed("RW2 missing SensorWidth (0x0002)", None))?,
    };
    let h_raw = match ctx.optional_tag_u64(ifd0, TAG_RW2_SENSOR_HEIGHT)? {
        Some(v) => v,
        None => ctx
            .optional_tag_u64(ifd0, TAG_IMAGE_LENGTH)?
            .ok_or_else(|| ImgError::malformed("RW2 missing SensorHeight (0x0003)", None))?,
    };
    let sensor_w = check_dim_u64(w_raw, BudgetKind::Width, budget.max_width)?;
    let sensor_h = check_dim_u64(h_raw, BudgetKind::Height, budget.max_height)?;
    let sensor_raw_bytes = check_mosaic_bytes(sensor_w, sensor_h, budget)?;

    let raw_fmt = ctx.optional_tag_u64(ifd0, TAG_RW2_RAW_FORMAT)?.unwrap_or(1);
    let default_bps = match raw_fmt {
        6 | 7 => 14,
        _ => 12,
    };
    let bps = match ctx.optional_tag_u64(ifd0, TAG_RW2_BITS_PER_SAMPLE)? {
        Some(v) => v,
        None => ctx
            .optional_tag_u64(ifd0, TAG_BITS_PER_SAMPLE)?
            .unwrap_or(default_bps),
    };
    let bit_depth = validate_bit_depth(bps, "RW2")?;
    let bits = bit_depth.bits();

    let crop = parse_rect_tags(
        &ctx,
        ifd0,
        [
            TAG_RW2_TOP_BORDER,
            TAG_RW2_LEFT_BORDER,
            TAG_RW2_BOTTOM_BORDER,
            TAG_RW2_RIGHT_BORDER,
        ],
        sensor_w,
        sensor_h,
        "sensor border crop",
    )?;
    let (crop_left, crop_top, out_w, out_h) = match crop {
        Some(c) => (c.left, c.top, c.width, c.height),
        None => (0, 0, sensor_w, sensor_h),
    };
    let out_bytes = check_mosaic_bytes(out_w, out_h, budget)?;

    let (encoding, chunks_inspected) = match raw_fmt {
        1 => {
            let offset = read_rw2_data_offset(&ctx, ifd0)?;
            let tag_bc = ctx
                .optional_tag_u64(ifd0, TAG_STRIP_BYTE_COUNTS)?
                .filter(|&v| v > 0);
            let byte_count =
                resolve_rw2_byte_count(offset, tag_bc, None, source_len, sensor_raw_bytes)?;
            validate_raw_chunk(
                offset,
                byte_count,
                &ChunkBoundsSpec {
                    header_bytes: 8,
                    source_len,
                    expected_raw_bytes: sensor_raw_bytes,
                    total_image_raw_bytes: sensor_raw_bytes,
                    is_compressed: false,
                },
                budget,
            )?;
            let pack = select_pack_format(sensor_w, sensor_h, bits, big_endian, byte_count, false)?;
            (
                Rw2Encoding::Packed {
                    offset,
                    byte_count,
                    pack,
                },
                1u32,
            )
        }
        2..=7 => {
            let kind = match raw_fmt {
                2..=4 => {
                    if bits != 12 {
                        return Err(ImgError::unsupported(
                            format!(
                                "RW2 V4 (RawFormat={raw_fmt}) requires 12-bit samples, got {bits}-bit"
                            ),
                            None,
                        ));
                    }
                    Rw2PacketKind::V4
                }
                5 => {
                    if !matches!(bits, 12 | 14) {
                        return Err(ImgError::unsupported(
                            format!("RW2 V5 requires 12- or 14-bit samples, got {bits}-bit"),
                            None,
                        ));
                    }
                    Rw2PacketKind::V5 { bits }
                }
                6 => {
                    if bits != 14 {
                        return Err(ImgError::unsupported(
                            format!("RW2 V6 requires 14-bit samples, got {bits}-bit"),
                            None,
                        ));
                    }
                    Rw2PacketKind::V6
                }
                _ => {
                    if bits != 14 {
                        return Err(ImgError::unsupported(
                            format!("RW2 V7 requires 14-bit samples, got {bits}-bit"),
                            None,
                        ));
                    }
                    Rw2PacketKind::V7
                }
            };
            let ppb = kind.pixels_per_block();
            if !sensor_w.is_multiple_of(ppb) {
                return Err(ImgError::malformed(
                    format!("RW2 RawFormat={raw_fmt} width {sensor_w} must be a multiple of {ppb}"),
                    None,
                ));
            }
            let row_bytes = u64::from(sensor_w / ppb)
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("rw2_row_bytes", None, None))?;
            let logical_bytes = row_bytes
                .checked_mul(u64::from(sensor_h))
                .ok_or_else(|| ImgError::overflow("rw2_logical_bytes", None, None))?;
            let required_bytes = if kind.is_rotated() {
                logical_bytes
                    .checked_next_multiple_of(RW2_SECTION_BYTES as u64)
                    .ok_or_else(|| ImgError::overflow("rw2_section_bytes", None, None))?
            } else {
                logical_bytes
            };
            let offset = read_rw2_data_offset(&ctx, ifd0)?;
            let tag_bc = ctx
                .optional_tag_u64(ifd0, TAG_STRIP_BYTE_COUNTS)?
                .filter(|&v| v > 0);
            let avail = resolve_rw2_byte_count(
                offset,
                tag_bc,
                Some(required_bytes),
                source_len,
                sensor_raw_bytes,
            )?;
            if avail < required_bytes {
                return Err(ImgError::malformed_bounds(
                    format!("RW2 RawFormat={raw_fmt} payload shorter than required packet bytes"),
                    Some(offset),
                    required_bytes,
                    avail,
                ));
            }
            validate_raw_chunk(
                offset,
                required_bytes,
                &ChunkBoundsSpec {
                    header_bytes: 8,
                    source_len,
                    expected_raw_bytes: sensor_raw_bytes,
                    total_image_raw_bytes: sensor_raw_bytes,
                    is_compressed: false,
                },
                budget,
            )?;
            (
                Rw2Encoding::Packets {
                    offset,
                    byte_count: required_bytes,
                    kind,
                },
                1u32,
            )
        }
        8 => {
            if !matches!(bits, 12 | 14 | 16) {
                return Err(ImgError::unsupported(
                    format!("RW2 V8 requires 12-, 14-, or 16-bit samples, got {bits}-bit"),
                    None,
                ));
            }
            let v8 = parse_v8_plan(&ctx, ifd0, sensor_w, sensor_h, bits, sensor_raw_bytes)?;
            let n = u32::try_from(v8.tiles.len()).unwrap_or(u32::MAX);
            (Rw2Encoding::V8(v8), n)
        }
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Panasonic RW2 RawFormat {other}"),
                None,
            ));
        }
    };

    let (base_cfa, base_xtrans) = if ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN) {
        read_cfa_pattern(&ctx, ifd0, ifd0, false)?
    } else if let Some(code) = ctx.optional_tag_u64(ifd0, TAG_RW2_CFA_PATTERN)? {
        let cfa = match code {
            1 => CfaPattern::Rggb,
            2 => CfaPattern::Grbg,
            3 => CfaPattern::Gbrg,
            4 => CfaPattern::Bggr,
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported Panasonic RW2 CFAPattern code {other}"),
                    None,
                ));
            }
        };
        (cfa, None)
    } else {
        (CfaPattern::Rggb, None)
    };

    let (cfa_pattern, xtrans_pattern) = match crop {
        Some(c) => shift_cfa_for_crop(base_cfa, base_xtrans, c)?,
        None => (base_cfa, base_xtrans),
    };

    let common = read_common_meta(&ctx, ifd0, ifd0)?;
    let black_level = match common.black_level {
        Some(bl) => Some(bl),
        None => {
            if let (Some(r), Some(g), Some(b)) = (
                ctx.optional_tag_u64(ifd0, TAG_RW2_BLACK_RED)?,
                ctx.optional_tag_u64(ifd0, TAG_RW2_BLACK_GREEN)?,
                ctx.optional_tag_u64(ifd0, TAG_RW2_BLACK_BLUE)?,
            ) {
                let ped = if matches!(raw_fmt, 2..=4) {
                    RW2_V4_BLACK_PEDESTAL
                } else {
                    0.0
                };
                let rgb = [r as f32 + ped, g as f32 + ped, b as f32 + ped];
                if xtrans_pattern.is_none() {
                    Some([
                        rgb[bayer_channel_at(cfa_pattern, 0, 0)?.rgb_index()],
                        rgb[bayer_channel_at(cfa_pattern, 1, 0)?.rgb_index()],
                        rgb[bayer_channel_at(cfa_pattern, 0, 1)?.rgb_index()],
                        rgb[bayer_channel_at(cfa_pattern, 1, 1)?.rgb_index()],
                    ])
                } else {
                    Some([rgb[0], rgb[1], rgb[1], rgb[2]])
                }
            } else {
                None
            }
        }
    };
    let as_shot_neutral = match common.as_shot_neutral {
        Some(wb) => Some(wb),
        None => {
            if let (Some(r), Some(g), Some(b)) = (
                ctx.optional_tag_u64(ifd0, TAG_RW2_WB_RED)?,
                ctx.optional_tag_u64(ifd0, TAG_RW2_WB_GREEN)?,
                ctx.optional_tag_u64(ifd0, TAG_RW2_WB_BLUE)?,
            ) {
                wb_rgb_gains_to_neutral(r as f32, g as f32, b as f32)
            } else {
                None
            }
        }
    };

    let vendor_crop = parse_rect_tags(
        &ctx,
        ifd0,
        [
            TAG_RW2_CROP_TOP,
            TAG_RW2_CROP_LEFT,
            TAG_RW2_CROP_BOTTOM,
            TAG_RW2_CROP_RIGHT,
        ],
        sensor_w,
        sensor_h,
        "aspect crop (0x002F..0x0032)",
    )?
    .and_then(|vc| {
        let vr = vc.left + vc.width;
        let vb = vc.top + vc.height;
        if vc.left >= crop_left
            && vc.top >= crop_top
            && vr <= crop_left + out_w
            && vb <= crop_top + out_h
        {
            Some([vc.left - crop_left, vc.top - crop_top, vc.width, vc.height])
        } else {
            None
        }
    });
    let active_area = validate_active_area(
        read_active_area_ifd(&ctx, ifd0, "RW2")?,
        out_w,
        out_h,
        "RW2",
    )?;
    let dng_crop = read_partial_crop_ifd(&ctx, ifd0, "RW2")?;
    let default_crop = validate_default_crop(
        dng_crop,
        vendor_crop,
        active_area,
        (out_w, out_h),
        "RW2",
        "Panasonic crop",
    )?;

    let exif = read_rw2_jpeg_exif(
        &ctx,
        ifd0,
        &mut walk.total_entries,
        &mut walk.metadata_bytes,
    )?;

    let format = if super::is_leica_make(common.make.as_deref()) {
        CameraRawFormat::Rwl
    } else {
        CameraRawFormat::Rw2
    };
    let metadata = CameraRawMetadata {
        format,
        width: out_w,
        height: out_h,
        bit_depth,
        cfa_pattern,
        xtrans_pattern,
        compression: u32::try_from(raw_fmt).unwrap_or(u32::MAX),
        make: common.make,
        model: common.model,
        unique_camera_model: common.unique_camera_model,
        orientation: common.orientation,
        black_level,
        white_level: common.white_level,
        as_shot_neutral,
        color_matrix_1: common.color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: exif.serial_number,
        color_space: exif.color_space,
        lens_info: exif.lens_info,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: out_bytes,
        metadata_bytes: walk.metadata_bytes,
        frames: walk.frames,
        chunks_inspected,
    };

    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Rw2(Rw2Plan {
            sensor_w,
            crop_left,
            crop_top,
            encoding,
        }),
    })
}

fn read_rw2_data_offset<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd0: &ParsedIfd,
) -> ImgResult<u64> {
    let offset = match ctx.optional_tag_u64(ifd0, TAG_RW2_RAW_DATA_OFFSET)? {
        Some(v) => v,
        None => ctx
            .optional_tag_u64(ifd0, TAG_STRIP_OFFSETS)?
            .ok_or_else(|| {
                ImgError::malformed(
                    "RW2 missing RawDataOffset (0x0118) and StripOffsets (0x0111)",
                    None,
                )
            })?,
    };
    if offset < 8 {
        return Err(ImgError::malformed_bounds(
            "RW2 raw data offset overlaps 8-byte header",
            Some(offset),
            8,
            offset,
        ));
    }
    Ok(offset)
}

fn resolve_rw2_byte_count(
    offset: u64,
    tag_bc: Option<u64>,
    fixed_required: Option<u64>,
    source_len: Option<u64>,
    fallback_raw: u64,
) -> ImgResult<u64> {
    if let Some(bc) = tag_bc {
        return Ok(bc);
    }
    if let Some(total) = source_len {
        if offset >= total {
            return Err(ImgError::malformed_bounds(
                "RW2 raw data offset past end of container",
                Some(offset),
                total,
                offset,
            ));
        }
        return Ok(total - offset);
    }
    // Prefix preflight with unknown container length.
    Ok(fixed_required.unwrap_or(fallback_raw))
}

fn parse_rect_tags<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd0: &ParsedIfd,
    tags: [u16; 4],
    sensor_w: u32,
    sensor_h: u32,
    label: &str,
) -> ImgResult<Option<CropRect>> {
    let (Some(top), Some(left), Some(bottom), Some(right)) = (
        ctx.optional_tag_u64(ifd0, tags[0])?,
        ctx.optional_tag_u64(ifd0, tags[1])?,
        ctx.optional_tag_u64(ifd0, tags[2])?,
        ctx.optional_tag_u64(ifd0, tags[3])?,
    ) else {
        return Ok(None);
    };
    if !(top < bottom
        && bottom <= u64::from(sensor_h)
        && left < right
        && right <= u64::from(sensor_w))
    {
        return Err(ImgError::malformed(
            format!(
                "invalid RW2 {label} ({left},{top})..({right},{bottom}) for {sensor_w}x{sensor_h}"
            ),
            None,
        ));
    }
    Ok(Some(CropRect {
        left: left as u32,
        top: top as u32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    }))
}

fn read_rw2_jpeg_exif<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd0: &ParsedIfd,
    total_entries: &mut u32,
    total_meta_bytes: &mut u64,
) -> ImgResult<Rw2ExifMeta> {
    let Some(tag) = ifd0.raw_tags.get(&TAG_RW2_JPG_FROM_RAW) else {
        return Ok(Rw2ExifMeta::default());
    };
    if tag.payload_bytes <= 4 {
        return Ok(Rw2ExifMeta::default());
    }
    let off = tag.out_of_line_offset;
    let len = tag.payload_bytes;
    let Some(end) = off.checked_add(len) else {
        return Err(ImgError::overflow("rw2_jpeg_end", Some(off), Some(len)));
    };
    if off < 8 {
        return Err(ImgError::malformed_bounds(
            "RW2 JpgFromRaw offset overlaps 8-byte header",
            Some(off),
            8,
            off,
        ));
    }
    if let Some(total) = ctx.source_len
        && end > total
    {
        return Err(ImgError::malformed_bounds(
            "RW2 JpgFromRaw extends past container length",
            Some(off),
            total,
            end,
        ));
    }
    let is_prefix = ctx.source_len.is_none();
    let Some(tiff) = read_jpeg_app1_exif_tiff(
        ctx.source,
        off,
        len,
        is_prefix,
        total_meta_bytes,
        ctx.budget,
    )?
    else {
        return Ok(Rw2ExifMeta::default());
    };
    let hdr = parse_tiff_header(&tiff)?;
    if hdr.is_bigtiff || hdr.first_ifd < 8 {
        return Ok(Rw2ExifMeta::default());
    }
    let src = SliceSource::new(&tiff);
    let ectx = TiffReaderCtx {
        source: &src as &dyn ByteSource,
        header_bytes: 8,
        source_len: Some(tiff.len() as u64),
        big_endian: hdr.big_endian,
        is_bigtiff: false,
        budget: ctx.budget,
    };
    let mut guard = CycleGuard::new(2, 8);
    guard.visit_offset(hdr.first_ifd)?;
    let mut local_meta = 0u64;
    let jifd0 = ectx.read_ifd(hdr.first_ifd, total_entries, &mut local_meta)?;
    let Some(exif_off) = ectx.optional_tag_u64(&jifd0, TAG_EXIF_IFD)? else {
        return Ok(Rw2ExifMeta::default());
    };
    if exif_off < 8 {
        return Ok(Rw2ExifMeta::default());
    }
    guard.visit_offset(exif_off)?;
    let exif = match ectx.read_ifd(exif_off, total_entries, &mut local_meta) {
        Ok(i) => i,
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }) if is_prefix => return Ok(Rw2ExifMeta::default()),
        Err(err) => return Err(err),
    };
    let serial_number = read_bounded_ascii(
        &ectx,
        &exif,
        TAG_EXIF_BODY_SERIAL,
        MAX_RW2_SERIAL_BYTES,
        "RW2 EXIF BodySerialNumber",
    )?;
    let color_space = ectx
        .optional_tag_u64(&exif, TAG_EXIF_COLOR_SPACE)?
        .filter(|&v| matches!(v, 1 | 2 | 0xFFFF))
        .map(|v| v as u16);
    let lens_info = read_exif_lens_spec(
        &ectx,
        &exif,
        TAG_EXIF_LENS_SPEC,
        "RW2 EXIF LensSpecification",
    )?;
    Ok(Rw2ExifMeta {
        serial_number,
        color_space,
        lens_info,
    })
}

fn read_v8_blob<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd0: &ParsedIfd,
    tag_id: u16,
    label: &str,
) -> ImgResult<Vec<u8>> {
    let entry = ifd0.raw_tags.get(&tag_id).ok_or_else(|| {
        ImgError::malformed(format!("RW2 V8 missing {label} (0x{tag_id:04X})"), None)
    })?;
    if entry.payload_bytes < 2 || entry.payload_bytes > RW2_V8_MAX_TAG_BYTES {
        return Err(ImgError::malformed_bounds(
            format!("RW2 V8 {label} size out of bounds"),
            None,
            RW2_V8_MAX_TAG_BYTES,
            entry.payload_bytes,
        ));
    }
    ctx.read_tag_bytes(entry)
}

fn parse_v8_huff(raw: &[u8], bits: u8) -> ImgResult<Rw2V8Huff> {
    let count = usize::from(u16::from_le_bytes([raw[0], raw[1]]));
    let n_syms = usize::from(bits) + 1;
    if count < n_syms || n_syms > RW2_V8_MAX_SYMS || raw.len() < 2 + n_syms * 4 {
        return Err(ImgError::malformed_bounds(
            "RW2 V8 Huffman table (0x0040) shorter than bits + 1 entries",
            None,
            (2 + n_syms * 4) as u64,
            raw.len() as u64,
        ));
    }
    let mut entries = [(0u8, 0u16); RW2_V8_MAX_SYMS];
    for (sym, slot) in entries[..n_syms].iter_mut().enumerate() {
        let p = 2 + sym * 4;
        let len = u16::from_le_bytes([raw[p], raw[p + 1]]);
        let code = u16::from_le_bytes([raw[p + 2], raw[p + 3]]);
        if !(1..=16).contains(&len) || u32::from(code) >= (1u32 << len) {
            return Err(ImgError::malformed(
                format!("invalid RW2 V8 Huffman entry sym={sym} len={len} code=0x{code:X}"),
                None,
            ));
        }
        *slot = (len as u8, code);
    }
    // Check prefix-freeness among the active `0..=bits` symbols (Panasonic pads unused
    // slots above `bits` with dummy 12-bit entries that must be ignored).
    for i in 0..n_syms {
        let (li, ci) = entries[i];
        for (j, &(lj, cj)) in entries[..n_syms].iter().enumerate().skip(i + 1) {
            let m = li.min(lj);
            if (ci >> (li - m)) == (cj >> (lj - m)) {
                return Err(ImgError::malformed(
                    format!("RW2 V8 Huffman prefix collision between symbols {i} and {j}"),
                    None,
                ));
            }
        }
    }
    let mut lut = Box::new([0u16; RW2_V8_LUT_SIZE]);
    let mut long = Vec::new();
    for (sym, &(len, code)) in entries[..n_syms].iter().enumerate() {
        if u32::from(len) <= RW2_V8_LUT_BITS {
            let pad = RW2_V8_LUT_BITS - u32::from(len);
            let base = (usize::from(code)) << pad;
            let val = (u16::from(len) << 8) | (sym as u16);
            lut[base..base + (1usize << pad)].fill(val);
        } else {
            long.push((len, code, sym as u8));
        }
    }
    Ok(Rw2V8Huff { lut, long })
}

fn parse_v8_plan<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd0: &ParsedIfd,
    sensor_w: u32,
    sensor_h: u32,
    bits: u8,
    sensor_raw_bytes: u64,
) -> ImgResult<Rw2V8Plan> {
    if !sensor_w.is_multiple_of(2) || !sensor_h.is_multiple_of(2) {
        return Err(ImgError::malformed(
            format!("RW2 V8 sensor dimensions {sensor_w}x{sensor_h} must be even"),
            None,
        ));
    }
    let huff_raw = read_v8_blob(ctx, ifd0, TAG_RW2_V8_HUFF, "Huffman table")?;
    let huff = parse_v8_huff(&huff_raw, bits)?;

    let offs = read_v8_blob(ctx, ifd0, TAG_RW2_V8_OFFSETS, "tile offsets")?;
    let origs = read_v8_blob(ctx, ifd0, TAG_RW2_V8_ORIGINS, "tile origins")?;
    let bcnts = read_v8_blob(ctx, ifd0, TAG_RW2_V8_BIT_COUNTS, "tile bit counts")?;
    let ws = read_v8_blob(ctx, ifd0, TAG_RW2_V8_WIDTHS, "tile widths")?;
    let hs = read_v8_blob(ctx, ifd0, TAG_RW2_V8_HEIGHTS, "tile heights")?;

    let n = usize::from(u16::from_le_bytes([offs[0], offs[1]]));
    if n == 0 || n > RW2_V8_MAX_TILES {
        return Err(ImgError::malformed_bounds(
            "RW2 V8 tile count out of range",
            None,
            RW2_V8_MAX_TILES as u64,
            n as u64,
        ));
    }
    ctx.budget.check_tile_count(n as u64)?;
    for (blob, stride, label) in [
        (&offs, 4usize, "tile offsets"),
        (&origs, 4, "tile origins"),
        (&bcnts, 4, "tile bit counts"),
        (&ws, 2, "tile widths"),
        (&hs, 2, "tile heights"),
    ] {
        let c = usize::from(u16::from_le_bytes([blob[0], blob[1]]));
        if c != n || blob.len() < 2 + n * stride {
            return Err(ImgError::malformed_bounds(
                format!("RW2 V8 {label} count/length mismatch"),
                None,
                (2 + n * stride) as u64,
                blob.len() as u64,
            ));
        }
    }

    let mut tiles = Vec::with_capacity(n);
    let mut covered = 0u64;
    for i in 0..n {
        let p4 = 2 + i * 4;
        let p2 = 2 + i * 2;
        let offset = u64::from(u32::from_le_bytes([
            offs[p4],
            offs[p4 + 1],
            offs[p4 + 2],
            offs[p4 + 3],
        ]));
        let x = u32::from(u16::from_le_bytes([origs[p4], origs[p4 + 1]]));
        let y = u32::from(u16::from_le_bytes([origs[p4 + 2], origs[p4 + 3]]));
        let bit_count = u64::from(u32::from_le_bytes([
            bcnts[p4],
            bcnts[p4 + 1],
            bcnts[p4 + 2],
            bcnts[p4 + 3],
        ]));
        let w = u32::from(u16::from_le_bytes([ws[p2], ws[p2 + 1]]));
        let h = u32::from(u16::from_le_bytes([hs[p2], hs[p2 + 1]]));
        if w == 0
            || h == 0
            || !x.is_multiple_of(2)
            || !y.is_multiple_of(2)
            || !w.is_multiple_of(2)
            || !h.is_multiple_of(2)
            || x.checked_add(w).is_none_or(|e| e > sensor_w)
            || y.checked_add(h).is_none_or(|e| e > sensor_h)
        {
            return Err(ImgError::malformed(
                format!("invalid RW2 V8 tile {i} rect ({x},{y}) {w}x{h} for {sensor_w}x{sensor_h}"),
                Some(offset),
            ));
        }
        let tile_px = u64::from(w) * u64::from(h);
        if bit_count < tile_px {
            return Err(ImgError::malformed_bounds(
                "RW2 V8 tile bit count smaller than 1 bit per pixel",
                Some(offset),
                tile_px,
                bit_count,
            ));
        }
        let byte_count = bit_count.div_ceil(8);
        let tile_raw = tile_px * 2;
        validate_raw_chunk(
            offset,
            byte_count,
            &ChunkBoundsSpec {
                header_bytes: 8,
                source_len: ctx.source_len,
                expected_raw_bytes: tile_raw,
                total_image_raw_bytes: sensor_raw_bytes,
                is_compressed: sensor_raw_bytes > RATIO_CHECK_MIN_BYTES,
            },
            ctx.budget,
        )?;
        for prev in &tiles {
            let prev: &Rw2V8Tile = prev;
            if x < prev.x + prev.w && prev.x < x + w && y < prev.y + prev.h && prev.y < y + h {
                return Err(ImgError::malformed(
                    format!("overlapping RW2 V8 tile {i}"),
                    Some(offset),
                ));
            }
        }
        covered = covered.saturating_add(tile_px);
        tiles.push(Rw2V8Tile {
            x,
            y,
            w,
            h,
            offset,
            bit_count,
            byte_count,
        });
    }
    let want_px = u64::from(sensor_w) * u64::from(sensor_h);
    if covered != want_px {
        return Err(ImgError::malformed_bounds(
            "RW2 V8 tiles do not cover the full sensor area",
            None,
            want_px,
            covered,
        ));
    }
    Ok(Rw2V8Plan { huff, tiles })
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn read_rotated_packet(sections: &[u8], base_sec: u64, logical_off: u64) -> u128 {
    let sec_idx = ((logical_off >> 14) - base_sec) as usize;
    let sec = &sections[sec_idx * RW2_SECTION_BYTES..(sec_idx + 1) * RW2_SECTION_BYTES];
    let in_sec = (logical_off as usize) & (RW2_SECTION_BYTES - 1);
    if in_sec < RW2_SECTION_TAIL - 8 {
        let p = RW2_SECTION_SPLIT + in_sec;
        let lo = u64::from_le_bytes([
            sec[p],
            sec[p + 1],
            sec[p + 2],
            sec[p + 3],
            sec[p + 4],
            sec[p + 5],
            sec[p + 6],
            sec[p + 7],
        ]);
        let hi = u64::from_le_bytes([
            sec[p + 8],
            sec[p + 9],
            sec[p + 10],
            sec[p + 11],
            sec[p + 12],
            sec[p + 13],
            sec[p + 14],
            sec[p + 15],
        ]);
        u128::from(lo) | (u128::from(hi) << 64)
    } else if in_sec == RW2_SECTION_TAIL - 8 {
        // The single 16-byte packet straddling the 0x4000 -> 0x0000 wrap boundary.
        let p = RW2_SECTION_BYTES - 8;
        let lo = u64::from_le_bytes([
            sec[p],
            sec[p + 1],
            sec[p + 2],
            sec[p + 3],
            sec[p + 4],
            sec[p + 5],
            sec[p + 6],
            sec[p + 7],
        ]);
        let hi = u64::from_le_bytes([
            sec[0], sec[1], sec[2], sec[3], sec[4], sec[5], sec[6], sec[7],
        ]);
        u128::from(lo) | (u128::from(hi) << 64)
    } else {
        let p = in_sec - RW2_SECTION_TAIL;
        let lo = u64::from_le_bytes([
            sec[p],
            sec[p + 1],
            sec[p + 2],
            sec[p + 3],
            sec[p + 4],
            sec[p + 5],
            sec[p + 6],
            sec[p + 7],
        ]);
        let hi = u64::from_le_bytes([
            sec[p + 8],
            sec[p + 9],
            sec[p + 10],
            sec[p + 11],
            sec[p + 12],
            sec[p + 13],
            sec[p + 14],
            sec[p + 15],
        ]);
        u128::from(lo) | (u128::from(hi) << 64)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_v4_block(w: u128, out: &mut [u16; 14]) {
    let mut pos = 128u32;
    let mut pred = [0i32; 2];
    let mut nonz = [0i32; 2];
    let mut sh = 0u32;
    for (u, slot) in out.iter_mut().enumerate() {
        if u % 3 == 2 {
            pos -= 2;
            let code = ((w >> pos) & 3) as u32;
            sh = 4 >> (3 - code);
        }
        let p = u & 1;
        pos -= 8;
        let j = ((w >> pos) & 0xFF) as i32;
        if nonz[p] != 0 {
            if j != 0 {
                pred[p] -= 0x80 << sh;
                if pred[p] < 0 || sh == 4 {
                    pred[p] &= (1 << sh) - 1;
                }
                pred[p] += j << sh;
            }
        } else {
            nonz[p] = j;
            if j != 0 || u > 11 {
                pos -= 4;
                let lo = ((w >> pos) & 0xF) as i32;
                pred[p] = (j << 4) | lo;
            }
        }
        *slot = (pred[p].clamp(0, 0xFFF)) as u16;
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_v5_12_block(w: u128, out: &mut [u16; 10]) {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ((w >> (12 * i)) & 0xFFF) as u16;
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_lsb14_9_block(w: u128, out: &mut [u16; 9]) {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ((w >> (14 * i)) & 0x3FFF) as u16;
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_v6_block(w: u128, out: &mut [u16; 11]) {
    let mut pred = [((w >> 114) & 0x3FFF) as i32, ((w >> 100) & 0x3FFF) as i32];
    out[0] = (pred[0] - RW2_V6_SAMPLE_PEDESTAL).clamp(0, 0x3FFF) as u16;
    out[1] = (pred[1] - RW2_V6_SAMPLE_PEDESTAL).clamp(0, 0x3FFF) as u16;
    let mut pos = 100u32;
    for g in 0..3usize {
        pos -= 2;
        let sc = ((w >> pos) & 3) as u32;
        for k in 0..3usize {
            pos -= 10;
            let v = ((w >> pos) & 0x3FF) as i32;
            let idx = 2 + g * 3 + k;
            let p = idx & 1;
            pred[p] = if sc == 3 {
                v << 4
            } else {
                (pred[p] - (0x200 << sc)).max(0) + (v << sc)
            };
            out[idx] = (pred[p] - RW2_V6_SAMPLE_PEDESTAL).clamp(0, 0x3FFF) as u16;
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_packet_row<F: Fn(usize) -> u128>(
    kind: Rw2PacketKind,
    sx0: usize,
    sx1: usize,
    fetch: F,
    dst: &mut [u16],
) {
    let ppb = kind.pixels_per_block() as usize;
    let b0 = sx0 / ppb;
    let b1 = sx1.div_ceil(ppb);
    let mut tmp = [0u16; 14];
    for b in b0..b1 {
        let w = fetch(b);
        let px0 = b * ppb;
        let px1 = px0 + ppb;
        let full = px0 >= sx0 && px1 <= sx1;
        match kind {
            Rw2PacketKind::V4 => {
                decode_v4_block(w, &mut tmp);
                let c0 = sx0.max(px0) - px0;
                let c1 = sx1.min(px1) - px0;
                let d0 = px0 + c0 - sx0;
                dst[d0..d0 + (c1 - c0)].copy_from_slice(&tmp[c0..c1]);
            }
            Rw2PacketKind::V5 { bits: 12 } => {
                let mut blk = [0u16; 10];
                decode_v5_12_block(w, &mut blk);
                if full {
                    dst[px0 - sx0..px1 - sx0].copy_from_slice(&blk);
                } else {
                    let c0 = sx0.max(px0) - px0;
                    let c1 = sx1.min(px1) - px0;
                    let d0 = px0 + c0 - sx0;
                    dst[d0..d0 + (c1 - c0)].copy_from_slice(&blk[c0..c1]);
                }
            }
            Rw2PacketKind::V5 { .. } | Rw2PacketKind::V7 => {
                let mut blk = [0u16; 9];
                decode_lsb14_9_block(w, &mut blk);
                if full {
                    dst[px0 - sx0..px1 - sx0].copy_from_slice(&blk);
                } else {
                    let c0 = sx0.max(px0) - px0;
                    let c1 = sx1.min(px1) - px0;
                    let d0 = px0 + c0 - sx0;
                    dst[d0..d0 + (c1 - c0)].copy_from_slice(&blk[c0..c1]);
                }
            }
            Rw2PacketKind::V6 => {
                let mut blk = [0u16; 11];
                decode_v6_block(w, &mut blk);
                if full {
                    dst[px0 - sx0..px1 - sx0].copy_from_slice(&blk);
                } else {
                    let c0 = sx0.max(px0) - px0;
                    let c1 = sx1.min(px1) - px0;
                    let d0 = px0 + c0 - sx0;
                    dst[d0..d0 + (c1 - c0)].copy_from_slice(&blk[c0..c1]);
                }
            }
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn unpack_lsb14_9_blocks(src: &[u8], dst: &mut [u16], simd: bool) {
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::rw2_unpack_lsb14_9_u16(src, dst);
        return;
    }
    let _ = simd;
    let (in_blks, _) = src.as_chunks::<16>();
    let (out_blks, _) = dst.as_chunks_mut::<9>();
    for (inp, out) in in_blks.iter().zip(out_blks.iter_mut()) {
        decode_lsb14_9_block(u128::from_le_bytes(*inp), out);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_lsb14_9_row_slice(row_slice: &[u8], sx0: usize, sx1: usize, simd: bool, dst: &mut [u16]) {
    let b0 = sx0 / 9;
    let b1 = sx1.div_ceil(9);
    let fb0 = sx0.div_ceil(9);
    let fb1 = sx1 / 9;
    let (blks, _) = row_slice.as_chunks::<16>();
    if b0 < fb0 {
        let mut blk = [0u16; 9];
        decode_lsb14_9_block(u128::from_le_bytes(blks[b0]), &mut blk);
        let px0 = b0 * 9;
        let c0 = sx0 - px0;
        let c1 = sx1.min(px0 + 9) - px0;
        dst[..c1 - c0].copy_from_slice(&blk[c0..c1]);
        if b0 + 1 == b1 {
            return;
        }
    }
    if fb0 < fb1 {
        let d0 = fb0 * 9 - sx0;
        let d1 = fb1 * 9 - sx0;
        unpack_lsb14_9_blocks(&row_slice[fb0 * 16..fb1 * 16], &mut dst[d0..d1], simd);
    }
    if fb1 < b1 && fb1 >= fb0 {
        let mut blk = [0u16; 9];
        decode_lsb14_9_block(u128::from_le_bytes(blks[fb1]), &mut blk);
        let px0 = fb1 * 9;
        let c1 = sx1 - px0;
        let d0 = px0 - sx0;
        dst[d0..d0 + c1].copy_from_slice(&blk[..c1]);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_lsb14_9_row_rotated(
    sections: &[u8],
    base_sec: u64,
    r_lo: u64,
    sx0: usize,
    sx1: usize,
    simd: bool,
    dst: &mut [u16],
) {
    let b0 = sx0 / 9;
    let b1 = sx1.div_ceil(9);
    let fb0 = sx0.div_ceil(9);
    let fb1 = sx1 / 9;
    if b0 < fb0 {
        let mut blk = [0u16; 9];
        decode_lsb14_9_block(
            read_rotated_packet(sections, base_sec, r_lo + (b0 as u64) * 16),
            &mut blk,
        );
        let px0 = b0 * 9;
        let c0 = sx0 - px0;
        let c1 = sx1.min(px0 + 9) - px0;
        dst[..c1 - c0].copy_from_slice(&blk[c0..c1]);
        if b0 + 1 == b1 {
            return;
        }
    }
    let mut b = fb0;
    while b < fb1 {
        let lo = r_lo + (b as u64) * 16;
        let sec_idx = ((lo >> 14) - base_sec) as usize;
        let sec = &sections[sec_idx * RW2_SECTION_BYTES..(sec_idx + 1) * RW2_SECTION_BYTES];
        let in_sec = (lo as usize) & (RW2_SECTION_BYTES - 1);
        let rem = fb1 - b;
        let d0 = b * 9 - sx0;
        if in_sec < RW2_SECTION_TAIL - 8 {
            let cnt = ((RW2_SECTION_TAIL - 8 - in_sec) / 16).min(rem);
            let p = RW2_SECTION_SPLIT + in_sec;
            unpack_lsb14_9_blocks(&sec[p..p + cnt * 16], &mut dst[d0..d0 + cnt * 9], simd);
            b += cnt;
        } else if in_sec >= RW2_SECTION_TAIL {
            let cnt = ((RW2_SECTION_BYTES - in_sec) / 16).min(rem);
            let p = in_sec - RW2_SECTION_TAIL;
            unpack_lsb14_9_blocks(&sec[p..p + cnt * 16], &mut dst[d0..d0 + cnt * 9], simd);
            b += cnt;
        } else {
            let mut blk = [0u16; 9];
            decode_lsb14_9_block(read_rotated_packet(sections, base_sec, lo), &mut blk);
            dst[d0..d0 + 9].copy_from_slice(&blk);
            b += 1;
        }
    }
    if fb1 < b1 && fb1 >= fb0 {
        let mut blk = [0u16; 9];
        decode_lsb14_9_block(
            read_rotated_packet(sections, base_sec, r_lo + (fb1 as u64) * 16),
            &mut blk,
        );
        let px0 = fb1 * 9;
        let c1 = sx1 - px0;
        let d0 = px0 - sx0;
        dst[d0..d0 + c1].copy_from_slice(&blk[..c1]);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_rotated_row(
    kind: Rw2PacketKind,
    sections: &[u8],
    base_sec: u64,
    r_lo: u64,
    span: (usize, usize),
    simd: bool,
    dst: &mut [u16],
) {
    if matches!(kind, Rw2PacketKind::V5 { bits } if bits != 12) {
        decode_lsb14_9_row_rotated(sections, base_sec, r_lo, span.0, span.1, simd, dst);
    } else {
        decode_packet_row(
            kind,
            span.0,
            span.1,
            |b| read_rotated_packet(sections, base_sec, r_lo + (b as u64) * 16),
            dst,
        );
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_linear_row(
    kind: Rw2PacketKind,
    row_slice: &[u8],
    sx0: usize,
    sx1: usize,
    simd: bool,
    dst: &mut [u16],
) {
    if matches!(kind, Rw2PacketKind::V7) {
        decode_lsb14_9_row_slice(row_slice, sx0, sx1, simd, dst);
    } else {
        let (blks, _) = row_slice.as_chunks::<16>();
        decode_packet_row(kind, sx0, sx1, |b| u128::from_le_bytes(blks[b]), dst);
    }
}

fn decode_packets_region(
    dctx: DecodeCtx<'_>,
    sensor_w: u32,
    offset: u64,
    kind: Rw2PacketKind,
    sroi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(sroi.w, sroi.h, dctx.budget)?;
    let ppb = kind.pixels_per_block();
    let row_bytes = u64::from(sensor_w / ppb) * 16;
    let lo_start = u64::from(sroi.y) * row_bytes;
    let lo_end = u64::from(sroi.y_end()) * row_bytes;
    let (read_start, read_end) = if kind.is_rotated() {
        (
            (lo_start >> 14) * (RW2_SECTION_BYTES as u64),
            lo_end.next_multiple_of(RW2_SECTION_BYTES as u64),
        )
    } else {
        (lo_start, lo_end)
    };
    let span_bytes = read_end - read_start;
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(span_bytes))?;

    let rows_per_band = u32::try_from((RW2_BAND_TARGET_BYTES / row_bytes.max(1)).max(1))
        .unwrap_or(sroi.h)
        .min(sroi.h);
    let n_bands = sroi.h.div_ceil(rows_per_band) as usize;
    let max_band_in = u64::from(rows_per_band)
        .saturating_mul(row_bytes)
        .saturating_add(if kind.is_rotated() {
            2 * RW2_SECTION_BYTES as u64
        } else {
            0
        })
        .min(span_bytes);

    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(n_bands, out_bytes, max_band_in, dctx.budget)
    } else {
        1
    };

    let sx0 = sroi.x as usize;
    let sx1 = sroi.x_end() as usize;
    let rw = sroi.w as usize;

    let simd = dctx.exec.simd_enabled;
    let row_scratch = (rw as u64).saturating_mul(2);

    // On rotated V4/V5, adjacent bands may share one 0x4000 boundary section; read the whole
    // span once when it fits, otherwise charge the exact overlapping band reads before allocating.
    let read_whole = kind.is_rotated()
        && n_bands > 1
        && out_bytes.saturating_add(span_bytes) <= dctx.budget.max_live_bytes
        && span_bytes <= dctx.budget.max_chunk_bytes;
    if read_whole {
        dctx.budget
            .check_alloc_bytes(out_bytes.saturating_add(span_bytes))?;
        let raw = dctx.borrow_chunk(offset + read_start, span_bytes)?;
        let base_sec = read_start >> 14;
        let par_workers = dctx.exec.active_workers(
            sroi.h as usize,
            out_bytes.saturating_add(span_bytes),
            0,
            dctx.budget,
        );
        if par_workers > 1
            && let Some(exec_fn) = dctx.exec.executor
        {
            let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
            let rpb = sroi.h.div_ceil(par_workers as u32);
            let mut heights = Vec::new();
            let mut y0s = Vec::new();
            let mut y = sroi.y;
            while y < sroi.y_end() {
                let h = rpb.min(sroi.y_end() - y);
                y0s.push(y);
                heights.push(h);
                y += h;
            }
            let mut bands = split_row_bands(&mut out, rw, &heights);
            exec_fn(&mut bands, &|bi, dst| {
                let by0 = y0s[bi];
                let bh = heights[bi] as usize;
                for lr in 0..bh {
                    let r_lo = u64::from(by0 + lr as u32) * row_bytes;
                    decode_rotated_row(
                        kind,
                        &raw,
                        base_sec,
                        r_lo,
                        (sx0, sx1),
                        simd,
                        &mut dst[lr * rw..(lr + 1) * rw],
                    );
                }
                Ok(())
            })?;
            return Ok(out);
        }
        let raw_live = if dctx.exec.direct.is_some() {
            0
        } else {
            span_bytes
        };
        if out_bytes
            .saturating_add(raw_live)
            .saturating_add(row_scratch)
            <= dctx.budget.max_live_bytes
        {
            // Avoid a separate full-frame zero-fill pass by streaming rows from an L1 buffer.
            let mut out = try_alloc_vec_cap(alloc_px_count(out_bytes)?, dctx.budget)?;
            let mut row_buf = try_alloc_vec_filled(rw, 0u16, dctx.budget)?;
            for lr in 0..sroi.h as usize {
                let r_lo = u64::from(sroi.y + lr as u32) * row_bytes;
                decode_rotated_row(kind, &raw, base_sec, r_lo, (sx0, sx1), simd, &mut row_buf);
                out.extend_from_slice(&row_buf);
            }
            return Ok(out);
        }
        let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
        for lr in 0..sroi.h as usize {
            let r_lo = u64::from(sroi.y + lr as u32) * row_bytes;
            decode_rotated_row(
                kind,
                &raw,
                base_sec,
                r_lo,
                (sx0, sx1),
                simd,
                &mut out[lr * rw..(lr + 1) * rw],
            );
        }
        return Ok(out);
    }

    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_band_in.saturating_mul(workers as u64)))?;
    let mut heights = Vec::with_capacity(n_bands);
    let mut y0s = Vec::with_capacity(n_bands);
    let mut y = sroi.y;
    let mut total_band_read = 0u64;
    while y < sroi.y_end() {
        let h = rows_per_band.min(sroi.y_end() - y);
        if kind.is_rotated() && n_bands > 1 {
            let b_lo = u64::from(y) * row_bytes;
            let b_hi = u64::from(y + h) * row_bytes;
            let s0 = b_lo >> 14;
            let s1 = b_hi.div_ceil(RW2_SECTION_BYTES as u64);
            total_band_read =
                total_band_read.saturating_add((s1 - s0) * (RW2_SECTION_BYTES as u64));
        }
        y0s.push(y);
        heights.push(h);
        y += h;
    }
    if kind.is_rotated() && n_bands > 1 {
        dctx.budget
            .check_bytes_read(dctx.already_read.saturating_add(total_band_read))?;
    }
    if workers == 1 {
        let band_live = if dctx.exec.direct.is_some() {
            0
        } else {
            max_band_in
        };
        if out_bytes
            .saturating_add(band_live)
            .saturating_add(row_scratch)
            <= dctx.budget.max_live_bytes
        {
            let mut out = try_alloc_vec_cap(alloc_px_count(out_bytes)?, dctx.budget)?;
            let mut row_buf = try_alloc_vec_filled(rw, 0u16, dctx.budget)?;
            if !kind.is_rotated()
                && dctx.exec.direct.is_some()
                && span_bytes <= dctx.budget.max_chunk_bytes
                && span_bytes <= dctx.budget.max_live_bytes
            {
                let raw = dctx.borrow_chunk(offset + lo_start, span_bytes)?;
                let rb = row_bytes as usize;
                for lr in 0..sroi.h as usize {
                    decode_linear_row(
                        kind,
                        &raw[lr * rb..(lr + 1) * rb],
                        sx0,
                        sx1,
                        simd,
                        &mut row_buf,
                    );
                    out.extend_from_slice(&row_buf);
                }
                return Ok(out);
            }
            for (&by0, &bh) in y0s.iter().zip(heights.iter()) {
                let b_lo = u64::from(by0) * row_bytes;
                let b_hi = u64::from(by0 + bh) * row_bytes;
                if kind.is_rotated() {
                    let s0 = b_lo >> 14;
                    let s1 = b_hi.div_ceil(RW2_SECTION_BYTES as u64);
                    let len = (s1 - s0) * (RW2_SECTION_BYTES as u64);
                    let buf = dctx.borrow_chunk(offset + s0 * (RW2_SECTION_BYTES as u64), len)?;
                    for lr in 0..bh as usize {
                        let r_lo = u64::from(by0 + lr as u32) * row_bytes;
                        decode_rotated_row(kind, &buf, s0, r_lo, (sx0, sx1), simd, &mut row_buf);
                        out.extend_from_slice(&row_buf);
                    }
                } else {
                    let buf = dctx.borrow_chunk(offset + b_lo, b_hi - b_lo)?;
                    let rb = row_bytes as usize;
                    for lr in 0..bh as usize {
                        decode_linear_row(
                            kind,
                            &buf[lr * rb..(lr + 1) * rb],
                            sx0,
                            sx1,
                            simd,
                            &mut row_buf,
                        );
                        out.extend_from_slice(&row_buf);
                    }
                }
            }
            return Ok(out);
        }
    }

    let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
    let mut bands = split_row_bands(&mut out, rw, &heights);
    let run_band = |bi: usize, dst: &mut [u16]| -> ImgResult<()> {
        let by0 = y0s[bi];
        let bh = heights[bi];
        let b_lo = u64::from(by0) * row_bytes;
        let b_hi = u64::from(by0 + bh) * row_bytes;
        if kind.is_rotated() {
            let s0 = b_lo >> 14;
            let s1 = b_hi.div_ceil(RW2_SECTION_BYTES as u64);
            let len = (s1 - s0) * (RW2_SECTION_BYTES as u64);
            let buf = dctx.borrow_chunk(offset + s0 * (RW2_SECTION_BYTES as u64), len)?;
            for lr in 0..bh as usize {
                let r_lo = u64::from(by0 + lr as u32) * row_bytes;
                decode_rotated_row(
                    kind,
                    &buf,
                    s0,
                    r_lo,
                    (sx0, sx1),
                    simd,
                    &mut dst[lr * rw..(lr + 1) * rw],
                );
            }
        } else {
            let buf = dctx.borrow_chunk(offset + b_lo, b_hi - b_lo)?;
            let rb = row_bytes as usize;
            for lr in 0..bh as usize {
                decode_linear_row(
                    kind,
                    &buf[lr * rb..(lr + 1) * rb],
                    sx0,
                    sx1,
                    simd,
                    &mut dst[lr * rw..(lr + 1) * rw],
                );
            }
        }
        Ok(())
    };

    if workers > 1
        && let Some(exec_fn) = dctx.exec.executor
    {
        for (ci, chunk) in bands.chunks_mut(workers).enumerate() {
            let base = ci * workers;
            exec_fn(chunk, &|local, dst| run_band(base + local, dst))?;
        }
    } else {
        for (bi, dst) in bands.iter_mut().enumerate() {
            run_band(bi, dst)?;
        }
    }
    Ok(out)
}

/// Zero-copy MSB-first bit reader over bit-reversed bytes (LSB of byte 0 is read first).
struct RevByteBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits_left: u32,
}

impl<'a> RevByteBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits_left: 0,
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            let d = &self.data[self.pos..self.pos + 8];
            let word =
                u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]).reverse_bits();
            let add_bytes = (64 - self.bits_left) >> 3;
            let added = add_bytes * 8;
            let masked = word & (!0u64 << (64 - added));
            self.buf |= masked >> self.bits_left;
            self.pos += add_bytes as usize;
            self.bits_left += added;
        } else {
            while self.bits_left <= 56 && self.pos < self.data.len() {
                let b = self.data[self.pos].reverse_bits();
                self.buf |= u64::from(b) << (56 - self.bits_left);
                self.pos += 1;
                self.bits_left += 8;
            }
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn decode_diff(&mut self, huff: &Rw2V8Huff, base_offset: u64) -> ImgResult<i32> {
        if self.bits_left < 32 {
            self.refill();
        }
        let idx = (self.buf >> (64 - RW2_V8_LUT_BITS)) as usize;
        let entry = huff.lut[idx];
        let (len, sym) = if entry != 0 {
            (u32::from(entry >> 8), u32::from(entry & 0xFF))
        } else {
            let top16 = (self.buf >> 48) as u16;
            let mut found = None;
            for &(l, c, s) in &huff.long {
                if (top16 >> (16 - l)) == c {
                    found = Some((u32::from(l), u32::from(s)));
                    break;
                }
            }
            found.ok_or_else(|| {
                ImgError::malformed("invalid RW2 V8 Huffman codeword", Some(base_offset))
            })?
        };
        let need = len + sym;
        if self.bits_left < need {
            return Err(ImgError::malformed(
                "truncated RW2 V8 tile bitstream",
                Some(base_offset),
            ));
        }
        if sym == 0 {
            self.buf <<= len;
            self.bits_left -= len;
            return Ok(0);
        }
        let v = ((self.buf << len) >> (64 - sym)) as i32;
        self.buf <<= need;
        self.bits_left -= need;
        let half = 1i32 << (sym - 1);
        Ok(if v < half { v - ((1i32 << sym) - 1) } else { v })
    }

    #[inline]
    fn bits_consumed(&self) -> u64 {
        (self.pos as u64) * 8 - u64::from(self.bits_left)
    }
}

#[derive(Clone, Copy)]
struct Rw2V8TileRoi {
    lx0: usize,
    lx1: usize,
    ly0: usize,
    ly1: usize,
    dst_x0: usize,
    dst_y0: usize,
    dst_stride: usize,
    max_val: i32,
}

fn decode_v8_tile_into(
    src: &[u8],
    tile: Rw2V8Tile,
    huff: &Rw2V8Huff,
    spec: Rw2V8TileRoi,
    dst: &mut [u16],
) -> ImgResult<()> {
    let mut br = RevByteBitReader::new(src);
    let tw = tile.w as usize;
    let th = tile.h as usize;
    let stop_y = spec.ly1.next_multiple_of(2).min(th);
    let mut col0_pred = [0i32; 4]; // (0,0), (1,0), (0,1), (1,1)

    let mut ry = 0usize;
    while ry < stop_y {
        let mut pred = col0_pred;
        let y0_on = ry >= spec.ly0 && ry < spec.ly1;
        let y1_on = ry + 1 >= spec.ly0 && ry + 1 < spec.ly1;
        let r0_base = if y0_on {
            (spec.dst_y0 + ry - spec.ly0) * spec.dst_stride + spec.dst_x0
        } else {
            0
        };
        let r1_base = if y1_on {
            (spec.dst_y0 + ry + 1 - spec.ly0) * spec.dst_stride + spec.dst_x0
        } else {
            0
        };
        let mut cx = 0usize;
        while cx < tw {
            for p in &mut pred {
                let v = *p + br.decode_diff(huff, tile.offset)?;
                if v < 0 || v > spec.max_val {
                    return Err(ImgError::malformed(
                        format!("RW2 V8 sample {v} out of range 0..={}", spec.max_val),
                        Some(tile.offset),
                    ));
                }
                *p = v;
            }
            if cx == 0 {
                col0_pred = pred;
            }
            if y0_on || y1_on {
                if cx >= spec.lx0 && cx < spec.lx1 {
                    let dx = cx - spec.lx0;
                    if y0_on {
                        dst[r0_base + dx] = pred[0] as u16;
                    }
                    if y1_on {
                        dst[r1_base + dx] = pred[1] as u16;
                    }
                }
                if cx + 1 >= spec.lx0 && cx + 1 < spec.lx1 {
                    let dx = cx + 1 - spec.lx0;
                    if y0_on {
                        dst[r0_base + dx] = pred[2] as u16;
                    }
                    if y1_on {
                        dst[r1_base + dx] = pred[3] as u16;
                    }
                }
            }
            cx += 2;
        }
        ry += 2;
    }

    let used = br.bits_consumed();
    if used > tile.bit_count || (stop_y == th && used != tile.bit_count) {
        return Err(ImgError::malformed_bounds(
            "RW2 V8 tile decoded bit count does not match declared tag 0x0046",
            Some(tile.offset),
            tile.bit_count,
            used,
        ));
    }
    Ok(())
}

fn decode_v8_region(dctx: DecodeCtx<'_>, v8: &Rw2V8Plan, sroi: Region) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(sroi.w, sroi.h, dctx.budget)?;
    let hits: Vec<(Rw2V8Tile, u32, u32, u32, u32)> = v8
        .tiles
        .iter()
        .copied()
        .filter_map(|t| {
            let ix0 = t.x.max(sroi.x);
            let ix1 = (t.x + t.w).min(sroi.x_end());
            let iy0 = t.y.max(sroi.y);
            let iy1 = (t.y + t.h).min(sroi.y_end());
            (ix0 < ix1 && iy0 < iy1).then_some((t, ix0, ix1, iy0, iy1))
        })
        .collect();

    let roi_payload = sum_byte_counts(hits.iter().map(|(t, ..)| t.byte_count));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;

    let max_seq_scratch = hits.iter().map(|(t, ..)| t.byte_count).max().unwrap_or(0);
    let max_par_scratch = hits
        .iter()
        .map(|(t, ix0, ix1, iy0, iy1)| {
            t.byte_count
                .saturating_add(u64::from(ix1 - ix0) * u64::from(iy1 - iy0) * 2)
        })
        .max()
        .unwrap_or(0);
    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(hits.len(), out_bytes, max_par_scratch, dctx.budget)
    } else {
        1
    };
    let par_live = out_bytes.saturating_add(max_par_scratch.saturating_mul(workers as u64));
    let use_par =
        workers > 1 && dctx.exec.executor.is_some() && par_live <= dctx.budget.max_live_bytes;
    dctx.budget.check_alloc_bytes(if use_par {
        par_live
    } else {
        out_bytes.saturating_add(max_seq_scratch)
    })?;

    let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
    let rw = sroi.w as usize;
    let max_val = i32::from(dctx.mask);

    if use_par && let Some(exec_fn) = dctx.exec.executor {
        for chunk in hits.chunks(workers) {
            let mut bufs: Vec<Vec<u16>> = Vec::with_capacity(chunk.len());
            for &(_, ix0, ix1, iy0, iy1) in chunk {
                let px = ((ix1 - ix0) as usize) * ((iy1 - iy0) as usize);
                bufs.push(try_alloc_vec_filled(px, 0u16, dctx.budget)?);
            }
            {
                let mut slices: Vec<&mut [u16]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
                exec_fn(&mut slices, &|i, dst| {
                    let (t, ix0, ix1, iy0, iy1) = chunk[i];
                    let raw = read_chunk_bytes(dctx.source, t.offset, t.byte_count, dctx.budget)?;
                    decode_v8_tile_into(
                        &raw,
                        t,
                        &v8.huff,
                        Rw2V8TileRoi {
                            lx0: (ix0 - t.x) as usize,
                            lx1: (ix1 - t.x) as usize,
                            ly0: (iy0 - t.y) as usize,
                            ly1: (iy1 - t.y) as usize,
                            dst_x0: 0,
                            dst_y0: 0,
                            dst_stride: (ix1 - ix0) as usize,
                            max_val,
                        },
                        dst,
                    )
                })?;
            }
            for (buf, &(_, ix0, ix1, iy0, iy1)) in bufs.iter().zip(chunk.iter()) {
                let tw = (ix1 - ix0) as usize;
                let th = (iy1 - iy0) as usize;
                let dx = (ix0 - sroi.x) as usize;
                let dy = (iy0 - sroi.y) as usize;
                for r in 0..th {
                    let d0 = (dy + r) * rw + dx;
                    out[d0..d0 + tw].copy_from_slice(&buf[r * tw..(r + 1) * tw]);
                }
            }
        }
    } else {
        for (t, ix0, ix1, iy0, iy1) in hits {
            let raw = read_chunk_bytes(dctx.source, t.offset, t.byte_count, dctx.budget)?;
            decode_v8_tile_into(
                &raw,
                t,
                &v8.huff,
                Rw2V8TileRoi {
                    lx0: (ix0 - t.x) as usize,
                    lx1: (ix1 - t.x) as usize,
                    ly0: (iy0 - t.y) as usize,
                    ly1: (iy1 - t.y) as usize,
                    dst_x0: (ix0 - sroi.x) as usize,
                    dst_y0: (iy0 - sroi.y) as usize,
                    dst_stride: rw,
                    max_val,
                },
                &mut out,
            )?;
        }
    }
    Ok(out)
}

fn decode_packed_region(
    dctx: DecodeCtx<'_>,
    sensor_w: u32,
    offset: u64,
    pack: RawPackFormat,
    sroi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(sroi.w, sroi.h, dctx.budget)?;
    let row_bytes = pack.min_row_bytes(sensor_w)? as u64;
    let read_off = offset + u64::from(sroi.y) * row_bytes;
    let read_len = u64::from(sroi.h) * row_bytes;
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(read_len))?;
    let dec_bytes = u64::from(sensor_w) * u64::from(sroi.h) * 2;
    dctx.budget.check_alloc_bytes(
        out_bytes
            .saturating_add(read_len)
            .saturating_add(if sroi.w == sensor_w { 0 } else { dec_bytes }),
    )?;
    let buf = read_chunk_bytes(dctx.source, read_off, read_len, dctx.budget)?;
    let mut dec = Vec::with_capacity((sensor_w as usize) * (sroi.h as usize));
    unpack_packed_rows(
        &buf,
        sensor_w as usize,
        sroi.h as usize,
        pack,
        row_bytes as usize,
        &mut dec,
    )?;
    if sroi.x == 0 && sroi.w == sensor_w {
        return Ok(dec);
    }
    let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
    let fw = sensor_w as usize;
    let rw = sroi.w as usize;
    let rx = sroi.x as usize;
    for r in 0..sroi.h as usize {
        out[r * rw..(r + 1) * rw].copy_from_slice(&dec[r * fw + rx..r * fw + rx + rw]);
    }
    Ok(out)
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &Rw2Plan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let sroi = Region {
        x: plan.crop_left + roi.x,
        y: plan.crop_top + roi.y,
        w: roi.w,
        h: roi.h,
    };
    let (samples, seek_tier) = match &plan.encoding {
        Rw2Encoding::Packed { offset, pack, .. } => (
            decode_packed_region(dctx, plan.sensor_w, *offset, *pack, sroi)?,
            SeekTier::TierBStrip1D,
        ),
        Rw2Encoding::Packets { offset, kind, .. } => (
            decode_packets_region(dctx, plan.sensor_w, *offset, *kind, sroi)?,
            SeekTier::TierBStrip1D,
        ),
        Rw2Encoding::V8(v8) => (decode_v8_region(dctx, v8, sroi)?, SeekTier::TierATile2D),
    };
    if roi.x == 0 && roi.y == 0 && roi.w == meta.width && roi.h == meta.height {
        return build_mosaic(meta, samples, seek_tier, None);
    }
    let crop = CropRect {
        left: roi.x,
        top: roi.y,
        width: roi.w,
        height: roi.h,
    };
    let (cfa, xtrans) = shift_cfa_for_crop(meta.cfa_pattern, meta.xtrans_pattern, crop)?;
    let mut roi_meta = meta.clone();
    roi_meta.width = roi.w;
    roi_meta.height = roi.h;
    roi_meta.cfa_pattern = cfa;
    roi_meta.xtrans_pattern = xtrans;
    roi_meta.estimated_live_bytes = u64::from(roi.w)
        .saturating_mul(u64::from(roi.h))
        .saturating_mul(2);
    build_mosaic(&roi_meta, samples, seek_tier, None)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: Rw2Plan,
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
    let roi = Region::from_rect((0, 0, meta.width, meta.height))?;
    decode_region(dctx, meta, &plan, roi)
}

pub(super) fn decode_roi(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &Rw2Plan,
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
    let roi = Region::from_rect(rect)?;
    decode_region(dctx, meta, plan, roi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libimg_core::BudgetKind;
    use libimg_io::{MeteredSource, SliceSource};

    #[test]
    fn rotated_multiband_charges_shared_section_and_alloc_pre_read() {
        // V4: 14 px/block -> sensor_w = 14 * 195 = 2730, row_bytes = 3120 (not dividing 0x4000).
        let sensor_w = 14 * 195;
        let row_bytes = 195u64 * 16;
        let rpb = (RW2_BAND_TARGET_BYTES / row_bytes) as u32;
        let h = rpb + 10;
        let band0_end = u64::from(rpb) * row_bytes;
        assert_ne!(band0_end % (RW2_SECTION_BYTES as u64), 0);
        let span_bytes = (u64::from(h) * row_bytes).next_multiple_of(RW2_SECTION_BYTES as u64);
        let sroi = Region {
            x: 0,
            y: 0,
            w: 14,
            h,
        };
        let empty = MeteredSource::new(SliceSource::new(&[]));
        // Force `!read_whole` via `max_chunk_bytes < span_bytes` and allow exactly `span_bytes`
        // (excluding the shared 0x4000 boundary section re-read).
        let tight_read = ResourceBudget {
            max_chunk_bytes: span_bytes - 1,
            max_bytes_read: span_bytes,
            ..ResourceBudget::default()
        };
        let dctx = DecodeCtx {
            source: &empty,
            budget: &tight_read,
            already_read: 0,
            mask: 0x0FFF,
            exec: RawExec::SEQUENTIAL,
        };
        assert!(matches!(
            decode_packets_region(dctx, sensor_w, 0, Rw2PacketKind::V4, sroi),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            })
        ));
        assert_eq!(empty.meter().bytes_read(), 0);

        // `max_live_bytes` fits `out_bytes` alone but not `out_bytes + max_band_in`.
        let out_bytes = u64::from(sroi.w) * u64::from(sroi.h) * 2;
        let tight_live = ResourceBudget {
            max_live_bytes: out_bytes + 1024,
            ..ResourceBudget::default()
        };
        let dctx_live = DecodeCtx {
            source: &empty,
            budget: &tight_live,
            already_read: 0,
            mask: 0x0FFF,
            exec: RawExec::SEQUENTIAL,
        };
        assert!(matches!(
            decode_packets_region(dctx_live, sensor_w, 0, Rw2PacketKind::V4, sroi),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        assert_eq!(empty.meter().bytes_read(), 0);
    }
}
