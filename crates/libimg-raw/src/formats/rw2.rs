//! Clean-room Panasonic RW2 (`0x0055` magic TIFF) container inspector and decoder.
//!
//! Supports:
//! - Panasonic TIFF header magic `0x0055` (`II\x55\x00` / `MM\x00\x55`) and public
//!   Panasonic RAW IFD tags: `0x0002` (`SensorWidth`), `0x0003` (`SensorHeight`),
//!   `0x0004..=0x0007` (`SensorTop/Left/Bottom/RightBorder`), `0x0009`
//!   (`CFAPattern`: `1=RGGB, 2=GRBG, 3=GBRG, 4=BGGR`), `0x000A` (`BitsPerSample`),
//!   `0x001C..=0x001E` (`BlackLevelRed/Green/Blue`), `0x0024..=0x0026`
//!   (`WBRed/Green/BlueLevel`), `0x002D` (`RawFormat`), and `0x0118` (`RawDataOffset`,
//!   falling back to `0x0111` `StripOffsets`).
//! - Uncompressed / packed 12/14/16-bit (`RawFormat` absent or `1`).
//! - `V4` (`RawFormat` `2 | 3 | 4`): 12-bit 14-pixel delta-packed stream read MSB-first
//!   from byte-reversed 16-byte blocks (`byte_idx ^ 0x0F`).
//! - `V5` (`RawFormat` `5`): 16-byte `u128` LE packets read MSB-first (after skipping
//!   high pad bits): 10 × 12-bit pixels (`width % 10 == 0`, 8 pad bits) or
//!   9 × 14-bit pixels (`width % 9 == 0`, 2 pad bits).
//! - `V6` (`RawFormat` `6`): 14-bit 16-byte / 14-pixel delta-packed `u128` LE blocks
//!   (`width % 14 == 0`): `p0` (14b), `p1` (14b), `sh0` (2b), `sh1` (2b) mapped to
//!   `[0, 2, 4, 6]`, and 12 × 8-bit biased deltas (`d == 0` repeats predictor).
//! - `V7` (`RawFormat` `7`): 14-bit 16-byte / 9-pixel LSB-first packed `u128` LE blocks
//!   (`width % 9 == 0`).
//! - `RawFormat` `8` (V8 2D-tiled) and other unknown formats return `UnsupportedFeature`.

use libimg_core::{
    BudgetKind, CfaPattern, ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier,
};
use libimg_io::ByteSource;

use crate::dng::{TiffReaderCtx, read_chunk_bytes};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, bayer_channel_at, unpack_packed_rows};

use super::{
    CameraRawFormat, CameraRawMetadata, ChunkBoundsSpec, CropRect, RawPlan, RawPlanKind,
    TAG_BITS_PER_SAMPLE, TAG_CFA_PATTERN, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_STRIP_BYTE_COUNTS,
    TAG_STRIP_OFFSETS, build_mosaic, check_dim_u64, check_mosaic_bytes, crop_samples,
    read_cfa_pattern, read_common_meta, select_pack_format, shift_cfa_for_crop, validate_bit_depth,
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
const TAG_RW2_RAW_DATA_OFFSET: u16 = 0x0118;

pub(super) struct Rw2Plan {
    sensor_w: u32,
    sensor_h: u32,
    crop: Option<CropRect>,
    offset: u64,
    byte_count: u64,
    encoding: Rw2Encoding,
}

impl Rw2Plan {
    pub(super) const fn payload_bytes(&self) -> u64 {
        self.byte_count
    }
}

#[derive(Debug, Clone, Copy)]
enum Rw2Encoding {
    Packed(RawPackFormat),
    V4,
    V5 { bits: u8 },
    V6,
    V7,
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
    let walk = walk_tiff_ifds(&ctx, first_ifd)?;
    let ifd0 = walk.ifd0();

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

    let crop = parse_borders(&ctx, ifd0, sensor_w, sensor_h)?;
    let (out_w, out_h) = match crop {
        Some(c) => (c.width, c.height),
        None => (sensor_w, sensor_h),
    };
    if let Some(c) = crop
        && (c.left != 0 || c.top != 0 || c.width != sensor_w || c.height != sensor_h)
    {
        let crop_bytes = check_mosaic_bytes(c.width, c.height, budget)?;
        budget.check_alloc_bytes(sensor_raw_bytes.saturating_add(crop_bytes))?;
    }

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

    let fixed_min_bytes = match raw_fmt {
        1 => None,
        2..=4 => {
            if bits != 12 {
                return Err(ImgError::unsupported(
                    format!("RW2 V4 (RawFormat={raw_fmt}) requires 12-bit samples, got {bits}-bit"),
                    None,
                ));
            }
            None
        }
        5 => {
            let ppb = match bits {
                12 => 10u32,
                14 => 9u32,
                _ => {
                    return Err(ImgError::unsupported(
                        format!("RW2 V5 requires 12-bit or 14-bit samples, got {bits}-bit"),
                        None,
                    ));
                }
            };
            if !sensor_w.is_multiple_of(ppb) {
                return Err(ImgError::malformed(
                    format!(
                        "RW2 V5 {bits}-bit SensorWidth ({sensor_w}) must be a multiple of {ppb}"
                    ),
                    None,
                ));
            }
            let row_bytes = u64::from(sensor_w / ppb)
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("rw2_v5_row_bytes", None, None))?;
            Some(
                row_bytes
                    .checked_mul(u64::from(sensor_h))
                    .ok_or_else(|| ImgError::overflow("rw2_v5_bytes", None, None))?,
            )
        }
        6 => {
            if bits != 14 {
                return Err(ImgError::unsupported(
                    format!("RW2 V6 requires 14-bit samples, got {bits}-bit"),
                    None,
                ));
            }
            if !sensor_w.is_multiple_of(14) {
                return Err(ImgError::malformed(
                    format!("RW2 V6 SensorWidth ({sensor_w}) must be a multiple of 14"),
                    None,
                ));
            }
            let row_bytes = u64::from(sensor_w / 14)
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("rw2_v6_row_bytes", None, None))?;
            Some(
                row_bytes
                    .checked_mul(u64::from(sensor_h))
                    .ok_or_else(|| ImgError::overflow("rw2_v6_bytes", None, None))?,
            )
        }
        7 => {
            if bits != 14 {
                return Err(ImgError::unsupported(
                    format!("RW2 V7 requires 14-bit samples, got {bits}-bit"),
                    None,
                ));
            }
            if !sensor_w.is_multiple_of(9) {
                return Err(ImgError::malformed(
                    format!("RW2 V7 SensorWidth ({sensor_w}) must be a multiple of 9"),
                    None,
                ));
            }
            let row_bytes = u64::from(sensor_w / 9)
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("rw2_v7_row_bytes", None, None))?;
            Some(
                row_bytes
                    .checked_mul(u64::from(sensor_h))
                    .ok_or_else(|| ImgError::overflow("rw2_v7_bytes", None, None))?,
            )
        }
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Panasonic RW2 RawFormat {other}"),
                None,
            ));
        }
    };

    let byte_count = match ctx.optional_tag_u64(ifd0, TAG_STRIP_BYTE_COUNTS)? {
        Some(v) => v,
        None => match (fixed_min_bytes, source_len) {
            (Some(req), _) => req,
            (None, Some(total)) => {
                if offset >= total {
                    return Err(ImgError::malformed_bounds(
                        "RW2 raw data offset at or past end of container",
                        Some(offset),
                        total,
                        offset,
                    ));
                }
                total - offset
            }
            (None, None) => {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::UnexpectedEof,
                    message: "RW2 stream length unknown without StripByteCounts".to_owned(),
                    offset: Some(offset),
                });
            }
        },
    };

    let is_compressed = matches!(raw_fmt, 2..=4 | 6);
    validate_raw_chunk(
        offset,
        byte_count,
        &ChunkBoundsSpec {
            header_bytes: 8,
            source_len,
            expected_raw_bytes: sensor_raw_bytes,
            total_image_raw_bytes: sensor_raw_bytes,
            is_compressed,
        },
        budget,
    )?;

    if let Some(req) = fixed_min_bytes
        && byte_count < req
    {
        return Err(ImgError::malformed_bounds(
            format!("truncated RW2 RawFormat {raw_fmt} payload"),
            Some(offset),
            req,
            byte_count,
        ));
    }

    let encoding = match raw_fmt {
        1 => Rw2Encoding::Packed(select_pack_format(
            sensor_w, sensor_h, bits, big_endian, byte_count, false,
        )?),
        2..=4 => {
            if byte_count < 16 {
                return Err(ImgError::malformed_bounds(
                    "RW2 V4 payload smaller than one 16-byte packet",
                    Some(offset),
                    16,
                    byte_count,
                ));
            }
            Rw2Encoding::V4
        }
        5 => Rw2Encoding::V5 { bits },
        6 => Rw2Encoding::V6,
        7 => Rw2Encoding::V7,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Panasonic RW2 RawFormat {other}"),
                None,
            ));
        }
    };

    let base_cfa = if ifd0.raw_tags.contains_key(&TAG_CFA_PATTERN) {
        read_cfa_pattern(&ctx, ifd0, ifd0, false)?.0
    } else if let Some(code) = ctx.optional_tag_u64(ifd0, TAG_RW2_CFA_PATTERN)? {
        match code {
            1 => CfaPattern::Rggb,
            2 => CfaPattern::Grbg,
            3 => CfaPattern::Gbrg,
            4 => CfaPattern::Bggr,
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported RW2 CFAPattern code {other}"),
                    None,
                ));
            }
        }
    } else {
        CfaPattern::Rggb
    };
    let cfa_pattern = match crop {
        Some(c) => shift_cfa_for_crop(base_cfa, None, c)?.0,
        None => base_cfa,
    };

    let common = read_common_meta(&ctx, ifd0, ifd0)?;
    // Embedded TIFF/DNG 50714/50717 black/white-level quads follow DNG's
    // ActiveArea-anchored convention (relative to the cropped/shifted CFA origin),
    // matching RW2's per-channel 0x001C..=0x001E mapping via shifted `cfa_pattern`.
    let black_level = match common.black_level {
        Some(v) => Some(v),
        None => match (
            ctx.optional_tag_u64(ifd0, TAG_RW2_BLACK_RED)?,
            ctx.optional_tag_u64(ifd0, TAG_RW2_BLACK_GREEN)?,
            ctx.optional_tag_u64(ifd0, TAG_RW2_BLACK_BLUE)?,
        ) {
            (Some(r), Some(g), Some(b)) => {
                let rgb = [r as f32, g as f32, b as f32];
                Some([
                    rgb[bayer_channel_at(cfa_pattern, 0, 0)?.rgb_index()],
                    rgb[bayer_channel_at(cfa_pattern, 1, 0)?.rgb_index()],
                    rgb[bayer_channel_at(cfa_pattern, 0, 1)?.rgb_index()],
                    rgb[bayer_channel_at(cfa_pattern, 1, 1)?.rgb_index()],
                ])
            }
            _ => None,
        },
    };
    let as_shot_neutral = match common.as_shot_neutral {
        Some(v) => Some(v),
        None => match (
            ctx.optional_tag_u64(ifd0, TAG_RW2_WB_RED)?,
            ctx.optional_tag_u64(ifd0, TAG_RW2_WB_GREEN)?,
            ctx.optional_tag_u64(ifd0, TAG_RW2_WB_BLUE)?,
        ) {
            (Some(r), Some(g), Some(b)) => wb_rgb_gains_to_neutral(r as f32, g as f32, b as f32),
            _ => None,
        },
    };

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Rw2,
        width: out_w,
        height: out_h,
        bit_depth,
        cfa_pattern,
        xtrans_pattern: None,
        compression: raw_fmt as u32,
        make: common.make,
        model: common.model,
        unique_camera_model: common.unique_camera_model,
        orientation: common.orientation,
        black_level,
        white_level: common.white_level,
        as_shot_neutral,
        color_matrix_1: common.color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
        active_area: None,
        default_crop: None,
        serial_number: None,
        color_space: None,
        lens_info: None,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: sensor_raw_bytes,
        metadata_bytes: walk.metadata_bytes,
        frames: walk.frames,
        chunks_inspected: 1,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Rw2(Rw2Plan {
            sensor_w,
            sensor_h,
            crop,
            offset,
            byte_count,
            encoding,
        }),
    })
}

fn parse_borders<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd0: &crate::dng::ParsedIfd,
    sensor_w: u32,
    sensor_h: u32,
) -> ImgResult<Option<CropRect>> {
    let (Some(top), Some(left), Some(bottom), Some(right)) = (
        ctx.optional_tag_u64(ifd0, TAG_RW2_TOP_BORDER)?,
        ctx.optional_tag_u64(ifd0, TAG_RW2_LEFT_BORDER)?,
        ctx.optional_tag_u64(ifd0, TAG_RW2_BOTTOM_BORDER)?,
        ctx.optional_tag_u64(ifd0, TAG_RW2_RIGHT_BORDER)?,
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
                "invalid RW2 sensor border crop ({left},{top})..({right},{bottom}) for {sensor_w}x{sensor_h}"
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

/// MSB-first bit reader over 16-byte little-endian-reversed RW2 V4 blocks (`idx ^ 0x0F`).
struct Rw2V4BitReader<'a> {
    blocks: &'a [[u8; 16]],
    byte_idx: usize,
    buf: u8,
    bits_left: u8,
    base_offset: u64,
}

impl<'a> Rw2V4BitReader<'a> {
    fn new(src: &'a [u8], base_offset: u64) -> Self {
        let (blocks, _) = src.as_chunks::<16>();
        Self {
            blocks,
            byte_idx: 0,
            buf: 0,
            bits_left: 0,
            base_offset,
        }
    }

    fn read_bits(&mut self, count: u8) -> ImgResult<u32> {
        let mut val = 0u32;
        for _ in 0..count {
            if self.bits_left == 0 {
                let blk = self.byte_idx / 16;
                let lane = (self.byte_idx & 15) ^ 0x0F;
                let block = self.blocks.get(blk).ok_or_else(|| {
                    ImgError::malformed(
                        "truncated RW2 V4 16-byte packet bitstream",
                        Some(self.base_offset.saturating_add(self.byte_idx as u64)),
                    )
                })?;
                self.buf = block[lane];
                self.byte_idx += 1;
                self.bits_left = 8;
            }
            self.bits_left -= 1;
            val = (val << 1) | u32::from((self.buf >> self.bits_left) & 1);
        }
        Ok(val)
    }
}

fn decode_rw2_v4(
    src: &[u8],
    base_offset: u64,
    width: usize,
    height: usize,
    out: &mut Vec<u16>,
) -> ImgResult<()> {
    let mut br = Rw2V4BitReader::new(src, base_offset);
    for _row in 0..height {
        let mut pred = [0i32; 2];
        let mut nonz = [0u32; 2];
        let mut sh = 0u32;
        for col in 0..width {
            let u = col % 14;
            if u == 0 {
                pred = [0, 0];
                nonz = [0, 0];
                sh = 0;
            }
            if u % 3 == 2 {
                sh = 4u32 >> (3 - br.read_bits(2)?);
            }
            let p = u & 1;
            if nonz[p] != 0 {
                let j = br.read_bits(8)? as i32;
                if j != 0 {
                    pred[p] -= 0x80i32 << sh;
                    if pred[p] < 0 || sh == 4 {
                        pred[p] &= (1i32 << sh) - 1;
                    }
                    pred[p] += j << sh;
                }
            } else {
                nonz[p] = br.read_bits(8)?;
                if nonz[p] != 0 || u > 11 {
                    pred[p] = ((nonz[p] << 4) | br.read_bits(4)?) as i32;
                }
            }
            pred[p] = pred[p].clamp(0, 0x0FFF);
            out.push(pred[p] as u16);
        }
    }
    Ok(())
}

fn decode_rw2_v5(src: &[u8], width: usize, height: usize, bits: u8, out: &mut Vec<u16>) {
    let ppb = if bits == 12 { 10usize } else { 9usize };
    let b = u32::from(bits);
    let mask = (1u128 << b) - 1;
    let total_blocks = (width / ppb) * height;
    let (blocks, _) = src.as_chunks::<16>();
    for block in &blocks[..total_blocks] {
        let word = u128::from_le_bytes(*block);
        for i in 0..ppb {
            let shift = ((ppb - 1 - i) as u32) * b;
            out.push(((word >> shift) & mask) as u16);
        }
    }
}

fn decode_rw2_v6(src: &[u8], width: usize, height: usize, out: &mut Vec<u16>) {
    const SHIFTS: [u32; 4] = [0, 2, 4, 6];
    let total_blocks = (width / 14) * height;
    let (blocks, _) = src.as_chunks::<16>();
    for block in &blocks[..total_blocks] {
        let word = u128::from_le_bytes(*block);
        let mut pred = [(word & 0x3FFF) as i32, ((word >> 14) & 0x3FFF) as i32];
        let sh = [
            SHIFTS[((word >> 28) & 0x3) as usize],
            SHIFTS[((word >> 30) & 0x3) as usize],
        ];
        out.push(pred[0] as u16);
        out.push(pred[1] as u16);
        for k in 2..14usize {
            let p = k & 1;
            let d = ((word >> (32 + (k - 2) * 8)) & 0xFF) as i32;
            if d != 0 {
                let s = sh[p];
                pred[p] -= 0x80i32 << s;
                if pred[p] < 0 || s == 6 {
                    pred[p] &= (1i32 << s) - 1;
                }
                pred[p] += d << s;
            }
            pred[p] = pred[p].clamp(0, 0x3FFF);
            out.push(pred[p] as u16);
        }
    }
}

fn decode_rw2_v7(src: &[u8], width: usize, height: usize, out: &mut Vec<u16>) {
    let total_blocks = (width / 9) * height;
    let (blocks, _) = src.as_chunks::<16>();
    for block in &blocks[..total_blocks] {
        let word = u128::from_le_bytes(*block);
        for i in 0..9usize {
            out.push(((word >> (i * 14)) & 0x3FFF) as u16);
        }
    }
}

pub(super) fn decode<S: ByteSource + ?Sized>(
    source: &S,
    meta: &CameraRawMetadata,
    plan: Rw2Plan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let raw_bytes = check_mosaic_bytes(plan.sensor_w, plan.sensor_h, budget)?;
    budget.check_bytes_read(plan.byte_count)?;
    budget.check_alloc_bytes(raw_bytes.saturating_add(plan.byte_count))?;
    let px = usize::try_from(raw_bytes / 2)
        .map_err(|_| ImgError::overflow("rw2_pixels_usize", Some(raw_bytes / 2), None))?;
    let buf = read_chunk_bytes(source, plan.offset, plan.byte_count, budget)?;
    let mut samples = Vec::with_capacity(px);
    let sw = plan.sensor_w as usize;
    let sh = plan.sensor_h as usize;
    let seek_tier = match plan.encoding {
        Rw2Encoding::Packed(pack) => {
            let stride = pack.min_row_bytes(plan.sensor_w)?;
            unpack_packed_rows(&buf, sw, sh, pack, stride, &mut samples)?;
            SeekTier::TierBStrip1D
        }
        Rw2Encoding::V4 => {
            decode_rw2_v4(&buf, plan.offset, sw, sh, &mut samples)?;
            SeekTier::TierCSequential
        }
        Rw2Encoding::V5 { bits } => {
            decode_rw2_v5(&buf, sw, sh, bits, &mut samples);
            SeekTier::TierBStrip1D
        }
        Rw2Encoding::V6 => {
            decode_rw2_v6(&buf, sw, sh, &mut samples);
            SeekTier::TierBStrip1D
        }
        Rw2Encoding::V7 => {
            decode_rw2_v7(&buf, sw, sh, &mut samples);
            SeekTier::TierBStrip1D
        }
    };
    drop(buf);
    let cropped = crop_samples(samples, plan.sensor_w, plan.sensor_h, plan.crop, budget)?;
    build_mosaic(meta, cropped, seek_tier, None)
}
