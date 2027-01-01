//! Clean-room Sony ARW / SR2 container inspector and decoder.
//!
//! Supports:
//! - `ARW2` 16-byte / 16-pixel LSB-first delta-packed blocks (`Compression` 32767):
//!   two interleaved 16-byte blocks per 32 horizontal pixels (even then odd parity);
//!   each 128-bit block stores `max` (11b), `min` (11b), `imax` (4b), `imin` (4b),
//!   and 14 × 7-bit deltas with shift `sh in 0..=4` such that `(0x80 << sh) > max - min`.
//!   Optional `LinearizationTable` (`50712`) or `SonyToneCurve` (`0x7010`, 5-segment
//!   piecewise-linear with slopes `1, 2, 4, 8, 16` over `val11 << 1`). Accelerated via
//!   safe `u64` SWAR + 2048-entry LUT and opt-in `libimg-simd` (AVX2 / NEON).
//! - Uncompressed 16-bit and packed 12/14-bit, stripped or tiled (`Compression` 1, 32769,
//!   or 32767 with `SonyRawFileType` `0`/`1` or `BitsPerSample == 16`).
//! - Lossless LJPEG-92, stripped or tiled (`Compression` 7, and `32767` with
//!   `SonyRawFileType` `3`/`4`).
//! - Seekable tile- and strip-skipping ROI decoding (`decode_roi`) with odd-origin Bayer
//!   CFA phase shifting, plus optional budget-capped parallel band dispatch.
//! - Encrypted Sony `SR2SubIFD` (`0x7200` offset, `0x7201` length, `0x7221` 4-byte key;
//!   128-word MSB-first `x^127 + x^63 + 1` LFSR seeded by `key = key * 5^11 + 1`)
//!   discovered via `SR2Private` (`0xC634`), `ExifIFD` (`0x8769`), Sony Alpha `MakerNote`
//!   (`0x927C`, `SONY DSC ` / `SONY CAM `), raw IFD, or IFD0, recovering `0x7000`
//!   (`SonyRawFileType` `0..=5`), `0x7010` (`SonyToneCurve`), `0x7310` (`BlackLevel`),
//!   `0x7313` (`WB_RGGBLevels`), `0x7800` (`ColorMatrix`, scaled by `1/1024`, suppressed
//!   when Creative Look metadata `0x7770`/`0x74C0` or `0x7805`/`0x7806` is present because
//!   Sony Alpha stores a per-look RGB-to-RGB matrix there rather than DNG `XYZ -> camera`),
//!   `0x7805`/`0x7806` (display tone+shoulder curve resampled into a 1025-entry uniform
//!   linear-to-linear `contrast_curve` LUT), `0x787F` (`WhiteLevel`, preferred over a
//!   nominal full-scale `50717` ceiling), `ActiveArea` (`50829`), and `DefaultCrop`
//!   (`50719`/`50720` or Sony `0x74C7`/`0x74C8`).
//! - `Compression` 32766 and `SonyRawFileType == 6` (ARW6) return `UnsupportedFeature`.

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;
use libimg_ops::color::srgb_to_linear_channel;

use crate::dng::{
    ParsedIfd, RawTagEntry, TiffReaderCtx, read_chunk_bytes, read_u16_from, read_u32_from,
};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, bayer_channel_at, shift_bayer_pattern};

use super::{
    COMPRESSION_JPEG, COMPRESSION_PACKED_RAW, COMPRESSION_SONY_ARW, COMPRESSION_SONY_ARW_V2_ALT,
    COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata, DecodeCtx, PartialCrop, RawExec,
    RawPlan, RawPlanKind, Region, SONY_DISPLAY_CURVE_LUT_LEN, StripChunk, StripSpan,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_MAKER_NOTE,
    TAG_SONY_BLACK_LEVEL, TAG_SONY_COLOR_MATRIX, TAG_SONY_COLOR_MODE, TAG_SONY_CROP_SIZE,
    TAG_SONY_CROP_TOP_LEFT, TAG_SONY_DISPLAY_CURVE_X, TAG_SONY_DISPLAY_CURVE_Y,
    TAG_SONY_RAW_FILE_TYPE, TAG_SONY_SR2_DATA_IFD, TAG_SONY_SR2_PRIVATE, TAG_SONY_SR2_SUBIFD_KEY,
    TAG_SONY_SR2_SUBIFD_LENGTH, TAG_SONY_SR2_SUBIFD_OFFSET, TAG_SONY_TONE_CURVE, TAG_SONY_WB_RGGB,
    TAG_SONY_WHITE_LEVEL, TAG_TILE_OFFSETS, TYPE_BYTE, TYPE_IFD, TYPE_LONG, TYPE_SHORT, TYPE_SLONG,
    TYPE_SSHORT, TYPE_UNDEFINED, TiffWalk, TileChunk, TileGrid, TileSlice, alloc_px_count,
    apply_curve, build_mosaic, check_mosaic_bytes, collect_strips, collect_tiles,
    decode_ljpeg_strips_region, decode_packed_strips_region, decode_tiles_region,
    intersecting_strips, read_active_area_ifd, read_cfa_pattern, read_common_meta, read_exif_ifd,
    read_linearization_table, read_partial_crop_ifd, read_u32_pair_tag, required_u32,
    select_pack_format, select_raw_ifd, split_row_bands, tile_grid_from, validate_active_area,
    validate_bit_depth, validate_default_crop, wb_rgb_gains_to_neutral,
};

const MIN_CLASSIC_IFD_BYTES: u64 = 6;
const MAX_SONY_META_IFD_CHAIN: u32 = 8;
const SONY_MN_HEADER_LEN: usize = 12;
const SONY_MN_DSC: &[u8; SONY_MN_HEADER_LEN] = b"SONY DSC \0\0\0";
const SONY_MN_CAM: &[u8; SONY_MN_HEADER_LEN] = b"SONY CAM \0\0\0";
const SR2_LCG_MUL: u32 = 48_828_125; // 5^11
const ARW2_MIN_ROWS_PER_PARALLEL_BAND: usize = 16;
const SONY_DISPLAY_CURVE_X_UNIT: i64 = 1 << 20;
const MAX_SONY_DISPLAY_CURVE_POINTS: u64 = 1024;

pub(super) struct ArwPlan {
    encoding: ArwEncoding,
    curve: Option<Vec<u16>>,
    tone_knees: Option<[u16; 4]>,
}

impl ArwPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            ArwEncoding::Packed(strips) => {
                super::sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
            ArwEncoding::PackedTiles { tiles, .. } => {
                super::sum_byte_counts(tiles.iter().map(|(t, _)| t.byte_count))
            }
            ArwEncoding::LjpegStrips(strips) | ArwEncoding::Arw2(strips) => {
                super::sum_byte_counts(strips.iter().map(|s| s.byte_count))
            }
            ArwEncoding::LjpegTiles { tiles, .. } => {
                super::sum_byte_counts(tiles.iter().map(|t| t.byte_count))
            }
        }
    }
}

enum ArwEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    PackedTiles {
        grid: TileGrid,
        tiles: Vec<(TileChunk, RawPackFormat)>,
    },
    LjpegStrips(Vec<StripChunk>),
    LjpegTiles {
        grid: TileGrid,
        tiles: Vec<TileChunk>,
    },
    Arw2(Vec<StripChunk>),
}

fn validate_sony_raw_file_type(val: Option<u64>) -> ImgResult<()> {
    match val {
        None | Some(0..=5) => Ok(()),
        Some(6) => Err(ImgError::unsupported(
            "Sony ARW6 lossy DWT compression (SonyRawFileType=6) is not supported",
            None,
        )),
        Some(other) => Err(ImgError::unsupported(
            format!("unsupported SonyRawFileType ({other})"),
            None,
        )),
    }
}

fn collect_ljpeg_encoding<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    width: u32,
    height: u32,
    raw_bytes: u64,
) -> ImgResult<(ArwEncoding, u32)> {
    if raw_ifd.raw_tags.contains_key(&TAG_TILE_OFFSETS) {
        let (cols, rows, tiles) = collect_tiles(ctx, raw_ifd, width, height, raw_bytes, true)?;
        let grid = tile_grid_from(cols, rows, &tiles, "Sony ARW")?;
        let n = u32::try_from(tiles.len()).unwrap_or(u32::MAX);
        Ok((ArwEncoding::LjpegTiles { grid, tiles }, n))
    } else {
        let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
        let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
        Ok((ArwEncoding::LjpegStrips(strips), n))
    }
}

fn check_unpacked_chunk_len(
    pack: RawPackFormat,
    w: u32,
    h: u32,
    offset: u64,
    byte_count: u64,
    label: &str,
) -> ImgResult<()> {
    let needed = (pack.min_row_bytes(w)? as u64)
        .checked_mul(u64::from(h))
        .ok_or_else(|| ImgError::overflow("arw_unpacked_bytes", None, None))?;
    if byte_count < needed {
        return Err(ImgError::malformed_bounds(
            label,
            Some(offset),
            needed,
            byte_count,
        ));
    }
    Ok(())
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<RawPlan> {
    let raw_idx = select_raw_ifd(
        ctx,
        walk,
        &[
            COMPRESSION_SONY_ARW,
            COMPRESSION_SONY_ARW_V2_ALT,
            COMPRESSION_PACKED_RAW,
            COMPRESSION_JPEG,
        ],
    )?;

    let (compression, top_raw_type, cfa_pattern) = {
        let raw_ifd = &walk.ifds[raw_idx].1;
        let ifd0 = walk.ifd0();
        let compression = ctx
            .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
            .unwrap_or(COMPRESSION_UNCOMPRESSED);
        if compression == COMPRESSION_SONY_ARW_V2_ALT {
            return Err(ImgError::unsupported(
                "unsupported Sony ARW compressed variant (Compression=32766)",
                None,
            ));
        }
        let top_raw_type = match ctx.optional_tag_u64(raw_ifd, TAG_SONY_RAW_FILE_TYPE)? {
            Some(v) => Some(v),
            None => ctx.optional_tag_u64(ifd0, TAG_SONY_RAW_FILE_TYPE)?,
        };
        validate_sony_raw_file_type(top_raw_type)?;
        let (cfa_pattern, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
        (compression, top_raw_type, cfa_pattern)
    };

    let extra = read_sony_extended_meta(ctx, walk, raw_idx, cfa_pattern)?;
    let sony_raw_type = top_raw_type.or(extra.sony_raw_file_type);
    validate_sony_raw_file_type(sony_raw_type)?;

    let raw_ifd = &walk.ifds[raw_idx].1;
    let ifd0 = walk.ifd0();

    let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "ImageWidth")?;
    let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "ImageLength")?;
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;
    let tag_bps = ctx
        .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
        .unwrap_or(14);
    let is_tiled = raw_ifd.raw_tags.contains_key(&TAG_TILE_OFFSETS);

    let (encoding, effective_bps, chunks_inspected) = match compression {
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW => {
            let bd = validate_bit_depth(tag_bps, "ARW")?;
            let packed_only = compression == COMPRESSION_PACKED_RAW;
            if is_tiled {
                let (cols, rows, tiles) =
                    collect_tiles(ctx, raw_ifd, width, height, raw_bytes, false)?;
                let grid = tile_grid_from(cols, rows, &tiles, "Sony ARW")?;
                let mut packed = Vec::with_capacity(tiles.len());
                for t in tiles {
                    let pack = select_pack_format(
                        t.tile_w,
                        t.tile_h,
                        bd.bits(),
                        ctx.big_endian,
                        t.byte_count,
                        packed_only,
                    )?;
                    packed.push((t, pack));
                }
                let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                (
                    ArwEncoding::PackedTiles {
                        grid,
                        tiles: packed,
                    },
                    tag_bps,
                    n,
                )
            } else {
                let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, false)?;
                let mut packed = Vec::with_capacity(strips.len());
                for s in strips {
                    let pack = select_pack_format(
                        width,
                        s.rows,
                        bd.bits(),
                        ctx.big_endian,
                        s.byte_count,
                        packed_only,
                    )?;
                    packed.push((s, pack));
                }
                let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                (ArwEncoding::Packed(packed), tag_bps, n)
            }
        }
        COMPRESSION_JPEG => {
            validate_bit_depth(tag_bps, "ARW")?;
            let (enc, n) = collect_ljpeg_encoding(ctx, raw_ifd, width, height, raw_bytes)?;
            (enc, tag_bps, n)
        }
        COMPRESSION_SONY_ARW => {
            if matches!(sony_raw_type, Some(3 | 4)) {
                let eff = if tag_bps == 8 { 14 } else { tag_bps };
                validate_bit_depth(eff, "ARW")?;
                let (enc, n) = collect_ljpeg_encoding(ctx, raw_ifd, width, height, raw_bytes)?;
                (enc, eff, n)
            } else if matches!(sony_raw_type, Some(0 | 1)) || tag_bps == 16 {
                let eff = match sony_raw_type {
                    Some(0) => 14,
                    Some(1) => 12,
                    _ => tag_bps,
                };
                let bd = validate_bit_depth(eff, "ARW")?;
                let pack = if ctx.big_endian {
                    RawPackFormat::Unpacked16Be {
                        bit_depth: bd.bits(),
                    }
                } else {
                    RawPackFormat::Unpacked16Le {
                        bit_depth: bd.bits(),
                    }
                };
                if is_tiled {
                    let (cols, rows, tiles) =
                        collect_tiles(ctx, raw_ifd, width, height, raw_bytes, false)?;
                    let grid = tile_grid_from(cols, rows, &tiles, "Sony ARW")?;
                    let mut packed = Vec::with_capacity(tiles.len());
                    for t in tiles {
                        check_unpacked_chunk_len(
                            pack,
                            t.tile_w,
                            t.tile_h,
                            t.offset,
                            t.byte_count,
                            "uncompressed Sony ARW tile smaller than expected 16-bit bytes",
                        )?;
                        packed.push((t, pack));
                    }
                    let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                    (
                        ArwEncoding::PackedTiles {
                            grid,
                            tiles: packed,
                        },
                        eff,
                        n,
                    )
                } else {
                    let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, false)?;
                    let mut packed = Vec::with_capacity(strips.len());
                    for s in strips {
                        check_unpacked_chunk_len(
                            pack,
                            width,
                            s.rows,
                            s.offset,
                            s.byte_count,
                            "uncompressed Sony ARW strip smaller than expected 16-bit bytes",
                        )?;
                        packed.push((s, pack));
                    }
                    let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                    (ArwEncoding::Packed(packed), eff, n)
                }
            } else {
                // ARW2 16-byte / 16-pixel delta-packed (2 interleaved blocks per 32 columns).
                if !width.is_multiple_of(32) {
                    return Err(ImgError::malformed(
                        format!("Sony ARW2 width ({width}) must be a multiple of 32"),
                        None,
                    ));
                }
                let eff = match tag_bps {
                    8 | 14 => 14,
                    11 | 12 => tag_bps,
                    other => {
                        return Err(ImgError::unsupported(
                            format!("unsupported Sony ARW2 BitsPerSample {other}"),
                            None,
                        ));
                    }
                };
                let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, false)?;
                for s in &strips {
                    let needed = u64::from(width)
                        .checked_mul(u64::from(s.rows))
                        .ok_or_else(|| ImgError::overflow("arw2_strip_bytes", None, None))?;
                    if s.byte_count < needed {
                        return Err(ImgError::malformed_bounds(
                            "truncated Sony ARW2 strip (expected 1 byte per pixel)",
                            Some(s.offset),
                            needed,
                            s.byte_count,
                        ));
                    }
                }
                let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
                (ArwEncoding::Arw2(strips), eff, n)
            }
        }
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Sony ARW compression {other}"),
                None,
            ));
        }
    };

    let common = read_common_meta(ctx, raw_ifd, ifd0)?;
    let curve = read_linearization_table(ctx, raw_ifd, ifd0)?;

    let mut top = SonyExtraMeta::default();
    top.merge_from_ifd(ctx, raw_ifd, cfa_pattern)?;
    if raw_idx != 0 {
        top.merge_from_ifd(ctx, ifd0, cfa_pattern)?;
    }
    top.merge_fallback(extra);

    // Sony's 0x7010 5-segment tone curve always expands 11-bit ARW2 samples into the
    // 14-bit domain (0..=16383), even when BitsPerSample is tagged 12 (e.g. DSC-RX0).
    let out_bps = if matches!(encoding, ArwEncoding::Arw2(_))
        && curve.is_none()
        && top.tone_knees.is_some()
        && effective_bps < 14
    {
        14
    } else {
        effective_bps
    };
    let bit_depth = validate_bit_depth(out_bps, "ARW")?;

    let active_area = validate_active_area(top.active_area, width, height, "Sony ARW")?;
    let default_crop = validate_default_crop(
        top.dng_crop,
        top.sony_crop,
        active_area,
        (width, height),
        "Sony ARW",
        "SonyCrop",
    )?;

    let black_level = common.black_level.or(top.black_level);
    let white_level =
        resolve_sony_white_level(common.white_level, top.white_level, black_level, out_bps);
    // Sony Alpha SR2SubIFDs carrying Creative Look tags store a per-look RGB-to-RGB
    // matrix in 0x7800, not a DNG CIE XYZ -> camera ColorMatrix1. Leave
    // color_matrix_1 to an explicit DNG 50721 tag or the CameraRegistry profile.
    let sony_color_matrix = if top.has_creative_look {
        None
    } else {
        top.color_matrix_1
    };

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Arw,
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
        white_level,
        as_shot_neutral: common.as_shot_neutral.or(top.as_shot_neutral),
        color_matrix_1: common.color_matrix_1.or(sony_color_matrix),
        calibration_illuminant1: common.calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: None,
        color_space: None,
        lens_info: None,
        contrast_curve: top.display_curve,
        dynamic_range: None,
        estimated_live_bytes: raw_bytes,
        metadata_bytes: walk.metadata_bytes,
        frames: walk.frames,
        chunks_inspected,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Arw(ArwPlan {
            encoding,
            curve,
            tone_knees: top.tone_knees,
        }),
    })
}

/// Read-only view of an already-bounded in-memory slice mapped at file offset `[base, base + len)`.
///
/// Allows reusing [`TiffReaderCtx`] for Sony `SR2SubIFD` and `MakerNote` blocks whose out-of-line
/// tag offsets are relative to the TIFF file start while preventing any read outside the window.
struct WindowSource<'a> {
    base: u64,
    data: &'a [u8],
}

impl ByteSource for WindowSource<'_> {
    fn len(&self) -> Option<u64> {
        self.base.checked_add(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if offset < self.base {
            return Err(ImgError::malformed_bounds(
                "offset precedes embedded Sony IFD window",
                Some(offset),
                self.base,
                offset,
            ));
        }
        let rel = offset - self.base;
        if rel >= self.data.len() as u64 {
            return Ok(0);
        }
        let avail = &self.data[rel as usize..];
        let n = avail.len().min(dst.len());
        dst[..n].copy_from_slice(&avail[..n]);
        Ok(n)
    }
}

/// Apply Sony's symmetric `SR2SubIFD` stream cipher in place over full 32-bit words.
///
/// Seeds 127 bits via `key = key * 5^11 + 1 (mod 2^32)`, expands a 127-word MSB-first
/// `x^127 + x^63 + 1` LFSR pad, and XORs each 4-byte chunk starting at word 127 using the
/// 32-bit-decimated recurrence `pad[p] = pad[p - 127] ^ pad[p - 63]` in big-endian byte order.
fn decrypt_sr2_subifd_in_place(buf: &mut [u8], mut key: u32) {
    let mut pad = [0u32; 128];
    for slot in &mut pad[..4] {
        key = key.wrapping_mul(SR2_LCG_MUL).wrapping_add(1);
        *slot = key;
    }
    pad[3] = (pad[3] << 1) | ((pad[0] ^ pad[2]) >> 31);
    for p in 4..127 {
        pad[p] = ((pad[p - 4] ^ pad[p - 2]) << 1) | ((pad[p - 3] ^ pad[p - 1]) >> 31);
    }
    let mut p = 127usize;
    let (words, _) = buf.as_chunks_mut::<4>();
    for chunk in words {
        let w = pad[(p + 1) & 127] ^ pad[(p + 65) & 127];
        pad[p & 127] = w;
        p = p.wrapping_add(1);
        *chunk = (u32::from_be_bytes(*chunk) ^ w).to_be_bytes();
    }
}

#[derive(Clone, Copy)]
struct Sr2SubIfdSpec {
    offset: u64,
    length: u64,
    key: Option<u32>,
}

#[derive(Default)]
struct SonyExtraMeta {
    sony_raw_file_type: Option<u64>,
    tone_knees: Option<[u16; 4]>,
    black_level: Option<[f32; 4]>,
    white_level: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    color_matrix_1: Option<[[f32; 3]; 3]>,
    display_curve: Option<Vec<u16>>,
    has_creative_look: bool,
    active_area: Option<[u32; 4]>,
    dng_crop: Option<PartialCrop>,
    sony_crop: Option<[u32; 4]>,
}

impl SonyExtraMeta {
    fn merge_from_ifd<S: ByteSource + ?Sized>(
        &mut self,
        ctx: &TiffReaderCtx<'_, S>,
        ifd: &ParsedIfd,
        pattern: CfaPattern,
    ) -> ImgResult<()> {
        if self.sony_raw_file_type.is_none() {
            self.sony_raw_file_type = ctx.optional_tag_u64(ifd, TAG_SONY_RAW_FILE_TYPE)?;
        }
        if self.tone_knees.is_none() {
            self.tone_knees = read_sony_tone_curve_ifd(ctx, ifd)?;
        }
        if self.black_level.is_none() {
            self.black_level = ctx.read_optional_quad_f32(ifd, ifd, TAG_SONY_BLACK_LEVEL)?;
        }
        if self.white_level.is_none() {
            self.white_level = read_sony_white_level_ifd(ctx, ifd, pattern)?;
        }
        if self.as_shot_neutral.is_none() {
            self.as_shot_neutral = read_sony_wb_ifd(ctx, ifd)?;
        }
        if self.color_matrix_1.is_none() {
            self.color_matrix_1 = read_sony_color_matrix_ifd(ctx, ifd)?;
        }
        if self.display_curve.is_none() {
            self.display_curve = read_sony_display_curve_ifd(ctx, ifd)?;
        }
        if ifd.raw_tags.contains_key(&TAG_SONY_COLOR_MODE)
            || ifd.raw_tags.contains_key(&TAG_SONY_SR2_DATA_IFD)
            || self.display_curve.is_some()
        {
            self.has_creative_look = true;
        }
        if self.active_area.is_none() {
            self.active_area = read_active_area_ifd(ctx, ifd, "Sony ARW")?;
        }
        if self.dng_crop.is_none() {
            self.dng_crop = read_partial_crop_ifd(ctx, ifd, "Sony ARW")?;
        }
        if self.sony_crop.is_none() {
            self.sony_crop = read_crop_pair_ifd(
                ctx,
                ifd,
                TAG_SONY_CROP_TOP_LEFT,
                TAG_SONY_CROP_SIZE,
                "SonyCrop",
            )?;
        }
        Ok(())
    }

    fn merge_fallback(&mut self, other: Self) {
        self.sony_raw_file_type = self.sony_raw_file_type.or(other.sony_raw_file_type);
        self.tone_knees = self.tone_knees.or(other.tone_knees);
        self.black_level = self.black_level.or(other.black_level);
        self.white_level = self.white_level.or(other.white_level);
        self.as_shot_neutral = self.as_shot_neutral.or(other.as_shot_neutral);
        self.color_matrix_1 = self.color_matrix_1.or(other.color_matrix_1);
        self.display_curve = self.display_curve.take().or(other.display_curve);
        self.has_creative_look |= other.has_creative_look;
        self.active_area = self.active_area.or(other.active_area);
        self.dng_crop = self.dng_crop.or(other.dng_crop);
        self.sony_crop = self.sony_crop.or(other.sony_crop);
    }
}

fn read_single_u64_tag<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    tag: &RawTagEntry,
    label: &str,
) -> ImgResult<u64> {
    if tag.count != 1 {
        return Err(ImgError::malformed_bounds(label, None, 1, tag.count));
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    vals.first()
        .copied()
        .ok_or_else(|| ImgError::malformed_bounds(label, None, 1, 0))
}

fn read_sr2_spec<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<Sr2SubIfdSpec>> {
    let off_tag = ifd.raw_tags.get(&TAG_SONY_SR2_SUBIFD_OFFSET);
    let len_tag = ifd.raw_tags.get(&TAG_SONY_SR2_SUBIFD_LENGTH);
    let key_tag = ifd.raw_tags.get(&TAG_SONY_SR2_SUBIFD_KEY);

    let key = if let Some(kt) = key_tag {
        if !matches!(
            kt.field_type,
            TYPE_LONG | TYPE_SLONG | TYPE_BYTE | TYPE_UNDEFINED
        ) {
            return Err(ImgError::malformed(
                format!(
                    "Sony SR2SubIFDKey (0x7221) has unexpected TIFF field type {}",
                    kt.field_type
                ),
                None,
            ));
        }
        if kt.payload_bytes != 4 {
            return Err(ImgError::malformed_bounds(
                "Sony SR2SubIFDKey (0x7221) must be exactly 4 bytes",
                None,
                4,
                kt.payload_bytes,
            ));
        }
        let raw = ctx.read_tag_bytes(kt)?;
        Some(read_u32_from(&raw, ctx.big_endian))
    } else {
        None
    };

    match (off_tag, len_tag) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(ImgError::malformed(
            "Sony SR2SubIFD requires both offset (0x7200) and length (0x7201)",
            None,
        )),
        (Some(ot), Some(lt)) => {
            let offset = read_single_u64_tag(
                ctx,
                ot,
                "Sony SR2SubIFDOffset (0x7200) must contain 1 entry",
            )?;
            let length = read_single_u64_tag(
                ctx,
                lt,
                "Sony SR2SubIFDLength (0x7201) must contain 1 entry",
            )?;
            if offset == 0 && length == 0 {
                return Ok(None);
            }
            Ok(Some(Sr2SubIfdSpec {
                offset,
                length,
                key,
            }))
        }
    }
}

fn read_sr2_private_ifds<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<Vec<ParsedIfd>> {
    let Some(tag) = walk.ifd0().raw_tags.get(&TAG_SONY_SR2_PRIVATE).cloned() else {
        return Ok(Vec::new());
    };
    let start = if matches!(tag.field_type, TYPE_LONG | TYPE_IFD) && tag.count == 1 {
        read_single_u64_tag(ctx, &tag, "Sony SR2Private (0xC634) must contain 1 entry")?
    } else if matches!(tag.field_type, TYPE_BYTE | TYPE_UNDEFINED) && tag.count == 4 {
        // Real Sony Alpha ARW files encode 0xC634 (SR2Private) as a 4-byte BYTE/UNDEFINED
        // inline TIFF-endian file offset pointing to the SR2Private IFD.
        let bytes = ctx.read_tag_bytes(&tag)?;
        u64::from(read_u32_from(&bytes, ctx.big_endian))
    } else {
        return Ok(Vec::new());
    };
    if start == 0 {
        return Ok(Vec::new());
    }
    if start < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "Sony SR2Private IFD offset overlaps TIFF header",
            Some(start),
            ctx.header_bytes,
            start,
        ));
    }
    ctx.budget.check_depth(1)?;
    walk.guard.enter(start)?;
    let res = (|| -> ImgResult<Vec<ParsedIfd>> {
        let mut out = Vec::new();
        let mut cur = start;
        let mut count = 0u32;
        while cur != 0 {
            count = count.saturating_add(1);
            if count > MAX_SONY_META_IFD_CHAIN {
                return Err(ImgError::malformed_bounds(
                    "Sony SR2Private IFD chain exceeds maximum length",
                    Some(cur),
                    u64::from(MAX_SONY_META_IFD_CHAIN),
                    u64::from(count),
                ));
            }
            if count > 1 {
                walk.guard.visit_offset(cur)?;
            }
            let parsed = ctx.read_ifd(cur, &mut walk.total_entries, &mut walk.metadata_bytes)?;
            cur = parsed.next_ifd;
            out.push(parsed);
        }
        Ok(out)
    })();
    walk.guard.leave();
    res
}

fn parse_windowed_ifd_chain(
    wctx: &TiffReaderCtx<'_, dyn ByteSource + '_>,
    first_off: u64,
    walk: &mut TiffWalk,
    label: &str,
) -> ImgResult<Vec<ParsedIfd>> {
    let mut out = Vec::new();
    let mut local_meta = 0u64;
    let mut cur = first_off;
    let mut count = 0u32;
    while cur != 0 {
        count = count.saturating_add(1);
        if count > MAX_SONY_META_IFD_CHAIN {
            return Err(ImgError::malformed_bounds(
                format!("{label} IFD chain exceeds maximum length"),
                Some(cur),
                u64::from(MAX_SONY_META_IFD_CHAIN),
                u64::from(count),
            ));
        }
        if count > 1 {
            walk.guard.visit_offset(cur)?;
        }
        let parsed = wctx.read_ifd(cur, &mut walk.total_entries, &mut local_meta)?;
        // Real Sony SR2SubIFDs omit the 4-byte trailing `next_ifd` pointer and pack the
        // first out-of-line tag payload immediately at `cur + 2 + 12 * entry_count`
        // (e.g. `0x7310` `[512, 512]` reading as `0x0200_0200`). Stop cleanly when an
        // out-of-line payload overlaps that trailer slot, while still chasing and
        // cycle-checking genuine `next_ifd` pointers.
        let trailer_off = cur
            .saturating_add(2)
            .saturating_add((parsed.raw_tags.len() as u64).saturating_mul(12));
        let trailer_end = trailer_off.saturating_add(4);
        let payload_at_trailer = parsed.raw_tags.values().any(|t| {
            t.out_of_line_offset != 0
                && t.out_of_line_offset < trailer_end
                && t.out_of_line_offset.saturating_add(t.payload_bytes) > trailer_off
        });
        cur = if payload_at_trailer {
            0
        } else {
            parsed.next_ifd
        };
        out.push(parsed);
    }
    Ok(out)
}

fn read_sony_makernote<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    exif_ifd: &ParsedIfd,
    walk: &mut TiffWalk,
    pattern: CfaPattern,
) -> ImgResult<(SonyExtraMeta, Option<Sr2SubIfdSpec>)> {
    let Some(mn_tag) = exif_ifd.raw_tags.get(&TAG_MAKER_NOTE) else {
        return Ok((SonyExtraMeta::default(), None));
    };
    if mn_tag.payload_bytes <= 4 {
        return Ok((SonyExtraMeta::default(), None));
    }
    ctx.budget.check_metadata_bytes(mn_tag.payload_bytes)?;
    let mn_bytes = ctx.read_tag_bytes(mn_tag)?;
    if !(mn_bytes.starts_with(SONY_MN_DSC) || mn_bytes.starts_with(SONY_MN_CAM)) {
        return Ok((SonyExtraMeta::default(), None));
    }
    let mn_off = mn_tag.out_of_line_offset;
    let mn_end = mn_off
        .checked_add(mn_bytes.len() as u64)
        .ok_or_else(|| ImgError::overflow("sony_makernote_end", Some(mn_off), None))?;
    let ifd_off = mn_off
        .checked_add(SONY_MN_HEADER_LEN as u64)
        .ok_or_else(|| ImgError::overflow("sony_makernote_ifd", Some(mn_off), None))?;
    ctx.budget.check_depth(2)?;
    walk.guard.enter(ifd_off)?;
    let res = (|| -> ImgResult<(SonyExtraMeta, Option<Sr2SubIfdSpec>)> {
        let win = WindowSource {
            base: mn_off,
            data: &mn_bytes,
        };
        let wctx = TiffReaderCtx {
            source: &win as &dyn ByteSource,
            header_bytes: ifd_off,
            source_len: Some(mn_end),
            big_endian: ctx.big_endian,
            is_bigtiff: false,
            budget: ctx.budget,
        };
        let ifds = parse_windowed_ifd_chain(&wctx, ifd_off, walk, "Sony MakerNote")?;
        let mut meta = SonyExtraMeta::default();
        let mut spec = None;
        for ifd in &ifds {
            let found = read_sr2_spec(&wctx, ifd)?;
            spec = spec.or(found);
            meta.merge_from_ifd(&wctx, ifd, pattern)?;
        }
        Ok((meta, spec))
    })();
    walk.guard.leave();
    res
}

fn read_sr2_subifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    spec: Sr2SubIfdSpec,
    walk: &mut TiffWalk,
    pattern: CfaPattern,
) -> ImgResult<SonyExtraMeta> {
    if spec.offset < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "Sony SR2SubIFD offset overlaps TIFF header",
            Some(spec.offset),
            ctx.header_bytes,
            spec.offset,
        ));
    }
    if spec.length < MIN_CLASSIC_IFD_BYTES {
        return Err(ImgError::malformed_bounds(
            "Sony SR2SubIFD length smaller than minimum TIFF IFD",
            Some(spec.offset),
            MIN_CLASSIC_IFD_BYTES,
            spec.length,
        ));
    }
    let sr2_end = spec.offset.checked_add(spec.length).ok_or_else(|| {
        ImgError::overflow("sony_sr2_subifd_end", Some(spec.offset), Some(spec.length))
    })?;
    if let Some(total) = ctx.source_len
        && sr2_end > total
    {
        return Err(ImgError::malformed_bounds(
            "truncated Sony SR2SubIFD exceeds container bounds",
            Some(spec.offset),
            total,
            sr2_end,
        ));
    }
    ctx.budget.check_metadata_bytes(spec.length)?;
    ctx.budget.check_chunk_bytes(spec.length)?;
    ctx.budget.check_alloc_bytes(spec.length)?;
    walk.metadata_bytes = walk
        .metadata_bytes
        .checked_add(spec.length)
        .ok_or_else(|| {
            ImgError::overflow(
                "sony_sr2_metadata_bytes",
                Some(walk.metadata_bytes),
                Some(spec.length),
            )
        })?;
    ctx.budget.check_metadata_bytes(walk.metadata_bytes)?;
    ctx.budget.check_depth(2)?;
    walk.guard.enter(spec.offset)?;
    let res = (|| -> ImgResult<SonyExtraMeta> {
        let mut buf = read_chunk_bytes(ctx.source, spec.offset, spec.length, ctx.budget)?;
        if let Some(key) = spec.key {
            decrypt_sr2_subifd_in_place(&mut buf, key);
        }
        // Allow an inline-only SR2SubIFD that omits the trailing 4-byte `next_ifd`
        // pointer and ends cleanly at `2 + 12 * entry_count` (matching the
        // omitted-trailer convention handled in `parse_windowed_ifd_chain`).
        let entry_count = u64::from(read_u16_from(&buf[..2], ctx.big_endian));
        let omitted_trailer =
            entry_count > 0 && 2u64.saturating_add(entry_count.saturating_mul(12)) == spec.length;
        let win_end = if omitted_trailer {
            let padded_end = sr2_end
                .checked_add(4)
                .ok_or_else(|| ImgError::overflow("sony_sr2_subifd_pad", Some(sr2_end), Some(4)))?;
            ctx.budget
                .check_alloc_bytes(spec.length.saturating_add(4))?;
            buf.extend_from_slice(&[0u8; 4]);
            padded_end
        } else {
            sr2_end
        };
        let win = WindowSource {
            base: spec.offset,
            data: &buf,
        };
        let wctx = TiffReaderCtx {
            source: &win as &dyn ByteSource,
            header_bytes: spec.offset,
            source_len: Some(win_end),
            big_endian: ctx.big_endian,
            is_bigtiff: false,
            budget: ctx.budget,
        };
        let ifds = parse_windowed_ifd_chain(&wctx, spec.offset, walk, "Sony SR2SubIFD")?;
        if omitted_trailer
            && ifds
                .iter()
                .flat_map(|ifd| ifd.raw_tags.values())
                .any(|t| t.payload_bytes > 4)
        {
            return Err(ImgError::malformed_bounds(
                "truncated Sony SR2SubIFD out-of-line tag exceeds window",
                Some(spec.offset),
                spec.length,
                spec.length.saturating_add(4),
            ));
        }
        let mut meta = SonyExtraMeta::default();
        for ifd in &ifds {
            if ifd.raw_tags.contains_key(&TAG_SONY_SR2_SUBIFD_OFFSET) {
                return Err(ImgError::malformed(
                    "nested Sony SR2SubIFD (0x7200) is not permitted",
                    Some(spec.offset),
                ));
            }
            meta.merge_from_ifd(&wctx, ifd, pattern)?;
        }
        Ok(meta)
    })();
    walk.guard.leave();
    res
}

fn read_sony_extended_meta<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
    raw_idx: usize,
    pattern: CfaPattern,
) -> ImgResult<SonyExtraMeta> {
    let mut sr2_spec = None;
    let mut priv_meta = SonyExtraMeta::default();
    for ifd in &read_sr2_private_ifds(ctx, walk)? {
        let found = read_sr2_spec(ctx, ifd)?;
        sr2_spec = sr2_spec.or(found);
        priv_meta.merge_from_ifd(ctx, ifd, pattern)?;
    }

    let mut exif_meta = SonyExtraMeta::default();
    let mut mn_meta = SonyExtraMeta::default();
    if let Some(exif_ifd) = read_exif_ifd(ctx, walk)? {
        let found = read_sr2_spec(ctx, &exif_ifd)?;
        sr2_spec = sr2_spec.or(found);
        exif_meta.merge_from_ifd(ctx, &exif_ifd, pattern)?;
        let (mm, ms) = read_sony_makernote(ctx, &exif_ifd, walk, pattern)?;
        sr2_spec = sr2_spec.or(ms);
        mn_meta = mm;
    }

    let raw_spec = read_sr2_spec(ctx, &walk.ifds[raw_idx].1)?;
    sr2_spec = sr2_spec.or(raw_spec);
    if raw_idx != 0 {
        let ifd0_spec = read_sr2_spec(ctx, walk.ifd0())?;
        sr2_spec = sr2_spec.or(ifd0_spec);
    }

    let mut out = match sr2_spec {
        Some(spec) => read_sr2_subifd(ctx, spec, walk, pattern)?,
        None => SonyExtraMeta::default(),
    };
    out.merge_fallback(priv_meta);
    out.merge_fallback(exif_meta);
    out.merge_fallback(mn_meta);
    Ok(out)
}

fn read_crop_pair_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    origin_tag: u16,
    size_tag: u16,
    label: &str,
) -> ImgResult<Option<[u32; 4]>> {
    match (ifd.raw_tags.get(&origin_tag), ifd.raw_tags.get(&size_tag)) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(ImgError::malformed(
            format!("Sony ARW {label} requires both origin and size tags"),
            None,
        )),
        (Some(ot), Some(st)) => {
            let [x, y] = read_u32_pair_tag(ctx, ot, "Sony ARW", label)?;
            let [w, h] = read_u32_pair_tag(ctx, st, "Sony ARW", label)?;
            Ok(Some([x, y, w, h]))
        }
    }
}

fn read_sony_tone_curve_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<[u16; 4]>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_SONY_TONE_CURVE) else {
        return Ok(None);
    };
    if tag.count != 4 {
        return Err(ImgError::malformed_bounds(
            "SonyToneCurve (0x7010) must contain 4 entries",
            None,
            4,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_u64_vec(tag)?;
    let knees = [vals[0], vals[1], vals[2], vals[3]];
    if knees == [0, 0, 0, 0] {
        return Ok(None);
    }
    // Sony `0x7010` stores 4 monotonic knees in the 14-bit domain (`0..=16384`, e.g.
    // `[8000, 10400, 12900, 14100]`); shift right by 2 into the 12-bit `0..=4096`
    // input domain evaluated by `eval_sony_tone_curve` (`x = val11 << 1`).
    if !(knees[0] <= knees[1] && knees[1] <= knees[2] && knees[2] <= knees[3] && knees[3] <= 16_384)
    {
        return Err(ImgError::malformed(
            format!("SonyToneCurve knees must be monotonic in 0..=16384, got {knees:?}"),
            None,
        ));
    }
    Ok(Some([
        (knees[0] >> 2) as u16,
        (knees[1] >> 2) as u16,
        (knees[2] >> 2) as u16,
        (knees[3] >> 2) as u16,
    ]))
}

fn eval_sony_tone_curve(val11: u16, knees: [u16; 4], mask: u16) -> u16 {
    let x = u32::from(val11) << 1; // 0..=4094
    let bounds = [
        0u32,
        u32::from(knees[0]),
        u32::from(knees[1]),
        u32::from(knees[2]),
        u32::from(knees[3]),
        4096u32,
    ];
    let mut y = 0u32;
    for seg in 0..5usize {
        let lo = bounds[seg];
        let hi = bounds[seg + 1];
        if x <= lo {
            break;
        }
        let span = x.min(hi) - lo;
        y = y.saturating_add(span << seg);
    }
    y.min(u32::from(mask)) as u16
}

fn read_sony_white_level_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    pattern: CfaPattern,
) -> ImgResult<Option<[f32; 4]>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_SONY_WHITE_LEVEL) else {
        return Ok(None);
    };
    let vals = ctx.read_tag_f32_vec(tag)?;
    match vals.as_slice() {
        [a] => Ok(Some([*a; 4])),
        [r, g, b] => {
            let rgb = [*r, *g, *b];
            Ok(Some([
                rgb[bayer_channel_at(pattern, 0, 0)?.rgb_index()],
                rgb[bayer_channel_at(pattern, 1, 0)?.rgb_index()],
                rgb[bayer_channel_at(pattern, 0, 1)?.rgb_index()],
                rgb[bayer_channel_at(pattern, 1, 1)?.rgb_index()],
            ]))
        }
        [a, b, c, d, ..] => Ok(Some([*a, *b, *c, *d])),
        _ => Ok(None),
    }
}

fn read_i16_tag_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag_id: u16,
    expected: usize,
) -> ImgResult<Option<Vec<i16>>> {
    let Some(tag) = ifd.raw_tags.get(&tag_id) else {
        return Ok(None);
    };
    if !matches!(tag.field_type, TYPE_SHORT | TYPE_SSHORT) || tag.count < expected as u64 {
        return Ok(None);
    }
    let raw = ctx.read_tag_bytes(tag)?;
    let (pairs, _) = raw.as_chunks::<2>();
    if pairs.len() < expected {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(expected);
    for pair in &pairs[..expected] {
        out.push(read_u16_from(pair, ctx.big_endian) as i16);
    }
    Ok(Some(out))
}

fn read_sony_wb_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<[f32; 3]>> {
    let Some(vals) = read_i16_tag_ifd(ctx, ifd, TAG_SONY_WB_RGGB, 4)? else {
        return Ok(None);
    };
    if vals.iter().any(|&v| v <= 0) {
        return Ok(None);
    }
    let g = 0.5 * (f32::from(vals[1]) + f32::from(vals[2]));
    Ok(wb_rgb_gains_to_neutral(
        f32::from(vals[0]),
        g,
        f32::from(vals[3]),
    ))
}

fn read_sony_color_matrix_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<[[f32; 3]; 3]>> {
    let Some(vals) = read_i16_tag_ifd(ctx, ifd, TAG_SONY_COLOR_MATRIX, 9)? else {
        return Ok(None);
    };
    let s = |v: i16| f32::from(v) / 1024.0;
    Ok(Some([
        [s(vals[0]), s(vals[1]), s(vals[2])],
        [s(vals[3]), s(vals[4]), s(vals[5])],
        [s(vals[6]), s(vals[7]), s(vals[8])],
    ]))
}

/// Prefer Sony's calibrated `SR2SubIFD` `0x787F` white level (e.g. `15360`)
/// when the standard SubIFD `50717` tag only records the nominal full-scale
/// bit-depth ceiling (e.g. `16383`) and every `0x787F` lane is valid.
fn resolve_sony_white_level(
    common: Option<[f32; 4]>,
    sony: Option<[f32; 4]>,
    black: Option<[f32; 4]>,
    out_bps: u64,
) -> Option<[f32; 4]> {
    let (Some(cw), Some(sw)) = (common, sony) else {
        return common.or(sony);
    };
    let ceiling = ((1u32 << out_bps.min(16)) - 1) as f32;
    let blk = black.unwrap_or([0.0; 4]);
    let common_is_ceiling = cw.iter().all(|&v| v == ceiling);
    let sony_valid = sw
        .iter()
        .zip(blk)
        .all(|(&w, b)| w.is_finite() && b.is_finite() && w > b && w <= ceiling);
    if common_is_ceiling && sony_valid {
        Some(sw)
    } else {
        Some(cw)
    }
}

fn read_curve_axis_i64<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    tag: &RawTagEntry,
) -> ImgResult<Option<Vec<i64>>> {
    if !matches!(tag.field_type, TYPE_LONG | TYPE_SLONG)
        || !(2..=MAX_SONY_DISPLAY_CURVE_POINTS).contains(&tag.count)
    {
        return Ok(None);
    }
    ctx.budget.check_metadata_bytes(tag.payload_bytes)?;
    let raw = ctx.read_tag_bytes(tag)?;
    let (words, _) = raw.as_chunks::<4>();
    let expected = tag.count as usize;
    if words.len() < expected {
        return Ok(None);
    }
    let signed = tag.field_type == TYPE_SLONG;
    let mut out = Vec::with_capacity(expected);
    for w in &words[..expected] {
        let u = read_u32_from(w, ctx.big_endian);
        out.push(if signed {
            i64::from(u as i32)
        } else {
            i64::from(u)
        });
    }
    Ok(Some(out))
}

/// Extract Sony's `SR2SubIFD` `0x7805`/`0x7806` piecewise-linear display tone
/// curve (linear input scaled to `2^20`, sRGB-encoded output scaled to `y_max`)
/// and resample it into a uniform [`SONY_DISPLAY_CURVE_LUT_LEN`]-entry
/// linear-to-linear `0..=65535` LUT over `[0.0, 1.0]`.
///
/// Unrecognized, mismatched, or non-monotonic vendor curves are ignored
/// (`Ok(None)`) rather than failing RAW decode.
fn read_sony_display_curve_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<Vec<u16>>> {
    let (Some(x_tag), Some(y_tag)) = (
        ifd.raw_tags.get(&TAG_SONY_DISPLAY_CURVE_X),
        ifd.raw_tags.get(&TAG_SONY_DISPLAY_CURVE_Y),
    ) else {
        return Ok(None);
    };
    if x_tag.count != y_tag.count {
        return Ok(None);
    }
    let (Some(xs), Some(ys)) = (
        read_curve_axis_i64(ctx, x_tag)?,
        read_curve_axis_i64(ctx, y_tag)?,
    ) else {
        return Ok(None);
    };
    let (Some(&x_last), Some(&y_max)) = (xs.last(), ys.last()) else {
        return Ok(None);
    };
    if xs[0] != 0
        || x_last < SONY_DISPLAY_CURVE_X_UNIT
        || ys[0] < 0
        || y_max <= 0
        || !xs.windows(2).all(|w| w[0] < w[1])
        || !ys.windows(2).all(|w| w[0] <= w[1])
    {
        return Ok(None);
    }

    const STEPS: usize = SONY_DISPLAY_CURVE_LUT_LEN - 1;
    const X_STEP: i64 = SONY_DISPLAY_CURVE_X_UNIT / (STEPS as i64);
    let y_max_f = y_max as f64;
    let mut lut = Vec::with_capacity(SONY_DISPLAY_CURVE_LUT_LEN);
    let mut seg = 0usize;
    let mut y_at_unit = 0.0f64;
    for i in 0..=STEPS {
        let xv = (i as i64) * X_STEP;
        while seg + 2 < xs.len() && xs[seg + 1] < xv {
            seg += 1;
        }
        let x0 = xs[seg];
        let x1 = xs[seg + 1];
        let y0 = ys[seg] as f64;
        let y1 = ys[seg + 1] as f64;
        let t = ((xv - x0) as f64) / ((x1 - x0) as f64);
        let y_interp = y0 + (y1 - y0) * t;
        if i == STEPS {
            y_at_unit = y_interp;
        }
        let y_srgb = (y_interp / y_max_f).clamp(0.0, 1.0) as f32;
        let y_lin = srgb_to_linear_channel(y_srgb).clamp(0.0, 1.0);
        lut.push((y_lin * 65_535.0).round() as u16);
    }
    if y_at_unit < 0.5 * y_max_f {
        return Ok(None);
    }
    Ok(Some(lut))
}

struct Arw2Map {
    shift_up: u8,
    mask: u16,
    #[cfg(feature = "simd")]
    tone_knees: Option<[u16; 4]>,
    #[cfg(feature = "simd")]
    is_curve: bool,
    lut: Option<Box<[u16; 2048]>>,
}

impl Arw2Map {
    fn new(
        bits: u8,
        mask: u16,
        curve: Option<&[u16]>,
        tone_knees: Option<[u16; 4]>,
        need_tone_lut: bool,
    ) -> Self {
        // When an explicit LinearizationTable (50712) is present, keep 11-bit indices
        // unshifted so the table is indexed directly (matching `apply_curve`).
        if let Some(c) = curve {
            if c.is_empty() {
                return Self {
                    shift_up: 0,
                    mask: 0x7FF,
                    #[cfg(feature = "simd")]
                    tone_knees: None,
                    #[cfg(feature = "simd")]
                    is_curve: false,
                    lut: None,
                };
            }
            let last = c.len() - 1;
            let mut table = Box::new([0u16; 2048]);
            for (i, slot) in table.iter_mut().enumerate() {
                *slot = c[i.min(last)] & mask;
            }
            return Self {
                shift_up: 0,
                mask,
                #[cfg(feature = "simd")]
                tone_knees: None,
                #[cfg(feature = "simd")]
                is_curve: true,
                lut: Some(table),
            };
        }
        let shift_up = bits.saturating_sub(11);
        let arw_mask = u16::MAX >> (16 - (11 + shift_up));
        let lut = if let Some(knees) = tone_knees
            && need_tone_lut
        {
            let mut table = Box::new([0u16; 2048]);
            for (i, slot) in table.iter_mut().enumerate() {
                *slot = eval_sony_tone_curve(i as u16, knees, arw_mask);
            }
            Some(table)
        } else {
            None
        };
        Self {
            shift_up,
            mask: arw_mask,
            #[cfg(feature = "simd")]
            tone_knees,
            #[cfg(feature = "simd")]
            is_curve: false,
            lut,
        }
    }
}

#[inline]
fn parse_arw2_header(block: &[u8; 16], blk_off: u64) -> ImgResult<(u16, u16, usize, usize, u32)> {
    let hdr = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    let max_v = (hdr & 0x7FF) as u16;
    let min_v = ((hdr >> 11) & 0x7FF) as u16;
    let imax = ((hdr >> 22) & 0x0F) as usize;
    let imin = ((hdr >> 26) & 0x0F) as usize;
    if max_v < min_v {
        return Err(ImgError::malformed(
            format!("Sony ARW2 block has max ({max_v}) < min ({min_v})"),
            Some(blk_off),
        ));
    }
    if imax == imin && max_v != min_v {
        return Err(ImgError::malformed(
            format!(
                "Sony ARW2 block has colliding imax == imin ({imax}) with max ({max_v}) != min ({min_v})"
            ),
            Some(blk_off),
        ));
    }
    let span = max_v - min_v;
    let sh = 16 - (span >> 7).leading_zeros();
    Ok((max_v, min_v, imax, imin, sh))
}

#[inline]
fn extract_arw2_deltas_swar(block: &[u8; 16]) -> [u16; 14] {
    let lo = u64::from_le_bytes([
        block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
    ]);
    let mid = u64::from_le_bytes([
        block[4], block[5], block[6], block[7], block[8], block[9], block[10], block[11],
    ]);
    let hi = u64::from_le_bytes([
        block[8], block[9], block[10], block[11], block[12], block[13], block[14], block[15],
    ]);
    [
        ((lo >> 30) & 0x7F) as u16,
        ((lo >> 37) & 0x7F) as u16,
        ((lo >> 44) & 0x7F) as u16,
        ((lo >> 51) & 0x7F) as u16,
        ((mid >> 26) & 0x7F) as u16,
        ((hi >> 1) & 0x7F) as u16,
        ((hi >> 8) & 0x7F) as u16,
        ((hi >> 15) & 0x7F) as u16,
        ((hi >> 22) & 0x7F) as u16,
        ((hi >> 29) & 0x7F) as u16,
        ((hi >> 36) & 0x7F) as u16,
        ((hi >> 43) & 0x7F) as u16,
        ((hi >> 50) & 0x7F) as u16,
        ((hi >> 57) & 0x7F) as u16,
    ]
}

#[inline]
fn decode_arw2_block_swar<F: Fn(u16) -> u16>(
    block: &[u8; 16],
    hdr: (u16, u16, usize, usize, u32),
    parity: usize,
    out: &mut [u16; 32],
    map_fn: &F,
) {
    #[cfg(not(target_arch = "wasm32"))]
    decode_arw2_block_swar_impl(block, hdr, parity, out, map_fn);
    #[cfg(target_arch = "wasm32")]
    decode_arw2_block_swar_impl::<dyn Fn(u16) -> u16>(block, hdr, parity, out, map_fn);
}

#[cfg_attr(not(target_arch = "wasm32"), inline)]
fn decode_arw2_block_swar_impl<F: Fn(u16) -> u16 + ?Sized>(
    block: &[u8; 16],
    hdr: (u16, u16, usize, usize, u32),
    parity: usize,
    out: &mut [u16; 32],
    map_fn: &F,
) {
    let (max_v, min_v, imax, imin, sh) = hdr;
    if imax == imin {
        let fill = map_fn(min_v);
        for i in 0..16usize {
            out[i * 2 + parity] = fill;
        }
        return;
    }
    let d = extract_arw2_deltas_swar(block);
    let (i0, v0, i1, v1) = if imax < imin {
        (imax, max_v, imin, min_v)
    } else {
        (imin, min_v, imax, max_v)
    };
    for (i, &dv) in d[..i0].iter().enumerate() {
        out[i * 2 + parity] = map_fn(((dv << sh) + min_v).min(0x7FF));
    }
    out[i0 * 2 + parity] = map_fn(v0);
    for (k, &dv) in d[i0..i1 - 1].iter().enumerate() {
        out[(i0 + 1 + k) * 2 + parity] = map_fn(((dv << sh) + min_v).min(0x7FF));
    }
    out[i1 * 2 + parity] = map_fn(v1);
    for (k, &dv) in d[i1 - 1..14].iter().enumerate() {
        out[(i1 + 1 + k) * 2 + parity] = map_fn(((dv << sh) + min_v).min(0x7FF));
    }
}

#[inline]
fn decode_arw2_groups_swar_with<F: Fn(u16) -> u16>(
    src: &[u8],
    base_offset: u64,
    out: &mut [u16],
    map_fn: F,
) -> ImgResult<()> {
    let (src32, _) = src.as_chunks::<32>();
    let (dst32, _) = out.as_chunks_mut::<32>();
    for (g_idx, (group, dst)) in src32.iter().zip(dst32.iter_mut()).enumerate() {
        let g_off = base_offset.saturating_add((g_idx * 32) as u64);
        let (blocks, _) = group.as_chunks::<16>();
        let h0 = parse_arw2_header(&blocks[0], g_off)?;
        let h1 = parse_arw2_header(&blocks[1], g_off.saturating_add(16))?;
        decode_arw2_block_swar(&blocks[0], h0, 0, dst, &map_fn);
        decode_arw2_block_swar(&blocks[1], h1, 1, dst, &map_fn);
    }
    Ok(())
}

#[cfg(feature = "simd")]
#[inline]
fn apply_lut_2048(samples: &mut [u16], lut: &[u16; 2048]) {
    let (chunks, rem) = samples.as_chunks_mut::<8>();
    for c in chunks {
        c[0] = lut[usize::from(c[0] & 0x7FF)];
        c[1] = lut[usize::from(c[1] & 0x7FF)];
        c[2] = lut[usize::from(c[2] & 0x7FF)];
        c[3] = lut[usize::from(c[3] & 0x7FF)];
        c[4] = lut[usize::from(c[4] & 0x7FF)];
        c[5] = lut[usize::from(c[5] & 0x7FF)];
        c[6] = lut[usize::from(c[6] & 0x7FF)];
        c[7] = lut[usize::from(c[7] & 0x7FF)];
    }
    for s in rem {
        *s = lut[usize::from(*s & 0x7FF)];
    }
}

fn decode_arw2_groups(
    src: &[u8],
    base_offset: u64,
    map: &Arw2Map,
    simd_enabled: bool,
    out: &mut [u16],
) -> ImgResult<()> {
    #[cfg(feature = "simd")]
    if simd_enabled {
        let (sh_up, knees) = if map.is_curve {
            (0u8, None)
        } else {
            (map.shift_up, map.tone_knees)
        };
        if let Err(bad_off) = libimg_simd::arw2_unpack_row_u16(src, out, sh_up, knees) {
            let mut blk = [0u8; 16];
            blk.copy_from_slice(&src[bad_off..bad_off + 16]);
            parse_arw2_header(&blk, base_offset.saturating_add(bad_off as u64))?;
            return Err(ImgError::malformed(
                "invalid Sony ARW2 block header",
                Some(base_offset.saturating_add(bad_off as u64)),
            ));
        }
        if map.is_curve
            && let Some(lut) = &map.lut
        {
            apply_lut_2048(out, lut);
        }
        return Ok(());
    }
    let _ = simd_enabled;
    if let Some(lut) = &map.lut {
        let table: &[u16; 2048] = lut;
        decode_arw2_groups_swar_with(src, base_offset, out, |v| table[usize::from(v & 0x7FF)])
    } else {
        let sh = map.shift_up;
        let mask = map.mask;
        decode_arw2_groups_swar_with(src, base_offset, out, |v| (v << sh) & mask)
    }
}

#[derive(Clone, Copy)]
struct Arw2SpanSpec<'a> {
    full_w: usize,
    roi: Region,
    map: &'a Arw2Map,
    simd_enabled: bool,
}

fn decode_arw2_span(
    buf: &[u8],
    strip_off: u64,
    sp: StripSpan,
    spec: Arw2SpanSpec<'_>,
    dst: &mut [u16],
) -> ImgResult<()> {
    let Arw2SpanSpec {
        full_w,
        roi,
        map,
        simd_enabled,
    } = spec;
    let skip_rows = (sp.iy0 - sp.strip_y0) as usize;
    let take_rows = (sp.iy1 - sp.iy0) as usize;
    let rx = roi.x as usize;
    let rw = roi.w as usize;
    if rx == 0 && rw == full_w {
        let start = skip_rows * full_w;
        let len = take_rows * full_w;
        return decode_arw2_groups(
            &buf[start..start + len],
            strip_off.saturating_add(start as u64),
            map,
            simd_enabled,
            dst,
        );
    }
    let rx_end = rx + rw;
    let g0 = rx / 32;
    let g1 = (rx_end - 1) / 32;
    let full_g0 = rx.div_ceil(32);
    let full_g1 = rx_end / 32;
    let has_lead = g0 < full_g0;
    let has_tail = g1 >= full_g1 && !(has_lead && g1 == g0);
    let mut tmp = [0u16; 32];
    for dy in 0..take_rows {
        let row_start = (skip_rows + dy) * full_w;
        let dst_row = &mut dst[dy * rw..(dy + 1) * rw];
        if has_lead {
            let col0 = g0 * 32;
            let src_off = row_start + col0;
            decode_arw2_groups(
                &buf[src_off..src_off + 32],
                strip_off.saturating_add(src_off as u64),
                map,
                simd_enabled,
                &mut tmp,
            )?;
            let ix1 = (col0 + 32).min(rx_end);
            dst_row[..ix1 - rx].copy_from_slice(&tmp[rx - col0..ix1 - col0]);
        }
        if full_g0 < full_g1 {
            let c0 = full_g0 * 32;
            let c1 = full_g1 * 32;
            let src_off = row_start + c0;
            decode_arw2_groups(
                &buf[src_off..src_off + (c1 - c0)],
                strip_off.saturating_add(src_off as u64),
                map,
                simd_enabled,
                &mut dst_row[c0 - rx..c1 - rx],
            )?;
        }
        if has_tail {
            let col0 = g1 * 32;
            let src_off = row_start + col0;
            decode_arw2_groups(
                &buf[src_off..src_off + 32],
                strip_off.saturating_add(src_off as u64),
                map,
                simd_enabled,
                &mut tmp,
            )?;
            dst_row[col0 - rx..rw].copy_from_slice(&tmp[..rx_end - col0]);
        }
    }
    Ok(())
}

fn decode_arw2_strips_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    strips: &[StripChunk],
    roi: Region,
    map: &Arw2Map,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|s| s.rows), roi);
    let roi_payload = super::sum_byte_counts(spans.iter().map(|sp| strips[sp.idx].byte_count));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;
    let max_chunk = spans
        .iter()
        .map(|sp| strips[sp.idx].byte_count)
        .max()
        .unwrap_or(0);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_chunk))?;
    let px = alloc_px_count(out_bytes)?;
    let fw = full_w as usize;
    let rw = roi.w as usize;
    let simd = dctx.exec.simd_enabled;
    let span_spec = Arw2SpanSpec {
        full_w: fw,
        roi,
        map,
        simd_enabled: simd,
    };

    let strip_workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_chunk, dctx.budget)
    } else {
        1
    };
    if strip_workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
        let mut bands = split_row_bands(&mut out, rw, &heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + strip_workers).min(bands.len());
            let batch = &spans[base..end];
            run(&mut bands[base..end], &|i, band| {
                let sp = batch[i];
                let s = strips[sp.idx];
                let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
                decode_arw2_span(&buf, s.offset, sp, span_spec, band)
            })?;
            base = end;
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for sp in spans {
        let s = strips[sp.idx];
        let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
        if out.is_empty() {
            out = vec![0u16; px];
        }
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        let take_rows = (sp.iy1 - sp.iy0) as usize;
        let row_workers = dctx
            .exec
            .max_workers
            .min(take_rows / ARW2_MIN_ROWS_PER_PARALLEL_BAND);
        if row_workers > 1
            && roi.x == 0
            && rw == fw
            && let Some(run) = dctx.exec.executor
        {
            let rows_per = take_rows.div_ceil(row_workers);
            let mut starts = Vec::with_capacity(row_workers);
            let mut heights = Vec::with_capacity(row_workers);
            let mut r = 0usize;
            while r < take_rows {
                let h = (take_rows - r).min(rows_per);
                starts.push(r);
                heights.push(h as u32);
                r += h;
            }
            let skip_rows = (sp.iy0 - sp.strip_y0) as usize;
            let mut bands = split_row_bands(&mut out[d0..d1], fw, &heights);
            run(&mut bands, &|i, band| {
                let start = (skip_rows + starts[i]) * fw;
                let len = band.len();
                decode_arw2_groups(
                    &buf[start..start + len],
                    s.offset.saturating_add(start as u64),
                    map,
                    simd,
                    band,
                )
            })?;
        } else {
            decode_arw2_span(&buf, s.offset, sp, span_spec, &mut out[d0..d1])?;
        }
    }
    Ok(out)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: ArwPlan,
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

/// Decode a spatial ROI `(x, y, width, height)` from a Sony ARW / SR2 container,
/// fetching and decoding only intersecting tiles (or strips) and shifting the Bayer
/// CFA pattern phase on odd ROI origins.
pub(super) fn decode_roi(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &ArwPlan,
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
    plan: &ArwPlan,
    rect: (u32, u32, u32, u32),
    already_read: u64,
    budget: &ResourceBudget,
    exec: RawExec<'_>,
) -> ImgResult<RawMosaicBuffer> {
    let roi = Region::from_rect(rect)?;
    let bits = meta.bit_depth.bits();
    let mask = u16::MAX >> (16 - bits);
    let dctx = DecodeCtx {
        source,
        budget,
        already_read,
        mask,
        exec,
    };
    let mut curve_applied = false;
    let mut min_ws = None;
    let (mut samples, seek_tier, tile_grid) = match &plan.encoding {
        ArwEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
            None,
        ),
        ArwEncoding::PackedTiles { grid, tiles } => {
            let (out, scratch) = decode_tiles_region(dctx, *grid, &TileSlice::Packed(tiles), roi)?;
            min_ws = Some(scratch);
            (out, SeekTier::TierATile2D, Some((grid.cols, grid.rows)))
        }
        ArwEncoding::LjpegStrips(strips) => (
            decode_ljpeg_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierCSequential,
            None,
        ),
        ArwEncoding::LjpegTiles { grid, tiles } => {
            let (out, scratch) =
                decode_tiles_region(dctx, *grid, &TileSlice::LjpegBayerQuad(tiles), roi)?;
            min_ws = Some(scratch);
            (out, SeekTier::TierATile2D, Some((grid.cols, grid.rows)))
        }
        ArwEncoding::Arw2(strips) => {
            let need_tone_lut = !(cfg!(feature = "simd") && exec.simd_enabled);
            let map = Arw2Map::new(
                bits,
                mask,
                plan.curve.as_deref(),
                plan.tone_knees,
                need_tone_lut,
            );
            curve_applied = true;
            (
                decode_arw2_strips_region(dctx, meta.width, strips, roi, &map)?,
                SeekTier::TierBStrip1D,
                None,
            )
        }
    };
    if !curve_applied && let Some(curve) = &plan.curve {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_arw2_oracle(
        src: &[u8],
        shift_up: u8,
        tone_knees: Option<[u16; 4]>,
        out: &mut [u16],
    ) -> ImgResult<()> {
        let mask = u16::MAX >> (16 - (11 + shift_up));
        let (groups, _) = src.as_chunks::<32>();
        for (g_idx, group) in groups.iter().enumerate() {
            let col_base = g_idx * 32;
            let (blocks, _) = group.as_chunks::<16>();
            for (parity, block) in blocks.iter().enumerate() {
                let blk_off = (col_base + parity * 16) as u64;
                let bits = u128::from_le_bytes(*block);
                let max_v = (bits & 0x7FF) as u16;
                let min_v = ((bits >> 11) & 0x7FF) as u16;
                let imax = ((bits >> 22) & 0x0F) as usize;
                let imin = ((bits >> 26) & 0x0F) as usize;
                if max_v < min_v || (imax == imin && max_v != min_v) {
                    return Err(ImgError::malformed("bad block", Some(blk_off)));
                }
                let span = max_v - min_v;
                let mut sh = 0u8;
                while sh < 4 && (0x80u16 << sh) <= span {
                    sh += 1;
                }
                let mut bit_pos = 30u32;
                for i in 0..16usize {
                    let val11 = if i == imax {
                        max_v
                    } else if i == imin || imax == imin {
                        min_v
                    } else {
                        let delta = ((bits >> bit_pos) & 0x7F) as u16;
                        bit_pos += 7;
                        (delta << sh).saturating_add(min_v).min(0x7FF)
                    };
                    out[col_base + i * 2 + parity] = if let Some(knees) = tone_knees {
                        eval_sony_tone_curve(val11, knees, mask)
                    } else {
                        (val11 << shift_up) & mask
                    };
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sr2_cipher_matches_lfsr_recurrence_and_is_involutive() {
        for seed in [0u32, 1, 0x1234_5678, 0x5A17_C3E9, u32::MAX] {
            let mut key = seed;
            let mut ext = vec![0u32; 300];
            for slot in &mut ext[..4] {
                key = key.wrapping_mul(SR2_LCG_MUL).wrapping_add(1);
                *slot = key;
            }
            ext[3] = (ext[3] << 1) | ((ext[0] ^ ext[2]) >> 31);
            for p in 4..300 {
                ext[p] = ((ext[p - 4] ^ ext[p - 2]) << 1) | ((ext[p - 3] ^ ext[p - 1]) >> 31);
            }
            // 173 words (> 128 to exercise ring wrap) plus 3 untouched trailing bytes.
            let mut ks = vec![0u8; 173 * 4 + 3];
            ks[173 * 4..].copy_from_slice(&[0xAA, 0xBB, 0xCC]);
            decrypt_sr2_subifd_in_place(&mut ks, seed);
            for (i, &w) in ext[127..300].iter().enumerate() {
                assert_eq!(&ks[i * 4..(i + 1) * 4], &w.to_be_bytes());
            }
            assert_eq!(&ks[173 * 4..], &[0xAA, 0xBB, 0xCC]);
            decrypt_sr2_subifd_in_place(&mut ks, seed);
            assert!(ks[..173 * 4].iter().all(|&b| b == 0));
            assert_eq!(&ks[173 * 4..], &[0xAA, 0xBB, 0xCC]);
        }
    }

    #[test]
    fn arw2_swar_and_simd_match_scalar_oracle_exhaustively() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let spans = [0u16, 127, 128, 255, 256, 511, 512, 1023, 1024, 2047];
        let mut src = Vec::new();
        for (si, &span) in spans.iter().enumerate() {
            for imax in 0..16u8 {
                for imin in 0..16u8 {
                    let (min_v, max_v) = if imax == imin {
                        let v = ((si * 211 + usize::from(imax) * 19) % 2048) as u16;
                        (v, v)
                    } else {
                        let room = 2047 - span;
                        let lo = if (imax + imin) & 1 == 0 {
                            room
                        } else {
                            (next_u64() as u16) % (room + 1)
                        };
                        (lo, lo + span)
                    };
                    let mut bits = u128::from(max_v)
                        | (u128::from(min_v) << 11)
                        | (u128::from(imax) << 22)
                        | (u128::from(imin) << 26);
                    for k in 0..14 {
                        let d = if k == 0 {
                            127
                        } else {
                            (next_u64() & 0x7F) as u8
                        };
                        bits |= u128::from(d) << (30 + k * 7);
                    }
                    src.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let n = src.len();
        let short_curve: Vec<u16> = (0..500u16).map(|i| (i * 37) ^ 0x55).collect();
        let full_curve: Vec<u16> = (0..2048u16).map(|i| (i * 7 + 13) & 0x7FFF).collect();
        for bits in [11u8, 12, 14] {
            let mask = u16::MAX >> (16 - bits);
            for knees in [None, Some([512, 1024, 2048, 3072]), Some([0, 1, 2, 4096])] {
                let mut exp = vec![0u16; n];
                scalar_arw2_oracle(&src, bits - 11, knees, &mut exp).unwrap();
                for simd in [false, true] {
                    let map =
                        Arw2Map::new(bits, mask, None, knees, !(cfg!(feature = "simd") && simd));
                    let mut got = vec![0u16; n];
                    decode_arw2_groups(&src, 0, &map, simd, &mut got).unwrap();
                    assert_eq!(got, exp, "bits={bits} knees={knees:?} simd={simd}");
                }
            }
            for curve in [&[][..], short_curve.as_slice(), full_curve.as_slice()] {
                let mut exp = vec![0u16; n];
                scalar_arw2_oracle(&src, 0, None, &mut exp).unwrap();
                apply_curve(&mut exp, curve, mask);
                for simd in [false, true] {
                    let map = Arw2Map::new(bits, mask, Some(curve), Some([10, 20, 30, 40]), true);
                    let mut got = vec![0u16; n];
                    decode_arw2_groups(&src, 0, &map, simd, &mut got).unwrap();
                    assert_eq!(
                        got,
                        exp,
                        "bits={bits} curve_len={} simd={simd}",
                        curve.len()
                    );
                }
            }
        }

        // Partial-width ARW2 ROI span parity (leading/interior/trailing/single-group/aligned).
        let full_w = 128usize;
        let rows = 3usize;
        let mut strip = Vec::with_capacity(full_w * rows);
        while strip.len() < full_w * rows {
            let take = (full_w * rows - strip.len()).min(src.len());
            strip.extend_from_slice(&src[..take]);
        }
        let mask14 = (1u16 << 14) - 1;
        for knees in [None, Some([512, 1024, 2048, 3072])] {
            let mut full_exp = vec![0u16; full_w * rows];
            scalar_arw2_oracle(&strip, 3, knees, &mut full_exp).unwrap();
            let sp = StripSpan {
                idx: 0,
                strip_y0: 4,
                iy0: 5,
                iy1: 7,
            };
            for (rx, rw) in [
                (5u32, 15u32),
                (0, 20),
                (5, 27),
                (0, 64),
                (32, 64),
                (5, 95),
                (5, 35),
                (31, 97),
                (0, 128),
                (127, 1),
            ] {
                for simd in [false, true] {
                    let map =
                        Arw2Map::new(14, mask14, None, knees, !(cfg!(feature = "simd") && simd));
                    let mut got = vec![0u16; (rw as usize) * 2];
                    decode_arw2_span(
                        &strip,
                        1024,
                        sp,
                        Arw2SpanSpec {
                            full_w,
                            roi: Region {
                                x: rx,
                                y: 5,
                                w: rw,
                                h: 2,
                            },
                            map: &map,
                            simd_enabled: simd,
                        },
                        &mut got,
                    )
                    .unwrap();
                    for dy in 0..2usize {
                        let r0 = (1 + dy) * full_w + rx as usize;
                        assert_eq!(
                            &got[dy * rw as usize..(dy + 1) * rw as usize],
                            &full_exp[r0..r0 + rw as usize],
                            "rx={rx} rw={rw} dy={dy} knees={knees:?} simd={simd}"
                        );
                    }
                }
            }
        }
    }
}
