//! Clean-room Sony ARW / SR2 container inspector and decoder.
//!
//! Supports:
//! - `ARW2` 16-byte / 16-pixel LSB-first delta-packed blocks (`Compression` 32767):
//!   two interleaved 16-byte blocks per 32 horizontal pixels (even then odd parity);
//!   each 128-bit block stores `max` (11b), `min` (11b), `imax` (4b), `imin` (4b),
//!   and 14 × 7-bit deltas with shift `sh in 0..=4` such that `(0x80 << sh) > max - min`.
//!   Optional `LinearizationTable` (`50712`) or `SonyToneCurve` (`0x7010`, 5-segment
//!   piecewise-linear with slopes `1, 2, 4, 8, 16` over `val11 << 1`).
//! - Uncompressed 16-bit and packed 12/14-bit (`Compression` 1, 32769, or 32767 with
//!   `SonyRawFileType` `0`/`1` or `BitsPerSample == 16`).
//! - Lossless LJPEG-92 (`Compression` 7, stripped or tiled; and `32767` with
//!   `SonyRawFileType` `3`/`4`).
//! - Sony metadata tags `0x7310` (`BlackLevel`), `0x787F` (`WhiteLevel`), `0x7313`
//!   (`WB_RGGBLevels`), and `0x7800` (`ColorMatrix`, scaled by `1/1024`).
//! - `Compression` 32766 and `SonyRawFileType == 6` (ARW6) return `UnsupportedFeature`.

use libimg_core::{CfaPattern, ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::ByteSource;

use crate::dng::{ParsedIfd, TiffReaderCtx, ljpeg, read_chunk_bytes, read_u16_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, bayer_channel_at};

use super::{
    COMPRESSION_JPEG, COMPRESSION_PACKED_RAW, COMPRESSION_SONY_ARW, COMPRESSION_SONY_ARW_V2_ALT,
    COMPRESSION_UNCOMPRESSED, CameraRawFormat, CameraRawMetadata, RawPlan, RawPlanKind, StripChunk,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_SONY_BLACK_LEVEL,
    TAG_SONY_COLOR_MATRIX, TAG_SONY_RAW_FILE_TYPE, TAG_SONY_TONE_CURVE, TAG_SONY_WB_RGGB,
    TAG_SONY_WHITE_LEVEL, TAG_TILE_OFFSETS, TYPE_SHORT, TYPE_SSHORT, TiffWalk, TileChunk,
    apply_curve, build_mosaic, check_mosaic_bytes, collect_strips, collect_tiles,
    decode_ljpeg_strips, decode_packed_strips, read_cfa_pattern, read_common_meta,
    read_linearization_table, required_u32, select_pack_format, select_raw_ifd, validate_bit_depth,
    wb_rgb_gains_to_neutral,
};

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
    LjpegStrips(Vec<StripChunk>),
    LjpegTiles {
        cols: u32,
        rows: u32,
        tiles: Vec<TileChunk>,
    },
    Arw2(Vec<StripChunk>),
}

pub(super) fn inspect_walked<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &TiffWalk,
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
    let sony_raw_type = match ctx.optional_tag_u64(raw_ifd, TAG_SONY_RAW_FILE_TYPE)? {
        Some(v) => Some(v),
        None => ctx.optional_tag_u64(ifd0, TAG_SONY_RAW_FILE_TYPE)?,
    };
    if sony_raw_type == Some(6) {
        return Err(ImgError::unsupported(
            "Sony ARW6 lossy DWT compression (SonyRawFileType=6) is not supported",
            None,
        ));
    }

    let width = required_u32(ctx, raw_ifd, TAG_IMAGE_WIDTH, "ImageWidth")?;
    let height = required_u32(ctx, raw_ifd, TAG_IMAGE_LENGTH, "ImageLength")?;
    let raw_bytes = check_mosaic_bytes(width, height, ctx.budget)?;
    let tag_bps = ctx
        .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
        .unwrap_or(14);

    let (encoding, effective_bps, chunks_inspected) = match compression {
        COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW => {
            let bd = validate_bit_depth(tag_bps, "ARW")?;
            let packed_only = compression == COMPRESSION_PACKED_RAW;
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
        COMPRESSION_JPEG => {
            validate_bit_depth(tag_bps, "ARW")?;
            if raw_ifd.raw_tags.contains_key(&TAG_TILE_OFFSETS) {
                let (cols, rows, tiles) =
                    collect_tiles(ctx, raw_ifd, width, height, raw_bytes, true)?;
                let n = u32::try_from(tiles.len()).unwrap_or(u32::MAX);
                (ArwEncoding::LjpegTiles { cols, rows, tiles }, tag_bps, n)
            } else {
                let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
                let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
                (ArwEncoding::LjpegStrips(strips), tag_bps, n)
            }
        }
        COMPRESSION_SONY_ARW => {
            if matches!(sony_raw_type, Some(0 | 1)) || tag_bps == 16 {
                let eff = match sony_raw_type {
                    Some(0) => 14,
                    Some(1) => 12,
                    _ => tag_bps,
                };
                let bd = validate_bit_depth(eff, "ARW")?;
                let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, false)?;
                let mut packed = Vec::with_capacity(strips.len());
                for s in strips {
                    let pack = if ctx.big_endian {
                        RawPackFormat::Unpacked16Be {
                            bit_depth: bd.bits(),
                        }
                    } else {
                        RawPackFormat::Unpacked16Le {
                            bit_depth: bd.bits(),
                        }
                    };
                    let needed = (pack.min_row_bytes(width)? as u64)
                        .checked_mul(u64::from(s.rows))
                        .ok_or_else(|| ImgError::overflow("arw_unpacked_bytes", None, None))?;
                    if s.byte_count < needed {
                        return Err(ImgError::malformed_bounds(
                            "uncompressed Sony ARW strip smaller than expected 16-bit bytes",
                            Some(s.offset),
                            needed,
                            s.byte_count,
                        ));
                    }
                    packed.push((s, pack));
                }
                let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                (ArwEncoding::Packed(packed), eff, n)
            } else if matches!(sony_raw_type, Some(3 | 4)) {
                let eff = if tag_bps == 8 { 14 } else { tag_bps };
                validate_bit_depth(eff, "ARW")?;
                let strips = collect_strips(ctx, raw_ifd, width, height, raw_bytes, true)?;
                let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
                (ArwEncoding::LjpegStrips(strips), eff, n)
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

    let bit_depth = validate_bit_depth(effective_bps, "ARW")?;
    let (cfa_pattern, _) = read_cfa_pattern(ctx, raw_ifd, ifd0, false)?;
    let common = read_common_meta(ctx, raw_ifd, ifd0)?;
    let curve = read_linearization_table(ctx, raw_ifd, ifd0)?;
    let tone_knees = read_sony_tone_curve(ctx, raw_ifd, ifd0)?;

    let black_level = match common.black_level {
        Some(v) => Some(v),
        None => ctx.read_optional_quad_f32(raw_ifd, ifd0, TAG_SONY_BLACK_LEVEL)?,
    };
    let white_level = match common.white_level {
        Some(v) => Some(v),
        None => read_sony_white_level(ctx, raw_ifd, ifd0, cfa_pattern)?,
    };
    let as_shot_neutral = match common.as_shot_neutral {
        Some(v) => Some(v),
        None => read_sony_wb(ctx, raw_ifd, ifd0)?,
    };
    let color_matrix_1 = match common.color_matrix_1 {
        Some(v) => Some(v),
        None => read_sony_color_matrix(ctx, raw_ifd, ifd0)?,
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
        as_shot_neutral,
        color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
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
            tone_knees,
        }),
    })
}

fn read_sony_tone_curve<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<Option<[u16; 4]>> {
    let Some(tag) = raw_ifd
        .raw_tags
        .get(&TAG_SONY_TONE_CURVE)
        .or_else(|| ifd0.raw_tags.get(&TAG_SONY_TONE_CURVE))
    else {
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
    if !(knees[0] <= knees[1] && knees[1] <= knees[2] && knees[2] <= knees[3] && knees[3] <= 4096) {
        return Err(ImgError::malformed(
            format!("SonyToneCurve knees must be monotonic in 0..=4096, got {knees:?}"),
            None,
        ));
    }
    Ok(Some([
        knees[0] as u16,
        knees[1] as u16,
        knees[2] as u16,
        knees[3] as u16,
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

fn read_sony_white_level<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
    pattern: CfaPattern,
) -> ImgResult<Option<[f32; 4]>> {
    let Some(tag) = raw_ifd
        .raw_tags
        .get(&TAG_SONY_WHITE_LEVEL)
        .or_else(|| ifd0.raw_tags.get(&TAG_SONY_WHITE_LEVEL))
    else {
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

fn read_i16_tag<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
    tag_id: u16,
    expected: usize,
) -> ImgResult<Option<Vec<i16>>> {
    let Some(tag) = raw_ifd
        .raw_tags
        .get(&tag_id)
        .or_else(|| ifd0.raw_tags.get(&tag_id))
    else {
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

fn read_sony_wb<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<Option<[f32; 3]>> {
    let Some(vals) = read_i16_tag(ctx, raw_ifd, ifd0, TAG_SONY_WB_RGGB, 4)? else {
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

fn read_sony_color_matrix<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    ifd0: &ParsedIfd,
) -> ImgResult<Option<[[f32; 3]; 3]>> {
    let Some(vals) = read_i16_tag(ctx, raw_ifd, ifd0, TAG_SONY_COLOR_MATRIX, 9)? else {
        return Ok(None);
    };
    let s = |v: i16| f32::from(v) / 1024.0;
    Ok(Some([
        [s(vals[0]), s(vals[1]), s(vals[2])],
        [s(vals[3]), s(vals[4]), s(vals[5])],
        [s(vals[6]), s(vals[7]), s(vals[8])],
    ]))
}

fn decode_arw2_strip(
    src: &[u8],
    base_offset: u64,
    width: usize,
    rows: usize,
    shift_up: u8,
    tone_knees: Option<[u16; 4]>,
    out: &mut [u16],
) -> ImgResult<()> {
    let mask = u16::MAX >> (16 - (11 + shift_up));
    for y in 0..rows {
        let row_src = &src[y * width..(y + 1) * width];
        let row_dst = &mut out[y * width..(y + 1) * width];
        let (groups, _) = row_src.as_chunks::<32>();
        for (g_idx, group) in groups.iter().enumerate() {
            let col_base = g_idx * 32;
            let (blocks, _) = group.as_chunks::<16>();
            for (parity, block) in blocks.iter().enumerate() {
                let blk_off = base_offset + (y * width + col_base + parity * 16) as u64;
                let bits = u128::from_le_bytes(*block);
                let max_v = (bits & 0x7FF) as u16;
                let min_v = ((bits >> 11) & 0x7FF) as u16;
                let imax = ((bits >> 22) & 0x0F) as usize;
                let imin = ((bits >> 26) & 0x0F) as usize;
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
                    let mapped = if let Some(knees) = tone_knees {
                        eval_sony_tone_curve(val11, knees, mask)
                    } else {
                        (val11 << shift_up) & mask
                    };
                    row_dst[col_base + i * 2 + parity] = mapped;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn decode<S: ByteSource + ?Sized>(
    source: &S,
    meta: &CameraRawMetadata,
    plan: ArwPlan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let bits = meta.bit_depth.bits();
    let mask = u16::MAX >> (16 - bits);
    let (mut samples, seek_tier, tile_grid) = match plan.encoding {
        ArwEncoding::Packed(strips) => (
            decode_packed_strips(source, meta.width, meta.height, &strips, budget)?,
            SeekTier::TierBStrip1D,
            None,
        ),
        ArwEncoding::LjpegStrips(strips) => (
            decode_ljpeg_strips(source, meta.width, meta.height, &strips, mask, budget)?,
            SeekTier::TierCSequential,
            None,
        ),
        ArwEncoding::LjpegTiles { cols, rows, tiles } => {
            let raw_bytes = check_mosaic_bytes(meta.width, meta.height, budget)?;
            super::check_total_bytes_read(tiles.iter().map(|t| t.byte_count), budget)?;
            let max_tile_scratch = tiles
                .iter()
                .map(|t| {
                    let tile_raw = u64::from(t.tile_w)
                        .saturating_mul(u64::from(t.tile_h))
                        .saturating_mul(2);
                    t.byte_count
                        .saturating_add(tile_raw)
                        .saturating_add(super::ljpeg_row_scratch_bytes(t.tile_w))
                })
                .max()
                .unwrap_or(0);
            budget.check_alloc_bytes(raw_bytes.saturating_add(max_tile_scratch))?;
            let px = usize::try_from(raw_bytes / 2)
                .map_err(|_| ImgError::overflow("arw_pixels_usize", Some(raw_bytes / 2), None))?;
            let mut out = Vec::new();
            let w = meta.width as usize;
            for t in tiles {
                let buf = read_chunk_bytes(source, t.offset, t.byte_count, budget)?;
                let dec = ljpeg::decode_ljpeg(&buf, t.tile_w as usize, t.tile_h as usize, budget)?;
                drop(buf);
                if out.is_empty() {
                    out = vec![0u16; px];
                }
                let tw = t.tile_w as usize;
                let vw = t.valid_w as usize;
                for y in 0..(t.valid_h as usize) {
                    let dst_off = (t.dst_y as usize + y) * w + t.dst_x as usize;
                    let src_off = y * tw;
                    for x in 0..vw {
                        out[dst_off + x] = dec[src_off + x] & mask;
                    }
                }
            }
            (out, SeekTier::TierATile2D, Some((cols, rows)))
        }
        ArwEncoding::Arw2(strips) => {
            let raw_bytes = check_mosaic_bytes(meta.width, meta.height, budget)?;
            super::check_total_bytes_read(strips.iter().map(|s| s.byte_count), budget)?;
            let max_chunk = strips.iter().map(|s| s.byte_count).max().unwrap_or(0);
            budget.check_alloc_bytes(raw_bytes.saturating_add(max_chunk))?;
            let px = usize::try_from(raw_bytes / 2)
                .map_err(|_| ImgError::overflow("arw_pixels_usize", Some(raw_bytes / 2), None))?;
            let mut out = Vec::new();
            let w = meta.width as usize;
            // When an explicit LinearizationTable (50712) is present, keep 11-bit indices
            // unshifted so `apply_curve` indexes the table directly.
            let (shift_up, knees) = if plan.curve.is_some() {
                (0u8, None)
            } else {
                (bits.saturating_sub(11), plan.tone_knees)
            };
            let mut row_off = 0usize;
            for s in strips {
                let buf = read_chunk_bytes(source, s.offset, s.byte_count, budget)?;
                if out.is_empty() {
                    out = vec![0u16; px];
                }
                let r = s.rows as usize;
                decode_arw2_strip(
                    &buf,
                    s.offset,
                    w,
                    r,
                    shift_up,
                    knees,
                    &mut out[row_off * w..(row_off + r) * w],
                )?;
                row_off += r;
            }
            (out, SeekTier::TierBStrip1D, None)
        }
    };
    if let Some(curve) = &plan.curve {
        apply_curve(&mut samples, curve, mask);
    }
    build_mosaic(meta, samples, seek_tier, tile_grid)
}
