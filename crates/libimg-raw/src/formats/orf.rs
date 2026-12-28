//! Clean-room Olympus / OM System ORF container inspector and decoder.
//!
//! Supports:
//! - TIFF-variant headers `IIRO` (LE `0x4F52`), `IIRS` (LE `0x5352`), and `MMOR` (BE `0x4F52`).
//! - Optional EXIF (`0x8769`) + Olympus MakerNote (`OLYMPUS\0II` / `OLYMPUS\0MM`, version 3,
//!   offsets relative to MakerNote start) and `ImageProcessing` sub-IFD (`0x2040`) for
//!   `0x0600` (`BlackLevel2`), `0x0611` (`ValidBits`), and `0x0100` (`WB_RBLevels`).
//! - Unpacked 16-bit and packed 12/14-bit (`Compression` 1 and 32769).
//! - Lossless LJPEG-92 (`Compression` 6 and 7).
//! - Clean-room table-free adaptive Golomb-Rice compressed 12/14-bit profile
//!   (`Compression` 1 with `StripByteCounts < packed_bytes`): 7-byte zero preamble
//!   `[0u8; 7]` followed by an MSB-first bitstream using per-row even/odd column carry
//!   state `[last_mag, bias, run_small]`, 1-bit sign, 2-bit low, unary-12 `high`
//!   (with `(16 - nbits)`-bit escape when `high == 12`), `(nbits - 2)`-bit mid,
//!   same-color 2D edge-adaptive predictor, and exact byte exhaustion (0..=7 trailing
//!   zero padding bits). Non-zero 7-byte headers or truncated strips are rejected;
//!   this profile has not been verified bit-for-bit against every proprietary camera
//!   firmware revision.

use libimg_core::{ImgError, ImgResult, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, CycleGuard, SliceSource};

use crate::dng::{TiffReaderCtx, read_chunk_bytes, read_u16_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, unpack_packed_rows};

use super::{
    COMPRESSION_JPEG, COMPRESSION_OLD_JPEG, COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED,
    CameraRawFormat, CameraRawMetadata, MsbBitReader, RATIO_CHECK_MIN_BYTES, RawPlan, RawPlanKind,
    StripChunk, TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH,
    build_mosaic, check_mosaic_bytes, collect_strips, decode_ljpeg_strips, parse_embedded_ifd,
    read_cfa_pattern, read_common_meta, read_exif_makernote, required_u32, select_pack_format,
    select_raw_ifd, validate_bit_depth, walk_tiff_ifds, wb_rgb_gains_to_neutral,
};

const TAG_OLY_IMAGE_PROCESSING: u16 = 0x2040;
const TAG_OLY_WB_RB_LEVELS: u16 = 0x0100;
const TAG_OLY_BLACK_LEVEL_2: u16 = 0x0600;
const TAG_OLY_VALID_BITS: u16 = 0x0611;
const ORF_COMPRESSED_PREAMBLE: [u8; 7] = [0u8; 7];

#[derive(Default)]
struct OlympusMakerMeta {
    black_level: Option<[f32; 4]>,
    valid_bits: Option<u64>,
    as_shot_neutral: Option<[f32; 3]>,
}

pub(super) struct OrfPlan {
    encoding: OrfEncoding,
}

impl OrfPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            OrfEncoding::Strips(strips) => {
                super::sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
            OrfEncoding::Ljpeg(strips) => {
                super::sum_byte_counts(strips.iter().map(|s| s.byte_count))
            }
        }
    }
}

enum OrfStripMode {
    Packed(RawPackFormat),
    Compressed,
}

enum OrfEncoding {
    Strips(Vec<(StripChunk, OrfStripMode)>),
    Ljpeg(Vec<StripChunk>),
}

pub(super) fn inspect<S: ByteSource + ?Sized>(
    source: &S,
    big_endian: bool,
    first_ifd: u64,
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let ctx = TiffReaderCtx {
        source,
        header_bytes: 8,
        source_len: source.len(),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut walk = walk_tiff_ifds(&ctx, first_ifd)?;
    let raw_idx = select_raw_ifd(
        &ctx,
        &walk,
        &[
            COMPRESSION_PACKED_RAW,
            COMPRESSION_OLD_JPEG,
            COMPRESSION_JPEG,
        ],
    )?;
    let maker = if let Some(mn) = read_exif_makernote(&ctx, &mut walk)? {
        parse_olympus_makernote(&mn, &mut walk.total_entries, budget)?
    } else {
        OlympusMakerMeta::default()
    };

    let raw_ifd = &walk.ifds[raw_idx].1;
    let ifd0 = walk.ifd0();

    let width = required_u32(&ctx, raw_ifd, TAG_IMAGE_WIDTH, "ImageWidth")?;
    let height = required_u32(&ctx, raw_ifd, TAG_IMAGE_LENGTH, "ImageLength")?;
    let raw_bytes = check_mosaic_bytes(width, height, budget)?;
    let bps = ctx
        .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
        .or(maker.valid_bits)
        .unwrap_or(12);
    let bit_depth = validate_bit_depth(bps, "ORF")?;
    let bits = bit_depth.bits();

    let compression = ctx
        .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
        .unwrap_or(COMPRESSION_UNCOMPRESSED);

    let (encoding, chunks_inspected) = match compression {
        COMPRESSION_UNCOMPRESSED => {
            let strips = collect_strips(&ctx, raw_ifd, width, height, raw_bytes, false)?;
            let mut modes = Vec::with_capacity(strips.len());
            for s in strips {
                match select_pack_format(width, s.rows, bits, big_endian, s.byte_count, false) {
                    Ok(pack) => modes.push((s, OrfStripMode::Packed(pack))),
                    Err(err) => {
                        if matches!(bits, 12 | 14) && s.byte_count >= 7 {
                            let expected_raw = u64::from(width)
                                .checked_mul(u64::from(s.rows))
                                .and_then(|p| p.checked_mul(2))
                                .ok_or_else(|| {
                                    ImgError::overflow("orf_strip_raw_bytes", None, None)
                                })?;
                            if raw_bytes.max(expected_raw) > RATIO_CHECK_MIN_BYTES {
                                budget.check_decompressed_ratio(s.byte_count, expected_raw)?;
                            }
                            modes.push((s, OrfStripMode::Compressed));
                        } else {
                            return Err(err);
                        }
                    }
                }
            }
            let n = u32::try_from(modes.len()).unwrap_or(u32::MAX);
            (OrfEncoding::Strips(modes), n)
        }
        COMPRESSION_PACKED_RAW => {
            let strips = collect_strips(&ctx, raw_ifd, width, height, raw_bytes, false)?;
            let mut modes = Vec::with_capacity(strips.len());
            for s in strips {
                let pack = select_pack_format(width, s.rows, bits, big_endian, s.byte_count, true)?;
                modes.push((s, OrfStripMode::Packed(pack)));
            }
            let n = u32::try_from(modes.len()).unwrap_or(u32::MAX);
            (OrfEncoding::Strips(modes), n)
        }
        COMPRESSION_OLD_JPEG | COMPRESSION_JPEG => {
            let strips = collect_strips(&ctx, raw_ifd, width, height, raw_bytes, true)?;
            let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
            (OrfEncoding::Ljpeg(strips), n)
        }
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported ORF compression {other}"),
                None,
            ));
        }
    };

    let (cfa_pattern, _) = read_cfa_pattern(&ctx, raw_ifd, ifd0, false)?;
    let common = read_common_meta(&ctx, raw_ifd, ifd0)?;
    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Orf,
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
        kind: RawPlanKind::Orf(OrfPlan { encoding }),
    })
}

fn parse_olympus_makernote(
    mn: &[u8],
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<OlympusMakerMeta> {
    if !mn.starts_with(b"OLYMPUS\0") {
        return Ok(OlympusMakerMeta::default());
    }
    if mn.len() < 12 {
        return Err(ImgError::malformed_bounds(
            "truncated Olympus MakerNote header",
            Some(0),
            12,
            mn.len() as u64,
        ));
    }
    let big_endian = match &mn[8..10] {
        b"II" => false,
        b"MM" => true,
        _ => {
            return Err(ImgError::malformed(
                "invalid Olympus MakerNote byte order",
                Some(8),
            ));
        }
    };
    let ver = read_u16_from(&mn[10..12], big_endian);
    if ver != 3 {
        return Ok(OlympusMakerMeta::default());
    }
    let mut guard = CycleGuard::from_budget(budget);
    guard.visit_offset(12)?;
    let root = parse_embedded_ifd(mn, 12, 12, big_endian, 2, total_entries, budget)?;
    let src = SliceSource::new(mn);
    let ctx = TiffReaderCtx {
        source: &src,
        header_bytes: 12,
        source_len: Some(mn.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };
    let Some(ip_off) = ctx.optional_tag_u64(&root, TAG_OLY_IMAGE_PROCESSING)? else {
        return Ok(OlympusMakerMeta::default());
    };
    if ip_off == 0 {
        return Ok(OlympusMakerMeta::default());
    }
    guard.enter(ip_off)?;
    let ip_res = parse_embedded_ifd(mn, 12, ip_off, big_endian, 3, total_entries, budget);
    guard.leave();
    let ip = ip_res?;

    let black_level = if let Some(tag) = ip.raw_tags.get(&TAG_OLY_BLACK_LEVEL_2) {
        let vals = ctx.read_tag_f32_vec(tag)?;
        if vals.len() >= 4 {
            Some([vals[0], vals[1], vals[2], vals[3]])
        } else {
            None
        }
    } else {
        None
    };
    let valid_bits = ctx
        .optional_tag_u64(&ip, TAG_OLY_VALID_BITS)?
        .filter(|v| (8..=16).contains(v));
    let as_shot_neutral = if let Some(tag) = ip.raw_tags.get(&TAG_OLY_WB_RB_LEVELS) {
        let vals = ctx.read_tag_f32_vec(tag)?;
        match vals.as_slice() {
            [r, b, g1, g2, ..] => wb_rgb_gains_to_neutral(*r, 0.5 * (*g1 + *g2), *b),
            [r, b] => wb_rgb_gains_to_neutral(*r, 256.0, *b),
            _ => None,
        }
    } else {
        None
    };

    Ok(OlympusMakerMeta {
        black_level,
        valid_bits,
        as_shot_neutral,
    })
}

fn decode_orf_compressed_strip(
    src: &[u8],
    base_offset: u64,
    width: usize,
    rows: usize,
    max_val: i32,
    out: &mut Vec<u16>,
) -> ImgResult<()> {
    if src.len() < 7 || src[..7] != ORF_COMPRESSED_PREAMBLE {
        return Err(ImgError::malformed(
            "truncated ORF strip or unsupported compressed ORF preamble (expected 7 zero bytes)",
            Some(base_offset),
        ));
    }
    let start_idx = out.len();
    let mut br = MsbBitReader::new(&src[7..], "ORF compressed");
    for row in 0..rows {
        let mut carry = [[0i32; 3]; 2];
        for col in 0..width {
            let c = col & 1;
            let bias_shift = if carry[c][2] < 3 { 2u8 } else { 0u8 };
            let mut nbits = 2u8 + bias_shift;
            while nbits < 14 && (carry[c][0] as u32) >> (nbits + bias_shift).min(31) != 0 {
                nbits += 1;
            }
            let sign = br.read_bit()?;
            let low = br.read_bits(2)?;
            let mut high = 0u32;
            while high < 12 && br.read_bit()? == 1 {
                high += 1;
            }
            if high == 12 {
                high = br.read_bits(16 - nbits)?;
            }
            let mid = if nbits > 2 {
                br.read_bits(nbits - 2)?
            } else {
                0
            };
            let mag = (high << nbits) | (mid << 2) | low;
            let signed_mag = if sign != 0 {
                -(mag as i32) - 1
            } else {
                mag as i32
            };
            let diff = signed_mag.saturating_add(carry[c][1]);
            carry[c][0] = mag as i32;
            carry[c][1] = diff.saturating_mul(3).saturating_add(carry[c][1]) >> 5;
            carry[c][2] = if mag > 16 {
                0
            } else {
                carry[c][2].saturating_add(1)
            };

            let pred = if row < 2 && col < 2 {
                0
            } else if row < 2 {
                i32::from(out[start_idx + row * width + col - 2])
            } else if col < 2 {
                i32::from(out[start_idx + (row - 2) * width + col])
            } else {
                let left = i32::from(out[start_idx + row * width + col - 2]);
                let up = i32::from(out[start_idx + (row - 2) * width + col]);
                let nw = i32::from(out[start_idx + (row - 2) * width + col - 2]);
                if (left < nw && nw < up) || (up < nw && nw < left) {
                    if (left - nw).abs() > 32 || (up - nw).abs() > 32 {
                        left + up - nw
                    } else {
                        (left + up) >> 1
                    }
                } else if (left - nw).abs() > (up - nw).abs() {
                    left
                } else {
                    up
                }
            };

            let sample = pred.saturating_add(diff);
            if sample < 0 || sample > max_val {
                return Err(ImgError::malformed(
                    format!("ORF compressed sample {sample} out of range 0..={max_val}"),
                    Some(base_offset),
                ));
            }
            out.push(sample as u16);
        }
    }
    if br.remaining_bytes() != 0 || !br.trailing_bits_zero() {
        return Err(ImgError::malformed(
            "ORF compressed strip contains unexpected trailing bytes or non-zero padding bits",
            Some(base_offset),
        ));
    }
    Ok(())
}

pub(super) fn decode<S: ByteSource + ?Sized>(
    source: &S,
    meta: &CameraRawMetadata,
    plan: OrfPlan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let mask = u16::MAX >> (16 - meta.bit_depth.bits());
    let (samples, seek_tier) = match plan.encoding {
        OrfEncoding::Ljpeg(strips) => (
            decode_ljpeg_strips(source, meta.width, meta.height, &strips, mask, budget)?,
            SeekTier::TierCSequential,
        ),
        OrfEncoding::Strips(strips) => {
            let raw_bytes = check_mosaic_bytes(meta.width, meta.height, budget)?;
            super::check_total_bytes_read(strips.iter().map(|(s, _)| s.byte_count), budget)?;
            let max_chunk = strips.iter().map(|(s, _)| s.byte_count).max().unwrap_or(0);
            budget.check_alloc_bytes(raw_bytes.saturating_add(max_chunk))?;
            let px = usize::try_from(raw_bytes / 2)
                .map_err(|_| ImgError::overflow("orf_pixels_usize", Some(raw_bytes / 2), None))?;
            let mut out = Vec::new();
            let mut any_compressed = false;
            for (strip, mode) in strips {
                let buf = read_chunk_bytes(source, strip.offset, strip.byte_count, budget)?;
                if out.capacity() == 0 {
                    out.reserve_exact(px);
                }
                match mode {
                    OrfStripMode::Packed(pack) => {
                        let stride = pack.min_row_bytes(meta.width)?;
                        unpack_packed_rows(
                            &buf,
                            meta.width as usize,
                            strip.rows as usize,
                            pack,
                            stride,
                            &mut out,
                        )?;
                    }
                    OrfStripMode::Compressed => {
                        any_compressed = true;
                        decode_orf_compressed_strip(
                            &buf,
                            strip.offset,
                            meta.width as usize,
                            strip.rows as usize,
                            i32::from(mask),
                            &mut out,
                        )?;
                    }
                }
            }
            let tier = if any_compressed {
                SeekTier::TierCSequential
            } else {
                SeekTier::TierBStrip1D
            };
            (out, tier)
        }
    };
    build_mosaic(meta, samples, seek_tier, None)
}
