//! Clean-room Olympus / OM System ORF container inspector and decoder.
//!
//! Supports:
//! - TIFF-variant headers `IIRO` (LE `0x4F52`), `IIRS` (LE `0x5352`), and `MMOR` (BE `0x4F52`).
//! - Optional EXIF (`0x8769`) + seekable Olympus / OM System MakerNote parsing via
//!   `SubSliceSource` (skipping embedded multi-megabyte JPEG previews during preflight/ROI):
//!   - `OLYMPUS\0II` / `OLYMPUS\0MM` (version 3, 12-byte header, offsets relative to MakerNote).
//!   - `OM SYSTEM\0\0\0II` / `OM SYSTEM\0\0\0MM` (version 4, 16-byte header, offsets relative to
//!     MakerNote).
//!   - Legacy `OLYMP\0` (version 1, 8-byte header, offsets relative to TIFF start):
//!     `0x1012` (`BlackLevel`), `0x1017` (`RedBalance`), `0x1018` (`BlueBalance`).
//!   - Sub-IFDs (guarded by [`CycleGuard`]): `0x2010` (`Equipment`: `0x0101` `SerialNumber`,
//!     `0x0205`/`0x0206` APEX `MaxApertureAtMin/MaxFocal`, `0x0207`/`0x0208` `Min/MaxFocalLength`),
//!     `0x2020` (`CameraSettings`: `0x0507` `ColorSpace`), and `0x2040` (`ImageProcessing`:
//!     `0x0100` `WB_RBLevels`, `0x0600` `BlackLevel2`, `0x0611` `ValidBits`, `0x0612..=0x0615`
//!     `CropLeft/Top/Width/Height`).
//! - Unpacked 16-bit and packed 12/14-bit (`Compression` 1 and 32769), including `IIRS`
//!   two-field interlaced 12-bit MSB-packed strips (even rows followed by odd rows, e.g. C-5060WZ).
//! - Lossless LJPEG-92 (`Compression` 6 and 7).
//! - Clean-room adaptive Golomb-Rice compressed 12/14-bit ORF (`Compression` 1 with
//!   `StripByteCounts < packed_bytes`), verified on CC0-1.0
//!   Olympus E-3, E-M5, E-M1 Mark II, and OM System OM-1 files: 7-byte preamble
//!   `[0, 0, 0, 0, 1, 0, 0]` (or `[0; 7]`), MSB-first bitstream decoded with a single-peek
//!   64-bit `MsbBitReader` fast path, per-row even/odd column carry state `[c0, bias, run_small]`,
//!   1-bit sign, 2-bit low, unary-12 `high` (with `read_bits(16 - nbits) >> 1` escape when
//!   `high == 12`), `nbits`-bit `mid`, `diff_hi = (c0 ^ -sign) + bias`, same-color 2D
//!   edge-adaptive predictor, `sample = pred + ((diff_hi << 2) | low)`, and exact byte
//!   exhaustion (`0..=7` all-one or all-zero trailing padding bits) on full-strip decode.
//! - Seekable ROI ([`decode_roi`]) and bounded parallel strip decode via `RawExec`: packed,
//!   interlaced `IIRS`, and LJPEG strips read only intersecting strips; compressed strips read
//!   only intersecting strips, stream in bounded chunks with early stop at the ROI bottom row
//!   using two rolling predictor rows, and parallelize across multi-strip layouts.

use libimg_core::{ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier};
use libimg_io::{ByteSource, CycleGuard};

use crate::dng::{ParsedIfd, RawTagEntry, TiffReaderCtx, read_chunk_bytes, read_u16_from};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, try_alloc_vec_filled, unpack_packed_rows};

use super::{
    COMPRESSION_JPEG, COMPRESSION_OLD_JPEG, COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED,
    CameraRawFormat, CameraRawMetadata, ChunkBoundsSpec, CropRect, DecodeCtx, MsbBitReader,
    RATIO_CHECK_MIN_BYTES, RawExec, RawPlan, RawPlanKind, Region, StripChunk, SubSliceSource,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_EXIF_BODY_SERIAL, TAG_EXIF_COLOR_SPACE,
    TAG_EXIF_LENS_SPEC, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH, TAG_MAKER_NOTE, TAG_ROWS_PER_STRIP,
    TiffWalk, alloc_px_count, build_mosaic, check_mosaic_bytes, collect_strips,
    collect_strips_with_tables, copy_strip_rows, decode_ljpeg_strips_region,
    decode_packed_strips_region, intersecting_strips, read_active_area_ifd, read_bounded_ascii,
    read_cfa_pattern, read_common_meta, read_exif_ifd, read_exif_lens_spec, read_partial_crop_ifd,
    read_strip_tables, required_u32, select_pack_format, select_raw_ifd, shift_cfa_for_crop,
    split_row_bands, sum_byte_counts, validate_active_area, validate_bit_depth,
    validate_default_crop, validate_raw_chunk, walk_tiff_ifds, wb_rgb_gains_to_neutral,
};

const TAG_OLY_EQUIPMENT: u16 = 0x2010;
const TAG_OLY_CAMERA_SETTINGS: u16 = 0x2020;
const TAG_OLY_IMAGE_PROCESSING: u16 = 0x2040;

// Equipment (0x2010)
const TAG_OLY_SERIAL_NUMBER: u16 = 0x0101;
const TAG_OLY_MAX_AP_MIN_FOCAL: u16 = 0x0205;
const TAG_OLY_MAX_AP_MAX_FOCAL: u16 = 0x0206;
const TAG_OLY_MIN_FOCAL: u16 = 0x0207;
const TAG_OLY_MAX_FOCAL: u16 = 0x0208;

// CameraSettings (0x2020)
const TAG_OLY_COLOR_SPACE: u16 = 0x0507;

// ImageProcessing (0x2040)
const TAG_OLY_WB_RB_LEVELS: u16 = 0x0100;
const TAG_OLY_BLACK_LEVEL_2: u16 = 0x0600;
const TAG_OLY_VALID_BITS: u16 = 0x0611;
const TAG_OLY_CROP_LEFT: u16 = 0x0612;
const TAG_OLY_CROP_TOP: u16 = 0x0613;
const TAG_OLY_CROP_WIDTH: u16 = 0x0614;
const TAG_OLY_CROP_HEIGHT: u16 = 0x0615;

// Legacy OLYMP\0 MakerNote tags
const TAG_OLY_LEGACY_BLACK_LEVEL: u16 = 0x1012;
const TAG_OLY_LEGACY_RED_BALANCE: u16 = 0x1017;
const TAG_OLY_LEGACY_BLUE_BALANCE: u16 = 0x1018;

const TIFF_TYPE_UNDEFINED: u16 = 7;
const MAX_OLY_SERIAL_BYTES: u64 = 128;
const ORF_PREAMBLE_LEN: usize = 7;
const ORF_PREAMBLE_V0: [u8; ORF_PREAMBLE_LEN] = [0, 0, 0, 0, 0, 0, 0];
const ORF_PREAMBLE_V1: [u8; ORF_PREAMBLE_LEN] = [0, 0, 0, 0, 1, 0, 0];
const ORF_ROI_STREAM_CHUNK: usize = 256 * 1024;
const ORF_MAX_BITS_PER_PIXEL: usize = 31;

#[derive(Default)]
struct OlympusMakerMeta {
    black_level: Option<[f32; 4]>,
    valid_bits: Option<u64>,
    as_shot_neutral: Option<[f32; 3]>,
    crop: Option<[u32; 4]>,
    serial_number: Option<String>,
    color_space: Option<u16>,
    lens_info: Option<[f32; 4]>,
}

pub(super) struct OrfPlan {
    encoding: OrfEncoding,
}

impl OrfPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            OrfEncoding::Packed(strips) => {
                sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
            OrfEncoding::Interlaced12Be { even, odd } => {
                sum_byte_counts(even.iter().chain(odd.iter()).map(|s| s.byte_count))
            }
            OrfEncoding::Mixed(strips) => sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count)),
            OrfEncoding::Ljpeg(strips) => sum_byte_counts(strips.iter().map(|s| s.byte_count)),
        }
    }
}

#[derive(Clone, Copy)]
enum OrfStripMode {
    Packed(RawPackFormat),
    Compressed,
}

enum OrfEncoding {
    Packed(Vec<(StripChunk, RawPackFormat)>),
    Interlaced12Be {
        even: Vec<StripChunk>,
        odd: Vec<StripChunk>,
    },
    Mixed(Vec<(StripChunk, OrfStripMode)>),
    Ljpeg(Vec<StripChunk>),
}

pub(super) fn inspect<S: ByteSource + ?Sized>(
    source: &S,
    big_endian: bool,
    is_iirs: bool,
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
    let maker = read_olympus_exif_meta(&ctx, &mut walk)?;

    let raw_ifd = &walk.ifds[raw_idx].1;
    let ifd0 = walk.ifd0();

    let width = required_u32(&ctx, raw_ifd, TAG_IMAGE_WIDTH, "ImageWidth")?;
    let height = required_u32(&ctx, raw_ifd, TAG_IMAGE_LENGTH, "ImageLength")?;
    let raw_bytes = check_mosaic_bytes(width, height, budget)?;
    let bps = match (
        ctx.optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?,
        maker.valid_bits,
    ) {
        (Some(16), Some(vb @ (12 | 14))) => vb,
        (Some(b), _) => b,
        (None, Some(vb)) => vb,
        (None, None) => 12,
    };
    let bit_depth = validate_bit_depth(bps, "ORF")?;
    let bits = bit_depth.bits();

    let compression = ctx
        .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
        .unwrap_or(COMPRESSION_UNCOMPRESSED);

    let (encoding, chunks_inspected) = match compression {
        COMPRESSION_UNCOMPRESSED => {
            let (offsets, counts) = read_strip_tables(&ctx, raw_ifd, None)?;
            if is_iirs
                && bits == 12
                && let Some((even, odd)) =
                    try_collect_iirs_interlaced(&ctx, raw_ifd, width, height, &offsets, &counts)?
            {
                let n = u32::try_from(even.len() + odd.len()).unwrap_or(u32::MAX);
                (OrfEncoding::Interlaced12Be { even, odd }, n)
            } else {
                let strips = collect_strips_with_tables(
                    &ctx,
                    raw_ifd,
                    width,
                    height,
                    raw_bytes,
                    false,
                    Some((offsets, counts)),
                )?;
                let mut modes = Vec::with_capacity(strips.len());
                let mut all_packed = true;
                for s in strips {
                    match select_pack_format(width, s.rows, bits, big_endian, s.byte_count, false) {
                        Ok(pack) => modes.push((s, OrfStripMode::Packed(pack))),
                        Err(err) => {
                            if matches!(bits, 12 | 14) && s.byte_count >= ORF_PREAMBLE_LEN as u64 {
                                let expected_raw = u64::from(width)
                                    .checked_mul(u64::from(s.rows))
                                    .and_then(|p| p.checked_mul(2))
                                    .ok_or_else(|| {
                                        ImgError::overflow("orf_strip_raw_bytes", None, None)
                                    })?;
                                if raw_bytes.max(expected_raw) > RATIO_CHECK_MIN_BYTES {
                                    budget.check_decompressed_ratio(s.byte_count, expected_raw)?;
                                }
                                all_packed = false;
                                modes.push((s, OrfStripMode::Compressed));
                            } else {
                                return Err(err);
                            }
                        }
                    }
                }
                let n = u32::try_from(modes.len()).unwrap_or(u32::MAX);
                if all_packed {
                    let packed = modes
                        .into_iter()
                        .filter_map(|(s, m)| match m {
                            OrfStripMode::Packed(p) => Some((s, p)),
                            OrfStripMode::Compressed => None,
                        })
                        .collect();
                    (OrfEncoding::Packed(packed), n)
                } else {
                    (OrfEncoding::Mixed(modes), n)
                }
            }
        }
        COMPRESSION_PACKED_RAW => {
            let strips = collect_strips(&ctx, raw_ifd, width, height, raw_bytes, false)?;
            let mut packed = Vec::with_capacity(strips.len());
            for s in strips {
                let pack = select_pack_format(width, s.rows, bits, big_endian, s.byte_count, true)?;
                packed.push((s, pack));
            }
            let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
            (OrfEncoding::Packed(packed), n)
        }
        COMPRESSION_OLD_JPEG | COMPRESSION_JPEG => {
            let strips = collect_strips(&ctx, raw_ifd, width, height, raw_bytes, true)?;
            let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
            (OrfEncoding::Ljpeg(strips), n)
        }
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported Olympus ORF compression {other}"),
                None,
            ));
        }
    };

    let (cfa_pattern, xtrans_pattern) = read_cfa_pattern(&ctx, raw_ifd, ifd0, false)?;
    let common = read_common_meta(&ctx, ifd0, raw_ifd)?;
    let active_area = validate_active_area(
        read_active_area_ifd(&ctx, raw_ifd, "ORF")?,
        width,
        height,
        "ORF",
    )?;
    let dng_crop = read_partial_crop_ifd(&ctx, raw_ifd, "ORF")?;
    let default_crop = validate_default_crop(
        dng_crop,
        maker.crop,
        active_area,
        (width, height),
        "ORF",
        "ImageProcessing crop",
    )?;

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Orf,
        width,
        height,
        bit_depth,
        cfa_pattern,
        xtrans_pattern,
        compression: u32::try_from(compression).unwrap_or(u32::MAX),
        make: common.make,
        model: common.model,
        unique_camera_model: common.unique_camera_model,
        orientation: common.orientation,
        black_level: common.black_level.or(maker.black_level),
        white_level: common.white_level,
        as_shot_neutral: common.as_shot_neutral.or(maker.as_shot_neutral),
        color_matrix_1: common.color_matrix_1,
        calibration_illuminant1: common.calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: maker.serial_number,
        color_space: maker.color_space,
        lens_info: maker.lens_info,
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

/// Detect Olympus `IIRS` two-field interlaced 12-bit MSB-packed strips (e.g. C-5060WZ):
/// `ceil(height / 2)` even rows split by `RowsPerStrip`, followed by `floor(height / 2)`
/// odd rows split by `RowsPerStrip`, where each strip matches exact `rows * row_bytes`
/// and the two-field layout differs from a single progressive strip sequence.
fn try_collect_iirs_interlaced<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    raw_ifd: &ParsedIfd,
    width: u32,
    height: u32,
    offsets: &[u64],
    counts: &[u64],
) -> ImgResult<Option<(Vec<StripChunk>, Vec<StripChunk>)>> {
    if height < 2 || !width.is_multiple_of(2) || offsets.len() < 2 || offsets.len() != counts.len()
    {
        return Ok(None);
    }
    let Some(rps_u64) = ctx.optional_tag_u64(raw_ifd, TAG_ROWS_PER_STRIP)? else {
        return Ok(None);
    };
    let Ok(rps) = u32::try_from(rps_u64) else {
        return Ok(None);
    };
    if rps == 0 || rps >= height {
        return Ok(None);
    }
    let even_rows = height.div_ceil(2);
    let odd_rows = height / 2;
    let even_n = even_rows.div_ceil(rps) as usize;
    let odd_n = odd_rows.div_ceil(rps) as usize;
    if even_n + odd_n != offsets.len() || even_rows.is_multiple_of(rps) {
        return Ok(None);
    }
    let row_bytes = (u64::from(width) / 2)
        .checked_mul(3)
        .ok_or_else(|| ImgError::overflow("orf_iirs_row_bytes", None, None))?;
    let total_raw = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(2);

    let check_field =
        |base: usize, n: usize, field_rows: u32| -> ImgResult<Option<Vec<StripChunk>>> {
            let mut out = Vec::with_capacity(n);
            let mut rem = field_rows;
            for i in 0..n {
                let rows = rem.min(rps);
                let want = row_bytes.saturating_mul(u64::from(rows));
                if counts[base + i] != want {
                    return Ok(None);
                }
                validate_raw_chunk(
                    offsets[base + i],
                    counts[base + i],
                    &ChunkBoundsSpec {
                        header_bytes: ctx.header_bytes,
                        source_len: ctx.source_len,
                        expected_raw_bytes: u64::from(width)
                            .saturating_mul(u64::from(rows))
                            .saturating_mul(2),
                        total_image_raw_bytes: total_raw,
                        is_compressed: false,
                    },
                    ctx.budget,
                )?;
                out.push(StripChunk {
                    offset: offsets[base + i],
                    byte_count: counts[base + i],
                    rows,
                });
                rem -= rows;
            }
            Ok(Some(out))
        };

    let Some(even) = check_field(0, even_n, even_rows)? else {
        return Ok(None);
    };
    let Some(odd) = check_field(even_n, odd_n, odd_rows)? else {
        return Ok(None);
    };
    Ok(Some((even, odd)))
}

fn read_olympus_exif_meta<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut TiffWalk,
) -> ImgResult<OlympusMakerMeta> {
    let is_prefix = ctx.source_len.is_none();
    let exif_ifd = match read_exif_ifd(ctx, walk) {
        Ok(Some(ifd)) => ifd,
        Ok(None) => return Ok(OlympusMakerMeta::default()),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }) if is_prefix => return Ok(OlympusMakerMeta::default()),
        Err(err) => return Err(err),
    };

    let mut out = if let Some(mn_tag) = exif_ifd.raw_tags.get(&TAG_MAKER_NOTE) {
        match parse_olympus_makernote_tag(ctx, mn_tag, walk) {
            Ok(m) => m,
            Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                ..
            }) if is_prefix => OlympusMakerMeta::default(),
            Err(err) => return Err(err),
        }
    } else {
        OlympusMakerMeta::default()
    };

    if out.serial_number.is_none() {
        out.serial_number = read_bounded_ascii(
            ctx,
            &exif_ifd,
            TAG_EXIF_BODY_SERIAL,
            MAX_OLY_SERIAL_BYTES,
            "ORF EXIF BodySerialNumber",
        )?;
    }
    if out.color_space.is_none()
        && let Some(cs) = ctx.optional_tag_u64(&exif_ifd, TAG_EXIF_COLOR_SPACE)?
        && matches!(cs, 1 | 2 | 0xFFFF)
    {
        out.color_space = Some(cs as u16);
    }
    if out.lens_info.is_none() {
        out.lens_info = read_exif_lens_spec(
            ctx,
            &exif_ifd,
            TAG_EXIF_LENS_SPEC,
            "ORF EXIF LensSpecification",
        )?;
    }
    Ok(out)
}

fn parse_olympus_makernote_tag<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    mn_tag: &RawTagEntry,
    walk: &mut TiffWalk,
) -> ImgResult<OlympusMakerMeta> {
    if mn_tag.payload_bytes < 10 {
        return Ok(OlympusMakerMeta::default());
    }
    let mn_off = mn_tag.out_of_line_offset;
    let mn_len = mn_tag.payload_bytes;
    let mn_end = mn_off
        .checked_add(mn_len)
        .ok_or_else(|| ImgError::overflow("orf_makernote_end", Some(mn_off), Some(mn_len)))?;
    if mn_off < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "ORF MakerNote offset overlaps TIFF header",
            Some(mn_off),
            ctx.header_bytes,
            mn_off,
        ));
    }
    if let Some(total) = ctx.source_len
        && mn_end > total
    {
        return Err(ImgError::malformed_bounds(
            "ORF MakerNote extends past container length",
            Some(mn_off),
            total,
            mn_end,
        ));
    }

    let head_len = usize::try_from(mn_len.min(16)).unwrap_or(16);
    let mut head = [0u8; 16];
    ctx.source.read_exact_at(mn_off, &mut head[..head_len])?;

    if &head[..6] == b"OLYMP\0" {
        let ver = read_u16_from(&head[6..8], ctx.big_endian);
        if ver != 1 {
            return Ok(OlympusMakerMeta::default());
        }
        return parse_legacy_olymp_makernote(ctx, mn_off + 8, walk);
    }

    let (hdr_len, be, expected_ver) = if head_len >= 12 && &head[..8] == b"OLYMPUS\0" {
        let be = match &head[8..10] {
            b"II" => false,
            b"MM" => true,
            _ => {
                return Err(ImgError::malformed(
                    "invalid Olympus MakerNote byte order",
                    Some(mn_off + 8),
                ));
            }
        };
        (12u64, be, 3u16)
    } else if head_len >= 16 && &head[..12] == b"OM SYSTEM\0\0\0" {
        let be = match &head[12..14] {
            b"II" => false,
            b"MM" => true,
            _ => {
                return Err(ImgError::malformed(
                    "invalid OM System MakerNote byte order",
                    Some(mn_off + 12),
                ));
            }
        };
        (16u64, be, 4u16)
    } else {
        return Ok(OlympusMakerMeta::default());
    };

    let ver_off = (hdr_len - 2) as usize;
    let version = read_u16_from(&head[ver_off..ver_off + 2], be);
    if version != expected_ver {
        return Err(ImgError::unsupported(
            format!("unsupported Olympus MakerNote version {version} (expected {expected_ver})"),
            Some(mn_off + ver_off as u64),
        ));
    }

    let sub = SubSliceSource::new(ctx.source, mn_off, mn_len);
    let mn_ctx = TiffReaderCtx {
        source: &sub as &dyn ByteSource,
        header_bytes: hdr_len,
        source_len: Some(mn_len),
        big_endian: be,
        is_bigtiff: false,
        budget: ctx.budget,
    };
    ctx.budget.check_depth(2)?;
    let mut guard = CycleGuard::new(4, 16);
    guard.visit_offset(hdr_len)?;
    let mn_ifd = mn_ctx.read_ifd(hdr_len, &mut walk.total_entries, &mut walk.metadata_bytes)?;

    let mut out = OlympusMakerMeta::default();
    if let Some(eq_off) = resolve_oly_subifd(&mn_ctx, &mn_ifd, TAG_OLY_EQUIPMENT)? {
        ctx.budget.check_depth(3)?;
        guard.visit_offset(eq_off)?;
        let eq = mn_ctx.read_ifd(eq_off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
        out.serial_number = read_bounded_ascii(
            &mn_ctx,
            &eq,
            TAG_OLY_SERIAL_NUMBER,
            MAX_OLY_SERIAL_BYTES,
            "ORF Equipment SerialNumber",
        )?;
        let f_min = mn_ctx.optional_tag_u64(&eq, TAG_OLY_MIN_FOCAL)?;
        let f_max = mn_ctx.optional_tag_u64(&eq, TAG_OLY_MAX_FOCAL)?;
        if let (Some(f0), Some(f1)) = (f_min, f_max)
            && (f0 > 0 || f1 > 0)
        {
            let ap = |tag: u16| -> ImgResult<f32> {
                match mn_ctx.optional_tag_u64(&eq, tag)? {
                    Some(v) if (1..=8192).contains(&v) => Ok(((v as f64) / 512.0).exp2() as f32),
                    _ => Ok(0.0),
                }
            };
            out.lens_info = Some([
                f0 as f32,
                f1 as f32,
                ap(TAG_OLY_MAX_AP_MIN_FOCAL)?,
                ap(TAG_OLY_MAX_AP_MAX_FOCAL)?,
            ]);
        }
    }

    if let Some(cs_off) = resolve_oly_subifd(&mn_ctx, &mn_ifd, TAG_OLY_CAMERA_SETTINGS)? {
        ctx.budget.check_depth(3)?;
        guard.visit_offset(cs_off)?;
        let cs = mn_ctx.read_ifd(cs_off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
        if let Some(v) = mn_ctx.optional_tag_u64(&cs, TAG_OLY_COLOR_SPACE)? {
            out.color_space = match v {
                0 => Some(1), // sRGB
                1 => Some(2), // Adobe RGB
                _ => None,
            };
        }
    }

    if let Some(ip_off) = resolve_oly_subifd(&mn_ctx, &mn_ifd, TAG_OLY_IMAGE_PROCESSING)? {
        ctx.budget.check_depth(3)?;
        guard.visit_offset(ip_off)?;
        let ip = mn_ctx.read_ifd(ip_off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
        if let Some(entry) = ip.raw_tags.get(&TAG_OLY_BLACK_LEVEL_2) {
            let vals = mn_ctx.read_tag_u64_vec(entry)?;
            if vals.len() >= 4 {
                out.black_level = Some([
                    vals[0] as f32,
                    vals[1] as f32,
                    vals[2] as f32,
                    vals[3] as f32,
                ]);
            }
        }
        if let Some(entry) = ip.raw_tags.get(&TAG_OLY_VALID_BITS) {
            let vals = mn_ctx.read_tag_u64_vec(entry)?;
            if let Some(&v) = vals.first()
                && v > 0
            {
                out.valid_bits = Some(v);
            }
        }
        if let Some(entry) = ip.raw_tags.get(&TAG_OLY_WB_RB_LEVELS) {
            let vals = mn_ctx.read_tag_u64_vec(entry)?;
            if vals.len() >= 4 {
                let g = 0.5 * (vals[2] as f32 + vals[3] as f32);
                out.as_shot_neutral = wb_rgb_gains_to_neutral(vals[0] as f32, g, vals[1] as f32);
            } else if vals.len() >= 2 {
                out.as_shot_neutral =
                    wb_rgb_gains_to_neutral(vals[0] as f32, 256.0, vals[1] as f32);
            }
        }
        let first_u32 = |tag: u16| -> ImgResult<Option<u32>> {
            let Some(entry) = ip.raw_tags.get(&tag) else {
                return Ok(None);
            };
            let vals = mn_ctx.read_tag_u64_vec(entry)?;
            let Some(&v) = vals.first() else {
                return Ok(None);
            };
            Ok(Some(u32::try_from(v).map_err(|_| {
                ImgError::malformed("ORF ImageProcessing crop value exceeds u32", None)
            })?))
        };
        if let (Some(cl), Some(ct), Some(cw), Some(ch)) = (
            first_u32(TAG_OLY_CROP_LEFT)?,
            first_u32(TAG_OLY_CROP_TOP)?,
            first_u32(TAG_OLY_CROP_WIDTH)?,
            first_u32(TAG_OLY_CROP_HEIGHT)?,
        ) && cw > 0
            && ch > 0
        {
            out.crop = Some([cl, ct, cw, ch]);
        }
    }

    Ok(out)
}

fn resolve_oly_subifd<S: ByteSource + ?Sized>(
    mn_ctx: &TiffReaderCtx<'_, S>,
    mn_ifd: &ParsedIfd,
    tag: u16,
) -> ImgResult<Option<u64>> {
    let Some(entry) = mn_ifd.raw_tags.get(&tag) else {
        return Ok(None);
    };
    let off = if entry.field_type == TIFF_TYPE_UNDEFINED && entry.payload_bytes > 4 {
        entry.out_of_line_offset
    } else {
        match mn_ctx.optional_tag_u64(mn_ifd, tag)? {
            Some(v) => v,
            None => return Ok(None),
        }
    };
    if off < mn_ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "Olympus MakerNote sub-IFD offset overlaps MakerNote header",
            Some(off),
            mn_ctx.header_bytes,
            off,
        ));
    }
    Ok(Some(off))
}

fn parse_legacy_olymp_makernote<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd_off: u64,
    walk: &mut TiffWalk,
) -> ImgResult<OlympusMakerMeta> {
    let mut guard = CycleGuard::new(2, 8);
    guard.visit_offset(ifd_off)?;
    let ifd = ctx.read_ifd(ifd_off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
    let mut out = OlympusMakerMeta::default();
    if let Some(entry) = ifd.raw_tags.get(&TAG_OLY_LEGACY_BLACK_LEVEL) {
        let vals = ctx.read_tag_u64_vec(entry)?;
        if vals.len() >= 4 {
            out.black_level = Some([
                vals[0] as f32,
                vals[1] as f32,
                vals[2] as f32,
                vals[3] as f32,
            ]);
        }
    }
    if let (Some(re), Some(be)) = (
        ifd.raw_tags.get(&TAG_OLY_LEGACY_RED_BALANCE),
        ifd.raw_tags.get(&TAG_OLY_LEGACY_BLUE_BALANCE),
    ) {
        let rv = ctx.read_tag_u64_vec(re)?;
        let bv = ctx.read_tag_u64_vec(be)?;
        if let (Some(&r), Some(&b)) = (rv.first(), bv.first()) {
            out.as_shot_neutral = wb_rgb_gains_to_neutral(r as f32, 256.0, b as f32);
        }
    }
    Ok(out)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn orf_predict(left: i32, up: i32, nw: i32) -> i32 {
    // For valid 12/14-bit samples (`0..=16383`), `|dl_s * du_s| <= 16383^2 < i32::MAX`, so
    // `dl_s * du_s < 0` is equivalent to `(left < nw && nw < up) || (up < nw && nw < left)`.
    // Wrapping arithmetic keeps speculative deferred-check rows panic-free on corrupt input;
    // the first out-of-range sample is always flagged and re-decoded via `decode_orf_row_slow`.
    let dl_s = left.wrapping_sub(nw);
    let du_s = up.wrapping_sub(nw);
    let dl = dl_s.wrapping_abs();
    let du = du_s.wrapping_abs();
    let sum = left.wrapping_add(up);
    let p_bet = core::hint::select_unpredictable(dl.max(du) > 32, sum.wrapping_sub(nw), sum >> 1);
    let p_out = core::hint::select_unpredictable(dl > du, left, up);
    core::hint::select_unpredictable(dl_s.wrapping_mul(du_s) < 0, p_bet, p_out)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn orf_next_nb(mag: u32, c2: usize) -> u32 {
    let ns = core::hint::select_unpredictable(c2 < 3, 2u32, 0u32);
    // `mag | 3` matches `mag.leading_zeros()` for `mag >= 2` and forces `bit_len = 2` for
    // `mag in 0..=1`, where `2 - ns <= 2 <= 2 + ns` still clamps identically to `2 + ns`.
    let bit_len = 32 - (mag | 3).leading_zeros();
    (bit_len - ns).clamp(2 + ns, 16)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn decode_orf_delta(
    br: &mut MsbBitReader<'_>,
    c0: &mut u32,
    c1: &mut i32,
    c2: &mut u32,
) -> ImgResult<i32> {
    let nb = orf_next_nb(*c0, *c2 as usize);

    let (buf, left) = br.peek_buf(ORF_MAX_BITS_PER_PIXEL as u32);
    let (sign, low, mag) = if left >= ORF_MAX_BITS_PER_PIXEL as u32 {
        let sign = (buf >> 63) as i32;
        let low = ((buf >> 61) & 3) as i32;
        let rem = buf << 3;
        let z = rem.leading_zeros();
        if z < 12 {
            let mid = ((rem << (z + 1)) >> (64 - nb)) as u32;
            br.consume(4 + z + nb);
            (sign, low, (z << nb) | mid)
        } else {
            let esc = 16 - nb;
            let high = if esc > 0 {
                (((rem << 12) >> (64 - esc)) as u32) >> 1
            } else {
                0
            };
            let mid = ((rem << (12 + esc)) >> (64 - nb)) as u32;
            br.consume(ORF_MAX_BITS_PER_PIXEL as u32);
            (sign, low, (high << nb) | mid)
        }
    } else {
        let sign = i32::from(br.read_bit()?);
        let low = br.read_bits(2)? as i32;
        let mut high = 0u32;
        while high < 12 && br.read_bit()? == 0 {
            high += 1;
        }
        if high == 12 {
            high = br.read_bits((16 - nb) as u8)? >> 1;
        }
        let mid = br.read_bits(nb as u8)?;
        (sign, low, (high << nb) | mid)
    };

    let diff_hi = ((mag as i32) ^ (-sign)).saturating_add(*c1);
    *c0 = mag;
    *c1 = diff_hi.saturating_mul(3).saturating_add(*c1) >> 5;
    *c2 = if mag > 16 { 0 } else { c2.saturating_add(1) };
    Ok((diff_hi << 2) | low)
}

#[cold]
#[inline(never)]
fn decode_orf_row_slow(
    br: &mut MsbBitReader<'_>,
    prev: Option<&[u16]>,
    cur: &mut [u16],
    max_val: i32,
    base_offset: u64,
) -> ImgResult<()> {
    let mut c0 = [0u32; 2];
    let mut c1 = [0i32; 2];
    let mut c2 = [0u32; 2];
    let mut left = [0i32; 2];
    let mut nw = [0i32; 2];
    let width = cur.len();

    if let Some(up_row) = prev {
        for col in 0..width {
            let p = col & 1;
            let delta = decode_orf_delta(br, &mut c0[p], &mut c1[p], &mut c2[p])?;
            let up = i32::from(up_row[col]);
            let pred = if col < 2 {
                up
            } else {
                orf_predict(left[p], up, nw[p])
            };
            let sample = pred.saturating_add(delta);
            if sample < 0 || sample > max_val {
                return Err(ImgError::malformed(
                    format!("ORF compressed sample {sample} out of range 0..={max_val}"),
                    Some(base_offset),
                ));
            }
            cur[col] = sample as u16;
            left[p] = sample;
            nw[p] = up;
        }
    } else {
        for (col, slot) in cur.iter_mut().enumerate() {
            let p = col & 1;
            let delta = decode_orf_delta(br, &mut c0[p], &mut c1[p], &mut c2[p])?;
            let sample = left[p].saturating_add(delta);
            if sample < 0 || sample > max_val {
                return Err(ImgError::malformed(
                    format!("ORF compressed sample {sample} out of range 0..={max_val}"),
                    Some(base_offset),
                ));
            }
            *slot = sample as u16;
            left[p] = sample;
        }
    }
    Ok(())
}

/// Top-aligned MSB bit reader with mask-free idempotent refill (`56 <= bl <= 63`) for ORF rows
/// that have at least `width * 4 + 8` unread bytes remaining in `data`.
#[cfg(not(target_arch = "wasm32"))]
struct OrfFastBits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bl: u32,
}

#[cfg(not(target_arch = "wasm32"))]
impl OrfFastBits<'_> {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn refill(&mut self) {
        let chunk = &self.data[self.pos..self.pos + 8];
        let word = u64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let bl = self.bl & 63;
        self.buf |= word >> bl;
        self.pos += ((63 - bl) >> 3) as usize;
        self.bl = bl | 56;
    }

    #[cold]
    #[inline(never)]
    fn step_cold(&mut self, nb: u32) -> (i32, i32, u32) {
        self.refill();
        let buf = self.buf;
        let sign_mask = (buf as i64 >> 63) as i32;
        let low = ((buf >> 61) & 3) as i32;
        let rem = buf << 3;
        let z = (rem | (1u64 << 51)).leading_zeros();
        if z < 12 {
            let need = 4 + z + nb;
            let top = (rem >> (67 - need)) as u32;
            self.buf = buf << need;
            self.bl -= need;
            (sign_mask, low, (z.wrapping_sub(1) << nb).wrapping_add(top))
        } else {
            let esc = 16 - nb;
            let high = if esc > 0 {
                (((rem << 12) >> (64 - esc)) as u32) >> 1
            } else {
                0
            };
            let mid = ((rem << (12 + esc)) >> (64 - nb)) as u32;
            self.buf = buf << ORF_MAX_BITS_PER_PIXEL;
            self.bl -= ORF_MAX_BITS_PER_PIXEL as u32;
            (sign_mask, low, (high << nb) | mid)
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn decode_delta(&mut self, nb: &mut u32, c1: &mut i32, c2: &mut usize) -> i32 {
        let k = *nb;
        let buf = self.buf;
        let rem = buf << 3;
        let z = (rem | (1u64 << 51)).leading_zeros();
        let need = 4 + z + k;
        let (sign_mask, low, mag) = if (z < 12) & (need <= self.bl) {
            // `rem` has `z` leading zeros, a `1` stop bit, then `k` bits of `mid`,
            // so `rem >> (67 - need) == (1 << k) + mid` (`need in 6..=31`).
            let top = (rem >> (67 - need)) as u32;
            self.buf = buf << need;
            self.bl -= need;
            (
                (buf as i64 >> 63) as i32,
                ((buf >> 61) & 3) as i32,
                (z.wrapping_sub(1) << k).wrapping_add(top),
            )
        } else {
            self.step_cold(k)
        };
        // `mag < 12 * 2^16 = 786_432` and `|c1| < 85_000` by invariant, so `i32` cannot overflow.
        let bias = *c1;
        let diff_hi = ((mag as i32) ^ sign_mask) + bias;
        *c1 = (diff_hi * 3 + bias) >> 5;
        let nc2 = core::hint::select_unpredictable(mag > 16, 0, *c2 + 1);
        *c2 = nc2;
        *nb = orf_next_nb(mag, nc2);
        (diff_hi << 2) | low
    }
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn decode_orf_row(
    br: &mut MsbBitReader<'_>,
    prev: Option<&[u16]>,
    cur: &mut [u16],
    max_val: i32,
    base_offset: u64,
) -> ImgResult<()> {
    decode_orf_row_slow(br, prev, cur, max_val, base_offset)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn decode_orf_row(
    br: &mut MsbBitReader<'_>,
    prev: Option<&[u16]>,
    cur: &mut [u16],
    max_val: i32,
    base_offset: u64,
) -> ImgResult<()> {
    let width = cur.len();
    let Some(up_row) = prev else {
        return decode_orf_row_slow(br, None, cur, max_val, base_offset);
    };
    let (init_pos, init_buf, init_bl) = br.state();
    let data = br.data();
    // Each pixel consumes at most 31 bits (< 4 bytes); ensure `pos + 8 <= data.len()` for every
    // refill in the row (plus `max_val` is `2^bits - 1` so `bad |= sample as u32` is exact).
    let Some(need_bytes) = width.checked_mul(4).and_then(|n| n.checked_add(16)) else {
        return decode_orf_row_slow(br, Some(up_row), cur, max_val, base_offset);
    };
    if width < 2
        || up_row.len() < width
        || init_bl > 63
        || data.len().saturating_sub(init_pos) < need_bytes
    {
        return decode_orf_row_slow(br, Some(up_row), cur, max_val, base_offset);
    }

    let mut fb = OrfFastBits {
        data,
        pos: init_pos,
        buf: init_buf,
        bl: init_bl,
    };
    let (mut nb0, mut c1_0, mut c2_0) = (4u32, 0i32, 0usize);
    let (mut nb1, mut c1_1, mut c2_1) = (4u32, 0i32, 0usize);

    fb.refill();
    let d0 = fb.decode_delta(&mut nb0, &mut c1_0, &mut c2_0);
    let d1 = fb.decode_delta(&mut nb1, &mut c1_1, &mut c2_1);
    let mut nw0 = i32::from(up_row[0]);
    let mut nw1 = i32::from(up_row[1]);
    let mut l0 = nw0.wrapping_add(d0);
    let mut l1 = nw1.wrapping_add(d1);
    cur[0] = l0 as u16;
    cur[1] = l1 as u16;
    let mut bad = (l0 as u32) | (l1 as u32);

    let (up_quads, up_rem) = up_row[2..width].as_chunks::<4>();
    let (cur_quads, cur_rem) = cur[2..width].as_chunks_mut::<4>();
    for (uq, cq) in up_quads.iter().zip(cur_quads.iter_mut()) {
        fb.refill();
        let da = fb.decode_delta(&mut nb0, &mut c1_0, &mut c2_0);
        let db = fb.decode_delta(&mut nb1, &mut c1_1, &mut c2_1);
        let dc = fb.decode_delta(&mut nb0, &mut c1_0, &mut c2_0);
        let dd = fb.decode_delta(&mut nb1, &mut c1_1, &mut c2_1);

        let u0 = i32::from(uq[0]);
        let u1 = i32::from(uq[1]);
        l0 = orf_predict(l0, u0, nw0).wrapping_add(da);
        l1 = orf_predict(l1, u1, nw1).wrapping_add(db);
        let u2 = i32::from(uq[2]);
        let u3 = i32::from(uq[3]);
        let s0 = l0;
        let s1 = l1;
        l0 = orf_predict(l0, u2, u0).wrapping_add(dc);
        l1 = orf_predict(l1, u3, u1).wrapping_add(dd);
        nw0 = u2;
        nw1 = u3;
        bad |= (s0 as u32) | (s1 as u32) | (l0 as u32) | (l1 as u32);
        *cq = [s0 as u16, s1 as u16, l0 as u16, l1 as u16];
    }

    if !cur_rem.is_empty() {
        fb.refill();
        for (i, (&u, slot)) in up_rem.iter().zip(cur_rem.iter_mut()).enumerate() {
            let up = i32::from(u);
            let s = if (i & 1) == 0 {
                let d = fb.decode_delta(&mut nb0, &mut c1_0, &mut c2_0);
                l0 = orf_predict(l0, up, nw0).wrapping_add(d);
                nw0 = up;
                l0
            } else {
                let d = fb.decode_delta(&mut nb1, &mut c1_1, &mut c2_1);
                l1 = orf_predict(l1, up, nw1).wrapping_add(d);
                nw1 = up;
                l1
            };
            bad |= s as u32;
            *slot = s as u16;
        }
    }

    if bad > max_val as u32 {
        return decode_orf_row_slow(br, Some(up_row), cur, max_val, base_offset);
    }
    let masked = if fb.bl == 0 {
        0
    } else {
        fb.buf & (!0u64 << (64 - fb.bl))
    };
    br.set_state(fb.pos, masked, fb.bl);
    Ok(())
}

fn check_orf_preamble(src: &[u8], base_offset: u64) -> ImgResult<()> {
    if src.len() < ORF_PREAMBLE_LEN {
        return Err(ImgError::malformed_bounds(
            "ORF compressed strip shorter than 7-byte preamble",
            Some(base_offset),
            ORF_PREAMBLE_LEN as u64,
            src.len() as u64,
        ));
    }
    let pre = &src[..ORF_PREAMBLE_LEN];
    if pre != ORF_PREAMBLE_V1 && pre != ORF_PREAMBLE_V0 {
        return Err(ImgError::malformed(
            "unsupported or malformed ORF compressed 7-byte preamble",
            Some(base_offset),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct OrfStripRoi {
    full_w: usize,
    strip_rows: usize,
    local_y0: usize,
    local_y1: usize,
    rx: usize,
    rw: usize,
    max_val: i32,
}

fn decode_orf_compressed_slice(
    src: &[u8],
    base_offset: u64,
    spec: OrfStripRoi,
    dst: &mut [u16],
) -> ImgResult<()> {
    check_orf_preamble(src, base_offset)?;
    let mut br = MsbBitReader::new(&src[ORF_PREAMBLE_LEN..], "ORF compressed");
    let w = spec.full_w;
    if spec.local_y0 == 0 && spec.rx == 0 && spec.rw == w {
        for row in 0..spec.local_y1 {
            let (before, after) = dst.split_at_mut(row * w);
            let cur = &mut after[..w];
            let prev = (row >= 2).then(|| &before[(row - 2) * w..(row - 1) * w]);
            decode_orf_row(&mut br, prev, cur, spec.max_val, base_offset)?;
        }
    } else {
        let mut prev_rows = [vec![0u16; w], vec![0u16; w]];
        let mut cur = vec![0u16; w];
        for row in 0..spec.local_y1 {
            let prev = (row >= 2).then_some(prev_rows[row & 1].as_slice());
            decode_orf_row(&mut br, prev, &mut cur, spec.max_val, base_offset)?;
            if row >= spec.local_y0 {
                let d0 = (row - spec.local_y0) * spec.rw;
                dst[d0..d0 + spec.rw].copy_from_slice(&cur[spec.rx..spec.rx + spec.rw]);
            }
            std::mem::swap(&mut prev_rows[row & 1], &mut cur);
        }
    }
    if spec.local_y1 == spec.strip_rows {
        let rem = br.remaining_bytes();
        let (buf, left) = br.peek_buf(0);
        // Real Olympus / OM System firmware exhausts the strip to the exact byte and pads
        // the final 0..=7 bits with 1-bits (or 0-bits on V0 streams).
        let pad_ok = rem == 0 && (left == 0 || buf == 0 || buf == (u64::MAX << (64 - left)));
        if !pad_ok {
            return Err(ImgError::malformed(
                "ORF compressed strip contains unexpected trailing bytes or padding bits",
                Some(base_offset),
            ));
        }
    }
    Ok(())
}

/// Stream a compressed ORF strip in bounded chunks so partial-height ROIs stop reading
/// once `spec.local_y1` rows have been decoded instead of fetching the entire strip.
fn decode_orf_compressed_streamed(
    source: &dyn ByteSource,
    strip: StripChunk,
    spec: OrfStripRoi,
    dst: &mut [u16],
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let max_row_bytes = spec
        .full_w
        .saturating_mul(ORF_MAX_BITS_PER_PIXEL)
        .div_ceil(8)
        .saturating_add(16);
    let chunk_cap = ORF_ROI_STREAM_CHUNK.max(max_row_bytes.saturating_mul(2));
    if strip.byte_count <= chunk_cap as u64 {
        let buf = read_chunk_bytes(source, strip.offset, strip.byte_count, budget)?;
        return decode_orf_compressed_slice(&buf, strip.offset, spec, dst);
    }

    let mut pre = [0u8; ORF_PREAMBLE_LEN];
    source.read_exact_at(strip.offset, &mut pre)?;
    check_orf_preamble(&pre, strip.offset)?;

    budget.check_alloc_bytes(chunk_cap as u64)?;
    let mut win = vec![0u8; chunk_cap];
    let mut start = 0usize;
    let mut end = 0usize;
    let mut bit_off = 0u32; // sub-byte offset (0..8) within win[start]
    let mut file_pos = strip.offset + ORF_PREAMBLE_LEN as u64;
    let file_end = strip.offset + strip.byte_count;

    let w = spec.full_w;
    let mut prev_rows = [vec![0u16; w], vec![0u16; w]];
    let mut cur = vec![0u16; w];

    for row in 0..spec.local_y1 {
        if end - start < max_row_bytes && file_pos < file_end {
            if start > 0 {
                win.copy_within(start..end, 0);
                end -= start;
                start = 0;
            }
            let want = (chunk_cap - end).min((file_end - file_pos) as usize);
            source.read_exact_at(file_pos, &mut win[end..end + want])?;
            end += want;
            file_pos += want as u64;
        }
        let mut br = MsbBitReader::new(&win[start..end], "ORF compressed");
        if bit_off > 0 {
            let _ = br.read_bits(bit_off as u8)?;
        }
        let prev = (row >= 2).then_some(prev_rows[row & 1].as_slice());
        decode_orf_row(&mut br, prev, &mut cur, spec.max_val, strip.offset)?;
        let (_, bits_left) = br.peek_buf(0);
        let rem_whole = br.remaining_bytes();
        let rem_sub = bits_left & 7;
        let keep_bytes = rem_whole + usize::from(rem_sub != 0);
        start = end - keep_bytes;
        bit_off = if rem_sub == 0 { 0 } else { 8 - rem_sub };
        if row >= spec.local_y0 {
            let d0 = (row - spec.local_y0) * spec.rw;
            dst[d0..d0 + spec.rw].copy_from_slice(&cur[spec.rx..spec.rx + spec.rw]);
        }
        std::mem::swap(&mut prev_rows[row & 1], &mut cur);
    }
    Ok(())
}

fn decode_interlaced_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    even: &[StripChunk],
    odd: &[StripChunk],
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let field_roi = |parity: u32| -> Option<Region> {
        let first_y = if (roi.y & 1) == parity {
            roi.y
        } else {
            roi.y.saturating_add(1)
        };
        if first_y >= roi.y_end() {
            return None;
        }
        let last_y = roi.y_end() - 1;
        let last_y = if (last_y & 1) == parity {
            last_y
        } else {
            last_y - 1
        };
        Some(Region {
            x: roi.x,
            y: first_y / 2,
            w: roi.w,
            h: (last_y - first_y) / 2 + 1,
        })
    };

    let even_roi = field_roi(0);
    let odd_roi = field_roi(1);
    let even_spans = even_roi.map_or_else(Vec::new, |r| {
        intersecting_strips(even.iter().map(|s| s.rows), r)
    });
    let odd_spans = odd_roi.map_or_else(Vec::new, |r| {
        intersecting_strips(odd.iter().map(|s| s.rows), r)
    });

    let row_bytes = (u64::from(full_w) / 2) * 3;
    let span_bytes = |sps: &[super::StripSpan]| {
        sum_byte_counts(sps.iter().map(|sp| u64::from(sp.iy1 - sp.iy0) * row_bytes))
    };
    let roi_payload = span_bytes(&even_spans).saturating_add(span_bytes(&odd_spans));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;

    let max_rows = even_spans
        .iter()
        .chain(odd_spans.iter())
        .map(|sp| sp.iy1 - sp.iy0)
        .max()
        .unwrap_or(0);
    let per_scratch = u64::from(max_rows) * (row_bytes + u64::from(full_w) * 2);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(per_scratch))?;

    let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
    let rw = roi.w as usize;
    let rx = roi.x as usize;
    let fw = full_w as usize;

    let mut decode_field = |parity: u32, strips: &[StripChunk], spans: &[super::StripSpan]| {
        for sp in spans {
            let s = strips[sp.idx];
            let skip = u64::from(sp.iy0 - sp.strip_y0) * row_bytes;
            let nrows = sp.iy1 - sp.iy0;
            let len = u64::from(nrows) * row_bytes;
            let buf = read_chunk_bytes(dctx.source, s.offset + skip, len, dctx.budget)?;
            let mut dec = Vec::with_capacity(fw * (nrows as usize));
            unpack_packed_rows(
                &buf,
                fw,
                nrows as usize,
                RawPackFormat::Packed12Be,
                row_bytes as usize,
                &mut dec,
            )?;
            for lr in 0..nrows {
                let dst_y = ((sp.iy0 + lr) * 2 + parity - roi.y) as usize;
                let s0 = (lr as usize) * fw + rx;
                let d0 = dst_y * rw;
                out[d0..d0 + rw].copy_from_slice(&dec[s0..s0 + rw]);
            }
        }
        Ok::<(), ImgError>(())
    };
    decode_field(0, even, &even_spans)?;
    decode_field(1, odd, &odd_spans)?;
    Ok(out)
}

fn decode_mixed_region(
    dctx: DecodeCtx<'_>,
    full_w: u32,
    strips: &[(StripChunk, OrfStripMode)],
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let spans = intersecting_strips(strips.iter().map(|(s, _)| s.rows), roi);
    let max_row_bytes = (full_w as usize)
        .saturating_mul(ORF_MAX_BITS_PER_PIXEL)
        .div_ceil(8)
        .saturating_add(16);
    let stream_cap = ORF_ROI_STREAM_CHUNK.max(max_row_bytes.saturating_mul(2)) as u64;
    let roll_bytes = u64::from(full_w).saturating_mul(6);

    let use_stream = |sp: &super::StripSpan, s: StripChunk, m: OrfStripMode| {
        matches!(m, OrfStripMode::Compressed)
            && (sp.iy1 - sp.strip_y0) < s.rows
            && s.byte_count > stream_cap
    };

    // Only pre-charge non-streamed strips; streamed partial-height ROIs are metered per chunk
    // by `MeteredSource` so tight ROI `max_bytes_read` budgets succeed without over-charging.
    let min_payload = sum_byte_counts(spans.iter().map(|sp| {
        let (s, m) = strips[sp.idx];
        if use_stream(sp, s, m) {
            ORF_PREAMBLE_LEN as u64
        } else {
            s.byte_count
        }
    }));
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(min_payload))?;

    let max_scratch = spans
        .iter()
        .map(|sp| {
            let (s, m) = strips[sp.idx];
            match m {
                OrfStripMode::Packed(_) => s
                    .byte_count
                    .saturating_add(u64::from(full_w) * u64::from(s.rows) * 2),
                OrfStripMode::Compressed if use_stream(sp, s, m) => {
                    stream_cap.saturating_add(roll_bytes)
                }
                OrfStripMode::Compressed => s.byte_count.saturating_add(roll_bytes),
            }
        })
        .max()
        .unwrap_or(0);

    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_scratch, dctx.budget)
    } else {
        1
    };
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_scratch.saturating_mul(workers as u64)))?;

    let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
    let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
    let mut bands = split_row_bands(&mut out, roi.w as usize, &heights);
    let max_val = i32::from(dctx.mask);

    let run_one = |i: usize, dst: &mut [u16]| -> ImgResult<()> {
        let sp = spans[i];
        let (s, mode) = strips[sp.idx];
        match mode {
            OrfStripMode::Packed(pack) => {
                let buf = read_chunk_bytes(dctx.source, s.offset, s.byte_count, dctx.budget)?;
                let stride = pack.min_row_bytes(full_w)?;
                let mut dec = Vec::with_capacity((full_w as usize) * (s.rows as usize));
                unpack_packed_rows(
                    &buf,
                    full_w as usize,
                    s.rows as usize,
                    pack,
                    stride,
                    &mut dec,
                )?;
                copy_strip_rows(&dec, full_w as usize, sp, roi, dctx.mask, dst);
                Ok(())
            }
            OrfStripMode::Compressed => {
                let spec = OrfStripRoi {
                    full_w: full_w as usize,
                    strip_rows: s.rows as usize,
                    local_y0: (sp.iy0 - sp.strip_y0) as usize,
                    local_y1: (sp.iy1 - sp.strip_y0) as usize,
                    rx: roi.x as usize,
                    rw: roi.w as usize,
                    max_val,
                };
                if use_stream(&sp, s, mode) {
                    decode_orf_compressed_streamed(dctx.source, s, spec, dst, dctx.budget)
                } else {
                    let buf = dctx.borrow_chunk(s.offset, s.byte_count)?;
                    decode_orf_compressed_slice(&buf, s.offset, spec, dst)
                }
            }
        }
    };

    if workers > 1
        && let Some(exec_fn) = dctx.exec.executor
    {
        for (chunk_idx, band_chunk) in bands.chunks_mut(workers).enumerate() {
            let base = chunk_idx * workers;
            exec_fn(band_chunk, &|local, dst| run_one(base + local, dst))?;
        }
    } else {
        for (i, dst) in bands.iter_mut().enumerate() {
            run_one(i, dst)?;
        }
    }
    Ok(out)
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &OrfPlan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let (samples, seek_tier) = match &plan.encoding {
        OrfEncoding::Packed(strips) => (
            decode_packed_strips_region(dctx, meta.width, meta.height, strips, roi)?,
            SeekTier::TierBStrip1D,
        ),
        OrfEncoding::Interlaced12Be { even, odd } => (
            decode_interlaced_region(dctx, meta.width, even, odd, roi)?,
            SeekTier::TierBStrip1D,
        ),
        OrfEncoding::Mixed(strips) => {
            let tier = if strips.len() > 1 {
                SeekTier::TierBStrip1D
            } else {
                SeekTier::TierCSequential
            };
            (decode_mixed_region(dctx, meta.width, strips, roi)?, tier)
        }
        OrfEncoding::Ljpeg(strips) => {
            let tier = if strips.len() > 1 {
                SeekTier::TierBStrip1D
            } else {
                SeekTier::TierCSequential
            };
            (
                decode_ljpeg_strips_region(dctx, meta.width, meta.height, strips, roi)?,
                tier,
            )
        }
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
    plan: OrfPlan,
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
    plan: &OrfPlan,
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

    fn push_bits(bits: &mut Vec<bool>, val: u32, n: u32) {
        for i in (0..n).rev() {
            bits.push(((val >> i) & 1) != 0);
        }
    }

    fn pack_bits(bits: &[bool], pad_bytes: usize) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8) + pad_bytes];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                out[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        out
    }

    fn ref_predict(left: i32, up: i32, nw: i32) -> i32 {
        let dl = (left - nw).abs();
        let du = (up - nw).abs();
        if (left < nw && nw < up) || (up < nw && nw < left) {
            if dl > 32 || du > 32 {
                left + up - nw
            } else {
                (left + up) >> 1
            }
        } else if dl > du {
            left
        } else {
            up
        }
    }

    #[test]
    fn orf_fast_row_matches_slow_and_reports_first_oob_sample() {
        let vals = [0, 1, 31, 32, 33, 64, 65, 2000, 4095, 16383];
        for &l in &vals {
            for &u in &vals {
                for &nw in &vals {
                    assert_eq!(orf_predict(l, u, nw), ref_predict(l, u, nw));
                }
            }
        }
        for c2 in 0..=5usize {
            let ns = if c2 < 3 { 2u32 } else { 0u32 };
            for mag in (0..=1024u32).chain([16383, 65535, 65536, 786_431, u32::MAX]) {
                let bl = 32 - mag.leading_zeros();
                let want = (2 + ns).max(bl.saturating_sub(ns)).min(16);
                assert_eq!(orf_next_nb(mag, c2), want);
            }
        }

        // Encode synthetic rows of even & odd widths (including a z == 12 escape symbol) and
        // verify fast decode matches slow decode bit-for-bit, including exact reader state.
        for width in [2usize, 3, 5, 6, 7, 13, 24] {
            let mut bits = Vec::new();
            let mut c0 = [0u32; 2];
            let mut c2 = [0usize; 2];
            for col in 0..width {
                let p = col & 1;
                let nb = orf_next_nb(c0[p], c2[p]);
                let sign = if col < 2 { 0 } else { (col & 1) as u32 };
                let low = (col % 4) as u32;
                push_bits(&mut bits, sign, 1);
                push_bits(&mut bits, low, 2);
                let mag = if col == 4 && nb < 16 {
                    // z == 12 escape: 12 zeros, (16 - nb) bits with high = 1 (shifted left by 1), mid = 3.
                    push_bits(&mut bits, 0, 12);
                    let esc = 16 - nb;
                    let raw_esc = 2u32 & ((1u32 << esc) - 1);
                    push_bits(&mut bits, raw_esc, esc);
                    push_bits(&mut bits, 3, nb);
                    ((raw_esc >> 1) << nb) | 3
                } else {
                    let z = ((col * 3) % 5) as u32;
                    let mid = (col as u32) & ((1u32 << nb) - 1);
                    push_bits(&mut bits, 0, z);
                    push_bits(&mut bits, 1, 1);
                    push_bits(&mut bits, mid, nb);
                    (z << nb) | mid
                };
                c0[p] = mag;
                c2[p] = if mag > 16 { 0 } else { c2[p] + 1 };
            }
            let data = pack_bits(&bits, width * 4 + 32);
            let up: Vec<u16> = (0..width)
                .map(|i| (2000 + ((i * 19) % 97)) as u16)
                .collect();
            let mut fast = vec![0u16; width];
            let mut slow = vec![0u16; width];
            let mut br_f = MsbBitReader::new(&data, "ORF compressed");
            let mut br_s = MsbBitReader::new(&data, "ORF compressed");
            decode_orf_row(&mut br_f, Some(&up), &mut fast, 4095, 77).unwrap();
            decode_orf_row_slow(&mut br_s, Some(&up), &mut slow, 4095, 77).unwrap();
            assert_eq!(fast, slow, "width={width}");
            let (pf, _, blf) = br_f.state();
            let (ps, _, bls) = br_s.state();
            assert_eq!(pf * 8 - blf as usize, ps * 8 - bls as usize);
        }

        // Out-of-range sample in fast path must fall back and report the exact same error as slow.
        let mut bits = Vec::new();
        for _ in 0..8 {
            push_bits(&mut bits, 0, 1);
            push_bits(&mut bits, 3, 2);
            push_bits(&mut bits, 0, 11);
            push_bits(&mut bits, 1, 1);
            push_bits(&mut bits, 15, 4);
        }
        let data = pack_bits(&bits, 64);
        let up = vec![4090u16; 8];
        let mut fast = vec![0u16; 8];
        let mut slow = vec![0u16; 8];
        let mut br_f = MsbBitReader::new(&data, "ORF compressed");
        let mut br_s = MsbBitReader::new(&data, "ORF compressed");
        let ef = decode_orf_row(&mut br_f, Some(&up), &mut fast, 4095, 99).unwrap_err();
        let es = decode_orf_row_slow(&mut br_s, Some(&up), &mut slow, 4095, 99).unwrap_err();
        assert_eq!(ef.to_string(), es.to_string());
    }
}
