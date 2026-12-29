//! Clean-room Fujifilm RAF container inspector and decoder.
//!
//! Supports:
//! - 108-byte RAF header (`"FUJIFILMCCD-RAW "` at `0..16`, camera string at `28..60`,
//!   JPEG offset/length at `84..92`, CFA header offset/length at `92..100`, CFA payload
//!   offset/length at `100..108`) plus optional `RAFCompression` `u32` BE at `108..112`
//!   (`0` = uncompressed, `2` = lossless compressed, `3` = lossy/near-lossless
//!   compressed X-Trans `0x4953`; `3` on 2×2 Bayer returns `UnsupportedFeature`).
//! - Big-endian CFA header TLV records: `0x0100` (`RawImageFullSize`), `0x0121`
//!   (`RawImageSize`), `0x0110` (`RawImageCropTopLeft`), `0x0111` (`RawImageCroppedSize`),
//!   `0x0131` (`XTransLayout`, 36 bytes `0=R, 1=G, 2=B` stored in reverse row-major order
//!   `raw[35 - i]`), and `0x2FF0` / `0x2000` (`WB_GRGBLevels` / `WB_GRGBLevelsAuto`).
//! - Optional bounded header-only embedded JPEG `APP1` `Exif\0\0` / `FUJIFILM` MakerNote
//!   extraction (`Make`, `Model`, `Orientation`, `ColorSpace`, `BlackLevel`, `WhiteLevel`,
//!   `AsShotNeutral`, `DefaultCrop`, `0x0010` serial, `0x1400`/`0x1403`/`0x140B` dynamic
//!   range, `0x1404..=0x1407` lens info, `0xF00A`/`0xF00E`), plus optional embedded TIFF
//!   `FujiIFD` (`0xF000`). Non-JPEG previews are skipped after a 2-byte `SOI` peek.
//! - CFA payload either as an embedded TIFF container (`II*\0`/`MM\0*`, supporting
//!   uncompressed/packed `Compression` 1/32769, LJPEG-92 `Compression` 7, and Fuji
//!   compressed `Compression` 65000 or `RAFCompression=2`/`3` with `Compression` 1),
//!   a direct `RAFCompression=2`/`3` `0x4953` compressed stream, or raw unpacked 16-bit LE /
//!   packed 14-bit LE / packed 12-bit LE Bayer or 6×6 X-Trans data.
//! - Clean-room table-free Fujifilm `0x4953` (`"IS"`) compressed profiles:
//!   16-byte BE header (`signature=0x4953`, `version=1` lossless or `version=0` lossy
//!   `RAFCompression=3`, `raw_type=16` X-Trans or `raw_type=0` 2×2 Bayer, `raw_bits` in
//!   `8..=16`, `raw_height`, `raw_rounded_width`, `raw_width`, `block_size`,
//!   `blocks_in_row`, `total_lines` with `raw_height == 6 * total_lines`) followed by
//!   `blocks_in_row` BE `u32` vertical-strip byte counts (zero-padded to a 16-byte
//!   boundary), an optional per-block 16-byte-aligned `total_lines`-byte quantization
//!   table for `version=0` lossy streams, and independent MSB-first 6-row macro-line
//!   strips using 41-context (`q_point = [q, 0x12+3q, 0x43+5q, 0x114+7q, max_val]`,
//!   `min_value = 0x40`, `max_bits = 4 * raw_bits`, escape at `3 * raw_bits - 1` leading
//!   zeros) even/odd gradient-adaptive prediction and Golomb-Rice coding. Both the 6×6
//!   X-Trans profile (`block_size % 6 == 0`, lossless `RAFCompression=2` verified on X-T2
//!   and X-S10, and 4-slot near-lossless `RAFCompression=3` verified on X-S10) and the
//!   2×2 Bayer lossless profile (`block_size % 4 == 0`, shared-G 6-row lag-4 rolling-line
//!   scan with `ry % 3` contexts, verified on GFX 50S) reuse `FujiLineRing`. Lossy
//!   `RAFCompression=3` on 2×2 Bayer returns `UnsupportedFeature` (not yet verified on a
//!   real CC0-1.0 sample).
//! - Seekable ROI decoding (`decode_roi`) skipping non-intersecting raw rows, TIFF strips,
//!   and compressed horizontal/vertical strips, shifting both Bayer and 6×6 X-Trans CFA
//!   phases accurately, plus budget-capped parallel strip/block dispatch.

use libimg_core::{
    BitDepth, CfaPattern, ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier,
};
use libimg_io::{ByteSource, CycleGuard, SafeCursor, SliceSource};

use crate::dng::{
    ParsedIfd, TiffReaderCtx, map_xtrans_black_level_36, read_chunk_bytes, read_u16_from,
    read_u32_from,
};
use crate::unpack::{RawMosaicBuffer, RawPackFormat, XTransPattern, unpack_packed_rows};

use super::{
    COMPRESSION_FUJI_RAF, COMPRESSION_JPEG, COMPRESSION_PACKED_RAW, COMPRESSION_UNCOMPRESSED,
    CachedSpanSource, CameraRawFormat, CameraRawMetadata, ChunkBoundsSpec, CommonMeta, CropRect,
    DecodeCtx, MsbBitReader, PartialCrop, RAF_MAGIC, RATIO_CHECK_MIN_BYTES, RawExec, RawPlan,
    RawPlanKind, Region, StripChunk, SubSliceSource, TAG_AS_SHOT_NEUTRAL, TAG_BITS_PER_SAMPLE,
    TAG_BLACK_LEVEL, TAG_COMPRESSION, TAG_EXIF_COLOR_SPACE, TAG_EXIF_IFD, TAG_IMAGE_LENGTH,
    TAG_IMAGE_WIDTH, TAG_MAKE, TAG_MAKER_NOTE, TAG_MODEL, TAG_WHITE_LEVEL, TYPE_IFD, TYPE_LONG,
    alloc_px_count, build_mosaic, check_mosaic_bytes, collect_strips, decode_ljpeg_strips_region,
    decode_packed_strips_region, intersecting_strips, parse_embedded_ifd, parse_orientation,
    read_active_area_ifd, read_bounded_ascii, read_cfa_pattern, read_common_meta,
    read_jpeg_app1_exif_tiff, read_partial_crop_ifd, select_pack_format, select_raw_ifd,
    shift_cfa_for_crop, split_row_bands, validate_active_area, validate_bit_depth,
    validate_default_crop, validate_raw_chunk, walk_tiff_ifds_seeded, wb_rgb_gains_to_neutral,
};

const RAF_HEADER_LEN: u64 = 108;
const TAG_RAF_FULL_SIZE: u16 = 0x0100;
const TAG_RAF_CROP_TOP_LEFT: u16 = 0x0110;
const TAG_RAF_CROPPED_SIZE: u16 = 0x0111;
const TAG_RAF_IMAGE_SIZE: u16 = 0x0121;
const TAG_RAF_XTRANS_LAYOUT: u16 = 0x0131;
const TAG_RAF_WB_AUTO: u16 = 0x2000;
const TAG_RAF_WB_GRGB: u16 = 0x2FF0;

// Embedded TIFF FujiIFD (0xF000) and EXIF / FUJIFILM MakerNote tag IDs.
const TAG_FUJI_IFD: u16 = 0xF000;
const TAG_FUJI_RAW_WIDTH: u16 = 0xF001;
const TAG_FUJI_RAW_HEIGHT: u16 = 0xF002;
const TAG_FUJI_BITS_PER_SAMPLE: u16 = 0xF003;
const TAG_FUJI_STRIP_OFFSETS: u16 = 0xF007;
const TAG_FUJI_STRIP_BYTE_COUNTS: u16 = 0xF008;
const TAG_FUJI_BLACK_LEVEL: u16 = 0xF00A;
const TAG_FUJI_WB_GRB: u16 = 0xF00E;
const TAG_FUJI_MN_SERIAL: u16 = 0x0010;
const TAG_FUJI_MN_DYNAMIC_RANGE: u16 = 0x1400;
const TAG_FUJI_MN_DEV_DYNAMIC_RANGE: u16 = 0x1403;
const TAG_FUJI_MN_MIN_FOCAL: u16 = 0x1404;
const TAG_FUJI_MN_MAX_FOCAL: u16 = 0x1405;
const TAG_FUJI_MN_MAX_AP_MIN: u16 = 0x1406;
const TAG_FUJI_MN_MAX_AP_MAX: u16 = 0x1407;
const TAG_FUJI_MN_AUTO_DYNAMIC_RANGE: u16 = 0x140B;

const MAX_FUJI_MN_IFDS: u32 = 4;
const MAX_FUJI_SERIAL_BYTES: u64 = 128;
const MAX_FUJI_BLACK_ENTRIES: u64 = 36;

// Fujifilm 0x4953 ("IS") compressed stream constants.
const FUJI_COMP_HEADER_LEN: u64 = 16;
const FUJI_COMP_SIGNATURE: u16 = 0x4953;
const FUJI_COMP_VERSION_LOSSY: u8 = 0;
const FUJI_COMP_VERSION_LOSSLESS: u8 = 1;
const FUJI_COMP_RAW_TYPE_BAYER: u8 = 0;
const FUJI_COMP_RAW_TYPE_XTRANS: u8 = 16;
const FUJI_MACRO_ROWS: u32 = 6;
const FUJI_GRAD_CONTEXTS: usize = 41;
const FUJI_MIN_VALUE: u32 = 0x40;
const FUJI_COMP_HEADER_ALIGN: u64 = 16;
const FUJI_MAX_TRAILING_PAD_BYTES: usize = 15;
const FUJI_LOSSY_SLOTS: usize = 4;

#[derive(Clone, Copy)]
struct FujiBlockChunk {
    /// Byte offset relative to `RafPlan::cfa_offset`.
    offset: u64,
    byte_count: u64,
}

struct FujiCompressedStrip {
    rows: u32,
    block_size: u32,
    total_lines: u32,
    raw_bits: u8,
    blocks: Vec<FujiBlockChunk>,
    /// Optional per-block macro-line quantization table (`blocks.len() * total_lines` bytes)
    /// for `version == 0` (`RAFCompression=3`) lossy streams.
    q_table: Option<Vec<u8>>,
}

impl FujiCompressedStrip {
    #[inline]
    fn block_q_table(&self, bx: usize) -> Option<&[u8]> {
        let tl = self.total_lines as usize;
        self.q_table
            .as_deref()
            .map(|qt| &qt[bx * tl..(bx + 1) * tl])
    }
}

struct FujiCompressedPlan {
    strips: Vec<FujiCompressedStrip>,
    base_cfa: CfaPattern,
}

pub(super) struct RafPlan {
    sensor_w: u32,
    sensor_h: u32,
    crop: Option<CropRect>,
    cfa_offset: u64,
    cfa_length: u64,
    encoding: RafEncoding,
}

impl RafPlan {
    pub(super) fn payload_bytes(&self) -> u64 {
        match &self.encoding {
            RafEncoding::Raw(_) => self.cfa_length,
            RafEncoding::TiffPacked(strips) => {
                super::sum_byte_counts(strips.iter().map(|(s, _)| s.byte_count))
            }
            RafEncoding::TiffLjpeg(strips) => {
                super::sum_byte_counts(strips.iter().map(|s| s.byte_count))
            }
            RafEncoding::Compressed(cp) => super::sum_byte_counts(
                cp.strips
                    .iter()
                    .flat_map(|s| s.blocks.iter().map(|b| b.byte_count)),
            ),
        }
    }
}

enum RafEncoding {
    Raw(RawPackFormat),
    TiffPacked(Vec<(StripChunk, RawPackFormat)>),
    TiffLjpeg(Vec<StripChunk>),
    Compressed(FujiCompressedPlan),
}

#[derive(Default)]
struct RafCfaHeader {
    entry_count: u32,
    full_size: Option<(u32, u32)>,
    image_size: Option<(u32, u32)>,
    crop_top_left: Option<(u32, u32)>,
    cropped_size: Option<(u32, u32)>,
    xtrans: Option<XTransPattern>,
    wb_grgb: Option<[f32; 3]>,
    wb_auto: Option<[f32; 3]>,
}

enum FujiBlackLevel {
    Quad([f32; 4]),
    Grid36(Box<[f32; 36]>),
}

impl FujiBlackLevel {
    fn resolve(self, base_xp: Option<XTransPattern>, crop_top: u32) -> [f32; 4] {
        match self {
            Self::Quad(q) => q,
            Self::Grid36(grid) => {
                let mut q =
                    map_xtrans_black_level_36(&*grid, base_xp.unwrap_or(XTransPattern::STANDARD));
                if (crop_top & 1) != 0 {
                    q.swap(1, 2);
                }
                q
            }
        }
    }
}

#[derive(Default)]
struct FujiIfdMeta {
    width: Option<u32>,
    height: Option<u32>,
    bps: Option<u64>,
    strip_offset: Option<u64>,
    strip_byte_count: Option<u64>,
    black_level: Option<FujiBlackLevel>,
    as_shot_neutral: Option<[f32; 3]>,
}

#[derive(Default)]
struct FujiExifMeta {
    make: Option<String>,
    model: Option<String>,
    orientation: Option<u16>,
    color_space: Option<u16>,
    black_level: Option<FujiBlackLevel>,
    white_level: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    serial_number: Option<String>,
    dynamic_range: Option<u16>,
    lens_info: Option<[f32; 4]>,
    dng_crop: Option<PartialCrop>,
}

struct ParsedRafPayload {
    sensor_w: u32,
    sensor_h: u32,
    bit_depth: BitDepth,
    base_cfa: CfaPattern,
    base_xtrans: Option<XTransPattern>,
    compression: u32,
    encoding: RafEncoding,
    frames: u32,
    chunks_inspected: u32,
    tiff_meta: Option<CommonMeta>,
    fuji_ifd: FujiIfdMeta,
    active_area: Option<[u32; 4]>,
    dng_crop: Option<PartialCrop>,
}

pub(super) fn inspect<S: ByteSource + ?Sized>(
    source: &S,
    hdr_prefix: [u8; 8],
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let source_len = source.len();
    if let Some(len) = source_len
        && len < RAF_HEADER_LEN
    {
        return Err(ImgError::malformed_bounds(
            "Fujifilm RAF container smaller than 108-byte header",
            Some(0),
            RAF_HEADER_LEN,
            len,
        ));
    }
    let mut hdr = [0u8; RAF_HEADER_LEN as usize];
    hdr[..8].copy_from_slice(&hdr_prefix);
    source.read_exact_at(8, &mut hdr[8..])?;
    if &hdr[0..16] != RAF_MAGIC {
        return Err(ImgError::malformed(
            "invalid Fujifilm RAF magic (expected \"FUJIFILMCCD-RAW \")",
            Some(0),
        ));
    }

    let model_raw = hdr[28..60].split(|&b| b == 0).next().unwrap_or(&[]);
    let model_str = String::from_utf8_lossy(model_raw).trim().to_owned();
    let header_model = (!model_str.is_empty()).then_some(model_str);

    let jpeg_off = u64::from(u32::from_be_bytes([hdr[84], hdr[85], hdr[86], hdr[87]]));
    let jpeg_len = u64::from(u32::from_be_bytes([hdr[88], hdr[89], hdr[90], hdr[91]]));
    let meta_off = u64::from(u32::from_be_bytes([hdr[92], hdr[93], hdr[94], hdr[95]]));
    let meta_len = u64::from(u32::from_be_bytes([hdr[96], hdr[97], hdr[98], hdr[99]]));
    let cfa_off = u64::from(u32::from_be_bytes([hdr[100], hdr[101], hdr[102], hdr[103]]));
    let cfa_len = u64::from(u32::from_be_bytes([hdr[104], hdr[105], hdr[106], hdr[107]]));

    if jpeg_len > 0 {
        validate_raf_section(
            "JPEG preview",
            jpeg_off,
            jpeg_len,
            source_len,
            false,
            budget,
        )?;
    }
    if meta_len < 4 {
        return Err(ImgError::malformed_bounds(
            "RAF CFA header length must be at least 4 bytes",
            Some(96),
            4,
            meta_len,
        ));
    }
    validate_raf_section("CFA header", meta_off, meta_len, source_len, true, budget)?;
    budget.check_metadata_bytes(meta_len)?;
    if cfa_len == 0 {
        return Err(ImgError::malformed(
            "RAF CFA payload length must be non-zero",
            Some(104),
        ));
    }
    validate_raf_section("CFA payload", cfa_off, cfa_len, source_len, true, budget)?;

    // Optional RAFCompression u32 BE at offset 108..112 when no section starts before 112.
    let min_section = [
        (jpeg_len > 0).then_some(jpeg_off),
        Some(meta_off),
        Some(cfa_off),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or(RAF_HEADER_LEN);
    let mut raf_comp = None;
    if min_section >= 112 && source_len.is_none_or(|len| len >= 112) {
        let mut comp_buf = [0u8; 4];
        source.read_exact_at(108, &mut comp_buf)?;
        let code = u32::from_be_bytes(comp_buf);
        raf_comp = Some(code);
    }

    let meta_buf = read_chunk_bytes(source, meta_off, meta_len, budget)?;
    let cfa_hdr = parse_cfa_header(&meta_buf, budget)?;
    let hdr_dims = cfa_hdr.full_size.or(cfa_hdr.image_size);
    if let Some((w, h)) = hdr_dims {
        check_mosaic_bytes(w, h, budget)?;
    }

    // Peek CFA payload head to detect an embedded TIFF container (`II*\0` / `MM\0*`).
    // Skip the peek when uncompressed `cfa_len` already matches an exact raw packed/unpacked
    // geometry for the declared CFA header dimensions: this avoids both misclassifying raw
    // pixel bytes starting with `II*\0`/`MM\0*` and double-reading `cfa_off..+8` on decode.
    let is_raf_lossy = raf_comp == Some(3);
    let is_raf_compressed = matches!(raf_comp, Some(2 | 3));
    let matches_exact_raw = !is_raf_compressed
        && hdr_dims.is_some_and(|(w, h)| select_raf_raw_pack(w, h, cfa_len).is_ok());
    let mut peeked_probe: Option<[u8; 8]> = None;
    let mut is_embedded_tiff = None;
    if cfa_len >= 8 && !matches_exact_raw {
        let mut probe = [0u8; 8];
        match source.read_exact_at(cfa_off, &mut probe) {
            Ok(()) => {
                match &probe[0..4] {
                    [b'I', b'I', 0x2A, 0x00] => is_embedded_tiff = Some((false, probe)),
                    [b'M', b'M', 0x00, 0x2A] => is_embedded_tiff = Some((true, probe)),
                    _ => {}
                }
                peeked_probe = Some(probe);
            }
            Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                ..
            }) if source_len.is_none() => {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::UnexpectedEof,
                    message: "RAF CFA payload starts past prefix".to_owned(),
                    offset: Some(cfa_off),
                });
            }
            Err(err) => return Err(err),
        }
    }

    let mut total_meta_bytes = meta_len;
    let mut total_entries = cfa_hdr.entry_count;
    let parsed = if let Some((big_endian, probe)) = is_embedded_tiff {
        inspect_embedded_tiff(
            source,
            EmbeddedTiffSpec {
                cfa_off,
                cfa_len,
                big_endian,
                probe,
                is_raf_compressed,
                is_raf_lossy,
            },
            &cfa_hdr,
            &mut total_entries,
            &mut total_meta_bytes,
            budget,
        )?
    } else if is_raf_compressed {
        let (sw, sh) = hdr_dims.ok_or_else(|| {
            ImgError::malformed(
                "RAF CFA header missing RawImageFullSize (0x0100) / RawImageSize (0x0121)",
                Some(meta_off),
            )
        })?;
        let raw_bytes = check_mosaic_bytes(sw, sh, budget)?;
        let (cfa, xp) = match cfa_hdr.xtrans {
            Some(xp) => (CfaPattern::XTrans6x6, Some(xp)),
            None => (CfaPattern::Rggb, None),
        };
        let sub = SubSliceSource::new(source, cfa_off, cfa_len);
        let probe_slice = peeked_probe.as_ref().map_or(&[][..], |p| &p[..]);
        let cached = CachedSpanSource::new(&sub, 0, probe_slice);
        let strip = parse_fuji_compressed_strip(
            &cached,
            FujiStripSpec {
                offset: 0,
                byte_count: cfa_len,
                expected_w: sw,
                expected_h: sh,
                total_image_raw_bytes: raw_bytes,
                is_xtrans: cfa == CfaPattern::XTrans6x6,
                is_lossy: is_raf_lossy,
            },
            &mut total_meta_bytes,
            budget,
        )?;
        let bd = validate_bit_depth(u64::from(strip.raw_bits), "RAF")?;
        let n_blocks = strip.blocks.len() as u64;
        budget.check_tile_count(n_blocks)?;
        ParsedRafPayload {
            sensor_w: sw,
            sensor_h: sh,
            bit_depth: bd,
            base_cfa: cfa,
            base_xtrans: xp,
            compression: if is_raf_lossy { 3 } else { 2 },
            encoding: RafEncoding::Compressed(FujiCompressedPlan {
                strips: vec![strip],
                base_cfa: cfa,
            }),
            frames: 1,
            chunks_inspected: u32::try_from(n_blocks).unwrap_or(u32::MAX),
            tiff_meta: None,
            fuji_ifd: FujiIfdMeta::default(),
            active_area: None,
            dng_crop: None,
        }
    } else {
        let (sw, sh) = hdr_dims.ok_or_else(|| {
            ImgError::malformed(
                "RAF CFA header missing RawImageFullSize (0x0100) / RawImageSize (0x0121)",
                Some(meta_off),
            )
        })?;
        check_mosaic_bytes(sw, sh, budget)?;
        let pack = select_raf_raw_pack(sw, sh, cfa_len)?;
        let bd = pack.bit_depth()?;
        let (cfa, xp) = match cfa_hdr.xtrans {
            Some(xp) => (CfaPattern::XTrans6x6, Some(xp)),
            None => (CfaPattern::Rggb, None),
        };
        ParsedRafPayload {
            sensor_w: sw,
            sensor_h: sh,
            bit_depth: bd,
            base_cfa: cfa,
            base_xtrans: xp,
            compression: 1,
            encoding: RafEncoding::Raw(pack),
            frames: 1,
            chunks_inspected: 1,
            tiff_meta: None,
            fuji_ifd: FujiIfdMeta::default(),
            active_area: None,
            dng_crop: None,
        }
    };

    let sensor_w = parsed.sensor_w;
    let sensor_h = parsed.sensor_h;
    let sensor_raw_bytes = check_mosaic_bytes(sensor_w, sensor_h, budget)?;
    let crop = match (cfa_hdr.crop_top_left, cfa_hdr.cropped_size) {
        (Some((top, left)), Some((ch, cw))) => {
            if cw == 0 || ch == 0 {
                return Err(ImgError::malformed(
                    "RAF cropped dimensions must be non-zero",
                    None,
                ));
            }
            let right = left
                .checked_add(cw)
                .ok_or_else(|| ImgError::overflow("raf_crop_right", None, None))?;
            let bottom = top
                .checked_add(ch)
                .ok_or_else(|| ImgError::overflow("raf_crop_bottom", None, None))?;
            if right > sensor_w || bottom > sensor_h {
                return Err(ImgError::malformed(
                    format!(
                        "RAF crop ({left},{top})+{cw}x{ch} exceeds sensor {sensor_w}x{sensor_h}"
                    ),
                    None,
                ));
            }
            let c = CropRect {
                left,
                top,
                width: cw,
                height: ch,
            };
            if left != 0 || top != 0 || cw != sensor_w || ch != sensor_h {
                let crop_bytes = check_mosaic_bytes(cw, ch, budget)?;
                budget.check_alloc_bytes(sensor_raw_bytes.saturating_add(crop_bytes))?;
            }
            Some(c)
        }
        _ => None,
    };

    let (out_w, out_h) = match crop {
        Some(c) => (c.width, c.height),
        None => (sensor_w, sensor_h),
    };
    let (cfa_pattern, xtrans_pattern) = match crop {
        Some(c) => shift_cfa_for_crop(parsed.base_cfa, parsed.base_xtrans, c)?,
        None => (parsed.base_cfa, parsed.base_xtrans),
    };

    // Optional bounded JPEG APP1 EXIF / FUJIFILM MakerNote scan (never loads full preview).
    let jpeg_disjoint = jpeg_len >= 4
        && !ranges_overlap(jpeg_off, jpeg_len, meta_off, meta_len)
        && !ranges_overlap(jpeg_off, jpeg_len, cfa_off, cfa_len);
    let exif = if jpeg_disjoint {
        read_jpeg_app1_exif(
            source,
            jpeg_off,
            jpeg_len,
            source_len.is_none(),
            &mut total_entries,
            &mut total_meta_bytes,
            budget,
        )?
    } else {
        FujiExifMeta::default()
    };

    let active_area = validate_active_area(parsed.active_area, out_w, out_h, "Fujifilm RAF")?;
    let default_crop = validate_default_crop(
        parsed.dng_crop.or(exif.dng_crop),
        None,
        active_area,
        (out_w, out_h),
        "Fujifilm RAF",
        "FujiCrop",
    )?;

    let raf_wb = cfa_hdr
        .wb_grgb
        .or(cfa_hdr.wb_auto)
        .or(parsed.fuji_ifd.as_shot_neutral)
        .or(exif.as_shot_neutral);
    let tm = parsed.tiff_meta;
    let make = tm
        .as_ref()
        .and_then(|m| m.make.clone())
        .or(exif.make)
        .or_else(|| Some("FUJIFILM".to_owned()));
    let model = tm
        .as_ref()
        .and_then(|m| m.model.clone())
        .or(header_model)
        .or(exif.model);
    let unique_camera_model = tm.as_ref().and_then(|m| m.unique_camera_model.clone());
    let orientation = tm.as_ref().and_then(|m| m.orientation).or(exif.orientation);
    // Embedded TIFF/DNG 50714/50717 quads follow DNG's ActiveArea-anchored convention
    // (relative to the cropped/shifted CFA origin), so keep unshifted.
    let crop_top = crop.map_or(0, |c| c.top);
    let black_level = tm.as_ref().and_then(|m| m.black_level).or_else(|| {
        parsed
            .fuji_ifd
            .black_level
            .or(exif.black_level)
            .map(|bl| bl.resolve(parsed.base_xtrans, crop_top))
    });
    let white_level = tm.as_ref().and_then(|m| m.white_level).or(exif.white_level);
    let as_shot_neutral = tm.as_ref().and_then(|m| m.as_shot_neutral).or(raf_wb);
    let color_matrix_1 = tm.as_ref().and_then(|m| m.color_matrix_1);
    let calibration_illuminant1 = tm.as_ref().and_then(|m| m.calibration_illuminant1);

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Raf,
        width: out_w,
        height: out_h,
        bit_depth: parsed.bit_depth,
        cfa_pattern,
        xtrans_pattern,
        compression: parsed.compression,
        make,
        model,
        unique_camera_model,
        orientation,
        black_level,
        white_level,
        as_shot_neutral,
        color_matrix_1,
        calibration_illuminant1,
        active_area,
        default_crop,
        serial_number: exif.serial_number,
        color_space: exif.color_space,
        lens_info: exif.lens_info,
        contrast_curve: None,
        dynamic_range: exif.dynamic_range,
        estimated_live_bytes: sensor_raw_bytes,
        metadata_bytes: total_meta_bytes,
        frames: parsed.frames,
        chunks_inspected: parsed.chunks_inspected,
    };
    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Raf(RafPlan {
            sensor_w,
            sensor_h,
            crop,
            cfa_offset: cfa_off,
            cfa_length: cfa_len,
            encoding: parsed.encoding,
        }),
    })
}

#[inline]
fn ranges_overlap(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    a_off < b_off.saturating_add(b_len) && b_off < a_off.saturating_add(a_len)
}

struct EmbeddedTiffSpec {
    cfa_off: u64,
    cfa_len: u64,
    big_endian: bool,
    probe: [u8; 8],
    is_raf_compressed: bool,
    is_raf_lossy: bool,
}

fn inspect_embedded_tiff<S: ByteSource + ?Sized>(
    source: &S,
    spec: EmbeddedTiffSpec,
    cfa_hdr: &RafCfaHeader,
    total_entries: &mut u32,
    total_meta_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<ParsedRafPayload> {
    budget.check_depth(1)?;
    let ver = read_u16_from(&spec.probe[2..4], spec.big_endian);
    if ver != 42 {
        return Err(ImgError::malformed(
            format!("invalid RAF embedded TIFF version {ver}"),
            Some(spec.cfa_off + 2),
        ));
    }
    let first_ifd = u64::from(read_u32_from(&spec.probe[4..8], spec.big_endian));
    let sub = SubSliceSource::new(source, spec.cfa_off, spec.cfa_len);
    let ctx = TiffReaderCtx {
        source: &sub as &dyn ByteSource,
        header_bytes: 8,
        source_len: Some(spec.cfa_len),
        big_endian: spec.big_endian,
        is_bigtiff: false,
        budget,
    };
    // Seed depth=1 (embedded inside RAF) and prior CFA-header entry/metadata totals
    // so cumulative recursion, IFD-entry, and metadata budgets apply during the walk.
    let mut walk = walk_tiff_ifds_seeded(&ctx, first_ifd, 1, *total_entries, *total_meta_bytes)?;
    let fuji_ifd = read_optional_fuji_ifd(&ctx, &mut walk)?;
    *total_entries = walk.total_entries;
    *total_meta_bytes = walk.metadata_bytes;

    let selected = select_raw_ifd(
        &ctx,
        &walk,
        &[
            COMPRESSION_FUJI_RAF,
            COMPRESSION_PACKED_RAW,
            COMPRESSION_JPEG,
        ],
    );
    let (raw_idx, use_fuji_strip) = match selected {
        Ok(idx) => (idx, false),
        Err(_) if fuji_ifd.strip_offset.is_some() && fuji_ifd.strip_byte_count.is_some() => {
            (0, true)
        }
        Err(err) => return Err(err),
    };
    let raw_ifd = &walk.ifds[raw_idx].1;
    let ifd0 = walk.ifd0();

    let hdr_dims = cfa_hdr.full_size.or(cfa_hdr.image_size);
    let tw = ctx
        .optional_tag_u64(raw_ifd, TAG_IMAGE_WIDTH)?
        .and_then(|v| u32::try_from(v).ok())
        .or(fuji_ifd.width);
    let th = ctx
        .optional_tag_u64(raw_ifd, TAG_IMAGE_LENGTH)?
        .and_then(|v| u32::try_from(v).ok())
        .or(fuji_ifd.height);
    let (sw, sh) = match (tw, th, hdr_dims) {
        (Some(w), Some(h), _) => (w, h),
        (_, _, Some(d)) => d,
        _ => {
            return Err(ImgError::malformed(
                "RAF embedded TIFF missing ImageWidth/ImageLength",
                Some(spec.cfa_off),
            ));
        }
    };
    let raw_bytes = check_mosaic_bytes(sw, sh, budget)?;
    let explicit_bps = ctx
        .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
        .or(fuji_ifd.bps);
    let mut bd = validate_bit_depth(explicit_bps.unwrap_or(14), "RAF")?;
    let (cfa, xp) = if let Some(xp) = cfa_hdr.xtrans {
        (CfaPattern::XTrans6x6, Some(xp))
    } else {
        read_cfa_pattern(&ctx, raw_ifd, ifd0, true)?
    };

    let comp = ctx
        .optional_tag_u64(raw_ifd, TAG_COMPRESSION)?
        .unwrap_or(COMPRESSION_UNCOMPRESSED);
    let gather_strips = |is_compressed: bool| -> ImgResult<Vec<StripChunk>> {
        if use_fuji_strip {
            let offset = fuji_ifd.strip_offset.unwrap_or(0);
            let byte_count = fuji_ifd.strip_byte_count.unwrap_or(0);
            validate_raw_chunk(
                offset,
                byte_count,
                &ChunkBoundsSpec {
                    header_bytes: 8,
                    source_len: Some(spec.cfa_len),
                    expected_raw_bytes: raw_bytes,
                    total_image_raw_bytes: raw_bytes,
                    is_compressed,
                },
                budget,
            )?;
            Ok(vec![StripChunk {
                offset,
                byte_count,
                rows: sh,
            }])
        } else {
            collect_strips(&ctx, raw_ifd, sw, sh, raw_bytes, is_compressed)
        }
    };

    let is_fuji_comp = comp == COMPRESSION_FUJI_RAF
        || (spec.is_raf_compressed && comp == COMPRESSION_UNCOMPRESSED);
    let (enc, reported_comp, chunks) = if is_fuji_comp {
        let strips = gather_strips(true)?;
        let is_xtrans = cfa == CfaPattern::XTrans6x6;
        let mut parsed_strips = Vec::with_capacity(strips.len());
        let mut total_blocks = 0u64;
        let mut stream_bits: Option<u8> = None;
        for s in strips {
            let ps = parse_fuji_compressed_strip(
                &sub,
                FujiStripSpec {
                    offset: s.offset,
                    byte_count: s.byte_count,
                    expected_w: sw,
                    expected_h: s.rows,
                    total_image_raw_bytes: raw_bytes,
                    is_xtrans,
                    is_lossy: spec.is_raf_lossy,
                },
                total_meta_bytes,
                budget,
            )?;
            if let Some(prev) = stream_bits {
                if prev != ps.raw_bits {
                    return Err(ImgError::malformed(
                        format!(
                            "RAF compressed strips disagree on raw_bits ({prev} vs {})",
                            ps.raw_bits
                        ),
                        Some(s.offset),
                    ));
                }
            } else {
                stream_bits = Some(ps.raw_bits);
            }
            total_blocks = total_blocks.saturating_add(ps.blocks.len() as u64);
            budget.check_tile_count(total_blocks)?;
            parsed_strips.push(ps);
        }
        if let Some(rb) = stream_bits {
            if let Some(tb) = explicit_bps
                && tb != u64::from(rb)
                && tb != 16
            {
                return Err(ImgError::malformed(
                    format!(
                        "RAF compressed raw_bits ({rb}) conflicts with TIFF BitsPerSample ({tb})"
                    ),
                    Some(spec.cfa_off),
                ));
            }
            bd = validate_bit_depth(u64::from(rb), "RAF")?;
        }
        let code = if spec.is_raf_lossy {
            3
        } else if comp == COMPRESSION_FUJI_RAF {
            COMPRESSION_FUJI_RAF as u32
        } else {
            2
        };
        (
            RafEncoding::Compressed(FujiCompressedPlan {
                strips: parsed_strips,
                base_cfa: cfa,
            }),
            code,
            u32::try_from(total_blocks).unwrap_or(u32::MAX),
        )
    } else {
        match comp {
            COMPRESSION_UNCOMPRESSED | COMPRESSION_PACKED_RAW => {
                let strips = gather_strips(false)?;
                let packed_only = comp == COMPRESSION_PACKED_RAW;
                let mut packed = Vec::with_capacity(strips.len());
                for s in strips {
                    let pack = select_pack_format(
                        sw,
                        s.rows,
                        bd.bits(),
                        spec.big_endian,
                        s.byte_count,
                        packed_only,
                    )?;
                    packed.push((s, pack));
                }
                let n = u32::try_from(packed.len()).unwrap_or(u32::MAX);
                (RafEncoding::TiffPacked(packed), comp as u32, n)
            }
            COMPRESSION_JPEG => {
                let strips = gather_strips(true)?;
                let n = u32::try_from(strips.len()).unwrap_or(u32::MAX);
                (RafEncoding::TiffLjpeg(strips), comp as u32, n)
            }
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported RAF embedded TIFF compression {other}"),
                    Some(spec.cfa_off),
                ));
            }
        }
    };

    let common = read_common_meta(&ctx, raw_ifd, ifd0)?;
    let active_area = match read_active_area_ifd(&ctx, raw_ifd, "Fujifilm RAF")? {
        Some(a) => Some(a),
        None => read_active_area_ifd(&ctx, ifd0, "Fujifilm RAF")?,
    };
    let dng_crop = match read_partial_crop_ifd(&ctx, raw_ifd, "Fujifilm RAF")? {
        Some(c) => Some(c),
        None => read_partial_crop_ifd(&ctx, ifd0, "Fujifilm RAF")?,
    };

    Ok(ParsedRafPayload {
        sensor_w: sw,
        sensor_h: sh,
        bit_depth: bd,
        base_cfa: cfa,
        base_xtrans: xp,
        compression: reported_comp,
        encoding: enc,
        frames: walk.frames,
        chunks_inspected: chunks,
        tiff_meta: Some(common),
        fuji_ifd,
        active_area,
        dng_crop,
    })
}

fn read_fuji_black_level<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<FujiBlackLevel>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_FUJI_BLACK_LEVEL) else {
        return Ok(None);
    };
    if tag.count == 0 || tag.count > MAX_FUJI_BLACK_ENTRIES {
        return Err(ImgError::malformed_bounds(
            "Fuji BlackLevel (0xF00A) count out of range 1..=36",
            None,
            MAX_FUJI_BLACK_ENTRIES,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_f32_vec(tag)?;
    if !vals.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(ImgError::malformed(
            "Fuji BlackLevel (0xF00A) entries must be finite and >= 0",
            None,
        ));
    }
    match vals.as_slice() {
        [a] => Ok(Some(FujiBlackLevel::Quad([*a; 4]))),
        [a, b, c, d] => Ok(Some(FujiBlackLevel::Quad([*a, *b, *c, *d]))),
        grid if grid.len() == 36 => {
            let mut arr = [0.0f32; 36];
            arr.copy_from_slice(grid);
            Ok(Some(FujiBlackLevel::Grid36(Box::new(arr))))
        }
        [a, b, c, d, ..] => Ok(Some(FujiBlackLevel::Quad([*a, *b, *c, *d]))),
        _ => Ok(None),
    }
}

fn read_fuji_wb_grb<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
) -> ImgResult<Option<[f32; 3]>> {
    let Some(tag) = ifd.raw_tags.get(&TAG_FUJI_WB_GRB) else {
        return Ok(None);
    };
    if tag.count != 3 {
        return Err(ImgError::malformed_bounds(
            "Fuji WB_GRBLevels (0xF00E) must contain 3 entries",
            None,
            3,
            tag.count,
        ));
    }
    let vals = ctx.read_tag_f32_vec(tag)?;
    Ok(wb_rgb_gains_to_neutral(vals[1], vals[0], vals[2]))
}

fn read_optional_fuji_ifd<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    walk: &mut super::TiffWalk,
) -> ImgResult<FujiIfdMeta> {
    let Some(tag) = walk.ifd0().raw_tags.get(&TAG_FUJI_IFD).cloned() else {
        return Ok(FujiIfdMeta::default());
    };
    if !matches!(tag.field_type, TYPE_LONG | TYPE_IFD) || tag.count != 1 {
        return Ok(FujiIfdMeta::default());
    }
    let vals = ctx.read_tag_u64_vec(&tag)?;
    let off = vals[0];
    if off == 0 {
        return Ok(FujiIfdMeta::default());
    }
    if off < ctx.header_bytes {
        return Err(ImgError::malformed_bounds(
            "RAF FujiIFD (0xF000) offset overlaps TIFF header",
            Some(off),
            ctx.header_bytes,
            off,
        ));
    }
    ctx.budget.check_depth(2)?;
    walk.guard.visit_offset(off)?;
    let ifd = ctx.read_ifd(off, &mut walk.total_entries, &mut walk.metadata_bytes)?;
    Ok(FujiIfdMeta {
        width: ctx
            .optional_tag_u64(&ifd, TAG_FUJI_RAW_WIDTH)?
            .and_then(|v| u32::try_from(v).ok()),
        height: ctx
            .optional_tag_u64(&ifd, TAG_FUJI_RAW_HEIGHT)?
            .and_then(|v| u32::try_from(v).ok()),
        bps: ctx.optional_tag_u64(&ifd, TAG_FUJI_BITS_PER_SAMPLE)?,
        strip_offset: ctx.optional_tag_u64(&ifd, TAG_FUJI_STRIP_OFFSETS)?,
        strip_byte_count: ctx.optional_tag_u64(&ifd, TAG_FUJI_STRIP_BYTE_COUNTS)?,
        black_level: read_fuji_black_level(ctx, &ifd)?,
        as_shot_neutral: read_fuji_wb_grb(ctx, &ifd)?,
    })
}

fn read_jpeg_app1_exif<S: ByteSource + ?Sized>(
    source: &S,
    jpeg_off: u64,
    jpeg_len: u64,
    is_prefix: bool,
    total_entries: &mut u32,
    total_meta_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<FujiExifMeta> {
    match read_jpeg_app1_exif_tiff(
        source,
        jpeg_off,
        jpeg_len,
        is_prefix,
        total_meta_bytes,
        budget,
    )? {
        Some(tiff_buf) => parse_fuji_exif_tiff(&tiff_buf, total_entries, budget),
        None => Ok(FujiExifMeta::default()),
    }
}

fn parse_fuji_exif_tiff(
    tiff: &[u8],
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<FujiExifMeta> {
    if tiff.len() < 8 {
        return Err(ImgError::malformed_bounds(
            "truncated RAF JPEG APP1 EXIF TIFF header",
            Some(0),
            8,
            tiff.len() as u64,
        ));
    }
    let big_endian = match &tiff[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => {
            return Err(ImgError::malformed(
                "invalid RAF JPEG APP1 EXIF TIFF byte order",
                Some(0),
            ));
        }
    };
    let ver = read_u16_from(&tiff[2..4], big_endian);
    if ver != 42 {
        return Err(ImgError::malformed(
            format!("invalid RAF JPEG APP1 EXIF TIFF version {ver}"),
            Some(2),
        ));
    }
    let first_ifd = u64::from(read_u32_from(&tiff[4..8], big_endian));
    let mut guard = CycleGuard::from_budget(budget);
    guard.visit_offset(first_ifd)?;
    let ifd0 = parse_embedded_ifd(tiff, 8, first_ifd, big_endian, 1, total_entries, budget)?;
    let src = SliceSource::new(tiff);
    let ctx = TiffReaderCtx {
        source: &src as &dyn ByteSource,
        header_bytes: 8,
        source_len: Some(tiff.len() as u64),
        big_endian,
        is_bigtiff: false,
        budget,
    };

    let mut out = FujiExifMeta {
        make: ctx.read_optional_ascii(&ifd0, TAG_MAKE)?,
        model: ctx.read_optional_ascii(&ifd0, TAG_MODEL)?,
        orientation: parse_orientation(&ctx, &ifd0, &ifd0)?,
        black_level: ctx
            .read_optional_quad_f32(&ifd0, &ifd0, TAG_BLACK_LEVEL)?
            .map(FujiBlackLevel::Quad),
        white_level: ctx.read_optional_quad_f32(&ifd0, &ifd0, TAG_WHITE_LEVEL)?,
        as_shot_neutral: ctx.read_optional_triple_f32(&ifd0, &ifd0, TAG_AS_SHOT_NEUTRAL)?,
        dng_crop: read_partial_crop_ifd(&ctx, &ifd0, "Fujifilm RAF")?,
        ..FujiExifMeta::default()
    };

    if let Some(exif_off) = ctx.optional_tag_u64(&ifd0, TAG_EXIF_IFD)?
        && exif_off != 0
    {
        guard.visit_offset(exif_off)?;
        let exif_ifd = parse_embedded_ifd(tiff, 8, exif_off, big_endian, 2, total_entries, budget)?;
        if let Some(cs) = ctx.optional_tag_u64(&exif_ifd, TAG_EXIF_COLOR_SPACE)?
            && matches!(cs, 1 | 2)
        {
            out.color_space = Some(cs as u16);
        }
        if out.black_level.is_none() {
            out.black_level = ctx
                .read_optional_quad_f32(&exif_ifd, &exif_ifd, TAG_BLACK_LEVEL)?
                .map(FujiBlackLevel::Quad);
        }
        if out.white_level.is_none() {
            out.white_level = ctx.read_optional_quad_f32(&exif_ifd, &exif_ifd, TAG_WHITE_LEVEL)?;
        }
        if out.dng_crop.is_none() {
            out.dng_crop = read_partial_crop_ifd(&ctx, &exif_ifd, "Fujifilm RAF")?;
        }
        if let Some(mn_tag) = exif_ifd.raw_tags.get(&TAG_MAKER_NOTE) {
            budget.check_metadata_bytes(mn_tag.payload_bytes)?;
            let mn = ctx.read_tag_bytes(mn_tag)?;
            parse_fuji_makernote(&mn, &mut out, total_entries, budget)?;
        }
    }
    Ok(out)
}

fn read_single_nonneg_f32<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    tag_id: u16,
) -> ImgResult<Option<f32>> {
    let Some(tag) = ifd.raw_tags.get(&tag_id) else {
        return Ok(None);
    };
    if tag.count != 1 {
        return Ok(None);
    }
    let vals = ctx.read_tag_f32_vec(tag)?;
    let v = vals[0];
    Ok((v.is_finite() && v >= 0.0).then_some(v))
}

fn parse_fuji_makernote(
    mn: &[u8],
    out: &mut FujiExifMeta,
    total_entries: &mut u32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    // Fujifilm MakerNote: "FUJIFILM" (8 bytes) + u32 LE IFD offset relative to MakerNote start.
    if !mn.starts_with(b"FUJIFILM") {
        return Ok(());
    }
    if mn.len() < 12 {
        return Err(ImgError::malformed_bounds(
            "truncated Fujifilm MakerNote header",
            Some(0),
            12,
            mn.len() as u64,
        ));
    }
    let mut cur = u64::from(u32::from_le_bytes([mn[8], mn[9], mn[10], mn[11]]));
    if cur < 12 {
        return Err(ImgError::malformed_bounds(
            "embedded MakerNote IFD offset overlaps header",
            Some(cur),
            12,
            cur,
        ));
    }
    let mut guard = CycleGuard::from_budget(budget);
    let src = SliceSource::new(mn);
    let ctx = TiffReaderCtx {
        source: &src as &dyn ByteSource,
        header_bytes: 12,
        source_len: Some(mn.len() as u64),
        big_endian: false,
        is_bigtiff: false,
        budget,
    };
    let mut dev_dr = None;
    let mut auto_dr = None;
    let mut base_dr = None;
    let mut visited = 0u32;
    while cur != 0 {
        if visited >= MAX_FUJI_MN_IFDS {
            return Err(ImgError::malformed(
                "Fujifilm MakerNote IFD chain exceeds maximum length",
                Some(cur),
            ));
        }
        guard.visit_offset(cur)?;
        let ifd = parse_embedded_ifd(mn, 12, cur, false, 3, total_entries, budget)?;
        visited += 1;

        if out.serial_number.is_none() {
            out.serial_number = read_bounded_ascii(
                &ctx,
                &ifd,
                TAG_FUJI_MN_SERIAL,
                MAX_FUJI_SERIAL_BYTES,
                "Fujifilm InternalSerialNumber (0x0010)",
            )?;
        }
        if dev_dr.is_none() {
            dev_dr = ctx
                .optional_tag_u64(&ifd, TAG_FUJI_MN_DEV_DYNAMIC_RANGE)?
                .and_then(|v| u16::try_from(v).ok());
        }
        if auto_dr.is_none() {
            auto_dr = ctx
                .optional_tag_u64(&ifd, TAG_FUJI_MN_AUTO_DYNAMIC_RANGE)?
                .and_then(|v| u16::try_from(v).ok());
        }
        if base_dr.is_none() {
            base_dr = ctx
                .optional_tag_u64(&ifd, TAG_FUJI_MN_DYNAMIC_RANGE)?
                .and_then(|v| u16::try_from(v).ok());
        }
        if out.lens_info.is_none()
            && let (Some(f_min), Some(f_max), Some(a_min), Some(a_max)) = (
                read_single_nonneg_f32(&ctx, &ifd, TAG_FUJI_MN_MIN_FOCAL)?,
                read_single_nonneg_f32(&ctx, &ifd, TAG_FUJI_MN_MAX_FOCAL)?,
                read_single_nonneg_f32(&ctx, &ifd, TAG_FUJI_MN_MAX_AP_MIN)?,
                read_single_nonneg_f32(&ctx, &ifd, TAG_FUJI_MN_MAX_AP_MAX)?,
            )
            && f_min <= f_max
        {
            out.lens_info = Some([f_min, f_max, a_min, a_max]);
        }
        if out.black_level.is_none() {
            out.black_level = match ctx.read_optional_quad_f32(&ifd, &ifd, TAG_BLACK_LEVEL)? {
                Some(q) => Some(FujiBlackLevel::Quad(q)),
                None => read_fuji_black_level(&ctx, &ifd)?,
            };
        }
        if out.white_level.is_none() {
            out.white_level = ctx.read_optional_quad_f32(&ifd, &ifd, TAG_WHITE_LEVEL)?;
        }
        if out.as_shot_neutral.is_none() {
            out.as_shot_neutral = read_fuji_wb_grb(&ctx, &ifd)?;
        }
        if out.dng_crop.is_none() {
            out.dng_crop = read_partial_crop_ifd(&ctx, &ifd, "Fujifilm RAF")?;
        }
        cur = ifd.next_ifd;
    }
    out.dynamic_range = dev_dr.or(auto_dr).or(base_dr);
    Ok(())
}

fn validate_raf_section(
    name: &str,
    offset: u64,
    length: u64,
    source_len: Option<u64>,
    check_alloc: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if offset < RAF_HEADER_LEN {
        return Err(ImgError::malformed_bounds(
            format!("RAF {name} offset overlaps 108-byte header"),
            Some(offset),
            RAF_HEADER_LEN,
            offset,
        ));
    }
    budget.check_chunk_bytes(length)?;
    if check_alloc {
        budget.check_alloc_bytes(length)?;
    }
    let end = offset
        .checked_add(length)
        .ok_or_else(|| ImgError::overflow("raf_section_end", Some(offset), Some(length)))?;
    if let Some(total) = source_len
        && end > total
    {
        return Err(ImgError::malformed_bounds(
            format!("RAF {name} extends past end of container"),
            Some(offset),
            total,
            end,
        ));
    }
    Ok(())
}

fn parse_cfa_header(buf: &[u8], budget: &ResourceBudget) -> ImgResult<RafCfaHeader> {
    let mut cur = SafeCursor::new(buf);
    let count = cur.read_u32_be()?;
    budget.check_ifd_entries(count)?;
    let mut out = RafCfaHeader {
        entry_count: count,
        ..RafCfaHeader::default()
    };
    for _ in 0..count {
        let tag = cur.read_u16_be()?;
        let len = usize::from(cur.read_u16_be()?);
        let val = cur.read_bytes(len)?;
        match tag {
            TAG_RAF_FULL_SIZE
            | TAG_RAF_IMAGE_SIZE
            | TAG_RAF_CROP_TOP_LEFT
            | TAG_RAF_CROPPED_SIZE => {
                if len != 4 {
                    return Err(ImgError::malformed_bounds(
                        format!("RAF tag 0x{tag:04X} must be 4 bytes"),
                        None,
                        4,
                        len as u64,
                    ));
                }
                let a = u32::from(u16::from_be_bytes([val[0], val[1]]));
                let b = u32::from(u16::from_be_bytes([val[2], val[3]]));
                match tag {
                    TAG_RAF_FULL_SIZE => out.full_size = Some((b, a)),
                    TAG_RAF_IMAGE_SIZE => out.image_size = Some((b, a)),
                    TAG_RAF_CROP_TOP_LEFT => out.crop_top_left = Some((a, b)),
                    _ => out.cropped_size = Some((a, b)),
                }
            }
            TAG_RAF_XTRANS_LAYOUT => {
                if len != 36 {
                    return Err(ImgError::malformed_bounds(
                        "RAF XTransLayout (0x0131) must be 36 bytes",
                        None,
                        36,
                        len as u64,
                    ));
                }
                // RAF stores the 6x6 X-Trans tile in reverse row-major order.
                let mut rev = [0u8; 36];
                for (i, dst) in rev.iter_mut().enumerate() {
                    *dst = val[35 - i];
                }
                out.xtrans = Some(XTransPattern::from_rgb_bytes(&rev)?);
            }
            TAG_RAF_WB_GRGB | TAG_RAF_WB_AUTO if len >= 8 => {
                let g1 = f32::from(u16::from_be_bytes([val[0], val[1]]));
                let r = f32::from(u16::from_be_bytes([val[2], val[3]]));
                let g2 = f32::from(u16::from_be_bytes([val[4], val[5]]));
                let b = f32::from(u16::from_be_bytes([val[6], val[7]]));
                let wb = wb_rgb_gains_to_neutral(r, 0.5 * (g1 + g2), b);
                if tag == TAG_RAF_WB_GRGB {
                    out.wb_grgb = wb;
                } else {
                    out.wb_auto = wb;
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

fn select_raf_raw_pack(width: u32, height: u32, cfa_len: u64) -> ImgResult<RawPackFormat> {
    let candidates = [
        RawPackFormat::Unpacked16Le { bit_depth: 16 },
        RawPackFormat::Packed14Le,
        RawPackFormat::Packed12Le,
    ];
    let mut expected_16 = 0u64;
    for (idx, pack) in candidates.into_iter().enumerate() {
        let bytes = (pack.min_row_bytes(width)? as u64)
            .checked_mul(u64::from(height))
            .ok_or_else(|| ImgError::overflow("raf_raw_bytes", None, None))?;
        if idx == 0 {
            expected_16 = bytes;
        }
        if cfa_len == bytes {
            return Ok(pack);
        }
    }
    Err(ImgError::malformed_bounds(
        "RAF CFA payload size does not match unpacked 16-bit or packed 12/14-bit geometry",
        None,
        expected_16,
        cfa_len,
    ))
}

// ---------------------------------------------------------------------------
// Clean-room Fujifilm 0x4953 ("IS") lossless compressed strip parser & decoder
// ---------------------------------------------------------------------------

struct FujiStripSpec {
    offset: u64,
    byte_count: u64,
    expected_w: u32,
    expected_h: u32,
    total_image_raw_bytes: u64,
    is_xtrans: bool,
    is_lossy: bool,
}

fn parse_fuji_compressed_strip<S: ByteSource + ?Sized>(
    source: &S,
    spec: FujiStripSpec,
    total_meta_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<FujiCompressedStrip> {
    if spec.is_lossy && !spec.is_xtrans {
        return Err(ImgError::unsupported(
            "Fujifilm RAF lossy compressed bitstream (RAFCompression=3) is only supported for 6x6 X-Trans",
            Some(spec.offset),
        ));
    }
    if spec.byte_count < FUJI_COMP_HEADER_LEN {
        return Err(ImgError::malformed_bounds(
            "Fuji compressed RAF strip smaller than 16-byte header",
            Some(spec.offset),
            FUJI_COMP_HEADER_LEN,
            spec.byte_count,
        ));
    }
    let mut hdr = [0u8; FUJI_COMP_HEADER_LEN as usize];
    source.read_exact_at(spec.offset, &mut hdr)?;
    let sig = u16::from_be_bytes([hdr[0], hdr[1]]);
    if sig != FUJI_COMP_SIGNATURE {
        return Err(ImgError::malformed(
            format!("invalid Fuji compressed RAF signature 0x{sig:04X} (expected 0x4953)"),
            Some(spec.offset),
        ));
    }
    let version = hdr[2];
    let expected_ver = if spec.is_lossy {
        FUJI_COMP_VERSION_LOSSY
    } else {
        FUJI_COMP_VERSION_LOSSLESS
    };
    if version != expected_ver {
        return Err(ImgError::unsupported(
            format!("unsupported Fuji compressed RAF version {version} (expected {expected_ver})"),
            Some(spec.offset + 2),
        ));
    }
    let raw_type = hdr[3];
    let expected_type = if spec.is_xtrans {
        FUJI_COMP_RAW_TYPE_XTRANS
    } else {
        FUJI_COMP_RAW_TYPE_BAYER
    };
    if raw_type != expected_type {
        return Err(ImgError::unsupported(
            format!(
                "unsupported Fuji compressed RAF raw_type {raw_type} (expected {expected_type})"
            ),
            Some(spec.offset + 3),
        ));
    }
    let raw_bits = hdr[4];
    if !(8..=16).contains(&raw_bits) {
        return Err(ImgError::malformed_bounds(
            format!("Fuji compressed RAF sample bit depth {raw_bits} must be in 8..=16"),
            Some(spec.offset + 4),
            16,
            u64::from(raw_bits),
        ));
    }
    let raw_height = u32::from(u16::from_be_bytes([hdr[5], hdr[6]]));
    let raw_rounded_width = u32::from(u16::from_be_bytes([hdr[7], hdr[8]]));
    let raw_width = u32::from(u16::from_be_bytes([hdr[9], hdr[10]]));
    let block_size = u32::from(u16::from_be_bytes([hdr[11], hdr[12]]));
    let blocks_in_row = u32::from(hdr[13]);
    let total_lines = u32::from(u16::from_be_bytes([hdr[14], hdr[15]]));

    if raw_width == 0
        || raw_height == 0
        || block_size == 0
        || blocks_in_row == 0
        || total_lines == 0
    {
        return Err(ImgError::malformed(
            "Fuji compressed RAF header dimensions and strip counts must be non-zero",
            Some(spec.offset),
        ));
    }
    if total_lines.checked_mul(FUJI_MACRO_ROWS) != Some(raw_height) {
        return Err(ImgError::malformed(
            format!(
                "Fuji compressed RAF raw_height ({raw_height}) must equal 6 * total_lines ({total_lines})"
            ),
            Some(spec.offset + 5),
        ));
    }
    if raw_width != spec.expected_w || raw_height != spec.expected_h {
        return Err(ImgError::malformed(
            format!(
                "Fuji compressed RAF strip {raw_width}x{raw_height} does not match expected {}x{}",
                spec.expected_w, spec.expected_h
            ),
            Some(spec.offset + 5),
        ));
    }
    let align = if spec.is_xtrans { 6u32 } else { 4u32 };
    if !block_size.is_multiple_of(align) {
        return Err(ImgError::malformed(
            format!("Fuji compressed RAF block_size ({block_size}) must be a multiple of {align}"),
            Some(spec.offset + 11),
        ));
    }
    if block_size.checked_mul(blocks_in_row) != Some(raw_rounded_width)
        || raw_rounded_width < raw_width
        || raw_rounded_width - raw_width >= block_size
    {
        return Err(ImgError::malformed(
            format!(
                "Fuji compressed RAF invalid strip grid (width={raw_width}, rounded={raw_rounded_width}, block_size={block_size}, blocks={blocks_in_row})"
            ),
            Some(spec.offset + 7),
        ));
    }

    let table_bytes = u64::from(blocks_in_row) * 4;
    let hdr_total = (FUJI_COMP_HEADER_LEN + table_bytes).next_multiple_of(FUJI_COMP_HEADER_ALIGN);
    let table_and_pad = hdr_total - FUJI_COMP_HEADER_LEN;
    if spec.byte_count < hdr_total {
        return Err(ImgError::malformed_bounds(
            "truncated Fuji compressed RAF strip-size table",
            Some(spec.offset + FUJI_COMP_HEADER_LEN),
            hdr_total,
            spec.byte_count,
        ));
    }
    *total_meta_bytes = total_meta_bytes.saturating_add(hdr_total);
    budget.check_metadata_bytes(*total_meta_bytes)?;

    let mut table_buf = [0u8; 256 * 4];
    let full_slice = &mut table_buf[..table_and_pad as usize];
    source.read_exact_at(spec.offset + FUJI_COMP_HEADER_LEN, full_slice)?;
    let (table_slice, pad_slice) = full_slice.split_at(table_bytes as usize);
    if !pad_slice.iter().all(|&b| b == 0) {
        return Err(ImgError::malformed(
            "Fuji compressed RAF strip-size table alignment padding must be zero",
            Some(spec.offset + FUJI_COMP_HEADER_LEN + table_bytes),
        ));
    }

    let strip_end = spec
        .offset
        .checked_add(spec.byte_count)
        .ok_or_else(|| ImgError::overflow("fuji_strip_end", Some(spec.offset), None))?;
    let mut cur_off = spec.offset + hdr_total;
    let q_table = if spec.is_lossy {
        let q_stride = u64::from(total_lines).next_multiple_of(FUJI_COMP_HEADER_ALIGN);
        let q_bytes = q_stride
            .checked_mul(u64::from(blocks_in_row))
            .ok_or_else(|| ImgError::overflow("fuji_q_table_bytes", None, None))?;
        let q_end = cur_off
            .checked_add(q_bytes)
            .ok_or_else(|| ImgError::overflow("fuji_q_table_end", Some(cur_off), Some(q_bytes)))?;
        if q_end > strip_end {
            return Err(ImgError::malformed_bounds(
                "truncated Fuji lossy RAF quantization table",
                Some(cur_off),
                q_end,
                strip_end,
            ));
        }
        *total_meta_bytes = total_meta_bytes.saturating_add(q_bytes);
        budget.check_metadata_bytes(*total_meta_bytes)?;
        let raw_q = read_chunk_bytes(source, cur_off, q_bytes, budget)?;
        let tl = total_lines as usize;
        let stride = q_stride as usize;
        let max_q = ((1u32 << raw_bits) - 1) / 2;
        let mut packed = Vec::with_capacity(tl * blocks_in_row as usize);
        for b in 0..blocks_in_row as usize {
            let row = &raw_q[b * stride..(b + 1) * stride];
            if !row[tl..].iter().all(|&v| v == 0) {
                return Err(ImgError::malformed(
                    "Fuji lossy RAF quantization table alignment padding must be zero",
                    Some(cur_off + (b * stride + tl) as u64),
                ));
            }
            for &qv in &row[..tl] {
                if u32::from(qv) > max_q {
                    return Err(ImgError::malformed_bounds(
                        "Fuji lossy RAF quantization step exceeds sample range",
                        Some(cur_off + (b * stride) as u64),
                        u64::from(max_q),
                        u64::from(qv),
                    ));
                }
            }
            packed.extend_from_slice(&row[..tl]);
        }
        cur_off = q_end;
        Some(packed)
    } else {
        None
    };
    let mut total_block_bytes = 0u64;
    let mut blocks = Vec::with_capacity(blocks_in_row as usize);
    let (words, _) = table_slice.as_chunks::<4>();
    for (idx, w) in words.iter().enumerate() {
        let sz = u64::from(u32::from_be_bytes(*w));
        if sz == 0 {
            return Err(ImgError::malformed(
                format!("Fuji compressed RAF block {idx} byte count must be non-zero"),
                Some(spec.offset + FUJI_COMP_HEADER_LEN + (idx as u64) * 4),
            ));
        }
        budget.check_chunk_bytes(sz)?;
        let next_off = cur_off
            .checked_add(sz)
            .ok_or_else(|| ImgError::overflow("fuji_block_end", Some(cur_off), Some(sz)))?;
        if next_off > strip_end {
            return Err(ImgError::malformed_bounds(
                format!("Fuji compressed RAF block {idx} extends past strip payload"),
                Some(cur_off),
                strip_end,
                next_off,
            ));
        }
        blocks.push(FujiBlockChunk {
            offset: cur_off,
            byte_count: sz,
        });
        cur_off = next_off;
        total_block_bytes = total_block_bytes.saturating_add(sz);
    }

    let strip_raw_bytes = u64::from(raw_width)
        .saturating_mul(u64::from(raw_height))
        .saturating_mul(2);
    if spec.total_image_raw_bytes.max(strip_raw_bytes) > RATIO_CHECK_MIN_BYTES {
        budget.check_decompressed_ratio(total_block_bytes, strip_raw_bytes)?;
    }

    Ok(FujiCompressedStrip {
        rows: raw_height,
        block_size,
        total_lines,
        raw_bits,
        blocks,
        q_table,
    })
}

#[derive(Clone, Copy)]
struct FujiGradState {
    sum: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct FujiParams {
    raw_bits: u32,
    qbpp: u32,
    max_zeros: u32,
    total_values: i32,
    range: u32,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
    step: i32,
    range_span: i32,
    init_sum: u32,
}

impl FujiParams {
    fn new(raw_bits: u8) -> Self {
        Self::with_q(raw_bits, 0)
    }

    fn with_q(raw_bits: u8, q: u8) -> Self {
        let rb = u32::from(raw_bits);
        let total_values_u32 = 1u32 << rb;
        let total_values = total_values_u32 as i32;
        let max_val = total_values - 1;
        let qi = i32::from(q);
        let step = 2 * qi + 1;
        let range = ((max_val + 2 * qi) / step + 1) as u32;
        // Standard JPEG-LS `qbpp = ceil(log2(range))` and `LIMIT - qbpp - 1` (`LIMIT = 4 * rb`).
        let qbpp = (32 - (range - 1).leading_zeros()).max(1);
        Self {
            raw_bits: rb,
            qbpp,
            max_zeros: 4 * rb - qbpp - 1,
            total_values,
            range,
            q0: qi,
            q1: (0x12 + 3 * qi).min(max_val),
            q2: (0x43 + 5 * qi).min(max_val),
            q3: (0x114 + 7 * qi).min(max_val),
            step,
            range_span: (range as i32) * step,
            init_sum: ((range + 32) >> 6).max(2),
        }
    }

    #[inline]
    fn quantize(self, diff: i32) -> i32 {
        let a = diff.abs();
        let q = i32::from(a > self.q0)
            + i32::from(a >= self.q1)
            + i32::from(a >= self.q2)
            + i32::from(a >= self.q3);
        if diff < 0 { -q } else { q }
    }
}

#[inline]
fn decode_fuji_diff(
    br: &mut MsbBitReader<'_>,
    params: FujiParams,
    grad: i32,
    grads: &mut [FujiGradState; FUJI_GRAD_CONTEXTS],
) -> ImgResult<i32> {
    let st = &mut grads[grad.unsigned_abs() as usize];
    let mut k = st
        .count
        .leading_zeros()
        .saturating_sub(st.sum.leading_zeros())
        .min(params.raw_bits);
    if k < params.raw_bits && (st.count << k) < st.sum {
        k += 1;
    }
    let zeros = br.read_unary_zeros(params.max_zeros)?;
    let code = if zeros < params.max_zeros {
        (zeros << k) | br.read_bits(k as u8)?
    } else {
        br.read_bits(params.qbpp as u8)? + 1
    };
    if code >= params.range {
        return Err(ImgError::malformed_bounds(
            "Fuji compressed RAF Golomb-Rice code exceeds sample range",
            None,
            u64::from(params.range - 1),
            u64::from(code),
        ));
    }
    let mut diff = if (code & 1) == 0 {
        (code >> 1) as i32
    } else {
        -(((code + 1) >> 1) as i32)
    };
    if grad < 0 {
        diff = -diff;
    }
    st.sum = st.sum.saturating_add(diff.unsigned_abs());
    if st.count == FUJI_MIN_VALUE {
        st.sum >>= 1;
        st.count >>= 1;
    }
    st.count += 1;
    Ok(diff)
}

#[inline]
fn decode_fuji_sample(
    br: &mut MsbBitReader<'_>,
    params: FujiParams,
    grad: i32,
    interp: i32,
    grads: &mut [FujiGradState; FUJI_GRAD_CONTEXTS],
) -> ImgResult<u16> {
    let diff = decode_fuji_diff(br, params, grad, grads)?;
    let mut val = interp + diff;
    if val < 0 {
        val += params.total_values;
    } else if val >= params.total_values {
        val -= params.total_values;
    }
    Ok(val as u16)
}

trait FujiSampleCoder {
    fn decode(
        &mut self,
        br: &mut MsbBitReader<'_>,
        d1: i32,
        d2: i32,
        interp: i32,
    ) -> ImgResult<u16>;
}

struct FujiLosslessCoder<'a> {
    params: FujiParams,
    grads: &'a mut [FujiGradState; FUJI_GRAD_CONTEXTS],
}

impl FujiSampleCoder for FujiLosslessCoder<'_> {
    #[inline]
    fn decode(
        &mut self,
        br: &mut MsbBitReader<'_>,
        d1: i32,
        d2: i32,
        interp: i32,
    ) -> ImgResult<u16> {
        let grad = 9 * self.params.quantize(d1) + self.params.quantize(d2);
        decode_fuji_sample(br, self.params, grad, interp, self.grads)
    }
}

struct FujiLossyCoder<'a> {
    qv: u8,
    slots: &'a [FujiParams; FUJI_LOSSY_SLOTS],
    grads: &'a mut [[FujiGradState; FUJI_GRAD_CONTEXTS]; FUJI_LOSSY_SLOTS],
}

impl FujiSampleCoder for FujiLossyCoder<'_> {
    #[inline]
    fn decode(
        &mut self,
        br: &mut MsbBitReader<'_>,
        d1: i32,
        d2: i32,
        interp: i32,
    ) -> ImgResult<u16> {
        // Gradient-activity quantizer ramp verified black-box on CC0-1.0 X-S10 RAFCompression=3:
        // slots 0..=2 persist across the strip for q = 0/1/2; slot 3 holds the active macro-line
        // qv and resets only when qv changes.
        let sm = d1.abs() + d2.abs();
        let sl = if sm <= 5 && self.qv > 0 {
            0
        } else if sm == 6 && self.qv > 1 {
            1
        } else if sm == 7 && self.qv > 2 {
            2
        } else {
            3
        };
        let p = self.slots[sl];
        let grad = 9 * p.quantize(d1) + p.quantize(d2);
        let diff = decode_fuji_diff(br, p, grad, &mut self.grads[sl])?;
        let mut val = interp + diff * p.step;
        if val < -p.q0 {
            val += p.range_span;
        } else if val >= p.total_values + p.q0 {
            val -= p.range_span;
        }
        Ok(val.clamp(0, p.total_values - 1) as u16)
    }
}

#[derive(Clone, Copy)]
struct FujiBlockDecodeSpec<'a> {
    block_size: usize,
    total_lines: usize,
    raw_bits: u8,
    base_cfa: CfaPattern,
    q_table: Option<&'a [u8]>,
    local_x0: usize,
    local_x1: usize,
    local_y0: usize,
    local_y1: usize,
    dst_x0: usize,
    dst_stride: usize,
    mask: u16,
}

#[inline]
fn fuji_line_scratch_bytes(block_size: u32, is_xtrans: bool) -> u64 {
    let bs = u64::from(block_size);
    let lw = if is_xtrans { bs / 3 } else { bs / 4 };
    // 3 rolling lines (l2, l1, l0) per (R, G, B) plane of width 2 * lw + 2 (u16).
    (2 * lw + 2).saturating_mul(9 * 2)
}

/// Three-line rolling predictor ring for one Fujifilm `0x4953` X-Trans color plane.
/// Logical index `pos` in `0..2*lw` is stored at `pos + 1`, with border sentinels
/// at `0` (`pos = -1`) and `2*lw + 1` (`pos = 2*lw`).
struct FujiLineRing {
    l2: Vec<u16>,
    l1: Vec<u16>,
    l0: Vec<u16>,
}

impl FujiLineRing {
    fn new(lw: usize) -> Self {
        let len = 2 * lw + 2;
        Self {
            l2: vec![0u16; len],
            l1: vec![0u16; len],
            l0: vec![0u16; len],
        }
    }

    #[inline]
    fn begin_line(&mut self, lw: usize) {
        self.l0[0] = self.l1[1];
        self.l0[2 * lw + 1] = self.l1[2 * lw];
    }

    #[inline]
    fn rotate(&mut self) {
        std::mem::swap(&mut self.l2, &mut self.l1);
        std::mem::swap(&mut self.l1, &mut self.l0);
    }

    #[inline]
    fn interp_even(&self, pos: usize) -> i32 {
        let ra = i32::from(self.l1[pos]);
        let rb = i32::from(self.l1[pos + 1]);
        let rd = i32::from(self.l1[pos + 2]);
        let rc = i32::from(self.l2[pos + 1]);
        let ga = (ra - rb).abs();
        let gd = (rd - rb).abs();
        let gc = (rc - rb).abs();
        if ga > gd && ga > gc {
            (2 * rb + rd + rc) >> 2
        } else if gd > ga && gd > gc {
            (2 * rb + ra + rc) >> 2
        } else {
            (2 * rb + ra + rd) >> 2
        }
    }

    #[inline]
    fn decode_even<C: FujiSampleCoder>(
        &mut self,
        pos: usize,
        br: &mut MsbBitReader<'_>,
        coder: &mut C,
    ) -> ImgResult<u16> {
        let ra = i32::from(self.l1[pos]);
        let rb = i32::from(self.l1[pos + 1]);
        let rc = i32::from(self.l2[pos + 1]);
        let interp = self.interp_even(pos);
        let val = coder.decode(br, rb - rc, ra - rb, interp)?;
        self.l0[pos + 1] = val;
        Ok(val)
    }

    #[inline]
    fn decode_odd<C: FujiSampleCoder>(
        &mut self,
        pos: usize,
        br: &mut MsbBitReader<'_>,
        coder: &mut C,
    ) -> ImgResult<u16> {
        let rc = i32::from(self.l1[pos]);
        let rb = i32::from(self.l1[pos + 1]);
        let rd = i32::from(self.l1[pos + 2]);
        let ra = i32::from(self.l0[pos]);
        let rg = i32::from(self.l0[pos + 2]);
        let interp = if (rb > rc && rb > rd) || (rb < rc && rb < rd) {
            (2 * rb + ra + rg) >> 2
        } else {
            (ra + rg) >> 1
        };
        let val = coder.decode(br, rb - rc, rc - ra, interp)?;
        self.l0[pos + 1] = val;
        Ok(val)
    }
}

#[derive(Clone, Copy)]
enum FujiEvenMode {
    Interp,
    All(usize),
    EvenIdx(usize),
    OddIdx(usize),
}

#[derive(Clone, Copy)]
struct FujiPlanePass {
    even: FujiEvenMode,
    /// `(ry, col_in_6)` for even `j` (`j & 1 == 0`) and odd `j` (`j & 1 == 1`).
    odd_even_j: (usize, usize),
    odd_odd_j: (usize, usize),
}

struct FujiMacroEmit<'a> {
    dst: &'a mut [u16],
    row_base: [usize; 6],
    row_on: [bool; 6],
    x0: usize,
    x1: usize,
    mask: u16,
    any: bool,
    full: bool,
}

impl FujiMacroEmit<'_> {
    #[inline]
    fn put(&mut self, ry: usize, x: usize, val: u16) {
        if self.full {
            self.dst[self.row_base[ry] + x] = val & self.mask;
        } else if self.any && self.row_on[ry] && x >= self.x0 && x < self.x1 {
            self.dst[self.row_base[ry] + (x - self.x0)] = val & self.mask;
        }
    }
}

#[inline]
fn step_fuji_even<C: FujiSampleCoder>(
    ring: &mut FujiLineRing,
    mode: FujiEvenMode,
    i: usize,
    br: &mut MsbBitReader<'_>,
    coder: &mut C,
    emit: &mut FujiMacroEmit<'_>,
) -> ImgResult<()> {
    let pos = 2 * i;
    let ry = match mode {
        FujiEvenMode::Interp => None,
        FujiEvenMode::All(r) => Some(r),
        FujiEvenMode::EvenIdx(r) => ((i & 1) == 0).then_some(r),
        FujiEvenMode::OddIdx(r) => ((i & 1) == 1).then_some(r),
    };
    if let Some(r) = ry {
        let v = ring.decode_even(pos, br, coder)?;
        emit.put(r, 3 * i, v);
    } else {
        ring.l0[pos + 1] = ring.interp_even(pos) as u16;
    }
    Ok(())
}

#[inline]
fn step_fuji_odd<C: FujiSampleCoder>(
    ring: &mut FujiLineRing,
    pass: FujiPlanePass,
    j: usize,
    br: &mut MsbBitReader<'_>,
    coder: &mut C,
    emit: &mut FujiMacroEmit<'_>,
) -> ImgResult<()> {
    let v = ring.decode_odd(2 * j + 1, br, coder)?;
    let (ry, col) = if (j & 1) == 0 {
        pass.odd_even_j
    } else {
        pass.odd_odd_j
    };
    emit.put(ry, (j >> 1) * 6 + col, v);
    Ok(())
}

#[inline]
fn decode_fuji_xtrans_pass<C: FujiSampleCoder>(
    planes: (&mut FujiLineRing, &mut FujiLineRing),
    passes: (FujiPlanePass, FujiPlanePass),
    lw: usize,
    br: &mut MsbBitReader<'_>,
    coders: (&mut C, &mut C),
    emit: &mut FujiMacroEmit<'_>,
) -> ImgResult<()> {
    let (pa, pb) = planes;
    let (sa, sb) = passes;
    let (ce, co) = coders;
    pa.begin_line(lw);
    pb.begin_line(lw);
    for i in 0..lw + 4 {
        if i < lw {
            step_fuji_even(pa, sa.even, i, br, ce, emit)?;
            step_fuji_even(pb, sb.even, i, br, ce, emit)?;
        }
        if i >= 4 {
            let j = i - 4;
            step_fuji_odd(pa, sa, j, br, co, emit)?;
            step_fuji_odd(pb, sb, j, br, co, emit)?;
        }
    }
    pa.rotate();
    pb.rotate();
    Ok(())
}

#[inline]
fn make_fuji_emit<'a>(
    dst: &'a mut [u16],
    spec: FujiBlockDecodeSpec<'_>,
    ml: usize,
    full_x: bool,
) -> FujiMacroEmit<'a> {
    let mut row_base = [0usize; 6];
    let mut row_on = [false; 6];
    let mut any = false;
    let mut all_y = true;
    for ry in 0..6usize {
        let y = ml * 6 + ry;
        if y >= spec.local_y0 && y < spec.local_y1 {
            row_on[ry] = true;
            row_base[ry] = (y - spec.local_y0) * spec.dst_stride + spec.dst_x0;
            any = true;
        } else {
            all_y = false;
        }
    }
    FujiMacroEmit {
        dst,
        row_base,
        row_on,
        x0: spec.local_x0,
        x1: spec.local_x1,
        mask: spec.mask,
        any,
        full: full_x && all_y,
    }
}

#[inline]
fn fuji_init_grads(p: FujiParams) -> [FujiGradState; FUJI_GRAD_CONTEXTS] {
    [FujiGradState {
        sum: p.init_sum,
        count: 1,
    }; FUJI_GRAD_CONTEXTS]
}

fn decode_fuji_xtrans_macro<C: FujiSampleCoder>(
    rings: (&mut FujiLineRing, &mut FujiLineRing, &mut FujiLineRing),
    lw: usize,
    br: &mut MsbBitReader<'_>,
    even: &mut [C; 3],
    odd: &mut [C; 3],
    emit: &mut FujiMacroEmit<'_>,
) -> ImgResult<()> {
    use FujiEvenMode::{All, EvenIdx, Interp, OddIdx};
    let pp = |even, odd_even_j, odd_odd_j| FujiPlanePass {
        even,
        odd_even_j,
        odd_odd_j,
    };
    let (r, g, b) = rings;
    let p0 = (pp(Interp, (0, 2), (1, 5)), pp(All(0), (0, 1), (0, 4)));
    let p1 = (pp(All(1), (1, 1), (1, 4)), pp(Interp, (1, 2), (0, 5)));
    let p2 = (pp(OddIdx(2), (2, 1), (3, 5)), pp(Interp, (2, 2), (2, 5)));
    let p3 = (pp(All(3), (3, 1), (3, 4)), pp(EvenIdx(2), (3, 2), (2, 4)));
    let p4 = (pp(EvenIdx(5), (4, 2), (5, 4)), pp(All(4), (4, 1), (4, 4)));
    let p5 = (pp(Interp, (5, 2), (5, 5)), pp(OddIdx(5), (5, 1), (4, 5)));
    decode_fuji_xtrans_pass((r, g), p0, lw, br, (&mut even[0], &mut odd[0]), emit)?;
    decode_fuji_xtrans_pass((g, b), p1, lw, br, (&mut even[1], &mut odd[1]), emit)?;
    decode_fuji_xtrans_pass((r, g), p2, lw, br, (&mut even[2], &mut odd[2]), emit)?;
    decode_fuji_xtrans_pass((g, b), p3, lw, br, (&mut even[0], &mut odd[0]), emit)?;
    decode_fuji_xtrans_pass((r, g), p4, lw, br, (&mut even[1], &mut odd[1]), emit)?;
    decode_fuji_xtrans_pass((g, b), p5, lw, br, (&mut even[2], &mut odd[2]), emit)
}

#[cfg(not(target_arch = "wasm32"))]
const FUJI_Q_BIAS: i32 = 0x114;
#[cfg(not(target_arch = "wasm32"))]
const FUJI_Q_LUT_LEN: usize = (FUJI_Q_BIAS as usize) * 2 + 1;

#[cfg(not(target_arch = "wasm32"))]
const fn build_fuji_q_lut(mul: i8) -> [i8; FUJI_Q_LUT_LEN] {
    let mut lut = [0i8; FUJI_Q_LUT_LEN];
    let mut i = 0usize;
    while i < FUJI_Q_LUT_LEN {
        let d = i as i32 - FUJI_Q_BIAS;
        let a = if d < 0 { -d } else { d };
        let q = (a > 0) as i8 + (a >= 0x12) as i8 + (a >= 0x43) as i8 + (a >= 0x114) as i8;
        lut[i] = if d < 0 { -q * mul } else { q * mul };
        i += 1;
    }
    lut
}

#[cfg(not(target_arch = "wasm32"))]
static FUJI_Q1_LUT: [i8; FUJI_Q_LUT_LEN] = build_fuji_q_lut(1);
#[cfg(not(target_arch = "wasm32"))]
static FUJI_Q9_LUT: [i8; FUJI_Q_LUT_LEN] = build_fuji_q_lut(9);

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_grad_lossless(d1: i32, d2: i32) -> i32 {
    let i1 = (d1 + FUJI_Q_BIAS).clamp(0, (FUJI_Q_LUT_LEN - 1) as i32) as usize;
    let i2 = (d2 + FUJI_Q_BIAS).clamp(0, (FUJI_Q_LUT_LEN - 1) as i32) as usize;
    i32::from(FUJI_Q9_LUT[i1]) + i32::from(FUJI_Q1_LUT[i2])
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct FujiFastGrad {
    sum: u32,
    ck: u32,
    step: u32,
    count: u32,
}

/// Separate `ks` table (indexed directly by `(grad + 40) & 127`, avoiding `abs` on the critical
/// path) from `(sum, ck, step, count)`, storing `ks` only when `k` actually changes (~1–2% of
/// pixels) to break store-to-load dependencies across consecutive samples in the same context.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct FujiFastGradTable {
    ks: [u8; 128],
    stats: [FujiFastGrad; 64],
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn fuji_compute_k(sum: u32, count: u32, raw_bits: u32) -> u32 {
    let mut k = count
        .leading_zeros()
        .saturating_sub(sum.leading_zeros())
        .min(raw_bits);
    if k < raw_bits && (count << k) < sum {
        k += 1;
    }
    k
}

#[cfg(not(target_arch = "wasm32"))]
fn fuji_init_fast_grads_with_sum<const RB: u32>(init_sum: u32) -> FujiFastGradTable {
    let k = fuji_compute_k(init_sum, 1, RB);
    let step = 1u32 << k;
    FujiFastGradTable {
        ks: [k as u8; 128],
        stats: [FujiFastGrad {
            sum: init_sum,
            ck: step,
            step,
            count: 1,
        }; 64],
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn fuji_init_fast_grads<const RB: u32>() -> FujiFastGradTable {
    let range = 1u32 << RB;
    fuji_init_fast_grads_with_sum::<RB>(((range + 32) >> 6).max(2))
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
enum FujiFastErr {
    Truncated(usize),
    Unary(usize, u32),
    Range(u32, u32),
}

#[cfg(not(target_arch = "wasm32"))]
impl FujiFastErr {
    #[cold]
    fn into_img_err(self) -> ImgError {
        match self {
            Self::Truncated(pos) => {
                ImgError::malformed("truncated Fuji compressed RAF bitstream", Some(pos as u64))
            }
            Self::Unary(pos, max_zeros) => ImgError::malformed(
                format!("Fuji compressed RAF Golomb-Rice zero run exceeds limit {max_zeros}"),
                Some(pos as u64),
            ),
            Self::Range(range, code) => ImgError::malformed_bounds(
                "Fuji compressed RAF Golomb-Rice code exceeds sample range",
                None,
                u64::from(range - 1),
                u64::from(code),
            ),
        }
    }
}

/// Top-aligned MSB bit reader for lossless `0x4953` (`RB <= 14`, max codeword `4 * RB <= 56` bits).
///
/// While `pos + 8 <= data.len()`, the bottom `64 - bits_left` bits of `buf` may hold the matching
/// prefix of `data[pos]` (so `buf |= word >> bits_left` is idempotent with zero masking) and
/// `bits_left` stays in `0..=63`. Tail reads and `finish()` mask the unused low bits back to zero.
#[cfg(not(target_arch = "wasm32"))]
struct FujiFastBits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits_left: u32,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> FujiFastBits<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits_left: 0,
        }
    }

    #[inline(always)]
    fn mask_low(&mut self) {
        if self.bits_left == 0 {
            self.buf = 0;
        } else {
            self.buf &= !0u64 << (64 - self.bits_left);
        }
    }

    #[inline(always)]
    fn refill_fast(&mut self) {
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let word = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let bl = self.bits_left & 63;
            self.buf |= word >> bl;
            let take = (63 - bl) >> 3;
            self.pos += take as usize;
            self.bits_left = bl | 56;
        }
    }

    #[inline(always)]
    fn read_gr<const RB: u32>(&mut self, k: u32) -> Result<u32, FujiFastErr> {
        let max_zeros = 3 * RB - 1;
        let zeros = (self.buf | 1).leading_zeros();
        let need = zeros + 1 + k;
        if (need <= self.bits_left) & (zeros < max_zeros) {
            // Top `zeros` bits are 0, next bit is 1, next `k` bits are `rem`,
            // so `buf >> (64 - need) == (1 << k) + rem`.
            let top = (self.buf >> (64 - need)) as u32;
            self.buf <<= need;
            self.bits_left -= need;
            let code = (zeros.wrapping_sub(1) << k).wrapping_add(top);
            if code < (1u32 << RB) {
                return Ok(code);
            }
            return Err(FujiFastErr::Range(1u32 << RB, code));
        }
        self.read_gr_refill::<RB>(k)
    }

    #[cold]
    #[inline(never)]
    fn read_gr_refill<const RB: u32>(&mut self, k: u32) -> Result<u32, FujiFastErr> {
        const { assert!(RB <= 14) };
        let max_zeros = 3 * RB - 1;
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let word = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let bl = self.bits_left & 63;
            let buf = self.buf | (word >> bl);
            let take = (63 - bl) >> 3;
            self.pos += take as usize;
            let bl = bl | 56;
            let zeros = (buf | 1).leading_zeros();
            if zeros < max_zeros {
                let need = zeros + 1 + k;
                let top = (buf >> (64 - need)) as u32;
                self.buf = buf << need;
                self.bits_left = bl - need;
                let code = (zeros.wrapping_sub(1) << k).wrapping_add(top);
                if code < (1u32 << RB) {
                    return Ok(code);
                }
                return Err(FujiFastErr::Range(1u32 << RB, code));
            }
            self.buf = buf;
            self.bits_left = bl;
        }
        self.read_gr_slow::<RB>(k)
    }

    #[cold]
    #[inline(never)]
    fn read_gr_slow<const RB: u32>(&mut self, k: u32) -> Result<u32, FujiFastErr> {
        let max_zeros = 3 * RB - 1;
        self.mask_low();
        while self.bits_left <= 55 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << (56 - self.bits_left);
            self.pos += 1;
            self.bits_left += 8;
        }
        let zeros = self.buf.leading_zeros();
        if zeros > max_zeros || zeros >= self.bits_left {
            return if self.bits_left > max_zeros {
                Err(FujiFastErr::Unary(self.pos, max_zeros))
            } else {
                Err(FujiFastErr::Truncated(self.pos))
            };
        }
        let take = zeros + 1;
        self.buf <<= take;
        self.bits_left -= take;
        let (nb, is_esc) = if zeros < max_zeros {
            (k, false)
        } else {
            (RB, true)
        };
        let rem = if nb == 0 {
            0
        } else {
            while self.bits_left < nb && self.pos < self.data.len() {
                self.buf |= u64::from(self.data[self.pos]) << (56 - self.bits_left);
                self.pos += 1;
                self.bits_left += 8;
            }
            if self.bits_left < nb {
                return Err(FujiFastErr::Truncated(self.pos));
            }
            let v = (self.buf >> (64 - nb)) as u32;
            self.buf <<= nb;
            self.bits_left -= nb;
            v
        };
        let code = if is_esc { rem + 1 } else { (zeros << k) | rem };
        if code >= (1u32 << RB) {
            return Err(FujiFastErr::Range(1u32 << RB, code));
        }
        Ok(code)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline(always)]
    fn read_gr_lossy(
        &mut self,
        k: u32,
        max_zeros: u32,
        qbpp: u32,
        range: u32,
    ) -> Result<u32, FujiFastErr> {
        let zeros = (self.buf | 1).leading_zeros();
        let need = zeros + 1 + k;
        if (need <= self.bits_left) & (zeros < max_zeros) {
            let top = (self.buf >> (64 - need)) as u32;
            self.buf <<= need;
            self.bits_left -= need;
            let code = (zeros.wrapping_sub(1) << k).wrapping_add(top);
            if code < range {
                return Ok(code);
            }
            return Err(FujiFastErr::Range(range, code));
        }
        self.read_gr_lossy_refill(k, max_zeros, qbpp, range)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[cold]
    #[inline(never)]
    fn read_gr_lossy_refill(
        &mut self,
        k: u32,
        max_zeros: u32,
        qbpp: u32,
        range: u32,
    ) -> Result<u32, FujiFastErr> {
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let word = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let bl = self.bits_left & 63;
            let buf = self.buf | (word >> bl);
            let take = (63 - bl) >> 3;
            self.pos += take as usize;
            let bl = bl | 56;
            let zeros = (buf | 1).leading_zeros();
            let need = zeros + 1 + k;
            if (zeros < max_zeros) & (need <= bl) {
                let top = (buf >> (64 - need)) as u32;
                self.buf = buf << need;
                self.bits_left = bl - need;
                let code = (zeros.wrapping_sub(1) << k).wrapping_add(top);
                if code < range {
                    return Ok(code);
                }
                return Err(FujiFastErr::Range(range, code));
            }
            self.buf = buf;
            self.bits_left = bl;
        }
        self.read_gr_lossy_slow(k, max_zeros, qbpp, range)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[cold]
    #[inline(never)]
    fn read_gr_lossy_slow(
        &mut self,
        k: u32,
        max_zeros: u32,
        qbpp: u32,
        range: u32,
    ) -> Result<u32, FujiFastErr> {
        debug_assert!(max_zeros <= 55);
        self.mask_low();
        while self.bits_left <= 55 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << (56 - self.bits_left);
            self.pos += 1;
            self.bits_left += 8;
        }
        let zeros = self.buf.leading_zeros();
        if zeros > max_zeros || zeros >= self.bits_left {
            return if self.bits_left > max_zeros {
                Err(FujiFastErr::Unary(self.pos, max_zeros))
            } else {
                Err(FujiFastErr::Truncated(self.pos))
            };
        }
        let take = zeros + 1;
        self.buf <<= take;
        self.bits_left -= take;
        let (nb, is_esc) = if zeros < max_zeros {
            (k, false)
        } else {
            (qbpp, true)
        };
        let rem = if nb == 0 {
            0
        } else {
            while self.bits_left < nb && self.pos < self.data.len() {
                self.buf |= u64::from(self.data[self.pos]) << (56 - self.bits_left);
                self.pos += 1;
                self.bits_left += 8;
            }
            if self.bits_left < nb {
                return Err(FujiFastErr::Truncated(self.pos));
            }
            let v = (self.buf >> (64 - nb)) as u32;
            self.buf <<= nb;
            self.bits_left -= nb;
            v
        };
        let code = if is_esc { rem + 1 } else { (zeros << k) | rem };
        if code >= range {
            return Err(FujiFastErr::Range(range, code));
        }
        Ok(code)
    }

    #[inline]
    fn finish(mut self) -> (usize, u64, u32) {
        self.mask_low();
        (self.pos, self.buf, self.bits_left)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
fn fuji_adjust_k<const RB: u32>(sum: u32, count: u32, mut k: u32) -> u32 {
    while k < RB && (count << k) < sum {
        k += 1;
    }
    while k > 0 && (count << (k - 1)) >= sum {
        k -= 1;
    }
    k
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_update_fast_grad<const RB: u32>(
    grads: &mut FujiFastGradTable,
    grad: i32,
    k: u32,
    code: u32,
) -> i32 {
    let abs_diff = (code + 1) >> 1;
    let sign = -((code & 1) as i32) ^ (grad >> 31);
    let diff = ((abs_diff as i32) ^ sign) - sign;
    let idx = (grad.unsigned_abs() as usize) & 63;
    let st = &mut grads.stats[idx];
    let mut sum = st.sum + abs_diff;
    let mut count = st.count;
    let mut ck = st.ck;
    let step = st.step;
    if count == FUJI_MIN_VALUE {
        sum >>= 1;
        ck >>= 1;
        count = FUJI_MIN_VALUE >> 1;
    }
    count += 1;
    ck += step;
    st.sum = sum;
    st.count = count;
    st.ck = ck;
    if (ck < sum) | ((k != 0) & ((ck >> 1) >= sum)) {
        let nk = fuji_adjust_k::<RB>(sum, count, k);
        let nstep = 1u32 << nk;
        st.step = nstep;
        st.ck = count << nk;
        grads.ks[(40 + idx) & 127] = nk as u8;
        grads.ks[40usize.wrapping_sub(idx) & 127] = nk as u8;
    }
    diff
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_decode_sample_grad_fast<const RB: u32>(
    br: &mut FujiFastBits<'_>,
    grads: &mut FujiFastGradTable,
    grad: i32,
    interp: i32,
) -> Result<u16, FujiFastErr> {
    let k = u32::from(grads.ks[((grad + 40) as usize) & 127]);
    let code = br.read_gr::<RB>(k)?;
    let diff = fuji_update_fast_grad::<RB>(grads, grad, k, code);
    Ok(((interp + diff) & ((1i32 << RB) - 1)) as u16)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_decode_sample_fast<const RB: u32>(
    br: &mut FujiFastBits<'_>,
    grads: &mut FujiFastGradTable,
    d1: i32,
    d2: i32,
    interp: i32,
) -> Result<u16, FujiFastErr> {
    let grad = fuji_grad_lossless(d1, d2);
    fuji_decode_sample_grad_fast::<RB>(br, grads, grad, interp)
}

#[cfg(not(target_arch = "wasm32"))]
trait FujiFastCoder<const RB: u32> {
    fn decode_fast(
        &mut self,
        br: &mut FujiFastBits<'_>,
        d1: i32,
        d2: i32,
        interp: i32,
    ) -> Result<u16, FujiFastErr>;
}

#[cfg(not(target_arch = "wasm32"))]
impl<const RB: u32> FujiFastCoder<RB> for FujiFastGradTable {
    #[inline(always)]
    fn decode_fast(
        &mut self,
        br: &mut FujiFastBits<'_>,
        d1: i32,
        d2: i32,
        interp: i32,
    ) -> Result<u16, FujiFastErr> {
        fuji_decode_sample_fast::<RB>(br, self, d1, d2, interp)
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct FujiFastLossyCoder<'a> {
    slot_lut: [u8; 8],
    slots: &'a [FujiParams; FUJI_LOSSY_SLOTS],
    grads: &'a mut [FujiFastGradTable; FUJI_LOSSY_SLOTS],
}

#[cfg(not(target_arch = "wasm32"))]
impl<const RB: u32> FujiFastCoder<RB> for FujiFastLossyCoder<'_> {
    #[inline(always)]
    fn decode_fast(
        &mut self,
        br: &mut FujiFastBits<'_>,
        d1: i32,
        d2: i32,
        interp: i32,
    ) -> Result<u16, FujiFastErr> {
        const { assert!(RB <= 14) };
        let a1 = d1.abs();
        let a2 = d2.abs();
        let sm = (a1 + a2) as usize;
        let sl = if sm < 8 {
            (self.slot_lut[sm] as usize) & 3
        } else {
            3
        };
        let p = &self.slots[sl];
        let q1 = i32::from(a1 > p.q0)
            + i32::from(a1 >= p.q1)
            + i32::from(a1 >= p.q2)
            + i32::from(a1 >= p.q3);
        let q2 = i32::from(a2 > p.q0)
            + i32::from(a2 >= p.q1)
            + i32::from(a2 >= p.q2)
            + i32::from(a2 >= p.q3);
        let s1 = d1 >> 31;
        let s2 = d2 >> 31;
        let grad = 9 * ((q1 ^ s1) - s1) + ((q2 ^ s2) - s2);
        let gt = &mut self.grads[sl];
        let k = u32::from(gt.ks[((grad + 40) as usize) & 127]);
        let code = br.read_gr_lossy(k, p.max_zeros, p.qbpp, p.range)?;
        let diff = fuji_update_fast_grad::<RB>(gt, grad, k, code);
        let total = 1i32 << RB;
        let q0 = p.q0;
        let mut val = interp + diff * p.step;
        if ((val + q0) as u32) >= ((total + 2 * q0) as u32) {
            if val < -q0 {
                val += p.range_span;
            } else {
                val -= p.range_span;
            }
        }
        Ok(val.clamp(0, total - 1) as u16)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_interp_even_vals(ra: i32, rb: i32, rd: i32, rc: i32) -> i32 {
    let ga = (ra - rb).abs();
    let gd = (rd - rb).abs();
    let gc = (rb - rc).abs();
    let drop_d = core::hint::select_unpredictable((gd > ga) & (gd > gc), rd, rc);
    let drop = core::hint::select_unpredictable((ga > gd) & (ga > gc), ra, drop_d);
    (2 * rb + ra + rd + rc - drop) >> 2
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_even_fast_c<const RB: u32, const DECODE: bool, C: FujiFastCoder<RB>>(
    l2: &[u16],
    l1: &[u16],
    l0: &mut [u16],
    pos: usize,
    br: &mut FujiFastBits<'_>,
    coder: &mut C,
) -> Result<(), FujiFastErr> {
    let s1 = &l1[pos..pos + 3];
    let ra = i32::from(s1[0]);
    let rb = i32::from(s1[1]);
    let rd = i32::from(s1[2]);
    let rc = i32::from(l2[pos + 1]);
    let interp = fuji_interp_even_vals(ra, rb, rd, rc);
    let val = if DECODE {
        coder.decode_fast(br, rb - rc, ra - rb, interp)?
    } else {
        interp as u16
    };
    l0[pos + 1] = val;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_even_fast<const RB: u32, const DECODE: bool>(
    l2: &[u16],
    l1: &[u16],
    l0: &mut [u16],
    pos: usize,
    br: &mut FujiFastBits<'_>,
    grads: &mut FujiFastGradTable,
) -> Result<(), FujiFastErr> {
    fuji_even_fast_c::<RB, DECODE, _>(l2, l1, l0, pos, br, grads)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_odd_fast_c<const RB: u32, C: FujiFastCoder<RB>>(
    l1: &[u16],
    l0: &mut [u16],
    pos: usize,
    br: &mut FujiFastBits<'_>,
    coder: &mut C,
) -> Result<(), FujiFastErr> {
    let s1 = &l1[pos..pos + 3];
    let s0 = &mut l0[pos..pos + 3];
    let rc = i32::from(s1[0]);
    let rb = i32::from(s1[1]);
    let rd = i32::from(s1[2]);
    let ra = i32::from(s0[0]);
    let rg = i32::from(s0[2]);
    let d1 = rb - rc;
    let sum_ag = ra + rg;
    let interp =
        core::hint::select_unpredictable(d1 * (rb - rd) > 0, (2 * rb + sum_ag) >> 2, sum_ag >> 1);
    s0[1] = coder.decode_fast(br, d1, rc - ra, interp)?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_odd_fast<const RB: u32>(
    l1: &[u16],
    l0: &mut [u16],
    pos: usize,
    br: &mut FujiFastBits<'_>,
    grads: &mut FujiFastGradTable,
) -> Result<(), FujiFastErr> {
    fuji_odd_fast_c::<RB, _>(l1, l0, pos, br, grads)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fuji_even_mode_fast<const RB: u32, const MODE: u8, const ODD_I: bool, C: FujiFastCoder<RB>>(
    l2: &[u16],
    l1: &[u16],
    l0: &mut [u16],
    pos: usize,
    br: &mut FujiFastBits<'_>,
    coder: &mut C,
) -> Result<(), FujiFastErr> {
    let dec = MODE == 1 || (MODE == 2 && !ODD_I) || (MODE == 3 && ODD_I);
    if dec {
        fuji_even_fast_c::<RB, true, C>(l2, l1, l0, pos, br, coder)
    } else {
        fuji_even_fast_c::<RB, false, C>(l2, l1, l0, pos, br, coder)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn emit_fuji_xtrans_plane_span(
    l0: &[u16],
    g_range: core::ops::Range<usize>,
    x0: usize,
    pass: FujiPlanePass,
    emit: &mut FujiMacroEmit<'_>,
) {
    let (re, ce) = pass.odd_even_j;
    let (ro, co) = pass.odd_odd_j;
    let mask = emit.mask;
    let be = emit.row_base[re];
    let bo = emit.row_base[ro];
    match pass.even {
        FujiEvenMode::Interp => {
            for g in g_range {
                let x = g * 6 - x0;
                let p = g * 4;
                emit.dst[be + x + ce] = l0[p + 2] & mask;
                emit.dst[bo + x + co] = l0[p + 4] & mask;
            }
        }
        FujiEvenMode::All(r) => {
            let br = emit.row_base[r];
            if re == r && ro == r && ce < 6 && co < 6 {
                let start = g_range.start * 6 - x0;
                let count = g_range.len();
                let row = &mut emit.dst[br + start..br + start + count * 6];
                let src = &l0[g_range.start * 4 + 1..g_range.end * 4 + 1];
                for (o, s) in row
                    .as_chunks_mut::<6>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                {
                    o[0] = s[0] & mask;
                    o[ce] = s[1] & mask;
                    o[3] = s[2] & mask;
                    o[co] = s[3] & mask;
                }
            } else {
                for g in g_range {
                    let x = g * 6 - x0;
                    let p = g * 4;
                    emit.dst[br + x] = l0[p + 1] & mask;
                    emit.dst[be + x + ce] = l0[p + 2] & mask;
                    emit.dst[br + x + 3] = l0[p + 3] & mask;
                    emit.dst[bo + x + co] = l0[p + 4] & mask;
                }
            }
        }
        FujiEvenMode::EvenIdx(r) => {
            let br = emit.row_base[r];
            for g in g_range {
                let x = g * 6 - x0;
                let p = g * 4;
                emit.dst[br + x] = l0[p + 1] & mask;
                emit.dst[be + x + ce] = l0[p + 2] & mask;
                emit.dst[bo + x + co] = l0[p + 4] & mask;
            }
        }
        FujiEvenMode::OddIdx(r) => {
            let br = emit.row_base[r];
            for g in g_range {
                let x = g * 6 - x0;
                let p = g * 4;
                emit.dst[be + x + ce] = l0[p + 2] & mask;
                emit.dst[br + x + 3] = l0[p + 3] & mask;
                emit.dst[bo + x + co] = l0[p + 4] & mask;
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn emit_fuji_xtrans_plane(
    l0: &[u16],
    lw: usize,
    pass: FujiPlanePass,
    emit: &mut FujiMacroEmit<'_>,
) {
    let ng = lw / 2;
    if emit.full {
        emit_fuji_xtrans_plane_span(l0, 0..ng, 0, pass, emit);
        return;
    }
    let (re, ce) = pass.odd_even_j;
    let (ro, co) = pass.odd_odd_j;
    let even_on = match pass.even {
        FujiEvenMode::Interp => true,
        FujiEvenMode::All(r) | FujiEvenMode::EvenIdx(r) | FujiEvenMode::OddIdx(r) => emit.row_on[r],
    };
    let emit_one = |g: usize, emit: &mut FujiMacroEmit<'_>| {
        let x = g * 6;
        let p = g * 4;
        match pass.even {
            FujiEvenMode::Interp => {}
            FujiEvenMode::All(r) => {
                emit.put(r, x, l0[p + 1]);
                emit.put(r, x + 3, l0[p + 3]);
            }
            FujiEvenMode::EvenIdx(r) => emit.put(r, x, l0[p + 1]),
            FujiEvenMode::OddIdx(r) => emit.put(r, x + 3, l0[p + 3]),
        }
        emit.put(re, x + ce, l0[p + 2]);
        emit.put(ro, x + co, l0[p + 4]);
    };
    if even_on && emit.row_on[re] && emit.row_on[ro] {
        let g_lo = emit.x0.div_ceil(6).min(ng);
        let g_hi = (emit.x1 / 6).min(ng);
        if g_lo < g_hi {
            if g_lo > 0 {
                emit_one(g_lo - 1, emit);
            }
            emit_fuji_xtrans_plane_span(l0, g_lo..g_hi, emit.x0, pass, emit);
            if g_hi < ng {
                emit_one(g_hi, emit);
            }
            return;
        }
    }
    let g0 = (emit.x0 / 6).min(ng);
    let g1 = emit.x1.div_ceil(6).min(ng);
    for g in g0..g1 {
        emit_one(g, emit);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_fuji_xtrans_pass_fast<const RB: u32, const MA: u8, const MB: u8, C: FujiFastCoder<RB>>(
    planes: (&mut FujiLineRing, &mut FujiLineRing),
    passes: (FujiPlanePass, FujiPlanePass),
    lw: usize,
    br: &mut FujiFastBits<'_>,
    grads: (&mut C, &mut C),
    emit: &mut FujiMacroEmit<'_>,
) -> Result<(), FujiFastErr> {
    let (pa, pb) = planes;
    let (ge, go) = grads;
    pa.begin_line(lw);
    pb.begin_line(lw);
    let len = 2 * lw + 2;
    {
        let (a2, a1, a0) = (&pa.l2[..len], &pa.l1[..len], &mut pa.l0[..len]);
        let (b2, b1, b0) = (&pb.l2[..len], &pb.l1[..len], &mut pb.l0[..len]);
        for g in 0..2usize {
            let pe = 4 * g;
            br.refill_fast();
            fuji_even_mode_fast::<RB, MA, false, C>(a2, a1, a0, pe, br, ge)?;
            fuji_even_mode_fast::<RB, MB, false, C>(b2, b1, b0, pe, br, ge)?;
            fuji_even_mode_fast::<RB, MA, true, C>(a2, a1, a0, pe + 2, br, ge)?;
            fuji_even_mode_fast::<RB, MB, true, C>(b2, b1, b0, pe + 2, br, ge)?;
        }

        let mut i = 4usize;
        while i + 2 <= lw {
            let pe = 2 * i;
            let po = pe - 7;
            br.refill_fast();
            fuji_even_mode_fast::<RB, MA, false, C>(a2, a1, a0, pe, br, ge)?;
            fuji_even_mode_fast::<RB, MB, false, C>(b2, b1, b0, pe, br, ge)?;
            fuji_odd_fast_c::<RB, C>(a1, a0, po, br, go)?;
            fuji_odd_fast_c::<RB, C>(b1, b0, po, br, go)?;
            br.refill_fast();
            fuji_even_mode_fast::<RB, MA, true, C>(a2, a1, a0, pe + 2, br, ge)?;
            fuji_even_mode_fast::<RB, MB, true, C>(b2, b1, b0, pe + 2, br, ge)?;
            fuji_odd_fast_c::<RB, C>(a1, a0, po + 2, br, go)?;
            fuji_odd_fast_c::<RB, C>(b1, b0, po + 2, br, go)?;
            i += 2;
        }

        for j in lw - 4..lw {
            let po = 2 * j + 1;
            br.refill_fast();
            fuji_odd_fast_c::<RB, C>(a1, a0, po, br, go)?;
            fuji_odd_fast_c::<RB, C>(b1, b0, po, br, go)?;
        }

        if emit.any {
            emit_fuji_xtrans_plane(a0, lw, passes.0, emit);
            emit_fuji_xtrans_plane(b0, lw, passes.1, emit);
        }
    }
    pa.rotate();
    pb.rotate();
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn decode_fuji_xtrans_macro_fast<const RB: u32, C: FujiFastCoder<RB>>(
    planes: (&mut FujiLineRing, &mut FujiLineRing, &mut FujiLineRing),
    lw: usize,
    br: &mut FujiFastBits<'_>,
    ge: &mut [C; 3],
    go: &mut [C; 3],
    emit: &mut FujiMacroEmit<'_>,
) -> Result<(), FujiFastErr> {
    use FujiEvenMode::{All, EvenIdx, Interp, OddIdx};
    let pp = |even, odd_even_j, odd_odd_j| FujiPlanePass {
        even,
        odd_even_j,
        odd_odd_j,
    };
    let (r, g, b) = planes;
    decode_fuji_xtrans_pass_fast::<RB, 0, 1, C>(
        (r, g),
        (pp(Interp, (0, 2), (1, 5)), pp(All(0), (0, 1), (0, 4))),
        lw,
        br,
        (&mut ge[0], &mut go[0]),
        emit,
    )?;
    decode_fuji_xtrans_pass_fast::<RB, 1, 0, C>(
        (g, b),
        (pp(All(1), (1, 1), (1, 4)), pp(Interp, (1, 2), (0, 5))),
        lw,
        br,
        (&mut ge[1], &mut go[1]),
        emit,
    )?;
    decode_fuji_xtrans_pass_fast::<RB, 3, 0, C>(
        (r, g),
        (pp(OddIdx(2), (2, 1), (3, 5)), pp(Interp, (2, 2), (2, 5))),
        lw,
        br,
        (&mut ge[2], &mut go[2]),
        emit,
    )?;
    decode_fuji_xtrans_pass_fast::<RB, 1, 2, C>(
        (g, b),
        (pp(All(3), (3, 1), (3, 4)), pp(EvenIdx(2), (3, 2), (2, 4))),
        lw,
        br,
        (&mut ge[0], &mut go[0]),
        emit,
    )?;
    decode_fuji_xtrans_pass_fast::<RB, 2, 1, C>(
        (r, g),
        (pp(EvenIdx(5), (4, 2), (5, 4)), pp(All(4), (4, 1), (4, 4))),
        lw,
        br,
        (&mut ge[1], &mut go[1]),
        emit,
    )?;
    decode_fuji_xtrans_pass_fast::<RB, 0, 3, C>(
        (g, b),
        (pp(Interp, (5, 2), (5, 5)), pp(OddIdx(5), (5, 1), (4, 5))),
        lw,
        br,
        (&mut ge[2], &mut go[2]),
        emit,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_fuji_xtrans_lossless_fast<const RB: u32>(
    src: &[u8],
    spec: FujiBlockDecodeSpec<'_>,
    stop_lines: usize,
    full_x: bool,
    dst: &mut [u16],
) -> ImgResult<(usize, u64, u32)> {
    let lw = spec.block_size / 3;
    let mut r = FujiLineRing::new(lw);
    let mut g = FujiLineRing::new(lw);
    let mut b = FujiLineRing::new(lw);
    let mut ge = [fuji_init_fast_grads::<RB>(); 3];
    let mut go = [fuji_init_fast_grads::<RB>(); 3];
    let mut br = FujiFastBits::new(src);
    let res = (|| -> Result<(), FujiFastErr> {
        for ml in 0..stop_lines {
            let mut emit = make_fuji_emit(dst, spec, ml, full_x);
            decode_fuji_xtrans_macro_fast::<RB, _>(
                (&mut r, &mut g, &mut b),
                lw,
                &mut br,
                &mut ge,
                &mut go,
                &mut emit,
            )?;
        }
        Ok(())
    })();
    res.map_err(FujiFastErr::into_img_err)?;
    Ok(br.finish())
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_fuji_xtrans_lossy_fast<const RB: u32>(
    src: &[u8],
    spec: FujiBlockDecodeSpec<'_>,
    qt: &[u8],
    stop_lines: usize,
    full_x: bool,
    dst: &mut [u16],
) -> ImgResult<(usize, u64, u32)> {
    let lw = spec.block_size / 3;
    let mut r = FujiLineRing::new(lw);
    let mut g = FujiLineRing::new(lw);
    let mut b = FujiLineRing::new(lw);
    let mut slots = [
        FujiParams::with_q(spec.raw_bits, 0),
        FujiParams::with_q(spec.raw_bits, 1),
        FujiParams::with_q(spec.raw_bits, 2),
        FujiParams::with_q(spec.raw_bits, 0),
    ];
    let init_slots = [
        fuji_init_fast_grads_with_sum::<RB>(slots[0].init_sum),
        fuji_init_fast_grads_with_sum::<RB>(slots[1].init_sum),
        fuji_init_fast_grads_with_sum::<RB>(slots[2].init_sum),
        fuji_init_fast_grads_with_sum::<RB>(slots[3].init_sum),
    ];
    let mut ge = [init_slots; 3];
    let mut go = [init_slots; 3];
    let mut prev_qv: Option<u8> = None;
    let mut slot_lut = [3u8; 8];
    let mut br = FujiFastBits::new(src);
    let res = (|| -> Result<(), FujiFastErr> {
        for (ml, &qv) in qt.iter().enumerate().take(stop_lines) {
            if prev_qv != Some(qv) {
                slots[3] = FujiParams::with_q(spec.raw_bits, qv);
                let fresh = fuji_init_fast_grads_with_sum::<RB>(slots[3].init_sum);
                for gi in 0..3 {
                    ge[gi][3] = fresh;
                    go[gi][3] = fresh;
                }
                let s0 = if qv > 0 { 0 } else { 3 };
                let s1 = if qv > 1 { 1 } else { 3 };
                let s2 = if qv > 2 { 2 } else { 3 };
                slot_lut = [s0, s0, s0, s0, s0, s0, s1, s2];
                prev_qv = Some(qv);
            }
            let [ge0, ge1, ge2] = &mut ge;
            let [go0, go1, go2] = &mut go;
            let mut even = [
                FujiFastLossyCoder {
                    slot_lut,
                    slots: &slots,
                    grads: ge0,
                },
                FujiFastLossyCoder {
                    slot_lut,
                    slots: &slots,
                    grads: ge1,
                },
                FujiFastLossyCoder {
                    slot_lut,
                    slots: &slots,
                    grads: ge2,
                },
            ];
            let mut odd = [
                FujiFastLossyCoder {
                    slot_lut,
                    slots: &slots,
                    grads: go0,
                },
                FujiFastLossyCoder {
                    slot_lut,
                    slots: &slots,
                    grads: go1,
                },
                FujiFastLossyCoder {
                    slot_lut,
                    slots: &slots,
                    grads: go2,
                },
            ];
            let mut emit = make_fuji_emit(dst, spec, ml, full_x);
            decode_fuji_xtrans_macro_fast::<RB, _>(
                (&mut r, &mut g, &mut b),
                lw,
                &mut br,
                &mut even,
                &mut odd,
                &mut emit,
            )?;
        }
        Ok(())
    })();
    res.map_err(FujiFastErr::into_img_err)?;
    Ok(br.finish())
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_fuji_bayer_lossless_fast<const RB: u32>(
    src: &[u8],
    spec: FujiBlockDecodeSpec<'_>,
    stop_lines: usize,
    full_x: bool,
    dst: &mut [u16],
) -> ImgResult<(usize, u64, u32)> {
    let lw = spec.block_size / 4;
    let len = 2 * lw + 2;
    let mut c0 = FujiLineRing::new(lw);
    let mut g = FujiLineRing::new(lw);
    let mut c1 = FujiLineRing::new(lw);
    let mut ge = [fuji_init_fast_grads::<RB>(); 3];
    let mut go = [fuji_init_fast_grads::<RB>(); 3];
    let g_first = matches!(spec.base_cfa, CfaPattern::Grbg | CfaPattern::Gbrg);
    let mut br = FujiFastBits::new(src);
    let res = (|| -> Result<(), FujiFastErr> {
        for ml in 0..stop_lines {
            let mut emit = make_fuji_emit(dst, spec, ml, full_x);
            for ry in 0..6usize {
                let (pa, pb) = match (ry & 1, g_first) {
                    (0, false) => (&mut c0, &mut g),
                    (1, false) => (&mut g, &mut c1),
                    (0, true) => (&mut g, &mut c0),
                    _ => (&mut c1, &mut g),
                };
                let gi = ry % 3;
                let ge_r = &mut ge[gi];
                let go_r = &mut go[gi];
                pa.begin_line(lw);
                pb.begin_line(lw);
                {
                    let (a2, a1, a0) = (&pa.l2[..len], &pa.l1[..len], &mut pa.l0[..len]);
                    let (b2, b1, b0) = (&pb.l2[..len], &pb.l1[..len], &mut pb.l0[..len]);
                    for i in 0..4usize {
                        let pe = 2 * i;
                        br.refill_fast();
                        fuji_even_fast::<RB, true>(a2, a1, a0, pe, &mut br, ge_r)?;
                        fuji_even_fast::<RB, true>(b2, b1, b0, pe, &mut br, ge_r)?;
                    }
                    for i in 4..lw {
                        let pe = 2 * i;
                        let po = pe - 7;
                        br.refill_fast();
                        fuji_even_fast::<RB, true>(a2, a1, a0, pe, &mut br, ge_r)?;
                        fuji_even_fast::<RB, true>(b2, b1, b0, pe, &mut br, ge_r)?;
                        fuji_odd_fast::<RB>(a1, a0, po, &mut br, go_r)?;
                        fuji_odd_fast::<RB>(b1, b0, po, &mut br, go_r)?;
                    }
                    for j in lw - 4..lw {
                        let po = 2 * j + 1;
                        br.refill_fast();
                        fuji_odd_fast::<RB>(a1, a0, po, &mut br, go_r)?;
                        fuji_odd_fast::<RB>(b1, b0, po, &mut br, go_r)?;
                    }
                    if emit.full {
                        let base = emit.row_base[ry];
                        let row = &mut emit.dst[base..base + 4 * lw];
                        let mask = emit.mask;
                        for (i, out4) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                            let p = 2 * i + 1;
                            out4[0] = a0[p] & mask;
                            out4[1] = b0[p] & mask;
                            out4[2] = a0[p + 1] & mask;
                            out4[3] = b0[p + 1] & mask;
                        }
                    } else if emit.any && emit.row_on[ry] {
                        for i in 0..lw {
                            let p = 2 * i + 1;
                            emit.put(ry, 4 * i, a0[p]);
                            emit.put(ry, 4 * i + 1, b0[p]);
                            emit.put(ry, 4 * i + 2, a0[p + 1]);
                            emit.put(ry, 4 * i + 3, b0[p + 1]);
                        }
                    }
                }
                pa.rotate();
                pb.rotate();
            }
        }
        Ok(())
    })();
    res.map_err(FujiFastErr::into_img_err)?;
    Ok(br.finish())
}

fn decode_fuji_block_into(
    src: &[u8],
    spec: FujiBlockDecodeSpec<'_>,
    dst: &mut [u16],
) -> ImgResult<()> {
    let mut br = MsbBitReader::new(src, "Fuji compressed RAF");
    let stop_lines = spec.local_y1.div_ceil(FUJI_MACRO_ROWS as usize);
    let bs = spec.block_size;
    let full_x = spec.local_x0 == 0 && spec.local_x1 == bs;

    #[cfg(not(target_arch = "wasm32"))]
    let fast_state = match spec.q_table {
        None => {
            if spec.base_cfa == CfaPattern::XTrans6x6 {
                let lw = bs / 3;
                if lw >= 4 && (lw & 1) == 0 {
                    match spec.raw_bits {
                        14 => Some(decode_fuji_xtrans_lossless_fast::<14>(
                            src, spec, stop_lines, full_x, dst,
                        )?),
                        12 => Some(decode_fuji_xtrans_lossless_fast::<12>(
                            src, spec, stop_lines, full_x, dst,
                        )?),
                        _ => None,
                    }
                } else {
                    None
                }
            } else if bs / 4 >= 4 {
                match spec.raw_bits {
                    14 => Some(decode_fuji_bayer_lossless_fast::<14>(
                        src, spec, stop_lines, full_x, dst,
                    )?),
                    12 => Some(decode_fuji_bayer_lossless_fast::<12>(
                        src, spec, stop_lines, full_x, dst,
                    )?),
                    _ => None,
                }
            } else {
                None
            }
        }
        Some(qt) if spec.base_cfa == CfaPattern::XTrans6x6 => {
            let lw = bs / 3;
            if lw >= 4 && (lw & 1) == 0 {
                match spec.raw_bits {
                    14 => Some(decode_fuji_xtrans_lossy_fast::<14>(
                        src, spec, qt, stop_lines, full_x, dst,
                    )?),
                    12 => Some(decode_fuji_xtrans_lossy_fast::<12>(
                        src, spec, qt, stop_lines, full_x, dst,
                    )?),
                    _ => None,
                }
            } else {
                None
            }
        }
        Some(_) => None,
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some((pos, buf, bits_left)) = fast_state {
        br.set_state(pos, buf, bits_left);
        if stop_lines == spec.total_lines && !br.remaining_all_zero(FUJI_MAX_TRAILING_PAD_BYTES) {
            return Err(ImgError::malformed(
                "Fuji compressed RAF strip has non-zero or excessive trailing padding",
                None,
            ));
        }
        return Ok(());
    }

    if spec.base_cfa == CfaPattern::XTrans6x6 {
        let lw = bs / 3;
        let mut r = FujiLineRing::new(lw);
        let mut g = FujiLineRing::new(lw);
        let mut b = FujiLineRing::new(lw);
        if let Some(qt) = spec.q_table {
            let mut slots = [
                FujiParams::with_q(spec.raw_bits, 0),
                FujiParams::with_q(spec.raw_bits, 1),
                FujiParams::with_q(spec.raw_bits, 2),
                FujiParams::with_q(spec.raw_bits, 0),
            ];
            let init_slots = [
                fuji_init_grads(slots[0]),
                fuji_init_grads(slots[1]),
                fuji_init_grads(slots[2]),
                fuji_init_grads(slots[3]),
            ];
            let mut ge = [init_slots; 3];
            let mut go = [init_slots; 3];
            let mut prev_qv: Option<u8> = None;
            for (ml, &qv) in qt.iter().enumerate().take(stop_lines) {
                if prev_qv != Some(qv) {
                    slots[3] = FujiParams::with_q(spec.raw_bits, qv);
                    let fresh = fuji_init_grads(slots[3]);
                    for gi in 0..3 {
                        ge[gi][3] = fresh;
                        go[gi][3] = fresh;
                    }
                    prev_qv = Some(qv);
                }
                let [ge0, ge1, ge2] = &mut ge;
                let [go0, go1, go2] = &mut go;
                let mut even = [
                    FujiLossyCoder {
                        qv,
                        slots: &slots,
                        grads: ge0,
                    },
                    FujiLossyCoder {
                        qv,
                        slots: &slots,
                        grads: ge1,
                    },
                    FujiLossyCoder {
                        qv,
                        slots: &slots,
                        grads: ge2,
                    },
                ];
                let mut odd = [
                    FujiLossyCoder {
                        qv,
                        slots: &slots,
                        grads: go0,
                    },
                    FujiLossyCoder {
                        qv,
                        slots: &slots,
                        grads: go1,
                    },
                    FujiLossyCoder {
                        qv,
                        slots: &slots,
                        grads: go2,
                    },
                ];
                let mut emit = make_fuji_emit(dst, spec, ml, full_x);
                decode_fuji_xtrans_macro(
                    (&mut r, &mut g, &mut b),
                    lw,
                    &mut br,
                    &mut even,
                    &mut odd,
                    &mut emit,
                )?;
            }
        } else {
            let params = FujiParams::new(spec.raw_bits);
            let mut ge = [fuji_init_grads(params); 3];
            let mut go = [fuji_init_grads(params); 3];
            let [ge0, ge1, ge2] = &mut ge;
            let [go0, go1, go2] = &mut go;
            let mut even = [
                FujiLosslessCoder { params, grads: ge0 },
                FujiLosslessCoder { params, grads: ge1 },
                FujiLosslessCoder { params, grads: ge2 },
            ];
            let mut odd = [
                FujiLosslessCoder { params, grads: go0 },
                FujiLosslessCoder { params, grads: go1 },
                FujiLosslessCoder { params, grads: go2 },
            ];
            for ml in 0..stop_lines {
                let mut emit = make_fuji_emit(dst, spec, ml, full_x);
                decode_fuji_xtrans_macro(
                    (&mut r, &mut g, &mut b),
                    lw,
                    &mut br,
                    &mut even,
                    &mut odd,
                    &mut emit,
                )?;
            }
        }
    } else {
        // 2x2 Bayer 0x4953 (raw_type = 0): 6-row macro-lines sharing one G rolling ring
        // with lag-4 interleaved even/odd pairs and `ry % 3` gradient contexts.
        let params = FujiParams::new(spec.raw_bits);
        let mut ge = [fuji_init_grads(params); 3];
        let mut go = [fuji_init_grads(params); 3];
        let lw = bs / 4;
        let mut c0 = FujiLineRing::new(lw);
        let mut g = FujiLineRing::new(lw);
        let mut c1 = FujiLineRing::new(lw);
        let g_first = matches!(spec.base_cfa, CfaPattern::Grbg | CfaPattern::Gbrg);

        for ml in 0..stop_lines {
            let mut emit = make_fuji_emit(dst, spec, ml, full_x);
            for ry in 0..6usize {
                let (pa, pb) = match (ry & 1, g_first) {
                    (0, false) => (&mut c0, &mut g),
                    (1, false) => (&mut g, &mut c1),
                    (0, true) => (&mut g, &mut c0),
                    _ => (&mut c1, &mut g),
                };
                let gi = ry % 3;
                let mut ce = FujiLosslessCoder {
                    params,
                    grads: &mut ge[gi],
                };
                let mut co = FujiLosslessCoder {
                    params,
                    grads: &mut go[gi],
                };
                pa.begin_line(lw);
                pb.begin_line(lw);
                for i in 0..lw + 4 {
                    if i < lw {
                        let va = pa.decode_even(2 * i, &mut br, &mut ce)?;
                        let vb = pb.decode_even(2 * i, &mut br, &mut ce)?;
                        emit.put(ry, 4 * i, va);
                        emit.put(ry, 4 * i + 1, vb);
                    }
                    if i >= 4 {
                        let j = i - 4;
                        let va = pa.decode_odd(2 * j + 1, &mut br, &mut co)?;
                        let vb = pb.decode_odd(2 * j + 1, &mut br, &mut co)?;
                        emit.put(ry, 4 * j + 2, va);
                        emit.put(ry, 4 * j + 3, vb);
                    }
                }
                pa.rotate();
                pb.rotate();
            }
        }
    }

    if stop_lines == spec.total_lines && !br.remaining_all_zero(FUJI_MAX_TRAILING_PAD_BYTES) {
        return Err(ImgError::malformed(
            "Fuji compressed RAF strip has non-zero or excessive trailing padding",
            None,
        ));
    }
    Ok(())
}

fn decode_compressed_region(
    dctx: DecodeCtx<'_>,
    sensor_w: u32,
    cp: &FujiCompressedPlan,
    roi: Region,
) -> ImgResult<(Vec<u16>, u64)> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let is_xtrans = cp.base_cfa == CfaPattern::XTrans6x6;
    let spans = intersecting_strips(cp.strips.iter().map(|s| s.rows), roi);

    let mut roi_payload = 0u64;
    let mut max_scratch = 0u64;
    for sp in &spans {
        let s = &cp.strips[sp.idx];
        let bx0 = (roi.x / s.block_size) as usize;
        let bx1 = ((roi.x_end() - 1) / s.block_size) as usize;
        let line_scratch = fuji_line_scratch_bytes(s.block_size, is_xtrans);
        for b in &s.blocks[bx0..=bx1] {
            roi_payload = roi_payload.saturating_add(b.byte_count);
            max_scratch = max_scratch.max(b.byte_count.saturating_add(line_scratch));
        }
    }
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(max_scratch))?;
    let px = alloc_px_count(out_bytes)?;

    let decode_strip_band = |sp: super::StripSpan, band: &mut [u16]| -> ImgResult<()> {
        let s = &cp.strips[sp.idx];
        let bx0 = roi.x / s.block_size;
        let bx1 = (roi.x_end() - 1) / s.block_size;
        for bx in bx0..=bx1 {
            let b = s.blocks[bx as usize];
            let block_x0 = bx * s.block_size;
            let block_x1 = (block_x0 + s.block_size).min(sensor_w);
            let ix0 = block_x0.max(roi.x);
            let ix1 = block_x1.min(roi.x_end());
            let buf = dctx.borrow_chunk(b.offset, b.byte_count)?;
            decode_fuji_block_into(
                &buf,
                FujiBlockDecodeSpec {
                    block_size: s.block_size as usize,
                    total_lines: s.total_lines as usize,
                    raw_bits: s.raw_bits,
                    base_cfa: cp.base_cfa,
                    q_table: s.block_q_table(bx as usize),
                    local_x0: (ix0 - block_x0) as usize,
                    local_x1: (ix1 - block_x0) as usize,
                    local_y0: (sp.iy0 - sp.strip_y0) as usize,
                    local_y1: (sp.iy1 - sp.strip_y0) as usize,
                    dst_x0: (ix0 - roi.x) as usize,
                    dst_stride: roi.w as usize,
                    mask: dctx.mask,
                },
                band,
            )?;
        }
        Ok(())
    };

    // Multi-strip TIFF Compression=65000: parallelize across horizontal row bands directly.
    let row_workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(spans.len(), out_bytes, max_scratch, dctx.budget)
    } else {
        1
    };
    if row_workers > 1
        && let Some(run) = dctx.exec.executor
    {
        let mut out = vec![0u16; px];
        let heights: Vec<u32> = spans.iter().map(|sp| sp.iy1 - sp.iy0).collect();
        let mut bands = split_row_bands(&mut out, roi.w as usize, &heights);
        let mut base = 0usize;
        while base < bands.len() {
            let end = (base + row_workers).min(bands.len());
            let batch = &spans[base..end];
            run(&mut bands[base..end], &|i, band| {
                decode_strip_band(batch[i], band)
            })?;
            base = end;
        }
        return Ok((out, max_scratch));
    }

    // Single horizontal strip with multiple vertical Fuji blocks: dispatch bounded batches into
    // reusable column-strip slots sized to `min(block_size, roi.w) * roi.h`.
    if spans.len() == 1
        && dctx.source.is_seekable()
        && let Some(run) = dctx.exec.executor
    {
        let sp = spans[0];
        let s = &cp.strips[sp.idx];
        let bx0 = roi.x / s.block_size;
        let bx1 = (roi.x_end() - 1) / s.block_size;
        let bx_count = (bx1 - bx0 + 1) as usize;
        if bx_count > 1 {
            let slot_w = s.block_size.min(roi.w);
            let slot_bytes = check_mosaic_bytes(slot_w, roi.h, dctx.budget)?;
            let slot_px = alloc_px_count(slot_bytes)?;
            let col_workers = dctx.exec.active_workers(
                bx_count,
                out_bytes,
                max_scratch.saturating_add(slot_bytes),
                dctx.budget,
            );
            if col_workers > 1 {
                let mut out = vec![0u16; px];
                let mut slots = vec![vec![0u16; slot_px]; col_workers];
                let rw = roi.w as usize;
                let rh = roi.h as usize;
                let mut base = 0usize;
                while base < bx_count {
                    let batch = (bx_count - base).min(col_workers);
                    {
                        let mut refs: Vec<&mut [u16]> =
                            slots[..batch].iter_mut().map(Vec::as_mut_slice).collect();
                        run(&mut refs, &|i, slot| {
                            let bx = bx0 + (base + i) as u32;
                            let b = s.blocks[bx as usize];
                            let block_x0 = bx * s.block_size;
                            let block_x1 = (block_x0 + s.block_size).min(sensor_w);
                            let ix0 = block_x0.max(roi.x);
                            let ix1 = block_x1.min(roi.x_end());
                            let copy_w = (ix1 - ix0) as usize;
                            let buf = dctx.borrow_chunk(b.offset, b.byte_count)?;
                            decode_fuji_block_into(
                                &buf,
                                FujiBlockDecodeSpec {
                                    block_size: s.block_size as usize,
                                    total_lines: s.total_lines as usize,
                                    raw_bits: s.raw_bits,
                                    base_cfa: cp.base_cfa,
                                    q_table: s.block_q_table(bx as usize),
                                    local_x0: (ix0 - block_x0) as usize,
                                    local_x1: (ix1 - block_x0) as usize,
                                    local_y0: (sp.iy0 - sp.strip_y0) as usize,
                                    local_y1: (sp.iy1 - sp.strip_y0) as usize,
                                    dst_x0: 0,
                                    dst_stride: copy_w,
                                    mask: dctx.mask,
                                },
                                slot,
                            )
                        })?;
                    }
                    for (i, slot) in slots[..batch].iter().enumerate() {
                        let bx = bx0 + (base + i) as u32;
                        let block_x0 = bx * s.block_size;
                        let block_x1 = (block_x0 + s.block_size).min(sensor_w);
                        let ix0 = block_x0.max(roi.x);
                        let ix1 = block_x1.min(roi.x_end());
                        let copy_w = (ix1 - ix0) as usize;
                        let dst_x0 = (ix0 - roi.x) as usize;
                        for y in 0..rh {
                            let src_row = &slot[y * copy_w..(y + 1) * copy_w];
                            let dst_row = &mut out[y * rw + dst_x0..y * rw + dst_x0 + copy_w];
                            dst_row.copy_from_slice(src_row);
                        }
                    }
                    base += batch;
                }
                return Ok((out, max_scratch));
            }
        }
    }

    let mut out = vec![0u16; px];
    let rw = roi.w as usize;
    for sp in spans {
        let d0 = ((sp.iy0 - roi.y) as usize) * rw;
        let d1 = ((sp.iy1 - roi.y) as usize) * rw;
        decode_strip_band(sp, &mut out[d0..d1])?;
    }
    Ok((out, max_scratch))
}

fn decode_raw_region(
    dctx: DecodeCtx<'_>,
    plan: &RafPlan,
    pack: RawPackFormat,
    roi: Region,
) -> ImgResult<Vec<u16>> {
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let stride = pack.min_row_bytes(plan.sensor_w)?;
    let stride_u64 = stride as u64;
    let row_off = plan
        .cfa_offset
        .checked_add(u64::from(roi.y).saturating_mul(stride_u64))
        .ok_or_else(|| ImgError::overflow("raf_raw_roi_offset", Some(plan.cfa_offset), None))?;
    let read_len = u64::from(roi.h)
        .checked_mul(stride_u64)
        .ok_or_else(|| ImgError::overflow("raf_raw_roi_bytes", None, None))?;
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(read_len))?;
    let px = alloc_px_count(out_bytes)?;
    if roi.x == 0 && roi.w == plan.sensor_w {
        dctx.budget
            .check_alloc_bytes(out_bytes.saturating_add(read_len))?;
        let buf = read_chunk_bytes(dctx.source, row_off, read_len, dctx.budget)?;
        let mut out = Vec::with_capacity(px);
        unpack_packed_rows(
            &buf,
            plan.sensor_w as usize,
            roi.h as usize,
            pack,
            stride,
            &mut out,
        )?;
        return Ok(out);
    }
    let row_scratch_bytes = u64::from(plan.sensor_w).saturating_mul(2);
    dctx.budget.check_alloc_bytes(
        out_bytes
            .saturating_add(read_len)
            .saturating_add(row_scratch_bytes),
    )?;
    let buf = read_chunk_bytes(dctx.source, row_off, read_len, dctx.budget)?;
    let sw = plan.sensor_w as usize;
    let rx = roi.x as usize;
    let rw = roi.w as usize;
    let mut row_tmp = Vec::with_capacity(sw);
    let mut out = Vec::with_capacity(px);
    for y in 0..(roi.h as usize) {
        row_tmp.clear();
        unpack_packed_rows(
            &buf[y * stride..(y + 1) * stride],
            sw,
            1,
            pack,
            stride,
            &mut row_tmp,
        )?;
        out.extend_from_slice(&row_tmp[rx..rx + rw]);
    }
    Ok(out)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: RafPlan,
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

/// Decode a spatial ROI `(x, y, width, height)` from a Fujifilm RAF container, reading and
/// decoding only intersecting raw rows, TIFF strips, or compressed horizontal/vertical strips,
/// and shifting both Bayer and 6×6 X-Trans CFA phases for arbitrary `(x, y)` origins.
pub(super) fn decode_roi(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &RafPlan,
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
    plan: &RafPlan,
    rect: (u32, u32, u32, u32),
    already_read: u64,
    budget: &ResourceBudget,
    exec: RawExec<'_>,
) -> ImgResult<RawMosaicBuffer> {
    let roi = Region::from_rect(rect)?;
    let (crop_x, crop_y) = plan.crop.map_or((0, 0), |c| (c.left, c.top));
    let sensor_roi = Region::from_rect((
        crop_x
            .checked_add(roi.x)
            .ok_or_else(|| ImgError::overflow("raf_sensor_roi_x", None, None))?,
        crop_y
            .checked_add(roi.y)
            .ok_or_else(|| ImgError::overflow("raf_sensor_roi_y", None, None))?,
        roi.w,
        roi.h,
    ))?;
    let mask = u16::MAX >> (16 - meta.bit_depth.bits());
    let mut sub_exec = exec;
    sub_exec.direct = exec.direct.and_then(|(bytes, meter)| {
        let start = usize::try_from(plan.cfa_offset).ok()?;
        let len = usize::try_from(plan.cfa_length).ok()?;
        let end = start.checked_add(len)?;
        Some((bytes.get(start..end)?, meter))
    });
    let mut min_ws = None;
    let (samples, seek_tier) = match &plan.encoding {
        RafEncoding::Raw(pack) => {
            let dctx = DecodeCtx {
                source,
                budget,
                already_read,
                mask,
                exec,
            };
            (
                decode_raw_region(dctx, plan, *pack, sensor_roi)?,
                SeekTier::TierBStrip1D,
            )
        }
        RafEncoding::TiffPacked(strips) => {
            let sub = SubSliceSource::new(source, plan.cfa_offset, plan.cfa_length);
            let dctx = DecodeCtx {
                source: &sub,
                budget,
                already_read,
                mask,
                exec: sub_exec,
            };
            (
                decode_packed_strips_region(
                    dctx,
                    plan.sensor_w,
                    plan.sensor_h,
                    strips,
                    sensor_roi,
                )?,
                SeekTier::TierBStrip1D,
            )
        }
        RafEncoding::TiffLjpeg(strips) => {
            let sub = SubSliceSource::new(source, plan.cfa_offset, plan.cfa_length);
            let dctx = DecodeCtx {
                source: &sub,
                budget,
                already_read,
                mask,
                exec: sub_exec,
            };
            (
                decode_ljpeg_strips_region(dctx, plan.sensor_w, plan.sensor_h, strips, sensor_roi)?,
                SeekTier::TierCSequential,
            )
        }
        RafEncoding::Compressed(cp) => {
            let sub = SubSliceSource::new(source, plan.cfa_offset, plan.cfa_length);
            let dctx = DecodeCtx {
                source: &sub,
                budget,
                already_read,
                mask,
                exec: sub_exec,
            };
            let (out, scratch) = decode_compressed_region(dctx, plan.sensor_w, cp, sensor_roi)?;
            min_ws = Some(scratch);
            (out, SeekTier::TierBStrip1D)
        }
    };
    let (roi_cfa, roi_xtrans) = shift_cfa_for_crop(
        meta.cfa_pattern,
        meta.xtrans_pattern,
        CropRect {
            left: roi.x,
            top: roi.y,
            width: roi.w,
            height: roi.h,
        },
    )?;
    let mut roi_meta = meta.clone();
    roi_meta.width = roi.w;
    roi_meta.height = roi.h;
    roi_meta.cfa_pattern = roi_cfa;
    roi_meta.xtrans_pattern = roi_xtrans;
    roi_meta.estimated_live_bytes = u64::from(roi.w)
        .saturating_mul(u64::from(roi.h))
        .saturating_mul(2);
    let mut mosaic = build_mosaic(&roi_meta, samples, seek_tier, None)?;
    if let Some(ws) = min_ws {
        mosaic.capabilities.supports_roi = true;
        mosaic.capabilities.min_working_set_bytes = ws;
    }
    Ok(mosaic)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    fn push_bits(bits: &mut Vec<bool>, val: u32, n: u32) {
        for i in (0..n).rev() {
            bits.push(i < 32 && ((val >> i) & 1) != 0);
        }
    }

    fn pack_bits(bits: &[bool]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                out[i / 8] |= 1 << (7 - (i % 8));
            }
        }
        out
    }

    #[test]
    fn fuji_lossy_fast_coder_matches_slow_and_handles_escape_and_range() {
        for qv in [0u8, 1, 2, 3, 7, 15] {
            let slots = [
                FujiParams::with_q(14, 0),
                FujiParams::with_q(14, 1),
                FujiParams::with_q(14, 2),
                FujiParams::with_q(14, qv),
            ];
            let mut slow_g = [
                fuji_init_grads(slots[0]),
                fuji_init_grads(slots[1]),
                fuji_init_grads(slots[2]),
                fuji_init_grads(slots[3]),
            ];
            let mut fast_g = [
                fuji_init_fast_grads_with_sum::<14>(slots[0].init_sum),
                fuji_init_fast_grads_with_sum::<14>(slots[1].init_sum),
                fuji_init_fast_grads_with_sum::<14>(slots[2].init_sum),
                fuji_init_fast_grads_with_sum::<14>(slots[3].init_sum),
            ];
            let s0 = if qv > 0 { 0 } else { 3 };
            let s1 = if qv > 1 { 1 } else { 3 };
            let s2 = if qv > 2 { 2 } else { 3 };
            let slot_lut = [s0, s0, s0, s0, s0, s0, s1, s2];

            // Build deterministic pseudo-random bitstream with frequent 1-bits (small unary runs).
            let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(qv);
            let mut data = vec![0u8; 512];
            for b in &mut data {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = ((seed >> 32) as u8) | 0x44;
            }
            let cases = [
                (0, 0, 0),
                (2, -3, 16383),
                (3, 3, 1),
                (-4, 3, 16380),
                (5, 3, 8192),
                (-40, 90, 5),
                (400, -500, 16382),
                (-1, 6, 200),
            ];
            let mut br_s = MsbBitReader::new(&data, "Fuji compressed RAF");
            let mut br_f = FujiFastBits::new(&data);
            let mut sc = FujiLossyCoder {
                qv,
                slots: &slots,
                grads: &mut slow_g,
            };
            let mut fc = FujiFastLossyCoder {
                slot_lut,
                slots: &slots,
                grads: &mut fast_g,
            };
            for i in 0..80 {
                let (d1, d2, interp) = cases[i % cases.len()];
                if i % 4 == 0 {
                    br_f.refill_fast();
                }
                let rs = sc.decode(&mut br_s, d1, d2, interp);
                let rf = FujiFastCoder::<14>::decode_fast(&mut fc, &mut br_f, d1, d2, interp);
                match (rs, rf) {
                    (Ok(a), Ok(b)) => assert_eq!(a, b, "qv={qv} i={i}"),
                    (Err(_), Err(_)) => break,
                    other => panic!("mismatch qv={qv} i={i}: {other:?}"),
                }
            }
        }

        // Escape (`zeros == max_zeros`) and `need > 56` (max_zeros=50, k=14) + range error.
        let p = FujiParams::with_q(14, 15);
        let mut bits = Vec::new();
        push_bits(&mut bits, 0, p.max_zeros);
        push_bits(&mut bits, 1, 1);
        push_bits(&mut bits, 12, p.qbpp);
        let data = pack_bits(&bits);
        let mut fb = FujiFastBits::new(&data);
        assert_eq!(
            fb.read_gr_lossy(14, p.max_zeros, p.qbpp, p.range).unwrap(),
            13
        );

        let mut bad_bits = Vec::new();
        push_bits(&mut bad_bits, 0, p.max_zeros);
        push_bits(&mut bad_bits, 1, 1);
        push_bits(&mut bad_bits, p.range - 1, p.qbpp);
        let bad_data = pack_bits(&bad_bits);
        let mut fb_bad = FujiFastBits::new(&bad_data);
        assert!(matches!(
            fb_bad.read_gr_lossy(4, p.max_zeros, p.qbpp, p.range),
            Err(FujiFastErr::Range(_, _))
        ));
    }
}
