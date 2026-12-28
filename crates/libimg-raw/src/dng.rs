use std::collections::BTreeMap;

use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    IoErrorKind, ResourceBudget, SeekTier,
};
use libimg_io::deflate::{CompressionLevel, DeflateError, compress_zlib, decompress_zlib_into};
use libimg_io::{ByteSource, CycleGuard, MeteredSource, SafeCursor};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::dcp::{DcpSeed, DngCameraProfile, read_dcp_from_ifds};
use crate::demosaic::{
    DevelopParams, PreparedBayerDevelop, StreamingBayerDeveloper, can_stream_bayer,
    develop_raw_with_opcodes, linear_srgb_rgba_f32_spec, streaming_bayer_scratch_bytes,
};
use crate::dng_opcodes::{
    DngOpcodeLists, MAX_OPCODE_LIST_BYTES, OpcodeList, OpcodePolicy, apply_opcode_list_raw_u16,
    parse_opcode_list, validate_opcode_list_header,
};
use crate::unpack::{
    RawMosaicBuffer, shift_bayer_pattern, try_alloc_vec_cap, try_alloc_vec_filled,
    unpack_row_10_be_into, unpack_row_12_be_into_with_simd, unpack_row_14_be_into,
    unpack_row_nbits_be_into, validate_bayer_pattern,
};

pub(crate) struct RefByteSource<'a, S: ByteSource + ?Sized>(pub(crate) &'a S);

impl<S: ByteSource + ?Sized> ByteSource for RefByteSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.0.len()
    }

    fn is_seekable(&self) -> bool {
        self.0.is_seekable()
    }

    fn stream_position(&self) -> Option<u64> {
        self.0.stream_position()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.0.as_slice()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.0.read_at(offset, dst)
    }
}

#[derive(Debug, Error)]
enum LjpegError {
    #[error("{0}")]
    Malformed(String),
}

impl From<LjpegError> for ImgError {
    fn from(err: LjpegError) -> Self {
        Self::malformed(err.to_string(), None)
    }
}

// Standard TIFF / DNG Tag IDs (TIFF 6.0, TIFF-EP, Adobe DNG 1.4/1.7 Spec)
const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_MAKE: u16 = 271;
const TAG_MODEL: u16 = 272;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_SUB_IFDS: u16 = 330;
const TAG_CFA_REPEAT_DIM: u16 = 33421;
const TAG_CFA_PATTERN: u16 = 33422;
const TAG_DNG_VERSION: u16 = 50706;
const TAG_DNG_BACKWARD_VERSION: u16 = 50707;
const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
const TAG_BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
const TAG_BLACK_LEVEL: u16 = 50714;
const TAG_WHITE_LEVEL: u16 = 50717;
const TAG_COLOR_MATRIX_1: u16 = 50721;
const TAG_AS_SHOT_NEUTRAL: u16 = 50728;
const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
const TAG_ACTIVE_AREA: u16 = 50829;
const TAG_OPCODE_LIST_1: u16 = 51008;
const TAG_OPCODE_LIST_2: u16 = 51009;
const TAG_OPCODE_LIST_3: u16 = 51022;

const PHOTOMETRIC_BLACK_IS_ZERO: u16 = 1;
const PHOTOMETRIC_CFA: u16 = 32803;

// TIFF Field Types
const TYPE_BYTE: u16 = 1;
const TYPE_ASCII: u16 = 2;
const TYPE_SHORT: u16 = 3;
const TYPE_LONG: u16 = 4;
const TYPE_RATIONAL: u16 = 5;
const TYPE_UNDEFINED: u16 = 7;
const TYPE_SRATIONAL: u16 = 10;
const TYPE_IFD: u16 = 13;
const TYPE_LONG8: u16 = 16;
const TYPE_IFD8: u16 = 18;

/// TIFF container byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DngEndianness {
    #[default]
    Little,
    Big,
}

/// Supported DNG pixel data compression schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DngCompression {
    #[default]
    Uncompressed,
    LosslessJpeg,
    Deflate,
}

impl DngCompression {
    pub const fn tiff_code(self) -> u16 {
        match self {
            Self::Uncompressed => 1,
            Self::LosslessJpeg => 7,
            Self::Deflate => 8,
        }
    }

    pub fn from_tiff_code(code: u16) -> ImgResult<Self> {
        match code {
            1 => Ok(Self::Uncompressed),
            7 => Ok(Self::LosslessJpeg),
            8 | 32946 => Ok(Self::Deflate),
            other => Err(ImgError::unsupported(
                format!("unsupported DNG compression tag {other}"),
                None,
            )),
        }
    }
}

/// Metadata extracted from or authored into a DNG container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DngMetadata {
    pub dng_version: [u8; 4],
    pub dng_backward_version: [u8; 4],
    pub make: Option<String>,
    pub model: Option<String>,
    pub unique_camera_model: Option<String>,
    pub width: u32,
    pub height: u32,
    pub active_area: Option<[u32; 4]>,
    pub cfa_pattern: CfaPattern,
    pub bit_depth: BitDepth,
    pub compression: DngCompression,
    pub predictor: u16,
    pub is_tiled: bool,
    pub tile_width: Option<u32>,
    pub tile_height: Option<u32>,
    pub rows_per_strip: Option<u32>,
    pub black_level: Option<[f32; 4]>,
    pub white_level: Option<[f32; 4]>,
    pub as_shot_neutral: Option<[f32; 3]>,
    pub calibration_illuminant1: Option<u16>,
    pub color_matrix_1: Option<[[f32; 3]; 3]>,
    /// Optional dual-illuminant / extended DNG camera profile parsed from IFD tags
    /// (`ColorMatrix2`, `CameraCalibration1/2`, `ForwardMatrix1/2`, `BaselineExposure`,
    /// `ProfileHueSatMap*`, `ProfileLookTable*`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_profile: Option<Box<DngCameraProfile>>,
    /// Parsed DNG `OpcodeList1`/`OpcodeList2`/`OpcodeList3` tags (`51008`/`51009`/`51022`).
    #[serde(default, skip_serializing_if = "DngOpcodeLists::is_empty")]
    pub opcode_lists: DngOpcodeLists,
    pub endianness: DngEndianness,
    pub has_subifds: bool,
    pub is_bigtiff: bool,
}

impl DngMetadata {
    /// Construct minimal valid DNG metadata from an existing [`RawMosaicBuffer`].
    pub fn from_mosaic(mosaic: &RawMosaicBuffer) -> ImgResult<Self> {
        let pattern = mosaic.pattern()?;
        let max_val = ((1u32 << mosaic.bit_depth().bits().min(16)) - 1) as f32;
        Ok(Self {
            dng_version: [1, 4, 0, 0],
            dng_backward_version: [1, 4, 0, 0],
            make: Some("Generic".to_owned()),
            model: Some("DNG Bayer".to_owned()),
            unique_camera_model: Some("Generic DNG Bayer".to_owned()),
            width: mosaic.width(),
            height: mosaic.height(),
            active_area: None,
            cfa_pattern: pattern,
            bit_depth: mosaic.bit_depth(),
            compression: DngCompression::Uncompressed,
            predictor: 1,
            is_tiled: false,
            tile_width: None,
            tile_height: None,
            rows_per_strip: Some(mosaic.height()),
            black_level: Some([0.0; 4]),
            white_level: Some([max_val; 4]),
            as_shot_neutral: Some([1.0, 1.0, 1.0]),
            calibration_illuminant1: Some(21),
            color_matrix_1: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            camera_profile: None,
            opcode_lists: DngOpcodeLists::default(),
            endianness: DngEndianness::Little,
            has_subifds: false,
            is_bigtiff: false,
        })
    }
}

/// Decoded DNG sensor mosaic paired with parsed DNG container metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DngImage {
    pub metadata: DngMetadata,
    pub mosaic: RawMosaicBuffer,
}

/// Configuration for encoding a DNG 1.4/1.7 container.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DngWriteOptions {
    pub endianness: DngEndianness,
    pub compression: DngCompression,
    /// TIFF horizontal differencing predictor (`1` = none, `2` = horizontal diff for Deflate).
    pub tiff_predictor: u16,
    /// ITU-T.81 lossless JPEG predictor selection (`1..=7`).
    pub ljpeg_predictor: u8,
    /// Encode 2-component interleaved rows in LJPEG-92 when chunk width is even.
    pub ljpeg_two_component: bool,
    /// ITU-T.81 point transform `Pt` (`0` = lossless).
    pub ljpeg_point_transform: u8,
    /// Optional ITU-T.81 DRI restart interval in MCUs (`0` = disabled).
    pub ljpeg_restart_interval: u16,
    /// `Some((tw, th))` writes a tiled DNG; `None` writes a stripped DNG.
    pub tile_size: Option<(u32, u32)>,
    /// Optional strip height when `tile_size` is `None`.
    pub rows_per_strip: Option<u32>,
    /// When `true`, IFD0 stores a preview thumbnail and links the raw CFA IFD via `SubIFDs`.
    pub emit_subifd_preview: bool,
    /// DNG version bytes (e.g. `[1, 4, 0, 0]` or `[1, 7, 1, 0]`).
    pub dng_version: [u8; 4],
}

impl Default for DngWriteOptions {
    fn default() -> Self {
        Self {
            endianness: DngEndianness::Little,
            compression: DngCompression::Uncompressed,
            tiff_predictor: 1,
            ljpeg_predictor: 1,
            ljpeg_two_component: false,
            ljpeg_point_transform: 0,
            ljpeg_restart_interval: 0,
            tile_size: None,
            rows_per_strip: None,
            emit_subifd_preview: false,
            dng_version: [1, 4, 0, 0],
        }
    }
}

/// Fast bounded check returning `true` when `src` is a TIFF/BigTIFF container carrying `DNGVersion`
/// (`50706`) or CFA `PhotometricInterpretation` (`32803`) in IFD0 or bounded `SubIFDs`.
/// Does not allocate strip/tile/metadata payloads so malformed DNGs still route to [`decode_dng`].
pub fn looks_like_dng(src: &[u8]) -> bool {
    if src.len() < 8 {
        return false;
    }
    let big_endian = match &src[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return false,
    };
    let version = read_u16_from(&src[2..4], big_endian);
    let (is_bigtiff, header_bytes, first_ifd) = match version {
        42 => (
            false,
            8u64,
            u64::from(read_u32_from(&src[4..8], big_endian)),
        ),
        43 => {
            if src.len() < 16 {
                return false;
            }
            let offset_size = read_u16_from(&src[4..6], big_endian);
            let reserved = read_u16_from(&src[6..8], big_endian);
            if offset_size != 8 || reserved != 0 {
                return false;
            }
            (true, 16u64, read_u64_from(&src[8..16], big_endian))
        }
        _ => return false,
    };
    if first_ifd < header_bytes || first_ifd >= src.len() as u64 {
        return false;
    }

    let probe_budget = ResourceBudget {
        max_ifd_entries: ResourceBudget::default().max_ifd_entries,
        max_frames: 64,
        ..ResourceBudget::strict()
    };
    let mut guard = CycleGuard::from_budget(&probe_budget);
    let count_size = if is_bigtiff { 8usize } else { 2usize };
    let entry_wire = if is_bigtiff { 20usize } else { 12usize };
    let next_wire = if is_bigtiff { 8usize } else { 4usize };
    let mut total_entries = 0u32;
    let mut queue = vec![first_ifd];

    while let Some(ifd_off) = queue.pop() {
        if ifd_off < header_bytes || guard.visit_offset(ifd_off).is_err() {
            continue;
        }
        let Ok(off_usize) = usize::try_from(ifd_off) else {
            continue;
        };
        let Some(cnt_slice) = src.get(off_usize..off_usize.saturating_add(count_size)) else {
            continue;
        };
        let raw_cnt = if is_bigtiff {
            read_u64_from(cnt_slice, big_endian)
        } else {
            u64::from(read_u16_from(cnt_slice, big_endian))
        };
        let Ok(cnt) = u32::try_from(raw_cnt) else {
            continue;
        };
        total_entries = total_entries.saturating_add(cnt);
        if total_entries > probe_budget.max_ifd_entries {
            return false;
        }
        let Some(entries_bytes) = (cnt as usize).checked_mul(entry_wire) else {
            continue;
        };
        let table_start = off_usize.saturating_add(count_size);
        let Some(table_end) = table_start.checked_add(entries_bytes) else {
            continue;
        };
        let Some(next_end) = table_end.checked_add(next_wire) else {
            continue;
        };
        if next_end > src.len() {
            continue;
        }

        for i in 0..(cnt as usize) {
            let e_off = table_start + i * entry_wire;
            let entry = &src[e_off..e_off + entry_wire];
            let tag = read_u16_from(&entry[0..2], big_endian);
            if tag == TAG_DNG_VERSION {
                return true;
            }
            let field_type = read_u16_from(&entry[2..4], big_endian);
            let fcount = if is_bigtiff {
                read_u64_from(&entry[4..12], big_endian)
            } else {
                u64::from(read_u32_from(&entry[4..8], big_endian))
            };
            let val_slice = if is_bigtiff {
                &entry[12..20]
            } else {
                &entry[8..12]
            };

            if tag == TAG_PHOTOMETRIC && fcount == 1 {
                let photo = match field_type {
                    TYPE_SHORT => Some(u64::from(read_u16_from(&val_slice[..2], big_endian))),
                    TYPE_LONG => Some(u64::from(read_u32_from(&val_slice[..4], big_endian))),
                    _ => None,
                };
                if photo == Some(u64::from(PHOTOMETRIC_CFA)) {
                    return true;
                }
            } else if tag == TAG_SUB_IFDS
                && matches!(field_type, TYPE_LONG | TYPE_IFD | TYPE_LONG8 | TYPE_IFD8)
                && (1..=32).contains(&fcount)
            {
                let elem_sz = tiff_type_size(field_type) as usize;
                let payload_sz = (fcount as usize) * elem_sz;
                let inline_cap = if is_bigtiff { 8 } else { 4 };
                let sub_bytes: Option<&[u8]> = if payload_sz <= inline_cap {
                    Some(&val_slice[..payload_sz])
                } else {
                    let ptr = if is_bigtiff {
                        read_u64_from(val_slice, big_endian)
                    } else {
                        u64::from(read_u32_from(val_slice, big_endian))
                    };
                    usize::try_from(ptr)
                        .ok()
                        .and_then(|p| p.checked_add(payload_sz).and_then(|e| src.get(p..e)))
                };
                if let Some(bytes) = sub_bytes {
                    for chunk in bytes.chunks_exact(elem_sz) {
                        let sub_off = if elem_sz == 8 {
                            read_u64_from(chunk, big_endian)
                        } else {
                            u64::from(read_u32_from(chunk, big_endian))
                        };
                        if sub_off >= header_bytes && queue.len() < 32 {
                            queue.push(sub_off);
                        }
                    }
                }
            }
        }

        let next_ifd = if is_bigtiff {
            read_u64_from(&src[table_end..next_end], big_endian)
        } else {
            u64::from(read_u32_from(&src[table_end..next_end], big_endian))
        };
        if next_ifd >= header_bytes && queue.len() < 32 {
            queue.push(next_ifd);
        }
    }

    false
}

/// Inspect a DNG container over any [`ByteSource`] using range reads and strict `CycleGuard` +
/// [`ResourceBudget`] preflight, without reading pixel strips/tiles.
pub fn preflight_dng_source<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<DngMetadata> {
    budget.validate()?;
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let plan = inspect_dng_source(&metered, budget)?;
    Ok(plan.metadata)
}

/// Decode a complete DNG CFA mosaic from a [`ByteSource`] using range reads and preflight checks.
pub fn decode_dng_source<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<DngImage> {
    budget.validate()?;
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let plan = inspect_dng_source(&metered, budget)?;
    let raw_w = plan.metadata.width;
    let raw_h = plan.metadata.height;
    let pattern = plan.metadata.cfa_pattern;
    let bit_depth = plan.metadata.bit_depth;

    let raw_px = u64::from(raw_w)
        .checked_mul(u64::from(raw_h))
        .ok_or_else(|| {
            ImgError::overflow(
                "dng_raw_pixels",
                Some(u64::from(raw_w)),
                Some(u64::from(raw_h)),
            )
        })?;
    let raw_bytes = raw_px
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("dng_raw_bytes", Some(raw_px), Some(2)))?;
    budget.check_alloc_bytes(raw_bytes)?;

    let raw_px_usize = usize::try_from(raw_px)
        .map_err(|_| ImgError::overflow("dng_raw_px_usize", Some(raw_px), None))?;
    let mut raw_samples = try_alloc_vec_filled(raw_px_usize, 0u16, budget)?;

    let mask = u16::MAX >> (16 - bit_depth.bits().min(16));
    let chunk_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.saturating_sub(raw_bytes),
        ..budget.clone()
    };

    for chunk in &plan.chunks {
        let compressed = read_chunk_bytes(&metered, chunk.offset, chunk.byte_count, &chunk_budget)?;
        decode_chunk_into_mosaic(
            &compressed,
            chunk,
            &plan,
            mask,
            &mut raw_samples,
            &chunk_budget,
        )?;
    }

    finalize_dng_image(plan, pattern, bit_depth, raw_samples)
}

fn decode_chunk_into_mosaic(
    compressed: &[u8],
    chunk: &ChunkDescriptor,
    plan: &DngInspectionPlan,
    mask: u16,
    raw_samples: &mut [u16],
    chunk_budget: &ResourceBudget,
) -> ImgResult<()> {
    let raw_w = plan.metadata.width;
    let raw_h = plan.metadata.height;
    let raw_w_usize = raw_w as usize;
    let spec = ChunkDecodeSpec {
        chunk_w: chunk.pixel_width,
        chunk_h: chunk.pixel_height,
        bits: plan.metadata.bit_depth.bits(),
        compression: plan.metadata.compression,
        predictor: plan.metadata.predictor,
        big_endian: plan.big_endian,
        total_image_raw_bytes: plan.total_image_raw_bytes,
    };
    let is_full_strip = chunk.dst_x == 0
        && chunk.pixel_width == raw_w
        && chunk.valid_width == raw_w
        && chunk.valid_height == chunk.pixel_height
        && chunk.dst_y.saturating_add(chunk.pixel_height) <= raw_h;
    if is_full_strip {
        let start = (chunk.dst_y as usize) * raw_w_usize;
        let len = (chunk.pixel_height as usize) * raw_w_usize;
        let dst = &mut raw_samples[start..start + len];
        return decode_chunk_samples_into(compressed, spec, mask, dst, chunk_budget);
    }

    let decoded = decode_chunk_samples(compressed, spec, chunk_budget)?;
    let copy_w = (chunk.valid_width as usize).min(raw_w_usize.saturating_sub(chunk.dst_x as usize));
    let copy_h =
        (chunk.valid_height as usize).min((raw_h as usize).saturating_sub(chunk.dst_y as usize));
    let chunk_w_usize = chunk.pixel_width as usize;

    for cy in 0..copy_h {
        let dst_row = (chunk.dst_y as usize + cy) * raw_w_usize + (chunk.dst_x as usize);
        let src_row = cy * chunk_w_usize;
        let dst = &mut raw_samples[dst_row..dst_row + copy_w];
        let src = &decoded[src_row..src_row + copy_w];
        if mask == u16::MAX {
            dst.copy_from_slice(src);
        } else {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s & mask;
            }
        }
    }
    Ok(())
}

fn dng_capabilities(
    plan: &DngInspectionPlan,
    final_w: u32,
    final_h: u32,
    bit_depth: BitDepth,
) -> DecodeCapabilities {
    let fallback_row_bytes = u64::from(final_w).saturating_mul(2);
    let mut caps = DecodeCapabilities {
        seek_tier: if plan.metadata.is_tiled {
            SeekTier::TierATile2D
        } else {
            SeekTier::TierBStrip1D
        },
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: bit_depth.bits(),
        min_working_set_bytes: plan.chunks.first().map_or(fallback_row_bytes, |c| {
            u64::from(c.pixel_width) * u64::from(c.pixel_height) * 2
        }),
        ..DecodeCapabilities::default()
    };
    if let (Some(tw), Some(th)) = (plan.metadata.tile_width, plan.metadata.tile_height) {
        caps = caps
            .with_normalized_tile_grid(final_w.div_ceil(tw.max(1)), final_h.div_ceil(th.max(1)));
    }
    caps
}

fn finalize_dng_image(
    plan: DngInspectionPlan,
    pattern: CfaPattern,
    bit_depth: BitDepth,
    mut raw_samples: Vec<u16>,
) -> ImgResult<DngImage> {
    let raw_w = plan.metadata.width;
    let raw_h = plan.metadata.height;
    let raw_w_usize = raw_w as usize;

    // Per Adobe DNG 1.4/1.7 spec, CFAPattern and BlackLevel are anchored at ActiveArea's
    // top-left corner `(0, 0)`, so cropping to ActiveArea keeps `pattern` unshifted.
    // Compact in place: for every row `y >= top`, `(y - top) * aw <= y * raw_w + left`.
    let (final_w, final_h) = if let Some([top, left, bottom, right]) = plan.metadata.active_area {
        if top == 0 && left == 0 && bottom == raw_h && right == raw_w {
            (raw_w, raw_h)
        } else {
            let aw = right - left;
            let ah = bottom - top;
            let aw_usize = aw as usize;
            for (dy, y) in (top..bottom).enumerate() {
                let src_start = (y as usize) * raw_w_usize + (left as usize);
                let dst_start = dy * aw_usize;
                if src_start != dst_start {
                    raw_samples.copy_within(src_start..src_start + aw_usize, dst_start);
                }
            }
            raw_samples.truncate(aw_usize * (ah as usize));
            (aw, ah)
        }
    } else {
        (raw_w, raw_h)
    };

    let caps = dng_capabilities(&plan, final_w, final_h, bit_depth);
    let mut mosaic = RawMosaicBuffer::new(final_w, final_h, pattern, bit_depth, raw_samples)?;
    mosaic.capabilities = caps;

    Ok(DngImage {
        metadata: plan.metadata,
        mosaic,
    })
}

/// Decode a spatial ROI `rect = (x, y, width, height)` from a DNG [`ByteSource`],
/// reading ONLY the strips or tiles that intersect `rect`.
pub fn decode_dng_roi_source<S: ByteSource + ?Sized>(
    source: &S,
    rect: (u32, u32, u32, u32),
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    budget.validate()?;
    let (rx, ry, rw, rh) = rect;
    if rw == 0 || rh == 0 {
        return Err(ImgError::malformed(
            "DNG ROI width and height must be strictly positive",
            None,
        ));
    }
    let metered = MeteredSource::with_budget(RefByteSource(source), budget.clone());
    let plan = inspect_dng_source(&metered, budget)?;
    let (base_x, base_y, active_w, active_h) = match plan.metadata.active_area {
        Some([top, left, bottom, right]) => (left, top, right - left, bottom - top),
        None => (0, 0, plan.metadata.width, plan.metadata.height),
    };
    let rx_end = rx.checked_add(rw).ok_or_else(|| {
        ImgError::overflow("dng_roi_x_end", Some(u64::from(rx)), Some(u64::from(rw)))
    })?;
    let ry_end = ry.checked_add(rh).ok_or_else(|| {
        ImgError::overflow("dng_roi_y_end", Some(u64::from(ry)), Some(u64::from(rh)))
    })?;
    if rx_end > active_w || ry_end > active_h {
        return Err(ImgError::malformed_bounds(
            "DNG ROI extends past image bounds",
            None,
            u64::from(active_w).max(u64::from(active_h)),
            u64::from(rx_end).max(u64::from(ry_end)),
        ));
    }

    let roi_px = budget.check_dimensions(rw, rh)?;
    let roi_bytes = roi_px
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("dng_roi_bytes", Some(roi_px), Some(2)))?;
    budget.check_alloc_bytes(roi_bytes)?;

    let abs_rx0 = base_x + rx;
    let abs_ry0 = base_y + ry;
    let abs_rx1 = base_x + rx_end;
    let abs_ry1 = base_y + ry_end;

    let roi_px_usize = usize::try_from(roi_px)
        .map_err(|_| ImgError::overflow("dng_roi_px_usize", Some(roi_px), None))?;
    let mut roi_samples = vec![0u16; roi_px_usize];
    let mask = u16::MAX >> (16 - plan.metadata.bit_depth.bits().min(16));
    let chunk_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.saturating_sub(roi_bytes),
        ..budget.clone()
    };

    for chunk in &plan.chunks {
        let cx0 = chunk.dst_x;
        let cy0 = chunk.dst_y;
        let cx1 = cx0.saturating_add(chunk.valid_width);
        let cy1 = cy0.saturating_add(chunk.valid_height);

        let ix0 = abs_rx0.max(cx0);
        let iy0 = abs_ry0.max(cy0);
        let ix1 = abs_rx1.min(cx1);
        let iy1 = abs_ry1.min(cy1);
        if ix0 >= ix1 || iy0 >= iy1 {
            continue;
        }

        let compressed = read_chunk_bytes(&metered, chunk.offset, chunk.byte_count, &chunk_budget)?;
        let decoded = decode_chunk_samples(
            &compressed,
            ChunkDecodeSpec {
                chunk_w: chunk.pixel_width,
                chunk_h: chunk.pixel_height,
                bits: plan.metadata.bit_depth.bits(),
                compression: plan.metadata.compression,
                predictor: plan.metadata.predictor,
                big_endian: plan.big_endian,
                total_image_raw_bytes: plan.total_image_raw_bytes,
            },
            &chunk_budget,
        )?;

        let chunk_w_usize = chunk.pixel_width as usize;
        let rw_usize = rw as usize;
        for ay in iy0..iy1 {
            let src_y = (ay - cy0) as usize;
            let dst_y = (ay - abs_ry0) as usize;
            for ax in ix0..ix1 {
                let src_x = (ax - cx0) as usize;
                let dst_x = (ax - abs_rx0) as usize;
                roi_samples[dst_y * rw_usize + dst_x] =
                    decoded[src_y * chunk_w_usize + src_x] & mask;
            }
        }
    }

    // Per Adobe DNG 1.4/1.7, CFAPattern is anchored at ActiveArea origin, so shift by (rx, ry).
    let pattern = shift_bayer_pattern(plan.metadata.cfa_pattern, rx, ry)?;
    RawMosaicBuffer::new(rw, rh, pattern, plan.metadata.bit_depth, roi_samples)
}

fn slice_chunk_bytes<'a>(
    src: &'a [u8],
    offset: u64,
    byte_count: u64,
    bytes_read: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<&'a [u8]> {
    if byte_count > budget.max_chunk_bytes {
        return Err(ImgError::budget_exceeded_at(
            BudgetKind::ChunkBytes,
            budget.max_chunk_bytes,
            byte_count,
            offset,
            "DNG read exceeds max_chunk_bytes",
        ));
    }
    budget.check_bytes_read(byte_count)?;
    budget.check_alloc_bytes(byte_count)?;
    let end = offset
        .checked_add(byte_count)
        .ok_or_else(|| ImgError::overflow("dng_read_end", Some(offset), Some(byte_count)))?;
    let total = src.len() as u64;
    if end > total {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            message: format!("read [{offset}, {end}) exceeds source length {total}"),
            offset: Some(offset),
        });
    }
    let next_read = bytes_read.saturating_add(byte_count);
    budget.check_bytes_read(next_read)?;
    *bytes_read = next_read;
    let start = usize::try_from(offset)
        .map_err(|_| ImgError::overflow("dng_read_offset", Some(offset), None))?;
    let stop =
        usize::try_from(end).map_err(|_| ImgError::overflow("dng_read_usize", Some(end), None))?;
    Ok(&src[start..stop])
}

fn decode_dng_raw_samples_from_slice(
    src: &[u8],
    plan: &DngInspectionPlan,
    mut bytes_read: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let raw_w = plan.metadata.width;
    let raw_h = plan.metadata.height;
    let bit_depth = plan.metadata.bit_depth;

    let raw_px = u64::from(raw_w)
        .checked_mul(u64::from(raw_h))
        .ok_or_else(|| {
            ImgError::overflow(
                "dng_raw_pixels",
                Some(u64::from(raw_w)),
                Some(u64::from(raw_h)),
            )
        })?;
    let raw_bytes = raw_px
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("dng_raw_bytes", Some(raw_px), Some(2)))?;
    budget.check_alloc_bytes(raw_bytes)?;

    let raw_px_usize = usize::try_from(raw_px)
        .map_err(|_| ImgError::overflow("dng_raw_px_usize", Some(raw_px), None))?;
    let mask = u16::MAX >> (16 - bit_depth.bits().min(16));
    let chunk_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.saturating_sub(raw_bytes),
        ..budget.clone()
    };
    let mut raw_samples = try_alloc_vec_filled(raw_px_usize, 0u16, budget)?;

    for chunk in &plan.chunks {
        let compressed = slice_chunk_bytes(
            src,
            chunk.offset,
            chunk.byte_count,
            &mut bytes_read,
            &chunk_budget,
        )?;
        decode_chunk_into_mosaic(
            compressed,
            chunk,
            plan,
            mask,
            &mut raw_samples,
            &chunk_budget,
        )?;
    }

    Ok(raw_samples)
}

fn decode_dng_plan_from_slice(
    src: &[u8],
    plan: DngInspectionPlan,
    bytes_read: u64,
    budget: &ResourceBudget,
) -> ImgResult<DngImage> {
    let pattern = plan.metadata.cfa_pattern;
    let bit_depth = plan.metadata.bit_depth;
    let raw_samples = decode_dng_raw_samples_from_slice(src, &plan, bytes_read, budget)?;
    finalize_dng_image(plan, pattern, bit_depth, raw_samples)
}

fn has_contiguous_full_width_strips(plan: &DngInspectionPlan) -> bool {
    if plan.metadata.is_tiled {
        return false;
    }
    let raw_w = plan.metadata.width;
    let raw_h = plan.metadata.height;
    let mut expected_y = 0u32;
    for c in &plan.chunks {
        if c.dst_x != 0
            || c.dst_y != expected_y
            || c.pixel_width != raw_w
            || c.valid_width != raw_w
            || c.valid_height != c.pixel_height
        {
            return false;
        }
        let Some(next_y) = expected_y.checked_add(c.pixel_height) else {
            return false;
        };
        expected_y = next_y;
    }
    expected_y == raw_h
}

/// Decode a complete DNG CFA mosaic from an in-memory slice, borrowing strip/tile payloads
/// without copying while enforcing the same [`ResourceBudget`] checks as [`decode_dng_source`].
pub fn decode_dng(src: &[u8], budget: &ResourceBudget) -> ImgResult<DngImage> {
    budget.validate()?;
    let source = libimg_io::SliceSource::new(src);
    let metered = MeteredSource::with_budget(RefByteSource(&source), budget.clone());
    let plan = inspect_dng_source(&metered, budget)?;
    let bytes_read = metered.meter().snapshot().bytes_read;
    decode_dng_plan_from_slice(src, plan, bytes_read, budget)
}

/// Decode and develop a DNG container from an in-memory slice directly into linear `RGBA_F32`
/// bytes, streaming contiguous uncompressed and Lossless JPEG strips through a row-buffered
/// Bayer developer without materializing a full-frame `u16` mosaic or `f32` intermediate plane.
///
/// When `params` is `None`, parameters are derived via [`DevelopParams::from_dng_metadata`].
/// When `simd_enabled` is `true` and `libimg-raw` is compiled with the `simd` feature, eligible
/// unpack, normalization, and Malvar-He-Cutler + color-matrix rows dispatch to `libimg-simd`.
pub fn decode_and_develop_dng(
    src: &[u8],
    params: Option<&DevelopParams>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<(ImageSpec, DecodeCapabilities, Vec<u8>)> {
    budget.validate()?;
    let source = libimg_io::SliceSource::new(src);
    let metered = MeteredSource::with_budget(RefByteSource(&source), budget.clone());
    let plan = inspect_dng_source(&metered, budget)?;
    let header_bytes_read = metered.meter().snapshot().bytes_read;

    let owned_params;
    let params = match params {
        Some(p) => {
            p.validate()?;
            p
        }
        None => {
            owned_params = DevelopParams::from_dng_metadata(&plan.metadata, None)?;
            &owned_params
        }
    };

    let raw_w = plan.metadata.width;
    let raw_h = plan.metadata.height;
    let [top, left, bottom, right] = plan.metadata.active_area.unwrap_or([0, 0, raw_h, raw_w]);
    let final_w = right - left;
    let final_h = bottom - top;
    let pattern = plan.metadata.cfa_pattern;
    let bit_depth = plan.metadata.bit_depth;
    let bits = bit_depth.bits();
    let mask = u16::MAX >> (16 - bits.min(16));

    let streamable_comp = matches!(
        plan.metadata.compression,
        DngCompression::Uncompressed | DngCompression::LosslessJpeg
    );
    let policy = params.smart_raw.opcode_policy;
    let uses_embedded_dcp =
        params.smart_raw.use_embedded_dcp && plan.metadata.camera_profile.is_some();
    let opcodes_noop = !params.smart_raw.apply_opcodes
        || plan
            .metadata
            .opcode_lists
            .is_identity_for((raw_w, raw_h), (final_w, final_h), policy);
    let can_fast_develop = params.smart_raw.is_isp_noop() && !uses_embedded_dcp && opcodes_noop;
    if can_fast_develop
        && streamable_comp
        && has_contiguous_full_width_strips(&plan)
        && can_stream_bayer(
            final_w as usize,
            final_h as usize,
            pattern,
            params.algorithm,
        )
    {
        let raw_w_usize = raw_w as usize;
        let px_u64 = budget.check_dimensions(final_w, final_h)?;
        let rgba_bytes = px_u64
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("develop_raw_rgba_bytes", Some(px_u64), Some(16)))?;
        let dev_scratch = streaming_bayer_scratch_bytes(final_w, final_h, params.algorithm)?;

        // Validate every strip slice up front and check LJPEG row alignment before allocating.
        let mut bytes_read = header_bytes_read;
        let mut ljpeg_max_row_samples = 0u64;
        let mut can_stream_chunks = dev_scratch <= rgba_bytes;
        if can_stream_chunks {
            for chunk in &plan.chunks {
                let slice = slice_chunk_bytes(
                    src,
                    chunk.offset,
                    chunk.byte_count,
                    &mut bytes_read,
                    budget,
                )?;
                if plan.metadata.compression == DngCompression::LosslessJpeg {
                    match ljpeg::peek_sof3(slice) {
                        Ok(sof) => {
                            let row_samples = u64::from(sof.width) * u64::from(sof.components);
                            if row_samples == 0 || !row_samples.is_multiple_of(u64::from(raw_w)) {
                                can_stream_chunks = false;
                                break;
                            }
                            ljpeg_max_row_samples = ljpeg_max_row_samples.max(row_samples);
                        }
                        Err(_) => {
                            can_stream_chunks = false;
                            break;
                        }
                    }
                } else {
                    validate_uncompressed_chunk_len(
                        slice,
                        raw_w_usize,
                        chunk.pixel_height as usize,
                        bits,
                    )?;
                }
            }
        }

        if can_stream_chunks {
            let decode_scratch = if plan.metadata.compression == DngCompression::Uncompressed {
                u64::from(raw_w).saturating_mul(2)
            } else {
                // `prev` (u16) + `cur` (u16) + `out_row` (u16) = 6 B/sample.
                ljpeg_max_row_samples.saturating_mul(6)
            };
            let peak_bytes = rgba_bytes
                .checked_add(dev_scratch)
                .and_then(|v| v.checked_add(decode_scratch))
                .ok_or_else(|| ImgError::overflow("dng_stream_peak_bytes", None, None))?;
            budget.check_alloc_bytes(peak_bytes)?;
            let out_len = usize::try_from(rgba_bytes).map_err(|_| {
                ImgError::overflow("develop_raw_bytes_usize", Some(rgba_bytes), None)
            })?;
            let prep = PreparedBayerDevelop::new(pattern, params, simd_enabled)?;
            let mut dev =
                StreamingBayerDeveloper::new(final_w as usize, final_h as usize, prep, budget)?;
            let mut out = try_alloc_vec_cap::<u8>(out_len, budget)?;
            let left_u = left as usize;
            let right_u = right as usize;
            let mut cur_y = 0u32;

            if plan.metadata.compression == DngCompression::Uncompressed {
                let mut row_u16 = try_alloc_vec_filled(raw_w_usize, 0u16, budget)?;
                for chunk in &plan.chunks {
                    let start = chunk.offset as usize;
                    let slice = &src[start..start + chunk.byte_count as usize];
                    let ch = chunk.pixel_height as usize;
                    let row_bytes = validate_uncompressed_chunk_len(slice, raw_w_usize, ch, bits)?;
                    for cy in 0..ch {
                        let raw_row = &slice[cy * row_bytes..(cy + 1) * row_bytes];
                        if cur_y >= top && cur_y < bottom {
                            decode_uncompressed_row_into(
                                raw_row,
                                bits,
                                plan.big_endian,
                                simd_enabled,
                                &mut row_u16,
                            )?;
                            dev.push_row(&row_u16[left_u..right_u], &mut out);
                        }
                        cur_y += 1;
                    }
                }
            } else {
                let scratch_budget = ResourceBudget {
                    max_live_bytes: budget
                        .max_live_bytes
                        .saturating_sub(rgba_bytes.saturating_add(dev_scratch)),
                    ..budget.clone()
                };
                for chunk in &plan.chunks {
                    let start = chunk.offset as usize;
                    let slice = &src[start..start + chunk.byte_count as usize];
                    ljpeg::decode_ljpeg_stream_rows(
                        slice,
                        raw_w_usize,
                        chunk.pixel_height as usize,
                        mask,
                        &scratch_budget,
                        |ljpeg_row| {
                            for raw_row in ljpeg_row.chunks_exact(raw_w_usize) {
                                if cur_y >= top && cur_y < bottom {
                                    dev.push_row(&raw_row[left_u..right_u], &mut out);
                                }
                                cur_y += 1;
                            }
                            Ok(())
                        },
                    )?;
                }
            }

            debug_assert_eq!(cur_y, raw_h);
            debug_assert_eq!(out.len(), out_len);
            let spec = linear_srgb_rgba_f32_spec(final_w, final_h)?;
            let mut caps = dng_capabilities(&plan, final_w, final_h, bit_depth);
            caps.max_bit_depth = 32;
            return Ok((spec, caps, out));
        }
    }

    let mut raw_samples = decode_dng_raw_samples_from_slice(src, &plan, header_bytes_read, budget)?;
    let mut plan = plan;
    let mut dev_pattern = pattern;
    let mut shifted_params;
    let mut dev_params = params;
    if params.smart_raw.apply_opcodes
        && !plan
            .metadata
            .opcode_lists
            .list1
            .is_identity_for(raw_w, raw_h, 1, policy)
    {
        let (nw, nh, trim_top, trim_left) = apply_opcode_list_raw_u16(
            raw_w,
            raw_h,
            mask,
            &mut raw_samples,
            &plan.metadata.opcode_lists.list1,
            policy,
            budget,
        )?;
        plan.metadata.width = nw;
        plan.metadata.height = nh;
        if let Some([aa_t, aa_l, aa_b, aa_r]) = plan.metadata.active_area {
            if aa_b > nh || aa_r > nw {
                return Err(ImgError::malformed(
                    "DNG ActiveArea exceeds image dimensions after OpcodeList1 TrimBounds",
                    None,
                ));
            }
            plan.metadata.active_area = Some([aa_t, aa_l, aa_b, aa_r]);
        } else if trim_top != 0 || trim_left != 0 {
            dev_pattern = shift_bayer_pattern(dev_pattern, trim_left, trim_top)?;
            shifted_params = params.clone();
            shifted_params.black_level = shift_bayer_quad(params.black_level, trim_left, trim_top);
            shifted_params.white_level = shift_bayer_quad(params.white_level, trim_left, trim_top);
            dev_params = &shifted_params;
        }
    }
    let dng = finalize_dng_image(plan, dev_pattern, bit_depth, raw_samples)?;
    develop_raw_with_opcodes(
        &dng.mosaic,
        dev_params,
        Some(&dng.metadata.opcode_lists),
        dng.metadata.camera_profile.as_deref(),
        budget,
        simd_enabled,
    )
}

#[inline]
fn shift_bayer_quad(q: [f32; 4], dx: u32, dy: u32) -> [f32; 4] {
    let sx = (dx & 1) as usize;
    let sy = (dy & 1) as usize;
    [
        q[(sy << 1) | sx],
        q[(sy << 1) | (sx ^ 1)],
        q[((sy ^ 1) << 1) | sx],
        q[((sy ^ 1) << 1) | (sx ^ 1)],
    ]
}

/// Encode a [`RawMosaicBuffer`] using default [`DngMetadata`] and [`DngWriteOptions`].
pub fn encode_dng_simple(mosaic: &RawMosaicBuffer) -> ImgResult<Vec<u8>> {
    let metadata = DngMetadata::from_mosaic(mosaic)?;
    encode_dng(mosaic, &metadata, &DngWriteOptions::default())
}

/// Encode a [`RawMosaicBuffer`] and [`DngMetadata`] into a clean-room DNG 1.4/1.7 byte stream.
pub fn encode_dng(
    mosaic: &RawMosaicBuffer,
    metadata: &DngMetadata,
    options: &DngWriteOptions,
) -> ImgResult<Vec<u8>> {
    encode_dng_with_cfa(mosaic, mosaic.pattern()?, metadata, options)
}

pub(crate) fn encode_dng_with_cfa(
    mosaic: &RawMosaicBuffer,
    pattern: CfaPattern,
    metadata: &DngMetadata,
    options: &DngWriteOptions,
) -> ImgResult<Vec<u8>> {
    validate_bayer_pattern(pattern)?;
    let w = mosaic.width();
    let h = mosaic.height();
    let expected_px = (w as usize).checked_mul(h as usize).ok_or_else(|| {
        ImgError::overflow("dng_encode_pixels", Some(u64::from(w)), Some(u64::from(h)))
    })?;
    if mosaic.samples.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "DNG encode mosaic sample count mismatch",
            None,
            expected_px as u64,
            mosaic.samples.len() as u64,
        ));
    }
    if let Some([top, left, bottom, right]) = metadata.active_area
        && (top >= bottom || bottom > h || left >= right || right > w)
    {
        return Err(ImgError::malformed_bounds(
            format!("DNG encode ActiveArea [{top}, {left}, {bottom}, {right}] invalid for {w}x{h}"),
            None,
            u64::from(w).max(u64::from(h)),
            u64::from(bottom).max(u64::from(right)),
        ));
    }
    match (options.compression, options.tiff_predictor) {
        (_, 1) | (DngCompression::Deflate, 2) => {}
        (_, p) => {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported DNG TIFF Predictor={p} for compression {:?}",
                    options.compression
                ),
                None,
            ));
        }
    }
    let bits = mosaic.bit_depth().bits();
    if !(8..=16).contains(&bits) {
        return Err(ImgError::malformed_bounds(
            "DNG bit depth must be in 8..=16",
            None,
            16,
            u64::from(bits),
        ));
    }
    if options.compression == DngCompression::LosslessJpeg {
        if !(1..=7).contains(&options.ljpeg_predictor) {
            return Err(ImgError::malformed_bounds(
                "LJPEG predictor must be in 1..=7",
                None,
                7,
                u64::from(options.ljpeg_predictor),
            ));
        }
        if options.ljpeg_point_transform >= bits {
            return Err(ImgError::malformed_bounds(
                "LJPEG point transform Pt must be < bit_depth",
                None,
                u64::from(bits - 1),
                u64::from(options.ljpeg_point_transform),
            ));
        }
    }

    let big_endian = matches!(options.endianness, DngEndianness::Big);
    let mask = u16::MAX >> (16 - bits);

    // Prepare pixel chunks (either tiles or strips).
    struct EncodedChunk {
        data: Vec<u8>,
    }

    let (is_tiled, tile_w, tile_h, rows_per_strip, encoded_chunks) = match options.tile_size {
        Some((tw, th)) => {
            if tw == 0 || th == 0 {
                return Err(ImgError::malformed(
                    "DNG tile dimensions must be strictly positive",
                    None,
                ));
            }
            let tiles_x = w.div_ceil(tw);
            let tiles_y = h.div_ceil(th);
            let mut chunks = Vec::with_capacity((tiles_x as usize) * (tiles_y as usize));
            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    let x0 = tx * tw;
                    let y0 = ty * th;
                    let mut tile_samples = vec![0u16; (tw as usize) * (th as usize)];
                    let vw = (w - x0).min(tw) as usize;
                    let vh = (h - y0).min(th) as usize;
                    for dy in 0..vh {
                        let src_off = ((y0 as usize + dy) * (w as usize)) + (x0 as usize);
                        let dst_off = dy * (tw as usize);
                        for dx in 0..vw {
                            tile_samples[dst_off + dx] = mosaic.samples[src_off + dx] & mask;
                        }
                    }
                    let data =
                        encode_chunk_samples(&tile_samples, tw, th, bits, big_endian, options)?;
                    chunks.push(EncodedChunk { data });
                }
            }
            (true, Some(tw), Some(th), None, chunks)
        }
        None => {
            let rps = options.rows_per_strip.unwrap_or(h).max(1);
            let strips = h.div_ceil(rps);
            let mut chunks = Vec::with_capacity(strips as usize);
            for s_idx in 0..strips {
                let y0 = s_idx * rps;
                let sh = (h - y0).min(rps);
                let mut strip_samples = Vec::with_capacity((w as usize) * (sh as usize));
                for dy in 0..sh {
                    let off = (y0 as usize + dy as usize) * (w as usize);
                    for &v in &mosaic.samples[off..off + (w as usize)] {
                        strip_samples.push(v & mask);
                    }
                }
                let data = encode_chunk_samples(&strip_samples, w, sh, bits, big_endian, options)?;
                chunks.push(EncodedChunk { data });
            }
            (false, None, None, Some(rps), chunks)
        }
    };

    let cfa_bytes = cfa_pattern_to_bytes(pattern);
    let black = metadata.black_level.unwrap_or([0.0; 4]);
    let white = metadata
        .white_level
        .unwrap_or([((1u32 << bits) - 1) as f32; 4]);
    let neutral = metadata.as_shot_neutral.unwrap_or([1.0, 1.0, 1.0]);
    let cm1 =
        metadata
            .color_matrix_1
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let illum1 = metadata.calibration_illuminant1.unwrap_or(21);

    let black_rats: Vec<(u32, u32)> = black
        .iter()
        .map(|&v| f32_to_urational(v))
        .collect::<ImgResult<_>>()?;
    let white_u32 = white_level_scalar_u32(&white)?;
    let neutral_rats: Vec<(u32, u32)> = neutral
        .iter()
        .map(|&v| {
            if !v.is_finite() || v <= 0.0 {
                return Err(ImgError::malformed(
                    "DNG AsShotNeutral entries must be finite and > 0",
                    None,
                ));
            }
            f32_to_urational(v)
        })
        .collect::<ImgResult<_>>()?;
    let mut cm1_rats = Vec::with_capacity(9);
    for row in &cm1 {
        for &v in row {
            cm1_rats.push(f32_to_srational(v)?);
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    write_u16(&mut out, 42, big_endian);
    write_u32(&mut out, 8, big_endian); // IFD0 starts immediately at offset 8

    // Helper to build raw CFA IFD entries (either placed at IFD0 or as SubIFD).
    let build_raw_ifd_entries =
        |chunk_offsets: &[u32], chunk_counts: &[u32]| -> Vec<IfdWriteEntry> {
            let mut entries = vec![
                IfdWriteEntry::long(TAG_NEW_SUBFILE_TYPE, vec![0]),
                IfdWriteEntry::long(TAG_IMAGE_WIDTH, vec![w]),
                IfdWriteEntry::long(TAG_IMAGE_LENGTH, vec![h]),
                IfdWriteEntry::short(TAG_BITS_PER_SAMPLE, vec![u16::from(bits)]),
                IfdWriteEntry::short(TAG_COMPRESSION, vec![options.compression.tiff_code()]),
                IfdWriteEntry::short(TAG_PHOTOMETRIC, vec![PHOTOMETRIC_CFA]),
                IfdWriteEntry::short(TAG_SAMPLES_PER_PIXEL, vec![1]),
                IfdWriteEntry::short(TAG_PLANAR_CONFIG, vec![1]),
            ];

            if options.compression == DngCompression::Deflate && options.tiff_predictor != 1 {
                entries.push(IfdWriteEntry::short(
                    TAG_PREDICTOR,
                    vec![options.tiff_predictor],
                ));
            }

            if is_tiled {
                entries.push(IfdWriteEntry::long(
                    TAG_TILE_WIDTH,
                    vec![tile_w.unwrap_or(w)],
                ));
                entries.push(IfdWriteEntry::long(
                    TAG_TILE_LENGTH,
                    vec![tile_h.unwrap_or(h)],
                ));
                entries.push(IfdWriteEntry::long(
                    TAG_TILE_OFFSETS,
                    chunk_offsets.to_vec(),
                ));
                entries.push(IfdWriteEntry::long(
                    TAG_TILE_BYTE_COUNTS,
                    chunk_counts.to_vec(),
                ));
            } else {
                entries.push(IfdWriteEntry::long(
                    TAG_STRIP_OFFSETS,
                    chunk_offsets.to_vec(),
                ));
                entries.push(IfdWriteEntry::long(
                    TAG_ROWS_PER_STRIP,
                    vec![rows_per_strip.unwrap_or(h)],
                ));
                entries.push(IfdWriteEntry::long(
                    TAG_STRIP_BYTE_COUNTS,
                    chunk_counts.to_vec(),
                ));
            }

            entries.push(IfdWriteEntry::short(TAG_CFA_REPEAT_DIM, vec![2, 2]));
            entries.push(IfdWriteEntry::bytes(TAG_CFA_PATTERN, cfa_bytes.to_vec()));
            entries.push(IfdWriteEntry::short(TAG_BLACK_LEVEL_REPEAT_DIM, vec![2, 2]));
            entries.push(IfdWriteEntry::rationals(
                TAG_BLACK_LEVEL,
                black_rats.clone(),
            ));
            if let Ok(w16) = u16::try_from(white_u32) {
                entries.push(IfdWriteEntry::short(TAG_WHITE_LEVEL, vec![w16]));
            } else {
                entries.push(IfdWriteEntry::long(TAG_WHITE_LEVEL, vec![white_u32]));
            }
            if let Some(area) = metadata.active_area {
                entries.push(IfdWriteEntry::long(TAG_ACTIVE_AREA, area.to_vec()));
            }
            entries
        };

    let build_top_metadata_entries = || -> Vec<IfdWriteEntry> {
        let mut entries = Vec::new();
        if let Some(make) = &metadata.make {
            entries.push(IfdWriteEntry::ascii(TAG_MAKE, make));
        }
        if let Some(model) = &metadata.model {
            entries.push(IfdWriteEntry::ascii(TAG_MODEL, model));
        }
        entries.push(IfdWriteEntry::bytes(
            TAG_DNG_VERSION,
            options.dng_version.to_vec(),
        ));
        entries.push(IfdWriteEntry::bytes(
            TAG_DNG_BACKWARD_VERSION,
            metadata.dng_backward_version.to_vec(),
        ));
        if let Some(ucm) = &metadata.unique_camera_model {
            entries.push(IfdWriteEntry::ascii(TAG_UNIQUE_CAMERA_MODEL, ucm));
        }
        entries.push(IfdWriteEntry::srationals(
            TAG_COLOR_MATRIX_1,
            cm1_rats.clone(),
        ));
        entries.push(IfdWriteEntry::rationals(
            TAG_AS_SHOT_NEUTRAL,
            neutral_rats.clone(),
        ));
        entries.push(IfdWriteEntry::short(
            TAG_CALIBRATION_ILLUMINANT_1,
            vec![illum1],
        ));
        entries
    };

    if options.emit_subifd_preview {
        // IFD0 = 2x2 grayscale preview thumbnail + DNG tags + SubIFDs pointer -> SubIFD0 (full CFA raw).
        let preview_pixels = [0u8, 128, 128, 255];
        let dummy_chunk_offs = vec![0u32; encoded_chunks.len()];
        let chunk_counts: Vec<u32> = encoded_chunks
            .iter()
            .map(|c| u32::try_from(c.data.len()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| ImgError::overflow("dng_chunk_len_u32", None, None))?;

        let mut ifd0_entries = build_top_metadata_entries();
        ifd0_entries.push(IfdWriteEntry::long(TAG_NEW_SUBFILE_TYPE, vec![1]));
        ifd0_entries.push(IfdWriteEntry::long(TAG_IMAGE_WIDTH, vec![2]));
        ifd0_entries.push(IfdWriteEntry::long(TAG_IMAGE_LENGTH, vec![2]));
        ifd0_entries.push(IfdWriteEntry::short(TAG_BITS_PER_SAMPLE, vec![8]));
        ifd0_entries.push(IfdWriteEntry::short(TAG_COMPRESSION, vec![1]));
        ifd0_entries.push(IfdWriteEntry::short(
            TAG_PHOTOMETRIC,
            vec![PHOTOMETRIC_BLACK_IS_ZERO],
        ));
        ifd0_entries.push(IfdWriteEntry::long(TAG_STRIP_OFFSETS, vec![0]));
        ifd0_entries.push(IfdWriteEntry::short(TAG_SAMPLES_PER_PIXEL, vec![1]));
        ifd0_entries.push(IfdWriteEntry::long(TAG_ROWS_PER_STRIP, vec![2]));
        ifd0_entries.push(IfdWriteEntry::long(TAG_STRIP_BYTE_COUNTS, vec![4]));
        ifd0_entries.push(IfdWriteEntry::ifd_ptrs(TAG_SUB_IFDS, vec![0]));

        let sub_dummy = build_raw_ifd_entries(&dummy_chunk_offs, &chunk_counts);

        // Two-pass offset layout: reserve space for IFD0 + SubIFD0 + payloads, then write actual offsets.
        let ifd0_size = ifd_wire_size(&ifd0_entries);
        let sub_offset = u32::try_from(8usize + ifd0_size)
            .map_err(|_| ImgError::overflow("dng_subifd_offset", None, None))?;
        let sub_size = ifd_wire_size(&sub_dummy);
        let preview_offset = u32::try_from(8usize + ifd0_size + sub_size)
            .map_err(|_| ImgError::overflow("dng_preview_offset", None, None))?;
        let mut cursor_pos = preview_offset as usize + preview_pixels.len();
        let mut real_chunk_offsets = Vec::with_capacity(encoded_chunks.len());
        for c in &encoded_chunks {
            let off_u32 = u32::try_from(cursor_pos).map_err(|_| {
                ImgError::overflow("dng_chunk_offset_u32", Some(cursor_pos as u64), None)
            })?;
            real_chunk_offsets.push(off_u32);
            cursor_pos = cursor_pos.checked_add(c.data.len()).ok_or_else(|| {
                ImgError::overflow(
                    "dng_total_file_bytes",
                    Some(cursor_pos as u64),
                    Some(c.data.len() as u64),
                )
            })?;
        }

        // Update IFD0 StripOffsets + SubIFDs, and SubIFD0 chunk offsets.
        for e in &mut ifd0_entries {
            if e.tag == TAG_STRIP_OFFSETS {
                *e = IfdWriteEntry::long(TAG_STRIP_OFFSETS, vec![preview_offset]);
            } else if e.tag == TAG_SUB_IFDS {
                *e = IfdWriteEntry::ifd_ptrs(TAG_SUB_IFDS, vec![sub_offset]);
            }
        }
        let sub_real = build_raw_ifd_entries(&real_chunk_offsets, &chunk_counts);

        write_ifd(&mut out, 8, &ifd0_entries, big_endian)?;
        debug_assert_eq!(out.len(), sub_offset as usize);
        write_ifd(&mut out, sub_offset as usize, &sub_real, big_endian)?;
        debug_assert_eq!(out.len(), preview_offset as usize);
        out.extend_from_slice(&preview_pixels);
        for c in &encoded_chunks {
            out.extend_from_slice(&c.data);
        }
    } else {
        let dummy_chunk_offs = vec![0u32; encoded_chunks.len()];
        let chunk_counts: Vec<u32> = encoded_chunks
            .iter()
            .map(|c| u32::try_from(c.data.len()))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| ImgError::overflow("dng_chunk_len_u32", None, None))?;

        let mut entries = build_top_metadata_entries();
        entries.extend(build_raw_ifd_entries(&dummy_chunk_offs, &chunk_counts));

        let ifd0_size = ifd_wire_size(&entries);
        let mut cursor_pos = 8usize + ifd0_size;
        let mut real_chunk_offsets = Vec::with_capacity(encoded_chunks.len());
        for c in &encoded_chunks {
            let off_u32 = u32::try_from(cursor_pos).map_err(|_| {
                ImgError::overflow("dng_chunk_offset_u32", Some(cursor_pos as u64), None)
            })?;
            real_chunk_offsets.push(off_u32);
            cursor_pos = cursor_pos.checked_add(c.data.len()).ok_or_else(|| {
                ImgError::overflow(
                    "dng_total_file_bytes",
                    Some(cursor_pos as u64),
                    Some(c.data.len() as u64),
                )
            })?;
        }
        let target_tag = if is_tiled {
            TAG_TILE_OFFSETS
        } else {
            TAG_STRIP_OFFSETS
        };
        for e in &mut entries {
            if e.tag == target_tag {
                *e = IfdWriteEntry::long(target_tag, real_chunk_offsets.clone());
            }
        }
        write_ifd(&mut out, 8, &entries, big_endian)?;
        for c in &encoded_chunks {
            out.extend_from_slice(&c.data);
        }
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct ChunkDescriptor {
    dst_x: u32,
    dst_y: u32,
    pixel_width: u32,
    pixel_height: u32,
    valid_width: u32,
    valid_height: u32,
    offset: u64,
    byte_count: u64,
}

#[derive(Debug)]
struct DngInspectionPlan {
    metadata: DngMetadata,
    big_endian: bool,
    total_image_raw_bytes: u64,
    chunks: Vec<ChunkDescriptor>,
}

pub(crate) struct ParsedIfd {
    pub(crate) raw_tags: BTreeMap<u16, RawTagEntry>,
    pub(crate) next_ifd: u64,
}

#[derive(Clone)]
pub(crate) struct RawTagEntry {
    pub(crate) field_type: u16,
    pub(crate) count: u64,
    pub(crate) payload_bytes: u64,
    inline_bytes: [u8; 8],
    pub(crate) out_of_line_offset: u64,
}

fn inspect_dng_source(
    source: &dyn ByteSource,
    budget: &ResourceBudget,
) -> ImgResult<DngInspectionPlan> {
    budget.validate()?;
    let source_len = source.len();
    if let Some(len) = source_len
        && len < 8
    {
        return Err(ImgError::malformed_bounds(
            "DNG/TIFF container smaller than 8-byte header",
            Some(0),
            8,
            len,
        ));
    }

    let mut hdr = [0u8; 8];
    source.read_exact_at(0, &mut hdr)?;
    let big_endian = match &hdr[0..2] {
        b"II" => false,
        b"MM" => true,
        _ => return Err(ImgError::malformed("invalid DNG/TIFF byte order", Some(0))),
    };

    let version = read_u16_from(&hdr[2..4], big_endian);
    let (is_bigtiff, header_bytes, first_ifd) = match version {
        42 => (
            false,
            8u64,
            u64::from(read_u32_from(&hdr[4..8], big_endian)),
        ),
        43 => {
            let mut ext = [0u8; 8];
            source.read_exact_at(8, &mut ext)?;
            let offset_size = read_u16_from(&hdr[4..6], big_endian);
            let reserved = read_u16_from(&hdr[6..8], big_endian);
            if offset_size != 8 || reserved != 0 {
                return Err(ImgError::malformed("invalid BigTIFF header", Some(4)));
            }
            (true, 16u64, read_u64_from(&ext, big_endian))
        }
        other => {
            return Err(ImgError::malformed(
                format!("unsupported DNG/TIFF version {other}"),
                Some(2),
            ));
        }
    };

    if first_ifd < header_bytes {
        return Err(ImgError::malformed_bounds(
            "DNG first IFD offset null or overlaps TIFF header",
            Some(4),
            header_bytes,
            first_ifd,
        ));
    }

    let ctx = TiffReaderCtx {
        source,
        header_bytes,
        source_len,
        big_endian,
        is_bigtiff,
        budget,
    };

    let mut guard = CycleGuard::from_budget(budget);
    let mut total_entries = 0u32;
    let mut metadata_bytes = 0u64;
    let mut top_ifds = Vec::new();
    let mut sub_ifds = Vec::new();

    let mut cur_ifd_off = first_ifd;
    let mut frames = 0u32;
    while cur_ifd_off != 0 {
        guard.visit_offset(cur_ifd_off)?;
        frames = frames.saturating_add(1);
        budget.check_frames(frames)?;

        let parsed = ctx.read_ifd(cur_ifd_off, &mut total_entries, &mut metadata_bytes)?;
        ctx.check_ifd_dimensions(&parsed)?;

        if let Some(sub_tag) = parsed.raw_tags.get(&TAG_SUB_IFDS) {
            ctx.visit_subifds(
                sub_tag,
                &mut guard,
                &mut total_entries,
                &mut metadata_bytes,
                &mut frames,
                &mut sub_ifds,
            )?;
        }

        cur_ifd_off = parsed.next_ifd;
        top_ifds.push(parsed);
    }

    if top_ifds.is_empty() {
        return Err(ImgError::malformed(
            "DNG container has no IFD0",
            Some(header_bytes),
        ));
    }

    let ifd0 = &top_ifds[0];
    let has_subifds = !sub_ifds.is_empty();

    // Check DNG presence: DNGVersion in IFD0 or CFA photometric in IFD0/SubIFDs.
    let dng_version = if let Some(t) = ifd0.raw_tags.get(&TAG_DNG_VERSION) {
        let b = ctx.read_tag_bytes(t)?;
        if b.len() < 4 {
            return Err(ImgError::malformed("truncated DNGVersion tag", None));
        }
        [b[0], b[1], b[2], b[3]]
    } else {
        [1, 4, 0, 0]
    };
    let dng_backward_version = if let Some(t) = ifd0.raw_tags.get(&TAG_DNG_BACKWARD_VERSION) {
        let b = ctx.read_tag_bytes(t)?;
        if b.len() < 4 {
            return Err(ImgError::malformed(
                "truncated DNGBackwardVersion tag",
                None,
            ));
        }
        [b[0], b[1], b[2], b[3]]
    } else {
        [1, 4, 0, 0]
    };

    let has_dng_version = ifd0.raw_tags.contains_key(&TAG_DNG_VERSION);

    // Choose primary CFA IFD: prefer SubIFD with PhotometricInterpretation == 32803 and NewSubfileType == 0,
    // else highest-pixel-count CFA SubIFD, else IFD0 / top_ifds with CFA.
    let is_cfa_ifd = |ifd: &ParsedIfd| -> ImgResult<bool> {
        if let Some(t) = ifd.raw_tags.get(&TAG_PHOTOMETRIC) {
            let vals = ctx.read_tag_u64_vec(t)?;
            Ok(vals.first().copied() == Some(u64::from(PHOTOMETRIC_CFA)))
        } else {
            Ok(ifd.raw_tags.contains_key(&TAG_CFA_PATTERN))
        }
    };

    let mut chosen: Option<&ParsedIfd> = None;
    let mut best_score: (u8, u64) = (0, 0);
    for cand in sub_ifds.iter().chain(top_ifds.iter()) {
        if !is_cfa_ifd(cand)? {
            continue;
        }
        let subfile = if let Some(t) = cand.raw_tags.get(&TAG_NEW_SUBFILE_TYPE) {
            ctx.read_tag_u64_vec(t)?.first().copied().unwrap_or(0)
        } else {
            0
        };
        let w = cand
            .raw_tags
            .get(&TAG_IMAGE_WIDTH)
            .map(|t| ctx.read_tag_u64_vec(t))
            .transpose()?
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let h = cand
            .raw_tags
            .get(&TAG_IMAGE_LENGTH)
            .map(|t| ctx.read_tag_u64_vec(t))
            .transpose()?
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let primary_bonus = u8::from(subfile == 0);
        let px = w.saturating_mul(h);
        if chosen.is_none() || (primary_bonus, px) > best_score {
            chosen = Some(cand);
            best_score = (primary_bonus, px);
        }
    }

    let raw_ifd = chosen.ok_or_else(|| {
        if has_dng_version {
            ImgError::unsupported("DNG container does not contain a Bayer CFA image IFD", None)
        } else {
            ImgError::malformed("TIFF container is not a Bayer CFA DNG", Some(0))
        }
    })?;

    // Validate and parse DNG OpcodeList1/2/3 on IFD0 and raw_ifd (preferring raw_ifd
    // when distinct), reading the 4-byte count header first without double-reading.
    let inline_cap = if is_bigtiff { 8u64 } else { 4u64 };
    let same_ifd = std::ptr::eq(ifd0, raw_ifd);
    let mut opcode_lists = DngOpcodeLists::default();
    for (tag_id, slot) in [
        (TAG_OPCODE_LIST_1, &mut opcode_lists.list1),
        (TAG_OPCODE_LIST_2, &mut opcode_lists.list2),
        (TAG_OPCODE_LIST_3, &mut opcode_lists.list3),
    ] {
        let mut parsed_ifd0 = None;
        if let Some(t) = ifd0.raw_tags.get(&tag_id) {
            parsed_ifd0 = Some(read_and_parse_opcode_tag(
                ctx.source, t, inline_cap, budget,
            )?);
        }
        let parsed_raw = if !same_ifd && let Some(t) = raw_ifd.raw_tags.get(&tag_id) {
            Some(read_and_parse_opcode_tag(
                ctx.source, t, inline_cap, budget,
            )?)
        } else {
            None
        };
        if let Some(list) = parsed_raw.or(parsed_ifd0) {
            *slot = list;
        }
    }

    let width = ctx.required_tag_u32(raw_ifd, TAG_IMAGE_WIDTH, "ImageWidth")?;
    let height = ctx.required_tag_u32(raw_ifd, TAG_IMAGE_LENGTH, "ImageLength")?;
    let pixels = budget.check_dimensions(width, height)?;
    let out_bytes = pixels
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("dng_mosaic_bytes", Some(pixels), Some(2)))?;
    budget.check_alloc_bytes(out_bytes)?;

    let spp = ctx
        .optional_tag_u64(raw_ifd, TAG_SAMPLES_PER_PIXEL)?
        .unwrap_or(1);
    if spp != 1 {
        return Err(ImgError::unsupported(
            format!("Bayer CFA DNG requires SamplesPerPixel = 1, got {spp}"),
            None,
        ));
    }

    let planar = ctx
        .optional_tag_u64(raw_ifd, TAG_PLANAR_CONFIG)?
        .unwrap_or(1);
    if planar != 1 {
        return Err(ImgError::unsupported(
            format!("DNG PlanarConfiguration={planar} is unsupported"),
            None,
        ));
    }

    let bps_u64 = ctx
        .optional_tag_u64(raw_ifd, TAG_BITS_PER_SAMPLE)?
        .unwrap_or(16);
    if !(8..=16).contains(&bps_u64) {
        return Err(ImgError::malformed_bounds(
            "DNG BitsPerSample must be in 8..=16",
            None,
            16,
            bps_u64,
        ));
    }
    let bit_depth = BitDepth::new(bps_u64 as u8)?;

    let comp_code = ctx.optional_tag_u64(raw_ifd, TAG_COMPRESSION)?.unwrap_or(1);
    let comp_u16 = u16::try_from(comp_code).map_err(|_| {
        ImgError::unsupported(format!("unsupported DNG compression {comp_code}"), None)
    })?;
    let compression = DngCompression::from_tiff_code(comp_u16)?;

    let predictor = ctx.optional_tag_u64(raw_ifd, TAG_PREDICTOR)?.unwrap_or(1);
    let predictor_u16 = u16::try_from(predictor).unwrap_or(u16::MAX);
    if !matches!(predictor_u16, 1 | 2) {
        return Err(ImgError::unsupported(
            format!("unsupported DNG TIFF Predictor={predictor_u16}"),
            None,
        ));
    }

    // Require and validate CFARepeatPatternDim == [2, 2]
    let dim_tag = raw_ifd.raw_tags.get(&TAG_CFA_REPEAT_DIM).ok_or_else(|| {
        ImgError::malformed("DNG CFA IFD missing CFARepeatPatternDim tag (33421)", None)
    })?;
    let dims = ctx.read_tag_u64_vec(dim_tag)?;
    if dims != [2, 2] {
        return Err(ImgError::malformed(
            format!("DNG CFARepeatPatternDim must be [2, 2], got {dims:?}"),
            None,
        ));
    }

    let cfa_tag = raw_ifd
        .raw_tags
        .get(&TAG_CFA_PATTERN)
        .ok_or_else(|| ImgError::malformed("DNG CFA IFD missing CFAPattern tag (33422)", None))?;
    let cfa_bytes = ctx.read_tag_bytes(cfa_tag)?;
    let cfa_pattern = cfa_bytes_to_pattern(&cfa_bytes)?;

    // ActiveArea validation
    let active_area = if let Some(aa_tag) = raw_ifd.raw_tags.get(&TAG_ACTIVE_AREA) {
        let vals = ctx.read_tag_u64_vec(aa_tag)?;
        if vals.len() != 4 {
            return Err(ImgError::malformed_bounds(
                "DNG ActiveArea must have 4 entries [top, left, bottom, right]",
                None,
                4,
                vals.len() as u64,
            ));
        }
        let top = u32::try_from(vals[0])
            .map_err(|_| ImgError::malformed("ActiveArea top overflows u32", None))?;
        let left = u32::try_from(vals[1])
            .map_err(|_| ImgError::malformed("ActiveArea left overflows u32", None))?;
        let bottom = u32::try_from(vals[2])
            .map_err(|_| ImgError::malformed("ActiveArea bottom overflows u32", None))?;
        let right = u32::try_from(vals[3])
            .map_err(|_| ImgError::malformed("ActiveArea right overflows u32", None))?;
        if top >= bottom || bottom > height || left >= right || right > width {
            return Err(ImgError::malformed_bounds(
                format!(
                    "DNG ActiveArea [{top}, {left}, {bottom}, {right}] invalid for {width}x{height}"
                ),
                None,
                u64::from(width).max(u64::from(height)),
                u64::from(bottom).max(u64::from(right)),
            ));
        }
        Some([top, left, bottom, right])
    } else {
        None
    };

    // Strip or tile geometry + full pre-allocation bounds & bomb checks
    let total_image_raw_bytes = expected_packed_bytes(width, height, bit_depth.bits())?;
    let has_tiles = raw_ifd.raw_tags.contains_key(&TAG_TILE_OFFSETS)
        || raw_ifd.raw_tags.contains_key(&TAG_TILE_WIDTH);
    let mut chunks = Vec::new();
    let (is_tiled, tile_width, tile_height, rows_per_strip) = if has_tiles {
        let tw = ctx.required_tag_u32(raw_ifd, TAG_TILE_WIDTH, "TileWidth")?;
        let th = ctx.required_tag_u32(raw_ifd, TAG_TILE_LENGTH, "TileLength")?;
        if tw == 0 || th == 0 {
            return Err(ImgError::malformed(
                "DNG TileWidth and TileLength must be > 0",
                None,
            ));
        }
        let tile_px = budget.check_dimensions(tw, th)?;
        let tile_bytes = tile_px
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("dng_tile_bytes", Some(tile_px), Some(2)))?;
        budget.check_alloc_bytes(tile_bytes)?;
        let expected_tile_raw = expected_packed_bytes(tw, th, bit_depth.bits())?;

        let tiles_x = width.div_ceil(tw);
        let tiles_y = height.div_ceil(th);
        let expected_tiles = u64::from(tiles_x)
            .checked_mul(u64::from(tiles_y))
            .ok_or_else(|| {
                ImgError::overflow(
                    "dng_tile_count",
                    Some(u64::from(tiles_x)),
                    Some(u64::from(tiles_y)),
                )
            })?;
        budget.check_tile_count(expected_tiles)?;

        let offs_tag = raw_ifd
            .raw_tags
            .get(&TAG_TILE_OFFSETS)
            .ok_or_else(|| ImgError::malformed("tiled DNG missing TileOffsets", None))?;
        let cnts_tag = raw_ifd
            .raw_tags
            .get(&TAG_TILE_BYTE_COUNTS)
            .ok_or_else(|| ImgError::malformed("tiled DNG missing TileByteCounts", None))?;
        let offs = ctx.read_tag_u64_vec(offs_tag)?;
        let cnts = ctx.read_tag_u64_vec(cnts_tag)?;
        if offs.len() as u64 != expected_tiles || cnts.len() as u64 != expected_tiles {
            return Err(ImgError::malformed_bounds(
                "DNG TileOffsets/TileByteCounts length mismatch",
                None,
                expected_tiles,
                (offs.len() as u64).max(cnts.len() as u64),
            ));
        }

        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let idx = (ty as usize) * (tiles_x as usize) + (tx as usize);
                let off = offs[idx];
                let cnt = cnts[idx];
                ctx.validate_chunk_bounds(
                    off,
                    cnt,
                    expected_tile_raw,
                    total_image_raw_bytes,
                    compression,
                )?;
                let x0 = tx * tw;
                let y0 = ty * th;
                chunks.push(ChunkDescriptor {
                    dst_x: x0,
                    dst_y: y0,
                    pixel_width: tw,
                    pixel_height: th,
                    valid_width: (width - x0).min(tw),
                    valid_height: (height - y0).min(th),
                    offset: off,
                    byte_count: cnt,
                });
            }
        }
        (true, Some(tw), Some(th), None)
    } else {
        let rps_raw = ctx
            .optional_tag_u64(raw_ifd, TAG_ROWS_PER_STRIP)?
            .unwrap_or(u64::from(height));
        if rps_raw == 0 {
            return Err(ImgError::malformed("DNG RowsPerStrip must be > 0", None));
        }
        let rps = u32::try_from(rps_raw.min(u64::from(height))).unwrap_or(height);
        let expected_strips = height.div_ceil(rps);
        budget.check_tile_count(u64::from(expected_strips))?;

        let offs_tag = raw_ifd
            .raw_tags
            .get(&TAG_STRIP_OFFSETS)
            .ok_or_else(|| ImgError::malformed("stripped DNG missing StripOffsets", None))?;
        let cnts_tag = raw_ifd
            .raw_tags
            .get(&TAG_STRIP_BYTE_COUNTS)
            .ok_or_else(|| ImgError::malformed("stripped DNG missing StripByteCounts", None))?;
        let offs = ctx.read_tag_u64_vec(offs_tag)?;
        let cnts = ctx.read_tag_u64_vec(cnts_tag)?;
        if offs.len() != expected_strips as usize || cnts.len() != expected_strips as usize {
            return Err(ImgError::malformed_bounds(
                "DNG StripOffsets/StripByteCounts length mismatch",
                None,
                u64::from(expected_strips),
                (offs.len() as u64).max(cnts.len() as u64),
            ));
        }

        for s_idx in 0..expected_strips {
            let y0 = s_idx * rps;
            let sh = (height - y0).min(rps);
            let strip_px = u64::from(width).checked_mul(u64::from(sh)).ok_or_else(|| {
                ImgError::overflow(
                    "dng_strip_pixels",
                    Some(u64::from(width)),
                    Some(u64::from(sh)),
                )
            })?;
            let strip_bytes = strip_px
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("dng_strip_bytes", Some(strip_px), Some(2)))?;
            budget.check_alloc_bytes(strip_bytes)?;
            let expected_strip_raw = expected_packed_bytes(width, sh, bit_depth.bits())?;
            let off = offs[s_idx as usize];
            let cnt = cnts[s_idx as usize];
            ctx.validate_chunk_bounds(
                off,
                cnt,
                expected_strip_raw,
                total_image_raw_bytes,
                compression,
            )?;
            chunks.push(ChunkDescriptor {
                dst_x: 0,
                dst_y: y0,
                pixel_width: width,
                pixel_height: sh,
                valid_width: width,
                valid_height: sh,
                offset: off,
                byte_count: cnt,
            });
        }
        (false, None, None, Some(rps))
    };

    // Reject overlapping chunk byte ranges to prevent multi-strip read/decode amplification.
    reject_overlapping_chunk_ranges(
        chunks.iter().map(|c| (c.offset, c.byte_count)),
        chunks.len(),
        "overlapping DNG strip/tile byte ranges",
    )?;

    // Parse optional camera & colorimetric metadata tags (checking IFD0 and raw_ifd).
    let make = ctx.read_optional_ascii(ifd0, TAG_MAKE)?;
    let model = ctx.read_optional_ascii(ifd0, TAG_MODEL)?;
    let unique_camera_model = ctx.read_optional_ascii(ifd0, TAG_UNIQUE_CAMERA_MODEL)?;

    let black_level = ctx.read_optional_quad_f32(raw_ifd, ifd0, TAG_BLACK_LEVEL)?;
    let white_level = ctx.read_optional_quad_f32(raw_ifd, ifd0, TAG_WHITE_LEVEL)?;
    let as_shot_neutral = ctx.read_optional_triple_f32(ifd0, raw_ifd, TAG_AS_SHOT_NEUTRAL)?;
    let calibration_illuminant1 = ctx
        .optional_tag_u64(ifd0, TAG_CALIBRATION_ILLUMINANT_1)?
        .and_then(|v| u16::try_from(v).ok());
    let color_matrix_1 = ctx.read_optional_matrix_3x3(ifd0, raw_ifd, TAG_COLOR_MATRIX_1)?;
    let camera_profile = read_dcp_from_ifds(
        &ctx,
        ifd0,
        raw_ifd,
        false,
        DcpSeed {
            color_matrix_1,
            calibration_illuminant1,
            unique_camera_model: unique_camera_model.as_deref(),
        },
    )?
    .map(Box::new);

    Ok(DngInspectionPlan {
        metadata: DngMetadata {
            dng_version,
            dng_backward_version,
            make,
            model,
            unique_camera_model,
            width,
            height,
            active_area,
            cfa_pattern,
            bit_depth,
            compression,
            predictor: predictor_u16,
            is_tiled,
            tile_width,
            tile_height,
            rows_per_strip,
            black_level,
            white_level,
            as_shot_neutral,
            calibration_illuminant1,
            color_matrix_1,
            camera_profile,
            opcode_lists,
            endianness: if big_endian {
                DngEndianness::Big
            } else {
                DngEndianness::Little
            },
            has_subifds,
            is_bigtiff,
        },
        big_endian,
        total_image_raw_bytes,
        chunks,
    })
}

fn read_and_parse_opcode_tag<S: ByteSource + ?Sized>(
    source: &S,
    t: &RawTagEntry,
    inline_cap: u64,
    budget: &ResourceBudget,
) -> ImgResult<OpcodeList> {
    let err_offset = (t.payload_bytes > inline_cap).then_some(t.out_of_line_offset);
    if t.payload_bytes < 4 {
        return Err(ImgError::malformed_bounds(
            "DNG OpcodeList tag shorter than 4-byte opcode_count header",
            err_offset,
            4,
            t.payload_bytes,
        ));
    }
    if t.payload_bytes <= inline_cap {
        let hdr4 = [
            t.inline_bytes[0],
            t.inline_bytes[1],
            t.inline_bytes[2],
            t.inline_bytes[3],
        ];
        let _ = validate_opcode_list_header(hdr4, t.payload_bytes, err_offset)?;
        return Ok(OpcodeList::default());
    }
    let hdr_vec = read_chunk_bytes(source, t.out_of_line_offset, 4, budget)?;
    let hdr4 = [hdr_vec[0], hdr_vec[1], hdr_vec[2], hdr_vec[3]];
    let opcode_count = validate_opcode_list_header(hdr4, t.payload_bytes, err_offset)?;
    if opcode_count == 0 {
        return Ok(OpcodeList::default());
    }
    if t.payload_bytes > MAX_OPCODE_LIST_BYTES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            MAX_OPCODE_LIST_BYTES,
            t.payload_bytes,
        ));
    }
    budget.check_metadata_bytes(t.payload_bytes)?;
    if t.payload_bytes > budget.max_chunk_bytes {
        return Err(ImgError::budget_exceeded_at(
            BudgetKind::ChunkBytes,
            budget.max_chunk_bytes,
            t.payload_bytes,
            t.out_of_line_offset,
            "DNG OpcodeList exceeds max_chunk_bytes",
        ));
    }
    budget.check_bytes_read(t.payload_bytes)?;
    budget.check_alloc_bytes(t.payload_bytes)?;
    let total_usize = usize::try_from(t.payload_bytes)
        .map_err(|_| ImgError::overflow("dng_opcode_list_usize", Some(t.payload_bytes), None))?;
    let mut raw = try_alloc_vec_filled(total_usize, 0u8, budget)?;
    raw[..4].copy_from_slice(&hdr4);
    let tail_off = t
        .out_of_line_offset
        .checked_add(4)
        .ok_or_else(|| ImgError::overflow("dng_opcode_tail_offset", None, None))?;
    source.read_exact_at(tail_off, &mut raw[4..])?;
    parse_opcode_list(&raw, err_offset, OpcodePolicy::default(), budget)
}

pub(crate) struct TiffReaderCtx<'a, S: ?Sized> {
    pub(crate) source: &'a S,
    pub(crate) header_bytes: u64,
    pub(crate) source_len: Option<u64>,
    pub(crate) big_endian: bool,
    pub(crate) is_bigtiff: bool,
    pub(crate) budget: &'a ResourceBudget,
}

impl<S: ByteSource + ?Sized> TiffReaderCtx<'_, S> {
    fn validate_chunk_bounds(
        &self,
        offset: u64,
        byte_count: u64,
        expected_uncompressed_bytes: u64,
        total_image_raw_bytes: u64,
        compression: DngCompression,
    ) -> ImgResult<()> {
        if offset < self.header_bytes {
            return Err(ImgError::malformed_bounds(
                "DNG chunk offset overlaps TIFF header",
                Some(offset),
                self.header_bytes,
                offset,
            ));
        }
        if byte_count == 0 {
            return Err(ImgError::malformed(
                "DNG chunk byte count must be non-zero",
                Some(offset),
            ));
        }
        if byte_count > self.budget.max_chunk_bytes {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::ChunkBytes,
                self.budget.max_chunk_bytes,
                byte_count,
                offset,
                "DNG chunk byte count exceeds max_chunk_bytes",
            ));
        }
        self.budget.check_alloc_bytes(byte_count)?;
        let end = offset
            .checked_add(byte_count)
            .ok_or_else(|| ImgError::overflow("dng_chunk_end", Some(offset), Some(byte_count)))?;
        if let Some(total) = self.source_len
            && end > total
        {
            return Err(ImgError::malformed_bounds(
                "DNG chunk extends past end of container",
                Some(offset),
                total,
                end,
            ));
        }
        if compression == DngCompression::Uncompressed && byte_count < expected_uncompressed_bytes {
            return Err(ImgError::malformed_bounds(
                "uncompressed DNG chunk smaller than expected packed pixel bytes",
                Some(offset),
                expected_uncompressed_bytes,
                byte_count,
            ));
        }
        if matches!(
            compression,
            DngCompression::Deflate | DngCompression::LosslessJpeg
        ) && total_image_raw_bytes.max(expected_uncompressed_bytes) > 64 * 1024
        {
            self.budget
                .check_decompressed_ratio(byte_count, expected_uncompressed_bytes)?;
        }
        Ok(())
    }

    pub(crate) fn check_ifd_dimensions(&self, ifd: &ParsedIfd) -> ImgResult<()> {
        if let (Some(w_tag), Some(h_tag)) = (
            ifd.raw_tags.get(&TAG_IMAGE_WIDTH),
            ifd.raw_tags.get(&TAG_IMAGE_LENGTH),
        ) && let (Some(w), Some(h)) = (
            self.read_tag_u64_vec(w_tag)?.first().copied(),
            self.read_tag_u64_vec(h_tag)?.first().copied(),
        ) {
            let wu = u32::try_from(w).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::Width, u64::from(self.budget.max_width), w)
            })?;
            let hu = u32::try_from(h).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::Height, u64::from(self.budget.max_height), h)
            })?;
            self.budget.check_dimensions(wu, hu)?;
        }
        Ok(())
    }

    fn visit_subifds(
        &self,
        sub_tag: &RawTagEntry,
        guard: &mut CycleGuard,
        total_entries: &mut u32,
        metadata_bytes: &mut u64,
        frames: &mut u32,
        sub_ifds: &mut Vec<ParsedIfd>,
    ) -> ImgResult<()> {
        if !matches!(
            sub_tag.field_type,
            TYPE_LONG | TYPE_IFD | TYPE_LONG8 | TYPE_IFD8
        ) {
            return Err(ImgError::malformed(
                format!("unexpected DNG SubIFDs field type {}", sub_tag.field_type),
                None,
            ));
        }
        let projected =
            total_entries.saturating_add(u32::try_from(sub_tag.count).unwrap_or(u32::MAX));
        self.budget.check_ifd_entries(projected)?;
        let ptrs = self.read_tag_u64_vec(sub_tag)?;
        for sub_off in ptrs {
            if sub_off == 0 {
                continue;
            }
            if sub_off < self.header_bytes {
                return Err(ImgError::malformed_bounds(
                    "SubIFD offset overlaps TIFF header",
                    Some(sub_off),
                    self.header_bytes,
                    sub_off,
                ));
            }
            guard.enter(sub_off)?;
            let res = (|| -> ImgResult<()> {
                let mut cur_sub = sub_off;
                let mut first = true;
                while cur_sub != 0 {
                    if !first {
                        if cur_sub < self.header_bytes {
                            return Err(ImgError::malformed_bounds(
                                "SubIFD offset overlaps TIFF header",
                                Some(cur_sub),
                                self.header_bytes,
                                cur_sub,
                            ));
                        }
                        guard.visit_offset(cur_sub)?;
                    }
                    first = false;
                    *frames = frames.saturating_add(1);
                    self.budget.check_frames(*frames)?;
                    let sub_parsed = self.read_ifd(cur_sub, total_entries, metadata_bytes)?;
                    self.check_ifd_dimensions(&sub_parsed)?;
                    let nested_sub = sub_parsed.raw_tags.get(&TAG_SUB_IFDS).cloned();
                    let next_sub = sub_parsed.next_ifd;
                    sub_ifds.push(sub_parsed);
                    if let Some(nested_tag) = nested_sub {
                        self.visit_subifds(
                            &nested_tag,
                            guard,
                            total_entries,
                            metadata_bytes,
                            frames,
                            sub_ifds,
                        )?;
                    }
                    cur_sub = next_sub;
                }
                Ok(())
            })();
            guard.leave();
            res?;
        }
        Ok(())
    }

    pub(crate) fn read_ifd(
        &self,
        ifd_offset: u64,
        total_entries: &mut u32,
        metadata_bytes: &mut u64,
    ) -> ImgResult<ParsedIfd> {
        let count_size = if self.is_bigtiff { 8usize } else { 2usize };
        let count_end = ifd_offset
            .checked_add(count_size as u64)
            .ok_or_else(|| ImgError::overflow("dng_ifd_count_end", Some(ifd_offset), None))?;
        if let Some(total) = self.source_len
            && count_end > total
        {
            return Err(ImgError::malformed_bounds(
                "DNG IFD offset exceeds source length",
                Some(ifd_offset),
                total,
                count_end,
            ));
        }
        let mut cnt_buf = [0u8; 8];
        self.source
            .read_exact_at(ifd_offset, &mut cnt_buf[..count_size])?;

        let entry_count = if self.is_bigtiff {
            let c = read_u64_from(&cnt_buf, self.big_endian);
            u32::try_from(c).map_err(|_| {
                ImgError::budget_exceeded_at(
                    BudgetKind::IfdEntries,
                    u64::from(self.budget.max_ifd_entries),
                    c,
                    ifd_offset,
                    "BigTIFF IFD entry count overflow",
                )
            })?
        } else {
            u32::from(read_u16_from(&cnt_buf[..2], self.big_endian))
        };

        *total_entries = total_entries.checked_add(entry_count).ok_or_else(|| {
            ImgError::overflow(
                "dng_total_ifd_entries",
                Some(u64::from(*total_entries)),
                Some(u64::from(entry_count)),
            )
        })?;
        self.budget.check_ifd_entries(*total_entries)?;

        let entry_wire = if self.is_bigtiff { 20usize } else { 12usize };
        let next_wire = if self.is_bigtiff { 8usize } else { 4usize };
        let table_bytes = (entry_count as usize)
            .checked_mul(entry_wire)
            .and_then(|v| v.checked_add(next_wire))
            .ok_or_else(|| ImgError::overflow("dng_ifd_table_bytes", None, None))?;
        let table_end = count_end.checked_add(table_bytes as u64).ok_or_else(|| {
            ImgError::overflow(
                "dng_ifd_table_end",
                Some(count_end),
                Some(table_bytes as u64),
            )
        })?;
        if let Some(total) = self.source_len
            && table_end > total
        {
            return Err(ImgError::malformed_bounds(
                "DNG IFD table exceeds source length",
                Some(count_end),
                total,
                table_end,
            ));
        }
        let table_buf =
            read_exact_bytes_bounded(self.source, count_end, table_bytes as u64, self.budget)?;

        let inline_cap: u64 = if self.is_bigtiff { 8 } else { 4 };
        let mut cur = SafeCursor::with_base_offset(&table_buf, count_end);
        let mut raw_tags = BTreeMap::new();

        for _ in 0..entry_count {
            let entry_off = cur.stream_offset();
            let tag = tiff_cur_u16(&mut cur, self.big_endian)?;
            let field_type = tiff_cur_u16(&mut cur, self.big_endian)?;
            let count = if self.is_bigtiff {
                tiff_cur_u64(&mut cur, self.big_endian)?
            } else {
                u64::from(tiff_cur_u32(&mut cur, self.big_endian)?)
            };
            let mut inline_bytes = [0u8; 8];
            if self.is_bigtiff {
                let b = cur.read_array::<8>()?;
                inline_bytes.copy_from_slice(&b);
            } else {
                let b = cur.read_array::<4>()?;
                inline_bytes[..4].copy_from_slice(&b);
            }

            let elem_size = tiff_type_size(field_type);
            let payload_bytes = count.checked_mul(elem_size).ok_or_else(|| {
                ImgError::overflow("dng_tag_payload_bytes", Some(count), Some(elem_size))
            })?;
            let out_of_line_offset = if payload_bytes > inline_cap {
                let off = if self.is_bigtiff {
                    read_u64_from(&inline_bytes, self.big_endian)
                } else {
                    u64::from(read_u32_from(&inline_bytes[..4], self.big_endian))
                };
                if off < self.header_bytes {
                    return Err(ImgError::malformed_bounds(
                        format!("DNG tag {tag} offset overlaps TIFF header"),
                        Some(entry_off),
                        self.header_bytes,
                        off,
                    ));
                }
                let end = off.checked_add(payload_bytes).ok_or_else(|| {
                    ImgError::overflow("dng_tag_payload_end", Some(off), Some(payload_bytes))
                })?;
                if let Some(total) = self.source_len
                    && end > total
                {
                    return Err(ImgError::malformed_bounds(
                        format!("DNG tag {tag} payload exceeds container bounds"),
                        Some(entry_off),
                        total,
                        end,
                    ));
                }
                let is_strip_or_tile = matches!(
                    tag,
                    TAG_STRIP_OFFSETS
                        | TAG_STRIP_BYTE_COUNTS
                        | TAG_TILE_OFFSETS
                        | TAG_TILE_BYTE_COUNTS
                );
                let is_subifd = tag == TAG_SUB_IFDS;
                if is_strip_or_tile {
                    self.budget.check_tile_count(count)?;
                } else if !is_subifd {
                    self.budget.check_metadata_bytes(payload_bytes)?;
                    *metadata_bytes =
                        metadata_bytes.checked_add(payload_bytes).ok_or_else(|| {
                            ImgError::overflow(
                                "dng_metadata_bytes",
                                Some(*metadata_bytes),
                                Some(payload_bytes),
                            )
                        })?;
                    self.budget.check_metadata_bytes(*metadata_bytes)?;
                }
                off
            } else {
                0
            };

            if raw_tags
                .insert(
                    tag,
                    RawTagEntry {
                        field_type,
                        count,
                        payload_bytes,
                        inline_bytes,
                        out_of_line_offset,
                    },
                )
                .is_some()
            {
                return Err(ImgError::malformed(
                    format!("duplicate TIFF/DNG IFD tag {tag}"),
                    Some(entry_off),
                ));
            }
        }

        let next_ifd = if self.is_bigtiff {
            tiff_cur_u64(&mut cur, self.big_endian)?
        } else {
            u64::from(tiff_cur_u32(&mut cur, self.big_endian)?)
        };
        if next_ifd != 0 && next_ifd < self.header_bytes {
            return Err(ImgError::malformed_bounds(
                "DNG next IFD offset overlaps TIFF header",
                Some(next_ifd),
                self.header_bytes,
                next_ifd,
            ));
        }

        Ok(ParsedIfd { raw_tags, next_ifd })
    }

    pub(crate) fn read_tag_bytes(&self, entry: &RawTagEntry) -> ImgResult<Vec<u8>> {
        let inline_cap = if self.is_bigtiff { 8u64 } else { 4u64 };
        if entry.payload_bytes <= inline_cap {
            Ok(entry.inline_bytes[..entry.payload_bytes as usize].to_vec())
        } else {
            self.read_chunk_bytes_bounded(entry.out_of_line_offset, entry.payload_bytes)
        }
    }

    fn read_chunk_bytes_bounded(&self, offset: u64, byte_count: u64) -> ImgResult<Vec<u8>> {
        if offset < self.header_bytes {
            return Err(ImgError::malformed_bounds(
                "offset overlaps TIFF header",
                Some(offset),
                self.header_bytes,
                offset,
            ));
        }
        self.budget.check_alloc_bytes(byte_count)?;
        if let Some(total) = self.source_len {
            let end = offset.checked_add(byte_count).ok_or_else(|| {
                ImgError::overflow("read_tag_end", Some(offset), Some(byte_count))
            })?;
            if end > total {
                return Err(ImgError::malformed_bounds(
                    "DNG tag payload exceeds source length",
                    Some(offset),
                    total,
                    end,
                ));
            }
        }
        read_chunk_bytes(self.source, offset, byte_count, self.budget)
    }

    pub(crate) fn read_tag_u64_vec(&self, entry: &RawTagEntry) -> ImgResult<Vec<u64>> {
        if !matches!(
            entry.field_type,
            TYPE_BYTE | TYPE_UNDEFINED | TYPE_SHORT | TYPE_LONG | TYPE_IFD | TYPE_LONG8 | TYPE_IFD8
        ) {
            return Err(ImgError::malformed(
                format!("unexpected integer TIFF field type {}", entry.field_type),
                None,
            ));
        }
        let alloc_bytes = entry
            .count
            .checked_mul(8)
            .ok_or_else(|| ImgError::overflow("dng_u64_tag_alloc", Some(entry.count), Some(8)))?;
        self.budget.check_alloc_bytes(alloc_bytes)?;
        let count = usize::try_from(entry.count)
            .map_err(|_| ImgError::overflow("dng_tag_count_usize", Some(entry.count), None))?;
        let raw = self.read_tag_bytes(entry)?;
        let mut out = Vec::with_capacity(count);
        let mut cur = SafeCursor::new(&raw);
        for _ in 0..count {
            let v = match entry.field_type {
                TYPE_BYTE | TYPE_UNDEFINED => u64::from(cur.read_u8()?),
                TYPE_SHORT => u64::from(tiff_cur_u16(&mut cur, self.big_endian)?),
                TYPE_LONG | TYPE_IFD => u64::from(tiff_cur_u32(&mut cur, self.big_endian)?),
                TYPE_LONG8 | TYPE_IFD8 => tiff_cur_u64(&mut cur, self.big_endian)?,
                other => {
                    return Err(ImgError::malformed(
                        format!("unexpected integer TIFF field type {other}"),
                        None,
                    ));
                }
            };
            out.push(v);
        }
        Ok(out)
    }

    pub(crate) fn read_tag_f32_vec(&self, entry: &RawTagEntry) -> ImgResult<Vec<f32>> {
        if !matches!(
            entry.field_type,
            TYPE_BYTE | TYPE_SHORT | TYPE_LONG | TYPE_RATIONAL | TYPE_SRATIONAL | 11 | 12
        ) {
            return Err(ImgError::malformed(
                format!("unexpected numeric TIFF field type {}", entry.field_type),
                None,
            ));
        }
        let alloc_bytes = entry
            .count
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("dng_f32_tag_alloc", Some(entry.count), Some(4)))?;
        self.budget.check_alloc_bytes(alloc_bytes)?;
        let count = usize::try_from(entry.count)
            .map_err(|_| ImgError::overflow("dng_f32_tag_count", Some(entry.count), None))?;
        let raw = self.read_tag_bytes(entry)?;
        let mut out = Vec::with_capacity(count);
        let mut cur = SafeCursor::new(&raw);
        for _ in 0..count {
            let v = match entry.field_type {
                TYPE_BYTE => f32::from(cur.read_u8()?),
                TYPE_SHORT => f32::from(tiff_cur_u16(&mut cur, self.big_endian)?),
                TYPE_LONG => tiff_cur_u32(&mut cur, self.big_endian)? as f32,
                TYPE_RATIONAL => {
                    let num = tiff_cur_u32(&mut cur, self.big_endian)?;
                    let den = tiff_cur_u32(&mut cur, self.big_endian)?;
                    if den == 0 {
                        return Err(ImgError::malformed(
                            "zero denominator in TIFF RATIONAL",
                            None,
                        ));
                    }
                    (f64::from(num) / f64::from(den)) as f32
                }
                TYPE_SRATIONAL => {
                    let num = tiff_cur_i32(&mut cur, self.big_endian)?;
                    let den = tiff_cur_i32(&mut cur, self.big_endian)?;
                    if den == 0 {
                        return Err(ImgError::malformed(
                            "zero denominator in TIFF SRATIONAL",
                            None,
                        ));
                    }
                    (f64::from(num) / f64::from(den)) as f32
                }
                11 => {
                    if self.big_endian {
                        cur.read_f32_be()?
                    } else {
                        cur.read_f32_le()?
                    }
                }
                12 => {
                    let d = if self.big_endian {
                        cur.read_f64_be()?
                    } else {
                        cur.read_f64_le()?
                    };
                    d as f32
                }
                other => {
                    return Err(ImgError::malformed(
                        format!("unexpected numeric TIFF field type {other}"),
                        None,
                    ));
                }
            };
            out.push(v);
        }
        Ok(out)
    }

    fn required_tag_u32(&self, ifd: &ParsedIfd, tag: u16, name: &str) -> ImgResult<u32> {
        let val = self.optional_tag_u64(ifd, tag)?.ok_or_else(|| {
            ImgError::malformed(format!("DNG IFD missing required {name} ({tag})"), None)
        })?;
        u32::try_from(val)
            .map_err(|_| ImgError::malformed(format!("DNG {name} value {val} exceeds u32"), None))
    }

    pub(crate) fn optional_tag_u64(&self, ifd: &ParsedIfd, tag: u16) -> ImgResult<Option<u64>> {
        let Some(entry) = ifd.raw_tags.get(&tag) else {
            return Ok(None);
        };
        let vals = self.read_tag_u64_vec(entry)?;
        Ok(vals.first().copied())
    }

    pub(crate) fn read_optional_ascii(
        &self,
        ifd: &ParsedIfd,
        tag: u16,
    ) -> ImgResult<Option<String>> {
        let Some(entry) = ifd.raw_tags.get(&tag) else {
            return Ok(None);
        };
        if entry.field_type != TYPE_ASCII {
            return Ok(None);
        }
        let raw = self.read_tag_bytes(entry)?;
        let trimmed = raw.split(|&b| b == 0).next().unwrap_or(&[]).to_vec();
        let s = String::from_utf8_lossy(&trimmed).trim().to_owned();
        if s.is_empty() { Ok(None) } else { Ok(Some(s)) }
    }

    pub(crate) fn read_optional_quad_f32(
        &self,
        primary: &ParsedIfd,
        secondary: &ParsedIfd,
        tag: u16,
    ) -> ImgResult<Option<[f32; 4]>> {
        let Some(entry) = primary
            .raw_tags
            .get(&tag)
            .or_else(|| secondary.raw_tags.get(&tag))
        else {
            return Ok(None);
        };
        let vals = self.read_tag_f32_vec(entry)?;
        match vals.as_slice() {
            [a] => Ok(Some([*a; 4])),
            [a, b, c, d, ..] => Ok(Some([*a, *b, *c, *d])),
            _ => Ok(None),
        }
    }

    pub(crate) fn read_optional_triple_f32(
        &self,
        primary: &ParsedIfd,
        secondary: &ParsedIfd,
        tag: u16,
    ) -> ImgResult<Option<[f32; 3]>> {
        let Some(entry) = primary
            .raw_tags
            .get(&tag)
            .or_else(|| secondary.raw_tags.get(&tag))
        else {
            return Ok(None);
        };
        let vals = self.read_tag_f32_vec(entry)?;
        if vals.len() >= 3 {
            Ok(Some([vals[0], vals[1], vals[2]]))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn read_optional_matrix_3x3(
        &self,
        primary: &ParsedIfd,
        secondary: &ParsedIfd,
        tag: u16,
    ) -> ImgResult<Option<[[f32; 3]; 3]>> {
        let Some(entry) = primary
            .raw_tags
            .get(&tag)
            .or_else(|| secondary.raw_tags.get(&tag))
        else {
            return Ok(None);
        };
        let vals = self.read_tag_f32_vec(entry)?;
        if vals.len() >= 9 {
            Ok(Some([
                [vals[0], vals[1], vals[2]],
                [vals[3], vals[4], vals[5]],
                [vals[6], vals[7], vals[8]],
            ]))
        } else {
            Ok(None)
        }
    }
}

/// Maximum eager allocation for a single read when `source.len()` is unknown (e.g. an
/// incomplete streaming prefix or an unsized `ByteSource`). Matches the 64 KiB preflight
/// header window so in-prefix reads incur zero extra range requests.
const UNKNOWN_LEN_EAGER_CAP: usize = 64 * 1024;

/// Reject overlapping or duplicate `(offset, byte_count)` chunk ranges to prevent
/// multi-strip/tile read and decode amplification.
pub(crate) fn reject_overlapping_chunk_ranges<I>(
    ranges: I,
    count: usize,
    message: &'static str,
) -> ImgResult<()>
where
    I: IntoIterator<Item = (u64, u64)>,
{
    if count <= 1 {
        return Ok(());
    }
    let mut intervals = Vec::with_capacity(count);
    for (offset, byte_count) in ranges {
        intervals.push((offset, offset.saturating_add(byte_count)));
    }
    libimg_core::sort_unstable_compact(&mut intervals);
    for pair in intervals.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(ImgError::malformed(message, Some(pair[1].0)));
        }
    }
    Ok(())
}

pub(crate) fn read_chunk_bytes<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    byte_count: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if byte_count > budget.max_chunk_bytes {
        return Err(ImgError::budget_exceeded_at(
            BudgetKind::ChunkBytes,
            budget.max_chunk_bytes,
            byte_count,
            offset,
            "DNG read exceeds max_chunk_bytes",
        ));
    }
    read_exact_bytes_bounded(source, offset, byte_count, budget)
}

fn read_exact_bytes_bounded<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    byte_count: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.check_bytes_read(byte_count)?;
    budget.check_alloc_bytes(byte_count)?;
    let end = offset
        .checked_add(byte_count)
        .ok_or_else(|| ImgError::overflow("dng_read_end", Some(offset), Some(byte_count)))?;
    if let Some(total) = source.len()
        && end > total
    {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            message: format!("read [{offset}, {end}) exceeds source length {total}"),
            offset: Some(offset),
        });
    }
    let len = usize::try_from(byte_count)
        .map_err(|_| ImgError::overflow("dng_read_usize", Some(byte_count), None))?;
    if source.len().is_none() && len > UNKNOWN_LEN_EAGER_CAP {
        if source.is_seekable() {
            // Probe the final byte before allocating so truncated unknown-length sources
            // (including incomplete prefix preflight) fail with zero heap allocation and
            // zero duplicate bytes read on success.
            let mut last = [0u8; 1];
            source.read_exact_at(end - 1, &mut last)?;
            let mut buf = vec![0u8; len];
            source.read_exact_at(offset, &mut buf[..len - 1])?;
            buf[len - 1] = last[0];
            return Ok(buf);
        }
        // Non-seekable unknown-length source: grow in bounded chunks with capacity <= len.
        let mut buf = Vec::new();
        while buf.len() < len {
            let start = buf.len();
            let step = (len - start).min(UNKNOWN_LEN_EAGER_CAP);
            if buf.capacity() < start + step {
                let target_extra = (len - start).min(start.max(UNKNOWN_LEN_EAGER_CAP));
                buf.reserve_exact(target_extra);
            }
            buf.resize(start + step, 0);
            source.read_exact_at(offset + start as u64, &mut buf[start..])?;
        }
        return Ok(buf);
    }
    let mut buf = vec![0u8; len];
    source.read_exact_at(offset, &mut buf)?;
    Ok(buf)
}

pub(crate) fn cfa_bytes_to_pattern(bytes: &[u8]) -> ImgResult<CfaPattern> {
    if bytes.len() != 4 {
        return Err(ImgError::malformed_bounds(
            "DNG CFAPattern must contain exactly 4 bytes",
            None,
            4,
            bytes.len() as u64,
        ));
    }
    match [bytes[0], bytes[1], bytes[2], bytes[3]] {
        [0, 1, 1, 2] => Ok(CfaPattern::Rggb),
        [2, 1, 1, 0] => Ok(CfaPattern::Bggr),
        [1, 0, 2, 1] => Ok(CfaPattern::Grbg),
        [1, 2, 0, 1] => Ok(CfaPattern::Gbrg),
        other => Err(ImgError::unsupported(
            format!("unsupported DNG CFAPattern {other:?}"),
            None,
        )),
    }
}

fn cfa_pattern_to_bytes(pattern: CfaPattern) -> [u8; 4] {
    match pattern {
        CfaPattern::Rggb => [0, 1, 1, 2],
        CfaPattern::Bggr => [2, 1, 1, 0],
        CfaPattern::Grbg => [1, 0, 2, 1],
        CfaPattern::Gbrg => [1, 2, 0, 1],
        CfaPattern::XTrans6x6 | CfaPattern::FourColor => [0, 1, 1, 2],
    }
}

fn expected_packed_bytes(w: u32, h: u32, bits: u8) -> ImgResult<u64> {
    let w64 = u64::from(w);
    let h64 = u64::from(h);
    match bits {
        8 => w64
            .checked_mul(h64)
            .ok_or_else(|| ImgError::overflow("dng_packed_bytes_8", Some(w64), Some(h64))),
        16 => w64
            .checked_mul(h64)
            .and_then(|p| p.checked_mul(2))
            .ok_or_else(|| ImgError::overflow("dng_packed_bytes_16", Some(w64), Some(h64))),
        _ => {
            let row_bits = w64.checked_mul(u64::from(bits)).ok_or_else(|| {
                ImgError::overflow("dng_row_bits", Some(w64), Some(u64::from(bits)))
            })?;
            let row_bytes = row_bits.div_ceil(8);
            row_bytes
                .checked_mul(h64)
                .ok_or_else(|| ImgError::overflow("dng_packed_bytes", Some(row_bytes), Some(h64)))
        }
    }
}

struct ChunkDecodeSpec {
    chunk_w: u32,
    chunk_h: u32,
    bits: u8,
    compression: DngCompression,
    predictor: u16,
    big_endian: bool,
    total_image_raw_bytes: u64,
}

fn decode_chunk_samples(
    compressed: &[u8],
    spec: ChunkDecodeSpec,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let w = spec.chunk_w as usize;
    let h = spec.chunk_h as usize;

    let out_bytes = u64::from(spec.chunk_w)
        .checked_mul(u64::from(spec.chunk_h))
        .and_then(|p| p.checked_mul(2))
        .ok_or_else(|| ImgError::overflow("dng_chunk_out_bytes", None, None))?;
    let total = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("dng_chunk_samples", Some(w as u64), Some(h as u64)))?;

    match spec.compression {
        DngCompression::Uncompressed => {
            budget.check_alloc_bytes((compressed.len() as u64).saturating_add(out_bytes))?;
            validate_uncompressed_chunk_len(compressed, w, h, spec.bits)?;
            let mut out = try_alloc_vec_filled(total, 0u16, budget)?;
            decode_uncompressed_chunk_into(compressed, w, h, spec.bits, spec.big_endian, &mut out)?;
            Ok(out)
        }
        DngCompression::Deflate => {
            let expected_raw_u64 = expected_packed_bytes(spec.chunk_w, spec.chunk_h, spec.bits)?;
            if spec.total_image_raw_bytes.max(expected_raw_u64) > 64 * 1024 {
                budget.check_decompressed_ratio(compressed.len() as u64, expected_raw_u64)?;
            }
            budget.check_alloc_bytes(
                (compressed.len() as u64)
                    .saturating_add(expected_raw_u64)
                    .saturating_add(out_bytes),
            )?;
            let mut out = try_alloc_vec_filled(total, 0u16, budget)?;
            decode_deflate_chunk_into(compressed, spec, u16::MAX, &mut out, budget)?;
            Ok(out)
        }
        DngCompression::LosslessJpeg => ljpeg::decode_ljpeg(compressed, w, h, budget),
    }
}

fn decode_chunk_samples_into(
    compressed: &[u8],
    spec: ChunkDecodeSpec,
    mask: u16,
    dst: &mut [u16],
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let w = spec.chunk_w as usize;
    let h = spec.chunk_h as usize;
    match spec.compression {
        DngCompression::Uncompressed => {
            budget.check_alloc_bytes(compressed.len() as u64)?;
            decode_uncompressed_chunk_into(compressed, w, h, spec.bits, spec.big_endian, dst)
        }
        DngCompression::Deflate => decode_deflate_chunk_into(compressed, spec, mask, dst, budget),
        DngCompression::LosslessJpeg => {
            ljpeg::decode_ljpeg_into(compressed, w, h, mask, dst, budget)
        }
    }
}

fn decode_deflate_chunk_into(
    compressed: &[u8],
    spec: ChunkDecodeSpec,
    mask: u16,
    dst: &mut [u16],
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let w = spec.chunk_w as usize;
    let h = spec.chunk_h as usize;
    let expected_raw_u64 = expected_packed_bytes(spec.chunk_w, spec.chunk_h, spec.bits)?;
    let expected_raw_bytes = usize::try_from(expected_raw_u64)
        .map_err(|_| ImgError::overflow("dng_deflate_bytes_usize", Some(expected_raw_u64), None))?;
    if spec.total_image_raw_bytes.max(expected_raw_u64) > 64 * 1024 {
        budget.check_decompressed_ratio(compressed.len() as u64, expected_raw_u64)?;
    }
    budget.check_alloc_bytes((compressed.len() as u64).saturating_add(expected_raw_u64))?;
    let mut raw = try_alloc_vec_filled(expected_raw_bytes, 0u8, budget)?;
    let written = match decompress_zlib_into(compressed, &mut raw) {
        Ok(n) => n,
        Err(DeflateError::OutputTooLarge) => {
            return Err(ImgError::malformed_bounds(
                "DNG Deflate stream decompressed size mismatch",
                None,
                expected_raw_bytes as u64,
                expected_raw_u64.saturating_add(1),
            ));
        }
        Err(e) => {
            return Err(ImgError::malformed(
                format!("DNG Deflate stream error: {e}"),
                None,
            ));
        }
    };
    if written != expected_raw_bytes {
        return Err(ImgError::malformed_bounds(
            "DNG Deflate stream decompressed size mismatch",
            None,
            expected_raw_bytes as u64,
            written as u64,
        ));
    }
    decode_uncompressed_chunk_into(&raw, w, h, spec.bits, spec.big_endian, dst)?;
    if spec.predictor == 2 {
        if spec.bits == 8 {
            for y in 0..h {
                let row = &mut dst[y * w..(y + 1) * w];
                for x in 1..w {
                    row[x] = ((row[x] as u8).wrapping_add(row[x - 1] as u8)) as u16;
                }
            }
        } else {
            for y in 0..h {
                let row = &mut dst[y * w..(y + 1) * w];
                for x in 1..w {
                    row[x] = row[x].wrapping_add(row[x - 1]);
                }
            }
            if mask != u16::MAX {
                for s in dst.iter_mut() {
                    *s &= mask;
                }
            }
        }
    }
    Ok(())
}

fn validate_uncompressed_chunk_len(raw: &[u8], w: usize, h: usize, bits: u8) -> ImgResult<usize> {
    let (row_bytes, msg) = match bits {
        8 => (w, "truncated 8-bit DNG chunk"),
        16 => (
            w.checked_mul(2).ok_or_else(|| {
                ImgError::overflow("dng_uncomp_16_bytes", Some(w as u64), Some(2))
            })?,
            "truncated 16-bit DNG chunk",
        ),
        12 => (
            w.checked_mul(12)
                .ok_or_else(|| ImgError::overflow("dng_uncomp_12_bits", Some(w as u64), Some(12)))?
                .div_ceil(8),
            "truncated 12-bit DNG chunk",
        ),
        14 => (
            w.checked_mul(14)
                .ok_or_else(|| ImgError::overflow("dng_uncomp_14_bits", Some(w as u64), Some(14)))?
                .div_ceil(8),
            "truncated 14-bit DNG chunk",
        ),
        other => (
            w.checked_mul(usize::from(other))
                .ok_or_else(|| {
                    ImgError::overflow("dng_uncomp_n_bits", Some(w as u64), Some(u64::from(other)))
                })?
                .div_ceil(8),
            "truncated packed DNG chunk",
        ),
    };
    let needed = row_bytes.checked_mul(h).ok_or_else(|| {
        ImgError::overflow("dng_uncomp_bytes", Some(row_bytes as u64), Some(h as u64))
    })?;
    if raw.len() < needed {
        return Err(ImgError::malformed_bounds(
            msg,
            None,
            needed as u64,
            raw.len() as u64,
        ));
    }
    Ok(row_bytes)
}

#[inline]
fn decode_uncompressed_row_into(
    row: &[u8],
    bits: u8,
    big_endian: bool,
    simd_enabled: bool,
    dst: &mut [u16],
) -> ImgResult<()> {
    match bits {
        8 => {
            for (d, &b) in dst.iter_mut().zip(row.iter()) {
                *d = u16::from(b);
            }
            Ok(())
        }
        10 => unpack_row_10_be_into(row, dst),
        12 => unpack_row_12_be_into_with_simd(row, dst, simd_enabled),
        14 => unpack_row_14_be_into(row, dst),
        16 => {
            let (pairs, _) = row.as_chunks::<2>();
            if big_endian {
                for (d, p) in dst.iter_mut().zip(pairs.iter()) {
                    *d = u16::from_be_bytes(*p);
                }
            } else {
                for (d, p) in dst.iter_mut().zip(pairs.iter()) {
                    *d = u16::from_le_bytes(*p);
                }
            }
            Ok(())
        }
        other => unpack_row_nbits_be_into(row, other, dst, "truncated packed DNG row"),
    }
}

fn decode_uncompressed_chunk_into(
    raw: &[u8],
    w: usize,
    h: usize,
    bits: u8,
    big_endian: bool,
    dst: &mut [u16],
) -> ImgResult<()> {
    let row_bytes = validate_uncompressed_chunk_len(raw, w, h, bits)?;
    for y in 0..h {
        decode_uncompressed_row_into(
            &raw[y * row_bytes..(y + 1) * row_bytes],
            bits,
            big_endian,
            false,
            &mut dst[y * w..(y + 1) * w],
        )?;
    }
    Ok(())
}

fn encode_chunk_samples(
    samples: &[u16],
    w: u32,
    h: u32,
    bits: u8,
    big_endian: bool,
    options: &DngWriteOptions,
) -> ImgResult<Vec<u8>> {
    match options.compression {
        DngCompression::Uncompressed => {
            encode_uncompressed_chunk(samples, w as usize, h as usize, bits, big_endian)
        }
        DngCompression::Deflate => {
            let mut work = samples.to_vec();
            if options.tiff_predictor == 2 {
                let wu = w as usize;
                let hu = h as usize;
                for y in 0..hu {
                    let row = &mut work[y * wu..(y + 1) * wu];
                    if bits == 8 {
                        for x in (1..wu).rev() {
                            row[x] = ((row[x] as u8).wrapping_sub(row[x - 1] as u8)) as u16;
                        }
                    } else {
                        for x in (1..wu).rev() {
                            row[x] = row[x].wrapping_sub(row[x - 1]);
                        }
                    }
                }
            }
            let raw = encode_uncompressed_chunk(&work, w as usize, h as usize, bits, big_endian)?;
            Ok(compress_zlib(&raw, CompressionLevel::Default))
        }
        DngCompression::LosslessJpeg => ljpeg::encode_ljpeg(
            samples,
            ljpeg::LjpegEncodeParams {
                w: w as usize,
                h: h as usize,
                precision: bits,
                predictor: options.ljpeg_predictor,
                two_component: options.ljpeg_two_component,
                point_transform: options.ljpeg_point_transform,
                restart_interval: options.ljpeg_restart_interval,
            },
        ),
    }
}

fn encode_uncompressed_chunk(
    samples: &[u16],
    w: usize,
    h: usize,
    bits: u8,
    big_endian: bool,
) -> ImgResult<Vec<u8>> {
    match bits {
        8 => Ok(samples.iter().map(|&v| v as u8).collect()),
        16 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &v in samples {
                if big_endian {
                    out.extend_from_slice(&v.to_be_bytes());
                } else {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Ok(out)
        }
        _ => {
            let row_bytes = (w * usize::from(bits)).div_ceil(8);
            let mut out = Vec::with_capacity(row_bytes * h);
            let mask = (1u32 << bits) - 1;
            for y in 0..h {
                let mut acc = 0u32;
                let mut acc_bits = 0u8;
                for &s in &samples[y * w..(y + 1) * w] {
                    acc = (acc << bits) | (u32::from(s) & mask);
                    acc_bits += bits;
                    while acc_bits >= 8 {
                        acc_bits -= 8;
                        out.push(((acc >> acc_bits) & 0xFF) as u8);
                        acc &= (1u32 << acc_bits) - 1;
                    }
                }
                if acc_bits > 0 {
                    out.push(((acc << (8 - acc_bits)) & 0xFF) as u8);
                }
            }
            Ok(out)
        }
    }
}

// ============================================================================
// TIFF/DNG Low-Level Writers & Readers
// ============================================================================

#[derive(Debug, Clone)]
struct IfdWriteEntry {
    tag: u16,
    field_type: u16,
    count: u32,
    payload: Vec<u8>,
}

impl IfdWriteEntry {
    fn bytes(tag: u16, data: Vec<u8>) -> Self {
        Self {
            tag,
            field_type: TYPE_BYTE,
            count: data.len() as u32,
            payload: data,
        }
    }

    fn ascii(tag: u16, s: &str) -> Self {
        let mut payload = s.as_bytes().to_vec();
        payload.push(0);
        Self {
            tag,
            field_type: TYPE_ASCII,
            count: payload.len() as u32,
            payload,
        }
    }

    fn short(tag: u16, vals: Vec<u16>) -> Self {
        Self {
            tag,
            field_type: TYPE_SHORT,
            count: vals.len() as u32,
            payload: vals.into_iter().flat_map(u16::to_le_bytes).collect(), // encoded per endianness in write_ifd
        }
    }

    fn long(tag: u16, vals: Vec<u32>) -> Self {
        Self {
            tag,
            field_type: TYPE_LONG,
            count: vals.len() as u32,
            payload: vals.into_iter().flat_map(u32::to_le_bytes).collect(),
        }
    }

    fn ifd_ptrs(tag: u16, vals: Vec<u32>) -> Self {
        Self {
            tag,
            field_type: TYPE_IFD,
            count: vals.len() as u32,
            payload: vals.into_iter().flat_map(u32::to_le_bytes).collect(),
        }
    }

    fn rationals(tag: u16, vals: Vec<(u32, u32)>) -> Self {
        let mut payload = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in &vals {
            payload.extend_from_slice(&n.to_le_bytes());
            payload.extend_from_slice(&d.to_le_bytes());
        }
        Self {
            tag,
            field_type: TYPE_RATIONAL,
            count: vals.len() as u32,
            payload,
        }
    }

    fn srationals(tag: u16, vals: Vec<(i32, i32)>) -> Self {
        let mut payload = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in &vals {
            payload.extend_from_slice(&n.to_le_bytes());
            payload.extend_from_slice(&d.to_le_bytes());
        }
        Self {
            tag,
            field_type: TYPE_SRATIONAL,
            count: vals.len() as u32,
            payload,
        }
    }
}

fn ifd_wire_size(entries: &[IfdWriteEntry]) -> usize {
    let dir_bytes = 2 + entries.len() * 12 + 4;
    let extra: usize = entries
        .iter()
        .map(|e| {
            if e.payload.len() > 4 {
                e.payload.len() + (e.payload.len() & 1)
            } else {
                0
            }
        })
        .sum();
    dir_bytes + extra
}

fn write_ifd(
    out: &mut Vec<u8>,
    ifd_start: usize,
    entries: &[IfdWriteEntry],
    big_endian: bool,
) -> ImgResult<()> {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| e.tag);

    let dir_bytes = 2 + sorted.len() * 12 + 4;
    let mut data_cursor = ifd_start + dir_bytes;
    let mut extra_data = Vec::new();

    write_u16(out, sorted.len() as u16, big_endian);
    for e in &sorted {
        let payload = reencode_payload_endian(&e.payload, e.field_type, big_endian);
        write_u16(out, e.tag, big_endian);
        write_u16(out, e.field_type, big_endian);
        write_u32(out, e.count, big_endian);
        if payload.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(&payload);
            out.extend_from_slice(&inline);
        } else {
            let off_u32 = u32::try_from(data_cursor).map_err(|_| {
                ImgError::overflow("dng_ifd_payload_offset", Some(data_cursor as u64), None)
            })?;
            write_u32(out, off_u32, big_endian);
            extra_data.extend_from_slice(&payload);
            if payload.len() & 1 != 0 {
                extra_data.push(0);
            }
            data_cursor += payload.len() + (payload.len() & 1);
        }
    }
    write_u32(out, 0, big_endian); // next IFD = 0
    out.extend_from_slice(&extra_data);
    Ok(())
}

fn reencode_payload_endian(le_payload: &[u8], field_type: u16, big_endian: bool) -> Vec<u8> {
    if !big_endian {
        return le_payload.to_vec();
    }
    match field_type {
        TYPE_SHORT => le_payload
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| u16::from_le_bytes([c[0], c[1]]).to_be_bytes())
            .collect(),
        TYPE_LONG | TYPE_IFD | TYPE_RATIONAL | TYPE_SRATIONAL => le_payload
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]).to_be_bytes())
            .collect(),
        _ => le_payload.to_vec(),
    }
}

fn white_level_scalar_u32(white: &[f32; 4]) -> ImgResult<u32> {
    let v0 = white[0];
    if !v0.is_finite() || v0 < 0.0 || v0 > u32::MAX as f32 || (v0 - v0.round()).abs() > 1e-4 {
        return Err(ImgError::malformed(
            "DNG WhiteLevel must be a finite non-negative integer",
            None,
        ));
    }
    for &v in &white[1..] {
        if !v.is_finite() || (v - v0).abs() > 1e-4 {
            return Err(ImgError::malformed(
                "Bayer CFA DNG WhiteLevel (SamplesPerPixel=1) must be uniform across channels",
                None,
            ));
        }
    }
    Ok(v0.round() as u32)
}

fn f32_to_urational(v: f32) -> ImgResult<(u32, u32)> {
    if !v.is_finite() || v < 0.0 {
        return Err(ImgError::malformed(
            "DNG unsigned RATIONAL value must be finite and >= 0",
            None,
        ));
    }
    if (v - v.round()).abs() < 1e-6 && v <= u32::MAX as f32 {
        return Ok((v.round() as u32, 1));
    }
    let den = 10_000u32;
    let scaled = f64::from(v) * f64::from(den);
    if scaled > f64::from(u32::MAX) {
        return Err(ImgError::malformed(
            "DNG unsigned RATIONAL value exceeds u32 range",
            None,
        ));
    }
    Ok((scaled.round() as u32, den))
}

fn f32_to_srational(v: f32) -> ImgResult<(i32, i32)> {
    if !v.is_finite() {
        return Err(ImgError::malformed(
            "DNG signed SRATIONAL value must be finite",
            None,
        ));
    }
    if (v - v.round()).abs() < 1e-6 && v >= i32::MIN as f32 && v <= i32::MAX as f32 {
        return Ok((v.round() as i32, 1));
    }
    let den = 10_000i32;
    let scaled = f64::from(v) * f64::from(den);
    if scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
        return Err(ImgError::malformed(
            "DNG signed SRATIONAL value exceeds i32 range",
            None,
        ));
    }
    Ok((scaled.round() as i32, den))
}

pub(crate) use libimg_io::container::{
    read_u16_endian as read_u16_from, read_u32_endian as read_u32_from,
};
use libimg_io::container::{
    read_u64_endian as read_u64_from, tiff_field_type_size as tiff_type_size,
};

fn write_u16(out: &mut Vec<u8>, v: u16, big_endian: bool) {
    if big_endian {
        out.extend_from_slice(&v.to_be_bytes());
    } else {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_u32(out: &mut Vec<u8>, v: u32, big_endian: bool) {
    if big_endian {
        out.extend_from_slice(&v.to_be_bytes());
    } else {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub(crate) fn tiff_cur_u16(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u16> {
    if big_endian {
        cur.read_u16_be()
    } else {
        cur.read_u16_le()
    }
}

fn tiff_cur_u32(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u32> {
    if big_endian {
        cur.read_u32_be()
    } else {
        cur.read_u32_le()
    }
}

fn tiff_cur_i32(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<i32> {
    if big_endian {
        cur.read_i32_be()
    } else {
        cur.read_i32_le()
    }
}

fn tiff_cur_u64(cur: &mut SafeCursor<'_>, big_endian: bool) -> ImgResult<u64> {
    if big_endian {
        cur.read_u64_be()
    } else {
        cur.read_u64_le()
    }
}

// ============================================================================
// Clean-Room ITU-T.81 Lossless JPEG (SOF3, Predictors 1..=7, Pt, DRI)
// ============================================================================

pub(crate) mod ljpeg {
    use super::*;

    const FAST_BITS: usize = 10;
    const FAST_SIZE: usize = 1 << FAST_BITS;
    /// Maximum `code_len + ssss` for a fast-table entry (`23`); two entries fit in 56 bits with
    /// `56 - 46 = 10 == FAST_BITS` bits left over for lookup-before-refill.
    const FAST_MAX_TOTAL: u32 = 23;

    #[derive(Debug, Clone)]
    pub(crate) struct HuffTable {
        mincode: [i32; 17],
        maxcode: [i32; 17],
        valptr: [usize; 17],
        huffval: Vec<u8>,
        /// Packed 10-bit lookup for `code_len <= 10`, `ssss <= 15`, `code_len + ssss <= 23`:
        /// bits `0..6` = `total = code_len + ssss` (`0` = slow path), bits `8..14` = `code_len`,
        /// bits `16..22` = `63 - ssss`, bits `32..64` = signed `i32` ITU-T T.81 extend bias
        /// `(-1 << ssss) + 1`. Padding bits between shift fields are zero so `wrapping_shl`/`shr`
        /// need no masks.
        fast: Box<[u64; FAST_SIZE]>,
    }

    impl HuffTable {
        pub(crate) fn decode_with<F>(&self, mut read_bit: F) -> ImgResult<u8>
        where
            F: FnMut() -> ImgResult<u8>,
        {
            let mut code: i32 = 0;
            for len in 1..=16usize {
                code = (code << 1) | i32::from(read_bit()?);
                if self.maxcode[len] >= 0 && code <= self.maxcode[len] {
                    let idx = self.valptr[len] + (code - self.mincode[len]) as usize;
                    return self.huffval.get(idx).copied().ok_or_else(|| {
                        LjpegError::Malformed("LJPEG Huffman symbol index out of range".to_owned())
                            .into()
                    });
                }
            }
            Err(LjpegError::Malformed("invalid LJPEG Huffman code (>16 bits)".to_owned()).into())
        }

        fn build(bits: &[u8; 16], huffval: Vec<u8>) -> ImgResult<Self> {
            let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
            if total > 256 || total != huffval.len() {
                return Err(
                    LjpegError::Malformed("invalid LJPEG Huffman symbol count".to_owned()).into(),
                );
            }
            for &sym in &huffval {
                if sym > 16 {
                    return Err(LjpegError::Malformed(format!(
                        "invalid LJPEG Huffman symbol category {sym} (> 16)"
                    ))
                    .into());
                }
            }

            let mut mincode = [0i32; 17];
            let mut maxcode = [-1i32; 17];
            let mut valptr = [0usize; 17];
            let mut fast = Box::new([0u64; FAST_SIZE]);

            let mut code = 0u32;
            let mut ptr = 0usize;
            for len in 1..=16usize {
                let count = usize::from(bits[len - 1]);
                if count == 0 {
                    maxcode[len] = -1;
                } else {
                    if code.saturating_add(count as u32) > (1u32 << len) {
                        return Err(LjpegError::Malformed(
                            "overfull LJPEG Huffman code table".to_owned(),
                        )
                        .into());
                    }
                    valptr[len] = ptr;
                    mincode[len] = code as i32;
                    if len <= FAST_BITS {
                        let fill_shift = FAST_BITS - len;
                        let span = 1usize << fill_shift;
                        for (i, &sym) in huffval[ptr..ptr + count].iter().enumerate() {
                            let total_bits = (len as u32) + u32::from(sym);
                            if sym <= 15 && total_bits <= FAST_MAX_TOTAL {
                                let bias = ((-1i32 << sym) + 1) as u32 as u64;
                                let rshift = 63u64 - u64::from(sym);
                                let entry = u64::from(total_bits)
                                    | ((len as u64) << 8)
                                    | (rshift << 16)
                                    | (bias << 32);
                                let start = ((code as usize) + i) << fill_shift;
                                fast[start..start + span].fill(entry);
                            }
                        }
                    }
                    code += count as u32;
                    maxcode[len] = (code - 1) as i32;
                    ptr += count;
                }
                code <<= 1;
            }

            Ok(Self {
                mincode,
                maxcode,
                valptr,
                huffval,
                fast,
            })
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    const fn has_ff_byte_u64(w: u64) -> bool {
        let inv = !w;
        (inv.wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080) != 0
    }

    /// MSB-aligned 64-bit JPEG entropy bit reader.
    ///
    /// Invariant: `bits_left <= 63`, valid bits occupy the top `bits_left` bits of `buf`, and any
    /// lower `64 - bits_left` bits are either zero or the exact speculative leading bits of the
    /// non-`0xFF` byte at `data[pos]` (so subsequent fast refills satisfy `x | x == x`, and
    /// [`Self::refill_slow`] clears them before byte-by-byte stuffing). Refill stops before any
    /// non-stuffed `0xFF` marker (or trailing `0xFF` at EOF) without advancing `pos`.
    struct BitReader<'a> {
        data: &'a [u8],
        pos: usize,
        buf: u64,
        bits_left: u32,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8], pos: usize) -> Self {
            Self {
                data,
                pos,
                buf: 0,
                bits_left: 0,
            }
        }

        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn refill_56(&mut self) {
            debug_assert!(self.bits_left <= 63);
            if let Some(chunk) = self.data.get(self.pos..).and_then(|s| s.first_chunk::<8>()) {
                let raw = u64::from_be_bytes(*chunk);
                if !has_ff_byte_u64(raw) {
                    self.buf |= raw >> self.bits_left;
                    self.pos += ((63 - self.bits_left) >> 3) as usize;
                    self.bits_left |= 56;
                    return;
                }
            }
            self.refill_slow();
        }

        #[cold]
        #[inline(never)]
        fn refill_slow(&mut self) {
            // Clear any speculative low bits before masked or byte-by-byte unstuffing.
            self.buf = if self.bits_left == 0 {
                0
            } else {
                self.buf & (u64::MAX << (64 - self.bits_left))
            };
            if let Some(chunk) = self.data.get(self.pos..).and_then(|s| s.first_chunk::<8>()) {
                let raw = u64::from_be_bytes(*chunk);
                let take = (63 - self.bits_left) >> 3;
                let added = take * 8;
                let used = raw & !(u64::MAX >> added);
                if !has_ff_byte_u64(used) {
                    self.buf |= used >> self.bits_left;
                    self.pos += take as usize;
                    self.bits_left += added;
                    return;
                }
            }
            while self.bits_left < 56 {
                let Some(&b) = self.data.get(self.pos) else {
                    break;
                };
                if b == 0xFF {
                    let Some(&next) = self.data.get(self.pos + 1) else {
                        break;
                    };
                    if next != 0x00 {
                        break;
                    }
                    self.pos += 2;
                } else {
                    self.pos += 1;
                }
                self.buf |= u64::from(b) << (56 - self.bits_left);
                self.bits_left += 8;
            }
        }

        #[cold]
        fn eof_or_marker_error(&self) -> ImgError {
            let Some(&b) = self.data.get(self.pos) else {
                return LjpegError::Malformed("truncated LJPEG entropy stream".to_owned()).into();
            };
            if b == 0xFF {
                let Some(&next) = self.data.get(self.pos + 1) else {
                    return LjpegError::Malformed(
                        "truncated LJPEG 0xFF escape in entropy stream".to_owned(),
                    )
                    .into();
                };
                return LjpegError::Malformed(format!(
                    "unexpected JPEG marker 0xFF{next:02X} inside LJPEG entropy stream"
                ))
                .into();
            }
            LjpegError::Malformed("truncated LJPEG entropy stream".to_owned()).into()
        }

        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn consume_fast_entry(&mut self, entry: u64) -> i32 {
            let shifted = self.buf.wrapping_shl((entry >> 8) as u32);
            self.buf = self.buf.wrapping_shl(entry as u32);
            self.bits_left -= (entry as u32) & 0x3F;
            // Branchless for all `ssss in 0..=15`: when `ssss == 0`, `raw == 0` and `bias == 0`.
            let raw = ((shifted >> 1).wrapping_shr((entry >> 16) as u32)) as i32;
            let neg_mask = !((shifted as i64) >> 63) as i32;
            raw + (neg_mask & ((entry as i64) >> 32) as i32)
        }

        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn decode_diff(&mut self, tbl: &HuffTable) -> ImgResult<i32> {
            if self.bits_left < FAST_MAX_TOTAL {
                self.refill_56();
            }
            let entry = tbl.fast[(self.buf >> (64 - FAST_BITS)) as usize];
            if entry != 0 && self.bits_left >= FAST_MAX_TOTAL {
                return Ok(self.consume_fast_entry(entry));
            }
            self.decode_diff_slow(tbl)
        }

        #[cfg(any(not(target_arch = "wasm32"), test))]
        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn decode_diff_pair(
            &mut self,
            tbl0: &HuffTable,
            tbl1: &HuffTable,
        ) -> ImgResult<(i32, i32)> {
            self.refill_56();
            if self.bits_left >= 2 * FAST_MAX_TOTAL {
                let e0 = tbl0.fast[(self.buf >> (64 - FAST_BITS)) as usize];
                if e0 != 0 {
                    let d0 = self.consume_fast_entry(e0);
                    let e1 = tbl1.fast[(self.buf >> (64 - FAST_BITS)) as usize];
                    if e1 != 0 {
                        return Ok((d0, self.consume_fast_entry(e1)));
                    }
                    return Ok((d0, self.decode_diff_slow(tbl1)?));
                }
            }
            let d0 = self.decode_diff_slow(tbl0)?;
            let d1 = self.decode_diff_slow(tbl1)?;
            Ok((d0, d1))
        }

        #[inline]
        fn read_bit(&mut self) -> ImgResult<u8> {
            if self.bits_left == 0 {
                self.refill_slow();
                if self.bits_left == 0 {
                    return Err(self.eof_or_marker_error());
                }
            }
            let bit = (self.buf >> 63) as u8;
            self.buf <<= 1;
            self.bits_left -= 1;
            Ok(bit)
        }

        #[cold]
        fn decode_diff_slow(&mut self, tbl: &HuffTable) -> ImgResult<i32> {
            let ssss = tbl.decode_with(|| self.read_bit())?;
            if ssss == 0 {
                return Ok(0);
            }
            if ssss == 16 {
                return Ok(32768);
            }
            let count = u32::from(ssss);
            if self.bits_left < count {
                self.refill_slow();
                if self.bits_left < count {
                    return Err(self.eof_or_marker_error());
                }
            }
            let bits_val = (self.buf >> (64 - count)) as u32;
            self.buf <<= count;
            self.bits_left -= count;
            if bits_val < (1u32 << (ssss - 1)) {
                Ok((bits_val as i32) - ((1i32 << ssss) - 1))
            } else {
                Ok(bits_val as i32)
            }
        }

        fn consume_restart(&mut self, rst_idx: u8) -> ImgResult<()> {
            let expected = 0xD0 + (rst_idx & 7);
            // Any whole byte still buffered was non-marker entropy data (or stuffed `0xFF 0x00`),
            // because refill halts before every non-stuffed `0xFF` marker.
            if self.bits_left >= 8 {
                let pad = self.bits_left & 7;
                let b0 = ((self.buf << pad) >> 56) as u8;
                let b1 = if b0 == 0xFF {
                    0x00
                } else if self.bits_left - pad >= 16 {
                    ((self.buf << (pad + 8)) >> 56) as u8
                } else {
                    self.data.get(self.pos).copied().unwrap_or(0)
                };
                return Err(LjpegError::Malformed(format!(
                    "expected LJPEG RST marker 0xFF{expected:02X}, got 0x{b0:02X}{b1:02X}"
                ))
                .into());
            }
            self.bits_left = 0;
            self.buf = 0;
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                if self.pos + 1 < self.data.len() && self.data[self.pos + 1] == 0xFF {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let ff = *self
                .data
                .get(self.pos)
                .ok_or_else(|| LjpegError::Malformed("missing LJPEG RST marker".to_owned()))?;
            let mk = *self
                .data
                .get(self.pos + 1)
                .ok_or_else(|| LjpegError::Malformed("truncated LJPEG RST marker".to_owned()))?;
            if ff != 0xFF || mk != expected {
                return Err(LjpegError::Malformed(format!(
                    "expected LJPEG RST marker 0xFF{expected:02X}, got 0x{ff:02X}{mk:02X}"
                ))
                .into());
            }
            self.pos += 2;
            Ok(())
        }
    }

    /// Parsed ITU-T T.81 SOF3 frame header metadata (for header-only RAW IFD inspection).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct Sof3Header {
        pub(crate) precision: u8,
        pub(crate) width: u32,
        pub(crate) height: u32,
        pub(crate) components: u8,
    }

    /// Inspect an LJPEG-92 prefix up to `SOF3` (`0xFFC3`) without decoding entropy data.
    pub(crate) fn peek_sof3(src: &[u8]) -> ImgResult<Sof3Header> {
        let mut cur = SafeCursor::new(src);
        let soi = cur.read_array::<2>()?;
        if soi != [0xFF, 0xD8] {
            return Err(ImgError::malformed(
                "LJPEG stream missing SOI (0xFFD8)",
                Some(0),
            ));
        }
        loop {
            let mut b = cur.read_u8()?;
            while b != 0xFF {
                b = cur.read_u8()?;
            }
            let mut marker = cur.read_u8()?;
            while marker == 0xFF {
                marker = cur.read_u8()?;
            }
            if marker == 0xD9 || marker == 0xDA {
                return Err(ImgError::malformed(
                    "LJPEG stream missing SOF3 marker before SOS/EOI",
                    Some(cur.stream_offset()),
                ));
            }
            if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8
            {
                continue;
            }
            let seg_len = cur.read_u16_be()?;
            if seg_len < 2 {
                return Err(ImgError::malformed(
                    "invalid JPEG segment length < 2",
                    Some(cur.stream_offset()),
                ));
            }
            let mut seg = cur.sub_cursor(usize::from(seg_len - 2))?;
            if marker == 0xC3 {
                let precision = seg.read_u8()?;
                if !(8..=16).contains(&precision) {
                    return Err(ImgError::malformed_bounds(
                        "LJPEG SOF3 precision must be in 8..=16",
                        None,
                        16,
                        u64::from(precision),
                    ));
                }
                let height = u32::from(seg.read_u16_be()?);
                let width = u32::from(seg.read_u16_be()?);
                let nf = seg.read_u8()?;
                if !matches!(nf, 1 | 2 | 4) {
                    return Err(ImgError::unsupported(
                        format!("LJPEG SOF3 supports 1, 2, or 4 components, got {nf}"),
                        None,
                    ));
                }
                if seg.remaining() != usize::from(nf) * 3 {
                    return Err(ImgError::malformed(
                        "LJPEG SOF3 component length mismatch",
                        None,
                    ));
                }
                for _ in 0..nf {
                    let _cid = seg.read_u8()?;
                    let hv = seg.read_u8()?;
                    let _qt = seg.read_u8()?;
                    if (hv >> 4) != 1 || (hv & 0x0F) != 1 {
                        return Err(ImgError::unsupported(
                            "LJPEG SOF3 subsampling other than 1x1 is unsupported",
                            None,
                        ));
                    }
                }
                return Ok(Sof3Header {
                    precision,
                    width,
                    height,
                    components: nf,
                });
            }
        }
    }

    /// Parse the first ITU-T T.81 lossless (`Tc == 0`) `DHT` (`0xFFC4`) table from a
    /// TIFF `JPEGTables` (tag 347) abbreviated JPEG stream.
    pub(crate) fn parse_first_dht(src: &[u8]) -> ImgResult<HuffTable> {
        let mut cur = SafeCursor::new(src);
        while !cur.is_empty() {
            let b = cur.read_u8()?;
            if b != 0xFF {
                continue;
            }
            let mut marker = cur.read_u8()?;
            while marker == 0xFF {
                marker = cur.read_u8()?;
            }
            if marker == 0xD9 {
                break;
            }
            if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8
            {
                continue;
            }
            let seg_len = cur.read_u16_be()?;
            if seg_len < 2 {
                return Err(ImgError::malformed(
                    "invalid JPEGTables segment length < 2",
                    Some(cur.stream_offset()),
                ));
            }
            let mut seg = cur.sub_cursor(usize::from(seg_len - 2))?;
            if marker == 0xC4 {
                let info = seg.read_u8()?;
                let tc = info >> 4;
                let th = info & 0x0F;
                if tc != 0 || th > 3 {
                    return Err(ImgError::malformed(
                        format!("invalid JPEGTables DHT class/id tc={tc} th={th}"),
                        None,
                    ));
                }
                let bits = seg.read_array::<16>()?;
                let count: usize = bits.iter().map(|&v| usize::from(v)).sum();
                if count > 256 {
                    return Err(ImgError::malformed(
                        "JPEGTables DHT symbol count > 256",
                        None,
                    ));
                }
                let vals = seg.read_bytes(count)?.to_vec();
                return HuffTable::build(&bits, vals);
            }
        }
        Err(ImgError::malformed(
            "JPEGTables tag does not contain a DHT (0xFFC4) segment",
            None,
        ))
    }

    struct ParsedLjpegScan {
        tables: [Option<HuffTable>; 4],
        sof_precision: u8,
        sof_w: usize,
        sof_h: usize,
        ns: usize,
        scan_tbls: Vec<usize>,
        scan_comp_order: Vec<usize>,
        ss: u8,
        pt: u8,
        restart_interval: u16,
        entropy_pos: usize,
        expected_total: usize,
    }

    fn parse_ljpeg_scan(
        src: &[u8],
        expected_w: usize,
        expected_h: usize,
    ) -> ImgResult<ParsedLjpegScan> {
        let mut cur = SafeCursor::new(src);
        let soi = cur.read_array::<2>()?;
        if soi != [0xFF, 0xD8] {
            return Err(ImgError::malformed(
                "LJPEG stream missing SOI (0xFFD8)",
                Some(0),
            ));
        }

        let mut tables: [Option<HuffTable>; 4] = [None, None, None, None];
        let mut sof_precision = 0u8;
        let mut sof_w = 0usize;
        let mut sof_h = 0usize;
        let mut sof_comps: Vec<(u8, u8, u8)> = Vec::new();
        let mut saw_sof3 = false;
        let mut restart_interval = 0u16;

        loop {
            let mut b = cur.read_u8()?;
            while b != 0xFF {
                b = cur.read_u8()?;
            }
            let mut marker = cur.read_u8()?;
            while marker == 0xFF {
                marker = cur.read_u8()?;
            }
            if marker == 0xD9 {
                return Err(ImgError::malformed(
                    "LJPEG stream hit EOI before SOS",
                    Some(cur.stream_offset()),
                ));
            }
            if marker == 0x00 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8
            {
                continue;
            }
            let seg_len = cur.read_u16_be()?;
            if seg_len < 2 {
                return Err(ImgError::malformed(
                    "invalid JPEG segment length < 2",
                    Some(cur.stream_offset()),
                ));
            }
            let mut seg = cur.sub_cursor(usize::from(seg_len - 2))?;

            match marker {
                0xC4 => {
                    while !seg.is_empty() {
                        let info = seg.read_u8()?;
                        let tc = info >> 4;
                        let th = info & 0x0F;
                        // ITU-T.81 Table B.5: lossless JPEG Huffman tables require Tc == 0.
                        if tc != 0 || th > 3 {
                            return Err(ImgError::malformed(
                                format!("invalid LJPEG DHT class/id tc={tc} th={th}"),
                                None,
                            ));
                        }
                        let bits = seg.read_array::<16>()?;
                        let count: usize = bits.iter().map(|&v| usize::from(v)).sum();
                        if count > 256 {
                            return Err(ImgError::malformed("LJPEG DHT symbol count > 256", None));
                        }
                        let vals = seg.read_bytes(count)?.to_vec();
                        tables[usize::from(th)] = Some(HuffTable::build(&bits, vals)?);
                    }
                }
                0xC3 => {
                    if saw_sof3 {
                        return Err(ImgError::malformed("duplicate SOF3 header in LJPEG", None));
                    }
                    sof_precision = seg.read_u8()?;
                    if !(8..=16).contains(&sof_precision) {
                        return Err(ImgError::malformed_bounds(
                            "LJPEG SOF3 precision must be in 8..=16",
                            None,
                            16,
                            u64::from(sof_precision),
                        ));
                    }
                    sof_h = usize::from(seg.read_u16_be()?);
                    sof_w = usize::from(seg.read_u16_be()?);
                    let nf = seg.read_u8()?;
                    if !matches!(nf, 1 | 2 | 4) {
                        return Err(ImgError::unsupported(
                            format!("LJPEG SOF3 supports 1, 2, or 4 components, got {nf}"),
                            None,
                        ));
                    }
                    if seg.remaining() != usize::from(nf) * 3 {
                        return Err(ImgError::malformed(
                            "LJPEG SOF3 component length mismatch",
                            None,
                        ));
                    }
                    for _ in 0..nf {
                        let cid = seg.read_u8()?;
                        let hv = seg.read_u8()?;
                        let _qt = seg.read_u8()?;
                        let hs = hv >> 4;
                        let vs = hv & 0x0F;
                        if hs != 1 || vs != 1 {
                            return Err(ImgError::unsupported(
                                "LJPEG SOF3 subsampling other than 1x1 is unsupported",
                                None,
                            ));
                        }
                        sof_comps.push((cid, hs, vs));
                    }
                    saw_sof3 = true;
                }
                0xDD => {
                    if seg.remaining() != 2 {
                        return Err(ImgError::malformed(
                            "invalid LJPEG DRI segment length",
                            None,
                        ));
                    }
                    restart_interval = seg.read_u16_be()?;
                }
                0xDA => {
                    if !saw_sof3 {
                        return Err(ImgError::malformed("LJPEG SOS appeared before SOF3", None));
                    }
                    let ns = usize::from(seg.read_u8()?);
                    if ns != sof_comps.len() || seg.remaining() != ns * 2 + 3 {
                        return Err(ImgError::malformed(
                            "LJPEG SOS component count mismatch",
                            None,
                        ));
                    }
                    let mut scan_tbls = Vec::with_capacity(ns);
                    let mut scan_comp_order = Vec::with_capacity(ns);
                    let mut seen_cids = Vec::with_capacity(ns);
                    for _ in 0..ns {
                        let cs = seg.read_u8()?;
                        let Some(sof_idx) = sof_comps.iter().position(|&(cid, _, _)| cid == cs)
                        else {
                            return Err(ImgError::malformed(
                                format!("LJPEG SOS references unknown component id {cs}"),
                                None,
                            ));
                        };
                        if seen_cids.contains(&cs) {
                            return Err(ImgError::malformed(
                                format!("LJPEG SOS duplicate component id {cs}"),
                                None,
                            ));
                        }
                        seen_cids.push(cs);
                        let td_ta = seg.read_u8()?;
                        let td = td_ta >> 4;
                        if td > 3 {
                            return Err(ImgError::malformed("LJPEG SOS table selector > 3", None));
                        }
                        scan_tbls.push(usize::from(td));
                        scan_comp_order.push(sof_idx);
                    }
                    let ss = seg.read_u8()?;
                    let _se = seg.read_u8()?;
                    let ah_al = seg.read_u8()?;
                    let pt = ah_al & 0x0F;
                    if !(1..=7).contains(&ss) {
                        return Err(ImgError::malformed_bounds(
                            "LJPEG predictor Ss must be in 1..=7",
                            None,
                            7,
                            u64::from(ss),
                        ));
                    }
                    if pt >= sof_precision {
                        return Err(ImgError::malformed_bounds(
                            "LJPEG point transform Pt >= precision",
                            None,
                            u64::from(sof_precision - 1),
                            u64::from(pt),
                        ));
                    }
                    let total_decoded = sof_w
                        .checked_mul(sof_h)
                        .and_then(|v| v.checked_mul(ns))
                        .ok_or_else(|| ImgError::overflow("ljpeg_total_samples", None, None))?;
                    let expected_total = expected_w
                        .checked_mul(expected_h)
                        .ok_or_else(|| ImgError::overflow("ljpeg_expected_samples", None, None))?;
                    if total_decoded != expected_total {
                        return Err(ImgError::malformed_bounds(
                            "LJPEG decoded sample count does not match DNG chunk geometry",
                            None,
                            expected_total as u64,
                            total_decoded as u64,
                        ));
                    }

                    return Ok(ParsedLjpegScan {
                        tables,
                        sof_precision,
                        sof_w,
                        sof_h,
                        ns,
                        scan_tbls,
                        scan_comp_order,
                        ss,
                        pt,
                        restart_interval,
                        entropy_pos: cur.pos(),
                        expected_total,
                    });
                }
                _ => {
                    // Skip APPn / COM / unknown metadata markers safely.
                }
            }
        }
    }

    trait LjpegRowSink {
        fn begin_row(&mut self, y: usize, row_len: usize) -> &mut [u16];
        fn end_row(&mut self, row_len: usize) -> ImgResult<()>;
    }

    struct SliceRowSink<'a>(&'a mut [u16]);

    impl LjpegRowSink for SliceRowSink<'_> {
        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn begin_row(&mut self, y: usize, row_len: usize) -> &mut [u16] {
            &mut self.0[y * row_len..(y + 1) * row_len]
        }

        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn end_row(&mut self, _row_len: usize) -> ImgResult<()> {
            Ok(())
        }
    }

    struct StreamRowSink<'a, F> {
        buf: &'a mut [u16],
        on_row: F,
    }

    impl<F: FnMut(&[u16]) -> ImgResult<()>> LjpegRowSink for StreamRowSink<'_, F> {
        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn begin_row(&mut self, _y: usize, row_len: usize) -> &mut [u16] {
            &mut self.buf[..row_len]
        }

        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn end_row(&mut self, row_len: usize) -> ImgResult<()> {
            (self.on_row)(&self.buf[..row_len])
        }
    }

    pub(crate) fn decode_ljpeg(
        src: &[u8],
        expected_w: usize,
        expected_h: usize,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u16>> {
        let scan = parse_ljpeg_scan(src, expected_w, expected_h)?;
        let out_bytes = u64::try_from(scan.expected_total)
            .ok()
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| ImgError::overflow("ljpeg_out_bytes", None, None))?;
        let row_scratch_bytes = u64::try_from(scan.sof_w)
            .ok()
            .and_then(|w| w.checked_mul(scan.ns as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| ImgError::overflow("ljpeg_row_scratch", None, None))?;
        budget.check_alloc_bytes(
            (src.len() as u64)
                .saturating_add(out_bytes)
                .saturating_add(row_scratch_bytes),
        )?;
        let mut out = try_alloc_vec_filled(scan.expected_total, 0u16, budget)?;
        decode_ljpeg_scan(src, &scan, u16::MAX, budget, &mut SliceRowSink(&mut out))?;
        Ok(out)
    }

    pub(crate) fn decode_ljpeg_into(
        src: &[u8],
        expected_w: usize,
        expected_h: usize,
        sample_mask: u16,
        dst: &mut [u16],
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        let scan = parse_ljpeg_scan(src, expected_w, expected_h)?;
        debug_assert_eq!(dst.len(), scan.expected_total);
        let row_scratch_bytes = u64::try_from(scan.sof_w)
            .ok()
            .and_then(|w| w.checked_mul(scan.ns as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| ImgError::overflow("ljpeg_row_scratch", None, None))?;
        budget.check_alloc_bytes((src.len() as u64).saturating_add(row_scratch_bytes))?;
        decode_ljpeg_scan(src, &scan, sample_mask, budget, &mut SliceRowSink(dst))
    }

    pub(crate) fn decode_ljpeg_stream_rows<F>(
        src: &[u8],
        expected_w: usize,
        expected_h: usize,
        sample_mask: u16,
        scratch_budget: &ResourceBudget,
        on_row: F,
    ) -> ImgResult<()>
    where
        F: FnMut(&[u16]) -> ImgResult<()>,
    {
        let scan = parse_ljpeg_scan(src, expected_w, expected_h)?;
        let row_len = scan.sof_w * scan.ns;
        let scratch_bytes = u64::try_from(row_len)
            .ok()
            .and_then(|v| v.checked_mul(6))
            .ok_or_else(|| ImgError::overflow("ljpeg_row_scratch", None, None))?;
        scratch_budget.check_alloc_bytes(scratch_bytes)?;
        let mut row_buf = try_alloc_vec_filled(row_len, 0u16, scratch_budget)?;
        let mut sink = StreamRowSink {
            buf: &mut row_buf,
            on_row,
        };
        decode_ljpeg_scan(src, &scan, sample_mask, scratch_budget, &mut sink)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline(always)]
    fn predict_const<const SS: u8>(ra: i32, rb: i32, rc: i32) -> i32 {
        match SS {
            1 => ra,
            2 => rb,
            3 => rc,
            4 => ra + rb - rc,
            5 => ra + ((rb - rc) >> 1),
            6 => rb + ((ra - rc) >> 1),
            7 => (ra + rb) >> 1,
            _ => ra,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn decode_ns1_no_rst<const SS: u8, S: LjpegRowSink>(
        reader: &mut BitReader<'_>,
        tbl: &HuffTable,
        scan: &ParsedLjpegScan,
        init_pred: i32,
        out_mask: u16,
        rows: (&mut [u16], &mut [u16]),
        sink: &mut S,
    ) -> ImgResult<()> {
        let w = scan.sof_w;
        let h = scan.sof_h;
        let pt = scan.pt;
        let (mut prev, mut cur) = rows;

        // Row 0: x == 0 uses init_pred, x >= 1 uses left neighbor (predictor 1).
        {
            let out_row = sink.begin_row(0, w);
            let mut ra = (init_pred + reader.decode_diff(tbl)?) & 0xFFFF;
            cur[0] = ra as u16;
            out_row[0] = ((ra as u16) << pt) & out_mask;
            let (cur_pairs, cur_tail) = cur[1..].as_chunks_mut::<2>();
            let (out_pairs, out_tail) = out_row[1..].as_chunks_mut::<2>();
            for (cp, op) in cur_pairs.iter_mut().zip(out_pairs.iter_mut()) {
                let (d0, d1) = reader.decode_diff_pair(tbl, tbl)?;
                let v0 = (ra + d0) & 0xFFFF;
                let v1 = (v0 + d1) & 0xFFFF;
                ra = v1;
                *cp = [v0 as u16, v1 as u16];
                *op = [
                    ((v0 as u16) << pt) & out_mask,
                    ((v1 as u16) << pt) & out_mask,
                ];
            }
            if let (Some(ct), Some(ot)) = (cur_tail.first_mut(), out_tail.first_mut()) {
                let v = (ra + reader.decode_diff(tbl)?) & 0xFFFF;
                *ct = v as u16;
                *ot = ((v as u16) << pt) & out_mask;
            }
            sink.end_row(w)?;
            std::mem::swap(&mut prev, &mut cur);
        }

        // Rows 1..h: x == 0 uses prev[0], interior runs branch-free in 2-pixel pairs.
        for y in 1..h {
            let out_row = sink.begin_row(y, w);
            let mut rc = i32::from(prev[0]);
            let mut ra = (rc + reader.decode_diff(tbl)?) & 0xFFFF;
            cur[0] = ra as u16;
            out_row[0] = ((ra as u16) << pt) & out_mask;
            let (prev_pairs, prev_tail) = prev[1..].as_chunks::<2>();
            let (cur_pairs, cur_tail) = cur[1..].as_chunks_mut::<2>();
            let (out_pairs, out_tail) = out_row[1..].as_chunks_mut::<2>();
            let n_pairs = prev_pairs.len().min(cur_pairs.len()).min(out_pairs.len());
            let mut i = 0usize;
            let fast = &*tbl.fast;
            let data = reader.data;
            let mut buf = reader.buf;
            let mut bl = reader.bits_left;
            let mut pos = reader.pos;
            // Lookup-before-refill fast loop: after two fast entries (`<= 23` bits each),
            // `bl & 63 >= 10 == FAST_BITS`, so the next lookup overlaps the 8-byte refill.
            while i < n_pairs {
                if (bl & 63) >= FAST_BITS as u32 {
                    let mut e0 = fast[(buf >> (64 - FAST_BITS)) as usize];
                    while i < n_pairs {
                        let Some(chunk) = data.get(pos..).and_then(|s| s.first_chunk::<8>()) else {
                            break;
                        };
                        let raw = u64::from_be_bytes(*chunk);
                        if has_ff_byte_u64(raw) {
                            break;
                        }
                        buf |= raw.wrapping_shr(bl);
                        pos += (((!bl) >> 3) & 7) as usize;
                        bl |= 56;
                        if e0 == 0 {
                            break;
                        }
                        let s0 = buf.wrapping_shl((e0 >> 8) as u32);
                        let buf1 = buf.wrapping_shl(e0 as u32);
                        let e1 = fast[(buf1 >> (64 - FAST_BITS)) as usize];
                        if e1 == 0 {
                            break;
                        }
                        let s1 = buf1.wrapping_shl((e1 >> 8) as u32);
                        buf = buf1.wrapping_shl(e1 as u32);
                        bl = bl.wrapping_sub(e0 as u32).wrapping_sub(e1 as u32);
                        let next_e0 = fast[(buf >> (64 - FAST_BITS)) as usize];

                        let raw0 = ((s0 >> 1).wrapping_shr((e0 >> 16) as u32)) as i32;
                        let d0 = raw0 + (!((s0 as i64) >> 63) as i32 & ((e0 as i64) >> 32) as i32);
                        let raw1 = ((s1 >> 1).wrapping_shr((e1 >> 16) as u32)) as i32;
                        let d1 = raw1 + (!((s1 as i64) >> 63) as i32 & ((e1 as i64) >> 32) as i32);
                        e0 = next_e0;

                        let pp = prev_pairs[i];
                        let rb0 = i32::from(pp[0]);
                        let v0 = (predict_const::<SS>(ra, rb0, rc) + d0) & 0xFFFF;
                        let rb1 = i32::from(pp[1]);
                        let v1 = (predict_const::<SS>(v0, rb1, rb0) + d1) & 0xFFFF;
                        ra = v1;
                        rc = rb1;
                        cur_pairs[i] = [v0 as u16, v1 as u16];
                        out_pairs[i] = [
                            ((v0 as u16) << pt) & out_mask,
                            ((v1 as u16) << pt) & out_mask,
                        ];
                        i += 1;
                    }
                    if i >= n_pairs {
                        break;
                    }
                }
                reader.buf = buf;
                reader.bits_left = bl & 63;
                reader.pos = pos;
                let (d0, d1) = reader.decode_diff_pair(tbl, tbl)?;
                buf = reader.buf;
                bl = reader.bits_left;
                pos = reader.pos;
                let pp = prev_pairs[i];
                let rb0 = i32::from(pp[0]);
                let v0 = (predict_const::<SS>(ra, rb0, rc) + d0) & 0xFFFF;
                let rb1 = i32::from(pp[1]);
                let v1 = (predict_const::<SS>(v0, rb1, rb0) + d1) & 0xFFFF;
                ra = v1;
                rc = rb1;
                cur_pairs[i] = [v0 as u16, v1 as u16];
                out_pairs[i] = [
                    ((v0 as u16) << pt) & out_mask,
                    ((v1 as u16) << pt) & out_mask,
                ];
                i += 1;
            }
            reader.buf = buf;
            reader.bits_left = bl & 63;
            reader.pos = pos;
            if let (Some(&pt_v), Some(ct), Some(ot)) = (
                prev_tail.first(),
                cur_tail.first_mut(),
                out_tail.first_mut(),
            ) {
                let rb = i32::from(pt_v);
                let v = (predict_const::<SS>(ra, rb, rc) + reader.decode_diff(tbl)?) & 0xFFFF;
                *ct = v as u16;
                *ot = ((v as u16) << pt) & out_mask;
            }
            sink.end_row(w)?;
            std::mem::swap(&mut prev, &mut cur);
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn decode_ns2_no_rst<const SS: u8, S: LjpegRowSink>(
        reader: &mut BitReader<'_>,
        tbls: (&HuffTable, &HuffTable),
        scan: &ParsedLjpegScan,
        init_pred: i32,
        out_mask: u16,
        rows: (&mut [u16], &mut [u16]),
        sink: &mut S,
    ) -> ImgResult<()> {
        let w = scan.sof_w;
        let h = scan.sof_h;
        let row_len = w * 2;
        let pt = scan.pt;
        let (t0, t1) = tbls;
        let (mut prev, mut cur) = rows;

        {
            let out_row = sink.begin_row(0, row_len);
            let (cur2, _) = cur.as_chunks_mut::<2>();
            let (out2, _) = out_row.as_chunks_mut::<2>();
            let (d0, d1) = reader.decode_diff_pair(t0, t1)?;
            let mut ra0 = (init_pred + d0) & 0xFFFF;
            let mut ra1 = (init_pred + d1) & 0xFFFF;
            cur2[0] = [ra0 as u16, ra1 as u16];
            out2[0] = [
                ((ra0 as u16) << pt) & out_mask,
                ((ra1 as u16) << pt) & out_mask,
            ];
            for (cp, op) in cur2[1..].iter_mut().zip(out2[1..].iter_mut()) {
                let (d0, d1) = reader.decode_diff_pair(t0, t1)?;
                ra0 = (ra0 + d0) & 0xFFFF;
                ra1 = (ra1 + d1) & 0xFFFF;
                *cp = [ra0 as u16, ra1 as u16];
                *op = [
                    ((ra0 as u16) << pt) & out_mask,
                    ((ra1 as u16) << pt) & out_mask,
                ];
            }
            sink.end_row(row_len)?;
            std::mem::swap(&mut prev, &mut cur);
        }

        for y in 1..h {
            let out_row = sink.begin_row(y, row_len);
            let (prev2, _) = prev.as_chunks::<2>();
            let (cur2, _) = cur.as_chunks_mut::<2>();
            let (out2, _) = out_row.as_chunks_mut::<2>();
            let mut rc0 = i32::from(prev2[0][0]);
            let mut rc1 = i32::from(prev2[0][1]);
            let (d0, d1) = reader.decode_diff_pair(t0, t1)?;
            let mut ra0 = (rc0 + d0) & 0xFFFF;
            let mut ra1 = (rc1 + d1) & 0xFFFF;
            cur2[0] = [ra0 as u16, ra1 as u16];
            out2[0] = [
                ((ra0 as u16) << pt) & out_mask,
                ((ra1 as u16) << pt) & out_mask,
            ];
            for ((pp, cp), op) in prev2[1..]
                .iter()
                .zip(cur2[1..].iter_mut())
                .zip(out2[1..].iter_mut())
            {
                let (d0, d1) = reader.decode_diff_pair(t0, t1)?;
                let rb0 = i32::from(pp[0]);
                let rb1 = i32::from(pp[1]);
                ra0 = (predict_const::<SS>(ra0, rb0, rc0) + d0) & 0xFFFF;
                ra1 = (predict_const::<SS>(ra1, rb1, rc1) + d1) & 0xFFFF;
                rc0 = rb0;
                rc1 = rb1;
                *cp = [ra0 as u16, ra1 as u16];
                *op = [
                    ((ra0 as u16) << pt) & out_mask,
                    ((ra1 as u16) << pt) & out_mask,
                ];
            }
            sink.end_row(row_len)?;
            std::mem::swap(&mut prev, &mut cur);
        }
        Ok(())
    }

    fn decode_ljpeg_scan<S: LjpegRowSink>(
        src: &[u8],
        scan: &ParsedLjpegScan,
        sample_mask: u16,
        budget: &ResourceBudget,
        sink: &mut S,
    ) -> ImgResult<()> {
        let sof_w = scan.sof_w;
        let sof_h = scan.sof_h;
        let ns = scan.ns;
        let pt = scan.pt;
        if sof_w == 0 || sof_h == 0 {
            return Ok(());
        }

        let mut scan_tbl_refs: Vec<&HuffTable> = Vec::with_capacity(ns);
        for &td in &scan.scan_tbls {
            let tbl = scan.tables[td].as_ref().ok_or_else(|| {
                ImgError::malformed(
                    format!("LJPEG scan references undefined Huffman table {td}"),
                    None,
                )
            })?;
            scan_tbl_refs.push(tbl);
        }

        let mut reader = BitReader::new(src, scan.entropy_pos);
        let eff_bits = scan.sof_precision - pt;
        let init_pred = if eff_bits > 0 {
            1i32 << (eff_bits - 1)
        } else {
            0
        };
        let out_mask = (((1u32 << scan.sof_precision) - 1) as u16) & sample_mask;
        let row_len = sof_w * ns;
        let mut prev = try_alloc_vec_filled(row_len, 0u16, budget)?;
        let mut cur = try_alloc_vec_filled(row_len, 0u16, budget)?;

        #[cfg(not(target_arch = "wasm32"))]
        if scan.restart_interval == 0 && ns == 1 {
            let t = scan_tbl_refs[0];
            let r = (prev.as_mut_slice(), cur.as_mut_slice());
            return match scan.ss {
                1 => decode_ns1_no_rst::<1, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
                2 => decode_ns1_no_rst::<2, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
                3 => decode_ns1_no_rst::<3, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
                4 => decode_ns1_no_rst::<4, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
                5 => decode_ns1_no_rst::<5, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
                6 => decode_ns1_no_rst::<6, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
                _ => decode_ns1_no_rst::<7, S>(&mut reader, t, scan, init_pred, out_mask, r, sink),
            };
        }

        #[cfg(not(target_arch = "wasm32"))]
        if scan.restart_interval == 0 && ns == 2 && scan.scan_comp_order == [0, 1] {
            let ts = (scan_tbl_refs[0], scan_tbl_refs[1]);
            let r = (prev.as_mut_slice(), cur.as_mut_slice());
            return match scan.ss {
                1 => decode_ns2_no_rst::<1, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
                2 => decode_ns2_no_rst::<2, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
                3 => decode_ns2_no_rst::<3, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
                4 => decode_ns2_no_rst::<4, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
                5 => decode_ns2_no_rst::<5, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
                6 => decode_ns2_no_rst::<6, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
                _ => decode_ns2_no_rst::<7, S>(&mut reader, ts, scan, init_pred, out_mask, r, sink),
            };
        }

        let restart_interval = usize::from(scan.restart_interval);
        let mut mcu_idx = 0usize;
        let mut rst_idx = 0u8;
        let mut restart_row_start = true;
        let mut line_start_after_restart = 0usize;

        for y in 0..sof_h {
            let out_row = sink.begin_row(y, row_len);
            for x in 0..sof_w {
                if restart_interval > 0 && mcu_idx > 0 && mcu_idx.is_multiple_of(restart_interval) {
                    reader.consume_restart(rst_idx)?;
                    rst_idx = rst_idx.wrapping_add(1);
                    restart_row_start = true;
                    line_start_after_restart = y;
                }

                let base = x * ns;
                for (&tbl, &c) in scan_tbl_refs.iter().zip(&scan.scan_comp_order) {
                    let diff = reader.decode_diff(tbl)?;
                    let pred = if restart_row_start {
                        init_pred
                    } else if x == 0 {
                        i32::from(prev[c])
                    } else if y == line_start_after_restart {
                        i32::from(cur[base - ns + c])
                    } else {
                        let ra = i32::from(cur[base - ns + c]);
                        let rb = i32::from(prev[base + c]);
                        let rc = i32::from(prev[base - ns + c]);
                        predict(scan.ss, ra, rb, rc)
                    };
                    let val = ((pred + diff) & 0xFFFF) as u16;
                    cur[base + c] = val;
                    out_row[base + c] = (val << pt) & out_mask;
                }
                restart_row_start = false;
                mcu_idx += 1;
            }
            sink.end_row(row_len)?;
            std::mem::swap(&mut prev, &mut cur);
        }

        Ok(())
    }

    #[inline]
    fn predict(ss: u8, ra: i32, rb: i32, rc: i32) -> i32 {
        match ss {
            1 => ra,
            2 => rb,
            3 => rc,
            4 => ra + rb - rc,
            5 => ra + ((rb - rc) >> 1),
            6 => rb + ((ra - rc) >> 1),
            7 => (ra + rb) >> 1,
            _ => ra,
        }
    }

    pub(crate) struct LjpegEncodeParams {
        pub w: usize,
        pub h: usize,
        pub precision: u8,
        pub predictor: u8,
        pub two_component: bool,
        pub point_transform: u8,
        pub restart_interval: u16,
    }

    pub(crate) fn encode_ljpeg(samples: &[u16], params: LjpegEncodeParams) -> ImgResult<Vec<u8>> {
        let LjpegEncodeParams {
            w,
            h,
            precision,
            predictor,
            two_component,
            point_transform,
            restart_interval,
        } = params;
        if !(8..=16).contains(&precision) {
            return Err(ImgError::malformed_bounds(
                "LJPEG precision must be in 8..=16",
                None,
                16,
                u64::from(precision),
            ));
        }
        if !(1..=7).contains(&predictor) {
            return Err(ImgError::malformed_bounds(
                "LJPEG predictor must be in 1..=7",
                None,
                7,
                u64::from(predictor),
            ));
        }
        if point_transform >= precision {
            return Err(ImgError::malformed_bounds(
                "LJPEG point transform must be < precision",
                None,
                u64::from(precision - 1),
                u64::from(point_transform),
            ));
        }

        let ns = if two_component && w.is_multiple_of(2) && w >= 2 {
            2usize
        } else {
            1usize
        };
        let sof_w = w / ns;
        let sof_h = h;
        let eff_bits = precision - point_transform;
        let init_pred = 1i32 << (eff_bits - 1);

        // Compute residuals across all MCUs in order so we can build an optimal Huffman table.
        let mut comp_planes = vec![vec![0i32; sof_w * sof_h]; ns];
        for y in 0..sof_h {
            for x in 0..sof_w {
                for c in 0..ns {
                    let s = samples[y * w + x * ns + c] >> point_transform;
                    comp_planes[c][y * sof_w + x] = i32::from(s);
                }
            }
        }

        let mut freqs = [0u64; 17];
        let mut residuals: Vec<(u8, u32)> = Vec::with_capacity(sof_w * sof_h * ns);
        let mut mcu_idx = 0usize;
        let mut restart_row_start = true;
        let mut line_start_after_restart = 0usize;

        for y in 0..sof_h {
            for x in 0..sof_w {
                if restart_interval > 0
                    && mcu_idx > 0
                    && mcu_idx.is_multiple_of(usize::from(restart_interval))
                {
                    restart_row_start = true;
                    line_start_after_restart = y;
                }
                for plane in &comp_planes {
                    let cur_v = plane[y * sof_w + x];
                    let pred = if restart_row_start {
                        init_pred
                    } else if x == 0 {
                        plane[(y - 1) * sof_w]
                    } else if y == line_start_after_restart {
                        plane[y * sof_w + (x - 1)]
                    } else {
                        let ra = plane[y * sof_w + (x - 1)];
                        let rb = plane[(y - 1) * sof_w + x];
                        let rc = plane[(y - 1) * sof_w + (x - 1)];
                        predict(predictor, ra, rb, rc)
                    };
                    let diff = ((cur_v - pred) as i16) as i32;
                    let (ssss, extra) = encode_diff(diff);
                    freqs[usize::from(ssss)] += 1;
                    residuals.push((ssss, extra));
                }
                restart_row_start = false;
                mcu_idx += 1;
            }
        }

        let (bits, huffval, codes) = build_canonical_huffman(&freqs);

        let mut out = Vec::new();
        // SOI
        out.extend_from_slice(&[0xFF, 0xD8]);
        // DHT
        out.extend_from_slice(&[0xFF, 0xC4]);
        let dht_len = 2 + 1 + 16 + huffval.len();
        out.extend_from_slice(&(dht_len as u16).to_be_bytes());
        out.push(0x00); // tc=0, th=0
        out.extend_from_slice(&bits);
        out.extend_from_slice(&huffval);

        // DRI if enabled
        if restart_interval > 0 {
            out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
            out.extend_from_slice(&restart_interval.to_be_bytes());
        }

        // SOF3
        let sof_h_u16 = u16::try_from(sof_h).map_err(|_| {
            ImgError::overflow(
                "ljpeg_sof_height_u16",
                Some(sof_h as u64),
                Some(u64::from(u16::MAX)),
            )
        })?;
        let sof_w_u16 = u16::try_from(sof_w).map_err(|_| {
            ImgError::overflow(
                "ljpeg_sof_width_u16",
                Some(sof_w as u64),
                Some(u64::from(u16::MAX)),
            )
        })?;
        out.extend_from_slice(&[0xFF, 0xC3]);
        let sof_len = 8 + 3 * ns;
        out.extend_from_slice(&(sof_len as u16).to_be_bytes());
        out.push(precision);
        out.extend_from_slice(&sof_h_u16.to_be_bytes());
        out.extend_from_slice(&sof_w_u16.to_be_bytes());
        out.push(ns as u8);
        for c in 0..ns {
            out.push((c + 1) as u8);
            out.push(0x11); // H=1, V=1
            out.push(0);
        }

        // SOS
        out.extend_from_slice(&[0xFF, 0xDA]);
        let sos_len = 6 + 2 * ns;
        out.extend_from_slice(&(sos_len as u16).to_be_bytes());
        out.push(ns as u8);
        for c in 0..ns {
            out.push((c + 1) as u8);
            out.push(0x00); // Td=0, Ta=0
        }
        out.push(predictor);
        out.push(0);
        out.push(point_transform & 0x0F);

        struct JpegBitWriter {
            buf: u32,
            bits: u8,
        }
        impl JpegBitWriter {
            fn write(&mut self, val: u32, len: u8, dst: &mut Vec<u8>) {
                if len == 0 {
                    return;
                }
                self.buf = (self.buf << len) | (val & ((1u32 << len) - 1));
                self.bits += len;
                while self.bits >= 8 {
                    self.bits -= 8;
                    let byte = ((self.buf >> self.bits) & 0xFF) as u8;
                    dst.push(byte);
                    if byte == 0xFF {
                        dst.push(0x00);
                    }
                    self.buf &= (1u32 << self.bits) - 1;
                }
            }
            fn flush_ones(&mut self, dst: &mut Vec<u8>) {
                if self.bits > 0 {
                    let pad = 8 - self.bits;
                    self.write((1u32 << pad) - 1, pad, dst);
                }
            }
        }

        // Bitstream
        let mut bw = JpegBitWriter { buf: 0, bits: 0 };

        let mut rst_idx = 0u8;
        let total_mcus = sof_w * sof_h;
        for mcu in 0..total_mcus {
            if restart_interval > 0 && mcu > 0 && mcu % usize::from(restart_interval) == 0 {
                bw.flush_ones(&mut out);
                out.push(0xFF);
                out.push(0xD0 + (rst_idx & 7));
                rst_idx = rst_idx.wrapping_add(1);
            }
            for c in 0..ns {
                let (ssss, extra) = residuals[mcu * ns + c];
                let (hcode, hlen) = codes[usize::from(ssss)];
                bw.write(hcode, hlen, &mut out);
                if (1..=15).contains(&ssss) {
                    bw.write(extra, ssss, &mut out);
                }
            }
        }
        bw.flush_ones(&mut out);

        // EOI
        out.extend_from_slice(&[0xFF, 0xD9]);
        Ok(out)
    }

    #[inline]
    fn encode_diff(diff: i32) -> (u8, u32) {
        if diff == 0 {
            (0, 0)
        } else if diff == -32768 || diff == 32768 {
            (16, 0)
        } else {
            let abs_d = diff.unsigned_abs();
            let ssss = (32 - abs_d.leading_zeros()) as u8;
            let extra = if diff > 0 {
                diff as u32
            } else {
                (diff + ((1i32 << ssss) - 1)) as u32
            };
            (ssss, extra)
        }
    }

    fn build_canonical_huffman(freqs: &[u64; 17]) -> ([u8; 16], Vec<u8>, [(u32, u8); 17]) {
        const DUMMY_SYM: usize = 17;

        #[derive(Clone)]
        enum Node {
            Leaf(usize),
            Internal(Box<Node>, Box<Node>),
        }

        let mut active: Vec<(u64, Node)> = freqs
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f > 0)
            .map(|(sym, &f)| (f, Node::Leaf(sym)))
            .collect();

        if active.is_empty() {
            active.push((1, Node::Leaf(0)));
        }
        // Reserve a virtual 0-frequency sentinel symbol (ITU-T.81 Annex C/K.2) so even 1-symbol or
        // multi-symbol tables never assign an all-ones codeword `(1 << d) - 1` to a real symbol.
        active.push((0, Node::Leaf(DUMMY_SYM)));

        while active.len() > 1 {
            active.sort_by_key(|(f, _)| std::cmp::Reverse(*f));
            let Some((f1, n1)) = active.pop() else {
                break;
            };
            let Some((f2, n2)) = active.pop() else {
                active.push((f1, n1));
                break;
            };
            active.push((f1 + f2, Node::Internal(Box::new(n1), Box::new(n2))));
        }

        fn collect_depths(node: &Node, depth: usize, depths: &mut [usize; 18]) {
            match node {
                Node::Leaf(sym) => depths[*sym] = depth.clamp(1, 32),
                Node::Internal(l, r) => {
                    collect_depths(l, depth + 1, depths);
                    collect_depths(r, depth + 1, depths);
                }
            }
        }

        let mut depths = [0usize; 18];
        if let Some((_, root)) = active.first() {
            collect_depths(root, 0, &mut depths);
        }

        // ITU-T.81 Annex K.2 Adjust_BITS: clamp any code length > 16 down to <= 16.
        let mut raw_bits = [0u16; 33];
        for &d in &depths {
            if d > 0 {
                raw_bits[d.min(32)] += 1;
            }
        }
        for i in (17..=32).rev() {
            while raw_bits[i] > 0 {
                let mut j = i - 2;
                while j > 0 && raw_bits[j] == 0 {
                    j -= 1;
                }
                if j == 0 {
                    break;
                }
                raw_bits[i] -= 2;
                raw_bits[i - 1] += 1;
                raw_bits[j + 1] += 2;
                raw_bits[j] -= 1;
            }
        }
        // Remove the sentinel symbol from the longest bit length so the all-ones slot stays unused.
        for b in raw_bits[1..=16].iter_mut().rev() {
            if *b > 0 {
                *b -= 1;
                break;
            }
        }

        let mut real_syms: Vec<(usize, usize)> = depths[..17]
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d > 0)
            .map(|(s, &d)| (d, s))
            .collect();
        libimg_core::sort_unstable_compact(&mut real_syms);

        let mut bits = [0u8; 16];
        for len in 1..=16 {
            bits[len - 1] = raw_bits[len] as u8;
        }
        let mut assigned_depths = Vec::with_capacity(real_syms.len());
        for len in 1..=16u8 {
            for _ in 0..bits[usize::from(len - 1)] {
                assigned_depths.push(len);
            }
        }

        let mut huffval = Vec::with_capacity(real_syms.len());
        let mut codes = [(0u32, 0u8); 17];
        let mut code = 0u32;
        let mut cur_len = 1u8;
        for ((_, s), d) in real_syms.into_iter().zip(assigned_depths) {
            while cur_len < d {
                code <<= 1;
                cur_len += 1;
            }
            codes[s] = (code, d);
            huffval.push(s as u8);
            code += 1;
        }

        (bits, huffval, codes)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn ljpeg_bitreader_stuffed_ff_and_long_total_fallback() {
            // 10-symbol unbalanced table: ssss=0..=8 at len 1..=9, ssss=15 at len 9
            // (so code_len + ssss = 9 + 15 = 24 > FAST_MAX_TOTAL = 23 -> slow fallback).
            let mut bits = [0u8; 16];
            bits[..8].fill(1);
            bits[8] = 2;
            let huffval = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 15];
            let tbl = HuffTable::build(&bits, huffval).unwrap();
            assert_eq!(
                tbl.fast[FAST_SIZE - 1],
                0,
                "len 9 + ssss 15 must take slow path"
            );

            // Encode 200 diffs mixing fast entries and ssss=15 (producing frequent 0xFF 0x00).
            let mut raw_bytes = Vec::new();
            let mut acc = 0u64;
            let mut nb = 0u32;
            let mut push = |val: u32, n: u32| {
                acc = (acc << n) | u64::from(val);
                nb += n;
                while nb >= 8 {
                    nb -= 8;
                    let b = ((acc >> nb) & 0xFF) as u8;
                    raw_bytes.push(b);
                    if b == 0xFF {
                        raw_bytes.push(0x00);
                    }
                }
            };
            let mut expected = Vec::new();
            for i in 0..200usize {
                if i % 17 == 0 {
                    // ssss = 15: code = 0b111111111 (9 bits), extra = 0x7FFF (+32767)
                    push(0x1FF, 9);
                    push(0x7FFF, 15);
                    expected.push(32_767);
                } else if i % 5 == 0 {
                    // ssss = 0: code = 0b0 (1 bit)
                    push(0, 1);
                    expected.push(0);
                } else {
                    // ssss = 4: code = 0b11110 (5 bits), extra = 0b0010 (-13) or 0b1111 (+15)
                    push(0b11110, 5);
                    if i % 2 == 0 {
                        push(0b0010, 4);
                        expected.push(-13);
                    } else {
                        push(0b1111, 4);
                        expected.push(15);
                    }
                }
            }
            if nb > 0 {
                let b = ((acc << (8 - nb)) & 0xFF) as u8;
                raw_bytes.push(b);
                if b == 0xFF {
                    raw_bytes.push(0x00);
                }
            }
            raw_bytes.extend_from_slice(&[0xFF, 0xD9]);

            let mut r = BitReader::new(&raw_bytes, 0);
            for chunk in expected.as_chunks::<2>().0 {
                let (d0, d1) = r.decode_diff_pair(&tbl, &tbl).unwrap();
                assert_eq!((d0, d1), (chunk[0], chunk[1]));
            }
            // Unexpected marker immediately stops refill and returns Err.
            let mut r_bad = BitReader::new(&[0xFF, 0xD9], 0);
            assert!(r_bad.decode_diff(&tbl).is_err());
            // Truncated trailing 0xFF returns Err.
            let mut r_trunc = BitReader::new(&[0xFF], 0);
            assert!(r_trunc.decode_diff(&tbl).is_err());
        }
    }
}
