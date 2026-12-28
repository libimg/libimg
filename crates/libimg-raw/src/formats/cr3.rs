//! Clean-room Canon CR3 (ISOBMFF `'crx '`) container inspector and CRX v1/v2 decoder.
//!
//! Built on the shared [`libimg_io::isobmff`] container brick (`read_box_span_at`,
//! `for_each_box`, `parse_ftyp`, `ftyp_brand_slice`, `read_full_box`, `parse_hdlr`,
//! `parse_meta_box`) and `TiffReaderCtx` for embedded `CMT1..CMT4` and `CTMD` TIFF IFDs.
//!
//! Supports (verified on CC0-1.0 Canon EOS M50, RP, R6,
//! and R6 Mark II lossless, C-RAW v1/v2, multi-tile, and DualPixel files):
//! - `ftyp` sniffing for major brand `'crx '` (or `'isom'` with compatible brand `'crx '`).
//! - Seek-efficient top-level box scanning: reads only `ftyp`, `moov`, optional `meta`
//!   (validated for `iref` cycles), and the compact `CTMD` timed-metadata track (when present
//!   and available, for `0x4001` `ColorData` WB/black level); skips `uuid` (XMP/`PRVW`
//!   previews), `free`/`skip`, and RAW `mdat` payloads during preflight.
//! - Canon metadata `uuid` (`85c0b687-820f-11e0-8111-f4ce462b6a48`) inside `moov`:
//!   - `CTBO` track/box offset table.
//!   - `CMT1` (IFD0), `CMT2` (EXIF, including `0xA001` `ColorSpace`, `0xA431`
//!     `BodySerialNumber`, `0xA432` `LensSpecification`), `CMT3` (MakerNote, including
//!     `0x00E0` `SensorInfo` crop and optional `0x4001` `ColorData`), and `CMT4` (GPS).
//!   - `CTMD` record types `7..=9` embedded TIFF `0x4001` `ColorData` for verified CR3
//!     table lengths (`1816`/`1820`: WB at `71`; `3656`: WB at `85`; `3778`: WB at `105`;
//!     per-channel RGGB black level at `wb + 258`).
//! - `trak`/`mdia`/`minf`/`stbl` (`stsd`, `stsz`, `stco`/`co64`) track selection:
//!   - Skips embedded JPEG/HEVC/AVC/AV1 preview tracks and smaller proxy `CRAW` tracks;
//!     collects all largest-area `CRAW`+`CMP1` RAW tracks (`metadata.frames == 2` for
//!     DualPixel CR3, selectable via [`inspect_frame`] / `decode_cr3_frame_source`).
//!   - Rejects preview-only or `enc_type == 3` (YCbCr/sRAW) containers with
//!     [`ImgError::UnsupportedFeature`].
//! - Real Canon `CMP1` + CRX v1 (`0xFF00`/`0xFF01`/`0xFF02`/`0xFF03`, version `0x0100`) and
//!   CRX v2 (`0xFF10`/`0xFF11`/`0xFF12`/`0xFF13`, version `0x0200`) bitstreams:
//!   - Contiguous `mdat_hdr_size` tile/plane/subband header block at `sample_offset`,
//!     followed by tile payloads at `sample_offset + mdat_hdr_size`.
//!   - Lossless (`image_levels == 0..=3`, `q_step == 1`) and lossy C-RAW v1 (per-band
//!     `q_param` mapped through the 6-entry `q_step` table) and C-RAW v2 (per-tile 2D-MED
//!     QP map of size `ceil(pw/8) × ceil(ph/2)` with `q_step_mult` / `q_step_base`).
//!   - JPEG-LS `J[32]` run-length coding + adaptive Golomb-Rice (unary-41 with 21-bit escape;
//!     unary-23 with 8-bit escape for QP maps), 2D MED on `LL`, zero-run + shifted-zigzag
//!     with top-row `k` boost on `HL`/`LH`/`HH`, and exact `pad_bytes` zero-padding check.
//!   - Reversible 2D LeGall 5/3 integer lifting IDWT (horizontal-then-vertical with rolling
//!     horizontal row buffers), including multi-tile boundary overlap when `tile_flags`
//!     sets `has_tile_cols` (`0x80`) / `has_tile_rows` (`0x40`).
//! - Seekable ROI ([`decode_roi`]) and bounded parallel `(tile, plane)` decode via `RawExec`:
//!   reads only `mdat_hdr_size` and the payloads of intersecting tiles (and intersecting
//!   Bayer planes when `enc_type == 0`), early-stops `image_levels == 0` at the ROI bottom
//!   row, and shifts the Bayer CFA phase for odd `(x, y)`.

use std::collections::BTreeMap;

use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier,
};
use libimg_io::container::parse_tiff_header;
use libimg_io::isobmff::{
    BoxHeader, for_each_box, ftyp_brand_slice, guard_from_budget, parse_ftyp, parse_hdlr,
    parse_meta_box, read_box_span_at, read_full_box,
};
use libimg_io::{ByteSource, CycleGuard, SliceSource};

use crate::dng::{ParsedIfd, TiffReaderCtx, read_chunk_bytes};
use crate::unpack::{
    RawMosaicBuffer, bayer_channel_at, shift_bayer_pattern, try_alloc_vec_cap, try_alloc_vec_filled,
};

use super::{
    CachedSpanSource, CameraRawFormat, CameraRawMetadata, CommonMeta, CropRect, DecodeCtx,
    MsbBitReader, RATIO_CHECK_MIN_BYTES, RawExec, RawPlan, RawPlanKind, Region,
    TAG_EXIF_BODY_SERIAL, TAG_EXIF_COLOR_SPACE, TAG_EXIF_LENS_SPEC, alloc_px_count, build_mosaic,
    check_mosaic_bytes, read_bounded_ascii, read_common_meta, read_exif_lens_spec,
    validate_bit_depth, wb_rgb_gains_to_neutral,
};

/// Canon CR3 metadata UUID (`85c0b687-820f-11e0-8111-f4ce462b6a48`).
const CANON_META_UUID: [u8; 16] = [
    0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48,
];

const TAG_CANON_SENSOR_INFO: u16 = 0x00E0;
const TAG_CANON_COLOR_DATA: u16 = 0x4001;
const COMPRESSION_CRX_BASE: u32 = u32::from_be_bytes(*b"CRX0");

const MAX_FTYP_BYTES: u64 = 4096;
const MAX_CR3_MOOV_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CR3_CTMD_BYTES: u64 = 2 * 1024 * 1024;
const MAX_CR3_SERIAL_BYTES: u64 = 128;
const MAX_CRX_TILES: u64 = 65_536;
const MAX_CRX_LEVELS: u8 = 3;
const MAX_CRX_BANDS: usize = 10;
const MAX_CRX_Q_MULT: u32 = 4096;
const MAX_CRX_Q_BASE: u32 = 65_536;
const MAX_CRX_MDAT_HDR_BYTES: u64 = 64 * 1024 * 1024;

const CRX_V1_CMP: u16 = 0xFF00;
const CRX_V1_TILE: u16 = 0xFF01;
const CRX_V1_PLANE: u16 = 0xFF02;
const CRX_V1_BAND: u16 = 0xFF03;

const CRX_V2_CMP: u16 = 0xFF10;
const CRX_V2_TILE: u16 = 0xFF11;
const CRX_V2_PLANE: u16 = 0xFF12;
const CRX_V2_BAND: u16 = 0xFF13;

const CRX_TILE_FLAG_HAS_QP: u16 = 0x4000;
const CRX_ESC_ZEROS: u32 = 41;
const CRX_ESC_BITS: u8 = 21;
const CRX_QP_ESC_ZEROS: u32 = 23;
const CRX_QP_ESC_BITS: u8 = 8;

/// Standard JPEG-LS 32-entry run-length exponent table used by CRX LL/HP subbands.
const J_TABLE: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

/// CRX 6-entry quantization step mantissa table (`q_step(q) = Q_STEP_TBL[q % 6] >> (6 - q / 6)`).
const Q_STEP_TBL: [i32; 6] = [0x28, 0x2D, 0x33, 0x39, 0x40, 0x48];

/// Return `true` when `head` carries a Canon CR3 ISOBMFF `ftyp` `'crx '` brand.
#[inline]
pub(super) fn is_cr3_magic(head: &[u8]) -> bool {
    let Some((major, compat)) = ftyp_brand_slice(head) else {
        return false;
    };
    if major == b"crx " {
        return true;
    }
    major == b"isom" && compat.as_chunks::<4>().0.contains(b"crx ")
}

#[derive(Debug, Clone, Copy)]
struct Cmp1Header {
    is_v2: bool,
    f_width: u32,
    f_height: u32,
    tile_width: u32,
    tile_height: u32,
    tile_cols: u32,
    tile_rows: u32,
    bit_depth: BitDepth,
    n_planes: u8,
    cfa_pattern: CfaPattern,
    enc_type: u8,
    image_levels: u8,
    has_tile_cols: bool,
    has_tile_rows: bool,
    mdat_hdr_size: u32,
}

impl Cmp1Header {
    #[inline]
    const fn n_bands(self) -> usize {
        1 + 3 * (self.image_levels as usize)
    }

    #[inline]
    const fn tile_hdr_bytes(self) -> usize {
        if self.is_v2 { 20 } else { 12 }
    }

    #[inline]
    const fn band_hdr_bytes(self) -> usize {
        if self.is_v2 { 20 } else { 12 }
    }
}

pub(super) struct Cr3Plan {
    cmp1: Cmp1Header,
    sample_offset: u64,
    sample_size: u64,
    crop: Option<CropRect>,
    sensor_cfa: CfaPattern,
}

impl Cr3Plan {
    #[inline]
    pub(super) const fn payload_bytes(&self) -> u64 {
        self.sample_size
    }
}

#[derive(Default)]
struct ParsedMeta {
    make: Option<String>,
    model: Option<String>,
    unique_camera_model: Option<String>,
    orientation: Option<u16>,
    black_level: Option<[f32; 4]>,
    black_level_rggb: Option<[f32; 4]>,
    white_level: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    color_matrix_1: Option<[[f32; 3]; 3]>,
    calibration_illuminant1: Option<u16>,
    sensor_crop: Option<[u32; 4]>, // [left, top, right_excl, bottom_excl]
    serial_number: Option<String>,
    color_space: Option<u16>,
    lens_info: Option<[f32; 4]>,
}

impl ParsedMeta {
    fn merge_missing(&mut self, c: CommonMeta) {
        self.make = self.make.take().or(c.make);
        self.model = self.model.take().or(c.model);
        self.unique_camera_model = self.unique_camera_model.take().or(c.unique_camera_model);
        self.orientation = self.orientation.or(c.orientation);
        self.black_level = self.black_level.or(c.black_level);
        self.white_level = self.white_level.or(c.white_level);
        self.as_shot_neutral = self.as_shot_neutral.or(c.as_shot_neutral);
        self.color_matrix_1 = self.color_matrix_1.or(c.color_matrix_1);
        self.calibration_illuminant1 = self.calibration_illuminant1.or(c.calibration_illuminant1);
    }
}

#[derive(Default)]
struct TrackInfo {
    track_id: Option<u32>,
    cmp1: Option<Cmp1Header>,
    is_preview: bool,
    is_lossy_raw: bool,
    is_ctmd: bool,
    sample_offset: Option<u64>,
    sample_size: Option<u64>,
}

struct MoovState {
    ctbo: BTreeMap<u32, (u64, u64)>,
    meta: ParsedMeta,
    tracks: Vec<TrackInfo>,
    total_ifd_entries: u32,
    saw_canon_uuid: bool,
}

pub(super) fn inspect(
    source: &dyn ByteSource,
    first8: [u8; 8],
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    inspect_frame(source, first8, 0, budget)
}

pub(super) fn inspect_frame(
    source: &dyn ByteSource,
    first8: [u8; 8],
    frame_index: u32,
    budget: &ResourceBudget,
) -> ImgResult<RawPlan> {
    let source_len = source.len();
    let cached = CachedSpanSource::new(source, 0, &first8);
    let mut guard = guard_from_budget(budget);
    let mut offset = 0u64;
    let mut top_boxes = 0u32;
    let mut metadata_bytes = 0u64;
    let mut saw_ftyp = false;
    let mut moov_state: Option<MoovState> = None;
    let mut mdat_spans: Vec<(u64, Option<u64>)> = Vec::new();

    loop {
        if let Some(len) = source_len
            && offset == len
        {
            break;
        }
        top_boxes = top_boxes.saturating_add(1);
        budget.check_ifd_entries(top_boxes)?;

        let span = match read_box_span_at(&cached, offset, source_len) {
            Ok(s) => s,
            Err(
                err @ ImgError::IoError {
                    io_kind: IoErrorKind::UnexpectedEof,
                    ..
                },
            ) if source_len.is_none() => {
                if moov_state.is_some() && !mdat_spans.is_empty() {
                    break;
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };

        match &span.fourcc {
            b"ftyp" => {
                if saw_ftyp || offset != 0 {
                    return Err(ImgError::malformed(
                        "duplicate or misplaced CR3 ftyp box",
                        Some(span.offset),
                    ));
                }
                let body_len = span.body_len.ok_or_else(|| {
                    ImgError::malformed("CR3 ftyp box cannot extend to unknown EOF", Some(0))
                })?;
                if body_len > MAX_FTYP_BYTES {
                    return Err(ImgError::malformed_bounds(
                        "CR3 ftyp box exceeds maximum header size",
                        Some(span.offset),
                        MAX_FTYP_BYTES,
                        body_len,
                    ));
                }
                let body = read_chunk_bytes(&cached, span.body_offset, body_len, budget)?;
                let ftyp = parse_ftyp(&body, span.offset)?;
                let is_cr3 = &ftyp.major_brand == b"crx "
                    || (&ftyp.major_brand == b"isom" && ftyp.has_brand(b"crx "));
                if !is_cr3 {
                    return Err(ImgError::unsupported(
                        "ISOBMFF container is not a Canon CR3 ('crx ') file",
                        Some(span.offset),
                    ));
                }
                saw_ftyp = true;
            }
            b"moov" => {
                if !saw_ftyp {
                    return Err(ImgError::malformed(
                        "CR3 moov box appeared before ftyp",
                        Some(span.offset),
                    ));
                }
                if moov_state.is_some() {
                    return Err(ImgError::malformed(
                        "duplicate CR3 moov box",
                        Some(span.offset),
                    ));
                }
                let body_len = span.body_len.ok_or_else(|| {
                    ImgError::malformed(
                        "CR3 moov box cannot have unbounded size",
                        Some(span.offset),
                    )
                })?;
                charge_cr3_meta(&mut metadata_bytes, body_len, budget)?;
                let body = read_chunk_bytes(&cached, span.body_offset, body_len, budget)?;
                let mut state = MoovState {
                    ctbo: BTreeMap::new(),
                    meta: ParsedMeta::default(),
                    tracks: Vec::new(),
                    total_ifd_entries: 0,
                    saw_canon_uuid: false,
                };
                parse_moov(
                    &body,
                    span.body_offset,
                    source_len,
                    budget,
                    &mut guard,
                    &mut state,
                )?;
                moov_state = Some(state);
            }
            b"meta" => {
                let body_len = span.body_len.ok_or_else(|| {
                    ImgError::malformed(
                        "CR3 meta box cannot have unbounded size",
                        Some(span.offset),
                    )
                })?;
                charge_cr3_meta(&mut metadata_bytes, body_len, budget)?;
                let body = read_chunk_bytes(&cached, span.body_offset, body_len, budget)?;
                let _ = parse_meta_box(&body, span.body_offset, budget, &mut guard)?;
            }
            b"mdat" => mdat_spans.push((span.body_offset, span.body_len)),
            _ => {}
        }

        if span.extends_to_eof {
            break;
        }
        let Some(next) = span.end_offset() else {
            break;
        };
        offset = next;
    }

    if !saw_ftyp {
        return Err(ImgError::malformed(
            "CR3 container missing ftyp box",
            Some(0),
        ));
    }
    let mut state =
        moov_state.ok_or_else(|| ImgError::malformed("CR3 container missing moov box", Some(0)))?;
    if mdat_spans.is_empty() {
        return Err(ImgError::malformed("CR3 container missing mdat box", None));
    }

    let (selected_idx, frame_count) = select_raw_track(&state.tracks, frame_index)?;
    let selected = &state.tracks[selected_idx];
    let cmp1 = selected
        .cmp1
        .ok_or_else(|| ImgError::malformed("selected CR3 track missing CMP1 header", None))?;
    let (sample_offset, sample_size) = resolve_track_payload(selected, &state.ctbo)?;
    let sample_end = sample_offset.checked_add(sample_size).ok_or_else(|| {
        ImgError::overflow("cr3_sample_end", Some(sample_offset), Some(sample_size))
    })?;
    if let Some(len) = source_len
        && sample_end > len
    {
        return Err(ImgError::malformed_bounds(
            "CR3 RAW sample extends past container length",
            Some(sample_offset),
            len,
            sample_end,
        ));
    }
    let in_mdat = mdat_spans.iter().any(|&(m_off, m_len)| {
        sample_offset >= m_off
            && match m_len {
                Some(l) => m_off
                    .checked_add(l)
                    .is_some_and(|m_end| sample_end <= m_end),
                None => true,
            }
    });
    if !in_mdat {
        return Err(ImgError::malformed(
            "CR3 RAW sample range does not lie inside an mdat box",
            Some(sample_offset),
        ));
    }

    let tile_count = u64::from(cmp1.tile_cols)
        .checked_mul(u64::from(cmp1.tile_rows))
        .ok_or_else(|| ImgError::overflow("cr3_tile_count", None, None))?;
    if tile_count > MAX_CRX_TILES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TileCount,
            MAX_CRX_TILES,
            tile_count,
        ));
    }
    budget.check_tile_count(tile_count)?;

    let per_tile_hdr = (cmp1.tile_hdr_bytes()
        + usize::from(cmp1.n_planes) * (12 + cmp1.n_bands() * cmp1.band_hdr_bytes()))
        as u64;
    let expected_hdr = tile_count
        .checked_mul(per_tile_hdr)
        .ok_or_else(|| ImgError::overflow("cr3_mdat_hdr_bytes", None, None))?;
    let hdr_bytes = u64::from(cmp1.mdat_hdr_size);
    if hdr_bytes < expected_hdr || hdr_bytes > MAX_CRX_MDAT_HDR_BYTES {
        return Err(ImgError::malformed_bounds(
            "CR3 CMP1 mdat_hdr_size does not cover declared tile/plane/band headers",
            Some(sample_offset),
            expected_hdr,
            hdr_bytes,
        ));
    }
    if sample_size <= hdr_bytes {
        return Err(ImgError::malformed_bounds(
            "CR3 CMP1 mdat_hdr_size leaves no tile payload bytes",
            Some(sample_offset),
            hdr_bytes.saturating_add(1),
            sample_size,
        ));
    }
    let payload_len = sample_size - hdr_bytes;

    let sensor_bytes = check_mosaic_bytes(cmp1.f_width, cmp1.f_height, budget)?;
    if sensor_bytes > RATIO_CHECK_MIN_BYTES {
        budget.check_decompressed_ratio(payload_len, sensor_bytes)?;
    }

    // Read compact CTMD timed-metadata track (when present) for Canon 0x4001 ColorData.
    if (state.meta.as_shot_neutral.is_none() || state.meta.black_level.is_none())
        && let Some(ctmd_span) = find_ctmd_span(&state.tracks, &state.ctbo, source_len)
    {
        read_ctmd_color_data(
            &cached,
            ctmd_span,
            source_len.is_none(),
            &mut metadata_bytes,
            &mut state.total_ifd_entries,
            &mut state.meta,
            budget,
        )?;
    }

    let (crop, out_w, out_h, out_cfa) = match state.meta.sensor_crop {
        Some([left, top, right, bottom]) => {
            if left >= right || top >= bottom || right > cmp1.f_width || bottom > cmp1.f_height {
                return Err(ImgError::malformed(
                    "CR3 CMT3 SensorInfo crop bounds are invalid for CMP1 dimensions",
                    None,
                ));
            }
            let cw = right - left;
            let ch = bottom - top;
            let cfa = shift_bayer_pattern(cmp1.cfa_pattern, left, top)?;
            (
                Some(CropRect {
                    left,
                    top,
                    width: cw,
                    height: ch,
                }),
                cw,
                ch,
                cfa,
            )
        }
        None => (None, cmp1.f_width, cmp1.f_height, cmp1.cfa_pattern),
    };
    let out_bytes = check_mosaic_bytes(out_w, out_h, budget)?;

    let black_level = match (state.meta.black_level, state.meta.black_level_rggb) {
        (Some(bl), _) => Some(bl),
        (None, Some(rggb)) => {
            let map = |x: u32, y: u32| -> ImgResult<f32> {
                Ok(match bayer_channel_at(out_cfa, x, y)?.rgb_index() {
                    0 => rggb[0],
                    1 => {
                        if y == 0 {
                            rggb[1]
                        } else {
                            rggb[2]
                        }
                    }
                    _ => rggb[3],
                })
            };
            Some([map(0, 0)?, map(1, 0)?, map(0, 1)?, map(1, 1)?])
        }
        (None, None) => None,
    };

    let chunks_inspected = top_boxes
        .saturating_add(u32::try_from(guard.steps()).unwrap_or(u32::MAX))
        .saturating_add(u32::try_from(tile_count).unwrap_or(u32::MAX));

    let metadata = CameraRawMetadata {
        format: CameraRawFormat::Cr3,
        width: out_w,
        height: out_h,
        bit_depth: cmp1.bit_depth,
        cfa_pattern: out_cfa,
        xtrans_pattern: None,
        compression: COMPRESSION_CRX_BASE.saturating_add(u32::from(cmp1.enc_type)),
        make: state.meta.make,
        model: state.meta.model,
        unique_camera_model: state.meta.unique_camera_model,
        orientation: state.meta.orientation,
        black_level,
        white_level: state.meta.white_level,
        as_shot_neutral: state.meta.as_shot_neutral,
        color_matrix_1: state.meta.color_matrix_1,
        calibration_illuminant1: state.meta.calibration_illuminant1,
        active_area: None,
        default_crop: None,
        serial_number: state.meta.serial_number,
        color_space: state.meta.color_space,
        lens_info: state.meta.lens_info,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: out_bytes,
        metadata_bytes,
        frames: frame_count,
        chunks_inspected,
    };

    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Cr3(Cr3Plan {
            cmp1,
            sample_offset,
            sample_size,
            crop,
            sensor_cfa: cmp1.cfa_pattern,
        }),
    })
}

fn charge_cr3_meta(total: &mut u64, add: u64, budget: &ResourceBudget) -> ImgResult<()> {
    if add > MAX_CR3_MOOV_BYTES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            MAX_CR3_MOOV_BYTES,
            add,
        ));
    }
    *total = total
        .checked_add(add)
        .ok_or_else(|| ImgError::overflow("cr3_metadata_bytes", Some(*total), Some(add)))?;
    budget.check_metadata_bytes(*total)?;
    budget.check_alloc_bytes(add)
}

fn parse_moov(
    body: &[u8],
    base_offset: u64,
    source_len: Option<u64>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    state: &mut MoovState,
) -> ImgResult<()> {
    for_each_box(body, base_offset, guard, |bx, g| match &bx.fourcc {
        b"uuid" => {
            if bx.body.len() < 16 {
                return Err(ImgError::malformed_bounds(
                    "truncated CR3 uuid box",
                    Some(bx.offset),
                    16,
                    bx.body.len() as u64,
                ));
            }
            if bx.body[..16] == CANON_META_UUID {
                if state.saw_canon_uuid {
                    return Err(ImgError::malformed(
                        "duplicate Canon CR3 metadata uuid box",
                        Some(bx.offset),
                    ));
                }
                state.saw_canon_uuid = true;
                parse_canon_uuid(
                    &bx.body[16..],
                    bx.body_offset.saturating_add(16),
                    source_len,
                    budget,
                    g,
                    state,
                )?;
            }
            Ok(())
        }
        b"trak" => {
            let mut track = TrackInfo::default();
            parse_trak(bx, budget, g, &mut track)?;
            state.tracks.push(track);
            Ok(())
        }
        b"meta" => {
            let _ = parse_meta_box(bx.body, bx.body_offset, budget, g)?;
            Ok(())
        }
        _ => Ok(()),
    })
}

fn parse_canon_uuid(
    body: &[u8],
    base_offset: u64,
    source_len: Option<u64>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    state: &mut MoovState,
) -> ImgResult<()> {
    for_each_box(body, base_offset, guard, |bx, _g| match &bx.fourcc {
        b"CTBO" => parse_ctbo(bx, source_len, budget, &mut state.ctbo),
        b"CMT1" | b"CMT2" | b"CMT3" | b"CMT4" => {
            parse_cmt_ifd(bx, budget, &mut state.total_ifd_entries, &mut state.meta)
        }
        _ => Ok(()),
    })
}

fn parse_ctbo(
    bx: BoxHeader<'_>,
    source_len: Option<u64>,
    budget: &ResourceBudget,
    out: &mut BTreeMap<u32, (u64, u64)>,
) -> ImgResult<()> {
    if bx.body.len() < 4 {
        return Err(ImgError::malformed_bounds(
            "truncated CR3 CTBO box",
            Some(bx.offset),
            4,
            bx.body.len() as u64,
        ));
    }
    let mut cur = bx.cursor();
    let count = cur.read_u32_be()?;
    budget.check_ifd_entries(count)?;
    let expected = u64::from(count)
        .checked_mul(20)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| ImgError::overflow("cr3_ctbo_bytes", Some(u64::from(count)), Some(20)))?;
    if bx.body.len() as u64 != expected {
        return Err(ImgError::malformed_bounds(
            "CR3 CTBO payload length does not match entry count",
            Some(bx.offset),
            expected,
            bx.body.len() as u64,
        ));
    }
    for _ in 0..count {
        let index = cur.read_u32_be()?;
        let off = cur.read_u64_be()?;
        let len = cur.read_u64_be()?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("cr3_ctbo_entry_end", Some(off), Some(len)))?;
        if let Some(total) = source_len
            && len > 0
            && end > total
        {
            return Err(ImgError::malformed_bounds(
                "CR3 CTBO entry extends past container length",
                Some(bx.offset),
                total,
                end,
            ));
        }
        if out.insert(index, (off, len)).is_some() {
            return Err(ImgError::malformed(
                format!("duplicate CR3 CTBO entry index {index}"),
                Some(bx.offset),
            ));
        }
    }
    Ok(())
}

fn parse_cmt_ifd(
    bx: BoxHeader<'_>,
    budget: &ResourceBudget,
    total_entries: &mut u32,
    meta: &mut ParsedMeta,
) -> ImgResult<()> {
    let hdr = parse_tiff_header(bx.body)?;
    if hdr.is_bigtiff {
        return Err(ImgError::unsupported(
            "BigTIFF is not supported inside CR3 CMT metadata boxes",
            Some(bx.offset),
        ));
    }
    if hdr.first_ifd == 0 {
        return Ok(());
    }
    if hdr.first_ifd < 8 {
        return Err(ImgError::malformed_bounds(
            "CR3 CMT IFD offset overlaps 8-byte TIFF header",
            Some(bx.offset),
            8,
            hdr.first_ifd,
        ));
    }
    let src = SliceSource::new(bx.body);
    let ctx = TiffReaderCtx {
        source: &src,
        header_bytes: 8,
        source_len: Some(bx.body.len() as u64),
        big_endian: hdr.big_endian,
        is_bigtiff: false,
        budget,
    };
    let mut local_meta = 0u64;
    let ifd = ctx.read_ifd(hdr.first_ifd, total_entries, &mut local_meta)?;
    if &bx.fourcc == b"CMT4" {
        return Ok(());
    }
    if &bx.fourcc != b"CMT3" {
        let common = read_common_meta(&ctx, &ifd, &ifd)?;
        meta.merge_missing(common);
    }
    if &bx.fourcc == b"CMT2" {
        if meta.serial_number.is_none() {
            meta.serial_number = read_bounded_ascii(
                &ctx,
                &ifd,
                TAG_EXIF_BODY_SERIAL,
                MAX_CR3_SERIAL_BYTES,
                "CR3 CMT2 BodySerialNumber",
            )?;
        }
        if meta.color_space.is_none()
            && let Some(cs) = ctx.optional_tag_u64(&ifd, TAG_EXIF_COLOR_SPACE)?
            && matches!(cs, 1 | 2 | 0xFFFF)
        {
            meta.color_space = Some(cs as u16);
        }
        if meta.lens_info.is_none() {
            meta.lens_info =
                read_exif_lens_spec(&ctx, &ifd, TAG_EXIF_LENS_SPEC, "CR3 CMT2 LensSpecification")?;
        }
    }
    if &bx.fourcc == b"CMT3" {
        if let Some(entry) = ifd.raw_tags.get(&TAG_CANON_SENSOR_INFO) {
            let vals = ctx.read_tag_u64_vec(entry)?;
            if vals.len() >= 9 {
                let left = u32::try_from(vals[5])
                    .map_err(|_| ImgError::malformed("CR3 SensorInfo left exceeds u32", None))?;
                let top = u32::try_from(vals[6])
                    .map_err(|_| ImgError::malformed("CR3 SensorInfo top exceeds u32", None))?;
                let right_incl = u32::try_from(vals[7])
                    .map_err(|_| ImgError::malformed("CR3 SensorInfo right exceeds u32", None))?;
                let bottom_incl = u32::try_from(vals[8])
                    .map_err(|_| ImgError::malformed("CR3 SensorInfo bottom exceeds u32", None))?;
                let right = right_incl
                    .checked_add(1)
                    .ok_or_else(|| ImgError::overflow("cr3_sensor_info_right", None, None))?;
                let bottom = bottom_incl
                    .checked_add(1)
                    .ok_or_else(|| ImgError::overflow("cr3_sensor_info_bottom", None, None))?;
                meta.sensor_crop = Some([left, top, right, bottom]);
            }
        }
        parse_canon_color_data(&ctx, &ifd, meta)?;
    }
    Ok(())
}

fn parse_canon_color_data<S: ByteSource + ?Sized>(
    ctx: &TiffReaderCtx<'_, S>,
    ifd: &ParsedIfd,
    meta: &mut ParsedMeta,
) -> ImgResult<()> {
    let Some(entry) = ifd.raw_tags.get(&TAG_CANON_COLOR_DATA) else {
        return Ok(());
    };
    // Verified CC0-1.0 Canon CR3 ColorData 16-bit word-count layouts (WB RGGB offset;
    // per-channel RGGB BlackLevel sits at `wb_idx + 258` in all four).
    let wb_idx = match entry.count {
        1816 | 1820 => 71usize, // EOS RP (1816), EOS M50 (1820)
        3656 => 85usize,        // EOS R6
        3778 => 105usize,       // EOS R6 Mark II
        _ => return Ok(()),
    };
    if entry.payload_bytes != entry.count * 2 {
        return Ok(());
    }
    let raw = ctx.read_tag_bytes(entry)?;
    let read_i16 = |idx: usize| -> i16 {
        let p = idx * 2;
        if ctx.big_endian {
            i16::from_be_bytes([raw[p], raw[p + 1]])
        } else {
            i16::from_le_bytes([raw[p], raw[p + 1]])
        }
    };
    if meta.as_shot_neutral.is_none() {
        let (r, g1, g2, b) = (
            read_i16(wb_idx),
            read_i16(wb_idx + 1),
            read_i16(wb_idx + 2),
            read_i16(wb_idx + 3),
        );
        if r > 0 && g1 > 0 && g2 > 0 && b > 0 {
            let g = 0.5 * (f32::from(g1) + f32::from(g2));
            meta.as_shot_neutral = wb_rgb_gains_to_neutral(f32::from(r), g, f32::from(b));
        }
    }
    if meta.black_level_rggb.is_none() {
        let bi = wb_idx + 258;
        let bl = [
            read_i16(bi),
            read_i16(bi + 1),
            read_i16(bi + 2),
            read_i16(bi + 3),
        ];
        if bl.iter().all(|&v| v >= 0) {
            meta.black_level_rggb = Some(bl.map(f32::from));
        }
    }
    Ok(())
}

fn find_ctmd_span(
    tracks: &[TrackInfo],
    ctbo: &BTreeMap<u32, (u64, u64)>,
    source_len: Option<u64>,
) -> Option<(u64, u64)> {
    for t in tracks {
        if !t.is_ctmd {
            continue;
        }
        let Ok((off, sz)) = resolve_track_payload(t, ctbo) else {
            continue;
        };
        if !(12..=MAX_CR3_CTMD_BYTES).contains(&sz) {
            continue;
        }
        let Some(end) = off.checked_add(sz) else {
            continue;
        };
        if source_len.is_some_and(|len| end > len) {
            continue;
        }
        return Some((off, sz));
    }
    None
}

fn read_ctmd_color_data<S: ByteSource + ?Sized>(
    source: &S,
    (off, sz): (u64, u64),
    is_prefix: bool,
    metadata_bytes: &mut u64,
    total_entries: &mut u32,
    meta: &mut ParsedMeta,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let next_meta = metadata_bytes.saturating_add(sz);
    budget.check_metadata_bytes(next_meta)?;
    let buf = match read_chunk_bytes(source, off, sz, budget) {
        Ok(b) => b,
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }) if is_prefix => return Ok(()),
        Err(err) => return Err(err),
    };
    *metadata_bytes = next_meta;

    let mut rp = 0usize;
    while rp + 12 <= buf.len() {
        let rsz = u32::from_le_bytes([buf[rp], buf[rp + 1], buf[rp + 2], buf[rp + 3]]) as usize;
        let rty = u16::from_le_bytes([buf[rp + 4], buf[rp + 5]]);
        if rsz < 12 || rsz > buf.len() - rp {
            break;
        }
        if matches!(rty, 7..=9) {
            let rec_end = rp + rsz;
            let mut sp = rp + 12;
            while sp + 8 <= rec_end {
                let ssz =
                    u32::from_le_bytes([buf[sp], buf[sp + 1], buf[sp + 2], buf[sp + 3]]) as usize;
                let stag = u32::from_le_bytes([buf[sp + 4], buf[sp + 5], buf[sp + 6], buf[sp + 7]]);
                if ssz < 8 || ssz > rec_end - sp {
                    break;
                }
                let td = &buf[sp + 8..sp + ssz];
                // Only inspect MakerNote (0x927C) sub-records; other CTMD sub-records (e.g.
                // 1-entry 22-byte GPS/EXIF stubs) omit the trailing 4-byte TIFF next_ifd.
                if stag == 0x927C
                    && td.len() >= 26
                    && matches!(&td[..2], b"II" | b"MM")
                    && let Ok(hdr) = parse_tiff_header(td)
                    && !hdr.is_bigtiff
                    && hdr.first_ifd >= 8
                {
                    let src = SliceSource::new(td);
                    let ctx = TiffReaderCtx {
                        source: &src,
                        header_bytes: 8,
                        source_len: Some(td.len() as u64),
                        big_endian: hdr.big_endian,
                        is_bigtiff: false,
                        budget,
                    };
                    let mut local_meta = 0u64;
                    let ifd = ctx.read_ifd(hdr.first_ifd, total_entries, &mut local_meta)?;
                    parse_canon_color_data(&ctx, &ifd, meta)?;
                }
                sp += ssz;
            }
        }
        rp += rsz;
    }
    Ok(())
}

fn parse_trak(
    bx: BoxHeader<'_>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    track: &mut TrackInfo,
) -> ImgResult<()> {
    for_each_box(bx.body, bx.body_offset, guard, |child, g| {
        match &child.fourcc {
            b"tkhd" => {
                let mut cur = child.cursor();
                let fb = read_full_box(&mut cur)?;
                match fb.version {
                    0 => {
                        let _ = cur.read_u32_be()?;
                        let _ = cur.read_u32_be()?;
                        track.track_id = Some(cur.read_u32_be()?);
                    }
                    1 => {
                        let _ = cur.read_u64_be()?;
                        let _ = cur.read_u64_be()?;
                        track.track_id = Some(cur.read_u32_be()?);
                    }
                    v => {
                        return Err(ImgError::unsupported(
                            format!("unsupported CR3 tkhd version {v}"),
                            Some(child.offset),
                        ));
                    }
                }
                Ok(())
            }
            b"mdia" => for_each_box(child.body, child.body_offset, g, |m, g2| match &m.fourcc {
                b"hdlr" => {
                    let _ = parse_hdlr(m.body, m.body_offset)?;
                    Ok(())
                }
                b"minf" => for_each_box(m.body, m.body_offset, g2, |mf, g3| {
                    if &mf.fourcc == b"stbl" {
                        parse_stbl(mf, budget, g3, track)?;
                    }
                    Ok(())
                }),
                _ => Ok(()),
            }),
            _ => Ok(()),
        }
    })
}

fn parse_stbl(
    bx: BoxHeader<'_>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    track: &mut TrackInfo,
) -> ImgResult<()> {
    for_each_box(bx.body, bx.body_offset, guard, |child, g| {
        match &child.fourcc {
            b"stsd" => {
                let mut cur = child.cursor();
                let _fb = read_full_box(&mut cur)?;
                let entry_count = cur.read_u32_be()?;
                budget.check_ifd_entries(entry_count)?;
                let rest_off = cur.stream_offset();
                let rest = &child.body[cur.pos()..];
                let mut seen = 0u32;
                for_each_box(rest, rest_off, g, |se, g2| {
                    seen = seen.saturating_add(1);
                    match &se.fourcc {
                        b"CRAW" => parse_craw(se, budget, g2, track),
                        b"CTMD" => {
                            track.is_ctmd = true;
                            Ok(())
                        }
                        b"jpeg" | b"hvc1" | b"hev1" | b"avc1" | b"av01" => {
                            track.is_preview = true;
                            Ok(())
                        }
                        _ => Ok(()),
                    }
                })?;
                if seen != entry_count {
                    return Err(ImgError::malformed_bounds(
                        "CR3 stsd entry count mismatch",
                        Some(child.offset),
                        u64::from(entry_count),
                        u64::from(seen),
                    ));
                }
                Ok(())
            }
            b"stsz" => {
                let mut cur = child.cursor();
                let _fb = read_full_box(&mut cur)?;
                let sample_size = cur.read_u32_be()?;
                let sample_count = cur.read_u32_be()?;
                if sample_count == 0 {
                    return Ok(());
                }
                if sample_size != 0 {
                    track.sample_size = Some(u64::from(sample_size));
                } else {
                    let needed = u64::from(sample_count)
                        .checked_mul(4)
                        .ok_or_else(|| ImgError::overflow("cr3_stsz_bytes", None, None))?;
                    if needed > cur.remaining() as u64 {
                        return Err(ImgError::malformed_bounds(
                            "truncated CR3 stsz sample size table",
                            Some(child.offset),
                            needed,
                            cur.remaining() as u64,
                        ));
                    }
                    track.sample_size = Some(u64::from(cur.read_u32_be()?));
                }
                Ok(())
            }
            b"stco" => {
                let mut cur = child.cursor();
                let _fb = read_full_box(&mut cur)?;
                let count = cur.read_u32_be()?;
                let needed = u64::from(count)
                    .checked_mul(4)
                    .ok_or_else(|| ImgError::overflow("cr3_stco_bytes", None, None))?;
                if needed > cur.remaining() as u64 {
                    return Err(ImgError::malformed_bounds(
                        "truncated CR3 stco chunk offset table",
                        Some(child.offset),
                        needed,
                        cur.remaining() as u64,
                    ));
                }
                if count > 0 {
                    track.sample_offset = Some(u64::from(cur.read_u32_be()?));
                }
                Ok(())
            }
            b"co64" => {
                let mut cur = child.cursor();
                let _fb = read_full_box(&mut cur)?;
                let count = cur.read_u32_be()?;
                let needed = u64::from(count)
                    .checked_mul(8)
                    .ok_or_else(|| ImgError::overflow("cr3_co64_bytes", None, None))?;
                if needed > cur.remaining() as u64 {
                    return Err(ImgError::malformed_bounds(
                        "truncated CR3 co64 chunk offset table",
                        Some(child.offset),
                        needed,
                        cur.remaining() as u64,
                    ));
                }
                if count > 0 {
                    track.sample_offset = Some(cur.read_u64_be()?);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    })
}

fn parse_craw(
    bx: BoxHeader<'_>,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    track: &mut TrackInfo,
) -> ImgResult<()> {
    // ISO/IEC 14496-12 VisualSampleEntry body is 78 bytes; real Canon CR3 appends a 4-byte
    // CRAW field (82 bytes) or optionally a 16-byte extension (94 bytes) before child boxes.
    if bx.body.len() < 78 {
        return Err(ImgError::malformed_bounds(
            "truncated CR3 CRAW VisualSampleEntry",
            Some(bx.offset),
            78,
            bx.body.len() as u64,
        ));
    }
    let craw_w = u16::from_be_bytes([bx.body[24], bx.body[25]]);
    let craw_h = u16::from_be_bytes([bx.body[26], bx.body[27]]);
    let is_child = |off: usize| {
        bx.body.len() >= off + 8
            && matches!(
                &bx.body[off + 4..off + 8],
                b"CMP1" | b"JPEG" | b"HEVC" | b"CDI1"
            )
    };
    let child_off = if bx.body.len() == 78 || is_child(78) {
        78usize
    } else if bx.body.len() == 82 || is_child(82) {
        82usize
    } else if bx.body.len() >= 94 {
        94usize
    } else {
        return Err(ImgError::malformed_bounds(
            "truncated CR3 CRAW sample entry extension",
            Some(bx.offset),
            82,
            bx.body.len() as u64,
        ));
    };

    for_each_box(
        &bx.body[child_off..],
        bx.body_offset.saturating_add(child_off as u64),
        guard,
        |child, _g| match &child.fourcc {
            b"JPEG" | b"HEVC" => {
                track.is_preview = true;
                Ok(())
            }
            b"CMP1" => {
                if track.cmp1.is_some() || track.is_lossy_raw {
                    return Err(ImgError::malformed(
                        "duplicate CR3 CMP1 box in CRAW sample entry",
                        Some(child.offset),
                    ));
                }
                match parse_cmp1(child, (craw_w, craw_h), budget)? {
                    Some(cmp1) => track.cmp1 = Some(cmp1),
                    None => track.is_lossy_raw = true,
                }
                Ok(())
            }
            _ => Ok(()),
        },
    )
}

/// Returns `Ok(None)` for `enc_type == 3` (YCbCr/sRAW) so a sibling Bayer RAW track
/// in the same container can still be selected.
fn parse_cmp1(
    bx: BoxHeader<'_>,
    craw_dims: (u16, u16),
    budget: &ResourceBudget,
) -> ImgResult<Option<Cmp1Header>> {
    if bx.body.len() < 36 {
        return Err(ImgError::malformed_bounds(
            "truncated CR3 CMP1 box",
            Some(bx.offset),
            36,
            bx.body.len() as u64,
        ));
    }
    let mut cur = bx.cursor();
    let marker = cur.read_u16_be()?;
    let (is_v2, expected_ver) = match marker {
        CRX_V1_CMP => (false, 0x0100u16),
        CRX_V2_CMP => (true, 0x0200u16),
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported CR3 CMP1 marker 0x{other:04X}"),
                Some(bx.offset),
            ));
        }
    };
    let header_size = cur.read_u16_be()?;
    if header_size < 32 || 4 + usize::from(header_size) > bx.body.len() {
        return Err(ImgError::malformed_bounds(
            "CR3 CMP1 header_size out of bounds",
            Some(bx.offset),
            (bx.body.len() - 4) as u64,
            u64::from(header_size),
        ));
    }
    let version = cur.read_u16_be()?;
    if version != expected_ver {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 version 0x{version:04X} for marker 0x{marker:04X}"),
            Some(bx.offset),
        ));
    }
    let _reserved0 = cur.read_u16_be()?;
    let f_width = cur.read_u32_be()?;
    let f_height = cur.read_u32_be()?;
    let tile_width = cur.read_u32_be()?;
    let tile_height = cur.read_u32_be()?;
    let n_bits = cur.read_u8()?;
    let planes_cfa = cur.read_u8()?;
    let enc_levels = cur.read_u8()?;
    let tile_flags = cur.read_u8()?;
    let mdat_hdr_size = cur.read_u32_be()?;
    let _reserved1 = cur.read_u32_be()?;

    let _ = budget.check_dimensions(f_width, f_height)?;
    // On Canon 1.6x crop CR3 files (e.g. R6 / R6 Mark II), CRAW reports the cropped active
    // dimensions while CMP1 carries the full padded sensor frame, so require CRAW <= CMP1.
    if (craw_dims.0 != 0 && u32::from(craw_dims.0) > f_width)
        || (craw_dims.1 != 0 && u32::from(craw_dims.1) > f_height)
    {
        return Err(ImgError::malformed(
            "CR3 CRAW dimensions exceed CMP1 frame dimensions",
            Some(bx.offset),
        ));
    }
    if tile_width == 0 || tile_height == 0 || tile_width > f_width || tile_height > f_height {
        return Err(ImgError::malformed_bounds(
            "CR3 CMP1 tile dimensions must be in 1..=frame dimensions",
            Some(bx.offset),
            u64::from(f_width.max(f_height)),
            u64::from(tile_width.max(tile_height)),
        ));
    }
    let bit_depth = validate_bit_depth(u64::from(n_bits), "CR3")?;
    let n_planes = planes_cfa >> 4;
    let cfa_pattern = match planes_cfa & 0x0F {
        0 => CfaPattern::Rggb,
        1 => CfaPattern::Grbg,
        2 => CfaPattern::Gbrg,
        3 => CfaPattern::Bggr,
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported CR3 CMP1 CFA layout {other}"),
                Some(bx.offset),
            ));
        }
    };
    let enc_type = enc_levels >> 4;
    let image_levels = enc_levels & 0x0F;
    if enc_type == 3 {
        return Ok(None);
    }
    if enc_type != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 enc_type {enc_type}"),
            Some(bx.offset),
        ));
    }
    if image_levels > MAX_CRX_LEVELS {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 image_levels {image_levels} (max {MAX_CRX_LEVELS})"),
            Some(bx.offset),
        ));
    }
    if n_planes != 1 && n_planes != 4 {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 plane count {n_planes} (expected 1 or 4)"),
            Some(bx.offset),
        ));
    }
    if n_planes == 4
        && (!f_width.is_multiple_of(2)
            || !f_height.is_multiple_of(2)
            || !tile_width.is_multiple_of(2)
            || !tile_height.is_multiple_of(2))
    {
        return Err(ImgError::malformed(
            "CR3 4-plane Bayer frame and tile dimensions must be even",
            Some(bx.offset),
        ));
    }
    if (tile_flags & 0x3F) != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 tile_flags 0x{tile_flags:02X}"),
            Some(bx.offset),
        ));
    }
    let tile_cols = f_width.div_ceil(tile_width);
    let tile_rows = f_height.div_ceil(tile_height);
    Ok(Some(Cmp1Header {
        is_v2,
        f_width,
        f_height,
        tile_width,
        tile_height,
        tile_cols,
        tile_rows,
        bit_depth,
        n_planes,
        cfa_pattern,
        enc_type,
        image_levels,
        has_tile_cols: (tile_flags & 0x80) != 0,
        has_tile_rows: (tile_flags & 0x40) != 0,
        mdat_hdr_size,
    }))
}

fn select_raw_track(tracks: &[TrackInfo], frame_index: u32) -> ImgResult<(usize, u32)> {
    let mut best_area = 0u64;
    let mut best: Vec<usize> = Vec::new();
    let mut saw_preview = false;
    let mut saw_lossy = false;
    for (idx, t) in tracks.iter().enumerate() {
        saw_preview |= t.is_preview;
        saw_lossy |= t.is_lossy_raw;
        if !t.is_preview
            && let Some(cmp1) = t.cmp1
        {
            let area = u64::from(cmp1.f_width) * u64::from(cmp1.f_height);
            if best.is_empty() || area > best_area {
                best_area = area;
                best.clear();
                best.push(idx);
            } else if area == best_area {
                best.push(idx);
            }
        }
    }
    if !best.is_empty() {
        let count = u32::try_from(best.len()).unwrap_or(u32::MAX);
        let Some(&idx) = best.get(frame_index as usize) else {
            return Err(ImgError::malformed_bounds(
                format!("CR3 frame_index {frame_index} out of range for {count} RAW frame(s)"),
                None,
                u64::from(count.saturating_sub(1)),
                u64::from(frame_index),
            ));
        };
        return Ok((idx, count));
    }
    if saw_lossy {
        return Err(ImgError::unsupported(
            "Canon CR3 enc_type=3 (YCbCr/sRAW) is not supported",
            None,
        ));
    }
    if saw_preview {
        return Err(ImgError::unsupported(
            "CR3 container contains only embedded JPEG/HEVC preview tracks (no CRAW/CMP1 RAW track)",
            None,
        ));
    }
    Err(ImgError::malformed(
        "CR3 container contains no CRAW/CMP1 RAW track",
        None,
    ))
}

fn resolve_track_payload(
    track: &TrackInfo,
    ctbo: &BTreeMap<u32, (u64, u64)>,
) -> ImgResult<(u64, u64)> {
    if let (Some(off), Some(sz)) = (track.sample_offset, track.sample_size) {
        return Ok((off, sz));
    }
    if let Some(tid) = track.track_id
        && let Some(&(off, sz)) = ctbo.get(&tid)
    {
        return Ok((
            track.sample_offset.unwrap_or(off),
            track.sample_size.unwrap_or(sz),
        ));
    }
    Err(ImgError::malformed(
        "CR3 RAW track missing stco/co64 + stsz (or matching CTBO entry)",
        None,
    ))
}

#[derive(Clone, Copy)]
struct CrxBandDesc {
    offset: u64,
    size: u32,
    pad: u16,
    q_mult: u32,
    q_base: i32,
}

#[derive(Clone, Copy)]
struct CrxPlaneDesc {
    offset: u64,
    size: u64,
    bands: [CrxBandDesc; MAX_CRX_BANDS],
}

struct CrxTileDesc {
    tx: u32,
    ty: u32,
    qp_offset: u64,
    qp_size: u32,
    qp_pad: u16,
    has_qp: bool,
    planes: Vec<CrxPlaneDesc>,
}

#[inline]
fn crx_qstep_v1(qr: i32) -> ImgResult<i32> {
    if !(0..36).contains(&qr) {
        return Err(ImgError::unsupported(
            format!("unsupported CRX quant parameter {qr} (expected 0..36)"),
            None,
        ));
    }
    Ok(Q_STEP_TBL[(qr % 6) as usize] >> (6 - qr / 6))
}

#[inline]
fn be16(b: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([b[i], b[i + 1]])
}

#[inline]
fn be32(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn crx_desc_bytes(cmp1: Cmp1Header) -> u64 {
    let n_tiles = u64::from(cmp1.tile_cols).saturating_mul(u64::from(cmp1.tile_rows));
    let per_tile = (core::mem::size_of::<CrxTileDesc>() as u64).saturating_add(
        u64::from(cmp1.n_planes).saturating_mul(core::mem::size_of::<CrxPlaneDesc>() as u64),
    );
    n_tiles.saturating_mul(per_tile)
}

fn parse_mdat_headers(
    hdr: &[u8],
    cmp1: Cmp1Header,
    sample_offset: u64,
    sample_size: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<CrxTileDesc>> {
    let n_tiles = (cmp1.tile_cols as usize) * (cmp1.tile_rows as usize);
    let n_planes = usize::from(cmp1.n_planes);
    let n_bands = cmp1.n_bands();
    let data_base = sample_offset + u64::from(cmp1.mdat_hdr_size);
    let data_end = sample_offset + sample_size;
    let mut pos = 0usize;
    let mut doff = data_base;
    let mut tiles = try_alloc_vec_cap(n_tiles, budget)?;
    let empty_band = CrxBandDesc {
        offset: 0,
        size: 0,
        pad: 0,
        q_mult: 0,
        q_base: 1,
    };

    for ti in 0..n_tiles {
        let th_len = cmp1.tile_hdr_bytes();
        if pos + th_len > hdr.len() {
            return Err(ImgError::malformed(
                "truncated CRX tile header",
                Some(sample_offset + pos as u64),
            ));
        }
        let mk = be16(hdr, pos);
        let hsz = be16(hdr, pos + 2);
        let (want_mk, want_hsz) = if cmp1.is_v2 {
            (CRX_V2_TILE, 16u16)
        } else {
            (CRX_V1_TILE, 8u16)
        };
        if mk != want_mk || hsz != want_hsz {
            return Err(ImgError::malformed(
                format!("invalid CRX tile header marker=0x{mk:04X} size={hsz}"),
                Some(sample_offset + pos as u64),
            ));
        }
        let tile_size = u64::from(be32(hdr, pos + 4));
        let tile_idx = usize::from(be16(hdr, pos + 8));
        if tile_idx != ti {
            return Err(ImgError::malformed(
                format!("CRX tile index mismatch: expected {ti}, got {tile_idx}"),
                Some(sample_offset + pos as u64),
            ));
        }
        let flags = be16(hdr, pos + 10);
        let (has_qp, qp_size, qp_pad) = if cmp1.is_v2 {
            if (flags & !CRX_TILE_FLAG_HAS_QP) != 0 {
                return Err(ImgError::unsupported(
                    format!("unsupported CRX v2 tile flags 0x{flags:04X}"),
                    Some(sample_offset + pos as u64),
                ));
            }
            let hq = (flags & CRX_TILE_FLAG_HAS_QP) != 0;
            let qs = be32(hdr, pos + 12);
            let qp = be16(hdr, pos + 16);
            if !hq && (qs != 0 || qp != 0) {
                return Err(ImgError::malformed(
                    "CRX v2 tile carries QP bytes without has_qp flag",
                    Some(sample_offset + pos as u64),
                ));
            }
            (hq, qs, qp)
        } else {
            if flags != 0 {
                return Err(ImgError::unsupported(
                    format!("unsupported CRX v1 tile flags 0x{flags:04X}"),
                    Some(sample_offset + pos as u64),
                ));
            }
            (false, 0, 0)
        };
        pos += th_len;

        let tile_start = doff;
        let tile_end = tile_start
            .checked_add(tile_size)
            .ok_or_else(|| ImgError::overflow("crx_tile_end", Some(tile_start), Some(tile_size)))?;
        if tile_end > data_end {
            return Err(ImgError::malformed_bounds(
                "CRX tile payload exceeds sample bounds",
                Some(tile_start),
                data_end,
                tile_end,
            ));
        }
        let qp_offset = doff;
        let qp_total = u64::from(qp_size) + u64::from(qp_pad);
        if qp_total > tile_size {
            return Err(ImgError::malformed_bounds(
                "CRX v2 QP map exceeds tile payload",
                Some(qp_offset),
                tile_size,
                qp_total,
            ));
        }
        doff += qp_total;

        let mut planes = try_alloc_vec_cap(n_planes, budget)?;
        for pi in 0..n_planes {
            let pmk = be16(hdr, pos);
            let phsz = be16(hdr, pos + 2);
            let want_pmk = if cmp1.is_v2 {
                CRX_V2_PLANE
            } else {
                CRX_V1_PLANE
            };
            if pmk != want_pmk || phsz != 8 {
                return Err(ImgError::malformed(
                    format!("invalid CRX plane header marker=0x{pmk:04X} size={phsz}"),
                    Some(sample_offset + pos as u64),
                ));
            }
            let plane_size = u64::from(be32(hdr, pos + 4));
            let pidx = usize::from(hdr[pos + 8] >> 4);
            if pidx != pi {
                return Err(ImgError::malformed(
                    format!("CRX plane index mismatch: expected {pi}, got {pidx}"),
                    Some(sample_offset + pos as u64),
                ));
            }
            pos += 12;
            let plane_start = doff;
            let plane_end = plane_start.checked_add(plane_size).ok_or_else(|| {
                ImgError::overflow("crx_plane_end", Some(plane_start), Some(plane_size))
            })?;
            if plane_end > tile_end {
                return Err(ImgError::malformed_bounds(
                    "CRX plane payload exceeds tile bounds",
                    Some(plane_start),
                    tile_end,
                    plane_end,
                ));
            }

            let mut bands = [empty_band; MAX_CRX_BANDS];
            for (bi, slot) in bands[..n_bands].iter_mut().enumerate() {
                let bmk = be16(hdr, pos);
                let bhsz = be16(hdr, pos + 2);
                let (want_bmk, want_bhsz) = if cmp1.is_v2 {
                    (CRX_V2_BAND, 16u16)
                } else {
                    (CRX_V1_BAND, 8u16)
                };
                if bmk != want_bmk || bhsz != want_bhsz {
                    return Err(ImgError::malformed(
                        format!("invalid CRX band header marker=0x{bmk:04X} size={bhsz}"),
                        Some(sample_offset + pos as u64),
                    ));
                }
                let bsz = be32(hdr, pos + 4);
                let bidx = usize::from(hdr[pos + 8] >> 4);
                if bidx != bi {
                    return Err(ImgError::malformed(
                        format!("CRX band index mismatch: expected {bi}, got {bidx}"),
                        Some(sample_offset + pos as u64),
                    ));
                }
                let (q_mult, q_base, pad) = if cmp1.is_v2 {
                    let qm = be32(hdr, pos + 8) & 0x0FFF_FFFF;
                    let qb = be32(hdr, pos + 12);
                    let pd = be16(hdr, pos + 16);
                    if qm > MAX_CRX_Q_MULT || qb > MAX_CRX_Q_BASE {
                        return Err(ImgError::unsupported(
                            format!("CRX v2 quant parameters out of range (mult={qm}, base={qb})"),
                            Some(sample_offset + pos as u64),
                        ));
                    }
                    if qm != 0 && (!has_qp || cmp1.image_levels == 0) {
                        return Err(ImgError::malformed(
                            "CRX v2 band requires QP map and wavelet levels (q_mult != 0)",
                            Some(sample_offset + pos as u64),
                        ));
                    }
                    (qm, qb as i32, pd)
                } else {
                    let qp = ((u32::from(hdr[pos + 8] & 0x0F)) << 5) | u32::from(hdr[pos + 9] >> 3);
                    let pd = be16(hdr, pos + 10);
                    if qp >= 36 {
                        return Err(ImgError::unsupported(
                            format!("unsupported CRX v1 band q_param {qp}"),
                            Some(sample_offset + pos as u64),
                        ));
                    }
                    (0, crx_qstep_v1(qp as i32)?, pd)
                };
                if u32::from(pad) > bsz {
                    return Err(ImgError::malformed_bounds(
                        "CRX band padding exceeds band size",
                        Some(sample_offset + pos as u64),
                        u64::from(bsz),
                        u64::from(pad),
                    ));
                }
                let band_end = doff
                    .checked_add(u64::from(bsz))
                    .ok_or_else(|| ImgError::overflow("crx_band_end", Some(doff), None))?;
                if band_end > plane_end {
                    return Err(ImgError::malformed_bounds(
                        "CRX band payload exceeds plane bounds",
                        Some(doff),
                        plane_end,
                        band_end,
                    ));
                }
                *slot = CrxBandDesc {
                    offset: doff,
                    size: bsz,
                    pad,
                    q_mult,
                    q_base,
                };
                doff = band_end;
                pos += cmp1.band_hdr_bytes();
            }
            if doff != plane_end {
                return Err(ImgError::malformed_bounds(
                    "CRX band sizes do not sum to plane size",
                    Some(plane_start),
                    plane_end,
                    doff,
                ));
            }
            planes.push(CrxPlaneDesc {
                offset: plane_start,
                size: plane_size,
                bands,
            });
        }
        if doff != tile_end {
            return Err(ImgError::malformed_bounds(
                "CRX plane sizes do not sum to tile size",
                Some(tile_start),
                tile_end,
                doff,
            ));
        }
        tiles.push(CrxTileDesc {
            tx: (ti as u32) % cmp1.tile_cols,
            ty: (ti as u32) / cmp1.tile_cols,
            qp_offset,
            qp_size,
            qp_pad,
            has_qp,
            planes,
        });
    }
    if doff != data_end {
        return Err(ImgError::malformed_bounds(
            "CRX tile sizes do not match sample payload length",
            Some(data_base),
            data_end,
            doff,
        ));
    }
    Ok(tiles)
}

#[inline(always)]
fn crx_pk(k: u32, u: u32) -> u32 {
    let mut nk = k - u32::from(u < ((1u32 << k) >> 1));
    let q = u >> k;
    if q > 2 {
        nk += 1;
        if q > 5 {
            nk += 1;
        }
    }
    nk.min(15)
}

#[inline(always)]
fn crx_zz(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[inline(always)]
fn crx_med(a: i32, b: i32, c: i32) -> i32 {
    let hi = a.max(b);
    let lo = a.min(b);
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a.saturating_add(b).saturating_sub(c)
    }
}

#[inline(always)]
fn crx_read_gr(br: &mut MsbBitReader<'_>, k: u32, esc: u32, esc_bits: u8) -> ImgResult<u32> {
    let (buf, left) = br.peek_buf(32);
    let z = buf.leading_zeros();
    if z < esc {
        let need = z + 1 + k;
        if need <= left {
            let rem = if k == 0 {
                0
            } else {
                ((buf << (z + 1)) >> (64 - k)) as u32
            };
            br.consume(need);
            return Ok((z << k) | rem);
        }
    }
    let z = br.read_unary_zeros(esc)?;
    if z == esc {
        br.read_bits(esc_bits)
    } else {
        Ok((z << k) | br.read_bits(k as u8)?)
    }
}

#[inline(always)]
fn crx_read_run(
    br: &mut MsbBitReader<'_>,
    x: usize,
    pw: usize,
    sp: &mut usize,
) -> ImgResult<usize> {
    if br.read_bit()? == 0 {
        return Ok(0);
    }
    let mut run = 1usize;
    while x + run < pw {
        if br.read_bit()? != 0 {
            run += 1usize << J_TABLE[*sp];
            if x + run <= pw && *sp < 31 {
                *sp += 1;
            }
            if x + run >= pw {
                return Ok(pw - x);
            }
        } else {
            let jb = J_TABLE[*sp];
            if jb > 0 {
                run += br.read_bits(jb)? as usize;
            }
            if *sp > 0 {
                *sp -= 1;
            }
            break;
        }
    }
    if x + run > pw {
        return Err(ImgError::malformed(
            "CRX run-length exceeds subband row width",
            None,
        ));
    }
    Ok(run)
}

#[inline]
fn crx_check_tail(br: &MsbBitReader<'_>, pad: u16, label: &str) -> ImgResult<()> {
    let want = usize::from(pad);
    if br.remaining_bytes() != want || !br.remaining_all_zero(want) {
        return Err(ImgError::malformed(
            format!("CRX {label} trailing padding mismatch (expected {want} zero bytes)"),
            None,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct CrxLlSpec {
    pw: usize,
    ph: usize,
    init: i32,
    use_rle: bool,
    esc: u32,
    esc_bits: u8,
    pad: u16,
}

#[inline]
fn decode_crx_ll_row(
    br: &mut MsbBitReader<'_>,
    r0: Option<&[i32]>,
    r1: &mut [i32],
    spec: CrxLlSpec,
    state: &mut (u32, u32, usize),
) -> ImgResult<()> {
    let (k, u, sp) = state;
    let pw = spec.pw;
    let init = spec.init;
    let mut x = 0usize;
    let mut ended_in_run = false;
    while x < pw {
        let (l, t, nw, ne) = if x == 0 {
            let t0 = r0.map_or(init, |r| r[0]);
            let ne0 = match r0 {
                Some(r) if pw > 1 => r[1],
                _ => t0,
            };
            (t0, t0, t0, ne0)
        } else {
            let l = r1[x - 1];
            match r0 {
                Some(r) => {
                    let t = r[x];
                    let nw = r[x - 1];
                    let ne = if x + 1 < pw { r[x + 1] } else { t };
                    let td = (i64::from(t) - i64::from(nw)).unsigned_abs();
                    let mix = ((u64::from(*u) + 2 * td) >> 1).min(u64::from(u32::MAX)) as u32;
                    *k = crx_pk(*k, mix);
                    (l, t, nw, ne)
                }
                None => {
                    *k = crx_pk(*k, *u);
                    (l, init, init, init)
                }
            }
        };
        let run = if spec.use_rle && l == t && t == ne && x + 1 < pw {
            crx_read_run(br, x, pw, sp)?
        } else {
            0
        };
        let pr = if run > 0 {
            r1[x..x + run].fill(l);
            x += run;
            if x >= pw {
                ended_in_run = true;
                break;
            }
            r0.map_or(init, |r| r[x])
        } else {
            crx_med(l, t, nw)
        };
        *u = crx_read_gr(br, *k, spec.esc, spec.esc_bits)?;
        r1[x] = pr.saturating_add(crx_zz(*u));
        x += 1;
    }
    if !ended_in_run {
        *k = crx_pk(*k, *u);
    }
    Ok(())
}

fn decode_crx_ll(src: &[u8], spec: CrxLlSpec, out: &mut [i32]) -> ImgResult<()> {
    let mut br = MsbBitReader::new(src, "CRX LL");
    let mut state = (0u32, 0u32, 0usize);
    let pw = spec.pw;
    for y in 0..spec.ph {
        let (before, after) = out.split_at_mut(y * pw);
        let r0 = (y > 0).then(|| &before[(y - 1) * pw..y * pw]);
        decode_crx_ll_row(&mut br, r0, &mut after[..pw], spec, &mut state)?;
    }
    crx_check_tail(&br, spec.pad, "LL/QP")
}

fn decode_crx_hp(src: &[u8], pw: usize, ph: usize, pad: u16, out: &mut [i32]) -> ImgResult<()> {
    let mut br = MsbBitReader::new(src, "CRX HP");
    let mut k = 0u32;
    let mut sp = 0usize;
    let mut kt = vec![0u8; pw];
    let mut kt1 = vec![0u8; pw];
    for y in 0..ph {
        let (before, after) = out.split_at_mut(y * pw);
        let r0 = (y > 0).then(|| &before[(y - 1) * pw..y * pw]);
        let r1 = &mut after[..pw];
        kt1.fill(0);
        let mut x = 0usize;
        while x < pw {
            let (l, t, ne) = if x == 0 {
                let t0 = r0.map_or(0, |r| r[0]);
                let ne0 = match r0 {
                    Some(r) if pw > 1 => r[1],
                    _ => t0,
                };
                (t0, t0, ne0)
            } else {
                let l = r1[x - 1];
                match r0 {
                    Some(r) => {
                        let t = r[x];
                        let ne = if x + 1 < pw { r[x + 1] } else { t };
                        (l, t, ne)
                    }
                    None => (l, 0, 0),
                }
            };
            let in_rle = l == 0 && t == 0 && ne == 0 && x + 1 < pw;
            if in_rle {
                let run = crx_read_run(&mut br, x, pw, &mut sp)?;
                if run > 0 {
                    r1[x..x + run].fill(0);
                    x += run;
                    if x >= pw {
                        break;
                    }
                }
            }
            let ur = crx_read_gr(&mut br, k, CRX_ESC_ZEROS, CRX_ESC_BITS)?;
            r1[x] = crx_zz(ur.saturating_add(u32::from(in_rle)));
            k = crx_pk(k, ur);
            if y > 0 && x + 1 < pw && u32::from(kt[x + 1]) >= k + 2 {
                k += 1;
            }
            kt1[x] = k as u8;
            x += 1;
        }
        std::mem::swap(&mut kt, &mut kt1);
    }
    crx_check_tail(&br, pad, "HP")
}

#[derive(Clone, Copy)]
struct CrxLevelDims {
    out_w: usize,
    out_h: usize,
    wl: usize,
    wh: usize,
    hl: usize,
    hh: usize,
}

#[derive(Clone, Copy)]
struct CrxTileOverlap {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

#[inline]
fn split_axis(n: usize, has_prev: bool, has_next: bool) -> (usize, usize, usize) {
    let nl = n.div_ceil(2) + usize::from(has_next);
    let nh = (n / 2) + usize::from(has_prev) + usize::from(has_next);
    let next_n = if has_next { (n / 2) + 1 } else { n.div_ceil(2) };
    (nl, nh, next_n)
}

/// Returns level dims indexed `0 = finest (L1) .. levels - 1 = coarsest`.
fn compute_level_dims(
    pw: usize,
    ph: usize,
    levels: usize,
    ov: CrxTileOverlap,
) -> [CrxLevelDims; MAX_CRX_LEVELS as usize] {
    let mut dims = [CrxLevelDims {
        out_w: 0,
        out_h: 0,
        wl: 0,
        wh: 0,
        hl: 0,
        hh: 0,
    }; MAX_CRX_LEVELS as usize];
    let (mut cw, mut ch) = (pw, ph);
    let (mut ow, mut oh) = (pw, ph);
    for slot in dims[..levels].iter_mut() {
        let (wl, wh, nw) = split_axis(cw, ov.left, ov.right);
        let (hl, hh, nh) = split_axis(ch, ov.top, ov.bottom);
        *slot = CrxLevelDims {
            out_w: ow,
            out_h: oh,
            wl,
            wh,
            hl,
            hh,
        };
        cw = nw;
        ch = nh;
        ow = wl;
        oh = hl;
    }
    dims
}

/// 1D inverse LeGall 5/3 lifting with optional left `h[-1]` and right `(l, h)` overlap samples.
#[inline]
fn inv53_1d(l: &[i32], h: &[i32], has_left: bool, out: &mut [i32]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if h.is_empty() {
        out[0] = l[0];
        return;
    }
    let h_off = usize::from(has_left);
    let nl = n.div_ceil(2);
    let nh = n / 2;
    let h_last = h.len() - 1;
    let even_at = |i: usize| -> i32 {
        let hp = if has_left {
            h[i.min(h_last)]
        } else if i > 0 {
            h[(i - 1).min(h_last)]
        } else {
            h[0]
        };
        let hc = h[(i + h_off).min(h_last)];
        let d = (i64::from(hp) + i64::from(hc) + 2) >> 2;
        (i64::from(l[i]) - d).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    };
    for i in 0..nl {
        out[2 * i] = even_at(i);
    }
    let extra_e = (n.is_multiple_of(2) && l.len() > nl).then(|| even_at(nl));
    for i in 0..nh {
        let e0 = out[2 * i];
        let e1 = if 2 * i + 2 < n {
            out[2 * i + 2]
        } else {
            extra_e.unwrap_or(e0)
        };
        let hi = h[(i + h_off).min(h_last)];
        let avg = (i64::from(e0) + i64::from(e1)) >> 1;
        out[2 * i + 1] =
            (i64::from(hi) + avg).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    }
}

/// 2D inverse LeGall 5/3 lifting (horizontal then vertical) using rolling row buffers.
fn inv53_2d(
    bands: (&[i32], &[i32], &[i32], &[i32]),
    d: CrxLevelDims,
    ov: CrxTileOverlap,
    out: &mut [i32],
) {
    let (ll, hl, lh, hh) = bands;
    let (w, h) = (d.out_w, d.out_h);
    if w == 0 || h == 0 {
        return;
    }
    if d.hh == 0 {
        inv53_1d(&ll[..d.wl], &hl[..d.wh], ov.left, &mut out[..w]);
        return;
    }
    let h_off = usize::from(ov.top);
    let nl = h.div_ceil(2);
    let nh = h / 2;
    let h_last = d.hh - 1;

    let mut lo = vec![0i32; w];
    let mut hi_prev = vec![0i32; w];
    let mut hi_cur = vec![0i32; w];
    let mut hi_prev_idx = usize::MAX;
    let mut hi_cur_idx = usize::MAX;

    let load_hi = |idx: usize, dst: &mut [i32]| {
        inv53_1d(
            &lh[idx * d.wl..(idx + 1) * d.wl],
            &hh[idx * d.wh..(idx + 1) * d.wh],
            ov.left,
            dst,
        );
    };

    let mut compute_even =
        |y: usize, dst: &mut [i32], hp_buf: &mut Vec<i32>, hc_buf: &mut Vec<i32>| {
            let pi = if ov.top {
                y.min(h_last)
            } else if y > 0 {
                (y - 1).min(h_last)
            } else {
                0
            };
            let ci = (y + h_off).min(h_last);
            if pi == hi_cur_idx {
                std::mem::swap(hp_buf, hc_buf);
                std::mem::swap(&mut hi_prev_idx, &mut hi_cur_idx);
            } else if pi != hi_prev_idx {
                load_hi(pi, hp_buf);
                hi_prev_idx = pi;
            }
            if ci != hi_cur_idx {
                if ci == hi_prev_idx {
                    hc_buf.copy_from_slice(hp_buf);
                } else {
                    load_hi(ci, hc_buf);
                }
                hi_cur_idx = ci;
            }
            inv53_1d(
                &ll[y * d.wl..(y + 1) * d.wl],
                &hl[y * d.wh..(y + 1) * d.wh],
                ov.left,
                &mut lo,
            );
            for x in 0..w {
                let dv = (i64::from(hp_buf[x]) + i64::from(hc_buf[x]) + 2) >> 2;
                dst[x] =
                    (i64::from(lo[x]) - dv).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
        };

    for y in 0..nl {
        compute_even(
            y,
            &mut out[2 * y * w..(2 * y + 1) * w],
            &mut hi_prev,
            &mut hi_cur,
        );
        if y > 0 {
            // `hi_prev` now holds row `((y - 1) + h_off).min(h_last)`!
            let oy = 2 * y - 1;
            let (top, rest) = out.split_at_mut(oy * w);
            let (mid, bot) = rest.split_at_mut(w);
            let e0 = &top[(oy - 1) * w..oy * w];
            let e1 = &bot[..w];
            for x in 0..w {
                let avg = (i64::from(e0[x]) + i64::from(e1[x])) >> 1;
                mid[x] = (i64::from(hi_prev[x]) + avg)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32;
            }
        }
    }
    if nh == nl {
        // Even height: emit final odd row `2 * (nl - 1) + 1`.
        let last_hi = ((nl - 1) + h_off).min(h_last);
        let oy = 2 * nl - 1;
        if d.hl > nl {
            let mut extra_e = vec![0i32; w];
            compute_even(nl, &mut extra_e, &mut hi_prev, &mut hi_cur);
            let (top, rest) = out.split_at_mut(oy * w);
            let e0 = &top[(oy - 1) * w..oy * w];
            let mid = &mut rest[..w];
            for x in 0..w {
                let avg = (i64::from(e0[x]) + i64::from(extra_e[x])) >> 1;
                mid[x] = (i64::from(hi_prev[x]) + avg)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32;
            }
        } else {
            if hi_cur_idx != last_hi {
                load_hi(last_hi, &mut hi_cur);
            }
            let (top, rest) = out.split_at_mut(oy * w);
            let e0 = &top[(oy - 1) * w..oy * w];
            let mid = &mut rest[..w];
            for x in 0..w {
                mid[x] = hi_cur[x].saturating_add(e0[x]);
            }
        }
    }
}

struct QpMap {
    w: usize,
    h: usize,
    vals: Vec<i32>,
}

fn dequant_band(
    buf: &mut [i32],
    bw: usize,
    bh: usize,
    level_1based: usize, // 1 = finest, 2 = mid, 3 = coarsest
    band: CrxBandDesc,
    qp: Option<&QpMap>,
) -> ImgResult<()> {
    if band.q_mult == 0 {
        if band.q_base != 1 {
            let s = band.q_base;
            for v in buf.iter_mut() {
                *v = v.saturating_mul(s);
            }
        }
        return Ok(());
    }
    let Some(qp) = qp else {
        return Err(ImgError::malformed(
            "CRX v2 band requires QP map (q_mult != 0)",
            Some(band.offset),
        ));
    };
    let qm = i64::from(band.q_mult);
    let qb = i64::from(band.q_base);
    let x_shift = 3 - level_1based.min(3); // L1: 2, L2: 1, L3: 0
    let y_span = 1usize << (level_1based.min(3) - 1); // L1: 1, L2: 2, L3: 4
    let mut step_row = vec![0i32; qp.w];
    for y in 0..bh {
        let y0 = (y * y_span).min(qp.h - 1);
        let y1 = (y0 + y_span).min(qp.h);
        let cnt = (y1 - y0) as i32;
        for (qx, slot) in step_row.iter_mut().enumerate() {
            let qv = if cnt == 1 {
                qp.vals[y0 * qp.w + qx]
            } else {
                let mut s = 0i64;
                for yy in y0..y1 {
                    s += i64::from(qp.vals[yy * qp.w + qx]);
                }
                (s / i64::from(cnt)) as i32
            };
            let qs = i64::from(crx_qstep_v1(qv.saturating_add(4))?);
            *slot = (((qs * qm) >> 3) + qb) as i32;
        }
        let row = &mut buf[y * bw..(y + 1) * bw];
        for (x, v) in row.iter_mut().enumerate() {
            let qx = (x >> x_shift).min(qp.w - 1);
            *v = v.saturating_mul(step_row[qx]);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct PlaneJob {
    tile_hit_idx: usize,
    plane_idx: usize,
    pw: usize,
    ph: usize,
    ov: CrxTileOverlap,
    /// Intersecting plane-local coordinates `[px0..px1) × [py0..py1)`.
    px0: usize,
    px1: usize,
    py0: usize,
    py1: usize,
    /// Tile origin in sensor coordinates.
    tile_sx: usize,
    tile_sy: usize,
}

fn decode_plane_into(
    raw: &[u8],
    plane: &CrxPlaneDesc,
    cmp1: Cmp1Header,
    job: PlaneJob,
    qp: Option<&QpMap>,
    dst: &mut [u16],
) -> ImgResult<()> {
    let bits = cmp1.bit_depth.bits();
    let init = 1i32 << (bits - 1);
    let max_val = (1i32 << bits) - 1;
    let out_w = job.px1 - job.px0;
    let band_slice = |b: CrxBandDesc| -> &[u8] {
        let s = (b.offset - plane.offset) as usize;
        &raw[s..s + b.size as usize]
    };

    if cmp1.image_levels == 0 {
        let b0 = plane.bands[0];
        let spec = CrxLlSpec {
            pw: job.pw,
            ph: job.ph,
            init,
            use_rle: true,
            esc: CRX_ESC_ZEROS,
            esc_bits: CRX_ESC_BITS,
            pad: b0.pad,
        };
        let mut br = MsbBitReader::new(band_slice(b0), "CRX LL");
        let mut state = (0u32, 0u32, 0usize);
        let mut prev = vec![0i32; job.pw];
        let mut cur = vec![0i32; job.pw];
        for y in 0..job.py1 {
            let r0 = (y > 0).then_some(prev.as_slice());
            decode_crx_ll_row(&mut br, r0, &mut cur, spec, &mut state)?;
            if y >= job.py0 {
                let drow = &mut dst[(y - job.py0) * out_w..(y - job.py0 + 1) * out_w];
                for (dx, &v) in cur[job.px0..job.px1].iter().enumerate() {
                    if b0.q_base == 1 && b0.q_mult == 0 {
                        if v < 0 || v > max_val {
                            return Err(ImgError::malformed(
                                format!("CRX lossless sample {v} out of range 0..={max_val}"),
                                Some(b0.offset),
                            ));
                        }
                        drow[dx] = v as u16;
                    } else {
                        drow[dx] = v.saturating_mul(b0.q_base).clamp(0, max_val) as u16;
                    }
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        if job.py1 == job.ph {
            crx_check_tail(&br, b0.pad, "LL")?;
        }
        return Ok(());
    }

    let levels = usize::from(cmp1.image_levels);
    let dims = compute_level_dims(job.pw, job.ph, levels, job.ov);
    let coarsest = dims[levels - 1];
    let b0 = plane.bands[0];
    let mut ll = vec![0i32; coarsest.wl * coarsest.hl];
    decode_crx_ll(
        band_slice(b0),
        CrxLlSpec {
            pw: coarsest.wl,
            ph: coarsest.hl,
            init,
            use_rle: true,
            esc: CRX_ESC_ZEROS,
            esc_bits: CRX_ESC_BITS,
            pad: b0.pad,
        },
        &mut ll,
    )?;
    dequant_band(&mut ll, coarsest.wl, coarsest.hl, levels, b0, qp)?;

    for step in 0..levels {
        let lv_idx = levels - 1 - step; // coarsest -> finest (0)
        let d = dims[lv_idx];
        let bi_base = 1 + 3 * step;
        let b_hl = plane.bands[bi_base];
        let b_lh = plane.bands[bi_base + 1];
        let b_hh = plane.bands[bi_base + 2];

        let mut hl = vec![0i32; d.wh * d.hl];
        let mut lh = vec![0i32; d.wl * d.hh];
        let mut hh = vec![0i32; d.wh * d.hh];
        decode_crx_hp(band_slice(b_hl), d.wh, d.hl, b_hl.pad, &mut hl)?;
        decode_crx_hp(band_slice(b_lh), d.wl, d.hh, b_lh.pad, &mut lh)?;
        decode_crx_hp(band_slice(b_hh), d.wh, d.hh, b_hh.pad, &mut hh)?;

        let lv1 = lv_idx + 1;
        dequant_band(&mut hl, d.wh, d.hl, lv1, b_hl, qp)?;
        dequant_band(&mut lh, d.wl, d.hh, lv1, b_lh, qp)?;
        dequant_band(&mut hh, d.wh, d.hh, lv1, b_hh, qp)?;

        let mut next = vec![0i32; d.out_w * d.out_h];
        inv53_2d((&ll, &hl, &lh, &hh), d, job.ov, &mut next);
        ll = next;
    }

    let is_lossless = plane.bands[..cmp1.n_bands()]
        .iter()
        .all(|b| b.q_mult == 0 && b.q_base == 1);
    for y in job.py0..job.py1 {
        let srow = &ll[y * job.pw + job.px0..y * job.pw + job.px1];
        let drow = &mut dst[(y - job.py0) * out_w..(y - job.py0 + 1) * out_w];
        for (slot, &v) in drow.iter_mut().zip(srow.iter()) {
            if is_lossless && (v < 0 || v > max_val) {
                return Err(ImgError::malformed(
                    format!("CRX lossless sample {v} out of range 0..={max_val}"),
                    Some(plane.offset),
                ));
            }
            *slot = v.clamp(0, max_val) as u16;
        }
    }
    Ok(())
}

fn plane_roi_range(t0: usize, i0: usize, i1: usize, stride: usize, phase: usize) -> (usize, usize) {
    let l0 = i0 - t0;
    let l1 = i1 - t0;
    if stride == 1 {
        return (l0, l1);
    }
    let first = if (l0 & 1) == phase { l0 } else { l0 + 1 };
    if first >= l1 {
        return (0, 0);
    }
    let last = l1 - 1;
    let last = if (last & 1) == phase { last } else { last - 1 };
    (first / 2, last / 2 + 1)
}

fn scatter_plane(buf: &[u16], job: PlaneJob, n_planes: u8, sroi: Region, out: &mut [u16]) {
    let rw = sroi.w as usize;
    let sx0 = sroi.x as usize;
    let sy0 = sroi.y as usize;
    let pw_out = job.px1 - job.px0;
    if n_planes == 1 {
        let dx = job.tile_sx + job.px0 - sx0;
        let dy = job.tile_sy + job.py0 - sy0;
        for r in 0..(job.py1 - job.py0) {
            let d0 = (dy + r) * rw + dx;
            out[d0..d0 + pw_out].copy_from_slice(&buf[r * pw_out..(r + 1) * pw_out]);
        }
    } else {
        let py_phase = job.plane_idx >> 1;
        let px_phase = job.plane_idx & 1;
        let dx0 = job.tile_sx + 2 * job.px0 + px_phase - sx0;
        let dy0 = job.tile_sy + 2 * job.py0 + py_phase - sy0;
        for r in 0..(job.py1 - job.py0) {
            let srow = &buf[r * pw_out..(r + 1) * pw_out];
            let drow = &mut out[(dy0 + 2 * r) * rw..(dy0 + 2 * r + 1) * rw];
            for (c, &v) in srow.iter().enumerate() {
                drow[dx0 + 2 * c] = v;
            }
        }
    }
}

fn decode_region(
    dctx: DecodeCtx<'_>,
    meta: &CameraRawMetadata,
    plan: &Cr3Plan,
    roi: Region,
) -> ImgResult<RawMosaicBuffer> {
    let cmp1 = plan.cmp1;
    let (cl, ct) = plan.crop.map_or((0, 0), |c| (c.left, c.top));
    let sroi = Region {
        x: cl + roi.x,
        y: ct + roi.y,
        w: roi.w,
        h: roi.h,
    };
    let out_bytes = check_mosaic_bytes(roi.w, roi.h, dctx.budget)?;
    let hdr_len = u64::from(cmp1.mdat_hdr_size);
    dctx.budget.check_metadata_bytes(hdr_len)?;
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(hdr_len))?;
    let desc_bytes = crx_desc_bytes(cmp1);
    dctx.budget
        .check_alloc_bytes(hdr_len.saturating_add(desc_bytes))?;
    let hdr = read_chunk_bytes(dctx.source, plan.sample_offset, hdr_len, dctx.budget)?;
    let tiles = parse_mdat_headers(
        &hdr,
        cmp1,
        plan.sample_offset,
        plan.sample_size,
        dctx.budget,
    )?;
    drop(hdr);

    let tx_lo = sroi.x / cmp1.tile_width;
    let tx_hi = sroi.x_end().div_ceil(cmp1.tile_width).min(cmp1.tile_cols);
    let ty_lo = sroi.y / cmp1.tile_height;
    let ty_hi = sroi.y_end().div_ceil(cmp1.tile_height).min(cmp1.tile_rows);
    let max_hits = (tx_hi.saturating_sub(tx_lo) as usize) * (ty_hi.saturating_sub(ty_lo) as usize);
    let max_jobs = max_hits * usize::from(cmp1.n_planes);
    let hit_bytes = (max_hits as u64).saturating_mul(
        (core::mem::size_of::<(&CrxTileDesc, usize, usize)>()
            + core::mem::size_of::<Option<QpMap>>()) as u64,
    );
    let jobs_bytes = (max_jobs as u64).saturating_mul(core::mem::size_of::<PlaneJob>() as u64);
    let meta_live = desc_bytes
        .saturating_add(hit_bytes)
        .saturating_add(jobs_bytes);
    dctx.budget
        .check_alloc_bytes(out_bytes.saturating_add(meta_live))?;

    let stride = if cmp1.n_planes == 4 { 2usize } else { 1usize };
    let mut hit_tiles: Vec<(&CrxTileDesc, usize, usize)> =
        try_alloc_vec_cap(max_hits, dctx.budget)?;
    let mut jobs: Vec<PlaneJob> = try_alloc_vec_cap(max_jobs, dctx.budget)?;
    let mut roi_payload = hdr_len;

    for t in &tiles {
        let tx0 = t.tx * cmp1.tile_width;
        let ty0 = t.ty * cmp1.tile_height;
        let tw = cmp1.tile_width.min(cmp1.f_width - tx0);
        let th = cmp1.tile_height.min(cmp1.f_height - ty0);
        let ix0 = tx0.max(sroi.x);
        let ix1 = (tx0 + tw).min(sroi.x_end());
        let iy0 = ty0.max(sroi.y);
        let iy1 = (ty0 + th).min(sroi.y_end());
        if ix0 >= ix1 || iy0 >= iy1 {
            continue;
        }
        let pw = (tw as usize) / stride;
        let ph = (th as usize) / stride;
        let ov = CrxTileOverlap {
            left: cmp1.has_tile_cols && t.tx > 0,
            right: cmp1.has_tile_cols && t.tx + 1 < cmp1.tile_cols,
            top: cmp1.has_tile_rows && t.ty > 0,
            bottom: cmp1.has_tile_rows && t.ty + 1 < cmp1.tile_rows,
        };
        let hit_idx = hit_tiles.len();
        hit_tiles.push((t, pw, ph));
        if t.has_qp {
            roi_payload = roi_payload
                .saturating_add(u64::from(t.qp_size))
                .saturating_add(u64::from(t.qp_pad));
        }
        for (pi, plane) in t.planes.iter().enumerate().take(usize::from(cmp1.n_planes)) {
            let (px0, px1) =
                plane_roi_range(tx0 as usize, ix0 as usize, ix1 as usize, stride, pi & 1);
            let (py0, py1) =
                plane_roi_range(ty0 as usize, iy0 as usize, iy1 as usize, stride, pi >> 1);
            if px0 >= px1 || py0 >= py1 {
                continue;
            }
            roi_payload = roi_payload.saturating_add(plane.size);
            jobs.push(PlaneJob {
                tile_hit_idx: hit_idx,
                plane_idx: pi,
                pw,
                ph,
                ov,
                px0,
                px1,
                py0,
                py1,
                tile_sx: tx0 as usize,
                tile_sy: ty0 as usize,
            });
        }
    }
    dctx.budget
        .check_bytes_read(dctx.already_read.saturating_add(roi_payload))?;

    // Decode per-tile QP maps for intersecting CRX v2 tiles.
    let mut qp_maps: Vec<Option<QpMap>> = try_alloc_vec_cap(hit_tiles.len(), dctx.budget)?;
    let mut qp_live = 0u64;
    for &(t, pw, ph) in &hit_tiles {
        if !t.has_qp {
            qp_maps.push(None);
            continue;
        }
        let qw = pw.div_ceil(8);
        let qh = ph.div_ceil(2);
        let q_bytes = (qw as u64).saturating_mul(qh as u64).saturating_mul(4);
        qp_live = qp_live.saturating_add(q_bytes);
        let qp_read = u64::from(t.qp_size).saturating_add(u64::from(t.qp_pad));
        dctx.budget.check_alloc_bytes(
            out_bytes
                .saturating_add(meta_live)
                .saturating_add(qp_live)
                .saturating_add(qp_read),
        )?;
        let raw = read_chunk_bytes(dctx.source, t.qp_offset, qp_read, dctx.budget)?;
        let mut vals = try_alloc_vec_filled(qw * qh, 0i32, dctx.budget)?;
        decode_crx_ll(
            &raw,
            CrxLlSpec {
                pw: qw,
                ph: qh,
                init: 0,
                use_rle: false,
                esc: CRX_QP_ESC_ZEROS,
                esc_bits: CRX_QP_ESC_BITS,
                pad: t.qp_pad,
            },
            &mut vals,
        )?;
        qp_maps.push(Some(QpMap { w: qw, h: qh, vals }));
    }

    let max_job_scratch = jobs
        .iter()
        .map(|j| {
            let p_sz = hit_tiles[j.tile_hit_idx].0.planes[j.plane_idx].size;
            let dst_sz = ((j.px1 - j.px0) as u64) * ((j.py1 - j.py0) as u64) * 2;
            let work = if cmp1.image_levels == 0 {
                (j.pw as u64) * 8
            } else {
                // Subbands (ll+hl+lh+hh) + output `next` i32 plane at finest level (~8 B/px).
                ((j.pw + 4) as u64) * ((j.ph + 4) as u64) * 8
            };
            p_sz.saturating_add(dst_sz).saturating_add(work)
        })
        .max()
        .unwrap_or(0);
    let base_live = out_bytes.saturating_add(meta_live).saturating_add(qp_live);
    let workers = if dctx.source.is_seekable() {
        dctx.exec
            .active_workers(jobs.len(), base_live, max_job_scratch, dctx.budget)
    } else {
        1
    };
    dctx.budget.check_alloc_bytes(
        base_live.saturating_add(max_job_scratch.saturating_mul(workers as u64)),
    )?;

    let mut out = try_alloc_vec_filled(alloc_px_count(out_bytes)?, 0u16, dctx.budget)?;
    if workers > 1
        && let Some(exec_fn) = dctx.exec.executor
    {
        for chunk in jobs.chunks(workers) {
            let mut bufs: Vec<Vec<u16>> = Vec::with_capacity(chunk.len());
            for j in chunk {
                bufs.push(try_alloc_vec_filled(
                    (j.px1 - j.px0) * (j.py1 - j.py0),
                    0u16,
                    dctx.budget,
                )?);
            }
            {
                let mut slices: Vec<&mut [u16]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
                exec_fn(&mut slices, &|i, dst| {
                    let j = chunk[i];
                    let plane = &hit_tiles[j.tile_hit_idx].0.planes[j.plane_idx];
                    let raw = read_chunk_bytes(dctx.source, plane.offset, plane.size, dctx.budget)?;
                    decode_plane_into(&raw, plane, cmp1, j, qp_maps[j.tile_hit_idx].as_ref(), dst)
                })?;
            }
            for (buf, &j) in bufs.iter().zip(chunk.iter()) {
                scatter_plane(buf, j, cmp1.n_planes, sroi, &mut out);
            }
        }
    } else {
        let mut pbuf = Vec::new();
        for &j in &jobs {
            let need = (j.px1 - j.px0) * (j.py1 - j.py0);
            if need > pbuf.len() && pbuf.try_reserve(need - pbuf.len()).is_err() {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    dctx.budget.max_live_bytes,
                    (need as u64).saturating_mul(2),
                ));
            }
            pbuf.resize(need, 0u16);
            let plane = &hit_tiles[j.tile_hit_idx].0.planes[j.plane_idx];
            let raw = read_chunk_bytes(dctx.source, plane.offset, plane.size, dctx.budget)?;
            decode_plane_into(
                &raw,
                plane,
                cmp1,
                j,
                qp_maps[j.tile_hit_idx].as_ref(),
                &mut pbuf,
            )?;
            scatter_plane(&pbuf, j, cmp1.n_planes, sroi, &mut out);
        }
    }

    let (seek_tier, tile_grid) = if cmp1.tile_cols > 1 || cmp1.tile_rows > 1 {
        (
            SeekTier::TierATile2D,
            Some((cmp1.tile_cols, cmp1.tile_rows)),
        )
    } else {
        (SeekTier::TierCSequential, None)
    };
    if roi.x == 0 && roi.y == 0 && roi.w == meta.width && roi.h == meta.height {
        return build_mosaic(meta, out, seek_tier, tile_grid);
    }
    let mut roi_meta = meta.clone();
    roi_meta.width = roi.w;
    roi_meta.height = roi.h;
    roi_meta.cfa_pattern = shift_bayer_pattern(plan.sensor_cfa, sroi.x, sroi.y)?;
    roi_meta.estimated_live_bytes = u64::from(roi.w)
        .saturating_mul(u64::from(roi.h))
        .saturating_mul(2);
    build_mosaic(&roi_meta, out, seek_tier, tile_grid)
}

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: Cr3Plan,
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
    plan: &Cr3Plan,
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

    #[test]
    fn crx_qstep_fails_closed_and_desc_budget_charged_pre_read() {
        for qr in 0..36 {
            assert!(crx_qstep_v1(qr).is_ok());
        }
        for bad in [i32::MIN, -5, -1, 36, 37, 100, i32::MAX] {
            assert!(matches!(
                crx_qstep_v1(bad),
                Err(ImgError::UnsupportedFeature { .. })
            ));
        }

        let band = CrxBandDesc {
            offset: 16,
            size: 8,
            pad: 0,
            q_mult: 8,
            q_base: 1,
        };
        let mut buf = [10i32; 4];
        assert!(matches!(
            dequant_band(&mut buf, 2, 2, 1, band, None),
            Err(ImgError::MalformedContainer { .. })
        ));
        for bad_qv in [-5, 32, 100] {
            let qp = QpMap {
                w: 1,
                h: 1,
                vals: vec![bad_qv],
            };
            assert!(matches!(
                dequant_band(&mut buf, 2, 2, 1, band, Some(&qp)),
                Err(ImgError::UnsupportedFeature { .. })
            ));
        }

        // 256x256 4-plane CRX header (~7.08 MiB) must fail an 8 MiB live budget
        // because descriptors alone exceed 60 MiB, and must fail a tight metadata
        // budget before reading from the empty source.
        let cmp1 = Cmp1Header {
            is_v2: false,
            f_width: 512,
            f_height: 512,
            tile_width: 2,
            tile_height: 2,
            tile_cols: 256,
            tile_rows: 256,
            bit_depth: BitDepth::B14,
            n_planes: 4,
            cfa_pattern: CfaPattern::Rggb,
            enc_type: 0,
            image_levels: 0,
            has_tile_cols: false,
            has_tile_rows: false,
            mdat_hdr_size: 65_536 * 108,
        };
        assert!(crx_desc_bytes(cmp1) > 60 * 1024 * 1024);
        let plan = Cr3Plan {
            cmp1,
            sample_offset: 0,
            sample_size: u64::from(cmp1.mdat_hdr_size),
            crop: None,
            sensor_cfa: CfaPattern::Rggb,
        };
        let meta = CameraRawMetadata {
            format: CameraRawFormat::Cr3,
            width: 512,
            height: 512,
            bit_depth: BitDepth::B14,
            cfa_pattern: CfaPattern::Rggb,
            xtrans_pattern: None,
            compression: COMPRESSION_CRX_BASE,
            make: None,
            model: None,
            unique_camera_model: None,
            orientation: None,
            black_level: None,
            white_level: None,
            as_shot_neutral: None,
            color_matrix_1: None,
            calibration_illuminant1: None,
            active_area: None,
            default_crop: None,
            serial_number: None,
            color_space: None,
            lens_info: None,
            contrast_curve: None,
            dynamic_range: None,
            estimated_live_bytes: 512 * 512 * 2,
            metadata_bytes: 0,
            frames: 1,
            chunks_inspected: 1,
        };
        let empty = SliceSource::new(&[]);
        let tight_live = ResourceBudget {
            max_live_bytes: 8 * 1024 * 1024,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_roi(&empty, &meta, &plan, (0, 0, 2, 2), 0, &tight_live),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        let tight_meta = ResourceBudget {
            max_metadata_bytes: 1024 * 1024,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            decode_roi(&empty, &meta, &plan, (0, 0, 2, 2), 0, &tight_meta),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ));
    }
}
