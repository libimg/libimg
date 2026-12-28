//! Clean-room Canon CR3 (ISOBMFF `'crx '`) container inspector and lossless CRX decoder.
//!
//! Built on the shared [`libimg_io::isobmff`] container brick (`read_box_span_at`,
//! `for_each_box`, `parse_ftyp`, `ftyp_brand_slice`, `read_full_box`, `parse_hdlr`,
//! `parse_meta_box`) and `TiffReaderCtx` for embedded `CMT1..CMT4` TIFF IFDs.
//!
//! Supports:
//! - `ftyp` sniffing for major brand `'crx '` (or `'isom'` with compatible brand `'crx '`).
//! - Seek-efficient top-level box scanning: reads only `ftyp`, `moov`, and optional
//!   `meta` (validated for `iref` cycles); skips `uuid` (XMP/`PRVW` previews),
//!   `free`/`skip`, and `mdat` payloads during preflight.
//! - Canon metadata `uuid` (`85c0b687-820f-11e0-8111-f4ce462b6a48`) inside `moov`:
//!   - `CTBO` track/box offset table (`count: u32` + `count × (index: u32, offset: u64, length: u64)`).
//!   - `CMT1` (IFD0), `CMT2` (EXIF), `CMT3` (MakerNote, including optional `0x00E0`
//!     `SensorInfo` crop validation), and `CMT4` (GPS) classic TIFF IFDs via `TiffReaderCtx`.
//!   - `CNCV`, `CCTP`, and `THMB` embedded thumbnail boxes (bounds-checked and skipped).
//! - `trak`/`mdia`/`minf`/`stbl` (`stsd`, `stsz`, `stco`/`co64`) track selection:
//!   - Skips embedded JPEG/HEVC/AVC/AV1 preview tracks (`CRAW` with `JPEG`/`HEVC`
//!     child box, or `jpeg`/`hvc1`/`hev1`/`avc1`/`av01` sample entries) and `CTMD`
//!     metadata tracks; selects the largest-area lossless `CRAW`+`CMP1` RAW track,
//!     and rejects preview-only or lossy-only (`enc_type == 3`) containers with
//!     [`ImgError::UnsupportedFeature`].
//! - Clean-room lossless `CMP1` + CRX tile/plane/band profile (big-endian):
//!   - `CMP1` body (`>= 32` bytes): `version: u16` (`0x0100` or `0x0200`),
//!     `header_size: u16` (`32..=body.len()`), `f_width: u32`, `f_height: u32`,
//!     `tile_width: u32`, `tile_height: u32`, `n_bits: u8` (`8..=16`),
//!     `(n_planes << 4) | cfa_layout` (`n_planes` in `{1, 4}`, `cfa_layout`
//!     `0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR`), `(enc_type << 4) | image_levels`
//!     (`enc_type` `0` direct lossless or `1` reversible 4-plane Bayer color
//!     decorrelation; `image_levels` `0..=3`), `tile_flags: u8` (bits 7/6
//!     `has_tile_cols`/`has_tile_rows`, low 6 bits `0`), `mdat_hdr_size: u32`,
//!     `reserved: u32`.
//!   - Sequential 12-byte headers inside `mdat` at `sample_offset + mdat_hdr_size`:
//!     tile `0xFF01` (`hdr_size=8, tile_index: u16, flags=0, tile_size: u32`),
//!     plane `0xFF02` (`hdr_size=8, plane_index: u8, reserved=0, flags=0, plane_size: u32`),
//!     subband `0xFF03` (`hdr_size=8, band_index: u8, band_param: u8 (0..=15),
//!     quant_value: u16 (0|1 lossless), band_size: u32`).
//!   - Table-free MSB-first adaptive Golomb-Rice coding (unary-24 zero-prefix with
//!     24-bit unsigned escape, zigzag signed mapping, running `(acc, cnt)` Rice `k`
//!     adaptation halved at `cnt == 64`), 2D MED prediction on `LL`, zero-predicted
//!     detail bands (`HL`, `LH`, `HH`), exact byte exhaustion (`0..=7` trailing zero
//!     padding bits), and reversible 2D LeGall 5/3 integer lifting wavelet synthesis
//!     for `image_levels` `1..=3`. Lossy/quantized (`quant_value > 1`, `enc_type == 3`)
//!     and unknown versions/flags return [`ImgError::UnsupportedFeature`]; like the
//!     clean-room ORF profile, no real camera `.cr3` asset is currently included in
//!     `corpus.lock.toml`, and interoperability against real proprietary Canon CRX
//!     camera firmware bitstreams has not yet been verified.
//! - Seekable ROI decoding ([`decode_roi`]): scans only 12-byte `0xFF01` tile headers,
//!   skips non-intersecting tile payloads without reading them, stops after the last
//!   intersecting tile row, and shifts the Bayer CFA phase for odd `(x, y)`.

use std::collections::BTreeMap;

use libimg_core::{
    BitDepth, BudgetKind, CfaPattern, ImgError, ImgResult, IoErrorKind, ResourceBudget, SeekTier,
};
use libimg_io::container::parse_tiff_header;
use libimg_io::isobmff::{
    BoxHeader, for_each_box, ftyp_brand_slice, guard_from_budget, parse_ftyp, parse_hdlr,
    parse_meta_box, read_box_span_at, read_full_box,
};
use libimg_io::{ByteSource, CycleGuard, SafeCursor, SliceSource};

use crate::dng::{TiffReaderCtx, read_chunk_bytes};
use crate::unpack::{
    RawMosaicBuffer, shift_bayer_pattern, try_alloc_vec_cap, try_alloc_vec_filled,
};

use super::{
    CachedSpanSource, CameraRawFormat, CameraRawMetadata, CommonMeta, CropRect, MsbBitReader,
    RATIO_CHECK_MIN_BYTES, RawPlan, RawPlanKind, build_mosaic, check_mosaic_bytes,
    read_common_meta, validate_bit_depth,
};

/// Canon CR3 metadata UUID (`85c0b687-820f-11e0-8111-f4ce462b6a48`).
const CANON_META_UUID: [u8; 16] = [
    0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48,
];

/// Canon MakerNote `SensorInfo` tag inside `CMT3`.
const TAG_CANON_SENSOR_INFO: u16 = 0x00E0;

/// FourCC-derived numeric compression identifier reported on [`CameraRawMetadata::compression`].
const COMPRESSION_CRX_BASE: u32 = u32::from_be_bytes(*b"CRX0");

const MAX_FTYP_BYTES: u64 = 4096;
const MAX_CR3_MOOV_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CRX_TILES: u64 = 65_536;
const MAX_CRX_LEVELS: u8 = 3;
const CRX_HDR_LEN: usize = 12;
const CRX_MARKER_TILE: u16 = 0xFF01;
const CRX_MARKER_PLANE: u16 = 0xFF02;
const CRX_MARKER_BAND: u16 = 0xFF03;
const RICE_UNARY_ESCAPE: u32 = 24;
const RICE_ESCAPE_BITS: u8 = 24;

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
    mdat_hdr_size: u32,
}

pub(super) struct Cr3Plan {
    cmp1: Cmp1Header,
    /// Offset of the first `0xFF01` tile header (`sample_offset + mdat_hdr_size`).
    tiles_offset: u64,
    /// Total byte length of all sequential `0xFF01` tiles.
    tiles_len: u64,
    /// Optional validated `SensorInfo` crop applied to `(f_width, f_height)`.
    crop: Option<CropRect>,
    /// Uncropped sensor CFA pattern (before `crop` shift).
    sensor_cfa: CfaPattern,
}

impl Cr3Plan {
    #[inline]
    pub(super) const fn payload_bytes(&self) -> u64 {
        self.tiles_len
    }
}

#[derive(Default)]
struct ParsedMeta {
    make: Option<String>,
    model: Option<String>,
    unique_camera_model: Option<String>,
    orientation: Option<u16>,
    black_level: Option<[f32; 4]>,
    white_level: Option<[f32; 4]>,
    as_shot_neutral: Option<[f32; 3]>,
    color_matrix_1: Option<[[f32; 3]; 3]>,
    calibration_illuminant1: Option<u16>,
    sensor_crop: Option<[u32; 4]>, // [left, top, right_excl, bottom_excl]
}

impl ParsedMeta {
    fn merge_missing(&mut self, c: CommonMeta) {
        if self.make.is_none() {
            self.make = c.make;
        }
        if self.model.is_none() {
            self.model = c.model;
        }
        if self.unique_camera_model.is_none() {
            self.unique_camera_model = c.unique_camera_model;
        }
        if self.orientation.is_none() {
            self.orientation = c.orientation;
        }
        if self.black_level.is_none() {
            self.black_level = c.black_level;
        }
        if self.white_level.is_none() {
            self.white_level = c.white_level;
        }
        if self.as_shot_neutral.is_none() {
            self.as_shot_neutral = c.as_shot_neutral;
        }
        if self.color_matrix_1.is_none() {
            self.color_matrix_1 = c.color_matrix_1;
        }
        if self.calibration_illuminant1.is_none() {
            self.calibration_illuminant1 = c.calibration_illuminant1;
        }
    }
}

#[derive(Default)]
struct TrackInfo {
    track_id: Option<u32>,
    cmp1: Option<Cmp1Header>,
    is_preview: bool,
    is_lossy_raw: bool,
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
                // In prefix preflight mode, stop cleanly once `moov` and `mdat` are known.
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
            b"mdat" => {
                mdat_spans.push((span.body_offset, span.body_len));
            }
            _ => {
                // Skip `uuid` (XMP/PRVW), `free`, `skip`, `wide`, etc. without reading payload.
            }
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
    let state =
        moov_state.ok_or_else(|| ImgError::malformed("CR3 container missing moov box", Some(0)))?;
    if mdat_spans.is_empty() {
        return Err(ImgError::malformed("CR3 container missing mdat box", None));
    }

    let selected = select_raw_track(&state.tracks)?;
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

    let hdr_skip = u64::from(cmp1.mdat_hdr_size);
    if sample_size <= hdr_skip {
        return Err(ImgError::malformed_bounds(
            "CR3 CMP1 mdat_hdr_size leaves no tile payload bytes",
            Some(sample_offset),
            hdr_skip.saturating_add(1),
            sample_size,
        ));
    }
    let tiles_offset = sample_offset + hdr_skip;
    let tiles_len = sample_size - hdr_skip;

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
    let min_tiles_bytes = tile_count
        .checked_mul(CRX_HDR_LEN as u64)
        .ok_or_else(|| ImgError::overflow("cr3_min_tiles_bytes", None, None))?;
    if tiles_len < min_tiles_bytes {
        return Err(ImgError::malformed_bounds(
            "CR3 RAW payload shorter than declared tile headers",
            Some(tiles_offset),
            min_tiles_bytes,
            tiles_len,
        ));
    }

    let sensor_bytes = check_mosaic_bytes(cmp1.f_width, cmp1.f_height, budget)?;
    if sensor_bytes > RATIO_CHECK_MIN_BYTES {
        budget.check_decompressed_ratio(tiles_len, sensor_bytes)?;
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
        black_level: state.meta.black_level,
        white_level: state.meta.white_level,
        as_shot_neutral: state.meta.as_shot_neutral,
        color_matrix_1: state.meta.color_matrix_1,
        calibration_illuminant1: state.meta.calibration_illuminant1,
        active_area: None,
        default_crop: None,
        serial_number: None,
        color_space: None,
        lens_info: None,
        contrast_curve: None,
        dynamic_range: None,
        estimated_live_bytes: out_bytes,
        metadata_bytes,
        frames: 1,
        chunks_inspected,
    };

    Ok(RawPlan {
        metadata,
        kind: RawPlanKind::Cr3(Cr3Plan {
            cmp1,
            tiles_offset,
            tiles_len,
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
        // `CNCV`, `CCTP`, `THMB` (embedded JPEG thumbnail), and unknown vendor metadata boxes.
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
        // GPS IFD: structurally validated above; no sensor/colorimetric tags live here.
        return Ok(());
    }
    // CMT3 uses Canon's MakerNote tag namespace, which can collide with standard TIFF
    // tag IDs (e.g. 0x010F/0x0110/0x0112), so only extract common TIFF metadata from CMT1/CMT2.
    if &bx.fourcc != b"CMT3" {
        let common = read_common_meta(&ctx, &ifd, &ifd)?;
        meta.merge_missing(common);
    }
    if &bx.fourcc == b"CMT3"
        && let Some(entry) = ifd.raw_tags.get(&TAG_CANON_SENSOR_INFO)
    {
        let vals = ctx.read_tag_u64_vec(entry)?;
        if vals.len() >= 9 {
            // Canon SensorInfo stores inclusive borders [left, top, right, bottom] at 5..=8.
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
    // ISO/IEC 14496-12 VisualSampleEntry body is 78 bytes; Canon CR3 optionally
    // appends a 16-byte CRAW extension (94 bytes) before child boxes.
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
    let child_off = if bx.body.len() == 78
        || (bx.body.len() >= 86
            && matches!(&bx.body[82..86], b"CMP1" | b"JPEG" | b"HEVC" | b"CDI1"))
    {
        78usize
    } else if bx.body.len() >= 94 {
        94usize
    } else {
        return Err(ImgError::malformed_bounds(
            "truncated CR3 CRAW sample entry extension",
            Some(bx.offset),
            94,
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

/// Returns `Ok(None)` when `CMP1` is structurally valid lossy C-RAW (`enc_type == 3`)
/// so a sibling lossless RAW track in the same container can still be selected.
fn parse_cmp1(
    bx: BoxHeader<'_>,
    craw_dims: (u16, u16),
    budget: &ResourceBudget,
) -> ImgResult<Option<Cmp1Header>> {
    if bx.body.len() < 32 {
        return Err(ImgError::malformed_bounds(
            "truncated CR3 CMP1 box",
            Some(bx.offset),
            32,
            bx.body.len() as u64,
        ));
    }
    let mut cur = bx.cursor();
    let version = cur.read_u16_be()?;
    if version != 0x0100 && version != 0x0200 {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 version 0x{version:04X}"),
            Some(bx.offset),
        ));
    }
    let header_size = cur.read_u16_be()?;
    if header_size < 32 || usize::from(header_size) > bx.body.len() {
        return Err(ImgError::malformed_bounds(
            "CR3 CMP1 header_size out of bounds",
            Some(bx.offset),
            bx.body.len() as u64,
            u64::from(header_size),
        ));
    }
    let f_width = cur.read_u32_be()?;
    let f_height = cur.read_u32_be()?;
    let tile_width = cur.read_u32_be()?;
    let tile_height = cur.read_u32_be()?;
    let n_bits = cur.read_u8()?;
    let planes_cfa = cur.read_u8()?;
    let enc_levels = cur.read_u8()?;
    let tile_flags = cur.read_u8()?;
    let mdat_hdr_size = cur.read_u32_be()?;
    let _reserved = cur.read_u32_be()?;

    let _ = budget.check_dimensions(f_width, f_height)?;
    if (craw_dims.0 != 0 && f_width <= u32::from(u16::MAX) && u32::from(craw_dims.0) != f_width)
        || (craw_dims.1 != 0
            && f_height <= u32::from(u16::MAX)
            && u32::from(craw_dims.1) != f_height)
    {
        return Err(ImgError::malformed(
            "CR3 CRAW dimensions do not match CMP1 frame dimensions",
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
    let cfa_code = planes_cfa & 0x0F;
    let cfa_pattern = match cfa_code {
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
            "4-plane CR3 CMP1 requires even frame and tile dimensions",
            Some(bx.offset),
        ));
    }
    let enc_type = enc_levels >> 4;
    let image_levels = enc_levels & 0x0F;
    if image_levels > MAX_CRX_LEVELS {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 wavelet levels {image_levels} (max {MAX_CRX_LEVELS})"),
            Some(bx.offset),
        ));
    }
    if (tile_flags & 0x3F) != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported CR3 CMP1 tile flags 0x{tile_flags:02X}"),
            Some(bx.offset),
        ));
    }
    match enc_type {
        0 => {}
        1 => {
            if n_planes != 4 {
                return Err(ImgError::malformed(
                    "CR3 CMP1 enc_type=1 color decorrelation requires n_planes=4",
                    Some(bx.offset),
                ));
            }
        }
        3 => return Ok(None),
        other => {
            return Err(ImgError::unsupported(
                format!("unsupported CR3 CMP1 enc_type {other}"),
                Some(bx.offset),
            ));
        }
    }

    let tile_cols = f_width.div_ceil(tile_width);
    let tile_rows = f_height.div_ceil(tile_height);
    Ok(Some(Cmp1Header {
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
        mdat_hdr_size,
    }))
}

fn select_raw_track(tracks: &[TrackInfo]) -> ImgResult<&TrackInfo> {
    let mut best: Option<&TrackInfo> = None;
    let mut best_area = 0u64;
    let mut saw_preview = false;
    let mut saw_lossy = false;
    for t in tracks {
        saw_preview |= t.is_preview;
        saw_lossy |= t.is_lossy_raw;
        if let Some(cmp1) = t.cmp1
            && !t.is_preview
        {
            let area = u64::from(cmp1.f_width) * u64::from(cmp1.f_height);
            if best.is_none() || area > best_area {
                best = Some(t);
                best_area = area;
            }
        }
    }
    if let Some(track) = best {
        return Ok(track);
    }
    if saw_lossy {
        return Err(ImgError::unsupported(
            "lossy Canon CR3 C-RAW (enc_type=3) is not supported",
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

pub(super) fn decode(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: Cr3Plan,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    decode_region(
        source,
        meta,
        &plan,
        (0, 0, meta.width, meta.height),
        true,
        budget,
    )
}

/// Decode a spatial ROI `(x, y, width, height)` relative to the cropped CR3 output
/// mosaic, seeking past non-intersecting `0xFF01` tile payloads without reading them.
pub(super) fn decode_roi(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &Cr3Plan,
    rect: (u32, u32, u32, u32),
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    decode_region(source, meta, plan, rect, false, budget)
}

fn decode_region(
    source: &dyn ByteSource,
    meta: &CameraRawMetadata,
    plan: &Cr3Plan,
    rect: (u32, u32, u32, u32),
    require_exact_end: bool,
    budget: &ResourceBudget,
) -> ImgResult<RawMosaicBuffer> {
    let (rx, ry, rw, rh) = rect;
    let (base_x, base_y) = plan.crop.map_or((0, 0), |c| (c.left, c.top));
    let sx0 = base_x + rx;
    let sy0 = base_y + ry;
    let sx1 = sx0 + rw;
    let sy1 = sy0 + rh;

    let out_bytes = check_mosaic_bytes(rw, rh, budget)?;
    let cmp1 = plan.cmp1;
    let tile_scratch =
        crx_tile_scratch_bytes(cmp1.tile_width, cmp1.tile_height, cmp1.image_levels)?;
    let peak = out_bytes
        .checked_add(tile_scratch)
        .ok_or_else(|| ImgError::overflow("cr3_decode_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let out_px = (rw as usize) * (rh as usize);
    let mut out = try_alloc_vec_filled(out_px, 0u16, budget)?;
    let tile_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.saturating_sub(out_bytes),
        ..budget.clone()
    };

    let tiles_end = plan.tiles_offset + plan.tiles_len;
    let mut cursor = plan.tiles_offset;
    let last_roi_ty = (sy1 - 1) / cmp1.tile_height;
    let last_roi_tx = (sx1 - 1) / cmp1.tile_width;

    'tiles: for ty in 0..cmp1.tile_rows {
        let ty0 = ty * cmp1.tile_height;
        let th = (cmp1.f_height - ty0).min(cmp1.tile_height);
        let ty1 = ty0 + th;
        for tx in 0..cmp1.tile_cols {
            if !require_exact_end && (ty > last_roi_ty || (ty == last_roi_ty && tx > last_roi_tx)) {
                break 'tiles;
            }
            let tx0 = tx * cmp1.tile_width;
            let tw = (cmp1.f_width - tx0).min(cmp1.tile_width);
            let tx1 = tx0 + tw;
            let expected_idx = (ty * cmp1.tile_cols + tx) as u16;

            let hdr_end = cursor
                .checked_add(CRX_HDR_LEN as u64)
                .ok_or_else(|| ImgError::overflow("cr3_tile_hdr_end", None, None))?;
            if hdr_end > tiles_end {
                return Err(ImgError::malformed_bounds(
                    "truncated CRX tile header",
                    Some(cursor),
                    CRX_HDR_LEN as u64,
                    tiles_end.saturating_sub(cursor),
                ));
            }
            let mut hdr = [0u8; CRX_HDR_LEN];
            source.read_exact_at(cursor, &mut hdr)?;
            let tile_size = parse_tile_header(&hdr, expected_idx, cursor)?;
            let payload_end = hdr_end
                .checked_add(u64::from(tile_size))
                .ok_or_else(|| ImgError::overflow("cr3_tile_end", None, None))?;
            if payload_end > tiles_end {
                return Err(ImgError::malformed_bounds(
                    "CRX tile payload exceeds RAW sample bounds",
                    Some(cursor),
                    tiles_end - hdr_end,
                    u64::from(tile_size),
                ));
            }

            let ix0 = tx0.max(sx0);
            let iy0 = ty0.max(sy0);
            let ix1 = tx1.min(sx1);
            let iy1 = ty1.min(sy1);
            if ix0 < ix1 && iy0 < iy1 {
                let tile_size_u64 = u64::from(tile_size);
                let cur_scratch = crx_tile_scratch_bytes(tw, th, cmp1.image_levels)?;
                let tile_live = out_bytes
                    .checked_add(tile_size_u64)
                    .and_then(|v| v.checked_add(cur_scratch))
                    .ok_or_else(|| ImgError::overflow("cr3_tile_live_peak", None, None))?;
                budget.check_alloc_bytes(tile_live)?;
                let tile_bytes = read_chunk_bytes(source, hdr_end, tile_size_u64, &tile_budget)?;
                let decode_budget = ResourceBudget {
                    max_live_bytes: tile_budget.max_live_bytes.saturating_sub(tile_size_u64),
                    ..tile_budget.clone()
                };
                let tile_samples = decode_tile(&tile_bytes, hdr_end, cmp1, tw, th, &decode_budget)?;
                let copy_w = (ix1 - ix0) as usize;
                for y in iy0..iy1 {
                    let src_off = ((y - ty0) as usize) * (tw as usize) + (ix0 - tx0) as usize;
                    let dst_off = ((y - sy0) as usize) * (rw as usize) + (ix0 - sx0) as usize;
                    out[dst_off..dst_off + copy_w]
                        .copy_from_slice(&tile_samples[src_off..src_off + copy_w]);
                }
            }
            cursor = payload_end;
        }
    }

    if require_exact_end && cursor != tiles_end {
        return Err(ImgError::malformed_bounds(
            "CRX RAW sample contains unexpected trailing bytes after tiles",
            Some(cursor),
            cursor - plan.tiles_offset,
            plan.tiles_len,
        ));
    }

    let roi_cfa = shift_bayer_pattern(plan.sensor_cfa, sx0, sy0)?;
    let mut roi_meta = meta.clone();
    roi_meta.width = rw;
    roi_meta.height = rh;
    roi_meta.cfa_pattern = roi_cfa;
    roi_meta.estimated_live_bytes = out_bytes;
    let is_tiled = cmp1.tile_cols > 1 || cmp1.tile_rows > 1;
    let seek_tier = if is_tiled {
        SeekTier::TierATile2D
    } else {
        SeekTier::TierBStrip1D
    };
    let mut mosaic = build_mosaic(
        &roi_meta,
        out,
        seek_tier,
        Some((cmp1.tile_cols, cmp1.tile_rows)),
    )?;
    mosaic.capabilities.supports_roi = true;
    mosaic.capabilities.min_working_set_bytes = tile_scratch;
    Ok(mosaic)
}

fn crx_tile_scratch_bytes(tw: u32, th: u32, image_levels: u8) -> ImgResult<u64> {
    let tile_px = u64::from(tw)
        .checked_mul(u64::from(th))
        .ok_or_else(|| ImgError::overflow("cr3_tile_pixels", None, None))?;
    // Peak per-tile scratch: decoded `i32` planes (4 B/px) + wavelet work (8 B/px + 8 B/row for
    // `col_lo`/`col_hi`/`col_out` column buffers) + `u16` tile (2 B/px).
    let base = tile_px
        .checked_mul(if image_levels > 0 { 14 } else { 6 })
        .ok_or_else(|| ImgError::overflow("cr3_tile_scratch", None, None))?;
    if image_levels > 0 {
        let col_bytes = u64::from(th)
            .checked_mul(8)
            .ok_or_else(|| ImgError::overflow("cr3_tile_col_scratch", None, None))?;
        base.checked_add(col_bytes)
            .ok_or_else(|| ImgError::overflow("cr3_tile_scratch", None, None))
    } else {
        Ok(base)
    }
}

fn parse_tile_header(hdr: &[u8; CRX_HDR_LEN], expected_idx: u16, offset: u64) -> ImgResult<u32> {
    let marker = u16::from_be_bytes([hdr[0], hdr[1]]);
    let hdr_size = u16::from_be_bytes([hdr[2], hdr[3]]);
    let tile_idx = u16::from_be_bytes([hdr[4], hdr[5]]);
    let flags = u16::from_be_bytes([hdr[6], hdr[7]]);
    let tile_size = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if marker != CRX_MARKER_TILE || hdr_size != 8 {
        return Err(ImgError::malformed(
            format!("invalid CRX tile header marker 0x{marker:04X} (size {hdr_size})"),
            Some(offset),
        ));
    }
    if tile_idx != expected_idx {
        return Err(ImgError::malformed(
            format!("unexpected CRX tile index {tile_idx} (expected {expected_idx})"),
            Some(offset),
        ));
    }
    if flags != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported CRX tile flags 0x{flags:04X}"),
            Some(offset),
        ));
    }
    Ok(tile_size)
}

fn decode_tile(
    data: &[u8],
    base_offset: u64,
    cmp1: Cmp1Header,
    tw: u32,
    th: u32,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u16>> {
    let n_planes = cmp1.n_planes as usize;
    let (pw, ph) = if n_planes == 4 {
        ((tw / 2) as usize, (th / 2) as usize)
    } else {
        (tw as usize, th as usize)
    };
    let mut cur = SafeCursor::with_base_offset(data, base_offset);
    let mut planes = Vec::with_capacity(n_planes);

    for p in 0..n_planes {
        let off = cur.stream_offset();
        if cur.remaining() < CRX_HDR_LEN {
            return Err(ImgError::malformed_bounds(
                "truncated CRX plane header",
                Some(off),
                CRX_HDR_LEN as u64,
                cur.remaining() as u64,
            ));
        }
        let marker = cur.read_u16_be()?;
        let hdr_size = cur.read_u16_be()?;
        let plane_idx = cur.read_u8()?;
        let reserved = cur.read_u8()?;
        let flags = cur.read_u16_be()?;
        let plane_size = cur.read_u32_be()?;
        if marker != CRX_MARKER_PLANE || hdr_size != 8 {
            return Err(ImgError::malformed(
                format!("invalid CRX plane header marker 0x{marker:04X} (size {hdr_size})"),
                Some(off),
            ));
        }
        if plane_idx as usize != p {
            return Err(ImgError::malformed(
                format!("unexpected CRX plane index {plane_idx} (expected {p})"),
                Some(off),
            ));
        }
        if reserved != 0 || flags != 0 {
            return Err(ImgError::unsupported(
                format!("unsupported CRX plane flags 0x{flags:04X}"),
                Some(off),
            ));
        }
        let body_off = cur.stream_offset();
        let body = cur.read_bytes(plane_size as usize)?;
        planes.push(decode_plane(
            body,
            body_off,
            pw,
            ph,
            cmp1.image_levels,
            budget,
        )?);
    }
    if !cur.is_empty() {
        return Err(ImgError::malformed(
            "CRX tile contains trailing bytes after planes",
            Some(cur.stream_offset()),
        ));
    }

    let max_sample = i32::from(u16::MAX >> (16 - cmp1.bit_depth.bits().min(16)));
    let tw_u = tw as usize;
    let th_u = th as usize;
    let mut out = try_alloc_vec_filled(tw_u * th_u, 0u16, budget)?;

    if n_planes == 1 {
        for (dst, &v) in out.iter_mut().zip(&planes[0]) {
            *dst = check_sample(v, max_sample, base_offset)?;
        }
        return Ok(out);
    }

    let [r_pos, g1_pos, g2_pos, b_pos] = bayer_rggb_slots(cmp1.cfa_pattern);
    for py in 0..ph {
        let r0 = (2 * py) * tw_u;
        let r1 = r0 + tw_u;
        for px in 0..pw {
            let i = py * pw + px;
            let quad = if cmp1.enc_type == 1 {
                let g_avg = planes[0][i];
                let dg = planes[1][i];
                let dr = planes[2][i];
                let db = planes[3][i];
                let g1 = g_avg.saturating_sub(dg >> 1);
                let g2 = g1.saturating_add(dg);
                let r = g_avg.saturating_add(dr);
                let b = g_avg.saturating_add(db);
                let mut q = [0i32; 4];
                q[r_pos] = r;
                q[g1_pos] = g1;
                q[g2_pos] = g2;
                q[b_pos] = b;
                q
            } else {
                [planes[0][i], planes[1][i], planes[2][i], planes[3][i]]
            };
            let x2 = 2 * px;
            out[r0 + x2] = check_sample(quad[0], max_sample, base_offset)?;
            out[r0 + x2 + 1] = check_sample(quad[1], max_sample, base_offset)?;
            out[r1 + x2] = check_sample(quad[2], max_sample, base_offset)?;
            out[r1 + x2 + 1] = check_sample(quad[3], max_sample, base_offset)?;
        }
    }
    Ok(out)
}

#[inline]
const fn bayer_rggb_slots(pattern: CfaPattern) -> [usize; 4] {
    match pattern {
        CfaPattern::Rggb => [0, 1, 2, 3],
        CfaPattern::Grbg => [1, 0, 3, 2],
        CfaPattern::Gbrg => [2, 0, 3, 1],
        _ => [3, 1, 2, 0], // BGGR
    }
}

#[inline]
fn check_sample(v: i32, max_sample: i32, offset: u64) -> ImgResult<u16> {
    if v < 0 || v > max_sample {
        return Err(ImgError::malformed(
            format!("decoded CRX sample {v} out of range 0..={max_sample}"),
            Some(offset),
        ));
    }
    Ok(v as u16)
}

fn decode_plane(
    data: &[u8],
    base_offset: u64,
    pw: usize,
    ph: usize,
    levels: u8,
    budget: &ResourceBudget,
) -> ImgResult<Vec<i32>> {
    let mut dims = [(0usize, 0usize); (MAX_CRX_LEVELS as usize) + 1];
    dims[0] = (pw, ph);
    for l in 1..=(levels as usize) {
        dims[l] = (dims[l - 1].0.div_ceil(2), dims[l - 1].1.div_ceil(2));
    }

    let mut cur = SafeCursor::with_base_offset(data, base_offset);
    let (ll_w, ll_h) = dims[levels as usize];
    let mut ll = read_and_decode_band(&mut cur, 0, ll_w, ll_h, true, budget)?;
    let mut band_idx = 1u8;

    for l in (1..=(levels as usize)).rev() {
        let (out_w, out_h) = dims[l - 1];
        let (lw, lh) = dims[l];
        let hw = out_w - lw;
        let hh = out_h - lh;
        let hl = read_and_decode_band(&mut cur, band_idx, hw, lh, false, budget)?;
        let lh_band = read_and_decode_band(&mut cur, band_idx + 1, lw, hh, false, budget)?;
        let hh_band = read_and_decode_band(&mut cur, band_idx + 2, hw, hh, false, budget)?;
        band_idx += 3;
        ll = idwt_53_2d(
            Subbands {
                ll: &ll,
                hl: &hl,
                lh: &lh_band,
                hh: &hh_band,
            },
            out_w,
            out_h,
            budget,
        )?;
    }

    if !cur.is_empty() {
        return Err(ImgError::malformed(
            "CRX plane contains trailing bytes after subbands",
            Some(cur.stream_offset()),
        ));
    }
    Ok(ll)
}

fn read_and_decode_band(
    cur: &mut SafeCursor<'_>,
    expected_idx: u8,
    bw: usize,
    bh: usize,
    use_med: bool,
    budget: &ResourceBudget,
) -> ImgResult<Vec<i32>> {
    let off = cur.stream_offset();
    if cur.remaining() < CRX_HDR_LEN {
        return Err(ImgError::malformed_bounds(
            "truncated CRX subband header",
            Some(off),
            CRX_HDR_LEN as u64,
            cur.remaining() as u64,
        ));
    }
    let marker = cur.read_u16_be()?;
    let hdr_size = cur.read_u16_be()?;
    let band_idx = cur.read_u8()?;
    let band_param = cur.read_u8()?;
    let quant_value = cur.read_u16_be()?;
    let band_size = cur.read_u32_be()?;
    if marker != CRX_MARKER_BAND || hdr_size != 8 {
        return Err(ImgError::malformed(
            format!("invalid CRX subband header marker 0x{marker:04X} (size {hdr_size})"),
            Some(off),
        ));
    }
    if band_idx != expected_idx {
        return Err(ImgError::malformed(
            format!("unexpected CRX subband index {band_idx} (expected {expected_idx})"),
            Some(off),
        ));
    }
    if band_param > 15 {
        return Err(ImgError::malformed_bounds(
            "CRX subband initial Rice parameter must be in 0..=15",
            Some(off),
            15,
            u64::from(band_param),
        ));
    }
    if quant_value > 1 {
        return Err(ImgError::unsupported(
            format!("quantized/lossy CRX subband (quant_value={quant_value}) is not supported"),
            Some(off),
        ));
    }
    let payload = cur.read_bytes(band_size as usize)?;
    decode_rice_band(payload, bw, bh, band_param, use_med, off, budget)
}

fn decode_rice_band(
    payload: &[u8],
    bw: usize,
    bh: usize,
    init_k: u8,
    use_med: bool,
    offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<i32>> {
    let n = bw * bh;
    if n == 0 {
        if !payload.is_empty() {
            return Err(ImgError::malformed(
                "empty CRX subband must have zero payload bytes",
                Some(offset),
            ));
        }
        return Ok(Vec::new());
    }
    // Every Golomb-Rice symbol consumes at least 1 bit (terminating unary bit).
    let avail_bits = (payload.len() as u64).saturating_mul(8);
    if avail_bits < n as u64 {
        return Err(ImgError::malformed_bounds(
            "CRX Golomb-Rice subband payload shorter than 1 bit per sample",
            Some(offset),
            n as u64,
            avail_bits,
        ));
    }
    let mut out = try_alloc_vec_cap::<i32>(n, budget)?;
    let mut br = MsbBitReader::new(payload, "CRX Golomb-Rice");
    let mut cnt: u64 = 4;
    let mut acc: u64 = (1u64 << init_k) * cnt;

    for y in 0..bh {
        for x in 0..bw {
            let mut k = 0u8;
            while k < 15 && (cnt << k) < acc {
                k += 1;
            }
            let u = read_golomb_rice(&mut br, k)?;
            acc = acc.saturating_add(u64::from(u));
            cnt += 1;
            if cnt == 64 {
                acc >>= 1;
                cnt >>= 1;
            }
            let diff = zigzag_decode(u);
            let pred = if !use_med || (x == 0 && y == 0) {
                0
            } else if y == 0 {
                out[x - 1]
            } else if x == 0 {
                out[(y - 1) * bw]
            } else {
                med_predict(
                    out[y * bw + x - 1],
                    out[(y - 1) * bw + x],
                    out[(y - 1) * bw + x - 1],
                )
            };
            let val = pred.checked_add(diff).ok_or_else(|| {
                ImgError::malformed("CRX subband coefficient overflow", Some(offset))
            })?;
            out.push(val);
        }
    }

    if br.remaining_bytes() != 0 || !br.trailing_bits_zero() {
        return Err(ImgError::malformed(
            "CRX subband bitstream has trailing bytes or non-zero padding bits",
            Some(offset),
        ));
    }
    Ok(out)
}

#[inline]
fn read_golomb_rice(br: &mut MsbBitReader<'_>, k: u8) -> ImgResult<u32> {
    let mut q = 0u32;
    while q < RICE_UNARY_ESCAPE {
        if br.read_bit()? == 1 {
            let rem = if k > 0 { br.read_bits(k)? } else { 0 };
            return Ok((q << k) | rem);
        }
        q += 1;
    }
    br.read_bits(RICE_ESCAPE_BITS)
}

#[inline]
const fn zigzag_decode(u: u32) -> i32 {
    if (u & 1) == 0 {
        (u >> 1) as i32
    } else {
        -(((u >> 1) as i32) + 1)
    }
}

#[inline]
fn med_predict(a: i32, b: i32, c: i32) -> i32 {
    let hi = a.max(b);
    let lo = a.min(b);
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        (i64::from(a) + i64::from(b) - i64::from(c)).clamp(i64::from(i32::MIN), i64::from(i32::MAX))
            as i32
    }
}

struct Subbands<'a> {
    ll: &'a [i32],
    hl: &'a [i32],
    lh: &'a [i32],
    hh: &'a [i32],
}

/// Reversible 2D LeGall 5/3 integer inverse wavelet transform (vertical then horizontal).
fn idwt_53_2d(
    sb: Subbands<'_>,
    out_w: usize,
    out_h: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<i32>> {
    let lw = out_w.div_ceil(2);
    let hw = out_w - lw;
    let lh = out_h.div_ceil(2);
    let hh = out_h - lh;

    let mut l_cols = try_alloc_vec_filled(lw * out_h, 0i32, budget)?;
    let mut h_cols = try_alloc_vec_filled(hw * out_h, 0i32, budget)?;
    let mut col_lo = try_alloc_vec_filled(lh, 0i32, budget)?;
    let mut col_hi = try_alloc_vec_filled(hh, 0i32, budget)?;
    let mut col_out = try_alloc_vec_filled(out_h, 0i32, budget)?;

    for x in 0..lw {
        for (y, slot) in col_lo.iter_mut().enumerate() {
            *slot = sb.ll[y * lw + x];
        }
        for (y, slot) in col_hi.iter_mut().enumerate() {
            *slot = sb.lh[y * lw + x];
        }
        idwt_53_1d(&col_lo, &col_hi, &mut col_out)?;
        for (y, &v) in col_out.iter().enumerate() {
            l_cols[y * lw + x] = v;
        }
    }
    for x in 0..hw {
        for (y, slot) in col_lo.iter_mut().enumerate() {
            *slot = sb.hl[y * hw + x];
        }
        for (y, slot) in col_hi.iter_mut().enumerate() {
            *slot = sb.hh[y * hw + x];
        }
        idwt_53_1d(&col_lo, &col_hi, &mut col_out)?;
        for (y, &v) in col_out.iter().enumerate() {
            h_cols[y * hw + x] = v;
        }
    }

    drop(col_lo);
    drop(col_hi);
    drop(col_out);
    let mut out = try_alloc_vec_filled(out_w * out_h, 0i32, budget)?;
    for y in 0..out_h {
        idwt_53_1d(
            &l_cols[y * lw..(y + 1) * lw],
            &h_cols[y * hw..(y + 1) * hw],
            &mut out[y * out_w..(y + 1) * out_w],
        )?;
    }
    Ok(out)
}

fn idwt_53_1d(low: &[i32], high: &[i32], out: &mut [i32]) -> ImgResult<()> {
    let n = out.len();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        out[0] = low[0];
        return Ok(());
    }
    let nl = low.len();
    let nh = high.len();
    for (i, &lv) in low.iter().enumerate() {
        let h_left = i64::from(high[i.saturating_sub(1)]);
        let h_right = i64::from(high[i.min(nh - 1)]);
        let even = i64::from(lv) - ((h_left + h_right + 2) >> 2);
        out[2 * i] = i32::try_from(even)
            .map_err(|_| ImgError::malformed("CRX 5/3 wavelet lifting overflow", None))?;
    }
    let last_even = 2 * (nl - 1);
    for (i, &hv) in high.iter().enumerate() {
        let e_left = i64::from(out[2 * i]);
        let e_right = i64::from(out[(2 * i + 2).min(last_even)]);
        let odd = i64::from(hv) + ((e_left + e_right) >> 1);
        out[2 * i + 1] = i32::try_from(odd)
            .map_err(|_| ImgError::malformed("CRX 5/3 wavelet lifting overflow", None))?;
    }
    Ok(())
}
