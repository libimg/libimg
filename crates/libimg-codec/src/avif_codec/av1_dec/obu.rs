//! AV1-ISOBMFF §2.3.3 `av1C` parser, AV1 §5.3–5.9 / §5.12 OBU & header parsers,
//! and §7.8 `set_frame_refs`.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::super::av1_tables as t;
use super::bit::{BitReader, read_leb128};

// OBU types (§6.2.2).
pub(super) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(super) const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub(super) const OBU_FRAME_HEADER: u8 = 3;
pub(super) const OBU_TILE_GROUP: u8 = 4;
pub(super) const OBU_METADATA: u8 = 5;
pub(super) const OBU_FRAME: u8 = 6;
pub(super) const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub(super) const OBU_TILE_LIST: u8 = 8;
pub(super) const OBU_PADDING: u8 = 15;

// Frame types (§6.8.2).
pub(super) const KEY_FRAME: u8 = 0;
pub(super) const INTER_FRAME: u8 = 1;
pub(super) const INTRA_ONLY_FRAME: u8 = 2;
pub(super) const SWITCH_FRAME: u8 = 3;

// Reference frame indices (§6.10.24).
pub(super) const REF_NONE: i8 = -1;
pub(super) const INTRA_FRAME: i8 = 0;
pub(super) const LAST_FRAME: i8 = 1;
pub(super) const LAST2_FRAME: i8 = 2;
pub(super) const LAST3_FRAME: i8 = 3;
pub(super) const GOLDEN_FRAME: i8 = 4;
pub(super) const BWDREF_FRAME: i8 = 5;
pub(super) const ALTREF2_FRAME: i8 = 6;
pub(super) const ALTREF_FRAME: i8 = 7;

pub(super) const NUM_REF_FRAMES: usize = 8;
pub(super) const REFS_PER_FRAME: usize = 7;
pub(super) const TOTAL_REFS_PER_FRAME: usize = 8;
pub(super) const PRIMARY_REF_NONE: u8 = 7;
pub(super) const MAX_SEGMENTS: usize = 8;
pub(super) const SEG_LVL_ALT_Q: usize = 0;
pub(super) const SEG_LVL_ALT_LF_Y_V: usize = 1;
pub(super) const SEG_LVL_REF_FRAME: usize = 5;
pub(super) const SEG_LVL_SKIP: usize = 6;
pub(super) const SEG_LVL_GLOBALMV: usize = 7;
pub(super) const SEG_LVL_MAX: usize = 8;

pub(super) const MAX_TILE_WIDTH: u32 = 4096;
pub(super) const MAX_TILE_AREA: u32 = 4096 * 2304;
pub(super) const MAX_TILE_COLS: usize = 64;
pub(super) const MAX_TILE_ROWS: usize = 64;

pub(super) const ONLY_4X4: u8 = 0;
pub(super) const TX_MODE_LARGEST: u8 = 1;
pub(super) const TX_MODE_SELECT: u8 = 2;

pub(super) const EIGHTTAP: u8 = 0;
pub(super) const EIGHTTAP_SMOOTH: u8 = 1;
pub(super) const EIGHTTAP_SHARP: u8 = 2;
pub(super) const BILINEAR: u8 = 3;
pub(super) const SWITCHABLE: u8 = 4;

pub(super) const RESTORE_NONE: u8 = 0;
pub(super) const RESTORE_WIENER: u8 = 1;
pub(super) const RESTORE_SGRPROJ: u8 = 2;
pub(super) const RESTORATION_TILESIZE_MAX: u32 = 256;

pub(super) const IDENTITY: u8 = 0;
pub(super) const TRANSLATION: u8 = 1;
pub(super) const ROTZOOM: u8 = 2;
pub(super) const AFFINE: u8 = 3;
pub(super) const WARPEDMODEL_PREC_BITS: u32 = 16;
const GM_ABS_TRANS_BITS: u32 = 12;
const GM_ABS_TRANS_ONLY_BITS: u32 = 9;
const GM_ABS_ALPHA_BITS: u32 = 12;
const GM_ALPHA_PREC_BITS: u32 = 15;
const GM_TRANS_PREC_BITS: u32 = 6;
const GM_TRANS_ONLY_PREC_BITS: u32 = 3;

pub(super) const SUPERRES_NUM: u32 = 8;
const SUPERRES_DENOM_MIN: u32 = 9;
const SUPERRES_DENOM_BITS: u32 = 3;
const SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
const SELECT_INTEGER_MV: u8 = 2;

const CP_BT_709: u8 = 1;
const CP_UNSPECIFIED: u8 = 2;
const TC_UNSPECIFIED: u8 = 2;
const TC_SRGB: u8 = 13;
const MC_IDENTITY: u8 = 0;
const MC_UNSPECIFIED: u8 = 2;

pub(super) const DEFAULT_GM_PARAMS: [i32; 6] = [
    0,
    0,
    1 << WARPEDMODEL_PREC_BITS,
    0,
    0,
    1 << WARPEDMODEL_PREC_BITS,
];

/// Parsed AV1-ISOBMFF §2.3.3 `AV1CodecConfigurationRecord`.
#[derive(Clone, Copy, Debug)]
pub(in crate::avif_codec) struct Av1Config<'a> {
    pub(in crate::avif_codec) bit_depth: u8,
    pub(in crate::avif_codec) config_obus: &'a [u8],
}

/// Parse an `av1C` box payload (`AV1CodecConfigurationRecord`, AV1-ISOBMFF §2.3.3).
pub(in crate::avif_codec) fn read_av1c(data: &[u8]) -> ImgResult<Av1Config<'_>> {
    if data.len() < 4 {
        return Err(ImgError::malformed("truncated AV1 av1C record", None));
    }
    let marker = (data[0] >> 7) & 1;
    let version = data[0] & 0x7F;
    if marker != 1 || version != 1 {
        return Err(ImgError::malformed(
            "invalid AV1 av1C marker or version",
            Some(0),
        ));
    }
    let seq_profile = data[1] >> 5;
    if seq_profile > 2 {
        return Err(ImgError::unsupported(
            format!("AV1 decode: unsupported av1C seq_profile {seq_profile}"),
            Some(1),
        ));
    }
    let high_bitdepth = (data[2] & 0x40) != 0;
    let twelve_bit = (data[2] & 0x20) != 0;
    if twelve_bit && (!high_bitdepth || seq_profile != 2) {
        return Err(ImgError::malformed(
            "invalid AV1 av1C twelve_bit flag for profile/high_bitdepth",
            Some(2),
        ));
    }
    let bit_depth = if high_bitdepth {
        if twelve_bit { 12 } else { 10 }
    } else {
        8
    };
    Ok(Av1Config {
        bit_depth,
        config_obus: &data[4..],
    })
}

/// Parsed OBU header (§5.3.2–5.3.3) and payload slice.
#[derive(Clone, Copy)]
pub(super) struct ObuPacket<'a> {
    pub(super) obu_type: u8,
    pub(super) has_extension: bool,
    pub(super) temporal_id: u8,
    pub(super) spatial_id: u8,
    pub(super) payload: &'a [u8],
}

/// Read the next OBU from `data` starting at byte offset `pos`.
pub(super) fn next_obu<'a>(data: &'a [u8], pos: &mut usize) -> ImgResult<ObuPacket<'a>> {
    let start = *pos;
    let &hdr = data
        .get(start)
        .ok_or_else(|| ImgError::malformed("truncated AV1 OBU header", Some(start as u64)))?;
    if (hdr & 0x80) != 0 {
        return Err(ImgError::malformed(
            "AV1 OBU forbidden bit is set",
            Some(start as u64),
        ));
    }
    if (hdr & 0x01) != 0 {
        return Err(ImgError::malformed(
            "AV1 OBU reserved_1bit is set",
            Some(start as u64),
        ));
    }
    let obu_type = (hdr >> 3) & 0x0F;
    let has_extension = (hdr & 0x04) != 0;
    let has_size = (hdr & 0x02) != 0;
    let mut at = start + 1;
    let (temporal_id, spatial_id) = if has_extension {
        let &ext = data.get(at).ok_or_else(|| {
            ImgError::malformed("truncated AV1 OBU extension header", Some(start as u64))
        })?;
        at += 1;
        ((ext >> 5) & 7, (ext >> 3) & 3)
    } else {
        (0, 0)
    };
    let size = if has_size {
        let (sz, n) = read_leb128(&data[at..])?;
        at += n;
        usize::try_from(sz)
            .map_err(|_| ImgError::overflow("av1_obu_size", Some(u64::from(sz)), None))?
    } else {
        data.len() - at
    };
    let end = at
        .checked_add(size)
        .ok_or_else(|| ImgError::overflow("av1_obu_end", Some(at as u64), Some(size as u64)))?;
    if end > data.len() {
        return Err(ImgError::malformed_bounds(
            "truncated AV1 OBU payload",
            Some(start as u64),
            end as u64,
            data.len() as u64,
        ));
    }
    *pos = end;
    Ok(ObuPacket {
        obu_type,
        has_extension,
        temporal_id,
        spatial_id,
        payload: &data[at..end],
    })
}

/// AV1 §5.5.2 `color_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ColorConfig {
    pub(super) bit_depth: u8,
    pub(super) mono_chrome: bool,
    pub(super) num_planes: usize,
    pub(super) matrix_coefficients: u8,
    pub(super) color_range: bool,
    pub(super) subsampling_x: bool,
    pub(super) subsampling_y: bool,
    pub(super) separate_uv_delta_q: bool,
}

/// AV1 §5.5.1 `sequence_header_obu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SequenceHeader {
    pub(super) seq_profile: u8,
    pub(super) still_picture: bool,
    pub(super) reduced_still_picture_header: bool,
    pub(super) decoder_model_info_present: bool,
    pub(super) equal_picture_interval: bool,
    pub(super) buffer_removal_time_length: u32,
    pub(super) frame_presentation_time_length: u32,
    pub(super) operating_points_cnt: usize,
    pub(super) operating_point_idc: [u16; 32],
    pub(super) decoder_model_present_for_op: [bool; 32],
    pub(super) chosen_op_idc: u16,
    pub(super) frame_width_bits: u32,
    pub(super) frame_height_bits: u32,
    pub(super) max_frame_width: u32,
    pub(super) max_frame_height: u32,
    pub(super) frame_id_numbers_present: bool,
    pub(super) delta_frame_id_length: u32,
    pub(super) id_len: u32,
    pub(super) use_128x128_superblock: bool,
    pub(super) enable_filter_intra: bool,
    pub(super) enable_intra_edge_filter: bool,
    pub(super) enable_interintra_compound: bool,
    pub(super) enable_masked_compound: bool,
    pub(super) enable_warped_motion: bool,
    pub(super) enable_dual_filter: bool,
    pub(super) enable_order_hint: bool,
    pub(super) enable_jnt_comp: bool,
    pub(super) enable_ref_frame_mvs: bool,
    pub(super) seq_force_screen_content_tools: u8,
    pub(super) seq_force_integer_mv: u8,
    pub(super) order_hint_bits: u32,
    pub(super) enable_superres: bool,
    pub(super) enable_cdef: bool,
    pub(super) enable_restoration: bool,
    pub(super) color: ColorConfig,
    pub(super) film_grain_params_present: bool,
}

impl SequenceHeader {
    /// AV1 §5.9.3 `get_relative_dist(a, b)`.
    #[inline]
    pub(super) fn get_relative_dist(&self, a: i32, b: i32) -> i32 {
        if !self.enable_order_hint {
            return 0;
        }
        let diff = a - b;
        let m = 1i32 << (self.order_hint_bits - 1);
        (diff & (m - 1)) - (diff & m)
    }
}

/// Parse an `OBU_SEQUENCE_HEADER` payload (including §5.3.4 trailing bits).
pub(super) fn parse_sequence_header(payload: &[u8]) -> ImgResult<SequenceHeader> {
    if payload.is_empty() {
        return Err(ImgError::malformed("empty AV1 sequence header OBU", None));
    }
    let mut r = BitReader::new(payload);
    let seq_profile = r.f(3)? as u8;
    if seq_profile > 2 {
        return Err(ImgError::unsupported(
            format!("AV1 decode: unsupported seq_profile {seq_profile}"),
            None,
        ));
    }
    let still_picture = r.flag()?;
    let reduced_still_picture_header = r.flag()?;
    if reduced_still_picture_header && !still_picture {
        return Err(ImgError::malformed(
            "AV1 reduced_still_picture_header requires still_picture=1",
            None,
        ));
    }

    let mut decoder_model_info_present = false;
    let mut equal_picture_interval = false;
    let mut buffer_delay_length = 0u32;
    let mut buffer_removal_time_length = 0u32;
    let mut frame_presentation_time_length = 0u32;
    let mut operating_point_idc = [0u16; 32];
    let mut decoder_model_present_for_op = [false; 32];
    let operating_points_cnt;

    if reduced_still_picture_header {
        operating_points_cnt = 1;
        let _level = r.f(5)?;
    } else {
        let timing_info_present = r.flag()?;
        if timing_info_present {
            let num_units = r.f(32)?;
            let time_scale = r.f(32)?;
            if num_units == 0 || time_scale == 0 {
                return Err(ImgError::malformed("zero AV1 timing_info field", None));
            }
            equal_picture_interval = r.flag()?;
            if equal_picture_interval {
                let _ticks = r.uvlc()?;
            }
            decoder_model_info_present = r.flag()?;
            if decoder_model_info_present {
                buffer_delay_length = r.f(5)? + 1;
                let num_dec_units = r.f(32)?;
                if num_dec_units == 0 {
                    return Err(ImgError::malformed(
                        "zero AV1 num_units_in_decoding_tick",
                        None,
                    ));
                }
                buffer_removal_time_length = r.f(5)? + 1;
                frame_presentation_time_length = r.f(5)? + 1;
            }
        }
        let initial_display_delay_present = r.flag()?;
        operating_points_cnt = (r.f(5)? + 1) as usize;
        for i in 0..operating_points_cnt {
            operating_point_idc[i] = r.f(12)? as u16;
            let level = r.f(5)?;
            if level > 7 {
                let _tier = r.f(1)?;
            }
            if decoder_model_info_present {
                let present = r.flag()?;
                decoder_model_present_for_op[i] = present;
                if present {
                    let _dec_delay = r.f(buffer_delay_length)?;
                    let _enc_delay = r.f(buffer_delay_length)?;
                    let _low_delay = r.flag()?;
                }
            }
            if initial_display_delay_present && r.flag()? {
                let _delay = r.f(4)?;
            }
        }
    }

    let chosen_op_idc = operating_point_idc[0];
    let frame_width_bits = r.f(4)? + 1;
    let frame_height_bits = r.f(4)? + 1;
    let max_frame_width = r.f(frame_width_bits)? + 1;
    let max_frame_height = r.f(frame_height_bits)? + 1;

    let frame_id_numbers_present = if reduced_still_picture_header {
        false
    } else {
        r.flag()?
    };
    let (delta_frame_id_length, id_len) = if frame_id_numbers_present {
        let delta_m2 = r.f(4)?;
        let add_m1 = r.f(3)?;
        let id_len = add_m1 + delta_m2 + 3;
        if id_len > 16 {
            return Err(ImgError::malformed(
                "AV1 frame_id length exceeds 16 bits",
                None,
            ));
        }
        (delta_m2 + 2, id_len)
    } else {
        (0, 0)
    };

    let use_128x128_superblock = r.flag()?;
    let enable_filter_intra = r.flag()?;
    let enable_intra_edge_filter = r.flag()?;

    let (
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
    ) = if reduced_still_picture_header {
        (
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            SELECT_SCREEN_CONTENT_TOOLS,
            SELECT_INTEGER_MV,
            0,
        )
    } else {
        let ii = r.flag()?;
        let mc = r.flag()?;
        let wm = r.flag()?;
        let df = r.flag()?;
        let oh = r.flag()?;
        let (jc, rfm) = if oh {
            (r.flag()?, r.flag()?)
        } else {
            (false, false)
        };
        let sct = if r.flag()? {
            SELECT_SCREEN_CONTENT_TOOLS
        } else {
            r.f(1)? as u8
        };
        let imv = if sct > 0 {
            if r.flag()? {
                SELECT_INTEGER_MV
            } else {
                r.f(1)? as u8
            }
        } else {
            SELECT_INTEGER_MV
        };
        let oh_bits = if oh { r.f(3)? + 1 } else { 0 };
        (ii, mc, wm, df, oh, jc, rfm, sct, imv, oh_bits)
    };

    let enable_superres = r.flag()?;
    let enable_cdef = r.flag()?;
    let enable_restoration = r.flag()?;
    let color = parse_color_config(&mut r, seq_profile)?;
    let film_grain_params_present = r.flag()?;

    let rem = r.remaining_bits();
    r.trailing_bits(rem)?;

    Ok(SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        decoder_model_info_present,
        equal_picture_interval,
        buffer_removal_time_length,
        frame_presentation_time_length,
        operating_points_cnt,
        operating_point_idc,
        decoder_model_present_for_op,
        chosen_op_idc,
        frame_width_bits,
        frame_height_bits,
        max_frame_width,
        max_frame_height,
        frame_id_numbers_present,
        delta_frame_id_length,
        id_len,
        use_128x128_superblock,
        enable_filter_intra,
        enable_intra_edge_filter,
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
        enable_superres,
        enable_cdef,
        enable_restoration,
        color,
        film_grain_params_present,
    })
}

fn parse_color_config(r: &mut BitReader<'_>, seq_profile: u8) -> ImgResult<ColorConfig> {
    let high_bitdepth = r.flag()?;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if r.flag()? { 12 } else { 10 }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let mono_chrome = if seq_profile == 1 { false } else { r.flag()? };
    let num_planes = if mono_chrome { 1 } else { 3 };
    let (cp, tc, mc) = if r.flag()? {
        (r.f(8)? as u8, r.f(8)? as u8, r.f(8)? as u8)
    } else {
        (CP_UNSPECIFIED, TC_UNSPECIFIED, MC_UNSPECIFIED)
    };
    if mono_chrome {
        let color_range = r.flag()?;
        return Ok(ColorConfig {
            bit_depth,
            mono_chrome: true,
            num_planes,
            matrix_coefficients: mc,
            color_range,
            subsampling_x: true,
            subsampling_y: true,
            separate_uv_delta_q: false,
        });
    }
    let (color_range, subsampling_x, subsampling_y) =
        if cp == CP_BT_709 && tc == TC_SRGB && mc == MC_IDENTITY {
            if !(seq_profile == 1 || (seq_profile == 2 && bit_depth == 12)) {
                return Err(ImgError::malformed(
                    "AV1 sRGB Identity color_config incompatible with seq_profile/bit_depth",
                    None,
                ));
            }
            (true, false, false)
        } else {
            let cr = r.flag()?;
            let (sx, sy) = if seq_profile == 0 {
                (true, true)
            } else if seq_profile == 1 {
                (false, false)
            } else if bit_depth == 12 {
                let sx = r.flag()?;
                let sy = if sx { r.flag()? } else { false };
                (sx, sy)
            } else {
                (true, false)
            };
            if sx && sy {
                let _csp = r.f(2)?;
            }
            (cr, sx, sy)
        };
    let separate_uv_delta_q = r.flag()?;
    Ok(ColorConfig {
        bit_depth,
        mono_chrome: false,
        num_planes,
        matrix_coefficients: mc,
        color_range,
        subsampling_x,
        subsampling_y,
        separate_uv_delta_q,
    })
}

/// Validate `OBU_METADATA` (§5.8): parse `metadata_type` LEB128 and verify
/// non-empty trailing-bit byte boundary; known/unknown payloads are otherwise
/// skipped safely without affecting pixel output.
pub(super) fn parse_metadata_obu(payload: &[u8]) -> ImgResult<()> {
    if payload.is_empty() {
        return Err(ImgError::malformed("empty AV1 metadata OBU", None));
    }
    let (meta_type, consumed) = read_leb128(payload)?;
    let rest = &payload[consumed..];
    match meta_type {
        // METADATA_TYPE_HDR_CLL: 2x u16 + trailing_bits
        1 => {
            if rest.len() < 5 {
                return Err(ImgError::malformed("truncated AV1 HDR_CLL metadata", None));
            }
            let mut r = BitReader::new(&rest[4..]);
            r.trailing_bits(r.remaining_bits())?;
        }
        // METADATA_TYPE_HDR_MDCV: 24 bytes + trailing_bits
        2 => {
            if rest.len() < 25 {
                return Err(ImgError::malformed("truncated AV1 HDR_MDCV metadata", None));
            }
            let mut r = BitReader::new(&rest[24..]);
            r.trailing_bits(r.remaining_bits())?;
        }
        // METADATA_TYPE_ITUT_T35, SCALABILITY, TIMECODE, user-private, reserved:
        // §5.8 specifies at least one non-zero byte (including trailing_one_bit).
        _ => {
            if rest.is_empty() || rest.iter().all(|&b| b == 0) {
                return Err(ImgError::malformed(
                    "missing AV1 metadata OBU trailing bits",
                    None,
                ));
            }
        }
    }
    Ok(())
}

/// Validate `OBU_PADDING` (§5.7): empty or ends with `0x80` followed by `0x00`s.
pub(super) fn parse_padding_obu(payload: &[u8]) -> ImgResult<()> {
    if payload.is_empty() {
        return Ok(());
    }
    if let Some(&last_nz) = payload.iter().rev().find(|&&b| b != 0)
        && last_nz == 0x80
    {
        return Ok(());
    }
    Err(ImgError::malformed(
        "invalid AV1 padding OBU trailing bits",
        None,
    ))
}

/// Parse and validate `OBU_TILE_LIST` syntax (§5.12), returning `Unsupported`
/// once framed because large-scale tile decoding requires external anchor frames.
pub(super) fn parse_tile_list_obu(payload: &[u8]) -> ImgResult<()> {
    if payload.len() < 4 {
        return Err(ImgError::malformed("truncated AV1 tile list OBU", None));
    }
    let tile_count = usize::from(u16::from_be_bytes([payload[2], payload[3]])) + 1;
    let mut pos = 4usize;
    for _ in 0..tile_count {
        let hdr = payload
            .get(pos..pos + 5)
            .ok_or_else(|| ImgError::malformed("truncated AV1 tile list entry", None))?;
        let data_sz = usize::from(u16::from_be_bytes([hdr[3], hdr[4]])) + 1;
        pos = pos
            .checked_add(5 + data_sz)
            .ok_or_else(|| ImgError::malformed("AV1 tile list entry overflow", None))?;
        if pos > payload.len() {
            return Err(ImgError::malformed(
                "truncated AV1 tile list entry payload",
                None,
            ));
        }
    }
    if pos != payload.len() {
        return Err(ImgError::malformed(
            "trailing bytes in AV1 tile list OBU",
            None,
        ));
    }
    Err(ImgError::unsupported(
        "AV1 decode: large-scale tile list OBU (OBU_TILE_LIST) is not supported",
        None,
    ))
}

/// AV1 §5.9.30 `film_grain_params`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FilmGrainParams {
    pub(super) apply_grain: bool,
    pub(super) grain_seed: u16,
    pub(super) num_y_points: u8,
    pub(super) point_y_value: [u8; 14],
    pub(super) point_y_scaling: [u8; 14],
    pub(super) chroma_scaling_from_luma: bool,
    pub(super) num_cb_points: u8,
    pub(super) point_cb_value: [u8; 10],
    pub(super) point_cb_scaling: [u8; 10],
    pub(super) num_cr_points: u8,
    pub(super) point_cr_value: [u8; 10],
    pub(super) point_cr_scaling: [u8; 10],
    pub(super) grain_scaling_minus_8: u8,
    pub(super) ar_coeff_lag: u8,
    pub(super) ar_coeffs_y_plus_128: [u8; 24],
    pub(super) ar_coeffs_cb_plus_128: [u8; 25],
    pub(super) ar_coeffs_cr_plus_128: [u8; 25],
    pub(super) ar_coeff_shift_minus_6: u8,
    pub(super) grain_scale_shift: u8,
    pub(super) cb_mult: u8,
    pub(super) cb_luma_mult: u8,
    pub(super) cb_offset: u16,
    pub(super) cr_mult: u8,
    pub(super) cr_luma_mult: u8,
    pub(super) cr_offset: u16,
    pub(super) overlap_flag: bool,
    pub(super) clip_to_restricted_range: bool,
}

/// Metadata snapshot of one DPB slot used during `uncompressed_header` parsing.
#[derive(Clone, Copy)]
pub(super) struct RefSlotMeta {
    pub(super) valid: bool,
    pub(super) frame_id: u32,
    pub(super) order_hint: i32,
    pub(super) frame_type: u8,
    pub(super) showable_frame: bool,
    pub(super) upscaled_width: u32,
    pub(super) frame_height: u32,
    pub(super) render_width: u32,
    pub(super) render_height: u32,
    pub(super) subsampling_x: bool,
    pub(super) subsampling_y: bool,
    pub(super) bit_depth: u8,
    pub(super) saved_gm_params: [[i32; 6]; TOTAL_REFS_PER_FRAME],
    pub(super) lf_ref_deltas: [i8; TOTAL_REFS_PER_FRAME],
    pub(super) lf_mode_deltas: [i8; 2],
    pub(super) feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(super) feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(super) grain: FilmGrainParams,
}

impl Default for RefSlotMeta {
    fn default() -> Self {
        Self {
            valid: false,
            frame_id: 0,
            order_hint: 0,
            frame_type: KEY_FRAME,
            showable_frame: false,
            upscaled_width: 0,
            frame_height: 0,
            render_width: 0,
            render_height: 0,
            subsampling_x: true,
            subsampling_y: true,
            bit_depth: 8,
            saved_gm_params: [DEFAULT_GM_PARAMS; TOTAL_REFS_PER_FRAME],
            lf_ref_deltas: default_lf_ref_deltas(),
            lf_mode_deltas: [0; 2],
            feature_enabled: [[false; SEG_LVL_MAX]; MAX_SEGMENTS],
            feature_data: [[0; SEG_LVL_MAX]; MAX_SEGMENTS],
            grain: FilmGrainParams::default(),
        }
    }
}

#[inline]
pub(super) const fn default_lf_ref_deltas() -> [i8; TOTAL_REFS_PER_FRAME] {
    // INTRA=1, LAST=0, LAST2=0, LAST3=0, GOLDEN=-1, BWDREF=0, ALTREF2=-1, ALTREF=-1
    [1, 0, 0, 0, -1, 0, -1, -1]
}

/// AV1 §5.9.2 `uncompressed_header`.
#[derive(Clone, Copy)]
pub(super) struct FrameHeader {
    pub(super) show_existing_frame: bool,
    pub(super) frame_to_show_map_idx: usize,
    pub(super) frame_type: u8,
    pub(super) frame_is_intra: bool,
    pub(super) show_frame: bool,
    pub(super) showable_frame: bool,
    pub(super) disable_cdf_update: bool,
    pub(super) allow_screen_content_tools: bool,
    pub(super) force_integer_mv: bool,
    pub(super) current_frame_id: u32,
    pub(super) order_hint: i32,
    pub(super) order_hints: [i32; TOTAL_REFS_PER_FRAME],
    pub(super) ref_frame_sign_bias: [bool; TOTAL_REFS_PER_FRAME],
    pub(super) primary_ref_frame: u8,
    pub(super) refresh_frame_flags: u8,
    pub(super) allow_high_precision_mv: bool,
    pub(super) use_ref_frame_mvs: bool,
    pub(super) allow_intrabc: bool,
    pub(super) ref_frame_idx: [usize; REFS_PER_FRAME],
    pub(super) frame_width: u32,
    pub(super) frame_height: u32,
    pub(super) upscaled_width: u32,
    pub(super) render_width: u32,
    pub(super) render_height: u32,
    pub(super) use_superres: bool,
    pub(super) superres_denom: u32,
    pub(super) mi_cols: usize,
    pub(super) mi_rows: usize,
    pub(super) interpolation_filter: u8,
    pub(super) is_motion_mode_switchable: bool,
    pub(super) disable_frame_end_update_cdf: bool,
    // Tiles.
    pub(super) tile_cols: usize,
    pub(super) tile_rows: usize,
    pub(super) tile_cols_log2: u32,
    pub(super) tile_rows_log2: u32,
    pub(super) mi_col_starts: [usize; MAX_TILE_COLS + 1],
    pub(super) mi_row_starts: [usize; MAX_TILE_ROWS + 1],
    pub(super) context_update_tile_id: usize,
    pub(super) tile_size_bytes: usize,
    // Quantization.
    pub(super) base_q_idx: u8,
    pub(super) delta_q_y_dc: i32,
    pub(super) delta_q_u_dc: i32,
    pub(super) delta_q_u_ac: i32,
    pub(super) delta_q_v_dc: i32,
    pub(super) delta_q_v_ac: i32,
    pub(super) using_qmatrix: bool,
    pub(super) seg_qm_level: [[u8; MAX_SEGMENTS]; 3],
    pub(super) lossless_array: [bool; MAX_SEGMENTS],
    pub(super) coded_lossless: bool,
    pub(super) all_lossless: bool,
    // Segmentation.
    pub(super) segmentation_enabled: bool,
    pub(super) segmentation_update_map: bool,
    pub(super) segmentation_temporal_update: bool,
    pub(super) feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(super) feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub(super) seg_id_pre_skip: bool,
    pub(super) last_active_seg_id: u8,
    // Delta Q / LF.
    pub(super) delta_q_present: bool,
    pub(super) delta_q_res: u8,
    pub(super) delta_lf_present: bool,
    pub(super) delta_lf_res: u8,
    pub(super) delta_lf_multi: bool,
    // Loop filter.
    pub(super) loop_filter_level: [u8; 4],
    pub(super) loop_filter_sharpness: u8,
    pub(super) loop_filter_delta_enabled: bool,
    pub(super) loop_filter_ref_deltas: [i8; TOTAL_REFS_PER_FRAME],
    pub(super) loop_filter_mode_deltas: [i8; 2],
    // CDEF.
    pub(super) cdef_damping: u8,
    pub(super) cdef_bits: u8,
    pub(super) cdef_y_pri_strength: [u8; 8],
    pub(super) cdef_y_sec_strength: [u8; 8],
    pub(super) cdef_uv_pri_strength: [u8; 8],
    pub(super) cdef_uv_sec_strength: [u8; 8],
    // Loop restoration.
    pub(super) uses_lr: bool,
    pub(super) frame_restoration_type: [u8; 3],
    pub(super) loop_restoration_size: [u32; 3],
    // Modes & global motion.
    pub(super) tx_mode: u8,
    pub(super) reference_select: bool,
    pub(super) skip_mode_present: bool,
    pub(super) skip_mode_frame: [i8; 2],
    pub(super) allow_warped_motion: bool,
    pub(super) reduced_tx_set: bool,
    pub(super) gm_type: [u8; TOTAL_REFS_PER_FRAME],
    pub(super) gm_params: [[i32; 6]; TOTAL_REFS_PER_FRAME],
    pub(super) grain: FilmGrainParams,
}

impl FrameHeader {
    fn empty() -> Self {
        Self {
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type: KEY_FRAME,
            frame_is_intra: true,
            show_frame: true,
            showable_frame: false,
            disable_cdf_update: false,
            allow_screen_content_tools: false,
            force_integer_mv: false,
            current_frame_id: 0,
            order_hint: 0,
            order_hints: [0; TOTAL_REFS_PER_FRAME],
            ref_frame_sign_bias: [false; TOTAL_REFS_PER_FRAME],
            primary_ref_frame: PRIMARY_REF_NONE,
            refresh_frame_flags: 0,
            allow_high_precision_mv: false,
            use_ref_frame_mvs: false,
            allow_intrabc: false,
            ref_frame_idx: [0; REFS_PER_FRAME],
            frame_width: 0,
            frame_height: 0,
            upscaled_width: 0,
            render_width: 0,
            render_height: 0,
            use_superres: false,
            superres_denom: SUPERRES_NUM,
            mi_cols: 0,
            mi_rows: 0,
            interpolation_filter: EIGHTTAP,
            is_motion_mode_switchable: false,
            disable_frame_end_update_cdf: true,
            tile_cols: 1,
            tile_rows: 1,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            mi_col_starts: [0; MAX_TILE_COLS + 1],
            mi_row_starts: [0; MAX_TILE_ROWS + 1],
            context_update_tile_id: 0,
            tile_size_bytes: 1,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: false,
            seg_qm_level: [[15; MAX_SEGMENTS]; 3],
            lossless_array: [false; MAX_SEGMENTS],
            coded_lossless: false,
            all_lossless: false,
            segmentation_enabled: false,
            segmentation_update_map: false,
            segmentation_temporal_update: false,
            feature_enabled: [[false; SEG_LVL_MAX]; MAX_SEGMENTS],
            feature_data: [[0; SEG_LVL_MAX]; MAX_SEGMENTS],
            seg_id_pre_skip: false,
            last_active_seg_id: 0,
            delta_q_present: false,
            delta_q_res: 0,
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: true,
            loop_filter_ref_deltas: default_lf_ref_deltas(),
            loop_filter_mode_deltas: [0; 2],
            cdef_damping: 3,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; 8],
            cdef_y_sec_strength: [0; 8],
            cdef_uv_pri_strength: [0; 8],
            cdef_uv_sec_strength: [0; 8],
            uses_lr: false,
            frame_restoration_type: [RESTORE_NONE; 3],
            loop_restoration_size: [0; 3],
            tx_mode: ONLY_4X4,
            reference_select: false,
            skip_mode_present: false,
            skip_mode_frame: [LAST_FRAME, LAST_FRAME],
            allow_warped_motion: false,
            reduced_tx_set: false,
            gm_type: [IDENTITY; TOTAL_REFS_PER_FRAME],
            gm_params: [DEFAULT_GM_PARAMS; TOTAL_REFS_PER_FRAME],
            grain: FilmGrainParams::default(),
        }
    }

    #[inline]
    pub(super) fn seg_feature_active(&self, seg_id: usize, feature: usize) -> bool {
        self.segmentation_enabled && self.feature_enabled[seg_id][feature]
    }

    /// AV1 §7.12.2 `get_qindex(ignoreDeltaQ, segmentId)`.
    #[inline]
    pub(super) fn get_qindex(
        &self,
        ignore_delta_q: bool,
        seg_id: usize,
        current_q_index: i32,
    ) -> usize {
        if self.seg_feature_active(seg_id, SEG_LVL_ALT_Q) {
            let data = i32::from(self.feature_data[seg_id][SEG_LVL_ALT_Q]);
            let qindex = i32::from(self.base_q_idx) + data;
            if !ignore_delta_q && self.delta_q_present {
                (current_q_index + data).clamp(0, 255) as usize
            } else {
                qindex.clamp(0, 255) as usize
            }
        } else if !ignore_delta_q && self.delta_q_present {
            current_q_index.clamp(0, 255) as usize
        } else {
            usize::from(self.base_q_idx)
        }
    }

    /// Returns true if any CDEF preset has a non-zero strength.
    #[inline]
    pub(super) fn has_active_cdef(&self, num_planes: usize) -> bool {
        let count = 1usize << self.cdef_bits;
        for i in 0..count {
            if self.cdef_y_pri_strength[i] != 0 || self.cdef_y_sec_strength[i] != 0 {
                return true;
            }
            if num_planes > 1
                && (self.cdef_uv_pri_strength[i] != 0 || self.cdef_uv_sec_strength[i] != 0)
            {
                return true;
            }
        }
        false
    }
}

pub(super) struct HeaderParseCtx<'a> {
    pub(super) seq: &'a SequenceHeader,
    pub(super) refs: &'a mut [RefSlotMeta; NUM_REF_FRAMES],
    pub(super) temporal_id: u8,
    pub(super) spatial_id: u8,
    pub(super) budget: &'a ResourceBudget,
}

/// Parse AV1 §5.9.2 `uncompressed_header()`.
pub(super) fn parse_uncompressed_header(
    r: &mut BitReader<'_>,
    ctx: &mut HeaderParseCtx<'_>,
) -> ImgResult<FrameHeader> {
    let seq = ctx.seq;
    let mut fh = FrameHeader::empty();
    let all_frames = 0xFFu8;
    let error_resilient_mode = if seq.reduced_still_picture_header {
        fh.show_existing_frame = false;
        fh.frame_type = KEY_FRAME;
        fh.frame_is_intra = true;
        fh.show_frame = true;
        fh.showable_frame = false;
        true
    } else {
        fh.show_existing_frame = r.flag()?;
        if fh.show_existing_frame {
            let idx = r.f(3)? as usize;
            fh.frame_to_show_map_idx = idx;
            if seq.decoder_model_info_present && !seq.equal_picture_interval {
                let _ = r.f(seq.frame_presentation_time_length)?;
            }
            fh.refresh_frame_flags = 0;
            if !ctx.refs[idx].valid || !ctx.refs[idx].showable_frame {
                return Err(ImgError::malformed(
                    "AV1 show_existing_frame references invalid or non-showable slot",
                    None,
                ));
            }
            if seq.frame_id_numbers_present {
                let display_id = r.f(seq.id_len)?;
                if display_id != ctx.refs[idx].frame_id {
                    return Err(ImgError::malformed("AV1 display_frame_id mismatch", None));
                }
            }
            fh.frame_type = ctx.refs[idx].frame_type;
            if fh.frame_type == KEY_FRAME {
                fh.refresh_frame_flags = all_frames;
            }
            if seq.film_grain_params_present {
                fh.grain = ctx.refs[idx].grain;
            }
            return Ok(fh);
        }
        fh.frame_type = r.f(2)? as u8;
        fh.frame_is_intra = fh.frame_type == INTRA_ONLY_FRAME || fh.frame_type == KEY_FRAME;
        fh.show_frame = r.flag()?;
        if fh.show_frame && seq.decoder_model_info_present && !seq.equal_picture_interval {
            let _ = r.f(seq.frame_presentation_time_length)?;
        }
        fh.showable_frame = if fh.show_frame {
            fh.frame_type != KEY_FRAME
        } else {
            r.flag()?
        };
        if fh.frame_type == SWITCH_FRAME || (fh.frame_type == KEY_FRAME && fh.show_frame) {
            true
        } else {
            r.flag()?
        }
    };

    if fh.frame_type == KEY_FRAME && fh.show_frame {
        for slot in ctx.refs.iter_mut() {
            slot.valid = false;
            slot.order_hint = 0;
        }
        fh.order_hints = [0; TOTAL_REFS_PER_FRAME];
    }

    fh.disable_cdf_update = r.flag()?;
    fh.allow_screen_content_tools =
        if seq.seq_force_screen_content_tools == SELECT_SCREEN_CONTENT_TOOLS {
            r.flag()?
        } else {
            seq.seq_force_screen_content_tools != 0
        };
    fh.force_integer_mv = if fh.allow_screen_content_tools {
        if seq.seq_force_integer_mv == SELECT_INTEGER_MV {
            r.flag()?
        } else {
            seq.seq_force_integer_mv != 0
        }
    } else {
        false
    };
    if fh.frame_is_intra {
        fh.force_integer_mv = true;
    }

    if seq.frame_id_numbers_present {
        fh.current_frame_id = r.f(seq.id_len)?;
        mark_ref_frames(
            ctx.refs,
            fh.current_frame_id,
            seq.delta_frame_id_length,
            seq.id_len,
        );
    }

    let frame_size_override = if fh.frame_type == SWITCH_FRAME {
        true
    } else if seq.reduced_still_picture_header {
        false
    } else {
        r.flag()?
    };
    fh.order_hint = r.f(seq.order_hint_bits)? as i32;
    fh.primary_ref_frame = if fh.frame_is_intra || error_resilient_mode {
        PRIMARY_REF_NONE
    } else {
        r.f(3)? as u8
    };

    if seq.decoder_model_info_present && r.flag()? {
        for op in 0..seq.operating_points_cnt {
            if seq.decoder_model_present_for_op[op] {
                let idc = seq.operating_point_idc[op];
                let in_t = ((idc >> ctx.temporal_id) & 1) != 0;
                let in_s = ((idc >> (ctx.spatial_id + 8)) & 1) != 0;
                if idc == 0 || (in_t && in_s) {
                    let _ = r.f(seq.buffer_removal_time_length)?;
                }
            }
        }
    }

    fh.refresh_frame_flags =
        if fh.frame_type == SWITCH_FRAME || (fh.frame_type == KEY_FRAME && fh.show_frame) {
            all_frames
        } else {
            r.f(8)? as u8
        };

    if (!fh.frame_is_intra || fh.refresh_frame_flags != all_frames)
        && error_resilient_mode
        && seq.enable_order_hint
    {
        for slot in ctx.refs.iter_mut() {
            let hint = r.f(seq.order_hint_bits)? as i32;
            if hint != slot.order_hint {
                slot.valid = false;
            }
        }
    }

    if fh.frame_is_intra {
        parse_frame_size(r, seq, &mut fh, frame_size_override, ctx.budget)?;
        parse_render_size(r, &mut fh)?;
        if fh.allow_screen_content_tools && fh.upscaled_width == fh.frame_width {
            fh.allow_intrabc = r.flag()?;
        }
    } else {
        let short_sig = if seq.enable_order_hint {
            r.flag()?
        } else {
            false
        };
        if short_sig {
            let last_idx = r.f(3)? as usize;
            let gold_idx = r.f(3)? as usize;
            fh.ref_frame_idx = set_frame_refs(seq, ctx.refs, fh.order_hint, last_idx, gold_idx);
        }
        for i in 0..REFS_PER_FRAME {
            if !short_sig {
                fh.ref_frame_idx[i] = r.f(3)? as usize;
            }
            let ridx = fh.ref_frame_idx[i];
            if !ctx.refs[ridx].valid {
                return Err(ImgError::malformed(
                    "AV1 inter frame references invalid DPB slot",
                    None,
                ));
            }
            if seq.frame_id_numbers_present {
                let delta = r.f(seq.delta_frame_id_length)? + 1;
                let modulus = 1u32 << seq.id_len;
                let expected = (fh.current_frame_id + modulus - delta) % modulus;
                if expected != ctx.refs[ridx].frame_id {
                    return Err(ImgError::malformed("AV1 reference frame_id mismatch", None));
                }
            }
        }
        if frame_size_override && !error_resilient_mode {
            parse_frame_size_with_refs(r, seq, ctx.refs, &mut fh, ctx.budget)?;
        } else {
            parse_frame_size(r, seq, &mut fh, frame_size_override, ctx.budget)?;
            parse_render_size(r, &mut fh)?;
        }
        // Validate §6.8.2 reference frame scaling & format compatibility.
        for &ridx in &fh.ref_frame_idx {
            let rm = &ctx.refs[ridx];
            if rm.bit_depth != seq.color.bit_depth
                || rm.subsampling_x != seq.color.subsampling_x
                || rm.subsampling_y != seq.color.subsampling_y
            {
                return Err(ImgError::malformed(
                    "AV1 reference frame format mismatch",
                    None,
                ));
            }
            let fw = u64::from(fh.frame_width);
            let fht = u64::from(fh.frame_height);
            let rw = u64::from(rm.upscaled_width);
            let rh = u64::from(rm.frame_height);
            if 2 * fw < rw || 2 * fht < rh || fw > 16 * rw || fht > 16 * rh {
                return Err(ImgError::malformed(
                    "AV1 reference frame scaling ratio out of bounds",
                    None,
                ));
            }
        }
        fh.allow_high_precision_mv = if fh.force_integer_mv {
            false
        } else {
            r.flag()?
        };
        fh.interpolation_filter = if r.flag()? { SWITCHABLE } else { r.f(2)? as u8 };
        fh.is_motion_mode_switchable = r.flag()?;
        fh.use_ref_frame_mvs = if error_resilient_mode || !seq.enable_ref_frame_mvs {
            false
        } else {
            r.flag()?
        };
        for i in 0..REFS_PER_FRAME {
            let rf = (LAST_FRAME as usize) + i;
            let hint = ctx.refs[fh.ref_frame_idx[i]].order_hint;
            fh.order_hints[rf] = hint;
            fh.ref_frame_sign_bias[rf] =
                seq.enable_order_hint && seq.get_relative_dist(hint, fh.order_hint) > 0;
        }
    }

    fh.disable_frame_end_update_cdf = if seq.reduced_still_picture_header || fh.disable_cdf_update {
        true
    } else {
        r.flag()?
    };

    let prev_gm_params = if fh.primary_ref_frame == PRIMARY_REF_NONE {
        // setup_past_independence() defaults already set in FrameHeader::empty().
        [DEFAULT_GM_PARAMS; TOTAL_REFS_PER_FRAME]
    } else {
        let prev = &ctx.refs[fh.ref_frame_idx[usize::from(fh.primary_ref_frame)]];
        fh.loop_filter_ref_deltas = prev.lf_ref_deltas;
        fh.loop_filter_mode_deltas = prev.lf_mode_deltas;
        fh.feature_enabled = prev.feature_enabled;
        fh.feature_data = prev.feature_data;
        prev.saved_gm_params
    };

    parse_tile_info(r, seq, &mut fh, ctx.budget)?;
    let (qm_y, qm_u, qm_v) = parse_quantization_params(r, seq, &mut fh)?;
    parse_segmentation_params(r, &mut fh)?;

    // delta_q_params (§5.9.17) & delta_lf_params (§5.9.18).
    if fh.base_q_idx > 0 {
        fh.delta_q_present = r.flag()?;
    }
    if fh.delta_q_present {
        fh.delta_q_res = r.f(2)? as u8;
        if !fh.allow_intrabc {
            fh.delta_lf_present = r.flag()?;
        }
        if fh.delta_lf_present {
            fh.delta_lf_res = r.f(2)? as u8;
            fh.delta_lf_multi = r.flag()?;
        }
    }

    fh.coded_lossless = true;
    for seg in 0..MAX_SEGMENTS {
        let qi = fh.get_qindex(true, seg, i32::from(fh.base_q_idx));
        let ll = qi == 0
            && fh.delta_q_y_dc == 0
            && fh.delta_q_u_ac == 0
            && fh.delta_q_u_dc == 0
            && fh.delta_q_v_ac == 0
            && fh.delta_q_v_dc == 0;
        fh.lossless_array[seg] = ll;
        if !ll {
            fh.coded_lossless = false;
        }
        if fh.using_qmatrix {
            if ll {
                fh.seg_qm_level[0][seg] = 15;
                fh.seg_qm_level[1][seg] = 15;
                fh.seg_qm_level[2][seg] = 15;
            } else {
                fh.seg_qm_level[0][seg] = qm_y;
                fh.seg_qm_level[1][seg] = qm_u;
                fh.seg_qm_level[2][seg] = qm_v;
            }
        }
    }
    fh.all_lossless = fh.coded_lossless && fh.frame_width == fh.upscaled_width;

    parse_loop_filter_params(r, seq, &mut fh)?;
    parse_cdef_params(r, seq, &mut fh)?;
    parse_lr_params(r, seq, &mut fh)?;

    fh.tx_mode = if fh.coded_lossless {
        ONLY_4X4
    } else if r.flag()? {
        TX_MODE_SELECT
    } else {
        TX_MODE_LARGEST
    };
    fh.reference_select = if fh.frame_is_intra { false } else { r.flag()? };
    parse_skip_mode_params(r, seq, ctx.refs, &mut fh)?;

    fh.allow_warped_motion =
        if fh.frame_is_intra || error_resilient_mode || !seq.enable_warped_motion {
            false
        } else {
            r.flag()?
        };
    fh.reduced_tx_set = r.flag()?;
    parse_global_motion_params(r, &mut fh, &prev_gm_params)?;
    fh.grain = parse_film_grain_params(r, seq, ctx.refs, &fh)?;
    Ok(fh)
}

fn mark_ref_frames(
    refs: &mut [RefSlotMeta; NUM_REF_FRAMES],
    current_frame_id: u32,
    diff_len: u32,
    id_len: u32,
) {
    let span = 1u32 << diff_len;
    let modulus = 1u32 << id_len;
    for slot in refs.iter_mut() {
        if current_frame_id > span {
            if slot.frame_id > current_frame_id || slot.frame_id < current_frame_id - span {
                slot.valid = false;
            }
        } else if slot.frame_id > current_frame_id
            && slot.frame_id < modulus + current_frame_id - span
        {
            slot.valid = false;
        }
    }
}

/// AV1 §7.8 `set_frame_refs()`.
fn set_frame_refs(
    seq: &SequenceHeader,
    refs: &[RefSlotMeta; NUM_REF_FRAMES],
    order_hint: i32,
    last_idx: usize,
    gold_idx: usize,
) -> [usize; REFS_PER_FRAME] {
    let mut out = [-1i32; REFS_PER_FRAME];
    out[0] = last_idx as i32;
    out[(GOLDEN_FRAME - LAST_FRAME) as usize] = gold_idx as i32;
    let mut used = [false; NUM_REF_FRAMES];
    used[last_idx] = true;
    used[gold_idx] = true;
    let cur_hint = 1i32 << (seq.order_hint_bits - 1);
    let mut shifted = [0i32; NUM_REF_FRAMES];
    for i in 0..NUM_REF_FRAMES {
        shifted[i] = cur_hint + seq.get_relative_dist(refs[i].order_hint, order_hint);
    }

    let find_latest_bwd = |used: &[bool; NUM_REF_FRAMES]| -> i32 {
        let (mut best, mut best_h) = (-1i32, 0i32);
        for i in 0..NUM_REF_FRAMES {
            let h = shifted[i];
            if !used[i] && h >= cur_hint && (best < 0 || h >= best_h) {
                best = i as i32;
                best_h = h;
            }
        }
        best
    };
    let find_earliest_bwd = |used: &[bool; NUM_REF_FRAMES]| -> i32 {
        let (mut best, mut best_h) = (-1i32, 0i32);
        for i in 0..NUM_REF_FRAMES {
            let h = shifted[i];
            if !used[i] && h >= cur_hint && (best < 0 || h < best_h) {
                best = i as i32;
                best_h = h;
            }
        }
        best
    };
    let find_latest_fwd = |used: &[bool; NUM_REF_FRAMES]| -> i32 {
        let (mut best, mut best_h) = (-1i32, 0i32);
        for i in 0..NUM_REF_FRAMES {
            let h = shifted[i];
            if !used[i] && h < cur_hint && (best < 0 || h >= best_h) {
                best = i as i32;
                best_h = h;
            }
        }
        best
    };

    let r = find_latest_bwd(&used);
    if r >= 0 {
        out[(ALTREF_FRAME - LAST_FRAME) as usize] = r;
        used[r as usize] = true;
    }
    let r = find_earliest_bwd(&used);
    if r >= 0 {
        out[(BWDREF_FRAME - LAST_FRAME) as usize] = r;
        used[r as usize] = true;
    }
    let r = find_earliest_bwd(&used);
    if r >= 0 {
        out[(ALTREF2_FRAME - LAST_FRAME) as usize] = r;
        used[r as usize] = true;
    }
    for &rf in &t::REF_FRAME_LIST {
        let slot = usize::from(rf) - (LAST_FRAME as usize);
        if out[slot] < 0 {
            let r = find_latest_fwd(&used);
            if r >= 0 {
                out[slot] = r;
                used[r as usize] = true;
            }
        }
    }
    let (mut fallback, mut best_h) = (0usize, shifted[0]);
    for (i, &h) in shifted.iter().enumerate().skip(1) {
        if h < best_h {
            fallback = i;
            best_h = h;
        }
    }
    let mut res = [fallback; REFS_PER_FRAME];
    for i in 0..REFS_PER_FRAME {
        if out[i] >= 0 {
            res[i] = out[i] as usize;
        }
    }
    res
}

fn parse_superres_and_compute_size(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if fh.frame_width > seq.max_frame_width || fh.frame_height > seq.max_frame_height {
        return Err(ImgError::malformed(
            "AV1 frame dimensions exceed sequence header maximum",
            None,
        ));
    }
    budget.check_dimensions(fh.frame_width, fh.frame_height)?;
    fh.use_superres = if seq.enable_superres {
        r.flag()?
    } else {
        false
    };
    fh.superres_denom = if fh.use_superres {
        r.f(SUPERRES_DENOM_BITS)? + SUPERRES_DENOM_MIN
    } else {
        SUPERRES_NUM
    };
    fh.upscaled_width = fh.frame_width;
    let num =
        u64::from(fh.upscaled_width) * u64::from(SUPERRES_NUM) + u64::from(fh.superres_denom / 2);
    fh.frame_width = (num / u64::from(fh.superres_denom)) as u32;
    if fh.frame_width == 0 || fh.frame_height == 0 {
        return Err(ImgError::malformed("AV1 zero frame dimension", None));
    }
    fh.mi_cols = 2 * ((fh.frame_width as usize + 7) >> 3);
    fh.mi_rows = 2 * ((fh.frame_height as usize + 7) >> 3);
    Ok(())
}

fn parse_frame_size(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
    override_flag: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if override_flag {
        fh.frame_width = r.f(seq.frame_width_bits)? + 1;
        fh.frame_height = r.f(seq.frame_height_bits)? + 1;
    } else {
        fh.frame_width = seq.max_frame_width;
        fh.frame_height = seq.max_frame_height;
    }
    parse_superres_and_compute_size(r, seq, fh, budget)
}

fn parse_render_size(r: &mut BitReader<'_>, fh: &mut FrameHeader) -> ImgResult<()> {
    if r.flag()? {
        fh.render_width = r.f(16)? + 1;
        fh.render_height = r.f(16)? + 1;
    } else {
        fh.render_width = fh.upscaled_width;
        fh.render_height = fh.frame_height;
    }
    Ok(())
}

fn parse_frame_size_with_refs(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &[RefSlotMeta; NUM_REF_FRAMES],
    fh: &mut FrameHeader,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let mut found = false;
    for i in 0..REFS_PER_FRAME {
        if r.flag()? {
            let rm = &refs[fh.ref_frame_idx[i]];
            fh.upscaled_width = rm.upscaled_width;
            fh.frame_width = rm.upscaled_width;
            fh.frame_height = rm.frame_height;
            fh.render_width = rm.render_width;
            fh.render_height = rm.render_height;
            found = true;
            break;
        }
    }
    if !found {
        parse_frame_size(r, seq, fh, true, budget)?;
        parse_render_size(r, fh)
    } else {
        parse_superres_and_compute_size(r, seq, fh, budget)
    }
}

fn tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut k = 0u32;
    while ((u64::from(blk_size)) << k) < u64::from(target) {
        k += 1;
    }
    k
}

fn parse_tile_info(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let sb_shift = if seq.use_128x128_superblock { 5 } else { 4 };
    let sb_cols = (fh.mi_cols as u32).div_ceil(1 << sb_shift);
    let sb_rows = (fh.mi_rows as u32).div_ceil(1 << sb_shift);
    let sb_size = sb_shift + 2;
    let max_tile_width_sb = MAX_TILE_WIDTH >> sb_size;
    let mut max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS as u32));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS as u32));
    let sb_area = sb_rows.saturating_mul(sb_cols);
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_area));

    if r.flag()? {
        let mut cols_log2 = min_log2_tile_cols;
        while cols_log2 < max_log2_tile_cols {
            if r.flag()? {
                cols_log2 += 1;
            } else {
                break;
            }
        }
        let tile_w_sb = sb_cols.div_ceil(1u32 << cols_log2);
        let mut i = 0usize;
        let mut start_sb = 0u32;
        while start_sb < sb_cols {
            if i >= MAX_TILE_COLS {
                return Err(ImgError::malformed("AV1 TileCols exceeds 64", None));
            }
            fh.mi_col_starts[i] = (start_sb as usize) << sb_shift;
            i += 1;
            start_sb += tile_w_sb;
        }
        fh.mi_col_starts[i] = fh.mi_cols;
        fh.tile_cols = i;
        fh.tile_cols_log2 = cols_log2;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(cols_log2);
        let mut rows_log2 = min_log2_tile_rows;
        while rows_log2 < max_log2_tile_rows {
            if r.flag()? {
                rows_log2 += 1;
            } else {
                break;
            }
        }
        let tile_h_sb = sb_rows.div_ceil(1u32 << rows_log2);
        let mut i = 0usize;
        let mut start_sb = 0u32;
        while start_sb < sb_rows {
            if i >= MAX_TILE_ROWS {
                return Err(ImgError::malformed("AV1 TileRows exceeds 64", None));
            }
            fh.mi_row_starts[i] = (start_sb as usize) << sb_shift;
            i += 1;
            start_sb += tile_h_sb;
        }
        fh.mi_row_starts[i] = fh.mi_rows;
        fh.tile_rows = i;
        fh.tile_rows_log2 = rows_log2;
    } else {
        let mut widest_tile_sb = 0u32;
        let mut start_sb = 0u32;
        let mut i = 0usize;
        while start_sb < sb_cols {
            if i >= MAX_TILE_COLS {
                return Err(ImgError::malformed("AV1 TileCols exceeds 64", None));
            }
            fh.mi_col_starts[i] = (start_sb as usize) << sb_shift;
            let max_w = (sb_cols - start_sb).min(max_tile_width_sb);
            let size_sb = r.ns(max_w)? + 1;
            widest_tile_sb = widest_tile_sb.max(size_sb);
            start_sb += size_sb;
            i += 1;
        }
        fh.mi_col_starts[i] = fh.mi_cols;
        fh.tile_cols = i;
        fh.tile_cols_log2 = tile_log2(1, i as u32);

        max_tile_area_sb = if min_log2_tiles > 0 {
            sb_area >> (min_log2_tiles + 1)
        } else {
            sb_area
        };
        let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb.max(1)).max(1);
        let mut start_sb = 0u32;
        let mut i = 0usize;
        while start_sb < sb_rows {
            if i >= MAX_TILE_ROWS {
                return Err(ImgError::malformed("AV1 TileRows exceeds 64", None));
            }
            fh.mi_row_starts[i] = (start_sb as usize) << sb_shift;
            let max_h = (sb_rows - start_sb).min(max_tile_height_sb);
            let size_sb = r.ns(max_h)? + 1;
            start_sb += size_sb;
            i += 1;
        }
        fh.mi_row_starts[i] = fh.mi_rows;
        fh.tile_rows = i;
        fh.tile_rows_log2 = tile_log2(1, i as u32);
    }

    let num_tiles = fh.tile_cols * fh.tile_rows;
    if (num_tiles as u64) > budget.max_tile_count {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TileCount,
            budget.max_tile_count,
            num_tiles as u64,
        ));
    }
    if fh.tile_cols_log2 > 0 || fh.tile_rows_log2 > 0 {
        let id = r.f(fh.tile_rows_log2 + fh.tile_cols_log2)? as usize;
        if id >= num_tiles {
            return Err(ImgError::malformed(
                "AV1 context_update_tile_id out of range",
                None,
            ));
        }
        fh.context_update_tile_id = id;
        fh.tile_size_bytes = (r.f(2)? + 1) as usize;
    } else {
        fh.context_update_tile_id = 0;
    }
    Ok(())
}

fn read_delta_q(r: &mut BitReader<'_>) -> ImgResult<i32> {
    if r.flag()? { r.su(7) } else { Ok(0) }
}

fn parse_quantization_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
) -> ImgResult<(u8, u8, u8)> {
    fh.base_q_idx = r.f(8)? as u8;
    fh.delta_q_y_dc = read_delta_q(r)?;
    if seq.color.num_planes > 1 {
        let diff_uv = if seq.color.separate_uv_delta_q {
            r.flag()?
        } else {
            false
        };
        fh.delta_q_u_dc = read_delta_q(r)?;
        fh.delta_q_u_ac = read_delta_q(r)?;
        if diff_uv {
            fh.delta_q_v_dc = read_delta_q(r)?;
            fh.delta_q_v_ac = read_delta_q(r)?;
        } else {
            fh.delta_q_v_dc = fh.delta_q_u_dc;
            fh.delta_q_v_ac = fh.delta_q_u_ac;
        }
    }
    fh.using_qmatrix = r.flag()?;
    if fh.using_qmatrix {
        let qm_y = r.f(4)? as u8;
        let qm_u = r.f(4)? as u8;
        let qm_v = if seq.color.separate_uv_delta_q {
            r.f(4)? as u8
        } else {
            qm_u
        };
        Ok((qm_y, qm_u, qm_v))
    } else {
        Ok((15, 15, 15))
    }
}

fn parse_segmentation_params(r: &mut BitReader<'_>, fh: &mut FrameHeader) -> ImgResult<()> {
    fh.segmentation_enabled = r.flag()?;
    if fh.segmentation_enabled {
        let update_data = if fh.primary_ref_frame == PRIMARY_REF_NONE {
            fh.segmentation_update_map = true;
            fh.segmentation_temporal_update = false;
            true
        } else {
            fh.segmentation_update_map = r.flag()?;
            fh.segmentation_temporal_update = if fh.segmentation_update_map {
                r.flag()?
            } else {
                false
            };
            r.flag()?
        };
        if update_data {
            for i in 0..MAX_SEGMENTS {
                for j in 0..SEG_LVL_MAX {
                    let en = r.flag()?;
                    fh.feature_enabled[i][j] = en;
                    let mut clipped = 0i32;
                    if en {
                        let bits = u32::from(t::SEGMENTATION_FEATURE_BITS[j]);
                        let limit = i32::from(t::SEGMENTATION_FEATURE_MAX[j]);
                        clipped = if t::SEGMENTATION_FEATURE_SIGNED[j] == 1 {
                            r.su(1 + bits)?.clamp(-limit, limit)
                        } else {
                            (r.f(bits)? as i32).clamp(0, limit)
                        };
                    }
                    fh.feature_data[i][j] = clipped as i16;
                }
            }
        }
    } else {
        fh.feature_enabled = [[false; SEG_LVL_MAX]; MAX_SEGMENTS];
        fh.feature_data = [[0; SEG_LVL_MAX]; MAX_SEGMENTS];
    }
    fh.seg_id_pre_skip = false;
    fh.last_active_seg_id = 0;
    for i in 0..MAX_SEGMENTS {
        for j in 0..SEG_LVL_MAX {
            if fh.feature_enabled[i][j] {
                fh.last_active_seg_id = i as u8;
                if j >= SEG_LVL_REF_FRAME {
                    fh.seg_id_pre_skip = true;
                }
            }
        }
    }
    Ok(())
}

fn parse_loop_filter_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
) -> ImgResult<()> {
    if fh.coded_lossless || fh.allow_intrabc {
        fh.loop_filter_level = [0; 4];
        fh.loop_filter_ref_deltas = default_lf_ref_deltas();
        fh.loop_filter_mode_deltas = [0; 2];
        return Ok(());
    }
    fh.loop_filter_level[0] = r.f(6)? as u8;
    fh.loop_filter_level[1] = r.f(6)? as u8;
    if seq.color.num_planes > 1 && (fh.loop_filter_level[0] != 0 || fh.loop_filter_level[1] != 0) {
        fh.loop_filter_level[2] = r.f(6)? as u8;
        fh.loop_filter_level[3] = r.f(6)? as u8;
    }
    fh.loop_filter_sharpness = r.f(3)? as u8;
    fh.loop_filter_delta_enabled = r.flag()?;
    if fh.loop_filter_delta_enabled && r.flag()? {
        for d in &mut fh.loop_filter_ref_deltas {
            if r.flag()? {
                *d = r.su(7)? as i8;
            }
        }
        for d in &mut fh.loop_filter_mode_deltas {
            if r.flag()? {
                *d = r.su(7)? as i8;
            }
        }
    }
    Ok(())
}

fn parse_cdef_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
) -> ImgResult<()> {
    if fh.coded_lossless || fh.allow_intrabc || !seq.enable_cdef {
        fh.cdef_bits = 0;
        fh.cdef_damping = 3;
        return Ok(());
    }
    fh.cdef_damping = (r.f(2)? + 3) as u8;
    fh.cdef_bits = r.f(2)? as u8;
    for i in 0..(1usize << fh.cdef_bits) {
        fh.cdef_y_pri_strength[i] = r.f(4)? as u8;
        let mut sec = r.f(2)? as u8;
        if sec == 3 {
            sec = 4;
        }
        fh.cdef_y_sec_strength[i] = sec;
        if seq.color.num_planes > 1 {
            fh.cdef_uv_pri_strength[i] = r.f(4)? as u8;
            let mut sec = r.f(2)? as u8;
            if sec == 3 {
                sec = 4;
            }
            fh.cdef_uv_sec_strength[i] = sec;
        }
    }
    Ok(())
}

fn parse_lr_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
) -> ImgResult<()> {
    if fh.all_lossless || fh.allow_intrabc || !seq.enable_restoration {
        fh.frame_restoration_type = [RESTORE_NONE; 3];
        fh.uses_lr = false;
        return Ok(());
    }
    let mut uses_chroma_lr = false;
    for i in 0..seq.color.num_planes {
        let lr_type = t::REMAP_LR_TYPE[r.f(2)? as usize];
        fh.frame_restoration_type[i] = lr_type;
        if lr_type != RESTORE_NONE {
            fh.uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    if fh.uses_lr {
        let mut shift = r.f(1)?;
        if seq.use_128x128_superblock {
            shift += 1;
        } else if shift != 0 {
            shift += r.f(1)?;
        }
        fh.loop_restoration_size[0] = RESTORATION_TILESIZE_MAX >> (2 - shift);
        let uv_shift = if seq.color.subsampling_x && seq.color.subsampling_y && uses_chroma_lr {
            r.f(1)?
        } else {
            0
        };
        fh.loop_restoration_size[1] = fh.loop_restoration_size[0] >> uv_shift;
        fh.loop_restoration_size[2] = fh.loop_restoration_size[0] >> uv_shift;
    }
    Ok(())
}

fn parse_skip_mode_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &[RefSlotMeta; NUM_REF_FRAMES],
    fh: &mut FrameHeader,
) -> ImgResult<()> {
    let mut allowed = false;
    if !fh.frame_is_intra && fh.reference_select && seq.enable_order_hint {
        let (mut fwd_idx, mut fwd_hint) = (-1i32, 0i32);
        let (mut bwd_idx, mut bwd_hint) = (-1i32, 0i32);
        for i in 0..REFS_PER_FRAME {
            let rh = refs[fh.ref_frame_idx[i]].order_hint;
            let d = seq.get_relative_dist(rh, fh.order_hint);
            if d < 0 {
                if fwd_idx < 0 || seq.get_relative_dist(rh, fwd_hint) > 0 {
                    fwd_idx = i as i32;
                    fwd_hint = rh;
                }
            } else if d > 0 && (bwd_idx < 0 || seq.get_relative_dist(rh, bwd_hint) < 0) {
                bwd_idx = i as i32;
                bwd_hint = rh;
            }
        }
        if fwd_idx >= 0 {
            if bwd_idx >= 0 {
                allowed = true;
                fh.skip_mode_frame = [
                    LAST_FRAME + fwd_idx.min(bwd_idx) as i8,
                    LAST_FRAME + fwd_idx.max(bwd_idx) as i8,
                ];
            } else {
                let (mut fwd2_idx, mut fwd2_hint) = (-1i32, 0i32);
                for i in 0..REFS_PER_FRAME {
                    let rh = refs[fh.ref_frame_idx[i]].order_hint;
                    if seq.get_relative_dist(rh, fwd_hint) < 0
                        && (fwd2_idx < 0 || seq.get_relative_dist(rh, fwd2_hint) > 0)
                    {
                        fwd2_idx = i as i32;
                        fwd2_hint = rh;
                    }
                }
                if fwd2_idx >= 0 {
                    allowed = true;
                    fh.skip_mode_frame = [
                        LAST_FRAME + fwd_idx.min(fwd2_idx) as i8,
                        LAST_FRAME + fwd_idx.max(fwd2_idx) as i8,
                    ];
                }
            }
        }
    }
    fh.skip_mode_present = if allowed { r.flag()? } else { false };
    Ok(())
}

/// AV1 §5.9.29 `inverse_recenter(r, v)`.
#[inline]
pub(super) fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if (v & 1) != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

fn decode_subexp(r: &mut BitReader<'_>, num_syms: i32) -> ImgResult<i32> {
    let mut i = 0u32;
    let mut mk = 0i32;
    let k = 3u32;
    loop {
        let b2 = if i != 0 { k + i - 1 } else { k };
        let a = 1i32 << b2;
        if num_syms <= mk + 3 * a {
            let final_bits = r.ns((num_syms - mk) as u32)? as i32;
            return Ok(final_bits + mk);
        }
        if r.flag()? {
            i += 1;
            mk += a;
        } else {
            return Ok((r.f(b2)? as i32) + mk);
        }
    }
}

fn decode_signed_subexp_with_ref(
    r: &mut BitReader<'_>,
    low: i32,
    high: i32,
    ref_val: i32,
) -> ImgResult<i32> {
    let mx = high - low;
    let rv = ref_val - low;
    let v = decode_subexp(r, mx)?;
    let x = if (rv << 1) <= mx {
        inverse_recenter(rv, v)
    } else {
        mx - 1 - inverse_recenter(mx - 1 - rv, v)
    };
    Ok(x + low)
}

fn read_global_param(
    r: &mut BitReader<'_>,
    gm_type: u8,
    idx: usize,
    allow_hp: bool,
    prev_val: i32,
) -> ImgResult<i32> {
    let (abs_bits, prec_bits) = if idx < 2 {
        if gm_type == TRANSLATION {
            let sub = u32::from(!allow_hp);
            (GM_ABS_TRANS_ONLY_BITS - sub, GM_TRANS_ONLY_PREC_BITS - sub)
        } else {
            (GM_ABS_TRANS_BITS, GM_TRANS_PREC_BITS)
        }
    } else {
        (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS)
    };
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if idx % 3 == 2 {
        1i32 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let rv = (prev_val >> prec_diff) - sub;
    let decoded = decode_signed_subexp_with_ref(r, -mx, mx + 1, rv)?;
    Ok((decoded << prec_diff) + round)
}

fn parse_global_motion_params(
    r: &mut BitReader<'_>,
    fh: &mut FrameHeader,
    prev_gm: &[[i32; 6]; TOTAL_REFS_PER_FRAME],
) -> ImgResult<()> {
    if fh.frame_is_intra {
        return Ok(());
    }
    let hp = fh.allow_high_precision_mv;
    for (rf, pgm) in prev_gm
        .iter()
        .enumerate()
        .take(ALTREF_FRAME as usize + 1)
        .skip(LAST_FRAME as usize)
    {
        let ty = if r.flag()? {
            if r.flag()? {
                ROTZOOM
            } else if r.flag()? {
                TRANSLATION
            } else {
                AFFINE
            }
        } else {
            IDENTITY
        };
        fh.gm_type[rf] = ty;
        if ty >= ROTZOOM {
            fh.gm_params[rf][2] = read_global_param(r, ty, 2, hp, pgm[2])?;
            fh.gm_params[rf][3] = read_global_param(r, ty, 3, hp, pgm[3])?;
            if ty == AFFINE {
                fh.gm_params[rf][4] = read_global_param(r, ty, 4, hp, pgm[4])?;
                fh.gm_params[rf][5] = read_global_param(r, ty, 5, hp, pgm[5])?;
            } else {
                fh.gm_params[rf][4] = -fh.gm_params[rf][3];
                fh.gm_params[rf][5] = fh.gm_params[rf][2];
            }
        }
        if ty >= TRANSLATION {
            fh.gm_params[rf][0] = read_global_param(r, ty, 0, hp, pgm[0])?;
            fh.gm_params[rf][1] = read_global_param(r, ty, 1, hp, pgm[1])?;
        }
    }
    Ok(())
}

fn read_grain_points<const N: usize>(
    r: &mut BitReader<'_>,
    vals: &mut [u8; N],
    scales: &mut [u8; N],
) -> ImgResult<u8> {
    let count = r.f(4)? as usize;
    if count > N {
        return Err(ImgError::malformed(
            "AV1 film grain point count out of range",
            None,
        ));
    }
    for i in 0..count {
        vals[i] = r.f(8)? as u8;
        if i > 0 && vals[i] <= vals[i - 1] {
            return Err(ImgError::malformed(
                "AV1 film grain point values not strictly increasing",
                None,
            ));
        }
        scales[i] = r.f(8)? as u8;
    }
    Ok(count as u8)
}

fn parse_film_grain_params(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    refs: &[RefSlotMeta; NUM_REF_FRAMES],
    fh: &FrameHeader,
) -> ImgResult<FilmGrainParams> {
    let mut g = FilmGrainParams::default();
    if !seq.film_grain_params_present || (!fh.show_frame && !fh.showable_frame) {
        return Ok(g);
    }
    g.apply_grain = r.flag()?;
    if !g.apply_grain {
        return Ok(g);
    }
    g.grain_seed = r.f(16)? as u16;
    let update_grain = if fh.frame_type == INTER_FRAME {
        r.flag()?
    } else {
        true
    };
    if !update_grain {
        let ref_idx = r.f(3)? as usize;
        if !refs[ref_idx].valid {
            return Err(ImgError::malformed(
                "AV1 film_grain_params_ref_idx references invalid slot",
                None,
            ));
        }
        let seed = g.grain_seed;
        g = refs[ref_idx].grain;
        g.grain_seed = seed;
        return Ok(g);
    }
    g.num_y_points = read_grain_points(r, &mut g.point_y_value, &mut g.point_y_scaling)?;
    g.chroma_scaling_from_luma = if seq.color.mono_chrome {
        false
    } else {
        r.flag()?
    };
    if !(seq.color.mono_chrome
        || g.chroma_scaling_from_luma
        || (seq.color.subsampling_x && seq.color.subsampling_y && g.num_y_points == 0))
    {
        g.num_cb_points = read_grain_points(r, &mut g.point_cb_value, &mut g.point_cb_scaling)?;
        g.num_cr_points = read_grain_points(r, &mut g.point_cr_value, &mut g.point_cr_scaling)?;
    }
    g.grain_scaling_minus_8 = r.f(2)? as u8;
    g.ar_coeff_lag = r.f(2)? as u8;
    let lag = usize::from(g.ar_coeff_lag);
    let num_pos_luma = 2 * lag * (lag + 1);
    let num_pos_chroma = if g.num_y_points > 0 {
        for c in &mut g.ar_coeffs_y_plus_128[..num_pos_luma] {
            *c = r.f(8)? as u8;
        }
        num_pos_luma + 1
    } else {
        num_pos_luma
    };
    if g.chroma_scaling_from_luma || g.num_cb_points > 0 {
        for c in &mut g.ar_coeffs_cb_plus_128[..num_pos_chroma] {
            *c = r.f(8)? as u8;
        }
    }
    if g.chroma_scaling_from_luma || g.num_cr_points > 0 {
        for c in &mut g.ar_coeffs_cr_plus_128[..num_pos_chroma] {
            *c = r.f(8)? as u8;
        }
    }
    g.ar_coeff_shift_minus_6 = r.f(2)? as u8;
    g.grain_scale_shift = r.f(2)? as u8;
    if g.num_cb_points > 0 {
        g.cb_mult = r.f(8)? as u8;
        g.cb_luma_mult = r.f(8)? as u8;
        g.cb_offset = r.f(9)? as u16;
    }
    if g.num_cr_points > 0 {
        g.cr_mult = r.f(8)? as u8;
        g.cr_luma_mult = r.f(8)? as u8;
        g.cr_offset = r.f(9)? as u16;
    }
    g.overlap_flag = r.flag()?;
    g.clip_to_restricted_range = r.flag()?;
    Ok(g)
}
