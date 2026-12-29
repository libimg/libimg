//! AV1 OBU framing (§5.3), sequence header & color config (§5.5), uncompressed
//! keyframe header (§5.9), uniform tile layout (§5.9.15), Annex A level
//! selection, and 4-byte `AV1CodecConfigurationRecord` (`av1C`).

use libimg_core::{ImgError, ImgResult};

use super::ec::LiveBudget;

pub(super) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(super) const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub(super) const OBU_FRAME: u8 = 6;

const MAX_TILE_WIDTH: usize = 4096;
const MAX_TILE_AREA: usize = 4096 * 2304;
const MAX_TILE_COLS: usize = 64;
const MAX_TILE_ROWS: usize = 64;
const SB_SHIFT: usize = 4; // 64x64 superblock = 16 MI units (4 px each).
const SB_SIZE_LOG2: usize = 6;

/// Maximum coded AV1 frame dimension (`frame_width_bits_minus_1` is 4 bits -> 16 bits).
pub(in crate::avif_codec) const AV1_MAX_DIMENSION: u32 = 65_536;

/// Chroma sampling format supported by the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::avif_codec) enum ChromaFormat {
    /// Monochrome `4:0:0` (`seq_profile = 0`, `mono_chrome = 1`, `subsampling = 1, 1`).
    Mono400,
    /// `4:2:0` (`seq_profile = 0`, `mono_chrome = 0`, `subsampling = 1, 1`).
    Yuv420,
    /// `4:4:4` (`seq_profile = 1`, `mono_chrome = 0`, `subsampling = 0, 0`).
    Yuv444,
}

impl ChromaFormat {
    #[inline]
    pub(in crate::avif_codec) const fn seq_profile(self) -> u8 {
        match self {
            Self::Mono400 | Self::Yuv420 => 0,
            Self::Yuv444 => 1,
        }
    }

    #[inline]
    pub(in crate::avif_codec) const fn is_mono(self) -> bool {
        matches!(self, Self::Mono400)
    }

    #[inline]
    pub(in crate::avif_codec) const fn num_planes(self) -> usize {
        if self.is_mono() { 1 } else { 3 }
    }

    #[inline]
    pub(in crate::avif_codec) const fn subsampling(self) -> (usize, usize) {
        match self {
            Self::Mono400 | Self::Yuv420 => (1, 1),
            Self::Yuv444 => (0, 0),
        }
    }
}

/// AV1 `color_config()` parameters (§5.5.2, ITU-T H.273).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::avif_codec) struct Av1ColorConfig {
    pub(in crate::avif_codec) bit_depth: u8,
    pub(in crate::avif_codec) chroma: ChromaFormat,
    pub(in crate::avif_codec) color_primaries: u8,
    pub(in crate::avif_codec) transfer_characteristics: u8,
    pub(in crate::avif_codec) matrix_coefficients: u8,
    pub(in crate::avif_codec) full_range: bool,
}

impl Av1ColorConfig {
    #[inline]
    pub(super) const fn is_implicit_srgb_identity(self) -> bool {
        !self.chroma.is_mono()
            && self.color_primaries == 1
            && self.transfer_characteristics == 13
            && self.matrix_coefficients == 0
    }
}

/// Fixed-capacity MSB-first bit writer for tiny OBU headers (sequence and
/// uncompressed frame headers are always well under 64 bytes).
pub(super) struct HeaderBits {
    buf: [u8; 64],
    len: usize,
    cur: u8,
    nbits: u32,
}

impl HeaderBits {
    pub(super) const fn new() -> Self {
        Self {
            buf: [0; 64],
            len: 0,
            cur: 0,
            nbits: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) -> ImgResult<()> {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.nbits += 1;
        if self.nbits == 8 {
            if self.len >= self.buf.len() {
                return Err(ImgError::overflow("av1_header_bits", None, None));
            }
            self.buf[self.len] = self.cur;
            self.len += 1;
            self.cur = 0;
            self.nbits = 0;
        }
        Ok(())
    }

    fn write_bits(&mut self, val: u32, n: u32) -> ImgResult<()> {
        for i in (0..n).rev() {
            self.write_bit(((val >> i) & 1) != 0)?;
        }
        Ok(())
    }

    /// AV1 §5.3.4 `trailing_bits`: one `1` bit followed by zeros to byte boundary.
    fn write_trailing_bits(&mut self) -> ImgResult<()> {
        self.write_bit(true)?;
        self.byte_align()
    }

    /// AV1 §5.3.5 `byte_alignment`: zeros to byte boundary.
    fn byte_align(&mut self) -> ImgResult<()> {
        while self.nbits != 0 {
            self.write_bit(false)?;
        }
        Ok(())
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// AV1 §5.9.16 `tile_log2(blkSize, target)`.
fn tile_log2(blk_size: usize, target: usize) -> usize {
    let mut k = 0usize;
    while blk_size.saturating_mul(1usize << k) < target {
        k += 1;
    }
    k
}

/// Uniform tile grid satisfying AV1 §5.9.15 (`MAX_TILE_WIDTH`, `MAX_TILE_AREA`,
/// `MAX_TILE_COLS`, `MAX_TILE_ROWS`) for 64×64 superblocks.
pub(super) struct TileLayout {
    pub(super) mi_cols: usize,
    pub(super) mi_rows: usize,
    pub(super) tile_cols: usize,
    pub(super) tile_rows: usize,
    pub(super) tile_cols_log2: usize,
    pub(super) tile_rows_log2: usize,
    min_log2_tile_cols: usize,
    max_log2_tile_cols: usize,
    min_log2_tile_rows: usize,
    max_log2_tile_rows: usize,
    pub(super) mi_col_starts: [usize; MAX_TILE_COLS + 1],
    pub(super) mi_row_starts: [usize; MAX_TILE_ROWS + 1],
}

impl TileLayout {
    pub(super) fn compute(width: u32, height: u32) -> ImgResult<Self> {
        Self::compute_with_hint(width, height, 0, 0)
    }

    /// Compute a uniform AV1 §5.9.15 tile grid honoring requested
    /// `(req_cols_log2, req_rows_log2)` clamped into the normative
    /// `[min_log2, max_log2]` bounds and `MAX_TILE_WIDTH` / `MAX_TILE_AREA`.
    pub(super) fn compute_with_hint(
        width: u32,
        height: u32,
        req_cols_log2: usize,
        req_rows_log2: usize,
    ) -> ImgResult<Self> {
        // AV1 §5.9.9 `compute_image_size`.
        let mi_cols = 2 * ((width as usize + 7) >> 3);
        let mi_rows = 2 * ((height as usize + 7) >> 3);
        let sb_cols = (mi_cols + 15) >> SB_SHIFT;
        let sb_rows = (mi_rows + 15) >> SB_SHIFT;
        let max_tile_width_sb = MAX_TILE_WIDTH >> SB_SIZE_LOG2; // 64
        let max_tile_area_sb = MAX_TILE_AREA >> (2 * SB_SIZE_LOG2); // 2304
        let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let sb_area = sb_rows.checked_mul(sb_cols).ok_or_else(|| {
            ImgError::overflow("av1_sb_area", Some(sb_rows as u64), Some(sb_cols as u64))
        })?;
        let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_area));

        let mut tile_cols_log2 = if min_log2_tile_cols <= max_log2_tile_cols {
            req_cols_log2.clamp(min_log2_tile_cols, max_log2_tile_cols)
        } else {
            min_log2_tile_cols
        };
        while tile_cols_log2 < max_log2_tile_cols
            && min_log2_tiles.saturating_sub(tile_cols_log2) > max_log2_tile_rows
        {
            tile_cols_log2 += 1;
        }
        let tile_width_sb = sb_cols.div_ceil(1usize << tile_cols_log2);
        let min_log2_tile_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
        let mut tile_rows_log2 = if min_log2_tile_rows <= max_log2_tile_rows {
            req_rows_log2.clamp(min_log2_tile_rows, max_log2_tile_rows)
        } else {
            min_log2_tile_rows
        };
        while tile_rows_log2 < max_log2_tile_rows
            && tile_width_sb.saturating_mul(sb_rows.div_ceil(1usize << tile_rows_log2))
                > max_tile_area_sb
        {
            tile_rows_log2 += 1;
        }
        let tile_height_sb = sb_rows.div_ceil(1usize << tile_rows_log2);
        if tile_width_sb > max_tile_width_sb
            || tile_width_sb.saturating_mul(tile_height_sb) > max_tile_area_sb
        {
            return Err(ImgError::unsupported(
                format!("AV1 frame {width}x{height} exceeds uniform tile grid limits"),
                None,
            ));
        }

        let mut mi_col_starts = [0usize; MAX_TILE_COLS + 1];
        let mut tile_cols = 0usize;
        let mut start_sb = 0usize;
        while start_sb < sb_cols {
            if tile_cols >= MAX_TILE_COLS {
                return Err(ImgError::unsupported(
                    "AV1 frame exceeds MAX_TILE_COLS (64)",
                    None,
                ));
            }
            mi_col_starts[tile_cols] = start_sb << SB_SHIFT;
            tile_cols += 1;
            start_sb += tile_width_sb;
        }
        mi_col_starts[tile_cols] = mi_cols;

        let mut mi_row_starts = [0usize; MAX_TILE_ROWS + 1];
        let mut tile_rows = 0usize;
        let mut start_sb = 0usize;
        while start_sb < sb_rows {
            if tile_rows >= MAX_TILE_ROWS {
                return Err(ImgError::unsupported(
                    "AV1 frame exceeds MAX_TILE_ROWS (64)",
                    None,
                ));
            }
            mi_row_starts[tile_rows] = start_sb << SB_SHIFT;
            tile_rows += 1;
            start_sb += tile_height_sb;
        }
        mi_row_starts[tile_rows] = mi_rows;

        Ok(Self {
            mi_cols,
            mi_rows,
            tile_cols,
            tile_rows,
            tile_cols_log2,
            tile_rows_log2,
            min_log2_tile_cols,
            max_log2_tile_cols,
            min_log2_tile_rows,
            max_log2_tile_rows,
            mi_col_starts,
            mi_row_starts,
        })
    }

    #[inline]
    pub(super) const fn num_tiles(&self) -> usize {
        self.tile_cols * self.tile_rows
    }
}

/// Select the lowest AV1 Annex A `seq_level_idx` covering the frame's coded
/// dimensions and tile counts, or `31` (maximum parameters) above level 6.3.
pub(super) fn select_seq_level_idx(
    width: u32,
    height: u32,
    tile_cols: usize,
    num_tiles: usize,
) -> u8 {
    // (seq_level_idx, MaxPicSize, MaxHSize, MaxVSize, MaxTiles, MaxTileCols)
    const LEVELS: [(u8, u64, u32, u32, usize, usize); 7] = [
        (0, 147_456, 2048, 1152, 8, 4),         // 2.0
        (1, 278_784, 2816, 1584, 8, 4),         // 2.1
        (4, 665_856, 4352, 2448, 16, 6),        // 3.0
        (5, 1_065_024, 5504, 3096, 16, 6),      // 3.1
        (8, 2_359_296, 6144, 3456, 32, 8),      // 4.0
        (12, 8_912_896, 8192, 4352, 64, 8),     // 5.0
        (16, 35_651_584, 16384, 8704, 128, 16), // 6.0
    ];
    let pic_size = u64::from(width) * u64::from(height);
    for &(idx, max_pic, max_h, max_v, max_tiles, max_tcols) in &LEVELS {
        if pic_size <= max_pic
            && width <= max_h
            && height <= max_v
            && num_tiles <= max_tiles
            && tile_cols <= max_tcols
        {
            return idx;
        }
    }
    31
}

/// Build the 4-byte `AV1CodecConfigurationRecord` (AV1-ISOBMFF §2.3.3) with no
/// embedded `configOBUs` (per AVIF v1.1.0 §2.2.1).
pub(super) fn build_av1c(color: Av1ColorConfig, seq_level_idx: u8) -> [u8; 4] {
    let profile = color.chroma.seq_profile() & 0x07;
    let high_bd = u8::from(color.bit_depth > 8);
    let mono = u8::from(color.chroma.is_mono());
    let (sx, sy) = color.chroma.subsampling();
    [
        0x81, // marker=1, version=1
        (profile << 5) | (seq_level_idx & 0x1F),
        (high_bd << 6) | (mono << 4) | ((sx as u8) << 3) | ((sy as u8) << 2),
        0x00, // initial_presentation_delay_present=0
    ]
}

fn bits_for_minus_1(dim: u32) -> u32 {
    let v = dim - 1;
    if v == 0 { 1 } else { 32 - v.leading_zeros() }
}

/// Encode `sequence_header_obu()` payload including `trailing_bits()` (AV1 §5.5.1).
///
/// When `still_picture` is `true`, uses `reduced_still_picture_header = 1` per
/// AVIF v1.1.0 §2.1. When `false` (animated `avis` sequence), emits a full
/// single-operating-point header with `still_picture = 0`.
pub(super) fn encode_sequence_header(
    width: u32,
    height: u32,
    color: Av1ColorConfig,
    seq_level_idx: u8,
    still_picture: bool,
) -> ImgResult<HeaderBits> {
    if color.matrix_coefficients == 0 && color.chroma != ChromaFormat::Yuv444 {
        return Err(ImgError::malformed(
            "AV1 MC_IDENTITY requires 4:4:4 chroma (subsampling_x = subsampling_y = 0)",
            None,
        ));
    }
    let mut bw = HeaderBits::new();
    let profile = color.chroma.seq_profile();
    bw.write_bits(u32::from(profile), 3)?;
    bw.write_bit(still_picture)?;
    let reduced = still_picture;
    bw.write_bit(reduced)?;
    if reduced {
        bw.write_bits(u32::from(seq_level_idx), 5)?;
    } else {
        bw.write_bit(false)?; // timing_info_present_flag
        bw.write_bit(false)?; // initial_display_delay_present_flag
        bw.write_bits(0, 5)?; // operating_points_cnt_minus_1
        bw.write_bits(0, 12)?; // operating_point_idc[0]
        bw.write_bits(u32::from(seq_level_idx), 5)?;
        if seq_level_idx > 7 {
            bw.write_bit(false)?; // seq_tier[0] = 0 (Main)
        }
    }

    let w_bits = bits_for_minus_1(width);
    let h_bits = bits_for_minus_1(height);
    bw.write_bits(w_bits - 1, 4)?;
    bw.write_bits(h_bits - 1, 4)?;
    bw.write_bits(width - 1, w_bits)?;
    bw.write_bits(height - 1, h_bits)?;
    if !reduced {
        bw.write_bit(false)?; // frame_id_numbers_present_flag
    }
    bw.write_bit(false)?; // use_128x128_superblock (64x64 SBs)
    bw.write_bit(false)?; // enable_filter_intra
    bw.write_bit(false)?; // enable_intra_edge_filter
    if !reduced {
        bw.write_bit(false)?; // enable_interintra_compound
        bw.write_bit(false)?; // enable_masked_compound
        bw.write_bit(false)?; // enable_warped_motion
        bw.write_bit(false)?; // enable_dual_filter
        bw.write_bit(false)?; // enable_order_hint
        bw.write_bit(false)?; // seq_choose_screen_content_tools
        bw.write_bit(false)?; // seq_force_screen_content_tools = 0
    }
    bw.write_bit(false)?; // enable_superres
    bw.write_bit(false)?; // enable_cdef
    bw.write_bit(false)?; // enable_restoration

    // color_config() (§5.5.2)
    bw.write_bit(color.bit_depth == 10)?; // high_bitdepth
    if profile != 1 {
        bw.write_bit(color.chroma.is_mono())?;
    }
    bw.write_bit(true)?; // color_description_present_flag
    bw.write_bits(u32::from(color.color_primaries), 8)?;
    bw.write_bits(u32::from(color.transfer_characteristics), 8)?;
    bw.write_bits(u32::from(color.matrix_coefficients), 8)?;
    if color.chroma.is_mono() {
        bw.write_bit(color.full_range)?;
    } else {
        if !color.is_implicit_srgb_identity() {
            bw.write_bit(color.full_range)?;
            let (sx, sy) = color.chroma.subsampling();
            if sx == 1 && sy == 1 {
                bw.write_bits(0, 2)?; // chroma_sample_position = CSP_UNKNOWN
            }
        }
        bw.write_bit(false)?; // separate_uv_delta_q
    }

    bw.write_bit(false)?; // film_grain_params_present
    bw.write_trailing_bits()?;
    Ok(bw)
}

/// Parameters for `encode_frame_header`.
pub(super) struct FrameHeaderParams<'a> {
    pub(super) color: Av1ColorConfig,
    pub(super) tiles: &'a TileLayout,
    pub(super) base_q_idx: u8,
    pub(super) loop_filter_level: u8,
    pub(super) still_picture: bool,
    pub(super) tile_size_bytes: u8,
}

/// Encode `uncompressed_header()` + `byte_alignment()` for an `OBU_FRAME`
/// (`KEY_FRAME`, `show_frame = 1`, `disable_cdf_update = 0`, `reduced_tx_set = 1`,
/// `TX_MODE_LARGEST` when lossy / `ONLY_4X4` when lossless).
pub(super) fn encode_frame_header(p: &FrameHeaderParams<'_>) -> ImgResult<HeaderBits> {
    let mut bw = HeaderBits::new();
    let reduced = p.still_picture;
    if !reduced {
        bw.write_bit(false)?; // show_existing_frame
        bw.write_bits(0, 2)?; // frame_type = KEY_FRAME
        bw.write_bit(true)?; // show_frame = 1
    }
    bw.write_bit(false)?; // disable_cdf_update = 0 (adaptive CDFs)
    if reduced {
        // reduced_still_picture_header sets seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS.
        bw.write_bit(false)?; // allow_screen_content_tools = 0
    } else {
        // seq_force_screen_content_tools = 0, so allow_screen_content_tools is omitted.
        bw.write_bit(false)?; // frame_size_override_flag = 0
    }
    // frame_size(): 0 bits (frame_size_override_flag = 0, enable_superres = 0).
    bw.write_bit(false)?; // render_and_frame_size_different = 0
    if !reduced {
        bw.write_bit(true)?; // disable_frame_end_update_cdf = 1
    }

    // tile_info() (§5.9.15)
    let t = p.tiles;
    bw.write_bit(true)?; // uniform_tile_spacing_flag
    let mut c = t.min_log2_tile_cols;
    while c < t.max_log2_tile_cols {
        if c < t.tile_cols_log2 {
            bw.write_bit(true)?;
            c += 1;
        } else {
            bw.write_bit(false)?;
            break;
        }
    }
    let mut r = t.min_log2_tile_rows;
    while r < t.max_log2_tile_rows {
        if r < t.tile_rows_log2 {
            bw.write_bit(true)?;
            r += 1;
        } else {
            bw.write_bit(false)?;
            break;
        }
    }
    if t.tile_cols_log2 > 0 || t.tile_rows_log2 > 0 {
        let id_bits = (t.tile_rows_log2 + t.tile_cols_log2) as u32;
        bw.write_bits(0, id_bits)?; // context_update_tile_id = 0
        bw.write_bits(u32::from(p.tile_size_bytes - 1), 2)?;
    }

    // quantization_params() (§5.9.12)
    bw.write_bits(u32::from(p.base_q_idx), 8)?;
    bw.write_bit(false)?; // DeltaQYDc delta_coded = 0
    if p.color.chroma.num_planes() > 1 {
        bw.write_bit(false)?; // DeltaQUDc delta_coded = 0
        bw.write_bit(false)?; // DeltaQUAc delta_coded = 0
    }
    bw.write_bit(false)?; // using_qmatrix = 0

    // segmentation_params() (§5.9.14)
    bw.write_bit(false)?; // segmentation_enabled = 0

    // delta_q_params() (§5.9.17)
    if p.base_q_idx > 0 {
        bw.write_bit(false)?; // delta_q_present = 0
    }

    // loop_filter_params() (§5.9.11)
    let lossless = p.base_q_idx == 0;
    if !lossless {
        let lf = u32::from(p.loop_filter_level.min(63));
        bw.write_bits(lf, 6)?; // loop_filter_level[0]
        bw.write_bits(lf, 6)?; // loop_filter_level[1]
        if p.color.chroma.num_planes() > 1 && lf > 0 {
            bw.write_bits(lf, 6)?; // loop_filter_level[2]
            bw.write_bits(lf, 6)?; // loop_filter_level[3]
        }
        bw.write_bits(0, 3)?; // loop_filter_sharpness = 0
        bw.write_bit(false)?; // loop_filter_delta_enabled = 0
    }

    // cdef_params() / lr_params(): 0 bits (disabled in sequence header).
    // read_tx_mode() (§5.9.21)
    if !lossless {
        bw.write_bit(false)?; // tx_mode_select = 0 -> TX_MODE_LARGEST
    }
    // frame_reference_mode() / skip_mode_params(): 0 bits (FrameIsIntra = 1).
    bw.write_bit(true)?; // reduced_tx_set = 1
    // global_motion_params() / film_grain_params(): 0 bits.
    bw.byte_align()?;
    Ok(bw)
}

/// Compute the encoded byte length of an AV1 `leb128()` unsigned integer (§4.10.5).
pub(super) fn leb128_len(mut val: usize) -> usize {
    let mut n = 1usize;
    while val >= 0x80 {
        val >>= 7;
        n += 1;
    }
    n
}

/// Append an OBU header (`obu_has_size_field = 1`, no extension) and `leb128(payload_len)`.
pub(super) fn push_obu_header(
    out: &mut Vec<u8>,
    obu_type: u8,
    payload_len: usize,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let mut tmp = [0u8; 9];
    tmp[0] = ((obu_type & 0x0F) << 3) | 0x02;
    let mut n = 1usize;
    let mut v = payload_len;
    loop {
        if n >= tmp.len() {
            return Err(ImgError::overflow(
                "av1_obu_leb128",
                Some(payload_len as u64),
                None,
            ));
        }
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        tmp[n] = byte;
        n += 1;
        if v == 0 {
            break;
        }
    }
    budget.push_slice(out, &tmp[..n])
}
