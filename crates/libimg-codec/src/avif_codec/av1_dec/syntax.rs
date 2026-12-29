//! AV1 §5.11 tile / partition / block / mode / palette / coefficient / LR
//! syntax decoding and §8.3.2 CDF context selection.

use libimg_core::{ImgError, ImgResult};

use super::super::av1_common::{ceil_log2, clip1, round2_i32};
use super::super::av1_tables as t;
use super::bit::{CdfContext, SymbolDecoder};
use super::filter::count_units_in_frame;
use super::inter::{InterPredCtx, InterPredTarget, InterScratch, is_scaled, predict_inter};
use super::intra::{
    CflParams, DC_PRED, H_PRED, IntraEdgeScratch, IntraPredParams, PalettePredParams, SMOOTH_PRED,
    UV_CFL_PRED, V_PRED, is_directional_mode, is_smooth_mode, predict_chroma_from_luma,
    predict_intra, predict_palette,
};
use super::mv::{
    MvStackCtx, MvStackResult, TileBounds, find_mv_stack, find_warp_samples,
    has_overlappable_candidates, setup_shear, warp_estimation,
};
use super::obu::{
    ALTREF_FRAME, ALTREF2_FRAME, BILINEAR, BWDREF_FRAME, EIGHTTAP, FrameHeader, GOLDEN_FRAME,
    INTRA_FRAME, LAST_FRAME, LAST2_FRAME, LAST3_FRAME, REF_NONE, REFS_PER_FRAME, RESTORE_NONE,
    RESTORE_SGRPROJ, RESTORE_WIENER, SEG_LVL_GLOBALMV, SEG_LVL_REF_FRAME, SEG_LVL_SKIP,
    SUPERRES_NUM, SWITCHABLE, SequenceHeader, TRANSLATION, TX_MODE_SELECT, inverse_recenter,
};
use super::tx::{
    DCT_DCT, H_ADST, H_DCT, H_FLIPADST, IDTX, ReconstructParams, TX_4X4, TX_4X8, TX_4X16, TX_8X4,
    TX_8X8, TX_8X16, TX_8X32, TX_16X4, TX_16X8, TX_16X16, TX_16X32, TX_16X64, TX_32X8, TX_32X16,
    TX_32X32, TX_64X16, TX_64X64, TxScratch, V_ADST, V_DCT, V_FLIPADST, get_plane_quant,
    reconstruct,
};
use super::{
    BLOCK_4X4, BLOCK_8X8, BLOCK_32X32, BLOCK_64X64, BLOCK_128X128, COMPOUND_AVERAGE,
    COMPOUND_DIFFWTD, COMPOUND_DISTANCE, COMPOUND_INTRA, COMPOUND_WEDGE, FramePlanes,
    GLOBAL_GLOBALMV, GLOBALMV, II_DC_PRED, II_H_PRED, II_V_PRED, LOCALWARP, LrUnit,
    MI_FLAG_DECODED, MI_FLAG_IS_INTER, MI_FLAG_SKIP, MI_FLAG_SKIP_MODE, MiBase, MiInter, Mv,
    NEAR_NEARMV, NEAR_NEWMV, NEAREST_NEARESTMV, NEAREST_NEWMV, NEARESTMV, NEARMV, NEW_NEARESTMV,
    NEW_NEARMV, NEW_NEWMV, NEWMV, OBMC, PalEntry, RefFrame, SIMPLE, get_plane_residual_size,
};

const MI_SIZE: usize = 4;
const MI_SIZE_LOG2: usize = 2;
const TX_SIZES: usize = 5;
const TX_SIZES_ALL: usize = 19;
const MAX_VARTX_DEPTH: usize = 2;
const MAX_ANGLE_DELTA: i8 = 3;
const DELTA_Q_SMALL: usize = 3;
const DELTA_LF_SMALL: usize = 3;
const MAX_LOOP_FILTER: i32 = 63;
const FRAME_LF_COUNT: usize = 4;
const INTRABC_DELAY_PIXELS: i32 = 256;
const CLASS0_SIZE: i32 = 2;
const MV_INTRABC_CONTEXT: usize = 1;
const COMP_NEWMV_CTXS: usize = 5;
const NUM_BASE_LEVELS: i32 = 2;
const COEFF_BASE_RANGE: i32 = 12;
const BR_CDF_SIZE: i32 = 4;
const SIG_REF_DIFF_OFFSET_NUM: usize = 5;
const PALETTE_COLORS: usize = 8;
const PALETTE_NUM_NEIGHBORS: usize = 3;
const SGRPROJ_PARAMS_BITS: u32 = 4;
const SGRPROJ_PRJ_SUBEXP_K: u32 = 4;
const SGRPROJ_PRJ_BITS: u32 = 7;

const PARTITION_NONE: usize = 0;
const PARTITION_HORZ: usize = 1;
const PARTITION_VERT: usize = 2;
const PARTITION_SPLIT: usize = 3;
const PARTITION_HORZ_A: usize = 4;
const PARTITION_HORZ_B: usize = 5;
const PARTITION_VERT_A: usize = 6;
const PARTITION_VERT_B: usize = 7;
const PARTITION_HORZ_4: usize = 8;
const PARTITION_VERT_4: usize = 9;

const TX_SET_DCTONLY: usize = 0;
const TX_SET_INTRA_1: usize = 1;
const TX_SET_INTRA_2: usize = 2;
const TX_SET_INTER_1: usize = 1;
const TX_SET_INTER_2: usize = 2;
const TX_SET_INTER_3: usize = 3;

const TX_CLASS_2D: usize = 0;
const TX_CLASS_HORIZ: usize = 1;
const TX_CLASS_VERT: usize = 2;

const CFL_SIGN_ZERO: usize = 0;
const CFL_SIGN_NEG: usize = 1;

const MV_JOINT_HNZVZ: usize = 1;
const MV_JOINT_HZVNZ: usize = 2;
const MV_JOINT_HNZVNZ: usize = 3;

const BLOCK_INVALID: u8 = 22;

#[inline]
const fn block_w(bsize: u8) -> usize {
    (t::NUM_4X4_BLOCKS_WIDE[bsize as usize] as usize) * MI_SIZE
}

#[inline]
const fn block_h(bsize: u8) -> usize {
    (t::NUM_4X4_BLOCKS_HIGH[bsize as usize] as usize) * MI_SIZE
}

#[inline]
const fn check_backward(rf: i8) -> bool {
    rf >= BWDREF_FRAME && rf <= ALTREF_FRAME
}

#[inline]
const fn is_samedir_ref_pair(r0: i8, r1: i8) -> bool {
    (r0 >= BWDREF_FRAME) == (r1 >= BWDREF_FRAME)
}

#[inline]
const fn ref_count_ctx(c0: usize, c1: usize) -> usize {
    if c0 < c1 {
        0
    } else if c0 == c1 {
        1
    } else {
        2
    }
}

#[inline]
const fn has_nearmv(mode: u8) -> bool {
    matches!(mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV)
}

#[inline]
const fn get_tx_class(tx_type: u8) -> usize {
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
        H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
        _ => TX_CLASS_2D,
    }
}

#[inline]
fn find_tx_size(w: usize, h: usize) -> u8 {
    for tx in 0..TX_SIZES_ALL {
        if usize::from(t::TX_WIDTH[tx]) == w && usize::from(t::TX_HEIGHT[tx]) == h {
            return tx as u8;
        }
    }
    TX_4X4
}

#[inline]
fn get_default_scan(tx_sz: u8) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &t::DEFAULT_SCAN_4X4,
        TX_4X8 => &t::DEFAULT_SCAN_4X8,
        TX_8X4 => &t::DEFAULT_SCAN_8X4,
        TX_8X8 => &t::DEFAULT_SCAN_8X8,
        TX_8X16 => &t::DEFAULT_SCAN_8X16,
        TX_16X8 => &t::DEFAULT_SCAN_16X8,
        TX_16X16 => &t::DEFAULT_SCAN_16X16,
        TX_16X32 => &t::DEFAULT_SCAN_16X32,
        TX_32X16 => &t::DEFAULT_SCAN_32X16,
        TX_4X16 => &t::DEFAULT_SCAN_4X16,
        TX_16X4 => &t::DEFAULT_SCAN_16X4,
        TX_8X32 => &t::DEFAULT_SCAN_8X32,
        TX_32X8 => &t::DEFAULT_SCAN_32X8,
        _ => &t::DEFAULT_SCAN_32X32,
    }
}

#[inline]
fn get_mrow_scan(tx_sz: u8) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &t::MROW_SCAN_4X4,
        TX_4X8 => &t::MROW_SCAN_4X8,
        TX_8X4 => &t::MROW_SCAN_8X4,
        TX_8X8 => &t::MROW_SCAN_8X8,
        TX_8X16 => &t::MROW_SCAN_8X16,
        TX_16X8 => &t::MROW_SCAN_16X8,
        TX_16X16 => &t::MROW_SCAN_16X16,
        TX_4X16 => &t::MROW_SCAN_4X16,
        _ => &t::MROW_SCAN_16X4,
    }
}

#[inline]
fn get_mcol_scan(tx_sz: u8) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &t::MCOL_SCAN_4X4,
        TX_4X8 => &t::MCOL_SCAN_4X8,
        TX_8X4 => &t::MCOL_SCAN_8X4,
        TX_8X8 => &t::MCOL_SCAN_8X8,
        TX_8X16 => &t::MCOL_SCAN_8X16,
        TX_16X8 => &t::MCOL_SCAN_16X8,
        TX_16X16 => &t::MCOL_SCAN_16X16,
        TX_4X16 => &t::MCOL_SCAN_4X16,
        _ => &t::MCOL_SCAN_16X4,
    }
}

#[inline]
fn get_scan(tx_sz: u8, tx_type: u8) -> &'static [u16] {
    if tx_sz == TX_16X64 {
        return &t::DEFAULT_SCAN_16X32;
    }
    if tx_sz == TX_64X16 {
        return &t::DEFAULT_SCAN_32X16;
    }
    if t::TX_SIZE_SQR_UP[usize::from(tx_sz)] == TX_64X64 {
        return &t::DEFAULT_SCAN_32X32;
    }
    if tx_type == IDTX {
        return get_default_scan(tx_sz);
    }
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => get_mrow_scan(tx_sz),
        H_DCT | H_ADST | H_FLIPADST => get_mcol_scan(tx_sz),
        _ => get_default_scan(tx_sz),
    }
}

#[inline]
fn neg_deinterleave(diff: i32, r: i32, max: i32) -> i32 {
    if r == 0 {
        return diff;
    }
    if r >= max - 1 {
        return max - diff - 1;
    }
    if 2 * r < max {
        if diff <= 2 * r {
            if (diff & 1) != 0 {
                r + ((diff + 1) >> 1)
            } else {
                r - (diff >> 1)
            }
        } else {
            diff
        }
    } else if diff <= 2 * (max - r - 1) {
        if (diff & 1) != 0 {
            r + ((diff + 1) >> 1)
        } else {
            r - (diff >> 1)
        }
    } else {
        max - (diff + 1)
    }
}

/// AV1 §5.11.58 `decode_signed_subexp_with_ref_bool`.
fn decode_signed_subexp_bool(
    sd: &mut SymbolDecoder<'_>,
    low: i32,
    high: i32,
    k: u32,
    r: i32,
) -> i32 {
    let mx = (high - low) as u32;
    let ru = r - low;
    let mut i = 0u32;
    let mut mk = 0u32;
    let v = loop {
        let b2 = if i != 0 { k + i - 1 } else { k };
        let a = 1u32 << b2;
        if mx <= mk + 3 * a {
            break sd.read_ns(mx - mk) + mk;
        }
        if sd.read_bool() {
            i += 1;
            mk += a;
        } else {
            break sd.read_literal(b2) + mk;
        }
    } as i32;
    let mxi = mx as i32;
    let x = if (ru << 1) <= mxi {
        inverse_recenter(ru, v)
    } else {
        mxi - 1 - inverse_recenter(mxi - 1 - ru, v)
    };
    x + low
}

/// Budgeted per-frame buffers shared across tiles of one frame.
pub(super) struct TileBuffers<'a> {
    pub(super) planes: &'a mut FramePlanes,
    pub(super) mi: &'a mut [MiBase],
    pub(super) inter_mi: &'a mut [MiInter],
    pub(super) delta_lfs: &'a mut [[i8; 4]],
    pub(super) cdef_idx: &'a mut [i8],
    pub(super) lr_units: &'a mut [Vec<LrUnit>; 3],
    pub(super) prev_seg_ids: &'a [u8],
    pub(super) mfmv: &'a [[i16; 2]],
    /// Packed per-4×4 above context: bits `0..6` = `cul_level.min(63)`, bits `6..8` = signed
    /// `dc_sign` (`0x00` = 0, `0x40` = +1, `0xC0` = -1).
    pub(super) above_level: [&'a mut [u8]; 3],
    pub(super) above_seg_pred: &'a mut [u8],
    pub(super) above_pal: &'a mut [Vec<PalEntry>; 2],
    pub(super) inter_scratch: Option<&'a mut InterScratch>,
}

/// Fixed-size, non-recursive per-tile scratch (~32 KiB total, reused across SBs).
struct TileScratch {
    intra_frame_y_mode_cdf: [[[u16; 14]; 5]; 5],
    /// `BlockDecoded[plane][y + 1]` bit `x + 1` for `x, y in -1..=32`.
    block_decoded: [[u64; 34]; 3],
    tx_types: [[u8; 32]; 32],
    /// Packed per-4×4 left context (same encoding as `TileBuffers::above_level`).
    left_level: [[u8; 32]; 3],
    left_seg_pred: [u8; 32],
    left_pal: [[PalEntry; 32]; 2],
    /// Padded `36 × 64` coefficient-level scratch storing `(level << 4) | level.min(3)`
    /// (`level in 0..=15`), kept all-zero between `decode_coeffs` calls.
    levels: [u8; 36 * 64],
    /// Sparse non-zero `(pos, level_or_quant)` entries for the current transform block.
    nz: [(u16, i32); 1024],
    /// Packed `u32` AC entries for `libimg_simd::av1_decode_coeffs_2d`.
    #[cfg(feature = "simd")]
    nz32: [u32; 1024],
    tx: TxScratch,
    edge: IntraEdgeScratch,
    color_map_y: [u8; 64 * 64],
    color_map_uv: [u8; 64 * 64],
}

#[derive(Default)]
struct BlockState {
    mi_row: usize,
    mi_col: usize,
    mi_size: u8,
    has_chroma: bool,
    avail_u: bool,
    avail_l: bool,
    avail_u_chroma: bool,
    avail_l_chroma: bool,
    left_ref: [i8; 2],
    above_ref: [i8; 2],
    left_intra: bool,
    above_intra: bool,
    left_single: bool,
    above_single: bool,
    skip: bool,
    skip_mode: bool,
    segment_id: u8,
    lossless: bool,
    is_inter: bool,
    use_intrabc: bool,
    ref_frame: [i8; 2],
    y_mode: u8,
    uv_mode: u8,
    angle_delta_y: i8,
    angle_delta_uv: i8,
    cfl_alpha_u: i32,
    cfl_alpha_v: i32,
    use_filter_intra: bool,
    filter_intra_mode: u8,
    palette_size_y: usize,
    palette_size_uv: usize,
    palette_y: [u16; 8],
    palette_u: [u16; 8],
    palette_v: [u16; 8],
    pal_stride_y: usize,
    pal_stride_uv: usize,
    tx_size: u8,
    ref_mv_idx: usize,
    mv: [Mv; 2],
    interintra: bool,
    interintra_mode: u8,
    wedge_interintra: bool,
    wedge_index: u8,
    wedge_sign: bool,
    mask_type: bool,
    motion_mode: u8,
    compound_type: u8,
    comp_group_idx: u8,
    compound_idx: u8,
    interp_filter: [u8; 2],
    max_luma_w: usize,
    max_luma_h: usize,
}

struct TileDec<'a, 'b> {
    seq: &'a SequenceHeader,
    fh: &'a FrameHeader,
    refs: &'a [Option<&'a RefFrame>; REFS_PER_FRAME],
    bounds: TileBounds,
    sd: SymbolDecoder<'a>,
    cdfs: &'a mut CdfContext,
    buf: &'a mut TileBuffers<'b>,
    sc: &'a mut TileScratch,
    blk: BlockState,
    sb_row: usize,
    current_q_index: i32,
    read_deltas: bool,
    delta_lf: [i8; FRAME_LF_COUNT],
    ref_sgr_xqd: [[i32; 2]; 3],
    ref_lr_wiener: [[[i32; 3]; 2]; 3],
    sx: usize,
    sy: usize,
    simd: bool,
    pure_intra: bool,
    any_pal: bool,
    cached_q_key: i32,
    cached_q: [(i32, i32); 3],
}

pub(super) struct DecodeTileArgs<'a, 'b> {
    pub(super) seq: &'a SequenceHeader,
    pub(super) fh: &'a FrameHeader,
    pub(super) refs: &'a [Option<&'a RefFrame>; REFS_PER_FRAME],
    pub(super) bounds: TileBounds,
    pub(super) data: &'a [u8],
    pub(super) cdfs: &'a mut CdfContext,
    pub(super) buf: &'a mut TileBuffers<'b>,
    pub(super) simd: bool,
}

/// Decode one AV1 tile (§8.2.2 `init_symbol`, §5.11.2 `decode_tile`, §8.2.4 `exit_symbol`).
pub(super) fn decode_tile(args: DecodeTileArgs<'_, '_>) -> ImgResult<()> {
    let sd = SymbolDecoder::new(args.data, args.fh.disable_cdf_update)?.with_simd(args.simd);
    let pure_intra = args.buf.inter_mi.is_empty();
    let mut sc = TileScratch {
        intra_frame_y_mode_cdf: t::DEFAULT_INTRA_FRAME_Y_MODE_CDF,
        block_decoded: [[0; 34]; 3],
        tx_types: [[0; 32]; 32],
        left_level: [[0; 32]; 3],
        left_seg_pred: [0; 32],
        left_pal: [[PalEntry::default(); 32]; 2],
        levels: [0; 36 * 64],
        nz: [(0, 0); 1024],
        #[cfg(feature = "simd")]
        nz32: [0; 1024],
        tx: TxScratch::new(),
        edge: IntraEdgeScratch::new(),
        color_map_y: [0; 64 * 64],
        color_map_uv: [0; 64 * 64],
    };
    let sgr_mid = [
        i32::from(t::SGRPROJ_XQD_MID[0]),
        i32::from(t::SGRPROJ_XQD_MID[1]),
    ];
    let w_mid = [
        i32::from(t::WIENER_TAPS_MID[0]),
        i32::from(t::WIENER_TAPS_MID[1]),
        i32::from(t::WIENER_TAPS_MID[2]),
    ];
    let mut dec = TileDec {
        seq: args.seq,
        fh: args.fh,
        refs: args.refs,
        bounds: args.bounds,
        sd,
        cdfs: args.cdfs,
        buf: args.buf,
        sc: &mut sc,
        blk: BlockState::default(),
        sb_row: args.bounds.row_start,
        current_q_index: i32::from(args.fh.base_q_idx),
        read_deltas: false,
        delta_lf: [0; FRAME_LF_COUNT],
        ref_sgr_xqd: [sgr_mid; 3],
        ref_lr_wiener: [[w_mid; 2]; 3],
        sx: usize::from(args.seq.color.subsampling_x),
        sy: usize::from(args.seq.color.subsampling_y),
        simd: args.simd,
        pure_intra,
        any_pal: false,
        cached_q_key: -1,
        cached_q: [(0, 0); 3],
    };
    dec.run()?;
    dec.sd.exit_symbol()
}

impl TileDec<'_, '_> {
    fn run(&mut self) -> ImgResult<()> {
        // clear_above_context()
        for p in 0..self.seq.color.num_planes {
            let sub_x = if p == 0 { 0 } else { self.sx };
            let lo = self.bounds.col_start >> sub_x;
            let hi = self.bounds.col_end >> sub_x;
            self.buf.above_level[p][lo..hi].fill(0);
        }
        if !self.buf.above_seg_pred.is_empty() {
            self.buf.above_seg_pred[self.bounds.col_start..self.bounds.col_end].fill(0);
        }
        for pal in &mut *self.buf.above_pal {
            if !pal.is_empty() {
                pal[self.bounds.col_start..self.bounds.col_end].fill(PalEntry::default());
            }
        }

        let sb_size = if self.seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        let sb_size4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(sb_size)]);
        let mut r = self.bounds.row_start;
        while r < self.bounds.row_end {
            self.sb_row = r;
            self.sc.left_level = [[0; 32]; 3];
            self.sc.left_seg_pred = [0; 32];
            if self.any_pal {
                self.sc.left_pal = [[PalEntry::default(); 32]; 2];
            }
            let mut c = self.bounds.col_start;
            while c < self.bounds.col_end {
                self.sd.check_not_overrun()?;
                self.read_deltas = self.fh.delta_q_present;
                self.clear_cdef(r, c);
                self.clear_block_decoded_flags(r, c, sb_size4);
                self.read_lr(r, c, sb_size);
                self.decode_partition(r, c, sb_size)?;
                c += sb_size4;
            }
            r += sb_size4;
        }
        Ok(())
    }

    fn clear_cdef(&mut self, r: usize, c: usize) {
        if self.buf.cdef_idx.is_empty() {
            return;
        }
        let cols = self.fh.mi_cols.div_ceil(16);
        let rows = self.fh.mi_rows.div_ceil(16);
        let r0 = r >> 4;
        let c0 = c >> 4;
        let span = if self.seq.use_128x128_superblock {
            2
        } else {
            1
        };
        for dr in 0..span {
            if r0 + dr < rows {
                for dc in 0..span {
                    if c0 + dc < cols {
                        self.buf.cdef_idx[(r0 + dr) * cols + (c0 + dc)] = -1;
                    }
                }
            }
        }
    }

    fn clear_block_decoded_flags(&mut self, r: usize, c: usize, sb_size4: usize) {
        for p in 0..self.seq.color.num_planes {
            let (sub_x, sub_y) = if p == 0 { (0, 0) } else { (self.sx, self.sy) };
            let sb_w4 = (self.bounds.col_end - c) >> sub_x;
            let sb_h4 = (self.bounds.row_end - r) >> sub_y;
            let max_x = sb_size4 >> sub_x;
            let max_y = sb_size4 >> sub_y;
            // y = -1 (row 0): bit (x + 1) set for x in -1..min(sb_w4, max_x + 1).
            let top_bits = sb_w4.min(max_x + 1) + 1;
            self.sc.block_decoded[p][0] = (1u64 << top_bits) - 1;
            for y in 0..max_y {
                self.sc.block_decoded[p][y + 1] = u64::from(y < sb_h4);
            }
            self.sc.block_decoded[p][max_y + 1] = 0;
        }
    }

    #[inline]
    fn is_block_decoded(&self, plane: usize, y: isize, x: isize) -> bool {
        let row = self.sc.block_decoded[plane][(y + 1) as usize];
        ((row >> ((x + 1) as usize)) & 1) != 0
    }

    fn read_lr(&mut self, r: usize, c: usize, bsize: u8) {
        if self.fh.allow_intrabc || !self.fh.uses_lr {
            return;
        }
        let w = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(bsize)]);
        let h = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(bsize)]);
        for p in 0..self.seq.color.num_planes {
            let frt = self.fh.frame_restoration_type[p];
            if frt == RESTORE_NONE {
                continue;
            }
            let (sub_x, sub_y) = if p == 0 { (0, 0) } else { (self.sx, self.sy) };
            let unit_size = self.fh.loop_restoration_size[p] as usize;
            let unit_rows = count_units_in_frame(
                unit_size,
                round2_i32(self.fh.frame_height as i32, sub_y as u32) as usize,
            );
            let unit_cols = count_units_in_frame(
                unit_size,
                round2_i32(self.fh.upscaled_width as i32, sub_x as u32) as usize,
            );
            let step_y = MI_SIZE >> sub_y;
            let ur_start = (r * step_y).div_ceil(unit_size);
            let ur_end = unit_rows.min(((r + h) * step_y).div_ceil(unit_size));
            let (num, den) = if self.fh.use_superres {
                (
                    (MI_SIZE >> sub_x) * (self.fh.superres_denom as usize),
                    unit_size * (SUPERRES_NUM as usize),
                )
            } else {
                (MI_SIZE >> sub_x, unit_size)
            };
            let uc_start = (c * num).div_ceil(den);
            let uc_end = unit_cols.min(((c + w) * num).div_ceil(den));
            for ur in ur_start..ur_end {
                for uc in uc_start..uc_end {
                    self.read_lr_unit(p, frt, ur * unit_cols + uc);
                }
            }
        }
    }

    fn read_lr_unit(&mut self, plane: usize, frt: u8, idx: usize) {
        let rt = if frt == RESTORE_WIENER {
            if self.sd.read_bin(&mut self.cdfs.use_wiener) {
                RESTORE_WIENER
            } else {
                RESTORE_NONE
            }
        } else if frt == RESTORE_SGRPROJ {
            if self.sd.read_bin(&mut self.cdfs.use_sgrproj) {
                RESTORE_SGRPROJ
            } else {
                RESTORE_NONE
            }
        } else {
            self.sd.read_symbol(&mut self.cdfs.restoration_type) as u8
        };
        let mut unit = LrUnit {
            lr_type: rt,
            ..LrUnit::default()
        };
        if rt == RESTORE_WIENER {
            let first = usize::from(plane != 0);
            for pass in 0..2 {
                for j in first..3 {
                    let lo = i32::from(t::WIENER_TAPS_MIN[j]);
                    let hi = i32::from(t::WIENER_TAPS_MAX[j]);
                    let k = u32::from(t::WIENER_TAPS_K[j]);
                    let v = decode_signed_subexp_bool(
                        &mut self.sd,
                        lo,
                        hi + 1,
                        k,
                        self.ref_lr_wiener[plane][pass][j],
                    );
                    unit.wiener[pass][j] = v as i8;
                    self.ref_lr_wiener[plane][pass][j] = v;
                }
            }
        } else if rt == RESTORE_SGRPROJ {
            let set = self.sd.read_literal(SGRPROJ_PARAMS_BITS) as usize;
            unit.sgr_set = set as u8;
            for i in 0..2 {
                let radius = t::SGR_PARAMS[set][i * 2];
                let lo = i32::from(t::SGRPROJ_XQD_MIN[i]);
                let hi = i32::from(t::SGRPROJ_XQD_MAX[i]);
                let v = if radius != 0 {
                    decode_signed_subexp_bool(
                        &mut self.sd,
                        lo,
                        hi + 1,
                        SGRPROJ_PRJ_SUBEXP_K,
                        self.ref_sgr_xqd[plane][i],
                    )
                } else if i == 1 {
                    ((1i32 << SGRPROJ_PRJ_BITS) - self.ref_sgr_xqd[plane][0]).clamp(lo, hi)
                } else {
                    0
                };
                unit.sgr_xqd[i] = v as i8;
                self.ref_sgr_xqd[plane][i] = v;
            }
        }
        self.buf.lr_units[plane][idx] = unit;
    }

    fn partition_ctx(
        &self,
        r: usize,
        c: usize,
        bsize: u8,
        avail_u: bool,
        avail_l: bool,
    ) -> (u8, usize) {
        let bsl = t::MI_WIDTH_LOG2[usize::from(bsize)];
        let mc = self.fh.mi_cols;
        let above =
            avail_u && t::MI_WIDTH_LOG2[usize::from(self.buf.mi[(r - 1) * mc + c].mi_size)] < bsl;
        let left =
            avail_l && t::MI_HEIGHT_LOG2[usize::from(self.buf.mi[r * mc + (c - 1)].mi_size)] < bsl;
        (bsl, usize::from(left) * 2 + usize::from(above))
    }

    fn partition_cdf_slice(&self, bsl: u8, ctx: usize) -> &[u16] {
        match bsl {
            1 => &self.cdfs.partition_w8[ctx],
            2 => &self.cdfs.partition_w16[ctx],
            3 => &self.cdfs.partition_w32[ctx],
            4 => &self.cdfs.partition_w64[ctx],
            _ => &self.cdfs.partition_w128[ctx],
        }
    }

    fn decode_partition(&mut self, r: usize, c: usize, bsize: u8) -> ImgResult<()> {
        if r >= self.fh.mi_rows || c >= self.fh.mi_cols {
            return Ok(());
        }
        let avail_u = self.bounds.is_inside(r as isize - 1, c as isize);
        let avail_l = self.bounds.is_inside(r as isize, c as isize - 1);
        let num4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(bsize)]);
        let half = num4 >> 1;
        let qtr = half >> 1;
        let has_rows = r + half < self.fh.mi_rows;
        let has_cols = c + half < self.fh.mi_cols;
        let part = if bsize < BLOCK_8X8 {
            PARTITION_NONE
        } else if has_rows && has_cols {
            let (bsl, ctx) = self.partition_ctx(r, c, bsize, avail_u, avail_l);
            match bsl {
                1 => self.sd.read_symbol(&mut self.cdfs.partition_w8[ctx]),
                2 => self.sd.read_symbol(&mut self.cdfs.partition_w16[ctx]),
                3 => self.sd.read_symbol(&mut self.cdfs.partition_w32[ctx]),
                4 => self.sd.read_symbol(&mut self.cdfs.partition_w64[ctx]),
                _ => self.sd.read_symbol(&mut self.cdfs.partition_w128[ctx]),
            }
        } else if has_cols {
            let (bsl, ctx) = self.partition_ctx(r, c, bsize, avail_u, avail_l);
            let pc = self.partition_cdf_slice(bsl, ctx);
            let mut psum = u32::from(pc[PARTITION_VERT] - pc[PARTITION_VERT - 1])
                + u32::from(pc[PARTITION_SPLIT] - pc[PARTITION_SPLIT - 1])
                + u32::from(pc[PARTITION_HORZ_A] - pc[PARTITION_HORZ_A - 1])
                + u32::from(pc[PARTITION_VERT_A] - pc[PARTITION_VERT_A - 1])
                + u32::from(pc[PARTITION_VERT_B] - pc[PARTITION_VERT_B - 1]);
            if bsize != BLOCK_128X128 {
                psum += u32::from(pc[PARTITION_VERT_4] - pc[PARTITION_VERT_4 - 1]);
            }
            let cdf = [((1u32 << 15) - psum) as u16, 1u16 << 15, 0];
            if self.sd.read_symbol_no_update(&cdf) != 0 {
                PARTITION_SPLIT
            } else {
                PARTITION_HORZ
            }
        } else if has_rows {
            let (bsl, ctx) = self.partition_ctx(r, c, bsize, avail_u, avail_l);
            let pc = self.partition_cdf_slice(bsl, ctx);
            let mut psum = u32::from(pc[PARTITION_HORZ] - pc[PARTITION_HORZ - 1])
                + u32::from(pc[PARTITION_SPLIT] - pc[PARTITION_SPLIT - 1])
                + u32::from(pc[PARTITION_HORZ_A] - pc[PARTITION_HORZ_A - 1])
                + u32::from(pc[PARTITION_HORZ_B] - pc[PARTITION_HORZ_B - 1])
                + u32::from(pc[PARTITION_VERT_A] - pc[PARTITION_VERT_A - 1]);
            if bsize != BLOCK_128X128 {
                psum += u32::from(pc[PARTITION_HORZ_4] - pc[PARTITION_HORZ_4 - 1]);
            }
            let cdf = [((1u32 << 15) - psum) as u16, 1u16 << 15, 0];
            if self.sd.read_symbol_no_update(&cdf) != 0 {
                PARTITION_SPLIT
            } else {
                PARTITION_VERT
            }
        } else {
            PARTITION_SPLIT
        };

        let sub = t::PARTITION_SUBSIZE[part][usize::from(bsize)];
        let split = t::PARTITION_SUBSIZE[PARTITION_SPLIT][usize::from(bsize)];
        if sub >= BLOCK_INVALID
            || get_plane_residual_size(sub, 1, self.sx, self.sy) >= BLOCK_INVALID
        {
            return Err(ImgError::malformed("invalid AV1 partition subsize", None));
        }
        match part {
            PARTITION_NONE => self.decode_block(r, c, sub),
            PARTITION_HORZ => {
                self.decode_block(r, c, sub)?;
                if has_rows {
                    self.decode_block(r + half, c, sub)?;
                }
                Ok(())
            }
            PARTITION_VERT => {
                self.decode_block(r, c, sub)?;
                if has_cols {
                    self.decode_block(r, c + half, sub)?;
                }
                Ok(())
            }
            PARTITION_SPLIT => {
                self.decode_partition(r, c, sub)?;
                self.decode_partition(r, c + half, sub)?;
                self.decode_partition(r + half, c, sub)?;
                self.decode_partition(r + half, c + half, sub)
            }
            PARTITION_HORZ_A => {
                self.decode_block(r, c, split)?;
                self.decode_block(r, c + half, split)?;
                self.decode_block(r + half, c, sub)
            }
            PARTITION_HORZ_B => {
                self.decode_block(r, c, sub)?;
                self.decode_block(r + half, c, split)?;
                self.decode_block(r + half, c + half, split)
            }
            PARTITION_VERT_A => {
                self.decode_block(r, c, split)?;
                self.decode_block(r + half, c, split)?;
                self.decode_block(r, c + half, sub)
            }
            PARTITION_VERT_B => {
                self.decode_block(r, c, sub)?;
                self.decode_block(r, c + half, split)?;
                self.decode_block(r + half, c + half, split)
            }
            PARTITION_HORZ_4 => {
                self.decode_block(r, c, sub)?;
                self.decode_block(r + qtr, c, sub)?;
                self.decode_block(r + qtr * 2, c, sub)?;
                if r + qtr * 3 < self.fh.mi_rows {
                    self.decode_block(r + qtr * 3, c, sub)?;
                }
                Ok(())
            }
            _ => {
                self.decode_block(r, c, sub)?;
                self.decode_block(r, c + qtr, sub)?;
                self.decode_block(r, c + qtr * 2, sub)?;
                if c + qtr * 3 < self.fh.mi_cols {
                    self.decode_block(r, c + qtr * 3, sub)?;
                }
                Ok(())
            }
        }
    }

    fn decode_block(&mut self, r: usize, c: usize, sub_size: u8) -> ImgResult<()> {
        let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(sub_size)]);
        let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(sub_size)]);
        let has_chroma = if (bh4 == 1 && self.sy != 0 && (r & 1) == 0)
            || (bw4 == 1 && self.sx != 0 && (c & 1) == 0)
        {
            false
        } else {
            self.seq.color.num_planes > 1
        };
        let avail_u = self.bounds.is_inside(r as isize - 1, c as isize);
        let avail_l = self.bounds.is_inside(r as isize, c as isize - 1);
        let (avail_u_chroma, avail_l_chroma) = if has_chroma {
            (
                if self.sy != 0 && bh4 == 1 {
                    self.bounds.is_inside(r as isize - 2, c as isize)
                } else {
                    avail_u
                },
                if self.sx != 0 && bw4 == 1 {
                    self.bounds.is_inside(r as isize, c as isize - 2)
                } else {
                    avail_l
                },
            )
        } else {
            (false, false)
        };

        self.blk = BlockState {
            mi_row: r,
            mi_col: c,
            mi_size: sub_size,
            has_chroma,
            avail_u,
            avail_l,
            avail_u_chroma,
            avail_l_chroma,
            ref_frame: [INTRA_FRAME, REF_NONE],
            compound_type: COMPOUND_AVERAGE,
            compound_idx: 1,
            ..BlockState::default()
        };

        if self.fh.frame_is_intra {
            self.intra_frame_mode_info()?;
        } else {
            self.inter_frame_mode_info()?;
        }
        self.palette_tokens();
        self.read_block_tx_size();
        if self.blk.skip {
            self.reset_block_context(bw4, bh4);
        }

        let mc = self.fh.mi_cols;
        let x_end = bw4.min(mc - c);
        let y_end = bh4.min(self.fh.mi_rows - r);
        let write_uv = self.blk.ref_frame[0] == INTRA_FRAME && self.blk.has_chroma;
        let has_dlf = !self.buf.delta_lfs.is_empty();
        if self.pure_intra && !self.blk.is_inter {
            // Pure-intra frames never read `mi` inside the current block during `residual()`,
            // so collapse the `inter_tx`, mode, `lf_tx_y` (and 4:4:4 `lf_tx_uv`), and flags
            // passes into a single 8-byte `MiBase` fill.
            let mut flags = MI_FLAG_DECODED;
            if self.blk.skip {
                flags |= MI_FLAG_SKIP;
            }
            if self.blk.skip_mode {
                flags |= MI_FLAG_SKIP_MODE;
            }
            let lf_tx_y = if self.blk.lossless {
                TX_4X4
            } else {
                self.blk.tx_size
            };
            let lf_tx_uv = if write_uv && self.sx == 0 && self.sy == 0 {
                if self.blk.lossless {
                    TX_4X4
                } else {
                    self.get_tx_size(1, self.blk.tx_size)
                }
            } else {
                0
            };
            let mi_val = MiBase {
                y_mode: self.blk.y_mode,
                uv_mode: if write_uv { self.blk.uv_mode } else { 0 },
                mi_size: sub_size,
                seg_id: self.blk.segment_id,
                inter_tx: self.blk.tx_size,
                lf_tx_y,
                lf_tx_uv,
                flags,
            };
            for y in 0..y_end {
                let row_off = (r + y) * mc + c;
                self.buf.mi[row_off..row_off + x_end].fill(mi_val);
                if has_dlf {
                    self.buf.delta_lfs[row_off..row_off + x_end].fill(self.delta_lf);
                }
            }
            #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
            if self.simd
                && self.sx == 0
                && self.sy == 0
                && !self.blk.lossless
                && self.seq.color.bit_depth == 8
                && !self.fh.using_qmatrix
                && self.blk.palette_size_y == 0
                && self.blk.palette_size_uv == 0
                && !self.blk.use_filter_intra
                && self.blk.uv_mode != UV_CFL_PRED
                && block_w(sub_size) <= 64
                && block_h(sub_size) <= 64
            {
                if !self.blk.skip
                    && self.blk.has_chroma
                    && self.buf.planes.packed_pw != 0
                    && self.sd.cdf_update_enabled()
                    && bw4 == 2
                    && bh4 == 2
                    && lf_tx_y == TX_8X8
                    && lf_tx_uv == TX_8X8
                    && x_end == 2
                    && y_end == 2
                {
                    self.residual_sq_444_fast::<false>()?;
                } else if !self.blk.skip
                    && self.blk.has_chroma
                    && self.buf.planes.packed_pw != 0
                    && self.sd.cdf_update_enabled()
                    && bw4 == 4
                    && bh4 == 4
                    && lf_tx_y == TX_16X16
                    && lf_tx_uv == TX_16X16
                    && x_end == 4
                    && y_end == 4
                {
                    self.residual_sq_444_fast::<true>()?;
                } else {
                    self.residual_intra_444_fast(lf_tx_y, lf_tx_uv)?;
                }
            } else {
                self.residual()?;
            }
            #[cfg(not(all(feature = "simd", not(target_arch = "wasm32"))))]
            self.residual()?;
        } else {
            let has_inter_mi = !self.pure_intra;
            for y in 0..y_end {
                let row_off = (r + y) * mc + c;
                for x in 0..x_end {
                    let idx = row_off + x;
                    self.buf.mi[idx].y_mode = self.blk.y_mode;
                    if write_uv {
                        self.buf.mi[idx].uv_mode = self.blk.uv_mode;
                    }
                    if has_inter_mi {
                        let im = &mut self.buf.inter_mi[idx];
                        im.ref_frames = self.blk.ref_frame;
                        if self.blk.is_inter {
                            if !self.blk.use_intrabc {
                                im.comp_group_idx = self.blk.comp_group_idx;
                                im.compound_idx = self.blk.compound_idx;
                            }
                            im.interp_filters = self.blk.interp_filter;
                            im.mvs[0] = self.blk.mv[0];
                            if self.blk.ref_frame[1] > INTRA_FRAME {
                                im.mvs[1] = self.blk.mv[1];
                            }
                        }
                    }
                }
            }

            self.compute_prediction();
            self.residual()?;

            let mut flags = MI_FLAG_DECODED;
            if self.blk.is_inter {
                flags |= MI_FLAG_IS_INTER;
            }
            if self.blk.skip {
                flags |= MI_FLAG_SKIP;
            }
            if self.blk.skip_mode {
                flags |= MI_FLAG_SKIP_MODE;
            }
            let seg_id = self.blk.segment_id;
            for y in 0..y_end {
                let row_off = (r + y) * mc + c;
                for m in &mut self.buf.mi[row_off..row_off + x_end] {
                    m.flags = flags;
                    m.mi_size = sub_size;
                    m.seg_id = seg_id;
                }
                if has_dlf {
                    self.buf.delta_lfs[row_off..row_off + x_end].fill(self.delta_lf);
                }
            }
        }

        if self.fh.allow_screen_content_tools
            && (self.any_pal || self.blk.palette_size_y != 0 || self.blk.palette_size_uv != 0)
        {
            self.any_pal = true;
            let py = PalEntry {
                size: self.blk.palette_size_y as u8,
                colors: self.blk.palette_y,
            };
            let pu = PalEntry {
                size: self.blk.palette_size_uv as u8,
                colors: self.blk.palette_u,
            };
            self.buf.above_pal[0][c..c + x_end].fill(py);
            let lr = r - self.sb_row;
            self.sc.left_pal[0][lr..lr + y_end].fill(py);
            if self.seq.color.num_planes > 1 {
                self.buf.above_pal[1][c..c + x_end].fill(pu);
                self.sc.left_pal[1][lr..lr + y_end].fill(pu);
            }
        }
        Ok(())
    }

    fn reset_block_context(&mut self, bw4: usize, bh4: usize) {
        let n_planes = if self.blk.has_chroma { 3 } else { 1 };
        for p in 0..n_planes {
            let (sub_x, sub_y) = if p == 0 { (0, 0) } else { (self.sx, self.sy) };
            let x0 = self.blk.mi_col >> sub_x;
            let x1 = ((self.blk.mi_col + bw4) >> sub_x).min(self.fh.mi_cols >> sub_x);
            fill_ctx_u8(&mut self.buf.above_level[p][x0..x1], 0);
            let sb_y = self.sb_row >> sub_y;
            let y0 = (self.blk.mi_row >> sub_y) - sb_y;
            let y1 = (((self.blk.mi_row + bh4) >> sub_y) - sb_y).min(32);
            fill_ctx_u8(&mut self.sc.left_level[p][y0..y1], 0);
        }
    }

    // ========================================================================
    // Mode info (§5.11.6–5.11.32)
    // ========================================================================

    #[inline]
    fn seg_active(&self, feat: usize) -> bool {
        self.fh
            .seg_feature_active(usize::from(self.blk.segment_id), feat)
    }

    fn intra_frame_mode_info(&mut self) -> ImgResult<()> {
        self.blk.skip = false;
        if self.fh.seg_id_pre_skip {
            self.intra_segment_id()?;
        }
        self.blk.skip_mode = false;
        self.read_skip();
        if !self.fh.seg_id_pre_skip {
            self.intra_segment_id()?;
        }
        self.read_cdef();
        self.read_delta_qindex();
        self.read_delta_lf();
        self.read_deltas = false;
        self.blk.ref_frame = [INTRA_FRAME, REF_NONE];
        self.blk.use_intrabc = self.fh.allow_intrabc && self.sd.read_bin(&mut self.cdfs.intrabc);
        if self.blk.use_intrabc {
            self.blk.is_inter = true;
            self.blk.y_mode = DC_PRED;
            self.blk.uv_mode = DC_PRED;
            self.blk.motion_mode = SIMPLE;
            self.blk.compound_type = COMPOUND_AVERAGE;
            self.blk.interp_filter = [BILINEAR, BILINEAR];
            let mv_res = self.run_find_mv_stack(false);
            self.assign_mv(false, &mv_res)?;
        } else {
            self.blk.is_inter = false;
            let mc = self.fh.mi_cols;
            let am = if self.blk.avail_u {
                self.buf.mi[(self.blk.mi_row - 1) * mc + self.blk.mi_col].y_mode
            } else {
                DC_PRED
            };
            let lm = if self.blk.avail_l {
                self.buf.mi[self.blk.mi_row * mc + (self.blk.mi_col - 1)].y_mode
            } else {
                DC_PRED
            };
            let ac = usize::from(t::INTRA_MODE_CONTEXT[usize::from(am)]);
            let lc = usize::from(t::INTRA_MODE_CONTEXT[usize::from(lm)]);
            self.blk.y_mode =
                self.sd
                    .read_symbol(&mut self.sc.intra_frame_y_mode_cdf[ac][lc]) as u8;
            self.read_intra_tail();
        }
        Ok(())
    }

    fn read_intra_tail(&mut self) {
        let ms = self.blk.mi_size;
        self.blk.angle_delta_y = if ms >= BLOCK_8X8 && is_directional_mode(self.blk.y_mode) {
            let v = self
                .sd
                .read_symbol(&mut self.cdfs.angle_delta[usize::from(self.blk.y_mode - V_PRED)]);
            (v as i8) - MAX_ANGLE_DELTA
        } else {
            0
        };
        if self.blk.has_chroma {
            let cfl_allowed = if self.blk.lossless {
                get_plane_residual_size(ms, 1, self.sx, self.sy) == BLOCK_4X4
            } else {
                block_w(ms).max(block_h(ms)) <= 32
            };
            let ym = usize::from(self.blk.y_mode);
            self.blk.uv_mode = if cfl_allowed {
                self.sd.read_symbol(&mut self.cdfs.uv_mode_cfl_allowed[ym]) as u8
            } else {
                self.sd
                    .read_symbol(&mut self.cdfs.uv_mode_cfl_not_allowed[ym]) as u8
            };
            if self.blk.uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas();
            }
            self.blk.angle_delta_uv = if ms >= BLOCK_8X8 && is_directional_mode(self.blk.uv_mode) {
                let v = self.sd.read_symbol(
                    &mut self.cdfs.angle_delta[usize::from(self.blk.uv_mode - V_PRED)],
                );
                (v as i8) - MAX_ANGLE_DELTA
            } else {
                0
            };
        }
        if ms >= BLOCK_8X8
            && block_w(ms) <= 64
            && block_h(ms) <= 64
            && self.fh.allow_screen_content_tools
        {
            self.palette_mode_info();
        }
        self.blk.use_filter_intra = false;
        if self.seq.enable_filter_intra
            && self.blk.y_mode == DC_PRED
            && self.blk.palette_size_y == 0
            && block_w(ms).max(block_h(ms)) <= 32
            && self
                .sd
                .read_bin(&mut self.cdfs.filter_intra[usize::from(ms)])
        {
            self.blk.use_filter_intra = true;
            self.blk.filter_intra_mode =
                self.sd.read_symbol(&mut self.cdfs.filter_intra_mode) as u8;
        }
    }

    fn read_cfl_alphas(&mut self) {
        let signs = self.sd.read_symbol(&mut self.cdfs.cfl_sign);
        let su = (signs + 1) / 3;
        let sv = (signs + 1) % 3;
        self.blk.cfl_alpha_u = if su != CFL_SIGN_ZERO {
            let ctx = (su - 1) * 3 + sv;
            let v = 1 + self.sd.read_symbol(&mut self.cdfs.cfl_alpha[ctx]) as i32;
            if su == CFL_SIGN_NEG { -v } else { v }
        } else {
            0
        };
        self.blk.cfl_alpha_v = if sv != CFL_SIGN_ZERO {
            let ctx = (sv - 1) * 3 + su;
            let v = 1 + self.sd.read_symbol(&mut self.cdfs.cfl_alpha[ctx]) as i32;
            if sv == CFL_SIGN_NEG { -v } else { v }
        } else {
            0
        };
    }

    fn intra_segment_id(&mut self) -> ImgResult<()> {
        if self.fh.segmentation_enabled {
            self.read_segment_id()?;
        } else {
            self.blk.segment_id = 0;
        }
        self.blk.lossless = self.fh.lossless_array[usize::from(self.blk.segment_id)];
        Ok(())
    }

    fn read_segment_id(&mut self) -> ImgResult<()> {
        let mc = self.fh.mi_cols;
        let (r, c) = (self.blk.mi_row, self.blk.mi_col);
        let prev_ul = if self.blk.avail_u && self.blk.avail_l {
            i32::from(self.buf.mi[(r - 1) * mc + (c - 1)].seg_id)
        } else {
            -1
        };
        let prev_u = if self.blk.avail_u {
            i32::from(self.buf.mi[(r - 1) * mc + c].seg_id)
        } else {
            -1
        };
        let prev_l = if self.blk.avail_l {
            i32::from(self.buf.mi[r * mc + (c - 1)].seg_id)
        } else {
            -1
        };
        let pred = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l }
        } else if prev_l == -1 || prev_ul == prev_u {
            prev_u
        } else {
            prev_l
        };
        let seg = if self.blk.skip {
            pred
        } else {
            let ctx = if prev_ul < 0 {
                0
            } else if prev_ul == prev_u && prev_ul == prev_l {
                2
            } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
                1
            } else {
                0
            };
            let diff = self.sd.read_symbol(&mut self.cdfs.segment_id[ctx]) as i32;
            let max = i32::from(self.fh.last_active_seg_id) + 1;
            let s = neg_deinterleave(diff, pred, max);
            if s < 0 || s >= max {
                return Err(ImgError::malformed("AV1 segment_id out of range", None));
            }
            s
        };
        self.blk.segment_id = seg as u8;
        Ok(())
    }

    fn get_predicted_segment_id(&self) -> u8 {
        if self.buf.prev_seg_ids.is_empty() {
            return 0;
        }
        let mc = self.fh.mi_cols;
        let (r, c) = (self.blk.mi_row, self.blk.mi_col);
        let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(self.blk.mi_size)]);
        let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(self.blk.mi_size)]);
        let x_mis = bw4.min(mc - c);
        let y_mis = bh4.min(self.fh.mi_rows - r);
        let mut seg = 7u8;
        for y in 0..y_mis {
            let row = &self.buf.prev_seg_ids[(r + y) * mc + c..(r + y) * mc + c + x_mis];
            for &s in row {
                seg = seg.min(s);
            }
        }
        seg
    }

    fn set_seg_pred_ctx(&mut self, val: u8) {
        if self.buf.above_seg_pred.is_empty() {
            return;
        }
        let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(self.blk.mi_size)]);
        let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(self.blk.mi_size)]);
        let c = self.blk.mi_col;
        let x1 = (c + bw4).min(self.fh.mi_cols);
        self.buf.above_seg_pred[c..x1].fill(val);
        let y0 = self.blk.mi_row - self.sb_row;
        let y1 = (y0 + bh4).min(32);
        self.sc.left_seg_pred[y0..y1].fill(val);
    }

    fn inter_segment_id(&mut self, pre_skip: bool) -> ImgResult<()> {
        if !self.fh.segmentation_enabled {
            self.blk.segment_id = 0;
            return Ok(());
        }
        let pred_seg = self.get_predicted_segment_id();
        if self.fh.segmentation_update_map {
            if pre_skip && !self.fh.seg_id_pre_skip {
                self.blk.segment_id = 0;
                return Ok(());
            }
            if !pre_skip && self.blk.skip {
                self.set_seg_pred_ctx(0);
                return self.read_segment_id();
            }
            if self.fh.segmentation_temporal_update {
                let ctx = usize::from(self.sc.left_seg_pred[self.blk.mi_row - self.sb_row])
                    + usize::from(self.buf.above_seg_pred[self.blk.mi_col]);
                let predicted = self.sd.read_bin(&mut self.cdfs.segment_id_predicted[ctx]);
                if predicted {
                    self.blk.segment_id = pred_seg;
                } else {
                    self.read_segment_id()?;
                }
                self.set_seg_pred_ctx(u8::from(predicted));
            } else {
                self.read_segment_id()?;
            }
        } else {
            self.blk.segment_id = pred_seg;
        }
        Ok(())
    }

    fn read_skip_mode(&mut self) {
        let ms = self.blk.mi_size;
        if self.seg_active(SEG_LVL_SKIP)
            || self.seg_active(SEG_LVL_REF_FRAME)
            || self.seg_active(SEG_LVL_GLOBALMV)
            || !self.fh.skip_mode_present
            || block_w(ms) < 8
            || block_h(ms) < 8
        {
            self.blk.skip_mode = false;
            return;
        }
        let mc = self.fh.mi_cols;
        let mut ctx = 0usize;
        if self.blk.avail_u
            && (self.buf.mi[(self.blk.mi_row - 1) * mc + self.blk.mi_col].flags & MI_FLAG_SKIP_MODE)
                != 0
        {
            ctx += 1;
        }
        if self.blk.avail_l
            && (self.buf.mi[self.blk.mi_row * mc + (self.blk.mi_col - 1)].flags & MI_FLAG_SKIP_MODE)
                != 0
        {
            ctx += 1;
        }
        self.blk.skip_mode = self.sd.read_bin(&mut self.cdfs.skip_mode[ctx]);
    }

    fn read_skip(&mut self) {
        if self.fh.seg_id_pre_skip && self.seg_active(SEG_LVL_SKIP) {
            self.blk.skip = true;
            return;
        }
        let mc = self.fh.mi_cols;
        let mut ctx = 0usize;
        if self.blk.avail_u
            && (self.buf.mi[(self.blk.mi_row - 1) * mc + self.blk.mi_col].flags & MI_FLAG_SKIP) != 0
        {
            ctx += 1;
        }
        if self.blk.avail_l
            && (self.buf.mi[self.blk.mi_row * mc + (self.blk.mi_col - 1)].flags & MI_FLAG_SKIP) != 0
        {
            ctx += 1;
        }
        self.blk.skip = self.sd.read_bin(&mut self.cdfs.skip[ctx]);
    }

    fn read_cdef(&mut self) {
        if self.blk.skip || self.fh.coded_lossless || !self.seq.enable_cdef || self.fh.allow_intrabc
        {
            return;
        }
        let cols = self.fh.mi_cols.div_ceil(16);
        let rows = self.fh.mi_rows.div_ceil(16);
        let r0 = self.blk.mi_row >> 4;
        let c0 = self.blk.mi_col >> 4;
        if self.buf.cdef_idx[r0 * cols + c0] == -1 {
            let v = self.sd.read_literal(u32::from(self.fh.cdef_bits)) as i8;
            let w4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(self.blk.mi_size)]);
            let h4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(self.blk.mi_size)]);
            let r_span = h4.div_ceil(16);
            let c_span = w4.div_ceil(16);
            for dr in 0..r_span {
                if r0 + dr < rows {
                    for dc in 0..c_span {
                        if c0 + dc < cols {
                            self.buf.cdef_idx[(r0 + dr) * cols + (c0 + dc)] = v;
                        }
                    }
                }
            }
        }
    }

    fn read_delta_qindex(&mut self) {
        let sb = if self.seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        if self.blk.mi_size == sb && self.blk.skip {
            return;
        }
        if self.read_deltas {
            let mut abs = self.sd.read_symbol(&mut self.cdfs.delta_q);
            if abs == DELTA_Q_SMALL {
                let rem = self.sd.read_literal(3) + 1;
                let bits = self.sd.read_literal(rem);
                abs = (bits + (1 << rem) + 1) as usize;
            }
            if abs != 0 {
                let sign = self.sd.read_bool();
                let d = if sign { -(abs as i32) } else { abs as i32 };
                self.current_q_index =
                    (self.current_q_index + (d << self.fh.delta_q_res)).clamp(1, 255);
            }
        }
    }

    fn read_delta_lf(&mut self) {
        let sb = if self.seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        if self.blk.mi_size == sb && self.blk.skip {
            return;
        }
        if self.read_deltas && self.fh.delta_lf_present {
            let cnt = if self.fh.delta_lf_multi {
                if self.seq.color.num_planes > 1 {
                    FRAME_LF_COUNT
                } else {
                    FRAME_LF_COUNT - 2
                }
            } else {
                1
            };
            for i in 0..cnt {
                let mut abs = if self.fh.delta_lf_multi {
                    self.sd.read_symbol(&mut self.cdfs.delta_lf_multi[i])
                } else {
                    self.sd.read_symbol(&mut self.cdfs.delta_lf)
                };
                if abs == DELTA_LF_SMALL {
                    let n = self.sd.read_literal(3) + 1;
                    let bits = self.sd.read_literal(n);
                    abs = (bits + (1 << n) + 1) as usize;
                }
                if abs != 0 {
                    let sign = self.sd.read_bool();
                    let d = if sign { -(abs as i32) } else { abs as i32 };
                    let nv = i32::from(self.delta_lf[i]) + (d << self.fh.delta_lf_res);
                    self.delta_lf[i] = nv.clamp(-MAX_LOOP_FILTER, MAX_LOOP_FILTER) as i8;
                }
            }
        }
    }

    fn inter_frame_mode_info(&mut self) -> ImgResult<()> {
        let mc = self.fh.mi_cols;
        let (r, c) = (self.blk.mi_row, self.blk.mi_col);
        self.blk.left_ref = if self.blk.avail_l {
            self.buf.inter_mi[r * mc + (c - 1)].ref_frames
        } else {
            [INTRA_FRAME, REF_NONE]
        };
        self.blk.above_ref = if self.blk.avail_u {
            self.buf.inter_mi[(r - 1) * mc + c].ref_frames
        } else {
            [INTRA_FRAME, REF_NONE]
        };
        self.blk.left_intra = self.blk.left_ref[0] <= INTRA_FRAME;
        self.blk.above_intra = self.blk.above_ref[0] <= INTRA_FRAME;
        self.blk.left_single = self.blk.left_ref[1] <= INTRA_FRAME;
        self.blk.above_single = self.blk.above_ref[1] <= INTRA_FRAME;

        self.blk.skip = false;
        self.inter_segment_id(true)?;
        self.read_skip_mode();
        if self.blk.skip_mode {
            self.blk.skip = true;
        } else {
            self.read_skip();
        }
        if !self.fh.seg_id_pre_skip {
            self.inter_segment_id(false)?;
        }
        self.blk.lossless = self.fh.lossless_array[usize::from(self.blk.segment_id)];
        self.read_cdef();
        self.read_delta_qindex();
        self.read_delta_lf();
        self.read_deltas = false;

        self.blk.is_inter = if self.blk.skip_mode {
            true
        } else if self.seg_active(SEG_LVL_REF_FRAME) {
            self.fh.feature_data[usize::from(self.blk.segment_id)][SEG_LVL_REF_FRAME]
                != i16::from(INTRA_FRAME)
        } else if self.seg_active(SEG_LVL_GLOBALMV) {
            true
        } else {
            let ctx = if self.blk.avail_u && self.blk.avail_l {
                if self.blk.left_intra && self.blk.above_intra {
                    3
                } else {
                    usize::from(self.blk.left_intra || self.blk.above_intra)
                }
            } else if self.blk.avail_u || self.blk.avail_l {
                2 * usize::from(if self.blk.avail_u {
                    self.blk.above_intra
                } else {
                    self.blk.left_intra
                })
            } else {
                0
            };
            self.sd.read_bin(&mut self.cdfs.is_inter[ctx])
        };

        if self.blk.is_inter {
            self.inter_block_mode_info()
        } else {
            self.blk.ref_frame = [INTRA_FRAME, REF_NONE];
            let sg = usize::from(t::SIZE_GROUP[usize::from(self.blk.mi_size)]);
            self.blk.y_mode = self.sd.read_symbol(&mut self.cdfs.y_mode[sg]) as u8;
            self.read_intra_tail();
            Ok(())
        }
    }

    #[inline]
    fn count_refs(&self, ft: i8) -> usize {
        let mut n = 0usize;
        if self.blk.avail_u {
            n += usize::from(self.blk.above_ref[0] == ft);
            n += usize::from(self.blk.above_ref[1] == ft);
        }
        if self.blk.avail_l {
            n += usize::from(self.blk.left_ref[0] == ft);
            n += usize::from(self.blk.left_ref[1] == ft);
        }
        n
    }

    fn read_ref_frames(&mut self) {
        if self.blk.skip_mode {
            self.blk.ref_frame = self.fh.skip_mode_frame;
            return;
        }
        if self.seg_active(SEG_LVL_REF_FRAME) {
            let rf =
                self.fh.feature_data[usize::from(self.blk.segment_id)][SEG_LVL_REF_FRAME] as i8;
            self.blk.ref_frame = [rf, REF_NONE];
            return;
        }
        if self.seg_active(SEG_LVL_SKIP) || self.seg_active(SEG_LVL_GLOBALMV) {
            self.blk.ref_frame = [LAST_FRAME, REF_NONE];
            return;
        }
        let bw4 = t::NUM_4X4_BLOCKS_WIDE[usize::from(self.blk.mi_size)];
        let bh4 = t::NUM_4X4_BLOCKS_HIGH[usize::from(self.blk.mi_size)];
        let is_comp = if self.fh.reference_select && bw4.min(bh4) >= 2 {
            let (au, al) = (self.blk.avail_u, self.blk.avail_l);
            let (asg, lsg) = (self.blk.above_single, self.blk.left_single);
            let (a0, l0) = (self.blk.above_ref[0], self.blk.left_ref[0]);
            let ctx = if au && al {
                if asg && lsg {
                    usize::from(check_backward(a0) ^ check_backward(l0))
                } else if asg {
                    2 + usize::from(check_backward(a0) || self.blk.above_intra)
                } else if lsg {
                    2 + usize::from(check_backward(l0) || self.blk.left_intra)
                } else {
                    4
                }
            } else if au {
                if asg {
                    usize::from(check_backward(a0))
                } else {
                    3
                }
            } else if al {
                if lsg {
                    usize::from(check_backward(l0))
                } else {
                    3
                }
            } else {
                1
            };
            self.sd.read_bin(&mut self.cdfs.comp_mode[ctx])
        } else {
            false
        };

        let c_l = self.count_refs(LAST_FRAME);
        let c_l2 = self.count_refs(LAST2_FRAME);
        let c_l3 = self.count_refs(LAST3_FRAME);
        let c_g = self.count_refs(GOLDEN_FRAME);
        let c_b = self.count_refs(BWDREF_FRAME);
        let c_a2 = self.count_refs(ALTREF2_FRAME);
        let c_a = self.count_refs(ALTREF_FRAME);
        let ctx_fwd_bwd = ref_count_ctx(c_l + c_l2 + c_l3 + c_g, c_b + c_a2 + c_a);
        let ctx_l12_l3g = ref_count_ctx(c_l + c_l2, c_l3 + c_g);
        let ctx_l_l2 = ref_count_ctx(c_l, c_l2);
        let ctx_l3_g = ref_count_ctx(c_l3, c_g);
        let ctx_ba2_a = ref_count_ctx(c_b + c_a2, c_a);
        let ctx_b_a2 = ref_count_ctx(c_b, c_a2);

        if is_comp {
            let crt_ctx = self.comp_ref_type_ctx();
            let bidir = self.sd.read_bin(&mut self.cdfs.comp_ref_type[crt_ctx]);
            if !bidir {
                if self
                    .sd
                    .read_bin(&mut self.cdfs.uni_comp_ref[ctx_fwd_bwd][0])
                {
                    self.blk.ref_frame = [BWDREF_FRAME, ALTREF_FRAME];
                } else {
                    let c1 = ref_count_ctx(c_l2, c_l3 + c_g);
                    if self.sd.read_bin(&mut self.cdfs.uni_comp_ref[c1][1]) {
                        let r1 = if self.sd.read_bin(&mut self.cdfs.uni_comp_ref[ctx_l3_g][2]) {
                            GOLDEN_FRAME
                        } else {
                            LAST3_FRAME
                        };
                        self.blk.ref_frame = [LAST_FRAME, r1];
                    } else {
                        self.blk.ref_frame = [LAST_FRAME, LAST2_FRAME];
                    }
                }
            } else {
                let r0 = if !self.sd.read_bin(&mut self.cdfs.comp_ref[ctx_l12_l3g][0]) {
                    if self.sd.read_bin(&mut self.cdfs.comp_ref[ctx_l_l2][1]) {
                        LAST2_FRAME
                    } else {
                        LAST_FRAME
                    }
                } else if self.sd.read_bin(&mut self.cdfs.comp_ref[ctx_l3_g][2]) {
                    GOLDEN_FRAME
                } else {
                    LAST3_FRAME
                };
                let r1 = if !self.sd.read_bin(&mut self.cdfs.comp_bwd_ref[ctx_ba2_a][0]) {
                    if self.sd.read_bin(&mut self.cdfs.comp_bwd_ref[ctx_b_a2][1]) {
                        ALTREF2_FRAME
                    } else {
                        BWDREF_FRAME
                    }
                } else {
                    ALTREF_FRAME
                };
                self.blk.ref_frame = [r0, r1];
            }
        } else {
            let r0 = if self.sd.read_bin(&mut self.cdfs.single_ref[ctx_fwd_bwd][0]) {
                if !self.sd.read_bin(&mut self.cdfs.single_ref[ctx_ba2_a][1]) {
                    if self.sd.read_bin(&mut self.cdfs.single_ref[ctx_b_a2][5]) {
                        ALTREF2_FRAME
                    } else {
                        BWDREF_FRAME
                    }
                } else {
                    ALTREF_FRAME
                }
            } else if self.sd.read_bin(&mut self.cdfs.single_ref[ctx_l12_l3g][2]) {
                if self.sd.read_bin(&mut self.cdfs.single_ref[ctx_l3_g][4]) {
                    GOLDEN_FRAME
                } else {
                    LAST3_FRAME
                }
            } else if self.sd.read_bin(&mut self.cdfs.single_ref[ctx_l_l2][3]) {
                LAST2_FRAME
            } else {
                LAST_FRAME
            };
            self.blk.ref_frame = [r0, REF_NONE];
        }
    }

    fn comp_ref_type_ctx(&self) -> usize {
        let [a0, a1] = self.blk.above_ref;
        let [l0, l1] = self.blk.left_ref;
        let (au, al) = (self.blk.avail_u, self.blk.avail_l);
        let aci = au && !self.blk.above_intra && !self.blk.above_single;
        let lci = al && !self.blk.left_intra && !self.blk.left_single;
        let auc = aci && is_samedir_ref_pair(a0, a1);
        let luc = lci && is_samedir_ref_pair(l0, l1);
        if au && !self.blk.above_intra && al && !self.blk.left_intra {
            let sd = usize::from(is_samedir_ref_pair(a0, l0));
            if !aci && !lci {
                1 + 2 * sd
            } else if !aci {
                if !luc { 1 } else { 3 + sd }
            } else if !lci {
                if !auc { 1 } else { 3 + sd }
            } else if !auc && !luc {
                0
            } else if !auc || !luc {
                2
            } else {
                3 + usize::from((a0 == BWDREF_FRAME) == (l0 == BWDREF_FRAME))
            }
        } else if au && al {
            if aci {
                1 + 2 * usize::from(auc)
            } else if lci {
                1 + 2 * usize::from(luc)
            } else {
                2
            }
        } else if aci {
            4 * usize::from(auc)
        } else if lci {
            4 * usize::from(luc)
        } else {
            2
        }
    }

    fn mv_stack_ctx(&self) -> MvStackCtx<'_> {
        MvStackCtx {
            fh: self.fh,
            bounds: self.bounds,
            mi: self.buf.mi,
            inter_mi: self.buf.inter_mi,
            mfmv: self.buf.mfmv,
            mi_row: self.blk.mi_row,
            mi_col: self.blk.mi_col,
            mi_size: self.blk.mi_size,
            ref_frame: self.blk.ref_frame,
        }
    }

    fn run_find_mv_stack(&self, is_comp: bool) -> MvStackResult {
        find_mv_stack(&self.mv_stack_ctx(), is_comp)
    }

    fn inter_block_mode_info(&mut self) -> ImgResult<()> {
        self.read_ref_frames();
        let is_comp = self.blk.ref_frame[1] > INTRA_FRAME;
        let mv_res = self.run_find_mv_stack(is_comp);

        self.blk.y_mode = if self.blk.skip_mode {
            NEAREST_NEARESTMV
        } else if self.seg_active(SEG_LVL_SKIP) || self.seg_active(SEG_LVL_GLOBALMV) {
            GLOBALMV
        } else if is_comp {
            let ctx = usize::from(
                t::COMPOUND_MODE_CTX_MAP[mv_res.ref_mv_ctx >> 1]
                    [mv_res.new_mv_ctx.min(COMP_NEWMV_CTXS - 1)],
            );
            NEAREST_NEARESTMV + self.sd.read_symbol(&mut self.cdfs.compound_mode[ctx]) as u8
        } else if !self.sd.read_bin(&mut self.cdfs.new_mv[mv_res.new_mv_ctx]) {
            NEWMV
        } else if !self.sd.read_bin(&mut self.cdfs.zero_mv[mv_res.zero_mv_ctx]) {
            GLOBALMV
        } else if !self.sd.read_bin(&mut self.cdfs.ref_mv[mv_res.ref_mv_ctx]) {
            NEARESTMV
        } else {
            NEARMV
        };

        self.blk.ref_mv_idx = 0;
        if self.blk.y_mode == NEWMV || self.blk.y_mode == NEW_NEWMV {
            for idx in 0..2 {
                if mv_res.num_found > idx + 1 {
                    let dc = usize::from(mv_res.drl_ctx[idx]);
                    if !self.sd.read_bin(&mut self.cdfs.drl_mode[dc]) {
                        self.blk.ref_mv_idx = idx;
                        break;
                    }
                    self.blk.ref_mv_idx = idx + 1;
                }
            }
        } else if has_nearmv(self.blk.y_mode) {
            self.blk.ref_mv_idx = 1;
            for idx in 1..3 {
                if mv_res.num_found > idx + 1 {
                    let dc = usize::from(mv_res.drl_ctx[idx]);
                    if !self.sd.read_bin(&mut self.cdfs.drl_mode[dc]) {
                        self.blk.ref_mv_idx = idx;
                        break;
                    }
                    self.blk.ref_mv_idx = idx + 1;
                }
            }
        }

        self.assign_mv(is_comp, &mv_res)?;
        self.read_interintra_mode(is_comp);
        self.read_motion_mode(is_comp);
        self.read_compound_type(is_comp);

        if self.fh.interpolation_filter == SWITCHABLE {
            let dirs = if self.seq.enable_dual_filter { 2 } else { 1 };
            let needs = self.needs_interp_filter();
            for dir in 0..dirs {
                self.blk.interp_filter[dir] = if needs {
                    let ctx = self.interp_filter_ctx(dir);
                    self.sd.read_symbol(&mut self.cdfs.interp_filter[ctx]) as u8
                } else {
                    EIGHTTAP
                };
            }
            if !self.seq.enable_dual_filter {
                self.blk.interp_filter[1] = self.blk.interp_filter[0];
            }
        } else {
            self.blk.interp_filter = [self.fh.interpolation_filter; 2];
        }
        Ok(())
    }

    fn needs_interp_filter(&self) -> bool {
        let large = block_w(self.blk.mi_size).min(block_h(self.blk.mi_size)) >= 8;
        if self.blk.skip_mode || self.blk.motion_mode == LOCALWARP {
            false
        } else if large && self.blk.y_mode == GLOBALMV {
            self.fh.gm_type[self.blk.ref_frame[0] as usize] == TRANSLATION
        } else if large && self.blk.y_mode == GLOBAL_GLOBALMV {
            self.fh.gm_type[self.blk.ref_frame[0] as usize] == TRANSLATION
                || self.fh.gm_type[self.blk.ref_frame[1] as usize] == TRANSLATION
        } else {
            true
        }
    }

    fn interp_filter_ctx(&self, dir: usize) -> usize {
        let mc = self.fh.mi_cols;
        let rf0 = self.blk.ref_frame[0];
        let base = ((dir & 1) * 2 + usize::from(self.blk.ref_frame[1] > INTRA_FRAME)) * 4;
        let mut lt = 3usize;
        let mut at = 3usize;
        if self.blk.avail_l {
            let im = &self.buf.inter_mi[self.blk.mi_row * mc + (self.blk.mi_col - 1)];
            if im.ref_frames[0] == rf0 || im.ref_frames[1] == rf0 {
                lt = usize::from(im.interp_filters[dir]);
            }
        }
        if self.blk.avail_u {
            let im = &self.buf.inter_mi[(self.blk.mi_row - 1) * mc + self.blk.mi_col];
            if im.ref_frames[0] == rf0 || im.ref_frames[1] == rf0 {
                at = usize::from(im.interp_filters[dir]);
            }
        }
        base + if lt == at {
            lt
        } else if lt == 3 {
            at
        } else if at == 3 {
            lt
        } else {
            3
        }
    }

    fn get_comp_mode(&self, list: usize) -> u8 {
        let ym = self.blk.y_mode;
        if list == 0 {
            if ym < NEAREST_NEARESTMV {
                ym
            } else if matches!(ym, NEW_NEWMV | NEW_NEARESTMV | NEW_NEARMV) {
                NEWMV
            } else if matches!(ym, NEAREST_NEARESTMV | NEAREST_NEWMV) {
                NEARESTMV
            } else if matches!(ym, NEAR_NEARMV | NEAR_NEWMV) {
                NEARMV
            } else {
                GLOBALMV
            }
        } else if matches!(ym, NEW_NEWMV | NEAREST_NEWMV | NEAR_NEWMV) {
            NEWMV
        } else if matches!(ym, NEAREST_NEARESTMV | NEW_NEARESTMV) {
            NEARESTMV
        } else if matches!(ym, NEAR_NEARMV | NEW_NEARMV) {
            NEARMV
        } else {
            GLOBALMV
        }
    }

    fn assign_mv(&mut self, is_comp: bool, mv_res: &MvStackResult) -> ImgResult<()> {
        let n = if is_comp { 2 } else { 1 };
        for i in 0..n {
            let cm = if self.blk.use_intrabc {
                NEWMV
            } else {
                self.get_comp_mode(i)
            };
            let pred = if self.blk.use_intrabc {
                let mut p = mv_res.stack[0][0];
                if p == [0, 0] {
                    p = mv_res.stack[1][0];
                }
                if p == [0, 0] {
                    let sb4 = if self.seq.use_128x128_superblock {
                        32
                    } else {
                        16
                    };
                    if self.blk.mi_row < self.bounds.row_start + sb4 {
                        p = [
                            0,
                            -((sb4 as i32) * (MI_SIZE as i32) + INTRABC_DELAY_PIXELS) * 8,
                        ];
                    } else {
                        p = [-((sb4 as i32) * (MI_SIZE as i32) * 8), 0];
                    }
                }
                p
            } else if cm == GLOBALMV {
                mv_res.global_mvs[i]
            } else {
                let mut pos = if cm == NEARESTMV {
                    0
                } else {
                    self.blk.ref_mv_idx
                };
                if cm == NEWMV && mv_res.num_found <= 1 {
                    pos = 0;
                }
                mv_res.stack[pos][i]
            };
            let mv = if cm == NEWMV {
                let d = self.read_mv_diff();
                [pred[0].saturating_add(d[0]), pred[1].saturating_add(d[1])]
            } else {
                pred
            };
            if i64::from(mv[0]).abs() >= (1 << 14) || i64::from(mv[1]).abs() >= (1 << 14) {
                return Err(ImgError::malformed("AV1 motion vector out of range", None));
            }
            self.blk.mv[i] = mv;
        }
        if self.blk.use_intrabc {
            self.validate_intrabc_mv(self.blk.mv[0])?;
        }
        Ok(())
    }

    /// AV1 §6.10.25 `is_mv_valid` IntraBC conformance check.
    fn validate_intrabc_mv(&self, mv: Mv) -> ImgResult<()> {
        if (mv[0] & 7) != 0 || (mv[1] & 7) != 0 {
            return Err(ImgError::malformed(
                "invalid AV1 IntraBC motion vector",
                None,
            ));
        }
        let bw = block_w(self.blk.mi_size) as i32;
        let bh = block_h(self.blk.mi_size) as i32;
        let mut src_top = (self.blk.mi_row * MI_SIZE) as i32 + (mv[0] >> 3);
        let mut src_left = (self.blk.mi_col * MI_SIZE) as i32 + (mv[1] >> 3);
        let src_bot = src_top + bh;
        let src_right = src_left + bw;
        if self.blk.has_chroma {
            if bw < 8 && self.sx != 0 {
                src_left -= 4;
            }
            if bh < 8 && self.sy != 0 {
                src_top -= 4;
            }
        }
        if src_top < (self.bounds.row_start * MI_SIZE) as i32
            || src_left < (self.bounds.col_start * MI_SIZE) as i32
            || src_bot > (self.bounds.row_end * MI_SIZE) as i32
            || src_right > (self.bounds.col_end * MI_SIZE) as i32
        {
            return Err(ImgError::malformed(
                "AV1 IntraBC motion vector outside tile",
                None,
            ));
        }
        const DELAY_SB64: i64 = (INTRABC_DELAY_PIXELS / 64) as i64;
        let sb128 = self.seq.use_128x128_superblock;
        let sb_h = if sb128 { 128i64 } else { 64i64 };
        let active_sb_row = ((self.blk.mi_row * MI_SIZE) as i64) / sb_h;
        let active_sb64_col = ((self.blk.mi_col * MI_SIZE) as i64) >> 6;
        let src_sb_row = i64::from(src_bot - 1) / sb_h;
        let src_sb64_col = i64::from(src_right - 1) >> 6;
        let total_sb64 = (((self.bounds.col_end - self.bounds.col_start - 1) >> 4) + 1) as i64;
        let active_sb64 = active_sb_row * total_sb64 + active_sb64_col;
        let src_sb64 = src_sb_row * total_sb64 + src_sb64_col;
        let gradient = 1 + DELAY_SB64 + i64::from(sb128);
        let wf_off = gradient * (active_sb_row - src_sb_row);
        if src_sb64 >= active_sb64 - DELAY_SB64
            || src_sb_row > active_sb_row
            || src_sb64_col >= active_sb64_col - DELAY_SB64 + wf_off
        {
            return Err(ImgError::malformed(
                "AV1 IntraBC motion vector outside decoded region",
                None,
            ));
        }
        Ok(())
    }

    fn read_mv_diff(&mut self) -> Mv {
        let mctx = if self.blk.use_intrabc {
            MV_INTRABC_CONTEXT
        } else {
            0
        };
        let joint = self.sd.read_symbol(&mut self.cdfs.mv_joint[mctx]);
        let mut d = [0i32; 2];
        if joint == MV_JOINT_HZVNZ || joint == MV_JOINT_HNZVNZ {
            d[0] = self.read_mv_component(mctx, 0);
        }
        if joint == MV_JOINT_HNZVZ || joint == MV_JOINT_HNZVNZ {
            d[1] = self.read_mv_component(mctx, 1);
        }
        d
    }

    fn read_mv_component(&mut self, mctx: usize, comp: usize) -> i32 {
        let sign = self.sd.read_bin(&mut self.cdfs.mv_sign[mctx][comp]);
        let cls = self.sd.read_symbol(&mut self.cdfs.mv_class[mctx][comp]);
        let mag = if cls == 0 {
            let c0 = usize::from(self.sd.read_bin(&mut self.cdfs.mv_class0_bit[mctx][comp]));
            let fr = if self.fh.force_integer_mv {
                3
            } else {
                self.sd
                    .read_symbol(&mut self.cdfs.mv_class0_fr[mctx][comp][c0])
            };
            let hp = if self.fh.allow_high_precision_mv {
                usize::from(self.sd.read_bin(&mut self.cdfs.mv_class0_hp[mctx][comp]))
            } else {
                1
            };
            ((c0 << 3) | (fr << 1) | hp) as i32 + 1
        } else {
            let mut d = 0i32;
            for i in 0..cls {
                if self.sd.read_bin(&mut self.cdfs.mv_bit[mctx][comp][i]) {
                    d |= 1 << i;
                }
            }
            let fr = if self.fh.force_integer_mv {
                3
            } else {
                self.sd.read_symbol(&mut self.cdfs.mv_fr[mctx][comp]) as i32
            };
            let hp = if self.fh.allow_high_precision_mv {
                i32::from(self.sd.read_bin(&mut self.cdfs.mv_hp[mctx][comp]))
            } else {
                1
            };
            (CLASS0_SIZE << (cls + 2)) + ((d << 3) | (fr << 1) | hp) + 1
        };
        if sign { -mag } else { mag }
    }

    fn read_interintra_mode(&mut self, is_comp: bool) {
        let ms = self.blk.mi_size;
        if !self.blk.skip_mode
            && self.seq.enable_interintra_compound
            && !is_comp
            && (BLOCK_8X8..=BLOCK_32X32).contains(&ms)
        {
            let ctx = usize::from(t::SIZE_GROUP[usize::from(ms)]) - 1;
            if self.sd.read_bin(&mut self.cdfs.inter_intra[ctx]) {
                self.blk.interintra = true;
                self.blk.interintra_mode =
                    self.sd.read_symbol(&mut self.cdfs.inter_intra_mode[ctx]) as u8;
                self.blk.ref_frame[1] = INTRA_FRAME;
                self.blk.angle_delta_y = 0;
                self.blk.angle_delta_uv = 0;
                self.blk.use_filter_intra = false;
                self.blk.wedge_interintra = self
                    .sd
                    .read_bin(&mut self.cdfs.wedge_inter_intra[usize::from(ms)]);
                if self.blk.wedge_interintra {
                    self.blk.wedge_index = self
                        .sd
                        .read_symbol(&mut self.cdfs.wedge_index[usize::from(ms)])
                        as u8;
                    self.blk.wedge_sign = false;
                }
            }
        }
    }

    fn read_motion_mode(&mut self, is_comp: bool) {
        if let Some(sc) = self.buf.inter_scratch.as_deref_mut() {
            sc.local_warp = None;
        }
        let ms = self.blk.mi_size;
        if self.blk.skip_mode
            || !self.fh.is_motion_mode_switchable
            || block_w(ms).min(block_h(ms)) < 8
        {
            self.blk.motion_mode = SIMPLE;
            return;
        }
        let rf0 = self.blk.ref_frame[0];
        if !self.fh.force_integer_mv
            && (self.blk.y_mode == GLOBALMV || self.blk.y_mode == GLOBAL_GLOBALMV)
            && self.fh.gm_type[rf0 as usize] > TRANSLATION
        {
            self.blk.motion_mode = SIMPLE;
            return;
        }
        let mctx = self.mv_stack_ctx();
        if is_comp
            || self.blk.ref_frame[1] == INTRA_FRAME
            || !has_overlappable_candidates(&mctx, self.blk.avail_u, self.blk.avail_l)
        {
            self.blk.motion_mode = SIMPLE;
            return;
        }
        let (num_samples, cands) =
            find_warp_samples(&mctx, self.blk.avail_u, self.blk.avail_l, self.blk.mv[0]);
        let scaled =
            self.refs[(rf0 - LAST_FRAME) as usize].is_some_and(|rf| is_scaled(self.fh, rf));
        if self.fh.force_integer_mv || num_samples == 0 || !self.fh.allow_warped_motion || scaled {
            self.blk.motion_mode = if self.sd.read_bin(&mut self.cdfs.use_obmc[usize::from(ms)]) {
                OBMC
            } else {
                SIMPLE
            };
        } else {
            self.blk.motion_mode =
                self.sd
                    .read_symbol(&mut self.cdfs.motion_mode[usize::from(ms)]) as u8;
            if self.blk.motion_mode == LOCALWARP
                && let Some(wp) = warp_estimation(
                    (self.blk.mi_row, self.blk.mi_col, ms),
                    self.blk.mv[0],
                    &cands[..num_samples],
                )
                && let Some(sh) = setup_shear(&wp)
                && let Some(sc) = self.buf.inter_scratch.as_deref_mut()
            {
                sc.local_warp = Some((wp, sh));
            }
        }
    }

    fn read_compound_type(&mut self, is_comp: bool) {
        self.blk.comp_group_idx = 0;
        self.blk.compound_idx = 1;
        if self.blk.skip_mode {
            self.blk.compound_type = COMPOUND_AVERAGE;
            return;
        }
        let ms = usize::from(self.blk.mi_size);
        let mc = self.fh.mi_cols;
        if is_comp {
            let n = t::WEDGE_BITS[ms];
            if self.seq.enable_masked_compound {
                let mut ctx = 0usize;
                if self.blk.avail_u {
                    if !self.blk.above_single {
                        ctx += usize::from(
                            self.buf.inter_mi[(self.blk.mi_row - 1) * mc + self.blk.mi_col]
                                .comp_group_idx,
                        );
                    } else if self.blk.above_ref[0] == ALTREF_FRAME {
                        ctx += 3;
                    }
                }
                if self.blk.avail_l {
                    if !self.blk.left_single {
                        ctx += usize::from(
                            self.buf.inter_mi[self.blk.mi_row * mc + (self.blk.mi_col - 1)]
                                .comp_group_idx,
                        );
                    } else if self.blk.left_ref[0] == ALTREF_FRAME {
                        ctx += 3;
                    }
                }
                self.blk.comp_group_idx =
                    u8::from(self.sd.read_bin(&mut self.cdfs.comp_group_idx[ctx.min(5)]));
            }
            if self.blk.comp_group_idx == 0 {
                if self.seq.enable_jnt_comp {
                    let fwd = self
                        .seq
                        .get_relative_dist(
                            self.fh.order_hints[self.blk.ref_frame[0] as usize],
                            self.fh.order_hint,
                        )
                        .abs();
                    let bck = self
                        .seq
                        .get_relative_dist(
                            self.fh.order_hints[self.blk.ref_frame[1] as usize],
                            self.fh.order_hint,
                        )
                        .abs();
                    let mut ctx = if fwd == bck { 3 } else { 0 };
                    if self.blk.avail_u {
                        if !self.blk.above_single {
                            ctx += usize::from(
                                self.buf.inter_mi[(self.blk.mi_row - 1) * mc + self.blk.mi_col]
                                    .compound_idx,
                            );
                        } else if self.blk.above_ref[0] == ALTREF_FRAME {
                            ctx += 1;
                        }
                    }
                    if self.blk.avail_l {
                        if !self.blk.left_single {
                            ctx += usize::from(
                                self.buf.inter_mi[self.blk.mi_row * mc + (self.blk.mi_col - 1)]
                                    .compound_idx,
                            );
                        } else if self.blk.left_ref[0] == ALTREF_FRAME {
                            ctx += 1;
                        }
                    }
                    self.blk.compound_idx =
                        u8::from(self.sd.read_bin(&mut self.cdfs.compound_idx[ctx]));
                    self.blk.compound_type = if self.blk.compound_idx != 0 {
                        COMPOUND_AVERAGE
                    } else {
                        COMPOUND_DISTANCE
                    };
                } else {
                    self.blk.compound_type = COMPOUND_AVERAGE;
                }
            } else if n == 0 {
                self.blk.compound_type = COMPOUND_DIFFWTD;
            } else {
                self.blk.compound_type =
                    self.sd.read_symbol(&mut self.cdfs.compound_type[ms]) as u8;
            }
            if self.blk.compound_type == COMPOUND_WEDGE {
                self.blk.wedge_index = self.sd.read_symbol(&mut self.cdfs.wedge_index[ms]) as u8;
                self.blk.wedge_sign = self.sd.read_bool();
            } else if self.blk.compound_type == COMPOUND_DIFFWTD {
                self.blk.mask_type = self.sd.read_bool();
            }
        } else if self.blk.interintra {
            self.blk.compound_type = if self.blk.wedge_interintra {
                COMPOUND_WEDGE
            } else {
                COMPOUND_INTRA
            };
        } else {
            self.blk.compound_type = COMPOUND_AVERAGE;
        }
    }

    // ========================================================================
    // Palette (§5.11.44, §5.11.47–5.11.48)
    // ========================================================================

    fn get_palette_cache(&self, plane: usize) -> (usize, [u16; 16]) {
        let mut cache = [0u16; 16];
        let above = if (self.blk.mi_row & 15) != 0 {
            self.buf.above_pal[plane][self.blk.mi_col]
        } else {
            PalEntry::default()
        };
        let left = if self.blk.avail_l {
            self.sc.left_pal[plane][self.blk.mi_row - self.sb_row]
        } else {
            PalEntry::default()
        };
        let an = usize::from(above.size);
        let ln = usize::from(left.size);
        let (mut ai, mut li, mut n) = (0usize, 0usize, 0usize);
        while ai < an && li < ln {
            let ac = above.colors[ai];
            let lc = left.colors[li];
            if lc < ac {
                if n == 0 || lc != cache[n - 1] {
                    cache[n] = lc;
                    n += 1;
                }
                li += 1;
            } else {
                if n == 0 || ac != cache[n - 1] {
                    cache[n] = ac;
                    n += 1;
                }
                ai += 1;
                if lc == ac {
                    li += 1;
                }
            }
        }
        while ai < an {
            let v = above.colors[ai];
            ai += 1;
            if n == 0 || v != cache[n - 1] {
                cache[n] = v;
                n += 1;
            }
        }
        while li < ln {
            let v = left.colors[li];
            li += 1;
            if n == 0 || v != cache[n - 1] {
                cache[n] = v;
                n += 1;
            }
        }
        (n, cache)
    }

    fn read_sorted_palette(&mut self, plane: usize, size: usize, is_y: bool) -> [u16; 8] {
        let bd = self.seq.color.bit_depth;
        let bdu = u32::from(bd);
        let (cache_n, cache) = self.get_palette_cache(plane);
        let mut colors = [0u16; 8];
        let mut idx = 0usize;
        for &cv in &cache[..cache_n] {
            if idx >= size {
                break;
            }
            if self.sd.read_bool() {
                colors[idx] = cv;
                idx += 1;
            }
        }
        if idx < size {
            colors[idx] = self.sd.read_literal(bdu) as u16;
            idx += 1;
        }
        let mut pal_bits = if idx < size {
            (bdu - 3) + self.sd.read_literal(2)
        } else {
            0
        };
        while idx < size {
            let mut delta = self.sd.read_literal(pal_bits) as i32;
            if is_y {
                delta += 1;
            }
            colors[idx] = clip1(i32::from(colors[idx - 1]) + delta, bd);
            let range = (1u32 << bdu) - u32::from(colors[idx]) - u32::from(is_y);
            pal_bits = pal_bits.min(ceil_log2(range));
            idx += 1;
        }
        libimg_core::sort_unstable_compact(&mut colors[..size]);
        colors
    }

    fn palette_mode_info(&mut self) {
        let ms = usize::from(self.blk.mi_size);
        let bsize_ctx = usize::from(t::MI_WIDTH_LOG2[ms] + t::MI_HEIGHT_LOG2[ms]) - 2;
        if self.blk.y_mode == DC_PRED {
            let mut ctx = 0usize;
            if self.blk.avail_u && self.buf.above_pal[0][self.blk.mi_col].size > 0 {
                ctx += 1;
            }
            if self.blk.avail_l && self.sc.left_pal[0][self.blk.mi_row - self.sb_row].size > 0 {
                ctx += 1;
            }
            if self
                .sd
                .read_bin(&mut self.cdfs.palette_y_mode[bsize_ctx][ctx])
            {
                let sz = self
                    .sd
                    .read_symbol(&mut self.cdfs.palette_y_size[bsize_ctx])
                    + 2;
                self.blk.palette_size_y = sz;
                self.blk.palette_y = self.read_sorted_palette(0, sz, true);
            }
        }
        if self.blk.has_chroma && self.blk.uv_mode == DC_PRED {
            let ctx = usize::from(self.blk.palette_size_y > 0);
            if self.sd.read_bin(&mut self.cdfs.palette_uv_mode[ctx]) {
                let sz = self
                    .sd
                    .read_symbol(&mut self.cdfs.palette_uv_size[bsize_ctx])
                    + 2;
                self.blk.palette_size_uv = sz;
                self.blk.palette_u = self.read_sorted_palette(1, sz, false);
                let bd = self.seq.color.bit_depth;
                let bdu = u32::from(bd);
                if self.sd.read_bool() {
                    let max_val = 1i32 << bdu;
                    let pal_bits = (bdu - 4) + self.sd.read_literal(2);
                    self.blk.palette_v[0] = self.sd.read_literal(bdu) as u16;
                    for i in 1..sz {
                        let mut d = self.sd.read_literal(pal_bits) as i32;
                        if d != 0 && self.sd.read_bool() {
                            d = -d;
                        }
                        let mut v = i32::from(self.blk.palette_v[i - 1]) + d;
                        if v < 0 {
                            v += max_val;
                        }
                        if v >= max_val {
                            v -= max_val;
                        }
                        self.blk.palette_v[i] = clip1(v, bd);
                    }
                } else {
                    for i in 0..sz {
                        self.blk.palette_v[i] = self.sd.read_literal(bdu) as u16;
                    }
                }
            }
        }
    }

    fn decode_palette_map(
        sd: &mut SymbolDecoder<'_>,
        cdfs: &mut CdfContext,
        map: &mut [u8; 64 * 64],
        is_uv: bool,
        n: usize,
        dims: (usize, usize, usize, usize),
    ) {
        let (bw, bh, ow, oh) = dims;
        map[0] = sd.read_ns(n as u32) as u8;
        for i in 1..(oh + ow - 1) {
            let j_hi = i.min(ow - 1);
            let j_lo = (i + 1).saturating_sub(oh);
            for j in (j_lo..=j_hi).rev() {
                let r = i - j;
                let mut scores = [0usize; PALETTE_COLORS];
                let mut order = [0u8, 1, 2, 3, 4, 5, 6, 7];
                if j > 0 {
                    scores[usize::from(map[r * bw + j - 1])] += 2;
                }
                if r > 0 && j > 0 {
                    scores[usize::from(map[(r - 1) * bw + j - 1])] += 1;
                }
                if r > 0 {
                    scores[usize::from(map[(r - 1) * bw + j])] += 2;
                }
                for a in 0..PALETTE_NUM_NEIGHBORS {
                    let mut ms = scores[a];
                    let mut mi = a;
                    for (b, &sb) in scores.iter().enumerate().take(n).skip(a + 1) {
                        if sb > ms {
                            ms = sb;
                            mi = b;
                        }
                    }
                    if mi != a {
                        let mo = order[mi];
                        for k in (a + 1..=mi).rev() {
                            scores[k] = scores[k - 1];
                            order[k] = order[k - 1];
                        }
                        scores[a] = ms;
                        order[a] = mo;
                    }
                }
                let hash = scores[0] * usize::from(t::PALETTE_COLOR_HASH_MULTIPLIERS[0])
                    + scores[1] * usize::from(t::PALETTE_COLOR_HASH_MULTIPLIERS[1])
                    + scores[2] * usize::from(t::PALETTE_COLOR_HASH_MULTIPLIERS[2]);
                let ctx = t::PALETTE_COLOR_CONTEXT[hash] as usize;
                let idx = sd.read_symbol(cdfs.palette_color_cdf(is_uv, n, ctx));
                map[r * bw + j] = order[idx];
            }
        }
        for r in 0..oh {
            let edge = map[r * bw + ow - 1];
            map[r * bw + ow..r * bw + bw].fill(edge);
        }
        for r in oh..bh {
            map.copy_within((oh - 1) * bw..(oh - 1) * bw + bw, r * bw);
        }
    }

    fn palette_tokens(&mut self) {
        if self.blk.palette_size_y == 0 && self.blk.palette_size_uv == 0 {
            return;
        }
        let bw = block_w(self.blk.mi_size);
        let bh = block_h(self.blk.mi_size);
        let ow = bw.min((self.fh.mi_cols - self.blk.mi_col) * MI_SIZE);
        let oh = bh.min((self.fh.mi_rows - self.blk.mi_row) * MI_SIZE);
        if self.blk.palette_size_y != 0 {
            self.blk.pal_stride_y = bw;
            Self::decode_palette_map(
                &mut self.sd,
                self.cdfs,
                &mut self.sc.color_map_y,
                false,
                self.blk.palette_size_y,
                (bw, bh, ow, oh),
            );
        }
        if self.blk.palette_size_uv != 0 {
            let (mut ubw, mut ubh) = (bw >> self.sx, bh >> self.sy);
            let (mut uow, mut uoh) = (ow >> self.sx, oh >> self.sy);
            if ubw < 4 {
                ubw += 2;
                uow += 2;
            }
            if ubh < 4 {
                ubh += 2;
                uoh += 2;
            }
            self.blk.pal_stride_uv = ubw;
            Self::decode_palette_map(
                &mut self.sd,
                self.cdfs,
                &mut self.sc.color_map_uv,
                true,
                self.blk.palette_size_uv,
                (ubw, ubh, uow, uoh),
            );
        }
    }

    // ========================================================================
    // TX size (§5.11.15–5.11.17)
    // ========================================================================

    fn get_above_tx_width(&self, row: usize, col: usize) -> usize {
        let mc = self.fh.mi_cols;
        if row == self.blk.mi_row {
            if !self.blk.avail_u {
                return 64;
            }
            let m = self.buf.mi[(row - 1) * mc + col];
            if (m.flags & (MI_FLAG_SKIP | MI_FLAG_IS_INTER)) == (MI_FLAG_SKIP | MI_FLAG_IS_INTER) {
                return block_w(m.mi_size);
            }
        }
        usize::from(t::TX_WIDTH[usize::from(self.buf.mi[(row - 1) * mc + col].inter_tx)])
    }

    fn get_left_tx_height(&self, row: usize, col: usize) -> usize {
        let mc = self.fh.mi_cols;
        if col == self.blk.mi_col {
            if !self.blk.avail_l {
                return 64;
            }
            let m = self.buf.mi[row * mc + (col - 1)];
            if (m.flags & (MI_FLAG_SKIP | MI_FLAG_IS_INTER)) == (MI_FLAG_SKIP | MI_FLAG_IS_INTER) {
                return block_h(m.mi_size);
            }
        }
        usize::from(t::TX_HEIGHT[usize::from(self.buf.mi[row * mc + (col - 1)].inter_tx)])
    }

    fn read_tx_size(&mut self, allow_select: bool) {
        if self.blk.lossless {
            self.blk.tx_size = TX_4X4;
            return;
        }
        let ms = self.blk.mi_size;
        let max_rect = t::MAX_TX_SIZE_RECT[usize::from(ms)];
        let max_depth = t::MAX_TX_DEPTH[usize::from(ms)];
        let mut tx = max_rect;
        if ms > BLOCK_4X4 && allow_select && self.fh.tx_mode == TX_MODE_SELECT {
            let mc = self.fh.mi_cols;
            let (r, c) = (self.blk.mi_row, self.blk.mi_col);
            let max_tw = usize::from(t::TX_WIDTH[usize::from(max_rect)]);
            let max_th = usize::from(t::TX_HEIGHT[usize::from(max_rect)]);
            let above_w = if self.blk.avail_u {
                let m = self.buf.mi[(r - 1) * mc + c];
                if (m.flags & MI_FLAG_IS_INTER) != 0 {
                    block_w(m.mi_size)
                } else {
                    self.get_above_tx_width(r, c)
                }
            } else {
                0
            };
            let left_h = if self.blk.avail_l {
                let m = self.buf.mi[r * mc + (c - 1)];
                if (m.flags & MI_FLAG_IS_INTER) != 0 {
                    block_h(m.mi_size)
                } else {
                    self.get_left_tx_height(r, c)
                }
            } else {
                0
            };
            let ctx = usize::from(above_w >= max_tw) + usize::from(left_h >= max_th);
            let depth = match max_depth {
                4 => self.sd.read_symbol(&mut self.cdfs.tx_64x64[ctx]),
                3 => self.sd.read_symbol(&mut self.cdfs.tx_32x32[ctx]),
                2 => self.sd.read_symbol(&mut self.cdfs.tx_16x16[ctx]),
                _ => self.sd.read_symbol(&mut self.cdfs.tx_8x8[ctx]),
            };
            for _ in 0..depth {
                tx = t::SPLIT_TX_SIZE[usize::from(tx)];
            }
        }
        self.blk.tx_size = tx;
    }

    fn read_var_tx_size(&mut self, row: usize, col: usize, tx_sz: u8, depth: usize) {
        if row >= self.fh.mi_rows || col >= self.fh.mi_cols {
            return;
        }
        let split = if tx_sz == TX_4X4 || depth == MAX_VARTX_DEPTH {
            false
        } else {
            let above =
                self.get_above_tx_width(row, col) < usize::from(t::TX_WIDTH[usize::from(tx_sz)]);
            let left =
                self.get_left_tx_height(row, col) < usize::from(t::TX_HEIGHT[usize::from(tx_sz)]);
            let size = 64.min(block_w(self.blk.mi_size).max(block_h(self.blk.mi_size)));
            let max_tx = usize::from(find_tx_size(size, size));
            let sqr_up = usize::from(t::TX_SIZE_SQR_UP[usize::from(tx_sz)]);
            let ctx = usize::from(sqr_up != max_tx) * 3
                + (TX_SIZES - 1 - max_tx) * 6
                + usize::from(above)
                + usize::from(left);
            self.sd.read_bin(&mut self.cdfs.txfm_split[ctx])
        };
        let w4 = usize::from(t::TX_WIDTH[usize::from(tx_sz)]) / MI_SIZE;
        let h4 = usize::from(t::TX_HEIGHT[usize::from(tx_sz)]) / MI_SIZE;
        if split {
            let sub = t::SPLIT_TX_SIZE[usize::from(tx_sz)];
            let sw = usize::from(t::TX_WIDTH[usize::from(sub)]) / MI_SIZE;
            let sh = usize::from(t::TX_HEIGHT[usize::from(sub)]) / MI_SIZE;
            let mut i = 0;
            while i < h4 {
                let mut j = 0;
                while j < w4 {
                    self.read_var_tx_size(row + i, col + j, sub, depth + 1);
                    j += sw;
                }
                i += sh;
            }
        } else {
            let mc = self.fh.mi_cols;
            let r_end = (row + h4).min(self.fh.mi_rows);
            let c_end = (col + w4).min(mc);
            for rr in row..r_end {
                for cc in col..c_end {
                    self.buf.mi[rr * mc + cc].inter_tx = tx_sz;
                }
            }
            self.blk.tx_size = tx_sz;
        }
    }

    fn read_block_tx_size(&mut self) {
        let ms = self.blk.mi_size;
        let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(ms)]);
        let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(ms)]);
        let (r0, c0) = (self.blk.mi_row, self.blk.mi_col);
        if self.fh.tx_mode == TX_MODE_SELECT
            && ms > BLOCK_4X4
            && self.blk.is_inter
            && !self.blk.skip
            && !self.blk.lossless
        {
            let max_tx = t::MAX_TX_SIZE_RECT[usize::from(ms)];
            let tw4 = usize::from(t::TX_WIDTH[usize::from(max_tx)]) / MI_SIZE;
            let th4 = usize::from(t::TX_HEIGHT[usize::from(max_tx)]) / MI_SIZE;
            let mut r = r0;
            while r < r0 + bh4 {
                let mut c = c0;
                while c < c0 + bw4 {
                    self.read_var_tx_size(r, c, max_tx, 0);
                    c += tw4;
                }
                r += th4;
            }
        } else {
            self.read_tx_size(!self.blk.skip || !self.blk.is_inter);
            if self.pure_intra && !self.blk.is_inter {
                return;
            }
            let mc = self.fh.mi_cols;
            let r_end = (r0 + bh4).min(self.fh.mi_rows);
            let c_end = (c0 + bw4).min(mc);
            let tx = self.blk.tx_size;
            for rr in r0..r_end {
                for cc in c0..c_end {
                    self.buf.mi[rr * mc + cc].inter_tx = tx;
                }
            }
        }
    }

    // ========================================================================
    // Prediction & residual (§5.11.33–5.11.46)
    // ========================================================================

    fn is_smooth_at(&self, row: usize, col: usize, plane: usize) -> bool {
        let idx = row * self.fh.mi_cols + col;
        let mode = if plane == 0 {
            self.buf.mi[idx].y_mode
        } else {
            if !self.buf.inter_mi.is_empty() && self.buf.inter_mi[idx].ref_frames[0] > INTRA_FRAME {
                return false;
            }
            self.buf.mi[idx].uv_mode
        };
        is_smooth_mode(mode)
    }

    fn get_filter_type(&self, plane: usize) -> bool {
        let au = if plane == 0 {
            self.blk.avail_u
        } else {
            self.blk.avail_u_chroma
        };
        let al = if plane == 0 {
            self.blk.avail_l
        } else {
            self.blk.avail_l_chroma
        };
        if au {
            let mut r = self.blk.mi_row - 1;
            let mut c = self.blk.mi_col;
            if plane > 0 {
                if self.sx != 0 && (self.blk.mi_col & 1) == 0 {
                    c += 1;
                }
                if self.sy != 0 && (self.blk.mi_row & 1) != 0 {
                    r -= 1;
                }
            }
            if self.is_smooth_at(r, c, plane) {
                return true;
            }
        }
        if al {
            let mut r = self.blk.mi_row;
            let mut c = self.blk.mi_col - 1;
            if plane > 0 {
                if self.sx != 0 && (self.blk.mi_col & 1) != 0 {
                    c -= 1;
                }
                if self.sy != 0 && (self.blk.mi_row & 1) == 0 {
                    r += 1;
                }
            }
            if self.is_smooth_at(r, c, plane) {
                return true;
            }
        }
        false
    }

    fn compute_prediction(&mut self) {
        if !self.blk.is_inter {
            return;
        }
        let sb_mask = if self.seq.use_128x128_superblock {
            31
        } else {
            15
        };
        let sb_mr = self.blk.mi_row & sb_mask;
        let sb_mc = self.blk.mi_col & sb_mask;
        let is_ii = self.blk.ref_frame[1] == INTRA_FRAME;
        let n_planes = if self.blk.has_chroma { 3 } else { 1 };
        let mc = self.fh.mi_cols;
        let mr = self.fh.mi_rows;

        for p in 0..n_planes {
            let psz = get_plane_residual_size(self.blk.mi_size, p, self.sx, self.sy);
            let nw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(psz)]);
            let nh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(psz)]);
            let (sub_x, sub_y) = if p == 0 { (0, 0) } else { (self.sx, self.sy) };
            let base_x = (self.blk.mi_col >> sub_x) * MI_SIZE;
            let base_y = (self.blk.mi_row >> sub_y) * MI_SIZE;
            let mut cand_row = (self.blk.mi_row >> sub_y) << sub_y;
            let mut cand_col = (self.blk.mi_col >> sub_x) << sub_x;

            if is_ii {
                let mode = match self.blk.interintra_mode {
                    II_DC_PRED => DC_PRED,
                    II_V_PRED => V_PRED,
                    II_H_PRED => H_PRED,
                    _ => SMOOTH_PRED,
                };
                let log2_w = MI_SIZE_LOG2 + usize::from(t::MI_WIDTH_LOG2[usize::from(psz)]);
                let log2_h = MI_SIZE_LOG2 + usize::from(t::MI_HEIGHT_LOG2[usize::from(psz)]);
                let sr = (sb_mr >> sub_y) as isize;
                let sc = (sb_mc >> sub_x) as isize;
                let have_ar = self.is_block_decoded(p, sr - 1, sc + nw4 as isize);
                let have_bl = self.is_block_decoded(p, sr + nh4 as isize, sc - 1);
                let filter_type = self.get_filter_type(p);
                let (mut dst, stride) = self.buf.planes.plane_mut(p);
                predict_intra(
                    &mut dst,
                    &IntraPredParams {
                        x: base_x,
                        y: base_y,
                        stride,
                        max_x: ((mc * MI_SIZE) >> sub_x) - 1,
                        max_y: ((mr * MI_SIZE) >> sub_y) - 1,
                        have_left: if p == 0 {
                            self.blk.avail_l
                        } else {
                            self.blk.avail_l_chroma
                        },
                        have_above: if p == 0 {
                            self.blk.avail_u
                        } else {
                            self.blk.avail_u_chroma
                        },
                        have_above_right: have_ar,
                        have_below_left: have_bl,
                        mode,
                        log2_w,
                        log2_h,
                        bit_depth: self.seq.color.bit_depth,
                        angle_delta: 0,
                        enable_intra_edge_filter: self.seq.enable_intra_edge_filter,
                        filter_type,
                        use_filter_intra: false,
                        filter_intra_mode: 0,
                        simd: self.simd,
                    },
                    &mut self.sc.edge,
                );
            }

            let mut pred_w = block_w(self.blk.mi_size) >> sub_x;
            let mut pred_h = block_h(self.blk.mi_size) >> sub_y;
            let r_lim = (nh4 << sub_y).min(mr - cand_row);
            let c_lim = (nw4 << sub_x).min(mc - cand_col);
            let mut some_intra = false;
            'outer: for rr in 0..r_lim {
                for cc in 0..c_lim {
                    if self.buf.inter_mi[(cand_row + rr) * mc + cand_col + cc].ref_frames[0]
                        == INTRA_FRAME
                    {
                        some_intra = true;
                        break 'outer;
                    }
                }
            }
            if some_intra {
                pred_w = nw4 * 4;
                pred_h = nh4 * 4;
                cand_row = self.blk.mi_row;
                cand_col = self.blk.mi_col;
            }

            let Some(scratch) = self.buf.inter_scratch.as_deref_mut() else {
                continue;
            };
            let ictx = InterPredCtx {
                seq: self.seq,
                fh: self.fh,
                refs: self.refs,
                mi: self.buf.mi,
                inter_mi: self.buf.inter_mi,
                mi_row: self.blk.mi_row,
                mi_col: self.blk.mi_col,
                mi_size: self.blk.mi_size,
                avail_u: self.blk.avail_u,
                avail_l: self.blk.avail_l,
                y_mode: self.blk.y_mode,
                motion_mode: self.blk.motion_mode,
                compound_type: self.blk.compound_type,
                use_intrabc: self.blk.use_intrabc,
                is_inter_intra: is_ii,
                interintra_mode: self.blk.interintra_mode,
                wedge_interintra: self.blk.wedge_interintra,
                wedge_index: self.blk.wedge_index,
                wedge_sign: self.blk.wedge_sign,
                mask_type: self.blk.mask_type,
            };
            let (mut y, mut rr) = (0usize, 0usize);
            while y < nh4 * 4 {
                let (mut x, mut cc) = (0usize, 0usize);
                while x < nw4 * 4 {
                    predict_inter(
                        self.buf.planes,
                        &ictx,
                        &InterPredTarget {
                            plane: p,
                            x: base_x + x,
                            y: base_y + y,
                            w: pred_w,
                            h: pred_h,
                            cand_row: cand_row + rr,
                            cand_col: cand_col + cc,
                        },
                        scratch,
                    );
                    x += pred_w;
                    cc += 1;
                }
                y += pred_h;
                rr += 1;
            }
        }
    }

    fn get_tx_size(&self, plane: usize, tx_sz: u8) -> u8 {
        if plane == 0 {
            return tx_sz;
        }
        let psz = get_plane_residual_size(self.blk.mi_size, plane, self.sx, self.sy);
        let uv_tx = t::MAX_TX_SIZE_RECT[usize::from(psz)];
        let tw = t::TX_WIDTH[usize::from(uv_tx)];
        let th = t::TX_HEIGHT[usize::from(uv_tx)];
        if tw == 64 || th == 64 {
            if tw == 16 {
                return TX_16X32;
            }
            if th == 16 {
                return TX_32X16;
            }
            return TX_32X32;
        }
        uv_tx
    }

    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    #[cold]
    #[inline(never)]
    fn residual_fast_fallback(
        &mut self,
        plane: usize,
        (start_x, start_y, w, h): (usize, usize, usize, usize),
        (x4, ly4, x_len, y_len): (usize, usize, usize, usize),
        (tx_sz, tx_type, tx_class, tx_sz_ctx, eob_ms): (u8, u8, usize, usize, usize),
        deferred_dc: Option<u8>,
    ) -> ImgResult<()> {
        if let Some(val) = deferred_dc {
            let (dst, stride) = self.buf.planes.plane_mut(plane);
            if let super::PlaneMut::Eight(buf) = dst {
                super::intra::fill_rect_pow2_u8(buf, start_y * stride + start_x, stride, w, h, val);
            }
        }
        let (nz_cnt, tt) = self.decode_coeffs_body(
            plane,
            (start_x, start_y),
            (x4, ly4, x_len, y_len),
            (tx_sz, tx_type, tx_class, tx_sz_ctx, eob_ms),
        )?;
        if nz_cnt > 0 {
            let seg = usize::from(self.blk.segment_id);
            let (dc_q, ac_q) = self.plane_quant_cached(plane);
            let (mut dst, stride) = self.buf.planes.plane_mut(plane);
            reconstruct(
                &mut dst,
                &self.sc.nz[..nz_cnt],
                &mut self.sc.tx,
                &ReconstructParams {
                    x: start_x,
                    y: start_y,
                    stride,
                    tx_sz,
                    tx_type: tt,
                    bit_depth: 8,
                    lossless: false,
                    dc_q,
                    ac_q,
                    qm_level: self.fh.seg_qm_level[plane][seg],
                    is_chroma: plane > 0,
                    using_qmatrix: false,
                    simd: true,
                },
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    #[inline(never)]
    fn predict_non_dc_444(
        &mut self,
        plane: usize,
        (x4, y4, sr, sc): (usize, usize, usize, usize),
        (lw, lh): (usize, usize),
        (mode, have_left, have_above): (u8, bool, bool),
    ) {
        let w4 = 1usize << (lw - 2);
        let h4 = 1usize << (lh - 2);
        let have_ar = self.is_block_decoded(plane, sr as isize - 1, (sc + w4) as isize);
        let have_bl = self.is_block_decoded(plane, (sr + h4) as isize, sc as isize - 1);
        let edge_filt = self.seq.enable_intra_edge_filter;
        let filter_type = edge_filt && is_directional_mode(mode) && self.get_filter_type(plane);
        let angle_delta = if plane == 0 {
            self.blk.angle_delta_y
        } else {
            self.blk.angle_delta_uv
        };
        let (mut dst, stride) = self.buf.planes.plane_mut(plane);
        predict_intra(
            &mut dst,
            &IntraPredParams {
                x: x4 * MI_SIZE,
                y: y4 * MI_SIZE,
                stride,
                max_x: self.fh.mi_cols * MI_SIZE - 1,
                max_y: self.fh.mi_rows * MI_SIZE - 1,
                have_left,
                have_above,
                have_above_right: have_ar,
                have_below_left: have_bl,
                mode,
                log2_w: lw,
                log2_h: lh,
                bit_depth: 8,
                angle_delta,
                enable_intra_edge_filter: edge_filt,
                filter_type,
                use_filter_intra: false,
                filter_intra_mode: 0,
                simd: true,
            },
            &mut self.sc.edge,
        );
    }

    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    #[inline]
    fn decode_txb_444_nz(
        &mut self,
        plane: usize,
        (x4, y4, ly4, x_len, y_len): (usize, usize, usize, usize, usize),
        tx_sz: u8,
        meta: u64,
        fast_dc: bool,
    ) -> ImgResult<()> {
        let lw = (meta & 0xFF) as usize;
        let lh = ((meta >> 8) & 0xFF) as usize;
        let tx_sz_ctx = ((meta >> 16) & 0xFF) as usize;
        let br_tx_ctx = ((meta >> 24) & 0xFF) as usize;
        let eob_ms = ((meta >> 32) & 0xFF) as usize;
        let dq_shift = ((meta >> 40) & 0xFF) as u8;
        let flags = (meta >> 48) as u8;
        let rect_scale = (flags & 1) != 0;
        let sqr_up_gt32 = (flags & 2) != 0;
        let diag_h16 = (flags & 4) != 0;
        let is_chroma = plane > 0;
        let ptype = usize::from(is_chroma);
        let tx_type = if is_chroma {
            self.compute_tx_type(1, tx_sz, 0, 0)
        } else {
            let tt = self.read_transform_type(x4, y4, tx_sz);
            if sqr_up_gt32 { DCT_DCT } else { tt }
        };
        let tx_class = get_tx_class(tx_type);
        let start_x = x4 * MI_SIZE;
        let start_y = y4 * MI_SIZE;
        let (dc_q, ac_q) = self.plane_quant_cached(plane);
        if tx_class == TX_CLASS_2D && (0..=2048).contains(&dc_q) && (0..=2048).contains(&ac_q) {
            let eob_pt: &mut [u16] = match eob_ms {
                0 => &mut self.cdfs.eob_pt_16[ptype][0],
                1 => &mut self.cdfs.eob_pt_32[ptype][0],
                2 => &mut self.cdfs.eob_pt_64[ptype][0],
                3 => &mut self.cdfs.eob_pt_128[ptype][0],
                4 => &mut self.cdfs.eob_pt_256[ptype][0],
                5 => &mut self.cdfs.eob_pt_512[ptype],
                _ => &mut self.cdfs.eob_pt_1024[ptype],
            };
            let update_cdf = self.sd.cdf_update_enabled();
            let (mut msac, data) = self.sd.export_msac();
            let out = libimg_simd::av1_decode_coeffs_2d(
                &mut msac,
                data,
                libimg_simd::Av1Coeffs2dCdfs {
                    eob_pt,
                    eob_extra: &mut self.cdfs.eob_extra[tx_sz_ctx][ptype],
                    eob_base: &mut self.cdfs.coeff_base_eob[tx_sz_ctx][ptype],
                    base: &mut self.cdfs.coeff_base[tx_sz_ctx][ptype],
                    br: &mut self.cdfs.coeff_br[br_tx_ctx][ptype],
                    dc_sign: &mut self.cdfs.dc_sign[ptype],
                    above_ctx: &self.buf.above_level[plane][x4..x4 + x_len],
                    left_ctx: &self.sc.left_level[plane][ly4..ly4 + y_len],
                },
                libimg_simd::Av1Coeffs2dBufs {
                    levels: &mut self.sc.levels,
                    nz: &mut self.sc.nz32,
                    coeffs16: &mut self.sc.tx.coeffs16,
                },
                scan_2d_for_tx(usize::from(tx_sz)),
                libimg_simd::Av1Coeffs2dParams {
                    dc_q: dc_q as u16,
                    ac_q: ac_q as u16,
                    dq_shift,
                    rect_scale,
                    update_cdf,
                    diag_h16,
                },
            );
            self.sd.import_msac(msac);
            let Some(out) = out else {
                return Err(ImgError::malformed(
                    "AV1 coefficient golomb length exceeds 20",
                    None,
                ));
            };
            fill_ctx_u8(
                &mut self.buf.above_level[plane][x4..x4 + x_len],
                out.ctx_byte,
            );
            fill_ctx_u8(
                &mut self.sc.left_level[plane][ly4..ly4 + y_len],
                out.ctx_byte,
            );
            let (dst, stride) = self.buf.planes.plane_mut(plane);
            if let super::PlaneMut::Eight(buf) = dst {
                let dc_pred = fast_dc.then(|| {
                    super::intra::dc_pred_interior_u8(buf, stride, start_x, start_y, lw, lh)
                });
                super::tx::reconstruct_predeq_u8_packed(
                    &mut buf[start_y * stride + start_x..],
                    stride,
                    &self.sc.nz32[..usize::from(out.ac_cnt)],
                    &mut self.sc.tx,
                    (tx_sz, tx_type, dc_pred),
                    (usize::from(out.max_nz_row), usize::from(out.max_nz_col)),
                );
            }
            return Ok(());
        }
        let deferred_dc = if fast_dc {
            let (dst, stride) = self.buf.planes.plane_mut(plane);
            if let super::PlaneMut::Eight(buf) = dst {
                Some(super::intra::dc_pred_interior_u8(
                    buf, stride, start_x, start_y, lw, lh,
                ))
            } else {
                None
            }
        } else {
            None
        };
        self.residual_fast_fallback(
            plane,
            (start_x, start_y, 1 << lw, 1 << lh),
            (x4, ly4, x_len, y_len),
            (tx_sz, tx_type, tx_class, tx_sz_ctx, eob_ms),
            deferred_dc,
        )
    }

    /// Straight-line fast path for full interior 8×8 (`IS16=false`) or 16×16 (`IS16=true`)
    /// 8-bit lossy 4:4:4 pure-intra blocks in a row-interleaved `[Y | U | V]` plane buffer.
    /// Executes at most 2 `libimg-simd` calls (1 for Y, 1 paired for U+V).
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    #[inline]
    fn residual_sq_444_fast<const IS16: bool>(&mut self) -> ImgResult<()> {
        let log2: u8 = if IS16 { 4 } else { 3 };
        let lw: usize = if IS16 { 4 } else { 3 };
        let w4: usize = if IS16 { 4 } else { 2 };
        let tx_sz: u8 = if IS16 { TX_16X16 } else { TX_8X8 };
        let tx_ctx: usize = if IS16 { 2 } else { 1 };
        let bx4 = self.blk.mi_col;
        let by4 = self.blk.mi_row;
        let sb_mask = if self.seq.use_128x128_superblock {
            31
        } else {
            15
        };
        let sr0 = by4 & sb_mask;
        let sc0 = bx4 & sb_mask;
        let ly0 = by4 - self.sb_row;
        let sx = bx4 * MI_SIZE;
        let sy = by4 * MI_SIZE;
        let pw = self.buf.planes.packed_pw;
        let stride = self.buf.planes.y_stride;
        let off_y = sy * stride + sx;
        let scan = scan_2d_for_tx(usize::from(tx_sz));

        let read_ctx = |sl: &[u8], i: usize| -> u32 {
            if IS16 {
                u32::from_le_bytes([sl[i], sl[i + 1], sl[i + 2], sl[i + 3]])
            } else {
                u32::from(u16::from_le_bytes([sl[i], sl[i + 1]]))
            }
        };
        let write_ctx = |sl: &mut [u8], i: usize, v: u8| {
            if IS16 {
                sl[i..i + 4].copy_from_slice(&[v; 4]);
            } else {
                sl[i..i + 2].copy_from_slice(&[v; 2]);
            }
        };

        // --- Plane 0 (Y) ---
        let y_mode = self.blk.y_mode;
        let y_al = self.blk.avail_l;
        let y_au = self.blk.avail_u;
        let y_fast_dc = y_mode == DC_PRED && y_al && y_au;
        if !y_fast_dc {
            self.predict_non_dc_444(0, (bx4, by4, sr0, sc0), (lw, lw), (y_mode, y_al, y_au));
        }
        let (yq_dc, yq_ac) = self.plane_quant_cached(0);
        if self.sd.read_bin(&mut self.cdfs.txb_skip[tx_ctx][0]) {
            write_ctx(self.buf.above_level[0], bx4, 0);
            write_ctx(&mut self.sc.left_level[0], ly0, 0);
            if y_fast_dc {
                let (dst, st) = self.buf.planes.plane_mut(0);
                if let super::PlaneMut::Eight(buf) = dst {
                    let v = super::intra::dc_pred_interior_u8(buf, st, sx, sy, lw, lw);
                    super::intra::fill_rect_pow2_u8(buf, off_y, st, 1 << lw, 1 << lw, v);
                }
            }
        } else {
            let tt = self.read_transform_type(bx4, by4, tx_sz);
            if tt == DCT_DCT && (0..=2048).contains(&yq_dc) && (0..=2048).contains(&yq_ac) {
                let ay = read_ctx(self.buf.above_level[0], bx4);
                let ly = read_ctx(&self.sc.left_level[0], ly0);
                let eob_pt: &mut [u16] = if IS16 {
                    &mut self.cdfs.eob_pt_256[0][0]
                } else {
                    &mut self.cdfs.eob_pt_64[0][0]
                };
                let (dst, _) = self.buf.planes.plane_mut(0);
                let super::PlaneMut::Eight(buf) = dst else {
                    return Err(ImgError::malformed("expected 8-bit AV1 plane", None));
                };
                let (mut msac, data) = self.sd.export_msac();
                let out = libimg_simd::av1_decode_txb_sq_u8(
                    &mut msac,
                    data,
                    libimg_simd::Av1TxbSqCdfs {
                        txb_skip: &mut self.cdfs.txb_skip[tx_ctx],
                        eob_pt,
                        eob_extra: &mut self.cdfs.eob_extra[tx_ctx][0],
                        eob_base: &mut self.cdfs.coeff_base_eob[tx_ctx][0],
                        base: &mut self.cdfs.coeff_base[tx_ctx][0],
                        br: &mut self.cdfs.coeff_br[tx_ctx][0],
                        dc_sign: &mut self.cdfs.dc_sign[0],
                    },
                    (&mut self.sc.nz32, &mut self.sc.tx.coeffs16),
                    buf,
                    scan,
                    libimg_simd::Av1TxbSqParams {
                        log2,
                        read_skip: false,
                        fast_dc: y_fast_dc,
                        update_cdf: true,
                        dc_q: [yq_dc as u16, 0],
                        ac_q: [yq_ac as u16, 0],
                        above: [ay, 0],
                        left: [ly, 0],
                        stride,
                        off: off_y,
                        pair_off: 0,
                    },
                );
                self.sd.import_msac(msac);
                let Some((cy, _)) = out else {
                    return Err(ImgError::malformed(
                        "AV1 coefficient golomb length exceeds 20",
                        None,
                    ));
                };
                write_ctx(self.buf.above_level[0], bx4, cy);
                write_ctx(&mut self.sc.left_level[0], ly0, cy);
            } else {
                let ddc = if y_fast_dc {
                    let (dst, st) = self.buf.planes.plane_mut(0);
                    if let super::PlaneMut::Eight(buf) = dst {
                        Some(super::intra::dc_pred_interior_u8(buf, st, sx, sy, lw, lw))
                    } else {
                        None
                    }
                } else {
                    None
                };
                self.residual_fast_fallback(
                    0,
                    (sx, sy, 1 << lw, 1 << lw),
                    (bx4, ly0, w4, w4),
                    (
                        tx_sz,
                        tt,
                        get_tx_class(tt),
                        tx_ctx,
                        if IS16 { 4 } else { 2 },
                    ),
                    ddc,
                )?;
            }
        }

        // --- Planes 1 & 2 (U + V paired in one call when DCT_DCT) ---
        let uv_mode = self.blk.uv_mode;
        let uv_al = self.blk.avail_l_chroma;
        let uv_au = self.blk.avail_u_chroma;
        let uv_fast_dc = uv_mode == DC_PRED && uv_al && uv_au;
        let (uq_dc, uq_ac) = self.cached_q[1];
        let (vq_dc, vq_ac) = self.cached_q[2];
        let uv_tt = if uv_mode == DC_PRED {
            DCT_DCT
        } else {
            self.compute_tx_type(1, tx_sz, 0, 0)
        };
        if uv_tt == DCT_DCT
            && (0..=2048).contains(&uq_dc)
            && (0..=2048).contains(&uq_ac)
            && (0..=2048).contains(&vq_dc)
            && (0..=2048).contains(&vq_ac)
        {
            if !uv_fast_dc {
                self.predict_non_dc_444(1, (bx4, by4, sr0, sc0), (lw, lw), (uv_mode, uv_al, uv_au));
                self.predict_non_dc_444(2, (bx4, by4, sr0, sc0), (lw, lw), (uv_mode, uv_al, uv_au));
            }
            let au = read_ctx(self.buf.above_level[1], bx4);
            let lu = read_ctx(&self.sc.left_level[1], ly0);
            let av = read_ctx(self.buf.above_level[2], bx4);
            let lv = read_ctx(&self.sc.left_level[2], ly0);
            let eob_pt: &mut [u16] = if IS16 {
                &mut self.cdfs.eob_pt_256[1][0]
            } else {
                &mut self.cdfs.eob_pt_64[1][0]
            };
            let (dst, _) = self.buf.planes.plane_mut(0);
            let super::PlaneMut::Eight(buf) = dst else {
                return Err(ImgError::malformed("expected 8-bit AV1 plane", None));
            };
            let (mut msac, data) = self.sd.export_msac();
            let out = libimg_simd::av1_decode_txb_sq_u8(
                &mut msac,
                data,
                libimg_simd::Av1TxbSqCdfs {
                    txb_skip: &mut self.cdfs.txb_skip[tx_ctx],
                    eob_pt,
                    eob_extra: &mut self.cdfs.eob_extra[tx_ctx][1],
                    eob_base: &mut self.cdfs.coeff_base_eob[tx_ctx][1],
                    base: &mut self.cdfs.coeff_base[tx_ctx][1],
                    br: &mut self.cdfs.coeff_br[tx_ctx][1],
                    dc_sign: &mut self.cdfs.dc_sign[1],
                },
                (&mut self.sc.nz32, &mut self.sc.tx.coeffs16),
                buf,
                scan,
                libimg_simd::Av1TxbSqParams {
                    log2,
                    read_skip: true,
                    fast_dc: uv_fast_dc,
                    update_cdf: true,
                    dc_q: [uq_dc as u16, vq_dc as u16],
                    ac_q: [uq_ac as u16, vq_ac as u16],
                    above: [au, av],
                    left: [lu, lv],
                    stride,
                    off: off_y + pw,
                    pair_off: pw,
                },
            );
            self.sd.import_msac(msac);
            let Some((cu, cv)) = out else {
                return Err(ImgError::malformed(
                    "AV1 coefficient golomb length exceeds 20",
                    None,
                ));
            };
            write_ctx(self.buf.above_level[1], bx4, cu);
            write_ctx(&mut self.sc.left_level[1], ly0, cu);
            write_ctx(self.buf.above_level[2], bx4, cv);
            write_ctx(&mut self.sc.left_level[2], ly0, cv);
        } else {
            self.transform_block(1, (sx, sy), tx_sz, (0, 0))?;
            self.transform_block(2, (sx, sy), tx_sz, (0, 0))?;
        }

        // Single `block_decoded` update for all 3 planes.
        let mask = (if IS16 { 0xFu64 } else { 0x3u64 }) << (sc0 + 1);
        let b0 = sr0 + 1;
        for bd in &mut self.sc.block_decoded {
            bd[b0] |= mask;
            bd[b0 + 1] |= mask;
            if IS16 {
                bd[b0 + 2] |= mask;
                bd[b0 + 3] |= mask;
            }
        }
        Ok(())
    }

    /// Slim fast path for 8-bit lossy 4:4:4 pure-intra blocks (`<= 64×64`,
    /// no palette, no filter-intra, no CfL, no qmatrix, `mi` already prefilled).
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    fn residual_intra_444_fast(&mut self, tx_y: u8, tx_uv: u8) -> ImgResult<()> {
        // Packed per-tx_sz metadata: lw | lh<<8 | tx_sz_ctx<<16 | br_tx_ctx<<24 |
        // eob_ms<<32 | dq_shift<<40 | flags<<48 (1=rect_scale, 2=sqr_up>32, 4=h<=16).
        static TX_META: [u64; 32] = {
            let mut out = [0u64; 32];
            let mut i = 0usize;
            while i < t::TX_WIDTH_LOG2.len() {
                let lw = t::TX_WIDTH_LOG2[i];
                let lh = t::TX_HEIGHT_LOG2[i];
                let ctx = (t::TX_SIZE_SQR[i] + t::TX_SIZE_SQR_UP[i] + 1) >> 1;
                let br = if ctx < TX_32X32 { ctx } else { TX_32X32 };
                let lwm = if lw < 5 { lw } else { 5 };
                let lhm = if lh < 5 { lh } else { 5 };
                let eob_ms = lwm + lhm - 4;
                let dq = super::tx::tx_dq_shift(i as u8) as u8;
                let mut flags = 0u8;
                if lw.abs_diff(lh) == 1 {
                    flags |= 1;
                }
                if t::TX_SIZE_SQR_UP[i] > TX_32X32 {
                    flags |= 2;
                }
                if lh <= 4 {
                    flags |= 4;
                }
                out[i] = (lw as u64)
                    | ((lh as u64) << 8)
                    | ((ctx as u64) << 16)
                    | ((br as u64) << 24)
                    | ((eob_ms as u64) << 32)
                    | ((dq as u64) << 40)
                    | ((flags as u64) << 48);
                i += 1;
            }
            out
        };
        let msi = usize::from(self.blk.mi_size);
        let nw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[msi]);
        let nh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[msi]);
        let max_x4 = self.fh.mi_cols;
        let max_y4 = self.fh.mi_rows;
        let bx4 = self.blk.mi_col;
        let by4 = self.blk.mi_row;
        let x_vis = nw4.min(max_x4.saturating_sub(bx4));
        let y_vis = nh4.min(max_y4.saturating_sub(by4));
        if x_vis == 0 || y_vis == 0 {
            return Ok(());
        }
        let sb_mask = if self.seq.use_128x128_superblock {
            31
        } else {
            15
        };
        let sr0 = by4 & sb_mask;
        let sc0 = bx4 & sb_mask;
        let ly0 = by4 - self.sb_row;
        let skip = self.blk.skip;
        let n_planes = if self.blk.has_chroma { 3 } else { 1 };

        for plane in 0..n_planes {
            let is_chroma = plane > 0;
            let (tx_sz, mode, avail_l, avail_u) = if is_chroma {
                (
                    tx_uv,
                    self.blk.uv_mode,
                    self.blk.avail_l_chroma,
                    self.blk.avail_u_chroma,
                )
            } else {
                (tx_y, self.blk.y_mode, self.blk.avail_l, self.blk.avail_u)
            };
            let meta = TX_META[usize::from(tx_sz) & 31];
            let lw = (meta & 0xFF) as usize;
            let lh = ((meta >> 8) & 0xFF) as usize;
            let tx_sz_ctx = ((meta >> 16) & 0xFF) as usize;
            let w4 = 1usize << (lw - 2);
            let h4 = 1usize << (lh - 2);
            let is_dc = mode == DC_PRED;
            let is_full_blk = nw4 == w4 && nh4 == h4;

            let mut y = 0usize;
            while y < y_vis {
                let y4 = by4 + y;
                let ly4 = ly0 + y;
                let y_len = h4.min(max_y4 - y4);
                let have_above = avail_u || y > 0;
                let dc_y_ok = is_dc && have_above && y_len == h4;
                let mut x = 0usize;
                while x < x_vis {
                    let x4 = bx4 + x;
                    let x_len = w4.min(max_x4 - x4);
                    let have_left = avail_l || x > 0;
                    let fast_dc = dc_y_ok && have_left && x_len == w4;
                    if !fast_dc {
                        self.predict_non_dc_444(
                            plane,
                            (x4, y4, sr0 + y, sc0 + x),
                            (lw, lh),
                            (mode, have_left, have_above),
                        );
                    }
                    let need_dc_fill = if skip {
                        fast_dc
                    } else {
                        let az_ctx = if !is_chroma {
                            if is_full_blk {
                                0
                            } else {
                                const AZ_LUT: [u8; 9] = [1, 2, 3, 2, 4, 5, 3, 5, 6];
                                let top = or_ctx_u8(&self.buf.above_level[0][x4..x4 + x_len]) & 63;
                                let left = or_ctx_u8(&self.sc.left_level[0][ly4..ly4 + y_len]) & 63;
                                let tc = usize::from(top != 0) + usize::from(top > 3);
                                let lc = usize::from(left != 0) + usize::from(left > 3);
                                usize::from(AZ_LUT[tc * 3 + lc])
                            }
                        } else {
                            let above = or_ctx_u8(&self.buf.above_level[plane][x4..x4 + x_len]);
                            let left = or_ctx_u8(&self.sc.left_level[plane][ly4..ly4 + y_len]);
                            7 + usize::from(above != 0)
                                + usize::from(left != 0)
                                + if nw4 * nh4 > w4 * h4 { 3 } else { 0 }
                        };
                        if self.sd.read_bin(&mut self.cdfs.txb_skip[tx_sz_ctx][az_ctx]) {
                            fill_ctx_u8(&mut self.buf.above_level[plane][x4..x4 + x_len], 0);
                            fill_ctx_u8(&mut self.sc.left_level[plane][ly4..ly4 + y_len], 0);
                            fast_dc
                        } else {
                            self.decode_txb_444_nz(
                                plane,
                                (x4, y4, ly4, x_len, y_len),
                                tx_sz,
                                meta,
                                fast_dc,
                            )?;
                            false
                        }
                    };
                    if need_dc_fill {
                        let sx = x4 * MI_SIZE;
                        let sy = y4 * MI_SIZE;
                        let (dst, stride) = self.buf.planes.plane_mut(plane);
                        if let super::PlaneMut::Eight(buf) = dst {
                            let val =
                                super::intra::dc_pred_interior_u8(buf, stride, sx, sy, lw, lh);
                            super::intra::fill_rect_pow2_u8(
                                buf,
                                sy * stride + sx,
                                stride,
                                1 << lw,
                                1 << lh,
                                val,
                            );
                        }
                    }
                    if !is_dc {
                        let mask = ((1u64 << w4) - 1) << (sc0 + x + 1);
                        let bd = &mut self.sc.block_decoded[plane];
                        let b0 = sr0 + y + 1;
                        match h4 {
                            1 => bd[b0] |= mask,
                            2 => {
                                bd[b0] |= mask;
                                bd[b0 + 1] |= mask;
                            }
                            4 => {
                                bd[b0] |= mask;
                                bd[b0 + 1] |= mask;
                                bd[b0 + 2] |= mask;
                                bd[b0 + 3] |= mask;
                            }
                            _ => {
                                for slot in &mut bd[b0..b0 + h4] {
                                    *slot |= mask;
                                }
                            }
                        }
                    }
                    x += w4;
                }
                y += h4;
            }
            if is_dc {
                let x_span = (x_vis + w4 - 1) & !(w4 - 1);
                let y_span = (y_vis + h4 - 1) & !(h4 - 1);
                let mask = ((1u64 << x_span) - 1) << (sc0 + 1);
                let bd = &mut self.sc.block_decoded[plane];
                let b0 = sr0 + 1;
                match y_span {
                    1 => bd[b0] |= mask,
                    2 => {
                        bd[b0] |= mask;
                        bd[b0 + 1] |= mask;
                    }
                    4 => {
                        bd[b0] |= mask;
                        bd[b0 + 1] |= mask;
                        bd[b0 + 2] |= mask;
                        bd[b0 + 3] |= mask;
                    }
                    _ => {
                        for slot in &mut bd[b0..b0 + y_span] {
                            *slot |= mask;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn residual(&mut self) -> ImgResult<()> {
        let ms = self.blk.mi_size;
        let w_chunks = 1.max(block_w(ms) >> 6);
        let h_chunks = 1.max(block_h(ms) >> 6);
        let chunk_sz = if w_chunks > 1 || h_chunks > 1 {
            BLOCK_64X64
        } else {
            ms
        };
        let n_planes = if self.blk.has_chroma { 3 } else { 1 };
        for cy in 0..h_chunks {
            for cx in 0..w_chunks {
                let mr_c = self.blk.mi_row + (cy << 4);
                let mc_c = self.blk.mi_col + (cx << 4);
                for p in 0..n_planes {
                    let tx_sz = if self.blk.lossless {
                        TX_4X4
                    } else {
                        self.get_tx_size(p, self.blk.tx_size)
                    };
                    let step_x = usize::from(t::TX_WIDTH[usize::from(tx_sz)]) >> 2;
                    let step_y = usize::from(t::TX_HEIGHT[usize::from(tx_sz)]) >> 2;
                    let psz = get_plane_residual_size(chunk_sz, p, self.sx, self.sy);
                    let nw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(psz)]);
                    let nh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(psz)]);
                    let (sub_x, sub_y) = if p == 0 { (0, 0) } else { (self.sx, self.sy) };
                    if self.blk.is_inter && !self.blk.lossless && p == 0 {
                        self.transform_tree(mc_c * MI_SIZE, mr_c * MI_SIZE, nw4 * 4, nh4 * 4)?;
                    } else {
                        let bx = (self.blk.mi_col >> sub_x) * MI_SIZE;
                        let by = (self.blk.mi_row >> sub_y) * MI_SIZE;
                        let ox = (cx << 4) >> sub_x;
                        let oy = (cy << 4) >> sub_y;
                        let mut y = 0;
                        while y < nh4 {
                            let mut x = 0;
                            while x < nw4 {
                                self.transform_block(p, (bx, by), tx_sz, (x + ox, y + oy))?;
                                x += step_x;
                            }
                            y += step_y;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn transform_tree(&mut self, sx: usize, sy: usize, w: usize, h: usize) -> ImgResult<()> {
        if sx >= self.fh.mi_cols * MI_SIZE || sy >= self.fh.mi_rows * MI_SIZE {
            return Ok(());
        }
        let luma_tx = self.buf.mi[(sy >> 2) * self.fh.mi_cols + (sx >> 2)].inter_tx;
        let lw = usize::from(t::TX_WIDTH[usize::from(luma_tx)]);
        let lh = usize::from(t::TX_HEIGHT[usize::from(luma_tx)]);
        if w <= lw && h <= lh {
            let tx_sz = find_tx_size(w, h);
            self.transform_block(0, (sx, sy), tx_sz, (0, 0))
        } else if w > h {
            self.transform_tree(sx, sy, w / 2, h)?;
            self.transform_tree(sx + w / 2, sy, w / 2, h)
        } else if w < h {
            self.transform_tree(sx, sy, w, h / 2)?;
            self.transform_tree(sx, sy + h / 2, w, h / 2)
        } else {
            self.transform_tree(sx, sy, w / 2, h / 2)?;
            self.transform_tree(sx + w / 2, sy, w / 2, h / 2)?;
            self.transform_tree(sx, sy + h / 2, w / 2, h / 2)?;
            self.transform_tree(sx + w / 2, sy + h / 2, w / 2, h / 2)
        }
    }

    fn transform_block(
        &mut self,
        plane: usize,
        base: (usize, usize),
        tx_sz: u8,
        rel4: (usize, usize),
    ) -> ImgResult<()> {
        let (x, y) = rel4;
        let start_x = base.0 + 4 * x;
        let start_y = base.1 + 4 * y;
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.sx, self.sy)
        };
        let max_x = (self.fh.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.fh.mi_rows * MI_SIZE) >> sub_y;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        let row = (start_y << sub_y) >> MI_SIZE_LOG2;
        let col = (start_x << sub_x) >> MI_SIZE_LOG2;
        let sb_mask = if self.seq.use_128x128_superblock {
            31
        } else {
            15
        };
        let sr = (row & sb_mask) >> sub_y;
        let sc = (col & sb_mask) >> sub_x;
        let step_x = usize::from(t::TX_WIDTH[usize::from(tx_sz)]) >> MI_SIZE_LOG2;
        let step_y = usize::from(t::TX_HEIGHT[usize::from(tx_sz)]) >> MI_SIZE_LOG2;

        #[cfg(not(target_arch = "wasm32"))]
        let mut deferred_dc: Option<u8> = None;
        #[cfg(target_arch = "wasm32")]
        let deferred_dc: Option<u8> = None;
        if !self.blk.is_inter {
            if (plane == 0 && self.blk.palette_size_y != 0)
                || (plane != 0 && self.blk.palette_size_uv != 0)
            {
                let (pal, map, map_stride) = match plane {
                    0 => (
                        &self.blk.palette_y,
                        &self.sc.color_map_y,
                        self.blk.pal_stride_y,
                    ),
                    1 => (
                        &self.blk.palette_u,
                        &self.sc.color_map_uv,
                        self.blk.pal_stride_uv,
                    ),
                    _ => (
                        &self.blk.palette_v,
                        &self.sc.color_map_uv,
                        self.blk.pal_stride_uv,
                    ),
                };
                let (mut dst, stride) = self.buf.planes.plane_mut(plane);
                predict_palette(
                    &mut dst,
                    &PalettePredParams {
                        start_x,
                        start_y,
                        stride,
                        rel_x4: x,
                        rel_y4: y,
                        tx_sz,
                        palette: pal,
                        map,
                        map_stride,
                    },
                );
            } else {
                let is_cfl = plane > 0 && self.blk.uv_mode == UV_CFL_PRED;
                let mode = if plane == 0 {
                    self.blk.y_mode
                } else if is_cfl {
                    DC_PRED
                } else {
                    self.blk.uv_mode
                };
                let have_left = (if plane == 0 {
                    self.blk.avail_l
                } else {
                    self.blk.avail_l_chroma
                }) || x > 0;
                let have_above = (if plane == 0 {
                    self.blk.avail_u
                } else {
                    self.blk.avail_u_chroma
                }) || y > 0;
                #[cfg(not(target_arch = "wasm32"))]
                let fast_dc = mode == DC_PRED
                    && !is_cfl
                    && !(plane == 0 && self.blk.use_filter_intra)
                    && have_left
                    && have_above
                    && start_x + step_x * 4 <= max_x
                    && start_y + step_y * 4 <= max_y
                    && self.seq.color.bit_depth == 8;
                #[cfg(target_arch = "wasm32")]
                let fast_dc = false;
                if fast_dc {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let txi = usize::from(tx_sz);
                        let lw = usize::from(t::TX_WIDTH_LOG2[txi]);
                        let lh = usize::from(t::TX_HEIGHT_LOG2[txi]);
                        let (dst, stride) = self.buf.planes.plane_mut(plane);
                        if let super::PlaneMut::Eight(buf) = dst {
                            let val = super::intra::dc_pred_interior_u8(
                                buf, stride, start_x, start_y, lw, lh,
                            );
                            #[cfg(feature = "simd")]
                            let defer = self.simd && !self.blk.skip;
                            #[cfg(not(feature = "simd"))]
                            let defer = false;
                            if defer {
                                deferred_dc = Some(val);
                            } else {
                                super::intra::fill_rect_pow2_u8(
                                    buf,
                                    start_y * stride + start_x,
                                    stride,
                                    1 << lw,
                                    1 << lh,
                                    val,
                                );
                            }
                        }
                    }
                } else {
                    let have_ar =
                        self.is_block_decoded(plane, sr as isize - 1, (sc + step_x) as isize);
                    let have_bl =
                        self.is_block_decoded(plane, (sr + step_y) as isize, sc as isize - 1);
                    let filter_type = self.seq.enable_intra_edge_filter
                        && is_directional_mode(mode)
                        && self.get_filter_type(plane);
                    let (mut dst, stride) = self.buf.planes.plane_mut(plane);
                    predict_intra(
                        &mut dst,
                        &IntraPredParams {
                            x: start_x,
                            y: start_y,
                            stride,
                            max_x: max_x - 1,
                            max_y: max_y - 1,
                            have_left,
                            have_above,
                            have_above_right: have_ar,
                            have_below_left: have_bl,
                            mode,
                            log2_w: usize::from(t::TX_WIDTH_LOG2[usize::from(tx_sz)]),
                            log2_h: usize::from(t::TX_HEIGHT_LOG2[usize::from(tx_sz)]),
                            bit_depth: self.seq.color.bit_depth,
                            angle_delta: if plane == 0 {
                                self.blk.angle_delta_y
                            } else {
                                self.blk.angle_delta_uv
                            },
                            enable_intra_edge_filter: self.seq.enable_intra_edge_filter,
                            filter_type,
                            use_filter_intra: plane == 0 && self.blk.use_filter_intra,
                            filter_intra_mode: self.blk.filter_intra_mode,
                            simd: self.simd,
                        },
                        &mut self.sc.edge,
                    );
                }
                if is_cfl {
                    let alpha = if plane == 1 {
                        self.blk.cfl_alpha_u
                    } else {
                        self.blk.cfl_alpha_v
                    };
                    let y_stride = self.buf.planes.y_stride;
                    let uv_stride = self.buf.planes.uv_stride;
                    predict_chroma_from_luma(
                        self.buf.planes,
                        plane,
                        &CflParams {
                            start_x,
                            start_y,
                            y_stride,
                            uv_stride,
                            sub_x,
                            sub_y,
                            max_luma_w: self.blk.max_luma_w,
                            max_luma_h: self.blk.max_luma_h,
                            tx_sz,
                            alpha,
                            bit_depth: self.seq.color.bit_depth,
                        },
                    );
                }
            }
            if plane == 0 {
                self.blk.max_luma_w = start_x + step_x * 4;
                self.blk.max_luma_h = start_y + step_y * 4;
            }
        }

        if !self.blk.skip {
            let (nz_cnt, tx_type) =
                self.decode_coeffs(plane, start_x, start_y, tx_sz, deferred_dc)?;
            if nz_cnt > 0 {
                let seg = usize::from(self.blk.segment_id);
                let (dc_q, ac_q) = self.plane_quant_cached(plane);
                let (mut dst, stride) = self.buf.planes.plane_mut(plane);
                reconstruct(
                    &mut dst,
                    &self.sc.nz[..nz_cnt],
                    &mut self.sc.tx,
                    &ReconstructParams {
                        x: start_x,
                        y: start_y,
                        stride,
                        tx_sz,
                        tx_type,
                        bit_depth: self.seq.color.bit_depth,
                        lossless: self.blk.lossless,
                        dc_q,
                        ac_q,
                        qm_level: self.fh.seg_qm_level[plane][seg],
                        is_chroma: plane > 0,
                        using_qmatrix: self.fh.using_qmatrix,
                        simd: self.simd,
                    },
                );
            }
        }

        let mask = ((1u64 << step_x) - 1) << (sc + 1);
        let bd = &mut self.sc.block_decoded[plane];
        let b0 = sr + 1;
        match step_y {
            1 => bd[b0] |= mask,
            2 => {
                bd[b0] |= mask;
                bd[b0 + 1] |= mask;
            }
            4 => {
                bd[b0] |= mask;
                bd[b0 + 1] |= mask;
                bd[b0 + 2] |= mask;
                bd[b0 + 3] |= mask;
            }
            _ => {
                for slot in &mut bd[b0..b0 + step_y] {
                    *slot |= mask;
                }
            }
        }
        let mi_prefilled = self.pure_intra && !self.blk.is_inter;
        if plane == 0 {
            if !mi_prefilled {
                let mc = self.fh.mi_cols;
                let r_end = (row + step_y).min(self.fh.mi_rows);
                let c_end = (col + step_x).min(mc);
                for rr in row..r_end {
                    for m in &mut self.buf.mi[rr * mc + col..rr * mc + c_end] {
                        m.lf_tx_y = tx_sz;
                    }
                }
            }
        } else if plane == 1 {
            if sub_x == 0 && sub_y == 0 {
                if !mi_prefilled {
                    let mc = self.fh.mi_cols;
                    let r_end = (row + step_y).min(self.fh.mi_rows);
                    let c_end = (col + step_x).min(mc);
                    for rr in row..r_end {
                        for m in &mut self.buf.mi[rr * mc + col..rr * mc + c_end] {
                            m.lf_tx_uv = tx_sz;
                        }
                    }
                }
            } else {
                let mc = self.fh.mi_cols;
                let mr = self.fh.mi_rows;
                for i in 0..step_y {
                    let rr = ((row >> sub_y) + i) << sub_y;
                    if rr < mr {
                        for j in 0..step_x {
                            let cc = ((col >> sub_x) + j) << sub_x;
                            if cc < mc {
                                self.buf.mi[rr * mc + cc].lf_tx_uv = tx_sz;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn get_tx_set(&self, tx_sz: u8) -> usize {
        let sqr = t::TX_SIZE_SQR[usize::from(tx_sz)];
        let sqr_up = t::TX_SIZE_SQR_UP[usize::from(tx_sz)];
        if sqr_up > TX_32X32 {
            return TX_SET_DCTONLY;
        }
        if self.blk.is_inter {
            if self.fh.reduced_tx_set || sqr_up == TX_32X32 {
                TX_SET_INTER_3
            } else if sqr == TX_16X16 {
                TX_SET_INTER_2
            } else {
                TX_SET_INTER_1
            }
        } else if sqr_up == TX_32X32 {
            TX_SET_DCTONLY
        } else if self.fh.reduced_tx_set || sqr == TX_16X16 {
            TX_SET_INTRA_2
        } else {
            TX_SET_INTRA_1
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn plane_quant_cached(&mut self, plane: usize) -> (i32, i32) {
        let seg = usize::from(self.blk.segment_id);
        let key = (self.current_q_index << 4) | (seg as i32);
        if key != self.cached_q_key {
            let bd = self.seq.color.bit_depth;
            self.cached_q = [
                get_plane_quant(self.fh, bd, 0, seg, self.current_q_index),
                get_plane_quant(self.fh, bd, 1, seg, self.current_q_index),
                get_plane_quant(self.fh, bd, 2, seg, self.current_q_index),
            ];
            self.cached_q_key = key;
        }
        self.cached_q[plane]
    }

    fn read_transform_type(&mut self, x4: usize, y4: usize, tx_sz: u8) -> u8 {
        let set = self.get_tx_set(tx_sz);
        let qi = if self.fh.segmentation_enabled {
            self.fh
                .get_qindex(true, usize::from(self.blk.segment_id), self.current_q_index)
        } else {
            usize::from(self.fh.base_q_idx)
        };
        let tx_type = if set > 0 && qi > 0 {
            let sqr = usize::from(t::TX_SIZE_SQR[usize::from(tx_sz)]);
            if self.blk.is_inter {
                match set {
                    TX_SET_INTER_1 => {
                        let s = self.sd.read_symbol(&mut self.cdfs.inter_tx_type_set1[sqr]);
                        t::TX_TYPE_INTER_INV_SET1[s]
                    }
                    TX_SET_INTER_2 => {
                        let s = self.sd.read_symbol(&mut self.cdfs.inter_tx_type_set2);
                        t::TX_TYPE_INTER_INV_SET2[s]
                    }
                    _ => {
                        let s = self.sd.read_symbol(&mut self.cdfs.inter_tx_type_set3[sqr]);
                        t::TX_TYPE_INTER_INV_SET3[s]
                    }
                }
            } else {
                let dir = if self.blk.use_filter_intra {
                    usize::from(
                        t::FILTER_INTRA_MODE_TO_INTRA_DIR[usize::from(self.blk.filter_intra_mode)],
                    )
                } else {
                    usize::from(self.blk.y_mode)
                };
                if set == TX_SET_INTRA_1 {
                    let s = self
                        .sd
                        .read_symbol(&mut self.cdfs.intra_tx_type_set1[sqr][dir]);
                    t::TX_TYPE_INTRA_INV_SET1[s]
                } else {
                    let s = self
                        .sd
                        .read_symbol(&mut self.cdfs.intra_tx_type_set2[sqr][dir]);
                    t::TX_TYPE_INTRA_INV_SET2[s]
                }
            }
        } else {
            DCT_DCT
        };
        // `sc.tx_types` is only read back by inter chroma `compute_tx_type` within this block.
        if self.blk.is_inter {
            let w4 = usize::from(t::TX_WIDTH[usize::from(tx_sz)]) >> 2;
            let h4 = usize::from(t::TX_HEIGHT[usize::from(tx_sz)]) >> 2;
            let x0 = x4 & 31;
            for j in 0..h4 {
                let row = &mut self.sc.tx_types[(y4 + j) & 31];
                if x0 + w4 <= 32 {
                    fill_ctx_u8(&mut row[x0..x0 + w4], tx_type);
                } else {
                    for i in 0..w4 {
                        row[(x4 + i) & 31] = tx_type;
                    }
                }
            }
        }
        tx_type
    }

    fn compute_tx_type(&self, plane: usize, tx_sz: u8, bx4: usize, by4: usize) -> u8 {
        if self.blk.lossless || t::TX_SIZE_SQR_UP[usize::from(tx_sz)] > TX_32X32 {
            return DCT_DCT;
        }
        if plane == 0 {
            return self.sc.tx_types[by4 & 31][bx4 & 31];
        }
        let set = self.get_tx_set(tx_sz);
        if self.blk.is_inter {
            let x4 = self.blk.mi_col.max(bx4 << self.sx);
            let y4 = self.blk.mi_row.max(by4 << self.sy);
            let tt = self.sc.tx_types[y4 & 31][x4 & 31];
            if t::TX_TYPE_IN_SET_INTER[set][usize::from(tt)] != 0 {
                tt
            } else {
                DCT_DCT
            }
        } else {
            let tt = t::MODE_TO_TXFM[usize::from(self.blk.uv_mode)];
            if t::TX_TYPE_IN_SET_INTRA[set][usize::from(tt)] != 0 {
                tt
            } else {
                DCT_DCT
            }
        }
    }

    fn decode_coeffs(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: u8,
        deferred_dc: Option<u8>,
    ) -> ImgResult<(usize, u8)> {
        let txi = usize::from(tx_sz);
        let x4 = start_x >> 2;
        let y4 = start_y >> 2;
        let w = usize::from(t::TX_WIDTH[txi]);
        let h = usize::from(t::TX_HEIGHT[txi]);
        let w4 = w >> 2;
        let h4 = h >> 2;
        let (sub_x, sub_y) = if plane == 0 {
            (0, 0)
        } else {
            (self.sx, self.sy)
        };
        let max_x4 = self.fh.mi_cols >> sub_x;
        let max_y4 = self.fh.mi_rows >> sub_y;
        let ly4 = y4 - (self.sb_row >> sub_y);
        let x_len = w4.min(max_x4 - x4);
        let y_len = h4.min(max_y4 - y4);
        let tx_sz_ctx = usize::from(t::TX_SIZE_SQR[txi] + t::TX_SIZE_SQR_UP[txi] + 1) >> 1;
        #[cfg(feature = "simd")]
        let ptype = usize::from(plane > 0);

        // all_zero context (§8.3.2).
        let psz = get_plane_residual_size(self.blk.mi_size, plane, self.sx, self.sy);
        let (bw, bh) = (block_w(psz), block_h(psz));
        let az_ctx = if plane == 0 {
            if bw == w && bh == h {
                0
            } else {
                const AZ_LUT: [u8; 9] = [1, 2, 3, 2, 4, 5, 3, 5, 6];
                // `max(v) > 3` iff `OR(v) > 3` since `3 == 0b11`.
                let top = or_ctx_u8(&self.buf.above_level[0][x4..x4 + x_len]) & 63;
                let left = or_ctx_u8(&self.sc.left_level[0][ly4..ly4 + y_len]) & 63;
                let tc = usize::from(top != 0) + usize::from(top > 3);
                let lc = usize::from(left != 0) + usize::from(left > 3);
                usize::from(AZ_LUT[tc * 3 + lc])
            }
        } else {
            let above = or_ctx_u8(&self.buf.above_level[plane][x4..x4 + x_len]);
            let left = or_ctx_u8(&self.sc.left_level[plane][ly4..ly4 + y_len]);
            7 + usize::from(above != 0)
                + usize::from(left != 0)
                + if bw * bh > w * h { 3 } else { 0 }
        };

        if self.sd.read_bin(&mut self.cdfs.txb_skip[tx_sz_ctx][az_ctx]) {
            if plane == 0 && self.blk.is_inter {
                let x0 = x4 & 31;
                for j in 0..h4 {
                    let row = &mut self.sc.tx_types[(y4 + j) & 31];
                    if x0 + w4 <= 32 {
                        fill_ctx_u8(&mut row[x0..x0 + w4], DCT_DCT);
                    } else {
                        for i in 0..w4 {
                            row[(x4 + i) & 31] = DCT_DCT;
                        }
                    }
                }
            }
            fill_ctx_u8(&mut self.buf.above_level[plane][x4..x4 + x_len], 0);
            fill_ctx_u8(&mut self.sc.left_level[plane][ly4..ly4 + y_len], 0);
            if let Some(val) = deferred_dc {
                let (dst, stride) = self.buf.planes.plane_mut(plane);
                if let super::PlaneMut::Eight(buf) = dst {
                    super::intra::fill_rect_pow2_u8(
                        buf,
                        start_y * stride + start_x,
                        stride,
                        w,
                        h,
                        val,
                    );
                }
            }
            return Ok((0, DCT_DCT));
        }

        let tx_type = if plane == 0 {
            let tt = self.read_transform_type(x4, y4, tx_sz);
            if self.blk.lossless || t::TX_SIZE_SQR_UP[txi] > TX_32X32 {
                DCT_DCT
            } else {
                tt
            }
        } else {
            self.compute_tx_type(plane, tx_sz, x4, y4)
        };
        let tx_class = get_tx_class(tx_type);
        let eob_ms = usize::from(t::TX_WIDTH_LOG2[txi].min(5) + t::TX_HEIGHT_LOG2[txi].min(5)) - 4;
        #[cfg(feature = "simd")]
        if tx_class == TX_CLASS_2D
            && self.simd
            && self.seq.color.bit_depth == 8
            && !self.blk.lossless
            && !self.fh.using_qmatrix
        {
            let (dc_q, ac_q) = self.plane_quant_cached(plane);
            if (0..=2048).contains(&dc_q) && (0..=2048).contains(&ac_q) {
                let br_tx_ctx = tx_sz_ctx.min(usize::from(TX_32X32));
                let eob_pt: &mut [u16] = match eob_ms {
                    0 => &mut self.cdfs.eob_pt_16[ptype][0],
                    1 => &mut self.cdfs.eob_pt_32[ptype][0],
                    2 => &mut self.cdfs.eob_pt_64[ptype][0],
                    3 => &mut self.cdfs.eob_pt_128[ptype][0],
                    4 => &mut self.cdfs.eob_pt_256[ptype][0],
                    5 => &mut self.cdfs.eob_pt_512[ptype],
                    _ => &mut self.cdfs.eob_pt_1024[ptype],
                };
                let (mut msac, data) = self.sd.export_msac();
                let out = libimg_simd::av1_decode_coeffs_2d(
                    &mut msac,
                    data,
                    libimg_simd::Av1Coeffs2dCdfs {
                        eob_pt,
                        eob_extra: &mut self.cdfs.eob_extra[tx_sz_ctx][ptype],
                        eob_base: &mut self.cdfs.coeff_base_eob[tx_sz_ctx][ptype],
                        base: &mut self.cdfs.coeff_base[tx_sz_ctx][ptype],
                        br: &mut self.cdfs.coeff_br[br_tx_ctx][ptype],
                        dc_sign: &mut self.cdfs.dc_sign[ptype],
                        above_ctx: &self.buf.above_level[plane][x4..x4 + x_len],
                        left_ctx: &self.sc.left_level[plane][ly4..ly4 + y_len],
                    },
                    libimg_simd::Av1Coeffs2dBufs {
                        levels: &mut self.sc.levels,
                        nz: &mut self.sc.nz32,
                        coeffs16: &mut self.sc.tx.coeffs16,
                    },
                    scan_2d_for_tx(txi),
                    libimg_simd::Av1Coeffs2dParams {
                        dc_q: dc_q as u16,
                        ac_q: ac_q as u16,
                        dq_shift: super::tx::tx_dq_shift(tx_sz) as u8,
                        rect_scale: t::TX_WIDTH_LOG2[txi].abs_diff(t::TX_HEIGHT_LOG2[txi]) == 1,
                        update_cdf: self.sd.cdf_update_enabled(),
                        diag_h16: h <= 16,
                    },
                );
                self.sd.import_msac(msac);
                let Some(out) = out else {
                    return Err(ImgError::malformed(
                        "AV1 coefficient golomb length exceeds 20",
                        None,
                    ));
                };
                fill_ctx_u8(
                    &mut self.buf.above_level[plane][x4..x4 + x_len],
                    out.ctx_byte,
                );
                fill_ctx_u8(
                    &mut self.sc.left_level[plane][ly4..ly4 + y_len],
                    out.ctx_byte,
                );
                let (dst, stride) = self.buf.planes.plane_mut(plane);
                if let super::PlaneMut::Eight(buf) = dst {
                    super::tx::reconstruct_predeq_u8_packed(
                        &mut buf[start_y * stride + start_x..],
                        stride,
                        &self.sc.nz32[..usize::from(out.ac_cnt)],
                        &mut self.sc.tx,
                        (tx_sz, tx_type, deferred_dc),
                        (usize::from(out.max_nz_row), usize::from(out.max_nz_col)),
                    );
                }
                return Ok((0, tx_type));
            }
        }
        if let Some(val) = deferred_dc {
            let (dst, stride) = self.buf.planes.plane_mut(plane);
            if let super::PlaneMut::Eight(buf) = dst {
                super::intra::fill_rect_pow2_u8(buf, start_y * stride + start_x, stride, w, h, val);
            }
        }
        self.decode_coeffs_body(
            plane,
            (start_x, start_y),
            (x4, ly4, x_len, y_len),
            (tx_sz, tx_type, tx_class, tx_sz_ctx, eob_ms),
        )
    }

    #[cfg_attr(all(feature = "simd", not(target_arch = "wasm32")), inline(never))]
    fn decode_coeffs_body(
        &mut self,
        plane: usize,
        (start_x, start_y): (usize, usize),
        (x4, ly4, x_len, y_len): (usize, usize, usize, usize),
        (tx_sz, tx_type, tx_class, tx_sz_ctx, eob_ms): (u8, u8, usize, usize, usize),
    ) -> ImgResult<(usize, u8)> {
        #[cfg(not(feature = "simd"))]
        let _ = (start_x, start_y);
        let txi = usize::from(tx_sz);
        let ptype = usize::from(plane > 0);
        let scan = get_scan(tx_sz, tx_type);
        let eob_ctx = usize::from(tx_class != TX_CLASS_2D);
        let eob_cdf: &mut [u16] = match eob_ms {
            0 => &mut self.cdfs.eob_pt_16[ptype][eob_ctx],
            1 => &mut self.cdfs.eob_pt_32[ptype][eob_ctx],
            2 => &mut self.cdfs.eob_pt_64[ptype][eob_ctx],
            3 => &mut self.cdfs.eob_pt_128[ptype][eob_ctx],
            4 => &mut self.cdfs.eob_pt_256[ptype][eob_ctx],
            5 => &mut self.cdfs.eob_pt_512[ptype],
            _ => &mut self.cdfs.eob_pt_1024[ptype],
        };
        let eob_pt = 1 + self.sd.read_symbol(eob_cdf);
        let mut eob = if eob_pt < 2 {
            eob_pt
        } else {
            (1usize << (eob_pt - 2)) + 1
        };
        if eob_pt >= 3 {
            let sh0 = eob_pt - 3;
            let b0 = self
                .sd
                .read_bin(&mut self.cdfs.eob_extra[tx_sz_ctx][ptype][sh0]);
            eob += usize::from(b0) << sh0;
            if sh0 > 0 {
                eob += self.sd.read_literal(sh0 as u32) as usize;
            }
        }

        let adj = usize::from(t::ADJUSTED_TX_SIZE[txi]);
        let bwl = usize::from(t::TX_WIDTH_LOG2[adj]);
        let adj_w_mask = (1usize << bwl) - 1;
        let adj_h = usize::from(t::TX_HEIGHT[adj]);
        let area = adj_h << bwl;
        let br_tx_ctx = tx_sz_ctx.min(usize::from(TX_32X32));
        #[cfg(feature = "simd")]
        let fast_q = if self.simd
            && self.seq.color.bit_depth == 8
            && !self.blk.lossless
            && !self.fh.using_qmatrix
        {
            Some(self.plane_quant_cached(plane))
        } else {
            None
        };
        let levels = &mut self.sc.levels;
        let nz = &mut self.sc.nz;
        let base_cdfs = &mut self.cdfs.coeff_base[tx_sz_ctx][ptype];
        let br_cdfs = &mut self.cdfs.coeff_br[br_tx_ctx][ptype];
        let sd = &mut self.sd;
        let mut nz_cnt;

        // Decode `c == eob - 1` (always non-zero, all neighbors are still zero).
        {
            let c = eob - 1;
            let pos = usize::from(scan[c]);
            let row = (pos >> bwl) & 31;
            let col = (pos & adj_w_mask) & 31;
            let ctx = if c == 0 {
                0
            } else if c <= area / 8 {
                1
            } else if c <= area / 4 {
                2
            } else {
                3
            };
            let mut level =
                sd.read_symbol_3(&mut self.cdfs.coeff_base_eob[tx_sz_ctx][ptype][ctx]) as i32 + 1;
            if level > NUM_BASE_LEVELS {
                let br_ctx = if pos == 0 {
                    0
                } else if tx_class == TX_CLASS_2D {
                    if row < 2 && col < 2 { 7 } else { 14 }
                } else if tx_class == TX_CLASS_HORIZ {
                    if col == 0 { 7 } else { 14 }
                } else if row == 0 {
                    7
                } else {
                    14
                };
                level += read_coeff_br(sd, &mut br_cdfs[br_ctx]);
            }
            if eob > 1 {
                levels[(row << 6) | col] = ((level as u8) << 4) | (level.min(3) as u8);
            }
            nz[0] = (pos as u16, level);
            nz_cnt = 1;
        }

        if eob > 1 {
            if tx_class == TX_CLASS_2D {
                let packed_pre = &scan_2d_for_tx(txi)[..eob - 1];
                nz_cnt = if sd.cdf_update_enabled() {
                    decode_coeffs_2d_rest::<true>(sd, base_cdfs, br_cdfs, levels, nz, packed_pre)
                } else {
                    decode_coeffs_2d_rest::<false>(sd, base_cdfs, br_cdfs, levels, nz, packed_pre)
                };
            } else {
                nz_cnt = decode_coeffs_1d_rest(
                    sd,
                    base_cdfs,
                    br_cdfs,
                    levels,
                    nz,
                    &scan[..eob - 1],
                    (bwl, adj_w_mask, tx_class),
                );
            }
        }

        // Fused 8-bit SIMD sign + dequant + inverse-transform fast path (no qmatrix).
        #[cfg(feature = "simd")]
        if let Some((dc_q, ac_q)) = fast_q
            && (0..=2048).contains(&dc_q)
            && (0..=2048).contains(&ac_q)
        {
            let dq_shift = super::tx::tx_dq_shift(tx_sz);
            let rect_scale = t::TX_WIDTH_LOG2[txi].abs_diff(t::TX_HEIGHT_LOG2[txi]) == 1;
            let coeffs16 = &mut self.sc.tx.coeffs16;
            let mut cul_level = 0i32;
            let mut dc_bits = 0u8;
            let clear_levels = eob > 1;
            let mut ac_end = nz_cnt;
            let mut max_r = 0usize;
            let mut max_c = 0usize;
            if nz[nz_cnt - 1].0 == scan[0] {
                ac_end -= 1;
                let (sp, mut q) = nz[ac_end];
                let pos = usize::from(sp) & 1023;
                if clear_levels {
                    levels[(((pos >> bwl) & 31) << 6) | ((pos & adj_w_mask) & 31)] = 0;
                }
                let ds = sum_dc_ctx(&self.buf.above_level[plane][x4..x4 + x_len])
                    + sum_dc_ctx(&self.sc.left_level[plane][ly4..ly4 + y_len]);
                let ctx = usize::from(ds < 0) + (usize::from(ds > 0) << 1);
                let sign = sd.read_bin(&mut self.cdfs.dc_sign[ptype][ctx]);
                let mut dq = if q > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
                    match read_coeff_golomb(sd) {
                        Ok(v) => {
                            if pos == 0 && v > 0 {
                                dc_bits = if sign { 0xC0 } else { 0x40 };
                            }
                            q = v & 0xFFFFF;
                            let mag = (((q as u32) * (dc_q as u32)) & 0xFF_FFFF) >> dq_shift;
                            (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767)
                        }
                        Err(e) => {
                            if clear_levels {
                                clear_coeff_levels(levels, &nz[..ac_end], bwl, adj_w_mask);
                            }
                            return Err(e);
                        }
                    }
                } else {
                    if pos == 0 {
                        dc_bits = if sign { 0xC0 } else { 0x40 };
                    }
                    let mag = (q * dc_q) >> dq_shift;
                    if sign { -mag } else { mag }
                };
                if rect_scale {
                    dq = (dq * 2896 + 2048) >> 12;
                }
                coeffs16[pos] = dq as i16;
                cul_level = q;
            }
            if ac_end > 0 {
                let mut regs = sd.load_regs();
                let mask = adj_w_mask & 31;
                for k in (0..ac_end).rev() {
                    let (sp, mut q) = nz[k];
                    let pos = usize::from(sp) & 1023;
                    let r = (pos >> bwl) & 31;
                    let c = pos & mask;
                    levels[(r << 6) | c] = 0;
                    max_r = max_r.max(r);
                    max_c = max_c.max(c);
                    let sign = regs.step_bool();
                    if regs.cnt < 0 {
                        regs = sd.refill_regs(regs);
                    }
                    // For `q <= 14` and `ac_q <= 2048`, `q * ac_q <= 28672 < 32768`.
                    let mut dq = if q > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
                        sd.store_regs(regs);
                        match read_coeff_golomb(sd) {
                            Ok(v) => {
                                q = v & 0xFFFFF;
                                regs = sd.load_regs();
                                let mag = (((q as u32) * (ac_q as u32)) & 0xFF_FFFF) >> dq_shift;
                                (if sign { -(mag as i32) } else { mag as i32 }).clamp(-32768, 32767)
                            }
                            Err(e) => {
                                clear_coeff_levels(levels, &nz[..k], bwl, adj_w_mask);
                                for &(rsp, _) in &nz[k + 1..nz_cnt] {
                                    coeffs16[usize::from(rsp) & 1023] = 0;
                                }
                                return Err(e);
                            }
                        }
                    } else {
                        let mag = (q * ac_q) >> dq_shift;
                        core::hint::select_unpredictable(sign, -mag, mag)
                    };
                    if rect_scale {
                        dq = (dq * 2896 + 2048) >> 12;
                    }
                    coeffs16[pos] = dq as i16;
                    cul_level += q;
                }
                sd.store_regs(regs);
            }
            let ctx_byte = (cul_level.min(63) as u8) | dc_bits;
            fill_ctx_u8(&mut self.buf.above_level[plane][x4..x4 + x_len], ctx_byte);
            fill_ctx_u8(&mut self.sc.left_level[plane][ly4..ly4 + y_len], ctx_byte);
            let (dst, stride) = self.buf.planes.plane_mut(plane);
            if let super::PlaneMut::Eight(buf) = dst {
                super::tx::reconstruct_predeq_u8(
                    &mut buf[start_y * stride + start_x..],
                    stride,
                    &self.sc.nz[..nz_cnt],
                    &mut self.sc.tx,
                    tx_sz,
                    tx_type,
                    (max_r + 1, max_c + 1),
                );
            }
            return Ok((0, tx_type));
        }

        let mut cul_level = 0i32;
        let mut dc_bits = 0u8;
        let clear_levels = eob > 1;
        let mut ac_end = nz_cnt;
        // `c == 0` (`scan[0] == 0`) can only be the final pushed entry `nz[nz_cnt - 1]`.
        if nz[nz_cnt - 1].0 == scan[0] {
            ac_end -= 1;
            let (sp, mut q) = nz[ac_end];
            let pos = usize::from(sp);
            if clear_levels {
                levels[(((pos >> bwl) & 31) << 6) | ((pos & adj_w_mask) & 31)] = 0;
            }
            let ds = sum_dc_ctx(&self.buf.above_level[plane][x4..x4 + x_len])
                + sum_dc_ctx(&self.sc.left_level[plane][ly4..ly4 + y_len]);
            let ctx = usize::from(ds < 0) + (usize::from(ds > 0) << 1);
            let sign = sd.read_bin(&mut self.cdfs.dc_sign[ptype][ctx]);
            if q > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
                match read_coeff_golomb(sd) {
                    Ok(v) => q = v,
                    Err(e) => {
                        if clear_levels {
                            clear_coeff_levels(levels, &nz[..ac_end], bwl, adj_w_mask);
                        }
                        return Err(e);
                    }
                }
            }
            if pos == 0 && q > 0 {
                dc_bits = if sign { 0xC0 } else { 0x40 };
            }
            q &= 0xFFFFF;
            cul_level = q.min(63);
            nz[ac_end].1 = if sign { -q } else { q };
        }

        if ac_end > 0 {
            let mut regs = sd.load_regs();
            let mask = adj_w_mask & 31;
            for k in (0..ac_end).rev() {
                let (sp, mut q) = nz[k];
                let pos = usize::from(sp);
                levels[(((pos >> bwl) & 31) << 6) | (pos & mask)] = 0;
                let sign = regs.step_bool();
                if regs.cnt < 0 {
                    regs = sd.refill_regs(regs);
                }
                if q > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
                    sd.store_regs(regs);
                    match read_coeff_golomb(sd) {
                        Ok(v) => q = v & 0xFFFFF,
                        Err(e) => {
                            clear_coeff_levels(levels, &nz[..k], bwl, adj_w_mask);
                            return Err(e);
                        }
                    }
                    regs = sd.load_regs();
                }
                cul_level += q;
                nz[k].1 = if sign { -q } else { q };
            }
            sd.store_regs(regs);
        }

        let ctx_byte = (cul_level.min(63) as u8) | dc_bits;
        fill_ctx_u8(&mut self.buf.above_level[plane][x4..x4 + x_len], ctx_byte);
        fill_ctx_u8(&mut self.sc.left_level[plane][ly4..ly4 + y_len], ctx_byte);
        Ok((nz_cnt, tx_type))
    }
}

/// Fill a short power-of-two context run inline without calling `libc::memset`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn fill_ctx_u8(dst: &mut [u8], val: u8) {
    match dst.len() {
        1 => dst[0] = val,
        2 => dst.copy_from_slice(&[val; 2]),
        4 => dst.copy_from_slice(&[val; 4]),
        8 => dst.copy_from_slice(&[val; 8]),
        16 => dst.copy_from_slice(&[val; 16]),
        _ => dst.fill(val),
    }
}

/// Bitwise-OR a short context run (`1..=16` bytes) without loop overhead on power-of-two widths.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn or_ctx_u8(src: &[u8]) -> u8 {
    match src.len() {
        1 => src[0],
        2 => src[0] | src[1],
        4 => (src[0] | src[1]) | (src[2] | src[3]),
        8 => {
            let w = u64::from_ne_bytes(src.try_into().unwrap());
            let w = w | (w >> 32);
            let w = w | (w >> 16);
            (w | (w >> 8)) as u8
        }
        16 => {
            let a = u64::from_ne_bytes(src[..8].try_into().unwrap());
            let b = u64::from_ne_bytes(src[8..].try_into().unwrap());
            let w = a | b;
            let w = w | (w >> 32);
            let w = w | (w >> 16);
            (w | (w >> 8)) as u8
        }
        _ => {
            let mut acc = 0u8;
            for &v in src {
                acc |= v;
            }
            acc
        }
    }
}

/// Sum signed `dc_sign` tags (`(b as i8) >> 6` in `{-1, 0, +1}`) over a packed context run.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sum_dc_ctx(src: &[u8]) -> i32 {
    match src.len() {
        1 => i32::from((src[0] as i8) >> 6),
        2 => i32::from((src[0] as i8) >> 6) + i32::from((src[1] as i8) >> 6),
        4 => {
            let w = u32::from_ne_bytes(src.try_into().unwrap());
            // Mask before +1 so `0xFF` bytes in `w >> 6` cannot carry into the next lane.
            let biased = (((w >> 6) & 0x0303_0303) + 0x0101_0101) & 0x0303_0303;
            ((biased.wrapping_mul(0x0101_0101) >> 24) as i32) - 4
        }
        8 => {
            let w = u64::from_ne_bytes(src.try_into().unwrap());
            let biased = (((w >> 6) & 0x0303_0303_0303_0303) + 0x0101_0101_0101_0101)
                & 0x0303_0303_0303_0303;
            ((biased.wrapping_mul(0x0101_0101_0101_0101) >> 56) as i32) - 8
        }
        _ => {
            let mut ds = 0i32;
            for &b in src {
                ds += i32::from((b as i8) >> 6);
            }
            ds
        }
    }
}

const SIG_MAG_LUT: [u8; 16] = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4];

/// Pack a `TX_CLASS_2D` scan entry into one `u32`:
/// - bits `0..10`: `pos` (`0..=1023`)
/// - bits `10..21`: `lp = (row << 6) | col` (`0..=2015`, so `(lp & 0x7FF) + 128 < 36 * 64`)
/// - bits `21..26`: `COEFF_BASE_CTX_OFFSET[tx][row.min(4)][col.min(4)]` (`0..=21`)
/// - bits `26..30`: `br_base` (`7` if `row < 2 && col < 2`, else `14`)
const fn pack_scan_2d_entry(
    scan: &[u16],
    i: usize,
    bwl: usize,
    mask: usize,
    offs: &[[u8; 5]; 5],
) -> u32 {
    let pos = scan[i] as usize;
    let row = (pos >> bwl) & 31;
    let col = (pos & mask) & 31;
    let lp = (row << 6) | col;
    let r4 = if row < 4 { row } else { 4 };
    let c4 = if col < 4 { col } else { 4 };
    let bo = offs[r4][c4] as u32;
    assert!(bo < 32);
    let br = if row < 2 && col < 2 { 7u32 } else { 14u32 };
    let diag_end = if i + 1 < scan.len() {
        let npos = scan[i + 1] as usize;
        let nd = ((npos >> bwl) & 31) + ((npos & mask) & 31);
        let d = row + col;
        assert!(nd == d || nd == d + 1);
        if nd != d { 1u32 << 30 } else { 0 }
    } else {
        0
    };
    (pos as u32) | ((lp as u32) << 10) | (bo << 21) | (br << 26) | diag_end
}

#[cfg(not(target_arch = "wasm32"))]
const fn pack_scan_2d<const N: usize>(scan: &[u16; N], tx_sz: u8) -> [u32; N] {
    let txi = tx_sz as usize;
    let adj = t::ADJUSTED_TX_SIZE[txi] as usize;
    let bwl = t::TX_WIDTH_LOG2[adj] as usize;
    let mask = (1usize << bwl) - 1;
    let offs = &t::COEFF_BASE_CTX_OFFSET[txi];
    let mut out = [0u32; N];
    let mut i = 0;
    while i < N {
        out[i] = pack_scan_2d_entry(scan, i, bwl, mask, offs);
        i += 1;
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_4X4: [u32; 16] = pack_scan_2d(&t::DEFAULT_SCAN_4X4, TX_4X4);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_8X8: [u32; 64] = pack_scan_2d(&t::DEFAULT_SCAN_8X8, TX_8X8);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_16X16: [u32; 256] = pack_scan_2d(&t::DEFAULT_SCAN_16X16, TX_16X16);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_32X32: [u32; 1024] = pack_scan_2d(&t::DEFAULT_SCAN_32X32, TX_32X32);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_4X8: [u32; 32] = pack_scan_2d(&t::DEFAULT_SCAN_4X8, TX_4X8);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_8X4: [u32; 32] = pack_scan_2d(&t::DEFAULT_SCAN_8X4, TX_8X4);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_8X16: [u32; 128] = pack_scan_2d(&t::DEFAULT_SCAN_8X16, TX_8X16);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_16X8: [u32; 128] = pack_scan_2d(&t::DEFAULT_SCAN_16X8, TX_16X8);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_16X32: [u32; 512] = pack_scan_2d(&t::DEFAULT_SCAN_16X32, TX_16X32);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_32X16: [u32; 512] = pack_scan_2d(&t::DEFAULT_SCAN_32X16, TX_32X16);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_32X64: [u32; 1024] = pack_scan_2d(&t::DEFAULT_SCAN_32X32, super::tx::TX_32X64);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_64X32: [u32; 1024] = pack_scan_2d(&t::DEFAULT_SCAN_32X32, super::tx::TX_64X32);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_4X16: [u32; 64] = pack_scan_2d(&t::DEFAULT_SCAN_4X16, TX_4X16);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_16X4: [u32; 64] = pack_scan_2d(&t::DEFAULT_SCAN_16X4, TX_16X4);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_8X32: [u32; 256] = pack_scan_2d(&t::DEFAULT_SCAN_8X32, TX_8X32);
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_32X8: [u32; 256] = pack_scan_2d(&t::DEFAULT_SCAN_32X8, TX_32X8);

// `TX_64X64`, `TX_16X64`, and `TX_64X16` share both scan and `COEFF_BASE_CTX_OFFSET` with
// `TX_32X32`, `TX_16X32`, and `TX_32X16` respectively.
const _: () = {
    const PAIRS: [(usize, usize); 3] = [(4, 3), (17, 9), (18, 10)];
    let mut p = 0;
    while p < PAIRS.len() {
        let (a, b) = PAIRS[p];
        let mut r = 0;
        while r < 5 {
            let mut c = 0;
            while c < 5 {
                assert!(t::COEFF_BASE_CTX_OFFSET[a][r][c] == t::COEFF_BASE_CTX_OFFSET[b][r][c]);
                c += 1;
            }
            r += 1;
        }
        p += 1;
    }
};
#[cfg(not(target_arch = "wasm32"))]
static SCAN_2D_BY_TX: [&[u32]; 19] = [
    &SCAN_2D_4X4,
    &SCAN_2D_8X8,
    &SCAN_2D_16X16,
    &SCAN_2D_32X32,
    &SCAN_2D_32X32,
    &SCAN_2D_4X8,
    &SCAN_2D_8X4,
    &SCAN_2D_8X16,
    &SCAN_2D_16X8,
    &SCAN_2D_16X32,
    &SCAN_2D_32X16,
    &SCAN_2D_32X64,
    &SCAN_2D_64X32,
    &SCAN_2D_4X16,
    &SCAN_2D_16X4,
    &SCAN_2D_8X32,
    &SCAN_2D_32X8,
    &SCAN_2D_16X32,
    &SCAN_2D_32X16,
];

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn scan_2d_for_tx(txi: usize) -> &'static [u32] {
    SCAN_2D_BY_TX[txi]
}

#[cfg(any(target_arch = "wasm32", test))]
fn scan_2d_for_tx_lazy(txi: usize) -> &'static [u32] {
    use std::sync::OnceLock;
    const SPECS: [(&[u16], u8); 16] = [
        (&t::DEFAULT_SCAN_4X4, TX_4X4),
        (&t::DEFAULT_SCAN_8X8, TX_8X8),
        (&t::DEFAULT_SCAN_16X16, TX_16X16),
        (&t::DEFAULT_SCAN_32X32, TX_32X32),
        (&t::DEFAULT_SCAN_4X8, TX_4X8),
        (&t::DEFAULT_SCAN_8X4, TX_8X4),
        (&t::DEFAULT_SCAN_8X16, TX_8X16),
        (&t::DEFAULT_SCAN_16X8, TX_16X8),
        (&t::DEFAULT_SCAN_16X32, TX_16X32),
        (&t::DEFAULT_SCAN_32X16, TX_32X16),
        (&t::DEFAULT_SCAN_32X32, super::tx::TX_32X64),
        (&t::DEFAULT_SCAN_32X32, super::tx::TX_64X32),
        (&t::DEFAULT_SCAN_4X16, TX_4X16),
        (&t::DEFAULT_SCAN_16X4, TX_16X4),
        (&t::DEFAULT_SCAN_8X32, TX_8X32),
        (&t::DEFAULT_SCAN_32X8, TX_32X8),
    ];
    const TX_TO_SLOT: [u8; 19] = [
        0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9,
    ];
    static TABLES: OnceLock<[Box<[u32]>; 16]> = OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        core::array::from_fn(|slot| {
            let (scan, tx_sz) = SPECS[slot];
            let ti = tx_sz as usize;
            let adj = t::ADJUSTED_TX_SIZE[ti] as usize;
            let bwl = t::TX_WIDTH_LOG2[adj] as usize;
            let mask = (1usize << bwl) - 1;
            let offs = &t::COEFF_BASE_CTX_OFFSET[ti];
            (0..scan.len())
                .map(|i| pack_scan_2d_entry(scan, i, bwl, mask, offs))
                .collect::<Vec<u32>>()
                .into_boxed_slice()
        })
    });
    &tables[usize::from(TX_TO_SLOT[txi])]
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn scan_2d_for_tx(txi: usize) -> &'static [u32] {
    scan_2d_for_tx_lazy(txi)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn scan_2d_lazy_matches_static_tables() {
    for (txi, &expected) in SCAN_2D_BY_TX.iter().enumerate() {
        assert_eq!(scan_2d_for_tx_lazy(txi), expected, "txi={txi}");
    }
}

/// Decode `coeff_br` extension passing `(dif, range, cnt)` as scalars and returning
/// `(dif, range | (cnt_u16 << 16) | (add << 32))` as a 2-register `ScalarPair` so
/// neither argument nor return uses a stack slot.
#[inline(never)]
fn read_coeff_br_regs<const UPDATE: bool>(
    sd: &mut SymbolDecoder<'_>,
    dif: u64,
    range: u32,
    cnt: i32,
    cdf: &mut super::bit::PackedCdf4,
) -> (u64, u64) {
    let mut regs = super::bit::SymRegs { dif, range, cnt };
    let br_iters = (COEFF_BASE_RANGE / (BR_CDF_SIZE - 1)) as usize;
    let mut add = 0u32;
    let mut raw = *cdf;
    for _ in 0..br_iters {
        let (sym, next) = regs.step_packed_4_raw::<UPDATE>(raw);
        raw = next;
        let br = sym as u32;
        if regs.cnt < 0 {
            regs = sd.refill_regs(regs);
        }
        add += br;
        if (br as i32) < BR_CDF_SIZE - 1 {
            break;
        }
    }
    if UPDATE {
        *cdf = raw;
    }
    let meta = u64::from(regs.range & 0xFFFF)
        | (u64::from(regs.cnt as u16) << 16)
        | (u64::from(add) << 32);
    (regs.dif, meta)
}

#[inline(never)]
fn read_coeff_br(sd: &mut SymbolDecoder<'_>, cdf: &mut super::bit::PackedCdf4) -> i32 {
    let br_iters = (COEFF_BASE_RANGE / (BR_CDF_SIZE - 1)) as usize;
    let mut add = 0i32;
    for _ in 0..br_iters {
        let br = sd.read_packed_4(cdf) as i32;
        add += br;
        if br < BR_CDF_SIZE - 1 {
            break;
        }
    }
    add
}

#[cold]
#[inline(never)]
fn read_coeff_golomb(sd: &mut SymbolDecoder<'_>) -> ImgResult<i32> {
    let mut length = 0u32;
    loop {
        length += 1;
        if sd.read_bool() {
            break;
        }
        if length >= 20 {
            return Err(ImgError::malformed(
                "AV1 coefficient golomb length exceeds 20",
                None,
            ));
        }
    }
    let mut x = 1i32;
    for _ in 0..(length - 1) {
        x = (x << 1) | i32::from(sd.read_bool());
    }
    Ok(x + COEFF_BASE_RANGE + NUM_BASE_LEVELS)
}

#[cold]
fn clear_coeff_levels(
    levels: &mut [u8; 36 * 64],
    nz: &[(u16, i32)],
    bwl: usize,
    adj_w_mask: usize,
) {
    for &(rsp, _) in nz {
        let rp = usize::from(rsp);
        levels[(((rp >> bwl) & 31) << 6) | ((rp & adj_w_mask) & 31)] = 0;
    }
}

/// Decode `c in (0..eob - 1).rev()` for `TX_CLASS_2D` using packed
/// `(level << 4) | level.min(3)` bytes (`level <= 15`) in a padded `36 × 64` grid.
///
/// Five low nibbles sum to `<= 15` and three low nibbles sum to `<= 9` (no carry
/// into bit 4), so both `sig` and `br` neighbor sums are branchless.
#[inline(never)]
fn decode_coeffs_2d_rest<const UPDATE: bool>(
    sd: &mut SymbolDecoder<'_>,
    base_cdfs: &mut [super::bit::PackedCdf4; 42],
    br_cdfs: &mut [super::bit::PackedCdf4; 21],
    levels: &mut [u8; 36 * 64],
    nz: &mut [(u16, i32); 1024],
    scan_pre: &[u32],
) -> usize {
    let mut nz_cnt = 1usize;
    let mut regs = sd.load_regs();
    let mut prev_ctx = 41usize;
    let mut prev_raw = base_cdfs[41];
    for &entry in scan_pre[1..].iter().rev() {
        let lp = ((entry >> 10) as usize) & 0x7FF;
        let s_far =
            u32::from(levels[lp + 2]) + u32::from(levels[lp + 128]) + u32::from(levels[lp + 65]);
        let s = s_far + (u32::from(levels[lp + 1]) + u32::from(levels[lp + 64]));
        let m = ((((s & 0x0F) + 1) >> 1) as usize).min(4);
        let base_off = ((entry >> 21) as usize) & 31;
        let ctx = base_off + m; // <= 35 < 42
        // Delayed 1-entry writeback: load `base_cdfs[ctx]` BEFORE flushing
        // `prev_raw` so consecutive same-context symbols bypass STLF via `cmov`.
        let loaded = base_cdfs[ctx];
        let raw = if UPDATE {
            let r = core::hint::select_unpredictable(ctx == prev_ctx, prev_raw, loaded);
            base_cdfs[prev_ctx] = prev_raw;
            r
        } else {
            loaded
        };
        let (sym, next_raw) = regs.step_packed_4_raw::<UPDATE>(raw);
        if UPDATE {
            prev_ctx = ctx;
            prev_raw = next_raw;
        }
        let mut level = sym as i32;
        if regs.cnt < 0 {
            regs = sd.refill_regs(regs);
        }
        let packed = if level > NUM_BASE_LEVELS {
            let bs =
                u32::from(levels[lp + 1]) + u32::from(levels[lp + 64]) + u32::from(levels[lp + 65]);
            let bm = ((((bs >> 4) + 1) >> 1) as usize).min(6);
            let br_base = if (entry & (1 << 29)) != 0 { 14 } else { 7 };
            let (dif, meta) = read_coeff_br_regs::<UPDATE>(
                sd,
                regs.dif,
                regs.range,
                regs.cnt,
                &mut br_cdfs[bm + br_base],
            );
            regs.dif = dif;
            regs.range = (meta as u32) & 0xFFFF;
            regs.cnt = i32::from((meta >> 16) as i16);
            level += (meta >> 32) as i32;
            ((level as u8) << 4) | 3
        } else {
            let lv = level as u8;
            (lv << 4) | lv
        };
        // Branchless record: writing 0 to an already-zero `levels[lp]` and leaving
        // `nz_cnt` unchanged avoids mispredicting `level != 0` on AC coefficients.
        levels[lp] = packed;
        nz[nz_cnt & 1023] = ((entry & 0x3FF) as u16, level);
        nz_cnt += usize::from(level != 0);
    }
    if UPDATE {
        base_cdfs[prev_ctx] = prev_raw;
    }
    // `c == 0` (`pos == 0`, `ctx == 0`).
    let mut dc = regs.step_packed_4::<UPDATE>(&mut base_cdfs[0]) as i32;
    if regs.cnt < 0 {
        regs = sd.refill_regs(regs);
    }
    if dc != 0 {
        if dc > NUM_BASE_LEVELS {
            let bs = u32::from(levels[1]) + u32::from(levels[64]) + u32::from(levels[65]);
            let bm = ((((bs >> 4) + 1) >> 1) as usize).min(6);
            let (dif, meta) =
                read_coeff_br_regs::<UPDATE>(sd, regs.dif, regs.range, regs.cnt, &mut br_cdfs[bm]);
            regs.dif = dif;
            regs.range = (meta as u32) & 0xFFFF;
            regs.cnt = i32::from((meta >> 16) as i16);
            dc += (meta >> 32) as i32;
        }
        nz[nz_cnt & 1023] = ((scan_pre[0] & 0x3FF) as u16, dc);
        nz_cnt += 1;
    }
    sd.store_regs(regs);
    nz_cnt
}

#[inline(never)]
fn decode_coeffs_1d_rest(
    sd: &mut SymbolDecoder<'_>,
    base_cdfs: &mut [super::bit::PackedCdf4; 42],
    br_cdfs: &mut [super::bit::PackedCdf4; 21],
    levels: &mut [u8; 36 * 64],
    nz: &mut [(u16, i32); 1024],
    scan_pre: &[u16],
    geom: (usize, usize, usize),
) -> usize {
    let (bwl, adj_w_mask, tx_class) = geom;
    let mask = adj_w_mask & 31;
    let sig_offs = &t::SIG_REF_DIFF_OFFSET[tx_class];
    let mag_offs = &t::MAG_REF_OFFSET_WITH_TX_CLASS[tx_class];
    let is_vert = tx_class == TX_CLASS_VERT;
    let mut nz_cnt = 1usize;
    for &sp in scan_pre.iter().rev() {
        let pos = usize::from(sp);
        let row = (pos >> bwl) & 31;
        let col = pos & mask;
        let lp = (row << 6) | col;
        let mut s = 0u32;
        for off in &sig_offs[..SIG_REF_DIFF_OFFSET_NUM] {
            s += u32::from(levels[lp + (usize::from(off[0]) << 6) + usize::from(off[1])]);
        }
        let m = usize::from(SIG_MAG_LUT[(s & 0x0F) as usize]);
        let idx = if is_vert { row } else { col };
        let ctx = (m + usize::from(t::COEFF_BASE_POS_CTX_OFFSET[idx.min(2)])).min(41);
        let mut level = sd.read_packed_4(&mut base_cdfs[ctx]) as i32;
        if level > NUM_BASE_LEVELS {
            let mut ms = 0u32;
            for off in mag_offs {
                ms += u32::from(levels[lp + (usize::from(off[0]) << 6) + usize::from(off[1])]);
            }
            let bm = ((((ms >> 4) + 1) >> 1) as usize).min(6);
            let br_ctx = if pos == 0 {
                bm
            } else {
                bm + if idx == 0 { 7 } else { 14 }
            };
            level += read_coeff_br(sd, &mut br_cdfs[br_ctx]);
        }
        levels[lp] = ((level as u8) << 4) | (level.min(3) as u8);
        nz[nz_cnt & 1023] = (sp, level);
        nz_cnt += usize::from(level != 0);
    }
    nz_cnt
}
