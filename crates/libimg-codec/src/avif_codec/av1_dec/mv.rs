//! AV1 §7.9 motion field estimation (MFMV), §7.10 motion vector prediction
//! (`find_mv_stack`, `has_overlappable_candidates`, `find_warp_samples`), and
//! §7.11.3.6–7.11.3.8 warp estimation & shear decomposition.

use super::super::av1_common::round2_signed_i64;
use super::super::av1_tables as t;
use super::obu::{
    ALTREF_FRAME, ALTREF2_FRAME, BWDREF_FRAME, FrameHeader, GOLDEN_FRAME, IDENTITY, INTRA_FRAME,
    INTRA_ONLY_FRAME, KEY_FRAME, LAST_FRAME, LAST2_FRAME, REF_NONE, REFS_PER_FRAME, SequenceHeader,
    TOTAL_REFS_PER_FRAME, TRANSLATION, WARPEDMODEL_PREC_BITS,
};
use super::{
    GLOBAL_GLOBALMV, GLOBALMV, MI_FLAG_DECODED, MI_FLAG_IS_INTER, MiBase, MiInter, Mv, NEAR_NEWMV,
    NEAREST_NEWMV, NEW_NEARESTMV, NEW_NEARMV, NEW_NEWMV, NEWMV, RefFrame,
};

pub(super) const MAX_REF_MV_STACK_SIZE: usize = 8;
pub(super) const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
pub(super) const MV_BORDER: i32 = 128;
pub(super) const INVALID_MFMV: i16 = i16::MIN; // -1 << 15
const MI_SIZE: i32 = 4;
const MI_SIZE_LOG2: u32 = 2;
const REF_CAT_LEVEL: i32 = 640;
const MFMV_STACK_SIZE: i32 = 3;
const MAX_FRAME_DISTANCE: i32 = 31;
const MAX_OFFSET_WIDTH: i32 = 8;
const MAX_OFFSET_HEIGHT: i32 = 0;
const LS_MV_MAX: i64 = 256;
const DIV_LUT_PREC_BITS: i32 = 14;
const DIV_LUT_BITS: u32 = 8;
const WARP_PARAM_REDUCE_BITS: u32 = 6;
const WARPEDMODEL_TRANS_CLAMP: i64 = 1 << 23;
const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i64 = 1 << 13;

#[inline]
fn round2_signed_i128(x: i128, n: u32) -> i128 {
    if n == 0 {
        return x;
    }
    let half = 1i128 << (n - 1);
    if x >= 0 {
        (x + half) >> n
    } else {
        -((-x + half) >> n)
    }
}

/// AV1 §7.10.2.9 `has_newmv(mode)`.
#[inline]
pub(super) const fn has_newmv(mode: u8) -> bool {
    matches!(
        mode,
        NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
    )
}

/// AV1 §5.11.53 `clamp_mv_row(mvec, border)`.
#[inline]
pub(super) fn clamp_mv_row(
    mvec: i32,
    border: i32,
    mi_row: usize,
    mi_rows: usize,
    mi_size: u8,
) -> i32 {
    let bh4 = i32::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(mi_size)]);
    let top = -((mi_row as i32) * MI_SIZE * 8);
    let bot = ((mi_rows as i32) - bh4 - (mi_row as i32)) * MI_SIZE * 8;
    let lo = top - border;
    let hi = bot + border;
    if mvec < lo {
        lo
    } else if mvec > hi {
        hi
    } else {
        mvec
    }
}

/// AV1 §5.11.54 `clamp_mv_col(mvec, border)`.
#[inline]
pub(super) fn clamp_mv_col(
    mvec: i32,
    border: i32,
    mi_col: usize,
    mi_cols: usize,
    mi_size: u8,
) -> i32 {
    let bw4 = i32::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(mi_size)]);
    let left = -((mi_col as i32) * MI_SIZE * 8);
    let right = ((mi_cols as i32) - bw4 - (mi_col as i32)) * MI_SIZE * 8;
    let lo = left - border;
    let hi = right + border;
    if mvec < lo {
        lo
    } else if mvec > hi {
        hi
    } else {
        mvec
    }
}

/// AV1 §7.10.2.10 `lower_mv_precision(candMv)`.
#[inline]
pub(super) fn lower_mv_precision(mv: &mut Mv, allow_hp: bool, force_int: bool) {
    if allow_hp {
        return;
    }
    for c in mv.iter_mut() {
        let v = *c;
        if force_int {
            let a_int = ((i64::from(v).abs() + 3) >> 3) as i32;
            *c = if v > 0 { a_int << 3 } else { -(a_int << 3) };
        } else if (v & 1) != 0 {
            *c = if v > 0 { v - 1 } else { v + 1 };
        }
    }
}

// ============================================================================
// §7.9 Motion field estimation (MFMV)
// ============================================================================

#[inline]
fn get_mv_projection(mv: [i16; 2], num: i32, den: i32) -> [i16; 2] {
    let cden = den.min(MAX_FRAME_DISTANCE) as usize;
    let cnum = i64::from(num.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE));
    let mult = i64::from(t::DIV_MULT[cden]);
    let lim = (1i64 << 14) - 1;
    [
        round2_signed_i64(i64::from(mv[0]) * cnum * mult, 14).clamp(-lim, lim) as i16,
        round2_signed_i64(i64::from(mv[1]) * cnum * mult, 14).clamp(-lim, lim) as i16,
    ]
}

#[inline]
fn project_coord(v8: i32, delta: i16, dst_sign: i32, max8: i32, max_off8: i32) -> Option<usize> {
    let base8 = (v8 >> 3) << 3;
    let d = i32::from(delta);
    let shift = 3 + 1 + MI_SIZE_LOG2;
    let off8 = if d >= 0 { d >> shift } else { -((-d) >> shift) };
    let nv = v8 + dst_sign * off8;
    if nv < 0 || nv >= max8 || nv < base8 - max_off8 || nv >= base8 + 8 + max_off8 {
        None
    } else {
        Some(nv as usize)
    }
}

fn project_ref(
    seq: &SequenceHeader,
    fh: &FrameHeader,
    refs: &[Option<&RefFrame>; REFS_PER_FRAME],
    src: i8,
    dst_sign: i32,
    mfmv: &mut [[i16; 2]],
) -> bool {
    let Some(rf) = refs[(src - LAST_FRAME) as usize] else {
        return false;
    };
    if rf.mi_rows != fh.mi_rows
        || rf.mi_cols != fh.mi_cols
        || rf.meta.frame_type == INTRA_ONLY_FRAME
        || rf.meta.frame_type == KEY_FRAME
    {
        return false;
    }
    let w8 = fh.mi_cols >> 1;
    let h8 = fh.mi_rows >> 1;
    let plane_sz = w8 * h8;
    if rf.saved_mf_ref.is_empty() {
        return true;
    }
    let src_hint = fh.order_hints[src as usize];
    let ref_to_cur = seq.get_relative_dist(src_hint, fh.order_hint);
    if ref_to_cur.abs() > MAX_FRAME_DISTANCE {
        return true;
    }
    for y8 in 0..h8 {
        for x8 in 0..w8 {
            let si = y8 * w8 + x8;
            let src_ref = rf.saved_mf_ref[si];
            if src_ref <= INTRA_FRAME {
                continue;
            }
            let ref_offset =
                seq.get_relative_dist(src_hint, rf.saved_order_hints[src_ref as usize]);
            if ref_offset <= 0 || ref_offset > MAX_FRAME_DISTANCE {
                continue;
            }
            let mv = rf.saved_mf_mv[si];
            let pmv = get_mv_projection(mv, ref_to_cur * dst_sign, ref_offset);
            let Some(py8) =
                project_coord(y8 as i32, pmv[0], dst_sign, h8 as i32, MAX_OFFSET_HEIGHT)
            else {
                continue;
            };
            let Some(px8) = project_coord(x8 as i32, pmv[1], dst_sign, w8 as i32, MAX_OFFSET_WIDTH)
            else {
                continue;
            };
            let di = py8 * w8 + px8;
            for dst in 0..REFS_PER_FRAME {
                let ref_to_dst = seq.get_relative_dist(fh.order_hint, fh.order_hints[dst + 1]);
                mfmv[dst * plane_sz + di] = get_mv_projection(mv, ref_to_dst, ref_offset);
            }
        }
    }
    true
}

/// AV1 §7.9 `motion_field_estimation()`.
///
/// `mfmv` has length `REFS_PER_FRAME * (mi_cols >> 1) * (mi_rows >> 1)` and is
/// initialized to `[INVALID_MFMV, INVALID_MFMV]`.
pub(super) fn motion_field_estimation(
    seq: &SequenceHeader,
    fh: &FrameHeader,
    refs: &[Option<&RefFrame>; REFS_PER_FRAME],
    mfmv: &mut [[i16; 2]],
) {
    mfmv.fill([INVALID_MFMV, INVALID_MFMV]);
    let cur_gold = fh.order_hints[GOLDEN_FRAME as usize];
    let last_alt = refs[0].map_or(0, |r| r.saved_order_hints[ALTREF_FRAME as usize]);
    if last_alt != cur_gold {
        let _ = project_ref(seq, fh, refs, LAST_FRAME, -1, mfmv);
    }
    let mut ref_stamp = MFMV_STACK_SIZE - 2;
    if seq.get_relative_dist(fh.order_hints[BWDREF_FRAME as usize], fh.order_hint) > 0
        && project_ref(seq, fh, refs, BWDREF_FRAME, 1, mfmv)
    {
        ref_stamp -= 1;
    }
    if seq.get_relative_dist(fh.order_hints[ALTREF2_FRAME as usize], fh.order_hint) > 0
        && project_ref(seq, fh, refs, ALTREF2_FRAME, 1, mfmv)
    {
        ref_stamp -= 1;
    }
    if seq.get_relative_dist(fh.order_hints[ALTREF_FRAME as usize], fh.order_hint) > 0
        && ref_stamp >= 0
        && project_ref(seq, fh, refs, ALTREF_FRAME, 1, mfmv)
    {
        ref_stamp -= 1;
    }
    if ref_stamp >= 0 {
        let _ = project_ref(seq, fh, refs, LAST2_FRAME, -1, mfmv);
    }
}

// ============================================================================
// §7.10 Motion vector prediction
// ============================================================================

#[derive(Clone, Copy)]
pub(super) struct TileBounds {
    pub(super) row_start: usize,
    pub(super) row_end: usize,
    pub(super) col_start: usize,
    pub(super) col_end: usize,
}

impl TileBounds {
    #[inline]
    pub(super) fn is_inside(&self, r: isize, c: isize) -> bool {
        r >= self.row_start as isize
            && r < self.row_end as isize
            && c >= self.col_start as isize
            && c < self.col_end as isize
    }
}

pub(super) struct MvStackCtx<'a> {
    pub(super) fh: &'a FrameHeader,
    pub(super) bounds: TileBounds,
    pub(super) mi: &'a [MiBase],
    pub(super) inter_mi: &'a [MiInter],
    pub(super) mfmv: &'a [[i16; 2]],
    pub(super) mi_row: usize,
    pub(super) mi_col: usize,
    pub(super) mi_size: u8,
    pub(super) ref_frame: [i8; 2],
}

pub(super) struct MvStackResult {
    pub(super) stack: [[Mv; 2]; MAX_REF_MV_STACK_SIZE],
    pub(super) weights: [i32; MAX_REF_MV_STACK_SIZE],
    pub(super) drl_ctx: [u8; MAX_REF_MV_STACK_SIZE],
    pub(super) global_mvs: [Mv; 2],
    pub(super) num_found: usize,
    pub(super) new_mv_ctx: usize,
    pub(super) ref_mv_ctx: usize,
    pub(super) zero_mv_ctx: usize,
}

struct MvBuilder<'a> {
    c: &'a MvStackCtx<'a>,
    res: MvStackResult,
    new_mv_count: usize,
    found_match: bool,
    ref_id_count: [usize; 2],
    ref_diff_count: [usize; 2],
    ref_id_mvs: [[Mv; 2]; 2],
    ref_diff_mvs: [[Mv; 2]; 2],
}

impl MvBuilder<'_> {
    fn setup_global_mv(&self, ref_list: usize) -> Mv {
        let fh = self.c.fh;
        let rf = self.c.ref_frame[ref_list];
        let typ = if rf > INTRA_FRAME {
            fh.gm_type[rf as usize]
        } else {
            IDENTITY
        };
        let mut mv = if rf <= INTRA_FRAME || typ == IDENTITY {
            [0, 0]
        } else if typ == TRANSLATION {
            let gp = &fh.gm_params[rf as usize];
            [
                gp[0] >> (WARPEDMODEL_PREC_BITS - 3),
                gp[1] >> (WARPEDMODEL_PREC_BITS - 3),
            ]
        } else {
            let gp = &fh.gm_params[rf as usize];
            let bw = i64::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(self.c.mi_size)]) * 4;
            let bh = i64::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(self.c.mi_size)]) * 4;
            let x = (self.c.mi_col as i64) * 4 + bw / 2 - 1;
            let y = (self.c.mi_row as i64) * 4 + bh / 2 - 1;
            let one = 1i64 << WARPEDMODEL_PREC_BITS;
            let xc = (i64::from(gp[2]) - one) * x + i64::from(gp[3]) * y + i64::from(gp[0]);
            let yc = i64::from(gp[4]) * x + (i64::from(gp[5]) - one) * y + i64::from(gp[1]);
            if fh.allow_high_precision_mv {
                [
                    round2_signed_i64(yc, WARPEDMODEL_PREC_BITS - 3) as i32,
                    round2_signed_i64(xc, WARPEDMODEL_PREC_BITS - 3) as i32,
                ]
            } else {
                [
                    (round2_signed_i64(yc, WARPEDMODEL_PREC_BITS - 2) * 2) as i32,
                    (round2_signed_i64(xc, WARPEDMODEL_PREC_BITS - 2) * 2) as i32,
                ]
            }
        };
        lower_mv_precision(&mut mv, fh.allow_high_precision_mv, fh.force_integer_mv);
        mv
    }

    #[inline]
    fn push_single(&mut self, mv: Mv, weight: i32) {
        for idx in 0..self.res.num_found {
            if self.res.stack[idx][0] == mv {
                self.res.weights[idx] += weight;
                return;
            }
        }
        if self.res.num_found < MAX_REF_MV_STACK_SIZE {
            self.res.stack[self.res.num_found][0] = mv;
            self.res.weights[self.res.num_found] = weight;
            self.res.num_found += 1;
        }
    }

    #[inline]
    fn push_comp(&mut self, mv0: Mv, mv1: Mv, weight: i32) {
        for idx in 0..self.res.num_found {
            if self.res.stack[idx][0] == mv0 && self.res.stack[idx][1] == mv1 {
                self.res.weights[idx] += weight;
                return;
            }
        }
        if self.res.num_found < MAX_REF_MV_STACK_SIZE {
            self.res.stack[self.res.num_found] = [mv0, mv1];
            self.res.weights[self.res.num_found] = weight;
            self.res.num_found += 1;
        }
    }

    fn search_stack(&mut self, idx: usize, weight: i32, cand_list: usize) {
        let fh = self.c.fh;
        let mb = self.c.mi[idx];
        let mi = &self.c.inter_mi[idx];
        let cand_mode = mb.y_mode;
        let cs = usize::from(mb.mi_size);
        let large = t::NUM_4X4_BLOCKS_WIDE[cs].min(t::NUM_4X4_BLOCKS_HIGH[cs]) >= 2;
        let rf0 = self.c.ref_frame[0];
        let gm_gt_trans = rf0 >= 0
            && (rf0 as usize) < TOTAL_REFS_PER_FRAME
            && fh.gm_type[rf0 as usize] > TRANSLATION;
        let mut cand_mv =
            if (cand_mode == GLOBALMV || cand_mode == GLOBAL_GLOBALMV) && gm_gt_trans && large {
                self.res.global_mvs[0]
            } else {
                mi.mvs[cand_list]
            };
        lower_mv_precision(
            &mut cand_mv,
            fh.allow_high_precision_mv,
            fh.force_integer_mv,
        );
        if has_newmv(cand_mode) {
            self.new_mv_count += 1;
        }
        self.found_match = true;
        self.push_single(cand_mv, weight);
    }

    fn compound_search_stack(&mut self, idx: usize, weight: i32) {
        let fh = self.c.fh;
        let cand_mode = self.c.mi[idx].y_mode;
        let mut cand_mvs = self.c.inter_mi[idx].mvs;
        if cand_mode == GLOBAL_GLOBALMV {
            for (list, slot) in cand_mvs.iter_mut().enumerate() {
                let rf = self.c.ref_frame[list];
                if rf > INTRA_FRAME && fh.gm_type[rf as usize] > TRANSLATION {
                    *slot = self.res.global_mvs[list];
                }
            }
        }
        for mv in &mut cand_mvs {
            lower_mv_precision(mv, fh.allow_high_precision_mv, fh.force_integer_mv);
        }
        self.found_match = true;
        self.push_comp(cand_mvs[0], cand_mvs[1], weight);
        if has_newmv(cand_mode) {
            self.new_mv_count += 1;
        }
    }

    fn add_ref_mv_candidate(&mut self, r: usize, c: usize, is_comp: bool, weight: i32) {
        let idx = r * self.c.fh.mi_cols + c;
        if (self.c.mi[idx].flags & MI_FLAG_IS_INTER) == 0 {
            return;
        }
        let rfs = self.c.inter_mi[idx].ref_frames;
        if !is_comp {
            for (cl, &rf) in rfs.iter().enumerate() {
                if rf == self.c.ref_frame[0] {
                    self.search_stack(idx, weight, cl);
                }
            }
        } else if rfs[0] == self.c.ref_frame[0] && rfs[1] == self.c.ref_frame[1] {
            self.compound_search_stack(idx, weight);
        }
    }

    fn scan_row(&mut self, mut delta_row: isize, is_comp: bool) {
        let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(self.c.mi_size)]);
        let end4 = bw4.min(self.c.fh.mi_cols - self.c.mi_col).min(16);
        let mut delta_col = 0isize;
        let use_step16 = bw4 >= 16;
        if delta_row.abs() > 1 {
            delta_row += (self.c.mi_row & 1) as isize;
            delta_col = (1 - (self.c.mi_col & 1)) as isize;
        }
        let mut i = 0usize;
        while i < end4 {
            let mr = self.c.mi_row as isize + delta_row;
            let mc = self.c.mi_col as isize + delta_col + i as isize;
            if !self.c.bounds.is_inside(mr, mc) {
                break;
            }
            let (ru, cu) = (mr as usize, mc as usize);
            let sz = usize::from(self.c.mi[ru * self.c.fh.mi_cols + cu].mi_size);
            let mut len = bw4.min(usize::from(t::NUM_4X4_BLOCKS_WIDE[sz]));
            if delta_row.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_ref_mv_candidate(ru, cu, is_comp, (len * 2) as i32);
            i += len;
        }
    }

    fn scan_col(&mut self, mut delta_col: isize, is_comp: bool) {
        let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(self.c.mi_size)]);
        let end4 = bh4.min(self.c.fh.mi_rows - self.c.mi_row).min(16);
        let mut delta_row = 0isize;
        let use_step16 = bh4 >= 16;
        if delta_col.abs() > 1 {
            delta_row = (1 - (self.c.mi_row & 1)) as isize;
            delta_col += (self.c.mi_col & 1) as isize;
        }
        let mut i = 0usize;
        while i < end4 {
            let mr = self.c.mi_row as isize + delta_row + i as isize;
            let mc = self.c.mi_col as isize + delta_col;
            if !self.c.bounds.is_inside(mr, mc) {
                break;
            }
            let (ru, cu) = (mr as usize, mc as usize);
            let sz = usize::from(self.c.mi[ru * self.c.fh.mi_cols + cu].mi_size);
            let mut len = bh4.min(usize::from(t::NUM_4X4_BLOCKS_HIGH[sz]));
            if delta_col.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_ref_mv_candidate(ru, cu, is_comp, (len * 2) as i32);
            i += len;
        }
    }

    fn scan_point(&mut self, delta_row: isize, delta_col: isize, is_comp: bool) {
        let mr = self.c.mi_row as isize + delta_row;
        let mc = self.c.mi_col as isize + delta_col;
        if self.c.bounds.is_inside(mr, mc) {
            let (ru, cu) = (mr as usize, mc as usize);
            if (self.c.mi[ru * self.c.fh.mi_cols + cu].flags & MI_FLAG_DECODED) != 0 {
                self.add_ref_mv_candidate(ru, cu, is_comp, 4);
            }
        }
    }

    fn add_tpl_ref_mv(&mut self, delta_row: isize, delta_col: isize, is_comp: bool) {
        let mr = (self.c.mi_row as isize + delta_row) | 1;
        let mc = (self.c.mi_col as isize + delta_col) | 1;
        if !self.c.bounds.is_inside(mr, mc) {
            return;
        }
        let fh = self.c.fh;
        let w8 = fh.mi_cols >> 1;
        let h8 = fh.mi_rows >> 1;
        let plane_sz = w8 * h8;
        let pos = ((mr as usize) >> 1) * w8 + ((mc as usize) >> 1);
        if delta_row == 0 && delta_col == 0 {
            self.res.zero_mv_ctx = 1;
        }
        if !is_comp {
            let rf0 = (self.c.ref_frame[0] - LAST_FRAME) as usize;
            let raw = self.c.mfmv[rf0 * plane_sz + pos];
            if raw[0] == INVALID_MFMV {
                return;
            }
            let mut mv = [i32::from(raw[0]), i32::from(raw[1])];
            lower_mv_precision(&mut mv, fh.allow_high_precision_mv, fh.force_integer_mv);
            if delta_row == 0 && delta_col == 0 {
                let g = self.res.global_mvs[0];
                self.res.zero_mv_ctx =
                    usize::from((mv[0] - g[0]).abs() >= 16 || (mv[1] - g[1]).abs() >= 16);
            }
            self.push_single(mv, 2);
        } else {
            let rf0 = (self.c.ref_frame[0] - LAST_FRAME) as usize;
            let rf1 = (self.c.ref_frame[1] - LAST_FRAME) as usize;
            let raw0 = self.c.mfmv[rf0 * plane_sz + pos];
            if raw0[0] == INVALID_MFMV {
                return;
            }
            let raw1 = self.c.mfmv[rf1 * plane_sz + pos];
            if raw1[0] == INVALID_MFMV {
                return;
            }
            let mut mv0 = [i32::from(raw0[0]), i32::from(raw0[1])];
            let mut mv1 = [i32::from(raw1[0]), i32::from(raw1[1])];
            lower_mv_precision(&mut mv0, fh.allow_high_precision_mv, fh.force_integer_mv);
            lower_mv_precision(&mut mv1, fh.allow_high_precision_mv, fh.force_integer_mv);
            if delta_row == 0 && delta_col == 0 {
                let g0 = self.res.global_mvs[0];
                let g1 = self.res.global_mvs[1];
                self.res.zero_mv_ctx = usize::from(
                    (mv0[0] - g0[0]).abs() >= 16
                        || (mv0[1] - g0[1]).abs() >= 16
                        || (mv1[0] - g1[0]).abs() >= 16
                        || (mv1[1] - g1[1]).abs() >= 16,
                );
            }
            self.push_comp(mv0, mv1, 2);
        }
    }

    fn temporal_scan(&mut self, is_comp: bool) {
        let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(self.c.mi_size)]);
        let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(self.c.mi_size)]);
        let step_w4 = if bw4 >= 16 { 4 } else { 2 };
        let step_h4 = if bh4 >= 16 { 4 } else { 2 };
        let mut dr = 0usize;
        while dr < bh4.min(16) {
            let mut dc = 0usize;
            while dc < bw4.min(16) {
                self.add_tpl_ref_mv(dr as isize, dc as isize, is_comp);
                dc += step_w4;
            }
            dr += step_h4;
        }
        if (2..16).contains(&bh4) && (2..16).contains(&bw4) {
            let (bh, bw) = (bh4 as isize, bw4 as isize);
            let pts = [(bh, -2), (bh, bw), (bh - 2, bw)];
            for (pr, pc) in pts {
                let r = (self.c.mi_row & 15) as isize + pr;
                let c = (self.c.mi_col & 15) as isize + pc;
                if (0..16).contains(&r) && (0..16).contains(&c) {
                    self.add_tpl_ref_mv(pr, pc, is_comp);
                }
            }
        }
    }

    fn sort_stack(&mut self, start: usize, mut end: usize) {
        while end > start {
            let mut new_end = start;
            for idx in (start + 1)..end {
                if self.res.weights[idx - 1] < self.res.weights[idx] {
                    self.res.weights.swap(idx - 1, idx);
                    self.res.stack.swap(idx - 1, idx);
                    new_end = idx;
                }
            }
            end = new_end;
        }
    }

    fn add_extra_candidate(&mut self, r: usize, c: usize, is_comp: bool) {
        let fh = self.c.fh;
        let mi = &self.c.inter_mi[r * fh.mi_cols + c];
        if is_comp {
            for cl in 0..2 {
                let cr = mi.ref_frames[cl];
                if cr > INTRA_FRAME {
                    for list in 0..2 {
                        let mut mv = mi.mvs[cl];
                        let tr = self.c.ref_frame[list];
                        if cr == tr && self.ref_id_count[list] < 2 {
                            self.ref_id_mvs[list][self.ref_id_count[list]] = mv;
                            self.ref_id_count[list] += 1;
                        } else if self.ref_diff_count[list] < 2 {
                            if fh.ref_frame_sign_bias[cr as usize]
                                != fh.ref_frame_sign_bias[tr as usize]
                            {
                                mv = [-mv[0], -mv[1]];
                            }
                            self.ref_diff_mvs[list][self.ref_diff_count[list]] = mv;
                            self.ref_diff_count[list] += 1;
                        }
                    }
                }
            }
        } else {
            let tr = self.c.ref_frame[0];
            for cl in 0..2 {
                let cr = mi.ref_frames[cl];
                if cr > INTRA_FRAME {
                    let mut mv = mi.mvs[cl];
                    if fh.ref_frame_sign_bias[cr as usize] != fh.ref_frame_sign_bias[tr as usize] {
                        mv = [-mv[0], -mv[1]];
                    }
                    let exists = self.res.stack[..self.res.num_found]
                        .iter()
                        .any(|s| s[0] == mv);
                    if !exists && self.res.num_found < MAX_REF_MV_STACK_SIZE {
                        self.res.stack[self.res.num_found][0] = mv;
                        self.res.weights[self.res.num_found] = 2;
                        self.res.num_found += 1;
                    }
                }
            }
        }
    }

    fn extra_search(&mut self, is_comp: bool) {
        let fh = self.c.fh;
        let w4 = 16
            .min(usize::from(
                t::NUM_4X4_BLOCKS_WIDE[usize::from(self.c.mi_size)],
            ))
            .min(fh.mi_cols - self.c.mi_col);
        let h4 = 16
            .min(usize::from(
                t::NUM_4X4_BLOCKS_HIGH[usize::from(self.c.mi_size)],
            ))
            .min(fh.mi_rows - self.c.mi_row);
        let num4x4 = w4.min(h4);
        for pass in 0..2 {
            let mut idx = 0usize;
            while idx < num4x4 && self.res.num_found < 2 {
                let (mr, mc) = if pass == 0 {
                    (self.c.mi_row as isize - 1, (self.c.mi_col + idx) as isize)
                } else {
                    ((self.c.mi_row + idx) as isize, self.c.mi_col as isize - 1)
                };
                if !self.c.bounds.is_inside(mr, mc) {
                    break;
                }
                let (ru, cu) = (mr as usize, mc as usize);
                self.add_extra_candidate(ru, cu, is_comp);
                let sz = usize::from(self.c.mi[ru * fh.mi_cols + cu].mi_size);
                idx += if pass == 0 {
                    usize::from(t::NUM_4X4_BLOCKS_WIDE[sz])
                } else {
                    usize::from(t::NUM_4X4_BLOCKS_HIGH[sz])
                };
            }
        }
        if is_comp {
            let mut combined = [[[0, 0]; 2]; 2];
            for (list, &gmv) in self.res.global_mvs.iter().enumerate() {
                let mut cnt = 0usize;
                for &mv in &self.ref_id_mvs[list][..self.ref_id_count[list]] {
                    combined[cnt][list] = mv;
                    cnt += 1;
                }
                let mut i = 0usize;
                while i < self.ref_diff_count[list] && cnt < 2 {
                    combined[cnt][list] = self.ref_diff_mvs[list][i];
                    cnt += 1;
                    i += 1;
                }
                while cnt < 2 {
                    combined[cnt][list] = gmv;
                    cnt += 1;
                }
            }
            if self.res.num_found == 1 {
                let pick = if combined[0] == self.res.stack[0] {
                    combined[1]
                } else {
                    combined[0]
                };
                self.res.stack[1] = pick;
                self.res.weights[1] = 2;
                self.res.num_found = 2;
            } else {
                for (i, pair) in combined.iter().enumerate() {
                    self.res.stack[i] = *pair;
                    self.res.weights[i] = 2;
                }
                self.res.num_found = 2;
            }
        } else {
            for idx in self.res.num_found..2 {
                self.res.stack[idx][0] = self.res.global_mvs[0];
            }
        }
    }
}

/// AV1 §7.10.2 `find_mv_stack(isCompound)`.
pub(super) fn find_mv_stack(ctx: &MvStackCtx<'_>, is_comp: bool) -> MvStackResult {
    let mut b = MvBuilder {
        c: ctx,
        res: MvStackResult {
            stack: [[[0, 0]; 2]; MAX_REF_MV_STACK_SIZE],
            weights: [0; MAX_REF_MV_STACK_SIZE],
            drl_ctx: [0; MAX_REF_MV_STACK_SIZE],
            global_mvs: [[0, 0]; 2],
            num_found: 0,
            new_mv_ctx: 0,
            ref_mv_ctx: 0,
            zero_mv_ctx: 0,
        },
        new_mv_count: 0,
        found_match: false,
        ref_id_count: [0; 2],
        ref_diff_count: [0; 2],
        ref_id_mvs: [[[0, 0]; 2]; 2],
        ref_diff_mvs: [[[0, 0]; 2]; 2],
    };
    let bw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(ctx.mi_size)]);
    let bh4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(ctx.mi_size)]);

    b.res.global_mvs[0] = b.setup_global_mv(0);
    if is_comp {
        b.res.global_mvs[1] = b.setup_global_mv(1);
    }

    b.found_match = false;
    b.scan_row(-1, is_comp);
    let mut found_above = b.found_match;
    b.found_match = false;
    b.scan_col(-1, is_comp);
    let mut found_left = b.found_match;
    b.found_match = false;
    if bw4.max(bh4) <= 16 {
        b.scan_point(-1, bw4 as isize, is_comp);
    }
    if b.found_match {
        found_above = true;
    }
    let close_matches = usize::from(found_above) + usize::from(found_left);
    let num_nearest = b.res.num_found;
    let num_new = b.new_mv_count;
    for w in &mut b.res.weights[..num_nearest] {
        *w += REF_CAT_LEVEL;
    }

    b.res.zero_mv_ctx = 0;
    if ctx.fh.use_ref_frame_mvs {
        b.temporal_scan(is_comp);
    }
    b.scan_point(-1, -1, is_comp);
    if b.found_match {
        found_above = true;
    }
    b.found_match = false;
    b.scan_row(-3, is_comp);
    if b.found_match {
        found_above = true;
    }
    b.found_match = false;
    b.scan_col(-3, is_comp);
    if b.found_match {
        found_left = true;
    }
    b.found_match = false;
    if bh4 > 1 {
        b.scan_row(-5, is_comp);
    }
    if b.found_match {
        found_above = true;
    }
    b.found_match = false;
    if bw4 > 1 {
        b.scan_col(-5, is_comp);
    }
    if b.found_match {
        found_left = true;
    }
    let total_matches = usize::from(found_above) + usize::from(found_left);

    b.sort_stack(0, num_nearest);
    let nf = b.res.num_found;
    b.sort_stack(num_nearest, nf);
    if b.res.num_found < 2 {
        b.extra_search(is_comp);
    }

    // §7.10.2.14 context and clamping.
    let nf = b.res.num_found;
    for idx in 0..nf {
        let mut z = 0u8;
        if idx + 1 < nf {
            let w0 = b.res.weights[idx];
            let w1 = b.res.weights[idx + 1];
            if w0 >= REF_CAT_LEVEL {
                if w1 < REF_CAT_LEVEL {
                    z = 1;
                }
            } else {
                z = 2;
            }
        }
        b.res.drl_ctx[idx] = z;
    }
    let bw = (bw4 as i32) * 4;
    let bh = (bh4 as i32) * 4;
    let num_lists = if is_comp { 2 } else { 1 };
    for pair in &mut b.res.stack[..nf] {
        for mv in &mut pair[..num_lists] {
            mv[0] = clamp_mv_row(
                mv[0],
                MV_BORDER + bh * 8,
                ctx.mi_row,
                ctx.fh.mi_rows,
                ctx.mi_size,
            );
            mv[1] = clamp_mv_col(
                mv[1],
                MV_BORDER + bw * 8,
                ctx.mi_col,
                ctx.fh.mi_cols,
                ctx.mi_size,
            );
        }
    }
    if close_matches == 0 {
        b.res.new_mv_ctx = total_matches.min(1);
        b.res.ref_mv_ctx = total_matches;
    } else if close_matches == 1 {
        b.res.new_mv_ctx = 3 - num_new.min(1);
        b.res.ref_mv_ctx = 2 + total_matches;
    } else {
        b.res.new_mv_ctx = 5 - num_new.min(1);
        b.res.ref_mv_ctx = 5;
    }
    b.res
}

/// AV1 §7.10.3 `has_overlappable_candidates()`.
pub(super) fn has_overlappable_candidates(
    ctx: &MvStackCtx<'_>,
    avail_u: bool,
    avail_l: bool,
) -> bool {
    let mc = ctx.fh.mi_cols;
    let mr = ctx.fh.mi_rows;
    if avail_u {
        let w4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(ctx.mi_size)]);
        let end = mc.min(ctx.mi_col + w4);
        let mut x4 = ctx.mi_col;
        while x4 < end {
            if ctx.inter_mi[(ctx.mi_row - 1) * mc + (x4 | 1)].ref_frames[0] > INTRA_FRAME {
                return true;
            }
            x4 += 2;
        }
    }
    if avail_l {
        let h4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(ctx.mi_size)]);
        let end = mr.min(ctx.mi_row + h4);
        let mut y4 = ctx.mi_row;
        while y4 < end {
            if ctx.inter_mi[(y4 | 1) * mc + (ctx.mi_col - 1)].ref_frames[0] > INTRA_FRAME {
                return true;
            }
            y4 += 2;
        }
    }
    false
}

/// AV1 §7.10.4 `find_warp_samples()`.
pub(super) fn find_warp_samples(
    ctx: &MvStackCtx<'_>,
    avail_u: bool,
    avail_l: bool,
    mv0: Mv,
) -> (usize, [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX]) {
    let mut num_samples = 0usize;
    let mut num_scanned = 0usize;
    let mut cands = [[0i32; 4]; LEAST_SQUARES_SAMPLES_MAX];
    let mc = ctx.fh.mi_cols;
    let mr = ctx.fh.mi_rows;
    let w4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(ctx.mi_size)]);
    let h4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(ctx.mi_size)]);
    let threshold = ((w4.max(h4) as i32) * 4).clamp(16, 112);

    let mut add_sample = |dr: isize, dc: isize| {
        if num_scanned >= LEAST_SQUARES_SAMPLES_MAX {
            return;
        }
        let r = ctx.mi_row as isize + dr;
        let c = ctx.mi_col as isize + dc;
        if !ctx.bounds.is_inside(r, c) {
            return;
        }
        let (ru, cu) = (r as usize, c as usize);
        let idx = ru * mc + cu;
        if (ctx.mi[idx].flags & MI_FLAG_DECODED) == 0 {
            return;
        }
        let rfs = ctx.inter_mi[idx].ref_frames;
        if rfs[0] != ctx.ref_frame[0] || rfs[1] != REF_NONE {
            return;
        }
        let csz = usize::from(ctx.mi[idx].mi_size);
        let cw4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[csz]);
        let ch4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[csz]);
        let cr = ru & !(ch4 - 1);
        let cc = cu & !(cw4 - 1);
        let mid_y = (cr * 4 + ch4 * 2 - 1) as i32;
        let mid_x = (cc * 4 + cw4 * 2 - 1) as i32;
        let cmv = ctx.inter_mi[cr * mc + cc].mvs[0];
        let diff = (i64::from(cmv[0]) - i64::from(mv0[0])).abs()
            + (i64::from(cmv[1]) - i64::from(mv0[1])).abs();
        let valid = diff <= i64::from(threshold);
        num_scanned += 1;
        if !valid && num_scanned > 1 {
            return;
        }
        cands[num_samples] = [mid_y * 8, mid_x * 8, mid_y * 8 + cmv[0], mid_x * 8 + cmv[1]];
        if valid {
            num_samples += 1;
        }
    };

    let mut do_tl = true;
    let mut do_tr = true;
    if avail_u {
        let src_sz = usize::from(ctx.mi[(ctx.mi_row - 1) * mc + ctx.mi_col].mi_size);
        let src_w = usize::from(t::NUM_4X4_BLOCKS_WIDE[src_sz]);
        if w4 <= src_w {
            let col_off = -((ctx.mi_col & (src_w - 1)) as isize);
            if col_off < 0 {
                do_tl = false;
            }
            if col_off + (src_w as isize) > w4 as isize {
                do_tr = false;
            }
            add_sample(-1, 0);
        } else {
            let mut i = 0usize;
            let end = w4.min(mc - ctx.mi_col);
            while i < end {
                let sz = usize::from(ctx.mi[(ctx.mi_row - 1) * mc + ctx.mi_col + i].mi_size);
                let step = w4.min(usize::from(t::NUM_4X4_BLOCKS_WIDE[sz]));
                add_sample(-1, i as isize);
                i += step;
            }
        }
    }
    if avail_l {
        let src_sz = usize::from(ctx.mi[ctx.mi_row * mc + (ctx.mi_col - 1)].mi_size);
        let src_h = usize::from(t::NUM_4X4_BLOCKS_HIGH[src_sz]);
        if h4 <= src_h {
            let row_off = -((ctx.mi_row & (src_h - 1)) as isize);
            if row_off < 0 {
                do_tl = false;
            }
            add_sample(0, -1);
        } else {
            let mut i = 0usize;
            let end = h4.min(mr - ctx.mi_row);
            while i < end {
                let sz = usize::from(ctx.mi[(ctx.mi_row + i) * mc + (ctx.mi_col - 1)].mi_size);
                let step = h4.min(usize::from(t::NUM_4X4_BLOCKS_HIGH[sz]));
                add_sample(i as isize, -1);
                i += step;
            }
        }
    }
    if do_tl {
        add_sample(-1, -1);
    }
    if do_tr && w4.max(h4) <= 16 {
        add_sample(-1, w4 as isize);
    }
    if num_samples == 0 && num_scanned > 0 {
        num_samples = 1;
    }
    (num_samples, cands)
}

/// AV1 §7.11.3.7 `resolve_divisor(d)` (`d != 0`).
fn resolve_divisor(d: i64) -> (i32, i64) {
    let ad = d.unsigned_abs();
    let n = 63 - ad.leading_zeros();
    let e = ad - (1u64 << n);
    let f = if n > DIV_LUT_BITS {
        let sh = n - DIV_LUT_BITS;
        ((e + (1u64 << (sh - 1))) >> sh) as usize
    } else {
        (e << (DIV_LUT_BITS - n)) as usize
    };
    let div_shift = (n as i32) + DIV_LUT_PREC_BITS;
    let lut = i64::from(t::DIV_LUT[f]);
    (div_shift, if d < 0 { -lut } else { lut })
}

#[derive(Clone, Copy)]
pub(super) struct ShearParams {
    pub(super) alpha: i32,
    pub(super) beta: i32,
    pub(super) gamma: i32,
    pub(super) delta: i32,
}

/// AV1 §7.11.3.6 `setup_shear(warpParams)`. Returns `None` if `warpValid == 0`.
pub(super) fn setup_shear(wp: &[i32; 6]) -> Option<ShearParams> {
    if wp[2] == 0 {
        return None;
    }
    let one = 1i64 << WARPEDMODEL_PREC_BITS;
    let alpha0 = (i64::from(wp[2]) - one).clamp(-32768, 32767);
    let beta0 = i64::from(wp[3]).clamp(-32768, 32767);
    let (div_shift, div_factor) = resolve_divisor(i64::from(wp[2]));
    let ds = div_shift as u32;
    let df = i128::from(div_factor);
    let v = i128::from(wp[4]) << WARPEDMODEL_PREC_BITS;
    let gamma0 = round2_signed_i128(v * df, ds).clamp(-32768, 32767) as i64;
    let w = i128::from(wp[3]) * i128::from(wp[4]);
    let delta0 = (i128::from(wp[5]) - round2_signed_i128(w * df, ds) - i128::from(one))
        .clamp(-32768, 32767) as i64;

    let red =
        |x: i64| (round2_signed_i64(x, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS) as i32;
    let alpha = red(alpha0);
    let beta = red(beta0);
    let gamma = red(gamma0);
    let delta = red(delta0);
    let lim = 1i32 << WARPEDMODEL_PREC_BITS;
    if 4 * alpha.abs() + 7 * beta.abs() >= lim || 4 * gamma.abs() + 4 * delta.abs() >= lim {
        return None;
    }
    Some(ShearParams {
        alpha,
        beta,
        gamma,
        delta,
    })
}

/// AV1 §7.11.3.8 `warp_estimation()`. Returns `None` if `LocalValid == 0`.
pub(super) fn warp_estimation(
    pos: (usize, usize, u8),
    mv0: Mv,
    cands: &[[i32; 4]],
) -> Option<[i32; 6]> {
    let (mi_row, mi_col, mi_size) = pos;
    let w4 = i64::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(mi_size)]);
    let h4 = i64::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(mi_size)]);
    let mid_y = (mi_row as i64) * 4 + h4 * 2 - 1;
    let mid_x = (mi_col as i64) * 4 + w4 * 2 - 1;
    let suy = mid_y * 8;
    let sux = mid_x * 8;
    let duy = suy + i64::from(mv0[0]);
    let dux = sux + i64::from(mv0[1]);

    let ls_prod = |a: i64, b: i64| ((a * b) >> 2) + (a + b);
    let (mut a00, mut a01, mut a11) = (0i64, 0i64, 0i64);
    let (mut bx0, mut bx1, mut by0, mut by1) = (0i64, 0i64, 0i64, 0i64);
    for c in cands {
        let sy = i64::from(c[0]) - suy;
        let sx = i64::from(c[1]) - sux;
        let dy = i64::from(c[2]) - duy;
        let dx = i64::from(c[3]) - dux;
        if (sx - dx).abs() < LS_MV_MAX && (sy - dy).abs() < LS_MV_MAX {
            a00 += ls_prod(sx, sx) + 8;
            a01 += ls_prod(sx, sy) + 4;
            a11 += ls_prod(sy, sy) + 8;
            bx0 += ls_prod(sx, dx) + 8;
            bx1 += ls_prod(sy, dx) + 4;
            by0 += ls_prod(sx, dy) + 4;
            by1 += ls_prod(sy, dy) + 8;
        }
    }
    let det = a00 * a11 - a01 * a01;
    if det == 0 {
        return None;
    }
    let (mut div_shift, mut div_factor) = resolve_divisor(det);
    div_shift -= WARPEDMODEL_PREC_BITS as i32;
    if div_shift < 0 {
        div_factor <<= (-div_shift) as u32;
        div_shift = 0;
    }
    let ds = div_shift as u32;
    let df = i128::from(div_factor);
    let one = 1i64 << WARPEDMODEL_PREC_BITS;
    let nd_lim = WARPEDMODEL_NONDIAGAFFINE_CLAMP - 1;
    let nondiag = |v: i128| {
        round2_signed_i128(v * df, ds).clamp(i128::from(-nd_lim), i128::from(nd_lim)) as i32
    };
    let diag = |v: i128| {
        round2_signed_i128(v * df, ds).clamp(i128::from(one - nd_lim), i128::from(one + nd_lim))
            as i32
    };
    let (a00, a01, a11) = (i128::from(a00), i128::from(a01), i128::from(a11));
    let (bx0, bx1, by0, by1) = (
        i128::from(bx0),
        i128::from(bx1),
        i128::from(by0),
        i128::from(by1),
    );
    let p2 = diag(a11 * bx0 - a01 * bx1);
    let p3 = nondiag(-a01 * bx0 + a00 * bx1);
    let p4 = nondiag(a11 * by0 - a01 * by1);
    let p5 = diag(-a01 * by0 + a00 * by1);

    let mvx = i64::from(mv0[1]);
    let mvy = i64::from(mv0[0]);
    let vx = mvx * (1i64 << (WARPEDMODEL_PREC_BITS - 3))
        - (mid_x * (i64::from(p2) - one) + mid_y * i64::from(p3));
    let vy = mvy * (1i64 << (WARPEDMODEL_PREC_BITS - 3))
        - (mid_x * i64::from(p4) + mid_y * (i64::from(p5) - one));
    let p0 = vx.clamp(-WARPEDMODEL_TRANS_CLAMP, WARPEDMODEL_TRANS_CLAMP - 1) as i32;
    let p1 = vy.clamp(-WARPEDMODEL_TRANS_CLAMP, WARPEDMODEL_TRANS_CLAMP - 1) as i32;
    Some([p0, p1, p2, p3, p4, p5])
}
