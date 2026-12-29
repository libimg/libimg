//! AV1 §7.11.3 inter prediction: MV scaling, 8-tap/4-tap subpel filtering
//! (incl. IntraBC), global & local warp, compound blending (`AVERAGE`,
//! `DISTANCE`, `WEDGE`, `DIFFWTD`, `INTRA`), and OBMC.

use super::super::av1_common::{clip1, round2_i32, round2_i64_wide, round2_signed_i64};
use super::super::av1_tables as t;
use super::filter::inter_rounding;
use super::mv::{ShearParams, setup_shear};
use super::obu::{
    EIGHTTAP, EIGHTTAP_SHARP, EIGHTTAP_SMOOTH, FrameHeader, INTRA_FRAME, LAST_FRAME,
    REFS_PER_FRAME, SequenceHeader, TRANSLATION, WARPEDMODEL_PREC_BITS,
};
use super::{
    BLOCK_8X8, COMPOUND_AVERAGE, COMPOUND_DIFFWTD, COMPOUND_DISTANCE, COMPOUND_INTRA,
    COMPOUND_WEDGE, FramePlanes, GLOBAL_GLOBALMV, GLOBALMV, II_H_PRED, II_SMOOTH_PRED, II_V_PRED,
    LOCALWARP, MiBase, MiInter, Mv, OBMC, PlaneRef, RefFrame, get_plane_residual_size,
};

const REF_SCALE_SHIFT: u32 = 14;
const SUBPEL_BITS: u32 = 4;
const SUBPEL_MASK: i64 = 15;
const SCALE_SUBPEL_BITS: u32 = 10;
const WARPEDPIXEL_PREC_SHIFTS: i32 = 1 << 6;
const WARPEDDIFF_PREC_BITS: u32 = 10;
const MASK_MASTER_SIZE: isize = 64;
const MAX_SB_SIZE: usize = 128;
const MAX_FRAME_DISTANCE: i32 = 31;

/// AV1 §5.11.27 `is_scaled(refFrame)`.
#[inline]
pub(super) fn is_scaled(fh: &FrameHeader, rf: &RefFrame) -> bool {
    let fw = i64::from(fh.frame_width);
    let fht = i64::from(fh.frame_height);
    let xs = ((i64::from(rf.meta.upscaled_width) << REF_SCALE_SHIFT) + fw / 2) / fw;
    let ys = ((i64::from(rf.meta.frame_height) << REF_SCALE_SHIFT) + fht / 2) / fht;
    let no_scale = 1i64 << REF_SCALE_SHIFT;
    xs != no_scale || ys != no_scale
}

/// AV1 §7.11.3.3 motion vector scaling -> `(startX, startY, stepX, stepY)`.
#[inline]
fn scale_mv(
    frame_wh: (u32, u32),
    ref_wh: (u32, u32),
    sub: (usize, usize),
    xy: (usize, usize),
    mv: Mv,
) -> (i64, i64, i64, i64) {
    let (fw, fht) = (i64::from(frame_wh.0), i64::from(frame_wh.1));
    let (rw, rh) = (i64::from(ref_wh.0), i64::from(ref_wh.1));
    let x_scale = ((rw << REF_SCALE_SHIFT) + fw / 2) / fw;
    let y_scale = ((rh << REF_SCALE_SHIFT) + fht / 2) / fht;
    let half = 1i64 << (SUBPEL_BITS - 1);
    let orig_x = ((xy.0 as i64) << SUBPEL_BITS) + ((2 * i64::from(mv[1])) >> sub.0) + half;
    let orig_y = ((xy.1 as i64) << SUBPEL_BITS) + ((2 * i64::from(mv[0])) >> sub.1) + half;
    let base_x = orig_x * x_scale - (half << REF_SCALE_SHIFT);
    let base_y = orig_y * y_scale - (half << REF_SCALE_SHIFT);
    let off = (1i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
    let sh = REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS;
    let start_x = round2_signed_i64(base_x, sh) + off;
    let start_y = round2_signed_i64(base_y, sh) + off;
    let step_x = round2_signed_i64(x_scale, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS);
    let step_y = round2_signed_i64(y_scale, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS);
    (start_x, start_y, step_x, step_y)
}

#[inline]
fn select_filter(f: u8, dim: usize) -> usize {
    if dim <= 4 {
        if f == EIGHTTAP || f == EIGHTTAP_SHARP {
            return 4;
        }
        if f == EIGHTTAP_SMOOTH {
            return 5;
        }
    }
    usize::from(f)
}

struct SubpelParams {
    stride: usize,
    last_x: i64,
    last_y: i64,
    start_x: i64,
    start_y: i64,
    step_x: i64,
    step_y: i64,
    w: usize,
    h: usize,
    filt_v: u8,
    filt_h: u8,
    round0: u32,
    round1: u32,
}

/// AV1 §7.11.3.4 `block_inter_prediction` using an 8-row (4 KiB) sliding ring buffer.
fn block_inter_pred(src: PlaneRef<'_>, p: &SubpelParams, out: &mut [i32]) {
    let fh_idx = select_filter(p.filt_h, p.w);
    let fv_idx = select_filter(p.filt_v, p.h);
    let y0 = p.start_y >> 10;
    let y_frac = p.start_y & 1023;

    // Fast path: unscaled integer-pel (phase 0 in both axes -> tap[3] = 128).
    if !cfg!(target_arch = "wasm32")
        && p.step_x == 1024
        && p.step_y == 1024
        && ((p.start_x >> 6) & SUBPEL_MASK) == 0
        && ((p.start_y >> 6) & SUBPEL_MASK) == 0
    {
        let x0 = p.start_x >> 10;
        let shift_up = 14 - p.round0 - p.round1;
        for r in 0..p.h {
            let sy = (y0 + r as i64).clamp(0, p.last_y) as usize * p.stride;
            let dst = &mut out[r * p.w..(r + 1) * p.w];
            for (c, cell) in dst.iter_mut().enumerate() {
                let sx = (x0 + c as i64).clamp(0, p.last_x) as usize;
                *cell = i32::from(src.get(sy + sx)) << shift_up;
            }
        }
        return;
    }

    let mut ring = [[0i32; MAX_SB_SIZE]; 8];
    let mut ring_tag = [i64::MIN; 8];
    let unscaled_x = p.step_x == 1024;
    let x_phase = ((p.start_x >> 6) & SUBPEL_MASK) as usize;
    let x_base = p.start_x >> 10;
    let h_taps_all = &t::SUBPEL_FILTERS[fh_idx];
    let v_taps_all = &t::SUBPEL_FILTERS[fv_idx];

    for r in 0..p.h {
        let py = y_frac + p.step_y * (r as i64);
        let ir0 = py >> 10;
        for k in 0..8i64 {
            let ir = ir0 + k;
            let slot = (ir & 7) as usize;
            if ring_tag[slot] == ir {
                continue;
            }
            ring_tag[slot] = ir;
            let sy = (y0 + ir - 3).clamp(0, p.last_y) as usize * p.stride;
            let row = &mut ring[slot];
            if unscaled_x {
                if x_phase == 0 {
                    let sh = 7 - p.round0;
                    for (c, cell) in row[..p.w].iter_mut().enumerate() {
                        let sx = (x_base + c as i64).clamp(0, p.last_x) as usize;
                        *cell = i32::from(src.get(sy + sx)) << sh;
                    }
                } else {
                    let ht = &h_taps_all[x_phase];
                    for (c, cell) in row[..p.w].iter_mut().enumerate() {
                        let px = x_base + c as i64 - 3;
                        let mut s = 0i32;
                        for (ti, &wt) in ht.iter().enumerate() {
                            if wt != 0 {
                                let sx = (px + ti as i64).clamp(0, p.last_x) as usize;
                                s += i32::from(wt) * i32::from(src.get(sy + sx));
                            }
                        }
                        *cell = round2_i32(s, p.round0);
                    }
                }
            } else {
                for (c, cell) in row[..p.w].iter_mut().enumerate() {
                    let px = p.start_x + p.step_x * (c as i64);
                    let ht = &h_taps_all[((px >> 6) & SUBPEL_MASK) as usize];
                    let xb = (px >> 10) - 3;
                    let mut s = 0i32;
                    for (ti, &wt) in ht.iter().enumerate() {
                        if wt != 0 {
                            let sx = (xb + ti as i64).clamp(0, p.last_x) as usize;
                            s += i32::from(wt) * i32::from(src.get(sy + sx));
                        }
                    }
                    *cell = round2_i32(s, p.round0);
                }
            }
        }
        let vt = &v_taps_all[((py >> 6) & SUBPEL_MASK) as usize];
        let dst = &mut out[r * p.w..(r + 1) * p.w];
        for (c, cell) in dst.iter_mut().enumerate() {
            let mut s = 0i32;
            for (ti, &wt) in vt.iter().enumerate() {
                if wt != 0 {
                    s += i32::from(wt) * ring[((ir0 + ti as i64) & 7) as usize][c];
                }
            }
            *cell = round2_i32(s, p.round1);
        }
    }
}

struct WarpBlockParams<'a> {
    stride: usize,
    last_x: i64,
    last_y: i64,
    sub_x: usize,
    sub_y: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    wp: &'a [i32; 6],
    shear: ShearParams,
    round0: u32,
    round1: u32,
}

/// AV1 §7.11.3.5 `block_warp` across all 8×8 sub-blocks of `(w, h)`.
fn block_warp_pred(src: PlaneRef<'_>, p: &WarpBlockParams<'_>, out: &mut [i32]) {
    let wp = p.wp;
    let sh = p.shear;
    let mask = (1i64 << WARPEDMODEL_PREC_BITS) - 1;
    let mut inter = [[0i32; 8]; 15];
    for i8 in 0..=((p.h - 1) >> 3) {
        let src_y = ((p.y + i8 * 8 + 4) << p.sub_y) as i64;
        let i1_end = 4isize.min((p.h as isize) - (i8 as isize) * 8 - 4);
        for j8 in 0..=((p.w - 1) >> 3) {
            let src_x = ((p.x + j8 * 8 + 4) << p.sub_x) as i64;
            let dst_x = i64::from(wp[2]) * src_x + i64::from(wp[3]) * src_y + i64::from(wp[0]);
            let dst_y = i64::from(wp[4]) * src_x + i64::from(wp[5]) * src_y + i64::from(wp[1]);
            let x4 = dst_x >> p.sub_x;
            let y4 = dst_y >> p.sub_y;
            let ix4 = x4 >> WARPEDMODEL_PREC_BITS;
            let sx4 = (x4 & mask) as i32;
            let iy4 = y4 >> WARPEDMODEL_PREC_BITS;
            let sy4 = (y4 & mask) as i32;

            for i1 in -7..8i32 {
                let ry = (iy4 + i64::from(i1)).clamp(0, p.last_y) as usize * p.stride;
                for i2 in -4..4i32 {
                    let sx = sx4 + sh.alpha * i2 + sh.beta * i1;
                    let offs = (round2_i32(sx, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS)
                        .clamp(0, 192) as usize;
                    let wf = &t::WARPED_FILTERS[offs];
                    let xb = ix4 + i64::from(i2) - 3;
                    let mut s = 0i32;
                    for (i3, &wt) in wf.iter().enumerate() {
                        let rx = (xb + i3 as i64).clamp(0, p.last_x) as usize;
                        s += i32::from(wt) * i32::from(src.get(ry + rx));
                    }
                    inter[(i1 + 7) as usize][(i2 + 4) as usize] = round2_i32(s, p.round0);
                }
            }

            let i2_end = 4isize.min((p.w as isize) - (j8 as isize) * 8 - 4);
            for i1 in -4..i1_end {
                let oy = i8 * 8 + (i1 + 4) as usize;
                for i2 in -4..i2_end {
                    let sy = sy4 + sh.gamma * (i2 as i32) + sh.delta * (i1 as i32);
                    let offs = (round2_i32(sy, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS)
                        .clamp(0, 192) as usize;
                    let wf = &t::WARPED_FILTERS[offs];
                    let mut s = 0i32;
                    for (i3, &wt) in wf.iter().enumerate() {
                        s += i32::from(wt) * inter[(i1 + 4) as usize + i3][(i2 + 4) as usize];
                    }
                    let ox = j8 * 8 + (i2 + 4) as usize;
                    out[oy * p.w + ox] = round2_i32(s, p.round1);
                }
            }
        }
    }
}

/// Evaluate AV1 §7.11.3.11 `MasterMask[dir][i][j]` on the fly (zero `.rodata` bloat).
#[inline]
fn master_mask_oblique63(i: isize, j: isize) -> u8 {
    let pair = i >> 1;
    if (i & 1) == 0 {
        let shift = MASK_MASTER_SIZE / 4 - pair;
        t::WEDGE_MASTER_OBLIQUE_EVEN[(j - shift).clamp(0, MASK_MASTER_SIZE - 1) as usize]
    } else {
        let shift = MASK_MASTER_SIZE / 4 - pair - 1;
        t::WEDGE_MASTER_OBLIQUE_ODD[(j - shift).clamp(0, MASK_MASTER_SIZE - 1) as usize]
    }
}

#[inline]
fn master_mask(dir: u8, i: isize, j: isize) -> u8 {
    match dir {
        0 => t::WEDGE_MASTER_VERTICAL[i as usize], // WEDGE_HORIZONTAL
        1 => t::WEDGE_MASTER_VERTICAL[j as usize], // WEDGE_VERTICAL
        2 => master_mask_oblique63(j, i),          // WEDGE_OBLIQUE27
        3 => master_mask_oblique63(i, j),          // WEDGE_OBLIQUE63
        4 => 64 - master_mask_oblique63(i, MASK_MASTER_SIZE - 1 - j), // WEDGE_OBLIQUE117
        _ => 64 - master_mask_oblique63(j, MASK_MASTER_SIZE - 1 - i), // WEDGE_OBLIQUE153
    }
}

fn fill_wedge_mask(
    mask: &mut [u8],
    mi_size: u8,
    wedge_index: u8,
    wedge_sign: bool,
    w: usize,
    h: usize,
) {
    let w4 = t::NUM_4X4_BLOCKS_WIDE[usize::from(mi_size)];
    let h4 = t::NUM_4X4_BLOCKS_HIGH[usize::from(mi_size)];
    let shape = if h4 > w4 {
        0
    } else if h4 < w4 {
        1
    } else {
        2
    };
    let cb = t::WEDGE_CODEBOOK[shape][usize::from(wedge_index)];
    let dir = cb[0];
    let xoff = MASK_MASTER_SIZE / 2 - (((usize::from(cb[1]) * w) >> 3) as isize);
    let yoff = MASK_MASTER_SIZE / 2 - (((usize::from(cb[2]) * h) >> 3) as isize);
    let mut sum = 0usize;
    for i in 0..w {
        sum += usize::from(master_mask(dir, yoff, xoff + i as isize));
    }
    for i in 1..h {
        sum += usize::from(master_mask(dir, yoff + i as isize, xoff));
    }
    let denom = w + h - 1;
    let avg = (sum + denom / 2) / denom;
    let flip_sign = avg < 32;
    let invert = wedge_sign != flip_sign;
    for i in 0..h {
        let row = &mut mask[i * w..(i + 1) * w];
        for (j, cell) in row.iter_mut().enumerate() {
            let m = master_mask(dir, yoff + i as isize, xoff + j as isize);
            *cell = if invert { 64 - m } else { m };
        }
    }
}

fn fill_diffwtd_mask(
    mask: &mut [u8],
    p0: &[i32],
    p1: &[i32],
    len: usize,
    shift: u32,
    mask_type: bool,
) {
    for i in 0..len {
        let d = round2_i32((p0[i] - p1[i]).abs(), shift);
        let m = (38 + d / 16).clamp(0, 64) as u8;
        mask[i] = if mask_type { 64 - m } else { m };
    }
}

fn fill_ii_mask(mask: &mut [u8], ii_mode: u8, w: usize, h: usize) {
    let scale = MAX_SB_SIZE / h.max(w);
    for i in 0..h {
        let row = &mut mask[i * w..(i + 1) * w];
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = match ii_mode {
                II_V_PRED => t::II_WEIGHTS_1D[i * scale],
                II_H_PRED => t::II_WEIGHTS_1D[j * scale],
                II_SMOOTH_PRED => t::II_WEIGHTS_1D[i.min(j) * scale],
                _ => 32,
            };
        }
    }
}

/// AV1 §7.11.3.15 distance weights `(FwdWeight, BckWeight)`.
fn distance_weights(seq: &SequenceHeader, fh: &FrameHeader, rfs: [i8; 2]) -> (i32, i32) {
    let dist0 = seq
        .get_relative_dist(fh.order_hints[rfs[0] as usize], fh.order_hint)
        .abs()
        .clamp(0, MAX_FRAME_DISTANCE);
    let dist1 = seq
        .get_relative_dist(fh.order_hints[rfs[1] as usize], fh.order_hint)
        .abs()
        .clamp(0, MAX_FRAME_DISTANCE);
    let d0 = dist1;
    let d1 = dist0;
    let order = usize::from(d0 <= d1);
    if d0 == 0 || d1 == 0 {
        return (
            i32::from(t::QUANT_DIST_LOOKUP[3][order]),
            i32::from(t::QUANT_DIST_LOOKUP[3][1 - order]),
        );
    }
    let mut idx = 3usize;
    for i in 0..3 {
        let c0 = i32::from(t::QUANT_DIST_WEIGHT[i][order]);
        let c1 = i32::from(t::QUANT_DIST_WEIGHT[i][1 - order]);
        if (order != 0 && d0 * c0 > d1 * c1) || (order == 0 && d0 * c0 < d1 * c1) {
            idx = i;
            break;
        }
    }
    (
        i32::from(t::QUANT_DIST_LOOKUP[idx][order]),
        i32::from(t::QUANT_DIST_LOOKUP[idx][1 - order]),
    )
}

#[inline]
fn obmc_mask(len: usize) -> &'static [u8] {
    match len {
        2 => &t::OBMC_MASK_2,
        4 => &t::OBMC_MASK_4,
        8 => &t::OBMC_MASK_8,
        16 => &t::OBMC_MASK_16,
        _ => &t::OBMC_MASK_32,
    }
}

/// Reusable scratch buffers for inter prediction (allocated lazily only for
/// inter/IntraBC frames via `LiveBudget`).
pub(super) struct InterScratch {
    pub(super) pred0: Vec<i32>,
    pub(super) pred1: Vec<i32>,
    pub(super) mask: Vec<u8>,
    pub(super) mask_stride: usize,
    pub(super) local_warp: Option<([i32; 6], ShearParams)>,
}

pub(super) struct InterPredCtx<'a> {
    pub(super) seq: &'a SequenceHeader,
    pub(super) fh: &'a FrameHeader,
    pub(super) refs: &'a [Option<&'a RefFrame>; REFS_PER_FRAME],
    pub(super) mi: &'a [MiBase],
    pub(super) inter_mi: &'a [MiInter],
    pub(super) mi_row: usize,
    pub(super) mi_col: usize,
    pub(super) mi_size: u8,
    pub(super) avail_u: bool,
    pub(super) avail_l: bool,
    pub(super) y_mode: u8,
    pub(super) motion_mode: u8,
    pub(super) compound_type: u8,
    pub(super) use_intrabc: bool,
    pub(super) is_inter_intra: bool,
    pub(super) interintra_mode: u8,
    pub(super) wedge_interintra: bool,
    pub(super) wedge_index: u8,
    pub(super) wedge_sign: bool,
    pub(super) mask_type: bool,
}

pub(super) struct InterPredTarget {
    pub(super) plane: usize,
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) cand_row: usize,
    pub(super) cand_col: usize,
}

/// AV1 §7.11.3 `predict_inter`.
pub(super) fn predict_inter(
    curr: &mut FramePlanes,
    ctx: &InterPredCtx<'_>,
    tgt: &InterPredTarget,
    scratch: &mut InterScratch,
) {
    let fh = ctx.fh;
    let seq = ctx.seq;
    let bd = seq.color.bit_depth;
    let sx = usize::from(seq.color.subsampling_x);
    let sy = usize::from(seq.color.subsampling_y);
    let (sub_x, sub_y) = if tgt.plane == 0 { (0, 0) } else { (sx, sy) };
    let cand = ctx.inter_mi[tgt.cand_row * fh.mi_cols + tgt.cand_col];
    let is_comp = cand.ref_frames[1] > INTRA_FRAME;
    let (r0, r1, post) = inter_rounding(bd, is_comp);
    let (w, h) = (tgt.w, tgt.h);
    let len = w * h;

    let num_lists = if is_comp { 2 } else { 1 };
    for list in 0..num_lists {
        let out = if list == 0 {
            &mut scratch.pred0[..len]
        } else {
            &mut scratch.pred1[..len]
        };
        let rf_id = cand.ref_frames[list];
        let mv = cand.mvs[list];
        if ctx.use_intrabc {
            let (start_x, start_y, step_x, step_y) = scale_mv(
                (fh.frame_width, fh.frame_height),
                (fh.upscaled_width, fh.frame_height),
                (sub_x, sub_y),
                (tgt.x, tgt.y),
                mv,
            );
            let (src, stride) = curr.plane(tgt.plane);
            let last_x = (((fh.mi_cols * 4 + sub_x) >> sub_x) - 1) as i64;
            let last_y = (((fh.mi_rows * 4 + sub_y) >> sub_y) - 1) as i64;
            block_inter_pred(
                src,
                &SubpelParams {
                    stride,
                    last_x,
                    last_y,
                    start_x,
                    start_y,
                    step_x,
                    step_y,
                    w,
                    h,
                    filt_v: cand.interp_filters[0],
                    filt_h: cand.interp_filters[1],
                    round0: r0,
                    round1: r1,
                },
                out,
            );
            continue;
        }

        let Some(rf) = ctx.refs[(rf_id - LAST_FRAME) as usize] else {
            out.fill(0);
            continue;
        };
        let (src, stride) = rf.planes.plane(tgt.plane);
        let last_x = (((rf.meta.upscaled_width as usize + sub_x) >> sub_x) - 1) as i64;
        let last_y = (((rf.meta.frame_height as usize + sub_y) >> sub_y) - 1) as i64;

        let warp_choice = if w >= 8 && h >= 8 && !fh.force_integer_mv {
            if ctx.motion_mode == LOCALWARP
                && let Some((wp, sh)) = scratch.local_warp
            {
                Some((wp, sh))
            } else if (ctx.y_mode == GLOBALMV || ctx.y_mode == GLOBAL_GLOBALMV)
                && fh.gm_type[rf_id as usize] > TRANSLATION
                && !is_scaled(fh, rf)
                && let Some(sh) = setup_shear(&fh.gm_params[rf_id as usize])
            {
                Some((fh.gm_params[rf_id as usize], sh))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((wp, shear)) = warp_choice {
            block_warp_pred(
                src,
                &WarpBlockParams {
                    stride,
                    last_x,
                    last_y,
                    sub_x,
                    sub_y,
                    x: tgt.x,
                    y: tgt.y,
                    w,
                    h,
                    wp: &wp,
                    shear,
                    round0: r0,
                    round1: r1,
                },
                out,
            );
        } else {
            let (start_x, start_y, step_x, step_y) = scale_mv(
                (fh.frame_width, fh.frame_height),
                (rf.meta.upscaled_width, rf.meta.frame_height),
                (sub_x, sub_y),
                (tgt.x, tgt.y),
                mv,
            );
            block_inter_pred(
                src,
                &SubpelParams {
                    stride,
                    last_x,
                    last_y,
                    start_x,
                    start_y,
                    step_x,
                    step_y,
                    w,
                    h,
                    filt_v: cand.interp_filters[0],
                    filt_h: cand.interp_filters[1],
                    round0: r0,
                    round1: r1,
                },
                out,
            );
        }
    }

    // Prepare Mask when needed.
    if ctx.compound_type == COMPOUND_WEDGE && tgt.plane == 0 {
        fill_wedge_mask(
            &mut scratch.mask[..len],
            ctx.mi_size,
            ctx.wedge_index,
            ctx.wedge_sign,
            w,
            h,
        );
        scratch.mask_stride = w;
    } else if ctx.compound_type == COMPOUND_INTRA {
        fill_ii_mask(&mut scratch.mask[..len], ctx.interintra_mode, w, h);
        scratch.mask_stride = w;
    } else if ctx.compound_type == COMPOUND_DIFFWTD && tgt.plane == 0 {
        fill_diffwtd_mask(
            &mut scratch.mask[..len],
            &scratch.pred0[..len],
            &scratch.pred1[..len],
            len,
            u32::from(bd - 8) + post,
            ctx.mask_type,
        );
        scratch.mask_stride = w;
    }

    // Blend into CurrFrame[plane].
    let (mut dst, dstride) = curr.plane_mut(tgt.plane);
    let mut row_buf = [0u16; MAX_SB_SIZE];
    if !is_comp && !ctx.is_inter_intra {
        for i in 0..h {
            let p0 = &scratch.pred0[i * w..(i + 1) * w];
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                *out = clip1(p0[j], bd);
            }
            dst.write_row((tgt.y + i) * dstride + tgt.x, &row_buf[..w]);
        }
    } else if ctx.compound_type == COMPOUND_AVERAGE {
        let sh = 1 + post;
        for i in 0..h {
            let p0 = &scratch.pred0[i * w..(i + 1) * w];
            let p1 = &scratch.pred1[i * w..(i + 1) * w];
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                *out = clip1(round2_i32(p0[j] + p1[j], sh), bd);
            }
            dst.write_row((tgt.y + i) * dstride + tgt.x, &row_buf[..w]);
        }
    } else if ctx.compound_type == COMPOUND_DISTANCE {
        let (fw, bw) = distance_weights(seq, fh, cand.ref_frames);
        let sh = 4 + post;
        for i in 0..h {
            let p0 = &scratch.pred0[i * w..(i + 1) * w];
            let p1 = &scratch.pred1[i * w..(i + 1) * w];
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                let v = i64::from(fw) * i64::from(p0[j]) + i64::from(bw) * i64::from(p1[j]);
                *out = clip1(round2_i64_wide(v, sh) as i32, bd);
            }
            dst.write_row((tgt.y + i) * dstride + tgt.x, &row_buf[..w]);
        }
    } else {
        // §7.11.3.14 mask blend.
        let ms = scratch.mask_stride;
        let direct_mask =
            (sub_x == 0 && sub_y == 0) || (ctx.is_inter_intra && !ctx.wedge_interintra);
        for i in 0..h {
            let drow = (tgt.y + i) * dstride + tgt.x;
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                let m = if direct_mask {
                    i32::from(scratch.mask[i * ms + j])
                } else if sub_x != 0 && sub_y == 0 {
                    round2_i32(
                        i32::from(scratch.mask[i * ms + 2 * j])
                            + i32::from(scratch.mask[i * ms + 2 * j + 1]),
                        1,
                    )
                } else if sub_x == 0 {
                    round2_i32(
                        i32::from(scratch.mask[2 * i * ms + j])
                            + i32::from(scratch.mask[(2 * i + 1) * ms + j]),
                        1,
                    )
                } else {
                    round2_i32(
                        i32::from(scratch.mask[2 * i * ms + 2 * j])
                            + i32::from(scratch.mask[2 * i * ms + 2 * j + 1])
                            + i32::from(scratch.mask[(2 * i + 1) * ms + 2 * j])
                            + i32::from(scratch.mask[(2 * i + 1) * ms + 2 * j + 1]),
                        2,
                    )
                };
                if ctx.is_inter_intra {
                    let p0 = i32::from(clip1(round2_i32(scratch.pred0[i * w + j], post), bd));
                    let p1 = i32::from(dst.get(drow + j));
                    *out = round2_i32(m * p1 + (64 - m) * p0, 6) as u16;
                } else {
                    let p0 = i64::from(scratch.pred0[i * w + j]);
                    let p1 = i64::from(scratch.pred1[i * w + j]);
                    let mi64 = i64::from(m);
                    let v = round2_i64_wide(mi64 * p0 + (64 - mi64) * p1, 6 + post) as i32;
                    *out = clip1(v, bd);
                }
            }
            dst.write_row(drow, &row_buf[..w]);
        }
    }

    if ctx.motion_mode == OBMC {
        apply_obmc(curr, ctx, tgt.plane, (w, h), (r0, r1), &mut scratch.pred0);
    }
}

/// AV1 §7.11.3.9–7.11.3.10 overlapped motion compensation.
fn apply_obmc(
    curr: &mut FramePlanes,
    ctx: &InterPredCtx<'_>,
    plane: usize,
    wh: (usize, usize),
    rounds: (u32, u32),
    obmc_buf: &mut [i32],
) {
    let (w, h) = wh;
    let (r0, r1) = rounds;
    let fh = ctx.fh;
    let seq = ctx.seq;
    let bd = seq.color.bit_depth;
    let sx = usize::from(seq.color.subsampling_x);
    let sy = usize::from(seq.color.subsampling_y);
    let (sub_x, sub_y) = if plane == 0 { (0, 0) } else { (sx, sy) };
    let mc = fh.mi_cols;

    let mut blend_one =
        |pass: usize, xy4: (usize, usize), cand_rc: (usize, usize), pwh: (usize, usize)| {
            let (pw, ph) = pwh;
            let cand = ctx.inter_mi[cand_rc.0 * mc + cand_rc.1];
            let Some(rf) = ctx.refs[(cand.ref_frames[0] - LAST_FRAME) as usize] else {
                return;
            };
            let px = (xy4.0 * 4) >> sub_x;
            let py = (xy4.1 * 4) >> sub_y;
            let (start_x, start_y, step_x, step_y) = scale_mv(
                (fh.frame_width, fh.frame_height),
                (rf.meta.upscaled_width, rf.meta.frame_height),
                (sub_x, sub_y),
                (px, py),
                cand.mvs[0],
            );
            let (src, stride) = rf.planes.plane(plane);
            let last_x = (((rf.meta.upscaled_width as usize + sub_x) >> sub_x) - 1) as i64;
            let last_y = (((rf.meta.frame_height as usize + sub_y) >> sub_y) - 1) as i64;
            block_inter_pred(
                src,
                &SubpelParams {
                    stride,
                    last_x,
                    last_y,
                    start_x,
                    start_y,
                    step_x,
                    step_y,
                    w: pw,
                    h: ph,
                    filt_v: cand.interp_filters[0],
                    filt_h: cand.interp_filters[1],
                    round0: r0,
                    round1: r1,
                },
                &mut obmc_buf[..pw * ph],
            );
            let mask = obmc_mask(if pass == 0 { ph } else { pw });
            let (mut dst, dstride) = curr.plane_mut(plane);
            for i in 0..ph {
                let drow = (py + i) * dstride + px;
                for j in 0..pw {
                    let m = i32::from(mask[if pass == 0 { i } else { j }]);
                    let op = i32::from(clip1(obmc_buf[i * pw + j], bd));
                    let cur = i32::from(dst.get(drow + j));
                    dst.set(drow + j, round2_i32(m * cur + (64 - m) * op, 6) as u16);
                }
            }
        };

    if ctx.avail_u && get_plane_residual_size(ctx.mi_size, plane, sx, sy) >= BLOCK_8X8 {
        let w4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(ctx.mi_size)]);
        let mut x4 = ctx.mi_col;
        let mut cnt = 0usize;
        let limit = 4.min(usize::from(t::MI_WIDTH_LOG2[usize::from(ctx.mi_size)]));
        let end = mc.min(ctx.mi_col + w4);
        while cnt < limit && x4 < end {
            let cr = ctx.mi_row - 1;
            let cc = x4 | 1;
            let csz = usize::from(ctx.mi[cr * mc + cc].mi_size);
            let step4 = usize::from(t::NUM_4X4_BLOCKS_WIDE[csz]).clamp(2, 16);
            if ctx.inter_mi[cr * mc + cc].ref_frames[0] > INTRA_FRAME {
                cnt += 1;
                let pw = w.min((step4 * 4) >> sub_x);
                let ph = (h >> 1).min(32 >> sub_y);
                blend_one(0, (x4, ctx.mi_row), (cr, cc), (pw, ph));
            }
            x4 += step4;
        }
    }

    if ctx.avail_l {
        let h4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(ctx.mi_size)]);
        let mut y4 = ctx.mi_row;
        let mut cnt = 0usize;
        let limit = 4.min(usize::from(t::MI_HEIGHT_LOG2[usize::from(ctx.mi_size)]));
        let end = fh.mi_rows.min(ctx.mi_row + h4);
        while cnt < limit && y4 < end {
            let cr = y4 | 1;
            let cc = ctx.mi_col - 1;
            let csz = usize::from(ctx.mi[cr * mc + cc].mi_size);
            let step4 = usize::from(t::NUM_4X4_BLOCKS_HIGH[csz]).clamp(2, 16);
            if ctx.inter_mi[cr * mc + cc].ref_frames[0] > INTRA_FRAME {
                cnt += 1;
                let pw = (w >> 1).min(32 >> sub_x);
                let ph = h.min((step4 * 4) >> sub_y);
                blend_one(1, (ctx.mi_col, y4), (cr, cc), (pw, ph));
            }
            y4 += step4;
        }
    }
}
