//! AV1 §7.14 deblocking loop filter, §7.15 CDEF, §7.16 superres upscaling,
//! §7.17 loop restoration (Wiener & self-guided), and §7.18.3 film grain
//! synthesis.

use libimg_core::{ImgError, ImgResult};

use super::super::av1_common::{LiveBudget, clip1, floor_log2, round2_i32, round2_i64_wide};
use super::super::av1_tables as t;
use super::obu::{
    FilmGrainParams, FrameHeader, INTRA_FRAME, RESTORE_NONE, RESTORE_SGRPROJ, RESTORE_WIENER,
    SEG_LVL_ALT_LF_Y_V, SequenceHeader,
};
use super::{
    FramePlanes, GLOBAL_GLOBALMV, GLOBALMV, LrUnit, MI_FLAG_SKIP, MiBase, MiInter, NEARESTMV,
    PlaneMut, PlaneRef, get_plane_residual_size,
};

const MI_SIZE: usize = 4;
const MAX_LOOP_FILTER: i32 = 63;
const FILTER_BITS: u32 = 7;

const SUPERRES_FILTER_TAPS: usize = 8;
const SUPERRES_FILTER_OFFSET: i64 = 3;
const SUPERRES_SCALE_BITS: u32 = 14;
const SUPERRES_SCALE_MASK: i64 = (1 << 14) - 1;
const SUPERRES_EXTRA_BITS: u32 = 8;

const SGRPROJ_PRJ_BITS: u32 = 7;
const SGRPROJ_RST_BITS: u32 = 4;
const SGRPROJ_MTABLE_BITS: u32 = 20;
const SGRPROJ_RECIP_BITS: u32 = 12;
const SGRPROJ_SGR_BITS: u32 = 8;

/// AV1 §7.11.3.2 rounding variables `(InterRound0, InterRound1, InterPostRound)`.
#[inline]
pub(super) const fn inter_rounding(bit_depth: u8, is_compound: bool) -> (u32, u32, u32) {
    let mut r0 = 3u32;
    let mut r1 = if is_compound { 7 } else { 11 };
    if bit_depth == 12 {
        r0 += 2;
        if !is_compound {
            r1 -= 2;
        }
    }
    let post = 2 * FILTER_BITS - (r0 + r1);
    (r0, r1, post)
}

/// AV1 §5.11.57 `count_units_in_frame(unitSize, frameSize)`.
#[inline]
pub(super) const fn count_units_in_frame(unit_size: usize, frame_size: usize) -> usize {
    let n = (frame_size + (unit_size >> 1)) / unit_size;
    if n == 0 { 1 } else { n }
}

// ============================================================================
// §7.14 Deblocking loop filter
// ============================================================================

pub(super) struct LoopFilterCtx<'a> {
    pub(super) seq: &'a SequenceHeader,
    pub(super) fh: &'a FrameHeader,
    pub(super) mi: &'a [MiBase],
    pub(super) inter_mi: &'a [MiInter],
    pub(super) delta_lfs: &'a [[i8; 4]],
    pub(super) simd: bool,
}

impl LoopFilterCtx<'_> {
    #[inline]
    fn ref0(&self, idx: usize) -> i8 {
        if self.inter_mi.is_empty() {
            INTRA_FRAME
        } else {
            self.inter_mi[idx].ref_frames[0]
        }
    }

    #[inline]
    fn lf_tx_sz(&self, plane: usize, row: usize, col: usize, sub_x: usize, sub_y: usize) -> u8 {
        if plane == 0 {
            self.mi[row * self.fh.mi_cols + col].lf_tx_y
        } else {
            let r = (row >> sub_y) << sub_y;
            let c = (col >> sub_x) << sub_x;
            self.mi[r * self.fh.mi_cols + c].lf_tx_uv
        }
    }

    /// AV1 §7.14.4–7.14.5 adaptive filter strength `(lvl, limit, blimit, thresh)`.
    fn adaptive_strength(
        &self,
        row: usize,
        col: usize,
        plane: usize,
        pass: usize,
    ) -> (i32, i32, i32, i32) {
        let fh = self.fh;
        let idx = row * fh.mi_cols + col;
        let m = self.mi[idx];
        let seg = usize::from(m.seg_id);
        let rf = self.ref0(idx);
        let mode = m.y_mode;
        let mode_type =
            usize::from(mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV);
        let i = if plane == 0 { pass } else { plane + 1 };
        let delta_lf = if self.delta_lfs.is_empty() {
            0
        } else if fh.delta_lf_multi {
            i32::from(self.delta_lfs[idx][i])
        } else {
            i32::from(self.delta_lfs[idx][0])
        };
        let mut lvl = (delta_lf + i32::from(fh.loop_filter_level[i])).clamp(0, MAX_LOOP_FILTER);
        let feat = SEG_LVL_ALT_LF_Y_V + i;
        if fh.seg_feature_active(seg, feat) {
            lvl = (i32::from(fh.feature_data[seg][feat]) + lvl).clamp(0, MAX_LOOP_FILTER);
        }
        if fh.loop_filter_delta_enabled {
            let n_shift = (lvl >> 5) as u32;
            if rf <= INTRA_FRAME {
                lvl += i32::from(fh.loop_filter_ref_deltas[0]) << n_shift;
            } else {
                lvl += (i32::from(fh.loop_filter_ref_deltas[rf as usize]) << n_shift)
                    + (i32::from(fh.loop_filter_mode_deltas[mode_type]) << n_shift);
            }
            lvl = lvl.clamp(0, MAX_LOOP_FILTER);
        }
        let sharp = i32::from(fh.loop_filter_sharpness);
        let shift = if sharp > 4 {
            2
        } else if sharp > 0 {
            1
        } else {
            0
        };
        let limit = if sharp > 0 {
            (lvl >> shift).clamp(1, 9 - sharp)
        } else {
            (lvl >> shift).max(1)
        };
        let blimit = 2 * (lvl + 2) + limit;
        let thresh = lvl >> 4;
        (lvl, limit, blimit, thresh)
    }

    /// Precompute `(lvl, limit, blimit, thresh)` per segment (`0..8`) for intra
    /// frames without per-superblock `delta_lf`.
    fn intra_strength_lut(&self, plane: usize, pass: usize) -> [(i32, i32, i32, i32); 8] {
        let fh = self.fh;
        let i = if plane == 0 { pass } else { plane + 1 };
        let base = i32::from(fh.loop_filter_level[i]).clamp(0, MAX_LOOP_FILTER);
        let feat = SEG_LVL_ALT_LF_Y_V + i;
        let sharp = i32::from(fh.loop_filter_sharpness);
        let shift = if sharp > 4 {
            2
        } else if sharp > 0 {
            1
        } else {
            0
        };
        let mut lut = [(0, 0, 0, 0); 8];
        for (seg, slot) in lut.iter_mut().enumerate() {
            let mut lvl = base;
            if fh.seg_feature_active(seg, feat) {
                lvl = (i32::from(fh.feature_data[seg][feat]) + lvl).clamp(0, MAX_LOOP_FILTER);
            }
            if fh.loop_filter_delta_enabled {
                let n_shift = (lvl >> 5) as u32;
                lvl = (lvl + (i32::from(fh.loop_filter_ref_deltas[0]) << n_shift))
                    .clamp(0, MAX_LOOP_FILTER);
            }
            let limit = if sharp > 0 {
                (lvl >> shift).clamp(1, 9 - sharp)
            } else {
                (lvl >> shift).max(1)
            };
            *slot = (lvl, limit, 2 * (lvl + 2) + limit, lvl >> 4);
        }
        lut
    }
}

struct SampleFilterParams {
    is_chroma: bool,
    bit_depth: u8,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
    step: isize,
}

#[inline]
fn filter_sample(samples: &mut PlaneMut<'_>, base: isize, p: &SampleFilterParams) {
    let bd_shift = u32::from(p.bit_depth - 8);
    let step = p.step;
    let get = |s: &PlaneMut<'_>, k: isize| i32::from(s.get((base + k * step) as usize));

    let q0 = get(samples, 0);
    let q1 = get(samples, 1);
    let p0 = get(samples, -1);
    let p1 = get(samples, -2);

    let limit_bd = p.limit << bd_shift;
    let blimit_bd = p.blimit << bd_shift;
    if (p1 - p0).abs() > limit_bd
        || (q1 - q0).abs() > limit_bd
        || (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd
    {
        return;
    }

    let filter_len = if p.filter_size == 4 {
        4
    } else if p.is_chroma {
        6
    } else if p.filter_size == 8 {
        8
    } else {
        16
    };

    let (mut p2, mut q2, mut p3, mut q3) = (0, 0, 0, 0);
    if filter_len >= 6 {
        p2 = get(samples, -3);
        q2 = get(samples, 2);
        if (p2 - p1).abs() > limit_bd || (q2 - q1).abs() > limit_bd {
            return;
        }
    }
    if filter_len >= 8 {
        p3 = get(samples, -4);
        q3 = get(samples, 3);
        if (p3 - p2).abs() > limit_bd || (q3 - q2).abs() > limit_bd {
            return;
        }
    }

    let flat_thr = 1i32 << bd_shift;
    let flat1 = if p.filter_size >= 8 {
        let mut ok = (p1 - p0).abs() <= flat_thr
            && (q1 - q0).abs() <= flat_thr
            && (p2 - p0).abs() <= flat_thr
            && (q2 - q0).abs() <= flat_thr;
        if ok && filter_len >= 8 {
            ok = (p3 - p0).abs() <= flat_thr && (q3 - q0).abs() <= flat_thr;
        }
        ok
    } else {
        false
    };

    if p.filter_size == 4 || !flat1 {
        let thresh_bd = p.thresh << bd_shift;
        let hev = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
        let mid = 0x80i32 << bd_shift;
        let lo = -(1i32 << (p.bit_depth - 1));
        let hi = (1i32 << (p.bit_depth - 1)) - 1;
        let ps1 = p1 - mid;
        let ps0 = p0 - mid;
        let qs0 = q0 - mid;
        let qs1 = q1 - mid;
        let f0 = if hev { (ps1 - qs1).clamp(lo, hi) } else { 0 };
        let f = (f0 + 3 * (qs0 - ps0)).clamp(lo, hi);
        let f1 = (f + 4).clamp(lo, hi) >> 3;
        let f2 = (f + 3).clamp(lo, hi) >> 3;
        samples.set(base as usize, ((qs0 - f1).clamp(lo, hi) + mid) as u16);
        samples.set(
            (base - step) as usize,
            ((ps0 + f2).clamp(lo, hi) + mid) as u16,
        );
        if !hev {
            let fh = round2_i32(f1, 1);
            samples.set(
                (base + step) as usize,
                ((qs1 - fh).clamp(lo, hi) + mid) as u16,
            );
            samples.set(
                (base - 2 * step) as usize,
                ((ps1 + fh).clamp(lo, hi) + mid) as u16,
            );
        }
        return;
    }

    let (mut p4, mut p5, mut p6, mut q4, mut q5, mut q6) = (0, 0, 0, 0, 0, 0);
    let flat2 = if p.filter_size >= 16 {
        p6 = get(samples, -7);
        q6 = get(samples, 6);
        p5 = get(samples, -6);
        q5 = get(samples, 5);
        p4 = get(samples, -5);
        q4 = get(samples, 4);
        (p6 - p0).abs() <= flat_thr
            && (q6 - q0).abs() <= flat_thr
            && (p5 - p0).abs() <= flat_thr
            && (q5 - q0).abs() <= flat_thr
            && (p4 - p0).abs() <= flat_thr
            && (q4 - q0).abs() <= flat_thr
    } else {
        false
    };

    // Exact sliding-window / closed-form evaluation of AV1 §7.14.6.2 wide filter:
    // `acc(i) = sum_{j=-n..=n} s[clamp(i+j, -(n+1), n)] * (if |j| <= n2 { 2 } else { 1 })`.
    if p.filter_size == 8 || !flat2 {
        if p.is_chroma {
            // `n = 2, n2 = 1, log2_size = 3` (taps `[1, 2, 2, 2, 1]`, indices `-3..=2`).
            let o0 = (3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3;
            let o1 = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3;
            let o2 = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3;
            let o3 = (p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3;
            samples.set((base - 2 * step) as usize, o0 as u16);
            samples.set((base - step) as usize, o1 as u16);
            samples.set(base as usize, o2 as u16);
            samples.set((base + step) as usize, o3 as u16);
        } else {
            // `n = 3, n2 = 0, log2_size = 3` (taps `[1, 1, 1, 2, 1, 1, 1]`, indices `-4..=3`).
            let s0 = p3 + p2 + p1 + p0 + q0;
            let o0 = (2 * p3 + s0 + p2 + 4) >> 3;
            let o1 = (p3 + s0 + q1 + p1 + 4) >> 3;
            let o2 = (s0 + q1 + q2 + p0 + 4) >> 3;
            let s1 = p2 + p1 + p0 + q0 + q1 + q2 + q3;
            let o3 = (s1 + q0 + 4) >> 3;
            let o4 = (s1 - p2 + q3 + q1 + 4) >> 3;
            let o5 = (s1 - p2 - p1 + 2 * q3 + q2 + 4) >> 3;
            samples.set((base - 3 * step) as usize, o0 as u16);
            samples.set((base - 2 * step) as usize, o1 as u16);
            samples.set((base - step) as usize, o2 as u16);
            samples.set(base as usize, o3 as u16);
            samples.set((base + step) as usize, o4 as u16);
            samples.set((base + 2 * step) as usize, o5 as u16);
        }
    } else {
        // `n = 6, n2 = 1, log2_size = 4` (width-13 box + width-3 center, indices `-7..=6`).
        // `pad[k]` holds `s[clamp(k - 12, -7, 6)]` for `k in 0..24`.
        let pad = [
            p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6, q6, q6,
            q6, q6,
        ];
        let mut win = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
        let mut out = [0u16; 12];
        for k in 0..12 {
            let center = pad[k + 5] + pad[k + 6] + pad[k + 7];
            out[k] = ((win + center + 8) >> 4) as u16;
            if k < 11 {
                win += pad[k + 13] - pad[k];
            }
        }
        for (k, &v) in out.iter().enumerate() {
            samples.set((base + (k as isize - 6) * step) as usize, v);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct LpfEdgeU8 {
    limit: u8,
    blimit: u8,
    thresh: u8,
    filter_len: u8,
}

#[inline]
fn filter_sample_u8(plane: &mut [u8], base: usize, step: usize, e: LpfEdgeU8) {
    let p1 = i32::from(plane[base - 2 * step]);
    let p0 = i32::from(plane[base - step]);
    let q0 = i32::from(plane[base]);
    let q1 = i32::from(plane[base + step]);
    let limit = i32::from(e.limit);
    let blimit = i32::from(e.blimit);
    let dp10 = (p1 - p0).abs();
    let dq10 = (q1 - q0).abs();
    if dp10 > limit || dq10 > limit || (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > blimit {
        return;
    }
    let fl = e.filter_len;
    let (mut p2, mut q2, mut p3, mut q3) = (0, 0, 0, 0);
    if fl >= 6 {
        p2 = i32::from(plane[base - 3 * step]);
        q2 = i32::from(plane[base + 2 * step]);
        if (p2 - p1).abs() > limit || (q2 - q1).abs() > limit {
            return;
        }
    }
    if fl >= 8 {
        p3 = i32::from(plane[base - 4 * step]);
        q3 = i32::from(plane[base + 3 * step]);
        if (p3 - p2).abs() > limit || (q3 - q2).abs() > limit {
            return;
        }
    }
    let flat1 = if fl >= 6 {
        let ok = dp10 <= 1 && dq10 <= 1 && (p2 - p0).abs() <= 1 && (q2 - q0).abs() <= 1;
        if ok && fl >= 8 {
            (p3 - p0).abs() <= 1 && (q3 - q0).abs() <= 1
        } else {
            ok
        }
    } else {
        false
    };
    if !flat1 {
        let thresh = i32::from(e.thresh);
        let hev = dp10 > thresh || dq10 > thresh;
        let f0 = if hev { (p1 - q1).clamp(-128, 127) } else { 0 };
        let f = (f0 + 3 * (q0 - p0)).clamp(-128, 127);
        let f1 = (f + 4).clamp(-128, 127) >> 3;
        let f2 = (f + 3).clamp(-128, 127) >> 3;
        plane[base] = (q0 - f1).clamp(0, 255) as u8;
        plane[base - step] = (p0 + f2).clamp(0, 255) as u8;
        if !hev {
            let fh = (f1 + 1) >> 1;
            plane[base + step] = (q1 - fh).clamp(0, 255) as u8;
            plane[base - 2 * step] = (p1 + fh).clamp(0, 255) as u8;
        }
        return;
    }
    if fl == 6 {
        plane[base - 2 * step] = ((3 * p2 + 2 * p1 + 2 * p0 + q0 + 4) >> 3) as u8;
        plane[base - step] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
        plane[base] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
        plane[base + step] = ((p0 + 2 * q0 + 2 * q1 + 3 * q2 + 4) >> 3) as u8;
        return;
    }
    if fl == 16 {
        let p4 = i32::from(plane[base - 5 * step]);
        let p5 = i32::from(plane[base - 6 * step]);
        let p6 = i32::from(plane[base - 7 * step]);
        let q4 = i32::from(plane[base + 4 * step]);
        let q5 = i32::from(plane[base + 5 * step]);
        let q6 = i32::from(plane[base + 6 * step]);
        if (p6 - p0).abs() <= 1
            && (q6 - q0).abs() <= 1
            && (p5 - p0).abs() <= 1
            && (q5 - q0).abs() <= 1
            && (p4 - p0).abs() <= 1
            && (q4 - q0).abs() <= 1
        {
            let pad = [
                p6, p6, p6, p6, p6, p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, q6, q6,
                q6, q6, q6,
            ];
            let mut win = 6 * p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0;
            for k in 0..12 {
                let center = pad[k + 5] + pad[k + 6] + pad[k + 7];
                let idx = if k < 6 {
                    base - (6 - k) * step
                } else {
                    base + (k - 6) * step
                };
                plane[idx] = ((win + center + 8) >> 4) as u8;
                if k < 11 {
                    win += pad[k + 13] - pad[k];
                }
            }
            return;
        }
    }
    let s0 = p3 + p2 + p1 + p0 + q0;
    let s1 = p2 + p1 + p0 + q0 + q1 + q2 + q3;
    plane[base - 3 * step] = ((2 * p3 + s0 + p2 + 4) >> 3) as u8;
    plane[base - 2 * step] = ((p3 + s0 + q1 + p1 + 4) >> 3) as u8;
    plane[base - step] = ((s0 + q1 + q2 + p0 + 4) >> 3) as u8;
    plane[base] = ((s1 + q0 + 4) >> 3) as u8;
    plane[base + step] = ((s1 - p2 + q3 + q1 + 4) >> 3) as u8;
    plane[base + 2 * step] = ((s1 - p2 - p1 + 2 * q3 + q2 + 4) >> 3) as u8;
}

/// Auto-vectorizable branchless `N`-lane `i16` 4-tap AV1 loop filter core (100% bit-exact with
/// `filter_sample_u8`'s `!flat1` branch). `mask[i]` is `-1` for active lanes and `0` otherwise.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_core4_x<const N: usize>(
    p1: [i16; N],
    p0: [i16; N],
    q0: [i16; N],
    q1: [i16; N],
    mask: [i16; N],
    hev: [i16; N],
) -> ([u8; N], [u8; N], [u8; N], [u8; N]) {
    let mut op1 = [0u8; N];
    let mut op0 = [0u8; N];
    let mut oq0 = [0u8; N];
    let mut oq1 = [0u8; N];
    for i in 0..N {
        let f0 = (p1[i] - q1[i]).clamp(-128, 127) & hev[i];
        let f = (f0 + 3 * (q0[i] - p0[i])).clamp(-128, 127) & mask[i];
        let f1 = (f + 4).min(127) >> 3;
        let f2 = (f + 3).min(127) >> 3;
        let fh = ((f1 + 1) >> 1) & !hev[i];
        op1[i] = (p1[i] + fh).clamp(0, 255) as u8;
        op0[i] = (p0[i] + f2).clamp(0, 255) as u8;
        oq0[i] = (q0[i] - f1).clamp(0, 255) as u8;
        oq1[i] = (q1[i] - fh).clamp(0, 255) as u8;
    }
    (op1, op0, oq0, oq1)
}

#[cfg(not(target_arch = "wasm32"))]
type LpfTaps6<const N: usize> = ([i16; N], [i16; N], [i16; N], [i16; N], [i16; N], [i16; N]);
#[cfg(not(target_arch = "wasm32"))]
type LpfOut6<const N: usize> = ([u8; N], [u8; N], [u8; N], [u8; N], [u8; N], [u8; N]);

/// Auto-vectorizable branchless `N`-lane `i16` 6-tap flat blend over 4-tap `lpf_core4_x` output.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_blend_flat6_x<const N: usize>(
    taps: LpfTaps6<N>,
    flat: [i16; N],
    mut out: ([u8; N], [u8; N], [u8; N], [u8; N]),
) -> ([u8; N], [u8; N], [u8; N], [u8; N]) {
    let (p2, p1, p0, q0, q1, q2) = taps;
    for i in 0..N {
        let fm = flat[i] as u8;
        let fp1 = ((3 * p2[i] + 2 * p1[i] + 2 * p0[i] + q0[i] + 4) >> 3) as u8;
        let fp0 = ((p2[i] + 2 * p1[i] + 2 * p0[i] + 2 * q0[i] + q1[i] + 4) >> 3) as u8;
        let fq0 = ((p1[i] + 2 * p0[i] + 2 * q0[i] + 2 * q1[i] + q2[i] + 4) >> 3) as u8;
        let fq1 = ((p0[i] + 2 * q0[i] + 2 * q1[i] + 3 * q2[i] + 4) >> 3) as u8;
        out.0[i] = (out.0[i] & !fm) | (fp1 & fm);
        out.1[i] = (out.1[i] & !fm) | (fp0 & fm);
        out.2[i] = (out.2[i] & !fm) | (fq0 & fm);
        out.3[i] = (out.3[i] & !fm) | (fq1 & fm);
    }
    out
}

/// Auto-vectorizable branchless `N`-lane `i16` 8-tap flat blend over 4-tap `lpf_core4_x` output.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_blend_flat8_x<const N: usize>(
    outer: ([i16; N], [i16; N], [i16; N], [i16; N]),
    inner: ([i16; N], [i16; N], [i16; N], [i16; N]),
    flat: [i16; N],
    out4: ([u8; N], [u8; N], [u8; N], [u8; N]),
) -> LpfOut6<N> {
    let (p3, p2, q2, q3) = outer;
    let (p1, p0, q0, q1) = inner;
    let mut op2 = [0u8; N];
    let mut oq2 = [0u8; N];
    let (mut op1, mut op0, mut oq0, mut oq1) = out4;
    for i in 0..N {
        let fm = flat[i] as u8;
        let s0 = p3[i] + p2[i] + p1[i] + p0[i] + q0[i];
        let s1 = p2[i] + p1[i] + p0[i] + q0[i] + q1[i] + q2[i] + q3[i];
        let fp2 = ((2 * p3[i] + s0 + p2[i] + 4) >> 3) as u8;
        let fp1 = ((p3[i] + s0 + q1[i] + p1[i] + 4) >> 3) as u8;
        let fp0 = ((s0 + q1[i] + q2[i] + p0[i] + 4) >> 3) as u8;
        let fq0 = ((s1 + q0[i] + 4) >> 3) as u8;
        let fq1 = ((s1 - p2[i] + q3[i] + q1[i] + 4) >> 3) as u8;
        let fq2 = ((s1 - p2[i] - p1[i] + 2 * q3[i] + q2[i] + 4) >> 3) as u8;
        op2[i] = ((p2[i] as u8) & !fm) | (fp2 & fm);
        op1[i] = (op1[i] & !fm) | (fp1 & fm);
        op0[i] = (op0[i] & !fm) | (fp0 & fm);
        oq0[i] = (oq0[i] & !fm) | (fq0 & fm);
        oq1[i] = (oq1[i] & !fm) | (fq1 & fm);
        oq2[i] = ((q2[i] as u8) & !fm) | (fq2 & fm);
    }
    (op2, op1, op0, oq0, oq1, oq2)
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_h_chunk_u8<const N: usize>(buf: &mut [u8], base: usize, stride: usize, e: LpfEdgeU8) {
    let lim = i16::from(e.limit);
    let blim = i16::from(e.blimit);
    let thr = i16::from(e.thresh);
    let mut p1 = [0i16; N];
    let mut p0 = [0i16; N];
    let mut q0 = [0i16; N];
    let mut q1 = [0i16; N];
    {
        let rp1 = &buf[base - 2 * stride..][..N];
        let rp0 = &buf[base - stride..][..N];
        let rq0 = &buf[base..][..N];
        let rq1 = &buf[base + stride..][..N];
        for i in 0..N {
            p1[i] = i16::from(rp1[i]);
            p0[i] = i16::from(rp0[i]);
            q0[i] = i16::from(rq0[i]);
            q1[i] = i16::from(rq1[i]);
        }
    }
    let mut dp10 = [0i16; N];
    let mut dq10 = [0i16; N];
    let mut mask = [0i16; N];
    let mut any = 0i16;
    for i in 0..N {
        let a = (p1[i] - p0[i]).abs();
        let b = (q1[i] - q0[i]).abs();
        dp10[i] = a;
        dq10[i] = b;
        let ok = (a <= lim)
            & (b <= lim)
            & ((p0[i] - q0[i]).abs() * 2 + ((p1[i] - q1[i]).abs() >> 1) <= blim);
        let m = -i16::from(ok);
        mask[i] = m;
        any |= m;
    }
    if any == 0 {
        return;
    }
    let fl = e.filter_len;
    let mut p2 = [0i16; N];
    let mut q2 = [0i16; N];
    let mut p3 = [0i16; N];
    let mut q3 = [0i16; N];
    let mut flat = [0i16; N];
    let mut any_flat = 0i16;
    if fl >= 6 {
        let rp2 = &buf[base - 3 * stride..][..N];
        let rq2 = &buf[base + 2 * stride..][..N];
        any = 0;
        for i in 0..N {
            p2[i] = i16::from(rp2[i]);
            q2[i] = i16::from(rq2[i]);
            let ok = ((p2[i] - p1[i]).abs() <= lim) & ((q2[i] - q1[i]).abs() <= lim);
            mask[i] &= -i16::from(ok);
            any |= mask[i];
            let fl1 = (dp10[i] <= 1)
                & (dq10[i] <= 1)
                & ((p2[i] - p0[i]).abs() <= 1)
                & ((q2[i] - q0[i]).abs() <= 1);
            flat[i] = mask[i] & -i16::from(fl1);
        }
        if any == 0 {
            return;
        }
        if fl >= 8 {
            let rp3 = &buf[base - 4 * stride..][..N];
            let rq3 = &buf[base + 3 * stride..][..N];
            any = 0;
            for i in 0..N {
                p3[i] = i16::from(rp3[i]);
                q3[i] = i16::from(rq3[i]);
                let ok = ((p3[i] - p2[i]).abs() <= lim) & ((q3[i] - q2[i]).abs() <= lim);
                mask[i] &= -i16::from(ok);
                any |= mask[i];
                let fl1 = ((p3[i] - p0[i]).abs() <= 1) & ((q3[i] - q0[i]).abs() <= 1);
                flat[i] &= mask[i] & -i16::from(fl1);
                any_flat |= flat[i];
            }
            if any == 0 {
                return;
            }
        } else {
            for &v in &flat {
                any_flat |= v;
            }
        }
    }
    let mut hev = [0i16; N];
    for i in 0..N {
        hev[i] = -i16::from((dp10[i] > thr) | (dq10[i] > thr));
    }
    if any_flat != 0 && fl == 16 {
        let mut m4 = mask;
        for i in 0..N {
            m4[i] &= !flat[i];
        }
        let (op1, op0, oq0, oq1) = lpf_core4_x(p1, p0, q0, q1, m4, hev);
        buf[base - 2 * stride..][..N].copy_from_slice(&op1);
        buf[base - stride..][..N].copy_from_slice(&op0);
        buf[base..][..N].copy_from_slice(&oq0);
        buf[base + stride..][..N].copy_from_slice(&oq1);
        for (i, &fm) in flat.iter().enumerate() {
            if fm != 0 {
                filter_sample_u8(buf, base + i, stride, e);
            }
        }
        return;
    }
    let mut out4 = lpf_core4_x(p1, p0, q0, q1, mask, hev);
    if any_flat != 0 {
        if fl == 6 {
            out4 = lpf_blend_flat6_x((p2, p1, p0, q0, q1, q2), flat, out4);
        } else {
            let (op2, op1, op0, oq0, oq1, oq2) =
                lpf_blend_flat8_x((p3, p2, q2, q3), (p1, p0, q0, q1), flat, out4);
            buf[base - 3 * stride..][..N].copy_from_slice(&op2);
            buf[base - 2 * stride..][..N].copy_from_slice(&op1);
            buf[base - stride..][..N].copy_from_slice(&op0);
            buf[base..][..N].copy_from_slice(&oq0);
            buf[base + stride..][..N].copy_from_slice(&oq1);
            buf[base + 2 * stride..][..N].copy_from_slice(&oq2);
            return;
        }
    }
    buf[base - 2 * stride..][..N].copy_from_slice(&out4.0);
    buf[base - stride..][..N].copy_from_slice(&out4.1);
    buf[base..][..N].copy_from_slice(&out4.2);
    buf[base + stride..][..N].copy_from_slice(&out4.3);
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_mask4_x<const N: usize>(
    taps: &[[i16; N]; 4],
    lim: i16,
    blim: i16,
    active: &[i16; N],
    dp10: &mut [i16; N],
    dq10: &mut [i16; N],
    mask: &mut [i16; N],
) -> bool {
    let [p1, p0, q0, q1] = taps;
    for i in 0..N {
        let a = (p1[i] - p0[i]).abs();
        let b = (q1[i] - q0[i]).abs();
        dp10[i] = a;
        dq10[i] = b;
        let ok = (a <= lim)
            & (b <= lim)
            & ((p0[i] - q0[i]).abs() * 2 + ((p1[i] - q1[i]).abs() >> 1) <= blim);
        mask[i] = (-i16::from(ok)) & active[i];
    }
    *mask != [0i16; N]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_mask_flat8_x8(
    inner: &[[i16; 8]; 4],
    outer: &[[i16; 8]; 4],
    dpq: &([i16; 8], [i16; 8]),
    lim: i16,
    mask: &mut [i16; 8],
    flat: &mut [i16; 8],
) -> (bool, bool) {
    let [p1, p0, q0, q1] = inner;
    let [p3, p2, q2, q3] = outer;
    let (dp10, dq10) = dpq;
    for i in 0..8 {
        let ok = ((p2[i] - p1[i]).abs() <= lim)
            & ((q2[i] - q1[i]).abs() <= lim)
            & ((p3[i] - p2[i]).abs() <= lim)
            & ((q3[i] - q2[i]).abs() <= lim);
        let m = mask[i] & -i16::from(ok);
        mask[i] = m;
        let fl1 = (dp10[i] <= 1)
            & (dq10[i] <= 1)
            & ((p2[i] - p0[i]).abs() <= 1)
            & ((q2[i] - q0[i]).abs() <= 1)
            & ((p3[i] - p0[i]).abs() <= 1)
            & ((q3[i] - q0[i]).abs() <= 1);
        flat[i] = m & -i16::from(fl1);
    }
    (*mask != [0i16; 8], *flat != [0i16; 8])
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_mask_flat6_x8(
    inner: &[[i16; 8]; 4],
    outer: &[[i16; 8]; 2],
    dpq: &([i16; 8], [i16; 8]),
    lim: i16,
    mask: &mut [i16; 8],
    flat: &mut [i16; 8],
) -> (bool, bool) {
    let [p1, p0, q0, q1] = inner;
    let [p2, q2] = outer;
    let (dp10, dq10) = dpq;
    for i in 0..8 {
        let ok = ((p2[i] - p1[i]).abs() <= lim) & ((q2[i] - q1[i]).abs() <= lim);
        let m = mask[i] & -i16::from(ok);
        mask[i] = m;
        let fl1 = (dp10[i] <= 1)
            & (dq10[i] <= 1)
            & ((p2[i] - p0[i]).abs() <= 1)
            & ((q2[i] - q0[i]).abs() <= 1);
        flat[i] = m & -i16::from(fl1);
    }
    (*mask != [0i16; 8], *flat != [0i16; 8])
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn transpose4x4_u8(r0: [u8; 4], r1: [u8; 4], r2: [u8; 4], r3: [u8; 4]) -> [[u8; 4]; 4] {
    let mut x0 = u64::from(u32::from_le_bytes(r0)) | (u64::from(u32::from_le_bytes(r1)) << 32);
    let mut x1 = u64::from(u32::from_le_bytes(r2)) | (u64::from(u32::from_le_bytes(r3)) << 32);
    // Swap adjacent 1x1 bytes diagonally within each 2x4 pair (shift 24 = 32 - 8).
    let t0 = (x0 ^ (x0 >> 24)) & 0x0000_0000_FF00_FF00;
    x0 ^= t0 ^ (t0 << 24);
    let t1 = (x1 ^ (x1 >> 24)) & 0x0000_0000_FF00_FF00;
    x1 ^= t1 ^ (t1 << 24);
    // Swap 2x2 blocks diagonally between top and bottom halves (shift 16).
    let t2 = (x1 ^ (x0 >> 16)) & 0x0000_FFFF_0000_FFFF;
    x1 ^= t2;
    x0 ^= t2 << 16;
    [
        (x0 as u32).to_le_bytes(),
        ((x0 >> 32) as u32).to_le_bytes(),
        (x1 as u32).to_le_bytes(),
        ((x1 >> 32) as u32).to_le_bytes(),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn widen_u8x4_pair(lo: [u8; 4], hi: [u8; 4]) -> [i16; 8] {
    let b = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
    let mut out = [0i16; 8];
    for i in 0..8 {
        out[i] = i16::from(b[i]);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
#[cold]
#[inline(never)]
fn lpf_v_fallback_u8(buf: &mut [u8], base: usize, stride: usize, n: usize, e: LpfEdgeU8) {
    for i in 0..n {
        filter_sample_u8(buf, base + i * stride, 1, e);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn lpf_v_chunk_u8<const N: usize>(buf: &mut [u8], base: usize, stride: usize, e: LpfEdgeU8) {
    const { assert!(N == 4 || N == 8) };
    let lim = i16::from(e.limit);
    let blim = i16::from(e.blimit);
    let thr = i16::from(e.thresh);
    // Load `N` 4-byte rows into a fixed 8-lane `[i16; 8]` layout so both `N = 4`
    // and `N = 8` stay on full 128-bit SSE2 vectors with zero per-row bounds checks.
    if stride < 8 || base < 4 || buf.len().saturating_sub(base - 4) < N.saturating_mul(stride) {
        lpf_v_fallback_u8(buf, base, stride, N, e);
        return;
    }
    let mut r4 = [[0u8; 4]; 8];
    {
        let mut rest = &buf[base - 4..base - 4 + N * stride];
        for slot in &mut r4[..N] {
            let (row, next) = rest.split_at(stride);
            slot.copy_from_slice(&row[2..6]);
            rest = next;
        }
    }
    let t_lo = transpose4x4_u8(r4[0], r4[1], r4[2], r4[3]);
    let t_hi = if N == 8 {
        transpose4x4_u8(r4[4], r4[5], r4[6], r4[7])
    } else {
        [[0u8; 4]; 4]
    };
    let p1 = widen_u8x4_pair(t_lo[0], t_hi[0]);
    let p0 = widen_u8x4_pair(t_lo[1], t_hi[1]);
    let q0 = widen_u8x4_pair(t_lo[2], t_hi[2]);
    let q1 = widen_u8x4_pair(t_lo[3], t_hi[3]);
    let active: [i16; 8] = if N == 8 {
        [-1; 8]
    } else {
        [-1, -1, -1, -1, 0, 0, 0, 0]
    };
    let inner = [p1, p0, q0, q1];
    let mut dpq = ([0i16; 8], [0i16; 8]);
    let mut mask = [0i16; 8];
    if !lpf_mask4_x(
        &inner, lim, blim, &active, &mut dpq.0, &mut dpq.1, &mut mask,
    ) {
        return;
    }
    let fl = e.filter_len;
    let mut p2 = [0i16; 8];
    let mut q2 = [0i16; 8];
    let mut p3 = [0i16; 8];
    let mut q3 = [0i16; 8];
    let mut flat = [0i16; 8];
    let mut any_flat = 0i16;
    if fl >= 6 {
        let (has_any, has_flat) = if fl >= 8 {
            let mut rest = &buf[base - 4..base - 4 + N * stride];
            for i in 0..N {
                let (row, next) = rest.split_at(stride);
                p3[i] = i16::from(row[0]);
                p2[i] = i16::from(row[1]);
                q2[i] = i16::from(row[6]);
                q3[i] = i16::from(row[7]);
                rest = next;
            }
            lpf_mask_flat8_x8(&inner, &[p3, p2, q2, q3], &dpq, lim, &mut mask, &mut flat)
        } else {
            let mut rest = &buf[base - 4..base - 4 + N * stride];
            for i in 0..N {
                let (row, next) = rest.split_at(stride);
                p2[i] = i16::from(row[1]);
                q2[i] = i16::from(row[6]);
                rest = next;
            }
            lpf_mask_flat6_x8(&inner, &[p2, q2], &dpq, lim, &mut mask, &mut flat)
        };
        if !has_any {
            return;
        }
        any_flat = i16::from(has_flat);
    }
    let (dp10, dq10) = dpq;
    let mut hev = [0i16; 8];
    for i in 0..8 {
        hev[i] = -i16::from((dp10[i] > thr) | (dq10[i] > thr));
    }
    if any_flat != 0 && fl == 16 {
        let mut m4 = mask;
        for i in 0..8 {
            m4[i] &= !flat[i];
        }
        let (op1, op0, oq0, oq1) = lpf_core4_x(p1, p0, q0, q1, m4, hev);
        for i in 0..N {
            if flat[i] != 0 {
                filter_sample_u8(buf, base + i * stride, 1, e);
            } else {
                buf[base + i * stride - 2..][..4]
                    .copy_from_slice(&[op1[i], op0[i], oq0[i], oq1[i]]);
            }
        }
        return;
    }
    let mut out4 = lpf_core4_x(p1, p0, q0, q1, mask, hev);
    if any_flat != 0 {
        if fl == 6 {
            out4 = lpf_blend_flat6_x((p2, p1, p0, q0, q1, q2), flat, out4);
        } else {
            let (op2, op1, op0, oq0, oq1, oq2) =
                lpf_blend_flat8_x((p3, p2, q2, q3), (p1, p0, q0, q1), flat, out4);
            let mut rest = &mut buf[base - 4..base - 4 + N * stride];
            for i in 0..N {
                let (row, next) = rest.split_at_mut(stride);
                row[1..7].copy_from_slice(&[op2[i], op1[i], op0[i], oq0[i], oq1[i], oq2[i]]);
                rest = next;
            }
            return;
        }
    }
    let o_lo = transpose4x4_u8(
        [out4.0[0], out4.0[1], out4.0[2], out4.0[3]],
        [out4.1[0], out4.1[1], out4.1[2], out4.1[3]],
        [out4.2[0], out4.2[1], out4.2[2], out4.2[3]],
        [out4.3[0], out4.3[1], out4.3[2], out4.3[3]],
    );
    let mut rest = &mut buf[base - 4..base - 4 + N * stride];
    for o in &o_lo {
        let (row, next) = rest.split_at_mut(stride);
        row[2..6].copy_from_slice(o);
        rest = next;
    }
    if N == 8 {
        let o_hi = transpose4x4_u8(
            [out4.0[4], out4.0[5], out4.0[6], out4.0[7]],
            [out4.1[4], out4.1[5], out4.1[6], out4.1[7]],
            [out4.2[4], out4.2[5], out4.2[6], out4.2[7]],
            [out4.3[4], out4.3[5], out4.3[6], out4.3[7]],
        );
        for o in &o_hi {
            let (row, next) = rest.split_at_mut(stride);
            row[2..6].copy_from_slice(o);
            rest = next;
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn flush_lpf_h_u8(
    buf: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    e: LpfEdgeU8,
    simd: bool,
) {
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::av1_lpf_h_edge_u8(
            buf,
            base,
            stride,
            count,
            libimg_simd::Av1LpfParams {
                limit: e.limit,
                blimit: e.blimit,
                thresh: e.thresh,
                filter_len: e.filter_len,
            },
        );
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut k = 0usize;
        while k + 8 <= count {
            lpf_h_chunk_u8::<8>(buf, base + k, stride, e);
            k += 8;
        }
        if k + 4 <= count {
            lpf_h_chunk_u8::<4>(buf, base + k, stride, e);
            k += 4;
        }
        for j in k..count {
            filter_sample_u8(buf, base + j, stride, e);
        }
    }
    #[cfg(target_arch = "wasm32")]
    for k in 0..count {
        filter_sample_u8(buf, base + k, stride, e);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn flush_lpf_v_u8(
    buf: &mut [u8],
    base: usize,
    stride: usize,
    count: usize,
    e: LpfEdgeU8,
    simd: bool,
) {
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::av1_lpf_v_edge_u8(
            buf,
            base,
            stride,
            count,
            libimg_simd::Av1LpfParams {
                limit: e.limit,
                blimit: e.blimit,
                thresh: e.thresh,
                filter_len: e.filter_len,
            },
        );
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut k = 0usize;
        while k + 8 <= count {
            lpf_v_chunk_u8::<8>(buf, base + k * stride, stride, e);
            k += 8;
        }
        if k + 4 <= count {
            lpf_v_chunk_u8::<4>(buf, base + k * stride, stride, e);
            k += 4;
        }
        for j in k..count {
            filter_sample_u8(buf, base + j * stride, 1, e);
        }
    }
    #[cfg(target_arch = "wasm32")]
    for k in 0..count {
        filter_sample_u8(buf, base + k * stride, 1, e);
    }
}

const fn lpf_len_for_sz(sz: u8, is_chroma: bool) -> u8 {
    if sz == 4 {
        4
    } else if is_chroma {
        6
    } else if sz == 8 {
        8
    } else {
        16
    }
}

const TX_W32: [u8; 32] = {
    let mut out = [4u8; 32];
    let mut i = 0;
    while i < t::TX_WIDTH.len() {
        out[i] = t::TX_WIDTH[i];
        i += 1;
    }
    out
};

const TX_H32: [u8; 32] = {
    let mut out = [4u8; 32];
    let mut i = 0;
    while i < t::TX_HEIGHT.len() {
        out[i] = t::TX_HEIGHT[i];
        i += 1;
    }
    out
};

const TX_LPF_W: [[u8; 32]; 2] = {
    let mut out = [[4u8; 32]; 2];
    let mut i = 0;
    while i < t::TX_WIDTH.len() {
        out[0][i] = lpf_len_for_sz(t::TX_WIDTH[i], false);
        out[1][i] = lpf_len_for_sz(t::TX_WIDTH[i], true);
        i += 1;
    }
    out
};

const TX_LPF_H: [[u8; 32]; 2] = {
    let mut out = [[4u8; 32]; 2];
    let mut i = 0;
    while i < t::TX_HEIGHT.len() {
        out[0][i] = lpf_len_for_sz(t::TX_HEIGHT[i], false);
        out[1][i] = lpf_len_for_sz(t::TX_HEIGHT[i], true);
        i += 1;
    }
    out
};

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn lpf_filter_len(base_sz: usize, is_chroma: bool) -> u8 {
    lpf_len_for_sz(base_sz as u8, is_chroma)
}

/// AV1 §7.14 `loop_filter` (in-place on `planes`).
pub(super) fn apply_loop_filter(planes: &mut FramePlanes, ctx: &LoopFilterCtx<'_>) {
    let fh = ctx.fh;
    let seq = ctx.seq;
    let fw = fh.frame_width as usize;
    let fht = fh.frame_height as usize;
    let sx = usize::from(seq.color.subsampling_x);
    let sy = usize::from(seq.color.subsampling_y);
    let bd = seq.color.bit_depth;
    let all_intra = ctx.inter_mi.is_empty();
    let use_intra_lut = all_intra && ctx.delta_lfs.is_empty();
    let mc = fh.mi_cols;
    let max_r0 = fh.mi_rows.min(fht.div_ceil(MI_SIZE));
    let max_c0 = fh.mi_cols.min(fw.div_ceil(MI_SIZE));

    let packed_pw = planes.packed_pw;
    let mut v_done = [false; 2];
    for plane in 0..seq.color.num_planes {
        if plane > 0 && fh.loop_filter_level[1 + plane] == 0 {
            continue;
        }
        let is_chroma = plane > 0;
        let (sub_x, sub_y) = if plane == 0 { (0, 0) } else { (sx, sy) };
        let row_step = 1usize << sub_y;
        let col_step = 1usize << sub_x;
        let (mut samples, stride) = planes.plane_mut(plane);
        let stride_i = stride as isize;

        for pass in 0..2 {
            if plane == 2 && v_done[pass] {
                continue;
            }
            let intra_lut = if use_intra_lut {
                let lut = ctx.intra_strength_lut(plane, pass);
                if lut.iter().all(|s| s.0 == 0) {
                    continue;
                }
                lut
            } else {
                [(0, 0, 0, 0); 8]
            };
            // Fast path: 8-bit intra frame with uniform loop-filter strength across all
            // segments (no segmentation LF delta, no `delta_lf`).
            if use_intra_lut
                && intra_lut.iter().all(|&s| s == intra_lut[0])
                && let PlaneMut::Eight(buf) = &mut samples
            {
                let (_, lim, blim, thr) = intra_lut[0];
                let mk = |fl: u8| LpfEdgeU8 {
                    limit: lim as u8,
                    blimit: blim as u8,
                    thresh: thr as u8,
                    filter_len: fl,
                };
                // For row-interleaved 8-bit 4:4:4 (`[Y | U | V]`), U and V share `lf_tx_uv`
                // and sit `packed_pw` bytes apart in `buf`, so filter both in one `mi` scan.
                let v_pair: Option<(usize, u8, u8, u8)> = if plane == 1
                    && packed_pw != 0
                    && seq.color.num_planes == 3
                    && fh.loop_filter_level[3] != 0
                    && (pass == 0 || v_done[0])
                {
                    let vlut = ctx.intra_strength_lut(2, pass);
                    if vlut[0].0 != 0 && vlut.iter().all(|&s| s == vlut[0]) {
                        v_done[pass] = true;
                        Some((packed_pw, vlut[0].1 as u8, vlut[0].2 as u8, vlut[0].3 as u8))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let emit_v = |b: &mut [u8], off: usize, n: usize, fl: u8, simd: bool| {
                    flush_lpf_v_u8(b, off, stride, n, mk(fl), simd);
                    if let Some((pw, vl, vb, vt)) = v_pair {
                        flush_lpf_v_u8(
                            b,
                            off + pw,
                            stride,
                            n,
                            LpfEdgeU8 {
                                limit: vl,
                                blimit: vb,
                                thresh: vt,
                                filter_len: fl,
                            },
                            simd,
                        );
                    }
                };
                let emit_h = |b: &mut [u8], off: usize, n: usize, fl: u8, simd: bool| {
                    flush_lpf_h_u8(b, off, stride, n, mk(fl), simd);
                    if let Some((pw, vl, vb, vt)) = v_pair {
                        flush_lpf_h_u8(
                            b,
                            off + pw,
                            stride,
                            n,
                            LpfEdgeU8 {
                                limit: vl,
                                blimit: vb,
                                thresh: vt,
                                filter_len: fl,
                            },
                            simd,
                        );
                    }
                };
                let ch_idx = usize::from(is_chroma);
                let lpf_w = &TX_LPF_W[ch_idx];
                let lpf_h = &TX_LPF_H[ch_idx];
                let get_tx = |mi_row: &[MiBase], c: usize| -> usize {
                    let m = mi_row[c];
                    usize::from(if is_chroma { m.lf_tx_uv } else { m.lf_tx_y }) & 31
                };
                if pass == 0 {
                    let mut r0 = 0usize;
                    while r0 < max_r0 {
                        let r1 = r0 + row_step;
                        let r2 = r1 + row_step;
                        let r3 = r2 + row_step;
                        let yp0 = (r0 * MI_SIZE) >> sub_y;
                        let mr0 = &ctx.mi[r0 * mc..(r0 + 1) * mc];
                        if ctx.simd && r3 < max_r0 {
                            let mr1 = &ctx.mi[r1 * mc..(r1 + 1) * mc];
                            let mr2 = &ctx.mi[r2 * mc..(r2 + 1) * mc];
                            let mr3 = &ctx.mi[r3 * mc..(r3 + 1) * mc];
                            let b0 = yp0 * stride;
                            let s4 = MI_SIZE * stride;
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let cp = c0 - col_step;
                                let t0 = get_tx(mr0, c0);
                                let t1 = get_tx(mr1, c0);
                                let t2 = get_tx(mr2, c0);
                                let t3 = get_tx(mr3, c0);
                                let tw0 = usize::from(TX_W32[t0]);
                                let tw1 = usize::from(TX_W32[t1]);
                                let tw2 = usize::from(TX_W32[t2]);
                                let tw3 = usize::from(TX_W32[t3]);
                                let rem0 = xp & (tw0 - 1);
                                let rem1 = xp & (tw1 - 1);
                                let rem2 = xp & (tw2 - 1);
                                let rem3 = xp & (tw3 - 1);
                                let fl0 = if rem0 == 0 {
                                    lpf_w[get_tx(mr0, cp)].min(lpf_w[t0])
                                } else {
                                    0
                                };
                                let fl1 = if rem1 == 0 {
                                    lpf_w[get_tx(mr1, cp)].min(lpf_w[t1])
                                } else {
                                    0
                                };
                                let fl2 = if rem2 == 0 {
                                    lpf_w[get_tx(mr2, cp)].min(lpf_w[t2])
                                } else {
                                    0
                                };
                                let fl3 = if rem3 == 0 {
                                    lpf_w[get_tx(mr3, cp)].min(lpf_w[t3])
                                } else {
                                    0
                                };
                                if fl0 != 0 && fl0 == fl1 && fl0 == fl2 && fl0 == fl3 {
                                    emit_v(buf, b0 + xp, 16, fl0, true);
                                } else {
                                    if fl0 != 0 && fl0 == fl1 {
                                        emit_v(buf, b0 + xp, 8, fl0, true);
                                    } else {
                                        if fl0 != 0 {
                                            emit_v(buf, b0 + xp, 4, fl0, true);
                                        }
                                        if fl1 != 0 {
                                            emit_v(buf, b0 + s4 + xp, 4, fl1, true);
                                        }
                                    }
                                    if fl2 != 0 && fl2 == fl3 {
                                        emit_v(buf, b0 + 2 * s4 + xp, 8, fl2, true);
                                    } else {
                                        if fl2 != 0 {
                                            emit_v(buf, b0 + 2 * s4 + xp, 4, fl2, true);
                                        }
                                        if fl3 != 0 {
                                            emit_v(buf, b0 + 3 * s4 + xp, 4, fl3, true);
                                        }
                                    }
                                }
                                let adv = (tw0 - rem0)
                                    .min(tw1 - rem1)
                                    .min((tw2 - rem2).min(tw3 - rem3));
                                c0 += (adv >> 2) << sub_x;
                            }
                            r0 += 4 * row_step;
                        } else if r1 < max_r0 {
                            let mr1 = &ctx.mi[r1 * mc..(r1 + 1) * mc];
                            let yp1 = yp0 + MI_SIZE;
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let t0 = get_tx(mr0, c0);
                                let t1 = get_tx(mr1, c0);
                                let tw0 = usize::from(TX_W32[t0]);
                                let tw1 = usize::from(TX_W32[t1]);
                                let rem0 = xp & (tw0 - 1);
                                let rem1 = xp & (tw1 - 1);
                                let fl0 = if rem0 == 0 {
                                    lpf_w[get_tx(mr0, c0 - col_step)].min(lpf_w[t0])
                                } else {
                                    0
                                };
                                let fl1 = if rem1 == 0 {
                                    lpf_w[get_tx(mr1, c0 - col_step)].min(lpf_w[t1])
                                } else {
                                    0
                                };
                                if fl0 != 0 && fl0 == fl1 {
                                    emit_v(buf, yp0 * stride + xp, 8, fl0, ctx.simd);
                                } else {
                                    if fl0 != 0 {
                                        emit_v(buf, yp0 * stride + xp, 4, fl0, ctx.simd);
                                    }
                                    if fl1 != 0 {
                                        emit_v(buf, yp1 * stride + xp, 4, fl1, ctx.simd);
                                    }
                                }
                                let adv = (tw0 - rem0).min(tw1 - rem1);
                                c0 += (adv >> 2) << sub_x;
                            }
                            r0 += 2 * row_step;
                        } else {
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let t0 = get_tx(mr0, c0);
                                let tw0 = usize::from(TX_W32[t0]);
                                let rem0 = xp & (tw0 - 1);
                                if rem0 == 0 {
                                    let fl = lpf_w[get_tx(mr0, c0 - col_step)].min(lpf_w[t0]);
                                    emit_v(buf, yp0 * stride + xp, 4, fl, ctx.simd);
                                }
                                c0 += ((tw0 - rem0) >> 2) << sub_x;
                            }
                            r0 += row_step;
                        }
                    }
                } else {
                    let mut r0 = row_step;
                    while r0 < max_r0 {
                        let yp = (r0 * MI_SIZE) >> sub_y;
                        let row_base = yp * stride;
                        let mr = &ctx.mi[r0 * mc..(r0 + 1) * mc];
                        let pmr = &ctx.mi[(r0 - row_step) * mc..(r0 - row_step + 1) * mc];
                        let mut c0 = 0usize;
                        let mut run_fl = 0u8;
                        let mut run_xp = 0usize;
                        let mut run_len = 0usize;
                        let mut any_h4 = false;
                        while c0 < max_c0 {
                            let xp = (c0 * MI_SIZE) >> sub_x;
                            let txi = get_tx(mr, c0);
                            let tw = usize::from(TX_W32[txi]);
                            let th = usize::from(TX_H32[txi]);
                            any_h4 |= th <= 4;
                            let adv_c = tw - (xp & (tw - 1));
                            if (yp & (th - 1)) != 0 {
                                if run_fl != 0 {
                                    emit_h(buf, row_base + run_xp, run_len, run_fl, ctx.simd);
                                    run_fl = 0;
                                }
                                c0 += (adv_c >> 2) << sub_x;
                                continue;
                            }
                            let ptxi = get_tx(pmr, c0);
                            let ptw = usize::from(TX_W32[ptxi]);
                            let adv_p = ptw - (xp & (ptw - 1));
                            let rem_steps = (max_c0 - c0 + sub_x) >> sub_x;
                            let steps = (adv_c.min(adv_p) >> 2).min(rem_steps);
                            let span = steps * MI_SIZE;
                            let fl = lpf_h[ptxi].min(lpf_h[txi]);
                            if run_fl == fl {
                                run_len += span;
                            } else {
                                if run_fl != 0 {
                                    emit_h(buf, row_base + run_xp, run_len, run_fl, ctx.simd);
                                }
                                run_fl = fl;
                                run_xp = xp;
                                run_len = span;
                            }
                            c0 += steps * col_step;
                        }
                        if run_fl != 0 {
                            emit_h(buf, row_base + run_xp, run_len, run_fl, ctx.simd);
                        }
                        // AV1 TX blocks are aligned to `th`; when `yp` is a multiple of 8 and
                        // every block covering row `r0` has `th >= 8`, row `r0 + row_step`
                        // (`yp + 4`) lies strictly inside those blocks and has no H edges.
                        r0 += if (yp & 7) == 0 && !any_h4 {
                            row_step * 2
                        } else {
                            row_step
                        };
                    }
                }
                continue;
            }

            let (dx, dy) = if pass == 0 { (1usize, 0usize) } else { (0, 1) };
            let edge_info = |r0: usize, c0: usize| -> (Option<LpfEdgeU8>, usize) {
                let row = r0 | sub_y;
                let col = c0 | sub_x;
                let xp = (c0 * MI_SIZE) >> sub_x;
                let yp = (r0 * MI_SIZE) >> sub_y;
                let tx_sz = ctx.lf_tx_sz(plane, row, col, sub_x, sub_y);
                let txi = usize::from(tx_sz);
                let tx_w = usize::from(t::TX_WIDTH[txi]);
                let tx_dim = if pass == 0 {
                    tx_w
                } else {
                    usize::from(t::TX_HEIGHT[txi])
                };
                let coord = if pass == 0 { xp } else { yp };
                if (coord & (tx_dim - 1)) != 0 {
                    return (None, tx_w);
                }
                let idx = row * mc + col;
                let m = ctx.mi[idx];
                let do_edge =
                    if all_intra || (m.flags & MI_FLAG_SKIP) == 0 || ctx.ref0(idx) <= INTRA_FRAME {
                        true
                    } else {
                        let plane_sz = get_plane_residual_size(m.mi_size, plane, sx, sy);
                        let blk_dim = if pass == 0 {
                            usize::from(t::NUM_4X4_BLOCKS_WIDE[usize::from(plane_sz)]) * MI_SIZE
                        } else {
                            usize::from(t::NUM_4X4_BLOCKS_HIGH[usize::from(plane_sz)]) * MI_SIZE
                        };
                        (coord & (blk_dim - 1)) == 0
                    };
                if !do_edge {
                    return (None, tx_w);
                }
                let prev_row = row - (dy << sub_y);
                let prev_col = col - (dx << sub_x);
                let (mut lvl, mut limit, mut blimit, mut thresh) = if use_intra_lut {
                    intra_lut[usize::from(m.seg_id) & 7]
                } else {
                    ctx.adaptive_strength(row, col, plane, pass)
                };
                if lvl == 0 {
                    (lvl, limit, blimit, thresh) = if use_intra_lut {
                        intra_lut[usize::from(ctx.mi[prev_row * mc + prev_col].seg_id) & 7]
                    } else {
                        ctx.adaptive_strength(prev_row, prev_col, plane, pass)
                    };
                }
                if lvl <= 0 {
                    return (None, tx_w);
                }
                let prev_tx = usize::from(ctx.lf_tx_sz(plane, prev_row, prev_col, sub_x, sub_y));
                let prev_dim = if pass == 0 {
                    usize::from(t::TX_WIDTH[prev_tx])
                } else {
                    usize::from(t::TX_HEIGHT[prev_tx])
                };
                let fl = lpf_filter_len(prev_dim.min(tx_dim), is_chroma);
                (
                    Some(LpfEdgeU8 {
                        limit: limit as u8,
                        blimit: blimit as u8,
                        thresh: thresh as u8,
                        filter_len: fl,
                    }),
                    tx_w,
                )
            };

            if !cfg!(target_arch = "wasm32")
                && let PlaneMut::Eight(buf) = &mut samples
            {
                if pass == 0 {
                    let mut r0 = 0usize;
                    while r0 < max_r0 {
                        let r1 = r0 + row_step;
                        let has_r1 = ctx.simd && r1 < max_r0;
                        let yp0 = (r0 * MI_SIZE) >> sub_y;
                        if has_r1 {
                            let yp1 = yp0 + MI_SIZE;
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let (e0, tw0) = edge_info(r0, c0);
                                let (e1, tw1) = edge_info(r1, c0);
                                match (e0, e1) {
                                    (Some(a), Some(b)) if a == b => {
                                        flush_lpf_v_u8(buf, yp0 * stride + xp, stride, 8, a, true);
                                    }
                                    _ => {
                                        if let Some(a) = e0 {
                                            flush_lpf_v_u8(
                                                buf,
                                                yp0 * stride + xp,
                                                stride,
                                                4,
                                                a,
                                                true,
                                            );
                                        }
                                        if let Some(b) = e1 {
                                            flush_lpf_v_u8(
                                                buf,
                                                yp1 * stride + xp,
                                                stride,
                                                4,
                                                b,
                                                true,
                                            );
                                        }
                                    }
                                }
                                let adv0 = tw0 - (xp & (tw0 - 1));
                                let adv1 = tw1 - (xp & (tw1 - 1));
                                c0 += (adv0.min(adv1) >> 2) << sub_x;
                            }
                            r0 += 2 * row_step;
                        } else {
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let (e0, tw0) = edge_info(r0, c0);
                                if let Some(a) = e0 {
                                    flush_lpf_v_u8(buf, yp0 * stride + xp, stride, 4, a, ctx.simd);
                                }
                                let adv = tw0 - (xp & (tw0 - 1));
                                c0 += (adv >> 2) << sub_x;
                            }
                            r0 += row_step;
                        }
                    }
                } else {
                    let mut r0 = row_step;
                    while r0 < max_r0 {
                        let yp = (r0 * MI_SIZE) >> sub_y;
                        let row_base = yp * stride;
                        let mut c0 = 0usize;
                        let mut run_edge: Option<LpfEdgeU8> = None;
                        let mut run_xp = 0usize;
                        let mut run_len = 0usize;
                        while c0 < max_c0 {
                            let xp = (c0 * MI_SIZE) >> sub_x;
                            let (e, tw) = edge_info(r0, c0);
                            if let Some(cur) = e {
                                if run_edge == Some(cur) {
                                    run_len += MI_SIZE;
                                } else {
                                    if let Some(prev) = run_edge {
                                        flush_lpf_h_u8(
                                            buf,
                                            row_base + run_xp,
                                            stride,
                                            run_len,
                                            prev,
                                            ctx.simd,
                                        );
                                    }
                                    run_edge = Some(cur);
                                    run_xp = xp;
                                    run_len = MI_SIZE;
                                }
                                c0 += col_step;
                            } else {
                                if let Some(prev) = run_edge.take() {
                                    flush_lpf_h_u8(
                                        buf,
                                        row_base + run_xp,
                                        stride,
                                        run_len,
                                        prev,
                                        ctx.simd,
                                    );
                                }
                                let tx_sz =
                                    ctx.lf_tx_sz(plane, r0 | sub_y, c0 | sub_x, sub_x, sub_y);
                                let tx_h = usize::from(t::TX_HEIGHT[usize::from(tx_sz)]);
                                if (yp & (tx_h - 1)) != 0 {
                                    let adv = tw - (xp & (tw - 1));
                                    c0 += (adv >> 2) << sub_x;
                                } else {
                                    c0 += col_step;
                                }
                            }
                        }
                        if let Some(prev) = run_edge {
                            flush_lpf_h_u8(buf, row_base + run_xp, stride, run_len, prev, ctx.simd);
                        }
                        r0 += row_step;
                    }
                }
                continue;
            }

            #[cfg(feature = "simd")]
            if ctx.simd
                && matches!(bd, 10 | 12)
                && let PlaneMut::High(buf) = &mut samples
            {
                let to_p = |e: LpfEdgeU8| libimg_simd::Av1LpfParams {
                    limit: e.limit,
                    blimit: e.blimit,
                    thresh: e.thresh,
                    filter_len: e.filter_len,
                };
                if pass == 0 {
                    let mut r0 = 0usize;
                    while r0 < max_r0 {
                        let r1 = r0 + row_step;
                        let yp0 = (r0 * MI_SIZE) >> sub_y;
                        if r1 < max_r0 {
                            let yp1 = yp0 + MI_SIZE;
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let (e0, tw0) = edge_info(r0, c0);
                                let (e1, tw1) = edge_info(r1, c0);
                                match (e0, e1) {
                                    (Some(a), Some(b)) if a == b => {
                                        libimg_simd::av1_lpf_v_edge_u16(
                                            buf,
                                            yp0 * stride + xp,
                                            stride,
                                            8,
                                            to_p(a),
                                            bd,
                                        );
                                    }
                                    _ => {
                                        if let Some(a) = e0 {
                                            libimg_simd::av1_lpf_v_edge_u16(
                                                buf,
                                                yp0 * stride + xp,
                                                stride,
                                                4,
                                                to_p(a),
                                                bd,
                                            );
                                        }
                                        if let Some(b) = e1 {
                                            libimg_simd::av1_lpf_v_edge_u16(
                                                buf,
                                                yp1 * stride + xp,
                                                stride,
                                                4,
                                                to_p(b),
                                                bd,
                                            );
                                        }
                                    }
                                }
                                let adv0 = tw0 - (xp & (tw0 - 1));
                                let adv1 = tw1 - (xp & (tw1 - 1));
                                c0 += (adv0.min(adv1) >> 2) << sub_x;
                            }
                            r0 += 2 * row_step;
                        } else {
                            let mut c0 = col_step;
                            while c0 < max_c0 {
                                let xp = (c0 * MI_SIZE) >> sub_x;
                                let (e0, tw0) = edge_info(r0, c0);
                                if let Some(a) = e0 {
                                    libimg_simd::av1_lpf_v_edge_u16(
                                        buf,
                                        yp0 * stride + xp,
                                        stride,
                                        4,
                                        to_p(a),
                                        bd,
                                    );
                                }
                                let adv = tw0 - (xp & (tw0 - 1));
                                c0 += (adv >> 2) << sub_x;
                            }
                            r0 += row_step;
                        }
                    }
                } else {
                    let mut r0 = row_step;
                    while r0 < max_r0 {
                        let yp = (r0 * MI_SIZE) >> sub_y;
                        let row_base = yp * stride;
                        let mut c0 = 0usize;
                        let mut run_edge: Option<LpfEdgeU8> = None;
                        let mut run_xp = 0usize;
                        let mut run_len = 0usize;
                        while c0 < max_c0 {
                            let xp = (c0 * MI_SIZE) >> sub_x;
                            let (e, tw) = edge_info(r0, c0);
                            if let Some(cur) = e {
                                if run_edge == Some(cur) {
                                    run_len += MI_SIZE;
                                } else {
                                    if let Some(prev) = run_edge {
                                        libimg_simd::av1_lpf_h_edge_u16(
                                            buf,
                                            row_base + run_xp,
                                            stride,
                                            run_len,
                                            to_p(prev),
                                            bd,
                                        );
                                    }
                                    run_edge = Some(cur);
                                    run_xp = xp;
                                    run_len = MI_SIZE;
                                }
                                c0 += col_step;
                            } else {
                                if let Some(prev) = run_edge.take() {
                                    libimg_simd::av1_lpf_h_edge_u16(
                                        buf,
                                        row_base + run_xp,
                                        stride,
                                        run_len,
                                        to_p(prev),
                                        bd,
                                    );
                                }
                                let tx_sz =
                                    ctx.lf_tx_sz(plane, r0 | sub_y, c0 | sub_x, sub_x, sub_y);
                                let tx_h = usize::from(t::TX_HEIGHT[usize::from(tx_sz)]);
                                if (yp & (tx_h - 1)) != 0 {
                                    let adv = tw - (xp & (tw - 1));
                                    c0 += (adv >> 2) << sub_x;
                                } else {
                                    c0 += col_step;
                                }
                            }
                        }
                        if let Some(prev) = run_edge {
                            libimg_simd::av1_lpf_h_edge_u16(
                                buf,
                                row_base + run_xp,
                                stride,
                                run_len,
                                to_p(prev),
                                bd,
                            );
                        }
                        r0 += row_step;
                    }
                }
                continue;
            }

            let step = if pass == 0 { 1isize } else { stride_i };
            let along = if pass == 0 { stride_i } else { 1isize };
            let mut r0 = if pass == 1 { row_step } else { 0 };
            while r0 < max_r0 {
                let yp = (r0 * MI_SIZE) >> sub_y;
                let mut c0 = if pass == 0 { col_step } else { 0 };
                while c0 < max_c0 {
                    let xp = (c0 * MI_SIZE) >> sub_x;
                    let (e, tw) = edge_info(r0, c0);
                    if let Some(cur) = e {
                        let filter_size = if cur.filter_len == 6 {
                            8
                        } else {
                            usize::from(cur.filter_len)
                        };
                        let sp = SampleFilterParams {
                            is_chroma,
                            bit_depth: bd,
                            limit: i32::from(cur.limit),
                            blimit: i32::from(cur.blimit),
                            thresh: i32::from(cur.thresh),
                            filter_size,
                            step,
                        };
                        let base0 = (yp * stride + xp) as isize;
                        for k in 0..MI_SIZE as isize {
                            filter_sample(&mut samples, base0 + k * along, &sp);
                        }
                    }
                    if pass == 0 {
                        let adv = tw - (xp & (tw - 1));
                        c0 += (adv >> 2) << sub_x;
                    } else {
                        c0 += col_step;
                    }
                }
                r0 += row_step;
            }
        }
    }
}

// ============================================================================
// §7.15 CDEF
// ============================================================================

#[inline]
fn cdef_constrain_shifted(diff: i32, threshold: i32, adj: u32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let ad = diff.abs();
    let mag = (threshold - (ad >> adj)).clamp(0, ad);
    if diff < 0 { -mag } else { mag }
}

fn cdef_direction(
    y: PlaneRef<'_>,
    stride: usize,
    x0: usize,
    y0: usize,
    bd_shift: u32,
) -> (usize, i32) {
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8 {
        let rb = (y0 + i) * stride + x0;
        for j in 0..8 {
            let x = (i32::from(y.get(rb + j)) >> bd_shift) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    let mut cost = [0i32; 8];
    let d8 = i32::from(t::DIV_TABLE[8]);
    for (&p2, &p6) in partial[2][..8].iter().zip(&partial[6][..8]) {
        cost[2] += p2 * p2;
        cost[6] += p6 * p6;
    }
    cost[2] *= d8;
    cost[6] *= d8;
    for i in 0..7 {
        let dt = i32::from(t::DIV_TABLE[i + 1]);
        cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i]) * dt;
        cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i]) * dt;
    }
    cost[0] += partial[0][7] * partial[0][7] * d8;
    cost[4] += partial[4][7] * partial[4][7] * d8;
    for i in [1usize, 3, 5, 7] {
        for j in 0..5 {
            cost[i] += partial[i][3 + j] * partial[i][3 + j];
        }
        cost[i] *= d8;
        for j in 0..3 {
            let dt = i32::from(t::DIV_TABLE[2 * j + 2]);
            cost[i] +=
                (partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j]) * dt;
        }
    }
    let (mut best_cost, mut y_dir) = (0i32, 0usize);
    for (i, &c) in cost.iter().enumerate() {
        if c > best_cost {
            best_cost = c;
            y_dir = i;
        }
    }
    let var = (best_cost - cost[(y_dir + 4) & 7]) >> 10;
    (y_dir, var)
}

struct CdefBlockParams {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    stride: usize,
    lim_x: isize,
    lim_y: isize,
    pri_str: i32,
    sec_str: i32,
    damping: i32,
    dir: usize,
    coeff_shift: u32,
    simd: bool,
}

fn cdef_filter_block(src: PlaneRef<'_>, dst: &mut PlaneMut<'_>, p: &CdefBlockParams) {
    if p.pri_str == 0 && p.sec_str == 0 {
        return;
    }
    let tap_set = ((p.pri_str >> p.coeff_shift) & 1) as usize;
    let pri_taps = [
        i32::from(t::CDEF_PRI_TAPS[tap_set][0]),
        i32::from(t::CDEF_PRI_TAPS[tap_set][1]),
    ];
    let sec_taps = [
        i32::from(t::CDEF_SEC_TAPS[tap_set][0]),
        i32::from(t::CDEF_SEC_TAPS[tap_set][1]),
    ];
    let pri_adj = if p.pri_str == 0 {
        0
    } else {
        (p.damping - floor_log2(p.pri_str as u32) as i32).max(0) as u32
    };
    let sec_adj = if p.sec_str == 0 {
        0
    } else {
        (p.damping - floor_log2(p.sec_str as u32) as i32).max(0) as u32
    };
    let dir_p = p.dir;
    let dir_s0 = (p.dir + 6) & 7;
    let dir_s1 = (p.dir + 2) & 7;
    let off = |d: usize, k: usize| -> isize {
        isize::from(t::CDEF_DIRECTIONS[d][k][0]) * 12 + isize::from(t::CDEF_DIRECTIONS[d][k][1])
    };
    let po = [off(dir_p, 0), off(dir_p, 1)];
    let so = [
        [off(dir_s0, 0), off(dir_s1, 0)],
        [off(dir_s0, 1), off(dir_s1, 1)],
    ];

    #[cfg(not(feature = "simd"))]
    let _ = p.simd;
    let interior = p.x0 >= 2
        && p.y0 >= 2
        && (p.x0 + p.w + 2) as isize <= p.lim_x
        && (p.y0 + p.h + 2) as isize <= p.lim_y;
    #[cfg(feature = "simd")]
    if interior && p.simd && (0..=255).contains(&p.pri_str) && (0..=255).contains(&p.sec_str) {
        let pair =
            |dir: usize, k: usize| (t::CDEF_DIRECTIONS[dir][k][0], t::CDEF_DIRECTIONS[dir][k][1]);
        let cp = libimg_simd::Av1CdefParams {
            w: p.w as u8,
            h: p.h as u8,
            pri_str: p.pri_str as u8,
            sec_str: p.sec_str as u8,
            pri_adj: pri_adj.min(31) as u8,
            sec_adj: sec_adj.min(31) as u8,
            pri_taps: [pri_taps[0] as i8, pri_taps[1] as i8],
            sec_taps: [sec_taps[0] as i8, sec_taps[1] as i8],
            pri_offs: [pair(dir_p, 0), pair(dir_p, 1)],
            sec_offs: [
                [pair(dir_s0, 0), pair(dir_s1, 0)],
                [pair(dir_s0, 1), pair(dir_s1, 1)],
            ],
        };
        let base = p.y0 * p.stride + p.x0;
        match (src, &mut *dst) {
            (PlaneRef::Eight(s), PlaneMut::Eight(d)) => {
                libimg_simd::av1_cdef_filter_interior_u8(s, d, p.stride, base, &cp);
                return;
            }
            (PlaneRef::High(s), PlaneMut::High(d)) => {
                libimg_simd::av1_cdef_filter_interior_u16(s, d, p.stride, base, &cp);
                return;
            }
            _ => {}
        }
    }

    // Stage the (w+4)x(h+4) neighborhood into a 12x12 tile (-1 = out of bounds).
    let mut pad = [-1i16; 144];
    let pw = p.w + 4;
    let ph = p.h + 4;
    if interior {
        match src {
            PlaneRef::Eight(s) => {
                for r in 0..ph {
                    let row = &s[(p.y0 + r - 2) * p.stride + (p.x0 - 2)..][..pw];
                    let dst_r = &mut pad[r * 12..r * 12 + pw];
                    for (d, &v) in dst_r.iter_mut().zip(row) {
                        *d = i16::from(v);
                    }
                }
            }
            PlaneRef::High(s) => {
                for r in 0..ph {
                    let row = &s[(p.y0 + r - 2) * p.stride + (p.x0 - 2)..][..pw];
                    let dst_r = &mut pad[r * 12..r * 12 + pw];
                    for (d, &v) in dst_r.iter_mut().zip(row) {
                        *d = v as i16;
                    }
                }
            }
        }
        for i in 0..p.h {
            let db = (p.y0 + i) * p.stride + p.x0;
            for j in 0..p.w {
                let c = ((i + 2) * 12 + (j + 2)) as isize;
                let x = i32::from(pad[c as usize]);
                let mut sum = 0i32;
                let mut mx = x;
                let mut mn = x;
                for k in 0..2 {
                    let p0 = i32::from(pad[(c - po[k]) as usize]);
                    let p1 = i32::from(pad[(c + po[k]) as usize]);
                    mx = mx.max(p0).max(p1);
                    mn = mn.min(p0).min(p1);
                    if p.pri_str != 0 {
                        sum += pri_taps[k]
                            * (cdef_constrain_shifted(p0 - x, p.pri_str, pri_adj)
                                + cdef_constrain_shifted(p1 - x, p.pri_str, pri_adj));
                    }
                    for o in so[k] {
                        let s0 = i32::from(pad[(c - o) as usize]);
                        let s1 = i32::from(pad[(c + o) as usize]);
                        mx = mx.max(s0).max(s1);
                        mn = mn.min(s0).min(s1);
                        if p.sec_str != 0 {
                            sum += sec_taps[k]
                                * (cdef_constrain_shifted(s0 - x, p.sec_str, sec_adj)
                                    + cdef_constrain_shifted(s1 - x, p.sec_str, sec_adj));
                        }
                    }
                }
                let out = (x + ((8 + sum - i32::from(sum < 0)) >> 4)).clamp(mn, mx);
                dst.set(db + j, out as u16);
            }
        }
        return;
    }

    for r in 0..ph {
        let sy = p.y0 as isize + r as isize - 2;
        if sy >= 0 && sy < p.lim_y {
            let sb = sy as usize * p.stride;
            for col in 0..pw {
                let sx = p.x0 as isize + col as isize - 2;
                if sx >= 0 && sx < p.lim_x {
                    pad[r * 12 + col] = src.get(sb + sx as usize) as i16;
                }
            }
        }
    }
    for i in 0..p.h {
        let db = (p.y0 + i) * p.stride + p.x0;
        for j in 0..p.w {
            let c = ((i + 2) * 12 + (j + 2)) as isize;
            let x = i32::from(src.get(db + j));
            let mut sum = 0i32;
            let mut mx = x;
            let mut mn = x;
            for k in 0..2 {
                for sign in [-1isize, 1] {
                    let pv = i32::from(pad[(c + sign * po[k]) as usize]);
                    if pv >= 0 {
                        sum += pri_taps[k] * cdef_constrain_shifted(pv - x, p.pri_str, pri_adj);
                        mx = mx.max(pv);
                        mn = mn.min(pv);
                    }
                    for o in so[k] {
                        let sv = i32::from(pad[(c + sign * o) as usize]);
                        if sv >= 0 {
                            sum += sec_taps[k] * cdef_constrain_shifted(sv - x, p.sec_str, sec_adj);
                            mx = mx.max(sv);
                            mn = mn.min(sv);
                        }
                    }
                }
            }
            let out = (x + ((8 + sum - i32::from(sum < 0)) >> 4)).clamp(mn, mx);
            dst.set(db + j, out as u16);
        }
    }
}

/// AV1 §7.15 CDEF process, returning a newly allocated `CdefFrame`.
pub(super) fn apply_cdef(
    curr: &FramePlanes,
    seq: &SequenceHeader,
    fh: &FrameHeader,
    mi: &[MiBase],
    cdef_idx: &[i8],
    live: &mut LiveBudget<'_>,
    simd: bool,
) -> ImgResult<FramePlanes> {
    let mut out = curr.clone_budgeted(live)?;
    let sx = usize::from(seq.color.subsampling_x);
    let sy = usize::from(seq.color.subsampling_y);
    let coeff_shift = u32::from(seq.color.bit_depth - 8);
    let cdef_cols = fh.mi_cols.div_ceil(16);
    let y_lim_x = (fh.mi_cols * MI_SIZE) as isize;
    let y_lim_y = (fh.mi_rows * MI_SIZE) as isize;
    let uv_lim_x = ((fh.mi_cols * MI_SIZE) >> sx) as isize;
    let uv_lim_y = ((fh.mi_rows * MI_SIZE) >> sy) as isize;
    let y_damp = i32::from(fh.cdef_damping) + coeff_shift as i32;
    let uv_damp = y_damp - 1;

    let mut r = 0usize;
    while r < fh.mi_rows {
        let mut c = 0usize;
        while c < fh.mi_cols {
            let idx = cdef_idx[(r >> 4) * cdef_cols + (c >> 4)];
            if idx >= 0 {
                let mc = fh.mi_cols;
                let skip = (mi[r * mc + c].flags
                    & mi[(r + 1) * mc + c].flags
                    & mi[r * mc + c + 1].flags
                    & mi[(r + 1) * mc + c + 1].flags
                    & MI_FLAG_SKIP)
                    != 0;
                if !skip {
                    let ui = idx as usize;
                    let y_pri0 = i32::from(fh.cdef_y_pri_strength[ui]) << coeff_shift;
                    let y_sec = i32::from(fh.cdef_y_sec_strength[ui]) << coeff_shift;
                    let uv_pri = i32::from(fh.cdef_uv_pri_strength[ui]) << coeff_shift;
                    let uv_sec = i32::from(fh.cdef_uv_sec_strength[ui]) << coeff_shift;
                    if y_pri0 != 0
                        || y_sec != 0
                        || (seq.color.num_planes > 1 && (uv_pri != 0 || uv_sec != 0))
                    {
                        let (y_dir, var) =
                            if y_pri0 != 0 || (seq.color.num_planes > 1 && uv_pri != 0) {
                                cdef_direction(
                                    curr.plane(0).0,
                                    curr.y_stride,
                                    c * 4,
                                    r * 4,
                                    coeff_shift,
                                )
                            } else {
                                (0, 0)
                            };
                        let dir = if y_pri0 == 0 { 0 } else { y_dir };
                        let var_str = if (var >> 6) != 0 {
                            (floor_log2((var >> 6) as u32) as i32).min(12)
                        } else {
                            0
                        };
                        let y_pri = if var != 0 {
                            (y_pri0 * (4 + var_str) + 8) >> 4
                        } else {
                            0
                        };
                        cdef_filter_block(
                            curr.plane(0).0,
                            &mut out.plane_mut(0).0,
                            &CdefBlockParams {
                                x0: c * 4,
                                y0: r * 4,
                                w: 8,
                                h: 8,
                                stride: curr.y_stride,
                                lim_x: y_lim_x,
                                lim_y: y_lim_y,
                                pri_str: y_pri,
                                sec_str: y_sec,
                                damping: y_damp,
                                dir,
                                coeff_shift,
                                simd,
                            },
                        );
                        if seq.color.num_planes > 1 && (uv_pri != 0 || uv_sec != 0) {
                            let uv_dir = if uv_pri == 0 {
                                0
                            } else {
                                usize::from(t::CDEF_UV_DIR[sx][sy][y_dir])
                            };
                            let bp = CdefBlockParams {
                                x0: (c * 4) >> sx,
                                y0: (r * 4) >> sy,
                                w: 8 >> sx,
                                h: 8 >> sy,
                                stride: curr.uv_stride,
                                lim_x: uv_lim_x,
                                lim_y: uv_lim_y,
                                pri_str: uv_pri,
                                sec_str: uv_sec,
                                damping: uv_damp,
                                dir: uv_dir,
                                coeff_shift,
                                simd,
                            };
                            cdef_filter_block(curr.plane(1).0, &mut out.plane_mut(1).0, &bp);
                            cdef_filter_block(curr.plane(2).0, &mut out.plane_mut(2).0, &bp);
                        }
                    }
                }
            }
            c += 2;
        }
        r += 2;
    }
    Ok(out)
}

// ============================================================================
// §7.16 Superres upscaling
// ============================================================================

struct UpscalePlaneParams {
    src_stride: usize,
    dst_stride: usize,
    down_w: usize,
    up_w: usize,
    h: usize,
    max_x: i64,
    bit_depth: u8,
}

fn upscale_plane(
    src: PlaneRef<'_>,
    dst: &mut PlaneMut<'_>,
    p: &UpscalePlaneParams,
) -> ImgResult<()> {
    if p.up_w <= p.down_w {
        return Err(ImgError::malformed(
            "AV1 superres upscaledPlaneW must exceed downscaledPlaneW",
            None,
        ));
    }
    let dw = p.down_w as i64;
    let uw = p.up_w as i64;
    let step_x = ((dw << SUPERRES_SCALE_BITS) + (uw / 2)) / uw;
    let err = (uw * step_x) - (dw << SUPERRES_SCALE_BITS);
    let mut init_sub_x = (-((uw - dw) << (SUPERRES_SCALE_BITS - 1)) + uw / 2) / uw
        + (1i64 << (SUPERRES_EXTRA_BITS - 1))
        - err / 2;
    init_sub_x &= SUPERRES_SCALE_MASK;
    let start_x = -(1i64 << SUPERRES_SCALE_BITS) + init_sub_x;

    for y in 0..p.h {
        let srow = y * p.src_stride;
        let drow = y * p.dst_stride;
        for x in 0..p.up_w {
            let src_x = start_x + (x as i64) * step_x;
            let px_x = src_x >> SUPERRES_SCALE_BITS;
            let sub = ((src_x & SUPERRES_SCALE_MASK) >> SUPERRES_EXTRA_BITS) as usize;
            let filt = &t::UPSCALE_FILTER[sub];
            let mut sum = 0i32;
            for (k, &wt) in filt.iter().enumerate().take(SUPERRES_FILTER_TAPS) {
                let sx = (px_x + (k as i64) - SUPERRES_FILTER_OFFSET).clamp(0, p.max_x) as usize;
                sum += i32::from(src.get(srow + sx)) * i32::from(wt);
            }
            dst.set(drow + x, clip1(round2_i32(sum, FILTER_BITS), p.bit_depth));
        }
    }
    Ok(())
}

/// AV1 §7.16 horizontal superres upscaling.
pub(super) fn apply_superres(
    src: &FramePlanes,
    seq: &SequenceHeader,
    fh: &FrameHeader,
    live: &mut LiveBudget<'_>,
) -> ImgResult<FramePlanes> {
    let sx = u32::from(seq.color.subsampling_x);
    let sy = u32::from(seq.color.subsampling_y);
    let fw = fh.frame_width as i32;
    let uw = fh.upscaled_width as i32;
    let fht = fh.frame_height as i32;
    let y_up_w = fh.upscaled_width as usize;
    let y_h = fh.frame_height as usize;
    let (uv_up_w, uv_h) = if seq.color.num_planes > 1 {
        (round2_i32(uw, sx) as usize, round2_i32(fht, sy) as usize)
    } else {
        (0, 0)
    };
    let mut out = FramePlanes::alloc(
        (y_up_w, y_h),
        (uv_up_w, uv_h),
        seq.color.bit_depth > 8,
        live,
    )?;
    let (mut out_y, out_y_stride) = out.plane_mut(0);
    upscale_plane(
        src.plane(0).0,
        &mut out_y,
        &UpscalePlaneParams {
            src_stride: src.y_stride,
            dst_stride: out_y_stride,
            down_w: fh.frame_width as usize,
            up_w: y_up_w,
            h: y_h,
            max_x: (fh.mi_cols * MI_SIZE - 1) as i64,
            bit_depth: seq.color.bit_depth,
        },
    )?;
    if seq.color.num_planes > 1 {
        let up = UpscalePlaneParams {
            src_stride: src.uv_stride,
            dst_stride: out.uv_stride,
            down_w: round2_i32(fw, sx) as usize,
            up_w: uv_up_w,
            h: uv_h,
            max_x: ((fh.mi_cols >> sx) * MI_SIZE - 1) as i64,
            bit_depth: seq.color.bit_depth,
        };
        upscale_plane(src.plane(1).0, &mut out.plane_mut(1).0, &up)?;
        upscale_plane(src.plane(2).0, &mut out.plane_mut(2).0, &up)?;
    }
    Ok(out)
}

// ============================================================================
// §7.17 Loop restoration (Wiener & Self-Guided)
// ============================================================================

struct LrSource<'a> {
    curr: PlaneRef<'a>,
    cdef: PlaneRef<'a>,
    stride: usize,
    end_x: isize,
    end_y: isize,
    stripe_start_y: isize,
    stripe_end_y: isize,
    bit_depth: u8,
}

impl LrSource<'_> {
    /// AV1 §7.17.6 `get_source_sample`.
    #[inline]
    fn get(&self, x: isize, y: isize) -> u16 {
        let cx = x.clamp(0, self.end_x) as usize;
        let cy = y.clamp(0, self.end_y);
        if cy < self.stripe_start_y {
            let ry = cy.max(self.stripe_start_y - 2) as usize;
            self.curr.get(ry * self.stride + cx)
        } else if cy > self.stripe_end_y {
            let ry = cy.min(self.stripe_end_y + 2) as usize;
            self.curr.get(ry * self.stride + cx)
        } else {
            self.cdef.get(cy as usize * self.stride + cx)
        }
    }
}

#[inline]
fn wiener_coeffs(c: [i8; 3]) -> [i32; 7] {
    let c0 = i32::from(c[0]);
    let c1 = i32::from(c[1]);
    let c2 = i32::from(c[2]);
    [c0, c1, c2, 128 - 2 * (c0 + c1 + c2), c2, c1, c0]
}

const LR_CHUNK: usize = 32;

/// AV1 §7.17.4 Wiener filter on a chunk (`w, h <= 32`) within one stripe & unit.
fn lr_wiener_chunk(
    src: &LrSource<'_>,
    dst: &mut PlaneMut<'_>,
    rect: (usize, usize, usize, usize),
    wiener: [[i8; 3]; 2],
    simd: bool,
) {
    let (x, y, w, h) = rect;
    #[cfg(not(feature = "simd"))]
    let _ = simd;
    #[cfg(feature = "simd")]
    if simd
        && matches!(src.bit_depth, 10 | 12)
        && w <= LR_CHUNK
        && h <= LR_CHUNK
        && let (PlaneRef::High(curr), PlaneRef::High(cdef), PlaneMut::High(d)) =
            (src.curr, src.cdef, &mut *dst)
    {
        let mut pad = [[0u16; LR_CHUNK + 6]; LR_CHUNK + 6];
        let x_interior = x >= 3 && (x + w + 2) as isize <= src.end_x;
        let pw = w + 6;
        for (r, prow) in pad[..h + 6].iter_mut().enumerate() {
            let cy = (y as isize + r as isize - 3).clamp(0, src.end_y);
            let (plane, ry) = if cy < src.stripe_start_y {
                (curr, cy.max(src.stripe_start_y - 2) as usize)
            } else if cy > src.stripe_end_y {
                (curr, cy.min(src.stripe_end_y + 2) as usize)
            } else {
                (cdef, cy as usize)
            };
            let srow = &plane[ry * src.stride..];
            if x_interior {
                prow[..pw].copy_from_slice(&srow[x - 3..x - 3 + pw]);
            } else {
                for (c, cell) in prow[..pw].iter_mut().enumerate() {
                    let cx = (x as isize + c as isize - 3).clamp(0, src.end_x) as usize;
                    *cell = srow[cx];
                }
            }
        }
        libimg_simd::av1_wiener_chunk_u16(
            &pad[..h + 6],
            &mut d[y * src.stride + x..],
            src.stride,
            (w, h),
            wiener,
            src.bit_depth,
        );
        return;
    }
    let (r0, r1, _) = inter_rounding(src.bit_depth, false);
    let vf = wiener_coeffs(wiener[0]);
    let hf = wiener_coeffs(wiener[1]);
    let bd = u32::from(src.bit_depth);
    let offset = 1i32 << (bd + FILTER_BITS - r0 - 1);
    let limit = (1i32 << (bd + 1 + FILTER_BITS - r0)) - 1;
    let lo = -offset;
    let hi = limit - offset;

    let mut inter = [[0i32; LR_CHUNK]; LR_CHUNK + 6];
    let mut row_pad = [0i32; LR_CHUNK + 6];
    for (r, irow) in inter[..h + 6].iter_mut().enumerate() {
        let sy = y as isize + r as isize - 3;
        for (c, cell) in row_pad[..w + 6].iter_mut().enumerate() {
            *cell = i32::from(src.get(x as isize + c as isize - 3, sy));
        }
        for (c, cell) in irow[..w].iter_mut().enumerate() {
            let s = hf[0] * (row_pad[c] + row_pad[c + 6])
                + hf[1] * (row_pad[c + 1] + row_pad[c + 5])
                + hf[2] * (row_pad[c + 2] + row_pad[c + 4])
                + hf[3] * row_pad[c + 3];
            *cell = round2_i32(s, r0).clamp(lo, hi);
        }
    }
    let mut row_out = [0u16; LR_CHUNK];
    for r in 0..h {
        let (r_0, r_1, r_2, r_3, r_4, r_5, r_6) = (
            &inter[r],
            &inter[r + 1],
            &inter[r + 2],
            &inter[r + 3],
            &inter[r + 4],
            &inter[r + 5],
            &inter[r + 6],
        );
        for (c, out) in row_out[..w].iter_mut().enumerate() {
            let s = vf[0] * (r_0[c] + r_6[c])
                + vf[1] * (r_1[c] + r_5[c])
                + vf[2] * (r_2[c] + r_4[c])
                + vf[3] * r_3[c];
            *out = clip1(round2_i32(s, r1), src.bit_depth);
        }
        dst.write_row((y + r) * src.stride + x, &row_out[..w]);
    }
}

/// AV1 §7.17.3 box filter on a chunk (`w, h <= 32`, `y` even).
fn sgr_box_filter(
    src: &LrSource<'_>,
    pad: &[[u16; LR_CHUNK + 6]; LR_CHUNK + 6],
    rect: (usize, usize, usize, usize),
    params: (usize, i64, usize),
    flt: &mut [[i32; LR_CHUNK]; LR_CHUNK],
) {
    let (x, y, w, h) = rect;
    let (r, eps, pass) = params;
    if r == 0 {
        return;
    }
    let n = ((2 * r + 1) * (2 * r + 1)) as i64;
    let n2e = n * n * eps;
    let s = ((1i64 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
    let one_over_n = ((1i64 << SGRPROJ_RECIP_BITS) + n / 2) / n;
    let bd_shift = u32::from(src.bit_depth - 8);

    // Build horizontal prefix sums of pad rows (pad[3 + i][3 + j] == src(x + j, y + i)).
    let mut h_sum = [[0u32; LR_CHUNK + 7]; LR_CHUNK + 6];
    let mut h_sq = [[0u32; LR_CHUNK + 7]; LR_CHUNK + 6];
    for py in (2 - r)..=(h + 3 + r) {
        let mut sb = 0u32;
        let mut sa = 0u32;
        for px in (2 - r)..=(w + 3 + r) {
            let v = u32::from(pad[py][px]);
            sb += v;
            sa += v * v;
            h_sum[py][px + 1] = sb;
            h_sq[py][px + 1] = sa;
        }
    }

    let mut a_arr = [[0i32; LR_CHUNK + 2]; LR_CHUNK + 2];
    let mut b_arr = [[0i32; LR_CHUNK + 2]; LR_CHUNK + 2];
    // ii = i + 1 for spec i in -1..=h.
    for ii in 0..h + 2 {
        // When pass == 0, only odd spec i (even ii) are used.
        if pass == 0 && (ii & 1) != 0 {
            continue;
        }
        let cy = ii + 2; // 3 + (ii - 1)
        for jj in 0..w + 2 {
            let cx = jj + 2;
            let x_lo = cx - r;
            let x_hi = cx + r + 1;
            let mut a_raw = 0u64;
            let mut b_raw = 0u64;
            for py in (cy - r)..=(cy + r) {
                a_raw += u64::from(h_sq[py][x_hi] - h_sq[py][x_lo]);
                b_raw += u64::from(h_sum[py][x_hi] - h_sum[py][x_lo]);
            }
            let a = round2_i64_wide(a_raw as i64, 2 * bd_shift);
            let b = b_raw as i64;
            let d = round2_i64_wide(b, bd_shift);
            let p = (a * n - d * d).max(0);
            let z = round2_i64_wide(p * s, SGRPROJ_MTABLE_BITS);
            let a2 = if z >= 255 {
                256
            } else if z == 0 {
                1
            } else {
                ((z << SGRPROJ_SGR_BITS) + (z / 2)) / (z + 1)
            };
            let b2 = ((1i64 << SGRPROJ_SGR_BITS) - a2) * b * one_over_n;
            a_arr[ii][jj] = a2 as i32;
            b_arr[ii][jj] = round2_i64_wide(b2, SGRPROJ_RECIP_BITS) as i32;
        }
    }

    for i in 0..h {
        let shift = if pass == 0 && (i & 1) != 0 { 4 } else { 5 };
        let out_shift = SGRPROJ_SGR_BITS + shift - SGRPROJ_RST_BITS;
        let crow = (y + i) * src.stride + x;
        for j in 0..w {
            let (a, b) = if pass == 0 {
                if (i & 1) == 0 {
                    // spec i even -> i-1 (ii=i) and i+1 (ii=i+2) are odd.
                    let aa = 5
                        * (a_arr[i][j] + a_arr[i][j + 2] + a_arr[i + 2][j] + a_arr[i + 2][j + 2])
                        + 6 * (a_arr[i][j + 1] + a_arr[i + 2][j + 1]);
                    let bb = 5
                        * (b_arr[i][j] + b_arr[i][j + 2] + b_arr[i + 2][j] + b_arr[i + 2][j + 2])
                        + 6 * (b_arr[i][j + 1] + b_arr[i + 2][j + 1]);
                    (aa, bb)
                } else {
                    // spec i odd -> only i (ii=i+1) is odd.
                    let aa = 5 * (a_arr[i + 1][j] + a_arr[i + 1][j + 2]) + 6 * a_arr[i + 1][j + 1];
                    let bb = 5 * (b_arr[i + 1][j] + b_arr[i + 1][j + 2]) + 6 * b_arr[i + 1][j + 1];
                    (aa, bb)
                }
            } else {
                let aa = 3
                    * (a_arr[i][j] + a_arr[i][j + 2] + a_arr[i + 2][j] + a_arr[i + 2][j + 2])
                    + 4 * (a_arr[i][j + 1]
                        + a_arr[i + 1][j]
                        + a_arr[i + 1][j + 1]
                        + a_arr[i + 1][j + 2]
                        + a_arr[i + 2][j + 1]);
                let bb = 3
                    * (b_arr[i][j] + b_arr[i][j + 2] + b_arr[i + 2][j] + b_arr[i + 2][j + 2])
                    + 4 * (b_arr[i][j + 1]
                        + b_arr[i + 1][j]
                        + b_arr[i + 1][j + 1]
                        + b_arr[i + 1][j + 2]
                        + b_arr[i + 2][j + 1]);
                (aa, bb)
            };
            let v = i64::from(a) * i64::from(src.cdef.get(crow + j)) + i64::from(b);
            flt[i][j] = round2_i64_wide(v, out_shift) as i32;
        }
    }
}

/// AV1 §7.17.2 self-guided restoration on a chunk (`w, h <= 32`, `y` even).
fn lr_sgr_chunk(
    src: &LrSource<'_>,
    dst: &mut PlaneMut<'_>,
    rect: (usize, usize, usize, usize),
    unit: &LrUnit,
) {
    let (x, y, w, h) = rect;
    let sp = t::SGR_PARAMS[usize::from(unit.sgr_set)];
    let r0 = usize::from(sp[0]);
    let eps0 = i64::from(sp[1]);
    let r1 = usize::from(sp[2]);
    let eps1 = i64::from(sp[3]);

    let mut pad = [[0u16; LR_CHUNK + 6]; LR_CHUNK + 6];
    for (py, row) in pad[..h + 6].iter_mut().enumerate() {
        let sy = y as isize + py as isize - 3;
        for (px, cell) in row[..w + 6].iter_mut().enumerate() {
            *cell = src.get(x as isize + px as isize - 3, sy);
        }
    }
    let mut flt0 = [[0i32; LR_CHUNK]; LR_CHUNK];
    let mut flt1 = [[0i32; LR_CHUNK]; LR_CHUNK];
    sgr_box_filter(src, &pad, rect, (r0, eps0, 0), &mut flt0);
    sgr_box_filter(src, &pad, rect, (r1, eps1, 1), &mut flt1);

    let w0 = i64::from(unit.sgr_xqd[0]);
    let w1 = i64::from(unit.sgr_xqd[1]);
    let w2 = (1i64 << SGRPROJ_PRJ_BITS) - w0 - w1;
    let shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
    for i in 0..h {
        let row = (y + i) * src.stride + x;
        for j in 0..w {
            let u = i64::from(src.cdef.get(row + j)) << SGRPROJ_RST_BITS;
            let mut v = w1 * u;
            v += w0 * if r0 != 0 { i64::from(flt0[i][j]) } else { u };
            v += w2 * if r1 != 0 { i64::from(flt1[i][j]) } else { u };
            dst.set(
                row + j,
                clip1(round2_i64_wide(v, shift) as i32, src.bit_depth),
            );
        }
    }
}

/// AV1 §7.17 loop restoration process.
pub(super) fn apply_loop_restoration(
    up_curr: &FramePlanes,
    up_cdef: &FramePlanes,
    seq: &SequenceHeader,
    fh: &FrameHeader,
    lr_units: &[Vec<LrUnit>; 3],
    live: &mut LiveBudget<'_>,
    simd: bool,
) -> ImgResult<FramePlanes> {
    let mut out = up_cdef.clone_budgeted(live)?;
    let sx = usize::from(seq.color.subsampling_x);
    let sy = usize::from(seq.color.subsampling_y);
    let uw = fh.upscaled_width as i32;
    let fht = fh.frame_height as i32;
    let num_stripes = (fh.frame_height as usize + 7) / 64 + 1;

    for (plane, units) in lr_units.iter().enumerate().take(seq.color.num_planes) {
        if fh.frame_restoration_type[plane] == RESTORE_NONE {
            continue;
        }
        let (sub_x, sub_y) = if plane == 0 { (0, 0) } else { (sx, sy) };
        let pw = round2_i32(uw, sub_x as u32) as usize;
        let ph = round2_i32(fht, sub_y as u32) as usize;
        let unit_size = fh.loop_restoration_size[plane] as usize;
        let unit_rows = count_units_in_frame(unit_size, ph);
        let unit_cols = count_units_in_frame(unit_size, pw);
        let (curr_s, stride) = up_curr.plane(plane);
        let (cdef_s, _) = up_cdef.plane(plane);
        let (mut dst_s, _) = out.plane_mut(plane);

        for stripe in 0..num_stripes {
            let stripe_start = (-8isize + (stripe as isize) * 64) >> sub_y;
            let stripe_end = stripe_start + (64isize >> sub_y) - 1;
            let y0 = stripe_start.max(0) as usize;
            let y1 = ((stripe_end + 1) as usize).min(ph);
            if y0 >= y1 {
                continue;
            }
            // Note: stripe height is 64 >> sub_y, and unit_size >= 32 (always a
            // multiple of 64 >> sub_y), so every sample in the stripe shares unit_row.
            let unit_row = (unit_rows - 1).min(((stripe * 64) >> sub_y) / unit_size);
            let src = LrSource {
                curr: curr_s,
                cdef: cdef_s,
                stride,
                end_x: (pw - 1) as isize,
                end_y: (ph - 1) as isize,
                stripe_start_y: stripe_start,
                stripe_end_y: stripe_end,
                bit_depth: seq.color.bit_depth,
            };
            for uc in 0..unit_cols {
                let unit = &units[unit_row * unit_cols + uc];
                if unit.lr_type == RESTORE_NONE {
                    continue;
                }
                let x0 = uc * unit_size;
                let x1 = if uc + 1 == unit_cols {
                    pw
                } else {
                    (x0 + unit_size).min(pw)
                };
                if x0 >= x1 {
                    continue;
                }
                let mut cy = y0;
                while cy < y1 {
                    let ch = (y1 - cy).min(LR_CHUNK);
                    let mut cx = x0;
                    while cx < x1 {
                        let cw = (x1 - cx).min(LR_CHUNK);
                        if unit.lr_type == RESTORE_WIENER {
                            lr_wiener_chunk(&src, &mut dst_s, (cx, cy, cw, ch), unit.wiener, simd);
                        } else if unit.lr_type == RESTORE_SGRPROJ {
                            lr_sgr_chunk(&src, &mut dst_s, (cx, cy, cw, ch), unit);
                        }
                        cx += cw;
                    }
                    cy += ch;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// §7.18.3 Film grain synthesis
// ============================================================================

#[inline]
fn grain_rand(reg: &mut u16, bits: u32) -> usize {
    let r = *reg;
    let bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
    let next = (r >> 1) | (bit << 15);
    *reg = next;
    ((next >> (16 - bits)) & ((1u16 << bits) - 1)) as usize
}

fn build_scaling_lut(num: usize, xs: &[u8], ys: &[u8]) -> [i32; 256] {
    let mut lut = [0i32; 256];
    if num == 0 {
        return lut;
    }
    let x0 = usize::from(xs[0]);
    lut[..x0].fill(i32::from(ys[0]));
    for i in 0..num - 1 {
        let dy = i32::from(ys[i + 1]) - i32::from(ys[i]);
        let dx = i32::from(xs[i + 1]) - i32::from(xs[i]);
        let delta = dy * ((65536 + (dx >> 1)) / dx);
        let base_x = usize::from(xs[i]);
        let base_y = i32::from(ys[i]);
        for x in 0..dx {
            lut[base_x + x as usize] = base_y + ((x * delta + 32768) >> 16);
        }
    }
    let xl = usize::from(xs[num - 1]);
    lut[xl..].fill(i32::from(ys[num - 1]));
    lut
}

#[inline]
fn scale_lut(lut: &[i32; 256], index: i32, bit_depth: u8) -> i32 {
    let shift = u32::from(bit_depth - 8);
    let x = (index >> shift).clamp(0, 255) as usize;
    if bit_depth == 8 || x == 255 {
        lut[x]
    } else {
        let rem = index - ((x as i32) << shift);
        lut[x] + round2_i32((lut[x + 1] - lut[x]) * rem, shift)
    }
}

pub(super) struct GrainCtx<'a> {
    pub(super) params: &'a FilmGrainParams,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) bit_depth: u8,
    pub(super) mono_chrome: bool,
    pub(super) sub_x: usize,
    pub(super) sub_y: usize,
    pub(super) matrix_coefficients: u8,
}

/// AV1 §7.18.3 film grain synthesis (in-place on `planes`, streaming 1 stripe at a time).
pub(super) fn apply_film_grain(
    planes: &mut FramePlanes,
    ctx: &GrainCtx<'_>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let g = ctx.params;
    if !g.apply_grain {
        return Ok(());
    }
    let bd = ctx.bit_depth;
    let bd_shift = u32::from(bd - 8);
    let grain_center = 128i32 << bd_shift;
    let grain_min = -grain_center;
    let grain_max = (256i32 << bd_shift) - 1 - grain_center;
    let w_shift = 12 - u32::from(bd) + u32::from(g.grain_scale_shift);
    let ar_shift = u32::from(g.ar_coeff_shift_minus_6) + 6;
    let lag = isize::from(g.ar_coeff_lag);
    let num_planes = if ctx.mono_chrome { 1 } else { 3 };

    let mut luma_grain = live.alloc_filled(73 * 82, 0i16)?;
    let mut reg = g.grain_seed;
    if g.num_y_points > 0 {
        for cell in &mut luma_grain {
            let v = i32::from(t::GAUSSIAN_SEQUENCE[grain_rand(&mut reg, 11)]);
            *cell = round2_i32(v, w_shift) as i16;
        }
        for y in 3..73usize {
            for x in 3..(82 - 3) {
                let mut s = 0i32;
                let mut pos = 0usize;
                for dr in -lag..=0 {
                    for dc in -lag..=lag {
                        if dr == 0 && dc == 0 {
                            break;
                        }
                        let c = i32::from(g.ar_coeffs_y_plus_128[pos]) - 128;
                        let gy = (y as isize + dr) as usize;
                        let gx = (x as isize + dc) as usize;
                        s += i32::from(luma_grain[gy * 82 + gx]) * c;
                        pos += 1;
                    }
                }
                let cur = i32::from(luma_grain[y * 82 + x]);
                luma_grain[y * 82 + x] =
                    (cur + round2_i32(s, ar_shift)).clamp(grain_min, grain_max) as i16;
            }
        }
    }

    let cw = if ctx.sub_x != 0 { 44usize } else { 82 };
    let ch = if ctx.sub_y != 0 { 38usize } else { 73 };
    let has_cb = !ctx.mono_chrome && (g.num_cb_points > 0 || g.chroma_scaling_from_luma);
    let has_cr = !ctx.mono_chrome && (g.num_cr_points > 0 || g.chroma_scaling_from_luma);
    let mut cb_grain = if num_planes > 1 {
        live.alloc_filled(ch * cw, 0i16)?
    } else {
        Vec::new()
    };
    let mut cr_grain = if num_planes > 1 {
        live.alloc_filled(ch * cw, 0i16)?
    } else {
        Vec::new()
    };
    if num_planes > 1 {
        if has_cb {
            reg = g.grain_seed ^ 0xB524;
            for cell in &mut cb_grain {
                let v = i32::from(t::GAUSSIAN_SEQUENCE[grain_rand(&mut reg, 11)]);
                *cell = round2_i32(v, w_shift) as i16;
            }
        }
        if has_cr {
            reg = g.grain_seed ^ 0x49D8;
            for cell in &mut cr_grain {
                let v = i32::from(t::GAUSSIAN_SEQUENCE[grain_rand(&mut reg, 11)]);
                *cell = round2_i32(v, w_shift) as i16;
            }
        }
        if has_cb || has_cr {
            for y in 3..ch {
                for x in 3..(cw - 3) {
                    let (mut s0, mut s1, mut pos) = (0i32, 0i32, 0usize);
                    for dr in -lag..=0 {
                        for dc in -lag..=lag {
                            let c0 = i32::from(g.ar_coeffs_cb_plus_128[pos]) - 128;
                            let c1 = i32::from(g.ar_coeffs_cr_plus_128[pos]) - 128;
                            if dr == 0 && dc == 0 {
                                if g.num_y_points > 0 {
                                    let lx = ((x - 3) << ctx.sub_x) + 3;
                                    let ly = ((y - 3) << ctx.sub_y) + 3;
                                    let mut luma = 0i32;
                                    for i in 0..=ctx.sub_y {
                                        for j in 0..=ctx.sub_x {
                                            luma += i32::from(luma_grain[(ly + i) * 82 + lx + j]);
                                        }
                                    }
                                    luma = round2_i32(luma, (ctx.sub_x + ctx.sub_y) as u32);
                                    s0 += luma * c0;
                                    s1 += luma * c1;
                                }
                                break;
                            }
                            let gi = (y as isize + dr) as usize * cw + (x as isize + dc) as usize;
                            s0 += i32::from(cb_grain[gi]) * c0;
                            s1 += i32::from(cr_grain[gi]) * c1;
                            pos += 1;
                        }
                    }
                    let idx = y * cw + x;
                    cb_grain[idx] = (i32::from(cb_grain[idx]) + round2_i32(s0, ar_shift))
                        .clamp(grain_min, grain_max) as i16;
                    cr_grain[idx] = (i32::from(cr_grain[idx]) + round2_i32(s1, ar_shift))
                        .clamp(grain_min, grain_max) as i16;
                }
            }
        }
    }

    let lut_y = build_scaling_lut(
        usize::from(g.num_y_points),
        &g.point_y_value,
        &g.point_y_scaling,
    );
    let lut_cb = if g.chroma_scaling_from_luma {
        lut_y
    } else {
        build_scaling_lut(
            usize::from(g.num_cb_points),
            &g.point_cb_value,
            &g.point_cb_scaling,
        )
    };
    let lut_cr = if g.chroma_scaling_from_luma {
        lut_y
    } else {
        build_scaling_lut(
            usize::from(g.num_cr_points),
            &g.point_cr_value,
            &g.point_cr_scaling,
        )
    };

    let w = ctx.width;
    let h = ctx.height;
    let sw = [
        w + 34,
        if num_planes > 1 {
            ((w + ctx.sub_x) >> ctx.sub_x) + 34
        } else {
            0
        },
        if num_planes > 1 {
            ((w + ctx.sub_x) >> ctx.sub_x) + 34
        } else {
            0
        },
    ];
    let sh = [34usize, 34 >> ctx.sub_y, 34 >> ctx.sub_y];
    let mut stripe = [
        live.alloc_filled(sh[0] * sw[0], 0i16)?,
        live.alloc_filled(sh[1] * sw[1], 0i16)?,
        live.alloc_filled(sh[2] * sw[2], 0i16)?,
    ];
    let mut prev_tail = [
        live.alloc_filled(2 * sw[0], 0i16)?,
        live.alloc_filled(2 * sw[1], 0i16)?,
        live.alloc_filled(2 * sw[2], 0i16)?,
    ];

    let (min_val, max_luma, max_chroma) = if g.clip_to_restricted_range {
        let ml = 235i32 << bd_shift;
        let mc = if ctx.matrix_coefficients == 0 {
            ml
        } else {
            240i32 << bd_shift
        };
        (16i32 << bd_shift, ml, mc)
    } else {
        let m = (256i32 << bd_shift) - 1;
        (0, m, m)
    };
    let scaling_shift = u32::from(g.grain_scaling_minus_8) + 8;
    let half_h = h.div_ceil(2);
    let half_w = w.div_ceil(2);
    let uv_w = (w + ctx.sub_x) >> ctx.sub_x;
    let uv_h = (h + ctx.sub_y) >> ctx.sub_y;

    let mut luma_num = 0usize;
    let mut y_half = 0usize;
    while y_half < half_h {
        reg = g.grain_seed
            ^ ((((luma_num * 37 + 178) & 255) as u16) << 8)
            ^ (((luma_num * 173 + 105) & 255) as u16);
        let mut x_half = 0usize;
        while x_half < half_w {
            let rnd = grain_rand(&mut reg, 8);
            let off_x = rnd >> 4;
            let off_y = rnd & 15;
            for p in 0..num_planes {
                let psx = if p > 0 { ctx.sub_x } else { 0 };
                let psy = if p > 0 { ctx.sub_y } else { 0 };
                let pox = if psx != 0 { 6 + off_x } else { 9 + off_x * 2 };
                let poy = if psy != 0 { 6 + off_y } else { 9 + off_y * 2 };
                let (gbuf, gw) = match p {
                    0 => (&luma_grain, 82),
                    1 => (&cb_grain, cw),
                    _ => (&cr_grain, cw),
                };
                let bh = 34 >> psy;
                let bw = 34 >> psx;
                let psw = sw[p];
                for i in 0..bh {
                    for j in 0..bw {
                        let mut gv = i32::from(gbuf[(poy + i) * gw + pox + j]);
                        let dx = if psx == 0 { x_half * 2 + j } else { x_half + j };
                        if psx == 0 {
                            if j < 2 && g.overlap_flag && x_half > 0 {
                                let old = i32::from(stripe[p][i * psw + dx]);
                                let bl = if j == 0 {
                                    old * 27 + gv * 17
                                } else {
                                    old * 17 + gv * 27
                                };
                                gv = round2_i32(bl, 5).clamp(grain_min, grain_max);
                            }
                        } else if j == 0 && g.overlap_flag && x_half > 0 {
                            let old = i32::from(stripe[p][i * psw + dx]);
                            gv = round2_i32(old * 23 + gv * 22, 5).clamp(grain_min, grain_max);
                        }
                        stripe[p][i * psw + dx] = gv as i16;
                    }
                }
            }
            x_half += 16;
        }

        // Blend vertical overlap with previous stripe, then save this stripe's tail.
        for p in 0..num_planes {
            let psy = if p > 0 { ctx.sub_y } else { 0 };
            let pw = if p > 0 { uv_w } else { w };
            let psw = sw[p];
            if luma_num > 0 && g.overlap_flag {
                if psy == 0 {
                    for i in 0..2 {
                        for x in 0..pw {
                            let old = i32::from(prev_tail[p][i * psw + x]);
                            let gv = i32::from(stripe[p][i * psw + x]);
                            let bl = if i == 0 {
                                old * 27 + gv * 17
                            } else {
                                old * 17 + gv * 27
                            };
                            stripe[p][i * psw + x] =
                                round2_i32(bl, 5).clamp(grain_min, grain_max) as i16;
                        }
                    }
                } else {
                    for x in 0..pw {
                        let old = i32::from(prev_tail[p][x]);
                        let gv = i32::from(stripe[p][x]);
                        stripe[p][x] =
                            round2_i32(old * 23 + gv * 22, 5).clamp(grain_min, grain_max) as i16;
                    }
                }
            }
            let tail_rows = if psy == 0 { 2 } else { 1 };
            let tail_base = if psy == 0 { 32 } else { 16 };
            for i in 0..tail_rows {
                prev_tail[p][i * psw..i * psw + pw]
                    .copy_from_slice(&stripe[p][(tail_base + i) * psw..(tail_base + i) * psw + pw]);
            }
        }

        // Apply chroma FIRST (reads unmodified OutY in this stripe).
        if has_cb || has_cr {
            let cy0 = luma_num << (5 - ctx.sub_y);
            let cy1 = (cy0 + (32 >> ctx.sub_y)).min(uv_h);
            for y in cy0..cy1 {
                let i = y - cy0;
                let ly = y << ctx.sub_y;
                for x in 0..uv_w {
                    let lx = x << ctx.sub_x;
                    let avg_luma = if ctx.sub_x != 0 {
                        let lnx = (lx + 1).min(w - 1);
                        round2_i32(
                            i32::from(planes.y.get(ly * planes.y_stride + lx))
                                + i32::from(planes.y.get(ly * planes.y_stride + lnx)),
                            1,
                        )
                    } else {
                        i32::from(planes.y.get(ly * planes.y_stride + lx))
                    };
                    let ui = y * planes.uv_stride + x;
                    if has_cb {
                        let (mut up, _) = planes.plane_mut(1);
                        let orig = i32::from(up.get(ui));
                        let merged = if g.chroma_scaling_from_luma {
                            avg_luma
                        } else {
                            let comb = avg_luma * (i32::from(g.cb_luma_mult) - 128)
                                + orig * (i32::from(g.cb_mult) - 128);
                            i32::from(clip1(
                                (comb >> 6) + ((i32::from(g.cb_offset) - 256) << bd_shift),
                                bd,
                            ))
                        };
                        let n = i32::from(stripe[1][i * sw[1] + x]);
                        let ns = round2_i32(scale_lut(&lut_cb, merged, bd) * n, scaling_shift);
                        up.set(ui, (orig + ns).clamp(min_val, max_chroma) as u16);
                    }
                    if has_cr {
                        let (mut vp, _) = planes.plane_mut(2);
                        let orig = i32::from(vp.get(ui));
                        let merged = if g.chroma_scaling_from_luma {
                            avg_luma
                        } else {
                            let comb = avg_luma * (i32::from(g.cr_luma_mult) - 128)
                                + orig * (i32::from(g.cr_mult) - 128);
                            i32::from(clip1(
                                (comb >> 6) + ((i32::from(g.cr_offset) - 256) << bd_shift),
                                bd,
                            ))
                        };
                        let n = i32::from(stripe[2][i * sw[2] + x]);
                        let ns = round2_i32(scale_lut(&lut_cr, merged, bd) * n, scaling_shift);
                        vp.set(ui, (orig + ns).clamp(min_val, max_chroma) as u16);
                    }
                }
            }
        }

        // Apply luma.
        if g.num_y_points > 0 {
            let ly0 = luma_num * 32;
            let ly1 = (ly0 + 32).min(h);
            for y in ly0..ly1 {
                let i = y - ly0;
                let row = y * planes.y_stride;
                for x in 0..w {
                    let orig = i32::from(planes.y.get(row + x));
                    let n = i32::from(stripe[0][i * sw[0] + x]);
                    let ns = round2_i32(scale_lut(&lut_y, orig, bd) * n, scaling_shift);
                    planes
                        .y
                        .set(row + x, (orig + ns).clamp(min_val, max_luma) as u16);
                }
            }
        }

        luma_num += 1;
        y_half += 16;
    }

    for v in prev_tail {
        live.release_vec(v);
    }
    for v in stripe {
        live.release_vec(v);
    }
    live.release_vec(cr_grain);
    live.release_vec(cb_grain);
    live.release_vec(luma_grain);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpf_chunk_u8_matches_scalar_all_lengths() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u32 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 32) as u32
        };
        let stride = 32usize;
        let h = 32usize;
        for filter_len in [4u8, 6, 8, 16] {
            for (limit, blimit, thresh) in [(4u8, 12, 1), (20, 60, 4), (63, 180, 10), (255, 255, 0)]
            {
                let e = LpfEdgeU8 {
                    limit,
                    blimit,
                    thresh,
                    filter_len,
                };
                for count in [1usize, 3, 4, 7, 8, 12, 15, 16] {
                    for mode in 0..3u32 {
                        let mut src = vec![0u8; stride * h];
                        for v in &mut src {
                            *v = match mode {
                                0 => (127 + (next() % 3)) as u8,  // flat & near-flat
                                1 => (120 + (next() % 16)) as u8, // mixed flat/hev/masked
                                _ => (next() & 0xFF) as u8,       // full range incl. 0/255
                            };
                        }
                        let base = 8 * stride + 8;
                        let mut a = src.clone();
                        let mut b = src.clone();
                        flush_lpf_h_u8(&mut a, base, stride, count, e, false);
                        for k in 0..count {
                            filter_sample_u8(&mut b, base + k, stride, e);
                        }
                        assert_eq!(a, b, "h fl={filter_len} count={count} mode={mode}");

                        let mut a = src.clone();
                        let mut b = src;
                        flush_lpf_v_u8(&mut a, base, stride, count, e, false);
                        for k in 0..count {
                            filter_sample_u8(&mut b, base + k * stride, 1, e);
                        }
                        assert_eq!(a, b, "v fl={filter_len} count={count} mode={mode}");
                    }
                }
            }
        }
    }
}
