//! AV1 §7.11.2 intra prediction, §7.11.4 palette prediction, and §7.11.5
//! chroma-from-luma (CfL) prediction.

use super::super::av1_common::{clip1, round2_i32, round2_signed, smooth_weights};
use super::super::av1_tables as t;
use super::Samples;

// Intra prediction modes (§6.10.22–6.10.23).
pub(super) const DC_PRED: u8 = 0;
pub(super) const V_PRED: u8 = 1;
pub(super) const H_PRED: u8 = 2;
pub(super) const D67_PRED: u8 = 8;
pub(super) const SMOOTH_PRED: u8 = 9;
pub(super) const SMOOTH_V_PRED: u8 = 10;
pub(super) const SMOOTH_H_PRED: u8 = 11;
pub(super) const UV_CFL_PRED: u8 = 13;

const ANGLE_STEP: i32 = 3;
const INTRA_FILTER_SCALE_BITS: u32 = 4;
const EDGE_OFF: usize = 2;
const EDGE_CAP: usize = 260;

#[inline]
pub(super) const fn is_directional_mode(mode: u8) -> bool {
    mode >= V_PRED && mode <= D67_PRED
}

#[inline]
pub(super) const fn is_smooth_mode(mode: u8) -> bool {
    mode == SMOOTH_PRED || mode == SMOOTH_V_PRED || mode == SMOOTH_H_PRED
}

pub(super) struct IntraPredParams {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) stride: usize,
    pub(super) max_x: usize,
    pub(super) max_y: usize,
    pub(super) have_left: bool,
    pub(super) have_above: bool,
    pub(super) have_above_right: bool,
    pub(super) have_below_left: bool,
    pub(super) mode: u8,
    pub(super) log2_w: usize,
    pub(super) log2_h: usize,
    pub(super) bit_depth: u8,
    pub(super) angle_delta: i8,
    pub(super) enable_intra_edge_filter: bool,
    pub(super) filter_type: bool,
    pub(super) use_filter_intra: bool,
    pub(super) filter_intra_mode: u8,
}

/// AV1 §7.11.2 `predict_intra`.
pub(super) fn predict_intra(plane: &mut Samples, p: &IntraPredParams) {
    let w = 1usize << p.log2_w;
    let h = 1usize << p.log2_h;
    let wh = w + h;
    let mid = 1u16 << (p.bit_depth - 1);

    let mut above = [0u16; EDGE_CAP];
    let mut left = [0u16; EDGE_CAP];

    // Assemble AboveRow[0..w+h-1].
    if !p.have_above && p.have_left {
        let v = plane.get(p.y * p.stride + (p.x - 1));
        above[EDGE_OFF..EDGE_OFF + wh].fill(v);
    } else if !p.have_above {
        above[EDGE_OFF..EDGE_OFF + wh].fill(mid - 1);
    } else {
        let span = if p.have_above_right { 2 * w } else { w };
        let limit = p.max_x.min(p.x + span - 1);
        let row_base = (p.y - 1) * p.stride;
        for i in 0..wh {
            above[EDGE_OFF + i] = plane.get(row_base + limit.min(p.x + i));
        }
    }

    // Assemble LeftCol[0..w+h-1].
    if !p.have_left && p.have_above {
        let v = plane.get((p.y - 1) * p.stride + p.x);
        left[EDGE_OFF..EDGE_OFF + wh].fill(v);
    } else if !p.have_left {
        left[EDGE_OFF..EDGE_OFF + wh].fill(mid + 1);
    } else {
        let span = if p.have_below_left { 2 * h } else { h };
        let limit = p.max_y.min(p.y + span - 1);
        let col_x = p.x - 1;
        for i in 0..wh {
            left[EDGE_OFF + i] = plane.get(limit.min(p.y + i) * p.stride + col_x);
        }
    }

    // Corner AboveRow[-1] = LeftCol[-1].
    let corner = if p.have_above && p.have_left {
        plane.get((p.y - 1) * p.stride + (p.x - 1))
    } else if p.have_above {
        plane.get((p.y - 1) * p.stride + p.x)
    } else if p.have_left {
        plane.get(p.y * p.stride + (p.x - 1))
    } else {
        mid
    };
    above[EDGE_OFF - 1] = corner;
    left[EDGE_OFF - 1] = corner;

    if p.use_filter_intra {
        predict_filter_intra(plane, p, &above, &left, w, h);
    } else if is_directional_mode(p.mode) {
        predict_directional(plane, p, &mut above, &mut left, w, h);
    } else if is_smooth_mode(p.mode) {
        predict_smooth(plane, p, &above, &left, w, h);
    } else if p.mode == DC_PRED {
        predict_dc(plane, p, &above, &left, w, h);
    } else {
        predict_paeth(plane, p, &above, &left, w, h);
    }
}

/// AV1 §7.11.2.3 recursive (filter) intra prediction.
fn predict_filter_intra(
    plane: &mut Samples,
    p: &IntraPredParams,
    above: &[u16; EDGE_CAP],
    left: &[u16; EDGE_CAP],
    w: usize,
    h: usize,
) {
    let taps = &t::INTRA_FILTER_TAPS[usize::from(p.filter_intra_mode)];
    let w4 = w >> 2;
    let h2 = h >> 1;
    for i2 in 0..h2 {
        let r0 = i2 << 1;
        for j4 in 0..w4 {
            let c0 = j4 << 2;
            let mut nb = [0i32; 7];
            for (i, slot) in nb[..5].iter_mut().enumerate() {
                *slot = if i2 == 0 {
                    i32::from(above[EDGE_OFF + c0 + i - 1])
                } else if j4 == 0 && i == 0 {
                    i32::from(left[EDGE_OFF + r0 - 1])
                } else {
                    i32::from(plane.get((p.y + r0 - 1) * p.stride + (p.x + c0 + i - 1)))
                };
            }
            for i in 5..7 {
                nb[i] = if j4 == 0 {
                    i32::from(left[EDGE_OFF + r0 + i - 5])
                } else {
                    i32::from(plane.get((p.y + r0 + i - 5) * p.stride + (p.x + c0 - 1)))
                };
            }
            for i1 in 0..2 {
                let row_base = (p.y + r0 + i1) * p.stride + p.x + c0;
                for j1 in 0..4 {
                    let k = &taps[(i1 << 2) + j1];
                    let mut pr = 0i32;
                    for i in 0..7 {
                        pr += i32::from(k[i]) * nb[i];
                    }
                    plane.set(
                        row_base + j1,
                        clip1(round2_signed(pr, INTRA_FILTER_SCALE_BITS), p.bit_depth),
                    );
                }
            }
        }
    }
}

/// AV1 §7.11.2.9 intra edge filter strength selection.
fn edge_filter_strength(w: usize, h: usize, filter_type: bool, delta: i32) -> usize {
    let d = delta.abs();
    let blk_wh = w + h;
    let mut strength = 0usize;
    if !filter_type {
        if blk_wh <= 8 {
            if d >= 56 {
                strength = 1;
            }
        } else if blk_wh <= 16 {
            if d >= 40 {
                strength = 1;
            }
        } else if blk_wh <= 24 {
            if d >= 8 {
                strength = 1;
            }
            if d >= 16 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else if blk_wh <= 32 {
            strength = 1;
            if d >= 4 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else {
            strength = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 {
            strength = 1;
        }
        if d >= 64 {
            strength = 2;
        }
    } else if blk_wh <= 16 {
        if d >= 20 {
            strength = 1;
        }
        if d >= 48 {
            strength = 2;
        }
    } else if blk_wh <= 24 {
        if d >= 4 {
            strength = 3;
        }
    } else {
        strength = 3;
    }
    strength
}

/// AV1 §7.11.2.10 intra edge upsample selection.
#[inline]
fn use_edge_upsample(w: usize, h: usize, filter_type: bool, delta: i32) -> bool {
    let d = delta.abs();
    if d == 0 || d >= 40 {
        false
    } else if !filter_type {
        w + h <= 16
    } else {
        w + h <= 8
    }
}

/// AV1 §7.11.2.11 intra edge upsample (`num_px <= 16`).
fn edge_upsample(buf: &mut [u16; EDGE_CAP], num_px: usize, bit_depth: u8) {
    let mut dup = [0i32; 32];
    dup[0] = i32::from(buf[EDGE_OFF - 1]);
    for i in 0..=num_px {
        // i corresponds to spec index (i - 1) in -1..num_px-1
        dup[i + 1] = i32::from(buf[EDGE_OFF - 1 + i]);
    }
    dup[num_px + 2] = i32::from(buf[EDGE_OFF + num_px - 1]);
    buf[EDGE_OFF - 2] = dup[0] as u16;
    for i in 0..num_px {
        let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        buf[EDGE_OFF + 2 * i - 1] = clip1(round2_i32(s, 4), bit_depth);
        buf[EDGE_OFF + 2 * i] = dup[i + 2] as u16;
    }
}

/// AV1 §7.11.2.12 intra edge filter (`sz <= 129`).
fn edge_filter(buf: &mut [u16; EDGE_CAP], sz: usize, strength: usize) {
    if strength == 0 || sz <= 1 {
        return;
    }
    let mut edge = [0i32; 129];
    for (i, slot) in edge[..sz].iter_mut().enumerate() {
        *slot = i32::from(buf[EDGE_OFF - 1 + i]);
    }
    let kernel = &t::INTRA_EDGE_KERNEL[strength - 1];
    let last = (sz - 1) as isize;
    for i in 1..sz {
        let mut s = 0i32;
        for (j, &wt) in kernel.iter().enumerate() {
            let k = (i as isize - 2 + j as isize).clamp(0, last) as usize;
            s += i32::from(wt) * edge[k];
        }
        buf[EDGE_OFF - 1 + i] = ((s + 8) >> 4) as u16;
    }
}

/// AV1 §7.11.2.4 directional intra prediction.
fn predict_directional(
    plane: &mut Samples,
    p: &IntraPredParams,
    above: &mut [u16; EDGE_CAP],
    left: &mut [u16; EDGE_CAP],
    w: usize,
    h: usize,
) {
    let p_angle =
        i32::from(t::MODE_TO_ANGLE[usize::from(p.mode)]) + i32::from(p.angle_delta) * ANGLE_STEP;
    if p_angle == 90 {
        let src = &above[EDGE_OFF..EDGE_OFF + w];
        for i in 0..h {
            plane.write_row((p.y + i) * p.stride + p.x, src);
        }
        return;
    }
    if p_angle == 180 {
        for i in 0..h {
            plane.fill_row((p.y + i) * p.stride + p.x, w, left[EDGE_OFF + i]);
        }
        return;
    }

    let mut up_a = 0usize;
    let mut up_l = 0usize;
    if p.enable_intra_edge_filter {
        if p_angle > 90 && p_angle < 180 && (w + h) >= 24 {
            let s = i32::from(left[EDGE_OFF]) * 5
                + i32::from(above[EDGE_OFF - 1]) * 6
                + i32::from(above[EDGE_OFF]) * 5;
            let c = round2_i32(s, 4) as u16;
            left[EDGE_OFF - 1] = c;
            above[EDGE_OFF - 1] = c;
        }
        if p.have_above {
            let st = edge_filter_strength(w, h, p.filter_type, p_angle - 90);
            let num_px =
                w.min(p.max_x.saturating_sub(p.x) + 1) + if p_angle < 90 { h } else { 0 } + 1;
            edge_filter(above, num_px.min(129), st);
        }
        if p.have_left {
            let st = edge_filter_strength(w, h, p.filter_type, p_angle - 180);
            let num_px =
                h.min(p.max_y.saturating_sub(p.y) + 1) + if p_angle > 180 { w } else { 0 } + 1;
            edge_filter(left, num_px.min(129), st);
        }
        if use_edge_upsample(w, h, p.filter_type, p_angle - 90) {
            up_a = 1;
            let num_px = w + if p_angle < 90 { h } else { 0 };
            edge_upsample(above, num_px, p.bit_depth);
        }
        if use_edge_upsample(w, h, p.filter_type, p_angle - 180) {
            up_l = 1;
            let num_px = h + if p_angle > 180 { w } else { 0 };
            edge_upsample(left, num_px, p.bit_depth);
        }
    }

    let mut row_buf = [0u16; 64];
    if p_angle < 90 {
        let dx = i32::from(t::DR_INTRA_DERIVATIVE[p_angle as usize]);
        let max_base_x = (w + h - 1) << up_a;
        for i in 0..h {
            let idx = ((i + 1) as i32) * dx;
            let base0 = (idx >> (6 - up_a)) as usize;
            let shift = ((idx << up_a) >> 1) & 0x1F;
            let inv = 32 - shift;
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                let base = base0 + (j << up_a);
                *out = if base < max_base_x {
                    let a0 = i32::from(above[EDGE_OFF + base]);
                    let a1 = i32::from(above[EDGE_OFF + base + 1]);
                    round2_i32(a0 * inv + a1 * shift, 5) as u16
                } else {
                    above[EDGE_OFF + max_base_x]
                };
            }
            plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
        }
    } else if p_angle < 180 {
        let dx = i32::from(t::DR_INTRA_DERIVATIVE[(180 - p_angle) as usize]);
        let dy = i32::from(t::DR_INTRA_DERIVATIVE[(p_angle - 90) as usize]);
        let min_a = -(1i32 << up_a);
        let min_l = -(1i32 << up_l);
        for i in 0..h {
            let ii = i as i32;
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                let jj = j as i32;
                let idx = (jj << 6) - (ii + 1) * dx;
                let base = idx >> (6 - up_a);
                if base >= min_a {
                    let shift = ((idx << up_a) >> 1) & 0x1F;
                    let bi = (EDGE_OFF as i32 + base) as usize;
                    let a0 = i32::from(above[bi]);
                    let a1 = i32::from(above[bi + 1]);
                    *out = round2_i32(a0 * (32 - shift) + a1 * shift, 5) as u16;
                } else {
                    let idx_l = (ii << 6) - (jj + 1) * dy;
                    let base_l = (idx_l >> (6 - up_l)).max(min_l);
                    let shift = ((idx_l << up_l) >> 1) & 0x1F;
                    let bi = (EDGE_OFF as i32 + base_l) as usize;
                    let l0 = i32::from(left[bi]);
                    let l1 = i32::from(left[bi + 1]);
                    *out = round2_i32(l0 * (32 - shift) + l1 * shift, 5) as u16;
                }
            }
            plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
        }
    } else {
        let dy = i32::from(t::DR_INTRA_DERIVATIVE[(270 - p_angle) as usize]);
        let max_base_y = (w + h - 1) << up_l;
        for i in 0..h {
            let i_sh = i << up_l;
            for (j, out) in row_buf[..w].iter_mut().enumerate() {
                let idx = ((j + 1) as i32) * dy;
                let base = ((idx >> (6 - up_l)) as usize) + i_sh;
                let shift = ((idx << up_l) >> 1) & 0x1F;
                *out = if base < max_base_y {
                    let l0 = i32::from(left[EDGE_OFF + base]);
                    let l1 = i32::from(left[EDGE_OFF + base + 1]);
                    round2_i32(l0 * (32 - shift) + l1 * shift, 5) as u16
                } else {
                    left[EDGE_OFF + max_base_y]
                };
            }
            plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
        }
    }
}

/// AV1 §7.11.2.5 DC intra prediction.
fn predict_dc(
    plane: &mut Samples,
    p: &IntraPredParams,
    above: &[u16; EDGE_CAP],
    left: &[u16; EDGE_CAP],
    w: usize,
    h: usize,
) {
    let val = if p.have_left && p.have_above {
        let mut sum = 0u32;
        for &v in &left[EDGE_OFF..EDGE_OFF + h] {
            sum += u32::from(v);
        }
        for &v in &above[EDGE_OFF..EDGE_OFF + w] {
            sum += u32::from(v);
        }
        let wh = (w + h) as u32;
        ((sum + (wh >> 1)) / wh) as u16
    } else if p.have_left {
        let sum: u32 = left[EDGE_OFF..EDGE_OFF + h]
            .iter()
            .map(|&v| u32::from(v))
            .sum();
        clip1(((sum + ((h as u32) >> 1)) >> p.log2_h) as i32, p.bit_depth)
    } else if p.have_above {
        let sum: u32 = above[EDGE_OFF..EDGE_OFF + w]
            .iter()
            .map(|&v| u32::from(v))
            .sum();
        clip1(((sum + ((w as u32) >> 1)) >> p.log2_w) as i32, p.bit_depth)
    } else {
        1u16 << (p.bit_depth - 1)
    };
    for i in 0..h {
        plane.fill_row((p.y + i) * p.stride + p.x, w, val);
    }
}

/// AV1 §7.11.2.6 smooth intra prediction.
fn predict_smooth(
    plane: &mut Samples,
    p: &IntraPredParams,
    above: &[u16; EDGE_CAP],
    left: &[u16; EDGE_CAP],
    w: usize,
    h: usize,
) {
    let a = &above[EDGE_OFF..EDGE_OFF + w];
    let l = &left[EDGE_OFF..EDGE_OFF + h];
    let bottom_left = i32::from(l[h - 1]);
    let top_right = i32::from(a[w - 1]);
    let mut row_buf = [0u16; 64];
    if p.mode == SMOOTH_PRED {
        let wx = smooth_weights(p.log2_w);
        let wy = smooth_weights(p.log2_h);
        for i in 0..h {
            let sy = i32::from(wy[i]);
            let isy = 256 - sy;
            let li = i32::from(l[i]);
            for j in 0..w {
                let sx = i32::from(wx[j]);
                let sp =
                    sy * i32::from(a[j]) + isy * bottom_left + sx * li + (256 - sx) * top_right;
                row_buf[j] = round2_i32(sp, 9) as u16;
            }
            plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
        }
    } else if p.mode == SMOOTH_V_PRED {
        let wy = smooth_weights(p.log2_h);
        for (i, &wyi) in wy[..h].iter().enumerate() {
            let sy = i32::from(wyi);
            let isy = 256 - sy;
            for j in 0..w {
                row_buf[j] = round2_i32(sy * i32::from(a[j]) + isy * bottom_left, 8) as u16;
            }
            plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
        }
    } else {
        let wx = smooth_weights(p.log2_w);
        for (i, &lv) in l[..h].iter().enumerate() {
            let li = i32::from(lv);
            for j in 0..w {
                let sx = i32::from(wx[j]);
                row_buf[j] = round2_i32(sx * li + (256 - sx) * top_right, 8) as u16;
            }
            plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
        }
    }
}

/// AV1 §7.11.2.2 Paeth intra prediction.
fn predict_paeth(
    plane: &mut Samples,
    p: &IntraPredParams,
    above: &[u16; EDGE_CAP],
    left: &[u16; EDGE_CAP],
    w: usize,
    h: usize,
) {
    let tl = i32::from(above[EDGE_OFF - 1]);
    let tl_u = above[EDGE_OFF - 1];
    let mut row_buf = [0u16; 64];
    for i in 0..h {
        let lu = left[EDGE_OFF + i];
        let li = i32::from(lu);
        for (j, out) in row_buf[..w].iter_mut().enumerate() {
            let au = above[EDGE_OFF + j];
            let ai = i32::from(au);
            let base = ai + li - tl;
            let pl = (base - li).abs();
            let pt = (base - ai).abs();
            let ptl = (base - tl).abs();
            *out = if pl <= pt && pl <= ptl {
                lu
            } else if pt <= ptl {
                au
            } else {
                tl_u
            };
        }
        plane.write_row((p.y + i) * p.stride + p.x, &row_buf[..w]);
    }
}

pub(super) struct PalettePredParams<'a> {
    pub(super) start_x: usize,
    pub(super) start_y: usize,
    pub(super) stride: usize,
    pub(super) rel_x4: usize,
    pub(super) rel_y4: usize,
    pub(super) tx_sz: u8,
    pub(super) palette: &'a [u16; 8],
    pub(super) map: &'a [u8; 64 * 64],
    pub(super) map_stride: usize,
}

/// AV1 §7.11.4 `predict_palette`.
pub(super) fn predict_palette(plane: &mut Samples, p: &PalettePredParams<'_>) {
    let w = usize::from(t::TX_WIDTH[usize::from(p.tx_sz)]);
    let h = usize::from(t::TX_HEIGHT[usize::from(p.tx_sz)]);
    let mut row_buf = [0u16; 64];
    for i in 0..h {
        let mr = (p.rel_y4 * 4 + i) * p.map_stride + p.rel_x4 * 4;
        for (j, out) in row_buf[..w].iter_mut().enumerate() {
            *out = p.palette[usize::from(p.map[mr + j]) & 7];
        }
        plane.write_row((p.start_y + i) * p.stride + p.start_x, &row_buf[..w]);
    }
}

pub(super) struct CflParams {
    pub(super) start_x: usize,
    pub(super) start_y: usize,
    pub(super) y_stride: usize,
    pub(super) uv_stride: usize,
    pub(super) sub_x: usize,
    pub(super) sub_y: usize,
    pub(super) max_luma_w: usize,
    pub(super) max_luma_h: usize,
    pub(super) tx_sz: u8,
    pub(super) alpha: i32,
    pub(super) bit_depth: u8,
}

/// AV1 §7.11.5 `predict_chroma_from_luma` (CfL blocks are at most 32×32).
pub(super) fn predict_chroma_from_luma(y_plane: &Samples, uv_plane: &mut Samples, p: &CflParams) {
    if p.alpha == 0 {
        return;
    }
    let txi = usize::from(p.tx_sz);
    let w = usize::from(t::TX_WIDTH[txi]);
    let h = usize::from(t::TX_HEIGHT[txi]);
    let log2_wh = u32::from(t::TX_WIDTH_LOG2[txi]) + u32::from(t::TX_HEIGHT_LOG2[txi]);
    let shift = 3 - p.sub_x - p.sub_y;
    let lim_x = p.max_luma_w.saturating_sub(1 << p.sub_x);
    let lim_y = p.max_luma_h.saturating_sub(1 << p.sub_y);

    let mut l_buf = [0i32; 32 * 32];
    let mut sum = 0i32;
    for i in 0..h {
        let ly = ((p.start_y + i) << p.sub_y).min(lim_y);
        for j in 0..w {
            let lx = ((p.start_x + j) << p.sub_x).min(lim_x);
            let mut acc = 0i32;
            for dy in 0..=p.sub_y {
                let rb = (ly + dy) * p.y_stride + lx;
                for dx in 0..=p.sub_x {
                    acc += i32::from(y_plane.get(rb + dx));
                }
            }
            let v = acc << shift;
            l_buf[i * w + j] = v;
            sum += v;
        }
    }
    let avg = round2_i32(sum, log2_wh);
    let mut row_buf = [0u16; 32];
    for i in 0..h {
        let rb = (p.start_y + i) * p.uv_stride + p.start_x;
        for (j, out) in row_buf[..w].iter_mut().enumerate() {
            let dc = i32::from(uv_plane.get(rb + j));
            let scaled = round2_signed(p.alpha * (l_buf[i * w + j] - avg), 6);
            *out = clip1(dc + scaled, p.bit_depth);
        }
        uv_plane.write_row(rb, &row_buf[..w]);
    }
}
