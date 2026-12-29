//! AV1 §7.11.2 intra prediction, §7.11.4 palette prediction, and §7.11.5
//! chroma-from-luma (CfL) prediction.

use super::super::av1_common::{clip1, round2_i32, round2_signed, smooth_weights};
use super::super::av1_tables as t;
use super::{FramePlanes, PlaneMut};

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
    pub(super) simd: bool,
}

/// Reusable per-tile edge scratch avoiding per-block 1 KiB zero-initialization.
pub(super) struct IntraEdgeScratch {
    above: [u16; EDGE_CAP],
    left: [u16; EDGE_CAP],
}

impl IntraEdgeScratch {
    pub(super) const fn new() -> Self {
        Self {
            above: [0; EDGE_CAP],
            left: [0; EDGE_CAP],
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn gather_above_u8(buf: &[u8], p: &IntraPredParams, w: usize, out: &mut [u8]) {
    if !p.have_above {
        let v = if p.have_left {
            buf[p.y * p.stride + (p.x - 1)]
        } else {
            127
        };
        out[..w].fill(v);
        return;
    }
    let row_base = (p.y - 1) * p.stride;
    if p.x + w - 1 <= p.max_x {
        out[..w].copy_from_slice(&buf[row_base + p.x..row_base + p.x + w]);
    } else {
        let limit = p.max_x;
        for (i, d) in out[..w].iter_mut().enumerate() {
            *d = buf[row_base + limit.min(p.x + i)];
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn gather_left_u8(buf: &[u8], p: &IntraPredParams, h: usize, out: &mut [u8]) {
    if !p.have_left {
        let v = if p.have_above {
            buf[(p.y - 1) * p.stride + p.x]
        } else {
            129
        };
        out[..h].fill(v);
        return;
    }
    let col_x = p.x - 1;
    if p.y + h - 1 <= p.max_y {
        let mut idx = p.y * p.stride + col_x;
        for d in &mut out[..h] {
            *d = buf[idx];
            idx += p.stride;
        }
    } else {
        let limit = p.max_y;
        for (i, d) in out[..h].iter_mut().enumerate() {
            *d = buf[limit.min(p.y + i) * p.stride + col_x];
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fill_row_pow2(dst: &mut [u8], w: usize, val: u8) {
    match w {
        4 => dst[..4].copy_from_slice(&[val; 4]),
        8 => dst[..8].copy_from_slice(&[val; 8]),
        16 => dst[..16].copy_from_slice(&[val; 16]),
        32 => dst[..32].copy_from_slice(&[val; 32]),
        64 => dst[..64].copy_from_slice(&[val; 64]),
        _ => dst[..w].fill(val),
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn copy_row_pow2(dst: &mut [u8], src: &[u8; 64], w: usize) {
    match w {
        4 => dst[..4].copy_from_slice(&src[..4]),
        8 => dst[..8].copy_from_slice(&src[..8]),
        16 => dst[..16].copy_from_slice(&src[..16]),
        32 => dst[..32].copy_from_slice(&src[..32]),
        64 => dst[..64].copy_from_slice(src),
        _ => dst[..w].copy_from_slice(&src[..w]),
    }
}

/// Exact `(1 << 24).div_ceil(w + h)` for `log2_w, log2_h in 2..=6` (`num <= 32704`,
/// so `num * mul < 2^32` and `(num * mul) >> 24 == num / (w + h)`).
#[cfg(not(target_arch = "wasm32"))]
const DC_RECIP_24: [[u32; 5]; 5] = {
    let mut t = [[0u32; 5]; 5];
    let mut i = 0;
    while i < 5 {
        let mut j = 0;
        while j < 5 {
            let wh = (1u32 << (i + 2)) + (1u32 << (j + 2));
            t[i][j] = (1u32 << 24).div_ceil(wh);
            j += 1;
        }
        i += 1;
    }
    t
};

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn sum_u8x4(b: &[u8; 4]) -> u32 {
    u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2]) + u32::from(b[3])
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn sum_u8x8(b: &[u8; 8]) -> u32 {
    let w = u64::from_ne_bytes(*b);
    let lo = w & 0x00FF_00FF_00FF_00FF;
    let hi = (w >> 8) & 0x00FF_00FF_00FF_00FF;
    let s = lo + hi;
    (s.wrapping_mul(0x0001_0001_0001_0001) >> 48) as u32
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn sum_row_pow2(row: &[u8], w: usize) -> u32 {
    match w {
        4 => row.first_chunk::<4>().map_or(0, sum_u8x4),
        8 => row.first_chunk::<8>().map_or(0, sum_u8x8),
        16 => row.first_chunk::<16>().map_or(0, |c| {
            let (a, b) = c.split_at(8);
            a.first_chunk::<8>().map_or(0, sum_u8x8) + b.first_chunk::<8>().map_or(0, sum_u8x8)
        }),
        _ => {
            let (chunks, tail) = row[..w].as_chunks::<8>();
            let mut s = 0u32;
            for c in chunks {
                s += sum_u8x8(c);
            }
            for &v in tail {
                s += u32::from(v);
            }
            s
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fill_rect_const<const W: usize>(
    buf: &mut [u8],
    start: usize,
    stride: usize,
    h: usize,
    r: [u8; W],
) {
    let span = &mut buf[start..start + (h - 1) * stride + W];
    let s2 = stride * 2;
    let s3 = stride * 3;
    let s4 = stride * 4;
    let mut off = 0usize;
    let mut rem = h;
    while rem >= 4 {
        let blk = &mut span[off..off + s3 + W];
        blk[..W].copy_from_slice(&r);
        blk[stride..stride + W].copy_from_slice(&r);
        blk[s2..s2 + W].copy_from_slice(&r);
        blk[s3..s3 + W].copy_from_slice(&r);
        off += s4;
        rem -= 4;
    }
    for _ in 0..rem {
        span[off..off + W].copy_from_slice(&r);
        off += stride;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn fill_h_rect<const W: usize>(buf: &mut [u8], start: usize, stride: usize, h: usize) {
    let span = &mut buf[start - 1..start + (h - 1) * stride + W];
    let mut off = 0usize;
    for _ in 0..h {
        let v = span[off];
        span[off + 1..off + 1 + W].copy_from_slice(&[v; W]);
        off += stride;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn copy_v_rect<const W: usize>(buf: &mut [u8], start: usize, stride: usize, h: usize, src: &[u8]) {
    if let Some(&r) = src.first_chunk::<W>() {
        fill_rect_const::<W>(buf, start, stride, h, r);
    }
}

/// Compute the 8-bit `DC_PRED` value for an interior block (`have_left && have_above`,
/// `x >= 1`, `y >= 1`, `x + w <= max_x + 1`, `y + h <= max_y + 1`).
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(super) fn dc_pred_interior_u8(
    buf: &[u8],
    stride: usize,
    x: usize,
    y: usize,
    log2_w: usize,
    log2_h: usize,
) -> u8 {
    let w = 1usize << log2_w;
    let h = 1usize << log2_h;
    let mut sum = sum_row_pow2(&buf[(y - 1) * stride + x..], w);
    let base = y * stride + (x - 1);
    let span = &buf[base..base + (h - 1) * stride + 1];
    let s2 = stride * 2;
    let s3 = stride * 3;
    let s4 = stride * 4;
    let mut off = 0usize;
    let mut rem = h;
    while rem >= 4 {
        sum += u32::from(span[off])
            + u32::from(span[off + stride])
            + u32::from(span[off + s2])
            + u32::from(span[off + s3]);
        off += s4;
        rem -= 4;
    }
    if log2_w == log2_h {
        ((sum + (w as u32)) >> (log2_w + 1)) as u8
    } else {
        let wh = (w + h) as u32;
        let num = sum + (wh >> 1);
        let mul = DC_RECIP_24[(log2_w - 2).min(4)][(log2_h - 2).min(4)];
        ((num * mul) >> 24) as u8
    }
}

/// Fill a `w × h` rectangle (`w` power of two in `4..=64`) with `val`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn fill_rect_pow2_u8(
    buf: &mut [u8],
    start: usize,
    stride: usize,
    w: usize,
    h: usize,
    val: u8,
) {
    #[cfg(not(target_arch = "wasm32"))]
    match w {
        4 => fill_rect_const::<4>(buf, start, stride, h, [val; 4]),
        8 => fill_rect_const::<8>(buf, start, stride, h, [val; 8]),
        16 => fill_rect_const::<16>(buf, start, stride, h, [val; 16]),
        32 => fill_rect_const::<32>(buf, start, stride, h, [val; 32]),
        64 => fill_rect_const::<64>(buf, start, stride, h, [val; 64]),
        _ => {
            for i in 0..h {
                buf[start + i * stride..start + i * stride + w].fill(val);
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    for i in 0..h {
        buf[start + i * stride..start + i * stride + w].fill(val);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn predict_intra_u8_fast(buf: &mut [u8], p: &IntraPredParams, w: usize, h: usize) -> bool {
    let stride = p.stride;
    let start = p.y * stride + p.x;
    if p.mode == DC_PRED {
        let val: u8 = if p.have_left && p.have_above {
            let mut sum = if p.x + w - 1 <= p.max_x {
                sum_row_pow2(&buf[(p.y - 1) * stride + p.x..], w)
            } else {
                let mut a = [0u8; 64];
                gather_above_u8(buf, p, w, &mut a);
                sum_row_pow2(&a, w)
            };
            if p.y + h - 1 <= p.max_y {
                let base = p.y * stride + (p.x - 1);
                let span = &buf[base..base + (h - 1) * stride + 1];
                let s2 = stride * 2;
                let s3 = stride * 3;
                let s4 = stride * 4;
                let mut off = 0usize;
                let mut rem = h;
                while rem >= 4 {
                    sum += u32::from(span[off])
                        + u32::from(span[off + stride])
                        + u32::from(span[off + s2])
                        + u32::from(span[off + s3]);
                    off += s4;
                    rem -= 4;
                }
            } else {
                let mut l = [0u8; 64];
                gather_left_u8(buf, p, h, &mut l);
                sum += sum_row_pow2(&l, h);
            }
            if p.log2_w == p.log2_h {
                ((sum + (w as u32)) >> (p.log2_w + 1)) as u8
            } else {
                let wh = (w + h) as u32;
                let num = sum + (wh >> 1);
                let mul = DC_RECIP_24[(p.log2_w - 2).min(4)][(p.log2_h - 2).min(4)];
                ((num * mul) >> 24) as u8
            }
        } else if p.have_left {
            let mut l = [0u8; 64];
            gather_left_u8(buf, p, h, &mut l);
            let sum = sum_row_pow2(&l, h);
            ((sum + ((h as u32) >> 1)) >> p.log2_h) as u8
        } else if p.have_above {
            let mut a = [0u8; 64];
            gather_above_u8(buf, p, w, &mut a);
            let sum = sum_row_pow2(&a, w);
            ((sum + ((w as u32) >> 1)) >> p.log2_w) as u8
        } else {
            128
        };
        match w {
            4 => fill_rect_const::<4>(buf, start, stride, h, [val; 4]),
            8 => fill_rect_const::<8>(buf, start, stride, h, [val; 8]),
            16 => fill_rect_const::<16>(buf, start, stride, h, [val; 16]),
            32 => fill_rect_const::<32>(buf, start, stride, h, [val; 32]),
            64 => fill_rect_const::<64>(buf, start, stride, h, [val; 64]),
            _ => {
                for i in 0..h {
                    buf[start + i * stride..start + i * stride + w].fill(val);
                }
            }
        }
        return true;
    }
    if p.mode == V_PRED && p.angle_delta == 0 {
        if p.have_above && p.x + w - 1 <= p.max_x {
            let a_off = (p.y - 1) * stride + p.x;
            macro_rules! v_fast {
                ($W:literal) => {
                    if let Some(&r) = buf[a_off..].first_chunk::<$W>() {
                        fill_rect_const::<$W>(buf, start, stride, h, r);
                    }
                };
            }
            match w {
                4 => v_fast!(4),
                8 => v_fast!(8),
                16 => v_fast!(16),
                32 => v_fast!(32),
                64 => v_fast!(64),
                _ => {}
            }
            return true;
        }
        let mut a = [0u8; 64];
        gather_above_u8(buf, p, w, &mut a);
        match w {
            4 => copy_v_rect::<4>(buf, start, stride, h, &a),
            8 => copy_v_rect::<8>(buf, start, stride, h, &a),
            16 => copy_v_rect::<16>(buf, start, stride, h, &a),
            32 => copy_v_rect::<32>(buf, start, stride, h, &a),
            64 => copy_v_rect::<64>(buf, start, stride, h, &a),
            _ => {
                for i in 0..h {
                    copy_row_pow2(&mut buf[start + i * stride..], &a, w);
                }
            }
        }
        return true;
    }
    if p.mode == H_PRED && p.angle_delta == 0 {
        if p.have_left && p.y + h - 1 <= p.max_y {
            match w {
                4 => fill_h_rect::<4>(buf, start, stride, h),
                8 => fill_h_rect::<8>(buf, start, stride, h),
                16 => fill_h_rect::<16>(buf, start, stride, h),
                32 => fill_h_rect::<32>(buf, start, stride, h),
                64 => fill_h_rect::<64>(buf, start, stride, h),
                _ => {
                    for i in 0..h {
                        let rb = start + i * stride;
                        let v = buf[rb - 1];
                        fill_row_pow2(&mut buf[rb..], w, v);
                    }
                }
            }
        } else {
            let mut l = [0u8; 64];
            gather_left_u8(buf, p, h, &mut l);
            for (i, &v) in l[..h].iter().enumerate() {
                fill_row_pow2(&mut buf[start + i * stride..], w, v);
            }
        }
        return true;
    }
    if is_smooth_mode(p.mode) {
        let mut a = [0u8; 64];
        let mut l = [0u8; 64];
        gather_above_u8(buf, p, w, &mut a);
        gather_left_u8(buf, p, h, &mut l);
        let wx = smooth_weights(p.log2_w);
        let wy = smooth_weights(p.log2_h);
        #[cfg(feature = "simd")]
        if p.simd && w >= 8 {
            let sm = if p.mode == SMOOTH_PRED {
                libimg_simd::Av1SmoothMode::Both
            } else if p.mode == SMOOTH_V_PRED {
                libimg_simd::Av1SmoothMode::Vert
            } else {
                libimg_simd::Av1SmoothMode::Horiz
            };
            libimg_simd::av1_intra_smooth_u8(
                &mut buf[start..],
                stride,
                &a[..w],
                &l[..h],
                wx,
                wy,
                sm,
            );
            return true;
        }
        let bl = i32::from(l[h - 1]);
        let tr = i32::from(a[w - 1]);
        if p.mode == SMOOTH_PRED {
            for i in 0..h {
                let sy = i32::from(wy[i]);
                let isy_bl = (256 - sy) * bl + 256;
                let li = i32::from(l[i]);
                let row = &mut buf[start + i * stride..start + i * stride + w];
                for j in 0..w {
                    let sx = i32::from(wx[j]);
                    row[j] =
                        ((sy * i32::from(a[j]) + isy_bl + sx * li + (256 - sx) * tr) >> 9) as u8;
                }
            }
        } else if p.mode == SMOOTH_V_PRED {
            for (i, &wyi) in wy[..h].iter().enumerate() {
                let sy = i32::from(wyi);
                let isy_bl = (256 - sy) * bl + 128;
                let row = &mut buf[start + i * stride..start + i * stride + w];
                for j in 0..w {
                    row[j] = ((sy * i32::from(a[j]) + isy_bl) >> 8) as u8;
                }
            }
        } else {
            for (i, &lv) in l[..h].iter().enumerate() {
                let li = i32::from(lv);
                let row = &mut buf[start + i * stride..start + i * stride + w];
                for j in 0..w {
                    let sx = i32::from(wx[j]);
                    row[j] = ((sx * li + (256 - sx) * tr + 128) >> 8) as u8;
                }
            }
        }
        return true;
    }
    if !is_directional_mode(p.mode) {
        // PAETH_PRED
        let mut a = [0u8; 64];
        let mut l = [0u8; 64];
        gather_above_u8(buf, p, w, &mut a);
        gather_left_u8(buf, p, h, &mut l);
        let tl = if p.have_above && p.have_left {
            buf[(p.y - 1) * stride + (p.x - 1)]
        } else if p.have_above {
            buf[(p.y - 1) * stride + p.x]
        } else if p.have_left {
            buf[p.y * stride + (p.x - 1)]
        } else {
            128
        };
        #[cfg(feature = "simd")]
        if p.simd && w >= 8 {
            libimg_simd::av1_intra_paeth_u8(&mut buf[start..], stride, &a[..w], &l[..h], tl);
            return true;
        }
        let tli = i32::from(tl);
        for (i, &lu) in l[..h].iter().enumerate() {
            let li = i32::from(lu);
            let pt = (li - tli).abs();
            let row = &mut buf[start + i * stride..start + i * stride + w];
            for (d, &au) in row.iter_mut().zip(&a[..w]) {
                let ai = i32::from(au);
                let pl = (ai - tli).abs();
                let ptl = (ai + li - 2 * tli).abs();
                *d = if pl <= pt && pl <= ptl {
                    lu
                } else if pt <= ptl {
                    au
                } else {
                    tl
                };
            }
        }
        return true;
    }
    false
}

/// AV1 §7.11.2 `predict_intra`.
pub(super) fn predict_intra(
    plane: &mut PlaneMut<'_>,
    p: &IntraPredParams,
    scratch: &mut IntraEdgeScratch,
) {
    #[cfg(not(feature = "simd"))]
    let _ = p.simd;
    let w = 1usize << p.log2_w;
    let h = 1usize << p.log2_h;
    #[cfg(not(target_arch = "wasm32"))]
    if !p.use_filter_intra
        && let PlaneMut::Eight(buf) = plane
        && predict_intra_u8_fast(buf, p, w, h)
    {
        return;
    }

    let wh = w + h;
    let mid = 1u16 << (p.bit_depth - 1);
    let (need_a, need_l) = if !p.use_filter_intra && is_directional_mode(p.mode) {
        let ang = i32::from(t::MODE_TO_ANGLE[usize::from(p.mode)])
            + i32::from(p.angle_delta) * ANGLE_STEP;
        (
            if ang < 90 { wh } else { w },
            if ang > 180 { wh } else { h },
        )
    } else {
        (w, h)
    };

    let above = &mut scratch.above;
    let left = &mut scratch.left;

    // Assemble AboveRow[0..need_a-1].
    if !p.have_above && p.have_left {
        let v = plane.get(p.y * p.stride + (p.x - 1));
        above[EDGE_OFF..EDGE_OFF + need_a].fill(v);
    } else if !p.have_above {
        above[EDGE_OFF..EDGE_OFF + need_a].fill(mid - 1);
    } else {
        let span = if p.have_above_right { 2 * w } else { w };
        let limit = p.max_x.min(p.x + span - 1);
        let row_base = (p.y - 1) * p.stride;
        match plane {
            PlaneMut::Eight(b) => {
                let direct = (limit.saturating_sub(p.x) + 1).min(need_a);
                if p.x <= limit {
                    for (d, &v) in above[EDGE_OFF..EDGE_OFF + direct]
                        .iter_mut()
                        .zip(&b[row_base + p.x..row_base + p.x + direct])
                    {
                        *d = u16::from(v);
                    }
                    if direct < need_a {
                        above[EDGE_OFF + direct..EDGE_OFF + need_a]
                            .fill(u16::from(b[row_base + limit]));
                    }
                } else {
                    above[EDGE_OFF..EDGE_OFF + need_a].fill(u16::from(b[row_base + limit]));
                }
            }
            PlaneMut::High(b) => {
                for i in 0..need_a {
                    above[EDGE_OFF + i] = b[row_base + limit.min(p.x + i)];
                }
            }
        }
    }

    // Assemble LeftCol[0..need_l-1].
    if !p.have_left && p.have_above {
        let v = plane.get((p.y - 1) * p.stride + p.x);
        left[EDGE_OFF..EDGE_OFF + need_l].fill(v);
    } else if !p.have_left {
        left[EDGE_OFF..EDGE_OFF + need_l].fill(mid + 1);
    } else {
        let span = if p.have_below_left { 2 * h } else { h };
        let limit = p.max_y.min(p.y + span - 1);
        let col_x = p.x - 1;
        match plane {
            PlaneMut::Eight(b) => {
                if p.y <= limit {
                    let direct = (limit - p.y + 1).min(need_l);
                    let mut idx = p.y * p.stride + col_x;
                    for d in &mut left[EDGE_OFF..EDGE_OFF + direct] {
                        *d = u16::from(b[idx]);
                        idx += p.stride;
                    }
                    if direct < need_l {
                        left[EDGE_OFF + direct..EDGE_OFF + need_l]
                            .fill(u16::from(b[limit * p.stride + col_x]));
                    }
                } else {
                    left[EDGE_OFF..EDGE_OFF + need_l].fill(u16::from(b[limit * p.stride + col_x]));
                }
            }
            PlaneMut::High(b) => {
                for i in 0..need_l {
                    left[EDGE_OFF + i] = b[limit.min(p.y + i) * p.stride + col_x];
                }
            }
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
        predict_filter_intra(plane, p, above, left, w, h);
    } else if is_directional_mode(p.mode) {
        predict_directional(plane, p, above, left, w, h);
    } else if is_smooth_mode(p.mode) {
        predict_smooth(plane, p, above, left, w, h);
    } else if p.mode == DC_PRED {
        predict_dc(plane, p, above, left, w, h);
    } else {
        predict_paeth(plane, p, above, left, w, h);
    }
}

/// AV1 §7.11.2.3 recursive (filter) intra prediction.
fn predict_filter_intra(
    plane: &mut PlaneMut<'_>,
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
    plane: &mut PlaneMut<'_>,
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
    plane: &mut PlaneMut<'_>,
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
    plane: &mut PlaneMut<'_>,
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
    plane: &mut PlaneMut<'_>,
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
pub(super) fn predict_palette(plane: &mut PlaneMut<'_>, p: &PalettePredParams<'_>) {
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
pub(super) fn predict_chroma_from_luma(planes: &mut FramePlanes, plane: usize, p: &CflParams) {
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
    {
        let (y_plane, _) = planes.plane(0);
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
    }
    let avg = round2_i32(sum, log2_wh);
    let (mut uv_plane, _) = planes.plane_mut(plane);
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
