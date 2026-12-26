//! AV1 §7.11.2 intra prediction (`DC`, `V`, `H`, `SMOOTH`, `SMOOTH_V`,
//! `SMOOTH_H`, `PAETH`), §7.11.5 Chroma-from-Luma (`UV_CFL_PRED`), and fast
//! SAD / 4×4 Hadamard SATD distortion metrics.

use super::tables;
use super::tx::TxType;

/// Stride of the per-superblock reconstruction scratch buffer (`1` border + `64` samples).
pub(super) const SB_RECON_STRIDE: usize = 65;
/// Stride of the per-superblock source buffer (`64` samples).
pub(super) const SB_SRC_STRIDE: usize = 64;

/// Subset of AV1 luma intra prediction modes emitted by the encoder (§6.10.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum IntraMode {
    Dc = 0,
    V = 1,
    H = 2,
    Smooth = 9,
    SmoothV = 10,
    SmoothH = 11,
    Paeth = 12,
}

impl IntraMode {
    #[inline]
    pub(super) const fn symbol(self) -> usize {
        self as usize
    }

    #[inline]
    pub(super) const fn is_directional(self) -> bool {
        matches!(self, Self::V | Self::H)
    }

    /// `Intra_Mode_Context[mode]` (AV1 §8.3.2).
    #[inline]
    pub(super) const fn ctx(self) -> u8 {
        match self {
            Self::Dc | Self::Smooth | Self::Paeth => 0,
            Self::V | Self::SmoothV => 1,
            Self::H | Self::SmoothH => 2,
        }
    }

    /// `Mode_To_Txfm[mode]` (AV1 §9.3) for chroma (and default luma hint).
    #[inline]
    pub(super) const fn default_tx_type(self) -> TxType {
        match self {
            Self::Dc => TxType::DctDct,
            Self::V | Self::SmoothV => TxType::AdstDct,
            Self::H | Self::SmoothH => TxType::DctAdst,
            Self::Smooth | Self::Paeth => TxType::AdstAdst,
        }
    }
}

/// Chroma intra prediction mode (§6.10.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UvMode {
    Intra(IntraMode),
    Cfl { alpha_u: i8, alpha_v: i8 },
}

impl UvMode {
    #[inline]
    pub(super) const fn symbol(self) -> usize {
        match self {
            Self::Intra(m) => m.symbol(),
            Self::Cfl { .. } => 13,
        }
    }

    #[inline]
    pub(super) const fn tx_type(self) -> TxType {
        match self {
            Self::Intra(m) => m.default_tx_type(),
            Self::Cfl { .. } => TxType::DctDct,
        }
    }
}

/// Neighbor reference samples extracted per AV1 §7.11.2.1 for a square block of
/// side `n` (`4, 8, 16, 32, 64`).
pub(super) struct IntraEdges {
    pub(super) above: [u16; 64],
    pub(super) left: [u16; 64],
    pub(super) top_left: u16,
    pub(super) have_above: bool,
    pub(super) have_left: bool,
    pub(super) bit_depth: u8,
}

impl IntraEdges {
    /// Extract `AboveRow[0..n]`, `LeftCol[0..n]`, and `AboveRow[-1]` from a
    /// `65×65` superblock reconstruction buffer where sample `(lx, ly)` lives at
    /// `recon[(ly + 1) * 65 + (lx + 1)]`.
    pub(super) fn from_sb_recon(
        recon: &[u16; SB_RECON_STRIDE * SB_RECON_STRIDE],
        lx: usize,
        ly: usize,
        n: usize,
        have_above: bool,
        have_left: bool,
        bit_depth: u8,
    ) -> Self {
        let mid = 1u16 << (bit_depth - 1);
        let mut above = [0u16; 64];
        let mut left = [0u16; 64];
        if have_above {
            let row = ly * SB_RECON_STRIDE + (lx + 1);
            above[..n].copy_from_slice(&recon[row..row + n]);
        } else if have_left {
            let v = recon[(ly + 1) * SB_RECON_STRIDE + lx];
            above[..n].fill(v);
        } else {
            above[..n].fill(mid - 1);
        }

        if have_left {
            for (i, slot) in left[..n].iter_mut().enumerate() {
                *slot = recon[(ly + 1 + i) * SB_RECON_STRIDE + lx];
            }
        } else if have_above {
            let v = recon[ly * SB_RECON_STRIDE + (lx + 1)];
            left[..n].fill(v);
        } else {
            left[..n].fill(mid + 1);
        }

        let top_left = match (have_above, have_left) {
            (true, true) => recon[ly * SB_RECON_STRIDE + lx],
            (true, false) => recon[ly * SB_RECON_STRIDE + (lx + 1)],
            (false, true) => recon[(ly + 1) * SB_RECON_STRIDE + lx],
            (false, false) => mid,
        };

        Self {
            above,
            left,
            top_left,
            have_above,
            have_left,
            bit_depth,
        }
    }

    /// Compute the exact AV1 §7.11.2.5 DC prediction value for a square `n×n` block.
    #[inline]
    pub(super) fn dc_value(&self, log2_n: usize) -> u16 {
        let n = 1usize << log2_n;
        match (self.have_left, self.have_above) {
            (true, true) => {
                let mut sum = 0u32;
                for &v in &self.left[..n] {
                    sum += u32::from(v);
                }
                for &v in &self.above[..n] {
                    sum += u32::from(v);
                }
                ((sum + (n as u32)) >> (log2_n + 1)) as u16
            }
            (true, false) => {
                let mut sum = 0u32;
                for &v in &self.left[..n] {
                    sum += u32::from(v);
                }
                ((sum + ((n as u32) >> 1)) >> log2_n) as u16
            }
            (false, true) => {
                let mut sum = 0u32;
                for &v in &self.above[..n] {
                    sum += u32::from(v);
                }
                ((sum + ((n as u32) >> 1)) >> log2_n) as u16
            }
            (false, false) => 1u16 << (self.bit_depth - 1),
        }
    }
}

#[inline]
fn smooth_weights(log2_n: usize) -> &'static [u8] {
    match log2_n {
        2 => &tables::SM_WEIGHTS_4,
        3 => &tables::SM_WEIGHTS_8,
        4 => &tables::SM_WEIGHTS_16,
        _ => &tables::SM_WEIGHTS_32,
    }
}

/// Predict a square `n×n` block (`log2_n` in `2..=5`) into tightly packed `out[..n*n]`
/// (row-major, stride `n`) per AV1 §7.11.2 (with `AngleDelta = 0` and
/// `enable_intra_edge_filter = 0`).
pub(super) fn predict_intra_square(
    edges: &IntraEdges,
    mode: IntraMode,
    log2_n: usize,
    out: &mut [u16],
) {
    let n = 1usize << log2_n;
    match mode {
        IntraMode::Dc => {
            let dc = edges.dc_value(log2_n);
            out[..n * n].fill(dc);
        }
        IntraMode::V => {
            let row = &edges.above[..n];
            for i in 0..n {
                out[i * n..(i + 1) * n].copy_from_slice(row);
            }
        }
        IntraMode::H => {
            for i in 0..n {
                out[i * n..(i + 1) * n].fill(edges.left[i]);
            }
        }
        IntraMode::Smooth => {
            let w = smooth_weights(log2_n);
            let below = u32::from(edges.left[n - 1]);
            let right = u32::from(edges.above[n - 1]);
            for i in 0..n {
                let wy = u32::from(w[i]);
                let iwy = 256 - wy;
                let li = u32::from(edges.left[i]);
                let base_y = iwy * below + 256; // includes Round2(..., 9) bias (1 << 8)
                let dst = &mut out[i * n..(i + 1) * n];
                for j in 0..n {
                    let wx = u32::from(w[j]);
                    let s = wy * u32::from(edges.above[j]) + base_y + wx * li + (256 - wx) * right;
                    dst[j] = (s >> 9) as u16;
                }
            }
        }
        IntraMode::SmoothV => {
            let w = smooth_weights(log2_n);
            let below = u32::from(edges.left[n - 1]);
            for i in 0..n {
                let wy = u32::from(w[i]);
                let base = (256 - wy) * below + 128;
                let dst = &mut out[i * n..(i + 1) * n];
                for (d, &a) in dst.iter_mut().zip(&edges.above[..n]) {
                    *d = ((wy * u32::from(a) + base) >> 8) as u16;
                }
            }
        }
        IntraMode::SmoothH => {
            let w = smooth_weights(log2_n);
            let right = u32::from(edges.above[n - 1]);
            for i in 0..n {
                let li = u32::from(edges.left[i]);
                let dst = &mut out[i * n..(i + 1) * n];
                for j in 0..n {
                    let wx = u32::from(w[j]);
                    dst[j] = ((wx * li + (256 - wx) * right + 128) >> 8) as u16;
                }
            }
        }
        IntraMode::Paeth => {
            let tl = i32::from(edges.top_left);
            for i in 0..n {
                let l = i32::from(edges.left[i]);
                let dst = &mut out[i * n..(i + 1) * n];
                for (d, &a) in dst.iter_mut().zip(&edges.above[..n]) {
                    let t = i32::from(a);
                    let base = t + l - tl;
                    let pl = (base - l).abs();
                    let pt = (base - t).abs();
                    let ptl = (base - tl).abs();
                    *d = if pl <= pt && pl <= ptl {
                        edges.left[i]
                    } else if pt <= ptl {
                        a
                    } else {
                        edges.top_left
                    };
                }
            }
        }
    }
}

/// AV1 §4.7 `Round2Signed(x, n)` for `n > 0`.
#[inline]
fn round2_signed(x: i32, n: u32) -> i32 {
    let bias = 1i32 << (n - 1);
    if x >= 0 {
        (x + bias) >> n
    } else {
        -((-x + bias) >> n)
    }
}

/// Compute subsampled reconstructed luma AC values `L[i][j] - lumaAvg` (Q3)
/// per AV1 §7.11.5 for a square chroma block of side `1 << uv_log2` at chroma
/// SB-local offset `(uv_x, uv_y)`.
pub(super) fn compute_cfl_luma_ac(
    y_recon: &[u16; SB_RECON_STRIDE * SB_RECON_STRIDE],
    uv_x: usize,
    uv_y: usize,
    uv_log2: usize,
    sub: usize,
    ac_out: &mut [i32],
) {
    let n = 1usize << uv_log2;
    let mut sum = 0i64;
    if sub == 0 {
        for i in 0..n {
            let row = (uv_y + i + 1) * SB_RECON_STRIDE + (uv_x + 1);
            let dst = &mut ac_out[i * n..(i + 1) * n];
            for j in 0..n {
                let v = i32::from(y_recon[row + j]) << 3;
                dst[j] = v;
                sum += i64::from(v);
            }
        }
    } else {
        for i in 0..n {
            let ly = (uv_y + i) * 2;
            let r0 = (ly + 1) * SB_RECON_STRIDE + (uv_x * 2 + 1);
            let r1 = r0 + SB_RECON_STRIDE;
            let dst = &mut ac_out[i * n..(i + 1) * n];
            for (j, d) in dst.iter_mut().enumerate() {
                let lx = j * 2;
                let t = i32::from(y_recon[r0 + lx])
                    + i32::from(y_recon[r0 + lx + 1])
                    + i32::from(y_recon[r1 + lx])
                    + i32::from(y_recon[r1 + lx + 1]);
                let v = t << 1; // 3 - subX - subY = 1
                *d = v;
                sum += i64::from(v);
            }
        }
    }
    let shift = 2 * uv_log2;
    let avg = ((sum + (1i64 << (shift - 1))) >> shift) as i32;
    for v in &mut ac_out[..n * n] {
        *v -= avg;
    }
}

/// Fit the least-squares CfL scaling parameter `alpha` in `-16..=16` minimizing
/// `sum((src - dc - alpha * ac / 64)^2)`.
pub(super) fn fit_cfl_alpha(
    ac: &[i32],
    src: &[u16; SB_SRC_STRIDE * SB_SRC_STRIDE],
    uv_x: usize,
    uv_y: usize,
    n: usize,
    dc: u16,
) -> i8 {
    let dc_i = i64::from(dc);
    let mut num = 0i64;
    let mut den = 0i64;
    for i in 0..n {
        let srow = &src[(uv_y + i) * SB_SRC_STRIDE + uv_x..];
        let arow = &ac[i * n..(i + 1) * n];
        for j in 0..n {
            let a = i64::from(arow[j]);
            let c = i64::from(srow[j]) - dc_i;
            num += a * c;
            den += a * a;
        }
    }
    if den == 0 {
        return 0;
    }
    // alpha ≈ 64 * num / den, rounded to nearest integer and clamped to [-16, 16].
    let scaled = num.saturating_mul(64);
    let half = den >> 1;
    let q = if scaled >= 0 {
        (scaled.saturating_add(half)) / den
    } else {
        -((-scaled).saturating_add(half) / den)
    };
    q.clamp(-16, 16) as i8
}

/// Apply AV1 §7.11.5 CfL prediction into `out[..count]`.
pub(super) fn apply_cfl(ac: &[i32], dc: u16, alpha: i8, max_val: i32, out: &mut [u16]) {
    let dc_i = i32::from(dc);
    let a = i32::from(alpha);
    if a == 0 {
        out.fill(dc);
        return;
    }
    for (dst, &l) in out.iter_mut().zip(ac.iter()) {
        let scaled = round2_signed(a * l, 6);
        *dst = (dc_i + scaled).clamp(0, max_val) as u16;
    }
}

/// Sum of absolute differences between a square `n×n` SB source region and `pred`.
#[inline]
pub(super) fn sad_square(
    src: &[u16; SB_SRC_STRIDE * SB_SRC_STRIDE],
    lx: usize,
    ly: usize,
    n: usize,
    pred: &[u16],
) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        let srow = &src[(ly + i) * SB_SRC_STRIDE + lx..(ly + i) * SB_SRC_STRIDE + lx + n];
        let prow = &pred[i * n..(i + 1) * n];
        let mut row_sum = 0u32;
        for j in 0..n {
            row_sum += u32::from(srow[j].abs_diff(prow[j]));
        }
        acc += u64::from(row_sum);
    }
    acc
}

/// Sum of 4×4 Hadamard-transformed absolute differences (SATD) over an `n×n` block
/// (`n` a multiple of 4), normalized by `>> 1` to match SAD magnitude.
pub(super) fn satd_square(
    src: &[u16; SB_SRC_STRIDE * SB_SRC_STRIDE],
    lx: usize,
    ly: usize,
    n: usize,
    pred: &[u16],
) -> u64 {
    let mut total = 0u64;
    let mut by = 0usize;
    while by < n {
        let mut bx = 0usize;
        while bx < n {
            let mut m = [0i32; 16];
            for r in 0..4 {
                let si = (ly + by + r) * SB_SRC_STRIDE + lx + bx;
                let pi = (by + r) * n + bx;
                let d0 = i32::from(src[si]) - i32::from(pred[pi]);
                let d1 = i32::from(src[si + 1]) - i32::from(pred[pi + 1]);
                let d2 = i32::from(src[si + 2]) - i32::from(pred[pi + 2]);
                let d3 = i32::from(src[si + 3]) - i32::from(pred[pi + 3]);
                let s0 = d0 + d1;
                let s1 = d0 - d1;
                let s2 = d2 + d3;
                let s3 = d2 - d3;
                m[r * 4] = s0 + s2;
                m[r * 4 + 1] = s0 - s2;
                m[r * 4 + 2] = s1 + s3;
                m[r * 4 + 3] = s1 - s3;
            }
            let mut blk = 0u32;
            for c in 0..4 {
                let s0 = m[c] + m[4 + c];
                let s1 = m[c] - m[4 + c];
                let s2 = m[8 + c] + m[12 + c];
                let s3 = m[8 + c] - m[12 + c];
                blk += (s0 + s2).unsigned_abs()
                    + (s0 - s2).unsigned_abs()
                    + (s1 + s3).unsigned_abs()
                    + (s1 - s3).unsigned_abs();
            }
            total += u64::from(blk);
            bx += 4;
        }
        by += 4;
    }
    (total + 1) >> 1
}
