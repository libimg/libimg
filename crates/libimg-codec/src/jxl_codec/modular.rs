//! ISO/IEC 18181-1 Annex I Modular image decoding: self-correcting weighted
//! predictor, MA (meta-adaptive) trees, RCT, Palette, Squeeze, and multi-group
//! / multi-pass frame assembly.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::bits::{BitReader, try_alloc_filled, try_push_budgeted, unpack_signed};
use super::entropy::EntropyCode;
use super::header::{CodestreamHeader, FrameHeader, read_lf_dequant};

const MAX_TRANSFORMS: usize = 512;
const MAX_CHANNELS: usize = 4096;
const MAX_TREE_NODES: usize = 1 << 20;
const MAX_PROPERTIES: u32 = 256;
const MAX_SQUEEZE_STEPS: usize = 512;

/// ISO/IEC 18181-1 §I.2.2 reciprocal table `divlookup[i] = (1 << 24) / (i + 1)`.
const DIV_LOOKUP: [u32; 64] = {
    let mut t = [0u32; 64];
    let mut i = 0usize;
    while i < 64 {
        t[i] = (1u32 << 24) / ((i as u32) + 1);
        i += 1;
    }
    t
};

/// ISO/IEC 18181-1 §I.3.2 Table I.4 implicit 72-entry delta palette for 3-channel
/// `Palette` transforms.
const DELTA_PALETTE: [[i16; 3]; 72] = [
    [0, 0, 0],
    [4, 4, 4],
    [11, 0, 0],
    [0, 0, -13],
    [0, -12, 0],
    [-10, -10, -10],
    [-18, -18, -18],
    [-27, -27, -27],
    [-18, -18, 0],
    [0, 0, -32],
    [-32, 0, 0],
    [-37, -37, -37],
    [0, -32, -32],
    [24, 24, 45],
    [50, 50, 50],
    [-45, -24, -24],
    [-24, -45, -45],
    [0, -24, -24],
    [-34, -34, 0],
    [-24, 0, -24],
    [-45, -45, -24],
    [64, 64, 64],
    [-32, 0, -32],
    [0, -32, 0],
    [-32, 0, 32],
    [-24, -45, -24],
    [45, 24, 45],
    [24, -24, -45],
    [-45, -24, 24],
    [80, 80, 80],
    [64, 0, 0],
    [0, 0, -64],
    [0, -64, -64],
    [-24, -24, 45],
    [96, 96, 96],
    [64, 64, 0],
    [45, -24, -24],
    [34, -34, 0],
    [112, 112, 112],
    [24, -45, -45],
    [45, 45, -24],
    [0, -32, 32],
    [24, -24, 45],
    [0, 96, 96],
    [45, -24, 24],
    [24, -45, -24],
    [-24, -45, 24],
    [0, -64, 0],
    [96, 0, 0],
    [128, 128, 128],
    [64, 0, 64],
    [144, 144, 144],
    [96, 96, 0],
    [-36, -36, 36],
    [45, -24, -45],
    [45, -45, -24],
    [0, 0, -96],
    [0, 128, 128],
    [0, 96, 0],
    [45, 24, -45],
    [-128, 0, 0],
    [24, -45, 24],
    [-45, 24, -45],
    [64, 0, -64],
    [64, -64, -64],
    [96, 0, 96],
    [45, -45, 24],
    [24, 45, -45],
    [64, 64, -64],
    [128, 128, 0],
    [0, 0, -128],
    [-24, 45, -45],
];

/// Self-correcting weighted predictor parameters (ISO/IEC 18181-1 §I.2.2).
#[derive(Debug, Clone, Copy)]
pub(super) struct WpParams {
    p1: i64,
    p2: i64,
    p3a: i64,
    p3b: i64,
    p3c: i64,
    p3d: i64,
    p3e: i64,
    w: [u32; 4],
}

impl Default for WpParams {
    fn default() -> Self {
        Self {
            p1: 16,
            p2: 10,
            p3a: 7,
            p3b: 7,
            p3c: 7,
            p3d: 0,
            p3e: 0,
            w: [13, 12, 12, 12],
        }
    }
}

impl WpParams {
    fn read(br: &mut BitReader<'_>) -> ImgResult<Self> {
        if br.read_bool()? {
            return Ok(Self::default());
        }
        Ok(Self {
            p1: i64::from(br.read_bits(5)?),
            p2: i64::from(br.read_bits(5)?),
            p3a: i64::from(br.read_bits(5)?),
            p3b: i64::from(br.read_bits(5)?),
            p3c: i64::from(br.read_bits(5)?),
            p3d: i64::from(br.read_bits(5)?),
            p3e: i64::from(br.read_bits(5)?),
            w: [
                br.read_bits(4)?,
                br.read_bits(4)?,
                br.read_bits(4)?,
                br.read_bits(4)?,
            ],
        })
    }
}

/// Rolling two-row state for the ISO/IEC 18181-1 §I.2.2 weighted predictor.
struct WpState {
    params: WpParams,
    width: usize,
    /// Padded with 2 entries on the left and 1 on the right (`idx = x + 2`).
    true_prev: Vec<i32>,
    true_curr: Vec<i32>,
    sub_prev: Vec<[u32; 4]>,
    sub_curr: Vec<[u32; 4]>,
    /// Precomputed `snw + sn + sne` for each `x in 0..width` on the current row.
    sub_prev_sum: Vec<[u64; 4]>,
    /// Precomputed largest-magnitude error among `(en, enw, ene)` (tie-breaking
    /// in that exact order) for each `x in 0..width`.
    prev_max_err: Vec<i32>,
    /// Precomputed `enw*p3a + en*p3b + ene*p3c` for each `x in 0..width`.
    prev_s3: Vec<i64>,
    ew: i64,
    sw: [u64; 4],
    sww: [u64; 4],
    last_pred8: i64,
    last_sub: [i64; 4],
}

impl WpState {
    fn new(params: WpParams, width: usize, budget: &ResourceBudget) -> ImgResult<Self> {
        let stride = width + 3;
        Ok(Self {
            params,
            width,
            true_prev: try_alloc_filled(stride, 0i32, budget)?,
            true_curr: try_alloc_filled(stride, 0i32, budget)?,
            sub_prev: try_alloc_filled(stride, [0u32; 4], budget)?,
            sub_curr: try_alloc_filled(stride, [0u32; 4], budget)?,
            sub_prev_sum: try_alloc_filled(width, [0u64; 4], budget)?,
            prev_max_err: try_alloc_filled(width, 0i32, budget)?,
            prev_s3: try_alloc_filled(width, 0i64, budget)?,
            ew: 0,
            sw: [0; 4],
            sww: [0; 4],
            last_pred8: 0,
            last_sub: [0; 4],
        })
    }

    fn next_row(&mut self) {
        core::mem::swap(&mut self.true_prev, &mut self.true_curr);
        core::mem::swap(&mut self.sub_prev, &mut self.sub_curr);
        let w = self.width;
        if w > 0 {
            self.true_prev[1] = self.true_prev[2];
            self.true_prev[w + 2] = self.true_prev[w + 1];
            self.sub_prev[1] = self.sub_prev[2];
            self.sub_prev[w + 2] = self.sub_prev[w + 1];
            let p = &self.params;
            for x in 0..w {
                let i = x + 2;
                let snw = self.sub_prev[i - 1];
                let sn = self.sub_prev[i];
                let sne = self.sub_prev[i + 1];
                self.sub_prev_sum[x] = [
                    u64::from(sn[0]) + u64::from(snw[0]) + u64::from(sne[0]),
                    u64::from(sn[1]) + u64::from(snw[1]) + u64::from(sne[1]),
                    u64::from(sn[2]) + u64::from(snw[2]) + u64::from(sne[2]),
                    u64::from(sn[3]) + u64::from(snw[3]) + u64::from(sne[3]),
                ];
                let enw = i64::from(self.true_prev[i - 1]);
                let en = i64::from(self.true_prev[i]);
                let ene = i64::from(self.true_prev[i + 1]);
                let mut me = en;
                if enw.abs() > me.abs() {
                    me = enw;
                }
                if ene.abs() > me.abs() {
                    me = ene;
                }
                self.prev_max_err[x] = me as i32;
                self.prev_s3[x] = enw * p.p3a + en * p.p3b + ene * p.p3c;
            }
        }
        self.ew = 0;
        self.sw = [0; 4];
        self.sww = [0; 4];
    }

    /// Property 15: largest-magnitude signed neighbor error among W, N, NW, NE.
    /// Computed before MA-tree walk and entropy decode so `predict_val` overlaps
    /// with symbol decoding instead of gating it.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn max_error(&self, x: usize) -> i32 {
        let pme = i64::from(self.prev_max_err[x]);
        let ew = self.ew;
        if pme.abs() > ew.abs() {
            pme as i32
        } else {
            ew as i32
        }
    }

    /// Compute the weighted prediction for pixel `x` (and stash state for `update`).
    #[inline]
    fn predict_val(&mut self, x: usize, nb: &Neighbors, is_last: bool) -> i32 {
        let i = x + 2;
        let p = &self.params;
        let n3 = i64::from(nb.n) << 3;
        let nw3 = i64::from(nb.nw) << 3;
        let ne3 = i64::from(nb.ne) << 3;
        let w3 = i64::from(nb.w) << 3;
        let nn3 = i64::from(nb.nn) << 3;

        let tp = &self.true_prev[i - 1..i + 2];
        let enw = i64::from(tp[0]);
        let en = i64::from(tp[1]);
        let ene = i64::from(tp[2]);
        let ew = self.ew;
        let en_ew = en + ew;

        let sub = [
            w3 + ne3 - n3,
            n3 - (((en_ew + ene) * p.p1) >> 5),
            w3 - (((en_ew + enw) * p.p2) >> 5),
            n3 - ((self.prev_s3[x] + (nn3 - n3) * p.p3d + (nw3 - w3) * p.p3e) >> 5),
        ];

        let ps = self.sub_prev_sum[x];
        let sw = self.sw;
        let sww = self.sww;

        let mut wt = [0u64; 4];
        let mut sum_w = 0u64;
        for k in 0..4 {
            let mut e = ps[k] + sw[k] + sww[k];
            if is_last {
                e += sw[k];
            }
            // Branchless `floor(log2(max(e, 63))) - 5`, always in `0..=58`.
            let sh = 58 - (e | 63).leading_zeros();
            let idx = ((e >> sh) as usize) & 63;
            let wk = 4 + ((u64::from(p.w[k]) * u64::from(DIV_LOOKUP[idx])) >> sh);
            wt[k] = wk;
            sum_w += wk;
        }
        // `sum_w >= 16` (each `wk >= 4`), so `log_w >= 4`.
        let wshift = 59 - (sum_w | 16).leading_zeros();
        let w0 = wt[0] >> wshift;
        let w1 = wt[1] >> wshift;
        let w2 = wt[2] >> wshift;
        let w3w = wt[3] >> wshift;
        let norm_sum = w0 + w1 + w2 + w3w;
        let s = (norm_sum >> 1) as i64 - 1
            + sub[0] * (w0 as i64)
            + sub[1] * (w1 as i64)
            + sub[2] * (w2 as i64)
            + sub[3] * (w3w as i64);
        let mut pred8 = (s * i64::from(DIV_LOOKUP[(norm_sum as usize - 1) & 63])) >> 24;
        if ((ew ^ en) | (en ^ enw)) <= 0 {
            let lo = n3.min(w3).min(ne3);
            let hi = n3.max(w3).max(ne3);
            pred8 = pred8.clamp(lo, hi);
        }

        self.last_pred8 = pred8;
        self.last_sub = sub;
        ((pred8 + 3) >> 3) as i32
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn update(&mut self, x: usize, true_val: i32) {
        let i = x + 2;
        let tv8 = i64::from(true_val) << 3;
        let err = (self.last_pred8 - tv8).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        self.true_curr[i] = err;
        self.ew = i64::from(err);
        let mut se = [0u32; 4];
        let mut se64 = [0u64; 4];
        for k in 0..4 {
            let d = (self.last_sub[k] - tv8).unsigned_abs();
            let v = ((d + 3) >> 3).min(u64::from(u32::MAX));
            se[k] = v as u32;
            se64[k] = v;
        }
        self.sub_curr[i] = se;
        self.sww = self.sw;
        self.sw = se64;
    }
}

#[derive(Clone, Copy)]
struct Neighbors {
    w: i32,
    n: i32,
    nw: i32,
    ne: i32,
    nn: i32,
    ww: i32,
    nee: i32,
}

#[inline]
fn gather_neighbors(data: &[i32], width: usize, x: usize, y: usize) -> Neighbors {
    let row = y * width;
    let w = if x > 0 {
        data[row + x - 1]
    } else if y > 0 {
        data[row - width + x]
    } else {
        0
    };
    let n = if y > 0 { data[row - width + x] } else { w };
    let nw = if x > 0 && y > 0 {
        data[row - width + x - 1]
    } else {
        w
    };
    let ne = if x + 1 < width && y > 0 {
        data[row - width + x + 1]
    } else {
        n
    };
    let nn = if y > 1 { data[row - 2 * width + x] } else { n };
    let ww = if x > 1 { data[row + x - 2] } else { w };
    let nee = if x + 2 < width && y > 0 {
        data[row - width + x + 2]
    } else {
        ne
    };
    Neighbors {
        w,
        n,
        nw,
        ne,
        nn,
        ww,
        nee,
    }
}

#[inline]
fn eval_predictor(pred: u8, nb: &Neighbors, wp_pred: i32) -> i32 {
    let w = i64::from(nb.w);
    let n = i64::from(nb.n);
    let nw = i64::from(nb.nw);
    let ne = i64::from(nb.ne);
    match pred {
        0 => 0,
        1 => nb.w,
        2 => nb.n,
        3 => ((w + n) / 2) as i32,
        4 => {
            if (n - nw).abs() < (w - nw).abs() {
                nb.w
            } else {
                nb.n
            }
        }
        5 => {
            let lo = n.min(w);
            let hi = n.max(w);
            (n + w - nw).clamp(lo, hi) as i32
        }
        6 => wp_pred,
        7 => nb.ne,
        8 => nb.nw,
        9 => nb.ww,
        10 => ((w + nw) / 2) as i32,
        11 => ((n + nw) / 2) as i32,
        12 => ((n + ne) / 2) as i32,
        13 => {
            let nn = i64::from(nb.nn);
            let ww = i64::from(nb.ww);
            let nee = i64::from(nb.nee);
            ((6 * n - 2 * nn + 7 * w + ww + nee + 3 * ne + 8) / 16) as i32
        }
        _ => 0,
    }
}

/// One node of an ISO/IEC 18181-1 §I.2.1 MA tree.
#[derive(Clone, Copy)]
enum MaNode {
    Branch {
        property: u16,
        splitval: i32,
        left: u32,
        right: u32,
    },
    Leaf {
        ctx: u32,
        predictor: u8,
        offset: i32,
        multiplier: u32,
    },
}

/// Decoded MA tree paired with its leaf entropy code.
struct MaTree {
    nodes: Vec<MaNode>,
    code: EntropyCode,
    max_prev_ch: usize,
}

impl MaTree {
    fn read(br: &mut BitReader<'_>, budget: &ResourceBudget) -> ImgResult<Self> {
        let tree_code = EntropyCode::read(br, 6, budget)?;
        let mut reader = tree_code.reader(br, 0, budget)?;
        let mut nodes = Vec::new();
        let mut to_decode = 1usize;
        let mut num_leaves = 0u32;
        let mut max_prev_ch = 0usize;

        while to_decode > 0 {
            to_decode -= 1;
            if nodes.len() >= MAX_TREE_NODES {
                return Err(ImgError::malformed(
                    "JXL MA tree exceeds maximum node count",
                    Some(br.byte_offset() as u64),
                ));
            }
            let prop = reader.read_symbol(br, 1)?;
            if prop == 0 {
                let predictor = reader.read_symbol(br, 2)?;
                if predictor > 13 {
                    return Err(ImgError::malformed(
                        format!("invalid JXL MA tree predictor {predictor}"),
                        Some(br.byte_offset() as u64),
                    ));
                }
                let offset = unpack_signed(reader.read_symbol(br, 3)?);
                let mul_log = reader.read_symbol(br, 4)?;
                let mul_bits = reader.read_symbol(br, 5)?;
                if mul_log > 30 {
                    return Err(ImgError::malformed(
                        "invalid JXL MA tree multiplier shift",
                        Some(br.byte_offset() as u64),
                    ));
                }
                let multiplier = (mul_bits.wrapping_add(1))
                    .checked_shl(mul_log)
                    .ok_or_else(|| ImgError::malformed("JXL MA multiplier overflow", None))?;
                if multiplier == 0 {
                    return Err(ImgError::malformed("zero JXL MA multiplier", None));
                }
                try_push_budgeted(
                    &mut nodes,
                    MaNode::Leaf {
                        ctx: num_leaves,
                        predictor: predictor as u8,
                        offset,
                        multiplier,
                    },
                    MAX_TREE_NODES,
                    budget,
                )?;
                num_leaves += 1;
            } else {
                let p = prop - 1;
                if p >= MAX_PROPERTIES {
                    return Err(ImgError::malformed(
                        "JXL MA tree property index out of range",
                        Some(br.byte_offset() as u64),
                    ));
                }
                if p >= 16 {
                    let k = ((p - 16) / 4) as usize + 1;
                    if k > max_prev_ch {
                        max_prev_ch = k;
                    }
                }
                let splitval = unpack_signed(reader.read_symbol(br, 0)?);
                let left = (nodes.len() + to_decode + 1) as u32;
                let right = left + 1;
                try_push_budgeted(
                    &mut nodes,
                    MaNode::Branch {
                        property: p as u16,
                        splitval,
                        left,
                        right,
                    },
                    MAX_TREE_NODES,
                    budget,
                )?;
                to_decode += 2;
            }
        }
        reader.check_final_state(br)?;
        if num_leaves == 0 {
            return Err(ImgError::malformed("empty JXL MA tree", None));
        }
        let code = EntropyCode::read(br, num_leaves as usize, budget)?;
        Ok(Self {
            nodes,
            code,
            max_prev_ch,
        })
    }

    /// Prune branches on constant `(channel, stream_id)` properties (`0` and `1`).
    fn compact_for_channel(
        &self,
        ch_idx: i32,
        stream_id: i32,
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<MaNode>, bool)> {
        let cap = self.nodes.len();
        let mut out = Vec::new();
        let mut uses_wp = false;
        let mut stack: Vec<(u32, Option<(usize, bool)>)> = Vec::new();
        try_push_budgeted(&mut stack, (0, None), cap, budget)?;
        while let Some((mut src, parent)) = stack.pop() {
            loop {
                match self.nodes[src as usize] {
                    MaNode::Branch {
                        property: 0,
                        splitval,
                        left,
                        right,
                    } => {
                        src = if ch_idx > splitval { left } else { right };
                    }
                    MaNode::Branch {
                        property: 1,
                        splitval,
                        left,
                        right,
                    } => {
                        src = if stream_id > splitval { left } else { right };
                    }
                    _ => break,
                }
            }
            let dst = out.len() as u32;
            if let Some((pi, is_left)) = parent
                && let MaNode::Branch { left, right, .. } = &mut out[pi]
            {
                if is_left {
                    *left = dst;
                } else {
                    *right = dst;
                }
            }
            match self.nodes[src as usize] {
                MaNode::Branch {
                    property,
                    splitval,
                    left,
                    right,
                } => {
                    if property == 15 {
                        uses_wp = true;
                    }
                    let pi = out.len();
                    try_push_budgeted(
                        &mut out,
                        MaNode::Branch {
                            property,
                            splitval,
                            left: 0,
                            right: 0,
                        },
                        cap,
                        budget,
                    )?;
                    try_push_budgeted(&mut stack, (right, Some((pi, false))), cap, budget)?;
                    try_push_budgeted(&mut stack, (left, Some((pi, true))), cap, budget)?;
                }
                leaf @ MaNode::Leaf { predictor, .. } => {
                    if predictor == 6 {
                        uses_wp = true;
                    }
                    try_push_budgeted(&mut out, leaf, cap, budget)?;
                }
            }
        }
        Ok((out, uses_wp))
    }
}

#[derive(Clone, Copy)]
struct SqueezeParam {
    horizontal: bool,
    in_place: bool,
    begin_c: usize,
    num_c: usize,
}

#[derive(Clone)]
enum Transform {
    Rct {
        begin_c: usize,
        rct_type: u32,
    },
    Palette {
        begin_c: usize,
        num_c: usize,
        nb_colours: usize,
        nb_deltas: usize,
        d_pred: u8,
        /// Saved `nb_meta_channels` after applying meta-transform (for inverse).
        ordered_prev_meta: usize,
    },
    Squeeze {
        steps: Vec<SqueezeParam>,
    },
}

fn read_begin_c(br: &mut BitReader<'_>) -> ImgResult<usize> {
    Ok(br.read_u32([(0, 3), (8, 6), (72, 10), (1096, 13)])? as usize)
}

fn read_transform(br: &mut BitReader<'_>) -> ImgResult<Transform> {
    let id = br.read_bits(2)?;
    match id {
        0 => {
            let begin_c = read_begin_c(br)?;
            let rct_type = br.read_u32([(6, 0), (0, 2), (2, 4), (10, 6)])?;
            if rct_type >= 42 {
                return Err(ImgError::malformed(
                    format!("invalid JXL RCT type {rct_type}"),
                    Some(br.byte_offset() as u64),
                ));
            }
            Ok(Transform::Rct { begin_c, rct_type })
        }
        1 => {
            let begin_c = read_begin_c(br)?;
            let num_c = br.read_u32([(1, 0), (3, 0), (4, 0), (1, 13)])? as usize;
            let nb_colours = br.read_u32([(0, 8), (256, 10), (1280, 12), (5376, 16)])? as usize;
            let nb_deltas = br.read_u32([(0, 0), (1, 8), (257, 10), (1281, 16)])? as usize;
            if nb_deltas > nb_colours {
                return Err(ImgError::malformed(
                    "JXL palette nb_deltas exceeds nb_colours",
                    Some(br.byte_offset() as u64),
                ));
            }
            let d_pred = br.read_bits(4)? as u8;
            if d_pred > 13 {
                return Err(ImgError::malformed(
                    "invalid JXL palette delta predictor",
                    Some(br.byte_offset() as u64),
                ));
            }
            Ok(Transform::Palette {
                begin_c,
                num_c,
                nb_colours,
                nb_deltas,
                d_pred,
                ordered_prev_meta: 0,
            })
        }
        2 => {
            let num_sq = br.read_u32([(0, 0), (1, 4), (9, 6), (41, 8)])? as usize;
            let mut steps = Vec::with_capacity(num_sq);
            for _ in 0..num_sq {
                let horizontal = br.read_bool()?;
                let in_place = br.read_bool()?;
                let begin_c = read_begin_c(br)?;
                let num_c = br.read_u32([(1, 0), (2, 0), (3, 0), (4, 4)])? as usize;
                steps.push(SqueezeParam {
                    horizontal,
                    in_place,
                    begin_c,
                    num_c,
                });
            }
            Ok(Transform::Squeeze { steps })
        }
        _ => Err(ImgError::malformed(
            "reserved JXL Modular transform ID 3",
            Some(br.byte_offset() as u64),
        )),
    }
}

#[derive(Clone)]
pub(super) struct Channel {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) hshift: i32,
    pub(super) vshift: i32,
    pub(super) data: Vec<i32>,
}

impl Channel {
    pub(super) fn meta(w: usize, h: usize, hshift: i32, vshift: i32) -> Self {
        Self {
            w,
            h,
            hshift,
            vshift,
            data: Vec::new(),
        }
    }

    fn alloc(&mut self, budget: &ResourceBudget) -> ImgResult<()> {
        let len = self
            .w
            .checked_mul(self.h)
            .ok_or_else(|| ImgError::overflow("jxl_channel_px", None, None))?;
        if self.data.len() != len {
            self.data = try_alloc_filled(len, 0i32, budget)?;
        }
        Ok(())
    }
}

fn default_squeeze_steps(channels: &[Channel], nb_meta: usize) -> Vec<SqueezeParam> {
    let mut steps = Vec::new();
    if nb_meta >= channels.len() {
        return steps;
    }
    let first = nb_meta;
    let count = channels.len() - first;
    let mut w = channels[first].w;
    let mut h = channels[first].h;
    if count > 2
        && channels[first + 1].w == w
        && channels[first + 1].h == h
        && channels[first + 2].w == w
        && channels[first + 2].h == h
    {
        steps.push(SqueezeParam {
            horizontal: true,
            in_place: false,
            begin_c: first + 1,
            num_c: 2,
        });
        steps.push(SqueezeParam {
            horizontal: false,
            in_place: false,
            begin_c: first + 1,
            num_c: 2,
        });
    }
    let wide = w > h;
    if !wide && h > 8 {
        steps.push(SqueezeParam {
            horizontal: false,
            in_place: true,
            begin_c: first,
            num_c: count,
        });
        h = h.div_ceil(2);
    }
    while (w > 8 || h > 8) && steps.len() < MAX_SQUEEZE_STEPS {
        if w > 8 {
            steps.push(SqueezeParam {
                horizontal: true,
                in_place: true,
                begin_c: first,
                num_c: count,
            });
            w = w.div_ceil(2);
        }
        if h > 8 {
            steps.push(SqueezeParam {
                horizontal: false,
                in_place: true,
                begin_c: first,
                num_c: count,
            });
            h = h.div_ceil(2);
        }
    }
    steps
}

/// Per-transform allocation delta reported by `apply_meta_transform` so
/// `read_modular_header` can enforce live, transient-inverse, cumulative, and
/// palette-ratio budgets before any pixel buffer is allocated.
#[derive(Clone, Copy, Default)]
struct TransformAlloc {
    /// Extra bytes transiently live alongside the post-transform channel set
    /// during `apply_inverse_transform` (`out_chs` for `Palette`, largest
    /// single merged channel for `Squeeze`).
    inv_peak_extra: u64,
    /// Total bytes newly allocated while running `apply_inverse_transform`.
    inv_alloc: u64,
    /// Bytes in a newly introduced `Palette` meta-channel (`0` otherwise).
    palette_bytes: u64,
}

#[inline]
fn plane_bytes(w: usize, h: usize) -> ImgResult<u64> {
    (w as u64)
        .checked_mul(h as u64)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("jxl_plane_bytes", None, None))
}

fn channel_bytes(channels: &[Channel]) -> ImgResult<u64> {
    let mut total = 0u64;
    for ch in channels {
        total = total
            .checked_add(plane_bytes(ch.w, ch.h)?)
            .ok_or_else(|| ImgError::overflow("jxl_work_bytes", None, None))?;
    }
    Ok(total)
}

fn apply_meta_transform(
    tr: &mut Transform,
    channels: &mut Vec<Channel>,
    nb_meta: &mut usize,
) -> ImgResult<TransformAlloc> {
    match tr {
        Transform::Rct { begin_c, .. } => {
            if *begin_c + 3 > channels.len() {
                return Err(ImgError::malformed("JXL RCT channel out of range", None));
            }
            let (w, h, hs, vs) = (
                channels[*begin_c].w,
                channels[*begin_c].h,
                channels[*begin_c].hshift,
                channels[*begin_c].vshift,
            );
            for k in 1..3 {
                let c = &channels[*begin_c + k];
                if c.w != w || c.h != h || c.hshift != hs || c.vshift != vs {
                    return Err(ImgError::malformed("JXL RCT channel size mismatch", None));
                }
            }
            Ok(TransformAlloc::default())
        }
        Transform::Palette {
            begin_c,
            num_c,
            nb_colours,
            ordered_prev_meta,
            ..
        } => {
            if *begin_c + *num_c > channels.len() {
                return Err(ImgError::malformed(
                    "JXL Palette channel out of range",
                    None,
                ));
            }
            if *begin_c < *nb_meta && *begin_c + *num_c > *nb_meta {
                return Err(ImgError::malformed(
                    "JXL Palette crosses meta-channel boundary",
                    None,
                ));
            }
            let (w, h, hs, vs) = (
                channels[*begin_c].w,
                channels[*begin_c].h,
                channels[*begin_c].hshift,
                channels[*begin_c].vshift,
            );
            for k in 1..*num_c {
                let c = &channels[*begin_c + k];
                if c.w != w || c.h != h || c.hshift != hs || c.vshift != vs {
                    return Err(ImgError::malformed(
                        "JXL Palette channel size mismatch",
                        None,
                    ));
                }
            }
            let out_bytes = plane_bytes(w, h)?
                .checked_mul(*num_c as u64)
                .ok_or_else(|| ImgError::overflow("jxl_palette_out_bytes", None, None))?;
            let palette_bytes = plane_bytes(*nb_colours, *num_c)?;
            if *begin_c < *nb_meta {
                *nb_meta -= *num_c - 1;
            }
            channels.drain((*begin_c + 1)..(*begin_c + *num_c));
            channels.insert(0, Channel::meta(*nb_colours, *num_c, -1, -1));
            *nb_meta += 1;
            *ordered_prev_meta = *nb_meta;
            if channels.len() > MAX_CHANNELS {
                return Err(ImgError::malformed("too many JXL Modular channels", None));
            }
            Ok(TransformAlloc {
                inv_peak_extra: out_bytes,
                inv_alloc: out_bytes,
                palette_bytes,
            })
        }
        Transform::Squeeze { steps } => {
            if steps.is_empty() {
                *steps = default_squeeze_steps(channels, *nb_meta);
            }
            let mut max_merged = 0u64;
            let mut total_merged = 0u64;
            for sp in steps.iter() {
                if sp.begin_c + sp.num_c > channels.len() {
                    return Err(ImgError::malformed(
                        "JXL Squeeze channel out of range",
                        None,
                    ));
                }
                if sp.begin_c < *nb_meta {
                    return Err(ImgError::malformed("JXL Squeeze on meta channel", None));
                }
                if channels.len() + sp.num_c > MAX_CHANNELS {
                    return Err(ImgError::malformed("too many JXL Squeeze channels", None));
                }
                let base_offset = if sp.in_place {
                    sp.begin_c + sp.num_c
                } else {
                    channels.len()
                };
                for (k, c) in (sp.begin_c..sp.begin_c + sp.num_c).enumerate() {
                    let ch = &mut channels[c];
                    if ch.hshift > 30 || ch.vshift > 30 {
                        return Err(ImgError::malformed("JXL Squeeze shift overflow", None));
                    }
                    let merged = plane_bytes(ch.w, ch.h)?;
                    max_merged = max_merged.max(merged);
                    total_merged = total_merged
                        .checked_add(merged)
                        .ok_or_else(|| ImgError::overflow("jxl_squeeze_bytes", None, None))?;
                    let resid = if sp.horizontal {
                        let w = ch.w;
                        let new_w = w.div_ceil(2);
                        let res_w = w - new_w;
                        ch.w = new_w;
                        ch.hshift += 1;
                        Channel::meta(res_w, ch.h, ch.hshift, ch.vshift)
                    } else {
                        let h = ch.h;
                        let new_h = h.div_ceil(2);
                        let res_h = h - new_h;
                        ch.h = new_h;
                        ch.vshift += 1;
                        Channel::meta(ch.w, res_h, ch.hshift, ch.vshift)
                    };
                    channels.insert(base_offset + k, resid);
                }
            }
            Ok(TransformAlloc {
                inv_peak_extra: max_merged,
                inv_alloc: total_merged,
                palette_bytes: 0,
            })
        }
    }
}

#[inline]
fn smooth_tendency(b: i64, a: i64, n: i64) -> i64 {
    let mut diff = 0i64;
    if b >= a && a >= n {
        diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
    } else if b <= a && a <= n {
        diff = (4 * b - 3 * n - a - 6) / 12;
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
    }
    diff
}

fn inv_hsqueeze(avg: &Channel, res: &Channel, budget: &ResourceBudget) -> ImgResult<Channel> {
    let w = avg.w + res.w;
    let h = avg.h;
    let mut out = Channel::meta(w, h, avg.hshift - 1, avg.vshift);
    out.alloc(budget)?;
    if w == 0 || h == 0 {
        return Ok(out);
    }
    for y in 0..h {
        let arow = &avg.data[y * avg.w..(y + 1) * avg.w];
        let rrow = &res.data[y * res.w..(y + 1) * res.w];
        let orow = &mut out.data[y * w..(y + 1) * w];
        for x in 0..res.w {
            let a = i64::from(arow[x]);
            let r = i64::from(rrow[x]);
            let next_a = if x + 1 < avg.w {
                i64::from(arow[x + 1])
            } else {
                a
            };
            let left = if x > 0 { i64::from(orow[2 * x - 1]) } else { a };
            let diff = r + smooth_tendency(left, a, next_a);
            let first = a + diff / 2;
            let second = first - diff;
            orow[2 * x] = first as i32;
            orow[2 * x + 1] = second as i32;
        }
        if avg.w > res.w {
            orow[w - 1] = arow[avg.w - 1];
        }
    }
    Ok(out)
}

fn inv_vsqueeze(avg: &Channel, res: &Channel, budget: &ResourceBudget) -> ImgResult<Channel> {
    let w = avg.w;
    let h = avg.h + res.h;
    let mut out = Channel::meta(w, h, avg.hshift, avg.vshift - 1);
    out.alloc(budget)?;
    if w == 0 || h == 0 {
        return Ok(out);
    }
    for y in 0..res.h {
        let arow = &avg.data[y * w..(y + 1) * w];
        let nrow = if y + 1 < avg.h {
            &avg.data[(y + 1) * w..(y + 2) * w]
        } else {
            arow
        };
        let rrow = &res.data[y * w..(y + 1) * w];
        for x in 0..w {
            let a = i64::from(arow[x]);
            let r = i64::from(rrow[x]);
            let next_a = i64::from(nrow[x]);
            let top = if y > 0 {
                i64::from(out.data[(2 * y - 1) * w + x])
            } else {
                a
            };
            let diff = r + smooth_tendency(top, a, next_a);
            let first = a + diff / 2;
            let second = first - diff;
            out.data[2 * y * w + x] = first as i32;
            out.data[(2 * y + 1) * w + x] = second as i32;
        }
    }
    if avg.h > res.h {
        let src = &avg.data[(avg.h - 1) * w..avg.h * w];
        out.data[(h - 1) * w..h * w].copy_from_slice(src);
    }
    Ok(out)
}

fn implicit_palette_value(idx: i32, c: usize, nb_colours: usize, bit_depth: u32) -> (i32, bool) {
    let bd = bit_depth.clamp(1, 24);
    if idx < 0 {
        let k = (!idx) as usize;
        if k < 143 && c < 3 {
            let entry = DELTA_PALETTE[k.div_ceil(2)];
            let v = i64::from(entry[c]);
            let signed = if (k & 1) == 1 { v } else { -v };
            let scaled = if bd >= 8 {
                signed << (bd - 8)
            } else {
                (signed * (1i64 << bd)) / 256
            };
            return (scaled as i32, true);
        }
        return (0, true);
    }
    // ISO/IEC 18181-1 §E.3.3 implicit color cubes (non-delta; nb_deltas <= nb_colours):
    // 0..64 is the 4x4x4 small cube, >=64 is the 5x5x5 large cube (R-fastest).
    if c >= 3 {
        return (0, false);
    }
    let max_val = (1i64 << bd) - 1;
    let u = idx as usize - nb_colours;
    if u < 64 {
        let k = ((u >> (2 * c)) & 3) as i64;
        let offset = if bd >= 3 { 1i64 << (bd - 3) } else { 0 };
        (((k * max_val) / 4 + offset) as i32, false)
    } else {
        let mut v = u - 64;
        for _ in 0..c {
            v /= 5;
        }
        let k = (v % 5) as i64;
        (((k * max_val) / 4) as i32, false)
    }
}

fn apply_inverse_transform(
    tr: &Transform,
    channels: &mut Vec<Channel>,
    wp: WpParams,
    bit_depth: u32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    match tr {
        Transform::Rct { begin_c, rct_type } => {
            let perm = rct_type / 7;
            let custom = rct_type % 7;
            let (_, rest) = channels.split_at_mut(*begin_c);
            let (c0s, rest) = rest.split_at_mut(1);
            let (c1s, c2s) = rest.split_at_mut(1);
            let d0 = &mut c0s[0].data;
            let d1 = &mut c1s[0].data;
            let d2 = &mut c2s[0].data;
            for i in 0..d0.len() {
                let a = d0[i];
                let b = d1[i];
                let c = d2[i];
                let (x, y, z) = match custom {
                    0 => (a, b, c),
                    1 => (a, b, c.wrapping_add(a)),
                    2 => (a, b.wrapping_add(a), c),
                    3 => (a, b.wrapping_add(a), c.wrapping_add(a)),
                    4 => (a, b.wrapping_add((a.wrapping_add(c)) >> 1), c),
                    5 => {
                        let nc = c.wrapping_add(a);
                        (a, b.wrapping_add((a.wrapping_add(nc)) >> 1), nc)
                    }
                    6 => {
                        let tmp = a.wrapping_sub(c >> 1);
                        let g = c.wrapping_add(tmp);
                        let bl = tmp.wrapping_sub(b >> 1);
                        let r = bl.wrapping_add(b);
                        (r, g, bl)
                    }
                    _ => unreachable!(),
                };
                let (o0, o1, o2) = match perm {
                    0 => (x, y, z),
                    1 => (z, x, y),
                    2 => (y, z, x),
                    3 => (x, z, y),
                    4 => (y, x, z),
                    5 => (z, y, x),
                    _ => unreachable!(),
                };
                d0[i] = o0;
                d1[i] = o1;
                d2[i] = o2;
            }
            Ok(())
        }
        Transform::Palette {
            begin_c,
            num_c,
            nb_colours,
            nb_deltas,
            d_pred,
            ..
        } => {
            let pal = channels.remove(0);
            let idx_ch = channels.remove(*begin_c);
            let (w, h, hs, vs) = (idx_ch.w, idx_ch.h, idx_ch.hshift, idx_ch.vshift);
            let mut out_chs = Vec::with_capacity(*num_c);
            for c in 0..*num_c {
                let mut ch = Channel::meta(w, h, hs, vs);
                ch.alloc(budget)?;
                let has_neg_or_delta = *nb_deltas > 0 || idx_ch.data.iter().any(|&v| v < 0);
                let mut wp_state = if *d_pred == 6 && has_neg_or_delta {
                    Some(WpState::new(wp, w, budget)?)
                } else {
                    None
                };
                let prow = if *nb_colours > 0 {
                    &pal.data[c * *nb_colours..(c + 1) * *nb_colours]
                } else {
                    &[]
                };
                for y in 0..h {
                    if y > 0
                        && let Some(ref mut ws) = wp_state
                    {
                        ws.next_row();
                    }
                    for x in 0..w {
                        let idx = idx_ch.data[y * w + x];
                        let (base, is_delta) = if idx >= 0 && (idx as usize) < *nb_colours {
                            (prow[idx as usize], (idx as usize) < *nb_deltas)
                        } else {
                            implicit_palette_value(idx, c, *nb_colours, bit_depth)
                        };
                        let val = if is_delta {
                            let nb = gather_neighbors(&ch.data, w, x, y);
                            let wpp = if let Some(ref mut ws) = wp_state {
                                ws.predict_val(x, &nb, x + 1 == ws.width)
                            } else {
                                0
                            };
                            base.wrapping_add(eval_predictor(*d_pred, &nb, wpp))
                        } else {
                            if let Some(ref mut ws) = wp_state {
                                let nb = gather_neighbors(&ch.data, w, x, y);
                                let _ = ws.predict_val(x, &nb, x + 1 == ws.width);
                            }
                            base
                        };
                        if let Some(ref mut ws) = wp_state {
                            ws.update(x, val);
                        }
                        ch.data[y * w + x] = val;
                    }
                }
                out_chs.push(ch);
            }
            for (k, ch) in out_chs.into_iter().enumerate() {
                channels.insert(*begin_c + k, ch);
            }
            Ok(())
        }
        Transform::Squeeze { steps } => {
            for sp in steps.iter().rev() {
                let offset = if sp.in_place {
                    sp.begin_c + sp.num_c
                } else {
                    channels.len() - sp.num_c
                };
                let resids: Vec<Channel> = channels.drain(offset..offset + sp.num_c).collect();
                for (k, res) in resids.into_iter().enumerate() {
                    let c = sp.begin_c + k;
                    let merged = if sp.horizontal {
                        inv_hsqueeze(&channels[c], &res, budget)?
                    } else {
                        inv_vsqueeze(&channels[c], &res, budget)?
                    };
                    channels[c] = merged;
                }
            }
            Ok(())
        }
    }
}

struct StreamCtx<'a> {
    stream_id: i32,
    wp: WpParams,
    tree: &'a MaTree,
    budget: &'a ResourceBudget,
}

fn decode_modular_channels(
    br: &mut BitReader<'_>,
    channels: &mut [Channel],
    indices: &[usize],
    ctx: &StreamCtx<'_>,
) -> ImgResult<()> {
    let mut reader = ctx.tree.code.reader(br, 0, ctx.budget)?;
    for &ci in indices {
        let (w, h) = (channels[ci].w, channels[ci].h);
        if w == 0 || h == 0 {
            continue;
        }
        channels[ci].alloc(ctx.budget)?;
        reader.set_dist_multiplier(w as u32);

        let (sub_nodes, need_wp) =
            ctx.tree
                .compact_for_channel(ci as i32, ctx.stream_id, ctx.budget)?;
        let mut wp_state = if need_wp {
            Some(WpState::new(ctx.wp, w, ctx.budget)?)
        } else {
            None
        };

        // Collect preceding same-sized channel indices already decoded in this
        // stream (most recent first).
        let mut prev_ids = Vec::new();
        if ctx.tree.max_prev_ch > 0 {
            for &pi in indices.iter().rev() {
                if pi < ci
                    && channels[pi].w == w
                    && channels[pi].h == h
                    && channels[pi].data.len() == w * h
                {
                    prev_ids.push(pi);
                    if prev_ids.len() >= ctx.tree.max_prev_ch {
                        break;
                    }
                }
            }
        }

        let (before, after) = channels.split_at_mut(ci);
        let data = &mut after[0].data;

        // Inspect compacted MA tree to pick a zero-jump-table lookup strategy.
        let mut max_prop = 0u16;
        let mut only_prop15 = true;
        let mut single_pred: Option<u8> = None;
        let mut same_pred = true;
        for node in &sub_nodes {
            match *node {
                MaNode::Branch { property, .. } => {
                    max_prop = max_prop.max(property);
                    if property != 15 {
                        only_prop15 = false;
                    }
                }
                MaNode::Leaf { predictor, .. } => match single_pred {
                    None => single_pred = Some(predictor),
                    Some(p) if p != predictor => same_pred = false,
                    _ => {}
                },
            }
        }
        let no_lz77 = reader.has_no_lz77();

        // Fast 1024-entry LUT when every branch tests only property 15 (WP error).
        if only_prop15 && no_lz77 && w * h >= 256 {
            let walk_p15 = |pv: i32| -> (u32, u8, i32, u32) {
                let mut ni = 0usize;
                loop {
                    match sub_nodes[ni] {
                        MaNode::Leaf {
                            ctx: lc,
                            predictor,
                            offset,
                            multiplier,
                        } => return (lc, predictor, offset, multiplier),
                        MaNode::Branch {
                            splitval,
                            left,
                            right,
                            ..
                        } => {
                            ni = if pv > splitval { left } else { right } as usize;
                        }
                    }
                }
            };
            // Fast 1024-entry LUT covering `[-512, 511]` (WP error is scaled by 8).
            let mut lut = [(0u32, 0u8, 0i32, 0u32); 1024];
            for (idx, slot) in lut.iter_mut().enumerate() {
                *slot = walk_p15(idx as i32 - 512);
            }
            let all_wp = same_pred && single_pred == Some(6);
            let all_grad = same_pred && single_pred == Some(5);
            for y in 0..h {
                if y > 0
                    && let Some(ref mut ws) = wp_state
                {
                    ws.next_row();
                }
                let row = y * w;
                if let Some(ref mut ws) = wp_state {
                    for x in 0..w {
                        let nb = if y >= 2 && x >= 2 && x + 2 < w {
                            Neighbors {
                                w: data[row + x - 1],
                                n: data[row - w + x],
                                nw: data[row - w + x - 1],
                                ne: data[row - w + x + 1],
                                nn: data[row - 2 * w + x],
                                ww: data[row + x - 2],
                                nee: data[row - w + x + 2],
                            }
                        } else {
                            gather_neighbors(data, w, x, y)
                        };
                        let wp_err = ws.max_error(x);
                        let (lc, pred, offset, mult) = if (-512..=511).contains(&wp_err) {
                            lut[(wp_err + 512) as usize]
                        } else {
                            walk_p15(wp_err)
                        };
                        let sym = reader.read_symbol_no_lz77(br, lc as usize)?;
                        let wp_pred = ws.predict_val(x, &nb, x + 1 == w);
                        let diff = unpack_signed(sym)
                            .wrapping_mul(mult as i32)
                            .wrapping_add(offset);
                        let pv = if all_wp {
                            wp_pred
                        } else {
                            eval_predictor(pred, &nb, wp_pred)
                        };
                        let val = diff.wrapping_add(pv);
                        data[row + x] = val;
                        ws.update(x, val);
                    }
                } else {
                    let (lc, pred, offset, mult) = lut[512];
                    let lctx = lc as usize;
                    for x in 0..w {
                        let sym = reader.read_symbol_no_lz77(br, lctx)?;
                        let diff = unpack_signed(sym)
                            .wrapping_mul(mult as i32)
                            .wrapping_add(offset);
                        let pv = if all_grad && y >= 1 && x >= 1 {
                            let wv = i64::from(data[row + x - 1]);
                            let nv = i64::from(data[row - w + x]);
                            let nwv = i64::from(data[row - w + x - 1]);
                            (nv + wv - nwv).clamp(nv.min(wv), nv.max(wv)) as i32
                        } else {
                            let nb = gather_neighbors(data, w, x, y);
                            eval_predictor(pred, &nb, 0)
                        };
                        data[row + x] = diff.wrapping_add(pv);
                    }
                }
            }
            continue;
        }

        // Fast indexed-property path when no previous-channel properties are used.
        // Pre-folds any contiguous root chain splitting on `root_prop` into a
        // 1024-entry LUT covering `[-512, 511]`.
        if max_prop < 16 && no_lz77 {
            let root_prop = match sub_nodes[0] {
                MaNode::Branch { property, .. } => (property as usize) & 15,
                MaNode::Leaf { .. } => 0,
            };
            let mut root_lut = [0u32; 1024];
            let use_root_lut = w * h >= 1024 && sub_nodes.len() > 1;
            if use_root_lut {
                for (idx, slot) in root_lut.iter_mut().enumerate() {
                    let pv = idx as i32 - 512;
                    let mut ni = 0u32;
                    while let MaNode::Branch {
                        property,
                        splitval,
                        left,
                        right,
                    } = sub_nodes[ni as usize]
                    {
                        if (property as usize) != root_prop {
                            break;
                        }
                        ni = if pv > splitval { left } else { right };
                    }
                    *slot = ni;
                }
            }
            let mut props = [0i32; 16];
            props[0] = ci as i32;
            props[1] = ctx.stream_id;
            let all_wp = same_pred && single_pred == Some(6);
            for y in 0..h {
                if y > 0
                    && let Some(ref mut ws) = wp_state
                {
                    ws.next_row();
                }
                props[2] = y as i32;
                let row = y * w;
                let mut prev_grad = 0i32;
                for x in 0..w {
                    let nb = if y >= 2 && x >= 2 && x + 2 < w {
                        Neighbors {
                            w: data[row + x - 1],
                            n: data[row - w + x],
                            nw: data[row - w + x - 1],
                            ne: data[row - w + x + 1],
                            nn: data[row - 2 * w + x],
                            ww: data[row + x - 2],
                            nee: data[row - w + x + 2],
                        }
                    } else {
                        gather_neighbors(data, w, x, y)
                    };
                    let grad = nb.w.wrapping_add(nb.n).wrapping_sub(nb.nw);
                    props[3] = x as i32;
                    props[4] = nb.n.saturating_abs();
                    props[5] = nb.w.saturating_abs();
                    props[6] = nb.n;
                    props[7] = nb.w;
                    props[8] = nb.w.wrapping_sub(prev_grad);
                    props[9] = grad;
                    props[10] = nb.w.wrapping_sub(nb.nw);
                    props[11] = nb.nw.wrapping_sub(nb.n);
                    props[12] = nb.n.wrapping_sub(nb.ne);
                    props[13] = nb.n.wrapping_sub(nb.nn);
                    props[14] = nb.w.wrapping_sub(nb.ww);
                    props[15] = match wp_state {
                        Some(ref ws) => ws.max_error(x),
                        None => 0,
                    };
                    let mut ni = if use_root_lut {
                        let rv = props[root_prop];
                        if (-512..=511).contains(&rv) {
                            root_lut[(rv + 512) as usize] as usize
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let (lctx, pred, offset, mult) = loop {
                        match sub_nodes[ni] {
                            MaNode::Leaf {
                                ctx: lc,
                                predictor,
                                offset,
                                multiplier,
                            } => break (lc as usize, predictor, offset, multiplier),
                            MaNode::Branch {
                                property,
                                splitval,
                                left,
                                right,
                            } => {
                                let pv = props[(property as usize) & 15];
                                ni = if pv > splitval { left } else { right } as usize;
                            }
                        }
                    };
                    let sym = reader.read_symbol_no_lz77(br, lctx)?;
                    let wp_pred = match wp_state {
                        Some(ref mut ws) => ws.predict_val(x, &nb, x + 1 == w),
                        None => 0,
                    };
                    let diff = unpack_signed(sym)
                        .wrapping_mul(mult as i32)
                        .wrapping_add(offset);
                    let pv = if all_wp {
                        wp_pred
                    } else {
                        eval_predictor(pred, &nb, wp_pred)
                    };
                    let val = diff.wrapping_add(pv);
                    data[row + x] = val;
                    prev_grad = grad;
                    if let Some(ref mut ws) = wp_state {
                        ws.update(x, val);
                    }
                }
            }
            continue;
        }

        for y in 0..h {
            if y > 0
                && let Some(ref mut ws) = wp_state
            {
                ws.next_row();
            }
            let row = y * w;
            let mut prev_grad = 0i32;
            for x in 0..w {
                let nb = if y >= 2 && x >= 2 && x + 2 < w {
                    Neighbors {
                        w: data[row + x - 1],
                        n: data[row - w + x],
                        nw: data[row - w + x - 1],
                        ne: data[row - w + x + 1],
                        nn: data[row - 2 * w + x],
                        ww: data[row + x - 2],
                        nee: data[row - w + x + 2],
                    }
                } else {
                    gather_neighbors(data, w, x, y)
                };
                let wp_err = match wp_state {
                    Some(ref ws) => ws.max_error(x),
                    None => 0,
                };

                let mut ni = 0usize;
                let (lctx, pred, offset, mult) = loop {
                    match sub_nodes[ni] {
                        MaNode::Leaf {
                            ctx: lc,
                            predictor,
                            offset,
                            multiplier,
                        } => break (lc as usize, predictor, offset, multiplier),
                        MaNode::Branch {
                            property,
                            splitval,
                            left,
                            right,
                        } => {
                            let pv = match property {
                                0 => ci as i32,
                                1 => ctx.stream_id,
                                2 => y as i32,
                                3 => x as i32,
                                4 => nb.n.saturating_abs(),
                                5 => nb.w.saturating_abs(),
                                6 => nb.n,
                                7 => nb.w,
                                8 => nb.w.wrapping_sub(prev_grad),
                                9 => nb.w.wrapping_add(nb.n).wrapping_sub(nb.nw),
                                10 => nb.w.wrapping_sub(nb.nw),
                                11 => nb.nw.wrapping_sub(nb.n),
                                12 => nb.n.wrapping_sub(nb.ne),
                                13 => nb.n.wrapping_sub(nb.nn),
                                14 => nb.w.wrapping_sub(nb.ww),
                                15 => wp_err,
                                p => {
                                    let k = ((p - 16) / 4) as usize;
                                    let rem = (p - 16) & 3;
                                    if let Some(&pi) = prev_ids.get(k) {
                                        let pdata = &before[pi].data;
                                        let v = pdata[row + x];
                                        match rem {
                                            0 => v.saturating_abs(),
                                            1 => v,
                                            2 | 3 => {
                                                let g = if y >= 1 && x >= 1 {
                                                    let wv = i64::from(pdata[row + x - 1]);
                                                    let nv = i64::from(pdata[row - w + x]);
                                                    let nwv = i64::from(pdata[row - w + x - 1]);
                                                    (nv + wv - nwv).clamp(nv.min(wv), nv.max(wv))
                                                        as i32
                                                } else {
                                                    let pnb = gather_neighbors(pdata, w, x, y);
                                                    eval_predictor(5, &pnb, 0)
                                                };
                                                let d = v.wrapping_sub(g);
                                                if rem == 2 { d.saturating_abs() } else { d }
                                            }
                                            _ => unreachable!(),
                                        }
                                    } else {
                                        0
                                    }
                                }
                            };
                            ni = core::hint::select_unpredictable(pv > splitval, left, right)
                                as usize;
                        }
                    }
                };

                let sym = if no_lz77 {
                    reader.read_symbol_no_lz77(br, lctx)?
                } else {
                    reader.read_symbol(br, lctx)?
                };
                let wp_pred = match wp_state {
                    Some(ref mut ws) => ws.predict_val(x, &nb, x + 1 == w),
                    None => 0,
                };
                let diff = unpack_signed(sym)
                    .wrapping_mul(mult as i32)
                    .wrapping_add(offset);
                let val = diff.wrapping_add(eval_predictor(pred, &nb, wp_pred));
                data[row + x] = val;
                prev_grad = nb.w.wrapping_add(nb.n).wrapping_sub(nb.nw);
                if let Some(ref mut ws) = wp_state {
                    ws.update(x, val);
                }
            }
        }
    }
    reader.check_final_state(br)
}

/// Cumulative working-set and palette-amplification tracker across a Modular
/// frame and all of its `LFGroup` / `PassGroup` substreams.
struct ModularBudget<'a> {
    budget: &'a ResourceBudget,
    compressed_bytes: u64,
    base_live_bytes: u64,
    total_alloc_bytes: u64,
    palette_bytes: u64,
}

impl ModularBudget<'_> {
    fn check_live(&self, stream_bytes: u64) -> ImgResult<()> {
        let live = self
            .base_live_bytes
            .checked_add(stream_bytes)
            .ok_or_else(|| ImgError::overflow("jxl_live_bytes", None, None))?;
        self.budget.check_alloc_bytes(live)
    }

    fn charge_total(&mut self, bytes: u64) -> ImgResult<()> {
        self.total_alloc_bytes = self
            .total_alloc_bytes
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("jxl_total_bytes", None, None))?;
        if self.total_alloc_bytes > self.budget.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                self.budget.max_total_bytes,
                self.total_alloc_bytes,
            ));
        }
        Ok(())
    }

    fn charge_palette(&mut self, bytes: u64) -> ImgResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.palette_bytes = self
            .palette_bytes
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("jxl_palette_bytes", None, None))?;
        self.budget
            .check_decompressed_ratio(self.compressed_bytes, self.palette_bytes)
    }
}

fn read_modular_header(
    br: &mut BitReader<'_>,
    channels: &mut Vec<Channel>,
    nb_meta: &mut usize,
    acct: &mut ModularBudget<'_>,
) -> ImgResult<(bool, WpParams, Vec<Transform>, u64)> {
    let mut cur_bytes = channel_bytes(channels)?;
    acct.check_live(cur_bytes)?;
    let use_global_tree = br.read_bool()?;
    let wp = WpParams::read(br)?;
    let nb_transforms = br.read_u32([(0, 0), (1, 0), (2, 4), (18, 8)])? as usize;
    if nb_transforms > MAX_TRANSFORMS {
        return Err(ImgError::malformed(
            "too many JXL Modular transforms",
            Some(br.byte_offset() as u64),
        ));
    }
    let mut transforms = Vec::with_capacity(nb_transforms);
    for _ in 0..nb_transforms {
        let mut tr = read_transform(br)?;
        let alloc = apply_meta_transform(&mut tr, channels, nb_meta)?;
        cur_bytes = channel_bytes(channels)?;
        let inv_peak = cur_bytes
            .checked_add(alloc.inv_peak_extra)
            .ok_or_else(|| ImgError::overflow("jxl_inv_peak_bytes", None, None))?;
        acct.check_live(inv_peak)?;
        acct.charge_palette(alloc.palette_bytes)?;
        acct.charge_total(alloc.inv_alloc)?;
        transforms.push(tr);
    }
    acct.charge_total(cur_bytes)?;
    Ok((use_global_tree, wp, transforms, cur_bytes))
}

fn decode_substream(
    br: &mut BitReader<'_>,
    stream_id: i32,
    mut sub_channels: Vec<Channel>,
    global_tree: Option<&MaTree>,
    bit_depth: u32,
    acct: &mut ModularBudget<'_>,
) -> ImgResult<Vec<Channel>> {
    if sub_channels.is_empty() {
        return Ok(sub_channels);
    }
    let mut nb_meta = 0usize;
    let (use_global, wp, transforms, _) =
        read_modular_header(br, &mut sub_channels, &mut nb_meta, acct)?;
    let budget = acct.budget;
    let has_pixels = sub_channels.iter().any(|c| c.w > 0 && c.h > 0);
    if has_pixels {
        let local_tree;
        let tree = if use_global {
            global_tree.ok_or_else(|| {
                ImgError::malformed(
                    "JXL Modular substream requests missing global MA tree",
                    Some(br.byte_offset() as u64),
                )
            })?
        } else {
            local_tree = MaTree::read(br, budget)?;
            &local_tree
        };
        let indices: Vec<usize> = (0..sub_channels.len()).collect();
        let ctx = StreamCtx {
            stream_id,
            wp,
            tree,
            budget,
        };
        decode_modular_channels(br, &mut sub_channels, &indices, &ctx)?;
    }
    for tr in transforms.iter().rev() {
        apply_inverse_transform(tr, &mut sub_channels, wp, bit_depth, budget)?;
    }
    Ok(sub_channels)
}

fn group_rect(ch: &Channel, gx: u32, gy: u32, dim: u32) -> (usize, usize, usize, usize) {
    let hs = ch.hshift.max(0) as u32;
    let vs = ch.vshift.max(0) as u32;
    let gw = (dim >> hs.min(31)).max(1) as usize;
    let gh = (dim >> vs.min(31)).max(1) as usize;
    let x0 = (gx as usize).saturating_mul(gw).min(ch.w);
    let y0 = (gy as usize).saturating_mul(gh).min(ch.h);
    let w = gw.min(ch.w - x0);
    let h = gh.min(ch.h - y0);
    (x0, y0, w, h)
}

fn blit_subchannel(dst: &mut Channel, src: &Channel, x0: usize, y0: usize) {
    if src.w == 0 || src.h == 0 {
        return;
    }
    if x0 == 0 && y0 == 0 && src.w == dst.w && src.h == dst.h {
        dst.data.copy_from_slice(&src.data);
        return;
    }
    for y in 0..src.h {
        let s = &src.data[y * src.w..(y + 1) * src.w];
        let d = &mut dst.data[(y0 + y) * dst.w + x0..(y0 + y) * dst.w + x0 + src.w];
        d.copy_from_slice(s);
    }
}

/// Incremental ISO/IEC 18181-1 `GlobalModular` state shared by Modular frames
/// and VarDCT frames (which carry LF coefficients, `HfMetadata`, optional raw
/// quant matrices, and extra channels such as alpha as Modular substreams).
pub(super) struct ModularFrameState<'a> {
    channels: Vec<Channel>,
    global_tree: Option<MaTree>,
    global_wp: WpParams,
    global_transforms: Vec<Transform>,
    lf_idx: Vec<usize>,
    pass_idx: Vec<Vec<usize>>,
    bit_depth: u32,
    acct: ModularBudget<'a>,
}

impl<'a> ModularFrameState<'a> {
    /// Read `GlobalModular` (`has_global_tree`, optional global MA tree, and—when
    /// `channels` is non-empty—the global Modular header and global channels).
    pub(super) fn read_global(
        br: &mut BitReader<'_>,
        hdr: &CodestreamHeader,
        fh: &FrameHeader,
        num_color: usize,
        compressed_bytes: u64,
        budget: &'a ResourceBudget,
    ) -> ImgResult<Self> {
        let w = hdr.width as usize;
        let h = hdr.height as usize;
        let mut channels = Vec::with_capacity(num_color + hdr.extra_channels.len());
        for _ in 0..num_color {
            channels.push(Channel::meta(w, h, 0, 0));
        }
        for ec in &hdr.extra_channels {
            let ds = ec.dim_shift;
            let ew = w.div_ceil(1usize << ds);
            let eh = h.div_ceil(1usize << ds);
            channels.push(Channel::meta(ew, eh, ds as i32, ds as i32));
        }

        let mut acct = ModularBudget {
            budget,
            compressed_bytes,
            base_live_bytes: 0,
            total_alloc_bytes: 0,
            palette_bytes: 0,
        };
        acct.check_live(channel_bytes(&channels)?)?;

        let global_tree = if br.read_bool()? {
            Some(MaTree::read(br, budget)?)
        } else {
            None
        };

        let mut lf_idx = Vec::new();
        let mut pass_idx: Vec<Vec<usize>> = vec![Vec::new(); fh.num_passes];
        if channels.is_empty() {
            return Ok(Self {
                channels,
                global_tree,
                global_wp: WpParams::default(),
                global_transforms: Vec::new(),
                lf_idx,
                pass_idx,
                bit_depth: hdr.bits_per_sample,
                acct,
            });
        }

        let mut nb_meta = 0usize;
        let (use_global, global_wp, global_transforms, frame_live_bytes) =
            read_modular_header(br, &mut channels, &mut nb_meta, &mut acct)?;

        // Partition transformed channels into Global / LFGroup / PassGroup (ISO/IEC 18181-1 §F.4).
        let gdim = fh.group_dim as usize;
        let mut global_idx = Vec::new();
        let mut still_global = true;
        for (i, ch) in channels.iter().enumerate() {
            if i < nb_meta || (still_global && ch.w <= gdim && ch.h <= gdim) {
                global_idx.push(i);
            } else if ch.hshift >= 3 && ch.vshift >= 3 {
                still_global = false;
                lf_idx.push(i);
            } else {
                still_global = false;
                let min_s = ch.hshift.min(ch.vshift).max(0) as u32;
                let mut placed = false;
                for (p, pidx) in pass_idx.iter_mut().enumerate().take(fh.num_passes) {
                    if min_s >= fh.min_shift[p] && min_s <= fh.max_shift[p] {
                        pidx.push(i);
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    pass_idx[fh.num_passes - 1].push(i);
                }
            }
        }

        // Allocate all transformed channels (already checked per-step in
        // `read_modular_header`) and record them as live during group substreams.
        for ch in &mut channels {
            ch.alloc(budget)?;
        }
        acct.base_live_bytes = frame_live_bytes;

        let global_has_px = global_idx
            .iter()
            .any(|&i| channels[i].w > 0 && channels[i].h > 0);
        if global_has_px {
            let local_tree;
            let tree = if use_global {
                global_tree.as_ref().ok_or_else(|| {
                    ImgError::malformed(
                        "JXL GlobalModular requests missing global MA tree",
                        Some(br.byte_offset() as u64),
                    )
                })?
            } else {
                local_tree = MaTree::read(br, budget)?;
                &local_tree
            };
            let ctx = StreamCtx {
                stream_id: 0,
                wp: global_wp,
                tree,
                budget,
            };
            decode_modular_channels(br, &mut channels, &global_idx, &ctx)?;
        }

        Ok(Self {
            channels,
            global_tree,
            global_wp,
            global_transforms,
            lf_idx,
            pass_idx,
            bit_depth: hdr.bits_per_sample,
            acct,
        })
    }

    /// Decode an auxiliary Modular substream (e.g. VarDCT LF coeffs, `HfMetadata`,
    /// or raw quant matrix) using this frame's global MA tree and budget tracker.
    pub(super) fn decode_aux_substream(
        &mut self,
        br: &mut BitReader<'_>,
        stream_id: i32,
        subs: Vec<Channel>,
    ) -> ImgResult<Vec<Channel>> {
        let mut expected = Vec::with_capacity(subs.len());
        for ch in &subs {
            expected.push(
                ch.w.checked_mul(ch.h)
                    .ok_or_else(|| ImgError::overflow("jxl_aux_substream", None, None))?,
            );
        }
        let out = decode_substream(
            br,
            stream_id,
            subs,
            self.global_tree.as_ref(),
            self.bit_depth,
            &mut self.acct,
        )?;
        if out.len() != expected.len()
            || out
                .iter()
                .zip(&expected)
                .any(|(ch, &exp)| ch.data.len() != exp)
        {
            return Err(ImgError::malformed(
                "JXL auxiliary Modular substream channel shape mismatch",
                Some(br.byte_offset() as u64),
            ));
        }
        Ok(out)
    }

    pub(super) fn has_lf_channels(&self) -> bool {
        !self.lf_idx.is_empty()
    }

    pub(super) fn has_pass_channels(&self, pass: usize) -> bool {
        !self.pass_idx[pass].is_empty()
    }

    pub(super) fn decode_lf_group(
        &mut self,
        br: &mut BitReader<'_>,
        fh: &FrameHeader,
        lg: usize,
    ) -> ImgResult<()> {
        if self.lf_idx.is_empty() {
            return Ok(());
        }
        let gx = (lg as u32) % fh.num_lf_groups_x;
        let gy = (lg as u32) / fh.num_lf_groups_x;
        let mut rects = Vec::with_capacity(self.lf_idx.len());
        let mut subs = Vec::with_capacity(self.lf_idx.len());
        for &ci in &self.lf_idx {
            let r = group_rect(&self.channels[ci], gx, gy, fh.lf_group_dim);
            rects.push((ci, r.0, r.1));
            subs.push(Channel::meta(
                r.2,
                r.3,
                self.channels[ci].hshift,
                self.channels[ci].vshift,
            ));
        }
        let stream_id = (1 + fh.num_lf_groups + lg) as i32;
        let decoded = self.decode_aux_substream(br, stream_id, subs)?;
        for ((ci, x0, y0), sub) in rects.into_iter().zip(decoded.iter()) {
            blit_subchannel(&mut self.channels[ci], sub, x0, y0);
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(super) fn has_pass_groups(&self) -> bool {
        self.pass_idx.iter().any(|p| !p.is_empty())
    }

    pub(super) fn decode_pass_group(
        &mut self,
        br: &mut BitReader<'_>,
        fh: &FrameHeader,
        pass: usize,
        g: usize,
    ) -> ImgResult<()> {
        let pidx = &self.pass_idx[pass];
        if pidx.is_empty() {
            return Ok(());
        }
        let gx = (g as u32) % fh.num_groups_x;
        let gy = (g as u32) / fh.num_groups_x;
        let mut rects = Vec::with_capacity(pidx.len());
        let mut subs = Vec::with_capacity(pidx.len());
        for &ci in pidx {
            let r = group_rect(&self.channels[ci], gx, gy, fh.group_dim);
            rects.push((ci, r.0, r.1));
            subs.push(Channel::meta(
                r.2,
                r.3,
                self.channels[ci].hshift,
                self.channels[ci].vshift,
            ));
        }
        let stream_id = (1 + 3 * fh.num_lf_groups + 17 + pass * fh.num_groups + g) as i32;
        let decoded = self.decode_aux_substream(br, stream_id, subs)?;
        for ((ci, x0, y0), sub) in rects.into_iter().zip(decoded.iter()) {
            blit_subchannel(&mut self.channels[ci], sub, x0, y0);
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> ImgResult<Vec<Channel>> {
        let budget = self.acct.budget;
        for tr in self.global_transforms.iter().rev() {
            apply_inverse_transform(
                tr,
                &mut self.channels,
                self.global_wp,
                self.bit_depth,
                budget,
            )?;
        }
        Ok(self.channels)
    }
}

/// Decode a complete Modular frame from its TOC-ordered sections, returning the
/// reconstructed color + extra channels and `LfChannelDequantization` (for XYB).
pub(super) fn decode_modular_frame(
    hdr: &CodestreamHeader,
    fh: &FrameHeader,
    sections: &[&[u8]],
    compressed_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<Channel>, [f32; 3])> {
    let num_color = if !hdr.xyb_encoded && hdr.is_gray {
        1usize
    } else {
        3usize
    };
    let single_section = fh.num_groups == 1 && fh.num_passes == 1;
    let mut single_br = BitReader::new(sections[0]);

    // 1. LFGlobal
    let lf_dequant = read_lf_dequant(&mut single_br)?;
    let mut state = ModularFrameState::read_global(
        &mut single_br,
        hdr,
        fh,
        num_color,
        compressed_bytes,
        budget,
    )?;

    // 2. LFGroups
    if state.has_lf_channels() {
        for lg in 0..fh.num_lf_groups {
            if single_section {
                state.decode_lf_group(&mut single_br, fh, lg)?;
            } else {
                let mut br = BitReader::new(sections[1 + lg]);
                state.decode_lf_group(&mut br, fh, lg)?;
            }
        }
    }

    // 3. PassGroups (HFGlobal is empty for Modular frames).
    let pass_base_sec = 1 + fh.num_lf_groups + 1;
    for p in 0..fh.num_passes {
        if !state.has_pass_channels(p) {
            continue;
        }
        for g in 0..fh.num_groups {
            if single_section {
                state.decode_pass_group(&mut single_br, fh, p, g)?;
            } else {
                let mut br = BitReader::new(sections[pass_base_sec + p * fh.num_groups + g]);
                state.decode_pass_group(&mut br, fh, p, g)?;
            }
        }
    }

    // 4. Inverse global transforms in reverse order.
    Ok((state.finish()?, lf_dequant))
}

// Appended at EOF so `wasm32` line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
impl ModularFrameState<'_> {
    /// Decode an auxiliary Modular substream against an immutable `&self` and a
    /// caller-capped `worker_budget`, returning `(channels, delta_total, delta_palette)`
    /// for deterministic merging via [`Self::merge_aux_budget`].
    pub(super) fn decode_aux_substream_shared(
        &self,
        br: &mut BitReader<'_>,
        stream_id: i32,
        subs: Vec<Channel>,
        worker_budget: &ResourceBudget,
    ) -> ImgResult<(Vec<Channel>, u64, u64)> {
        let mut expected = Vec::with_capacity(subs.len());
        for ch in &subs {
            expected.push(
                ch.w.checked_mul(ch.h)
                    .ok_or_else(|| ImgError::overflow("jxl_aux_substream", None, None))?,
            );
        }
        let init_total = self.acct.total_alloc_bytes;
        let init_pal = self.acct.palette_bytes;
        let mut local_acct = ModularBudget {
            budget: worker_budget,
            compressed_bytes: self.acct.compressed_bytes,
            base_live_bytes: 0,
            total_alloc_bytes: init_total,
            palette_bytes: init_pal,
        };
        let out = decode_substream(
            br,
            stream_id,
            subs,
            self.global_tree.as_ref(),
            self.bit_depth,
            &mut local_acct,
        )?;
        if out.len() != expected.len()
            || out
                .iter()
                .zip(&expected)
                .any(|(ch, &exp)| ch.data.len() != exp)
        {
            return Err(ImgError::malformed(
                "JXL auxiliary Modular substream channel shape mismatch",
                Some(br.byte_offset() as u64),
            ));
        }
        Ok((
            out,
            local_acct.total_alloc_bytes - init_total,
            local_acct.palette_bytes - init_pal,
        ))
    }

    /// Merge cumulative `(delta_total, delta_palette)` from a parallel
    /// [`Self::decode_aux_substream_shared`] call back into the frame budget tracker.
    pub(super) fn merge_aux_budget(
        &mut self,
        delta_total: u64,
        delta_palette: u64,
    ) -> ImgResult<()> {
        self.acct.charge_total(delta_total)?;
        self.acct.charge_palette(delta_palette)
    }

    /// Current base live bytes tracked by the frame's Modular budget.
    #[inline]
    pub(super) fn base_live_bytes(&self) -> u64 {
        self.acct.base_live_bytes
    }

    /// Current cumulative allocated bytes tracked by the frame's Modular budget.
    #[inline]
    pub(super) fn total_alloc_bytes(&self) -> u64 {
        self.acct.total_alloc_bytes
    }
}
