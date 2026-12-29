//! Strict clean-room ISO/IEC 18181-1 Annex G & Annex J VarDCT frame decoder,
//! restoration filters (Gaborish & EPF), and XYB → target color conversion.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use libimg_core::{ImgError, ImgResult, Primaries, ResourceBudget, TransferFn};

use super::bits::{BitReader, ceil_log2, try_alloc_cap, try_alloc_filled, unpack_signed};
use super::entropy::{EntropyCode, read_cluster_map, read_permutation_with_reader};
use super::header::{
    CodestreamHeader, FLAG_SKIP_ADAPTIVE_LF_SMOOTHING, FrameHeader, OpsinInverseMatrix,
    RestorationFilter, read_lf_dequant,
};
use super::modular::{Channel, ModularFrameState};
use super::vardct_transform::{
    ACS_TABLE, DctTables, DequantCache, NUM_ACS, NUM_ORDERS, NUM_QUANT_KINDS, ORDER_DIMS,
    compute_natural_order, idct_8x8_f32,
};

const NONZERO_BUCKETS: usize = 37;
const ZERO_DENSITY_CTXS: usize = 458;
const CTXS_PER_BLOCK_CTX: usize = NONZERO_BUCKETS + ZERO_DENSITY_CTXS; // 495
const MAX_BLOCK_CTXS: usize = 16;
const MAX_BLOCK_CTX_MAP: usize = 1 << 16;
const GROUP_BLOCKS: usize = 32; // 256 / 8
const LF_GROUP_BLOCKS: usize = 256; // 2048 / 8
const BLOCK_COVERED: u8 = 254;
const BLOCK_EMPTY: u8 = 255;

/// ISO/IEC 18181-1 §G.1.2 default 39-entry `HfBlockCtx` map (`[Y, X, B] × 13 orders`).
const DEFAULT_BLOCK_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, // Y
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // X
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, // B
];

/// ISO/IEC 18181-1 §G.2.1 `zero_density_ctx` offsets for the 8 `nzeros_left` buckets.
const ZD_OFFSETS: [usize; 8] = [0, 62, 124, 186, 246, 304, 360, 412];

/// ISO/IEC 18181-1 §G.1.2 `HfBlockCtx`.
struct HfBlockCtx {
    lf_thresholds: [Vec<i32>; 3],
    qf_thresholds: Vec<u32>,
    num_lf_ctxs: usize,
    block_ctx_map: Vec<u8>,
    num_block_ctx: usize,
}

impl HfBlockCtx {
    fn read(br: &mut BitReader<'_>, budget: &ResourceBudget) -> ImgResult<Self> {
        if br.read_bool()? {
            return Ok(Self {
                lf_thresholds: [Vec::new(), Vec::new(), Vec::new()],
                qf_thresholds: Vec::new(),
                num_lf_ctxs: 1,
                block_ctx_map: DEFAULT_BLOCK_CTX_MAP.to_vec(),
                num_block_ctx: 15,
            });
        }
        let mut lf_thresholds = [Vec::new(), Vec::new(), Vec::new()];
        let mut num_lf_ctxs = 1usize;
        let lf_dist = [(0, 4), (16, 8), (272, 16), (65_808, 32)];
        for thr in &mut lf_thresholds {
            let n = br.read_bits(4)? as usize;
            thr.reserve(n);
            for _ in 0..n {
                thr.push(unpack_signed(br.read_u32(lf_dist)?));
            }
            num_lf_ctxs = num_lf_ctxs.saturating_mul(n + 1);
        }
        let n_qf = br.read_bits(4)? as usize;
        let mut qf_thresholds = Vec::with_capacity(n_qf);
        let qf_dist = [(1, 2), (5, 3), (13, 5), (45, 8)];
        for _ in 0..n_qf {
            qf_thresholds.push(br.read_u32(qf_dist)?);
        }
        let bsize = (3 * NUM_ORDERS)
            .checked_mul(n_qf + 1)
            .and_then(|v| v.checked_mul(num_lf_ctxs))
            .ok_or_else(|| ImgError::overflow("jxl_hf_block_ctx", None, None))?;
        if bsize > MAX_BLOCK_CTX_MAP {
            return Err(ImgError::malformed(
                "JXL HfBlockCtx map exceeds 65536 entries",
                Some(br.byte_offset() as u64),
            ));
        }
        let block_ctx_map = read_cluster_map(br, bsize, budget, 0)?;
        let num_block_ctx = block_ctx_map
            .iter()
            .copied()
            .max()
            .map_or(1, |m| usize::from(m) + 1);
        if num_block_ctx > MAX_BLOCK_CTXS {
            return Err(ImgError::malformed(
                format!("JXL num_block_ctx {num_block_ctx} > {MAX_BLOCK_CTXS}"),
                Some(br.byte_offset() as u64),
            ));
        }
        Ok(Self {
            lf_thresholds,
            qf_thresholds,
            num_lf_ctxs,
            block_ctx_map,
            num_block_ctx,
        })
    }

    #[inline]
    fn lf_idx(&self, lf_q: [i32; 3]) -> usize {
        if self.num_lf_ctxs == 1 {
            return 0;
        }
        let mut idx = 0usize;
        for (c, thr) in self.lf_thresholds.iter().enumerate() {
            let mut k = 0usize;
            for &t in thr {
                if lf_q[c] > t {
                    k += 1;
                }
            }
            idx = idx * (thr.len() + 1) + k;
        }
        idx
    }

    #[inline]
    fn context(&self, c_idx: usize, order_id: usize, raw_quant: u32, lf_idx: usize) -> usize {
        let mut qf_idx = 0usize;
        for &t in &self.qf_thresholds {
            if raw_quant > t {
                qf_idx += 1;
            }
        }
        let idx = ((c_idx * NUM_ORDERS + order_id) * (self.qf_thresholds.len() + 1) + qf_idx)
            * self.num_lf_ctxs
            + lf_idx;
        usize::from(self.block_ctx_map[idx])
    }
}

/// ISO/IEC 18181-1 §G.1.2 `LfChannelCorrelation`.
#[derive(Clone, Copy)]
struct LfChannelCorrelation {
    inv_color_factor: f32,
    base_x: f32,
    base_b: f32,
    ytox_lf: f32,
    ytob_lf: f32,
}

impl LfChannelCorrelation {
    fn read(br: &mut BitReader<'_>) -> ImgResult<Self> {
        if br.read_bool()? {
            return Ok(Self {
                inv_color_factor: 1.0 / 84.0,
                base_x: 0.0,
                base_b: 1.0,
                ytox_lf: 0.0,
                ytob_lf: 1.0,
            });
        }
        let cf = br.read_u32([(84, 0), (256, 0), (2, 8), (258, 16)])?;
        let base_x = br.read_f16()?;
        let base_b = br.read_f16()?;
        let xf = br.read_bits(8)? as i32 - 128;
        let bf = br.read_bits(8)? as i32 - 128;
        let inv_cf = 1.0 / (cf as f32);
        Ok(Self {
            inv_color_factor: inv_cf,
            base_x,
            base_b,
            ytox_lf: base_x + (xf as f32) * inv_cf,
            ytob_lf: base_b + (bf as f32) * inv_cf,
        })
    }

    #[inline]
    fn ytox(&self, v: i32) -> f32 {
        self.base_x + (v as f32) * self.inv_color_factor
    }

    #[inline]
    fn ytob(&self, v: i32) -> f32 {
        self.base_b + (v as f32) * self.inv_color_factor
    }
}

/// Frame-wide LF planes and `HfMetadata` maps (all `ResourceBudget`-guarded).
struct VarDctMeta {
    bw: usize,
    bh: usize,
    tw: usize,
    lf: [Vec<f32>; 3],
    lf_idx: Vec<u16>,
    acs: Vec<u8>,
    raw_quant: Vec<u32>,
    sharpness: Vec<u8>,
    ytox: Vec<i32>,
    ytob: Vec<i32>,
}

impl VarDctMeta {
    fn alloc(bw: usize, bh: usize, need_lf_idx: bool, budget: &ResourceBudget) -> ImgResult<Self> {
        let nb = bw
            .checked_mul(bh)
            .ok_or_else(|| ImgError::overflow("jxl_vardct_blocks", None, None))?;
        let tw = bw.div_ceil(8);
        let th = bh.div_ceil(8);
        let nt = tw
            .checked_mul(th)
            .ok_or_else(|| ImgError::overflow("jxl_vardct_tiles", None, None))?;
        let lf_idx_len = if need_lf_idx { nb } else { 0 };
        Ok(Self {
            bw,
            bh,
            tw,
            lf: [
                try_alloc_filled(nb, 0.0f32, budget)?,
                try_alloc_filled(nb, 0.0f32, budget)?,
                try_alloc_filled(nb, 0.0f32, budget)?,
            ],
            lf_idx: try_alloc_filled(lf_idx_len, 0u16, budget)?,
            acs: try_alloc_filled(nb, BLOCK_EMPTY, budget)?,
            raw_quant: try_alloc_filled(nb, 1u32, budget)?,
            sharpness: try_alloc_filled(nb, 0u8, budget)?,
            ytox: try_alloc_filled(nt, 0i32, budget)?,
            ytob: try_alloc_filled(nt, 0i32, budget)?,
        })
    }
}

struct LfGlobalParams {
    inv_global_scale: f32,
    lf_factor: [f32; 3],
    hbc: HfBlockCtx,
    corr: LfChannelCorrelation,
}

fn apply_lf_coeffs(
    lf_ch: &[Channel],
    extra_prec: u32,
    rect: (usize, usize, usize, usize),
    byte_off: u64,
    params: &LfGlobalParams,
    meta: &mut VarDctMeta,
) -> ImgResult<()> {
    let (bx0, by0, lg_bw, lg_bh) = rect;
    let prec_scale = 1.0 / ((1u32 << extra_prec) as f32);
    let fx = params.lf_factor[0] * prec_scale;
    let fy = params.lf_factor[1] * prec_scale;
    let fb = params.lf_factor[2] * prec_scale;
    if lf_ch.len() != 3 || lf_ch.iter().any(|c| c.data.len() != lg_bw * lg_bh) {
        return Err(ImgError::malformed(
            "JXL LfCoefficients channel shape mismatch",
            Some(byte_off),
        ));
    }
    let need_lf_idx = !meta.lf_idx.is_empty();
    for y in 0..lg_bh {
        let srow = y * lg_bw;
        let drow = (by0 + y) * meta.bw + bx0;
        for x in 0..lg_bw {
            let qy = lf_ch[0].data[srow + x];
            let qx = lf_ch[1].data[srow + x];
            let qb = lf_ch[2].data[srow + x];
            let dy = (qy as f32) * fy;
            meta.lf[1][drow + x] = dy;
            meta.lf[0][drow + x] = (qx as f32) * fx + params.corr.ytox_lf * dy;
            meta.lf[2][drow + x] = (qb as f32) * fb + params.corr.ytob_lf * dy;
            if need_lf_idx {
                let lq = [qx >> extra_prec, qy >> extra_prec, qb >> extra_prec];
                meta.lf_idx[drow + x] = params.hbc.lf_idx(lq) as u16;
            }
        }
    }
    Ok(())
}

fn read_hf_meta_nb_blocks(br: &mut BitReader<'_>, max_blocks: usize) -> ImgResult<usize> {
    let nb_bits = ceil_log2(max_blocks as u32);
    let nb_blocks = 1usize
        + if nb_bits > 0 {
            br.read_bits(nb_bits)? as usize
        } else {
            0
        };
    if nb_blocks > max_blocks {
        return Err(ImgError::malformed(
            "JXL HfMetadata nb_blocks exceeds LFGroup area",
            Some(br.byte_offset() as u64),
        ));
    }
    Ok(nb_blocks)
}

fn apply_hf_meta(
    hf_ch: &[Channel],
    nb_blocks: usize,
    rect: (usize, usize, usize, usize),
    byte_off: u64,
    meta: &mut VarDctMeta,
) -> ImgResult<()> {
    let (bx0, by0, lg_bw, lg_bh) = rect;
    let ltw = lg_bw.div_ceil(8);
    let lth = lg_bh.div_ceil(8);
    if hf_ch.len() != 4
        || hf_ch[0].data.len() != ltw * lth
        || hf_ch[1].data.len() != ltw * lth
        || hf_ch[2].data.len() != nb_blocks * 2
        || hf_ch[3].data.len() != lg_bw * lg_bh
    {
        return Err(ImgError::malformed(
            "JXL HfMetadata channel shape mismatch",
            Some(byte_off),
        ));
    }

    let tx0 = bx0 / 8;
    let ty0 = by0 / 8;
    for y in 0..lth {
        for x in 0..ltw {
            let si = y * ltw + x;
            let di = (ty0 + y) * meta.tw + tx0 + x;
            meta.ytox[di] = hf_ch[0].data[si];
            meta.ytob[di] = hf_ch[1].data[si];
        }
    }

    let acs_row = &hf_ch[2].data[..nb_blocks];
    let qf_row = &hf_ch[2].data[nb_blocks..2 * nb_blocks];
    let mut bi = 0usize;
    for y in 0..lg_bh {
        let gy = by0 + y;
        for x in 0..lg_bw {
            let gx = bx0 + x;
            if meta.acs[gy * meta.bw + gx] != BLOCK_EMPTY {
                continue;
            }
            if bi >= nb_blocks {
                return Err(ImgError::malformed(
                    "JXL HfMetadata has fewer blocks than required to cover LFGroup",
                    Some(byte_off),
                ));
            }
            let raw_acs = acs_row[bi];
            if raw_acs < 0 || raw_acs as usize >= NUM_ACS {
                return Err(ImgError::malformed(
                    format!("invalid JXL AcStrategy ID {raw_acs}"),
                    Some(byte_off),
                ));
            }
            let raw_qm1 = qf_row[bi];
            if raw_qm1 < 0 {
                return Err(ImgError::malformed(
                    "negative JXL raw_quant in HfMetadata",
                    Some(byte_off),
                ));
            }
            let rq = (raw_qm1 as u32).saturating_add(1);
            let info = ACS_TABLE[raw_acs as usize];
            let cx = usize::from(info.cx);
            let cy = usize::from(info.cy);
            if cx == 1 && cy == 1 {
                let idx = gy * meta.bw + gx;
                meta.acs[idx] = raw_acs as u8;
                meta.raw_quant[idx] = rq;
                bi += 1;
                continue;
            }
            // Must fit inside LFGroup and not cross a 32x32-block (256x256 px) group boundary.
            if x + cx > lg_bw
                || y + cy > lg_bh
                || (x & (GROUP_BLOCKS - 1)) + cx > GROUP_BLOCKS
                || (y & (GROUP_BLOCKS - 1)) + cy > GROUP_BLOCKS
            {
                return Err(ImgError::malformed(
                    "JXL VarDCT block crosses group or frame boundary",
                    Some(byte_off),
                ));
            }
            for dy in 0..cy {
                let row = (gy + dy) * meta.bw + gx;
                for dx in 0..cx {
                    if meta.acs[row + dx] != BLOCK_EMPTY {
                        return Err(ImgError::malformed(
                            "overlapping JXL VarDCT blocks",
                            Some(byte_off),
                        ));
                    }
                    meta.acs[row + dx] = if dy == 0 && dx == 0 {
                        raw_acs as u8
                    } else {
                        BLOCK_COVERED
                    };
                    meta.raw_quant[row + dx] = rq;
                }
            }
            bi += 1;
        }
    }
    if bi != nb_blocks {
        return Err(ImgError::malformed(
            "unused JXL HfMetadata block entries",
            Some(byte_off),
        ));
    }

    for y in 0..lg_bh {
        let srow = y * lg_bw;
        let drow = (by0 + y) * meta.bw + bx0;
        for x in 0..lg_bw {
            let s = hf_ch[3].data[srow + x];
            if !(0..=7).contains(&s) {
                return Err(ImgError::malformed(
                    "JXL EPF sharpness out of range 0..=7",
                    Some(byte_off),
                ));
            }
            meta.sharpness[drow + x] = s as u8;
        }
    }
    Ok(())
}

#[inline]
fn lf_group_rect(
    fh: &FrameHeader,
    lg: usize,
    bw: usize,
    bh: usize,
) -> (usize, usize, usize, usize) {
    let lgx = lg % (fh.num_lf_groups_x as usize);
    let lgy = lg / (fh.num_lf_groups_x as usize);
    let bx0 = lgx * LF_GROUP_BLOCKS;
    let by0 = lgy * LF_GROUP_BLOCKS;
    (
        bx0,
        by0,
        LF_GROUP_BLOCKS.min(bw - bx0),
        LF_GROUP_BLOCKS.min(bh - by0),
    )
}

fn decode_lf_group(
    br: &mut BitReader<'_>,
    fh: &FrameHeader,
    lg: usize,
    params: &LfGlobalParams,
    mod_state: &mut ModularFrameState<'_>,
    meta: &mut VarDctMeta,
) -> ImgResult<()> {
    let rect = lf_group_rect(fh, lg, meta.bw, meta.bh);
    let (_, _, lg_bw, lg_bh) = rect;

    // 1. LfCoefficients (3 channels in [Y, X, B] order).
    let extra_prec = br.read_bits(2)?;
    let lf_subs = vec![
        Channel::meta(lg_bw, lg_bh, 0, 0),
        Channel::meta(lg_bw, lg_bh, 0, 0),
        Channel::meta(lg_bw, lg_bh, 0, 0),
    ];
    let lf_ch = mod_state.decode_aux_substream(br, (1 + lg) as i32, lf_subs)?;
    apply_lf_coeffs(
        &lf_ch,
        extra_prec,
        rect,
        br.byte_offset() as u64,
        params,
        meta,
    )?;
    drop(lf_ch);

    // 2. ModularLfGroup (extra channels, if any).
    mod_state.decode_lf_group(br, fh, lg)?;

    // 3. HfMetadata: ytox, ytob, (acs, raw_quant - 1), epf_sharpness.
    let nb_blocks = read_hf_meta_nb_blocks(br, lg_bw * lg_bh)?;
    let ltw = lg_bw.div_ceil(8);
    let lth = lg_bh.div_ceil(8);
    let hf_subs = vec![
        Channel::meta(ltw, lth, 0, 0),
        Channel::meta(ltw, lth, 0, 0),
        Channel::meta(nb_blocks, 2, 0, 0),
        Channel::meta(lg_bw, lg_bh, 0, 0),
    ];
    let stream_id = (1 + 2 * fh.num_lf_groups + lg) as i32;
    let hf_ch = mod_state.decode_aux_substream(br, stream_id, hf_subs)?;
    apply_hf_meta(&hf_ch, nb_blocks, rect, br.byte_offset() as u64, meta)
}

/// ISO/IEC 18181-1 §G.1.5 adaptive LF smoothing (3×3 edge-preserving filter).
fn adaptive_lf_smoothing(
    lf: &mut [Vec<f32>; 3],
    bw: usize,
    bh: usize,
    lf_factor: [f32; 3],
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if bw <= 2 || bh <= 2 {
        return Ok(());
    }
    const W_ADJ: f32 = 0.203_451_4;
    const W_DIAG: f32 = 0.033_482_92;
    const W_CTR: f32 = 0.052_262_735;
    let inv_gap = [
        if lf_factor[0] > 0.0 {
            2.0 / lf_factor[0]
        } else {
            0.0
        },
        if lf_factor[1] > 0.0 {
            2.0 / lf_factor[1]
        } else {
            0.0
        },
        if lf_factor[2] > 0.0 {
            2.0 / lf_factor[2]
        } else {
            0.0
        },
    ];
    let nb = bw * bh;
    let mut out = [
        try_alloc_filled(nb, 0.0f32, budget)?,
        try_alloc_filled(nb, 0.0f32, budget)?,
        try_alloc_filled(nb, 0.0f32, budget)?,
    ];
    for c in 0..3 {
        out[c].copy_from_slice(&lf[c]);
    }
    for y in 1..bh - 1 {
        let r0 = (y - 1) * bw;
        let r1 = y * bw;
        let r2 = (y + 1) * bw;
        for x in 1..bw - 1 {
            let mut gap = [0.0f32; 3];
            let mut max_g = 0.5f32;
            for c in 0..3 {
                let p = &lf[c];
                let mc = p[r1 + x];
                let adj = p[r0 + x] + p[r2 + x] + p[r1 + x - 1] + p[r1 + x + 1];
                let diag = p[r0 + x - 1] + p[r0 + x + 1] + p[r2 + x - 1] + p[r2 + x + 1];
                let w = mc * W_CTR + adj * W_ADJ + diag * W_DIAG;
                let d = w - mc;
                gap[c] = d;
                let g = d.abs() * inv_gap[c];
                if g > max_g {
                    max_g = g;
                }
            }
            let factor = (3.0 - 2.0 * max_g).clamp(0.0, 1.0);
            if factor > 0.0 {
                for c in 0..3 {
                    out[c][r1 + x] = lf[c][r1 + x] + factor * gap[c];
                }
            }
        }
    }
    *lf = out;
    Ok(())
}

struct HfPass {
    /// Custom per-`(order_id, channel)` coefficient orders (`None` => natural order).
    orders: [Option<[Vec<u32>; 3]>; NUM_ORDERS],
    histograms: EntropyCode,
}

struct HfGlobal {
    num_hf_presets: usize,
    nat_orders: [Option<Vec<u32>>; NUM_ORDERS],
    passes: Vec<HfPass>,
}

#[inline]
fn charge_live(live: &mut u64, add: u64, budget: &ResourceBudget) -> ImgResult<()> {
    let next = live
        .checked_add(add)
        .ok_or_else(|| ImgError::overflow("jxl_vardct_live_bytes", None, None))?;
    budget.check_alloc_bytes(next)?;
    *live = next;
    Ok(())
}

impl HfGlobal {
    fn read(
        br: &mut BitReader<'_>,
        fh: &FrameHeader,
        num_block_ctx: usize,
        live_bytes: &mut u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        // DequantMatrices (ISO/IEC 18181-1 §G.1.3).
        if !br.read_bool()? {
            return Err(ImgError::unsupported(
                "custom non-default JXL VarDCT DequantMatrices are not supported",
                Some(br.byte_offset() as u64),
            ));
        }
        let preset_bits = ceil_log2(fh.num_groups as u32);
        let num_hf_presets = 1usize
            + if preset_bits > 0 {
                br.read_bits(preset_bits)? as usize
            } else {
                0
            };
        if num_hf_presets > fh.num_groups {
            return Err(ImgError::malformed(
                "JXL num_hf_presets exceeds num_groups",
                Some(br.byte_offset() as u64),
            ));
        }
        let num_hist_ctxs = num_hf_presets
            .checked_mul(CTXS_PER_BLOCK_CTX * num_block_ctx)
            .ok_or_else(|| ImgError::overflow("jxl_hf_hist_ctxs", None, None))?;
        budget.check_alloc_bytes(num_hist_ctxs as u64)?;

        let mut nat_orders: [Option<Vec<u32>>; NUM_ORDERS] = core::array::from_fn(|_| None);
        let mut passes = Vec::with_capacity(fh.num_passes);
        for _ in 0..fh.num_passes {
            let used_orders = br.read_u32([(0x5F, 0), (0x13, 0), (0, 0), (0, 13)])?;
            let mut orders: [Option<[Vec<u32>; 3]>; NUM_ORDERS] = core::array::from_fn(|_| None);
            if used_orders != 0 {
                // Pre-charge all retained natural + custom order tables for this pass
                // before decoding any permutation (prevents cumulative budget bypass).
                let mut pass_order_bytes = 0u64;
                let mut max_perm_bytes = 0u64;
                for (o, nat_slot) in nat_orders.iter().enumerate() {
                    if (used_orders >> o) & 1 == 0 {
                        continue;
                    }
                    let (cx, cy) = ORDER_DIMS[o];
                    let size = (64 * cx * cy) as u64;
                    if nat_slot.is_none() {
                        pass_order_bytes = pass_order_bytes.saturating_add(size * 4);
                    }
                    pass_order_bytes = pass_order_bytes.saturating_add(3 * size * 4);
                    // `read_permutation_with_reader` + `decode_lehmer` briefly hold
                    // `lehmer` (`size`), `bit` (`size + 1`), and `perm` (`size`).
                    let perm_bytes =
                        (3 * size + 1).saturating_mul(core::mem::size_of::<usize>() as u64);
                    max_perm_bytes = max_perm_bytes.max(perm_bytes);
                }
                charge_live(live_bytes, pass_order_bytes, budget)?;
                let transient = live_bytes
                    .checked_add(max_perm_bytes)
                    .ok_or_else(|| ImgError::overflow("jxl_vardct_live_bytes", None, None))?;
                budget.check_alloc_bytes(transient)?;

                let code = EntropyCode::read(br, 8, budget)?;
                let mut reader = code.reader(br, 0, budget)?;
                for o in 0..NUM_ORDERS {
                    if (used_orders >> o) & 1 == 0 {
                        continue;
                    }
                    let (cx, cy) = ORDER_DIMS[o];
                    let skip = cx * cy;
                    let size = 64 * skip;
                    let nat = match nat_orders[o] {
                        Some(ref v) => v,
                        None => nat_orders[o].insert(compute_natural_order(o, budget)?),
                    };
                    let mut ch_ord = [Vec::new(), Vec::new(), Vec::new()];
                    // ISO/IEC 18181-1 §G.1.3: channel order is [X=0, Y=1, B=2].
                    for slot in &mut ch_ord {
                        let perm =
                            read_permutation_with_reader(br, &mut reader, size, skip, budget)?;
                        let mut mapped = try_alloc_filled(size, 0u32, budget)?;
                        for (i, &p) in perm.iter().enumerate() {
                            mapped[i] = nat[p];
                        }
                        *slot = mapped;
                    }
                    orders[o] = Some(ch_ord);
                }
                reader.check_final_state(br)?;
            }
            charge_live(live_bytes, num_hist_ctxs as u64, budget)?;
            let histograms = EntropyCode::read(br, num_hist_ctxs, budget)?;
            let extra_hist = histograms.heap_bytes().saturating_sub(num_hist_ctxs as u64);
            charge_live(live_bytes, extra_hist, budget)?;
            passes.push(HfPass { orders, histograms });
        }
        Ok(Self {
            num_hf_presets,
            nat_orders,
            passes,
        })
    }

    fn ensure_nat_order(
        &mut self,
        o: usize,
        live_bytes: &mut u64,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        if self.nat_orders[o].is_none() {
            let (cx, cy) = ORDER_DIMS[o];
            charge_live(live_bytes, (64 * cx * cy * 4) as u64, budget)?;
            self.nat_orders[o] = Some(compute_natural_order(o, budget)?);
        }
        Ok(())
    }

    #[inline]
    fn order(&self, pass: usize, o: usize, c: usize) -> ImgResult<&[u32]> {
        if let Some(ref custom) = self.passes[pass].orders[o] {
            Ok(&custom[c])
        } else {
            self.nat_orders[o]
                .as_deref()
                .ok_or_else(|| ImgError::malformed("missing JXL natural coeff order", None))
        }
    }
}

#[inline]
fn nonzero_bucket(pred: usize) -> usize {
    if pred < 8 {
        pred
    } else {
        (4 + (pred >> 1)).min(NONZERO_BUCKETS - 1)
    }
}

const ZD_NZ_OFF: [u16; 64] = {
    let mut t = [0u16; 64];
    let mut i = 0;
    while i < 64 {
        let nb = match i {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            8..=11 => 4,
            12..=19 => 5,
            20..=31 => 6,
            _ => 7,
        };
        t[i] = ZD_OFFSETS[nb] as u16;
        i += 1;
    }
    t
};

const ZD_KC2: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let k_s = if i == 0 { 1 } else { i };
        let kc = if k_s < 16 {
            k_s - 1
        } else if k_s < 32 {
            7 + (k_s >> 1)
        } else {
            15 + (k_s >> 2)
        };
        t[i] = (2 * kc) as u8;
        i += 1;
    }
    t
};

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn zero_density_ctx(nzeros_left: usize, k: usize, log2_nb: u8, prev: usize) -> usize {
    let nz_s = ((nzeros_left - 1) >> log2_nb).min(63);
    let k_s = (k >> log2_nb).min(63);
    (usize::from(ZD_NZ_OFF[nz_s]) + usize::from(ZD_KC2[k_s]) + prev).min(ZERO_DENSITY_CTXS - 1)
}

/// Precomputed ISO/IEC 18181-1 §G.2.2 quantization-bias table for `q in -16..=16`
/// (avoids an `f32` division on the vast majority of non-zero HF coefficients).
struct QuantBiasLut {
    table: [[f32; 33]; 3],
    numerator: f32,
}

impl QuantBiasLut {
    fn new(opsin: &OpsinInverseMatrix) -> Self {
        let mut table = [[0.0f32; 33]; 3];
        for (c, row) in table.iter_mut().enumerate() {
            for (idx, slot) in row.iter_mut().enumerate() {
                let q = idx as i32 - 16;
                *slot = adjust_quant_bias(opsin, c, q);
            }
        }
        Self {
            table,
            numerator: opsin.quant_bias_numerator,
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn adjust(&self, c: usize, q: i32) -> f32 {
        let idx = q.wrapping_add(16) as u32;
        if idx <= 32 {
            self.table[c][idx as usize]
        } else {
            let qf = q as f32;
            qf - self.numerator / qf
        }
    }
}

/// ISO/IEC 18181-1 §G.2.2 quantization-bias adjustment (also applies using the
/// default `OpsinInverseMatrix` biases on non-XYB VarDCT frames).
#[inline]
fn adjust_quant_bias(opsin: &OpsinInverseMatrix, c: usize, q: i32) -> f32 {
    match q {
        0 => 0.0,
        1 => opsin.quant_biases[c],
        -1 => -opsin.quant_biases[c],
        _ => {
            let qf = q as f32;
            qf - opsin.quant_bias_numerator / qf
        }
    }
}

#[derive(Clone, Copy)]
struct GroupBlock {
    bx_l: u8,
    by_l: u8,
    acs_id: u8,
    raw_quant: u32,
    coeff_off: usize,
}

fn collect_group_blocks(
    meta: &VarDctMeta,
    gx0: usize,
    gy0: usize,
    gbw: usize,
    gbh: usize,
    out: &mut Vec<GroupBlock>,
) -> usize {
    out.clear();
    let mut off = 0usize;
    for by_l in 0..gbh {
        let row = (gy0 + by_l) * meta.bw + gx0;
        for bx_l in 0..gbw {
            let a = meta.acs[row + bx_l];
            if a < NUM_ACS as u8 {
                let info = ACS_TABLE[a as usize];
                out.push(GroupBlock {
                    bx_l: bx_l as u8,
                    by_l: by_l as u8,
                    acs_id: a,
                    raw_quant: meta.raw_quant[row + bx_l],
                    coeff_off: off,
                });
                off += 64 * usize::from(info.cx) * usize::from(info.cy);
            }
        }
    }
    off
}

struct GroupDecodeCtx<'a> {
    hdr: &'a CodestreamHeader,
    params: &'a LfGlobalParams,
    meta: &'a VarDctMeta,
    dct: &'a DctTables,
    bias: &'a QuantBiasLut,
    budget: &'a ResourceBudget,
    w: usize,
    h: usize,
    simd: bool,
}

/// Mutable view into either the full-frame XYB planes or one group's local tile buffer.
struct PlaneTarget<'a> {
    planes: [&'a mut [f32]; 3],
    stride: usize,
    origin_x: usize,
    origin_y: usize,
}

#[inline]
fn apply_cfl(dy: &[f32], dx: &mut [f32], db: &mut [f32], ytox: f32, ytob: f32, simd: bool) {
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::jxl_cfl_add_f32(dy, dx, db, ytox, ytob);
        return;
    }
    let _ = simd;
    let n = dy.len().min(dx.len()).min(db.len());
    if !ytox.is_finite() || !ytob.is_finite() {
        for i in 0..n {
            let yv = dy[i];
            if yv != 0.0 {
                if ytox != 0.0 {
                    dx[i] += ytox * yv;
                }
                if ytob != 0.0 {
                    db[i] += ytob * yv;
                }
            }
        }
        return;
    }
    match (ytox != 0.0, ytob != 0.0) {
        (false, false) => {}
        (true, false) => {
            for (x, &y) in dx[..n].iter_mut().zip(&dy[..n]) {
                *x += ytox * y;
            }
        }
        (false, true) => {
            for (b, &y) in db[..n].iter_mut().zip(&dy[..n]) {
                *b += ytob * y;
            }
        }
        (true, true) => {
            for ((x, b), &y) in dx[..n].iter_mut().zip(&mut db[..n]).zip(&dy[..n]) {
                *x += ytox * y;
                *b += ytob * y;
            }
        }
    }
}

#[inline]
fn write_sanitized_row(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = sanitize_f32(s);
    }
}

fn reconstruct_block(
    ctx: &GroupDecodeCtx<'_>,
    blk: GroupBlock,
    origin: (usize, usize),
    has_nz: [bool; 3],
    deq: &mut [Vec<f32>; 3],
    lf_tmp: &mut [f32; 1024],
    target: &mut PlaneTarget<'_>,
) {
    let info = ACS_TABLE[blk.acs_id as usize];
    let bx = origin.0 + usize::from(blk.bx_l);
    let by = origin.1 + usize::from(blk.by_l);
    let cx = usize::from(info.cx);
    let cy = usize::from(info.cy);
    let px0 = bx * 8;
    let py0 = by * 8;
    let pw = (cx * 8).min(ctx.w.saturating_sub(px0));
    let ph = (cy * 8).min(ctx.h.saturating_sub(py0));
    if pw == 0 || ph == 0 {
        return;
    }
    let dx0 = px0 - target.origin_x;
    let dy0 = py0 - target.origin_y;
    let stride = target.stride;
    let n = 64 * cx * cy;
    let ti = (by >> 3) * ctx.meta.tw + (bx >> 3);
    let ytox = ctx.params.corr.ytox(ctx.meta.ytox[ti]);
    let ytob = ctx.params.corr.ytob(ctx.meta.ytob[ti]);

    // Apply HF chroma-from-luma (Y -> X, B) only when Y has non-zero HF; LF is overwritten below.
    if has_nz[1] {
        let [ref mut dx, ref mut dy, ref mut db] = *deq;
        apply_cfl(&dy[..n], &mut dx[..n], &mut db[..n], ytox, ytob, ctx.simd);
    }
    let has_ac = [
        has_nz[0] || (has_nz[1] && ytox != 0.0),
        has_nz[1],
        has_nz[2] || (has_nz[1] && ytob != 0.0),
    ];

    if blk.acs_id == 0 {
        let lf_i = by * ctx.meta.bw + bx;
        for (c, &ac) in has_ac.iter().enumerate() {
            let plane = &mut *target.planes[c];
            if !ac {
                let dc = sanitize_f32(ctx.meta.lf[c][lf_i]);
                for y in 0..ph {
                    let drow = (dy0 + y) * stride + dx0;
                    plane[drow..drow + pw].fill(dc);
                }
                continue;
            }
            if let Ok(arr) = <&mut [f32; 64]>::try_from(&mut deq[c][..64]) {
                arr[0] = ctx.meta.lf[c][lf_i];
                #[cfg(feature = "simd")]
                if ctx.simd && pw == 8 && ph == 8 {
                    libimg_simd::jxl_idct_8x8_store_f32(
                        arr,
                        &mut plane[dy0 * stride + dx0..],
                        stride,
                    );
                    continue;
                }
                idct_8x8_f32(arr, ctx.simd);
                for y in 0..ph {
                    let drow = (dy0 + y) * stride + dx0;
                    let srow = y * 8;
                    write_sanitized_row(&mut plane[drow..drow + pw], &arr[srow..srow + pw]);
                }
            }
        }
        return;
    }

    if info.order_id == 1 {
        let lf_i = by * ctx.meta.bw + bx;
        for (c, deqc) in deq.iter().enumerate() {
            let mut arr = [0.0f32; 64];
            arr.copy_from_slice(&deqc[..64]);
            arr[0] = ctx.meta.lf[c][lf_i];
            let pix = ctx.dct.inverse_special_8x8(blk.acs_id, &arr);
            let plane = &mut *target.planes[c];
            for (y, prow) in pix.iter().enumerate().take(ph) {
                let drow = (dy0 + y) * stride + dx0;
                write_sanitized_row(&mut plane[drow..drow + pw], &prow[..pw]);
            }
        }
        return;
    }

    let (lf_rows, lf_cols) = if info.transposed { (cx, cy) } else { (cy, cx) };
    let rows = lf_rows * 8;
    let cols = lf_cols * 8;
    for (c, deqc) in deq.iter_mut().enumerate() {
        let lf_plane = &ctx.meta.lf[c];
        for r in 0..lf_rows {
            for k in 0..lf_cols {
                let (ly, lx) = if info.transposed {
                    (by + k, bx + r)
                } else {
                    (by + r, bx + k)
                };
                lf_tmp[r * lf_cols + k] = lf_plane[ly * ctx.meta.bw + lx];
            }
        }
        let buf = &mut deqc[..n];
        ctx.dct.fill_lf_dct(
            &mut lf_tmp[..lf_rows * lf_cols],
            lf_rows,
            lf_cols,
            buf,
            cols,
        );
        ctx.dct.idct2d(buf, rows, cols, ctx.simd);
        let plane = &mut *target.planes[c];
        #[cfg(feature = "simd")]
        if ctx.simd {
            libimg_simd::jxl_sanitize_store_f32(
                buf,
                cols,
                &mut plane[dy0 * stride + dx0..],
                stride,
                (pw, ph),
                info.transposed,
            );
            continue;
        }
        if info.transposed {
            for y in 0..ph {
                let drow = (dy0 + y) * stride + dx0;
                for x in 0..pw {
                    plane[drow + x] = sanitize_f32(buf[x * cols + y]);
                }
            }
        } else {
            for y in 0..ph {
                let drow = (dy0 + y) * stride + dx0;
                let srow = y * cols;
                write_sanitized_row(&mut plane[drow..drow + pw], &buf[srow..srow + pw]);
            }
        }
    }
}

#[inline]
fn ensure_len_f32(v: &mut Vec<f32>, n: usize, budget: &ResourceBudget) -> ImgResult<()> {
    if v.len() < n {
        *v = try_alloc_filled(n, 0.0f32, budget)?;
    } else {
        v[..n].fill(0.0);
    }
    Ok(())
}

#[inline]
fn ensure_cap_f32(v: &mut Vec<f32>, n: usize, budget: &ResourceBudget) -> ImgResult<()> {
    if v.len() < n {
        *v = try_alloc_filled(n, 0.0f32, budget)?;
    }
    Ok(())
}

/// Reusable per-worker heap scratch retained across all JXL VarDCT `PassGroup`s
/// (and across differing `AcStrategy` block shapes without reallocating).
struct GroupScratch {
    blocks: Vec<GroupBlock>,
    deq: [Vec<f32>; 3],
    lf_tmp: [f32; 1024],
    q_group: [Vec<i32>; 3],
    blk_nz: Vec<u8>,
    #[cfg(not(target_arch = "wasm32"))]
    lz77_win: Vec<u32>,
}

impl GroupScratch {
    fn new(max_gb: usize, max_block_coeffs: usize, budget: &ResourceBudget) -> ImgResult<Self> {
        Ok(Self {
            blocks: try_alloc_cap(max_gb, budget)?,
            deq: [
                try_alloc_filled(max_block_coeffs, 0.0f32, budget)?,
                try_alloc_filled(max_block_coeffs, 0.0f32, budget)?,
                try_alloc_filled(max_block_coeffs, 0.0f32, budget)?,
            ],
            lf_tmp: [0.0f32; 1024],
            q_group: [Vec::new(), Vec::new(), Vec::new()],
            blk_nz: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            lz77_win: Vec::new(),
        })
    }

    /// Reset group-scoped buffers in place for the next `PassGroup`, preserving capacity.
    fn prepare_group(
        &mut self,
        meta: &VarDctMeta,
        rect: (usize, usize, usize, usize),
        multi_pass: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<usize> {
        let (gx0, gy0, gbw, gbh) = rect;
        self.blocks.clear();
        let total_coeffs = collect_group_blocks(meta, gx0, gy0, gbw, gbh, &mut self.blocks);
        if multi_pass {
            for qg in &mut self.q_group {
                if qg.len() < total_coeffs {
                    *qg = try_alloc_filled(total_coeffs, 0i32, budget)?;
                } else {
                    qg[..total_coeffs].fill(0);
                }
            }
            let nb = self.blocks.len();
            if self.blk_nz.len() < nb {
                self.blk_nz = try_alloc_filled(nb, 0u8, budget)?;
            } else {
                self.blk_nz[..nb].fill(0);
            }
        }
        Ok(total_coeffs)
    }
}

fn decode_group_pass_single(
    br: &mut BitReader<'_>,
    ctx: &GroupDecodeCtx<'_>,
    hfg: &HfGlobal,
    dq_cache: &DequantCache,
    origin: (usize, usize),
    sc: &mut GroupScratch,
    target: &mut PlaneTarget<'_>,
) -> ImgResult<()> {
    let (gx0, gy0) = origin;
    let preset_bits = ceil_log2(hfg.num_hf_presets as u32);
    let preset = if preset_bits > 0 {
        br.read_bits(preset_bits)? as usize
    } else {
        0
    };
    if preset >= hfg.num_hf_presets {
        return Err(ImgError::malformed(
            "JXL PassGroup hf_preset out of range",
            Some(br.byte_offset() as u64),
        ));
    }
    let nbctx = ctx.params.hbc.num_block_ctx;
    let preset_off = preset * CTXS_PER_BLOCK_CTX * nbctx;
    let zd_off = preset_off + NONZERO_BUCKETS * nbctx;
    #[cfg(not(target_arch = "wasm32"))]
    let mut reader = hfg.passes[0].histograms.reader_with_window(
        br,
        0,
        ctx.budget,
        core::mem::take(&mut sc.lz77_win),
    )?;
    #[cfg(target_arch = "wasm32")]
    let mut reader = hfg.passes[0].histograms.reader(br, 0, ctx.budget)?;
    let no_lz77 = reader.has_no_lz77();
    let mut nz_grid = [[[0u8; GROUP_BLOCKS]; GROUP_BLOCKS]; 3];
    let has_lf_idx = !ctx.meta.lf_idx.is_empty();
    let bias = ctx.bias;

    for &blk in &sc.blocks {
        let info = ACS_TABLE[blk.acs_id as usize];
        let cx = usize::from(info.cx);
        let cy = usize::from(info.cy);
        let num_blocks = cx * cy;
        let n = 64 * num_blocks;
        let o = usize::from(info.order_id);
        let bx_l = usize::from(blk.bx_l);
        let by_l = usize::from(blk.by_l);
        let lf_idx = if has_lf_idx {
            usize::from(ctx.meta.lf_idx[(gy0 + by_l) * ctx.meta.bw + gx0 + bx_l])
        } else {
            0
        };
        let inv_q = ctx.params.inv_global_scale / (blk.raw_quant as f32);
        let dq = dq_cache.get_cached(usize::from(info.quant_kind))?;
        let mut has_nz = [false; 3];
        let mut zeroed = [false; 3];

        for (c_idx, c) in [(0usize, 1usize), (1, 0), (2, 2)] {
            let bctx = ctx.params.hbc.context(c_idx, o, blk.raw_quant, lf_idx);
            let grid = &mut nz_grid[c];
            let pred = match (bx_l, by_l) {
                (0, 0) => 32usize,
                (0, _) => usize::from(grid[by_l - 1][0]),
                (_, 0) => usize::from(grid[0][bx_l - 1]),
                _ => {
                    (usize::from(grid[by_l - 1][bx_l]) + usize::from(grid[by_l][bx_l - 1]) + 1) >> 1
                }
            };
            let nz_ctx = preset_off + nonzero_bucket(pred) * nbctx + bctx;
            let nzeros = if no_lz77 {
                reader.read_symbol_no_lz77(br, nz_ctx)? as usize
            } else {
                reader.read_symbol(br, nz_ctx)? as usize
            };
            if nzeros > 63 * num_blocks {
                return Err(ImgError::malformed(
                    "JXL VarDCT block nzeros exceeds 63 * covered_blocks",
                    Some(br.byte_offset() as u64),
                ));
            }
            if num_blocks == 1 {
                grid[by_l][bx_l] = nzeros as u8;
            } else {
                let fill = ((nzeros + num_blocks - 1) >> info.log2_blocks) as u8;
                for row in &mut grid[by_l..by_l + cy] {
                    row[bx_l..bx_l + cx].fill(fill);
                }
            }
            if nzeros == 0 {
                continue;
            }
            has_nz[c] = true;
            ensure_len_f32(&mut sc.deq[c], n, ctx.budget)?;
            zeroed[c] = true;
            let order = hfg.order(0, o, c)?;
            let dqc = &dq[c];
            let dst = &mut sc.deq[c][..n];
            let zd_base = zd_off + bctx * ZERO_DENSITY_CTXS;
            let log2_nb = info.log2_blocks;
            let mut prev = usize::from(nzeros <= (num_blocks << 2));
            let mut rem = nzeros;
            let mut k = num_blocks;
            if no_lz77 {
                while rem > 0 {
                    if k >= n {
                        return Err(ImgError::malformed(
                            "JXL VarDCT block ran out of coefficients before nzeros",
                            Some(br.byte_offset() as u64),
                        ));
                    }
                    let u = reader.read_symbol_no_lz77(
                        br,
                        zd_base + zero_density_ctx(rem, k, log2_nb, prev),
                    )?;
                    if u != 0 {
                        let q = unpack_signed(u);
                        let pos = order[k] as usize;
                        dst[pos] = (bias.adjust(c, q) * dqc[pos]) * inv_q;
                        rem -= 1;
                        prev = 1;
                    } else {
                        prev = 0;
                    }
                    k += 1;
                }
            } else {
                while rem > 0 {
                    if k >= n {
                        return Err(ImgError::malformed(
                            "JXL VarDCT block ran out of coefficients before nzeros",
                            Some(br.byte_offset() as u64),
                        ));
                    }
                    let u = reader
                        .read_symbol(br, zd_base + zero_density_ctx(rem, k, log2_nb, prev))?;
                    if u != 0 {
                        let q = unpack_signed(u);
                        let pos = order[k] as usize;
                        dst[pos] = (bias.adjust(c, q) * dqc[pos]) * inv_q;
                        rem -= 1;
                        prev = 1;
                    } else {
                        prev = 0;
                    }
                    k += 1;
                }
            }
        }
        // Only zero untouched channel buffers when `reconstruct_block` will actually read them
        // (non-DCT8 blocks always read all 3; DCT8 reads X/B only when Y has non-zero HF and
        // the corresponding CfL slope is non-zero).
        if blk.acs_id != 0 {
            for (c, &z) in zeroed.iter().enumerate() {
                if !z {
                    ensure_len_f32(&mut sc.deq[c], n, ctx.budget)?;
                }
            }
        } else if has_nz[1] {
            let ti = ((gy0 + by_l) >> 3) * ctx.meta.tw + ((gx0 + bx_l) >> 3);
            let need_x = ctx.params.corr.ytox(ctx.meta.ytox[ti]) != 0.0;
            let need_b = ctx.params.corr.ytob(ctx.meta.ytob[ti]) != 0.0;
            for (c, need) in [(0usize, need_x), (2usize, need_b)] {
                if !zeroed[c] {
                    if need {
                        ensure_len_f32(&mut sc.deq[c], n, ctx.budget)?;
                    } else {
                        ensure_cap_f32(&mut sc.deq[c], n, ctx.budget)?;
                    }
                }
            }
        }
        reconstruct_block(
            ctx,
            blk,
            origin,
            has_nz,
            &mut sc.deq,
            &mut sc.lf_tmp,
            target,
        );
    }
    let res = reader.check_final_state(br);
    #[cfg(not(target_arch = "wasm32"))]
    {
        sc.lz77_win = reader.into_window();
    }
    res
}

fn decode_group_pass_accum(
    br: &mut BitReader<'_>,
    ctx: &GroupDecodeCtx<'_>,
    hfg: &HfGlobal,
    pass: usize,
    shift: u32,
    origin: (usize, usize),
    sc: &mut GroupScratch,
) -> ImgResult<()> {
    let (gx0, gy0) = origin;
    let preset_bits = ceil_log2(hfg.num_hf_presets as u32);
    let preset = if preset_bits > 0 {
        br.read_bits(preset_bits)? as usize
    } else {
        0
    };
    if preset >= hfg.num_hf_presets {
        return Err(ImgError::malformed(
            "JXL PassGroup hf_preset out of range",
            Some(br.byte_offset() as u64),
        ));
    }
    let nbctx = ctx.params.hbc.num_block_ctx;
    let preset_off = preset * CTXS_PER_BLOCK_CTX * nbctx;
    let zd_off = preset_off + NONZERO_BUCKETS * nbctx;
    #[cfg(not(target_arch = "wasm32"))]
    let mut reader = hfg.passes[pass].histograms.reader_with_window(
        br,
        0,
        ctx.budget,
        core::mem::take(&mut sc.lz77_win),
    )?;
    #[cfg(target_arch = "wasm32")]
    let mut reader = hfg.passes[pass].histograms.reader(br, 0, ctx.budget)?;
    let no_lz77 = reader.has_no_lz77();
    let mut nz_grid = [[[0u8; GROUP_BLOCKS]; GROUP_BLOCKS]; 3];
    let has_lf_idx = !ctx.meta.lf_idx.is_empty();
    let sh = shift.min(30);

    for (bi, &blk) in sc.blocks.iter().enumerate() {
        let info = ACS_TABLE[blk.acs_id as usize];
        let cx = usize::from(info.cx);
        let cy = usize::from(info.cy);
        let num_blocks = cx * cy;
        let n = 64 * num_blocks;
        let o = usize::from(info.order_id);
        let bx_l = usize::from(blk.bx_l);
        let by_l = usize::from(blk.by_l);
        let lf_idx = if has_lf_idx {
            usize::from(ctx.meta.lf_idx[(gy0 + by_l) * ctx.meta.bw + gx0 + bx_l])
        } else {
            0
        };
        for (c_idx, c) in [(0usize, 1usize), (1, 0), (2, 2)] {
            let bctx = ctx.params.hbc.context(c_idx, o, blk.raw_quant, lf_idx);
            let grid = &mut nz_grid[c];
            let pred = match (bx_l, by_l) {
                (0, 0) => 32usize,
                (0, _) => usize::from(grid[by_l - 1][0]),
                (_, 0) => usize::from(grid[0][bx_l - 1]),
                _ => {
                    (usize::from(grid[by_l - 1][bx_l]) + usize::from(grid[by_l][bx_l - 1]) + 1) >> 1
                }
            };
            let nz_ctx = preset_off + nonzero_bucket(pred) * nbctx + bctx;
            let nzeros = if no_lz77 {
                reader.read_symbol_no_lz77(br, nz_ctx)? as usize
            } else {
                reader.read_symbol(br, nz_ctx)? as usize
            };
            if nzeros > 63 * num_blocks {
                return Err(ImgError::malformed(
                    "JXL VarDCT block nzeros exceeds 63 * covered_blocks",
                    Some(br.byte_offset() as u64),
                ));
            }
            if num_blocks == 1 {
                grid[by_l][bx_l] = nzeros as u8;
            } else {
                let fill = ((nzeros + num_blocks - 1) >> info.log2_blocks) as u8;
                for row in &mut grid[by_l..by_l + cy] {
                    row[bx_l..bx_l + cx].fill(fill);
                }
            }
            if nzeros == 0 {
                continue;
            }
            sc.blk_nz[bi] |= 1u8 << c;
            let order = hfg.order(pass, o, c)?;
            let dst = &mut sc.q_group[c][blk.coeff_off..blk.coeff_off + n];
            let zd_base = zd_off + bctx * ZERO_DENSITY_CTXS;
            let log2_nb = info.log2_blocks;
            let mut prev = usize::from(nzeros <= (num_blocks << 2));
            let mut rem = nzeros;
            let mut k = num_blocks;
            if no_lz77 {
                while rem > 0 {
                    if k >= n {
                        return Err(ImgError::malformed(
                            "JXL VarDCT block ran out of coefficients before nzeros",
                            Some(br.byte_offset() as u64),
                        ));
                    }
                    let u = reader.read_symbol_no_lz77(
                        br,
                        zd_base + zero_density_ctx(rem, k, log2_nb, prev),
                    )?;
                    if u != 0 {
                        let q = unpack_signed(u).saturating_mul(1i32 << sh);
                        let pos = order[k] as usize;
                        dst[pos] = dst[pos].saturating_add(q);
                        rem -= 1;
                        prev = 1;
                    } else {
                        prev = 0;
                    }
                    k += 1;
                }
            } else {
                while rem > 0 {
                    if k >= n {
                        return Err(ImgError::malformed(
                            "JXL VarDCT block ran out of coefficients before nzeros",
                            Some(br.byte_offset() as u64),
                        ));
                    }
                    let u = reader
                        .read_symbol(br, zd_base + zero_density_ctx(rem, k, log2_nb, prev))?;
                    if u != 0 {
                        let q = unpack_signed(u).saturating_mul(1i32 << sh);
                        let pos = order[k] as usize;
                        dst[pos] = dst[pos].saturating_add(q);
                        rem -= 1;
                        prev = 1;
                    } else {
                        prev = 0;
                    }
                    k += 1;
                }
            }
        }
    }
    let res = reader.check_final_state(br);
    #[cfg(not(target_arch = "wasm32"))]
    {
        sc.lz77_win = reader.into_window();
    }
    res
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn mirror(mut i: isize, n: usize) -> usize {
    let ni = n as isize;
    while i < 0 || i >= ni {
        if i < 0 {
            i = -1 - i;
        } else {
            i = 2 * ni - 1 - i;
        }
    }
    i as usize
}

#[inline]
fn gab_channel_weights(rf: &RestorationFilter, c: usize) -> Option<(f32, f32, f32)> {
    let (w1, w2) = rf.gab_weights[c];
    let denom = 1.0 + 4.0 * (w1 + w2);
    if !denom.is_finite() || denom.abs() < 1e-6 {
        return None;
    }
    let inv = 1.0 / denom;
    Some((inv, w1 * inv, w2 * inv))
}

#[inline]
fn gaborish_row(
    rm: &[f32],
    r0: &[f32],
    rp: &[f32],
    dr: &mut [f32],
    ks: (f32, f32, f32),
    simd: bool,
) {
    let (k0, k1, k2) = ks;
    #[cfg(feature = "simd")]
    if simd {
        libimg_simd::jxl_gaborish_row_f32(rm, r0, rp, k0, k1, k2, dr);
        return;
    }
    let _ = simd;
    let w = dr.len();
    if w >= 3 {
        for x in [0usize, w - 1] {
            let xm = mirror(x as isize - 1, w);
            let xp = mirror(x as isize + 1, w);
            let adj = rm[x] + rp[x] + r0[xm] + r0[xp];
            let diag = rm[xm] + rm[xp] + rp[xm] + rp[xp];
            dr[x] = r0[x] * k0 + adj * k1 + diag * k2;
        }
        for x in 1..w - 1 {
            let adj = rm[x] + rp[x] + r0[x - 1] + r0[x + 1];
            let diag = rm[x - 1] + rm[x + 1] + rp[x - 1] + rp[x + 1];
            dr[x] = r0[x] * k0 + adj * k1 + diag * k2;
        }
    } else {
        for x in 0..w {
            let xm = mirror(x as isize - 1, w);
            let xp = mirror(x as isize + 1, w);
            let adj = rm[x] + rp[x] + r0[xm] + r0[xp];
            let diag = rm[xm] + rm[xp] + rp[xm] + rp[xp];
            dr[x] = r0[x] * k0 + adj * k1 + diag * k2;
        }
    }
}

/// ISO/IEC 18181-1 §J.1 3×3 Gaborish deblocking filter (mirror-padded).
fn apply_gaborish(
    planes: &mut [Vec<f32>; 3],
    dims: (usize, usize),
    rf: &RestorationFilter,
    tmp: &mut Vec<f32>,
    simd: bool,
) {
    let (w, h) = dims;
    for (c, plane) in planes.iter_mut().enumerate() {
        let Some(ks) = gab_channel_weights(rf, c) else {
            continue;
        };
        for y in 0..h {
            let ym = mirror(y as isize - 1, h) * w;
            let y0 = y * w;
            let yp = mirror(y as isize + 1, h) * w;
            gaborish_row(
                &plane[ym..ym + w],
                &plane[y0..y0 + w],
                &plane[yp..yp + w],
                &mut tmp[y0..y0 + w],
                ks,
                simd,
            );
        }
        core::mem::swap(plane, tmp);
    }
}

const EPF_MIN_SIGMA: f32 = 0.3;
/// ISO/IEC 18181-1 §J.2: `1.65 * (4 - 2 * sqrt(2)) = 1.9330952`.
const EPF_INV_SIGMA_NUM: f32 = 1.933_095_2;
const EPF_CROSS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const EPF_DIAMOND12: [(isize, isize); 12] = [
    (-2, 0),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -2),
    (0, -1),
    (0, 1),
    (0, 2),
    (1, -1),
    (1, 0),
    (1, 1),
    (2, 0),
];

#[derive(Clone, Copy)]
struct EpfPassCfg {
    w: usize,
    stride: usize,
    h: usize,
    /// Global row index corresponding to row 0 of `src` (must be a multiple of 8
    /// so `(y - buf_y0) & 7 == y & 7` for block-border SAD scaling).
    buf_y0: usize,
    bw: usize,
    pass_kind: u8,
    margin: usize,
    sigma_scale: f32,
    border_mul: f32,
    cs: [f32; 3],
    simd: bool,
}

impl EpfPassCfg {
    fn new(dims: (usize, usize, usize), rf: &RestorationFilter, pass_kind: u8, simd: bool) -> Self {
        let (margin, sigma_scale) = match pass_kind {
            0 => (3, rf.epf_pass0_sigma_scale),
            1 => (2, 1.0),
            _ => (1, rf.epf_pass2_sigma_scale),
        };
        Self {
            w: dims.0,
            stride: dims.0,
            h: dims.1,
            buf_y0: 0,
            bw: dims.2,
            pass_kind,
            margin,
            sigma_scale,
            border_mul: rf.epf_border_sad_mul,
            cs: rf.epf_channel_scale,
            simd,
        }
    }

    #[inline]
    fn offsets(self) -> (&'static [(isize, isize)], bool) {
        match self.pass_kind {
            0 => (&EPF_DIAMOND12, true),
            1 => (&EPF_CROSS4, true),
            _ => (&EPF_CROSS4, false),
        }
    }
}

#[inline]
fn epf_plus_sad_8(s: &[f32], ci: usize, ni: usize, w: usize) -> ([f32; 8], [f32; 8]) {
    let c0 = &s[ci..ci + 8];
    let cu = &s[ci - w..ci - w + 8];
    let cd = &s[ci + w..ci + w + 8];
    let cl = &s[ci - 1..ci + 7];
    let cr = &s[ci + 1..ci + 9];
    let n0 = &s[ni..ni + 8];
    let nu = &s[ni - w..ni - w + 8];
    let nd = &s[ni + w..ni + w + 8];
    let nl = &s[ni - 1..ni + 7];
    let nr = &s[ni + 1..ni + 9];
    let mut sad = [0.0f32; 8];
    let mut nv = [0.0f32; 8];
    for k in 0..8 {
        let v = n0[k];
        nv[k] = v;
        sad[k] = (((c0[k] - v).abs() + (cu[k] - nu[k]).abs())
            + ((cd[k] - nd[k]).abs() + (cl[k] - nl[k]).abs()))
            + (cr[k] - nr[k]).abs();
    }
    (sad, nv)
}

fn epf_row_interior_safe(
    src: [&[f32]; 3],
    dst: [&mut [f32]; 3],
    sigma_row: &[f32],
    y: usize,
    bx_end: usize,
    cfg: EpfPassCfg,
) {
    let w = cfg.stride;
    let row = y * w;
    let y_border = (y & 7) == 0 || (y & 7) == 7;
    let (offsets, use_plus) = cfg.offsets();
    let [s0, s1, s2] = src;
    let [d0, d1, d2] = dst;
    let cs = cfg.cs;
    let scale_ok = cfg.sigma_scale > 0.0 && cfg.sigma_scale.is_finite();
    let num_base = EPF_INV_SIGMA_NUM * cfg.sigma_scale;
    let num_border = num_base * cfg.border_mul;

    for (bx, &sig) in sigma_row.iter().enumerate().take(bx_end).skip(1) {
        let x0 = bx * 8;
        let ci = row + x0;
        if !(scale_ok && sig >= EPF_MIN_SIGMA && sig.is_finite()) {
            d0[x0..x0 + 8].copy_from_slice(&s0[ci..ci + 8]);
            d1[x0..x0 + 8].copy_from_slice(&s1[ci..ci + 8]);
            d2[x0..x0 + 8].copy_from_slice(&s2[ci..ci + 8]);
            continue;
        }
        let inv_b = num_border / sig;
        let inv_i = if y_border { inv_b } else { num_base / sig };
        let inv_s = [inv_b, inv_i, inv_i, inv_i, inv_i, inv_i, inv_i, inv_b];
        let mut sum0 = [0.0f32; 8];
        let mut sum1 = [0.0f32; 8];
        let mut sum2 = [0.0f32; 8];
        sum0.copy_from_slice(&s0[ci..ci + 8]);
        sum1.copy_from_slice(&s1[ci..ci + 8]);
        sum2.copy_from_slice(&s2[ci..ci + 8]);
        let mut wsum = [1.0f32; 8];

        if use_plus {
            for &(dy, dx) in offsets {
                let ni = y.wrapping_add_signed(dy) * w + x0.wrapping_add_signed(dx);
                let (sc0, n0) = epf_plus_sad_8(s0, ci, ni, w);
                let (sc1, n1) = epf_plus_sad_8(s1, ci, ni, w);
                let (sc2, n2) = epf_plus_sad_8(s2, ci, ni, w);
                for k in 0..8 {
                    let sad = (sc0[k] * cs[0] + sc1[k] * cs[1]) + sc2[k] * cs[2];
                    let raw_w = 1.0 - sad * inv_s[k];
                    let pos = raw_w > 0.0;
                    let wt = if pos { raw_w } else { 0.0 };
                    sum0[k] += if pos { wt * n0[k] } else { 0.0 };
                    sum1[k] += if pos { wt * n1[k] } else { 0.0 };
                    sum2[k] += if pos { wt * n2[k] } else { 0.0 };
                    wsum[k] += wt;
                }
            }
        } else {
            let c0 = &s0[ci..ci + 8];
            let c1 = &s1[ci..ci + 8];
            let c2 = &s2[ci..ci + 8];
            for &(dy, dx) in offsets {
                let ni = y.wrapping_add_signed(dy) * w + x0.wrapping_add_signed(dx);
                let n0 = &s0[ni..ni + 8];
                let n1 = &s1[ni..ni + 8];
                let n2 = &s2[ni..ni + 8];
                for k in 0..8 {
                    let sad = ((c0[k] - n0[k]).abs() * cs[0] + (c1[k] - n1[k]).abs() * cs[1])
                        + (c2[k] - n2[k]).abs() * cs[2];
                    let raw_w = 1.0 - sad * inv_s[k];
                    let pos = raw_w > 0.0;
                    let wt = if pos { raw_w } else { 0.0 };
                    sum0[k] += if pos { wt * n0[k] } else { 0.0 };
                    sum1[k] += if pos { wt * n1[k] } else { 0.0 };
                    sum2[k] += if pos { wt * n2[k] } else { 0.0 };
                    wsum[k] += wt;
                }
            }
        }
        let o0 = &mut d0[x0..x0 + 8];
        let o1 = &mut d1[x0..x0 + 8];
        let o2 = &mut d2[x0..x0 + 8];
        for k in 0..8 {
            let inv_w = 1.0 / wsum[k];
            o0[k] = sanitize_f32(sum0[k] * inv_w);
            o1[k] = sanitize_f32(sum1[k] * inv_w);
            o2[k] = sanitize_f32(sum2[k] * inv_w);
        }
    }
}

fn epf_row_border_range(
    src: [&[f32]; 3],
    dst: &mut [&mut [f32]; 3],
    sigma_row: &[f32],
    y: usize,
    x_range: core::ops::Range<usize>,
    cfg: EpfPassCfg,
) {
    let (w, stride, h, y_off) = (cfg.w, cfg.stride, cfg.h, cfg.buf_y0);
    let row = (y - y_off) * stride;
    let y_border = (y & 7) == 0 || (y & 7) == 7;
    let (offsets, use_plus) = cfg.offsets();
    let cs = cfg.cs;
    let scale_ok = cfg.sigma_scale > 0.0 && cfg.sigma_scale.is_finite();
    let num_base = EPF_INV_SIGMA_NUM * cfg.sigma_scale;
    let num_border = num_base * cfg.border_mul;
    let yi = y as isize;
    let [s0, s1, s2] = src;

    for x in x_range {
        let sig = sigma_row[x >> 3];
        if !(scale_ok && sig >= EPF_MIN_SIGMA && sig.is_finite()) {
            dst[0][x] = s0[row + x];
            dst[1][x] = s1[row + x];
            dst[2][x] = s2[row + x];
            continue;
        }
        let inv_s = if y_border || (x & 7) == 0 || (x & 7) == 7 {
            num_border / sig
        } else {
            num_base / sig
        };
        let mut sum0 = s0[row + x];
        let mut sum1 = s1[row + x];
        let mut sum2 = s2[row + x];
        let mut wsum = 1.0f32;
        let xi = x as isize;
        let ci = row + x;
        for &(dy, dx) in offsets {
            let ny = (mirror(yi + dy, h) - y_off) * stride;
            let nx = mirror(xi + dx, w);
            let ni = ny + nx;
            let (n0, n1, n2) = (s0[ni], s1[ni], s2[ni]);
            let sad = if use_plus {
                let cu = (mirror(yi - 1, h) - y_off) * stride + x;
                let cd = (mirror(yi + 1, h) - y_off) * stride + x;
                let cl = row + mirror(xi - 1, w);
                let cr = row + mirror(xi + 1, w);
                let nu = (mirror(yi + dy - 1, h) - y_off) * stride + nx;
                let nd = (mirror(yi + dy + 1, h) - y_off) * stride + nx;
                let nl = ny + mirror(xi + dx - 1, w);
                let nr = ny + mirror(xi + dx + 1, w);
                let ps = |s: &[f32], nv: f32| {
                    (((s[ci] - nv).abs() + (s[cu] - s[nu]).abs())
                        + ((s[cd] - s[nd]).abs() + (s[cl] - s[nl]).abs()))
                        + (s[cr] - s[nr]).abs()
                };
                (ps(s0, n0) * cs[0] + ps(s1, n1) * cs[1]) + ps(s2, n2) * cs[2]
            } else {
                ((s0[ci] - n0).abs() * cs[0] + (s1[ci] - n1).abs() * cs[1])
                    + (s2[ci] - n2).abs() * cs[2]
            };
            let raw_w = 1.0 - sad * inv_s;
            let pos = raw_w > 0.0;
            let wt = if pos { raw_w } else { 0.0 };
            sum0 += if pos { wt * n0 } else { 0.0 };
            sum1 += if pos { wt * n1 } else { 0.0 };
            sum2 += if pos { wt * n2 } else { 0.0 };
            wsum += wt;
        }
        let inv_w = 1.0 / wsum;
        dst[0][x] = sanitize_f32(sum0 * inv_w);
        dst[1][x] = sanitize_f32(sum1 * inv_w);
        dst[2][x] = sanitize_f32(sum2 * inv_w);
    }
}

fn epf_row(
    src: [&[f32]; 3],
    mut dst: [&mut [f32]; 3],
    sigma_row: &[f32],
    y: usize,
    cfg: EpfPassCfg,
) {
    debug_assert_eq!(cfg.buf_y0 & 7, 0);
    let bx_end = (cfg.w.saturating_sub(cfg.margin) / 8).min(sigma_row.len());
    if !cfg!(target_arch = "wasm32") && y >= cfg.margin && y + cfg.margin < cfg.h && bx_end > 1 {
        let ly = y - cfg.buf_y0;
        epf_row_border_range(src, &mut dst, sigma_row, y, 0..8, cfg);
        #[cfg(feature = "simd")]
        if cfg.simd {
            let p = libimg_simd::JxlEpfRowParams {
                width: cfg.stride,
                row_y: ly,
                pass_kind: cfg.pass_kind,
                sigma_scale: cfg.sigma_scale,
                border_sad_mul: cfg.border_mul,
                channel_scale: cfg.cs,
            };
            let [ref mut d0, ref mut d1, ref mut d2] = dst;
            libimg_simd::jxl_epf_row_f32(src, [d0, d1, d2], &sigma_row[..bx_end], &p);
        } else {
            let [ref mut d0, ref mut d1, ref mut d2] = dst;
            epf_row_interior_safe(src, [d0, d1, d2], sigma_row, ly, bx_end, cfg);
        }
        #[cfg(not(feature = "simd"))]
        {
            let _ = cfg.simd;
            let [ref mut d0, ref mut d1, ref mut d2] = dst;
            epf_row_interior_safe(src, [d0, d1, d2], sigma_row, ly, bx_end, cfg);
        }
        epf_row_border_range(src, &mut dst, sigma_row, y, bx_end * 8..cfg.w, cfg);
    } else {
        epf_row_border_range(src, &mut dst, sigma_row, y, 0..cfg.w, cfg);
    }
}

/// ISO/IEC 18181-1 §J.2 Edge-Preserving Filter (EPF) single pass.
fn epf_pass(src: &[Vec<f32>; 3], dst: &mut [Vec<f32>; 3], sigma_grid: &[f32], cfg: EpfPassCfg) {
    let w = cfg.w;
    let s = [src[0].as_slice(), src[1].as_slice(), src[2].as_slice()];
    let [ref mut d0, ref mut d1, ref mut d2] = *dst;
    for y in 0..cfg.h {
        let row = y * w;
        let by = y >> 3;
        let srow = &sigma_grid[by * cfg.bw..(by + 1) * cfg.bw];
        epf_row(
            s,
            [
                &mut d0[row..row + w],
                &mut d1[row..row + w],
                &mut d2[row..row + w],
            ],
            srow,
            y,
            cfg,
        );
    }
}

/// Linear sRGB → Display P3 (D65) 3×3 matrix.
const SRGB_TO_P3: [[f32; 3]; 3] = [
    [0.822_461_96, 0.177_538_04, 0.0],
    [0.033_194_2, 0.966_805_8, 0.0],
    [0.017_082_63, 0.072_397_44, 0.910_519_96],
];

/// Linear sRGB → BT.2020 (D65) 3×3 matrix.
const SRGB_TO_REC2020: [[f32; 3]; 3] = [
    [0.627_403_9, 0.329_283_03, 0.043_313_067],
    [0.069_097_29, 0.919_540_4, 0.011_362_316],
    [0.016_391_438, 0.088_013_31, 0.895_595_25],
];

/// Precomputed XYB → target D65 color-space conversion parameters (ISO/IEC 18181-1 §L.2).
#[derive(Clone, Copy)]
pub(super) struct XybTarget {
    bias_cbrt: [f32; 3],
    primaries: Primaries,
    tf: TransferFn,
    gamma_exp: Option<f32>,
    /// Scales `OpsinInverseMatrix` output (`1.0 = 255 nits`) to relative display
    /// linear (`1.0 = intensity_target nits`).
    opsin_scale: f32,
    /// ITU-R BT.2100 inverse OOTF exponent `(1 - gamma) / gamma`.
    hlg_inv_exp: f32,
    /// Target-primary luminance coefficients for HLG inverse OOTF.
    hlg_luma: [f32; 3],
}

impl XybTarget {
    pub(super) fn from_header(hdr: &CodestreamHeader) -> Self {
        let (primaries, tf, gamma_exp) = if hdr.want_icc {
            (Primaries::Srgb, TransferFn::Srgb, None)
        } else {
            (hdr.color.primaries, hdr.color.transfer, hdr.gamma_exp)
        };
        let it = hdr.intensity_target;
        let opsin_scale = 255.0 / it;
        let hlg_gamma = 1.2 * 1.111_f32.powf((it / 1000.0).log2());
        let hlg_inv_exp = if hlg_gamma > 0.0 && hlg_gamma.is_finite() {
            (1.0 - hlg_gamma) / hlg_gamma
        } else {
            0.0
        };
        let hlg_luma = match primaries {
            Primaries::Rec2020 => [0.2627, 0.6780, 0.0593],
            Primaries::DisplayP3 => [0.228_974_56, 0.691_738_5, 0.079_286_91],
            _ => [0.2126, 0.7152, 0.0722],
        };
        Self {
            bias_cbrt: [
                hdr.opsin.opsin_biases[0].cbrt(),
                hdr.opsin.opsin_biases[1].cbrt(),
                hdr.opsin.opsin_biases[2].cbrt(),
            ],
            primaries,
            tf,
            gamma_exp,
            opsin_scale,
            hlg_inv_exp,
            hlg_luma,
        }
    }
}

#[inline]
fn apply_pq_from_opsin(v: f32) -> f32 {
    // SMPTE ST 2084: `OpsinInverseMatrix` outputs linear light at `1.0 = 255 nits`,
    // so `v * (255 / 10_000)` normalizes to 10,000 nits independent of
    // `intensity_target` (clamp strictly *after* scaling).
    let x = if v.is_nan() {
        0.0
    } else {
        (v * (255.0 / 10_000.0)).clamp(0.0, 1.0)
    };
    let y = x.powf(2610.0 / 16_384.0);
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    ((c1 + c2 * y) / (1.0 + c3 * y)).powf(2523.0 / 32.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum OetfKind {
    Gamma(f32),
    Linear,
    Gamma22,
    Gamma24,
    Bt709,
    Dci,
    Hlg,
    Pq,
    Srgb,
}

/// Classify the XYB output transfer function once so [`apply_oetf`] and the
/// 8-bit sRGB fast path in [`pack_output`] share one exhaustive dispatch.
#[inline]
fn classify_oetf(tf: TransferFn, gamma_exp: Option<f32>) -> OetfKind {
    if tf == TransferFn::Pq {
        return OetfKind::Pq;
    }
    if let Some(g) = gamma_exp {
        return OetfKind::Gamma(g);
    }
    match tf {
        TransferFn::Linear => OetfKind::Linear,
        TransferFn::Gamma22 => OetfKind::Gamma22,
        TransferFn::Gamma24 => OetfKind::Gamma24,
        TransferFn::Custom(1) => OetfKind::Bt709,
        TransferFn::Custom(17) => OetfKind::Dci,
        TransferFn::Hlg => OetfKind::Hlg,
        TransferFn::Pq => OetfKind::Pq,
        TransferFn::Srgb | TransferFn::Unspecified | TransferFn::Custom(_) => OetfKind::Srgb,
    }
}

#[inline]
fn is_srgb_oetf(tf: TransferFn, gamma_exp: Option<f32>) -> bool {
    matches!(classify_oetf(tf, gamma_exp), OetfKind::Srgb)
}

#[inline]
fn apply_oetf(v: f32, tf: TransferFn, gamma_exp: Option<f32>) -> f32 {
    let x = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    match classify_oetf(tf, gamma_exp) {
        OetfKind::Gamma(g) => x.powf(g),
        OetfKind::Linear => x,
        OetfKind::Gamma22 => x.powf(1.0 / 2.2),
        OetfKind::Gamma24 => x.powf(1.0 / 2.4),
        OetfKind::Bt709 => {
            // ITU-R BT.709-6 OETF.
            if x < 0.018 {
                4.5 * x
            } else {
                1.099 * x.powf(0.45) - 0.099
            }
        }
        OetfKind::Dci => {
            // ISO/IEC 18181-1 §B.3.4 DCI transfer (gamma 2.6).
            x.powf(1.0 / 2.6)
        }
        OetfKind::Hlg => {
            const A: f32 = 0.178_832_77;
            const B: f32 = 1.0 - 4.0 * A;
            const C: f32 = 0.559_910_7;
            if x <= 1.0 / 12.0 {
                (3.0 * x).sqrt()
            } else {
                A * (12.0 * x - B).ln() + C
            }
        }
        OetfKind::Pq => apply_pq_from_opsin(v),
        OetfKind::Srgb => {
            // IEC 61966-2-1 sRGB OETF (FMA-free degree-7 Remez polynomial, max err < 6e-7).
            fast_linear_to_srgb(x)
        }
    }
}

/// Clean-room degree-7 Remez minimax polynomial coefficients (ascending powers of `t`) for
/// `1.055 * t^(5/3) - 0.055` on `t = sqrt(sqrt(x))`, `x in [0.0031308, 1.0]`, matching
/// `libimg-simd`'s `L2S_POLY` bit-for-bit (max abs error `< 6e-7` in `f32`).
const L2S_POLY: [f32; 8] = [
    -5.844_659e-2,
    1.235_758_7e-1,
    1.461_525_9,
    -1.155_896_4,
    1.209_151_7,
    -8.984_146e-1,
    3.947_142_4e-1,
    -7.621_052e-2,
];

#[inline]
fn fast_linear_to_srgb(v: f32) -> f32 {
    let pos = if v > 0.0 { v } else { 0.0 };
    let c = if pos < 1.0 { pos } else { 1.0 };
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        let t = c.sqrt().sqrt();
        let mut acc = L2S_POLY[7];
        acc = acc * t + L2S_POLY[6];
        acc = acc * t + L2S_POLY[5];
        acc = acc * t + L2S_POLY[4];
        acc = acc * t + L2S_POLY[3];
        acc = acc * t + L2S_POLY[2];
        acc = acc * t + L2S_POLY[1];
        acc = acc * t + L2S_POLY[0];
        if acc < 1.0 { acc } else { 1.0 }
    }
}

fn fused_xyb_matrix(opsin: &OpsinInverseMatrix, target: &XybTarget) -> [[f32; 3]; 3] {
    let pm = match target.primaries {
        Primaries::DisplayP3 => Some(&SRGB_TO_P3),
        Primaries::Rec2020 => Some(&SRGB_TO_REC2020),
        _ => None,
    };
    let mut mat = if let Some(p) = pm {
        let mut out = [[0.0f32; 3]; 3];
        for (r, orow) in out.iter_mut().enumerate() {
            for (c, slot) in orow.iter_mut().enumerate() {
                *slot = (f64::from(p[r][0]) * f64::from(opsin.inv_mat[0][c])
                    + f64::from(p[r][1]) * f64::from(opsin.inv_mat[1][c])
                    + f64::from(p[r][2]) * f64::from(opsin.inv_mat[2][c]))
                    as f32;
            }
        }
        out
    } else {
        opsin.inv_mat
    };
    if target.opsin_scale != 1.0 {
        for row in &mut mat {
            for slot in row {
                *slot *= target.opsin_scale;
            }
        }
    }
    mat
}

/// Convert a single XYB triplet to target-space encoded `[R, G, B]` in `[0, 1]`.
#[inline]
pub(super) fn xyb_to_encoded_rgb(
    xyb: [f32; 3],
    opsin: &OpsinInverseMatrix,
    target: &XybTarget,
) -> [f32; 3] {
    let gl = xyb[1] + xyb[0] - target.bias_cbrt[0];
    let gm = xyb[1] - xyb[0] - target.bias_cbrt[1];
    let gs = xyb[2] - target.bias_cbrt[2];
    let ml = gl * gl * gl + opsin.opsin_biases[0];
    let mm = gm * gm * gm + opsin.opsin_biases[1];
    let ms = gs * gs * gs + opsin.opsin_biases[2];
    let m = &opsin.inv_mat;
    let mut r = m[0][0] * ml + m[0][1] * mm + m[0][2] * ms;
    let mut g = m[1][0] * ml + m[1][1] * mm + m[1][2] * ms;
    let mut b = m[2][0] * ml + m[2][1] * mm + m[2][2] * ms;
    let mat = match target.primaries {
        Primaries::DisplayP3 => Some(&SRGB_TO_P3),
        Primaries::Rec2020 => Some(&SRGB_TO_REC2020),
        _ => None,
    };
    if let Some(pm) = mat {
        let nr = pm[0][0] * r + pm[0][1] * g + pm[0][2] * b;
        let ng = pm[1][0] * r + pm[1][1] * g + pm[1][2] * b;
        let nb = pm[2][0] * r + pm[2][1] * g + pm[2][2] * b;
        r = nr;
        g = ng;
        b = nb;
    }
    if target.tf == TransferFn::Pq {
        return [
            apply_pq_from_opsin(r),
            apply_pq_from_opsin(g),
            apply_pq_from_opsin(b),
        ];
    }
    if target.opsin_scale != 1.0 {
        r *= target.opsin_scale;
        g *= target.opsin_scale;
        b *= target.opsin_scale;
    }
    if target.tf == TransferFn::Hlg {
        let lw = target.hlg_luma;
        let yd = lw[0] * r + lw[1] * g + lw[2] * b;
        if yd.is_nan() || yd <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let sc = yd.powf(target.hlg_inv_exp);
        if sc.is_finite() {
            r *= sc;
            g *= sc;
            b *= sc;
        }
    }
    [
        apply_oetf(r, target.tf, target.gamma_exp),
        apply_oetf(g, target.tf, target.gamma_exp),
        apply_oetf(b, target.tf, target.gamma_exp),
    ]
}

#[inline]
pub(super) fn quantize_sample(v: f32, max_val: f32) -> i32 {
    let x = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    (x * max_val + 0.5) as i32
}

struct PackCtx<'a> {
    hdr: &'a CodestreamHeader,
    target: XybTarget,
    fast_srgb_mat: Option<[[f32; 3]; 3]>,
    is_u16: bool,
    max_val: f32,
    max_i: i32,
    num_color: usize,
    out_ch: usize,
    #[cfg(not(target_arch = "wasm32"))]
    bpp: usize,
    simd: bool,
}

impl<'a> PackCtx<'a> {
    fn new(hdr: &'a CodestreamHeader, has_alpha: bool, simd: bool) -> Self {
        let is_u16 = hdr.bits_per_sample == 16;
        let max_val = if is_u16 { 65_535.0 } else { 255.0 };
        let max_i = if is_u16 { 65_535 } else { 255 };
        let num_color = if hdr.is_gray { 1usize } else { 3usize };
        let out_ch = num_color + usize::from(has_alpha);
        let target = XybTarget::from_header(hdr);
        let fast_srgb_mat = if hdr.xyb_encoded
            && !is_u16
            && !hdr.is_gray
            && !has_alpha
            && is_srgb_oetf(target.tf, target.gamma_exp)
        {
            Some(fused_xyb_matrix(&hdr.opsin, &target))
        } else {
            None
        };
        Self {
            hdr,
            target,
            fast_srgb_mat,
            is_u16,
            max_val,
            max_i,
            num_color,
            out_ch,
            #[cfg(not(target_arch = "wasm32"))]
            bpp: out_ch * if is_u16 { 2 } else { 1 },
            simd,
        }
    }

    #[inline]
    fn pack_span(&self, planes: [&[f32]; 3], alpha: Option<&[i32]>, out: &mut [u8]) {
        let npx = planes[0].len();
        let hdr = self.hdr;
        if let Some(mat) = self.fast_srgb_mat {
            #[cfg(feature = "simd")]
            if self.simd {
                let p = libimg_simd::JxlXybParams {
                    bias_cbrt: self.target.bias_cbrt,
                    opsin_biases: hdr.opsin.opsin_biases,
                    mat,
                };
                libimg_simd::jxl_xyb_to_srgb_u8(
                    &planes[0][..npx],
                    &planes[1][..npx],
                    &planes[2][..npx],
                    &p,
                    &mut out[..npx * 3],
                );
                return;
            }
            let _ = self.simd;
            let bc = self.target.bias_cbrt;
            let ob = hdr.opsin.opsin_biases;
            let px = &planes[0][..npx];
            let py = &planes[1][..npx];
            let pb = &planes[2][..npx];
            for (i, dst) in out[..npx * 3].as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let xv = px[i];
                let yv = py[i];
                let bv = pb[i];
                let gl = (yv + xv) - bc[0];
                let gm = (yv - xv) - bc[1];
                let gs = bv - bc[2];
                let ml = (gl * gl) * gl + ob[0];
                let mm = (gm * gm) * gm + ob[1];
                let ms = (gs * gs) * gs + ob[2];
                let r = (mat[0][0] * ml + mat[0][1] * mm) + mat[0][2] * ms;
                let g = (mat[1][0] * ml + mat[1][1] * mm) + mat[1][2] * ms;
                let bl = (mat[2][0] * ml + mat[2][1] * mm) + mat[2][2] * ms;
                dst[0] = (fast_linear_to_srgb(r) * 255.0 + 0.5) as u8;
                dst[1] = (fast_linear_to_srgb(g) * 255.0 + 0.5) as u8;
                dst[2] = (fast_linear_to_srgb(bl) * 255.0 + 0.5) as u8;
            }
            return;
        }

        for i in 0..npx {
            let raw = [planes[0][i], planes[1][i], planes[2][i]];
            let rgb = if hdr.xyb_encoded {
                xyb_to_encoded_rgb(raw, &hdr.opsin, &self.target)
            } else {
                raw
            };
            if self.is_u16 {
                let base = i * self.out_ch * 2;
                if hdr.is_gray {
                    let v = quantize_sample(rgb[0], self.max_val) as u16;
                    out[base..base + 2].copy_from_slice(&v.to_ne_bytes());
                } else {
                    for (c, &rv) in rgb.iter().enumerate() {
                        let v = quantize_sample(rv, self.max_val) as u16;
                        out[base + c * 2..base + c * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                    }
                }
                if let Some(ap) = alpha {
                    let a = ap[i].clamp(0, self.max_i) as u16;
                    out[base + self.num_color * 2..base + self.num_color * 2 + 2]
                        .copy_from_slice(&a.to_ne_bytes());
                }
            } else {
                let base = i * self.out_ch;
                if hdr.is_gray {
                    out[base] = quantize_sample(rgb[0], self.max_val) as u8;
                } else {
                    out[base] = quantize_sample(rgb[0], self.max_val) as u8;
                    out[base + 1] = quantize_sample(rgb[1], self.max_val) as u8;
                    out[base + 2] = quantize_sample(rgb[2], self.max_val) as u8;
                }
                if let Some(ap) = alpha {
                    out[base + self.num_color] = ap[i].clamp(0, self.max_i) as u8;
                }
            }
        }
    }
}

/// Convert three `f32` planes (XYB or encoded RGB) + optional alpha `i32` plane
/// directly into interleaved `u8` or native-endian `u16` output bytes.
fn pack_output(
    hdr: &CodestreamHeader,
    planes: &[Vec<f32>; 3],
    alpha: Option<&[i32]>,
    out: &mut [u8],
    simd: bool,
) {
    let npx = (hdr.width as usize) * (hdr.height as usize);
    let pctx = PackCtx::new(hdr, alpha.is_some(), simd);
    pctx.pack_span(
        [&planes[0][..npx], &planes[1][..npx], &planes[2][..npx]],
        alpha,
        out,
    );
}

fn dequant_and_reconstruct_group(
    ctx: &GroupDecodeCtx<'_>,
    dq_cache: &DequantCache,
    origin: (usize, usize),
    sc: &mut GroupScratch,
    target: &mut PlaneTarget<'_>,
) -> ImgResult<()> {
    for (bi, &blk) in sc.blocks.iter().enumerate() {
        let info = ACS_TABLE[blk.acs_id as usize];
        let n = 64 * usize::from(info.cx) * usize::from(info.cy);
        let mask = sc.blk_nz[bi];
        let has_nz = [(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0];
        let inv_q = ctx.params.inv_global_scale / (blk.raw_quant as f32);
        let dq = dq_cache.get_cached(usize::from(info.quant_kind))?;
        let need_zero_all = blk.acs_id != 0 || has_nz[1];
        for (c, dqc) in dq.iter().enumerate() {
            if !has_nz[c] {
                if need_zero_all {
                    ensure_len_f32(&mut sc.deq[c], n, ctx.budget)?;
                }
                continue;
            }
            let qs = &sc.q_group[c][blk.coeff_off..blk.coeff_off + n];
            #[cfg(feature = "simd")]
            if ctx.simd {
                ensure_cap_f32(&mut sc.deq[c], n, ctx.budget)?;
                libimg_simd::jxl_dequant_block_f32(
                    qs,
                    &dqc[..n],
                    &mut sc.deq[c][..n],
                    ctx.hdr.opsin.quant_biases[c],
                    ctx.hdr.opsin.quant_bias_numerator,
                    inv_q,
                );
                continue;
            }
            let _ = ctx.hdr;
            ensure_len_f32(&mut sc.deq[c], n, ctx.budget)?;
            let dst = &mut sc.deq[c][..n];
            for i in 0..n {
                if qs[i] != 0 {
                    dst[i] = (ctx.bias.adjust(c, qs[i]) * dqc[i]) * inv_q;
                }
            }
        }
        reconstruct_block(
            ctx,
            blk,
            origin,
            has_nz,
            &mut sc.deq,
            &mut sc.lf_tmp,
            target,
        );
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
const REST_SUB_H: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const REST_TOP_PAD: usize = 8;
#[cfg(not(target_arch = "wasm32"))]
const REST_BUF_ROWS: usize = 32; // covers [anchor - 8, anchor + 24) for halo <= 7
#[cfg(not(target_arch = "wasm32"))]
const PLANE_STAGGER: usize = 64; // 256 B offset between XYB planes to avoid L1D set aliasing
#[cfg(not(target_arch = "wasm32"))]
const STRIP_LOCK_ROWS: usize = 32;

/// Pad widths near multiples of 256 `f32`s (1 KiB / 4 KiB / 16 KiB) by 2 cache lines so
/// multi-row EPF/Gaborish stencils and 8×8 IDCT stores do not thrash L1D cache sets.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn padded_stride(w: usize) -> usize {
    if w >= 256 {
        let rem = w & 255;
        if !(32..=224).contains(&rem) {
            return ((w + 15) & !15) + 32;
        }
    }
    w
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn split_staggered_3(buf: &[f32], plane_len: usize) -> [&[f32]; 3] {
    let span = plane_len + PLANE_STAGGER;
    [
        &buf[..plane_len],
        &buf[span..span + plane_len],
        &buf[2 * span..2 * span + plane_len],
    ]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn split_staggered_3_mut(buf: &mut [f32], plane_len: usize) -> [&mut [f32]; 3] {
    let span = plane_len + PLANE_STAGGER;
    let (a, rest) = buf.split_at_mut(span);
    let (b, c) = rest.split_at_mut(span);
    [
        &mut a[..plane_len],
        &mut b[..plane_len],
        &mut c[..plane_len],
    ]
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn lock_err<T>(_: std::sync::PoisonError<T>) -> ImgError {
    ImgError::malformed("JXL parallel worker state poisoned", None)
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum RestStage {
    Gab,
    Epf(u8),
}

#[cfg(not(target_arch = "wasm32"))]
impl RestStage {
    #[inline]
    const fn radius(self) -> usize {
        match self {
            Self::Gab => 1,
            Self::Epf(0) => 3,
            Self::Epf(1) => 2,
            Self::Epf(_) => 1,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct RestPlan {
    stages: [RestStage; 4],
    count: usize,
    halo: usize,
    gab_ks: [Option<(f32, f32, f32)>; 3],
}

#[cfg(not(target_arch = "wasm32"))]
impl RestPlan {
    fn new(rf: &RestorationFilter) -> Self {
        let mut stages = [RestStage::Gab; 4];
        let mut count = 0usize;
        let mut halo = 0usize;
        let mut push = |st: RestStage| {
            stages[count] = st;
            count += 1;
            halo += st.radius();
        };
        if rf.gab {
            push(RestStage::Gab);
        }
        if rf.epf_iters == 3 {
            push(RestStage::Epf(0));
        }
        if rf.epf_iters >= 1 {
            push(RestStage::Epf(1));
        }
        if rf.epf_iters >= 2 {
            push(RestStage::Epf(2));
        }
        Self {
            stages,
            count,
            halo,
            gab_ks: [
                gab_channel_weights(rf, 0),
                gab_channel_weights(rf, 1),
                gab_channel_weights(rf, 2),
            ],
        }
    }

    /// Number of `f32` scratch elements required by one worker in [`restore_and_pack_band`].
    fn scratch_elems(&self, stride: usize) -> usize {
        if self.count == 0 {
            return 1; // non-empty chunk token for `chunks_exact_mut`
        }
        let row_elems = 3 * stride;
        let buf_elems = 3 * (REST_BUF_ROWS * stride + PLANE_STAGGER);
        row_elems + (self.count - 1) * buf_elems
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct RestoreCtx<'a> {
    src: [&'a [f32]; 3],
    src_stride: usize,
    buf_y0: usize,
    w: usize,
    h: usize,
    bw: usize,
    rf: &'a RestorationFilter,
    plan: &'a RestPlan,
    sigma: &'a [f32],
    alpha: Option<&'a [i32]>,
    pack: &'a PackCtx<'a>,
}

#[cfg(not(target_arch = "wasm32"))]
fn mirror_fill_buf(
    buf: &mut [f32],
    stride: usize,
    w: usize,
    h: usize,
    base_gy: isize,
    range: (isize, usize, usize, isize),
) {
    let (want_lo, gy_lo, gy_hi, want_hi) = range;
    if want_lo >= gy_lo as isize && want_hi <= gy_hi as isize {
        return;
    }
    let plane_len = REST_BUF_ROWS * stride;
    let planes = split_staggered_3_mut(buf, plane_len);
    for p in planes {
        for gy_i in (want_lo..gy_lo as isize).chain(gy_hi as isize..want_hi) {
            let src_ly = (mirror(gy_i, h) as isize - base_gy) as usize;
            let dst_ly = (gy_i - base_gy) as usize;
            let so = src_ly * stride;
            let doff = dst_ly * stride;
            p.copy_within(so..so + w, doff);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn run_gab_row_from_src(rctx: &RestoreCtx<'_>, gy: usize, dst: [&mut [f32]; 3]) {
    let (w, h, stride, y_off) = (rctx.w, rctx.h, rctx.src_stride, rctx.buf_y0);
    let ym = (mirror(gy as isize - 1, h) - y_off) * stride;
    let y0 = (gy - y_off) * stride;
    let yp = (mirror(gy as isize + 1, h) - y_off) * stride;
    for (c, d) in dst.into_iter().enumerate() {
        let s = rctx.src[c];
        if let Some(ks) = rctx.plan.gab_ks[c] {
            gaborish_row(
                &s[ym..ym + w],
                &s[y0..y0 + w],
                &s[yp..yp + w],
                &mut d[..w],
                ks,
                rctx.pack.simd,
            );
        } else {
            d[..w].copy_from_slice(&s[y0..y0 + w]);
        }
    }
}

/// Fused L2-resident Gaborish → EPF0/1/2 → XYB-to-output packing for global rows `[y0, y1)`.
/// Requires `rctx.h >= 64` and `rctx.buf_y0 % 8 == 0`, with `rctx.src` covering
/// `[y0.saturating_sub(halo), (y1 + halo).min(h))`.
#[cfg(not(target_arch = "wasm32"))]
fn restore_and_pack_band(
    rctx: &RestoreCtx<'_>,
    y0: usize,
    y1: usize,
    scratch: &mut [f32],
    out: &mut [u8],
) {
    let (w, h, bw, stride) = (rctx.w, rctx.h, rctx.bw, rctx.src_stride);
    let row_bytes = w * rctx.pack.bpp;
    let simd = rctx.pack.simd;
    let nst = rctx.plan.count;

    if nst == 0 {
        for gy in y0..y1 {
            let so = (gy - rctx.buf_y0) * stride;
            let oo = (gy - y0) * row_bytes;
            let arow = rctx.alpha.map(|a| &a[gy * w..(gy + 1) * w]);
            rctx.pack.pack_span(
                [
                    &rctx.src[0][so..so + w],
                    &rctx.src[1][so..so + w],
                    &rctx.src[2][so..so + w],
                ],
                arow,
                &mut out[oo..oo + row_bytes],
            );
        }
        return;
    }

    let (row_buf, rest_buf) = scratch.split_at_mut(3 * stride);
    let (rb0, rb_rest) = row_buf.split_at_mut(stride);
    let (rb1, rb2) = rb_rest.split_at_mut(stride);

    if nst == 1 {
        match rctx.plan.stages[0] {
            RestStage::Gab => {
                for gy in y0..y1 {
                    run_gab_row_from_src(rctx, gy, [rb0, rb1, rb2]);
                    let oo = (gy - y0) * row_bytes;
                    let arow = rctx.alpha.map(|a| &a[gy * w..(gy + 1) * w]);
                    rctx.pack.pack_span(
                        [&rb0[..w], &rb1[..w], &rb2[..w]],
                        arow,
                        &mut out[oo..oo + row_bytes],
                    );
                }
            }
            RestStage::Epf(kind) => {
                let mut cfg = EpfPassCfg::new((w, h, bw), rctx.rf, kind, simd);
                cfg.stride = stride;
                cfg.buf_y0 = rctx.buf_y0;
                for gy in y0..y1 {
                    let by = gy >> 3;
                    let srow = &rctx.sigma[by * bw..(by + 1) * bw];
                    epf_row(rctx.src, [rb0, rb1, rb2], srow, gy, cfg);
                    let oo = (gy - y0) * row_bytes;
                    let arow = rctx.alpha.map(|a| &a[gy * w..(gy + 1) * w]);
                    rctx.pack.pack_span(
                        [&rb0[..w], &rb1[..w], &rb2[..w]],
                        arow,
                        &mut out[oo..oo + row_bytes],
                    );
                }
            }
        }
        return;
    }

    let plane_len = REST_BUF_ROWS * stride;
    let buf_elems = 3 * (plane_len + PLANE_STAGGER);
    let mut rem_r = [0usize; 4];
    for (s, slot) in rem_r.iter_mut().enumerate().take(nst) {
        *slot = rctx.plan.stages[s + 1..nst]
            .iter()
            .map(|st| st.radius())
            .sum();
    }
    let shift_overlap = |buf: &mut [f32],
                         prev: (usize, usize),
                         prev_base: isize,
                         base_gy: isize,
                         gy_lo: usize,
                         gy_hi: usize|
     -> usize {
        let (p_lo, p_hi) = prev;
        if p_hi > gy_lo && p_lo <= gy_lo {
            let keep_hi = p_hi.min(gy_hi);
            let src_ly = (gy_lo as isize - prev_base) as usize;
            let dst_ly = (gy_lo as isize - base_gy) as usize;
            if src_ly != dst_ly {
                let len = (keep_hi - gy_lo) * stride;
                let so = src_ly * stride;
                let doff = dst_ly * stride;
                for p in split_staggered_3_mut(buf, plane_len) {
                    p.copy_within(so..so + len, doff);
                }
            }
            keep_hi
        } else {
            gy_lo
        }
    };

    let mut prev_valid = [(0usize, 0usize); 3];
    let mut prev_base_gy = 0isize;
    let mut y_cur = y0;
    while y_cur < y1 {
        let anchor = y_cur & !7;
        let off = y_cur - anchor;
        let bh = (REST_SUB_H - off).min(y1 - y_cur);
        let base_gy = anchor as isize - REST_TOP_PAD as isize;

        // Stage 0: carry overlapping halo rows forward, then read new rows from `rctx.src`.
        let r0 = rem_r[0];
        let want_lo0 = y_cur as isize - r0 as isize;
        let want_hi0 = (y_cur + bh + r0) as isize;
        let gy_lo0 = y_cur.saturating_sub(r0);
        let gy_hi0 = (y_cur + bh + r0).min(h);
        {
            let buf0 = &mut rest_buf[..buf_elems];
            let comp_lo0 =
                shift_overlap(buf0, prev_valid[0], prev_base_gy, base_gy, gy_lo0, gy_hi0);
            let [d0, d1, d2] = split_staggered_3_mut(buf0, plane_len);
            match rctx.plan.stages[0] {
                RestStage::Gab => {
                    for gy in comp_lo0..gy_hi0 {
                        let lo = (gy as isize - base_gy) as usize * stride;
                        run_gab_row_from_src(
                            rctx,
                            gy,
                            [
                                &mut d0[lo..lo + stride],
                                &mut d1[lo..lo + stride],
                                &mut d2[lo..lo + stride],
                            ],
                        );
                    }
                }
                RestStage::Epf(kind) => {
                    let mut cfg = EpfPassCfg::new((w, h, bw), rctx.rf, kind, simd);
                    cfg.stride = stride;
                    cfg.buf_y0 = rctx.buf_y0;
                    for gy in comp_lo0..gy_hi0 {
                        let lo = (gy as isize - base_gy) as usize * stride;
                        let by = gy >> 3;
                        let srow = &rctx.sigma[by * bw..(by + 1) * bw];
                        epf_row(
                            rctx.src,
                            [
                                &mut d0[lo..lo + stride],
                                &mut d1[lo..lo + stride],
                                &mut d2[lo..lo + stride],
                            ],
                            srow,
                            gy,
                            cfg,
                        );
                    }
                }
            }
            mirror_fill_buf(
                buf0,
                stride,
                w,
                h,
                base_gy,
                (want_lo0, gy_lo0, gy_hi0, want_hi0),
            );
            prev_valid[0] = (gy_lo0, gy_hi0);
        }

        // Intermediate EPF stages: dedicated per-stage ring slice avoids halo recomputation.
        for (s, &st) in rctx.plan.stages.iter().enumerate().take(nst - 1).skip(1) {
            let RestStage::Epf(kind) = st else { continue };
            let r = rem_r[s];
            let want_lo = y_cur as isize - r as isize;
            let want_hi = (y_cur + bh + r) as isize;
            let gy_lo = y_cur.saturating_sub(r);
            let gy_hi = (y_cur + bh + r).min(h);
            let (before, after) = rest_buf.split_at_mut(s * buf_elems);
            let src_buf = &before[(s - 1) * buf_elems..s * buf_elems];
            let dst_buf = &mut after[..buf_elems];
            let comp_lo =
                shift_overlap(dst_buf, prev_valid[s], prev_base_gy, base_gy, gy_lo, gy_hi);
            let mut cfg = EpfPassCfg::new((w, REST_BUF_ROWS, bw), rctx.rf, kind, simd);
            cfg.stride = stride;
            {
                let sp = split_staggered_3(src_buf, plane_len);
                let [d0, d1, d2] = split_staggered_3_mut(dst_buf, plane_len);
                for gy in comp_lo..gy_hi {
                    let ly = (gy as isize - base_gy) as usize;
                    let lo = ly * stride;
                    let by = gy >> 3;
                    let srow = &rctx.sigma[by * bw..(by + 1) * bw];
                    epf_row(
                        sp,
                        [
                            &mut d0[lo..lo + stride],
                            &mut d1[lo..lo + stride],
                            &mut d2[lo..lo + stride],
                        ],
                        srow,
                        ly,
                        cfg,
                    );
                }
            }
            mirror_fill_buf(
                dst_buf,
                stride,
                w,
                h,
                base_gy,
                (want_lo, gy_lo, gy_hi, want_hi),
            );
            prev_valid[s] = (gy_lo, gy_hi);
        }

        // Final EPF stage: write one hot row into `row_buf` and pack immediately.
        if let RestStage::Epf(kind) = rctx.plan.stages[nst - 1] {
            let mut cfg = EpfPassCfg::new((w, REST_BUF_ROWS, bw), rctx.rf, kind, simd);
            cfg.stride = stride;
            let last_off = (nst - 2) * buf_elems;
            let sp = split_staggered_3(&rest_buf[last_off..last_off + buf_elems], plane_len);
            for gy in y_cur..y_cur + bh {
                let ly = (gy as isize - base_gy) as usize;
                let by = gy >> 3;
                let srow = &rctx.sigma[by * bw..(by + 1) * bw];
                epf_row(sp, [rb0, rb1, rb2], srow, ly, cfg);
                let oo = (gy - y0) * row_bytes;
                let arow = rctx.alpha.map(|a| &a[gy * w..(gy + 1) * w]);
                rctx.pack.pack_span(
                    [&rb0[..w], &rb1[..w], &rb2[..w]],
                    arow,
                    &mut out[oo..oo + row_bytes],
                );
            }
        }
        prev_base_gy = base_gy;
        y_cur += bh;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn restore_and_pack_range(
    rctx: &RestoreCtx<'_>,
    y0: usize,
    y1: usize,
    scratch: &mut [f32],
    out: &mut [u8],
    workers: usize,
    exec: Option<&super::JxlBandExecutor<'_>>,
) -> ImgResult<()> {
    let out_h = y1 - y0;
    if out_h == 0 {
        return Ok(());
    }
    let slot_elems = rctx.plan.scratch_elems(rctx.src_stride);
    let active_w = workers.min(out_h / 16);
    let Some(exec) = exec.filter(|_| active_w >= 2) else {
        restore_and_pack_band(rctx, y0, y1, &mut scratch[..slot_elems], out);
        return Ok(());
    };
    let row_bytes = rctx.w * rctx.pack.bpp;
    // Dynamic 16..=64-row bands balance EPF sigma-skip skew while amortizing halo overlap.
    let band_h = out_h.div_ceil(active_w * 2).clamp(16, 64);
    let out_slots: Vec<Mutex<&mut [u8]>> =
        out.chunks_mut(band_h * row_bytes).map(Mutex::new).collect();
    let n_bands = out_slots.len();
    let next_band = AtomicUsize::new(0);
    let done_bands = AtomicUsize::new(0);
    let use_w = active_w.min(n_bands);
    let mut worker_bufs: Vec<&mut [f32]> = scratch[..use_w * slot_elems]
        .chunks_exact_mut(slot_elems)
        .collect();
    exec(&mut worker_bufs, &|_slot, wbuf| {
        if wbuf.len() < slot_elems {
            return Err(ImgError::malformed(
                "JXL band executor passed undersized restoration scratch",
                None,
            ));
        }
        loop {
            let bi = next_band.fetch_add(1, Ordering::Relaxed);
            if bi >= n_bands {
                break;
            }
            let by0 = y0 + bi * band_h;
            let by1 = (by0 + band_h).min(y1);
            let mut dst = out_slots[bi].lock().map_err(lock_err)?;
            restore_and_pack_band(rctx, by0, by1, wbuf, &mut dst);
            done_bands.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    })?;
    if done_bands.load(Ordering::Relaxed) != n_bands {
        return Err(ImgError::malformed(
            "JXL band executor did not complete all restoration bands",
            None,
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
struct LfGroupRaw {
    extra_prec: u32,
    lf_ch: Vec<Channel>,
    lf_off: u64,
    nb_blocks: usize,
    hf_ch: Vec<Channel>,
    hf_off: u64,
    delta_total: u64,
    delta_pal: u64,
}

#[cfg(not(target_arch = "wasm32"))]
struct LfParCtx<'a> {
    fh: &'a FrameHeader,
    sections: &'a [&'a [u8]],
    params: &'a LfGlobalParams,
    budget: &'a ResourceBudget,
    workers: usize,
    per_worker_live: u64,
    exec: &'a super::JxlBandExecutor<'a>,
}

#[cfg(not(target_arch = "wasm32"))]
fn split_lf_worker_budget(
    budget: &ResourceBudget,
    per_worker_live: u64,
    init_total: u64,
    count: usize,
) -> ResourceBudget {
    let mut wb = budget.clone();
    wb.max_live_bytes = per_worker_live.min(budget.max_live_bytes);
    // Split remaining cumulative budget across the `count` concurrent workers so
    // `init_total + sum(delta_total_i) <= budget.max_total_bytes` even before
    // `merge_aux_budget` runs; tight asymmetric splits retry sequentially.
    let rem_total = budget.max_total_bytes.saturating_sub(init_total);
    let share = rem_total / (count.max(1) as u64);
    wb.max_total_bytes = init_total.saturating_add(share).min(budget.max_total_bytes);
    wb
}

#[cfg(not(target_arch = "wasm32"))]
fn narrow_hf_worker_budget(wb: &ResourceBudget, lf_ch: &[Channel], dt0: u64) -> ResourceBudget {
    let lf_bytes: u64 = lf_ch
        .iter()
        .map(|c| (c.data.capacity() as u64).saturating_mul(4))
        .fold(0u64, u64::saturating_add);
    let mut wb_hf = wb.clone();
    wb_hf.max_live_bytes = wb.max_live_bytes.saturating_sub(lf_bytes);
    wb_hf.max_total_bytes = wb.max_total_bytes.saturating_sub(dt0);
    wb_hf
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_lf_groups_parallel(
    lctx: &LfParCtx<'_>,
    mod_state: &mut ModularFrameState<'_>,
    meta: &mut VarDctMeta,
) -> ImgResult<()> {
    let fh = lctx.fh;
    let (bw, bh) = (meta.bw, meta.bh);
    let mut tokens = vec![0.0f32; lctx.workers];
    let mut lg_base = 0usize;
    while lg_base < fh.num_lf_groups {
        let count = lctx.workers.min(fh.num_lf_groups - lg_base);
        if count == 1 {
            let mut br = BitReader::new(lctx.sections[1 + lg_base]);
            decode_lf_group(&mut br, fh, lg_base, lctx.params, mod_state, meta)?;
            lg_base += 1;
            continue;
        }
        let wb = split_lf_worker_budget(
            lctx.budget,
            lctx.per_worker_live,
            mod_state.total_alloc_bytes(),
            count,
        );
        let slots: Vec<Mutex<Option<LfGroupRaw>>> = (0..count).map(|_| Mutex::new(None)).collect();
        let ms_ref = &*mod_state;
        let mut bands: Vec<&mut [f32]> = tokens[..count]
            .as_chunks_mut::<1>()
            .0
            .iter_mut()
            .map(<[f32; 1]>::as_mut_slice)
            .collect();
        let res = (lctx.exec)(&mut bands, &|slot, _| {
            if slot >= count {
                return Err(ImgError::malformed_bounds(
                    "JXL band executor passed out-of-range LFGroup index",
                    None,
                    count as u64,
                    slot as u64,
                ));
            }
            let lg = lg_base + slot;
            let (_, _, lg_bw, lg_bh) = lf_group_rect(fh, lg, bw, bh);
            let mut br = BitReader::new(lctx.sections[1 + lg]);
            let extra_prec = br.read_bits(2)?;
            let lf_subs = vec![
                Channel::meta(lg_bw, lg_bh, 0, 0),
                Channel::meta(lg_bw, lg_bh, 0, 0),
                Channel::meta(lg_bw, lg_bh, 0, 0),
            ];
            let (lf_ch, dt0, dp0) =
                ms_ref.decode_aux_substream_shared(&mut br, (1 + lg) as i32, lf_subs, &wb)?;
            let lf_off = br.byte_offset() as u64;
            let wb_hf = narrow_hf_worker_budget(&wb, &lf_ch, dt0);
            let nb_blocks = read_hf_meta_nb_blocks(&mut br, lg_bw * lg_bh)?;
            let ltw = lg_bw.div_ceil(8);
            let lth = lg_bh.div_ceil(8);
            let hf_subs = vec![
                Channel::meta(ltw, lth, 0, 0),
                Channel::meta(ltw, lth, 0, 0),
                Channel::meta(nb_blocks, 2, 0, 0),
                Channel::meta(lg_bw, lg_bh, 0, 0),
            ];
            let stream_id = (1 + 2 * fh.num_lf_groups + lg) as i32;
            let (hf_ch, dt1, dp1) =
                ms_ref.decode_aux_substream_shared(&mut br, stream_id, hf_subs, &wb_hf)?;
            let hf_off = br.byte_offset() as u64;
            *slots[slot].lock().map_err(lock_err)? = Some(LfGroupRaw {
                extra_prec,
                lf_ch,
                lf_off,
                nb_blocks,
                hf_ch,
                hf_off,
                delta_total: dt0
                    .checked_add(dt1)
                    .ok_or_else(|| ImgError::overflow("jxl_lf_total_bytes", None, None))?,
                delta_pal: dp0
                    .checked_add(dp1)
                    .ok_or_else(|| ImgError::overflow("jxl_lf_palette_bytes", None, None))?,
            });
            Ok(())
        });
        match res {
            Ok(()) => {
                for (slot, cell) in slots.into_iter().enumerate() {
                    let lg = lg_base + slot;
                    let raw = cell.into_inner().map_err(lock_err)?.ok_or_else(|| {
                        ImgError::malformed("JXL band executor skipped an LFGroup slot", None)
                    })?;
                    mod_state.merge_aux_budget(raw.delta_total, raw.delta_pal)?;
                    let rect = lf_group_rect(fh, lg, bw, bh);
                    apply_lf_coeffs(
                        &raw.lf_ch,
                        raw.extra_prec,
                        rect,
                        raw.lf_off,
                        lctx.params,
                        meta,
                    )?;
                    apply_hf_meta(&raw.hf_ch, raw.nb_blocks, rect, raw.hf_off, meta)?;
                }
            }
            Err(ImgError::BudgetExceeded { .. }) => {
                // Retry sequentially under the full unsplit frame budget before failing.
                drop(slots);
                for lg in lg_base..lg_base + count {
                    let mut br = BitReader::new(lctx.sections[1 + lg]);
                    decode_lf_group(&mut br, fh, lg, lctx.params, mod_state, meta)?;
                }
            }
            Err(e) => return Err(e),
        }
        lg_base += count;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
struct PassGroupJob<'a> {
    fh: &'a FrameHeader,
    sections: &'a [&'a [u8]],
    pass_base_sec: usize,
    gctx: &'a GroupDecodeCtx<'a>,
    hfg: &'a HfGlobal,
    dq: &'a DequantCache,
    tile_stride: usize,
    tile_elems: usize,
    dst_stride: usize,
    dst_y0: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_one_group(
    job: &PassGroupJob<'_>,
    g: usize,
    sc: &mut GroupScratch,
    target: &mut PlaneTarget<'_>,
) -> ImgResult<()> {
    let fh = job.fh;
    let ngx = fh.num_groups_x as usize;
    let meta = job.gctx.meta;
    let gx0 = (g % ngx) * GROUP_BLOCKS;
    let gy0 = (g / ngx) * GROUP_BLOCKS;
    let gbw = GROUP_BLOCKS.min(meta.bw - gx0);
    let gbh = GROUP_BLOCKS.min(meta.bh - gy0);
    let multi = fh.num_passes > 1;
    let _ = sc.prepare_group(meta, (gx0, gy0, gbw, gbh), multi, job.gctx.budget)?;
    if !multi {
        let mut br = BitReader::new(job.sections[job.pass_base_sec + g]);
        decode_group_pass_single(&mut br, job.gctx, job.hfg, job.dq, (gx0, gy0), sc, target)
    } else {
        for p in 0..fh.num_passes {
            let mut br = BitReader::new(job.sections[job.pass_base_sec + p * fh.num_groups + g]);
            decode_group_pass_accum(
                &mut br,
                job.gctx,
                job.hfg,
                p,
                fh.min_shift[p],
                (gx0, gy0),
                sc,
            )?;
        }
        dequant_and_reconstruct_group(job.gctx, job.dq, (gx0, gy0), sc, target)
    }
}

/// Decode `g_range` across `workers` in a single dynamic work-stealing dispatch, reusing
/// each worker's `GroupScratch` and tile buffer and scattering rows into `dst_planes` in
/// parallel through fine-grained 32-row mutexes (zero `unsafe`, zero per-batch barriers).
#[cfg(not(target_arch = "wasm32"))]
fn decode_groups_parallel(
    job: &PassGroupJob<'_>,
    g_range: core::ops::Range<usize>,
    scratches: &[Mutex<GroupScratch>],
    tile_buf: &mut [f32],
    dst_planes: [&mut [f32]; 3],
    exec: &super::JxlBandExecutor<'_>,
) -> ImgResult<()> {
    let total = g_range.len();
    let workers = scratches.len().min(total);
    let ngx = job.fh.num_groups_x as usize;
    let (w, h) = (job.gctx.w, job.gctx.h);
    let (bw, bh) = (job.gctx.meta.bw, job.gctx.meta.bh);
    let dst_stride = job.dst_stride;
    let lock_elems = STRIP_LOCK_ROWS * dst_stride;
    let [p0, p1, p2] = dst_planes;
    let row_locks: [Vec<Mutex<&mut [f32]>>; 3] = [
        p0.chunks_mut(lock_elems).map(Mutex::new).collect(),
        p1.chunks_mut(lock_elems).map(Mutex::new).collect(),
        p2.chunks_mut(lock_elems).map(Mutex::new).collect(),
    ];
    let next_g = AtomicUsize::new(g_range.start);
    let done_g = AtomicUsize::new(0);
    let mut bands: Vec<&mut [f32]> = tile_buf[..workers * job.tile_elems]
        .chunks_exact_mut(job.tile_elems)
        .collect();
    exec(&mut bands, &|slot, band| {
        if slot >= workers {
            return Err(ImgError::malformed_bounds(
                "JXL band executor passed out-of-range group worker index",
                None,
                workers as u64,
                slot as u64,
            ));
        }
        if band.len() < job.tile_elems {
            return Err(ImgError::malformed(
                "JXL band executor passed undersized group tile buffer",
                None,
            ));
        }
        let mut sc = scratches[slot].lock().map_err(lock_err)?;
        loop {
            let g = next_g.fetch_add(1, Ordering::Relaxed);
            if g >= g_range.end {
                break;
            }
            let gx0 = (g % ngx) * GROUP_BLOCKS;
            let gy0 = (g / ngx) * GROUP_BLOCKS;
            let ox = gx0 * 8;
            let oy = gy0 * 8;
            let gpw = (GROUP_BLOCKS.min(bw - gx0) * 8).min(w - ox);
            let gph = (GROUP_BLOCKS.min(bh - gy0) * 8).min(h - oy);
            let ts = job.tile_stride;
            let tplane = ts * gph;
            {
                let (t0, rest) = band[..3 * tplane].split_at_mut(tplane);
                let (t1, t2) = rest.split_at_mut(tplane);
                let mut target = PlaneTarget {
                    planes: [t0, t1, t2],
                    stride: ts,
                    origin_x: ox,
                    origin_y: oy,
                };
                decode_one_group(job, g, &mut sc, &mut target)?;
            }
            let local_oy = oy - job.dst_y0;
            for (c, locks) in row_locks.iter().enumerate() {
                let tp = &band[c * tplane..(c + 1) * tplane];
                let mut y = 0usize;
                while y < gph {
                    let ly = local_oy + y;
                    let li = ly / STRIP_LOCK_ROWS;
                    let in_off = ly % STRIP_LOCK_ROWS;
                    let take = (STRIP_LOCK_ROWS - in_off).min(gph - y);
                    {
                        let mut sub = locks[li].lock().map_err(lock_err)?;
                        for r in 0..take {
                            let drow = (in_off + r) * dst_stride + ox;
                            let srow = (y + r) * ts;
                            sub[drow..drow + gpw].copy_from_slice(&tp[srow..srow + gpw]);
                        }
                    }
                    y += take;
                }
            }
            done_g.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    })?;
    if done_g.load(Ordering::Relaxed) != total {
        return Err(ImgError::malformed(
            "JXL band executor did not complete all PassGroups",
            None,
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
struct StreamPlan {
    stride: usize,
    keep: usize,
    chunk_gy: usize,
    strip_rows: usize,
    tile_stride: usize,
    tile_elems: usize,
    pg_workers: usize,
    rest_workers: usize,
    shared_elems: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct StreamPlanInput<'a> {
    w: usize,
    h: usize,
    ngx: usize,
    ngy: usize,
    num_groups: usize,
    fixed_live: u64,
    worker_scratch: u64,
    lz77_reserve: u64,
    max_workers: usize,
    has_exec: bool,
    plan: &'a RestPlan,
    budget: &'a ResourceBudget,
}

#[cfg(not(target_arch = "wasm32"))]
fn choose_stream_plan(inp: &StreamPlanInput<'_>) -> Option<StreamPlan> {
    let stride = padded_stride(inp.w);
    let keep = if inp.plan.halo == 0 { 0 } else { 16 };
    let rest_slot_elems = inp.plan.scratch_elems(stride);
    let rest_slot_bytes = (rest_slot_elems as u64).checked_mul(4)?;
    let max_gpw = inp.w.min(GROUP_BLOCKS * 8);
    let max_gph = inp.h.min(GROUP_BLOCKS * 8);
    let tile_stride = if max_gpw == 256 { 272 } else { max_gpw };
    let tile_elems = 3usize.checked_mul(tile_stride)?.checked_mul(max_gph)?;
    let tile_bytes = (tile_elems as u64).checked_mul(4)?;
    let sc_bytes = inp.worker_scratch.saturating_add(inp.lz77_reserve);
    let limit = inp.budget.max_live_bytes;
    let want_w = if inp.has_exec && inp.max_workers > 1 {
        inp.max_workers.min(64)
    } else {
        1
    };
    let pref_cgy = if want_w > 1 {
        (3 * want_w).div_ceil(inp.ngx).clamp(1, 4).min(inp.ngy)
    } else {
        1
    };
    let candidates = if pref_cgy > 1 { [pref_cgy, 1] } else { [1, 1] };
    for (ci, cgy) in candidates.into_iter().enumerate() {
        if ci == 1 && pref_cgy == 1 {
            break;
        }
        let chunk_px_h = (cgy * GROUP_BLOCKS * 8).min(inp.h);
        let strip_rows = keep + chunk_px_h;
        let plane_span = strip_rows.checked_mul(stride)?.checked_add(PLANE_STAGGER)?;
        let strip_bytes = (plane_span as u64).checked_mul(12)?;
        let base = inp.fixed_live.checked_add(strip_bytes)?;
        if base > limit {
            continue;
        }
        let avail = limit - base;
        let chunk_groups = (cgy * inp.ngx).min(inp.num_groups);
        let pg_workers = if want_w > 1 && chunk_groups > 1 {
            let per_pg = tile_bytes.saturating_add(sc_bytes);
            let cap = avail
                .checked_div(per_pg)
                .map_or(0, |q| usize::try_from(q).unwrap_or(usize::MAX));
            let w = want_w.min(chunk_groups).min(cap);
            if w >= 2 { w } else { 1 }
        } else {
            1
        };
        let retained_sc = (pg_workers as u64).saturating_mul(sc_bytes);
        if retained_sc > avail {
            continue;
        }
        let rest_avail = avail - retained_sc;
        let rest_cap = rest_avail
            .checked_div(rest_slot_bytes)
            .map_or(0, |q| usize::try_from(q).unwrap_or(usize::MAX));
        if rest_cap == 0 {
            continue;
        }
        let rest_workers = if want_w > 1 {
            want_w.min(inp.h / 16).min(rest_cap).max(1)
        } else {
            1
        };
        let pg_elems = if pg_workers >= 2 {
            pg_workers.checked_mul(tile_elems)?
        } else {
            0
        };
        let rest_elems = rest_workers.checked_mul(rest_slot_elems)?;
        let shared_elems = pg_elems.max(rest_elems);
        let total = base
            .checked_add(retained_sc)?
            .checked_add((shared_elems as u64).checked_mul(4)?)?;
        if inp.budget.check_alloc_bytes(total).is_ok() {
            return Some(StreamPlan {
                stride,
                keep,
                chunk_gy: cgy,
                strip_rows,
                tile_stride,
                tile_elems,
                pg_workers,
                rest_workers,
                shared_elems,
            });
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
struct StreamRun<'a> {
    fh: &'a FrameHeader,
    sections: &'a [&'a [u8]],
    pass_base_sec: usize,
    gctx: &'a GroupDecodeCtx<'a>,
    hfg: &'a HfGlobal,
    dq: &'a DequantCache,
    rest_plan: &'a RestPlan,
    sp: StreamPlan,
    sigma: &'a [f32],
    alpha: Option<&'a [i32]>,
    pack: &'a PackCtx<'a>,
    max_gb: usize,
    max_block_coeffs: usize,
    out_bytes: usize,
    exec: Option<&'a super::JxlBandExecutor<'a>>,
}

#[cfg(not(target_arch = "wasm32"))]
fn run_vardct_streaming(sr: &StreamRun<'_>) -> ImgResult<Vec<u8>> {
    let sp = &sr.sp;
    let budget = sr.gctx.budget;
    let (w, h) = (sr.gctx.w, sr.gctx.h);
    let (bw, bh) = (sr.gctx.meta.bw, sr.gctx.meta.bh);
    let ngx = sr.fh.num_groups_x as usize;
    let ngy = bh.div_ceil(GROUP_BLOCKS);
    let stride = sp.stride;
    let plane_len = sp.strip_rows * stride;
    let mut strip_buf = try_alloc_filled(3 * (plane_len + PLANE_STAGGER), 0.0f32, budget)?;
    let mut shared_buf = try_alloc_filled(sp.shared_elems, 0.0f32, budget)?;
    let mut out = try_alloc_filled(sr.out_bytes, 0u8, budget)?;
    let mut scratches: Vec<Mutex<GroupScratch>> = Vec::with_capacity(sp.pg_workers);
    for _ in 0..sp.pg_workers {
        scratches.push(Mutex::new(GroupScratch::new(
            sr.max_gb,
            sr.max_block_coeffs,
            budget,
        )?));
    }
    let row_bytes = w * sr.pack.bpp;
    let halo = sr.rest_plan.halo;
    let mut gy0 = 0usize;
    while gy0 < ngy {
        let gy1 = (gy0 + sp.chunk_gy).min(ngy);
        let y_dec_start = gy0 * GROUP_BLOCKS * 8;
        let y_dec_end = (gy1 * GROUP_BLOCKS * 8).min(h);
        let buf_y0 = if gy0 == 0 { 0 } else { y_dec_start - sp.keep };
        let g_start = gy0 * ngx;
        let g_end = (gy1 * ngx).min(sr.fh.num_groups);
        let job = PassGroupJob {
            fh: sr.fh,
            sections: sr.sections,
            pass_base_sec: sr.pass_base_sec,
            gctx: sr.gctx,
            hfg: sr.hfg,
            dq: sr.dq,
            tile_stride: sp.tile_stride,
            tile_elems: sp.tile_elems,
            dst_stride: stride,
            dst_y0: y_dec_start,
        };
        {
            let [p0, p1, p2] = split_staggered_3_mut(&mut strip_buf, plane_len);
            let new_off = (y_dec_start - buf_y0) * stride;
            let new_end = (y_dec_end - buf_y0) * stride;
            if let Some(exec) = sr.exec
                && sp.pg_workers >= 2
                && g_end - g_start > 1
            {
                decode_groups_parallel(
                    &job,
                    g_start..g_end,
                    &scratches,
                    &mut shared_buf,
                    [
                        &mut p0[new_off..new_end],
                        &mut p1[new_off..new_end],
                        &mut p2[new_off..new_end],
                    ],
                    exec,
                )?;
            } else {
                let mut sc = scratches[0].lock().map_err(lock_err)?;
                let mut target = PlaneTarget {
                    planes: [p0, p1, p2],
                    stride,
                    origin_x: 0,
                    origin_y: buf_y0,
                };
                for g in g_start..g_end {
                    decode_one_group(&job, g, &mut sc, &mut target)?;
                }
            }
        }

        let y_out_start = if gy0 == 0 { 0 } else { y_dec_start - halo };
        let y_out_end = if y_dec_end == h { h } else { y_dec_end - halo };
        {
            let src = split_staggered_3(&strip_buf, plane_len);
            let rctx = RestoreCtx {
                src,
                src_stride: stride,
                buf_y0,
                w,
                h,
                bw,
                rf: &sr.fh.restoration,
                plan: sr.rest_plan,
                sigma: sr.sigma,
                alpha: sr.alpha,
                pack: sr.pack,
            };
            restore_and_pack_range(
                &rctx,
                y_out_start,
                y_out_end,
                &mut shared_buf,
                &mut out[y_out_start * row_bytes..y_out_end * row_bytes],
                sp.rest_workers,
                sr.exec,
            )?;
        }

        if y_dec_end < h && sp.keep > 0 {
            let copy_src = (y_dec_end - sp.keep - buf_y0) * stride;
            let copy_end = (y_dec_end - buf_y0) * stride;
            for p in split_staggered_3_mut(&mut strip_buf, plane_len) {
                p.copy_within(copy_src..copy_end, 0);
            }
        }
        gy0 = gy1;
    }
    Ok(out)
}

fn build_epf_sigma(
    meta: &VarDctMeta,
    rf: &RestorationFilter,
    inv_global_scale: f32,
    nb: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<f32>> {
    let mut sigma = try_alloc_filled(nb, 0.0f32, budget)?;
    let qmul = inv_global_scale * rf.epf_quant_mul;
    for (i, slot) in sigma.iter_mut().enumerate() {
        let s = rf.epf_sharp_lut[usize::from(meta.sharpness[i]) & 7];
        *slot = (qmul / (meta.raw_quant[i] as f32)) * s;
    }
    Ok(sigma)
}

fn extract_alpha(
    extra: &[Channel],
    alpha_ec_idx: Option<usize>,
    npx: usize,
) -> ImgResult<Option<&[i32]>> {
    let Some(ai) = alpha_ec_idx else {
        return Ok(None);
    };
    let ach = extra
        .get(ai)
        .ok_or_else(|| ImgError::malformed("JXL decoded alpha channel missing", None))?;
    if ach.data.len() != npx {
        return Err(ImgError::malformed(
            "JXL decoded alpha length mismatch",
            None,
        ));
    }
    Ok(Some(ach.data.as_slice()))
}

/// Execution options for [`decode_vardct_frame`].
pub(super) struct VarDctDecodeOpts<'a> {
    pub(super) alpha_ec_idx: Option<usize>,
    pub(super) out_bytes: usize,
    pub(super) compressed_bytes: u64,
    pub(super) simd: bool,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) max_workers: usize,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) executor: Option<&'a super::JxlBandExecutor<'a>>,
    #[cfg(target_arch = "wasm32")]
    pub(super) _marker: core::marker::PhantomData<&'a ()>,
}

/// Decode a complete ISO/IEC 18181-1 VarDCT frame into interleaved `u8`/`u16`
/// output bytes (with strict [`ResourceBudget`] pre-allocation checks).
pub(super) fn decode_vardct_frame(
    hdr: &CodestreamHeader,
    fh: &FrameHeader,
    sections: &[&[u8]],
    opts: VarDctDecodeOpts<'_>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let alpha_ec_idx = opts.alpha_ec_idx;
    let out_bytes = opts.out_bytes;
    let compressed_bytes = opts.compressed_bytes;
    let simd = cfg!(feature = "simd") && opts.simd;
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let npx = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("jxl_vardct_px", None, None))?;
    let bw = w.div_ceil(8);
    let bh = h.div_ceil(8);
    let nb = bw
        .checked_mul(bh)
        .ok_or_else(|| ImgError::overflow("jxl_vardct_blocks", None, None))?;

    // Up-front peak working-set check: 3 f32 XYB planes + LF/HF meta + extra channels
    // + restoration scratch (or output buffer).
    let plane_bytes = (npx as u64)
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("jxl_plane_bytes", None, None))?;
    let mut extra_bytes = 0u64;
    for ec in &hdr.extra_channels {
        let ds = ec.dim_shift.min(31);
        let div = 1u64 << ds;
        let ew = (w as u64).div_ceil(div);
        let eh = (h as u64).div_ceil(div);
        let eb = ew
            .checked_mul(eh)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| ImgError::overflow("jxl_extra_bytes", None, None))?;
        extra_bytes = extra_bytes
            .checked_add(eb)
            .ok_or_else(|| ImgError::overflow("jxl_extra_bytes", None, None))?;
    }
    let scratch_planes: u64 = if fh.restoration.epf_iters > 0 {
        3
    } else if fh.restoration.gab {
        1
    } else {
        0
    };
    let nt = (bw.div_ceil(8) as u64).saturating_mul(bh.div_ceil(8) as u64);
    let meta_bytes = (nb as u64)
        .saturating_mul(24)
        .saturating_add(nt.saturating_mul(8));
    let epf_sigma_bytes = if fh.restoration.epf_iters > 0 {
        (nb as u64).saturating_mul(4)
    } else {
        0
    };
    let base_bytes = plane_bytes
        .checked_mul(3)
        .and_then(|v| v.checked_add(meta_bytes))
        .and_then(|v| v.checked_add(extra_bytes))
        .ok_or_else(|| ImgError::overflow("jxl_vardct_peak", None, None))?;
    let scratch_bytes = plane_bytes
        .checked_mul(scratch_planes)
        .and_then(|v| v.checked_add(epf_sigma_bytes))
        .ok_or_else(|| ImgError::overflow("jxl_vardct_scratch", None, None))?
        .max(out_bytes as u64);
    let peak_bytes = base_bytes
        .checked_add(scratch_bytes)
        .ok_or_else(|| ImgError::overflow("jxl_vardct_peak", None, None))?;
    budget.check_alloc_bytes(peak_bytes)?;
    let mut decode_live = base_bytes;

    let single_section = fh.num_groups == 1 && fh.num_passes == 1;
    let mut single_br = BitReader::new(sections[0]);

    // 1. LfGlobal
    let lf_dequant = read_lf_dequant(&mut single_br)?;
    let global_scale = single_br.read_u32([(1, 11), (2049, 11), (4097, 12), (8193, 16)])?;
    let quant_lf = single_br.read_u32([(16, 0), (1, 5), (1, 8), (1, 16)])?;
    let inv_global_scale = 65_536.0 / (global_scale as f32);
    let inv_quant_lf = inv_global_scale / (quant_lf as f32);
    let lf_factor = [
        lf_dequant[0] * inv_quant_lf,
        lf_dequant[1] * inv_quant_lf,
        lf_dequant[2] * inv_quant_lf,
    ];
    let hbc = HfBlockCtx::read(&mut single_br, budget)?;
    charge_live(&mut decode_live, hbc.block_ctx_map.len() as u64, budget)?;
    let corr = LfChannelCorrelation::read(&mut single_br)?;
    let mut mod_state =
        ModularFrameState::read_global(&mut single_br, hdr, fh, 0, compressed_bytes, budget)?;
    let params = LfGlobalParams {
        inv_global_scale,
        lf_factor,
        hbc,
        corr,
    };

    // 2. LfGroups
    let mut meta = VarDctMeta::alloc(bw, bh, params.hbc.num_lf_ctxs > 1, budget)?;
    #[cfg(not(target_arch = "wasm32"))]
    let mut lf_done = false;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(exec) = opts.executor
        && !single_section
        && fh.num_lf_groups > 1
        && opts.max_workers > 1
        && !mod_state.has_lf_channels()
    {
        const MIN_LG_WORKER_BYTES: u64 = 8 * 1024 * 1024;
        let lg_avail = budget
            .max_live_bytes
            .saturating_sub(meta_bytes)
            .saturating_sub(mod_state.base_live_bytes())
            .saturating_sub(params.hbc.block_ctx_map.len() as u64);
        let lg_cap = usize::try_from(lg_avail / MIN_LG_WORKER_BYTES).unwrap_or(usize::MAX);
        let lg_workers = opts.max_workers.min(fh.num_lf_groups).min(lg_cap).min(64);
        if lg_workers >= 2 {
            let lctx = LfParCtx {
                fh,
                sections,
                params: &params,
                budget,
                workers: lg_workers,
                per_worker_live: lg_avail / lg_workers as u64,
                exec,
            };
            decode_lf_groups_parallel(&lctx, &mut mod_state, &mut meta)?;
            lf_done = true;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let lf_done = false;
    if !lf_done {
        for lg in 0..fh.num_lf_groups {
            if single_section {
                decode_lf_group(&mut single_br, fh, lg, &params, &mut mod_state, &mut meta)?;
            } else {
                let mut br = BitReader::new(sections[1 + lg]);
                decode_lf_group(&mut br, fh, lg, &params, &mut mod_state, &mut meta)?;
            }
        }
    }
    if (fh.flags & FLAG_SKIP_ADAPTIVE_LF_SMOOTHING) == 0 {
        adaptive_lf_smoothing(&mut meta.lf, bw, bh, lf_factor, budget)?;
    }

    // 3. HfGlobal
    let mut hfg = if single_section {
        HfGlobal::read(
            &mut single_br,
            fh,
            params.hbc.num_block_ctx,
            &mut decode_live,
            budget,
        )?
    } else {
        let mut br = BitReader::new(sections[1 + fh.num_lf_groups]);
        HfGlobal::read(
            &mut br,
            fh,
            params.hbc.num_block_ctx,
            &mut decode_live,
            budget,
        )?
    };
    // Ensure natural orders exist and pre-charge DequantCache + per-group scratch
    // for every AcStrategy actually referenced by the frame.
    let mut used_order_mask = 0u32;
    let mut used_qk_mask = 0u32;
    let mut dq_bytes = 0u64;
    let mut max_block_coeffs = 0u64;
    for &a in &meta.acs {
        if a < NUM_ACS as u8 {
            let info = ACS_TABLE[a as usize];
            used_order_mask |= 1u32 << info.order_id;
            let coeffs = 64 * u64::from(info.cx) * u64::from(info.cy);
            max_block_coeffs = max_block_coeffs.max(coeffs);
            let qk_bit = 1u32 << info.quant_kind;
            if (used_qk_mask & qk_bit) == 0 {
                used_qk_mask |= qk_bit;
                dq_bytes = dq_bytes.saturating_add(3 * coeffs * 4);
            }
        }
    }
    for o in 0..NUM_ORDERS {
        if (used_order_mask >> o) & 1 != 0 {
            hfg.ensure_nat_order(o, &mut decode_live, budget)?;
        }
    }
    let max_gb = bw.min(GROUP_BLOCKS) * bh.min(GROUP_BLOCKS);
    let blocks_bytes = (max_gb as u64).saturating_mul(core::mem::size_of::<GroupBlock>() as u64);
    let deq_bytes = max_block_coeffs.saturating_mul(3 * 4);
    let q_group_bytes = if fh.num_passes > 1 {
        (max_gb as u64).saturating_mul(64 * 3 * 4 + 1)
    } else {
        0
    };
    let worker_scratch = blocks_bytes
        .saturating_add(deq_bytes)
        .saturating_add(q_group_bytes);
    charge_live(
        &mut decode_live,
        dq_bytes.saturating_add(worker_scratch),
        budget,
    )?;
    let max_blk_usize = usize::try_from(max_block_coeffs)
        .map_err(|_| ImgError::overflow("jxl_max_block_coeffs", Some(max_block_coeffs), None))?;

    // 4. PassGroups -> XYB/RGB f32 planes (streaming padded strip for multi-group frames)
    let dct = DctTables::new();
    let bias = QuantBiasLut::new(&hdr.opsin);
    let mut dq_cache = DequantCache::new_default(fh.x_qm_scale, fh.b_qm_scale);
    for qk in 0..NUM_QUANT_KINDS {
        if (used_qk_mask >> qk) & 1 != 0 {
            let _ = dq_cache.get(qk, budget)?;
        }
    }
    let pass_base_sec = 1 + fh.num_lf_groups + 1;
    let ngx = fh.num_groups_x as usize;
    let rf = &fh.restoration;

    #[cfg(not(target_arch = "wasm32"))]
    let lz77_reserve = if hfg.passes.iter().any(|p| p.histograms.uses_lz77()) {
        (1u64 << 20) * 4
    } else {
        0
    };

    #[cfg(not(target_arch = "wasm32"))]
    if !single_section && !mod_state.has_pass_groups() && h >= 64 && npx >= 65_536 {
        let rest_plan = RestPlan::new(rf);
        let non_plane_live = decode_live
            .saturating_sub(plane_bytes * 3)
            .saturating_sub(worker_scratch);
        let fixed_live = non_plane_live
            .saturating_add(out_bytes as u64)
            .saturating_add(epf_sigma_bytes);
        let ngy = bh.div_ceil(GROUP_BLOCKS);
        let sp_in = StreamPlanInput {
            w,
            h,
            ngx,
            ngy,
            num_groups: fh.num_groups,
            fixed_live,
            worker_scratch,
            lz77_reserve,
            max_workers: opts.max_workers,
            has_exec: opts.executor.is_some(),
            plan: &rest_plan,
            budget,
        };
        if let Some(sp) = choose_stream_plan(&sp_in) {
            let extra = mod_state.finish()?;
            let alpha = extract_alpha(&extra, alpha_ec_idx, npx)?;
            let sigma = if rf.epf_iters > 0 {
                build_epf_sigma(&meta, rf, inv_global_scale, nb, budget)?
            } else {
                Vec::new()
            };
            let pack = PackCtx::new(hdr, alpha.is_some(), simd);
            let gctx = GroupDecodeCtx {
                hdr,
                params: &params,
                meta: &meta,
                dct: &dct,
                bias: &bias,
                budget,
                w,
                h,
                simd,
            };
            let sr = StreamRun {
                fh,
                sections,
                pass_base_sec,
                gctx: &gctx,
                hfg: &hfg,
                dq: &dq_cache,
                rest_plan: &rest_plan,
                sp,
                sigma: &sigma,
                alpha,
                pack: &pack,
                max_gb,
                max_block_coeffs: max_blk_usize,
                out_bytes,
                exec: opts.executor,
            };
            return run_vardct_streaming(&sr);
        }
    }

    let mut planes = [
        try_alloc_filled(npx, 0.0f32, budget)?,
        try_alloc_filled(npx, 0.0f32, budget)?,
        try_alloc_filled(npx, 0.0f32, budget)?,
    ];
    let gctx = GroupDecodeCtx {
        hdr,
        params: &params,
        meta: &meta,
        dct: &dct,
        bias: &bias,
        budget,
        w,
        h,
        simd,
    };

    #[cfg(not(target_arch = "wasm32"))]
    let mut decoded_parallel = false;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(exec) = opts.executor
        && !single_section
        && fh.num_groups > 1
        && opts.max_workers > 1
        && !mod_state.has_pass_groups()
    {
        let max_gpw = w.min(GROUP_BLOCKS * 8);
        let max_gph = h.min(GROUP_BLOCKS * 8);
        let tile_elems = 3 * max_gpw * max_gph;
        let tile_bytes = (tile_elems as u64).saturating_mul(4);
        let per_slot = tile_bytes
            .saturating_add(worker_scratch)
            .saturating_add(lz77_reserve);
        let avail = budget.max_live_bytes.saturating_sub(decode_live);
        let budget_cap = avail
            .checked_div(per_slot)
            .map_or(0, |q| usize::try_from(q).unwrap_or(usize::MAX));
        let workers = opts.max_workers.min(fh.num_groups).min(budget_cap).min(64);
        if workers >= 2 {
            let mut tile_buf = try_alloc_filled(workers * tile_elems, 0.0f32, budget)?;
            let mut scratches: Vec<Mutex<GroupScratch>> = Vec::with_capacity(workers);
            for _ in 0..workers {
                scratches.push(Mutex::new(GroupScratch::new(
                    max_gb,
                    max_blk_usize,
                    budget,
                )?));
            }
            let job = PassGroupJob {
                fh,
                sections,
                pass_base_sec,
                gctx: &gctx,
                hfg: &hfg,
                dq: &dq_cache,
                tile_stride: max_gpw,
                tile_elems,
                dst_stride: w,
                dst_y0: 0,
            };
            let [ref mut p0, ref mut p1, ref mut p2] = planes;
            decode_groups_parallel(
                &job,
                0..fh.num_groups,
                &scratches,
                &mut tile_buf,
                [p0.as_mut_slice(), p1.as_mut_slice(), p2.as_mut_slice()],
                exec,
            )?;
            decoded_parallel = true;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let decoded_parallel = false;

    if !decoded_parallel {
        let mut sc = GroupScratch::new(max_gb, max_blk_usize, budget)?;
        let [ref mut p0, ref mut p1, ref mut p2] = planes;
        let mut target = PlaneTarget {
            planes: [p0.as_mut_slice(), p1.as_mut_slice(), p2.as_mut_slice()],
            stride: w,
            origin_x: 0,
            origin_y: 0,
        };
        let multi = fh.num_passes > 1;
        for g in 0..fh.num_groups {
            let gx0 = (g % ngx) * GROUP_BLOCKS;
            let gy0 = (g / ngx) * GROUP_BLOCKS;
            let gbw = GROUP_BLOCKS.min(bw - gx0);
            let gbh = GROUP_BLOCKS.min(bh - gy0);
            let _ = sc.prepare_group(&meta, (gx0, gy0, gbw, gbh), multi, budget)?;
            if !multi {
                if single_section {
                    decode_group_pass_single(
                        &mut single_br,
                        &gctx,
                        &hfg,
                        &dq_cache,
                        (gx0, gy0),
                        &mut sc,
                        &mut target,
                    )?;
                    mod_state.decode_pass_group(&mut single_br, fh, 0, g)?;
                } else {
                    let mut br = BitReader::new(sections[pass_base_sec + g]);
                    decode_group_pass_single(
                        &mut br,
                        &gctx,
                        &hfg,
                        &dq_cache,
                        (gx0, gy0),
                        &mut sc,
                        &mut target,
                    )?;
                    mod_state.decode_pass_group(&mut br, fh, 0, g)?;
                }
            } else {
                for p in 0..fh.num_passes {
                    let mut br = BitReader::new(sections[pass_base_sec + p * fh.num_groups + g]);
                    decode_group_pass_accum(
                        &mut br,
                        &gctx,
                        &hfg,
                        p,
                        fh.min_shift[p],
                        (gx0, gy0),
                        &mut sc,
                    )?;
                    mod_state.decode_pass_group(&mut br, fh, p, g)?;
                }
                dequant_and_reconstruct_group(&gctx, &dq_cache, (gx0, gy0), &mut sc, &mut target)?;
            }
        }
    }

    // Free decode scratch before allocating restoration buffers.
    drop(hfg);
    drop(dq_cache);
    meta.lf = [Vec::new(), Vec::new(), Vec::new()];

    // 5. Restoration filters (Gaborish then EPF, ISO/IEC 18181-1 Annex J) and output pack.
    #[cfg(not(target_arch = "wasm32"))]
    if h >= 64 && npx >= 65_536 {
        let rest_plan = RestPlan::new(rf);
        let slot_elems = rest_plan.scratch_elems(w);
        let slot_bytes = (slot_elems as u64).saturating_mul(4);
        let live_now = base_bytes
            .saturating_add(out_bytes as u64)
            .saturating_add(epf_sigma_bytes);
        let avail = budget.max_live_bytes.saturating_sub(live_now);
        let cap = avail
            .checked_div(slot_bytes)
            .map_or(0, |q| usize::try_from(q).unwrap_or(usize::MAX));
        if cap >= 1 {
            let want = if opts.executor.is_some() && opts.max_workers > 1 {
                opts.max_workers.min(h / 16).min(64)
            } else {
                1
            };
            let workers = want.min(cap).max(1);
            let sigma = if rf.epf_iters > 0 {
                build_epf_sigma(&meta, rf, inv_global_scale, nb, budget)?
            } else {
                Vec::new()
            };
            let extra = mod_state.finish()?;
            let alpha = extract_alpha(&extra, alpha_ec_idx, npx)?;
            let pack = PackCtx::new(hdr, alpha.is_some(), simd);
            let mut scratch = try_alloc_filled(workers * slot_elems, 0.0f32, budget)?;
            let mut out = try_alloc_filled(out_bytes, 0u8, budget)?;
            let rctx = RestoreCtx {
                src: [
                    planes[0].as_slice(),
                    planes[1].as_slice(),
                    planes[2].as_slice(),
                ],
                src_stride: w,
                buf_y0: 0,
                w,
                h,
                bw,
                rf,
                plan: &rest_plan,
                sigma: &sigma,
                alpha,
                pack: &pack,
            };
            restore_and_pack_range(&rctx, 0, h, &mut scratch, &mut out, workers, opts.executor)?;
            return Ok(out);
        }
    }

    if rf.epf_iters > 0 {
        let sigma = build_epf_sigma(&meta, rf, inv_global_scale, nb, budget)?;
        run_restoration_seq(&mut planes, (w, h, bw), &sigma, rf, simd, budget)?;
    } else if rf.gab {
        let mut tmp = try_alloc_filled(npx, 0.0f32, budget)?;
        apply_gaborish(&mut planes, (w, h), rf, &mut tmp, simd);
    }

    // 6. Finish extra channels (e.g. alpha) and pack interleaved output.
    let extra = mod_state.finish()?;
    let alpha = extract_alpha(&extra, alpha_ec_idx, npx)?;
    let mut out = try_alloc_filled(out_bytes, 0u8, budget)?;
    pack_output(hdr, &planes, alpha, &mut out, simd);
    Ok(out)
}

fn run_restoration_seq(
    planes: &mut [Vec<f32>; 3],
    dims: (usize, usize, usize),
    sigma: &[f32],
    rf: &RestorationFilter,
    simd: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let (w, h, _) = dims;
    let npx = w * h;
    let mut tmp = [
        try_alloc_filled(npx, 0.0f32, budget)?,
        try_alloc_filled(npx, 0.0f32, budget)?,
        try_alloc_filled(npx, 0.0f32, budget)?,
    ];
    if rf.gab {
        apply_gaborish(planes, (w, h), rf, &mut tmp[0], simd);
    }
    if rf.epf_iters == 3 {
        epf_pass(planes, &mut tmp, sigma, EpfPassCfg::new(dims, rf, 0, simd));
        core::mem::swap(planes, &mut tmp);
    }
    epf_pass(planes, &mut tmp, sigma, EpfPassCfg::new(dims, rf, 1, simd));
    core::mem::swap(planes, &mut tmp);
    if rf.epf_iters >= 2 {
        epf_pass(planes, &mut tmp, sigma, EpfPassCfg::new(dims, rf, 2, simd));
        core::mem::swap(planes, &mut tmp);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_srgb_oetf_matches_apply_oetf_dispatch() {
        let probe = 0.25_f32;
        let srgb_bits = fast_linear_to_srgb(probe).to_bits();

        for tf in [TransferFn::Srgb, TransferFn::Unspecified] {
            assert!(is_srgb_oetf(tf, None));
            assert_eq!(apply_oetf(probe, tf, None).to_bits(), srgb_bits);
            assert!(!is_srgb_oetf(tf, Some(0.5)));
            assert_eq!(
                apply_oetf(probe, tf, Some(0.5)).to_bits(),
                probe.powf(0.5).to_bits()
            );
        }

        for tf in [
            TransferFn::Linear,
            TransferFn::Gamma22,
            TransferFn::Gamma24,
            TransferFn::Hlg,
            TransferFn::Pq,
            TransferFn::Custom(1),
            TransferFn::Custom(17),
        ] {
            assert!(!is_srgb_oetf(tf, None), "{tf:?} must bypass sRGB fast path");
            assert!(!is_srgb_oetf(tf, Some(1.0)));
            assert_ne!(apply_oetf(probe, tf, None).to_bits(), srgb_bits);
        }
        assert_eq!(classify_oetf(TransferFn::Pq, Some(0.5)), OetfKind::Pq);
        assert_eq!(
            apply_oetf(probe, TransferFn::Pq, None).to_bits(),
            apply_pq_from_opsin(probe).to_bits()
        );

        for code in 0u8..=255 {
            let tf = TransferFn::Custom(code);
            let expect_srgb = !matches!(code, 1 | 17);
            assert_eq!(is_srgb_oetf(tf, None), expect_srgb);
            if expect_srgb {
                assert_eq!(apply_oetf(probe, tf, None).to_bits(), srgb_bits);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn group_scratch_resets_and_reuses_capacity_across_dct_shapes() {
        let budget = ResourceBudget::default();
        // 8x4 blocks: group 0 = 4x4 all DCT8 (16 blocks, 1024 coeffs),
        // group 1 = 4x4 mixed DCT32x32 -> then overwritten with DCT16x16 + DCT16x32 + DCT8.
        let mut meta = VarDctMeta::alloc(8, 4, false, &budget).unwrap();
        meta.acs.fill(0xff);
        meta.raw_quant.fill(10);
        // Group 0: 16 DCT8 (id 0).
        for y in 0..4 {
            for x in 0..4 {
                meta.acs[y * 8 + x] = 0;
            }
        }
        // Group 1: single DCT32x32 (id 5, 4x4 blocks = 1024 coeffs).
        meta.acs[4] = 5;

        let mut sc = GroupScratch::new(16, 1024, &budget).unwrap();
        let blk_ptr = sc.blocks.as_ptr();
        let deq_ptrs = [sc.deq[0].as_ptr(), sc.deq[1].as_ptr(), sc.deq[2].as_ptr()];

        let n0 = sc
            .prepare_group(&meta, (0, 0, 4, 4), true, &budget)
            .unwrap();
        assert_eq!(n0, 1024);
        assert_eq!(sc.blocks.len(), 16);
        let q_ptrs = [
            sc.q_group[0].as_ptr(),
            sc.q_group[1].as_ptr(),
            sc.q_group[2].as_ptr(),
        ];
        let nz_ptr = sc.blk_nz.as_ptr();
        // Poison all group-scoped buffers with non-zero sentinels.
        for qg in &mut sc.q_group {
            qg.fill(0x5a5a);
        }
        sc.blk_nz.fill(0x7);

        let n1 = sc
            .prepare_group(&meta, (4, 0, 4, 4), true, &budget)
            .unwrap();
        assert_eq!(n1, 1024);
        assert_eq!(sc.blocks.len(), 1);
        assert_eq!(sc.blocks[0].acs_id, 5);
        assert_eq!(sc.blk_nz[0], 0);
        for qg in &sc.q_group {
            assert!(qg[..n1].iter().all(|&v| v == 0));
        }

        // Now mix DCT16x32 (id 11, cx=4, cy=2) + DCT16x16 (id 4, cx=2, cy=2) + 4x DCT8.
        meta.acs[4] = 11;
        meta.acs[2 * 8 + 4] = 4;
        for y in 2..4 {
            for x in 6..8 {
                meta.acs[y * 8 + x] = 0;
            }
        }
        sc.q_group[1].fill(-99);
        sc.blk_nz.fill(0x3);
        let n2 = sc
            .prepare_group(&meta, (4, 0, 4, 4), true, &budget)
            .unwrap();
        assert_eq!(n2, 1024);
        assert_eq!(sc.blocks.len(), 6);
        assert!(sc.blk_nz[..6].iter().all(|&v| v == 0));
        assert!(sc.q_group[1][..n2].iter().all(|&v| v == 0));
        // Smaller partial edge group (3x3 DCT8 = 576 coeffs).
        let n3 = sc
            .prepare_group(&meta, (0, 0, 3, 3), true, &budget)
            .unwrap();
        assert_eq!(n3, 576);
        assert_eq!(sc.blocks.len(), 9);
        // Zero reallocations across all shape transitions.
        assert_eq!(sc.blocks.as_ptr(), blk_ptr);
        assert_eq!(
            [sc.deq[0].as_ptr(), sc.deq[1].as_ptr(), sc.deq[2].as_ptr()],
            deq_ptrs
        );
        assert_eq!(
            [
                sc.q_group[0].as_ptr(),
                sc.q_group[1].as_ptr(),
                sc.q_group[2].as_ptr()
            ],
            q_ptrs
        );
        assert_eq!(sc.blk_nz.as_ptr(), nz_ptr);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn restore_and_pack_band_matches_sequential_across_all_filter_modes() {
        let budget = ResourceBudget::default();
        for &(w, h) in &[(37usize, 64usize), (257, 73), (256, 97)] {
            let bw = w.div_ceil(8);
            let bh = h.div_ceil(8);
            let npx = w * h;
            let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ ((w as u64) << 16) ^ (h as u64);
            let mut next_f = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) as f32) / ((1u32 << 24) as f32)
            };
            let mut orig = [vec![0.0f32; npx], vec![0.0f32; npx], vec![0.0f32; npx]];
            let [o0, o1, o2] = &mut orig;
            for ((x, y), b) in o0.iter_mut().zip(o1.iter_mut()).zip(o2.iter_mut()) {
                *x = (next_f() - 0.5) * 0.08;
                *y = 0.05 + next_f() * 0.85;
                *b = 0.05 + next_f() * 0.85;
            }
            let mut sigma = vec![0.0f32; bw * bh];
            for (i, s) in sigma.iter_mut().enumerate() {
                *s = if i % 5 == 0 {
                    0.0 // exercise sigma-skip blocks
                } else {
                    0.5 + (i % 7) as f32 * 1.2
                };
            }
            let hdr = CodestreamHeader {
                width: w as u32,
                height: h as u32,
                orientation: libimg_core::Orientation::Normal,
                bits_per_sample: 8,
                xyb_encoded: true,
                want_icc: false,
                is_gray: false,
                have_preview: false,
                have_animation: false,
                color: libimg_core::ColorInfo::srgb(),
                intensity_target: 255.0,
                gamma_exp: None,
                xyb_target_supported: true,
                extra_channels: Vec::new(),
                opsin: super::super::header::OpsinInverseMatrix::default(),
            };
            let stride = padded_stride(w);
            let mut padded = [
                vec![0.0f32; h * stride],
                vec![0.0f32; h * stride],
                vec![0.0f32; h * stride],
            ];
            for c in 0..3 {
                for y in 0..h {
                    padded[c][y * stride..y * stride + w]
                        .copy_from_slice(&orig[c][y * w..(y + 1) * w]);
                }
            }
            for gab in [false, true] {
                for epf_iters in 0u32..=3 {
                    let rf = RestorationFilter {
                        gab,
                        epf_iters,
                        ..RestorationFilter::default()
                    };
                    let mut ref_planes = orig.clone();
                    if epf_iters > 0 {
                        run_restoration_seq(
                            &mut ref_planes,
                            (w, h, bw),
                            &sigma,
                            &rf,
                            false,
                            &budget,
                        )
                        .unwrap();
                    } else if gab {
                        let mut tmp = vec![0.0f32; npx];
                        apply_gaborish(&mut ref_planes, (w, h), &rf, &mut tmp, false);
                    }
                    let mut ref_out = vec![0u8; npx * 3];
                    pack_output(&hdr, &ref_planes, None, &mut ref_out, false);

                    let plan = RestPlan::new(&rf);
                    let mut scratch = vec![0.0f32; plan.scratch_elems(stride)];
                    for simd in [false, true] {
                        let pack = PackCtx::new(&hdr, false, simd);
                        let mut got = vec![0u8; npx * 3];
                        // Split across a non-8-aligned seam (row 40 - halo) with shifted buf_y0 = 24
                        // to exercise both strip-carry offset and intra-band overlap carry-forward.
                        let split = 40 - plan.halo;
                        let rctx0 = RestoreCtx {
                            src: [
                                &padded[0][..40 * stride],
                                &padded[1][..40 * stride],
                                &padded[2][..40 * stride],
                            ],
                            src_stride: stride,
                            buf_y0: 0,
                            w,
                            h,
                            bw,
                            rf: &rf,
                            plan: &plan,
                            sigma: &sigma,
                            alpha: None,
                            pack: &pack,
                        };
                        restore_and_pack_band(
                            &rctx0,
                            0,
                            split,
                            &mut scratch,
                            &mut got[..split * w * 3],
                        );
                        let buf_y0 = 24usize;
                        let rctx1 = RestoreCtx {
                            src: [
                                &padded[0][buf_y0 * stride..],
                                &padded[1][buf_y0 * stride..],
                                &padded[2][buf_y0 * stride..],
                            ],
                            src_stride: stride,
                            buf_y0,
                            w,
                            h,
                            bw,
                            rf: &rf,
                            plan: &plan,
                            sigma: &sigma,
                            alpha: None,
                            pack: &pack,
                        };
                        restore_and_pack_band(
                            &rctx1,
                            split,
                            h,
                            &mut scratch,
                            &mut got[split * w * 3..],
                        );
                        assert_eq!(
                            got, ref_out,
                            "mismatch {w}x{h} gab={gab} epf={epf_iters} simd={simd}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn decode_lf_groups_parallel_caps_worker_max_total_bytes_and_retries() {
        use std::sync::Mutex as StdMutex;

        // 1. Pure budget-split & HF-narrowing invariants (incl. saturation).
        let base = ResourceBudget {
            max_live_bytes: 10_000,
            max_total_bytes: 1_000,
            ..ResourceBudget::default()
        };
        let wb = split_lf_worker_budget(&base, 2_500, 200, 4);
        assert_eq!(wb.max_live_bytes, 2_500);
        assert_eq!(wb.max_total_bytes, 400); // 200 + (1000 - 200) / 4
        let over = split_lf_worker_budget(&base, 20_000, 1_500, 2);
        assert_eq!(over.max_live_bytes, 10_000);
        assert_eq!(over.max_total_bytes, 1_000);
        let mut ch = Channel::meta(8, 1, 0, 0);
        ch.data = Vec::with_capacity(16);
        let wb_hf = narrow_hf_worker_budget(&wb, &[ch], 150);
        assert_eq!(wb_hf.max_live_bytes, 2_500 - 64);
        assert_eq!(wb_hf.max_total_bytes, 250);
        let wb_sat = narrow_hf_worker_budget(&wb, &[], u64::MAX);
        assert_eq!(wb_sat.max_total_bytes, 0);

        // 2. Real 2-LFGroup asymmetric VarDCT codestream (2056x8 flat RGB8,
        //    lg0 = 256x1 blocks, lg1 = 1x1 block; generated with cjxl 0.11.2 -d 1.0 -e 3).
        const LF2_HEX: &str = "ff0a38800ed000130801caf1490361121ae4400d0440000440000440000440005c40008000671328010050a132cab8c1cbb99e2f3f74584cdbb8ced056db16020000000000000000000000000000000000000000000000000000000000008824912081814310c424b063620cce89c16a26c6e061a6e402004ab711a2c06303d0bf4812a1144c028789311813c765a3c0808f1200000000000000008824512c58486295acac72842591244229247194808a0301e300200150043f0b00450f40be99ed2ae635707b0e94040912dedf001c00006a";
        let jxl: Vec<u8> = (0..LF2_HEX.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&LF2_HEX[i..i + 2], 16).expect("hex"))
            .collect();
        let wide = ResourceBudget {
            max_decompressed_ratio: 10_000,
            ..ResourceBudget::default()
        };
        let mut br = BitReader::new(&jxl);
        let hdr = super::super::header::read_codestream_header(&mut br, jxl.len() as u64, &wide)
            .expect("hdr");
        let fh = super::super::header::read_frame_header(&mut br, &hdr, &wide).expect("fh");
        assert!(fh.is_vardct && fh.num_lf_groups == 2);
        let sections = super::super::header::read_toc(&mut br, &fh, &wide).expect("toc");
        let bw = (hdr.width as usize).div_ceil(8);
        let bh = (hdr.height as usize).div_ceil(8);

        fn setup_lf<'a>(
            sec0: &[u8],
            hdr: &super::super::header::CodestreamHeader,
            fh: &FrameHeader,
            jxl_len: u64,
            wide: &ResourceBudget,
            b: &'a ResourceBudget,
        ) -> (LfGlobalParams, ModularFrameState<'a>, VarDctMeta) {
            let bw = (hdr.width as usize).div_ceil(8);
            let bh = (hdr.height as usize).div_ceil(8);
            let mut sbr = BitReader::new(sec0);
            let lf_dequant = read_lf_dequant(&mut sbr).expect("lf_dequant");
            let gs = sbr
                .read_u32([(1, 11), (2049, 11), (4097, 12), (8193, 16)])
                .expect("gs");
            let qlf = sbr
                .read_u32([(16, 0), (1, 5), (1, 8), (1, 16)])
                .expect("qlf");
            let inv_gs = 65_536.0 / (gs as f32);
            let inv_qlf = inv_gs / (qlf as f32);
            let hbc = HfBlockCtx::read(&mut sbr, wide).expect("hbc");
            let corr = LfChannelCorrelation::read(&mut sbr).expect("corr");
            let mut ms = ModularFrameState::read_global(&mut sbr, hdr, fh, 0, jxl_len, b)
                .expect("mod_state");
            // Seed a non-zero prior cumulative allocation above small transient
            // entropy-table `check_alloc_bytes` calls so `total_alloc_bytes` is
            // the exact binding constraint (and non-zero `init_total` is exercised).
            ms.merge_aux_budget(65_536, 0).expect("seed prior total");
            let params = LfGlobalParams {
                inv_global_scale: inv_gs,
                lf_factor: [
                    lf_dequant[0] * inv_qlf,
                    lf_dequant[1] * inv_qlf,
                    lf_dequant[2] * inv_qlf,
                ],
                hbc,
                corr,
            };
            let meta = VarDctMeta::alloc(bw, bh, params.hbc.num_lf_ctxs > 1, wide).expect("meta");
            (params, ms, meta)
        }

        // Measure exact cumulative deltas for lg0 (LF + HF) and lg1.
        let (params_m, mut ms_m, mut meta_m) =
            setup_lf(sections[0], &hdr, &fh, jxl.len() as u64, &wide, &wide);
        let init_total = ms_m.total_alloc_bytes();
        let (_, _, lg0_bw, lg0_bh) = lf_group_rect(&fh, 0, bw, bh);
        let mut br0 = BitReader::new(sections[1]);
        let _ = br0.read_bits(2).expect("ep");
        let (_, lg0_dt0, _) = ms_m
            .decode_aux_substream_shared(
                &mut br0,
                1,
                vec![
                    Channel::meta(lg0_bw, lg0_bh, 0, 0),
                    Channel::meta(lg0_bw, lg0_bh, 0, 0),
                    Channel::meta(lg0_bw, lg0_bh, 0, 0),
                ],
                &wide,
            )
            .expect("lg0 lf");
        let mut br0_seq = BitReader::new(sections[1]);
        decode_lf_group(&mut br0_seq, &fh, 0, &params_m, &mut ms_m, &mut meta_m).expect("lg0");
        let lg0_total = ms_m.total_alloc_bytes() - init_total;
        let mut br1_seq = BitReader::new(sections[2]);
        decode_lf_group(&mut br1_seq, &fh, 1, &params_m, &mut ms_m, &mut meta_m).expect("lg1");
        let both_total = ms_m.total_alloc_bytes() - init_total;
        let lg1_total = both_total - lg0_total;
        assert!(
            lg0_dt0 > 0 && lg0_total > lg0_dt0,
            "lg0 must charge LF and HF"
        );
        assert!(lg0_total > lg1_total, "lg0 (256x1) must exceed lg1 (1x1)");

        use libimg_core::BudgetKind;
        let run_par = |max_total: u64| -> (ImgResult<()>, Vec<Option<(BudgetKind, u64)>>) {
            let b = ResourceBudget {
                max_total_bytes: max_total,
                ..wide.clone()
            };
            let (params, mut ms, mut meta) =
                setup_lf(sections[0], &hdr, &fh, jxl.len() as u64, &wide, &b);
            let seen: StdMutex<Vec<Option<(BudgetKind, u64)>>> = StdMutex::new(Vec::new());
            let exec = |bands: &mut [&mut [f32]],
                        f: &(dyn Fn(usize, &mut [f32]) -> ImgResult<()> + Send + Sync + '_)| {
                let mut first_err = None;
                for (i, band) in bands.iter_mut().enumerate() {
                    match f(i, band) {
                        Ok(()) => seen.lock().expect("lock").push(None),
                        Err(e) => {
                            let tag = match &e {
                                ImgError::BudgetExceeded { kind, limit, .. } => {
                                    Some((*kind, *limit))
                                }
                                _ => None,
                            };
                            seen.lock().expect("lock").push(tag);
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                        }
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            };
            let lctx = LfParCtx {
                fh: &fh,
                sections: &sections,
                params: &params,
                budget: &b,
                workers: 2,
                per_worker_live: 16 * 1024 * 1024,
                exec: &exec,
            };
            let res = decode_lf_groups_parallel(&lctx, &mut ms, &mut meta);
            (res, seen.into_inner().expect("lock"))
        };

        // (a) Exact unsplit budget: lg0 exceeds `both_total / 2`, so the parallel
        //     worker rejects at the split cap (or `split - lg0_dt0` in HF), then
        //     sequential retry succeeds under the full budget.
        let exact_cap = init_total + both_total;
        let split_cap = init_total + both_total / 2;
        let (res_exact, seen_exact) = run_par(exact_cap);
        assert!(
            res_exact.is_ok(),
            "sequential retry must succeed: {res_exact:?}"
        );
        let (kind0, lim0) = seen_exact[0].expect("lg0 must hit split worker cap");
        assert_eq!(kind0, BudgetKind::TotalBytes);
        assert!(
            lim0 == split_cap || lim0 == split_cap - lg0_dt0,
            "unexpected worker limit {lim0} (split={split_cap}, dt0={lg0_dt0})"
        );

        // (b) Specifically verify HF substream subtracts `dt0`: give each worker
        //     `lg0_dt0 + 1` (enough for LF, strictly less than `lg0_total`).
        let hf_share = lg0_dt0 + (lg0_total - lg0_dt0) / 2;
        let hf_cap = init_total + hf_share * 2;
        let (_res_hf, seen_hf) = run_par(hf_cap);
        assert_eq!(
            seen_hf[0],
            Some((BudgetKind::TotalBytes, init_total + hf_share - lg0_dt0)),
            "HF substream must enforce wb.max_total_bytes - dt0"
        );

        // (c) Budget strictly below `lg0 + lg1` (even if >= lg0): worker hits
        //     split cap AND sequential retry fails closed with TotalBytes.
        let tight_cap = init_total + both_total - 1;
        let (res_tight, seen_tight) = run_par(tight_cap);
        assert!(matches!(
            res_tight,
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TotalBytes,
                ..
            })
        ));
        assert!(seen_tight[0].is_some(), "worker must reject before merge");
    }
}
