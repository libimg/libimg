//! Strict clean-room ISO/IEC 18181-1 Annex G & Annex J VarDCT frame decoder,
//! restoration filters (Gaborish & EPF), and XYB → target color conversion.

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

fn decode_lf_group(
    br: &mut BitReader<'_>,
    fh: &FrameHeader,
    lg: usize,
    params: &LfGlobalParams,
    mod_state: &mut ModularFrameState<'_>,
    meta: &mut VarDctMeta,
) -> ImgResult<()> {
    let lgx = lg % (fh.num_lf_groups_x as usize);
    let lgy = lg / (fh.num_lf_groups_x as usize);
    let bx0 = lgx * LF_GROUP_BLOCKS;
    let by0 = lgy * LF_GROUP_BLOCKS;
    let lg_bw = LF_GROUP_BLOCKS.min(meta.bw - bx0);
    let lg_bh = LF_GROUP_BLOCKS.min(meta.bh - by0);

    // 1. LfCoefficients (3 channels in [Y, X, B] order).
    let extra_prec = br.read_bits(2)?;
    let prec_scale = 1.0 / ((1u32 << extra_prec) as f32);
    let fx = params.lf_factor[0] * prec_scale;
    let fy = params.lf_factor[1] * prec_scale;
    let fb = params.lf_factor[2] * prec_scale;
    let lf_subs = vec![
        Channel::meta(lg_bw, lg_bh, 0, 0),
        Channel::meta(lg_bw, lg_bh, 0, 0),
        Channel::meta(lg_bw, lg_bh, 0, 0),
    ];
    let lf_ch = mod_state.decode_aux_substream(br, (1 + lg) as i32, lf_subs)?;
    if lf_ch.len() != 3 || lf_ch.iter().any(|c| c.data.len() != lg_bw * lg_bh) {
        return Err(ImgError::malformed(
            "JXL LfCoefficients channel shape mismatch",
            Some(br.byte_offset() as u64),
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

    // 2. ModularLfGroup (extra channels, if any).
    mod_state.decode_lf_group(br, fh, lg)?;

    // 3. HfMetadata: ytox, ytob, (acs, raw_quant - 1), epf_sharpness.
    let max_blocks = lg_bw * lg_bh;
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
    if hf_ch.len() != 4
        || hf_ch[0].data.len() != ltw * lth
        || hf_ch[1].data.len() != ltw * lth
        || hf_ch[2].data.len() != nb_blocks * 2
        || hf_ch[3].data.len() != lg_bw * lg_bh
    {
        return Err(ImgError::malformed(
            "JXL HfMetadata channel shape mismatch",
            Some(br.byte_offset() as u64),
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
                    Some(br.byte_offset() as u64),
                ));
            }
            let raw_acs = acs_row[bi];
            if raw_acs < 0 || raw_acs as usize >= NUM_ACS {
                return Err(ImgError::malformed(
                    format!("invalid JXL AcStrategy ID {raw_acs}"),
                    Some(br.byte_offset() as u64),
                ));
            }
            let raw_qm1 = qf_row[bi];
            if raw_qm1 < 0 {
                return Err(ImgError::malformed(
                    "negative JXL raw_quant in HfMetadata",
                    Some(br.byte_offset() as u64),
                ));
            }
            let rq = (raw_qm1 as u32).saturating_add(1);
            let info = ACS_TABLE[raw_acs as usize];
            let cx = usize::from(info.cx);
            let cy = usize::from(info.cy);
            // Must fit inside LFGroup and not cross a 32x32-block (256x256 px) group boundary.
            if x + cx > lg_bw
                || y + cy > lg_bh
                || (x & (GROUP_BLOCKS - 1)) + cx > GROUP_BLOCKS
                || (y & (GROUP_BLOCKS - 1)) + cy > GROUP_BLOCKS
            {
                return Err(ImgError::malformed(
                    "JXL VarDCT block crosses group or frame boundary",
                    Some(br.byte_offset() as u64),
                ));
            }
            for dy in 0..cy {
                let row = (gy + dy) * meta.bw + gx;
                for dx in 0..cx {
                    if meta.acs[row + dx] != BLOCK_EMPTY {
                        return Err(ImgError::malformed(
                            "overlapping JXL VarDCT blocks",
                            Some(br.byte_offset() as u64),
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
            Some(br.byte_offset() as u64),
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
                    Some(br.byte_offset() as u64),
                ));
            }
            meta.sharpness[drow + x] = s as u8;
        }
    }
    Ok(())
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

#[inline(always)]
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

    #[inline(always)]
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

struct GroupScratch {
    blocks: Vec<GroupBlock>,
    deq: [Vec<f32>; 3],
    lf_tmp: [f32; 1024],
    q_group: [Vec<i32>; 3],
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
        // (non-DCT8 blocks always read all 3; DCT8 reads X/B when Y has non-zero HF for CfL).
        if blk.acs_id != 0 || has_nz[1] {
            for (c, &z) in zeroed.iter().enumerate() {
                if !z {
                    ensure_len_f32(&mut sc.deq[c], n, ctx.budget)?;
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
    reader.check_final_state(br)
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
    let mut reader = hfg.passes[pass].histograms.reader(br, 0, ctx.budget)?;
    let mut nz_grid = [[[0u8; GROUP_BLOCKS]; GROUP_BLOCKS]; 3];
    let has_lf_idx = !ctx.meta.lf_idx.is_empty();
    let sh = shift.min(30);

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
            let nzeros =
                reader.read_symbol(br, preset_off + nonzero_bucket(pred) * nbctx + bctx)? as usize;
            if nzeros > 63 * num_blocks {
                return Err(ImgError::malformed(
                    "JXL VarDCT block nzeros exceeds 63 * covered_blocks",
                    Some(br.byte_offset() as u64),
                ));
            }
            let fill = ((nzeros + num_blocks - 1) >> info.log2_blocks) as u8;
            for row in &mut grid[by_l..by_l + cy] {
                row[bx_l..bx_l + cx].fill(fill);
            }
            if nzeros == 0 {
                continue;
            }
            let order = hfg.order(pass, o, c)?;
            let dst = &mut sc.q_group[c][blk.coeff_off..blk.coeff_off + n];
            let zd_base = zd_off + bctx * ZERO_DENSITY_CTXS;
            let mut prev = usize::from(nzeros <= (num_blocks << 2));
            let mut rem = nzeros;
            let mut k = num_blocks;
            while rem > 0 {
                if k >= n {
                    return Err(ImgError::malformed(
                        "JXL VarDCT block ran out of coefficients before nzeros",
                        Some(br.byte_offset() as u64),
                    ));
                }
                let u = reader.read_symbol(
                    br,
                    zd_base + zero_density_ctx(rem, k, info.log2_blocks, prev),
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
        }
    }
    reader.check_final_state(br)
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

/// ISO/IEC 18181-1 §J.1 3×3 Gaborish deblocking filter (mirror-padded).
fn apply_gaborish(
    planes: &mut [Vec<f32>; 3],
    w: usize,
    h: usize,
    rf: &RestorationFilter,
    tmp: &mut Vec<f32>,
) {
    for (c, plane) in planes.iter_mut().enumerate() {
        let (w1, w2) = rf.gab_weights[c];
        let denom = 1.0 + 4.0 * (w1 + w2);
        if !denom.is_finite() || denom.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / denom;
        let k0 = inv;
        let k1 = w1 * inv;
        let k2 = w2 * inv;
        gaborish_rows(plane, tmp, (w, h), 0, h, (k0, k1, k2));
        core::mem::swap(plane, tmp);
    }
}

fn gaborish_rows(
    plane: &[f32],
    dst: &mut [f32],
    dims: (usize, usize),
    y_start: usize,
    y_count: usize,
    ks: (f32, f32, f32),
) {
    let (w, h) = dims;
    let (k0, k1, k2) = ks;
    for ly in 0..y_count {
        let y = y_start + ly;
        let ym = mirror(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp = mirror(y as isize + 1, h) * w;
        let rm = &plane[ym..ym + w];
        let r0 = &plane[y0..y0 + w];
        let rp = &plane[yp..yp + w];
        let dr = &mut dst[ly * w..(ly + 1) * w];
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
    h: usize,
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
            h: dims.1,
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
    let w = cfg.w;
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
    let (w, h) = (cfg.w, cfg.h);
    let row = y * w;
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
            let ny = mirror(yi + dy, h) * w;
            let nx = mirror(xi + dx, w);
            let ni = ny + nx;
            let (n0, n1, n2) = (s0[ni], s1[ni], s2[ni]);
            let sad = if use_plus {
                let cu = mirror(yi - 1, h) * w + x;
                let cd = mirror(yi + 1, h) * w + x;
                let cl = row + mirror(xi - 1, w);
                let cr = row + mirror(xi + 1, w);
                let nu = mirror(yi + dy - 1, h) * w + nx;
                let nd = mirror(yi + dy + 1, h) * w + nx;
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
    let bx_end = (cfg.w.saturating_sub(cfg.margin) / 8).min(sigma_row.len());
    if y >= cfg.margin && y + cfg.margin < cfg.h && bx_end > 1 {
        epf_row_border_range(src, &mut dst, sigma_row, y, 0..8, cfg);
        #[cfg(feature = "simd")]
        if cfg.simd {
            let p = libimg_simd::JxlEpfRowParams {
                width: cfg.w,
                row_y: y,
                pass_kind: cfg.pass_kind,
                sigma_scale: cfg.sigma_scale,
                border_sad_mul: cfg.border_mul,
                channel_scale: cfg.cs,
            };
            let [ref mut d0, ref mut d1, ref mut d2] = dst;
            libimg_simd::jxl_epf_row_f32(src, [d0, d1, d2], sigma_row, &p);
        } else {
            let [ref mut d0, ref mut d1, ref mut d2] = dst;
            epf_row_interior_safe(src, [d0, d1, d2], sigma_row, y, bx_end, cfg);
        }
        #[cfg(not(feature = "simd"))]
        {
            let _ = cfg.simd;
            let [ref mut d0, ref mut d1, ref mut d2] = dst;
            epf_row_interior_safe(src, [d0, d1, d2], sigma_row, y, bx_end, cfg);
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
    let is_u16 = hdr.bits_per_sample == 16;
    let max_val = if is_u16 { 65_535.0 } else { 255.0 };
    let max_i = if is_u16 { 65_535 } else { 255 };
    let num_color = if hdr.is_gray { 1usize } else { 3usize };
    let out_ch = num_color + usize::from(alpha.is_some());
    let target = XybTarget::from_header(hdr);

    if hdr.xyb_encoded
        && !is_u16
        && !hdr.is_gray
        && alpha.is_none()
        && is_srgb_oetf(target.tf, target.gamma_exp)
    {
        let mat = fused_xyb_matrix(&hdr.opsin, &target);
        #[cfg(feature = "simd")]
        if simd {
            let p = libimg_simd::JxlXybParams {
                bias_cbrt: target.bias_cbrt,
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
        let _ = simd;
        let bc = target.bias_cbrt;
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
            xyb_to_encoded_rgb(raw, &hdr.opsin, &target)
        } else {
            raw
        };
        if is_u16 {
            let base = i * out_ch * 2;
            if hdr.is_gray {
                let v = quantize_sample(rgb[0], max_val) as u16;
                out[base..base + 2].copy_from_slice(&v.to_ne_bytes());
            } else {
                for (c, &rv) in rgb.iter().enumerate() {
                    let v = quantize_sample(rv, max_val) as u16;
                    out[base + c * 2..base + c * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                }
            }
            if let Some(ap) = alpha {
                let a = ap[i].clamp(0, max_i) as u16;
                out[base + num_color * 2..base + num_color * 2 + 2]
                    .copy_from_slice(&a.to_ne_bytes());
            }
        } else {
            let base = i * out_ch;
            if hdr.is_gray {
                out[base] = quantize_sample(rgb[0], max_val) as u8;
            } else {
                out[base] = quantize_sample(rgb[0], max_val) as u8;
                out[base + 1] = quantize_sample(rgb[1], max_val) as u8;
                out[base + 2] = quantize_sample(rgb[2], max_val) as u8;
            }
            if let Some(ap) = alpha {
                out[base + num_color] = ap[i].clamp(0, max_i) as u8;
            }
        }
    }
}

fn dequant_and_reconstruct_group(
    ctx: &GroupDecodeCtx<'_>,
    dq_cache: &DequantCache,
    origin: (usize, usize),
    sc: &mut GroupScratch,
    target: &mut PlaneTarget<'_>,
) -> ImgResult<()> {
    for &blk in &sc.blocks {
        let info = ACS_TABLE[blk.acs_id as usize];
        let n = 64 * usize::from(info.cx) * usize::from(info.cy);
        let inv_q = ctx.params.inv_global_scale / (blk.raw_quant as f32);
        let dq = dq_cache.get_cached(usize::from(info.quant_kind))?;
        for (c, dqc) in dq.iter().enumerate() {
            let qs = &sc.q_group[c][blk.coeff_off..blk.coeff_off + n];
            #[cfg(feature = "simd")]
            if ctx.simd {
                if sc.deq[c].len() < n {
                    sc.deq[c] = try_alloc_filled(n, 0.0f32, ctx.budget)?;
                }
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
            [true; 3],
            &mut sc.deq,
            &mut sc.lf_tmp,
            target,
        );
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn epf_pass_parallel(
    planes: &mut [Vec<f32>; 3],
    tmp_flat: &mut [f32],
    sigma_grid: &[f32],
    cfg: EpfPassCfg,
    workers: usize,
    exec: &super::JxlBandExecutor<'_>,
) -> ImgResult<()> {
    let (w, h) = (cfg.w, cfg.h);
    let band_h = h.div_ceil(workers).max(16);
    let band_elems = 3 * band_h * w;
    {
        let s = [
            planes[0].as_slice(),
            planes[1].as_slice(),
            planes[2].as_slice(),
        ];
        let mut bands: Vec<&mut [f32]> = tmp_flat.chunks_mut(band_elems).collect();
        exec(&mut bands, &|bi, band| {
            let y0 = bi * band_h;
            let bh = band_h.min(h - y0);
            let plane_len = bh * w;
            let (b0, rest) = band.split_at_mut(plane_len);
            let (b1, b2) = rest.split_at_mut(plane_len);
            for ly in 0..bh {
                let y = y0 + ly;
                let ro = ly * w;
                let by = y >> 3;
                let srow = &sigma_grid[by * cfg.bw..(by + 1) * cfg.bw];
                epf_row(
                    s,
                    [
                        &mut b0[ro..ro + w],
                        &mut b1[ro..ro + w],
                        &mut b2[ro..ro + w],
                    ],
                    srow,
                    y,
                    cfg,
                );
            }
            Ok(())
        })?;
    }
    for (bi, band) in tmp_flat.chunks(band_elems).enumerate() {
        let y0 = bi * band_h;
        let bh = band_h.min(h - y0);
        let plane_len = bh * w;
        let dst_off = y0 * w;
        planes[0][dst_off..dst_off + plane_len].copy_from_slice(&band[..plane_len]);
        planes[1][dst_off..dst_off + plane_len].copy_from_slice(&band[plane_len..2 * plane_len]);
        planes[2][dst_off..dst_off + plane_len]
            .copy_from_slice(&band[2 * plane_len..3 * plane_len]);
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_gaborish_parallel(
    planes: &mut [Vec<f32>; 3],
    dims: (usize, usize),
    rf: &RestorationFilter,
    tmp: &mut [f32],
    workers: usize,
    exec: &super::JxlBandExecutor<'_>,
) -> ImgResult<()> {
    let (w, h) = dims;
    let band_h = h.div_ceil(workers).max(16);
    for (c, plane) in planes.iter_mut().enumerate() {
        let (w1, w2) = rf.gab_weights[c];
        let denom = 1.0 + 4.0 * (w1 + w2);
        if !denom.is_finite() || denom.abs() < 1e-6 {
            continue;
        }
        let inv = 1.0 / denom;
        let ks = (inv, w1 * inv, w2 * inv);
        {
            let src = plane.as_slice();
            let mut bands: Vec<&mut [f32]> = tmp.chunks_mut(band_h * w).collect();
            exec(&mut bands, &|bi, band| {
                let y0 = bi * band_h;
                let bh = band_h.min(h - y0);
                gaborish_rows(src, band, dims, y0, bh, ks);
                Ok(())
            })?;
        }
        plane.copy_from_slice(tmp);
    }
    Ok(())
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
    for lg in 0..fh.num_lf_groups {
        if single_section {
            decode_lf_group(&mut single_br, fh, lg, &params, &mut mod_state, &mut meta)?;
        } else {
            let mut br = BitReader::new(sections[1 + lg]);
            decode_lf_group(&mut br, fh, lg, &params, &mut mod_state, &mut meta)?;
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
        (max_gb as u64).saturating_mul(64 * 3 * 4)
    } else {
        0
    };
    charge_live(
        &mut decode_live,
        dq_bytes
            .saturating_add(blocks_bytes)
            .saturating_add(deq_bytes)
            .saturating_add(q_group_bytes),
        budget,
    )?;

    // 4. PassGroups -> XYB/RGB f32 planes
    let mut planes = [
        try_alloc_filled(npx, 0.0f32, budget)?,
        try_alloc_filled(npx, 0.0f32, budget)?,
        try_alloc_filled(npx, 0.0f32, budget)?,
    ];
    let dct = DctTables::new();
    let bias = QuantBiasLut::new(&hdr.opsin);
    let mut dq_cache = DequantCache::new_default(fh.x_qm_scale, fh.b_qm_scale);
    for qk in 0..NUM_QUANT_KINDS {
        if (used_qk_mask >> qk) & 1 != 0 {
            let _ = dq_cache.get(qk, budget)?;
        }
    }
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
    let pass_base_sec = 1 + fh.num_lf_groups + 1;
    let ngx = fh.num_groups_x as usize;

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
        let max_gpx = max_gpw * max_gph;
        let tile_elems = 3 * max_gpx;
        let tile_bytes = (tile_elems as u64).saturating_mul(4);
        let worker_scratch = blocks_bytes
            .saturating_add(deq_bytes)
            .saturating_add(q_group_bytes);
        let lz77_reserve = if hfg.passes.iter().any(|p| p.histograms.uses_lz77()) {
            (1u64 << 20) * 4
        } else {
            0
        };
        let per_slot = tile_bytes
            .saturating_add(worker_scratch)
            .saturating_add(lz77_reserve);
        let avail = budget.max_live_bytes.saturating_sub(decode_live);
        let budget_cap = avail
            .checked_div(per_slot)
            .map_or(0, |q| usize::try_from(q).unwrap_or(usize::MAX));
        let workers = opts.max_workers.min(fh.num_groups).min(budget_cap).min(64);
        if workers >= 2 {
            let mut batch_buf = try_alloc_filled(workers * tile_elems, 0.0f32, budget)?;
            let dq_ref = &dq_cache;
            let hfg_ref = &hfg;
            let gctx_ref = &gctx;
            let mut g_base = 0usize;
            while g_base < fh.num_groups {
                let count = workers.min(fh.num_groups - g_base);
                let active = &mut batch_buf[..count * tile_elems];
                {
                    let mut bands: Vec<&mut [f32]> = active.chunks_exact_mut(tile_elems).collect();
                    exec(&mut bands, &|slot, band| {
                        let g = g_base + slot;
                        let gx0 = (g % ngx) * GROUP_BLOCKS;
                        let gy0 = (g / ngx) * GROUP_BLOCKS;
                        let gbw = GROUP_BLOCKS.min(bw - gx0);
                        let gbh = GROUP_BLOCKS.min(bh - gy0);
                        let ox = gx0 * 8;
                        let oy = gy0 * 8;
                        let gpw = (gbw * 8).min(w - ox);
                        let gph = (gbh * 8).min(h - oy);
                        let gpx = gpw * gph;
                        let (t0, rest) = band[..3 * gpx].split_at_mut(gpx);
                        let (t1, t2) = rest.split_at_mut(gpx);
                        let mut target = PlaneTarget {
                            planes: [t0, t1, t2],
                            stride: gpw,
                            origin_x: ox,
                            origin_y: oy,
                        };
                        let mut sc = GroupScratch {
                            blocks: try_alloc_cap(gbw * gbh, budget)?,
                            deq: [Vec::new(), Vec::new(), Vec::new()],
                            lf_tmp: [0.0f32; 1024],
                            q_group: [Vec::new(), Vec::new(), Vec::new()],
                        };
                        let total_coeffs =
                            collect_group_blocks(&meta, gx0, gy0, gbw, gbh, &mut sc.blocks);
                        if fh.num_passes == 1 {
                            let mut br = BitReader::new(sections[pass_base_sec + g]);
                            decode_group_pass_single(
                                &mut br,
                                gctx_ref,
                                hfg_ref,
                                dq_ref,
                                (gx0, gy0),
                                &mut sc,
                                &mut target,
                            )?;
                        } else {
                            for qg in &mut sc.q_group {
                                *qg = try_alloc_filled(total_coeffs, 0i32, budget)?;
                            }
                            for p in 0..fh.num_passes {
                                let mut br =
                                    BitReader::new(sections[pass_base_sec + p * fh.num_groups + g]);
                                decode_group_pass_accum(
                                    &mut br,
                                    gctx_ref,
                                    hfg_ref,
                                    p,
                                    fh.min_shift[p],
                                    (gx0, gy0),
                                    &mut sc,
                                )?;
                            }
                            dequant_and_reconstruct_group(
                                gctx_ref,
                                dq_ref,
                                (gx0, gy0),
                                &mut sc,
                                &mut target,
                            )?;
                        }
                        Ok(())
                    })?;
                }
                for slot in 0..count {
                    let g = g_base + slot;
                    let gx0 = (g % ngx) * GROUP_BLOCKS;
                    let gy0 = (g / ngx) * GROUP_BLOCKS;
                    let ox = gx0 * 8;
                    let oy = gy0 * 8;
                    let gpw = (GROUP_BLOCKS.min(bw - gx0) * 8).min(w - ox);
                    let gph = (GROUP_BLOCKS.min(bh - gy0) * 8).min(h - oy);
                    let gpx = gpw * gph;
                    let tile = &active[slot * tile_elems..slot * tile_elems + 3 * gpx];
                    for (c, plane) in planes.iter_mut().enumerate() {
                        let tp = &tile[c * gpx..(c + 1) * gpx];
                        for y in 0..gph {
                            let drow = (oy + y) * w + ox;
                            let srow = y * gpw;
                            plane[drow..drow + gpw].copy_from_slice(&tp[srow..srow + gpw]);
                        }
                    }
                }
                g_base += count;
            }
            decoded_parallel = true;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let decoded_parallel = false;

    if !decoded_parallel {
        let mut sc = GroupScratch {
            blocks: try_alloc_cap(max_gb, budget)?,
            deq: [Vec::new(), Vec::new(), Vec::new()],
            lf_tmp: [0.0f32; 1024],
            q_group: [Vec::new(), Vec::new(), Vec::new()],
        };
        let [ref mut p0, ref mut p1, ref mut p2] = planes;
        let mut target = PlaneTarget {
            planes: [p0.as_mut_slice(), p1.as_mut_slice(), p2.as_mut_slice()],
            stride: w,
            origin_x: 0,
            origin_y: 0,
        };
        for g in 0..fh.num_groups {
            let gx0 = (g % ngx) * GROUP_BLOCKS;
            let gy0 = (g / ngx) * GROUP_BLOCKS;
            let gbw = GROUP_BLOCKS.min(bw - gx0);
            let gbh = GROUP_BLOCKS.min(bh - gy0);
            let total_coeffs = collect_group_blocks(&meta, gx0, gy0, gbw, gbh, &mut sc.blocks);
            if fh.num_passes == 1 {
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
                for qg in &mut sc.q_group {
                    if qg.len() < total_coeffs {
                        *qg = try_alloc_filled(total_coeffs, 0i32, budget)?;
                    } else {
                        qg[..total_coeffs].fill(0);
                    }
                }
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

    // 5. Restoration filters: Gaborish then EPF (ISO/IEC 18181-1 Annex J).
    let rf = &fh.restoration;
    if rf.epf_iters > 0 {
        let mut sigma = try_alloc_filled(nb, 0.0f32, budget)?;
        let qmul = inv_global_scale * rf.epf_quant_mul;
        for (i, slot) in sigma.iter_mut().enumerate() {
            let s = rf.epf_sharp_lut[usize::from(meta.sharpness[i]) & 7];
            *slot = (qmul / (meta.raw_quant[i] as f32)) * s;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let par_rest = opts
            .executor
            .filter(|_| opts.max_workers > 1 && h >= 64 && npx >= 65_536);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(exec) = par_rest {
            let workers = opts.max_workers.min(h / 16).min(64);
            let mut tmp_flat = try_alloc_filled(npx * 3, 0.0f32, budget)?;
            if rf.gab {
                apply_gaborish_parallel(
                    &mut planes,
                    (w, h),
                    rf,
                    &mut tmp_flat[..npx],
                    workers,
                    exec,
                )?;
            }
            if rf.epf_iters == 3 {
                let cfg = EpfPassCfg::new((w, h, bw), rf, 0, simd);
                epf_pass_parallel(&mut planes, &mut tmp_flat, &sigma, cfg, workers, exec)?;
            }
            let cfg1 = EpfPassCfg::new((w, h, bw), rf, 1, simd);
            epf_pass_parallel(&mut planes, &mut tmp_flat, &sigma, cfg1, workers, exec)?;
            if rf.epf_iters >= 2 {
                let cfg2 = EpfPassCfg::new((w, h, bw), rf, 2, simd);
                epf_pass_parallel(&mut planes, &mut tmp_flat, &sigma, cfg2, workers, exec)?;
            }
        } else {
            run_restoration_seq(&mut planes, (w, h, bw), &sigma, rf, simd, budget)?;
        }
        #[cfg(target_arch = "wasm32")]
        run_restoration_seq(&mut planes, (w, h, bw), &sigma, rf, simd, budget)?;
    } else if rf.gab {
        let mut tmp = try_alloc_filled(npx, 0.0f32, budget)?;
        apply_gaborish(&mut planes, w, h, rf, &mut tmp);
    }

    // 6. Finish extra channels (e.g. alpha) and pack interleaved output.
    let extra = mod_state.finish()?;
    let alpha = if let Some(ai) = alpha_ec_idx {
        let ach = extra
            .get(ai)
            .ok_or_else(|| ImgError::malformed("JXL decoded alpha channel missing", None))?;
        let ap = &ach.data;
        if ap.len() != npx {
            return Err(ImgError::malformed(
                "JXL decoded alpha length mismatch",
                None,
            ));
        }
        Some(ap.as_slice())
    } else {
        None
    };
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
        apply_gaborish(planes, w, h, rf, &mut tmp[0]);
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
}
