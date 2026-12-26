//! AV1 per-tile 1D neighbor contexts, partition/mode syntax coding (§5.11.4,
//! §5.11.7, §5.11.44, §8.3.2), and transform-coefficient coding (§5.11.39).

use libimg_core::ImgResult;

use super::ec::{LiveBudget, SymbolEncoder, TileCdfs};
use super::obu::ChromaFormat;
use super::pred::{IntraMode, UvMode};
use super::tx::{TxSize, TxType};

pub(super) const PARTITION_NONE: usize = 0;
pub(super) const PARTITION_SPLIT: usize = 3;
const MAX_ANGLE_DELTA: usize = 3;
const NUM_BASE_LEVELS: u32 = 2;
const COEFF_BASE_RANGE: u32 = 12;
const MAX_BR_LEVEL: u32 = NUM_BASE_LEVELS + COEFF_BASE_RANGE + 1; // 15
const BR_STEP: u32 = 3; // BR_CDF_SIZE - 1

/// `O(tile_width)` 1D neighbor context and reconstructed border lines for one
/// tile (64×64 superblocks -> 16 MI units high per SB row).
pub(super) struct TileCtx {
    pub(super) above_y_mode_ctx: Vec<u8>,
    pub(super) left_y_mode_ctx: [u8; 16],
    pub(super) above_skip: Vec<u8>,
    pub(super) left_skip: [u8; 16],
    pub(super) above_bsl: Vec<u8>,
    pub(super) left_bsl: [u8; 16],
    pub(super) above_level: [Vec<u8>; 3],
    pub(super) left_level: [[u8; 16]; 3],
    pub(super) above_dc: [Vec<u8>; 3],
    pub(super) left_dc: [[u8; 16]; 3],
    pub(super) above_px: [Vec<u16>; 3],
    pub(super) left_px: [[u16; 64]; 3],
    pub(super) top_left_px: [u16; 3],
}

impl TileCtx {
    pub(super) fn new(
        tile_mi_cols: usize,
        chroma: ChromaFormat,
        budget: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        let (sub_x, _) = chroma.subsampling();
        let uv_mi_cols = if chroma.is_mono() {
            0
        } else {
            tile_mi_cols >> sub_x
        };
        let above_y_mode_ctx = budget.alloc_filled(tile_mi_cols, 0u8)?;
        let above_skip = budget.alloc_filled(tile_mi_cols, 0u8)?;
        let above_bsl = budget.alloc_filled(tile_mi_cols, 0u8)?;
        let above_level = [
            budget.alloc_filled(tile_mi_cols, 0u8)?,
            budget.alloc_filled(uv_mi_cols, 0u8)?,
            budget.alloc_filled(uv_mi_cols, 0u8)?,
        ];
        let above_dc = [
            budget.alloc_filled(tile_mi_cols, 0u8)?,
            budget.alloc_filled(uv_mi_cols, 0u8)?,
            budget.alloc_filled(uv_mi_cols, 0u8)?,
        ];
        let above_px = [
            budget.alloc_filled(tile_mi_cols * 4, 0u16)?,
            budget.alloc_filled(uv_mi_cols * 4, 0u16)?,
            budget.alloc_filled(uv_mi_cols * 4, 0u16)?,
        ];
        Ok(Self {
            above_y_mode_ctx,
            left_y_mode_ctx: [0; 16],
            above_skip,
            left_skip: [0; 16],
            above_bsl,
            left_bsl: [0; 16],
            above_level,
            left_level: [[0; 16]; 3],
            above_dc,
            left_dc: [[0; 16]; 3],
            above_px,
            left_px: [[0; 64]; 3],
            top_left_px: [0; 3],
        })
    }

    pub(super) fn release(self, budget: &mut LiveBudget<'_>) {
        budget.release_vec(self.above_y_mode_ctx);
        budget.release_vec(self.above_skip);
        budget.release_vec(self.above_bsl);
        for v in self.above_level {
            budget.release_vec(v);
        }
        for v in self.above_dc {
            budget.release_vec(v);
        }
        for v in self.above_px {
            budget.release_vec(v);
        }
    }

    /// AV1 §5.11.2 `clear_left_context()` at the start of each superblock row.
    pub(super) fn clear_left(&mut self) {
        self.left_y_mode_ctx.fill(0);
        self.left_skip.fill(0);
        self.left_bsl.fill(0);
        for p in 0..3 {
            self.left_level[p].fill(0);
            self.left_dc[p].fill(0);
        }
    }

    #[inline]
    pub(super) fn partition_ctx(
        &self,
        tile_c: usize,
        sb_r: usize,
        bsl: u8,
        avail_u: bool,
        avail_l: bool,
    ) -> usize {
        let above = usize::from(avail_u && self.above_bsl[tile_c] < bsl);
        let left = usize::from(avail_l && self.left_bsl[sb_r] < bsl);
        left * 2 + above
    }

    /// AV1 §5.11.5 `reset_block_context(bw4, bw4)` for a skipped square block.
    pub(super) fn reset_block_coeff_ctx(
        &mut self,
        tile_c: usize,
        sb_r: usize,
        bw4: usize,
        chroma: ChromaFormat,
    ) {
        let (sub_x, sub_y) = chroma.subsampling();
        for p in 0..chroma.num_planes() {
            let (sx, sy) = if p == 0 { (0, 0) } else { (sub_x, sub_y) };
            let x0 = tile_c >> sx;
            let x1 = (tile_c + bw4) >> sx;
            let y0 = sb_r >> sy;
            let y1 = (sb_r + bw4) >> sy;
            self.above_level[p][x0..x1].fill(0);
            self.above_dc[p][x0..x1].fill(0);
            self.left_level[p][y0..y1].fill(0);
            self.left_dc[p][y0..y1].fill(0);
        }
    }

    /// Record block-level `YMode`, `skip`, and `Mi_Width_Log2` (`bsl`).
    pub(super) fn record_block(
        &mut self,
        tile_c: usize,
        sb_r: usize,
        bsl: u8,
        y_mode: IntraMode,
        skip: bool,
    ) {
        let bw4 = 1usize << bsl;
        let mctx = y_mode.ctx();
        let sk = u8::from(skip);
        self.above_y_mode_ctx[tile_c..tile_c + bw4].fill(mctx);
        self.left_y_mode_ctx[sb_r..sb_r + bw4].fill(mctx);
        self.above_skip[tile_c..tile_c + bw4].fill(sk);
        self.left_skip[sb_r..sb_r + bw4].fill(sk);
        self.above_bsl[tile_c..tile_c + bw4].fill(bsl);
        self.left_bsl[sb_r..sb_r + bw4].fill(bsl);
    }
}

/// Encode `partition` (`PARTITION_NONE` or `PARTITION_SPLIT`) when `hasRows && hasCols`.
pub(super) fn encode_partition(
    ec: &mut SymbolEncoder,
    cdfs: &mut TileCdfs,
    bsl: u8,
    ctx: usize,
    sym: usize,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    match bsl {
        1 => ec.write_symbol(&mut cdfs.partition_w8[ctx], sym, budget),
        2 => ec.write_symbol(&mut cdfs.partition_w16[ctx], sym, budget),
        3 => ec.write_symbol(&mut cdfs.partition_w32[ctx], sym, budget),
        _ => ec.write_symbol(&mut cdfs.partition_w64[ctx], sym, budget),
    }
}

/// Encode `split_or_horz = 1` (`has_cols && !has_rows`) or `split_or_vert = 1`
/// (`has_rows && !has_cols`) per AV1 §8.3.2 (non-adaptive derived 2-symbol CDF).
pub(super) fn encode_boundary_split(
    ec: &mut SymbolEncoder,
    cdfs: &TileCdfs,
    bsl: u8,
    ctx: usize,
    has_cols: bool,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let pc = match bsl {
        2 => &cdfs.partition_w16[ctx],
        3 => &cdfs.partition_w32[ctx],
        _ => &cdfs.partition_w64[ctx],
    };
    let psum = if has_cols {
        // split_or_horz: VERT(2) + SPLIT(3) + HORZ_A(4) + VERT_A(6) + VERT_B(7) + VERT_4(9)
        (pc[4] - pc[1]) + (pc[7] - pc[5]) + (pc[9] - pc[8])
    } else {
        // split_or_vert: HORZ(1) + SPLIT(3) + HORZ_A(4) + HORZ_B(5) + VERT_A(6) + HORZ_4(8)
        (pc[1] - pc[0]) + (pc[6] - pc[2]) + (pc[8] - pc[7])
    };
    let cdf = [32_768u16 - psum, 32_768u16, 0u16];
    ec.write_symbol_no_update(&cdf, 1, budget)
}

/// Parameters for encoding `intra_frame_mode_info()` (§5.11.7).
pub(super) struct ModeInfoParams {
    pub(super) tile_c: usize,
    pub(super) sb_r: usize,
    pub(super) avail_u: bool,
    pub(super) avail_l: bool,
    pub(super) skip: bool,
    pub(super) y_mode: IntraMode,
    pub(super) uv_mode: Option<UvMode>,
    pub(super) cfl_allowed: bool,
}

/// Encode `intra_frame_mode_info()` for a block with `MiSize >= BLOCK_8X8`,
/// `segmentation_enabled = 0`, `allow_screen_content_tools = 0`,
/// `enable_filter_intra = 0`, and `AngleDelta = 0`.
pub(super) fn encode_intra_mode_info(
    ec: &mut SymbolEncoder,
    cdfs: &mut TileCdfs,
    tctx: &TileCtx,
    p: &ModeInfoParams,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let skip_ctx = usize::from(p.avail_u && tctx.above_skip[p.tile_c] != 0)
        + usize::from(p.avail_l && tctx.left_skip[p.sb_r] != 0);
    ec.write_symbol(&mut cdfs.skip[skip_ctx], usize::from(p.skip), budget)?;

    let above_m = if p.avail_u {
        usize::from(tctx.above_y_mode_ctx[p.tile_c])
    } else {
        0
    };
    let left_m = if p.avail_l {
        usize::from(tctx.left_y_mode_ctx[p.sb_r])
    } else {
        0
    };
    ec.write_symbol(
        &mut cdfs.intra_frame_y_mode[above_m][left_m],
        p.y_mode.symbol(),
        budget,
    )?;
    if p.y_mode.is_directional() {
        let dctx = p.y_mode.symbol() - 1; // V_PRED -> 0, H_PRED -> 1
        ec.write_symbol(&mut cdfs.angle_delta[dctx], MAX_ANGLE_DELTA, budget)?;
    }

    if let Some(uv) = p.uv_mode {
        let ym = p.y_mode.symbol();
        if p.cfl_allowed {
            ec.write_symbol(&mut cdfs.uv_mode_cfl_allowed[ym], uv.symbol(), budget)?;
        } else {
            ec.write_symbol(&mut cdfs.uv_mode_cfl_not_allowed[ym], uv.symbol(), budget)?;
        }
        match uv {
            UvMode::Cfl { alpha_u, alpha_v } => {
                encode_cfl_alphas(ec, cdfs, alpha_u, alpha_v, budget)?;
            }
            UvMode::Intra(m) if m.is_directional() => {
                let dctx = m.symbol() - 1;
                ec.write_symbol(&mut cdfs.angle_delta[dctx], MAX_ANGLE_DELTA, budget)?;
            }
            UvMode::Intra(_) => {}
        }
    }
    Ok(())
}

/// Encode `read_cfl_alphas()` (AV1 §5.11.44 & §8.3.2). Caller guarantees at
/// least one of `alpha_u`, `alpha_v` is non-zero and both lie in `-16..=16`.
fn encode_cfl_alphas(
    ec: &mut SymbolEncoder,
    cdfs: &mut TileCdfs,
    alpha_u: i8,
    alpha_v: i8,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let sign_code = |a: i8| -> usize {
        if a == 0 {
            0
        } else if a < 0 {
            1
        } else {
            2
        }
    };
    let su = sign_code(alpha_u);
    let sv = sign_code(alpha_v);
    debug_assert!(su != 0 || sv != 0);
    let joint = su * 3 + sv - 1;
    ec.write_symbol(&mut cdfs.cfl_sign, joint, budget)?;
    if su != 0 {
        let ctx = (su - 1) * 3 + sv;
        let sym = usize::from(alpha_u.unsigned_abs() - 1);
        ec.write_symbol(&mut cdfs.cfl_alpha[ctx], sym, budget)?;
    }
    if sv != 0 {
        let ctx = (sv - 1) * 3 + su;
        let sym = usize::from(alpha_v.unsigned_abs() - 1);
        ec.write_symbol(&mut cdfs.cfl_alpha[ctx], sym, budget)?;
    }
    Ok(())
}

/// Parameters for encoding one square transform block's `coeffs()` (§5.11.39).
pub(super) struct CoeffBlockParams<'a> {
    pub(super) plane: usize,
    pub(super) x4: usize,
    pub(super) y4: usize,
    pub(super) tx_sz: TxSize,
    pub(super) tx_type: TxType,
    pub(super) y_mode: IntraMode,
    pub(super) is_full_block: bool,
    pub(super) lossless: bool,
    pub(super) quant: &'a [i32],
    pub(super) eob: usize,
}

/// Encode `coeffs()` for a square `TX_CLASS_2D` transform block (AV1 §5.11.39
/// and §8.3.2) and update `AboveLevelContext`/`LeftLevelContext` and DC contexts.
pub(super) fn encode_coeffs(
    ec: &mut SymbolEncoder,
    cdfs: &mut TileCdfs,
    tctx: &mut TileCtx,
    p: &CoeffBlockParams<'_>,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let bwl = p.tx_sz.log2();
    let n = 1usize << bwl;
    let w4 = n >> 2;
    let tx_idx = p.tx_sz.idx();
    let ptype = usize::from(p.plane > 0);

    let skip_ctx = if p.plane == 0 {
        if p.is_full_block {
            0
        } else {
            let mut top = 0u8;
            for &v in &tctx.above_level[0][p.x4..p.x4 + w4] {
                top = top.max(v);
            }
            let mut left = 0u8;
            for &v in &tctx.left_level[0][p.y4..p.y4 + w4] {
                left = left.max(v);
            }
            if top == 0 && left == 0 {
                1
            } else if top == 0 || left == 0 {
                2 + usize::from(top.max(left) > 3)
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        }
    } else {
        let mut above = 0u8;
        for k in 0..w4 {
            above |= tctx.above_level[p.plane][p.x4 + k] | tctx.above_dc[p.plane][p.x4 + k];
        }
        let mut left = 0u8;
        for k in 0..w4 {
            left |= tctx.left_level[p.plane][p.y4 + k] | tctx.left_dc[p.plane][p.y4 + k];
        }
        7 + usize::from(above != 0) + usize::from(left != 0) + if p.is_full_block { 0 } else { 3 }
    };

    if p.eob == 0 {
        ec.write_symbol(&mut cdfs.txb_skip[tx_idx][skip_ctx], 1, budget)?;
        tctx.above_level[p.plane][p.x4..p.x4 + w4].fill(0);
        tctx.above_dc[p.plane][p.x4..p.x4 + w4].fill(0);
        tctx.left_level[p.plane][p.y4..p.y4 + w4].fill(0);
        tctx.left_dc[p.plane][p.y4..p.y4 + w4].fill(0);
        return Ok(());
    }
    ec.write_symbol(&mut cdfs.txb_skip[tx_idx][skip_ctx], 0, budget)?;

    // transform_type() (§5.11.48): only signaled for luma, lossy, TX_4X4..=TX_16X16.
    if p.plane == 0 && !p.lossless && p.tx_sz != TxSize::Tx32x32 {
        ec.write_symbol(
            &mut cdfs.intra_tx_type_set2[tx_idx][p.y_mode.symbol()],
            p.tx_type.set2_symbol(),
            budget,
        )?;
    }

    // EOB coding (§5.11.39).
    let eob = p.eob;
    let eob_pt = if eob <= 2 {
        eob
    } else {
        let log2 = 31 - ((eob - 1) as u32).leading_zeros();
        (log2 as usize) + 2
    };
    let eob_sym = eob_pt - 1;
    match p.tx_sz {
        TxSize::Tx4x4 => ec.write_symbol(&mut cdfs.eob_pt_16[ptype], eob_sym, budget)?,
        TxSize::Tx8x8 => ec.write_symbol(&mut cdfs.eob_pt_64[ptype], eob_sym, budget)?,
        TxSize::Tx16x16 => ec.write_symbol(&mut cdfs.eob_pt_256[ptype], eob_sym, budget)?,
        TxSize::Tx32x32 => ec.write_symbol(&mut cdfs.eob_pt_1024[ptype], eob_sym, budget)?,
    }
    if eob_pt >= 3 {
        let base = (1usize << (eob_pt - 2)) + 1;
        let rem = eob - base;
        let top_shift = eob_pt - 3;
        let extra = (rem >> top_shift) & 1;
        ec.write_symbol(&mut cdfs.eob_extra[tx_idx][ptype][top_shift], extra, budget)?;
        for shift in (0..top_shift).rev() {
            ec.write_bool(((rem >> shift) & 1) != 0, budget)?;
        }
    }

    let scan = p.tx_sz.scan();
    let quant = p.quant;
    let area = n * n;
    let mask = n - 1;

    // Reverse scan: coeff_base_eob / coeff_base and coeff_br.
    // All TX_CLASS_2D neighbor offsets {(0,1),(1,0),(1,1),(0,2),(2,0)} have
    // strictly higher scan indices in Default_Scan_{4,8,16,32}, and entries at
    // scan index >= eob are zero, so reading clamped |quant| matches the spec.
    for c in (0..eob).rev() {
        let pos = usize::from(scan[c]);
        let abs_q = quant[pos].unsigned_abs();
        let row = pos >> bwl;
        let col = pos & mask;

        if c == eob - 1 {
            let ctx = if c == 0 {
                0
            } else if c <= area / 8 {
                1
            } else if c <= area / 4 {
                2
            } else {
                3
            };
            let base = abs_q.min(3);
            debug_assert!(base >= 1);
            ec.write_symbol(
                &mut cdfs.coeff_base_eob[tx_idx][ptype][ctx],
                (base - 1) as usize,
                budget,
            )?;
        } else {
            let ctx = if pos == 0 {
                0
            } else {
                let mut mag = 0u32;
                if col + 1 < n {
                    mag += quant[pos + 1].unsigned_abs().min(3);
                    if col + 2 < n {
                        mag += quant[pos + 2].unsigned_abs().min(3);
                    }
                }
                if row + 1 < n {
                    mag += quant[pos + n].unsigned_abs().min(3);
                    if col + 1 < n {
                        mag += quant[pos + n + 1].unsigned_abs().min(3);
                    }
                    if row + 2 < n {
                        mag += quant[pos + 2 * n].unsigned_abs().min(3);
                    }
                }
                let off = match row + col {
                    1 => 1,
                    2 | 3 => 6,
                    _ => 21,
                };
                off + (((mag + 1) >> 1).min(4) as usize)
            };
            let base = abs_q.min(3) as usize;
            ec.write_symbol(&mut cdfs.coeff_base[tx_idx][ptype][ctx], base, budget)?;
        }

        if abs_q > NUM_BASE_LEVELS {
            let mut mag = 0u32;
            if col + 1 < n {
                mag += quant[pos + 1].unsigned_abs().min(MAX_BR_LEVEL);
            }
            if row + 1 < n {
                mag += quant[pos + n].unsigned_abs().min(MAX_BR_LEVEL);
                if col + 1 < n {
                    mag += quant[pos + n + 1].unsigned_abs().min(MAX_BR_LEVEL);
                }
            }
            let m = ((mag + 1) >> 1).min(6) as usize;
            let br_ctx = if pos == 0 {
                m
            } else if row < 2 && col < 2 {
                m + 7
            } else {
                m + 14
            };
            let mut rem = abs_q.min(MAX_BR_LEVEL) - (NUM_BASE_LEVELS + 1);
            for _ in 0..(COEFF_BASE_RANGE / BR_STEP) {
                let k = rem.min(BR_STEP);
                ec.write_symbol(
                    &mut cdfs.coeff_br[tx_idx][ptype][br_ctx],
                    k as usize,
                    budget,
                )?;
                rem -= k;
                if k < BR_STEP {
                    break;
                }
            }
        }
    }

    // Forward scan: signs and Exp-Golomb tails.
    let mut cul_level = 0u32;
    let mut dc_category = 0u8;
    for (c, &pos_u16) in scan[..eob].iter().enumerate() {
        let pos = usize::from(pos_u16);
        let qv = quant[pos];
        if qv == 0 {
            continue;
        }
        let sign = qv < 0;
        let abs_q = qv.unsigned_abs();
        if c == 0 {
            let dc_ctx = dc_sign_ctx(tctx, p.plane, p.x4, p.y4, w4);
            ec.write_symbol(&mut cdfs.dc_sign[ptype][dc_ctx], usize::from(sign), budget)?;
        } else {
            ec.write_bool(sign, budget)?;
        }
        if abs_q > NUM_BASE_LEVELS + COEFF_BASE_RANGE {
            let x = abs_q - (NUM_BASE_LEVELS + COEFF_BASE_RANGE);
            let length = 32 - x.leading_zeros();
            for _ in 0..(length - 1) {
                ec.write_bool(false, budget)?;
            }
            ec.write_bool(true, budget)?;
            for i in (0..(length - 1)).rev() {
                ec.write_bool(((x >> i) & 1) != 0, budget)?;
            }
        }
        if pos == 0 {
            dc_category = if sign { 1 } else { 2 };
        }
        cul_level = cul_level.saturating_add(abs_q & 0x000F_FFFF);
    }

    let cul = cul_level.min(63) as u8;
    tctx.above_level[p.plane][p.x4..p.x4 + w4].fill(cul);
    tctx.above_dc[p.plane][p.x4..p.x4 + w4].fill(dc_category);
    tctx.left_level[p.plane][p.y4..p.y4 + w4].fill(cul);
    tctx.left_dc[p.plane][p.y4..p.y4 + w4].fill(dc_category);
    Ok(())
}

#[inline]
fn dc_sign_ctx(tctx: &TileCtx, plane: usize, x4: usize, y4: usize, w4: usize) -> usize {
    let mut acc = 0i32;
    for &s in &tctx.above_dc[plane][x4..x4 + w4] {
        if s == 1 {
            acc -= 1;
        } else if s == 2 {
            acc += 1;
        }
    }
    for &s in &tctx.left_dc[plane][y4..y4 + w4] {
        if s == 1 {
            acc -= 1;
        } else if s == 2 {
            acc += 1;
        }
    }
    if acc < 0 {
        1
    } else if acc > 0 {
        2
    } else {
        0
    }
}
