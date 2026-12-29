//! Clean-room, pure-Rust AV1 all-intra OBU bitstream encoder derived strictly
//! from the AOMedia AV1 Bitstream Specification v1.0.0 with Errata 1 and
//! AVIF v1.1.0 (`#![forbid(unsafe_code)]` inherited from the crate root).
//!
//! Emits `OBU_TEMPORAL_DELIMITER` + `OBU_SEQUENCE_HEADER` + `OBU_FRAME`
//! (`KEY_FRAME`, `show_frame = 1`) for 8-bit and 10-bit `4:0:0`, `4:2:0`
//! (`seq_profile = 0`), and `4:4:4` (`seq_profile = 1`) frames with adaptive
//! §8.2 CDF coding, 64×64 superblocks, exact lossless `WHT4×4` (`qindex = 0`),
//! and lossy `TX_MODE_LARGEST` + `reduced_tx_set = 1` (`DCT`/`ADST`/`IDTX`).

use libimg_core::{ImgError, ImgResult};

mod coeff;
mod ec;
mod obu;
mod pred;
mod tx;

pub(in crate::avif_codec) use super::av1_common::LiveBudget;
pub(in crate::avif_codec) use obu::{AV1_MAX_DIMENSION, Av1ColorConfig, ChromaFormat};

use coeff::{
    CoeffBlockParams, ModeInfoParams, PARTITION_NONE, PARTITION_SPLIT, TileCtx,
    encode_boundary_split, encode_coeffs, encode_intra_mode_info, encode_partition,
};
use ec::{SymbolEncoder, TileCdfs};
use obu::{
    FrameHeaderParams, OBU_FRAME, OBU_SEQUENCE_HEADER, OBU_TEMPORAL_DELIMITER, TileLayout,
    build_av1c, encode_frame_header, encode_sequence_header, leb128_len, push_obu_header,
    select_seq_level_idx,
};
use pred::{
    IntraEdges, IntraMode, SB_RECON_STRIDE, SB_SRC_STRIDE, UvMode, apply_cfl, compute_cfl_luma_ac,
    fit_cfl_alpha, predict_intra_square, sad_square, satd_square,
};
#[cfg(target_arch = "wasm32")]
use tx::transform_quant_reconstruct;
use tx::{QuantParams, TxSize, TxType, compute_eob, fwht4x4};
#[cfg(not(target_arch = "wasm32"))]
use tx::{TxBlockCfg, transform_quant_reconstruct_fast};

const SB_MI: usize = 16;
const SB_SRC_LEN: usize = SB_SRC_STRIDE * SB_SRC_STRIDE;
const SB_RECON_LEN: usize = SB_RECON_STRIDE * SB_RECON_STRIDE;

const MODES_FAST: [IntraMode; 5] = [
    IntraMode::Dc,
    IntraMode::V,
    IntraMode::H,
    IntraMode::Smooth,
    IntraMode::Paeth,
];
const MODES_ALL: [IntraMode; 7] = [
    IntraMode::Dc,
    IntraMode::V,
    IntraMode::H,
    IntraMode::Smooth,
    IntraMode::SmoothV,
    IntraMode::SmoothH,
    IntraMode::Paeth,
];
const UV_MODES_FAST: [IntraMode; 3] = [IntraMode::Dc, IntraMode::V, IntraMode::H];
const TX_ALL: [TxType; 5] = [
    TxType::DctDct,
    TxType::AdstDct,
    TxType::DctAdst,
    TxType::AdstAdst,
    TxType::Idtx,
];

/// Read-only view of a single unpadded image plane (edge-replicated on load).
#[derive(Clone, Copy)]
pub(in crate::avif_codec) enum PlaneView<'a> {
    U8 {
        data: &'a [u8],
        width: usize,
        height: usize,
    },
    U16 {
        data: &'a [u16],
        width: usize,
        height: usize,
    },
    Constant(u16),
}

impl PlaneView<'_> {
    /// Load a `pw × ph` (`<= 64 × 64`) region starting at `(x0, y0)` into `dst`
    /// (stride 64), replicating the rightmost/bottommost valid sample past the
    /// coded frame edge.
    fn load_sb(self, x0: usize, y0: usize, pw: usize, ph: usize, dst: &mut [u16; SB_SRC_LEN]) {
        match self {
            Self::Constant(v) => {
                for r in 0..ph {
                    dst[r * SB_SRC_STRIDE..r * SB_SRC_STRIDE + pw].fill(v);
                }
            }
            Self::U8 {
                data,
                width,
                height,
            } => {
                let max_y = height - 1;
                let max_x = width - 1;
                for r in 0..ph {
                    let sy = (y0 + r).min(max_y);
                    let srow = &data[sy * width..(sy + 1) * width];
                    let drow = &mut dst[r * SB_SRC_STRIDE..r * SB_SRC_STRIDE + pw];
                    if x0 + pw <= width {
                        for c in 0..pw {
                            drow[c] = u16::from(srow[x0 + c]);
                        }
                    } else {
                        for (c, slot) in drow.iter_mut().enumerate() {
                            *slot = u16::from(srow[(x0 + c).min(max_x)]);
                        }
                    }
                }
            }
            Self::U16 {
                data,
                width,
                height,
            } => {
                let max_y = height - 1;
                let max_x = width - 1;
                for r in 0..ph {
                    let sy = (y0 + r).min(max_y);
                    let srow = &data[sy * width..(sy + 1) * width];
                    let drow = &mut dst[r * SB_SRC_STRIDE..r * SB_SRC_STRIDE + pw];
                    if x0 + pw <= width {
                        drow.copy_from_slice(&srow[x0..x0 + pw]);
                    } else {
                        for (c, slot) in drow.iter_mut().enumerate() {
                            *slot = srow[(x0 + c).min(max_x)];
                        }
                    }
                }
            }
        }
    }
}

/// Input frame and encoding settings for [`encode_av1_frame`].
pub(in crate::avif_codec) struct Av1FrameInput<'a> {
    pub(in crate::avif_codec) width: u32,
    pub(in crate::avif_codec) height: u32,
    pub(in crate::avif_codec) color: Av1ColorConfig,
    pub(in crate::avif_codec) planes: [PlaneView<'a>; 3],
    pub(in crate::avif_codec) quality: f32,
    pub(in crate::avif_codec) speed: u8,
    pub(in crate::avif_codec) still_picture: bool,
}

/// Encoded AV1 OBU stream and matching 4-byte `av1C` record.
pub(in crate::avif_codec) struct EncodedAv1 {
    pub(in crate::avif_codec) obu: Vec<u8>,
    pub(in crate::avif_codec) av1c: [u8; 4],
}

/// Requested uniform AV1 §5.9.15 tile grid for multi-tile AVIF encoding.
///
/// Kept as a separate additive struct so existing [`crate::AvifEncodeOptions`]
/// struct literals remain source-compatible. Values must lie in `0..=6` and are
/// clamped to the frame's normative `[min_log2, max_log2]` tile bounds;
/// `(0, 0)` (the default) selects the minimum spec-valid tile grid, matching
/// [`crate::encode_avif_with_budget`] bit-for-bit.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AvifTileGrid {
    /// Requested `log2` uniform tile column count (`0..=6`).
    pub tile_cols_log2: u8,
    /// Requested `log2` uniform tile row count (`0..=6`).
    pub tile_rows_log2: u8,
}

#[cfg(not(target_arch = "wasm32"))]
impl AvifTileGrid {
    /// Minimum spec-valid uniform tile grid (1 tile for frames up to `4096×2304`).
    pub const SINGLE: Self = Self {
        tile_cols_log2: 0,
        tile_rows_log2: 0,
    };

    /// Construct an explicit `(tile_cols_log2, tile_rows_log2)` request.
    pub const fn new(tile_cols_log2: u8, tile_rows_log2: u8) -> Self {
        Self {
            tile_cols_log2,
            tile_rows_log2,
        }
    }

    /// Deterministically pick a balanced power-of-two tile grid targeting at least
    /// `target_tiles` tiles (rounding non-powers-of-two up, e.g. `3 -> 4`, `6 -> 8`),
    /// splitting the longer axis first down to one `64 × 64` superblock per tile.
    pub fn for_workers(width: u32, height: u32, target_tiles: usize) -> Self {
        if target_tiles <= 1 || width == 0 || height == 0 {
            return Self::SINGLE;
        }
        let sb_cols = (width as usize).div_ceil(64).max(1);
        let sb_rows = (height as usize).div_ceil(64).max(1);
        let (mut cl, mut rl) = (0u8, 0u8);
        while (1usize << (cl + rl)) < target_tiles {
            let tw = sb_cols.div_ceil(1usize << cl);
            let th = sb_rows.div_ceil(1usize << rl);
            let can_c = cl < 6 && tw >= 2;
            let can_r = rl < 6 && th >= 2;
            if !can_c && !can_r {
                break;
            }
            if can_c && (!can_r || tw >= th) {
                cl += 1;
            } else {
                rl += 1;
            }
        }
        Self::new(cl, rl)
    }

    pub(in crate::avif_codec) fn validate(self) -> ImgResult<()> {
        if self.tile_cols_log2 > 6 || self.tile_rows_log2 > 6 {
            return Err(ImgError::malformed(
                format!(
                    "AVIF tile grid log2 ({}, {}) exceeds AV1 maximum 6",
                    self.tile_cols_log2, self.tile_rows_log2
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Opaque per-worker output slot passed through [`AvifBandExecutor`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct AvifBandSlot {
    tiles: Vec<(usize, Vec<u8>, u64)>,
    budget_hit: bool,
}

/// Fallible per-band worker closure invoked by [`AvifBandExecutor`].
#[cfg(not(target_arch = "wasm32"))]
pub type AvifBandTask<'a> = dyn Fn(usize, &mut [AvifBandSlot]) -> ImgResult<()> + Send + Sync + 'a;

/// Zero-dependency parallel tile dispatcher for [`crate::encode_avif_with_bands`].
#[cfg(not(target_arch = "wasm32"))]
pub type AvifBandExecutor<'a> =
    dyn Fn(&mut [&mut [AvifBandSlot]], &AvifBandTask<'_>) -> ImgResult<()> + Sync + 'a;

/// SIMD, tile-grid, and optional parallel dispatch options for
/// [`crate::encode_avif_with_bands`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
pub struct AvifEncodeExec<'a> {
    /// Enable isolated bit-exact `libimg-simd` kernels (when `feature = "simd"` is built).
    pub simd_enabled: bool,
    /// Requested uniform AV1 tile grid.
    pub tiles: AvifTileGrid,
    /// Optional `(max_workers, executor)` for parallel multi-tile encoding.
    pub parallel: Option<(usize, &'a AvifBandExecutor<'a>)>,
}

/// Map `quality` in `1.0..=100.0` to AV1 `base_q_idx` in `0..=255`.
/// `quality >= 100.0` selects `0` (exact lossless `WHT4×4`).
pub(in crate::avif_codec) fn quality_to_qindex(quality: f32) -> u8 {
    if quality >= 100.0 {
        return 0;
    }
    let t = ((100.0 - quality) / 99.0).clamp(0.0, 1.0);
    ((t * 255.0).round() as i32).clamp(1, 255) as u8
}

/// Conservative in-loop deblocking strength for lossy keyframes (applied after
/// all intra blocks are reconstructed, so intra prediction is unaffected).
fn select_loop_filter_level(base_q_idx: u8) -> u8 {
    if base_q_idx <= 20 {
        0
    } else {
        let scaled = (u32::from(base_q_idx - 20) * 32) / 235;
        scaled.clamp(1, 32) as u8
    }
}

#[derive(Clone, Copy)]
struct SpeedConfig {
    y_modes: &'static [IntraMode],
    uv_modes: &'static [IntraMode],
    use_satd: bool,
    use_cfl: bool,
    tx_search: u8, // 0 = DCT only, 1 = mode default, 2 = DCT + default, 3 = DCT + default + IDTX, 4 = all 5
    var_scale: u64,
}

impl SpeedConfig {
    fn from_speed(speed: u8) -> Self {
        match speed {
            1..=3 => Self {
                y_modes: &MODES_ALL,
                uv_modes: &MODES_ALL,
                use_satd: true,
                use_cfl: true,
                tx_search: 4,
                var_scale: 6,
            },
            4..=5 => Self {
                y_modes: &MODES_ALL,
                uv_modes: &MODES_ALL,
                use_satd: true,
                use_cfl: true,
                tx_search: 3,
                var_scale: 8,
            },
            6..=7 => Self {
                y_modes: &MODES_ALL,
                uv_modes: &MODES_FAST,
                use_satd: true,
                use_cfl: true,
                tx_search: 2,
                var_scale: 10,
            },
            8 => Self {
                y_modes: &MODES_ALL,
                uv_modes: &MODES_FAST,
                use_satd: false,
                use_cfl: true,
                tx_search: 2,
                var_scale: 12,
            },
            9 => Self {
                y_modes: &MODES_FAST,
                uv_modes: &UV_MODES_FAST,
                use_satd: false,
                use_cfl: false,
                tx_search: 1,
                var_scale: 16,
            },
            _ => Self {
                y_modes: &MODES_FAST,
                uv_modes: &UV_MODES_FAST,
                use_satd: false,
                use_cfl: false,
                tx_search: 0,
                var_scale: 20,
            },
        }
    }
}

/// Reusable fixed-size per-superblock and per-block scratch (kept out of
/// recursive stack frames so recursion depth 4 stays tiny).
struct SbScratch {
    src: [[u16; SB_SRC_LEN]; 3],
    recon: [[u16; SB_RECON_LEN]; 3],
    pred: [u16; 1024],
    best_pred: [u16; 1024],
    pred_v: [u16; 1024],
    best_pred_v: [u16; 1024],
    res: [i32; 1024],
    res_try: [i32; 1024],
    best_res: [i32; 1024],
    coeff: [i32; 1024],
    quant_y: [i32; 1024],
    quant_try: [i32; 1024],
    quant_u: [i32; 1024],
    quant_v: [i32; 1024],
    cfl_ac: [i32; 1024],
    #[cfg(not(target_arch = "wasm32"))]
    dq: [i32; 1024],
}

impl SbScratch {
    fn new() -> Self {
        Self {
            src: [[0; SB_SRC_LEN]; 3],
            recon: [[0; SB_RECON_LEN]; 3],
            pred: [0; 1024],
            best_pred: [0; 1024],
            pred_v: [0; 1024],
            best_pred_v: [0; 1024],
            res: [0; 1024],
            res_try: [0; 1024],
            best_res: [0; 1024],
            coeff: [0; 1024],
            quant_y: [0; 1024],
            quant_try: [0; 1024],
            quant_u: [0; 1024],
            quant_v: [0; 1024],
            cfl_ac: [0; 1024],
            #[cfg(not(target_arch = "wasm32"))]
            dq: [0; 1024],
        }
    }
}

struct TileEncoder<'a, 'b> {
    color: Av1ColorConfig,
    qp: QuantParams,
    lossless: bool,
    #[cfg(not(target_arch = "wasm32"))]
    use_simd: bool,
    max_val: i32,
    cfg: SpeedConfig,
    mi_cols: usize,
    mi_rows: usize,
    mi_col_start: usize,
    mi_row_start: usize,
    sb_mi_r: usize,
    sb_mi_c: usize,
    cdfs: TileCdfs,
    tctx: TileCtx,
    ec: SymbolEncoder,
    scratch: &'a mut SbScratch,
    budget: &'a mut LiveBudget<'b>,
}

#[derive(Clone, Copy)]
struct TileJobCtx<'a> {
    color: Av1ColorConfig,
    planes: &'a [PlaneView<'a>; 3],
    tiles: &'a TileLayout,
    base_q_idx: u8,
    lossless: bool,
    #[cfg(not(target_arch = "wasm32"))]
    use_simd: bool,
    qp: QuantParams,
    cfg: SpeedConfig,
    max_val: i32,
}

fn encode_one_tile(
    job: &TileJobCtx<'_>,
    tr: usize,
    tc: usize,
    scratch: &mut SbScratch,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<Vec<u8>> {
    let mi_row_start = job.tiles.mi_row_starts[tr];
    let mi_row_end = job.tiles.mi_row_starts[tr + 1];
    let mi_col_start = job.tiles.mi_col_starts[tc];
    let mi_col_end = job.tiles.mi_col_starts[tc + 1];
    let tile_mi_cols = mi_col_end - mi_col_start;
    let tile_mi_rows = mi_row_end - mi_row_start;
    let est_bytes = if job.lossless {
        (tile_mi_cols.saturating_mul(tile_mi_rows).saturating_mul(16)).clamp(64, 1 << 20)
    } else {
        (tile_mi_cols.saturating_mul(tile_mi_rows).saturating_mul(4)).clamp(64, 1 << 19)
    };
    let tctx = TileCtx::new(tile_mi_cols, job.color.chroma, budget)?;
    let ec = SymbolEncoder::new(est_bytes, budget)?;
    let mut te = TileEncoder {
        color: job.color,
        qp: job.qp,
        lossless: job.lossless,
        #[cfg(not(target_arch = "wasm32"))]
        use_simd: job.use_simd,
        max_val: job.max_val,
        cfg: job.cfg,
        mi_cols: job.tiles.mi_cols,
        mi_rows: job.tiles.mi_rows,
        mi_col_start,
        mi_row_start,
        sb_mi_r: 0,
        sb_mi_c: 0,
        cdfs: TileCdfs::new(job.base_q_idx),
        tctx,
        ec,
        scratch,
        budget,
    };
    let res = te.encode_tile(job.planes, mi_row_end, mi_col_end);
    let TileEncoder {
        tctx, ec, budget, ..
    } = te;
    tctx.release(budget);
    if let Err(err) = res {
        budget.release_vec(ec.into_buf());
        return Err(err);
    }
    let buf = ec.finish(budget)?;
    if buf.is_empty() {
        return Err(ImgError::malformed("AV1 encoder produced empty tile", None));
    }
    Ok(buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn try_encode_tiles_parallel(
    job: &TileJobCtx<'_>,
    max_workers: usize,
    exec: &AvifBandExecutor<'_>,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<Option<Vec<Vec<u8>>>> {
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let num_tiles = job.tiles.num_tiles();
    let workers = max_workers.min(num_tiles);
    if workers < 2 {
        return Ok(None);
    }
    let slot_overhead = (workers as u64)
        .saturating_mul(size_of::<AvifBandSlot>() as u64)
        .saturating_add(
            (num_tiles as u64).saturating_mul(size_of::<(usize, Vec<u8>, u64)>() as u64),
        )
        .saturating_add((num_tiles as u64).saturating_mul(size_of::<Vec<u8>>() as u64));
    let rem_live = budget
        .budget()
        .max_live_bytes
        .saturating_sub(budget.live())
        .saturating_sub(slot_overhead);
    let rem_total = budget
        .budget()
        .max_total_bytes
        .saturating_sub(budget.total())
        .saturating_sub(slot_overhead);
    let per_tile_live = rem_live / (num_tiles as u64);
    let per_tile_total = rem_total / (num_tiles as u64);
    if per_tile_live < 4096 || per_tile_total < 4096 {
        return Ok(None);
    }
    let mut tile_budget = budget.budget().clone();
    tile_budget.max_live_bytes = per_tile_live.min(per_tile_total);
    tile_budget.max_total_bytes = per_tile_total;

    let mut slots: Vec<AvifBandSlot> = Vec::new();
    if slots.try_reserve_exact(workers).is_err() {
        return Ok(None);
    }
    slots.resize_with(workers, AvifBandSlot::default);
    let next_tile = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    let tile_cols = job.tiles.tile_cols;
    {
        let mut bands: Vec<&mut [AvifBandSlot]> = slots.chunks_mut(1).collect();
        exec(&mut bands, &|_, band| {
            let slot = &mut band[0];
            let mut scratch = SbScratch::new();
            loop {
                if aborted.load(Ordering::Relaxed) {
                    return Ok(());
                }
                let idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if idx >= num_tiles {
                    return Ok(());
                }
                let tr = idx / tile_cols;
                let tc = idx % tile_cols;
                let mut tb = LiveBudget::new(&tile_budget);
                match encode_one_tile(job, tr, tc, &mut scratch, &mut tb) {
                    Ok(buf) => {
                        if slot.tiles.try_reserve(1).is_err() {
                            slot.budget_hit = true;
                            aborted.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                        slot.tiles.push((idx, buf, tb.total()));
                    }
                    Err(ImgError::BudgetExceeded { .. }) => {
                        slot.budget_hit = true;
                        aborted.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                    Err(err) => {
                        aborted.store(true, Ordering::Relaxed);
                        return Err(err);
                    }
                }
            }
        })?;
    }
    if slots.iter().any(|s| s.budget_hit) {
        drop(slots);
        return Ok(None);
    }
    let mut kept_live = 0u64;
    let mut sum_total = 0u64;
    let mut seen = 0usize;
    for s in &slots {
        for (_, buf, tot) in &s.tiles {
            kept_live = kept_live.saturating_add(buf.capacity() as u64);
            sum_total = sum_total.saturating_add(*tot);
            seen += 1;
        }
    }
    if seen != num_tiles {
        return Err(ImgError::malformed(
            "AV1 parallel tile executor did not finish all tiles",
            None,
        ));
    }
    let mut ordered: Vec<Vec<u8>> = match budget.alloc_vec(num_tiles) {
        Ok(v) => v,
        Err(ImgError::BudgetExceeded { .. }) => {
            drop(slots);
            return Ok(None);
        }
        Err(err) => return Err(err),
    };
    if let Err(err) = budget.merge_worker(kept_live, sum_total) {
        budget.release_vec(ordered);
        drop(slots);
        return match err {
            ImgError::BudgetExceeded { .. } => Ok(None),
            other => Err(other),
        };
    }
    ordered.resize_with(num_tiles, Vec::new);
    for s in slots {
        for (idx, buf, _) in s.tiles {
            ordered[idx] = buf;
        }
    }
    Ok(Some(ordered))
}

/// Encode a single AV1 keyframe into `OBU_TEMPORAL_DELIMITER` +
/// `OBU_SEQUENCE_HEADER` + `OBU_FRAME` with strict [`LiveBudget`] accounting.
pub(in crate::avif_codec) fn encode_av1_frame(
    input: &Av1FrameInput<'_>,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<EncodedAv1> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        encode_av1_frame_with(input, AvifEncodeExec::default(), budget)
    }
    #[cfg(target_arch = "wasm32")]
    {
        encode_av1_frame_impl(input, budget)
    }
}

/// Encode a single AV1 keyframe with explicit SIMD, uniform tile grid, and
/// optional parallel tile dispatch.
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::avif_codec) fn encode_av1_frame_with(
    input: &Av1FrameInput<'_>,
    exec: AvifEncodeExec<'_>,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<EncodedAv1> {
    exec.tiles.validate()?;
    encode_av1_frame_impl(input, exec, budget)
}

fn encode_av1_frame_impl(
    input: &Av1FrameInput<'_>,
    #[cfg(not(target_arch = "wasm32"))] exec: AvifEncodeExec<'_>,
    budget: &mut LiveBudget<'_>,
) -> ImgResult<EncodedAv1> {
    if input.width == 0 || input.height == 0 {
        return Err(ImgError::malformed(
            "AV1 encoder requires non-zero dimensions",
            None,
        ));
    }
    if input.width > AV1_MAX_DIMENSION || input.height > AV1_MAX_DIMENSION {
        return Err(ImgError::unsupported(
            format!(
                "AV1 frame dimensions {}x{} exceed maximum {AV1_MAX_DIMENSION}",
                input.width, input.height
            ),
            None,
        ));
    }
    if !matches!(input.color.bit_depth, 8 | 10) {
        return Err(ImgError::unsupported(
            format!("unsupported AV1 bit depth {}", input.color.bit_depth),
            None,
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    let tiles = if exec.tiles == AvifTileGrid::SINGLE {
        TileLayout::compute(input.width, input.height)?
    } else {
        TileLayout::compute_with_hint(
            input.width,
            input.height,
            usize::from(exec.tiles.tile_cols_log2),
            usize::from(exec.tiles.tile_rows_log2),
        )?
    };
    #[cfg(target_arch = "wasm32")]
    let tiles = TileLayout::compute(input.width, input.height)?;
    let num_tiles = tiles.num_tiles();
    let seq_level_idx = select_seq_level_idx(input.width, input.height, tiles.tile_cols, num_tiles);
    let av1c = build_av1c(input.color, seq_level_idx);
    let seq_hdr = encode_sequence_header(
        input.width,
        input.height,
        input.color,
        seq_level_idx,
        input.still_picture,
    )?;

    let base_q_idx = quality_to_qindex(input.quality);
    let lossless = base_q_idx == 0;
    let lf_level = select_loop_filter_level(base_q_idx);
    let qp = QuantParams::new(base_q_idx, input.color.bit_depth);
    let cfg = SpeedConfig::from_speed(input.speed);
    let max_val = (1i32 << u32::from(input.color.bit_depth)) - 1;
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    let use_simd = exec.simd_enabled && libimg_simd::has_hw_av1();
    #[cfg(all(not(feature = "simd"), not(target_arch = "wasm32")))]
    let use_simd = {
        let _ = exec.simd_enabled;
        false
    };

    let job = TileJobCtx {
        color: input.color,
        planes: &input.planes,
        tiles: &tiles,
        base_q_idx,
        lossless,
        #[cfg(not(target_arch = "wasm32"))]
        use_simd,
        qp,
        cfg,
        max_val,
    };

    #[cfg(not(target_arch = "wasm32"))]
    let par_tiles = if let Some((max_workers, runner)) = exec.parallel {
        try_encode_tiles_parallel(&job, max_workers, runner, budget)?
    } else {
        None
    };
    #[cfg(target_arch = "wasm32")]
    let par_tiles: Option<Vec<Vec<u8>>> = None;

    let tile_bufs = if let Some(bufs) = par_tiles {
        bufs
    } else {
        let mut scratch = SbScratch::new();
        let mut bufs: Vec<Vec<u8>> = budget.alloc_vec(num_tiles)?;
        for tr in 0..tiles.tile_rows {
            for tc in 0..tiles.tile_cols {
                bufs.push(encode_one_tile(&job, tr, tc, &mut scratch, budget)?);
            }
        }
        bufs
    };
    let mut max_tile_len = 1usize;
    let mut total_tile_bytes = 0usize;
    for buf in &tile_bufs {
        max_tile_len = max_tile_len.max(buf.len());
        total_tile_bytes = total_tile_bytes
            .checked_add(buf.len())
            .ok_or_else(|| ImgError::overflow("av1_tile_bytes", None, None))?;
    }

    let max_minus_1 = u32::try_from(max_tile_len - 1)
        .map_err(|_| ImgError::overflow("av1_tile_size_u32", Some(max_tile_len as u64), None))?;
    let tile_size_bytes: u8 = if max_minus_1 <= 0xFF {
        1
    } else if max_minus_1 <= 0xFFFF {
        2
    } else if max_minus_1 <= 0x00FF_FFFF {
        3
    } else {
        4
    };

    let frame_hdr = encode_frame_header(&FrameHeaderParams {
        color: input.color,
        tiles: &tiles,
        base_q_idx,
        loop_filter_level: lf_level,
        still_picture: input.still_picture,
        tile_size_bytes,
    })?;

    // tile_group_obu header: when NumTiles > 1, 1 bit tile_start_and_end_present_flag=0
    // + 7 bits byte_alignment = 1 byte (0x00).
    let tg_hdr_len = usize::from(num_tiles > 1);
    let size_prefixes = (num_tiles - 1)
        .checked_mul(usize::from(tile_size_bytes))
        .ok_or_else(|| ImgError::overflow("av1_tile_prefixes", None, None))?;
    let frame_payload_len = frame_hdr
        .as_slice()
        .len()
        .checked_add(tg_hdr_len)
        .and_then(|v| v.checked_add(size_prefixes))
        .and_then(|v| v.checked_add(total_tile_bytes))
        .ok_or_else(|| ImgError::overflow("av1_frame_payload", None, None))?;

    let seq_slice = seq_hdr.as_slice();
    // OBU_TEMPORAL_DELIMITER (2 B) + OBU_SEQUENCE_HEADER + OBU_FRAME.
    let total_obu_len = 2usize
        .checked_add(1 + leb128_len(seq_slice.len()) + seq_slice.len())
        .and_then(|v| v.checked_add(1 + leb128_len(frame_payload_len)))
        .and_then(|v| v.checked_add(frame_payload_len))
        .ok_or_else(|| ImgError::overflow("av1_obu_total", None, None))?;

    let mut obu = budget.alloc_vec(total_obu_len)?;
    push_obu_header(&mut obu, OBU_TEMPORAL_DELIMITER, 0, budget)?;
    push_obu_header(&mut obu, OBU_SEQUENCE_HEADER, seq_slice.len(), budget)?;
    budget.push_slice(&mut obu, seq_slice)?;
    push_obu_header(&mut obu, OBU_FRAME, frame_payload_len, budget)?;
    budget.push_slice(&mut obu, frame_hdr.as_slice())?;
    if num_tiles > 1 {
        budget.push_item(&mut obu, 0x00)?;
    }
    let last_idx = num_tiles - 1;
    let mut owned_tiles = tile_bufs.into_iter();
    let vec_shell_bytes = (num_tiles as u64).saturating_mul(size_of::<Vec<u8>>() as u64);
    for idx in 0..num_tiles {
        if let Some(tb) = owned_tiles.next() {
            if idx < last_idx {
                let le = ((tb.len() - 1) as u32).to_le_bytes();
                budget.push_slice(&mut obu, &le[..usize::from(tile_size_bytes)])?;
            }
            budget.push_slice(&mut obu, &tb)?;
            budget.release_vec(tb);
        }
    }
    drop(owned_tiles);
    budget.release(vec_shell_bytes);

    Ok(EncodedAv1 { obu, av1c })
}

impl TileEncoder<'_, '_> {
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    const fn simd(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.use_simd
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    fn encode_tile(
        &mut self,
        planes: &[PlaneView<'_>; 3],
        mi_row_end: usize,
        mi_col_end: usize,
    ) -> ImgResult<()> {
        let num_planes = self.color.chroma.num_planes();
        let (sub_x, sub_y) = self.color.chroma.subsampling();

        let mut r = self.mi_row_start;
        while r < mi_row_end {
            self.tctx.clear_left();
            let sb_h_mi = (mi_row_end - r).min(SB_MI);
            let have_sb_above = r > self.mi_row_start;
            let mut c = self.mi_col_start;
            while c < mi_col_end {
                let sb_w_mi = (mi_col_end - c).min(SB_MI);
                let have_sb_left = c > self.mi_col_start;
                let tile_c = c - self.mi_col_start;
                self.sb_mi_r = r;
                self.sb_mi_c = c;

                for (p, &plane) in planes.iter().enumerate().take(num_planes) {
                    let (sx, sy) = if p == 0 { (0, 0) } else { (sub_x, sub_y) };
                    let x0 = (c * 4) >> sx;
                    let y0 = (r * 4) >> sy;
                    let pw = (sb_w_mi * 4) >> sx;
                    let ph = (sb_h_mi * 4) >> sy;
                    let tx0 = (tile_c * 4) >> sx;
                    plane.load_sb(x0, y0, pw, ph, &mut self.scratch.src[p]);
                    if have_sb_above {
                        self.scratch.recon[p][1..1 + pw]
                            .copy_from_slice(&self.tctx.above_px[p][tx0..tx0 + pw]);
                    }
                    if have_sb_left {
                        for i in 0..ph {
                            self.scratch.recon[p][(i + 1) * SB_RECON_STRIDE] =
                                self.tctx.left_px[p][i];
                        }
                    }
                    if have_sb_above && have_sb_left {
                        self.scratch.recon[p][0] = self.tctx.top_left_px[p];
                    }
                }

                self.encode_partition(r, c, 4)?;

                // Save right/bottom reconstructed borders for subsequent SBs.
                let has_next_col = c + SB_MI < mi_col_end;
                let has_next_row = r + SB_MI < mi_row_end;
                for p in 0..num_planes {
                    let (sx, sy) = if p == 0 { (0, 0) } else { (sub_x, sub_y) };
                    let pw = (sb_w_mi * 4) >> sx;
                    let ph = (sb_h_mi * 4) >> sy;
                    let tx0 = (tile_c * 4) >> sx;
                    if has_next_col {
                        if have_sb_above {
                            self.tctx.top_left_px[p] = self.tctx.above_px[p][tx0 + pw - 1];
                        }
                        for i in 0..ph {
                            self.tctx.left_px[p][i] =
                                self.scratch.recon[p][(i + 1) * SB_RECON_STRIDE + pw];
                        }
                    }
                    if has_next_row {
                        let bot = ph * SB_RECON_STRIDE + 1;
                        self.tctx.above_px[p][tx0..tx0 + pw]
                            .copy_from_slice(&self.scratch.recon[p][bot..bot + pw]);
                    }
                }

                c += SB_MI;
            }
            r += SB_MI;
        }
        Ok(())
    }

    /// Recursively partition a square block of `Mi_Width_Log2 = bsl` (`4=64×64`,
    /// `3=32×32`, `2=16×16`, `1=8×8`) per AV1 §5.11.4.
    fn encode_partition(&mut self, r: usize, c: usize, bsl: u8) -> ImgResult<()> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        let avail_u = r > self.mi_row_start;
        let avail_l = c > self.mi_col_start;
        let tile_c = c - self.mi_col_start;
        let sb_r = r - self.sb_mi_r;
        let num4 = 1usize << bsl;
        let half4 = num4 >> 1;
        let has_rows = r + half4 < self.mi_rows;
        let has_cols = c + half4 < self.mi_cols;
        let pctx = self.tctx.partition_ctx(tile_c, sb_r, bsl, avail_u, avail_l);

        if !(has_rows && has_cols) {
            if has_cols || has_rows {
                encode_boundary_split(&mut self.ec, &self.cdfs, bsl, pctx, has_cols, self.budget)?;
            }
            return self.split_children(r, c, bsl, half4);
        }

        let fully_inside = r + num4 <= self.mi_rows && c + num4 <= self.mi_cols;
        if bsl == 1 {
            encode_partition(
                &mut self.ec,
                &mut self.cdfs,
                1,
                pctx,
                PARTITION_NONE,
                self.budget,
            )?;
            if self.lossless {
                return self.encode_block_lossless_8x8(r, c, avail_u, avail_l);
            }
            return self.encode_block_lossy(r, c, 1, avail_u, avail_l);
        }

        if fully_inside && let Some(vals) = self.try_exact_dc_skip(r, c, bsl, avail_u, avail_l) {
            encode_partition(
                &mut self.ec,
                &mut self.cdfs,
                bsl,
                pctx,
                PARTITION_NONE,
                self.budget,
            )?;
            return self.emit_dc_skip_block(r, c, bsl, avail_u, avail_l, vals);
        }

        let should_split =
            !fully_inside || bsl == 4 || self.lossless || self.should_split_lossy(r, c, bsl);
        if should_split {
            encode_partition(
                &mut self.ec,
                &mut self.cdfs,
                bsl,
                pctx,
                PARTITION_SPLIT,
                self.budget,
            )?;
            self.split_children(r, c, bsl, half4)
        } else {
            encode_partition(
                &mut self.ec,
                &mut self.cdfs,
                bsl,
                pctx,
                PARTITION_NONE,
                self.budget,
            )?;
            self.encode_block_lossy(r, c, bsl, avail_u, avail_l)
        }
    }

    fn split_children(&mut self, r: usize, c: usize, bsl: u8, half4: usize) -> ImgResult<()> {
        let next = bsl - 1;
        self.encode_partition(r, c, next)?;
        self.encode_partition(r, c + half4, next)?;
        self.encode_partition(r + half4, c, next)?;
        self.encode_partition(r + half4, c + half4, next)
    }

    /// Check whether every plane in this block is identically constant and
    /// matches every available above/left neighbor sample (or `1 << (bd - 1)`
    /// when neither edge is available), guaranteeing exact `DC_PRED` `skip = 1`
    /// regardless of sub-block TX decomposition (lossless `4×4` or `4:4:4` `64×64`).
    fn try_exact_dc_skip(
        &self,
        r: usize,
        c: usize,
        bsl: u8,
        avail_u: bool,
        avail_l: bool,
    ) -> Option<[u16; 3]> {
        let num_planes = self.color.chroma.num_planes();
        let (sub_x, sub_y) = self.color.chroma.subsampling();
        let mid = 1u16 << (self.color.bit_depth - 1);
        let luma_n = 4usize << bsl;
        let lx0 = (c - self.sb_mi_c) * 4;
        let ly0 = (r - self.sb_mi_r) * 4;
        let mut vals = [0u16; 3];
        for (p, slot) in vals.iter_mut().enumerate().take(num_planes) {
            let (sx, sy) = if p == 0 { (0, 0) } else { (sub_x, sub_y) };
            let lx = lx0 >> sx;
            let ly = ly0 >> sy;
            let n = luma_n >> sx;
            let val = self.scratch.src[p][ly * SB_SRC_STRIDE + lx];
            if !avail_u && !avail_l && val != mid {
                return None;
            }
            if avail_u {
                let arow = &self.scratch.recon[p]
                    [ly * SB_RECON_STRIDE + lx + 1..ly * SB_RECON_STRIDE + lx + 1 + n];
                if arow.iter().any(|&v| v != val) {
                    return None;
                }
            }
            if avail_l {
                for i in 0..n {
                    if self.scratch.recon[p][(ly + 1 + i) * SB_RECON_STRIDE + lx] != val {
                        return None;
                    }
                }
            }
            for i in 0..n {
                let srow = &self.scratch.src[p]
                    [(ly + i) * SB_SRC_STRIDE + lx..(ly + i) * SB_SRC_STRIDE + lx + n];
                if srow.iter().any(|&v| v != val) {
                    return None;
                }
            }
            *slot = val;
        }
        Some(vals)
    }

    fn emit_dc_skip_block(
        &mut self,
        r: usize,
        c: usize,
        bsl: u8,
        avail_u: bool,
        avail_l: bool,
        vals: [u16; 3],
    ) -> ImgResult<()> {
        let tile_c = c - self.mi_col_start;
        let sb_r = r - self.sb_mi_r;
        let bw4 = 1usize << bsl;
        let has_chroma = !self.color.chroma.is_mono();
        let cfl_allowed = self.is_cfl_allowed(bsl);
        encode_intra_mode_info(
            &mut self.ec,
            &mut self.cdfs,
            &self.tctx,
            &ModeInfoParams {
                tile_c,
                sb_r,
                avail_u,
                avail_l,
                skip: true,
                y_mode: IntraMode::Dc,
                uv_mode: has_chroma.then_some(UvMode::Intra(IntraMode::Dc)),
                cfl_allowed,
            },
            self.budget,
        )?;
        self.tctx
            .reset_block_coeff_ctx(tile_c, sb_r, bw4, self.color.chroma);
        self.tctx
            .record_block(tile_c, sb_r, bsl, IntraMode::Dc, true);

        let (sub_x, sub_y) = self.color.chroma.subsampling();
        let lx0 = (c - self.sb_mi_c) * 4;
        let ly0 = (r - self.sb_mi_r) * 4;
        let luma_n = 4usize << bsl;
        for (p, &val) in vals.iter().enumerate().take(self.color.chroma.num_planes()) {
            let (sx, sy) = if p == 0 { (0, 0) } else { (sub_x, sub_y) };
            let lx = lx0 >> sx;
            let ly = ly0 >> sy;
            let n = luma_n >> sx;
            for i in 0..n {
                let row = (ly + 1 + i) * SB_RECON_STRIDE + lx + 1;
                self.scratch.recon[p][row..row + n].fill(val);
            }
        }
        Ok(())
    }

    /// AV1 §8.3.2 `uv_mode` CfL-allowed condition.
    #[inline]
    fn is_cfl_allowed(&self, bsl: u8) -> bool {
        if self.lossless {
            bsl == 1 && self.color.chroma == ChromaFormat::Yuv420
        } else {
            bsl <= 3 // max(bw, bh) <= 32
        }
    }

    /// Fast variance-based split heuristic for `32×32` (`bsl=3`) and `16×16` (`bsl=2`).
    /// Keeps flat and smooth blocks large, splits textured/edge blocks down to `8×8`.
    fn should_split_lossy(&self, r: usize, c: usize, bsl: u8) -> bool {
        let lx = (c - self.sb_mi_c) * 4;
        let ly = (r - self.sb_mi_r) * 4;
        let n = 4usize << bsl;
        let shift = u32::from(self.color.bit_depth - 8);
        let q_norm = (self.qp.ac_q as u64) >> shift;
        // Scale threshold with quantizer and speed; 32x32 splits more eagerly than 16x16.
        let base = if bsl == 3 { 48u64 } else { 192u64 };
        let thresh = ((base + q_norm * 4) * self.cfg.var_scale / 8) << (2 * shift);
        let var_y = block_variance(&self.scratch.src[0], lx, ly, n);
        if var_y > thresh {
            return true;
        }
        if !self.color.chroma.is_mono() {
            let (sx, sy) = self.color.chroma.subsampling();
            let c_thresh = thresh.saturating_mul(2);
            for plane in &self.scratch.src[1..3] {
                if block_variance(plane, lx >> sx, ly >> sy, n >> sx) > c_thresh {
                    return true;
                }
            }
        }
        false
    }

    fn encode_block_lossy(
        &mut self,
        r: usize,
        c: usize,
        bsl: u8,
        avail_u: bool,
        avail_l: bool,
    ) -> ImgResult<()> {
        let tile_c = c - self.mi_col_start;
        let sb_r = r - self.sb_mi_r;
        let lx = (c - self.sb_mi_c) * 4;
        let ly = sb_r * 4;
        let log2_n = (bsl as usize) + 2; // 3, 4, or 5
        let n = 1usize << log2_n;
        let count = n * n;
        let tx_sz = TxSize::from_log2(log2_n);
        let bd = self.color.bit_depth;

        // 1. Luma intra mode selection.
        let y_edges =
            IntraEdges::from_sb_recon(&self.scratch.recon[0], lx, ly, n, avail_u, avail_l, bd);
        let mut best_y_mode = IntraMode::Dc;
        let mut best_y_cost = u64::MAX;
        for &mode in self.cfg.y_modes {
            predict_intra_square(&y_edges, mode, log2_n, &mut self.scratch.pred[..count]);
            let cost = if self.cfg.use_satd {
                satd_sq(
                    &self.scratch.src[0],
                    lx,
                    ly,
                    n,
                    &self.scratch.pred[..count],
                    self.simd(),
                )
            } else {
                sad_sq(
                    &self.scratch.src[0],
                    lx,
                    ly,
                    n,
                    &self.scratch.pred[..count],
                    self.simd(),
                )
            };
            if cost < best_y_cost {
                best_y_cost = cost;
                best_y_mode = mode;
                self.scratch.best_pred[..count].copy_from_slice(&self.scratch.pred[..count]);
                if cost == 0 {
                    break;
                }
            }
        }

        // 2. Luma residual, transform-type selection, quantization, and reconstruction.
        let (y_tx_type, y_eob) = if best_y_cost == 0 {
            (TxType::DctDct, 0)
        } else {
            fill_residual(
                &self.scratch.src[0],
                lx,
                ly,
                n,
                &self.scratch.best_pred[..count],
                &mut self.scratch.res[..count],
            );
            self.select_and_transform_luma(tx_sz, best_y_mode)
        };
        write_recon(
            &mut self.scratch.recon[0],
            lx,
            ly,
            n,
            &self.scratch.best_pred[..count],
            (y_eob > 0).then_some(&self.scratch.best_res[..count]),
            self.max_val,
        );

        // 3. Chroma intra mode selection (incl. CfL using reconstructed luma) & transform.
        let has_chroma = !self.color.chroma.is_mono();
        let cfl_allowed = self.is_cfl_allowed(bsl);
        let (sub, _) = self.color.chroma.subsampling();
        let uv_log2 = log2_n - sub;
        let uv_n = 1usize << uv_log2;
        let uv_count = uv_n * uv_n;
        let uv_tx_sz = TxSize::from_log2(uv_log2);
        let uv_x = lx >> sub;
        let uv_y = ly >> sub;

        let (uv_mode, u_eob, v_eob) = if has_chroma {
            let u_edges = IntraEdges::from_sb_recon(
                &self.scratch.recon[1],
                uv_x,
                uv_y,
                uv_n,
                avail_u,
                avail_l,
                bd,
            );
            let v_edges = IntraEdges::from_sb_recon(
                &self.scratch.recon[2],
                uv_x,
                uv_y,
                uv_n,
                avail_u,
                avail_l,
                bd,
            );
            let mut best_uv = UvMode::Intra(IntraMode::Dc);
            let mut best_uv_cost = u64::MAX;
            for &mode in self.cfg.uv_modes {
                predict_intra_square(&u_edges, mode, uv_log2, &mut self.scratch.pred[..uv_count]);
                predict_intra_square(
                    &v_edges,
                    mode,
                    uv_log2,
                    &mut self.scratch.pred_v[..uv_count],
                );
                let cost = sad_sq(
                    &self.scratch.src[1],
                    uv_x,
                    uv_y,
                    uv_n,
                    &self.scratch.pred[..uv_count],
                    self.simd(),
                ) + sad_sq(
                    &self.scratch.src[2],
                    uv_x,
                    uv_y,
                    uv_n,
                    &self.scratch.pred_v[..uv_count],
                    self.simd(),
                );
                if cost < best_uv_cost {
                    best_uv_cost = cost;
                    best_uv = UvMode::Intra(mode);
                    self.scratch.best_pred[..uv_count]
                        .copy_from_slice(&self.scratch.pred[..uv_count]);
                    self.scratch.best_pred_v[..uv_count]
                        .copy_from_slice(&self.scratch.pred_v[..uv_count]);
                    if cost == 0 {
                        break;
                    }
                }
            }

            if self.cfg.use_cfl && cfl_allowed && best_uv_cost > 0 {
                compute_cfl_luma_ac(
                    &self.scratch.recon[0],
                    uv_x,
                    uv_y,
                    uv_log2,
                    sub,
                    &mut self.scratch.cfl_ac[..uv_count],
                );
                let dc_u = u_edges.dc_value(uv_log2);
                let dc_v = v_edges.dc_value(uv_log2);
                let au = fit_cfl_alpha(
                    &self.scratch.cfl_ac[..uv_count],
                    &self.scratch.src[1],
                    uv_x,
                    uv_y,
                    uv_n,
                    dc_u,
                );
                let av = fit_cfl_alpha(
                    &self.scratch.cfl_ac[..uv_count],
                    &self.scratch.src[2],
                    uv_x,
                    uv_y,
                    uv_n,
                    dc_v,
                );
                if au != 0 || av != 0 {
                    apply_cfl(
                        &self.scratch.cfl_ac[..uv_count],
                        dc_u,
                        au,
                        self.max_val,
                        &mut self.scratch.pred[..uv_count],
                    );
                    apply_cfl(
                        &self.scratch.cfl_ac[..uv_count],
                        dc_v,
                        av,
                        self.max_val,
                        &mut self.scratch.pred_v[..uv_count],
                    );
                    // Small signaling bias for cfl_alpha_signs + alpha magnitudes.
                    let bias = (self.qp.ac_q as u64) / 2 + 8;
                    let cost = sad_sq(
                        &self.scratch.src[1],
                        uv_x,
                        uv_y,
                        uv_n,
                        &self.scratch.pred[..uv_count],
                        self.simd(),
                    ) + sad_sq(
                        &self.scratch.src[2],
                        uv_x,
                        uv_y,
                        uv_n,
                        &self.scratch.pred_v[..uv_count],
                        self.simd(),
                    ) + bias;
                    if cost < best_uv_cost {
                        best_uv = UvMode::Cfl {
                            alpha_u: au,
                            alpha_v: av,
                        };
                        self.scratch.best_pred[..uv_count]
                            .copy_from_slice(&self.scratch.pred[..uv_count]);
                        self.scratch.best_pred_v[..uv_count]
                            .copy_from_slice(&self.scratch.pred_v[..uv_count]);
                    }
                }
            }

            let uv_tx_type = if uv_tx_sz == TxSize::Tx32x32 {
                TxType::DctDct
            } else {
                best_uv.tx_type()
            };

            let ue = if best_uv_cost == 0 {
                0
            } else {
                fill_residual(
                    &self.scratch.src[1],
                    uv_x,
                    uv_y,
                    uv_n,
                    &self.scratch.best_pred[..uv_count],
                    &mut self.scratch.res[..uv_count],
                );
                tqr_block(
                    &mut self.scratch.res[..uv_count],
                    &mut self.scratch.quant_u[..uv_count],
                    &mut self.scratch.coeff[..uv_count],
                    #[cfg(not(target_arch = "wasm32"))]
                    &mut self.scratch.dq[..uv_count],
                    (uv_tx_sz, uv_tx_type, self.qp),
                    #[cfg(not(target_arch = "wasm32"))]
                    self.use_simd,
                )
            };
            write_recon(
                &mut self.scratch.recon[1],
                uv_x,
                uv_y,
                uv_n,
                &self.scratch.best_pred[..uv_count],
                (ue > 0).then_some(&self.scratch.res[..uv_count]),
                self.max_val,
            );

            let ve = if best_uv_cost == 0 {
                0
            } else {
                fill_residual(
                    &self.scratch.src[2],
                    uv_x,
                    uv_y,
                    uv_n,
                    &self.scratch.best_pred_v[..uv_count],
                    &mut self.scratch.res[..uv_count],
                );
                tqr_block(
                    &mut self.scratch.res[..uv_count],
                    &mut self.scratch.quant_v[..uv_count],
                    &mut self.scratch.coeff[..uv_count],
                    #[cfg(not(target_arch = "wasm32"))]
                    &mut self.scratch.dq[..uv_count],
                    (uv_tx_sz, uv_tx_type, self.qp),
                    #[cfg(not(target_arch = "wasm32"))]
                    self.use_simd,
                )
            };
            write_recon(
                &mut self.scratch.recon[2],
                uv_x,
                uv_y,
                uv_n,
                &self.scratch.best_pred_v[..uv_count],
                (ve > 0).then_some(&self.scratch.res[..uv_count]),
                self.max_val,
            );

            (Some(best_uv), ue, ve)
        } else {
            (None, 0, 0)
        };

        // 4. Emit mode info and residual coefficients.
        let skip = y_eob == 0 && u_eob == 0 && v_eob == 0;
        encode_intra_mode_info(
            &mut self.ec,
            &mut self.cdfs,
            &self.tctx,
            &ModeInfoParams {
                tile_c,
                sb_r,
                avail_u,
                avail_l,
                skip,
                y_mode: best_y_mode,
                uv_mode,
                cfl_allowed,
            },
            self.budget,
        )?;

        if skip {
            self.tctx
                .reset_block_coeff_ctx(tile_c, sb_r, 1usize << bsl, self.color.chroma);
        } else {
            encode_coeffs(
                &mut self.ec,
                &mut self.cdfs,
                &mut self.tctx,
                &CoeffBlockParams {
                    plane: 0,
                    x4: tile_c,
                    y4: sb_r,
                    tx_sz,
                    tx_type: y_tx_type,
                    y_mode: best_y_mode,
                    is_full_block: true,
                    lossless: false,
                    quant: &self.scratch.quant_y[..count],
                    eob: y_eob,
                },
                self.budget,
            )?;
            if has_chroma {
                let ux4 = tile_c >> sub;
                let uy4 = sb_r >> sub;
                encode_coeffs(
                    &mut self.ec,
                    &mut self.cdfs,
                    &mut self.tctx,
                    &CoeffBlockParams {
                        plane: 1,
                        x4: ux4,
                        y4: uy4,
                        tx_sz: uv_tx_sz,
                        tx_type: TxType::DctDct,
                        y_mode: best_y_mode,
                        is_full_block: true,
                        lossless: false,
                        quant: &self.scratch.quant_u[..uv_count],
                        eob: u_eob,
                    },
                    self.budget,
                )?;
                encode_coeffs(
                    &mut self.ec,
                    &mut self.cdfs,
                    &mut self.tctx,
                    &CoeffBlockParams {
                        plane: 2,
                        x4: ux4,
                        y4: uy4,
                        tx_sz: uv_tx_sz,
                        tx_type: TxType::DctDct,
                        y_mode: best_y_mode,
                        is_full_block: true,
                        lossless: false,
                        quant: &self.scratch.quant_v[..uv_count],
                        eob: v_eob,
                    },
                    self.budget,
                )?;
            }
        }

        self.tctx.record_block(tile_c, sb_r, bsl, best_y_mode, skip);
        Ok(())
    }

    fn select_and_transform_luma(&mut self, tx_sz: TxSize, y_mode: IntraMode) -> (TxType, usize) {
        let count = tx_sz.size() * tx_sz.size();
        let mut cands = [TxType::DctDct; 5];
        let n_cands = if tx_sz == TxSize::Tx32x32 || self.cfg.tx_search == 0 {
            1
        } else if self.cfg.tx_search == 1 {
            cands[0] = y_mode.default_tx_type();
            1
        } else if self.cfg.tx_search == 2 {
            let def = y_mode.default_tx_type();
            if def == TxType::DctDct {
                1
            } else {
                cands[1] = def;
                2
            }
        } else if self.cfg.tx_search == 3 {
            let def = y_mode.default_tx_type();
            if def == TxType::DctDct {
                cands[1] = TxType::Idtx;
                2
            } else {
                cands[1] = def;
                cands[2] = TxType::Idtx;
                3
            }
        } else {
            cands = TX_ALL;
            5
        };

        if n_cands == 1 {
            let tt = cands[0];
            self.scratch.best_res[..count].copy_from_slice(&self.scratch.res[..count]);
            let eob = tqr_block(
                &mut self.scratch.best_res[..count],
                &mut self.scratch.quant_y[..count],
                &mut self.scratch.coeff[..count],
                #[cfg(not(target_arch = "wasm32"))]
                &mut self.scratch.dq[..count],
                (tx_sz, tt, self.qp),
                #[cfg(not(target_arch = "wasm32"))]
                self.use_simd,
            );
            return (tt, eob);
        }

        let mut best_tt = TxType::DctDct;
        let mut best_eob = 0usize;
        let mut best_score = u64::MAX;
        let q = self.qp.ac_q as u64;
        // Approximate RD cost: SSE + lambda * estimated_bits.
        let lambda = ((q * q) / 16).max(1);
        let simd = self.simd();
        for &tt in &cands[..n_cands] {
            self.scratch.res_try[..count].copy_from_slice(&self.scratch.res[..count]);
            let eob = tqr_block(
                &mut self.scratch.res_try[..count],
                &mut self.scratch.quant_try[..count],
                &mut self.scratch.coeff[..count],
                #[cfg(not(target_arch = "wasm32"))]
                &mut self.scratch.dq[..count],
                (tx_sz, tt, self.qp),
                #[cfg(not(target_arch = "wasm32"))]
                self.use_simd,
            );
            let sse = if eob == 0 {
                sse_zero(&self.scratch.res[..count], simd)
            } else {
                sse_diff(
                    &self.scratch.res[..count],
                    &self.scratch.res_try[..count],
                    simd,
                )
            };
            let rate = estimate_coeff_bits(&self.scratch.quant_try[..count], tx_sz.scan(), eob);
            let score = sse.saturating_add(lambda.saturating_mul(rate));
            if score < best_score {
                best_score = score;
                best_tt = tt;
                best_eob = eob;
                if eob > 0 {
                    self.scratch.quant_y[..count].copy_from_slice(&self.scratch.quant_try[..count]);
                    self.scratch.best_res[..count].copy_from_slice(&self.scratch.res_try[..count]);
                }
            }
        }
        (best_tt, best_eob)
    }

    /// Encode a lossless `BLOCK_8X8` (`qindex = 0`, `ONLY_4X4`, `WHT4×4`).
    fn encode_block_lossless_8x8(
        &mut self,
        r: usize,
        c: usize,
        avail_u: bool,
        avail_l: bool,
    ) -> ImgResult<()> {
        let tile_c = c - self.mi_col_start;
        let sb_r = r - self.sb_mi_r;
        let lx = (c - self.sb_mi_c) * 4;
        let ly = sb_r * 4;
        let num_planes = self.color.chroma.num_planes();
        let has_chroma = num_planes > 1;
        let (sub, _) = self.color.chroma.subsampling();
        let bd = self.color.bit_depth;

        // Lossless reconstruction is bit-identical to source; copy the block
        // interior into `recon` upfront (outer borders stay intact) so each 4×4
        // sub-block sees exact already-reconstructed neighbors.
        for p in 0..num_planes {
            let s = if p == 0 { 0 } else { sub };
            let px = lx >> s;
            let py = ly >> s;
            let pn = 8 >> s;
            for i in 0..pn {
                let sr = (py + i) * SB_SRC_STRIDE + px;
                let rr = (py + 1 + i) * SB_RECON_STRIDE + px + 1;
                self.scratch.recon[p][rr..rr + pn]
                    .copy_from_slice(&self.scratch.src[p][sr..sr + pn]);
            }
        }

        let mut y_quants = [[0i32; 16]; 4];
        let mut y_eobs = [0usize; 4];
        let y_pos = LosslessPlanePos {
            px: lx,
            py: ly,
            grid: 2,
            avail_u,
            avail_l,
            bd,
        };
        let y_mode = self.pick_lossless_mode(0, y_pos, self.cfg.y_modes);
        let y_any = compute_lossless_plane(
            &self.scratch.src[0],
            &self.scratch.recon[0],
            y_pos,
            y_mode,
            &mut y_quants,
            &mut y_eobs,
        );

        let uv_grid = 2 >> sub;
        let mut u_quants = [[0i32; 16]; 4];
        let mut u_eobs = [0usize; 4];
        let mut v_quants = [[0i32; 16]; 4];
        let mut v_eobs = [0usize; 4];
        let (uv_mode, uv_any) = if has_chroma {
            let ux = lx >> sub;
            let uy = ly >> sub;
            let pos = LosslessPlanePos {
                px: ux,
                py: uy,
                grid: uv_grid,
                avail_u,
                avail_l,
                bd,
            };
            let mut best_m = IntraMode::Dc;
            let mut best_c = u64::MAX;
            for &m in self.cfg.uv_modes {
                let cost = lossless_plane_sad(&self.scratch.src[1], &self.scratch.recon[1], pos, m)
                    + lossless_plane_sad(&self.scratch.src[2], &self.scratch.recon[2], pos, m);
                if cost < best_c {
                    best_c = cost;
                    best_m = m;
                    if cost == 0 {
                        break;
                    }
                }
            }
            let ua = compute_lossless_plane(
                &self.scratch.src[1],
                &self.scratch.recon[1],
                pos,
                best_m,
                &mut u_quants,
                &mut u_eobs,
            );
            let va = compute_lossless_plane(
                &self.scratch.src[2],
                &self.scratch.recon[2],
                pos,
                best_m,
                &mut v_quants,
                &mut v_eobs,
            );
            (Some(UvMode::Intra(best_m)), ua || va)
        } else {
            (None, false)
        };

        let skip = !y_any && !uv_any;
        let cfl_allowed = self.is_cfl_allowed(1);
        encode_intra_mode_info(
            &mut self.ec,
            &mut self.cdfs,
            &self.tctx,
            &ModeInfoParams {
                tile_c,
                sb_r,
                avail_u,
                avail_l,
                skip,
                y_mode,
                uv_mode,
                cfl_allowed,
            },
            self.budget,
        )?;

        if skip {
            self.tctx
                .reset_block_coeff_ctx(tile_c, sb_r, 2, self.color.chroma);
        } else {
            self.emit_lossless_plane(0, (tile_c, sb_r, 2), y_mode, &y_quants, &y_eobs)?;
            if has_chroma {
                let ux4 = tile_c >> sub;
                let uy4 = sb_r >> sub;
                self.emit_lossless_plane(1, (ux4, uy4, uv_grid), y_mode, &u_quants, &u_eobs)?;
                self.emit_lossless_plane(2, (ux4, uy4, uv_grid), y_mode, &v_quants, &v_eobs)?;
            }
        }

        self.tctx.record_block(tile_c, sb_r, 1, y_mode, skip);
        Ok(())
    }

    fn pick_lossless_mode(
        &self,
        plane: usize,
        pos: LosslessPlanePos,
        modes: &[IntraMode],
    ) -> IntraMode {
        let mut best_m = IntraMode::Dc;
        let mut best_c = u64::MAX;
        for &m in modes {
            let cost =
                lossless_plane_sad(&self.scratch.src[plane], &self.scratch.recon[plane], pos, m);
            if cost < best_c {
                best_c = cost;
                best_m = m;
                if cost == 0 {
                    break;
                }
            }
        }
        best_m
    }

    fn emit_lossless_plane(
        &mut self,
        plane: usize,
        (x4, y4, grid): (usize, usize, usize),
        y_mode: IntraMode,
        quants: &[[i32; 16]; 4],
        eobs: &[usize; 4],
    ) -> ImgResult<()> {
        let is_full_block = grid == 1;
        for sy in 0..grid {
            for sx in 0..grid {
                let idx = sy * grid + sx;
                encode_coeffs(
                    &mut self.ec,
                    &mut self.cdfs,
                    &mut self.tctx,
                    &CoeffBlockParams {
                        plane,
                        x4: x4 + sx,
                        y4: y4 + sy,
                        tx_sz: TxSize::Tx4x4,
                        tx_type: TxType::DctDct,
                        y_mode,
                        is_full_block,
                        lossless: true,
                        quant: &quants[idx],
                        eob: eobs[idx],
                    },
                    self.budget,
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct LosslessPlanePos {
    px: usize,
    py: usize,
    grid: usize,
    avail_u: bool,
    avail_l: bool,
    bd: u8,
}

fn lossless_plane_sad(
    src: &[u16; SB_SRC_LEN],
    recon: &[u16; SB_RECON_LEN],
    pos: LosslessPlanePos,
    mode: IntraMode,
) -> u64 {
    let mut pred = [0u16; 16];
    let mut total = 0u64;
    for sy in 0..pos.grid {
        for sx in 0..pos.grid {
            let bx = pos.px + sx * 4;
            let by = pos.py + sy * 4;
            let edges = IntraEdges::from_sb_recon(
                recon,
                bx,
                by,
                4,
                pos.avail_u || sy > 0,
                pos.avail_l || sx > 0,
                pos.bd,
            );
            predict_intra_square(&edges, mode, 2, &mut pred);
            total += sad_square(src, bx, by, 4, &pred);
        }
    }
    total
}

fn compute_lossless_plane(
    src: &[u16; SB_SRC_LEN],
    recon: &[u16; SB_RECON_LEN],
    pos: LosslessPlanePos,
    mode: IntraMode,
    quants: &mut [[i32; 16]; 4],
    eobs: &mut [usize; 4],
) -> bool {
    let mut pred = [0u16; 16];
    let mut res = [0i32; 16];
    let mut any = false;
    let scan = TxSize::Tx4x4.scan();
    for sy in 0..pos.grid {
        for sx in 0..pos.grid {
            let idx = sy * pos.grid + sx;
            let bx = pos.px + sx * 4;
            let by = pos.py + sy * 4;
            let edges = IntraEdges::from_sb_recon(
                recon,
                bx,
                by,
                4,
                pos.avail_u || sy > 0,
                pos.avail_l || sx > 0,
                pos.bd,
            );
            predict_intra_square(&edges, mode, 2, &mut pred);
            fill_residual(src, bx, by, 4, &pred, &mut res);
            if res.iter().all(|&v| v == 0) {
                eobs[idx] = 0;
            } else {
                fwht4x4(&res, &mut quants[idx]);
                let eob = compute_eob(&quants[idx], scan);
                eobs[idx] = eob;
                any |= eob > 0;
            }
        }
    }
    any
}

#[inline]
fn fill_residual(
    src: &[u16; SB_SRC_LEN],
    lx: usize,
    ly: usize,
    n: usize,
    pred: &[u16],
    res: &mut [i32],
) {
    for i in 0..n {
        let srow = &src[(ly + i) * SB_SRC_STRIDE + lx..(ly + i) * SB_SRC_STRIDE + lx + n];
        let prow = &pred[i * n..(i + 1) * n];
        let drow = &mut res[i * n..(i + 1) * n];
        for j in 0..n {
            drow[j] = i32::from(srow[j]) - i32::from(prow[j]);
        }
    }
}

#[inline]
fn write_recon(
    recon: &mut [u16; SB_RECON_LEN],
    lx: usize,
    ly: usize,
    n: usize,
    pred: &[u16],
    res: Option<&[i32]>,
    max_val: i32,
) {
    match res {
        None => {
            for i in 0..n {
                let dst = (ly + 1 + i) * SB_RECON_STRIDE + lx + 1;
                recon[dst..dst + n].copy_from_slice(&pred[i * n..(i + 1) * n]);
            }
        }
        Some(r) => {
            for i in 0..n {
                let dst = &mut recon[(ly + 1 + i) * SB_RECON_STRIDE + lx + 1
                    ..(ly + 1 + i) * SB_RECON_STRIDE + lx + 1 + n];
                let prow = &pred[i * n..(i + 1) * n];
                let rrow = &r[i * n..(i + 1) * n];
                for j in 0..n {
                    dst[j] = (i32::from(prow[j]) + rrow[j]).clamp(0, max_val) as u16;
                }
            }
        }
    }
}

fn block_variance(src: &[u16; SB_SRC_LEN], lx: usize, ly: usize, n: usize) -> u64 {
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    for i in 0..n {
        let row = &src[(ly + i) * SB_SRC_STRIDE + lx..(ly + i) * SB_SRC_STRIDE + lx + n];
        for &v in row {
            let x = u64::from(v);
            sum += x;
            sum_sq += x * x;
        }
    }
    let cnt = (n * n) as u64;
    let mean_sq = (sum * sum) / cnt;
    sum_sq.saturating_sub(mean_sq) / cnt
}

fn estimate_coeff_bits(quant: &[i32], scan: &[u16], eob: usize) -> u64 {
    if eob == 0 {
        return 1;
    }
    let mut bits = 4u64 + u64::from(32 - (eob as u32).leading_zeros());
    for &pos in &scan[..eob] {
        let a = quant[usize::from(pos)].unsigned_abs();
        if a == 0 {
            bits += 1;
        } else {
            bits += 2 + 2 * u64::from(32 - a.leading_zeros());
        }
    }
    bits
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn tqr_block(
    res_io: &mut [i32],
    quant: &mut [i32],
    scratch: &mut [i32],
    #[cfg(not(target_arch = "wasm32"))] dq: &mut [i32],
    (tx_sz, tx_type, qp): (TxSize, TxType, QuantParams),
    #[cfg(not(target_arch = "wasm32"))] use_simd: bool,
) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        transform_quant_reconstruct_fast(
            res_io,
            quant,
            scratch,
            dq,
            TxBlockCfg {
                tx_sz,
                tx_type,
                qp,
                use_simd,
            },
        )
    }
    #[cfg(target_arch = "wasm32")]
    {
        transform_quant_reconstruct(res_io, quant, scratch, tx_sz, tx_type, qp)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sad_sq(
    src: &[u16; SB_SRC_LEN],
    lx: usize,
    ly: usize,
    n: usize,
    pred: &[u16],
    use_simd: bool,
) -> u64 {
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    if use_simd {
        return libimg_simd::av1_sad_u16(&src[ly * SB_SRC_STRIDE + lx..], SB_SRC_STRIDE, pred, n);
    }
    let _ = use_simd;
    sad_square(src, lx, ly, n, pred)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn satd_sq(
    src: &[u16; SB_SRC_LEN],
    lx: usize,
    ly: usize,
    n: usize,
    pred: &[u16],
    use_simd: bool,
) -> u64 {
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    if use_simd {
        return libimg_simd::av1_satd_u16(&src[ly * SB_SRC_STRIDE + lx..], SB_SRC_STRIDE, pred, n);
    }
    let _ = use_simd;
    satd_square(src, lx, ly, n, pred)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sse_diff(a: &[i32], b: &[i32], use_simd: bool) -> u64 {
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    if use_simd {
        return libimg_simd::av1_sse_i32(a, b);
    }
    let _ = use_simd;
    let mut sse = 0u64;
    for (&orig, &rec) in a.iter().zip(b) {
        let d = i64::from(orig - rec);
        sse += (d * d) as u64;
    }
    sse
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sse_zero(a: &[i32], use_simd: bool) -> u64 {
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    if use_simd {
        static ZERO_1024: [i32; 1024] = [0; 1024];
        return libimg_simd::av1_sse_i32(a, &ZERO_1024[..a.len()]);
    }
    let _ = use_simd;
    let mut sse = 0u64;
    for &orig in a {
        let d = i64::from(orig);
        sse += (d * d) as u64;
    }
    sse
}
