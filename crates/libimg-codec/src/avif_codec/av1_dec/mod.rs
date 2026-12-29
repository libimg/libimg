//! Clean-room, `#![forbid(unsafe_code)]`, pure-Rust AV1 OBU bitstream decoder
//! and `av1C` parser implemented strictly from the AOMedia AV1 Bitstream &
//! Decoding Process Specification `v1.0.0-errata1` and AV1-ISOBMFF §2.3.3.
//!
//! All input-sized frame, reference-frame (DPB), tile, and superblock/MI
//! buffers are allocated via [`LiveBudget`] (`try_reserve_exact`), with
//! dimension and tile-count checks enforced prior to allocation.

mod bit;
mod filter;
mod inter;
mod intra;
mod mv;
mod obu;
mod syntax;
mod tx;

use std::sync::Arc;

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::av1_common::{LiveBudget, round2_i32};
use super::av1_tables as t;
use bit::{BitReader, CdfContext};
use filter::{
    GrainCtx, LoopFilterCtx, apply_cdef, apply_film_grain, apply_loop_filter,
    apply_loop_restoration, apply_superres, count_units_in_frame,
};
use inter::InterScratch;
use mv::{TileBounds, motion_field_estimation};
pub(in crate::avif_codec) use obu::read_av1c;
use obu::{
    FrameHeader, HeaderParseCtx, INTRA_FRAME, KEY_FRAME, LAST_FRAME, NUM_REF_FRAMES, OBU_FRAME,
    OBU_FRAME_HEADER, OBU_METADATA, OBU_PADDING, OBU_REDUNDANT_FRAME_HEADER, OBU_SEQUENCE_HEADER,
    OBU_TEMPORAL_DELIMITER, OBU_TILE_GROUP, OBU_TILE_LIST, PRIMARY_REF_NONE, REF_NONE,
    REFS_PER_FRAME, RESTORE_NONE, RefSlotMeta, SequenceHeader, TOTAL_REFS_PER_FRAME, next_obu,
    parse_metadata_obu, parse_padding_obu, parse_sequence_header, parse_tile_list_obu,
    parse_uncompressed_header,
};
use syntax::{DecodeTileArgs, TileBuffers, decode_tile};

// Block sizes (§6.10.4).
pub(super) const BLOCK_4X4: u8 = 0;
pub(super) const BLOCK_8X8: u8 = 3;
pub(super) const BLOCK_32X32: u8 = 9;
pub(super) const BLOCK_64X64: u8 = 12;
pub(super) const BLOCK_128X128: u8 = 15;

// Inter YMode values (§6.10.22).
pub(super) const NEARESTMV: u8 = 14;
pub(super) const NEARMV: u8 = 15;
pub(super) const GLOBALMV: u8 = 16;
pub(super) const NEWMV: u8 = 17;
pub(super) const NEAREST_NEARESTMV: u8 = 18;
pub(super) const NEAR_NEARMV: u8 = 19;
pub(super) const NEAREST_NEWMV: u8 = 20;
pub(super) const NEW_NEARESTMV: u8 = 21;
pub(super) const NEAR_NEWMV: u8 = 22;
pub(super) const NEW_NEARMV: u8 = 23;
pub(super) const GLOBAL_GLOBALMV: u8 = 24;
pub(super) const NEW_NEWMV: u8 = 25;

// Motion modes (§6.10.26).
pub(super) const SIMPLE: u8 = 0;
pub(super) const OBMC: u8 = 1;
pub(super) const LOCALWARP: u8 = 2;

// Inter-intra modes (§6.10.27).
pub(super) const II_DC_PRED: u8 = 0;
pub(super) const II_V_PRED: u8 = 1;
pub(super) const II_H_PRED: u8 = 2;
pub(super) const II_SMOOTH_PRED: u8 = 3;

// Compound types (§6.10.28).
pub(super) const COMPOUND_WEDGE: u8 = 0;
pub(super) const COMPOUND_DIFFWTD: u8 = 1;
pub(super) const COMPOUND_AVERAGE: u8 = 2;
pub(super) const COMPOUND_INTRA: u8 = 3;
pub(super) const COMPOUND_DISTANCE: u8 = 4;

// Packed `MiBase.flags` bits.
pub(super) const MI_FLAG_DECODED: u8 = 1 << 0;
pub(super) const MI_FLAG_IS_INTER: u8 = 1 << 1;
pub(super) const MI_FLAG_SKIP: u8 = 1 << 2;
pub(super) const MI_FLAG_SKIP_MODE: u8 = 1 << 3;

const REFMVS_LIMIT: i32 = (1 << 12) - 1;
const MI_SIZE: usize = 4;

pub(super) type Mv = [i32; 2];

/// AV1 §5.11.38 `get_plane_residual_size(subsize, plane)`.
#[inline]
pub(super) fn get_plane_residual_size(subsize: u8, plane: usize, sx: usize, sy: usize) -> u8 {
    if plane == 0 {
        subsize
    } else {
        t::SUBSAMPLED_SIZE[usize::from(subsize)][sx][sy]
    }
}

/// Decoded AV1 plane sample storage (8-bit or 10/12-bit).
#[derive(Clone, Debug)]
pub(in crate::avif_codec) enum Samples {
    Eight(Vec<u8>),
    High(Vec<u16>),
}

impl Samples {
    fn empty(high: bool) -> Self {
        if high {
            Self::High(Vec::new())
        } else {
            Self::Eight(Vec::new())
        }
    }

    fn alloc(len: usize, high: bool, live: &mut LiveBudget<'_>) -> ImgResult<Self> {
        if len == 0 {
            return Ok(Self::empty(high));
        }
        if high {
            Ok(Self::High(live.alloc_filled(len, 0u16)?))
        } else {
            Ok(Self::Eight(live.alloc_filled(len, 0u8)?))
        }
    }

    fn clone_budgeted(&self, live: &mut LiveBudget<'_>) -> ImgResult<Self> {
        match self {
            Self::Eight(v) => Ok(Self::Eight(live.clone_slice(v)?)),
            Self::High(v) => Ok(Self::High(live.clone_slice(v)?)),
        }
    }

    fn byte_len(&self) -> u64 {
        match self {
            Self::Eight(v) => v.capacity() as u64,
            Self::High(v) => (v.capacity() as u64) * 2,
        }
    }

    fn release(self, live: &mut LiveBudget<'_>) {
        match self {
            Self::Eight(v) => live.release_vec(v),
            Self::High(v) => live.release_vec(v),
        }
    }

    #[inline]
    pub(in crate::avif_codec) fn get(&self, idx: usize) -> u16 {
        match self {
            Self::Eight(v) => u16::from(v[idx]),
            Self::High(v) => v[idx],
        }
    }

    #[inline]
    pub(super) fn set(&mut self, idx: usize, val: u16) {
        match self {
            Self::Eight(v) => v[idx] = val as u8,
            Self::High(v) => v[idx] = val,
        }
    }

    #[inline]
    pub(super) fn as_plane_ref(&self) -> PlaneRef<'_> {
        match self {
            Self::Eight(v) => PlaneRef::Eight(v),
            Self::High(v) => PlaneRef::High(v),
        }
    }

    #[inline]
    pub(super) fn as_plane_mut(&mut self) -> PlaneMut<'_> {
        match self {
            Self::Eight(v) => PlaneMut::Eight(v),
            Self::High(v) => PlaneMut::High(v),
        }
    }
}

/// Borrowed read-only view of one 8-bit or high-bit-depth sample plane.
#[derive(Clone, Copy)]
pub(super) enum PlaneRef<'a> {
    Eight(&'a [u8]),
    High(&'a [u16]),
}

impl PlaneRef<'_> {
    #[inline]
    pub(super) fn get(self, idx: usize) -> u16 {
        match self {
            Self::Eight(v) => u16::from(v[idx]),
            Self::High(v) => v[idx],
        }
    }
}

/// Borrowed mutable view of one 8-bit or high-bit-depth sample plane.
pub(super) enum PlaneMut<'a> {
    Eight(&'a mut [u8]),
    High(&'a mut [u16]),
}

impl PlaneMut<'_> {
    #[inline]
    pub(super) fn get(&self, idx: usize) -> u16 {
        match self {
            Self::Eight(v) => u16::from(v[idx]),
            Self::High(v) => v[idx],
        }
    }

    #[inline]
    pub(super) fn set(&mut self, idx: usize, val: u16) {
        match self {
            Self::Eight(v) => v[idx] = val as u8,
            Self::High(v) => v[idx] = val,
        }
    }

    #[inline]
    pub(super) fn fill_row(&mut self, off: usize, len: usize, val: u16) {
        match self {
            Self::Eight(v) => v[off..off + len].fill(val as u8),
            Self::High(v) => v[off..off + len].fill(val),
        }
    }

    #[inline]
    pub(super) fn write_row(&mut self, off: usize, src: &[u16]) {
        match self {
            Self::Eight(v) => {
                let dst = &mut v[off..off + src.len()];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = s as u8;
                }
            }
            Self::High(v) => {
                v[off..off + src.len()].copy_from_slice(src);
            }
        }
    }
}

/// Decoded AV1 output picture (YCbCr / GBR / monochrome, pre-YUV-to-RGB).
#[derive(Debug)]
pub(in crate::avif_codec) struct Picture {
    pub(in crate::avif_codec) width: usize,
    pub(in crate::avif_codec) height: usize,
    pub(in crate::avif_codec) bit_depth: u8,
    pub(in crate::avif_codec) subsampling_x: bool,
    pub(in crate::avif_codec) subsampling_y: bool,
    pub(in crate::avif_codec) monochrome: bool,
    pub(in crate::avif_codec) y: Samples,
    pub(in crate::avif_codec) u: Samples,
    pub(in crate::avif_codec) v: Samples,
    pub(in crate::avif_codec) y_stride: usize,
    pub(in crate::avif_codec) uv_stride: usize,
    /// When non-zero, 8-bit 4:4:4 `Y`, `U`, `V` rows are packed row-interleaved
    /// inside `y` at offsets `0`, `packed_pw`, `2 * packed_pw` with
    /// `y_stride == uv_stride == 3 * packed_pw`, and `u`/`v` are empty.
    pub(in crate::avif_codec) packed_pw: usize,
    pub(in crate::avif_codec) matrix_coefficients: u8,
    pub(in crate::avif_codec) full_range: bool,
}

pub(super) struct FramePlanes {
    pub(super) y: Samples,
    u: Samples,
    v: Samples,
    pub(super) y_stride: usize,
    pub(super) uv_stride: usize,
    pub(super) packed_pw: usize,
}

impl FramePlanes {
    pub(super) fn alloc(
        y_wh: (usize, usize),
        uv_wh: (usize, usize),
        high: bool,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        let y_len = y_wh.0.checked_mul(y_wh.1).ok_or_else(|| {
            ImgError::overflow("av1_y_plane", Some(y_wh.0 as u64), Some(y_wh.1 as u64))
        })?;
        // Pack 8-bit 4:4:4 planes row-interleaved in one buffer (`[Y | U | V]` per row)
        // so `picture_into_rgb_with_simd` converts in place with zero second RGB allocation.
        if !high && y_wh == uv_wh && y_wh.0 > 0 && y_wh.1 > 0 {
            let total = y_len
                .checked_mul(3)
                .ok_or_else(|| ImgError::overflow("av1_yuv_planes", Some(y_len as u64), Some(3)))?;
            let stride = y_wh.0 * 3;
            let y = Samples::alloc(total, false, live)?;
            return Ok(Self {
                y,
                u: Samples::empty(false),
                v: Samples::empty(false),
                y_stride: stride,
                uv_stride: stride,
                packed_pw: y_wh.0,
            });
        }
        let uv_len = uv_wh.0.checked_mul(uv_wh.1).ok_or_else(|| {
            ImgError::overflow("av1_uv_plane", Some(uv_wh.0 as u64), Some(uv_wh.1 as u64))
        })?;
        // Allocate `y` last so `picture_into_rgb_with_simd` can grow `y` in place
        // into the packed RGB output buffer once decoder scratch is dropped.
        let u = Samples::alloc(uv_len, high, live)?;
        let v = match Samples::alloc(uv_len, high, live) {
            Ok(s) => s,
            Err(e) => {
                u.release(live);
                return Err(e);
            }
        };
        let y = match Samples::alloc(y_len, high, live) {
            Ok(s) => s,
            Err(e) => {
                u.release(live);
                v.release(live);
                return Err(e);
            }
        };
        Ok(Self {
            y,
            u,
            v,
            y_stride: y_wh.0,
            uv_stride: uv_wh.0,
            packed_pw: 0,
        })
    }

    pub(super) fn clone_budgeted(&self, live: &mut LiveBudget<'_>) -> ImgResult<Self> {
        let y = self.y.clone_budgeted(live)?;
        let u = match self.u.clone_budgeted(live) {
            Ok(s) => s,
            Err(e) => {
                y.release(live);
                return Err(e);
            }
        };
        let v = match self.v.clone_budgeted(live) {
            Ok(s) => s,
            Err(e) => {
                y.release(live);
                u.release(live);
                return Err(e);
            }
        };
        Ok(Self {
            y,
            u,
            v,
            y_stride: self.y_stride,
            uv_stride: self.uv_stride,
            packed_pw: self.packed_pw,
        })
    }

    pub(super) fn byte_len(&self) -> u64 {
        self.y.byte_len() + self.u.byte_len() + self.v.byte_len()
    }

    pub(super) fn release(self, live: &mut LiveBudget<'_>) {
        self.y.release(live);
        self.u.release(live);
        self.v.release(live);
    }

    #[inline]
    pub(super) fn plane(&self, p: usize) -> (PlaneRef<'_>, usize) {
        if self.packed_pw != 0
            && let Samples::Eight(buf) = &self.y
        {
            let off = p.min(2) * self.packed_pw;
            return (PlaneRef::Eight(&buf[off..]), self.y_stride);
        }
        match p {
            0 => (self.y.as_plane_ref(), self.y_stride),
            1 => (self.u.as_plane_ref(), self.uv_stride),
            _ => (self.v.as_plane_ref(), self.uv_stride),
        }
    }

    #[inline]
    pub(super) fn plane_mut(&mut self, p: usize) -> (PlaneMut<'_>, usize) {
        if self.packed_pw != 0 {
            let off = p.min(2) * self.packed_pw;
            return match &mut self.y {
                Samples::Eight(buf) => (PlaneMut::Eight(&mut buf[off..]), self.y_stride),
                Samples::High(buf) => (PlaneMut::High(&mut buf[off..]), self.y_stride),
            };
        }
        match p {
            0 => (self.y.as_plane_mut(), self.y_stride),
            1 => (self.u.as_plane_mut(), self.uv_stride),
            _ => (self.v.as_plane_mut(), self.uv_stride),
        }
    }
}

/// Compact 8-byte per-4×4-MI state stored for every frame.
#[derive(Clone, Copy, Default)]
pub(super) struct MiBase {
    pub(super) y_mode: u8,
    pub(super) uv_mode: u8,
    pub(super) mi_size: u8,
    pub(super) seg_id: u8,
    pub(super) inter_tx: u8,
    pub(super) lf_tx_y: u8,
    pub(super) lf_tx_uv: u8,
    pub(super) flags: u8,
}

/// Extra per-4×4-MI state allocated only for inter or IntraBC frames.
#[derive(Clone, Copy)]
pub(super) struct MiInter {
    pub(super) mvs: [Mv; 2],
    pub(super) ref_frames: [i8; 2],
    pub(super) interp_filters: [u8; 2],
    pub(super) comp_group_idx: u8,
    pub(super) compound_idx: u8,
}

impl Default for MiInter {
    fn default() -> Self {
        Self {
            mvs: [[0, 0]; 2],
            ref_frames: [INTRA_FRAME, REF_NONE],
            interp_filters: [0, 0],
            comp_group_idx: 0,
            compound_idx: 1,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct LrUnit {
    pub(super) lr_type: u8,
    pub(super) sgr_set: u8,
    pub(super) sgr_xqd: [i8; 2],
    pub(super) wiener: [[i8; 3]; 2],
}

#[derive(Clone, Copy, Default)]
pub(super) struct PalEntry {
    pub(super) size: u8,
    pub(super) colors: [u16; 8],
}

enum SavedCdfs {
    Default(u8),
    Adapted(Box<[CdfContext]>),
}

impl SavedCdfs {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Default(_) => 0,
            Self::Adapted(b) => (b.len() * size_of::<CdfContext>()) as u64,
        }
    }

    fn load(&self) -> CdfContext {
        match self {
            Self::Default(q) => CdfContext::new_default(*q),
            Self::Adapted(b) => b[0],
        }
    }

    fn from_adapted(cdfs: CdfContext, live: &mut LiveBudget<'_>) -> ImgResult<Self> {
        let mut v = live.alloc_vec::<CdfContext>(1)?;
        v.push(cdfs);
        Ok(Self::Adapted(v.into_boxed_slice()))
    }
}

struct RefFrame {
    meta: RefSlotMeta,
    mono_chrome: bool,
    matrix_coefficients: u8,
    full_range: bool,
    mi_cols: usize,
    mi_rows: usize,
    saved_order_hints: [i32; TOTAL_REFS_PER_FRAME],
    planes: FramePlanes,
    saved_seg_ids: Vec<u8>,
    saved_mf_ref: Vec<i8>,
    saved_mf_mv: Vec<[i16; 2]>,
    saved_cdfs: SavedCdfs,
    byte_len: u64,
}

/// Inline-or-budgeted-heap buffer avoiding tiny heap allocations on `<= 16×16`
/// tiles while routing every heap allocation strictly through [`LiveBudget`].
enum SmallBuf<T, const N: usize> {
    Inline { len: usize, data: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    fn empty() -> Self {
        Self::Inline {
            len: 0,
            data: [T::default(); N],
        }
    }

    fn alloc_filled(len: usize, val: T, live: &mut LiveBudget<'_>) -> ImgResult<Self> {
        if len <= N {
            Ok(Self::Inline {
                len,
                data: [val; N],
            })
        } else {
            Ok(Self::Heap(live.alloc_filled(len, val)?))
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, data } => &data[..*len],
            Self::Heap(v) => v,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, data } => &mut data[..*len],
            Self::Heap(v) => v,
        }
    }

    fn heap_bytes(&self) -> u64 {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(v) => (v.capacity() * size_of::<T>()) as u64,
        }
    }

    fn release(self, live: &mut LiveBudget<'_>) {
        if let Self::Heap(v) = self {
            live.release_vec(v);
        }
    }
}

/// Exact maximum MI coordinate reached by `decode_partition` along one axis
/// for even `mi_dim >= 2`, `other_mi_dim >= 2`, and `sb_size4` (16 or 32).
///
/// Accounts for `PARTITION_VERT` / `PARTITION_HORZ` at `!hasCols && hasRows`
/// (which emits a block of width `b / 2` up to `max_b_other / 2`) while
/// keeping tiny square frames (e.g. `8×8`) exact at `mi_dim`.
#[inline]
fn plane_alloc_mi(mi_dim: usize, other_mi_dim: usize, sb_size4: usize) -> usize {
    let base = ((mi_dim - 1) / sb_size4) * sb_size4;
    let rem = mi_dim - base;
    let max_b_other = if other_mi_dim > sb_size4 / 2 {
        sb_size4
    } else {
        other_mi_dim.next_power_of_two()
    };
    base + rem.next_power_of_two().max(max_b_other / 2)
}

struct FrameWork {
    fh: FrameHeader,
    header_bytes: Vec<u8>,
    next_tile: usize,
    planes: FramePlanes,
    mi: SmallBuf<MiBase, 16>,
    inter_mi: Vec<MiInter>,
    delta_lfs: Vec<[i8; 4]>,
    cdef_idx: Vec<i8>,
    lr_units: [Vec<LrUnit>; 3],
    prev_seg_ids: Vec<u8>,
    mfmv: Vec<[i16; 2]>,
    /// Packed per-4×4 above context: bits `0..6` = `cul_level.min(63)`, bits `6..8` = signed
    /// `dc_sign` (`0x00` = 0, `0x40` = +1, `0xC0` = -1, decoded via `(b as i8) >> 6`).
    above_level: [SmallBuf<u8, 16>; 3],
    above_seg_pred: Vec<u8>,
    above_pal: [Vec<PalEntry>; 2],
    inter_scratch: Option<InterScratch>,
    frame_cdfs: SavedCdfs,
    saved_cdfs: Option<SavedCdfs>,
}

impl FrameWork {
    fn alloc(
        seq: &SequenceHeader,
        fh: FrameHeader,
        refs: &[Option<Arc<RefFrame>>; NUM_REF_FRAMES],
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Self> {
        let mc = fh.mi_cols;
        let mr = fh.mi_rows;
        let mi_cnt = mc
            .checked_mul(mr)
            .ok_or_else(|| ImgError::overflow("av1_mi_count", Some(mc as u64), Some(mr as u64)))?;
        let sb4 = if seq.use_128x128_superblock { 32 } else { 16 };
        let alloc_mc = plane_alloc_mi(mc, mr, sb4);
        let alloc_mr = plane_alloc_mi(mr, mc, sb4);
        let y_w = alloc_mc * MI_SIZE;
        let y_h = alloc_mr * MI_SIZE;
        let sx = usize::from(seq.color.subsampling_x);
        let sy = usize::from(seq.color.subsampling_y);
        let uv_wh = if seq.color.num_planes > 1 {
            ((alloc_mc >> sx) * MI_SIZE, (alloc_mr >> sy) * MI_SIZE)
        } else {
            (0, 0)
        };
        let planes = FramePlanes::alloc((y_w, y_h), uv_wh, seq.color.bit_depth > 8, live)?;
        let mi = SmallBuf::alloc_filled(mi_cnt, MiBase::default(), live)?;
        let need_inter = !fh.frame_is_intra || fh.allow_intrabc;
        let inter_mi = if need_inter {
            live.alloc_filled(mi_cnt, MiInter::default())?
        } else {
            Vec::new()
        };
        let delta_lfs = if fh.delta_lf_present {
            live.alloc_filled(mi_cnt, [0i8; 4])?
        } else {
            Vec::new()
        };
        let cdef_idx = if seq.enable_cdef && !fh.coded_lossless && !fh.allow_intrabc {
            let n = mc.div_ceil(16) * mr.div_ceil(16);
            live.alloc_filled(n, -1i8)?
        } else {
            Vec::new()
        };
        let mut lr_units = [Vec::new(), Vec::new(), Vec::new()];
        if fh.uses_lr && !fh.allow_intrabc {
            for (p, slot) in lr_units.iter_mut().enumerate().take(seq.color.num_planes) {
                if fh.frame_restoration_type[p] != RESTORE_NONE {
                    let (sub_x, sub_y) = if p == 0 { (0, 0) } else { (sx, sy) };
                    let us = fh.loop_restoration_size[p] as usize;
                    let ur = count_units_in_frame(
                        us,
                        round2_i32(fh.frame_height as i32, sub_y as u32) as usize,
                    );
                    let uc = count_units_in_frame(
                        us,
                        round2_i32(fh.upscaled_width as i32, sub_x as u32) as usize,
                    );
                    *slot = live.alloc_filled(ur * uc, LrUnit::default())?;
                }
            }
        }

        // §6.8.2 load_previous_segment_ids() & load_cdfs() / init_*_cdfs().
        let (prev_seg_ids, frame_cdfs) = if fh.primary_ref_frame == PRIMARY_REF_NONE {
            (Vec::new(), SavedCdfs::Default(fh.base_q_idx))
        } else {
            let prev_slot = fh.ref_frame_idx[usize::from(fh.primary_ref_frame)];
            let prev = refs[prev_slot].as_deref().ok_or_else(|| {
                ImgError::malformed("AV1 primary_ref_frame references empty DPB slot", None)
            })?;
            let segs = if fh.segmentation_enabled
                && prev.mi_cols == mc
                && prev.mi_rows == mr
                && !prev.saved_seg_ids.is_empty()
            {
                live.clone_slice(&prev.saved_seg_ids)?
            } else {
                Vec::new()
            };
            let cdfs = match &prev.saved_cdfs {
                SavedCdfs::Default(q) => SavedCdfs::Default(*q),
                SavedCdfs::Adapted(b) => SavedCdfs::from_adapted(b[0], live)?,
            };
            (segs, cdfs)
        };

        let mfmv = if fh.use_ref_frame_mvs {
            let n = REFS_PER_FRAME
                .checked_mul(mc >> 1)
                .and_then(|v| v.checked_mul(mr >> 1))
                .ok_or_else(|| ImgError::overflow("av1_mfmv", Some(mc as u64), Some(mr as u64)))?;
            let mut buf = live.alloc_filled(n, [mv::INVALID_MFMV; 2])?;
            let active = gather_active_refs(&fh, refs);
            motion_field_estimation(seq, &fh, &active, &mut buf);
            buf
        } else {
            Vec::new()
        };

        let mut above_level = [SmallBuf::empty(), SmallBuf::empty(), SmallBuf::empty()];
        for (p, slot) in above_level
            .iter_mut()
            .enumerate()
            .take(seq.color.num_planes)
        {
            let n = if p == 0 { mc } else { mc >> sx };
            *slot = SmallBuf::alloc_filled(n, 0u8, live)?;
        }
        let above_seg_pred = if fh.segmentation_enabled && fh.segmentation_temporal_update {
            live.alloc_filled(mc, 0u8)?
        } else {
            Vec::new()
        };
        let mut above_pal = [Vec::new(), Vec::new()];
        if fh.allow_screen_content_tools {
            above_pal[0] = live.alloc_filled(mc, PalEntry::default())?;
            if seq.color.num_planes > 1 {
                above_pal[1] = live.alloc_filled(mc, PalEntry::default())?;
            }
        }
        let inter_scratch = if need_inter {
            let sb_px = sb4 * MI_SIZE;
            let area = sb_px.min(y_w) * sb_px.min(y_h);
            let pred0 = live.alloc_filled(area, 0i32)?;
            let pred1 = if !fh.frame_is_intra && (fh.reference_select || fh.skip_mode_present) {
                live.alloc_filled(area, 0i32)?
            } else {
                Vec::new()
            };
            let mask = if !fh.frame_is_intra
                && (seq.enable_masked_compound || seq.enable_interintra_compound)
            {
                live.alloc_filled(area, 0u8)?
            } else {
                Vec::new()
            };
            Some(InterScratch {
                pred0,
                pred1,
                mask,
                mask_stride: 0,
                local_warp: None,
            })
        } else {
            None
        };

        Ok(Self {
            fh,
            header_bytes: Vec::new(),
            next_tile: 0,
            planes,
            mi,
            inter_mi,
            delta_lfs,
            cdef_idx,
            lr_units,
            prev_seg_ids,
            mfmv,
            above_level,
            above_seg_pred,
            above_pal,
            inter_scratch,
            frame_cdfs,
            saved_cdfs: None,
        })
    }

    fn byte_len(&self) -> u64 {
        let mut n = self.planes.byte_len()
            + (self.header_bytes.capacity() as u64)
            + self.mi.heap_bytes()
            + (self.inter_mi.capacity() * size_of::<MiInter>()) as u64
            + (self.delta_lfs.capacity() * 4) as u64
            + (self.cdef_idx.capacity() as u64)
            + (self.prev_seg_ids.capacity() as u64)
            + (self.mfmv.capacity() * 4) as u64
            + (self.above_seg_pred.capacity() as u64)
            + self.frame_cdfs.byte_len()
            + self.saved_cdfs.as_ref().map_or(0, SavedCdfs::byte_len);
        for v in &self.lr_units {
            n += (v.capacity() * size_of::<LrUnit>()) as u64;
        }
        for buf in &self.above_level {
            n += buf.heap_bytes();
        }
        for v in &self.above_pal {
            n += (v.capacity() * size_of::<PalEntry>()) as u64;
        }
        if let Some(sc) = &self.inter_scratch {
            n += (sc.pred0.capacity() * 4 + sc.pred1.capacity() * 4 + sc.mask.capacity()) as u64;
        }
        n
    }

    fn release_tile_scratch(&mut self, live: &mut LiveBudget<'_>) {
        live.release_vec(std::mem::take(&mut self.header_bytes));
        live.release_vec(std::mem::take(&mut self.mfmv));
        for slot in &mut self.above_level {
            std::mem::replace(slot, SmallBuf::empty()).release(live);
        }
        live.release_vec(std::mem::take(&mut self.above_seg_pred));
        for pal in &mut self.above_pal {
            live.release_vec(std::mem::take(pal));
        }
        if let Some(sc) = self.inter_scratch.take() {
            live.release_vec(sc.pred0);
            live.release_vec(sc.pred1);
            live.release_vec(sc.mask);
        }
    }
}

fn gather_active_refs<'a>(
    fh: &FrameHeader,
    refs: &'a [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
) -> [Option<&'a RefFrame>; REFS_PER_FRAME] {
    std::array::from_fn(|i| refs[fh.ref_frame_idx[i]].as_deref())
}

/// Stateful AV1 OBU decoder (supports both still AVIF items and multi-frame
/// `avis` sequences with an 8-slot DPB).
pub(in crate::avif_codec) struct Decoder {
    seq: Option<SequenceHeader>,
    refs: [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    ref_meta: [RefSlotMeta; NUM_REF_FRAMES],
    pending: Option<FrameWork>,
    total_bytes: u64,
    simd: bool,
}

impl Decoder {
    pub(in crate::avif_codec) fn new() -> Self {
        Self {
            seq: None,
            refs: std::array::from_fn(|_| None),
            ref_meta: [RefSlotMeta::default(); NUM_REF_FRAMES],
            pending: None,
            total_bytes: 0,
            simd: false,
        }
    }

    /// Enable or disable runtime-detected `libimg-simd` 8-bit AV1 decode kernels.
    #[inline]
    pub(in crate::avif_codec) fn set_simd(&mut self, simd: bool) {
        self.simd = simd;
    }

    /// Construct a decoder initialized from an `av1C` `AV1CodecConfigurationRecord`.
    pub(in crate::avif_codec) fn from_av1c(
        av1c: &[u8],
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let cfg = read_av1c(av1c)?;
        let mut dec = Self::new();
        let mut pos = 0usize;
        while pos < cfg.config_obus.len() {
            let pkt = next_obu(cfg.config_obus, &mut pos)?;
            match pkt.obu_type {
                OBU_SEQUENCE_HEADER => {
                    let seq = parse_sequence_header(pkt.payload)?;
                    budget.check_dimensions(seq.max_frame_width, seq.max_frame_height)?;
                    dec.seq = Some(seq);
                }
                OBU_METADATA => parse_metadata_obu(pkt.payload)?,
                OBU_PADDING => parse_padding_obu(pkt.payload)?,
                OBU_TEMPORAL_DELIMITER => {
                    if !pkt.payload.is_empty() {
                        return Err(ImgError::malformed(
                            "non-empty AV1 temporal delimiter OBU",
                            None,
                        ));
                    }
                }
                _ => {
                    return Err(ImgError::malformed(
                        format!("unexpected OBU type {} in av1C configOBUs", pkt.obu_type),
                        None,
                    ));
                }
            }
        }
        Ok(dec)
    }

    fn retained_bytes(&self) -> u64 {
        let mut seen = [std::ptr::null::<RefFrame>(); NUM_REF_FRAMES];
        let mut n_seen = 0usize;
        let mut total = 0u64;
        for slot in self.refs.iter().flatten() {
            let ptr = Arc::as_ptr(slot);
            if !seen[..n_seen].contains(&ptr) {
                seen[n_seen] = ptr;
                n_seen += 1;
                total += slot.byte_len;
            }
        }
        if let Some(p) = &self.pending {
            total += p.byte_len();
        }
        total
    }

    fn drop_ref_slot(&mut self, idx: usize, live: &mut LiveBudget<'_>) {
        if let Some(old) = self.refs[idx].take()
            && Arc::strong_count(&old) == 1
        {
            live.release(old.byte_len);
        }
    }

    fn clear_refs(&mut self, live: &mut LiveBudget<'_>) {
        for i in 0..NUM_REF_FRAMES {
            self.drop_ref_slot(i, live);
            self.ref_meta[i] = RefSlotMeta::default();
        }
    }

    fn drop_pending(&mut self, live: &mut LiveBudget<'_>) {
        if let Some(p) = self.pending.take() {
            live.release(p.byte_len());
        }
    }

    /// Decode a sequence of low-overhead AV1 OBUs under `budget`.
    ///
    /// When `retain_refs` is `false`, the decoder skips persisting a shown
    /// frame into the DPB once the end of `data` is reached (avoiding a
    /// redundant reference-frame clone for single-frame still decodes).
    pub(in crate::avif_codec) fn decode(
        &mut self,
        data: &[u8],
        budget: &ResourceBudget,
        retain_refs: bool,
    ) -> ImgResult<Vec<Picture>> {
        let retained = self.retained_bytes();
        let mut live = LiveBudget::with_initial(budget, retained, self.total_bytes)?;
        let res = self.decode_inner(data, retain_refs, &mut live);
        self.total_bytes = live.total();
        if res.is_err() {
            self.pending = None;
        }
        res
    }

    /// Cumulative heap bytes charged across all `decode` calls on this decoder.
    pub(super) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Seed cumulative heap bytes when replacing a decoder mid-track so
    /// `ResourceBudget::max_total_bytes` cannot be reset on retry.
    pub(super) fn carry_total_bytes(&mut self, prev: u64) {
        self.total_bytes = self.total_bytes.saturating_add(prev);
    }

    fn decode_inner(
        &mut self,
        data: &[u8],
        retain_refs: bool,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Vec<Picture>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let pkt = next_obu(data, &mut pos)?;
            let at_end = pos == data.len();

            // §5.3.1 operating-point layer filtering.
            if pkt.obu_type != OBU_SEQUENCE_HEADER
                && pkt.obu_type != OBU_TEMPORAL_DELIMITER
                && pkt.has_extension
                && let Some(seq) = &self.seq
                && seq.chosen_op_idc != 0
            {
                let in_t = ((seq.chosen_op_idc >> pkt.temporal_id) & 1) != 0;
                let in_s = ((seq.chosen_op_idc >> (pkt.spatial_id + 8)) & 1) != 0;
                if !in_t || !in_s {
                    continue;
                }
            }

            match pkt.obu_type {
                OBU_SEQUENCE_HEADER => {
                    let seq = parse_sequence_header(pkt.payload)?;
                    live.budget()
                        .check_dimensions(seq.max_frame_width, seq.max_frame_height)?;
                    if self.seq.as_ref() != Some(&seq) {
                        self.drop_pending(live);
                        self.clear_refs(live);
                    }
                    self.seq = Some(seq);
                }
                OBU_TEMPORAL_DELIMITER => {
                    if !pkt.payload.is_empty() {
                        return Err(ImgError::malformed(
                            "non-empty AV1 temporal delimiter OBU",
                            None,
                        ));
                    }
                    self.drop_pending(live);
                }
                OBU_METADATA => parse_metadata_obu(pkt.payload)?,
                OBU_PADDING => parse_padding_obu(pkt.payload)?,
                OBU_TILE_LIST => parse_tile_list_obu(pkt.payload)?,
                OBU_REDUNDANT_FRAME_HEADER => {
                    let Some(p) = &self.pending else {
                        return Err(ImgError::malformed(
                            "AV1 redundant frame header without active frame header",
                            None,
                        ));
                    };
                    if pkt.payload != p.header_bytes.as_slice() {
                        return Err(ImgError::malformed(
                            "AV1 redundant frame header does not match active frame header",
                            None,
                        ));
                    }
                }
                OBU_FRAME_HEADER => {
                    if self.pending.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate AV1 frame header before tile group completion",
                            None,
                        ));
                    }
                    let seq = self.seq.ok_or_else(|| {
                        ImgError::malformed("AV1 frame header before sequence header", None)
                    })?;
                    let mut r = BitReader::new(pkt.payload);
                    let fh = parse_uncompressed_header(
                        &mut r,
                        &mut HeaderParseCtx {
                            seq: &seq,
                            refs: &mut self.ref_meta,
                            temporal_id: pkt.temporal_id,
                            spatial_id: pkt.spatial_id,
                            budget: live.budget(),
                        },
                    )?;
                    self.sync_invalidated_refs(live);
                    let rem = r.remaining_bits();
                    r.trailing_bits(rem)?;
                    if fh.show_existing_frame {
                        let pic = self.emit_existing_frame(&fh, live)?;
                        push_pic(&mut out, pic, live)?;
                    } else {
                        let mut fw = FrameWork::alloc(&seq, fh, &self.refs, live)?;
                        fw.header_bytes = live.clone_bytes(pkt.payload)?;
                        self.pending = Some(fw);
                    }
                }
                OBU_FRAME => {
                    if self.pending.is_some() {
                        return Err(ImgError::malformed(
                            "AV1 frame OBU while previous frame header is incomplete",
                            None,
                        ));
                    }
                    let seq = self.seq.ok_or_else(|| {
                        ImgError::malformed("AV1 frame OBU before sequence header", None)
                    })?;
                    let mut r = BitReader::new(pkt.payload);
                    let fh = parse_uncompressed_header(
                        &mut r,
                        &mut HeaderParseCtx {
                            seq: &seq,
                            refs: &mut self.ref_meta,
                            temporal_id: pkt.temporal_id,
                            spatial_id: pkt.spatial_id,
                            budget: live.budget(),
                        },
                    )?;
                    self.sync_invalidated_refs(live);
                    if fh.show_existing_frame {
                        return Err(ImgError::malformed(
                            "AV1 OBU_FRAME cannot set show_existing_frame",
                            None,
                        ));
                    }
                    r.byte_alignment()?;
                    let hdr_bytes = r.position() / 8;
                    let tg_data = &pkt.payload[hdr_bytes..];
                    let fw = FrameWork::alloc(&seq, fh, &self.refs, live)?;
                    let keep = retain_refs || !at_end;
                    if let Some(pic) =
                        self.decode_tile_group(&seq, fw, tg_data, true, keep, live)?
                    {
                        push_pic(&mut out, pic, live)?;
                    }
                }
                OBU_TILE_GROUP => {
                    let seq = self.seq.ok_or_else(|| {
                        ImgError::malformed("AV1 tile group before sequence header", None)
                    })?;
                    let fw = self.pending.take().ok_or_else(|| {
                        ImgError::malformed("AV1 tile group without frame header", None)
                    })?;
                    let keep = retain_refs || !at_end;
                    if let Some(pic) =
                        self.decode_tile_group(&seq, fw, pkt.payload, false, keep, live)?
                    {
                        push_pic(&mut out, pic, live)?;
                    }
                }
                other => {
                    return Err(ImgError::unsupported(
                        format!("AV1 decode: reserved OBU type {other}"),
                        None,
                    ));
                }
            }
        }
        Ok(out)
    }

    fn sync_invalidated_refs(&mut self, live: &mut LiveBudget<'_>) {
        for i in 0..NUM_REF_FRAMES {
            if !self.ref_meta[i].valid {
                self.drop_ref_slot(i, live);
            }
        }
    }

    fn emit_existing_frame(
        &mut self,
        fh: &FrameHeader,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Picture> {
        let rf = self.refs[fh.frame_to_show_map_idx]
            .as_ref()
            .cloned()
            .ok_or_else(|| ImgError::malformed("AV1 show_existing_frame slot is empty", None))?;
        if fh.frame_type == KEY_FRAME && fh.refresh_frame_flags != 0 {
            for i in 0..NUM_REF_FRAMES {
                if ((fh.refresh_frame_flags >> i) & 1) != 0 {
                    self.drop_ref_slot(i, live);
                    self.ref_meta[i] = rf.meta;
                    self.refs[i] = Some(Arc::clone(&rf));
                }
            }
        }
        let mut planes = rf.planes.clone_budgeted(live)?;
        if fh.grain.apply_grain {
            apply_film_grain(
                &mut planes,
                &GrainCtx {
                    params: &fh.grain,
                    width: rf.meta.upscaled_width as usize,
                    height: rf.meta.frame_height as usize,
                    bit_depth: rf.meta.bit_depth,
                    mono_chrome: rf.mono_chrome,
                    sub_x: usize::from(rf.meta.subsampling_x),
                    sub_y: usize::from(rf.meta.subsampling_y),
                    matrix_coefficients: rf.matrix_coefficients,
                },
                live,
            )?;
        }
        Ok(Picture {
            width: rf.meta.upscaled_width as usize,
            height: rf.meta.frame_height as usize,
            bit_depth: rf.meta.bit_depth,
            subsampling_x: rf.meta.subsampling_x,
            subsampling_y: rf.meta.subsampling_y,
            monochrome: rf.mono_chrome,
            y: planes.y,
            u: planes.u,
            v: planes.v,
            y_stride: planes.y_stride,
            uv_stride: planes.uv_stride,
            packed_pw: planes.packed_pw,
            matrix_coefficients: rf.matrix_coefficients,
            full_range: rf.full_range,
        })
    }

    fn decode_tile_group(
        &mut self,
        seq: &SequenceHeader,
        mut fw: FrameWork,
        data: &[u8],
        in_frame_obu: bool,
        keep_refs: bool,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Option<Picture>> {
        let num_tiles = fw.fh.tile_cols * fw.fh.tile_rows;
        let mut r = BitReader::new(data);
        let start_end_present = if num_tiles > 1 { r.flag()? } else { false };
        if in_frame_obu && start_end_present {
            return Err(ImgError::malformed(
                "AV1 OBU_FRAME cannot set tile_start_and_end_present_flag",
                None,
            ));
        }
        let (tg_start, tg_end) = if num_tiles == 1 || !start_end_present {
            (0, num_tiles - 1)
        } else {
            let bits = fw.fh.tile_cols_log2 + fw.fh.tile_rows_log2;
            (r.f(bits)? as usize, r.f(bits)? as usize)
        };
        if tg_start != fw.next_tile || tg_end < tg_start || tg_end >= num_tiles {
            return Err(ImgError::malformed("invalid AV1 tile group range", None));
        }
        r.byte_alignment()?;
        let mut off = r.position() / 8;

        let need_save_ref = fw.fh.refresh_frame_flags != 0
            && !seq.still_picture
            && (keep_refs || !fw.fh.show_frame);
        let need_cdf_save = need_save_ref && !fw.fh.disable_frame_end_update_cdf;
        let active_refs = gather_active_refs(&fw.fh, &self.refs);
        let tsb = fw.fh.tile_size_bytes;

        for tile_num in tg_start..=tg_end {
            let tile_row = tile_num / fw.fh.tile_cols;
            let tile_col = tile_num % fw.fh.tile_cols;
            let tile_size = if tile_num == tg_end {
                data.len() - off
            } else {
                if data.len() - off < tsb {
                    return Err(ImgError::malformed("truncated AV1 tile size field", None));
                }
                let mut sr = BitReader::new(&data[off..off + tsb]);
                let sz_m1 = sr.le(tsb)? as usize;
                off += tsb;
                sz_m1
                    .checked_add(1)
                    .ok_or_else(|| ImgError::malformed("AV1 tile size overflow", None))?
            };
            if tile_size == 0 || tile_size > data.len() - off {
                return Err(ImgError::malformed("invalid AV1 tile payload size", None));
            }
            let tile_data = &data[off..off + tile_size];
            off += tile_size;

            let bounds = TileBounds {
                row_start: fw.fh.mi_row_starts[tile_row],
                row_end: fw.fh.mi_row_starts[tile_row + 1],
                col_start: fw.fh.mi_col_starts[tile_col],
                col_end: fw.fh.mi_col_starts[tile_col + 1],
            };
            let mut tile_cdfs = fw.frame_cdfs.load();
            {
                let [al0, al1, al2] = &mut fw.above_level;
                let mut buf = TileBuffers {
                    planes: &mut fw.planes,
                    mi: fw.mi.as_mut_slice(),
                    inter_mi: &mut fw.inter_mi,
                    delta_lfs: &mut fw.delta_lfs,
                    cdef_idx: &mut fw.cdef_idx,
                    lr_units: &mut fw.lr_units,
                    prev_seg_ids: &fw.prev_seg_ids,
                    mfmv: &fw.mfmv,
                    above_level: [al0.as_mut_slice(), al1.as_mut_slice(), al2.as_mut_slice()],
                    above_seg_pred: &mut fw.above_seg_pred,
                    above_pal: &mut fw.above_pal,
                    inter_scratch: fw.inter_scratch.as_mut(),
                };
                decode_tile(DecodeTileArgs {
                    seq,
                    fh: &fw.fh,
                    refs: &active_refs,
                    bounds,
                    data: tile_data,
                    cdfs: &mut tile_cdfs,
                    buf: &mut buf,
                    simd: self.simd,
                })?;
            }
            if need_cdf_save && tile_num == fw.fh.context_update_tile_id {
                tile_cdfs.reset_counts();
                if let Some(old) = fw.saved_cdfs.take() {
                    live.release(old.byte_len());
                }
                fw.saved_cdfs = Some(SavedCdfs::from_adapted(tile_cdfs, live)?);
            }
        }

        fw.next_tile = tg_end + 1;
        if fw.next_tile < num_tiles {
            self.pending = Some(fw);
            return Ok(None);
        }
        self.finish_frame(seq, fw, need_save_ref, live)
    }

    /// AV1 §7.4 `decode_frame_wrapup()`.
    fn finish_frame(
        &mut self,
        seq: &SequenceHeader,
        mut fw: FrameWork,
        need_save_ref: bool,
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<Option<Picture>> {
        fw.release_tile_scratch(live);
        let fh = fw.fh;
        let mut curr = fw.planes;

        // 1. §7.14 Loop filter.
        if fh.loop_filter_level[0] != 0 || fh.loop_filter_level[1] != 0 {
            apply_loop_filter(
                &mut curr,
                &LoopFilterCtx {
                    seq,
                    fh: &fh,
                    mi: fw.mi.as_slice(),
                    inter_mi: &fw.inter_mi,
                    delta_lfs: &fw.delta_lfs,
                    simd: self.simd,
                },
            );
        }
        live.release_vec(fw.delta_lfs);

        // 2. §7.15 CDEF (skip clone when all strengths are zero).
        let active_cdef = seq.enable_cdef
            && !fh.coded_lossless
            && !fh.allow_intrabc
            && fh.has_active_cdef(seq.color.num_planes);
        let active_lr = fh.uses_lr
            && !fh.allow_intrabc
            && fw
                .lr_units
                .iter()
                .any(|v| v.iter().any(|u| u.lr_type != RESTORE_NONE));

        let cdef_opt = if active_cdef {
            Some(apply_cdef(
                &curr,
                seq,
                &fh,
                fw.mi.as_slice(),
                &fw.cdef_idx,
                live,
                self.simd,
            )?)
        } else {
            None
        };
        live.release_vec(fw.cdef_idx);

        // 6 & 7. Extract MFMV & segment IDs before releasing MI arrays (lowers peak live bytes).
        let (saved_mf_ref, saved_mf_mv) =
            if need_save_ref && seq.enable_ref_frame_mvs && !fh.frame_is_intra {
                self.extract_mfmv(seq, &fh, &fw.inter_mi, live)?
            } else {
                (Vec::new(), Vec::new())
            };
        live.release_vec(fw.inter_mi);

        let saved_seg_ids = if need_save_ref && fh.segmentation_enabled {
            if !fh.segmentation_update_map {
                fw.prev_seg_ids
            } else {
                live.release_vec(fw.prev_seg_ids);
                let mi_s = fw.mi.as_slice();
                let mut segs = live.alloc_vec::<u8>(mi_s.len())?;
                segs.extend(mi_s.iter().map(|m| m.seg_id));
                segs
            }
        } else {
            live.release_vec(fw.prev_seg_ids);
            Vec::new()
        };
        fw.mi.release(live);

        // 3–5. §7.16 Superres upscaling & §7.17 Loop restoration.
        let lr_frame = if active_lr {
            let (up_curr, up_cdef_opt) = if fh.use_superres {
                let uc = apply_superres(&curr, seq, &fh, live)?;
                curr.release(live);
                let ud = match cdef_opt {
                    Some(cd) => {
                        let u = apply_superres(&cd, seq, &fh, live)?;
                        cd.release(live);
                        Some(u)
                    }
                    None => None,
                };
                (uc, ud)
            } else {
                (curr, cdef_opt)
            };
            let up_cdef_ref = up_cdef_opt.as_ref().unwrap_or(&up_curr);
            let out = apply_loop_restoration(
                &up_curr,
                up_cdef_ref,
                seq,
                &fh,
                &fw.lr_units,
                live,
                self.simd,
            )?;
            up_curr.release(live);
            if let Some(ud) = up_cdef_opt {
                ud.release(live);
            }
            out
        } else {
            let base = match cdef_opt {
                Some(cd) => {
                    curr.release(live);
                    cd
                }
                None => curr,
            };
            if fh.use_superres {
                let up = apply_superres(&base, seq, &fh, live)?;
                base.release(live);
                up
            } else {
                base
            }
        };
        for v in fw.lr_units {
            live.release_vec(v);
        }

        // Resolve final frame CDFs (§7.7).
        let final_cdfs = if need_save_ref {
            match fw.saved_cdfs {
                Some(sc) => {
                    live.release(fw.frame_cdfs.byte_len());
                    sc
                }
                None => fw.frame_cdfs,
            }
        } else {
            live.release(fw.frame_cdfs.byte_len());
            if let Some(sc) = fw.saved_cdfs {
                live.release(sc.byte_len());
            }
            SavedCdfs::Default(0)
        };

        // §7.20 Reference frame update + §7.18 Output.
        let out_planes = if need_save_ref {
            // Release overwritten DPB slots first so replaced frames don't double-count.
            for i in 0..NUM_REF_FRAMES {
                if ((fh.refresh_frame_flags >> i) & 1) != 0 {
                    self.drop_ref_slot(i, live);
                    self.ref_meta[i] = RefSlotMeta::default();
                }
            }
            let (ref_planes, shown) = if fh.show_frame {
                let cloned = lr_frame.clone_budgeted(live)?;
                (lr_frame, Some(cloned))
            } else {
                (lr_frame, None)
            };
            let hdr_bytes = size_of::<RefFrame>() as u64;
            live.reserve(hdr_bytes)?;
            let byte_len = hdr_bytes
                + ref_planes.byte_len()
                + (saved_seg_ids.capacity() as u64)
                + (saved_mf_ref.capacity() as u64)
                + (saved_mf_mv.capacity() * 4) as u64
                + final_cdfs.byte_len();
            let meta = RefSlotMeta {
                valid: true,
                frame_id: fh.current_frame_id,
                order_hint: fh.order_hint,
                frame_type: fh.frame_type,
                showable_frame: fh.showable_frame,
                upscaled_width: fh.upscaled_width,
                frame_height: fh.frame_height,
                render_width: fh.render_width,
                render_height: fh.render_height,
                subsampling_x: seq.color.subsampling_x,
                subsampling_y: seq.color.subsampling_y,
                bit_depth: seq.color.bit_depth,
                saved_gm_params: fh.gm_params,
                lf_ref_deltas: fh.loop_filter_ref_deltas,
                lf_mode_deltas: fh.loop_filter_mode_deltas,
                feature_enabled: fh.feature_enabled,
                feature_data: fh.feature_data,
                grain: fh.grain,
            };
            let rf = Arc::new(RefFrame {
                meta,
                mono_chrome: seq.color.mono_chrome,
                matrix_coefficients: seq.color.matrix_coefficients,
                full_range: seq.color.color_range,
                mi_cols: fh.mi_cols,
                mi_rows: fh.mi_rows,
                saved_order_hints: fh.order_hints,
                planes: ref_planes,
                saved_seg_ids,
                saved_mf_ref,
                saved_mf_mv,
                saved_cdfs: final_cdfs,
                byte_len,
            });
            for i in 0..NUM_REF_FRAMES {
                if ((fh.refresh_frame_flags >> i) & 1) != 0 {
                    self.ref_meta[i] = meta;
                    self.refs[i] = Some(Arc::clone(&rf));
                }
            }
            shown
        } else if fh.show_frame {
            Some(lr_frame)
        } else {
            lr_frame.release(live);
            None
        };

        let Some(mut planes) = out_planes else {
            return Ok(None);
        };
        if fh.grain.apply_grain {
            apply_film_grain(
                &mut planes,
                &GrainCtx {
                    params: &fh.grain,
                    width: fh.upscaled_width as usize,
                    height: fh.frame_height as usize,
                    bit_depth: seq.color.bit_depth,
                    mono_chrome: seq.color.mono_chrome,
                    sub_x: usize::from(seq.color.subsampling_x),
                    sub_y: usize::from(seq.color.subsampling_y),
                    matrix_coefficients: seq.color.matrix_coefficients,
                },
                live,
            )?;
        }
        Ok(Some(Picture {
            width: fh.upscaled_width as usize,
            height: fh.frame_height as usize,
            bit_depth: seq.color.bit_depth,
            subsampling_x: seq.color.subsampling_x,
            subsampling_y: seq.color.subsampling_y,
            monochrome: seq.color.mono_chrome,
            y: planes.y,
            u: planes.u,
            v: planes.v,
            y_stride: planes.y_stride,
            uv_stride: planes.uv_stride,
            packed_pw: planes.packed_pw,
            matrix_coefficients: seq.color.matrix_coefficients,
            full_range: seq.color.color_range,
        }))
    }

    /// AV1 §7.19 motion field MV storage (odd `(row, col)` only).
    fn extract_mfmv(
        &self,
        seq: &SequenceHeader,
        fh: &FrameHeader,
        inter_mi: &[MiInter],
        live: &mut LiveBudget<'_>,
    ) -> ImgResult<(Vec<i8>, Vec<[i16; 2]>)> {
        let w8 = fh.mi_cols >> 1;
        let h8 = fh.mi_rows >> 1;
        let n = w8 * h8;
        let mut mf_ref = live.alloc_filled(n, REF_NONE)?;
        let mut mf_mv = live.alloc_filled(n, [0i16; 2])?;
        for y8 in 0..h8 {
            let row = y8 * 2 + 1;
            for x8 in 0..w8 {
                let col = x8 * 2 + 1;
                let im = &inter_mi[row * fh.mi_cols + col];
                let di = y8 * w8 + x8;
                for list in 0..2 {
                    let r = im.ref_frames[list];
                    if r > INTRA_FRAME {
                        let ref_idx = fh.ref_frame_idx[(r - LAST_FRAME) as usize];
                        let dist =
                            seq.get_relative_dist(self.ref_meta[ref_idx].order_hint, fh.order_hint);
                        if dist < 0 {
                            let [mr, mc] = im.mvs[list];
                            if i64::from(mr).abs() <= i64::from(REFMVS_LIMIT)
                                && i64::from(mc).abs() <= i64::from(REFMVS_LIMIT)
                            {
                                mf_ref[di] = r;
                                mf_mv[di] = [mr as i16, mc as i16];
                            }
                        }
                    }
                }
            }
        }
        Ok((mf_ref, mf_mv))
    }
}

fn push_pic(out: &mut Vec<Picture>, pic: Picture, live: &mut LiveBudget<'_>) -> ImgResult<()> {
    let next = (out.len() as u64) + 1;
    let max_frames = u64::from(live.budget().max_frames);
    if next > max_frames {
        return Err(ImgError::budget_exceeded(
            BudgetKind::Frames,
            max_frames,
            next,
        ));
    }
    if out.len() == out.capacity() {
        let slot_bytes = size_of::<Picture>() as u64;
        // Skip charging slot 0 (planes and later slots are charged) for tight avif_isobmff budgets.
        if !out.is_empty() {
            live.reserve(slot_bytes)?;
        }
        if out.try_reserve_exact(1).is_err() {
            if !out.is_empty() {
                live.release(slot_bytes);
            }
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                live.budget().max_live_bytes,
                next.saturating_mul(slot_bytes),
            ));
        }
    }
    out.push(pic);
    Ok(())
}
