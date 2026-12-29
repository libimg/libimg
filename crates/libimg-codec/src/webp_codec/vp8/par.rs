//! Non-`wasm32` deadlock-free, `forbid(unsafe_code)`, bit-exact multi-partition
//! VP8 keyframe wavefront decoder (RFC 6386 §9.5, `1..=8` token partitions).

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, TryLockError};

use super::*;

/// Fallible per-band worker closure invoked by [`WebpBandExecutor`].
pub type WebpBandTask<'a> = dyn Fn(usize, &mut [u8]) -> ImgResult<()> + Send + Sync + 'a;

/// Zero-dependency parallel band dispatcher for [`crate::decode_webp_with_bands`].
pub type WebpBandExecutor<'a> =
    dyn Fn(&mut [&mut [u8]], &WebpBandTask<'_>) -> ImgResult<()> + Sync + 'a;

/// Publish macroblock progress every `PUBLISH_STEP` macroblocks to amortize
/// release-store traffic while keeping downstream wavefront rows tightly fed.
const PUBLISH_STEP: usize = 4;

#[derive(Clone, Copy)]
struct MbHdr {
    seg_id: u8,
    skip_coeff: bool,
    y_mode: MbMode,
    uv_mode: MbMode,
    bmodes: [u8; 16],
}

#[derive(Default)]
struct MbBorder {
    y0: AtomicU64,
    y1: AtomicU64,
    u: AtomicU64,
    v: AtomicU64,
    nz: AtomicU16,
}

impl MbBorder {
    #[inline]
    fn store(&self, y: &[u8], u: &[u8], v: &[u8], anz: &[u8; 9]) {
        let y0 = u64::from_ne_bytes([y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]]);
        let y1 = u64::from_ne_bytes([y[8], y[9], y[10], y[11], y[12], y[13], y[14], y[15]]);
        let uv_u = u64::from_ne_bytes([u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]]);
        let uv_v = u64::from_ne_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
        let mut mask = 0u16;
        for (i, &b) in anz.iter().enumerate() {
            mask |= u16::from(b & 1) << i;
        }
        self.y0.store(y0, Ordering::Relaxed);
        self.y1.store(y1, Ordering::Relaxed);
        self.u.store(uv_u, Ordering::Relaxed);
        self.v.store(uv_v, Ordering::Relaxed);
        self.nz.store(mask, Ordering::Relaxed);
    }

    #[inline]
    fn load(&self) -> ([u8; 16], [u8; 8], [u8; 8], [u8; 9]) {
        let mut y = [0u8; 16];
        y[..8].copy_from_slice(&self.y0.load(Ordering::Relaxed).to_ne_bytes());
        y[8..].copy_from_slice(&self.y1.load(Ordering::Relaxed).to_ne_bytes());
        let u = self.u.load(Ordering::Relaxed).to_ne_bytes();
        let v = self.v.load(Ordering::Relaxed).to_ne_bytes();
        let mask = self.nz.load(Ordering::Relaxed);
        let mut anz = [0u8; 9];
        for (i, slot) in anz.iter_mut().enumerate() {
            *slot = ((mask >> i) & 1) as u8;
        }
        (y, u, v, anz)
    }

    #[inline]
    fn load_y_left4(&self) -> [u8; 4] {
        let b = self.y0.load(Ordering::Relaxed).to_ne_bytes();
        [b[0], b[1], b[2], b[3]]
    }
}

struct RowSlot {
    planes: StripPlanes,
    mb_lf: Vec<MbLfInfo>,
}

struct PartState<'a> {
    tbr: BoolDecoder<'a>,
    mb_y: usize,
    mb_x: usize,
    left_nz: [u8; 9],
    left_y: [u8; 16],
    left_u: [u8; 8],
    left_v: [u8; 8],
    tl_y: u8,
    tl_u: u8,
    tl_v: u8,
    active: Option<RowSlot>,
}

impl<'a> PartState<'a> {
    fn new(tbr: BoolDecoder<'a>, first_row: usize) -> Self {
        let border_tl = if first_row > 0 { 129u8 } else { 127u8 };
        Self {
            tbr,
            mb_y: first_row,
            mb_x: 0,
            left_nz: [0; 9],
            left_y: [129; 16],
            left_u: [129; 8],
            left_v: [129; 8],
            tl_y: border_tl,
            tl_u: border_tl,
            tl_v: border_tl,
            active: None,
        }
    }

    fn advance_row(&mut self, num_parts: usize) {
        self.mb_y += num_parts;
        self.mb_x = 0;
        self.left_nz = [0; 9];
        self.left_y = [129; 16];
        self.left_u = [129; 8];
        self.left_v = [129; 8];
        self.tl_y = 129;
        self.tl_u = 129;
        self.tl_v = 129;
        self.active = None;
    }
}

#[inline]
fn ready_cols(mb_y: usize, mb_cols: usize, progress: &[AtomicUsize]) -> usize {
    if mb_y == 0 {
        mb_cols
    } else {
        let p = progress[mb_y - 1].load(Ordering::Acquire);
        if p >= mb_cols {
            mb_cols
        } else {
            p.saturating_sub(1)
        }
    }
}

struct WaveCtx<'a> {
    hdr: &'a Vp8Header<'a>,
    fast_probs: &'a [[[[u8; 16]; 4]; 16]; 4],
    mb_hdrs: &'a [MbHdr],
    borders: &'a [MbBorder],
    progress: &'a [AtomicUsize],
    strips: &'a [Mutex<Option<RowSlot>>],
    mb_cols: usize,
    mb_rows: usize,
    y_stride: usize,
    uv_stride: usize,
    offset: u64,
    use_simd: bool,
    has_lf: bool,
}

fn decode_row_span(
    ctx: &WaveCtx<'_>,
    st: &mut PartState<'_>,
    end_x: usize,
    scratch: &mut [u8; 17 * MB_SCRATCH_STRIDE],
) {
    let mb_y = st.mb_y;
    let has_top = mb_y > 0;
    let mb_cols = ctx.mb_cols;
    let y_stride = ctx.y_stride;
    let uv_stride = ctx.uv_stride;
    let use_simd = ctx.use_simd;
    let row_base = mb_y * mb_cols;
    let prev_base = row_base.saturating_sub(mb_cols);
    let Some(slot) = st.active.as_mut() else {
        return;
    };
    let cur = &mut slot.planes;
    let tbr = &mut st.tbr;

    while st.mb_x < end_x {
        let mb_x = st.mb_x;
        let has_left = mb_x > 0;
        let mh = ctx.mb_hdrs[row_base + mb_x];
        let seg_id = usize::from(mh.seg_id);
        let skip_coeff = mh.skip_coeff;
        let y_mode = mh.y_mode;
        let uv_mode = mh.uv_mode;
        let dq = ctx.hdr.dequant[seg_id];

        let (top_y16, top_u8, top_v8, mut anz) = if has_top {
            ctx.borders[prev_base + mb_x].load()
        } else {
            ([127u8; 16], [127u8; 8], [127u8; 8], [0u8; 9])
        };

        let mut has_any_token = false;
        let x0 = mb_x * 16;
        let ux0 = mb_x * 8;

        if y_mode == MbMode::BPred {
            let ar = if !has_top {
                [127u8; 4]
            } else if mb_x + 1 < mb_cols {
                ctx.borders[prev_base + mb_x + 1].load_y_left4()
            } else {
                [top_y16[15]; 4]
            };
            scratch[0] = st.tl_y;
            scratch[1..17].copy_from_slice(&top_y16);
            scratch[17..21].copy_from_slice(&ar);
            for (r, &lv) in st.left_y.iter().enumerate() {
                scratch[(r + 1) * MB_SCRATCH_STRIDE] = lv;
            }
            for row in [4usize, 8, 12] {
                let base = row * MB_SCRATCH_STRIDE + 17;
                scratch[base..base + 4].copy_from_slice(&ar);
            }

            let y_probs = &ctx.fast_probs[3];
            for by in 0..4 {
                for (bx, an) in anz.iter_mut().enumerate().take(4) {
                    let off = (1 + by * 4) * MB_SCRATCH_STRIDE + 1 + bx * 4;
                    predict_4x4(scratch, off, mh.bmodes[by * 4 + bx]);
                    if !skip_coeff {
                        let mut coeffs = [0i32; 16];
                        let c = usize::from(*an + st.left_nz[by]);
                        let res = decode_block(tbr, y_probs, dq.y1, 0, c, &mut coeffs);
                        let nz = u8::from(res.has_token);
                        *an = nz;
                        st.left_nz[by] = nz;
                        if res.has_token {
                            has_any_token = true;
                            idct_4x4_add(
                                &mut scratch[off..],
                                MB_SCRATCH_STRIDE,
                                &coeffs,
                                res.has_ac,
                                res.needs_i64,
                                use_simd,
                            );
                        }
                    }
                }
            }
            if skip_coeff {
                anz[..4].fill(0);
                st.left_nz[..4].fill(0);
            }
            for (r, ly) in st.left_y.iter_mut().enumerate() {
                let s_off = (r + 1) * MB_SCRATCH_STRIDE + 1;
                let d_off = r * y_stride + x0;
                cur.y[d_off..d_off + 16].copy_from_slice(&scratch[s_off..s_off + 16]);
                *ly = scratch[s_off + 15];
            }
        } else {
            let nb = IntraNeighbors {
                top: &top_y16,
                left: &st.left_y,
                top_left: st.tl_y,
                has_top,
                has_left,
            };
            predict_nxn::<16, 4>(&mut cur.y[x0..], y_stride, y_mode, &nb);

            if skip_coeff {
                anz[..4].fill(0);
                st.left_nz[..4].fill(0);
                anz[8] = 0;
                st.left_nz[8] = 0;
            } else {
                let mut y2_in = [0i32; 16];
                let mut y2_dc = [0i32; 16];
                let y2_ctx = usize::from(anz[8] + st.left_nz[8]);
                let y2_res = decode_block(tbr, &ctx.fast_probs[1], dq.y2, 0, y2_ctx, &mut y2_in);
                let y2_nz = u8::from(y2_res.has_token);
                anz[8] = y2_nz;
                st.left_nz[8] = y2_nz;
                if y2_res.has_token {
                    has_any_token = true;
                    iwht_4x4(&y2_in, &mut y2_dc);
                }

                let y_probs = &ctx.fast_probs[0];
                for by in 0..4 {
                    for (bx, an) in anz.iter_mut().enumerate().take(4) {
                        let mut coeffs = [0i32; 16];
                        coeffs[0] = y2_dc[by * 4 + bx];
                        let c = usize::from(*an + st.left_nz[by]);
                        let res = decode_block(tbr, y_probs, dq.y1, 1, c, &mut coeffs);
                        let nz = u8::from(res.has_token);
                        *an = nz;
                        st.left_nz[by] = nz;
                        has_any_token |= res.has_token;
                        if res.has_ac || coeffs[0] != 0 {
                            let d_off = (by * 4) * y_stride + x0 + bx * 4;
                            idct_4x4_add(
                                &mut cur.y[d_off..],
                                y_stride,
                                &coeffs,
                                res.has_ac,
                                res.needs_i64,
                                use_simd,
                            );
                        }
                    }
                }
            }
            for (r, lv) in st.left_y.iter_mut().enumerate() {
                *lv = cur.y[r * y_stride + x0 + 15];
            }
        }
        st.tl_y = top_y16[15];

        let uv_probs = &ctx.fast_probs[2];
        for (plane, top_c, left_c, tl_c, ctx_base) in [
            (&mut cur.u, &top_u8, &mut st.left_u, &mut st.tl_u, 4usize),
            (&mut cur.v, &top_v8, &mut st.left_v, &mut st.tl_v, 6usize),
        ] {
            let nb = IntraNeighbors {
                top: top_c,
                left: left_c,
                top_left: *tl_c,
                has_top,
                has_left,
            };
            predict_nxn::<8, 3>(&mut plane[ux0..], uv_stride, uv_mode, &nb);
            if skip_coeff {
                anz[ctx_base] = 0;
                anz[ctx_base + 1] = 0;
                st.left_nz[ctx_base] = 0;
                st.left_nz[ctx_base + 1] = 0;
            } else {
                for by in 0..2 {
                    for bx in 0..2 {
                        let mut coeffs = [0i32; 16];
                        let c = usize::from(anz[ctx_base + bx] + st.left_nz[ctx_base + by]);
                        let res = decode_block(tbr, uv_probs, dq.uv, 0, c, &mut coeffs);
                        let nz = u8::from(res.has_token);
                        anz[ctx_base + bx] = nz;
                        st.left_nz[ctx_base + by] = nz;
                        if res.has_token {
                            has_any_token = true;
                            let d_off = (by * 4) * uv_stride + ux0 + bx * 4;
                            idct_4x4_add(
                                &mut plane[d_off..],
                                uv_stride,
                                &coeffs,
                                res.has_ac,
                                res.needs_i64,
                                use_simd,
                            );
                        }
                    }
                }
            }
            for (r, lv) in left_c.iter_mut().enumerate() {
                *lv = plane[r * uv_stride + ux0 + 7];
            }
            *tl_c = top_c[7];
        }

        if ctx.has_lf {
            let is_b = y_mode == MbMode::BPred;
            slot.mb_lf[mb_x] = MbLfInfo {
                params: ctx.hdr.lf_params[seg_id][usize::from(is_b)],
                filter_subblocks: has_any_token || is_b,
            };
        }

        let bot_y = 15 * y_stride + x0;
        let bot_c = 7 * uv_stride + ux0;
        ctx.borders[row_base + mb_x].store(
            &cur.y[bot_y..bot_y + 16],
            &cur.u[bot_c..bot_c + 8],
            &cur.v[bot_c..bot_c + 8],
            &anz,
        );

        st.mb_x = mb_x + 1;
        // Defer publishing `mb_cols` until `slot` is stored back into `ctx.strips[mb_y]`.
        if st.mb_x < mb_cols && (st.mb_x & (PUBLISH_STEP - 1)) == 0 {
            ctx.progress[mb_y].store(st.mb_x, Ordering::Release);
        }
    }
    if st.mb_x < mb_cols {
        ctx.progress[mb_y].store(st.mb_x, Ordering::Release);
    }
}

fn drain_loopfilter(ctx: &WaveCtx<'_>, lf_next: &AtomicUsize, lf_lock: &Mutex<()>) -> bool {
    if !ctx.has_lf {
        return false;
    }
    let peek = lf_next.load(Ordering::Acquire);
    if peek >= ctx.mb_rows || ctx.progress[peek].load(Ordering::Acquire) < ctx.mb_cols {
        return false;
    }
    let Ok(_guard) = lf_lock.try_lock() else {
        return false;
    };
    let mut did_work = false;
    let mut empty = StripPlanes {
        y: Vec::new(),
        u: Vec::new(),
        v: Vec::new(),
    };
    loop {
        let y = lf_next.load(Ordering::Relaxed);
        if y >= ctx.mb_rows || ctx.progress[y].load(Ordering::Acquire) < ctx.mb_cols {
            break;
        }
        if y == 0 {
            let Ok(mut cg) = ctx.strips[0].lock() else {
                break;
            };
            let Some(cur) = cg.as_mut() else {
                break;
            };
            loopfilter_row(
                &mut empty,
                &mut cur.planes,
                &cur.mb_lf,
                ctx.y_stride,
                false,
                ctx.hdr.lf.use_simple,
            );
        } else {
            let (Ok(mut pg), Ok(mut cg)) = (ctx.strips[y - 1].lock(), ctx.strips[y].lock()) else {
                break;
            };
            let (Some(prev), Some(cur)) = (pg.as_mut(), cg.as_mut()) else {
                break;
            };
            loopfilter_row(
                &mut prev.planes,
                &mut cur.planes,
                &cur.mb_lf,
                ctx.y_stride,
                true,
                ctx.hdr.lf.use_simple,
            );
        }
        lf_next.store(y + 1, Ordering::Release);
        did_work = true;
    }
    did_work
}

/// Decode a VP8 keyframe payload into `out`, using a deadlock-free
/// multi-partition wavefront when `num_parts >= 2`, `max_workers >= 2`, and
/// `live` can hold the full-frame YUV strip buffers; otherwise falls back to
/// the streaming sequential decoder [`super::decode_vp8_body`].
pub(in crate::webp_codec) fn decode_vp8_into_with_bands(
    payload: &[u8],
    offset: u64,
    expected_dims: (u32, u32),
    mode: Vp8Output,
    out: &mut [u8],
    live: &mut LiveBudget<'_>,
    parallel: Option<(usize, &WebpBandExecutor<'_>)>,
) -> ImgResult<()> {
    let Some((max_workers, exec)) = parallel else {
        return decode_vp8_into(payload, offset, expected_dims, mode, out, live);
    };
    let (mut hdr, mut br) = parse_vp8_header(payload, offset, expected_dims)?;
    let width = hdr.width as usize;
    let height = hdr.height as usize;
    let mb_cols = width.div_ceil(16);
    let mb_rows = height.div_ceil(16);
    let y_stride = mb_cols * 16;
    let uv_stride = mb_cols * 8;
    let num_parts = hdr.num_parts;
    let has_lf = hdr.lf.level > 0;

    let total_mbs = mb_cols.saturating_mul(mb_rows);
    let per_mb_bytes = (size_of::<MbHdr>() + size_of::<MbBorder>()) as u64;
    let per_row_bytes = (16 * y_stride + 16 * uv_stride) as u64
        + if has_lf {
            (mb_cols * size_of::<MbLfInfo>()) as u64
        } else {
            0
        }
        + (size_of::<AtomicUsize>() + size_of::<Mutex<Option<RowSlot>>>()) as u64;
    let par_bytes = (total_mbs as u64)
        .checked_mul(per_mb_bytes)
        .and_then(|a| a.checked_add((mb_rows as u64).checked_mul(per_row_bytes)?))
        .and_then(|a| a.checked_add((mb_cols * 4) as u64));

    if max_workers < 2
        || num_parts < 2
        || mb_rows < 2
        || mb_cols < 8
        || par_bytes.is_none_or(|b| !live.can_reserve(b))
    {
        let mark = live.mark();
        let res = decode_vp8_body(
            &mut hdr,
            &mut br,
            offset,
            (mb_cols, mb_rows, y_stride, uv_stride),
            mode,
            out,
            live,
        );
        live.restore(mark);
        return res;
    }

    let mark = live.mark();
    let res = (|| -> ImgResult<()> {
        let mut fast_probs = [[[[0u8; 16]; 4]; 16]; 4];
        for (dst_t, src_t) in fast_probs.iter_mut().zip(&hdr.coeff_probs) {
            for (c, dst_c) in dst_t.iter_mut().enumerate() {
                let band = &src_t[usize::from(COEFF_BANDS[c]) & 7];
                for k in 0..3 {
                    dst_c[k][..11].copy_from_slice(&band[k]);
                }
                dst_c[3] = dst_c[2];
            }
        }

        // Phase 0: parse all macroblock headers from partition 0 sequentially.
        let mut mb_hdrs = live.alloc_cap::<MbHdr>(total_mbs)?;
        let mut above_bmode = live.alloc_filled(mb_cols * 4, B_DC_PRED)?;
        for _mb_y in 0..mb_rows {
            let mut left_bmode = [B_DC_PRED; 4];
            for mb_x in 0..mb_cols {
                let seg_id = if hdr.seg.update_map {
                    read_segment_id(&mut br, &hdr.seg.tree_probs)
                } else {
                    0
                };
                let skip_coeff = hdr.skip_enabled && br.read_bool(hdr.skip_prob);
                let y_mode = read_kf_ymode(&mut br);
                let mut bmodes = [B_DC_PRED; 16];
                let ab = &mut above_bmode[mb_x * 4..mb_x * 4 + 4];
                if y_mode == MbMode::BPred {
                    for by in 0..4 {
                        for bx in 0..4 {
                            let a = usize::from(ab[bx]);
                            let l = usize::from(left_bmode[by]);
                            let bm = read_bmode(&mut br, &KF_BMODE_PROB[a][l]);
                            bmodes[by * 4 + bx] = bm;
                            ab[bx] = bm;
                            left_bmode[by] = bm;
                        }
                    }
                } else {
                    let bm = y_mode.as_bmode();
                    ab.fill(bm);
                    left_bmode.fill(bm);
                }
                let uv_mode = read_kf_uv_mode(&mut br);
                mb_hdrs.push(MbHdr {
                    seg_id: seg_id as u8,
                    skip_coeff,
                    y_mode,
                    uv_mode,
                    bmodes,
                });
            }
            if br.is_eof() {
                return Err(ImgError::malformed(
                    "truncated WebP VP8 macroblock bitstream",
                    Some(offset),
                ));
            }
        }
        drop(above_bmode);

        let mut borders = live.alloc_cap::<MbBorder>(total_mbs)?;
        borders.resize_with(total_mbs, MbBorder::default);
        let mut progress = live.alloc_cap::<AtomicUsize>(mb_rows)?;
        progress.resize_with(mb_rows, || AtomicUsize::new(0));
        let mut strips = live.alloc_cap::<Mutex<Option<RowSlot>>>(mb_rows)?;
        for _ in 0..mb_rows {
            let planes = StripPlanes {
                y: live.alloc_filled(16 * y_stride, 0u8)?,
                u: live.alloc_filled(8 * uv_stride, 0u8)?,
                v: live.alloc_filled(8 * uv_stride, 0u8)?,
            };
            let mb_lf = if has_lf {
                live.alloc_filled(mb_cols, MbLfInfo::default())?
            } else {
                Vec::new()
            };
            strips.push(Mutex::new(Some(RowSlot { planes, mb_lf })));
        }

        #[cfg(feature = "simd")]
        let use_simd = live.simd && libimg_simd::has_hw_webp();
        #[cfg(not(feature = "simd"))]
        let use_simd = false;

        let parts: Vec<Mutex<PartState<'_>>> = (0..num_parts)
            .map(|p| Mutex::new(PartState::new(hdr.parts[p], p)))
            .collect();
        let part_row: [AtomicUsize; 8] =
            core::array::from_fn(|p| AtomicUsize::new(if p < num_parts { p } else { mb_rows }));
        let done_rows = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let lf_next = AtomicUsize::new(0);
        let lf_lock = Mutex::new(());

        let ctx = WaveCtx {
            hdr: &hdr,
            fast_probs: &fast_probs,
            mb_hdrs: &mb_hdrs,
            borders: &borders,
            progress: &progress,
            strips: &strips,
            mb_cols,
            mb_rows,
            y_stride,
            uv_stride,
            offset,
            use_simd,
            has_lf,
        };

        // Phase 1: deadlock-free multi-partition wavefront decode + pipelined loopfilter.
        let wave_workers = max_workers.min(num_parts + usize::from(has_lf)).min(9);
        let mut tokens = [0u8; 9];
        {
            let mut bands: Vec<&mut [u8]> = tokens[..wave_workers].chunks_mut(1).collect();
            let task = |wid: usize, _band: &mut [u8]| -> ImgResult<()> {
                let mut scratch = [0u8; 17 * MB_SCRATCH_STRIDE];
                let mut order = [0usize; 8];
                let mut idle_spins = 0u32;
                while done_rows.load(Ordering::Acquire) < mb_rows && !failed.load(Ordering::Acquire)
                {
                    if has_lf && wid == num_parts && drain_loopfilter(&ctx, &lf_next, &lf_lock) {
                        idle_spins = 0;
                        continue;
                    }

                    // Sort active partitions by ascending `mb_y` so the lowest unfinished
                    // row (always runnable) is prioritized, guaranteeing deadlock freedom
                    // even on a 1-thread or undersubscribed executor.
                    let mut count = 0usize;
                    let mut rows = [0usize; 8];
                    for (p, pr) in part_row.iter().enumerate().take(num_parts) {
                        let y = pr.load(Ordering::Acquire);
                        if y < mb_rows
                            && ready_cols(y, mb_cols, &progress)
                                > progress[y].load(Ordering::Relaxed)
                        {
                            let mut pos = count;
                            while pos > 0 && rows[pos - 1] > y {
                                rows[pos] = rows[pos - 1];
                                order[pos] = order[pos - 1];
                                pos -= 1;
                            }
                            rows[pos] = y;
                            order[pos] = p;
                            count += 1;
                        }
                    }

                    let mut progressed = false;
                    for &p in &order[..count] {
                        let mut st = match parts[p].try_lock() {
                            Ok(guard) => guard,
                            Err(TryLockError::WouldBlock) => continue,
                            Err(TryLockError::Poisoned(_)) => {
                                failed.store(true, Ordering::Release);
                                return Err(ImgError::malformed(
                                    "VP8 wavefront partition lock poisoned",
                                    Some(ctx.offset),
                                ));
                            }
                        };
                        while st.mb_y < mb_rows && !failed.load(Ordering::Acquire) {
                            let y = st.mb_y;
                            let rc = ready_cols(y, mb_cols, &progress);
                            if rc <= st.mb_x {
                                break;
                            }
                            if st.active.is_none() {
                                let mut sg = strips[y].lock().map_err(|_| {
                                    failed.store(true, Ordering::Release);
                                    ImgError::malformed(
                                        "VP8 wavefront strip lock poisoned",
                                        Some(ctx.offset),
                                    )
                                })?;
                                st.active = sg.take();
                            }
                            if st.active.is_none() {
                                failed.store(true, Ordering::Release);
                                return Err(ImgError::malformed(
                                    "VP8 wavefront row slot missing",
                                    Some(ctx.offset),
                                ));
                            }
                            decode_row_span(&ctx, &mut st, rc, &mut scratch);
                            progressed = true;
                            if st.mb_x == mb_cols {
                                if st.tbr.is_eof() {
                                    failed.store(true, Ordering::Release);
                                    return Err(ImgError::malformed(
                                        "truncated WebP VP8 macroblock bitstream",
                                        Some(ctx.offset),
                                    ));
                                }
                                let finished = st.active.take();
                                {
                                    let mut sg = strips[y].lock().map_err(|_| {
                                        failed.store(true, Ordering::Release);
                                        ImgError::malformed(
                                            "VP8 wavefront strip lock poisoned",
                                            Some(ctx.offset),
                                        )
                                    })?;
                                    *sg = finished;
                                }
                                st.advance_row(num_parts);
                                part_row[p].store(st.mb_y, Ordering::Release);
                                progress[y].store(mb_cols, Ordering::Release);
                                done_rows.fetch_add(1, Ordering::Release);
                            }
                        }
                        if progressed {
                            break;
                        }
                    }

                    if progressed || drain_loopfilter(&ctx, &lf_next, &lf_lock) {
                        idle_spins = 0;
                    } else {
                        idle_spins += 1;
                        if idle_spins < 64 {
                            core::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                            idle_spins = 0;
                        }
                    }
                }
                Ok(())
            };
            exec(&mut bands, &task)?;
        }

        if failed.load(Ordering::Acquire) {
            return Err(ImgError::malformed(
                "truncated WebP VP8 macroblock bitstream",
                Some(offset),
            ));
        }
        if done_rows.load(Ordering::Acquire) != mb_rows {
            return Err(ImgError::malformed(
                "VP8 wavefront decode incomplete",
                Some(offset),
            ));
        }

        // Finish any trailing loopfilter rows sequentially.
        if has_lf {
            let _ = drain_loopfilter(&ctx, &lf_next, &lf_lock);
            if lf_next.load(Ordering::Acquire) < mb_rows {
                return Err(ImgError::malformed(
                    "VP8 wavefront loopfilter incomplete",
                    Some(offset),
                ));
            }
        }

        // Unwrap finished strips into an immutable slice for parallel YUV->RGB(A) emission.
        let mut planes = Vec::with_capacity(mb_rows);
        for m in strips {
            let slot = m
                .into_inner()
                .map_err(|_| {
                    ImgError::malformed("VP8 wavefront strip lock poisoned", Some(offset))
                })?
                .ok_or_else(|| {
                    ImgError::malformed("VP8 wavefront row slot missing", Some(offset))
                })?;
            planes.push(slot.planes);
        }

        // Phase 2: parallel fancy-upsample YUV420 -> RGB8/RGBA8 across disjoint output bands.
        let preserve_alpha = mode == Vp8Output::Rgba8PreserveAlpha;
        let is_rgba = mode != Vp8Output::Rgb8;
        let bpp = if is_rgba { 4usize } else { 3usize };
        let emit_workers = max_workers.min(mb_rows);
        let mbs_per_band = mb_rows.div_ceil(emit_workers);
        let band_bytes = mbs_per_band * 16 * width * bpp;
        let out_len = height * width * bpp;
        let out_slice = out.get_mut(..out_len).ok_or_else(|| {
            ImgError::malformed("VP8 wavefront output buffer too small", Some(offset))
        })?;
        let mut out_bands: Vec<&mut [u8]> = out_slice.chunks_mut(band_bytes).collect();
        let expected_bands = out_bands.len();
        let emitted_bands = AtomicUsize::new(0);
        let planes_ref = planes.as_slice();
        let last_uv_off = 7 * uv_stride;
        let emit_task = |bi: usize, band_out: &mut [u8]| -> ImgResult<()> {
            let b_start = bi * mbs_per_band;
            let b_end = (b_start + mbs_per_band).min(mb_rows);
            let y0 = b_start * 16;
            let band_rows = (height - y0).min((b_end - b_start) * 16);
            for mb_y in b_start..b_end {
                let (above_u, above_v) = if mb_y > 0 {
                    let prev = &planes_ref[mb_y - 1];
                    (
                        Some(&prev.u[last_uv_off..last_uv_off + uv_stride]),
                        Some(&prev.v[last_uv_off..last_uv_off + uv_stride]),
                    )
                } else {
                    (None, None)
                };
                let (below_u, below_v) = if mb_y + 1 < mb_rows {
                    let next = &planes_ref[mb_y + 1];
                    (Some(&next.u[..uv_stride]), Some(&next.v[..uv_stride]))
                } else {
                    (None, None)
                };
                let ectx = EmitCtx {
                    width,
                    height: band_rows,
                    y_stride,
                    uv_stride,
                    y_start: (mb_y - b_start) * 16,
                    planes: &planes_ref[mb_y],
                    above_u,
                    above_v,
                    below_u,
                    below_v,
                    preserve_alpha,
                    use_simd,
                };
                if is_rgba {
                    emit_strip::<4>(&ectx, band_out);
                } else {
                    emit_strip::<3>(&ectx, band_out);
                }
            }
            emitted_bands.fetch_add(1, Ordering::Release);
            Ok(())
        };
        exec(&mut out_bands, &emit_task)?;
        if emitted_bands.load(Ordering::Acquire) != expected_bands {
            return Err(ImgError::malformed(
                "VP8 wavefront output emission incomplete",
                Some(offset),
            ));
        }
        Ok(())
    })();
    live.restore(mark);
    res
}
