//! Pure ISO/IEC 15948 scanline filtering, unfiltering, sample expansion,
//! 16-bit endianness conversion, and Adam7 7-pass de-interlacing.

use libimg_core::{ImgError, ImgResult};

use super::{PngBitDepth, PngColorType, PngTransparency};

/// ISO/IEC 15948 §8.2 Adam7 pass descriptors: `(x_start, y_start, x_step, y_step)`.
pub(super) const ADAM7_PASSES: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// Compute `(pass_width, pass_height)` for an Adam7 pass over a `width x height` frame.
#[inline]
pub(super) const fn adam7_pass_dims(
    width: usize,
    height: usize,
    pass: (usize, usize, usize, usize),
) -> (usize, usize) {
    let (x0, y0, dx, dy) = pass;
    if width <= x0 || height <= y0 {
        return (0, 0);
    }
    ((width - x0).div_ceil(dx), (height - y0).div_ceil(dy))
}

/// ISO/IEC 15948 §9.4 Paeth predictor with exact tie-breaking (`a`, then `b`, then `c`).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn paeth_predict(a: u8, b: u8, c: u8) -> u8 {
    let ai = i16::from(a);
    let bi = i16::from(b);
    let ci = i16::from(c);
    let da = bi - ci;
    let db = ai - ci;
    let pa = da.abs();
    let pb = db.abs();
    let pc = (da + db).abs();
    let mut out = c;
    let mut best = pc;
    if pb <= best {
        out = b;
        best = pb;
    }
    if pa <= best {
        out = a;
    }
    out
}

#[inline]
fn unfilter_sub_n<const BPP: usize>(row: &mut [u8]) {
    let mut prev_px = [0u8; BPP];
    for px in row.as_chunks_mut::<BPP>().0 {
        for i in 0..BPP {
            let v = px[i].wrapping_add(prev_px[i]);
            px[i] = v;
            prev_px[i] = v;
        }
    }
}

#[inline]
fn unfilter_avg_first_n<const BPP: usize>(row: &mut [u8]) {
    let mut prev_px = [0u8; BPP];
    for px in row.as_chunks_mut::<BPP>().0 {
        for i in 0..BPP {
            let v = px[i].wrapping_add(prev_px[i] >> 1);
            px[i] = v;
            prev_px[i] = v;
        }
    }
}

#[inline]
fn unfilter_avg_n<const BPP: usize>(row: &mut [u8], prev: &[u8]) {
    let mut a = [0u8; BPP];
    for (px, &b) in row
        .as_chunks_mut::<BPP>()
        .0
        .iter_mut()
        .zip(prev.as_chunks::<BPP>().0)
    {
        for i in 0..BPP {
            let v = px[i].wrapping_add(((u16::from(a[i]) + u16::from(b[i])) >> 1) as u8);
            px[i] = v;
            a[i] = v;
        }
    }
}

/// Unfilter a Paeth scanline tail starting at byte `start` (exact ISO/IEC 15948 §9.4).
#[inline]
fn unfilter_paeth_tail(row: &mut [u8], prev: &[u8], bpp: usize, start: usize) {
    let n = row.len().min(prev.len());
    for i in start..n {
        let (a, c) = if i >= bpp {
            (row[i - bpp], prev[i - bpp])
        } else {
            (0, 0)
        };
        row[i] = row[i].wrapping_add(paeth_predict(a, prev[i], c));
    }
}

/// Branchless 3-threshold Paeth unfilter for power-of-two pixel strides (`W = 4, 8`).
///
/// For fixed `(b, c)` in `0..=255`, let `d = b - c` and `q = c - 2 * d` (`q in -510..=765`).
/// With exact ISO/IEC 15948 §9.4 tie-breaking (`a`, then `b`, then `c`), `paeth(a, b, c)` equals:
/// - `a` when `a <= lo || a >= hi`, where `lo = min(b, q)` and `hi = max(b, q)`,
/// - `min(b, c)` for `lo < a <= mid`, and `max(b, c)` for `mid < a < hi`, where
///   `mid = c + ((c - b + ((c - b) >> 15)) >> 1)` (`(c - b) >> 15` is `-1` iff `b > c`).
///
/// Computing `lo`, `hi`, `mid`, `vlo`, and `vhi` depends only on `(b, c, x)`, keeping the
/// loop-carried recurrence on `a` to three parallel `i16` compares and two selects.
#[inline(never)]
fn unfilter_paeth_pow2<const W: usize>(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let mut a = [0i16; W];
    let mut c = [0i16; W];
    let (rc, _) = row[..n].as_chunks_mut::<W>();
    let (pc, _) = prev[..n].as_chunks::<W>();
    let done = rc.len() * W;
    for (px, above) in rc.iter_mut().zip(pc) {
        let mut b = [0i16; W];
        let mut ob = [0u8; W];
        for i in 0..W {
            let bi = i16::from(above[i]);
            let ci = c[i];
            let xi = i16::from(px[i]);
            let ai = a[i];
            let d = bi - ci;
            let q = ci - (d << 1);
            let lo = bi.min(q);
            let hi = bi.max(q);
            let cb = ci - bi;
            let mid = ci + ((cb + (cb >> 15)) >> 1);
            let vlo = (bi.min(ci) + xi) & 0xFF;
            let vhi = (bi.max(ci) + xi) & 0xFF;
            let ax = (ai + xi) & 0xFF;
            let bc = if ai > mid { vhi } else { vlo };
            let r = if (ai > lo) & (ai < hi) { bc } else { ax };
            a[i] = r;
            b[i] = bi;
            ob[i] = r as u8;
        }
        *px = ob;
        c = b;
    }
    if done < n {
        unfilter_paeth_tail(row, prev, W, done);
    }
}

/// Branchless 3-threshold Paeth unfilter for `bpp = 3` (4 pixels / 12 bytes per iteration,
/// zero scratch buffers, zero cross-iteration store-forwarding overlap).
#[inline(never)]
fn unfilter_paeth_3(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let mut a = [0i16; 4];
    let mut c = [0i16; 4];
    let (rc, _) = row[..n].as_chunks_mut::<12>();
    let (pc, _) = prev[..n].as_chunks::<12>();
    let done = rc.len() * 12;
    for (r12, p12) in rc.iter_mut().zip(pc) {
        let mut xs = [[0u8; 4]; 4];
        let mut bs = [[0u8; 4]; 4];
        xs[0].copy_from_slice(&r12[0..4]);
        xs[1].copy_from_slice(&r12[3..7]);
        xs[2].copy_from_slice(&r12[6..10]);
        xs[3] = [r12[9], r12[10], r12[11], 0];
        bs[0].copy_from_slice(&p12[0..4]);
        bs[1].copy_from_slice(&p12[3..7]);
        bs[2].copy_from_slice(&p12[6..10]);
        bs[3] = [p12[9], p12[10], p12[11], 0];
        for k in 0..4 {
            let mut b = [0i16; 4];
            let mut ob = [0u8; 4];
            for i in 0..4 {
                let bi = i16::from(bs[k][i]);
                let ci = c[i];
                let xi = i16::from(xs[k][i]);
                let ai = a[i];
                let d = bi - ci;
                let q = ci - (d << 1);
                let lo = bi.min(q);
                let hi = bi.max(q);
                let cb = ci - bi;
                let mid = ci + ((cb + (cb >> 15)) >> 1);
                let vlo = (bi.min(ci) + xi) & 0xFF;
                let vhi = (bi.max(ci) + xi) & 0xFF;
                let ax = (ai + xi) & 0xFF;
                let bc = if ai > mid { vhi } else { vlo };
                let r = if (ai > lo) & (ai < hi) { bc } else { ax };
                a[i] = r;
                b[i] = bi;
                ob[i] = r as u8;
            }
            c = b;
            if k < 3 {
                r12[k * 3..k * 3 + 4].copy_from_slice(&ob);
            } else {
                r12[9] = ob[0];
                r12[10] = ob[1];
                r12[11] = ob[2];
            }
        }
    }
    if done < n {
        unfilter_paeth_tail(row, prev, 3, done);
    }
}

/// Branchless 3-threshold Paeth unfilter for `bpp = 6` (RGB16), processing 4 pixels (24 bytes)
/// per iteration with overlapping 8-byte loads so LLVM emits `i16x8` SIMD with zero scratch
/// buffers and zero cross-iteration store-forwarding overlap.
#[inline(never)]
fn unfilter_paeth_6(row: &mut [u8], prev: &[u8]) {
    let n = row.len().min(prev.len());
    let mut a = [0i16; 8];
    let mut c = [0i16; 8];
    let (rc, _) = row[..n].as_chunks_mut::<24>();
    let (pc, _) = prev[..n].as_chunks::<24>();
    let done = rc.len() * 24;
    for (r24, p24) in rc.iter_mut().zip(pc) {
        let mut xs = [[0u8; 8]; 4];
        let mut bs = [[0u8; 8]; 4];
        xs[0].copy_from_slice(&r24[0..8]);
        xs[1].copy_from_slice(&r24[6..14]);
        xs[2].copy_from_slice(&r24[12..20]);
        xs[3][..6].copy_from_slice(&r24[18..24]);
        bs[0].copy_from_slice(&p24[0..8]);
        bs[1].copy_from_slice(&p24[6..14]);
        bs[2].copy_from_slice(&p24[12..20]);
        bs[3][..6].copy_from_slice(&p24[18..24]);
        for k in 0..4 {
            let mut b = [0i16; 8];
            let mut ob = [0u8; 8];
            for i in 0..8 {
                let bi = i16::from(bs[k][i]);
                let ci = c[i];
                let xi = i16::from(xs[k][i]);
                let ai = a[i];
                let d = bi - ci;
                let q = ci - (d << 1);
                let lo = bi.min(q);
                let hi = bi.max(q);
                let cb = ci - bi;
                let mid = ci + ((cb + (cb >> 15)) >> 1);
                let vlo = (bi.min(ci) + xi) & 0xFF;
                let vhi = (bi.max(ci) + xi) & 0xFF;
                let ax = (ai + xi) & 0xFF;
                let bc = if ai > mid { vhi } else { vlo };
                let r = if (ai > lo) & (ai < hi) { bc } else { ax };
                a[i] = r;
                b[i] = bi;
                ob[i] = r as u8;
            }
            c = b;
            if k < 3 {
                r24[k * 6..k * 6 + 8].copy_from_slice(&ob);
            } else {
                r24[18..24].copy_from_slice(&ob[..6]);
            }
        }
    }
    if done < n {
        unfilter_paeth_tail(row, prev, 6, done);
    }
}

#[inline]
fn unfilter_paeth_n<const BPP: usize, const LANES: usize>(row: &mut [u8], prev: &[u8]) {
    let mut a = [0i16; LANES];
    let mut c = [0i16; LANES];
    for (px, above) in row
        .as_chunks_mut::<BPP>()
        .0
        .iter_mut()
        .zip(prev.as_chunks::<BPP>().0)
    {
        let mut b = [0i16; LANES];
        let mut x = [0i16; LANES];
        for i in 0..BPP {
            b[i] = i16::from(above[i]);
            x[i] = i16::from(px[i]);
        }
        let mut pred = [0i16; LANES];
        for i in 0..LANES {
            let da = b[i] - c[i];
            let db = a[i] - c[i];
            let pa = da.abs();
            let pb = db.abs();
            let pc = (da + db).abs();
            // Branchless two-compare select preserving exact `a`, then `b`, then `c` ties.
            let m_bc = (pc - pb) >> 15; // -1 if pc < pb, else 0
            let bc = (c[i] & m_bc) | (b[i] & !m_bc);
            let pbc = pb.min(pc);
            let m_a = (pbc - pa) >> 15; // -1 if pbc < pa, else 0
            pred[i] = (bc & m_a) | (a[i] & !m_a);
        }
        for i in 0..LANES {
            a[i] = (x[i] + pred[i]) & 0xFF;
        }
        for i in 0..BPP {
            px[i] = a[i] as u8;
        }
        c = b;
    }
}

#[inline]
fn unfilter_up(row: &mut [u8], prev: &[u8]) {
    for (cur, &above) in row.iter_mut().zip(prev.iter()) {
        *cur = cur.wrapping_add(above);
    }
}

#[inline]
fn dispatch_sub(row: &mut [u8], bpp: usize) {
    match bpp {
        1 => unfilter_sub_n::<1>(row),
        2 => unfilter_sub_n::<2>(row),
        3 => unfilter_sub_n::<3>(row),
        4 => unfilter_sub_n::<4>(row),
        6 => unfilter_sub_n::<6>(row),
        8 => unfilter_sub_n::<8>(row),
        _ => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
    }
}

/// Unfilter the first scanline of a frame or Adam7 pass (prior row implicitly all zeros).
pub(super) fn unfilter_first_row(
    filter: u8,
    row: &mut [u8],
    bpp: usize,
    simd_enabled: bool,
) -> ImgResult<()> {
    #[cfg(feature = "simd")]
    if simd_enabled
        && matches!(filter, 1 | 4)
        && matches!(bpp, 3 | 4 | 6 | 8)
        && libimg_simd::has_hw_png_unfilter()
    {
        libimg_simd::png_unfilter_sub(row, bpp);
        return Ok(());
    }
    let _ = simd_enabled;
    match filter {
        0 | 2 => Ok(()),
        // With `b = 0` and `c = 0`, Paeth always selects `a` (`pa = 0 <= pb = pc = a`).
        1 | 4 => {
            dispatch_sub(row, bpp);
            Ok(())
        }
        3 => {
            match bpp {
                1 => unfilter_avg_first_n::<1>(row),
                2 => unfilter_avg_first_n::<2>(row),
                3 => unfilter_avg_first_n::<3>(row),
                4 => unfilter_avg_first_n::<4>(row),
                6 => unfilter_avg_first_n::<6>(row),
                8 => unfilter_avg_first_n::<8>(row),
                _ => {
                    for i in bpp..row.len() {
                        row[i] = row[i].wrapping_add(row[i - bpp] >> 1);
                    }
                }
            }
            Ok(())
        }
        other => Err(ImgError::malformed(
            format!("invalid PNG filter type {other}"),
            None,
        )),
    }
}

/// Unfilter a scanline in place given the immediately preceding unfiltered scanline `prev`.
pub(super) fn unfilter_row(
    filter: u8,
    row: &mut [u8],
    prev: &[u8],
    bpp: usize,
    simd_enabled: bool,
) -> ImgResult<()> {
    #[cfg(feature = "simd")]
    if simd_enabled && libimg_simd::has_hw_png_unfilter() {
        match filter {
            0 => return Ok(()),
            1 if matches!(bpp, 3 | 4 | 6 | 8) => {
                libimg_simd::png_unfilter_sub(row, bpp);
                return Ok(());
            }
            2 => {
                libimg_simd::png_unfilter_up(row, prev);
                return Ok(());
            }
            3 if matches!(bpp, 3 | 4 | 6 | 8) => {
                libimg_simd::png_unfilter_avg(row, prev, bpp);
                return Ok(());
            }
            4 if matches!(bpp, 3 | 4 | 6 | 8) => {
                libimg_simd::png_unfilter_paeth(row, prev, bpp);
                return Ok(());
            }
            _ => {}
        }
    }
    let _ = simd_enabled;
    match filter {
        0 => Ok(()),
        1 => {
            dispatch_sub(row, bpp);
            Ok(())
        }
        2 => {
            unfilter_up(row, prev);
            Ok(())
        }
        3 => {
            match bpp {
                1 => unfilter_avg_n::<1>(row, prev),
                2 => unfilter_avg_n::<2>(row, prev),
                3 => unfilter_avg_n::<3>(row, prev),
                4 => unfilter_avg_n::<4>(row, prev),
                6 => unfilter_avg_n::<6>(row, prev),
                8 => unfilter_avg_n::<8>(row, prev),
                _ => {
                    for i in 0..row.len() {
                        let a = if i >= bpp { row[i - bpp] } else { 0 };
                        let avg = ((u16::from(a) + u16::from(prev[i])) >> 1) as u8;
                        row[i] = row[i].wrapping_add(avg);
                    }
                }
            }
            Ok(())
        }
        4 => {
            match bpp {
                1 => unfilter_paeth_n::<1, 1>(row, prev),
                2 => unfilter_paeth_n::<2, 2>(row, prev),
                3 => unfilter_paeth_3(row, prev),
                4 => unfilter_paeth_pow2::<4>(row, prev),
                6 => unfilter_paeth_6(row, prev),
                8 => unfilter_paeth_pow2::<8>(row, prev),
                _ => {
                    for i in 0..row.len() {
                        let (a, c) = if i >= bpp {
                            (row[i - bpp], prev[i - bpp])
                        } else {
                            (0, 0)
                        };
                        row[i] = row[i].wrapping_add(paeth_predict(a, prev[i], c));
                    }
                }
            }
            Ok(())
        }
        other => Err(ImgError::malformed(
            format!("invalid PNG filter type {other}"),
            None,
        )),
    }
}

/// Select the PNG filter (`0..=4`) minimizing the sum of absolute signed residuals
/// (ISO/IEC 15948 §12.8 heuristic).
///
/// When this returns `0` (`None`), the caller should emit `row` directly without reading `best`.
/// Otherwise the filtered bytes are stored in `best[..row.len()]`.
pub(super) fn filter_row_adaptive(
    row: &[u8],
    prev: Option<&[u8]>,
    bpp: usize,
    best: &mut [u8],
    cand: &mut [u8],
) -> u8 {
    let mut best_filter = 0u8;
    let mut best_score = 0u64;
    for &b in row {
        best_score += u64::from((b as i8).unsigned_abs());
    }
    if best_score == 0 {
        return 0;
    }

    // Filter 1: Sub.
    if let Some(score) = try_filter_sub(row, bpp, cand, best_score) {
        best_score = score;
        best_filter = 1;
        best.copy_from_slice(cand);
        if best_score == 0 {
            return 1;
        }
    }

    if let Some(prev_row) = prev {
        // Filter 2: Up.
        if let Some(score) = try_filter_up(row, prev_row, cand, best_score) {
            best_score = score;
            best_filter = 2;
            best.copy_from_slice(cand);
            if best_score == 0 {
                return 2;
            }
        }
        // Filter 3: Average.
        if let Some(score) = try_filter_avg(row, prev_row, bpp, cand, best_score) {
            best_score = score;
            best_filter = 3;
            best.copy_from_slice(cand);
            if best_score == 0 {
                return 3;
            }
        }
        // Filter 4: Paeth.
        if try_filter_paeth(row, prev_row, bpp, cand, best_score).is_some() {
            best_filter = 4;
            best.copy_from_slice(cand);
        }
    }

    best_filter
}

fn try_filter_sub(row: &[u8], bpp: usize, out: &mut [u8], limit: u64) -> Option<u64> {
    let mut score = 0u64;
    let head = bpp.min(row.len());
    for i in 0..head {
        let v = row[i];
        out[i] = v;
        score += u64::from((v as i8).unsigned_abs());
    }
    if score >= limit {
        return None;
    }
    for i in head..row.len() {
        let v = row[i].wrapping_sub(row[i - bpp]);
        out[i] = v;
        score += u64::from((v as i8).unsigned_abs());
        if score >= limit {
            return None;
        }
    }
    Some(score)
}

fn try_filter_up(row: &[u8], prev: &[u8], out: &mut [u8], limit: u64) -> Option<u64> {
    let mut score = 0u64;
    for ((&x, &b), dst) in row.iter().zip(prev.iter()).zip(out.iter_mut()) {
        let v = x.wrapping_sub(b);
        *dst = v;
        score += u64::from((v as i8).unsigned_abs());
        if score >= limit {
            return None;
        }
    }
    Some(score)
}

fn try_filter_avg(row: &[u8], prev: &[u8], bpp: usize, out: &mut [u8], limit: u64) -> Option<u64> {
    let mut score = 0u64;
    let head = bpp.min(row.len());
    for i in 0..head {
        let v = row[i].wrapping_sub(prev[i] >> 1);
        out[i] = v;
        score += u64::from((v as i8).unsigned_abs());
    }
    if score >= limit {
        return None;
    }
    for i in head..row.len() {
        let avg = ((u16::from(row[i - bpp]) + u16::from(prev[i])) >> 1) as u8;
        let v = row[i].wrapping_sub(avg);
        out[i] = v;
        score += u64::from((v as i8).unsigned_abs());
        if score >= limit {
            return None;
        }
    }
    Some(score)
}

fn try_filter_paeth(
    row: &[u8],
    prev: &[u8],
    bpp: usize,
    out: &mut [u8],
    limit: u64,
) -> Option<u64> {
    let mut score = 0u64;
    let head = bpp.min(row.len());
    for i in 0..head {
        // With `a = 0` and `c = 0`, `pa = b`, `pb = 0`, `pc = b`, so Paeth selects `b` (or `0` if `b == 0`).
        let v = row[i].wrapping_sub(prev[i]);
        out[i] = v;
        score += u64::from((v as i8).unsigned_abs());
    }
    if score >= limit {
        return None;
    }
    for i in head..row.len() {
        let v = row[i].wrapping_sub(paeth_predict(row[i - bpp], prev[i], prev[i - bpp]));
        out[i] = v;
        score += u64::from((v as i8).unsigned_abs());
        if score >= limit {
            return None;
        }
    }
    Some(score)
}

/// Convert big-endian `u16` sample pairs in `buf` to native endianness in place, dispatching to
/// `libimg-simd` when `simd_enabled` is `true` and the `simd` feature is enabled.
#[inline]
pub(super) fn swap_u16_be_ne_with_simd(buf: &mut [u8], simd_enabled: bool) {
    #[cfg(feature = "simd")]
    if simd_enabled && libimg_simd::has_hw_png_unfilter() {
        libimg_simd::swap_u16_be_ne(buf);
        return;
    }
    let _ = simd_enabled;
    swap_u16_be_ne(buf);
}

/// Convert big-endian `u16` sample pairs in `buf` to native endianness in place (and vice versa)
/// using 8-byte SWAR.
#[inline]
pub(super) fn swap_u16_be_ne(buf: &mut [u8]) {
    #[cfg(target_endian = "little")]
    {
        let (chunks, rem) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            let v = u64::from_ne_bytes(*chunk);
            let swapped = ((v & 0x00FF_00FF_00FF_00FF) << 8) | ((v & 0xFF00_FF00_FF00_FF00) >> 8);
            *chunk = swapped.to_ne_bytes();
        }
        for pair in rem.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    #[cfg(target_endian = "big")]
    let _ = buf;
}

/// Precomputed row-expansion parameters for a validated PNG header.
pub(super) struct RowExpander<'a> {
    pub(super) color_type: PngColorType,
    pub(super) bit_depth: PngBitDepth,
    pub(super) palette: &'a [[u8; 3]],
    pub(super) trns: &'a PngTransparency,
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn unpack_subbyte(raw: &[u8], x: usize, bits: usize) -> u8 {
    let spb = 8 / bits;
    let mask = ((1u16 << bits) - 1) as u8;
    let shift = 8 - bits * (1 + (x & (spb - 1)));
    (raw[x / spb] >> shift) & mask
}

impl RowExpander<'_> {
    /// Expand one unfiltered wire-order scanline of `width` pixels into `dst` in native-endian
    /// expanded layout (`Gray`/`GrayAlpha`/`Rgb`/`Rgba`, `U8` or `U16`).
    pub(super) fn expand_row(&self, raw: &[u8], width: usize, dst: &mut [u8]) -> ImgResult<()> {
        match (self.color_type, self.bit_depth, self.trns) {
            (
                PngColorType::Grayscale,
                PngBitDepth::One | PngBitDepth::Two | PngBitDepth::Four,
                PngTransparency::None,
            ) => {
                let bits = usize::from(self.bit_depth.bits());
                let scale = match bits {
                    1 => 0xFFu8,
                    2 => 0x55u8,
                    _ => 0x11u8,
                };
                for (x, out) in dst.iter_mut().take(width).enumerate() {
                    *out = unpack_subbyte(raw, x, bits) * scale;
                }
                Ok(())
            }
            (
                PngColorType::Grayscale,
                PngBitDepth::One | PngBitDepth::Two | PngBitDepth::Four,
                PngTransparency::Gray(key),
            ) => {
                let bits = usize::from(self.bit_depth.bits());
                let scale = match bits {
                    1 => 0xFFu8,
                    2 => 0x55u8,
                    _ => 0x11u8,
                };
                let key = *key;
                for (x, out) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .take(width)
                    .enumerate()
                {
                    let sample = unpack_subbyte(raw, x, bits);
                    out[0] = sample * scale;
                    out[1] = if u16::from(sample) == key { 0 } else { 255 };
                }
                Ok(())
            }
            (PngColorType::Grayscale, PngBitDepth::Eight, PngTransparency::Gray(key)) => {
                let key = *key;
                for (&g, out) in raw.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                    out[0] = g;
                    out[1] = if u16::from(g) == key { 0 } else { 255 };
                }
                Ok(())
            }
            (PngColorType::Grayscale, PngBitDepth::Sixteen, PngTransparency::Gray(key)) => {
                let key = *key;
                for (src, out) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                {
                    let g = u16::from_be_bytes(*src);
                    let a = if g == key { 0u16 } else { u16::MAX };
                    let gn = g.to_ne_bytes();
                    let an = a.to_ne_bytes();
                    *out = [gn[0], gn[1], an[0], an[1]];
                }
                Ok(())
            }
            (PngColorType::Rgb, PngBitDepth::Eight, PngTransparency::Rgb(kr, kg, kb)) => {
                let (kr, kg, kb) = (*kr, *kg, *kb);
                for (src, out) in raw
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                {
                    let a = if u16::from(src[0]) == kr
                        && u16::from(src[1]) == kg
                        && u16::from(src[2]) == kb
                    {
                        0
                    } else {
                        255
                    };
                    *out = [src[0], src[1], src[2], a];
                }
                Ok(())
            }
            (PngColorType::Rgb, PngBitDepth::Sixteen, PngTransparency::Rgb(kr, kg, kb)) => {
                let (kr, kg, kb) = (*kr, *kg, *kb);
                for (src, out) in raw
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<8>().0.iter_mut())
                {
                    let r = u16::from_be_bytes([src[0], src[1]]);
                    let g = u16::from_be_bytes([src[2], src[3]]);
                    let b = u16::from_be_bytes([src[4], src[5]]);
                    let a = if r == kr && g == kg && b == kb {
                        0u16
                    } else {
                        u16::MAX
                    };
                    let rn = r.to_ne_bytes();
                    let gn = g.to_ne_bytes();
                    let bn = b.to_ne_bytes();
                    let an = a.to_ne_bytes();
                    *out = [rn[0], rn[1], gn[0], gn[1], bn[0], bn[1], an[0], an[1]];
                }
                Ok(())
            }
            (PngColorType::Indexed, depth, PngTransparency::None) => {
                self.expand_indexed_rgb(raw, width, depth, dst)
            }
            (PngColorType::Indexed, depth, PngTransparency::Palette(alphas)) => {
                self.expand_indexed_rgba(raw, width, depth, alphas, dst)
            }
            (_, PngBitDepth::Eight, PngTransparency::None) => {
                dst.copy_from_slice(raw);
                Ok(())
            }
            (_, PngBitDepth::Sixteen, PngTransparency::None) => {
                dst.copy_from_slice(raw);
                swap_u16_be_ne(dst);
                Ok(())
            }
            _ => Err(ImgError::malformed(
                "invalid PNG color type, bit depth, or tRNS combination",
                None,
            )),
        }
    }

    fn expand_indexed_rgb(
        &self,
        raw: &[u8],
        width: usize,
        depth: PngBitDepth,
        dst: &mut [u8],
    ) -> ImgResult<()> {
        let pal = self.palette;
        if depth == PngBitDepth::Eight {
            for (&idx, out) in raw.iter().zip(dst.as_chunks_mut::<3>().0.iter_mut()) {
                let Some(&rgb) = pal.get(usize::from(idx)) else {
                    return Err(ImgError::malformed(
                        format!("PNG palette index {idx} out of range (len {})", pal.len()),
                        None,
                    ));
                };
                *out = rgb;
            }
        } else {
            let bits = usize::from(depth.bits());
            for (x, out) in dst
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .take(width)
                .enumerate()
            {
                let idx = unpack_subbyte(raw, x, bits);
                let Some(&rgb) = pal.get(usize::from(idx)) else {
                    return Err(ImgError::malformed(
                        format!("PNG palette index {idx} out of range (len {})", pal.len()),
                        None,
                    ));
                };
                *out = rgb;
            }
        }
        Ok(())
    }

    fn expand_indexed_rgba(
        &self,
        raw: &[u8],
        width: usize,
        depth: PngBitDepth,
        alphas: &[u8],
        dst: &mut [u8],
    ) -> ImgResult<()> {
        let pal = self.palette;
        if depth == PngBitDepth::Eight {
            for (&idx, out) in raw.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                let i = usize::from(idx);
                let Some(&rgb) = pal.get(i) else {
                    return Err(ImgError::malformed(
                        format!("PNG palette index {idx} out of range (len {})", pal.len()),
                        None,
                    ));
                };
                let a = alphas.get(i).copied().unwrap_or(255);
                *out = [rgb[0], rgb[1], rgb[2], a];
            }
        } else {
            let bits = usize::from(depth.bits());
            for (x, out) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .take(width)
                .enumerate()
            {
                let idx = unpack_subbyte(raw, x, bits);
                let i = usize::from(idx);
                let Some(&rgb) = pal.get(i) else {
                    return Err(ImgError::malformed(
                        format!("PNG palette index {idx} out of range (len {})", pal.len()),
                        None,
                    ));
                };
                let a = alphas.get(i).copied().unwrap_or(255);
                *out = [rgb[0], rgb[1], rgb[2], a];
            }
        }
        Ok(())
    }
}

/// Scatter an already-expanded Adam7 pass row of `pass_width` pixels into `dst_row`.
pub(super) fn scatter_adam7_row(
    src: &[u8],
    dst_row: &mut [u8],
    pass_width: usize,
    x0: usize,
    dx: usize,
    out_bpp: usize,
) {
    if x0 == 0 && dx == 1 {
        dst_row[..pass_width * out_bpp].copy_from_slice(&src[..pass_width * out_bpp]);
        return;
    }
    let mut dst_x = x0;
    for px in 0..pass_width {
        let s = px * out_bpp;
        let d = dst_x * out_bpp;
        dst_row[d..d + out_bpp].copy_from_slice(&src[s..s + out_bpp]);
        dst_x += dx;
    }
}
