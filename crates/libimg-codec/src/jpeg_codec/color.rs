//! Clean-room JPEG chroma upsampling (centered JFIF triangle filters and general
//! `H/V` replication) and fixed-point color conversion (ITU-T T.871 YCbCr, RGB,
//! Gray, and Adobe Technical Note #5116 CMYK/YCCK).

/// Input color model determined from component count, `APP0` JFIF, `APP14` Adobe
/// color transform, and `SOF` component identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColorModel {
    Gray,
    YCbCr,
    Rgb,
    /// 4-component JPEG CMYK using the Adobe inverted-ink convention (`255` = no
    /// ink, `0` = full ink), matching `APP14` `transform = 0` and standard JPEG
    /// decoders when `APP14` is absent.
    Cmyk,
    /// 4-component Adobe `APP14` YCCK (`transform = 2`).
    Ycck,
}

// ITU-T T.871 (JFIF) YCbCr -> RGB fixed-point coefficients scaled by 2^16:
//   R = Y + 1.402 * (Cr - 128)                                                 (91_881)
//   G = Y - (0.114 * 1.772 / 0.587) * (Cb - 128)
//         - (0.299 * 1.402 / 0.587) * (Cr - 128)                               (-22_553, -46_802)
//   B = Y + 1.772 * (Cb - 128)                                                 (116_130)
//
// Evaluated in 16-bit arithmetic with exact `pmulhw`-friendly high-half multiplies
// for R/B and split `i16` multiplies for G (bit-identical to the 32-bit Q16
// `((y << 16) + 32_768 + ...) >> 16` formula for all `y, cb, cr in 0..=255`,
// avoiding `i32` multiply emulation on baseline SSE2):
//   91_881  = 65_536 + 26_345  -> ((mulhi(2 * crs,  26_345) + 1) >> 1)
//   116_130 = 2 * 65_536 - 14_942 -> ((mulhi(2 * cbs, -14_942) + 1) >> 1)
//   -22_553 = -88 * 256 - 25
//   -46_802 = -65_536 + 73 * 256 + 46
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn mulhi_i16(a: i16, b: i16) -> i16 {
    ((i32::from(a) * i32::from(b)) >> 16) as i16
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn ycbcr_pixel(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let yi = i16::from(y);
    let cbs = i16::from(cb) - 128;
    let crs = i16::from(cr) - 128;
    let cbs2 = cbs << 1;
    let crs2 = crs << 1;
    let r = yi + crs + ((mulhi_i16(crs2, 26_345) + 1) >> 1);
    let b = yi + cbs2 + ((mulhi_i16(cbs2, -14_942) + 1) >> 1);
    // All intermediate products and sums stay strictly within `i16` (`<= 20_772`).
    let g_lo = (46 * crs - 25 * cbs) >> 8;
    let g = yi - crs + ((128 - 88 * cbs + 73 * crs + g_lo) >> 8);
    (
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    )
}

/// Convert 256 planar YCbCr samples into `[r | (g << 8), b]` `u16` pairs, kept
/// out of line from RGB3 packing so baseline SSE2 picks 8-wide `i16` vectors
/// (`pmulhw`/`pmullw`/`punpcklwd`/`punpckhwd`, zero spills) instead of a
/// 50-instruction 3-byte interleave shuffle cascade.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn ycbcr_256_to_planar(
    y: &[u8; 256],
    cb: &[u8; 256],
    cr: &[u8; 256],
    r: &mut [u8; 256],
    g: &mut [u8; 256],
    b: &mut [u8; 256],
) {
    for i in 0..256 {
        let yi = i16::from(y[i]);
        let cbs = i16::from(cb[i]) - 128;
        let crs = i16::from(cr[i]) - 128;
        let cbs2 = cbs + cbs;
        let crs2 = crs + crs;
        let yi2 = yi + yi + 1;
        let rv = (yi2 + crs2 + mulhi_i16(crs2, 26_345)) >> 1;
        let bv = (yi2 + cbs2 + cbs2 + mulhi_i16(cbs2, -14_942)) >> 1;
        let g_lo = (46 * crs - 25 * cbs) >> 8;
        let gv = yi - crs + ((128 - 88 * cbs + 73 * crs + g_lo) >> 8);
        r[i] = rv.clamp(0, 255) as u8;
        g[i] = gv.clamp(0, 255) as u8;
        b[i] = bv.clamp(0, 255) as u8;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn interleave_planar_256_u64(r: &mut [u8; 256], g: &mut [u8; 256], b: &mut [u8; 256]) {
    // 3-stage power-of-two byte/word/dword 3-way interleave in u64 lanes,
    // transforming `r`/`g`/`b` in place (zero stack zero-init) so each triple
    // `(r[8i..], g[8i..], b[8i..])` holds 24 contiguous interleaved RGB bytes.
    const M8: u64 = 0x00ff_00ff_00ff_00ff;
    const M16: u64 = 0x0000_ffff_0000_ffff;
    const M32: u64 = 0x0000_0000_ffff_ffff;
    let (rc, _) = r.as_chunks_mut::<8>();
    let (gc, _) = g.as_chunks_mut::<8>();
    let (bc, _) = b.as_chunks_mut::<8>();
    for i in 0..32 {
        let rd = u64::from_le_bytes(rc[i]);
        let gd = u64::from_le_bytes(gc[i]);
        let bd = u64::from_le_bytes(bc[i]);
        let r_lo = rd & M8;
        let b_lo = bd & M8;
        let g_lo = gd & M8;
        let rg = r_lo | (g_lo << 8);
        let br = b_lo | (rd ^ r_lo);
        let gb = ((gd ^ g_lo) >> 8) | (bd ^ b_lo);
        let rg_lo = rg & M16;
        let gb_lo = gb & M16;
        let br_lo = br & M16;
        let w0 = rg_lo | (br_lo << 16);
        let w1 = gb_lo | (rg ^ rg_lo);
        let w2 = ((br ^ br_lo) >> 16) | (gb ^ gb_lo);
        let w0_lo = w0 & M32;
        let w2_lo = w2 & M32;
        rc[i] = (w0_lo | (w1 << 32)).to_le_bytes();
        gc[i] = (w2_lo | (w0 ^ w0_lo)).to_le_bytes();
        bc[i] = ((w1 >> 32) | (w2 ^ w2_lo)).to_le_bytes();
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn pack_planar_256_to_rgb(
    r: &mut [u8; 256],
    g: &mut [u8; 256],
    b: &mut [u8; 256],
    out: &mut [u8; 768],
) {
    interleave_planar_256_u64(r, g, b);
    let (rc, _) = r.as_chunks::<8>();
    let (gc, _) = g.as_chunks::<8>();
    let (bc, _) = b.as_chunks::<8>();
    let (oc, _) = out.as_chunks_mut::<48>();
    for k in 0..16 {
        let d = &mut oc[k];
        d[0..8].copy_from_slice(&rc[k * 2]);
        d[8..16].copy_from_slice(&gc[k * 2]);
        d[16..24].copy_from_slice(&bc[k * 2]);
        d[24..32].copy_from_slice(&rc[k * 2 + 1]);
        d[32..40].copy_from_slice(&gc[k * 2 + 1]);
        d[40..48].copy_from_slice(&bc[k * 2 + 1]);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn ycbcr_slice_to_rgbx(y: &[u8], cb: &[u8], cr: &[u8], rgbx: &mut [[u16; 2]]) {
    for (((&yv, &cbv), &crv), dst) in y.iter().zip(cb).zip(cr).zip(rgbx) {
        let (r, g, b) = ycbcr_pixel(yv, cbv, crv);
        *dst = [u16::from(r) | (u16::from(g) << 8), u16::from(b)];
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
fn pack_planar_256_append_rgb(
    r: &mut [u8; 256],
    g: &mut [u8; 256],
    b: &mut [u8; 256],
    out: &mut Vec<u8>,
) {
    out.reserve(768);
    interleave_planar_256_u64(r, g, b);
    let (rc, _) = r.as_chunks::<8>();
    let (gc, _) = g.as_chunks::<8>();
    let (bc, _) = b.as_chunks::<8>();
    for k in 0..16 {
        let mut d = [0u8; 48];
        d[0..8].copy_from_slice(&rc[k * 2]);
        d[8..16].copy_from_slice(&gc[k * 2]);
        d[16..24].copy_from_slice(&bc[k * 2]);
        d[24..32].copy_from_slice(&rc[k * 2 + 1]);
        d[32..40].copy_from_slice(&gc[k * 2 + 1]);
        d[40..48].copy_from_slice(&bc[k * 2 + 1]);
        out.extend_from_slice(&d);
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(super) fn ycbcr_256_to_rgb(
    y: &[u8; 256],
    cb: &[u8; 256],
    cr: &[u8; 256],
    out: &mut [u8; 768],
    planes: &mut [[u8; 256]; 3],
) {
    let [rp, gp, bp] = planes;
    ycbcr_256_to_planar(y, cb, cr, rp, gp, bp);
    pack_planar_256_to_rgb(rp, gp, bp, out);
}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
pub(super) fn ycbcr_256_append_rgb(
    y: &[u8; 256],
    cb: &[u8; 256],
    cr: &[u8; 256],
    out: &mut Vec<u8>,
    planes: &mut [[u8; 256]; 3],
) {
    let [rp, gp, bp] = planes;
    ycbcr_256_to_planar(y, cb, cr, rp, gp, bp);
    pack_planar_256_append_rgb(rp, gp, bp, out);
}

/// Convert `width` samples of planar YCbCr to interleaved RGB8, reusing a
/// caller-owned 256-pixel scratch buffer to avoid per-row zero-initialization.
#[inline]
pub(super) fn ycbcr_to_rgb_row_scratch(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
    width: usize,
    simd_enabled: bool,
    rgbx: &mut [[u16; 2]; 256],
) {
    let y = &y[..width];
    let cb = &cb[..width];
    let cr = &cr[..width];
    let out = &mut out[..width * 3];
    #[cfg(feature = "simd")]
    if simd_enabled && width >= 16 && libimg_simd::has_hw_jpeg() {
        libimg_simd::jpeg_ycbcr_to_rgb(y, cb, cr, out);
        return;
    }
    let _ = simd_enabled;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (yc, yr) = y.as_chunks::<256>();
        let (cbc, cbr) = cb.as_chunks::<256>();
        let (crc, crr) = cr.as_chunks::<256>();
        let (oc, _) = out.as_chunks_mut::<768>();
        if !yc.is_empty() {
            let mut planes = [[0u8; 256]; 3];
            for (((y256, cb256), cr256), o768) in yc.iter().zip(cbc).zip(crc).zip(oc) {
                ycbcr_256_to_rgb(y256, cb256, cr256, o768, &mut planes);
            }
            if yr.len() >= 128
                && let (Some(yt), Some(cbt), Some(crt), Some(ot)) = (
                    y.last_chunk::<256>(),
                    cb.last_chunk::<256>(),
                    cr.last_chunk::<256>(),
                    out.last_chunk_mut::<768>(),
                )
            {
                ycbcr_256_to_rgb(yt, cbt, crt, ot, &mut planes);
                return;
            }
        }
        if yr.len() >= 16 {
            let n = yr.len();
            let or = &mut out[(width - n) * 3..];
            ycbcr_slice_to_rgbx(yr, cbr, crr, &mut rgbx[..n]);
            for (i, &[rg, b]) in rgbx[..n - 1].iter().enumerate() {
                let w = u32::from(rg) | (u32::from(b) << 16);
                or[i * 3..i * 3 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let [rg, b] = rgbx[n - 1];
            or[(n - 1) * 3..(n - 1) * 3 + 2].copy_from_slice(&rg.to_le_bytes());
            or[n * 3 - 1] = b as u8;
        } else {
            let or = &mut out[(width - yr.len()) * 3..];
            for (((&yv, &cbv), &crv), dst) in
                yr.iter().zip(cbr).zip(crr).zip(or.as_chunks_mut::<3>().0)
            {
                let (r, g, b) = ycbcr_pixel(yv, cbv, crv);
                *dst = [r, g, b];
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = rgbx;
        for (((&yv, &cbv), &crv), dst) in y.iter().zip(cb).zip(cr).zip(out.as_chunks_mut::<3>().0) {
            let (r, g, b) = ycbcr_pixel(yv, cbv, crv);
            *dst = [r, g, b];
        }
    }
}

/// Convert `width` samples of planar YCbCr to interleaved RGB8.
#[inline]
pub(super) fn ycbcr_to_rgb_row(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
    width: usize,
    simd_enabled: bool,
) {
    #[cfg(feature = "simd")]
    if simd_enabled && width >= 16 && libimg_simd::has_hw_jpeg() {
        libimg_simd::jpeg_ycbcr_to_rgb(
            &y[..width],
            &cb[..width],
            &cr[..width],
            &mut out[..width * 3],
        );
        return;
    }
    let mut rgbx = [[0u16; 2]; 256];
    ycbcr_to_rgb_row_scratch(y, cb, cr, out, width, simd_enabled, &mut rgbx);
}

/// Interleave `width` samples of planar RGB into RGB8.
#[inline]
pub(super) fn rgb_to_rgb_row(r: &[u8], g: &[u8], b: &[u8], out: &mut [u8], width: usize) {
    let r = &r[..width];
    let g = &g[..width];
    let b = &b[..width];
    let out = out[..width * 3].as_chunks_mut::<3>().0;
    for (((&rv, &gv), &bv), dst) in r.iter().zip(g).zip(b).zip(out) {
        *dst = [rv, gv, bv];
    }
}

/// Convert `width` samples of planar inverted-ink JPEG CMYK to interleaved RGB8.
#[inline]
pub(super) fn cmyk_to_rgb_row(planes: [&[u8]; 4], out: &mut [u8], width: usize) {
    let c = &planes[0][..width];
    let m = &planes[1][..width];
    let y = &planes[2][..width];
    let k = &planes[3][..width];
    let out = out[..width * 3].as_chunks_mut::<3>().0;
    for ((((&cv, &mv), &yv), &kv), dst) in c.iter().zip(m).zip(y).zip(k).zip(out) {
        let ki = u32::from(kv);
        *dst = [
            ((u32::from(cv) * ki + 127) / 255) as u8,
            ((u32::from(mv) * ki + 127) / 255) as u8,
            ((u32::from(yv) * ki + 127) / 255) as u8,
        ];
    }
}

/// Convert `width` samples of planar Adobe YCCK to interleaved RGB8.
///
/// In Adobe `APP14` YCCK (`transform = 2`), `(Y, Cb, Cr)` encodes
/// `(255 - C_inv, 255 - M_inv, 255 - Y_inv)` (i.e. raw CMY ink) and `K` is
/// stored inverted (`255` = no ink, `0` = full ink).
#[inline]
pub(super) fn ycck_to_rgb_row(planes: [&[u8]; 4], out: &mut [u8], width: usize) {
    let y = &planes[0][..width];
    let cb = &planes[1][..width];
    let cr = &planes[2][..width];
    let k = &planes[3][..width];
    let out = out[..width * 3].as_chunks_mut::<3>().0;
    for ((((&yv, &cbv), &crv), &kv), dst) in y.iter().zip(cb).zip(cr).zip(k).zip(out) {
        let (c_ink, m_ink, y_ink) = ycbcr_pixel(yv, cbv, crv);
        let ki = u32::from(kv);
        *dst = [
            ((u32::from(255 - c_ink) * ki + 127) / 255) as u8,
            ((u32::from(255 - m_ink) * ki + 127) / 255) as u8,
            ((u32::from(255 - y_ink) * ki + 127) / 255) as u8,
        ];
    }
}

/// Centered 2x horizontal (3:1 triangle) upsampling of `src[..in_w]` into
/// `out[..in_w * 2]`. Caller ensures `in_w >= 1` and `out.len() >= in_w * 2`.
#[inline]
pub(super) fn upsample_h2v1_row(src: &[u8], out: &mut [u8], in_w: usize) {
    let src = &src[..in_w];
    let out = &mut out[..in_w * 2];
    if in_w == 1 {
        out[0] = src[0];
        out[1] = src[0];
        return;
    }
    out[0] = src[0];
    let pairs = in_w - 1;
    let left = &src[..pairs];
    let right = &src[1..in_w];
    let mid = out[1..1 + pairs * 2].as_chunks_mut::<2>().0;
    for ((&lv, &rv), dst) in left.iter().zip(right).zip(mid) {
        let a = u16::from(lv);
        let b = u16::from(rv);
        *dst = [((3 * a + b + 2) >> 2) as u8, ((a + 3 * b + 2) >> 2) as u8];
    }
    out[in_w * 2 - 1] = src[in_w - 1];
}

/// Centered 2x vertical (3:1 triangle) upsampling of `near` and `far` into `out[..width]`.
#[inline]
pub(super) fn upsample_h1v2_row(near: &[u8], far: &[u8], out: &mut [u8], width: usize) {
    let near = &near[..width];
    let far = &far[..width];
    let out = &mut out[..width];
    for ((&n, &f), d) in near.iter().zip(far).zip(out) {
        *d = ((3 * u16::from(n) + u16::from(f) + 2) >> 2) as u8;
    }
}

/// Centered 2x2 (9:3:3:1 triangle) upsampling of `near[..in_w]` and `far[..in_w]`
/// into `out[..in_w * 2]`. Caller ensures `in_w >= 1` and `out.len() >= in_w * 2`.
#[inline]
pub(super) fn upsample_h2v2_row(
    near: &[u8],
    far: &[u8],
    out: &mut [u8],
    in_w: usize,
    simd_enabled: bool,
) {
    let near = &near[..in_w];
    let far = &far[..in_w];
    let out = &mut out[..in_w * 2];
    #[cfg(feature = "simd")]
    if simd_enabled && in_w >= 17 && libimg_simd::has_hw_jpeg() {
        libimg_simd::jpeg_upsample_h2v2(near, far, out);
        return;
    }
    let _ = simd_enabled;
    let t0 = 3 * u16::from(near[0]) + u16::from(far[0]);
    if in_w == 1 {
        let v = ((t0 + 2) >> 2) as u8;
        out[0] = v;
        out[1] = v;
        return;
    }
    out[0] = ((t0 + 2) >> 2) as u8;

    let pairs = in_w - 1;
    let nr = &near[1..in_w];
    let fr = &far[1..in_w];
    let mid = &mut out[1..1 + pairs * 2];

    // Compute each vertical blend `3 * near + far` once per sample in 64-sample
    // L1 tiles instead of twice per adjacent pair.
    #[inline(never)]
    fn tile64(nr64: &[u8; 64], fr64: &[u8; 64], m128: &mut [u8; 128], prev: u16) -> u16 {
        let mut t = [0u16; 65];
        t[0] = prev;
        for i in 0..64 {
            let n = u16::from(nr64[i]);
            t[i + 1] = (n << 1) + n + u16::from(fr64[i]);
        }
        #[cfg(not(target_arch = "wasm32"))]
        for i in 0..64 {
            let a = t[i];
            let b = t[i + 1];
            let s = a + b + 8;
            let lo = (s + a + a) >> 4;
            let hi = ((s + b + b) << 4) & 0xFF00;
            m128[i * 2..i * 2 + 2].copy_from_slice(&(lo | hi).to_le_bytes());
        }
        #[cfg(target_arch = "wasm32")]
        for i in 0..64 {
            let a = t[i];
            let b = t[i + 1];
            let s = a + b + 8;
            m128[i * 2] = ((s + (a << 1)) >> 4) as u8;
            m128[i * 2 + 1] = ((s + (b << 1)) >> 4) as u8;
        }
        t[64]
    }
    let (nrc, nrr) = nr.as_chunks::<64>();
    let (frc, frr) = fr.as_chunks::<64>();
    let (mc, _) = mid.as_chunks_mut::<128>();
    let mut prev = t0;
    for ((nr64, fr64), m128) in nrc.iter().zip(frc).zip(mc) {
        prev = tile64(nr64, fr64, m128, prev);
    }
    if nrr.len() >= 16
        && let (Some(nrt), Some(frt), Some(mt)) = (
            nr.last_chunk::<64>(),
            fr.last_chunk::<64>(),
            mid.last_chunk_mut::<128>(),
        )
    {
        let p = pairs - 64;
        let tp = 3 * u16::from(near[p]) + u16::from(far[p]);
        prev = tile64(nrt, frt, mt, tp);
    } else {
        let mr = &mut mid[pairs * 2 - nrr.len() * 2..];
        for ((&nrv, &frv), dst) in nrr.iter().zip(frr).zip(mr.as_chunks_mut::<2>().0) {
            let b = 3 * u16::from(nrv) + u16::from(frv);
            *dst = [
                ((3 * prev + b + 8) >> 4) as u8,
                ((prev + 3 * b + 8) >> 4) as u8,
            ];
            prev = b;
        }
    }

    out[in_w * 2 - 1] = ((prev + 2) >> 2) as u8;
}

/// General horizontal nearest-neighbor upsampling for arbitrary `h_samp` / `max_h`
/// ratios (e.g. `4:1:1`, `3:1`, `3:2`). Caller ensures `src_w >= 1` and `max_h >= 1`.
#[inline]
pub(super) fn upsample_generic_row(
    src: &[u8],
    src_w: usize,
    h_samp: usize,
    max_h: usize,
    out: &mut [u8],
    width: usize,
) {
    let src = &src[..src_w];
    let out = &mut out[..width];
    let last = src_w - 1;
    for (x, d) in out.iter_mut().enumerate() {
        let sx = ((x * h_samp) / max_h).min(last);
        *d = src[sx];
    }
}

/// Precompute horizontal `3:1` and `1:3` chroma sums (`hl[i] = 3*c[i]+c[i+1]`,
/// `hh[i] = c[i]+3*c[i+1]`) for `cw - 1` adjacent pairs.
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
pub(super) fn h2v2_horiz_init(c: &[u8], hl: &mut [u16], hh: &mut [u16], cw: usize) {
    if cw <= 1 {
        return;
    }
    let pairs = cw - 1;
    let (a, b) = (&c[..pairs], &c[1..cw]);
    let (hl, hh) = (&mut hl[..pairs], &mut hh[..pairs]);
    for i in 0..pairs {
        let x = u16::from(a[i]);
        let y = u16::from(b[i]);
        let s = x + y;
        hl[i] = s + x + x;
        hh[i] = s + y + y;
    }
}

/// Emit both luma-rate rows between the previously initialized chroma row
/// (whose endpoints are `prev_first`/`prev_last` and horizontal sums live in
/// `hl`/`hh`) and `c1`, updating `hl`/`hh` in place for the next row pair.
/// Bit-exact with two calls to [`upsample_h2v2_row`] (`3*(3a+b)+(3c+d) == 3*(3a+c)+(3b+d)`).
#[cfg(not(target_arch = "wasm32"))]
#[inline(never)]
pub(super) fn h2v2_horiz_step(
    c1: &[u8],
    prev_ends: (u8, u8),
    h: (&mut [u16], &mut [u16]),
    out0: &mut [u8],
    out1: &mut [u8],
    cw: usize,
) -> (u8, u8) {
    let c1 = &c1[..cw];
    let f1 = c1[0];
    let l1_end = c1[cw - 1];
    let (a0, b0) = (u16::from(prev_ends.0), u16::from(f1));
    out0[0] = ((3 * a0 + b0 + 2) >> 2) as u8;
    out1[0] = ((a0 + 3 * b0 + 2) >> 2) as u8;
    let pairs = cw - 1;
    let (a, b) = (&c1[..pairs], &c1[1..cw]);
    let (hl, hh) = (&mut h.0[..pairs], &mut h.1[..pairs]);
    let (d0, _) = out0[1..1 + pairs * 2].as_chunks_mut::<2>();
    let (d1, _) = out1[1..1 + pairs * 2].as_chunks_mut::<2>();
    for i in 0..pairs {
        let x = u16::from(a[i]);
        let y = u16::from(b[i]);
        let s = x + y;
        let l1 = s + x + x;
        let h1 = s + y + y;
        let l0 = hl[i];
        let h0 = hh[i];
        hl[i] = l1;
        hh[i] = h1;
        let sl = l0 + l1 + 8;
        let sh = h0 + h1 + 8;
        d0[i] = (((sl + l0 + l0) >> 4) | (((sh + h0 + h0) << 4) & 0xFF00)).to_le_bytes();
        d1[i] = (((sl + l1 + l1) >> 4) | (((sh + h1 + h1) << 4) & 0xFF00)).to_le_bytes();
    }
    let (ae, be) = (u16::from(prev_ends.1), u16::from(l1_end));
    out0[2 * cw - 1] = ((3 * ae + be + 2) >> 2) as u8;
    out1[2 * cw - 1] = ((ae + 3 * be + 2) >> 2) as u8;
    (f1, l1_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q16_ref(y: u8, cb: u8, cr: u8) -> [u8; 3] {
        let ys = (i32::from(y) << 16) + 32_768;
        let cbs = i32::from(cb) - 128;
        let crs = i32::from(cr) - 128;
        [
            ((ys + 91_881 * crs) >> 16).clamp(0, 255) as u8,
            ((ys - 22_553 * cbs - 46_802 * crs) >> 16).clamp(0, 255) as u8,
            ((ys + 116_130 * cbs) >> 16).clamp(0, 255) as u8,
        ]
    }

    #[test]
    fn ycbcr_i16_matches_q16_exhaustive_and_tile_widths() {
        let cr_row: [u8; 256] = core::array::from_fn(|i| i as u8);
        let mut out = [0u8; 768];
        let mut scratch = [[0u16; 2]; 256];
        for yv in [0u8, 1, 64, 128, 191, 254, 255] {
            let y_row = [yv; 256];
            for cbv in 0u8..=255 {
                let cb_row = [cbv; 256];
                ycbcr_to_rgb_row_scratch(
                    &y_row,
                    &cb_row,
                    &cr_row,
                    &mut out,
                    256,
                    false,
                    &mut scratch,
                );
                for crv in 0usize..256 {
                    assert_eq!(
                        &out[crv * 3..crv * 3 + 3],
                        &q16_ref(yv, cbv, crv as u8),
                        "y={yv} cb={cbv} cr={crv}"
                    );
                }
            }
        }

        let y: Vec<u8> = (0..513).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let cb: Vec<u8> = (0..513).map(|i| ((i * 73 + 5) & 0xFF) as u8).collect();
        let cr: Vec<u8> = (0..513).map(|i| ((i * 131 + 19) & 0xFF) as u8).collect();
        for w in [
            0usize, 1, 2, 15, 16, 17, 64, 220, 254, 255, 256, 257, 512, 513,
        ] {
            let mut got = vec![0xA5u8; w * 3 + 4];
            ycbcr_to_rgb_row(&y, &cb, &cr, &mut got, w, false);
            for i in 0..w {
                assert_eq!(
                    &got[i * 3..i * 3 + 3],
                    &q16_ref(y[i], cb[i], cr[i]),
                    "w={w} i={i}"
                );
            }
            assert_eq!(&got[w * 3..], &[0xA5; 4], "sentinel w={w}");
        }
    }

    #[test]
    fn upsample_h2v2_matches_triangle_ref_across_widths() {
        let near: Vec<u8> = (0..35).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let far: Vec<u8> = (0..35).map(|i| ((i * 97 + 23) & 0xFF) as u8).collect();
        for w in 1usize..=35 {
            let mut got = vec![0x5Au8; w * 2 + 2];
            upsample_h2v2_row(&near, &far, &mut got, w, false);
            let t = |i: usize| 3 * u16::from(near[i]) + u16::from(far[i]);
            assert_eq!(got[0], ((t(0) + 2) >> 2) as u8, "w={w} head");
            for i in 0..w - 1 {
                let (a, b) = (t(i), t(i + 1));
                assert_eq!(
                    got[1 + i * 2],
                    ((3 * a + b + 8) >> 4) as u8,
                    "w={w} i={i} l"
                );
                assert_eq!(
                    got[2 + i * 2],
                    ((a + 3 * b + 8) >> 4) as u8,
                    "w={w} i={i} r"
                );
            }
            assert_eq!(got[w * 2 - 1], ((t(w - 1) + 2) >> 2) as u8, "w={w} tail");
            assert_eq!(&got[w * 2..], &[0x5A; 2], "sentinel w={w}");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn h2v2_horiz_step_and_ycbcr_256_append_match_reference() {
        let mut hl = [0u16; 2048];
        let mut hh = [0u16; 2048];
        for &cw in &[1usize, 2, 3, 7, 16, 63, 64, 65, 1134, 2048] {
            let rows: Vec<Vec<u8>> = (0..4)
                .map(|r| {
                    (0..cw)
                        .map(|i| ((i * 37 + r * 91 + 13) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            h2v2_horiz_init(&rows[0], &mut hl, &mut hh, cw);
            let mut ends = (rows[0][0], rows[0][cw - 1]);
            let mut g0 = vec![0u8; cw * 2];
            let mut g1 = vec![0u8; cw * 2];
            let mut e0 = vec![0u8; cw * 2];
            let mut e1 = vec![0u8; cw * 2];
            for r in 0..3 {
                ends =
                    h2v2_horiz_step(&rows[r + 1], ends, (&mut hl, &mut hh), &mut g0, &mut g1, cw);
                upsample_h2v2_row(&rows[r], &rows[r + 1], &mut e0, cw, false);
                upsample_h2v2_row(&rows[r + 1], &rows[r], &mut e1, cw, false);
                assert_eq!(g0, e0, "cw={cw} r={r} out0");
                assert_eq!(g1, e1, "cw={cw} r={r} out1");
            }
        }

        let mut y = [0u8; 256];
        let mut cb = [0u8; 256];
        let mut cr = [0u8; 256];
        for i in 0..256 {
            y[i] = ((i * 53 + 7) & 0xFF) as u8;
            cb[i] = ((i * 101 + 3) & 0xFF) as u8;
            cr[i] = ((i * 197 + 19) & 0xFF) as u8;
        }
        let mut planes = [[0u8; 256]; 3];
        let mut got_vec = Vec::new();
        ycbcr_256_append_rgb(&y, &cb, &cr, &mut got_vec, &mut planes);
        let mut got_arr = [0u8; 768];
        ycbcr_256_to_rgb(&y, &cb, &cr, &mut got_arr, &mut planes);
        let mut exp = [0u8; 768];
        for i in 0..256 {
            let (r, g, b) = ycbcr_pixel(y[i], cb[i], cr[i]);
            exp[i * 3] = r;
            exp[i * 3 + 1] = g;
            exp[i * 3 + 2] = b;
        }
        assert_eq!(got_vec.as_slice(), exp.as_slice());
        assert_eq!(got_arr, exp);
    }
}
