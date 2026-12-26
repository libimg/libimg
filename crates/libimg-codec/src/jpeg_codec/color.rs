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
//   R = Y + 1.402 * (Cr - 128)
//   G = Y - (0.114 * 1.772 / 0.587) * (Cb - 128) - (0.299 * 1.402 / 0.587) * (Cr - 128)
//   B = Y + 1.772 * (Cb - 128)
const CR_TO_R: i32 = 91_881;
const CB_TO_G: i32 = 22_553;
const CR_TO_G: i32 = 46_802;
const CB_TO_B: i32 = 116_130;
const YCBCR_ROUND: i32 = 1 << 15;

#[inline]
fn ycbcr_pixel(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let ys = (i32::from(y) << 16) + YCBCR_ROUND;
    let cbs = i32::from(cb) - 128;
    let crs = i32::from(cr) - 128;
    let r = ((ys + CR_TO_R * crs) >> 16).clamp(0, 255) as u8;
    let g = ((ys - CB_TO_G * cbs - CR_TO_G * crs) >> 16).clamp(0, 255) as u8;
    let b = ((ys + CB_TO_B * cbs) >> 16).clamp(0, 255) as u8;
    (r, g, b)
}

/// Convert exactly 8 planar YCbCr samples to 24 interleaved RGB8 bytes.
#[inline]
pub(super) fn ycbcr_to_rgb_8(y: &[u8; 8], cb: &[u8; 8], cr: &[u8; 8]) -> [u8; 24] {
    let mut out = [0u8; 24];
    for i in 0..8 {
        let (r, g, b) = ycbcr_pixel(y[i], cb[i], cr[i]);
        out[i * 3] = r;
        out[i * 3 + 1] = g;
        out[i * 3 + 2] = b;
    }
    out
}

/// Convert `width` samples of planar YCbCr to interleaved RGB8.
#[inline]
pub(super) fn ycbcr_to_rgb_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], width: usize) {
    let y = &y[..width];
    let cb = &cb[..width];
    let cr = &cr[..width];
    let out = out[..width * 3].as_chunks_mut::<3>().0;
    for (((&yv, &cbv), &crv), dst) in y.iter().zip(cb).zip(cr).zip(out) {
        let (r, g, b) = ycbcr_pixel(yv, cbv, crv);
        *dst = [r, g, b];
    }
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
pub(super) fn upsample_h2v2_row(near: &[u8], far: &[u8], out: &mut [u8], in_w: usize) {
    let near = &near[..in_w];
    let far = &far[..in_w];
    let out = &mut out[..in_w * 2];
    let t0 = 3 * u16::from(near[0]) + u16::from(far[0]);
    if in_w == 1 {
        let v = ((t0 + 2) >> 2) as u8;
        out[0] = v;
        out[1] = v;
        return;
    }
    out[0] = ((t0 + 2) >> 2) as u8;

    let pairs = in_w - 1;
    let nl = &near[..pairs];
    let nr = &near[1..in_w];
    let fl = &far[..pairs];
    let fr = &far[1..in_w];
    let mid = &mut out[1..1 + pairs * 2];

    let (nlc, nlr) = nl.as_chunks::<16>();
    let (nrc, nrr) = nr.as_chunks::<16>();
    let (flc, flr) = fl.as_chunks::<16>();
    let (frc, frr) = fr.as_chunks::<16>();
    let (mc, mr) = mid.as_chunks_mut::<32>();
    for ((((nl16, nr16), fl16), fr16), m32) in nlc.iter().zip(nrc).zip(flc).zip(frc).zip(mc) {
        for i in 0..16 {
            let a = 3 * u16::from(nl16[i]) + u16::from(fl16[i]);
            let b = 3 * u16::from(nr16[i]) + u16::from(fr16[i]);
            m32[i * 2] = ((3 * a + b + 8) >> 4) as u8;
            m32[i * 2 + 1] = ((a + 3 * b + 8) >> 4) as u8;
        }
    }
    for ((((&nlv, &nrv), &flv), &frv), dst) in nlr
        .iter()
        .zip(nrr)
        .zip(flr)
        .zip(frr)
        .zip(mr.as_chunks_mut::<2>().0)
    {
        let a = 3 * u16::from(nlv) + u16::from(flv);
        let b = 3 * u16::from(nrv) + u16::from(frv);
        *dst = [((3 * a + b + 8) >> 4) as u8, ((a + 3 * b + 8) >> 4) as u8];
    }

    let t_last = 3 * u16::from(near[in_w - 1]) + u16::from(far[in_w - 1]);
    out[in_w * 2 - 1] = ((t_last + 2) >> 2) as u8;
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
