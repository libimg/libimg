#![forbid(unsafe_code)]
#![cfg(feature = "raw")]

//! Clean-room Canon CR3 (`ftyp 'crx '`, `moov`/`CTBO`/`CMT1..CMT4`/`CRAW`/`CMP1`,
//! lossless CRX wavelet + Golomb-Rice tiles, seekable `ByteSource` ROI,
//! `CodecDescriptor`/`ImgContext` integration, adversarial boundary tests) and
//! `OpChain` `Op::ToneMap` parity tests.

use libimg::{
    CodecFormat, ContainerKind, ImgContext, Op, OpChain, ToneMapCurve,
    decode_camera_raw as facade_decode_camera_raw, develop_camera_raw,
};
use libimg_codec::{check_container_preflight, decode_auto, sniff_container};
use libimg_core::{CfaPattern, ImgError, ResourceBudget};
use libimg_io::{MeteredSource, SliceSource};
use libimg_raw::{
    CameraRawFormat, DevelopParams, HighlightRecoveryMode, HighlightRecoveryParams, RawToneMap,
    SmartRawOptions, decode_camera_raw, decode_camera_raw_roi_source, decode_camera_raw_source,
    preflight_camera_raw_prefix, preflight_camera_raw_source, shift_bayer_pattern,
    sniff_camera_raw,
};

const CANON_MOOV_UUID: [u8; 16] = [
    0x85, 0xC0, 0xB6, 0x87, 0x82, 0x0F, 0x11, 0xE0, 0x81, 0x11, 0xF4, 0xCE, 0x46, 0x2B, 0x6A, 0x48,
];

fn bmff_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.push(version);
    inner.push(((flags >> 16) & 0xFF) as u8);
    inner.push(((flags >> 8) & 0xFF) as u8);
    inner.push((flags & 0xFF) as u8);
    inner.extend_from_slice(body);
    bmff_box(fourcc, &inner)
}

fn build_tiff_le(tags: &[(u16, u16, u32, Vec<u8>)]) -> Vec<u8> {
    let mut sorted = tags.to_vec();
    sorted.sort_by_key(|t| t.0);
    let ifd_end = 8 + 2 + sorted.len() * 12 + 4;
    let mut out = vec![0u8; ifd_end];
    out[0..4].copy_from_slice(&[b'I', b'I', 42, 0]);
    out[4..8].copy_from_slice(&8u32.to_le_bytes());
    out[8..10].copy_from_slice(&(sorted.len() as u16).to_le_bytes());
    let mut extra = Vec::new();
    for (i, (tag, ty, count, data)) in sorted.iter().enumerate() {
        let p = 10 + i * 12;
        out[p..p + 2].copy_from_slice(&tag.to_le_bytes());
        out[p + 2..p + 4].copy_from_slice(&ty.to_le_bytes());
        out[p + 4..p + 8].copy_from_slice(&count.to_le_bytes());
        if data.len() <= 4 {
            out[p + 8..p + 8 + data.len()].copy_from_slice(data);
        } else {
            let off = (ifd_end + extra.len()) as u32;
            out[p + 8..p + 12].copy_from_slice(&off.to_le_bytes());
            extra.extend_from_slice(data);
        }
    }
    out.extend_from_slice(&extra);
    out
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    used: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
        }
    }
    fn write_bit(&mut self, bit: u32) {
        self.cur = (self.cur << 1) | ((bit & 1) as u8);
        self.used += 1;
        if self.used == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.used = 0;
        }
    }
    fn write_bits(&mut self, val: u32, n: u32) {
        for shift in (0..n).rev() {
            self.write_bit((val >> shift) & 1);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.bytes.push(self.cur << (8 - self.used));
        }
        self.bytes
    }
}

fn zigzag_encode(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn med_predict(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a + b - c
    }
}

const J_TABLE: [u8; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

fn crx_pk(k: u32, u: u32) -> u32 {
    let mut nk = k - u32::from(u < ((1u32 << k) >> 1));
    let q = u >> k;
    if q > 2 {
        nk += 1;
        if q > 5 {
            nk += 1;
        }
    }
    nk.min(15)
}

fn write_gr(w: &mut BitWriter, u: u32, k: u32, esc: u32, esc_bits: u32) {
    let q = u >> k;
    if q >= esc {
        for _ in 0..esc {
            w.write_bit(0);
        }
        w.write_bit(1);
        w.write_bits(u, esc_bits);
    } else {
        for _ in 0..q {
            w.write_bit(0);
        }
        w.write_bit(1);
        if k > 0 {
            w.write_bits(u & ((1u32 << k) - 1), k);
        }
    }
}

fn write_run(w: &mut BitWriter, run: usize, x: usize, pw: usize, sp: &mut usize) {
    if run == 0 {
        w.write_bit(0);
        return;
    }
    w.write_bit(1);
    let mut sent = 1usize;
    while x + sent < pw {
        let step = 1usize << J_TABLE[*sp];
        if run - sent >= step {
            w.write_bit(1);
            sent += step;
            if x + sent <= pw && *sp < 31 {
                *sp += 1;
            }
            if x + sent >= pw {
                break;
            }
        } else if x + run == pw {
            w.write_bit(1);
            break;
        } else {
            w.write_bit(0);
            let jb = u32::from(J_TABLE[*sp]);
            if jb > 0 {
                w.write_bits((run - sent) as u32, jb);
            }
            if *sp > 0 {
                *sp -= 1;
            }
            break;
        }
    }
}

fn encode_crx_ll_bits(
    coeffs: &[i32],
    bw: usize,
    bh: usize,
    init: i32,
    use_rle: bool,
    esc: u32,
    esc_bits: u32,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    let (mut k, mut u, mut sp) = (0u32, 0u32, 0usize);
    for y in 0..bh {
        let r1 = &coeffs[y * bw..(y + 1) * bw];
        let r0 = (y > 0).then(|| &coeffs[(y - 1) * bw..y * bw]);
        let mut x = 0usize;
        let mut eir = false;
        while x < bw {
            let (l, t, nw, ne) = if x == 0 {
                let t0 = r0.map_or(init, |r| r[0]);
                let ne0 = r0.filter(|_| bw > 1).map_or(t0, |r| r[1]);
                (t0, t0, t0, ne0)
            } else {
                let l = r1[x - 1];
                match r0 {
                    Some(r) => {
                        let (t, nw) = (r[x], r[x - 1]);
                        let ne = if x + 1 < bw { r[x + 1] } else { t };
                        let td = (t - nw).unsigned_abs();
                        k = crx_pk(k, (u + 2 * td) >> 1);
                        (l, t, nw, ne)
                    }
                    None => {
                        k = crx_pk(k, u);
                        (l, init, init, init)
                    }
                }
            };
            let mut run = 0usize;
            if use_rle && l == t && t == ne && x + 1 < bw {
                while x + run < bw && r1[x + run] == l {
                    run += 1;
                }
                write_run(&mut w, run, x, bw, &mut sp);
            }
            let pr = if run > 0 {
                x += run;
                if x >= bw {
                    eir = true;
                    break;
                }
                r0.map_or(init, |r| r[x])
            } else {
                med_predict(l, t, nw)
            };
            u = zigzag_encode(r1[x] - pr);
            write_gr(&mut w, u, k, esc, esc_bits);
            x += 1;
        }
        if !eir {
            k = crx_pk(k, u);
        }
    }
    w.finish()
}

fn encode_crx_hp_bits(coeffs: &[i32], bw: usize, bh: usize) -> Vec<u8> {
    let mut w = BitWriter::new();
    let (mut k, mut sp) = (0u32, 0usize);
    let mut kt = vec![0u8; bw];
    let mut kt1 = vec![0u8; bw];
    for y in 0..bh {
        let r1 = &coeffs[y * bw..(y + 1) * bw];
        let r0 = (y > 0).then(|| &coeffs[(y - 1) * bw..y * bw]);
        kt1.fill(0);
        let mut x = 0usize;
        while x < bw {
            let (l, t, ne) = if x == 0 {
                let t0 = r0.map_or(0, |r| r[0]);
                let ne0 = r0.filter(|_| bw > 1).map_or(t0, |r| r[1]);
                (t0, t0, ne0)
            } else {
                let l = r1[x - 1];
                match r0 {
                    Some(r) => (l, r[x], if x + 1 < bw { r[x + 1] } else { r[x] }),
                    None => (l, 0, 0),
                }
            };
            let in_rle = l == 0 && t == 0 && ne == 0 && x + 1 < bw;
            if in_rle {
                let mut run = 0usize;
                while x + run < bw && r1[x + run] == 0 {
                    run += 1;
                }
                write_run(&mut w, run, x, bw, &mut sp);
                x += run;
                if x >= bw {
                    break;
                }
            }
            let ur = zigzag_encode(r1[x]) - u32::from(in_rle);
            write_gr(&mut w, ur, k, 41, 21);
            k = crx_pk(k, ur);
            if y > 0 && x + 1 < bw && u32::from(kt[x + 1]) >= k + 2 {
                k += 1;
            }
            kt1[x] = k as u8;
            x += 1;
        }
        std::mem::swap(&mut kt, &mut kt1);
    }
    w.finish()
}

fn push_band_hdr(
    hdr: &mut Vec<u8>,
    is_v2: bool,
    band_idx: u8,
    size: u32,
    pad: u16,
    q_param_or_base: u32,
    q_mult: u32,
) {
    if is_v2 {
        hdr.extend_from_slice(&0xFF13u16.to_be_bytes());
        hdr.extend_from_slice(&16u16.to_be_bytes());
        hdr.extend_from_slice(&size.to_be_bytes());
        hdr.extend_from_slice(&((u32::from(band_idx) << 28) | q_mult).to_be_bytes());
        hdr.extend_from_slice(&q_param_or_base.to_be_bytes());
        hdr.extend_from_slice(&pad.to_be_bytes());
        hdr.extend_from_slice(&0u16.to_be_bytes());
    } else {
        hdr.extend_from_slice(&0xFF03u16.to_be_bytes());
        hdr.extend_from_slice(&8u16.to_be_bytes());
        hdr.extend_from_slice(&size.to_be_bytes());
        hdr.push((band_idx << 4) | (((q_param_or_base >> 5) & 0x0F) as u8));
        hdr.push(((q_param_or_base & 0x1F) << 3) as u8);
        hdr.extend_from_slice(&pad.to_be_bytes());
    }
}

/// Forward 1D reversible LeGall 5/3 integer wavelet (exact inverse of `idwt_53_1d`).
fn fdwt_53_1d(src: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let n = src.len();
    if n == 1 {
        return (vec![src[0]], Vec::new());
    }
    let n_lo = n.div_ceil(2);
    let n_hi = n / 2;
    let mut hi = vec![0i32; n_hi];
    for (i, h) in hi.iter_mut().enumerate() {
        let e_left = src[2 * i];
        let e_right = if 2 * i + 2 < n {
            src[2 * i + 2]
        } else {
            e_left
        };
        *h = src[2 * i + 1] - ((e_left + e_right) >> 1);
    }
    let mut lo = vec![0i32; n_lo];
    for (i, l) in lo.iter_mut().enumerate() {
        let d_left = if i == 0 { hi[0] } else { hi[i - 1] };
        let d_right = if i < n_hi { hi[i] } else { hi[n_hi - 1] };
        *l = src[2 * i] + ((d_left + d_right + 2) >> 2);
    }
    (lo, hi)
}

/// Forward 2D LeGall 5/3 (vertical-then-horizontal, exact inverse of CRX's horiz-then-vert IDWT).
fn fdwt_53_2d(src: &[i32], w: usize, h: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let lw = w.div_ceil(2);
    let hw = w / 2;
    let lh = h.div_ceil(2);
    let hh = h / 2;
    let mut lo_rows = vec![0i32; w * lh];
    let mut hi_rows = vec![0i32; w * hh];
    for x in 0..w {
        let col: Vec<i32> = (0..h).map(|y| src[y * w + x]).collect();
        let (lo, hi) = fdwt_53_1d(&col);
        for (y, &v) in lo.iter().enumerate() {
            lo_rows[y * w + x] = v;
        }
        for (y, &v) in hi.iter().enumerate() {
            hi_rows[y * w + x] = v;
        }
    }
    let mut ll = vec![0i32; lw * lh];
    let mut hl_b = vec![0i32; hw * lh];
    let mut lh_b = vec![0i32; lw * hh];
    let mut hh_b = vec![0i32; hw * hh];
    for y in 0..lh {
        let (lo, hi) = fdwt_53_1d(&lo_rows[y * w..(y + 1) * w]);
        ll[y * lw..(y + 1) * lw].copy_from_slice(&lo);
        hl_b[y * hw..(y + 1) * hw].copy_from_slice(&hi);
    }
    for y in 0..hh {
        let (lo, hi) = fdwt_53_1d(&hi_rows[y * w..(y + 1) * w]);
        lh_b[y * lw..(y + 1) * lw].copy_from_slice(&lo);
        hh_b[y * hw..(y + 1) * hw].copy_from_slice(&hi);
    }
    (ll, hl_b, lh_b, hh_b)
}

fn encode_plane(
    plane: &[i32],
    (pw, ph): (usize, usize),
    o: &Cr3Opts,
    plane_idx: u8,
) -> (Vec<u8>, Vec<u8>) {
    let is_v2 = o.cmp1_version == 0x0200;
    let init = 1i32 << (o.bps - 1);
    let mut cur = plane.to_vec();
    let (mut cw, mut ch) = (pw, ph);
    let mut details = Vec::new();
    for _ in 0..o.levels {
        let (ll, hl, lh, hh) = fdwt_53_2d(&cur, cw, ch);
        details.push((cw, ch, hl, lh, hh));
        cur = ll;
        cw = cw.div_ceil(2);
        ch = ch.div_ceil(2);
    }
    let mut band_hdrs = Vec::new();
    let mut data = Vec::new();
    let mut emit = |mut bits: Vec<u8>, bi: u8, q: u32| {
        let pad = (8 - (bits.len() % 8)) % 8;
        bits.resize(bits.len() + pad, 0);
        push_band_hdr(
            &mut band_hdrs,
            is_v2,
            bi,
            bits.len() as u32,
            pad as u16,
            q,
            0,
        );
        data.extend_from_slice(&bits);
    };
    let ll_q = if is_v2 {
        1
    } else if o.quant_value == 0 {
        4 // q_param=4 -> q_step=1 (lossless)
    } else {
        u32::from(o.quant_value)
    };
    let hp_q = if is_v2 { 1 } else { 4 };
    emit(
        encode_crx_ll_bits(&cur, cw, ch, init, true, 41, 21),
        0,
        ll_q,
    );
    let mut band_idx = 1u8;
    for (ow, oh, hl, lh, hh) in details.into_iter().rev() {
        let (lw, hw, lhv, hhv) = (ow.div_ceil(2), ow / 2, oh.div_ceil(2), oh / 2);
        emit(encode_crx_hp_bits(&hl, hw, lhv), band_idx, hp_q);
        emit(encode_crx_hp_bits(&lh, lw, hhv), band_idx + 1, hp_q);
        emit(encode_crx_hp_bits(&hh, hw, hhv), band_idx + 2, hp_q);
        band_idx += 3;
    }
    let mut hdr = Vec::with_capacity(12 + band_hdrs.len());
    hdr.extend_from_slice(&(if is_v2 { 0xFF12u16 } else { 0xFF02u16 }).to_be_bytes());
    hdr.extend_from_slice(&8u16.to_be_bytes());
    hdr.extend_from_slice(&(data.len() as u32).to_be_bytes());
    hdr.extend_from_slice(&[(plane_idx << 4) | 0x08, 0, 0, 0]);
    hdr.extend_from_slice(&band_hdrs);
    (hdr, data)
}

#[derive(Clone)]
struct Cr3Opts {
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    bps: u8,
    n_planes: u8,
    cfa_layout: u8,
    enc_type: u8,
    levels: u8,
    cmp1_version: u16,
    craw_header_len: usize,
    mdat_hdr_size: u16,
    use_co64: bool,
    ctbo_only: bool,
    mdat_mode: u8, // 0 = standard, 1 = largesize, 2 = size-0 to EOF
    compat_brand_only: bool,
    prvw_pad_bytes: usize,
    quant_value: u8,
    include_decoy_tracks: bool,
    cmt_boxes: Vec<Vec<u8>>,
    extra_top_boxes: Vec<Vec<u8>>,
    sample_override: Option<Vec<u8>>,
}

impl Default for Cr3Opts {
    fn default() -> Self {
        Self {
            width: 16,
            height: 16,
            tile_w: 16,
            tile_h: 16,
            bps: 14,
            n_planes: 4,
            cfa_layout: 0,
            enc_type: 0,
            levels: 2,
            cmp1_version: 0x0100,
            craw_header_len: 82,
            mdat_hdr_size: 0,
            use_co64: false,
            ctbo_only: false,
            mdat_mode: 0,
            compat_brand_only: false,
            prvw_pad_bytes: 0,
            quant_value: 0,
            include_decoy_tracks: false,
            cmt_boxes: Vec::new(),
            extra_top_boxes: Vec::new(),
            sample_override: None,
        }
    }
}

fn crx_hdr_table_len(o: &Cr3Opts) -> u32 {
    let is_v2 = o.cmp1_version == 0x0200;
    let cols = o.width.div_ceil(o.tile_w.max(1));
    let rows = o.height.div_ceil(o.tile_h.max(1));
    let th = if is_v2 { 20u32 } else { 12 };
    let bh = if is_v2 { 20u32 } else { 12 };
    let nb = 1 + 3 * u32::from(o.levels);
    cols * rows * (th + u32::from(o.n_planes) * (12 + nb * bh)) + u32::from(o.mdat_hdr_size)
}

fn encode_crx_payload(samples: &[u16], o: &Cr3Opts) -> Vec<u8> {
    let is_v2 = o.cmp1_version == 0x0200;
    let mut hdrs = Vec::new();
    let mut data = Vec::new();
    let cols = o.width.div_ceil(o.tile_w);
    let rows = o.height.div_ceil(o.tile_h);
    let mut tile_idx = 0u16;
    for ty in 0..rows {
        for tx in 0..cols {
            let x0 = (tx * o.tile_w) as usize;
            let y0 = (ty * o.tile_h) as usize;
            let tw = (o.width as usize - x0).min(o.tile_w as usize);
            let th = (o.height as usize - y0).min(o.tile_h as usize);
            let mut p_hdrs = Vec::new();
            let mut t_data = Vec::new();
            if o.n_planes == 1 {
                let mut p = Vec::with_capacity(tw * th);
                for y in 0..th {
                    for x in 0..tw {
                        p.push(i32::from(samples[(y0 + y) * o.width as usize + x0 + x]));
                    }
                }
                let (ph, pd) = encode_plane(&p, (tw, th), o, 0);
                p_hdrs.extend_from_slice(&ph);
                t_data.extend_from_slice(&pd);
            } else {
                let (pw, ph) = (tw / 2, th / 2);
                let mut planes = vec![vec![0i32; pw * ph]; 4];
                for py in 0..ph {
                    for px in 0..pw {
                        let r0 = (y0 + 2 * py) * o.width as usize + x0 + 2 * px;
                        let r1 = r0 + o.width as usize;
                        let i = py * pw + px;
                        planes[0][i] = i32::from(samples[r0]);
                        planes[1][i] = i32::from(samples[r0 + 1]);
                        planes[2][i] = i32::from(samples[r1]);
                        planes[3][i] = i32::from(samples[r1 + 1]);
                    }
                }
                for (c, p) in planes.iter().enumerate() {
                    let (ph_b, pd) = encode_plane(p, (pw, ph), o, c as u8);
                    p_hdrs.extend_from_slice(&ph_b);
                    t_data.extend_from_slice(&pd);
                }
            }
            hdrs.extend_from_slice(&(if is_v2 { 0xFF11u16 } else { 0xFF01u16 }).to_be_bytes());
            hdrs.extend_from_slice(&(if is_v2 { 16u16 } else { 8u16 }).to_be_bytes());
            hdrs.extend_from_slice(&(t_data.len() as u32).to_be_bytes());
            hdrs.extend_from_slice(&tile_idx.to_be_bytes());
            hdrs.extend_from_slice(&0u16.to_be_bytes());
            if is_v2 {
                hdrs.extend_from_slice(&[0u8; 8]); // qp_size=0, qp_pad=0, reserved=0
            }
            hdrs.extend_from_slice(&p_hdrs);
            data.extend_from_slice(&t_data);
            tile_idx += 1;
        }
    }
    hdrs.resize(hdrs.len() + o.mdat_hdr_size as usize, 0);
    hdrs.extend_from_slice(&data);
    hdrs
}

fn build_cmp1(o: &Cr3Opts) -> Vec<u8> {
    let marker = if o.cmp1_version == 0x0200 {
        0xFF10u16
    } else {
        0xFF00u16
    };
    let mut b = Vec::with_capacity(52);
    b.extend_from_slice(&marker.to_be_bytes());
    b.extend_from_slice(&48u16.to_be_bytes());
    b.extend_from_slice(&o.cmp1_version.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes());
    b.extend_from_slice(&o.width.to_be_bytes());
    b.extend_from_slice(&o.height.to_be_bytes());
    b.extend_from_slice(&o.tile_w.to_be_bytes());
    b.extend_from_slice(&o.tile_h.to_be_bytes());
    b.push(o.bps);
    b.push((o.n_planes << 4) | (o.cfa_layout & 0x0F));
    b.push((o.enc_type << 4) | (o.levels & 0x0F));
    b.push(0x00); // independent non-overlapping synthetic tiles
    b.extend_from_slice(&crx_hdr_table_len(o).to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    for _ in 0..4 {
        b.extend_from_slice(&[1, 1, 0, 0]);
    }
    bmff_box(b"CMP1", &b)
}

fn build_craw_entry(w: u32, h: u32, hdr_len: usize, child: &[u8]) -> Vec<u8> {
    let mut b = vec![0u8; hdr_len];
    b[24..26].copy_from_slice(&(w as u16).to_be_bytes());
    b[26..28].copy_from_slice(&(h as u16).to_be_bytes());
    b.extend_from_slice(child);
    bmff_box(b"CRAW", &b)
}

fn build_trak(
    track_id: u32,
    sample_entry: &[u8],
    offset: Option<u64>,
    size: Option<u32>,
    use_co64: bool,
) -> Vec<u8> {
    let mut tkhd_b = vec![0u8; 20];
    tkhd_b[8..12].copy_from_slice(&track_id.to_be_bytes());
    let tkhd = full_box(b"tkhd", 0, 1, &tkhd_b);

    let mut stsd_b = 1u32.to_be_bytes().to_vec();
    stsd_b.extend_from_slice(sample_entry);
    let mut stbl_b = full_box(b"stsd", 0, 0, &stsd_b);
    if let Some(sz) = size {
        let mut stsz_b = Vec::new();
        stsz_b.extend_from_slice(&0u32.to_be_bytes());
        stsz_b.extend_from_slice(&1u32.to_be_bytes());
        stsz_b.extend_from_slice(&sz.to_be_bytes());
        stbl_b.extend_from_slice(&full_box(b"stsz", 0, 0, &stsz_b));
    }
    if let Some(off) = offset {
        if use_co64 {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&off.to_be_bytes());
            stbl_b.extend_from_slice(&full_box(b"co64", 0, 0, &b));
        } else {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&(off as u32).to_be_bytes());
            stbl_b.extend_from_slice(&full_box(b"stco", 0, 0, &b));
        }
    }
    let stbl = bmff_box(b"stbl", &stbl_b);
    let minf = bmff_box(b"minf", &stbl);
    let mdia = bmff_box(b"mdia", &minf);
    let mut trak_b = tkhd;
    trak_b.extend_from_slice(&mdia);
    bmff_box(b"trak", &trak_b)
}

fn build_cr3(samples: &[u16], o: &Cr3Opts) -> Vec<u8> {
    let payload = o
        .sample_override
        .clone()
        .unwrap_or_else(|| encode_crx_payload(samples, o));
    let ftyp = if o.compat_brand_only {
        bmff_box(b"ftyp", b"isom\x00\x00\x00\x00isomcrx ")
    } else {
        bmff_box(b"ftyp", b"crx \x00\x00\x00\x10crx isom")
    };

    let assemble = |sample_off: u64| {
        let mut uuid_b = CANON_MOOV_UUID.to_vec();
        let mut ctbo_b = 1u32.to_be_bytes().to_vec();
        ctbo_b.extend_from_slice(&3u32.to_be_bytes()); // track_id 3
        ctbo_b.extend_from_slice(&sample_off.to_be_bytes());
        ctbo_b.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        uuid_b.extend_from_slice(&bmff_box(b"CTBO", &ctbo_b));
        uuid_b.extend_from_slice(&bmff_box(b"THMB", &[0xFF, 0xD8, 0xFF, 0xD9]));
        for cmt in &o.cmt_boxes {
            uuid_b.extend_from_slice(cmt);
        }
        let mut moov_b = bmff_box(b"uuid", &uuid_b);
        if o.include_decoy_tracks {
            // JPEG preview, HEVC preview, CTMD, lossy enc_type=3, smaller lossless proxy.
            let jpg = build_craw_entry(64, 64, 94, &bmff_box(b"JPEG", &[]));
            moov_b.extend_from_slice(&build_trak(1, &jpg, Some(sample_off), Some(4), false));
            let hevc = bmff_box(b"hvc1", &[0u8; 16]);
            moov_b.extend_from_slice(&build_trak(2, &hevc, Some(sample_off), Some(4), false));
            let ctmd = bmff_box(b"CTMD", &[0u8; 8]);
            moov_b.extend_from_slice(&build_trak(4, &ctmd, Some(sample_off), Some(4), false));
            let mut lossy = o.clone();
            lossy.enc_type = 3;
            let lossy_se = build_craw_entry(o.width, o.height, 94, &build_cmp1(&lossy));
            moov_b.extend_from_slice(&build_trak(5, &lossy_se, Some(sample_off), Some(4), false));
            let mut small = o.clone();
            small.width = 4;
            small.height = 4;
            small.tile_w = 4;
            small.tile_h = 4;
            let small_se = build_craw_entry(4, 4, 94, &build_cmp1(&small));
            moov_b.extend_from_slice(&build_trak(6, &small_se, Some(sample_off), Some(4), false));
        }
        let raw_se = build_craw_entry(o.width, o.height, o.craw_header_len, &build_cmp1(o));
        let (off, sz) = if o.ctbo_only {
            (None, None)
        } else {
            (Some(sample_off), Some(payload.len() as u32))
        };
        moov_b.extend_from_slice(&build_trak(3, &raw_se, off, sz, o.use_co64));

        let mut out = ftyp.clone();
        out.extend_from_slice(&bmff_box(b"moov", &moov_b));
        for extra in &o.extra_top_boxes {
            out.extend_from_slice(extra);
        }
        if o.prvw_pad_bytes > 0 {
            out.extend_from_slice(&bmff_box(b"uuid", &vec![0x55; o.prvw_pad_bytes]));
        }
        let mdat_hdr_len = if o.mdat_mode == 1 { 16 } else { 8 };
        let actual_off = (out.len() + mdat_hdr_len) as u64;
        match o.mdat_mode {
            1 => {
                out.extend_from_slice(&1u32.to_be_bytes());
                out.extend_from_slice(b"mdat");
                out.extend_from_slice(&((16 + payload.len()) as u64).to_be_bytes());
            }
            2 => {
                out.extend_from_slice(&0u32.to_be_bytes());
                out.extend_from_slice(b"mdat");
            }
            _ => {
                out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
                out.extend_from_slice(b"mdat");
            }
        }
        out.extend_from_slice(&payload);
        (out, actual_off)
    };

    let (_, off) = assemble(0);
    let (bytes, off2) = assemble(off);
    assert_eq!(off, off2);
    bytes
}

fn make_pattern(w: u32, h: u32, bps: u8) -> Vec<u16> {
    let max_v = ((1u32 << bps) - 1) as u16;
    let mut s = 0x1234_5678u32;
    let mut out = Vec::with_capacity((w * h) as usize);
    for i in 0..(w * h) as usize {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let v = if i == 0 {
            0
        } else if i == 1 {
            max_v // forces 24-bit Golomb-Rice escape on 16-bit
        } else {
            ((s >> 16) as u16) & max_v
        };
        out.push(v);
    }
    out
}

#[test]
fn cr3_lossless_roundtrip_matrix() {
    let budget = ResourceBudget::default();
    let cases = [
        // (w, h, tw, th, bps, n_planes, cfa, enc, levels, ver, craw_hdr)
        (2, 2, 2, 2, 8, 4, 0, 0, 0, 0x0100, 78),
        (6, 6, 6, 6, 12, 4, 1, 0, 1, 0x0100, 82),
        (10, 14, 10, 14, 14, 4, 2, 0, 2, 0x0200, 82),
        (18, 22, 18, 22, 16, 4, 3, 0, 3, 0x0100, 94),
        (22, 18, 8, 8, 14, 4, 0, 0, 3, 0x0200, 82), // multi-tile + partial edge tiles
        (16, 12, 8, 6, 16, 4, 1, 0, 2, 0x0100, 78),
        (7, 5, 4, 3, 12, 1, 0, 0, 3, 0x0100, 94), // odd 1-plane multi-tile
    ];
    let cfas = [
        CfaPattern::Rggb,
        CfaPattern::Grbg,
        CfaPattern::Gbrg,
        CfaPattern::Bggr,
    ];
    for (w, h, tw, th, bps, n_planes, cfa, enc, levels, ver, craw_hdr) in cases {
        let samples = make_pattern(w, h, bps);
        let opts = Cr3Opts {
            width: w,
            height: h,
            tile_w: tw,
            tile_h: th,
            bps,
            n_planes,
            cfa_layout: cfa,
            enc_type: enc,
            levels,
            cmp1_version: ver,
            craw_header_len: craw_hdr,
            ..Cr3Opts::default()
        };
        let bytes = build_cr3(&samples, &opts);
        assert_eq!(sniff_camera_raw(&bytes), Some(CameraRawFormat::Cr3));
        let img = decode_camera_raw(&bytes, &budget).unwrap();
        assert_eq!(img.metadata.format, CameraRawFormat::Cr3);
        assert_eq!((img.mosaic.width(), img.mosaic.height()), (w, h));
        assert_eq!(img.metadata.bit_depth.bits(), bps);
        assert_eq!(img.mosaic.pattern().unwrap(), cfas[cfa as usize]);
        assert_eq!(
            img.mosaic.samples, samples,
            "case {w}x{h} L{levels} enc{enc}"
        );
    }

    // Container variants: co64, CTBO-only, largesize mdat, size-0 mdat, compat brand, mdat_hdr_size, decoy tracks.
    let samples = make_pattern(16, 16, 14);
    for (use_co64, ctbo_only, mdat_mode, compat, hdr, decoys) in [
        (true, false, 1, false, 12, true),
        (false, true, 2, true, 0, true),
        (false, false, 0, false, 4, false),
    ] {
        let bytes = build_cr3(
            &samples,
            &Cr3Opts {
                use_co64,
                ctbo_only,
                mdat_mode,
                compat_brand_only: compat,
                mdat_hdr_size: hdr,
                include_decoy_tracks: decoys,
                ..Cr3Opts::default()
            },
        );
        let exact_budget = ResourceBudget {
            max_bytes_read: bytes.len() as u64,
            ..ResourceBudget::default()
        };
        let img = decode_camera_raw_source(&SliceSource::new(&bytes), &exact_budget).unwrap();
        assert_eq!(img.mosaic.samples, samples);
    }
}

#[test]
fn cr3_cmt_metadata_sensor_crop_seek_preflight_and_roi() {
    let budget = ResourceBudget::default();
    let (w, h) = (32u32, 32u32);
    let samples = make_pattern(w, h, 14);

    // CMT1: Make, Model, Orientation=6, BlackLevel=512, WhiteLevel=15000, AsShotNeutral, ColorMatrix1.
    let mut asn = Vec::new();
    for n in [5000u32, 10_000, 6500] {
        asn.extend_from_slice(&n.to_le_bytes());
        asn.extend_from_slice(&10_000u32.to_le_bytes());
    }
    let mut cm1 = Vec::new();
    for n in [8500i32, -2500, -800, -3800, 11800, 2200, -600, 1600, 6200] {
        cm1.extend_from_slice(&n.to_le_bytes());
        cm1.extend_from_slice(&10_000i32.to_le_bytes());
    }
    let cmt1 = bmff_box(
        b"CMT1",
        &build_tiff_le(&[
            (271, 2, 6, b"Canon\0".to_vec()),
            (272, 2, 13, b"Canon EOS R5\0".to_vec()),
            (274, 3, 1, 6u16.to_le_bytes().to_vec()),
            (50714, 4, 1, 512u32.to_le_bytes().to_vec()),
            (50717, 4, 1, 15_000u32.to_le_bytes().to_vec()),
            (50728, 5, 3, asn),
            (50721, 10, 9, cm1),
        ]),
    );
    let cmt2 = bmff_box(
        b"CMT2",
        &build_tiff_le(&[(33434, 3, 1, 1u16.to_le_bytes().to_vec())]),
    );
    // CMT3 SensorInfo tag 0x00E0: [size, w, h, _, _, left=1, top=1, right=30, bottom=30] -> 30x30 odd shift!
    let mut si = Vec::new();
    for v in [18u16, 32, 32, 0, 0, 1, 1, 30, 30] {
        si.extend_from_slice(&v.to_le_bytes());
    }
    let cmt3 = bmff_box(b"CMT3", &build_tiff_le(&[(0x00E0, 3, 9, si)]));
    let cmt4 = bmff_box(b"CMT4", &build_tiff_le(&[]));

    let bytes = build_cr3(
        &samples,
        &Cr3Opts {
            width: w,
            height: h,
            tile_w: 8,
            tile_h: 8,
            prvw_pad_bytes: 65_536,
            cmt_boxes: vec![cmt1, cmt2, cmt3, cmt4],
            ..Cr3Opts::default()
        },
    );

    // Preflight skips the 64 KiB PRVW uuid and the mdat payload.
    let pf_src = MeteredSource::new(SliceSource::new(&bytes));
    let pf = preflight_camera_raw_source(&pf_src, &budget).unwrap();
    assert_eq!(pf.format, CameraRawFormat::Cr3);
    assert_eq!((pf.width, pf.height), (30, 30));
    assert_eq!(pf.cfa_pattern, CfaPattern::Bggr); // RGGB shifted by (1, 1)
    assert_eq!(pf.make.as_deref(), Some("Canon"));
    assert_eq!(pf.model.as_deref(), Some("Canon EOS R5"));
    assert_eq!(pf.orientation, Some(6));
    assert_eq!(pf.black_level, Some([512.0; 4]));
    assert_eq!(pf.white_level, Some([15_000.0; 4]));
    assert!(pf.as_shot_neutral.is_some());
    assert!(pf.color_matrix_1.is_some());
    assert!(
        pf_src.meter().bytes_read() < 4096,
        "preflight read {} bytes",
        pf_src.meter().bytes_read()
    );

    // Prefix preflight: short prefix returns width=None; prefix past moov (before mdat)
    // still rejects dimension bombs; prefix past mdat header reports full dimensions.
    let pf_short = preflight_camera_raw_prefix(&bytes[..32], false, &budget).unwrap();
    assert_eq!(
        (pf_short.format, pf_short.width),
        (Some(CameraRawFormat::Cr3), None)
    );
    let pf_moov = preflight_camera_raw_prefix(&bytes[..4096], false, &budget).unwrap();
    assert_eq!(
        (pf_moov.format, pf_moov.width),
        (Some(CameraRawFormat::Cr3), None)
    );
    assert!(
        preflight_camera_raw_prefix(
            &bytes[..4096],
            false,
            &ResourceBudget {
                max_width: 16,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    let pf_pre = preflight_camera_raw_prefix(&bytes[..bytes.len() - 64], false, &budget).unwrap();
    assert_eq!((pf_pre.width, pf_pre.height), (Some(30), Some(30)));

    // Full decode matches cropped sensor region.
    let full_src = MeteredSource::new(SliceSource::new(&bytes));
    let full = decode_camera_raw_source(&full_src, &budget).unwrap();
    assert_eq!((full.mosaic.width(), full.mosaic.height()), (30, 30));
    for y in 0..30usize {
        for x in 0..30usize {
            assert_eq!(
                full.mosaic.samples[y * 30 + x],
                samples[(y + 1) * 32 + (x + 1)]
            );
        }
    }

    // Single-tile ROI reads strictly fewer bytes than full decode and matches exact sub-rect.
    for rect in [
        (0, 0, 4, 4),
        (5, 5, 10, 9), // odd cross-tile
        (24, 24, 6, 6),
    ] {
        let roi_src = MeteredSource::new(SliceSource::new(&bytes));
        let roi = decode_camera_raw_roi_source(&roi_src, rect, &budget).unwrap();
        assert_eq!((roi.width(), roi.height()), (rect.2, rect.3));
        assert_eq!(
            roi.pattern().unwrap(),
            shift_bayer_pattern(full.mosaic.pattern().unwrap(), rect.0, rect.1).unwrap()
        );
        for y in 0..rect.3 as usize {
            for x in 0..rect.2 as usize {
                assert_eq!(
                    roi.samples[y * rect.2 as usize + x],
                    full.mosaic.samples[(rect.1 as usize + y) * 30 + rect.0 as usize + x]
                );
            }
        }
        assert!(
            roi_src.meter().bytes_read() < full_src.meter().bytes_read(),
            "ROI {rect:?} read {} >= full {}",
            roi_src.meter().bytes_read(),
            full_src.meter().bytes_read()
        );
    }

    // Invalid ROIs rejected.
    for bad in [(0, 0, 0, 4), (29, 0, 2, 2), (u32::MAX, 0, 1, 1)] {
        assert!(decode_camera_raw_roi_source(&SliceSource::new(&bytes), bad, &budget).is_err());
    }
}

#[test]
fn cr3_codec_facade_and_opchain_tonemap_parity() {
    let budget = ResourceBudget::default();
    let samples = make_pattern(16, 16, 12);
    let bytes = build_cr3(
        &samples,
        &Cr3Opts {
            bps: 12,
            ..Cr3Opts::default()
        },
    );

    assert_eq!(sniff_container(&bytes), ContainerKind::Raw);
    assert_eq!(CodecFormat::from_extension("cr3"), Some(CodecFormat::Raw));
    let report = check_container_preflight(&bytes, &budget).unwrap();
    assert_eq!(report.container, ContainerKind::Raw);
    assert_eq!((report.width, report.height), (Some(16), Some(16)));

    let ctx = ImgContext::new(budget.clone()).unwrap();
    let via_ctx = ctx.decode_bytes(&bytes).unwrap();
    let (auto_fmt, via_auto) = decode_auto(&bytes, &budget).unwrap();
    assert_eq!(auto_fmt, CodecFormat::Raw);
    let via_facade = facade_decode_camera_raw(&bytes, &budget).unwrap();
    let via_desc = CodecFormat::Raw
        .as_descriptor()
        .decode(&bytes, &budget)
        .unwrap();
    assert_eq!(via_ctx.data, via_auto.data);
    assert_eq!(via_ctx.data, via_facade.data);
    assert_eq!(via_ctx.data, via_desc.data);

    let smart = DevelopParams {
        smart_raw: SmartRawOptions {
            highlight_recovery: HighlightRecoveryParams {
                mode: HighlightRecoveryMode::ColorRatio,
                ..HighlightRecoveryParams::default()
            },
            tone_map: Some(RawToneMap::Global(libimg::ToneMapParams {
                curve: ToneMapCurve::Filmic,
                exposure_ev: 0.5,
                white_point: 4.0,
                chroma_preserve: 0.7,
            })),
            ..SmartRawOptions::default()
        },
        ..DevelopParams::default()
    };
    let dev = develop_camera_raw(&bytes, &smart, &budget).unwrap();
    assert_eq!((dev.spec.width, dev.spec.height), (16, 16));

    // OpChain Op::ToneMap compiled pixel + span vs unfused parity.
    for curve in [
        ToneMapCurve::Reinhard,
        ToneMapCurve::Aces,
        ToneMapCurve::AgX,
        ToneMapCurve::Filmic,
    ] {
        let chain = OpChain::new()
            .push(Op::Exposure { ev: 1.0 })
            .push(Op::ToneMap {
                curve,
                exposure_ev: -0.25,
                white_point: 6.0,
                chroma_preserve: 0.6,
            });
        let compiled = chain.compile().unwrap();
        let input = [
            [0.0, 0.0, 0.0, 1.0],
            [0.2, 0.2, 0.2, 0.5],
            [2.5, 0.7, 0.1, 0.8],
            [0.1, 1.8, 3.2, 1.0],
        ];
        let mut span = input;
        compiled.eval_span_inplace(0, 0, &mut span);
        for (i, &px) in input.iter().enumerate() {
            let unfused = chain.eval_unfused_pixel(i as u32, 0, px).unwrap();
            let single = compiled.eval_pixel(i as u32, 0, px);
            assert_eq!(single.map(f32::to_bits), unfused.map(f32::to_bits));
            assert_eq!(span[i].map(f32::to_bits), unfused.map(f32::to_bits));
        }
    }
}

#[test]
fn cr3_malformed_and_unsupported_boundaries() {
    let budget = ResourceBudget::default();
    let samples = make_pattern(8, 8, 12);
    let base_opts = Cr3Opts {
        width: 8,
        height: 8,
        tile_w: 8,
        tile_h: 8,
        bps: 12,
        ..Cr3Opts::default()
    };

    // AVIF ftyp is not CR3.
    assert_eq!(
        sniff_camera_raw(b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avifmif1"),
        None
    );

    // Lossy-only enc_type = 3 and quantized subband rejected as UnsupportedFeature.
    let lossy = build_cr3(
        &samples,
        &Cr3Opts {
            enc_type: 3,
            ..base_opts.clone()
        },
    );
    assert!(matches!(
        decode_camera_raw(&lossy, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let quant = build_cr3(
        &samples,
        &Cr3Opts {
            quant_value: 40, // q_param >= 36 unsupported
            ..base_opts.clone()
        },
    );
    assert!(matches!(
        decode_camera_raw(&quant, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // JPEG-only and HEVC-only preview containers rejected as UnsupportedFeature.
    for se in [
        build_craw_entry(8, 8, 94, &bmff_box(b"JPEG", &[])),
        bmff_box(b"hvc1", &[0u8; 16]),
    ] {
        let mut f = bmff_box(b"ftyp", b"crx \x00\x00\x00\x10crx isom");
        let moov = bmff_box(b"moov", &build_trak(1, &se, Some(0), Some(0), false));
        f.extend_from_slice(&moov);
        f.extend_from_slice(&bmff_box(b"mdat", &[]));
        assert!(matches!(
            decode_camera_raw(&f, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // Cyclic iref (both dimg and thmb) in top-level meta box rejected.
    for fourcc in [b"dimg", b"thmb"] {
        let mut r1 = Vec::new();
        r1.extend_from_slice(&[0, 1, 0, 1, 0, 2]);
        let mut r2 = Vec::new();
        r2.extend_from_slice(&[0, 2, 0, 1, 0, 1]);
        let mut iref_b = bmff_box(fourcc, &r1);
        iref_b.extend_from_slice(&bmff_box(fourcc, &r2));
        let meta = full_box(b"meta", 0, 0, &full_box(b"iref", 0, 0, &iref_b));
        let bad = build_cr3(
            &samples,
            &Cr3Opts {
                extra_top_boxes: vec![meta],
                ..base_opts.clone()
            },
        );
        assert!(matches!(
            preflight_camera_raw_source(&SliceSource::new(&bad), &budget),
            Err(ImgError::CycleDetected { .. })
        ));
    }

    // Invalid CMP1 geometry: odd dims with n_planes=4, enc_type=1 with n_planes=1, tile_w > width.
    for bad_opts in [
        Cr3Opts {
            width: 7,
            height: 8,
            tile_w: 7,
            sample_override: Some(vec![0; 8]),
            ..base_opts.clone()
        },
        Cr3Opts {
            n_planes: 1,
            enc_type: 1,
            sample_override: Some(vec![0; 8]),
            ..base_opts.clone()
        },
        Cr3Opts {
            tile_w: 16,
            sample_override: Some(vec![0; 8]),
            ..base_opts.clone()
        },
    ] {
        let bad = build_cr3(&samples, &bad_opts);
        assert!(decode_camera_raw(&bad, &budget).is_err());
    }

    // Truncated CMP1, truncated CTBO, duplicate CTBO index, CTBO past EOF.
    {
        let mut f = bmff_box(b"ftyp", b"crx \x00\x00\x00\x10crx isom");
        let se = build_craw_entry(8, 8, 94, &bmff_box(b"CMP1", &[0u8; 10]));
        f.extend_from_slice(&bmff_box(
            b"moov",
            &build_trak(1, &se, Some(0), Some(0), false),
        ));
        assert!(decode_camera_raw(&f, &budget).is_err());
    }
    for ctbo_body in [
        vec![0, 0, 0, 1, 0, 0], // truncated
        {
            // duplicate index 3
            let mut b = 2u32.to_be_bytes().to_vec();
            for _ in 0..2 {
                b.extend_from_slice(&3u32.to_be_bytes());
                b.extend_from_slice(&0u64.to_be_bytes());
                b.extend_from_slice(&0u64.to_be_bytes());
            }
            b
        },
        {
            // past EOF
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&3u32.to_be_bytes());
            b.extend_from_slice(&1_000_000u64.to_be_bytes());
            b.extend_from_slice(&16u64.to_be_bytes());
            b
        },
    ] {
        let mut f = bmff_box(b"ftyp", b"crx \x00\x00\x00\x10crx isom");
        let mut ub = CANON_MOOV_UUID.to_vec();
        ub.extend_from_slice(&bmff_box(b"CTBO", &ctbo_body));
        let se = build_craw_entry(8, 8, 94, &build_cmp1(&base_opts));
        let mut mb = bmff_box(b"uuid", &ub);
        mb.extend_from_slice(&build_trak(3, &se, None, None, false));
        f.extend_from_slice(&bmff_box(b"moov", &mb));
        f.extend_from_slice(&bmff_box(b"mdat", &[0u8; 16]));
        assert!(decode_camera_raw(&f, &budget).is_err());
    }

    // Bad CMT1 (garbage), BigTIFF CMT4, invalid SensorInfo crop.
    for bad_cmt in [
        bmff_box(b"CMT1", b"NOPE"),
        bmff_box(
            b"CMT4",
            &[b'I', b'I', 43, 0, 8, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0],
        ),
        {
            let mut si = Vec::new();
            for v in [18u16, 8, 8, 0, 0, 5, 0, 4, 7] {
                si.extend_from_slice(&v.to_le_bytes());
            }
            bmff_box(b"CMT3", &build_tiff_le(&[(0x00E0, 3, 9, si)]))
        },
    ] {
        let bad = build_cr3(
            &samples,
            &Cr3Opts {
                cmt_boxes: vec![bad_cmt],
                ..base_opts.clone()
            },
        );
        assert!(decode_camera_raw(&bad, &budget).is_err());
    }

    // Payload corruptions: truncated, bad marker, wrong tile idx, trailing byte, out-of-range sample.
    let good_payload = encode_crx_payload(&samples, &base_opts);
    let mut bad_marker = good_payload.clone();
    bad_marker[1] = 0x99;
    let mut bad_tidx = good_payload.clone();
    bad_tidx[9] = 1;
    let mut trailing = good_payload.clone();
    trailing.push(0);
    let mut trunc_band = good_payload.clone();
    let old_tsz = u32::from_be_bytes([trunc_band[4], trunc_band[5], trunc_band[6], trunc_band[7]]);
    trunc_band.pop();
    trunc_band[4..8].copy_from_slice(&(old_tsz - 1).to_be_bytes());
    let mut oor_samples = samples.clone();
    oor_samples[0] = 5000; // exceeds 12-bit max 4095
    let oor_payload = encode_crx_payload(&oor_samples, &base_opts);

    for p in [
        good_payload[..4].to_vec(),
        good_payload[..good_payload.len() / 2].to_vec(),
        bad_marker,
        bad_tidx,
        trailing,
        trunc_band,
        oor_payload,
    ] {
        let bad = build_cr3(
            &samples,
            &Cr3Opts {
                sample_override: Some(p),
                ..base_opts.clone()
            },
        );
        assert!(decode_camera_raw(&bad, &budget).is_err());
    }

    // Tight max_tile_count and max_live_bytes.
    let tiled = build_cr3(
        &samples,
        &Cr3Opts {
            tile_w: 4,
            tile_h: 4,
            ..base_opts
        },
    );
    assert!(
        decode_camera_raw(
            &tiled,
            &ResourceBudget {
                max_tile_count: 3,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert!(
        decode_camera_raw(
            &tiled,
            &ResourceBudget {
                max_live_bytes: 64,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
}

#[test]
fn cr3_wave2_hardening_tile_budget_cmt3_and_short_rice_band() {
    // 1. decode_region accounts for compressed plane_size + plane dst + wavelet scratch
    // under max_live_bytes.
    let opts = Cr3Opts {
        width: 16,
        height: 16,
        tile_w: 16,
        tile_h: 16,
        levels: 1,
        ..Cr3Opts::default()
    };
    let samples: Vec<u16> = (0..256).map(|i| ((i * 37) & 0x3fff) as u16).collect();
    let crx = encode_crx_payload(&samples, &opts);
    let plane_hdr_stride = 12 + 4 * 12;
    let max_plane_size = (0..4)
        .map(|pi| {
            let p = 12 + pi * plane_hdr_stride + 4;
            u64::from(u32::from_be_bytes([
                crx[p],
                crx[p + 1],
                crx[p + 2],
                crx[p + 3],
            ]))
        })
        .max()
        .unwrap();
    assert!(max_plane_size > 0);
    let bytes = build_cr3(&samples, &opts);
    let (pw, ph) = (8u64, 8u64);
    let out_plus_scratch = 16 * 16 * 2 + pw * ph * 2 + (pw + 4) * (ph + 4) * 8;
    let err = decode_camera_raw(
        &bytes,
        &ResourceBudget {
            max_live_bytes: out_plus_scratch,
            ..ResourceBudget::default()
        },
    )
    .expect_err("must reject when max_live_bytes omits descriptors/jobs and plane_size");
    assert!(
        matches!(err, ImgError::BudgetExceeded { .. }),
        "got {err:?}"
    );
    // Descriptor/job metadata (`meta_live`) is charged alongside `out_plus_scratch + max_plane_size`.
    let exact_live = |raw: &[u8]| -> (u64, Vec<u16>) {
        let mut lim = out_plus_scratch;
        for _ in 0..4 {
            match decode_camera_raw(
                raw,
                &ResourceBudget {
                    max_live_bytes: lim,
                    ..ResourceBudget::default()
                },
            ) {
                Ok(img) => return (lim, img.mosaic.samples),
                Err(ImgError::BudgetExceeded {
                    kind: libimg::BudgetKind::LiveBytes,
                    observed,
                    ..
                }) if observed > lim => lim = observed,
                Err(other) => panic!("unexpected error at max_live_bytes={lim}: {other:?}"),
            }
        }
        panic!("did not converge to exact CR3 max_live_bytes");
    };
    let (need, decoded) = exact_live(&bytes);
    assert_eq!(decoded, samples);
    assert!(
        need > out_plus_scratch + max_plane_size,
        "expected descriptor/job overhead above {}, got {need}",
        out_plus_scratch + max_plane_size
    );
    assert!(
        decode_camera_raw(
            &bytes,
            &ResourceBudget {
                max_live_bytes: need - 1,
                ..ResourceBudget::default()
            },
        )
        .is_err()
    );
    let zero_samples = vec![0u16; 256];
    let zero_crx = encode_crx_payload(&zero_samples, &opts);
    let zero_max_plane = (0..4)
        .map(|pi| {
            let p = 12 + pi * plane_hdr_stride + 4;
            u64::from(u32::from_be_bytes([
                zero_crx[p],
                zero_crx[p + 1],
                zero_crx[p + 2],
                zero_crx[p + 3],
            ]))
        })
        .max()
        .unwrap();
    assert!(max_plane_size > zero_max_plane);
    let (need_zero, decoded_zero) = exact_live(&build_cr3(&zero_samples, &opts));
    assert_eq!(decoded_zero, zero_samples);
    assert_eq!(need - need_zero, max_plane_size - zero_max_plane);

    // 2. CMT3 (Canon MakerNote namespace) must not populate TIFF Make/Model/Orientation tags.
    let cmt3_collide = bmff_box(
        b"CMT3",
        &build_tiff_le(&[
            (0x010F, 2, 10, b"FakeMaker\0".to_vec()),
            (0x0110, 2, 10, b"FakeModel\0".to_vec()),
            (0x0112, 3, 1, 6u16.to_le_bytes().to_vec()),
        ]),
    );
    let bytes_cmt3 = build_cr3(
        &samples,
        &Cr3Opts {
            cmt_boxes: vec![cmt3_collide],
            ..opts
        },
    );
    let dec_cmt3 = decode_camera_raw(&bytes_cmt3, &ResourceBudget::default()).unwrap();
    assert_eq!(dec_cmt3.metadata.make, None);
    assert_eq!(dec_cmt3.metadata.model, None);
    assert_eq!(dec_cmt3.metadata.orientation, None);

    // 3. Truncated 1-byte CRX subband for 8x8 fails cleanly with MalformedContainer.
    let mut tile = Vec::new();
    tile.extend_from_slice(&0xFF01u16.to_be_bytes());
    tile.extend_from_slice(&8u16.to_be_bytes());
    tile.extend_from_slice(&1u32.to_be_bytes());
    tile.extend_from_slice(&[0, 0, 0, 0]);
    tile.extend_from_slice(&0xFF02u16.to_be_bytes());
    tile.extend_from_slice(&8u16.to_be_bytes());
    tile.extend_from_slice(&1u32.to_be_bytes());
    tile.extend_from_slice(&[0x08, 0, 0, 0]);
    push_band_hdr(&mut tile, false, 0, 1, 0, 4, 0);
    tile.push(0xFF);
    let short_cr3 = build_cr3(
        &[0u16; 64],
        &Cr3Opts {
            width: 8,
            height: 8,
            tile_w: 8,
            tile_h: 8,
            n_planes: 1,
            enc_type: 0,
            levels: 0,
            sample_override: Some(tile),
            ..Cr3Opts::default()
        },
    );
    let short_err = decode_camera_raw(&short_cr3, &ResourceBudget::default())
        .expect_err("1-byte subband for 64 samples must fail");
    assert!(
        matches!(short_err, ImgError::MalformedContainer { .. }),
        "got {short_err:?}"
    );
}

#[test]
fn m19_cr3_dual_pixel_roi_parallel_and_to_dng() {
    use libimg_raw::{
        DngWriteOptions, RawBandTask, cr3_to_dng, cr3_to_dng_with_options,
        decode_camera_raw_source_with_bands, decode_cr3_frame_source, decode_dng,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let budget = ResourceBudget::default();
    let calls = AtomicUsize::new(0);
    let scoped_exec = |bands: &mut [&mut [u16]], task: &RawBandTask<'_>| {
        calls.fetch_add(1, Ordering::Relaxed);
        std::thread::scope(|s| {
            let handles: Vec<_> = bands
                .iter_mut()
                .enumerate()
                .map(|(i, b)| s.spawn(move || task(i, b)))
                .collect();
            for h in handles {
                h.join().expect("band worker panicked")?;
            }
            Ok(())
        })
    };

    // 1. Multi-tile CR3 (4x1 tiles of 32x32 = 128x32) in both CRX v1 (0x0100) and v2 (0x0200):
    //    seekable ROI skips non-intersecting tiles, parallel band decode is bit-exact, and
    //    cr3_to_dng / cr3_to_dng_with_options round-trip losslessly.
    let (w, h) = (128u32, 32u32);
    let samples = make_pattern(w, h, 14);
    for (ver, levels) in [(0x0100u16, 0u8), (0x0100, 3), (0x0200, 0), (0x0200, 3)] {
        let cr3 = build_cr3(
            &samples,
            &Cr3Opts {
                width: w,
                height: h,
                tile_w: 32,
                tile_h: 32,
                bps: 14,
                n_planes: 4,
                levels,
                cmp1_version: ver,
                ..Cr3Opts::default()
            },
        );
        let full_src = MeteredSource::new(SliceSource::new(&cr3));
        let full = decode_camera_raw_source(&full_src, &budget).unwrap();
        assert_eq!(full.mosaic.samples, samples, "ver={ver:#x} levels={levels}");
        assert_eq!(full.metadata.frames, 1);

        // Odd-origin ROI strictly inside tile 0 reads substantially fewer bytes than full decode.
        let roi_src = MeteredSource::new(SliceSource::new(&cr3));
        let (rx, ry, rw, rh) = (3u32, 5u32, 17u32, 11u32);
        let roi = decode_camera_raw_roi_source(&roi_src, (rx, ry, rw, rh), &budget).unwrap();
        assert_eq!(
            roi.capabilities.min_working_set_bytes,
            u64::from(rw) * u64::from(rh) * 2
        );
        assert_eq!(
            roi.pattern().unwrap(),
            shift_bayer_pattern(CfaPattern::Rggb, rx, ry).unwrap()
        );
        for y in 0..rh {
            let s0 = ((ry + y) * w + rx) as usize;
            let d0 = (y * rw) as usize;
            assert_eq!(
                &roi.samples[d0..d0 + rw as usize],
                &samples[s0..s0 + rw as usize]
            );
        }
        assert!(
            roi_src.meter().bytes_read() < full_src.meter().bytes_read(),
            "expected tile-skipping ROI ({} < {}) for ver={ver:#x} levels={levels}",
            roi_src.meter().bytes_read(),
            full_src.meter().bytes_read()
        );

        // Parallel band executor parity.
        let before = calls.load(Ordering::Relaxed);
        let par = decode_camera_raw_source_with_bands(
            &SliceSource::new(&cr3),
            &budget,
            true,
            4,
            Some(&scoped_exec),
        )
        .unwrap();
        assert_eq!(par.mosaic.samples, samples);
        assert!(calls.load(Ordering::Relaxed) > before);

        // Non-seekable source must stay sequential (never invoke `exec_fn`).
        let before_ns = calls.load(Ordering::Relaxed);
        let _ = decode_camera_raw_source_with_bands(
            &libimg::io::StreamSource::new(std::io::Cursor::new(&cr3)),
            &budget,
            true,
            4,
            Some(&scoped_exec),
        );
        assert_eq!(calls.load(Ordering::Relaxed), before_ns);

        if levels == 3 {
            let dng = cr3_to_dng(&cr3, &budget).unwrap();
            let rt = decode_dng(&dng, &budget).unwrap();
            assert_eq!(rt.mosaic.samples, samples);
            let dng2 = cr3_to_dng_with_options(&cr3, &DngWriteOptions::default(), &budget).unwrap();
            assert_eq!(decode_dng(&dng2, &budget).unwrap().mosaic.samples, samples);
        }
    }

    // 2. Lossy C-RAW v1 quantized band (q_param = 10 -> q_step = 2) decodes cleanly and
    //    cr3_to_dng rejects non-CR3 input.
    let q_cr3 = build_cr3(
        &make_pattern(32, 32, 14),
        &Cr3Opts {
            width: 32,
            height: 32,
            tile_w: 32,
            tile_h: 32,
            levels: 3,
            quant_value: 10,
            ..Cr3Opts::default()
        },
    );
    let q_dec = decode_camera_raw(&q_cr3, &budget).unwrap();
    assert_eq!((q_dec.mosaic.width(), q_dec.mosaic.height()), (32, 32));
    assert!(cr3_to_dng(b"II*\x00\x08\x00\x00\x00", &budget).is_err());

    // 3. DualPixel 2-track CR3: metadata.frames == 2, frame 0 and frame 1 decode distinctly,
    //    frame 2 fails closed, and non-CR3 input returns UnsupportedFeature.
    let dp_opts = Cr3Opts {
        width: 16,
        height: 16,
        tile_w: 16,
        tile_h: 16,
        bps: 14,
        n_planes: 4,
        levels: 0,
        cmp1_version: 0x0200,
        ..Cr3Opts::default()
    };
    let s0 = make_pattern(16, 16, 14);
    let s1: Vec<u16> = s0.iter().map(|&v| (v / 2) + 77).collect();
    let p0 = encode_crx_payload(&s0, &dp_opts);
    let p1 = encode_crx_payload(&s1, &dp_opts);
    let ftyp = bmff_box(b"ftyp", b"crx \x00\x00\x00\x10crx isom");
    let assemble_dp = |base: u64| {
        let se = build_craw_entry(16, 16, 82, &build_cmp1(&dp_opts));
        let mut moov = Vec::new();
        moov.extend_from_slice(&build_trak(
            3,
            &se,
            Some(base),
            Some(p0.len() as u32),
            false,
        ));
        moov.extend_from_slice(&build_trak(
            5,
            &se,
            Some(base + p0.len() as u64),
            Some(p1.len() as u32),
            false,
        ));
        let mut out = ftyp.clone();
        out.extend_from_slice(&bmff_box(b"moov", &moov));
        let off = (out.len() + 8) as u64;
        let mut mdat = Vec::with_capacity(p0.len() + p1.len());
        mdat.extend_from_slice(&p0);
        mdat.extend_from_slice(&p1);
        out.extend_from_slice(&bmff_box(b"mdat", &mdat));
        (out, off)
    };
    let (_, dp_off) = assemble_dp(0);
    let (dp_cr3, dp_off2) = assemble_dp(dp_off);
    assert_eq!(dp_off, dp_off2);

    let f0 = decode_cr3_frame_source(&SliceSource::new(&dp_cr3), 0, &budget).unwrap();
    let f1 = decode_cr3_frame_source(&SliceSource::new(&dp_cr3), 1, &budget).unwrap();
    assert_eq!(f0.metadata.frames, 2);
    assert_eq!(f1.metadata.frames, 2);
    assert_eq!(f0.mosaic.samples, s0);
    assert_eq!(f1.mosaic.samples, s1);
    assert!(decode_cr3_frame_source(&SliceSource::new(&dp_cr3), 2, &budget).is_err());
    assert!(matches!(
        decode_cr3_frame_source(&SliceSource::new(b"II*\x00\x08\x00\x00\x00"), 0, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}
