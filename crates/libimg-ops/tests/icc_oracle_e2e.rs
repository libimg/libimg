//! Public-API end-to-end conformance, differential (`moxcms` oracle), budget, and adversarial
//! tests for `libimg_ops::icc` (ICC.1 v2/v4 and ITU-T H.273 CICP).
//!
//! Strictly exercises the public API of `libimg_ops` — zero unit tests on private helpers.

use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, CfaPattern, ChannelLayout, Cicp, ColorInfo, ImageSpec,
    ImgError, PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};
use libimg_ops::{
    ClutInterpolation, ColorOp, ColorProfile, ColorTransform, ColorTransformOptions,
    ProfileColorSpace, RenderingIntent, apply_color_op_rgba_f32,
    estimate_color_transform_scratch_bytes,
};

// ============================================================================
// Minimal ICC.1 binary builders & analytical reference math for test fixtures
// ============================================================================

const D50: [f64; 3] = [0.9642, 1.0, 0.8249];
const D50_S15: [i32; 3] = [0x0000_F6D6, 0x0001_0000, 0x0000_D32D];
const ID3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn s15(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn s15_round(v: f64) -> f64 {
    f64::from((v * 65536.0).round() as i32) / 65536.0
}

fn ref_s2l(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn ref_l2s(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

fn ref_inv3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [a, b, c] = m[0];
    let [d, e, f] = m[1];
    let [g, h, i] = m[2];
    let (ca, cb, cc) = (e * i - f * h, f * g - d * i, d * h - e * g);
    let (cd, ce, cf) = (c * h - b * i, a * i - c * g, b * g - a * h);
    let (cg, ch, ci) = (b * f - c * e, c * d - a * f, a * e - b * d);
    let det = a * ca + b * cb + c * cc;
    [
        [ca / det, cd / det, cg / det],
        [cb / det, ce / det, ch / det],
        [cc / det, cf / det, ci / det],
    ]
}

fn ref_mul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            o[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}

fn ref_mv3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn ref_xy(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn ref_primaries(r: (f64, f64), g: (f64, f64), b: (f64, f64), w: (f64, f64)) -> [[f64; 3]; 3] {
    let (rx, gx, bx, wx) = (
        ref_xy(r.0, r.1),
        ref_xy(g.0, g.1),
        ref_xy(b.0, b.1),
        ref_xy(w.0, w.1),
    );
    let p = [
        [rx[0], gx[0], bx[0]],
        [rx[1], gx[1], bx[1]],
        [rx[2], gx[2], bx[2]],
    ];
    let s = ref_mv3(ref_inv3(p), wx);
    [
        [p[0][0] * s[0], p[0][1] * s[1], p[0][2] * s[2]],
        [p[1][0] * s[0], p[1][1] * s[1], p[1][2] * s[2]],
        [p[2][0] * s[0], p[2][1] * s[1], p[2][2] * s[2]],
    ]
}

fn ref_bradford(sw: [f64; 3], dw: [f64; 3]) -> [[f64; 3]; 3] {
    let bfd = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let sc = ref_mv3(bfd, sw);
    let dc = ref_mv3(bfd, dw);
    let diag = [
        [dc[0] / sc[0], 0.0, 0.0],
        [0.0, dc[1] / sc[1], 0.0],
        [0.0, 0.0, dc[2] / sc[2]],
    ];
    ref_mul3(ref_inv3(bfd), ref_mul3(diag, bfd))
}

fn ref_srgb_d65() -> [[f64; 3]; 3] {
    ref_primaries((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), (0.3127, 0.3290))
}

fn ref_srgb_d50() -> [[f64; 3]; 3] {
    ref_mul3(ref_bradford(ref_xy(0.3127, 0.3290), D50), ref_srgb_d65())
}

fn col(m: [[f64; 3]; 3], c: usize) -> [f64; 3] {
    [m[0][c], m[1][c], m[2][c]]
}

fn ref_xyz_to_lab(xyz: [f64; 3]) -> [f64; 3] {
    const EPS: f64 = 216.0 / 24389.0;
    const KAPPA: f64 = 24389.0 / 27.0;
    let f = |t: f64| {
        if t > EPS {
            t.cbrt()
        } else {
            (KAPPA * t + 16.0) / 116.0
        }
    };
    let fx = f((xyz[0] / D50[0]).max(0.0));
    let fy = f((xyz[1] / D50[1]).max(0.0));
    let fz = f((xyz[2] / D50[2]).max(0.0));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn tag_xyz(v: [f64; 3]) -> Vec<u8> {
    let mut b = Vec::with_capacity(20);
    b.extend_from_slice(b"XYZ \0\0\0\0");
    for c in v {
        b.extend_from_slice(&s15(c));
    }
    b
}

fn tag_sf32(m: [[f64; 3]; 3]) -> Vec<u8> {
    let mut b = Vec::with_capacity(44);
    b.extend_from_slice(b"sf32\0\0\0\0");
    for row in m {
        for v in row {
            b.extend_from_slice(&s15(v));
        }
    }
    b
}

fn tag_curv(entries: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(12 + entries.len() * 2);
    b.extend_from_slice(b"curv\0\0\0\0");
    b.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &e in entries {
        b.extend_from_slice(&e.to_be_bytes());
    }
    b
}

fn tag_para(fn_type: u16, params: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(12 + params.len() * 4);
    b.extend_from_slice(b"para\0\0\0\0");
    b.extend_from_slice(&fn_type.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes());
    for &p in params {
        b.extend_from_slice(&s15(p));
    }
    b
}

fn tag_cicp(cp: u8, tc: u8, mc: u8, full_range: u8) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    b.extend_from_slice(b"cicp\0\0\0\0");
    b.extend_from_slice(&[cp, tc, mc, full_range]);
    b
}

fn tag_lut8(
    in_ch: u8,
    out_ch: u8,
    grid: u8,
    mat: [[f64; 3]; 3],
    in_tbl: &[u8],
    clut: &[u8],
    out_tbl: &[u8],
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"mft1\0\0\0\0");
    b.extend_from_slice(&[in_ch, out_ch, grid, 0]);
    for row in mat {
        for v in row {
            b.extend_from_slice(&s15(v));
        }
    }
    b.extend_from_slice(in_tbl);
    b.extend_from_slice(clut);
    b.extend_from_slice(out_tbl);
    b
}

fn tag_lut16(
    in_ch: u8,
    out_ch: u8,
    grid: u8,
    mat: [[f64; 3]; 3],
    in_tbl: &[u16],
    clut: &[u16],
    out_tbl: &[u16],
) -> Vec<u8> {
    let ni = (in_tbl.len() / usize::from(in_ch)) as u16;
    let no = (out_tbl.len() / usize::from(out_ch)) as u16;
    let mut b = Vec::new();
    b.extend_from_slice(b"mft2\0\0\0\0");
    b.extend_from_slice(&[in_ch, out_ch, grid, 0]);
    for row in mat {
        for v in row {
            b.extend_from_slice(&s15(v));
        }
    }
    b.extend_from_slice(&ni.to_be_bytes());
    b.extend_from_slice(&no.to_be_bytes());
    for &v in in_tbl {
        b.extend_from_slice(&v.to_be_bytes());
    }
    for &v in clut {
        b.extend_from_slice(&v.to_be_bytes());
    }
    for &v in out_tbl {
        b.extend_from_slice(&v.to_be_bytes());
    }
    b
}

fn pad4(b: &mut Vec<u8>) {
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
}

struct MultiLutSpec<'a> {
    sig: [u8; 4],
    in_ch: u8,
    out_ch: u8,
    b_curves: &'a [Vec<u8>],
    matrix: Option<([[f64; 3]; 3], [f64; 3])>,
    m_curves: Option<&'a [Vec<u8>]>,
    clut: Option<(&'a [u8], u8, &'a [u8])>, // (grid, precision 1|2, raw BE bytes)
    a_curves: Option<&'a [Vec<u8>]>,
    share_m_with_b: bool,
}

fn tag_multi_lut(spec: MultiLutSpec<'_>) -> Vec<u8> {
    let mut b = vec![0u8; 32];
    b[0..4].copy_from_slice(&spec.sig);
    b[8] = spec.in_ch;
    b[9] = spec.out_ch;

    let write_curves = |buf: &mut Vec<u8>, curves: &[Vec<u8>]| -> u32 {
        pad4(buf);
        let off = buf.len() as u32;
        for (i, c) in curves.iter().enumerate() {
            buf.extend_from_slice(c);
            if i + 1 < curves.len() {
                pad4(buf);
            }
        }
        pad4(buf);
        off
    };

    let off_b = write_curves(&mut b, spec.b_curves);
    let off_mat = if let Some((mat, bias)) = spec.matrix {
        pad4(&mut b);
        let off = b.len() as u32;
        for row in mat {
            for v in row {
                b.extend_from_slice(&s15(v));
            }
        }
        for v in bias {
            b.extend_from_slice(&s15(v));
        }
        off
    } else {
        0
    };
    let off_m = if spec.share_m_with_b {
        off_b
    } else if let Some(mc) = spec.m_curves {
        write_curves(&mut b, mc)
    } else {
        0
    };
    let off_clut = if let Some((grid, prec, raw)) = spec.clut {
        pad4(&mut b);
        let off = b.len() as u32;
        let mut g = [0u8; 16];
        g[..grid.len()].copy_from_slice(grid);
        b.extend_from_slice(&g);
        b.extend_from_slice(&[prec, 0, 0, 0]);
        b.extend_from_slice(raw);
        pad4(&mut b);
        off
    } else {
        0
    };
    let off_a = if let Some(ac) = spec.a_curves {
        write_curves(&mut b, ac)
    } else {
        0
    };

    b[12..16].copy_from_slice(&off_b.to_be_bytes());
    b[16..20].copy_from_slice(&off_mat.to_be_bytes());
    b[20..24].copy_from_slice(&off_m.to_be_bytes());
    b[24..28].copy_from_slice(&off_clut.to_be_bytes());
    b[28..32].copy_from_slice(&off_a.to_be_bytes());
    b
}

struct IccHeader {
    version: u32,
    class: [u8; 4],
    space: [u8; 4],
    pcs: [u8; 4],
    intent: u32,
}

impl Default for IccHeader {
    fn default() -> Self {
        Self {
            version: 0x0440_0000,
            class: *b"mntr",
            space: *b"RGB ",
            pcs: *b"XYZ ",
            intent: 0,
        }
    }
}

fn build_icc(hdr: IccHeader, tags: &[([u8; 4], Vec<u8>)], dedup_payloads: bool) -> Vec<u8> {
    let table_end = 132 + tags.len() * 12;
    let mut payload = Vec::new();
    let mut entries: Vec<([u8; 4], u32, u32)> = Vec::with_capacity(tags.len());
    let mut seen: Vec<(Vec<u8>, u32, u32)> = Vec::new();

    for (sig, data) in tags {
        if dedup_payloads && let Some((_, off, sz)) = seen.iter().find(|(d, _, _)| d == data) {
            entries.push((*sig, *off, *sz));
            continue;
        }
        let off = (table_end + payload.len()) as u32;
        let sz = data.len() as u32;
        payload.extend_from_slice(data);
        pad4(&mut payload);
        entries.push((*sig, off, sz));
        if dedup_payloads {
            seen.push((data.clone(), off, sz));
        }
    }

    let total = table_end + payload.len();
    let mut out = vec![0u8; 128];
    out[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    out[8..12].copy_from_slice(&hdr.version.to_be_bytes());
    out[12..16].copy_from_slice(&hdr.class);
    out[16..20].copy_from_slice(&hdr.space);
    out[20..24].copy_from_slice(&hdr.pcs);
    out[24..26].copy_from_slice(&2026u16.to_be_bytes());
    out[26..28].copy_from_slice(&1u16.to_be_bytes());
    out[28..30].copy_from_slice(&1u16.to_be_bytes());
    out[36..40].copy_from_slice(b"acsp");
    out[64..68].copy_from_slice(&hdr.intent.to_be_bytes());
    out[68..72].copy_from_slice(&D50_S15[0].to_be_bytes());
    out[72..76].copy_from_slice(&D50_S15[1].to_be_bytes());
    out[76..80].copy_from_slice(&D50_S15[2].to_be_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for (sig, off, sz) in entries {
        out.extend_from_slice(&sig);
        out.extend_from_slice(&off.to_be_bytes());
        out.extend_from_slice(&sz.to_be_bytes());
    }
    out.extend_from_slice(&payload);
    out
}

fn build_rgb_matrix_icc(
    hdr: IccHeader,
    mat: [[f64; 3]; 3],
    wtpt: [f64; 3],
    trcs: [Vec<u8>; 3],
    extra: &[([u8; 4], Vec<u8>)],
) -> Vec<u8> {
    let [rt, gt, bt] = trcs;
    let mut tags = vec![
        (*b"wtpt", tag_xyz(wtpt)),
        (*b"rXYZ", tag_xyz(col(mat, 0))),
        (*b"gXYZ", tag_xyz(col(mat, 1))),
        (*b"bXYZ", tag_xyz(col(mat, 2))),
        (*b"rTRC", rt),
        (*b"gTRC", gt),
        (*b"bTRC", bt),
    ];
    tags.extend_from_slice(extra);
    build_icc(hdr, &tags, true)
}

fn build_linear_srgb_icc() -> Vec<u8> {
    let id = tag_curv(&[]);
    build_rgb_matrix_icc(
        IccHeader::default(),
        ref_srgb_d50(),
        D50,
        [id.clone(), id.clone(), id],
        &[],
    )
}

fn build_linear_xyz_identity_icc() -> Vec<u8> {
    let id = tag_curv(&[]);
    build_rgb_matrix_icc(
        IccHeader::default(),
        ID3,
        D50,
        [id.clone(), id.clone(), id],
        &[],
    )
}

fn mox_fp_opts(intent: moxcms::RenderingIntent) -> moxcms::TransformOptions {
    moxcms::TransformOptions {
        rendering_intent: intent,
        prefer_fixed_point: false,
        ..moxcms::TransformOptions::default()
    }
}

fn u16_to_be_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

fn id_u8_table(ch: usize) -> Vec<u8> {
    (0..ch).flat_map(|_| 0u8..=255u8).collect()
}

fn id_u16_table(ch: usize) -> Vec<u16> {
    (0..ch).flat_map(|_| [0u16, 65535u16]).collect()
}

fn sample_rgb_grid() -> Vec<[f32; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.85, 0.25, 0.15],
        [0.20, 0.80, 0.30],
        [0.15, 0.35, 0.90],
        [0.50, 0.50, 0.50],
        [0.70, 0.60, 0.20],
        [0.35, 0.75, 0.65],
        [0.05, 0.12, 0.28],
    ]
}

fn max_diff_rgb_vs_mox(
    src_icc: &[u8],
    dst_icc: &[u8],
    samples: &[[f32; 3]],
    interp: ClutInterpolation,
    intent: (RenderingIntent, moxcms::RenderingIntent),
) -> f32 {
    let budget = ResourceBudget::default();
    let so = ColorProfile::from_icc(src_icc, &budget).expect("ours parse src");
    let do_ = ColorProfile::from_icc(dst_icc, &budget).expect("ours parse dst");
    let xo = ColorTransform::new_with_options(
        &so,
        &do_,
        ColorTransformOptions {
            rendering_intent: intent.0,
            interpolation: interp,
        },
        &budget,
    )
    .expect("ours compile");

    let sm = moxcms::ColorProfile::new_from_slice(src_icc).expect("mox parse src");
    let dm = moxcms::ColorProfile::new_from_slice(dst_icc).expect("mox parse dst");
    let xm = sm
        .create_transform_f32(
            moxcms::Layout::Rgb,
            &dm,
            moxcms::Layout::Rgb,
            mox_fp_opts(intent.1),
        )
        .expect("mox compile");

    let flat: Vec<f32> = samples.iter().copied().flatten().collect();
    let mut oo = vec![0.0f32; flat.len()];
    let mut mo = vec![0.0f32; flat.len()];
    xo.apply_f32(
        &flat,
        ChannelLayout::Rgb,
        &mut oo,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .expect("ours apply");
    xm.transform(&flat, &mut mo).expect("mox apply");
    oo.iter()
        .zip(&mo)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

// ============================================================================
// 1. Built-in profiles, from_color_info, and bidirectional moxcms round-trip
// ============================================================================

#[test]
fn e2e_builtin_profiles_and_bidirectional_moxcms_roundtrip() {
    let budget = ResourceBudget::default();
    let samples = sample_rgb_grid();
    let srgb = ColorProfile::srgb();
    let srgb_icc = srgb.to_icc_bytes().unwrap();
    let mox_srgb_icc = moxcms::ColorProfile::new_srgb().encode().unwrap();
    let perc = (
        RenderingIntent::Perceptual,
        moxcms::RenderingIntent::Perceptual,
    );

    // Exact analytical IEC 61966-2-1 / SMPTE EG 432-1 Display P3 -> sRGB (< 2e-6).
    let p3 = ColorProfile::display_p3();
    let p3_to_srgb_x = ColorTransform::new(&p3, &srgb, &budget).unwrap();
    let p3_mat = ref_primaries((0.68, 0.32), (0.265, 0.69), (0.15, 0.06), (0.3127, 0.3290));
    let exact_mat = ref_mul3(ref_inv3(ref_srgb_d65()), p3_mat);
    for px in &samples {
        let mut got = [0.0f32; 3];
        p3_to_srgb_x
            .apply_f32(
                px,
                ChannelLayout::Rgb,
                &mut got,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
        let lin = ref_mv3(
            exact_mat,
            [
                ref_s2l(f64::from(px[0])),
                ref_s2l(f64::from(px[1])),
                ref_s2l(f64::from(px[2])),
            ],
        );
        for c in 0..3 {
            let exp = ref_l2s(lin[c]) as f32;
            assert!(
                (got[c] - exp).abs() <= 2e-6,
                "exact P3->sRGB {px:?} ch {c}: got {}, exp {exp}",
                got[c]
            );
        }
    }

    // Direction A: libimg encodes -> both libimg and moxcms parse & transform both ways.
    let builtins = [
        ("srgb", ColorProfile::srgb()),
        ("display_p3", ColorProfile::display_p3()),
        ("adobe_rgb", ColorProfile::adobe_rgb()),
        ("pro_photo", ColorProfile::pro_photo_rgb()),
        ("rec2020", ColorProfile::rec2020()),
        (
            "rec2020_pq",
            ColorProfile::from_cicp(Cicp::REC2020_PQ).unwrap(),
        ),
        (
            "rec2020_hlg",
            ColorProfile::from_cicp(Cicp::REC2020_HLG).unwrap(),
        ),
    ];
    for (name, prof) in &builtins {
        assert_eq!(prof.color_space(), ProfileColorSpace::Rgb);
        assert!(prof.raw_icc_bytes().is_none());
        assert!(prof.is_equivalent_to(prof));
        assert_eq!(
            estimate_color_transform_scratch_bytes(prof, prof).unwrap(),
            0
        );

        let icc = prof.to_icc_bytes().unwrap();
        assert_eq!(&icc[36..40], b"acsp");
        assert_eq!(
            u32::from_be_bytes([icc[0], icc[1], icc[2], icc[3]]) as usize,
            icc.len()
        );
        let reparsed = ColorProfile::from_icc(&icc, &budget).unwrap();
        assert_eq!(reparsed.raw_icc_bytes(), Some(icc.as_ref()));
        assert_eq!(reparsed.to_icc_bytes().unwrap().as_ref(), icc.as_ref());

        let fwd_err = max_diff_rgb_vs_mox(
            &icc,
            &srgb_icc,
            &samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(fwd_err <= 8e-4, "libimg-enc {name}->srgb err={fwd_err}");
        // Pure-gamma/PQ inverses are steep at 0: s15Fixed16 rounding leaves ~1.5e-5 linear on
        // [1,0,0]/[0,0,1], which moxcms's 16-bit LUT floors to 0 while (1/65535)^(1/2.2)=0.00645.
        let inv_tol = match *name {
            "rec2020_pq" => 1.5e-2,
            "adobe_rgb" | "pro_photo" => 8e-3,
            _ => 2e-3,
        };
        let inv_err = max_diff_rgb_vs_mox(
            &srgb_icc,
            &icc,
            &samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(inv_err <= inv_tol, "libimg-enc srgb->{name} err={inv_err}");

        // to_color_info preserves alpha and checks metadata budget.
        let ci = prof
            .to_color_info(AlphaMode::Premultiplied, &budget)
            .unwrap();
        assert_eq!(ci.alpha, AlphaMode::Premultiplied);
        if *name == "srgb" {
            assert!(ci.icc_profile.is_none());
            assert_eq!(ci.cicp, Some(Cicp::SRGB));
        } else if !name.starts_with("rec2020_") {
            assert_eq!(ci.icc_profile.as_deref(), Some(icc.as_ref()));
            let tight = ResourceBudget {
                max_metadata_bytes: (icc.len() - 1) as u64,
                ..ResourceBudget::default()
            };
            assert!(matches!(
                prof.to_color_info(AlphaMode::Straight, &tight),
                Err(ImgError::BudgetExceeded {
                    kind: BudgetKind::MetadataBytes,
                    ..
                })
            ));
        }

        // Round-trip sRGB -> wide -> sRGB (all built-ins contain sRGB gamut).
        let to_w = ColorTransform::new(&srgb, prof, &budget).unwrap();
        let to_s = ColorTransform::new(prof, &srgb, &budget).unwrap();
        for px in &samples {
            let mut mid = [0.0f32; 3];
            let mut back = [0.0f32; 3];
            to_w.apply_f32(
                px,
                ChannelLayout::Rgb,
                &mut mid,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            to_s.apply_f32(
                &mid,
                ChannelLayout::Rgb,
                &mut back,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            for c in 0..3 {
                assert!(
                    (back[c] - px[c]).abs() <= 5e-4,
                    "roundtrip srgb->{name}->srgb {px:?} ch {c}: got {}",
                    back[c]
                );
            }
        }
    }

    // Direction B: moxcms encodes -> both libimg and moxcms parse & transform both ways.
    let mox_builtins = [
        ("srgb", moxcms::ColorProfile::new_srgb()),
        ("display_p3", moxcms::ColorProfile::new_display_p3()),
        ("adobe_rgb", moxcms::ColorProfile::new_adobe_rgb()),
        ("pro_photo", moxcms::ColorProfile::new_pro_photo_rgb()),
        ("bt2020", moxcms::ColorProfile::new_bt2020()),
        ("bt2020_pq", moxcms::ColorProfile::new_bt2020_pq()),
        ("bt2020_hlg", moxcms::ColorProfile::new_bt2020_hlg()),
    ];
    for (name, mp) in mox_builtins {
        let icc = mp.encode().unwrap();
        let fwd = max_diff_rgb_vs_mox(
            &icc,
            &mox_srgb_icc,
            &samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(fwd <= 8e-4, "mox-enc {name}->srgb err={fwd}");
        let inv_tol = match name {
            "bt2020_pq" => 1.5e-2,
            "adobe_rgb" | "pro_photo" => 8e-3,
            _ => 2e-3,
        };
        let inv = max_diff_rgb_vs_mox(
            &mox_srgb_icc,
            &icc,
            &samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(inv <= inv_tol, "mox-enc srgb->{name} err={inv}");
    }

    // from_color_info matrix + precedence (ICC > CICP > primaries/transfer).
    for prim in [
        Primaries::Srgb,
        Primaries::DisplayP3,
        Primaries::Rec2020,
        Primaries::AdobeRgb,
        Primaries::ProPhotoRgb,
    ] {
        for tf in [
            TransferFn::Linear,
            TransferFn::Srgb,
            TransferFn::Gamma22,
            TransferFn::Gamma24,
            TransferFn::Pq,
            TransferFn::Hlg,
        ] {
            let info = ColorInfo {
                primaries: prim,
                transfer: tf,
                alpha: AlphaMode::Straight,
                cicp: None,
                icc_profile: None,
            };
            let res = ColorProfile::from_color_info(&info, &budget);
            let expect_ok = !matches!(
                (prim, tf),
                (
                    Primaries::AdobeRgb | Primaries::ProPhotoRgb,
                    TransferFn::Pq | TransferFn::Hlg
                )
            );
            assert_eq!(res.is_ok(), expect_ok, "({prim:?}, {tf:?}) -> {res:?}");
            if let Ok(p) = res {
                let ci = p.to_color_info(AlphaMode::Opaque, &budget).unwrap();
                assert_eq!(ci.alpha, AlphaMode::Opaque);
                let _ = p.to_icc_bytes().unwrap();
            }
        }
    }
    for bad in [
        ColorInfo {
            primaries: Primaries::Unspecified,
            transfer: TransferFn::Srgb,
            ..Default::default()
        },
        ColorInfo {
            primaries: Primaries::Xyz,
            transfer: TransferFn::Linear,
            ..Default::default()
        },
        ColorInfo {
            primaries: Primaries::Srgb,
            transfer: TransferFn::Unspecified,
            ..Default::default()
        },
        ColorInfo {
            primaries: Primaries::Srgb,
            transfer: TransferFn::Custom(99),
            ..Default::default()
        },
    ] {
        assert!(matches!(
            ColorProfile::from_color_info(&bad, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    // Precedence: embedded ICC beats CICP; CICP beats primaries/transfer; unspecified CICP falls back.
    let p3_icc = p3.to_icc_bytes().unwrap();
    let with_icc = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Srgb,
        alpha: AlphaMode::Straight,
        cicp: Some(Cicp::SRGB),
        icc_profile: Some(Arc::clone(&p3_icc)),
    };
    assert_eq!(
        ColorProfile::from_color_info(&with_icc, &budget)
            .unwrap()
            .raw_icc_bytes(),
        Some(p3_icc.as_ref())
    );
    let with_cicp = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Srgb,
        alpha: AlphaMode::Straight,
        cicp: Some(Cicp::DISPLAY_P3),
        icc_profile: None,
    };
    assert_eq!(
        ColorProfile::from_color_info(&with_cicp, &budget).unwrap(),
        p3
    );
    let unspec_cicp = ColorInfo {
        primaries: Primaries::DisplayP3,
        transfer: TransferFn::Srgb,
        alpha: AlphaMode::Straight,
        cicp: Some(Cicp {
            color_primaries: 2,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: None,
    };
    assert_eq!(
        ColorProfile::from_color_info(&unspec_cicp, &budget).unwrap(),
        p3
    );
}

// ============================================================================
// 2. ITU-T H.273 CICP primaries, transfer characteristics, and ICC cicp tag
// ============================================================================

#[test]
fn e2e_cicp_primaries_transfers_and_tag_override() {
    let budget = ResourceBudget::default();
    let srgb = ColorProfile::srgb();
    let srgb_icc = srgb.to_icc_bytes().unwrap();
    let samples = sample_rgb_grid();
    let perc = (
        RenderingIntent::Perceptual,
        moxcms::RenderingIntent::Perceptual,
    );

    // All 11 H.273 ColourPrimaries.
    for cp in [1u8, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22] {
        let prof = ColorProfile::from_cicp(Cicp {
            color_primaries: cp,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        })
        .unwrap_or_else(|e| panic!("cp={cp}: {e}"));
        let icc = prof.to_icc_bytes().unwrap();
        let err = max_diff_rgb_vs_mox(
            &icc,
            &srgb_icc,
            &samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(err <= 1e-3, "cp={cp} same-icc vs mox err={err}");

        if cp == 10 {
            // SMPTE ST 428-1: CIE 1931 XYZ (illuminant E) -> D50 -> sRGB exact analytical check
            // (moxcms 0.8.1 new_from_cicp(10) produces degenerate r==g==b because y=0).
            let xyz_lin = ColorProfile::from_cicp(Cicp {
                color_primaries: 10,
                transfer_characteristics: 8,
                matrix_coefficients: 0,
                full_range: true,
            })
            .unwrap();
            let x = ColorTransform::new(&xyz_lin, &srgb, &budget).unwrap();
            let e_to_srgb = ref_mul3(ref_inv3(ref_srgb_d50()), ref_bradford([1.0, 1.0, 1.0], D50));
            for px in [
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.4, 0.3, 0.2],
                [0.2, 0.5, 0.7],
            ] {
                let mut got = [0.0f32; 3];
                x.apply_f32(
                    &px,
                    ChannelLayout::Rgb,
                    &mut got,
                    ChannelLayout::Rgb,
                    AlphaMode::Opaque,
                )
                .unwrap();
                let exp_lin = ref_mv3(
                    e_to_srgb,
                    [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])],
                );
                for c in 0..3 {
                    let exp = ref_l2s(exp_lin[c]) as f32;
                    assert!(
                        (got[c] - exp).abs() <= 2e-6,
                        "cp=10 {px:?} ch {c}: {} vs {exp}",
                        got[c]
                    );
                }
            }
        } else {
            // Also compare directly against moxcms::new_from_cicp (allowing ~2.5e-3 for
            // moxcms's D50/D65 white-point constants and 16-bit LUT quantization).
            let mp = moxcms::ColorProfile::new_from_cicp(moxcms::CicpProfile {
                color_primaries: moxcms::CicpColorPrimaries::try_from(cp).unwrap(),
                transfer_characteristics: moxcms::TransferCharacteristics::Srgb,
                matrix_coefficients: moxcms::MatrixCoefficients::Identity,
                full_range: true,
            });
            let ms = moxcms::ColorProfile::new_srgb();
            let xm = mp
                .create_transform_f32(
                    moxcms::Layout::Rgb,
                    &ms,
                    moxcms::Layout::Rgb,
                    mox_fp_opts(perc.1),
                )
                .unwrap();
            let xo = ColorTransform::new(&prof, &srgb, &budget).unwrap();
            for px in &samples {
                let (mut oo, mut mo) = ([0.0f32; 3], [0.0f32; 3]);
                xo.apply_f32(
                    px,
                    ChannelLayout::Rgb,
                    &mut oo,
                    ChannelLayout::Rgb,
                    AlphaMode::Opaque,
                )
                .unwrap();
                xm.transform(px, &mut mo).unwrap();
                for c in 0..3 {
                    assert!(
                        (oo[c] - mo[c]).abs() <= 2.5e-3,
                        "cp={cp} {px:?} ch {c}: {} vs {}",
                        oo[c],
                        mo[c]
                    );
                }
            }
        }
    }

    // All 16 H.273 TransferCharacteristics (forward + inverse).
    for tc in [1u8, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] {
        let prof = ColorProfile::from_cicp(Cicp {
            color_primaries: 1,
            transfer_characteristics: tc,
            matrix_coefficients: 0,
            full_range: true,
        })
        .unwrap_or_else(|e| panic!("tc={tc}: {e}"));
        let icc = prof.to_icc_bytes().unwrap();
        let test_vals: Vec<[f32; 3]> = [0.0f32, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
            .into_iter()
            .filter(|&v| {
                // Log100/Log100Sqrt10: libimg maps v=0 to pure black 0.0 (moxcms uses midpoint).
                if matches!(tc, 9 | 10) && v == 0.0 {
                    return false;
                }
                // SMPTE 428: moxcms 0.8.1 wraps v=1.0 (1.091 > 1.0) to 0.0; checked below.
                if tc == 17 && v > 0.96 {
                    return false;
                }
                true
            })
            .map(|v| [v, v, v])
            .collect();
        let fwd = max_diff_rgb_vs_mox(
            &icc,
            &srgb_icc,
            &test_vals,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(fwd <= 8e-4, "tc={tc} fwd vs mox err={fwd}");

        let inv_vals: Vec<[f32; 3]> = [0.0f32, 0.15, 0.3, 0.5, 0.75, 0.9, 1.0]
            .into_iter()
            .map(|v| [v, v, v])
            .collect();
        let inv = max_diff_rgb_vs_mox(
            &srgb_icc,
            &icc,
            &inv_vals,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(inv <= 2e-3, "tc={tc} inv vs mox err={inv}");

        let xo = ColorTransform::new(&prof, &srgb, &budget).unwrap();
        let mut blk = [0.0f32; 3];
        xo.apply_f32(
            &[0.0, 0.0, 0.0],
            ChannelLayout::Rgb,
            &mut blk,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
        assert_eq!(blk, [0.0, 0.0, 0.0], "tc={tc} black");
        if tc == 17 {
            let mut wht = [0.0f32; 3];
            xo.apply_f32(
                &[1.0, 1.0, 1.0],
                ChannelLayout::Rgb,
                &mut wht,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            assert!(
                (wht[0] - 1.0).abs() <= 1e-6,
                "tc=17 v=1.0 must clamp to 1.0, got {wht:?}"
            );
        }
    }

    // Valid matrix coefficients (0..=14 except reserved 3) and invalid/reserved CICP codes.
    for mc in 0u8..=14 {
        let res = ColorProfile::from_cicp(Cicp {
            color_primaries: 1,
            transfer_characteristics: 8,
            matrix_coefficients: mc,
            full_range: mc % 2 == 0,
        });
        assert_eq!(res.is_ok(), mc != 3, "mc={mc}");
    }
    for mc in [15u8, 16, 255] {
        assert!(matches!(
            ColorProfile::from_cicp(Cicp {
                color_primaries: 1,
                transfer_characteristics: 8,
                matrix_coefficients: mc,
                full_range: true
            }),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    for cp in [0u8, 2, 3, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 255] {
        assert!(matches!(
            ColorProfile::from_cicp(Cicp {
                color_primaries: cp,
                transfer_characteristics: 13,
                matrix_coefficients: 0,
                full_range: true
            }),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    for tc in [0u8, 2, 3, 19, 100, 255] {
        assert!(matches!(
            ColorProfile::from_cicp(Cicp {
                color_primaries: 1,
                transfer_characteristics: tc,
                matrix_coefficients: 0,
                full_range: true
            }),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // ICC cicp tag: tc=8 overrides gamma-2.0 TRC; tc=2 and tc=0 fall back to gamma-2.0 TRC;
    // full_range=2 is rejected.
    let g2 = tag_para(0, &[2.0]);
    let lin_dst = ColorProfile::from_icc(&build_linear_srgb_icc(), &budget).unwrap();
    for (tc, fr, expected) in [(8u8, 1u8, 0.5f32), (8, 0, 0.5), (2, 1, 0.25), (0, 1, 0.25)] {
        let icc = build_rgb_matrix_icc(
            IccHeader::default(),
            ref_srgb_d50(),
            D50,
            [g2.clone(), g2.clone(), g2.clone()],
            &[(*b"cicp", tag_cicp(1, tc, 0, fr))],
        );
        let p = ColorProfile::from_icc(&icc, &budget).unwrap();
        let x = ColorTransform::new(&p, &lin_dst, &budget).unwrap();
        let mut out = [0.0f32; 3];
        x.apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut out,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
        assert!(
            (out[0] - expected).abs() <= 1e-4,
            "cicp tc={tc} fr={fr}: got {out:?}"
        );
    }
    let bad_fr = build_rgb_matrix_icc(
        IccHeader::default(),
        ref_srgb_d50(),
        D50,
        [g2.clone(), g2.clone(), g2],
        &[(*b"cicp", tag_cicp(1, 13, 0, 2))],
    );
    assert!(matches!(
        ColorProfile::from_icc(&bad_fr, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
}

// ============================================================================
// 3. Parametric curves (para 0..=4) and curv (0, 1, N-point)
// ============================================================================

#[test]
fn e2e_parametric_curves_0_to_4_and_curv_0_1_n() {
    let budget = ResourceBudget::default();
    let lin_icc = build_linear_srgb_icc();
    let lin_prof = ColorProfile::from_icc(&lin_icc, &budget).unwrap();
    let perc = (
        RenderingIntent::Perceptual,
        moxcms::RenderingIntent::Perceptual,
    );
    let xs = [
        0.0f32, 0.002, 0.02, 0.04, 0.08, 0.15, 0.3, 0.5, 0.75, 0.95, 1.0,
    ];
    let x_rgb: Vec<[f32; 3]> = xs.iter().map(|&v| [v, v, v]).collect();

    // para types 0..=4: verify exact ICC.1 §10.18 forward, round-trip inverse, and moxcms oracle.
    let para_cases: Vec<(&str, u16, Vec<f64>, bool)> = vec![
        ("para0_g22", 0, vec![2.2], true),
        ("para0_g05", 0, vec![0.5], true),
        ("para0_g10", 0, vec![1.0], true),
        ("para1_pos", 1, vec![2.2, 0.9, 0.1], true),
        ("para1_neg_b", 1, vec![2.0, 1.1, -0.1], true),
        ("para2_offset", 2, vec![2.2, 0.95, 0.0, 0.05], true),
        (
            "para3_srgb",
            3,
            vec![2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
            true,
        ),
        (
            "para3_romm",
            3,
            vec![1.8, 1.0, 0.0, 1.0 / 16.0, 0.03125],
            true,
        ),
        (
            "para4_full",
            4,
            vec![2.2, 0.9, 0.05, 0.2, 0.1, 0.01, 0.003],
            true,
        ),
        // Degenerate / discontinuous edge cases (exact ICC.1 forward + safe finite inverse).
        ("para0_g0", 0, vec![0.0], false),
        ("para1_a0", 1, vec![2.0, 0.0, 0.5], false),
        ("para2_a0", 2, vec![2.0, 0.0, 0.5, 0.25], false),
        ("para3_disc", 3, vec![2.0, 1.0, 0.0, 0.1, 0.5], false),
        (
            "para4_disc",
            4,
            vec![2.0, 0.8, 0.1, 0.05, 0.4, 0.2, 0.0],
            false,
        ),
    ];

    for (name, ft, params, check_mox) in para_cases {
        let trc = tag_para(ft, &params);
        let icc = build_rgb_matrix_icc(
            IccHeader::default(),
            ref_srgb_d50(),
            D50,
            [trc.clone(), trc.clone(), trc],
            &[],
        );
        let p = ColorProfile::from_icc(&icc, &budget).unwrap();
        let fwd = ColorTransform::new(&p, &lin_prof, &budget).unwrap();
        let inv = ColorTransform::new(&lin_prof, &p, &budget).unwrap();
        let q: Vec<f64> = params.iter().map(|&v| s15_round(v)).collect();

        for &xv in &xs {
            let x = f64::from(xv);
            let exp = match ft {
                0 => {
                    if q[0] == 0.0 {
                        1.0
                    } else if x <= 0.0 {
                        0.0
                    } else {
                        x.powf(q[0])
                    }
                }
                1 => {
                    if q[1] == 0.0 || x < -q[2] / q[1] {
                        0.0
                    } else {
                        (q[1] * x + q[2]).max(0.0).powf(q[0])
                    }
                }
                2 => {
                    if q[1] == 0.0 || x < -q[2] / q[1] {
                        q[3]
                    } else {
                        (q[1] * x + q[2]).max(0.0).powf(q[0]) + q[3]
                    }
                }
                3 => {
                    if x >= q[4] {
                        (q[1] * x + q[2]).max(0.0).powf(q[0])
                    } else {
                        q[3] * x
                    }
                }
                _ => {
                    if x >= q[4] {
                        (q[1] * x + q[2]).max(0.0).powf(q[0]) + q[5]
                    } else {
                        q[3] * x + q[6]
                    }
                }
            }
            .clamp(0.0, 1.0) as f32;
            let mut got = [0.0f32; 3];
            fwd.apply_f32(
                &[xv, xv, xv],
                ChannelLayout::Rgb,
                &mut got,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            assert!(
                (got[0] - exp).abs() <= 5e-4,
                "{name} fwd x={xv}: got {}, exp {exp}",
                got[0]
            );
            let mut back = [0.0f32; 3];
            inv.apply_f32(
                &got,
                ChannelLayout::Rgb,
                &mut back,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            assert!(
                back.iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
            if check_mox
                && got[0] > 0.002
                && got[0] < 0.998
                && !(name == "para2_offset" && got[0] <= 0.0501)
                && !(name == "para4_full" && (xv - 0.1).abs() < 0.05)
            {
                assert!(
                    (back[0] - xv).abs() <= 2e-3,
                    "{name} roundtrip x={xv} y={}: back={}",
                    got[0],
                    back[0]
                );
            }
        }
        if check_mox {
            let err =
                max_diff_rgb_vs_mox(&icc, &lin_icc, &x_rgb, ClutInterpolation::Trilinear, perc);
            assert!(err <= 1e-3, "{name} fwd vs mox err={err}");
        }
    }

    // Asymmetric per-channel TRCs (r=para0 1.5, g=curv 0, b=curv 1 gamma 2.5).
    let asym_icc = build_rgb_matrix_icc(
        IccHeader::default(),
        ref_srgb_d50(),
        D50,
        [tag_para(0, &[1.5]), tag_curv(&[]), tag_curv(&[0x0280])],
        &[],
    );
    let asym_err = max_diff_rgb_vs_mox(
        &asym_icc,
        &lin_icc,
        &x_rgb,
        ClutInterpolation::Trilinear,
        perc,
    );
    assert!(asym_err <= 3e-4, "asym fwd vs mox err={asym_err}");
    let asym_inv_samples = [
        [0.0f32, 0.0, 0.0],
        [0.1, 0.2, 0.3],
        [0.5, 0.5, 0.5],
        [1.0, 1.0, 1.0],
    ];
    // Verify exact ICC.1 analytic inverse [r^(1/1.5), g, b^(1/2.5)] on every architecture
    // (including exact [0, 0, 0] -> [0, 0, 0]).
    let asym_prof = ColorProfile::from_icc(&asym_icc, &budget).unwrap();
    let asym_inv = ColorTransform::new(&lin_prof, &asym_prof, &budget).unwrap();
    for s in asym_inv_samples {
        let mut got = [0.0f32; 3];
        asym_inv
            .apply_f32(
                &s,
                ChannelLayout::Rgb,
                &mut got,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
        if s == [0.0, 0.0, 0.0] {
            assert_eq!(got, [0.0, 0.0, 0.0], "asym inv zero must stay exact zero");
        } else {
            let exp = [s[0].powf(1.0 / 1.5), s[1], s[2].powf(1.0 / 2.5)];
            for c in 0..3 {
                assert!(
                    (got[c] - exp[c]).abs() <= 1e-5,
                    "asym inv analytic s={s:?} c={c}: got {}, exp {}",
                    got[c],
                    exp[c]
                );
            }
        }
    }
    let asym_inv_err = max_diff_rgb_vs_mox(
        &lin_icc,
        &asym_icc,
        &asym_inv_samples[1..],
        ClutInterpolation::Trilinear,
        perc,
    );
    assert!(asym_inv_err <= 2e-3, "asym inv vs mox err={asym_inv_err}");
    // On aarch64, moxcms 0.8.1 shifts [0, 0, 0] by +1/32767 before the inverse TRC, returning
    // [(1/32767)^(1/1.5), 1/32767, (1/32767)^(1/2.5)] = [0.00097658, 3.05185e-5, 0.01562519],
    // while libimg returns exact [0, 0, 0] (verified above).
    let asym_inv_zero_err = max_diff_rgb_vs_mox(
        &lin_icc,
        &asym_icc,
        &asym_inv_samples[..1],
        ClutInterpolation::Trilinear,
        perc,
    );
    let asym_inv_zero_tol = if cfg!(target_arch = "aarch64") {
        (1.0f32 / 32767.0).powf(1.0 / 2.5) + 1e-5
    } else {
        2e-3
    };
    assert!(
        asym_inv_zero_err <= asym_inv_zero_tol,
        "asym inv zero vs mox err={asym_inv_zero_err} (tol={asym_inv_zero_tol})"
    );

    // curv 0, 1 (u8Fixed8), and N-entry (2, 3, 17, 256, 1024, descending, flat, non-monotonic).
    let curv_17: Vec<u16> = (0..17)
        .map(|i| (((i as f64) / 16.0).powf(1.9) * 65535.0).round() as u16)
        .collect();
    let curv_256: Vec<u16> = (0..256)
        .map(|i| (((i as f64) / 255.0).powf(2.3) * 65535.0).round() as u16)
        .collect();
    let curv_1024: Vec<u16> = (0..1024)
        .map(|i| (ref_s2l((i as f64) / 1023.0) * 65535.0).round() as u16)
        .collect();
    let curv_desc: Vec<u16> = (0..17)
        .map(|i| (((16 - i) as f64) / 16.0 * 65535.0).round() as u16)
        .collect();
    let curv_cases: Vec<(&str, Vec<u16>, bool, bool)> = vec![
        ("curv_0_id", vec![], true, true),
        ("curv_1_g0", vec![0x0000], false, false),
        ("curv_1_g05", vec![0x0080], true, true),
        ("curv_1_g10", vec![0x0100], true, true),
        ("curv_1_g18", vec![0x01CC], true, true),
        ("curv_1_adobe", vec![0x0233], true, true),
        ("curv_1_g30", vec![0x0300], true, true),
        ("curv_2_id", vec![0, 65535], true, true),
        ("curv_3_odd", vec![0, 16384, 65535], true, true),
        ("curv_17", curv_17, true, true),
        ("curv_256", curv_256, true, true),
        ("curv_1024", curv_1024, true, true),
        ("curv_desc", curv_desc, false, true),
        ("curv_flat", vec![32768; 8], false, false),
        (
            "curv_nonmono",
            vec![0, 20000, 15000, 45000, 40000, 65535],
            false,
            false,
        ),
    ];
    for (name, entries, check_mox, check_rt) in curv_cases {
        let trc = tag_curv(&entries);
        let icc = build_rgb_matrix_icc(
            IccHeader::default(),
            ref_srgb_d50(),
            D50,
            [trc.clone(), trc.clone(), trc],
            &[],
        );
        let p = ColorProfile::from_icc(&icc, &budget).unwrap();
        let fwd = ColorTransform::new(&p, &lin_prof, &budget).unwrap();
        let inv = ColorTransform::new(&lin_prof, &p, &budget).unwrap();
        if check_mox {
            let err =
                max_diff_rgb_vs_mox(&icc, &lin_icc, &x_rgb, ClutInterpolation::Trilinear, perc);
            assert!(err <= 1e-3, "{name} fwd vs mox err={err}");
        }
        for &xv in &xs {
            let mut y = [0.0f32; 3];
            let mut back = [0.0f32; 3];
            fwd.apply_f32(
                &[xv, xv, xv],
                ChannelLayout::Rgb,
                &mut y,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            inv.apply_f32(
                &y,
                ChannelLayout::Rgb,
                &mut back,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            assert!(
                y.iter()
                    .chain(&back)
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
            if check_rt {
                assert!(
                    (back[0] - xv).abs() <= 2e-3,
                    "{name} rt x={xv} y={} back={}",
                    y[0],
                    back[0]
                );
            }
        }
        if name == "curv_desc" {
            let mut y = [0.0f32; 3];
            fwd.apply_f32(
                &[0.25, 0.25, 0.25],
                ChannelLayout::Rgb,
                &mut y,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            assert!((y[0] - 0.75).abs() <= 1e-4, "desc 0.25 -> {y:?}");
        }
    }
}

// ============================================================================
// 4. chad & wtpt chromatic adaptation (v2 and v4)
// ============================================================================

#[test]
fn e2e_chad_and_wtpt_chromatic_adaptation() {
    let budget = ResourceBudget::default();
    let d65 = ref_xy(0.3127, 0.3290);
    let srgb_d65 = ref_srgb_d65();
    let srgb_d50 = ref_srgb_d50();
    let chad_d65_d50 = ref_bradford(d65, D50);
    let lin_dst = ColorProfile::from_icc(&build_linear_srgb_icc(), &budget).unwrap();
    let id = tag_curv(&[]);

    // (a) Built-in v4 sRGB encodes a valid `chad` tag and D50 `wtpt`, and does not double-adapt.
    let srgb_icc = ColorProfile::srgb().to_icc_bytes().unwrap();
    let tag_count =
        u32::from_be_bytes([srgb_icc[128], srgb_icc[129], srgb_icc[130], srgb_icc[131]]) as usize;
    let mut found_chad = false;
    for i in 0..tag_count {
        let e = 132 + i * 12;
        if &srgb_icc[e..e + 4] == b"chad" {
            let off = u32::from_be_bytes(srgb_icc[e + 4..e + 8].try_into().unwrap()) as usize;
            let sz = u32::from_be_bytes(srgb_icc[e + 8..e + 12].try_into().unwrap()) as usize;
            assert_eq!(sz, 44);
            assert_eq!(&srgb_icc[off..off + 4], b"sf32");
            for (r, row) in chad_d65_d50.iter().enumerate() {
                for (c, &exp) in row.iter().enumerate() {
                    let p = off + 8 + (r * 3 + c) * 4;
                    let got = f64::from(i32::from_be_bytes(srgb_icc[p..p + 4].try_into().unwrap()))
                        / 65536.0;
                    assert!((got - exp).abs() <= 1.0 / 65536.0);
                }
            }
            found_chad = true;
        }
    }
    assert!(found_chad, "encoded sRGB profile must contain chad tag");

    // (b) v2 unadapted D65 colorants + wtpt=D65, NO chad -> Bradford-adapted to D50.
    let v2_hdr = IccHeader {
        version: 0x0240_0000,
        ..Default::default()
    };
    let v2_no_chad = build_rgb_matrix_icc(
        IccHeader {
            version: 0x0240_0000,
            ..Default::default()
        },
        srgb_d65,
        d65,
        [id.clone(), id.clone(), id.clone()],
        &[],
    );
    let p_no_chad = ColorProfile::from_icc(&v2_no_chad, &budget).unwrap();
    let x_no_chad = ColorTransform::new(&p_no_chad, &lin_dst, &budget).unwrap();
    let mut out = [0.0f32; 3];
    x_no_chad
        .apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut out,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    for c in 0..3 {
        assert!((out[c] - 0.5).abs() <= 2e-4, "v2 Bradford neutral: {out:?}");
    }

    // (c) v2 unadapted D65 colorants + wtpt=D65 + explicit Bradford chad -> neutral;
    //     explicit custom diagonal chad -> materially different (proves chad tag is applied).
    let v2_bfd_chad = build_rgb_matrix_icc(
        IccHeader {
            version: 0x0240_0000,
            ..Default::default()
        },
        srgb_d65,
        d65,
        [id.clone(), id.clone(), id.clone()],
        &[(*b"chad", tag_sf32(chad_d65_d50))],
    );
    let p_bfd = ColorProfile::from_icc(&v2_bfd_chad, &budget).unwrap();
    let mut out_bfd = [0.0f32; 3];
    ColorTransform::new(&p_bfd, &lin_dst, &budget)
        .unwrap()
        .apply_f32(
            &[0.3, 0.6, 0.2],
            ChannelLayout::Rgb,
            &mut out_bfd,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    for (c, exp) in [0.3f32, 0.6, 0.2].into_iter().enumerate() {
        assert!(
            (out_bfd[c] - exp).abs() <= 2e-4,
            "v2 explicit chad: {out_bfd:?}"
        );
    }

    let custom_chad = [[0.8, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.9]];
    let v2_custom = build_rgb_matrix_icc(
        IccHeader {
            version: 0x0240_0000,
            ..Default::default()
        },
        srgb_d65,
        d65,
        [id.clone(), id.clone(), id.clone()],
        &[(*b"chad", tag_sf32(custom_chad))],
    );
    let p_custom = ColorProfile::from_icc(&v2_custom, &budget).unwrap();
    assert!(!p_bfd.is_equivalent_to(&p_custom));
    assert!(!p_bfd.is_equivalent_to(&p_no_chad));
    let mut out_custom = [0.0f32; 3];
    ColorTransform::new(&p_custom, &lin_dst, &budget)
        .unwrap()
        .apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut out_custom,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert!(
        (out_custom[0] - 0.5).abs() > 0.1,
        "custom chad must shift output: {out_custom:?}"
    );

    // (d) v2 already-D50-adapted colorants + wtpt=D65 -> NOT double-adapted.
    let v2_adapted = build_rgb_matrix_icc(
        v2_hdr,
        srgb_d50,
        d65,
        [id.clone(), id.clone(), id.clone()],
        &[],
    );
    let p_adapted = ColorProfile::from_icc(&v2_adapted, &budget).unwrap();
    let mut out_ad = [0.0f32; 3];
    ColorTransform::new(&p_adapted, &lin_dst, &budget)
        .unwrap()
        .apply_f32(
            &[0.4, 0.5, 0.6],
            ChannelLayout::Rgb,
            &mut out_ad,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    for (c, exp) in [0.4f32, 0.5, 0.6].into_iter().enumerate() {
        assert!(
            (out_ad[c] - exp).abs() <= 2e-4,
            "v2 already-D50: {out_ad:?}"
        );
    }

    // (e) v4 vs v2 with identical tags are not falsely marked equivalent.
    let v4_same = build_rgb_matrix_icc(
        IccHeader::default(),
        srgb_d50,
        d65,
        [id.clone(), id.clone(), id],
        &[],
    );
    let p_v4 = ColorProfile::from_icc(&v4_same, &budget).unwrap();
    assert!(!p_adapted.is_equivalent_to(&p_v4));
}

// ============================================================================
// 5. A2B/B2A lut8, lut16, mAB, mBA (XYZ & Lab PCS) + tetrahedral/trilinear
// ============================================================================

#[test]
fn e2e_lut8_lut16_mab_mba_xyz_and_lab_and_interpolation() {
    let budget = ResourceBudget::default();
    let lin_srgb_icc = build_linear_srgb_icc();
    let lin_xyz_icc = build_linear_xyz_identity_icc();
    let lin_xyz = ColorProfile::from_icc(&lin_xyz_icc, &budget).unwrap();
    let srgb_d50 = ref_srgb_d50();
    let perc = (
        RenderingIntent::Perceptual,
        moxcms::RenderingIntent::Perceptual,
    );
    let corners_and_mid = vec![
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.5],
        [0.25, 0.75, 0.5],
    ];

    // Helper to build a 3^3 linear-sRGB -> PCSXYZ CLUT (with R/G slightly scaled to be non-trivial).
    let make_xyz_clut = |g: usize| -> Vec<f64> {
        let mut v = Vec::new();
        for ir in 0..g {
            for ig in 0..g {
                for ib in 0..g {
                    let r = (ir as f64) / ((g - 1) as f64);
                    let gr = (ig as f64) / ((g - 1) as f64);
                    let b = (ib as f64) / ((g - 1) as f64);
                    let xyz = ref_mv3(srgb_d50, [r * 0.8 + 0.05, gr * 0.9, b * 0.7 + 0.1]);
                    for c in xyz {
                        v.push((c * (32768.0 / 65535.0)).clamp(0.0, 1.0));
                    }
                }
            }
        }
        v
    };
    let xyz_f = make_xyz_clut(3);
    let xyz_u8: Vec<u8> = xyz_f.iter().map(|&x| (x * 255.0).round() as u8).collect();
    let xyz_u16: Vec<u16> = xyz_f
        .iter()
        .map(|&x| (x * 65535.0).round() as u16)
        .collect();

    // (a) A2B0 lut8 & lut16 XYZ PCS (including non-identity matrix on A2B RGB, ignored per §10.10).
    let bogus_mat = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.5]];
    let a2b_lut8_xyz = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut8(3, 3, 3, ID3, &id_u8_table(3), &xyz_u8, &id_u8_table(3)),
            ),
        ],
        true,
    );
    assert!(
        max_diff_rgb_vs_mox(
            &a2b_lut8_xyz,
            &lin_srgb_icc,
            &corners_and_mid,
            ClutInterpolation::Trilinear,
            perc
        ) <= 2e-3
    );
    // Non-identity input/output 1D tables on lut16 XYZ + shared A2B0/A2B1/A2B2.
    let in_tbl_16: Vec<u16> = (0..3).flat_map(|_| [0u16, 16384, 65535]).collect();
    let out_tbl_16: Vec<u16> = (0..3).flat_map(|_| [0u16, 32768, 65535]).collect();
    let l16_tag = tag_lut16(3, 3, 3, ID3, &in_tbl_16, &xyz_u16, &out_tbl_16);
    let a2b_lut16_xyz = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (*b"A2B0", l16_tag.clone()),
            (*b"A2B1", l16_tag.clone()),
            (*b"A2B2", l16_tag),
        ],
        true,
    );
    let l16_err = max_diff_rgb_vs_mox(
        &a2b_lut16_xyz,
        &lin_srgb_icc,
        &corners_and_mid,
        ClutInterpolation::Trilinear,
        perc,
    );
    assert!(l16_err <= 5e-3, "a2b_lut16_xyz vs mox err={l16_err}");
    // Exact ICC.1 check at the 3-entry input-table kink (0.5 -> 16384/65535 = 0.25).
    let mut l16_mid = [0.0f32; 3];
    ColorTransform::new(
        &ColorProfile::from_icc(&a2b_lut16_xyz, &budget).unwrap(),
        &ColorProfile::from_icc(&lin_srgb_icc, &budget).unwrap(),
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[0.5, 0.5, 0.5],
        ChannelLayout::Rgb,
        &mut l16_mid,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    for (c, exp) in [0.25f32 * 0.8 + 0.05, 0.25 * 0.9, 0.25 * 0.7 + 0.1]
        .into_iter()
        .enumerate()
    {
        assert!(
            (l16_mid[c] - exp).abs() <= 2e-4,
            "l16 exact mid: {l16_mid:?}"
        );
    }
    // Verify non-identity matrix is ignored on A2B RGB (ICC.1 §10.11).
    let a2b_bogus = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut16(3, 3, 3, bogus_mat, &in_tbl_16, &xyz_u16, &out_tbl_16),
            ),
        ],
        true,
    );
    let (mut o1, mut o2) = ([0.0f32; 3], [0.0f32; 3]);
    ColorTransform::new(
        &ColorProfile::from_icc(&a2b_lut16_xyz, &budget).unwrap(),
        &lin_xyz,
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[0.8, 0.2, 0.4],
        ChannelLayout::Rgb,
        &mut o1,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    ColorTransform::new(
        &ColorProfile::from_icc(&a2b_bogus, &budget).unwrap(),
        &lin_xyz,
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[0.8, 0.2, 0.4],
        ChannelLayout::Rgb,
        &mut o2,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert_eq!(o1, o2);

    // (b) A2B0 lut8 (v4-scale Lab) & lut16 (legacy v2 0xFF00/0x8000 Lab) vs moxcms.
    let make_lab_clut = |g: usize, v2_16: bool| -> Vec<u16> {
        let mut v = Vec::new();
        for ir in 0..g {
            for ig in 0..g {
                for ib in 0..g {
                    let xyz = ref_mv3(
                        srgb_d50,
                        [
                            (ir as f64) / ((g - 1) as f64),
                            (ig as f64) / ((g - 1) as f64),
                            (ib as f64) / ((g - 1) as f64),
                        ],
                    );
                    let lab = ref_xyz_to_lab(xyz);
                    if v2_16 {
                        v.push((lab[0].clamp(0.0, 100.0) * 652.8).round() as u16);
                        v.push(((lab[1] + 128.0).clamp(0.0, 255.0) * 256.0).round() as u16);
                        v.push(((lab[2] + 128.0).clamp(0.0, 255.0) * 256.0).round() as u16);
                    } else {
                        v.push((lab[0].clamp(0.0, 100.0) / 100.0 * 65535.0).round() as u16);
                        v.push(
                            ((lab[1] + 128.0).clamp(0.0, 255.0) / 255.0 * 65535.0).round() as u16,
                        );
                        v.push(
                            ((lab[2] + 128.0).clamp(0.0, 255.0) / 255.0 * 65535.0).round() as u16,
                        );
                    }
                }
            }
        }
        v
    };
    let lab_v2_u16 = make_lab_clut(3, true);
    let lab_v4_u16 = make_lab_clut(3, false);
    let lab_u8: Vec<u8> = lab_v4_u16
        .iter()
        .map(|&v| ((f64::from(v) / 65535.0) * 255.0).round() as u8)
        .collect();
    let lab_hdr = || IccHeader {
        pcs: *b"Lab ",
        ..Default::default()
    };

    let a2b_lut8_lab = build_icc(
        lab_hdr(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut8(3, 3, 3, ID3, &id_u8_table(3), &lab_u8, &id_u8_table(3)),
            ),
        ],
        true,
    );
    let a2b_lut16_lab = build_icc(
        lab_hdr(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut16(
                    3,
                    3,
                    3,
                    ID3,
                    &id_u16_table(3),
                    &lab_v2_u16,
                    &id_u16_table(3),
                ),
            ),
        ],
        true,
    );
    assert!(
        max_diff_rgb_vs_mox(
            &a2b_lut8_lab,
            &lin_srgb_icc,
            &corners_and_mid,
            ClutInterpolation::Trilinear,
            perc
        ) <= 3e-3
    );
    // ICC.1:2022 §10.11 mandates legacy v2 16-bit Lab encoding (0xFF00/0x8000) for lut16Type
    // regardless of header version. Compare v2 header vs moxcms (moxcms 0.8.1 keys on header
    // version) and verify v4-header lut16Type yields exact white [1, 1, 1] per ICC.1 §10.11.
    let mut a2b_lut16_lab_v2 = a2b_lut16_lab.clone();
    a2b_lut16_lab_v2[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    let l16_lab_v2_err = max_diff_rgb_vs_mox(
        &a2b_lut16_lab_v2,
        &lin_srgb_icc,
        &corners_and_mid,
        ClutInterpolation::Trilinear,
        perc,
    );
    assert!(
        l16_lab_v2_err <= 3e-3,
        "a2b_lut16_lab v2 vs mox err={l16_lab_v2_err}"
    );
    let mut l16_v4_white = [0.0f32; 3];
    ColorTransform::new(
        &ColorProfile::from_icc(&a2b_lut16_lab, &budget).unwrap(),
        &ColorProfile::from_icc(&lin_srgb_icc, &budget).unwrap(),
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[1.0, 1.0, 1.0],
        ChannelLayout::Rgb,
        &mut l16_v4_white,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    for c in l16_v4_white {
        assert!(
            (c - 1.0).abs() <= 2e-4,
            "v4 lut16 Lab white: {l16_v4_white:?}"
        );
    }

    // (c) B2A0 lut16 XYZ with non-identity pre_matrix (MUST be applied per ICC.1 §10.11).
    let mut id_clut_2 = Vec::new();
    for ir in 0..2u16 {
        for ig in 0..2u16 {
            for ib in 0..2u16 {
                id_clut_2.extend_from_slice(&[ir * 65535, ig * 65535, ib * 65535]);
            }
        }
    }
    let swap_xy = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let b2a_lut16_xyz = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"B2A0",
                tag_lut16(
                    3,
                    3,
                    2,
                    swap_xy,
                    &id_u16_table(3),
                    &id_clut_2,
                    &id_u16_table(3),
                ),
            ),
        ],
        true,
    );
    let mut swapped = [0.0f32; 3];
    ColorTransform::new(
        &lin_xyz,
        &ColorProfile::from_icc(&b2a_lut16_xyz, &budget).unwrap(),
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[0.2, 0.6, 0.4],
        ChannelLayout::Rgb,
        &mut swapped,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    let k = 32768.0f32 / 65535.0;
    assert!((swapped[0] - 0.6 * k).abs() <= 1e-4, "{swapped:?}");
    assert!((swapped[1] - 0.2 * k).abs() <= 1e-4, "{swapped:?}");
    assert!((swapped[2] - 0.4 * k).abs() <= 1e-4, "{swapped:?}");

    // (d) B2A0 lut8 & lut16 Lab, plus Lab LUT -> Lab LUT v2<->v4 direct scaling.
    let id_clut_2_u8: Vec<u8> = id_clut_2.iter().map(|&v| (v >> 8) as u8).collect();
    let b2a_lut8_lab = build_icc(
        lab_hdr(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"B2A0",
                tag_lut8(
                    3,
                    3,
                    2,
                    ID3,
                    &id_u8_table(3),
                    &id_clut_2_u8,
                    &id_u8_table(3),
                ),
            ),
        ],
        true,
    );
    let b2a_lut16_lab = build_icc(
        lab_hdr(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"B2A0",
                tag_lut16(3, 3, 2, ID3, &id_u16_table(3), &id_clut_2, &id_u16_table(3)),
            ),
        ],
        true,
    );
    // White (L*=100, a*=0, b*=0) through v2 lut16 -> v4 lut8 gives (1.0, 128/255, 128/255).
    let mut lab_out = [0.0f32; 3];
    ColorTransform::new(
        &ColorProfile::from_icc(&a2b_lut16_lab, &budget).unwrap(),
        &ColorProfile::from_icc(&b2a_lut8_lab, &budget).unwrap(),
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[1.0, 1.0, 1.0],
        ChannelLayout::Rgb,
        &mut lab_out,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert!((lab_out[0] - 1.0).abs() <= 1e-4, "{lab_out:?}");
    assert!((lab_out[1] - 128.0 / 255.0).abs() <= 1e-4, "{lab_out:?}");
    // And v4 lut8 -> v2 lut16 gives (0xFF00/0xFFFF, 0x8000/0xFFFF, 0x8000/0xFFFF).
    ColorTransform::new(
        &ColorProfile::from_icc(&a2b_lut8_lab, &budget).unwrap(),
        &ColorProfile::from_icc(&b2a_lut16_lab, &budget).unwrap(),
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[1.0, 1.0, 1.0],
        ChannelLayout::Rgb,
        &mut lab_out,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert!(
        (lab_out[0] - 65280.0 / 65535.0).abs() <= 1e-4,
        "{lab_out:?}"
    );
    assert!(
        (lab_out[1] - 32768.0 / 65535.0).abs() <= 1e-4,
        "{lab_out:?}"
    );

    // (e) mAB all 4 valid combinations (B, M-Mat-B, A-CLUT-B, A-CLUT-M-Mat-B) + odd-len curv padding
    //     + non-uniform 3x4x5 u8 & u16 CLUT + shared M/B curve offset + v4 Lab PCS.
    let id3_c = vec![tag_curv(&[]), tag_curv(&[]), tag_curv(&[])];
    let odd_c = vec![
        tag_curv(&[0, 32768, 65535]), // 18 B -> padded to 20 B
        tag_para(0, &[1.0]),          // 16 B
        tag_curv(&[0x0100]),          // 14 B -> padded to 16 B
    ];
    let mat_bias = (
        [[0.4, 0.0, 0.0], [0.0, 0.45, 0.0], [0.0, 0.0, 0.35]],
        [0.02, 0.01, 0.03],
    );
    let mut nu_u8 = Vec::new();
    let mut nu_u16 = Vec::new();
    for ir in 0..3 {
        for ig in 0..4 {
            for ib in 0..5 {
                let (r, g, b) = (ir as f64 / 2.0, ig as f64 / 3.0, ib as f64 / 4.0);
                for v in [r * 0.5, g * 0.5, b * 0.5] {
                    nu_u8.push((v * 255.0).round() as u8);
                    nu_u16.push((v * 65535.0).round() as u16);
                }
            }
        }
    }
    let nu_u16_be = u16_to_be_bytes(&nu_u16);
    let lab_v4_be = u16_to_be_bytes(&lab_v4_u16);

    let mab_variants = [
        (
            "mAB_B",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mAB ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &odd_c,
                matrix: None,
                m_curves: None,
                clut: None,
                a_curves: None,
                share_m_with_b: false,
            }),
        ),
        (
            "mAB_MMB_shared",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mAB ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &odd_c,
                matrix: Some(mat_bias),
                m_curves: None,
                clut: None,
                a_curves: None,
                share_m_with_b: true,
            }),
        ),
        (
            "mAB_ACB_u8",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mAB ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: None,
                m_curves: None,
                clut: Some((&[3, 4, 5], 1, &nu_u8)),
                a_curves: Some(&odd_c),
                share_m_with_b: false,
            }),
        ),
        (
            "mAB_ACMMB_u16",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mAB ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: Some(mat_bias),
                m_curves: Some(&odd_c),
                clut: Some((&[3, 4, 5], 2, &nu_u16_be)),
                a_curves: Some(&odd_c),
                share_m_with_b: false,
            }),
        ),
        (
            "mAB_Lab_v4",
            lab_hdr(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mAB ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: None,
                m_curves: None,
                clut: Some((&[3, 3, 3], 2, &lab_v4_be)),
                a_curves: Some(&id3_c),
                share_m_with_b: false,
            }),
        ),
    ];
    let mab_samples = vec![
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.5, 0.25, 0.125],
        [0.4, 0.3, 0.2],
    ];
    for (name, hdr, tag) in mab_variants {
        let icc = build_icc(hdr, &[(*b"wtpt", tag_xyz(D50)), (*b"A2B0", tag)], true);
        let err = max_diff_rgb_vs_mox(
            &icc,
            &lin_xyz_icc,
            &mab_samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(err <= 6e-3, "{name} vs mox err={err}");
        if name == "mAB_B" {
            let mut got = [0.0f32; 3];
            ColorTransform::new(
                &ColorProfile::from_icc(&icc, &budget).unwrap(),
                &lin_xyz,
                &budget,
            )
            .unwrap()
            .apply_f32(
                &[0.25, 0.3, 0.4],
                ChannelLayout::Rgb,
                &mut got,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            let s = 65535.0f32 / 32768.0;
            for (c, exp) in [0.25 * s, 0.3 * s, 0.4 * s].into_iter().enumerate() {
                assert!((got[c] - exp).abs() <= 1e-4, "mAB_B exact: {got:?}");
            }
        }
    }

    // (f) mBA all 4 valid combinations (B, B-Mat-M, B-CLUT-A, B-Mat-M-CLUT-A).
    let id_clut_be = u16_to_be_bytes(&id_clut_2);
    let mba_variants = [
        (
            "mBA_B",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mBA ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &odd_c,
                matrix: None,
                m_curves: None,
                clut: None,
                a_curves: None,
                share_m_with_b: false,
            }),
        ),
        (
            "mBA_BMM",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mBA ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: Some(mat_bias),
                m_curves: Some(&odd_c),
                clut: None,
                a_curves: None,
                share_m_with_b: false,
            }),
        ),
        (
            "mBA_BCA_u8",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mBA ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: None,
                m_curves: None,
                clut: Some((&[3, 4, 5], 1, &nu_u8)),
                a_curves: Some(&odd_c),
                share_m_with_b: false,
            }),
        ),
        (
            "mBA_BMMCA_u16",
            IccHeader::default(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mBA ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: Some(mat_bias),
                m_curves: Some(&odd_c),
                clut: Some((&[2, 2, 2], 2, &id_clut_be)),
                a_curves: Some(&id3_c),
                share_m_with_b: false,
            }),
        ),
        (
            "mBA_Lab_v4",
            lab_hdr(),
            tag_multi_lut(MultiLutSpec {
                sig: *b"mBA ",
                in_ch: 3,
                out_ch: 3,
                b_curves: &id3_c,
                matrix: None,
                m_curves: None,
                clut: Some((&[2, 2, 2], 2, &id_clut_be)),
                a_curves: Some(&id3_c),
                share_m_with_b: false,
            }),
        ),
    ];
    for (name, hdr, tag) in mba_variants {
        let icc = build_icc(hdr, &[(*b"wtpt", tag_xyz(D50)), (*b"B2A0", tag)], true);
        let err = max_diff_rgb_vs_mox(
            &lin_xyz_icc,
            &icc,
            &mab_samples,
            ClutInterpolation::Trilinear,
            perc,
        );
        assert!(err <= 6e-3, "{name} vs mox err={err}");
    }

    // (g) Gray 1D A2B0/B2A0 LUTs and degenerate grid_points = 1 CLUT.
    let g_a2b = build_icc(
        IccHeader {
            space: *b"GRAY",
            ..Default::default()
        },
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut16(
                    1,
                    3,
                    2,
                    ID3,
                    &[0, 65535],
                    &[0, 0, 0, 32768, 32768, 32768],
                    &id_u16_table(3),
                ),
            ),
        ],
        true,
    );
    let mut g_out = [0.0f32; 3];
    ColorTransform::new(
        &ColorProfile::from_icc(&g_a2b, &budget).unwrap(),
        &lin_xyz,
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[0.5],
        ChannelLayout::Gray,
        &mut g_out,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    for c in g_out {
        assert!((c - 0.5).abs() <= 1e-4, "gray 1D LUT: {g_out:?}");
    }
    let g_b2a_clut = [0u16, 0, 65535, 65535, 0, 0, 65535, 65535]; // output = Y_norm
    let g_b2a = build_icc(
        IccHeader {
            space: *b"GRAY",
            ..Default::default()
        },
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"B2A0",
                tag_lut16(3, 1, 2, ID3, &id_u16_table(3), &g_b2a_clut, &[0, 65535]),
            ),
        ],
        true,
    );
    let mut gg_out = [0.0f32; 1];
    ColorTransform::new(
        &ColorProfile::from_icc(&g_a2b, &budget).unwrap(),
        &ColorProfile::from_icc(&g_b2a, &budget).unwrap(),
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[1.0],
        ChannelLayout::Gray,
        &mut gg_out,
        ChannelLayout::Gray,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert!((gg_out[0] - k).abs() <= 1e-4, "gray->gray LUT: {gg_out:?}");

    let grid1 = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut16(
                    3,
                    3,
                    1,
                    ID3,
                    &id_u16_table(3),
                    &[16384, 8192, 24576],
                    &id_u16_table(3),
                ),
            ),
        ],
        true,
    );
    let mut g1_out = [0.0f32; 3];
    ColorTransform::new(
        &ColorProfile::from_icc(&grid1, &budget).unwrap(),
        &lin_xyz,
        &budget,
    )
    .unwrap()
    .apply_f32(
        &[0.3, 0.7, 0.9],
        ChannelLayout::Rgb,
        &mut g1_out,
        ChannelLayout::Rgb,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert!(
        (g1_out[0] - 0.5).abs() <= 1e-4
            && (g1_out[1] - 0.25).abs() <= 1e-4
            && (g1_out[2] - 0.75).abs() <= 1e-4
    );

    // (h) Tetrahedral vs Trilinear across all 6 Kuhn simplices on a 2x2x2 cube whose corners
    //     are distinct (encoded as XYZ in [0, 1], i.e. u16 = val * 32768).
    let corners: [f32; 8] = [0.0, 0.1, 0.2, 0.35, 0.4, 0.55, 0.7, 0.8]; // indexed by (x<<2)|(y<<1)|z
    let mut cube_u16 = Vec::new();
    for &v in &corners {
        let q = (v * 32768.0).round() as u16;
        cube_u16.extend_from_slice(&[q, q, q]);
    }
    let cube_icc = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"A2B0",
                tag_lut16(3, 3, 2, ID3, &id_u16_table(3), &cube_u16, &id_u16_table(3)),
            ),
        ],
        true,
    );
    let cube_p = ColorProfile::from_icc(&cube_icc, &budget).unwrap();
    let x_tet = ColorTransform::new_with_options(
        &cube_p,
        &lin_xyz,
        ColorTransformOptions {
            rendering_intent: RenderingIntent::Perceptual,
            interpolation: ClutInterpolation::Tetrahedral,
        },
        &budget,
    )
    .unwrap();
    let x_tri = ColorTransform::new_with_options(
        &cube_p,
        &lin_xyz,
        ColorTransformOptions {
            rendering_intent: RenderingIntent::Perceptual,
            interpolation: ClutInterpolation::Trilinear,
        },
        &budget,
    )
    .unwrap();
    let (a, b, c) = (0.7f32, 0.4f32, 0.1f32);
    let simplices = [
        ([a, b, c], 0b100, 0b110),
        ([a, c, b], 0b100, 0b101),
        ([b, c, a], 0b001, 0b101),
        ([b, a, c], 0b010, 0b110),
        ([c, a, b], 0b010, 0b011),
        ([c, b, a], 0b001, 0b011),
    ];
    for (pt, i1, i2) in simplices {
        let exp_tet =
            (1.0 - a) * corners[0] + (a - b) * corners[i1] + (b - c) * corners[i2] + c * corners[7];
        let [dx, dy, dz] = pt;
        let mut exp_tri = 0.0f32;
        for (idx, &cv) in corners.iter().enumerate() {
            let wx = if idx & 4 != 0 { dx } else { 1.0 - dx };
            let wy = if idx & 2 != 0 { dy } else { 1.0 - dy };
            let wz = if idx & 1 != 0 { dz } else { 1.0 - dz };
            exp_tri += wx * wy * wz * cv;
        }
        let (mut gt, mut gl) = ([0.0f32; 3], [0.0f32; 3]);
        x_tet
            .apply_f32(
                &pt,
                ChannelLayout::Rgb,
                &mut gt,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
        x_tri
            .apply_f32(
                &pt,
                ChannelLayout::Rgb,
                &mut gl,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
        assert!(
            (gt[0] - exp_tet).abs() <= 1e-4,
            "tet {pt:?}: {} vs {exp_tet}",
            gt[0]
        );
        assert!(
            (gl[0] - exp_tri).abs() <= 1e-4,
            "tri {pt:?}: {} vs {exp_tri}",
            gl[0]
        );
    }
    // At (0.5, 0.5, 0.5), tetrahedral = 0.5*(0 + 0.8) = 0.4, trilinear = mean(corners) = 0.3875.
    let (mut gt, mut gl) = ([0.0f32; 3], [0.0f32; 3]);
    x_tet
        .apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut gt,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    x_tri
        .apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut gl,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert!((gt[0] - 0.4).abs() <= 1e-4);
    assert!((gl[0] - 0.3875).abs() <= 1e-4);
}

// ============================================================================
// 6. CMYK -> RGB LUT transforms (lut8, lut16, mAB; XYZ & Lab; U8/U16/F32)
// ============================================================================

#[test]
fn e2e_cmyk_to_rgb_lut_transforms() {
    let budget = ResourceBudget::default();
    let srgb_d50 = ref_srgb_d50();
    let srgb = ColorProfile::srgb();
    let srgb_icc = srgb.to_icc_bytes().unwrap();
    let srgb_mox = moxcms::ColorProfile::new_from_slice(&srgb_icc).unwrap();

    let build_cmyk_clut = |grid: [usize; 4], is_lab: bool, v2_lab: bool| -> Vec<u16> {
        let mut out = Vec::new();
        for ic in 0..grid[0] {
            for im in 0..grid[1] {
                for iy in 0..grid[2] {
                    for ik in 0..grid[3] {
                        let c = ic as f64 / (grid[0] - 1) as f64;
                        let m = im as f64 / (grid[1] - 1) as f64;
                        let y = iy as f64 / (grid[2] - 1) as f64;
                        let k = ik as f64 / (grid[3] - 1) as f64;
                        let rgb = [
                            (1.0 - c) * (1.0 - k),
                            (1.0 - m) * (1.0 - k),
                            (1.0 - y) * (1.0 - k),
                        ];
                        let xyz = ref_mv3(srgb_d50, rgb);
                        if is_lab {
                            let lab = ref_xyz_to_lab(xyz);
                            if v2_lab {
                                out.push((lab[0].clamp(0.0, 100.0) * 652.8).round() as u16);
                                out.push(
                                    ((lab[1] + 128.0).clamp(0.0, 255.0) * 256.0).round() as u16
                                );
                                out.push(
                                    ((lab[2] + 128.0).clamp(0.0, 255.0) * 256.0).round() as u16
                                );
                            } else {
                                out.push(
                                    (lab[0].clamp(0.0, 100.0) / 100.0 * 65535.0).round() as u16
                                );
                                out.push(
                                    ((lab[1] + 128.0).clamp(0.0, 255.0) / 255.0 * 65535.0).round()
                                        as u16,
                                );
                                out.push(
                                    ((lab[2] + 128.0).clamp(0.0, 255.0) / 255.0 * 65535.0).round()
                                        as u16,
                                );
                            }
                        } else {
                            for v in xyz {
                                out.push((v * 32768.0).clamp(0.0, 65535.0).round() as u16);
                            }
                        }
                    }
                }
            }
        }
        out
    };

    let c_xyz_3 = build_cmyk_clut([3, 3, 3, 3], false, false);
    let c_xyz_3_u8: Vec<u8> = c_xyz_3
        .iter()
        .map(|&v| (f64::from(v) / 65535.0 * 255.0).round() as u8)
        .collect();
    let c_lab_v2 = build_cmyk_clut([3, 3, 3, 3], true, true);
    let c_lab_v4_3_be = u16_to_be_bytes(&build_cmyk_clut([3, 3, 3, 3], true, false));
    let c_lab_v4_nu = build_cmyk_clut([3, 3, 4, 2], true, false);
    let c_lab_v4_be = u16_to_be_bytes(&c_lab_v4_nu);
    let c_xyz_nu_u8: Vec<u8> = build_cmyk_clut([3, 3, 4, 2], false, false)
        .into_iter()
        .map(|v| (f64::from(v) / 65535.0 * 255.0).round() as u8)
        .collect();
    let id3_c = vec![tag_curv(&[]); 3];
    let id4_c = vec![tag_curv(&[]); 4];

    let cmyk_hdr = |pcs: [u8; 4], version: u32| IccHeader {
        version,
        class: *b"prtr",
        space: *b"CMYK",
        pcs,
        intent: 0,
    };

    let cases = [
        (
            "cmyk_lut8_xyz",
            build_icc(
                cmyk_hdr(*b"XYZ ", 0x0220_0000),
                &[
                    (*b"wtpt", tag_xyz(D50)),
                    (
                        *b"A2B0",
                        tag_lut8(4, 3, 3, ID3, &id_u8_table(4), &c_xyz_3_u8, &id_u8_table(3)),
                    ),
                ],
                true,
            ),
        ),
        (
            "cmyk_lut16_xyz",
            build_icc(
                cmyk_hdr(*b"XYZ ", 0x0420_0000),
                &[
                    (*b"wtpt", tag_xyz(D50)),
                    (
                        *b"A2B0",
                        tag_lut16(4, 3, 3, ID3, &id_u16_table(4), &c_xyz_3, &id_u16_table(3)),
                    ),
                ],
                true,
            ),
        ),
        (
            "cmyk_lut16_lab_v2",
            build_icc(
                cmyk_hdr(*b"Lab ", 0x0220_0000),
                &[
                    (*b"wtpt", tag_xyz(D50)),
                    (
                        *b"A2B0",
                        tag_lut16(4, 3, 3, ID3, &id_u16_table(4), &c_lab_v2, &id_u16_table(3)),
                    ),
                ],
                true,
            ),
        ),
        (
            "cmyk_mab_lab_v4_u16",
            build_icc(
                cmyk_hdr(*b"Lab ", 0x0440_0000),
                &[
                    (*b"wtpt", tag_xyz(D50)),
                    (
                        *b"A2B0",
                        tag_multi_lut(MultiLutSpec {
                            sig: *b"mAB ",
                            in_ch: 4,
                            out_ch: 3,
                            b_curves: &id3_c,
                            matrix: None,
                            m_curves: None,
                            clut: Some((&[3, 3, 3, 3], 2, &c_lab_v4_3_be)),
                            a_curves: Some(&id4_c),
                            share_m_with_b: false,
                        }),
                    ),
                ],
                true,
            ),
        ),
        (
            "cmyk_mab_xyz_u8",
            build_icc(
                cmyk_hdr(*b"XYZ ", 0x0440_0000),
                &[
                    (*b"wtpt", tag_xyz(D50)),
                    (
                        *b"A2B0",
                        tag_multi_lut(MultiLutSpec {
                            sig: *b"mAB ",
                            in_ch: 4,
                            out_ch: 3,
                            b_curves: &id3_c,
                            matrix: None,
                            m_curves: None,
                            clut: Some((&[3, 3, 3, 3], 1, &c_xyz_3_u8)),
                            a_curves: Some(&id4_c),
                            share_m_with_b: false,
                        }),
                    ),
                ],
                true,
            ),
        ),
    ];

    // Non-uniform 4D [3, 3, 4, 2] mAB CLUTs verified against exact ICC.1 grid-node values
    // (moxcms 0.8.1 rejects non-uniform 4D mAB CLUTs with MalformedClut).
    for (name, pcs, prec, raw, tol) in [
        (
            "cmyk_mab_nu_lab_u16",
            *b"Lab ",
            2u8,
            c_lab_v4_be.as_slice(),
            1e-3f32,
        ),
        (
            "cmyk_mab_nu_xyz_u8",
            *b"XYZ ",
            1u8,
            c_xyz_nu_u8.as_slice(),
            4e-2f32,
        ),
    ] {
        let icc = build_icc(
            cmyk_hdr(pcs, 0x0440_0000),
            &[
                (*b"wtpt", tag_xyz(D50)),
                (
                    *b"A2B0",
                    tag_multi_lut(MultiLutSpec {
                        sig: *b"mAB ",
                        in_ch: 4,
                        out_ch: 3,
                        b_curves: &id3_c,
                        matrix: None,
                        m_curves: None,
                        clut: Some((&[3, 3, 4, 2], prec, raw)),
                        a_curves: Some(&id4_c),
                        share_m_with_b: false,
                    }),
                ),
            ],
            true,
        );
        let p = ColorProfile::from_icc(&icc, &budget).unwrap();
        let x = ColorTransform::new(&p, &srgb, &budget).unwrap();
        for pt in [
            [0.0f32, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0 / 3.0, 0.0],
            [0.0, 0.0, 2.0 / 3.0, 0.0],
            [0.5, 1.0, 1.0 / 3.0, 0.0],
            [0.5, 0.5, 2.0 / 3.0, 1.0],
        ] {
            let mut got = [0.0f32; 3];
            x.apply_f32(
                &pt,
                ChannelLayout::Cmyk,
                &mut got,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
            let k = 1.0 - f64::from(pt[3]);
            let exp = [
                ref_l2s((1.0 - f64::from(pt[0])) * k) as f32,
                ref_l2s((1.0 - f64::from(pt[1])) * k) as f32,
                ref_l2s((1.0 - f64::from(pt[2])) * k) as f32,
            ];
            for c in 0..3 {
                assert!(
                    (got[c] - exp[c]).abs() <= tol,
                    "{name} {pt:?} ch {c}: got {} exp {}",
                    got[c],
                    exp[c]
                );
            }
        }
    }

    let cmyk_pts: Vec<[f32; 4]> = vec![
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 0.5, 0.0],
        [0.5, 0.25, 0.0, 0.5],
    ];
    let flat: Vec<f32> = cmyk_pts.iter().copied().flatten().collect();

    for (name, icc) in &cases {
        let op = ColorProfile::from_icc(icc, &budget).unwrap();
        assert_eq!(op.color_space(), ProfileColorSpace::Cmyk);
        let mp = moxcms::ColorProfile::new_from_slice(icc).unwrap();
        let xm = mp
            .create_transform_f32(
                moxcms::Layout::Rgba,
                &srgb_mox,
                moxcms::Layout::Rgb,
                mox_fp_opts(moxcms::RenderingIntent::Perceptual),
            )
            .unwrap();
        let mut mo = vec![0.0f32; cmyk_pts.len() * 3];
        xm.transform(&flat, &mut mo).unwrap();

        let xo_tri = ColorTransform::new_with_options(
            &op,
            &srgb,
            ColorTransformOptions {
                rendering_intent: RenderingIntent::Perceptual,
                interpolation: ClutInterpolation::Trilinear,
            },
            &budget,
        )
        .unwrap();
        let mut oo = vec![0.0f32; cmyk_pts.len() * 3];
        xo_tri
            .apply_f32(
                &flat,
                ChannelLayout::Cmyk,
                &mut oo,
                ChannelLayout::Rgb,
                AlphaMode::Opaque,
            )
            .unwrap();
        // Corners (first 5) match tightly; off-grid points allow moxcms's 4D resampling grid.
        for i in 0..cmyk_pts.len() {
            let tol = if i < 5 { 2e-3 } else { 1.5e-2 };
            for c in 0..3 {
                let e = (oo[i * 3 + c] - mo[i * 3 + c]).abs();
                assert!(
                    e <= tol,
                    "{name} pt {i} ch {c}: ours={} mox={} err={e}",
                    oo[i * 3 + c],
                    mo[i * 3 + c]
                );
            }
        }

        // Tetrahedral also runs cleanly and agrees on corners; RGBA adds opaque alpha across U8/U16/F32.
        let xo_tet = ColorTransform::new(&op, &srgb, &budget).unwrap();
        let mut rgba_f = [0.0f32; 4];
        xo_tet
            .apply_f32(
                &[0.0, 0.0, 0.0, 0.0],
                ChannelLayout::Cmyk,
                &mut rgba_f,
                ChannelLayout::Rgba,
                AlphaMode::Opaque,
            )
            .unwrap();
        assert_eq!(rgba_f[3], 1.0);
        assert!(
            rgba_f[0] > 0.98 && rgba_f[1] > 0.98 && rgba_f[2] > 0.98,
            "{name} white {rgba_f:?}"
        );

        let mut rgba_8 = [0u8; 4];
        xo_tet
            .apply_u8(
                &[0, 0, 0, 255],
                ChannelLayout::Cmyk,
                &mut rgba_8,
                ChannelLayout::Rgba,
                AlphaMode::Opaque,
            )
            .unwrap();
        assert_eq!(rgba_8[3], 255);
        assert!(
            rgba_8[0] <= 2 && rgba_8[1] <= 2 && rgba_8[2] <= 2,
            "{name} black {rgba_8:?}"
        );

        let mut rgba_16 = [0u16; 4];
        xo_tet
            .apply_u16(
                &[0, 65535, 65535, 0],
                ChannelLayout::Cmyk,
                &mut rgba_16,
                ChannelLayout::Rgba,
                AlphaMode::Opaque,
            )
            .unwrap();
        assert_eq!(rgba_16[3], 65535);
        assert!(rgba_16[0] > 64000, "{name} red {rgba_16:?}");
    }

    // CMYK identity, plan_output_spec, and error paths.
    let cmyk_p = ColorProfile::from_icc(&cases[1].1, &budget).unwrap();
    let id_x = ColorTransform::new(&cmyk_p, &cmyk_p, &budget).unwrap();
    assert!(id_x.is_identity());
    let mut id_out = [0u8; 4];
    id_x.apply_u8(
        &[10, 20, 30, 40],
        ChannelLayout::Cmyk,
        &mut id_out,
        ChannelLayout::Cmyk,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert_eq!(id_out, [10, 20, 30, 40]);

    let cmyk_fmt =
        PixelFormat::new(ChannelLayout::Cmyk, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut cmyk_spec = ImageSpec::new(1, 1, cmyk_fmt).unwrap();
    cmyk_spec.color.icc_profile = Some(Arc::from(cases[1].1.as_slice()));
    let planned = ColorTransform::plan_output_spec(&cmyk_spec, &cmyk_p, &srgb, &budget).unwrap();
    assert_eq!(planned.format.layout, ChannelLayout::Rgb);

    let mut px = [[0.1f32, 0.2, 0.3, 0.4]];
    assert!(matches!(
        apply_color_op_rgba_f32(&cmyk_spec, &mut px, &ColorOp::ConvertToSrgb, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let x = ColorTransform::new(&cmyk_p, &srgb, &budget).unwrap();
    assert!(matches!(
        x.apply_rgba_f32_in_place(&mut px, AlphaMode::Opaque),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        x.apply_f32(
            &[0.0; 3],
            ChannelLayout::Rgb,
            &mut [0.0; 3],
            ChannelLayout::Rgb,
            AlphaMode::Opaque
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        ColorTransform::new(&srgb, &cmyk_p, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // CMYK with B2A0 only (no A2B*) parses, then fails CMYK->RGB compile cleanly.
    let b2a_only = build_icc(
        cmyk_hdr(*b"XYZ ", 0x0420_0000),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (
                *b"B2A0",
                tag_lut16(
                    3,
                    4,
                    2,
                    ID3,
                    &id_u16_table(3),
                    &[0u16; 8 * 4],
                    &id_u16_table(4),
                ),
            ),
        ],
        true,
    );
    let b2a_p = ColorProfile::from_icc(&b2a_only, &budget).unwrap();
    assert!(matches!(
        ColorTransform::new(&b2a_p, &srgb, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
}

// ============================================================================
// 7. All 4 rendering intents, fallback order, and AbsoluteColorimetric scaling
// ============================================================================

#[test]
fn e2e_all_four_rendering_intents() {
    let budget = ResourceBudget::default();
    let lin_xyz_icc = build_linear_xyz_identity_icc();
    let lin_xyz = ColorProfile::from_icc(&lin_xyz_icc, &budget).unwrap();

    let const_lut = |xyz: [f64; 3]| -> Vec<u8> {
        let q = [
            (xyz[0] * 32768.0).round() as u16,
            (xyz[1] * 32768.0).round() as u16,
            (xyz[2] * 32768.0).round() as u16,
        ];
        let clut: Vec<u16> = (0..8).flat_map(|_| q).collect();
        tag_lut16(3, 3, 2, ID3, &id_u16_table(3), &clut, &id_u16_table(3))
    };

    let warm_wp = [0.9642 * 0.8, 0.9, 0.8249 * 0.5];
    let multi_intent_icc = build_icc(
        IccHeader {
            intent: 2,
            ..Default::default()
        },
        &[
            (*b"wtpt", tag_xyz(warm_wp)),
            (*b"A2B0", const_lut([0.8, 0.1, 0.1])),
            (*b"A2B1", const_lut([0.2, 0.6, 0.4])),
            (*b"A2B2", const_lut([0.1, 0.2, 0.9])),
        ],
        false,
    );
    let mp = ColorProfile::from_icc(&multi_intent_icc, &budget).unwrap();
    assert_eq!(mp.rendering_intent(), RenderingIntent::Saturation);

    for (intent, mox_intent, expected) in [
        (
            RenderingIntent::Perceptual,
            Some(moxcms::RenderingIntent::Perceptual),
            [0.8f32, 0.1, 0.1],
        ),
        (
            RenderingIntent::RelativeColorimetric,
            Some(moxcms::RenderingIntent::RelativeColorimetric),
            [0.2, 0.6, 0.4],
        ),
        (
            RenderingIntent::Saturation,
            Some(moxcms::RenderingIntent::Saturation),
            [0.1, 0.2, 0.9],
        ),
        // ICC.1 §6.3.2.2: A2B1 scaled by wtpt_src / wtpt_dst = (0.8, 0.9, 0.5).
        (
            RenderingIntent::AbsoluteColorimetric,
            None,
            [0.2 * 0.8, 0.6 * 0.9, 0.4 * 0.5],
        ),
    ] {
        let opts = ColorTransformOptions {
            rendering_intent: intent,
            interpolation: ClutInterpolation::Tetrahedral,
        };
        let x = ColorTransform::new_with_options(&mp, &lin_xyz, opts, &budget).unwrap();
        assert_eq!(x.options(), opts);
        let mut out = [0.0f32; 3];
        x.apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut out,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
        for c in 0..3 {
            assert!(
                (out[c] - expected[c]).abs() <= 2e-4,
                "{intent:?} ch {c}: {out:?} vs {expected:?}"
            );
        }
        if let Some(mi) = mox_intent {
            let err = max_diff_rgb_vs_mox(
                &multi_intent_icc,
                &lin_xyz_icc,
                &[[0.5, 0.5, 0.5]],
                ClutInterpolation::Trilinear,
                (intent, mi),
            );
            assert!(err <= 2e-3, "{intent:?} vs mox err={err}");
        }
    }

    // Fallback when only A2B2 is present: all intents still succeed via A2B2.
    let only_a2b2 = build_icc(
        IccHeader::default(),
        &[
            (*b"wtpt", tag_xyz(D50)),
            (*b"A2B2", const_lut([0.3, 0.4, 0.5])),
        ],
        false,
    );
    let p2 = ColorProfile::from_icc(&only_a2b2, &budget).unwrap();
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ] {
        let x = ColorTransform::new_with_options(
            &p2,
            &lin_xyz,
            ColorTransformOptions {
                rendering_intent: intent,
                ..Default::default()
            },
            &budget,
        )
        .unwrap();
        let mut out = [0.0f32; 3];
        x.apply_f32(
            &[0.1, 0.2, 0.3],
            ChannelLayout::Rgb,
            &mut out,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
        assert!(
            (out[0] - 0.3).abs() <= 1e-4
                && (out[1] - 0.4).abs() <= 1e-4
                && (out[2] - 0.5).abs() <= 1e-4
        );
    }

    // AbsoluteColorimetric on matrix-shaper, Gray->Gray, and Lab LUT -> Lab LUT (not bypassed).
    let id = tag_curv(&[]);
    let warm_xyz = ColorProfile::from_icc(
        &build_rgb_matrix_icc(
            IccHeader::default(),
            ID3,
            warm_wp,
            [id.clone(), id.clone(), id.clone()],
            &[],
        ),
        &budget,
    )
    .unwrap();
    let abs_opts = ColorTransformOptions {
        rendering_intent: RenderingIntent::AbsoluteColorimetric,
        ..Default::default()
    };
    let mut ms_out = [0.0f32; 3];
    ColorTransform::new_with_options(&warm_xyz, &lin_xyz, abs_opts, &budget)
        .unwrap()
        .apply_f32(
            &[0.5, 0.5, 0.5],
            ChannelLayout::Rgb,
            &mut ms_out,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert!(
        (ms_out[0] - 0.4).abs() <= 2e-4
            && (ms_out[1] - 0.45).abs() <= 2e-4
            && (ms_out[2] - 0.25).abs() <= 2e-4
    );

    let g_warm = ColorProfile::from_icc(
        &build_icc(
            IccHeader {
                space: *b"GRAY",
                ..Default::default()
            },
            &[(*b"wtpt", tag_xyz(warm_wp)), (*b"kTRC", id.clone())],
            false,
        ),
        &budget,
    )
    .unwrap();
    let g_d50 = ColorProfile::from_icc(
        &build_icc(
            IccHeader {
                space: *b"GRAY",
                ..Default::default()
            },
            &[(*b"wtpt", tag_xyz(D50)), (*b"kTRC", id.clone())],
            false,
        ),
        &budget,
    )
    .unwrap();
    let mut gg = [0.0f32; 1];
    ColorTransform::new_with_options(&g_warm, &g_d50, abs_opts, &budget)
        .unwrap()
        .apply_f32(
            &[0.5],
            ChannelLayout::Gray,
            &mut gg,
            ChannelLayout::Gray,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert!((gg[0] - 0.45).abs() <= 2e-4, "gray abs: {gg:?}");

    // Lab LUT -> Lab LUT with AbsoluteColorimetric shifts neutral white L* down when wtpt.Y=0.9.
    let white_lab: Vec<u16> = (0..8).flat_map(|_| [65535u16, 0x8080, 0x8080]).collect();
    let white_lab_be = u16_to_be_bytes(&white_lab);
    let id3_c = vec![tag_curv(&[]); 3];
    let lab_src = ColorProfile::from_icc(
        &build_icc(
            IccHeader {
                pcs: *b"Lab ",
                ..Default::default()
            },
            &[
                (*b"wtpt", tag_xyz(warm_wp)),
                (
                    *b"A2B1",
                    tag_multi_lut(MultiLutSpec {
                        sig: *b"mAB ",
                        in_ch: 3,
                        out_ch: 3,
                        b_curves: &id3_c,
                        matrix: None,
                        m_curves: None,
                        clut: Some((&[2, 2, 2], 2, &white_lab_be)),
                        a_curves: Some(&id3_c),
                        share_m_with_b: false,
                    }),
                ),
            ],
            false,
        ),
        &budget,
    )
    .unwrap();
    let lab_dst = ColorProfile::from_icc(
        &build_icc(
            IccHeader {
                pcs: *b"Lab ",
                ..Default::default()
            },
            &[
                (*b"wtpt", tag_xyz(D50)),
                (
                    *b"B2A1",
                    tag_multi_lut(MultiLutSpec {
                        sig: *b"mBA ",
                        in_ch: 3,
                        out_ch: 3,
                        b_curves: &id3_c,
                        matrix: None,
                        m_curves: None,
                        clut: None,
                        a_curves: None,
                        share_m_with_b: false,
                    }),
                ),
            ],
            false,
        ),
        &budget,
    )
    .unwrap();
    let (mut l_rel, mut l_abs) = ([0.0f32; 3], [0.0f32; 3]);
    ColorTransform::new(&lab_src, &lab_dst, &budget)
        .unwrap()
        .apply_f32(
            &[1.0; 3],
            ChannelLayout::Rgb,
            &mut l_rel,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    ColorTransform::new_with_options(&lab_src, &lab_dst, abs_opts, &budget)
        .unwrap()
        .apply_f32(
            &[1.0; 3],
            ChannelLayout::Rgb,
            &mut l_abs,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert!((l_rel[0] - 1.0).abs() <= 1e-4);
    assert!(
        l_abs[0] < 0.97 && l_abs[2] > 0.55,
        "warm paper Lab abs: {l_abs:?}"
    );

    // Zero-X wtpt rejected for AbsoluteColorimetric; header intent 0..=3 ok, 4 rejected.
    let zero_x = ColorProfile::from_icc(
        &build_rgb_matrix_icc(
            IccHeader::default(),
            ID3,
            [0.0, 1.0, 0.8],
            [id.clone(), id.clone(), id],
            &[],
        ),
        &budget,
    )
    .unwrap();
    assert!(matches!(
        ColorTransform::new_with_options(&zero_x, &lin_xyz, abs_opts, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    for (raw, exp) in [
        (0u32, RenderingIntent::Perceptual),
        (1, RenderingIntent::RelativeColorimetric),
        (2, RenderingIntent::Saturation),
        (3, RenderingIntent::AbsoluteColorimetric),
    ] {
        let mut b = lin_xyz_icc.clone();
        b[64..68].copy_from_slice(&raw.to_be_bytes());
        assert_eq!(
            ColorProfile::from_icc(&b, &budget)
                .unwrap()
                .rendering_intent(),
            exp
        );
    }
    let mut bad_intent = lin_xyz_icc;
    bad_intent[64..68].copy_from_slice(&4u32.to_be_bytes());
    assert!(matches!(
        ColorProfile::from_icc(&bad_intent, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
}

// ============================================================================
// 8. Gray/GrayAlpha/Rgb/Rgba across U8/U16/F32, alpha modes, non-finite inputs
// ============================================================================

#[test]
fn e2e_layouts_sample_types_alpha_and_non_finite() {
    let budget = ResourceBudget::default();
    let p3_icc = ColorProfile::display_p3().to_icc_bytes().unwrap();
    let srgb_icc = ColorProfile::srgb().to_icc_bytes().unwrap();
    let p3 = ColorProfile::from_icc(&p3_icc, &budget).unwrap();
    let srgb = ColorProfile::from_icc(&srgb_icc, &budget).unwrap();
    let p3_m = moxcms::ColorProfile::new_from_slice(&p3_icc).unwrap();
    let srgb_m = moxcms::ColorProfile::new_from_slice(&srgb_icc).unwrap();
    let x_rgb = ColorTransform::new(&p3, &srgb, &budget).unwrap();

    // U8 RGB & RGBA (100 pixels exercises the batch LUT fast path; verify identical to small slice
    // and within <= 1 LSB of moxcms create_transform_8bit, alpha byte-exact).
    let mut rng = XorShift64(0x00C0_FFEE_1234_5678);
    let n = 100usize;
    let rgba8_in: Vec<u8> = (0..n * 4).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
    let rgb8_in: Vec<u8> = rgba8_in
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut rgba8_out = vec![0u8; n * 4];
    let mut rgb8_out = vec![0u8; n * 3];
    x_rgb
        .apply_u8(
            &rgba8_in,
            ChannelLayout::Rgba,
            &mut rgba8_out,
            ChannelLayout::Rgba,
            AlphaMode::Straight,
        )
        .unwrap();
    x_rgb
        .apply_u8(
            &rgb8_in,
            ChannelLayout::Rgb,
            &mut rgb8_out,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();

    let mut rgba8_small = vec![0u8; 10 * 4];
    x_rgb
        .apply_u8(
            &rgba8_in[..40],
            ChannelLayout::Rgba,
            &mut rgba8_small,
            ChannelLayout::Rgba,
            AlphaMode::Straight,
        )
        .unwrap();
    assert_eq!(&rgba8_out[..40], &rgba8_small[..]);

    let xm8 = p3_m
        .create_transform_8bit(
            moxcms::Layout::Rgba,
            &srgb_m,
            moxcms::Layout::Rgba,
            mox_fp_opts(moxcms::RenderingIntent::Perceptual),
        )
        .unwrap();
    let mut mox8 = vec![0u8; n * 4];
    xm8.transform(&rgba8_in, &mut mox8).unwrap();
    for i in 0..n {
        assert_eq!(rgba8_out[i * 4 + 3], rgba8_in[i * 4 + 3], "u8 alpha px {i}");
        assert_eq!(&rgba8_out[i * 4..i * 4 + 3], &rgb8_out[i * 3..i * 3 + 3]);
        for c in 0..3 {
            let d = (i32::from(rgba8_out[i * 4 + c]) - i32::from(mox8[i * 4 + c])).abs();
            assert!(
                d <= 1,
                "u8 px {i} ch {c}: {} vs {}",
                rgba8_out[i * 4 + c],
                mox8[i * 4 + c]
            );
        }
    }

    // U16 RGB & RGBA vs moxcms create_transform_16bit, alpha word-exact.
    let rgba16_in: Vec<u16> = (0..32 * 4)
        .map(|_| (rng.next_u64() & 0xFFFF) as u16)
        .collect();
    let mut rgba16_out = vec![0u16; 32 * 4];
    x_rgb
        .apply_u16(
            &rgba16_in,
            ChannelLayout::Rgba,
            &mut rgba16_out,
            ChannelLayout::Rgba,
            AlphaMode::Straight,
        )
        .unwrap();
    let xm16 = p3_m
        .create_transform_16bit(
            moxcms::Layout::Rgba,
            &srgb_m,
            moxcms::Layout::Rgba,
            mox_fp_opts(moxcms::RenderingIntent::Perceptual),
        )
        .unwrap();
    let mut mox16 = vec![0u16; 32 * 4];
    xm16.transform(&rgba16_in, &mut mox16).unwrap();
    for i in 0..32 {
        assert_eq!(
            rgba16_out[i * 4 + 3],
            rgba16_in[i * 4 + 3],
            "u16 alpha px {i}"
        );
        for c in 0..3 {
            let d = (i32::from(rgba16_out[i * 4 + c]) - i32::from(mox16[i * 4 + c])).abs();
            assert!(
                d <= 64,
                "u16 px {i} ch {c}: {} vs {} (d={d})",
                rgba16_out[i * 4 + c],
                mox16[i * 4 + c]
            );
        }
    }

    // BGR/BGRA and layout expansion (Rgb -> Rgba, Gray -> Rgb).
    let mut bgra8 = [0u8; 4];
    x_rgb
        .apply_u8(
            &[rgba8_in[2], rgba8_in[1], rgba8_in[0], 77],
            ChannelLayout::Bgra,
            &mut bgra8,
            ChannelLayout::Bgra,
            AlphaMode::Straight,
        )
        .unwrap();
    assert_eq!(bgra8, [rgba8_out[2], rgba8_out[1], rgba8_out[0], 77]);
    let mut exp_rgba = [0u8; 4];
    x_rgb
        .apply_u8(
            &rgb8_in[..3],
            ChannelLayout::Rgb,
            &mut exp_rgba,
            ChannelLayout::Rgba,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert_eq!(exp_rgba, [rgb8_out[0], rgb8_out[1], rgb8_out[2], 255]);

    // Gray (XYZ & Lab PCS) -> RGB/RGBA and Gray -> Gray across U8, U16, F32.
    let g_xyz_icc = build_icc(
        IccHeader {
            space: *b"GRAY",
            pcs: *b"XYZ ",
            ..Default::default()
        },
        &[(*b"wtpt", tag_xyz(D50)), (*b"kTRC", tag_para(0, &[2.2]))],
        false,
    );
    let g_lab_icc = build_icc(
        IccHeader {
            space: *b"GRAY",
            pcs: *b"Lab ",
            ..Default::default()
        },
        &[(*b"wtpt", tag_xyz(D50)), (*b"kTRC", tag_curv(&[]))],
        false,
    );
    let g_lin_icc = build_icc(
        IccHeader {
            space: *b"GRAY",
            pcs: *b"XYZ ",
            ..Default::default()
        },
        &[(*b"wtpt", tag_xyz(D50)), (*b"kTRC", tag_curv(&[]))],
        false,
    );
    let g_xyz = ColorProfile::from_icc(&g_xyz_icc, &budget).unwrap();
    let g_lab = ColorProfile::from_icc(&g_lab_icc, &budget).unwrap();
    let g_lin = ColorProfile::from_icc(&g_lin_icc, &budget).unwrap();
    let g_xyz_m = moxcms::ColorProfile::new_from_slice(&g_xyz_icc).unwrap();

    let xg_rgb = ColorTransform::new(&g_xyz, &srgb, &budget).unwrap();
    let xg_rgb_m = g_xyz_m
        .create_transform_8bit(
            moxcms::Layout::GrayAlpha,
            &srgb_m,
            moxcms::Layout::Rgba,
            mox_fp_opts(moxcms::RenderingIntent::Perceptual),
        )
        .unwrap();
    let ga8 = [0u8, 0, 64, 13, 128, 177, 255, 255];
    let (mut ga8_o, mut ga8_m) = ([0u8; 16], [0u8; 16]);
    xg_rgb
        .apply_u8(
            &ga8,
            ChannelLayout::GrayAlpha,
            &mut ga8_o,
            ChannelLayout::Rgba,
            AlphaMode::Straight,
        )
        .unwrap();
    xg_rgb_m.transform(&ga8, &mut ga8_m).unwrap();
    for i in 0..4 {
        assert_eq!(ga8_o[i * 4 + 3], ga8[i * 2 + 1]);
        for c in 0..3 {
            assert!((i32::from(ga8_o[i * 4 + c]) - i32::from(ga8_m[i * 4 + c])).abs() <= 1);
        }
    }

    let mut ga16_o = [0u16; 4];
    xg_rgb
        .apply_u16(
            &[32768, 42424],
            ChannelLayout::GrayAlpha,
            &mut ga16_o,
            ChannelLayout::Rgba,
            AlphaMode::Straight,
        )
        .unwrap();
    assert_eq!(ga16_o[3], 42424);
    assert!((i32::from(ga16_o[0]) - i32::from(ga16_o[1])).abs() <= 2);

    // Gray Lab L*=50 (0.5) -> Y = ((50+16)/116)^3 = 0.1841865, and round-trip back to Lab.
    let mut g_y = [0.0f32; 2];
    ColorTransform::new(&g_lab, &g_lin, &budget)
        .unwrap()
        .apply_f32(
            &[0.5, 0.33],
            ChannelLayout::GrayAlpha,
            &mut g_y,
            ChannelLayout::GrayAlpha,
            AlphaMode::Straight,
        )
        .unwrap();
    assert!(
        (g_y[0] - 0.184_186_5).abs() <= 1e-4,
        "Lab L*=50 -> Y: {g_y:?}"
    );
    assert_eq!(g_y[1].to_bits(), 0.33f32.to_bits());
    let mut g_l = [0.0f32; 1];
    ColorTransform::new(&g_lin, &g_lab, &budget)
        .unwrap()
        .apply_f32(
            &[g_y[0]],
            ChannelLayout::Gray,
            &mut g_l,
            ChannelLayout::Gray,
            AlphaMode::Opaque,
        )
        .unwrap();
    assert!((g_l[0] - 0.5).abs() <= 1e-4, "Y -> Lab L*: {g_l:?}");

    // Gray->Gray U8 & U16 and apply_rgba_f32_in_place.
    let xg_g = ColorTransform::new(&g_xyz, &g_lin, &budget).unwrap();
    let mut gg8 = [0u8; 2];
    xg_g.apply_u8(
        &[128, 99],
        ChannelLayout::GrayAlpha,
        &mut gg8,
        ChannelLayout::GrayAlpha,
        AlphaMode::Straight,
    )
    .unwrap();
    assert_eq!(gg8[1], 99);
    assert!((i32::from(gg8[0]) - ((128.0f64 / 255.0).powf(2.2) * 255.0).round() as i32).abs() <= 1);
    let mut gg16 = [0u16; 1];
    xg_g.apply_u16(
        &[32768],
        ChannelLayout::Gray,
        &mut gg16,
        ChannelLayout::Gray,
        AlphaMode::Opaque,
    )
    .unwrap();
    assert!(
        (i32::from(gg16[0]) - ((32768.0f64 / 65535.0).powf(2.2) * 65535.0).round() as i32).abs()
            <= 2
    );
    let mut gg_rgba = [[0.5f32, 0.5, 0.5, -0.0f32]];
    xg_g.apply_rgba_f32_in_place(&mut gg_rgba, AlphaMode::Straight)
        .unwrap();
    assert_eq!(gg_rgba[0][3].to_bits(), (-0.0f32).to_bits());
    assert_eq!(gg_rgba[0][0], gg_rgba[0][1]);
    assert_eq!(gg_rgba[0][1], gg_rgba[0][2]);

    // Premultiplied alpha (zero, subnormal, 0.5, and dropping alpha Rgba -> Rgb).
    let sub = 1.0e-40_f32;
    let mut prem = [
        [0.4f32, 0.1, 0.2, 0.5],
        [0.3, 0.3, 0.3, 0.0],
        [0.5 * sub, 0.2 * sub, 0.1 * sub, sub],
    ];
    x_rgb
        .apply_rgba_f32_in_place(&mut prem, AlphaMode::Premultiplied)
        .unwrap();
    let mut straight = [0.0f32; 3];
    x_rgb
        .apply_f32(
            &[0.8, 0.2, 0.4],
            ChannelLayout::Rgb,
            &mut straight,
            ChannelLayout::Rgb,
            AlphaMode::Opaque,
        )
        .unwrap();
    for c in 0..3 {
        assert!((prem[0][c] - straight[c] * 0.5).abs() <= 1e-6);
    }
    assert_eq!(prem[1], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(prem[2][3].to_bits(), sub.to_bits());
    assert!(prem[2].iter().all(|v| v.is_finite()));
    let mut dropped = [0.0f32; 3];
    x_rgb
        .apply_f32(
            &[0.4, 0.1, 0.2, 0.5],
            ChannelLayout::Rgba,
            &mut dropped,
            ChannelLayout::Rgb,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    for c in 0..3 {
        assert!((dropped[c] - straight[c]).abs() <= 1e-6);
    }

    // Identity transforms must also unpremultiply and sanitize when dropping alpha
    // (Rgba -> Rgb, Bgra -> Bgr, GrayAlpha -> Gray), matching non-identity transforms,
    // while keeping premultiplied values intact when the destination retains alpha.
    let srgb_builtin = ColorProfile::srgb();
    let id_rgb = ColorTransform::new(&srgb_builtin, &srgb_builtin, &budget).unwrap();
    assert!(id_rgb.is_identity());
    let mut id_rgb_out = [0.0f32; 9];
    id_rgb
        .apply_f32(
            &[
                0.4,
                0.1,
                0.2,
                0.5, // normal premul -> [0.8, 0.2, 0.4]
                0.3,
                0.3,
                0.3,
                0.0, // zero alpha -> [0.0, 0.0, 0.0]
                0.9,
                -0.2,
                f32::NAN,
                0.5, // over-range/neg/NaN -> [1.0, 0.0, 0.0]
            ],
            ChannelLayout::Rgba,
            &mut id_rgb_out,
            ChannelLayout::Rgb,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    for (got, want) in id_rgb_out
        .iter()
        .zip([0.8, 0.2, 0.4, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    {
        assert!((got - want).abs() <= 1e-6, "got {id_rgb_out:?}");
    }
    let mut id_bgr_out = [0.0f32; 3];
    id_rgb
        .apply_f32(
            &[0.2, 0.1, 0.4, 0.5],
            ChannelLayout::Bgra,
            &mut id_bgr_out,
            ChannelLayout::Bgr,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    for (got, want) in id_bgr_out.iter().zip([0.4, 0.2, 0.8]) {
        assert!((got - want).abs() <= 1e-6, "got {id_bgr_out:?}");
    }
    let mut id_bgra_kept = [0.0f32; 4];
    id_rgb
        .apply_f32(
            &[0.4, 0.1, 0.2, 0.5],
            ChannelLayout::Rgba,
            &mut id_bgra_kept,
            ChannelLayout::Bgra,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    assert_eq!(id_bgra_kept, [0.2, 0.1, 0.4, 0.5]);
    let mut id_rgb_u8 = [0u8; 3];
    id_rgb
        .apply_u8(
            &[100, 50, 200, 128],
            ChannelLayout::Rgba,
            &mut id_rgb_u8,
            ChannelLayout::Rgb,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    assert_eq!(id_rgb_u8, [199, 100, 255]);
    let mut id_rgb_u16 = [0u16; 3];
    id_rgb
        .apply_u16(
            &[16384, 8192, 40000, 32768],
            ChannelLayout::Rgba,
            &mut id_rgb_u16,
            ChannelLayout::Rgb,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    assert_eq!(id_rgb_u16, [32768, 16384, 65535]);
    let id_gray = ColorTransform::new(&g_lin, &g_lin, &budget).unwrap();
    assert!(id_gray.is_identity());
    let mut id_gray_out = [0.0f32; 3];
    id_gray
        .apply_f32(
            &[0.3, 0.5, 0.4, 0.0, 0.8, 0.5],
            ChannelLayout::GrayAlpha,
            &mut id_gray_out,
            ChannelLayout::Gray,
            AlphaMode::Premultiplied,
        )
        .unwrap();
    for (got, want) in id_gray_out.iter().zip([0.6, 0.0, 1.0]) {
        assert!((got - want).abs() <= 1e-6, "got {id_gray_out:?}");
    }

    // Non-finite inputs sanitized (NaN -> 0, -Inf -> 0, +Inf -> 1, out-of-range clamped).
    let mut nf = [
        [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.25],
        [-0.5, 2.5, f32::NAN, 0.75],
    ];
    x_rgb
        .apply_rgba_f32_in_place(&mut nf, AlphaMode::Straight)
        .unwrap();
    for px in nf {
        assert!(
            px.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
            "{px:?}"
        );
    }
    assert_eq!(nf[0][3], 0.25);
    assert_eq!(nf[1][3], 0.75);

    // Slice length & incompatible layout errors.
    assert!(
        x_rgb
            .apply_f32(
                &[0.0; 5],
                ChannelLayout::Rgb,
                &mut [0.0; 5],
                ChannelLayout::Rgb,
                AlphaMode::Opaque
            )
            .is_err()
    );
    assert!(
        x_rgb
            .apply_f32(
                &[0.0; 3],
                ChannelLayout::Rgb,
                &mut [0.0; 6],
                ChannelLayout::Rgb,
                AlphaMode::Opaque
            )
            .is_err()
    );
    assert!(matches!(
        x_rgb.apply_f32(
            &[0.0; 3],
            ChannelLayout::Rgb,
            &mut [0.0; 1],
            ChannelLayout::Gray,
            AlphaMode::Opaque
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        xg_rgb.apply_f32(
            &[0.0; 3],
            ChannelLayout::Rgb,
            &mut [0.0; 3],
            ChannelLayout::Rgb,
            AlphaMode::Opaque
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        ColorTransform::new(&srgb, &g_xyz, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    for bad_layout in [
        ChannelLayout::YCbCr,
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        ChannelLayout::custom(5).unwrap(),
    ] {
        let fmt = PixelFormat::new(bad_layout, SampleType::U8, BitDepth::B8, false).unwrap();
        let spec = ImageSpec::new(1, 1, fmt).unwrap();
        assert!(matches!(
            ColorTransform::plan_output_spec(&spec, &p3, &srgb, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
}

// ============================================================================
// 9. Exact budgets, corrupt/duplicate/cyclic/oversized-LUT bombs & mutations
// ============================================================================

#[test]
fn e2e_budgets_corrupt_bombs_and_seeded_mutations() {
    let budget = ResourceBudget::default();
    let p3_icc = ColorProfile::display_p3().to_icc_bytes().unwrap();
    let len = p3_icc.len() as u64;

    // Exact metadata/bytes_read/live/total/ifd/chunk budget boundaries.
    assert!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_metadata_bytes: len,
                ..Default::default()
            }
        )
        .is_ok()
    );
    assert!(matches!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_metadata_bytes: len - 1,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_bytes_read: len - 1,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_live_bytes: len - 1,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_live_bytes: len + 4096,
                max_total_bytes: len - 1,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TotalBytes,
            ..
        })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_ifd_entries: 2,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &p3_icc,
            &ResourceBudget {
                max_chunk_bytes: 16,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    // Exact ColorTransform::new and apply_color_op_rgba_f32 live-byte boundaries.
    let p3 = ColorProfile::display_p3();
    let srgb = ColorProfile::srgb();
    let scratch = estimate_color_transform_scratch_bytes(&p3, &srgb).unwrap();
    assert!(
        ColorTransform::new(
            &p3,
            &srgb,
            &ResourceBudget {
                max_live_bytes: scratch,
                ..Default::default()
            }
        )
        .is_ok()
    );
    assert!(matches!(
        ColorTransform::new(
            &p3,
            &srgb,
            &ResourceBudget {
                max_live_bytes: scratch - 1,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let mut spec = ImageSpec::new(4, 4, PixelFormat::RGBA_F32).unwrap();
    spec.color = ColorInfo::from_cicp(Cicp::DISPLAY_P3, AlphaMode::Straight);
    let mut px = vec![[0.5f32; 4]; 16];
    let peak = 16 * 16 + scratch;
    assert!(matches!(
        apply_color_op_rgba_f32(
            &spec,
            &mut px,
            &ColorOp::ConvertToSrgb,
            &ResourceBudget {
                max_live_bytes: peak - 1,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        apply_color_op_rgba_f32(
            &spec,
            &mut px,
            &ColorOp::ConvertToSrgb,
            &ResourceBudget {
                max_live_bytes: peak,
                ..Default::default()
            }
        )
        .is_ok()
    );

    // Oversized CLUT & TRC bombs (rejected BEFORE allocation).
    let mut cmyk_bomb_tag = vec![0u8; 48];
    cmyk_bomb_tag[0..4].copy_from_slice(b"mft1");
    cmyk_bomb_tag[8..11].copy_from_slice(&[4, 3, 200]); // 200^4 * 3 = 4.8e9 samples
    let cmyk_bomb = build_icc(
        IccHeader {
            space: *b"CMYK",
            ..Default::default()
        },
        &[(*b"A2B0", cmyk_bomb_tag)],
        false,
    );
    assert!(matches!(
        ColorProfile::from_icc(&cmyk_bomb, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    let mut lut_over_cap = vec![0u8; 52];
    lut_over_cap[0..4].copy_from_slice(b"mft2");
    lut_over_cap[8..11].copy_from_slice(&[3, 3, 70]); // 70^3 * 3 = 1,029,000 > 1,000,000
    lut_over_cap[48..50].copy_from_slice(&2u16.to_be_bytes());
    lut_over_cap[50..52].copy_from_slice(&2u16.to_be_bytes());
    let over_cap_icc = build_icc(IccHeader::default(), &[(*b"A2B0", lut_over_cap)], false);
    assert!(matches!(
        ColorProfile::from_icc(&over_cap_icc, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &over_cap_icc,
            &ResourceBudget {
                max_live_bytes: 1024 * 1024,
                ..Default::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    let mut curv_huge = vec![0u8; 12];
    curv_huge[0..4].copy_from_slice(b"curv");
    curv_huge[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
    let curv_bomb = build_icc(
        IccHeader {
            space: *b"GRAY",
            ..Default::default()
        },
        &[(*b"kTRC", curv_huge.clone())],
        false,
    );
    assert!(matches!(
        ColorProfile::from_icc(&curv_bomb, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    curv_huge[8..12].copy_from_slice(&40_001u32.to_be_bytes());
    let curv_40k = build_icc(
        IccHeader {
            space: *b"GRAY",
            ..Default::default()
        },
        &[(*b"kTRC", curv_huge)],
        false,
    );
    assert!(matches!(
        ColorProfile::from_icc(&curv_40k, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Header corruption: acsp, declared_size, version, class, space, PCS, illuminant, wtpt.
    let base = build_linear_srgb_icc();
    let mutate = |f: fn(&mut Vec<u8>)| {
        let mut b = base.clone();
        f(&mut b);
        ColorProfile::from_icc(&b, &budget)
    };
    assert!(matches!(
        mutate(|b| b[36..40].copy_from_slice(b"nope")),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        mutate(|b| b[0..4].copy_from_slice(&128u32.to_be_bytes())),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        mutate(|b| {
            let n = (b.len() + 1) as u32;
            b[0..4].copy_from_slice(&n.to_be_bytes());
        }),
        Err(ImgError::MalformedContainer { .. })
    ));
    for v in [0u8, 1, 3, 5, 255] {
        let mut b = base.clone();
        b[8] = v;
        assert!(matches!(
            ColorProfile::from_icc(&b, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    for cls in [b"link", b"nmcl"] {
        let mut b = base.clone();
        b[12..16].copy_from_slice(cls);
        assert!(matches!(
            ColorProfile::from_icc(&b, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    assert!(matches!(
        mutate(|b| b[12..16].copy_from_slice(b"xxxx")),
        Err(ImgError::MalformedContainer { .. })
    ));
    for sp in [b"Lab ", b"XYZ ", b"YCbr", b"CMY ", b"5CLR"] {
        let mut b = base.clone();
        b[16..20].copy_from_slice(sp);
        assert!(matches!(
            ColorProfile::from_icc(&b, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    assert!(matches!(
        mutate(|b| b[20..24].copy_from_slice(b"RGB ")),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        mutate(|b| b[72..76].copy_from_slice(&0i32.to_be_bytes())),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        ColorProfile::from_icc(
            &build_icc(
                IccHeader {
                    space: *b"GRAY",
                    ..Default::default()
                },
                &[
                    (*b"wtpt", tag_xyz([0.9, 0.0, 0.8])),
                    (*b"kTRC", tag_curv(&[]))
                ],
                false
            ),
            &budget
        ),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Duplicate tag signature, cyclic/self-referential tag offsets into header/table,
    // offset+size overflow, and partially overlapping tags.
    let dup = build_icc(
        IccHeader {
            space: *b"GRAY",
            ..Default::default()
        },
        &[(*b"kTRC", tag_curv(&[])), (*b"kTRC", tag_curv(&[]))],
        false,
    );
    assert!(matches!(
        ColorProfile::from_icc(&dup, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    let table_end = 132 + 7 * 12;
    for bad_off in [0u32, 36, 128, (table_end - 1) as u32] {
        let mut b = base.clone();
        b[136..140].copy_from_slice(&bad_off.to_be_bytes());
        assert!(matches!(
            ColorProfile::from_icc(&b, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
    let mut ovf = base.clone();
    ovf[136..140].copy_from_slice(&u32::MAX.to_be_bytes());
    ovf[140..144].copy_from_slice(&16u32.to_be_bytes());
    assert!(ColorProfile::from_icc(&ovf, &budget).is_err());

    let mut partial = base.clone();
    let off0 = u32::from_be_bytes(partial[136..140].try_into().unwrap());
    partial[148..152].copy_from_slice(&(off0 + 4).to_be_bytes()); // overlaps tag 0 [off0, off0+20)
    assert!(matches!(
        ColorProfile::from_icc(&partial, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // para type 5, lut16 bad entry counts, grid=0, mAB invalid combos & self-referential offsets,
    // mBA in A2B0, missing tags, singular destination colorant matrix.
    assert!(
        ColorProfile::from_icc(
            &build_icc(
                IccHeader {
                    space: *b"GRAY",
                    ..Default::default()
                },
                &[(*b"kTRC", tag_para(5, &[1.0; 7]))],
                false
            ),
            &budget
        )
        .is_err()
    );
    for ni in [0u16, 1, 4097] {
        let mut t = vec![0u8; 52];
        t[0..4].copy_from_slice(b"mft2");
        t[8..11].copy_from_slice(&[3, 3, 2]);
        t[48..50].copy_from_slice(&ni.to_be_bytes());
        t[50..52].copy_from_slice(&2u16.to_be_bytes());
        assert!(
            ColorProfile::from_icc(
                &build_icc(IccHeader::default(), &[(*b"A2B0", t)], false),
                &budget
            )
            .is_err()
        );
    }
    assert!(
        ColorProfile::from_icc(
            &build_icc(
                IccHeader::default(),
                &[(
                    *b"A2B0",
                    tag_lut8(3, 3, 0, ID3, &id_u8_table(3), &[], &id_u8_table(3))
                )],
                false
            ),
            &budget
        )
        .is_err()
    );

    let id3_c = vec![tag_curv(&[]); 3];
    let valid_mab = tag_multi_lut(MultiLutSpec {
        sig: *b"mAB ",
        in_ch: 3,
        out_ch: 3,
        b_curves: &id3_c,
        matrix: Some((ID3, [0.0; 3])),
        m_curves: Some(&id3_c),
        clut: Some((&[2, 2, 2], 1, &[0u8; 24])),
        a_curves: Some(&id3_c),
        share_m_with_b: false,
    });
    for patch in [
        (12usize, 0u32), // missing B
        (16, 0),         // M without matrix
        (20, 0),         // matrix without M
        (24, 0),         // A without CLUT
        (28, 0),         // CLUT without A
        (12, 8),         // B points into mAB header (self-referential)
        (16, 16),        // matrix points into mAB header
        (16, 32),        // matrix overlaps B curves
    ] {
        let mut m = valid_mab.clone();
        m[patch.0..patch.0 + 4].copy_from_slice(&patch.1.to_be_bytes());
        assert!(
            ColorProfile::from_icc(
                &build_icc(IccHeader::default(), &[(*b"A2B0", m)], false),
                &budget
            )
            .is_err(),
            "patch {patch:?} must fail"
        );
    }
    // mAB in B2A0 slot, bad CLUT precision 3, channel mismatch.
    assert!(
        ColorProfile::from_icc(
            &build_icc(
                IccHeader::default(),
                &[(*b"B2A0", valid_mab.clone())],
                false
            ),
            &budget
        )
        .is_err()
    );
    let mut bad_prec = valid_mab.clone();
    let off_clut = u32::from_be_bytes(bad_prec[24..28].try_into().unwrap()) as usize;
    bad_prec[off_clut + 16] = 3;
    assert!(
        ColorProfile::from_icc(
            &build_icc(IccHeader::default(), &[(*b"A2B0", bad_prec)], false),
            &budget
        )
        .is_err()
    );
    let mut bad_ch = valid_mab.clone();
    bad_ch[8] = 4;
    assert!(
        ColorProfile::from_icc(
            &build_icc(IccHeader::default(), &[(*b"A2B0", bad_ch)], false),
            &budget
        )
        .is_err()
    );

    // Missing transform tags & singular destination colorant matrix.
    assert!(
        ColorProfile::from_icc(
            &build_icc(IccHeader::default(), &[(*b"wtpt", tag_xyz(D50))], false),
            &budget
        )
        .is_err()
    );
    let id = tag_curv(&[]);
    let singular = ColorProfile::from_icc(
        &build_rgb_matrix_icc(
            IccHeader::default(),
            [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            D50,
            [id.clone(), id.clone(), id],
            &[],
        ),
        &budget,
    )
    .unwrap();
    assert!(matches!(
        ColorTransform::new(&srgb, &singular, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Every-prefix truncation of valid matrix-shaper and mAB profiles.
    let valid_mab_icc = build_icc(
        IccHeader::default(),
        &[(*b"wtpt", tag_xyz(D50)), (*b"A2B0", valid_mab)],
        false,
    );
    for corpus in [p3_icc.as_ref(), valid_mab_icc.as_slice()] {
        for cut in 0..corpus.len() {
            assert!(
                ColorProfile::from_icc(&corpus[..cut], &budget).is_err(),
                "cut={cut}"
            );
        }
    }

    // 1,000 deterministic seeded byte mutations: zero panics, finite [0, 1] outputs when accepted.
    let strict = ResourceBudget::strict();
    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_0001);
    let seeds = [p3_icc.as_ref(), base.as_slice(), valid_mab_icc.as_slice()];
    for iter in 0..1000 {
        let mut buf = seeds[iter % seeds.len()].to_vec();
        let edits = 1 + rng.next_usize(4);
        for _ in 0..edits {
            let idx = rng.next_usize(buf.len());
            buf[idx] = (rng.next_u64() & 0xFF) as u8;
        }
        if let Ok(prof) = ColorProfile::from_icc(&buf, &strict)
            && let Ok(x) = ColorTransform::new(&prof, &srgb, &strict)
        {
            let mut out = [0.0f32; 3];
            let res = match prof.color_space() {
                ProfileColorSpace::Gray => x.apply_f32(
                    &[0.5],
                    ChannelLayout::Gray,
                    &mut out,
                    ChannelLayout::Rgb,
                    AlphaMode::Opaque,
                ),
                ProfileColorSpace::Rgb => x.apply_f32(
                    &[0.2, 0.5, 0.8],
                    ChannelLayout::Rgb,
                    &mut out,
                    ChannelLayout::Rgb,
                    AlphaMode::Opaque,
                ),
                ProfileColorSpace::Cmyk => x.apply_f32(
                    &[0.2, 0.4, 0.6, 0.1],
                    ChannelLayout::Cmyk,
                    &mut out,
                    ChannelLayout::Rgb,
                    AlphaMode::Opaque,
                ),
            };
            if res.is_ok() {
                assert!(
                    out.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                    "iter {iter}: {out:?}"
                );
            }
        }
    }
}
