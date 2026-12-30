#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use std::collections::HashSet;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6};
use std::sync::atomic::{AtomicUsize, Ordering};

use libimg_core::{AlphaMode, ImgError, ResourceBudget};
use libimg_ops::{
    BlendMode, BlendOptions, ColorRangeMask, GuidedEdgeRefine, LinearGradientMask,
    LuminosityRangeMask, MASK_SUMMARY_TILE_SIZE, MAX_COLOR_RANGE_AB, MAX_COLOR_RANGE_HUE_DEG,
    MAX_COLOR_RANGE_TOLERANCE, MAX_GRADE_WORKERS, MAX_GUIDED_REFINE_EPS, MAX_GUIDED_REFINE_RADIUS,
    MAX_MASK_COORD, MAX_MASK_RANGE_LUMA, MAX_MASK_ROTATION_RAD, MIN_GUIDED_REFINE_EPS,
    MIN_MASK_SPAN, MaskFalloff, MaskSpec, MaskTileSummary, OpKind, PorterDuff, PreparedMask,
    RadialGradientMask, SparseHaloConfig, TileMaskCoverage, blend_rgba_f32,
    blend_rgba_f32_parallel, blend_rgba_f32_sparse_parallel, blend_span_rgba_f32,
    blend_tile_rgba_f32, oklab_to_linear_srgb, sanitize_mask_coverage,
    try_for_each_sparse_halo_tile_parallel, try_for_each_sparse_halo_tile_with_scratch,
};

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

fn assert_rgba_bits_eq(got: &[[f32; 4]], exp: &[[f32; 4]], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len");
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                g[c].to_bits(),
                e[c].to_bits(),
                "{ctx}: px[{i}][{c}] got {:?} ({:#010x}) exp {:?} ({:#010x})",
                g[c],
                g[c].to_bits(),
                e[c],
                e[c].to_bits(),
            );
        }
    }
}

fn assert_f32_bits_eq(got: &[f32], exp: &[f32], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{ctx}: [{i}] got {g:?} ({:#010x}) exp {e:?} ({:#010x})",
            g.to_bits(),
            e.to_bits(),
        );
    }
}

fn oracle_sep_f64(mode: BlendMode, b: f64, s: f64) -> f64 {
    let screen = |x: f64, y: f64| (x + y - x * y).clamp(0.0, 1.0);
    let dodge = |x: f64, y: f64| {
        if x == 0.0 {
            0.0
        } else if y == 1.0 {
            1.0
        } else {
            (x / (1.0 - y)).min(1.0)
        }
    };
    let burn = |x: f64, y: f64| {
        if x == 1.0 {
            1.0
        } else if y == 0.0 {
            0.0
        } else {
            1.0 - ((1.0 - x) / y).min(1.0)
        }
    };
    let hard = |x: f64, y: f64| {
        if y <= 0.5 {
            x * (2.0 * y)
        } else {
            screen(x, 2.0 * y - 1.0)
        }
    };
    match mode {
        BlendMode::Normal => s,
        BlendMode::Multiply => b * s,
        BlendMode::Screen => screen(b, s),
        BlendMode::Overlay => hard(s, b),
        BlendMode::Darken => b.min(s),
        BlendMode::Lighten => b.max(s),
        BlendMode::ColorDodge => dodge(b, s),
        BlendMode::ColorBurn => burn(b, s),
        BlendMode::HardLight => hard(b, s),
        BlendMode::SoftLight => {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 {
                    ((16.0 * b - 12.0) * b + 4.0) * b
                } else {
                    b.sqrt()
                };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }
        BlendMode::Difference => (b - s).abs(),
        BlendMode::Exclusion => (b + s - 2.0 * b * s).clamp(0.0, 1.0),
        BlendMode::LinearDodge => (b + s).min(1.0),
        BlendMode::LinearBurn => (b + s - 1.0).max(0.0),
        BlendMode::VividLight => {
            if s <= 0.5 {
                burn(b, 2.0 * s)
            } else {
                dodge(b, 2.0 * s - 1.0)
            }
        }
        BlendMode::LinearLight => (b + 2.0 * s - 1.0).clamp(0.0, 1.0),
        BlendMode::PinLight => {
            if s <= 0.5 {
                b.min(2.0 * s)
            } else {
                b.max(2.0 * s - 1.0)
            }
        }
        BlendMode::HardMix => {
            if b + s >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
        BlendMode::Subtract => (b - s).max(0.0),
        BlendMode::Divide => {
            if b == 0.0 {
                0.0
            } else if s == 0.0 {
                1.0
            } else {
                (b / s).min(1.0)
            }
        }
        _ => unreachable!(),
    }
}

fn oracle_lum(c: [f64; 3]) -> f64 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn oracle_sat(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn oracle_set_lum(c: [f64; 3], target: f64) -> [f64; 3] {
    let d = target - oracle_lum(c);
    let mut out = [c[0] + d, c[1] + d, c[2] + d];
    let l = oracle_lum(out);
    let n = out[0].min(out[1]).min(out[2]);
    let x = out[0].max(out[1]).max(out[2]);
    if n < 0.0 {
        for v in &mut out {
            *v = l + ((*v - l) * l) / (l - n);
        }
    }
    if x > 1.0 {
        for v in &mut out {
            *v = l + ((*v - l) * (1.0 - l)) / (x - l);
        }
    }
    out.map(|v| v.clamp(0.0, 1.0))
}

fn oracle_set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    // Explicit W3C sorted-index Cmin/Cmid/Cmax reference.
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| c[i].total_cmp(&c[j]));
    let [imin, imid, imax] = idx;
    let mut out = [0.0f64; 3];
    if c[imax] > c[imin] {
        out[imid] = ((c[imid] - c[imin]) * s) / (c[imax] - c[imin]);
        out[imax] = s;
    }
    out
}

#[test]
fn blend_modes_metadata_and_f64_oracle() {
    assert_eq!(BlendMode::ALL.len(), 24);
    assert_eq!(BlendMode::ADD, BlendMode::LinearDodge);
    assert_eq!(BlendMode::default(), BlendMode::Normal);
    let mut ids = HashSet::new();
    let mut sep = 0usize;
    let mut non_sep = 0usize;
    for (i, &m) in BlendMode::ALL.iter().enumerate() {
        assert_eq!(m as usize, i);
        assert_eq!(m.kind(), OpKind::Compose);
        assert_eq!(m.halo_radius(), (0, 0));
        assert!(ids.insert(m.id()), "duplicate id {}", m.id());
        if m.is_separable() {
            sep += 1;
        } else {
            non_sep += 1;
        }
    }
    assert_eq!((sep, non_sep), (20, 4));

    let samples: [f32; 11] = [
        0.0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.9375, 1.0,
    ];
    for &m in &BlendMode::ALL {
        if !m.is_separable() {
            continue;
        }
        for &b in &samples {
            for &s in &samples {
                let got = m.blend_rgb([b, b, b], [s, s, s]);
                let exp = oracle_sep_f64(m, f64::from(b), f64::from(s));
                for ch in got {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                    assert_ne!(ch.to_bits(), (-0.0f32).to_bits());
                    assert!(
                        (f64::from(ch) - exp).abs() < 1e-6,
                        "{m:?}({b}, {s}): got {ch} exp {exp}"
                    );
                }
            }
        }
    }

    // SoftLight C1 continuity at cb = 0.25 for cs = 1.0.
    let h = 1.0e-3f32;
    let sl_m = BlendMode::SoftLight.blend_rgb([0.25 - h; 3], [1.0; 3])[0];
    let sl_0 = BlendMode::SoftLight.blend_rgb([0.25; 3], [1.0; 3])[0];
    let sl_p = BlendMode::SoftLight.blend_rgb([0.25 + h; 3], [1.0; 3])[0];
    assert_eq!(sl_0, 0.5);
    assert!(((sl_0 - sl_m) / h - 1.0).abs() < 5e-3);
    assert!(((sl_p - sl_0) / h - 1.0).abs() < 5e-3);

    // Non-separable HSL oracle + symmetries.
    let mut rng = 0x51a7_c0de_1234_5678u64;
    for _ in 0..256 {
        let cb = [next_f32(&mut rng), next_f32(&mut rng), next_f32(&mut rng)];
        let cs = [next_f32(&mut rng), next_f32(&mut rng), next_f32(&mut rng)];
        assert_eq!(
            BlendMode::Overlay.blend_rgb(cb, cs),
            BlendMode::HardLight.blend_rgb(cs, cb)
        );
        assert_eq!(
            BlendMode::Color.blend_rgb(cb, cs),
            BlendMode::Luminosity.blend_rgb(cs, cb)
        );
        let b64 = cb.map(f64::from);
        let s64 = cs.map(f64::from);
        let cases = [
            (
                BlendMode::Hue,
                oracle_set_lum(oracle_set_sat(s64, oracle_sat(b64)), oracle_lum(b64)),
            ),
            (
                BlendMode::Saturation,
                oracle_set_lum(oracle_set_sat(b64, oracle_sat(s64)), oracle_lum(b64)),
            ),
            (BlendMode::Color, oracle_set_lum(s64, oracle_lum(b64))),
            (BlendMode::Luminosity, oracle_set_lum(b64, oracle_lum(s64))),
        ];
        for (mode, exp) in cases {
            let got = mode.blend_rgb(cb, cs);
            for c in 0..3 {
                assert!(
                    (f64::from(got[c]) - exp[c]).abs() < 2e-6,
                    "{mode:?} cb={cb:?} cs={cs:?}: got {got:?} exp {exp:?}"
                );
            }
        }
    }
}

#[test]
fn blend_modes_singularities_ties_and_nonfinite() {
    let ch = |m: BlendMode, b: f32, s: f32| m.blend_rgb([b; 3], [s; 3])[0];

    // ColorDodge / ColorBurn / Divide singularities.
    assert_eq!(ch(BlendMode::ColorDodge, 0.0, 0.0), 0.0);
    assert_eq!(ch(BlendMode::ColorDodge, 0.0, 1.0), 0.0);
    assert_eq!(ch(BlendMode::ColorDodge, 0.5, 1.0), 1.0);
    assert_eq!(ch(BlendMode::ColorDodge, 1.0, 1.0), 1.0);
    assert_eq!(ch(BlendMode::ColorDodge, 0.5, 0.0), 0.5);

    assert_eq!(ch(BlendMode::ColorBurn, 1.0, 0.0), 1.0);
    assert_eq!(ch(BlendMode::ColorBurn, 1.0, 1.0), 1.0);
    assert_eq!(ch(BlendMode::ColorBurn, 0.0, 0.0), 0.0);
    assert_eq!(ch(BlendMode::ColorBurn, 0.5, 0.0), 0.0);
    assert_eq!(ch(BlendMode::ColorBurn, 0.5, 1.0), 0.5);

    assert_eq!(ch(BlendMode::Divide, 0.0, 0.0), 0.0);
    assert_eq!(ch(BlendMode::Divide, 0.5, 0.0), 1.0);
    assert_eq!(ch(BlendMode::Divide, 1.0, 0.0), 1.0);
    assert_eq!(ch(BlendMode::Divide, 0.5, 1.0), 0.5);
    assert_eq!(ch(BlendMode::Divide, 0.8, 0.4), 1.0);
    assert_eq!(ch(BlendMode::Divide, 0.25, 0.5), 0.5);

    // VividLight / LinearLight / PinLight neutral midpoint & extremes.
    assert_eq!(ch(BlendMode::VividLight, 1.0, 0.0), 1.0);
    assert_eq!(ch(BlendMode::VividLight, 0.5, 0.0), 0.0);
    assert_eq!(ch(BlendMode::VividLight, 0.0, 1.0), 0.0);
    assert_eq!(ch(BlendMode::VividLight, 0.5, 1.0), 1.0);
    assert_eq!(ch(BlendMode::VividLight, 0.375, 0.5), 0.375);
    assert_eq!(ch(BlendMode::LinearLight, 1.0e-10, 0.5), 1.0e-10);
    assert_eq!(ch(BlendMode::PinLight, 0.375, 0.5), 0.375);

    // HardMix boundary ties: cb + cs >= 1.0 -> 1.0.
    assert_eq!(ch(BlendMode::HardMix, 0.5, 0.5), 1.0);
    assert_eq!(ch(BlendMode::HardMix, 0.0, 1.0), 1.0);
    assert_eq!(ch(BlendMode::HardMix, 1.0, 0.0), 1.0);
    assert_eq!(ch(BlendMode::HardMix, 0.25, 0.75), 1.0);
    // In IEEE-754 f32, 0.5 + (0.5 - 2^-25) rounds to even = 1.0; 0.25 + (0.75 - 2^-24) < 1.0.
    assert_eq!(ch(BlendMode::HardMix, 0.5, 0.5f32.next_down()), 1.0);
    assert_eq!(ch(BlendMode::HardMix, 0.25, 0.75f32.next_down()), 0.0);
    assert_eq!(
        ch(BlendMode::HardMix, 0.5, 0.5f32.next_down().next_down()),
        0.0
    );
    assert_eq!(ch(BlendMode::HardMix, 0.0, 0.0), 0.0);

    // HSL out-of-gamut clipping & luminance preservation.
    let dark_red = BlendMode::Color.blend_rgb([0.05; 3], [1.0, 0.0, 0.0]);
    assert!(dark_red.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!((oracle_lum(dark_red.map(f64::from)) - 0.05).abs() < 1e-5);
    assert_eq!(dark_red[1], 0.0);
    assert_eq!(dark_red[2], 0.0);

    let bright_blue = BlendMode::Color.blend_rgb([0.95; 3], [0.0, 0.0, 1.0]);
    assert!(bright_blue.iter().all(|&v| (0.0..=1.0).contains(&v)));
    assert!((oracle_lum(bright_blue.map(f64::from)) - 0.95).abs() < 1e-5);
    assert_eq!(bright_blue[2], 1.0);

    // HSL gray (r == g == b) and 2-way ties (r == g < b, r < g == b).
    for g in [0.0f32, 0.25, 0.5, 1.0] {
        let hue_gray_src = BlendMode::Hue.blend_rgb([0.8, 0.2, 0.1], [g; 3]);
        assert_eq!(hue_gray_src[0], hue_gray_src[1]);
        assert_eq!(hue_gray_src[1], hue_gray_src[2]);
        let sat_gray_dst = BlendMode::Saturation.blend_rgb([g; 3], [1.0, 0.0, 0.5]);
        assert_eq!(sat_gray_dst[0], sat_gray_dst[1]);
        assert_eq!(sat_gray_dst[1], sat_gray_dst[2]);
    }
    let tie_lo = BlendMode::Hue.blend_rgb([0.2, 0.6, 0.4], [0.3, 0.3, 0.9]);
    assert_eq!(tie_lo[0].to_bits(), tie_lo[1].to_bits());
    assert!(tie_lo[2] > tie_lo[0]);
    let tie_hi = BlendMode::Hue.blend_rgb([0.2, 0.6, 0.4], [0.1, 0.7, 0.7]);
    assert_eq!(tie_hi[1].to_bits(), tie_hi[2].to_bits());
    assert!(tie_hi[1] > tie_hi[0]);

    // Non-finite, -0.0, subnormals, negative, and HDR inputs always produce [+0.0, 1.0].
    let weird = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -5.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0f32.next_down(),
        1.0,
        2.5,
        f32::MAX,
    ];
    for &m in &BlendMode::ALL {
        for (i, &b) in weird.iter().enumerate() {
            for (j, &s) in weird.iter().enumerate() {
                let out = m.blend_rgb(
                    [
                        b,
                        weird[(i + 3) % weird.len()],
                        weird[(i + 7) % weird.len()],
                    ],
                    [
                        s,
                        weird[(j + 5) % weird.len()],
                        weird[(j + 1) % weird.len()],
                    ],
                );
                for v in out {
                    assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{m:?}: {out:?}");
                    assert_ne!(v.to_bits(), (-0.0f32).to_bits(), "{m:?}: -0.0");
                }
            }
        }
    }
}

#[test]
fn blend_alpha_modes_consistency_and_noop_preservation() {
    let premul = |p: [f32; 4]| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]];
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;

    for &mode in &BlendMode::ALL {
        for _ in 0..32 {
            let s = [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.05 + 0.95 * next_f32(&mut rng),
            ];
            let d = [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.05 + 0.95 * next_f32(&mut rng),
            ];
            let op = next_f32(&mut rng);
            let cov = next_f32(&mut rng);
            let st = mode.blend_pixel(s, d, AlphaMode::Straight, op, cov);
            let pm = mode.blend_pixel(premul(s), premul(d), AlphaMode::Premultiplied, op, cov);
            let st_pm = premul(st);
            for c in 0..3 {
                assert!(pm[c] <= pm[3], "{mode:?}: premul rgb > a: {pm:?}");
                if mode == BlendMode::HardMix && (s[c] + d[c] - 1.0).abs() < 1e-5 {
                    continue;
                }
                assert!(
                    (pm[c] - st_pm[c]).abs() < 2e-5,
                    "{mode:?} c={c}: pm={pm:?} st_pm={st_pm:?}"
                );
            }
            assert!((pm[3] - st_pm[3]).abs() < 1e-6);

            let oq = mode.blend_pixel(s, d, AlphaMode::Opaque, 0.5, 1.0);
            assert_eq!(oq[3], 1.0);
        }
    }

    // Match PorterDuff on premultiplied Over / Multiply / Screen.
    let ps = [0.4f32, 0.1, 0.2, 0.5];
    let pd = [0.1f32, 0.3, 0.2, 0.6];
    for (bm, pd_op) in [
        (BlendMode::Normal, PorterDuff::Over),
        (BlendMode::Multiply, PorterDuff::Multiply),
        (BlendMode::Screen, PorterDuff::Screen),
    ] {
        let got = bm.blend_pixel(ps, pd, AlphaMode::Premultiplied, 1.0, 0.5);
        let exp = pd_op.compose_pixel_masked(ps, pd, 0.5);
        for c in 0..4 {
            assert!((got[c] - exp[c]).abs() < 1e-6, "{bm:?}: {got:?} vs {exp:?}");
        }
    }

    // Super-luminescent premul clamps cleanly to rgb <= a.
    let sup = BlendMode::Normal.blend_pixel(
        [0.9, 2.0, -0.5, 0.5],
        [0.8, 0.0, 0.0, 0.25],
        AlphaMode::Premultiplied,
        1.0,
        1.0,
    );
    assert!(sup[0] <= sup[3] && sup[1] <= sup[3] && sup[2] <= sup[3]);
    assert!((sup[1] - 0.5).abs() < 1e-6);

    // Zero effective alpha preserves dst bit-identically (including custom NaN & -0.0).
    let sentinel = [f32::from_bits(0x7fc0_1234), -0.0, f32::INFINITY, 42.0];
    let src = [0.7, 0.2, 0.9, 1.0];
    for alpha in [
        AlphaMode::Straight,
        AlphaMode::Premultiplied,
        AlphaMode::Opaque,
    ] {
        for (op, cov) in [
            (0.0, 1.0),
            (-0.0, 1.0),
            (1.0, 0.0),
            (1.0, -0.0),
            (1.0, f32::NAN),
            (1.0, f32::INFINITY),
            (1.0, f32::NEG_INFINITY),
            (f32::from_bits(1), 0.25), // subnormal underflow to 0.0
        ] {
            let out = BlendMode::SoftLight.blend_pixel(src, sentinel, alpha, op, cov);
            assert_rgba_bits_eq(&[out], &[sentinel], "noop eff==0");
        }
    }
    for alpha in [AlphaMode::Straight, AlphaMode::Premultiplied] {
        let out = BlendMode::Overlay.blend_pixel([0.5, 0.5, 0.5, 0.0], sentinel, alpha, 1.0, 1.0);
        assert_rgba_bits_eq(&[out], &[sentinel], "noop src.a==0");
    }

    // with_coverage matches constant mask buffer to 0 ULP.
    let opts = BlendOptions::new(BlendMode::SoftLight).with_opacity(0.63);
    let folded = opts.with_coverage(0.41).unwrap();
    let s_buf = vec![[0.2, 0.8, 0.4, 0.7], [0.9, 0.1, 0.6, 1.0]];
    let mut d1 = vec![[0.5, 0.3, 0.7, 0.9], [0.1, 0.9, 0.2, 0.4]];
    let mut d2 = d1.clone();
    blend_rgba_f32(2, 1, &s_buf, &mut d1, opts, Some(&[0.41, 0.41])).unwrap();
    blend_rgba_f32(2, 1, &s_buf, &mut d2, folded, None).unwrap();
    assert_rgba_bits_eq(&d1, &d2, "with_coverage 0-ULP");

    // Strided tile + validation errors.
    let s_tile = vec![[1.0, 0.0, 0.0, 1.0]; 10];
    let mut d_tile = vec![[0.0, 0.0, 1.0, 1.0]; 10];
    let m_tile = vec![1.0, 0.0, 9.0, 0.5, 1.0, 9.0];
    blend_tile_rgba_f32(
        2,
        2,
        (&s_tile, 4),
        (&mut d_tile, 5),
        BlendOptions::new(BlendMode::Normal),
        Some((&m_tile, 3)),
    )
    .unwrap();
    assert_eq!(d_tile[0], [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(d_tile[1], [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(d_tile[2], [0.0, 0.0, 1.0, 1.0]); // padding untouched
    assert_eq!(d_tile[5], [0.5, 0.0, 0.5, 1.0]);
    assert_eq!(d_tile[6], [1.0, 0.0, 0.0, 1.0]);

    assert!(opts.with_opacity(f32::NAN).validate().is_err());
    assert!(opts.with_opacity(-0.01).validate().is_err());
    assert!(opts.with_opacity(1.01).validate().is_err());
    assert!(opts.with_coverage(1.5).is_err());
    assert!(blend_rgba_f32(0, 1, &[], &mut [], opts, None).is_err());
    assert!(blend_span_rgba_f32(&s_buf[..1], &mut d1, opts, None).is_err());
    assert!(blend_span_rgba_f32(&s_buf, &mut d1, opts, Some(&[1.0])).is_err());
    assert!(
        blend_tile_rgba_f32(2, 2, (&s_tile, usize::MAX), (&mut d_tile, 2), opts, None).is_err()
    );
    assert!(
        blend_tile_rgba_f32(
            2,
            2,
            (&s_tile, 2),
            (&mut d_tile, 2),
            opts,
            Some((&m_tile, usize::MAX))
        )
        .is_err()
    );
}

#[test]
fn analytical_gradient_masks_and_conservative_classification() {
    let budget = ResourceBudget::default();
    let lin = LinearGradientMask {
        start: [100.0, 0.0],
        end: [300.0, 0.0],
        feather: 1.0,
        falloff: MaskFalloff::Linear,
        invert: false,
    };
    let pl = lin.prepare().unwrap();
    assert_eq!(pl.eval_at(50.0, 0.0), 1.0);
    assert_eq!(pl.eval_at(100.0, 0.0), 1.0);
    assert!((pl.eval_at(200.0, 77.0) - 0.5).abs() < 1e-6);
    assert_eq!(pl.eval_at(300.0, 0.0), 0.0);
    assert_eq!(pl.eval_at(350.0, 0.0), 0.0);

    // Hard step (feather = 0 and 1e-20).
    for feather in [0.0, 1.0e-20] {
        let p = LinearGradientMask { feather, ..lin }.prepare().unwrap();
        assert_eq!(p.eval_at(200.0, 0.0), 1.0);
        assert_eq!(p.eval_at(200.01, 0.0), 0.0);
    }

    // Rotated radial ellipse (90 deg swaps rx/ry).
    let rad90 = RadialGradientMask {
        center: [50.0, 50.0],
        radii: [40.0, 10.0],
        rotation_rad: FRAC_PI_2,
        feather: 0.5,
        falloff: MaskFalloff::Smoothstep,
        invert: false,
    }
    .prepare()
    .unwrap();
    assert_eq!(rad90.eval_at(50.0, 50.0), 1.0);
    assert_eq!(rad90.eval_at(50.0, 70.0), 1.0); // r = 0.5 along rotated major axis
    assert_eq!(rad90.eval_at(50.0, 90.0), 0.0); // r = 1.0 along rotated major axis
    assert_eq!(rad90.eval_at(60.0, 50.0), 0.0); // r = 1.0 along rotated minor axis

    // Conservative tile classification soundness + 0-ULP eval_with_summary vs eval_into.
    let (w, h) = (771u32, 517u32);
    let mut specs = Vec::new();
    for falloff in [MaskFalloff::Smoothstep, MaskFalloff::Linear] {
        for invert in [false, true] {
            for feather in [0.0, 0.5, 1.0] {
                specs.push(MaskSpec::Linear(LinearGradientMask {
                    start: [180.0, 120.0],
                    end: [540.0, 390.0],
                    feather,
                    falloff,
                    invert,
                }));
            }
            for rot in [0.0, FRAC_PI_6, FRAC_PI_4, -2.3] {
                specs.push(MaskSpec::Radial(RadialGradientMask {
                    center: [380.0, 260.0],
                    radii: [220.0, 110.0],
                    rotation_rad: rot,
                    feather: 0.4,
                    falloff,
                    invert,
                }));
            }
        }
    }
    let mut direct = vec![0.0f32; (w * h) as usize];
    for spec in specs {
        let prep = spec.prepare().unwrap();
        prep.eval_into(w, h, None, &mut direct).unwrap();
        let exact = MaskTileSummary::from_mask(w, h, &direct, &budget).unwrap();
        for ty in 0..exact.rows() {
            for tx in 0..exact.cols() {
                let r = exact.tile_rect(tx, ty).unwrap();
                let cons = prep.classify_tile_conservative(r.x, r.y, r.width, r.height);
                let ex = exact.get(tx, ty).unwrap();
                if cons != TileMaskCoverage::Partial {
                    assert_eq!(cons, ex, "unsound classify at ({tx},{ty}) for {spec:?}");
                }
            }
        }
        let (buf, sum) = prep
            .eval_with_summary_parallel(w, h, None, &budget, Some(4))
            .unwrap();
        assert_f32_bits_eq(&buf, &direct, "eval_with_summary_parallel");
        assert_eq!(sum, exact);
    }

    // 1x1 mask and validation errors.
    let (one, sum1) = lin.eval_with_summary(1, 1, &budget).unwrap();
    assert_eq!(one, [1.0]);
    assert_eq!(sum1.get(0, 0), Some(TileMaskCoverage::Uniform(1.0)));

    assert!(
        LinearGradientMask {
            start: [1.0, 1.0],
            end: [1.0, 1.0],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        LinearGradientMask {
            start: [MAX_MASK_COORD * 2.0, 0.0],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        LinearGradientMask {
            feather: f32::NAN,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RadialGradientMask {
            radii: [MIN_MASK_SPAN * 0.5, 1.0],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RadialGradientMask {
            rotation_rad: MAX_MASK_ROTATION_RAD + 1.0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn luminosity_and_color_range_masks() {
    let budget = ResourceBudget::default();

    // LuminosityRangeMask: exact 1.0 inside [lo, hi], zero cancellation at large lo + tiny feather.
    let lum_hi = LuminosityRangeMask {
        lo: 1000.0,
        hi: 1000.0,
        feather: 1.0e-6,
        invert: false,
    }
    .prepare()
    .unwrap();
    assert_eq!(lum_hi.eval_rgba([1000.0, 1000.0, 1000.0, 0.0]), 1.0);
    assert_eq!(lum_hi.eval_rgba([1001.0, 1001.0, 1001.0, 1.0]), 0.0);

    let lum = LuminosityRangeMask {
        lo: 0.25,
        hi: 0.75,
        feather: 0.25,
        invert: false,
    }
    .prepare()
    .unwrap();
    assert_eq!(lum.eval_rgba([0.0, 0.0, 0.0, 1.0]), 0.0);
    assert!((lum.eval_rgba([0.125, 0.125, 0.125, 1.0]) - 0.5).abs() < 1e-6);
    assert_eq!(lum.eval_rgba([0.5, 0.5, 0.5, 1.0]), 1.0);
    assert!((lum.eval_rgba([0.875, 0.875, 0.875, 1.0]) - 0.5).abs() < 1e-6);
    assert_eq!(lum.eval_rgba([1.0, 1.0, 1.0, 1.0]), 0.0);
    assert_eq!(lum.eval_rgba([f32::NAN, f32::INFINITY, -5.0, 1.0]), 0.0);
    assert_eq!(lum.eval_rgba([f32::MAX, f32::MAX, f32::MAX, 1.0]), 0.0);

    let lum_hard = LuminosityRangeMask {
        lo: 0.0,
        hi: 0.5,
        feather: 0.0,
        invert: true,
    }
    .prepare()
    .unwrap();
    assert_eq!(lum_hard.eval_rgba([-1.0, -1.0, -1.0, 1.0]), 0.0); // clamped to 0.0, inside, inverted
    assert_eq!(lum_hard.eval_rgba([0.5, 0.5, 0.5, 1.0]), 0.0);
    assert_eq!(lum_hard.eval_rgba([0.51, 0.51, 0.51, 1.0]), 1.0);

    // ColorRangeMask: self-match, extreme HDR from_linear_srgb, hue wrap 355° -> 5°.
    let sample = [0.6, 0.15, 0.25];
    let mut cm = ColorRangeMask::from_linear_srgb(sample);
    cm.distance_tolerance = 0.0;
    cm.chroma_tolerance = 0.0;
    cm.hue_tolerance_deg = 0.0;
    cm.smoothness = 0.0;
    assert_eq!(cm.prepare().unwrap().eval_rgba([0.6, 0.15, 0.25, 0.2]), 1.0);
    assert!(
        ColorRangeMask::from_linear_srgb([f32::MAX, f32::NAN, -10.0])
            .validate()
            .is_ok()
    );

    let a355 = 355.0f32.to_radians();
    let a005 = 5.0f32.to_radians();
    let a040 = 40.0f32.to_radians();
    let c = 0.12f32;
    let rgb_005 = oklab_to_linear_srgb([0.6, c * a005.cos(), c * a005.sin()]);
    let rgb_040 = oklab_to_linear_srgb([0.6, c * a040.cos(), c * a040.sin()]);
    let wrap = ColorRangeMask {
        target_oklab: [0.6, c * a355.cos(), c * a355.sin()],
        distance_tolerance: 1.0,
        chroma_tolerance: 1.0,
        hue_tolerance_deg: 15.0,
        smoothness: 0.0,
        invert: false,
    }
    .prepare()
    .unwrap();
    assert_eq!(
        wrap.eval_rgba([rgb_005[0], rgb_005[1], rgb_005[2], 1.0]),
        1.0
    );
    assert_eq!(
        wrap.eval_rgba([rgb_040[0], rgb_040[1], rgb_040[2], 1.0]),
        0.0
    );
    // Achromatic pixel gets 0.0 against chromatic hue-gated target.
    assert_eq!(wrap.eval_rgba([0.3, 0.3, 0.3, 1.0]), 0.0);

    // Achromatic target disables hue gating even with hue_tolerance_deg = 0.
    let neutral = ColorRangeMask {
        target_oklab: [0.5, 0.0, 0.0],
        distance_tolerance: 0.5,
        chroma_tolerance: 0.5,
        hue_tolerance_deg: 0.0,
        smoothness: 0.0,
        invert: false,
    }
    .prepare()
    .unwrap();
    assert!(!neutral.use_hue);
    assert_eq!(neutral.eval_rgba([0.2, 0.2, 0.2, 1.0]), 1.0);

    // Validation & missing-RGBA errors.
    assert!(
        LuminosityRangeMask {
            lo: 0.6,
            hi: 0.4,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        LuminosityRangeMask {
            hi: MAX_MASK_RANGE_LUMA * 2.0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ColorRangeMask {
            target_oklab: [MAX_COLOR_RANGE_TOLERANCE + 0.1, 0.0, 0.0],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ColorRangeMask {
            target_oklab: [0.5, MAX_COLOR_RANGE_AB + 0.1, 0.0],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        ColorRangeMask {
            hue_tolerance_deg: MAX_COLOR_RANGE_HUE_DEG + 1.0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    let prep_lum = PreparedMask::Luminosity(lum);
    assert!(prep_lum.eval_with_summary(2, 2, None, &budget).is_err());
    assert!(
        prep_lum
            .eval_with_summary(2, 2, Some(&[[0.0; 4]; 3]), &budget)
            .is_err()
    );
}

#[test]
fn mask_tile_summary_and_halo_dilation() {
    let budget = ResourceBudget::default();
    assert_eq!(MASK_SUMMARY_TILE_SIZE, 256);
    assert_eq!(sanitize_mask_coverage(f32::NAN).to_bits(), 0);
    assert_eq!(sanitize_mask_coverage(f32::INFINITY).to_bits(), 0);
    assert_eq!(sanitize_mask_coverage(-0.0).to_bits(), 0);
    assert_eq!(sanitize_mask_coverage(3.0), 1.0);

    // 769x513 -> 4x3 tiles (edge tiles 1 px wide / 1 px tall).
    let (w, h) = (769u32, 513u32);
    let mut mask = vec![0.0f32; (w * h) as usize];
    // Tile (0,0): mixed non-finite / -0.0 / negative -> still Empty.
    mask[0] = f32::NAN;
    mask[1] = f32::INFINITY;
    mask[2] = f32::NEG_INFINITY;
    mask[3] = -0.0;
    mask[4] = -2.0;
    // Tile (1,0): all >= 1.0 -> Uniform(1.0).
    for y in 0..256usize {
        for x in 256..512usize {
            mask[y * w as usize + x] = if (x + y) % 2 == 0 { 1.0 } else { 5.0 };
        }
    }
    // Tile (3,0): 1x256, 0.5 and 0.5.next_up() -> Partial.
    for y in 0..256usize {
        mask[y * w as usize + 768] = 0.5;
    }
    mask[768] = 0.5f32.next_up();

    let sum = MaskTileSummary::from_mask(w, h, &mask, &budget).unwrap();
    assert_eq!((sum.cols(), sum.rows(), sum.tile_count()), (4, 3, 12));
    assert_eq!(sum.get(0, 0), Some(TileMaskCoverage::Empty));
    assert_eq!(sum.get(1, 0), Some(TileMaskCoverage::Uniform(1.0)));
    assert_eq!(sum.get(3, 0), Some(TileMaskCoverage::Partial));
    assert_eq!(sum.get(4, 0), None);
    assert_eq!(
        (sum.empty_tiles(), sum.uniform_tiles(), sum.partial_tiles()),
        (10, 1, 1)
    );

    // Halo dilation.
    assert_eq!(sum.halo_coverage(0, 0, 0), Some(TileMaskCoverage::Empty));
    assert_eq!(sum.halo_coverage(0, 0, 1), Some(TileMaskCoverage::Partial));
    assert_eq!(sum.halo_coverage(0, 2, 256), Some(TileMaskCoverage::Empty));
    assert_eq!(
        sum.halo_coverage(0, 2, 257),
        Some(TileMaskCoverage::Partial)
    );
    assert_eq!(
        sum.halo_coverage(0, 2, u32::MAX),
        Some(TileMaskCoverage::Partial)
    );
    let dil = sum.dilate_halo(16, &budget).unwrap();
    assert_eq!(dil.get(0, 2), Some(TileMaskCoverage::Empty));
    assert_eq!(dil.get(1, 1), Some(TileMaskCoverage::Partial));

    // from_tiles validation.
    for bad in [0.0, -0.0, -0.5, 1.01, f32::NAN, f32::INFINITY] {
        assert!(
            MaskTileSummary::from_tiles(1, 1, vec![TileMaskCoverage::Uniform(bad)], &budget)
                .is_err()
        );
    }
    assert!(MaskTileSummary::from_tiles(257, 1, vec![TileMaskCoverage::Empty], &budget).is_err());

    // ResourceBudget enforcement.
    let mut tiny = budget.clone();
    tiny.max_tile_count = 4;
    assert!(MaskTileSummary::uniform(769, 513, 1.0, &tiny).is_err());
    let mut tiny_mem = budget.clone();
    tiny_mem.max_live_bytes = 4;
    assert!(MaskTileSummary::uniform(256, 256, 1.0, &tiny_mem).is_err());
}

fn untiled_guided_oracle_f64(
    w: usize,
    h: usize,
    guide: &[[f32; 4]],
    mask: &[f32],
    r: usize,
    eps: f64,
) -> Vec<f64> {
    let box_mean = |src: &[f64]| -> Vec<f64> {
        let mut tmp = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                let s: f64 = src[y * w + lo..=y * w + hi].iter().sum();
                tmp[y * w + x] = s / ((hi - lo + 1) as f64);
            }
        }
        let mut dst = vec![0.0f64; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            let inv = 1.0 / ((hi - lo + 1) as f64);
            for x in 0..w {
                let mut s = 0.0f64;
                for yy in lo..=hi {
                    s += tmp[yy * w + x];
                }
                dst[y * w + x] = s * inv;
            }
        }
        dst
    };
    let n = w * h;
    let mut gi = vec![0.0f64; n];
    let mut gp = vec![0.0f64; n];
    let mut gii = vec![0.0f64; n];
    let mut gip = vec![0.0f64; n];
    for k in 0..n {
        let px = guide[k];
        let sf = |v: f32| if v.is_finite() { v } else { 0.0 };
        let l = ((0.2126 * sf(px[0]) + 0.7152 * sf(px[1])) + 0.0722 * sf(px[2])).clamp(0.0, 1.0);
        let iv = f64::from(l);
        let pv = f64::from(sanitize_mask_coverage(mask[k]));
        gi[k] = iv;
        gp[k] = pv;
        gii[k] = iv * iv;
        gip[k] = iv * pv;
    }
    let mi = box_mean(&gi);
    let mp = box_mean(&gp);
    let mii = box_mean(&gii);
    let mip = box_mean(&gip);
    let mut a = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    for k in 0..n {
        let var = (mii[k] - mi[k] * mi[k]).max(0.0);
        let cov = mip[k] - mi[k] * mp[k];
        a[k] = cov / (var + eps);
        b[k] = mp[k] - a[k] * mi[k];
    }
    let ma = box_mean(&a);
    let mb = box_mean(&b);
    (0..n)
        .map(|k| (ma[k] * gi[k] + mb[k]).clamp(0.0, 1.0))
        .collect()
}

#[test]
fn guided_edge_refine_oracle_and_sparse_determinism() {
    let budget = ResourceBudget::default();

    // radius = 0 sanitize-only identity + 1x1.
    let g0 = GuidedEdgeRefine {
        radius: 0,
        eps: 1.0e-3,
    };
    assert_eq!(g0.halo_radius(), 0);
    assert_eq!(g0.scratch_bytes_per_worker(64, 64).unwrap(), 0);
    let id = g0
        .refine_rgba_f32(4, 1, &[[0.5; 4]; 4], &[f32::NAN, -0.0, 0.4, 2.0], &budget)
        .unwrap();
    assert_f32_bits_eq(&id, &[0.0, 0.0, 0.4, 1.0], "guided r=0");

    // Step-edge preservation: sharp guide preserves step much more strongly than flat guide.
    let (ew, eh) = (64u32, 16u32);
    let mut sharp_guide = vec![[0.0; 4]; (ew * eh) as usize];
    let flat_guide = vec![[0.5; 4]; (ew * eh) as usize];
    let mut step_mask = vec![0.0f32; (ew * eh) as usize];
    for y in 0..eh as usize {
        for x in 0..ew as usize {
            let v = if x < 32 { 0.0 } else { 1.0 };
            sharp_guide[y * ew as usize + x] = [v, v, v, 1.0];
            step_mask[y * ew as usize + x] = v;
        }
    }
    let gr = GuidedEdgeRefine {
        radius: 6,
        eps: 1.0e-4,
    };
    let out_sharp = gr
        .refine_rgba_f32(ew, eh, &sharp_guide, &step_mask, &budget)
        .unwrap();
    let out_flat = gr
        .refine_rgba_f32(ew, eh, &flat_guide, &step_mask, &budget)
        .unwrap();
    let mid = 8 * ew as usize;
    assert!(out_sharp[mid + 32] - out_sharp[mid + 31] > 0.99);
    assert!(out_flat[mid + 32] - out_flat[mid + 31] < 0.25);

    // Untiled f64 oracle across a 256x256 tile boundary (300x290).
    let (ow, oh) = (300u32, 290u32);
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut guide = vec![[0.0; 4]; (ow * oh) as usize];
    let mut mask = vec![0.0f32; (ow * oh) as usize];
    for k in 0..guide.len() {
        guide[k] = [
            next_f32(&mut rng),
            next_f32(&mut rng),
            next_f32(&mut rng),
            1.0,
        ];
        mask[k] = next_f32(&mut rng);
    }
    guide[255] = [f32::NAN, f32::INFINITY, -1.0, 0.0];
    mask[256] = f32::NAN;
    mask[257] = 1.7;
    for (radius, eps) in [(1, 1.0e-3), (5, 1.0e-3), (12, 1.0e-8)] {
        let p = GuidedEdgeRefine { radius, eps };
        let got = p.refine_rgba_f32(ow, oh, &guide, &mask, &budget).unwrap();
        let exp = untiled_guided_oracle_f64(
            ow as usize,
            oh as usize,
            &guide,
            &mask,
            radius as usize,
            f64::from(eps),
        );
        let max_err = got
            .iter()
            .zip(exp.iter())
            .map(|(&g, &e)| (f64::from(g) - e).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-6, "r={radius} eps={eps} max_err={max_err}");
    }

    // 0-ULP parity: unsummarized 1T vs sparse parallel (1T, 4T, 12T) vs _into (garbage-filled).
    let (sw, sh) = (1024u32, 512u32); // 4x2 tiles
    let mut s_guide = vec![[0.0; 4]; (sw * sh) as usize];
    let mut s_mask = vec![0.0f32; (sw * sh) as usize];
    for y in 0..sh as usize {
        for x in 0..sw as usize {
            let v = ((x * 17 + y * 31) % 251) as f32 / 250.0;
            s_guide[y * sw as usize + x] = [v, v * 0.8, 1.0 - v, 1.0];
            if x < 256 && y < 256 {
                s_mask[y * sw as usize + x] = if x < 128 { 0.0 } else { 0.75 };
            }
        }
    }
    let sum = MaskTileSummary::from_mask(sw, sh, &s_mask, &budget).unwrap();
    let p = GuidedEdgeRefine {
        radius: 8,
        eps: 1.0e-3,
    };
    let ref_out = p
        .refine_rgba_f32(sw, sh, &s_guide, &s_mask, &budget)
        .unwrap();
    for workers in [Some(1), Some(4), Some(12), Some(32)] {
        let (got, stats) = p
            .refine_rgba_f32_sparse_parallel(&s_guide, &s_mask, &sum, &budget, workers)
            .unwrap();
        assert_eq!(stats.empty_tiles, 4); // cols 2 and 3 (4 tiles) completely outside 16px halo
        assert_eq!(stats.partial_tiles, 4);
        assert!(stats.workers_used <= MAX_GRADE_WORKERS);
        assert_f32_bits_eq(&got, &ref_out, &format!("guided sparse {workers:?}"));
    }
    let mut into = vec![99.0f32; (sw * sh) as usize];
    p.refine_rgba_f32_sparse_into_parallel(&s_guide, &s_mask, &mut into, &sum, &budget, Some(4))
        .unwrap();
    assert_f32_bits_eq(&into, &ref_out, "guided sparse into");

    // Constant Uniform(0.37) exact preservation + zero-scratch budget on uniform/empty.
    let u_mask = vec![0.37f32; 64 * 64];
    let u_guide = vec![[0.2, 0.5, 0.9, 1.0]; 64 * 64];
    let u_sum = MaskTileSummary::from_mask(64, 64, &u_mask, &budget).unwrap();
    let mut exact_out_budget = budget.clone();
    exact_out_budget.max_live_bytes = (64 * 64 * 4) as u64;
    let (u_out, u_stats) = p
        .refine_rgba_f32_sparse_parallel(&u_guide, &u_mask, &u_sum, &exact_out_budget, Some(4))
        .unwrap();
    assert_eq!(u_stats.uniform_tiles, 1);
    assert_f32_bits_eq(&u_out, &u_mask, "guided uniform 0.37");
    let u_ref = p
        .refine_rgba_f32(64, 64, &u_guide, &u_mask, &budget)
        .unwrap();
    assert_f32_bits_eq(&u_ref, &u_mask, "guided uniform unsummarized");

    // Budget scale-down to 1 worker and fail-closed below 1 worker.
    let one_scratch = p.scratch_bytes_per_worker(sw, sh).unwrap();
    let mut one_w_budget = budget.clone();
    one_w_budget.max_live_bytes = one_scratch;
    let stats_1w = p
        .refine_rgba_f32_sparse_into_parallel(
            &s_guide,
            &s_mask,
            &mut into,
            &sum,
            &one_w_budget,
            Some(12),
        )
        .unwrap();
    assert_eq!(stats_1w.workers_used, 1);
    assert_f32_bits_eq(&into, &ref_out, "guided 1w budget");
    one_w_budget.max_live_bytes = one_scratch - 1;
    assert!(
        p.refine_rgba_f32_sparse_into_parallel(
            &s_guide,
            &s_mask,
            &mut into,
            &sum,
            &one_w_budget,
            Some(12)
        )
        .is_err()
    );

    // Validation bounds.
    assert!(
        GuidedEdgeRefine {
            radius: MAX_GUIDED_REFINE_RADIUS,
            eps: MIN_GUIDED_REFINE_EPS
        }
        .validate()
        .is_ok()
    );
    assert!(
        GuidedEdgeRefine {
            radius: MAX_GUIDED_REFINE_RADIUS + 1,
            eps: 1.0e-3
        }
        .validate()
        .is_err()
    );
    assert!(
        GuidedEdgeRefine {
            radius: 4,
            eps: MAX_GUIDED_REFINE_EPS * 2.0
        }
        .validate()
        .is_err()
    );
    assert!(
        GuidedEdgeRefine {
            radius: 4,
            eps: f32::NAN
        }
        .validate()
        .is_err()
    );
}

#[test]
fn sparse_halo_scheduler_and_blend_determinism() {
    let budget = ResourceBudget::default();

    // 1024x1024 (16 tiles): Empty (0%), Uniform (100%), and sparse (2/16 = 12.5%).
    let (w, h) = (1024u32, 1024u32);
    let n = (w * h) as usize;
    let mut rng = 0xfeed_face_cafe_babeu64;
    let src: Vec<[f32; 4]> = (0..n)
        .map(|_| {
            [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.2 + 0.8 * next_f32(&mut rng),
            ]
        })
        .collect();
    let mut dst_base: Vec<[f32; 4]> = (0..n)
        .map(|_| {
            [
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                0.3 + 0.7 * next_f32(&mut rng),
            ]
        })
        .collect();
    // Place NaN sentinel inside an empty tile (0, 0).
    dst_base[0] = [f32::from_bits(0x7fc0_beef), -0.0, f32::INFINITY, 1.0];

    let opts = BlendOptions::new(BlendMode::Hue).with_opacity(0.73);

    // Empty (0%).
    let empty_sum = MaskTileSummary::uniform(w, h, 0.0, &budget).unwrap();
    let mut d_empty = dst_base.clone();
    let st = blend_rgba_f32_sparse_parallel(&src, &mut d_empty, opts, None, &empty_sum, Some(12))
        .unwrap();
    assert_eq!(
        (st.empty_tiles, st.active_tiles(), st.workers_used),
        (16, 0, 1)
    );
    assert_rgba_bits_eq(&d_empty, &dst_base, "empty 0%");

    // Uniform (100%) with mask = None matches full mask buffer 0-ULP.
    let u_sum = MaskTileSummary::uniform(w, h, 0.65, &budget).unwrap();
    let u_mask = vec![0.65f32; n];
    let mut d_ref = dst_base.clone();
    blend_rgba_f32(w, h, &src, &mut d_ref, opts, Some(&u_mask)).unwrap();
    let mut d_u = dst_base.clone();
    let st_u =
        blend_rgba_f32_sparse_parallel(&src, &mut d_u, opts, None, &u_sum, Some(12)).unwrap();
    assert_eq!(st_u.uniform_tiles, 16);
    assert!(st_u.workers_used <= MAX_GRADE_WORKERS);
    assert_rgba_bits_eq(&d_u, &d_ref, "uniform 100%");

    // Sparse: tile (1, 1) Uniform(0.5), tile (2, 1) Partial, rest Empty.
    let mut sp_mask = vec![0.0f32; n];
    for y in 256..512usize {
        for x in 256..512usize {
            sp_mask[y * w as usize + x] = 0.5;
        }
        for x in 512..768usize {
            sp_mask[y * w as usize + x] = ((x - 512) as f32) / 255.0;
        }
    }
    let sp_sum = MaskTileSummary::from_mask(w, h, &sp_mask, &budget).unwrap();
    let mut sp_ref = dst_base.clone();
    blend_rgba_f32(w, h, &src, &mut sp_ref, opts, Some(&sp_mask)).unwrap();
    for req in [Some(1), Some(2), Some(4), Some(12), Some(64), None] {
        let mut got = dst_base.clone();
        let st = blend_rgba_f32_sparse_parallel(&src, &mut got, opts, Some(&sp_mask), &sp_sum, req)
            .unwrap();
        assert_eq!(
            (st.empty_tiles, st.uniform_tiles, st.partial_tiles),
            (14, 1, 1)
        );
        assert!((1..=MAX_GRADE_WORKERS).contains(&st.workers_used));
        assert_rgba_bits_eq(&got, &sp_ref, &format!("sparse {req:?}"));
    }
    let mut dense_mt = dst_base.clone();
    let used =
        blend_rgba_f32_parallel(&src, &mut dense_mt, opts, Some(&sp_mask), Some(64)).unwrap();
    assert!((1..=MAX_GRADE_WORKERS).contains(&used));
    assert_rgba_bits_eq(&dense_mt, &sp_ref, "dense mt");

    // Some(0) rejected even on empty summary / zero opacity; Partial requires mask.
    assert!(
        blend_rgba_f32_sparse_parallel(
            &src,
            &mut d_empty,
            opts.with_opacity(0.0),
            None,
            &empty_sum,
            Some(0)
        )
        .is_err()
    );
    assert!(blend_rgba_f32_parallel(&[], &mut [], opts.with_opacity(0.0), None, Some(0)).is_err());
    assert!(
        blend_rgba_f32_sparse_parallel(&src, &mut d_empty, opts, None, &sp_sum, Some(1)).is_err()
    );

    // Single-row 3072x256 (12x1 tiles): verify halo scheduler visits only active tiles
    // and can parallelize across columns in a single tile row with `halo = 1` expansion.
    let (rw, rh) = (3072u32, 256u32);
    let r_tiles: Vec<TileMaskCoverage> = (0..12)
        .map(|tx| {
            if tx < 8 {
                TileMaskCoverage::Uniform(1.0)
            } else {
                TileMaskCoverage::Empty
            }
        })
        .collect();
    let r_sum = MaskTileSummary::from_tiles(rw, rh, r_tiles, &budget).unwrap();
    let mut r_dst = vec![0u32; (rw * rh) as usize];
    let visited = AtomicUsize::new(0);
    let stats = try_for_each_sparse_halo_tile_with_scratch(
        &r_sum,
        &mut r_dst,
        SparseHaloConfig {
            halo: 1,
            max_workers: Some(12),
            scratch_bytes_per_worker: 64,
        },
        &budget,
        || Ok(1u32),
        |tag, job, mut tile| {
            assert!(job.coverage.is_active());
            visited.fetch_add(1, Ordering::Relaxed);
            for ly in 0..tile.height() {
                let row = tile.row_mut(ly);
                for (lx, v) in row.iter_mut().enumerate() {
                    *v = job.rect.tile.x + lx as u32 + *tag;
                }
                assert_eq!(tile.row(ly)[0], job.rect.tile.x + *tag);
            }
            Ok(())
        },
    )
    .unwrap();
    // tx=0..=7 active + tx=8 pulled in by halo=1 -> 9 active, 3 empty.
    assert_eq!((stats.active_tiles(), stats.empty_tiles), (9, 3));
    assert_eq!(visited.load(Ordering::Relaxed), 9);
    assert!(stats.workers_used <= 9);
    assert_eq!(r_dst[9 * 256], 0); // empty tile untouched
    assert_eq!(r_dst[8 * 256 + 5], 8 * 256 + 6);

    // Error propagation.
    let err = try_for_each_sparse_halo_tile_parallel(
        &r_sum,
        &mut r_dst,
        SparseHaloConfig {
            halo: 0,
            max_workers: Some(4),
            scratch_bytes_per_worker: 0,
        },
        &budget,
        |job, _| {
            if job.rect.tile.tx == 3 {
                Err(ImgError::malformed("boom", None))
            } else {
                Ok(())
            }
        },
    );
    assert!(err.is_err());
}
