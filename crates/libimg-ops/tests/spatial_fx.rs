#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use std::time::Instant;

use libimg_core::{ImgError, ResourceBudget};
use libimg_ops::{
    BandpassDetail, BilateralFilter, GuidedFilter, HighPass, LinearGradientMask,
    MASK_SUMMARY_TILE_SIZE, MAX_BANDPASS_CONTRAST, MAX_BILATERAL_RADIUS, MAX_BILATERAL_SIGMA_RANGE,
    MAX_BLUR_ANGLE_RAD, MAX_GRADE_WORKERS, MAX_GUIDED_FILTER_EPS, MAX_GUIDED_FILTER_RADIUS,
    MAX_MEDIAN_RADIUS, MAX_MOTION_BLUR_DISTANCE, MAX_RADIAL_BLUR_STEPS, MAX_RADIAL_CENTER,
    MAX_RADIAL_SPIN_RAD, MAX_RADIAL_ZOOM, MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_SAMPLE,
    MAX_SPATIAL_SIGMA, MIN_GUIDED_FILTER_EPS, MaskSpec, MaskTileSummary, MedianFilter, MotionBlur,
    RadialBlur, RadialGradientMask, SparseHaloConfig, SpatialFx, SpatialFxOptions,
    TileMaskCoverage, UnsharpMask, apply_spatial_fx_rgba_f32, apply_spatial_fx_rgba_f32_into,
    gaussian_kernel_1d, median3x3_row_rgba_f32_safe, sanitize_spatial_sample,
    try_for_each_sparse_halo_tile_parallel,
};

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn next_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn make_rgba(w: u32, h: u32, seed: u64, with_edges: bool) -> Vec<[f32; 4]> {
    let mut rng = seed;
    let n = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if with_edges && i < 6 {
            let edge = match i {
                0 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.37],
                1 => [-0.0, 1.0e9, -1.0e9, f32::from_bits(0x7fc0_1234)],
                2 => [0.0, 1.0, -0.5, -0.0],
                3 => [MAX_SPATIAL_SAMPLE, -MAX_SPATIAL_SAMPLE, 2.5, 1.75],
                4 => [f32::from_bits(1), f32::MIN_POSITIVE, -0.25, -0.5],
                _ => [0.8, 0.2, 0.6, 1.0],
            };
            out.push(edge);
        } else {
            out.push([
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
                next_f32(&mut rng),
            ]);
        }
    }
    out
}

fn assert_bits_eq(a: &[[f32; 4]], b: &[[f32; 4]], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                pa[c].to_bits(),
                pb[c].to_bits(),
                "{ctx}: px {i} ch {c}: {:#010x} ({}) != {:#010x} ({})",
                pa[c].to_bits(),
                pa[c],
                pb[c].to_bits(),
                pb[c],
            );
        }
    }
}

fn sf64(v: f32) -> f64 {
    f64::from(sanitize_spatial_sample(v))
}

fn clamp_idx(i: isize, len: usize) -> usize {
    i.clamp(0, (len - 1) as isize) as usize
}

fn gauss_ref_f64(src: &[[f32; 4]], w: usize, h: usize, sigma: f32) -> Vec<[f64; 3]> {
    let k = gaussian_kernel_1d(sigma);
    let r = (k.len() / 2) as isize;
    let mut out = vec![[0.0f64; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f64; 3];
            for dy in -r..=r {
                let wy = f64::from(k[(dy + r) as usize]);
                let sy = clamp_idx(y as isize + dy, h);
                for dx in -r..=r {
                    let wt = wy * f64::from(k[(dx + r) as usize]);
                    let sx = clamp_idx(x as isize + dx, w);
                    let p = src[sy * w + sx];
                    for c in 0..3 {
                        acc[c] += wt * sf64(p[c]);
                    }
                }
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn brute_halo_coverage(
    tiles: &[TileMaskCoverage],
    cols: usize,
    rows: usize,
    tx: usize,
    ty: usize,
    halo: u32,
) -> TileMaskCoverage {
    let tr = halo.div_ceil(MASK_SUMMARY_TILE_SIZE) as usize;
    let x0 = tx.saturating_sub(tr);
    let x1 = tx.saturating_add(tr).min(cols - 1);
    let y0 = ty.saturating_sub(tr);
    let y1 = ty.saturating_add(tr).min(rows - 1);
    let first = tiles[y0 * cols + x0];
    if first == TileMaskCoverage::Partial {
        return TileMaskCoverage::Partial;
    }
    for y in y0..=y1 {
        for x in x0..=x1 {
            if tiles[y * cols + x] != first {
                return TileMaskCoverage::Partial;
            }
        }
    }
    first
}

#[test]
fn w2_polish_mask_summary_dilation_and_eval_row_parity() {
    let budget = ResourceBudget::default();
    let (cols, rows) = (9usize, 7usize);
    let (w, h) = (
        (cols as u32 - 1) * MASK_SUMMARY_TILE_SIZE + 13,
        (rows as u32 - 1) * MASK_SUMMARY_TILE_SIZE + 29,
    );
    let mut rng = 0x51a7_2026u64;
    for case in 0..5 {
        let tiles: Vec<TileMaskCoverage> = (0..cols * rows)
            .map(|i| match case {
                0 => TileMaskCoverage::Empty,
                1 => TileMaskCoverage::Uniform(0.5),
                2 => {
                    if i == cols * rows / 2 {
                        TileMaskCoverage::Uniform(0.75)
                    } else {
                        TileMaskCoverage::Uniform(0.25)
                    }
                }
                3 => {
                    if i == 0 || i == cols * rows - 1 {
                        TileMaskCoverage::Partial
                    } else {
                        TileMaskCoverage::Empty
                    }
                }
                _ => match next_u64(&mut rng) % 10 {
                    0..=5 => TileMaskCoverage::Empty,
                    6..=7 => TileMaskCoverage::Uniform(0.5),
                    8 => TileMaskCoverage::Uniform(1.0),
                    _ => TileMaskCoverage::Partial,
                },
            })
            .collect();
        let summary = MaskTileSummary::from_tiles(w, h, tiles.clone(), &budget).unwrap();
        for halo in [0u32, 1, 255, 256, 257, 512, 1024, u32::MAX] {
            let dil = summary.dilate_halo(halo, &budget).unwrap();
            for ty in 0..rows {
                for tx in 0..cols {
                    let exp = brute_halo_coverage(&tiles, cols, rows, tx, ty, halo);
                    assert_eq!(
                        summary.halo_coverage(tx as u32, ty as u32, halo),
                        Some(exp),
                        "halo_coverage case={case} halo={halo} ({tx},{ty})"
                    );
                    assert_eq!(
                        dil.get(tx as u32, ty as u32),
                        Some(exp),
                        "dilate_halo case={case} halo={halo} ({tx},{ty})"
                    );
                }
            }
        }
    }

    // Large 128x128 tile grid (32768x32768): O(T) instant return for u32::MAX
    // on empty, global-uniform, and mixed grids (no O(T^2) blowup).
    let big_budget = ResourceBudget {
        max_width: 65_536,
        max_height: 65_536,
        max_pixels: 1u64 << 32,
        ..ResourceBudget::default()
    };
    let (bw, bh) = (128 * MASK_SUMMARY_TILE_SIZE, 128 * MASK_SUMMARY_TILE_SIZE);
    let empty = MaskTileSummary::uniform(bw, bh, 0.0, &big_budget).unwrap();
    let unif = MaskTileSummary::uniform(bw, bh, 0.625, &big_budget).unwrap();
    let mut mixed_tiles = vec![TileMaskCoverage::Empty; 128 * 128];
    mixed_tiles[64 * 128 + 64] = TileMaskCoverage::Uniform(1.0);
    let mixed = MaskTileSummary::from_tiles(bw, bh, mixed_tiles, &big_budget).unwrap();
    let t0 = Instant::now();
    let de = empty.dilate_halo(u32::MAX, &big_budget).unwrap();
    let du = unif.dilate_halo(u32::MAX, &big_budget).unwrap();
    let dm = mixed.dilate_halo(u32::MAX, &big_budget).unwrap();
    let dm_mid = mixed
        .dilate_halo(60 * MASK_SUMMARY_TILE_SIZE, &big_budget)
        .unwrap();
    assert!(
        t0.elapsed().as_secs() < 2,
        "dilate_halo took too long: {:?}",
        t0.elapsed()
    );
    assert!(de.is_empty());
    assert_eq!(du.uniform_tiles(), 128 * 128);
    assert_eq!(du.get(0, 0), Some(TileMaskCoverage::Uniform(0.625)));
    assert_eq!(dm.partial_tiles(), 128 * 128);
    assert_eq!(dm_mid.get(3, 3), Some(TileMaskCoverage::Empty));
    assert_eq!(dm_mid.get(4, 4), Some(TileMaskCoverage::Partial));
    assert_eq!(
        empty.halo_coverage(64, 64, u32::MAX),
        Some(TileMaskCoverage::Empty)
    );
    assert_eq!(
        unif.halo_coverage(64, 64, u32::MAX),
        Some(TileMaskCoverage::Uniform(0.625))
    );

    // P3: PreparedMask::eval_row vs eval_into Some(rgba) length parity on
    // image-independent masks (Linear & Radial).
    let lin = MaskSpec::Linear(LinearGradientMask {
        start: [0.0, 0.0],
        end: [8.0, 0.0],
        ..LinearGradientMask::default()
    })
    .prepare()
    .unwrap();
    let rad = MaskSpec::Radial(RadialGradientMask {
        center: [4.0, 0.0],
        radii: [4.0, 4.0],
        ..RadialGradientMask::default()
    })
    .prepare()
    .unwrap();
    let short_rgba = vec![[0.0f32; 4]; 7];
    let long_rgba = vec![[0.0f32; 4]; 9];
    let ok_rgba = vec![[0.0f32; 4]; 8];
    for m in [lin, rad] {
        let mut out_a = vec![0.0f32; 8];
        let mut out_b = vec![0.0f32; 8];
        assert!(m.eval_row(0, 0, Some(&short_rgba), &mut out_a).is_err());
        assert!(m.eval_row(0, 0, Some(&long_rgba), &mut out_a).is_err());
        assert!(m.eval_into(8, 1, Some(&short_rgba), &mut out_b).is_err());
        assert!(m.eval_into(8, 1, Some(&long_rgba), &mut out_b).is_err());
        m.eval_row(0, 0, None, &mut out_a).unwrap();
        m.eval_row(0, 0, Some(&ok_rgba), &mut out_b).unwrap();
        assert_eq!(out_a, out_b);
    }

    // P3: SparseTileMut::{row, row_mut} Strided arm asserts `ly < height`.
    let summary = MaskTileSummary::uniform(8, 4, 1.0, &budget).unwrap();
    let cfg = SparseHaloConfig {
        halo: 0,
        max_workers: Some(1),
        scratch_bytes_per_worker: 0,
    };
    let r_panic = std::panic::catch_unwind(|| {
        let mut buf = vec![0u32; 32];
        let _ = try_for_each_sparse_halo_tile_parallel(
            &summary,
            &mut buf,
            cfg,
            &budget,
            |_job, tile| {
                let _ = tile.row(4);
                Ok(())
            },
        );
    });
    assert!(r_panic.is_err(), "expected SparseTileMut::row(4) to panic");
    let rm_panic = std::panic::catch_unwind(|| {
        let mut buf = vec![0u32; 32];
        let _ = try_for_each_sparse_halo_tile_parallel(
            &summary,
            &mut buf,
            cfg,
            &budget,
            |_job, mut tile| {
                let _ = tile.row_mut(4);
                Ok(())
            },
        );
    });
    assert!(
        rm_panic.is_err(),
        "expected SparseTileMut::row_mut(4) to panic"
    );
}

#[test]
fn guided_filter_matches_f64_reference_and_separates() {
    let budget = ResourceBudget::default();
    let (w, h) = (17u32, 13u32);
    let (wu, hu) = (w as usize, h as usize);
    let src = make_rgba(w, h, 0x1111_2222, false);
    let guide = make_rgba(w, h, 0x3333_4444, false);

    let box_mean = |vals: &[[f64; 4]], r: isize| -> Vec<[f64; 4]> {
        let n = ((2 * r + 1) * (2 * r + 1)) as f64;
        let mut out = vec![[0.0; 4]; wu * hu];
        for y in 0..hu {
            for x in 0..wu {
                let mut s = [0.0; 4];
                for dy in -r..=r {
                    let sy = clamp_idx(y as isize + dy, hu);
                    for dx in -r..=r {
                        let sx = clamp_idx(x as isize + dx, wu);
                        let v = vals[sy * wu + sx];
                        for c in 0..4 {
                            s[c] += v[c];
                        }
                    }
                }
                out[y * wu + x] = [s[0] / n, s[1] / n, s[2] / n, s[3] / n];
            }
        }
        out
    };

    for use_ext in [false, true] {
        let g_src = if use_ext { &guide } else { &src };
        let g_opt = if use_ext {
            Some(guide.as_slice())
        } else {
            None
        };
        for r in [1u32, 3, 7] {
            let eps = 0.015f32;
            let ri = r as isize;
            let pi: Vec<[f64; 4]> = src
                .iter()
                .zip(g_src.iter())
                .map(|(&p, &g)| {
                    let gi = f64::from(
                        (0.2126f32 * sanitize_spatial_sample(g[0])
                            + 0.7152f32 * sanitize_spatial_sample(g[1]))
                            + 0.0722f32 * sanitize_spatial_sample(g[2]),
                    );
                    [sf64(p[0]), sf64(p[1]), sf64(p[2]), gi]
                })
                .collect();
            let prod: Vec<[f64; 4]> = pi
                .iter()
                .map(|v| [v[0] * v[3], v[1] * v[3], v[2] * v[3], v[3] * v[3]])
                .collect();
            let m = box_mean(&pi, ri);
            let mp = box_mean(&prod, ri);
            let mut a = vec![[0.0; 4]; wu * hu];
            let mut b = vec![[0.0; 4]; wu * hu];
            for i in 0..wu * hu {
                let var = (mp[i][3] - m[i][3] * m[i][3]).max(0.0);
                let inv = 1.0 / (var + f64::from(eps));
                for c in 0..3 {
                    let ac = (mp[i][c] - m[i][c] * m[i][3]) * inv;
                    a[i][c] = ac;
                    b[i][c] = m[i][c] - ac * m[i][3];
                }
            }
            let ma = box_mean(&a, ri);
            let mb = box_mean(&b, ri);

            for dg in [0.0f32, 0.5, 1.0, 2.0] {
                let gf = GuidedFilter {
                    radius: r,
                    eps,
                    detail_gain: dg,
                };
                let (got, _) = gf
                    .apply_with_guide_rgba_f32(
                        (w, h),
                        &src,
                        g_opt,
                        SpatialFxOptions::sequential(),
                        &budget,
                    )
                    .unwrap();
                for i in 0..wu * hu {
                    assert_eq!(got[i][3].to_bits(), src[i][3].to_bits());
                    for c in 0..3 {
                        let base = ma[i][c] * pi[i][3] + mb[i][c];
                        let exp = base + f64::from(dg) * (pi[i][c] - base);
                        let err = (f64::from(got[i][c]) - exp).abs();
                        assert!(
                            err < 1.0e-5,
                            "guided ext={use_ext} r={r} dg={dg} i={i} c={c} err={err}"
                        );
                    }
                }
            }

            let gf = GuidedFilter {
                radius: r,
                eps,
                detail_gain: 1.5,
            };
            let sep = gf
                .separate_with_guide_rgba_f32(
                    (w, h),
                    &src,
                    g_opt,
                    SpatialFxOptions::sequential(),
                    &budget,
                )
                .unwrap();
            for ((b, d), s) in sep.base.iter().zip(sep.detail.iter()).zip(src.iter()) {
                for c in 0..3 {
                    let recon = b[c] + d[c];
                    assert!((recon - s[c]).abs() < 1.0e-6);
                }
                assert_eq!(b[3].to_bits(), s[3].to_bits());
            }
        }
    }

    // HDR constant 1000.0 stability + NaN/Inf sanitization + 1x1 + r=0.
    let hdr = vec![[1000.0f32, 2000.0, 500.0, 0.9]; 9 * 9];
    let (hdr_out, _) = GuidedFilter {
        radius: 3,
        eps: 1.0e-4,
        detail_gain: 0.0,
    }
    .apply_rgba_f32((9, 9), &hdr, SpatialFxOptions::sequential(), &budget)
    .unwrap();
    for px in &hdr_out {
        assert!((px[0] - 1000.0).abs() < 1.0e-3);
        assert!((px[1] - 2000.0).abs() < 1.0e-3);
        assert!((px[2] - 500.0).abs() < 1.0e-3);
    }

    let edge = make_rgba(5, 3, 0x99, true);
    let (e0, _) = GuidedFilter {
        radius: 0,
        eps: 0.01,
        detail_gain: 0.0,
    }
    .apply_rgba_f32((5, 3), &edge, SpatialFxOptions::sequential(), &budget)
    .unwrap();
    for (g, s) in e0.iter().zip(edge.iter()) {
        for c in 0..3 {
            assert_eq!(g[c].to_bits(), sanitize_spatial_sample(s[c]).to_bits());
        }
        assert_eq!(g[3].to_bits(), s[3].to_bits());
    }
    let (e2, _) = GuidedFilter {
        radius: 2,
        eps: 0.01,
        detail_gain: 0.0,
    }
    .apply_rgba_f32((5, 3), &edge, SpatialFxOptions::sequential(), &budget)
    .unwrap();
    for (g, s) in e2.iter().zip(edge.iter()) {
        assert!(g[0].is_finite() && g[1].is_finite() && g[2].is_finite());
        assert_eq!(g[3].to_bits(), s[3].to_bits());
    }
}

#[test]
fn bilateral_filter_matches_f64_reference_and_edge_cases() {
    let budget = ResourceBudget::default();
    let (w, h) = (19u32, 13u32);
    let (wu, hu) = (w as usize, h as usize);
    let src = make_rgba(w, h, 0x5555_6666, false);

    for (r, ss, sr) in [(1u32, 1.0f32, 0.2f32), (3, 2.0, 0.15), (5, 3.5, 0.8)] {
        let bf = BilateralFilter {
            radius: r,
            sigma_spatial: ss,
            sigma_range: sr,
        };
        let (got, _) = bf
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let ri = r as isize;
        let (ss64, sr64) = (f64::from(ss), f64::from(sr));
        for y in 0..hu {
            for x in 0..wu {
                let cp = src[y * wu + x];
                let mut acc = [0.0f64; 3];
                let mut ws = 0.0f64;
                for dy in -ri..=ri {
                    let sy = clamp_idx(y as isize + dy, hu);
                    for dx in -ri..=ri {
                        let sx = clamp_idx(x as isize + dx, wu);
                        let qp = src[sy * wu + sx];
                        let ds2 = (dx * dx + dy * dy) as f64;
                        let dr = sf64(qp[0]) - sf64(cp[0]);
                        let dg = sf64(qp[1]) - sf64(cp[1]);
                        let db = sf64(qp[2]) - sf64(cp[2]);
                        let dc2 = dr * dr + dg * dg + db * db;
                        let wt =
                            (-ds2 / (2.0 * ss64 * ss64)).exp() * (-dc2 / (2.0 * sr64 * sr64)).exp();
                        for c in 0..3 {
                            acc[c] += wt * sf64(qp[c]);
                        }
                        ws += wt;
                    }
                }
                let g = got[y * wu + x];
                assert_eq!(g[3].to_bits(), cp[3].to_bits());
                for c in 0..3 {
                    let err = (f64::from(g[c]) - acc[c] / ws).abs();
                    assert!(err < 1.0e-5, "bilateral r={r} ({x},{y}) c={c} err={err}");
                }
            }
        }
    }

    // Tiny sigma_range (exact-only) and tiny sigma_spatial preserve pixels.
    for bf in [
        BilateralFilter {
            radius: 2,
            sigma_spatial: 1.5,
            sigma_range: 1.0e-20,
        },
        BilateralFilter {
            radius: 2,
            sigma_spatial: 1.0e-20,
            sigma_range: 0.5,
        },
        BilateralFilter {
            radius: 0,
            sigma_spatial: 1.5,
            sigma_range: 0.2,
        },
    ] {
        let (got, _) = bf
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        for (g, s) in got.iter().zip(src.iter()) {
            for c in 0..3 {
                assert!((g[c] - s[c]).abs() < 1.0e-6);
            }
            assert_eq!(g[3].to_bits(), s[3].to_bits());
        }
    }
}

#[test]
fn bandpass_unsharp_and_high_pass_match_f64_reference() {
    let budget = ResourceBudget::default();
    let (w, h) = (19u32, 17u32);
    let (wu, hu) = (w as usize, h as usize);
    let src = make_rgba(w, h, 0x7777_8888, false);

    // 2-band, 3-band, equal-sigma, and pointwise-contrast BandpassDetail.
    let cases = [
        BandpassDetail::two_band(1.0, 2.5, 1.8, 0.4),
        BandpassDetail {
            sigma_fine: 0.8,
            sigma_mid: 2.0,
            sigma_coarse: 4.0,
            gain_fine: 1.5,
            gain_mid: 0.7,
            gain_coarse: 1.3,
            contrast: 1.25,
            pivot: 0.4,
        },
        BandpassDetail {
            sigma_fine: 1.5,
            sigma_mid: 1.5,
            sigma_coarse: 0.0,
            gain_fine: 2.0,
            gain_mid: 0.5,
            gain_coarse: 1.0,
            contrast: 0.9,
            pivot: 0.5,
        },
        BandpassDetail {
            sigma_fine: 0.0,
            sigma_mid: 0.0,
            sigma_coarse: 0.0,
            gain_fine: 1.0,
            gain_mid: 1.0,
            gain_coarse: 1.0,
            contrast: 1.5,
            pivot: 0.25,
        },
        BandpassDetail::two_band(1.0, 3.0, 1.0, 1.0),
    ];
    for (ci, bp) in cases.iter().enumerate() {
        let (got, _) = bp
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let g0: Vec<[f64; 3]> = src
            .iter()
            .map(|p| [sf64(p[0]), sf64(p[1]), sf64(p[2])])
            .collect();
        let g1 = if bp.sigma_fine > 0.0 {
            gauss_ref_f64(&src, wu, hu, bp.sigma_fine)
        } else {
            g0.clone()
        };
        let g2 = if bp.sigma_mid > 0.0 {
            gauss_ref_f64(&src, wu, hu, bp.sigma_mid)
        } else {
            g1.clone()
        };
        let g3 = if bp.sigma_coarse > 0.0 {
            gauss_ref_f64(&src, wu, hu, bp.sigma_coarse)
        } else {
            g2.clone()
        };
        for i in 0..wu * hu {
            assert_eq!(got[i][3].to_bits(), src[i][3].to_bits());
            for c in 0..3 {
                let base =
                    f64::from(bp.pivot) + f64::from(bp.contrast) * (g3[i][c] - f64::from(bp.pivot));
                let exp = base
                    + f64::from(bp.gain_fine) * (g0[i][c] - g1[i][c])
                    + f64::from(bp.gain_mid) * (g1[i][c] - g2[i][c])
                    + f64::from(bp.gain_coarse) * (g2[i][c] - g3[i][c]);
                let err = (f64::from(got[i][c]) - exp).abs();
                assert!(err < 1.0e-5, "bandpass case={ci} i={i} c={c} err={err}");
            }
        }
    }

    // UnsharpMask (zero & soft-deadzone threshold).
    for (radius, amount, threshold) in [
        (0.0, 1.5, 0.0),
        (1.8, 0.0, 0.0),
        (1.8, 1.6, 0.0),
        (2.2, 2.0, 0.08),
    ] {
        let usm = UnsharpMask {
            radius,
            amount,
            threshold,
        };
        let (got, _) = usm
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let blur = gauss_ref_f64(&src, wu, hu, radius);
        for i in 0..wu * hu {
            assert_eq!(got[i][3].to_bits(), src[i][3].to_bits());
            for c in 0..3 {
                let s = sf64(src[i][c]);
                let d = s - blur[i][c];
                let th = f64::from(threshold);
                let exp = if d.abs() <= th {
                    s
                } else {
                    s + f64::from(amount) * d.signum() * (d.abs() - th)
                };
                assert!((f64::from(got[i][c]) - exp).abs() < 1.0e-5);
            }
        }
    }

    // HighPass (neutral 0.5 fast path + active clamping).
    for (radius, contrast) in [(0.0, 1.5), (2.0, 0.0), (2.0, 1.0), (1.5, 3.0)] {
        let hp = HighPass { radius, contrast };
        let (got, _) = hp
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let blur = gauss_ref_f64(&src, wu, hu, radius);
        for i in 0..wu * hu {
            assert_eq!(got[i][3].to_bits(), src[i][3].to_bits());
            for c in 0..3 {
                let exp =
                    (0.5 + f64::from(contrast) * (sf64(src[i][c]) - blur[i][c])).clamp(0.0, 1.0);
                assert!((f64::from(got[i][c]) - exp).abs() < 1.0e-5);
            }
        }
    }
}

#[test]
fn median_filter_exact_sorting_networks_and_bounded_radii() {
    // Exhaustive 0-1 principle proof for the 3x3 median network (all 512 masks).
    for bits in 0u32..512 {
        let v = |k: u32| {
            let f = if (bits >> k) & 1 != 0 { 1.0f32 } else { 0.0f32 };
            [f, f, f, 0.25 + (k as f32) * 0.01]
        };
        let r0 = [v(0), v(1), v(2)];
        let r1 = [v(3), v(4), v(5)];
        let r2 = [v(6), v(7), v(8)];
        let mut out = [[-1.0f32; 4]; 1];
        median3x3_row_rgba_f32_safe(&r0, &r1, &r2, &mut out);
        let exp = if bits.count_ones() >= 5 { 1.0 } else { 0.0 };
        assert_eq!(out[0][0], exp, "3x3 0-1 mask {bits:#05x}");
        assert_eq!(out[0][3].to_bits(), r1[1][3].to_bits());
    }

    let budget = ResourceBudget::default();
    let (w, h) = (31u32, 23u32);
    let (wu, hu) = (w as usize, h as usize);
    let src = make_rgba(w, h, 0xabcd_ef01, true);
    for r in [0u32, 1, 2, 3, 5] {
        let (got, _) = MedianFilter { radius: r }
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let ri = r as isize;
        let mut win = Vec::new();
        for y in 0..hu {
            for x in 0..wu {
                assert_eq!(got[y * wu + x][3].to_bits(), src[y * wu + x][3].to_bits());
                for c in 0..3 {
                    win.clear();
                    for dy in -ri..=ri {
                        let sy = clamp_idx(y as isize + dy, hu);
                        for dx in -ri..=ri {
                            let sx = clamp_idx(x as isize + dx, wu);
                            win.push(sanitize_spatial_sample(src[sy * wu + sx][c]));
                        }
                    }
                    win.sort_by(f32::total_cmp);
                    let exp = win[win.len() / 2];
                    assert_eq!(
                        got[y * wu + x][c].to_bits(),
                        exp.to_bits(),
                        "median r={r} ({x},{y}) c={c}"
                    );
                }
            }
        }
    }

    // Extra 5x5 stress over 2,000+ interior 25-element windows with duplicates.
    let mut rng = 0x2525_2525u64;
    let (sw, sh) = (49u32, 49u32);
    let dup: Vec<[f32; 4]> = (0..(sw * sh))
        .map(|_| {
            [
                (next_u64(&mut rng) % 2) as f32,
                (next_u64(&mut rng) % 5) as f32 - 2.0,
                next_f32(&mut rng),
                0.5,
            ]
        })
        .collect();
    let (got, _) = MedianFilter { radius: 2 }
        .apply_rgba_f32((sw, sh), &dup, SpatialFxOptions::sequential(), &budget)
        .unwrap();
    for y in 2..47usize {
        for x in 2..47usize {
            for c in 0..3 {
                let mut win = [0.0f32; 25];
                let mut k = 0;
                for dy in 0..5 {
                    for dx in 0..5 {
                        win[k] = dup[(y + dy - 2) * 49 + (x + dx - 2)][c];
                        k += 1;
                    }
                }
                win.sort_by(f32::total_cmp);
                assert_eq!(got[y * 49 + x][c].to_bits(), win[12].to_bits());
            }
        }
    }
}

#[test]
fn motion_and_radial_blur_match_f64_reference() {
    let budget = ResourceBudget::default();
    let (w, h) = (23u32, 17u32);
    let (wu, hu) = (w as usize, h as usize);
    let src = make_rgba(w, h, 0x4242_9999, false);

    let bilerp = |sx: f64, sy: f64| -> [f64; 4] {
        let cx = sx.clamp(0.0, (wu - 1) as f64);
        let cy = sy.clamp(0.0, (hu - 1) as f64);
        let x0 = (cx.floor() as usize).min(wu - 1);
        let y0 = (cy.floor() as usize).min(hu - 1);
        let x1 = (x0 + 1).min(wu - 1);
        let y1 = (y0 + 1).min(hu - 1);
        let tx = cx - cx.floor();
        let ty = cy - cy.floor();
        let mut out = [0.0; 4];
        for c in 0..4 {
            let p00 = f64::from(src[y0 * wu + x0][c]);
            let p10 = f64::from(src[y0 * wu + x1][c]);
            let p01 = f64::from(src[y1 * wu + x0][c]);
            let p11 = f64::from(src[y1 * wu + x1][c]);
            out[c] = (1.0 - tx) * (1.0 - ty) * p00
                + tx * (1.0 - ty) * p10
                + (1.0 - tx) * ty * p01
                + tx * ty * p11;
        }
        out
    };

    for (angle, dist) in [(0.0f32, 0.0f32), (0.0, 6.0), (1.5707964, 5.5), (0.7, 9.2)] {
        let mb = MotionBlur {
            angle_rad: angle,
            distance: dist,
        };
        let (got, _) = mb
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let n = mb.sample_count();
        let half = (n - 1) / 2;
        let (sa, ca) = f64::from(angle).sin_cos();
        for y in 0..hu {
            for x in 0..wu {
                let mut acc = [0.0; 4];
                for k in 0..n {
                    let t = if half == 0 {
                        0.0
                    } else {
                        ((k as f64) - (half as f64)) / (half as f64) * 0.5 * f64::from(dist)
                    };
                    let s = bilerp(x as f64 + t * ca, y as f64 + t * sa);
                    for c in 0..4 {
                        acc[c] += s[c];
                    }
                }
                for c in 0..4 {
                    let err = (f64::from(got[y * wu + x][c]) - acc[c] / (n as f64)).abs();
                    assert!(err < 1.0e-5, "motion a={angle} d={dist} err={err}");
                }
            }
        }
    }

    for rb in [
        RadialBlur {
            center: [0.5, 0.5],
            zoom: 0.0,
            spin_rad: 0.0,
            steps: 8,
        },
        RadialBlur {
            center: [0.5, 0.5],
            zoom: 0.4,
            spin_rad: 0.0,
            steps: 1,
        },
        RadialBlur {
            center: [0.3, 0.7],
            zoom: 0.35,
            spin_rad: 0.25,
            steps: 9,
        },
        RadialBlur {
            center: [0.5, 0.5],
            zoom: 0.0,
            spin_rad: -0.4,
            steps: 7,
        },
    ] {
        let (got, _) = rb
            .apply_rgba_f32((w, h), &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let cx = f64::from(rb.center[0]) * (wu as f64);
        let cy = f64::from(rb.center[1]) * (hu as f64);
        for y in 0..hu {
            for x in 0..wu {
                let mut acc = [0.0; 4];
                let n = if rb.steps <= 1 || (rb.zoom == 0.0 && rb.spin_rad == 0.0) {
                    1
                } else {
                    rb.steps as usize
                };
                for k in 0..n {
                    let u = if n == 1 {
                        0.0
                    } else {
                        (k as f64) / ((n - 1) as f64) - 0.5
                    };
                    let sc = 1.0 + u * f64::from(rb.zoom);
                    let (st, ct) = (u * f64::from(rb.spin_rad)).sin_cos();
                    let dx = (x as f64 + 0.5) - cx;
                    let dy = (y as f64 + 0.5) - cy;
                    let sx = cx - 0.5 + sc * (dx * ct - dy * st);
                    let sy = cy - 0.5 + sc * (dx * st + dy * ct);
                    let s = bilerp(sx, sy);
                    for c in 0..4 {
                        acc[c] += s[c];
                    }
                }
                for c in 0..4 {
                    let err = (f64::from(got[y * wu + x][c]) - acc[c] / (n as f64)).abs();
                    assert!(err < 2.0e-5, "radial {rb:?} ({x},{y}) c={c} err={err}");
                }
            }
        }
    }

    // NaN/Inf RGB & out-of-range alpha sanitization on resampled blurs.
    let edge = make_rgba(5, 3, 0x77, true);
    for fx in [
        SpatialFx::MotionBlur(MotionBlur {
            angle_rad: 0.3,
            distance: 4.0,
        }),
        SpatialFx::RadialBlur(RadialBlur {
            center: [0.5, 0.5],
            zoom: 0.2,
            spin_rad: 0.1,
            steps: 5,
        }),
    ] {
        let (got, _) =
            apply_spatial_fx_rgba_f32((5, 3), &edge, fx, SpatialFxOptions::sequential(), &budget)
                .unwrap();
        for px in &got {
            assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
            assert!(px[3].is_finite() && (0.0..=1.0).contains(&px[3]));
        }
    }
}

#[test]
fn spatial_fx_1x1_border_no_wrap_multitile_mt_and_sparse_skip() {
    let budget = ResourceBudget::default();
    let all_fx = [
        SpatialFx::Guided(GuidedFilter {
            radius: 3,
            eps: 0.01,
            detail_gain: 0.25,
        }),
        SpatialFx::Bilateral(BilateralFilter {
            radius: 2,
            sigma_spatial: 1.5,
            sigma_range: 0.25,
        }),
        SpatialFx::Bandpass(BandpassDetail::three_band(1.0, 2.0, 3.0, 1.4, 0.8, 1.2)),
        SpatialFx::UnsharpMask(UnsharpMask {
            radius: 1.5,
            amount: 1.2,
            threshold: 0.02,
        }),
        SpatialFx::HighPass(HighPass {
            radius: 1.5,
            contrast: 1.5,
        }),
        SpatialFx::Median(MedianFilter { radius: 1 }),
        SpatialFx::Median(MedianFilter { radius: 2 }),
        SpatialFx::MotionBlur(MotionBlur {
            angle_rad: 0.0,
            distance: 8.0,
        }),
        SpatialFx::RadialBlur(RadialBlur {
            center: [0.5, 0.5],
            zoom: 0.2,
            spin_rad: 0.0,
            steps: 5,
        }),
    ];

    // 1x1 sanity + border clamping (zero wrap bleed from bright right/bottom edge).
    let one = [[0.4f32, 0.6, 0.2, 0.8]];
    let (bw, bh) = (64u32, 64u32);
    let mut border = vec![[0.0f32, 0.0, 0.0, 1.0]; (bw * bh) as usize];
    for y in 0..64usize {
        border[y * 64 + 63] = [100.0, 100.0, 100.0, 1.0];
    }
    for x in 0..64usize {
        border[63 * 64 + x] = [100.0, 100.0, 100.0, 1.0];
    }
    for fx in all_fx {
        let (o1, _) =
            apply_spatial_fx_rgba_f32((1, 1), &one, fx, SpatialFxOptions::sequential(), &budget)
                .unwrap();
        let (ob, _) = apply_spatial_fx_rgba_f32(
            (bw, bh),
            &border,
            fx,
            SpatialFxOptions::sequential(),
            &budget,
        )
        .unwrap();
        if matches!(fx, SpatialFx::HighPass(_)) {
            for c in 0..3 {
                assert!((o1[0][c] - 0.5).abs() < 1.0e-6);
                assert_eq!(ob[0][c], 0.5, "wrap bleed on {fx:?}");
            }
        } else {
            for c in 0..3 {
                assert!((o1[0][c] - one[0][c]).abs() < 1.0e-5, "1x1 {fx:?}");
                assert_eq!(ob[0][c], 0.0, "wrap bleed on {fx:?}");
            }
        }
    }

    // Multi-tile 530x520 (3x3 tiles): 1T vs 4T vs 64 (clamped <= 12) bit-exact,
    // plus sparse MaskTileSummary skip (all-empty & mixed).
    let (w, h) = (530u32, 520u32);
    let src = make_rgba(w, h, 0xfeed_face, false);
    let empty_sum = MaskTileSummary::uniform(w, h, 0.0, &budget).unwrap();
    let tiles = vec![
        TileMaskCoverage::Empty,
        TileMaskCoverage::Uniform(0.5),
        TileMaskCoverage::Empty,
        TileMaskCoverage::Partial,
        TileMaskCoverage::Empty,
        TileMaskCoverage::Uniform(1.0),
        TileMaskCoverage::Empty,
        TileMaskCoverage::Empty,
        TileMaskCoverage::Partial,
    ];
    let mixed_sum = MaskTileSummary::from_tiles(w, h, tiles.clone(), &budget).unwrap();
    let sentinel = [-999.0f32, -888.0, -777.0, -666.0];
    // Single-tile 64x64 crop centered on the (256, 256) 4-tile corner for
    // exact seam-free verification (margin 24 > max halo 9 in `all_fx`).
    let mut crop = Vec::with_capacity(64 * 64);
    for cy in 224..288usize {
        crop.extend_from_slice(&src[cy * (w as usize) + 224..cy * (w as usize) + 288]);
    }

    for fx in all_fx {
        let (d1, s1) =
            apply_spatial_fx_rgba_f32((w, h), &src, fx, SpatialFxOptions::sequential(), &budget)
                .unwrap();
        assert_eq!(s1.workers_used, 1);
        if !matches!(fx, SpatialFx::RadialBlur(_)) {
            let (dc, _) = apply_spatial_fx_rgba_f32(
                (64, 64),
                &crop,
                fx,
                SpatialFxOptions::sequential(),
                &budget,
            )
            .unwrap();
            for y in 248..264usize {
                for x in 248..264usize {
                    let a = d1[y * (w as usize) + x];
                    let b = dc[(y - 224) * 64 + (x - 224)];
                    for c in 0..4 {
                        assert!(
                            (a[c] - b[c]).abs() <= 1.0e-6,
                            "tile seam {fx:?} ({x},{y}) c={c}: {} vs {}",
                            a[c],
                            b[c]
                        );
                    }
                }
            }
        }
        let (d4, s4) = apply_spatial_fx_rgba_f32(
            (w, h),
            &src,
            fx,
            SpatialFxOptions::parallel(Some(4)),
            &budget,
        )
        .unwrap();
        assert!(s4.workers_used <= 4);
        assert_bits_eq(&d1, &d4, &format!("1T vs 4T {fx:?}"));

        let (dmax, smax) = apply_spatial_fx_rgba_f32(
            (w, h),
            &src,
            fx,
            SpatialFxOptions::parallel(Some(64)),
            &budget,
        )
        .unwrap();
        assert!(smax.workers_used <= MAX_GRADE_WORKERS);
        assert_bits_eq(&d1, &dmax, &format!("1T vs max {fx:?}"));

        let mut out_e = vec![sentinel; src.len()];
        let se = apply_spatial_fx_rgba_f32_into(
            (w, h),
            &src,
            &mut out_e,
            fx,
            SpatialFxOptions::parallel(Some(4)).with_mask_summary(&empty_sum),
            &budget,
        )
        .unwrap();
        assert_eq!(se.active_tiles(), 0);
        assert_eq!(se.empty_tiles, 9);
        assert!(out_e.iter().all(|&p| p == sentinel));

        let mut out_m = vec![sentinel; src.len()];
        let sm = apply_spatial_fx_rgba_f32_into(
            (w, h),
            &src,
            &mut out_m,
            fx,
            SpatialFxOptions::parallel(Some(4)).with_mask_summary(&mixed_sum),
            &budget,
        )
        .unwrap();
        assert_eq!(sm.active_tiles(), 4);
        assert_eq!(sm.empty_tiles, 5);
        for y in 0..h as usize {
            let ty = y / MASK_SUMMARY_TILE_SIZE as usize;
            for x in 0..w as usize {
                let tx = x / MASK_SUMMARY_TILE_SIZE as usize;
                let idx = y * (w as usize) + x;
                if tiles[ty * 3 + tx] == TileMaskCoverage::Empty {
                    assert_eq!(out_m[idx], sentinel, "empty tile touched {fx:?}");
                } else {
                    for c in 0..4 {
                        assert_eq!(
                            out_m[idx][c].to_bits(),
                            d1[idx][c].to_bits(),
                            "sparse active mismatch {fx:?} ({x},{y}) c={c}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn spatial_fx_validation_and_budget_fail_closed() {
    let invalid = [
        SpatialFx::Guided(GuidedFilter {
            radius: MAX_GUIDED_FILTER_RADIUS + 1,
            ..GuidedFilter::default()
        }),
        SpatialFx::Guided(GuidedFilter {
            eps: MIN_GUIDED_FILTER_EPS * 0.5,
            ..GuidedFilter::default()
        }),
        SpatialFx::Guided(GuidedFilter {
            eps: MAX_GUIDED_FILTER_EPS + 1.0,
            ..GuidedFilter::default()
        }),
        SpatialFx::Guided(GuidedFilter {
            detail_gain: MAX_SPATIAL_DETAIL_GAIN + 0.1,
            ..GuidedFilter::default()
        }),
        SpatialFx::Bilateral(BilateralFilter {
            radius: MAX_BILATERAL_RADIUS + 1,
            ..BilateralFilter::default()
        }),
        SpatialFx::Bilateral(BilateralFilter {
            sigma_spatial: f32::NAN,
            ..BilateralFilter::default()
        }),
        SpatialFx::Bilateral(BilateralFilter {
            sigma_range: MAX_BILATERAL_SIGMA_RANGE + 1.0,
            ..BilateralFilter::default()
        }),
        SpatialFx::Bandpass(BandpassDetail {
            sigma_fine: 3.0,
            sigma_mid: 1.0,
            ..BandpassDetail::default()
        }),
        SpatialFx::Bandpass(BandpassDetail {
            contrast: MAX_BANDPASS_CONTRAST + 0.1,
            ..BandpassDetail::default()
        }),
        SpatialFx::UnsharpMask(UnsharpMask {
            radius: MAX_SPATIAL_SIGMA + 1.0,
            ..UnsharpMask::default()
        }),
        SpatialFx::UnsharpMask(UnsharpMask {
            threshold: -0.1,
            ..UnsharpMask::default()
        }),
        SpatialFx::HighPass(HighPass {
            contrast: f32::INFINITY,
            ..HighPass::default()
        }),
        SpatialFx::Median(MedianFilter {
            radius: MAX_MEDIAN_RADIUS + 1,
        }),
        SpatialFx::MotionBlur(MotionBlur {
            angle_rad: MAX_BLUR_ANGLE_RAD + 1.0,
            distance: 1.0,
        }),
        SpatialFx::MotionBlur(MotionBlur {
            angle_rad: 0.0,
            distance: MAX_MOTION_BLUR_DISTANCE + 1.0,
        }),
        SpatialFx::RadialBlur(RadialBlur {
            center: [MAX_RADIAL_CENTER + 0.1, 0.5],
            ..RadialBlur::default()
        }),
        SpatialFx::RadialBlur(RadialBlur {
            zoom: MAX_RADIAL_ZOOM + 0.1,
            ..RadialBlur::default()
        }),
        SpatialFx::RadialBlur(RadialBlur {
            spin_rad: MAX_RADIAL_SPIN_RAD + 0.1,
            ..RadialBlur::default()
        }),
        SpatialFx::RadialBlur(RadialBlur {
            steps: 0,
            ..RadialBlur::default()
        }),
        SpatialFx::RadialBlur(RadialBlur {
            steps: MAX_RADIAL_BLUR_STEPS + 1,
            ..RadialBlur::default()
        }),
    ];
    for fx in invalid {
        assert!(fx.validate().is_err(), "expected invalid: {fx:?}");
    }

    let budget = ResourceBudget::default();
    let src = vec![[0.5f32; 4]; 16];
    let fx = SpatialFx::UnsharpMask(UnsharpMask::default());
    assert!(
        apply_spatial_fx_rgba_f32((0, 4), &[], fx, SpatialFxOptions::sequential(), &budget)
            .is_err()
    );
    assert!(
        apply_spatial_fx_rgba_f32(
            (4, 4),
            &src[..15],
            fx,
            SpatialFxOptions::sequential(),
            &budget
        )
        .is_err()
    );
    assert!(
        apply_spatial_fx_rgba_f32(
            (4, 4),
            &src,
            fx,
            SpatialFxOptions::parallel(Some(0)),
            &budget
        )
        .is_err()
    );
    let wrong_sum = MaskTileSummary::uniform(5, 4, 1.0, &budget).unwrap();
    assert!(
        apply_spatial_fx_rgba_f32(
            (4, 4),
            &src,
            fx,
            SpatialFxOptions::sequential().with_mask_summary(&wrong_sum),
            &budget
        )
        .is_err()
    );

    let tight = ResourceBudget {
        max_live_bytes: 16,
        max_total_bytes: 16,
        ..ResourceBudget::default()
    };
    let sentinel = [-7.0f32; 4];
    let mut out = vec![sentinel; 16];
    let err = apply_spatial_fx_rgba_f32_into(
        (4, 4),
        &src,
        &mut out,
        SpatialFx::Guided(GuidedFilter {
            radius: 4,
            eps: 0.01,
            detail_gain: 0.0,
        }),
        SpatialFxOptions::sequential(),
        &tight,
    )
    .unwrap_err();
    assert!(matches!(err, ImgError::BudgetExceeded { .. }), "{err:?}");
    assert!(out.iter().all(|&p| p == sentinel));
}

#[test]
fn w3_polish_guided_hdr_outlier_and_bilateral_extreme_sigma_range() {
    let budget = ResourceBudget::default();
    let n = 60usize;
    let r = 4usize;
    let win = (2 * r + 1) as f64;
    let eps_f32 = 1.0e-8f32;
    let eps = f64::from(eps_f32);

    // Exact W3 P2 repro: row[0]=65504.0, row[1..60] alternating 0.0 / 0.001,
    // r=4, eps=1e-8 (plus transposed 1x60 column and near-constant HDR patch).
    let mut vals = Vec::with_capacity(n);
    vals.push(65_504.0f32);
    for i in 1..n {
        vals.push(if i % 2 == 1 { 0.001 } else { 0.0 });
    }
    let src: Vec<[f32; 4]> = vals.iter().map(|&v| [v, v, v, 0.75]).collect();

    // Two-pass per-window mean-centered f64 oracle (zero sliding-sum drift).
    let mut ab = Vec::with_capacity(n);
    for x in 0..n {
        let mut sum = 0.0f64;
        for k in -(r as isize)..=(r as isize) {
            sum += f64::from(vals[clamp_idx(x as isize + k, n)]);
        }
        let m = sum / win;
        let mut vsum = 0.0f64;
        for k in -(r as isize)..=(r as isize) {
            let d = f64::from(vals[clamp_idx(x as isize + k, n)]) - m;
            vsum += d * d;
        }
        let var = vsum / win;
        let a = if var > 0.0 { var / (var + eps) } else { 0.0 };
        ab.push((a, m - a * m));
    }
    let mut expected = Vec::with_capacity(n);
    for (x, &vx) in vals.iter().enumerate() {
        let (mut sa, mut sb) = (0.0f64, 0.0f64);
        for k in -(r as isize)..=(r as isize) {
            let (a, b) = ab[clamp_idx(x as isize + k, n)];
            sa += a;
            sb += b;
        }
        expected.push((sa / win) * f64::from(vx) + (sb / win));
    }

    let gf = GuidedFilter {
        radius: r as u32,
        eps: eps_f32,
        detail_gain: 0.0,
    };
    for (dims, label) in [((n as u32, 1), "row"), ((1, n as u32), "col")] {
        let (got, _) = gf
            .apply_rgba_f32(dims, &src, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        for (i, (px, &exp)) in got.iter().zip(expected.iter()).enumerate() {
            for (c, &val) in px.iter().enumerate().take(3) {
                let err = (f64::from(val) - exp).abs();
                let tol = if i > 2 * r { 1.0e-6 } else { 1.0e-2 };
                assert!(
                    err <= tol,
                    "{label}[{i}][{c}]: got={val} exp={exp} err={err}"
                );
            }
            assert_eq!(px[3].to_bits(), 0.75f32.to_bits());
        }
    }

    // Near-constant HDR patch [65500, 65500 + 1 ULP] keeps narrow-range shift.
    let ulp = 0.003_906_25f32;
    let hdr_near: Vec<[f32; 4]> = (0..n)
        .map(|i| {
            let v = if i % 2 == 0 { 65_500.0 } else { 65_500.0 + ulp };
            [v, v, v, 1.0]
        })
        .collect();
    let (got_near, _) = gf
        .apply_rgba_f32(
            (n as u32, 1),
            &hdr_near,
            SpatialFxOptions::sequential(),
            &budget,
        )
        .unwrap();
    for (i, (g, s)) in got_near.iter().zip(hdr_near.iter()).enumerate() {
        assert!((g[0] - s[0]).abs() <= ulp, "hdr_near[{i}]: {g:?} vs {s:?}");
    }

    // Constant HDR guide with extreme varying RGB: raw_var == 0 => exact double box mean.
    let const_guide = vec![[65_504.0, 65_504.0, 65_504.0, 1.0]; 24];
    let step_src: Vec<[f32; 4]> = (0..24)
        .map(|i| {
            let v = if i % 2 == 0 { 0.0 } else { 10.0 };
            [v, -v, 5.0, 0.5]
        })
        .collect();
    let (got_cg, _) = gf
        .apply_with_guide_rgba_f32(
            (24, 1),
            &step_src,
            Some(&const_guide),
            SpatialFxOptions::sequential(),
            &budget,
        )
        .unwrap();
    assert!((got_cg[10][0] - 400.0 / 81.0).abs() < 1.0e-5);
    assert!((got_cg[10][2] - 5.0).abs() < 1.0e-5);

    // W3 P3-2: opposing ±65504 pixels with tiny sigma_range (1e-15 exact-only
    // and 1e-13 just above threshold) stay finite and preserve each pixel.
    let opp: Vec<[f32; 4]> = (0..16)
        .map(|i| {
            let v = if i % 2 == 0 { 65_504.0 } else { -65_504.0 };
            [v, v, v, 0.25]
        })
        .collect();
    for sr in [1.0e-15f32, 1.0e-13f32] {
        let bf = BilateralFilter {
            radius: 2,
            sigma_spatial: 1.5,
            sigma_range: sr,
        };
        let (got, _) = bf
            .apply_rgba_f32((4, 4), &opp, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        for (i, (g, s)) in got.iter().zip(opp.iter()).enumerate() {
            assert!(g.iter().all(|v| v.is_finite()), "sr={sr} i={i}: {g:?}");
            assert!((g[0] - s[0]).abs() <= 0.01, "sr={sr} i={i}: {g:?} vs {s:?}");
            assert_eq!(g[3].to_bits(), 0.25f32.to_bits());
        }
    }
}
