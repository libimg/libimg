#![cfg(not(target_arch = "wasm32"))]

use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_ops::{
    BorderMode, CropRect, CropSpec, DEFAULT_KEYSTONE_FOCAL, GeometryTransform, Homography,
    Keystone, MAX_DISTORTION_COEFF, MAX_GEOMETRY_SCALE, MAX_KEYSTONE_FOCAL, MAX_KEYSTONE_TILT_DEG,
    MIN_GEOMETRY_SCALE, MIN_HOMOGRAPHY_DET, MIN_KEYSTONE_FOCAL, MIN_PROJECTIVE_W, RadialDistortion,
    ResampleFilter, SpatialOp, apply_crop_rgba_f32, apply_crop_rgba_f32_in_place,
    apply_geometry_plan_rgba_f32_into, apply_geometry_rgba_f32, compute_auto_crop, plan_geometry,
    resolve_crop,
};

/// Ordinary least-squares slope `dy / dx` for `(x, y)` pairs.
fn ols_slope(pts: &[(f64, f64)]) -> f64 {
    assert!(pts.len() >= 8, "need enough points for OLS: {}", pts.len());
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, y) in pts {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    assert!(den > 1.0e-9, "degenerate OLS span");
    num / den
}

/// Measure a bright near-vertical Gaussian ridge's angle from vertical (degrees)
/// by fitting `x_centroid(y)` over `y_range` within `x_range`.
fn measure_vertical_line_deg(
    img: &[[f32; 4]],
    w: usize,
    x_range: core::ops::Range<usize>,
    y_range: core::ops::Range<usize>,
    ch: usize,
) -> f64 {
    let mut pts = Vec::new();
    for y in y_range {
        let mut sw = 0.0f64;
        let mut sx = 0.0f64;
        for x in x_range.clone() {
            let v = f64::from(img[y * w + x][ch]).max(0.0);
            if v > 0.05 {
                sw += v;
                sx += v * (x as f64 + 0.5);
            }
        }
        if sw > 0.5 {
            pts.push((y as f64 + 0.5, sx / sw));
        }
    }
    ols_slope(&pts).atan().to_degrees()
}

/// Measure a bright near-horizontal Gaussian ridge's angle from horizontal (degrees)
/// by fitting `y_centroid(x)` over `x_range` within `y_range`.
fn measure_horizontal_line_deg(
    img: &[[f32; 4]],
    w: usize,
    x_range: core::ops::Range<usize>,
    y_range: core::ops::Range<usize>,
    ch: usize,
) -> f64 {
    let mut pts = Vec::new();
    for x in x_range {
        let mut sw = 0.0f64;
        let mut sy = 0.0f64;
        for y in y_range.clone() {
            let v = f64::from(img[y * w + x][ch]).max(0.0);
            if v > 0.05 {
                sw += v;
                sy += v * (y as f64 + 0.5);
            }
        }
        if sw > 0.5 {
            pts.push((x as f64 + 0.5, sy / sw));
        }
    }
    ols_slope(&pts).atan().to_degrees()
}

/// Invert monotonic Brown-Conrady `r_d = r_u * (1 + k1*r_u^2 + k2*r_u^4)` by
/// bisection on `[0, r_max]` to synthesize a ground-truth distorted source image.
fn invert_radial(r_d: f64, k1: f64, k2: f64, r_max: f64) -> f64 {
    let mut lo = 0.0f64;
    let mut hi = r_max;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let r2 = mid * mid;
        let val = mid * (1.0 + r2 * (k1 + r2 * k2));
        if val < r_d {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn vertical_and_horizontal_keystone_straighten_architectural_lines() {
    let budget = ResourceBudget::default();
    let (w, h) = (320usize, 240usize);
    let cx = 0.5 * w as f64;
    let cy = 0.5 * h as f64;
    let f = DEFAULT_KEYSTONE_FOCAL * (w.max(h) as f64);

    // Synthesize a real upward-pitched pinhole camera image of 3 vertical
    // facade pillars (left/center/right in R/G/B) converging to the vanishing
    // point `(cx, cy - f / tan(tilt_deg))`.
    let mut worst_v_err = 0.0f64;
    for &tilt_deg in &[18.0f64, -15.0, 28.0] {
        let tan_a = tilt_deg.to_radians().tan();
        let x_cols = [-85.0f64, 0.0, 85.0];
        let mut src = vec![[0.0f32, 0.0, 0.0, 1.0]; w * h];
        for y in 0..h {
            let ys = y as f64 + 0.5 - cy;
            let scale = 1.0 + ys * tan_a / f;
            for x in 0..w {
                let xs = x as f64 + 0.5 - cx;
                let mut px = [0.0f32, 0.0, 0.0, 1.0];
                for (ch, &xc) in x_cols.iter().enumerate() {
                    let line_x = xc * scale;
                    let d = (xs - line_x) / 1.8;
                    px[ch] = (-0.5 * d * d).exp() as f32;
                }
                src[y * w + x] = px;
            }
        }

        let raw_left_deg = measure_vertical_line_deg(&src, w, 10..150, 20..h - 20, 0);
        assert!(
            raw_left_deg.abs() > 3.5,
            "input pillar should be visibly tilted: {raw_left_deg}"
        );

        for filter in [ResampleFilter::Bicubic, ResampleFilter::Lanczos3] {
            let ks = Keystone {
                vertical_deg: tilt_deg,
                horizontal_deg: 0.0,
                focal: DEFAULT_KEYSTONE_FOCAL,
            };
            let out = apply_geometry_rgba_f32(
                w as u32,
                h as u32,
                &src,
                &GeometryTransform {
                    keystone: ks,
                    filter,
                    ..GeometryTransform::default()
                },
                &budget,
            )
            .unwrap();

            let err_l = measure_vertical_line_deg(&out.pixels, w, 50..100, 30..h - 30, 0);
            let err_c = measure_vertical_line_deg(&out.pixels, w, 140..180, 30..h - 30, 1);
            let err_r = measure_vertical_line_deg(&out.pixels, w, 220..270, 30..h - 30, 2);
            for (name, err) in [("left", err_l), ("center", err_c), ("right", err_r)] {
                worst_v_err = worst_v_err.max(err.abs());
                assert!(
                    err.abs() < 0.2,
                    "tilt={tilt_deg} filter={filter:?} {name} err={err:.4} deg (raw={raw_left_deg:.3})"
                );
            }

            // `Homography::from_keystone` must match `GeometryTransform.keystone`.
            let h_ks = Homography::from_keystone(ks, w as u32, h as u32).unwrap();
            let out_h = apply_geometry_rgba_f32(
                w as u32,
                h as u32,
                &src,
                &GeometryTransform {
                    homography: Some(h_ks),
                    filter,
                    ..GeometryTransform::default()
                },
                &budget,
            )
            .unwrap();
            let max_diff = out
                .pixels
                .iter()
                .zip(&out_h.pixels)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1.0e-5, "from_keystone mismatch: {max_diff}");
        }
    }

    // Horizontal keystone: 2 horizontal beams converging toward left vanishing point.
    let h_tilt = 20.0f64;
    let tan_b = h_tilt.to_radians().tan();
    let mut src_h = vec![[0.0f32, 0.0, 0.0, 1.0]; w * h];
    for y in 0..h {
        let ys = y as f64 + 0.5 - cy;
        for x in 0..w {
            let xs = x as f64 + 0.5 - cx;
            let scale = 1.0 + xs * tan_b / f;
            let dt = (ys - (-60.0 * scale)) / 1.8;
            let db = (ys - (60.0 * scale)) / 1.8;
            src_h[y * w + x] = [
                (-0.5 * dt * dt).exp() as f32,
                (-0.5 * db * db).exp() as f32,
                0.0,
                1.0,
            ];
        }
    }
    let out_h = apply_geometry_rgba_f32(
        w as u32,
        h as u32,
        &src_h,
        &GeometryTransform {
            keystone: Keystone {
                vertical_deg: 0.0,
                horizontal_deg: h_tilt,
                focal: 1.0,
            },
            filter: ResampleFilter::Lanczos3,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    let err_top = measure_horizontal_line_deg(&out_h.pixels, w, 40..w - 40, 40..80, 0);
    let err_bot = measure_horizontal_line_deg(&out_h.pixels, w, 40..w - 40, 160..200, 1);
    assert!(err_top.abs() < 0.2 && err_bot.abs() < 0.2);

    // 4-corner `Homography::from_quad_to_quad` rectifies a trapezoid onto a custom canvas.
    let src_quad = [[90.0, 30.0], [230.0, 30.0], [270.0, 210.0], [50.0, 210.0]];
    let dst_quad = [[0.0, 0.0], [160.0, 0.0], [160.0, 120.0], [0.0, 120.0]];
    let h_q = Homography::from_quad_to_quad(src_quad, dst_quad).unwrap();
    let h_inv = h_q.inverse().unwrap();
    for (s, d) in src_quad.iter().zip(&dst_quad) {
        let p = h_q.project(s[0], s[1]).unwrap();
        assert!((p[0] - d[0]).abs() < 1.0e-9 && (p[1] - d[1]).abs() < 1.0e-9);
        let back = h_inv.project(d[0], d[1]).unwrap();
        assert!((back[0] - s[0]).abs() < 1.0e-9 && (back[1] - s[1]).abs() < 1.0e-9);
    }
    let round = h_q.then(&h_inv).unwrap();
    let mid = round.project(123.4, 56.7).unwrap();
    assert!((mid[0] - 123.4).abs() < 1.0e-9 && (mid[1] - 56.7).abs() < 1.0e-9);

    println!(
        "GEOM_KEYSTONE worst_v_deg={worst_v_err:.5} h_top_deg={:.5} h_bot_deg={:.5}",
        err_top.abs(),
        err_bot.abs()
    );
}

#[test]
fn rotate_deg_straightens_horizon_and_matches_rotate90_convention() {
    let budget = ResourceBudget::default();
    let (w, h) = (320usize, 200usize);
    let cx = 0.5 * w as f64;
    let cy = 0.5 * h as f64;

    let mut worst_err = 0.0f64;
    for &crooked_deg in &[-12.5f64, -3.2, 0.75, 4.8, 17.3] {
        // Horizon tilted clockwise by `crooked_deg` (normal `(-sin, cos)`).
        let (s, c) = crooked_deg.to_radians().sin_cos();
        let mut src = vec![[0.0f32, 0.0, 0.0, 1.0]; w * h];
        for y in 0..h {
            let dy = y as f64 + 0.5 - cy;
            for x in 0..w {
                let dx = x as f64 + 0.5 - cx;
                let dist = -s * dx + c * dy;
                let v = (-0.5 * (dist / 1.5).powi(2)).exp() as f32;
                src[y * w + x] = [v, v, v, 1.0];
            }
        }
        for filter in [ResampleFilter::Bicubic, ResampleFilter::Lanczos3] {
            let out = apply_geometry_rgba_f32(
                w as u32,
                h as u32,
                &src,
                &GeometryTransform {
                    rotate_deg: -crooked_deg,
                    filter,
                    ..GeometryTransform::default()
                },
                &budget,
            )
            .unwrap();
            let err = measure_horizontal_line_deg(&out.pixels, w, 40..w - 40, 80..120, 0);
            worst_err = worst_err.max(err.abs());
            assert!(
                err.abs() < 0.1,
                "angle={crooked_deg} filter={filter:?} err={err:.5} deg"
            );
        }
    }

    // Exact 90/180/270/360/-90/450 CW rotations match `SpatialOp::Rotate90` on a square.
    let n = 11u32;
    let sq: Vec<[f32; 4]> = (0..n * n)
        .map(|i| {
            let x = (i % n) as f32 / 10.0;
            let y = (i / n) as f32 / 10.0;
            [x, y, 1.5 * x + 0.25, 1.0]
        })
        .collect();
    for (deg, turns) in [
        (0.0, 0u32),
        (90.0, 1),
        (180.0, 2),
        (270.0, 3),
        (-90.0, 3),
        (360.0, 0),
        (450.0, 1),
        (-1.0e-300, 0),
    ] {
        let (_, _, expected) = (SpatialOp::Rotate90 {
            quarter_turns: turns,
        })
        .apply_rgba_f32(n, n, &sq)
        .unwrap();
        let out = apply_geometry_rgba_f32(
            n,
            n,
            &sq,
            &GeometryTransform {
                rotate_deg: deg,
                auto_crop: true,
                filter: ResampleFilter::Lanczos3,
                ..GeometryTransform::default()
            },
            &budget,
        )
        .unwrap();
        assert_eq!(out.output_rect, CropRect::new(0, 0, n, n), "deg={deg}");
        assert_eq!(out.pixels, expected, "deg={deg}");
    }

    println!("GEOM_HORIZON worst_err_deg={worst_err:.6}");
}

#[test]
fn radial_distortion_restores_barrel_and_pincushion_grids_and_guards_foldover() {
    let budget = ResourceBudget::default();
    let (w, h) = (256usize, 192usize);
    let cx = 0.5 * w as f64;
    let cy = 0.5 * h as f64;
    let r_norm = (cx * cx + cy * cy).sqrt();

    let eval_grid = |ux: f64, uy: f64| -> [f32; 4] {
        let gx = ((ux - cx) / 32.0 - ((ux - cx) / 32.0).round()) * 32.0;
        let gy = ((uy - cy) / 32.0 - ((uy - cy) / 32.0).round()) * 32.0;
        let r = (-0.5 * (gx / 1.8).powi(2)).exp() as f32;
        let g = (-0.5 * (gy / 1.8).powi(2)).exp() as f32;
        [r, g, 0.25, 1.0]
    };

    for (label, k1, k2, r_max) in [
        ("barrel", -0.22f64, 0.04f64, 1.5f64),
        ("pincushion", 0.28f64, -0.05f64, 1.5f64),
    ] {
        let mut distorted = vec![[0.0f32; 4]; w * h];
        for y in 0..h {
            let dy = y as f64 + 0.5 - cy;
            for x in 0..w {
                let dx = x as f64 + 0.5 - cx;
                let rd = (dx * dx + dy * dy).sqrt() / r_norm;
                let (ux, uy) = if rd > 1.0e-12 {
                    let ru = invert_radial(rd, k1, k2, r_max);
                    let s = ru / rd;
                    (cx + dx * s, cy + dy * s)
                } else {
                    (cx, cy)
                };
                distorted[y * w + x] = eval_grid(ux, uy);
            }
        }

        let out = apply_geometry_rgba_f32(
            w as u32,
            h as u32,
            &distorted,
            &GeometryTransform {
                distortion: RadialDistortion {
                    k1,
                    k2,
                    center: [0.5, 0.5],
                },
                auto_crop: true,
                filter: ResampleFilter::Lanczos3,
                ..GeometryTransform::default()
            },
            &budget,
        )
        .unwrap();

        let rect = out.output_rect;
        let mut se_after = 0.0f64;
        let mut se_before = 0.0f64;
        let mut count = 0usize;
        for oy in 4..(rect.height as usize - 4) {
            let uy = (rect.y as usize + oy) as f64 + 0.5;
            for ox in 4..(rect.width as usize - 4) {
                let ux = (rect.x as usize + ox) as f64 + 0.5;
                let gt = eval_grid(ux, uy);
                let p = out.pixels[oy * (rect.width as usize) + ox];
                let d = distorted[(rect.y as usize + oy) * w + (rect.x as usize + ox)];
                for c in 0..2 {
                    let ea = f64::from(p[c] - gt[c]);
                    let eb = f64::from(d[c] - gt[c]);
                    se_after += ea * ea;
                    se_before += eb * eb;
                    count += 1;
                }
            }
        }
        let rmse_before = (se_before / count as f64).sqrt();
        let rmse_after = (se_after / count as f64).sqrt();
        assert!(rmse_before > 0.15, "{label} before={rmse_before}");
        assert!(
            rmse_after < 0.005,
            "{label} rmse_after={rmse_after} (before={rmse_before})"
        );
        println!(
            "GEOM_DISTORTION {label} k1={k1} k2={k2} rmse_before={rmse_before:.5} rmse_after={rmse_after:.6} crop={rect:?}"
        );
    }

    // Closed-form fold-over roots.
    let d_mono = RadialDistortion {
        k1: 0.2,
        k2: 0.1,
        center: [0.5, 0.5],
    };
    assert_eq!(d_mono.max_monotonic_r2(), None);
    let d_lin = RadialDistortion {
        k1: -0.5,
        k2: 0.0,
        center: [0.5, 0.5],
    };
    assert!((d_lin.max_monotonic_r2().unwrap() - (2.0 / 3.0)).abs() < 1.0e-12);
    let d_quad = RadialDistortion {
        k1: -0.5,
        k2: 0.1,
        center: [0.5, 0.5],
    };
    assert!((d_quad.max_monotonic_r2().unwrap() - 1.0).abs() < 1.0e-12);
    let d_huge = RadialDistortion {
        k1: 1.0e200,
        k2: -1.0e200,
        center: [0.5, 0.5],
    };
    assert_eq!(d_huge.max_monotonic_r2(), Some(0.0));

    // Extreme barrel `k1 = -0.8` folds over at `r^2 = 1/2.4 ≈ 0.4167`: corners
    // must be marked invalid (`[0; 4]`) even under `Clamp`, and `auto_crop`
    // stays strictly inside the monotonic disk.
    let opaque = vec![[0.5f32, 0.4, 0.3, 1.0]; 80 * 80];
    let fold_tf = GeometryTransform {
        distortion: RadialDistortion {
            k1: -0.8,
            k2: 0.0,
            center: [0.5, 0.5],
        },
        border: BorderMode::Clamp,
        ..GeometryTransform::default()
    };
    let uncropped = apply_geometry_rgba_f32(80, 80, &opaque, &fold_tf, &budget).unwrap();
    assert_eq!(uncropped.pixels[0], [0.0; 4]);
    assert_eq!(uncropped.pixels[40 * 80 + 40][3], 1.0);
}

#[test]
fn single_pass_composed_warp_beats_sequential_multi_resampling() {
    let budget = ResourceBudget::default();
    let (w, h) = (192usize, 192usize);
    // High-frequency smooth grating in source coordinates to reveal resampling blur.
    let src_fn = |px: f64, py: f64| -> f64 {
        0.5 + 0.25 * (1.35 * px + 0.45 * py).sin() + 0.25 * (0.35 * px - 1.45 * py).cos()
    };
    let mut src = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = src_fn(x as f64 + 0.5, y as f64 + 0.5) as f32;
            src[y * w + x] = [v, v, v, 1.0];
        }
    }

    let dist = RadialDistortion {
        k1: -0.15,
        k2: 0.02,
        center: [0.5, 0.5],
    };
    let ks = Keystone {
        vertical_deg: 14.0,
        horizontal_deg: -9.0,
        focal: 1.0,
    };
    let rot = 11.3;
    let scale = 1.08;
    let filter = ResampleFilter::Bicubic;

    let composed_tf = GeometryTransform {
        distortion: dist,
        keystone: ks,
        rotate_deg: rot,
        scale,
        filter,
        ..GeometryTransform::default()
    };
    let plan = plan_geometry(w as u32, h as u32, &composed_tf, &budget).unwrap();
    assert_eq!(plan.scratch_bytes(), 0);
    let single = apply_geometry_rgba_f32(w as u32, h as u32, &src, &composed_tf, &budget).unwrap();

    // Sequential 4-pass execution of the exact same stages.
    let p1 = apply_geometry_rgba_f32(
        w as u32,
        h as u32,
        &src,
        &GeometryTransform {
            distortion: dist,
            filter,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    let p2 = apply_geometry_rgba_f32(
        w as u32,
        h as u32,
        &p1.pixels,
        &GeometryTransform {
            keystone: ks,
            filter,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    let p3 = apply_geometry_rgba_f32(
        w as u32,
        h as u32,
        &p2.pixels,
        &GeometryTransform {
            rotate_deg: rot,
            filter,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    let multi = apply_geometry_rgba_f32(
        w as u32,
        h as u32,
        &p3.pixels,
        &GeometryTransform {
            scale,
            filter,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();

    let (mut se_single, mut se_multi, mut n) = (0.0f64, 0.0f64, 0usize);
    for y in 40..h - 40 {
        for x in 40..w - 40 {
            let [px, py] = plan.map_output_pixel_to_src(x as u32, y as u32).unwrap();
            let gt = src_fn(px, py);
            let es = f64::from(single.pixels[y * w + x][0]) - gt;
            let em = f64::from(multi.pixels[y * w + x][0]) - gt;
            se_single += es * es;
            se_multi += em * em;
            n += 1;
        }
    }
    let rmse_single = (se_single / n as f64).sqrt();
    let rmse_multi = (se_multi / n as f64).sqrt();
    assert!(
        rmse_single < rmse_multi * 0.75,
        "single-pass should be strictly sharper: single={rmse_single} multi={rmse_multi}"
    );
    // Also verify canceling rotation + homography via `then` yields exact identity pixels.
    let h_ks = Homography::from_keystone(ks, w as u32, h as u32).unwrap();
    let h_cancel = h_ks.inverse().unwrap();
    let canceled = apply_geometry_rgba_f32(
        w as u32,
        h as u32,
        &src,
        &GeometryTransform {
            keystone: ks,
            homography: Some(h_cancel),
            filter: ResampleFilter::Bicubic,
            border: BorderMode::Clamp,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    let max_cancel_err = canceled
        .pixels
        .iter()
        .zip(&src)
        .map(|(a, b)| (a[0] - b[0]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_cancel_err < 1.0e-5,
        "single-pass inverse cancellation err={max_cancel_err}"
    );

    println!(
        "GEOM_SINGLE_PASS rmse_single={rmse_single:.6} rmse_4pass={rmse_multi:.6} cancel_max_err={max_cancel_err:.2e}"
    );
}

#[test]
fn auto_crop_guarantees_zero_invalid_pixels_and_exact_unit_alpha() {
    let budget = ResourceBudget::default();
    let (w, h) = (180u32, 120u32);
    let src: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            let x = (i % w) as f32 / w as f32;
            let y = (i / w) as f32 / h as f32;
            [0.1 + 0.8 * x, 0.1 + 0.8 * y, 0.5, 1.0]
        })
        .collect();

    let shift = Homography::new([[1.0, 0.0, 17.0], [0.0, 1.0, -9.0], [0.0, 0.0, 1.0]]).unwrap();
    let cases: [(&str, GeometryTransform); 9] = [
        ("identity", GeometryTransform::default()),
        (
            "rotate_12",
            GeometryTransform {
                rotate_deg: 12.0,
                ..GeometryTransform::default()
            },
        ),
        (
            "rotate_45",
            GeometryTransform {
                rotate_deg: 45.0,
                ..GeometryTransform::default()
            },
        ),
        (
            "keystone_v30",
            GeometryTransform {
                keystone: Keystone {
                    vertical_deg: 30.0,
                    horizontal_deg: 0.0,
                    focal: 1.0,
                },
                ..GeometryTransform::default()
            },
        ),
        (
            "pincushion",
            GeometryTransform {
                distortion: RadialDistortion {
                    k1: 0.35,
                    k2: 0.10,
                    center: [0.5, 0.5],
                },
                ..GeometryTransform::default()
            },
        ),
        (
            // Non-convex (concave edge midpoints!) valid region.
            "barrel_zoom_out",
            GeometryTransform {
                distortion: RadialDistortion {
                    k1: -0.25,
                    k2: 0.02,
                    center: [0.45, 0.55],
                },
                scale: 0.72,
                ..GeometryTransform::default()
            },
        ),
        (
            "barrel_foldover",
            GeometryTransform {
                distortion: RadialDistortion {
                    k1: -0.8,
                    k2: 0.0,
                    center: [0.5, 0.5],
                },
                ..GeometryTransform::default()
            },
        ),
        (
            "combined_all",
            GeometryTransform {
                distortion: RadialDistortion {
                    k1: 0.22,
                    k2: -0.08,
                    center: [0.5, 0.5],
                },
                keystone: Keystone {
                    vertical_deg: 22.0,
                    horizontal_deg: -14.0,
                    focal: 0.9,
                },
                rotate_deg: -7.5,
                scale: 0.95,
                ..GeometryTransform::default()
            },
        ),
        (
            "int_shift",
            GeometryTransform {
                homography: Some(shift),
                ..GeometryTransform::default()
            },
        ),
    ];

    for (name, base) in &cases {
        let rect = compute_auto_crop(w, h, base, &budget).unwrap();
        assert!(rect.fits_in(w, h), "{name}: {rect:?}");
        if *name == "identity" {
            assert_eq!(rect, CropRect::new(0, 0, w, h));
        }
        if *name == "int_shift" {
            assert_eq!(rect, CropRect::new(17, 0, w - 17, h - 9));
        }
        for filter in [
            ResampleFilter::Bilinear,
            ResampleFilter::Bicubic,
            ResampleFilter::Lanczos3,
        ] {
            let tf = GeometryTransform {
                auto_crop: true,
                filter,
                border: BorderMode::Zero,
                ..*base
            };
            let plan = plan_geometry(w, h, &tf, &budget).unwrap();
            assert_eq!(plan.auto_crop_rect(), Some(rect));
            assert_eq!(plan.output_rect(), rect);
            let out = apply_geometry_rgba_f32(w, h, &src, &tf, &budget).unwrap();
            for oy in 0..out.height {
                for ox in 0..out.width {
                    let [px, py] = plan
                        .map_output_pixel_to_src(ox, oy)
                        .expect("auto_crop pixel must map cleanly");
                    assert!(
                        px >= 0.5
                            && px <= f64::from(w) - 0.5
                            && py >= 0.5
                            && py <= f64::from(h) - 0.5,
                        "{name} ({ox},{oy}) mapped OOB ({px},{py})"
                    );
                    assert!(plan.is_canvas_pixel_valid(rect.x + ox, rect.y + oy));
                    let p = out.pixels[(oy * out.width + ox) as usize];
                    assert_eq!(
                        p[3], 1.0,
                        "{name} {filter:?} ({ox},{oy}) alpha fringe: {}",
                        p[3]
                    );
                    assert!(p.iter().all(|v| v.is_finite()));
                }
            }
            // Explicit `crop: Some(Pixels(rect))` with `auto_crop: false` matches identically.
            let manual = apply_geometry_rgba_f32(
                w,
                h,
                &src,
                &GeometryTransform {
                    auto_crop: false,
                    crop: Some(CropSpec::Pixels(rect)),
                    filter,
                    border: BorderMode::Zero,
                    ..*base
                },
                &budget,
            )
            .unwrap();
            assert_eq!(out.pixels, manual.pixels, "{name} {filter:?}");
        }
        println!(
            "GEOM_AUTOCROP {name} rect=({},{},{}x{}) area_pct={:.1}",
            rect.x,
            rect.y,
            rect.width,
            rect.height,
            100.0 * (rect.area() as f64) / f64::from(w * h)
        );
    }

    // `auto_crop` + `CropSpec::aspect(4, 5)` stays strictly inside auto_crop with alpha == 1.0.
    let framed = apply_geometry_rgba_f32(
        w,
        h,
        &src,
        &GeometryTransform {
            rotate_deg: 9.0,
            auto_crop: true,
            crop: Some(CropSpec::aspect(4, 5)),
            filter: ResampleFilter::Lanczos3,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    let ac = framed.auto_crop_rect.unwrap();
    assert!(framed.output_rect.x >= ac.x && framed.output_rect.y >= ac.y);
    assert!(framed.output_rect.x + framed.width <= ac.x + ac.width);
    assert!(framed.output_rect.y + framed.height <= ac.y + ac.height);
    assert!(framed.pixels.iter().all(|p| p[3] == 1.0));
    let ratio = f64::from(framed.width) / f64::from(framed.height);
    assert!((ratio - 0.8).abs() < 0.02, "ratio={ratio}");

    // `compute_auto_crop` ignores an invalid/unrelated `crop` field.
    let ignored_crop = GeometryTransform {
        rotate_deg: 5.0,
        crop: Some(CropSpec::aspect(0, 1)),
        ..GeometryTransform::default()
    };
    assert!(compute_auto_crop(w, h, &ignored_crop, &budget).is_ok());

    // Tiny images (1x1, 2x2, 4x4) and extreme zoom-out (scale = 0.05) + off-canvas failure.
    let one = [[0.2f32, 0.4, 0.6, 1.0]];
    let r1 = apply_geometry_rgba_f32(
        1,
        1,
        &one,
        &GeometryTransform {
            rotate_deg: 33.0,
            auto_crop: true,
            filter: ResampleFilter::Lanczos3,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(r1.output_rect, CropRect::new(0, 0, 1, 1));
    assert_eq!(r1.pixels, one);
    for dim in [2u32, 4u32] {
        let tiny = vec![[0.3f32, 0.6, 0.9, 1.0]; (dim * dim) as usize];
        let rt = apply_geometry_rgba_f32(
            dim,
            dim,
            &tiny,
            &GeometryTransform {
                rotate_deg: if dim == 2 { 0.0 } else { 5.0 },
                scale: if dim == 2 { 1.2 } else { 1.0 },
                auto_crop: true,
                filter: ResampleFilter::Lanczos3,
                ..GeometryTransform::default()
            },
            &budget,
        )
        .unwrap();
        assert!(rt.width >= 1 && rt.height >= 1);
        assert!(rt.pixels.iter().all(|p| p[3] == 1.0));
    }

    // Confirm `barrel_zoom_out` truly exercises a non-convex valid region (the
    // row/col just outside has valid endpoints and an invalid midpoint).
    let bzo_tf = GeometryTransform {
        distortion: RadialDistortion {
            k1: -0.25,
            k2: 0.02,
            center: [0.45, 0.55],
        },
        scale: 0.72,
        ..GeometryTransform::default()
    };
    let bzo_plan = plan_geometry(w, h, &bzo_tf, &budget).unwrap();
    let bzo_rect = compute_auto_crop(w, h, &bzo_tf, &budget).unwrap();
    assert!(bzo_rect.y > 0);
    let y_out = bzo_rect.y - 1;
    let x_l = bzo_rect.x;
    let x_r = bzo_rect.x + bzo_rect.width - 1;
    let x_mid = 81u32; // near optical center x = 0.45 * 180
    assert!(
        bzo_plan.is_canvas_pixel_valid(x_l, y_out)
            && bzo_plan.is_canvas_pixel_valid(x_r, y_out)
            && !bzo_plan.is_canvas_pixel_valid(x_mid, y_out),
        "expected concave top edge at y={y_out}: rect={bzo_rect:?}"
    );

    let tiny_zoom = compute_auto_crop(
        200,
        200,
        &GeometryTransform {
            scale: MIN_GEOMETRY_SCALE,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    assert!(tiny_zoom.width >= 8 && tiny_zoom.height >= 8);

    let off_canvas = GeometryTransform {
        homography: Some(
            Homography::new([[1.0, 0.0, 10_000.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap(),
        ),
        auto_crop: true,
        ..GeometryTransform::default()
    };
    assert!(matches!(
        plan_geometry(w, h, &off_canvas, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn aspect_normalized_and_pixel_crops_match_exact_bounds() {
    let budget = ResourceBudget::default();

    // Exact aspect ratios on divisible frames.
    assert_eq!(
        resolve_crop(1500, 1000, &CropSpec::aspect(3, 2)).unwrap(),
        CropRect::new(0, 0, 1500, 1000)
    );
    assert_eq!(
        resolve_crop(1500, 1000, &CropSpec::aspect(4, 5)).unwrap(),
        CropRect::new(350, 0, 800, 1000)
    );
    assert_eq!(
        resolve_crop(1500, 1000, &CropSpec::aspect(1, 1)).unwrap(),
        CropRect::new(250, 0, 1000, 1000)
    );
    assert_eq!(
        resolve_crop(1600, 1200, &CropSpec::aspect(16, 9)).unwrap(),
        CropRect::new(0, 150, 1600, 900)
    );
    assert_eq!(
        resolve_crop(1600, 1200, &CropSpec::aspect_anchored(16, 9, [0.0, 0.0])).unwrap(),
        CropRect::new(0, 0, 1600, 900)
    );
    assert_eq!(
        resolve_crop(1600, 1200, &CropSpec::aspect_anchored(16, 9, [1.0, 1.0])).unwrap(),
        CropRect::new(0, 300, 1600, 900)
    );
    // Offset shifts by fraction of frame and clamps cleanly inside bounds.
    assert_eq!(
        resolve_crop(
            1000,
            1000,
            &CropSpec::Aspect {
                aspect_w: 4,
                aspect_h: 5,
                anchor: [0.5, 0.5],
                offset: [0.05, 0.0],
            }
        )
        .unwrap(),
        CropRect::new(150, 0, 800, 1000)
    );
    assert_eq!(
        resolve_crop(
            1000,
            1000,
            &CropSpec::Aspect {
                aspect_w: 4,
                aspect_h: 5,
                anchor: [0.5, 0.5],
                offset: [0.9, -0.9],
            }
        )
        .unwrap(),
        CropRect::new(200, 0, 800, 1000)
    );
    // `u32::MAX` aspect ratio does not overflow (`u128` arithmetic).
    assert_eq!(
        resolve_crop(100, 100, &CropSpec::aspect(u32::MAX, u32::MAX)).unwrap(),
        CropRect::new(0, 0, 100, 100)
    );
    // Extreme aspect collapsing to 0 px fails closed.
    assert!(resolve_crop(100, 100, &CropSpec::aspect(u32::MAX, 1)).is_err());
    assert!(resolve_crop(100, 100, &CropSpec::aspect(1, 1_000_000)).is_err());
    assert!(resolve_crop(100, 100, &CropSpec::aspect(0, 1)).is_err());
    assert!(resolve_crop(100, 100, &CropSpec::aspect(1, 0)).is_err());
    assert!(resolve_crop(100, 100, &CropSpec::aspect_anchored(1, 1, [f64::NAN, 0.5])).is_err());
    assert!(resolve_crop(100, 100, &CropSpec::aspect_anchored(1, 1, [1.1, 0.5])).is_err());
    assert!(
        resolve_crop(
            100,
            100,
            &CropSpec::Aspect {
                aspect_w: 1,
                aspect_h: 1,
                anchor: [0.5, 0.5],
                offset: [1.01, 0.0],
            }
        )
        .is_err()
    );

    // Normalized crop.
    assert_eq!(
        resolve_crop(
            200,
            100,
            &CropSpec::Normalized {
                x: 0.25,
                y: 0.1,
                width: 0.5,
                height: 0.8,
            }
        )
        .unwrap(),
        CropRect::new(50, 10, 100, 80)
    );
    assert!(
        resolve_crop(
            10,
            10,
            &CropSpec::Normalized {
                x: 0.2,
                y: 0.2,
                width: 0.001,
                height: 0.5,
            }
        )
        .is_err()
    );
    assert!(
        resolve_crop(
            100,
            100,
            &CropSpec::Normalized {
                x: 0.6,
                y: 0.0,
                width: 0.5,
                height: 1.0,
            }
        )
        .is_err()
    );
    assert!(
        resolve_crop(
            100,
            100,
            &CropSpec::Normalized {
                x: f64::NAN,
                y: 0.0,
                width: 0.5,
                height: 0.5,
            }
        )
        .is_err()
    );

    // Pixel crop overflow and exact copy / in-place parity.
    assert!(matches!(
        CropSpec::Pixels(CropRect::new(u32::MAX, 0, 2, 1)).validate(),
        Err(ImgError::IntegerOverflow { .. })
    ));
    assert!(matches!(
        CropSpec::Pixels(CropRect::new(0, u32::MAX, 1, 2)).validate(),
        Err(ImgError::IntegerOverflow { .. })
    ));
    let src: Vec<[f32; 4]> = (0..6 * 4).map(|i| [i as f32, 0.5, 2.5, 1.0]).collect();
    let spec = CropSpec::aspect(1, 1);
    let (rect, out) = apply_crop_rgba_f32(6, 4, &src, &spec, &budget).unwrap();
    assert_eq!(rect, CropRect::new(1, 0, 4, 4));
    let mut in_place = src.clone();
    let rect_ip = apply_crop_rgba_f32_in_place(6, 4, &mut in_place, &spec).unwrap();
    assert_eq!(rect_ip, rect);
    assert_eq!(in_place, out);
    assert_eq!(out[0], [1.0, 0.5, 2.5, 1.0]);
    assert_eq!(out[15], [22.0, 0.5, 2.5, 1.0]);
}

#[test]
fn singular_negative_w_oversized_budgets_and_nonfinite_inputs_fail_closed() {
    let budget = ResourceBudget::default();

    // Singular, non-finite, and ill-conditioned homographies.
    let bad_mats = [
        [[0.0; 3]; 3],
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, MIN_HOMOGRAPHY_DET * 0.1],
        ],
        [
            [1.0e6, 1.0e6, 0.0],
            [1.0e6, 1.0e6 + 1.0e-10, 0.0],
            [0.0, 0.0, 1.0],
        ],
        [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[f64::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [
            [1.0e200, 0.0, 0.0],
            [0.0, 1.0e200, 0.0],
            [0.0, 0.0, 1.0e200],
        ],
    ];
    for m in bad_mats {
        assert!(
            matches!(Homography::new(m), Err(ImgError::MalformedContainer { .. })),
            "expected rejection for {m:?}"
        );
    }

    // Concave / self-intersecting / collinear quads rejected.
    let unit = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
    let bowtie = [[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]];
    let concave = [[0.0, 0.0], [10.0, 0.0], [2.0, 2.0], [0.0, 10.0]];
    assert!(Homography::from_quad_to_quad(bowtie, unit).is_err());
    assert!(Homography::from_quad_to_quad(concave, unit).is_err());

    // Negative-`w` and horizon-crossing homographies fail closed on canvas.
    let neg_w_mats = [
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        // Inverse has `w = 1 - 0.01 * x`, hitting `0` at `x = 100`.
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 0.0, 1.0]],
        // Inverse crosses into negative `w` at `x = 50`.
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.02, 0.0, 1.0]],
        // Near-horizon (`w_min / w_max < MIN_PROJECTIVE_W`).
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [(1.0 - 0.5 * MIN_PROJECTIVE_W) / 100.0, 0.0, 1.0],
        ],
    ];
    for m in neg_w_mats {
        let h = Homography::new(m).unwrap();
        let tf = GeometryTransform {
            homography: Some(h),
            ..GeometryTransform::default()
        };
        assert!(
            matches!(
                plan_geometry(100, 100, &tf, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "expected w<=0 rejection for {m:?}"
        );
    }

    // Extreme keystone with tiny focal crosses horizon (`w <= 0`) and fails closed.
    let bad_ks = GeometryTransform {
        keystone: Keystone {
            vertical_deg: MAX_KEYSTONE_TILT_DEG,
            horizontal_deg: 0.0,
            focal: MIN_KEYSTONE_FOCAL,
        },
        ..GeometryTransform::default()
    };
    assert!(matches!(
        plan_geometry(100, 100, &bad_ks, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Positive homogeneous scaling `c * I` is accepted identically.
    let scaled_id = GeometryTransform {
        homography: Some(
            Homography::new([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]).unwrap(),
        ),
        ..GeometryTransform::default()
    };
    let p_id = plan_geometry(16, 16, &scaled_id, &budget).unwrap();
    assert_eq!(p_id.map_canvas_to_src(3.5, 7.5), Some([3.5, 7.5]));

    // Parameter bounds.
    assert!(
        (GeometryTransform {
            rotate_deg: f64::NAN,
            ..GeometryTransform::default()
        })
        .validate()
        .is_err()
    );
    assert!(
        (GeometryTransform {
            scale: MAX_GEOMETRY_SCALE + 0.1,
            ..GeometryTransform::default()
        })
        .validate()
        .is_err()
    );
    assert!(
        (GeometryTransform {
            scale: MIN_GEOMETRY_SCALE * 0.5,
            ..GeometryTransform::default()
        })
        .validate()
        .is_err()
    );
    assert!(
        (GeometryTransform {
            output_size: Some((0, 10)),
            ..GeometryTransform::default()
        })
        .validate()
        .is_err()
    );
    assert!(
        (Keystone {
            vertical_deg: MAX_KEYSTONE_TILT_DEG + 1.0,
            ..Keystone::default()
        })
        .validate()
        .is_err()
    );
    assert!(
        (Keystone {
            focal: MAX_KEYSTONE_FOCAL + 0.1,
            ..Keystone::default()
        })
        .validate()
        .is_err()
    );
    assert!(
        (RadialDistortion {
            k1: MAX_DISTORTION_COEFF + 0.1,
            ..RadialDistortion::default()
        })
        .validate()
        .is_err()
    );

    // Malformed params fail with `MalformedContainer` BEFORE `BudgetExceeded`.
    let tiny_budget = ResourceBudget {
        max_live_bytes: 1,
        max_total_bytes: 1,
        ..ResourceBudget::default()
    };
    let src = vec![[0.5f32, 0.5, 0.5, 1.0]; 16 * 16];
    let bad_tf = GeometryTransform {
        homography: Some(Homography {
            matrix: [[0.0; 3]; 3],
        }),
        ..GeometryTransform::default()
    };
    assert!(matches!(
        apply_geometry_rgba_f32(16, 16, &src, &bad_tf, &tiny_budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Oversized output dimensions & exact `max_live_bytes` boundary.
    let huge_tf = GeometryTransform {
        output_size: Some((budget.max_width + 1, 16)),
        ..GeometryTransform::default()
    };
    assert!(matches!(
        plan_geometry(16, 16, &huge_tf, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));
    let rot_tf = GeometryTransform {
        rotate_deg: 7.0,
        crop: Some(CropSpec::Pixels(CropRect::new(2, 2, 8, 8))),
        ..GeometryTransform::default()
    };
    let exact_bytes = 8 * 8 * 16u64;
    let b_exact = ResourceBudget {
        max_live_bytes: exact_bytes,
        max_total_bytes: exact_bytes,
        ..ResourceBudget::default()
    };
    let b_short = ResourceBudget {
        max_live_bytes: exact_bytes - 1,
        max_total_bytes: exact_bytes - 1,
        ..ResourceBudget::default()
    };
    assert!(apply_geometry_rgba_f32(16, 16, &src, &rot_tf, &b_exact).is_ok());
    assert!(matches!(
        apply_geometry_rgba_f32(16, 16, &src, &rot_tf, &b_short),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // `apply_geometry_plan_rgba_f32_into` rejects wrong dst len and succeeds with exact len.
    let plan = plan_geometry(16, 16, &rot_tf, &b_short).unwrap();
    let mut bad_dst = vec![[0.0f32; 4]; 63];
    assert!(apply_geometry_plan_rgba_f32_into(&plan, &src, &mut bad_dst).is_err());
    let mut ok_dst = vec![[0.0f32; 4]; 64];
    apply_geometry_plan_rgba_f32_into(&plan, &src, &mut ok_dst).unwrap();

    // Non-finite / `f32::MAX` source samples + huge `Clamp`/`Reflect` coordinates never leak NaN/Inf.
    let mut dirty = vec![[f32::MAX, -f32::MAX, 4.0, 1.0]; 4 * 4];
    dirty[5] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    dirty[6] = [0.0, 0.0, 0.0, 0.0];
    let huge_zoom_out =
        Homography::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e12]]).unwrap();
    for border in [BorderMode::Zero, BorderMode::Clamp, BorderMode::Reflect] {
        for h_opt in [None, Some(huge_zoom_out)] {
            let out = apply_geometry_rgba_f32(
                4,
                4,
                &dirty,
                &GeometryTransform {
                    homography: h_opt,
                    rotate_deg: 13.0,
                    filter: ResampleFilter::Lanczos3,
                    border,
                    ..GeometryTransform::default()
                },
                &budget,
            )
            .unwrap();
            for p in &out.pixels {
                assert!(p.iter().all(|v| v.is_finite()), "non-finite output: {p:?}");
                assert!((0.0..=1.0).contains(&p[3]), "alpha out of [0,1]: {}", p[3]);
            }
        }
    }

    // HDR linear RGB > 1.0 is preserved without clipping to 1.0.
    let hdr = vec![[3.5f32, 1.25, 0.5, 1.0]; 8 * 8];
    let hdr_out = apply_geometry_rgba_f32(
        8,
        8,
        &hdr,
        &GeometryTransform {
            rotate_deg: 15.0,
            auto_crop: true,
            filter: ResampleFilter::Bicubic,
            ..GeometryTransform::default()
        },
        &budget,
    )
    .unwrap();
    for p in &hdr_out.pixels {
        assert!((p[0] - 3.5).abs() < 1.0e-6);
        assert!((p[1] - 1.25).abs() < 1.0e-6);
        assert_eq!(p[3], 1.0);
    }
}

#[test]
fn homography_inverse_and_from_keystone_always_return_validated_matrices() {
    // Huge-scale homogeneous matrix has `det = 1e15` (valid forward), so its
    // inverse has `det = 1e-15 < MIN_HOMOGRAPHY_DET` and must fail closed inside
    // `inverse()` rather than returning an `Ok` matrix that fails `validate()`.
    let huge = Homography::new([[1.0e5, 0.0, 0.0], [0.0, 1.0e5, 0.0], [0.0, 0.0, 1.0e5]]).unwrap();
    assert!(huge.validate().is_ok());
    assert!(huge.inverse().is_err());
    assert!(huge.inverse().and_then(|inv| inv.validate()).is_err());

    // Asymmetric `det > 1e12` also fails closed in `inverse()`.
    let asym = Homography::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e13]]).unwrap();
    assert!(asym.inverse().is_err());

    // Scales whose inverse satisfies `|det| >= MIN_HOMOGRAPHY_DET` succeed and validate.
    for s in [1.0e-3, 1.0, 1.0e3] {
        let h = Homography::new([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]]).unwrap();
        let inv = h.inverse().unwrap();
        assert!(inv.validate().is_ok());
        assert!(inv.inverse().unwrap().validate().is_ok());
    }

    // `from_keystone` returns a validated forward homography whose inverse also validates.
    for (v, h, f, w, ht) in [
        (0.0, 0.0, DEFAULT_KEYSTONE_FOCAL, 64, 48),
        (25.0, -18.0, 1.2, 1024, 768),
        (MAX_KEYSTONE_TILT_DEG, -MAX_KEYSTONE_TILT_DEG, 2.0, 640, 480),
        (45.0, 45.0, MIN_KEYSTONE_FOCAL, 8, 8),
        (30.0, -30.0, MAX_KEYSTONE_FOCAL, 4096, 3072),
    ] {
        let ks = Keystone {
            vertical_deg: v,
            horizontal_deg: h,
            focal: f,
        };
        if let Ok(fwd) = Homography::from_keystone(ks, w, ht) {
            assert!(fwd.validate().is_ok());
            if let Ok(inv) = fwd.inverse() {
                assert!(inv.validate().is_ok());
            }
        }
    }
    let std_fwd = Homography::from_keystone(
        Keystone {
            vertical_deg: 20.0,
            horizontal_deg: -10.0,
            focal: 1.0,
        },
        640,
        480,
    )
    .unwrap();
    assert!(std_fwd.validate().is_ok());
    assert!(std_fwd.inverse().unwrap().validate().is_ok());
}
