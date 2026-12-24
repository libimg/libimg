use libimg_ops::{Lut1D, Op, OpKind};
use libimg_testkit::generators::{
    ODD_DIMS, constant_rgba_f32, ramp_rgba_f32, random_hdr_rgba_f32, random_rgba_f32,
};
use libimg_testkit::oracles::{assert_all_finite, assert_rgba_f32_close, assert_rgba_f32_exact};

#[test]
fn point_ops_algebraic_identities_and_inverses() {
    let (w, h) = (37, 29);
    let src = random_rgba_f32(w, h, 0xA11C_E001);

    let identities = [
        Op::Add { value: [0.0; 4] },
        Op::Mul { value: [1.0; 4] },
        Op::Fma {
            mul: [1.0; 4],
            add: [0.0; 4],
        },
        Op::Gamma { gamma: [1.0; 4] },
        Op::Levels {
            in_min: [0.0; 4],
            in_max: [1.0; 4],
            gamma: [1.0; 4],
            out_min: [0.0; 4],
            out_max: [1.0; 4],
        },
        Op::Exposure { ev: 0.0 },
        Op::WhiteBalance { scales: [1.0; 3] },
        Op::ColorMatrix3x3 {
            matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        Op::ColorMatrix4x4 {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
        Op::Lut1D {
            table: vec![0.0, 0.5, 1.0],
        },
    ];

    for op in &identities {
        assert_eq!(op.kind(), OpKind::Point);
        assert_eq!(op.halo_radius(), (0, 0));
        let mut buf = src.clone();
        op.apply_rgba_f32(w, h, &mut buf).unwrap();
        assert_rgba_f32_close(&buf, &src, 1e-6, 1e-6, op.id());
    }

    // Double Invert == identity on RGB while preserving alpha verbatim.
    let mut inv = src.clone();
    Op::Invert.apply_rgba_f32(w, h, &mut inv).unwrap();
    Op::Invert.apply_rgba_f32(w, h, &mut inv).unwrap();
    assert_rgba_f32_close(&inv, &src, 1e-6, 1e-6, "double_invert");

    // Add(+delta) then Add(-delta) == identity.
    let delta = [0.25, -0.125, 0.5, -0.0625];
    let mut add_rt = src.clone();
    Op::Add { value: delta }
        .apply_rgba_f32(w, h, &mut add_rt)
        .unwrap();
    Op::Add {
        value: [-delta[0], -delta[1], -delta[2], -delta[3]],
    }
    .apply_rgba_f32(w, h, &mut add_rt)
    .unwrap();
    assert_rgba_f32_close(&add_rt, &src, 1e-6, 1e-6, "add_roundtrip");

    // Exposure(+ev) then Exposure(-ev) == identity.
    let mut exp_rt = src.clone();
    Op::Exposure { ev: 2.5 }
        .apply_rgba_f32(w, h, &mut exp_rt)
        .unwrap();
    Op::Exposure { ev: -2.5 }
        .apply_rgba_f32(w, h, &mut exp_rt)
        .unwrap();
    assert_rgba_f32_close(&exp_rt, &src, 1e-6, 1e-6, "exposure_roundtrip");

    // Fma(mul, add) == Mul(mul) followed by Add(add).
    let mul_v = [1.5, 0.75, 2.0, 1.0];
    let add_v = [0.1, -0.05, 0.25, 0.0];
    let mut fma_buf = src.clone();
    Op::Fma {
        mul: mul_v,
        add: add_v,
    }
    .apply_rgba_f32(w, h, &mut fma_buf)
    .unwrap();
    let mut seq_buf = src.clone();
    Op::Mul { value: mul_v }
        .apply_rgba_f32(w, h, &mut seq_buf)
        .unwrap();
    Op::Add { value: add_v }
        .apply_rgba_f32(w, h, &mut seq_buf)
        .unwrap();
    assert_rgba_f32_close(&fma_buf, &seq_buf, 1e-6, 1e-6, "fma_vs_mul_add");
}

#[test]
fn point_ops_clamp_idempotence_linearity_and_threshold() {
    let (w, h) = (33, 19);
    let hdr = random_hdr_rgba_f32(w, h, 0xBADC_0FFE, -0.5, 2.0);
    let clamp = Op::Clamp {
        min: [0.1, 0.2, 0.0, 0.0],
        max: [0.8, 0.9, 1.0, 1.0],
    };
    let mut once = hdr.clone();
    clamp.apply_rgba_f32(w, h, &mut once).unwrap();
    let mut twice = once.clone();
    clamp.apply_rgba_f32(w, h, &mut twice).unwrap();
    assert_rgba_f32_exact(&twice, &once, "clamp_idempotence");

    // Linearity of ColorMatrix3x3: M(a*X + b*Y) == a*M(X) + b*M(Y) on RGB.
    let x_img = random_rgba_f32(w, h, 0x1111);
    let y_img = random_rgba_f32(w, h, 0x2222);
    let mat = [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.05, 0.15, 0.8]];
    let m_op = Op::ColorMatrix3x3 { matrix: mat };
    let a = 0.7f32;
    let b = 0.4f32;

    let mut lhs: Vec<[f32; 4]> = x_img
        .iter()
        .zip(y_img.iter())
        .map(|(x, y)| {
            [
                a * x[0] + b * y[0],
                a * x[1] + b * y[1],
                a * x[2] + b * y[2],
                x[3],
            ]
        })
        .collect();
    m_op.apply_rgba_f32(w, h, &mut lhs).unwrap();

    let mut mx = x_img.clone();
    let mut my = y_img.clone();
    m_op.apply_rgba_f32(w, h, &mut mx).unwrap();
    m_op.apply_rgba_f32(w, h, &mut my).unwrap();
    let rhs: Vec<[f32; 4]> = mx
        .iter()
        .zip(my.iter())
        .zip(x_img.iter())
        .map(|((x, y), orig)| {
            [
                a * x[0] + b * y[0],
                a * x[1] + b * y[1],
                a * x[2] + b * y[2],
                orig[3],
            ]
        })
        .collect();
    assert_rgba_f32_close(&lhs, &rhs, 1e-6, 1e-6, "matrix3x3_linearity");

    // Threshold preserve_alpha vs alpha-thresholding.
    let thresh_keep = Op::threshold_scalar(0.5);
    assert_eq!(
        thresh_keep.eval_pixel(0, 0, [0.5, 0.49, 0.9, 0.0]),
        [1.0, 0.0, 1.0, 0.0]
    );
    assert_eq!(
        thresh_keep.eval_pixel(0, 0, [0.1, 0.6, 0.5, 0.42]),
        [0.0, 1.0, 1.0, 0.42]
    );

    let thresh_all = Op::Threshold {
        threshold: [0.5; 4],
        low: [0.2; 4],
        high: [0.8; 4],
        preserve_alpha: false,
    };
    assert_eq!(
        thresh_all.eval_pixel(0, 0, [0.1, 0.6, 0.5, 0.4]),
        [0.2, 0.8, 0.8, 0.2]
    );

    // Lut1D monotonicity and piecewise-linear interpolation accuracy.
    let lut = Lut1D::new(vec![0.0, 0.2, 0.9, 1.0]).unwrap();
    let ramp = ramp_rgba_f32(17, 1, 0.75);
    let lut_op = Op::Lut1D {
        table: lut.table.clone(),
    };
    let mut lut_out = ramp.clone();
    lut_op.apply_rgba_f32(17, 1, &mut lut_out).unwrap();
    for pair in lut_out.windows(2) {
        assert!(pair[0][0] <= pair[1][0] + 1e-6);
        assert_eq!(pair[0][3], 0.75);
    }
    assert!((lut.eval(1.0 / 6.0) - 0.1).abs() < 1e-6);
    assert!((lut.eval(0.5) - 0.55).abs() < 1e-6);
}

#[test]
fn point_ops_odd_dims_tile_parity_and_constant_preservation() {
    let ops = [
        Op::Exposure { ev: 0.75 },
        Op::Levels {
            in_min: [0.1; 4],
            in_max: [0.9; 4],
            gamma: [1.2; 4],
            out_min: [0.05; 4],
            out_max: [0.95; 4],
        },
        Op::Gamma { gamma: [2.2; 4] },
        Op::Invert,
        Op::Lut1D {
            table: vec![0.1, 0.4, 0.85, 0.95],
        },
    ];

    for (w, h) in ODD_DIMS {
        let src = random_rgba_f32(w, h, u64::from(w) * 131 + u64::from(h));
        let const_src = constant_rgba_f32(w, h, [0.4, 0.5, 0.6, 0.7]);
        for op in &ops {
            // Constant preservation: every pixel of constant image yields identical output.
            let mut c_out = const_src.clone();
            op.apply_rgba_f32(w, h, &mut c_out).unwrap();
            for px in &c_out {
                assert_eq!(*px, c_out[0], "constant broke for {} at {w}x{h}", op.id());
            }

            // Dense apply_rgba_f32 vs strided apply_tile (stride = w + 5) vs eval_pixel.
            let mut dense = src.clone();
            op.apply_rgba_f32(w, h, &mut dense).unwrap();

            let stride = (w as usize) + 5;
            let sentinel = [-99.0f32; 4];
            let mut strided = vec![sentinel; (h as usize) * stride];
            for y in 0..h as usize {
                let s0 = y * (w as usize);
                let d0 = y * stride;
                strided[d0..d0 + (w as usize)].copy_from_slice(&src[s0..s0 + (w as usize)]);
            }
            op.apply_tile(11, 23, w, h, stride, &mut strided).unwrap();

            let mut extracted = Vec::with_capacity((w as usize) * (h as usize));
            for y in 0..h as usize {
                let d0 = y * stride;
                extracted.extend_from_slice(&strided[d0..d0 + (w as usize)]);
                for &pad in &strided[d0 + (w as usize)..d0 + stride] {
                    assert_eq!(pad, sentinel, "apply_tile wrote past tile_w");
                }
            }
            assert_rgba_f32_exact(
                &extracted,
                &dense,
                &format!("tile_parity_{}_{w}x{h}", op.id()),
            );
        }
    }

    // Degenerate 0x0 and overflow checks.
    assert!(Op::Invert.apply_rgba_f32(0, 0, &mut []).is_err());
    assert!(Op::Invert.apply_rgba_f32(2, 2, &mut [[0.0; 4]; 3]).is_err());
    assert!(
        Op::Invert
            .apply_tile(0, 0, 2, 2, usize::MAX, &mut [[0.0; 4]; 4])
            .is_err()
    );
}

#[test]
fn point_ops_nan_inf_subnormal_resilience() {
    let weird = vec![
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0],
        [f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 0.0, 1.0],
    ];

    // Lut1D must sanitize NaN, ±Inf, -0.0, and subnormals to finite table bounds.
    let lut = Op::Lut1D {
        table: vec![0.15, 0.55, 0.85],
    };
    let mut lut_buf = weird.clone();
    lut.apply_rgba_f32(2, 1, &mut lut_buf).unwrap();
    assert_all_finite(&lut_buf, "lut1d_weird");
    assert_eq!(lut_buf[0], [0.15, 0.85, 0.15, -0.0]);
    assert_eq!(lut_buf[1], [0.15, 0.15, 0.15, 1.0]);

    // Exposure & Levels must never panic on weird inputs and preserve/handle subnormals cleanly.
    let exp = Op::Exposure { ev: 1.0 };
    let mut exp_buf = weird.clone();
    exp.apply_rgba_f32(2, 1, &mut exp_buf).unwrap();
    assert!((exp_buf[1][0] - 2.0 * f32::MIN_POSITIVE).abs() < 1e-35);
    assert_eq!(exp_buf[1][3], 1.0);

    let levels = Op::Levels {
        in_min: [0.0; 4],
        in_max: [1.0; 4],
        gamma: [1.0; 4],
        out_min: [0.1; 4],
        out_max: [0.9; 4],
    };
    let mut lv_buf = weird;
    levels.apply_rgba_f32(2, 1, &mut lv_buf).unwrap();
    assert!((lv_buf[0][1] - 0.9).abs() < 1e-6); // +Inf -> out_max
    assert!((lv_buf[0][2] - 0.1).abs() < 1e-6); // -Inf -> out_min
    assert!((lv_buf[0][3] - 0.1).abs() < 1e-6); // -0.0 -> out_min
    assert!((lv_buf[1][0] - 0.1).abs() < 1e-6); // MIN_POSITIVE -> ~out_min

    // Boundary validation must reject non-finite parameters.
    assert!(Op::Exposure { ev: f32::NAN }.validate().is_err());
    assert!(Op::Exposure { ev: f32::INFINITY }.validate().is_err());
    assert!(
        Op::Levels {
            in_min: [0.5; 4],
            in_max: [0.5; 4],
            gamma: [1.0; 4],
            out_min: [0.0; 4],
            out_max: [1.0; 4],
        }
        .validate()
        .is_err()
    );
    assert!(
        Op::Lut1D {
            table: vec![0.0, f32::NAN]
        }
        .validate()
        .is_err()
    );
}
