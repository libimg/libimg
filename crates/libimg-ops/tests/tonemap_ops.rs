#![forbid(unsafe_code)]

use libimg_core::ResourceBudget;
use libimg_ops::{
    LocalToneMapParams, Op, OpKind, PreparedToneMap, ToneMapCurve, ToneMapParams,
    apply_local_tone_map_rgba_f32, apply_tone_map_rgba_f32,
};

const ALL_CURVES: [ToneMapCurve; 4] = [
    ToneMapCurve::Reinhard,
    ToneMapCurve::Aces,
    ToneMapCurve::AgX,
    ToneMapCurve::Filmic,
];

fn luma709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[test]
fn curves_are_monotonic_bounded_neutral_and_preserve_alpha() {
    for curve in ALL_CURVES {
        assert_eq!(ToneMapCurve::from_id(curve.as_str()), Some(curve));
        assert_eq!(
            ToneMapCurve::from_id(&curve.as_str().to_ascii_uppercase()),
            None
        );
        let params = ToneMapParams {
            curve,
            exposure_ev: 0.0,
            white_point: 4.0,
            chroma_preserve: 0.65,
        };
        params.validate().unwrap();
        let prep = PreparedToneMap::new(params);
        let scalar = |x: f32| prep.eval_pixel([x, x, x, 1.0])[0];
        assert_eq!(scalar(0.0), 0.0, "{curve:?}");
        assert_eq!(scalar(-10.0), 0.0, "{curve:?}");
        assert_eq!(scalar(f32::NAN), 0.0, "{curve:?}");
        assert_eq!(scalar(f32::NEG_INFINITY), 0.0, "{curve:?}");
        let inf_v = scalar(f32::INFINITY);
        assert!(
            inf_v.is_finite() && (0.99..=1.0).contains(&inf_v),
            "{curve:?} {inf_v}"
        );
        let max_v = scalar(f32::MAX);
        assert!(max_v.is_finite() && (0.99..=1.0).contains(&max_v));
        assert_eq!(inf_v, max_v, "{curve:?}");

        if matches!(curve, ToneMapCurve::Reinhard | ToneMapCurve::Filmic) {
            assert!((scalar(4.0) - 1.0).abs() < 1e-6, "{curve:?} at white_point");
        }

        let mut prev = -1.0f32;
        for i in 0..=400 {
            let x = if i == 0 {
                0.0
            } else {
                2.0f32.powf(-14.0 + (i as f32) * (22.0 / 400.0))
            };
            let y = scalar(x);
            assert!(
                y.is_finite() && (0.0..=1.0).contains(&y),
                "{curve:?} x={x} y={y}"
            );
            assert!(y >= prev, "{curve:?} non-monotonic at x={x}: {y} < {prev}");
            prev = y;

            let out = prep.eval_pixel([x, x, x, 0.375]);
            assert_eq!(out[0].to_bits(), out[1].to_bits(), "{curve:?} x={x}");
            assert_eq!(out[1].to_bits(), out[2].to_bits(), "{curve:?} x={x}");
            assert_eq!(out[3].to_bits(), 0.375f32.to_bits());
        }

        // Strict increase across midtones.
        assert!(scalar(0.05) < scalar(0.18));
        assert!(scalar(0.18) < scalar(1.0));
        assert!(scalar(1.0) < scalar(3.5));

        // Non-finite / negative RGB lanes never emit NaN/Inf.
        for bad in [
            [f32::NAN, 1.0, -2.0, 0.5],
            [f32::INFINITY, 0.2, 0.0, 1.0],
            [f32::NEG_INFINITY, f32::MAX, f32::NAN, 0.0],
        ] {
            let out = prep.eval_pixel(bad);
            for &c in &out[..3] {
                assert!(
                    c.is_finite() && (0.0..=1.0).contains(&c),
                    "{curve:?} {out:?}"
                );
            }
            assert_eq!(out[3].to_bits(), bad[3].to_bits());
        }
    }
    assert_eq!(ToneMapCurve::from_id("unknown"), None);
}

#[test]
fn chroma_preserve_locks_luminance_and_hue_angle_on_bright_highlights() {
    let samples = [
        [3.2f32, 0.8, 0.1], // bright saturated orange
        [0.15, 2.4, 3.0],   // bright cyan
        [2.5, 0.25, 1.8],   // bright magenta
        [0.4, 1.9, 0.2],    // bright green
    ];
    for curve in ALL_CURVES {
        let prep = PreparedToneMap::new(ToneMapParams {
            curve,
            exposure_ev: 0.0,
            white_point: 8.0,
            chroma_preserve: 1.0,
        });
        for rgb in samples {
            let y_in = luma709(rgb);
            let target_y = prep.eval_pixel([y_in, y_in, y_in, 1.0])[0];
            let p = prep.eval_pixel([rgb[0], rgb[1], rgb[2], 1.0]);
            let out = [p[0], p[1], p[2]];
            let y_out = luma709(out);
            assert!(
                (y_out - target_y).abs() < 1e-5,
                "{curve:?} {rgb:?}: y_out={y_out} target={target_y}"
            );
            let hue_in = (rgb[2] - y_in).atan2(rgb[0] - y_in);
            let hue_out = (out[2] - y_out).atan2(out[0] - y_out);
            let mut dh = (hue_out - hue_in).abs();
            if dh > core::f32::consts::PI {
                dh = core::f32::consts::TAU - dh;
            }
            assert!(
                dh < 1e-4,
                "{curve:?} {rgb:?}: hue shifted by {dh} rad (out={out:?})"
            );
        }
    }
}

#[test]
fn local_tone_map_noop_lifts_shadows_compresses_highlights_and_avoids_halos() {
    let budget = ResourceBudget::default();
    let w = 64u32;
    let h = 16u32;
    // Sharp 100:1 luminance step edge at x = 32 (dark 0.04 on left, bright 4.0 on right).
    let mut step = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = if x < 32 { 0.04 } else { 4.0 };
            step.push([v, v * 0.9, v * 0.8, 0.75]);
        }
    }

    // No-op local adjustments match global tone map bit-for-bit.
    let global_params = ToneMapParams {
        curve: ToneMapCurve::AgX,
        exposure_ev: 0.0,
        white_point: 4.0,
        chroma_preserve: 0.8,
    };
    let mut g_buf = step.clone();
    apply_tone_map_rgba_f32(w, h, &mut g_buf, global_params).unwrap();
    let mut noop_buf = step.clone();
    let noop_params = LocalToneMapParams {
        global: global_params,
        ..LocalToneMapParams::default()
    };
    assert!(noop_params.is_local_noop());
    apply_local_tone_map_rgba_f32(w, h, &mut noop_buf, noop_params, &budget).unwrap();
    for (a, b) in g_buf.iter().zip(&noop_buf) {
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }

    // Active shadow lift + highlight roll-off across the 100:1 step.
    let local_params = LocalToneMapParams {
        global: global_params,
        shadows: 0.8,
        highlights: -0.7,
        detail: 1.0,
        radius: 8,
        edge_eps: 0.02,
    };
    let mut l_buf = step.clone();
    apply_local_tone_map_rgba_f32(w, h, &mut l_buf, local_params, &budget).unwrap();
    let row = 8 * w as usize;
    let dark_far = luma709([l_buf[row + 4][0], l_buf[row + 4][1], l_buf[row + 4][2]]);
    let dark_edge = luma709([l_buf[row + 31][0], l_buf[row + 31][1], l_buf[row + 31][2]]);
    let dark_global = luma709([g_buf[row + 4][0], g_buf[row + 4][1], g_buf[row + 4][2]]);
    let bright_far = luma709([l_buf[row + 60][0], l_buf[row + 60][1], l_buf[row + 60][2]]);
    let bright_edge = luma709([l_buf[row + 32][0], l_buf[row + 32][1], l_buf[row + 32][2]]);
    let bright_global = luma709([g_buf[row + 60][0], g_buf[row + 60][1], g_buf[row + 60][2]]);

    assert!(dark_far > dark_global * 1.8, "{dark_far} vs {dark_global}");
    assert!(
        bright_far < bright_global - 0.05,
        "{bright_far} vs {bright_global}"
    );
    // Halo-free: dark pixel right beside the 100:1 step stays close to dark_far (no dark halo),
    // and bright pixel stays close to bright_far (no bright overshoot / gradient reversal).
    assert!(
        (dark_edge - dark_far).abs() < 0.015,
        "dark halo: edge={dark_edge} far={dark_far}"
    );
    assert!(
        (bright_edge - bright_far).abs() < 0.015,
        "bright halo: edge={bright_edge} far={bright_far}"
    );
    assert!(dark_edge < bright_edge);
    assert_eq!(l_buf[row + 31][3].to_bits(), 0.75f32.to_bits());

    // Detail > 1.0 boosts low-amplitude fine texture.
    let mut tex = Vec::with_capacity((w * h) as usize);
    for _y in 0..h {
        for x in 0..w {
            let v = if x % 2 == 0 { 0.16 } else { 0.20 };
            tex.push([v, v, v, 1.0]);
        }
    }
    let mut tex_base = tex.clone();
    apply_tone_map_rgba_f32(w, h, &mut tex_base, global_params).unwrap();
    let mut tex_boost = tex;
    apply_local_tone_map_rgba_f32(
        w,
        h,
        &mut tex_boost,
        LocalToneMapParams {
            global: global_params,
            detail: 1.8,
            radius: 4,
            edge_eps: 0.05,
            ..LocalToneMapParams::default()
        },
        &budget,
    )
    .unwrap();
    let d_base = (tex_base[row + 33][0] - tex_base[row + 32][0]).abs();
    let d_boost = (tex_boost[row + 33][0] - tex_boost[row + 32][0]).abs();
    assert!(d_boost > d_base * 1.3, "{d_boost} vs {d_base}");
}

#[test]
fn tone_map_rejects_invalid_params_and_tight_budget() {
    for bad in [
        ToneMapParams {
            exposure_ev: f32::NAN,
            ..ToneMapParams::default()
        },
        ToneMapParams {
            exposure_ev: 200.0,
            ..ToneMapParams::default()
        },
        ToneMapParams {
            white_point: 0.0,
            ..ToneMapParams::default()
        },
        ToneMapParams {
            white_point: f32::INFINITY,
            ..ToneMapParams::default()
        },
        ToneMapParams {
            chroma_preserve: -0.01,
            ..ToneMapParams::default()
        },
        ToneMapParams {
            chroma_preserve: 1.01,
            ..ToneMapParams::default()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
        assert!(apply_tone_map_rgba_f32(1, 1, &mut [[0.5; 4]], bad).is_err());
    }

    for bad in [
        LocalToneMapParams {
            shadows: -1.1,
            ..LocalToneMapParams::default()
        },
        LocalToneMapParams {
            highlights: 1.1,
            ..LocalToneMapParams::default()
        },
        LocalToneMapParams {
            detail: 2.1,
            ..LocalToneMapParams::default()
        },
        LocalToneMapParams {
            radius: 0,
            ..LocalToneMapParams::default()
        },
        LocalToneMapParams {
            radius: 65,
            ..LocalToneMapParams::default()
        },
        LocalToneMapParams {
            edge_eps: 0.0,
            ..LocalToneMapParams::default()
        },
        LocalToneMapParams {
            edge_eps: f32::NAN,
            ..LocalToneMapParams::default()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }

    let mut px = vec![[0.2, 0.2, 0.2, 1.0]; 64];
    let active = LocalToneMapParams {
        shadows: 0.5,
        ..LocalToneMapParams::default()
    };
    let tight = ResourceBudget {
        max_live_bytes: 128,
        ..ResourceBudget::default()
    };
    assert!(apply_local_tone_map_rgba_f32(8, 8, &mut px, active, &tight).is_err());
    assert!(
        apply_local_tone_map_rgba_f32(8, 7, &mut px, active, &ResourceBudget::default()).is_err()
    );

    let op = Op::ToneMap {
        curve: ToneMapCurve::Aces,
        exposure_ev: 0.0,
        white_point: 4.0,
        chroma_preserve: 0.5,
    };
    assert_eq!(op.id(), "tone_map");
    assert_eq!(op.kind(), OpKind::Color);
    assert_eq!(op.halo_radius(), (0, 0));
    assert!(op.validate().is_ok());

    // Unvalidated NaN chroma_preserve in PreparedToneMap::new sanitizes to 0.0 (never NaN output).
    let prep_nan = PreparedToneMap::new(ToneMapParams {
        curve: ToneMapCurve::AgX,
        exposure_ev: 0.0,
        white_point: 4.0,
        chroma_preserve: f32::NAN,
    });
    assert_eq!(prep_nan.chroma_preserve(), 0.0);
    assert_eq!(prep_nan.curve(), ToneMapCurve::AgX);
    assert_eq!(prep_nan.exposure_gain(), 1.0);
    assert!(prep_nan.inv_white_sq().is_finite());
    assert!(prep_nan.filmic_white_scale().is_finite());
    let out = prep_nan.eval_pixel([1.5, 0.3, 0.1, 0.75]);
    assert!(out.iter().all(|v| v.is_finite()), "got {out:?}");
    assert_eq!(out[3], 0.75);
}
