use libimg_core::SampleType;
use libimg_ops::{Op, OpKind};
use libimg_testkit::generators::{
    ODD_DIMS, constant_rgba_f32, ramp_rgba_f32, random_premul_rgba_f32, random_rgba_f32,
};
use libimg_testkit::oracles::{assert_all_finite, assert_rgba_f32_close, assert_rgba_f32_exact};

#[test]
fn color_ops_srgb_linear_roundtrip_and_toe_linearity() {
    assert_eq!(Op::SrgbToLinear.kind(), OpKind::Color);
    assert_eq!(Op::LinearToSrgb.kind(), OpKind::Color);

    let (w, h) = (64, 4);
    let ramp = ramp_rgba_f32(w, h, 0.73);
    let mut roundtrip = ramp.clone();
    Op::SrgbToLinear
        .apply_rgba_f32(w, h, &mut roundtrip)
        .unwrap();
    Op::LinearToSrgb
        .apply_rgba_f32(w, h, &mut roundtrip)
        .unwrap();
    assert_rgba_f32_close(&roundtrip, &ramp, 1e-5, 1e-6, "srgb_linear_roundtrip");

    // Toe segment (<= 0.04045) is exact x / 12.92; alpha preserved.
    let toe = Op::SrgbToLinear.eval_pixel(0, 0, [0.02, 0.04045, 0.0, 0.35]);
    assert!((toe[0] - 0.02 / 12.92).abs() < 1e-7);
    assert!((toe[1] - 0.04045 / 12.92).abs() < 1e-7);
    assert_eq!(toe[2], 0.0);
    assert_eq!(toe[3], 0.35);

    // Non-finite and negative channels clamp cleanly to 0.0 while preserving alpha.
    let weird = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.42];
    assert_eq!(
        Op::SrgbToLinear.eval_pixel(0, 0, weird),
        [0.0, 0.0, 0.0, 0.42]
    );
    assert_eq!(
        Op::LinearToSrgb.eval_pixel(0, 0, [-0.0, -1.0, f32::NAN, 0.91]),
        [0.0, 0.0, 0.0, 0.91]
    );
}

#[test]
fn color_ops_rgb_to_luma_rec709_and_premul_unpremul() {
    // Rec.709 weights: 0.2126 R + 0.7152 G + 0.0722 B (distinct from Rec.601 image::grayscale).
    assert_eq!(
        Op::RgbToLuma.eval_pixel(0, 0, [1.0, 0.0, 0.0, 0.5]),
        [0.2126, 0.2126, 0.2126, 0.5]
    );
    assert_eq!(
        Op::RgbToLuma.eval_pixel(0, 0, [0.0, 1.0, 0.0, 0.5]),
        [0.7152, 0.7152, 0.7152, 0.5]
    );
    assert_eq!(
        Op::RgbToLuma.eval_pixel(0, 0, [0.0, 0.0, 1.0, 0.5]),
        [0.0722, 0.0722, 0.0722, 0.5]
    );

    // Constant gray [g, g, g, a] is preserved exactly within float rounding.
    let gray = constant_rgba_f32(13, 7, [0.45, 0.45, 0.45, 0.8]);
    let mut luma = gray.clone();
    Op::RgbToLuma.apply_rgba_f32(13, 7, &mut luma).unwrap();
    assert_rgba_f32_close(&luma, &gray, 1e-6, 1e-6, "luma_gray_preservation");

    // Premul <-> Unpremul roundtrip on strictly positive alpha.
    let straight: Vec<[f32; 4]> = random_rgba_f32(31, 17, 0xCA11_AB1E)
        .into_iter()
        .map(|px| [px[0], px[1], px[2], 0.1 + 0.9 * px[3]])
        .collect();
    let mut roundtrip = straight.clone();
    Op::Premul.apply_rgba_f32(31, 17, &mut roundtrip).unwrap();
    Op::Unpremul.apply_rgba_f32(31, 17, &mut roundtrip).unwrap();
    assert_rgba_f32_close(&roundtrip, &straight, 1e-5, 1e-6, "premul_unpremul_rt");

    // Unpremul resilience on zero, -0.0, subnormal, NaN, ±Inf alpha.
    let edge_alphas = [
        [0.5, 0.5, 0.5, 0.0],
        [0.5, 0.5, 0.5, -0.0],
        [0.5, 0.5, 0.5, f32::MIN_POSITIVE],
        [0.5, 0.5, 0.5, 1e-8],
        [0.5, 0.5, 0.5, f32::NAN],
        [0.5, 0.5, 0.5, f32::INFINITY],
        [0.5, 0.5, 0.5, f32::NEG_INFINITY],
    ];
    for px in edge_alphas {
        let out = Op::Unpremul.eval_pixel(0, 0, px);
        assert_all_finite(&[out], "unpremul_edge_alpha");
        assert_eq!(&out[..3], &[0.0, 0.0, 0.0]);
    }

    // Premultiplied pixels under Premul + Unpremul stay bounded.
    let premul = random_premul_rgba_f32(19, 11, 0x5555);
    let mut unpre = premul.clone();
    Op::Unpremul.apply_rgba_f32(19, 11, &mut unpre).unwrap();
    assert_all_finite(&unpre, "unpremul_random_premul");
}

#[test]
fn color_ops_swizzle_depth_convert_and_dither() {
    // Swizzle involution: BGRA -> RGBA -> BGRA == identity.
    let (w, h) = (29, 19);
    let src = random_rgba_f32(w, h, 0xFACE_B00C);
    let bgra = Op::Swizzle {
        order: [2, 1, 0, 3],
    };
    let mut swiz = src.clone();
    bgra.apply_rgba_f32(w, h, &mut swiz).unwrap();
    bgra.apply_rgba_f32(w, h, &mut swiz).unwrap();
    assert_rgba_f32_exact(&swiz, &src, "swizzle_involution");
    assert!(
        Op::Swizzle {
            order: [0, 1, 2, 4]
        }
        .validate()
        .is_err()
    );

    // DepthConvert idempotence & boundary clamping.
    let q_u8 = Op::DepthConvert {
        from: SampleType::F32,
        to: SampleType::U8,
    };
    let mut d1 = src.clone();
    q_u8.apply_rgba_f32(w, h, &mut d1).unwrap();
    let mut d2 = d1.clone();
    q_u8.apply_rgba_f32(w, h, &mut d2).unwrap();
    assert_rgba_f32_exact(&d2, &d1, "depth_convert_u8_idempotent");
    for px in &d1 {
        for &c in px {
            let step = (c * 255.0).round();
            assert!((c - step / 255.0).abs() < 1e-6);
        }
    }

    let noop = Op::DepthConvert {
        from: SampleType::U8,
        to: SampleType::U8,
    };
    let mut same = src.clone();
    noop.apply_rgba_f32(w, h, &mut same).unwrap();
    assert_rgba_f32_exact(&same, &src, "depth_convert_same_noop");

    // Dither determinism, boundedness, and mean preservation on constant image.
    let dither = Op::Dither {
        levels: 16,
        seed: 0xDEAD_BEEF,
    };
    let mut a = src.clone();
    let mut b = src.clone();
    dither.apply_rgba_f32(w, h, &mut a).unwrap();
    dither.apply_rgba_f32(w, h, &mut b).unwrap();
    assert_rgba_f32_exact(&a, &b, "dither_deterministic");

    // Constant mid-gray [0.5; 4] with 2-level dither should have balanced 0.0 / 1.0 outputs.
    let gray = constant_rgba_f32(64, 64, [0.5; 4]);
    let mut d2_buf = gray;
    Op::Dither {
        levels: 2,
        seed: 77,
    }
    .apply_rgba_f32(64, 64, &mut d2_buf)
    .unwrap();
    let mean_r: f64 = d2_buf.iter().map(|p| f64::from(p[0])).sum::<f64>() / (d2_buf.len() as f64);
    assert!(
        (mean_r - 0.5).abs() < 0.05,
        "2-level dither mean drifted from 0.5: {mean_r}"
    );
    assert!(Op::Dither { levels: 1, seed: 0 }.validate().is_err());

    // Dither resilience on -0.0, f32::MIN_POSITIVE, ±Inf, NaN (no panic).
    let edge = [
        [-0.0, f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY],
        [f32::NAN, 0.25, 0.75, 1.0],
    ];
    let mut edge_out = edge;
    dither.apply_rgba_f32(2, 1, &mut edge_out).unwrap();
    assert_all_finite(&edge_out[..1], "dither_inf_negzero_subnormal");
    assert_eq!(edge_out[0][0], 0.0);
    assert_eq!(edge_out[0][2], 1.0);
    assert_eq!(edge_out[0][3], 0.0);
}

#[test]
fn color_ops_odd_dims_tile_parity() {
    let ops = [
        Op::SrgbToLinear,
        Op::LinearToSrgb,
        Op::RgbToLuma,
        Op::Premul,
        Op::Unpremul,
        Op::Swizzle {
            order: [3, 2, 1, 0],
        },
        Op::Dither {
            levels: 32,
            seed: 99,
        },
    ];

    for (w, h) in ODD_DIMS {
        let src = random_rgba_f32(w, h, u64::from(w) * 977 + u64::from(h));
        for op in &ops {
            let mut dense = src.clone();
            op.apply_rgba_f32(w, h, &mut dense).unwrap();

            let stride = (w as usize) + 3;
            let mut strided = vec![[-1.0f32; 4]; (h as usize) * stride];
            for y in 0..h as usize {
                let s0 = y * (w as usize);
                let d0 = y * stride;
                strided[d0..d0 + (w as usize)].copy_from_slice(&src[s0..s0 + (w as usize)]);
            }
            op.apply_tile(0, 0, w, h, stride, &mut strided).unwrap();

            let mut extracted = Vec::with_capacity((w as usize) * (h as usize));
            for y in 0..h as usize {
                let d0 = y * stride;
                extracted.extend_from_slice(&strided[d0..d0 + (w as usize)]);
            }
            assert_rgba_f32_exact(
                &extracted,
                &dense,
                &format!("color_tile_{}_{w}x{h}", op.id()),
            );
        }
    }
}
