use libimg_ops::{Op, OpKind, PorterDuff};
use libimg_testkit::generators::{
    ODD_DIMS, SplitMix64, constant_rgba_f32, random_premul_rgba_f32, random_rgba_f32,
};
use libimg_testkit::oracles::{assert_all_finite, assert_rgba_f32_close, assert_rgba_f32_exact};

#[test]
fn porter_duff_algebraic_identities_across_all_modes() {
    let modes = [
        PorterDuff::Over,
        PorterDuff::In,
        PorterDuff::Out,
        PorterDuff::Screen,
        PorterDuff::Multiply,
    ];
    for m in modes {
        assert_eq!(m.kind(), OpKind::Compose);
        assert_eq!(m.halo_radius(), (0, 0));
    }

    let (w, h) = (31, 23);
    let a = random_premul_rgba_f32(w, h, 0x1010_0001);
    let b = random_premul_rgba_f32(w, h, 0x1010_0002);
    let c = random_premul_rgba_f32(w, h, 0x1010_0003);
    let transparent = constant_rgba_f32(w, h, [0.0; 4]);
    let opaque_src = random_rgba_f32(w, h, 0x1010_0004)
        .into_iter()
        .map(|p| [p[0], p[1], p[2], 1.0])
        .collect::<Vec<_>>();

    // Over identities:
    // 1) transparent Over dst == dst; src Over transparent == src; opaque Over dst == opaque.
    let mut dst = b.clone();
    PorterDuff::Over
        .apply_rgba_f32(w, h, &transparent, &mut dst, None)
        .unwrap();
    assert_rgba_f32_exact(&dst, &b, "over_transparent_src");

    let mut dst_t = transparent.clone();
    PorterDuff::Over
        .apply_rgba_f32(w, h, &a, &mut dst_t, None)
        .unwrap();
    assert_rgba_f32_exact(&dst_t, &a, "over_transparent_dst");

    let mut dst_op = b.clone();
    PorterDuff::Over
        .apply_rgba_f32(w, h, &opaque_src, &mut dst_op, None)
        .unwrap();
    assert_rgba_f32_exact(&dst_op, &opaque_src, "over_opaque_src");

    // 2) Associativity of Over: (A over B) over C == A over (B over C).
    let mut ab = b.clone();
    PorterDuff::Over
        .apply_rgba_f32(w, h, &a, &mut ab, None)
        .unwrap();
    let mut ab_c = c.clone();
    PorterDuff::Over
        .apply_rgba_f32(w, h, &ab, &mut ab_c, None)
        .unwrap();

    let mut bc = c.clone();
    PorterDuff::Over
        .apply_rgba_f32(w, h, &b, &mut bc, None)
        .unwrap();
    let mut a_bc = bc;
    PorterDuff::Over
        .apply_rgba_f32(w, h, &a, &mut a_bc, None)
        .unwrap();
    assert_rgba_f32_close(&ab_c, &a_bc, 1e-6, 1e-6, "over_associativity");

    // In identities: src In transparent == 0; src In opaque == src.
    let mut in_t = transparent.clone();
    PorterDuff::In
        .apply_rgba_f32(w, h, &a, &mut in_t, None)
        .unwrap();
    assert_rgba_f32_exact(&in_t, &transparent, "in_transparent_dst");

    let mut in_op = opaque_src.clone();
    PorterDuff::In
        .apply_rgba_f32(w, h, &a, &mut in_op, None)
        .unwrap();
    assert_rgba_f32_exact(&in_op, &a, "in_opaque_dst");

    // Out identities: src Out transparent == src; src Out opaque == 0.
    let mut out_t = transparent.clone();
    PorterDuff::Out
        .apply_rgba_f32(w, h, &a, &mut out_t, None)
        .unwrap();
    assert_rgba_f32_exact(&out_t, &a, "out_transparent_dst");

    let mut out_op = opaque_src.clone();
    PorterDuff::Out
        .apply_rgba_f32(w, h, &a, &mut out_op, None)
        .unwrap();
    assert_rgba_f32_exact(&out_op, &transparent, "out_opaque_dst");

    // Screen & Multiply commutativity.
    let mut s_ab = b.clone();
    PorterDuff::Screen
        .apply_rgba_f32(w, h, &a, &mut s_ab, None)
        .unwrap();
    let mut s_ba = a.clone();
    PorterDuff::Screen
        .apply_rgba_f32(w, h, &b, &mut s_ba, None)
        .unwrap();
    assert_rgba_f32_close(&s_ab, &s_ba, 1e-6, 1e-6, "screen_commutative");

    let mut m_ab = b.clone();
    PorterDuff::Multiply
        .apply_rgba_f32(w, h, &a, &mut m_ab, None)
        .unwrap();
    let mut m_ba = a.clone();
    PorterDuff::Multiply
        .apply_rgba_f32(w, h, &b, &mut m_ba, None)
        .unwrap();
    assert_rgba_f32_close(&m_ab, &m_ba, 1e-6, 1e-6, "multiply_commutative");
}

#[test]
fn mask_lerp_and_masked_porter_duff_odd_dims_tile_parity() {
    let target = [0.2, 0.4, 0.8, 1.0];
    assert_eq!(
        Op::MaskLerp {
            target,
            amount: 0.0
        }
        .eval_pixel(0, 0, [0.9, 0.1, 0.3, 0.5]),
        [0.9, 0.1, 0.3, 0.5]
    );
    assert_eq!(
        Op::MaskLerp {
            target,
            amount: 1.0
        }
        .eval_pixel(0, 0, [0.9, 0.1, 0.3, 0.5]),
        target
    );
    assert!(
        Op::MaskLerp {
            target,
            amount: f32::NAN
        }
        .validate()
        .is_err()
    );

    // Coverage gating on weird values (-0.0, NaN, ±Inf, >1.0, MIN_POSITIVE):
    // Non-finite coverage (NaN, ±Inf) and <= 0.0 leave dst unchanged; finite >= 1.0 gives full.
    let src_px = [0.5, 0.1, 0.2, 0.8];
    let dst_px = [0.1, 0.4, 0.3, 0.6];
    assert_eq!(
        PorterDuff::Over.compose_pixel_masked(src_px, dst_px, -0.0),
        dst_px
    );
    assert_eq!(
        PorterDuff::Over.compose_pixel_masked(src_px, dst_px, f32::NAN),
        dst_px
    );
    assert_eq!(
        PorterDuff::Over.compose_pixel_masked(src_px, dst_px, f32::NEG_INFINITY),
        dst_px
    );
    assert_eq!(
        PorterDuff::Over.compose_pixel_masked(src_px, dst_px, f32::INFINITY),
        dst_px
    );
    assert_eq!(
        PorterDuff::Over.compose_pixel_masked(src_px, dst_px, 2.0),
        PorterDuff::Over.compose_pixel(src_px, dst_px)
    );
    let tiny = PorterDuff::Over.compose_pixel_masked(src_px, dst_px, f32::MIN_POSITIVE);
    assert_all_finite(&[tiny], "compose_min_positive_cov");

    for (w, h) in ODD_DIMS {
        let src = random_premul_rgba_f32(w, h, u64::from(w) * 71 + u64::from(h));
        let dst_init = random_premul_rgba_f32(w, h, u64::from(w) * 97 + u64::from(h));
        let mut rng = SplitMix64::new(u64::from(w) * 199 + u64::from(h));
        let cov: Vec<f32> = (0..(w as usize) * (h as usize))
            .map(|_| rng.next_f32())
            .collect();

        for mode in [PorterDuff::Over, PorterDuff::Screen, PorterDuff::Multiply] {
            let mut dense = dst_init.clone();
            mode.apply_rgba_f32(w, h, &src, &mut dense, Some(&cov))
                .unwrap();

            let s_stride = (w as usize) + 3;
            let d_stride = (w as usize) + 5;
            let c_stride = (w as usize) + 2;
            let mut s_tile = vec![[0.0f32; 4]; (h as usize) * s_stride];
            let mut d_tile = vec![[-7.0f32; 4]; (h as usize) * d_stride];
            let mut c_tile = vec![0.0f32; (h as usize) * c_stride];
            for y in 0..h as usize {
                let wu = w as usize;
                s_tile[y * s_stride..y * s_stride + wu].copy_from_slice(&src[y * wu..(y + 1) * wu]);
                d_tile[y * d_stride..y * d_stride + wu]
                    .copy_from_slice(&dst_init[y * wu..(y + 1) * wu]);
                c_tile[y * c_stride..y * c_stride + wu].copy_from_slice(&cov[y * wu..(y + 1) * wu]);
            }
            mode.apply_tile(
                w,
                h,
                (&s_tile, s_stride),
                (&mut d_tile, d_stride),
                Some((&c_tile, c_stride)),
            )
            .unwrap();

            let mut extracted = Vec::with_capacity((w as usize) * (h as usize));
            for y in 0..h as usize {
                let wu = w as usize;
                extracted.extend_from_slice(&d_tile[y * d_stride..y * d_stride + wu]);
                for &pad in &d_tile[y * d_stride + wu..(y + 1) * d_stride] {
                    assert_eq!(pad, [-7.0f32; 4]);
                }
            }
            assert_rgba_f32_exact(
                &extracted,
                &dense,
                &format!("compose_tile_{}_{w}x{h}", mode.id()),
            );
        }
    }

    // Degenerate 0x0 and stride overflow checks.
    assert!(
        PorterDuff::Over
            .apply_rgba_f32(0, 0, &[], &mut [], None)
            .is_err()
    );
    assert!(
        PorterDuff::Over
            .apply_tile(
                2,
                2,
                (&[[0.0; 4]; 4], usize::MAX),
                (&mut [[0.0; 4]; 4], 2),
                None
            )
            .is_err()
    );
}
