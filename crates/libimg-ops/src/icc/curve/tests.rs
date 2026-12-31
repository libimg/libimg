use super::*;

#[test]
fn eval_u8_table_and_steep_fallback_encoding_cover_all_variants() {
    assert_eq!(eval_u8_table(&[], 0.37), 0.37);
    assert_eq!(eval_u8_table(&[255], 0.0), 1.0);
    assert!((eval_u8_table(&[0, 255], 0.5) - 0.5).abs() < 1e-6);
    assert_eq!(eval_u8_table(&[0, 255], -1.0), 0.0);
    assert_eq!(eval_u8_table(&[0, 255], 2.0), 1.0);

    // Non-exact-length slice takes the fallback branch in interp_f32_lut.
    let mut wide = vec![0.0f32; CURVE_LUT_LEN + 2];
    wide[CURVE_LUT_SEGMENTS] = 1.0;
    assert_eq!(interp_f32_lut(&wide, 1.0), 1.0);

    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(encode_steep_fallback(SteepFallback::None).0, 0);
        assert_eq!(encode_steep_fallback(SteepFallback::GammaInv(0.5)).0, 1);
        for (pc, want_kind) in [
            (ParametricCurve::Type0 { g: 2.0 }, 2),
            (
                ParametricCurve::Type1 {
                    g: 2.0,
                    a: 1.0,
                    b: 0.0,
                },
                3,
            ),
            (
                ParametricCurve::Type2 {
                    g: 2.0,
                    a: 1.0,
                    b: 0.0,
                    c: 0.1,
                },
                4,
            ),
            (
                ParametricCurve::Type3 {
                    g: 2.4,
                    a: 0.9,
                    b: 0.1,
                    c: 0.07,
                    d: 0.04,
                },
                5,
            ),
            (
                ParametricCurve::Type4 {
                    g: 2.4,
                    a: 0.9,
                    b: 0.1,
                    c: 0.07,
                    d: 0.04,
                    e: 0.0,
                    f: 0.0,
                },
                6,
            ),
        ] {
            let (k, p) = encode_steep_fallback(SteepFallback::ParametricInv(pc));
            assert_eq!(k, want_kind);
            assert!(p.iter().all(|v| v.is_finite()));
        }
        for (tc, want_kind) in [
            (CicpTransfer::Bt470M, 1),
            (CicpTransfer::Bt470Bg, 1),
            (CicpTransfer::Smpte2084Pq, 7),
            (CicpTransfer::Hlg, 8),
            (CicpTransfer::Smpte428, 9),
            (CicpTransfer::Log100, 10),
            (CicpTransfer::Log100Sqrt10, 11),
            (CicpTransfer::Linear, 1),
            (CicpTransfer::Srgb, 5),
            (CicpTransfer::Smpte240, 5),
            (CicpTransfer::Bt709, 5),
            (CicpTransfer::Bt2020_10, 5),
        ] {
            let (k, p) = encode_steep_fallback(SteepFallback::CicpFromLinear(tc));
            assert_eq!(k, want_kind);
            assert!(p.iter().all(|v| v.is_finite()));
        }
    }
}
