use super::*;

fn assert_steps_eq(actual: &[Step], expected: &[Step], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} len");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            (a.a, a.b, a.angle, a.is_rot, a.flip),
            (b.a, b.b, b.angle, b.is_rot, b.flip),
            "{label}[{i}]"
        );
    }
}

#[test]
fn runtime_step_builders_match_const_tables_and_transforms_roundtrip() {
    assert_steps_eq(&build_idct_steps::<4>(2), &IDCT4_STEPS, "idct4");
    assert_steps_eq(&build_idct_steps::<13>(3), &IDCT8_STEPS, "idct8");
    assert_steps_eq(&build_idct_steps::<37>(4), &IDCT16_STEPS, "idct16");
    assert_steps_eq(&build_idct_steps::<97>(5), &IDCT32_STEPS, "idct32");
    assert_steps_eq(&build_iadst8_steps(), &IADST8_STEPS, "iadst8");
    assert_steps_eq(&build_iadst16_steps(), &IADST16_STEPS, "iadst16");

    // Verify Idtx across 4x4, 8x8, 16x16, 32x32 and DCT/ADST across 4..=16.
    for (tx_sz, types) in [
        (
            TxSize::Tx4x4,
            &[
                TxType::DctDct,
                TxType::AdstDct,
                TxType::DctAdst,
                TxType::AdstAdst,
                TxType::Idtx,
            ][..],
        ),
        (
            TxSize::Tx8x8,
            &[TxType::DctDct, TxType::AdstAdst, TxType::Idtx][..],
        ),
        (
            TxSize::Tx16x16,
            &[TxType::DctDct, TxType::AdstAdst, TxType::Idtx][..],
        ),
        (TxSize::Tx32x32, &[TxType::DctDct, TxType::Idtx][..]),
    ] {
        let n = tx_sz.size();
        let count = n * n;
        let src: Vec<i32> = (0..count).map(|i| ((i * 17) % 127) as i32 - 63).collect();
        for &tt in types {
            let mut coeff = vec![0i32; count];
            let mut rec = vec![0i32; count];
            fwd_tx_2d(&src, &mut coeff, tx_sz, tt, 8);
            assert!(inv_tx_2d_checked(&coeff, &mut rec, tx_sz, tt, 8));
            let max_err = src
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .max()
                .unwrap();
            assert!(max_err <= 2, "{tx_sz:?} {tt:?} max_err={max_err}");
        }
    }

    // Exercise §7.13.2 overflow-detection + zero-rounding/halving fallback on
    // both scalar and SIMD paths with extreme synthetic residuals and tiny qstep.
    #[cfg(not(target_arch = "wasm32"))]
    for use_simd in [false, true] {
        for tt in [TxType::DctDct, TxType::AdstAdst] {
            let mut res: Vec<i32> = (0..16)
                .map(|i| if i % 2 == 0 { 200_000 } else { -200_000 })
                .collect();
            let mut quant = vec![0i32; 16];
            let mut scratch = vec![0i32; 16];
            let mut dq = vec![0i32; 16];
            let eob = transform_quant_reconstruct_fast(
                &mut res,
                &mut quant,
                &mut scratch,
                &mut dq,
                TxBlockCfg {
                    tx_sz: TxSize::Tx4x4,
                    tx_type: tt,
                    qp: QuantParams {
                        dc_q: 4,
                        ac_q: 4,
                        bit_depth: 8,
                    },
                    use_simd,
                },
            );
            assert!(eob <= 16);
        }
    }
}
