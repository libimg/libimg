//! Standalone `wasm32-unknown-unknown` parity and benchmark harness for
//! `libimg-bench sota --categories wasm_simd128` (compiled as a
//! `#![forbid(unsafe_code)]` Rust 2024 `rlib` directly against the
//! zero-dependency `libimg-simd` crate, both without and with
//! `-C target-feature=+simd128`).
#![forbid(unsafe_code)]

use core::hint::black_box;
use libimg_simd::{Av1QuantParams, Av1RgbToYuvParams, SimdIsa, scalar};
use std::sync::{Mutex, OnceLock};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 16) as u32
    }
    fn next_u16(&mut self) -> u16 {
        self.next_u32() as u16
    }
    fn next_u8(&mut self) -> u8 {
        self.next_u32() as u8
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() & 0x00FF_FFFF) as f32) / 16_777_216.0
    }
}

fn eq_f32_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn pack(cases: u32, mismatches: u32) -> u64 {
    (u64::from(cases) << 32) | u64::from(mismatches)
}

fn bt709(channels: u8, weight_alpha: bool) -> Av1RgbToYuvParams {
    Av1RgbToYuvParams {
        kr: 0.2126,
        kg: 0.7152,
        kb: 0.0722,
        cb_denom: 1.8556,
        cr_denom: 1.5748,
        c_mid: 128.0,
        channels,
        weight_alpha,
    }
}

#[inline(never)]
pub extern "C" fn libimg_v8_is_simd128() -> u32 {
    u32::from(matches!(libimg_simd::active_isa(), SimdIsa::WasmSimd128))
}

const LENS: &[usize] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 31, 32, 33, 64, 127, 257,
];

#[inline(never)]
pub extern "C" fn libimg_v8_verify(id: u32) -> u64 {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ u64::from(id).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut cases = 0u32;
    let mut bad = 0u32;
    let mut check = |ok: bool| {
        cases += 1;
        if !ok {
            bad += 1;
        }
    };
    match id {
        // 0: bayer_amaze_hv_row_f32
        0 => {
            let rows_buf: Vec<Vec<f32>> = (0..7)
                .map(|_| (0..300).map(|_| rng.next_f32() * 2.5).collect())
                .collect();
            for &n in LENS {
                let r: [&[f32]; 7] = core::array::from_fn(|k| &rows_buf[k][..n + 7]);
                for fc in [false, true] {
                    let (mut a0, mut a1, mut a2, mut a3) =
                        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                    let (mut b0, mut b1, mut b2, mut b3) =
                        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                    libimg_simd::bayer_amaze_hv_row_f32(r, fc, &mut a0, &mut a1, &mut a2, &mut a3);
                    scalar::bayer_amaze_hv_row_f32(r, fc, &mut b0, &mut b1, &mut b2, &mut b3);
                    check(
                        eq_f32_bits(&a0, &b0)
                            && eq_f32_bits(&a1, &b1)
                            && eq_f32_bits(&a2, &b2)
                            && eq_f32_bits(&a3, &b3),
                    );
                }
            }
        }
        // 1: bayer_amaze_var_row_f32
        1 => {
            let cd_h: Vec<f32> = (0..300).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
            let cd_v: Vec<Vec<f32>> = (0..5)
                .map(|_| (0..300).map(|_| rng.next_f32() * 4.0 - 2.0).collect())
                .collect();
            for &n in LENS {
                let rv: [&[f32]; 5] = core::array::from_fn(|k| &cd_v[k][..n]);
                let (mut a0, mut a1, mut a2, mut a3) =
                    (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let (mut b0, mut b1, mut b2, mut b3) =
                    (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                libimg_simd::bayer_amaze_var_row_f32(
                    &cd_h[..n + 4],
                    rv,
                    &mut a0,
                    &mut a1,
                    &mut a2,
                    &mut a3,
                );
                scalar::bayer_amaze_var_row_f32(
                    &cd_h[..n + 4],
                    rv,
                    &mut b0,
                    &mut b1,
                    &mut b2,
                    &mut b3,
                );
                check(
                    eq_f32_bits(&a0, &b0)
                        && eq_f32_bits(&a1, &b1)
                        && eq_f32_bits(&a2, &b2)
                        && eq_f32_bits(&a3, &b3),
                );
            }
        }
        // 2: bayer_rcd_green_row_f32
        2 => {
            let rows_buf: Vec<Vec<f32>> = (0..7)
                .map(|_| (0..600).map(|_| rng.next_f32() * 2.0).collect())
                .collect();
            let vh_buf: Vec<Vec<f32>> = (0..3)
                .map(|_| (0..600).map(|_| rng.next_f32()).collect())
                .collect();
            for &n in LENS {
                let r: [&[f32]; 7] = core::array::from_fn(|k| &rows_buf[k][..2 * n + 7]);
                let vh: [&[f32]; 3] = core::array::from_fn(|k| &vh_buf[k][..2 * n + 3]);
                let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
                libimg_simd::bayer_rcd_green_row_f32(r, vh, &mut a);
                scalar::bayer_rcd_green_row_f32(r, vh, &mut b);
                check(eq_f32_bits(&a, &b));
            }
        }
        // 3: bayer_rcd_vh_dir_row_f32
        3 => {
            let rows_buf: Vec<Vec<f32>> = (0..5)
                .map(|_| (0..300).map(|_| rng.next_f32() * 2.0).collect())
                .collect();
            for &n in LENS {
                let r: [&[f32]; 5] = core::array::from_fn(|k| &rows_buf[k][..n + 4]);
                let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
                libimg_simd::bayer_rcd_vh_dir_row_f32(r, &mut a);
                scalar::bayer_rcd_vh_dir_row_f32(r, &mut b);
                check(eq_f32_bits(&a, &b));
            }
        }
        // 4: crx_clamp_i32_to_u16
        4 => {
            let mut src: Vec<i32> = (0..300)
                .map(|_| (rng.next_u32() as i32) % 80_000 - 20_000)
                .collect();
            src[0] = i32::MIN;
            src[1] = i32::MAX;
            src[2] = -1;
            src[3] = 0;
            for &n in LENS {
                for &mv in &[0u16, 1, 255, 4095, 16383, 65535] {
                    let (mut a, mut b) = (vec![0u16; n], vec![0u16; n]);
                    let ra = libimg_simd::crx_clamp_i32_to_u16(&src[..n], &mut a, mv);
                    let rb = scalar::crx_clamp_i32_to_u16(&src[..n], &mut b, mv);
                    check(ra == rb && a == b);
                }
            }
        }
        // 5: crx_dequant_qp_row_i32
        5 => {
            let src: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 40_000).collect();
            let steps: Vec<i32> = (0..64).map(|i| (i as i32 % 17) + 1).collect();
            for &n in LENS {
                for &sh in &[0u32, 1, 2, 4, 5, 6] {
                    let (mut a, mut b) = (src[..n].to_vec(), src[..n].to_vec());
                    libimg_simd::crx_dequant_qp_row_i32(&mut a, &steps, sh);
                    scalar::crx_dequant_qp_row_i32(&mut b, &steps, sh);
                    check(a == b);
                }
            }
        }
        // 6: crx_dequant_row_i32
        6 => {
            let src: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 40_000).collect();
            for &n in LENS {
                for &step in &[0i32, 1, 2, 3, 7, 16, 127, 4096] {
                    let (mut a, mut b) = (src[..n].to_vec(), src[..n].to_vec());
                    libimg_simd::crx_dequant_row_i32(&mut a, step);
                    scalar::crx_dequant_row_i32(&mut b, step);
                    check(a == b);
                }
            }
        }
        // 7: crx_inv53_h_i32
        7 => {
            let l: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            let h: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            for &n in LENS {
                for hl in [false, true] {
                    for hn in [n.saturating_sub(1), n, n + 1] {
                        let (mut a, mut b) = (vec![0i32; n + hn], vec![0i32; n + hn]);
                        libimg_simd::crx_inv53_h_i32(&l[..n], &h[..hn], hl, &mut a);
                        scalar::crx_inv53_h_i32(&l[..n], &h[..hn], hl, &mut b);
                        check(a == b);
                    }
                }
            }
        }
        // 8: crx_inv53_v_even_i32
        8 => {
            let lo: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            let hp: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            let hc: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            for &n in LENS {
                let (mut a, mut b) = (vec![0i32; n], vec![0i32; n]);
                libimg_simd::crx_inv53_v_even_i32(&lo[..n], &hp[..n], &hc[..n], &mut a);
                scalar::crx_inv53_v_even_i32(&lo[..n], &hp[..n], &hc[..n], &mut b);
                check(a == b);
            }
        }
        // 9: crx_inv53_v_odd_i32
        9 => {
            let hi: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            let e0: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            let e1: Vec<i32> = (0..300).map(|_| (rng.next_u32() as i32) % 32_000).collect();
            for &n in LENS {
                let (mut a, mut b) = (vec![0i32; n], vec![0i32; n]);
                libimg_simd::crx_inv53_v_odd_i32(&hi[..n], &e0[..n], &e1[..n], &mut a);
                scalar::crx_inv53_v_odd_i32(&hi[..n], &e0[..n], &e1[..n], &mut b);
                check(a == b);
            }
        }
        // 10: rw2_unpack_lsb14_9_u16
        10 => {
            let src: Vec<u8> = (0..1024).map(|_| rng.next_u8()).collect();
            for g in 0..32usize {
                for rem in [0usize, 1, 7, 15] {
                    let sl = g * 16 + rem;
                    let dl = g * 9 + (rem % 5);
                    let (mut a, mut b) = (vec![0u16; dl], vec![0u16; dl]);
                    let ra = libimg_simd::rw2_unpack_lsb14_9_u16(&src[..sl], &mut a);
                    let rb = scalar::rw2_unpack_lsb14_9_u16(&src[..sl], &mut b);
                    check(ra == rb && a == b);
                }
            }
        }
        // 11: av1_quantize_block
        11 => {
            let mut coeff: Vec<i32> = (0..1024)
                .map(|i| {
                    if i % 5 == 0 {
                        0
                    } else {
                        (rng.next_u32() as i32) % 200_000
                    }
                })
                .collect();
            let iscan: Vec<u16> = (0..1024).map(|i| ((i * 37) % 1024) as u16).collect();
            for &n in &[0usize, 1, 3, 4, 5, 7, 8, 15, 16, 31, 64, 256, 1024] {
                for &ac_q in &[0i32, 1, 2, 3, 7, 16, 37, 255, 65_535, 65_536] {
                    for &(denom, bd) in &[(1i32, 8u8), (2, 10), (2, 12)] {
                        let p = Av1QuantParams {
                            dc_q: if ac_q == 0 { 1 } else { (ac_q / 2).max(1) },
                            ac_q,
                            dq_denom: denom,
                            bit_depth: bd,
                            round_num_dc: 3,
                            round_num_ac: 5,
                        };
                        let (mut a, mut b) = (vec![-9i32; n], vec![-9i32; n]);
                        let ea =
                            libimg_simd::av1_quantize_block(&coeff[..n], &mut a, &iscan[..n], &p);
                        let eb = scalar::av1_quantize_block(&coeff[..n], &mut b, &iscan[..n], &p);
                        check(ea == eb && a == b);
                    }
                }
            }
            for &ext in &[
                0i32,
                1 << 28,
                -(1 << 28),
                (1 << 28) + 1,
                -(1 << 28) - 1,
                i32::MIN,
                i32::MAX,
            ] {
                coeff[0] = 0;
                coeff[5] = ext;
                let p = Av1QuantParams {
                    dc_q: 17,
                    ac_q: 37,
                    dq_denom: 2,
                    bit_depth: 12,
                    round_num_dc: 8,
                    round_num_ac: 8,
                };
                let (mut a, mut b) = (vec![0i32; 16], vec![0i32; 16]);
                let ea = libimg_simd::av1_quantize_block(&coeff[..16], &mut a, &iscan[..16], &p);
                let eb = scalar::av1_quantize_block(&coeff[..16], &mut b, &iscan[..16], &p);
                check(ea == eb && a == b);
            }
            let zeros = [0i32; 16];
            let p = Av1QuantParams {
                dc_q: 4,
                ac_q: 4,
                dq_denom: 1,
                bit_depth: 8,
                round_num_dc: 0,
                round_num_ac: 0,
            };
            let (mut a, mut b) = ([7i32; 16], [7i32; 16]);
            check(
                libimg_simd::av1_quantize_block(&zeros, &mut a, &iscan[..16], &p)
                    == scalar::av1_quantize_block(&zeros, &mut b, &iscan[..16], &p)
                    && a == b,
            );
        }
        // 12: av1_sad_u16
        12 => {
            let src: Vec<u16> = (0..6000).map(|_| rng.next_u16()).collect();
            let pred: Vec<u16> = (0..6000).map(|_| rng.next_u16()).collect();
            for &n in &[0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64] {
                for pad in [0usize, 7] {
                    let st = n + pad;
                    check(
                        libimg_simd::av1_sad_u16(&src, st, &pred, n)
                            == scalar::av1_sad_u16(&src, st, &pred, n),
                    );
                }
            }
            check(
                libimg_simd::av1_sad_u16(&src[..10], 4, &pred, 4)
                    == scalar::av1_sad_u16(&src[..10], 4, &pred, 4),
            );
            // 368x368 = 16,928 u16x8 chunks (> 16,384 flush threshold) at max diff 65535.
            let big_hi = vec![u16::MAX; 368 * 368];
            let big_lo = vec![0u16; 368 * 368];
            check(
                libimg_simd::av1_sad_u16(&big_hi, 368, &big_lo, 368)
                    == scalar::av1_sad_u16(&big_hi, 368, &big_lo, 368),
            );
        }
        // 13: av1_satd_u16
        13 => {
            let src: Vec<u16> = (0..10_000).map(|_| rng.next_u16()).collect();
            let pred: Vec<u16> = (0..10_000).map(|_| rng.next_u16()).collect();
            for &n in &[0usize, 3, 4, 8, 12, 16, 20, 32, 64, 96] {
                for pad in [0usize, 5] {
                    let st = n + pad;
                    check(
                        libimg_simd::av1_satd_u16(&src, st, &pred, n)
                            == scalar::av1_satd_u16(&src, st, &pred, n),
                    );
                }
            }
            // 96x96 = 576 4x4 blocks (> 512 flush threshold) at extreme diff.
            let hi: Vec<u16> = (0..96 * 96)
                .map(|i| if (i ^ (i >> 2)) & 1 == 0 { u16::MAX } else { 0 })
                .collect();
            let lo: Vec<u16> = hi.iter().map(|&v| u16::MAX - v).collect();
            check(
                libimg_simd::av1_satd_u16(&hi, 96, &lo, 96)
                    == scalar::av1_satd_u16(&hi, 96, &lo, 96),
            );
        }
        // 14: av1_sse_i32
        14 => {
            let mut a: Vec<i32> = (0..300).map(|_| rng.next_u32() as i32).collect();
            let mut b: Vec<i32> = (0..300).map(|_| rng.next_u32() as i32).collect();
            a[0] = i32::MIN;
            b[0] = i32::MAX;
            a[1] = i32::MAX;
            b[1] = i32::MIN;
            for &n in LENS {
                check(
                    libimg_simd::av1_sse_i32(&a[..n], &b[..n])
                        == scalar::av1_sse_i32(&a[..n], &b[..n]),
                );
            }
        }
        // 15: av1_rgb8_to_yuv444_row
        15 => {
            let mut src: Vec<u8> = (0..1200).map(|_| rng.next_u8()).collect();
            src[0..8].copy_from_slice(&[1, 0, 0, 255, 1, 0, 0, 0]);
            for &ch in &[2u8, 3, 4] {
                let mut params = vec![bt709(ch, false)];
                if ch != 2 {
                    params.push(Av1RgbToYuvParams {
                        kr: 0.499_999_97,
                        kg: 0.0,
                        kb: 0.0,
                        cb_denom: 0.0,
                        cr_denom: 1.0,
                        c_mid: 128.0,
                        channels: ch,
                        weight_alpha: false,
                    });
                    params.push(Av1RgbToYuvParams {
                        kr: 0.5,
                        kg: 0.0,
                        kb: 0.0,
                        cb_denom: 2.0,
                        cr_denom: 2.0,
                        c_mid: f32::NAN,
                        channels: ch,
                        weight_alpha: false,
                    });
                }
                for p in &params {
                    for &n in LENS {
                        let sl = n * usize::from(ch);
                        let (mut ya, mut ua, mut va) = (vec![9u8; n], vec![9u8; n], vec![9u8; n]);
                        let (mut yb, mut ub, mut vb) = (vec![9u8; n], vec![9u8; n], vec![9u8; n]);
                        libimg_simd::av1_rgb8_to_yuv444_row(
                            &src[..sl],
                            &mut ya,
                            &mut ua,
                            &mut va,
                            p,
                        );
                        scalar::av1_rgb8_to_yuv444_row(&src[..sl], &mut yb, &mut ub, &mut vb, p);
                        check(ya == yb && ua == ub && va == vb);
                    }
                }
            }
        }
        // 16: av1_rgb8_to_yuv420_pair
        16 => {
            let mut r0: Vec<u8> = (0..1200).map(|_| rng.next_u8()).collect();
            let mut r1: Vec<u8> = (0..1200).map(|_| rng.next_u8()).collect();
            // Force all-zero-alpha first quad and sparse-alpha later quads.
            for k in [3usize, 7, 11, 19, 27] {
                r0[k] = 0;
            }
            for k in [3usize, 7, 15, 23] {
                r1[k] = 0;
            }
            for &(ch, wa) in &[(3u8, false), (4, false), (4, true)] {
                let p = bt709(ch, wa);
                for &n in LENS {
                    let sl = n * usize::from(ch);
                    let uv = n.div_ceil(2);
                    let (mut y0a, mut y1a, mut ua, mut va) =
                        (vec![0u8; n], vec![0u8; n], vec![0u8; uv], vec![0u8; uv]);
                    let (mut y0b, mut y1b, mut ub, mut vb) =
                        (vec![0u8; n], vec![0u8; n], vec![0u8; uv], vec![0u8; uv]);
                    libimg_simd::av1_rgb8_to_yuv420_pair(
                        &r0[..sl],
                        &r1[..sl],
                        &mut y0a,
                        &mut y1a,
                        &mut ua,
                        &mut va,
                        &p,
                    );
                    scalar::av1_rgb8_to_yuv420_pair(
                        &r0[..sl],
                        &r1[..sl],
                        &mut y0b,
                        &mut y1b,
                        &mut ub,
                        &mut vb,
                        &p,
                    );
                    check(y0a == y0b && y1a == y1b && ua == ub && va == vb);
                }
            }
            // Rounding tie & NaN/inf edge case.
            r0[0..4].copy_from_slice(&[1, 0, 0, 255]);
            let ep = Av1RgbToYuvParams {
                kr: 0.499_999_97,
                kg: 0.0,
                kb: 0.0,
                cb_denom: 0.0,
                cr_denom: 1.0,
                c_mid: f32::NAN,
                channels: 4,
                weight_alpha: true,
            };
            let (mut y0a, mut y1a, mut ua, mut va) = ([0u8; 9], [0u8; 9], [0u8; 5], [0u8; 5]);
            let (mut y0b, mut y1b, mut ub, mut vb) = ([0u8; 9], [0u8; 9], [0u8; 5], [0u8; 5]);
            libimg_simd::av1_rgb8_to_yuv420_pair(
                &r0[..36],
                &r1[..36],
                &mut y0a,
                &mut y1a,
                &mut ua,
                &mut va,
                &ep,
            );
            scalar::av1_rgb8_to_yuv420_pair(
                &r0[..36],
                &r1[..36],
                &mut y0b,
                &mut y1b,
                &mut ub,
                &mut vb,
                &ep,
            );
            check(y0a == y0b && y1a == y1b && ua == ub && va == vb);
        }
        // 17: rgba_blend_over_u8
        17 => {
            let src: Vec<[u8; 4]> = (0..520)
                .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
                .collect();
            let dst: Vec<[u8; 4]> = (0..520)
                .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
                .collect();
            for &n in LENS {
                let (mut a, mut b) = (dst[..n].to_vec(), dst[..n].to_vec());
                libimg_simd::rgba_blend_over_u8(&mut a, &src[..n]);
                scalar::rgba_blend_over_u8(&mut b, &src[..n]);
                check(a == b);
            }
            let alphas = [0u8, 1, 2, 63, 127, 128, 191, 253, 254, 255];
            let vals = [0u8, 1, 127, 128, 254, 255];
            for &sa in &alphas {
                for &da in &alphas {
                    let mut es = Vec::with_capacity(36);
                    let mut ed = Vec::with_capacity(36);
                    for &sv in &vals {
                        for &dv in &vals {
                            es.push([sv, 255 - sv, sv ^ 0x55, sa]);
                            ed.push([dv, 255 - dv, dv ^ 0xAA, da]);
                        }
                    }
                    let (mut a, mut b) = (ed.clone(), ed);
                    libimg_simd::rgba_blend_over_u8(&mut a, &es);
                    scalar::rgba_blend_over_u8(&mut b, &es);
                    check(a == b);
                }
            }
        }
        // 18: rgba_diff_bounds_u8
        18 => {
            let a: Vec<[u8; 4]> = (0..300)
                .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
                .collect();
            for &n in LENS {
                let mut b = a[..n].to_vec();
                check(
                    libimg_simd::rgba_diff_bounds_u8(&a[..n], &b)
                        == scalar::rgba_diff_bounds_u8(&a[..n], &b),
                );
                if n > 0 {
                    for pos in [0, n / 3, n / 2, n - 1] {
                        b[pos][pos & 3] ^= 1;
                        check(
                            libimg_simd::rgba_diff_bounds_u8(&a[..n], &b)
                                == scalar::rgba_diff_bounds_u8(&a[..n], &b),
                        );
                        b[pos][pos & 3] ^= 1;
                    }
                    b[n / 4][0] ^= 0x80;
                    b[n - 1 - n / 5][3] ^= 0x01;
                    check(
                        libimg_simd::rgba_diff_bounds_u8(&a[..n], &b)
                            == scalar::rgba_diff_bounds_u8(&a[..n], &b),
                    );
                }
            }
        }
        // 19: rgba_to_rgb_copy
        19 => {
            let src: Vec<[u8; 4]> = (0..300)
                .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
                .collect();
            for &n in LENS.iter().chain(&[34usize, 35, 47, 48, 49]) {
                for extra in [0usize, 1, 2] {
                    let (mut a, mut b) = (vec![0xCCu8; n * 3 + extra], vec![0xCCu8; n * 3 + extra]);
                    libimg_simd::rgba_to_rgb_copy(&src[..n], &mut a);
                    scalar::rgba_to_rgb_copy(&src[..n], &mut b);
                    check(a == b);
                }
            }
        }
        // 20: gif_composite_indexed_row
        20 => {
            let mut lut = [[0u8; 4]; 256];
            for (i, px) in lut.iter_mut().enumerate() {
                *px = [rng.next_u8(), rng.next_u8(), rng.next_u8(), 255];
                if i == 0 || i == 42 {
                    px[3] = 0;
                }
            }
            let idx: Vec<u8> = (0..300)
                .map(|i| {
                    if (i / 16) % 3 == 0 {
                        0
                    } else if i % 7 == 0 {
                        42
                    } else {
                        rng.next_u8()
                    }
                })
                .collect();
            let dst: Vec<[u8; 4]> = (0..300)
                .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
                .collect();
            for &tr in &[None, Some(0u8), Some(17u8), Some(42u8)] {
                for &n in LENS.iter().chain(&[34usize, 35, 48, 63]) {
                    let (mut a, mut b) = (dst[..n].to_vec(), dst[..n].to_vec());
                    libimg_simd::gif_composite_indexed_row(&mut a, &idx[..n], &lut, tr);
                    scalar::gif_composite_indexed_row(&mut b, &idx[..n], &lut, tr);
                    check(a == b);
                }
            }
        }
        _ => return pack(0, 1),
    }
    pack(cases, bad)
}

const W: usize = 4096;

struct BenchBufs {
    frows: Vec<Vec<f32>>,
    vh: Vec<Vec<f32>>,
    fo0: Vec<f32>,
    fo1: Vec<f32>,
    fo2: Vec<f32>,
    fo3: Vec<f32>,
    ia: Vec<i32>,
    ib: Vec<i32>,
    ic: Vec<i32>,
    io: Vec<i32>,
    steps: Vec<i32>,
    u16a: Vec<u16>,
    u16b: Vec<u16>,
    iscan: Vec<u16>,
    u8a: Vec<u8>,
    u8b: Vec<u8>,
    u8o0: Vec<u8>,
    u8o1: Vec<u8>,
    u8o2: Vec<u8>,
    u8o3: Vec<u8>,
    rgba_a: Vec<[u8; 4]>,
    rgba_b: Vec<[u8; 4]>,
    rgba_diff: Vec<[u8; 4]>,
    rgba_o: Vec<[u8; 4]>,
    gif_idx: Vec<u8>,
    gif_lut: [[u8; 4]; 256],
}

impl BenchBufs {
    fn new() -> Self {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let frows = (0..7)
            .map(|_| {
                (0..2 * W + 16)
                    .map(|_| rng.next_f32() * 1.5 + 0.01)
                    .collect()
            })
            .collect();
        let vh = (0..3)
            .map(|_| (0..2 * W + 16).map(|_| rng.next_f32()).collect())
            .collect();
        let ia: Vec<i32> = (0..W).map(|_| (rng.next_u32() as i32) % 30_000).collect();
        let ib: Vec<i32> = (0..W).map(|_| (rng.next_u32() as i32) % 30_000).collect();
        let ic: Vec<i32> = (0..W).map(|_| (rng.next_u32() as i32) % 30_000).collect();
        let steps = (0..512).map(|i| (i as i32 % 13) + 2).collect();
        let u16a = (0..W * 2).map(|_| rng.next_u16() & 0x0FFF).collect();
        let u16b = (0..W * 2).map(|_| rng.next_u16() & 0x0FFF).collect();
        let iscan = (0..1024).map(|i| i as u16).collect();
        let u8a = (0..W * 4).map(|_| rng.next_u8()).collect();
        let u8b = (0..W * 4).map(|_| rng.next_u8()).collect();
        let rgba_a: Vec<[u8; 4]> = (0..W)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        let rgba_b: Vec<[u8; 4]> = (0..W)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        let mut rgba_diff = rgba_a.clone();
        rgba_diff[2000][1] ^= 1;
        rgba_diff[2095][2] ^= 1;
        let gif_idx = (0..W)
            .map(|i| {
                if (i / 16) % 4 != 0 {
                    0
                } else {
                    (rng.next_u8() % 255) + 1
                }
            })
            .collect();
        let mut gif_lut = [[0u8; 4]; 256];
        for px in gif_lut.iter_mut().skip(1) {
            *px = [rng.next_u8(), rng.next_u8(), rng.next_u8(), 255];
        }
        Self {
            frows,
            vh,
            fo0: vec![0.0; W],
            fo1: vec![0.0; W],
            fo2: vec![0.0; W],
            fo3: vec![0.0; W],
            ia,
            ib,
            ic,
            io: vec![0; 2 * W],
            steps,
            u16a,
            u16b,
            iscan,
            u8a,
            u8b,
            u8o0: vec![0; W * 3],
            u8o1: vec![0; W],
            u8o2: vec![0; W],
            u8o3: vec![0; W],
            rgba_a,
            rgba_b,
            rgba_diff,
            rgba_o: vec![[0; 4]; W],
            gif_idx,
            gif_lut,
        }
    }
}

fn bufs() -> &'static Mutex<BenchBufs> {
    static B: OnceLock<Mutex<BenchBufs>> = OnceLock::new();
    B.get_or_init(|| Mutex::new(BenchBufs::new()))
}

#[inline(never)]
pub extern "C" fn libimg_v8_bench(id: u32, use_scalar: u32, iters: u32) -> u32 {
    let mut g = match bufs().lock() {
        Ok(v) => v,
        Err(e) => e.into_inner(),
    };
    let sc = use_scalar != 0;
    let mut acc = 0u32;
    let qp = Av1QuantParams {
        dc_q: 23,
        ac_q: 37,
        dq_denom: 2,
        bit_depth: 10,
        round_num_dc: 3,
        round_num_ac: 3,
    };
    let yp = bt709(4, false);
    for _ in 0..iters {
        let b = black_box(&mut *g);
        match id {
            0 => {
                let r: [&[f32]; 7] = core::array::from_fn(|k| &b.frows[k][..W + 7]);
                if sc {
                    scalar::bayer_amaze_hv_row_f32(
                        r, true, &mut b.fo0, &mut b.fo1, &mut b.fo2, &mut b.fo3,
                    );
                } else {
                    libimg_simd::bayer_amaze_hv_row_f32(
                        r, true, &mut b.fo0, &mut b.fo1, &mut b.fo2, &mut b.fo3,
                    );
                }
                acc = acc.wrapping_add(black_box(b.fo0[17].to_bits() ^ b.fo3[W - 1].to_bits()));
            }
            1 => {
                let rv: [&[f32]; 5] = core::array::from_fn(|k| &b.frows[k + 1][..W]);
                if sc {
                    scalar::bayer_amaze_var_row_f32(
                        &b.frows[0][..W + 4],
                        rv,
                        &mut b.fo0,
                        &mut b.fo1,
                        &mut b.fo2,
                        &mut b.fo3,
                    );
                } else {
                    libimg_simd::bayer_amaze_var_row_f32(
                        &b.frows[0][..W + 4],
                        rv,
                        &mut b.fo0,
                        &mut b.fo1,
                        &mut b.fo2,
                        &mut b.fo3,
                    );
                }
                acc = acc.wrapping_add(black_box(b.fo0[17].to_bits() ^ b.fo2[W - 1].to_bits()));
            }
            2 => {
                let r: [&[f32]; 7] = core::array::from_fn(|k| &b.frows[k][..2 * W + 7]);
                let vh: [&[f32]; 3] = core::array::from_fn(|k| &b.vh[k][..2 * W + 3]);
                if sc {
                    scalar::bayer_rcd_green_row_f32(r, vh, &mut b.fo0);
                } else {
                    libimg_simd::bayer_rcd_green_row_f32(r, vh, &mut b.fo0);
                }
                acc = acc.wrapping_add(black_box(b.fo0[17].to_bits() ^ b.fo0[W - 1].to_bits()));
            }
            3 => {
                let r: [&[f32]; 5] = core::array::from_fn(|k| &b.frows[k][..W + 4]);
                if sc {
                    scalar::bayer_rcd_vh_dir_row_f32(r, &mut b.fo0);
                } else {
                    libimg_simd::bayer_rcd_vh_dir_row_f32(r, &mut b.fo0);
                }
                acc = acc.wrapping_add(black_box(b.fo0[17].to_bits() ^ b.fo0[W - 1].to_bits()));
            }
            4 => {
                let c = if sc {
                    scalar::crx_clamp_i32_to_u16(&b.ia, &mut b.u16b[..W], 16383)
                } else {
                    libimg_simd::crx_clamp_i32_to_u16(&b.ia, &mut b.u16b[..W], 16383)
                };
                acc = acc.wrapping_add(black_box(u32::from(c) ^ u32::from(b.u16b[W - 1])));
            }
            5 => {
                b.io[..W].copy_from_slice(&b.ia);
                if sc {
                    scalar::crx_dequant_qp_row_i32(&mut b.io[..W], &b.steps, 4);
                } else {
                    libimg_simd::crx_dequant_qp_row_i32(&mut b.io[..W], &b.steps, 4);
                }
                acc = acc.wrapping_add(black_box(b.io[W - 1] as u32));
            }
            6 => {
                b.io[..W].copy_from_slice(&b.ia);
                if sc {
                    scalar::crx_dequant_row_i32(&mut b.io[..W], 7);
                } else {
                    libimg_simd::crx_dequant_row_i32(&mut b.io[..W], 7);
                }
                acc = acc.wrapping_add(black_box(b.io[W - 1] as u32));
            }
            7 => {
                if sc {
                    scalar::crx_inv53_h_i32(&b.ia, &b.ib, false, &mut b.io);
                } else {
                    libimg_simd::crx_inv53_h_i32(&b.ia, &b.ib, false, &mut b.io);
                }
                acc = acc.wrapping_add(black_box(b.io[2 * W - 1] as u32));
            }
            8 => {
                if sc {
                    scalar::crx_inv53_v_even_i32(&b.ia, &b.ib, &b.ic, &mut b.io[..W]);
                } else {
                    libimg_simd::crx_inv53_v_even_i32(&b.ia, &b.ib, &b.ic, &mut b.io[..W]);
                }
                acc = acc.wrapping_add(black_box(b.io[W - 1] as u32));
            }
            9 => {
                if sc {
                    scalar::crx_inv53_v_odd_i32(&b.ia, &b.ib, &b.ic, &mut b.io[..W]);
                } else {
                    libimg_simd::crx_inv53_v_odd_i32(&b.ia, &b.ib, &b.ic, &mut b.io[..W]);
                }
                acc = acc.wrapping_add(black_box(b.io[W - 1] as u32));
            }
            10 => {
                let n = if sc {
                    scalar::rw2_unpack_lsb14_9_u16(&b.u8a[..512 * 16], &mut b.u16b[..512 * 9])
                } else {
                    libimg_simd::rw2_unpack_lsb14_9_u16(&b.u8a[..512 * 16], &mut b.u16b[..512 * 9])
                };
                acc = acc.wrapping_add(black_box((n as u32) ^ u32::from(b.u16b[512 * 9 - 1])));
            }
            11 => {
                let e = if sc {
                    scalar::av1_quantize_block(&b.ia[..1024], &mut b.io[..1024], &b.iscan, &qp)
                } else {
                    libimg_simd::av1_quantize_block(&b.ia[..1024], &mut b.io[..1024], &b.iscan, &qp)
                };
                acc = acc.wrapping_add(black_box((e as u32) ^ (b.io[1023] as u32)));
            }
            12 => {
                let s = if sc {
                    scalar::av1_sad_u16(&b.u16a[..1024], 32, &b.u16b[..1024], 32)
                } else {
                    libimg_simd::av1_sad_u16(&b.u16a[..1024], 32, &b.u16b[..1024], 32)
                };
                acc = acc.wrapping_add(black_box(s as u32));
            }
            13 => {
                let s = if sc {
                    scalar::av1_satd_u16(&b.u16a[..1024], 32, &b.u16b[..1024], 32)
                } else {
                    libimg_simd::av1_satd_u16(&b.u16a[..1024], 32, &b.u16b[..1024], 32)
                };
                acc = acc.wrapping_add(black_box(s as u32));
            }
            14 => {
                let s = if sc {
                    scalar::av1_sse_i32(&b.ia, &b.ib)
                } else {
                    libimg_simd::av1_sse_i32(&b.ia, &b.ib)
                };
                acc = acc.wrapping_add(black_box((s ^ (s >> 32)) as u32));
            }
            15 => {
                if sc {
                    scalar::av1_rgb8_to_yuv444_row(
                        &b.u8a,
                        &mut b.u8o0[..W],
                        &mut b.u8o1,
                        &mut b.u8o2,
                        &yp,
                    );
                } else {
                    libimg_simd::av1_rgb8_to_yuv444_row(
                        &b.u8a,
                        &mut b.u8o0[..W],
                        &mut b.u8o1,
                        &mut b.u8o2,
                        &yp,
                    );
                }
                acc = acc.wrapping_add(black_box(
                    u32::from(b.u8o0[W - 1])
                        ^ (u32::from(b.u8o1[17]) << 8)
                        ^ (u32::from(b.u8o2[W - 3]) << 16),
                ));
            }
            16 => {
                if sc {
                    scalar::av1_rgb8_to_yuv420_pair(
                        &b.u8a,
                        &b.u8b,
                        &mut b.u8o0[..W],
                        &mut b.u8o1,
                        &mut b.u8o2[..W / 2],
                        &mut b.u8o3[..W / 2],
                        &yp,
                    );
                } else {
                    libimg_simd::av1_rgb8_to_yuv420_pair(
                        &b.u8a,
                        &b.u8b,
                        &mut b.u8o0[..W],
                        &mut b.u8o1,
                        &mut b.u8o2[..W / 2],
                        &mut b.u8o3[..W / 2],
                        &yp,
                    );
                }
                acc = acc.wrapping_add(black_box(
                    u32::from(b.u8o0[W - 1])
                        ^ (u32::from(b.u8o2[W / 2 - 1]) << 8)
                        ^ (u32::from(b.u8o3[17]) << 16),
                ));
            }
            17 => {
                b.rgba_o.copy_from_slice(&b.rgba_a);
                if sc {
                    scalar::rgba_blend_over_u8(&mut b.rgba_o, &b.rgba_b);
                } else {
                    libimg_simd::rgba_blend_over_u8(&mut b.rgba_o, &b.rgba_b);
                }
                acc = acc.wrapping_add(black_box(u32::from_le_bytes(b.rgba_o[W - 1])));
            }
            18 => {
                let r = if sc {
                    scalar::rgba_diff_bounds_u8(&b.rgba_a, &b.rgba_diff)
                } else {
                    libimg_simd::rgba_diff_bounds_u8(&b.rgba_a, &b.rgba_diff)
                };
                let (lo, hi) = r.unwrap_or((0, 0));
                acc = acc.wrapping_add(black_box((lo as u32) ^ ((hi as u32) << 16)));
            }
            19 => {
                if sc {
                    scalar::rgba_to_rgb_copy(&b.rgba_a, &mut b.u8o0);
                } else {
                    libimg_simd::rgba_to_rgb_copy(&b.rgba_a, &mut b.u8o0);
                }
                acc = acc.wrapping_add(black_box(
                    u32::from(b.u8o0[0]) ^ (u32::from(b.u8o0[W * 3 - 1]) << 8),
                ));
            }
            20 => {
                if sc {
                    scalar::gif_composite_indexed_row(
                        &mut b.rgba_o,
                        &b.gif_idx,
                        &b.gif_lut,
                        Some(0),
                    );
                } else {
                    libimg_simd::gif_composite_indexed_row(
                        &mut b.rgba_o,
                        &b.gif_idx,
                        &b.gif_lut,
                        Some(0),
                    );
                }
                acc = acc.wrapping_add(black_box(u32::from_le_bytes(b.rgba_o[3])));
            }
            _ => return 0,
        }
    }
    acc
}
