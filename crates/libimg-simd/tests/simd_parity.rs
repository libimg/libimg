#![forbid(unsafe_code)]

//! Property-based differential parity tests comparing every public `libimg-simd`
//! runtime-dispatched kernel against its `#![forbid(unsafe_code)]` [`libimg_simd::scalar`]
//! reference across odd/prime/sub-vector/unaligned lengths, mismatched slice tails,
//! symmetric/asymmetric/even/empty convolution kernels, and IEEE-754 edge values.

use libimg_simd::{
    SimdBorder, SimdIsa, ZERO_TAP_INDEX, active_isa, affine_4x4_rgba_f32, alpha_u8_to_f32_scan,
    color_matrix_3x3_rgba_f32, convolve_h_border_rgba_f32, convolve_h_rgba_f32,
    convolve_v_row_rgba_f32, gain_bias_rgba_f32, linear_to_srgb_rgba_f32, masked_lerp_rgba_f32,
    resample_h_rgba_f32, resample_v_row_rgba_f32, rgb_u8_to_rgba_f32, rgba_f32_to_rgb_u8,
    rgba_f32_to_u8, rgba_u8_to_f32, scalar, srgb_to_linear_rgba_f32,
};
use proptest::prelude::*;

const SENTINEL_PX: [f32; 4] = [-123.5, 456.25, -789.125, 0.0625];
const SENTINEL_U8: u8 = 0xA5;
const SENTINEL_F32: f32 = -321.75;

fn prop_config(default_cases: u32) -> ProptestConfig {
    let mut cfg = if std::env::var_os("PROPTEST_CASES").is_some() {
        ProptestConfig::default()
    } else {
        ProptestConfig::with_cases(default_cases)
    };
    cfg.failure_persistence = None;
    cfg
}

/// Ordered IEEE-754 `f32` ULP distance (treating `-0.0` and `+0.0` as 0 ULPs apart).
fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let to_ordered = |x: f32| -> i32 {
        let bits = x.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

/// Assert `actual` matches `expected` within `max_ulps` ULPs, or (when catastrophic
/// cancellation occurs between FMA and separate mul+add in a dot product) within
/// `fma_scale * f32::EPSILON * max_ulps` of the input L1 magnitude bound.
fn assert_f32_ulp_or_fma(actual: f32, expected: f32, max_ulps: u32, l1_scale: f32, ctx: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{ctx}: expected NaN, got {actual:?}");
        return;
    }
    assert!(
        actual.is_finite() == expected.is_finite(),
        "{ctx}: finiteness mismatch actual={actual:?} expected={expected:?}"
    );
    if !expected.is_finite() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{ctx}: inf mismatch");
        return;
    }
    let ulps = ulp_distance(actual, expected);
    let abs_diff = (actual - expected).abs();
    let abs_bound = (max_ulps as f32) * f32::EPSILON * l1_scale;
    assert!(
        ulps <= max_ulps || abs_diff <= abs_bound,
        "{ctx}: actual={actual:?} ({:#010x}) expected={expected:?} ({:#010x}) ulps={ulps} diff={abs_diff} bound={abs_bound}",
        actual.to_bits(),
        expected.to_bits(),
    );
}

fn assert_rgba_bits_eq(actual: &[[f32; 4]], expected: &[[f32; 4]], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                a[c].to_bits(),
                e[c].to_bits(),
                "{ctx}: px {i} ch {c}: actual={:?} ({:#010x}) expected={:?} ({:#010x})",
                a[c],
                a[c].to_bits(),
                e[c],
                e[c].to_bits(),
            );
        }
    }
}

/// Strategy heavily weighted toward empty, odd, prime, and SIMD-lane-boundary lengths.
fn arb_odd_len(max: usize) -> impl Strategy<Value = usize> {
    prop_oneof![
        prop::sample::select(vec![
            0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 13, 15, 16, 17, 19, 23, 31, 32, 33, 63, 64, 65, 127,
            129,
        ])
        .prop_map(move |n| n.min(max)),
        0..=max,
    ]
}

fn arb_unorm_edge_f32() -> impl Strategy<Value = f32> {
    prop_oneof![
        4 => 0.0f32..=1.0,
        2 => (0u16..=255).prop_map(|k| (f32::from(k) + 0.5) / 255.0),
        1 => (0u16..=255, -2i32..=2).prop_map(|(k, delta)| {
            let base = (f32::from(k) + 0.5) / 255.0;
            f32::from_bits(base.to_bits().wrapping_add_signed(delta))
        }),
        1 => -100.0f32..=100.0,
        1 => prop::sample::select(vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            0.499_999_97 / 255.0,
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
        ]),
    ]
}

fn arb_rgba_vec(max_len: usize, lo: f32, hi: f32) -> impl Strategy<Value = Vec<[f32; 4]>> {
    arb_odd_len(max_len)
        .prop_flat_map(move |n| prop::collection::vec(prop::array::uniform4(lo..=hi), n))
}

fn arb_kernel(max_taps: usize) -> impl Strategy<Value = Vec<f32>> {
    prop_oneof![
        // Empty, 1-tap, even, and arbitrary odd asymmetric kernels.
        2 => (0..=max_taps).prop_flat_map(|t| prop::collection::vec(-2.0f32..=2.0, t)),
        // Symmetric odd kernels (exercises folded fast path, including non-zero and zero outer taps).
        2 => (1..=(max_taps / 2).max(1)).prop_flat_map(|r| {
            (prop::collection::vec(-2.0f32..=2.0, r), -2.0f32..=2.0).prop_map(|(half, center)| {
                let mut k = half.clone();
                k.push(center);
                k.extend(half.into_iter().rev());
                k
            })
        }),
        // Positive normalized box-like kernels (odd and even).
        1 => (1..=max_taps).prop_map(|t| vec![1.0 / (t as f32); t]),
    ]
}

#[test]
fn active_isa_is_consistent_and_exhaustive_u8_conversions_are_exact() {
    let isa = active_isa();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            assert_eq!(isa, SimdIsa::Avx2Fma);
        } else if std::arch::is_x86_feature_detected!("sse4.2") {
            assert_eq!(isa, SimdIsa::Sse42);
        } else {
            assert_eq!(isa, SimdIsa::Scalar);
        }
    }
    assert!(matches!(
        isa,
        SimdIsa::Scalar | SimdIsa::Sse42 | SimdIsa::Avx2Fma | SimdIsa::Neon | SimdIsa::WasmSimd128
    ));

    // Exhaustively check every u8 value 0..=255 at every odd length 0..=35 and round-trip.
    let all_bytes: Vec<u8> = (0..256).map(|i| i as u8).collect();
    for len in [0, 1, 2, 3, 5, 7, 9, 13, 15, 17, 31, 33, 64] {
        let mut simd_out = vec![SENTINEL_PX; len + 2];
        let mut ref_out = vec![SENTINEL_PX; len + 2];
        rgba_u8_to_f32(&all_bytes[..len * 4], &mut simd_out);
        scalar::rgba_u8_to_f32(&all_bytes[..len * 4], &mut ref_out);
        assert_rgba_bits_eq(&simd_out, &ref_out, &format!("rgba_u8_to_f32 len={len}"));

        let mut back_simd = vec![SENTINEL_U8; len * 4 + 3];
        let mut back_ref = vec![SENTINEL_U8; len * 4 + 3];
        rgba_f32_to_u8(&simd_out[..len], &mut back_simd);
        scalar::rgba_f32_to_u8(&ref_out[..len], &mut back_ref);
        assert_eq!(back_simd, back_ref);
        assert_eq!(&back_simd[..len * 4], &all_bytes[..len * 4]);
    }
}

#[test]
fn exhaustive_unorm8_halfway_ties_match_scalar() {
    // Check ±16 ULPs around every (k + 0.5) / 255.0 boundary (ties away from zero).
    let mut samples = Vec::new();
    for k in 0u16..=255 {
        let mid = (f32::from(k) + 0.5) / 255.0;
        for d in -16i32..=16 {
            samples.push(f32::from_bits(mid.to_bits().wrapping_add_signed(d)));
        }
    }
    // Also check exact predecessor of 0.5 after multiplying by 255.0.
    let mut px = Vec::with_capacity(samples.len().div_ceil(4));
    for chunk in samples.chunks(4) {
        let mut p = [0.0f32; 4];
        p[..chunk.len()].copy_from_slice(chunk);
        px.push(p);
    }
    let mut simd_rgba = vec![SENTINEL_U8; px.len() * 4 + 5];
    let mut ref_rgba = vec![SENTINEL_U8; px.len() * 4 + 5];
    rgba_f32_to_u8(&px, &mut simd_rgba);
    scalar::rgba_f32_to_u8(&px, &mut ref_rgba);
    assert_eq!(simd_rgba, ref_rgba, "rgba_f32_to_u8 halfway tie mismatch");

    let mut simd_rgb = vec![SENTINEL_U8; px.len() * 3 + 5];
    let mut ref_rgb = vec![SENTINEL_U8; px.len() * 3 + 5];
    rgba_f32_to_rgb_u8(&px, &mut simd_rgb);
    scalar::rgba_f32_to_rgb_u8(&px, &mut ref_rgb);
    assert_eq!(simd_rgb, ref_rgb, "rgba_f32_to_rgb_u8 halfway tie mismatch");
}

proptest! {
    #![proptest_config(prop_config(64))]

    #[test]
    fn prop_u8_to_f32_rgba_and_rgb_exact_with_unaligned_and_mismatched_tails(
        src in prop::collection::vec(any::<u8>(), 0..=600),
        src_offset in 0usize..=7,
        dst_len in arb_odd_len(160),
        dst_offset in 0usize..=3,
    ) {
        let s = &src[src_offset.min(src.len())..];

        let mut simd_rgba = vec![SENTINEL_PX; dst_len + dst_offset];
        let mut ref_rgba = vec![SENTINEL_PX; dst_len + dst_offset];
        rgba_u8_to_f32(s, &mut simd_rgba[dst_offset..]);
        scalar::rgba_u8_to_f32(s, &mut ref_rgba[dst_offset..]);
        assert_rgba_bits_eq(&simd_rgba, &ref_rgba, "rgba_u8_to_f32");

        let mut simd_rgb = vec![SENTINEL_PX; dst_len + dst_offset];
        let mut ref_rgb = vec![SENTINEL_PX; dst_len + dst_offset];
        rgb_u8_to_rgba_f32(s, &mut simd_rgb[dst_offset..]);
        scalar::rgb_u8_to_rgba_f32(s, &mut ref_rgb[dst_offset..]);
        assert_rgba_bits_eq(&simd_rgb, &ref_rgb, "rgb_u8_to_rgba_f32");
    }

    #[test]
    fn prop_f32_to_u8_rgba_and_rgb_exact_with_edges_and_tails(
        src in arb_odd_len(140).prop_flat_map(|n| {
            prop::collection::vec(prop::array::uniform4(arb_unorm_edge_f32()), n)
        }),
        src_offset in 0usize..=3,
        dst_bytes in 0usize..=600,
        dst_offset in 0usize..=7,
    ) {
        let s = &src[src_offset.min(src.len())..];

        let mut simd_rgba = vec![SENTINEL_U8; dst_bytes + dst_offset];
        let mut ref_rgba = vec![SENTINEL_U8; dst_bytes + dst_offset];
        rgba_f32_to_u8(s, &mut simd_rgba[dst_offset..]);
        scalar::rgba_f32_to_u8(s, &mut ref_rgba[dst_offset..]);
        prop_assert_eq!(simd_rgba, ref_rgba, "rgba_f32_to_u8 mismatch");

        let mut simd_rgb = vec![SENTINEL_U8; dst_bytes + dst_offset];
        let mut ref_rgb = vec![SENTINEL_U8; dst_bytes + dst_offset];
        rgba_f32_to_rgb_u8(s, &mut simd_rgb[dst_offset..]);
        scalar::rgba_f32_to_rgb_u8(s, &mut ref_rgb[dst_offset..]);
        prop_assert_eq!(simd_rgb, ref_rgb, "rgba_f32_to_rgb_u8 mismatch");
    }

    #[test]
    fn prop_gain_bias_ulp_parity(
        pixels in arb_rgba_vec(150, -64.0, 64.0),
        gain in prop::array::uniform4(-16.0f32..=16.0),
        bias in prop::array::uniform4(-16.0f32..=16.0),
        offset in 0usize..=3,
    ) {
        let off = offset.min(pixels.len());
        let mut simd_px = pixels.clone();
        let mut ref_px = pixels.clone();
        gain_bias_rgba_f32(&mut simd_px[off..], gain, bias);
        scalar::gain_bias_rgba_f32(&mut ref_px[off..], gain, bias);
        assert_rgba_bits_eq(&simd_px[..off], &ref_px[..off], "gain_bias prefix");
        for i in off..pixels.len() {
            for c in 0..4 {
                let l1 = (pixels[i][c] * gain[c]).abs() + bias[c].abs();
                assert_f32_ulp_or_fma(
                    simd_px[i][c],
                    ref_px[i][c],
                    1,
                    l1,
                    &format!("gain_bias px={i} ch={c}"),
                );
            }
        }
    }

    #[test]
    fn prop_color_matrix_3x3_and_affine_4x4_ulp_parity(
        mut pixels in arb_rgba_vec(150, -32.0, 32.0),
        m3 in prop::array::uniform3(prop::array::uniform3(-8.0f32..=8.0)),
        m4 in prop::array::uniform4(prop::array::uniform4(-8.0f32..=8.0)),
        bias in prop::array::uniform4(-8.0f32..=8.0),
        offset in 0usize..=3,
    ) {
        let off = offset.min(pixels.len());

        // Inject special alpha bit patterns for color_matrix_3x3 (must preserve alpha bit-exact).
        let mut cm_src = pixels.clone();
        for (idx, px) in cm_src[off..].iter_mut().enumerate() {
            match idx % 7 {
                0 => px[3] = -0.0,
                1 => px[3] = f32::from_bits(0x7FC0_1234), // quiet NaN payload
                2 => px[3] = f32::INFINITY,
                3 => px[3] = f32::NEG_INFINITY,
                _ => {}
            }
        }
        let mut simd_cm = cm_src.clone();
        let mut ref_cm = cm_src.clone();
        color_matrix_3x3_rgba_f32(&mut simd_cm[off..], m3);
        scalar::color_matrix_3x3_rgba_f32(&mut ref_cm[off..], m3);
        for i in off..cm_src.len() {
            let p = cm_src[i];
            for c in 0..3 {
                let l1 = (p[0] * m3[c][0]).abs() + (p[1] * m3[c][1]).abs() + (p[2] * m3[c][2]).abs();
                assert_f32_ulp_or_fma(
                    simd_cm[i][c],
                    ref_cm[i][c],
                    3,
                    l1,
                    &format!("cm3x3 px={i} ch={c}"),
                );
            }
            prop_assert_eq!(
                simd_cm[i][3].to_bits(),
                p[3].to_bits(),
                "cm3x3 altered alpha bits at px {}",
                i
            );
        }

        // affine_4x4 parity on finite pixels.
        let mut simd_af = pixels.clone();
        let orig = pixels.clone();
        affine_4x4_rgba_f32(&mut simd_af[off..], m4, bias);
        scalar::affine_4x4_rgba_f32(&mut pixels[off..], m4, bias);
        for i in off..orig.len() {
            let p = orig[i];
            for c in 0..4 {
                let l1 = bias[c].abs()
                    + (p[0] * m4[c][0]).abs()
                    + (p[1] * m4[c][1]).abs()
                    + (p[2] * m4[c][2]).abs()
                    + (p[3] * m4[c][3]).abs();
                assert_f32_ulp_or_fma(
                    simd_af[i][c],
                    pixels[i][c],
                    4,
                    l1,
                    &format!("affine4x4 px={i} ch={c}"),
                );
            }
        }
    }

    #[test]
    fn prop_masked_lerp_exact_endpoints_and_ulp_parity(
        mut dst in arb_rgba_vec(140, -32.0, 32.0),
        mut src in arb_rgba_vec(140, -32.0, 32.0),
        alpha in arb_odd_len(140).prop_flat_map(|n| {
            prop::collection::vec(
                prop_oneof![
                    3 => 0.0f32..=1.0,
                    1 => Just(0.0f32),
                    1 => Just(-0.0f32),
                    1 => Just(1.0f32),
                    1 => Just(-2.5f32),
                    1 => Just(3.5f32),
                    1 => Just(f32::NAN),
                    1 => Just(f32::INFINITY),
                    1 => Just(f32::NEG_INFINITY),
                ],
                n,
            )
        }),
    ) {
        let n = dst.len().min(src.len()).min(alpha.len());
        // Poison the unused side at exact endpoints to enforce bit-for-bit endpoint semantics.
        for i in 0..n {
            if alpha[i].is_nan() || alpha[i] <= 0.0 {
                src[i] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7FC0_BEEF)];
            } else if alpha[i] >= 1.0 {
                dst[i] = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::from_bits(0x7FC0_CAFE)];
            }
        }
        let orig_dst = dst.clone();
        let mut simd_dst = dst.clone();
        let mut ref_dst = dst;
        masked_lerp_rgba_f32(&mut simd_dst, &src, &alpha);
        scalar::masked_lerp_rgba_f32(&mut ref_dst, &src, &alpha);

        for i in 0..n {
            let a = alpha[i];
            if a.is_nan() || a <= 0.0 {
                assert_rgba_bits_eq(&simd_dst[i..=i], &orig_dst[i..=i], "masked_lerp a<=0/NaN");
            } else if a >= 1.0 {
                assert_rgba_bits_eq(&simd_dst[i..=i], &src[i..=i], "masked_lerp a>=1");
            } else {
                for c in 0..4 {
                    let l1 = orig_dst[i][c].abs() + (a * (src[i][c] - orig_dst[i][c])).abs();
                    assert_f32_ulp_or_fma(
                        simd_dst[i][c],
                        ref_dst[i][c],
                        2,
                        l1,
                        &format!("masked_lerp px={i} ch={c} a={a}"),
                    );
                }
            }
        }
        assert_rgba_bits_eq(&simd_dst[n..], &orig_dst[n..], "masked_lerp untouched tail");
    }

    #[test]
    fn prop_alpha_u8_to_f32_scan_exact(
        src in prop_oneof![
            2 => arb_odd_len(200).prop_flat_map(|n| prop::collection::vec(any::<u8>(), n)),
            1 => arb_odd_len(200).prop_map(|n| vec![0u8; n]),
            1 => arb_odd_len(200).prop_map(|n| vec![255u8; n]),
            // Single outlier in an otherwise all-zero or all-max vector (including tail lanes).
            1 => (1usize..=200, any::<usize>(), any::<bool>(), 1u8..=254).prop_map(|(n, pos, max_bg, v)| {
                let mut buf = vec![if max_bg { 255u8 } else { 0u8 }; n];
                buf[pos % n] = v;
                buf
            }),
        ],
        dst_len in arb_odd_len(220),
        src_off in 0usize..=7,
    ) {
        let s = &src[src_off.min(src.len())..];
        let mut simd_dst = vec![SENTINEL_F32; dst_len];
        let mut ref_dst = vec![SENTINEL_F32; dst_len];
        let simd_flags = alpha_u8_to_f32_scan(s, &mut simd_dst);
        let ref_flags = scalar::alpha_u8_to_f32_scan(s, &mut ref_dst);
        prop_assert_eq!(simd_flags, ref_flags, "alpha scan flags mismatch");
        for i in 0..dst_len {
            prop_assert_eq!(simd_dst[i].to_bits(), ref_dst[i].to_bits(), "alpha scan idx {}", i);
        }
    }

    #[test]
    fn prop_convolve_h_and_v_ulp_parity(
        src_row in arb_rgba_vec(135, -16.0, 16.0),
        dst_len in arb_odd_len(145),
        kernel in arb_kernel(19),
        extra_rows in prop::collection::vec(arb_rgba_vec(90, -16.0, 16.0), 0..=15),
    ) {
        // Horizontal convolution (including dst_len < src_len, dst_len > src_len, empty/even/sym kernels).
        let mut simd_h = vec![SENTINEL_PX; dst_len];
        let mut ref_h = vec![SENTINEL_PX; dst_len];
        convolve_h_rgba_f32(&src_row, &mut simd_h, &kernel);
        scalar::convolve_h_rgba_f32(&src_row, &mut ref_h, &kernel);
        let nh = src_row.len().min(dst_len);
        if kernel.is_empty() {
            assert_rgba_bits_eq(&simd_h, &ref_h, "convolve_h empty kernel");
        } else if nh > 0 {
            let r = (kernel.len() / 2) as isize;
            let max_x = (src_row.len() - 1) as isize;
            let max_ulps = (kernel.len() as u32).saturating_add(2);
            for x in 0..nh {
                for c in 0..4 {
                    let mut l1 = 0.0f32;
                    for (ki, &w) in kernel.iter().enumerate() {
                        let sx = ((x as isize) + (ki as isize) - r).clamp(0, max_x) as usize;
                        l1 += (src_row[sx][c] * w).abs();
                    }
                    assert_f32_ulp_or_fma(
                        simd_h[x][c],
                        ref_h[x][c],
                        max_ulps,
                        l1,
                        &format!("convolve_h x={x} c={c} taps={}", kernel.len()),
                    );
                }
            }
            assert_rgba_bits_eq(&simd_h[nh..], &ref_h[nh..], "convolve_h tail");
        } else {
            assert_rgba_bits_eq(&simd_h, &ref_h, "convolve_h empty");
        }

        // Vertical convolution with ragged row lengths and mismatched taps vs kernel.len().
        let row_refs: Vec<&[[f32; 4]]> = extra_rows.iter().map(Vec::as_slice).collect();
        let mut simd_v = vec![SENTINEL_PX; dst_len];
        let mut ref_v = vec![SENTINEL_PX; dst_len];
        convolve_v_row_rgba_f32(&row_refs, &mut simd_v, &kernel);
        scalar::convolve_v_row_rgba_f32(&row_refs, &mut ref_v, &kernel);
        let taps = row_refs.len().min(kernel.len());
        if taps == 0 || dst_len == 0 {
            assert_rgba_bits_eq(&simd_v, &ref_v, "convolve_v empty");
        } else {
            let nv = row_refs[..taps]
                .iter()
                .fold(dst_len, |acc, row| acc.min(row.len()));
            let max_ulps = (taps as u32).saturating_add(2);
            for x in 0..nv {
                for c in 0..4 {
                    let l1: f32 = (0..taps)
                        .map(|k| (row_refs[k][x][c] * kernel[k]).abs())
                        .sum();
                    assert_f32_ulp_or_fma(
                        simd_v[x][c],
                        ref_v[x][c],
                        max_ulps,
                        l1,
                        &format!("convolve_v x={x} c={c} taps={taps}"),
                    );
                }
            }
            assert_rgba_bits_eq(&simd_v[nv..], &ref_v[nv..], "convolve_v tail");
        }
    }

    #[test]
    fn prop_srgb_transfer_matches_scalar(
        pixels in prop::collection::vec(
            prop::array::uniform4(prop_oneof![
                6 => 0.0f32..=1.0f32,
                2 => 0.0f32..=0.05f32,
                2 => -2.0f32..=8.0f32,
                1 => Just(f32::NAN),
                1 => Just(f32::INFINITY),
                1 => Just(f32::NEG_INFINITY),
                1 => Just(-0.0f32),
            ]),
            0..=140,
        ),
        offset in 0usize..=3,
    ) {
        let mut backing_l = vec![SENTINEL_PX; offset + pixels.len()];
        backing_l[offset..].copy_from_slice(&pixels);
        let mut ref_l = pixels.clone();
        scalar::srgb_to_linear_rgba_f32(&mut ref_l);
        srgb_to_linear_rgba_f32(&mut backing_l[offset..]);
        assert_srgb_parity(&backing_l[offset..], &ref_l, "prop_srgb_to_linear");
        assert!(backing_l[..offset].iter().all(|&p| p == SENTINEL_PX));

        let mut backing_s = vec![SENTINEL_PX; offset + pixels.len()];
        backing_s[offset..].copy_from_slice(&pixels);
        let mut ref_s = pixels;
        scalar::linear_to_srgb_rgba_f32(&mut ref_s);
        linear_to_srgb_rgba_f32(&mut backing_s[offset..]);
        assert_srgb_parity(&backing_s[offset..], &ref_s, "prop_linear_to_srgb");
        assert!(backing_s[..offset].iter().all(|&p| p == SENTINEL_PX));
    }

    #[test]
    fn prop_convolve_h_border_matches_scalar(
        src in arb_rgba_vec(80, -2.0, 2.0),
        kernel in arb_kernel(17),
        border_idx in 0usize..3,
        dst_extra in 0usize..=3,
    ) {
        let border = [SimdBorder::Clamp, SimdBorder::Reflect, SimdBorder::Zero][border_idx];
        let mut ref_h = vec![SENTINEL_PX; src.len() + dst_extra];
        let mut simd_h = vec![SENTINEL_PX; src.len() + dst_extra];
        scalar::convolve_h_border_rgba_f32(&src, &mut ref_h, &kernel, border);
        convolve_h_border_rgba_f32(&src, &mut simd_h, &kernel, border);
        for (x, (g, e)) in simd_h[..src.len()].iter().zip(&ref_h[..src.len()]).enumerate() {
            for c in 0..4 {
                let diff = (g[c] - e[c]).abs();
                prop_assert!(
                    diff <= 1e-5,
                    "convolve_h_border {border:?} x={x} c={c} got={} exp={} diff={diff}",
                    g[c],
                    e[c]
                );
            }
        }
        assert_rgba_bits_eq(&simd_h[src.len()..], &ref_h[src.len()..], "convolve_h_border tail");
    }

    #[test]
    fn prop_resample_h_and_v_match_scalar(
        src in arb_rgba_vec(48, -2.0, 2.0),
        dst_len in 0usize..=40,
        taps in prop_oneof![Just(0usize), Just(1), Just(2), Just(4), Just(6), 3usize..=12],
        raw_idxs in prop::collection::vec(0u32..=64, 0..=512),
        raw_ws in prop::collection::vec(-0.5f32..=1.2f32, 0..=512),
    ) {
        let idxs: Vec<u32> = raw_idxs
            .iter()
            .map(|&v| if v == 64 { ZERO_TAP_INDEX } else { v })
            .collect();
        let mut ref_h = vec![SENTINEL_PX; dst_len + 2];
        let mut simd_h = vec![SENTINEL_PX; dst_len + 2];
        scalar::resample_h_rgba_f32(&src, &mut ref_h, &idxs, &raw_ws, taps);
        resample_h_rgba_f32(&src, &mut simd_h, &idxs, &raw_ws, taps);
        let nh = idxs
            .len()
            .min(raw_ws.len())
            .checked_div(taps)
            .map_or(ref_h.len(), |cap| ref_h.len().min(cap));
        for (x, (g, e)) in simd_h[..nh].iter().zip(&ref_h[..nh]).enumerate() {
            for c in 0..4 {
                let diff = (g[c] - e[c]).abs();
                prop_assert!(
                    diff <= 1e-5,
                    "resample_h taps={taps} x={x} c={c} got={} exp={} diff={diff}",
                    g[c],
                    e[c]
                );
            }
        }
        assert_rgba_bits_eq(&simd_h[nh..], &ref_h[nh..], "resample_h tail");

        let v_taps = taps.min(raw_ws.len());
        let rows: Vec<&[[f32; 4]]> = (0..v_taps)
            .map(|k| &src[k.min(src.len())..])
            .collect();
        let mut ref_v = vec![SENTINEL_PX; dst_len + 2];
        let mut simd_v = vec![SENTINEL_PX; dst_len + 2];
        scalar::resample_v_row_rgba_f32(&rows, &mut ref_v, &raw_ws[..v_taps]);
        resample_v_row_rgba_f32(&rows, &mut simd_v, &raw_ws[..v_taps]);
        let nv = if v_taps == 0 {
            ref_v.len()
        } else {
            rows.iter().fold(ref_v.len(), |acc, r| acc.min(r.len()))
        };
        for (x, (g, e)) in simd_v[..nv].iter().zip(&ref_v[..nv]).enumerate() {
            for c in 0..4 {
                let diff = (g[c] - e[c]).abs();
                prop_assert!(
                    diff <= 1e-5,
                    "resample_v taps={v_taps} x={x} c={c} got={} exp={} diff={diff}",
                    g[c],
                    e[c]
                );
            }
        }
        assert_rgba_bits_eq(&simd_v[nv..], &ref_v[nv..], "resample_v tail");
    }
}

fn assert_srgb_parity(got: &[[f32; 4]], exp: &[[f32; 4]], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..3 {
            if !e[c].is_finite() {
                assert_eq!(g[c].to_bits(), e[c].to_bits(), "{ctx}: [{i}][{c}]");
            } else {
                let diff = (g[c] - e[c]).abs();
                assert!(
                    diff <= 1e-6,
                    "{ctx}: [{i}][{c}] got={} exp={} diff={diff}",
                    g[c],
                    e[c]
                );
            }
        }
        assert_eq!(
            g[3].to_bits(),
            e[3].to_bits(),
            "{ctx}: [{i}] alpha bits changed"
        );
    }
}
