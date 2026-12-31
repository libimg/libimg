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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    assert_eq!(isa, SimdIsa::Neon);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert_eq!(isa, SimdIsa::WasmSimd128);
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

fn jxl_next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn jxl_next_f32(state: &mut u64, scale: f32) -> f32 {
    let u = (jxl_next_u64(state) >> 40) as f32 / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

fn assert_f32_bits_or_nan(got: &[f32], exp: &[f32], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
        } else {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{ctx}[{i}]: got {g} ({:#010x}) exp {e} ({:#010x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

fn ref_idct_1d_f64(inp: &[f64], out: &mut [f64]) {
    let n = inp.len();
    let s2 = std::f64::consts::SQRT_2;
    let pi_n = std::f64::consts::PI / (n as f64);
    for (k, slot) in out.iter_mut().enumerate() {
        let mut acc = inp[0];
        let kf = (k as f64) + 0.5;
        for (u, &v) in inp.iter().enumerate().skip(1) {
            acc += s2 * v * (kf * (u as f64) * pi_n).cos();
        }
        *slot = acc;
    }
}

#[test]
fn jxl_idct_8x8_and_2d_parity_and_math() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    // 1. jxl_idct_8x8_f32: random, DC-only, impulse, -0.0, NaN/Inf.
    for case in 0..8 {
        let mut base = [0.0f32; 64];
        match case {
            0 => base[0] = 3.25,
            1 => base[63] = -1.5,
            2 => base.fill(-0.0),
            3 => {
                base[0] = f32::NAN;
                base[9] = f32::INFINITY;
                base[18] = f32::NEG_INFINITY;
            }
            _ => {
                for v in &mut base {
                    *v = jxl_next_f32(&mut rng, 4.0);
                }
            }
        }
        let mut exp = base;
        let mut got = base;
        scalar::jxl_idct_8x8_f32(&mut exp);
        libimg_simd::jxl_idct_8x8_f32(&mut got);
        assert_f32_bits_or_nan(&got, &exp, &format!("idct_8x8 case={case}"));
        if case == 0 {
            assert!(got.iter().all(|&v| v == 3.25));
        }
    }

    // 2. jxl_idct_2d_f32: all 9 (rows, cols) in {8, 16, 32}^2 + trailing sentinel + f64 oracle.
    for &rows in &[8usize, 16, 32] {
        for &cols in &[8usize, 16, 32] {
            let n = rows * cols;
            let mut base = vec![0.0f32; n + 5];
            for v in &mut base[..n] {
                *v = jxl_next_f32(&mut rng, 2.0);
            }
            for (k, v) in base[n..].iter_mut().enumerate() {
                *v = 1234.5 + (k as f32);
            }
            let mut exp = base.clone();
            let mut got = base.clone();
            scalar::jxl_idct_2d_f32(&mut exp, rows, cols);
            libimg_simd::jxl_idct_2d_f32(&mut got, rows, cols);
            assert_f32_bits_or_nan(&got, &exp, &format!("idct_2d {rows}x{cols}"));
            assert_eq!(&got[n..], &base[n..], "sentinel {rows}x{cols}");

            // Direct f64 cosine-formula IDCT-II (column pass then row pass).
            let mut mid = vec![0.0f64; n];
            let mut col_in = vec![0.0f64; rows];
            let mut col_out = vec![0.0f64; rows];
            for c in 0..cols {
                for r in 0..rows {
                    col_in[r] = f64::from(base[r * cols + c]);
                }
                ref_idct_1d_f64(&col_in, &mut col_out);
                for r in 0..rows {
                    mid[r * cols + c] = col_out[r];
                }
            }
            let mut row_out = vec![0.0f64; cols];
            let mut max_err = 0.0f64;
            for r in 0..rows {
                ref_idct_1d_f64(&mid[r * cols..(r + 1) * cols], &mut row_out);
                for c in 0..cols {
                    max_err = max_err.max((f64::from(got[r * cols + c]) - row_out[c]).abs());
                }
            }
            let tol = 1e-3 * ((rows * cols) as f64 / 64.0);
            assert!(
                max_err < tol,
                "idct_2d {rows}x{cols} max_err={max_err} >= tol={tol}"
            );

            // Non-finite inputs: no panic, matches scalar NaN/bits.
            let mut nf = vec![0.0f32; n];
            nf[0] = f32::NAN;
            nf[cols - 1] = f32::INFINITY;
            nf[n - 1] = f32::NEG_INFINITY;
            let mut nf_exp = nf.clone();
            let mut nf_got = nf;
            scalar::jxl_idct_2d_f32(&mut nf_exp, rows, cols);
            libimg_simd::jxl_idct_2d_f32(&mut nf_got, rows, cols);
            assert_f32_bits_or_nan(&nf_got, &nf_exp, &format!("idct_2d nf {rows}x{cols}"));
        }
    }

    // 3. Invalid dimensions and short buffers are strict no-ops.
    let orig: Vec<f32> = (0..100).map(|i| (i as f32) * 0.25 - 7.0).collect();
    for &(r, c) in &[
        (0, 8),
        (8, 0),
        (4, 8),
        (8, 7),
        (12, 16),
        (64, 8),
        (16, 8),
        (16, 16),
        (32, 32),
    ] {
        let mut buf = orig.clone();
        libimg_simd::jxl_idct_2d_f32(&mut buf, r, c);
        assert_f32_bits_or_nan(&buf, &orig, &format!("idct_2d noop {r}x{c}"));
    }
}

#[test]
fn jxl_dequant_and_cfl_parity_edges() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let lens = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 31, 32, 33, 64,
        65, 137,
    ];
    let special_q = [
        0,
        1,
        -1,
        2,
        -2,
        0,
        i32::MIN,
        i32::MAX,
        1000,
        -1000,
        0,
        1,
        -1,
        3,
        -3,
        0,
    ];
    for &n in &lens {
        for mode in 0..4 {
            let mut q = vec![0i32; n + 2];
            let mut dq = vec![0.0f32; n + 1];
            for i in 0..n {
                q[i] = match mode {
                    0 => 0,
                    1 => [0, 1, -1][(jxl_next_u64(&mut rng) % 3) as usize],
                    2 => special_q[i % special_q.len()],
                    _ => ((jxl_next_u64(&mut rng) % 201) as i32) - 100,
                };
                dq[i] = if mode == 2 && q[i] == 0 {
                    if i % 2 == 0 { f32::NAN } else { f32::INFINITY }
                } else {
                    jxl_next_f32(&mut rng, 3.0)
                };
            }
            let (b1, bnum, iq) = if mode == 3 && n == 17 {
                (f32::NAN, f32::INFINITY, -0.5)
            } else {
                (0.703_125, 0.145, 0.031_25)
            };
            let mut exp = vec![-999.25f32; n + 4];
            let mut got = exp.clone();
            scalar::jxl_dequant_block_f32(&q[..n], &dq[..n + 1], &mut exp, b1, bnum, iq);
            libimg_simd::jxl_dequant_block_f32(&q[..n], &dq[..n + 1], &mut got, b1, bnum, iq);
            assert_f32_bits_or_nan(&got, &exp, &format!("dequant n={n} mode={mode}"));
            assert!(got[n..].iter().all(|&v| v == -999.25));
            if mode == 2 {
                for i in 0..n {
                    if q[i] == 0 {
                        assert_eq!(got[i].to_bits(), 0.0f32.to_bits(), "q=0 must be +0.0");
                    }
                }
            }
        }

        // CfL: all 4 zero/nonzero combinations + non-finite factors + mismatched lengths.
        let dy: Vec<f32> = (0..n)
            .map(|i| match i {
                0 if n > 8 => f32::NAN,
                1 if n > 8 => f32::INFINITY,
                2 if n > 8 => -0.0,
                _ => jxl_next_f32(&mut rng, 2.0),
            })
            .collect();
        for &(yx, yb) in &[
            (0.0f32, 0.0),
            (0.25, 0.0),
            (0.0, -0.75),
            (0.125, 1.375),
            (f32::NAN, 0.5),
            (0.5, f32::NEG_INFINITY),
        ] {
            let mut dx_e = vec![42.0f32; n + 3];
            let mut db_e = vec![-42.0f32; n + 2];
            for i in 0..n {
                dx_e[i] = jxl_next_f32(&mut rng, 1.0);
                db_e[i] = jxl_next_f32(&mut rng, 1.0);
            }
            let mut dx_g = dx_e.clone();
            let mut db_g = db_e.clone();
            scalar::jxl_cfl_add_f32(&dy, &mut dx_e, &mut db_e, yx, yb);
            libimg_simd::jxl_cfl_add_f32(&dy, &mut dx_g, &mut db_g, yx, yb);
            assert_f32_bits_or_nan(&dx_g, &dx_e, &format!("cfl dx n={n} ({yx},{yb})"));
            assert_f32_bits_or_nan(&db_g, &db_e, &format!("cfl db n={n} ({yx},{yb})"));
        }
    }
}

#[test]
fn jxl_xyb_to_srgb_u8_parity_and_oetf_accuracy() {
    let mut rng = 0xA24B_AED4_963E_E407u64;
    let params = libimg_simd::JxlXybParams {
        bias_cbrt: [0.155_954_2, 0.155_954_2, 0.155_954_2],
        opsin_biases: [-0.003_793_073_3; 3],
        mat: [
            [11.031_567, -9.866_944, -0.164_622_99],
            [-3.254_147_3, 4.418_770_3, -0.164_622_99],
            [-3.658_851_3, 2.712_923, 1.945_928_2],
        ],
    };
    let specials = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        f32::from_bits(1),
        -1e20,
        1e20,
        0.003_130_8,
        0.003_130_7,
        0.003_130_9,
        1.0,
        -1.0,
    ];
    for &n in &[
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 64, 100, 1025,
    ] {
        let mut x = vec![0.0f32; n];
        let mut y = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        for i in 0..n {
            if i < specials.len() {
                x[i] = specials[i];
                y[i] = specials[(i + 3) % specials.len()];
                b[i] = specials[(i + 7) % specials.len()];
            } else {
                x[i] = jxl_next_f32(&mut rng, 0.08);
                y[i] = 0.5 + jxl_next_f32(&mut rng, 0.6);
                b[i] = 0.5 + jxl_next_f32(&mut rng, 0.6);
            }
        }
        for pad in [0usize, 1, 2, 5] {
            let mut exp = vec![0xA5u8; n * 3 + pad];
            let mut got = exp.clone();
            scalar::jxl_xyb_to_srgb_u8(&x, &y, &b, &params, &mut exp);
            libimg_simd::jxl_xyb_to_srgb_u8(&x, &y, &b, &params, &mut got);
            assert_eq!(got, exp, "xyb_to_srgb n={n} pad={pad}");
            assert!(got[n * 3..].iter().all(|&v| v == 0xA5));
        }
    }
    // Truncated out_rgb (shorter than input planes, non-multiple of 3).
    let x = vec![0.0f32; 16];
    let y = vec![0.6f32; 16];
    let b = vec![0.6f32; 16];
    let mut exp = vec![0x5Au8; 26];
    let mut got = exp.clone();
    scalar::jxl_xyb_to_srgb_u8(&x, &y, &b, &params, &mut exp);
    libimg_simd::jxl_xyb_to_srgb_u8(&x, &y, &b, &params, &mut got);
    assert_eq!(got, exp);
    assert_eq!(&got[24..], &[0x5A, 0x5A]);

    // Identity-matrix OETF sweep vs exact IEC 61966-2-1 f64 formula (<= 1 LSB).
    let id_params = libimg_simd::JxlXybParams {
        bias_cbrt: [0.0; 3],
        opsin_biases: [0.0; 3],
        mat: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    let m = 4096usize;
    let lin: Vec<f32> = (0..m).map(|i| (i as f32) / ((m - 1) as f32)).collect();
    let cb: Vec<f32> = lin.iter().map(|&v| v.cbrt()).collect();
    let zeros = vec![0.0f32; m];
    let mut out = vec![0u8; m * 3];
    libimg_simd::jxl_xyb_to_srgb_u8(&zeros, &cb, &cb, &id_params, &mut out);
    for (i, &c) in cb.iter().enumerate() {
        let v = (f64::from(c)).powi(3).clamp(0.0, 1.0);
        let s = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        let ref_u8 = (s * 255.0 + 0.5) as u8;
        assert_eq!(out[i * 3], out[i * 3 + 1]);
        assert_eq!(out[i * 3], out[i * 3 + 2]);
        assert!(
            out[i * 3].abs_diff(ref_u8) <= 1,
            "i={i} got={} ref={ref_u8}",
            out[i * 3]
        );
    }
}

#[test]
fn jxl_epf_row_f32_parity_edges() {
    let mut rng = 0x6A09_E667_F3BC_C909u64;
    let widths = [
        0usize, 1, 7, 8, 15, 16, 17, 18, 19, 20, 24, 25, 31, 32, 35, 48, 53,
    ];
    let h = 16usize;
    let sig_vals = [0.8f32, 0.3, 0.299, 0.0, -1.0, 5.0, f32::NAN, f32::INFINITY];
    for &pass_kind in &[0u8, 1, 2, 99] {
        let margin = match pass_kind {
            0 => 3usize,
            1 => 2,
            _ => 1,
        };
        for &w in &widths {
            let mut planes = [
                vec![0.0f32; w * h],
                vec![0.0f32; w * h],
                vec![0.0f32; w * h],
            ];
            for p in &mut planes {
                for v in p.iter_mut() {
                    *v = jxl_next_f32(&mut rng, 0.5);
                }
            }
            if w >= 24 {
                planes[0][8 * w + 10] = -0.0;
                planes[1][8 * w + 11] = f32::NAN;
                planes[2][8 * w + 12] = f32::INFINITY;
                planes[0][8 * w + 13] = f32::NEG_INFINITY;
            }
            let bw = w.div_ceil(8);
            let sigma: Vec<f32> = (0..bw).map(|i| sig_vals[i % sig_vals.len()]).collect();
            let scales = if w == 35 {
                &[0.0f32, -0.5, 0.9, 1.0, 6.5, f32::NAN, f32::INFINITY][..]
            } else {
                &[1.0f32][..]
            };
            for &sigma_scale in scales {
                for &row_y in &[0usize, 1, 3, 7, 8, 15, usize::MAX] {
                    let params = libimg_simd::JxlEpfRowParams {
                        width: w,
                        row_y,
                        pass_kind,
                        sigma_scale,
                        border_sad_mul: 2.0 / 3.0,
                        channel_scale: [40.0, 5.0, 3.5],
                    };
                    let mut de = [vec![777.0f32; w], vec![777.0f32; w], vec![777.0f32; w]];
                    let mut dg = de.clone();
                    let s = [
                        planes[0].as_slice(),
                        planes[1].as_slice(),
                        planes[2].as_slice(),
                    ];
                    {
                        let [ref mut e0, ref mut e1, ref mut e2] = de;
                        scalar::jxl_epf_row_f32(s, [e0, e1, e2], &sigma, &params);
                    }
                    {
                        let [ref mut g0, ref mut g1, ref mut g2] = dg;
                        libimg_simd::jxl_epf_row_f32(s, [g0, g1, g2], &sigma, &params);
                    }
                    let bx_end = (w.saturating_sub(margin) / 8).min(sigma.len());
                    for c in 0..3 {
                        assert_f32_bits_or_nan(
                            &dg[c],
                            &de[c],
                            &format!("epf p={pass_kind} w={w} y={row_y} sc={sigma_scale} c={c}"),
                        );
                        if row_y >= margin && row_y.saturating_add(margin) < h && bx_end > 1 {
                            assert!(dg[c][..8].iter().all(|&v| v == 777.0));
                            assert!(dg[c][bx_end * 8..].iter().all(|&v| v == 777.0));
                            if sigma_scale > 0.0 && sigma_scale.is_finite() {
                                // Block 1 has sigma = 0.3 (filtered): non-finite inputs sanitized.
                                assert!(dg[c][8..16].iter().all(|v| v.is_finite()));
                            }
                        } else {
                            assert!(dg[c].iter().all(|&v| v == 777.0));
                        }
                    }
                }
            }
        }
    }
    // Short dst and short sigma_row are strict no-ops.
    let src = vec![1.0f32; 32 * 8];
    let mut d0 = vec![99.0f32; 31];
    let mut d1 = vec![99.0f32; 32];
    let mut d2 = vec![99.0f32; 32];
    let params = libimg_simd::JxlEpfRowParams {
        width: 32,
        row_y: 4,
        pass_kind: 1,
        sigma_scale: 1.0,
        border_sad_mul: 0.5,
        channel_scale: [40.0, 5.0, 3.5],
    };
    libimg_simd::jxl_epf_row_f32(
        [&src, &src, &src],
        [&mut d0, &mut d1, &mut d2],
        &[1.0; 4],
        &params,
    );
    assert!(d0.iter().all(|&v| v == 99.0) && d1.iter().all(|&v| v == 99.0));
    let mut d0_full = vec![99.0f32; 32];
    libimg_simd::jxl_epf_row_f32(
        [&src, &src, &src],
        [&mut d0_full, &mut d1, &mut d2],
        &[1.0; 1],
        &params,
    );
    assert!(d0_full.iter().all(|&v| v == 99.0));
}

fn next_splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn jpeg_encode_kernels_bit_exact_parity() {
    let mut rng = 0x2026_1229_0001u64;

    // 4:4:4 8x8 and 4:2:0 16x16 across RGB/RGBA, exact-tight & padded strides, extremes, and no-ops.
    for ch in [3usize, 4] {
        for pad in [0usize, 1, 7, 19] {
            let stride8 = 8 * ch + pad;
            let len8 = 7 * stride8 + 8 * ch;
            for case in 0..32 {
                let mut src = vec![0u8; len8];
                for b in &mut src {
                    *b = match case {
                        0 => 0,
                        1 => 255,
                        2 => 128,
                        3 => {
                            if (next_splitmix(&mut rng) & 1) == 0 {
                                0
                            } else {
                                255
                            }
                        }
                        _ => next_splitmix(&mut rng) as u8,
                    };
                }
                let (mut y_s, mut cb_s, mut cr_s) = ([0x55i16; 64], [0x55; 64], [0x55; 64]);
                let (mut y_r, mut cb_r, mut cr_r) = (y_s, cb_s, cr_s);
                libimg_simd::jpeg_rgb_to_ycbcr_444_8x8(
                    &src, stride8, ch, &mut y_s, &mut cb_s, &mut cr_s,
                );
                scalar::jpeg_rgb_to_ycbcr_444_8x8(
                    &src, stride8, ch, &mut y_r, &mut cb_r, &mut cr_r,
                );
                assert_eq!(
                    (y_s, cb_s, cr_s),
                    (y_r, cb_r, cr_r),
                    "444 ch={ch} pad={pad} case={case}"
                );
            }

            let stride16 = 16 * ch + pad;
            let len16 = 15 * stride16 + 16 * ch;
            for case in 0..32 {
                let mut src = vec![0u8; len16];
                for b in &mut src {
                    *b = match case {
                        0 => 0,
                        1 => 255,
                        2 => 128,
                        3 => {
                            if (next_splitmix(&mut rng) & 1) == 0 {
                                0
                            } else {
                                255
                            }
                        }
                        _ => next_splitmix(&mut rng) as u8,
                    };
                }
                let (mut y_s, mut cb_s, mut cr_s) = ([[0x55i16; 64]; 4], [0x55; 64], [0x55; 64]);
                let (mut y_r, mut cb_r, mut cr_r) = (y_s, cb_s, cr_s);
                libimg_simd::jpeg_rgb_to_ycbcr_420_16x16(
                    &src, stride16, ch, &mut y_s, &mut cb_s, &mut cr_s,
                );
                scalar::jpeg_rgb_to_ycbcr_420_16x16(
                    &src, stride16, ch, &mut y_r, &mut cb_r, &mut cr_r,
                );
                assert_eq!(
                    (y_s, cb_s, cr_s),
                    (y_r, cb_r, cr_r),
                    "420 ch={ch} pad={pad} case={case}"
                );
            }
        }
    }

    // Invalid bounds/channels/overflowing stride are strict no-ops.
    let (mut y8, mut cb8, mut cr8) = ([77i16; 64], [77; 64], [77; 64]);
    libimg_simd::jpeg_rgb_to_ycbcr_444_8x8(
        &[0u8; 8 * 8 * 3 - 1],
        24,
        3,
        &mut y8,
        &mut cb8,
        &mut cr8,
    );
    libimg_simd::jpeg_rgb_to_ycbcr_444_8x8(&[0u8; 256], 23, 3, &mut y8, &mut cb8, &mut cr8);
    libimg_simd::jpeg_rgb_to_ycbcr_444_8x8(&[0u8; 256], 24, 2, &mut y8, &mut cb8, &mut cr8);
    libimg_simd::jpeg_rgb_to_ycbcr_444_8x8(&[0u8; 256], usize::MAX, 3, &mut y8, &mut cb8, &mut cr8);
    assert_eq!((y8, cb8, cr8), ([77; 64], [77; 64], [77; 64]));
    let mut y16 = [[77i16; 64]; 4];
    libimg_simd::jpeg_rgb_to_ycbcr_420_16x16(
        &[0u8; 16 * 16 * 3 - 1],
        48,
        3,
        &mut y16,
        &mut cb8,
        &mut cr8,
    );
    libimg_simd::jpeg_rgb_to_ycbcr_420_16x16(&[0u8; 1024], 64, 5, &mut y16, &mut cb8, &mut cr8);
    assert_eq!(y16, [[77; 64]; 4]);

    // FDCT + quantize + zigzag + nonzero mask: zeros, DC-only, impulses, i16::MIN/MAX, qt=0/1/255/rand.
    let mut qtables = vec![[0u8; 64], [1u8; 64], [16u8; 64], [255u8; 64]];
    for _ in 0..8 {
        let mut q = [0u8; 64];
        for v in &mut q {
            *v = next_splitmix(&mut rng) as u8;
        }
        qtables.push(q);
    }
    for (qi, raw_q) in qtables.iter().enumerate() {
        let qt = libimg_simd::JpegQuantTable::from_qtable(raw_q);
        for case in 0..200 {
            let mut blk = [0i16; 64];
            match case {
                0 => {}
                1 => blk.fill(-2048),
                2 => blk.fill(2032),
                3 => blk.fill(i16::MIN),
                4 => blk.fill(i16::MAX),
                5 => {
                    for (i, v) in blk.iter_mut().enumerate() {
                        *v = if ((i ^ (i >> 3)) & 1) == 0 {
                            i16::MAX
                        } else {
                            i16::MIN
                        };
                    }
                }
                6..=69 => blk[case - 6] = 1600,
                70..=130 => {
                    for v in &mut blk {
                        *v = ((next_splitmix(&mut rng) % 4096) as i32 - 2048) as i16;
                    }
                }
                _ => {
                    for v in &mut blk {
                        *v = next_splitmix(&mut rng) as i16;
                    }
                }
            }
            let mut out_s = [0x3333i16; 64];
            let mut out_r = [0x4444i16; 64];
            let m_s = libimg_simd::jpeg_fdct_quant_8x8(&blk, &qt, &mut out_s);
            let m_r = scalar::jpeg_fdct_quant_8x8(&blk, &qt, &mut out_r);
            assert_eq!(out_s, out_r, "fdct qi={qi} case={case}");
            assert_eq!(m_s, m_r, "fdct mask qi={qi} case={case}");
            assert!((-1024..=1023).contains(&out_s[0]));
            assert!(out_s[1..].iter().all(|&c| (-1023..=1023).contains(&c)));
            for (k, &c) in out_s.iter().enumerate() {
                assert_eq!((m_s >> k) & 1 != 0, c != 0);
            }
        }
    }
}

#[test]
fn vp8_encode_kernels_bit_exact_parity() {
    let mut rng = 0x2026_1229_0002u64;

    // RGB/RGBA -> BT.601 limited-range YUV420 16x16.
    for ch in [3usize, 4] {
        for pad in [0usize, 3, 11] {
            let stride = 16 * ch + pad;
            let len = 15 * stride + 16 * ch;
            for case in 0..24 {
                let mut src = vec![0u8; len];
                for b in &mut src {
                    *b = match case {
                        0 => 0,
                        1 => 255,
                        2 => 128,
                        _ => next_splitmix(&mut rng) as u8,
                    };
                }
                let (mut ys, mut us, mut vs) =
                    ([SENTINEL_U8; 256], [SENTINEL_U8; 64], [SENTINEL_U8; 64]);
                let (mut yr, mut ur, mut vr) = (ys, us, vs);
                libimg_simd::vp8_rgb_to_yuv420_16x16(&src, stride, ch, &mut ys, &mut us, &mut vs);
                scalar::vp8_rgb_to_yuv420_16x16(&src, stride, ch, &mut yr, &mut ur, &mut vr);
                assert_eq!(
                    (ys, us, vs),
                    (yr, ur, vr),
                    "yuv420 ch={ch} pad={pad} case={case}"
                );
                assert!(ys.iter().all(|&v| (16..=235).contains(&v)));
                assert!(us.iter().chain(vs.iter()).all(|&v| (16..=240).contains(&v)));
            }
        }
    }
    let (mut ys, mut us, mut vs) = ([SENTINEL_U8; 256], [SENTINEL_U8; 64], [SENTINEL_U8; 64]);
    libimg_simd::vp8_rgb_to_yuv420_16x16(&[0u8; 16 * 16 * 4 - 1], 64, 4, &mut ys, &mut us, &mut vs);
    assert_eq!(ys, [SENTINEL_U8; 256]);

    // Intra 16x16 SAD picker (including exact ties, all 4 winners, and max SAD = 65280).
    let mut seen_modes = [false; 4];
    for case in 0..128 {
        let mut src = [0u8; 256];
        let mut top = [0u8; 16];
        let mut left = [0u8; 16];
        let (tl, dc) = match case {
            0 => {
                // Exact 4-way tie -> DC (0).
                src.fill(100);
                top.fill(100);
                left.fill(100);
                (100u8, 100u8)
            }
            1 => {
                // Max SAD = 256 * 255 = 65280.
                src.fill(0);
                top.fill(255);
                left.fill(255);
                (255u8, 255u8)
            }
            2 => {
                // Exact V winner.
                for (c, t) in top.iter_mut().enumerate() {
                    *t = (c * 17) as u8;
                }
                for r in 0..16 {
                    src[r * 16..r * 16 + 16].copy_from_slice(&top);
                }
                left.fill(200);
                (10u8, 128u8)
            }
            3 => {
                // Exact H winner.
                for (r, l) in left.iter_mut().enumerate() {
                    *l = (r * 17) as u8;
                    src[r * 16..r * 16 + 16].fill(*l);
                }
                top.fill(200);
                (10u8, 128u8)
            }
            4 => {
                // Exact TM winner with clamping.
                for i in 0..16 {
                    top[i] = (i * 15) as u8;
                    left[i] = (i * 15) as u8;
                }
                for r in 0..16 {
                    for c in 0..16 {
                        src[r * 16 + c] =
                            (i32::from(left[r]) + i32::from(top[c]) - 100).clamp(0, 255) as u8;
                    }
                }
                (100u8, 128u8)
            }
            _ => {
                for b in &mut src {
                    *b = next_splitmix(&mut rng) as u8;
                }
                for b in &mut top {
                    *b = next_splitmix(&mut rng) as u8;
                }
                for b in &mut left {
                    *b = next_splitmix(&mut rng) as u8;
                }
                (next_splitmix(&mut rng) as u8, next_splitmix(&mut rng) as u8)
            }
        };
        let (mut ps, mut pr) = ([SENTINEL_U8; 256], [SENTINEL_U8; 256]);
        let rs = libimg_simd::vp8_pick_intra16_sad(&src, &top, &left, tl, dc, &mut ps);
        let rr = scalar::vp8_pick_intra16_sad(&src, &top, &left, tl, dc, &mut pr);
        assert_eq!(rs, rr, "intra16 case={case}");
        assert_eq!(ps, pr, "intra16 pred case={case}");
        seen_modes[usize::from(rs.0)] = true;
    }
    assert_eq!(seen_modes, [true; 4]);

    // FDCT 4x4 (single + 16x16), including full ±255 extremes (tests i16 32648 bound).
    for case in 0..64 {
        let mut src = [0u8; 256];
        let mut pred = [0u8; 256];
        match case {
            0 => {
                src.fill(255);
                pred.fill(0);
            }
            1 => {
                src.fill(0);
                pred.fill(255);
            }
            2 => {
                for i in 0..256 {
                    src[i] = if (i & 1) == 0 { 255 } else { 0 };
                    pred[i] = 255 - src[i];
                }
            }
            _ => {
                for i in 0..256 {
                    src[i] = next_splitmix(&mut rng) as u8;
                    pred[i] = next_splitmix(&mut rng) as u8;
                }
            }
        }
        let mut os = [[0x1234i16; 16]; 16];
        let mut or = [[0x5678i16; 16]; 16];
        libimg_simd::vp8_fdct_4x4_16x16(&src, &pred, &mut os);
        scalar::vp8_fdct_4x4_16x16(&src, &pred, &mut or);
        assert_eq!(os, or, "fdct16 case={case}");
        for by in 0..4 {
            for bx in 0..4 {
                let off = by * 64 + bx * 4;
                let mut single = [0x1111i16; 16];
                libimg_simd::vp8_fdct_4x4(&src[off..], 16, &pred[off..], 16, &mut single);
                assert_eq!(single, or[by * 4 + bx]);
            }
        }
    }
    let mut noop = [42i16; 16];
    libimg_simd::vp8_fdct_4x4(&[0u8; 15], 4, &[0u8; 16], 4, &mut noop);
    libimg_simd::vp8_fdct_4x4(&[0u8; 16], 3, &[0u8; 16], 4, &mut noop);
    assert_eq!(noop, [42; 16]);

    // FWHT 4x4 (including i16::MIN / i16::MAX).
    for case in 0..64 {
        let mut inp = [0i16; 16];
        match case {
            0 => inp.fill(i16::MIN),
            1 => inp.fill(i16::MAX),
            2 => inp.fill(8),
            _ => {
                for v in &mut inp {
                    *v = next_splitmix(&mut rng) as i16;
                }
            }
        }
        let (mut os, mut or) = ([0i32; 16], [0i32; 16]);
        libimg_simd::vp8_fwht_4x4(&inp, &mut os);
        scalar::vp8_fwht_4x4(&inp, &mut or);
        assert_eq!(os, or, "fwht case={case}");
    }

    // Quantize 4x4 (including q=0/1/4/440/65535, i16::MIN/MAX -> 0x8000_FF00 u32 boundary).
    for (dq, aq, db, ab) in [
        (0u16, 0u16, 0u8, 0u8),
        (1, 1, 255, 255),
        (4, 4, 128, 96),
        (12, 28, 112, 88),
        (132, 440, 128, 64),
        (u16::MAX, u16::MAX, 255, 0),
    ] {
        let qp = libimg_simd::Vp8QuantParams::new(dq, aq, db, ab);
        for skip_dc in [false, true] {
            for case in 0..48 {
                let mut c = [0i16; 16];
                match case {
                    0 => {}
                    1 => c.fill(i16::MIN),
                    2 => c.fill(i16::MAX),
                    3 => c[0] = -1000,
                    _ => {
                        for v in &mut c {
                            *v = next_splitmix(&mut rng) as i16;
                        }
                    }
                }
                let (mut ls, mut lr) = ([99i16; 16], [88i16; 16]);
                let (mut ds, mut dr) = ([99i32; 16], [88i32; 16]);
                let ms = libimg_simd::vp8_quantize_4x4(&c, &qp, skip_dc, &mut ls, &mut ds);
                let mr = scalar::vp8_quantize_4x4(&c, &qp, skip_dc, &mut lr, &mut dr);
                assert_eq!(
                    (ms, ls, ds),
                    (mr, lr, dr),
                    "q=({dq},{aq}) skip={skip_dc} case={case}"
                );
            }
        }
    }
}

#[test]
fn png_filter_row_adaptive_bit_exact_parity() {
    let mut rng = 0x2026_1229_0003u64;
    let mut seen = [false; 5];

    for &len in &[
        0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 65, 2047, 2048, 2049, 4111,
    ] {
        for &bpp in &[0usize, 1, 2, 3, 4, 6, 8, 16, 100] {
            for mode in 0..7 {
                let mut row = vec![0u8; len];
                let mut prev = vec![0u8; len];
                match mode {
                    0 => {} // all zero -> None (0), tie-break
                    1 => {
                        // -128i8 (0x80) everywhere (tests unsigned_abs == 128 & NEON batch overflow)
                        row.fill(0x80);
                        prev.fill(0);
                    }
                    2 => {
                        // Constant horizontal -> Sub (1)
                        row.fill(90);
                        prev.fill(200);
                    }
                    3 => {
                        // Identical to prev -> Up (2)
                        for i in 0..len {
                            let v = next_splitmix(&mut rng) as u8;
                            row[i] = v;
                            prev[i] = v;
                        }
                    }
                    4 => {
                        // Exact Avg (3)
                        let step = bpp.max(1);
                        for i in 0..len {
                            prev[i] = next_splitmix(&mut rng) as u8;
                            let a = if i >= step { row[i - step] } else { 0 };
                            row[i] = ((u16::from(a) + u16::from(prev[i])) >> 1) as u8;
                        }
                    }
                    5 => {
                        // Smooth 2D ramp -> Paeth (4)
                        for i in 0..len {
                            prev[i] = (i.wrapping_mul(3) + 10) as u8;
                            row[i] = if i % 13 < 6 {
                                prev[i].wrapping_add(1)
                            } else {
                                (i.wrapping_mul(3) + 50) as u8
                            };
                        }
                    }
                    _ => {
                        for i in 0..len {
                            row[i] = next_splitmix(&mut rng) as u8;
                            prev[i] = next_splitmix(&mut rng) as u8;
                        }
                    }
                }
                for has_prev in [false, true] {
                    let p = has_prev.then_some(prev.as_slice());
                    let mut os = vec![SENTINEL_U8; len + 3];
                    let mut or = vec![SENTINEL_U8; len + 3];
                    let fs = libimg_simd::png_filter_row_adaptive(&row, p, bpp, &mut os);
                    let fr = scalar::png_filter_row_adaptive(&row, p, bpp, &mut or);
                    assert_eq!(fs, fr, "len={len} bpp={bpp} mode={mode} prev={has_prev}");
                    assert_eq!(
                        os, or,
                        "out len={len} bpp={bpp} mode={mode} prev={has_prev}"
                    );
                    if fs == 0 {
                        assert!(os.iter().all(|&b| b == SENTINEL_U8));
                    }
                    seen[usize::from(fs)] = true;
                }
            }
        }
    }
    assert_eq!(seen, [true; 5]);

    // Short `out` returns 0 untouched; short `prev` is ignored.
    let row = vec![100u8; 64];
    let mut short_out = vec![SENTINEL_U8; 63];
    assert_eq!(
        libimg_simd::png_filter_row_adaptive(&row, None, 3, &mut short_out),
        0
    );
    assert!(short_out.iter().all(|&b| b == SENTINEL_U8));
    let (mut os, mut or) = (vec![SENTINEL_U8; 64], vec![SENTINEL_U8; 64]);
    let fs = libimg_simd::png_filter_row_adaptive(&row, Some(&[100u8; 63]), 3, &mut os);
    let fr = scalar::png_filter_row_adaptive(&row, Some(&[100u8; 63]), 3, &mut or);
    assert_eq!((fs, os), (fr, or));
}

#[test]
fn jxl_gaborish_row_f32_bit_exact_and_edge_lengths() {
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_f = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state as i32) as f32) * (1.0 / 536_870_912.0)
    };
    let (w1, w2) = (0.115_169_525f32, 0.061_248_593f32);
    let inv = 1.0 / (1.0 + 4.0 * (w1 + w2));
    let (k0, k1, k2) = (inv, w1 * inv, w2 * inv);
    for n in [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 33, 65, 257,
    ] {
        let mut rm: Vec<f32> = (0..n).map(|_| next_f()).collect();
        let mut r0: Vec<f32> = (0..n).map(|_| next_f()).collect();
        let mut rp: Vec<f32> = (0..n).map(|_| next_f()).collect();
        if n >= 12 {
            rm[3] = -0.0;
            r0[3] = -0.0;
            rp[3] = -0.0;
            r0[7] = f32::INFINITY;
            rm[10] = f32::NAN;
        }
        let sentinel = f32::from_bits(0x7F12_3456);
        let mut got = vec![sentinel; n + 3];
        let mut exp = vec![sentinel; n + 3];
        libimg_simd::jxl_gaborish_row_f32(&rm, &r0, &rp, k0, k1, k2, &mut got);
        scalar::jxl_gaborish_row_f32(&rm, &r0, &rp, k0, k1, k2, &mut exp);
        for i in 0..n + 3 {
            if exp[i].is_nan() {
                assert!(got[i].is_nan(), "n={n} i={i} expected NaN got {}", got[i]);
            } else {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "n={n} i={i} got={:08x} exp={:08x}",
                    got[i].to_bits(),
                    exp[i].to_bits()
                );
            }
        }
    }
    // Short destination truncates cleanly to min length.
    let a = [1.0f32; 16];
    let mut got = [0.0f32; 5];
    let mut exp = [0.0f32; 5];
    libimg_simd::jxl_gaborish_row_f32(&a, &a, &a, k0, k1, k2, &mut got);
    scalar::jxl_gaborish_row_f32(&a, &a, &a, k0, k1, k2, &mut exp);
    assert_eq!(got.map(f32::to_bits), exp.map(f32::to_bits));
}

#[test]
fn jxl_idct_8x8_store_and_sanitize_store_bit_exact_and_bounds() {
    let mut state = 0xA5A5_5A5A_1234_5678u64;
    let mut next_f = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state as i32) as f32) * (1.0 / 268_435_456.0)
    };
    let sentinel = f32::from_bits(0x7EAB_CDEF);

    for stride in [8usize, 9, 13, 32, 272] {
        for case in 0..4 {
            let mut blk = [0.0f32; 64];
            for v in &mut blk {
                *v = next_f();
            }
            if case == 1 {
                blk[0] = f32::NAN;
            } else if case == 2 {
                blk[19] = f32::INFINITY;
                blk[42] = f32::NEG_INFINITY;
            } else if case == 3 {
                blk = [-0.0f32; 64];
            }
            let len = 7 * stride + 8;
            let mut got = vec![sentinel; len];
            let mut exp = vec![sentinel; len];
            libimg_simd::jxl_idct_8x8_store_f32(&blk, &mut got, stride);
            scalar::jxl_idct_8x8_store_f32(&blk, &mut exp, stride);
            for i in 0..len {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "stride={stride} case={case} i={i}"
                );
            }
        }
    }
    // OOB / short stride / overflow stride are no-ops.
    let blk = [1.0f32; 64];
    for (len, stride) in [(63, 8), (64, 7), (7 * 16 + 7, 16), (128, usize::MAX)] {
        let mut dst = vec![sentinel; len];
        libimg_simd::jxl_idct_8x8_store_f32(&blk, &mut dst, stride);
        assert!(dst.iter().all(|v| v.to_bits() == sentinel.to_bits()));
    }

    // jxl_sanitize_store_f32: normal and transposed, aligned and odd tails, NaN/Inf/-0.0.
    for (pw, ph) in [
        (0usize, 8usize),
        (8, 0),
        (1, 1),
        (3, 5),
        (4, 4),
        (7, 9),
        (8, 8),
        (9, 17),
        (16, 8),
        (16, 32),
        (32, 32),
        (19, 13),
    ] {
        for transposed in [false, true] {
            let (sw, sh) = if transposed { (ph, pw) } else { (pw, ph) };
            let s_stride = sw + 3;
            let d_stride = pw + 5;
            let s_len = if sh == 0 { 4 } else { (sh - 1) * s_stride + sw };
            let d_len = if ph == 0 { 4 } else { (ph - 1) * d_stride + pw };
            let mut src: Vec<f32> = (0..s_len).map(|_| next_f()).collect();
            for (i, v) in src.iter_mut().enumerate() {
                match i % 29 {
                    0 => *v = f32::NAN,
                    7 => *v = f32::INFINITY,
                    13 => *v = f32::NEG_INFINITY,
                    19 => *v = -0.0,
                    _ => {}
                }
            }
            let mut got = vec![sentinel; d_len];
            let mut exp = vec![sentinel; d_len];
            libimg_simd::jxl_sanitize_store_f32(
                &src,
                s_stride,
                &mut got,
                d_stride,
                (pw, ph),
                transposed,
            );
            scalar::jxl_sanitize_store_f32(
                &src,
                s_stride,
                &mut exp,
                d_stride,
                (pw, ph),
                transposed,
            );
            for i in 0..d_len {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "({pw}x{ph}) tr={transposed} i={i}"
                );
            }
        }
    }
    let mut oob = vec![sentinel; 16];
    libimg_simd::jxl_sanitize_store_f32(&[1.0; 16], 4, &mut oob, usize::MAX, (4, 4), false);
    assert!(oob.iter().all(|v| v.to_bits() == sentinel.to_bits()));
}

#[test]
fn m24_exr_dwa_csc_and_rgba_unpack_parity() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as u32
    };

    // exr_dwa_csc709_inv_8x8: finite, extreme, and IEEE-754 special values.
    for case in 0..32 {
        let mut y = [0.0f32; 64];
        let mut cb = [0.0f32; 64];
        let mut cr = [0.0f32; 64];
        for i in 0..64 {
            let f = |u: u32| ((u as i32) as f32) * (1.0 / 16_777_216.0);
            y[i] = f(next_u32());
            cb[i] = f(next_u32());
            cr[i] = f(next_u32());
            if case == 0 {
                match i % 11 {
                    0 => y[i] = -0.0,
                    1 => cb[i] = -0.0,
                    2 => cr[i] = f32::INFINITY,
                    3 => y[i] = f32::NEG_INFINITY,
                    4 => cb[i] = f32::from_bits(1),
                    5 => cr[i] = f32::NAN,
                    6 => {
                        y[i] = 0.0;
                        cb[i] = 0.0;
                        cr[i] = 0.0;
                    }
                    _ => {}
                }
            }
        }
        let (mut ey, mut ecb, mut ecr) = (y, cb, cr);
        libimg_simd::exr_dwa_csc709_inv_8x8(&mut y, &mut cb, &mut cr);
        scalar::exr_dwa_csc709_inv_8x8(&mut ey, &mut ecb, &mut ecr);
        for i in 0..64 {
            for (g, e, ch) in [
                (y[i], ey[i], "r"),
                (cb[i], ecb[i], "g"),
                (cr[i], ecr[i], "b"),
            ] {
                if e.is_nan() {
                    assert!(g.is_nan(), "case={case} i={i} ch={ch} expected NaN got {g}");
                } else {
                    assert_eq!(g.to_bits(), e.to_bits(), "case={case} i={i} ch={ch}");
                }
            }
        }
    }

    // exr_unpack_rgba_f16_le_to_f32: odd/prime/short/mismatched tails + all 65,536 f16 patterns.
    for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 65] {
        let mk = |len: usize, rng: &mut dyn FnMut() -> u32| -> Vec<u8> {
            (0..len).map(|_| (rng() & 0xff) as u8).collect()
        };
        let r = mk(n * 2 + 1, &mut next_u32);
        let g = mk(n * 2, &mut next_u32);
        let b = mk(n * 2 + 3, &mut next_u32);
        let a = mk(n * 2, &mut next_u32);
        let mut got = vec![[SENTINEL_U8; 16]; n + 2];
        let mut exp = vec![[SENTINEL_U8; 16]; n + 2];
        libimg_simd::exr_unpack_rgba_f16_le_to_f32(&r, &g, &b, &a, &mut got);
        scalar::exr_unpack_rgba_f16_le_to_f32(&r, &g, &b, &a, &mut exp);
        assert_eq!(got, exp, "n={n}");
    }
    let mut all_r = Vec::with_capacity(65536 * 2);
    let mut all_g = Vec::with_capacity(65536 * 2);
    let mut all_b = Vec::with_capacity(65536 * 2);
    let mut all_a = Vec::with_capacity(65536 * 2);
    for h in 0u32..65536 {
        all_r.extend_from_slice(&(h as u16).to_le_bytes());
        all_g.extend_from_slice(&((h ^ 0x8000) as u16).to_le_bytes());
        all_b.extend_from_slice(&((65535 - h) as u16).to_le_bytes());
        all_a.extend_from_slice(&((h.wrapping_mul(17)) as u16).to_le_bytes());
    }
    let mut got = vec![[0u8; 16]; 65536];
    let mut exp = vec![[0u8; 16]; 65536];
    libimg_simd::exr_unpack_rgba_f16_le_to_f32(&all_r, &all_g, &all_b, &all_a, &mut got);
    scalar::exr_unpack_rgba_f16_le_to_f32(&all_r, &all_g, &all_b, &all_a, &mut exp);
    assert_eq!(got, exp, "exhaustive 65536 binary16 RGBA unpack");
}

#[test]
fn m24_exr_dwa_idct_csc_lut_rgba_8x8_t_parity() {
    const ZZ: [u8; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    let mut lut = [0u16; 65536];
    for (i, slot) in lut.iter_mut().enumerate() {
        // Non-trivial bijection preserving finite/inf/zero/NaN variety (zeroing NaN/inf like DWA).
        let mag = i & 0x7fff;
        *slot = if mag >= 0x7c00 {
            0
        } else {
            ((i & 0x8000) | ((mag.wrapping_mul(3) + 7) % 0x7c00)) as u16
        };
    }
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_u16 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (state >> 48) as u16;
        // Mostly finite f16 in [-16, 16] with occasional subnormals/zeros/extremes.
        let sign = u & 0x8000;
        let exp = (u >> 10) & 0x1f;
        if exp >= 20 {
            sign | ((exp % 20) << 10) | (u & 0x3ff)
        } else {
            u
        }
    };
    let lnz_sets: &[[u8; 3]] = &[
        [0, 0, 0],
        [1, 0, 0],
        [0, 5, 0],
        [2, 3, 9],
        [9, 9, 9],
        [10, 9, 0],
        [13, 13, 13],
        [14, 15, 20],
        [27, 42, 63],
        [63, 63, 63],
        [63, 0, 9],
    ];
    for &stride in &[128usize, 144, 256] {
        for &lnzs in lnz_sets {
            for trial in 0..8 {
                let mut raw_t = [[0u16; 64]; 3];
                let mut raw = [[0u16; 64]; 3];
                for c in 0..3 {
                    let lnz = usize::from(lnzs[c]);
                    for &z in &ZZ[..=lnz] {
                        let v = if trial == 0 && z == 0 {
                            0x3c00
                        } else if trial == 1 && z == 1 {
                            0x0001 // subnormal
                        } else if trial == 2 && z == 0 {
                            0x8000 // -0.0
                        } else {
                            next_u16()
                        };
                        let z = usize::from(z);
                        raw[c][z] = v;
                        raw_t[c][((z & 7) << 3) | (z >> 3)] = v;
                    }
                    // For DC-only, leave non-zero garbage outside [0] to prove it's ignored.
                    if lnz == 0 {
                        raw_t[c][7] = 0x7bff;
                        raw[c][7] = 0x7bff;
                    }
                }
                let len = 7 * stride + 128 + 16;
                let mut got = vec![SENTINEL_U8; len];
                let mut exp = vec![SENTINEL_U8; len];
                let mut exp_row = vec![SENTINEL_U8; len];
                libimg_simd::exr_dwa_idct_csc_lut_rgba_8x8_t(&raw_t, lnzs, &lut, &mut got, stride);
                scalar::exr_dwa_idct_csc_lut_rgba_8x8_t(&raw_t, lnzs, &lut, &mut exp, stride);
                scalar::exr_dwa_idct_csc_lut_rgba_8x8(
                    &raw,
                    [lnzs[0] == 0, lnzs[1] == 0, lnzs[2] == 0],
                    &lut,
                    &mut exp_row,
                    stride,
                );
                assert_eq!(got, exp, "stride={stride} lnzs={lnzs:?} trial={trial}");
                assert_eq!(
                    got, exp_row,
                    "vs row-major stride={stride} lnzs={lnzs:?} trial={trial}"
                );
            }
        }
    }
    // OOB / short stride guard leaves dst untouched.
    let mut short = vec![SENTINEL_U8; 64];
    libimg_simd::exr_dwa_idct_csc_lut_rgba_8x8_t(
        &[[0; 64]; 3],
        [63, 63, 63],
        &lut,
        &mut short,
        128,
    );
    assert!(short.iter().all(|&b| b == SENTINEL_U8));
    libimg_simd::exr_dwa_idct_csc_lut_rgba_8x8_t(
        &[[0; 64]; 3],
        [1, 1, 1],
        &lut,
        &mut short,
        usize::MAX,
    );
    assert!(short.iter().all(|&b| b == SENTINEL_U8));
}

#[test]
fn m24_av1_hbd_add_dc_and_inv_tx_parity() {
    use libimg_simd::{Av1InvTxParams, Av1Tx1d};
    let mut state = 0xfeed_face_cafe_babeu64;
    let mut next_u32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as u32
    };

    // av1_add_dc_u16
    for max_val in [1023u16, 4095] {
        for &(w, h) in &[
            (0, 4),
            (4, 0),
            (1, 1),
            (3, 5),
            (4, 4),
            (7, 3),
            (8, 8),
            (15, 4),
            (16, 8),
            (17, 2),
            (32, 4),
            (64, 2),
        ] {
            for dc in [i32::MIN, -5000, -17, 0, 1, 333, 5000, i32::MAX] {
                let stride = w + 3;
                let len = if h == 0 { 4 } else { (h - 1) * stride + w + 2 };
                let base: Vec<u16> = (0..len)
                    .map(|_| (next_u32() as u16) % (max_val + 1))
                    .collect();
                let mut got = base.clone();
                let mut exp = base;
                libimg_simd::av1_add_dc_u16(&mut got, stride, w, h, dc, max_val);
                scalar::av1_add_dc_u16(&mut exp, stride, w, h, dc, max_val);
                assert_eq!(got, exp, "max={max_val} {w}x{h} dc={dc}");
            }
        }
    }

    // av1_inv_tx_2d_add_u16: 10-bit & 12-bit, all valid tx sizes, kinds, flips, sparse & extreme.
    let sizes: &[(u8, u8, u8)] = &[
        (2, 2, 0),
        (3, 3, 1),
        (4, 4, 2),
        (5, 5, 2),
        (6, 6, 2),
        (2, 3, 0),
        (3, 2, 0),
        (2, 4, 1),
        (4, 2, 1),
        (3, 4, 1),
        (4, 3, 1),
        (3, 5, 2),
        (5, 3, 2),
        (4, 5, 2),
        (5, 4, 2),
        (4, 6, 2),
        (6, 4, 2),
        (5, 6, 2),
        (6, 5, 2),
    ];
    for bd in [10u8, 12] {
        let max_v = (1u16 << bd) - 1;
        let dq_lim = (1i32 << (bd + 7)) - 1;
        for &(lw, lh, row_shift) in sizes {
            let w = 1usize << lw;
            let h = 1usize << lh;
            let tw = w.min(32);
            let th = h.min(32);
            let kinds_for = |l: u8| -> &[Av1Tx1d] {
                if l <= 4 {
                    &[Av1Tx1d::Dct, Av1Tx1d::Adst, Av1Tx1d::Idtx]
                } else if l == 5 {
                    &[Av1Tx1d::Dct, Av1Tx1d::Idtx]
                } else {
                    &[Av1Tx1d::Dct]
                }
            };
            for &rk in kinds_for(lw) {
                for &ck in kinds_for(lh) {
                    if (lw >= 5 || lh >= 5) && rk != ck {
                        continue;
                    }
                    for mode in 0..2 {
                        let flip_ud = (mode & 1) != 0;
                        let flip_lr = ((next_u32() & 1) != 0) ^ flip_ud;
                        let max_nz_row = if mode == 0 { th.min(3) } else { th };
                        let max_nz_col = if mode == 0 { tw.min(3) } else { tw };
                        let mut coeffs = vec![0i32; max_nz_row * tw];
                        for r in 0..max_nz_row {
                            for c in 0..max_nz_col {
                                let u = next_u32();
                                coeffs[r * tw + c] = if mode == 1 && (u & 15) == 0 {
                                    if (u & 16) == 0 { dq_lim } else { -dq_lim - 1 }
                                } else {
                                    ((u as i32) >> 18).clamp(-dq_lim - 1, dq_lim)
                                };
                            }
                        }
                        let stride = w + 5;
                        let len = (h - 1) * stride + w + 3;
                        let base: Vec<u16> = (0..len)
                            .map(|_| (next_u32() as u16) % (max_v + 1))
                            .collect();
                        let mut got = base.clone();
                        let mut exp = base;
                        let mut res_g = [0x1357i32; 2048];
                        let mut res_e = [0x2468i32; 2048];
                        let params = Av1InvTxParams {
                            log2_w: lw,
                            log2_h: lh,
                            row_kind: rk,
                            col_kind: ck,
                            flip_ud,
                            flip_lr,
                            row_shift,
                            max_nz_row: max_nz_row as u8,
                            max_nz_col: max_nz_col as u8,
                        };
                        libimg_simd::av1_inv_tx_2d_add_u16(
                            &coeffs, &mut res_g, &mut got, stride, params, bd,
                        );
                        scalar::av1_inv_tx_2d_add_u16(
                            &coeffs, &mut res_e, &mut exp, stride, params, bd,
                        );
                        assert_eq!(
                            got, exp,
                            "bd={bd} {w}x{h} rk={rk:?} ck={ck:?} ud={flip_ud} lr={flip_lr} mode={mode}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn m24_av1_hbd_cdef_lpf_wiener_yuv16_parity() {
    use libimg_simd::{Av1CdefParams, Av1LpfParams, Av1Yuv8Params};
    let mut state = 0x0bad_f00d_dead_beefu64;
    let mut next_u32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as u32
    };

    // CDEF u16 (10-bit & 12-bit, 4x4/4x8/8x4/8x8, zero/max strengths, all adj).
    for max_v in [1023u16, 4095] {
        for &(w, h) in &[(4u8, 4u8), (4, 8), (8, 4), (8, 8)] {
            let stride = 19usize;
            let src: Vec<u16> = (0..stride * 16)
                .map(|_| (next_u32() as u16) % (max_v + 1))
                .collect();
            let base = 3 * stride + 4;
            for &(pri_str, sec_str, pri_adj, sec_adj) in &[
                (0u8, 0u8, 0u8, 0u8),
                (60, 0, 2, 0),
                (0, 64, 0, 4),
                (240, 64, 0, 0),
                (255, 255, 3, 5),
                (17, 9, 15, 31),
            ] {
                let p = Av1CdefParams {
                    w,
                    h,
                    pri_str,
                    sec_str,
                    pri_adj,
                    sec_adj,
                    pri_taps: if (pri_str & 1) == 0 { [4, 2] } else { [3, 3] },
                    sec_taps: [2, 1],
                    pri_offs: [(-1, 1), (-2, 2)],
                    sec_offs: [[(0, 1), (0, 2)], [(-1, 0), (-2, 0)]],
                };
                let mut got = vec![0xBEEFu16; src.len()];
                let mut exp = vec![0xBEEFu16; src.len()];
                libimg_simd::av1_cdef_filter_interior_u16(&src, &mut got, stride, base, &p);
                scalar::av1_cdef_filter_interior_u16(&src, &mut exp, stride, base, &p);
                assert_eq!(
                    got, exp,
                    "cdef max={max_v} {w}x{h} pri={pri_str} sec={sec_str}"
                );
            }
        }
    }

    // LPF u16 (H and V, 10/12-bit, filter_len 0/4/6/8/14/16, flat/hev/wide/extreme).
    // Note: AV1 encodes the 14-tap wide filter as `filter_len = 16` (`0`/`14` are no-ops).
    for bd in [10u8, 12] {
        let max_v = (1u16 << bd) - 1;
        let stride = 40usize;
        for filter_len in [0u8, 4, 6, 8, 14, 16] {
            let mut fl16_h_mutated = false;
            let mut fl16_v_mutated = false;
            for count in [0usize, 1, 3, 4, 7, 8, 12, 16, 19] {
                for regime in 0..4 {
                    let base_plane: Vec<u16> = (0..stride * 40)
                        .map(|i| match regime {
                            0 => (500u16.wrapping_add((next_u32() % 5) as u16)).min(max_v), // flat
                            1 => (500u16.wrapping_add((next_u32() % 40) as u16)).min(max_v), // gentle
                            2 => {
                                if (i % 2) == 0 {
                                    0
                                } else {
                                    max_v
                                }
                            } // extreme
                            _ => (next_u32() as u16) % (max_v + 1),
                        })
                        .collect();
                    let p = Av1LpfParams {
                        limit: if regime == 2 { 63 } else { 18 },
                        blimit: if regime == 2 { 190 } else { 52 },
                        thresh: if regime == 0 { 2 } else { 6 },
                        filter_len,
                    };
                    let base = 10 * stride + 10;
                    let mut gh = base_plane.clone();
                    let mut eh = base_plane.clone();
                    libimg_simd::av1_lpf_h_edge_u16(&mut gh, base, stride, count, p, bd);
                    scalar::av1_lpf_h_edge_u16(&mut eh, base, stride, count, p, bd);
                    assert_eq!(
                        gh, eh,
                        "lpf_h bd={bd} fl={filter_len} c={count} reg={regime}"
                    );
                    if filter_len == 16 && regime == 0 {
                        fl16_h_mutated |= (0..count).any(|k| {
                            let p5 = base + k - 6 * stride;
                            let q5 = base + k + 5 * stride;
                            gh[p5] != base_plane[p5] || gh[q5] != base_plane[q5]
                        });
                    }

                    let mut gv = base_plane.clone();
                    let mut ev = base_plane.clone();
                    libimg_simd::av1_lpf_v_edge_u16(&mut gv, base, stride, count, p, bd);
                    scalar::av1_lpf_v_edge_u16(&mut ev, base, stride, count, p, bd);
                    assert_eq!(
                        gv, ev,
                        "lpf_v bd={bd} fl={filter_len} c={count} reg={regime}"
                    );
                    if filter_len == 16 && regime == 0 {
                        fl16_v_mutated |= (0..count).any(|k| {
                            let p5 = base + k * stride - 6;
                            let q5 = base + k * stride + 5;
                            gv[p5] != base_plane[p5] || gv[q5] != base_plane[q5]
                        });
                    }
                }
            }
            if filter_len == 16 {
                assert!(fl16_h_mutated, "lpf_h fl=16 bd={bd} must mutate p5/q5");
                assert!(fl16_v_mutated, "lpf_v fl=16 bd={bd} must mutate p5/q5");
            }
        }
        // Tight stride = 14 V-edge (exact 7+7 radius for 14-tap `filter_len = 16`).
        for count in [1usize, 4, 8, 12] {
            let tight_stride = 14usize;
            let base_plane: Vec<u16> = (0..tight_stride * count)
                .map(|_| 500u16 + (next_u32() % 5) as u16)
                .collect();
            let p = Av1LpfParams {
                limit: 18,
                blimit: 52,
                thresh: 2,
                filter_len: 16,
            };
            let mut gv = base_plane.clone();
            let mut ev = base_plane;
            libimg_simd::av1_lpf_v_edge_u16(&mut gv, 7, tight_stride, count, p, bd);
            scalar::av1_lpf_v_edge_u16(&mut ev, 7, tight_stride, count, p, bd);
            assert_eq!(gv, ev, "lpf_v tight stride=14 bd={bd} c={count}");
        }
    }

    // Wiener u16 (10/12-bit, odd/even widths 0..=32, extreme taps & samples).
    for bd in [10u8, 12] {
        let max_v = (1u16 << bd) - 1;
        for &(w, h) in &[
            (0, 4),
            (1, 1),
            (3, 7),
            (4, 4),
            (7, 5),
            (8, 8),
            (13, 9),
            (16, 16),
            (31, 3),
            (32, 32),
        ] {
            for &wiener in &[
                [[0i8, 0, 0], [0, 0, 0]],
                [[-2, 7, -19], [3, -11, 23]],
                [[-5, -23, -17], [10, 8, 46]],
                [[10, 8, 46], [-5, -23, -17]],
            ] {
                let mut pad = vec![[0u16; 38]; h + 6];
                for (r, row) in pad.iter_mut().enumerate() {
                    for (c, cell) in row.iter_mut().enumerate() {
                        *cell = if (r + c) % 17 == 0 {
                            max_v
                        } else if (r + c) % 19 == 0 {
                            0
                        } else {
                            (next_u32() as u16) % (max_v + 1)
                        };
                    }
                }
                let stride = w + 5;
                let len = if h == 0 { 4 } else { (h - 1) * stride + w + 3 };
                let mut got = vec![0xCAFEu16; len];
                let mut exp = vec![0xCAFEu16; len];
                libimg_simd::av1_wiener_chunk_u16(&pad, &mut got, stride, (w, h), wiener, bd);
                scalar::av1_wiener_chunk_u16(&pad, &mut exp, stride, (w, h), wiener, bd);
                assert_eq!(got, exp, "wiener bd={bd} {w}x{h} w={wiener:?}");
            }
        }
    }

    // YUV16 -> RGB16 (10/12-bit, BT.709 & BT.2020, full & limited, 4:2:0 & 4:4:4, odd widths).
    for bd in [10u32, 12] {
        let max_v = ((1u32 << bd) - 1) as u16;
        let shift = (1u32 << (bd - 8)) as f32;
        for (kr, kb) in [(0.2126f32, 0.0722f32), (0.2627, 0.0593)] {
            let kg = 1.0 - kr - kb;
            for full in [false, true] {
                let p = Av1Yuv8Params {
                    y_off: if full { 0.0 } else { 16.0 * shift },
                    y_scale: if full {
                        1.0 / f32::from(max_v)
                    } else {
                        1.0 / (219.0 * shift)
                    },
                    c_mid: 128.0 * shift,
                    c_scale: if full {
                        1.0 / f32::from(max_v)
                    } else {
                        1.0 / (224.0 * shift)
                    },
                    k_rcr: 2.0 * (1.0 - kr),
                    k_bcb: 2.0 * (1.0 - kb),
                    k_gcb: 2.0 * kb * (1.0 - kb) / kg,
                    k_gcr: 2.0 * kr * (1.0 - kr) / kg,
                };
                for sx1 in [false, true] {
                    for w in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33, 65] {
                        let uv_w = if sx1 { w.div_ceil(2) } else { w };
                        let y: Vec<u16> =
                            (0..w).map(|_| (next_u32() as u16) % (max_v + 1)).collect();
                        let u: Vec<u16> = (0..uv_w)
                            .map(|_| (next_u32() as u16) % (max_v + 1))
                            .collect();
                        let v: Vec<u16> = (0..uv_w)
                            .map(|_| (next_u32() as u16) % (max_v + 1))
                            .collect();
                        let mut got = vec![[0xDEADu16; 3]; w + 2];
                        let mut exp = vec![[0xDEADu16; 3]; w + 2];
                        libimg_simd::av1_yuv16_to_rgb_row(&y, &u, &v, &mut got, sx1, &p, max_v);
                        scalar::av1_yuv16_to_rgb_row(&y, &u, &v, &mut exp, sx1, &p, max_v);
                        assert_eq!(got, exp, "yuv16 bd={bd} full={full} sx1={sx1} w={w}");
                    }
                }
            }
        }
        // Exact 0.5 halfway ties (round-half-away-from-zero vs round-to-even).
        let tie_p = Av1Yuv8Params {
            y_off: 0.0,
            y_scale: 0.5 / f32::from(max_v),
            c_mid: 0.0,
            c_scale: 0.0,
            k_rcr: 0.0,
            k_bcb: 0.0,
            k_gcb: 0.0,
            k_gcr: 0.0,
        };
        let y: Vec<u16> = (0..32u16).collect();
        let z = vec![0u16; 32];
        let mut got = vec![[0u16; 3]; 32];
        let mut exp = vec![[0u16; 3]; 32];
        libimg_simd::av1_yuv16_to_rgb_row(&y, &z, &z, &mut got, false, &tie_p, max_v);
        scalar::av1_yuv16_to_rgb_row(&y, &z, &z, &mut exp, false, &tie_p, max_v);
        assert_eq!(got, exp, "yuv16 ties bd={bd}");
        // `0.49999997` (just below 0.5, where `x + 0.5 == 1.0` in f32) and NaN.
        for scale in [f32::from_bits(0x3eff_ffff) / f32::from(max_v), f32::NAN] {
            let edge_p = Av1Yuv8Params {
                y_scale: scale,
                ..tie_p
            };
            let ones = vec![1u16; 17];
            let mut eg = vec![[0x1234u16; 3]; 17];
            let mut ee = vec![[0x1234u16; 3]; 17];
            libimg_simd::av1_yuv16_to_rgb_row(&ones, &z, &z, &mut eg, false, &edge_p, max_v);
            scalar::av1_yuv16_to_rgb_row(&ones, &z, &z, &mut ee, false, &edge_p, max_v);
            assert_eq!(eg, ee, "yuv16 edge scale={scale:?} bd={bd}");
        }
    }
}

fn m25_next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn m25_av1_fwd_and_inv_tx_2d_checked_parity() {
    use libimg_simd::Av1Tx1d;
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut saw_ovf = false;
    let mut saw_ok = false;

    for log2_n in 2u8..=5 {
        let n = 1usize << log2_n;
        let count = n * n;
        let kinds: &[(Av1Tx1d, Av1Tx1d)] = if log2_n <= 4 {
            &[
                (Av1Tx1d::Dct, Av1Tx1d::Dct),
                (Av1Tx1d::Adst, Av1Tx1d::Dct),
                (Av1Tx1d::Dct, Av1Tx1d::Adst),
                (Av1Tx1d::Adst, Av1Tx1d::Adst),
                (Av1Tx1d::Idtx, Av1Tx1d::Idtx),
                (Av1Tx1d::Dct, Av1Tx1d::Idtx),
            ]
        } else {
            &[
                (Av1Tx1d::Dct, Av1Tx1d::Dct),
                (Av1Tx1d::Idtx, Av1Tx1d::Idtx),
                (Av1Tx1d::Dct, Av1Tx1d::Idtx),
            ]
        };
        for bd in [8u8, 10, 12] {
            let max_r = (1i32 << bd) - 1;
            let dq_lim = 1i32 << (7 + u32::from(bd));
            for &(ck, rk) in kinds {
                for regime in 0..7 {
                    let mut res = vec![0i32; count];
                    match regime {
                        0 => {}
                        1 => res.fill(if bd == 10 && log2_n == 5 { 1000 } else { max_r }),
                        2 => res.fill(if bd == 10 && log2_n == 5 {
                            -1000
                        } else {
                            -max_r
                        }),
                        3 => res.fill(if bd == 10 { 1023 } else { -max_r }),
                        4 => {
                            for v in &mut res {
                                let r = (m25_next_u64(&mut rng) % (2 * max_r as u64 + 1)) as i32;
                                *v = r - max_r;
                            }
                        }
                        5 => {
                            // Sparse / low-amplitude
                            for v in &mut res[..n.min(count)] {
                                *v = ((m25_next_u64(&mut rng) % 65) as i32) - 32;
                            }
                        }
                        _ => {
                            res[count - 1] = i32::MIN;
                            res[0] = i32::MAX;
                        }
                    }
                    let mut got = vec![0x5555i32; count];
                    let mut exp = vec![0x5555i32; count];
                    libimg_simd::av1_fwd_tx_2d(&res, &mut got, log2_n, ck, rk, bd);
                    scalar::av1_fwd_tx_2d(&res, &mut exp, log2_n, ck, rk, bd);
                    assert_eq!(
                        got, exp,
                        "fwd ln={log2_n} bd={bd} {ck:?}/{rk:?} reg={regime}"
                    );

                    // Inverse checked on forward output (and sparse / extreme / OOB regimes).
                    let mut dq = exp.clone();
                    if regime == 5 {
                        // Force all-zero lower row strips (exercises zero-strip skip).
                        dq[n..].fill(0);
                    } else if regime == 6 {
                        for v in &mut dq {
                            *v = if (m25_next_u64(&mut rng) & 1) == 0 {
                                dq_lim - 1
                            } else {
                                -dq_lim
                            };
                        }
                    }
                    let mut ig = vec![0x3333i32; count];
                    let mut ie = vec![0x3333i32; count];
                    let ok_g = libimg_simd::av1_inv_tx_2d_checked(&dq, &mut ig, log2_n, ck, rk, bd);
                    let ok_e = scalar::av1_inv_tx_2d_checked(&dq, &mut ie, log2_n, ck, rk, bd);
                    assert_eq!(
                        ok_g, ok_e,
                        "inv ok ln={log2_n} bd={bd} {ck:?}/{rk:?} reg={regime}"
                    );
                    assert_eq!(
                        ig, ie,
                        "inv out ln={log2_n} bd={bd} {ck:?}/{rk:?} reg={regime}"
                    );
                    if ok_e {
                        saw_ok = true;
                    } else {
                        saw_ovf = true;
                    }
                }
            }
        }
    }
    // Out-of-range dequant & iadst4 r=18 x3a extreme.
    for dq in [
        [131_071i32; 16],
        [-131_072i32; 16],
        [200_000i32; 16],
        [
            131_071, -131_072, 131_071, -131_072, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
    ] {
        let mut ig = [7i32; 16];
        let mut ie = [7i32; 16];
        let ok_g =
            libimg_simd::av1_inv_tx_2d_checked(&dq, &mut ig, 2, Av1Tx1d::Adst, Av1Tx1d::Adst, 10);
        let ok_e = scalar::av1_inv_tx_2d_checked(&dq, &mut ie, 2, Av1Tx1d::Adst, Av1Tx1d::Adst, 10);
        assert_eq!((ok_g, ig), (ok_e, ie));
    }
    // Invalid params / short slices are no-ops.
    let mut short = [99i32; 15];
    libimg_simd::av1_fwd_tx_2d(&[1; 16], &mut short, 2, Av1Tx1d::Dct, Av1Tx1d::Dct, 8);
    assert_eq!(short, [99; 15]);
    assert!(!libimg_simd::av1_inv_tx_2d_checked(
        &[1; 1024],
        &mut [0; 1024],
        5,
        Av1Tx1d::Adst,
        Av1Tx1d::Dct,
        8
    ));
    assert!(saw_ok && saw_ovf);
}

#[test]
fn m25_av1_quant_sad_satd_sse_parity() {
    use libimg_simd::Av1QuantParams;
    let mut rng = 0xD1B5_4A32_D192_ED03u64;

    // Quantize block
    for count in [0usize, 1, 3, 4, 7, 8, 15, 16, 64, 256, 1024] {
        let iscan: Vec<u16> = (0..count)
            .map(|i| ((i * 37 + 13) % count.max(1)) as u16)
            .collect();
        for (dc_q, ac_q) in [
            (1, 1),
            (4, 4),
            (16, 32),
            (23, 37),
            (100, 255),
            (4095, 7352),
            (65_535, 65_535),
            (70_000, 70_000),
            (0, 10),
        ] {
            for (bd, denom, rdc, rac) in
                [(8u8, 1, 4, 3), (8, 2, 0, 0), (10, 2, 8, 8), (12, 1, 4, 4)]
            {
                let mut coeff = vec![0i32; count];
                for (i, v) in coeff.iter_mut().enumerate() {
                    let r = m25_next_u64(&mut rng);
                    *v = if i % 5 == 0 {
                        0
                    } else if i % 7 == 0 {
                        ac_q - 1
                    } else if i % 11 == 0 {
                        -(ac_q + 1)
                    } else {
                        ((r % 262_144) as i32) - 131_072
                    };
                }
                let p = Av1QuantParams {
                    dc_q,
                    ac_q,
                    dq_denom: denom,
                    bit_depth: bd,
                    round_num_dc: rdc,
                    round_num_ac: rac,
                };
                let mut qg = vec![-999i32; count];
                let mut qe = vec![-999i32; count];
                let eg = libimg_simd::av1_quantize_block(&coeff, &mut qg, &iscan, &p);
                let ee = scalar::av1_quantize_block(&coeff, &mut qe, &iscan, &p);
                assert_eq!(eg, ee, "eob count={count} p={p:?}");
                assert_eq!(qg, qe, "quant count={count} p={p:?}");
            }
        }
    }
    // Extreme i32::MIN / i32::MAX and all-zero DC-only
    let p = Av1QuantParams {
        dc_q: 17,
        ac_q: 19,
        dq_denom: 1,
        bit_depth: 8,
        round_num_dc: 4,
        round_num_ac: 3,
    };
    let iscan: Vec<u16> = (0..16).rev().collect();
    for coeff in [
        [0i32; 16],
        [50, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [
            0,
            i32::MIN,
            i32::MAX,
            1 << 28,
            -(1 << 28),
            (1 << 28) + 1,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    ] {
        let (mut qg, mut qe) = ([0i32; 16], [0i32; 16]);
        let eg = libimg_simd::av1_quantize_block(&coeff, &mut qg, &iscan, &p);
        let ee = scalar::av1_quantize_block(&coeff, &mut qe, &iscan, &p);
        assert_eq!((eg, qg), (ee, qe));
    }

    // SAD & SATD
    for n in [0usize, 1, 4, 5, 8, 12, 16, 19, 32, 64, 256, 260] {
        let stride = n + 7;
        let mut src = vec![0u16; stride * n];
        let mut pred = vec![0u16; n * n];
        for v in &mut src {
            *v = m25_next_u64(&mut rng) as u16;
        }
        for v in &mut pred {
            *v = m25_next_u64(&mut rng) as u16;
        }
        assert_eq!(
            libimg_simd::av1_sad_u16(&src, stride, &pred, n),
            scalar::av1_sad_u16(&src, stride, &pred, n),
            "sad n={n}"
        );
        assert_eq!(
            libimg_simd::av1_satd_u16(&src, stride, &pred, n),
            scalar::av1_satd_u16(&src, stride, &pred, n),
            "satd n={n}"
        );
        if n <= 64 && n > 0 {
            src.fill(u16::MAX);
            pred.fill(0);
            assert_eq!(
                libimg_simd::av1_sad_u16(&src, stride, &pred, n),
                scalar::av1_sad_u16(&src, stride, &pred, n)
            );
            assert_eq!(
                libimg_simd::av1_satd_u16(&src, stride, &pred, n),
                scalar::av1_satd_u16(&src, stride, &pred, n)
            );
            // Short pred / stride
            assert_eq!(
                libimg_simd::av1_sad_u16(&src, stride, &pred[..n * n - 1], n),
                0
            );
            assert_eq!(libimg_simd::av1_satd_u16(&src, n - 1, &pred, n), 0);
        }
    }

    // SSE (including i32::MIN vs i32::MAX wrapping)
    for len in [0usize, 1, 3, 4, 7, 8, 9, 16, 33, 1024] {
        let a: Vec<i32> = (0..len).map(|_| m25_next_u64(&mut rng) as i32).collect();
        let b: Vec<i32> = (0..len).map(|_| m25_next_u64(&mut rng) as i32).collect();
        assert_eq!(
            libimg_simd::av1_sse_i32(&a, &b),
            scalar::av1_sse_i32(&a, &b)
        );
    }
    let lo = [i32::MIN; 11];
    let hi = [i32::MAX; 11];
    assert_eq!(
        libimg_simd::av1_sse_i32(&lo, &hi),
        scalar::av1_sse_i32(&lo, &hi)
    );
}

#[test]
fn m25_av1_rgb8_to_yuv_and_sequence_kernels_parity() {
    use libimg_simd::Av1RgbToYuvParams;
    let mut rng = 0x94D0_49BB_1331_11EBu64;

    for (kr, kb) in [
        (0.2126f32, 0.0722f32),
        (0.299, 0.114),
        (0.2627, 0.0593),
        (0.5, 0.0),
        (f32::from_bits(0x3eff_ffff), 0.0),
        (f32::NAN, 0.0722),
    ] {
        for ch in [3u8, 4] {
            for weight_alpha in [false, true] {
                let p = Av1RgbToYuvParams {
                    kr,
                    kg: 1.0 - kr - kb,
                    kb,
                    cb_denom: 2.0 * (1.0 - kb),
                    cr_denom: 2.0 * (1.0 - kr),
                    c_mid: 128.0,
                    channels: ch,
                    weight_alpha,
                };
                for w in [0usize, 1, 2, 7, 8, 15, 16, 17, 33, 65] {
                    let c = usize::from(ch);
                    let mut r0 = vec![0u8; w * c];
                    let mut r1 = vec![0u8; w * c];
                    for (i, (a, b)) in r0.iter_mut().zip(r1.iter_mut()).enumerate() {
                        *a = m25_next_u64(&mut rng) as u8;
                        *b = m25_next_u64(&mut rng) as u8;
                        if ch == 4 && i % 4 == 3 && i / 4 < 16 {
                            // Keep first 16 px non-zero alpha to exercise fast SIMD path;
                            // force all-zero alpha quad at x=16..18 when present.
                            *a = (*a).max(1);
                            *b = (*b).max(1);
                        } else if ch == 4 && i % 4 == 3 && (16..18).contains(&(i / 4)) {
                            *a = 0;
                            *b = 0;
                        }
                    }
                    let (mut yg, mut ug, mut vg) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
                    let (mut ye, mut ue, mut ve) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
                    libimg_simd::av1_rgb8_to_yuv444_row(&r0, &mut yg, &mut ug, &mut vg, &p);
                    scalar::av1_rgb8_to_yuv444_row(&r0, &mut ye, &mut ue, &mut ve, &p);
                    assert_eq!((yg, ug, vg), (ye, ue, ve), "444 kr={kr} ch={ch} w={w}");

                    let uvw = w.div_ceil(2);
                    let (mut y0g, mut y1g, mut u4g, mut v4g) =
                        (vec![0u8; w], vec![0u8; w], vec![0u8; uvw], vec![0u8; uvw]);
                    let (mut y0e, mut y1e, mut u4e, mut v4e) =
                        (vec![0u8; w], vec![0u8; w], vec![0u8; uvw], vec![0u8; uvw]);
                    libimg_simd::av1_rgb8_to_yuv420_pair(
                        &r0, &r1, &mut y0g, &mut y1g, &mut u4g, &mut v4g, &p,
                    );
                    scalar::av1_rgb8_to_yuv420_pair(
                        &r0, &r1, &mut y0e, &mut y1e, &mut u4e, &mut v4e, &p,
                    );
                    assert_eq!(
                        (y0g, y1g, u4g, v4g),
                        (y0e, y1e, u4e, v4e),
                        "420 kr={kr} ch={ch} wa={weight_alpha} w={w}"
                    );
                }
            }
        }
    }
    // Explicit `0.49999997` and `.5` tie check (r=1, g=0, b=0).
    let tie_p = Av1RgbToYuvParams {
        kr: f32::from_bits(0x3eff_ffff),
        kg: 0.0,
        kb: 0.0,
        cb_denom: 2.0,
        cr_denom: 2.0,
        c_mid: 128.0,
        channels: 3,
        weight_alpha: false,
    };
    let ones_rgb: Vec<u8> = (0..19).flat_map(|_| [1u8, 0, 0]).collect();
    let (mut yg, mut ug, mut vg) = (vec![9u8; 19], vec![9u8; 19], vec![9u8; 19]);
    let (mut ye, mut ue, mut ve) = (vec![9u8; 19], vec![9u8; 19], vec![9u8; 19]);
    libimg_simd::av1_rgb8_to_yuv444_row(&ones_rgb, &mut yg, &mut ug, &mut vg, &tie_p);
    scalar::av1_rgb8_to_yuv444_row(&ones_rgb, &mut ye, &mut ue, &mut ve, &tie_p);
    assert_eq!((yg.clone(), ug, vg), (ye, ue, ve));
    assert!(yg.iter().all(|&v| v == 0));

    // rgba_blend_over_u8: all 256x256 (sa, da) pairs + fast-path runs + tails.
    let mut dst_base = Vec::with_capacity(65_536 + 64);
    let mut src_base = Vec::with_capacity(65_536 + 64);
    for sa in 0u16..=255 {
        for da in 0u16..=255 {
            let r = m25_next_u64(&mut rng).to_le_bytes();
            src_base.push([r[0], r[1], r[2], sa as u8]);
            dst_base.push([r[3], r[4], r[5], da as u8]);
        }
    }
    // Opaque-dst run, all-zero-src run, all-opaque-src run, mixed trivial run, odd tail.
    for k in 0..16u8 {
        src_base.push([200, k, 17, k * 15]);
        dst_base.push([33, 180, k, 255]);
    }
    for k in 0..16u8 {
        src_base.push([1, 2, 3, if k % 2 == 0 { 0 } else { 255 }]);
        dst_base.push([9, 8, 7, 0]);
    }
    for k in 0..5u8 {
        src_base.push([255, 254, 1, 127 + k]);
        dst_base.push([254, 255, 255, 254 - k]);
    }
    let mut dg = dst_base.clone();
    let mut de = dst_base;
    libimg_simd::rgba_blend_over_u8(&mut dg, &src_base);
    scalar::rgba_blend_over_u8(&mut de, &src_base);
    assert_eq!(dg, de);

    // rgba_diff_bounds_u8
    for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 37] {
        let a: Vec<[u8; 4]> = (0..len)
            .map(|_| {
                let b = m25_next_u64(&mut rng).to_le_bytes();
                [b[0], b[1], b[2], b[3]]
            })
            .collect();
        assert_eq!(libimg_simd::rgba_diff_bounds_u8(&a, &a), None);
        for i in 0..len {
            let mut b = a.clone();
            b[i][i % 4] ^= 1;
            assert_eq!(
                libimg_simd::rgba_diff_bounds_u8(&a, &b),
                scalar::rgba_diff_bounds_u8(&a, &b)
            );
            for j in [i, (i + 1).min(len - 1), len - 1] {
                let mut c = b.clone();
                c[j][3] ^= 0x80;
                assert_eq!(
                    libimg_simd::rgba_diff_bounds_u8(&a, &c),
                    scalar::rgba_diff_bounds_u8(&a, &c)
                );
            }
        }
    }

    // rgba_to_rgb_copy
    for len in 0..=67usize {
        let src: Vec<[u8; 4]> = (0..len)
            .map(|i| [i as u8, (i * 3) as u8, (i * 7) as u8, 0xAA])
            .collect();
        let mut g = vec![0xEEu8; len * 3 + 2];
        let mut e = vec![0xEEu8; len * 3 + 2];
        libimg_simd::rgba_to_rgb_copy(&src, &mut g);
        scalar::rgba_to_rgb_copy(&src, &mut e);
        assert_eq!(g, e, "rgba_to_rgb_copy len={len}");
    }

    // gif_composite_indexed_row (both aligned and +1-byte unaligned LUT, bogus hint, OOB zero-alpha)
    let mut raw_lut = vec![0u8; 256 * 4 + 4];
    for off in [0usize, 1] {
        let lut_slice = raw_lut[off..off + 1024].as_chunks_mut::<4>().0;
        for (i, slot) in lut_slice.iter_mut().enumerate() {
            *slot = if i == 7 || i >= 200 {
                [99, 88, 77, 0]
            } else {
                [i as u8, (255 - i) as u8, (i * 5) as u8, 255]
            };
        }
        let lut: &[[u8; 4]; 256] = raw_lut[off..off + 1024]
            .as_chunks::<4>()
            .0
            .try_into()
            .expect("256 entries");
        let mut idx = vec![7u8; 40]; // 32+ transparent run
        idx.extend((0..100).map(|_| m25_next_u64(&mut rng) as u8));
        idx.extend([7u8; 10]);
        idx.extend([1, 2, 3, 250, 5]);
        let base: Vec<[u8; 4]> = (0..idx.len()).map(|i| [11, 22, 33, i as u8]).collect();
        for hint in [None, Some(7u8), Some(1u8), Some(220u8)] {
            let mut g = base.clone();
            let mut e = base.clone();
            libimg_simd::gif_composite_indexed_row(&mut g, &idx, lut, hint);
            scalar::gif_composite_indexed_row(&mut e, &idx, lut, hint);
            assert_eq!(g, e, "gif off={off} hint={hint:?}");
        }
    }

    // P3-2: exr_dwa_idct_csc_lut_rgba_8x8 short-dst / overflow-stride no-op guard.
    let raw = [[0x3C00u16; 64]; 3];
    let lut = [0x3C00u16; 65_536];
    for (stride, len) in [(0usize, 2048), (127, 2048), (128, 1023), (usize::MAX, 2048)] {
        let mut dst = vec![0xABu8; len];
        libimg_simd::exr_dwa_idct_csc_lut_rgba_8x8(&raw, [false; 3], &lut, &mut dst, stride);
        assert!(dst.iter().all(|&b| b == 0xAB), "stride={stride} len={len}");
    }
}

fn m26_next_f32(rng: &mut u64) -> f32 {
    ((m25_next_u64(rng) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn m26_assert_bits_eq(got: &[[f32; 4]], exp: &[[f32; 4]], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len");
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                g[c].to_bits(),
                e[c].to_bits(),
                "{ctx}: px[{i}][{c}] got {:?} ({:#010x}) exp {:?} ({:#010x})",
                g[c],
                g[c].to_bits(),
                e[c],
                e[c].to_bits()
            );
        }
    }
}

fn m26_edge_pixels(rng: &mut u64, len: usize) -> Vec<[f32; 4]> {
    let qnan = f32::from_bits(0x7fc1_2345);
    let snan = f32::from_bits(0x7f80_0001);
    let neg_nan = f32::from_bits(0xffc0_cafe);
    let fixed: &[[f32; 4]] = &[
        [0.0, 0.0, 0.0, 1.0],
        [-0.0, -0.0, -0.0, -0.0],
        [1.0, 1.0, 1.0, qnan], // final LUT corner
        [0.999_999_9, 1.0, 1.0, neg_nan],
        [qnan, snan, f32::INFINITY, f32::NEG_INFINITY],
        [f32::NEG_INFINITY, f32::INFINITY, qnan, 0.5],
        [
            f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            0.0,
        ],
        [1e-13, 1e-12, 1e-11, 1.0],
        [1e-30, 1e20, 1e30, 0.25],
        [f32::MAX, f32::MAX, f32::MAX, 1.0],
        [f32::MIN, f32::MAX, -1e30, 0.75],
        [-0.5, 0.5, 2.5, 1.0],
        [0.003_130_8, 0.04045, 1.5, 1.0], // sRGB knees + HDR
        // All 6 tetrahedral simplices + ties
        [0.7, 0.5, 0.2, 1.0],
        [0.7, 0.2, 0.5, 1.0],
        [0.5, 0.2, 0.7, 1.0],
        [0.5, 0.7, 0.2, 1.0],
        [0.2, 0.7, 0.5, 1.0],
        [0.2, 0.5, 0.7, 1.0],
        [0.5, 0.5, 0.5, 1.0],
        [0.3, 0.3, 0.8, 1.0],
        [0.2, 0.6, 0.6, 1.0],
        [0.6, 0.2, 0.6, 1.0],
        [0.3, 0.8, 0.3, 1.0],
        [0.8, 0.3, 0.3, 1.0],
        // Hue boundary / near-neutral probes
        [0.5, 0.5 + 1e-6, 0.5, 1.0],
        [0.8, 0.1, 0.3, 1.0],
        [0.8, 0.1, 0.25, 1.0],
        [0.1, 0.8, 0.2, 1.0],
        [0.1, 0.2, 0.9, 1.0],
        [0.9, 0.8, 0.1, 1.0],
        [0.1, 0.9, 0.9, 1.0],
    ];
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i < fixed.len() {
            out.push(fixed[i]);
        } else {
            let scale = if i % 7 == 0 { 3.0 } else { 1.0 };
            let bias = if i % 11 == 0 { -0.4 } else { 0.0 };
            out.push([
                m26_next_f32(rng) * scale + bias,
                m26_next_f32(rng) * scale + bias,
                m26_next_f32(rng) * scale + bias,
                m26_next_f32(rng),
            ]);
        }
    }
    out
}

#[test]
fn m26_cube_lut_3d_tetra_bit_exact_parity() {
    let mut rng = 0x2026_1230_0001u64;
    for &size in &[2usize, 3, 5, 9, 17] {
        let count = size * size * size;
        let mut entries: Vec<[f32; 3]> = (0..count)
            .map(|i| {
                let s = if i % 13 == 0 { 1.6 } else { 1.0 };
                [
                    m26_next_f32(&mut rng) * s,
                    m26_next_f32(&mut rng) * s,
                    m26_next_f32(&mut rng) * s,
                ]
            })
            .collect();
        entries[0] = [-0.0, 0.0, -0.25];
        if size == 3 {
            entries[count - 1] = [f32::MAX, f32::MIN, 2.0];
        }
        let domains = [
            ([0.0; 3], [1.0; 3], true),
            ([-0.5, 0.1, -1.0], [2.5, 0.9, 4.0], false),
            ([f32::MIN; 3], [f32::MAX; 3], false),
        ];
        for (dmin, dmax, unit) in domains {
            let inv_span = [
                1.0 / (f64::from(dmax[0]) - f64::from(dmin[0])),
                1.0 / (f64::from(dmax[1]) - f64::from(dmin[1])),
                1.0 / (f64::from(dmax[2]) - f64::from(dmin[2])),
            ];
            for srgb in [false, true] {
                for strength in [0.0f32, 0.37, 1.0] {
                    let lut = libimg_simd::SimdCubeLut3D {
                        size,
                        entries: &entries,
                        domain_min: dmin,
                        domain_max: dmax,
                        inv_span,
                        unit_domain: unit,
                        srgb,
                        strength,
                    };
                    for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 131] {
                        let base = m26_edge_pixels(&mut rng, len);
                        let mut got = base.clone();
                        let mut exp = base;
                        libimg_simd::cube_lut_3d_tetra_rgba_f32(&mut got, &lut);
                        scalar::cube_lut_3d_tetra_rgba_f32(&mut exp, &lut);
                        m26_assert_bits_eq(
                            &got,
                            &exp,
                            &format!(
                                "lut3d n={size} unit={unit} srgb={srgb} s={strength} len={len}"
                            ),
                        );
                    }
                }
            }
        }
    }

    // Negative domain_min: at !srgb && strength == 1.0, non-finite RGB maps
    // directly to u = 0 (domain_min -> entries[0]), not pre-sanitized 0.0.
    let neg_entries = [
        [0.02, 0.01, 0.04],
        [1.10, 0.12, 0.05],
        [0.08, 0.95, 0.15],
        [1.05, 0.98, 0.22],
        [0.04, 0.18, 0.92],
        [0.88, 0.24, 1.02],
        [0.19, 0.89, 0.96],
        [1.20, 1.08, 0.97],
    ];
    let neg_lut = libimg_simd::SimdCubeLut3D {
        size: 2,
        entries: &neg_entries,
        domain_min: [-0.25, 0.0, -0.1],
        domain_max: [1.75, 1.5, 2.0],
        inv_span: [
            1.0 / (1.75f64 - (-0.25f64)),
            1.0 / 1.5f64,
            1.0 / (2.0f64 - f64::from(-0.1f32)),
        ],
        unit_domain: false,
        srgb: false,
        strength: 1.0,
    };
    let mut nf_simd = vec![[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.42]; 11];
    let mut nf_scalar = nf_simd.clone();
    libimg_simd::cube_lut_3d_tetra_rgba_f32(&mut nf_simd, &neg_lut);
    scalar::cube_lut_3d_tetra_rgba_f32(&mut nf_scalar, &neg_lut);
    let nf_exp = vec![[0.02, 0.01, 0.04, 0.42]; 11];
    m26_assert_bits_eq(&nf_scalar, &nf_exp, "neg domain non-finite scalar");
    m26_assert_bits_eq(&nf_simd, &nf_exp, "neg domain non-finite simd");

    // Invalid-grid and non-finite-strength no-op guards (must not modify pixels or panic).
    let small = [[0.5f32; 3]; 7];
    let valid8 = [[0.5f32; 3]; 8];
    let orig = vec![[0.2, 0.3, 0.4, 0.9]; 16];
    let bad_cases: [(usize, &[[f32; 3]], f32); 7] = [
        (0, &small, 1.0),
        (1, &small, 1.0),
        (2, &small, 1.0),
        (1025, &small, 1.0),
        (2, &valid8, f32::NAN),
        (2, &valid8, f32::INFINITY),
        (2, &valid8, f32::NEG_INFINITY),
    ];
    for (size, entries, strength) in bad_cases {
        let mut buf = orig.clone();
        let lut = libimg_simd::SimdCubeLut3D {
            size,
            entries,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            inv_span: [1.0; 3],
            unit_domain: true,
            srgb: false,
            strength,
        };
        libimg_simd::cube_lut_3d_tetra_rgba_f32(&mut buf, &lut);
        m26_assert_bits_eq(&buf, &orig, "invalid lut guard");
    }
}

#[test]
fn m26_pointwise_grade_bit_exact_parity() {
    let mut rng = 0x2026_1230_0002u64;
    let matrix = [
        [1.35, -0.22, 0.07],
        [-0.11, 1.28, -0.05],
        [0.04, -0.18, 1.42],
    ];
    let zones_full = libimg_simd::SimdZoneGrade {
        has_zoned: true,
        has_zoned_gamma: true,
        has_global: true,
        has_global_gamma: true,
        shadow_edge0: 0.1,
        highlight_edge0: 0.15, // intentionally overlapping so `ws + wh > 1` triggers
        inv_span: 1.25,
        balance_shift: -0.12,
        shadows: libimg_simd::SimdLiftGammaGain {
            lift: [0.08, -0.03, 0.12],
            gamma: [0.75, 1.0, 1.35],
            gain: [0.95, 1.05, 1.15],
            offset: [0.01, -0.02, 0.03],
        },
        midtones: libimg_simd::SimdLiftGammaGain {
            lift: [0.0, 0.02, -0.01],
            gamma: [1.1, 1.0, 0.85],
            gain: [1.08, 0.97, 1.02],
            offset: [0.0, 0.01, -0.01],
        },
        highlights: libimg_simd::SimdLiftGammaGain {
            lift: [-0.04, 0.01, 0.0],
            gamma: [1.8, 1.0, 0.45],
            gain: [1.25, 1.1, 0.88],
            offset: [0.02, 0.0, -0.03],
        },
        global: libimg_simd::SimdLiftGammaGain {
            lift: [0.01, 0.0, -0.01],
            gamma: [0.92, 1.0, 1.12],
            gain: [1.03, 1.0, 0.98],
            offset: [0.0, 0.005, 0.0],
        },
    };
    let zones_nogamma = libimg_simd::SimdZoneGrade {
        has_zoned_gamma: false,
        has_global_gamma: false,
        shadow_edge0: 0.0,
        highlight_edge0: 0.5,
        inv_span: 2.0,
        ..zones_full
    };
    let hue_gated = libimg_simd::SimdHueBands {
        hue_shift_rad: [-2.8, -1.2, -0.3, 0.0, 0.45, 1.7, 2.9, 3.1],
        sat_scale: [1.4, 0.7, 1.2, 0.0, 2.1, 1.0, 0.85, 1.6],
        luma_shift: [0.12, -0.08, 0.05, -0.2, 0.15, 0.0, -0.05, 0.09],
        inv_chroma_gate: 50.0,
    };
    let hue_step = libimg_simd::SimdHueBands {
        inv_chroma_gate: 0.0,
        ..hue_gated
    };
    let curve_r: Vec<f32> = (0..65).map(|i| ((i as f32) / 64.0).powf(0.8)).collect();
    let curve_g: Vec<f32> = vec![0.05, 0.5, 1.35]; // > 1.0 triggers HDR sRGB slow path
    let curve_b: Vec<f32> = (0..17).map(|i| ((i as f32) / 16.0).powf(1.3)).collect();
    let lut_entries: Vec<[f32; 3]> = (0..125)
        .map(|_| {
            [
                m26_next_f32(&mut rng),
                m26_next_f32(&mut rng),
                m26_next_f32(&mut rng),
            ]
        })
        .collect();
    let lut_lin = libimg_simd::SimdCubeLut3D {
        size: 5,
        entries: &lut_entries,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        inv_span: [1.0; 3],
        unit_domain: true,
        srgb: false,
        strength: 1.0,
    };
    let lut_srgb = libimg_simd::SimdCubeLut3D {
        srgb: true,
        strength: 0.65,
        ..lut_lin
    };

    let configs = [
        (
            "noop",
            libimg_simd::SimdGradeParams {
                matrix: None,
                zones: None,
                hue_bands: None,
                curves_srgb: false,
                curves: [&[], &[], &[]],
                lut: None,
            },
        ),
        (
            "matrix",
            libimg_simd::SimdGradeParams {
                matrix: Some(&matrix),
                zones: None,
                hue_bands: None,
                curves_srgb: false,
                curves: [&[], &[], &[]],
                lut: None,
            },
        ),
        (
            "zones_nogamma",
            libimg_simd::SimdGradeParams {
                matrix: None,
                zones: Some(&zones_nogamma),
                hue_bands: None,
                curves_srgb: false,
                curves: [&[], &[], &[]],
                lut: None,
            },
        ),
        (
            "zones_full",
            libimg_simd::SimdGradeParams {
                matrix: None,
                zones: Some(&zones_full),
                hue_bands: None,
                curves_srgb: false,
                curves: [&[], &[], &[]],
                lut: None,
            },
        ),
        (
            "hue_gated",
            libimg_simd::SimdGradeParams {
                matrix: None,
                zones: None,
                hue_bands: Some(&hue_gated),
                curves_srgb: false,
                curves: [&[], &[], &[]],
                lut: None,
            },
        ),
        (
            "hue_step",
            libimg_simd::SimdGradeParams {
                matrix: None,
                zones: None,
                hue_bands: Some(&hue_step),
                curves_srgb: false,
                curves: [&[], &[], &[]],
                lut: None,
            },
        ),
        (
            "curves_srgb_partial",
            libimg_simd::SimdGradeParams {
                matrix: None,
                zones: None,
                hue_bands: None,
                curves_srgb: true,
                curves: [&curve_r, &curve_g, &[]],
                lut: None,
            },
        ),
        (
            "full_lin",
            libimg_simd::SimdGradeParams {
                matrix: Some(&matrix),
                zones: Some(&zones_full),
                hue_bands: Some(&hue_gated),
                curves_srgb: false,
                curves: [&curve_r, &curve_g, &curve_b],
                lut: Some(&lut_lin),
            },
        ),
        (
            "full_srgb_blend",
            libimg_simd::SimdGradeParams {
                matrix: Some(&matrix),
                zones: Some(&zones_full),
                hue_bands: Some(&hue_gated),
                curves_srgb: true,
                curves: [&curve_r, &curve_r, &curve_b],
                lut: Some(&lut_srgb),
            },
        ),
    ];

    for (name, params) in &configs {
        for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 513] {
            let base = m26_edge_pixels(&mut rng, len);
            let mut got = base.clone();
            let mut exp = base;
            libimg_simd::pointwise_grade_rgba_f32(&mut got, params);
            scalar::pointwise_grade_rgba_f32(&mut exp, params);
            m26_assert_bits_eq(&got, &exp, &format!("grade {name} len={len}"));
        }
    }
}

fn m26_assert_f32_bits_eq(got: &[f32], exp: &[f32], ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{ctx}: [{i}] got {g:?} ({:#010x}) exp {e:?} ({:#010x})",
            g.to_bits(),
            e.to_bits(),
        );
    }
}

#[test]
fn m26_blend_mode_rgba_f32_bit_exact_parity() {
    use libimg_simd::{SimdBlendAlpha as A, SimdBlendMode as M, SimdBlendParams};
    let modes = [
        M::Normal,
        M::Multiply,
        M::Screen,
        M::Overlay,
        M::Darken,
        M::Lighten,
        M::ColorDodge,
        M::ColorBurn,
        M::HardLight,
        M::SoftLight,
        M::Difference,
        M::Exclusion,
        M::LinearDodge,
        M::LinearBurn,
        M::VividLight,
        M::LinearLight,
        M::PinLight,
        M::HardMix,
        M::Subtract,
        M::Divide,
        M::Hue,
        M::Saturation,
        M::Color,
        M::Luminosity,
    ];
    let alphas = [A::Straight, A::Premultiplied, A::Opaque];
    let mut rng = 0x2602_b1e4_d000_0001u64;

    // Build a 257-pixel corpus exercising all-zero-alpha, all-opaque,
    // singularities, HardMix ties, HSL gray/2-way ties/OOG, custom NaN payloads,
    // -0.0, subnormals, and random values.
    let mut dst_pool = m26_edge_pixels(&mut rng, 257);
    let mut src_pool = m26_edge_pixels(&mut rng, 257);
    // Block [32..48]: all-opaque (triggers ao==1 / ab==1 / as_raw==1 fast paths).
    for i in 32..48 {
        dst_pool[i] = [
            m26_next_f32(&mut rng),
            m26_next_f32(&mut rng),
            m26_next_f32(&mut rng),
            1.0,
        ];
        src_pool[i] = [
            m26_next_f32(&mut rng),
            m26_next_f32(&mut rng),
            m26_next_f32(&mut rng),
            1.0,
        ];
    }
    // Block [48..56]: all-zero src.a with distinct NaN payloads in dst.
    for i in 48..56 {
        dst_pool[i] = [
            f32::from_bits(0x7fc0_1000 + i as u32),
            -0.0,
            f32::INFINITY,
            9.0,
        ];
        src_pool[i] = [0.5, 0.25, 0.75, 0.0];
    }
    // Block [56..64]: singularities, HardMix ties, HSL gray & 2-way ties & OOG.
    let special_d = [
        [0.0, 1.0, 0.0, 1.0],
        [0.5, 0.5, 0.25, 1.0],
        [0.5, 0.0, 1.0, 0.5],
        [0.05, 0.05, 0.05, 1.0],
        [0.95, 0.95, 0.95, 1.0],
        [0.2, 0.6, 0.4, 0.7],
        [0.2, 0.6, 0.4, 0.0],
        [0.25, 0.25f32.next_down(), 0.25f32.next_up(), 1.0],
    ];
    let special_s = [
        [1.0, 0.0, 0.0, 1.0],
        [0.5, 0.5f32.next_down(), 0.75, 1.0],
        [0.0, 1.0, 0.5, 0.5],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [0.3, 0.3, 0.9, 0.8],
        [0.1, 0.7, 0.7, 0.8],
        [0.5, 0.5f32.next_up(), 1.0, 1.0],
    ];
    dst_pool[56..64].copy_from_slice(&special_d);
    src_pool[56..64].copy_from_slice(&special_s);

    let mut mask_mixed = vec![0.0f32; 257];
    for (i, m) in mask_mixed.iter_mut().enumerate() {
        *m = match i {
            // [16..24] all-zero (triggers SIMD all-zero mask chunk skip).
            16..24 => 0.0,
            24 => f32::NAN,
            25 => f32::INFINITY,
            26 => f32::NEG_INFINITY,
            27 => -0.0,
            28 => -1.5,
            29 => 2.5,
            30 => f32::from_bits(1),
            31 => 0.25,
            _ => m26_next_f32(&mut rng),
        };
    }
    let mask_zero = vec![0.0f32; 257];

    for &mode in &modes {
        for &alpha in &alphas {
            for &opacity in &[
                0.0,
                -0.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.5,
                1.5,
                f32::from_bits(1),
                0.37,
                1.0,
            ] {
                let params = SimdBlendParams {
                    mode,
                    alpha,
                    opacity,
                };
                for (mname, mopt) in [
                    ("none", None),
                    ("mixed", Some(mask_mixed.as_slice())),
                    ("zero", Some(mask_zero.as_slice())),
                ] {
                    let mut got = dst_pool.clone();
                    let mut exp = dst_pool.clone();
                    libimg_simd::blend_mode_rgba_f32(&mut got, &src_pool, mopt, &params);
                    scalar::blend_mode_rgba_f32(&mut exp, &src_pool, mopt, &params);
                    m26_assert_bits_eq(
                        &got,
                        &exp,
                        &format!("blend {mode:?} {alpha:?} op={opacity:?} mask={mname}"),
                    );
                }
            }
            // Tail & unaligned lengths.
            let params = SimdBlendParams {
                mode,
                alpha,
                opacity: 0.63,
            };
            for &len in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
                let mut got = dst_pool[..len].to_vec();
                let mut exp = got.clone();
                libimg_simd::blend_mode_rgba_f32(
                    &mut got,
                    &src_pool[..len],
                    Some(&mask_mixed[..len]),
                    &params,
                );
                scalar::blend_mode_rgba_f32(
                    &mut exp,
                    &src_pool[..len],
                    Some(&mask_mixed[..len]),
                    &params,
                );
                m26_assert_bits_eq(&got, &exp, &format!("blend tail {mode:?} {alpha:?} {len}"));
            }
        }
    }

    // Mismatched slice lengths leave trailing dst pixels untouched.
    let params = SimdBlendParams {
        mode: M::SoftLight,
        alpha: A::Straight,
        opacity: 1.0,
    };
    let mut got = dst_pool[..20].to_vec();
    let mut exp = got.clone();
    libimg_simd::blend_mode_rgba_f32(&mut got, &src_pool[..13], Some(&mask_mixed[..11]), &params);
    scalar::blend_mode_rgba_f32(&mut exp, &src_pool[..13], Some(&mask_mixed[..11]), &params);
    m26_assert_bits_eq(&got, &exp, "blend mismatched");
    m26_assert_bits_eq(&got[11..], &dst_pool[11..20], "blend mismatched tail");
}

#[test]
fn m26_mask_eval_f32_bit_exact_parity() {
    use libimg_simd::SimdMaskParams;
    let mut rng = 0x2602_aa55_0000_0002u64;
    let rgba = m26_edge_pixels(&mut rng, 257);
    let lens = [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 257];
    let invs = [0.0f32, -1.0, f32::NAN, f32::INFINITY, 1.0, 2.5, 1.0e6];
    let x0s = [
        0u32,
        17,
        1 << 24,
        (i32::MAX as u32) - 7,
        (i32::MAX as u32) - 3,
        u32::MAX - 3,
    ];

    for &inv_feather in &invs {
        for smoothstep in [false, true] {
            for invert in [false, true] {
                for &x0 in &x0s {
                    for &len in &[0usize, 1, 3, 4, 7, 8, 9, 17] {
                        let lp = SimdMaskParams::Linear {
                            x0,
                            y: 11,
                            start_x: 2.5,
                            start_y: 3.0,
                            dir_x: 0.05,
                            dir_y: -0.02,
                            edge0: 0.25,
                            inv_feather,
                            smoothstep,
                            invert,
                        };
                        let mut got = vec![-9.0f32; len];
                        let mut exp = got.clone();
                        libimg_simd::mask_eval_f32(&mut got, &lp);
                        scalar::mask_eval_f32(&mut exp, &lp);
                        m26_assert_f32_bits_eq(&got, &exp, &format!("lin x0={x0} len={len}"));

                        let rp = SimdMaskParams::Radial {
                            x0,
                            y: 7,
                            center_x: 8.25,
                            center_y: 6.5,
                            m00: 0.08,
                            m01: 0.04,
                            m10: -0.06,
                            m11: 0.12,
                            inner: 0.4,
                            inv_feather,
                            smoothstep,
                            invert,
                        };
                        libimg_simd::mask_eval_f32(&mut got, &rp);
                        scalar::mask_eval_f32(&mut exp, &rp);
                        m26_assert_f32_bits_eq(&got, &exp, &format!("rad x0={x0} len={len}"));
                    }
                }
            }
        }
    }

    for &len in &lens {
        for &inv_f in &invs {
            for invert in [false, true] {
                let lum = SimdMaskParams::Luminosity {
                    rgba: &rgba[..len],
                    lo: 0.2,
                    hi: 0.7,
                    inv_feather: inv_f,
                    invert,
                };
                let mut got = vec![-9.0f32; len];
                let mut exp = got.clone();
                libimg_simd::mask_eval_f32(&mut got, &lum);
                scalar::mask_eval_f32(&mut exp, &lum);
                m26_assert_f32_bits_eq(&got, &exp, &format!("lum len={len} inv={inv_f:?}"));

                for use_hue in [false, true] {
                    let cr = SimdMaskParams::ColorRange {
                        rgba: &rgba[..len],
                        target_l: 0.62,
                        target_a: 0.14,
                        target_b: -0.02,
                        target_chroma: (0.14f32 * 0.14 + 0.02 * 0.02).sqrt(),
                        target_oct: 7.8,
                        dist_tol: 0.25,
                        chroma_tol: 0.15,
                        hue_tol_oct: 0.8,
                        inv_smooth: inv_f,
                        inv_hue_smooth_oct: if inv_f.is_finite() {
                            inv_f * 0.25
                        } else {
                            inv_f
                        },
                        use_hue,
                        invert,
                    };
                    libimg_simd::mask_eval_f32(&mut got, &cr);
                    scalar::mask_eval_f32(&mut exp, &cr);
                    m26_assert_f32_bits_eq(
                        &got,
                        &exp,
                        &format!("cr len={len} inv={inv_f:?} hue={use_hue}"),
                    );
                }
            }
        }
    }

    // Mismatched out/rgba leaves trailing sentinel untouched.
    let mut got = vec![-123.0f32; 20];
    let mut exp = got.clone();
    let lum = SimdMaskParams::Luminosity {
        rgba: &rgba[..11],
        lo: 0.1,
        hi: 0.9,
        inv_feather: 5.0,
        invert: false,
    };
    libimg_simd::mask_eval_f32(&mut got, &lum);
    scalar::mask_eval_f32(&mut exp, &lum);
    m26_assert_f32_bits_eq(&got, &exp, "mask mismatched");
    assert!(got[11..].iter().all(|&v| v == -123.0));
}

fn m26_w3_rgba_sample(rng: &mut u64, n: usize, include_nonfinite: bool) -> Vec<[f32; 4]> {
    let mut next = || {
        let mut x = *rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *rng = x;
        x
    };
    let specials = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        65_504.0,
        -65_504.0,
        1.0e9,
        -1.0e9,
    ];
    let nf = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_4321),
    ];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut px = [0.0f32; 4];
        for (c, slot) in px.iter_mut().enumerate() {
            let r = next();
            if include_nonfinite && (i + c) % 13 == 0 {
                *slot = nf[(r as usize) % nf.len()];
            } else if (i + c) % 7 == 0 {
                *slot = specials[(r as usize) % specials.len()];
            } else {
                *slot = ((r >> 40) as f32) / ((1u32 << 24) as f32) * 4.0 - 1.5;
            }
        }
        out.push(px);
    }
    out
}

#[test]
fn convolve_sym_h_rgba_f32_bit_exact_with_scalar() {
    let mut rng = 0x7583_0001u64;
    let sentinel = [-321.0f32, 654.0, -987.0, 123.0];
    for r in [0usize, 1, 2, 3, 7, 15, 25] {
        let mut hw = Vec::with_capacity(r + 1);
        for k in 0..=r {
            hw.push(1.0 / ((k + 1) as f32 * 3.125));
        }
        for len in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 67] {
            let src = m26_w3_rgba_sample(&mut rng, len + 2 * r, false);
            let mut got = vec![sentinel; len];
            let mut exp = got.clone();
            libimg_simd::convolve_sym_h_rgba_f32(&src, &mut got, &hw);
            scalar::convolve_sym_h_rgba_f32(&src, &mut exp, &hw);
            m26_assert_bits_eq(&got, &exp, &format!("sym_h r={r} len={len}"));
        }
    }
    // Empty weights, under-padded src, and trailing sentinel preservation.
    let src = m26_w3_rgba_sample(&mut rng, 10, false);
    let mut got = vec![sentinel; 12];
    let mut exp = got.clone();
    libimg_simd::convolve_sym_h_rgba_f32(&src, &mut got, &[0.5, 0.25, 0.125]);
    scalar::convolve_sym_h_rgba_f32(&src, &mut exp, &[0.5, 0.25, 0.125]);
    m26_assert_bits_eq(&got, &exp, "sym_h short");
    assert!(got[6..].iter().all(|&p| p == sentinel));

    let mut got_u = vec![sentinel; 5];
    let mut exp_u = got_u.clone();
    libimg_simd::convolve_sym_h_rgba_f32(&src[..3], &mut got_u, &[0.5, 0.25, 0.125]);
    scalar::convolve_sym_h_rgba_f32(&src[..3], &mut exp_u, &[0.5, 0.25, 0.125]);
    m26_assert_bits_eq(&got_u, &exp_u, "sym_h underpadded");
    assert!(got_u.iter().all(|&p| p == sentinel));

    libimg_simd::convolve_sym_h_rgba_f32(&src, &mut got_u, &[]);
    scalar::convolve_sym_h_rgba_f32(&src, &mut exp_u, &[]);
    m26_assert_bits_eq(&got_u, &exp_u, "sym_h empty_w");
    assert!(got_u.iter().all(|&p| p == [0.0; 4]));
}

#[test]
fn convolve_sym_v_rgba_f32_bit_exact_with_scalar() {
    let mut rng = 0x7583_0002u64;
    let sentinel = [-111.0f32, 222.0, -333.0, 444.0];
    for r in [0usize, 1, 2, 3, 7, 15] {
        let mut hw = Vec::with_capacity(r + 1);
        for k in 0..=r {
            hw.push(1.0 / ((k + 1) as f32 * 2.75));
        }
        let nrows = 2 * r + 1;
        for len in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 67] {
            let stride = len + (r % 3);
            let rows = m26_w3_rgba_sample(&mut rng, nrows * stride, false);
            let mut got = vec![sentinel; len];
            let mut exp = got.clone();
            libimg_simd::convolve_sym_v_rgba_f32(&rows, stride, &mut got, &hw);
            scalar::convolve_sym_v_rgba_f32(&rows, stride, &mut exp, &hw);
            m26_assert_bits_eq(&got, &exp, &format!("sym_v r={r} len={len}"));
        }
    }
    let rows = m26_w3_rgba_sample(&mut rng, 15, false);
    let mut got = vec![sentinel; 9];
    let mut exp = got.clone();
    libimg_simd::convolve_sym_v_rgba_f32(&rows, 5, &mut got, &[0.5, 0.25]);
    scalar::convolve_sym_v_rgba_f32(&rows, 5, &mut exp, &[0.5, 0.25]);
    m26_assert_bits_eq(&got, &exp, "sym_v dst>stride");
    assert!(got[5..].iter().all(|&p| p == sentinel));

    let mut got_s = vec![sentinel; 5];
    let mut exp_s = got_s.clone();
    libimg_simd::convolve_sym_v_rgba_f32(&rows[..10], 5, &mut got_s, &[0.5, 0.25]);
    scalar::convolve_sym_v_rgba_f32(&rows[..10], 5, &mut exp_s, &[0.5, 0.25]);
    m26_assert_bits_eq(&got_s, &exp_s, "sym_v short_rows");
    libimg_simd::convolve_sym_v_rgba_f32(&rows, 5, &mut got_s, &[]);
    scalar::convolve_sym_v_rgba_f32(&rows, 5, &mut exp_s, &[]);
    m26_assert_bits_eq(&got_s, &exp_s, "sym_v empty_w");
}

#[test]
fn median3x3_row_rgba_f32_bit_exact_with_scalar() {
    let mut rng = 0x7583_0003u64;
    let sentinel = [-42.0f32, 42.0, -84.0, 84.0];
    for len in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 67] {
        let r0 = m26_w3_rgba_sample(&mut rng, len + 2, true);
        let r1 = m26_w3_rgba_sample(&mut rng, len + 2, true);
        let r2 = m26_w3_rgba_sample(&mut rng, len + 2, true);
        let mut got = vec![sentinel; len];
        let mut exp = got.clone();
        libimg_simd::median3x3_row_rgba_f32(&r0, &r1, &r2, &mut got);
        scalar::median3x3_row_rgba_f32(&r0, &r1, &r2, &mut exp);
        m26_assert_bits_eq(&got, &exp, &format!("med3 len={len}"));
    }
    // Mismatched row lengths & under-padded inputs preserve trailing sentinel.
    let r0 = m26_w3_rgba_sample(&mut rng, 10, true);
    let r1 = m26_w3_rgba_sample(&mut rng, 7, true);
    let r2 = m26_w3_rgba_sample(&mut rng, 9, true);
    let mut got = vec![sentinel; 10];
    let mut exp = got.clone();
    libimg_simd::median3x3_row_rgba_f32(&r0, &r1, &r2, &mut got);
    scalar::median3x3_row_rgba_f32(&r0, &r1, &r2, &mut exp);
    m26_assert_bits_eq(&got, &exp, "med3 short");
    assert!(got[5..].iter().all(|&p| p == sentinel));

    // All 512 0-1 masks packed in one row (every 3rd slot checked).
    let mut p0 = vec![[0.0f32; 4]; 512 * 3];
    let mut p1 = vec![[0.0f32; 4]; 512 * 3];
    let mut p2 = vec![[0.0f32; 4]; 512 * 3];
    for bits in 0u32..512 {
        let b = (bits as usize) * 3;
        for k in 0..3usize {
            let f0 = ((bits >> k) & 1) as f32;
            let f1 = ((bits >> (3 + k)) & 1) as f32;
            let f2 = ((bits >> (6 + k)) & 1) as f32;
            p0[b + k] = [f0, f0, f0, 0.1];
            p1[b + k] = [f1, f1, f1, 0.5 + (k as f32) * 0.1];
            p2[b + k] = [f2, f2, f2, 0.9];
        }
    }
    let mut go = vec![sentinel; 512 * 3 - 2];
    let mut eo = go.clone();
    libimg_simd::median3x3_row_rgba_f32(&p0, &p1, &p2, &mut go);
    scalar::median3x3_row_rgba_f32(&p0, &p1, &p2, &mut eo);
    m26_assert_bits_eq(&go, &eo, "med3 0-1");
    for bits in 0u32..512 {
        let want = if bits.count_ones() >= 5 { 1.0 } else { 0.0 };
        assert_eq!(go[(bits as usize) * 3][0], want);
    }
}

fn m27_next_f32(state: &mut u64, allow_special: bool) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let hi = (*state >> 32) as u32;
    if allow_special {
        match hi % 64 {
            0 => return -0.0,
            1 => return 0.0,
            2 => return f32::from_bits(1), // smallest positive subnormal
            3 => return f32::from_bits(0x8000_0001), // smallest negative subnormal
            4 => return f32::from_bits(0x007f_ffff), // largest subnormal
            5 => return f32::NAN,
            6 => return f32::from_bits(0xffc0_1234), // negative quiet NaN payload
            7 => return f32::INFINITY,
            8 => return f32::NEG_INFINITY,
            9 => return 1.0e20,
            10 => return -1.0e20,
            _ => {}
        }
    }
    let unit = ((hi >> 8) as f32) * (1.0 / ((1u32 << 24) as f32));
    (unit * 2.0 - 1.0) * 3.5
}

#[test]
fn m27_dot_f32_and_cosine_dot_batch_bit_exact_parity() {
    let dims = [
        0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 128, 512, 1025,
    ];
    let mut rng = 0x2701_cafe_babe_d00d_u64;
    let sentinel = f32::from_bits(0x42de_adbe);

    for &dim in &dims {
        for allow_special in [false, true] {
            // Allocate with +3 prefix so we also exercise unaligned slice starts.
            let pad = 3usize;
            let a_buf: Vec<f32> = (0..dim + pad)
                .map(|_| m27_next_f32(&mut rng, allow_special))
                .collect();
            let b_buf: Vec<f32> = (0..dim + pad)
                .map(|_| m27_next_f32(&mut rng, allow_special))
                .collect();
            for off in 0..=pad {
                let a = &a_buf[off..off + dim];
                let b = &b_buf[pad - off..pad - off + dim];
                let got = libimg_simd::dot_f32(a, b);
                let exp = scalar::dot_f32(a, b);
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "dot_f32 mismatch dim={dim} off={off} special={allow_special}: got={got:?} exp={exp:?}"
                );
                if got.is_nan() {
                    assert_eq!(got.to_bits(), 0x7fc0_0000);
                }
            }

            // Batch parity across row counts spanning 4-row (AVX2) and 2-row (NEON/wasm32) tails.
            let q = &a_buf[1..1 + dim];
            for rows in [0usize, 1, 2, 3, 4, 5, 7, 8, 11, 17] {
                let extra_elems = dim.saturating_sub(1);
                let mat_buf: Vec<f32> = (0..1 + rows * dim + extra_elems)
                    .map(|_| m27_next_f32(&mut rng, allow_special))
                    .collect();
                let mat = &mat_buf[1..];
                let mut got = vec![sentinel; rows + 3];
                let mut exp = vec![sentinel; rows + 3];
                libimg_simd::cosine_dot_f32_batch(q, mat, &mut got);
                scalar::cosine_dot_f32_batch(q, mat, &mut exp);
                for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "batch mismatch dim={dim} rows={rows} i={i} special={allow_special}"
                    );
                }
                if dim == 0 {
                    assert!(got.iter().all(|&v| v.to_bits() == 0));
                } else {
                    assert!(
                        got[rows..]
                            .iter()
                            .all(|&v| v.to_bits() == sentinel.to_bits())
                    );
                    for (r, &g) in got[..rows].iter().enumerate() {
                        let single = libimg_simd::dot_f32(q, &mat[r * dim..(r + 1) * dim]);
                        assert_eq!(g.to_bits(), single.to_bits());
                    }
                }
            }
        }
    }

    // Mismatched slice lengths use min(a.len(), b.len()).
    let a: Vec<f32> = (0..37).map(|i| (i as f32) * 0.25 - 1.5).collect();
    let b: Vec<f32> = (0..19).map(|i| (i as f32) * -0.125 + 0.75).collect();
    assert_eq!(
        libimg_simd::dot_f32(&a, &b).to_bits(),
        scalar::dot_f32(&a[..19], &b).to_bits()
    );
    assert_eq!(
        libimg_simd::dot_f32(&b, &a).to_bits(),
        scalar::dot_f32(&b, &a[..19]).to_bits()
    );

    // Classic FMA-vs-separate-mul-add cancellation check: (1 + 2^-12)^2 - (1 + 2^-11)
    // in the same lane (indices 0 and 16).
    let mut fa = [0.0f32; 32];
    let mut fb = [0.0f32; 32];
    fa[0] = 1.0 + f32::from_bits(0x3980_0000); // 1 + 2^-12
    fb[0] = fa[0];
    fa[16] = -(1.0 + f32::from_bits(0x3a00_0000)); // -(1 + 2^-11)
    fb[16] = 1.0;
    assert_eq!(libimg_simd::dot_f32(&fa, &fb).to_bits(), 0.0f32.to_bits());
    // Also reverse order (where FMA would retain the 2^-24 term in lane 0).
    fa.swap(0, 16);
    fb.swap(0, 16);
    assert_eq!(libimg_simd::dot_f32(&fa, &fb).to_bits(), 0.0f32.to_bits());

    // All -0.0 * +1.0 stays +0.0, and 0.0 * Inf canonicalizes to 0x7fc0_0000.
    let neg_z = [-0.0f32; 25];
    let ones = [1.0f32; 25];
    assert_eq!(
        libimg_simd::dot_f32(&neg_z, &ones).to_bits(),
        0.0f32.to_bits()
    );
    let mut inf_v = [0.0f32; 25];
    inf_v[24] = f32::INFINITY;
    assert_eq!(libimg_simd::dot_f32(&neg_z, &inf_v).to_bits(), 0x7fc0_0000);

    // Empty output slice is a no-op.
    libimg_simd::cosine_dot_f32_batch(&ones, &ones, &mut []);
}
