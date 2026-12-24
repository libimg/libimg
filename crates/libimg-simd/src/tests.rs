use crate::{
    SimdIsa, active_isa, affine_4x4_rgba_f32, alpha_u8_to_f32_scan, color_matrix_3x3_rgba_f32,
    convolve_h_rgba_f32, convolve_v_row_rgba_f32, gain_bias_rgba_f32, masked_lerp_rgba_f32,
    rgb_u8_to_rgba_f32, rgba_f32_to_rgb_u8, rgba_f32_to_u8, rgba_u8_to_f32, scalar,
};

/// Deterministic SplitMix64 PRNG for reproducible fuzz-style differential tests without external deps.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }

    /// Uniform-ish `f32` in `[lo, hi]`.
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        lo + unit * (hi - lo)
    }

    fn next_rgba(&mut self, lo: f32, hi: f32) -> [f32; 4] {
        [
            self.next_f32(lo, hi),
            self.next_f32(lo, hi),
            self.next_f32(lo, hi),
            self.next_f32(lo, hi),
        ]
    }
}

fn assert_rgba_close(actual: &[[f32; 4]], expected: &[[f32; 4]], tol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        for c in 0..4 {
            let diff = (a[c] - e[c]).abs();
            assert!(
                diff <= tol,
                "{ctx}: pixel {i} ch {c}: actual={} expected={} diff={diff} > tol={tol}",
                a[c],
                e[c],
            );
        }
    }
}

fn assert_rgba_bits_eq(actual: &[[f32; 4]], expected: &[[f32; 4]], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                a[c].to_bits(),
                e[c].to_bits(),
                "{ctx}: pixel {i} ch {c}: actual={} ({:#010x}) expected={} ({:#010x})",
                a[c],
                a[c].to_bits(),
                e[c],
                e[c].to_bits(),
            );
        }
    }
}

/// Abstracts a complete kernel backend so tests verify public dispatch, scalar, SSE4.2, and
/// AVX2+FMA identically on every length and edge case.
#[allow(clippy::type_complexity)]
struct Backend {
    name: &'static str,
    rgba_u8_to_f32: fn(&[u8], &mut [[f32; 4]]),
    rgb_u8_to_rgba_f32: fn(&[u8], &mut [[f32; 4]]),
    rgba_f32_to_u8: fn(&[[f32; 4]], &mut [u8]),
    rgba_f32_to_rgb_u8: fn(&[[f32; 4]], &mut [u8]),
    gain_bias: fn(&mut [[f32; 4]], [f32; 4], [f32; 4]),
    color_matrix_3x3: fn(&mut [[f32; 4]], [[f32; 3]; 3]),
    affine_4x4: fn(&mut [[f32; 4]], [[f32; 4]; 4], [f32; 4]),
    masked_lerp: fn(&mut [[f32; 4]], &[[f32; 4]], &[f32]),
    alpha_scan: fn(&[u8], &mut [f32]) -> (bool, bool),
    convolve_h: fn(&[[f32; 4]], &mut [[f32; 4]], &[f32]),
    convolve_v: fn(&[&[[f32; 4]]], &mut [[f32; 4]], &[f32]),
}

fn available_backends() -> Vec<Backend> {
    #[allow(unused_mut)]
    let mut out = vec![
        Backend {
            name: "dispatch",
            rgba_u8_to_f32,
            rgb_u8_to_rgba_f32,
            rgba_f32_to_u8,
            rgba_f32_to_rgb_u8,
            gain_bias: gain_bias_rgba_f32,
            color_matrix_3x3: color_matrix_3x3_rgba_f32,
            affine_4x4: affine_4x4_rgba_f32,
            masked_lerp: masked_lerp_rgba_f32,
            alpha_scan: alpha_u8_to_f32_scan,
            convolve_h: convolve_h_rgba_f32,
            convolve_v: convolve_v_row_rgba_f32,
        },
        Backend {
            name: "scalar",
            rgba_u8_to_f32: scalar::rgba_u8_to_f32,
            rgb_u8_to_rgba_f32: scalar::rgb_u8_to_rgba_f32,
            rgba_f32_to_u8: scalar::rgba_f32_to_u8,
            rgba_f32_to_rgb_u8: scalar::rgba_f32_to_rgb_u8,
            gain_bias: scalar::gain_bias_rgba_f32,
            color_matrix_3x3: scalar::color_matrix_3x3_rgba_f32,
            affine_4x4: scalar::affine_4x4_rgba_f32,
            masked_lerp: scalar::masked_lerp_rgba_f32,
            alpha_scan: scalar::alpha_u8_to_f32_scan,
            convolve_h: scalar::convolve_h_rgba_f32,
            convolve_v: scalar::convolve_v_row_rgba_f32,
        },
    ];

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            use crate::x86_64::sse42;
            macro_rules! sse_fn {
                (|$($arg:ident),+| $call:expr) => {
                    |$($arg),+| {
                        // SAFETY: Closure is registered only when SSE4.2 is detected at runtime.
                        unsafe { $call }
                    }
                };
            }
            out.push(Backend {
                name: "x86_64::sse42",
                rgba_u8_to_f32: sse_fn!(|s, d| sse42::rgba_u8_to_f32(s, d)),
                rgb_u8_to_rgba_f32: sse_fn!(|s, d| sse42::rgb_u8_to_rgba_f32(s, d)),
                rgba_f32_to_u8: sse_fn!(|s, d| sse42::rgba_f32_to_u8(s, d)),
                rgba_f32_to_rgb_u8: sse_fn!(|s, d| sse42::rgba_f32_to_rgb_u8(s, d)),
                gain_bias: sse_fn!(|p, g, b| sse42::gain_bias_rgba_f32(p, g, b)),
                color_matrix_3x3: sse_fn!(|p, m| sse42::color_matrix_3x3_rgba_f32(p, m)),
                affine_4x4: sse_fn!(|p, m, b| sse42::affine_4x4_rgba_f32(p, m, b)),
                masked_lerp: sse_fn!(|d, s, a| sse42::masked_lerp_rgba_f32(d, s, a)),
                alpha_scan: sse_fn!(|s, d| sse42::alpha_u8_to_f32_scan(s, d)),
                convolve_h: sse_fn!(|s, d, k| sse42::convolve_h_rgba_f32(s, d, k)),
                convolve_v: sse_fn!(|s, d, k| sse42::convolve_v_row_rgba_f32(s, d, k)),
            });
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            use crate::x86_64::avx2;
            macro_rules! avx_fn {
                (|$($arg:ident),+| $call:expr) => {
                    |$($arg),+| {
                        // SAFETY: Closure is registered only when AVX2+FMA are detected at runtime.
                        unsafe { $call }
                    }
                };
            }
            out.push(Backend {
                name: "x86_64::avx2_fma",
                rgba_u8_to_f32: avx_fn!(|s, d| avx2::rgba_u8_to_f32(s, d)),
                rgb_u8_to_rgba_f32: avx_fn!(|s, d| avx2::rgb_u8_to_rgba_f32(s, d)),
                rgba_f32_to_u8: avx_fn!(|s, d| avx2::rgba_f32_to_u8(s, d)),
                rgba_f32_to_rgb_u8: avx_fn!(|s, d| avx2::rgba_f32_to_rgb_u8(s, d)),
                gain_bias: avx_fn!(|p, g, b| avx2::gain_bias_rgba_f32(p, g, b)),
                color_matrix_3x3: avx_fn!(|p, m| avx2::color_matrix_3x3_rgba_f32(p, m)),
                affine_4x4: avx_fn!(|p, m, b| avx2::affine_4x4_rgba_f32(p, m, b)),
                masked_lerp: avx_fn!(|d, s, a| avx2::masked_lerp_rgba_f32(d, s, a)),
                alpha_scan: avx_fn!(|s, d| avx2::alpha_u8_to_f32_scan(s, d)),
                convolve_h: avx_fn!(|s, d, k| avx2::convolve_h_rgba_f32(s, d, k)),
                convolve_v: avx_fn!(|s, d, k| avx2::convolve_v_row_rgba_f32(s, d, k)),
            });
        }
    }

    out
}

fn test_lengths() -> Vec<usize> {
    let mut lens: Vec<usize> = (0..=257).collect();
    lens.push(513);
    lens
}

#[test]
fn active_isa_matches_platform_detection() {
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
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            assert_eq!(isa, SimdIsa::Neon);
        } else {
            assert_eq!(isa, SimdIsa::Scalar);
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert_eq!(isa, SimdIsa::WasmSimd128);
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    assert_eq!(isa, SimdIsa::Scalar);
}

#[test]
fn u8_to_f32_and_back_bit_exact_across_all_tails_and_alignments() {
    let backends = available_backends();
    let mut rng = Rng::new(0x51A0_0001);

    // Exhaustive 0..=255 round-trip check across RGBA and RGB.
    let all_bytes: Vec<u8> = (0..=255u8).collect();
    let mut all_rgb = Vec::with_capacity(256 * 3);
    for v in 0..=255u8 {
        all_rgb.extend_from_slice(&[v, 255u8.wrapping_sub(v), v.wrapping_mul(37)]);
    }
    for b in &backends {
        let mut f = vec![[-1.0f32; 4]; 64];
        (b.rgba_u8_to_f32)(&all_bytes, &mut f);
        let mut ref_f = vec![[-1.0f32; 4]; 64];
        scalar::rgba_u8_to_f32(&all_bytes, &mut ref_f);
        assert_rgba_bits_eq(&f, &ref_f, b.name);

        let mut rt = vec![0xAAu8; 256];
        (b.rgba_f32_to_u8)(&f, &mut rt);
        assert_eq!(rt, all_bytes, "{}: exhaustive rgba roundtrip", b.name);

        let mut rf = vec![[-1.0f32; 4]; 256];
        (b.rgb_u8_to_rgba_f32)(&all_rgb, &mut rf);
        let mut ref_rf = vec![[-1.0f32; 4]; 256];
        scalar::rgb_u8_to_rgba_f32(&all_rgb, &mut ref_rf);
        assert_rgba_bits_eq(&rf, &ref_rf, b.name);

        let mut rgb_rt = vec![0x55u8; 256 * 3];
        (b.rgba_f32_to_rgb_u8)(&rf, &mut rgb_rt);
        assert_eq!(rgb_rt, all_rgb, "{}: exhaustive rgb roundtrip", b.name);
    }

    // All tail lengths, plus unaligned byte offsets and sentinel guards.
    for n in test_lengths() {
        let align_off = n % 17;
        let mut rgba_buf = vec![0xCCu8; align_off + n * 4 + 7];
        for byte in &mut rgba_buf[align_off..align_off + n * 4] {
            *byte = rng.next_u8();
        }
        // Include 0..3 trailing non-pixel bytes to verify truncated tail handling.
        let extra = n % 4;
        let rgba_src = &rgba_buf[align_off..align_off + n * 4 + extra];

        let mut ref_rgba_f = vec![[-9.0f32; 4]; n + 2];
        scalar::rgba_u8_to_f32(rgba_src, &mut ref_rgba_f);

        let mut rgb_buf = vec![0xDDu8; align_off + n * 3 + 7];
        for byte in &mut rgb_buf[align_off..align_off + n * 3] {
            *byte = rng.next_u8();
        }
        let rgb_extra = n % 3;
        let rgb_src = &rgb_buf[align_off..align_off + n * 3 + rgb_extra];

        let mut ref_rgb_f = vec![[-9.0f32; 4]; n + 2];
        scalar::rgb_u8_to_rgba_f32(rgb_src, &mut ref_rgb_f);

        for b in &backends {
            let mut got = vec![[-9.0f32; 4]; n + 2];
            (b.rgba_u8_to_f32)(rgba_src, &mut got);
            assert_rgba_bits_eq(
                &got,
                &ref_rgba_f,
                &format!("{} rgba_u8_to_f32 n={n}", b.name),
            );

            let mut got_rgb = vec![[-9.0f32; 4]; n + 2];
            (b.rgb_u8_to_rgba_f32)(rgb_src, &mut got_rgb);
            assert_rgba_bits_eq(
                &got_rgb,
                &ref_rgb_f,
                &format!("{} rgb_u8_to_rgba_f32 n={n}", b.name),
            );

            // Exact-size slice (zero slack) exercises tight boundary conditions in RGB swizzles.
            let mut exact_rgb_f = vec![[0.0f32; 4]; n];
            (b.rgb_u8_to_rgba_f32)(&rgb_buf[align_off..align_off + n * 3], &mut exact_rgb_f);
            assert_rgba_bits_eq(&exact_rgb_f, &ref_rgb_f[..n], b.name);

            // Guarded output buffer verifies no over-write past `n * 4` or `n * 3` and untouched
            // prefix/suffix bytes across unaligned destination offsets.
            let mut out_rgba = vec![0xE1u8; align_off + n * 4 + 19];
            (b.rgba_f32_to_u8)(
                &exact_rgb_f,
                &mut out_rgba[align_off..align_off + n * 4 + extra],
            );
            assert!(out_rgba[..align_off].iter().all(|&v| v == 0xE1));
            assert!(out_rgba[align_off + n * 4..].iter().all(|&v| v == 0xE1));

            let mut ref_out_rgba = vec![0u8; n * 4];
            scalar::rgba_f32_to_u8(&exact_rgb_f, &mut ref_out_rgba);
            assert_eq!(&out_rgba[align_off..align_off + n * 4], &ref_out_rgba[..]);

            let mut out_rgb = vec![0x7Eu8; align_off + n * 3 + 19];
            (b.rgba_f32_to_rgb_u8)(
                &ref_rgba_f[..n],
                &mut out_rgb[align_off..align_off + n * 3 + rgb_extra],
            );
            assert!(out_rgb[..align_off].iter().all(|&v| v == 0x7E));
            assert!(out_rgb[align_off + n * 3..].iter().all(|&v| v == 0x7E));
            assert_eq!(
                &out_rgb[align_off..align_off + n * 3],
                &rgba_buf[align_off..align_off + n * 4]
                    .chunks_exact(4)
                    .flat_map(|px| [px[0], px[1], px[2]])
                    .collect::<Vec<u8>>()[..],
                "{}: rgba_f32_to_rgb_u8 n={n}",
                b.name,
            );
        }
    }
}

#[test]
fn f32_to_u8_bit_exact_on_nan_inf_out_of_range_and_every_half_integer_tie() {
    let mut vals: Vec<f32> = vec![
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7F80_0001), // signaling NaN
        f32::from_bits(0x7FFF_FFFF), // quiet NaN payload
        f32::from_bits(0xFFFF_FFFF), // negative NaN payload
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        -100.0,
        -1.0,
        -1e-7,
        -f32::MIN_POSITIVE,
        -0.0,
        0.0,
        f32::MIN_POSITIVE,
        1e-7,
        1.0 - f32::EPSILON,
        1.0,
        1.0 + f32::EPSILON,
        1.5,
        255.0,
    ];

    // Probe every half-integer tie `(k + 0.5) / 255.0` and +-4 ULPs around it so ties-away-from-zero
    // (`f32::round`) is verified bit-identically across scalar, SSE4.2, AVX2, NEON, and wasm simd128.
    for k in 0..255u32 {
        let mid = (k as f32 + 0.5) / 255.0;
        let bits = mid.to_bits();
        for delta in -4i32..=4i32 {
            vals.push(f32::from_bits((bits as i64 + delta as i64) as u32));
        }
        // Also probe the exact `f32` whose `x * 255.0 == k + 0.5` when representable.
        let exact_scaled = k as f32 + 0.5;
        let cand = exact_scaled / 255.0;
        vals.push(cand);
    }

    let mut rng = Rng::new(0x51A0_0002);
    for _ in 0..512 {
        vals.push(rng.next_f32(-0.25, 1.25));
    }
    while !vals.len().is_multiple_of(4) {
        vals.push(0.5);
    }

    let pixels: Vec<[f32; 4]> = vals
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();

    let mut ref_rgba = vec![0u8; pixels.len() * 4];
    scalar::rgba_f32_to_u8(&pixels, &mut ref_rgba);
    let mut ref_rgb = vec![0u8; pixels.len() * 3];
    scalar::rgba_f32_to_rgb_u8(&pixels, &mut ref_rgb);

    // Confirm NaN -> 0, -Inf -> 0, +Inf -> 255.
    assert_eq!(&ref_rgba[..5], &[0, 0, 0, 0, 0]);
    assert_eq!(ref_rgba[5], 255);
    assert_eq!(ref_rgba[6], 0);

    for b in available_backends() {
        let mut got_rgba = vec![0xA5u8; pixels.len() * 4];
        (b.rgba_f32_to_u8)(&pixels, &mut got_rgba);
        assert_eq!(got_rgba, ref_rgba, "{}: rgba_f32_to_u8 edge parity", b.name);

        let mut got_rgb = vec![0x5Au8; pixels.len() * 3];
        (b.rgba_f32_to_rgb_u8)(&pixels, &mut got_rgb);
        assert_eq!(
            got_rgb, ref_rgb,
            "{}: rgba_f32_to_rgb_u8 edge parity",
            b.name
        );
    }
}

#[test]
fn point_and_matrix_kernels_match_scalar_across_all_tail_lengths() {
    let backends = available_backends();
    let mut rng = Rng::new(0x51A0_0003);
    let gain = [1.35f32, 0.82, 1.12, 1.0];
    let bias = [-0.08f32, 0.04, -0.02, 0.0];
    // Saturation + cross-channel rotation 3x3 matrix.
    let mat3 = [
        [1.187f32, -0.143, -0.044],
        [-0.062, 1.105, -0.043],
        [-0.055, -0.195, 1.250],
    ];
    let mat4 = [
        [0.92f32, 0.11, -0.03, 0.05],
        [-0.04, 1.08, 0.06, -0.02],
        [0.07, -0.09, 0.98, 0.01],
        [0.01, 0.02, -0.01, 0.95],
    ];
    let bias4 = [0.03f32, -0.05, 0.02, 0.04];

    for n in test_lengths() {
        let mut base: Vec<[f32; 4]> = (0..n).map(|_| rng.next_rgba(-0.5, 1.5)).collect();
        // Stamp special alpha bit patterns on select pixels to assert 3x3 preserves alpha bit-for-bit.
        if n > 0 {
            base[0][3] = -0.0;
        }
        if n > 3 {
            base[3][3] = f32::from_bits(0x7FC1_2345);
        }
        if n > 9 {
            base[9][3] = f32::INFINITY;
        }

        let mut ref_gb = base.clone();
        scalar::gain_bias_rgba_f32(&mut ref_gb, gain, bias);

        let mut ref_m3 = base.clone();
        scalar::color_matrix_3x3_rgba_f32(&mut ref_m3, mat3);

        for b in &backends {
            let mut got_gb = base.clone();
            (b.gain_bias)(&mut got_gb, gain, bias);
            for (i, (g, r)) in got_gb.iter().zip(ref_gb.iter()).enumerate() {
                for c in 0..3 {
                    assert!(
                        (g[c] - r[c]).abs() <= 1e-6,
                        "{} gb n={n} i={i} c={c}",
                        b.name
                    );
                }
                if r[3].is_nan() {
                    assert!(g[3].is_nan(), "{} gb alpha nan i={i}", b.name);
                } else {
                    assert_eq!(g[3].to_bits(), r[3].to_bits(), "{} gb alpha i={i}", b.name);
                }
            }

            let mut got_m3 = base.clone();
            (b.color_matrix_3x3)(&mut got_m3, mat3);
            for (i, (g, r)) in got_m3.iter().zip(ref_m3.iter()).enumerate() {
                for c in 0..3 {
                    assert!(
                        (g[c] - r[c]).abs() <= 1e-6,
                        "{} m3 n={n} i={i} c={c}",
                        b.name
                    );
                }
                assert_eq!(
                    g[3].to_bits(),
                    base[i][3].to_bits(),
                    "{} m3 alpha i={i}",
                    b.name
                );
            }

            // Finite-alpha input for affine_4x4.
            let mut finite_base = base.clone();
            for p in &mut finite_base {
                if !p[3].is_finite() {
                    p[3] = 0.75;
                }
            }
            let mut ref_m4_fin = finite_base.clone();
            scalar::affine_4x4_rgba_f32(&mut ref_m4_fin, mat4, bias4);
            let mut got_m4 = finite_base;
            (b.affine_4x4)(&mut got_m4, mat4, bias4);
            assert_rgba_close(&got_m4, &ref_m4_fin, 1e-6, &format!("{} m4 n={n}", b.name));
        }
    }
}

#[test]
fn masked_lerp_preserves_exact_endpoints_and_matches_scalar_across_tails() {
    let backends = available_backends();
    let mut rng = Rng::new(0x51A0_0004);

    // Endpoint exactness even with NaN/Inf in the unchosen branch and out-of-range/NaN alphas.
    let zero_alphas = [0.0f32, -0.0, -0.25, f32::NEG_INFINITY, f32::NAN];
    let one_alphas = [1.0f32, 1.0001, 42.0, f32::INFINITY];
    let mut dst_seed = Vec::new();
    let mut src_seed = Vec::new();
    let mut alpha_seed = Vec::new();
    for (idx, &a) in zero_alphas.iter().enumerate() {
        dst_seed.push([-0.0, 0.25 + idx as f32 * 0.1, 0.9, 1.0]);
        src_seed.push([
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_BEEF),
        ]);
        alpha_seed.push(a);
    }
    for (idx, &a) in one_alphas.iter().enumerate() {
        dst_seed.push([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5]);
        src_seed.push([0.1 + idx as f32 * 0.2, -0.0, 0.75, 1.0]);
        alpha_seed.push(a);
    }
    // Pad with fractional alphas to exercise both full vectors and scalar tail.
    for _ in 0..23 {
        dst_seed.push(rng.next_rgba(0.0, 1.0));
        src_seed.push(rng.next_rgba(0.0, 1.0));
        alpha_seed.push(rng.next_f32(0.001, 0.999));
    }

    let mut ref_end = dst_seed.clone();
    scalar::masked_lerp_rgba_f32(&mut ref_end, &src_seed, &alpha_seed);
    for b in &backends {
        let mut got = dst_seed.clone();
        (b.masked_lerp)(&mut got, &src_seed, &alpha_seed);
        let exact_count = zero_alphas.len() + one_alphas.len();
        assert_rgba_bits_eq(&got[..exact_count], &ref_end[..exact_count], b.name);
        assert_rgba_close(&got[exact_count..], &ref_end[exact_count..], 1e-6, b.name);
    }

    // All tail lengths + mismatched slice lengths.
    for n in test_lengths() {
        let dst0: Vec<[f32; 4]> = (0..n + 2).map(|_| rng.next_rgba(-0.2, 1.2)).collect();
        let src: Vec<[f32; 4]> = (0..n + 1).map(|_| rng.next_rgba(-0.2, 1.2)).collect();
        let alpha: Vec<f32> = (0..n)
            .map(|i| match i % 7 {
                0 => 0.0,
                1 => 1.0,
                2 => -0.1,
                3 => 1.2,
                _ => rng.next_f32(0.0, 1.0),
            })
            .collect();
        let mut expected = dst0.clone();
        scalar::masked_lerp_rgba_f32(&mut expected, &src, &alpha);
        for b in &backends {
            let mut got = dst0.clone();
            (b.masked_lerp)(&mut got, &src, &alpha);
            assert_rgba_close(
                &got[..n],
                &expected[..n],
                1e-6,
                &format!("{} lerp n={n}", b.name),
            );
            // Trailing `dst[n..]` untouched.
            assert_rgba_bits_eq(&got[n..], &dst0[n..], b.name);
        }
    }
}

#[test]
fn alpha_u8_to_f32_scan_bit_exact_and_single_byte_perturbation_accurate() {
    let backends = available_backends();
    let mut rng = Rng::new(0x51A0_0005);

    for n in test_lengths() {
        let zeros = vec![0u8; n];
        let maxes = vec![255u8; n];
        let mixed: Vec<u8> = (0..n).map(|_| rng.next_u8()).collect();

        for (label, src) in [("zeros", &zeros), ("maxes", &maxes), ("mixed", &mixed)] {
            let mut ref_dst = vec![-3.0f32; n + 3];
            let ref_flags = scalar::alpha_u8_to_f32_scan(src, &mut ref_dst);
            for b in &backends {
                let mut got_dst = vec![-3.0f32; n + 3];
                let got_flags = (b.alpha_scan)(src, &mut got_dst);
                assert_eq!(got_flags, ref_flags, "{} alpha_scan {label} n={n}", b.name);
                for i in 0..got_dst.len() {
                    assert_eq!(
                        got_dst[i].to_bits(),
                        ref_dst[i].to_bits(),
                        "{} alpha_scan {label} n={n} i={i}",
                        b.name,
                    );
                }
            }
        }

        // Single non-zero and single non-255 byte at every position for representative lengths.
        if n <= 40 {
            for pos in 0..n {
                let mut one_nz = vec![0u8; n];
                one_nz[pos] = 1;
                let mut one_nm = vec![255u8; n];
                one_nm[pos] = 254;
                for b in &backends {
                    let mut dst = vec![0.0f32; n];
                    assert_eq!(
                        (b.alpha_scan)(&one_nz, &mut dst),
                        (false, false),
                        "{} single_nz n={n} pos={pos}",
                        b.name,
                    );
                    assert_eq!(
                        (b.alpha_scan)(&one_nm, &mut dst),
                        (false, false),
                        "{} single_nm n={n} pos={pos}",
                        b.name,
                    );
                }
            }
        }
    }
}

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = ((3.0 * sigma).ceil() as usize).clamp(1, 64);
    let mut k = Vec::with_capacity(2 * radius + 1);
    let inv_two_s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f64;
    for i in 0..=2 * radius {
        let d = i as f32 - radius as f32;
        let w = (-d * d * inv_two_s2).exp();
        k.push(w);
        sum += w as f64;
    }
    let inv_sum = (1.0 / sum) as f32;
    for i in 0..=radius {
        let w = k[i] * inv_sum;
        k[i] = w;
        k[2 * radius - i] = w;
    }
    k
}

#[test]
fn separable_convolve_h_and_v_match_scalar_across_kernels_and_widths() {
    let backends = available_backends();
    let mut rng = Rng::new(0x51A0_0006);

    let kernels: Vec<(&str, Vec<f32>)> = vec![
        ("empty", vec![]),
        ("identity1", vec![1.0]),
        ("scale1", vec![0.5]),
        ("even2", vec![0.35, 0.65]),
        ("box3", vec![1.0 / 3.0; 3]),
        ("sharpen3", vec![-0.25, 1.5, -0.25]),
        ("asym3", vec![0.1, 0.3, 0.6]),
        ("zero_outer5", vec![0.0, 0.25, 0.5, 0.25, 0.0]),
        ("even6", vec![0.05, 0.1, 0.35, 0.25, 0.15, 0.1]),
        ("asym7", vec![-0.05, 0.1, 0.2, 0.35, 0.25, 0.1, 0.05]),
        ("gauss_s08", gaussian_kernel(0.8)),
        ("gauss_s15", gaussian_kernel(1.5)),
        ("gauss_s40", gaussian_kernel(4.0)),
    ];

    let h_widths: Vec<usize> = (0..=257).collect();
    let v_widths = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 25, 26, 31, 32, 33, 63, 64, 65, 127,
        128, 129, 256, 257,
    ];

    for (kname, kernel) in &kernels {
        for &w in &h_widths {
            let src_row: Vec<[f32; 4]> = (0..w).map(|_| rng.next_rgba(0.0, 1.0)).collect();
            let mut ref_h = vec![[-7.0f32; 4]; w + 2];
            scalar::convolve_h_rgba_f32(&src_row, &mut ref_h, kernel);

            // Also test `dst_row` shorter than `src_row`.
            let short_w = w.saturating_sub(3);
            let mut ref_short = vec![[-5.0f32; 4]; short_w];
            scalar::convolve_h_rgba_f32(&src_row, &mut ref_short, kernel);

            for b in &backends {
                let mut got_h = vec![[-7.0f32; 4]; w + 2];
                (b.convolve_h)(&src_row, &mut got_h, kernel);
                assert_rgba_close(
                    &got_h[..w],
                    &ref_h[..w],
                    1e-6,
                    &format!("{} conv_h {kname} w={w}", b.name),
                );
                assert_rgba_bits_eq(&got_h[w..], &ref_h[w..], b.name);

                let mut got_short = vec![[-5.0f32; 4]; short_w];
                (b.convolve_h)(&src_row, &mut got_short, kernel);
                assert_rgba_close(
                    &got_short,
                    &ref_short,
                    1e-6,
                    &format!("{} conv_h_short {kname} w={w}", b.name),
                );

                // Quantized u8 parity within <= 1 LSB (even across FMA half-integer ties).
                let mut ref_u8 = vec![0u8; w * 4];
                let mut got_u8 = vec![0u8; w * 4];
                scalar::rgba_f32_to_u8(&ref_h[..w], &mut ref_u8);
                (b.rgba_f32_to_u8)(&got_h[..w], &mut got_u8);
                for (bi, (&gv, &rv)) in got_u8.iter().zip(ref_u8.iter()).enumerate() {
                    assert!(
                        gv.abs_diff(rv) <= 1,
                        "{} conv_h u8 {kname} w={w} byte={bi}: got={gv} ref={rv}",
                        b.name,
                    );
                }
            }
        }

        for &w in &v_widths {
            let row_count = kernel.len().max(1);
            let rows_owned: Vec<Vec<[f32; 4]>> = (0..row_count)
                .map(|_| (0..w).map(|_| rng.next_rgba(0.0, 1.0)).collect())
                .collect();
            let row_refs: Vec<&[[f32; 4]]> = rows_owned.iter().map(Vec::as_slice).collect();
            let mut ref_v = vec![[-7.0f32; 4]; w];
            scalar::convolve_v_row_rgba_f32(&row_refs, &mut ref_v, kernel);

            for b in &backends {
                let mut got_v = vec![[-7.0f32; 4]; w];
                (b.convolve_v)(&row_refs, &mut got_v, kernel);
                assert_rgba_close(
                    &got_v,
                    &ref_v,
                    1e-6,
                    &format!("{} conv_v {kname} w={w}", b.name),
                );
            }
        }
    }

    // Ragged `src_rows` and mismatched `src_rows.len()` vs `kernel.len()` in `convolve_v_row`.
    let r0 = vec![[0.2f32, 0.4, 0.6, 1.0]; 19];
    let r1 = vec![[0.8f32, 0.1, 0.3, 1.0]; 13];
    let r2 = vec![[0.5f32, 0.9, 0.2, 1.0]; 23];
    let ragged = [r0.as_slice(), r1.as_slice(), r2.as_slice()];
    let k5 = [0.1f32, 0.2, 0.4, 0.2, 0.1];
    let mut ref_rag = vec![[-2.0f32; 4]; 17];
    scalar::convolve_v_row_rgba_f32(&ragged, &mut ref_rag, &k5);
    for b in &backends {
        let mut got_rag = vec![[-2.0f32; 4]; 17];
        (b.convolve_v)(&ragged, &mut got_rag, &k5);
        assert_rgba_close(&got_rag[..13], &ref_rag[..13], 1e-6, b.name);
        assert_rgba_bits_eq(&got_rag[13..], &ref_rag[13..], b.name);
    }
}

#[test]
fn separable_2d_blur_preserves_constant_image_and_within_1lsb_of_scalar() {
    let kernel = gaussian_kernel(2.2);
    let radius = kernel.len() / 2;
    let (w, h) = (73usize, 41usize);

    // Constant image invariance.
    let constant = vec![[0.37f32, 0.61, 0.83, 1.0]; w * h];
    let mut tmp = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        convolve_h_rgba_f32(
            &constant[y * w..(y + 1) * w],
            &mut tmp[y * w..(y + 1) * w],
            &kernel,
        );
    }
    let mut out = vec![[0.0f32; 4]; w * h];
    let mut row_refs = Vec::with_capacity(kernel.len());
    for y in 0..h {
        row_refs.clear();
        for ki in 0..kernel.len() {
            let sy = (y as isize + ki as isize - radius as isize).clamp(0, h as isize - 1) as usize;
            row_refs.push(&tmp[sy * w..(sy + 1) * w]);
        }
        convolve_v_row_rgba_f32(&row_refs, &mut out[y * w..(y + 1) * w], &kernel);
    }
    assert_rgba_close(&out, &constant, 1e-6, "2d_constant");

    // Non-trivial gradient + checkerboard 2D parity across all backends.
    let mut rng = Rng::new(0x51A0_0007);
    let img: Vec<[f32; 4]> = (0..w * h).map(|_| rng.next_rgba(0.0, 1.0)).collect();
    let mut ref_tmp = vec![[0.0f32; 4]; w * h];
    let mut ref_out = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        scalar::convolve_h_rgba_f32(
            &img[y * w..(y + 1) * w],
            &mut ref_tmp[y * w..(y + 1) * w],
            &kernel,
        );
    }
    for y in 0..h {
        row_refs.clear();
        for ki in 0..kernel.len() {
            let sy = (y as isize + ki as isize - radius as isize).clamp(0, h as isize - 1) as usize;
            row_refs.push(&ref_tmp[sy * w..(sy + 1) * w]);
        }
        scalar::convolve_v_row_rgba_f32(&row_refs, &mut ref_out[y * w..(y + 1) * w], &kernel);
    }
    let mut ref_bytes = vec![0u8; w * h * 4];
    scalar::rgba_f32_to_u8(&ref_out, &mut ref_bytes);

    for b in available_backends() {
        let mut b_tmp = vec![[0.0f32; 4]; w * h];
        let mut b_out = vec![[0.0f32; 4]; w * h];
        let mut b_rows = Vec::with_capacity(kernel.len());
        for y in 0..h {
            (b.convolve_h)(
                &img[y * w..(y + 1) * w],
                &mut b_tmp[y * w..(y + 1) * w],
                &kernel,
            );
        }
        for y in 0..h {
            b_rows.clear();
            for ki in 0..kernel.len() {
                let sy =
                    (y as isize + ki as isize - radius as isize).clamp(0, h as isize - 1) as usize;
                b_rows.push(&b_tmp[sy * w..(sy + 1) * w]);
            }
            (b.convolve_v)(&b_rows, &mut b_out[y * w..(y + 1) * w], &kernel);
        }
        assert_rgba_close(&b_out, &ref_out, 2e-6, b.name);
        let mut b_bytes = vec![0u8; w * h * 4];
        (b.rgba_f32_to_u8)(&b_out, &mut b_bytes);
        let max_diff = b_bytes
            .iter()
            .zip(ref_bytes.iter())
            .map(|(&a, &e)| a.abs_diff(e))
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 1, "{}: max_diff={max_diff}", b.name);
    }
}
