use crate::{
    Av1CdefParams, Av1InvTxParams, Av1LpfParams, Av1SmoothMode, Av1Tx1d, Av1Yuv8Params,
    BayerRowPhase, SimdBorder, SimdIsa, ZERO_TAP_INDEX, active_isa, adler32_update,
    affine_4x4_rgba_f32, alpha_u8_to_f32_scan, arw2_unpack_row_u16, av1_add_dc_u8,
    av1_cdef_filter_interior_u8, av1_cdf_step, av1_cdf4_step, av1_intra_paeth_u8,
    av1_intra_smooth_u8, av1_inv_tx_2d_add_u8, av1_lpf_h_edge_u8, av1_lpf_v_edge_u8,
    av1_yuv8_to_rgb_row, bayer_mhc_develop_row_rgba_f32, bayer_mhc_develop_row_rgba_f32_bytes,
    bayer_normalize_row_u16_to_f32, bayer_unpack_12be_u16, color_matrix_3x3_rgba_f32,
    convolve_h_border_rgba_f32, convolve_h_rgba_f32, convolve_v_row_rgba_f32, crc32_update,
    exr_dwa_idct_8x8_f16, exr_dwa_idct_csc_lut_rgba_8x8, exr_f16_to_f32_bits, exr_f32_to_f16_bits,
    exr_piz_pack_rgb_lut_f32, exr_piz_wdec14_rows_p1, exr_piz_wdec14_rows_p2, gain_bias_rgba_f32,
    jpeg_idct_8x8_t, jpeg_idct_8x8_t_low4, jpeg_upsample_h2v2, jpeg_ycbcr_to_rgb,
    linear_to_srgb_rgba_f32, masked_lerp_rgba_f32, png_unfilter_avg, png_unfilter_paeth,
    png_unfilter_sub, png_unfilter_up, resample_h_rgba_f32, resample_v_row_rgba_f32,
    rgb_u8_to_rgba_f32, rgba_f32_to_rgb_u8, rgba_f32_to_u8, rgba_to_rgb_compact, rgba_u8_to_f32,
    scalar, srgb_to_linear_rgba_f32, swap_u16_be_ne, vp8_idct_4x4_add, vp8_upsample_yuv_row_rgb,
    vp8_upsample_yuv_row_rgba, vp8l_inverse_color_run, vp8l_predictor_run, vp8l_subtract_green,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::{
    has_hw_adler32, has_hw_av1, has_hw_crc32, has_hw_exr_f16c, has_hw_jpeg, has_hw_png_unfilter,
    has_hw_webp,
};
#[cfg(target_arch = "wasm32")]
use crate::{has_hw_adler32, has_hw_jpeg, has_hw_png_unfilter, has_hw_webp};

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
                    .as_chunks::<4>()
                    .0
                    .iter()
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
        .as_chunks::<4>()
        .0
        .iter()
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

fn assert_srgb_close(got: &[[f32; 4]], exp: &[[f32; 4]], tol: f32, ctx: &str) {
    assert_eq!(got.len(), exp.len(), "{ctx}: len mismatch");
    for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
        for c in 0..3 {
            if e[c].is_infinite() || e[c].is_nan() {
                assert_eq!(
                    g[c].to_bits(),
                    e[c].to_bits(),
                    "{ctx}: [{i}][{c}] got={:?} exp={:?}",
                    g[c],
                    e[c]
                );
            } else {
                let diff = (g[c] - e[c]).abs();
                assert!(
                    diff <= tol,
                    "{ctx}: [{i}][{c}] got={} exp={} diff={diff} > tol={tol}",
                    g[c],
                    e[c]
                );
            }
        }
        assert_eq!(
            g[3].to_bits(),
            e[3].to_bits(),
            "{ctx}: [{i}] alpha bits modified: got={:#x} exp={:#x}",
            g[3].to_bits(),
            e[3].to_bits()
        );
    }
}

#[test]
fn srgb_transfer_matches_scalar_dense_hdr_and_specials() {
    let mut rng = Rng::new(0x512b_2026);
    for len in test_lengths() {
        let mut backing = vec![[0.0f32; 4]; len + 1];
        for px in &mut backing {
            *px = [
                rng.next_f32(-0.5, 1.5),
                rng.next_f32(0.0, 1.0),
                rng.next_f32(0.0, 0.06),
                rng.next_f32(-10.0, 10.0),
            ];
        }
        let src = &backing[1..];
        let mut exp_l = src.to_vec();
        let mut exp_s = src.to_vec();
        scalar::srgb_to_linear_rgba_f32(&mut exp_l);
        scalar::linear_to_srgb_rgba_f32(&mut exp_s);

        let mut got_l = src.to_vec();
        let mut got_s = src.to_vec();
        srgb_to_linear_rgba_f32(&mut got_l);
        linear_to_srgb_rgba_f32(&mut got_s);
        assert_srgb_close(&got_l, &exp_l, 1e-6, &format!("dispatch s2l len={len}"));
        assert_srgb_close(&got_s, &exp_s, 1e-6, &format!("dispatch l2s len={len}"));

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.2") {
                let mut sse_l = src.to_vec();
                let mut sse_s = src.to_vec();
                // SAFETY: SSE4.2 runtime availability checked immediately above.
                unsafe {
                    crate::x86_64::sse42::srgb_to_linear_rgba_f32(&mut sse_l);
                    crate::x86_64::sse42::linear_to_srgb_rgba_f32(&mut sse_s);
                }
                assert_srgb_close(&sse_l, &exp_l, 1e-6, &format!("sse42 s2l len={len}"));
                assert_srgb_close(&sse_s, &exp_s, 1e-6, &format!("sse42 l2s len={len}"));
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut avx_l = src.to_vec();
                let mut avx_s = src.to_vec();
                // SAFETY: AVX2 and FMA runtime availability checked immediately above.
                unsafe {
                    crate::x86_64::avx2::srgb_to_linear_rgba_f32(&mut avx_l);
                    crate::x86_64::avx2::linear_to_srgb_rgba_f32(&mut avx_s);
                }
                assert_srgb_close(&avx_l, &exp_l, 1e-6, &format!("avx2 s2l len={len}"));
                assert_srgb_close(&avx_s, &exp_s, 1e-6, &format!("avx2 l2s len={len}"));
            }
        }
    }

    // Dense 65,537-point sweep over [0, 1] + all 256 u8 levels + knees + HDR + NaN/Inf/-0.0.
    let mut sweep = Vec::with_capacity(65_537 + 256 + 16);
    for i in 0..=65_536 {
        let x = i as f32 / 65_536.0;
        sweep.push([x, x * 0.01, 1.0 - x, -0.0]);
    }
    for v in 0..=255u8 {
        let x = v as f32 / 255.0;
        sweep.push([x, x, x, f32::from_bits(0x7fc0_1234)]);
    }
    sweep.extend_from_slice(&[
        [0.0, -0.0, 1.0, f32::NAN],
        [
            0.04045,
            0.04045 - f32::EPSILON,
            0.04045 + f32::EPSILON,
            f32::INFINITY,
        ],
        [
            0.003_130_8,
            0.003_130_8 - 1e-7,
            0.003_130_8 + 1e-7,
            f32::NEG_INFINITY,
        ],
        [-1.0, -1e30, 0.25, 2.5], // alpha > 1.0 must stay on fast path and remain untouched
        [1.000_1, 2.5, 16.0, 0.375],
        [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -42.0],
        [f32::NAN, 0.5, f32::from_bits(0x7fc0_abcd), 0.75],
        [1e-40, f32::MIN_POSITIVE, f32::MAX, -0.0],
    ]);

    let mut exp_l = sweep.clone();
    let mut exp_s = sweep.clone();
    scalar::srgb_to_linear_rgba_f32(&mut exp_l);
    scalar::linear_to_srgb_rgba_f32(&mut exp_s);

    let mut got_l = sweep.clone();
    let mut got_s = sweep.clone();
    srgb_to_linear_rgba_f32(&mut got_l);
    linear_to_srgb_rgba_f32(&mut got_s);
    assert_srgb_close(&got_l, &exp_l, 1e-6, "dispatch s2l dense+edges");
    assert_srgb_close(&got_s, &exp_s, 1e-6, "dispatch l2s dense+edges");

    // Non-finite and -0.0 RGB lanes must produce exact +0.0 (not -0.0).
    let mut zeros = [
        [f32::NAN, -0.0, f32::NEG_INFINITY, -0.0],
        [f32::INFINITY, -5.0, 0.0, 3.0],
    ];
    srgb_to_linear_rgba_f32(&mut zeros);
    for px in zeros {
        for ch in &px[..3] {
            assert_eq!(ch.to_bits(), 0.0f32.to_bits());
        }
    }
    assert_eq!(zeros[0][3].to_bits(), (-0.0f32).to_bits());
    assert_eq!(zeros[1][3], 3.0);

    // Exact round-trip on all 256 u8 sRGB values.
    let mut rt: Vec<[f32; 4]> = (0..=255u8)
        .map(|v| [v as f32 / 255.0, v as f32 / 255.0, v as f32 / 255.0, 1.0])
        .collect();
    srgb_to_linear_rgba_f32(&mut rt);
    linear_to_srgb_rgba_f32(&mut rt);
    for (v, px) in rt.iter().enumerate() {
        assert_eq!((px[0].clamp(0.0, 1.0) * 255.0).round() as u8, v as u8);
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        let mut sse_l = sweep.clone();
        let mut sse_s = sweep;
        // SAFETY: SSE4.2 runtime availability checked immediately above.
        unsafe {
            crate::x86_64::sse42::srgb_to_linear_rgba_f32(&mut sse_l);
            crate::x86_64::sse42::linear_to_srgb_rgba_f32(&mut sse_s);
        }
        assert_srgb_close(&sse_l, &exp_l, 1e-6, "sse42 s2l dense+edges");
        assert_srgb_close(&sse_s, &exp_s, 1e-6, "sse42 l2s dense+edges");
    }
}

#[test]
fn convolve_h_border_matches_scalar_all_modes() {
    let mut rng = Rng::new(0xb04d_e401);
    let kernels: [&[f32]; 7] = [
        &[],
        &[1.0],
        &[0.25, 0.5, 0.25],
        &[-0.2, 0.7, 0.4, 0.1],
        &[0.06, 0.24, 0.4, 0.24, 0.06],
        &[-0.1, 0.05, 0.2, 0.5, 0.25, 0.15, -0.05],
        &[
            0.01, 0.02, 0.04, 0.08, 0.12, 0.15, 0.16, 0.15, 0.12, 0.08, 0.04, 0.02, 0.01,
        ],
    ];
    for border in [SimdBorder::Clamp, SimdBorder::Reflect, SimdBorder::Zero] {
        for &len in &[0, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 64, 129] {
            let src: Vec<[f32; 4]> = (0..len).map(|_| rng.next_rgba(-2.0, 2.0)).collect();
            for kernel in kernels {
                let mut exp = vec![[99.0; 4]; len + 2];
                let mut got = vec![[99.0; 4]; len + 2];
                scalar::convolve_h_border_rgba_f32(&src, &mut exp, kernel, border);
                convolve_h_border_rgba_f32(&src, &mut got, kernel, border);
                assert_rgba_close(
                    &got,
                    &exp,
                    1e-5,
                    &format!("conv_h_border {border:?} len={len} k={}", kernel.len()),
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("sse4.2") {
                    let mut sse = vec![[99.0; 4]; len + 2];
                    // SAFETY: SSE4.2 runtime availability checked immediately above.
                    unsafe {
                        crate::x86_64::sse42::convolve_h_border_rgba_f32(
                            &src, &mut sse, kernel, border,
                        );
                    }
                    assert_rgba_close(
                        &sse,
                        &exp,
                        1e-5,
                        &format!(
                            "sse42 conv_h_border {border:?} len={len} k={}",
                            kernel.len()
                        ),
                    );
                }
            }
        }
    }
}

#[test]
fn resample_h_and_v_match_scalar_and_oob_taps() {
    let mut rng = Rng::new(0x4e5a_0001);
    for &src_len in &[0, 1, 2, 3, 7, 17, 64] {
        let src: Vec<[f32; 4]> = (0..src_len).map(|_| rng.next_rgba(-2.0, 2.0)).collect();
        for &dst_len in &[0, 1, 2, 3, 5, 8, 9, 17, 33] {
            for &taps in &[0, 1, 2, 3, 4, 6, 9, 15] {
                let mut idxs = Vec::with_capacity(dst_len * taps);
                let mut ws = Vec::with_capacity(dst_len * taps);
                for j in 0..(dst_len * taps) {
                    if src_len == 0 || j % 7 == 0 {
                        idxs.push(ZERO_TAP_INDEX);
                        ws.push(if j % 14 == 0 { f32::NAN } else { 0.25 });
                    } else if j % 11 == 0 {
                        idxs.push(src_len as u32);
                        ws.push(f32::INFINITY);
                    } else {
                        idxs.push((rng.next_u64() as usize % src_len) as u32);
                        ws.push(rng.next_f32(-0.5, 1.2));
                    }
                }
                let mut exp = vec![[77.0; 4]; dst_len + 1];
                let mut got = vec![[77.0; 4]; dst_len + 1];
                scalar::resample_h_rgba_f32(&src, &mut exp, &idxs, &ws, taps);
                resample_h_rgba_f32(&src, &mut got, &idxs, &ws, taps);
                assert_rgba_close(
                    &got,
                    &exp,
                    1e-5,
                    &format!("resample_h s={src_len} d={dst_len} t={taps}"),
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("sse4.2") {
                    let mut sse = vec![[77.0; 4]; dst_len + 1];
                    // SAFETY: SSE4.2 runtime availability checked immediately above.
                    unsafe {
                        crate::x86_64::sse42::resample_h_rgba_f32(&src, &mut sse, &idxs, &ws, taps);
                    }
                    assert_rgba_close(
                        &sse,
                        &exp,
                        1e-5,
                        &format!("sse42 resample_h s={src_len} d={dst_len} t={taps}"),
                    );
                }
            }
        }
    }

    for &width in &[0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 129] {
        for &taps in &[0, 1, 2, 3, 4, 6, 9, 15] {
            let rows_owned: Vec<Vec<[f32; 4]>> = (0..taps)
                .map(|r| {
                    (0..(width + (r % 2)))
                        .map(|_| rng.next_rgba(-2.0, 2.0))
                        .collect()
                })
                .collect();
            let rows: Vec<&[[f32; 4]]> = rows_owned.iter().map(Vec::as_slice).collect();
            let ws: Vec<f32> = (0..taps).map(|_| rng.next_f32(-0.5, 1.2)).collect();
            let mut exp = vec![[55.0; 4]; width + 2];
            let mut got = vec![[55.0; 4]; width + 2];
            scalar::resample_v_row_rgba_f32(&rows, &mut exp, &ws);
            resample_v_row_rgba_f32(&rows, &mut got, &ws);
            assert_rgba_close(&got, &exp, 1e-5, &format!("resample_v w={width} t={taps}"));
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("sse4.2") {
                let mut sse = vec![[55.0; 4]; width + 2];
                // SAFETY: SSE4.2 runtime availability checked immediately above.
                unsafe {
                    crate::x86_64::sse42::resample_v_row_rgba_f32(&rows, &mut sse, &ws);
                }
                assert_rgba_close(
                    &sse,
                    &exp,
                    1e-5,
                    &format!("sse42 resample_v w={width} t={taps}"),
                );
            }
        }
    }
}

#[test]
fn bayer_unpack_12be_matches_scalar_all_lengths_and_tails() {
    let mut rng = Rng::new(0x12be_2026_1227);
    for src_len in [
        0, 1, 2, 3, 4, 5, 11, 12, 15, 23, 24, 27, 28, 29, 47, 48, 51, 52, 99, 100,
    ] {
        let src: Vec<u8> = (0..src_len)
            .map(|_| (rng.next_u64() & 0xFF) as u8)
            .collect();
        for dst_len in [0, 1, 7, 15, 16, 17, 18, 19, 32, 33, 80] {
            let mut exp = vec![0xBEEFu16; dst_len];
            let mut got = vec![0xBEEFu16; dst_len];
            scalar::bayer_unpack_12be_u16(&src, &mut exp);
            bayer_unpack_12be_u16(&src, &mut got);
            assert_eq!(got, exp, "src_len={src_len} dst_len={dst_len}");
        }
    }
}

#[test]
fn arw2_unpack_row_matches_scalar_bit_exact() {
    let mut rng = Rng::new(0x0a27_2026_1228);
    let pack_blk = |max_v: u16, min_v: u16, imax: u8, imin: u8, deltas: [u8; 14]| -> [u8; 16] {
        let mut bits = u128::from(max_v & 0x7FF)
            | (u128::from(min_v & 0x7FF) << 11)
            | (u128::from(imax & 0x0F) << 22)
            | (u128::from(imin & 0x0F) << 26);
        for (k, &d) in deltas.iter().enumerate() {
            bits |= u128::from(d & 0x7F) << (30 + k * 7);
        }
        bits.to_le_bytes()
    };

    // Exhaustively cover all 256 (imax, imin) pairs and every sh in 0..=4 boundary span.
    let spans = [
        0u16, 1, 127, 128, 255, 256, 511, 512, 1023, 1024, 2046, 2047,
    ];
    let mut blocks = Vec::new();
    for (s_idx, &span) in spans.iter().enumerate() {
        for imax in 0..16u8 {
            for imin in 0..16u8 {
                let (min_v, max_v) = if imax == imin {
                    let v = ((s_idx * 173 + usize::from(imax) * 31) % 2048) as u16;
                    (v, v)
                } else {
                    let room = 2047 - span;
                    let lo = if (imax ^ imin) & 1 == 0 {
                        room
                    } else {
                        (rng.next_u64() as u16) % (room + 1)
                    };
                    (lo, lo + span)
                };
                let deltas = core::array::from_fn(|k| match (imax + imin + k as u8) % 5 {
                    0 => 0,
                    1 => 127,
                    _ => (rng.next_u64() & 0x7F) as u8,
                });
                blocks.extend_from_slice(&pack_blk(max_v, min_v, imax, imin, deltas));
            }
        }
    }
    // Add 17 trailing bytes (< 32) to verify partial trailing groups stay untouched.
    blocks.extend_from_slice(&[0xFF; 17]);
    let n_px = (blocks.len() / 32) * 32;

    let knee_sets = [
        None,
        Some([0, 0, 0, 0]),
        Some([512, 1024, 2048, 3072]),
        Some([1, 1, 4095, 4096]),
        Some([1000, 1000, 1000, 1000]),
        Some([4096, 4096, 4096, 4096]),
        Some([300, 100, 2000, 3000]), // non-monotonic fallback parity
        Some([100, 200, 300, 5000]),  // > 4096 fallback parity
    ];
    for shift_up in [0u8, 1, 2, 3, 4, 5, 7] {
        for knees in knee_sets {
            let mut exp = vec![0xBEEFu16; n_px + 9];
            let mut got = vec![0xBEEFu16; n_px + 9];
            let re = scalar::arw2_unpack_row_u16(&blocks, &mut exp, shift_up, knees);
            let rg = arw2_unpack_row_u16(&blocks, &mut got, shift_up, knees);
            assert_eq!(rg, re, "shift_up={shift_up} knees={knees:?}");
            assert_eq!(got, exp, "shift_up={shift_up} knees={knees:?}");
        }
    }

    // Short dst truncates cleanly to whole 32-pixel groups and leaves remainder untouched.
    for dst_len in [0usize, 15, 31, 32, 47, 64] {
        let mut exp = vec![0xCAFEu16; dst_len];
        let mut got = vec![0xCAFEu16; dst_len];
        assert_eq!(
            arw2_unpack_row_u16(&blocks, &mut got, 3, None),
            scalar::arw2_unpack_row_u16(&blocks, &mut exp, 3, None)
        );
        assert_eq!(got, exp, "dst_len={dst_len}");
    }

    // Verify exact first invalid block offset on even and odd parity, leaving failing group intact.
    let valid = pack_blk(1000, 100, 2, 9, [7; 14]);
    let bad_mm = pack_blk(10, 20, 0, 1, [0; 14]);
    let bad_eq = pack_blk(20, 10, 4, 4, [0; 14]);
    for (bad_slot, bad) in [(0usize, bad_mm), (1, bad_eq), (2, bad_eq), (3, bad_mm)] {
        let mut src = [0u8; 64];
        for s in 0..4 {
            src[s * 16..(s + 1) * 16].copy_from_slice(if s == bad_slot { &bad } else { &valid });
        }
        let mut exp = [0xDEADu16; 64];
        let mut got = [0xDEADu16; 64];
        let re = scalar::arw2_unpack_row_u16(&src, &mut exp, 3, Some([512, 1024, 2048, 3072]));
        let rg = arw2_unpack_row_u16(&src, &mut got, 3, Some([512, 1024, 2048, 3072]));
        assert_eq!(re, Err(bad_slot * 16));
        assert_eq!(rg, re);
        assert_eq!(got, exp);
    }
    // Both blocks invalid in same group reports the even block first.
    let mut both_bad = [0u8; 32];
    both_bad[..16].copy_from_slice(&bad_mm);
    both_bad[16..].copy_from_slice(&bad_eq);
    let mut out = [0x1234u16; 32];
    assert_eq!(arw2_unpack_row_u16(&both_bad, &mut out, 0, None), Err(0));
    assert_eq!(out, [0x1234u16; 32]);
}

#[test]
fn bayer_normalize_row_matches_scalar_bit_exact() {
    let mut rng = Rng::new(0xba4e_2026_1227);
    let param_sets = [
        ([256.0, 260.5], [1.0 / 3839.0, 1.0 / 3834.5], [1.95, 1.0]),
        ([0.0, 65535.0], [1.0 / 16383.0, 1.0], [0.0, 2.3]),
        ([100.0, -f32::MAX], [1e38, 1e10], [1e10, 0.0]),
        ([0.0, 0.0], [1.0, 1.0], [-0.0, 1.0]),
        ([0.0, 0.0], [1.0, 1.0], [-1.0, f32::NAN]),
        ([0.0, 0.0], [1.0, f32::INFINITY], [f32::INFINITY, 0.0]),
    ];
    for (black, inv_span, wb) in param_sets {
        for len in [0, 1, 2, 7, 8, 9, 15, 16, 23, 35] {
            let mut src: Vec<u16> = (0..len).map(|_| (rng.next_u64() & 0xFFFF) as u16).collect();
            if len >= 2 {
                src[0] = 0;
                src[1] = 65535;
            }
            let mut exp = vec![-99.0f32; len + 3];
            let mut got = vec![-99.0f32; len + 3];
            scalar::bayer_normalize_row_u16_to_f32(&src, &mut exp, black, inv_span, wb);
            bayer_normalize_row_u16_to_f32(&src, &mut got, black, inv_span, wb);
            for i in 0..exp.len() {
                assert_eq!(
                    got[i].to_bits(),
                    exp[i].to_bits(),
                    "len={len} i={i} black={black:?} inv={inv_span:?} wb={wb:?}"
                );
            }
        }
    }
}

#[test]
fn bayer_mhc_develop_row_matches_scalar_all_phases_and_unaligned_bytes() {
    let mut rng = Rng::new(0x004d_4843_2026);
    let matrix = [
        [1.85, -0.65, -0.20],
        [-0.25, 1.45, -0.20],
        [0.05, -0.45, 1.40],
    ];
    let phases = [
        BayerRowPhase::Rg,
        BayerRowPhase::Gr,
        BayerRowPhase::Bg,
        BayerRowPhase::Gb,
    ];
    for phase in phases {
        for clamp_output in [true, false] {
            for width in [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33] {
                let rows_owned: [Vec<f32>; 5] = std::array::from_fn(|k| {
                    (0..(width + 4 + (k % 2)))
                        .map(|_| rng.next_f32(0.0, 2.5))
                        .collect()
                });
                let rows = [
                    rows_owned[0].as_slice(),
                    rows_owned[1].as_slice(),
                    rows_owned[2].as_slice(),
                    rows_owned[3].as_slice(),
                    rows_owned[4].as_slice(),
                ];
                let mut exp = vec![[77.0f32; 4]; width + 2];
                let mut got = vec![[77.0f32; 4]; width + 2];
                scalar::bayer_mhc_develop_row_rgba_f32(rows, &mut exp, phase, matrix, clamp_output);
                bayer_mhc_develop_row_rgba_f32(rows, &mut got, phase, matrix, clamp_output);
                assert_rgba_close(
                    &got,
                    &exp,
                    1e-5,
                    &format!("mhc {phase:?} clamp={clamp_output} w={width}"),
                );

                // Deliberately misalign `dst` by 1 byte and leave a 7-byte sentinel tail.
                let mut raw_buf = vec![0xA5u8; 1 + width * 16 + 7];
                bayer_mhc_develop_row_rgba_f32_bytes(
                    rows,
                    &mut raw_buf[1..],
                    phase,
                    matrix,
                    clamp_output,
                );
                assert_eq!(raw_buf[0], 0xA5);
                assert!(raw_buf[1 + width * 16..].iter().all(|&b| b == 0xA5));
                for (x, px) in got[..width].iter().enumerate() {
                    for (c, &v) in px.iter().enumerate() {
                        let off = 1 + x * 16 + c * 4;
                        assert_eq!(&raw_buf[off..off + 4], &v.to_ne_bytes());
                    }
                }
            }

            // Exact neutral preservation on a flat row (even with non-unit-sum rounding).
            let flat = vec![0.37f32; 20 + 4];
            let rows = [flat.as_slice(); 5];
            let mut out = vec![[0.0f32; 4]; 20];
            bayer_mhc_develop_row_rgba_f32(rows, &mut out, phase, matrix, clamp_output);
            for px in &out {
                assert_eq!(px[0].to_bits(), 0.37f32.to_bits());
                assert_eq!(px[1].to_bits(), 0.37f32.to_bits());
                assert_eq!(px[2].to_bits(), 0.37f32.to_bits());
                assert_eq!(px[3].to_bits(), 1.0f32.to_bits());
            }
        }
    }

    // Short rows (< 4 elements) must leave dst untouched; NaN must survive clamp like f32::clamp.
    let short = [1.0f32; 3];
    let mut untouched = [[42.0f32; 4]; 8];
    bayer_mhc_develop_row_rgba_f32(
        [short.as_slice(); 5],
        &mut untouched,
        BayerRowPhase::Rg,
        matrix,
        true,
    );
    assert_eq!(untouched, [[42.0f32; 4]; 8]);

    let mut nan_row = vec![0.5f32; 12];
    nan_row[2] = f32::NAN;
    let mut nan_out = [[0.0f32; 4]; 8];
    bayer_mhc_develop_row_rgba_f32(
        [nan_row.as_slice(); 5],
        &mut nan_out,
        BayerRowPhase::Rg,
        matrix,
        true,
    );
    assert!(nan_out[0][0].is_nan());
    assert_eq!(nan_out[0][3], 1.0);
}

fn fill_prng_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        out.push((z ^ (z >> 31)) as u8);
    }
    out
}

#[test]
fn adler32_update_matches_scalar_all_lengths_nmax_and_unreduced_seeds() {
    let rand_buf = fill_prng_bytes(0xAD1E_3201, 16_384 + 64);
    let ff_buf = vec![0xFFu8; 16_384 + 64];
    let zero_buf = vec![0x00u8; 6_000];
    let seeds = [
        0u32,
        1,
        0xFFFF_FFFF,
        (65_520 << 16) | 65_520,
        (65_521 << 16) | 65_521,
        0x1234_5678,
    ];
    let mut lens: Vec<usize> = (0..=140).collect();
    lens.extend([
        367, 368, 369, 5_551, 5_552, 5_553, 5_568, 11_104, 11_105, 16_384,
    ]);

    for &seed in &seeds {
        for &len in &lens {
            for &off in &[0usize, 1, 3, 7, 15, 31] {
                let slice = &rand_buf[off..off + len];
                assert_eq!(
                    adler32_update(seed, slice),
                    scalar::adler32_update(seed, slice),
                    "rand seed={seed:#x} len={len} off={off}"
                );
            }
            let ff = &ff_buf[1..1 + len];
            assert_eq!(
                adler32_update(seed, ff),
                scalar::adler32_update(seed, ff),
                "0xff seed={seed:#x} len={len}"
            );
        }
        assert_eq!(
            adler32_update(seed, &zero_buf),
            scalar::adler32_update(seed, &zero_buf),
            "zero seed={seed:#x}"
        );
    }

    // Incremental multi-chunk streaming matches one-shot digest.
    let full = &rand_buf[3..3 + 12_345];
    let mut acc = 1u32;
    let mut pos = 0usize;
    for &step in &[1usize, 31, 32, 63, 64, 65, 5_552, 17, 4_000, 10_000] {
        let end = (pos + step).min(full.len());
        acc = adler32_update(acc, &full[pos..end]);
        pos = end;
    }
    assert_eq!(acc, scalar::adler32_update(1, full));
}

#[test]
fn crc32_update_matches_scalar_pclmul_and_avx_all_lengths_and_seeds() {
    assert_eq!(crc32_update(0, b"123456789"), 0xCBF4_3926);
    let rand_buf = fill_prng_bytes(0xC2C3_2026, 16_385 + 32);
    let ff_buf = vec![0xFFu8; 512];
    let zero_buf = vec![0x00u8; 512];
    let seeds = [0u32, 1, 0xFFFF_FFFF, 0xDEAD_BEEF];
    let mut lens: Vec<usize> = (0..=260).collect();
    lens.extend([511, 512, 513, 1_024, 4_097, 16_385]);

    for &seed in &seeds {
        for &len in &lens {
            for &off in &[0usize, 1, 3, 7, 15] {
                let slice = &rand_buf[off..off + len];
                let exp = scalar::crc32_update(seed, slice);
                assert_eq!(
                    crc32_update(seed, slice),
                    exp,
                    "dispatch seed={seed:#x} len={len} off={off}"
                );
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("pclmulqdq")
                    && std::arch::is_x86_feature_detected!("sse4.1")
                {
                    // SAFETY: PCLMULQDQ and SSE4.1 runtime availability checked above.
                    let got_sse =
                        unsafe { crate::x86_64::png_kernels::crc32_update_pclmul(seed, slice) };
                    assert_eq!(got_sse, exp, "pclmul seed={seed:#x} len={len} off={off}");
                    if std::arch::is_x86_feature_detected!("avx") {
                        // SAFETY: AVX, PCLMULQDQ, and SSE4.1 runtime availability checked above.
                        let got_avx = unsafe {
                            crate::x86_64::png_kernels::crc32_update_pclmul_avx(seed, slice)
                        };
                        assert_eq!(
                            got_avx, exp,
                            "pclmul_avx seed={seed:#x} len={len} off={off}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            crc32_update(seed, &ff_buf),
            scalar::crc32_update(seed, &ff_buf)
        );
        assert_eq!(
            crc32_update(seed, &zero_buf),
            scalar::crc32_update(seed, &zero_buf)
        );
    }

    let full = &rand_buf[5..5 + 9_999];
    let mut acc = 0u32;
    let mut pos = 0usize;
    for &step in &[1usize, 15, 63, 64, 65, 79, 80, 127, 128, 129, 2_000, 10_000] {
        let end = (pos + step).min(full.len());
        acc = crc32_update(acc, &full[pos..end]);
        pos = end;
    }
    assert_eq!(acc, scalar::crc32_update(0, full));
}

#[test]
fn swap_u16_be_ne_matches_scalar_all_lengths_and_alignments() {
    let src = fill_prng_bytes(0x5A41_1600, 257 + 64);
    let mut lens: Vec<usize> = (0..=100).collect();
    lens.extend([255, 256, 257]);
    for &len in &lens {
        for &off in &[0usize, 1, 3, 7, 15, 31] {
            let mut got = src[..off + len + 4].to_vec();
            let mut exp = got.clone();
            swap_u16_be_ne(&mut got[off..off + len]);
            scalar::swap_u16_be_ne(&mut exp[off..off + len]);
            assert_eq!(got, exp, "len={len} off={off}");
            if len % 2 == 1 {
                assert_eq!(got[off + len - 1], src[off + len - 1]);
            }
        }
    }
}

#[test]
fn png_unfilter_sub_up_avg_paeth_match_scalar_all_bpps_tails_and_ties() {
    let src = fill_prng_bytes(0x504E_4701, 1_025 + 64);
    let prev_src = fill_prng_bytes(0x504E_4702, 1_025 + 64);
    let mut lens: Vec<usize> = (0..=140).collect();
    lens.extend([191, 192, 193, 195, 196, 198, 200, 299, 512, 1_025]);

    for &bpp in &[0usize, 1, 2, 3, 4, 5, 6, 8] {
        for &len in &lens {
            for &off in &[0usize, 1, 3, 7, 15, 31] {
                let prev = &prev_src[off..off + len];

                let mut got = src[..off + len + 2].to_vec();
                let mut exp = got.clone();
                png_unfilter_sub(&mut got[off..off + len], bpp);
                scalar::png_unfilter_sub(&mut exp[off..off + len], bpp);
                assert_eq!(got, exp, "sub bpp={bpp} len={len} off={off}");

                if bpp == 4 {
                    let mut got = src[..off + len + 2].to_vec();
                    let mut exp = got.clone();
                    png_unfilter_up(&mut got[off..off + len], prev);
                    scalar::png_unfilter_up(&mut exp[off..off + len], prev);
                    assert_eq!(got, exp, "up len={len} off={off}");
                }

                let mut got = src[..off + len + 2].to_vec();
                let mut exp = got.clone();
                png_unfilter_avg(&mut got[off..off + len], prev, bpp);
                scalar::png_unfilter_avg(&mut exp[off..off + len], prev, bpp);
                assert_eq!(got, exp, "avg bpp={bpp} len={len} off={off}");

                let mut got = src[..off + len + 2].to_vec();
                let mut exp = got.clone();
                png_unfilter_paeth(&mut got[off..off + len], prev, bpp);
                scalar::png_unfilter_paeth(&mut exp[off..off + len], prev, bpp);
                assert_eq!(got, exp, "paeth bpp={bpp} len={len} off={off}");
            }
        }

        // Mismatched `prev.len()` (shorter and longer) must leave bytes past `min` untouched.
        for &(rlen, plen) in &[(250usize, 130usize), (130, 250), (120, 0), (0, 120)] {
            let mut g_up = src[..rlen].to_vec();
            let mut e_up = g_up.clone();
            png_unfilter_up(&mut g_up, &prev_src[..plen]);
            scalar::png_unfilter_up(&mut e_up, &prev_src[..plen]);
            assert_eq!(g_up, e_up);

            let mut g_avg = src[..rlen].to_vec();
            let mut e_avg = g_avg.clone();
            png_unfilter_avg(&mut g_avg, &prev_src[..plen], bpp);
            scalar::png_unfilter_avg(&mut e_avg, &prev_src[..plen], bpp);
            assert_eq!(g_avg, e_avg);

            let mut g_p = src[..rlen].to_vec();
            let mut e_p = g_p.clone();
            png_unfilter_paeth(&mut g_p, &prev_src[..plen], bpp);
            scalar::png_unfilter_paeth(&mut e_p, &prev_src[..plen], bpp);
            assert_eq!(g_p, e_p);
        }
    }

    // Exhaustively test every `(b, c)` in `0..=255 x 0..=255` at all 3-threshold-adjacent `a`
    // values (including `lo == 256`, `mid < 0`, `mid > 255`, `len == 0`, and `len == 255`) inside
    // the actual 96-byte tiled `png_unfilter_paeth` path (`bpp = 4`).
    let mut row = Vec::new();
    let mut prev = Vec::new();
    let mut target = Vec::new();
    for b in 0u16..=255 {
        for c in 0u16..=255 {
            let (bi, ci) = (b as i16, c as i16);
            let q = ci - ((bi - ci) << 1);
            let lo = bi.min(q);
            let hi = bi.max(q);
            let mid = ci + ((ci - bi + ((ci - bi) >> 15)) >> 1);
            let cands = [
                0,
                255,
                lo - 1,
                lo,
                lo + 1,
                mid - 1,
                mid,
                mid + 1,
                hi - 1,
                hi,
                hi + 1,
                bi,
            ];
            for &a_raw in &cands {
                let a = a_raw.clamp(0, 255) as u8;
                // Pair of pixels in lane 0..4: setup pixel sets `row = a, prev = c`, next pixel
                // tests `paeth(a, b, c)` with residual producing `a ^ b ^ c`.
                prev.push(c as u8);
                target.push(a);
                prev.push(b as u8);
                target.push(a ^ (b as u8) ^ (c as u8));
            }
        }
        if prev.len() >= 1_024 {
            let npix = prev.len();
            let mut p4 = vec![0u8; npix * 4];
            row.clear();
            row.resize(npix * 4, 0);
            for k in 0..npix {
                let a_prev = if k > 0 { target[k - 1] } else { 0 };
                let c_prev = if k > 0 { prev[k - 1] } else { 0 };
                let pr = scalar::paeth_predict(a_prev, prev[k], c_prev);
                let res = target[k].wrapping_sub(pr);
                for lane in 0..4 {
                    p4[k * 4 + lane] = prev[k];
                    row[k * 4 + lane] = res;
                }
            }
            let mut exp = row.clone();
            png_unfilter_paeth(&mut row, &p4, 4);
            scalar::png_unfilter_paeth(&mut exp, &p4, 4);
            assert_eq!(row, exp, "exhaustive Paeth threshold mismatch at b={b}");
            prev.clear();
            target.clear();
        }
    }
}

#[test]
fn jpeg_idct_ycbcr_and_upsample_match_scalar_and_edges() {
    // Hardware-availability helpers must be consistent with runtime feature detection.
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        assert_eq!(has_hw_adler32(), avx2);
        assert_eq!(has_hw_png_unfilter(), avx2);
        assert_eq!(has_hw_jpeg(), avx2);
        assert_eq!(has_hw_webp(), avx2);
        assert_eq!(
            has_hw_exr_f16c(),
            avx2 && std::arch::is_x86_feature_detected!("f16c")
        );
        assert_eq!(
            has_hw_crc32(),
            std::arch::is_x86_feature_detected!("pclmulqdq")
                && std::arch::is_x86_feature_detected!("sse4.1")
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        let neon = std::arch::is_aarch64_feature_detected!("neon");
        assert_eq!(has_hw_adler32(), neon);
        assert_eq!(has_hw_png_unfilter(), neon);
        assert_eq!(has_hw_jpeg(), neon);
        assert_eq!(has_hw_webp(), neon);
        assert_eq!(has_hw_exr_f16c(), neon);
        assert_eq!(has_hw_av1(), neon);
        assert_eq!(
            has_hw_crc32(),
            std::arch::is_aarch64_feature_detected!("crc")
        );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let simd128 = cfg!(target_feature = "simd128");
        assert_eq!(has_hw_adler32(), simd128);
        assert_eq!(has_hw_png_unfilter(), simd128);
        assert_eq!(has_hw_jpeg(), simd128);
        assert_eq!(has_hw_webp(), simd128);
    }

    // All DC-only values in `[-1100, 1100]` match `((dc + 4) >> 3) + 128` (round-half-up)
    // across full, low4, and scalar paths.
    for dc in -1_100i32..=1_100 {
        let mut blk = [[0i32; 8]; 8];
        blk[0][0] = dc;
        let mut o_full = [0u8; 64];
        let mut o_low4 = [0u8; 64];
        let mut o_sc = [0u8; 64];
        jpeg_idct_8x8_t(&blk, &mut o_full, 8);
        jpeg_idct_8x8_t_low4(&blk, &mut o_low4, 8);
        scalar::jpeg_idct_8x8_t(&blk, &mut o_sc, 8);
        let want = (((dc + 4) >> 3) + 128).clamp(0, 255) as u8;
        assert_eq!(o_full, [want; 64], "dc={dc} full");
        assert_eq!(o_low4, [want; 64], "dc={dc} low4");
        assert_eq!(o_sc, [want; 64], "dc={dc} scalar");
    }

    // Short buffer / invalid stride must be a no-op leaving sentinel bytes untouched.
    let sentinel_blk = [[50i32; 8]; 8];
    let mut short = [0xA5u8; 63];
    jpeg_idct_8x8_t(&sentinel_blk, &mut short, 8);
    jpeg_idct_8x8_t_low4(&sentinel_blk, &mut short, 8);
    jpeg_idct_8x8_t(&sentinel_blk, &mut short, 7);
    jpeg_idct_8x8_t(&sentinel_blk, &mut short, usize::MAX);
    assert_eq!(short, [0xA5u8; 63]);

    // Seeded full and low4 blocks across non-8 strides (preserving padding bytes).
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (iter, &stride) in [8usize, 9, 13, 16, 32].iter().cycle().take(250).enumerate() {
        let mut blk = [[0i32; 8]; 8];
        let low4 = iter % 2 == 0;
        let lim = if low4 { 4 } else { 8 };
        for col in &mut blk[..lim] {
            for cell in &mut col[..lim] {
                *cell = ((next_u64() % 2_201) as i32) - 1_100;
            }
        }
        let len = 7 * stride + 8 + 3;
        let mut got = vec![0x5Au8; len];
        let mut exp = vec![0x5Au8; len];
        jpeg_idct_8x8_t(&blk, &mut got, stride);
        scalar::jpeg_idct_8x8_t(&blk, &mut exp, stride);
        assert_eq!(got, exp, "idct full mismatch iter={iter} stride={stride}");
        if low4 {
            let mut got4 = vec![0x5Au8; len];
            let mut exp4 = vec![0x5Au8; len];
            jpeg_idct_8x8_t_low4(&blk, &mut got4, stride);
            scalar::jpeg_idct_8x8_t_low4(&blk, &mut exp4, stride);
            assert_eq!(got4, exp, "idct low4 vs full iter={iter}");
            assert_eq!(exp4, exp, "idct scalar low4 vs full iter={iter}");
        }
    }

    // Exhaustive 65,536 `(cb, cr)` pairs across boundary `y` values vs exact Q16 reference.
    let mut cb_all = vec![0u8; 65_536];
    let mut cr_all = vec![0u8; 65_536];
    for cb in 0..256usize {
        for cr in 0..256usize {
            cb_all[cb * 256 + cr] = cb as u8;
            cr_all[cb * 256 + cr] = cr as u8;
        }
    }
    for yv in [0u8, 1, 64, 127, 128, 200, 254, 255] {
        let y_all = vec![yv; 65_536];
        let mut got = vec![0u8; 65_536 * 3];
        let mut exp = vec![0u8; 65_536 * 3];
        jpeg_ycbcr_to_rgb(&y_all, &cb_all, &cr_all, &mut got);
        scalar::jpeg_ycbcr_to_rgb(&y_all, &cb_all, &cr_all, &mut exp);
        assert_eq!(got, exp, "ycbcr mismatch y={yv}");
    }
    for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 67] {
        let y: Vec<u8> = (0..len).map(|_| next_u64() as u8).collect();
        let cb: Vec<u8> = (0..len).map(|_| next_u64() as u8).collect();
        let cr: Vec<u8> = (0..len).map(|_| next_u64() as u8).collect();
        let mut got = vec![0xCCu8; len * 3 + 2];
        let mut exp = vec![0xCCu8; len * 3 + 2];
        jpeg_ycbcr_to_rgb(&y, &cb, &cr, &mut got);
        scalar::jpeg_ycbcr_to_rgb(&y, &cb, &cr, &mut exp);
        assert_eq!(got, exp, "ycbcr tail len={len}");
    }

    // H2V2 9:3:3:1 upsampling across widths 0..=67 and short output slices.
    for in_w in [0usize, 1, 2, 3, 15, 16, 17, 18, 31, 32, 33, 49, 65, 67] {
        let near: Vec<u8> = (0..in_w).map(|_| next_u64() as u8).collect();
        let far: Vec<u8> = (0..in_w).map(|_| next_u64() as u8).collect();
        let mut got = vec![0x77u8; in_w * 2 + 1];
        let mut exp = vec![0x77u8; in_w * 2 + 1];
        jpeg_upsample_h2v2(&near, &far, &mut got);
        scalar::jpeg_upsample_h2v2(&near, &far, &mut exp);
        assert_eq!(got, exp, "upsample_h2v2 in_w={in_w}");
        if in_w > 0 {
            let mut got_s = vec![0x77u8; in_w * 2 - 1];
            let mut exp_s = vec![0x77u8; in_w * 2 - 1];
            jpeg_upsample_h2v2(&near, &far, &mut got_s);
            scalar::jpeg_upsample_h2v2(&near, &far, &mut exp_s);
            assert_eq!(got_s, exp_s, "upsample_h2v2 short out in_w={in_w}");
        }
    }
}

#[test]
fn vp8l_transforms_and_rgba_compact_match_scalar() {
    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next_px = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as u32).to_ne_bytes()
    };

    for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 37] {
        let base: Vec<[u8; 4]> = (0..len).map(|_| next_px()).collect();
        let mut got = base.clone();
        let mut exp = base.clone();
        vp8l_subtract_green(&mut got);
        scalar::vp8l_subtract_green(&mut exp);
        assert_eq!(got, exp, "subtract_green len={len}");

        for (r2b, g2b, g2r) in [
            (0, 0, 0),
            (-128, -128, -128),
            (127, 127, 127),
            (-128, 127, -1),
            (31, -32, 64),
        ] {
            let mut got = base.clone();
            let mut exp = base.clone();
            vp8l_inverse_color_run(&mut got, r2b, g2b, g2r);
            scalar::vp8l_inverse_color_run(&mut exp, r2b, g2b, g2r);
            assert_eq!(got, exp, "inverse_color len={len} ({r2b},{g2b},{g2r})");
        }

        let prev: Vec<[u8; 4]> = (0..len + 2).map(|_| next_px()).collect();
        let left = next_px();
        for mode in 0u8..=14 {
            let mut got = base.clone();
            let mut exp = base.clone();
            let lg = vp8l_predictor_run(mode, &prev, &mut got, left);
            let le = scalar::vp8l_predictor_run(mode, &prev, &mut exp, left);
            assert_eq!(got, exp, "predictor mode={mode} len={len}");
            assert_eq!(lg, le, "predictor last mode={mode} len={len}");
        }
    }

    // Extreme `(-128) * (-128)` color transform and short `prev_win` clamping.
    let mut ext = vec![[128u8, 128, 128, 255]; 19];
    let mut ext_exp = ext.clone();
    vp8l_inverse_color_run(&mut ext, -128, -128, -128);
    scalar::vp8l_inverse_color_run(&mut ext_exp, -128, -128, -128);
    assert_eq!(ext, ext_exp);

    let mut cur = vec![[1u8, 2, 3, 4]; 10];
    let mut cur_exp = cur.clone();
    let short_prev = vec![[10u8, 20, 30, 40]; 5];
    assert_eq!(
        vp8l_predictor_run(13, &short_prev, &mut cur, [9, 8, 7, 6]),
        scalar::vp8l_predictor_run(13, &short_prev, &mut cur_exp, [9, 8, 7, 6])
    );
    assert_eq!(cur, cur_exp);

    // Exhaustive `clamp_add_sub_half` (mode 13) truncation-toward-zero & mode 12 bounds.
    let mut prev13 = vec![[0u8; 4]; 256 * 2 + 2];
    let mut cur13 = vec![[0u8; 4]; 256 * 2];
    for a in [0u8, 1, 2, 10, 127, 128, 253, 254, 255] {
        for b in 0..256usize {
            prev13[b] = [b as u8, 255 - b as u8, b as u8, a];
            prev13[b + 1] = [a, a, 255 - a, b as u8];
            cur13[b] = [(b * 37) as u8, (b * 17) as u8, 0, 255];
        }
        for mode in [11u8, 12, 13] {
            let mut got = cur13.clone();
            let mut exp = cur13.clone();
            let lg = vp8l_predictor_run(mode, &prev13, &mut got, [a, 0, 255, 128]);
            let le = scalar::vp8l_predictor_run(mode, &prev13, &mut exp, [a, 0, 255, 128]);
            assert_eq!((got, lg), (exp, le), "mode={mode} a={a}");
        }
    }

    // In-place RGBA -> RGB compaction including non-multiple-of-4 trailing bytes.
    for bytes in 0usize..=83 {
        let src: Vec<u8> = (0..bytes).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let mut got = src.clone();
        let mut exp = src.clone();
        let ng = rgba_to_rgb_compact(&mut got);
        let ne = scalar::rgba_to_rgb_compact(&mut exp);
        assert_eq!(ng, ne);
        assert_eq!(&got[..ng], &exp[..ne], "rgba_to_rgb_compact bytes={bytes}");
    }
}

#[test]
fn exr_f16_f32_and_dwa_idct_match_scalar_exhaustively() {
    // Exhaustive all 65,536 binary16 bit patterns (incl. -0.0, subnormals, ±Inf, sNaN, qNaN).
    let all_h: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
    let mut got = vec![0u32; 65_536];
    let mut exp = vec![0u32; 65_536];
    exr_f16_to_f32_bits(&all_h, &mut got);
    scalar::exr_f16_to_f32_bits(&all_h, &mut exp);
    assert_eq!(got, exp, "exhaustive f16->f32 mismatch");

    // Odd-length and mismatched slices.
    for len in [0usize, 1, 7, 8, 9, 15, 19] {
        let mut g = vec![0xDEAD_BEEFu32; len + 1];
        let mut e = vec![0xDEAD_BEEFu32; len + 1];
        exr_f16_to_f32_bits(&all_h[0x7bfc..0x7bfc + len], &mut g);
        scalar::exr_f16_to_f32_bits(&all_h[0x7bfc..0x7bfc + len], &mut e);
        assert_eq!(g, e, "f16->f32 tail len={len}");
    }

    // f32 -> f16 round-to-nearest-ties-to-even, subnormals, overflow, ±0, ±Inf, NaN payloads.
    let mut f_cases: Vec<f32> = Vec::new();
    for &b in &[
        0x0000_0000u32,
        0x8000_0000,
        0x32ff_ffff,
        0x3300_0000,
        0x3300_0001,
        0x3380_0000,
        0x33c0_0000,
        0x387f_e000,
        0x387f_f000,
        0x387f_ffff,
        0x3880_0000,
        0x3f80_0000,
        0x3f80_1000,
        0x3f80_3000,
        0x477f_e000,
        0x477f_efff,
        0x477f_f000,
        0x4780_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0x7fc0_2000,
        0x7f80_0001,
        0x7f80_4000,
        0xffc1_2000,
    ] {
        f_cases.push(f32::from_bits(b));
        f_cases.push(f32::from_bits(b ^ 0x8000_0000));
    }
    let mut state = 0x1319_8a2e_0370_7344u64;
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u32
    };
    for _ in 0..4_003 {
        f_cases.push(f32::from_bits(next_u32()));
    }
    let mut hg = vec![0u16; f_cases.len()];
    let mut he = vec![0u16; f_cases.len()];
    exr_f32_to_f16_bits(&f_cases, &mut hg);
    scalar::exr_f32_to_f16_bits(&f_cases, &mut he);
    for (i, (&g, &e)) in hg.iter().zip(&he).enumerate() {
        assert_eq!(
            g,
            e,
            "f32->f16 mismatch idx={i} bits={:#010x}",
            f_cases[i].to_bits()
        );
    }

    // DWA 8x8 f16->f32 IDCT bit-exactness across zero, DC, sparse, subnormal, and finite blocks.
    for iter in 0..128usize {
        let mut src = [0u16; 64];
        if iter == 1 {
            src[0] = 0x3c00;
        } else if iter == 2 {
            src[0] = 0x8000;
            src[9] = 0x0001;
            src[17] = 0x83ff;
        } else if iter >= 3 {
            let active = (iter % 8) + 1;
            for cell in &mut src[..active * 8] {
                let mut h = next_u32() as u16;
                if (h & 0x7c00) == 0x7c00 {
                    h &= 0x83ff; // keep finite (incl. subnormals)
                }
                *cell = h;
            }
        }
        let mut dg = [0.0f32; 64];
        let mut de = [0.0f32; 64];
        exr_dwa_idct_8x8_f16(&src, &mut dg);
        scalar::exr_dwa_idct_8x8_f16(&src, &mut de);
        assert_eq!(
            dg.map(f32::to_bits),
            de.map(f32::to_bits),
            "dwa idct mismatch iter={iter}"
        );
    }
}

#[test]
fn vp8_lossy_kernels_match_scalar_bit_exact() {
    let mut rng = Rng(0x51a7_7112_0001_u64);

    // 4x4 IDCT + add: zero, DC, small, extreme VP8 cat6-scale, and padded/short strides.
    for stride in [4usize, 5, 8, 16, 19] {
        for iter in 0..128usize {
            let mut coeffs = [0i32; 16];
            match iter {
                0 => {}
                1 => coeffs[0] = 2048,
                2 => coeffs[0] = -2048,
                3 => coeffs.fill(2048 * 1024),
                4 => coeffs.fill(-2048 * 1024),
                5 => {
                    for (i, c) in coeffs.iter_mut().enumerate() {
                        *c = if i % 2 == 0 { 500_000 } else { -500_000 };
                    }
                }
                6 => coeffs.fill(10_000),
                7 => {
                    for (i, c) in coeffs.iter_mut().enumerate() {
                        *c = if i % 4 == 3 { -10_000 } else { 10_000 };
                    }
                }
                _ => {
                    let span = if iter % 3 == 0 { 4096 } else { 200_000 };
                    for c in &mut coeffs {
                        *c = (rng.next_u64() as i32) % span;
                    }
                }
            }
            let len = 3 * stride + 4 + (iter % 5);
            let mut base = vec![0u8; len];
            for b in &mut base {
                *b = rng.next_u64() as u8;
            }
            let mut g = base.clone();
            let mut e = base;
            vp8_idct_4x4_add(&mut g, stride, &coeffs);
            scalar::vp8_idct_4x4_add(&mut e, stride, &coeffs);
            assert_eq!(g, e, "vp8_idct_4x4_add stride={stride} iter={iter}");
        }
    }
    // Insufficient bounds / stride no-op.
    for (stride, len) in [(0usize, 16usize), (3, 16), (4, 15), (8, 27)] {
        let mut g = vec![0xA5u8; len];
        let mut e = g.clone();
        let c = [123i32; 16];
        vp8_idct_4x4_add(&mut g, stride, &c);
        scalar::vp8_idct_4x4_add(&mut e, stride, &c);
        assert_eq!(g, e);
        assert!(g.iter().all(|&b| b == 0xA5));
    }

    // Fancy YUV420 -> RGB / RGBA upsample across odd, tiny, and multi-vector widths.
    for w in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 18, 19, 31, 32, 33, 63, 64, 65, 128, 131,
    ] {
        let cw = w.div_ceil(2);
        for case in 0..4usize {
            let mut fill = |n: usize| -> Vec<u8> {
                (0..n)
                    .map(|i| match case {
                        0 => 0,
                        1 => 255,
                        2 => {
                            if i % 2 == 0 {
                                0
                            } else {
                                255
                            }
                        }
                        _ => rng.next_u64() as u8,
                    })
                    .collect()
            };
            let y = fill(w);
            let un = fill(cw);
            let uf = fill(cw);
            let vn = fill(cw);
            let vf = fill(cw);
            let mut rg = vec![0x5Au8; w * 3 + 3];
            let mut re = rg.clone();
            vp8_upsample_yuv_row_rgb(&y, &un, &uf, &vn, &vf, &mut rg);
            scalar::vp8_upsample_yuv_row_rgb(&y, &un, &uf, &vn, &vf, &mut re);
            assert_eq!(rg, re, "vp8 rgb w={w} case={case}");

            for preserve_alpha in [false, true] {
                let init: Vec<u8> = (0..w * 4 + 4).map(|_| rng.next_u64() as u8).collect();
                let mut ag = init.clone();
                let mut ae = init;
                vp8_upsample_yuv_row_rgba(&y, &un, &uf, &vn, &vf, &mut ag, preserve_alpha);
                scalar::vp8_upsample_yuv_row_rgba(&y, &un, &uf, &vn, &vf, &mut ae, preserve_alpha);
                assert_eq!(ag, ae, "vp8 rgba w={w} case={case} pa={preserve_alpha}");
            }
        }
    }
    // Short output / chroma slice no-ops.
    let mut sg = vec![0x77u8; 5];
    let mut se = sg.clone();
    vp8_upsample_yuv_row_rgb(&[1, 2], &[3], &[4], &[5], &[6], &mut sg);
    scalar::vp8_upsample_yuv_row_rgb(&[1, 2], &[3], &[4], &[5], &[6], &mut se);
    assert_eq!(sg, se);
    vp8_upsample_yuv_row_rgba(&[1, 2], &[3], &[4], &[5], &[6], &mut sg, false);
    scalar::vp8_upsample_yuv_row_rgba(&[1, 2], &[3], &[4], &[5], &[6], &mut se, false);
    assert_eq!(sg, se);
}

#[test]
fn exr_piz_and_dwa_fused_kernels_match_scalar_bit_exact() {
    let mut rng = Rng(0x51a7_7112_0002_u64);

    // PIZ 14-bit Haar wavelet inverse (p = 1 and p = 2) including odd/tail lengths and boundaries.
    for len in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 64, 65, 100,
    ] {
        for case in 0..4usize {
            let mut mk = || -> Vec<u16> {
                (0..len)
                    .map(|i| match case {
                        0 => 0,
                        1 => 0x3FFF,
                        2 => [0, 1, 0x1FFF, 0x2000, 0x3FFE, 0x3FFF][i % 6],
                        _ => (rng.next_u64() as u16) & 0x3FFF,
                    })
                    .collect()
            };
            let (r0, r1) = (mk(), mk());
            let (mut g0, mut g1) = (r0.clone(), r1.clone());
            let (mut e0, mut e1) = (r0.clone(), r1.clone());
            exr_piz_wdec14_rows_p1(&mut g0, &mut g1);
            scalar::exr_piz_wdec14_rows_p1(&mut e0, &mut e1);
            assert_eq!(
                (&g0, &g1),
                (&e0, &e1),
                "piz wdec14 p1 len={len} case={case}"
            );

            let (mut g0, mut g1) = (r0.clone(), r1.clone());
            let (mut e0, mut e1) = (r0, r1);
            exr_piz_wdec14_rows_p2(&mut g0, &mut g1);
            scalar::exr_piz_wdec14_rows_p2(&mut e0, &mut e1);
            assert_eq!(
                (&g0, &g1),
                (&e0, &e1),
                "piz wdec14 p2 len={len} case={case}"
            );
        }
    }

    // PIZ RGB LUT -> RGBA_F32 pack (including empty/short/full 65536 LUT and odd tails).
    let mut lut_full = vec![0u32; 65536];
    for (i, slot) in lut_full.iter_mut().enumerate() {
        *slot = (rng.next_u64() as u32) ^ (i as u32);
    }
    for lut_len in [0usize, 17, 65536] {
        let lut = &lut_full[..lut_len];
        for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33] {
            let mk = |rng: &mut Rng| -> Vec<u16> {
                (0..n)
                    .map(|_| {
                        if lut_len == 0 {
                            0
                        } else {
                            (rng.next_u64() as usize % lut_len) as u16
                        }
                    })
                    .collect()
            };
            let (r, g, b) = (mk(&mut rng), mk(&mut rng), mk(&mut rng));
            let mut dg = vec![[0xCCu8; 16]; n + 1];
            let mut de = dg.clone();
            exr_piz_pack_rgb_lut_f32(&r, &g, &b, lut, &mut dg);
            scalar::exr_piz_pack_rgb_lut_f32(&r, &g, &b, lut, &mut de);
            assert_eq!(dg, de, "piz pack lut_len={lut_len} n={n}");
        }
    }
    // Out-of-range LUT indices fall back identically to scalar without OOB reads.
    {
        let r = [0u16, 16, 17, 65535, 1, 2, 3, 4, 5, 100];
        let g = [1u16, 2, 3, 4, 5, 6, 7, 8, 17, 0];
        let b = [16u16, 15, 14, 13, 12, 11, 10, 9, 8, 65535];
        let mut dg = vec![[0xCCu8; 16]; r.len()];
        let mut de = dg.clone();
        exr_piz_pack_rgb_lut_f32(&r, &g, &b, &lut_full[..17], &mut dg);
        scalar::exr_piz_pack_rgb_lut_f32(&r, &g, &b, &lut_full[..17], &mut de);
        assert_eq!(dg, de, "piz pack oob indices");
    }

    // DWA fused 8x8 IDCT + BT.709 CSC + f16 LUT + RGBA_F32 (finite, subnormal, -0.0, Inf, NaN).
    // Map all NaN input slots uniformly to a single signaling-NaN sentinel (`0x7c01`): IEEE-754
    // and Rust leave NaN sign/payload selection unspecified when LLVM commutes `fadd` of two NaNs
    // in `--release`, while `0x7c01` still verifies NaN-vs-finite/Inf distinction and exact
    // non-quieting f16->f32 LUT output conversion (OpenEXR's real `to_linear` LUT maps all NaNs
    // to `0`).
    let mut dwa_lut = Box::new([0u16; 65536]);
    for (i, slot) in dwa_lut.iter_mut().enumerate() {
        *slot = if (i & 0x7fff) > 0x7c00 {
            0x7c01
        } else {
            (i as u16).wrapping_mul(257) ^ 0x0135
        };
    }
    for iter in 0..96usize {
        let mut raw = [[0u16; 64]; 3];
        let is_dc = [(iter & 1) != 0, (iter & 2) != 0, (iter & 4) != 0];
        for (c, blk) in raw.iter_mut().enumerate() {
            if iter == 0 {
                continue;
            } else if iter == 1 {
                blk[0] = [0x3c00, 0x8000, 0x0001][c];
            } else if iter == 2 {
                blk[0] = 0x7c00; // +Inf
                blk[1] = 0xfc00; // -Inf
                blk[8] = 0x7e01; // qNaN
            } else {
                let active = ((iter + c) % 8) + 1;
                for cell in &mut blk[..active * 8] {
                    let mut h = rng.next_u64() as u16;
                    if iter % 16 != 3 && (h & 0x7c00) == 0x7c00 {
                        h &= 0x83ff;
                    }
                    *cell = h;
                }
            }
        }
        let stride = if iter % 2 == 0 { 128 } else { 140 };
        let mut dg = vec![0x33u8; 7 * stride + 128 + 8];
        let mut de = dg.clone();
        exr_dwa_idct_csc_lut_rgba_8x8(&raw, is_dc, &dwa_lut, &mut dg, stride);
        scalar::exr_dwa_idct_csc_lut_rgba_8x8(&raw, is_dc, &dwa_lut, &mut de, stride);
        assert_eq!(dg, de, "dwa fused mismatch iter={iter} is_dc={is_dc:?}");
    }
    // Short stride / buffer no-op.
    let mut sg = vec![0x99u8; 1023];
    let mut se = sg.clone();
    exr_dwa_idct_csc_lut_rgba_8x8(&[[0x3c00; 64]; 3], [true; 3], &dwa_lut, &mut sg, 128);
    scalar::exr_dwa_idct_csc_lut_rgba_8x8(&[[0x3c00; 64]; 3], [true; 3], &dwa_lut, &mut se, 128);
    assert_eq!(sg, se);
    assert!(sg.iter().all(|&b| b == 0x99));
}

#[test]
fn av1_inv_tx_and_dc_match_scalar_bit_exact() {
    #[cfg(target_arch = "x86_64")]
    assert_eq!(has_hw_av1(), std::arch::is_x86_feature_detected!("avx2"));
    #[cfg(target_arch = "aarch64")]
    assert_eq!(
        has_hw_av1(),
        std::arch::is_aarch64_feature_detected!("neon")
    );

    let mut rng = Rng(0x51a7_7112_0003_u64);

    // DC-only add across sizes, tails, padded strides, and extreme i16 values.
    for (w, h) in [
        (0, 4),
        (1, 1),
        (3, 5),
        (4, 4),
        (7, 3),
        (8, 8),
        (15, 2),
        (16, 16),
        (19, 5),
        (32, 8),
        (33, 3),
        (64, 4),
        (65, 2),
    ] {
        let stride = w + 3;
        for dc in [
            0i16,
            1,
            -1,
            17,
            -17,
            255,
            -255,
            1024,
            -1024,
            i16::MAX,
            i16::MIN,
        ] {
            let base: Vec<u8> = (0..h * stride).map(|_| rng.next_u64() as u8).collect();
            let mut g = base.clone();
            let mut e = base;
            av1_add_dc_u8(&mut g, stride, w, h, dc);
            scalar::av1_add_dc_u8(&mut e, stride, w, h, dc);
            assert_eq!(g, e, "av1_add_dc_u8 {w}x{h} dc={dc}");
        }
    }

    // All 19 AV1 transform dimensions (square + 2:1 + 4:1) and valid 1D transform kinds.
    let dims: &[(u8, u8)] = &[
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 6),
        (2, 3),
        (3, 2),
        (3, 4),
        (4, 3),
        (4, 5),
        (5, 4),
        (5, 6),
        (6, 5),
        (2, 4),
        (4, 2),
        (3, 5),
        (5, 3),
        (4, 6),
        (6, 4),
    ];
    let kinds_for = |lg: u8| -> &'static [Av1Tx1d] {
        match lg {
            2..=4 => &[Av1Tx1d::Dct, Av1Tx1d::Adst, Av1Tx1d::Idtx],
            5 => &[Av1Tx1d::Dct, Av1Tx1d::Idtx],
            _ => &[Av1Tx1d::Dct],
        }
    };
    let mut sg = [0i16; 4096];
    let mut se = [0i16; 4096];
    let mut coeffs = [0i16; 1024];
    for &(lw, lh) in dims {
        let w = 1usize << lw;
        let h = 1usize << lh;
        let tw = w.min(32);
        let th = h.min(32);
        let stride = w + 5;
        for &rk in kinds_for(lw) {
            for &ck in kinds_for(lh) {
                for case in 0..4usize {
                    let (nr, nc) = match case {
                        0 => (1, 1),
                        1 => ((th / 2).max(1), (tw / 2).max(1)),
                        2 => (th.min(3), tw.min(5)),
                        _ => (th, tw),
                    };
                    coeffs[..nr * tw].fill(0);
                    for r in 0..nr {
                        for c in 0..nc {
                            let v = match (case, (r + c) % 5) {
                                (2, 0) => i16::MAX,
                                (2, 1) => i16::MIN,
                                (2, 2) => 0,
                                _ => ((rng.next_u64() as i32) % 6000) as i16,
                            };
                            coeffs[r * tw + c] = v;
                        }
                    }
                    let base: Vec<u8> = (0..h * stride).map(|_| rng.next_u64() as u8).collect();
                    let mut dg = base.clone();
                    let mut de = base;
                    let p = Av1InvTxParams {
                        log2_w: lw,
                        log2_h: lh,
                        row_kind: rk,
                        col_kind: ck,
                        flip_ud: (case & 1) != 0,
                        flip_lr: (case & 2) != 0,
                        row_shift: ((case + usize::from(lw)) % 3) as u8,
                        max_nz_row: nr as u8,
                        max_nz_col: nc as u8,
                    };
                    av1_inv_tx_2d_add_u8(&coeffs[..nr * tw], &mut sg, &mut dg, stride, p);
                    scalar::av1_inv_tx_2d_add_u8(&coeffs[..nr * tw], &mut se, &mut de, stride, p);
                    assert_eq!(
                        dg, de,
                        "av1_inv_tx {w}x{h} rk={rk:?} ck={ck:?} case={case} nr={nr} nc={nc}"
                    );
                    let dc_pred = rng.next_u64() as u8;
                    let mut dcg = vec![0xA5u8; h * stride];
                    let mut dce = dcg.clone();
                    for r in 0..h {
                        dce[r * stride..r * stride + w].fill(dc_pred);
                    }
                    crate::av1_inv_tx_2d_dc_u8(
                        &coeffs[..nr * tw],
                        &mut sg,
                        &mut dcg,
                        stride,
                        p,
                        dc_pred,
                    );
                    scalar::av1_inv_tx_2d_add_u8(&coeffs[..nr * tw], &mut se, &mut dce, stride, p);
                    assert_eq!(
                        dcg, dce,
                        "av1_inv_tx_dc {w}x{h} rk={rk:?} ck={ck:?} case={case} nr={nr} nc={nc} dc={dc_pred}"
                    );
                }
            }
        }
    }
    // Invalid params / short buffers must be no-ops.
    let mut bad_g = vec![0x42u8; 64];
    let mut bad_e = bad_g.clone();
    for p in [
        Av1InvTxParams {
            log2_w: 5,
            log2_h: 5,
            row_kind: Av1Tx1d::Adst,
            col_kind: Av1Tx1d::Dct,
            flip_ud: false,
            flip_lr: false,
            row_shift: 2,
            max_nz_row: 1,
            max_nz_col: 1,
        },
        Av1InvTxParams {
            log2_w: 2,
            log2_h: 2,
            row_kind: Av1Tx1d::Dct,
            col_kind: Av1Tx1d::Dct,
            flip_ud: false,
            flip_lr: false,
            row_shift: 3,
            max_nz_row: 1,
            max_nz_col: 1,
        },
        Av1InvTxParams {
            log2_w: 2,
            log2_h: 2,
            row_kind: Av1Tx1d::Dct,
            col_kind: Av1Tx1d::Dct,
            flip_ud: false,
            flip_lr: false,
            row_shift: 0,
            max_nz_row: 0,
            max_nz_col: 1,
        },
    ] {
        av1_inv_tx_2d_add_u8(&coeffs, &mut sg, &mut bad_g, 4, p);
        scalar::av1_inv_tx_2d_add_u8(&coeffs, &mut se, &mut bad_e, 4, p);
        assert_eq!(bad_g, bad_e);
        assert!(bad_g.iter().all(|&b| b == 0x42));
    }
}

#[test]
fn av1_yuv_filter_intra_and_cdf4_match_scalar_bit_exact() {
    let mut rng = Rng(0x51a7_7112_0004_u64);

    // YUV8 -> RGB8 (4:4:4 and 4:2:x) across BT.709/BT.601/BT.2020, limited & full range, odd widths.
    let matrices = [(0.2126f32, 0.0722f32), (0.299, 0.114), (0.2627, 0.0593)];
    for &(kr, kb) in &matrices {
        let kg = 1.0 - kr - kb;
        for full in [false, true] {
            let p = Av1Yuv8Params {
                y_off: if full { 0.0 } else { 16.0 },
                y_scale: if full { 1.0 / 255.0 } else { 1.0 / 219.0 },
                c_mid: 128.0,
                c_scale: if full { 1.0 / 255.0 } else { 1.0 / 224.0 },
                k_rcr: 2.0 * (1.0 - kr),
                k_bcb: 2.0 * (1.0 - kb),
                k_gcb: 2.0 * kb * (1.0 - kb) / kg,
                k_gcr: 2.0 * kr * (1.0 - kr) / kg,
            };
            for sx1 in [false, true] {
                for w in [
                    0usize, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 256, 403,
                ] {
                    let cw = if sx1 { w.div_ceil(2) } else { w };
                    let y: Vec<u8> = (0..w)
                        .map(|i| {
                            if w == 256 {
                                i as u8
                            } else {
                                rng.next_u64() as u8
                            }
                        })
                        .collect();
                    let u: Vec<u8> = (0..cw).map(|_| rng.next_u64() as u8).collect();
                    let v: Vec<u8> = (0..cw).map(|_| rng.next_u64() as u8).collect();
                    let mut og = vec![[0xEEu8; 3]; w + 1];
                    let mut oe = og.clone();
                    av1_yuv8_to_rgb_row(&y, &u, &v, &mut og, sx1, &p);
                    scalar::av1_yuv8_to_rgb_row(&y, &u, &v, &mut oe, sx1, &p);
                    assert_eq!(og, oe, "av1_yuv8 kr={kr} full={full} sx1={sx1} w={w}");
                }
            }
        }
    }

    // Loop filter H and V edges across all filter lengths, counts, and flat/HEV/noisy signals.
    let stride = 40usize;
    let rows = 36usize;
    for filter_len in [0u8, 4, 6, 8, 14, 16] {
        for count in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 19] {
            for case in 0..8usize {
                let p = Av1LpfParams {
                    limit: [0, 1, 4, 15, 32, 63, 128, 255][case],
                    blimit: [0, 4, 12, 34, 68, 130, 200, 255][case],
                    thresh: [0, 1, 2, 4, 8, 15, 1, 0][case],
                    filter_len,
                };
                let spread = if case % 2 == 0 { 6u64 } else { 256u64 };
                let plane: Vec<u8> = (0..rows * stride)
                    .map(|_| {
                        if spread == 6 {
                            (120 + (rng.next_u64() % spread)) as u8
                        } else {
                            rng.next_u64() as u8
                        }
                    })
                    .collect();
                let base = 8 * stride + 8;
                let (mut hg, mut he) = (plane.clone(), plane.clone());
                av1_lpf_h_edge_u8(&mut hg, base, stride, count, p);
                scalar::av1_lpf_h_edge_u8(&mut he, base, stride, count, p);
                assert_eq!(
                    hg, he,
                    "av1_lpf_h fl={filter_len} count={count} case={case}"
                );

                let (mut vg, mut ve) = (plane.clone(), plane);
                av1_lpf_v_edge_u8(&mut vg, base, stride, count, p);
                scalar::av1_lpf_v_edge_u8(&mut ve, base, stride, count, p);
                assert_eq!(
                    vg, ve,
                    "av1_lpf_v fl={filter_len} count={count} case={case}"
                );
            }
        }
    }

    // CDEF interior filter across 4x4/4x8/8x4/8x8 and all 8 AV1 directions.
    const DIRS: [[(i8, i8); 2]; 8] = [
        [(-1, 1), (-2, 2)],
        [(0, 1), (-1, 2)],
        [(0, 1), (0, 2)],
        [(0, 1), (1, 2)],
        [(1, 1), (2, 2)],
        [(1, 0), (2, 1)],
        [(1, 0), (2, 0)],
        [(1, 0), (2, -1)],
    ];
    let cstride = 19usize;
    let cbase = 2 * cstride + 2;
    for (w, h) in [(4u8, 4u8), (4, 8), (8, 4), (8, 8), (3, 4)] {
        for dir in 0..8usize {
            for (pri_str, sec_str, damping) in [
                (0u8, 0u8, 3u8),
                (1, 0, 3),
                (0, 4, 6),
                (5, 2, 4),
                (15, 4, 6),
                (12, 1, 0),
            ] {
                let src: Vec<u8> = (0..14 * cstride).map(|_| rng.next_u64() as u8).collect();
                let mut dg = src.clone();
                let mut de = src.clone();
                let pri_taps = if (pri_str & 1) == 0 { [4, 2] } else { [3, 3] };
                let p = Av1CdefParams {
                    w,
                    h,
                    pri_str,
                    sec_str,
                    pri_adj: damping,
                    sec_adj: damping.saturating_sub(1),
                    pri_taps,
                    sec_taps: [2, 1],
                    pri_offs: DIRS[dir],
                    sec_offs: [DIRS[(dir + 2) & 7], DIRS[(dir + 6) & 7]],
                };
                av1_cdef_filter_interior_u8(&src, &mut dg, cstride, cbase, &p);
                scalar::av1_cdef_filter_interior_u8(&src, &mut de, cstride, cbase, &p);
                assert_eq!(
                    dg, de,
                    "av1_cdef {w}x{h} dir={dir} pri={pri_str} sec={sec_str} d={damping}"
                );
            }
        }
    }

    // Smooth & Paeth intra prediction across tiny, odd, and power-of-two sizes.
    for (w, h) in [
        (0, 4),
        (1, 1),
        (3, 5),
        (4, 4),
        (4, 8),
        (8, 4),
        (8, 8),
        (15, 7),
        (16, 16),
        (32, 8),
        (64, 4),
    ] {
        let above: Vec<u8> = (0..w).map(|_| rng.next_u64() as u8).collect();
        let left: Vec<u8> = (0..h).map(|_| rng.next_u64() as u8).collect();
        let wx: Vec<u8> = (0..w).map(|_| rng.next_u64() as u8).collect();
        let wy: Vec<u8> = (0..h).map(|_| rng.next_u64() as u8).collect();
        let st = w + 3;
        for mode in [
            Av1SmoothMode::Both,
            Av1SmoothMode::Vert,
            Av1SmoothMode::Horiz,
        ] {
            let mut g = vec![0x11u8; h * st];
            let mut e = g.clone();
            av1_intra_smooth_u8(&mut g, st, &above, &left, &wx, &wy, mode);
            scalar::av1_intra_smooth_u8(&mut e, st, &above, &left, &wx, &wy, mode);
            assert_eq!(g, e, "av1_intra_smooth {w}x{h} mode={mode:?}");
        }
        for tl in [0u8, 128, 255, rng.next_u64() as u8] {
            let mut g = vec![0x22u8; h * st];
            let mut e = g.clone();
            av1_intra_paeth_u8(&mut g, st, &above, &left, tl);
            scalar::av1_intra_paeth_u8(&mut e, st, &above, &left, tl);
            assert_eq!(g, e, "av1_intra_paeth {w}x{h} tl={tl}");
        }
    }

    // 4-symbol CDF step: monotonic, non-monotonic, c=0/32768/65535, count & threshold edges.
    let edge_c = [0u16, 1, 63, 64, 16384, 32767, 32768, 65535];
    let edge_cnt = [0u16, 15, 16, 31, 32, 100, u16::MAX];
    for iter in 0..4000usize {
        let mut cdf = [0u16; 5];
        for slot in &mut cdf[..3] {
            *slot = if iter % 3 == 0 {
                edge_c[(rng.next_u64() as usize) % edge_c.len()]
            } else {
                (rng.next_u64() % 32769) as u16
            };
        }
        if iter % 4 != 0 {
            cdf[..3].sort_unstable();
        }
        cdf[3] = if iter % 5 == 0 { 12345 } else { 32768 };
        cdf[4] = edge_cnt[(rng.next_u64() as usize) % edge_cnt.len()];
        let range = match iter % 5 {
            0 => 32768,
            1 => 65535,
            2 => 0xFF00,
            _ => 32768 + (rng.next_u64() as u32 & 0x7FFF),
        };
        let r = range >> 8;
        let v0 = ((r * (32768u32.saturating_sub(u32::from(cdf[0])) >> 6)) >> 1) + 12;
        let val = match iter % 7 {
            0 => 0,
            1 => 65535,
            2 => v0.saturating_sub(1),
            3 => v0,
            4 => (v0 + 1).min(65535),
            _ => rng.next_u64() as u32 & 0xFFFF,
        };
        let (mut cg, mut ce) = (cdf, cdf);
        assert_eq!(
            av1_cdf4_step::<false>(&mut cg, range, val),
            scalar::av1_cdf4_step::<false>(&mut ce, range, val),
            "cdf4 no-upd iter={iter} cdf={cdf:?} range={range} val={val}"
        );
        assert_eq!(cg, ce);
        assert_eq!(
            av1_cdf4_step::<true>(&mut cg, range, val),
            scalar::av1_cdf4_step::<true>(&mut ce, range, val),
            "cdf4 upd iter={iter} cdf={cdf:?} range={range} val={val}"
        );
        assert_eq!(cg, ce, "cdf4 upd state iter={iter} cdf={cdf:?}");
        assert_eq!(cg[3], cdf[3]);
    }

    // `av1_cdf_step`: cover all lengths `0..=20` (short, scalar `2..=4`, SSE2 `5..=17`
    // across every `len` load/store branch 6/7/8..10/11/12..14/15/16..18, and `>17`),
    // monotonic & non-monotonic CDFs, `c > 32768`, `range` with/without bit 15,
    // exact threshold `v - 1 / v / v + 1`, sentinel `cdf[n - 1]`, and `count` edges.
    for len in 0..=20usize {
        let mut base = vec![0u16; len];
        for iter in 0..160usize {
            for slot in &mut base {
                *slot = match rng.next_u64() % 6 {
                    0 => 0,
                    1 => 32768,
                    2 => 32769,
                    3 => u16::MAX,
                    4 => (rng.next_u64() as u16) & 0x7FFF,
                    _ => rng.next_u64() as u16,
                };
            }
            if len >= 3 {
                let m = len - 2;
                if iter % 3 != 0 {
                    base[..m].sort_unstable();
                }
                base[m] = if iter % 2 == 0 { 0xBEEF } else { 32768 };
                base[len - 1] = edge_cnt[(rng.next_u64() as usize) % edge_cnt.len()];
            }
            let range = match iter % 6 {
                0 => 0x8000,
                1 => 0xFFFF,
                2 => 0xFF00,
                3 => 0x7FFF,
                4 => 0x1234_8000 | (rng.next_u64() as u32 & 0x7FFF),
                _ => 0x8000 + (rng.next_u64() as u32 & 0x7FFF),
            };
            let val = if len >= 3 && iter % 4 != 0 {
                let m = len - 2;
                let k = iter % m;
                let r = (range & 0xFFFF) >> 8;
                let f = 32768u32.saturating_sub(u32::from(base[k]));
                let vk = ((r * (f >> 6)) >> 1) + 4 * (m - k) as u32;
                match iter % 4 {
                    1 => vk.saturating_sub(1),
                    2 => vk,
                    _ => (vk + 1).min(0xFFFF),
                }
            } else if iter % 12 == 0 {
                0
            } else if iter % 12 == 4 {
                0xFFFF
            } else {
                rng.next_u64() as u32
            };
            for update in [false, true] {
                let mut cg = base.clone();
                let mut ce = base.clone();
                assert_eq!(
                    av1_cdf_step(&mut cg, range, val, update),
                    scalar::av1_cdf_step(&mut ce, range, val, update),
                    "cdf_step len={len} iter={iter} upd={update} range={range:#x} val={val:#x} cdf={base:?}"
                );
                assert_eq!(cg, ce, "cdf_step state len={len} iter={iter} upd={update}");
                if len >= 3 {
                    assert_eq!(cg[len - 2], base[len - 2]);
                }
            }
        }
    }

    // `jpeg_ycbcr_to_rgb`: exhaustive 65,536 `(cb, cr)` pairs and tail-overlap widths `0..=36`
    // with trailing canary bytes to ensure no write past `n * 3`.
    {
        let mut cb_all = Vec::with_capacity(65_536);
        let mut cr_all = Vec::with_capacity(65_536);
        for cb in 0u16..=255 {
            for cr in 0u16..=255 {
                cb_all.push(cb as u8);
                cr_all.push(cr as u8);
            }
        }
        for yv in [0u8, 128, 255] {
            let y_all = vec![yv; 65_536];
            let mut got = vec![0u8; 65_536 * 3];
            let mut exp = vec![0u8; 65_536 * 3];
            jpeg_ycbcr_to_rgb(&y_all, &cb_all, &cr_all, &mut got);
            scalar::jpeg_ycbcr_to_rgb(&y_all, &cb_all, &cr_all, &mut exp);
            assert_eq!(got, exp, "jpeg_ycbcr_to_rgb exhaustive y={yv}");
        }
        for n in 0..=36usize {
            let y: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let cb: Vec<u8> = (0..n).map(|i| (i * 73 + 5) as u8).collect();
            let cr: Vec<u8> = (0..n).map(|i| (i * 131 + 19) as u8).collect();
            let mut got = vec![0xA5u8; n * 3 + 8];
            let mut exp = vec![0xA5u8; n * 3 + 8];
            jpeg_ycbcr_to_rgb(&y, &cb, &cr, &mut got[..n * 3]);
            scalar::jpeg_ycbcr_to_rgb(&y, &cb, &cr, &mut exp[..n * 3]);
            assert_eq!(got, exp, "jpeg_ycbcr_to_rgb tail n={n}");
        }
    }
}

#[test]
fn convolve_v_row_tiled_edges_ragged_and_mismatched() {
    let backends = available_backends();
    let widths = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130,
        131, 255, 256, 257, 513,
    ];
    let tap_counts = [0usize, 1, 3, 4, 5, 7, 9, 25, 33];
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32) / 16_777_216.0 * 2.0 - 0.5
    };
    let sentinel = [1234.5f32, -567.25, 89.0, 42.0];

    for &taps in &tap_counts {
        for sym in [true, false] {
            if sym && taps % 2 == 0 {
                continue;
            }
            let mut kernel = vec![0.0f32; taps];
            if sym {
                for k in 0..taps.div_ceil(2) {
                    let v = next_f32() * 0.1;
                    kernel[k] = v;
                    kernel[taps - 1 - k] = v;
                }
            } else {
                for v in &mut kernel {
                    *v = next_f32() * 0.1;
                }
            }
            // Pre-generate max-width rows (plus 1 extra row for mismatched-len testing).
            let max_w = 513;
            let pool: Vec<Vec<[f32; 4]>> = (0..taps + 1)
                .map(|_| {
                    (0..max_w)
                        .map(|_| [next_f32(), next_f32(), next_f32(), next_f32()])
                        .collect()
                })
                .collect();
            for &w in &widths {
                for ragged in [false, true] {
                    let short_w = if ragged && taps >= 2 && w > 1 {
                        w - 1
                    } else {
                        w
                    };
                    let row_refs: Vec<&[[f32; 4]]> = (0..taps)
                        .map(|r| {
                            let rw = if ragged && r == taps - 1 { short_w } else { w };
                            &pool[r][..rw]
                        })
                        .collect();
                    let mut expected = vec![sentinel; w];
                    scalar::convolve_v_row_rgba_f32(&row_refs, &mut expected, &kernel);
                    for b in &backends {
                        let mut got = vec![sentinel; w];
                        (b.convolve_v)(&row_refs, &mut got, &kernel);
                        for (x, (g, e)) in got.iter().zip(&expected).enumerate() {
                            for c in 0..4 {
                                assert!(
                                    (g[c] - e[c]).abs() <= 1e-5,
                                    "backend={} taps={taps} sym={sym} w={w} ragged={ragged} x={x} c={c}: got={} exp={}",
                                    b.name,
                                    g[c],
                                    e[c]
                                );
                            }
                        }
                    }
                }
            }
            // Mismatched `src_rows.len() > kernel.len()` and `kernel.len() > src_rows.len()`.
            let extra_refs: Vec<&[[f32; 4]]> = pool.iter().map(|r| &r[..131]).collect();
            let mut exp_a = vec![sentinel; 131];
            scalar::convolve_v_row_rgba_f32(&extra_refs, &mut exp_a, &kernel);
            let mut long_k = kernel.clone();
            long_k.push(0.75);
            let mut exp_b = vec![sentinel; 131];
            scalar::convolve_v_row_rgba_f32(&extra_refs[..taps], &mut exp_b, &long_k);
            for b in &backends {
                let mut got_a = vec![sentinel; 131];
                (b.convolve_v)(&extra_refs, &mut got_a, &kernel);
                let mut got_b = vec![sentinel; 131];
                (b.convolve_v)(&extra_refs[..taps], &mut got_b, &long_k);
                for x in 0..131 {
                    for c in 0..4 {
                        assert!((got_a[x][c] - exp_a[x][c]).abs() <= 1e-5);
                        assert!((got_b[x][c] - exp_b[x][c]).abs() <= 1e-5);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn aarch64_fp16_dotprod_and_neon_tiers_match_scalar_bit_exact() {
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return;
    }
    let has_fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    // Adler-32: worst-case all-0xFF at ADLER_NMAX boundary with max seed + patterned lengths.
    let lens = [
        0usize, 1, 15, 16, 17, 63, 64, 127, 128, 129, 143, 144, 145, 255, 256, 5504, 5551, 5552,
        5553, 11_104, 12_345,
    ];
    let pat: Vec<u8> = (0..12_345).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let max_ff = vec![0xFFu8; 12_345];
    for seed in [1u32, (65_520 << 16) | 65_520, 0xFFFF_FFFF] {
        for buf in [&pat, &max_ff] {
            for &len in &lens {
                let slice = &buf[..len];
                let exp = scalar::adler32_update(seed, slice);
                // SAFETY: `neon` checked above.
                let neon = unsafe { crate::aarch64::adler32_update(seed, slice) };
                assert_eq!(neon, exp, "neon adler32 seed={seed:#x} len={len}");
                if has_dotprod {
                    // SAFETY: `neon` and `dotprod` checked above.
                    let dot = unsafe { crate::aarch64::adler32_update_dotprod(seed, slice) };
                    assert_eq!(dot, exp, "dotprod adler32 seed={seed:#x} len={len}");
                }
            }
        }
    }

    // EXR f16 <-> f32: exhaustive 65,536 patterns (incl. sNaN/qNaN/±Inf/subnormals) + 32/8 tails.
    let all_h: Vec<u16> = (0u32..=65_535).map(|v| v as u16).collect();
    let mut exp_u = vec![0u32; 65_536];
    let mut neon_u = vec![0u32; 65_536];
    scalar::exr_f16_to_f32_bits(&all_h, &mut exp_u);
    // SAFETY: `neon` checked above.
    unsafe { crate::aarch64::exr_f16_to_f32_bits(&all_h, &mut neon_u) };
    assert_eq!(neon_u, exp_u, "neon f16->f32 exhaustive");
    if has_fp16 {
        let mut fp16_u = vec![0u32; 65_536];
        // SAFETY: `neon` and `fp16` checked above.
        unsafe { crate::aarch64::exr_f16_to_f32_bits_fp16(&all_h, &mut fp16_u) };
        assert_eq!(fp16_u, exp_u, "fp16 f16->f32 exhaustive");

        // Ensure ±Inf without NaN hits the fast path, and every 32/8/scalar tail matches.
        let mut inf_blk = [0x7c00u16; 45];
        inf_blk[17] = 0xfc00;
        inf_blk[31] = 0x0001;
        inf_blk[39] = 0x8000;
        let mut g_inf = [0u32; 45];
        let mut e_inf = [0u32; 45];
        scalar::exr_f16_to_f32_bits(&inf_blk, &mut e_inf);
        // SAFETY: `neon` and `fp16` checked above.
        unsafe { crate::aarch64::exr_f16_to_f32_bits_fp16(&inf_blk, &mut g_inf) };
        assert_eq!(g_inf, e_inf);

        for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 39, 40, 41, 63, 64, 71] {
            let mut g = vec![0xDEAD_BEEFu32; len + 1];
            let mut e = vec![0xDEAD_BEEFu32; len + 1];
            let s = &all_h[0x7be0..0x7be0 + len];
            scalar::exr_f16_to_f32_bits(s, &mut e);
            // SAFETY: `neon` and `fp16` checked above.
            unsafe { crate::aarch64::exr_f16_to_f32_bits_fp16(s, &mut g) };
            assert_eq!(g, e, "fp16 f16->f32 len={len}");
        }

        // f32 -> f16 round-trip across all 65,536 widened values + rounding/NaN edges + tails.
        let mut f_vals: Vec<f32> = exp_u.iter().map(|&b| f32::from_bits(b)).collect();
        for &b in &[
            0x32ff_ffffu32,
            0x3300_0000,
            0x3300_0001,
            0x3380_0000,
            0x33c0_0000,
            0x387f_efff,
            0x387f_f000,
            0x387f_ffff,
            0x477f_dfff,
            0x477f_e000,
            0x477f_efff,
            0x477f_f000,
            0x7f80_0001,
            0x7f80_2001,
            0xff80_2001,
            0x7fff_ffff,
            0xffff_ffff,
        ] {
            f_vals.push(f32::from_bits(b));
        }
        let mut exp_h = vec![0u16; f_vals.len()];
        let mut neon_h = vec![0u16; f_vals.len()];
        let mut fp16_h = vec![0u16; f_vals.len()];
        scalar::exr_f32_to_f16_bits(&f_vals, &mut exp_h);
        // SAFETY: `neon` and `fp16` checked above.
        unsafe {
            crate::aarch64::exr_f32_to_f16_bits(&f_vals, &mut neon_h);
            crate::aarch64::exr_f32_to_f16_bits_fp16(&f_vals, &mut fp16_h);
        }
        assert_eq!(neon_h, exp_h, "neon f32->f16");
        assert_eq!(fp16_h, exp_h, "fp16 f32->f16");

        // DWA 8x8 IDCT: finite block and sNaN-containing block match baseline NEON bit-for-bit.
        let mut blk = [0u16; 64];
        for (i, slot) in blk.iter_mut().enumerate() {
            *slot = ((i * 257 + 0x2000) & 0x3fff) as u16;
        }
        for with_snan in [false, true] {
            if with_snan {
                blk[37] = 0x7c01;
            }
            let mut d_neon = [0.0f32; 64];
            let mut d_fp16 = [0.0f32; 64];
            // SAFETY: `neon` and `fp16` checked above.
            unsafe {
                crate::aarch64::exr_dwa_idct_8x8_f16(&blk, &mut d_neon);
                crate::aarch64::exr_dwa_idct_8x8_f16_fp16(&blk, &mut d_fp16);
            }
            assert_eq!(
                d_fp16.map(f32::to_bits),
                d_neon.map(f32::to_bits),
                "dwa idct fp16 vs neon snan={with_snan}"
            );
        }
    }
}

#[test]
fn tiff_horizontal_and_fp_predictors_match_scalar_bit_exact() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 24) as u8
    };

    // Horizontal Predictor=2 across bps, strides, lengths (incl. trailing partial bytes),
    // and intentionally misaligned (+1 byte) slice starts.
    for bps in [0usize, 1, 2, 3, 4, 8] {
        for stride in [0usize, 1, 2, 3, 4, 5, 6, 8, 17, 100] {
            for len in [
                0usize, 1, 2, 3, 7, 12, 15, 16, 17, 24, 31, 32, 33, 47, 64, 97, 195,
            ] {
                let mut base = vec![0u8; len + 1];
                for b in &mut base {
                    *b = next_u8();
                }
                let mut got_p = base.clone();
                let mut exp_p = base.clone();
                crate::tiff_predict_horizontal_row(&mut got_p[1..], bps, stride);
                scalar::tiff_predict_horizontal_row(&mut exp_p[1..], bps, stride);
                assert_eq!(got_p, exp_p, "pred h bps={bps} stride={stride} len={len}");

                let mut got_u = got_p.clone();
                let mut exp_u = exp_p.clone();
                crate::tiff_unpredict_horizontal_row(&mut got_u[1..], bps, stride);
                scalar::tiff_unpredict_horizontal_row(&mut exp_u[1..], bps, stride);
                assert_eq!(got_u, exp_u, "unpred h bps={bps} stride={stride} len={len}");
                assert_eq!(got_u, base, "rt h bps={bps} stride={stride} len={len}");
            }
        }
    }

    // Floating-point Predictor=3 across bps (2/3/4 + invalid), strides, and sample counts.
    for bps in [1usize, 2, 3, 4, 5] {
        for stride in [0usize, 1, 2, 3, 4, 5, 8, 40] {
            for samples in [0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 48, 65, 131] {
                let len = samples * bps;
                let mut base = vec![0u8; len + 1];
                for b in &mut base {
                    *b = next_u8();
                }
                let mut s_got = vec![0u8; len + 1];
                let mut s_exp = vec![0u8; len + 1];

                let mut got_p = base.clone();
                let mut exp_p = base.clone();
                crate::tiff_predict_fp_row(&mut got_p[1..], &mut s_got[1..], bps, stride);
                scalar::tiff_predict_fp_row(&mut exp_p[1..], &mut s_exp[1..], bps, stride);
                assert_eq!(
                    got_p, exp_p,
                    "pred fp bps={bps} stride={stride} samples={samples}"
                );

                let mut got_u = got_p.clone();
                let mut exp_u = exp_p.clone();
                crate::tiff_unpredict_fp_row(&mut got_u[1..], &mut s_got[1..], bps, stride);
                scalar::tiff_unpredict_fp_row(&mut exp_u[1..], &mut s_exp[1..], bps, stride);
                assert_eq!(
                    got_u, exp_u,
                    "unpred fp bps={bps} stride={stride} samples={samples}"
                );
                assert_eq!(
                    got_u, base,
                    "rt fp bps={bps} stride={stride} samples={samples}"
                );
            }
        }
    }

    // Short scratch and non-multiple row lengths are strict no-ops.
    let orig = [1u8, 2, 3, 4, 5, 6, 7];
    let mut row = orig;
    let mut short = [0u8; 6];
    crate::tiff_unpredict_fp_row(&mut row[..6], &mut short[..5], 2, 1);
    crate::tiff_predict_fp_row(&mut row[..6], &mut short[..5], 2, 1);
    crate::tiff_unpredict_fp_row(&mut row, &mut [0u8; 7], 4, 1);
    crate::tiff_predict_fp_row(&mut row, &mut [0u8; 7], 3, 1);
    assert_eq!(row, orig);
}

#[test]
fn dng_vignette_and_gain_map_match_scalar_bit_exact() {
    let specials = [
        0.0_f32,
        -0.0,
        -1.5,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        0.25,
        0.731_25,
        1.0,
        5.0e5,
        2.0e6,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
    ];
    let coeff_sets = [
        [0.42, -0.18, 0.09, -0.02, 0.005],
        [-2.5, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0e308],
        [0.0, 0.0, 0.0, 0.0, -1.0e308],
        [1.0e308, -1.0e308, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0],
    ];
    for planes in [0usize, 1, 2, 3, 4] {
        for n in [0usize, 1, 3, 4, 5, 11, 16, 29] {
            let mut dx2: Vec<f64> = (0..n).map(|i| (i as f64) * 0.073_125).collect();
            if n > 6 {
                dx2[5] = 2.0;
                dx2[6] = f64::NAN;
            }
            for coeffs in &coeff_sets {
                let row_len = n * planes.max(1) + 1;
                let base: Vec<f32> = (0..row_len)
                    .map(|i| specials[(i * 7 + n) % specials.len()])
                    .collect();
                let mut got = base.clone();
                let mut exp = base.clone();
                crate::dng_fix_vignette_radial_row_f32(&mut got, &dx2, 0.13, coeffs, planes, 1.0e6);
                scalar::dng_fix_vignette_radial_row_f32(
                    &mut exp, &dx2, 0.13, coeffs, planes, 1.0e6,
                );
                let gb: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                let eb: Vec<u32> = exp.iter().map(|v| v.to_bits()).collect();
                assert_eq!(gb, eb, "vignette planes={planes} n={n} coeffs={coeffs:?}");
            }
        }
    }

    // GainMap span: check bit-exactness and untouched intervening lanes (including NaN/-0.0).
    let param_sets = [
        [1.05_f32, 0.37, 1.21, -0.19, 0.4375, 1.0e6],
        [0.0, 0.0, 0.0, 0.0, 0.5, 1.0e6],
        [1.0e4, 5.0e4, 2.0e4, 1.0e4, 0.75, 1.0e6],
        [1.0, 0.5, 1.0, 0.5, 0.25, f32::NAN],
        [1.0, 0.5, 1.0, 0.5, 0.25, -1.0],
    ];
    for stride in [0usize, 1, 2, 3, 4, 6] {
        for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 25] {
            let fx: Vec<f32> = (0..n).map(|i| (i as f32) / (n.max(1) as f32)).collect();
            for extra in [0usize, 1, 2] {
                let row_len = if n == 0 || stride == 0 {
                    extra
                } else {
                    (n - 1) * stride + 1 + extra
                };
                let base: Vec<f32> = (0..row_len)
                    .map(|i| specials[(i * 5 + stride + n) % specials.len()])
                    .collect();
                for params in &param_sets {
                    let mut got = base.clone();
                    let mut exp = base.clone();
                    crate::dng_gain_map_span_f32(&mut got, &fx, params, stride);
                    scalar::dng_gain_map_span_f32(&mut exp, &fx, params, stride);
                    let gb: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                    let eb: Vec<u32> = exp.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(
                        gb, eb,
                        "gain_map stride={stride} n={n} extra={extra} params={params:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn xtrans_green_and_chroma_phase_match_scalar_bit_exact() {
    let w = 96usize;
    let h = 9usize;
    let wi = w as isize;
    let s2 = std::f64::consts::SQRT_2;
    let dirs = [
        [0.5, 2.0, 1.0, 2.0, 3.0],
        [1.0 / 3.0, 3.0, 1.5, 0.0, 2.0],
        [0.5, 2.0 * s2, s2, 2.0 * s2, 0.0],
        [2.0 / 3.0, 3.0 * s2, 1.5 * s2, 0.0, 0.0],
    ];
    let dir_offs = [
        [-1, 1, -2, 3],
        [-wi, 2 * wi, 0, 2 * wi],
        [-wi - 1, wi + 1, -2 * wi - 2, 0],
        [2 * wi - 2, -wi + 1, 0, 0],
    ];
    let tap_offs = [
        [-2 * wi - 1, -2 * wi - 1],
        [-wi, -wi],
        [-wi + 2, -wi + 2],
        [-1, -1],
        [1, 1],
        [wi - 1, wi - 1],
        [2 * wi + 2, 2 * wi + 2],
    ];
    let tap_d2 = [5.0, 1.0, 5.0, 1.0, 1.0, 2.0, 8.0];

    let mut plane = vec![0.0f32; w * h];
    let mut green = vec![0.0f32; w * h];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32) / ((1u32 << 24) as f32)
    };
    for i in 0..w * h {
        plane[i] = next();
        green[i] = if i % 11 == 0 {
            0.25
        } else if i % 17 == 0 {
            0.0
        } else {
            next()
        };
    }

    let specials = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        1e-7,
        0.25,
        1.0,
        10.5,
        f32::MAX,
        -0.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut plane_sp = plane.clone();
    let mut green_sp = green.clone();
    for (k, &sv) in specials.iter().enumerate() {
        plane_sp[4 * w + 3 + k * 6] = sv;
        plane_sp[4 * w + 4 + (k % 9) * 6] = specials[(k + 3) % specials.len()];
        green_sp[4 * w + 3 + k * 6] = specials[(k + 5) % specials.len()];
    }
    let plane_nan = vec![f32::NAN; w * h];

    let start = 4 * w + 3;
    for (tag, pl, gr) in [
        ("normal", &plane, &green),
        ("specials", &plane_sp, &green_sp),
        ("all_nan", &plane_nan, &green),
    ] {
        for count in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 14] {
            for stride in [1usize, 6, 24] {
                let out_len = if count == 0 {
                    0
                } else {
                    (count - 1) * stride + 1
                };
                let sentinel = f32::from_bits(0xDEAD_BEEF);
                let mut got = vec![sentinel; out_len];
                let mut exp = vec![sentinel; out_len];
                let ok_g = crate::xtrans_green_phase_f32(
                    pl, start, count, &dirs, &dir_offs, &mut got, stride,
                );
                let ok_e = scalar::xtrans_green_phase_f32(
                    pl, start, count, &dirs, &dir_offs, &mut exp, stride,
                );
                assert_eq!(ok_g, ok_e, "green ok {tag} count={count} stride={stride}");
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    exp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "green bits {tag} count={count} stride={stride}"
                );

                let mut got_c = vec![sentinel; out_len];
                let mut exp_c = vec![sentinel; out_len];
                let layout = [start, start, count, stride];
                let ok_cg =
                    crate::xtrans_chroma_phase_f32(pl, gr, &layout, &tap_offs, &tap_d2, &mut got_c);
                let ok_ce = scalar::xtrans_chroma_phase_f32(
                    pl, gr, &layout, &tap_offs, &tap_d2, &mut exp_c,
                );
                assert_eq!(
                    ok_cg, ok_ce,
                    "chroma ok {tag} count={count} stride={stride}"
                );
                assert_eq!(
                    got_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    exp_c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "chroma bits {tag} count={count} stride={stride}"
                );
            }
        }
    }

    // Out-of-bounds / mismatched / zero-stride inputs return false without panicking or writing.
    let mut out = [1.25f32; 8];
    assert!(!crate::xtrans_green_phase_f32(
        &plane, 0, 2, &dirs, &dir_offs, &mut out, 1
    ));
    assert!(!crate::xtrans_green_phase_f32(
        &plane, start, 2, &dirs, &dir_offs, &mut out, 0
    ));
    assert!(!crate::xtrans_green_phase_f32(
        &plane,
        start,
        2,
        &dirs[..1],
        &dir_offs,
        &mut out,
        1
    ));
    assert!(!crate::xtrans_green_phase_f32(
        &plane,
        start,
        2,
        &dirs,
        &dir_offs,
        &mut out[..1],
        1
    ));
    assert!(!crate::xtrans_chroma_phase_f32(
        &plane,
        &green,
        &[0, 0, 2, 1],
        &tap_offs,
        &tap_d2,
        &mut out
    ));
    assert!(!crate::xtrans_chroma_phase_f32(
        &plane,
        &green,
        &[start, start, 2, 0],
        &tap_offs,
        &tap_d2,
        &mut out
    ));
    assert!(!crate::xtrans_chroma_phase_f32(
        &plane,
        &green,
        &[start, start, 2, 1],
        &tap_offs[..1],
        &tap_d2,
        &mut out
    ));
    assert_eq!(out, [1.25f32; 8]);
}

#[test]
fn m19_av1_coeffs_2d_and_txb_sq_parity() {
    use crate::{
        Av1Coeffs2dBufs, Av1Coeffs2dCdfs, Av1Coeffs2dParams, Av1MsacState, Av1TxbSqCdfs,
        Av1TxbSqParams, av1_decode_coeffs_2d, av1_decode_txb_sq_u8,
    };

    fn make_cdf(rng: &mut Rng, n_sym: usize) -> Vec<u16> {
        let mut cuts: Vec<u16> = (0..n_sym - 1)
            .map(|_| 1 + (rng.next_u64() % 32_766) as u16)
            .collect();
        cuts.sort_unstable();
        let mut out = Vec::with_capacity(n_sym + 1);
        out.extend_from_slice(&cuts);
        out.push(32_768);
        out.push((rng.next_u64() % 33) as u16);
        out
    }

    fn make_cdf_arr<const N: usize>(rng: &mut Rng) -> [u16; N] {
        let v = make_cdf(rng, N - 1);
        let mut a = [0u16; N];
        a.copy_from_slice(&v);
        a
    }

    fn make_packed4(rng: &mut Rng) -> u64 {
        let c = make_cdf_arr::<5>(rng);
        let f0 = u64::from(32_768 - c[0]);
        let f1 = u64::from(32_768 - c[1]);
        let f2 = u64::from(32_768 - c[2]);
        let cnt = u64::from(c[4].min(32));
        f0 | (f1 << 20) | (f2 << 40) | (cnt << 58)
    }

    fn make_diag_scan(w: usize, h: usize) -> Vec<u32> {
        let mut coords = Vec::with_capacity(w * h);
        for d in 0..(w + h - 1) {
            for r in 0..h {
                if d >= r && d - r < w {
                    coords.push((r, d - r));
                }
            }
        }
        let mut out = Vec::with_capacity(coords.len());
        for (i, &(r, c)) in coords.iter().enumerate() {
            let pos = (r * w + c) as u32;
            let lp = ((r << 6) | c) as u32;
            let d = r + c;
            let base_off: u32 = if d == 0 {
                0
            } else if d == 1 {
                1
            } else if d == 2 {
                6
            } else if d <= 4 {
                11
            } else {
                16
            };
            let br_base: u32 = if d == 0 {
                0
            } else if d <= 2 {
                7
            } else {
                14
            };
            let next_d = coords.get(i + 1).is_some_and(|&(nr, nc)| nr + nc == d + 1);
            out.push(
                pos | (lp << 10) | (base_off << 21) | (br_base << 26) | (u32::from(next_d) << 30),
            );
        }
        out
    }

    fn make_msac(rng: &mut Rng, data_len: usize) -> Av1MsacState {
        let range = 32_768 + (rng.next_u64() as u32 % 32_768);
        let val = rng.next_u64() as u32 % range;
        let cnt = (rng.next_u64() % 49) as i32;
        let lo = rng.next_u64() & ((1u64 << 48) - 1);
        Av1MsacState {
            dif: (u64::from(val) << 48) | lo,
            range,
            cnt,
            byte_pos: (rng.next_u64() as usize) % (data_len + 1),
            eof_bits: 0,
        }
    }

    let mut rng = Rng(0x19_2026_1228_A11F);
    for &(w, h, elen) in &[
        (4, 4, 6),
        (8, 4, 7),
        (8, 8, 8),
        (16, 8, 9),
        (16, 16, 10),
        (32, 32, 12),
    ] {
        let scan = make_diag_scan(w, h);
        for &update_cdf in &[false, true] {
            for &diag_h16 in &[false, true] {
                if diag_h16 && h > 16 {
                    continue;
                }
                for case in 0..40usize {
                    let data_len = if case % 7 == 0 {
                        0
                    } else if case % 5 == 0 {
                        6
                    } else {
                        512
                    };
                    let data: Vec<u8> = (0..data_len).map(|_| rng.next_u64() as u8).collect();
                    let ms0 = make_msac(&mut rng, data_len);
                    let eob_pt0 = make_cdf(&mut rng, elen - 1);
                    let eob_extra0: [[u16; 3]; 9] =
                        core::array::from_fn(|_| make_cdf_arr(&mut rng));
                    let eob_base0: [[u16; 4]; 4] = core::array::from_fn(|_| make_cdf_arr(&mut rng));
                    let base0: [u64; 42] = core::array::from_fn(|_| make_packed4(&mut rng));
                    let br0: [u64; 21] = core::array::from_fn(|_| make_packed4(&mut rng));
                    let dc_sign0: [[u16; 3]; 3] = core::array::from_fn(|_| make_cdf_arr(&mut rng));
                    let ctx_len = [1usize, 2, 4, 8, 16][case % 5];
                    let above: Vec<u8> = (0..ctx_len).map(|_| rng.next_u64() as u8).collect();
                    let left: Vec<u8> = (0..ctx_len).map(|_| rng.next_u64() as u8).collect();
                    let p = Av1Coeffs2dParams {
                        dc_q: (rng.next_u64() % 2049) as u16,
                        ac_q: (rng.next_u64() % 2049) as u16,
                        dq_shift: (case % 3) as u8,
                        rect_scale: w != h,
                        update_cdf,
                        diag_h16,
                    };

                    let (mut msg, mut mse) = (ms0, ms0);
                    let (mut epg, mut epe) = (eob_pt0.clone(), eob_pt0);
                    let (mut eeg, mut eee) = (eob_extra0, eob_extra0);
                    let (mut ebg, mut ebe) = (eob_base0, eob_base0);
                    let (mut bg, mut be) = (base0, base0);
                    let (mut brg, mut bre) = (br0, br0);
                    let (mut dsg, mut dse) = (dc_sign0, dc_sign0);
                    let (mut lg, mut le) = ([0u8; 36 * 64], [0u8; 36 * 64]);
                    let (mut nzg, mut nze) = ([0u32; 1024], [0u32; 1024]);
                    let (mut cg, mut ce) = ([0i16; 1024], [0i16; 1024]);

                    let og = av1_decode_coeffs_2d(
                        &mut msg,
                        &data,
                        Av1Coeffs2dCdfs {
                            eob_pt: &mut epg,
                            eob_extra: &mut eeg,
                            eob_base: &mut ebg,
                            base: &mut bg,
                            br: &mut brg,
                            dc_sign: &mut dsg,
                            above_ctx: &above,
                            left_ctx: &left,
                        },
                        Av1Coeffs2dBufs {
                            levels: &mut lg,
                            nz: &mut nzg,
                            coeffs16: &mut cg,
                        },
                        &scan,
                        p,
                    );
                    let oe = scalar::av1_decode_coeffs_2d(
                        &mut mse,
                        &data,
                        Av1Coeffs2dCdfs {
                            eob_pt: &mut epe,
                            eob_extra: &mut eee,
                            eob_base: &mut ebe,
                            base: &mut be,
                            br: &mut bre,
                            dc_sign: &mut dse,
                            above_ctx: &above,
                            left_ctx: &left,
                        },
                        Av1Coeffs2dBufs {
                            levels: &mut le,
                            nz: &mut nze,
                            coeffs16: &mut ce,
                        },
                        &scan,
                        p,
                    );
                    assert_eq!(
                        og, oe,
                        "coeffs2d {w}x{h} u={update_cdf} d={diag_h16} c={case}"
                    );
                    assert_eq!(
                        msg, mse,
                        "msac {w}x{h} u={update_cdf} d={diag_h16} c={case}"
                    );
                    assert_eq!(
                        cg, ce,
                        "coeffs16 {w}x{h} u={update_cdf} d={diag_h16} c={case}"
                    );
                    assert_eq!(epg, epe);
                    assert_eq!(eeg, eee);
                    assert_eq!(ebg, ebe);
                    assert_eq!(bg, be);
                    assert_eq!(brg, bre);
                    assert_eq!(dsg, dse);
                    assert!(lg.iter().all(|&b| b == 0), "levels not cleared");
                    if let Some(o) = og {
                        let k = usize::from(o.ac_cnt);
                        assert_eq!(&nzg[..k], &nze[..k]);
                    }
                }
            }
        }
    }

    // Fused av1_decode_txb_sq_u8 parity (8x8 & 16x16, single & paired, skip/fast_dc/update).
    for &(log2, n, elen) in &[(3u8, 8usize, 8usize), (4u8, 16usize, 10usize)] {
        let scan = make_diag_scan(n, n);
        let stride = n * 2 + 8;
        let off = stride + 1;
        for case in 0..48usize {
            let read_skip = (case & 1) != 0;
            let fast_dc = (case & 2) != 0;
            let update_cdf = (case & 4) != 0;
            let pair_off = if (case & 8) != 0 { n + 2 } else { 0 };
            let data_len = if case % 9 == 0 { 4 } else { 512 };
            let data: Vec<u8> = (0..data_len).map(|_| rng.next_u64() as u8).collect();
            let ms0 = make_msac(&mut rng, data_len);
            let skip0: [[u16; 3]; 13] = core::array::from_fn(|_| make_cdf_arr(&mut rng));
            let ep0 = make_cdf(&mut rng, elen - 1);
            let ee0: [[u16; 3]; 9] = core::array::from_fn(|_| make_cdf_arr(&mut rng));
            let eb0: [[u16; 4]; 4] = core::array::from_fn(|_| make_cdf_arr(&mut rng));
            let b0: [u64; 42] = core::array::from_fn(|_| make_packed4(&mut rng));
            let br0: [u64; 21] = core::array::from_fn(|_| make_packed4(&mut rng));
            let ds0: [[u16; 3]; 3] = core::array::from_fn(|_| make_cdf_arr(&mut rng));
            let plane0: Vec<u8> = (0..(n + 2) * stride)
                .map(|_| rng.next_u64() as u8)
                .collect();
            let p = Av1TxbSqParams {
                log2,
                read_skip,
                fast_dc,
                update_cdf,
                dc_q: [
                    (rng.next_u64() % 2049) as u16,
                    (rng.next_u64() % 2049) as u16,
                ],
                ac_q: [
                    (rng.next_u64() % 2049) as u16,
                    (rng.next_u64() % 2049) as u16,
                ],
                above: [rng.next_u64() as u32, rng.next_u64() as u32],
                left: [rng.next_u64() as u32, rng.next_u64() as u32],
                stride,
                off,
                pair_off,
            };
            let (mut msg, mut mse) = (ms0, ms0);
            let (mut skg, mut ske) = (skip0, skip0);
            let (mut epg, mut epe) = (ep0.clone(), ep0);
            let (mut eeg, mut eee) = (ee0, ee0);
            let (mut ebg, mut ebe) = (eb0, eb0);
            let (mut bg, mut be) = (b0, b0);
            let (mut brg, mut bre) = (br0, br0);
            let (mut dsg, mut dse) = (ds0, ds0);
            let (mut pg, mut pe) = (plane0.clone(), plane0);
            let (mut nzg, mut nze) = ([0u32; 1024], [0u32; 1024]);
            let (mut cg, mut ce) = ([0i16; 1024], [0i16; 1024]);
            let og = av1_decode_txb_sq_u8(
                &mut msg,
                &data,
                Av1TxbSqCdfs {
                    txb_skip: &mut skg,
                    eob_pt: &mut epg,
                    eob_extra: &mut eeg,
                    eob_base: &mut ebg,
                    base: &mut bg,
                    br: &mut brg,
                    dc_sign: &mut dsg,
                },
                (&mut nzg, &mut cg),
                &mut pg,
                &scan,
                p,
            );
            let oe = scalar::av1_decode_txb_sq_u8(
                &mut mse,
                &data,
                Av1TxbSqCdfs {
                    txb_skip: &mut ske,
                    eob_pt: &mut epe,
                    eob_extra: &mut eee,
                    eob_base: &mut ebe,
                    base: &mut be,
                    br: &mut bre,
                    dc_sign: &mut dse,
                },
                (&mut nze, &mut ce),
                &mut pe,
                &scan,
                p,
            );
            assert_eq!(og, oe, "txb_sq log2={log2} case={case}");
            assert_eq!(msg, mse, "txb_sq msac log2={log2} case={case}");
            assert_eq!(pg, pe, "txb_sq plane log2={log2} case={case}");
            assert_eq!(skg, ske);
            assert_eq!(epg, epe);
            assert_eq!(bg, be);
            assert_eq!(brg, bre);
            assert_eq!(dsg, dse);
            assert!(cg[..n * n].iter().all(|&v| v == 0), "coeffs16 not cleared");
        }
    }
}

#[test]
fn av1_decode_malformed_cdf_and_golomb_rollback_mask() {
    use crate::{
        Av1Coeffs2dBufs, Av1Coeffs2dCdfs, Av1Coeffs2dParams, Av1MsacState, Av1TxbSqCdfs,
        Av1TxbSqParams, av1_decode_coeffs_2d, av1_decode_txb_sq_u8,
    };

    // Malformed caller CDFs (`> 32768`) must not overflow `u32` in debug builds.
    let data = [0xA5u8; 64];
    let scan: Vec<u32> = (0u32..64).collect();
    let ms0 = Av1MsacState {
        dif: 0x1234_0000_0000_0000,
        range: 32768,
        cnt: 32,
        byte_pos: 0,
        eof_bits: 0,
    };
    let ep_init = [4096u16, 8192, 12288, 16384, 20480, 24576, 32768, 0];
    let bad_eb = [[65535u16, 65535, 32768, 0]; 4];
    let bad_ee = [[65535u16, 32768, 0]; 9];
    let bad_ds = [[65535u16, 32768, 0]; 3];
    let packed4 = 24576u64 | (16384u64 << 20) | (8192u64 << 40);
    for (update_cdf, diag_h16) in [(false, false), (true, false), (true, true)] {
        let p = Av1Coeffs2dParams {
            dc_q: 16,
            ac_q: 16,
            dq_shift: 0,
            rect_scale: false,
            update_cdf,
            diag_h16,
        };
        let (mut ms, mut ep, mut ee, mut eb, mut ds) = (ms0, ep_init, bad_ee, bad_eb, bad_ds);
        let (mut base, mut br) = ([packed4; 42], [packed4; 21]);
        let (mut lv, mut nz, mut c16) = ([0u8; 36 * 64], [0u32; 1024], [0i16; 1024]);
        let _ = av1_decode_coeffs_2d(
            &mut ms,
            &data,
            Av1Coeffs2dCdfs {
                eob_pt: &mut ep,
                eob_extra: &mut ee,
                eob_base: &mut eb,
                base: &mut base,
                br: &mut br,
                dc_sign: &mut ds,
                above_ctx: &[0, 0],
                left_ctx: &[0, 0],
            },
            Av1Coeffs2dBufs {
                levels: &mut lv,
                nz: &mut nz,
                coeffs16: &mut c16,
            },
            &scan,
            p,
        );
        let (mut ms, mut ep, mut ee, mut eb, mut ds) = (ms0, ep_init, bad_ee, bad_eb, bad_ds);
        let (mut base, mut br) = ([packed4; 42], [packed4; 21]);
        let (mut lv, mut nz, mut c16) = ([0u8; 36 * 64], [0u32; 1024], [0i16; 1024]);
        let _ = scalar::av1_decode_coeffs_2d(
            &mut ms,
            &data,
            Av1Coeffs2dCdfs {
                eob_pt: &mut ep,
                eob_extra: &mut ee,
                eob_base: &mut eb,
                base: &mut base,
                br: &mut br,
                dc_sign: &mut ds,
                above_ctx: &[0, 0],
                left_ctx: &[0, 0],
            },
            Av1Coeffs2dBufs {
                levels: &mut lv,
                nz: &mut nz,
                coeffs16: &mut c16,
            },
            &scan,
            p,
        );
    }
    let (mut ms, mut sk, mut ep, mut ee, mut eb, mut ds) = (
        ms0,
        [[65535u16, 32768, 0]; 13],
        ep_init,
        bad_ee,
        bad_eb,
        bad_ds,
    );
    let (mut base, mut br) = ([packed4; 42], [packed4; 21]);
    let (mut nz, mut c16, mut plane) = ([0u32; 1024], [0i16; 1024], vec![128u8; 16 * 16]);
    let _ = av1_decode_txb_sq_u8(
        &mut ms,
        &data,
        Av1TxbSqCdfs {
            txb_skip: &mut sk,
            eob_pt: &mut ep,
            eob_extra: &mut ee,
            eob_base: &mut eb,
            base: &mut base,
            br: &mut br,
            dc_sign: &mut ds,
        },
        (&mut nz, &mut c16),
        &mut plane,
        &scan,
        Av1TxbSqParams {
            log2: 3,
            read_skip: false,
            fast_dc: false,
            update_cdf: true,
            dc_q: [16, 16],
            ac_q: [16, 16],
            above: [0, 0],
            left: [0, 0],
            stride: 16,
            off: 17,
            pair_off: 0,
        },
    );

    // Cold Exp-Golomb rollback (`length >= 20`) must clear `pos & pos_mask` (not `pos & 0x3FF`).
    #[cfg(target_arch = "x86_64")]
    {
        let mut ms = Av1MsacState {
            dif: 0x7FFF_FFFF_FFFF_FFFF,
            range: 32768,
            cnt: 48,
            byte_pos: 0,
            eof_bits: 0,
        };
        let zeros = [0u8; 16];
        let mut coeffs = [0i16; 1024];
        coeffs[0] = 99;
        coeffs[300 & 63] = 77;
        coeffs[300] = 55;
        let res = crate::x86_64::codec_kernels::av1_diag_golomb_ac_cold(
            &mut ms,
            &zeros,
            &mut coeffs,
            &[300u32],
            63,
            Some(0),
            (false, 16, 0),
        );
        assert_eq!(res, None);
        assert_eq!(coeffs[0], 0);
        assert_eq!(coeffs[300 & 63], 0);
        assert_eq!(coeffs[300], 55);
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn crx_inv53_dequant_clamp_match_scalar_bit_exact() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for &n in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 131] {
        for has_left in [false, true] {
            for extra_r in [0usize, 1] {
                for extreme in [false, true] {
                    let nl = n.div_ceil(2) + extra_r;
                    let nh = n / 2 + usize::from(has_left) + extra_r;
                    let gen_val = |r: &mut u64| -> i32 {
                        let v = xorshift64(r);
                        if extreme && (v & 7) == 0 {
                            match (v >> 3) & 3 {
                                0 => i32::MIN,
                                1 => i32::MAX,
                                2 => i32::MAX / 2,
                                _ => i32::MIN / 2,
                            }
                        } else {
                            ((v as i32) >> 12) - 1024
                        }
                    };
                    let l: Vec<i32> = (0..nl).map(|_| gen_val(&mut rng)).collect();
                    let h: Vec<i32> = (0..nh).map(|_| gen_val(&mut rng)).collect();
                    let mut exp = vec![0x1234_5678i32; n];
                    let mut got = exp.clone();
                    scalar::crx_inv53_h_i32(&l, &h, has_left, &mut exp);
                    crate::crx_inv53_h_i32(&l, &h, has_left, &mut got);
                    assert_eq!(
                        got, exp,
                        "inv53_h n={n} hl={has_left} er={extra_r} ex={extreme}"
                    );
                }
            }
        }
        // Short-input guard for inv53_h.
        if n >= 2 {
            let mut exp = vec![7i32; n];
            let mut got = exp.clone();
            scalar::crx_inv53_h_i32(&[], &[], false, &mut exp);
            crate::crx_inv53_h_i32(&[], &[], false, &mut got);
            assert_eq!(got, exp);
        }

        for extreme in [false, true] {
            let mk = |r: &mut u64| -> Vec<i32> {
                (0..n)
                    .map(|_| {
                        let v = xorshift64(r);
                        if extreme && (v & 3) == 0 {
                            if (v & 4) == 0 { i32::MAX } else { i32::MIN }
                        } else {
                            (v as i32) >> 10
                        }
                    })
                    .collect()
            };
            let a = mk(&mut rng);
            let b = mk(&mut rng);
            let c = mk(&mut rng);
            let mut exp = vec![-1i32; n];
            let mut got = exp.clone();
            scalar::crx_inv53_v_even_i32(&a, &b, &c, &mut exp);
            crate::crx_inv53_v_even_i32(&a, &b, &c, &mut got);
            assert_eq!(got, exp, "inv53_v_even n={n} ex={extreme}");

            scalar::crx_inv53_v_odd_i32(&a, &b, &c, &mut exp);
            crate::crx_inv53_v_odd_i32(&a, &b, &c, &mut got);
            assert_eq!(got, exp, "inv53_v_odd n={n} ex={extreme}");

            for &step in &[0i32, 1, 2, 7, 137, 32767, i32::MAX, -5] {
                let mut de = a.clone();
                let mut dg = a.clone();
                scalar::crx_dequant_row_i32(&mut de, step);
                crate::crx_dequant_row_i32(&mut dg, step);
                assert_eq!(dg, de, "dequant n={n} step={step} ex={extreme}");
            }

            for &x_shift in &[0u32, 1, 2, 3, 4, 5, 31, 32] {
                let steps: Vec<i32> = [0, 1, 3, 19, 255, 4096, i32::MAX, -3]
                    .into_iter()
                    .take(1 + (n % 8))
                    .collect();
                let mut de = a.clone();
                let mut dg = a.clone();
                scalar::crx_dequant_qp_row_i32(&mut de, &steps, x_shift);
                crate::crx_dequant_qp_row_i32(&mut dg, &steps, x_shift);
                assert_eq!(dg, de, "dequant_qp n={n} sh={x_shift} ex={extreme}");
            }

            for &max_val in &[0u16, 255, 4095, 16383, 65535] {
                let mut ce = vec![0xAAAAu16; n];
                let mut cg = ce.clone();
                let re = scalar::crx_clamp_i32_to_u16(&a, &mut ce, max_val);
                let rg = crate::crx_clamp_i32_to_u16(&a, &mut cg, max_val);
                assert_eq!((rg, cg), (re, ce), "clamp n={n} max={max_val} ex={extreme}");
            }
        }
        // Strictly in-range clamp returns true.
        let in_range: Vec<i32> = (0..n).map(|i| ((i * 131) % 16384) as i32).collect();
        let mut ce = vec![0u16; n];
        let mut cg = vec![0u16; n];
        assert_eq!(
            crate::crx_clamp_i32_to_u16(&in_range, &mut cg, 16383),
            scalar::crx_clamp_i32_to_u16(&in_range, &mut ce, 16383)
        );
        assert_eq!(cg, ce);
    }
}

fn assert_crx_state_eq(got: crate::CrxBitState, exp: crate::CrxBitState, label: &str, case: usize) {
    assert_eq!(
        (got.k, got.u, got.sp),
        (exp.k, exp.u, exp.sp),
        "{label} params case={case}"
    );
    assert!(got.bits_left <= 64 && exp.bits_left <= 64);
    assert_eq!(
        got.pos * 8 - got.bits_left as usize,
        exp.pos * 8 - exp.bits_left as usize,
        "{label} bit cursor case={case}: got={got:?} exp={exp:?}"
    );
    if got.bits_left < 64 {
        assert_eq!(
            got.buf << got.bits_left,
            0,
            "{label} dirty low bits case={case}"
        );
    }
    if exp.bits_left < 64 {
        assert_eq!(
            exp.buf << exp.bits_left,
            0,
            "{label} exp dirty low bits case={case}"
        );
    }
    let common = got.bits_left.min(exp.bits_left);
    if common > 0 {
        let sh = 64 - common;
        assert_eq!(
            got.buf >> sh,
            exp.buf >> sh,
            "{label} buffered bits case={case}"
        );
    }
}

#[test]
fn crx_decode_ll_and_hp_rows_match_scalar_bit_exact() {
    use crate::{CrxBitState, CrxLlRowStream};
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    for case in 0..48usize {
        let len = match case % 6 {
            0 => 0,
            1 => 3,
            2 => 16,
            3 => 64,
            4 => 512,
            _ => 2048,
        };
        let mut src_a = vec![0u8; len];
        let mut src_b = vec![0u8; len];
        for b in &mut src_a {
            let v = xorshift64(&mut rng) as u8;
            // Bias slightly toward 1-bits on even cases to exercise long valid rows and runs.
            *b = if case % 2 == 0 { v | 0x44 } else { v };
        }
        for b in &mut src_b {
            let v = xorshift64(&mut rng) as u8;
            *b = if case % 2 == 0 { v | 0x22 } else { v };
        }
        let w = [0usize, 1, 2, 3, 7, 16, 33, 97][case % 8];
        let prev_a: Vec<i32> = if case % 3 == 0 {
            Vec::new()
        } else if case % 3 == 1 {
            vec![512; w] // flat row triggers JPEG-LS run mode
        } else {
            (0..w).map(|i| 400 + ((i as i32 * 17) & 63)).collect()
        };
        let st0 = CrxBitState {
            pos: 0,
            buf: 0,
            bits_left: 0,
            k: (case % 10) as u32,
            u: (case % 17) as u32,
            sp: (case % 32) as u32,
        };
        let (mut se, mut sg) = (st0, st0);
        let (mut oe, mut og) = (vec![0i32; w], vec![0i32; w]);
        let re = scalar::crx_decode_ll_row(&src_a, &mut se, &prev_a, &mut oe, 8192);
        let rg = crate::crx_decode_ll_row(&src_a, &mut sg, &prev_a, &mut og, 8192);
        assert_eq!(rg, re, "ll_row ok case={case}");
        if re {
            assert_crx_state_eq(sg, se, "ll_row", case);
            assert_eq!(og, oe, "ll_row out case={case}");
        }

        let (mut sae, mut sbe, mut sag, mut sbg) = (st0, st0, st0, st0);
        let (mut oae, mut obe) = (vec![0i32; w], vec![0i32; w]);
        let (mut oag, mut obg) = (vec![0i32; w], vec![0i32; w]);
        let pe = scalar::crx_decode_ll_row_pair(
            CrxLlRowStream {
                src: &src_a,
                state: &mut sae,
                prev: &prev_a,
                out: &mut oae,
            },
            CrxLlRowStream {
                src: &src_b,
                state: &mut sbe,
                prev: &prev_a,
                out: &mut obe,
            },
            8192,
        );
        let pg = crate::crx_decode_ll_row_pair(
            CrxLlRowStream {
                src: &src_a,
                state: &mut sag,
                prev: &prev_a,
                out: &mut oag,
            },
            CrxLlRowStream {
                src: &src_b,
                state: &mut sbg,
                prev: &prev_a,
                out: &mut obg,
            },
            8192,
        );
        assert_eq!(pg, pe, "ll_pair ok case={case}");
        if pe {
            assert_crx_state_eq(sag, sae, "ll_pair.a", case);
            assert_crx_state_eq(sbg, sbe, "ll_pair.b", case);
            assert_eq!((oag, obg), (oae, obe), "ll_pair out case={case}");
        }

        let has_prev = case % 2 == 0;
        let ctx_prev: Vec<u8> = if has_prev {
            (0..w)
                .map(|i| u8::from(case % 4 != 0 && i % 5 == 0))
                .collect()
        } else {
            Vec::new()
        };
        let (mut hse, mut hsg) = (st0, st0);
        let (mut cce, mut ccg) = (vec![0u8; w], vec![0u8; w]);
        let (mut hoe, mut hog) = (vec![0i32; w], vec![0i32; w]);
        let he =
            scalar::crx_decode_hp_row(&src_a, &mut hse, &ctx_prev, &mut cce, &mut hoe, has_prev);
        let hg =
            crate::crx_decode_hp_row(&src_a, &mut hsg, &ctx_prev, &mut ccg, &mut hog, has_prev);
        assert_eq!(hg, he, "hp_row ok case={case}");
        if he {
            assert_crx_state_eq(hsg, hse, "hp_row", case);
            assert_eq!(ccg, cce, "hp_row ctx case={case}");
            assert_eq!(hog, hoe, "hp_row out case={case}");
        }
    }

    // Invalid state (bits_left > 64, pos > len, k > 15, sp > 31) fails cleanly.
    let buf = [0xFFu8; 32];
    for bad in [
        CrxBitState {
            bits_left: 65,
            ..Default::default()
        },
        CrxBitState {
            pos: 33,
            ..Default::default()
        },
        CrxBitState {
            k: 16,
            ..Default::default()
        },
        CrxBitState {
            sp: 32,
            ..Default::default()
        },
    ] {
        let mut s = bad;
        let mut out = [0i32; 4];
        assert!(!crate::crx_decode_ll_row(&buf, &mut s, &[], &mut out, 0));
        let mut s2 = bad;
        let mut ctx = [0u8; 4];
        assert!(!crate::crx_decode_hp_row(
            &buf,
            &mut s2,
            &[],
            &mut ctx,
            &mut out,
            false
        ));
    }
}

#[test]
fn rw2_unpack_lsb14_9_matches_scalar_bit_exact() {
    let mut rng = 0xA076_1D64_78BD_642Fu64;
    for &blocks in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 37] {
        for &tail in &[0usize, 1, 15] {
            let mut src = vec![0u8; blocks * 16 + tail];
            for b in &mut src {
                *b = xorshift64(&mut rng) as u8;
            }
            for dst_extra in [0usize, 5] {
                let mut exp = vec![0xBEEFu16; blocks * 9 + dst_extra];
                let mut got = exp.clone();
                let ne = scalar::rw2_unpack_lsb14_9_u16(&src, &mut exp);
                let ng = crate::rw2_unpack_lsb14_9_u16(&src, &mut got);
                assert_eq!(ng, ne);
                assert_eq!(got, exp, "blocks={blocks} tail={tail} extra={dst_extra}");
            }
            // Short destination caps cleanly to dst.len() / 9.
            if blocks >= 2 {
                let mut exp = vec![0xCAFEu16; 13];
                let mut got = exp.clone();
                assert_eq!(
                    crate::rw2_unpack_lsb14_9_u16(&src, &mut got),
                    scalar::rw2_unpack_lsb14_9_u16(&src, &mut exp)
                );
                assert_eq!(got, exp);
            }
        }
    }
}

#[test]
fn bayer_rcd_and_amaze_kernels_match_scalar_bit_exact() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed & 0x00FF_FFFF) as f32) / (0x0100_0000 as f32) * 3.5
    };
    for &len in &[0usize, 1, 3, 4, 7, 8, 9, 13, 17, 33, 128] {
        let row_len = len + 16;
        let mut rows: Vec<Vec<f32>> = (0..7)
            .map(|_| (0..row_len).map(|_| next_f32()).collect())
            .collect();
        let vh_rows: Vec<Vec<f32>> = (0..3)
            .map(|_| (0..row_len).map(|_| next_f32() * 0.25).collect())
            .collect();
        // Inject flat equal-pair and edge values (including NaN/Inf/-0.0/0.0) on larger rows.
        if len >= 17 {
            rows[3][3] = 0.5;
            rows[3][5] = 0.5;
            rows[3][1] = 0.5;
            rows[3][7] = 0.0;
            rows[3][9] = -0.0;
            rows[3][11] = f32::NAN;
            rows[3][13] = f32::INFINITY;
            rows[3][15] = f32::MAX;
        }
        let r5 = [
            rows[1].as_slice(),
            rows[2].as_slice(),
            rows[3].as_slice(),
            rows[4].as_slice(),
            rows[5].as_slice(),
        ];
        let mut exp = vec![-123.0f32; len + 2];
        let mut got = exp.clone();
        scalar::bayer_rcd_vh_dir_row_f32(r5, &mut exp[..len]);
        crate::bayer_rcd_vh_dir_row_f32(r5, &mut got[..len]);
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "rcd_vh len={len} i={i}: {g} vs {e}"
            );
        }

        let r7 = [
            rows[0].as_slice(),
            rows[1].as_slice(),
            rows[2].as_slice(),
            rows[3].as_slice(),
            rows[4].as_slice(),
            rows[5].as_slice(),
            rows[6].as_slice(),
        ];
        let v3 = [
            vh_rows[0].as_slice(),
            vh_rows[1].as_slice(),
            vh_rows[2].as_slice(),
        ];
        let mut exp_g = vec![-77.0f32; len + 2];
        let mut got_g = exp_g.clone();
        scalar::bayer_rcd_green_row_f32(r7, v3, &mut exp_g);
        crate::bayer_rcd_green_row_f32(r7, v3, &mut got_g);
        for (i, (g, e)) in got_g.iter().zip(exp_g.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "rcd_green len={len} i={i}: {g} vs {e}"
            );
        }

        // Finite rows for AMaZE (matching sanitized tile inputs) + exact NaN/Inf equivalence.
        let eq_f32 = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for first_is_chroma in [false, true] {
            let mut e_cdh = vec![-9.0f32; len];
            let mut e_cdv = e_cdh.clone();
            let mut e_dh = e_cdh.clone();
            let mut e_dv = e_cdh.clone();
            let mut g_cdh = e_cdh.clone();
            let mut g_cdv = e_cdh.clone();
            let mut g_dh = e_cdh.clone();
            let mut g_dv = e_cdh.clone();
            scalar::bayer_amaze_hv_row_f32(
                r7,
                first_is_chroma,
                &mut e_cdh,
                &mut e_cdv,
                &mut e_dh,
                &mut e_dv,
            );
            crate::bayer_amaze_hv_row_f32(
                r7,
                first_is_chroma,
                &mut g_cdh,
                &mut g_cdv,
                &mut g_dh,
                &mut g_dv,
            );
            for i in 0..len {
                assert!(eq_f32(g_cdh[i], e_cdh[i]), "amaze cdh len={len} i={i}");
                assert!(eq_f32(g_cdv[i], e_cdv[i]), "amaze cdv len={len} i={i}");
                assert!(eq_f32(g_dh[i], e_dh[i]), "amaze dh len={len} i={i}");
                assert!(eq_f32(g_dv[i], e_dv[i]), "amaze dv len={len} i={i}");
            }
        }

        let mut e_eh = vec![-5.0f32; len];
        let mut e_ev = e_eh.clone();
        let mut e_mh = e_eh.clone();
        let mut e_mv = e_eh.clone();
        let mut g_eh = e_eh.clone();
        let mut g_ev = e_eh.clone();
        let mut g_mh = e_eh.clone();
        let mut g_mv = e_eh.clone();
        scalar::bayer_amaze_var_row_f32(&rows[0], r5, &mut e_eh, &mut e_ev, &mut e_mh, &mut e_mv);
        crate::bayer_amaze_var_row_f32(&rows[0], r5, &mut g_eh, &mut g_ev, &mut g_mh, &mut g_mv);
        for i in 0..len {
            assert!(eq_f32(g_eh[i], e_eh[i]), "amaze eh len={len} i={i}");
            assert!(eq_f32(g_ev[i], e_ev[i]), "amaze ev len={len} i={i}");
            assert!(eq_f32(g_mh[i], e_mh[i]), "amaze mh len={len} i={i}");
            assert!(eq_f32(g_mv[i], e_mv[i]), "amaze mv len={len} i={i}");
        }
    }

    // Short/empty inputs must not panic or overwrite output sentinels.
    let short = [1.0f32, 2.0];
    let mut out = [42.0f32; 4];
    crate::bayer_rcd_vh_dir_row_f32([&short; 5], &mut out);
    crate::bayer_rcd_green_row_f32([&short; 7], [&short; 3], &mut out);
    assert_eq!(out, [42.0; 4]);
}
