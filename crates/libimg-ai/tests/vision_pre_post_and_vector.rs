//! Pre/post-processing, 5-point Umeyama alignment (with independent 2x2 SVD
//! oracle), NMS/Soft-NMS, L2 normalization, and SIMD cosine top-k tests.

use core::f64::consts::PI;

use libimg_ai::{
    ARCFACE_112_SIZE, ARCFACE_112_TEMPLATE, ColorEncoding, CosineMatch, CosineTopKOptions,
    Detection, FaceLandmarks5, ImageInput, ImagePreprocess, NmsConfig, NormRect, SimilarityAlign,
    SoftNmsMethod, VectorNorm, cosine_dot_f32_batch, cosine_dot_f32_batch_safe, cosine_top_k,
    cosine_top_k_with_options, dot_f32, dot_f32_safe, l2_norm_f32, l2_normalize,
    l2_normalize_in_place, nms_detections, soft_nms_detections,
};
use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ImageSpec, ImgError, Orientation, PixelFormat,
    ResourceBudget, SampleType, TransferFn,
};
use libimg_ir::ImageViewF32;
use libimg_ops::{BorderMode, ResampleFilter};
use proptest::prelude::*;

fn next_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

/// Independent explicit 2x2 SVD Umeyama (1991) oracle (`Sigma = U D V^T`,
/// `S = diag(1, sign(det(U) det(V)))`, `R = U S V^T`, `c = tr(D S) / var_x`).
fn svd_umeyama_2d_oracle(
    src: &[[f64; 2]; 5],
    dst: &[[f64; 2]; 5],
) -> (f64, [[f64; 2]; 2], [f64; 2]) {
    let mut mx = [0.0; 2];
    let mut my = [0.0; 2];
    for i in 0..5 {
        mx[0] += src[i][0] / 5.0;
        mx[1] += src[i][1] / 5.0;
        my[0] += dst[i][0] / 5.0;
        my[1] += dst[i][1] / 5.0;
    }
    let mut var_x = 0.0;
    let mut sig = [[0.0; 2]; 2];
    for i in 0..5 {
        let dx = [src[i][0] - mx[0], src[i][1] - mx[1]];
        let dy = [dst[i][0] - my[0], dst[i][1] - my[1]];
        var_x += (dx[0] * dx[0] + dx[1] * dx[1]) / 5.0;
        for r in 0..2 {
            for c in 0..2 {
                sig[r][c] += dy[r] * dx[c] / 5.0;
            }
        }
    }
    // Symmetric eigendecomposition of Sigma^T Sigma for V and singular values.
    let g00 = sig[0][0] * sig[0][0] + sig[1][0] * sig[1][0];
    let g01 = sig[0][0] * sig[0][1] + sig[1][0] * sig[1][1];
    let g11 = sig[0][1] * sig[0][1] + sig[1][1] * sig[1][1];
    let phi = 0.5 * (2.0 * g01).atan2(g00 - g11);
    let (sp, cp) = phi.sin_cos();
    let v = [[cp, -sp], [sp, cp]]; // det(V) = +1
    let av0 = [
        sig[0][0] * cp + sig[0][1] * sp,
        sig[1][0] * cp + sig[1][1] * sp,
    ];
    let av1 = [
        -sig[0][0] * sp + sig[0][1] * cp,
        -sig[1][0] * sp + sig[1][1] * cp,
    ];
    let s0 = av0[0].hypot(av0[1]);
    let s1 = av1[0].hypot(av1[1]);
    let u0 = [av0[0] / s0, av0[1] / s0];
    let u1 = [av1[0] / s1, av1[1] / s1];
    let u = [[u0[0], u1[0]], [u0[1], u1[1]]];
    let det_u = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let det_v = v[0][0] * v[1][1] - v[0][1] * v[1][0];
    let s_diag1 = if det_u * det_v < 0.0 { -1.0 } else { 1.0 };
    // R = U * diag(1, s_diag1) * V^T
    let r = [
        [
            u[0][0] * v[0][0] + u[0][1] * s_diag1 * v[0][1],
            u[0][0] * v[1][0] + u[0][1] * s_diag1 * v[1][1],
        ],
        [
            u[1][0] * v[0][0] + u[1][1] * s_diag1 * v[0][1],
            u[1][0] * v[1][0] + u[1][1] * s_diag1 * v[1][1],
        ],
    ];
    let scale = (s0 + s_diag1 * s1) / var_x;
    let t = [
        my[0] - scale * (r[0][0] * mx[0] + r[0][1] * mx[1]),
        my[1] - scale * (r[1][0] * mx[0] + r[1][1] * mx[1]),
    ];
    (scale, r, t)
}

#[test]
fn preprocess_letterbox_center_crop_extreme_and_unaligned() {
    let budget = ResourceBudget::strict();

    // 1x1 -> 1x1, 1x1 -> 320x320, 1x1 -> 7x5, 13x7 -> 11x19
    let one = [[0.25f32, 0.5, 0.75, 1.0]];
    let inp1 = ImageInput::from_rgba_f32(1, 1, &one, ColorEncoding::SrgbRgb).unwrap();
    for (tw, th) in [(1, 1), (320, 320), (7, 5)] {
        let pp = ImagePreprocess::letterbox(tw, th, [0.5, 0.5, 0.5])
            .with_normalize([0.5, 0.5, 0.5], [0.25, 0.5, 0.25]);
        let (t, tf) = pp.apply(&inp1, &budget).unwrap();
        assert_eq!(t.dims(), &[1, 3, th as usize, tw as usize]);
        assert!(t.is_all_finite());
        let side = tw.min(th);
        assert_eq!((tf.resized_width, tf.resized_height), (side, side));
        if (tw, th) == (7, 5) {
            assert_eq!((tf.pad_x, tf.pad_y), (1, 0));
            // Pad pixel (0, 0) normalized: (0.5 - 0.5) / std = 0.
            assert_eq!(t.as_slice()[0], 0.0);
            // Active pixel (1, 0) normalized: (-1.0, 0.0, +1.0).
            let plane = 35;
            assert!((t.as_slice()[1] - (-1.0)).abs() < 1e-6);
            assert!((t.as_slice()[plane + 1] - 0.0).abs() < 1e-6);
            assert!((t.as_slice()[2 * plane + 1] - 1.0).abs() < 1e-6);
        }
    }

    // Unaligned 13x7 -> 11x19 with all 3 filters + inverse mapping roundtrip.
    let mut rng = 0x1234_5678;
    let px: Vec<[f32; 4]> = (0..13 * 7)
        .map(|_| {
            [
                next_f32(&mut rng).abs(),
                next_f32(&mut rng).abs(),
                next_f32(&mut rng).abs(),
                1.0,
            ]
        })
        .collect();
    let inp = ImageInput::from_rgba_f32(13, 7, &px, ColorEncoding::SrgbRgb).unwrap();
    for filter in [
        ResampleFilter::Bilinear,
        ResampleFilter::Bicubic,
        ResampleFilter::Lanczos3,
    ] {
        for pp in [
            ImagePreprocess::letterbox(11, 19, [0.1, 0.2, 0.3]).with_filter(filter),
            ImagePreprocess::center_crop(11, 19).with_filter(filter),
        ] {
            let (t, tf) = pp.apply(&inp, &budget).unwrap();
            assert_eq!(t.dims(), &[1, 3, 19, 11]);
            assert!(t.is_all_finite());
            let fwd = tf.map_point_from_source_norm(0.5, 0.5);
            let back = tf.map_point_to_source_norm(fwd[0], fwd[1]);
            assert!((back[0] - 0.5).abs() < 1e-5);
            assert!((back[1] - 0.5).abs() < 1e-5);
        }
    }

    // Extreme aspect ratio 10000x1 and 1x10000 -> 224x224 under a tight 2 MiB budget
    // (proves CenterCrop crops before resizing instead of allocating 2.24M x 224).
    let mut tight = ResourceBudget::strict();
    tight.max_live_bytes = 2 * 1024 * 1024;
    tight.max_total_bytes = 4 * 1024 * 1024;
    let strip = vec![[0.4f32, 0.6, 0.8, 1.0]; 10_000];
    for (w, h) in [(10_000, 1), (1, 10_000)] {
        let s_in = ImageInput::from_rgba_f32(w, h, &strip, ColorEncoding::SrgbRgb).unwrap();
        let (tc, tfc) = ImagePreprocess::center_crop(224, 224)
            .apply(&s_in, &tight)
            .unwrap();
        assert_eq!(tc.dims(), &[1, 3, 224, 224]);
        assert_eq!((tfc.crop_width, tfc.crop_height), (1, 1));
        let (tl, tfl) = ImagePreprocess::letterbox(224, 224, [0.0; 3])
            .apply(&s_in, &tight)
            .unwrap();
        assert_eq!(tl.dims(), &[1, 3, 224, 224]);
        assert!(tfl.resized_width >= 1 && tfl.resized_height >= 1);
    }

    // Invalid configs fail closed.
    assert!(
        ImagePreprocess::letterbox(0, 8, [0.0; 3])
            .validate()
            .is_err()
    );
    assert!(
        ImagePreprocess::letterbox(8, 8, [f32::NAN, 0.0, 0.0])
            .validate()
            .is_err()
    );
    assert!(
        ImagePreprocess::center_crop(8, 8)
            .with_normalize([0.0; 3], [0.0, 1.0, 1.0])
            .validate()
            .is_err()
    );
    assert!(
        ImagePreprocess::center_crop(8, 8)
            .with_normalize([0.0; 3], [f32::from_bits(1), 1.0, 1.0])
            .validate()
            .is_err()
    );
    assert!(
        ImagePreprocess::center_crop(8, 8)
            .apply_batch(&[], &budget)
            .is_err()
    );
}

#[test]
fn preprocess_orientations_color_encoding_spec_and_batch() {
    let budget = ResourceBudget::strict();
    // 3x2 distinct values; verify every EXIF orientation followed by its inverse
    // reproduces the original pixels exactly.
    let orig: Vec<[f32; 4]> = (0..6)
        .map(|i| [(i + 1) as f32 * 0.1, (i + 1) as f32 * 0.05, 0.5, 1.0])
        .collect();
    for tag in 1u16..=8 {
        let o = Orientation::from_exif(tag).unwrap();
        let (ow, oh) = o.oriented_dims(3, 2);
        let inp = ImageInput::from_rgba_f32(3, 2, &orig, ColorEncoding::SrgbRgb)
            .unwrap()
            .with_orientation(o);
        let (t, tf) = ImagePreprocess::letterbox(ow, oh, [0.0; 3])
            .apply(&inp, &budget)
            .unwrap();
        assert_eq!((tf.src_width, tf.src_height), (ow, oh));
        let plane = (ow * oh) as usize;
        let mid: Vec<[f32; 4]> = (0..plane)
            .map(|i| {
                [
                    t.as_slice()[i],
                    t.as_slice()[plane + i],
                    t.as_slice()[2 * plane + i],
                    1.0,
                ]
            })
            .collect();
        let back_in = ImageInput::from_rgba_f32(ow, oh, &mid, ColorEncoding::SrgbRgb)
            .unwrap()
            .with_orientation(o.inverse());
        let (tb, _) = ImagePreprocess::letterbox(3, 2, [0.0; 3])
            .apply(&back_in, &budget)
            .unwrap();
        for (i, orig_px) in orig.iter().enumerate() {
            assert_eq!(
                tb.as_slice()[i].to_bits(),
                orig_px[0].to_bits(),
                "tag={tag} i={i}"
            );
        }
    }

    // BGRA + premultiplied + linear -> sRGB RGB via ImageSpec.
    let bgra_fmt = PixelFormat::new(
        ChannelLayout::Bgra,
        SampleType::F32,
        BitDepth::new(32).unwrap(),
        false,
    )
    .unwrap();
    let mut spec = ImageSpec::new(1, 1, bgra_fmt).unwrap();
    spec.color.transfer = TransferFn::Linear;
    spec.color.alpha = AlphaMode::Premultiplied;
    // Premultiplied BGRA with alpha = 0.5 -> unpremul B=0.0, G=0.5, R=1.0 (linear).
    let px = [[0.0f32, 0.25, 0.5, 0.5]];
    let inp = ImageInput::from_spec(&spec, &px).unwrap();
    let (t, _) = ImagePreprocess::letterbox(1, 1, [0.0; 3])
        .with_encoding(ColorEncoding::SrgbRgb)
        .apply(&inp, &budget)
        .unwrap();
    assert!((t.as_slice()[0] - 1.0).abs() < 1e-6);
    assert!((t.as_slice()[1] - libimg_ops::color::linear_to_srgb_channel(0.5)).abs() < 1e-6);
    assert_eq!(t.as_slice()[2], 0.0);

    // CMYK and PQ specs fail closed.
    let cmyk_fmt = PixelFormat::new(
        ChannelLayout::Cmyk,
        SampleType::F32,
        BitDepth::new(32).unwrap(),
        false,
    )
    .unwrap();
    let cmyk_spec = ImageSpec::new(1, 1, cmyk_fmt).unwrap();
    assert!(matches!(
        ImageInput::from_spec(&cmyk_spec, &px),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Non-finite pixel channels sanitize to 0 before normalization.
    let bad_px = [[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0]];
    let bad_in = ImageInput::from_rgba_f32(1, 1, &bad_px, ColorEncoding::SrgbRgb).unwrap();
    let (tb, _) = ImagePreprocess::letterbox(1, 1, [0.0; 3])
        .apply(&bad_in, &budget)
        .unwrap();
    assert_eq!(tb.as_slice(), &[0.0, 0.0, 0.0]);

    // Batch matches individual apply bit-for-bit.
    let a = [[0.1f32, 0.2, 0.3, 1.0]; 4];
    let b = [[0.9f32, 0.4, 0.1, 1.0]; 6];
    let ia = ImageInput::from_rgba_f32(2, 2, &a, ColorEncoding::SrgbRgb).unwrap();
    let ib = ImageInput::from_rgba_f32(3, 2, &b, ColorEncoding::SrgbRgb).unwrap();
    let pp = ImagePreprocess::letterbox(4, 4, [0.5; 3]).with_normalize([0.5; 3], [0.5; 3]);
    let (ta, tfa) = pp.apply(&ia, &budget).unwrap();
    let (tb2, tfb) = pp.apply(&ib, &budget).unwrap();
    let (batch, tfs) = pp.apply_batch(&[ia, ib], &budget).unwrap();
    assert_eq!(batch.dims(), &[2, 3, 4, 4]);
    assert_eq!(tfs, vec![tfa, tfb]);
    assert_eq!(&batch.as_slice()[..48], ta.as_slice());
    assert_eq!(&batch.as_slice()[48..], tb2.as_slice());
}

#[test]
fn umeyama_5pt_exact_recovery_svd_oracle_warp_and_degenerate() {
    let dst = ARCFACE_112_TEMPLATE.to_f64_array();

    // Exact recovery across scales, rotations, and translations.
    for &scale in &[0.15, 0.5, 1.0, 2.75, 12.0] {
        for &theta in &[0.0, 0.37, PI * 0.5, PI, -0.73, -2.4] {
            let (st, ct) = theta.sin_cos();
            let tx = 143.25;
            let ty = -67.5;
            // Construct src = scale * R(theta) * dst + t; estimate(src, dst) recovers inverse.
            let mut src = [[0.0; 2]; 5];
            for i in 0..5 {
                src[i] = [
                    scale * (ct * dst[i][0] - st * dst[i][1]) + tx,
                    scale * (st * dst[i][0] + ct * dst[i][1]) + ty,
                ];
            }
            let tf = SimilarityAlign::estimate_umeyama_5pt(&src, &dst).unwrap();
            assert!((tf.scale - 1.0 / scale).abs() < 1e-12 * (1.0 / scale));
            assert!((tf.cos_theta - ct).abs() < 1e-12);
            assert!((tf.sin_theta - (-st)).abs() < 1e-12);
            for i in 0..5 {
                let p = tf.apply(src[i]);
                assert!((p[0] - dst[i][0]).abs() < 1e-10);
                assert!((p[1] - dst[i][1]).abs() < 1e-10);
            }
        }
    }

    // Noisy and mirrored-asymmetric 5-point sets match explicit 2x2 SVD oracle
    // and always enforce proper rotation det(R) = +1.
    let mut rng = 0x9988_7766;
    for mirrored in [false, true] {
        for _ in 0..10 {
            let mut src = [[0.0; 2]; 5];
            for i in 0..5 {
                let x = if mirrored { -dst[i][0] } else { dst[i][0] };
                src[i] = [
                    1.8 * x + 30.0 + f64::from(next_f32(&mut rng)) * 4.0,
                    1.8 * dst[i][1] + 50.0 + f64::from(next_f32(&mut rng)) * 4.0,
                ];
            }
            let tf = SimilarityAlign::estimate_umeyama_5pt(&src, &dst).unwrap();
            let (os, or, ot) = svd_umeyama_2d_oracle(&src, &dst);
            let det_r = tf.cos_theta * tf.cos_theta + tf.sin_theta * tf.sin_theta;
            assert!((det_r - 1.0).abs() < 1e-12);
            assert!(
                (tf.scale - os).abs() < 1e-11,
                "mirrored={mirrored} {} vs {os}",
                tf.scale
            );
            assert!((tf.cos_theta - or[0][0]).abs() < 1e-11);
            assert!((tf.sin_theta - or[1][0]).abs() < 1e-11);
            assert!((tf.tx - ot[0]).abs() < 1e-9);
            assert!((tf.ty - ot[1]).abs() < 1e-9);
        }
    }

    // Bilinear warp on a linear-ramp 256x256 image with a rotated+scaled face:
    // bilinear interpolation reproduces affine functions exactly inside bounds!
    let (sw, sh) = (256u32, 256u32);
    let mut img = vec![[0.0f32; 4]; (sw * sh) as usize];
    for y in 0..sh {
        for x in 0..sw {
            img[(y * sw + x) as usize] = [x as f32 / 255.0, y as f32 / 255.0, 0.25, 1.0];
        }
    }
    let view = ImageViewF32::new(sw, sh, &img).unwrap();
    let (st, ct) = 0.4f64.sin_cos();
    let mut src_lm = [[0.0f32; 2]; 5];
    for i in 0..5 {
        let dx = dst[i][0] - 56.0;
        let dy = dst[i][1] - 56.0;
        src_lm[i] = [
            (1.3 * (ct * dx - st * dy) + 128.0) as f32,
            (1.3 * (st * dx + ct * dy) + 128.0) as f32,
        ];
    }
    let aligner = SimilarityAlign::arcface_112();
    let budget = ResourceBudget::strict();
    let crop = aligner
        .warp_rgba_f32(&view, &FaceLandmarks5::from_array(src_lm), &budget)
        .unwrap();
    assert_eq!(
        (crop.width, crop.height),
        (ARCFACE_112_SIZE, ARCFACE_112_SIZE)
    );
    let inv = crop.transform.inverse().unwrap();
    for &(dx, dy) in &[(20u32, 20u32), (56, 56), (38, 52), (73, 51), (70, 92)] {
        let sp = inv.apply([f64::from(dx), f64::from(dy)]);
        let p = crop.pixels[(dy * 112 + dx) as usize];
        assert!((f64::from(p[0]) - sp[0] / 255.0).abs() < 1e-5);
        assert!((f64::from(p[1]) - sp[1] / 255.0).abs() < 1e-5);
        assert!((p[2] - 0.25).abs() < 1e-5);
    }

    // Non-finite source pixel + 1x1 image + all BorderModes produce zero NaNs.
    let nan_px = [[f32::NAN, f32::INFINITY, -0.0, 1.0]];
    let view1 = ImageViewF32::new(1, 1, &nan_px).unwrap();
    for border in [BorderMode::Zero, BorderMode::Clamp, BorderMode::Reflect] {
        let mut a = SimilarityAlign::arcface_112();
        a.border = border;
        let c = a
            .warp_rgba_f32(&view1, &ARCFACE_112_TEMPLATE, &budget)
            .unwrap();
        assert!(c.pixels.iter().flatten().all(|v| v.is_finite()));
    }

    // Degenerate / collinear / non-finite / isotropic pure reflection all fail closed.
    let coincident = [[10.0, 20.0]; 5];
    let four_plus_one = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [5.0, 9.0]];
    let col_h = [[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]];
    let col_v = [[5.0, 0.0], [5.0, 1.0], [5.0, 2.0], [5.0, 3.0], [5.0, 4.0]];
    let col_d = [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]];
    let near_col = [
        [0.0, 0.0],
        [1.0, 1e-7],
        [2.0, 0.0],
        [3.0, -1e-7],
        [4.0, 0.0],
    ];
    let mut with_nan = dst;
    with_nan[2][1] = f64::NAN;
    let mut with_inf = dst;
    with_inf[0][0] = f64::INFINITY;
    let tiny = dst.map(|[x, y]| [x * 1e-8, y * 1e-8]); // scale 1e8 > MAX_ALIGN_SCALE
    for bad in [
        coincident,
        four_plus_one,
        col_h,
        col_v,
        col_d,
        near_col,
        with_nan,
        with_inf,
        tiny,
    ] {
        assert!(SimilarityAlign::estimate_umeyama_5pt(&bad, &dst).is_err());
    }

    // Regular pentagon reflected across Y axis is an isotropic pure reflection (tr(D S) == 0).
    let mut pent = [[0.0; 2]; 5];
    let mut pent_ref = [[0.0; 2]; 5];
    for i in 0..5 {
        let ang = 2.0 * PI * (i as f64) / 5.0;
        pent[i] = [ang.cos() * 20.0, ang.sin() * 20.0];
        pent_ref[i] = [-pent[i][0], pent[i][1]];
    }
    assert!(SimilarityAlign::estimate_umeyama_5pt(&pent_ref, &pent).is_err());

    // Budget exceeded on warp output.
    let mut tight = ResourceBudget::strict();
    tight.max_live_bytes = 1024;
    assert!(
        aligner
            .warp_rgba_f32(&view, &ARCFACE_112_TEMPLATE, &tight)
            .is_err()
    );
}

#[test]
fn nms_and_soft_nms_edge_cases_and_tie_breaking() {
    let cfg = NmsConfig::default();
    assert!(nms_detections(&[], &cfg).unwrap().is_empty());
    assert!(
        soft_nms_detections(&[], &cfg, SoftNmsMethod::Linear)
            .unwrap()
            .is_empty()
    );
    assert!(
        soft_nms_detections(&[], &cfg, SoftNmsMethod::Gaussian { sigma: 0.5 })
            .unwrap()
            .is_empty()
    );

    // Invalid configs.
    assert!(
        nms_detections(
            &[],
            &NmsConfig {
                iou_threshold: -0.1,
                ..cfg
            }
        )
        .is_err()
    );
    assert!(
        nms_detections(
            &[],
            &NmsConfig {
                iou_threshold: 1.1,
                ..cfg
            }
        )
        .is_err()
    );
    assert!(
        nms_detections(
            &[],
            &NmsConfig {
                iou_threshold: f32::NAN,
                ..cfg
            }
        )
        .is_err()
    );
    assert!(
        nms_detections(
            &[],
            &NmsConfig {
                score_threshold: f32::INFINITY,
                ..cfg
            }
        )
        .is_err()
    );
    assert!(soft_nms_detections(&[], &cfg, SoftNmsMethod::Gaussian { sigma: 0.0 }).is_err());
    assert!(soft_nms_detections(&[], &cfg, SoftNmsMethod::Gaussian { sigma: f32::NAN }).is_err());

    let r_a = NormRect::new(0.0, 0.0, 0.5, 0.5).unwrap();
    let r_b = NormRect::new(0.1, 0.0, 0.5, 0.5).unwrap(); // inter=0.2, union=0.3, iou=2/3
    let r_c = NormRect::new(0.6, 0.6, 0.2, 0.2).unwrap(); // disjoint
    let r_zero = NormRect::new(0.0, 0.0, 0.0, 0.5).unwrap();
    assert!((r_a.iou(r_b) - (2.0 / 3.0)).abs() < 1e-6);
    assert_eq!(r_a.iou(r_c), 0.0);
    assert_eq!(r_a.iou(r_zero), 0.0);

    // Exact score ties break by class_id asc, then input index asc (-0.0 == +0.0).
    let tied = [
        Detection {
            rect: r_a,
            score: 0.8,
            class_id: 2,
            landmarks: None,
        },
        Detection {
            rect: r_b,
            score: 0.8,
            class_id: 1,
            landmarks: None,
        },
        Detection {
            rect: r_a,
            score: 0.8,
            class_id: 1,
            landmarks: None,
        },
        Detection {
            rect: r_c,
            score: -0.0,
            class_id: 0,
            landmarks: None,
        },
        Detection {
            rect: r_zero,
            score: 0.0,
            class_id: 0,
            landmarks: None,
        },
    ];
    let kept = nms_detections(
        &tied,
        &NmsConfig {
            max_detections: usize::MAX,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!(kept.len(), 4);
    assert_eq!((kept[0].class_id, kept[0].rect), (1, r_b)); // idx 1 beats idx 2, suppresses idx 2
    assert_eq!((kept[1].class_id, kept[1].rect), (2, r_a)); // different class kept
    assert_eq!(kept[2].rect, r_c);
    assert_eq!(kept[2].score.to_bits(), 0.0f32.to_bits());
    assert_eq!(kept[3].rect, r_zero);

    // Class-agnostic suppresses class 2 too.
    let kept_ag = nms_detections(
        &tied,
        &NmsConfig {
            class_agnostic: true,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!(kept_ag.len(), 3);
    assert_eq!(kept_ag[0].class_id, 1);

    // max_detections == 0 returns empty, still rejects NaN score.
    assert!(
        nms_detections(
            &tied,
            &NmsConfig {
                max_detections: 0,
                ..cfg
            }
        )
        .unwrap()
        .is_empty()
    );
    let bad_det = [Detection {
        rect: r_a,
        score: f32::NAN,
        class_id: 0,
        landmarks: None,
    }];
    assert!(
        nms_detections(
            &bad_det,
            &NmsConfig {
                max_detections: 0,
                ..cfg
            }
        )
        .is_err()
    );

    // Soft-NMS linear & Gaussian exact decay + re-ranking.
    let dets = [
        Detection {
            rect: r_a,
            score: 0.9,
            class_id: 0,
            landmarks: None,
        },
        Detection {
            rect: r_b,
            score: 0.6,
            class_id: 0,
            landmarks: None,
        },
        Detection {
            rect: r_c,
            score: 0.3,
            class_id: 0,
            landmarks: None,
        },
    ];
    let lin = soft_nms_detections(&dets, &cfg, SoftNmsMethod::Linear).unwrap();
    assert_eq!(lin.len(), 3);
    assert_eq!(lin[0].rect, r_a);
    assert_eq!(lin[1].rect, r_c); // r_b decayed to 0.6 * (1 - 2/3) = 0.2 < 0.3
    assert!((lin[2].score - 0.2).abs() < 1e-6);

    let lin_pruned = soft_nms_detections(
        &dets,
        &NmsConfig {
            score_threshold: 0.25,
            ..cfg
        },
        SoftNmsMethod::Linear,
    )
    .unwrap();
    assert_eq!(lin_pruned.len(), 2);

    let gau = soft_nms_detections(&dets, &cfg, SoftNmsMethod::Gaussian { sigma: 0.5 }).unwrap();
    let expected_b = 0.6 * (-(4.0f64 / 9.0) / 0.5).exp();
    assert_eq!(gau[1].rect, r_c);
    assert!((f64::from(gau[2].score) - expected_b).abs() < 1e-6);

    // P2-4: Soft-NMS rejects retained negative scores (multiplicative decay
    // would raise them toward 0), while pruning negative scores below a
    // non-negative threshold and accepting -0.0.
    let neg_dets = vec![
        Detection {
            rect: r_a,
            score: -0.5,
            class_id: 0,
            landmarks: None,
        },
        Detection {
            rect: r_b,
            score: -0.8,
            class_id: 0,
            landmarks: None,
        },
    ];
    let neg_cfg = NmsConfig {
        score_threshold: -1.0,
        ..cfg
    };
    assert!(soft_nms_detections(&neg_dets, &neg_cfg, SoftNmsMethod::Linear).is_err());
    assert!(
        soft_nms_detections(&neg_dets, &neg_cfg, SoftNmsMethod::Gaussian { sigma: 0.5 }).is_err()
    );
    assert!(
        soft_nms_detections(&neg_dets, &cfg, SoftNmsMethod::Linear)
            .unwrap()
            .is_empty()
    );
    let nz = soft_nms_detections(
        &[Detection {
            rect: r_a,
            score: -0.0,
            class_id: 0,
            landmarks: None,
        }],
        &cfg,
        SoftNmsMethod::Linear,
    )
    .unwrap();
    assert_eq!(nz.len(), 1);
    assert_eq!(nz[0].score.to_bits(), 0.0f32.to_bits());
}

#[test]
fn l2_normalize_and_cosine_top_k_edge_cases_and_determinism() {
    // P3-1: subnormal per-term products whose sum exceeds f32::MIN_POSITIVE
    // fall back to f64 under VectorNorm::Normalize without losing mantissa bits.
    let sub_q = vec![1.0e-20f32; 1024];
    for simd in [false, true] {
        let top = cosine_top_k_with_options(
            &sub_q,
            &sub_q,
            1,
            CosineTopKOptions::default()
                .with_norm(VectorNorm::Normalize)
                .with_simd_enabled(simd),
        )
        .unwrap();
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].score, 1.0, "simd={simd} got {}", top[0].score);
    }

    // l2_normalize_in_place leaves buffer bit-identical on failure.
    assert!(l2_normalize(&[]).is_err());
    for bad in [
        vec![0.0f32, -0.0, 0.0],
        vec![1.0, f32::NAN, 2.0],
        vec![1.0, f32::INFINITY, 0.0],
        vec![f32::NEG_INFINITY, 0.0, 0.0],
    ] {
        let mut v = bad.clone();
        assert!(l2_normalize_in_place(&mut v).is_err());
        let vb: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        let bb: Vec<u32> = bad.iter().map(|x| x.to_bits()).collect();
        assert_eq!(vb, bb);
    }

    // Overflow-safe and subnormal-safe normalization.
    let huge = l2_normalize(&[f32::MAX, f32::MAX]).unwrap();
    assert!((huge[0] - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    assert!((huge[1] - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    let sub = l2_normalize(&[f32::from_bits(1), -f32::from_bits(1)]).unwrap();
    assert!((sub[0] - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    assert!((sub[1] + core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);

    // Safe vs SIMD 0-ULP parity across boundary dimensions.
    let mut rng = 0x5151_7604;
    for dim in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 512, 1025] {
        let q: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng)).collect();
        let mat: Vec<f32> = (0..dim * 9).map(|_| next_f32(&mut rng)).collect();
        assert_eq!(
            dot_f32(&q, &mat, true).to_bits(),
            dot_f32_safe(&q, &mat).to_bits()
        );
        let mut o_safe = vec![-99.0f32; 9];
        let mut o_simd = vec![-99.0f32; 9];
        cosine_dot_f32_batch_safe(&q, &mat, &mut o_safe);
        cosine_dot_f32_batch(&q, &mat, &mut o_simd, true);
        for (a, b) in o_safe.iter().zip(o_simd.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "dim={dim}");
        }
    }

    // cosine_top_k boundary & error cases.
    assert!(cosine_top_k(&[], &[], 5).unwrap().is_empty());
    assert!(cosine_top_k(&[], &[1.0], 5).is_err());
    assert!(cosine_top_k(&[1.0, 0.0], &[1.0, 0.0, 0.5], 2).is_err());
    assert!(cosine_top_k(&[0.0, -0.0], &[1.0, 0.0], 1).is_err());
    assert!(cosine_top_k(&[f32::NAN, 1.0], &[1.0, 0.0], 1).is_err());
    assert!(cosine_top_k(&[f32::INFINITY, 0.0], &[1.0, 0.0], 1).is_err());
    assert!(cosine_top_k(&[1.0, 0.0], &[], 5).unwrap().is_empty());
    assert!(
        cosine_top_k(&[1.0, 0.0], &[1.0, 0.0], 0)
            .unwrap()
            .is_empty()
    );
    assert!(
        cosine_top_k_with_options(
            &[1.0, 0.0],
            &[1.0, 0.0],
            1,
            CosineTopKOptions::default().with_max_workers(Some(0))
        )
        .is_err()
    );

    // Non-finite and zero-norm candidate rows + tie-breaking + k = usize::MAX.
    let q = [1.0f32, 0.0];
    let cands = [
        0.5,
        0.0, // 0: pre=0.5, norm=1.0
        f32::NAN,
        0.0, // 1: skipped
        0.0,
        f32::INFINITY, // 2: 0*Inf = NaN -> skipped
        0.0,
        0.0, // 3: pre=0.0, norm=skipped
        0.5,
        0.0, // 4: tie with 0 (0 wins)
        -1.0,
        0.0, // 5: -1.0
    ];
    let pre = cosine_top_k(&q, &cands, usize::MAX).unwrap();
    assert_eq!(
        pre,
        vec![
            CosineMatch {
                index: 0,
                score: 0.5
            },
            CosineMatch {
                index: 4,
                score: 0.5
            },
            CosineMatch {
                index: 3,
                score: 0.0
            },
            CosineMatch {
                index: 5,
                score: -1.0
            },
        ]
    );
    let norm = cosine_top_k_with_options(
        &q,
        &cands,
        usize::MAX,
        CosineTopKOptions::default().with_norm(VectorNorm::Normalize),
    )
    .unwrap();
    assert_eq!(
        norm,
        vec![
            CosineMatch {
                index: 0,
                score: 1.0
            },
            CosineMatch {
                index: 4,
                score: 1.0
            },
            CosineMatch {
                index: 5,
                score: -1.0
            },
        ]
    );

    // Subnormal & huge vectors under VectorNorm::Normalize stay accurate.
    let ext = cosine_top_k_with_options(
        &[1.0e-22, 0.0],
        &[1.0e-22, 0.0, 1.0e30, 0.0, 0.0, 1.0e-22],
        3,
        CosineTopKOptions::default().with_norm(VectorNorm::Normalize),
    )
    .unwrap();
    assert!((ext[0].score - 1.0).abs() < 1e-6);
    assert!((ext[1].score - 1.0).abs() < 1e-6);
    assert_eq!(ext[2].score, 0.0);

    // 1T vs 12T (and clamped 64T) & safe vs SIMD 0-ULP determinism on 2,500 x 512-d.
    let (rows, dim) = (2_500usize, 512usize);
    let q512 = l2_normalize(&(0..dim).map(|_| next_f32(&mut rng)).collect::<Vec<_>>()).unwrap();
    assert!((l2_norm_f32(&q512).unwrap() - 1.0).abs() < 1e-6);
    let mut mat = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &mut mat[r * dim..(r + 1) * dim];
        for x in row.iter_mut() {
            *x = next_f32(&mut rng);
        }
        l2_normalize_in_place(row).unwrap();
    }
    // Inject exact duplicate tie across worker boundary + a NaN row.
    let (left, right) = mat.split_at_mut(1_900 * dim);
    right[..dim].copy_from_slice(&left[100 * dim..101 * dim]);
    mat[777 * dim + 13] = f32::NAN;

    for mode in [VectorNorm::PreNormalized, VectorNorm::Normalize] {
        let base = cosine_top_k_with_options(
            &q512,
            &mat,
            32,
            CosineTopKOptions::default()
                .with_norm(mode)
                .with_max_workers(Some(1)),
        )
        .unwrap();
        for (simd, workers) in [
            (false, Some(12)),
            (true, Some(1)),
            (true, Some(12)),
            (true, Some(64)),
        ] {
            let got = cosine_top_k_with_options(
                &q512,
                &mat,
                32,
                CosineTopKOptions::default()
                    .with_norm(mode)
                    .with_simd_enabled(simd)
                    .with_max_workers(workers),
            )
            .unwrap();
            assert_eq!(got.len(), base.len());
            for (g, b) in got.iter().zip(base.iter()) {
                assert_eq!(g.index, b.index);
                assert_eq!(g.score.to_bits(), b.score.to_bits());
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_norm_rect_clamped_always_valid(
        x1 in -10.0f32..10.0,
        y1 in -10.0f32..10.0,
        x2 in -10.0f32..10.0,
        y2 in -10.0f32..10.0,
    ) {
        let r = NormRect::from_xyxy_clamped(x1, y1, x2, y2).unwrap();
        prop_assert!(r.validate().is_ok());
        let iou = r.iou(r);
        if r.w > 0.0 && r.h > 0.0 {
            prop_assert!((iou - 1.0).abs() < 1e-6);
        } else {
            prop_assert_eq!(iou, 0.0);
        }
    }

    #[test]
    fn prop_dot_and_top_k_match_brute_force(
        dim in 1usize..40,
        rows in 0usize..25,
        k in 0usize..30,
        seed in any::<u64>(),
    ) {
        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut q: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng)).collect();
        if q.iter().all(|&x| x == 0.0) {
            q[0] = 1.0;
        }
        let mat: Vec<f32> = (0..rows * dim).map(|_| next_f32(&mut rng)).collect();
        let got = cosine_top_k_with_options(
            &q,
            &mat,
            k,
            CosineTopKOptions::default().with_simd_enabled(true),
        )
        .unwrap();
        let mut brute: Vec<CosineMatch> = (0..rows)
            .map(|i| {
                let s = dot_f32_safe(&q, &mat[i * dim..(i + 1) * dim]);
                CosineMatch { index: i, score: if s == 0.0 { 0.0 } else { s } }
            })
            .collect();
        brute.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
        brute.truncate(k);
        prop_assert_eq!(got.len(), brute.len());
        for (g, b) in got.iter().zip(brute.iter()) {
            prop_assert_eq!(g.index, b.index);
            prop_assert_eq!(g.score.to_bits(), b.score.to_bits());
        }
    }
}
