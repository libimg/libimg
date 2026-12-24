use libimg_ops::{BorderMode, SpatialOp, gaussian_kernel_1d};
use libimg_testkit::generators::{
    ODD_DIMS, checkerboard_rgba_f32, constant_rgba_f32, impulse_rgba_f32, linear_plane_rgba_f32,
    random_rgba_f32, random_rgba_u8, rgba_u8_to_f32,
};
use libimg_testkit::oracles::{
    assert_all_finite, assert_rgba_f32_close, assert_rgba_f32_exact, imageops_blur_u8,
    imageops_crop, imageops_filter3x3_u8, imageops_flip_h, imageops_flip_v,
    imageops_resize_triangle_u8, imageops_rotate90, imageops_rotate180, imageops_rotate270,
};

#[test]
fn spatial_ops_constant_preservation_across_odd_dims() {
    let px = [0.35, 0.55, 0.75, 0.9];
    let avg_kernel = [
        [1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0],
        [1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0],
        [1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0],
    ];

    for (w, h) in ODD_DIMS {
        let src = constant_rgba_f32(w, h, px);
        for border in [BorderMode::Clamp, BorderMode::Reflect] {
            let (_, _, box_out) = SpatialOp::BoxBlur { radius: 2, border }
                .apply_rgba_f32(w, h, &src)
                .unwrap();
            assert_rgba_f32_close(&box_out, &src, 1e-5, 1e-6, &format!("box_const_{w}x{h}"));

            let (_, _, gauss_out) = SpatialOp::SeparableGaussian { sigma: 1.5, border }
                .apply_rgba_f32(w, h, &src)
                .unwrap();
            assert_rgba_f32_close(
                &gauss_out,
                &src,
                1e-5,
                1e-6,
                &format!("gauss_const_{w}x{h}"),
            );

            let (_, _, conv_out) = SpatialOp::Convolve3x3 {
                kernel: avg_kernel,
                border,
            }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
            assert_rgba_f32_close(&conv_out, &src, 1e-5, 1e-6, &format!("conv_const_{w}x{h}"));

            let (_, _, sobel_out) = SpatialOp::Sobel { border }
                .apply_rgba_f32(w, h, &src)
                .unwrap();
            let expected_sobel = constant_rgba_f32(w, h, [0.0, 0.0, 0.0, px[3]]);
            assert_rgba_f32_close(
                &sobel_out,
                &expected_sobel,
                1e-5,
                1e-6,
                &format!("sobel_const_{w}x{h}"),
            );
        }

        let (dw, dh) = ((w + 3).min(131), (h + 5).min(131));
        let (ow, oh, resized) = SpatialOp::BilinearResize {
            dst_width: dw,
            dst_height: dh,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(w, h, &src)
        .unwrap();
        assert_eq!((ow, oh), (dw, dh));
        let expected_resize = constant_rgba_f32(dw, dh, px);
        assert_rgba_f32_close(
            &resized,
            &expected_resize,
            1e-5,
            1e-6,
            &format!("resize_const_{w}x{h}_to_{dw}x{dh}"),
        );
    }
}

#[test]
fn spatial_ops_analytical_impulse_sobel_laplacian_and_bilinear_linear_invariance() {
    // 1) BoxBlur radius 1 impulse response: center 3x3 equals 1/9, outside equals 0.
    let impulse = impulse_rgba_f32(9, 9, 4, 4, [1.0; 4], [0.0; 4]);
    let (_, _, box_imp) = SpatialOp::BoxBlur {
        radius: 1,
        border: BorderMode::Zero,
    }
    .apply_rgba_f32(9, 9, &impulse)
    .unwrap();
    for y in 0..9usize {
        for x in 0..9usize {
            let expected = if (3..=5).contains(&x) && (3..=5).contains(&y) {
                1.0 / 9.0
            } else {
                0.0
            };
            assert!(
                (box_imp[y * 9 + x][0] - expected).abs() < 1e-6,
                "impulse mismatch at ({x},{y}): {}",
                box_imp[y * 9 + x][0]
            );
        }
    }

    // 2) Gaussian 1D kernel symmetry & unit sum.
    let gk = gaussian_kernel_1d(2.0);
    assert_eq!(gk.len() % 2, 1);
    let gsum: f32 = gk.iter().sum();
    assert!((gsum - 1.0).abs() < 1e-6);
    for i in 0..gk.len() / 2 {
        assert!((gk[i] - gk[gk.len() - 1 - i]).abs() < 1e-6);
    }

    // 3) Analytical Sobel response on exact linear plane: Gx = 8*ax, Gy = 8*ay in interior.
    let (w, h) = (24, 18);
    let (ax, ay) = (0.02f32, 0.015f32);
    let plane = linear_plane_rgba_f32(w, h, ax, ay, 0.1, 0.8);
    let (_, _, sobel) = SpatialOp::Sobel {
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(w, h, &plane)
    .unwrap();
    let expected_r = 8.0 * ax.hypot(ay);
    let expected_g = 4.0 * ax.hypot(ay);
    let expected_b = 2.0 * ax.hypot(ay);
    for y in 1..(h as usize) - 1 {
        for x in 1..(w as usize) - 1 {
            let px = sobel[y * (w as usize) + x];
            assert!((px[0] - expected_r).abs() < 1e-5, "sobel R at ({x},{y})");
            assert!((px[1] - expected_g).abs() < 1e-5, "sobel G at ({x},{y})");
            assert!((px[2] - expected_b).abs() < 1e-5, "sobel B at ({x},{y})");
            assert_eq!(px[3], 0.8);
        }
    }

    // 4) Analytical Laplacian [[0,1,0],[1,-4,1],[0,1,0]]: zero on linear plane, 4*c on c*(x^2+y^2).
    let laplacian = [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]];
    let (_, _, lap_lin) = SpatialOp::Convolve3x3 {
        kernel: laplacian,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(w, h, &plane)
    .unwrap();
    for y in 1..(h as usize) - 1 {
        for x in 1..(w as usize) - 1 {
            let px = lap_lin[y * (w as usize) + x];
            assert!(px[0].abs() < 1e-5, "laplacian linear non-zero: {:?}", px);
            assert!(px[1].abs() < 1e-5);
            assert!(px[2].abs() < 1e-5);
        }
    }

    let c_quad = 0.01f32;
    let mut quad = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h {
        for x in 0..w {
            let v = c_quad * ((x * x + y * y) as f32);
            quad.push([v, v, v, 1.0]);
        }
    }
    let (_, _, lap_quad) = SpatialOp::Convolve3x3 {
        kernel: laplacian,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(w, h, &quad)
    .unwrap();
    for y in 1..(h as usize) - 1 {
        for x in 1..(w as usize) - 1 {
            assert!(
                (lap_quad[y * (w as usize) + x][0] - 4.0 * c_quad).abs() < 1e-4,
                "laplacian quadratic mismatch at ({x},{y})"
            );
        }
    }

    // 5) BilinearResize center-aligned linear invariance:
    // Sampling v(x, y) = ax*x + ay*y + bias at sx = (dx+0.5)*sw/dw - 0.5 reproduces v(sx, sy)
    // everywhere sx in [0, sw-1] and sy in [0, sh-1].
    let (sw, sh) = (16, 12);
    let (dw, dh) = (32, 24);
    let lin_src = linear_plane_rgba_f32(sw, sh, ax, ay, 0.1, 0.65);
    let (_, _, lin_up) = SpatialOp::BilinearResize {
        dst_width: dw,
        dst_height: dh,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(sw, sh, &lin_src)
    .unwrap();
    for dy in 1..(dh as usize) - 1 {
        let sy = ((dy as f32) + 0.5) * (sh as f32) / (dh as f32) - 0.5;
        for dx in 1..(dw as usize) - 1 {
            let sx = ((dx as f32) + 0.5) * (sw as f32) / (dw as f32) - 0.5;
            let expected_r = ax * sx + ay * sy + 0.1;
            let actual = lin_up[dy * (dw as usize) + dx];
            assert!(
                (actual[0] - expected_r).abs() < 1e-5,
                "bilinear linear invariance failed at ({dx},{dy}): {} vs {expected_r}",
                actual[0]
            );
            assert!((actual[3] - 0.65).abs() < 1e-6);
        }
    }
}

#[test]
fn spatial_ops_geometric_identities_and_differential_against_imageops() {
    for (w, h) in ODD_DIMS {
        let src = random_rgba_f32(w, h, u64::from(w) * 313 + u64::from(h));

        // Flip differential vs image::imageops + involution.
        let (_, _, fh) = SpatialOp::flip_h().apply_rgba_f32(w, h, &src).unwrap();
        assert_rgba_f32_exact(
            &fh,
            &imageops_flip_h(w, h, &src),
            &format!("flip_h_{w}x{h}"),
        );
        let (_, _, fh2) = SpatialOp::flip_h().apply_rgba_f32(w, h, &fh).unwrap();
        assert_rgba_f32_exact(&fh2, &src, &format!("flip_h_involution_{w}x{h}"));

        let (_, _, fv) = SpatialOp::flip_v().apply_rgba_f32(w, h, &src).unwrap();
        assert_rgba_f32_exact(
            &fv,
            &imageops_flip_v(w, h, &src),
            &format!("flip_v_{w}x{h}"),
        );

        let (_, _, fhv) = SpatialOp::Flip {
            horizontal: true,
            vertical: true,
        }
        .apply_rgba_f32(w, h, &src)
        .unwrap();
        assert_rgba_f32_exact(
            &fhv,
            &imageops_rotate180(w, h, &src),
            &format!("flip_hv_eq_rot180_{w}x{h}"),
        );

        // Rotate90 differential vs image::imageops + 4-turn identity.
        let (rw1, rh1, r1) = SpatialOp::Rotate90 { quarter_turns: 1 }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        assert_eq!((rw1, rh1), (h, w));
        assert_rgba_f32_exact(
            &r1,
            &imageops_rotate90(w, h, &src),
            &format!("rot90_{w}x{h}"),
        );

        let (_, _, r2) = SpatialOp::Rotate90 { quarter_turns: 2 }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        assert_rgba_f32_exact(
            &r2,
            &imageops_rotate180(w, h, &src),
            &format!("rot180_{w}x{h}"),
        );

        let (rw3, rh3, r3) = SpatialOp::Rotate90 { quarter_turns: 3 }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        assert_eq!((rw3, rh3), (h, w));
        assert_rgba_f32_exact(
            &r3,
            &imageops_rotate270(w, h, &src),
            &format!("rot270_{w}x{h}"),
        );

        let (_, _, r4) = SpatialOp::Rotate90 { quarter_turns: 4 }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        assert_rgba_f32_exact(&r4, &src, &format!("rot360_{w}x{h}"));

        // Crop differential vs image::imageops.
        let cx = w / 3;
        let cy = h / 3;
        let cw = (w - cx).max(1);
        let ch = (h - cy).max(1);
        let (ocw, och, cropped) = SpatialOp::Crop {
            x: cx,
            y: cy,
            width: cw,
            height: ch,
        }
        .apply_rgba_f32(w, h, &src)
        .unwrap();
        assert_eq!((ocw, och), (cw, ch));
        assert_rgba_f32_exact(
            &cropped,
            &imageops_crop(w, h, &src, cx, cy, cw, ch),
            &format!("crop_{w}x{h}"),
        );
    }

    // Convolve3x3 differential against image::imageops::filter3x3 on quantized U8 interior pixels.
    // `image 0.25::imageops::filter3x3` loops only over `(1..cw-1, 1..ch-1)` and leaves the 1-px
    // border zero-initialized, so we compare the exact interior slice; tolerance <= 1 U8 LSB
    // (1/255 + 1e-5) accounts for U8 rounding in filter3x3.
    let (cw, ch) = (37, 29);
    let q_src = rgba_u8_to_f32(&random_rgba_u8(cw, ch, 0xF117_3333));
    let blur_3x3 = [
        [0.0625, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    let (_, _, our_conv) = SpatialOp::Convolve3x3 {
        kernel: blur_3x3,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(cw, ch, &q_src)
    .unwrap();
    let flat_kernel = [
        0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625,
    ];
    let ref_conv = imageops_filter3x3_u8(cw, ch, &q_src, &flat_kernel);
    let interior = |buf: &[[f32; 4]]| -> Vec<[f32; 4]> {
        let mut v = Vec::with_capacity(((cw - 2) * (ch - 2)) as usize);
        for y in 1..ch as usize - 1 {
            for x in 1..cw as usize - 1 {
                v.push(buf[y * (cw as usize) + x]);
            }
        }
        v
    };
    assert_rgba_f32_close(
        &interior(&our_conv),
        &interior(&ref_conv),
        1.0 / 255.0 + 1e-5,
        1.0 / 255.0,
        "convolve3x3_interior_vs_imageops_filter3x3",
    );

    // BilinearResize upsampling differential vs image::imageops::resize(..., FilterType::Triangle).
    // Both use half-pixel center coordinates `((dx + 0.5) * sw / dw) - 0.5` with radius 1.0 when
    // upsampling (`dst >= src`); U8 intermediate quantization accounts for <= 2/255 max_abs.
    // (Note: when downsampling, imageops::Triangle widens its tent support to `sw/dw` whereas
    // libimg-ops::BilinearResize is pure 2x2 bilinear, so upsampling is the exact differential regime.)
    let (rw, rh) = (13, 11);
    let r_src = rgba_u8_to_f32(&random_rgba_u8(rw, rh, 0xB111_EA22));
    let (dw, dh) = (37, 29);
    let (_, _, our_up) = SpatialOp::BilinearResize {
        dst_width: dw,
        dst_height: dh,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(rw, rh, &r_src)
    .unwrap();
    let ref_up = imageops_resize_triangle_u8(rw, rh, &r_src, dw, dh);
    assert_rgba_f32_close(
        &our_up,
        &ref_up,
        2.0 / 255.0 + 1e-5,
        1.0 / 255.0,
        "bilinear_upsample_vs_imageops_triangle",
    );

    // SeparableGaussian differential vs image::imageops::blur on smooth checkerboard/noise.
    // Tolerance: <= 3/255 max_abs (U8 quantization + minor tail truncation difference).
    let (_, _, our_gauss) = SpatialOp::SeparableGaussian {
        sigma: 1.5,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(cw, ch, &q_src)
    .unwrap();
    let ref_gauss = imageops_blur_u8(cw, ch, &q_src, 1.5);
    assert_rgba_f32_close(
        &our_gauss,
        &ref_gauss,
        3.0 / 255.0 + 1e-5,
        1.0 / 255.0,
        "gaussian_vs_imageops_blur",
    );
}

#[test]
fn spatial_ops_border_modes_subnormal_and_error_paths() {
    let checker = checkerboard_rgba_f32(5, 3, 1, [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
        let (_, _, b) = SpatialOp::BoxBlur { radius: 2, border }
            .apply_rgba_f32(5, 3, &checker)
            .unwrap();
        assert_all_finite(&b, "box_blur_border");
        let (_, _, g) = SpatialOp::SeparableGaussian { sigma: 1.0, border }
            .apply_rgba_f32(5, 3, &checker)
            .unwrap();
        assert_all_finite(&g, "gauss_border");
    }

    // Zero border on 1x1 BoxBlur(radius=1) scales corner/single pixel by 1/9.
    let single = vec![[0.9, 0.9, 0.9, 0.9]];
    let (_, _, z1) = SpatialOp::BoxBlur {
        radius: 1,
        border: BorderMode::Zero,
    }
    .apply_rgba_f32(1, 1, &single)
    .unwrap();
    assert!((z1[0][0] - 0.1).abs() < 1e-6);

    // SeparableGaussian sigma=0.0 and f32::MIN_POSITIVE preserve input exactly without NaN.
    for sigma in [0.0f32, f32::MIN_POSITIVE] {
        let (_, _, out) = SpatialOp::SeparableGaussian {
            sigma,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(5, 3, &checker)
        .unwrap();
        assert_rgba_f32_exact(&out, &checker, "gauss_tiny_sigma");
    }

    // Error paths: 0x0 image, invalid crop, invalid sigma/radius/kernel.
    assert!(
        SpatialOp::Flip {
            horizontal: true,
            vertical: false
        }
        .apply_rgba_f32(0, 0, &[])
        .is_err()
    );
    assert!(
        SpatialOp::Crop {
            x: 2,
            y: 0,
            width: 4,
            height: 2
        }
        .apply_rgba_f32(5, 3, &checker)
        .is_err()
    );
    assert!(
        SpatialOp::SeparableGaussian {
            sigma: f32::NAN,
            border: BorderMode::Clamp
        }
        .validate()
        .is_err()
    );
    assert!(
        SpatialOp::BoxBlur {
            radius: 513,
            border: BorderMode::Clamp
        }
        .validate()
        .is_err()
    );
    assert!(
        SpatialOp::Convolve3x3 {
            kernel: [[f32::INFINITY; 3]; 3],
            border: BorderMode::Clamp
        }
        .validate()
        .is_err()
    );
}
