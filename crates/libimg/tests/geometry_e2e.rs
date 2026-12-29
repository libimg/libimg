#![cfg(not(target_arch = "wasm32"))]

use libimg::{
    BorderMode, BudgetKind, CropRect, CropSpec, DecodeCapabilities, DecodedImage,
    GeometryTransform, Homography, ImageSpec, ImgContext, ImgError, Keystone, PixelFormat,
    RadialDistortion, ResampleFilter, ResourceBudget,
};

#[test]
fn img_context_geometry_and_crop_preserve_formats_budgets_and_simd_parity() {
    let (w, h) = (96u32, 64u32);
    let src_f32: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            let x = (i % w) as f32 / (w - 1) as f32;
            let y = (i / w) as f32 / (h - 1) as f32;
            [x, y, 0.5 * (x + y), 1.0]
        })
        .collect();

    let ctx_safe = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(false);
    let ctx_simd = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);

    let tf = GeometryTransform {
        distortion: RadialDistortion {
            k1: 0.12,
            k2: -0.02,
            center: [0.5, 0.5],
        },
        keystone: Keystone {
            vertical_deg: 10.0,
            horizontal_deg: -5.0,
            focal: 1.0,
        },
        rotate_deg: 4.5,
        scale: 1.05,
        auto_crop: true,
        crop: Some(CropSpec::aspect(4, 5)),
        filter: ResampleFilter::Lanczos3,
        border: BorderMode::Zero,
        ..GeometryTransform::default()
    };

    let planned = ctx_safe.plan_geometry(w, h, &tf).unwrap();
    let raw_out = ctx_safe
        .apply_geometry_rgba_f32(w, h, &src_f32, &tf)
        .unwrap();
    assert_eq!((raw_out.width, raw_out.height), planned.output_dims());
    assert!(raw_out.pixels.iter().all(|p| p[3] == 1.0));

    for fmt in [
        PixelFormat::RGBA8,
        PixelFormat::RGB8,
        PixelFormat::RGBA16,
        PixelFormat::RGBA_F32,
        PixelFormat::GRAY8,
    ] {
        let mut spec = ImageSpec::new(w, h, fmt).unwrap();
        spec.has_gain_map = true;
        let img =
            DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &src_f32).unwrap();

        let (out_safe, plan_s) = ctx_safe.apply_geometry(&img, &tf).unwrap();
        let (out_simd, plan_v) = ctx_simd.apply_geometry(&img, &tf).unwrap();
        assert_eq!(plan_s, planned);
        assert_eq!(plan_v, planned);
        assert_eq!(out_safe.pixel_format(), fmt);
        assert_eq!(out_safe.dimensions(), planned.output_dims());
        assert!(!out_safe.spec.has_gain_map);
        assert_eq!(
            out_safe.data, out_simd.data,
            "safe vs simd mismatch for {fmt:?}"
        );

        if fmt == PixelFormat::RGBA8 {
            for px in out_safe.data.as_chunks::<4>().0 {
                assert_eq!(px[3], 255, "auto_crop RGBA8 must stay fully opaque");
            }
        }
    }

    // Identity-warp `apply_crop` uses direct byte-copy fast path under a budget
    // large enough for `image.spec` (RGBA8) and output bytes, but far smaller
    // than an `RGBA_F32` conversion buffer.
    let spec8 = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    let img8 = DecodedImage::from_rgba_f32(spec8, DecodeCapabilities::default(), &src_f32).unwrap();
    let tight_crop_budget = ResourceBudget {
        max_live_bytes: u64::from(w * h) * 4,
        max_total_bytes: u64::from(w * h) * 4,
        ..ResourceBudget::default()
    };
    let ctx_crop = ImgContext::new(tight_crop_budget).unwrap();
    let (cropped, rect) = ctx_crop.apply_crop(&img8, &CropSpec::aspect(1, 1)).unwrap();
    assert_eq!(rect, CropRect::new(16, 0, 64, 64));
    assert_eq!(cropped.dimensions(), (64, 64));
    for y in 0..64usize {
        let src_off = (y * (w as usize) + 16) * 4;
        let dst_off = y * 64 * 4;
        assert_eq!(
            &cropped.data[dst_off..dst_off + 64 * 4],
            &img8.data[src_off..src_off + 64 * 4]
        );
    }

    // Exact peak-live-bytes enforcement on `ImgContext::apply_geometry` (RGBA8).
    let src_f32_bytes = u64::from(w * h) * 16;
    let dst_f32_bytes = planned.output_bytes();
    let out_buf_bytes = u64::from(planned.output_dims().0 * planned.output_dims().1) * 4;
    let peak = (src_f32_bytes + dst_f32_bytes).max(dst_f32_bytes + out_buf_bytes);
    let ctx_ok = ImgContext::new(ResourceBudget {
        max_live_bytes: peak,
        max_total_bytes: peak,
        ..ResourceBudget::default()
    })
    .unwrap();
    let ctx_short = ImgContext::new(ResourceBudget {
        max_live_bytes: peak - 1,
        max_total_bytes: peak - 1,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(ctx_ok.apply_geometry(&img8, &tf).is_ok());
    assert!(matches!(
        ctx_short.apply_geometry(&img8, &tf),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // Malformed homography fails closed before budget check.
    let bad = GeometryTransform {
        homography: Some(Homography {
            matrix: [[0.0; 3]; 3],
        }),
        ..GeometryTransform::default()
    };
    let ctx_tiny = ImgContext::new(ResourceBudget {
        max_live_bytes: 1,
        max_total_bytes: 1,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(matches!(
        ctx_tiny.apply_geometry(&img8, &bad),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Non-byte-copy identity crop fallback (12-bit `U16` `Gray`, where
    // `try_crop_image_bytes` returns `None`) preserves format/pixels, clears
    // `has_gain_map`, and enforces `src_f32 + out_buf` peak live bytes.
    let fmt_g12 = PixelFormat {
        bit_depth: libimg::BitDepth::new(12).unwrap(),
        ..PixelFormat::GRAY16
    };
    let mut spec_g12 = ImageSpec::new(16, 12, fmt_g12).unwrap();
    spec_g12.has_gain_map = true;
    let small: Vec<[f32; 4]> = (0..16 * 12)
        .map(|i| [(i % 16) as f32 / 16.0, 0.25, 0.5, 1.0])
        .collect();
    let img_g12 =
        DecodedImage::from_rgba_f32(spec_g12, DecodeCapabilities::default(), &small).unwrap();
    let crop_norm = CropSpec::Normalized {
        x: 0.25,
        y: 0.0,
        width: 0.5,
        height: 0.5,
    };
    let g12_peak = 16 * 12 * 16u64 + 8 * 6 * 2u64;
    let ctx_g12_short = ImgContext::new(ResourceBudget {
        max_live_bytes: g12_peak - 1,
        max_total_bytes: g12_peak - 1,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(matches!(
        ctx_g12_short.apply_crop(&img_g12, &crop_norm),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let ctx_g12_ok = ImgContext::new(ResourceBudget {
        max_live_bytes: g12_peak,
        max_total_bytes: g12_peak,
        ..ResourceBudget::default()
    })
    .unwrap();
    let (c_g12, r_g12) = ctx_g12_ok.apply_crop(&img_g12, &crop_norm).unwrap();
    assert_eq!(r_g12, CropRect::new(4, 0, 8, 6));
    assert_eq!(c_g12.pixel_format(), fmt_g12);
    assert!(!c_g12.spec.has_gain_map);
    assert_eq!(&c_g12.data[0..2], &img_g12.data[8..10]);
}
