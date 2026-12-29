//! M24 Wave 1 `ImgContext` facade tests for progressive `SOF2` JPEG and fast PNG encode.

#![cfg(not(target_arch = "wasm32"))]

#[cfg(any(feature = "jpeg_encode", feature = "png"))]
fn sample_image(w: u32, h: u32, fmt: libimg::PixelFormat) -> libimg::DecodedImage {
    let spec = libimg::ImageSpec::new(w, h, fmt).unwrap();
    let mut data = vec![0u8; spec.buffer_bytes().unwrap()];
    let bpp = fmt.bytes_per_pixel().unwrap();
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..bpp {
                data[(y * w as usize + x) * bpp + c] = ((x * 9 + y * 13 + c * 47) & 0xFF) as u8;
            }
        }
    }
    libimg::DecodedImage {
        spec,
        capabilities: libimg::DecodeCapabilities::default(),
        data,
        gain_map: None,
    }
}

#[cfg(feature = "jpeg_encode")]
#[test]
fn context_encode_jpeg_progressive_parity_and_budget() {
    use libimg::{
        BudgetKind, CodecFormat, ImgContext, ImgError, JpegEncodeOptions, JpegProgressiveOptions,
        JpegSubsampling, PixelFormat, ResourceBudget, SequentialExecutor,
        encode_jpeg_progressive_with_budget,
    };

    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);

    for (fmt, sub) in [
        (PixelFormat::GRAY8, JpegSubsampling::S420),
        (PixelFormat::RGB8, JpegSubsampling::S420),
        (PixelFormat::RGB8, JpegSubsampling::S444),
        (PixelFormat::RGBA8, JpegSubsampling::S420),
    ] {
        let img = sample_image(65, 49, fmt);
        let base = JpegEncodeOptions {
            quality: 85,
            subsampling: sub,
        };
        let mut popts = base.progressive();
        assert_eq!(popts, JpegProgressiveOptions::from(base));
        let p_safe = ctx_safe.encode_jpeg_progressive(&img, popts).unwrap();
        let p_simd = ctx_simd.encode_jpeg_progressive(&img, popts).unwrap();
        let p_direct =
            encode_jpeg_progressive_with_budget(&img.spec, &img.data, popts, None, &budget)
                .unwrap();
        assert_eq!(p_safe, p_simd);
        assert_eq!(p_safe, p_direct);

        popts.restart_interval = 5;
        let p_rst = ctx_simd.encode_jpeg_progressive(&img, popts).unwrap();

        let sof0 = ctx_simd
            .encode_jpeg_with(&img, base, &SequentialExecutor)
            .unwrap();
        let dec_0 = ctx_simd.decode_bytes_as(&sof0, CodecFormat::Jpeg).unwrap();
        let dec_p = ctx_simd
            .decode_bytes_as(&p_simd, CodecFormat::Jpeg)
            .unwrap();
        let dec_r = ctx_simd.decode_bytes_as(&p_rst, CodecFormat::Jpeg).unwrap();
        assert_eq!(dec_p.data, dec_0.data);
        assert_eq!(dec_r.data, dec_0.data);
    }

    let tight = ResourceBudget {
        max_scans: 4,
        ..ResourceBudget::default()
    };
    let ctx_tight = ImgContext::new(tight).unwrap();
    let img = sample_image(17, 19, PixelFormat::RGB8);
    assert!(matches!(
        ctx_tight.encode_jpeg_progressive(&img, JpegProgressiveOptions::default()),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Scans,
            ..
        })
    ));
}

#[cfg(feature = "png")]
#[test]
fn context_encode_png_flat_ui_and_odd_roundtrip() {
    use libimg::{CodecFormat, ImgContext, PixelFormat, ResourceBudget};

    let budget = ResourceBudget {
        max_decompressed_ratio: 16_384,
        ..ResourceBudget::default()
    };
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget).unwrap().with_simd_enabled(true);

    let mut flat = sample_image(128, 128, PixelFormat::RGBA8);
    for (y, row) in flat
        .data
        .as_chunks_mut::<{ 128 * 4 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let px = if y < 64 {
            [0, 0, 0, 0]
        } else {
            [30, 120, 220, 255]
        };
        for chunk in row.as_chunks_mut::<4>().0 {
            *chunk = px;
        }
    }
    let s = ctx_safe.encode_bytes(&flat, CodecFormat::Png).unwrap();
    let f = ctx_simd.encode_bytes(&flat, CodecFormat::Png).unwrap();
    assert_eq!(s, f);
    assert_eq!(
        ctx_simd.decode_bytes_as(&f, CodecFormat::Png).unwrap().data,
        flat.data
    );
}
