//! M23 Wave 1 `ImgContext` facade tests for SIMD/MT JPEG, lossy WebP VP8, and SIMD PNG encode.

#![cfg(not(target_arch = "wasm32"))]

#[cfg(any(feature = "jpeg_encode", feature = "webp", feature = "png"))]
fn sample_image(w: u32, h: u32, fmt: libimg::PixelFormat) -> libimg::DecodedImage {
    let spec = libimg::ImageSpec::new(w, h, fmt).unwrap();
    let mut data = vec![0u8; spec.buffer_bytes().unwrap()];
    let bpp = fmt.bytes_per_pixel().unwrap();
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..bpp {
                data[(y * w as usize + x) * bpp + c] = ((x * 11 + y * 7 + c * 53) & 0xFF) as u8;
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
fn context_encode_jpeg_simd_and_executor_parity() {
    use libimg::{
        CodecFormat, ImgContext, JpegEncodeOptions, JpegSubsampling, PixelFormat, ResourceBudget,
        SequentialExecutor,
    };

    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget).unwrap().with_simd_enabled(true);
    let img = sample_image(257, 131, PixelFormat::RGB8);

    let b_safe = ctx_safe.encode_bytes(&img, CodecFormat::Jpeg).unwrap();
    let b_simd = ctx_simd.encode_bytes(&img, CodecFormat::Jpeg).unwrap();
    assert_eq!(b_safe, b_simd);

    for sub in [JpegSubsampling::S420, JpegSubsampling::S444] {
        let opts = JpegEncodeOptions {
            quality: 85,
            subsampling: sub,
        };
        let seq_safe = ctx_safe
            .encode_jpeg_with(&img, opts, &SequentialExecutor)
            .unwrap();
        let seq_simd = ctx_simd
            .encode_jpeg_with(&img, opts, &SequentialExecutor)
            .unwrap();
        assert_eq!(seq_safe, seq_simd);
        if sub == JpegSubsampling::S420 {
            assert_eq!(seq_safe, b_safe);
        }
        #[cfg(feature = "parallel")]
        {
            let ray = libimg::RayonExecutor::new(4).unwrap();
            let mt_simd = ctx_simd.encode_jpeg_with(&img, opts, &ray).unwrap();
            assert_eq!(seq_safe, mt_simd);
        }
    }
}

#[cfg(feature = "png")]
#[test]
fn context_encode_png_simd_parity() {
    use libimg::{CodecFormat, ImgContext, PixelFormat, ResourceBudget};

    let budget = ResourceBudget {
        max_decompressed_ratio: 4096,
        ..ResourceBudget::default()
    };
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget).unwrap().with_simd_enabled(true);
    for fmt in [PixelFormat::RGB8, PixelFormat::RGBA8, PixelFormat::RGBA16] {
        let img = sample_image(257, 131, fmt);
        let b_safe = ctx_safe.encode_bytes(&img, CodecFormat::Png).unwrap();
        let b_simd = ctx_simd.encode_bytes(&img, CodecFormat::Png).unwrap();
        assert_eq!(b_safe, b_simd);
        let dec = ctx_simd.decode_bytes_as(&b_simd, CodecFormat::Png).unwrap();
        assert_eq!(dec.data, img.data);
    }
}

#[cfg(feature = "webp")]
#[test]
fn context_encode_webp_lossy_simd_parity() {
    use libimg::{CodecFormat, ImgContext, PixelFormat, ResourceBudget, WebpLossyOptions};

    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget).unwrap().with_simd_enabled(true);
    for fmt in [PixelFormat::RGB8, PixelFormat::RGBA8] {
        let img = sample_image(65, 49, fmt);
        let opts = WebpLossyOptions { quality: 75 };
        let b_safe = ctx_safe.encode_webp_lossy(&img, opts).unwrap();
        let b_simd = ctx_simd.encode_webp_lossy(&img, opts).unwrap();
        assert_eq!(b_safe, b_simd);
        let dec = ctx_simd
            .decode_bytes_as(&b_simd, CodecFormat::Webp)
            .unwrap();
        assert_eq!(dec.dimensions(), (65, 49));
        if fmt == PixelFormat::RGBA8 {
            for (a, b) in img
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dec.data.as_chunks::<4>().0)
            {
                assert_eq!(a[3], b[3]);
            }
        }
    }
}
