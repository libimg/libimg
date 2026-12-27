#![cfg(all(feature = "png", feature = "pnm", feature = "qoi", feature = "tiff"))]

use std::io::Cursor;

use libimg::codec::stream::{SharedBuffer, rgba_f32_to_row_bytes, row_bytes_to_rgba_f32};
use libimg::ir::mask_filters::{self, StencilMode};
use libimg::{
    AlphaPrecision, BitDepth, BorderMode, BudgetKind, ChannelLayout, CodecFormat,
    DecodeCapabilities, DecodedImage, ImageSpec, ImageViewF32, ImageViewF32Mut, ImgContext,
    ImgError, Mask, Op, OpChain, PixelFormat, ResourceBudget, SampleType, SequentialExecutor,
    SpatialOp, StreamPipeline, StreamSink, StreamSpatial, execute_stream_to_format,
};

struct PixelCollectorSink {
    spec: Option<ImageSpec>,
    data: Vec<u8>,
}

impl PixelCollectorSink {
    fn new() -> Self {
        Self {
            spec: None,
            data: Vec::new(),
        }
    }
}

impl StreamSink for PixelCollectorSink {
    fn begin(
        &mut self,
        output_spec: &ImageSpec,
        _budget: &ResourceBudget,
    ) -> libimg::ImgResult<()> {
        self.spec = Some(output_spec.clone());
        self.data.clear();
        Ok(())
    }

    fn write_row(&mut self, _y: u32, row: &[u8]) -> libimg::ImgResult<()> {
        self.data.extend_from_slice(row);
        Ok(())
    }

    fn finish(&mut self) -> libimg::ImgResult<()> {
        Ok(())
    }
}

fn make_test_image(w: u32, h: u32, format: PixelFormat) -> DecodedImage {
    let spec = ImageSpec::new(w, h, format).unwrap();
    let row_bytes = spec.row_bytes().unwrap();
    let mut data = vec![0u8; row_bytes * (h as usize)];
    let mut rgba_row = vec![[0.0f32; 4]; w as usize];
    for y in 0..h {
        for x in 0..w {
            if w >= 160 {
                // High-entropy deterministic pixel hash so PNG/QOI payloads genuinely exceed 64 KiB.
                let mut z = ((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                rgba_row[x as usize] = [
                    ((z & 0xFF) as f32) / 255.0,
                    (((z >> 8) & 0xFF) as f32) / 255.0,
                    (((z >> 16) & 0xFF) as f32) / 255.0,
                    (((z >> 24) & 0xFF) as f32) / 255.0,
                ];
            } else {
                let fx = (x as f32) / (w.max(1) as f32);
                let fy = (y as f32) / (h.max(1) as f32);
                let fa = (((x * 13 + y * 7) % 251) as f32) / 250.0;
                rgba_row[x as usize] = [
                    (fx * 0.8 + 0.1).clamp(0.0, 1.0),
                    (fy * 0.8 + 0.1).clamp(0.0, 1.0),
                    ((fx * 0.5 + fy * 0.5) * 0.9).clamp(0.0, 1.0),
                    fa.clamp(0.0, 1.0),
                ];
            }
        }
        let dst = &mut data[(y as usize) * row_bytes..(y as usize + 1) * row_bytes];
        rgba_f32_to_row_bytes(&spec, &rgba_row, dst).unwrap();
    }
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn sample_opchain() -> OpChain {
    OpChain::new()
        .push(Op::Exposure { ev: 0.25 })
        .push(Op::WhiteBalance {
            scales: [1.04, 1.0, 0.96],
        })
        .push(Op::ColorMatrix3x3 {
            matrix: [[1.02, -0.01, 0.0], [0.0, 1.01, -0.01], [-0.01, 0.0, 1.03]],
        })
        .push(Op::Mul {
            value: [0.95, 0.96, 0.97, 1.0],
        })
}

fn full_buffer_opchain(decoded: &DecodedImage, chain: &OpChain) -> DecodedImage {
    let budget = ResourceBudget::default();
    let compiled = chain.compile_with_budget(&budget).unwrap();
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    let mask = Mask::new_full((w, h), AlphaPrecision::U8, &budget).unwrap();
    let mut rgba = decoded.to_rgba_f32().unwrap();
    let mut view = ImageViewF32Mut::new(w, h, &mut rgba).unwrap();
    let backend = libimg::CpuBackend::new();
    let exec = SequentialExecutor::new();
    backend
        .execute_opchain_f32(&mut view, &mask, &compiled, &exec)
        .unwrap();
    DecodedImage::from_rgba_f32(decoded.spec.clone(), decoded.capabilities, &rgba).unwrap()
}

#[test]
fn streaming_matches_full_buffer_across_formats_and_odd_sizes() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let chain = sample_opchain();

    let gray_alpha8 = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U8,
        BitDepth::B8,
        false,
    )
    .unwrap();
    let rgb16 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();

    let cases = [
        (CodecFormat::Png, PixelFormat::RGB8, 65, 65, 64),
        (CodecFormat::Png, PixelFormat::RGBA8, 17, 131, 17),
        (CodecFormat::Png, PixelFormat::GRAY8, 1, 1, 64),
        (CodecFormat::Png, gray_alpha8, 33, 7, 3),
        (CodecFormat::Png, rgb16, 19, 67, 8),
        (CodecFormat::Png, PixelFormat::RGBA16, 13, 29, 5),
        // > 64 KiB PNG crossing PrefixAndRest (head -> rest / !is_complete)
        (CodecFormat::Png, PixelFormat::RGB8, 167, 173, 64),
        (CodecFormat::Pnm, PixelFormat::RGB8, 31, 65, 16),
        (CodecFormat::Pnm, PixelFormat::RGBA8, 25, 19, 4),
        (CodecFormat::Pnm, PixelFormat::GRAY8, 23, 66, 7),
        (CodecFormat::Pnm, rgb16, 21, 33, 9),
        // > 64 KiB QOI crossing PrefixAndRest (head -> rest / !is_complete)
        (CodecFormat::Qoi, PixelFormat::RGB8, 173, 169, 32),
        (CodecFormat::Qoi, PixelFormat::RGB8, 29, 71, 11),
        (CodecFormat::Qoi, PixelFormat::RGBA8, 37, 65, 13),
    ];

    for (fmt, px_fmt, w, h, strip_rows) in cases {
        let src_img = make_test_image(w, h, px_fmt);
        let encoded_in = ctx.encode_bytes(&src_img, fmt).unwrap();
        if w >= 160 {
            assert!(
                encoded_in.len() > 64 * 1024,
                "expected > 64 KiB payload for {fmt:?} {w}x{h}, got {}",
                encoded_in.len()
            );
        }

        let ref_decoded = ctx.decode_bytes(&encoded_in).unwrap();
        let ref_processed = full_buffer_opchain(&ref_decoded, &chain);
        let ref_encoded = ctx.encode_bytes(&ref_processed, fmt).unwrap();
        let ref_roundtrip = ctx.decode_bytes(&ref_encoded).unwrap();

        let out_buf = SharedBuffer::default();
        let report = StreamPipeline::new(budget.clone())
            .unwrap()
            .with_strip_rows(strip_rows)
            .with_opchain(chain.clone())
            .execute_to_format(Cursor::new(&encoded_in), out_buf.clone(), fmt)
            .unwrap();
        assert_eq!(report.rows_processed, u64::from(h));
        assert_eq!(report.temp_disk_bytes, 0);

        let stream_bytes = out_buf.take();
        // PNM and QOI streaming encoders produce byte-identical containers; PNG StreamWriter uses
        // 64 KiB IDAT chunks vs write_image_data's single IDAT, so compare decoded pixels for PNG.
        if matches!(fmt, CodecFormat::Pnm | CodecFormat::Qoi) {
            assert_eq!(
                stream_bytes, ref_encoded,
                "encoded container mismatch for fmt={fmt:?} px={px_fmt:?} ({w}x{h})"
            );
        }
        let stream_roundtrip = ctx.decode_bytes(&stream_bytes).unwrap();
        assert_eq!(stream_roundtrip.spec.width, ref_roundtrip.spec.width);
        assert_eq!(stream_roundtrip.spec.height, ref_roundtrip.spec.height);
        assert_eq!(stream_roundtrip.spec.format, ref_roundtrip.spec.format);
        assert_eq!(
            stream_roundtrip.data, ref_roundtrip.data,
            "mismatch for fmt={fmt:?} px={px_fmt:?} ({w}x{h}, strip={strip_rows})"
        );
    }
}

#[test]
fn streaming_pnm_ascii_p4_and_non255_maxval_match_full_buffer() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let chain = sample_opchain();

    // P3 ASCII PPM with maxval = 100 (!= 255)
    let p3 =
        b"P3\n# comment\n3 2\n100\n 0 50 100  25 75 100  10 20 30\n 40 50 60  70 80 90  100 0 50\n";
    // P4 packed binary PBM (width = 11 -> 2 bytes/row)
    let p4 = b"P4\n11 3\n\xaa\x80\x55\x40\xf0\x20";
    // P5 maxval = 1000 (U16 big-endian)
    let mut p5_1000 = b"P5\n3 2\n1000\n".to_vec();
    for v in [0u16, 250, 500, 750, 999, 1000] {
        p5_1000.extend_from_slice(&v.to_be_bytes());
    }

    for raw in [p3.as_slice(), p4.as_slice(), p5_1000.as_slice()] {
        let ref_decoded = ctx.decode_bytes(raw).unwrap();
        let ref_processed = full_buffer_opchain(&ref_decoded, &chain);
        let mut collector = PixelCollectorSink::new();
        let report = StreamPipeline::new(budget.clone())
            .unwrap()
            .with_strip_rows(2)
            .with_opchain(chain.clone())
            .execute_reader(Cursor::new(raw), &mut collector)
            .unwrap();
        assert_eq!(report.output_spec.format, ref_processed.spec.format);
        assert_eq!(collector.data, ref_processed.data);
    }
}

#[test]
fn streaming_seekable_tiff_matches_full_buffer() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let chain = sample_opchain();

    // > 64 KiB multi-strip TIFF + U16 TIFF parity
    for (px_fmt, w, h) in [
        (PixelFormat::RGB8, 29, 67),
        (PixelFormat::RGBA8, 17, 15),
        (PixelFormat::GRAY8, 21, 9),
        (PixelFormat::RGBA16, 15, 19),
        (PixelFormat::RGB8, 161, 163),
    ] {
        let src_img = make_test_image(w, h, px_fmt);
        let encoded_tiff = ctx.encode_bytes(&src_img, CodecFormat::Tiff).unwrap();
        if w >= 160 {
            assert!(encoded_tiff.len() > 64 * 1024);
        }
        let ref_decoded = ctx.decode_bytes(&encoded_tiff).unwrap();
        let ref_processed = full_buffer_opchain(&ref_decoded, &chain);

        let mut collector = PixelCollectorSink::new();
        let report = StreamPipeline::new(budget.clone())
            .unwrap()
            .with_strip_rows(11)
            .with_opchain(chain.clone())
            .execute_seekable(Cursor::new(&encoded_tiff), &mut collector)
            .unwrap();
        assert_eq!(report.rows_processed, u64::from(h));
        assert_eq!(report.temp_disk_bytes, 0);
        assert_eq!(collector.data, ref_processed.data);
    }
}

#[test]
fn streaming_bilinear_upscale_and_alpha_drop_match_full_buffer() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let src_img = make_test_image(13, 11, PixelFormat::RGBA8);
    let encoded = ctx.encode_bytes(&src_img, CodecFormat::Png).unwrap();
    let pre = sample_opchain();
    let post = OpChain::new().push(Op::Gamma {
        gamma: [1.1, 1.1, 1.1, 1.0],
    });

    // Upscale 13x11 -> 37x29 (exercises y0 = -1 and y1 = sh with BorderMode::Reflect) + drop alpha to RGB8
    let op = SpatialOp::BilinearResize {
        dst_width: 37,
        dst_height: 29,
        border: BorderMode::Reflect,
    };
    let mut f_buf = src_img.to_rgba_f32().unwrap();
    let backend = libimg::CpuBackend::new();
    let exec = SequentialExecutor::new();
    let pre_c = pre.compile_with_budget(&budget).unwrap();
    let post_c = post.compile_with_budget(&budget).unwrap();
    let mask_in = Mask::new_full((13, 11), AlphaPrecision::U8, &budget).unwrap();
    {
        let mut v = ImageViewF32Mut::new(13, 11, &mut f_buf).unwrap();
        backend
            .execute_opchain_f32(&mut v, &mask_in, &pre_c, &exec)
            .unwrap();
    }
    let (_, _, mut out_f32) = op.apply_rgba_f32(13, 11, &f_buf).unwrap();
    let mask_out = Mask::new_full((37, 29), AlphaPrecision::U8, &budget).unwrap();
    {
        let mut v = ImageViewF32Mut::new(37, 29, &mut out_f32).unwrap();
        backend
            .execute_opchain_f32(&mut v, &mask_out, &post_c, &exec)
            .unwrap();
    }
    let ref_spec = ImageSpec::new(37, 29, PixelFormat::RGB8).unwrap();
    let ref_img = DecodedImage::from_rgba_f32(ref_spec, src_img.capabilities, &out_f32).unwrap();

    let mut collector = PixelCollectorSink::new();
    let report = StreamPipeline::new(budget)
        .unwrap()
        .with_pre_ops(pre)
        .with_spatial(StreamSpatial::Op(op))
        .with_post_ops(post)
        .with_output_format(PixelFormat::RGB8)
        .execute_reader(Cursor::new(&encoded), &mut collector)
        .unwrap();
    assert_eq!(report.output_spec.color.alpha, libimg::AlphaMode::Opaque);
    assert_eq!(collector.data, ref_img.data);
}

#[test]
fn streaming_spatial_halo_ops_match_full_buffer_across_borders() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let src_img = make_test_image(19, 23, PixelFormat::RGBA8);
    let encoded = ctx.encode_bytes(&src_img, CodecFormat::Png).unwrap();
    let pre = OpChain::new().push(Op::Exposure { ev: 0.15 });
    let post = OpChain::new().push(Op::Mul {
        value: [1.05, 1.05, 1.05, 1.0],
    });

    let borders = [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect];
    for border in borders {
        let mut spatials = vec![
            StreamSpatial::Op(SpatialOp::BoxBlur { radius: 2, border }),
            StreamSpatial::Op(SpatialOp::SeparableGaussian { sigma: 1.2, border }),
            StreamSpatial::Op(SpatialOp::Sobel { border }),
            StreamSpatial::Op(SpatialOp::Convolve3x3 {
                kernel: [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]],
                border,
            }),
            StreamSpatial::Op(SpatialOp::Flip {
                horizontal: true,
                vertical: false,
            }),
            StreamSpatial::Op(SpatialOp::Crop {
                x: 3,
                y: 4,
                width: 11,
                height: 12,
            }),
            StreamSpatial::Op(SpatialOp::BilinearResize {
                dst_width: 13,
                dst_height: 15,
                border,
            }),
            StreamSpatial::Op(SpatialOp::BicubicResize {
                dst_width: 13,
                dst_height: 15,
                border,
            }),
            StreamSpatial::Op(SpatialOp::BicubicResize {
                dst_width: 29,
                dst_height: 31,
                border,
            }),
            StreamSpatial::Op(SpatialOp::Lanczos3Resize {
                dst_width: 13,
                dst_height: 15,
                border,
            }),
            StreamSpatial::Op(SpatialOp::Lanczos3Resize {
                dst_width: 29,
                dst_height: 31,
                border,
            }),
        ];
        if border == BorderMode::Clamp {
            spatials.push(StreamSpatial::Unsharp {
                sigma: 1.1,
                amount: 0.6,
                threshold: 0.02,
                border,
            });
        }

        for spatial in spatials {
            // Full-buffer reference
            let mut buf = src_img.to_rgba_f32().unwrap();
            let pre_c = pre.compile_with_budget(&budget).unwrap();
            let post_c = post.compile_with_budget(&budget).unwrap();
            let mask_in = Mask::new_full(
                (src_img.spec.width, src_img.spec.height),
                AlphaPrecision::U8,
                &budget,
            )
            .unwrap();
            let backend = libimg::CpuBackend::new();
            let exec = SequentialExecutor::new();
            {
                let mut v = ImageViewF32Mut::new(src_img.spec.width, src_img.spec.height, &mut buf)
                    .unwrap();
                backend
                    .execute_opchain_f32(&mut v, &mask_in, &pre_c, &exec)
                    .unwrap();
            }
            let (out_w, out_h, out_buf) = match &spatial {
                StreamSpatial::Op(op) => op
                    .apply_rgba_f32(src_img.spec.width, src_img.spec.height, &buf)
                    .unwrap(),
                StreamSpatial::Unsharp {
                    sigma,
                    amount,
                    threshold,
                    ..
                } => {
                    let mut next = vec![[0.0f32; 4]; buf.len()];
                    let sv =
                        ImageViewF32::new(src_img.spec.width, src_img.spec.height, &buf).unwrap();
                    let mut dv =
                        ImageViewF32Mut::new(src_img.spec.width, src_img.spec.height, &mut next)
                            .unwrap();
                    mask_filters::unsharp(
                        &sv,
                        &mut dv,
                        &mask_in,
                        *sigma,
                        *amount,
                        *threshold,
                        StencilMode::ReadThrough,
                    )
                    .unwrap();
                    (src_img.spec.width, src_img.spec.height, next)
                }
            };
            let mut final_buf = out_buf;
            let mask_out = Mask::new_full((out_w, out_h), AlphaPrecision::U8, &budget).unwrap();
            {
                let mut v = ImageViewF32Mut::new(out_w, out_h, &mut final_buf).unwrap();
                backend
                    .execute_opchain_f32(&mut v, &mask_out, &post_c, &exec)
                    .unwrap();
            }
            let ref_out_spec = ImageSpec::new(out_w, out_h, PixelFormat::RGBA8).unwrap();
            let ref_bytes =
                DecodedImage::from_rgba_f32(ref_out_spec, src_img.capabilities, &final_buf)
                    .unwrap();

            // Streaming execution
            let mut collector = PixelCollectorSink::new();
            let report = StreamPipeline::new(budget.clone())
                .unwrap()
                .with_strip_rows(8)
                .with_pre_ops(pre.clone())
                .with_spatial(spatial.clone())
                .with_post_ops(post.clone())
                .execute_reader(Cursor::new(&encoded), &mut collector)
                .unwrap();
            assert_eq!(report.output_spec.width, out_w);
            assert_eq!(report.output_spec.height, out_h);
            assert_eq!(
                collector.data, ref_bytes.data,
                "halo mismatch for spatial={spatial:?} border={border:?}"
            );

            #[cfg(feature = "simd")]
            {
                let mut simd_collector = PixelCollectorSink::new();
                StreamPipeline::new(budget.clone())
                    .unwrap()
                    .with_simd_enabled(true)
                    .with_strip_rows(8)
                    .with_pre_ops(pre.clone())
                    .with_spatial(spatial.clone())
                    .with_post_ops(post.clone())
                    .execute_reader(Cursor::new(&encoded), &mut simd_collector)
                    .unwrap();
                assert_eq!(simd_collector.data.len(), ref_bytes.data.len());
                for (&a, &b) in simd_collector.data.iter().zip(&ref_bytes.data) {
                    assert!(
                        a.abs_diff(b) <= 1,
                        "simd stream mismatch for spatial={spatial:?} border={border:?}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn streaming_rejects_oversized_halo_vertical_flip_and_tight_budgets() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let img = make_test_image(32, 32, PixelFormat::RGB8);
    let png = ctx.encode_bytes(&img, CodecFormat::Png).unwrap();

    // Halo > strip_rows rejected cleanly
    let err = StreamPipeline::new(budget.clone())
        .unwrap()
        .with_strip_rows(2)
        .with_spatial(StreamSpatial::Op(SpatialOp::BoxBlur {
            radius: 3,
            border: BorderMode::Clamp,
        }))
        .execute_reader(Cursor::new(&png), &mut libimg::NullStreamSink::default())
        .unwrap_err();
    assert!(matches!(err, ImgError::UnsupportedFeature { .. }));

    // Vertical flip rejected cleanly
    let err = StreamPipeline::new(budget.clone())
        .unwrap()
        .with_spatial(StreamSpatial::Op(SpatialOp::Flip {
            horizontal: false,
            vertical: true,
        }))
        .execute_reader(Cursor::new(&png), &mut libimg::NullStreamSink::default())
        .unwrap_err();
    assert!(matches!(err, ImgError::UnsupportedFeature { .. }));

    // max_bytes_read enforced incrementally
    let mut tight_bytes_budget = budget.clone();
    tight_bytes_budget.max_bytes_read = 32;
    let err = execute_stream_to_format(
        Cursor::new(&png),
        &OpChain::new(),
        &tight_bytes_budget,
        SharedBuffer::default(),
        CodecFormat::Png,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        }
    ));

    // Truncated stream fails cleanly without panic
    let trunc = &png[..png.len() / 2];
    let err = StreamPipeline::new(budget.clone())
        .unwrap()
        .execute_reader(Cursor::new(trunc), &mut libimg::NullStreamSink::default())
        .unwrap_err();
    assert!(matches!(
        err,
        ImgError::MalformedContainer { .. } | ImgError::IoError { .. }
    ));

    // Dimension preflight rejects before decode
    let mut dim_budget = budget;
    dim_budget.max_width = 16;
    let err = StreamPipeline::new(dim_budget)
        .unwrap()
        .execute_reader(Cursor::new(&png), &mut libimg::NullStreamSink::default())
        .unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));
}

#[test]
fn streaming_bounded_working_set_on_large_pnm_with_tight_live_budget() {
    // 2048x2048 RGB8 = 12 MiB canonical; enforce max_live_bytes = 2 MiB!
    let w = 2048u32;
    let h = 2048u32;
    let canonical = (w as u64) * (h as u64) * 3;
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    ppm.resize(ppm.len() + (canonical as usize), 42u8);

    let tight = ResourceBudget {
        max_live_bytes: 2 * 1024 * 1024,
        max_total_bytes: 4 * 1024 * 1024,
        max_bytes_read: 64 * 1024 * 1024,
        ..ResourceBudget::default()
    };

    let mut sink = libimg::NullStreamSink::default();
    let report = StreamPipeline::new(tight)
        .unwrap()
        .with_strip_rows(16)
        .with_opchain(sample_opchain())
        .execute_reader(Cursor::new(&ppm), &mut sink)
        .unwrap();

    assert_eq!(report.rows_processed, u64::from(h));
    assert_eq!(report.temp_disk_bytes, 0);
    assert!(
        report.peak_working_set_bytes < canonical / 4,
        "peak {} should be << canonical {}",
        report.peak_working_set_bytes,
        canonical
    );
    // Spot-check row_bytes_to_rgba_f32 export compiles cleanly
    let mut row_buf = vec![[0.0f32; 4]; 4];
    let spec = ImageSpec::new(4, 1, PixelFormat::RGBA8).unwrap();
    row_bytes_to_rgba_f32(&spec, &[0u8; 16], &mut row_buf).unwrap();
}

#[test]
fn streaming_png_affine_rgb8_lut_and_simd_match_full_buffer_and_tight_budget() {
    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);

    // Single fused Affine4x4 with non-zero alpha column (`m3`) and out-of-range outputs.
    let chain = OpChain::new()
        .push(Op::ColorMatrix4x4 {
            matrix: [
                [1.15, -0.25, 0.10, 0.03],
                [0.05, 0.90, 0.20, -0.04],
                [-0.10, 0.30, 1.05, 0.02],
                [0.0, 0.0, 0.0, 1.0],
            ],
        })
        .push(Op::Add {
            value: [0.01, -0.02, 0.05, 0.0],
        });
    let compiled = chain.compile_with_budget(&budget).unwrap();

    let mut s = 0x572E_A301u64;
    let mut next_u8 = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (z >> 24) as u8
    };

    for &(w, h) in &[(64u32, 64u32), (513, 9), (1, 4096)] {
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let data: Vec<u8> = (0..(w as usize * h as usize * 3))
            .map(|_| next_u8())
            .collect();
        let img =
            DecodedImage::new(spec.clone(), DecodeCapabilities::default(), data.clone()).unwrap();
        let png = ctx_safe.encode_bytes(&img, CodecFormat::Png).unwrap();

        // ImgContext decode_bytes / decode_bytes_as / decode_frames / decode_source SIMD parity.
        let d_safe = ctx_safe.decode_bytes(&png).unwrap();
        assert_eq!(d_safe.data, data);
        assert_eq!(ctx_simd.decode_bytes(&png).unwrap().data, data);
        assert_eq!(
            ctx_simd
                .decode_bytes_as(&png, CodecFormat::Png)
                .unwrap()
                .data,
            data
        );
        assert_eq!(
            ctx_simd.decode_frames(&png).unwrap().frames[0].image.data,
            data
        );
        let src = libimg::io::SliceSource::new(&png);
        assert_eq!(ctx_simd.decode_source(&src).unwrap().0.data, data);

        // Reference row-by-row scalar evaluation.
        let rb = w as usize * 3;
        let mut expected = vec![0u8; data.len()];
        let mut f32_row = vec![[0.0f32; 4]; w as usize];
        for y in 0..h as usize {
            row_bytes_to_rgba_f32(&spec, &data[y * rb..(y + 1) * rb], &mut f32_row).unwrap();
            compiled.eval_span_inplace(y as u32, 0, &mut f32_row);
            rgba_f32_to_row_bytes(&spec, &f32_row, &mut expected[y * rb..(y + 1) * rb]).unwrap();
        }

        let mut sink_safe = PixelCollectorSink::new();
        StreamPipeline::new(budget.clone())
            .unwrap()
            .with_opchain(chain.clone())
            .execute_reader(Cursor::new(&png), &mut sink_safe)
            .unwrap();
        assert_eq!(sink_safe.data, expected, "scalar LUT parity {w}x{h}");

        let mut sink_simd = PixelCollectorSink::new();
        StreamPipeline::new(budget.clone())
            .unwrap()
            .with_simd_enabled(true)
            .with_opchain(chain.clone())
            .execute_seekable(Cursor::new(&png), &mut sink_simd)
            .unwrap();
        assert_eq!(sink_simd.data.len(), expected.len());
        for (&a, &b) in sink_simd.data.iter().zip(&expected) {
            assert!(a.abs_diff(b) <= 1, "simd stream {w}x{h}: {a} vs {b}");
        }

        // Tight budget (fits the 12,288 B collector sink and PNG header probe, below
        // `base_row_scratches + AffineRgb8Lut = 12,704 B`) on 64x64 falls back to span scratch.
        if (w, h) == (64, 64) {
            let tight = ResourceBudget {
                max_live_bytes: 12_600,
                ..ResourceBudget::default()
            };
            let mut sink_tight = PixelCollectorSink::new();
            let rep = StreamPipeline::new(tight)
                .unwrap()
                .with_opchain(chain.clone())
                .execute_reader(Cursor::new(&png), &mut sink_tight)
                .unwrap();
            assert_eq!(sink_tight.data, expected);
            assert!(rep.peak_working_set_bytes < 4 * 1024);
        }
    }
}
