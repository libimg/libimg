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
        (CodecFormat::Pnm, PixelFormat::RGB8, 31, 65, 16),
        (CodecFormat::Pnm, PixelFormat::RGBA8, 25, 19, 4),
        (CodecFormat::Pnm, PixelFormat::GRAY8, 23, 66, 7),
        (CodecFormat::Qoi, PixelFormat::RGB8, 29, 71, 11),
        (CodecFormat::Qoi, PixelFormat::RGBA8, 37, 65, 13),
    ];

    for (fmt, px_fmt, w, h, strip_rows) in cases {
        let src_img = make_test_image(w, h, px_fmt);
        let encoded_in = ctx.encode_bytes(&src_img, fmt).unwrap();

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
fn streaming_seekable_tiff_matches_full_buffer() {
    let budget = ResourceBudget::default();
    let ctx = ImgContext::new(budget.clone()).unwrap();
    let chain = sample_opchain();

    for (px_fmt, w, h) in [
        (PixelFormat::RGB8, 29, 67),
        (PixelFormat::RGBA8, 17, 15),
        (PixelFormat::GRAY8, 21, 9),
    ] {
        let src_img = make_test_image(w, h, px_fmt);
        let encoded_tiff = ctx.encode_bytes(&src_img, CodecFormat::Tiff).unwrap();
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
