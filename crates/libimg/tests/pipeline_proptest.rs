#![forbid(unsafe_code)]

//! Property-based equivalence tests for `libimg::Pipeline` vs `libimg::ir::DagGraph`
//! (the workspace IR graph), unfused `OpChain`, and `libimg::StreamPipeline` across
//! random multi-op chains, odd/tile-crossing dimensions, `BorderMode`s, `strip_rows`,
//! ROI crops, and sparse ROI masks — plus the end-to-end `DecodedImage` format-support
//! matrix across all 30 ops × 4 `SampleType`s × 11 `ChannelLayout`s × 6 odd dims.

use libimg::codec::stream::RowDecoder;
use libimg::ir::mask_filters::{StencilMode, gaussian_blur};
use libimg::ir::{
    CompiledDagStage, DagGraph, DagNode, MASK_TILE_EDGE, RectU32, StencilSpec, from_rect,
};
use libimg::{
    AlphaPrecision, BorderMode, ChannelLayout, DecodeCapabilities, DecodedImage, ImagePipelineExt,
    ImageSpec, ImageViewF32, ImageViewF32Mut, ImgContext, ImgError, ImgResult, Mask, Op, OpChain,
    PixelFormat, RangeCoalescer, ResourceBudget, SampleType, SeekTier, SpatialOp, StreamPipeline,
    StreamSink, StreamSpatial,
};
use libimg_test::generators::{SplitMix64, random_rgba_f32};
use libimg_test::oracles::{assert_all_finite, assert_rgba_f32_exact};
use proptest::prelude::*;

const SAMPLE_TYPES: [SampleType; 4] = [
    SampleType::U8,
    SampleType::U16,
    SampleType::F16,
    SampleType::F32,
];

const LAYOUTS: [ChannelLayout; 11] = [
    ChannelLayout::Gray,
    ChannelLayout::GrayAlpha,
    ChannelLayout::Rgb,
    ChannelLayout::Rgba,
    ChannelLayout::Bgr,
    ChannelLayout::Bgra,
    ChannelLayout::Custom { channels: 1 },
    ChannelLayout::Custom { channels: 2 },
    ChannelLayout::Custom { channels: 3 },
    ChannelLayout::Custom { channels: 4 },
    ChannelLayout::Custom { channels: 5 },
];

const MATRIX_DIMS: [(u32, u32); 6] = [(1, 1), (1, 17), (17, 1), (3, 5), (13, 19), (65, 33)];

fn prop_config(default_cases: u32) -> ProptestConfig {
    let mut cfg = if std::env::var_os("PROPTEST_CASES").is_some() {
        ProptestConfig::default()
    } else {
        ProptestConfig::with_cases(default_cases)
    };
    cfg.failure_persistence = None;
    cfg
}

/// In-memory `RowDecoder` feeding a `DecodedImage` scanline-by-scanline to `StreamPipeline`.
struct MemRowDecoder<'a> {
    image: &'a DecodedImage,
    row_bytes: usize,
    next_y: u32,
    bytes_read: u64,
}

impl<'a> MemRowDecoder<'a> {
    fn new(image: &'a DecodedImage) -> Self {
        Self {
            image,
            row_bytes: image.spec.row_bytes().expect("row_bytes"),
            next_y: 0,
            bytes_read: 0,
        }
    }
}

impl RowDecoder for MemRowDecoder<'_> {
    fn spec(&self) -> &ImageSpec {
        &self.image.spec
    }

    fn capabilities(&self) -> &DecodeCapabilities {
        &self.image.capabilities
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        if self.next_y >= self.image.spec.height {
            return Ok(false);
        }
        assert_eq!(dst.len(), self.row_bytes);
        let start = (self.next_y as usize) * self.row_bytes;
        dst.copy_from_slice(&self.image.data[start..start + self.row_bytes]);
        self.next_y += 1;
        self.bytes_read += self.row_bytes as u64;
        Ok(true)
    }

    fn finish(&mut self) -> ImgResult<()> {
        Ok(())
    }
}

/// In-memory `StreamSink` verifying strictly sequential row indices and exact row lengths.
#[derive(Default)]
struct CollectorSink {
    spec: Option<ImageSpec>,
    data: Vec<u8>,
    expected_y: u32,
    finished: bool,
}

impl StreamSink for CollectorSink {
    fn begin(&mut self, output_spec: &ImageSpec, _budget: &ResourceBudget) -> ImgResult<()> {
        self.spec = Some(output_spec.clone());
        self.data.clear();
        self.expected_y = 0;
        self.finished = false;
        Ok(())
    }

    fn write_row(&mut self, y: u32, row: &[u8]) -> ImgResult<()> {
        let spec = self.spec.as_ref().expect("begin before write_row");
        assert_eq!(y, self.expected_y, "out-of-order streamed row");
        assert_eq!(row.len(), spec.row_bytes().expect("row_bytes"));
        self.data.extend_from_slice(row);
        self.expected_y += 1;
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        let spec = self.spec.as_ref().expect("begin before finish");
        assert_eq!(self.expected_y, spec.height, "incomplete streamed rows");
        self.finished = true;
        Ok(())
    }
}

impl CollectorSink {
    fn into_image(self) -> DecodedImage {
        assert!(self.finished, "StreamSink::finish was not called");
        DecodedImage::new(
            self.spec.expect("spec"),
            DecodeCapabilities::default(),
            self.data,
        )
        .expect("valid collected image")
    }
}

fn make_rgba_f32_image(w: u32, h: u32, pixels: &[[f32; 4]]) -> DecodedImage {
    let spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).expect("spec");
    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), pixels).expect("image")
}

fn is_decoded_rgba_supported(dtype: SampleType, layout: ChannelLayout) -> bool {
    matches!(
        (dtype, layout),
        (
            SampleType::U8 | SampleType::U16,
            ChannelLayout::Gray
                | ChannelLayout::GrayAlpha
                | ChannelLayout::Rgb
                | ChannelLayout::Rgba
        ) | (SampleType::F32, ChannelLayout::Rgb | ChannelLayout::Rgba)
    )
}

fn all_22_point_ops() -> Vec<Op> {
    vec![
        Op::Add {
            value: [0.05, -0.05, 0.1, 0.0],
        },
        Op::Mul {
            value: [1.1, 0.9, 0.8, 1.0],
        },
        Op::Fma {
            mul: [0.9, 1.05, 0.95, 1.0],
            add: [0.02, 0.0, -0.01, 0.0],
        },
        Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        },
        Op::Gamma {
            gamma: [1.4, 0.8, 1.2, 1.0],
        },
        Op::Levels {
            in_min: [0.0; 4],
            in_max: [1.0; 4],
            gamma: [1.1; 4],
            out_min: [0.05; 4],
            out_max: [0.95; 4],
        },
        Op::Exposure { ev: -0.5 },
        Op::WhiteBalance {
            scales: [1.1, 1.0, 0.9],
        },
        Op::ColorMatrix3x3 {
            matrix: [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
        },
        Op::ColorMatrix4x4 {
            matrix: [
                [0.9, 0.05, 0.05, 0.0],
                [0.05, 0.9, 0.05, 0.0],
                [0.05, 0.05, 0.9, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
        Op::Invert,
        Op::threshold_scalar(0.5),
        Op::Lut1D {
            table: vec![0.0, 0.3, 0.7, 1.0],
        },
        Op::SrgbToLinear,
        Op::LinearToSrgb,
        Op::RgbToLuma,
        Op::Premul,
        Op::Unpremul,
        Op::Swizzle {
            order: [2, 1, 0, 3],
        },
        Op::DepthConvert {
            from: SampleType::F32,
            to: SampleType::U8,
        },
        Op::Dither {
            levels: 16,
            seed: 99,
        },
        Op::MaskLerp {
            target: [0.5, 0.25, 0.75, 1.0],
            amount: 0.25,
        },
    ]
}

fn all_8_spatial_ops(w: u32, h: u32) -> Vec<SpatialOp> {
    vec![
        SpatialOp::BoxBlur {
            radius: 1,
            border: BorderMode::Clamp,
        },
        SpatialOp::SeparableGaussian {
            sigma: 0.8,
            border: BorderMode::Reflect,
        },
        SpatialOp::Sobel {
            border: BorderMode::Zero,
        },
        SpatialOp::Convolve3x3 {
            kernel: [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]],
            border: BorderMode::Clamp,
        },
        SpatialOp::flip_h(),
        SpatialOp::Rotate90 { quarter_turns: 1 },
        SpatialOp::Crop {
            x: 0,
            y: 0,
            width: w.div_ceil(2),
            height: h.div_ceil(2),
        },
        SpatialOp::BilinearResize {
            dst_width: (w + 1).min(67),
            dst_height: (h + 1).min(35),
            border: BorderMode::Clamp,
        },
    ]
}

#[test]
fn pipeline_decoded_image_matrix_30_ops_x_dtypes_x_layouts_x_odd_dims() {
    let ctx = ImgContext::default_context().expect("ctx");
    let point_ops = all_22_point_ops();
    let mut supported_runs = 0usize;
    let mut unsupported_runs = 0usize;

    for &dtype in &SAMPLE_TYPES {
        for &layout in &LAYOUTS {
            let fmt = PixelFormat::new(layout, dtype, dtype.bit_depth(), false).expect("fmt");
            let supported = is_decoded_rgba_supported(dtype, layout);

            for &(w, h) in &MATRIX_DIMS {
                let spec = ImageSpec::new(w, h, fmt).expect("spec");
                let img = if supported {
                    let px = random_rgba_f32(w, h, u64::from(w) * 1009 + u64::from(h));
                    DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &px)
                        .expect("from_rgba_f32")
                } else {
                    let bytes = vec![0u8; spec.buffer_bytes().expect("buffer_bytes")];
                    DecodedImage::new(spec, DecodeCapabilities::default(), bytes).expect("raw img")
                };

                // Empty pipeline is an identity clone for every valid PixelFormat.
                let empty_out = img.pipeline_with(&ctx).run().expect("empty pipeline");
                assert_eq!(empty_out.spec, img.spec);
                assert_eq!(empty_out.data, img.data);

                for op in &point_ops {
                    let res = img.pipeline_with(&ctx).op(op.clone()).run();
                    if supported {
                        let out = res.unwrap_or_else(|e| {
                            panic!("{} {dtype:?} {layout:?} {w}x{h} failed: {e}", op.id())
                        });
                        assert_eq!(out.dimensions(), (w, h));
                        let rgba = out.to_rgba_f32().expect("to_rgba_f32");
                        assert_all_finite(&rgba, op.id());
                        supported_runs += 1;
                    } else {
                        assert!(
                            matches!(res, Err(ImgError::UnsupportedFeature { .. })),
                            "{} {dtype:?} {layout:?} {w}x{h}: expected UnsupportedFeature, got {res:?}",
                            op.id()
                        );
                        unsupported_runs += 1;
                    }
                }

                for sp in all_8_spatial_ops(w, h) {
                    let (ew, eh) = sp.output_dims(w, h).expect("output_dims");
                    let res = img.pipeline_with(&ctx).spatial(sp.clone()).run();
                    if supported {
                        let out = res.unwrap_or_else(|e| {
                            panic!("{} {dtype:?} {layout:?} {w}x{h} failed: {e}", sp.id())
                        });
                        assert_eq!(out.dimensions(), (ew, eh));
                        let rgba = out.to_rgba_f32().expect("to_rgba_f32");
                        assert_all_finite(&rgba, sp.id());
                        supported_runs += 1;
                    } else {
                        assert!(
                            matches!(res, Err(ImgError::UnsupportedFeature { .. })),
                            "{} {dtype:?} {layout:?} {w}x{h}: expected UnsupportedFeature, got {res:?}",
                            sp.id()
                        );
                        unsupported_runs += 1;
                    }
                }
            }

            // Also verify execute_store_masked_pipeline never panics across all 4 x 11 formats.
            let spec = ImageSpec::new(3, 5, fmt).expect("spec");
            let img = DecodedImage::new(
                spec,
                DecodeCapabilities::default(),
                vec![0u8; 15 * fmt.bytes_per_pixel().expect("bpp")],
            )
            .expect("img");
            let store = ctx.store_from_decoded(&img).expect("store_from_decoded");
            let mask = Mask::new_full((3, 5), AlphaPrecision::U8, ctx.budget()).expect("mask");
            let chain = OpChain::new().push(Op::Invert);
            let store_res = ctx.execute_store_masked_pipeline(&store, &mask, &chain);
            let store_supported =
                supported && !(dtype == SampleType::F32 && layout == ChannelLayout::Rgb);
            if store_supported {
                assert!(
                    store_res.is_ok(),
                    "store pipeline {dtype:?} {layout:?}: {store_res:?}"
                );
            } else {
                assert!(
                    matches!(store_res, Err(ImgError::UnsupportedFeature { .. })),
                    "store pipeline {dtype:?} {layout:?}: expected UnsupportedFeature, got {store_res:?}"
                );
            }
        }
    }

    assert_eq!(supported_runs, 10 * 6 * 30);
    assert_eq!(unsupported_runs, 34 * 6 * 30);
}

#[test]
fn stream_pipeline_rejects_unstreamable_ops_and_matches_extreme_bilinear() {
    let budget = ResourceBudget::default();
    let img = make_rgba_f32_image(5, 7, &random_rgba_f32(5, 7, 42));

    for bad_sp in [
        SpatialOp::flip_v(),
        SpatialOp::Flip {
            horizontal: true,
            vertical: true,
        },
        SpatialOp::Rotate90 { quarter_turns: 1 },
        SpatialOp::Rotate90 { quarter_turns: 2 },
        SpatialOp::Rotate90 { quarter_turns: 3 },
    ] {
        let mut dec = MemRowDecoder::new(&img);
        let mut sink = CollectorSink::default();
        let res = StreamPipeline::new(budget.clone())
            .unwrap()
            .with_spatial(StreamSpatial::Op(bad_sp.clone()))
            .execute_row_decoder(&mut dec, &mut sink);
        assert!(
            matches!(res, Err(ImgError::UnsupportedFeature { .. })),
            "{bad_sp:?} should be rejected as UnsupportedFeature, got {res:?}"
        );
    }

    // strip_rows == 0 and strip_rows < halo_radius must fail cleanly.
    let mut dec = MemRowDecoder::new(&img);
    let mut sink = CollectorSink::default();
    assert!(
        StreamPipeline::new(budget.clone())
            .unwrap()
            .with_strip_rows(0)
            .execute_row_decoder(&mut dec, &mut sink)
            .is_err()
    );

    let mut dec = MemRowDecoder::new(&img);
    let mut sink = CollectorSink::default();
    assert!(
        StreamPipeline::new(budget.clone())
            .unwrap()
            .with_strip_rows(2)
            .with_spatial(StreamSpatial::Op(SpatialOp::BoxBlur {
                radius: 3,
                border: BorderMode::Clamp,
            }))
            .execute_row_decoder(&mut dec, &mut sink)
            .is_err()
    );

    // Extreme ±f32::MAX bilinear resize stays finite and bit-identical between Pipeline & StreamPipeline.
    let extreme = make_rgba_f32_image(
        2,
        2,
        &[[-f32::MAX; 4], [f32::MAX; 4], [f32::MAX; 4], [-f32::MAX; 4]],
    );
    let ctx = ImgContext::new(budget.clone()).unwrap();
    for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
        for (dw, dh) in [(2, 2), (3, 3)] {
            let sp = SpatialOp::BilinearResize {
                dst_width: dw,
                dst_height: dh,
                border,
            };
            let p_out = extreme
                .pipeline_with(&ctx)
                .spatial(sp.clone())
                .run()
                .unwrap()
                .to_rgba_f32()
                .unwrap();
            let mut dec = MemRowDecoder::new(&extreme);
            let mut sink = CollectorSink::default();
            StreamPipeline::new(budget.clone())
                .unwrap()
                .with_spatial(StreamSpatial::Op(sp))
                .execute_row_decoder(&mut dec, &mut sink)
                .unwrap();
            let s_out = sink.into_image().to_rgba_f32().unwrap();
            assert_all_finite(&s_out, "stream extreme bilinear");
            assert_rgba_f32_exact(&s_out, &p_out, "stream vs pipeline extreme bilinear");
        }
    }
}

fn arb_odd_dim(max: u32) -> impl Strategy<Value = u32> {
    prop_oneof![
        prop::sample::select(vec![1u32, 2, 3, 5, 7, 13, 17, 19, 33, 63, 64, 65, 67])
            .prop_map(move |d| d.min(max)),
        1..=max,
    ]
}

fn arb_border() -> impl Strategy<Value = BorderMode> {
    prop_oneof![
        Just(BorderMode::Clamp),
        Just(BorderMode::Zero),
        Just(BorderMode::Reflect),
    ]
}

/// Smooth, coordinate-independent pointwise ops suitable for comparing algebraically
/// fused execution against unfused `eval_unfused_pixel` without step-discontinuity flips.
fn arb_smooth_op() -> impl Strategy<Value = Op> {
    let v4 = || prop::array::uniform4(-0.5f32..=0.5);
    let m4 = || prop::array::uniform4(0.25f32..=1.5);
    prop_oneof![
        v4().prop_map(|value| Op::Add { value }),
        m4().prop_map(|value| Op::Mul { value }),
        (m4(), v4()).prop_map(|(mul, add)| Op::Fma { mul, add }),
        (
            prop::array::uniform4(-0.2f32..=0.4),
            prop::array::uniform4(0.6f32..=1.5)
        )
            .prop_map(|(min, max)| Op::Clamp { min, max }),
        prop::array::uniform4(0.5f32..=2.0).prop_map(|gamma| Op::Gamma { gamma }),
        (-1.5f32..=1.0).prop_map(|ev| Op::Exposure { ev }),
        prop::array::uniform3(0.5f32..=1.5).prop_map(|scales| Op::WhiteBalance { scales }),
        prop::array::uniform3(prop::array::uniform3(-0.5f32..=0.8))
            .prop_map(|matrix| Op::ColorMatrix3x3 { matrix }),
        prop::array::uniform4(prop::array::uniform4(-0.3f32..=0.6))
            .prop_map(|matrix| Op::ColorMatrix4x4 { matrix }),
        Just(Op::Invert),
        prop::collection::vec(0.0f32..=1.0, 2..=8).prop_map(|table| Op::Lut1D { table }),
        Just(Op::SrgbToLinear),
        Just(Op::LinearToSrgb),
        Just(Op::RgbToLuma),
        Just(Op::Premul),
        prop::array::uniform4(0u8..4).prop_map(|order| Op::Swizzle { order }),
        (prop::array::uniform4(0.0f32..=1.0), 0.0f32..=1.0)
            .prop_map(|(target, amount)| Op::MaskLerp { target, amount }),
    ]
}

/// Any pointwise op including discontinuous/coord-dependent ones (for comparing
/// backends that share the same `CompiledOpChain`).
fn arb_any_point_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        5 => arb_smooth_op(),
        1 => (0.1f32..=0.9).prop_map(Op::threshold_scalar),
        1 => (2u16..=64, any::<u64>()).prop_map(|(levels, seed)| Op::Dither { levels, seed }),
        1 => Just(Op::DepthConvert { from: SampleType::F32, to: SampleType::U8 }),
        1 => Just(Op::Unpremul),
    ]
}

#[derive(Debug, Clone)]
enum StreamableSpatialSpec {
    None,
    BoxBlur(u32, BorderMode),
    Gaussian(f32, BorderMode),
    Sobel(BorderMode),
    Convolve([[f32; 3]; 3], BorderMode),
    FlipH(bool),
    RotateId(u32),
    Crop(u8, u8, u8, u8),
    Resize(u32, u32, BorderMode),
}

impl StreamableSpatialSpec {
    fn resolve(&self, w: u32, h: u32) -> Option<SpatialOp> {
        match *self {
            Self::None => None,
            Self::BoxBlur(radius, border) => Some(SpatialOp::BoxBlur { radius, border }),
            Self::Gaussian(sigma, border) => Some(SpatialOp::SeparableGaussian { sigma, border }),
            Self::Sobel(border) => Some(SpatialOp::Sobel { border }),
            Self::Convolve(kernel, border) => Some(SpatialOp::Convolve3x3 { kernel, border }),
            Self::FlipH(horizontal) => Some(SpatialOp::Flip {
                horizontal,
                vertical: false,
            }),
            Self::RotateId(mult) => Some(SpatialOp::Rotate90 {
                quarter_turns: mult * 4,
            }),
            Self::Crop(fx, fy, fw, fh) => {
                let x = u32::from(fx) % w;
                let y = u32::from(fy) % h;
                let width = 1 + (u32::from(fw) % (w - x));
                let height = 1 + (u32::from(fh) % (h - y));
                Some(SpatialOp::Crop {
                    x,
                    y,
                    width,
                    height,
                })
            }
            Self::Resize(dst_width, dst_height, border) => Some(SpatialOp::BilinearResize {
                dst_width,
                dst_height,
                border,
            }),
        }
    }
}

fn arb_streamable_spatial() -> impl Strategy<Value = StreamableSpatialSpec> {
    prop_oneof![
        Just(StreamableSpatialSpec::None),
        (0u32..=3, arb_border()).prop_map(|(r, b)| StreamableSpatialSpec::BoxBlur(r, b)),
        (0.0f32..=1.5, arb_border()).prop_map(|(s, b)| StreamableSpatialSpec::Gaussian(s, b)),
        arb_border().prop_map(StreamableSpatialSpec::Sobel),
        (
            prop::array::uniform3(prop::array::uniform3(-1.0f32..=1.0)),
            arb_border()
        )
            .prop_map(|(k, b)| StreamableSpatialSpec::Convolve(k, b)),
        any::<bool>().prop_map(StreamableSpatialSpec::FlipH),
        (0u32..=3).prop_map(StreamableSpatialSpec::RotateId),
        (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>())
            .prop_map(|(x, y, w, h)| StreamableSpatialSpec::Crop(x, y, w, h)),
        (1u32..=29, 1u32..=29, arb_border())
            .prop_map(|(w, h, b)| StreamableSpatialSpec::Resize(w, h, b)),
    ]
}

fn assert_rel_close(actual: &[[f32; 4]], expected: &[[f32; 4]], rel: f32, abs: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        for c in 0..4 {
            assert!(
                a[c].is_finite() && e[c].is_finite(),
                "{ctx}: non-finite at {i}[{c}]: actual={} expected={}",
                a[c],
                e[c]
            );
            let tol = abs.max(rel * e[c].abs().max(a[c].abs()));
            let diff = (a[c] - e[c]).abs();
            assert!(
                diff <= tol,
                "{ctx}: px {i}[{c}] actual={} expected={} diff={diff} > tol={tol}",
                a[c],
                e[c]
            );
        }
    }
}

fn make_seeded_pixels(w: u32, h: u32, seed: u64) -> Vec<[f32; 4]> {
    let mut rng = SplitMix64::new(seed);
    (0..(w as usize) * (h as usize))
        .map(|_| {
            [
                rng.next_f32(),
                rng.next_f32(),
                rng.next_f32(),
                rng.next_f32(),
            ]
        })
        .collect()
}

proptest! {
    #![proptest_config(prop_config(64))]

    #[test]
    fn prop_pipeline_matches_dag_graph_and_unfused_opchain(
        w in arb_odd_dim(67),
        h in arb_odd_dim(35),
        seed in any::<u64>(),
        ops in prop::collection::vec(arb_smooth_op(), 1..=8),
        split_at in 0usize..=8,
    ) {
        let budget = ResourceBudget::default();
        let src_px = make_seeded_pixels(w, h, seed);
        let img = make_rgba_f32_image(w, h, &src_px);

        let ctx_scalar = ImgContext::new(budget.clone()).unwrap().with_simd_enabled(false);
        let ctx_simd = ImgContext::new(budget.clone()).unwrap().with_simd_enabled(true);

        let mut pipe_s = img.pipeline_with(&ctx_scalar);
        let mut pipe_v = img.pipeline_with(&ctx_simd);
        let mut chain = OpChain::new();
        for op in &ops {
            pipe_s = pipe_s.op(op.clone());
            pipe_v = pipe_v.op(op.clone());
            chain = chain.push(op.clone());
        }
        let (out_s, stats_s) = pipe_s.run_with_stats().unwrap();
        let (out_v, stats_v) = pipe_v.run_with_stats().unwrap();
        let rgba_s = out_s.to_rgba_f32().unwrap();
        let rgba_v = out_v.to_rgba_f32().unwrap();

        // Split into two adjacent DagNode::OpChain nodes to verify DagGraph merges & fuses identically.
        let k = split_at.min(ops.len());
        let dag = DagGraph::new()
            .push(DagNode::OpChain(OpChain::from_ops(ops[..k].to_vec()).unwrap()))
            .push(DagNode::OpChain(OpChain::from_ops(ops[k..].to_vec()).unwrap()));
        let compiled_dag = dag.compile(&budget).unwrap();
        prop_assert_eq!(compiled_dag.stages.len(), 1);
        let CompiledDagStage::OpChain { compiled, .. } = &compiled_dag.stages[0] else {
            panic!("expected single fused OpChain stage");
        };
        prop_assert_eq!(stats_s.raw_pointwise_ops, ops.len());
        prop_assert_eq!(stats_s.fused_pointwise_stages, compiled.stage_count());
        prop_assert_eq!(stats_v.fused_pointwise_stages, compiled.stage_count());
        prop_assert_eq!(stats_s.pointwise_passes, 1);
        prop_assert_eq!(stats_s.spatial_passes, 0);

        let mut dag_px = src_px.clone();
        for y in 0..h {
            let row = (y as usize) * (w as usize);
            compiled.eval_span_inplace(y, 0, &mut dag_px[row..row + w as usize]);
        }
        assert_rgba_f32_exact(&rgba_s, &dag_px, "Pipeline(scalar) vs DagGraph");
        // SIMD FMA vs scalar mul+add can differ by a few ULPs (amplified mildly by sqrt/gamma near 0).
        assert_rel_close(&rgba_v, &dag_px, 1e-4, 2e-3, "Pipeline(simd) vs DagGraph");

        // Compare against unfused reference (note: gamma=0.5 near 0 amplifies 1e-7 rounding to ~3e-4).
        let mut unfused = Vec::with_capacity(src_px.len());
        for y in 0..h {
            for x in 0..w {
                let px = src_px[(y as usize) * (w as usize) + (x as usize)];
                unfused.push(chain.eval_unfused_pixel(x, y, px).unwrap());
            }
        }
        assert_rel_close(&rgba_s, &unfused, 1e-4, 2e-3, "Pipeline(fused) vs unfused");
    }

    #[test]
    fn prop_pipeline_roi_crop_and_masked_equivalence(
        w in arb_odd_dim(67),
        h in arb_odd_dim(35),
        seed in any::<u64>(),
        ops in prop::collection::vec(arb_smooth_op(), 1..=5),
        (fx, fy, fw, fh) in (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>()),
        dither_seed in any::<u64>(),
        blur_radius in 0u32..=2,
    ) {
        let budget = ResourceBudget::default();
        let ctx = ImgContext::new(budget.clone()).unwrap().with_simd_enabled(false);
        let src_px = make_seeded_pixels(w, h, seed);
        let img = make_rgba_f32_image(w, h, &src_px);

        let rx = u32::from(fx) % w;
        let ry = u32::from(fy) % h;
        let rw = 1 + (u32::from(fw) % (w - rx));
        let rh = 1 + (u32::from(fh) % (h - ry));

        // 1. Coord-independent pointwise ops commute bit-exactly with ROI crop.
        let mut ops_then_crop = img.pipeline_with(&ctx);
        let mut crop_then_ops = img.pipeline_with(&ctx).crop(rx, ry, rw, rh);
        let mut full_pipe = img.pipeline_with(&ctx);
        for op in &ops {
            ops_then_crop = ops_then_crop.op(op.clone());
            crop_then_ops = crop_then_ops.op(op.clone());
            full_pipe = full_pipe.op(op.clone());
        }
        let a = ops_then_crop.crop(rx, ry, rw, rh).run().unwrap().to_rgba_f32().unwrap();
        let b = crop_then_ops.run().unwrap().to_rgba_f32().unwrap();
        assert_rgba_f32_exact(&a, &b, "ops->crop == crop->ops");

        // 2. Coord-dependent Dither matches StreamPipeline for both pre-crop and post-crop.
        let dither = Op::Dither { levels: 16, seed: dither_seed };
        let crop_op = SpatialOp::Crop { x: rx, y: ry, width: rw, height: rh };
        let p_pre = img.pipeline_with(&ctx).op(dither.clone()).spatial(crop_op.clone())
            .run().unwrap().to_rgba_f32().unwrap();
        let mut dec = MemRowDecoder::new(&img);
        let mut sink = CollectorSink::default();
        StreamPipeline::new(budget.clone()).unwrap()
            .with_simd_enabled(false)
            .with_pre_ops(OpChain::new().push(dither.clone()))
            .with_spatial(StreamSpatial::Op(crop_op.clone()))
            .execute_row_decoder(&mut dec, &mut sink).unwrap();
        assert_rgba_f32_exact(&sink.into_image().to_rgba_f32().unwrap(), &p_pre, "dither->crop stream");

        let p_post = img.pipeline_with(&ctx).spatial(crop_op.clone()).op(dither.clone())
            .run().unwrap().to_rgba_f32().unwrap();
        let mut dec = MemRowDecoder::new(&img);
        let mut sink = CollectorSink::default();
        StreamPipeline::new(budget.clone()).unwrap()
            .with_simd_enabled(false)
            .with_spatial(StreamSpatial::Op(crop_op))
            .with_post_ops(OpChain::new().push(dither))
            .execute_row_decoder(&mut dec, &mut sink).unwrap();
        assert_rgba_f32_exact(&sink.into_image().to_rgba_f32().unwrap(), &p_post, "crop->dither stream");

        // 3. Sparse ROI mask matches unmasked inside ROI and preserves source outside ROI.
        let rect = RectU32::new(rx, ry, rw, rh).unwrap();
        let mask = from_rect((w, h), rect, AlphaPrecision::U8, &budget).unwrap();
        let full_px = full_pipe.run().unwrap().to_rgba_f32().unwrap();
        let mut masked_pipe = img.pipeline_with(&ctx).mask(&mask);
        for op in &ops {
            masked_pipe = masked_pipe.op(op.clone());
        }
        let masked_px = masked_pipe.run().unwrap().to_rgba_f32().unwrap();

        let full_blur = img.pipeline_with(&ctx).box_blur(blur_radius).run().unwrap().to_rgba_f32().unwrap();
        let masked_blur = img.pipeline_with(&ctx).box_blur(blur_radius).mask(&mask)
            .run().unwrap().to_rgba_f32().unwrap();

        for y in 0..h {
            for x in 0..w {
                let idx = (y as usize) * (w as usize) + (x as usize);
                let inside = x >= rx && x < rx + rw && y >= ry && y < ry + rh;
                let exp_pt = if inside { full_px[idx] } else { src_px[idx] };
                let exp_bl = if inside { full_blur[idx] } else { src_px[idx] };
                for c in 0..4 {
                    prop_assert_eq!(masked_px[idx][c].to_bits(), exp_pt[c].to_bits());
                    prop_assert_eq!(masked_blur[idx][c].to_bits(), exp_bl[c].to_bits());
                }
            }
        }

        // Empty mask skips all passes and leaves image unchanged.
        let empty_mask = Mask::new_empty((w, h), AlphaPrecision::U8, &budget).unwrap();
        let (empty_out, empty_stats) = img.pipeline_with(&ctx).invert().mask(&empty_mask)
            .run_with_stats().unwrap();
        prop_assert_eq!(empty_stats.pointwise_passes, 0);
        prop_assert_eq!(&empty_out.data, &img.data);

        // Dimension-changing crop with mask must be rejected.
        if (rw, rh) != (w, h) {
            prop_assert!(img.pipeline_with(&ctx).crop(rx, ry, rw, rh).mask(&mask).run().is_err());
        }
    }
}

proptest! {
    #![proptest_config(prop_config(32))]

    #[test]
    fn prop_pipeline_matches_dag_graph_gaussian_and_backward_halo(
        w in prop::sample::select(vec![1u32, 13, 65, 131]),
        h in prop::sample::select(vec![1u32, 17, 33, 67]),
        seed in any::<u64>(),
        pre in prop::collection::vec(arb_smooth_op(), 0..=3),
        sigma in 0.0f32..=2.0,
        post in prop::collection::vec(arb_smooth_op(), 0..=3),
        (fx, fy, fw, fh) in (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>()),
    ) {
        let budget = ResourceBudget::default();
        let ctx = ImgContext::new(budget.clone()).unwrap().with_simd_enabled(false);
        let src_px = make_seeded_pixels(w, h, seed);
        let img = make_rgba_f32_image(w, h, &src_px);

        let mut pipe = img.pipeline_with(&ctx);
        for op in &pre {
            pipe = pipe.op(op.clone());
        }
        pipe = pipe.gaussian_blur(sigma).border(BorderMode::Clamp);
        for op in &post {
            pipe = pipe.op(op.clone());
        }
        let pipe_px = pipe.run().unwrap().to_rgba_f32().unwrap();

        let mut dag = DagGraph::new();
        if !pre.is_empty() {
            dag = dag.push(DagNode::OpChain(OpChain::from_ops(pre.clone()).unwrap()));
        }
        dag = dag.push(DagNode::Stencil(StencilSpec::GaussianBlur {
            sigma,
            mode: StencilMode::ReadThrough,
        }));
        if !post.is_empty() {
            dag = dag.push(DagNode::OpChain(OpChain::from_ops(post.clone()).unwrap()));
        }
        let compiled = dag.compile(&budget).unwrap();
        let full_mask = Mask::new_full((w, h), AlphaPrecision::U8, &budget).unwrap();

        let mut cur = src_px.clone();
        for stage in &compiled.stages {
            match stage {
                CompiledDagStage::OpChain { compiled: c, .. } => {
                    for y in 0..h {
                        let row = (y as usize) * (w as usize);
                        c.eval_span_inplace(y, 0, &mut cur[row..row + w as usize]);
                    }
                }
                CompiledDagStage::Stencil(StencilSpec::GaussianBlur { sigma: s, mode }) => {
                    let mut next = vec![[0.0f32; 4]; cur.len()];
                    let sv = ImageViewF32::new(w, h, &cur).unwrap();
                    let mut dv = ImageViewF32Mut::new(w, h, &mut next).unwrap();
                    gaussian_blur(&sv, &mut dv, &full_mask, *s, *mode).unwrap();
                    cur = next;
                }
                other => panic!("unexpected stage: {other:?}"),
            }
        }
        assert_rel_close(&pipe_px, &cur, 1e-4, 2e-3, "Pipeline vs DagGraph(GaussianBlur)");

        // Verify backward halo planning: perturbing pixels strictly outside required_source_tiles
        // must not alter any output pixel inside the ROI.
        let rx = u32::from(fx) % w;
        let ry = u32::from(fy) % h;
        let rw = 1 + (u32::from(fw) % (w - rx).min(16));
        let rh = 1 + (u32::from(fh) % (h - ry).min(16));
        let roi_mask = from_rect(
            (w, h),
            RectU32::new(rx, ry, rw, rh).unwrap(),
            AlphaPrecision::U8,
            &budget,
        )
        .unwrap();
        let caps = DecodeCapabilities {
            seek_tier: SeekTier::TierATile2D,
            ..DecodeCapabilities::default()
        };
        let plan = compiled
            .plan_backward(&roi_mask, &caps, None, RangeCoalescer::default(), None, &budget)
            .unwrap();
        prop_assert_eq!(plan.stage_masks.len(), compiled.stages.len() + 1);
        prop_assert_eq!(
            plan.required_source_tiles.len() + plan.skipped_source_tiles,
            plan.total_source_tiles
        );

        if plan.skipped_source_tiles > 0 {
            let mut perturbed = src_px;
            for y in 0..h {
                let ty = y / MASK_TILE_EDGE;
                for x in 0..w {
                    let tx = x / MASK_TILE_EDGE;
                    if !plan.required_source_tiles.contains(&(tx, ty)) {
                        perturbed[(y as usize) * (w as usize) + (x as usize)] = [99.0, -99.0, 42.0, 0.0];
                    }
                }
            }
            let p_img = make_rgba_f32_image(w, h, &perturbed);
            let mut p2 = p_img.pipeline_with(&ctx);
            for op in &pre {
                p2 = p2.op(op.clone());
            }
            p2 = p2.gaussian_blur(sigma).border(BorderMode::Clamp);
            for op in &post {
                p2 = p2.op(op.clone());
            }
            let p2_px = p2.run().unwrap().to_rgba_f32().unwrap();
            for y in ry..ry + rh {
                for x in rx..rx + rw {
                    let idx = (y as usize) * (w as usize) + (x as usize);
                    for c in 0..4 {
                        prop_assert_eq!(
                            p2_px[idx][c].to_bits(),
                            pipe_px[idx][c].to_bits(),
                            "ROI pixel ({},{})[{}] depended on skipped tile!",
                            x,
                            y,
                            c
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn prop_pipeline_matches_stream_pipeline_multi_op_and_spatial(
        w in arb_odd_dim(65),
        h in arb_odd_dim(33),
        seed in any::<u64>(),
        pre in prop::collection::vec(arb_smooth_op(), 0..=4),
        sp_spec in arb_streamable_spatial(),
        post in prop::collection::vec(arb_smooth_op(), 0..=4),
        strip_extra in 0u32..=16,
    ) {
        let budget = ResourceBudget::default();
        let ctx = ImgContext::new(budget.clone()).unwrap().with_simd_enabled(false);
        let src_px = make_seeded_pixels(w, h, seed);
        let img = make_rgba_f32_image(w, h, &src_px);
        let spatial = sp_spec.resolve(w, h);

        let mut pipe = img.pipeline_with(&ctx);
        for op in &pre {
            pipe = pipe.op(op.clone());
        }
        if let Some(ref sp) = spatial {
            pipe = pipe.spatial(sp.clone());
        }
        for op in &post {
            pipe = pipe.op(op.clone());
        }
        let pipe_out = pipe.run().unwrap();
        let pipe_px = pipe_out.to_rgba_f32().unwrap();

        let halo_y = spatial.as_ref().map_or(0, |s| s.halo_radius().1);
        let strip_rows = halo_y.max(1) + strip_extra;
        let mut stream = StreamPipeline::new(budget.clone())
            .unwrap()
            .with_simd_enabled(false)
            .with_strip_rows(strip_rows)
            .with_pre_ops(OpChain::from_ops(pre).unwrap())
            .with_post_ops(OpChain::from_ops(post).unwrap());
        if let Some(sp) = spatial {
            stream = stream.with_spatial(StreamSpatial::Op(sp));
        }

        let mut dec = MemRowDecoder::new(&img);
        let mut sink = CollectorSink::default();
        let report = stream.execute_row_decoder(&mut dec, &mut sink).unwrap();
        let stream_out = sink.into_image();
        prop_assert_eq!(stream_out.dimensions(), pipe_out.dimensions());
        prop_assert_eq!(report.rows_processed, u64::from(pipe_out.height()));
        prop_assert_eq!(report.temp_disk_bytes, 0);
        let stream_px = stream_out.to_rgba_f32().unwrap();
        assert_rel_close(&stream_px, &pipe_px, 1e-4, 2e-3, "StreamPipeline vs Pipeline (F32)");
    }

    #[test]
    fn prop_pipeline_matches_stream_pipeline_exact_pointwise_formats(
        w in arb_odd_dim(33),
        h in arb_odd_dim(19),
        seed in any::<u64>(),
        ops in prop::collection::vec(arb_any_point_op(), 1..=6),
        fmt in prop::sample::select(vec![
            PixelFormat::GRAY8,
            PixelFormat::RGB8,
            PixelFormat::RGBA8,
            PixelFormat::RGBA16,
            PixelFormat::RGBA_F32,
        ]),
        strip_rows in 1u32..=17,
    ) {
        let budget = ResourceBudget::default();
        let ctx = ImgContext::new(budget.clone()).unwrap().with_simd_enabled(false);
        let src_px = make_seeded_pixels(w, h, seed);
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let img = DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &src_px).unwrap();

        let mut pipe = img.pipeline_with(&ctx);
        for op in &ops {
            pipe = pipe.op(op.clone());
        }
        let pipe_out = pipe.run().unwrap();

        let mut dec = MemRowDecoder::new(&img);
        let mut sink = CollectorSink::default();
        StreamPipeline::new(budget)
            .unwrap()
            .with_simd_enabled(false)
            .with_strip_rows(strip_rows)
            .with_opchain(OpChain::from_ops(ops).unwrap())
            .execute_row_decoder(&mut dec, &mut sink)
            .unwrap();
        let stream_out = sink.into_image();
        prop_assert_eq!(stream_out.dimensions(), pipe_out.dimensions());
        prop_assert_eq!(stream_out.data, pipe_out.data, "byte mismatch for {:?}", fmt);
    }
}
