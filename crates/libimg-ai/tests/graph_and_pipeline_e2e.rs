//! `TensorOp` / `VisionGraph` numerical oracle, determinism, budget, and
//! end-to-end synthetic-weight `.safetensors` pipeline tests.

use libimg_ai::{
    ARCFACE_112_SIZE, ARCFACE_112_TEMPLATE, AiTensor, BatchNormStats, ColorEncoding, Conv2dParams,
    CosineTopKOptions, CpuVisionBackend, FACE_CANDIDATE_FIELDS, FaceDetector, FaceDetectorConfig,
    FaceEmbedder, FaceHeadLayout, GraphFaceDetector, GraphFaceEmbedder, GraphImageEmbedder,
    GraphSegmenter, ImageEmbedder, ImageInput, ImagePreprocess, MAX_AI_WORKERS, ModelManifest,
    NmsConfig, Pool2dParams, SafeTensorEntry, Segmenter, SegmenterConfig, SimilarityAlign,
    SoftNmsMethod, TensorDType, TensorGraph, TensorId, TensorOp, TensorShape, TensorSpec,
    VisionGraph, VisionModelBackend, WeightStore, cosine_top_k_with_options, f32_to_bf16_bits,
    f32_to_f16_bits, fold_batch_norm, fold_batch_norm_into_conv, l2_norm_f32,
    serialize_safetensors, sha256_hex,
};
use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_hal::CpuBackend;
use libimg_ir::{ImageViewF32, TileState};

fn next_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn tensor(dims: &[usize], data: Vec<f32>) -> AiTensor {
    AiTensor::from_vec(TensorShape::new(dims.to_vec()).unwrap(), data).unwrap()
}

fn rand_tensor(dims: &[usize], rng: &mut u64, scale: f32) -> AiTensor {
    let shape = TensorShape::new(dims.to_vec()).unwrap();
    let data = (0..shape.numel()).map(|_| next_f32(rng) * scale).collect();
    AiTensor::from_vec(shape, data).unwrap()
}

fn f32_le_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run_single_op(op: TensorOp, weights: &WeightStore, inputs: &[AiTensor]) -> AiTensor {
    let mut g = VisionGraph::new();
    let mut ids = Vec::new();
    for i in 0..inputs.len() {
        ids.push(g.add_input(format!("in{i}")).unwrap());
    }
    let out = g.add_node("op", op, ids).unwrap();
    g.set_outputs(vec![out]).unwrap();
    let backend = CpuVisionBackend::new_safe()
        .with_max_workers(Some(1))
        .unwrap();
    let (mut outs, _) = backend
        .execute(&g, weights, inputs, &ResourceBudget::strict())
        .unwrap();
    outs.remove(0)
}

#[test]
fn tensor_ops_numerical_oracles_and_batchnorm_fold() {
    let budget = ResourceBudget::strict();

    // Conv2d (stride 1, pad 1, bias) & (stride 2, dilation 2, pad 1) against naive f64 ref.
    let mut rng = 0x7604_0001;
    let x = rand_tensor(&[2, 3, 7, 9], &mut rng, 1.0);
    let w = rand_tensor(&[4, 3, 3, 3], &mut rng, 0.5);
    let b = rand_tensor(&[4], &mut rng, 0.25);
    let mut ws = WeightStore::new();
    ws.insert("w", w.clone()).unwrap();
    ws.insert("b", b.clone()).unwrap();

    for params in [
        Conv2dParams {
            stride: [1, 1],
            padding: [1, 1],
            dilation: [1, 1],
        },
        Conv2dParams {
            stride: [2, 2],
            padding: [1, 2],
            dilation: [2, 2],
        },
    ] {
        let got = run_single_op(
            TensorOp::Conv2d {
                weight: "w".into(),
                bias: Some("b".into()),
                params,
            },
            &ws,
            std::slice::from_ref(&x),
        );
        let [oh, ow] = params.output_hw(7, 9, 3, 3).unwrap();
        assert_eq!(got.dims(), &[2, 4, oh, ow]);
        for n in 0..2 {
            for oc in 0..4 {
                for y in 0..oh {
                    for xx in 0..ow {
                        let mut acc = f64::from(b.as_slice()[oc]);
                        for ic in 0..3 {
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let iy = (y * params.stride[0] + ky * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    let ix = (xx * params.stride[1] + kx * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if (0..7).contains(&iy) && (0..9).contains(&ix) {
                                        let xv = x.as_slice()
                                            [((n * 3 + ic) * 7 + iy as usize) * 9 + ix as usize];
                                        let wv = w.as_slice()[((oc * 3 + ic) * 3 + ky) * 3 + kx];
                                        acc += f64::from(xv) * f64::from(wv);
                                    }
                                }
                            }
                        }
                        let gv = got.as_slice()[((n * 4 + oc) * oh + y) * ow + xx];
                        assert!((f64::from(gv) - acc).abs() < 1e-5);
                    }
                }
            }
        }
    }

    // BatchNorm fold into Conv2d matches Conv2d -> FoldedBatchNorm.
    let stats = BatchNormStats {
        gamma: &[1.2, -0.5, 0.8, 2.0],
        beta: &[0.1, 0.3, -0.4, 0.0],
        running_mean: &[0.2, -0.1, 0.5, 0.0],
        running_var: &[0.5, 1.5, 0.25, 0.0],
        eps: 1e-5,
    };
    let (sc, sh) = fold_batch_norm(stats).unwrap();
    let (fw, fb) = fold_batch_norm_into_conv(&w, Some(&b), stats, &budget).unwrap();
    ws.insert("sc", tensor(&[4], sc)).unwrap();
    ws.insert("sh", tensor(&[4], sh)).unwrap();
    ws.insert("fw", fw).unwrap();
    ws.insert("fb", fb).unwrap();
    let p1 = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
    };
    let c_out = run_single_op(
        TensorOp::Conv2d {
            weight: "w".into(),
            bias: Some("b".into()),
            params: p1,
        },
        &ws,
        std::slice::from_ref(&x),
    );
    let bn_out = run_single_op(
        TensorOp::FoldedBatchNorm {
            scale: "sc".into(),
            shift: "sh".into(),
        },
        &ws,
        &[c_out],
    );
    let fused_out = run_single_op(
        TensorOp::Conv2d {
            weight: "fw".into(),
            bias: Some("fb".into()),
            params: p1,
        },
        &ws,
        std::slice::from_ref(&x),
    );
    for (&a, &f) in bn_out.as_slice().iter().zip(fused_out.as_slice()) {
        let tol = 1e-4 * (1.0 + a.abs());
        assert!((a - f).abs() <= tol, "BN fold mismatch {a} vs {f}");
    }
    assert!(
        fold_batch_norm(BatchNormStats {
            running_var: &[1.0, -0.1, 1.0, 1.0],
            ..stats
        })
        .is_err()
    );
    assert!(fold_batch_norm(BatchNormStats { eps: 0.0, ..stats }).is_err());

    // DepthwiseConv2d
    let dw_x = tensor(&[1, 2, 3, 3], (1..=18).map(|i| i as f32).collect());
    let dw_w = tensor(&[2, 1, 2, 2], vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
    ws.insert("dw_w", dw_w).unwrap();
    let dw_out = run_single_op(
        TensorOp::DepthwiseConv2d {
            weight: "dw_w".into(),
            bias: None,
            params: Conv2dParams::default(),
        },
        &ws,
        &[dw_x],
    );
    assert_eq!(dw_out.dims(), &[1, 2, 2, 2]);
    assert_eq!(
        dw_out.as_slice(),
        &[6.0, 8.0, 12.0, 14.0, 24.0, 26.0, 30.0, 32.0]
    );

    // Linear (3D input) & MatMul (2D and batched 3D)
    ws.insert("lw", tensor(&[2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.0, 1.0]))
        .unwrap();
    ws.insert("lb", tensor(&[2], vec![0.5, -0.5])).unwrap();
    let lin = run_single_op(
        TensorOp::Linear {
            weight: "lw".into(),
            bias: Some("lb".into()),
        },
        &ws,
        &[tensor(&[1, 2, 3], vec![1.0, 0.0, 2.0, 0.0, 1.0, -1.0])],
    );
    assert_eq!(lin.dims(), &[1, 2, 2]);
    assert_eq!(lin.as_slice(), &[7.5, 0.5, -0.5, -1.5]);

    let mm2 = run_single_op(
        TensorOp::MatMul,
        &ws,
        &[
            tensor(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            tensor(&[3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
        ],
    );
    assert_eq!(mm2.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
    let mm3 = run_single_op(
        TensorOp::MatMul,
        &ws,
        &[
            tensor(&[2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]),
            tensor(&[2, 2, 1], vec![5.0, 6.0, 7.0, 8.0]),
        ],
    );
    assert_eq!(mm3.dims(), &[2, 1, 1]);
    assert_eq!(mm3.as_slice(), &[17.0, 53.0]);

    // LayerNorm with large constant offset (1e6) and constant row.
    ws.insert("ln_w", tensor(&[4], vec![2.0, 2.0, 2.0, 2.0]))
        .unwrap();
    ws.insert("ln_b", tensor(&[4], vec![1.0, 1.0, 1.0, 1.0]))
        .unwrap();
    let ln = run_single_op(
        TensorOp::LayerNorm {
            weight: Some("ln_w".into()),
            bias: Some("ln_b".into()),
            eps: 1e-5,
        },
        &ws,
        &[tensor(
            &[2, 4],
            vec![
                1e6 - 1.0,
                1e6 + 1.0,
                1e6 - 1.0,
                1e6 + 1.0,
                5.0,
                5.0,
                5.0,
                5.0,
            ],
        )],
    );
    assert!((ln.as_slice()[0] - (-1.0)).abs() < 1e-4);
    assert!((ln.as_slice()[1] - 3.0).abs() < 1e-4);
    assert_eq!(&ln.as_slice()[4..], &[1.0, 1.0, 1.0, 1.0]);

    // Activations: ReLU, SiLU, GELU.
    let relu = run_single_op(
        TensorOp::ReLU,
        &ws,
        &[tensor(&[4], vec![-2.0, -0.0, 3.5, f32::NAN])],
    );
    assert_eq!(relu.as_slice()[0], 0.0);
    assert_eq!(relu.as_slice()[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(relu.as_slice()[2], 3.5);
    assert!(relu.as_slice()[3].is_nan());

    let silu = run_single_op(
        TensorOp::SiLU,
        &ws,
        &[tensor(
            &[5],
            vec![0.0, -1000.0, 1000.0, f32::NEG_INFINITY, f32::NAN],
        )],
    );
    assert_eq!(silu.as_slice()[0], 0.0);
    assert_eq!(silu.as_slice()[1], 0.0);
    assert_eq!(silu.as_slice()[2], 1000.0);
    assert_eq!(silu.as_slice()[3], 0.0);
    assert!(silu.as_slice()[4].is_nan());

    let gelu = run_single_op(
        TensorOp::GELU,
        &ws,
        &[tensor(&[5], vec![0.0, 1.0, -1e20, 1e20, f32::NAN])],
    );
    assert_eq!(gelu.as_slice()[0], 0.0);
    assert!((gelu.as_slice()[1] - 0.841_192).abs() < 1e-5);
    assert_eq!(gelu.as_slice()[2], 0.0);
    assert_eq!(gelu.as_slice()[3], 1e20);
    assert!(gelu.as_slice()[4].is_nan());

    // MaxPool2d (negative values + padding), UpsampleNearest2x, GlobalAvgPool.
    let mp = run_single_op(
        TensorOp::MaxPool2d {
            params: Pool2dParams {
                kernel: [2, 2],
                stride: [2, 2],
                padding: [0, 0],
            },
        },
        &ws,
        &[tensor(
            &[1, 1, 2, 4],
            vec![-5.0, -2.0, -9.0, -4.0, -3.0, -8.0, -1.0, -7.0],
        )],
    );
    assert_eq!(mp.as_slice(), &[-2.0, -1.0]);
    assert!(
        Pool2dParams {
            kernel: [2, 2],
            stride: [1, 1],
            padding: [2, 0]
        }
        .validate()
        .is_err()
    );

    let up = run_single_op(
        TensorOp::UpsampleNearest2x,
        &ws,
        &[tensor(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0])],
    );
    assert_eq!(up.dims(), &[1, 1, 4, 4]);
    assert_eq!(
        up.as_slice(),
        &[
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0
        ]
    );

    let gap_keep = run_single_op(
        TensorOp::GlobalAvgPool { keepdims: true },
        &ws,
        std::slice::from_ref(&up),
    );
    assert_eq!(gap_keep.dims(), &[1, 1, 1, 1]);
    assert_eq!(gap_keep.as_slice(), &[2.5]);
    let gap_flat = run_single_op(TensorOp::GlobalAvgPool { keepdims: false }, &ws, &[up]);
    assert_eq!(gap_flat.dims(), &[1, 1]);
    assert_eq!(gap_flat.as_slice(), &[2.5]);

    // Softmax (shift invariance along axis 1 of [1, 3, 2]).
    let sm = run_single_op(
        TensorOp::Softmax { axis: 1 },
        &ws,
        &[tensor(
            &[1, 3, 2],
            vec![1000.0, -1000.0, 1000.0, -1000.0, 1000.0, -1000.0],
        )],
    );
    for &v in sm.as_slice() {
        assert!((v - 1.0 / 3.0).abs() < 1e-6);
    }

    // Add & Concat.
    let add = run_single_op(
        TensorOp::Add,
        &ws,
        &[
            tensor(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            tensor(&[2, 2], vec![10.0, -1.0, 0.5, 2.0]),
        ],
    );
    assert_eq!(add.as_slice(), &[11.0, 1.0, 3.5, 6.0]);
    let cat = run_single_op(
        TensorOp::Concat { axis: 1 },
        &ws,
        &[
            tensor(&[2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]),
            tensor(&[2, 2, 2], vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]),
        ],
    );
    assert_eq!(cat.dims(), &[2, 3, 2]);
    assert_eq!(
        cat.as_slice(),
        &[
            1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0
        ]
    );
}

#[test]
fn graph_validation_budget_release_and_1t_vs_12t_determinism() {
    let ws_empty = WeightStore::new();
    let mut bad = TensorGraph::new();
    let i0 = bad.add_input("x").unwrap();
    assert!(bad.add_input("x").is_err());
    assert!(
        bad.add_node("fwd", TensorOp::ReLU, vec![TensorId(1)])
            .is_err()
    );
    let n0 = bad.add_node("r", TensorOp::ReLU, vec![i0]).unwrap();
    assert!(bad.add_input("late").is_err());
    assert!(bad.set_outputs(vec![]).is_err());
    assert!(bad.set_outputs(vec![TensorId(9)]).is_err());
    bad.set_outputs(vec![n0, n0, i0]).unwrap();
    let (outs, _) = CpuVisionBackend::new_safe()
        .execute(
            &bad,
            &ws_empty,
            &[tensor(&[2], vec![-1.0, 2.0])],
            &ResourceBudget::strict(),
        )
        .unwrap();
    assert_eq!(outs[0].as_slice(), &[0.0, 2.0]);
    assert_eq!(outs[1].as_slice(), &[0.0, 2.0]);
    assert_eq!(outs[2].as_slice(), &[-1.0, 2.0]);

    // Worker cap validation & CpuBackend mirroring.
    assert!(
        CpuVisionBackend::new_safe()
            .with_max_workers(Some(0))
            .is_err()
    );
    let clamped = CpuVisionBackend::new_safe()
        .with_max_workers(Some(64))
        .unwrap();
    assert_eq!(clamped.max_workers(), Some(MAX_AI_WORKERS));
    let hal_safe = CpuBackend::new();
    assert!(!CpuVisionBackend::from_cpu_backend(&hal_safe).simd_enabled());
    let hal_simd = CpuBackend::new_simd();
    let from_hal = CpuVisionBackend::from_cpu_backend(&hal_simd);
    assert_eq!(
        from_hal.simd_enabled(),
        hal_simd.simd_enabled() && libimg_ai::simd_compiled()
    );

    // Dead-activation release & 1T vs 12T + safe vs SIMD 0-ULP determinism on 160x160.
    let mut rng = 0xdead_beef_2701;
    let mut ws = WeightStore::new();
    ws.insert("c1_w", rand_tensor(&[16, 3, 3, 3], &mut rng, 0.2))
        .unwrap();
    ws.insert("c1_b", rand_tensor(&[16], &mut rng, 0.05))
        .unwrap();
    ws.insert("bn_s", rand_tensor(&[16], &mut rng, 0.5))
        .unwrap();
    ws.insert("bn_b", rand_tensor(&[16], &mut rng, 0.1))
        .unwrap();
    ws.insert("dw_w", rand_tensor(&[16, 1, 3, 3], &mut rng, 0.2))
        .unwrap();
    ws.insert("pw_w", rand_tensor(&[16, 16, 1, 1], &mut rng, 0.2))
        .unwrap();
    ws.insert("ln_w", rand_tensor(&[16], &mut rng, 1.0))
        .unwrap();
    ws.insert("fc_w", rand_tensor(&[512, 16], &mut rng, 0.2))
        .unwrap();
    ws.insert("fc_b", rand_tensor(&[512], &mut rng, 0.05))
        .unwrap();

    let mut g = VisionGraph::new();
    let inp = g.add_input("image").unwrap();
    let c1 = g
        .add_node(
            "c1",
            TensorOp::Conv2d {
                weight: "c1_w".into(),
                bias: Some("c1_b".into()),
                params: Conv2dParams {
                    stride: [1, 1],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![inp],
        )
        .unwrap();
    let bn = g
        .add_node(
            "bn",
            TensorOp::FoldedBatchNorm {
                scale: "bn_s".into(),
                shift: "bn_b".into(),
            },
            vec![c1],
        )
        .unwrap();
    let act = g.add_node("silu", TensorOp::SiLU, vec![bn]).unwrap();
    let dw = g
        .add_node(
            "dw",
            TensorOp::DepthwiseConv2d {
                weight: "dw_w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [1, 1],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![act],
        )
        .unwrap();
    let pw = g
        .add_node(
            "pw",
            TensorOp::Conv2d {
                weight: "pw_w".into(),
                bias: None,
                params: Conv2dParams::default(),
            },
            vec![dw],
        )
        .unwrap();
    let res = g.add_node("add", TensorOp::Add, vec![act, pw]).unwrap();
    let pool = g
        .add_node(
            "pool",
            TensorOp::MaxPool2d {
                params: Pool2dParams {
                    kernel: [2, 2],
                    stride: [2, 2],
                    padding: [0, 0],
                },
            },
            vec![res],
        )
        .unwrap();
    let gap = g
        .add_node(
            "gap",
            TensorOp::GlobalAvgPool { keepdims: false },
            vec![pool],
        )
        .unwrap();
    let ln = g
        .add_node(
            "ln",
            TensorOp::LayerNorm {
                weight: Some("ln_w".into()),
                bias: None,
                eps: 1e-5,
            },
            vec![gap],
        )
        .unwrap();
    let fc = g
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "fc_w".into(),
                bias: Some("fc_b".into()),
            },
            vec![ln],
        )
        .unwrap();
    g.set_outputs(vec![fc]).unwrap();

    let x = rand_tensor(&[1, 3, 160, 160], &mut rng, 1.0);
    let budget = ResourceBudget::strict();
    let (out_1t, stats_1t) = CpuVisionBackend::new_safe()
        .with_max_workers(Some(1))
        .unwrap()
        .execute(&g, &ws, std::slice::from_ref(&x), &budget)
        .unwrap();
    assert_eq!(stats_1t.max_workers_used, 1);
    assert_eq!(stats_1t.nodes_executed, 10);
    assert!(
        stats_1t.peak_live_bytes < stats_1t.total_bytes,
        "dead activations must be released: peak={} total={}",
        stats_1t.peak_live_bytes,
        stats_1t.total_bytes
    );

    for (simd, workers) in [(false, 12), (true, 1), (true, 12), (true, 64)] {
        let be = CpuVisionBackend::new_safe()
            .with_simd_enabled(simd)
            .with_max_workers(Some(workers))
            .unwrap();
        let (out, stats) = be
            .execute(&g, &ws, std::slice::from_ref(&x), &budget)
            .unwrap();
        assert!(stats.max_workers_used <= MAX_AI_WORKERS);
        assert_eq!(stats.peak_live_bytes, stats_1t.peak_live_bytes);
        for (a, b) in out[0].as_slice().iter().zip(out_1t[0].as_slice()) {
            assert_eq!(a.to_bits(), b.to_bits(), "simd={simd} workers={workers}");
        }
    }

    // Tight max_live_bytes fails closed before finishing.
    let mut tight = ResourceBudget::strict();
    tight.max_live_bytes = 1024 * 1024; // < 16 * 160 * 160 * 4 = 1.63 MB
    assert!(matches!(
        CpuVisionBackend::new_safe().execute(&g, &ws, &[x], &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
}

#[test]
fn e2e_safetensors_face_detect_align_embed_cosine_top_k() {
    let budget = ResourceBudget::strict();
    let (img_w, img_h) = (320u32, 240u32);

    // Paint a synthetic face in canonical 112x112 coordinates, transformed by a
    // known similarity transform (scale 1.2, angle 0.35 rad, center (170, 120))
    // onto a 320x240 image.
    let paint_face = |palette: [f32; 3], scale: f64, theta: f64, cx: f64, cy: f64| {
        let (st, ct) = theta.sin_cos();
        let mut pixels = vec![[0.05f32, 0.05, 0.05, 1.0]; (img_w * img_h) as usize];
        for y in 0..img_h {
            for x in 0..img_w {
                let dx = f64::from(x) - cx;
                let dy = f64::from(y) - cy;
                let u = (ct * dx + st * dy) / scale + 56.0;
                let v = (-st * dx + ct * dy) / scale + 56.0;
                if (0.0..112.0).contains(&u) && (0.0..112.0).contains(&v) {
                    let fx = (u / 112.0) as f32;
                    let fy = (v / 112.0) as f32;
                    pixels[(y * img_w + x) as usize] = [
                        palette[0] * (0.4 + 0.6 * fx),
                        palette[1] * (0.4 + 0.6 * fy),
                        palette[2] * (1.0 - 0.5 * fx),
                        1.0,
                    ];
                }
            }
        }
        let tpl = ARCFACE_112_TEMPLATE.to_f64_array();
        let mut lm_norm = [[0.0f32; 2]; 5];
        for i in 0..5 {
            let du = tpl[i][0] - 56.0;
            let dv = tpl[i][1] - 56.0;
            let sx = scale * (ct * du - st * dv) + cx;
            let sy = scale * (st * du + ct * dv) + cy;
            lm_norm[i] = [
                (sx / f64::from(img_w)) as f32,
                (sy / f64::from(img_h)) as f32,
            ];
        }
        (pixels, lm_norm)
    };

    let (query_px, query_lm_src) = paint_face([0.9, 0.2, 0.1], 1.2, 0.35, 170.0, 120.0);
    let query_view = ImageViewF32::new(img_w, img_h, &query_px).unwrap();
    let query_in = ImageInput::from_view(query_view, ColorEncoding::SrgbRgb);

    // Build a synthetic FaceDetector (.safetensors, GridNchw [1, 15, 2, 2]) whose
    // 4 cells all emit the same face box/landmarks in letterboxed 64x64 tensor
    // space with score modulated by input brightness -> NMS collapses 4 -> 1!
    let det_pp = ImagePreprocess::letterbox(64, 64, [0.0; 3]);
    let (_, det_tf) = det_pp.apply(&query_in, &budget).unwrap();
    let tl = det_tf.map_point_from_source_norm(0.3, 0.2);
    let br = det_tf.map_point_from_source_norm(0.75, 0.8);
    let mut det_bias = [0.0f32; FACE_CANDIDATE_FIELDS];
    det_bias[0] = 2.0; // logit -> sigmoid ~ 0.88
    det_bias[1] = tl[0];
    det_bias[2] = tl[1];
    det_bias[3] = br[0] - tl[0];
    det_bias[4] = br[1] - tl[1];
    for (i, [lx, ly]) in query_lm_src.into_iter().enumerate() {
        let p = det_tf.map_point_from_source_norm(lx, ly);
        det_bias[5 + 2 * i] = p[0];
        det_bias[5 + 2 * i + 1] = p[1];
    }
    let mut det_w = vec![0.0f32; FACE_CANDIDATE_FIELDS * 3];
    det_w[0] = 1.0; // modulate score channel slightly with red brightness
    let s_dw = TensorShape::new(vec![FACE_CANDIDATE_FIELDS, 3, 1, 1]).unwrap();
    let s_db = TensorShape::new(vec![FACE_CANDIDATE_FIELDS]).unwrap();
    let dw_b = f32_le_bytes(&det_w);
    let db_b = f32_le_bytes(&det_bias);
    let det_st = serialize_safetensors(
        &[
            SafeTensorEntry {
                name: "head.w",
                dtype: TensorDType::F32,
                shape: &s_dw,
                bytes: &dw_b,
            },
            SafeTensorEntry {
                name: "head.b",
                dtype: TensorDType::F32,
                shape: &s_db,
                bytes: &db_b,
            },
        ],
        None,
        &budget,
    )
    .unwrap();
    let det_manifest = ModelManifest::new(
        "synth-face-det",
        sha256_hex(&det_st),
        ColorEncoding::SrgbRgb,
        vec![TensorSpec::new(
            "image",
            TensorShape::new(vec![1, 3, 64, 64]).unwrap(),
            TensorDType::F32,
        )],
        vec![TensorSpec::new(
            "head",
            TensorShape::new(vec![1, 15, 2, 2]).unwrap(),
            TensorDType::F32,
        )],
    )
    .unwrap();
    let det_weights =
        WeightStore::from_safetensors_bytes_verified(&det_st, &det_manifest, &budget).unwrap();
    let mut det_graph = VisionGraph::new();
    let di = det_graph.add_input("image").unwrap();
    let dp = det_graph
        .add_node(
            "pool",
            TensorOp::MaxPool2d {
                params: Pool2dParams {
                    kernel: [32, 32],
                    stride: [32, 32],
                    padding: [0, 0],
                },
            },
            vec![di],
        )
        .unwrap();
    let dh = det_graph
        .add_node(
            "head",
            TensorOp::Conv2d {
                weight: "head.w".into(),
                bias: Some("head.b".into()),
                params: Conv2dParams::default(),
            },
            vec![dp],
        )
        .unwrap();
    det_graph.set_outputs(vec![dh]).unwrap();

    let detector = GraphFaceDetector::new(
        CpuVisionBackend::new_simd(),
        det_graph,
        det_weights,
        FaceDetectorConfig {
            preprocess: det_pp,
            head_layout: FaceHeadLayout::GridNchw,
            score_is_logit: true,
            nms: NmsConfig {
                iou_threshold: 0.45,
                score_threshold: 0.5,
                max_detections: 10,
                class_agnostic: false,
            },
            soft_nms: None,
        },
        Some(det_manifest),
    )
    .unwrap();

    let dets = detector.detect_faces(&query_in, &budget).unwrap();
    assert_eq!(
        dets.len(),
        1,
        "NMS must collapse 4 overlapping grid cells to 1"
    );
    let det = dets[0];
    assert!(det.score > 0.88 && det.score <= 1.0);
    assert!((det.rect.x - 0.3).abs() < 1e-5);
    assert!((det.rect.y - 0.2).abs() < 1e-5);
    assert!((det.rect.w - 0.45).abs() < 1e-5);
    assert!((det.rect.h - 0.6).abs() < 1e-5);
    let det_lm = det.landmarks.unwrap();

    // Align detected face to canonical 112x112 via 5-point Umeyama.
    let aligner = SimilarityAlign::arcface_112();
    let q_crop = aligner
        .warp_norm_rgba_f32(&query_in.view, &det_lm, &budget)
        .unwrap();
    assert_eq!(
        (q_crop.width, q_crop.height),
        (ARCFACE_112_SIZE, ARCFACE_112_SIZE)
    );

    // Build a synthetic 512-d FaceEmbedder stored with mixed F16/BF16/F32 weights.
    let mut rng = 0xface_0512;
    let c_w: Vec<u8> = (0..8 * 3 * 3 * 3)
        .flat_map(|_| f32_to_f16_bits(next_f32(&mut rng) * 0.5).to_le_bytes())
        .collect();
    let dw_w: Vec<u8> = (0..8 * 3 * 3)
        .flat_map(|_| f32_to_bf16_bits(next_f32(&mut rng) * 0.5).to_le_bytes())
        .collect();
    let fc_w_vals: Vec<f32> = (0..512 * 8).map(|_| next_f32(&mut rng) * 0.5).collect();
    let fc_w = f32_le_bytes(&fc_w_vals);
    let sc_w = TensorShape::new(vec![8, 3, 3, 3]).unwrap();
    let sdw_w = TensorShape::new(vec![8, 1, 3, 3]).unwrap();
    let sfc_w = TensorShape::new(vec![512, 8]).unwrap();
    let emb_st = serialize_safetensors(
        &[
            SafeTensorEntry {
                name: "conv.w",
                dtype: TensorDType::F16,
                shape: &sc_w,
                bytes: &c_w,
            },
            SafeTensorEntry {
                name: "dw.w",
                dtype: TensorDType::BF16,
                shape: &sdw_w,
                bytes: &dw_w,
            },
            SafeTensorEntry {
                name: "fc.w",
                dtype: TensorDType::F32,
                shape: &sfc_w,
                bytes: &fc_w,
            },
        ],
        None,
        &budget,
    )
    .unwrap();
    let emb_manifest = ModelManifest::new(
        "synth-arcface-512",
        sha256_hex(&emb_st),
        ColorEncoding::SrgbRgb,
        vec![TensorSpec::new(
            "face",
            TensorShape::new(vec![1, 3, 112, 112]).unwrap(),
            TensorDType::F32,
        )],
        vec![TensorSpec::new(
            "emb",
            TensorShape::new(vec![1, 512]).unwrap(),
            TensorDType::F32,
        )],
    )
    .unwrap();
    let emb_weights =
        WeightStore::from_safetensors_bytes_verified(&emb_st, &emb_manifest, &budget).unwrap();
    let mut emb_graph = VisionGraph::new();
    let ei = emb_graph.add_input("face").unwrap();
    let ec = emb_graph
        .add_node(
            "conv",
            TensorOp::Conv2d {
                weight: "conv.w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [2, 2],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![ei],
        )
        .unwrap();
    let ea = emb_graph.add_node("act", TensorOp::SiLU, vec![ec]).unwrap();
    let ed = emb_graph
        .add_node(
            "dw",
            TensorOp::DepthwiseConv2d {
                weight: "dw.w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [2, 2],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![ea],
        )
        .unwrap();
    let eg = emb_graph
        .add_node("gap", TensorOp::GlobalAvgPool { keepdims: false }, vec![ed])
        .unwrap();
    let ef = emb_graph
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "fc.w".into(),
                bias: None,
            },
            vec![eg],
        )
        .unwrap();
    emb_graph.set_outputs(vec![ef]).unwrap();

    let embedder = GraphFaceEmbedder::new(
        CpuVisionBackend::new_simd()
            .with_max_workers(Some(4))
            .unwrap(),
        emb_graph,
        emb_weights,
        ImagePreprocess::letterbox(112, 112, [0.0; 3]).with_normalize([0.5; 3], [0.5; 3]),
        512,
        Some(emb_manifest),
    )
    .unwrap();

    let q_emb = embedder
        .embed_face(
            &ImageInput::from_view(q_crop.as_view().unwrap(), ColorEncoding::SrgbRgb),
            &budget,
        )
        .unwrap();
    assert_eq!(q_emb.len(), 512);
    assert!((l2_norm_f32(&q_emb).unwrap() - 1.0).abs() < 1e-6);

    // Gallery: 3 distinct distractors + the SAME face at a DIFFERENT rotation/scale/position (index 2).
    let gallery_specs = [
        ([0.1, 0.9, 0.2], 1.0, 0.0, 160.0, 120.0),
        ([0.1, 0.2, 0.9], 1.1, -0.2, 150.0, 115.0),
        ([0.9, 0.2, 0.1], 1.0, -0.5, 140.0, 125.0), // matching face!
        ([0.2, 0.8, 0.8], 1.25, 0.15, 165.0, 120.0),
    ];
    let mut gallery = Vec::with_capacity(4 * 512);
    for (pal, sc, th, cx, cy) in gallery_specs {
        let (px, lm) = paint_face(pal, sc, th, cx, cy);
        let v = ImageViewF32::new(img_w, img_h, &px).unwrap();
        let c = aligner
            .warp_norm_rgba_f32(&v, &libimg_ai::FaceLandmarks5::from_array(lm), &budget)
            .unwrap();
        let e = embedder
            .embed_face(
                &ImageInput::from_view(c.as_view().unwrap(), ColorEncoding::SrgbRgb),
                &budget,
            )
            .unwrap();
        gallery.extend_from_slice(&e);
    }

    let top_simd = cosine_top_k_with_options(
        &q_emb,
        &gallery,
        4,
        CosineTopKOptions::pre_normalized_simd(),
    )
    .unwrap();
    let top_safe =
        cosine_top_k_with_options(&q_emb, &gallery, 4, CosineTopKOptions::default()).unwrap();
    assert_eq!(top_simd, top_safe);
    assert_eq!(
        top_simd[0].index, 2,
        "aligned rotated/scaled match must rank #0: {top_simd:?}"
    );
    assert!(
        top_simd[0].score > 0.99,
        "expected >0.99 similarity, got {}",
        top_simd[0].score
    );
    assert!(top_simd[0].score > top_simd[1].score + 0.1);
}

#[test]
fn e2e_image_embedder_batch_segmenter_and_flat_soft_nms_detector() {
    let budget = ResourceBudget::strict();

    // ImageEmbedder: single vs batch bit-exact parity + L2 norm.
    let mut rng = 0x0011_2233;
    let mut ws = WeightStore::new();
    ws.insert("fc.w", rand_tensor(&[64, 3], &mut rng, 0.5))
        .unwrap();
    let mut g = VisionGraph::new();
    let i = g.add_input("img").unwrap();
    let gap = g
        .add_node("gap", TensorOp::GlobalAvgPool { keepdims: false }, vec![i])
        .unwrap();
    let fc = g
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "fc.w".into(),
                bias: None,
            },
            vec![gap],
        )
        .unwrap();
    g.set_outputs(vec![fc]).unwrap();

    let img_emb = GraphImageEmbedder::new(
        CpuVisionBackend::new_simd(),
        g,
        ws,
        ImagePreprocess::center_crop(16, 16),
        64,
        None,
    )
    .unwrap();
    let p_r = vec![[1.0f32, 0.0, 0.0, 1.0]; 32 * 16];
    let p_g = vec![[0.0f32, 1.0, 0.0, 1.0]; 16 * 32];
    let ir = ImageInput::from_rgba_f32(32, 16, &p_r, ColorEncoding::SrgbRgb).unwrap();
    let ig = ImageInput::from_rgba_f32(16, 32, &p_g, ColorEncoding::SrgbRgb).unwrap();
    let er = img_emb.embed_image(&ir, &budget).unwrap();
    let eg = img_emb.embed_image(&ig, &budget).unwrap();
    let batch = img_emb.embed_images(&[ir, ig], &budget).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0], er);
    assert_eq!(batch[1], eg);
    assert!((l2_norm_f32(&er).unwrap() - 1.0).abs() < 1e-6);

    // Segmenter: 192x64 (3 canonical 64x64 tiles: Empty, PartialAlpha, Full).
    let mut seg_ws = WeightStore::new();
    seg_ws
        .insert(
            "w",
            tensor(&[2, 3, 1, 1], vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        )
        .unwrap();
    let mut seg_g = VisionGraph::new();
    let si = seg_g.add_input("img").unwrap();
    let sc = seg_g
        .add_node(
            "c",
            TensorOp::Conv2d {
                weight: "w".into(),
                bias: None,
                params: Conv2dParams::default(),
            },
            vec![si],
        )
        .unwrap();
    seg_g.set_outputs(vec![sc]).unwrap();
    let seg = GraphSegmenter::new(
        CpuVisionBackend::new_safe(),
        seg_g,
        seg_ws,
        SegmenterConfig {
            preprocess: ImagePreprocess::letterbox(192, 64, [0.0; 3]),
            class_channel: 1,
            apply_sigmoid: false,
        },
        None,
    )
    .unwrap();
    let mut seg_px = vec![[0.0f32; 4]; 192 * 64];
    for y in 0..64 {
        for x in 0..192 {
            let v = if x < 64 {
                0.0
            } else if x < 128 {
                0.5
            } else {
                1.0
            };
            seg_px[y * 192 + x] = [v, 0.0, 0.0, 1.0];
        }
    }
    let mask = seg
        .segment_mask(
            &ImageInput::from_rgba_f32(192, 64, &seg_px, ColorEncoding::SrgbRgb).unwrap(),
            &budget,
        )
        .unwrap();
    assert_eq!((mask.width, mask.height), (192, 64));
    let sparse = mask.to_sparse_mask_u8(&budget).unwrap();
    assert_eq!(sparse.tile_tag(0, 0).state(), TileState::Empty);
    assert_eq!(sparse.tile_tag(1, 0).state(), TileState::PartialAlpha);
    assert_eq!(sparse.tile_tag(2, 0).state(), TileState::Full);

    // FlatCandidates detector with Soft-NMS (GlobalAvgPool -> Linear [1, 15]).
    let mut fd_ws = WeightStore::new();
    fd_ws.insert("w", tensor(&[15, 3], vec![0.0; 45])).unwrap();
    fd_ws
        .insert(
            "b",
            tensor(
                &[15],
                vec![
                    0.9, 0.1, 0.1, 0.5, 0.5, 0.2, 0.2, 0.4, 0.2, 0.3, 0.3, 0.2, 0.4, 0.4, 0.4,
                ],
            ),
        )
        .unwrap();
    let mut fd_g = VisionGraph::new();
    let fi = fd_g.add_input("img").unwrap();
    let fg = fd_g
        .add_node("gap", TensorOp::GlobalAvgPool { keepdims: false }, vec![fi])
        .unwrap();
    let fl = fd_g
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "w".into(),
                bias: Some("b".into()),
            },
            vec![fg],
        )
        .unwrap();
    fd_g.set_outputs(vec![fl]).unwrap();
    let fd = GraphFaceDetector::new(
        CpuVisionBackend::new_safe(),
        fd_g,
        fd_ws,
        FaceDetectorConfig {
            preprocess: ImagePreprocess::letterbox(8, 8, [0.0; 3]),
            head_layout: FaceHeadLayout::FlatCandidates,
            score_is_logit: false,
            nms: NmsConfig::default(),
            soft_nms: Some(SoftNmsMethod::Gaussian { sigma: 0.5 }),
        },
        None,
    )
    .unwrap();
    let one = [[0.5f32; 4]];
    let dets = fd
        .detect_faces(
            &ImageInput::from_rgba_f32(1, 1, &one, ColorEncoding::SrgbRgb).unwrap(),
            &budget,
        )
        .unwrap();
    assert_eq!(dets.len(), 1);
    assert_eq!(dets[0].score, 0.9);
}

#[test]
fn tensor_op_activation_serde_names_and_fold_bn_guards() {
    // P2-3: activation variants serialize as canonical lowercase snake_case,
    // not "re_l_u" / "si_l_u" / "g_e_l_u".
    for (op, expected) in [
        (TensorOp::ReLU, r#"{"op":"relu"}"#),
        (TensorOp::SiLU, r#"{"op":"silu"}"#),
        (TensorOp::GELU, r#"{"op":"gelu"}"#),
    ] {
        let json = serde_json::to_string(&op).unwrap();
        assert_eq!(json, expected);
        let rt: TensorOp = serde_json::from_str(&json).unwrap();
        assert_eq!(rt, op);
    }

    // P2-1: fold_batch_norm_into_conv does not overflow `cin * kh * kw` when a
    // weight dimension is zero (and rejects zero-channel BatchNorm).
    let zero_cout = AiTensor::from_vec(
        TensorShape::new(vec![0, usize::MAX, 2, 1]).unwrap(),
        Vec::new(),
    )
    .unwrap();
    let empty_stats = BatchNormStats {
        gamma: &[],
        beta: &[],
        running_mean: &[],
        running_var: &[],
        eps: 1e-5,
    };
    assert!(
        fold_batch_norm_into_conv(&zero_cout, None, empty_stats, &ResourceBudget::default())
            .is_err()
    );
    let zero_cin = AiTensor::from_vec(
        TensorShape::new(vec![1, 0, usize::MAX, 2]).unwrap(),
        Vec::new(),
    )
    .unwrap();
    let one_stats = BatchNormStats {
        gamma: &[1.0],
        beta: &[0.25],
        running_mean: &[0.0],
        running_var: &[1.0],
        eps: 1e-5,
    };
    let (fw, fb) =
        fold_batch_norm_into_conv(&zero_cin, None, one_stats, &ResourceBudget::default()).unwrap();
    assert_eq!(fw.numel(), 0);
    assert_eq!(fb.as_slice(), &[0.25]);

    // P3-2c: fold_batch_norm_into_conv checks out_w + out_b cumulatively.
    let w = AiTensor::from_vec(TensorShape::new(vec![4, 1, 1, 1]).unwrap(), vec![1.0; 4]).unwrap();
    let ones = [1.0f32; 4];
    let zeros = [0.0f32; 4];
    let stats = BatchNormStats {
        gamma: &ones,
        beta: &zeros,
        running_mean: &zeros,
        running_var: &ones,
        eps: 1e-5,
    };
    let mut tight = ResourceBudget {
        max_chunk_bytes: 16,
        max_live_bytes: 24, // fits 16 B out_w or 16 B out_b alone, not 32 B together
        max_total_bytes: 24,
        ..ResourceBudget::default()
    };
    assert!(fold_batch_norm_into_conv(&w, None, stats, &tight).is_err());
    tight.max_live_bytes = 32;
    tight.max_total_bytes = 32;
    assert!(fold_batch_norm_into_conv(&w, None, stats, &tight).is_ok());
}
