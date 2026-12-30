#![forbid(unsafe_code)]
#![cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]

//! Live Vulkan/Lavapipe CPU-vs-GPU numerical parity (`<= 1e-4`), edge-case,
//! weight-cache, budget, and end-to-end pipeline tests for `WgpuVisionBackend`.

use std::sync::Arc;

use libimg_ai::{
    ARCFACE_112_SIZE, ARCFACE_112_TEMPLATE, AiTensor, BatchNormStats, ColorEncoding, Conv2dParams,
    CosineTopKOptions, CpuVisionBackend, FACE_CANDIDATE_FIELDS, FaceDetector, FaceDetectorConfig,
    FaceEmbedder, FaceHeadLayout, FaceLandmarks5, GraphFaceDetector, GraphFaceEmbedder,
    GraphImageEmbedder, GraphSegmenter, ImageEmbedder, ImageInput, ImagePreprocess, ModelManifest,
    NmsConfig, Pool2dParams, SafeTensorEntry, Segmenter, SegmenterConfig, SimilarityAlign,
    TensorDType, TensorOp, TensorShape, TensorSpec, VectorNorm, VisionGraph, VisionModelBackend,
    WeightStore, WgpuVisionBackend, WgpuWarpNorm, cosine_dot_f32_batch_safe,
    cosine_top_k_with_options, fold_batch_norm, l2_norm_f32, l2_normalize, serialize_safetensors,
    sha256_hex,
};
use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_ir::ImageViewF32;
use libimg_ops::BorderMode;
use libimg_wgpu::{GpuStagingMode, GpuTuning, WgpuBackend};

const TOL: f32 = 1.0e-4;

fn acquire_wgpu_backend() -> Option<Arc<WgpuBackend>> {
    match WgpuBackend::new() {
        Ok(be) => Some(Arc::new(be)),
        Err(err) => {
            let require = std::env::var_os("CI").is_some()
                || std::env::var_os("LIBIMG_REQUIRE_WGPU").is_some()
                || (!cfg!(target_env = "musl")
                    && std::env::var_os("LIBIMG_ALLOW_NO_WGPU").is_none());
            if require {
                panic!("expected a live wgpu adapter (Vulkan/Lavapipe/Metal), got: {err}");
            }
            eprintln!("SKIP wgpu test: no GPU adapter available in this environment ({err})");
            None
        }
    }
}

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

fn tensor(dims: &[usize], data: Vec<f32>) -> AiTensor {
    AiTensor::from_vec(TensorShape::new(dims.to_vec()).unwrap(), data).unwrap()
}

fn rand_tensor(dims: &[usize], rng: &mut u64, scale: f32) -> AiTensor {
    let shape = TensorShape::new(dims.to_vec()).unwrap();
    let data = (0..shape.numel()).map(|_| next_f32(rng) * scale).collect();
    AiTensor::from_vec(shape, data).unwrap()
}

fn assert_slice_parity(gpu: &[f32], cpu: &[f32], tol: f32, ctx: &str) -> f32 {
    assert_eq!(gpu.len(), cpu.len(), "{ctx}: len mismatch");
    let mut max_d = 0.0f32;
    for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        if c.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
        } else if c.is_infinite() {
            assert_eq!(g, c, "{ctx}[{i}]: expected {c}, got {g}");
        } else {
            assert!(g.is_finite(), "{ctx}[{i}]: expected finite {c}, got {g}");
            let d = (g - c).abs();
            if d > max_d {
                max_d = d;
            }
        }
    }
    assert!(
        max_d <= tol,
        "{ctx}: max_abs_diff={max_d} exceeds tol={tol}"
    );
    max_d
}

fn check_op_parity(
    cpu: &CpuVisionBackend,
    gpu: &WgpuVisionBackend,
    op: TensorOp,
    weights: &WeightStore,
    inputs: &[AiTensor],
    ctx: &str,
) -> f32 {
    let budget = ResourceBudget::strict();
    let mut g = VisionGraph::new();
    let mut ids = Vec::with_capacity(inputs.len());
    for i in 0..inputs.len() {
        ids.push(g.add_input(format!("in{i}")).unwrap());
    }
    let out = g.add_node("op", op, ids).unwrap();
    g.set_outputs(vec![out]).unwrap();

    let (c_outs, _) = cpu.execute(&g, weights, inputs, &budget).expect(ctx);
    let (g_outs, run_stats, gpu_stats) = gpu
        .execute_with_stats(&g, weights, inputs, &budget)
        .expect(ctx);
    assert_eq!(gpu_stats.transfer.vram_live_bytes, 0, "{ctx}: VRAM leak");
    assert_eq!(run_stats.nodes_executed, 1);
    assert_eq!(g_outs[0].shape(), c_outs[0].shape(), "{ctx}: shape");
    assert_slice_parity(g_outs[0].as_slice(), c_outs[0].as_slice(), TOL, ctx)
}

#[test]
fn all_17_tensor_ops_cpu_vs_gpu_parity() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let cpu = CpuVisionBackend::new_safe();
    let tuned = WgpuVisionBackend::from_backend_tuned(Arc::clone(&raw)).unwrap();
    let zc = WgpuVisionBackend::with_tuning(
        Arc::clone(&raw),
        GpuTuning {
            workgroup_2d: [16, 16],
            staging_mode: GpuStagingMode::ZeroCopy,
            ..GpuTuning::default()
        },
    )
    .unwrap();
    assert_eq!(tuned.backend_name(), "wgpu");

    for (mode_label, gpu) in [("tuned", &tuned), ("zerocopy_16x16", &zc)] {
        let mut rng = 0x2702_5eed_cafe_babe;
        let mut worst = 0.0f32;
        let mut track = |d: f32| worst = worst.max(d);

        // 1. Conv2d (1x1, 0-pad, stride>1, non-square, dilation>1, non-mult-16, +/- bias)
        for (tag, nchw, cout, k, s, p, d, has_b) in [
            (
                "1x1_p0",
                [2, 7, 19, 23],
                17,
                [1, 1],
                [1, 1],
                [0, 0],
                [1, 1],
                true,
            ),
            (
                "3x3_p1_s1",
                [1, 5, 17, 19],
                19,
                [3, 3],
                [1, 1],
                [1, 1],
                [1, 1],
                true,
            ),
            (
                "3x3_p0_s2",
                [2, 3, 15, 18],
                9,
                [3, 3],
                [2, 2],
                [0, 0],
                [1, 1],
                false,
            ),
            (
                "5x3_s23",
                [1, 4, 13, 17],
                6,
                [5, 3],
                [2, 3],
                [2, 1],
                [1, 1],
                true,
            ),
            (
                "3x3_dil2",
                [2, 3, 11, 12],
                5,
                [3, 3],
                [1, 1],
                [2, 2],
                [2, 2],
                false,
            ),
        ] {
            let x = rand_tensor(&nchw, &mut rng, 0.8);
            let mut ws = WeightStore::new();
            ws.insert(
                "w",
                rand_tensor(&[cout, nchw[1], k[0], k[1]], &mut rng, 0.5),
            )
            .unwrap();
            if has_b {
                ws.insert("b", rand_tensor(&[cout], &mut rng, 0.3)).unwrap();
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::Conv2d {
                    weight: "w".into(),
                    bias: has_b.then(|| "b".into()),
                    params: Conv2dParams {
                        stride: s,
                        padding: p,
                        dilation: d,
                    },
                },
                &ws,
                &[x],
                &format!("{mode_label}/conv2d/{tag}"),
            ));
        }

        // 2. DepthwiseConv2d
        for (tag, nchw, k, s, p, d, has_b) in [
            ("1x1", [2, 13, 17, 19], [1, 1], [1, 1], [0, 0], [1, 1], true),
            (
                "3x3_p1_s1",
                [2, 9, 17, 15],
                [3, 3],
                [1, 1],
                [1, 1],
                [1, 1],
                true,
            ),
            (
                "3x3_p0_s2",
                [1, 7, 14, 13],
                [3, 3],
                [2, 2],
                [0, 0],
                [1, 1],
                false,
            ),
            (
                "5x5_p2_s2",
                [1, 5, 19, 11],
                [5, 5],
                [2, 2],
                [2, 2],
                [1, 1],
                true,
            ),
            (
                "3x3_dil21",
                [2, 4, 11, 9],
                [3, 3],
                [1, 2],
                [2, 0],
                [2, 1],
                false,
            ),
        ] {
            let x = rand_tensor(&nchw, &mut rng, 0.8);
            let mut ws = WeightStore::new();
            ws.insert("w", rand_tensor(&[nchw[1], 1, k[0], k[1]], &mut rng, 0.6))
                .unwrap();
            if has_b {
                ws.insert("b", rand_tensor(&[nchw[1]], &mut rng, 0.3))
                    .unwrap();
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::DepthwiseConv2d {
                    weight: "w".into(),
                    bias: has_b.then(|| "b".into()),
                    params: Conv2dParams {
                        stride: s,
                        padding: p,
                        dilation: d,
                    },
                },
                &ws,
                &[x],
                &format!("{mode_label}/dwconv2d/{tag}"),
            ));
        }

        // 3. Linear (1D, 2D, 3D, non-multiple-of-16 M/N/K)
        for (in_shape, out_f, has_b) in [
            (vec![1], 1, true),
            (vec![33], 17, false),
            (vec![7, 29], 19, true),
            (vec![17, 49], 33, true),
            (vec![32, 32], 32, false),
            (vec![65, 129], 13, true),
            (vec![2, 7, 19], 23, true),
        ] {
            let k = *in_shape.last().unwrap();
            let x = rand_tensor(&in_shape, &mut rng, 0.7);
            let mut ws = WeightStore::new();
            ws.insert("w", rand_tensor(&[out_f, k], &mut rng, 0.5))
                .unwrap();
            if has_b {
                ws.insert("b", rand_tensor(&[out_f], &mut rng, 0.25))
                    .unwrap();
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::Linear {
                    weight: "w".into(),
                    bias: has_b.then(|| "b".into()),
                },
                &ws,
                &[x],
                &format!("{mode_label}/linear/{in_shape:?}->{out_f}"),
            ));
        }

        // 4. MatMul (2D, batched 3D, non-mult-16, k=0, partial-K Inf/NaN, aliased x@x)
        let empty_ws = WeightStore::new();
        for (sa, sb) in [
            (vec![1, 1], vec![1, 1]),
            (vec![15, 17], vec![17, 16]),
            (vec![33, 49], vec![49, 31]),
            (vec![3, 17, 23], vec![3, 23, 19]),
            (vec![3, 0], vec![0, 5]),
        ] {
            let a = rand_tensor(&sa, &mut rng, 0.6);
            let b = rand_tensor(&sb, &mut rng, 0.6);
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::MatMul,
                &empty_ws,
                &[a, b],
                &format!("{mode_label}/matmul/{sa:?}x{sb:?}"),
            ));
        }
        // Partial-K tile with +Inf and NaN (must not turn +Inf*1 into NaN from padded 0).
        {
            let a = tensor(&[2, 3], vec![f32::INFINITY, 1.0, 2.0, f32::NAN, 1.0, 1.0]);
            let b = tensor(&[3, 2], vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0]);
            check_op_parity(
                &cpu,
                gpu,
                TensorOp::MatMul,
                &empty_ws,
                &[a, b],
                &format!("{mode_label}/matmul/partial_k_nonfinite"),
            );
        }
        // Aliased MatMul(x, x)
        {
            let x = rand_tensor(&[19, 19], &mut rng, 0.5);
            let mut g = VisionGraph::new();
            let i = g.add_input("x").unwrap();
            let o = g.add_node("mm", TensorOp::MatMul, vec![i, i]).unwrap();
            g.set_outputs(vec![o]).unwrap();
            let budget = ResourceBudget::strict();
            let (co, _) = cpu
                .execute(&g, &empty_ws, std::slice::from_ref(&x), &budget)
                .unwrap();
            let (go, _) = gpu.execute(&g, &empty_ws, &[x], &budget).unwrap();
            track(assert_slice_parity(
                go[0].as_slice(),
                co[0].as_slice(),
                TOL,
                &format!("{mode_label}/matmul/aliased"),
            ));
        }

        // 5. FoldedBatchNorm ([N, C, H, W] and [N, C])
        {
            let c = 11;
            let gamma = rand_tensor(&[c], &mut rng, 1.5);
            let beta = rand_tensor(&[c], &mut rng, 0.5);
            let mean = rand_tensor(&[c], &mut rng, 0.8);
            let var: Vec<f32> = (0..c).map(|i| 0.2 + i as f32 * 0.15).collect();
            let (scale, shift) = fold_batch_norm(BatchNormStats {
                gamma: gamma.as_slice(),
                beta: beta.as_slice(),
                running_mean: mean.as_slice(),
                running_var: &var,
                eps: 1e-5,
            })
            .unwrap();
            let mut ws = WeightStore::new();
            ws.insert("sc", tensor(&[c], scale)).unwrap();
            ws.insert("sh", tensor(&[c], shift)).unwrap();
            for shape in [vec![2, c, 13, 17], vec![19, c]] {
                let x = rand_tensor(&shape, &mut rng, 1.2);
                track(check_op_parity(
                    &cpu,
                    gpu,
                    TensorOp::FoldedBatchNorm {
                        scale: "sc".into(),
                        shift: "sh".into(),
                    },
                    &ws,
                    &[x],
                    &format!("{mode_label}/folded_bn/{shape:?}"),
                ));
            }
        }

        // 6. LayerNorm (D = 1..4096, > workgroup size 256, +/- affine, large offset)
        for (shape, has_w, has_b, offset) in [
            (vec![1], false, false, 0.0),
            (vec![5, 7], true, false, 0.0),
            (vec![3, 255], false, true, 0.0),
            (vec![2, 256], true, true, 0.0),
            (vec![2, 3, 257], true, true, 0.0),
            (vec![4, 1025], true, true, 1000.0),
            (vec![2, 4096], true, true, 0.0),
        ] {
            let d = *shape.last().unwrap();
            let mut x = rand_tensor(&shape, &mut rng, 2.0);
            if offset != 0.0 {
                for v in x.as_mut_slice() {
                    *v += offset;
                }
            }
            let mut ws = WeightStore::new();
            if has_w {
                ws.insert("w", rand_tensor(&[d], &mut rng, 1.2)).unwrap();
            }
            if has_b {
                ws.insert("b", rand_tensor(&[d], &mut rng, 0.5)).unwrap();
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::LayerNorm {
                    weight: has_w.then(|| "w".into()),
                    bias: has_b.then(|| "b".into()),
                    eps: 1e-5,
                },
                &ws,
                &[x],
                &format!("{mode_label}/layer_norm/{shape:?}_off{offset}"),
            ));
        }

        // 7, 8, 9. ReLU, SiLU, GELU (incl. boundaries, -0.0, NaN, ±Inf, len > 1024)
        {
            let mut vals = vec![
                -1000.0,
                -100.0,
                -10.5,
                -10.0,
                -9.9,
                -5.0,
                -2.0,
                -1.0,
                -0.1,
                -0.0,
                0.0,
                0.1,
                1.0,
                2.0,
                5.0,
                9.9,
                10.0,
                10.5,
                100.0,
                1000.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ];
            while vals.len() < 1025 {
                vals.push(next_f32(&mut rng) * 12.0);
            }
            let x = tensor(&[vals.len()], vals);
            for (name, op) in [
                ("relu", TensorOp::ReLU),
                ("silu", TensorOp::SiLU),
                ("gelu", TensorOp::GELU),
            ] {
                track(check_op_parity(
                    &cpu,
                    gpu,
                    op,
                    &empty_ws,
                    std::slice::from_ref(&x),
                    &format!("{mode_label}/{name}"),
                ));
            }
        }

        // 10. MaxPool2d (incl. all-negative, NaN, ±Inf, pad > 0)
        for (tag, nchw, k, s, p) in [
            ("2x2_s2_p0", [2, 3, 17, 19], [2, 2], [2, 2], [0, 0]),
            ("3x3_s2_p1", [1, 5, 13, 11], [3, 3], [2, 2], [1, 1]),
            ("3x2_s1_p21", [1, 2, 7, 5], [3, 2], [1, 1], [2, 1]),
        ] {
            let mut x = rand_tensor(&nchw, &mut rng, 3.0);
            for v in x.as_mut_slice() {
                *v -= 5.0; // all negative
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::MaxPool2d {
                    params: Pool2dParams {
                        kernel: k,
                        stride: s,
                        padding: p,
                    },
                },
                &empty_ws,
                &[x],
                &format!("{mode_label}/maxpool/{tag}"),
            ));
        }
        {
            let x = tensor(
                &[1, 1, 2, 4],
                vec![
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    1.0,
                    f32::NEG_INFINITY,
                    -9.0,
                    f32::INFINITY,
                    2.0,
                ],
            );
            check_op_parity(
                &cpu,
                gpu,
                TensorOp::MaxPool2d {
                    params: Pool2dParams {
                        kernel: [2, 2],
                        stride: [2, 2],
                        padding: [0, 0],
                    },
                },
                &empty_ws,
                &[x],
                &format!("{mode_label}/maxpool/nonfinite"),
            );
        }

        // 11. UpsampleNearest2x (exact 0.0 diff)
        for shape in [[1, 1, 1, 1], [1, 3, 7, 13], [2, 5, 17, 19]] {
            let x = rand_tensor(&shape, &mut rng, 4.0);
            let d = check_op_parity(
                &cpu,
                gpu,
                TensorOp::UpsampleNearest2x,
                &empty_ws,
                &[x],
                &format!("{mode_label}/upsample2x/{shape:?}"),
            );
            assert_eq!(d, 0.0);
        }

        // 12. GlobalAvgPool (keepdims true/false, > 256, large offset)
        for (shape, keepdims, offset) in [
            ([2, 3, 1, 1], true, 0.0),
            ([2, 5, 7, 9], false, 0.0),
            ([1, 4, 32, 32], true, 0.0),
            ([2, 3, 65, 67], false, 500.0),
        ] {
            let mut x = rand_tensor(&shape, &mut rng, 2.0);
            for v in x.as_mut_slice() {
                *v += offset;
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::GlobalAvgPool { keepdims },
                &empty_ws,
                &[x],
                &format!("{mode_label}/gap/{shape:?}_kd{keepdims}"),
            ));
        }

        // 13. Softmax (axes 0/1/2, len 1..1025, huge shift, -Inf/all -Inf/+Inf/NaN)
        for (shape, axis, shift) in [
            (vec![4, 1], 1, 0.0),
            (vec![7, 3, 5], 0, 0.0),
            (vec![2, 19, 11], 1, 1000.0),
            (vec![2, 255], 1, -1000.0),
            (vec![2, 256], 1, 0.0),
            (vec![2, 257], 1, 0.0),
            (vec![3, 1025], 1, 500.0),
            (vec![2, 300, 3], 1, 0.0),
        ] {
            let mut x = rand_tensor(&shape, &mut rng, 5.0);
            for v in x.as_mut_slice() {
                *v += shift;
            }
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::Softmax { axis },
                &empty_ws,
                &[x],
                &format!("{mode_label}/softmax/{shape:?}_ax{axis}"),
            ));
        }
        {
            let x = tensor(
                &[4, 3],
                vec![
                    f32::NEG_INFINITY,
                    1.0,
                    2.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    0.0,
                    f32::INFINITY,
                    1.0,
                    0.0,
                    f32::NAN,
                    1.0,
                ],
            );
            check_op_parity(
                &cpu,
                gpu,
                TensorOp::Softmax { axis: 1 },
                &empty_ws,
                &[x],
                &format!("{mode_label}/softmax/nonfinite"),
            );
        }

        // 14. Add (1D, 4D, aliased)
        for shape in [vec![1025], vec![2, 5, 7, 11]] {
            let a = rand_tensor(&shape, &mut rng, 3.0);
            let b = rand_tensor(&shape, &mut rng, 3.0);
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::Add,
                &empty_ws,
                &[a, b],
                &format!("{mode_label}/add/{shape:?}"),
            ));
        }
        {
            let x = rand_tensor(&[300], &mut rng, 2.0);
            let mut g = VisionGraph::new();
            let i = g.add_input("x").unwrap();
            let o = g.add_node("add", TensorOp::Add, vec![i, i]).unwrap();
            g.set_outputs(vec![o]).unwrap();
            let budget = ResourceBudget::strict();
            let (co, _) = cpu
                .execute(&g, &empty_ws, std::slice::from_ref(&x), &budget)
                .unwrap();
            let (go, _) = gpu.execute(&g, &empty_ws, &[x], &budget).unwrap();
            assert_eq!(go[0].as_slice(), co[0].as_slice());
        }

        // 15. Concat (1, 2, 5 inputs incl. 0-len slice, axes 0..3, aliased [x, x])
        for axis in 0..4 {
            let base = [2usize, 3, 5, 7];
            let mut ins = Vec::new();
            for ext in [1usize, 3, 7, 0, 19] {
                let mut s = base;
                s[axis] = ext;
                ins.push(rand_tensor(&s, &mut rng, 2.0));
            }
            let d = check_op_parity(
                &cpu,
                gpu,
                TensorOp::Concat { axis },
                &empty_ws,
                &ins,
                &format!("{mode_label}/concat/5in_ax{axis}"),
            );
            assert_eq!(d, 0.0);
        }
        {
            let x = rand_tensor(&[2, 5, 3, 4], &mut rng, 1.0);
            let mut g = VisionGraph::new();
            let i = g.add_input("x").unwrap();
            let o1 = g
                .add_node("c1", TensorOp::Concat { axis: 1 }, vec![i])
                .unwrap();
            let o2 = g
                .add_node("c2", TensorOp::Concat { axis: 1 }, vec![i, i])
                .unwrap();
            g.set_outputs(vec![o1, o2]).unwrap();
            let budget = ResourceBudget::strict();
            let (co, _) = cpu
                .execute(&g, &empty_ws, std::slice::from_ref(&x), &budget)
                .unwrap();
            let (go, _) = gpu.execute(&g, &empty_ws, &[x], &budget).unwrap();
            assert_eq!(go[0], co[0]);
            assert_eq!(go[1], co[1]);
        }

        // 16. EmbeddingLookup (with positional embedding)
        {
            let mut ws = WeightStore::new();
            ws.insert("tok", rand_tensor(&[12, 8], &mut rng, 1.0))
                .unwrap();
            ws.insert("pos", rand_tensor(&[6, 8], &mut rng, 0.5))
                .unwrap();
            let ids = tensor(&[2, 4], vec![0.0, 3.0, 11.0, -0.0, 5.0, 2.0, 7.0, 1.0]);
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::EmbeddingLookup {
                    weight: "tok".into(),
                    position_weight: Some("pos".into()),
                },
                &ws,
                &[ids],
                &format!("{mode_label}:embedding_lookup"),
            ));
        }

        // 17. ScaledDotProductAttention (causal + extreme |dot * scale| > f32::MAX)
        {
            let q = rand_tensor(&[2, 5, 12], &mut rng, 1.0);
            let k = rand_tensor(&[2, 5, 12], &mut rng, 1.0);
            let v = rand_tensor(&[2, 5, 12], &mut rng, 1.0);
            track(check_op_parity(
                &cpu,
                gpu,
                TensorOp::ScaledDotProductAttention {
                    num_heads: 3,
                    causal: true,
                    scale: None,
                },
                &empty_ws,
                &[q, k, v],
                &format!("{mode_label}:sdpa_causal"),
            ));

            // Extreme finite |dot * scale| > f32::MAX overflows to ±Inf on both CPU & GPU.
            let mut g = VisionGraph::new();
            let qi = g.add_input("q").unwrap();
            let ki = g.add_input("k").unwrap();
            let vi = g.add_input("v").unwrap();
            let oi = g
                .add_node(
                    "sdpa",
                    TensorOp::ScaledDotProductAttention {
                        num_heads: 1,
                        causal: false,
                        scale: Some(16.0),
                    },
                    vec![qi, ki, vi],
                )
                .unwrap();
            g.set_outputs(vec![oi]).unwrap();
            let budget = ResourceBudget::strict();
            let q_ext = tensor(&[1, 3, 1], vec![1.0e38, -1.0e38, 1.0]);
            let k_ext = tensor(&[1, 2, 1], vec![1.0, 0.0]);
            let v_ext = tensor(&[1, 2, 1], vec![3.0, 7.0]);
            let (co, _) = cpu
                .execute(
                    &g,
                    &empty_ws,
                    &[q_ext.clone(), k_ext.clone(), v_ext.clone()],
                    &budget,
                )
                .unwrap();
            let (go, _) = gpu
                .execute(&g, &empty_ws, &[q_ext, k_ext, v_ext], &budget)
                .unwrap();
            assert!(co[0].as_slice()[0].is_nan() && go[0].as_slice()[0].is_nan());
            assert_eq!(co[0].as_slice()[1], 7.0);
            assert_eq!(go[0].as_slice()[1], 7.0);
            assert!((co[0].as_slice()[2] - go[0].as_slice()[2]).abs() <= TOL);

            // All keys overflowing to -Inf produce NaN on both CPU & GPU.
            let q_neg = tensor(&[1, 1, 1], vec![-1.0e38]);
            let k_pos = tensor(&[1, 2, 1], vec![1.0, 2.0]);
            let v_two = tensor(&[1, 2, 1], vec![3.0, 7.0]);
            let (cn, _) = cpu
                .execute(
                    &g,
                    &empty_ws,
                    &[q_neg.clone(), k_pos.clone(), v_two.clone()],
                    &budget,
                )
                .unwrap();
            let (gn, _) = gpu
                .execute(&g, &empty_ws, &[q_neg, k_pos, v_two], &budget)
                .unwrap();
            assert!(cn[0].as_slice()[0].is_nan() && gn[0].as_slice()[0].is_nan());
        }

        eprintln!("PARITY [{mode_label}] all 17 TensorOps worst max_abs_diff = {worst:.3e}");
        assert!(worst <= TOL);
    }
}

#[test]
fn empty_zero_dim_and_error_parity() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let cpu = CpuVisionBackend::new_safe();
    let gpu = WgpuVisionBackend::from_backend_tuned(raw).unwrap();
    let budget = ResourceBudget::strict();
    let empty_ws = WeightStore::new();

    // Valid zero-element ops must return identical empty shapes with 0 GPU buffers.
    let mut ws = WeightStore::new();
    ws.insert("lin_w", tensor(&[5, 4], vec![1.0; 20])).unwrap();
    ws.insert("bn_s", tensor(&[3], vec![1.0; 3])).unwrap();
    ws.insert("bn_b", tensor(&[3], vec![0.0; 3])).unwrap();
    ws.insert("cw", tensor(&[2, 3, 1, 1], vec![1.0; 6]))
        .unwrap();
    ws.insert("dww", tensor(&[3, 1, 1, 1], vec![1.0; 3]))
        .unwrap();

    for (tag, op, ins) in [
        (
            "linear_0",
            TensorOp::Linear {
                weight: "lin_w".into(),
                bias: None,
            },
            vec![tensor(&[0, 4], vec![])],
        ),
        (
            "matmul_0",
            TensorOp::MatMul,
            vec![tensor(&[0, 4], vec![]), tensor(&[4, 3], vec![1.0; 12])],
        ),
        (
            "bn_0",
            TensorOp::FoldedBatchNorm {
                scale: "bn_s".into(),
                shift: "bn_b".into(),
            },
            vec![tensor(&[0, 3, 4, 4], vec![])],
        ),
        (
            "ln_0",
            TensorOp::LayerNorm {
                weight: None,
                bias: None,
                eps: 1e-5,
            },
            vec![tensor(&[0, 8], vec![])],
        ),
        ("relu_0", TensorOp::ReLU, vec![tensor(&[0], vec![])]),
        (
            "maxpool_0",
            TensorOp::MaxPool2d {
                params: Pool2dParams {
                    kernel: [2, 2],
                    stride: [2, 2],
                    padding: [0, 0],
                },
            },
            vec![tensor(&[0, 3, 4, 4], vec![])],
        ),
        (
            "upsample_0",
            TensorOp::UpsampleNearest2x,
            vec![tensor(&[0, 3, 4, 4], vec![])],
        ),
        (
            "gap_0",
            TensorOp::GlobalAvgPool { keepdims: true },
            vec![tensor(&[0, 3, 4, 4], vec![])],
        ),
        (
            "softmax_0",
            TensorOp::Softmax { axis: 1 },
            vec![tensor(&[0, 4], vec![])],
        ),
        (
            "add_0",
            TensorOp::Add,
            vec![tensor(&[0, 2], vec![]), tensor(&[0, 2], vec![])],
        ),
        (
            "concat_0",
            TensorOp::Concat { axis: 1 },
            vec![tensor(&[2, 0], vec![]), tensor(&[2, 0], vec![])],
        ),
    ] {
        check_op_parity(&cpu, &gpu, op, &ws, &ins, tag);
    }

    // Pass-through 0-node graph & duplicate outputs [y, x, y] with unused input.
    {
        let mut g = VisionGraph::new();
        let x = g.add_input("x").unwrap();
        let _unused = g.add_input("unused").unwrap();
        g.set_outputs(vec![x, x]).unwrap();
        let tx = tensor(&[3], vec![1.0, -2.0, 3.0]);
        let tu = tensor(&[100], vec![9.0; 100]);
        let (go, _, st) = gpu
            .execute_with_stats(&g, &empty_ws, &[tx.clone(), tu.clone()], &budget)
            .unwrap();
        assert_eq!(st.buffers_created, 0);
        assert_eq!(go, vec![tx.clone(), tx.clone()]);

        let mut g2 = VisionGraph::new();
        let x2 = g2.add_input("x").unwrap();
        let y2 = g2.add_node("r", TensorOp::ReLU, vec![x2]).unwrap();
        let _dead = g2.add_node("dead", TensorOp::SiLU, vec![y2]).unwrap();
        g2.set_outputs(vec![y2, x2, y2]).unwrap();
        let (co, _) = cpu
            .execute(&g2, &empty_ws, std::slice::from_ref(&tx), &budget)
            .unwrap();
        let (go2, _, st2) = gpu
            .execute_with_stats(&g2, &empty_ws, &[tx], &budget)
            .unwrap();
        assert_eq!(go2, co);
        assert_eq!(st2.transfer.readback_count, 1);
        assert_eq!(st2.transfer.vram_live_bytes, 0);
    }

    // Error parity on invalid shapes/zero dims.
    for (tag, op, ins) in [
        (
            "conv_n0",
            TensorOp::Conv2d {
                weight: "cw".into(),
                bias: None,
                params: Conv2dParams::default(),
            },
            vec![tensor(&[0, 3, 4, 4], vec![])],
        ),
        (
            "dw_n0",
            TensorOp::DepthwiseConv2d {
                weight: "dww".into(),
                bias: None,
                params: Conv2dParams::default(),
            },
            vec![tensor(&[0, 3, 4, 4], vec![])],
        ),
        (
            "ln_d0",
            TensorOp::LayerNorm {
                weight: None,
                bias: None,
                eps: 1e-5,
            },
            vec![tensor(&[2, 0], vec![])],
        ),
        (
            "softmax_a0",
            TensorOp::Softmax { axis: 1 },
            vec![tensor(&[2, 0], vec![])],
        ),
        (
            "gap_h0",
            TensorOp::GlobalAvgPool { keepdims: false },
            vec![tensor(&[1, 3, 0, 4], vec![])],
        ),
        (
            "add_mismatch",
            TensorOp::Add,
            vec![tensor(&[2, 3], vec![0.0; 6]), tensor(&[3, 2], vec![0.0; 6])],
        ),
        (
            "matmul_mismatch",
            TensorOp::MatMul,
            vec![tensor(&[2, 3], vec![0.0; 6]), tensor(&[4, 2], vec![0.0; 8])],
        ),
        (
            "concat_mismatch",
            TensorOp::Concat { axis: 1 },
            vec![tensor(&[2, 3], vec![0.0; 6]), tensor(&[3, 3], vec![0.0; 9])],
        ),
    ] {
        let mut g = VisionGraph::new();
        let ids: Vec<_> = (0..ins.len())
            .map(|i| g.add_input(format!("i{i}")).unwrap())
            .collect();
        let o = g.add_node("op", op, ids).unwrap();
        g.set_outputs(vec![o]).unwrap();
        assert!(cpu.execute(&g, &ws, &ins, &budget).is_err(), "{tag}: cpu");
        assert!(gpu.execute(&g, &ws, &ins, &budget).is_err(), "{tag}: gpu");
    }
}

#[test]
fn cosine_similarity_and_top_k_cpu_vs_gpu_parity() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let gpu = WgpuVisionBackend::from_backend_tuned(raw).unwrap();
    let budget = ResourceBudget::strict();
    let mut rng = 0xc051_9e00_4242_0001;

    for dim in [1usize, 7, 16, 256, 512, 1025] {
        let rows = 300usize;
        let q_raw: Vec<f32> = (0..dim).map(|_| next_f32(&mut rng) + 0.25).collect();
        let q_unit = l2_normalize(&q_raw).unwrap();
        let mut cands: Vec<f32> = (0..rows * dim).map(|_| next_f32(&mut rng) * 2.0).collect();
        // Inject zero-norm, NaN, and ±Inf rows.
        cands[3 * dim..4 * dim].fill(0.0);
        cands[17 * dim] = f32::NAN;
        cands[42 * dim] = f32::INFINITY;
        cands[99 * dim] = f32::NEG_INFINITY;

        let mut cpu_dots = vec![0.0f32; rows];
        cosine_dot_f32_batch_safe(&q_unit, &cands, &mut cpu_dots);
        let (gpu_dots, st) = gpu
            .cosine_similarity_batch(&q_unit, 1, &cands, dim, VectorNorm::PreNormalized, &budget)
            .unwrap();
        assert_eq!(st.transfer.vram_live_bytes, 0);
        assert_slice_parity(&gpu_dots, &cpu_dots, TOL, &format!("cosine_dot/d={dim}"));

        // Normalize mode top-k: compare all valid scores against CPU.
        let cpu_top = cosine_top_k_with_options(
            &q_raw,
            &cands,
            rows,
            CosineTopKOptions::default().with_norm(VectorNorm::Normalize),
        )
        .unwrap();
        let (gpu_top, st2) = gpu
            .cosine_top_k(&q_raw, &cands, rows, VectorNorm::Normalize, &budget)
            .unwrap();
        assert_eq!(st2.transfer.vram_live_bytes, 0);
        assert_eq!(gpu_top.len(), cpu_top.len(), "d={dim}: valid count");
        assert!(!gpu_top.iter().any(|m| matches!(m.index, 3 | 17 | 42 | 99)));
        let mut cpu_by_idx = vec![f32::NAN; rows];
        let mut gpu_by_idx = vec![f32::NAN; rows];
        for m in &cpu_top {
            cpu_by_idx[m.index] = m.score;
        }
        for m in &gpu_top {
            gpu_by_idx[m.index] = m.score;
        }
        assert_slice_parity(
            &gpu_by_idx,
            &cpu_by_idx,
            TOL,
            &format!("cosine_norm/d={dim}"),
        );
    }

    // Fail-closed query checks & tie-breaking & extreme scales.
    assert!(
        gpu.cosine_top_k(&[0.0, 0.0], &[1.0, 0.0], 1, VectorNorm::Normalize, &budget)
            .is_err()
    );
    assert!(
        gpu.cosine_top_k(
            &[f32::NAN, 1.0],
            &[1.0, 0.0],
            1,
            VectorNorm::PreNormalized,
            &budget
        )
        .is_err()
    );
    assert!(
        gpu.cosine_top_k(&[], &[1.0], 1, VectorNorm::PreNormalized, &budget)
            .is_err()
    );
    assert!(
        gpu.cosine_top_k(
            &[1.0, 0.0],
            &[1.0, 0.0, 0.0],
            1,
            VectorNorm::PreNormalized,
            &budget
        )
        .is_err()
    );
    assert!(
        gpu.cosine_top_k(&[], &[], 5, VectorNorm::Normalize, &budget)
            .unwrap()
            .0
            .is_empty()
    );
    assert!(
        gpu.cosine_top_k(&[1.0, 0.0], &[1.0, 0.0], 0, VectorNorm::Normalize, &budget)
            .unwrap()
            .0
            .is_empty()
    );

    let (ties, _) = gpu
        .cosine_top_k(
            &[1.0e30, 0.0],
            &[1.0e-30, 0.0, 1.0e30, 0.0, 0.0, 0.0, -1.0, 0.0],
            3,
            VectorNorm::Normalize,
            &budget,
        )
        .unwrap();
    assert_eq!(ties.len(), 3);
    assert_eq!([ties[0].index, ties[1].index, ties[2].index], [0, 1, 3]);
    assert!((ties[0].score - 1.0).abs() < 1e-6);
    assert!((ties[1].score - 1.0).abs() < 1e-6);
    assert!((ties[2].score + 1.0).abs() < 1e-6);
}

#[test]
fn warp_align_to_nchw_matches_cpu_similarity_align() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let gpu = WgpuVisionBackend::from_backend_tuned(raw).unwrap();
    let budget = ResourceBudget::strict();

    let (w, h) = (320u32, 240u32);
    let mut px = vec![[0.0f32; 4]; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            px[(y * w + x) as usize] = [
                0.5 + 0.4 * (fx * 11.0).sin(),
                0.5 + 0.4 * (fy * 9.0).cos(),
                0.2 + 0.7 * fx * fy,
                1.0,
            ];
        }
    }
    // Inject a non-finite pixel to verify sanitization parity.
    px[10 * w as usize + 12] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
    let view = ImageViewF32::new(w, h, &px).unwrap();

    // Place 5-pt landmarks near the top-left corner so a large portion of the
    // 112x112 crop lands out-of-bounds, exercising Clamp/Zero/Reflect!
    let tpl = ARCFACE_112_TEMPLATE.to_f64_array();
    let make_lm = |scale: f64, theta: f64, cx: f64, cy: f64| {
        let (st, ct) = theta.sin_cos();
        let pts: [[f32; 2]; 5] = core::array::from_fn(|i| {
            let du = tpl[i][0] - 56.0;
            let dv = tpl[i][1] - 56.0;
            [
                (scale * (ct * du - st * dv) + cx) as f32,
                (scale * (st * du + ct * dv) + cy) as f32,
            ]
        });
        FaceLandmarks5::from_array(pts)
    };
    let lm_oob = make_lm(1.35, 0.42, 24.0, 18.0);
    let lm_in = make_lm(1.15, -0.31, 175.0, 125.0);

    for (tag, lm) in [("oob", &lm_oob), ("interior", &lm_in)] {
        for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
            for swap_rb in [false, true] {
                let mut align = SimilarityAlign::arcface_112();
                align.border = border;
                align.fill_rgba = [0.15, 0.35, 0.55, 1.0];
                let mean = [0.485, 0.456, 0.406];
                let std = [0.5, 0.5, 0.5];

                let cpu_crop = align.warp_rgba_f32(&view, lm, &budget).unwrap();
                let target_enc = if swap_rb {
                    ColorEncoding::SrgbBgr
                } else {
                    ColorEncoding::SrgbRgb
                };
                let pp = ImagePreprocess::letterbox(ARCFACE_112_SIZE, ARCFACE_112_SIZE, [0.0; 3])
                    .with_encoding(target_enc)
                    .with_normalize(mean, std);
                let (cpu_nchw, _) = pp
                    .apply(
                        &ImageInput::from_view(cpu_crop.as_view().unwrap(), ColorEncoding::SrgbRgb),
                        &budget,
                    )
                    .unwrap();

                let (gpu_nchw, tf, stats) = gpu
                    .warp_align_to_nchw(
                        &align,
                        &view,
                        lm,
                        WgpuWarpNorm { mean, std, swap_rb },
                        &budget,
                    )
                    .unwrap();
                assert_eq!(stats.transfer.vram_live_bytes, 0);
                assert_eq!(tf, cpu_crop.transform);
                assert_eq!(gpu_nchw.shape(), cpu_nchw.shape());
                let d = assert_slice_parity(
                    gpu_nchw.as_slice(),
                    cpu_nchw.as_slice(),
                    TOL,
                    &format!("warp_align/{tag}/{border:?}/swap={swap_rb}"),
                );
                assert!(d <= TOL);
            }
        }
    }

    // 1x1 source parity.
    let one_px = [[0.2f32, 0.6, 0.9, 1.0]];
    let one_view = ImageViewF32::new(1, 1, &one_px).unwrap();
    let mut small_align = SimilarityAlign::arcface_112();
    small_align.out_width = 4;
    small_align.out_height = 4;
    small_align.border = BorderMode::Clamp;
    let (gpu_one, _, _) = gpu
        .warp_align_to_nchw(
            &small_align,
            &one_view,
            &lm_in,
            WgpuWarpNorm::default(),
            &budget,
        )
        .unwrap();
    assert_slice_parity(&gpu_one.as_slice()[0..16], &[0.2; 16], 1e-6, "warp_1x1/r");
    assert_slice_parity(&gpu_one.as_slice()[16..32], &[0.6; 16], 1e-6, "warp_1x1/g");
    assert_slice_parity(&gpu_one.as_slice()[32..48], &[0.9; 16], 1e-6, "warp_1x1/b");

    // Degenerate/collinear landmarks fail closed.
    let collinear =
        FaceLandmarks5::from_array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]);
    assert!(
        gpu.warp_align_to_nchw(
            &SimilarityAlign::arcface_112(),
            &view,
            &collinear,
            WgpuWarpNorm::default(),
            &budget,
        )
        .is_err()
    );
}

#[test]
fn weight_cache_budget_and_dead_activation_reuse() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let cpu = CpuVisionBackend::new_safe();
    let gpu = WgpuVisionBackend::from_backend_tuned(raw).unwrap();
    let budget = ResourceBudget::strict();
    let mut rng = 0xca0e_b007_0001;

    // Shared weight used twice + large unused weight.
    let mut ws = WeightStore::new();
    ws.insert("shared.w", rand_tensor(&[32, 32], &mut rng, 0.2))
        .unwrap(); // 4096 B
    ws.insert("unused.w", rand_tensor(&[128, 32], &mut rng, 0.2))
        .unwrap(); // 16384 B
    let ws = Arc::new(ws);

    let mut g = VisionGraph::new();
    let i = g.add_input("x").unwrap();
    let l1 = g
        .add_node(
            "l1",
            TensorOp::Linear {
                weight: "shared.w".into(),
                bias: None,
            },
            vec![i],
        )
        .unwrap();
    let l2 = g
        .add_node(
            "l2",
            TensorOp::Linear {
                weight: "shared.w".into(),
                bias: None,
            },
            vec![l1],
        )
        .unwrap();
    g.set_outputs(vec![l2]).unwrap();

    let x = rand_tensor(&[8, 32], &mut rng, 0.5);
    let (co, _) = cpu
        .execute(&g, &ws, std::slice::from_ref(&x), &budget)
        .unwrap();
    let (uo, _, u_stats) = gpu
        .execute_with_stats(&g, &ws, std::slice::from_ref(&x), &budget)
        .unwrap();
    assert_slice_parity(uo[0].as_slice(), co[0].as_slice(), TOL, "shared_uncached");

    let full_cache = gpu.upload_weights(Arc::clone(&ws), &budget).unwrap();
    assert_eq!(full_cache.len(), 2);
    assert_eq!(full_cache.gpu_bytes(), 4096 + 16384);

    let graph_cache = gpu
        .upload_graph_weights(&g, Arc::clone(&ws), &budget)
        .unwrap();
    assert_eq!(graph_cache.len(), 1);
    assert_eq!(graph_cache.gpu_bytes(), 4096);

    let (ko, _, k_stats) = gpu
        .execute_cached(&g, &graph_cache, std::slice::from_ref(&x), &budget)
        .unwrap();
    assert_eq!(ko[0], uo[0]);
    // Uncached uploaded `shared.w` ONCE (not twice, and skipped `unused.w`),
    // and cached uploaded it ZERO times.
    assert_eq!(
        u_stats.transfer.h2d_bytes - k_stats.transfer.h2d_bytes,
        4096
    );
    assert_eq!(k_stats.transfer.vram_live_bytes, 0);

    // Partial cache fails closed if another graph references `unused.w`.
    let mut g_other = VisionGraph::new();
    let oi = g_other.add_input("x").unwrap();
    let oo = g_other
        .add_node(
            "u",
            TensorOp::Linear {
                weight: "unused.w".into(),
                bias: None,
            },
            vec![oi],
        )
        .unwrap();
    g_other.set_outputs(vec![oo]).unwrap();
    assert!(
        gpu.execute_cached(&g_other, &graph_cache, std::slice::from_ref(&x), &budget)
            .is_err()
    );

    // Budget smaller than cached weights fails closed on both upload and execute_cached.
    let mut tight = ResourceBudget::strict();
    tight.max_live_bytes = 2048;
    assert!(matches!(
        gpu.upload_graph_weights(&g, Arc::clone(&ws), &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(matches!(
        gpu.execute_cached(&g, &graph_cache, &[x], &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    // Cumulative upload_weights OOM (each fits 16 KiB, sum 20 KiB > 18 KiB).
    let mut mid = ResourceBudget::strict();
    mid.max_live_bytes = 18 * 1024;
    assert!(gpu.upload_weights(Arc::clone(&ws), &mid).is_err());

    // 12-node dead-activation chain reuses buffers.
    let mut chain = VisionGraph::new();
    let mut cur = chain.add_input("x").unwrap();
    for step in 0..12 {
        cur = chain
            .add_node(format!("s{step}"), TensorOp::SiLU, vec![cur])
            .unwrap();
    }
    chain.set_outputs(vec![cur]).unwrap();
    let big = rand_tensor(&[4096], &mut rng, 1.0); // 16 KiB
    let (cc, _) = cpu
        .execute(
            &chain,
            &WeightStore::new(),
            std::slice::from_ref(&big),
            &budget,
        )
        .unwrap();
    let (gc, _, g_stats) = gpu
        .execute_with_stats(&chain, &WeightStore::new(), &[big], &budget)
        .unwrap();
    assert_slice_parity(gc[0].as_slice(), cc[0].as_slice(), TOL, "chain12");
    assert!(g_stats.pool_reuses >= 10, "{g_stats:?}");
    assert_eq!(g_stats.peak_active_bytes, 2 * 16 * 1024);
    assert!(g_stats.transfer.vram_peak_bytes < 4 * 16 * 1024);
    assert_eq!(g_stats.transfer.vram_live_bytes, 0);
}

#[test]
fn e2e_face_detect_align_embed_image_embed_and_segmenter_parity() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let cpu = CpuVisionBackend::new_simd();
    let gpu = WgpuVisionBackend::from_backend_tuned(raw).unwrap();
    let budget = ResourceBudget::strict();
    let mut rng = 0xe2e0_2702_9999_0001;

    // 1. Synthetic FaceDetect -> 5-pt Umeyama Align -> FaceEmbed -> Cosine Top-K
    let (img_w, img_h) = (320u32, 240u32);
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
        let lm_norm: [[f32; 2]; 5] = core::array::from_fn(|i| {
            let du = tpl[i][0] - 56.0;
            let dv = tpl[i][1] - 56.0;
            [
                ((scale * (ct * du - st * dv) + cx) / f64::from(img_w)) as f32,
                ((scale * (st * du + ct * dv) + cy) / f64::from(img_h)) as f32,
            ]
        });
        (pixels, lm_norm)
    };

    let (q_px, q_lm) = paint_face([0.9, 0.25, 0.15], 1.2, 0.35, 170.0, 120.0);
    let q_view = ImageViewF32::new(img_w, img_h, &q_px).unwrap();
    let q_in = ImageInput::from_view(q_view, ColorEncoding::SrgbRgb);

    let det_pp = ImagePreprocess::letterbox(64, 64, [0.0; 3]);
    let (_, det_tf) = det_pp.apply(&q_in, &budget).unwrap();
    let tl = det_tf.map_point_from_source_norm(0.3, 0.2);
    let br = det_tf.map_point_from_source_norm(0.75, 0.8);
    let mut det_bias = [0.0f32; FACE_CANDIDATE_FIELDS];
    det_bias[0] = 2.0;
    det_bias[1] = tl[0];
    det_bias[2] = tl[1];
    det_bias[3] = br[0] - tl[0];
    det_bias[4] = br[1] - tl[1];
    for (i, [lx, ly]) in q_lm.into_iter().enumerate() {
        let p = det_tf.map_point_from_source_norm(lx, ly);
        det_bias[5 + 2 * i] = p[0];
        det_bias[5 + 2 * i + 1] = p[1];
    }
    let mut det_w = vec![0.0f32; FACE_CANDIDATE_FIELDS * 3];
    det_w[0] = 1.0;
    let s_dw = TensorShape::new(vec![FACE_CANDIDATE_FIELDS, 3, 1, 1]).unwrap();
    let s_db = TensorShape::new(vec![FACE_CANDIDATE_FIELDS]).unwrap();
    let det_st = serialize_safetensors(
        &[
            SafeTensorEntry {
                name: "head.w",
                dtype: TensorDType::F32,
                shape: &s_dw,
                bytes: bytemuck::cast_slice(&det_w),
            },
            SafeTensorEntry {
                name: "head.b",
                dtype: TensorDType::F32,
                shape: &s_db,
                bytes: bytemuck::cast_slice(&det_bias),
            },
        ],
        None,
        &budget,
    )
    .unwrap();
    let det_manifest = ModelManifest::new(
        "synth-face-det-gpu",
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
    let det_ws =
        WeightStore::from_safetensors_bytes_verified(&det_st, &det_manifest, &budget).unwrap();
    let mut det_g = VisionGraph::new();
    let di = det_g.add_input("image").unwrap();
    let dp = det_g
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
    let dh = det_g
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
    det_g.set_outputs(vec![dh]).unwrap();
    let det_cfg = FaceDetectorConfig {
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
    };
    let cpu_det = GraphFaceDetector::new(
        cpu,
        det_g.clone(),
        det_ws.clone(),
        det_cfg,
        Some(det_manifest.clone()),
    )
    .unwrap();
    let gpu_det =
        GraphFaceDetector::new(gpu.clone(), det_g, det_ws, det_cfg, Some(det_manifest)).unwrap();
    let c_dets = cpu_det.detect_faces(&q_in, &budget).unwrap();
    let g_dets = gpu_det.detect_faces(&q_in, &budget).unwrap();
    assert_eq!(c_dets.len(), 1);
    assert_eq!(g_dets.len(), 1);
    assert!((c_dets[0].score - g_dets[0].score).abs() <= TOL);
    let c_lm = c_dets[0].landmarks.unwrap();
    let g_lm = g_dets[0].landmarks.unwrap();

    // FaceEmbedder: Conv2d -> FoldedBN -> SiLU -> DWConv2d -> Add -> MaxPool -> GAP -> LN -> Linear -> GELU -> Linear(128)
    let mut emb_ws = WeightStore::new();
    emb_ws
        .insert("c1.w", rand_tensor(&[12, 3, 3, 3], &mut rng, 0.25))
        .unwrap();
    emb_ws
        .insert("c1.b", rand_tensor(&[12], &mut rng, 0.1))
        .unwrap();
    emb_ws
        .insert("bn.s", rand_tensor(&[12], &mut rng, 0.8))
        .unwrap();
    emb_ws
        .insert("bn.b", rand_tensor(&[12], &mut rng, 0.1))
        .unwrap();
    emb_ws
        .insert("dw.w", rand_tensor(&[12, 1, 3, 3], &mut rng, 0.2))
        .unwrap();
    emb_ws
        .insert("ln.w", rand_tensor(&[12], &mut rng, 0.9))
        .unwrap();
    emb_ws
        .insert("ln.b", rand_tensor(&[12], &mut rng, 0.05))
        .unwrap();
    emb_ws
        .insert("fc1.w", rand_tensor(&[37, 12], &mut rng, 0.3))
        .unwrap();
    emb_ws
        .insert("fc1.b", rand_tensor(&[37], &mut rng, 0.05))
        .unwrap();
    emb_ws
        .insert("fc2.w", rand_tensor(&[128, 37], &mut rng, 0.25))
        .unwrap();

    let mut emb_g = VisionGraph::new();
    let ei = emb_g.add_input("face").unwrap();
    let e1 = emb_g
        .add_node(
            "c1",
            TensorOp::Conv2d {
                weight: "c1.w".into(),
                bias: Some("c1.b".into()),
                params: Conv2dParams {
                    stride: [2, 2],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![ei],
        )
        .unwrap();
    let e2 = emb_g
        .add_node(
            "bn",
            TensorOp::FoldedBatchNorm {
                scale: "bn.s".into(),
                shift: "bn.b".into(),
            },
            vec![e1],
        )
        .unwrap();
    let e3 = emb_g.add_node("silu", TensorOp::SiLU, vec![e2]).unwrap();
    let e4 = emb_g
        .add_node(
            "dw",
            TensorOp::DepthwiseConv2d {
                weight: "dw.w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [1, 1],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![e3],
        )
        .unwrap();
    let e5 = emb_g.add_node("res", TensorOp::Add, vec![e3, e4]).unwrap();
    let e6 = emb_g
        .add_node(
            "pool",
            TensorOp::MaxPool2d {
                params: Pool2dParams {
                    kernel: [2, 2],
                    stride: [2, 2],
                    padding: [0, 0],
                },
            },
            vec![e5],
        )
        .unwrap();
    let e7 = emb_g
        .add_node("gap", TensorOp::GlobalAvgPool { keepdims: false }, vec![e6])
        .unwrap();
    let e8 = emb_g
        .add_node(
            "ln",
            TensorOp::LayerNorm {
                weight: Some("ln.w".into()),
                bias: Some("ln.b".into()),
                eps: 1e-5,
            },
            vec![e7],
        )
        .unwrap();
    let e9 = emb_g
        .add_node(
            "fc1",
            TensorOp::Linear {
                weight: "fc1.w".into(),
                bias: Some("fc1.b".into()),
            },
            vec![e8],
        )
        .unwrap();
    let e10 = emb_g.add_node("gelu", TensorOp::GELU, vec![e9]).unwrap();
    let e11 = emb_g
        .add_node(
            "fc2",
            TensorOp::Linear {
                weight: "fc2.w".into(),
                bias: None,
            },
            vec![e10],
        )
        .unwrap();
    emb_g.set_outputs(vec![e11]).unwrap();

    let aligner = SimilarityAlign::arcface_112();
    let c_crop = aligner
        .warp_norm_rgba_f32(&q_in.view, &c_lm, &budget)
        .unwrap();
    let g_crop = aligner
        .warp_norm_rgba_f32(&q_in.view, &g_lm, &budget)
        .unwrap();
    let emb_pp = ImagePreprocess::letterbox(ARCFACE_112_SIZE, ARCFACE_112_SIZE, [0.0; 3])
        .with_normalize([0.5; 3], [0.5; 3]);
    let cpu_emb =
        GraphFaceEmbedder::new(cpu, emb_g.clone(), emb_ws.clone(), emb_pp, 128, None).unwrap();
    let gpu_emb = GraphFaceEmbedder::new(
        gpu.clone(),
        emb_g.clone(),
        emb_ws.clone(),
        emb_pp,
        128,
        None,
    )
    .unwrap();
    let c_vec = cpu_emb
        .embed_face(
            &ImageInput::from_view(c_crop.as_view().unwrap(), ColorEncoding::SrgbRgb),
            &budget,
        )
        .unwrap();
    let g_vec = gpu_emb
        .embed_face(
            &ImageInput::from_view(g_crop.as_view().unwrap(), ColorEncoding::SrgbRgb),
            &budget,
        )
        .unwrap();
    let d_face = assert_slice_parity(&g_vec, &c_vec, TOL, "e2e/face_embed");
    assert!((l2_norm_f32(&g_vec).unwrap() - 1.0).abs() < 1e-6);

    // Also run GPU warp_align_to_nchw -> cached GPU FaceEmbedder graph directly!
    let (gpu_aligned, _, _) = gpu
        .warp_align_to_nchw(
            &aligner,
            &q_in.view,
            &g_lm.to_pixels(img_w, img_h).unwrap(),
            WgpuWarpNorm {
                mean: [0.5; 3],
                std: [0.5; 3],
                swap_rb: false,
            },
            &budget,
        )
        .unwrap();
    let emb_cache = gpu
        .upload_graph_weights(&emb_g, Arc::new(emb_ws), &budget)
        .unwrap();
    let (raw_gpu_emb, _, _) = gpu
        .execute_cached(&emb_g, &emb_cache, &[gpu_aligned], &budget)
        .unwrap();
    let g_vec_direct = l2_normalize(raw_gpu_emb[0].as_slice()).unwrap();
    let d_face_direct = assert_slice_parity(&g_vec_direct, &c_vec, TOL, "e2e/face_warp_cached");

    // 2. ImageEmbedder (single & batch)
    let mut img_ws = WeightStore::new();
    img_ws
        .insert("c.w", rand_tensor(&[17, 3, 3, 3], &mut rng, 0.3))
        .unwrap();
    img_ws
        .insert("fc.w", rand_tensor(&[64, 17], &mut rng, 0.3))
        .unwrap();
    img_ws
        .insert("fc.b", rand_tensor(&[64], &mut rng, 0.1))
        .unwrap();
    let mut img_g = VisionGraph::new();
    let ii = img_g.add_input("img").unwrap();
    let ic = img_g
        .add_node(
            "c",
            TensorOp::Conv2d {
                weight: "c.w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [2, 2],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![ii],
        )
        .unwrap();
    let ir = img_g.add_node("relu", TensorOp::ReLU, vec![ic]).unwrap();
    let igap = img_g
        .add_node("gap", TensorOp::GlobalAvgPool { keepdims: false }, vec![ir])
        .unwrap();
    let ifc = img_g
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "fc.w".into(),
                bias: Some("fc.b".into()),
            },
            vec![igap],
        )
        .unwrap();
    img_g.set_outputs(vec![ifc]).unwrap();
    let img_pp = ImagePreprocess::center_crop(32, 32);
    let cpu_ie =
        GraphImageEmbedder::new(cpu, img_g.clone(), img_ws.clone(), img_pp, 64, None).unwrap();
    let gpu_ie = GraphImageEmbedder::new(gpu.clone(), img_g, img_ws, img_pp, 64, None).unwrap();
    let (other_px, _) = paint_face([0.1, 0.7, 0.9], 0.9, -0.2, 150.0, 110.0);
    let other_in =
        ImageInput::from_rgba_f32(img_w, img_h, &other_px, ColorEncoding::SrgbRgb).unwrap();
    let batch_ins = [q_in, other_in];
    let c_batch = cpu_ie.embed_images(&batch_ins, &budget).unwrap();
    let g_batch = gpu_ie.embed_images(&batch_ins, &budget).unwrap();
    let d_ie0 = assert_slice_parity(&g_batch[0], &c_batch[0], TOL, "e2e/img_embed[0]");
    let d_ie1 = assert_slice_parity(&g_batch[1], &c_batch[1], TOL, "e2e/img_embed[1]");
    let mut gallery = Vec::new();
    gallery.extend_from_slice(&g_batch[1]);
    gallery.extend_from_slice(&g_batch[0]);
    let (top, _) = gpu
        .cosine_top_k(&g_batch[0], &gallery, 2, VectorNorm::PreNormalized, &budget)
        .unwrap();
    assert_eq!(top[0].index, 1);
    assert!((top[0].score - 1.0).abs() <= TOL);

    // 3. Segmenter (encoder-decoder with MaxPool2d -> DWConv -> UpsampleNearest2x -> Concat skip -> Conv2d -> Softmax)
    let mut seg_ws = WeightStore::new();
    seg_ws
        .insert("enc.w", rand_tensor(&[6, 3, 3, 3], &mut rng, 0.3))
        .unwrap();
    seg_ws
        .insert("dw.w", rand_tensor(&[6, 1, 3, 3], &mut rng, 0.3))
        .unwrap();
    seg_ws
        .insert("dec.w", rand_tensor(&[3, 12, 1, 1], &mut rng, 0.35))
        .unwrap();
    seg_ws
        .insert("dec.b", rand_tensor(&[3], &mut rng, 0.1))
        .unwrap();
    let mut seg_g = VisionGraph::new();
    let si = seg_g.add_input("img").unwrap();
    let s_enc = seg_g
        .add_node(
            "enc",
            TensorOp::Conv2d {
                weight: "enc.w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [1, 1],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![si],
        )
        .unwrap();
    let s_act = seg_g.add_node("act", TensorOp::ReLU, vec![s_enc]).unwrap();
    let s_pool = seg_g
        .add_node(
            "pool",
            TensorOp::MaxPool2d {
                params: Pool2dParams {
                    kernel: [2, 2],
                    stride: [2, 2],
                    padding: [0, 0],
                },
            },
            vec![s_act],
        )
        .unwrap();
    let s_dw = seg_g
        .add_node(
            "dw",
            TensorOp::DepthwiseConv2d {
                weight: "dw.w".into(),
                bias: None,
                params: Conv2dParams {
                    stride: [1, 1],
                    padding: [1, 1],
                    dilation: [1, 1],
                },
            },
            vec![s_pool],
        )
        .unwrap();
    let s_up = seg_g
        .add_node("up", TensorOp::UpsampleNearest2x, vec![s_dw])
        .unwrap();
    let s_cat = seg_g
        .add_node("cat", TensorOp::Concat { axis: 1 }, vec![s_act, s_up])
        .unwrap();
    let s_dec = seg_g
        .add_node(
            "dec",
            TensorOp::Conv2d {
                weight: "dec.w".into(),
                bias: Some("dec.b".into()),
                params: Conv2dParams::default(),
            },
            vec![s_cat],
        )
        .unwrap();
    let s_sm = seg_g
        .add_node("sm", TensorOp::Softmax { axis: 1 }, vec![s_dec])
        .unwrap();
    seg_g.set_outputs(vec![s_sm]).unwrap();
    let seg_cfg = SegmenterConfig {
        preprocess: ImagePreprocess::letterbox(64, 64, [0.0; 3]),
        class_channel: 1,
        apply_sigmoid: false,
    };
    let cpu_seg = GraphSegmenter::new(cpu, seg_g.clone(), seg_ws.clone(), seg_cfg, None).unwrap();
    let gpu_seg = GraphSegmenter::new(gpu, seg_g, seg_ws, seg_cfg, None).unwrap();
    let c_mask = cpu_seg.segment_mask(&batch_ins[0], &budget).unwrap();
    let g_mask = gpu_seg.segment_mask(&batch_ins[0], &budget).unwrap();
    assert_eq!((g_mask.width, g_mask.height), (64, 64));
    let d_seg = assert_slice_parity(&g_mask.alpha, &c_mask.alpha, TOL, "e2e/segmenter");
    let _sparse = g_mask.to_sparse_mask_u8(&budget).unwrap();

    eprintln!(
        "E2E PARITY face={d_face:.3e} face_warp_cached={d_face_direct:.3e} img0={d_ie0:.3e} img1={d_ie1:.3e} seg={d_seg:.3e}"
    );
}

#[test]
fn embedding_lookup_and_sdpa_cpu_vs_wgpu_parity() {
    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let budget = ResourceBudget::default();
    let cpu = CpuVisionBackend::new_simd()
        .with_max_workers(Some(4))
        .unwrap();
    let mut rng = 0x2703_9901_abcd_ef01u64;

    for (mode_label, mode) in [
        ("staged", GpuStagingMode::Staged),
        ("zerocopy", GpuStagingMode::ZeroCopy),
    ] {
        let tuning = GpuTuning {
            staging_mode: mode,
            ..GpuTuning::for_adapter(raw.adapter_info())
        };
        let gpu = WgpuVisionBackend::with_tuning(Arc::clone(&raw), tuning).unwrap();
        let mut worst = 0.0f32;

        // 1. EmbeddingLookup (with and without position_weight, -0.0, cached, rank-1/2/3).
        let mut emb_ws = WeightStore::new();
        emb_ws
            .insert("tok", rand_tensor(&[37, 19], &mut rng, 0.5))
            .unwrap();
        emb_ws
            .insert("pos", rand_tensor(&[16, 19], &mut rng, 0.3))
            .unwrap();
        let emb_ws = Arc::new(emb_ws);

        for use_pos in [false, true] {
            let mut g = VisionGraph::new();
            let inp = g.add_input("ids").unwrap();
            let out = g
                .add_node(
                    "emb",
                    TensorOp::EmbeddingLookup {
                        weight: "tok".into(),
                        position_weight: use_pos.then(|| "pos".into()),
                    },
                    vec![inp],
                )
                .unwrap();
            g.set_outputs(vec![out]).unwrap();

            let cache = gpu
                .upload_graph_weights(&g, Arc::clone(&emb_ws), &budget)
                .unwrap();
            assert_eq!(cache.len(), if use_pos { 2 } else { 1 });

            for (shape, vals) in [
                (vec![5], vec![-0.0, 0.0, 1.0, 36.0, 17.0]),
                (
                    vec![2, 6],
                    vec![
                        0.0, 3.0, 36.0, 12.0, 7.0, 1.0, -0.0, 5.0, 9.0, 19.0, 22.0, 35.0,
                    ],
                ),
                (
                    vec![2, 2, 3],
                    vec![
                        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 36.0,
                    ],
                ),
                (vec![1, 0], vec![]),
                (vec![0, 8], vec![]),
            ] {
                let x = tensor(&shape, vals);
                let (co, _) = cpu
                    .execute(&g, &emb_ws, std::slice::from_ref(&x), &budget)
                    .unwrap();
                let (go, _, gst) = gpu
                    .execute_with_stats(&g, &emb_ws, std::slice::from_ref(&x), &budget)
                    .unwrap();
                assert_eq!(gst.transfer.vram_live_bytes, 0);
                assert_eq!(go[0].shape(), co[0].shape());
                let d = assert_slice_parity(
                    go[0].as_slice(),
                    co[0].as_slice(),
                    TOL,
                    &format!("{mode_label}/emb/pos={use_pos}/{shape:?}"),
                );
                worst = worst.max(d);

                let (gco, _, gcst) = gpu
                    .execute_cached(&g, &cache, std::slice::from_ref(&x), &budget)
                    .unwrap();
                assert_eq!(gcst.transfer.vram_live_bytes, 0);
                let dc = assert_slice_parity(
                    gco[0].as_slice(),
                    co[0].as_slice(),
                    TOL,
                    &format!("{mode_label}/emb_cached/pos={use_pos}/{shape:?}"),
                );
                worst = worst.max(dc);
            }

            // Direct-input OOB/negative/fractional/NaN fails closed on both CPU and GPU.
            for bad in [37.0f32, -1.0, 2.25, f32::NAN, f32::INFINITY, 16_777_216.0] {
                let x = tensor(&[1, 2], vec![0.0, bad]);
                assert!(
                    cpu.execute(&g, &emb_ws, std::slice::from_ref(&x), &budget)
                        .is_err()
                );
                assert!(
                    gpu.execute(&g, &emb_ws, std::slice::from_ref(&x), &budget)
                        .is_err()
                );
            }
            if use_pos {
                let too_long = tensor(&[1, 17], vec![0.0; 17]);
                assert!(
                    cpu.execute(&g, &emb_ws, std::slice::from_ref(&too_long), &budget)
                        .is_err()
                );
                assert!(
                    gpu.execute(&g, &emb_ws, std::slice::from_ref(&too_long), &budget)
                        .is_err()
                );
            }
        }

        // Computed-intermediate GPU indices (`Add -> EmbeddingLookup`) also fail
        // closed via the on-GPU atomic status word.
        {
            let mut g = VisionGraph::new();
            let a = g.add_input("a").unwrap();
            let b = g.add_input("b").unwrap();
            let sum = g.add_node("sum", TensorOp::Add, vec![a, b]).unwrap();
            let emb = g
                .add_node(
                    "emb",
                    TensorOp::EmbeddingLookup {
                        weight: "tok".into(),
                        position_weight: None,
                    },
                    vec![sum],
                )
                .unwrap();
            g.set_outputs(vec![emb]).unwrap();

            let ok_ins = [
                tensor(&[1, 2], vec![10.0, 20.0]),
                tensor(&[1, 2], vec![5.0, 16.0]),
            ];
            let (co, _) = cpu.execute(&g, &emb_ws, &ok_ins, &budget).unwrap();
            let (go, _) = gpu.execute(&g, &emb_ws, &ok_ins, &budget).unwrap();
            worst = worst.max(assert_slice_parity(
                go[0].as_slice(),
                co[0].as_slice(),
                TOL,
                &format!("{mode_label}/emb_computed_ok"),
            ));

            for delta in [17.0f32, -25.0, 0.5, f32::NAN] {
                let bad_ins = [
                    tensor(&[1, 2], vec![10.0, 20.0]),
                    tensor(&[1, 2], vec![0.0, delta]),
                ];
                assert!(cpu.execute(&g, &emb_ws, &bad_ins, &budget).is_err());
                let g_err = gpu.execute(&g, &emb_ws, &bad_ins, &budget).unwrap_err();
                assert!(
                    matches!(g_err, ImgError::MalformedContainer { .. }),
                    "{mode_label} computed delta={delta}: got {g_err:?}"
                );
            }
        }

        // 2. ScaledDotProductAttention: rank-3 & rank-4, causal & bidirectional,
        // non-power-of-2 d_head (1, 3, 7, 13, 17, 33, 64, 300), Lk > 256, Dv > 256,
        // Lq != Lk, Dk != Dv, explicit scale, and 0-length.
        let empty_ws = WeightStore::new();
        type SdpaCase = (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            bool,
            bool,
            Option<f32>,
        );
        let cases: [SdpaCase; 15] = [
            // (b, h, lq, lk, dk, dv, causal, head_major, scale)
            (1, 1, 5, 5, 1, 1, false, false, None),
            (1, 1, 5, 5, 3, 7, true, false, None),
            (2, 3, 7, 7, 7, 7, true, false, None),
            (2, 3, 7, 11, 13, 17, false, false, Some(0.25)),
            (1, 4, 11, 6, 17, 13, true, false, None),
            (1, 2, 9, 9, 33, 33, true, true, None),
            (2, 4, 12, 12, 64, 64, false, true, None),
            (1, 4, 77, 77, 32, 32, true, false, None),
            (1, 2, 3, 300, 17, 13, false, false, None), // Lk > 256
            (1, 1, 260, 270, 7, 5, true, true, None),   // causal crossing 256
            (1, 1, 4, 9, 13, 300, false, false, None),  // Dv > 256, single tile
            (1, 1, 2, 280, 11, 300, false, true, None), // Lk > 256 AND Dv > 256
            (1, 2, 0, 0, 7, 5, true, false, None),      // 0-length self-attn
            (1, 2, 0, 4, 7, 5, false, true, None),      // 0-length query
            (0, 2, 4, 4, 7, 5, true, false, None),      // 0-batch
        ];
        for (b, h, lq, lk, dk, dv, causal, head_major, scale) in cases {
            let mut g = VisionGraph::new();
            let qi = g.add_input("q").unwrap();
            let ki = g.add_input("k").unwrap();
            let vi = g.add_input("v").unwrap();
            let o = g
                .add_node(
                    "sdpa",
                    TensorOp::ScaledDotProductAttention {
                        num_heads: h,
                        causal,
                        scale,
                    },
                    vec![qi, ki, vi],
                )
                .unwrap();
            g.set_outputs(vec![o]).unwrap();

            let (qs, ks, vs) = if head_major {
                (vec![b, h, lq, dk], vec![b, h, lk, dk], vec![b, h, lk, dv])
            } else {
                (
                    vec![b, lq, h * dk],
                    vec![b, lk, h * dk],
                    vec![b, lk, h * dv],
                )
            };
            let ins = [
                rand_tensor(&qs, &mut rng, 0.8),
                rand_tensor(&ks, &mut rng, 0.8),
                rand_tensor(&vs, &mut rng, 0.8),
            ];
            let (co, _) = cpu.execute(&g, &empty_ws, &ins, &budget).unwrap();
            let (go, _, gst) = gpu
                .execute_with_stats(&g, &empty_ws, &ins, &budget)
                .unwrap();
            assert_eq!(gst.transfer.vram_live_bytes, 0);
            assert_eq!(go[0].shape(), co[0].shape());
            let d = assert_slice_parity(
                go[0].as_slice(),
                co[0].as_slice(),
                TOL,
                &format!(
                    "{mode_label}/sdpa/b={b},h={h},lq={lq},lk={lk},dk={dk},dv={dv},c={causal},hm={head_major}"
                ),
            );
            worst = worst.max(d);
        }

        // Aliased [x, x, x] self-attention + non-finite score parity + Lq>0,Lk=0 error.
        {
            let mut g = VisionGraph::new();
            let xi = g.add_input("x").unwrap();
            let o = g
                .add_node(
                    "sdpa",
                    TensorOp::ScaledDotProductAttention {
                        num_heads: 2,
                        causal: true,
                        scale: None,
                    },
                    vec![xi, xi, xi],
                )
                .unwrap();
            g.set_outputs(vec![o]).unwrap();
            let x = rand_tensor(&[1, 6, 10], &mut rng, 0.7);
            let (co, _) = cpu
                .execute(&g, &empty_ws, std::slice::from_ref(&x), &budget)
                .unwrap();
            let (go, _) = gpu
                .execute(&g, &empty_ws, std::slice::from_ref(&x), &budget)
                .unwrap();
            worst = worst.max(assert_slice_parity(
                go[0].as_slice(),
                co[0].as_slice(),
                TOL,
                &format!("{mode_label}/sdpa_aliased"),
            ));
        }
        {
            let mut g = VisionGraph::new();
            let qi = g.add_input("q").unwrap();
            let ki = g.add_input("k").unwrap();
            let vi = g.add_input("v").unwrap();
            let o = g
                .add_node(
                    "sdpa",
                    TensorOp::ScaledDotProductAttention {
                        num_heads: 1,
                        causal: false,
                        scale: Some(1.0),
                    },
                    vec![qi, ki, vi],
                )
                .unwrap();
            g.set_outputs(vec![o]).unwrap();

            // Single -inf score -> weight 0; +inf / NaN / all -inf -> NaN.
            for (k_vals, tag) in [
                (vec![f32::NEG_INFINITY, 0.0], "one_neginf"),
                (vec![f32::NEG_INFINITY, f32::NEG_INFINITY], "all_neginf"),
                (vec![f32::INFINITY, 0.0], "posinf"),
                (vec![f32::NAN, 0.0], "nan"),
            ] {
                let ins = [
                    tensor(&[1, 1, 1], vec![1.0]),
                    tensor(&[1, 2, 1], k_vals),
                    tensor(&[1, 2, 2], vec![10.0, 20.0, 3.0, -4.0]),
                ];
                let (co, _) = cpu.execute(&g, &empty_ws, &ins, &budget).unwrap();
                let (go, _) = gpu.execute(&g, &empty_ws, &ins, &budget).unwrap();
                assert_slice_parity(
                    go[0].as_slice(),
                    co[0].as_slice(),
                    TOL,
                    &format!("{mode_label}/sdpa_{tag}"),
                );
            }

            let bad_ins = [
                tensor(&[1, 2, 3], vec![0.0; 6]),
                tensor(&[1, 0, 3], vec![]),
                tensor(&[1, 0, 3], vec![]),
            ];
            assert!(cpu.execute(&g, &empty_ws, &bad_ins, &budget).is_err());
            assert!(gpu.execute(&g, &empty_ws, &bad_ins, &budget).is_err());
        }

        eprintln!("PARITY [{mode_label}] EmbeddingLookup+SDPA worst max_abs_diff = {worst:.3e}");
    }
}

#[test]
fn clip_text_embedder_and_provider_wgpu_e2e_parity() {
    use libimg_ai::{
        BackendSelector, ClipBpeTokenizer, ClipTokenizerConfig, GraphTextEmbedder, ProviderKind,
        ProviderPolicy, TextEmbedder, TextEmbedderConfig, TextPooling, cosine_top_k,
    };
    use libimg_hal::{GpuCapabilities, MemoryArchitecture, TargetCapabilities};

    let Some(raw) = acquire_wgpu_backend() else {
        return;
    };
    let budget = ResourceBudget::default();
    let ctx = 24usize;
    let d = 24usize; // 3 heads * d_head=8
    let emb_d = 16usize;
    let tok = ClipBpeTokenizer::from_byte_level_merges(
        [
            ("c", "a"),
            ("ca", "t</w>"),
            ("d", "o"),
            ("do", "g</w>"),
            ("s", "u"),
            ("su", "n</w>"),
        ],
        ClipTokenizerConfig::default().with_context_length(ctx),
        &budget,
    )
    .unwrap();

    let mut rng = 0x2703_c11b_5566_7788u64;
    let mut ws = WeightStore::new();
    let ones = |n: usize| tensor(&[n], vec![1.0; n]);
    ws.insert("tok", rand_tensor(&[tok.vocab_size(), d], &mut rng, 0.25))
        .unwrap();
    ws.insert("pos", rand_tensor(&[ctx, d], &mut rng, 0.1))
        .unwrap();
    ws.insert("ln1", ones(d)).unwrap();
    ws.insert("qw", rand_tensor(&[d, d], &mut rng, 0.12))
        .unwrap();
    ws.insert("kw", rand_tensor(&[d, d], &mut rng, 0.12))
        .unwrap();
    ws.insert("vw", rand_tensor(&[d, d], &mut rng, 0.12))
        .unwrap();
    ws.insert("ow", rand_tensor(&[d, d], &mut rng, 0.12))
        .unwrap();
    ws.insert("ln2", ones(d)).unwrap();
    ws.insert("fc1", rand_tensor(&[d * 2, d], &mut rng, 0.12))
        .unwrap();
    ws.insert("fc2", rand_tensor(&[d, d * 2], &mut rng, 0.12))
        .unwrap();
    ws.insert("lnf", ones(d)).unwrap();
    ws.insert("proj", rand_tensor(&[emb_d, d], &mut rng, 0.2))
        .unwrap();

    let mut g = VisionGraph::new();
    let ids = g.add_input("input_ids").unwrap();
    let x0 = g
        .add_node(
            "emb",
            TensorOp::EmbeddingLookup {
                weight: "tok".into(),
                position_weight: Some("pos".into()),
            },
            vec![ids],
        )
        .unwrap();
    let h1 = g
        .add_node(
            "ln1",
            TensorOp::LayerNorm {
                weight: Some("ln1".into()),
                bias: None,
                eps: 1e-5,
            },
            vec![x0],
        )
        .unwrap();
    let q = g
        .add_node(
            "q",
            TensorOp::Linear {
                weight: "qw".into(),
                bias: None,
            },
            vec![h1],
        )
        .unwrap();
    let k = g
        .add_node(
            "k",
            TensorOp::Linear {
                weight: "kw".into(),
                bias: None,
            },
            vec![h1],
        )
        .unwrap();
    let v = g
        .add_node(
            "v",
            TensorOp::Linear {
                weight: "vw".into(),
                bias: None,
            },
            vec![h1],
        )
        .unwrap();
    let a = g
        .add_node(
            "sdpa",
            TensorOp::ScaledDotProductAttention {
                num_heads: 3,
                causal: true,
                scale: None,
            },
            vec![q, k, v],
        )
        .unwrap();
    let ao = g
        .add_node(
            "o",
            TensorOp::Linear {
                weight: "ow".into(),
                bias: None,
            },
            vec![a],
        )
        .unwrap();
    let x1 = g.add_node("r1", TensorOp::Add, vec![x0, ao]).unwrap();
    let h2 = g
        .add_node(
            "ln2",
            TensorOp::LayerNorm {
                weight: Some("ln2".into()),
                bias: None,
                eps: 1e-5,
            },
            vec![x1],
        )
        .unwrap();
    let m1 = g
        .add_node(
            "fc1",
            TensorOp::Linear {
                weight: "fc1".into(),
                bias: None,
            },
            vec![h2],
        )
        .unwrap();
    let mg = g.add_node("gelu", TensorOp::GELU, vec![m1]).unwrap();
    let m2 = g
        .add_node(
            "fc2",
            TensorOp::Linear {
                weight: "fc2".into(),
                bias: None,
            },
            vec![mg],
        )
        .unwrap();
    let x2 = g.add_node("r2", TensorOp::Add, vec![x1, m2]).unwrap();
    let lnf = g
        .add_node(
            "lnf",
            TensorOp::LayerNorm {
                weight: Some("lnf".into()),
                bias: None,
                eps: 1e-5,
            },
            vec![x2],
        )
        .unwrap();
    g.set_outputs(vec![lnf]).unwrap();

    let cfg = TextEmbedderConfig {
        embedding_dim: emb_d,
        pooling: TextPooling::Eos,
        projection_weight: Some("proj".into()),
    };
    let cpu_te = GraphTextEmbedder::new(
        CpuVisionBackend::new_simd(),
        g.clone(),
        ws.clone(),
        tok.clone(),
        cfg.clone(),
        None,
    )
    .unwrap();
    let gpu_be = WgpuVisionBackend::from_backend_tuned(Arc::clone(&raw)).unwrap();
    let gpu_te = GraphTextEmbedder::new(gpu_be, g, ws, tok, cfg, None).unwrap();

    let queries = ["a cat in the sun", "dog!", "   ", "café 📷"];
    let c_vecs = cpu_te.embed_texts(&queries, &budget).unwrap();
    let g_vecs = gpu_te.embed_texts(&queries, &budget).unwrap();
    let mut worst = 0.0f32;
    let mut gallery = Vec::new();
    for (i, (cv, gv)) in c_vecs.iter().zip(&g_vecs).enumerate() {
        worst = worst.max(assert_slice_parity(gv, cv, TOL, &format!("clip_e2e/q{i}")));
        gallery.extend_from_slice(cv);
    }
    for (i, gv) in g_vecs.iter().enumerate() {
        let top = cosine_top_k(gv, &gallery, 2).unwrap();
        assert_eq!(
            top[0].index, i,
            "query {i} should rank its aligned image first"
        );
        assert!((top[0].score - 1.0).abs() <= TOL);
    }

    // BackendSelector live build: allow_software_gpu=true selects Wgpu;
    // on a software-only host, allow_software_gpu=false falls back to CPU.
    let info = raw.adapter_info();
    let gpu_caps = GpuCapabilities {
        memory_architecture: if info.is_software_fallback {
            MemoryArchitecture::Software
        } else {
            MemoryArchitecture::Discrete
        },
        max_workgroup_size: info.max_workgroup_size,
        max_workgroup_invocations: info.max_workgroup_invocations,
        max_workgroup_storage_bytes: info.max_workgroup_storage_bytes,
        max_buffer_bytes: (info.max_buffer_bytes > 0).then_some(info.max_buffer_bytes),
        max_storage_buffer_binding_size: (info.max_storage_buffer_binding_size > 0)
            .then_some(info.max_storage_buffer_binding_size),
        ..GpuCapabilities::default()
    };
    assert!(info.max_storage_buffer_binding_size > 0);
    let caps = TargetCapabilities::detect().with_gpu(gpu_caps);
    let built_gpu = BackendSelector::new()
        .with_policy(
            ProviderPolicy::prefer_gpu()
                .with_allow_software_gpu(true)
                .with_max_vram_bytes(Some(64 * 1024 * 1024)),
        )
        .build(&caps)
        .unwrap();
    assert_eq!(built_gpu.kind(), ProviderKind::Wgpu);

    if info.is_software_fallback {
        // Even if caller advertises Discrete in caps, runtime build rejects the
        // live software adapter and falls back cleanly to CpuSimd/CpuScalar.
        let spoofed = TargetCapabilities::detect().with_gpu(GpuCapabilities::default());
        let fb = BackendSelector::new().build(&spoofed).unwrap();
        assert!(matches!(
            fb.kind(),
            ProviderKind::CpuSimd | ProviderKind::CpuScalar
        ));
        assert_eq!(fb.fallback_from(), Some(ProviderKind::Wgpu));
    }

    eprintln!("E2E PARITY clip_text_embedder worst max_abs_diff = {worst:.3e}");
}
