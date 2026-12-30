#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

//! Static `naga` WGSL + Metal MSL validation and live GPU/Lavapipe compute,
//! pooling, budget, zero-copy, and edge-case tests for `libimg_wgpu::tensor`.

use std::sync::Arc;

use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_ops::BorderMode;
use libimg_ops::spatial::resolve_border_coord;
use libimg_wgpu::{
    ALL_TENSOR_SHADERS, GpuActivation, GpuAdapterInfo, GpuAttentionParams, GpuConv2dParams,
    GpuCosineMode, GpuCosineParams, GpuDepthwiseConv2dParams, GpuEmbeddingLookupParams,
    GpuMatMulParams, GpuMemoryArchitecture, GpuStagingMode, GpuTensorDispatch, GpuTensorRunner,
    GpuTuning, GpuWarpFilter, GpuWarpRgbToNchwParams, MAX_WORKGROUP_STORAGE_BYTES,
    TENSOR_DEPTHWISE_CONV2D_WGSL, TENSOR_MAX_EXACT_F32_INDEX, TENSOR_MAX_POOL2D_WGSL,
    TENSOR_MAX_WORKGROUP_STORAGE_BYTES, TENSOR_UPSAMPLE_NEAREST_2X_WGSL,
    TENSOR_WARP_RGB_TO_NCHW_WGSL, WgpuBackend, validate_all_tensor_shaders, validate_wgsl,
};

fn next_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

fn rand_vec(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| next_f32(seed) * scale).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32], ctx: &str) -> f32 {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    let mut m = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "{ctx}[{i}]: non-finite gpu={x} ref={y}"
        );
        m = m.max((x - y).abs());
    }
    m
}

fn validate_and_translate_msl(name: &str, entry: &str, source: &str, lang_version: (u8, u8)) {
    use naga::back::msl::{
        BindTarget, BindingMap, EntryPointResourceMap, EntryPointResources, Options,
        PipelineOptions, write_string,
    };
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: WGSL parse failed: {}", e.emit_to_string(source)));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: WGSL validation failed: {e}"));

    let mut resources = BindingMap::default();
    let mut has_wg_mem = false;
    for (_, gv) in module.global_variables.iter() {
        if gv.space == naga::AddressSpace::WorkGroup {
            has_wg_mem = true;
        }
        if let Some(rb) = gv.binding {
            let mutable = matches!(
                gv.space,
                naga::AddressSpace::Storage { access }
                    if access.contains(naga::StorageAccess::STORE)
            );
            resources.insert(
                rb,
                BindTarget {
                    buffer: Some(u8::try_from(rb.binding).expect("binding fits u8")),
                    mutable,
                    ..BindTarget::default()
                },
            );
        }
    }
    let mut per_entry_point_map = EntryPointResourceMap::new();
    per_entry_point_map.insert(
        entry.to_string(),
        EntryPointResources {
            resources,
            immediates_buffer: None,
            sizes_buffer: Some(30),
        },
    );
    let options = Options {
        lang_version,
        per_entry_point_map,
        fake_missing_bindings: false,
        zero_initialize_workgroup_memory: true,
        force_loop_bounding: true,
        ..Options::default()
    };
    let pipeline_options = PipelineOptions {
        entry_point: Some((naga::ShaderStage::Compute, entry.to_string())),
        ..PipelineOptions::default()
    };
    let (msl, translation) = write_string(&module, &info, &options, &pipeline_options)
        .unwrap_or_else(|e| {
            panic!(
                "{name}: MSL {}.{} translation failed: {e}",
                lang_version.0, lang_version.1
            )
        });
    assert!(
        msl.contains("kernel void "),
        "{name}: missing Metal kernel entry point in MSL {}.{}",
        lang_version.0,
        lang_version.1
    );
    assert_eq!(translation.entry_point_names.len(), 1);
    assert!(
        translation.entry_point_names[0].is_ok(),
        "{name}: entry point error: {:?}",
        translation.entry_point_names[0]
    );
    if has_wg_mem {
        assert!(
            msl.contains("threadgroup "),
            "{name}: expected threadgroup memory in MSL"
        );
        assert!(
            msl.contains("threadgroup_barrier"),
            "{name}: expected threadgroup_barrier in MSL"
        );
    }
}

#[test]
fn all_tensor_shaders_validate_wgsl_and_translate_to_metal_msl() {
    let expected: [(&str, usize, u32); 16] = [
        ("tensor_conv2d", 5, 2_048),
        ("tensor_depthwise_conv2d", 5, 0),
        ("tensor_matmul", 5, 2_048),
        ("tensor_folded_batch_norm", 5, 0),
        ("tensor_layer_norm", 5, 1_024),
        ("tensor_activation", 3, 0),
        ("tensor_max_pool2d", 3, 0),
        ("tensor_upsample_nearest_2x", 3, 0),
        ("tensor_global_avg_pool", 3, 1_024),
        ("tensor_softmax", 3, 2_048),
        ("tensor_add", 4, 0),
        ("tensor_concat", 3, 0),
        ("tensor_cosine_similarity", 4, 1_024),
        ("tensor_warp_rgb_to_nchw", 3, 0),
        ("tensor_embedding_lookup", 6, 0),
        ("tensor_scaled_dot_product_attention", 5, 2_048),
    ];
    assert_eq!(ALL_TENSOR_SHADERS.len(), expected.len());
    let validated = validate_all_tensor_shaders().expect("all tensor shaders must validate");
    assert_eq!(validated.len(), expected.len());
    for (v, &(name, bindings, wg_bytes)) in validated.iter().zip(&expected) {
        assert_eq!(v.name, name);
        assert_eq!(v.entry_points, [name]);
        assert_eq!(v.global_binding_count, bindings, "{name}: bindings");
        assert_eq!(v.workgroup_storage_bytes, wg_bytes, "{name}: wg bytes");
        assert!(v.workgroup_storage_bytes <= TENSOR_MAX_WORKGROUP_STORAGE_BYTES);
        assert!(v.workgroup_storage_bytes <= MAX_WORKGROUP_STORAGE_BYTES);
    }

    for lang_version in [(2, 3), (3, 0), (3, 1), (3, 2)] {
        for desc in ALL_TENSOR_SHADERS {
            validate_and_translate_msl(desc.name, desc.entry_point, desc.source, lang_version);
        }
        // Also verify specialized 2D workgroups for the 4 shared-memory-free spatial shaders.
        for (name, src) in [
            ("tensor_depthwise_conv2d", TENSOR_DEPTHWISE_CONV2D_WGSL),
            ("tensor_max_pool2d", TENSOR_MAX_POOL2D_WGSL),
            (
                "tensor_upsample_nearest_2x",
                TENSOR_UPSAMPLE_NEAREST_2X_WGSL,
            ),
            ("tensor_warp_rgb_to_nchw", TENSOR_WARP_RGB_TO_NCHW_WGSL),
        ] {
            for [wx, wy] in [[8, 8], [16, 16], [32, 8], [32, 16]] {
                let tuned = src.replacen(
                    "@compute @workgroup_size(16, 16, 1)",
                    &format!("@compute @workgroup_size({wx}, {wy}, 1)"),
                    1,
                );
                let info = validate_wgsl(name, &tuned).expect("specialized WGSL valid");
                assert_eq!(info.workgroup_sizes, [[wx, wy, 1]]);
                assert_eq!(info.workgroup_storage_bytes, 0);
                validate_and_translate_msl(name, name, &tuned, lang_version);
            }
        }
    }
}

fn ref_grouped_conv2d(
    src: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: GpuConv2dParams,
) -> Vec<f32> {
    let [n, cin, ih, iw] = p.input_nchw;
    let [kh, kw] = p.kernel;
    let [sh, sw] = p.stride;
    let [ph, pw] = p.padding;
    let [dh, dw] = p.dilation;
    let oh = (ih + 2 * ph - ((kh - 1) * dh + 1)) / sh + 1;
    let ow = (iw + 2 * pw - ((kw - 1) * dw + 1)) / sw + 1;
    let cin_g = cin / p.groups;
    let cout_g = p.cout / p.groups;
    let mut out = vec![0.0f32; n * p.cout * oh * ow];
    for bi in 0..n {
        for oc in 0..p.cout {
            let g = oc / cout_g;
            for y in 0..oh {
                for x in 0..ow {
                    let mut acc = bias.map_or(0.0f64, |b| f64::from(b[oc]));
                    for ic_g in 0..cin_g {
                        let ic = g * cin_g + ic_g;
                        for ky in 0..kh {
                            let yp = y * sh + ky * dh;
                            if yp < ph || yp - ph >= ih {
                                continue;
                            }
                            for kx in 0..kw {
                                let xp = x * sw + kx * dw;
                                if xp < pw || xp - pw >= iw {
                                    continue;
                                }
                                let sv = src[((bi * cin + ic) * ih + (yp - ph)) * iw + (xp - pw)];
                                let wv = weight[((oc * cin_g + ic_g) * kh + ky) * kw + kx];
                                acc += f64::from(sv) * f64::from(wv);
                            }
                        }
                    }
                    out[((bi * p.cout + oc) * oh + y) * ow + x] = acc as f32;
                }
            }
        }
    }
    out
}

#[test]
fn grouped_conv2d_and_matmul_broadcast_and_k_zero() {
    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    let runner = GpuTensorRunner::with_adapter_tuning(backend).expect("tensor runner");
    let budget = ResourceBudget::strict();
    let mut rng = 0x51a7_c0de_1234_5678;

    for (cin, cout, groups, kernel, stride, padding, dilation, with_bias) in [
        (6, 8, 2, [3, 3], [1, 1], [1, 1], [1, 1], true),
        (9, 18, 3, [3, 2], [2, 1], [1, 2], [2, 3], false),
        (5, 5, 5, [3, 3], [2, 2], [1, 1], [1, 1], true),
    ] {
        let p = GpuConv2dParams {
            input_nchw: [2, cin, 11, 13],
            cout,
            kernel,
            stride,
            padding,
            dilation,
            groups,
        };
        let src = rand_vec(2 * cin * 11 * 13, &mut rng, 0.7);
        let w = rand_vec(cout * (cin / groups) * kernel[0] * kernel[1], &mut rng, 0.5);
        let b = with_bias.then(|| rand_vec(cout, &mut rng, 0.3));
        let expected = ref_grouped_conv2d(&src, &w, b.as_deref(), p);

        let mut sess = runner.begin_session(&budget).unwrap();
        let s_in = sess.upload_f32(&src).unwrap();
        let s_w = sess.upload_f32(&w).unwrap();
        let s_b = b.as_ref().map(|bv| sess.upload_f32(bv).unwrap());
        let s_out = sess
            .dispatch(&GpuTensorDispatch::Conv2d {
                input: s_in.into(),
                weight: s_w.into(),
                bias: s_b.map(Into::into),
                params: p,
            })
            .unwrap();
        let mut req = vec![s_out];
        if groups == cin && cout == cin {
            let s_dw = sess
                .dispatch(&GpuTensorDispatch::DepthwiseConv2d {
                    input: s_in.into(),
                    weight: s_w.into(),
                    bias: s_b.map(Into::into),
                    params: GpuDepthwiseConv2dParams {
                        input_nchw: p.input_nchw,
                        kernel,
                        stride,
                        padding,
                        dilation,
                    },
                })
                .unwrap();
            req.push(s_dw);
        }
        let (outs, stats) = sess.finish_and_read(&req).unwrap();
        assert_eq!(stats.transfer.vram_live_bytes, 0);
        let d = max_abs_diff(&outs[0], &expected, &format!("grouped_conv g={groups}"));
        assert!(d <= 1e-4, "grouped_conv g={groups} diff={d}");
        if outs.len() == 2 {
            let d_dw = max_abs_diff(&outs[1], &expected, "dw_vs_grouped");
            assert!(d_dw <= 1e-4, "dw_vs_grouped diff={d_dw}");
        }
    }

    // Invalid groups rejected before allocating output.
    {
        let mut sess = runner.begin_session(&budget).unwrap();
        let s_in = sess.upload_f32(&[0.0; 5]).unwrap();
        let s_w = sess.upload_f32(&[0.0; 4]).unwrap();
        let before = sess.buffers_created();
        let err = sess.dispatch(&GpuTensorDispatch::Conv2d {
            input: s_in.into(),
            weight: s_w.into(),
            bias: None,
            params: GpuConv2dParams {
                input_nchw: [1, 5, 1, 1],
                cout: 4,
                kernel: [1, 1],
                stride: [1, 1],
                padding: [0, 0],
                dilation: [1, 1],
                groups: 2,
            },
        });
        assert!(err.is_err());
        assert_eq!(sess.buffers_created(), before);
    }

    // Batched MatMul with broadcast_b + transpose_b + bias, plus k == 0 with/without bias.
    {
        let (batch, m, n, k) = (3, 17, 19, 23);
        let a = rand_vec(batch * m * k, &mut rng, 0.5);
        let b = rand_vec(n * k, &mut rng, 0.5);
        let bias = rand_vec(n, &mut rng, 0.25);
        let mut expected = vec![0.0f32; batch * m * n];
        for bi in 0..batch {
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for t in 0..k {
                        acc += f64::from(a[(bi * m + r) * k + t]) * f64::from(b[c * k + t]);
                    }
                    expected[(bi * m + r) * n + c] = (acc + f64::from(bias[c])) as f32;
                }
            }
        }
        let mut sess = runner.begin_session(&budget).unwrap();
        let sa = sess.upload_f32(&a).unwrap();
        let sb = sess.upload_f32(&b).unwrap();
        let sbias = sess.upload_f32(&bias).unwrap();
        let empty = sess.upload_f32(&[]).unwrap();
        let s_mm = sess
            .dispatch(&GpuTensorDispatch::MatMul {
                a: sa.into(),
                b: sb.into(),
                bias: Some(sbias.into()),
                params: GpuMatMulParams {
                    batch,
                    m,
                    n,
                    k,
                    transpose_b: true,
                    broadcast_b: true,
                },
            })
            .unwrap();
        let s_k0_zero = sess
            .dispatch(&GpuTensorDispatch::MatMul {
                a: empty.into(),
                b: empty.into(),
                bias: None,
                params: GpuMatMulParams {
                    batch: 2,
                    m: 3,
                    n,
                    k: 0,
                    transpose_b: false,
                    broadcast_b: false,
                },
            })
            .unwrap();
        let s_k0_bias = sess
            .dispatch(&GpuTensorDispatch::MatMul {
                a: empty.into(),
                b: empty.into(),
                bias: Some(sbias.into()),
                params: GpuMatMulParams {
                    batch: 2,
                    m: 3,
                    n,
                    k: 0,
                    transpose_b: true,
                    broadcast_b: true,
                },
            })
            .unwrap();
        let (outs, stats) = sess.finish_and_read(&[s_mm, s_k0_zero, s_k0_bias]).unwrap();
        assert_eq!(stats.transfer.vram_live_bytes, 0);
        assert!(max_abs_diff(&outs[0], &expected, "matmul_broadcast") <= 1e-4);
        assert!(outs[1].iter().all(|&v| v == 0.0));
        for row in outs[2].chunks_exact(n) {
            assert_eq!(row, bias.as_slice());
        }
    }
}

#[test]
fn buffer_pool_reuse_flush_reclaim_oom_and_zero_copy_parity() {
    // Verify Apple Silicon unified-memory tuning derivation.
    let apple_info = GpuAdapterInfo {
        vendor: "apple".into(),
        vendor_id: 0x106b,
        adapter: "Apple M4 Max".into(),
        device_id: 0,
        device_type: "IntegratedGpu".into(),
        backend: "Metal".into(),
        driver_version: "1.0".into(),
        unified_memory: true,
        is_software_fallback: false,
        supports_timestamp_query: true,
        memory_architecture: GpuMemoryArchitecture::Unified,
        supports_mappable_primary_buffers: true,
        is_apple_gpu: true,
        max_workgroup_size: [1024, 1024, 1024],
        max_workgroup_invocations: 1024,
        max_workgroup_storage_bytes: 32_768,
        max_buffer_bytes: 1 << 30,
        max_storage_buffer_binding_size: 1 << 30,
    };
    let apple_tuning = GpuTuning::for_adapter(&apple_info);
    assert_eq!(apple_tuning.staging_mode, GpuStagingMode::ZeroCopy);
    assert_eq!(apple_tuning.staging_alignment_bytes, 16_384);
    assert_eq!(apple_tuning.workgroup_2d, [16, 16]);

    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    let staged_runner = GpuTensorRunner::with_tuning(
        Arc::clone(&backend),
        GpuTuning {
            workgroup_2d: [8, 8],
            staging_mode: GpuStagingMode::Staged,
            ..GpuTuning::default()
        },
    )
    .unwrap();
    let zc_runner = GpuTensorRunner::with_tuning(
        Arc::clone(&backend),
        GpuTuning {
            workgroup_2d: [16, 16],
            staging_mode: GpuStagingMode::ZeroCopy,
            ..GpuTuning::default()
        },
    )
    .unwrap();
    assert!(!staged_runner.uses_zero_copy_staging());
    assert_eq!(
        zc_runner.uses_zero_copy_staging(),
        backend.mappable_primary_buffers_enabled()
    );

    // 10-stage ReLU chain: buffer pool reuses dead slots & keeps peak far below 10 * S.
    let n = 4_096usize;
    let s_bytes = (n * 4) as u64; // 16 KiB
    let mut rng = 0xdead_beef_cafe_0001;
    let input = rand_vec(n, &mut rng, 2.0);
    let budget = ResourceBudget::strict();

    let run_chain = |runner: &GpuTensorRunner| {
        let mut sess = runner.begin_session(&budget).unwrap();
        let mut cur = sess.upload_f32(&input).unwrap();
        for _ in 0..10 {
            let next = sess
                .dispatch(&GpuTensorDispatch::Activation {
                    input: cur.into(),
                    kind: GpuActivation::Relu,
                })
                .unwrap();
            sess.release(cur).unwrap();
            cur = next;
        }
        // Request duplicate output slot to verify single readback.
        sess.finish_and_read(&[cur, cur]).unwrap()
    };
    let (staged_outs, staged_stats) = run_chain(&staged_runner);
    let (zc_outs, zc_stats) = run_chain(&zc_runner);
    assert_eq!(staged_outs[0], staged_outs[1]);
    assert_eq!(staged_outs[0], zc_outs[0]);
    assert_eq!(staged_stats.transfer.readback_count, 1);
    assert_eq!(zc_stats.transfer.readback_count, 1);
    assert_eq!(staged_stats.transfer.vram_live_bytes, 0);
    assert_eq!(zc_stats.transfer.vram_live_bytes, 0);
    assert_eq!(staged_stats.peak_active_bytes, 2 * s_bytes);
    assert_eq!(zc_stats.peak_active_bytes, 2 * s_bytes);
    assert!(staged_stats.pool_reuses >= 8, "{staged_stats:?}");
    assert!(zc_stats.pool_reuses >= 8, "{zc_stats:?}");
    assert!(staged_stats.transfer.vram_peak_bytes < 4 * s_bytes);
    assert!(zc_stats.transfer.vram_peak_bytes < 4 * s_bytes);

    // Tight-budget flush-before-destroy reclamation + staged readback fallback.
    // Input 16 KiB -> ReLU 16 KiB (release input) -> Upsample2x 64 KiB (release ReLU)
    // -> staged readback 64 KiB.
    // Without flushing the dead 16 KiB buffers, 16 + 64 + 64 = 144 KiB > 130 KiB.
    {
        let mut tight = ResourceBudget::strict();
        tight.max_live_bytes = 130 * 1024;
        tight.max_total_bytes = 1024 * 1024;
        let mut sess = staged_runner.begin_session(&tight).unwrap();
        let s0 = sess.upload_f32(&input).unwrap(); // 16 KiB
        let s1 = sess
            .dispatch(&GpuTensorDispatch::Activation {
                input: s0.into(),
                kind: GpuActivation::Relu,
            })
            .unwrap(); // 16 KiB
        sess.release(s0).unwrap();
        let s2 = sess
            .dispatch(&GpuTensorDispatch::UpsampleNearest2x {
                input: s1.into(),
                input_nchw: [1, 1, 64, 64],
            })
            .unwrap(); // 64 KiB
        sess.release(s1).unwrap();
        let (outs, stats) = sess.finish_and_read(&[s2]).unwrap();
        assert_eq!(outs[0].len(), 128 * 128);
        assert!(
            stats.flushes >= 1,
            "expected flush-before-destroy: {stats:?}"
        );
        assert!(stats.transfer.vram_peak_bytes <= tight.max_live_bytes);
        assert_eq!(stats.transfer.vram_live_bytes, 0);
        for y in 0..128 {
            for x in 0..128 {
                let want = input[(y / 2) * 64 + (x / 2)].max(0.0);
                assert_eq!(outs[0][y * 128 + x], want);
            }
        }
    }

    // Fail-closed OOM strictly BEFORE `device.create_buffer`.
    {
        let mut tiny = ResourceBudget::strict();
        tiny.max_live_bytes = 1024;
        tiny.max_total_bytes = 4096;
        let mut sess = staged_runner.begin_session(&tiny).unwrap();
        let err = sess.upload_f32(&vec![1.0; 512]).unwrap_err(); // 2048 B > 1024 B
        assert!(matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ));
        assert_eq!(sess.buffers_created(), 0);

        // Upload 512 B, then try to upsample to 2048 B -> fails with buffers_created unchanged.
        let s0 = sess.upload_f32(&vec![1.0; 128]).unwrap();
        assert_eq!(sess.buffers_created(), 1);
        let err = sess
            .dispatch(&GpuTensorDispatch::UpsampleNearest2x {
                input: s0.into(),
                input_nchw: [1, 2, 8, 8],
            })
            .unwrap_err();
        assert!(matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ));
        assert_eq!(sess.buffers_created(), 1);
        drop(sess);

        // Reserved live bytes > max_live_bytes fails immediately.
        let err = staged_runner.begin_session_with_reserved(&tiny, 2048);
        assert!(matches!(
            err,
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        // `GpuTuning::memory_budget_bytes` clamps `ResourceBudget::max_live_bytes`.
        let capped = GpuTensorRunner::with_tuning(
            Arc::clone(&backend),
            GpuTuning {
                memory_budget_bytes: Some(256),
                ..GpuTuning::default()
            },
        )
        .unwrap();
        let mut cs = capped.begin_session(&budget).unwrap();
        assert!(cs.upload_f32(&[0.0; 128]).is_err());
        assert_eq!(cs.buffers_created(), 0);

        // Subsequent session on the same backend remains healthy after aborted upload.
        let mut ok_sess = staged_runner.begin_session(&budget).unwrap();
        let a = ok_sess.upload_f32(&[-1.0, 2.0, -0.0, 3.5]).unwrap();
        let b = ok_sess
            .dispatch(&GpuTensorDispatch::Activation {
                input: a.into(),
                kind: GpuActivation::Relu,
            })
            .unwrap();
        ok_sess.release(a).unwrap();
        assert!(ok_sess.release(a).is_err(), "double release must fail");
        assert!(
            ok_sess
                .dispatch(&GpuTensorDispatch::Activation {
                    input: a.into(),
                    kind: GpuActivation::Relu,
                })
                .is_err(),
            "use-after-release must fail"
        );
        let (outs, stats) = ok_sess.finish_and_read(&[b]).unwrap();
        assert_eq!(outs[0], vec![0.0, 2.0, 0.0, 3.5]);
        assert_eq!(outs[0][2].to_bits(), 0);
        assert_eq!(stats.transfer.vram_live_bytes, 0);
    }

    // Cross-backend external GpuTensorBuffer rejected.
    {
        let other_be = Arc::new(WgpuBackend::new().expect("second wgpu backend"));
        let other_runner = GpuTensorRunner::new(other_be).unwrap();
        let foreign = other_runner.upload_f32(&[1.0, 2.0], &budget).unwrap();
        let mut sess = staged_runner.begin_session(&budget).unwrap();
        let err = sess.dispatch(&GpuTensorDispatch::Activation {
            input: (&foreign).into(),
            kind: GpuActivation::Relu,
        });
        assert!(err.is_err());
        assert_eq!(sess.buffers_created(), 0);
    }
}

#[test]
fn warp_rgb_to_nchw_rgb3_rgba4_nearest_bilinear_and_validation() {
    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    let runner = GpuTensorRunner::with_adapter_tuning(backend).unwrap();
    let budget = ResourceBudget::strict();

    let (sw, sh) = (5u32, 4u32);
    let mut rgb3 = Vec::with_capacity((sw * sh * 3) as usize);
    let mut rgba4 = Vec::with_capacity((sw * sh * 4) as usize);
    for y in 0..sh {
        for x in 0..sw {
            let (r, g, b) = if x == 1 && y == 1 {
                (f32::NAN, f32::INFINITY, f32::NEG_INFINITY)
            } else {
                (x as f32 * 0.2, y as f32 * 0.25, (x + y) as f32 * 0.1)
            };
            rgb3.extend_from_slice(&[r, g, b]);
            rgba4.extend_from_slice(&[r, g, b, 0.77]);
        }
    }
    let inv_affine = [0.7, -0.35, -0.8, 0.25, 0.85, -0.6];
    let fill = [0.1, 0.2, 0.3];
    let mean = [0.4, 0.5, 0.6];
    let std = [0.5, 0.25, 0.8];

    for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
        for filter in [GpuWarpFilter::Bilinear, GpuWarpFilter::Nearest] {
            for swap_rb in [false, true] {
                let p3 = GpuWarpRgbToNchwParams {
                    src_width: sw,
                    src_height: sh,
                    src_channels: 3,
                    out_width: 9,
                    out_height: 7,
                    inv_affine,
                    filter,
                    border,
                    fill_rgb: fill,
                    swap_rb,
                    mean,
                    std,
                };
                let p4 = GpuWarpRgbToNchwParams {
                    src_channels: 4,
                    ..p3
                };
                let (o3, st3) = runner.warp_rgb_to_nchw(&rgb3, p3, &budget).unwrap();
                let (o4, st4) = runner.warp_rgb_to_nchw(&rgba4, p4, &budget).unwrap();
                assert_eq!(st3.transfer.vram_live_bytes, 0);
                assert_eq!(st4.transfer.vram_live_bytes, 0);
                assert_eq!(o3, o4, "RGB3 and RGBA4 must match identically");

                // CPU reference check.
                let fetch = |ix: isize, iy: isize| -> [f32; 3] {
                    match (
                        resolve_border_coord(ix, sw as usize, border),
                        resolve_border_coord(iy, sh as usize, border),
                    ) {
                        (Some(cx), Some(cy)) => {
                            let base = (cy * sw as usize + cx) * 3;
                            core::array::from_fn(|c| {
                                let v = rgb3[base + c];
                                if v.is_finite() { v } else { 0.0 }
                            })
                        }
                        _ => fill,
                    }
                };
                let plane = 9 * 7;
                let mut expected = vec![0.0f32; 3 * plane];
                for dy in 0..7 {
                    for dx in 0..9 {
                        let sx =
                            inv_affine[0] * dx as f64 + inv_affine[1] * dy as f64 + inv_affine[2];
                        let sy =
                            inv_affine[3] * dx as f64 + inv_affine[4] * dy as f64 + inv_affine[5];
                        let mut c = match filter {
                            GpuWarpFilter::Nearest => {
                                fetch((sx + 0.5).floor() as isize, (sy + 0.5).floor() as isize)
                            }
                            GpuWarpFilter::Bilinear => {
                                let x0 = sx.floor() as isize;
                                let y0 = sy.floor() as isize;
                                let tx = (sx - sx.floor()) as f32;
                                let ty = (sy - sy.floor()) as f32;
                                let p00 = fetch(x0, y0);
                                let p10 = fetch(x0 + 1, y0);
                                let p01 = fetch(x0, y0 + 1);
                                let p11 = fetch(x0 + 1, y0 + 1);
                                core::array::from_fn(|k| {
                                    (p00[k] * (1.0 - tx) * (1.0 - ty) + p10[k] * tx * (1.0 - ty))
                                        + (p01[k] * (1.0 - tx) * ty + p11[k] * tx * ty)
                                })
                            }
                        };
                        if swap_rb {
                            c.swap(0, 2);
                        }
                        let di = dy * 9 + dx;
                        for k in 0..3 {
                            expected[k * plane + di] = (c[k] - mean[k]) * (1.0 / std[k]);
                        }
                    }
                }
                let d = max_abs_diff(
                    &o3,
                    &expected,
                    &format!("warp {border:?} {filter:?} swap={swap_rb}"),
                );
                assert!(
                    d <= 1e-4,
                    "warp {border:?} {filter:?} swap={swap_rb} diff={d}"
                );
            }
        }
    }

    // 1x1 source with extreme translation.
    let p_1x1 = GpuWarpRgbToNchwParams {
        src_width: 1,
        src_height: 1,
        src_channels: 3,
        out_width: 2,
        out_height: 2,
        inv_affine: [1.0, 0.0, 1.0e12, 0.0, 1.0, -1.0e12],
        filter: GpuWarpFilter::Bilinear,
        border: BorderMode::Reflect,
        fill_rgb: [0.0; 3],
        swap_rb: false,
        mean: [0.0; 3],
        std: [1.0; 3],
    };
    let (o_1x1, _) = runner
        .warp_rgb_to_nchw(&[0.25, 0.5, 0.75], p_1x1, &budget)
        .unwrap();
    assert_eq!(o_1x1[..4], [0.25; 4]);
    assert_eq!(o_1x1[4..8], [0.5; 4]);
    assert_eq!(o_1x1[8..12], [0.75; 4]);

    // Validation failures.
    for bad in [
        GpuWarpRgbToNchwParams {
            src_channels: 2,
            ..p_1x1
        },
        GpuWarpRgbToNchwParams {
            src_width: 0,
            ..p_1x1
        },
        GpuWarpRgbToNchwParams {
            std: [0.0, 1.0, 1.0],
            ..p_1x1
        },
        GpuWarpRgbToNchwParams {
            std: [-1.0, 1.0, 1.0],
            ..p_1x1
        },
        GpuWarpRgbToNchwParams {
            std: [f32::NAN, 1.0, 1.0],
            ..p_1x1
        },
        GpuWarpRgbToNchwParams {
            std: [1.0e-40, 1.0, 1.0],
            ..p_1x1
        },
        GpuWarpRgbToNchwParams {
            inv_affine: [f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
            ..p_1x1
        },
    ] {
        assert!(bad.validate().is_err());
    }
}

#[test]
fn cosine_similarity_direct_edge_cases() {
    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    let runner = GpuTensorRunner::with_adapter_tuning(backend).unwrap();
    let budget = ResourceBudget::strict();

    // dim == 0
    let (pre0, _) = runner
        .cosine_similarity(
            &[],
            &[],
            GpuCosineParams {
                num_queries: 2,
                rows: 3,
                dim: 0,
                mode: GpuCosineMode::PreNormalized,
            },
            &budget,
        )
        .unwrap();
    assert_eq!(pre0, vec![0.0; 6]);
    let (norm0, _) = runner
        .cosine_similarity(
            &[],
            &[],
            GpuCosineParams {
                num_queries: 2,
                rows: 3,
                dim: 0,
                mode: GpuCosineMode::Normalize,
            },
            &budget,
        )
        .unwrap();
    assert_eq!(norm0.len(), 6);
    assert!(norm0.iter().all(|v| v.is_nan()));

    // rows == 0 allocates 0 bytes for output.
    let (empty, st) = runner
        .cosine_similarity(
            &[1.0, 0.0],
            &[],
            GpuCosineParams {
                num_queries: 1,
                rows: 0,
                dim: 2,
                mode: GpuCosineMode::Normalize,
            },
            &budget,
        )
        .unwrap();
    assert!(empty.is_empty());
    assert_eq!(st.transfer.vram_live_bytes, 0);

    // Multi-query (Q=3) with NaN, ±Inf, 0*Inf, zero-norm, and extreme scales (1e30, 1e-30).
    let queries = [
        1.0, 0.0, // q0: unit x
        0.0, 0.0, // q1: zero-norm
        1.0e30, 1.0e30, // q2: huge scale
    ];
    let matrix = [
        1.0,
        0.0, // r0: unit x
        0.0,
        1.0, // r1: orthogonal
        0.0,
        0.0, // r2: zero-norm
        f32::NAN,
        1.0, // r3: NaN
        1.0,
        f32::INFINITY, // r4: Inf (0*Inf against q0!)
        1.0e-30,
        1.0e-30, // r5: tiny scale
        -1.0e30,
        -1.0e30, // r6: opposite huge scale
    ];
    let ext_mat = runner.upload_f32(&matrix, &budget).unwrap();
    let mut sess = runner
        .begin_session_with_reserved(&budget, ext_mat.allocated_bytes())
        .unwrap();
    let q = sess.upload_f32(&queries).unwrap();
    let out_norm = sess
        .dispatch(&GpuTensorDispatch::CosineSimilarity {
            queries: q.into(),
            matrix: (&ext_mat).into(),
            params: GpuCosineParams {
                num_queries: 3,
                rows: 7,
                dim: 2,
                mode: GpuCosineMode::Normalize,
            },
        })
        .unwrap();
    let out_pre = sess
        .dispatch(&GpuTensorDispatch::CosineSimilarity {
            queries: q.into(),
            matrix: (&ext_mat).into(),
            params: GpuCosineParams {
                num_queries: 3,
                rows: 7,
                dim: 2,
                mode: GpuCosineMode::PreNormalized,
            },
        })
        .unwrap();
    let (outs, stats) = sess.finish_and_read(&[out_norm, out_pre]).unwrap();
    assert_eq!(stats.transfer.vram_live_bytes, 0);
    let sn = &outs[0];
    let sp = &outs[1];

    assert!((sn[0] - 1.0).abs() < 1e-6);
    assert_eq!(sn[1], 0.0);
    assert!(sn[2].is_nan(), "zero-norm row must be NaN");
    assert!(sn[3].is_nan(), "NaN row must be NaN");
    assert!(sn[4].is_nan(), "Inf row must be NaN");
    assert!((sn[5] - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    assert!((sn[6] + core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
    assert!(
        sn[7..14].iter().all(|v| v.is_nan()),
        "zero-norm query -> NaN"
    );
    assert!((sn[14 + 5] - 1.0).abs() < 1e-5, "1e30 vs 1e-30: {}", sn[19]);
    assert!((sn[14 + 6] + 1.0).abs() < 1e-5, "1e30 vs -1e30: {}", sn[20]);

    assert_eq!(sp[0], 1.0);
    assert_eq!(sp[1], 0.0);
    assert_eq!(sp[2], 0.0);
    assert!(sp[3].is_nan());
    assert!(sp[4].is_nan(), "0 * Inf must yield NaN in PreNormalized");
}

#[test]
fn tight_live_reclaims_oversized_pool_buffer_and_prevalidates_helpers() {
    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    let runner = GpuTensorRunner::with_tuning(
        backend,
        GpuTuning {
            staging_mode: GpuStagingMode::Staged,
            ..GpuTuning::default()
        },
    )
    .expect("staged tensor runner");

    // 64 KiB live input + 64 KiB dead pooled buffer fills max_live_bytes exactly,
    // while max_total_bytes has plenty of headroom. A tiny GlobalAvgPool output
    // must flush and reclaim the oversized pooled buffer rather than pinning it
    // (which would starve both its uniform upload and a subsequent 96 KiB upload).
    let buf_elems = 128 * 128; // 64 KiB
    let buf_bytes = (buf_elems * 4) as u64;
    let tight_live_budget = ResourceBudget {
        max_live_bytes: 2 * buf_bytes,
        max_total_bytes: 16 * 1024 * 1024,
        ..ResourceBudget::strict()
    };
    let a_data = vec![1.0f32; buf_elems];
    let b_data = vec![3.5f32; buf_elems];
    let mut sess = runner.begin_session(&tight_live_budget).unwrap();
    let a = sess.upload_f32(&a_data).unwrap();
    let b = sess.upload_f32(&b_data).unwrap();
    sess.release(a).unwrap();
    let gap = sess
        .dispatch(&GpuTensorDispatch::GlobalAvgPool {
            input: b.into(),
            input_nchw: [1, 1, 128, 128],
        })
        .expect("tight_live must reclaim oversized pooled buffer instead of pinning it");
    sess.release(b).unwrap();
    // 96 KiB fits alongside the tiny 4 B `gap` output, but would not fit if `gap` pinned 64 KiB.
    let c = sess
        .upload_f32(&vec![2.0f32; (buf_elems * 3) / 2])
        .expect("96 KiB upload must fit alongside reclaimed tiny GlobalAvgPool slot");
    sess.release(c).unwrap();
    let (outs, stats) = sess.finish_and_read(&[gap]).unwrap();
    assert_eq!(outs[0].len(), 1);
    assert!((outs[0][0] - 3.5).abs() < 1e-6);
    assert_eq!(stats.pool_reuses, 0);
    assert!(stats.flushes >= 1);
    assert_eq!(stats.transfer.vram_live_bytes, 0);

    // Convenience helpers must validate dims/lengths before uploading (even with 0-byte budget).
    let zero_budget = ResourceBudget {
        max_live_bytes: 0,
        max_total_bytes: 0,
        ..ResourceBudget::strict()
    };
    let cos_err = runner
        .cosine_similarity(
            &[1.0, 2.0, 3.0],
            &[1.0, 2.0],
            GpuCosineParams {
                num_queries: 1,
                rows: 1,
                dim: 2,
                mode: GpuCosineMode::PreNormalized,
            },
            &zero_budget,
        )
        .unwrap_err();
    assert!(
        matches!(cos_err, ImgError::MalformedContainer { .. }),
        "expected Malformed before upload, got {cos_err:?}"
    );
    let warp_err = runner
        .warp_rgb_to_nchw(
            &[1.0, 2.0],
            GpuWarpRgbToNchwParams {
                src_width: 2,
                src_height: 2,
                src_channels: 3,
                out_width: 2,
                out_height: 2,
                inv_affine: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                filter: GpuWarpFilter::Bilinear,
                border: BorderMode::Clamp,
                fill_rgb: [0.0; 3],
                swap_rb: false,
                mean: [0.0; 3],
                std: [1.0; 3],
            },
            &zero_budget,
        )
        .unwrap_err();
    assert!(
        matches!(warp_err, ImgError::MalformedContainer { .. }),
        "expected Malformed before upload, got {warp_err:?}"
    );
}

#[test]
fn embedding_lookup_and_sdpa_direct_session_and_oob() {
    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    let budget = ResourceBudget::default();
    let table = vec![
        1.0f32, 2.0, 3.0, // row 0
        10.0, 20.0, 30.0, // row 1
        -4.0, -5.0, -6.0, // row 2
        0.5, 1.5, 2.5, // row 3
    ];
    let pos = vec![
        0.1f32, 0.2, 0.3, // pos 0
        100.0, 200.0, 300.0, // pos 1
        7.0, 8.0, 9.0, // pos 2
    ];

    for mode in [GpuStagingMode::Staged, GpuStagingMode::ZeroCopy] {
        let tuning = GpuTuning {
            staging_mode: mode,
            ..GpuTuning::for_adapter(backend.adapter_info())
        };
        let runner = GpuTensorRunner::with_tuning(Arc::clone(&backend), tuning).unwrap();

        // Valid gather with -0.0, batch=2, seq_len=2, fused positional table.
        let mut sess = runner.begin_session(&budget).unwrap();
        let idx_s = sess.upload_f32(&[-0.0, 3.0, 2.0, 1.0]).unwrap();
        let tbl_s = sess.upload_f32(&table).unwrap();
        let pos_s = sess.upload_f32(&pos).unwrap();
        let out_s = sess
            .dispatch(&GpuTensorDispatch::EmbeddingLookup {
                indices: idx_s.into(),
                table: tbl_s.into(),
                pos_table: Some(pos_s.into()),
                params: GpuEmbeddingLookupParams {
                    num_indices: 4,
                    seq_len: 2,
                    table_rows: 4,
                    row_dim: 3,
                    pos_rows: Some(3),
                },
            })
            .unwrap();
        let (outs, st) = sess.finish_and_read(&[out_s]).unwrap();
        assert_eq!(st.transfer.vram_live_bytes, 0);
        let expected = [
            1.1, 2.2, 3.3, 100.5, 201.5, 302.5, -3.9, -4.8, -5.7, 110.0, 220.0, 330.0,
        ];
        assert!(max_abs_diff(&outs[0], &expected, "emb_pos") <= 1e-6);

        // Every invalid index fails closed via the atomic status word (even if
        // the lookup output is dropped / unrequested).
        for bad in [
            4.0f32,
            100.0,
            -1.0,
            -0.5,
            0.5,
            1.5,
            f32::from_bits(1),
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            TENSOR_MAX_EXACT_F32_INDEX as f32,
        ] {
            for drop_out in [false, true] {
                let mut s = runner.begin_session(&budget).unwrap();
                let is = s.upload_f32(&[0.0, bad, 1.0]).unwrap();
                let ts = s.upload_f32(&table).unwrap();
                let os = s
                    .dispatch(&GpuTensorDispatch::EmbeddingLookup {
                        indices: is.into(),
                        table: ts.into(),
                        pos_table: None,
                        params: GpuEmbeddingLookupParams {
                            num_indices: 3,
                            seq_len: 3,
                            table_rows: 4,
                            row_dim: 3,
                            pos_rows: None,
                        },
                    })
                    .unwrap();
                let res = if drop_out {
                    s.release(os).unwrap();
                    s.finish_and_read(&[])
                } else {
                    s.finish_and_read(&[os])
                };
                assert!(
                    matches!(res, Err(ImgError::MalformedContainer { .. })),
                    "mode={mode:?} bad={bad} drop_out={drop_out}: expected Malformed, got {res:?}"
                );
            }
        }

        // Empty lookup allocates 0 output bytes and 0 status bytes.
        let mut s = runner.begin_session(&budget).unwrap();
        let is = s.upload_f32(&[]).unwrap();
        let ts = s.upload_f32(&table).unwrap();
        let os = s
            .dispatch(&GpuTensorDispatch::EmbeddingLookup {
                indices: is.into(),
                table: ts.into(),
                pos_table: None,
                params: GpuEmbeddingLookupParams {
                    num_indices: 0,
                    seq_len: 0,
                    table_rows: 4,
                    row_dim: 3,
                    pos_rows: None,
                },
            })
            .unwrap();
        let (outs, st) = s.finish_and_read(&[os]).unwrap();
        assert!(outs[0].is_empty());
        assert_eq!(st.transfer.vram_live_bytes, 0);

        // Parameter validation: mismatched pos_table/pos_rows and seq_len > pos_rows.
        let mut s = runner.begin_session(&budget).unwrap();
        let is = s.upload_f32(&[0.0, 1.0, 2.0, 3.0]).unwrap();
        let ts = s.upload_f32(&table).unwrap();
        let ps = s.upload_f32(&pos).unwrap();
        assert!(
            s.dispatch(&GpuTensorDispatch::EmbeddingLookup {
                indices: is.into(),
                table: ts.into(),
                pos_table: Some(ps.into()),
                params: GpuEmbeddingLookupParams {
                    num_indices: 4,
                    seq_len: 4,
                    table_rows: 4,
                    row_dim: 3,
                    pos_rows: Some(3),
                },
            })
            .is_err()
        );
        assert!(
            s.dispatch(&GpuTensorDispatch::EmbeddingLookup {
                indices: is.into(),
                table: ts.into(),
                pos_table: None,
                params: GpuEmbeddingLookupParams {
                    num_indices: 4,
                    seq_len: 2,
                    table_rows: 4,
                    row_dim: 3,
                    pos_rows: Some(3),
                },
            })
            .is_err()
        );

        // SDPA: exact zero-length Ok vs seq_q > 0 && seq_k == 0 Err, invalid scale,
        // and tight budget rejection before create_buffer.
        let mut s = runner.begin_session(&budget).unwrap();
        let empty = s.upload_f32(&[]).unwrap();
        let o0 = s
            .dispatch(&GpuTensorDispatch::ScaledDotProductAttention {
                q: empty.into(),
                k: empty.into(),
                v: empty.into(),
                params: GpuAttentionParams {
                    batch: 1,
                    num_heads: 2,
                    seq_q: 0,
                    seq_k: 0,
                    head_dim_k: 3,
                    head_dim_v: 5,
                    causal: true,
                    head_major: false,
                    scale: None,
                },
            })
            .unwrap();
        let (outs, st) = s.finish_and_read(&[o0]).unwrap();
        assert!(outs[0].is_empty());
        assert_eq!(st.buffers_created, 0);

        let mut s = runner.begin_session(&budget).unwrap();
        let q1 = s.upload_f32(&[1.0, 0.0, 0.0]).unwrap();
        let empty = s.upload_f32(&[]).unwrap();
        assert!(
            s.dispatch(&GpuTensorDispatch::ScaledDotProductAttention {
                q: q1.into(),
                k: empty.into(),
                v: empty.into(),
                params: GpuAttentionParams {
                    batch: 1,
                    num_heads: 1,
                    seq_q: 1,
                    seq_k: 0,
                    head_dim_k: 3,
                    head_dim_v: 3,
                    causal: false,
                    head_major: false,
                    scale: None,
                },
            })
            .is_err()
        );
        for bad_scale in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(
                s.dispatch(&GpuTensorDispatch::ScaledDotProductAttention {
                    q: q1.into(),
                    k: q1.into(),
                    v: q1.into(),
                    params: GpuAttentionParams {
                        batch: 1,
                        num_heads: 1,
                        seq_q: 1,
                        seq_k: 1,
                        head_dim_k: 3,
                        head_dim_v: 3,
                        causal: false,
                        head_major: false,
                        scale: Some(bad_scale),
                    },
                })
                .is_err()
            );
        }

        // Causal SDPA ignores NaN in future K/V positions.
        let mut s = runner.begin_session(&budget).unwrap();
        let q = s.upload_f32(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        let k = s.upload_f32(&[0.0, 0.0, f32::NAN, 1.0]).unwrap();
        let v = s
            .upload_f32(&[3.0, -7.0, 5.0, f32::NAN, 9.0, 11.0])
            .unwrap();
        let o = s
            .dispatch(&GpuTensorDispatch::ScaledDotProductAttention {
                q: q.into(),
                k: k.into(),
                v: v.into(),
                params: GpuAttentionParams {
                    batch: 1,
                    num_heads: 1,
                    seq_q: 2,
                    seq_k: 2,
                    head_dim_k: 2,
                    head_dim_v: 3,
                    causal: true,
                    head_major: false,
                    scale: None,
                },
            })
            .unwrap();
        let (outs, st) = s.finish_and_read(&[o]).unwrap();
        assert_eq!(st.transfer.vram_live_bytes, 0);
        assert!(max_abs_diff(&outs[0][..3], &[3.0, -7.0, 5.0], "causal_q0") <= 1e-6);
        assert!(outs[0][3..6].iter().all(|x| x.is_nan()));

        // Tight live-byte budget rejects SDPA output allocation before create_buffer.
        let tight = ResourceBudget {
            max_live_bytes: 64,
            max_total_bytes: 64,
            ..ResourceBudget::default()
        };
        let mut s = runner.begin_session(&tight).unwrap();
        let q = s.upload_f32(&[1.0; 12]).unwrap(); // 48 B; 48 B output cannot fit in 64 B.
        let err = s
            .dispatch(&GpuTensorDispatch::ScaledDotProductAttention {
                q: q.into(),
                k: q.into(),
                v: q.into(),
                params: GpuAttentionParams {
                    batch: 1,
                    num_heads: 1,
                    seq_q: 3,
                    seq_k: 3,
                    head_dim_k: 4,
                    head_dim_v: 4,
                    causal: false,
                    head_major: false,
                    scale: None,
                },
            })
            .unwrap_err();
        assert!(
            matches!(err, ImgError::BudgetExceeded { .. }),
            "expected BudgetExceeded, got {err:?}"
        );
    }
}

#[test]
fn conv2d_oob_nonfinite_weight_batch_upload_and_staged_readback_reuse() {
    let backend = Arc::new(WgpuBackend::new().expect("wgpu backend (Vulkan/Lavapipe)"));
    assert!(backend.adapter_info().max_storage_buffer_binding_size > 0);
    let runner = GpuTensorRunner::with_tuning(
        backend,
        GpuTuning {
            staging_mode: GpuStagingMode::Staged,
            ..GpuTuning::default()
        },
    )
    .expect("staged tensor runner");
    let budget = ResourceBudget::default();

    // 1. tensor_conv2d skips OOB zero-padded taps with non-finite weights,
    //    matching tensor_depthwise_conv2d, while preserving NaN for in-bounds
    //    0.0 * NaN/Inf and for an in-bounds NaN matching the 0x7fc0_0001 sentinel.
    let w_3x3 = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        2.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::INFINITY,
    ];
    let mut s = runner.begin_session(&budget).unwrap();
    let x_1x1 = s.upload_f32(&[4.0]).unwrap();
    let w_slot = s.upload_f32(&w_3x3).unwrap();
    let b_slot = s.upload_f32(&[1.0]).unwrap();
    let o_oob = s
        .dispatch(&GpuTensorDispatch::Conv2d {
            input: x_1x1.into(),
            weight: w_slot.into(),
            bias: Some(b_slot.into()),
            params: GpuConv2dParams {
                input_nchw: [1, 1, 1, 1],
                cout: 1,
                kernel: [3, 3],
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
        })
        .unwrap();
    // 1x2 input [4.0, 0.0]: at (0, 0), right neighbor 0.0 is in-bounds and hits +Inf -> NaN.
    let x_1x2 = s.upload_f32(&[4.0, 0.0]).unwrap();
    let o_inb_zero = s
        .dispatch(&GpuTensorDispatch::Conv2d {
            input: x_1x2.into(),
            weight: w_slot.into(),
            bias: Some(b_slot.into()),
            params: GpuConv2dParams {
                input_nchw: [1, 1, 1, 2],
                cout: 1,
                kernel: [3, 3],
                stride: [1, 1],
                padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
        })
        .unwrap();
    // In-bounds sentinel-payload NaN must be canonicalized and propagate NaN (not skipped).
    let x_sent = s.upload_f32(&[f32::from_bits(0x7fc0_0001)]).unwrap();
    let w_one = s.upload_f32(&[1.0]).unwrap();
    let o_sent = s
        .dispatch(&GpuTensorDispatch::Conv2d {
            input: x_sent.into(),
            weight: w_one.into(),
            bias: Some(b_slot.into()),
            params: GpuConv2dParams {
                input_nchw: [1, 1, 1, 1],
                cout: 1,
                kernel: [1, 1],
                stride: [1, 1],
                padding: [0, 0],
                dilation: [1, 1],
                groups: 1,
            },
        })
        .unwrap();
    let (outs, st) = s.finish_and_read(&[o_oob, o_inb_zero, o_sent]).unwrap();
    assert_eq!(st.transfer.vram_live_bytes, 0);
    assert_eq!(outs[0], [11.0]);
    assert!(outs[1][0].is_nan(), "in-bounds 0.0 * Inf must yield NaN");
    assert!(outs[1][1].is_nan(), "in-bounds 4.0 * NaN must yield NaN");
    assert!(
        outs[2][0].is_nan(),
        "in-bounds sentinel NaN must not be skipped"
    );

    // 2. read_back_staged allocates a single max_aligned staging buffer when
    //    max_total_bytes is tight and max_aligned fits max_live_bytes.
    //    Uploads: 64 + 256 + 1024 = 1344 B; single staging buffer = 1024 B
    //    (total 2368 B < 1344 + 64 + 256 + 1024 = 2688 B).
    let d1: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let d2: Vec<f32> = (0..64).map(|i| (i + 100) as f32).collect();
    let d3: Vec<f32> = (0..256).map(|i| (i + 1000) as f32).collect();
    let tight_total = ResourceBudget {
        max_live_bytes: 1344 + 1024,
        max_total_bytes: 1344 + 1024,
        ..ResourceBudget::default()
    };
    let mut s = runner.begin_session(&tight_total).unwrap();
    let s1 = s.upload_f32(&d1).unwrap();
    let s2 = s.upload_f32(&d2).unwrap();
    let s3 = s.upload_f32(&d3).unwrap();
    let (outs, st) = s.finish_and_read(&[s1, s2, s3]).unwrap();
    assert_eq!(st.transfer.vram_live_bytes, 0);
    assert_eq!(st.buffers_created, 4);
    assert_eq!(outs[0], d1);
    assert_eq!(outs[1], d2);
    assert_eq!(outs[2], d3);

    // 3. upload_f32_batch handles empty/mixed items and flushes cleanly on a
    //    mid-batch cumulative budget failure.
    assert!(runner.upload_f32_batch(&[], &budget).unwrap().is_empty());
    let batch_cap = ResourceBudget {
        max_live_bytes: 128,
        max_total_bytes: 128,
        ..ResourceBudget::default()
    };
    let err = runner
        .upload_f32_batch(&[&d1, &[], &d2], &batch_cap)
        .unwrap_err();
    assert!(matches!(err, ImgError::BudgetExceeded { .. }));
    let ok = runner
        .upload_f32_batch(&[&[], &[3.0, -2.0], &[2.0]], &budget)
        .unwrap();
    assert_eq!(ok.len(), 3);
    assert_eq!(ok[0].allocated_bytes(), 0);
    let mut s = runner.begin_session(&budget).unwrap();
    let o = s
        .dispatch(&GpuTensorDispatch::Conv2d {
            input: (&ok[1]).into(),
            weight: (&ok[2]).into(),
            bias: None,
            params: GpuConv2dParams {
                input_nchw: [1, 1, 1, 2],
                cout: 1,
                kernel: [1, 1],
                stride: [1, 1],
                padding: [0, 0],
                dilation: [1, 1],
                groups: 1,
            },
        })
        .unwrap();
    let (outs, st) = s.finish_and_read(&[o]).unwrap();
    assert_eq!(st.transfer.vram_live_bytes, 0);
    assert_eq!(outs[0], [6.0, -4.0]);
}
