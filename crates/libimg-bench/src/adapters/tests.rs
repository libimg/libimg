use super::image_rs_exec::{execute_image_rs, execute_zune_jpeg};
use super::libimg_exec::execute_libimg_with_simd;
use super::multirep::{
    compute_breakeven_k_star, execute_libimg_multi_rep, execute_reference_multi_rep, safe_ratio,
};
use super::multirep_tiles::select_dirty_indices;
use super::subprocess::{build_subprocess_args_for_asset, build_subprocess_env, decode_ppm_oracle};
use super::*;
use libimg_bench_schema::{
    AssetSpec, BenchTier, BitstreamTier, BuildProvenance, ColorMetadata, ComparisonMode,
    DagNodeSpec, FairnessTier, MathContract, MultiRepRegime, MultiRepSpec, OperationKind,
    OperationSpec, OracleClass, OracleSpec, SCHEMA_VERSION_V1, TransportProfile, UnsafeTier,
};
use std::collections::BTreeMap;
use std::io::Cursor;

#[test]
fn build_subprocess_args_rejects_traversal_and_leading_dash() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let err = build_subprocess_args(
        &["../evil".to_string()],
        "ffmpeg",
        tmp.path(),
        tmp.path(),
        64,
        64,
        1,
    );
    assert!(err.is_err());

    let ok = build_subprocess_args(&[], "ffmpeg", tmp.path(), tmp.path(), 64, 64, 2).unwrap();
    assert!(ok.contains(&"-threads".to_string()));
    assert!(ok.contains(&"2".to_string()));
}

#[test]
fn image_rs_adapter_decodes_resizes_and_produces_oracle() {
    // Build a 16x16 PNG in memory via image crate
    let img = image::RgbImage::from_fn(16, 16, |x, y| {
        image::Rgb([(x * 16) as u8, (y * 16) as u8, 128])
    });
    let mut png_bytes = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();

    let test = TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: "t1.test".to_string(),
        tier: BenchTier::MicroKernel,
        comparison_mode: ComparisonMode::KernelEquivalent,
        math_contract: MathContract {
            working_precision: "u8".to_string(),
            transfer_space: "encoded_srgb".to_string(),
            alpha_mode: "none".to_string(),
            filter: None,
            allow_shrink_on_load: false,
            allow_fast_dct_or_upsample: false,
        },
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes: vec![
                DagNodeSpec {
                    id: "n0".to_string(),
                    op: "decode".to_string(),
                    params: BTreeMap::new(),
                },
                DagNodeSpec {
                    id: "n1".to_string(),
                    op: "resize".to_string(),
                    params: BTreeMap::from([
                        ("scale_x".to_string(), serde_json::json!(0.5)),
                        ("scale_y".to_string(), serde_json::json!(0.5)),
                    ]),
                },
            ],
            edges: vec![["n0".to_string(), "n1".to_string()]],
            compiled_kernel: None,
        },
        multi_rep: None,
        oracle: OracleSpec {
            class: OracleClass::Class1,
            metrics: vec!["sha256".to_string()],
            thresholds: BTreeMap::new(),
        },
        budget: ResourceBudget {
            max_live_bytes: 16 * 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_bytes_read: None,
            max_wall_ms: 1000,
            max_scans: None,
            max_frames: None,
        },
    };

    let _bin = BinarySpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        binary_id: "image-rs-0.25".to_string(),
        library_name: "image".to_string(),
        version_or_commit: "0.25.10".to_string(),
        license: "MIT OR Apache-2.0".to_string(),
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        fairness_tier: FairnessTier::PureSafe,
        build: BuildProvenance {
            compiler: "rustc 1.93.0".to_string(),
            opt_level: "3".to_string(),
            lto: "thin".to_string(),
            codegen_units: Some(1),
            target_cpu: "x86-64-v3".to_string(),
            pgo: None,
            allocator: "system".to_string(),
            linked_deps: vec![],
            wasm_artifact: None,
            git_commit: None,
            git_dirty: None,
            target_triple: None,
            rustflags: None,
            cflags: None,
            cxxflags: None,
            features: vec![],
            binary_sha256: None,
            build_timestamp_utc: None,
        },
        runtime_tuning: BTreeMap::new(),
        invocation_args: vec![],
        env_overrides: BTreeMap::new(),
    };

    let asset = AssetSpec {
        asset_id: "test_png".to_string(),
        sha256: "a".repeat(64),
        byte_len: u64::try_from(png_bytes.len()).unwrap(),
        format_family: "png".to_string(),
        format_variant: "rgb8".to_string(),
        bitstream_tier: BitstreamTier::A,
        tile_grid: None,
        width: 16,
        height: 16,
        frames: 1,
        channels: 3,
        sample_type: "u8".to_string(),
        layout: "interleaved".to_string(),
        alpha_mode: "none".to_string(),
        color: ColorMetadata {
            primaries: "srgb".to_string(),
            transfer: "srgb".to_string(),
            cicp: Some([1, 13, 0, 1]),
            icc_sha256: None,
            has_gain_map: false,
        },
        cfa_pattern: None,
        theoretical_min_bytes_for_op: 1,
        derived_from: None,
    };
    let inp = InputSpec {
        schema_version: libimg_bench_schema::SCHEMA_VERSION_V1.to_string(),
        input_id: "test_inp".to_string(),
        corpus_slice: libimg_bench_schema::CorpusSlice::CiFast,
        size_class: libimg_bench_schema::SizeClass::S0,
        assets: vec![asset.clone()],
        transport: libimg_bench_schema::TransportSpec {
            profile: TransportProfile::TMem,
            api: "slice".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        mask: None,
        bomb_class: None,
    };
    let out = execute_image_rs(
        Path::new(""),
        &png_bytes,
        &inp,
        &asset,
        &test,
        &test.budget,
        true,
    )
    .unwrap();
    let oimg = out.output_image.unwrap();
    assert_eq!((oimg.width, oimg.height, oimg.channels), (8, 8, 3));
}

#[test]
fn zune_jpeg_adapter_executes_pipeline_resize_node() {
    let img = image::RgbImage::from_fn(32, 32, |x, y| {
        image::Rgb([(x * 7) as u8, (y * 7) as u8, 96])
    });
    let mut jpg_bytes = Vec::new();
    let mut cur = std::io::Cursor::new(&mut jpg_bytes);
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut cur, image::ImageFormat::Jpeg)
        .unwrap();

    let mut resize_params = BTreeMap::new();
    resize_params.insert("dst_w".to_string(), serde_json::json!(16));
    resize_params.insert("dst_h".to_string(), serde_json::json!(16));
    let test = TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: "t_zune_resize".to_string(),
        tier: BenchTier::Pipeline,
        comparison_mode: ComparisonMode::KernelEquivalent,
        math_contract: MathContract {
            working_precision: "u8".to_string(),
            transfer_space: "encoded_srgb".to_string(),
            alpha_mode: "none".to_string(),
            filter: None,
            allow_shrink_on_load: false,
            allow_fast_dct_or_upsample: false,
        },
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes: vec![
                DagNodeSpec {
                    id: "n0".to_string(),
                    op: "decode".to_string(),
                    params: BTreeMap::new(),
                },
                DagNodeSpec {
                    id: "n1".to_string(),
                    op: "resize".to_string(),
                    params: resize_params,
                },
            ],
            edges: vec![["n0".to_string(), "n1".to_string()]],
            compiled_kernel: None,
        },
        multi_rep: None,
        oracle: OracleSpec {
            class: OracleClass::Class2,
            metrics: vec!["de00_p95".to_string()],
            thresholds: BTreeMap::new(),
        },
        budget: ResourceBudget {
            max_live_bytes: 64 * 1024 * 1024,
            max_total_bytes: 128 * 1024 * 1024,
            max_bytes_read: None,
            max_wall_ms: 5000,
            max_scans: None,
            max_frames: None,
        },
    };
    let out = execute_zune_jpeg(&jpg_bytes, "jpeg", &test, &test.budget, true).unwrap();
    let oimg = out.output_image.unwrap();
    assert_eq!((oimg.width, oimg.height, oimg.channels), (16, 16, 3));
}

#[test]
fn image_rs_rejects_mask_and_raw_stub_formats() {
    use libimg_bench_schema::{
        AssetSpec, BinarySpec, BitstreamTier, BuildProvenance, ColorMetadata, ComparisonMode,
        CorpusSlice, DagNodeSpec, FairnessTier, InputSpec, MaskKind, MaskSpec, MaskTopology,
        MathContract, OperationKind, OperationSpec, OracleClass, OracleSpec, ResourceBudget,
        SCHEMA_VERSION_V1, TestSpec, TransportProfile, TransportSpec, UnsafeTier,
    };

    let bin = BinarySpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        binary_id: "image-rs-0.25".to_string(),
        library_name: "image".to_string(),
        version_or_commit: "0.25.10".to_string(),
        license: "MIT OR Apache-2.0".to_string(),
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        fairness_tier: FairnessTier::PureSafe,
        build: BuildProvenance {
            compiler: "rustc".to_string(),
            opt_level: "3".to_string(),
            lto: "thin".to_string(),
            codegen_units: Some(1),
            target_cpu: "x86-64".to_string(),
            pgo: None,
            allocator: "system".to_string(),
            linked_deps: vec![],
            wasm_artifact: None,
            git_commit: None,
            git_dirty: None,
            target_triple: None,
            rustflags: None,
            cflags: None,
            cxxflags: None,
            features: vec![],
            binary_sha256: None,
            build_timestamp_utc: None,
        },
        runtime_tuning: BTreeMap::new(),
        invocation_args: vec![],
        env_overrides: BTreeMap::new(),
    };

    let test = TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: "t1.test".to_string(),
        tier: libimg_bench_schema::BenchTier::MicroKernel,
        comparison_mode: ComparisonMode::KernelEquivalent,
        math_contract: MathContract {
            working_precision: "u8".to_string(),
            transfer_space: "srgb".to_string(),
            alpha_mode: "none".to_string(),
            filter: None,
            allow_shrink_on_load: false,
            allow_fast_dct_or_upsample: false,
        },
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes: vec![DagNodeSpec {
                id: "n0".to_string(),
                op: "decode".to_string(),
                params: BTreeMap::new(),
            }],
            edges: vec![],
            compiled_kernel: None,
        },
        multi_rep: None,
        oracle: OracleSpec {
            class: OracleClass::Class1,
            metrics: vec![],
            thresholds: BTreeMap::new(),
        },
        budget: ResourceBudget {
            max_live_bytes: 16 * 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_bytes_read: None,
            max_wall_ms: 1000,
            max_scans: None,
            max_frames: None,
        },
    };

    let raw_asset = AssetSpec {
        asset_id: "raw_asset".to_string(),
        sha256: "b".repeat(64),
        byte_len: 16,
        format_family: "raw".to_string(),
        format_variant: "rggb".to_string(),
        bitstream_tier: BitstreamTier::A,
        tile_grid: None,
        width: 4,
        height: 4,
        frames: 1,
        channels: 1,
        sample_type: "u8".to_string(),
        layout: "interleaved".to_string(),
        alpha_mode: "none".to_string(),
        color: ColorMetadata {
            primaries: "srgb".to_string(),
            transfer: "srgb".to_string(),
            cicp: Some([1, 13, 0, 1]),
            icc_sha256: None,
            has_gain_map: false,
        },
        cfa_pattern: None,
        theoretical_min_bytes_for_op: 16,
        derived_from: None,
    };
    let raw_inp = InputSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        input_id: "raw_asset".to_string(),
        corpus_slice: CorpusSlice::CiFast,
        bomb_class: None,
        size_class: libimg_bench_schema::SizeClass::S0,
        assets: vec![raw_asset],
        transport: TransportSpec {
            profile: TransportProfile::TMem,
            api: "slice".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        mask: None,
    };
    let err_raw = execute_workload_once(WorkloadRequest {
        adapter: &AdapterKind::ImageRs,
        binary: &bin,
        input: &raw_inp,
        test: &test,
        asset_path: Path::new("dummy.raw"),
        input_bytes: &[0u8; 16],
        threads: 1,
        worker_pool_m: 1,
        produce_oracle_output: false,
    })
    .unwrap_err();
    assert!(err_raw.to_string().contains("does not support raw"));

    let mut mask_inp = raw_inp;
    mask_inp.assets[0].format_family = "mask".to_string();
    mask_inp.mask = Some(MaskSpec {
        topology: MaskTopology::T1,
        alpha: 0.01,
        kind: MaskKind::Binary,
        tile_count_k: None,
        halo_radius_px: 0,
        stencil_mode: None,
    });
    let err_mask = execute_workload_once(WorkloadRequest {
        adapter: &AdapterKind::ImageRs,
        binary: &bin,
        input: &mask_inp,
        test: &test,
        asset_path: Path::new("dummy.mask"),
        input_bytes: b"LIMBMASK",
        threads: 1,
        worker_pool_m: 1,
        produce_oracle_output: false,
    })
    .unwrap_err();
    assert!(err_mask.to_string().contains("LIMBMASK"));
}

#[test]
fn decode_pam_p7_oracle_preserves_rgba_channels() {
    let mut pam =
        b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
    pam.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
    let img = decode_ppm_oracle(&pam).unwrap();
    assert_eq!((img.width, img.height, img.channels), (2, 1, 4));
    assert_eq!(img.raw_bytes, vec![10, 20, 30, 40, 50, 60, 70, 80]);
}

#[test]
fn libimg_safe_adapter_decodes_png_jpeg_pnm_qoi_and_raw() {
    use libimg_bench_schema::{
        AssetSpec, BinarySpec, BitstreamTier, BuildProvenance, ColorMetadata, ComparisonMode,
        CorpusSlice, DagNodeSpec, FairnessTier, InputSpec, MathContract, OperationKind,
        OperationSpec, OracleClass, OracleSpec, ResourceBudget, SCHEMA_VERSION_V1, TestSpec,
        TransportProfile, TransportSpec, UnsafeTier,
    };

    let bin = BinarySpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        binary_id: "libimg-safe".to_string(),
        library_name: "libimg".to_string(),
        version_or_commit: "0.1.0-m1".to_string(),
        license: "MIT OR Apache-2.0".to_string(),
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        fairness_tier: FairnessTier::PureSafe,
        build: BuildProvenance {
            compiler: "rustc".to_string(),
            opt_level: "3".to_string(),
            lto: "thin".to_string(),
            codegen_units: Some(1),
            target_cpu: "x86-64".to_string(),
            pgo: None,
            allocator: "system".to_string(),
            linked_deps: vec![],
            wasm_artifact: None,
            git_commit: None,
            git_dirty: None,
            target_triple: None,
            rustflags: None,
            cflags: None,
            cxxflags: None,
            features: vec![],
            binary_sha256: None,
            build_timestamp_utc: None,
        },
        runtime_tuning: BTreeMap::new(),
        invocation_args: vec![],
        env_overrides: BTreeMap::new(),
    };
    assert!(matches!(
        resolve_adapter(&bin, Path::new(".")).unwrap(),
        Some(AdapterKind::LibimgSafe)
    ));

    let test = TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: "t1.libimg_safe_formats".to_string(),
        tier: libimg_bench_schema::BenchTier::MicroKernel,
        comparison_mode: ComparisonMode::KernelEquivalent,
        math_contract: MathContract {
            working_precision: "u8".to_string(),
            transfer_space: "srgb".to_string(),
            alpha_mode: "none".to_string(),
            filter: None,
            allow_shrink_on_load: false,
            allow_fast_dct_or_upsample: false,
        },
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes: vec![DagNodeSpec {
                id: "n0".to_string(),
                op: "decode".to_string(),
                params: BTreeMap::new(),
            }],
            edges: vec![],
            compiled_kernel: None,
        },
        multi_rep: None,
        oracle: OracleSpec {
            class: OracleClass::Class1,
            metrics: vec!["exact_bit_mismatches".to_string()],
            thresholds: BTreeMap::new(),
        },
        budget: ResourceBudget {
            max_live_bytes: 32 * 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_bytes_read: None,
            max_wall_ms: 5000,
            max_scans: None,
            max_frames: None,
        },
    };

    let rgba_spec = libimg::ImageSpec::new(8, 6, libimg::PixelFormat::RGBA8).unwrap();
    let rgba_pixels = vec![120u8; 8 * 6 * 4];
    let png_bytes = libimg::encode_png(&rgba_spec, &rgba_pixels).unwrap();
    let qoi_bytes = libimg::encode_qoi(&rgba_spec, &rgba_pixels).unwrap();
    let rgb_spec = libimg::ImageSpec::new(8, 6, libimg::PixelFormat::RGB8).unwrap();
    let rgb_pixels = vec![90u8; 8 * 6 * 3];
    let ppm_bytes = libimg::encode_pnm(&rgb_spec, &rgb_pixels).unwrap();
    let mut jpg_bytes = Vec::new();
    let rgb_img = image::RgbImage::from_raw(8, 6, rgb_pixels).unwrap();
    image::DynamicImage::ImageRgb8(rgb_img)
        .write_to(&mut Cursor::new(&mut jpg_bytes), image::ImageFormat::Jpeg)
        .unwrap();

    for (fmt, variant, sample_type, ch, bytes) in [
        ("png", "png", "u8", 4u32, png_bytes),
        ("qoi", "qoi", "u8", 4u32, qoi_bytes),
        ("pnm", "ppm_p6", "u8", 3u32, ppm_bytes),
        ("jpeg", "jpeg", "u8", 3u32, jpg_bytes),
        ("raw", "raw_bayer", "u8", 1u32, vec![77u8; 8 * 6]),
        ("raw", "packed12_le", "u16", 1u32, {
            let cfa_fmt = libimg::PixelFormat::new(
                libimg::core::ChannelLayout::Cfa {
                    pattern: libimg::CfaPattern::Rggb,
                },
                libimg::core::SampleType::U16,
                libimg::BitDepth::B12,
                false,
            )
            .unwrap();
            let cfa_spec = libimg::ImageSpec::new(8, 6, cfa_fmt).unwrap();
            let mut raw_u16 = Vec::with_capacity(8 * 6 * 2);
            for i in 0..(8 * 6) {
                raw_u16.extend_from_slice(&(((i as u16) * 53) & 0x0FFF).to_le_bytes());
            }
            libimg::pack_raw_bayer(&cfa_spec, &raw_u16, libimg::RawPackFormat::Packed12Le).unwrap()
        }),
    ] {
        let inp = InputSpec {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            input_id: format!("fixture_{fmt}_{variant}"),
            corpus_slice: CorpusSlice::CiFast,
            bomb_class: None,
            size_class: libimg_bench_schema::SizeClass::S0,
            assets: vec![AssetSpec {
                asset_id: format!("fixture_{fmt}_{variant}"),
                sha256: "0".repeat(64),
                byte_len: bytes.len() as u64,
                format_family: fmt.to_string(),
                format_variant: variant.to_string(),
                bitstream_tier: BitstreamTier::A,
                tile_grid: None,
                width: 8,
                height: 6,
                frames: 1,
                channels: ch,
                sample_type: sample_type.to_string(),
                layout: "interleaved".to_string(),
                alpha_mode: if ch == 4 { "straight" } else { "none" }.to_string(),
                color: ColorMetadata {
                    primaries: "srgb".to_string(),
                    transfer: "srgb".to_string(),
                    cicp: Some([1, 13, 0, 1]),
                    icc_sha256: None,
                    has_gain_map: false,
                },
                cfa_pattern: None,
                theoretical_min_bytes_for_op: 16,
                derived_from: None,
            }],
            transport: TransportSpec {
                profile: TransportProfile::TMem,
                api: "slice".to_string(),
                chunk_bytes: None,
                rtt_ms: 0.0,
                bandwidth_mbps: None,
                coalesce_max_gap_bytes: 0,
                cold_evict: false,
                verify_mincore_zero: false,
                cgroup_memory_max_bytes: None,
            },
            mask: None,
        };
        let out = execute_workload_once(WorkloadRequest {
            adapter: &AdapterKind::LibimgSafe,
            binary: &bin,
            input: &inp,
            test: &test,
            asset_path: Path::new("fixture"),
            input_bytes: &bytes,
            threads: 1,
            worker_pool_m: 1,
            produce_oracle_output: true,
        })
        .unwrap();
        let o = out.output_image.unwrap();
        assert_eq!((o.width, o.height, o.channels), (8, 6, ch));
    }
}

fn encode_test_png(w: u32, h: u32, rgba: bool) -> Vec<u8> {
    let dyn_img = if rgba {
        let img = image::RgbaImage::from_fn(w, h, |x, y| {
            image::Rgba([
                (x.wrapping_mul(17) ^ y.wrapping_mul(31)) as u8,
                (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13))) as u8,
                (x.wrapping_add(y).wrapping_mul(29)) as u8,
                (x.wrapping_mul(3).wrapping_add(y.wrapping_mul(5))) as u8,
            ])
        });
        image::DynamicImage::ImageRgba8(img)
    } else {
        let img = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                (x.wrapping_mul(17) ^ y.wrapping_mul(31)) as u8,
                (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13))) as u8,
                (x.wrapping_add(y).wrapping_mul(29)) as u8,
            ])
        });
        image::DynamicImage::ImageRgb8(img)
    };
    let mut buf = Vec::new();
    dyn_img
        .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
        .unwrap();
    buf
}

fn assert_multi_rep_finite(m: &MultiRepMetrics) {
    assert!(m.retained_cache_ratio.is_finite() && m.retained_cache_ratio >= 0.0);
    assert!(m.cache_hit_rate.is_finite() && (0.0..=1.0).contains(&m.cache_hit_rate));
    for v in [
        m.dirty_sync_ratio,
        m.fg_gain_vs_r1,
        m.wasted_sync_ratio,
        m.total_all_threads_joules,
    ]
    .into_iter()
    .flatten()
    {
        assert!(v.is_finite(), "non-finite metric in {:?}: {v}", m.regime);
    }
}

#[test]
fn multi_rep_math_helpers_guard_zero_and_non_finite() {
    assert_eq!(safe_ratio(0.0, 0.0), 0.0);
    assert_eq!(safe_ratio(5.0, 0.0), 0.0);
    assert_eq!(safe_ratio(5.0, -1.0), 0.0);
    assert_eq!(safe_ratio(f64::NAN, 1.0), 0.0);
    assert_eq!(safe_ratio(1.0, f64::INFINITY), 0.0);
    assert_eq!(safe_ratio(f64::MAX, f64::MIN_POSITIVE), 0.0);
    assert_eq!(safe_ratio(3.0, 4.0), 0.75);

    // t_conv + K * t_opt < K * t_src
    assert_eq!(compute_breakeven_k_star(100, 50, 50), None);
    assert_eq!(compute_breakeven_k_star(100, 60, 50), None);
    assert_eq!(compute_breakeven_k_star(100, 50, 100), Some(3)); // 100+150 < 300; K=2 ties
    assert_eq!(compute_breakeven_k_star(0, 50, 100), Some(1));
    assert_eq!(compute_breakeven_k_star(u64::MAX, 0, 1), None);

    assert!(select_dirty_indices(0, 0.5).is_empty());
    assert!(select_dirty_indices(16, 0.0).is_empty());
    assert!(select_dirty_indices(16, f64::NAN).is_empty());
    assert_eq!(select_dirty_indices(16, 0.01).len(), 1);
    assert_eq!(select_dirty_indices(16, 0.25).len(), 4);
    assert_eq!(select_dirty_indices(16, 1.0).len(), 16);
    assert_eq!(select_dirty_indices(510, 0.01).len(), 5);
}

#[test]
fn multi_rep_r0_through_r5_are_class1_exact_and_honor_regime_invariants() {
    let budget = ResourceBudget {
        max_live_bytes: 16 * 1024 * 1024,
        max_total_bytes: 64 * 1024 * 1024,
        max_bytes_read: None,
        max_wall_ms: 10_000,
        max_scans: None,
        max_frames: None,
    };
    let oracle_spec = OracleSpec {
        class: OracleClass::Class1,
        metrics: vec!["exact_bit_mismatches".to_string()],
        thresholds: BTreeMap::new(),
    };

    // 256x256 RGB8 = 16 canonical 64x64 tiles.
    let png = encode_test_png(256, 256, false);
    let ref_img = execute_reference_multi_rep(&png, &budget, true)
        .unwrap()
        .output_image
        .unwrap();

    for regime in [
        MultiRepRegime::R0,
        MultiRepRegime::R1,
        MultiRepRegime::R2,
        MultiRepRegime::R3,
        MultiRepRegime::R4,
        MultiRepRegime::R5,
    ] {
        let spec = MultiRepSpec {
            regime,
            idle_gap_ms: Some(500),
            dirty_frac: Some(0.25),
        };
        let out = execute_libimg_multi_rep(&png, &spec, &budget, true).unwrap();
        let cand = out.output_image.unwrap();
        let fid = crate::oracles::evaluate_oracle(&oracle_spec, &ref_img, &cand, None).unwrap();
        assert!(fid.passed, "Class1 oracle failed for {regime:?}: {fid:?}");
        assert_eq!(fid.exact_bit_mismatches, Some(0));

        let m = out.multi_rep.unwrap();
        assert_eq!(m.regime, regime);
        assert_multi_rep_finite(&m);
        assert!(m.total_all_threads_dram_bytes > 0);
        #[cfg(target_os = "linux")]
        assert!(m.total_all_threads_cpu_ns > 0);

        match regime {
            MultiRepRegime::R0 => {
                assert_eq!(m.t_conv_ns, 0);
                assert_eq!(m.tiles_converted, 0);
                assert_eq!(m.bytes_converted, 0);
                assert_eq!(m.cache_hit_rate, 1.0);
            }
            MultiRepRegime::R1 => {
                assert_eq!(m.tiles_converted, 32);
                assert!(m.bytes_converted > 0);
                assert_eq!(m.cache_hit_rate, 0.0);
            }
            MultiRepRegime::R2 => {
                assert_eq!(m.t_conv_ns, 0);
                assert_eq!(m.tiles_converted, 0);
                assert_eq!(m.bytes_converted, 0);
                assert_eq!(m.cache_hit_rate, 1.0);
                assert!(m.retained_cache_ratio > 2.0);
            }
            MultiRepRegime::R3 => {
                assert!(m.eviction_count > 0, "expected R3 LRU evictions");
                assert!(
                    m.redundant_conversion_bytes > 0,
                    "expected R3 redundant re-conversion"
                );
                assert!(m.cache_hit_rate > 0.0 && m.cache_hit_rate < 1.0);
            }
            MultiRepRegime::R4 => {
                assert_eq!(m.tiles_converted, 4);
                assert_eq!(m.dirty_sync_ratio, Some(0.25));
            }
            MultiRepRegime::R5 => {
                assert!(m.fg_gain_vs_r1.is_some());
                assert!(m.cancel_latency_ns.is_some());
                assert!(m.fg_delta_p50_ns.is_some());
                assert!(m.fg_delta_p99_ns.is_some());
                assert!(m.wasted_sync_ratio.is_some());
            }
        }
    }

    // R4 O(d) scaling including dirty_frac = 0.0 and 1.0.
    for (d, expected_tiles, expected_ratio) in [(0.0, 0, 0.0), (0.5, 8, 0.5), (1.0, 16, 1.0)] {
        let spec = MultiRepSpec {
            regime: MultiRepRegime::R4,
            idle_gap_ms: None,
            dirty_frac: Some(d),
        };
        let out = execute_libimg_multi_rep(&png, &spec, &budget, true).unwrap();
        let fid = crate::oracles::evaluate_oracle(
            &oracle_spec,
            &ref_img,
            out.output_image.as_ref().unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(fid.exact_bit_mismatches, Some(0));
        let m = out.multi_rep.unwrap();
        assert_eq!(m.tiles_converted, expected_tiles);
        assert_eq!(m.dirty_sync_ratio, Some(expected_ratio));
    }

    // R5 with idle_gap_ms = 0 stays cold (0/0 wasted_sync_ratio guard) and still measures
    // preemption deterministically.
    let cold_r5 = execute_libimg_multi_rep(
        &png,
        &MultiRepSpec {
            regime: MultiRepRegime::R5,
            idle_gap_ms: Some(0),
            dirty_frac: Some(0.0),
        },
        &budget,
        true,
    )
    .unwrap();
    let cold_m = cold_r5.multi_rep.unwrap();
    assert_multi_rep_finite(&cold_m);
    assert_eq!(cold_m.wasted_sync_ratio, Some(0.0));
    assert!(cold_m.cancel_latency_ns.is_some());
    assert_eq!(
        crate::oracles::evaluate_oracle(
            &oracle_spec,
            &ref_img,
            cold_r5.output_image.as_ref().unwrap(),
            None,
        )
        .unwrap()
        .exact_bit_mismatches,
        Some(0)
    );

    // Single-tile 32x32 RGBA8 exercises R3 cap floor and R5 deterministic hooked probe.
    let small_png = encode_test_png(32, 32, true);
    let small_ref = execute_reference_multi_rep(&small_png, &budget, true)
        .unwrap()
        .output_image
        .unwrap();
    for regime in [MultiRepRegime::R3, MultiRepRegime::R5] {
        let out = execute_libimg_multi_rep(
            &small_png,
            &MultiRepSpec {
                regime,
                idle_gap_ms: Some(500),
                dirty_frac: Some(0.0),
            },
            &budget,
            true,
        )
        .unwrap();
        let m = out.multi_rep.unwrap();
        assert_multi_rep_finite(&m);
        if regime == MultiRepRegime::R5 {
            assert!(m.cancel_latency_ns.is_some());
        }
        assert_eq!(
            crate::oracles::evaluate_oracle(
                &oracle_spec,
                &small_ref,
                out.output_image.as_ref().unwrap(),
                None,
            )
            .unwrap()
            .exact_bit_mismatches,
            Some(0)
        );
    }

    // Invalid dirty_frac rejected cleanly.
    for bad in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        let res = execute_libimg_multi_rep(
            &small_png,
            &MultiRepSpec {
                regime: MultiRepRegime::R4,
                idle_gap_ms: None,
                dirty_frac: Some(bad),
            },
            &budget,
            false,
        );
        assert!(res.is_err(), "expected dirty_frac={bad} to fail");
    }
}

fn make_test_asset(
    format_family: &str,
    sample_type: &str,
    width: u32,
    height: u32,
    channels: u32,
) -> AssetSpec {
    AssetSpec {
        asset_id: format!("test_{format_family}_{width}x{height}"),
        sha256: "0".repeat(64),
        byte_len: 1,
        format_family: format_family.to_string(),
        format_variant: "test".to_string(),
        bitstream_tier: BitstreamTier::B,
        tile_grid: None,
        width,
        height,
        frames: 1,
        channels,
        sample_type: sample_type.to_string(),
        layout: "interleaved".to_string(),
        alpha_mode: if channels == 4 { "straight" } else { "none" }.to_string(),
        color: ColorMetadata {
            primaries: "srgb".to_string(),
            transfer: "srgb".to_string(),
            cicp: Some([1, 13, 0, 1]),
            icc_sha256: None,
            has_gain_map: false,
        },
        cfa_pattern: None,
        theoretical_min_bytes_for_op: 1,
        derived_from: None,
    }
}

#[test]
fn decode_subprocess_oracle_supports_u16_ppm_pam_and_pfm_le_be() {
    // 16-bit big-endian P6 PPM -> canonical little-endian OracleImage (bits_per_sample = 16).
    let mut ppm16 = b"P6\n1 1\n65535\n".to_vec();
    for v in [0u16, 0x1234, 65535] {
        ppm16.extend_from_slice(&v.to_be_bytes());
    }
    let img_ppm = decode_ppm_oracle(&ppm16).unwrap();
    assert_eq!(img_ppm.bits_per_sample, 16);
    assert_eq!((img_ppm.width, img_ppm.height, img_ppm.channels), (1, 1, 3));
    assert_eq!(img_ppm.raw_bytes, vec![0x00, 0x00, 0x34, 0x12, 0xff, 0xff]);
    assert_eq!(img_ppm.samples_f64[0], 0.0);
    assert!((img_ppm.samples_f64[1] - f64::from(0x1234u16) / 65535.0).abs() < 1e-12);
    assert_eq!(img_ppm.samples_f64[2], 1.0);

    // 16-bit big-endian P7 PAM RGBA.
    let mut pam16 =
        b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 65535\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
    for v in [1u16, 256, 32768, 65535] {
        pam16.extend_from_slice(&v.to_be_bytes());
    }
    let img_pam = decode_ppm_oracle(&pam16).unwrap();
    assert_eq!(img_pam.bits_per_sample, 16);
    assert_eq!((img_pam.width, img_pam.height, img_pam.channels), (1, 1, 4));
    assert_eq!(img_pam.raw_bytes, vec![1, 0, 0, 1, 0, 128, 255, 255]);
    // Odd byte length rejected.
    let mut bad_pam = pam16.clone();
    bad_pam.pop();
    assert!(decode_ppm_oracle(&bad_pam).is_err());

    // PFM little-endian (scale = -1.0), 1x2 RGB, stored bottom-to-top with super-white HDR.
    let mut pfm_le = b"PF\n1 2\n-1.0\n".to_vec();
    for v in [4.0f32, 5.0, 6.0, 685.5, 0.25, -0.5] {
        pfm_le.extend_from_slice(&v.to_le_bytes());
    }
    let img_le = decode_ppm_oracle(&pfm_le).unwrap();
    assert_eq!(img_le.bits_per_sample, 32);
    assert_eq!((img_le.width, img_le.height, img_le.channels), (1, 2, 3));
    assert_eq!(img_le.samples_f64, vec![685.5, 0.25, -0.5, 4.0, 5.0, 6.0]);

    // PFM big-endian (scale = 2.0), 1x2 grayscale (`Pf`) with CRLF header.
    let mut pfm_be = b"Pf\r\n1 2\r\n2.0\r\n".to_vec();
    for v in [1.5f32, 3.0] {
        pfm_be.extend_from_slice(&v.to_be_bytes());
    }
    let img_be = decode_ppm_oracle(&pfm_be).unwrap();
    assert_eq!((img_be.width, img_be.height, img_be.channels), (1, 2, 1));
    assert_eq!(img_be.samples_f64, vec![6.0, 3.0]);

    // Malformed PFM headers / payloads rejected.
    assert!(decode_ppm_oracle(b"PF\n1 1\n0.0\n\0\0\0\0\0\0\0\0\0\0\0\0").is_err());
    assert!(decode_ppm_oracle(b"PF\n1 1\nNaN\n\0\0\0\0\0\0\0\0\0\0\0\0").is_err());
    assert!(decode_ppm_oracle(b"PF\n0 1\n-1.0\n").is_err());
    assert!(decode_ppm_oracle(b"PF\n1 1\n-1.0\n\0\0\0\0").is_err());
}

#[test]
fn subprocess_args_cover_exr_dng_pipeline_and_reject_unsupported_ops() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let out_p = tmp.path();

    // EXR 3-ch uses float PFM + zscale on ffmpeg, pfm: on magick.
    let exr = make_test_asset("exr", "f16", 1262, 860, 3);
    let (ff_exr, w, h) =
        build_subprocess_args_for_asset(&[], "ffmpeg", tmp.path(), out_p, &exr, &[], 1).unwrap();
    assert_eq!((w, h), (1262, 860));
    assert!(ff_exr.contains(&"zscale,format=gbrpf32le".to_string()));
    assert!(ff_exr.contains(&"pfm".to_string()));
    let (im_exr, _, _) =
        build_subprocess_args_for_asset(&[], "magick", tmp.path(), out_p, &exr, &[], 1).unwrap();
    assert!(im_exr.last().unwrap().starts_with("pfm:"));

    // DNG uses 4-ch PAM on both ffmpeg and magick.
    let dng = make_test_asset("dng", "u16", 1936, 1090, 1);
    let (ff_dng, _, _) =
        build_subprocess_args_for_asset(&[], "ffmpeg", tmp.path(), out_p, &dng, &[], 1).unwrap();
    assert!(ff_dng.contains(&"rgba64be".to_string()));
    assert!(ff_dng.contains(&"pam".to_string()));
    let (im_dng, _, _) =
        build_subprocess_args_for_asset(&[], "magick", tmp.path(), out_p, &dng, &[], 1).unwrap();
    assert!(im_dng.contains(&"dng:use-camera-wb=true".to_string()));
    assert!(im_dng.last().unwrap().starts_with("pam:"));

    // Pipeline crop (clamped) -> blur -> resize on 16-bit PNG.
    let png16 = make_test_asset("png", "u16", 1024, 1024, 3);
    let ops = vec![
        DagNodeSpec {
            id: "n0".to_string(),
            op: "decode".to_string(),
            params: BTreeMap::new(),
        },
        DagNodeSpec {
            id: "n1".to_string(),
            op: "crop".to_string(),
            params: BTreeMap::from([
                ("x".to_string(), serde_json::json!(16)),
                ("y".to_string(), serde_json::json!(16)),
                ("w".to_string(), serde_json::json!(1920)),
                ("h".to_string(), serde_json::json!(1280)),
            ]),
        },
        DagNodeSpec {
            id: "n2".to_string(),
            op: "blur".to_string(),
            params: BTreeMap::from([("sigma".to_string(), serde_json::json!(1.5))]),
        },
        DagNodeSpec {
            id: "n3".to_string(),
            op: "resize".to_string(),
            params: BTreeMap::from([
                ("scale_x".to_string(), serde_json::json!(0.5)),
                ("scale_y".to_string(), serde_json::json!(0.5)),
                ("kernel".to_string(), serde_json::json!("bilinear")),
            ]),
        },
        DagNodeSpec {
            id: "n4".to_string(),
            op: "sink_memory".to_string(),
            params: BTreeMap::new(),
        },
    ];
    let (ff_pipe, fw, fh) =
        build_subprocess_args_for_asset(&[], "ffmpeg", tmp.path(), out_p, &png16, &ops, 2).unwrap();
    assert_eq!((fw, fh), (504, 504));
    assert!(ff_pipe.contains(&"-filter_threads".to_string()));
    assert!(ff_pipe.contains(
        &"crop=1008:1008:16:16,format=gbrp16le,gblur=sigma=1.5:steps=3,scale=504:504:flags=bilinear+accurate_rnd+full_chroma_int".to_string()
    ));

    let (im_pipe, mw, mh) =
        build_subprocess_args_for_asset(&[], "magick", tmp.path(), out_p, &png16, &ops, 2).unwrap();
    assert_eq!((mw, mh), (504, 504));
    assert!(im_pipe.contains(&"1008x1008+16+16".to_string()));
    assert!(im_pipe.contains(&"0x1.5".to_string()));
    assert!(im_pipe.contains(&"Triangle".to_string()));
    assert!(im_pipe.contains(&"504x504!".to_string()));

    // Unsupported op & non-positive sigma must fail instead of silently skipping.
    let bad_op = vec![DagNodeSpec {
        id: "n0".to_string(),
        op: "opchain".to_string(),
        params: BTreeMap::new(),
    }];
    for lib in ["ffmpeg", "magick", "vips"] {
        assert!(
            build_subprocess_args_for_asset(&[], lib, tmp.path(), out_p, &png16, &bad_op, 1)
                .is_err()
        );
    }
    let bad_blur = vec![DagNodeSpec {
        id: "n0".to_string(),
        op: "blur".to_string(),
        params: BTreeMap::from([("sigma".to_string(), serde_json::json!(0.0))]),
    }];
    assert!(
        build_subprocess_args_for_asset(&[], "ffmpeg", tmp.path(), out_p, &png16, &bad_blur, 1)
            .is_err()
    );

    // Magick env pins thread limits and disables OpenCL unless overridden.
    let env = build_subprocess_env(&BTreeMap::new(), "magick", 3);
    assert!(env.contains(&("MAGICK_THREAD_LIMIT".to_string(), "3".to_string())));
    assert!(env.contains(&("OMP_NUM_THREADS".to_string(), "3".to_string())));
    assert!(env.contains(&("MAGICK_OCL_DEVICE".to_string(), "OFF".to_string())));
}

#[test]
fn libimg_and_image_rs_preserve_u16_png_and_native_crop_blur_resize() {
    let mut rgb16 = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(16, 16);
    for (x, y, px) in rgb16.enumerate_pixels_mut() {
        *px = image::Rgb([
            (x * 4000 + 17) as u16,
            (y * 3500 + 257) as u16,
            ((x + y) * 2000 + 3) as u16,
        ]);
    }
    let mut png_bytes = Vec::new();
    image::DynamicImage::ImageRgb16(rgb16)
        .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();

    let asset = make_test_asset("png", "u16", 16, 16, 3);
    let input = InputSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        input_id: "u16_test".to_string(),
        corpus_slice: libimg_bench_schema::CorpusSlice::Full,
        size_class: libimg_bench_schema::SizeClass::S0,
        assets: vec![asset.clone()],
        transport: libimg_bench_schema::TransportSpec {
            profile: TransportProfile::TMem,
            api: "slice".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        mask: None,
        bomb_class: None,
    };
    let budget = ResourceBudget {
        max_live_bytes: 64 * 1024 * 1024,
        max_total_bytes: 128 * 1024 * 1024,
        max_bytes_read: Some(64 * 1024 * 1024),
        max_wall_ms: 5_000,
        max_frames: Some(64),
        max_scans: Some(64),
    };
    let make_test = |nodes: Vec<DagNodeSpec>| TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: "u16_test".to_string(),
        tier: BenchTier::Pipeline,
        comparison_mode: ComparisonMode::TaskEquivalent,
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes,
            edges: Vec::new(),
            compiled_kernel: None,
        },
        math_contract: MathContract {
            working_precision: "f32".to_string(),
            transfer_space: "srgb".to_string(),
            alpha_mode: "none".to_string(),
            filter: None,
            allow_shrink_on_load: false,
            allow_fast_dct_or_upsample: false,
        },
        oracle: OracleSpec {
            class: OracleClass::Class1,
            metrics: vec!["exact_bit_mismatches".to_string()],
            thresholds: BTreeMap::new(),
        },
        budget: budget.clone(),
        multi_rep: None,
    };

    let decode_test = make_test(vec![DagNodeSpec {
        id: "n0".to_string(),
        op: "decode".to_string(),
        params: BTreeMap::new(),
    }]);
    let dummy = Path::new("/nonexistent.png");
    let li =
        execute_libimg_with_simd(dummy, &png_bytes, &input, &decode_test, 1, false, true).unwrap();
    let ir = execute_image_rs(
        dummy,
        &png_bytes,
        &input,
        &asset,
        &decode_test,
        &budget,
        true,
    )
    .unwrap();
    let li_img = li.output_image.unwrap();
    let ir_img = ir.output_image.unwrap();
    assert_eq!(li_img.bits_per_sample, 16);
    assert_eq!(li_img.channels, 3);
    assert_eq!(li_img, ir_img);

    // Native crop (2,2,12,12) -> blur (1.0) -> resize (0.5x -> 6x6) preserves 16-bit RGB.
    let pipe_test = make_test(vec![
        DagNodeSpec {
            id: "n0".to_string(),
            op: "crop".to_string(),
            params: BTreeMap::from([
                ("x".to_string(), serde_json::json!(2)),
                ("y".to_string(), serde_json::json!(2)),
                ("w".to_string(), serde_json::json!(12)),
                ("h".to_string(), serde_json::json!(12)),
            ]),
        },
        DagNodeSpec {
            id: "n1".to_string(),
            op: "blur".to_string(),
            params: BTreeMap::from([("sigma".to_string(), serde_json::json!(1.0))]),
        },
        DagNodeSpec {
            id: "n2".to_string(),
            op: "resize".to_string(),
            params: BTreeMap::from([
                ("scale_x".to_string(), serde_json::json!(0.5)),
                ("scale_y".to_string(), serde_json::json!(0.5)),
                ("kernel".to_string(), serde_json::json!("bilinear")),
            ]),
        },
    ]);
    let li_pipe =
        execute_libimg_with_simd(dummy, &png_bytes, &input, &pipe_test, 1, false, true).unwrap();
    assert_eq!(li_pipe.src_pixels, 256);
    assert_eq!(li_pipe.dst_pixels, 36);
    let li_pipe_img = li_pipe.output_image.unwrap();
    assert_eq!(
        (
            li_pipe_img.width,
            li_pipe_img.height,
            li_pipe_img.channels,
            li_pipe_img.bits_per_sample
        ),
        (6, 6, 3, 16)
    );

    // CPU camera RAW develop must fail loudly on unsupported DAG ops (e.g. `resize`).
    let bad_raw_test = make_test(vec![
        DagNodeSpec {
            id: "n0".to_string(),
            op: "smartraw".to_string(),
            params: BTreeMap::new(),
        },
        DagNodeSpec {
            id: "n1".to_string(),
            op: "resize".to_string(),
            params: BTreeMap::new(),
        },
    ]);
    let err = raw::decode_raw_and_develop_params(
        &[],
        "dng",
        &bad_raw_test,
        None,
        false,
        &libimg::ResourceBudget::default(),
    )
    .expect_err("unknown DAG op must be rejected");
    assert!(err.to_string().contains("resize"), "{err}");

    // `TrackedVec` accounts typed `Vec<[f32; 4]>` footprint without copying to `Vec<u8>`.
    let tv = crate::memory::TrackedVec::from_vec(vec![[1.0f32, 2.0, 3.0, 4.0]; 8]);
    assert_eq!(tv.byte_len(), 128);
    assert_eq!(tv.as_slice().len(), 8);
    drop(tv);
}
