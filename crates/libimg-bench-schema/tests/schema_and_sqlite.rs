use libimg_bench_schema::{
    AdversarialBombClass, AssetSpec, BaselineManifest, BenchTier, BinarySpec, BitstreamTier,
    CachePolicy, ColorMetadata, ComparisonMode, CorpusSlice, DagNodeSpec, EnergyMetrics,
    ExecutionConfig, FidelityMetrics, FilterContract, HostEnvSpec, InputSpec, MaskKind, MaskSpec,
    MaskTopology, MathContract, MemoryMetrics, OperationKind, OperationSpec, OracleClass,
    OracleSpec, ResourceBudget, ResultsSpec, RunMetadata, SCHEMA_VERSION_V1, SanitizerMode,
    SchemaError, SizeClass, TelemetryDb, TestSpec, ThroughputMetrics, TimingMetrics,
    TransportMetrics, TransportProfile, TransportSpec, TrialSpec, UnsafeTier, WasmHostSpec,
    WasmTimingMetrics, canonical_sha256_hex, emit_all_schemas, schema_documents, to_canonical_json,
};
use serde_json::json;
use std::collections::BTreeMap;
use tempfile::TempDir;

fn sample_host_env(wasm: bool) -> HostEnvSpec {
    HostEnvSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        machine_id: if wasm {
            "hw4-wasmtime-x86_64".to_string()
        } else {
            "hw1-zen4-avx512".to_string()
        },
        os: "linux".to_string(),
        arch: if wasm { "wasm32" } else { "x86_64" }.to_string(),
        cpu_model: "AMD EPYC 9654".to_string(),
        cpu_features: vec!["avx2".to_string(), "avx512f".to_string()],
        physical_cores: 16,
        logical_cores: 32,
        l1d_bytes: 32 * 1024,
        l2_bytes: 1024 * 1024,
        l3_bytes: 32 * 1024 * 1024,
        ram_bytes: 64 * 1024 * 1024 * 1024,
        allocator: "glibc".to_string(),
        governor: "performance".to_string(),
        gpu: None,
        wasm_host: if wasm {
            Some(WasmHostSpec {
                kind: "wasmtime".to_string(),
                version: "29.0.0".to_string(),
                simd128: true,
                threads_sab: true,
                coop_coep: false,
                webgpu_adapter: None,
            })
        } else {
            None
        },
    }
}

fn sample_input(slice: CorpusSlice) -> InputSpec {
    InputSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        input_id: "cog_rgb8_10000x10000_tiled256_uncompressed".to_string(),
        corpus_slice: slice,
        bomb_class: if slice == CorpusSlice::Adversarial {
            Some(AdversarialBombClass::B1PngDeflate)
        } else {
            None
        },
        size_class: SizeClass::S4,
        assets: vec![AssetSpec {
            asset_id: "vips_bench_10k_tiled".to_string(),
            sha256: "0000000000000000000000000000000000000000000000000000000000000001".to_string(),
            byte_len: 300_000_000,
            format_family: "tiff".to_string(),
            format_variant: "classic_tiled_256x256_uncompressed".to_string(),
            bitstream_tier: BitstreamTier::A,
            tile_grid: Some([256, 256]),
            width: 10_000,
            height: 10_000,
            frames: 1,
            channels: 3,
            sample_type: "u8".to_string(),
            layout: "interleaved".to_string(),
            alpha_mode: "none".to_string(),
            color: ColorMetadata {
                primaries: "bt709".to_string(),
                transfer: "srgb".to_string(),
                cicp: Some([1, 13, 0, 1]),
                icc_sha256: None,
                has_gain_map: false,
            },
            cfa_pattern: None,
            theoretical_min_bytes_for_op: 300_000_000,
            derived_from: None,
        }],
        transport: TransportSpec {
            profile: TransportProfile::TWarmFs,
            api: "pread".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 4096,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        mask: Some(MaskSpec {
            topology: MaskTopology::T2,
            alpha: 0.01,
            kind: MaskKind::Binary,
            tile_count_k: Some(128),
            halo_radius_px: 0,
            stencil_mode: None,
        }),
    }
}

fn sample_test() -> TestSpec {
    let mut params = BTreeMap::new();
    params.insert("roi".to_string(), serde_json::Value::Null);
    let mut thresholds = BTreeMap::new();
    thresholds.insert("max_abs_err".to_string(), 1e-4);

    TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: "t2.dag.vips_4op_f32_keq".to_string(),
        tier: BenchTier::Pipeline,
        comparison_mode: ComparisonMode::KernelEquivalent,
        math_contract: MathContract {
            working_precision: "f32".to_string(),
            transfer_space: "encoded_srgb".to_string(),
            alpha_mode: "none".to_string(),
            filter: Some(FilterContract {
                name: "bilinear".to_string(),
                scale: 0.9,
                antialiased: true,
                pre_shrink_gap: 0.0,
            }),
            allow_shrink_on_load: false,
            allow_fast_dct_or_upsample: false,
        },
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes: vec![DagNodeSpec {
                id: "n0".to_string(),
                op: "decode".to_string(),
                params,
            }],
            edges: vec![],
            compiled_kernel: None,
        },
        multi_rep: None,
        oracle: OracleSpec {
            class: OracleClass::Class2,
            metrics: vec!["max_abs_err".to_string(), "rmse".to_string()],
            thresholds,
        },
        budget: ResourceBudget {
            max_live_bytes: 128 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_bytes_read: Some(320_000_000),
            max_wall_ms: 5_000,
            max_scans: Some(16),
            max_frames: Some(1),
        },
    }
}

fn sample_execution(threads: u32) -> ExecutionConfig {
    ExecutionConfig {
        threads,
        worker_pool_m: 1,
        inner_threads_n: threads,
        warmup_iters: 3,
        min_samples: 15,
        target_rel_ci_pct: 1.5,
        max_wall_s: 30.0,
        cpu_pinning: "taskset -c 0-7".to_string(),
        interleave_order: "ab_ba_rand".to_string(),
        cache_policy: CachePolicy {
            op_cache_bytes: 0,
            tile_cache_bytes: 0,
            rep_cache_multiple: None,
        },
    }
}

fn sample_result(run_id: &str, trial: &TrialSpec, valid: bool, wasm: bool) -> ResultsSpec {
    ResultsSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: run_id.to_string(),
        trial_id: trial.trial_id.clone(),
        trial_date_utc: "2026-12-23".to_string(),
        started_at_utc: "2026-12-23T19:00:00Z".to_string(),
        finished_at_utc: "2026-12-23T19:00:02Z".to_string(),
        trial_spec_sha256: trial.trial_spec_sha256.clone(),
        binary_spec_sha256: trial.binary_spec_sha256.clone(),
        input_spec_sha256: trial.input_spec_sha256.clone(),
        test_spec_sha256: trial.test_spec_sha256.clone(),
        host_env_sha256: trial.host_env_sha256.clone(),
        pre_temp_c: Some(41.2),
        post_temp_c: Some(42.0),
        pre_freq_mhz: Some(3600.0),
        post_freq_mhz: Some(3600.0),
        temp_drift_ok: true,
        pitfall_guards_passed: vec!["P1".to_string(), "P2".to_string()],
        valid_for_ranking: valid,
        budget_honored: true,
        leaked_bytes: 0,
        crash_or_ub: false,
        abort_latency_ns: None,
        abort_peak_bytes: None,
        sanitizer_mode: SanitizerMode::None,
        timing: TimingMetrics {
            runs: 15,
            iters_per_run: 1,
            median_ns: 120_000_000,
            mad_ns: 1_500_000,
            iqr_ns: 2_200_000,
            ci95_low_ns: 118_000_000,
            ci95_high_ns: 122_000_000,
            p95_ns: 124_000_000,
            p99_ns: 125_000_000,
            min_ns: 117_000_000,
            cpu_time_ns: 900_000_000,
            cpu_over_wall: 7.5,
            ttff_ns: None,
            cold_init_ns: Some(250_000),
            strong_scaling_s: Some(6.8),
            parallel_eff_e: Some(0.85),
            gpu: None,
            wasm: if wasm {
                Some(WasmTimingMetrics {
                    fetch_compile_ms: 8.4,
                    instantiate_ms: 1.9,
                    first_op_ms: 12.1,
                    js_bridge_copy_bytes: 0,
                })
            } else {
                None
            },
            serving: None,
        },
        throughput: ThroughputMetrics {
            src_mp_s: 833.33,
            dst_mp_s: 675.0,
            src_mb_s: 2500.0,
            dst_mb_s: 2025.0,
            arithmetic_intensity: Some(4.2),
            dram_amplification: Some(1.1),
            fusion_speedup: Some(1.8),
        },
        memory: MemoryMetrics {
            vm_hwm_bytes: 32 * 1024 * 1024,
            rss_baseline_bytes: 4 * 1024 * 1024,
            peak_live_bytes: 28 * 1024 * 1024,
            total_alloc_bytes: 48 * 1024 * 1024,
            alloc_count: 420,
            wsa: 0.11,
            temp_disk_bytes: 0,
            major_page_faults: 0,
            minor_page_faults: 1200,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
        },
        multi_rep: None,
        sparse_mask: None,
        transport: TransportMetrics {
            profile: TransportProfile::TWarmFs,
            file_size_bytes: 300_000_000,
            bytes_read: 300_000_000,
            bytes_written: 0,
            file_fraction_read: 1.0,
            theoretical_min_bytes: 300_000_000,
            read_amplification: Some(1.0),
            range_requests: 1,
            coalesced_ranges: 1,
            header_ingest_bytes: 4096,
            seek_count: 0,
            backward_seeks: 0,
            redundant_tiles: 0,
            redundant_bytes: 0,
            fileopen_ns: 15_000,
            fileio_ns: 45_000_000,
        },
        fidelity: FidelityMetrics {
            passed: true,
            oracle_class: OracleClass::Class2,
            exact_bit_mismatches: None,
            max_abs_err: Some(1.2e-5),
            rmse: Some(3.1e-6),
            de00_p95: None,
            de00_max: None,
            ssimulacra2: Some(98.5),
            butteraugli: Some(0.18),
            hdr_flip_mean: None,
            bpp: None,
        },
        energy: Some(EnergyMetrics {
            pkg_uj: 4_200_000,
            dram_uj: Some(800_000),
            gpu_uj: None,
            total_energy_uj: 5_000_000,
            edp_j_s: 0.6,
        }),
    }
}

#[test]
fn paired_baseline_manifest_parses_and_validates() {
    let manifest_text = include_str!("../../../configs/bench/baselines/libimg_paired.toml");
    let manifest = BaselineManifest::from_toml_str(manifest_text).expect("valid baseline TOML");
    assert_eq!(manifest.binaries.len(), 5);
    let tiers: Vec<(&str, UnsafeTier)> = manifest
        .binaries
        .iter()
        .map(|b| (b.binary_id.as_str(), b.unsafe_tier))
        .collect();
    assert!(tiers.contains(&("libimg-safe", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-native-simd", UnsafeTier::IsolatedSimdAsm)));
    assert!(tiers.contains(&("libimg-raw-cleanroom", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-raw-fallback", UnsafeTier::IpcSandboxed)));
}

#[test]
fn canonical_json_is_order_independent_and_normalizes_neg_zero() {
    let a = json!({ "z": 1, "a": -0.0, "nested": { "b": true, "a": "x\n" } });
    let b = json!({ "nested": { "a": "x\n", "b": true }, "a": 0, "z": 1.0 });

    let ca = to_canonical_json(&a).unwrap();
    let cb = to_canonical_json(&b).unwrap();
    assert_eq!(ca, cb);
    assert_eq!(ca, r#"{"a":0,"nested":{"a":"x\n","b":true},"z":1}"#);
    assert_eq!(
        canonical_sha256_hex(&a).unwrap(),
        canonical_sha256_hex(&b).unwrap()
    );
}

#[test]
fn rejects_non_finite_floats_at_boundary() {
    let mut input = sample_input(CorpusSlice::CiFast);
    input.transport.rtt_ms = f64::NAN;
    let err = input.validate().unwrap_err();
    assert!(matches!(err, SchemaError::NonFiniteFloat { .. }));

    let manifest = BaselineManifest::from_toml_str(include_str!(
        "../../../configs/bench/baselines/libimg_paired.toml"
    ))
    .unwrap();
    let trial = TrialSpec::build(
        "trial-nan-check",
        manifest.binaries[0].clone(),
        sample_input(CorpusSlice::CiFast),
        sample_test(),
        sample_host_env(false),
        sample_execution(8),
    )
    .unwrap();
    let mut res = sample_result("run-1", &trial, true, false);
    res.throughput.src_mp_s = f64::INFINITY;
    let err = res.validate().unwrap_err();
    assert!(matches!(err, SchemaError::NonFiniteFloat { .. }));
}

#[test]
fn rejects_unsupported_schema_version() {
    let mut host = sample_host_env(false);
    host.schema_version = "libimg.bench.v99".to_string();
    let err = host.validate().unwrap_err();
    assert!(matches!(err, SchemaError::UnsupportedSchemaVersion { .. }));
}

#[test]
fn enforces_adversarial_safety_ranking_invariant() {
    let manifest = BaselineManifest::from_toml_str(include_str!(
        "../../../configs/bench/baselines/libimg_paired.toml"
    ))
    .unwrap();
    let trial = TrialSpec::build(
        "trial-bomb-1",
        manifest.binaries[0].clone(),
        sample_input(CorpusSlice::Adversarial),
        sample_test(),
        sample_host_env(false),
        sample_execution(1),
    )
    .unwrap();

    // Case 1: budget violated while claiming valid_for_ranking = true -> MUST reject
    let mut bad = sample_result("run-adv", &trial, true, false);
    bad.budget_honored = false;
    let err = bad.validate().unwrap_err();
    assert!(matches!(err, SchemaError::InvalidRankingFlag { .. }));

    // Case 2: leaked_bytes > 0 while claiming valid_for_ranking = true -> MUST reject
    let mut leak = sample_result("run-adv", &trial, true, false);
    leak.leaked_bytes = 64;
    assert!(matches!(
        leak.validate().unwrap_err(),
        SchemaError::InvalidRankingFlag { .. }
    ));

    // Case 3: crash_or_ub = true while valid_for_ranking = false -> allowed for recording!
    let mut recorded_crash = sample_result("run-adv", &trial, false, false);
    recorded_crash.crash_or_ub = true;
    recorded_crash.sanitizer_mode = SanitizerMode::AsanUbsan;
    recorded_crash.validate().unwrap();
}

#[test]
fn sqlite_pragmas_idempotency_fk_and_all_five_views() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("bench.sqlite");
    let mut db = TelemetryDb::open(&db_path).unwrap();

    // Verify DELETE journal mode (zero -wal/-shm sidecars) and foreign_keys = ON
    assert_eq!(db.journal_mode().unwrap().to_lowercase(), "delete");
    assert!(db.foreign_keys_enabled().unwrap());
    assert!(!dir.path().join("bench.sqlite-wal").exists());

    let manifest = BaselineManifest::from_toml_str(include_str!(
        "../../../configs/bench/baselines/libimg_paired.toml"
    ))
    .unwrap();
    let native_safe: BinarySpec = manifest.binaries[0].clone();
    let native_simd: BinarySpec = manifest.binaries[1].clone();
    let wasm_bin: BinarySpec = manifest.binaries[4].clone();

    let run = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-2026-12-23-001".to_string(),
        started_at_utc: "2026-12-23T19:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-23T19:05:00Z".to_string()),
        git_sha: "deadbeef1234567890".to_string(),
        suite_id: "ci_fast".to_string(),
        corpus_slice: CorpusSlice::CiFast,
        notes: Some("M0 schema integration test".to_string()),
    };

    let t_safe = TrialSpec::build(
        "t2.dag.vips_4op_f32_keq@safe",
        native_safe,
        sample_input(CorpusSlice::CiFast),
        sample_test(),
        sample_host_env(false),
        sample_execution(8),
    )
    .unwrap();
    let t_simd = TrialSpec::build(
        "t2.dag.vips_4op_f32_keq@simd",
        native_simd,
        sample_input(CorpusSlice::CiFast),
        sample_test(),
        sample_host_env(false),
        sample_execution(8),
    )
    .unwrap();
    let t_wasm = TrialSpec::build(
        "t2.dag.vips_4op_f32_keq@wasm",
        wasm_bin,
        sample_input(CorpusSlice::CiFast),
        sample_test(),
        sample_host_env(true),
        sample_execution(1),
    )
    .unwrap();

    // Missing FK rejection before ingesting trials/runs
    let orphan_res = sample_result(&run.run_id, &t_safe, true, false);
    assert!(matches!(
        db.ingest_result(&orphan_res).unwrap_err(),
        SchemaError::MissingForeignKey { .. }
    ));

    let results = vec![
        sample_result(&run.run_id, &t_safe, true, false),
        sample_result(&run.run_id, &t_simd, true, false),
        sample_result(&run.run_id, &t_wasm, true, true),
    ];
    let trials = vec![t_safe.clone(), t_simd, t_wasm];

    db.ingest_batch(&run, &trials, &results).unwrap();
    assert_eq!(db.table_row_count("runs").unwrap(), 1);
    assert_eq!(db.table_row_count("machines").unwrap(), 2);
    assert_eq!(db.table_row_count("binaries").unwrap(), 3);
    assert_eq!(db.table_row_count("inputs").unwrap(), 1);
    assert_eq!(db.table_row_count("tests").unwrap(), 1);
    assert_eq!(db.table_row_count("trials").unwrap(), 3);
    assert_eq!(db.table_row_count("results").unwrap(), 3);

    // Re-ingest identical batch -> strictly idempotent (zero duplicate rows!)
    db.ingest_batch(&run, &trials, &results).unwrap();
    assert_eq!(db.table_row_count("trials").unwrap(), 3);
    assert_eq!(db.table_row_count("results").unwrap(), 3);

    // Verify all 5 SQLite views return populated rows
    assert_eq!(db.view_row_count("v_leaderboard").unwrap(), 3);
    assert_eq!(db.view_row_count("v_corpus_rates").unwrap(), 3);
    assert_eq!(db.view_row_count("v_pareto_slices").unwrap(), 3);
    assert_eq!(db.view_row_count("v_regression_series").unwrap(), 3);
    assert_eq!(db.view_row_count("v_wasm_bundles").unwrap(), 1);

    let rates = db.corpus_geomean_rates().unwrap();
    assert_eq!(rates.len(), 3);
    assert!((rates[0].geomean_src_mp_s - 833.33).abs() < 1e-6);
}

#[test]
fn emits_all_eight_json_schemas_cleanly() {
    let dir = TempDir::new().unwrap();
    emit_all_schemas(dir.path()).unwrap();
    for name in [
        "libimg.bench.machine.v1.schema.json",
        "libimg.bench.binary.v1.schema.json",
        "libimg.bench.input.v1.schema.json",
        "libimg.bench.test.v1.schema.json",
        "libimg.bench.trial.v1.schema.json",
        "libimg.bench.results.v1.schema.json",
        "libimg.bench.run.v1.schema.json",
        "libimg.bench.baselines.v1.schema.json",
    ] {
        let content = std::fs::read_to_string(dir.path().join(name)).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert!(parsed.is_object(), "{name} must be a JSON object");
    }
}

#[test]
fn adversarial_input_requires_bomb_class() {
    let mut bad = sample_input(CorpusSlice::Adversarial);
    bad.bomb_class = None;
    let err = bad.validate().unwrap_err();
    assert!(matches!(err, SchemaError::Validation { .. }));

    let good = sample_input(CorpusSlice::Adversarial);
    good.validate().unwrap();
}

#[test]
fn checked_in_json_schemas_match_code_exactly() {
    let schema_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs/bench/schema");
    for (filename, expected_val) in schema_documents().unwrap() {
        let mut expected = serde_json::to_string_pretty(&expected_val).unwrap();
        expected.push('\n');
        let on_disk = std::fs::read_to_string(schema_dir.join(filename))
            .unwrap_or_else(|e| panic!("failed reading {filename}: {e}"));
        assert_eq!(
            on_disk, expected,
            "checked-in {filename} drifted from Rust schema definition; re-run `libimg-bench-schema emit-schemas`"
        );
    }
}
