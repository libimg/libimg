use libimg_bench_schema::{
    AdversarialBombClass, AssetSpec, BaselineManifest, BenchTier, BinarySpec, BitstreamTier,
    CachePolicy, ColorMetadata, ComparisonMode, CorpusSlice, DagNodeSpec, EnergyMetrics,
    ExecutionConfig, FidelityMetrics, FilterContract, HostEnvSpec, InputSpec, MaskKind, MaskSpec,
    MaskTopology, MathContract, MemoryMetrics, OperationKind, OperationSpec, OracleClass,
    OracleSpec, ResourceBudget, ResultsSpec, RunMetadata, SCHEMA_VERSION_V1, SanitizerMode,
    SchemaError, SizeClass, TelemetryDb, TestSpec, ThroughputMetrics, TimingMetrics,
    TransportMetrics, TransportProfile, TransportSpec, TrialSpec, UnsafeTier, WasmArtifactSpec,
    WasmFeaturesProfile, WasmHostSpec, WasmTimingMetrics, canonical_sha256_hex, emit_all_schemas,
    schema_documents, to_canonical_json,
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
        os_kernel: Some("6.12.0".to_string()),
        numa_nodes: Some(1),
        turbo_enabled: Some(false),
        smt_enabled: Some(false),
        stream_triad_gb_s: Some(180.5),
        rapl_available: Some(true),
        target_capabilities: None,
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
        invalid_reason: None,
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
            samples_ns: vec![118_000_000, 120_000_000, 122_000_000],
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
            psnr_db: None,
            stripe_psnr_db: None,
            fc_rms: None,
            de00_mean: None,
            hl_rmse: None,
            output_sha256: None,
        },
        energy: Some(EnergyMetrics {
            pkg_uj: 4_200_000,
            dram_uj: Some(800_000),
            gpu_uj: None,
            total_energy_uj: 5_000_000,
            edp_j_s: 0.6,
            cycles: Some(1_000_000_000),
            instructions: Some(2_400_000_000),
            llc_misses: Some(120_000),
            branch_misses: Some(30_000),
        }),
    }
}

#[test]
fn paired_baseline_manifest_parses_and_validates() {
    let manifest_text = include_str!("../../../configs/bench/baselines/libimg_paired.toml");
    let manifest = BaselineManifest::from_toml_str(manifest_text).expect("valid baseline TOML");
    assert_eq!(manifest.binaries.len(), 11);
    let tiers: Vec<(&str, UnsafeTier)> = manifest
        .binaries
        .iter()
        .map(|b| (b.binary_id.as_str(), b.unsafe_tier))
        .collect();
    assert!(tiers.contains(&("libimg-safe", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-native-simd", UnsafeTier::IsolatedSimdAsm)));
    assert!(tiers.contains(&("libimg-wgpu", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-raw-cleanroom", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-raw-fallback", UnsafeTier::IpcSandboxed)));
    assert!(tiers.contains(&("dense-noop-tile", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-wasm-minimal", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-wasm-web-default", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-wasm-full-raw-hdr", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-wasm-scalar", UnsafeTier::ForbidUnsafe)));
    assert!(tiers.contains(&("libimg-agent", UnsafeTier::ForbidUnsafe)));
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
fn canonical_json_matches_rfc8785_floats_and_utf16_key_order() {
    // RFC 8785 §3.2.2.3 ECMA-262 Number::toString formatting + u64::MAX
    assert_eq!(to_canonical_json(&json!(1e-6)).unwrap(), "0.000001");
    assert_eq!(to_canonical_json(&json!(3.1e-6)).unwrap(), "0.0000031");
    assert_eq!(
        to_canonical_json(&json!(1e20)).unwrap(),
        "100000000000000000000"
    );
    assert_eq!(to_canonical_json(&json!(1e21)).unwrap(), "1e+21");
    assert_eq!(to_canonical_json(&json!(1e30)).unwrap(), "1e+30");
    assert_eq!(
        to_canonical_json(&json!(u64::MAX)).unwrap(),
        "18446744073709551615"
    );

    // RFC 8785 §3.2.3 UTF-16 code-unit sort: U+10000 (surrogate 0xD800) < U+E000 (0xE000)
    let mut non_bmp = serde_json::Map::new();
    non_bmp.insert("\u{e000}".to_string(), json!(1));
    non_bmp.insert("\u{10000}".to_string(), json!(2));
    assert_eq!(
        to_canonical_json(&serde_json::Value::Object(non_bmp)).unwrap(),
        "{\"\u{10000}\":2,\"\u{e000}\":1}"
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
    let mut wasm_bin: BinarySpec = manifest.binaries[4].clone();
    wasm_bin.build.wasm_artifact = Some(WasmArtifactSpec {
        toolchain: "rustc+wasm-bindgen+wasm-opt".to_string(),
        wasm_opt_flags: "-O3 --enable-simd".to_string(),
        raw_bytes: 980_000,
        gzip_bytes: 410_000,
        brotli_bytes: 350_000,
        features_profile: WasmFeaturesProfile::WebDefault,
        shared_memory: true,
        max_memory_pages_64k: 4096,
    });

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
    let trials = vec![t_safe.clone(), t_simd.clone(), t_wasm.clone()];

    db.ingest_batch(&run, &trials, &results).unwrap();
    assert_eq!(db.table_row_count("runs").unwrap(), 1);
    assert_eq!(db.table_row_count("machines").unwrap(), 2);
    assert_eq!(db.table_row_count("binaries").unwrap(), 3);
    assert_eq!(db.table_row_count("inputs").unwrap(), 1);
    assert_eq!(db.table_row_count("tests").unwrap(), 1);
    assert_eq!(db.table_row_count("trials").unwrap(), 3);
    assert_eq!(db.table_row_count("results").unwrap(), 3);

    // Provenance mismatch against stored trials row -> DigestMismatch
    let mut bad_prov = sample_result(&run.run_id, &t_safe, true, false);
    bad_prov.binary_spec_sha256 = t_simd.binary_spec_sha256.clone();
    assert!(matches!(
        db.ingest_result(&bad_prov).unwrap_err(),
        SchemaError::DigestMismatch { .. }
    ));

    // Silent u64 > i64::MAX wrap guard -> Validation error
    let mut overflow_res = sample_result(&run.run_id, &t_safe, true, false);
    overflow_res.timing.median_ns = u64::MAX;
    assert!(matches!(
        db.ingest_result(&overflow_res).unwrap_err(),
        SchemaError::Validation { .. }
    ));

    // Re-ingest identical batch -> strictly idempotent (zero duplicate rows!)
    db.ingest_batch(&run, &trials, &results).unwrap();
    assert_eq!(db.table_row_count("trials").unwrap(), 3);
    assert_eq!(db.table_row_count("results").unwrap(), 3);

    // Second run on a later date: v_regression_series keeps all historical rows,
    // while v_leaderboard / v_corpus_rates / v_pareto_slices / v_wasm_bundles deduplicate
    // to the latest valid ranking row per trial_spec_sha256. Also verify invalid WASM is excluded.
    let run2 = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-2026-12-24-002".to_string(),
        started_at_utc: "2026-12-24T10:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-24T10:05:00Z".to_string()),
        git_sha: "cafebabe0987654321".to_string(),
        suite_id: "ci_fast".to_string(),
        corpus_slice: CorpusSlice::CiFast,
        notes: Some("Second run for deduplication & regression check".to_string()),
    };
    let mut r2_safe = sample_result(&run2.run_id, &t_safe, true, false);
    r2_safe.trial_date_utc = "2026-12-24".to_string();
    r2_safe.finished_at_utc = "2026-12-24T10:01:00Z".to_string();
    r2_safe.throughput.src_mp_s = 900.0;

    let mut r2_wasm_failed = sample_result(&run2.run_id, &t_wasm, false, true);
    r2_wasm_failed.trial_date_utc = "2026-12-24".to_string();
    r2_wasm_failed.finished_at_utc = "2026-12-24T10:02:00Z".to_string();
    r2_wasm_failed.budget_honored = false;
    r2_wasm_failed.invalid_reason = Some("wasm budget exceeded".to_string());

    db.ingest_batch(&run2, &[], &[r2_safe, r2_wasm_failed])
        .unwrap();
    assert_eq!(db.table_row_count("runs").unwrap(), 2);
    assert_eq!(db.table_row_count("results").unwrap(), 5);
    assert_eq!(db.view_row_count("v_regression_series").unwrap(), 5);
    assert_eq!(db.view_row_count("v_leaderboard").unwrap(), 3);
    assert_eq!(db.view_row_count("v_corpus_rates").unwrap(), 3);
    assert_eq!(db.view_row_count("v_pareto_slices").unwrap(), 3);
    assert_eq!(db.view_row_count("v_wasm_bundles").unwrap(), 1);

    let rates = db.corpus_geomean_rates().unwrap();
    assert_eq!(rates.len(), 3);
    let safe_rate = rates
        .iter()
        .find(|r| r.library_name == "libimg" && r.unsafe_tier == "forbid_unsafe")
        .unwrap();
    assert_eq!(safe_rate.n_trials, 1);
    assert!((safe_rate.geomean_src_mp_s - 900.0).abs() < 1e-6);
    assert_eq!(safe_rate.corpus_slice, "ci_fast");
    assert_eq!(safe_rate.transport_profile, "T_warm_fs");
}

#[test]
fn on_disk_benchmarks_sqlite_matches_canonical_ddl() {
    let db_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/benchmarks.sqlite");
    let on_disk = TelemetryDb::open_read_only(&db_path).expect("data/benchmarks.sqlite opens RO");
    let fresh = TelemetryDb::open_in_memory().unwrap();

    let query_schema = |db: &TelemetryDb| -> Vec<(String, String, String)> {
        let mut stmt = db
            .connection()
            .prepare(
                "SELECT type, name, sql FROM sqlite_master
                 WHERE type IN ('table', 'view', 'index') AND name NOT LIKE 'sqlite_%'
                 ORDER BY type, name",
            )
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
    };

    assert_eq!(query_schema(&on_disk), query_schema(&fresh));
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
        "libimg.bench.sota.v1.schema.json",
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

#[test]
fn packaged_sqlite_v1_ddl_matches_repo_spec_byte_for_byte() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let packaged_path = manifest_dir.join("schema/sqlite_v1.sql");
    let spec_path = manifest_dir.join("../../specs/bench/schema/sqlite_v1.sql");

    assert!(
        std::fs::symlink_metadata(&packaged_path)
            .unwrap()
            .file_type()
            .is_file(),
        "{} must be a regular file",
        packaged_path.display()
    );
    let packaged_bytes = std::fs::read(&packaged_path).unwrap();
    let spec_bytes = std::fs::read(&spec_path).unwrap();
    assert_eq!(
        packaged_bytes, spec_bytes,
        "crates/libimg-bench-schema/schema/sqlite_v1.sql drifted from specs/bench/schema/sqlite_v1.sql"
    );
    assert_eq!(
        libimg_bench_schema::SQLITE_V1_DDL.as_bytes(),
        spec_bytes.as_slice(),
        "embedded SQLITE_V1_DDL drifted from specs/bench/schema/sqlite_v1.sql"
    );
}

#[test]
fn host_env_float_roundtrip_preserves_canonical_sha256() {
    let mut host = sample_host_env(false);
    for bits in [
        4.170422481041094_f64,
        13.478995629445539_f64,
        48.43307159353349_f64,
        1.0_f64 / 3.0_f64,
        f64::from_bits(0x402a_f5a7_b3c1_9e47),
    ] {
        host.stream_triad_gb_s = Some(bits);
        let before = host.canonical_sha256().unwrap();
        let bytes = serde_json::to_vec(&host).unwrap();
        let decoded: HostEnvSpec = serde_json::from_slice(&bytes).unwrap();
        let after = decoded.canonical_sha256().unwrap();
        assert_eq!(
            before, after,
            "float {bits:?} drifted across JSON roundtrip"
        );
    }
}

#[test]
fn m20_additive_migration_target_caps_quality_and_sota_results() {
    use libimg_bench_schema::{
        AtomicIngestBatch, SotaCategory, SotaMethodology, SotaParityStatus, SotaResultSpec,
        TargetCapabilitiesSpec,
    };

    // 1. Simulate a pre-M20 legacy v1 database (only the original DDL before sota_results).
    let dir = TempDir::new().unwrap();
    let legacy_path = dir.path().join("legacy.sqlite");
    let marker = "-- Unified M20 SOTA comparative telemetry table";
    let legacy_ddl = libimg_bench_schema::SQLITE_V1_DDL
        .split(marker)
        .next()
        .expect("marker present");
    {
        let conn = rusqlite::Connection::open(&legacy_path).unwrap();
        conn.execute_batch(legacy_ddl).unwrap();
        conn.execute(
            "INSERT INTO runs (run_id, started_at_utc, finished_at_utc, git_sha, suite_id, corpus_slice, schema_version, notes, raw_json)
             VALUES ('run-legacy', '2026-12-24T00:00:00Z', '2026-12-24T00:01:00Z', 'deadbeef', 'legacy_v1', 'ci_fast', 'libimg.bench.v1', NULL, '{}')",
            [],
        )
        .unwrap();
    }

    // Read-only open does not migrate and cleanly reports missing table/column.
    {
        let ro = TelemetryDb::open_read_only(&legacy_path).unwrap();
        assert!(!ro.has_table("sota_results").unwrap());
        assert!(!ro.has_column("machines", "unified_memory").unwrap());
        assert!(!ro.has_column("results", "psnr_db").unwrap());
    }

    // 2. Open RW twice (idempotent migration) and verify byte-identical sqlite_master vs fresh DB.
    let mut db = TelemetryDb::open(&legacy_path).unwrap();
    db.migrate().unwrap();
    let fresh = TelemetryDb::open_in_memory().unwrap();
    let dump_schema = |d: &TelemetryDb| -> Vec<(String, String, String)> {
        let mut stmt = d
            .connection()
            .prepare(
                "SELECT type, name, sql FROM sqlite_master
                 WHERE type IN ('table', 'view', 'index') AND name NOT LIKE 'sqlite_%'
                 ORDER BY type, name",
            )
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap()
    };
    assert_eq!(dump_schema(&db), dump_schema(&fresh));
    assert_eq!(db.table_row_count("runs").unwrap(), 1);

    // 3. Optional fields omitted when None (canonical JSON unchanged for legacy specs).
    let plain_host = sample_host_env(false);
    let plain_json = serde_json::to_string(&plain_host).unwrap();
    assert!(!plain_json.contains("target_capabilities"));

    // 4. Ingest Apple Silicon TargetCapabilities/UnifiedMemory + color-science quality + SOTA rows.
    let mut apple_host = sample_host_env(false);
    apple_host.machine_id = "macos-aarch64-test".to_string();
    apple_host.os = "macos".to_string();
    apple_host.arch = "aarch64".to_string();
    apple_host.cpu_model = "Apple M4 Max".to_string();
    apple_host.target_capabilities = Some(TargetCapabilitiesSpec {
        simd_level: "neon".to_string(),
        vector_lanes_f32: 4,
        performance_cores: 12,
        efficiency_cores: 4,
        cacheline_bytes: 128,
        unified_memory: true,
        unified_memory_bytes: Some(64 * 1024 * 1024 * 1024),
        memory_architecture: Some("unified".to_string()),
        is_apple_gpu: true,
        gpu_core_count: Some(40),
        gpu_dynamic_caching: Some(true),
        gpu_mappable_primary_buffers: Some(true),
        gpu_max_buffer_bytes: Some(16 * 1024 * 1024 * 1024),
        gpu_max_workgroup_storage_bytes: Some(32_768),
        isa_flags: vec![
            "neon".to_string(),
            "fp16".to_string(),
            "dotprod".to_string(),
        ],
    });
    let host_sha = apple_host.canonical_sha256().unwrap();

    let run = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-m20-sota".to_string(),
        started_at_utc: "2026-12-28T19:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-28T19:05:00Z".to_string()),
        git_sha: "43aab81fbed4".to_string(),
        suite_id: "m20_sota_v1".to_string(),
        corpus_slice: CorpusSlice::Full,
        notes: None,
    };
    let sota = SotaResultSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: run.run_id.clone(),
        host_env_sha256: host_sha.clone(),
        recorded_at_utc: "2026-12-28T19:01:00Z".to_string(),
        category: SotaCategory::ColorScience,
        workload_id: "demosaic_bayer_512".to_string(),
        input_id: "synth_bayer_512".to_string(),
        format_family: "dng".to_string(),
        format_variant: "rggb_14bit".to_string(),
        vendor: None,
        width: 512,
        height: 512,
        frames: 1,
        input_bytes: 524_288,
        input_sha256: Some("a".repeat(64)),
        engine_id: "libimg-amaze-simd".to_string(),
        engine_label: "libimg AMaZE (SIMD)".to_string(),
        engine_version: "0.1.0".to_string(),
        is_libimg: true,
        unsafe_tier: UnsafeTier::IsolatedSimdAsm,
        methodology: SotaMethodology::InProcess,
        threads: 1,
        runs: 5,
        median_ns: Some(16_750_000),
        min_ns: Some(16_500_000),
        mad_ns: Some(120_000),
        cpu_time_ns: Some(16_700_000),
        src_mp_s: Some(15.65),
        peak_rss_bytes: None,
        peak_vram_bytes: None,
        vram_cap_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        tile_count: None,
        tile_inner_px: None,
        tile_halo_px: None,
        seam_max_err: None,
        wasm_raw_bytes: None,
        wasm_brotli_bytes: None,
        wasm_cap_bytes: None,
        cases_passed: None,
        parity_status: SotaParityStatus::Verified,
        output_sha256: Some("b".repeat(64)),
        exact_mismatches: None,
        max_abs_err: None,
        rmse: Some(0.005),
        psnr_db: Some(46.07),
        stripe_psnr_db: Some(45.48),
        fc_rms: Some(0.00582),
        de00_mean: Some(0.009),
        de00_max: Some(0.025),
        hl_rmse: Some(0.0096),
        notes: Some("synthetic chart".to_string()),
    };
    let mut bad_unsup = sota.clone();
    bad_unsup.parity_status = SotaParityStatus::Unsupported;
    assert!(bad_unsup.validate().is_err());
    bad_unsup.median_ns = None;
    bad_unsup.runs = 0;
    bad_unsup.engine_id = "ext-unsup".to_string();
    assert!(bad_unsup.validate().is_ok());

    let mut bad_nan = sota.clone();
    bad_nan.psnr_db = Some(f64::NAN);
    assert!(bad_nan.validate().is_err());

    db.ingest_atomic(&AtomicIngestBatch {
        hosts: &[apple_host],
        binaries: &[],
        inputs: &[],
        tests: &[],
        runs: &[run],
        trials: &[],
        results: &[],
        sota_results: &[sota, bad_unsup],
    })
    .unwrap();

    assert_eq!(db.table_row_count("sota_results").unwrap(), 2);
    assert_eq!(db.view_row_count("v_sota_latest").unwrap(), 2);
    let (um, p_cores, e_cores, is_apple): (i64, i64, i64, i64) = db
        .connection()
        .query_row(
            "SELECT unified_memory, performance_cores, efficiency_cores, is_apple_gpu
             FROM machines WHERE host_env_sha256 = ?1",
            [&host_sha],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!((um, p_cores, e_cores, is_apple), (1, 12, 4, 1));
    db.vacuum().unwrap();
}

#[test]
fn bench_schema_cli_covers_all_subcommands_and_errors() {
    use std::path::PathBuf;
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_libimg-bench-schema");
    let tmp = tempfile::tempdir().unwrap();
    let schema_dir = tmp.path().join("schemas");
    let db_path = tmp.path().join("bench.sqlite");
    let baseline = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/bench/baselines/libimg_paired.toml");

    let emit = Command::new(bin)
        .args(["emit-schemas"])
        .arg(&schema_dir)
        .output()
        .unwrap();
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    assert!(String::from_utf8_lossy(&emit.stdout).contains("emitted JSON schemas to"));
    assert!(std::fs::read_dir(&schema_dir).unwrap().count() > 0);

    let init = Command::new(bin)
        .args(["init-db"])
        .arg(&db_path)
        .output()
        .unwrap();
    assert!(
        init.status.success(),
        "{}",
        String::from_utf8_lossy(&init.stderr)
    );
    let init_out = String::from_utf8_lossy(&init.stdout);
    assert!(init_out.contains("journal_mode=") && init_out.contains("foreign_keys=true"));
    assert!(db_path.is_file());

    let val = Command::new(bin)
        .args(["validate-baselines"])
        .arg(&baseline)
        .output()
        .unwrap();
    assert!(
        val.status.success(),
        "{}",
        String::from_utf8_lossy(&val.stderr)
    );
    assert!(String::from_utf8_lossy(&val.stdout).contains("validated baseline manifest"));

    let missing_arg = Command::new(bin)
        .arg("validate-baselines")
        .output()
        .unwrap();
    assert_eq!(missing_arg.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&missing_arg.stderr).contains("error: usage:"));

    let bad_cmd = Command::new(bin).arg("unknown-subcmd").output().unwrap();
    assert_eq!(bad_cmd.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_cmd.stderr).contains("emit-schemas"));
}
