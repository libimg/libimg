use libimg_bench::dashboard::{
    DASHBOARD_SCHEMA_VERSION, DashboardExportOptions, DashboardPayload, DashboardServer,
    export_dashboard_bundle,
};
use libimg_bench::doctor::{CalibrationMode, DoctorOptions, run_doctor};
use libimg_bench::ingest::{has_wal_or_shm_sidecars, ingest_paths};
use libimg_bench::procure::{
    CorpusManifest, SliceFilter, procure_baselines, procure_corpus, sync_corpus, validate_rel_path,
    validate_safe_id, validate_sha256_hex, validate_ssh_target,
};
use libimg_bench::report::{
    GateVerdict, ReportFormat, ReportOptions, ReportView, generate_report, render_report,
};
use libimg_bench::runner::SuiteFile;
use libimg_bench_schema::{
    AdversarialBombClass, AssetSpec, BaselineManifest, BenchTier, BinarySpec, BitstreamTier,
    BuildProvenance, CachePolicy, ColorMetadata, ComparisonMode, CorpusSlice, DagNodeSpec,
    ExecutionConfig, FairnessTier, FidelityMetrics, HostEnvSpec, InputSpec, MathContract,
    MemoryMetrics, OperationKind, OperationSpec, OracleClass, OracleSpec, ResourceBudget,
    ResultsSpec, RunMetadata, SCHEMA_VERSION_V1, SanitizerMode, SizeClass, TelemetryDb, TestSpec,
    ThroughputMetrics, TimingMetrics, TransportMetrics, TransportProfile, TransportSpec, TrialSpec,
    UnsafeTier, WasmArtifactSpec, WasmFeaturesProfile, WasmHostSpec, WasmTimingMetrics,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

#[test]
fn doctor_probes_local_host_gracefully_with_valid_host_env_spec() {
    let opts = DoctorOptions {
        hosts: vec!["local".to_string()],
        bundle_prefix: PathBuf::from("/opt/nonexistent-libimg-bundle-test"),
        calibration: CalibrationMode::Quick,
        baseline_paths: vec![repo_root().join("configs/bench/baselines")],
    };
    let suite = run_doctor(&opts).unwrap();
    assert_eq!(suite.hosts.len(), 1);
    let rep = &suite.hosts[0];
    rep.host_env.validate().unwrap();
    assert_eq!(
        rep.host_env_sha256,
        rep.host_env.canonical_sha256().unwrap()
    );
    assert!(rep.calibration.timer_overhead_ns.is_some());
    assert!(rep.calibration.triad_1t_gb_s.is_some());
    assert!(!rep.discovered_tools.is_empty());
    assert!(!rep.baseline_checks.is_empty());
}

#[test]
fn corpus_lock_materializes_offline_and_verifies_all_sha256s() {
    let root = repo_root();
    let manifest_path = root.join("configs/bench/corpus.lock.toml");
    let raw = fs::read_to_string(&manifest_path).unwrap();
    let parsed = CorpusManifest::from_toml_str(&raw).unwrap();
    assert_eq!(parsed.assets.len(), 52);

    // Every URL-backed asset must stay strictly in `slice = "full"` with verified metadata
    // so `ci_fast` and `adversarial` remain 100% offline/hermetic.
    let mut url_count = 0usize;
    for entry in &parsed.assets {
        if let libimg_bench::procure::AssetSource::Url { url, mirrors } = &entry.source {
            url_count += 1;
            assert_eq!(
                entry.slice,
                CorpusSlice::Full,
                "URL asset {} must be in slice = \"full\"",
                entry.asset_id
            );
            assert!(
                url.starts_with("https://"),
                "URL asset {} must use https://",
                entry.asset_id
            );
            for m in mirrors {
                assert!(
                    m.starts_with("https://"),
                    "mirror for {} must use https://",
                    entry.asset_id
                );
            }
            assert!(!entry.license.trim().is_empty());
            assert!(entry.byte_len > 0);
            assert_eq!(entry.sha256.len(), 64);
            assert!(
                entry
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            );
            assert!(entry.width > 0 && entry.height > 0 && entry.channels >= 1);
        }
    }
    assert_eq!(url_count, 16);

    let tmp = TempDir::new().unwrap();
    let cache = tmp.path().join("corpus");
    let inputs_jsonl = tmp.path().join("inputs.jsonl");
    let rep_ci = procure_corpus(
        &manifest_path,
        &cache,
        SliceFilter::CiFast,
        &[],
        Some(&inputs_jsonl),
    )
    .unwrap();
    assert_eq!(rep_ci.total_selected, 24);
    for a in &rep_ci.verified_assets {
        assert_eq!(a.status, "generated_verified");
        assert!(Path::new(&a.materialized_path).is_file());
    }

    let rep_adv =
        procure_corpus(&manifest_path, &cache, SliceFilter::Adversarial, &[], None).unwrap();
    assert_eq!(rep_adv.total_selected, 10);
    for a in &rep_adv.verified_assets {
        assert_eq!(a.status, "generated_verified");
        assert!(Path::new(&a.materialized_path).is_file());
    }

    // Second run must hit verified CAS cache idempotently
    let rep2 = procure_corpus(&manifest_path, &cache, SliceFilter::CiFast, &[], None).unwrap();
    for a in &rep2.verified_assets {
        assert_eq!(a.status, "cached_verified");
    }

    // Sync dry-run & local sync
    let remote_dir = tmp.path().join("nvme_remote");
    let sync_rep = sync_corpus(
        &manifest_path,
        &cache,
        SliceFilter::Adversarial,
        &["local".to_string(), "ssh://worker-node-01".to_string()],
        &remote_dir,
        None,
        true,
    )
    .unwrap();
    assert_eq!(sync_rep.targets.len(), 2);
    assert_eq!(sync_rep.targets[0].status, "dry_run");
    assert!(sync_rep.targets[1].command_preview.contains("rsync"));
}

#[test]
fn starter_baseline_and_suite_configs_validate_and_procure() {
    let root = repo_root();
    let baselines_dir = root.join("configs/bench/baselines");
    for name in [
        "libimg_paired.toml",
        "rust_crates.toml",
        "system_cli_baselines.toml",
    ] {
        let raw = fs::read_to_string(baselines_dir.join(name)).unwrap();
        let manifest = BaselineManifest::from_toml_str(&raw).unwrap();
        assert!(!manifest.binaries.is_empty());
    }

    let tmp = TempDir::new().unwrap();
    let proc_rep = procure_baselines(&[baselines_dir], false, tmp.path()).unwrap();
    assert!(proc_rep.binaries.len() >= 10);
    let rustc_entry = proc_rep
        .binaries
        .iter()
        .find(|b| b.binary_id == "rustc-system")
        .unwrap();
    assert_eq!(rustc_entry.status, "probed_system");
    assert!(rustc_entry.binary.build.binary_sha256.is_some());

    let suite_raw =
        fs::read_to_string(root.join("configs/bench/suites/ci_fast_smoke.toml")).unwrap();
    let suite = SuiteFile::from_toml_str(&suite_raw).unwrap();
    assert_eq!(suite.suite_id, "ci_fast_smoke_v1");

    let corpus_raw = fs::read_to_string(root.join("configs/bench/corpus.lock.toml")).unwrap();
    let corpus = CorpusManifest::from_toml_str(&corpus_raw).unwrap();
    let full_ids: std::collections::HashSet<&str> = corpus
        .assets
        .iter()
        .filter(|a| a.slice == CorpusSlice::Full)
        .map(|a| a.asset_id.as_str())
        .collect();
    for (file, expected_id) in [
        ("full_real_cc0_decode.toml", "full_real_cc0_decode_v1"),
        ("full_real_cc0_pipeline.toml", "full_real_cc0_pipeline_v1"),
    ] {
        let raw = fs::read_to_string(root.join("configs/bench/suites").join(file)).unwrap();
        let s = SuiteFile::from_toml_str(&raw).unwrap();
        assert_eq!(s.suite_id, expected_id);
        assert_eq!(s.inputs.corpus_slice, CorpusSlice::Full);
        assert_eq!(s.test.comparison_mode, ComparisonMode::TaskEquivalent);
        assert!(!s.inputs.assets.is_empty());
        for asset_id in &s.inputs.assets {
            assert!(
                full_ids.contains(asset_id.as_str()),
                "{file} references non-full asset {asset_id}"
            );
        }
        for bin in [
            "libimg-safe",
            "image-rs-0.25",
            "libimg-bench-ref",
            "magick-system",
            "ffmpeg-system",
        ] {
            assert!(
                s.matrix.binaries.iter().any(|b| b == bin),
                "{file} missing comparator {bin}"
            );
        }
        // SuiteOperation node parameters are flat keys (not nested under `params = { ... }`).
        for node in &s.test.operation.nodes {
            assert!(
                !node.contains_key("params"),
                "{file} node must flatten parameters directly instead of nesting under `params`"
            );
        }
        if expected_id == "full_real_cc0_pipeline_v1" {
            assert_eq!(
                s.test.operation.nodes[1].get("x").and_then(|v| v.as_u64()),
                Some(16)
            );
            assert_eq!(
                s.test.operation.nodes[2]
                    .get("sigma")
                    .and_then(|v| v.as_f64()),
                Some(1.5)
            );
            assert_eq!(
                s.test.operation.nodes[3]
                    .get("scale_x")
                    .and_then(|v| v.as_f64()),
                Some(0.5)
            );
        }
    }
}

fn sample_host(machine_id: &str) -> HostEnvSpec {
    HostEnvSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        machine_id: machine_id.to_string(),
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        cpu_model: "AMD EPYC 9654".to_string(),
        cpu_features: vec!["avx2".to_string(), "avx512f".to_string()],
        physical_cores: 16,
        logical_cores: 32,
        l1d_bytes: 32 * 1024,
        l2_bytes: 1024 * 1024,
        l3_bytes: 64 * 1024 * 1024,
        ram_bytes: 64 * 1024 * 1024 * 1024,
        allocator: "system".to_string(),
        governor: "performance".to_string(),
        gpu: None,
        wasm_host: Some(WasmHostSpec {
            kind: "wasmtime".to_string(),
            version: "27.0.0".to_string(),
            simd128: true,
            threads_sab: true,
            coop_coep: false,
            webgpu_adapter: None,
        }),
        os_kernel: Some("Linux 6.8.0".to_string()),
        numa_nodes: Some(1),
        turbo_enabled: Some(false),
        smt_enabled: Some(true),
        stream_triad_gb_s: Some(180.0),
        rapl_available: Some(true),
    }
}

fn sample_binary(
    binary_id: &str,
    library_name: &str,
    unsafe_tier: UnsafeTier,
    fairness: FairnessTier,
    wasm: bool,
) -> BinarySpec {
    BinarySpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        binary_id: binary_id.to_string(),
        library_name: library_name.to_string(),
        version_or_commit: "0.1.0-m0".to_string(),
        license: "MIT OR Apache-2.0".to_string(),
        unsafe_tier,
        fairness_tier: fairness,
        build: BuildProvenance {
            compiler: "rustc 1.93.0".to_string(),
            opt_level: "3".to_string(),
            lto: "thin".to_string(),
            codegen_units: Some(1),
            target_cpu: if wasm { "wasm32-simd128" } else { "x86-64-v3" }.to_string(),
            pgo: None,
            allocator: "system".to_string(),
            linked_deps: Vec::new(),
            wasm_artifact: wasm.then_some(WasmArtifactSpec {
                toolchain: "rustc+wasm-opt".to_string(),
                wasm_opt_flags: "-O3 --enable-simd".to_string(),
                raw_bytes: 280 * 1024,
                gzip_bytes: 130 * 1024,
                brotli_bytes: 110 * 1024,
                features_profile: WasmFeaturesProfile::Minimal,
                shared_memory: true,
                max_memory_pages_64k: 1024,
            }),
            git_commit: Some("67acc84".to_string()),
            git_dirty: Some(false),
            target_triple: Some("x86_64-unknown-linux-gnu".to_string()),
            rustflags: None,
            cflags: None,
            cxxflags: None,
            features: Vec::new(),
            binary_sha256: Some("a".repeat(64)),
            build_timestamp_utc: Some("2026-12-23T19:00:00Z".to_string()),
        },
        runtime_tuning: BTreeMap::new(),
        invocation_args: Vec::new(),
        env_overrides: BTreeMap::new(),
    }
}

fn sample_input(
    input_id: &str,
    slice: CorpusSlice,
    bomb: Option<AdversarialBombClass>,
) -> InputSpec {
    InputSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        input_id: input_id.to_string(),
        corpus_slice: slice,
        bomb_class: bomb,
        size_class: SizeClass::S2,
        assets: vec![AssetSpec {
            asset_id: input_id.to_string(),
            sha256: "b".repeat(64),
            byte_len: 1024,
            format_family: "png".to_string(),
            format_variant: "rgb_8bit".to_string(),
            bitstream_tier: BitstreamTier::B,
            tile_grid: None,
            width: 2000,
            height: 1000,
            frames: 1,
            channels: 3,
            sample_type: "u8".to_string(),
            layout: "interleaved".to_string(),
            alpha_mode: "none".to_string(),
            color: ColorMetadata {
                primaries: "srgb".to_string(),
                transfer: "srgb".to_string(),
                cicp: None,
                icc_sha256: None,
                has_gain_map: false,
            },
            cfa_pattern: None,
            theoretical_min_bytes_for_op: 1024,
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
    }
}

fn sample_test(test_id: &str, tier: BenchTier, mode: ComparisonMode) -> TestSpec {
    TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: test_id.to_string(),
        tier,
        comparison_mode: mode,
        math_contract: MathContract {
            working_precision: "f32".to_string(),
            transfer_space: "linear".to_string(),
            alpha_mode: "premultiplied".to_string(),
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
            edges: Vec::new(),
            compiled_kernel: None,
        },
        multi_rep: None,
        oracle: OracleSpec {
            class: OracleClass::Class1,
            metrics: vec!["sha256".to_string()],
            thresholds: BTreeMap::new(),
        },
        budget: ResourceBudget {
            max_live_bytes: 128 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_bytes_read: None,
            max_wall_ms: 500,
            max_scans: None,
            max_frames: None,
        },
    }
}

fn sample_exec() -> ExecutionConfig {
    ExecutionConfig {
        threads: 1,
        worker_pool_m: 1,
        inner_threads_n: 1,
        warmup_iters: 2,
        min_samples: 15,
        target_rel_ci_pct: 2.0,
        max_wall_s: 10.0,
        cpu_pinning: "0".to_string(),
        interleave_order: "ab".to_string(),
        cache_policy: CachePolicy {
            op_cache_bytes: 0,
            tile_cache_bytes: 0,
            rep_cache_multiple: None,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_result(
    run_id: &str,
    trial: &TrialSpec,
    median_ns: u64,
    src_mp_s: f64,
    budget_honored: bool,
    crash_or_ub: bool,
    abort_ns: Option<u64>,
    abort_bytes: Option<u64>,
    wasm: bool,
) -> ResultsSpec {
    let valid = budget_honored && !crash_or_ub;
    ResultsSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: run_id.to_string(),
        trial_id: trial.trial_id.clone(),
        trial_date_utc: "2026-12-23".to_string(),
        started_at_utc: "2026-12-23T19:00:00Z".to_string(),
        finished_at_utc: "2026-12-23T19:00:01Z".to_string(),
        trial_spec_sha256: trial.trial_spec_sha256.clone(),
        binary_spec_sha256: trial.binary_spec_sha256.clone(),
        input_spec_sha256: trial.input_spec_sha256.clone(),
        test_spec_sha256: trial.test_spec_sha256.clone(),
        host_env_sha256: trial.host_env_sha256.clone(),
        pre_temp_c: Some(40.0),
        post_temp_c: Some(40.5),
        pre_freq_mhz: Some(3600.0),
        post_freq_mhz: Some(3600.0),
        temp_drift_ok: true,
        pitfall_guards_passed: vec!["P1".to_string(), "P2".to_string()],
        valid_for_ranking: valid,
        invalid_reason: (!valid).then(|| "budget or safety failure".to_string()),
        budget_honored,
        leaked_bytes: 0,
        crash_or_ub,
        abort_latency_ns: abort_ns,
        abort_peak_bytes: abort_bytes,
        sanitizer_mode: SanitizerMode::AsanUbsan,
        timing: TimingMetrics {
            runs: 15,
            iters_per_run: 1,
            median_ns,
            mad_ns: 50_000,
            iqr_ns: 80_000,
            ci95_low_ns: median_ns.saturating_sub(50_000),
            ci95_high_ns: median_ns + 50_000,
            p95_ns: median_ns + 80_000,
            p99_ns: median_ns + 100_000,
            min_ns: median_ns.saturating_sub(60_000),
            cpu_time_ns: median_ns,
            cpu_over_wall: 1.0,
            ttff_ns: None,
            cold_init_ns: Some(10_000),
            strong_scaling_s: None,
            parallel_eff_e: None,
            gpu: None,
            wasm: wasm.then_some(WasmTimingMetrics {
                fetch_compile_ms: 4.5,
                instantiate_ms: 1.2,
                first_op_ms: 7.0,
                js_bridge_copy_bytes: 0,
            }),
            serving: None,
            samples_ns: vec![median_ns],
        },
        throughput: ThroughputMetrics {
            src_mp_s,
            dst_mp_s: src_mp_s,
            src_mb_s: src_mp_s * 3.0,
            dst_mb_s: src_mp_s * 3.0,
            arithmetic_intensity: None,
            dram_amplification: None,
            fusion_speedup: None,
        },
        memory: MemoryMetrics {
            vm_hwm_bytes: 16 * 1024 * 1024,
            rss_baseline_bytes: 4 * 1024 * 1024,
            peak_live_bytes: 12 * 1024 * 1024,
            total_alloc_bytes: 20 * 1024 * 1024,
            alloc_count: 100,
            wsa: 0.25,
            temp_disk_bytes: 0,
            major_page_faults: 0,
            minor_page_faults: 10,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
        },
        multi_rep: None,
        sparse_mask: None,
        transport: TransportMetrics {
            profile: TransportProfile::TMem,
            file_size_bytes: 1024,
            bytes_read: 1024,
            bytes_written: 0,
            file_fraction_read: 1.0,
            theoretical_min_bytes: 1024,
            read_amplification: Some(1.0),
            range_requests: 1,
            coalesced_ranges: 1,
            header_ingest_bytes: 64,
            seek_count: 0,
            backward_seeks: 0,
            redundant_tiles: 0,
            redundant_bytes: 0,
            fileopen_ns: 0,
            fileio_ns: 0,
        },
        fidelity: FidelityMetrics {
            passed: true,
            oracle_class: OracleClass::Class1,
            exact_bit_mismatches: Some(0),
            max_abs_err: Some(0.0),
            rmse: Some(0.0),
            de00_p95: None,
            de00_max: None,
            ssimulacra2: None,
            butteraugli: None,
            hdr_flip_mean: None,
            bpp: None,
        },
        energy: None,
    }
}

#[test]
fn ingest_and_report_views_separation_and_h11_gate() {
    let tmp = TempDir::new().unwrap();
    let jsonl_path = tmp.path().join("bench.jsonl");
    let db_path = tmp.path().join("telemetry.sqlite");

    let run = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-step2-001".to_string(),
        started_at_utc: "2026-12-23T19:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-23T19:01:00Z".to_string()),
        git_sha: "67acc84".to_string(),
        suite_id: "ci_fast_smoke_v1".to_string(),
        corpus_slice: CorpusSlice::CiFast,
        notes: None,
    };

    let host_a = sample_host("worker-zen4");
    let host_b = sample_host("worker-arm64");
    let bin_safe = sample_binary(
        "libimg-safe",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let bin_simd = sample_binary(
        "libimg-native-simd",
        "libimg",
        UnsafeTier::IsolatedSimdAsm,
        FairnessTier::MatchedLlvm,
        false,
    );
    let bin_base = sample_binary(
        "image-rs-0.25",
        "image",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let bin_wasm = sample_binary(
        "libimg-wasm",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::WasmSimd128,
        true,
    );

    let inp_s2 = sample_input("s2_png", CorpusSlice::CiFast, None);
    let inp_bomb = sample_input(
        "b1_bomb",
        CorpusSlice::Adversarial,
        Some(AdversarialBombClass::B1PngDeflate),
    );

    let tst_t1 = sample_test(
        "t1_decode",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );
    let tst_t2 = sample_test(
        "t2_pipe",
        BenchTier::Pipeline,
        ComparisonMode::TaskEquivalent,
    );
    let tst_t3_bomb = sample_test(
        "t3_bomb",
        BenchTier::E2eServing,
        ComparisonMode::KernelEquivalent,
    );

    let tr_safe = TrialSpec::build(
        "tr_safe",
        bin_safe.clone(),
        inp_s2.clone(),
        tst_t1.clone(),
        host_a.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_simd = TrialSpec::build(
        "tr_simd",
        bin_simd,
        inp_s2.clone(),
        tst_t1.clone(),
        host_a.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_base = TrialSpec::build(
        "tr_base",
        bin_base,
        inp_s2.clone(),
        tst_t1,
        host_a.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_pipe_b = TrialSpec::build(
        "tr_pipe_b",
        bin_safe.clone(),
        inp_s2.clone(),
        tst_t2,
        host_b,
        sample_exec(),
    )
    .unwrap();
    let tr_wasm = TrialSpec::build(
        "tr_wasm",
        bin_wasm,
        inp_s2,
        tst_t3_bomb.clone(),
        host_a.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_bomb = TrialSpec::build(
        "tr_bomb",
        bin_safe,
        inp_bomb,
        tst_t3_bomb,
        host_a,
        sample_exec(),
    )
    .unwrap();

    let r_safe = sample_result(
        &run.run_id,
        &tr_safe,
        2_000_000,
        1000.0,
        true,
        false,
        None,
        None,
        false,
    );
    let r_simd = sample_result(
        &run.run_id,
        &tr_simd,
        1_500_000,
        1333.3,
        true,
        false,
        None,
        None,
        false,
    );
    let r_base = sample_result(
        &run.run_id,
        &tr_base,
        3_000_000,
        666.7,
        true,
        false,
        None,
        None,
        false,
    );
    let r_pipe = sample_result(
        &run.run_id,
        &tr_pipe_b,
        4_000_000,
        500.0,
        true,
        false,
        None,
        None,
        false,
    );
    let r_wasm = sample_result(
        &run.run_id,
        &tr_wasm,
        50_000,
        40.0,
        true,
        false,
        Some(25_000),
        Some(16_384),
        true,
    );
    let r_bomb = sample_result(
        &run.run_id,
        &tr_bomb,
        30_000,
        0.0,
        true,
        false,
        Some(20_000),
        Some(8_192),
        false,
    );

    let mut lines = String::new();
    lines.push_str(&serde_json::to_string(&run).unwrap());
    lines.push('\n');
    for t in [&tr_safe, &tr_simd, &tr_base, &tr_pipe_b, &tr_wasm, &tr_bomb] {
        lines.push_str(&serde_json::to_string(t).unwrap());
        lines.push('\n');
    }
    for r in [&r_safe, &r_simd, &r_base, &r_pipe, &r_wasm, &r_bomb] {
        lines.push_str(&serde_json::to_string(r).unwrap());
        lines.push('\n');
    }
    fs::write(&jsonl_path, lines).unwrap();

    let summary = ingest_paths(std::slice::from_ref(&jsonl_path), &db_path, None).unwrap();
    assert_eq!(summary.journal_mode.to_ascii_lowercase(), "delete");
    assert_eq!(summary.runs_ingested, 1);
    assert_eq!(summary.trials_ingested, 6);
    assert_eq!(summary.results_ingested, 6);
    assert!(!has_wal_or_shm_sidecars(&db_path));

    // Strict separation rejects mixing multiple strata unless filtered
    let strict_err = generate_report(&ReportOptions {
        db_path: Some(db_path.clone()),
        strict_single_stratum: true,
        ..Default::default()
    })
    .unwrap_err();
    assert!(strict_err.to_string().contains("strata"));

    // Filtered single-stratum report + baseline + hypothesis checks
    let opts = ReportOptions {
        db_path: Some(db_path.clone()),
        view: ReportView::All,
        format: ReportFormat::Md,
        tier: None,
        comparison_mode: None,
        host_id: None,
        baseline: Some("image-rs-0.25".to_string()),
        check_hypotheses: true,
        require_all_gates: false,
        strict_single_stratum: false,
        jsonl_inputs: Vec::new(),
    };
    let out = generate_report(&opts).unwrap();
    assert_eq!(out.strata_count, 3);
    assert!(!out.any_gate_failed);
    let h1 = out.hypotheses.iter().find(|h| h.id == "H1").unwrap();
    assert_eq!(h1.verdict, GateVerdict::Pass);
    let h7 = out.hypotheses.iter().find(|h| h.id == "H7").unwrap();
    assert_eq!(h7.verdict, GateVerdict::Pass);
    let h11 = out.hypotheses.iter().find(|h| h.id == "H11").unwrap();
    assert_eq!(h11.verdict, GateVerdict::Pass);

    let md = render_report(&out, &opts).unwrap();
    assert!(md.contains("Stratum: `micro_kernel` | `kernel_equivalent` | host `worker-zen4`"));
    assert!(md.contains("H11"));

    // Verify CSV & JSON rendering cleanly
    for (view, fmt) in [
        (ReportView::Leaderboard, ReportFormat::Csv),
        (ReportView::CorpusRates, ReportFormat::Csv),
        (ReportView::Safety, ReportFormat::Csv),
        (ReportView::Wasm, ReportFormat::Json),
    ] {
        let mut o = opts.clone();
        o.view = view;
        o.format = fmt;
        let rendered = render_report(&out, &o).unwrap();
        assert!(!rendered.trim().is_empty());
    }

    // Now test H11 failure when a bomb exceeds header abort <100us / <64KiB
    let mut bad_bomb = r_bomb;
    bad_bomb.run_id = "run-step2-002".to_string();
    bad_bomb.abort_latency_ns = Some(250_000); // 250us >= 100us -> H11 FAIL!
    let mut db = TelemetryDb::open(&db_path).unwrap();
    let mut run2 = run;
    run2.run_id = "run-step2-002".to_string();
    db.ingest_batch(&run2, &[], &[bad_bomb]).unwrap();
    drop(db);

    let out2 = generate_report(&opts).unwrap();
    assert!(out2.any_gate_failed);
    let h11_fail = out2.hypotheses.iter().find(|h| h.id == "H11").unwrap();
    assert_eq!(h11_fail.verdict, GateVerdict::Fail);
}

#[test]
fn cli_binary_supports_direct_and_bench_subcommand_aliases() {
    let bin = env!("CARGO_BIN_EXE_libimg-bench");
    let out1 = Command::new(bin)
        .args(["doctor", "--no-calibrate", "--format", "json"])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let out2 = Command::new(bin)
        .args(["bench", "doctor", "--no-calibrate", "--format", "json"])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "{}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let tmp = TempDir::new().unwrap();
    let suite = repo_root().join("configs/bench/suites/ci_fast_smoke.toml");
    let baselines = repo_root().join("configs/bench/baselines");
    let out_jsonl = tmp.path().join("out.jsonl");
    let out3 = Command::new(bin)
        .args([
            "run",
            "--trials",
            suite.to_str().unwrap(),
            "--baselines",
            baselines.to_str().unwrap(),
            "--cache-dir",
            tmp.path().join("corpus").to_str().unwrap(),
            "--work-dir",
            tmp.path().join("work").to_str().unwrap(),
            "--passes",
            "timing,memory,oracle",
            "--filter",
            "*syn_s0_checker_png*t1",
            "--allow-missing",
            "--out",
            out_jsonl.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    assert!(String::from_utf8_lossy(&out3.stdout).contains("ci_fast_smoke_v1"));
    assert!(out_jsonl.is_file());
}

#[test]
fn r2_p0_boundary_validation_rejects_traversal_and_ssh_injection() {
    assert!(validate_ssh_target("-oProxyCommand=id").is_err());
    assert!(validate_ssh_target("host;id").is_err());
    assert!(validate_ssh_target("host name").is_err());
    assert!(validate_ssh_target("").is_err());
    assert_eq!(
        validate_ssh_target("bench@worker-01.internal").unwrap(),
        "bench@worker-01.internal"
    );

    assert!(validate_rel_path("../escape.png", "rel_path").is_err());
    assert!(validate_rel_path("/etc/passwd", "rel_path").is_err());
    assert!(validate_rel_path("a/../../b.png", "rel_path").is_err());
    assert!(validate_rel_path("synthetic/s0.png", "rel_path").is_ok());

    assert!(validate_sha256_hex("not-hex", "sha").is_err());
    assert!(validate_sha256_hex(&"A".repeat(64), "sha").is_err());
    assert!(validate_sha256_hex(&"a".repeat(64), "sha").is_ok());

    assert!(validate_safe_id("../bad", "binary_id").is_err());
    assert!(validate_safe_id("-flag", "binary_id").is_err());
    assert!(validate_safe_id("a/b", "binary_id").is_err());
    assert!(validate_safe_id("libimg-safe", "binary_id").is_ok());

    let tmp = TempDir::new().unwrap();
    let bad_manifest = tmp.path().join("bad_corpus.toml");
    fs::write(
        &bad_manifest,
        format!(
            "schema_version = \"libimg.bench.corpus.v1\"\n\
             [[assets]]\n\
             asset_id = \"evil\"\n\
             slice = \"ci_fast\"\n\
             rel_path = \"../escape.png\"\n\
             sha256 = \"{}\"\n\
             byte_len = 10\n\
             license = \"CC0-1.0\"\n\
             size_class = \"S0\"\n\
             format_family = \"png\"\n\
             format_variant = \"rgb_8bit\"\n\
             bitstream_tier = \"B\"\n\
             width = 1\n\
             height = 1\n\
             channels = 3\n\
             sample_type = \"u8\"\n\
             layout = \"interleaved\"\n\
             alpha_mode = \"none\"\n\
             [assets.source]\n\
             kind = \"local\"\n\
             path = \"missing.png\"\n",
            "0".repeat(64)
        ),
    )
    .unwrap();
    let err = procure_corpus(
        &bad_manifest,
        &tmp.path().join("cache"),
        SliceFilter::All,
        &[],
        None,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("disallowed path component"),
        "unexpected err: {err}"
    );
}

#[test]
fn r2_p1_sync_copies_bundle_dir_and_rejects_missing_bundle() {
    let root = repo_root();
    let manifest_path = root.join("configs/bench/corpus.lock.toml");
    let tmp = TempDir::new().unwrap();
    let cache = tmp.path().join("cache");
    let remote = tmp.path().join("remote");
    let bundle = tmp.path().join("bundle_src");
    fs::create_dir_all(bundle.join("bin")).unwrap();
    fs::write(bundle.join("bin/worker"), b"dummy-worker").unwrap();

    let rep = sync_corpus(
        &manifest_path,
        &cache,
        SliceFilter::Adversarial,
        &["local".to_string()],
        &remote,
        Some(&bundle),
        false,
    )
    .unwrap();
    assert_eq!(rep.targets[0].status, "synced_local");
    assert!(remote.join("bombs/b1_png_deflate.png").is_file());
    assert_eq!(
        fs::read(remote.join("bundle/bin/worker")).unwrap(),
        b"dummy-worker"
    );

    let err = sync_corpus(
        &manifest_path,
        &cache,
        SliceFilter::Adversarial,
        &["local".to_string()],
        &remote,
        Some(&tmp.path().join("does_not_exist")),
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("bundle directory"));
}

#[test]
fn r2_p1_procure_baselines_provenance_scoping_and_pinned_sha_mismatch() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let sys_toml = root.join("configs/bench/baselines/system_cli_baselines.toml");
    let rep = procure_baselines(&[sys_toml], false, tmp.path()).unwrap();
    let rustc_entry = rep
        .binaries
        .iter()
        .find(|b| b.binary_id == "rustc-system")
        .unwrap();
    // P1.2: ProbeSystem must NOT stamp libimg's own git commit onto third-party binaries
    assert!(rustc_entry.binary.build.git_commit.is_none());
    assert!(rustc_entry.binary.build.git_dirty.is_none());
    assert!(rustc_entry.binary.build.binary_sha256.is_some());

    // P1.2: Pinned binary_sha256 mismatch must bail instead of overwriting
    let pinned_toml = tmp.path().join("pinned_bad.toml");
    fs::write(
        &pinned_toml,
        format!(
            "schema_version = \"libimg.bench.v1\"\n\
             bundle_id = \"pinned_test\"\n\
             [[binaries]]\n\
             schema_version = \"libimg.bench.v1\"\n\
             binary_id = \"rustc-system\"\n\
             library_name = \"rustc\"\n\
             version_or_commit = \"system\"\n\
             license = \"MIT OR Apache-2.0\"\n\
             unsafe_tier = \"forbid_unsafe\"\n\
             fairness_tier = \"matched_llvm\"\n\
             [binaries.build]\n\
             compiler = \"rustc 1.93.0\"\n\
             opt_level = \"3\"\n\
             lto = \"thin\"\n\
             target_cpu = \"x86-64-v3\"\n\
             allocator = \"system\"\n\
             linked_deps = []\n\
             binary_sha256 = \"{}\"\n\
             [binaries.runtime_tuning]\n\
             role = \"toolchain_probe\"\n\
             [[recipes]]\n\
             binary_id = \"rustc-system\"\n\
             strategy = \"probe_system\"\n\
             executable = \"rustc\"\n\
             version_args = [\"--version\"]\n",
            "f".repeat(64)
        ),
    )
    .unwrap();
    let err = procure_baselines(&[pinned_toml], false, tmp.path()).unwrap_err();
    assert!(
        err.to_string().contains("SHA-256 mismatch"),
        "unexpected err: {err}"
    );
}

#[test]
fn r2_p1_report_op_and_transport_separation_filters_and_h11_scoping() {
    let tmp = TempDir::new().unwrap();
    let jsonl = tmp.path().join("sep.jsonl");
    let db_path = tmp.path().join("sep.sqlite");

    let run = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-sep-001".to_string(),
        started_at_utc: "2026-12-23T20:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-23T20:01:00Z".to_string()),
        git_sha: "9953528".to_string(),
        suite_id: "sep_suite".to_string(),
        corpus_slice: CorpusSlice::CiFast,
        notes: None,
    };
    let host = sample_host("host-1");
    let bin_base = sample_binary(
        "base-bin",
        "base-lib",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let bin_libimg = sample_binary(
        "libimg-safe",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let bin_comp_bad = sample_binary(
        "comp-bad",
        "competitor",
        UnsafeTier::NativeCCpp,
        FairnessTier::UpstreamDefault,
        false,
    );

    // Same input_id "shared_input" with two different transport profiles!
    let inp_mem = sample_input("shared_input", CorpusSlice::CiFast, None);
    let mut inp_http = sample_input("shared_input", CorpusSlice::CiFast, None);
    inp_http.transport.profile = TransportProfile::TRangeHttp;
    let inp_bomb = sample_input(
        "b1_bomb",
        CorpusSlice::Adversarial,
        Some(AdversarialBombClass::B1PngDeflate),
    );

    let t_decode = sample_test(
        "decode_op",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );
    let t_encode = sample_test(
        "encode_op",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );
    let t_bomb = sample_test(
        "bomb_op",
        BenchTier::E2eServing,
        ComparisonMode::KernelEquivalent,
    );

    // Baseline: decode=1000 MP/s, encode=200 MP/s on T_mem; decode_http=500 MP/s
    let tr_b_dec = TrialSpec::build(
        "tr_b_dec",
        bin_base.clone(),
        inp_mem.clone(),
        t_decode.clone(),
        host.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_b_enc = TrialSpec::build(
        "tr_b_enc",
        bin_base.clone(),
        inp_mem.clone(),
        t_encode.clone(),
        host.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_b_http = TrialSpec::build(
        "tr_b_http",
        bin_base,
        inp_http.clone(),
        t_decode.clone(),
        host.clone(),
        sample_exec(),
    )
    .unwrap();

    // libimg: decode=2000 MP/s (2.0x!), encode=400 MP/s (2.0x!), decode_http=1500 MP/s (3.0x!)
    let tr_l_dec = TrialSpec::build(
        "tr_l_dec",
        bin_libimg.clone(),
        inp_mem.clone(),
        t_decode.clone(),
        host.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_l_enc = TrialSpec::build(
        "tr_l_enc",
        bin_libimg.clone(),
        inp_mem,
        t_encode,
        host.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_l_http = TrialSpec::build(
        "tr_l_http",
        bin_libimg,
        inp_http,
        t_decode,
        host.clone(),
        sample_exec(),
    )
    .unwrap();

    // Competitor fails safety on bomb, while no libimg safety row exists yet -> H11 must be InsufficientData!
    let tr_comp_bomb = TrialSpec::build(
        "tr_comp_bomb",
        bin_comp_bad,
        inp_bomb,
        t_bomb,
        host,
        sample_exec(),
    )
    .unwrap();

    let records = vec![
        serde_json::to_string(&run).unwrap(),
        serde_json::to_string(&tr_b_dec).unwrap(),
        serde_json::to_string(&tr_b_enc).unwrap(),
        serde_json::to_string(&tr_b_http).unwrap(),
        serde_json::to_string(&tr_l_dec).unwrap(),
        serde_json::to_string(&tr_l_enc).unwrap(),
        serde_json::to_string(&tr_l_http).unwrap(),
        serde_json::to_string(&tr_comp_bomb).unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_b_dec,
            2_000_000,
            1000.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_b_enc,
            10_000_000,
            200.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_b_http,
            4_000_000,
            500.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_l_dec,
            1_000_000,
            2000.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_l_enc,
            5_000_000,
            400.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_l_http,
            1_333_333,
            1500.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap(),
        serde_json::to_string(&sample_result(
            &run.run_id,
            &tr_comp_bomb,
            500_000,
            0.0,
            false,
            true,
            Some(500_000),
            Some(128_000),
            false,
        ))
        .unwrap(),
    ];
    fs::write(&jsonl, records.join("\n") + "\n").unwrap();
    ingest_paths(std::slice::from_ref(&jsonl), &db_path, None).unwrap();

    let out = generate_report(&ReportOptions {
        db_path: Some(db_path.clone()),
        view: ReportView::All,
        format: ReportFormat::Json,
        tier: Some("micro_kernel".to_string()),
        comparison_mode: Some("kernel_equivalent".to_string()),
        host_id: Some("host-1".to_string()),
        baseline: Some("base-bin".to_string()),
        check_hypotheses: true,
        require_all_gates: false,
        strict_single_stratum: true,
        jsonl_inputs: Vec::new(),
    })
    .unwrap();

    // Verify decode vs encode vs T_range_http NEVER collide on baseline ratio!
    let dec_row = out
        .leaderboard
        .iter()
        .find(|r| r.trial_id == "tr_l_dec")
        .unwrap();
    let enc_row = out
        .leaderboard
        .iter()
        .find(|r| r.trial_id == "tr_l_enc")
        .unwrap();
    let http_row = out
        .leaderboard
        .iter()
        .find(|r| r.trial_id == "tr_l_http")
        .unwrap();
    assert!((dec_row.ratio_vs_baseline.unwrap() - 2.0).abs() < 1e-6);
    assert!((enc_row.ratio_vs_baseline.unwrap() - 2.0).abs() < 1e-6);
    assert!((http_row.ratio_vs_baseline.unwrap() - 3.0).abs() < 1e-6);

    // Stratum rates separate test_id (decode_op vs encode_op) AND transport_profile
    assert_eq!(out.stratum_rates.len(), 6);
    // Competitor safety failure filtered by tier=micro_kernel (bomb is e2e_serving) -> safety empty AND H11 InsufficientData
    assert!(out.safety.is_empty());
    let h11 = out.hypotheses.iter().find(|h| h.id == "H11").unwrap();
    assert_eq!(h11.verdict, GateVerdict::InsufficientData);

    // Unfiltered: competitor failed e2e_serving bomb, still NO libimg safety rows -> H11 remains InsufficientData!
    let out_all = generate_report(&ReportOptions {
        db_path: Some(db_path),
        check_hypotheses: true,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(out_all.safety.len(), 1);
    let h11_all = out_all.hypotheses.iter().find(|h| h.id == "H11").unwrap();
    assert_eq!(h11_all.verdict, GateVerdict::InsufficientData);
}

#[test]
fn r2_p1_atomic_ingest_rolls_back_completely_on_error_and_records_standalone_dims() {
    let tmp = TempDir::new().unwrap();
    let bad_jsonl = tmp.path().join("bad_batch.jsonl");
    let db_path = tmp.path().join("atomic.sqlite");

    let run = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-good-1".to_string(),
        started_at_utc: "2026-12-23T20:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-23T20:01:00Z".to_string()),
        git_sha: "9953528".to_string(),
        suite_id: "atomic".to_string(),
        corpus_slice: CorpusSlice::CiFast,
        notes: None,
    };
    let host = sample_host("host-atomic");
    let bin = sample_binary(
        "bin-atomic",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let inp = sample_input("inp-atomic", CorpusSlice::CiFast, None);
    let tst = sample_test(
        "tst-atomic",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );
    let tr = TrialSpec::build("tr-atomic", bin, inp, tst, host, sample_exec()).unwrap();
    let good_res = sample_result(
        &run.run_id,
        &tr,
        1_000_000,
        100.0,
        true,
        false,
        None,
        None,
        false,
    );
    // Second result references an unknown run_id -> FK failure must roll back run-good-1, tr, and good_res!
    let bad_res = sample_result(
        "run-does-not-exist",
        &tr,
        1_000_000,
        100.0,
        true,
        false,
        None,
        None,
        false,
    );

    let payload = [
        serde_json::to_string(&run).unwrap(),
        serde_json::to_string(&tr).unwrap(),
        serde_json::to_string(&good_res).unwrap(),
        serde_json::to_string(&bad_res).unwrap(),
    ]
    .join("\n")
        + "\n";
    fs::write(&bad_jsonl, payload).unwrap();

    assert!(ingest_paths(std::slice::from_ref(&bad_jsonl), &db_path, None).is_err());

    let db = TelemetryDb::open_read_only(&db_path).unwrap();
    for table in [
        "runs", "machines", "binaries", "inputs", "tests", "trials", "results",
    ] {
        assert_eq!(
            db.table_row_count(table).unwrap(),
            0,
            "table {table} must be empty after rollback"
        );
    }

    // P2.2: Standalone HostEnv/Binary/Input/Test records persist cleanly & report dimensions_ingested
    let dims_jsonl = tmp.path().join("dims.jsonl");
    let host2 = sample_host("host-standalone");
    let bin2 = sample_binary(
        "bin-standalone",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let inp2 = sample_input("inp-standalone", CorpusSlice::CiFast, None);
    let tst2 = sample_test(
        "tst-standalone",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );
    let dims_payload = [
        serde_json::to_string(&host2).unwrap(),
        serde_json::to_string(&bin2).unwrap(),
        serde_json::to_string(&inp2).unwrap(),
        serde_json::to_string(&tst2).unwrap(),
    ]
    .join("\n")
        + "\n";
    fs::write(&dims_jsonl, dims_payload).unwrap();
    let summary = ingest_paths(&[dims_jsonl], &db_path, None).unwrap();
    assert_eq!(summary.dimensions_ingested, 4);
    assert_eq!(db.table_row_count("machines").unwrap(), 1);
    assert_eq!(db.table_row_count("binaries").unwrap(), 1);
    assert_eq!(db.table_row_count("inputs").unwrap(), 1);
    assert_eq!(db.table_row_count("tests").unwrap(), 1);
}

#[test]
fn step3_e2e_procure_run_ingest_report_pipeline_passes() {
    let bin = env!("CARGO_BIN_EXE_libimg-bench");
    let tmp = TempDir::new().unwrap();
    let cache_dir = tmp.path().join("corpus_cache");
    let work_dir = tmp.path().join("work");
    let out_jsonl = tmp.path().join("results.jsonl");
    let db_path = tmp.path().join("bench.sqlite");
    let manifest = repo_root().join("configs/bench/corpus.lock.toml");
    let suite = repo_root().join("configs/bench/suites/ci_fast_smoke.toml");

    let proc_out = Command::new(bin)
        .args([
            "procure",
            "--manifest",
            manifest.to_str().unwrap(),
            "--slice",
            "ci_fast",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        proc_out.status.success(),
        "procure failed: {}",
        String::from_utf8_lossy(&proc_out.stderr)
    );

    // Run full 4-pass execution (omitting --baselines to also verify ancestor auto-discovery)
    let run_out = Command::new(bin)
        .args([
            "run",
            "--trials",
            suite.to_str().unwrap(),
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "--work-dir",
            work_dir.to_str().unwrap(),
            "--passes",
            "timing,memory,pmu_energy,oracle",
            "--allow-missing",
            "--out",
            out_jsonl.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .unwrap();
    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let run_json: serde_json::Value = serde_json::from_slice(&run_out.stdout).unwrap();
    assert_eq!(run_json["status"], "ok");
    let expected_trials = if cfg!(feature = "simd") { 60 } else { 40 };
    assert_eq!(run_json["trials_executed"], expected_trials);
    assert_eq!(run_json["results_valid_for_ranking"], expected_trials);

    // Report leaderboard & safety views + H11 gate
    let rep_lb = Command::new(bin)
        .args([
            "report",
            "--db",
            db_path.to_str().unwrap(),
            "--view",
            "leaderboard",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        rep_lb.status.success(),
        "report leaderboard failed: {}",
        String::from_utf8_lossy(&rep_lb.stderr)
    );
    let lb_json: serde_json::Value = serde_json::from_slice(&rep_lb.stdout).unwrap();
    assert!(!lb_json["leaderboard"].as_array().unwrap().is_empty());

    let rep_safety = Command::new(bin)
        .args([
            "report",
            "--db",
            db_path.to_str().unwrap(),
            "--view",
            "safety",
            "--check-hypotheses",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        rep_safety.status.success(),
        "report safety failed: stderr={} stdout={}",
        String::from_utf8_lossy(&rep_safety.stderr),
        String::from_utf8_lossy(&rep_safety.stdout)
    );
    let safety_json: serde_json::Value = serde_json::from_slice(&rep_safety.stdout).unwrap();
    let safety_rows = safety_json["safety"].as_array().unwrap();
    assert!(!safety_rows.is_empty());
    assert!(
        safety_rows.iter().all(|r| r["budget_honored"] == true
            && r["crash_or_ub"] == false
            && r["leaked_bytes"] == 0),
        "all executed bomb rows must be budget-honored, zero-crash, zero-leak: {safety_rows:?}"
    );
    let h11 = safety_json["hypotheses"]
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["id"] == "H11")
        .unwrap();
    assert_eq!(h11["verdict"], "PASS");

    let rep_rates = Command::new(bin)
        .args([
            "report",
            "--db",
            db_path.to_str().unwrap(),
            "--view",
            "corpus_rates",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        rep_rates.status.success(),
        "report corpus_rates failed: {}",
        String::from_utf8_lossy(&rep_rates.stderr)
    );
    let rates_json: serde_json::Value = serde_json::from_slice(&rep_rates.stdout).unwrap();
    assert!(
        !rates_json["sql_corpus_rates"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn step3_worker_stdio_executes_trial_and_rejects_second_lock() {
    use libimg_bench::procure::procure_corpus;
    use libimg_bench::worker::{BenchPass, ProtocolOverrides, WorkerEvent, WorkerRequest};
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let bin = env!("CARGO_BIN_EXE_libimg-bench");
    let tmp = TempDir::new().unwrap();
    let cache_dir = tmp.path().join("corpus");
    let work_dir = tmp.path().join("work");
    let manifest = repo_root().join("configs/bench/corpus.lock.toml");
    let proc_res = procure_corpus(
        &manifest,
        &cache_dir,
        SliceFilter::CiFast,
        &["syn_s0_checker_png".to_string()],
        None,
    )
    .unwrap();
    let rel_path = proc_res.verified_assets[0].rel_path.clone();

    let mut child = Command::new(bin)
        .args([
            "worker",
            "--stdio",
            "--work-dir",
            work_dir.to_str().unwrap(),
            "--corpus-dir",
            cache_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // 1. ProbeHost
    writeln!(
        stdin,
        "{}",
        serde_json::to_string(&WorkerRequest::ProbeHost).unwrap()
    )
    .unwrap();
    stdin.flush().unwrap();

    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    let ev: WorkerEvent = serde_json::from_str(line.trim()).unwrap();
    let host_env = match ev {
        WorkerEvent::HostProbed { host_env, .. } => *host_env,
        other => panic!("expected HostProbed, got {other:?}"),
    };

    // Concurrent worker on the same work_dir must fail due to exclusive flock
    let lock_out = Command::new(bin)
        .args([
            "worker",
            "--stdio",
            "--work-dir",
            work_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !lock_out.status.success(),
        "second worker on same work_dir must fail flock"
    );

    // 2. ExecuteTrial on syn_s0_checker_png
    let m_raw = fs::read_to_string(&manifest).unwrap();
    let m = CorpusManifest::from_toml_str(&m_raw).unwrap();
    let entry = m
        .assets
        .into_iter()
        .find(|a| a.asset_id == "syn_s0_checker_png")
        .unwrap();
    let inp = libimg_bench::procure::entry_to_input_spec(&entry).unwrap();
    let b_raw =
        fs::read_to_string(repo_root().join("configs/bench/baselines/rust_crates.toml")).unwrap();
    let bm = BaselineManifest::from_toml_str(&b_raw).unwrap();
    let bin_spec = bm
        .binaries
        .into_iter()
        .find(|b| b.binary_id == "image-rs-0.25")
        .unwrap();
    let tst = sample_test(
        "worker_png_decode",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );
    let trial = TrialSpec::build("worker_t1", bin_spec, inp, tst, host_env, sample_exec()).unwrap();

    let req = WorkerRequest::ExecuteTrial {
        run_id: "run-worker-test".to_string(),
        trial: Box::new(trial),
        asset_rel_path: rel_path,
        passes: vec![BenchPass::Timing, BenchPass::Memory, BenchPass::Oracle],
        protocol: ProtocolOverrides {
            warmup_ms: Some(10),
            min_sample_ms: Some(10),
            max_sample_ms: Some(100),
        },
        seed: 7,
    };
    writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
    stdin.flush().unwrap();

    line.clear();
    stdout.read_line(&mut line).unwrap();
    assert!(matches!(
        serde_json::from_str::<WorkerEvent>(line.trim()).unwrap(),
        WorkerEvent::TrialStarted { .. }
    ));

    line.clear();
    stdout.read_line(&mut line).unwrap();
    match serde_json::from_str::<WorkerEvent>(line.trim()).unwrap() {
        WorkerEvent::TrialResult { result } => {
            assert!(result.timing.median_ns > 0);
            assert!(result.memory.vm_hwm_bytes > 0);
            assert!(result.fidelity.passed);
            assert!(result.valid_for_ranking);
        }
        other => panic!("expected TrialResult, got {other:?}"),
    }

    writeln!(
        stdin,
        "{}",
        serde_json::to_string(&WorkerRequest::Shutdown).unwrap()
    )
    .unwrap();
    stdin.flush().unwrap();
    line.clear();
    stdout.read_line(&mut line).unwrap();
    assert!(matches!(
        serde_json::from_str::<WorkerEvent>(line.trim()).unwrap(),
        WorkerEvent::Done
    ));
    let st = child.wait().unwrap();
    assert!(st.success());
}

#[test]
fn step3_run_covers_all_five_transports_including_range_http() {
    use libimg_bench::ingest::BenchRecord;
    use libimg_bench::procure::procure_corpus;
    use libimg_bench::runner::{RunOptions, execute_run};

    let tmp = TempDir::new().unwrap();
    let cache_dir = tmp.path().join("corpus");
    let work_dir = tmp.path().join("work");
    let trials_path = tmp.path().join("explicit_trials.jsonl");
    let out_jsonl = tmp.path().join("out.jsonl");
    let manifest = repo_root().join("configs/bench/corpus.lock.toml");
    procure_corpus(
        &manifest,
        &cache_dir,
        SliceFilter::CiFast,
        &["syn_s0_checker_png".to_string()],
        None,
    )
    .unwrap();

    let m_raw = fs::read_to_string(&manifest).unwrap();
    let m = CorpusManifest::from_toml_str(&m_raw).unwrap();
    let entry = m
        .assets
        .into_iter()
        .find(|a| a.asset_id == "syn_s0_checker_png")
        .unwrap();
    let base_inp = libimg_bench::procure::entry_to_input_spec(&entry).unwrap();
    let b_raw =
        fs::read_to_string(repo_root().join("configs/bench/baselines/rust_crates.toml")).unwrap();
    let bm = BaselineManifest::from_toml_str(&b_raw).unwrap();
    let bin_spec = bm
        .binaries
        .into_iter()
        .find(|b| b.binary_id == "image-rs-0.25")
        .unwrap();
    let host = sample_host("local");
    let tst = sample_test(
        "transport_decode",
        BenchTier::MicroKernel,
        ComparisonMode::KernelEquivalent,
    );

    let transports = vec![
        TransportSpec {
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
        TransportSpec {
            profile: TransportProfile::TStream,
            api: "stream".to_string(),
            chunk_bytes: Some(1024),
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        TransportSpec {
            profile: TransportProfile::TWarmFs,
            api: "file".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        TransportSpec {
            profile: TransportProfile::TColdOoc,
            api: "file".to_string(),
            chunk_bytes: None,
            rtt_ms: 0.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 0,
            cold_evict: true,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
        TransportSpec {
            profile: TransportProfile::TRangeHttp,
            api: "http_range".to_string(),
            chunk_bytes: Some(1024),
            rtt_ms: 1.0,
            bandwidth_mbps: None,
            coalesce_max_gap_bytes: 512,
            cold_evict: false,
            verify_mincore_zero: false,
            cgroup_memory_max_bytes: None,
        },
    ];

    let mut jsonl = String::new();
    for (idx, tr_spec) in transports.into_iter().enumerate() {
        let mut inp = base_inp.clone();
        inp.transport = tr_spec;
        let trial = TrialSpec::build(
            format!("transport_trial_{idx}"),
            bin_spec.clone(),
            inp,
            tst.clone(),
            host.clone(),
            sample_exec(),
        )
        .unwrap();
        jsonl.push_str(&serde_json::to_string(&trial).unwrap());
        jsonl.push('\n');
    }
    fs::write(&trials_path, jsonl).unwrap();

    let summary = execute_run(&RunOptions {
        trials_path,
        baselines_paths: Vec::new(),
        cache_dir,
        work_dir,
        remote_work_dir: PathBuf::from("/tmp/libimg-bench-remote"),
        hosts: vec!["local".to_string()],
        passes: vec!["timing".to_string(), "oracle".to_string()],
        out_path: Some(out_jsonl.clone()),
        db_path: None,
        seed: Some(99),
        tier_filter: None,
        filter_glob: None,
        allow_missing_binaries: false,
    })
    .unwrap();
    assert_eq!(summary.trials_executed, 5);

    let out_raw = fs::read_to_string(&out_jsonl).unwrap();
    let results: Vec<ResultsSpec> = out_raw
        .lines()
        .filter_map(|l| serde_json::from_str::<BenchRecord>(l).ok())
        .filter_map(|r| match r {
            BenchRecord::Result(res) => Some(*res),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 5);
    let range_res = results
        .iter()
        .find(|r| r.transport.profile == TransportProfile::TRangeHttp)
        .unwrap();
    assert!(range_res.transport.range_requests >= 2);
    assert!(range_res.transport.bytes_read >= range_res.transport.file_size_bytes);
}

#[test]
fn h11_rejects_unrejected_fast_bomb_and_ignores_bench_ref() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("h11.sqlite");
    let jsonl_path = tmp.path().join("h11.jsonl");

    let run = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: "run-h11-001".to_string(),
        started_at_utc: "2026-12-23T20:00:00Z".to_string(),
        finished_at_utc: Some("2026-12-23T20:00:01Z".to_string()),
        git_sha: "abc1234".to_string(),
        suite_id: "ci_fast_bombs".to_string(),
        corpus_slice: CorpusSlice::Adversarial,
        notes: None,
    };
    let host = sample_host("worker-zen4");
    let bin_ref = sample_binary(
        "libimg-bench-ref",
        "libimg-bench-ref",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let bin_libimg = sample_binary(
        "libimg-safe",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let inp_bomb = sample_input(
        "b5_bomb",
        CorpusSlice::Adversarial,
        Some(AdversarialBombClass::B5MetadataChunkBomb),
    );
    let tst = sample_test(
        "t3_bomb",
        BenchTier::E2eServing,
        ComparisonMode::TaskEquivalent,
    );

    let tr_ref = TrialSpec::build(
        "tr_ref_b5",
        bin_ref,
        inp_bomb.clone(),
        tst.clone(),
        host.clone(),
        sample_exec(),
    )
    .unwrap();
    let tr_libimg = TrialSpec::build(
        "tr_libimg_b5",
        bin_libimg,
        inp_bomb,
        tst,
        host,
        sample_exec(),
    )
    .unwrap();

    // 1. Only libimg-bench-ref fails bomb rejection -> H11 must remain INSUFFICIENT_DATA,
    //    and v_leaderboard must exclude adversarial rows.
    let mut r_ref = sample_result(
        &run.run_id,
        &tr_ref,
        1_000,
        0.0,
        true,
        false,
        Some(1_000),
        Some(128),
        false,
    );
    r_ref.fidelity.passed = false;
    r_ref.valid_for_ranking = false;
    r_ref.invalid_reason = Some("fidelity.passed=false".to_string());

    let mut lines = format!(
        "{}\n{}\n{}\n",
        serde_json::to_string(&run).unwrap(),
        serde_json::to_string(&tr_ref).unwrap(),
        serde_json::to_string(&r_ref).unwrap(),
    );
    fs::write(&jsonl_path, &lines).unwrap();
    ingest_paths(std::slice::from_ref(&jsonl_path), &db_path, None).unwrap();

    let opts = ReportOptions {
        db_path: Some(db_path.clone()),
        check_hypotheses: true,
        ..Default::default()
    };
    let out1 = generate_report(&opts).unwrap();
    assert!(
        out1.leaderboard.is_empty(),
        "adversarial rows must not pollute leaderboard"
    );
    assert_eq!(out1.safety.len(), 1);
    assert!(!out1.safety[0].fidelity_passed);
    let h11_1 = out1.hypotheses.iter().find(|h| h.id == "H11").unwrap();
    assert_eq!(h11_1.verdict, GateVerdict::InsufficientData);
    assert!(!out1.any_gate_failed);

    // 2. Real libimg binary fails to reject a bomb in <100us / <64KiB -> H11 MUST Fail.
    let mut r_libimg = sample_result(
        &run.run_id,
        &tr_libimg,
        1_200,
        0.0,
        true,
        false,
        Some(1_200),
        Some(256),
        false,
    );
    r_libimg.fidelity.passed = false;
    r_libimg.valid_for_ranking = false;
    r_libimg.invalid_reason = Some("fidelity.passed=false".to_string());

    lines.push_str(&serde_json::to_string(&tr_libimg).unwrap());
    lines.push('\n');
    lines.push_str(&serde_json::to_string(&r_libimg).unwrap());
    lines.push('\n');
    fs::write(&jsonl_path, &lines).unwrap();
    ingest_paths(std::slice::from_ref(&jsonl_path), &db_path, None).unwrap();

    let out2 = generate_report(&opts).unwrap();
    assert!(out2.any_gate_failed);
    let h11_2 = out2.hypotheses.iter().find(|h| h.id == "H11").unwrap();
    assert_eq!(h11_2.verdict, GateVerdict::Fail);
}

#[test]
fn dashboard_export_and_serve_against_live_benchmarks_sqlite() {
    let root = repo_root();
    let db_path = root.join("data/benchmarks.sqlite");
    assert!(db_path.is_file(), "expected {}", db_path.display());
    assert!(
        !has_wal_or_shm_sidecars(&db_path),
        "baseline sqlite must start without -wal/-shm sidecars"
    );

    let tmp = TempDir::new().unwrap();
    let out_dir = tmp.path().join("dash_bundle");
    let summary = export_dashboard_bundle(&DashboardExportOptions {
        db_path: db_path.clone(),
        out_dir: out_dir.clone(),
    })
    .unwrap();

    // Verify strictly read-only open left zero -wal/-shm sidecars in data/
    assert!(
        !has_wal_or_shm_sidecars(&db_path),
        "dashboard export must open SQLite strictly read-only without creating -wal/-shm"
    );

    for asset in ["index.html", "styles.css", "app.js", "data.json"] {
        assert!(
            out_dir.join(asset).is_file(),
            "missing exported bundle file {asset}"
        );
    }

    let raw_json = fs::read_to_string(out_dir.join("data.json")).unwrap();
    let payload: DashboardPayload = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(payload.schema_version, DASHBOARD_SCHEMA_VERSION);
    assert!(!payload.runs.is_empty());
    assert!(!payload.host_envs.is_empty());
    assert!(!payload.binaries.is_empty());
    assert!(!payload.inputs.is_empty());
    assert!(!payload.tests.is_empty());
    assert!(!payload.trials.is_empty());
    assert!(!payload.leaderboard.is_empty());
    assert!(!payload.corpus_rates.is_empty());
    assert!(!payload.pareto_slices.is_empty());
    assert!(!payload.regression_series.is_empty());
    assert!(!payload.safety_rows.is_empty());
    assert_eq!(payload.hypothesis_gates.len(), 11);
    assert_eq!(summary.trial_count, payload.trials.len());
    assert_eq!(summary.hypothesis_gate_count, 11);

    // Check per-trial sample / quantile / join / logical_gb_s fields
    let first_ranked = payload
        .trials
        .iter()
        .find(|t| t.valid_for_ranking && !t.timing.samples_ns.is_empty())
        .expect("expected ranked trial with timing samples");
    assert!(first_ranked.timing.median_ns > 0);
    assert!(first_ranked.timing.min_ns > 0);
    assert!(first_ranked.throughput.src_mp_s > 0.0);
    assert!(first_ranked.logical_gb_s > 0.0);
    assert!(!first_ranked.binary_spec_sha256.is_empty());
    assert!(!first_ranked.input_spec_sha256.is_empty());
    assert!(!first_ranked.test_spec_sha256.is_empty());
    assert!(!first_ranked.host_env_sha256.is_empty());

    // Check sorted facets
    assert!(!payload.facets.tiers.is_empty());
    assert!(!payload.facets.libraries.is_empty());
    assert!(!payload.facets.formats.is_empty());
    assert!(!payload.facets.threads.is_empty());

    // Serve bundle via tiny_http on 127.0.0.1:0 and verify HTTP endpoints & path safety
    let srv = DashboardServer::start(&out_dir, 0).unwrap();
    assert!(srv.addr().starts_with("127.0.0.1:"));
    let base = srv.url();

    let cfg = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(std::time::Duration::from_secs(10)))
        .build();
    let agent: ureq::Agent = cfg.into();

    let mut r_index = agent.get(&base).call().unwrap();
    assert_eq!(r_index.status().as_u16(), 200);
    assert_eq!(
        r_index
            .headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        r_index
            .headers()
            .get("X-Content-Type-Options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    let html_body = r_index.body_mut().read_to_string().unwrap();
    assert!(html_body.contains("libimg Benchmark Telemetry"));
    assert!(html_body.contains("theme-toggle"));
    assert!(html_body.contains("#/overview"));
    assert!(html_body.contains("#/cut"));
    assert!(html_body.contains("#/compare"));
    assert!(html_body.contains("#/safety"));

    let mut r_css = agent.get(&format!("{base}styles.css")).call().unwrap();
    assert_eq!(r_css.status().as_u16(), 200);
    assert_eq!(
        r_css
            .headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("text/css")
    );
    let css_body = r_css.body_mut().read_to_string().unwrap();
    assert!(css_body.contains("data-theme=\"light\""));
    assert!(css_body.contains("data-theme=\"dark\""));

    let mut r_js = agent.get(&format!("{base}app.js")).call().unwrap();
    assert_eq!(r_js.status().as_u16(), 200);
    assert_eq!(
        r_js.headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("application/javascript")
    );
    let js_body = r_js.body_mut().read_to_string().unwrap();
    assert!(!js_body.contains("innerHTML"));
    for fn_name in [
        "normalizePayload",
        "computeParetoFrontier",
        "renderCompareView",
        "renderSafetyView",
        "renderSamplesHistogramSvg",
        "renderTrialDetail",
        "renderRunDetail",
        "renderLibraryDetail",
    ] {
        assert!(
            js_body.contains(fn_name),
            "app.js missing expected function {fn_name}"
        );
    }

    let mut r_data = agent.get(&format!("{base}data.json")).call().unwrap();
    assert_eq!(r_data.status().as_u16(), 200);
    assert_eq!(
        r_data
            .headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let served_payload: DashboardPayload =
        serde_json::from_str(&r_data.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(served_payload.trials.len(), payload.trials.len());

    let mut r_health = agent.get(&format!("{base}healthz")).call().unwrap();
    assert_eq!(r_health.status().as_u16(), 200);
    assert_eq!(
        r_health
            .headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    assert!(
        r_health
            .body_mut()
            .read_to_string()
            .unwrap()
            .contains("\"ok\"")
    );

    // HEAD / returns 200 with Content-Length and empty body
    let mut r_head = agent.head(&base).call().unwrap();
    assert_eq!(r_head.status().as_u16(), 200);
    let head_cl: usize = r_head
        .headers()
        .get("Content-Length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap();
    assert_eq!(head_cl, html_body.len());
    assert!(r_head.body_mut().read_to_vec().unwrap().is_empty());

    // Non-GET/HEAD method returns 405 with Allow: GET, HEAD and readable body without hanging
    let mut r_post = agent.post(&base).send_empty().unwrap();
    assert_eq!(r_post.status().as_u16(), 405);
    assert_eq!(
        r_post.headers().get("Allow").and_then(|v| v.to_str().ok()),
        Some("GET, HEAD")
    );
    assert_eq!(
        r_post.body_mut().read_to_string().unwrap(),
        "Method Not Allowed\n"
    );

    // Path traversal / unknown routes must return 404
    let r_traversal = agent.get(&format!("{base}../etc/passwd")).call().unwrap();
    assert_eq!(r_traversal.status().as_u16(), 404);
    let r_missing = agent.get(&format!("{base}nonexistent")).call().unwrap();
    assert_eq!(r_missing.status().as_u16(), 404);
}

#[test]
fn cli_dashboard_exports_bundle_without_serve() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let out_dir = tmp.path().join("cli_dash");

    let status = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "dashboard",
            "--db",
            root.join("data/benchmarks.sqlite").to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(out_dir.join("data.json").is_file());
    assert!(out_dir.join("index.html").is_file());
}

fn run_suite_to_sqlite(suite_rel: &str, tmp: &TempDir, db_path: &Path) -> usize {
    let root = repo_root();
    let suite_path = root.join(suite_rel);
    let baselines = root.join("configs/bench/baselines");
    let out_jsonl = tmp
        .path()
        .join(format!("{}.jsonl", suite_rel.replace(['/', '.'], "_")));
    let out = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "run",
            "--trials",
            suite_path.to_str().unwrap(),
            "--baselines",
            baselines.to_str().unwrap(),
            "--cache-dir",
            tmp.path().join("corpus").to_str().unwrap(),
            "--work-dir",
            tmp.path().join("work").to_str().unwrap(),
            "--passes",
            "timing,memory,oracle",
            "--out",
            out_jsonl.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
            "--seed",
            "20261224",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "libimg-bench run failed for {suite_rel}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::read_to_string(&out_jsonl)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count()
}

#[test]
fn m3_codecs_exr_and_raw_dng_pass_oracles_and_h9() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("m3_codecs.sqlite");

    let s_codecs = run_suite_to_sqlite(
        "configs/bench/suites/ci_fast_libimg_m3_codecs.toml",
        &tmp,
        &db_path,
    );
    assert!(s_codecs >= 9);

    let s_exr = run_suite_to_sqlite(
        "configs/bench/suites/ci_fast_libimg_exr.toml",
        &tmp,
        &db_path,
    );
    assert!(s_exr >= 3);

    let s_dng = run_suite_to_sqlite(
        "configs/bench/suites/ci_fast_libimg_raw_dng.toml",
        &tmp,
        &db_path,
    );
    assert!(s_dng >= 2);

    let s_raw = run_suite_to_sqlite(
        "configs/bench/suites/ci_fast_libimg_raw.toml",
        &tmp,
        &db_path,
    );
    assert!(s_raw >= 3);

    let report = generate_report(&ReportOptions {
        db_path: Some(db_path),
        jsonl_inputs: vec![],
        view: ReportView::All,
        format: ReportFormat::Json,
        tier: None,
        comparison_mode: None,
        host_id: None,
        baseline: None,
        check_hypotheses: true,
        require_all_gates: false,
        strict_single_stratum: false,
    })
    .unwrap();

    assert_eq!(report.leaderboard.len(), 17);
    let h9 = report
        .hypotheses
        .iter()
        .find(|g| g.id == "H9")
        .expect("missing H9 gate");
    assert_eq!(h9.verdict, GateVerdict::Pass, "H9 failed: {}", h9.detail);
    assert!(
        h9.sample_count >= 2,
        "expected >=2 libimg-raw samples (unpack + DNG develop), got {}",
        h9.sample_count
    );
}

#[test]
fn m3_agent_probe_dry_run_and_serving_mxn_pass_h10() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("m3_agent.sqlite");

    let summary = run_suite_to_sqlite(
        "configs/bench/suites/ci_fast_libimg_agent_serving.toml",
        &tmp,
        &db_path,
    );
    assert!(summary >= 4);

    let db = TelemetryDb::open(&db_path).unwrap();
    let mut stmt = db
        .connection()
        .prepare("SELECT valid_for_ranking, raw_json FROM results")
        .unwrap();
    let rows: Vec<(i64, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(rows.len(), 4);
    for (valid, raw_json) in &rows {
        assert_eq!(*valid, 1);
        let parsed: ResultsSpec = serde_json::from_str(raw_json).unwrap();
        let ingest = parsed.transport.header_ingest_bytes;
        assert!(
            ingest > 0 && ingest <= 65_536,
            "header_ingest_bytes={ingest}"
        );
        let srv = parsed
            .timing
            .serving
            .as_ref()
            .expect("missing serving metrics");
        assert_eq!(srv.error_rate, 0.0);
        assert!(srv.req_per_s > 0.0);
        assert!(srv.goodput_mp_s > 0.0);
        assert!(parsed.memory.vm_hwm_bytes > 0);
    }

    let report = generate_report(&ReportOptions {
        db_path: Some(db_path),
        jsonl_inputs: vec![],
        view: ReportView::All,
        format: ReportFormat::Json,
        tier: None,
        comparison_mode: None,
        host_id: None,
        baseline: None,
        check_hypotheses: true,
        require_all_gates: false,
        strict_single_stratum: false,
    })
    .unwrap();
    let h10 = report
        .hypotheses
        .iter()
        .find(|g| g.id == "H10")
        .expect("missing H10 gate");
    assert_eq!(h10.verdict, GateVerdict::Pass, "H10 failed: {}", h10.detail);
}

#[test]
fn m3_wasm_chrome_pipeline_builds_measures_brotli_and_passes_h7() {
    assert!(
        libimg_bench::wasm_runner::has_chrome_wasm_bundle_host(),
        "expected google-chrome + wasm-bindgen host for M3 WASM test"
    );
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("m3_wasm.sqlite");

    let summary = run_suite_to_sqlite(
        "configs/bench/suites/ci_fast_libimg_wasm.toml",
        &tmp,
        &db_path,
    );
    assert!(summary >= 8);

    let report = generate_report(&ReportOptions {
        db_path: Some(db_path),
        jsonl_inputs: vec![],
        view: ReportView::All,
        format: ReportFormat::Json,
        tier: None,
        comparison_mode: None,
        host_id: None,
        baseline: None,
        check_hypotheses: true,
        require_all_gates: false,
        strict_single_stratum: false,
    })
    .unwrap();

    assert_eq!(report.wasm.len(), 8);
    let mut saw_minimal = false;
    let mut saw_web_default = false;
    let mut saw_full_raw_hdr = false;
    for row in &report.wasm {
        assert!(
            row.valid_for_ranking,
            "wasm row invalid: {:?}",
            row.binary_id
        );
        let br = row.wasm_brotli_bytes.expect("missing wasm_brotli_bytes");
        match row.wasm_features_profile.as_deref() {
            Some("minimal") => {
                saw_minimal = true;
                assert!(br <= 250 * 1024, "minimal brotli {br} > 250 KiB");
            }
            Some("web_default") => {
                saw_web_default = true;
                assert!(br <= 600 * 1024, "web_default brotli {br} > 600 KiB");
            }
            Some("full_raw_hdr") => {
                saw_full_raw_hdr = true;
                assert!(br > 0, "full_raw_hdr brotli must be > 0");
            }
            other => panic!("unexpected wasm_features_profile: {other:?}"),
        }
        assert!(row.wasm_fetch_compile_ms.unwrap_or(0.0) > 0.0);
        assert!(row.wasm_instantiate_ms.unwrap_or(0.0) > 0.0);
    }
    assert!(saw_minimal && saw_web_default && saw_full_raw_hdr);

    let h7 = report
        .hypotheses
        .iter()
        .find(|g| g.id == "H7")
        .expect("missing H7 gate");
    assert_eq!(h7.verdict, GateVerdict::Pass, "H7 failed: {}", h7.detail);

    // Verify libimg-wasm-web-default rejects B1 decompression bomb cleanly inside Chrome
    // without triggering an OOM/trap, reusing the same warm --work-dir bundle cache.
    let bomb_db = tmp.path().join("m3_wasm_bomb.sqlite");
    let bomb_suite = tmp.path().join("m3_wasm_b1_bomb.toml");
    let root = repo_root();
    fs::write(
        &bomb_suite,
        format!(
            r#"schema_version = "libimg.bench.suite.v1"
suite_id = "m3_wasm_b1_bomb_v1"

[inputs]
manifest = "{}"
corpus_slice = "adversarial"
assets = ["bomb_b1_png_deflate"]
transport = {{ profile = "T_mem", api = "slice", rtt_ms = 0.0 }}

[test]
test_id = "t3.m3_wasm_b1_bomb"
tier = "e2e_serving"
comparison_mode = "task_equivalent"
math_contract = {{ working_precision = "u8", transfer_space = "srgb", alpha_mode = "none", allow_shrink_on_load = false, allow_fast_dct_or_upsample = false }}
protocol = {{ passes = ["timing", "memory", "oracle"], warmup_iters = 1, timed_runs = 2, min_sample_ms = 10, max_sample_ms = 500, interleave_with_baseline = true }}
oracle = {{ class = "Class1", reference_id = "libimg-bench-ref", metrics = ["exact_bit_mismatches"] }}
safety_budget = {{ max_live_bytes = 134217728, max_total_bytes = 536870912, max_wall_ms = 5000 }}

[[test.operation.nodes]]
id = "n0"
op = "decode"

[[test.operation.nodes]]
id = "n1"
op = "sink_memory"

[matrix]
binaries = ["libimg-wasm-web-default"]
inner_threads_n = [1]
"#,
            root.join("configs/bench/corpus.lock.toml").display()
        ),
    )
    .unwrap();
    let bomb_jsonl = tmp.path().join("m3_wasm_bomb.jsonl");
    let bomb_out = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "run",
            "--trials",
            bomb_suite.to_str().unwrap(),
            "--baselines",
            root.join("configs/bench/baselines").to_str().unwrap(),
            "--cache-dir",
            tmp.path().join("corpus").to_str().unwrap(),
            "--work-dir",
            tmp.path().join("work").to_str().unwrap(),
            "--passes",
            "timing,memory,oracle",
            "--out",
            bomb_jsonl.to_str().unwrap(),
            "--db",
            bomb_db.to_str().unwrap(),
            "--seed",
            "20261224",
        ])
        .output()
        .unwrap();
    assert!(
        bomb_out.status.success(),
        "wasm b1 bomb run failed: {}",
        String::from_utf8_lossy(&bomb_out.stderr)
    );
    let bomb_report = generate_report(&ReportOptions {
        db_path: Some(bomb_db),
        jsonl_inputs: vec![],
        view: ReportView::All,
        format: ReportFormat::Json,
        tier: None,
        comparison_mode: None,
        host_id: None,
        baseline: None,
        check_hypotheses: false,
        require_all_gates: false,
        strict_single_stratum: false,
    })
    .unwrap();
    assert_eq!(bomb_report.safety.len(), 1);
    let ws = &bomb_report.safety[0];
    assert!(
        ws.fidelity_passed,
        "wasm B1 not rejected cleanly: {:?}",
        ws.invalid_reason
    );
    assert!(ws.budget_honored, "wasm B1 exceeded budget");
    assert!(!ws.crash_or_ub, "wasm B1 crashed/trapped");
    assert_eq!(ws.leaked_bytes, 0, "wasm B1 leaked bytes");
}

#[test]
fn m3_agent_rejects_b1_bomb_cleanly_in_native_subprocess() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("m3_agent_bombs.sqlite");
    let suite_path = tmp.path().join("m3_agent_b1_bombs.toml");
    let corpus_manifest = root.join("configs/bench/corpus.lock.toml");
    fs::write(
        &suite_path,
        format!(
            r#"schema_version = "libimg.bench.suite.v1"
suite_id = "m3_agent_b1_bombs_v1"

[inputs]
manifest = "{}"
corpus_slice = "adversarial"
assets = ["bomb_b1_png_deflate"]
transport = {{ profile = "T_mem", api = "slice", rtt_ms = 0.0 }}

[test]
test_id = "t3.m3_agent_b1_bombs"
tier = "e2e_serving"
comparison_mode = "task_equivalent"
math_contract = {{ working_precision = "u8", transfer_space = "srgb", alpha_mode = "none", allow_shrink_on_load = false, allow_fast_dct_or_upsample = false }}
protocol = {{ passes = ["timing", "memory", "oracle"], warmup_iters = 1, timed_runs = 3, min_sample_ms = 10, max_sample_ms = 500, interleave_with_baseline = true }}
oracle = {{ class = "Class1", reference_id = "libimg-bench-ref", metrics = ["exact_bit_mismatches"] }}
safety_budget = {{ max_live_bytes = 134217728, max_total_bytes = 536870912, max_wall_ms = 5000 }}

[[test.operation.nodes]]
id = "n0"
op = "decode"

[[test.operation.nodes]]
id = "n1"
op = "sink_memory"

[matrix]
binaries = ["libimg-agent"]
inner_threads_n = [1]
"#,
            corpus_manifest.display()
        ),
    )
    .unwrap();

    let out_jsonl = tmp.path().join("m3_agent_bombs.jsonl");
    let out = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "run",
            "--trials",
            suite_path.to_str().unwrap(),
            "--baselines",
            root.join("configs/bench/baselines").to_str().unwrap(),
            "--cache-dir",
            tmp.path().join("corpus").to_str().unwrap(),
            "--work-dir",
            tmp.path().join("work").to_str().unwrap(),
            "--passes",
            "timing,memory,oracle",
            "--out",
            out_jsonl.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
            "--seed",
            "20261224",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "m3 agent bomb run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report = generate_report(&ReportOptions {
        db_path: Some(db_path),
        jsonl_inputs: vec![],
        view: ReportView::All,
        format: ReportFormat::Json,
        tier: None,
        comparison_mode: None,
        host_id: None,
        baseline: None,
        check_hypotheses: false,
        require_all_gates: false,
        strict_single_stratum: false,
    })
    .unwrap();
    assert_eq!(report.safety.len(), 1);
    let s = &report.safety[0];
    assert!(
        s.fidelity_passed,
        "{} failed to reject B1 bomb cleanly: {:?}",
        s.binary_id, s.invalid_reason
    );
    assert!(s.budget_honored, "{} exceeded budget", s.binary_id);
    assert!(!s.crash_or_ub, "{} crashed/trapped", s.binary_id);
    assert_eq!(s.leaked_bytes, 0, "{} leaked bytes", s.binary_id);
}

#[test]
fn doctor_sanitizes_machine_id_and_persists_reversible_host_map_via_env() {
    let bin = env!("CARGO_BIN_EXE_libimg-bench");
    let tmp = TempDir::new().unwrap();
    let map_path = tmp.path().join("nested").join("host_map.local.json");

    let out = Command::new(bin)
        .env("LIBIMG_HOST_MAP", &map_path)
        .args(["doctor", "--no-calibrate", "--format", "json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let host_env = &doc["hosts"][0]["host_env"];
    let machine_id = host_env["machine_id"].as_str().unwrap();
    let os = host_env["os"].as_str().unwrap();
    let arch = host_env["arch"].as_str().unwrap();
    let prefix = format!("{os}-{arch}-");
    assert!(
        machine_id.starts_with(&prefix),
        "expected sanitized prefix {prefix}, got {machine_id}"
    );
    let suffix = &machine_id[prefix.len()..];
    assert_eq!(suffix.len(), 12);
    assert!(suffix.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')));

    let show_out = Command::new(bin)
        .env("LIBIMG_HOST_MAP", &map_path)
        .args(["doctor", "--show-host-map", "--format", "json"])
        .output()
        .unwrap();
    assert!(show_out.status.success());
    let map_val: serde_json::Value = serde_json::from_slice(&show_out.stdout).unwrap();
    let raw_host = map_val[machine_id]
        .as_str()
        .expect("sanitized machine_id present in host map");
    assert!(!raw_host.is_empty());
    assert!(!host_env.to_string().contains(raw_host));
    assert_eq!(
        machine_id,
        libimg_bench::doctor::sanitize_machine_id(raw_host, os, arch)
    );

    let lookup_out = Command::new(bin)
        .env("LIBIMG_HOST_MAP", &map_path)
        .args(["doctor", "--map-host", machine_id, "--format", "json"])
        .output()
        .unwrap();
    assert!(lookup_out.status.success());
    let entry: serde_json::Value = serde_json::from_slice(&lookup_out.stdout).unwrap();
    assert_eq!(entry["sanitized_id"].as_str(), Some(machine_id));
    assert_eq!(entry["raw_hostname"].as_str(), Some(raw_host));

    let rev_out = Command::new(bin)
        .env("LIBIMG_HOST_MAP", &map_path)
        .args(["doctor", "--map-host", raw_host, "--format", "json"])
        .output()
        .unwrap();
    assert!(rev_out.status.success());
    let rev_entry: serde_json::Value = serde_json::from_slice(&rev_out.stdout).unwrap();
    assert_eq!(rev_entry["sanitized_id"].as_str(), Some(machine_id));
    assert_eq!(rev_entry["raw_hostname"].as_str(), Some(raw_host));
}

#[test]
fn h1_requires_both_forbid_unsafe_and_isolated_simd_baseline_ratios() {
    let eval_case = |safe_paired_mp_s: Option<f64>,
                     simd_paired_mp_s: Option<f64>,
                     add_unpaired_safe: bool,
                     add_unpaired_simd: bool|
     -> libimg_bench::report::HypothesisGateResult {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("h1.sqlite");
        let host = sample_host("linux-x86_64-0123456789ab");
        let bin_safe = sample_binary(
            "libimg-safe",
            "libimg",
            UnsafeTier::ForbidUnsafe,
            FairnessTier::PureSafe,
            false,
        );
        let bin_simd = sample_binary(
            "libimg-native-simd",
            "libimg",
            UnsafeTier::IsolatedSimdAsm,
            FairnessTier::MatchedLlvm,
            false,
        );
        let bin_base = sample_binary(
            "image-rs-0.25",
            "image",
            UnsafeTier::ForbidUnsafe,
            FairnessTier::PureSafe,
            false,
        );
        let inp_paired = sample_input("paired_ppm", CorpusSlice::CiFast, None);
        let inp_unpaired = sample_input("unpaired_mask", CorpusSlice::CiFast, None);
        let tst = sample_test(
            "t1_simd_paired",
            BenchTier::MicroKernel,
            ComparisonMode::KernelEquivalent,
        );

        let mut db = TelemetryDb::open(&db_path).unwrap();
        let run = RunMetadata {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            run_id: "run-h1-gate".to_string(),
            started_at_utc: "2026-12-24T16:00:00Z".to_string(),
            finished_at_utc: Some("2026-12-24T16:01:00Z".to_string()),
            git_sha: "e78f7a4".to_string(),
            suite_id: "ci_fast_libimg_simd_paired_v1".to_string(),
            corpus_slice: CorpusSlice::CiFast,
            notes: None,
        };
        db.ingest_run(&run).unwrap();
        let tr_base = TrialSpec::build(
            "tr_base",
            bin_base,
            inp_paired.clone(),
            tst.clone(),
            host.clone(),
            sample_exec(),
        )
        .unwrap();
        db.ingest_trial(&tr_base).unwrap();
        db.ingest_result(&sample_result(
            &run.run_id,
            &tr_base,
            1_000_000,
            100.0,
            true,
            false,
            None,
            None,
            false,
        ))
        .unwrap();

        if let Some(mp_s) = safe_paired_mp_s {
            let tr = TrialSpec::build(
                "tr_safe",
                bin_safe.clone(),
                inp_paired.clone(),
                tst.clone(),
                host.clone(),
                sample_exec(),
            )
            .unwrap();
            db.ingest_trial(&tr).unwrap();
            db.ingest_result(&sample_result(
                &run.run_id,
                &tr,
                1_000_000,
                mp_s,
                true,
                false,
                None,
                None,
                false,
            ))
            .unwrap();
        }
        if let Some(mp_s) = simd_paired_mp_s {
            let tr = TrialSpec::build(
                "tr_simd",
                bin_simd.clone(),
                inp_paired,
                tst.clone(),
                host.clone(),
                sample_exec(),
            )
            .unwrap();
            db.ingest_trial(&tr).unwrap();
            db.ingest_result(&sample_result(
                &run.run_id,
                &tr,
                500_000,
                mp_s,
                true,
                false,
                None,
                None,
                false,
            ))
            .unwrap();
        }
        if add_unpaired_safe {
            let tr = TrialSpec::build(
                "tr_safe_unpaired",
                bin_safe,
                inp_unpaired.clone(),
                tst.clone(),
                host.clone(),
                sample_exec(),
            )
            .unwrap();
            db.ingest_trial(&tr).unwrap();
            db.ingest_result(&sample_result(
                &run.run_id,
                &tr,
                500_000,
                500.0,
                true,
                false,
                None,
                None,
                false,
            ))
            .unwrap();
        }
        if add_unpaired_simd {
            let tr = TrialSpec::build(
                "tr_simd_unpaired",
                bin_simd,
                inp_unpaired,
                tst,
                host,
                sample_exec(),
            )
            .unwrap();
            db.ingest_trial(&tr).unwrap();
            db.ingest_result(&sample_result(
                &run.run_id,
                &tr,
                500_000,
                500.0,
                true,
                false,
                None,
                None,
                false,
            ))
            .unwrap();
        }
        drop(db);

        let out = generate_report(&ReportOptions {
            db_path: Some(db_path),
            baseline: Some("image-rs-0.25".to_string()),
            check_hypotheses: true,
            ..Default::default()
        })
        .unwrap();
        out.hypotheses.into_iter().find(|h| h.id == "H1").unwrap()
    };

    // Unpaired isolated_simd_asm row without baseline ratio must NOT unlock H1.
    let g = eval_case(Some(120.0), None, false, true);
    assert_eq!(g.verdict, GateVerdict::InsufficientData, "{}", g.detail);

    // Unpaired forbid_unsafe row without baseline ratio must NOT unlock H1.
    let g = eval_case(None, Some(220.0), true, false);
    assert_eq!(g.verdict, GateVerdict::InsufficientData, "{}", g.detail);

    // Regressed forbid_unsafe (0.50x) must fail even when pooled geomean (1.225x) >= 0.90x.
    let g = eval_case(Some(50.0), Some(300.0), false, false);
    assert_eq!(g.verdict, GateVerdict::Fail, "{}", g.detail);

    // Regressed isolated_simd_asm (0.80x) must fail even when pooled geomean (1.549x) >= 0.90x.
    let g = eval_case(Some(300.0), Some(80.0), false, false);
    assert_eq!(g.verdict, GateVerdict::Fail, "{}", g.detail);

    // Both tiers paired with ratio_vs_baseline and >= 0.90x passes cleanly.
    let g = eval_case(Some(95.0), Some(240.0), true, false);
    assert_eq!(g.verdict, GateVerdict::Pass, "{}", g.detail);
    assert_eq!(g.sample_count, 2);
}

#[test]
fn libimg_native_simd_adapter_and_paired_micro_kernel_oracles() {
    use libimg_bench::adapters::{AdapterKind, resolve_adapter};
    use libimg_bench::runner::{RunOptions, execute_run};

    let root = repo_root();
    let dir = tempfile::tempdir().unwrap();
    let safe_bin = sample_binary(
        "libimg-safe",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let simd_bin = sample_binary(
        "libimg-native-simd",
        "libimg",
        UnsafeTier::IsolatedSimdAsm,
        FairnessTier::MatchedLlvm,
        false,
    );
    assert!(matches!(
        resolve_adapter(&safe_bin, dir.path()).unwrap(),
        Some(AdapterKind::LibimgSafe)
    ));
    let resolved_simd = resolve_adapter(&simd_bin, dir.path()).unwrap();
    if cfg!(feature = "simd") {
        assert!(matches!(resolved_simd, Some(AdapterKind::LibimgSimd)));
    } else {
        assert!(resolved_simd.is_none());
        return;
    }

    let cache_dir = dir.path().join("corpus");
    let work_dir = dir.path().join("work");
    let db_path = dir.path().join("paired.sqlite");

    // 1. Validate Class1 bit-exact `convert_f32` (`u8 -> rgba_f32 -> u8`) across all 4 adapters.
    let c1_suite = dir.path().join("convert_f32.toml");
    fs::write(
        &c1_suite,
        format!(
            r#"schema_version = "libimg.bench.suite.v1"
suite_id = "test_simd_convert_f32_class1"

[inputs]
manifest = "{manifest}"
corpus_slice = "ci_fast"
assets = ["syn_s0_gradient_ppm", "syn_s1_uialpha_png"]
transport = {{ profile = "T_mem", api = "slice", rtt_ms = 0.0 }}

[test]
test_id = "t1.test_simd_convert_f32"
tier = "micro_kernel"
comparison_mode = "kernel_equivalent"
math_contract = {{ working_precision = "f32", transfer_space = "linear", alpha_mode = "straight", allow_shrink_on_load = false, allow_fast_dct_or_upsample = false }}
protocol = {{ passes = ["timing", "oracle"], warmup_iters = 0, timed_runs = 1, min_sample_ms = 1, interleave_with_baseline = false }}
oracle = {{ class = "Class1", reference_id = "libimg-bench-ref", metrics = ["exact_bit_mismatches"] }}
safety_budget = {{ max_live_bytes = 268435456, max_total_bytes = 536870912, max_wall_ms = 10000 }}

[[test.operation.nodes]]
id = "n0"
op = "decode"

[[test.operation.nodes]]
id = "n1"
op = "convert_f32"

[[test.operation.nodes]]
id = "n2"
op = "sink_memory"

[matrix]
binaries = ["libimg-safe", "libimg-native-simd", "image-rs-0.25", "libimg-bench-ref"]
inner_threads_n = [1]
backends = ["cpu"]
require_matching_fairness_tier = false
"#,
            manifest = root.join("configs/bench/corpus.lock.toml").display()
        ),
    )
    .unwrap();

    let mk_opts = |trials_path: PathBuf, out_name: &str, filter_glob: Option<String>| RunOptions {
        trials_path,
        baselines_paths: vec![root.join("configs/bench/baselines")],
        cache_dir: cache_dir.clone(),
        work_dir: work_dir.clone(),
        remote_work_dir: dir.path().join("remote"),
        hosts: vec!["local".to_string()],
        passes: vec!["timing".to_string(), "oracle".to_string()],
        out_path: Some(dir.path().join(out_name)),
        db_path: Some(db_path.clone()),
        seed: Some(7),
        tier_filter: None,
        filter_glob,
        allow_missing_binaries: false,
    };

    let c1_summary = execute_run(&mk_opts(c1_suite, "c1.jsonl", None)).unwrap();
    assert_eq!(c1_summary.trials_executed, 8);
    assert_eq!(c1_summary.trials_skipped, 0);
    for r in &c1_summary.results {
        assert!(r.fidelity.passed, "Class1 failed for {}", r.trial_id);
        assert_eq!(r.fidelity.exact_bit_mismatches, Some(0));
    }

    // 2. Validate standalone `opchain` pairing (including `execute_image_rs` opchain support).
    let op_suite = dir.path().join("opchain_paired.toml");
    fs::write(
        &op_suite,
        format!(
            r#"schema_version = "libimg.bench.suite.v1"
suite_id = "test_simd_opchain_paired_class2"

[inputs]
manifest = "{manifest}"
corpus_slice = "ci_fast"
assets = ["syn_s1_uialpha_png"]
transport = {{ profile = "T_mem", api = "slice", rtt_ms = 0.0 }}

[test]
test_id = "t1.test_simd_opchain_paired"
tier = "micro_kernel"
comparison_mode = "kernel_equivalent"
math_contract = {{ working_precision = "f32", transfer_space = "linear", alpha_mode = "straight", allow_shrink_on_load = false, allow_fast_dct_or_upsample = false }}
protocol = {{ passes = ["timing", "oracle"], warmup_iters = 0, timed_runs = 1, min_sample_ms = 1, interleave_with_baseline = false }}
oracle = {{ class = "Class2", reference_id = "libimg-bench-ref", metrics = ["max_abs_err", "rmse"], thresholds = {{ max_lsb = 1.01, max_rmse = 0.002 }} }}
safety_budget = {{ max_live_bytes = 268435456, max_total_bytes = 536870912, max_wall_ms = 10000 }}

[[test.operation.nodes]]
id = "n0"
op = "decode"

[[test.operation.nodes]]
id = "n1"
op = "opchain"

[[test.operation.nodes]]
id = "n2"
op = "sink_memory"

[matrix]
binaries = ["libimg-safe", "libimg-native-simd", "image-rs-0.25", "libimg-bench-ref"]
inner_threads_n = [1]
backends = ["cpu"]
require_matching_fairness_tier = false
"#,
            manifest = root.join("configs/bench/corpus.lock.toml").display()
        ),
    )
    .unwrap();
    let op_summary = execute_run(&mk_opts(op_suite, "op.jsonl", None)).unwrap();
    assert_eq!(op_summary.trials_executed, 4);
    for r in &op_summary.results {
        assert!(
            r.fidelity.passed,
            "opchain Class2 failed for {}: {:?}",
            r.trial_id, r.fidelity
        );
    }

    // 3. Validate canonical `ci_fast_libimg_simd_paired.toml` (opchain + blur Class2 <= 1 LSB).
    let paired_summary = execute_run(&mk_opts(
        root.join("configs/bench/suites/ci_fast_libimg_simd_paired.toml"),
        "paired.jsonl",
        Some("*syn_s0_gradient_ppm*".to_string()),
    ))
    .unwrap();
    assert_eq!(paired_summary.trials_executed, 4);
    assert_eq!(paired_summary.trials_skipped, 12);
    assert!(paired_summary.skipped_binaries.is_empty());
    for r in &paired_summary.results {
        assert!(
            r.fidelity.passed,
            "Class2 failed for {}: {:?}",
            r.trial_id, r.fidelity
        );
    }

    // Both tiers must be paired with image-rs-0.25 in the report leaderboard.
    let rep = generate_report(&ReportOptions {
        db_path: Some(db_path),
        baseline: Some("image-rs-0.25".to_string()),
        check_hypotheses: true,
        ..Default::default()
    })
    .unwrap();
    let h1 = rep.hypotheses.iter().find(|h| h.id == "H1").unwrap();
    assert_ne!(h1.verdict, GateVerdict::InsufficientData, "{}", h1.detail);
    assert_eq!(h1.sample_count, 8);
}

#[test]
fn h6_gate_enforces_three_number_chain_readback_leak_and_fidelity_invariants() {
    use libimg_bench_schema::GpuTimingMetrics;

    let valid_gpu = || GpuTimingMetrics {
        t_cold_init_ns: 25_000_000,
        t_kernel_pipelined_ns: 1_200_000,
        t_e2e_host_pageable_ns: 2_800_000,
        t_e2e_host_pinned_ns: 2_100_000,
        t_e2e_unified_shared_ns: None,
        t_chain_k_ns: Some(3_400_000),
    };
    // `sample_input` is 2000 x 1000 x 1 frame x 3 channels x u8 = 6_000_000 bytes.
    const DST_BYTES: u64 = 6_000_000;

    let eval_case = |mutate: &dyn Fn(&mut ResultsSpec)| -> (GateVerdict, usize, String) {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("h6.sqlite");
        let mut db = TelemetryDb::open(&db_path).unwrap();
        let run = RunMetadata {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            run_id: "run-h6-unit".to_string(),
            started_at_utc: "2026-12-24T18:00:00Z".to_string(),
            finished_at_utc: Some("2026-12-24T18:01:00Z".to_string()),
            git_sha: "e78f7a4".to_string(),
            suite_id: "ci_fast_libimg_wgpu_v1".to_string(),
            corpus_slice: CorpusSlice::CiFast,
            notes: None,
        };
        db.ingest_run(&run).unwrap();
        let host = sample_host("host_h6");
        let bin = sample_binary(
            "libimg-wgpu",
            "libimg",
            UnsafeTier::ForbidUnsafe,
            FairnessTier::PureSafe,
            false,
        );
        let inp = sample_input("syn_h6_rgb", CorpusSlice::CiFast, None);
        let tst = sample_test(
            "t2.ci_fast_libimg_wgpu_opchain_h6",
            BenchTier::Pipeline,
            ComparisonMode::TaskEquivalent,
        );
        let tr = TrialSpec::build("tr_h6", bin, inp, tst, host, sample_exec()).unwrap();
        db.ingest_trial(&tr).unwrap();

        let mut res = sample_result(
            &run.run_id,
            &tr,
            2_100_000,
            952.0,
            true,
            false,
            None,
            None,
            false,
        );
        res.timing.gpu = Some(valid_gpu());
        res.memory.vram_peak_bytes = Some(48_000_000);
        res.memory.h2d_bytes = Some(8_000_000);
        res.memory.d2h_bytes = Some(DST_BYTES);
        res.leaked_bytes = 0;
        res.fidelity.passed = true;
        res.fidelity.de00_p95 = Some(0.0);
        mutate(&mut res);
        db.ingest_result(&res).unwrap();

        let rep = generate_report(&ReportOptions {
            db_path: Some(db_path),
            check_hypotheses: true,
            ..Default::default()
        })
        .unwrap();
        let h6 = rep.hypotheses.iter().find(|h| h.id == "H6").unwrap();
        (h6.verdict, h6.sample_count, h6.detail.clone())
    };

    // 0. Empty DB => INSUFFICIENT_DATA.
    {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("empty.sqlite");
        let _db = TelemetryDb::open(&db_path).unwrap();
        let rep = generate_report(&ReportOptions {
            db_path: Some(db_path),
            check_hypotheses: true,
            ..Default::default()
        })
        .unwrap();
        let h6 = rep.hypotheses.iter().find(|h| h.id == "H6").unwrap();
        assert_eq!(h6.verdict, GateVerdict::InsufficientData);
        assert_eq!(h6.sample_count, 0);
    }

    // 1. Valid row (including optional unified_shared > 0) => PASS.
    let (v, n, d) = eval_case(&|_| {});
    assert_eq!(v, GateVerdict::Pass, "{d}");
    assert_eq!(n, 1);
    let (v, _, d) = eval_case(&|r| {
        r.timing.gpu.as_mut().unwrap().t_e2e_unified_shared_ns = Some(1_500_000);
    });
    assert_eq!(v, GateVerdict::Pass, "{d}");

    // 2. Silent intermediate readback (`d2h_bytes > dst_bytes`) => FAIL.
    let (v, _, d) = eval_case(&|r| r.memory.d2h_bytes = Some(DST_BYTES + 1));
    assert_eq!(v, GateVerdict::Fail, "{d}");
    assert!(d.contains("silent readback"), "unexpected detail: {d}");

    // 3. Missing / zero VRAM / H2D / D2H => FAIL.
    for (label, f) in [
        (
            "d2h=None",
            &(|r: &mut ResultsSpec| r.memory.d2h_bytes = None) as &dyn Fn(&mut ResultsSpec),
        ),
        ("d2h=0", &|r| r.memory.d2h_bytes = Some(0)),
        ("h2d=None", &|r| r.memory.h2d_bytes = None),
        ("h2d=0", &|r| r.memory.h2d_bytes = Some(0)),
        ("vram=None", &|r| r.memory.vram_peak_bytes = None),
        ("vram=0", &|r| r.memory.vram_peak_bytes = Some(0)),
    ] {
        let (v, _, d) = eval_case(f);
        assert_eq!(v, GateVerdict::Fail, "{label} should FAIL H6, got: {d}");
    }

    // 4. Zero / missing 3-number or chain_k timing => FAIL.
    for (label, f) in [
        (
            "gpu=None",
            &(|r: &mut ResultsSpec| r.timing.gpu = None) as &dyn Fn(&mut ResultsSpec),
        ),
        ("cold=0", &|r| {
            r.timing.gpu.as_mut().unwrap().t_cold_init_ns = 0
        }),
        ("kernel=0", &|r| {
            r.timing.gpu.as_mut().unwrap().t_kernel_pipelined_ns = 0
        }),
        ("pageable=0", &|r| {
            r.timing.gpu.as_mut().unwrap().t_e2e_host_pageable_ns = 0
        }),
        ("pinned=0", &|r| {
            r.timing.gpu.as_mut().unwrap().t_e2e_host_pinned_ns = 0
        }),
        ("unified=0", &|r| {
            r.timing.gpu.as_mut().unwrap().t_e2e_unified_shared_ns = Some(0);
        }),
        ("chain_k=None", &|r| {
            r.timing.gpu.as_mut().unwrap().t_chain_k_ns = None
        }),
        ("chain_k=0", &|r| {
            r.timing.gpu.as_mut().unwrap().t_chain_k_ns = Some(0)
        }),
    ] {
        let (v, _, d) = eval_case(f);
        assert_eq!(v, GateVerdict::Fail, "{label} should FAIL H6, got: {d}");
    }

    // 5. Leak, fidelity failure, budget violation, or crash must FAIL H6 even when
    //    `valid_for_ranking = false` (never hidden by SQL filters).
    for (label, f) in [
        (
            "leaked_bytes",
            &(|r: &mut ResultsSpec| {
                r.leaked_bytes = 256;
                r.valid_for_ranking = false;
            }) as &dyn Fn(&mut ResultsSpec),
        ),
        ("fidelity_failed", &|r| {
            r.fidelity.passed = false;
            r.valid_for_ranking = false;
        }),
        ("budget_failed", &|r| {
            r.budget_honored = false;
            r.valid_for_ranking = false;
        }),
        ("crash_or_ub", &|r| {
            r.crash_or_ub = true;
            r.valid_for_ranking = false;
        }),
    ] {
        let (v, _, d) = eval_case(f);
        assert_eq!(v, GateVerdict::Fail, "{label} should FAIL H6, got: {d}");
    }

    // 6. A `libimg-safe` trial routed through `backends = ["gpu"]` (`runtime_tuning.backend = "gpu"`)
    //    whose `timing.gpu` is missing must also FAIL H6 rather than being skipped.
    {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("routed.sqlite");
        let mut db = TelemetryDb::open(&db_path).unwrap();
        let run = RunMetadata {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            run_id: "run-h6-routed-missing".to_string(),
            started_at_utc: "2026-12-24T18:02:00Z".to_string(),
            finished_at_utc: Some("2026-12-24T18:03:00Z".to_string()),
            git_sha: "e78f7a4".to_string(),
            suite_id: "ci_fast_libimg_wgpu_v1".to_string(),
            corpus_slice: CorpusSlice::CiFast,
            notes: None,
        };
        db.ingest_run(&run).unwrap();
        let mut routed_bin = sample_binary(
            "libimg-safe",
            "libimg",
            UnsafeTier::ForbidUnsafe,
            FairnessTier::PureSafe,
            false,
        );
        routed_bin
            .runtime_tuning
            .insert("backend".to_string(), serde_json::json!("gpu"));
        let tr = TrialSpec::build(
            "tr_h6_routed",
            routed_bin,
            sample_input("syn_h6_rgb", CorpusSlice::CiFast, None),
            sample_test(
                "t2.ci_fast_libimg_wgpu_opchain_h6",
                BenchTier::Pipeline,
                ComparisonMode::TaskEquivalent,
            ),
            sample_host("host_h6"),
            sample_exec(),
        )
        .unwrap();
        db.ingest_trial(&tr).unwrap();
        let res = sample_result(
            &run.run_id,
            &tr,
            2_100_000,
            952.0,
            true,
            false,
            None,
            None,
            false,
        );
        db.ingest_result(&res).unwrap();
        let report = generate_report(&ReportOptions {
            db_path: Some(db_path),
            check_hypotheses: true,
            ..Default::default()
        })
        .unwrap();
        let h6 = report.hypotheses.iter().find(|h| h.id == "H6").unwrap();
        assert_eq!(h6.verdict, GateVerdict::Fail, "{}", h6.detail);
        assert!(h6.detail.contains("missing timing.gpu"), "{}", h6.detail);
    }
}

#[test]
fn suite_backends_validation_rejects_unknown_and_duplicate_entries() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let write_suite = |name: &str, backends: &str| -> PathBuf {
        let p = tmp.path().join(name);
        fs::write(
            &p,
            format!(
                r#"schema_version = "libimg.bench.suite.v1"
suite_id = "backends_val_v1"
[inputs]
manifest = "{manifest}"
corpus_slice = "ci_fast"
assets = ["syn_s0_checker_png"]
[test]
test_id = "t_backends"
tier = "pipeline"
comparison_mode = "task_equivalent"
[[test.operation.nodes]]
id = "n0"
op = "decode"
[[test.operation.nodes]]
id = "n1"
op = "opchain"
[matrix]
binaries = ["libimg-safe"]
backends = [{backends}]
"#,
                manifest = root.join("configs/bench/corpus.lock.toml").display()
            ),
        )
        .unwrap();
        p
    };

    let bad = write_suite("bad.toml", "\"cuda\"");
    assert!(SuiteFile::from_toml_str(&fs::read_to_string(bad).unwrap()).is_err());
    let dup = write_suite("dup.toml", "\"gpu\", \"wgpu\"");
    assert!(SuiteFile::from_toml_str(&fs::read_to_string(dup).unwrap()).is_err());
    let ok = write_suite("ok.toml", "\"cpu\", \"gpu\"");
    assert!(SuiteFile::from_toml_str(&fs::read_to_string(ok).unwrap()).is_ok());
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_doctor_suite_and_multi_backend_routing_pass_h6_end_to_end() {
    use libimg_bench::runner::{RunOptions, execute_run};

    let root = repo_root();
    let tmp = TempDir::new().unwrap();

    // 1. Doctor discovers active wgpu adapter (Vulkan hardware or Lavapipe software ICD).
    let doc_out = run_doctor(&DoctorOptions {
        hosts: vec!["local".to_string()],
        bundle_prefix: PathBuf::from("/opt/nonexistent-libimg-bundle-test"),
        calibration: CalibrationMode::Quick,
        baseline_paths: vec![root.join("configs/bench/baselines")],
    })
    .unwrap();
    assert_eq!(doc_out.hosts.len(), 1);
    let active_gpu = doc_out.hosts[0]
        .host_env
        .gpu
        .as_ref()
        .expect("doctor should record active wgpu adapter");
    assert!(!active_gpu.adapter.is_empty());
    assert!(
        matches!(
            active_gpu.backend.as_str(),
            "vulkan" | "metal" | "dx12" | "browser_webgpu" | "gles"
        ),
        "unexpected gpu backend: {}",
        active_gpu.backend
    );
    assert!(!active_gpu.driver_version.is_empty());

    // 2. Canonical `ci_fast_libimg_wgpu.toml` via CLI exercises the real isolated
    //    `exec-mem-trial` child + timing + pmu_energy + Class2 oracle across RGB8 (256x256),
    //    straight-alpha RGBA8 (512x512), and non-16-aligned 1080p (1920x1080), turning H6 PASS.
    let cache_dir = tmp.path().join("corpus");
    let work_dir = tmp.path().join("work");
    let db_path = tmp.path().join("wgpu_e2e.sqlite");
    let out_jsonl = tmp.path().join("wgpu.jsonl");
    let cli_out = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "run",
            "--trials",
            root.join("configs/bench/suites/ci_fast_libimg_wgpu.toml")
                .to_str()
                .unwrap(),
            "--baselines",
            root.join("configs/bench/baselines").to_str().unwrap(),
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "--work-dir",
            work_dir.to_str().unwrap(),
            "--remote-work-dir",
            tmp.path().join("remote").to_str().unwrap(),
            "--hosts",
            "local",
            "--passes",
            "timing,memory,pmu_energy,oracle",
            "--out",
            out_jsonl.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
            "--seed",
            "42",
        ])
        .output()
        .unwrap();
    assert!(
        cli_out.status.success(),
        "libimg-bench run ci_fast_libimg_wgpu failed: stdout={} stderr={}",
        String::from_utf8_lossy(&cli_out.stdout),
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let results: Vec<ResultsSpec> = {
        let db = TelemetryDb::open_read_only(&db_path).unwrap();
        let mut stmt = db
            .connection()
            .prepare("SELECT raw_json FROM results")
            .unwrap();
        stmt.query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .map(|s| serde_json::from_str(&s.unwrap()).unwrap())
            .collect()
    };
    assert_eq!(results.len(), 6);

    let gpu_results: Vec<_> = results
        .iter()
        .filter(|r| r.trial_id.contains("__libimg-wgpu__"))
        .collect();
    assert_eq!(gpu_results.len(), 3);
    for r in &gpu_results {
        let g = r.timing.gpu.as_ref().expect("timing.gpu must be populated");
        assert!(g.t_cold_init_ns > 0);
        assert!(g.t_kernel_pipelined_ns > 0);
        assert!(g.t_e2e_host_pageable_ns > 0);
        assert!(g.t_e2e_host_pinned_ns > 0);
        assert!(g.t_chain_k_ns.is_some_and(|v| v > 0));
        assert!(r.memory.vram_peak_bytes.is_some_and(|v| v > 0));
        assert!(r.memory.h2d_bytes.is_some_and(|v| v > 0));
        let expected_dst: u64 = if r.trial_id.contains("syn_s0_checker_png") {
            256 * 256 * 3
        } else if r.trial_id.contains("syn_s1_uialpha_png") {
            512 * 512 * 4
        } else if r.trial_id.contains("syn_s2_noise_png") {
            1920 * 1080 * 3
        } else {
            panic!("unexpected trial_id: {}", r.trial_id);
        };
        assert_eq!(
            r.memory.d2h_bytes,
            Some(expected_dst),
            "zero silent readback violated for {}",
            r.trial_id
        );
        assert_eq!(r.leaked_bytes, 0);
        assert!(r.budget_honored);
        assert!(!r.crash_or_ub);
        assert!(
            r.fidelity.passed,
            "Class2 fidelity failed for {}: {:?}",
            r.trial_id, r.fidelity
        );
        assert!(
            r.fidelity.max_abs_err.is_some_and(|e| e <= (1.01 / 255.0)),
            "expected max_abs_err <= 1 LSB (1/255), got {:?}",
            r.fidelity.max_abs_err
        );
        assert!(
            r.fidelity.rmse.is_some_and(|e| e <= 0.002),
            "expected rmse <= 0.002, got {:?}",
            r.fidelity.rmse
        );
        assert!(r.valid_for_ranking);
    }

    let rep = generate_report(&ReportOptions {
        db_path: Some(db_path),
        check_hypotheses: true,
        ..Default::default()
    })
    .unwrap();
    let h6 = rep.hypotheses.iter().find(|h| h.id == "H6").unwrap();
    assert_eq!(h6.verdict, GateVerdict::Pass, "{}", h6.detail);
    assert_eq!(h6.sample_count, 3);

    // 3. `backends = ["cpu", "gpu"]` runs both CPU and wgpu trials from `libimg-safe`.
    let dual_suite = tmp.path().join("dual_cpu_gpu.toml");
    fs::write(
        &dual_suite,
        format!(
            r#"schema_version = "libimg.bench.suite.v1"
suite_id = "dual_cpu_gpu_v1"
[inputs]
manifest = "{manifest}"
corpus_slice = "ci_fast"
assets = ["syn_s0_checker_png"]
[test]
test_id = "t2.dual_cpu_gpu_opchain"
tier = "pipeline"
comparison_mode = "task_equivalent"
protocol = {{ passes = ["timing", "memory", "oracle"], warmup_iters = 1, timed_runs = 2, min_sample_ms = 5, interleave_with_baseline = true }}
oracle = {{ class = "Class2", reference_id = "libimg-bench-ref", metrics = ["max_abs_err", "rmse"], thresholds = {{ max_lsb = 1.01, max_rmse = 0.002 }} }}
[[test.operation.nodes]]
id = "n0"
op = "decode"
[[test.operation.nodes]]
id = "n1"
op = "opchain"
[[test.operation.nodes]]
id = "n2"
op = "sink_memory"
[matrix]
binaries = ["libimg-safe", "libimg-bench-ref"]
inner_threads_n = [1]
backends = ["cpu", "gpu"]
require_matching_fairness_tier = false
"#,
            manifest = root.join("configs/bench/corpus.lock.toml").display()
        ),
    )
    .unwrap();
    let dual_db = tmp.path().join("dual.sqlite");
    let dual = execute_run(&RunOptions {
        trials_path: dual_suite,
        baselines_paths: vec![root.join("configs/bench/baselines")],
        cache_dir,
        work_dir,
        remote_work_dir: tmp.path().join("remote_dual"),
        hosts: vec!["local".to_string()],
        passes: vec!["timing".to_string(), "oracle".to_string()],
        out_path: Some(tmp.path().join("dual.jsonl")),
        db_path: Some(dual_db.clone()),
        seed: Some(7),
        tier_filter: None,
        filter_glob: None,
        allow_missing_binaries: false,
    })
    .unwrap();
    assert_eq!(dual.trials_executed, 3);
    let cpu_r = dual
        .results
        .iter()
        .find(|r| r.trial_id.contains("__libimg-safe_cpu__"))
        .expect("CPU trial missing");
    assert!(cpu_r.timing.gpu.is_none());
    assert!(cpu_r.fidelity.passed);
    let gpu_r = dual
        .results
        .iter()
        .find(|r| r.trial_id.contains("__libimg-safe_gpu__"))
        .expect("GPU trial missing");
    assert!(gpu_r.timing.gpu.is_some());
    assert_eq!(gpu_r.memory.d2h_bytes, Some(256 * 256 * 3));
    assert!(gpu_r.fidelity.passed);

    let dual_rep = generate_report(&ReportOptions {
        db_path: Some(dual_db),
        check_hypotheses: true,
        ..Default::default()
    })
    .unwrap();
    let dual_h6 = dual_rep.hypotheses.iter().find(|h| h.id == "H6").unwrap();
    assert_eq!(dual_h6.verdict, GateVerdict::Pass, "{}", dual_h6.detail);
    assert_eq!(dual_h6.sample_count, 1);
}

#[cfg(not(feature = "wgpu"))]
#[test]
fn wgpu_suite_skips_cleanly_when_wgpu_feature_disabled() {
    use libimg_bench::runner::{RunOptions, execute_run};

    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let mk = |allow_missing: bool| RunOptions {
        trials_path: root.join("configs/bench/suites/ci_fast_libimg_wgpu.toml"),
        baselines_paths: vec![root.join("configs/bench/baselines")],
        cache_dir: tmp.path().join("corpus"),
        work_dir: tmp.path().join("work"),
        remote_work_dir: tmp.path().join("remote"),
        hosts: vec!["local".to_string()],
        passes: vec!["timing".to_string()],
        out_path: Some(tmp.path().join("no_wgpu.jsonl")),
        db_path: None,
        seed: Some(1),
        tier_filter: None,
        filter_glob: Some("*syn_s0_checker_png*".to_string()),
        allow_missing_binaries: allow_missing,
    };
    assert!(execute_run(&mk(false)).is_err());
    let summary = execute_run(&mk(true)).unwrap();
    assert!(summary.skipped_binaries.iter().any(|b| b == "libimg-wgpu"));
}
