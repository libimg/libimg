use libimg_bench::doctor::{CalibrationMode, DoctorOptions, run_doctor};
use libimg_bench::ingest::{has_wal_or_shm_sidecars, ingest_paths};
use libimg_bench::procure::{
    CorpusManifest, SliceFilter, procure_baselines, procure_corpus, sync_corpus,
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
    assert_eq!(parsed.assets.len(), 25);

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
    assert_eq!(rep_ci.total_selected, 13);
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
        inp_s2,
        tst_t2,
        host_b,
        sample_exec(),
    )
    .unwrap();
    let tr_wasm = TrialSpec::build(
        "tr_wasm",
        bin_wasm,
        inp_bomb.clone(),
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

    let suite = repo_root().join("configs/bench/suites/ci_fast_smoke.toml");
    let out3 = Command::new(bin)
        .args(["run", "--trials", suite.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out3.status.success());
    assert!(String::from_utf8_lossy(&out3.stdout).contains("ci_fast_smoke_v1"));
}
