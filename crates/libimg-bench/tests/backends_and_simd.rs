#![forbid(unsafe_code)]

mod common;
#[path = "common/fixtures.rs"]
mod fixtures;

use common::repo_root;
use fixtures::{sample_binary, sample_exec, sample_host, sample_input, sample_result, sample_test};
#[cfg(feature = "wgpu")]
use libimg_bench::doctor::{CalibrationMode, DoctorOptions, run_doctor};
use libimg_bench::report::{GateVerdict, ReportOptions, generate_report};
use libimg_bench::runner::SuiteFile;
use libimg_bench_schema::{
    BenchTier, ComparisonMode, CorpusSlice, FairnessTier, ResultsSpec, RunMetadata,
    SCHEMA_VERSION_V1, TelemetryDb, TrialSpec, UnsafeTier,
};
use std::fs;
use std::path::PathBuf;
#[cfg(feature = "wgpu")]
use std::process::Command;
use tempfile::TempDir;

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
