#![forbid(unsafe_code)]

mod common;
#[path = "common/fixtures.rs"]
mod fixtures;

use common::repo_root;
use fixtures::{sample_binary, sample_exec, sample_host, sample_input, sample_result, sample_test};
use libimg_bench::dashboard::{
    DASHBOARD_SCHEMA_VERSION, DashboardExportOptions, DashboardPayload, DashboardServer,
    export_dashboard_bundle,
};
use libimg_bench::ingest::{has_wal_or_shm_sidecars, ingest_paths};
use libimg_bench::report::{
    GateVerdict, ReportFormat, ReportOptions, ReportView, generate_report, render_report,
};
use libimg_bench_schema::{
    AdversarialBombClass, BenchTier, ComparisonMode, CorpusSlice, FairnessTier, RunMetadata,
    SCHEMA_VERSION_V1, TelemetryDb, TransportProfile, TrialSpec, UnsafeTier,
};
use std::fs;
use std::process::Command;
use tempfile::TempDir;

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

    for asset in [
        "index.html",
        "styles.css",
        "app.js",
        "sota-meta.json",
        "trials.json",
        "data.json",
    ] {
        assert!(
            out_dir.join(asset).is_file(),
            "missing exported bundle file {asset}"
        );
    }

    let raw_json = fs::read_to_string(out_dir.join("data.json")).unwrap();
    let payload: DashboardPayload = serde_json::from_str(&raw_json).unwrap();
    let meta_raw = fs::read_to_string(out_dir.join("sota-meta.json")).unwrap();
    let meta_val: serde_json::Value = serde_json::from_str(&meta_raw).unwrap();
    assert_eq!(meta_val["schema_version"], DASHBOARD_SCHEMA_VERSION);
    assert_eq!(meta_val["bundle_kind"], "sota_meta");
    assert_eq!(meta_val["trials_url"], "./trials.json");
    for omitted in [
        "trials",
        "leaderboard",
        "regression_series",
        "pareto_slices",
        "stratum_rates",
    ] {
        assert!(
            meta_val.get(omitted).is_none(),
            "sota-meta.json must omit heavy array {omitted}"
        );
    }
    // `sota-meta.json` inlines only the latest SOTA run and emits older
    // historical runs (starting with M20's 487-row run) as flat lazy-loaded
    // `sota-run-<slug>.json` bundles indexed in `sota_run_index`. Keep total
    // size strictly <10% of `data.json` and non-`sota_results` metadata
    // overhead strictly <5% so heavy trial arrays cannot creep back.
    assert!(
        meta_raw.len() < raw_json.len() / 10,
        "sota-meta.json ({}) should be <10% of data.json ({})",
        meta_raw.len(),
        raw_json.len()
    );
    let sota_bytes = serde_json::to_string(&meta_val["sota_results"])
        .unwrap()
        .len();
    let meta_overhead = meta_raw.len().saturating_sub(sota_bytes);
    assert!(
        meta_overhead < raw_json.len() / 20,
        "sota-meta.json non-sota_results overhead ({meta_overhead}) should be <5% of data.json ({})",
        raw_json.len()
    );
    let sota_index = meta_val["sota_run_index"].as_array().unwrap();
    assert!(!sota_index.is_empty());
    let inline_rows = meta_val["sota_results"].as_array().unwrap();
    let mut inline_runs = 0usize;
    let mut reconstructed_ids = Vec::with_capacity(payload.sota_results.len());
    let mut lazy_sota_files = Vec::new();
    for entry in sota_index {
        let rid = entry["run_id"].as_str().unwrap();
        let count = entry["row_count"].as_u64().unwrap() as usize;
        let is_inline = entry["inline"].as_bool().unwrap();
        let cat_sum: usize = entry["categories"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_u64().unwrap() as usize)
            .sum();
        assert_eq!(cat_sum, count, "category sum mismatch for {rid}");
        if is_inline {
            inline_runs += 1;
            assert_eq!(Some(rid), payload.overview.latest_sota_run_id.as_deref());
            assert!(entry.get("url").is_none());
            assert_eq!(inline_rows.len(), count);
            for r in inline_rows {
                assert_eq!(r["run_id"].as_str(), Some(rid));
                reconstructed_ids.push(r["sota_id"].as_i64().unwrap());
            }
        } else {
            let url = entry["url"].as_str().unwrap();
            let fname = url.strip_prefix("./").unwrap();
            assert!(fname.starts_with("sota-run-") && fname.ends_with(".json"));
            let run_raw = fs::read_to_string(out_dir.join(fname)).unwrap();
            let run_val: serde_json::Value = serde_json::from_str(&run_raw).unwrap();
            assert_eq!(run_val["schema_version"], DASHBOARD_SCHEMA_VERSION);
            assert_eq!(run_val["bundle_kind"], "sota_run");
            assert_eq!(run_val["run_id"].as_str(), Some(rid));
            let rows = run_val["sota_results"].as_array().unwrap();
            assert_eq!(rows.len(), count);
            for r in rows {
                assert_eq!(r["run_id"].as_str(), Some(rid));
                reconstructed_ids.push(r["sota_id"].as_i64().unwrap());
            }
            lazy_sota_files.push((fname.to_string(), run_raw.len()));
        }
    }
    assert_eq!(inline_runs, 1);
    assert!(!lazy_sota_files.is_empty());
    let expected_ids: Vec<i64> = payload.sota_results.iter().map(|r| r.sota_id).collect();
    assert_eq!(reconstructed_ids, expected_ids);
    assert_eq!(
        meta_val["safety_rows"].as_array().unwrap().len(),
        payload.safety_rows.len()
    );
    let run_counts_sum: u64 = meta_val["run_trial_counts"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_u64().unwrap())
        .sum();
    assert_eq!(run_counts_sum, payload.trials.len() as u64);
    assert_eq!(meta_val["host_envs"].as_array().unwrap().len(), 1);
    assert!(!meta_val["trend_series"].as_array().unwrap().is_empty());
    if let Some(best_range_tid) = meta_val["top_performers"]["best_range"]["test_id"].as_str() {
        assert!(
            !best_range_tid.contains("range_coalesce"),
            "top_performers.best_range must exclude non-pixel range_coalesce probe"
        );
    }

    let trials_raw = fs::read_to_string(out_dir.join("trials.json")).unwrap();
    let trials_val: serde_json::Value = serde_json::from_str(&trials_raw).unwrap();
    assert_eq!(trials_val["bundle_kind"], "trials");
    assert_eq!(
        trials_val["trials"].as_array().unwrap().len(),
        payload.trials.len()
    );
    assert_eq!(
        trials_val["binaries"].as_array().unwrap().len(),
        payload.binaries.len()
    );
    for omitted in [
        "leaderboard",
        "regression_series",
        "pareto_slices",
        "stratum_rates",
    ] {
        assert!(
            trials_val.get(omitted).is_none(),
            "trials.json must omit duplicate array {omitted}"
        );
    }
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
    // `findPriorSotaRun` must scan strictly backward from `activeIdx - 1` so selecting an
    // older run (e.g. M22 after M23 is ingested) never picks a newer run as a "prior run".
    let fp_start = js_body
        .find("function findPriorSotaRun(")
        .expect("findPriorSotaRun missing");
    let fp_end = js_body[fp_start..]
        .find("\nfunction ")
        .map(|o| fp_start + o)
        .expect("findPriorSotaRun terminator missing");
    let fp_src = &js_body[fp_start..fp_end];
    assert!(
        fp_src.contains("const activeIdx = entries.findIndex(([rid]) => rid === activeRunId);")
            && fp_src
                .contains("const startIdx = activeIdx >= 0 ? activeIdx - 1 : entries.length - 1;")
            && fp_src.contains("for (let i = startIdx; i >= 0; i--)"),
        "findPriorSotaRun must scan backward from activeIdx - 1:\n{fp_src}"
    );
    if let Ok(out) = std::process::Command::new("node")
        .arg("-e")
        .arg(format!(
            r#"{fp_src}
const assert = require("node:assert/strict");
const m = new Map([
  ["m20", [{{ git_sha: "aaaa00001111", category: "raw" }}]],
  ["m21", [{{ git_sha: "365acf2534a2", category: "raw" }}]],
  ["m22", [{{ git_sha: "cb2b72597142", category: "codec" }}]],
  ["m23", [{{ git_sha: "deadbeef9999", category: "raw" }}]],
]);
const hasRaw = (rs) => rs.some((r) => r.category === "raw");
assert.equal(findPriorSotaRun({{ sotaByRunId: m }}, "m22", hasRaw)?.runId, "m21");
assert.equal(findPriorSotaRun({{ sotaByRunId: m }}, "m21", hasRaw)?.runId, "m20");
assert.equal(findPriorSotaRun({{ sotaByRunId: m }}, "m20", hasRaw), null);
assert.equal(findPriorSotaRun({{ sotaByRunId: m }}, "m23", hasRaw)?.runId, "m21");
assert.equal(findPriorSotaRun({{ sotaByRunId: m }}, null, hasRaw)?.runId, "m23");
"#
        ))
        .output()
    {
        assert!(
            out.status.success(),
            "findPriorSotaRun node check failed: {}",
            String::from_utf8_lossy(&out.stderr)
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
    // `ureq` defaults `read_to_string` to a 10 MiB cap; bound against the exported
    // `data.json` size so the test scales with the append-only telemetry database.
    let data_limit = u64::try_from(raw_json.len()).unwrap().saturating_add(1);
    let served_json = r_data
        .body_mut()
        .with_config()
        .limit(data_limit)
        .read_to_string()
        .unwrap();
    let served_payload: DashboardPayload = serde_json::from_str(&served_json).unwrap();
    assert_eq!(served_payload.trials.len(), payload.trials.len());

    let mut r_meta = agent.get(&format!("{base}sota-meta.json")).call().unwrap();
    assert_eq!(r_meta.status().as_u16(), 200);
    assert_eq!(
        r_meta
            .headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let served_meta = r_meta.body_mut().read_to_string().unwrap();
    assert_eq!(served_meta.len(), meta_raw.len());

    for (fname, expected_len) in &lazy_sota_files {
        let mut r_sr = agent.get(&format!("{base}{fname}")).call().unwrap();
        assert_eq!(r_sr.status().as_u16(), 200, "GET {fname}");
        assert_eq!(
            r_sr.headers()
                .get("Content-Type")
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
        let body = r_sr.body_mut().read_to_string().unwrap();
        assert_eq!(body.len(), *expected_len, "len mismatch for {fname}");
    }
    for bad in [
        "sota-run-missing.json",
        "sota-run-.json",
        "sota-run-a.b.json",
        "sota-run-foo/bar.json",
        "sota-run-..%2Fdata.json",
    ] {
        let r_bad = agent.get(&format!("{base}{bad}")).call().unwrap();
        assert_eq!(r_bad.status().as_u16(), 404, "expected 404 for {bad}");
    }

    let mut r_trials = agent.get(&format!("{base}trials.json")).call().unwrap();
    assert_eq!(r_trials.status().as_u16(), 200);
    assert_eq!(
        r_trials
            .headers()
            .get("Content-Type")
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let trials_limit = u64::try_from(trials_raw.len()).unwrap().saturating_add(1);
    let served_trials = r_trials
        .body_mut()
        .with_config()
        .limit(trials_limit)
        .read_to_string()
        .unwrap();
    assert_eq!(served_trials.len(), trials_raw.len());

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
    assert!(out_dir.join("sota-meta.json").is_file());
    assert!(out_dir.join("trials.json").is_file());
    assert!(out_dir.join("data.json").is_file());
    assert!(out_dir.join("index.html").is_file());
}

#[test]
fn cli_sota_smoke_ingests_idempotently_and_exports_dashboard() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("sota_smoke.sqlite");
    let jsonl_path = tmp.path().join("sota_smoke.jsonl");
    let out_dir = tmp.path().join("dash");

    let status = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "sota",
            "--config",
            root.join("configs/bench/suites/m20_sota.toml")
                .to_str()
                .unwrap(),
            "--cache-dir",
            tmp.path().to_str().unwrap(),
            "--categories",
            "burst_hdr",
            "--run-id",
            "run-sota-smoke-1",
            "--git-sha",
            "0123456789ab",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--skip-real-assets",
            "--out",
            jsonl_path.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
        ])
        .current_dir(&root)
        .status()
        .unwrap();
    assert!(status.success(), "libimg-bench sota burst_hdr smoke failed");
    assert!(jsonl_path.is_file());
    assert!(db_path.is_file());

    // Re-ingesting the same JSONL must be idempotent (no duplicate sota_results rows).
    let summary_first = export_dashboard_bundle(&DashboardExportOptions {
        db_path: db_path.clone(),
        out_dir: out_dir.clone(),
    })
    .unwrap();
    assert!(summary_first.sota_row_count >= 5);

    let reingest = Command::new(env!("CARGO_BIN_EXE_libimg-bench"))
        .args([
            "ingest",
            "--db",
            db_path.to_str().unwrap(),
            "--in",
            jsonl_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(reingest.success(), "idempotent sota re-ingest failed");

    let payload = libimg_bench::dashboard::build_dashboard_payload(&db_path).unwrap();
    assert_eq!(payload.sota_results.len(), summary_first.sota_row_count);
    assert_eq!(
        payload.overview.sota_row_count,
        summary_first.sota_row_count
    );
    assert_eq!(payload.overview.sota_category_count, 1);
    assert_eq!(
        payload.overview.latest_sota_run_id.as_deref(),
        Some("run-sota-smoke-1")
    );
    assert_eq!(
        payload.sota_facets.categories,
        vec!["burst_hdr".to_string()]
    );
    // On GPU-less hosts or `--no-default-features` (no wgpu probe), non-Apple-Silicon
    // leaves `memory_architecture` as `None` while still recording `unified_memory`
    // and `is_apple_gpu`.
    assert!(payload.sota_results.iter().all(|r| {
        r.memory_architecture
            .as_deref()
            .is_none_or(|a| matches!(a, "unified" | "discrete" | "software"))
            && r.unified_memory.is_some()
            && r.is_apple_gpu.is_some()
            && r.psnr_db.is_some_and(f64::is_finite)
            && r.median_ns.is_some_and(|ns| ns > 0)
    }));

    let html = fs::read_to_string(out_dir.join("index.html")).unwrap();
    for route in ["#/leaderboard", "#/color", "#/wasm"] {
        assert!(html.contains(route), "missing nav route {route}");
    }
    let app_js = fs::read_to_string(out_dir.join("app.js")).unwrap();
    assert!(
        app_js.contains("`libimg JXL Multi-MP (SIMD ${thr}T)`"),
        "missing distinct JXL Multi-MP Win/Loss libLabel in app.js"
    );
}
