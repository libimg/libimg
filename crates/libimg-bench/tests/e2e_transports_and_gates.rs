#![forbid(unsafe_code)]

mod common;
#[path = "common/fixtures.rs"]
mod fixtures;

use common::repo_root;
use fixtures::{sample_binary, sample_exec, sample_host, sample_input, sample_result, sample_test};
use libimg_bench::ingest::ingest_paths;
use libimg_bench::procure::{CorpusManifest, SliceFilter};
use libimg_bench::report::{GateVerdict, ReportFormat, ReportOptions, ReportView, generate_report};
use libimg_bench_schema::{
    AdversarialBombClass, BaselineManifest, BenchTier, ComparisonMode, CorpusSlice, FairnessTier,
    ResultsSpec, RunMetadata, SCHEMA_VERSION_V1, TelemetryDb, TransportProfile, TransportSpec,
    TrialSpec, UnsafeTier,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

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
    let expected_dng = if cfg!(feature = "simd") { 4 } else { 3 };
    assert!(s_dng >= expected_dng);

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

    assert_eq!(report.leaderboard.len(), 15 + expected_dng);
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
