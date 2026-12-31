#![forbid(unsafe_code)]

//! Integration tests closing the remaining `libimg-bench` CLI subcommand/flag
//! surface (`simulate`, `sync`, `doctor`, `procure`, `run`, `ingest`, `report`,
//! `dashboard --serve`, `sota`, `worker --exec-mem-trial`) plus behavioral
//! coverage of `adapters/masks.rs` and `adapters/streaming.rs`.

mod common;
#[path = "common/fixtures.rs"]
mod fixtures;

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use common::repo_root;
use fixtures::{sample_binary, sample_exec, sample_host, sample_input, sample_result, sample_test};
use libimg_bench::adapters::{
    AdapterKind, WorkloadRequest, execute_workload_once, supports_zero_preload_tstream,
};
use libimg_bench::worker::MemChildRequest;
use libimg_bench_schema::{
    BenchTier, ComparisonMode, CorpusSlice, DagNodeSpec, FairnessTier, MaskKind, MaskSpec,
    MaskTopology, TelemetryDb, TransportProfile, TrialSpec, UnsafeTier,
};
use serde_json::Value;
use tempfile::TempDir;

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn bench_bin() -> &'static str {
    env!("CARGO_BIN_EXE_libimg-bench")
}

fn encode_tiny_image(fmt: libimg::CodecFormat, w: u32, h: u32) -> Vec<u8> {
    let spec = libimg::ImageSpec::new(w, h, libimg::PixelFormat::RGBA8).unwrap();
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[(x * 29) as u8, (y * 41) as u8, 128, 255]);
        }
    }
    let img = libimg::DecodedImage::new(spec, libimg::DecodeCapabilities::default(), rgba).unwrap();
    let ctx = libimg::ImgContext::new(libimg::ResourceBudget::default()).unwrap();
    ctx.encode_bytes(&img, fmt).unwrap()
}

fn build_limbmask(tiles_x: u32, tiles_y: u32, tags: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 44 + tags.len()];
    buf[..8].copy_from_slice(b"LIMBMASK");
    buf[8..12].copy_from_slice(&1u32.to_le_bytes());
    buf[20..24].copy_from_slice(&tiles_x.to_le_bytes());
    buf[24..28].copy_from_slice(&tiles_y.to_le_bytes());
    buf[44..].copy_from_slice(tags);
    buf
}

#[test]
fn cli_simulate_doctor_procure_and_sync_flags() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let host_map = tmp.path().join("host_map.toml");
    let paired_bl = root.join("configs/bench/baselines/libimg_paired.toml");
    let manifest = root.join("configs/bench/corpus.lock.toml");

    // simulate: --list-targets, --target, --width, --height, --format, --out.
    let sim_list = Command::new(bench_bin())
        .args(["simulate", "--list-targets", "--format", "json"])
        .output()
        .unwrap();
    assert!(
        sim_list.status.success(),
        "{}",
        String::from_utf8_lossy(&sim_list.stderr)
    );
    let list_val: Value = serde_json::from_slice(&sim_list.stdout).unwrap();
    assert!(list_val.is_array() || list_val.is_object(), "{list_val}");
    assert!(String::from_utf8_lossy(&sim_list.stdout).contains("m2-max-38c"));

    let sim_out = tmp.path().join("sim.json");
    let sim_run = Command::new(bench_bin())
        .args([
            "simulate",
            "--target",
            "m2-max-38c",
            "--width",
            "512",
            "--height",
            "256",
            "--format",
            "json",
            "--out",
        ])
        .arg(&sim_out)
        .output()
        .unwrap();
    assert!(
        sim_run.status.success(),
        "{}",
        String::from_utf8_lossy(&sim_run.stderr)
    );
    let sim_text = fs::read_to_string(&sim_out).unwrap();
    let sim_val: Value = serde_json::from_str(&sim_text).unwrap();
    assert!(sim_val.is_object(), "{sim_text}");
    assert!(
        sim_text.contains("512") && sim_text.contains("256"),
        "{sim_text}"
    );

    // doctor: --hosts, --bundle, --quick, --calibrate, --baselines, --out.
    let bundle_dir = tmp.path().join("bundle");
    fs::create_dir_all(&bundle_dir).unwrap();
    fs::write(bundle_dir.join("marker.txt"), b"ok").unwrap();
    let doc_quick_out = tmp.path().join("doc_quick.json");
    let doc_q = Command::new(bench_bin())
        .env("LIBIMG_HOST_MAP", &host_map)
        .args([
            "doctor", "--hosts", "local", "--quick", "--format", "json", "--bundle",
        ])
        .arg(&bundle_dir)
        .arg("--baselines")
        .arg(&paired_bl)
        .arg("--out")
        .arg(&doc_quick_out)
        .output()
        .unwrap();
    assert!(
        doc_q.status.success(),
        "{}",
        String::from_utf8_lossy(&doc_q.stderr)
    );
    let dq_val: Value = serde_json::from_slice(&fs::read(&doc_quick_out).unwrap()).unwrap();
    assert_eq!(
        dq_val["hosts"].as_array().map(Vec::len),
        Some(1),
        "{dq_val}"
    );

    let doc_cal = Command::new(bench_bin())
        .env("LIBIMG_HOST_MAP", &host_map)
        .args([
            "doctor",
            "--hosts",
            "local",
            "--calibrate",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
    assert!(
        doc_cal.status.success(),
        "{}",
        String::from_utf8_lossy(&doc_cal.stderr)
    );
    let dc_val: Value = serde_json::from_slice(&doc_cal.stdout).unwrap();
    assert!(
        dc_val["hosts"][0]["host_env"]["stream_triad_gb_s"]
            .as_f64()
            .is_some_and(|v| v > 0.0),
        "expected calibrated stream_triad_gb_s: {dc_val}"
    );

    // procure: --asset, --emit-inputs, --baselines, --build, --work-dir, --out.
    let cache_dir = tmp.path().join("cache");
    let inputs_file = tmp.path().join("inputs.jsonl");
    let work_dir = tmp.path().join("work");
    let proc_out = tmp.path().join("procure.json");
    let proc_res = Command::new(bench_bin())
        .args(["procure", "--manifest"])
        .arg(&manifest)
        .args([
            "--slice",
            "ci_fast",
            "--asset",
            "syn_s0_checker_png",
            "--cache-dir",
        ])
        .arg(&cache_dir)
        .arg("--emit-inputs")
        .arg(&inputs_file)
        .arg("--baselines")
        .arg(&paired_bl)
        .args(["--build", "--work-dir"])
        .arg(&work_dir)
        .arg("--out")
        .arg(&proc_out)
        .output()
        .unwrap();
    assert!(
        proc_res.status.success(),
        "{}",
        String::from_utf8_lossy(&proc_res.stderr)
    );
    let pv: Value = serde_json::from_slice(&fs::read(&proc_out).unwrap()).unwrap();
    assert!(
        pv["corpus"].is_object() && pv["baselines"].is_object(),
        "{pv}"
    );
    let emitted = fs::read_to_string(&inputs_file).unwrap();
    assert!(emitted.contains("syn_s0_checker_png"), "{emitted}");

    // sync: --manifest, --slice, --cache-dir, --hosts, --remote-dir, --bundle, --dry-run.
    let remote_dir = tmp.path().join("remote");
    let sync_res = Command::new(bench_bin())
        .args(["sync", "--manifest"])
        .arg(&manifest)
        .args(["--slice", "ci_fast", "--cache-dir"])
        .arg(&cache_dir)
        .args(["--hosts", "local", "--remote-dir"])
        .arg(&remote_dir)
        .arg("--bundle")
        .arg(&bundle_dir)
        .arg("--dry-run")
        .output()
        .unwrap();
    assert!(
        sync_res.status.success(),
        "{}",
        String::from_utf8_lossy(&sync_res.stderr)
    );
    let sv: Value = serde_json::from_slice(&sync_res.stdout).unwrap();
    assert!(sv.is_object(), "{sv}");
    assert!(
        !remote_dir.join("marker.txt").exists(),
        "dry-run must not copy bundle"
    );
}

#[test]
fn cli_run_ingest_report_dashboard_sota_and_worker_flags() {
    let root = repo_root();
    let tmp = TempDir::new().unwrap();
    let host_map = tmp.path().join("host_map.toml");
    let suite = root.join("configs/bench/suites/ci_fast_smoke.toml");
    let baselines = root.join("configs/bench/baselines");
    let out_jsonl = tmp.path().join("run.jsonl");

    // run --tier (valid filter + invalid tier rejection).
    let bad_tier = Command::new(bench_bin())
        .args(["run", "--trials"])
        .arg(&suite)
        .args(["--tier", "nope"])
        .output()
        .unwrap();
    assert!(!bad_tier.status.success());
    assert!(String::from_utf8_lossy(&bad_tier.stderr).contains("unsupported --tier"));

    let run_ok = Command::new(bench_bin())
        .env("LIBIMG_HOST_MAP", &host_map)
        .args(["run", "--trials"])
        .arg(&suite)
        .arg("--baselines")
        .arg(&baselines)
        .arg("--cache-dir")
        .arg(tmp.path().join("corpus"))
        .arg("--work-dir")
        .arg(tmp.path().join("work"))
        .args([
            "--passes",
            "timing",
            "--tier",
            "micro_kernel",
            "--filter",
            "*syn_s0_checker_png*t1",
            "--allow-missing",
            "--out",
        ])
        .arg(&out_jsonl)
        .output()
        .unwrap();
    assert!(
        run_ok.status.success(),
        "{}",
        String::from_utf8_lossy(&run_ok.stderr)
    );
    assert!(out_jsonl.is_file());

    // ingest --run-id.
    let db_path = tmp.path().join("bench.sqlite");
    let ing = Command::new(bench_bin())
        .args(["ingest", "--in"])
        .arg(&out_jsonl)
        .arg("--db")
        .arg(&db_path)
        .args(["--run-id", "run-cli-surface-1"])
        .output()
        .unwrap();
    assert!(
        ing.status.success(),
        "{}",
        String::from_utf8_lossy(&ing.stderr)
    );
    let ing_val: Value = serde_json::from_slice(&ing.stdout).unwrap();
    assert!(ing_val.is_object(), "{ing_val}");

    // report: --in, --tier, --comparison-mode, --host-id, --baseline,
    // --require-all-gates, --strict-single-stratum, --out.
    let rep_out = tmp.path().join("report.json");
    let rep = Command::new(bench_bin())
        .args(["report", "--in"])
        .arg(&out_jsonl)
        .args([
            "--view",
            "leaderboard",
            "--format",
            "json",
            "--tier",
            "pipeline",
            "--comparison-mode",
            "bit_exact",
            "--host-id",
            "host-nonexistent",
            "--baseline",
            "image-rs",
            "--check-hypotheses",
            "--require-all-gates",
            "--strict-single-stratum",
            "--out",
        ])
        .arg(&rep_out)
        .output()
        .unwrap();
    // With --require-all-gates on an empty filtered slice, report writes JSON and exits 2 (gate fail).
    assert_eq!(
        rep.status.code(),
        Some(2),
        "unexpected report exit {:?}: {}",
        rep.status.code(),
        String::from_utf8_lossy(&rep.stderr)
    );
    let rep_val: Value = serde_json::from_slice(&fs::read(&rep_out).unwrap()).unwrap();
    assert!(rep_val.is_object(), "{rep_val}");

    // dashboard --serve --port 0 (ephemeral local server verified via ureq).
    let dash_dir = tmp.path().join("dash");
    let mut child = Command::new(bench_bin())
        .args(["dashboard", "--db"])
        .arg(&db_path)
        .arg("--out")
        .arg(&dash_dir)
        .args(["--serve", "--port", "0"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let _guard = ChildGuard(child);
    let mut serve_url = None;
    for line in BufReader::new(stdout).lines() {
        let line = line.unwrap();
        if let Some(url) = line.strip_prefix("Serving libimg benchmark dashboard at ") {
            serve_url = Some(url.trim().to_owned());
            break;
        }
    }
    let url = serve_url.expect("dashboard --serve printed listening URL");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .into();
    let mut resp = agent.get(&url).call().unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    let body = resp.body_mut().read_to_string().unwrap();
    assert!(
        body.contains("<!doctype html>") || body.contains("<html"),
        "{body}"
    );
    drop(_guard);

    // sota: --host-env-json, --djxl, --cjxl, --export-charts-dir, --mt-threads,
    // --allow-missing, --gpu-backend, --caps-out, --notes.
    let host = sample_host("host-cli-surface");
    let host_json = tmp.path().join("host_env.json");
    fs::write(&host_json, serde_json::to_vec(&host).unwrap()).unwrap();
    let charts_dir = tmp.path().join("charts");
    let caps_out = tmp.path().join("caps.json");
    let sota_out = tmp.path().join("sota.jsonl");
    let sota_db = tmp.path().join("sota.sqlite");
    let sota = Command::new(bench_bin())
        .current_dir(&root)
        .args(["sota", "--config"])
        .arg(root.join("configs/bench/suites/m20_sota.toml"))
        .arg("--cache-dir")
        .arg(tmp.path().join("sota_cache"))
        .args([
            "--categories",
            "burst_hdr",
            "--run-id",
            "run-sota-flags",
            "--git-sha",
            "0123456789ab",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--mt-threads",
            "2",
            "--skip-real-assets",
            "--allow-missing",
            "--gpu-backend",
            "auto",
            "--notes",
            "cli surface smoke",
            "--host-env-json",
        ])
        .arg(&host_json)
        .arg("--djxl")
        .arg(tmp.path().join("missing-djxl"))
        .arg("--cjxl")
        .arg(tmp.path().join("missing-cjxl"))
        .arg("--export-charts-dir")
        .arg(&charts_dir)
        .arg("--caps-out")
        .arg(&caps_out)
        .arg("--out")
        .arg(&sota_out)
        .arg("--db")
        .arg(&sota_db)
        .output()
        .unwrap();
    assert!(
        sota.status.success(),
        "{}",
        String::from_utf8_lossy(&sota.stderr)
    );
    let sota_val: Value = serde_json::from_slice(&sota.stdout).unwrap();
    assert_eq!(sota_val["run_id"], "run-sota-flags", "{sota_val}");
    assert!(sota_out.is_file());
    let sdb = TelemetryDb::open(&sota_db).unwrap();
    assert!(sdb.table_row_count("sota_results").unwrap() >= 1);

    // worker --exec-mem-trial (hidden): valid MemChildRequest over stdin + malformed rejection.
    let png_bytes = encode_tiny_image(libimg::CodecFormat::Png, 8, 8);
    let png_path = tmp.path().join("tiny.png");
    fs::write(&png_path, &png_bytes).unwrap();
    let bin_spec = sample_binary(
        "libimg-bench-ref",
        "libimg-bench-ref",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let mut input = sample_input("tiny_png", CorpusSlice::CiFast, None);
    input.assets[0].width = 8;
    input.assets[0].height = 8;
    input.assets[0].byte_len = png_bytes.len() as u64;
    input.assets[0].theoretical_min_bytes_for_op = png_bytes.len() as u64;
    let test = sample_test("decode_tiny", BenchTier::Pipeline, ComparisonMode::BitExact);
    let trial = TrialSpec::build("t-mem-1", bin_spec, input, test, host, sample_exec()).unwrap();
    // Exercise shared `common::fixtures::sample_result` against the built trial (no dead_code allow).
    let sanity_res = sample_result(
        "run-cli-surface-1",
        &trial,
        1_000,
        10.0,
        true,
        false,
        None,
        None,
        false,
    );
    assert_eq!(sanity_res.trial_id, "t-mem-1");

    let req = MemChildRequest {
        trial: Box::new(trial),
        asset_path: png_path,
        work_dir: tmp.path().join("mem_work"),
    };
    let mut mem_child = Command::new(bench_bin())
        .args(["worker", "--exec-mem-trial"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    mem_child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&req).unwrap())
        .unwrap();
    let mem_out = mem_child.wait_with_output().unwrap();
    assert!(
        mem_out.status.success(),
        "{}",
        String::from_utf8_lossy(&mem_out.stderr)
    );
    let mem_val: Value = serde_json::from_slice(&mem_out.stdout).unwrap();
    assert!(mem_val.is_object(), "{mem_val}");

    let mut bad_mem = Command::new(bench_bin())
        .args(["worker", "--exec-mem-trial"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    bad_mem.stdin.take().unwrap().write_all(b"{bad").unwrap();
    let bad_mem_out = bad_mem.wait_with_output().unwrap();
    assert!(!bad_mem_out.status.success());
    assert!(String::from_utf8_lossy(&bad_mem_out.stderr).contains("MemChildRequest"));
}

#[test]
fn adapters_sparse_mask_and_streaming_workloads() {
    let tmp = TempDir::new().unwrap();
    let bin_spec = sample_binary(
        "libimg-safe",
        "libimg",
        UnsafeTier::ForbidUnsafe,
        FairnessTier::PureSafe,
        false,
    );
    let test = sample_test("mask_t", BenchTier::Pipeline, ComparisonMode::BitExact);

    // 1. adapters/masks.rs: 2x2 tiles (128x128) with all 4 tile tags (empty, full, binary, alpha),
    //    across T1/T3/T4 topologies, LibimgSafe/LibimgSimd/DenseNoopTile, 1 & 2 threads, alpha 0.5 & 1.0.
    let mask_bytes = build_limbmask(2, 2, &[0, 1, 2, 3]);
    let dummy_path = tmp.path().join("mask.bin");
    for (topo, alpha, adapter, threads, oracle) in [
        (MaskTopology::T1, 0.5, AdapterKind::LibimgSafe, 1, true),
        (MaskTopology::T3, 1.0, AdapterKind::LibimgSimd, 2, true),
        (MaskTopology::T4, 0.25, AdapterKind::DenseNoopTile, 1, false),
        (MaskTopology::T4, 0.25, AdapterKind::DenseNoopTile, 2, true),
    ] {
        let mut input = sample_input("mask_in", CorpusSlice::CiFast, None);
        input.assets[0].format_family = "mask".to_owned();
        input.assets[0].width = 128;
        input.assets[0].height = 128;
        input.mask = Some(MaskSpec {
            topology: topo,
            alpha,
            kind: MaskKind::Mixed,
            tile_count_k: Some(4),
            halo_radius_px: 0,
            stencil_mode: None,
        });
        let out = execute_workload_once(WorkloadRequest {
            adapter: &adapter,
            binary: &bin_spec,
            input: &input,
            test: &test,
            asset_path: &dummy_path,
            input_bytes: &mask_bytes,
            threads,
            worker_pool_m: 1,
            produce_oracle_output: oracle,
        })
        .unwrap();
        let sm = out.sparse_mask.expect("sparse_mask metrics");
        assert_eq!(sm.topology, topo);
        assert!(sm.mask_bytes > 0);
        assert!(out.output_image.is_some());
        if oracle && matches!(adapter, AdapterKind::LibimgSafe | AdapterKind::LibimgSimd) {
            assert!(sm.speedup_vs_dense.is_some_and(|v| v > 0.0));
            assert_eq!(sm.overhead_at_full.is_some(), (alpha - 1.0).abs() < 1e-6);
        } else {
            assert!(sm.speedup_vs_dense.is_none());
            assert!(sm.overhead_at_full.is_none());
        }
    }

    // Invalid header and truncated LIMBMASK fail closed.
    let mut bad_input = sample_input("mask_bad", CorpusSlice::CiFast, None);
    bad_input.assets[0].format_family = "mask".to_owned();
    bad_input.assets[0].width = 128;
    bad_input.assets[0].height = 128;
    bad_input.mask = Some(MaskSpec {
        topology: MaskTopology::T1,
        alpha: 0.5,
        kind: MaskKind::Binary,
        tile_count_k: None,
        halo_radius_px: 0,
        stencil_mode: None,
    });
    for bad in [b"NOPE".as_slice(), &mask_bytes[..45]] {
        assert!(
            execute_workload_once(WorkloadRequest {
                adapter: &AdapterKind::LibimgSafe,
                binary: &bin_spec,
                input: &bad_input,
                test: &test,
                asset_path: &dummy_path,
                input_bytes: bad,
                threads: 1,
                worker_pool_m: 1,
                produce_oracle_output: false,
            })
            .is_err()
        );
    }

    // 2. adapters/streaming.rs: PNG (non-seekable) & TIFF (seekable), file-backed & in-memory,
    //    counting & oracle sinks, plain decode & stream_opchain.
    for (family, fmt) in [
        ("png", libimg::CodecFormat::Png),
        ("tiff", libimg::CodecFormat::Tiff),
    ] {
        let bytes = encode_tiny_image(fmt, 8, 6);
        let path = tmp.path().join(format!("stream.{family}"));
        fs::write(&path, &bytes).unwrap();

        let mut input = sample_input("stream_in", CorpusSlice::CiFast, None);
        input.assets[0].format_family = family.to_owned();
        input.assets[0].width = 8;
        input.assets[0].height = 6;
        input.assets[0].byte_len = bytes.len() as u64;
        input.transport.profile = TransportProfile::TStream;
        input.transport.chunk_bytes = Some(32);

        let mut op_test = sample_test("stream_op", BenchTier::Pipeline, ComparisonMode::BitExact);
        op_test.operation.nodes.push(DagNodeSpec {
            id: "n1".to_owned(),
            op: "stream_opchain".to_owned(),
            params: BTreeMap::new(),
        });

        assert!(supports_zero_preload_tstream(
            &AdapterKind::LibimgSafe,
            &input,
            &test
        ));
        assert!(supports_zero_preload_tstream(
            &AdapterKind::LibimgSimd,
            &input,
            &op_test
        ));
        assert!(!supports_zero_preload_tstream(
            &AdapterKind::ImageRs,
            &input,
            &test
        ));

        for (in_mem, oracle, use_op) in [
            (false, false, false),
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            let out = execute_workload_once(WorkloadRequest {
                adapter: if use_op {
                    &AdapterKind::LibimgSimd
                } else {
                    &AdapterKind::LibimgSafe
                },
                binary: &bin_spec,
                input: &input,
                test: if use_op { &op_test } else { &test },
                asset_path: &path,
                input_bytes: if in_mem { &bytes } else { &[] },
                threads: 1,
                worker_pool_m: 1,
                produce_oracle_output: oracle,
            })
            .unwrap();
            assert_eq!(out.src_pixels, 48);
            assert_eq!(out.dst_pixels, 48);
            assert!(out.dst_bytes > 0);
            assert_eq!(out.output_image.is_some(), oracle);
        }
    }
}
