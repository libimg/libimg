#![cfg(feature = "ai")]

//! Deterministic smoke, schema, CLI, and zero-SQLite-mutation tests for
//! `libimg-bench --features ai`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use libimg_bench::ai_bench::{
    AI_BENCH_GPU_PARITY_TOL, AI_BENCH_SCHEMA, AiBenchFormat, AiBenchOptions, AiBenchProfile,
    AiBenchReport, render_ai_bench, run_ai_bench,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn ai_bench_smoke_is_deterministic_and_covers_all_families() {
    let opts = AiBenchOptions {
        profile: AiBenchProfile::Smoke,
        runs: 2,
        warmup: 0,
        mt_threads: 4,
        seed: 0x1234_5678,
        skip_wgpu: true,
        filter: None,
    };
    let r1 = run_ai_bench(&opts).expect("first smoke run");
    let r2 = run_ai_bench(&opts).expect("second smoke run");

    assert_eq!(r1.schema, AI_BENCH_SCHEMA);
    assert_eq!(r1.profile, AiBenchProfile::Smoke);
    assert_eq!(r1.simd_compiled, cfg!(feature = "simd"));
    assert_eq!(r1.wgpu_compiled, cfg!(feature = "wgpu"));
    assert_eq!(r1.rows.len(), r2.rows.len());
    for (a, b) in r1.rows.iter().zip(&r2.rows) {
        assert_eq!(a.workload, b.workload);
        assert_eq!(a.variant, b.variant);
        assert_eq!(
            a.checksum_u64, b.checksum_u64,
            "non-deterministic checksum for {}/{}",
            a.workload, a.variant
        );
        assert_eq!(a.samples_ns.len(), 2);
        assert!(a.min_ms <= a.median_ms && a.median_ms <= a.max_ms);
        assert!(a.throughput.is_finite() && a.throughput > 0.0);
        if let Some(d) = a.max_abs_diff {
            assert_eq!(
                d, 0.0,
                "CPU variant must be 0-ULP: {}/{}",
                a.workload, a.variant
            );
        }
    }

    for expected in [
        "safetensors_f32",
        "safetensors_f16",
        "safetensors_bf16",
        "umeyama_align_112x112",
        "clip_bpe_tokenize_32",
        "cosine_topk_1024x64",
        "cosine_topk_512x64",
        "graph_32x32_conv_dw_lin",
        "clip_text_image_e2e_l16_d32",
    ] {
        assert!(
            r1.rows.iter().any(|r| r.workload == expected),
            "missing workload {expected}"
        );
    }

    for row in &r1.rows {
        if row.variant == "parse_header" {
            assert_eq!(row.throughput_unit, "headers/s");
            let expected_hps = 1_000.0 / row.median_ms;
            assert!((row.throughput - expected_hps).abs() <= expected_hps * 1e-6);
        } else if row.variant == "parse_decode_f32" {
            assert_eq!(row.throughput_unit, "MiB/s (decoded f32)");
        }
    }

    // Format rendering + JSON roundtrip.
    let json = render_ai_bench(&r1, AiBenchFormat::Json).unwrap();
    let parsed: AiBenchReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, r1);
    let md = render_ai_bench(&r1, AiBenchFormat::Md).unwrap();
    assert!(md.contains("| workload | variant |"));
    assert!(md.contains("clip_text_image_e2e_l16_d32"));
    assert!(md.contains("headers/s"));
    assert!(md.contains("decoded output `f32` `MiB/s`"));
    let both = render_ai_bench(&r1, AiBenchFormat::Both).unwrap();
    assert!(both.contains("| workload | variant |") && both.contains(AI_BENCH_SCHEMA));

    // Filter + validation errors.
    let filtered = run_ai_bench(&AiBenchOptions {
        filter: Some(String::from("clip_bpe")),
        ..opts.clone()
    })
    .unwrap();
    assert_eq!(filtered.rows.len(), 1);
    assert_eq!(filtered.rows[0].workload, "clip_bpe_tokenize_32");

    assert!(
        run_ai_bench(&AiBenchOptions {
            runs: 0,
            ..opts.clone()
        })
        .is_err()
    );
    assert!(
        run_ai_bench(&AiBenchOptions {
            mt_threads: 0,
            ..opts.clone()
        })
        .is_err()
    );
    assert!(
        run_ai_bench(&AiBenchOptions {
            mt_threads: 13,
            ..opts
        })
        .is_err()
    );
    assert!(AiBenchProfile::parse("bogus").is_err());
    assert!(AiBenchFormat::parse("xml").is_err());
}

#[test]
fn ai_bench_cli_json_and_wgpu_smoke_leaves_repo_telemetry_untouched() {
    let root = repo_root();
    let db_path = root.join("data/benchmarks.sqlite");
    let readme_path = root.join("README.md");
    let db_before = fs::metadata(&db_path)
        .map(|m| (m.len(), m.modified().ok()))
        .ok();
    let readme_before = fs::metadata(&readme_path)
        .map(|m| (m.len(), m.modified().ok()))
        .ok();

    let tmp = tempfile::tempdir().unwrap();
    let out_json = tmp.path().join("ai_smoke.json");
    let bin = env!("CARGO_BIN_EXE_libimg-bench");

    let status = Command::new(bin)
        .args([
            "ai",
            "--profile",
            "smoke",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--mt-threads",
            "2",
            "--seed",
            "12345",
            "--format",
            "json",
            "--out",
        ])
        .arg(&out_json)
        .status()
        .expect("spawn libimg-bench ai");
    assert!(status.success(), "libimg-bench ai smoke failed");

    let raw = fs::read_to_string(&out_json).unwrap();
    let report: AiBenchReport = serde_json::from_str(&raw).unwrap();
    assert_eq!(report.schema, AI_BENCH_SCHEMA);
    assert_eq!(report.seed, 12345);
    for row in &report.rows {
        if let Some(d) = row.max_abs_diff {
            assert!(
                d <= AI_BENCH_GPU_PARITY_TOL,
                "{}/{} diff {d} exceeds tol",
                row.workload,
                row.variant
            );
        }
    }
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if std::env::var_os("LIBIMG_REQUIRE_WGPU").is_some() {
        assert!(
            report.wgpu_adapter.is_some(),
            "expected wgpu adapter, skipped={:?}",
            report.wgpu_skipped_reason
        );
        assert!(report.rows.iter().any(|r| r.variant == "wgpu_resident"));
        assert!(
            report
                .rows
                .iter()
                .any(|r| r.variant == "wgpu_steady_cached")
        );
        assert!(
            report
                .rows
                .iter()
                .any(|r| r.workload == "clip_text_image_e2e_l16_d32" && r.variant == "wgpu")
        );
    }

    // Alias `libimg-bench bench ai` + invalid flag rejection.
    let alias = Command::new(bin)
        .args([
            "bench",
            "ai",
            "--profile",
            "smoke",
            "--runs",
            "1",
            "--warmup",
            "0",
            "--skip-wgpu",
            "--filter",
            "umeyama",
            "--format",
            "md",
        ])
        .output()
        .expect("spawn libimg-bench bench ai");
    assert!(alias.status.success());
    assert!(String::from_utf8_lossy(&alias.stdout).contains("umeyama_align_112x112"));

    let bad = Command::new(bin)
        .args(["ai", "--runs", "0"])
        .output()
        .expect("spawn invalid libimg-bench ai");
    assert!(!bad.status.success());

    let db_after = fs::metadata(&db_path)
        .map(|m| (m.len(), m.modified().ok()))
        .ok();
    let readme_after = fs::metadata(&readme_path)
        .map(|m| (m.len(), m.modified().ok()))
        .ok();
    assert_eq!(db_before, db_after, "data/benchmarks.sqlite was modified");
    assert_eq!(readme_before, readme_after, "README.md was modified");
}
