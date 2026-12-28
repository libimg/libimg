#![forbid(unsafe_code)]

mod common;

use common::repo_root;
use libimg_bench::doctor::{CalibrationMode, DoctorOptions, run_doctor};
use libimg_bench::procure::{
    CorpusManifest, SliceFilter, procure_baselines, procure_corpus, sync_corpus, validate_rel_path,
    validate_safe_id, validate_sha256_hex, validate_ssh_target,
};
use libimg_bench::runner::SuiteFile;
use libimg_bench_schema::{BaselineManifest, ComparisonMode, CorpusSlice};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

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
    assert_eq!(parsed.assets.len(), 87);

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
    assert_eq!(url_count, 51);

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
            "libimg-native-simd",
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

    let ci_fast_ids: std::collections::HashSet<&str> = corpus
        .assets
        .iter()
        .filter(|a| a.slice == CorpusSlice::CiFast)
        .map(|a| a.asset_id.as_str())
        .collect();
    for (file, expected_id, expected_slice, expected_mode, expect_wgpu) in [
        (
            "ci_fast_libimg_smartraw.toml",
            "ci_fast_libimg_smartraw_v1",
            CorpusSlice::CiFast,
            ComparisonMode::TaskEquivalent,
            true,
        ),
        (
            "full_real_cc0_raw_families.toml",
            "full_real_cc0_raw_families_v1",
            CorpusSlice::Full,
            ComparisonMode::KernelEquivalent,
            false,
        ),
        (
            "full_real_cc0_smartraw.toml",
            "full_real_cc0_smartraw_v1",
            CorpusSlice::Full,
            ComparisonMode::TaskEquivalent,
            true,
        ),
    ] {
        let raw = fs::read_to_string(root.join("configs/bench/suites").join(file)).unwrap();
        let s = SuiteFile::from_toml_str(&raw).unwrap();
        assert_eq!(s.suite_id, expected_id);
        assert_eq!(s.inputs.corpus_slice, expected_slice);
        assert_eq!(s.test.comparison_mode, expected_mode);
        assert!(!s.inputs.assets.is_empty());
        let allowed = if expected_slice == CorpusSlice::CiFast {
            &ci_fast_ids
        } else {
            &full_ids
        };
        for asset_id in &s.inputs.assets {
            assert!(
                allowed.contains(asset_id.as_str()),
                "{file} references asset {asset_id} outside {expected_slice:?}"
            );
        }
        for node in &s.test.operation.nodes {
            assert!(
                !node.contains_key("params"),
                "{file} node must flatten parameters directly instead of nesting under `params`"
            );
        }
        if expect_wgpu {
            assert!(s.matrix.binaries.iter().any(|b| b == "libimg-wgpu"));
            assert_eq!(
                s.test.operation.nodes[0]
                    .get("preset")
                    .and_then(|v| v.as_str()),
                Some("highlight_safe")
            );
        }
    }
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
