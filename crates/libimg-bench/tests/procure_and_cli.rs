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

#[cfg(unix)]
#[test]
fn apple_silicon_runner_dry_run_validation_and_synthetic_bundle() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let root = repo_root();
    let script = root.join("scripts/bench_apple_silicon.sh");
    let script_text = fs::read_to_string(&script).unwrap();

    // 1. VALID_TARGETS stays in exact sync with `SimulationTarget::ALL`, and
    //    the script avoids bash 4+ constructs unsupported by macOS /bin/bash 3.2.
    let valid_line = script_text
        .lines()
        .find_map(|l| l.strip_prefix("VALID_TARGETS=\"")?.strip_suffix('"'))
        .expect("VALID_TARGETS declaration present");
    let script_targets: Vec<&str> = valid_line.split_whitespace().collect();
    let hal_targets: Vec<&str> = libimg::SimulationTarget::ALL
        .iter()
        .map(|t| t.id())
        .collect();
    assert_eq!(script_targets, hal_targets);
    for forbidden in ["declare -A", "mapfile", "readarray", "|&", "&>>", "coproc"] {
        assert!(
            !script_text.contains(forbidden),
            "bench_apple_silicon.sh must stay bash 3.2 compatible (found {forbidden})"
        );
    }
    let syntax = Command::new("bash")
        .arg("-n")
        .arg(&script)
        .output()
        .unwrap();
    assert!(
        syntax.status.success(),
        "bash -n failed: {}",
        String::from_utf8_lossy(&syntax.stderr)
    );

    let tmp = TempDir::new().unwrap();
    let run_script = |args: &[&str], fixture: Option<&Path>| {
        let mut cmd = Command::new("bash");
        cmd.arg(&script).args(args).current_dir(tmp.path());
        if let Some(fx) = fixture {
            cmd.env("LIBIMG_APPLE_FIXTURE_DIR", fx);
        } else {
            cmd.env_remove("LIBIMG_APPLE_FIXTURE_DIR");
        }
        cmd.output().unwrap()
    };

    // 2. Strict upfront CLI validation & tracked-DB / repo-root / symlink guards.
    let data_dir = root.join("data");
    let sym_out = tmp.path().join("sym_out");
    fs::create_dir_all(&sym_out).unwrap();
    symlink(
        data_dir.join("benchmarks.sqlite"),
        sym_out.join("benchmarks.sqlite"),
    )
    .unwrap();
    let bad_cases: Vec<Vec<String>> = vec![
        vec!["--out".into(), String::new(), "--dry-run".into()],
        vec!["--cache".into(), String::new(), "--dry-run".into()],
        vec!["--target".into(), "m99-bogus".into(), "--dry-run".into()],
        vec!["--target".into(), "m1 m1-pro".into(), "--dry-run".into()],
        vec!["--target".into(), String::new(), "--dry-run".into()],
        vec![
            "--bench-bin".into(),
            tmp.path().to_string_lossy().into_owned(),
            "--sota-only".into(),
            "--offline".into(),
        ],
        vec![
            "--seed".into(),
            "18446744073709551616".into(),
            "--dry-run".into(),
        ],
        vec!["--seed".into(), "-1".into(), "--dry-run".into()],
        vec!["--run-id".into(), "../bad".into(), "--dry-run".into()],
        vec!["--sota-only".into(), "--no-sota".into(), "--dry-run".into()],
        vec![
            "--thread-scaling".into(),
            "auto".into(),
            "--no-sota".into(),
            "--dry-run".into(),
        ],
        vec![
            "--thread-scaling".into(),
            "1,2,2".into(),
            "--dry-run".into(),
        ],
        vec!["--thread-scaling".into(), "0,2".into(), "--dry-run".into()],
        vec!["--thread-scaling".into(), "1,,2".into(), "--dry-run".into()],
        vec!["--thread-scaling".into(), "*".into(), "--dry-run".into()],
        vec![
            "--sota-categories".into(),
            "wasm_bundle".into(),
            "--dry-run".into(),
        ],
        vec![
            "--sota-categories".into(),
            "jxl,jxl".into(),
            "--dry-run".into(),
        ],
        vec!["--sota-categories".into(), ",,,".into(), "--dry-run".into()],
        vec!["--sota-categories".into(), "*".into(), "--dry-run".into()],
        vec!["--sota-runs".into(), "0".into(), "--dry-run".into()],
        vec!["--sota-runs".into(), String::new(), "--dry-run".into()],
        vec!["--sota-warmup".into(), "-1".into(), "--dry-run".into()],
        vec!["--probe-runs".into(), "0".into(), "--dry-run".into()],
        vec![
            "--out".into(),
            data_dir.to_string_lossy().into_owned(),
            "--dry-run".into(),
        ],
        vec![
            "--out".into(),
            root.to_string_lossy().into_owned(),
            "--dry-run".into(),
        ],
        vec![
            "--out".into(),
            sym_out.to_string_lossy().into_owned(),
            "--dry-run".into(),
        ],
    ];
    for args in &bad_cases {
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = run_script(&refs, None);
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {args:?}, got {:?}: stdout={} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 3. Brand detection parity with `SimulationTarget::match_apple_brand` +
    //    multi-tier M6 (2S+4P+6E), M5 Ultra (12S+24P), M10, M4 Ultra, M2 Max 30c/38c,
    //    and Rosetta 2 warning in `--dry-run` (must not create `--out`).
    let brand_cases = [
        ("Apple M1", None),
        ("Apple M2 Max", Some(30u32)),
        ("Apple M2 Max", Some(38u32)),
        ("Apple M4 Ultra", None),
        ("Apple M5 Ultra", None),
        ("Apple M6", None),
        ("Apple M6 Pro", None),
        ("Apple M7", None),
        ("Apple M10", None),
        ("Apple M10 Ultra", None),
        ("Apple A18 Pro", None),
        ("Apple M0", None),
    ];
    let dry_out = tmp.path().join("must_not_exist");
    let dry_out_s = dry_out.to_str().unwrap();
    for (idx, (brand, cores)) in brand_cases.iter().enumerate() {
        let fx = tmp.path().join(format!("fx_brand_{idx}"));
        fs::create_dir_all(&fx).unwrap();
        fs::write(
            fx.join("sysctl.txt"),
            format!("machdep.cpu.brand_string: {brand}\nhw.logicalcpu: 8\n"),
        )
        .unwrap();
        if let Some(c) = cores {
            fs::write(
                fx.join("spdisplays.txt"),
                format!("      Chipset Model: {brand}\n      Total Number of Cores: {c}\n"),
            )
            .unwrap();
        }
        let (expected, expected_src) =
            match libimg::SimulationTarget::match_apple_brand(brand, *cores) {
                Some(t) => (t.id(), "auto_sysctl"),
                None => ("m2-max-38c", "auto_fallback"),
            };
        let out = run_script(
            &["--out", dry_out_s, "--sota-only", "--offline", "--dry-run"],
            Some(&fx),
        );
        assert!(out.status.success(), "dry-run failed for {brand}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("sim_target={expected} ({expected_src})")),
            "brand {brand:?} cores={cores:?}: expected {expected} ({expected_src}), got:\n{stdout}"
        );
        assert!(!dry_out.exists(), "--dry-run must not create --out");
    }

    // M5 Ultra 12S+24P + Rosetta 2 warning + relative CARGO_TARGET_DIR resolution.
    let fx_m5u = tmp.path().join("fx_m5u");
    fs::create_dir_all(&fx_m5u).unwrap();
    fs::write(
        fx_m5u.join("sysctl.txt"),
        "\
machdep.cpu.brand_string: Apple M5 Ultra
sysctl.proc_translated: 1
hw.logicalcpu: 36
hw.physicalcpu: 36
hw.nperflevels: 2
hw.perflevel0.name: Super
hw.perflevel0.logicalcpu: 12
hw.perflevel1.name: Performance
hw.perflevel1.logicalcpu: 24
",
    )
    .unwrap();
    let rel_out = Command::new("bash")
        .arg(&script)
        .current_dir(tmp.path())
        .env("LIBIMG_APPLE_FIXTURE_DIR", &fx_m5u)
        .env("CARGO_TARGET_DIR", "rel_tgt")
        .args([
            "--out",
            dry_out_s,
            "--seed",
            "18446744073709551615",
            "--run-id",
            "run-m5u-dry",
            "--sota-only",
            "--offline",
            "--thread-scaling",
            "auto",
            "--dry-run",
        ])
        .output()
        .unwrap();
    assert!(rel_out.status.success());
    let rel_stdout = String::from_utf8_lossy(&rel_out.stdout);
    let rel_stderr = String::from_utf8_lossy(&rel_out.stderr);
    assert!(rel_stdout.contains("topology=36L/36P/0E pref_mt=36 rosetta=1"));
    assert!(rel_stdout.contains("auto_ladder=1,2,4,8,16,32,36"));
    assert!(rel_stdout.contains("--mt-threads 36"));
    assert!(rel_stdout.contains("--run-id run-m5u-dry-t36"));
    assert!(
        rel_stdout.contains(
            tmp.path()
                .join("rel_tgt/release/libimg-bench")
                .to_str()
                .unwrap()
        )
    );
    assert!(rel_stderr.contains("Rosetta 2"));

    // 4. End-to-end synthetic M6 (2S+4P+6E) bundle using the real `libimg-bench`
    //    binary, `--thread-scaling 1,2`, and mock `sips`/`dcraw_emu` probes
    //    (verifying case-insensitive matching, bomb/symlink exclusion, empty_output,
    //    STRICT SQLite schema, shared host_env_sha256, and idempotent re-run).
    let fx_m6 = tmp.path().join("fx_m6");
    fs::create_dir_all(&fx_m6).unwrap();
    fs::write(
        fx_m6.join("sysctl.txt"),
        "\
machdep.cpu.brand_string: Apple M6
sysctl.proc_translated: 0
hw.cachelinesize: 128
hw.pagesize: 16384
hw.memsize: 34359738368
hw.logicalcpu: 12
hw.physicalcpu: 12
hw.nperflevels: 3
hw.perflevel0.name: Super
hw.perflevel0.logicalcpu: 2
hw.perflevel1.name: Performance
hw.perflevel1.physicalcpu: 4
hw.perflevel1.l1dcachesize: 131072
hw.perflevel1.l2cachesize: 16777216
hw.perflevel2.name: Efficiency
hw.perflevel2.logicalcpu: 6
hw.optional.arm.FEAT_FP16: 1
hw.optional.arm.FEAT_DotProd: 1
hw.optional.arm.FEAT_I8MM: 1
hw.optional.arm.FEAT_SME2: 1
hw.optional.arm.FEAT_CRC32: 1
",
    )
    .unwrap();
    fs::write(
        fx_m6.join("spdisplays.txt"),
        "\
      Chipset Model: Apple M6
      Vendor: Apple (0x106b)
      Total Number of Cores: 12
      Metal Support: Metal 4
",
    )
    .unwrap();
    fs::write(
        fx_m6.join("sw_vers.txt"),
        "ProductName: macOS\nProductVersion: 27.0\nBuildVersion: 26A100\n",
    )
    .unwrap();
    fs::write(fx_m6.join("enable_external_probes"), "").unwrap();

    let cache = tmp.path().join("cache");
    fs::create_dir_all(cache.join("real")).unwrap();
    fs::create_dir_all(cache.join("synthetic")).unwrap();
    fs::create_dir_all(cache.join("bombs")).unwrap();
    fs::write(cache.join("real/SAMPLE.DNG"), b"fake-dng-payload").unwrap();
    fs::write(cache.join("synthetic/pic.JPEG"), b"fake-jpeg").unwrap();
    fs::write(cache.join("synthetic/empty.png"), b"trigger-empty").unwrap();
    fs::write(cache.join("bombs/evil.png"), b"must-not-probe").unwrap();
    symlink(cache.join("real/SAMPLE.DNG"), cache.join("real/linked.dng")).unwrap();

    let mock_bin = tmp.path().join("mock_bin");
    fs::create_dir_all(&mock_bin).unwrap();
    let write_exe = |name: &str, body: &str| {
        let p = mock_bin.join(name);
        fs::write(&p, body).unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
    };
    write_exe(
        "sips",
        "#!/usr/bin/env bash\n\
         if [[ \"${1-}\" == \"--version\" ]]; then echo 'sips-mock 1.0'; exit 0; fi\n\
         src=\"$4\"; dst=\"$6\"\n\
         if [[ \"$src\" == *empty.png ]]; then : > \"$dst\"; exit 0; fi\n\
         printf 'BM-mock' > \"$dst\"\n",
    );
    write_exe(
        "dcraw_emu",
        "#!/usr/bin/env bash\n\
         if [[ $# -eq 0 ]]; then echo 'dcraw_emu-mock 0.21'; exit 0; fi\n\
         dst=\"$7\"\n\
         printf 'P6-mock' > \"$dst\"\n",
    );
    let path_env = format!(
        "{}:{}",
        mock_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let bundle = tmp.path().join("bundle_m6");
    let bench_exe = env!("CARGO_BIN_EXE_libimg-bench");
    for pass in 0..2 {
        let out = Command::new("bash")
            .arg(&script)
            .current_dir(tmp.path())
            .env("PATH", &path_env)
            .env("LIBIMG_APPLE_FIXTURE_DIR", &fx_m6)
            .args([
                "--out",
                bundle.to_str().unwrap(),
                "--cache",
                cache.to_str().unwrap(),
                "--bench-bin",
                bench_exe,
                "--run-id",
                "run-m6-synth",
                "--sota-only",
                "--offline",
                "--sota-categories",
                "burst_hdr",
                "--sota-runs",
                "1",
                "--sota-warmup",
                "0",
                "--thread-scaling",
                "2,1",
                "--probe-runs",
                "1",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "synthetic M6 pass {pass} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let htel: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(bundle.join("host_telemetry.json")).unwrap())
            .unwrap();
    assert_eq!(htel["schema"], "libimg.apple_silicon.host_telemetry.v1");
    assert_eq!(htel["sim_target"], "m6");
    assert_eq!(htel["topology"]["performance_cores"], 6);
    assert_eq!(htel["topology"]["efficiency_cores"], 6);
    assert_eq!(htel["topology"]["preferred_mt_threads"], 6);
    assert_eq!(htel["topology"]["l1d_cache_bytes"], 131_072);
    assert_eq!(
        htel["topology"]["thread_scaling_ladder"],
        serde_json::json!([1, 2, 4, 6, 8, 12])
    );
    assert_eq!(htel["isa"]["sme"], true);
    assert_eq!(htel["isa"]["sme2"], true);
    assert_eq!(htel["isa"]["crc32"], true);
    assert_eq!(htel["metal_gpus"][0]["core_count"], 12);
    assert_eq!(htel["metal_gpus"][0]["metal_support"], "Metal 4");

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(bundle.join("bundle_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        manifest["schema"],
        "libimg.apple_silicon.bundle_manifest.v1"
    );
    assert_eq!(manifest["benchmarks_sqlite"]["integrity_check"], "ok");
    assert_eq!(
        manifest["thread_scaling"]["threads"],
        serde_json::json!([1, 2])
    );
    assert_eq!(
        manifest["benchmarks_sqlite"]["sota_run_ids"],
        serde_json::json!(["run-m6-synth", "run-m6-synth-t1", "run-m6-synth-t2"])
    );
    let host_sha = manifest["host_env_sha256"].as_str().unwrap();
    assert_eq!(host_sha.len(), 64);
    assert_eq!(manifest["external_sqlite"]["integrity_check"], "ok");
    assert_eq!(
        manifest["external_sqlite"]["schema"],
        "libimg.macos_external_probe.v3"
    );
    // 3 sips (empty.png, pic.JPEG, SAMPLE.DNG) + 1 dcraw_emu (SAMPLE.DNG) = 4,
    // idempotent across 2 passes; bombs/evil.png and real/linked.dng excluded.
    assert_eq!(manifest["external_sqlite"]["external_probes"], 4);

    let bcon = rusqlite::Connection::open(bundle.join("benchmarks.sqlite")).unwrap();
    let distinct_hosts: i64 = bcon
        .query_row(
            "SELECT COUNT(DISTINCT host_env_sha256) FROM sota_results",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(distinct_hosts, 1);

    let econ = rusqlite::Connection::open(bundle.join("macos_external.sqlite")).unwrap();
    let empty_err: String = econ
        .query_row(
            "SELECT error FROM external_probes WHERE engine_id='sips_imageio' AND file='synthetic/empty.png'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(empty_err, "empty_output");
    let (fam, meth, med_ns, sha): (String, String, i64, String) = econ
        .query_row(
            "SELECT format_family, methodology, median_ns, host_env_sha256 FROM external_probes WHERE engine_id='sips_imageio' AND file='synthetic/pic.JPEG'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap();
    assert_eq!(fam, "jpg");
    assert_eq!(meth, "cli_subprocess");
    assert!(med_ns >= 0);
    assert_eq!(sha, host_sha);
}
