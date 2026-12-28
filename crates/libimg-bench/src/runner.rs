use crate::adapters::{enrich_wasm_binary_spec, resolve_adapter};
use crate::doctor::{CalibrationMode, DEFAULT_BUNDLE_PREFIX, DoctorOptions, probe_local_host};
use crate::ingest::{BenchRecord, ingest_paths};
use crate::procure::{
    CorpusAssetEntry, CorpusManifest, SliceFilter, entry_to_input_spec, posix_shell_quote,
    procure_corpus, validate_ssh_target,
};
use crate::stats::interleave_ab_indices;
use crate::worker::{
    BenchPass, ProtocolOverrides, WorkerEvent, WorkerHostLock, WorkerRequest, execute_trial_locally,
};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use libimg_bench_schema::{
    BaselineManifest, BenchTier, BinarySpec, BuildProvenance, CachePolicy, ComparisonMode,
    CorpusSlice, DagNodeSpec, ExecutionConfig, FairnessTier, HostEnvSpec, MathContract,
    MultiRepRegime, MultiRepSpec, OperationKind, OperationSpec, OracleClass, OracleSpec,
    ResourceBudget, ResultsSpec, RunMetadata, SCHEMA_VERSION_V1, TestSpec, TransportProfile,
    TransportSpec, TrialSpec, UnsafeTier,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, Stdio};

pub const SUITE_SCHEMA_VERSION_V1: &str = "libimg.bench.suite.v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteFile {
    pub schema_version: String,
    pub suite_id: String,
    pub inputs: SuiteInputs,
    pub test: SuiteTest,
    pub matrix: SuiteMatrix,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteInputs {
    pub manifest: PathBuf,
    pub corpus_slice: CorpusSlice,
    #[serde(default)]
    pub assets: Vec<String>,
    #[serde(default)]
    pub transport: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub mask: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteTest {
    pub test_id: String,
    pub tier: BenchTier,
    pub comparison_mode: ComparisonMode,
    #[serde(default)]
    pub math_contract: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub operation: SuiteOperation,
    #[serde(default)]
    pub multi_rep: Option<MultiRepSpec>,
    #[serde(default)]
    pub protocol: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub oracle: SuiteOracle,
    #[serde(default)]
    pub safety_budget: Option<BTreeMap<String, serde_json::Value>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SuiteOperation {
    #[serde(default)]
    pub nodes: Vec<BTreeMap<String, serde_json::Value>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SuiteOracle {
    pub class: Option<OracleClass>,
    pub reference_id: Option<String>,
    #[serde(default)]
    pub metrics: Vec<String>,
    #[serde(default)]
    pub thresholds: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteMatrix {
    pub binaries: Vec<String>,
    #[serde(default)]
    pub inner_threads_n: Vec<u32>,
    #[serde(default)]
    pub worker_pool_m: Vec<u32>,
    #[serde(default)]
    pub backends: Vec<String>,
    #[serde(default)]
    pub multi_rep_regimes: Vec<MultiRepRegime>,
    #[serde(default)]
    pub require_matching_fairness_tier: bool,
}

impl SuiteFile {
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let parsed: Self = toml::from_str(raw).context("parsing benchmark suite TOML")?;
        if parsed.schema_version != SUITE_SCHEMA_VERSION_V1 {
            bail!(
                "unsupported suite schema_version '{}', expected '{}'",
                parsed.schema_version,
                SUITE_SCHEMA_VERSION_V1
            );
        }
        if parsed.suite_id.trim().is_empty() {
            bail!("suite_id must not be empty");
        }
        if parsed.matrix.binaries.is_empty() {
            bail!("suite matrix.binaries must not be empty");
        }
        if let Some(mr) = &parsed.test.multi_rep
            && let Some(d) = mr.dirty_frac
            && (!d.is_finite() || !(0.0..=1.0).contains(&d))
        {
            bail!("suite test.multi_rep.dirty_frac must be finite and in [0.0, 1.0], got {d}");
        }
        let mut seen_regimes = BTreeSet::new();
        for regime in &parsed.matrix.multi_rep_regimes {
            if !seen_regimes.insert(regime.as_str()) {
                bail!(
                    "duplicate regime '{}' in suite matrix.multi_rep_regimes",
                    regime.as_str()
                );
            }
        }
        let mut seen_backends = BTreeSet::new();
        for raw_backend in &parsed.matrix.backends {
            let canon = match raw_backend.as_str() {
                "cpu" => "cpu",
                "gpu" | "wgpu" => "gpu",
                "wasm" => "wasm",
                other => bail!(
                    "unsupported backend '{other}' in suite matrix.backends (expected cpu|gpu|wgpu|wasm)"
                ),
            };
            if !seen_backends.insert(canon) {
                bail!("duplicate backend '{raw_backend}' in suite matrix.backends");
            }
        }
        Ok(parsed)
    }
}

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub trials_path: PathBuf,
    pub hosts: Vec<String>,
    pub passes: Vec<String>,
    pub baselines_paths: Vec<PathBuf>,
    pub cache_dir: PathBuf,
    pub work_dir: PathBuf,
    pub remote_work_dir: PathBuf,
    pub tier_filter: Option<BenchTier>,
    pub filter_glob: Option<String>,
    pub allow_missing_binaries: bool,
    pub out_path: Option<PathBuf>,
    pub db_path: Option<PathBuf>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub status: String,
    pub run_id: String,
    pub suite_id: String,
    pub trials_executed: usize,
    pub trials_skipped: usize,
    pub results_valid_for_ranking: usize,
    pub out_path: Option<String>,
    pub db_path: Option<String>,
    pub hosts: Vec<String>,
    pub passes: Vec<BenchPass>,
    pub skipped_binaries: Vec<String>,
    pub results: Vec<ResultsSpec>,
}

struct PlannedTrial {
    trial: TrialSpec,
    asset_rel_path: String,
}

struct ExpandedTestSpec {
    spec: TestSpec,
    regime_suffix: Option<MultiRepRegime>,
}

struct TrialPlanCtx<'a> {
    suite_id: &'a str,
    selected_entries: &'a [CorpusAssetEntry],
    transport_spec: &'a TransportSpec,
    test_specs: &'a [ExpandedTestSpec],
    threads_list: &'a [u32],
    worker_pool_list: &'a [u32],
    warmup_iters: u32,
    min_samples: u32,
    filter_glob: Option<&'a str>,
    host_env: &'a HostEnvSpec,
}

fn is_wgpu_binary_spec(spec: &BinarySpec) -> bool {
    spec.binary_id.starts_with("libimg-wgpu")
        || spec.library_name == "libimg-wgpu"
        || matches!(
            spec.runtime_tuning.get("backend").and_then(|v| v.as_str()),
            Some("wgpu" | "gpu")
        )
}

fn expand_binary_for_suite_backends(
    bin_spec: &BinarySpec,
    backends: &[String],
) -> Vec<(BinarySpec, Option<&'static str>)> {
    if backends.is_empty()
        || (backends.len() == 1 && matches!(backends[0].as_str(), "cpu" | "wasm"))
        || bin_spec.binary_id == "libimg-bench-ref"
        || bin_spec.library_name == "libimg-bench-ref"
    {
        return vec![(bin_spec.clone(), None)];
    }

    let is_gpu_native = is_wgpu_binary_spec(bin_spec);
    let can_route_gpu = bin_spec.library_name == "libimg" && !is_gpu_native;
    let multi = backends.len() > 1;
    let mut out = Vec::new();
    for b in backends {
        match b.as_str() {
            "gpu" | "wgpu" => {
                if is_gpu_native {
                    out.push((bin_spec.clone(), multi.then_some("gpu")));
                } else if can_route_gpu {
                    let mut gpu_spec = bin_spec.clone();
                    gpu_spec.runtime_tuning.insert(
                        "backend".to_string(),
                        serde_json::Value::String("wgpu".to_string()),
                    );
                    out.push((gpu_spec, multi.then_some("gpu")));
                } else if !multi {
                    out.push((bin_spec.clone(), None));
                }
            }
            "cpu" if !is_gpu_native => {
                out.push((bin_spec.clone(), (multi && can_route_gpu).then_some("cpu")));
            }
            "wasm" if !is_gpu_native => {
                out.push((bin_spec.clone(), multi.then_some("wasm")));
            }
            _ => {}
        }
    }
    out
}

fn format_suite_trial_id(
    suite_id: &str,
    bin_label: &str,
    asset_id: &str,
    regime_suffix: Option<MultiRepRegime>,
    threads: u32,
    pool_m: u32,
    include_pool_m: bool,
) -> String {
    let mut id = format!("{suite_id}__{bin_label}__{asset_id}");
    if let Some(regime) = regime_suffix {
        id.push_str("__");
        id.push_str(regime.as_str());
    }
    id.push_str(&format!("__t{threads}"));
    if include_pool_m {
        id.push_str(&format!("__m{pool_m}"));
    }
    id
}

fn plan_trials_for_binary(
    ctx: &TrialPlanCtx<'_>,
    bin_id: &str,
    bin_spec: &BinarySpec,
    planned: &mut Vec<PlannedTrial>,
) -> Result<usize> {
    let mut skipped = 0usize;
    let is_image_rs = bin_spec.library_name == "image" || bin_id.starts_with("image-rs");
    let is_libimg_or_ref = matches!(
        bin_spec.library_name.as_str(),
        "libimg" | "libimg-safe" | "libimg-bench-ref"
    ) || bin_id.starts_with("libimg-safe")
        || bin_id == "libimg-bench-ref";
    for expanded in ctx.test_specs {
        for entry in ctx.selected_entries {
            let unsupported_format = entry.bomb_class.is_none()
                && ((is_image_rs
                    && matches!(
                        entry.format_family.as_str(),
                        "avif"
                            | "dng"
                            | "jxl"
                            | "arw"
                            | "raf"
                            | "nef"
                            | "cr2"
                            | "cr3"
                            | "orf"
                            | "rw2"
                            | "pef"
                            | "srw"
                            | "rwl"
                            | "3fr"
                            | "mos"
                            | "erf"
                            | "mrw"
                    ))
                    || (is_libimg_or_ref && entry.format_family == "jxl"));
            if unsupported_format {
                skipped += ctx.threads_list.len() * ctx.worker_pool_list.len();
                continue;
            }
            let mut input_spec = entry_to_input_spec(entry)?;
            input_spec.transport = ctx.transport_spec.clone();
            for &th in ctx.threads_list {
                for &pool_m in ctx.worker_pool_list {
                    let include_pool_m = ctx.worker_pool_list.len() > 1 || pool_m > 1;
                    let trial_id = format_suite_trial_id(
                        ctx.suite_id,
                        bin_id,
                        &entry.asset_id,
                        expanded.regime_suffix,
                        th,
                        pool_m,
                        include_pool_m,
                    );
                    if let Some(pat) = ctx.filter_glob
                        && !glob_match(pat, &trial_id)
                    {
                        skipped += 1;
                        continue;
                    }
                    let exec = ExecutionConfig {
                        threads: th,
                        worker_pool_m: pool_m,
                        inner_threads_n: th,
                        warmup_iters: ctx.warmup_iters,
                        min_samples: ctx.min_samples,
                        target_rel_ci_pct: 5.0,
                        max_wall_s: (expanded.spec.budget.max_wall_ms as f64 / 1000.0).max(5.0),
                        cpu_pinning: "none".to_string(),
                        interleave_order: "seeded_ab".to_string(),
                        cache_policy: CachePolicy {
                            op_cache_bytes: 0,
                            tile_cache_bytes: 0,
                            rep_cache_multiple: None,
                        },
                    };
                    let trial = TrialSpec::build(
                        trial_id,
                        bin_spec.clone(),
                        input_spec.clone(),
                        expanded.spec.clone(),
                        ctx.host_env.clone(),
                        exec,
                    )?;
                    planned.push(PlannedTrial {
                        trial,
                        asset_rel_path: entry.rel_path.clone(),
                    });
                }
            }
        }
    }
    Ok(skipped)
}

pub fn execute_run(opts: &RunOptions) -> Result<RunSummary> {
    let passes = BenchPass::parse_list(&opts.passes)?;
    let hosts = if opts.hosts.is_empty() {
        vec!["local".to_string()]
    } else {
        opts.hosts.clone()
    };

    let raw = fs::read_to_string(&opts.trials_path)
        .with_context(|| format!("reading trials/suite file {}", opts.trials_path.display()))?;
    let is_toml = opts
        .trials_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));

    let git_sha = current_git_sha();
    let started_at_utc = Utc::now().to_rfc3339();
    let run_id = format!("run-{}", Utc::now().format("%Y%m%dT%H%M%SZ"));
    let seed = opts.seed.unwrap_or_else(|| derive_seed(&run_id));

    let mut all_results: Vec<ResultsSpec> = Vec::new();
    let mut emitted_hosts: BTreeMap<String, HostEnvSpec> = BTreeMap::new();
    let mut emitted_binaries: BTreeMap<String, BinarySpec> = BTreeMap::new();
    let mut emitted_inputs: BTreeMap<String, libimg_bench_schema::InputSpec> = BTreeMap::new();
    let mut emitted_tests: BTreeMap<String, TestSpec> = BTreeMap::new();
    let mut emitted_trials: Vec<TrialSpec> = Vec::new();
    let mut skipped_binaries = BTreeSet::new();
    let mut trials_skipped = 0usize;

    let (suite_id, corpus_slice, protocol_overrides) = if is_toml {
        let suite = SuiteFile::from_toml_str(&raw)?;
        let protocol_ov = ProtocolOverrides {
            warmup_ms: suite
                .test
                .protocol
                .get("warmup_ms")
                .and_then(|v| v.as_u64()),
            min_sample_ms: suite
                .test
                .protocol
                .get("min_sample_ms")
                .and_then(|v| v.as_u64()),
            max_sample_ms: suite
                .test
                .protocol
                .get("max_sample_ms")
                .and_then(|v| v.as_u64()),
        };

        // Ensure local corpus cache is materialized
        let manifest_path =
            resolve_relative_to_ancestors(&suite.inputs.manifest, &opts.trials_path);
        let manifest_raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("reading corpus manifest {}", manifest_path.display()))?;
        let manifest = CorpusManifest::from_toml_str(&manifest_raw)?;
        let slice_filter = if suite.inputs.assets.is_empty() {
            match suite.inputs.corpus_slice {
                CorpusSlice::CiFast => SliceFilter::CiFast,
                CorpusSlice::Full => SliceFilter::Full,
                CorpusSlice::Adversarial => SliceFilter::Adversarial,
            }
        } else {
            SliceFilter::All
        };
        let _proc = procure_corpus(
            &manifest_path,
            &opts.cache_dir,
            slice_filter,
            &suite.inputs.assets,
            None,
        )?;

        let selected_entries = select_suite_assets(&manifest, &suite)?;
        let baseline_map = load_binary_specs(&opts.baselines_paths, Some(&opts.trials_path))?;
        let transport_spec = build_transport_spec(&suite.inputs.transport)?;
        let test_specs = expand_test_specs(&suite.test, &suite.matrix.multi_rep_regimes)?;
        let suite_tier = suite.test.tier;

        if let Some(tf) = opts.tier_filter
            && suite_tier != tf
        {
            bail!(
                "suite '{}' tier {:?} filtered out by --tier {:?}",
                suite.suite_id,
                suite_tier,
                tf
            );
        }

        let warmup_iters = u32::try_from(
            suite
                .test
                .protocol
                .get("warmup_iters")
                .and_then(|v| v.as_u64())
                .unwrap_or(1),
        )
        .unwrap_or(1)
        .max(1);
        let min_samples = u32::try_from(
            suite
                .test
                .protocol
                .get("timed_runs")
                .and_then(|v| v.as_u64())
                .unwrap_or(match suite_tier {
                    BenchTier::MicroKernel => 31,
                    BenchTier::Pipeline => 15,
                    BenchTier::E2eServing => 10,
                }),
        )
        .unwrap_or(15)
        .max(1);

        let threads_list = if suite.matrix.inner_threads_n.is_empty() {
            vec![1]
        } else {
            suite.matrix.inner_threads_n.clone()
        };
        let worker_pool_list = if suite.matrix.worker_pool_m.is_empty() {
            vec![1]
        } else {
            suite.matrix.worker_pool_m.clone()
        };

        for host in &hosts {
            if is_local_host(host) {
                let _lock = WorkerHostLock::acquire(&opts.work_dir)?;
                let doc = probe_local_host(&DoctorOptions {
                    hosts: vec!["local".to_string()],
                    bundle_prefix: PathBuf::from(DEFAULT_BUNDLE_PREFIX),
                    calibration: CalibrationMode::Quick,
                    baseline_paths: Vec::new(),
                })?;
                let host_env = doc.host_env;

                let mut planned = Vec::new();
                for bin_id in &suite.matrix.binaries {
                    let Some(bin_spec) = baseline_map.get(bin_id).cloned() else {
                        if opts.allow_missing_binaries {
                            skipped_binaries.insert(bin_id.clone());
                            continue;
                        }
                        bail!("binary '{bin_id}' not found in baseline manifests");
                    };
                    for (mut variant_spec, backend_suffix) in
                        expand_binary_for_suite_backends(&bin_spec, &suite.matrix.backends)
                    {
                        let bin_label = match backend_suffix {
                            Some(sfx) => format!("{bin_id}_{sfx}"),
                            None => bin_id.clone(),
                        };
                        if resolve_adapter(&variant_spec, &opts.work_dir)?.is_none() {
                            if opts.allow_missing_binaries {
                                skipped_binaries.insert(bin_label);
                                continue;
                            }
                            bail!("binary '{bin_label}' adapter unavailable on host '{host}'");
                        }
                        enrich_wasm_binary_spec(&mut variant_spec, &opts.work_dir)?;

                        trials_skipped += plan_trials_for_binary(
                            &TrialPlanCtx {
                                suite_id: &suite.suite_id,
                                selected_entries: &selected_entries,
                                transport_spec: &transport_spec,
                                test_specs: &test_specs,
                                threads_list: &threads_list,
                                worker_pool_list: &worker_pool_list,
                                warmup_iters,
                                min_samples,
                                filter_glob: opts.filter_glob.as_deref(),
                                host_env: &host_env,
                            },
                            &bin_label,
                            &variant_spec,
                            &mut planned,
                        )?;
                    }
                }

                let order = interleave_ab_indices(&planned, seed, |p| {
                    (
                        p.trial.test.test_id.clone(),
                        p.trial.input.input_id.clone(),
                        p.trial.execution.threads,
                        p.trial.binary.binary_id.clone(),
                    )
                });
                let corpus_root = opts.cache_dir.clone();
                for idx in order {
                    let p = &planned[idx];
                    let asset_path = corpus_root.join(&p.asset_rel_path);
                    let res = execute_trial_locally(
                        &run_id,
                        &p.trial,
                        &passes,
                        &asset_path,
                        &opts.work_dir,
                        &protocol_ov,
                        seed,
                    )?;
                    record_dimensions(
                        &p.trial,
                        &mut emitted_hosts,
                        &mut emitted_binaries,
                        &mut emitted_inputs,
                        &mut emitted_tests,
                    )?;
                    emitted_trials.push(p.trial.clone());
                    all_results.push(res);
                }
            } else {
                // Remote SSH worker execution via JSONL stdio
                let batch = run_suite_over_ssh_worker(SshWorkerRunReq {
                    host,
                    remote_work_dir: &opts.remote_work_dir,
                    run_id: &run_id,
                    suite: &suite,
                    selected_entries: &selected_entries,
                    baseline_map: &baseline_map,
                    transport_spec: &transport_spec,
                    test_specs: &test_specs,
                    threads_list: &threads_list,
                    warmup_iters,
                    min_samples,
                    passes: &passes,
                    protocol_ov: &protocol_ov,
                    seed,
                    filter_glob: opts.filter_glob.as_deref(),
                    allow_missing_binaries: opts.allow_missing_binaries,
                })?;
                let h_sha = batch.host_env.canonical_sha256()?;
                emitted_hosts.insert(h_sha, batch.host_env);
                for b in batch.skipped {
                    skipped_binaries.insert(b);
                }
                for t in batch.trials {
                    record_dimensions(
                        &t,
                        &mut emitted_hosts,
                        &mut emitted_binaries,
                        &mut emitted_inputs,
                        &mut emitted_tests,
                    )?;
                    emitted_trials.push(t);
                }
                all_results.extend(batch.results);
            }
        }
        (suite.suite_id, suite.inputs.corpus_slice, protocol_ov)
    } else {
        // Explicit TrialSpec JSON / JSONL file
        let trials = load_explicit_trials(&raw)?;
        let protocol_ov = ProtocolOverrides::default();
        let corpus_root = opts.cache_dir.clone();

        for host in &hosts {
            if is_local_host(host) {
                let _lock = WorkerHostLock::acquire(&opts.work_dir)?;
                let order = interleave_ab_indices(&trials, seed, |t| {
                    (
                        t.test.test_id.clone(),
                        t.input.input_id.clone(),
                        t.execution.threads,
                        t.binary.binary_id.clone(),
                    )
                });
                for idx in order {
                    let trial = &trials[idx];
                    if let Some(tf) = opts.tier_filter
                        && trial.test.tier != tf
                    {
                        trials_skipped += 1;
                        continue;
                    }
                    if let Some(ref pat) = opts.filter_glob
                        && !glob_match(pat, &trial.trial_id)
                    {
                        trials_skipped += 1;
                        continue;
                    }
                    let asset_path = resolve_explicit_asset_path(
                        &corpus_root,
                        &trial.input.assets[0].asset_id,
                        &trial.input.assets[0].sha256,
                    )?;
                    let res = execute_trial_locally(
                        &run_id,
                        trial,
                        &passes,
                        &asset_path,
                        &opts.work_dir,
                        &protocol_ov,
                        seed,
                    )?;
                    record_dimensions(
                        trial,
                        &mut emitted_hosts,
                        &mut emitted_binaries,
                        &mut emitted_inputs,
                        &mut emitted_tests,
                    )?;
                    emitted_trials.push(trial.clone());
                    all_results.push(res);
                }
            } else {
                let session = SshWorkerSession::open(host, &opts.remote_work_dir)?;
                let mut planned = Vec::new();
                for trial in &trials {
                    if let Some(tf) = opts.tier_filter
                        && trial.test.tier != tf
                    {
                        trials_skipped += 1;
                        continue;
                    }
                    if let Some(ref pat) = opts.filter_glob
                        && !glob_match(pat, &trial.trial_id)
                    {
                        trials_skipped += 1;
                        continue;
                    }
                    let remote_trial = TrialSpec::build(
                        trial.trial_id.clone(),
                        trial.binary.clone(),
                        trial.input.clone(),
                        trial.test.clone(),
                        session.host_env.clone(),
                        trial.execution.clone(),
                    )?;
                    planned.push(PlannedTrial {
                        asset_rel_path: format!("cas/{}", remote_trial.input.assets[0].sha256),
                        trial: remote_trial,
                    });
                }
                let batch = session.run_planned(
                    &run_id,
                    &planned,
                    &passes,
                    &protocol_ov,
                    seed,
                    opts.allow_missing_binaries,
                )?;
                let h_sha = batch.host_env.canonical_sha256()?;
                emitted_hosts.insert(h_sha, batch.host_env);
                for b in batch.skipped {
                    skipped_binaries.insert(b);
                }
                for t in batch.trials {
                    record_dimensions(
                        &t,
                        &mut emitted_hosts,
                        &mut emitted_binaries,
                        &mut emitted_inputs,
                        &mut emitted_tests,
                    )?;
                    emitted_trials.push(t);
                }
                all_results.extend(batch.results);
            }
        }
        let sid = trials
            .first()
            .map_or_else(|| "explicit_trials".to_string(), |t| t.test.test_id.clone());
        let slice = trials
            .first()
            .map_or(CorpusSlice::CiFast, |t| t.input.corpus_slice);
        (sid, slice, protocol_ov)
    };
    let _ = protocol_overrides;

    let finished_at_utc = Utc::now().to_rfc3339();
    let run_meta = RunMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        run_id: run_id.clone(),
        started_at_utc,
        finished_at_utc: Some(finished_at_utc),
        git_sha,
        suite_id: suite_id.clone(),
        corpus_slice,
        notes: None,
    };
    run_meta.validate()?;

    let mut records = Vec::new();
    for h in emitted_hosts.into_values() {
        records.push(BenchRecord::HostEnv(Box::new(h)));
    }
    for b in emitted_binaries.into_values() {
        records.push(BenchRecord::Binary(Box::new(b)));
    }
    for i in emitted_inputs.into_values() {
        records.push(BenchRecord::Input(Box::new(i)));
    }
    for t in emitted_tests.into_values() {
        records.push(BenchRecord::Test(Box::new(t)));
    }
    records.push(BenchRecord::Run(Box::new(run_meta)));
    for tr in &emitted_trials {
        records.push(BenchRecord::Trial(Box::new(tr.clone())));
    }
    for res in &all_results {
        records.push(BenchRecord::Result(Box::new(res.clone())));
    }

    if let Some(ref out_p) = opts.out_path {
        write_records_jsonl(out_p, &records)?;
        if let Some(ref db_p) = opts.db_path {
            ingest_paths(std::slice::from_ref(out_p), db_p, Some(&run_id))?;
        }
    } else if let Some(ref db_p) = opts.db_path {
        let tmp = tempfile::Builder::new().suffix(".jsonl").tempfile()?;
        write_records_jsonl(tmp.path(), &records)?;
        ingest_paths(&[tmp.path().to_path_buf()], db_p, Some(&run_id))?;
    }

    let valid_count = all_results.iter().filter(|r| r.valid_for_ranking).count();
    Ok(RunSummary {
        status: "ok".to_string(),
        run_id,
        suite_id,
        trials_executed: all_results.len(),
        trials_skipped,
        results_valid_for_ranking: valid_count,
        out_path: opts
            .out_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        db_path: opts
            .db_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        hosts,
        passes,
        skipped_binaries: skipped_binaries.into_iter().collect(),
        results: all_results,
    })
}

struct SshWorkerRunReq<'a> {
    host: &'a str,
    remote_work_dir: &'a Path,
    run_id: &'a str,
    suite: &'a SuiteFile,
    selected_entries: &'a [CorpusAssetEntry],
    baseline_map: &'a BTreeMap<String, BinarySpec>,
    transport_spec: &'a TransportSpec,
    test_specs: &'a [ExpandedTestSpec],
    threads_list: &'a [u32],
    warmup_iters: u32,
    min_samples: u32,
    passes: &'a [BenchPass],
    protocol_ov: &'a ProtocolOverrides,
    seed: u64,
    filter_glob: Option<&'a str>,
    allow_missing_binaries: bool,
}

struct SshWorkerBatch {
    host_env: HostEnvSpec,
    results: Vec<ResultsSpec>,
    trials: Vec<TrialSpec>,
    skipped: Vec<String>,
}

struct SshChildGuard(Option<Child>);

impl Drop for SshChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn spawn_bounded_stderr_reader(
    stderr: Option<ChildStderr>,
) -> Option<std::thread::JoinHandle<String>> {
    let mut err = stderr?;
    Some(std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut acc = Vec::new();
        loop {
            match err.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let rem = 4096usize.saturating_sub(acc.len());
                    if rem > 0 {
                        acc.extend_from_slice(&buf[..n.min(rem)]);
                    }
                }
            }
        }
        String::from_utf8_lossy(&acc).trim().to_string()
    }))
}

fn build_remote_worker_command(remote_work_dir: &Path) -> String {
    let remote_dir_q = posix_shell_quote(&remote_work_dir.to_string_lossy());
    format!(
        "if [ -x {remote_dir_q}/bin/libimg-bench ]; then exec {remote_dir_q}/bin/libimg-bench worker --stdio --work-dir {remote_dir_q}; \
         elif [ -x {remote_dir_q}/bundle/bin/libimg-bench ]; then exec {remote_dir_q}/bundle/bin/libimg-bench worker --stdio --work-dir {remote_dir_q}; \
         elif [ -x \"$HOME/.cargo/bin/libimg-bench\" ]; then exec \"$HOME/.cargo/bin/libimg-bench\" worker --stdio --work-dir {remote_dir_q}; \
         else exec libimg-bench worker --stdio --work-dir {remote_dir_q}; fi"
    )
}

struct SshWorkerSession {
    guard: SshChildGuard,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_handle: Option<std::thread::JoinHandle<String>>,
    host_env: HostEnvSpec,
}

impl SshWorkerSession {
    fn open(host: &str, remote_work_dir: &Path) -> Result<Self> {
        let raw_target = host.strip_prefix("ssh://").unwrap_or(host);
        let ssh_target = validate_ssh_target(raw_target)?;
        let remote_cmd = build_remote_worker_command(remote_work_dir);

        let mut child = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ConnectTimeout=10",
                "--",
                ssh_target,
                &remote_cmd,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawning ssh worker on {ssh_target}"))?;

        let mut stdin = BufWriter::new(child.stdin.take().context("missing ssh worker stdin")?);
        let mut stdout = BufReader::new(child.stdout.take().context("missing ssh worker stdout")?);
        let mut stderr_handle = spawn_bounded_stderr_reader(child.stderr.take());
        let mut guard = SshChildGuard(Some(child));

        send_worker_req(&mut stdin, &WorkerRequest::ProbeHost)?;
        let host_env = match read_worker_event(&mut stdout) {
            Ok(WorkerEvent::HostProbed { host_env, .. }) => *host_env,
            Ok(other) => bail!("expected HostProbed from remote worker, got {other:?}"),
            Err(e) => {
                if let Some(mut c) = guard.0.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                let stderr_msg = stderr_handle
                    .take()
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                if stderr_msg.is_empty() {
                    return Err(e);
                }
                bail!("{e:#}; remote stderr: {stderr_msg}");
            }
        };

        Ok(Self {
            guard,
            stdin,
            stdout,
            stderr_handle,
            host_env,
        })
    }

    fn run_planned(
        mut self,
        run_id: &str,
        planned: &[PlannedTrial],
        passes: &[BenchPass],
        protocol_ov: &ProtocolOverrides,
        seed: u64,
        allow_missing_binaries: bool,
    ) -> Result<SshWorkerBatch> {
        let order = interleave_ab_indices(planned, seed, |p| {
            (
                p.trial.test.test_id.clone(),
                p.trial.input.input_id.clone(),
                p.trial.execution.threads,
                p.trial.binary.binary_id.clone(),
            )
        });

        let mut results = Vec::new();
        let mut trials = Vec::new();
        let mut skipped = Vec::new();
        for idx in order {
            let p = &planned[idx];
            send_worker_req(
                &mut self.stdin,
                &WorkerRequest::ExecuteTrial {
                    run_id: run_id.to_string(),
                    trial: Box::new(p.trial.clone()),
                    passes: passes.to_vec(),
                    asset_rel_path: p.asset_rel_path.clone(),
                    protocol: protocol_ov.clone(),
                    seed,
                },
            )?;
            loop {
                let ev = match read_worker_event(&mut self.stdout) {
                    Ok(ev) => ev,
                    Err(e) => {
                        if let Some(mut c) = self.guard.0.take() {
                            let _ = c.kill();
                            let _ = c.wait();
                        }
                        let stderr_msg = self
                            .stderr_handle
                            .take()
                            .and_then(|h| h.join().ok())
                            .unwrap_or_default();
                        if stderr_msg.is_empty() {
                            return Err(e);
                        }
                        bail!("{e:#}; remote stderr: {stderr_msg}");
                    }
                };
                match ev {
                    WorkerEvent::TrialStarted { .. } => continue,
                    WorkerEvent::TrialResult { result } => {
                        result.validate()?;
                        trials.push(p.trial.clone());
                        results.push(*result);
                        break;
                    }
                    WorkerEvent::TrialError { trial_id, error } => {
                        if allow_missing_binaries && error.contains("is not available on this host")
                        {
                            skipped.push(p.trial.binary.binary_id.clone());
                            break;
                        }
                        bail!("remote trial '{trial_id}' failed: {error}");
                    }
                    other => bail!("unexpected worker event: {other:?}"),
                }
            }
        }

        send_worker_req(&mut self.stdin, &WorkerRequest::Shutdown)?;
        if let Some(mut child) = self.guard.0.take() {
            let status = child.wait()?;
            let stderr_msg = self
                .stderr_handle
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            if !status.success() {
                bail!("remote ssh worker exited with {status}: {stderr_msg}");
            }
        }
        Ok(SshWorkerBatch {
            host_env: self.host_env,
            results,
            trials,
            skipped,
        })
    }
}

fn run_suite_over_ssh_worker(req: SshWorkerRunReq<'_>) -> Result<SshWorkerBatch> {
    let SshWorkerRunReq {
        host,
        remote_work_dir,
        run_id,
        suite,
        selected_entries,
        baseline_map,
        transport_spec,
        test_specs,
        threads_list,
        warmup_iters,
        min_samples,
        passes,
        protocol_ov,
        seed,
        filter_glob,
        allow_missing_binaries,
    } = req;
    let session = SshWorkerSession::open(host, remote_work_dir)?;

    let mut planned = Vec::new();
    let mut skipped = Vec::new();
    let worker_pool_list = if suite.matrix.worker_pool_m.is_empty() {
        vec![1]
    } else {
        suite.matrix.worker_pool_m.clone()
    };
    let plan_ctx = TrialPlanCtx {
        suite_id: &suite.suite_id,
        selected_entries,
        transport_spec,
        test_specs,
        threads_list,
        worker_pool_list: &worker_pool_list,
        warmup_iters,
        min_samples,
        filter_glob,
        host_env: &session.host_env,
    };
    for bin_id in &suite.matrix.binaries {
        let Some(bin_spec) = baseline_map.get(bin_id) else {
            if allow_missing_binaries {
                skipped.push(bin_id.clone());
                continue;
            }
            bail!("binary '{bin_id}' not found in baseline manifests");
        };
        for (variant_spec, backend_suffix) in
            expand_binary_for_suite_backends(bin_spec, &suite.matrix.backends)
        {
            let bin_label = match backend_suffix {
                Some(sfx) => format!("{bin_id}_{sfx}"),
                None => bin_id.clone(),
            };
            let _skipped =
                plan_trials_for_binary(&plan_ctx, &bin_label, &variant_spec, &mut planned)?;
        }
    }

    let mut batch = session.run_planned(
        run_id,
        &planned,
        passes,
        protocol_ov,
        seed,
        allow_missing_binaries,
    )?;
    batch.skipped.extend(skipped);
    Ok(batch)
}

fn send_worker_req<W: Write>(w: &mut W, req: &WorkerRequest) -> Result<()> {
    serde_json::to_writer(&mut *w, req)?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}

fn read_worker_event<R: BufRead>(r: &mut R) -> Result<WorkerEvent> {
    let mut line = String::new();
    let n = r.read_line(&mut line)?;
    if n == 0 {
        bail!("unexpected EOF from remote worker stdout");
    }
    serde_json::from_str(line.trim()).context("parsing WorkerEvent JSON from remote worker")
}

fn write_records_jsonl(path: &Path, records: &[BenchRecord]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::new(f);
    for rec in records {
        serde_json::to_writer(&mut w, rec)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    Ok(())
}

fn record_dimensions(
    trial: &TrialSpec,
    hosts: &mut BTreeMap<String, HostEnvSpec>,
    binaries: &mut BTreeMap<String, BinarySpec>,
    inputs: &mut BTreeMap<String, libimg_bench_schema::InputSpec>,
    tests: &mut BTreeMap<String, TestSpec>,
) -> Result<()> {
    hosts.insert(trial.host_env_sha256.clone(), trial.host_env.clone());
    binaries.insert(trial.binary_spec_sha256.clone(), trial.binary.clone());
    inputs.insert(trial.input_spec_sha256.clone(), trial.input.clone());
    tests.insert(trial.test_spec_sha256.clone(), trial.test.clone());
    Ok(())
}

fn is_local_host(target: &str) -> bool {
    let t = target.trim();
    t.is_empty() || t.eq_ignore_ascii_case("local") || t == "localhost"
}

fn select_suite_assets(
    manifest: &CorpusManifest,
    suite: &SuiteFile,
) -> Result<Vec<CorpusAssetEntry>> {
    if !suite.inputs.assets.is_empty() {
        let wanted: BTreeSet<&str> = suite.inputs.assets.iter().map(String::as_str).collect();
        let selected: Vec<CorpusAssetEntry> = manifest
            .assets
            .iter()
            .filter(|a| wanted.contains(a.asset_id.as_str()))
            .cloned()
            .collect();
        if selected.is_empty() {
            bail!("suite inputs.assets matched zero entries in corpus manifest");
        }
        return Ok(selected);
    }
    let selected: Vec<CorpusAssetEntry> = manifest
        .assets
        .iter()
        .filter(|a| a.slice == suite.inputs.corpus_slice)
        .cloned()
        .collect();
    if selected.is_empty() {
        bail!("suite corpus_slice matched zero entries");
    }
    Ok(selected)
}

fn load_binary_specs(
    paths: &[PathBuf],
    anchor_file: Option<&Path>,
) -> Result<BTreeMap<String, BinarySpec>> {
    let mut map = BTreeMap::new();
    // Always register built-in reference oracle target for self-tests and baseline verification.
    let ref_bin = reference_binary_spec();
    map.insert(ref_bin.binary_id.clone(), ref_bin);

    let effective_paths = if paths.is_empty() {
        let default_dir = PathBuf::from("configs/bench/baselines");
        if default_dir.is_dir() {
            vec![default_dir]
        } else if let Some(anchor) = anchor_file {
            let mut found = Vec::new();
            for anc in anchor.ancestors() {
                let cand = anc.join("configs/bench/baselines");
                if cand.is_dir() {
                    found.push(cand);
                    break;
                }
            }
            found
        } else {
            Vec::new()
        }
    } else {
        paths.to_vec()
    };

    for p in effective_paths {
        if p.is_dir() {
            let mut entries: Vec<_> = fs::read_dir(&p)?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|x| x.extension().is_some_and(|e| e == "toml"))
                .collect();
            entries.sort();
            for file in entries {
                let raw = fs::read_to_string(&file)?;
                let m = BaselineManifest::from_toml_str(&raw)
                    .with_context(|| format!("loading baseline manifest {}", file.display()))?;
                for b in m.binaries {
                    map.insert(b.binary_id.clone(), b);
                }
            }
        } else if p.is_file() {
            let raw = fs::read_to_string(&p)?;
            let m = BaselineManifest::from_toml_str(&raw)
                .with_context(|| format!("loading baseline manifest {}", p.display()))?;
            for b in m.binaries {
                map.insert(b.binary_id.clone(), b);
            }
        }
    }
    Ok(map)
}

pub fn reference_binary_spec() -> BinarySpec {
    BinarySpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        binary_id: "libimg-bench-ref".to_string(),
        library_name: "libimg-bench-ref".to_string(),
        version_or_commit: env!("CARGO_PKG_VERSION").to_string(),
        license: "MIT OR Apache-2.0".to_string(),
        unsafe_tier: UnsafeTier::ForbidUnsafe,
        fairness_tier: FairnessTier::PureSafe,
        build: BuildProvenance {
            compiler: "rustc 1.93.0".to_string(),
            opt_level: "3".to_string(),
            lto: "thin".to_string(),
            codegen_units: Some(1),
            target_cpu: std::env::consts::ARCH.to_string(),
            pgo: None,
            allocator: "system".to_string(),
            linked_deps: vec![],
            wasm_artifact: None,
            git_commit: None,
            git_dirty: None,
            target_triple: None,
            rustflags: None,
            cflags: None,
            cxxflags: None,
            features: vec![],
            binary_sha256: None,
            build_timestamp_utc: None,
        },
        runtime_tuning: BTreeMap::new(),
        invocation_args: vec![],
        env_overrides: BTreeMap::new(),
    }
}

fn build_transport_spec(raw: &BTreeMap<String, serde_json::Value>) -> Result<TransportSpec> {
    let profile = match raw
        .get("profile")
        .and_then(|v| v.as_str())
        .unwrap_or("T_mem")
    {
        "T_mem" => TransportProfile::TMem,
        "T_warm_fs" => TransportProfile::TWarmFs,
        "T_cold_ooc" => TransportProfile::TColdOoc,
        "T_stream" => TransportProfile::TStream,
        "T_range_http" => TransportProfile::TRangeHttp,
        other => bail!("unsupported transport.profile '{other}'"),
    };
    Ok(TransportSpec {
        profile,
        api: raw
            .get("api")
            .and_then(|v| v.as_str())
            .unwrap_or("slice")
            .to_string(),
        chunk_bytes: raw.get("chunk_bytes").and_then(|v| v.as_u64()),
        rtt_ms: raw.get("rtt_ms").and_then(|v| v.as_f64()).unwrap_or(0.0),
        bandwidth_mbps: raw.get("bandwidth_mbps").and_then(|v| v.as_f64()),
        coalesce_max_gap_bytes: raw
            .get("coalesce_max_gap_bytes")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        cold_evict: raw
            .get("cold_evict")
            .and_then(|v| v.as_bool())
            .unwrap_or(profile == TransportProfile::TColdOoc),
        verify_mincore_zero: raw
            .get("verify_mincore_zero")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        cgroup_memory_max_bytes: raw.get("cgroup_memory_max_bytes").and_then(|v| v.as_u64()),
    })
}

fn build_test_spec(st: &SuiteTest) -> Result<TestSpec> {
    let math_contract = MathContract {
        working_precision: st
            .math_contract
            .get("working_precision")
            .and_then(|v| v.as_str())
            .unwrap_or("f32")
            .to_string(),
        transfer_space: st
            .math_contract
            .get("transfer_space")
            .and_then(|v| v.as_str())
            .unwrap_or("encoded_srgb")
            .to_string(),
        alpha_mode: st
            .math_contract
            .get("alpha_mode")
            .and_then(|v| v.as_str())
            .unwrap_or("straight")
            .to_string(),
        filter: None,
        allow_shrink_on_load: st
            .math_contract
            .get("allow_shrink_on_load")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        allow_fast_dct_or_upsample: st
            .math_contract
            .get("allow_fast_dct_or_upsample")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
    };

    let mut nodes: Vec<DagNodeSpec> = Vec::new();
    let mut edges = Vec::new();
    for (idx, raw_node) in st.operation.nodes.iter().enumerate() {
        let id = raw_node
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("n{idx}"));
        let op = raw_node
            .get("op")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| "decode".to_string());
        let mut params = raw_node.clone();
        params.remove("id");
        params.remove("op");
        params.remove("in");
        if idx > 0 {
            edges.push([nodes[idx - 1].id.clone(), id.clone()]);
        }
        nodes.push(DagNodeSpec { id, op, params });
    }
    if nodes.is_empty() {
        nodes.push(DagNodeSpec {
            id: "n0".to_string(),
            op: "decode".to_string(),
            params: BTreeMap::new(),
        });
    }

    let oracle_class = st.oracle.class.unwrap_or(OracleClass::Class2);
    let metrics = if st.oracle.metrics.is_empty() {
        vec![match oracle_class {
            OracleClass::Class1 => "sha256".to_string(),
            OracleClass::Class2 => "max_abs_err".to_string(),
            OracleClass::Class3 => "de00_p95".to_string(),
            OracleClass::Class4 => "ssim".to_string(),
            OracleClass::Class5 => "max_rel_err".to_string(),
        }]
    } else {
        st.oracle.metrics.clone()
    };

    let sb = st.safety_budget.as_ref();
    let budget = ResourceBudget {
        max_live_bytes: sb
            .and_then(|m| m.get("max_live_bytes"))
            .and_then(|v| v.as_u64())
            .unwrap_or(128 * 1024 * 1024),
        max_total_bytes: sb
            .and_then(|m| m.get("max_total_bytes"))
            .and_then(|v| v.as_u64())
            .unwrap_or(512 * 1024 * 1024),
        max_bytes_read: sb
            .and_then(|m| m.get("max_bytes_read"))
            .and_then(|v| v.as_u64()),
        max_wall_ms: sb
            .and_then(|m| m.get("max_wall_ms"))
            .and_then(|v| v.as_u64())
            .unwrap_or(5000),
        max_scans: sb
            .and_then(|m| m.get("max_scans"))
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok()),
        max_frames: sb
            .and_then(|m| m.get("max_frames"))
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok()),
    };

    let spec = TestSpec {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        test_id: st.test_id.clone(),
        tier: st.tier,
        comparison_mode: st.comparison_mode,
        math_contract,
        operation: OperationSpec {
            kind: OperationKind::BuiltinDag,
            nodes,
            edges,
            compiled_kernel: None,
        },
        multi_rep: st.multi_rep.clone(),
        oracle: OracleSpec {
            class: oracle_class,
            metrics,
            thresholds: st.oracle.thresholds.clone(),
        },
        budget,
    };
    spec.validate()?;
    Ok(spec)
}

fn expand_test_specs(st: &SuiteTest, regimes: &[MultiRepRegime]) -> Result<Vec<ExpandedTestSpec>> {
    let base = build_test_spec(st)?;
    if regimes.is_empty() {
        return Ok(vec![ExpandedTestSpec {
            spec: base,
            regime_suffix: None,
        }]);
    }
    let (idle_gap_ms, dirty_frac) = base
        .multi_rep
        .as_ref()
        .map_or((None, None), |mr| (mr.idle_gap_ms, mr.dirty_frac));
    let mut out = Vec::with_capacity(regimes.len());
    for &regime in regimes {
        let mut spec = base.clone();
        spec.test_id = format!("{}.{}", base.test_id, regime.as_str());
        spec.multi_rep = Some(MultiRepSpec {
            regime,
            idle_gap_ms,
            dirty_frac,
        });
        spec.validate()?;
        out.push(ExpandedTestSpec {
            spec,
            regime_suffix: Some(regime),
        });
    }
    Ok(out)
}

fn load_explicit_trials(raw: &str) -> Result<Vec<TrialSpec>> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        if let Ok(list) = serde_json::from_str::<Vec<TrialSpec>>(trimmed) {
            return Ok(list);
        }
        if let Ok(one) = serde_json::from_str::<TrialSpec>(trimmed) {
            return Ok(vec![one]);
        }
    }
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let tr: TrialSpec = serde_json::from_str(t)
            .with_context(|| format!("parsing TrialSpec JSONL line {}", idx + 1))?;
        tr.validate()?;
        out.push(tr);
    }
    if out.is_empty() {
        bail!("no TrialSpec records found in explicit trials file");
    }
    Ok(out)
}

fn resolve_explicit_asset_path(
    corpus_root: &Path,
    asset_id: &str,
    sha256: &str,
) -> Result<PathBuf> {
    let direct = corpus_root.join(asset_id);
    if direct.is_file() {
        return Ok(direct);
    }
    let sha_p = corpus_root.join("sha256").join(sha256);
    if sha_p.is_file() {
        return Ok(sha_p);
    }
    let cas_p = corpus_root.join("cas").join(sha256);
    if cas_p.is_file() {
        return Ok(cas_p);
    }
    // Search procured manifest rel_paths if asset_id was passed
    let manifest_p = Path::new("configs/bench/corpus.lock.toml");
    if manifest_p.is_file() {
        let raw = fs::read_to_string(manifest_p)?;
        let m = CorpusManifest::from_toml_str(&raw)?;
        if let Some(entry) = m.assets.iter().find(|a| a.asset_id == asset_id) {
            let p = corpus_root.join(&entry.rel_path);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    bail!(
        "could not locate asset '{asset_id}' (sha256={sha256}) under {}",
        corpus_root.display()
    )
}

fn resolve_relative_to_ancestors(target: &Path, anchor_file: &Path) -> PathBuf {
    if target.is_file() {
        return target.to_path_buf();
    }
    if target.is_relative() {
        for anc in anchor_file.ancestors() {
            let cand = anc.join(target);
            if cand.is_file() {
                return cand;
            }
        }
    }
    target.to_path_buf()
}

fn current_git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn derive_seed(run_id: &str) -> u64 {
    let digest = Sha256::digest(run_id.as_bytes());
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Simple `*`-wildcard glob matcher for `--filter`.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return text.contains(pattern);
    }
    let mut pos = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 && !pattern.starts_with('*') {
            if !text.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if idx + 1 == parts.len() && !pattern.ends_with('*') {
            return text[pos..].ends_with(part);
        } else if let Some(found) = text[pos..].find(part) {
            pos += found + part.len();
        } else {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_match_supports_wildcards_and_substrings() {
        assert!(glob_match("ci_fast*", "ci_fast_smoke_v1__image-rs__syn"));
        assert!(glob_match("*image-rs*", "ci_fast_smoke_v1__image-rs__syn"));
        assert!(!glob_match("*zune*", "ci_fast_smoke_v1__image-rs__syn"));
        assert!(glob_match("*__t1", "a__b__t1"));
    }

    #[test]
    fn remote_worker_command_includes_synced_bundle_and_cargo_fallbacks() {
        let cmd = build_remote_worker_command(Path::new("/tmp/libimg bench"));
        assert!(cmd.contains("'/tmp/libimg bench'/bin/libimg-bench"));
        assert!(cmd.contains("'/tmp/libimg bench'/bundle/bin/libimg-bench"));
        assert!(cmd.contains("$HOME/.cargo/bin/libimg-bench"));
        assert!(cmd.contains("exec libimg-bench worker --stdio"));
    }

    #[test]
    fn explicit_trials_on_remote_host_routes_via_ssh_not_local() {
        let tmp = tempfile::TempDir::new().unwrap();
        let trials_file = tmp.path().join("explicit.json");
        let host_env = crate::doctor::probe_local_host(&crate::doctor::DoctorOptions {
            hosts: vec!["local".to_string()],
            bundle_prefix: PathBuf::from(crate::doctor::DEFAULT_BUNDLE_PREFIX),
            calibration: crate::doctor::CalibrationMode::Quick,
            baseline_paths: vec![],
        })
        .unwrap()
        .host_env;
        let trial = TrialSpec::build(
            "t_explicit_remote".to_string(),
            reference_binary_spec(),
            libimg_bench_schema::InputSpec {
                schema_version: SCHEMA_VERSION_V1.to_string(),
                input_id: "in".to_string(),
                corpus_slice: CorpusSlice::CiFast,
                size_class: libimg_bench_schema::SizeClass::S0,
                assets: vec![libimg_bench_schema::AssetSpec {
                    asset_id: "s".to_string(),
                    sha256: "a".repeat(64),
                    byte_len: 16,
                    format_family: "png".to_string(),
                    format_variant: "rgb8".to_string(),
                    bitstream_tier: libimg_bench_schema::BitstreamTier::A,
                    tile_grid: None,
                    width: 4,
                    height: 4,
                    frames: 1,
                    channels: 3,
                    sample_type: "u8".to_string(),
                    layout: "interleaved".to_string(),
                    alpha_mode: "none".to_string(),
                    color: libimg_bench_schema::ColorMetadata {
                        primaries: "srgb".to_string(),
                        transfer: "srgb".to_string(),
                        cicp: Some([1, 13, 0, 1]),
                        icc_sha256: None,
                        has_gain_map: false,
                    },
                    cfa_pattern: None,
                    theoretical_min_bytes_for_op: 1,
                    derived_from: None,
                }],
                bomb_class: None,
                transport: TransportSpec {
                    profile: TransportProfile::TMem,
                    api: "memory_slice".to_string(),
                    chunk_bytes: None,
                    rtt_ms: 0.0,
                    bandwidth_mbps: None,
                    coalesce_max_gap_bytes: 0,
                    cold_evict: false,
                    verify_mincore_zero: false,
                    cgroup_memory_max_bytes: None,
                },
                mask: None,
            },
            TestSpec {
                schema_version: SCHEMA_VERSION_V1.to_string(),
                test_id: "t".to_string(),
                tier: BenchTier::MicroKernel,
                comparison_mode: ComparisonMode::KernelEquivalent,
                math_contract: MathContract {
                    working_precision: "u8".to_string(),
                    transfer_space: "encoded_srgb".to_string(),
                    alpha_mode: "none".to_string(),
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
                    edges: vec![],
                    compiled_kernel: None,
                },
                multi_rep: None,
                oracle: OracleSpec {
                    class: OracleClass::Class1,
                    metrics: vec!["exact_bit_mismatches".to_string()],
                    thresholds: BTreeMap::new(),
                },
                budget: ResourceBudget {
                    max_live_bytes: 64 * 1024 * 1024,
                    max_total_bytes: 128 * 1024 * 1024,
                    max_bytes_read: None,
                    max_wall_ms: 5000,
                    max_scans: None,
                    max_frames: None,
                },
            },
            host_env,
            ExecutionConfig {
                threads: 1,
                worker_pool_m: 1,
                inner_threads_n: 1,
                warmup_iters: 1,
                min_samples: 3,
                target_rel_ci_pct: 5.0,
                max_wall_s: 5.0,
                cpu_pinning: "none".to_string(),
                interleave_order: "seeded_ab".to_string(),
                cache_policy: CachePolicy {
                    op_cache_bytes: 0,
                    tile_cache_bytes: 0,
                    rep_cache_multiple: None,
                },
            },
        )
        .unwrap();
        std::fs::write(&trials_file, serde_json::to_string(&trial).unwrap()).unwrap();

        let err = execute_run(&RunOptions {
            trials_path: trials_file,
            hosts: vec!["ssh://nonexistent-r1-test.invalid".to_string()],
            passes: vec!["timing".to_string()],
            baselines_paths: vec![],
            cache_dir: tmp.path().to_path_buf(),
            work_dir: tmp.path().to_path_buf(),
            remote_work_dir: PathBuf::from("/tmp/remote-r1"),
            tier_filter: None,
            filter_glob: None,
            allow_missing_binaries: false,
            out_path: None,
            db_path: None,
            seed: Some(1),
        })
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unexpected EOF")
                || msg.contains("spawning ssh worker")
                || msg.contains("nonexistent-r1-test"),
            "expected SSH failure rather than local fallback, got: {msg}"
        );
    }

    #[test]
    fn suite_multi_rep_parses_expands_and_rejects_invalid_configs() {
        let toml_raw = r#"
schema_version = "libimg.bench.suite.v1"
suite_id = "mr_suite"

[inputs]
manifest = "configs/bench/corpus.lock.toml"
corpus_slice = "ci_fast"
assets = ["syn_s1_uialpha_png"]

[test]
test_id = "t2.mr"
tier = "pipeline"
comparison_mode = "task_equivalent"
multi_rep = { regime = "R0", idle_gap_ms = 500, dirty_frac = 0.01 }

[[test.operation.nodes]]
id = "n0"
op = "multi_rep"

[matrix]
binaries = ["libimg-safe"]
inner_threads_n = [1]
multi_rep_regimes = ["R0", "R1", "R2", "R3", "R4", "R5"]
"#;
        let suite = SuiteFile::from_toml_str(toml_raw).unwrap();
        let expanded = expand_test_specs(&suite.test, &suite.matrix.multi_rep_regimes).unwrap();
        assert_eq!(expanded.len(), 6);
        let mut test_ids = BTreeSet::new();
        let mut trial_ids = BTreeSet::new();
        let mut digests = BTreeSet::new();
        for (item, expected) in expanded.iter().zip([
            MultiRepRegime::R0,
            MultiRepRegime::R1,
            MultiRepRegime::R2,
            MultiRepRegime::R3,
            MultiRepRegime::R4,
            MultiRepRegime::R5,
        ]) {
            assert_eq!(item.spec.test_id, format!("t2.mr.{}", expected.as_str()));
            assert_eq!(item.regime_suffix, Some(expected));
            assert_eq!(
                item.spec.multi_rep,
                Some(MultiRepSpec {
                    regime: expected,
                    idle_gap_ms: Some(500),
                    dirty_frac: Some(0.01),
                })
            );
            assert!(test_ids.insert(item.spec.test_id.clone()));
            assert!(digests.insert(item.spec.canonical_sha256().unwrap()));
            let tid = format_suite_trial_id(
                &suite.suite_id,
                "libimg-safe",
                "syn_s1_uialpha_png",
                item.regime_suffix,
                1,
                1,
                false,
            );
            assert_eq!(
                tid,
                format!(
                    "mr_suite__libimg-safe__syn_s1_uialpha_png__{}__t1",
                    expected.as_str()
                )
            );
            assert!(trial_ids.insert(tid));
        }

        // Empty multi_rep_regimes preserves legacy test_id and trial_id format.
        let single = expand_test_specs(&suite.test, &[]).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].spec.test_id, "t2.mr");
        assert_eq!(single[0].regime_suffix, None);
        assert_eq!(
            format_suite_trial_id("s", "b", "a", None, 2, 4, true),
            "s__b__a__t2__m4"
        );
        assert_eq!(
            format_suite_trial_id("s", "b", "a", Some(MultiRepRegime::R3), 2, 4, true),
            "s__b__a__R3__t2__m4"
        );

        // Duplicate regime rejected.
        let dup = toml_raw.replace(
            r#"["R0", "R1", "R2", "R3", "R4", "R5"]"#,
            r#"["R0", "R1", "R0"]"#,
        );
        assert!(SuiteFile::from_toml_str(&dup).is_err());

        // Out-of-range and non-finite dirty_frac rejected.
        for bad in ["-0.1", "1.01", "nan", "inf"] {
            let bad_toml = toml_raw.replace("dirty_frac = 0.01", &format!("dirty_frac = {bad}"));
            assert!(
                SuiteFile::from_toml_str(&bad_toml).is_err(),
                "expected dirty_frac={bad} to fail"
            );
        }
    }
}
