use crate::report::{
    GateVerdict, HypothesisGateResult, LeaderboardRow, ParetoRow, RegressionRow, ReportOptions,
    ReportView, SafetyRow, SqlCorpusRateRow, StratumRateRow, WasmBundleRow, build_report_from_db,
};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use libimg_bench_schema::{
    BinarySpec, EnergyMetrics, ExecutionConfig, FidelityMetrics, HostEnvSpec, InputSpec,
    MemoryMetrics, MultiRepMetrics, ResultsSpec, RunMetadata, SanitizerMode, SparseMaskMetrics,
    TelemetryDb, TestSpec, ThroughputMetrics, TimingMetrics, TransportMetrics, TrialSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use tiny_http::{Header, Method, Response, Server, StatusCode};

pub const DASHBOARD_SCHEMA_VERSION: &str = "libimg.bench.dashboard.v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DashboardExportOptions {
    pub db_path: PathBuf,
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DashboardExportSummary {
    pub out_dir: PathBuf,
    pub db_path: PathBuf,
    pub run_count: usize,
    pub trial_count: usize,
    pub leaderboard_count: usize,
    pub safety_row_count: usize,
    pub hypothesis_gate_count: usize,
    #[serde(default)]
    pub sota_row_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardOverview {
    pub run_count: usize,
    pub host_count: usize,
    pub binary_count: usize,
    pub input_count: usize,
    pub test_count: usize,
    pub trial_count: usize,
    pub valid_for_ranking_count: usize,
    pub leaderboard_count: usize,
    pub safety_row_count: usize,
    pub safety_pass_count: usize,
    pub gates_passed: usize,
    pub gates_failed: usize,
    pub gates_insufficient_data: usize,
    pub latest_run_id: Option<String>,
    pub latest_git_sha: Option<String>,
    #[serde(default)]
    pub sota_row_count: usize,
    #[serde(default)]
    pub sota_category_count: usize,
    #[serde(default)]
    pub latest_sota_run_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardHostEnv {
    pub host_env_sha256: String,
    #[serde(flatten)]
    pub spec: HostEnvSpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardBinary {
    pub binary_spec_sha256: String,
    #[serde(flatten)]
    pub spec: BinarySpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardInput {
    pub input_spec_sha256: String,
    #[serde(flatten)]
    pub spec: InputSpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardTest {
    pub test_spec_sha256: String,
    #[serde(flatten)]
    pub spec: TestSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialSafetySummary {
    pub budget_honored: bool,
    pub leaked_bytes: u64,
    pub crash_or_ub: bool,
    pub abort_latency_ns: Option<u64>,
    pub abort_peak_bytes: Option<u64>,
    pub sanitizer_mode: SanitizerMode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardTrialRecord {
    pub result_id: i64,
    pub run_id: String,
    pub trial_spec_sha256: String,
    pub trial_id: String,
    pub binary_spec_sha256: String,
    pub input_spec_sha256: String,
    pub test_spec_sha256: String,
    pub host_env_sha256: String,
    pub trial_date_utc: String,
    pub started_at_utc: String,
    pub finished_at_utc: String,
    // Denormalized join / pairwise-comparison stratum keys
    pub binary_id: String,
    pub library_name: String,
    pub version_or_commit: String,
    pub unsafe_tier: String,
    pub fairness_tier: String,
    pub machine_id: String,
    pub os: String,
    pub arch: String,
    pub input_id: String,
    pub corpus_slice: String,
    pub bomb_class: Option<String>,
    pub size_class: String,
    pub format_family: String,
    pub format_variant: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub channels: u32,
    pub sample_type: String,
    pub byte_len: u64,
    pub transport_profile: String,
    pub test_id: String,
    pub tier: String,
    pub comparison_mode: String,
    pub oracle_class: String,
    pub threads: u32,
    pub worker_pool_m: u32,
    pub inner_threads_n: u32,
    pub execution: ExecutionConfig,
    // Thermal & validity guards
    pub pre_temp_c: Option<f64>,
    pub post_temp_c: Option<f64>,
    pub pre_freq_mhz: Option<f64>,
    pub post_freq_mhz: Option<f64>,
    pub temp_drift_ok: bool,
    pub pitfall_guards_passed: Vec<String>,
    pub valid_for_ranking: bool,
    pub invalid_reason: Option<String>,
    // Metrics groups
    pub safety: TrialSafetySummary,
    pub timing: TimingMetrics,
    pub throughput: ThroughputMetrics,
    pub logical_gb_s: f64,
    pub memory: MemoryMetrics,
    pub energy: Option<EnergyMetrics>,
    pub fidelity: FidelityMetrics,
    pub transport: TransportMetrics,
    pub multi_rep: Option<MultiRepMetrics>,
    pub sparse_mask: Option<SparseMaskMetrics>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DashboardFacets {
    pub tiers: Vec<String>,
    pub comparison_modes: Vec<String>,
    pub hosts: Vec<String>,
    pub libraries: Vec<String>,
    pub unsafe_policies: Vec<String>,
    pub fairness_modes: Vec<String>,
    pub formats: Vec<String>,
    pub size_classes: Vec<String>,
    pub transports: Vec<String>,
    pub threads: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardSotaRow {
    pub sota_id: i64,
    pub run_id: String,
    pub git_sha: String,
    pub suite_id: String,
    pub host_env_sha256: String,
    pub machine_id: String,
    pub os: String,
    pub arch: String,
    pub cpu_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_memory: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unified_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_apple_gpu: Option<bool>,
    pub recorded_at_utc: String,
    pub category: String,
    pub workload_id: String,
    pub input_id: String,
    pub format_family: String,
    pub format_variant: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub input_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_sha256: Option<String>,
    pub engine_id: String,
    pub engine_label: String,
    pub engine_version: String,
    pub is_libimg: bool,
    pub unsafe_tier: String,
    pub methodology: String,
    pub threads: u32,
    pub runs: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mad_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_time_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src_mp_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_cap_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h2d_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d2h_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_inner_px: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_halo_px: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_max_err: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_raw_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_brotli_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wasm_cap_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cases_passed: Option<u32>,
    pub parity_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_mismatches: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_abs_err: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psnr_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stripe_psnr_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fc_rms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de00_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub de00_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hl_rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DashboardSotaFacets {
    pub categories: Vec<String>,
    pub formats: Vec<String>,
    pub vendors: Vec<String>,
    pub threads: Vec<u32>,
    pub hosts: Vec<String>,
    pub runs: Vec<String>,
    pub commits: Vec<String>,
    pub engines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardPayload {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub db_path: String,
    pub overview: DashboardOverview,
    pub runs: Vec<RunMetadata>,
    pub host_envs: Vec<DashboardHostEnv>,
    pub binaries: Vec<DashboardBinary>,
    pub inputs: Vec<DashboardInput>,
    pub tests: Vec<DashboardTest>,
    pub trials: Vec<DashboardTrialRecord>,
    pub leaderboard: Vec<LeaderboardRow>,
    pub corpus_rates: Vec<SqlCorpusRateRow>,
    pub stratum_rates: Vec<StratumRateRow>,
    pub pareto_slices: Vec<ParetoRow>,
    pub regression_series: Vec<RegressionRow>,
    pub wasm_bundles: Vec<WasmBundleRow>,
    pub safety_rows: Vec<SafetyRow>,
    pub hypothesis_gates: Vec<HypothesisGateResult>,
    pub facets: DashboardFacets,
    #[serde(default)]
    pub sota_results: Vec<DashboardSotaRow>,
    #[serde(default)]
    pub sota_facets: DashboardSotaFacets,
}

/// Open `--db` strictly read-only (`SQLITE_OPEN_READ_ONLY`, zero `-wal`/`-shm` sidecars) and build `DashboardPayload`.
pub fn build_dashboard_payload(db_path: &Path) -> Result<DashboardPayload> {
    if !db_path.is_file() {
        bail!(
            "SQLite telemetry database not found at {}",
            db_path.display()
        );
    }
    let db = TelemetryDb::open_read_only(db_path)
        .with_context(|| format!("opening read-only SQLite DB {}", db_path.display()))?;
    build_dashboard_payload_from_db(&db, &db_path.display().to_string())
}

pub fn build_dashboard_payload_from_db(
    db: &TelemetryDb,
    db_path_label: &str,
) -> Result<DashboardPayload> {
    let report_opts = ReportOptions {
        db_path: None,
        jsonl_inputs: Vec::new(),
        view: ReportView::All,
        baseline: Some("image-rs-0.25".to_string()),
        check_hypotheses: true,
        ..Default::default()
    };
    let report = build_report_from_db(db, &report_opts)?;

    let runs = query_runs(db)?;
    let host_envs = query_host_envs(db)?;
    let binaries = query_binaries(db)?;
    let inputs = query_inputs(db)?;
    let tests = query_tests(db)?;
    let trials = query_trials(db)?;
    let facets = collect_facets(&trials);
    let sota_results = query_sota_results(db)?;
    let sota_facets = collect_sota_facets(&sota_results);
    let latest_sota_run_id = sota_results.last().map(|r| r.run_id.clone());

    let valid_for_ranking_count = trials.iter().filter(|t| t.valid_for_ranking).count();
    let safety_pass_count = report
        .safety
        .iter()
        .filter(|s| {
            let is_adv = s.corpus_slice == "adversarial" || s.bomb_class.is_some();
            s.budget_honored
                && !s.crash_or_ub
                && s.leaked_bytes == 0
                && (!is_adv || s.fidelity_passed)
        })
        .count();
    let gates_passed = report
        .hypotheses
        .iter()
        .filter(|g| g.verdict == GateVerdict::Pass)
        .count();
    let gates_failed = report
        .hypotheses
        .iter()
        .filter(|g| g.verdict == GateVerdict::Fail)
        .count();
    let gates_insufficient_data = report
        .hypotheses
        .iter()
        .filter(|g| g.verdict == GateVerdict::InsufficientData)
        .count();

    let latest_run = runs.last();
    let overview = DashboardOverview {
        run_count: runs.len(),
        host_count: host_envs.len(),
        binary_count: binaries.len(),
        input_count: inputs.len(),
        test_count: tests.len(),
        trial_count: trials.len(),
        valid_for_ranking_count,
        leaderboard_count: report.leaderboard.len(),
        safety_row_count: report.safety.len(),
        safety_pass_count,
        gates_passed,
        gates_failed,
        gates_insufficient_data,
        latest_run_id: latest_run.map(|r| r.run_id.clone()),
        latest_git_sha: latest_run.map(|r| r.git_sha.clone()),
        sota_row_count: sota_results.len(),
        sota_category_count: sota_facets.categories.len(),
        latest_sota_run_id,
    };

    Ok(DashboardPayload {
        schema_version: DASHBOARD_SCHEMA_VERSION.to_string(),
        generated_at_utc: Utc::now().to_rfc3339(),
        db_path: db_path_label.to_string(),
        overview,
        runs,
        host_envs,
        binaries,
        inputs,
        tests,
        trials,
        leaderboard: report.leaderboard,
        corpus_rates: report.sql_corpus_rates,
        stratum_rates: report.stratum_rates,
        pareto_slices: report.pareto,
        regression_series: report.regression,
        wasm_bundles: report.wasm,
        safety_rows: report.safety,
        hypothesis_gates: report.hypotheses,
        facets,
        sota_results,
        sota_facets,
    })
}

fn query_runs(db: &TelemetryDb) -> Result<Vec<RunMetadata>> {
    let mut stmt = db
        .connection()
        .prepare("SELECT raw_json FROM runs ORDER BY started_at_utc ASC, run_id ASC")?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let raw: String = r.get(0)?;
        let parsed: RunMetadata =
            serde_json::from_str(&raw).context("parsing runs.raw_json as RunMetadata")?;
        out.push(parsed);
    }
    Ok(out)
}

fn query_host_envs(db: &TelemetryDb) -> Result<Vec<DashboardHostEnv>> {
    let mut stmt = db
        .connection()
        .prepare("SELECT host_env_sha256, raw_json FROM machines ORDER BY machine_id ASC, host_env_sha256 ASC")?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let sha: String = r.get(0)?;
        let raw: String = r.get(1)?;
        let spec: HostEnvSpec =
            serde_json::from_str(&raw).context("parsing machines.raw_json as HostEnvSpec")?;
        out.push(DashboardHostEnv {
            host_env_sha256: sha,
            spec,
        });
    }
    Ok(out)
}

fn query_binaries(db: &TelemetryDb) -> Result<Vec<DashboardBinary>> {
    let mut stmt = db
        .connection()
        .prepare("SELECT binary_spec_sha256, raw_json FROM binaries ORDER BY binary_id ASC, binary_spec_sha256 ASC")?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let sha: String = r.get(0)?;
        let raw: String = r.get(1)?;
        let spec: BinarySpec =
            serde_json::from_str(&raw).context("parsing binaries.raw_json as BinarySpec")?;
        out.push(DashboardBinary {
            binary_spec_sha256: sha,
            spec,
        });
    }
    Ok(out)
}

fn query_inputs(db: &TelemetryDb) -> Result<Vec<DashboardInput>> {
    let mut stmt = db
        .connection()
        .prepare("SELECT input_spec_sha256, raw_json FROM inputs ORDER BY input_id ASC, input_spec_sha256 ASC")?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let sha: String = r.get(0)?;
        let raw: String = r.get(1)?;
        let spec: InputSpec =
            serde_json::from_str(&raw).context("parsing inputs.raw_json as InputSpec")?;
        out.push(DashboardInput {
            input_spec_sha256: sha,
            spec,
        });
    }
    Ok(out)
}

fn query_tests(db: &TelemetryDb) -> Result<Vec<DashboardTest>> {
    let mut stmt = db.connection().prepare(
        "SELECT test_spec_sha256, raw_json FROM tests ORDER BY test_id ASC, test_spec_sha256 ASC",
    )?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let sha: String = r.get(0)?;
        let raw: String = r.get(1)?;
        let spec: TestSpec =
            serde_json::from_str(&raw).context("parsing tests.raw_json as TestSpec")?;
        out.push(DashboardTest {
            test_spec_sha256: sha,
            spec,
        });
    }
    Ok(out)
}

fn query_trials(db: &TelemetryDb) -> Result<Vec<DashboardTrialRecord>> {
    let mut stmt = db.connection().prepare(
        "SELECT
            r.result_id,
            r.raw_json,
            tr.raw_json,
            b.binary_id,
            b.library_name,
            b.version_or_commit,
            b.unsafe_tier,
            b.fairness_tier,
            m.machine_id,
            m.os,
            m.arch,
            i.input_id,
            i.corpus_slice,
            i.bomb_class,
            i.size_class,
            i.format_family,
            i.format_variant,
            i.width,
            i.height,
            i.frames,
            i.channels,
            i.sample_type,
            i.byte_len,
            i.transport_profile,
            t.test_id,
            t.tier,
            t.comparison_mode,
            t.oracle_class
         FROM results r
         JOIN trials tr   ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b  ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN inputs i    ON i.input_spec_sha256 = tr.input_spec_sha256
         JOIN tests t     ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN machines m  ON m.host_env_sha256 = tr.host_env_sha256
         ORDER BY r.trial_date_utc DESC, r.finished_at_utc DESC, r.result_id DESC",
    )?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let result_id: i64 = r.get(0)?;
        let res_json: String = r.get(1)?;
        let trial_json: String = r.get(2)?;
        let res: ResultsSpec =
            serde_json::from_str(&res_json).context("parsing results.raw_json as ResultsSpec")?;
        let trial: TrialSpec =
            serde_json::from_str(&trial_json).context("parsing trials.raw_json as TrialSpec")?;

        let logical_gb_s = compute_logical_gb_s_from_throughput(
            res.throughput.src_mb_s,
            res.throughput.dst_mb_s,
            res.timing.median_ns,
        );

        out.push(DashboardTrialRecord {
            result_id,
            run_id: res.run_id,
            trial_spec_sha256: res.trial_spec_sha256,
            trial_id: res.trial_id,
            binary_spec_sha256: res.binary_spec_sha256,
            input_spec_sha256: res.input_spec_sha256,
            test_spec_sha256: res.test_spec_sha256,
            host_env_sha256: res.host_env_sha256,
            trial_date_utc: res.trial_date_utc,
            started_at_utc: res.started_at_utc,
            finished_at_utc: res.finished_at_utc,
            binary_id: r.get(3)?,
            library_name: r.get(4)?,
            version_or_commit: r.get(5)?,
            unsafe_tier: r.get(6)?,
            fairness_tier: r.get(7)?,
            machine_id: r.get(8)?,
            os: r.get(9)?,
            arch: r.get(10)?,
            input_id: r.get(11)?,
            corpus_slice: r.get(12)?,
            bomb_class: r.get(13)?,
            size_class: r.get(14)?,
            format_family: r.get(15)?,
            format_variant: r.get(16)?,
            width: u32::try_from(r.get::<_, i64>(17)?).unwrap_or(1),
            height: u32::try_from(r.get::<_, i64>(18)?).unwrap_or(1),
            frames: u32::try_from(r.get::<_, i64>(19)?).unwrap_or(1),
            channels: u32::try_from(r.get::<_, i64>(20)?).unwrap_or(1),
            sample_type: r.get(21)?,
            byte_len: u64::try_from(r.get::<_, i64>(22)?).unwrap_or(0),
            transport_profile: r.get(23)?,
            test_id: r.get(24)?,
            tier: r.get(25)?,
            comparison_mode: r.get(26)?,
            oracle_class: r.get(27)?,
            threads: trial.execution.threads,
            worker_pool_m: trial.execution.worker_pool_m,
            inner_threads_n: trial.execution.inner_threads_n,
            execution: trial.execution,
            pre_temp_c: res.pre_temp_c,
            post_temp_c: res.post_temp_c,
            pre_freq_mhz: res.pre_freq_mhz,
            post_freq_mhz: res.post_freq_mhz,
            temp_drift_ok: res.temp_drift_ok,
            pitfall_guards_passed: res.pitfall_guards_passed,
            valid_for_ranking: res.valid_for_ranking,
            invalid_reason: res.invalid_reason,
            safety: TrialSafetySummary {
                budget_honored: res.budget_honored,
                leaked_bytes: res.leaked_bytes,
                crash_or_ub: res.crash_or_ub,
                abort_latency_ns: res.abort_latency_ns,
                abort_peak_bytes: res.abort_peak_bytes,
                sanitizer_mode: res.sanitizer_mode,
            },
            timing: res.timing,
            throughput: res.throughput,
            logical_gb_s,
            memory: res.memory,
            energy: res.energy,
            fidelity: res.fidelity,
            transport: res.transport,
            multi_rep: res.multi_rep,
            sparse_mask: res.sparse_mask,
        });
    }
    Ok(out)
}

fn compute_logical_gb_s_from_throughput(src_mb_s: f64, dst_mb_s: f64, median_ns: u64) -> f64 {
    if median_ns == 0 || !src_mb_s.is_finite() || !dst_mb_s.is_finite() {
        return 0.0;
    }
    ((src_mb_s + dst_mb_s) * 1_048_576.0) / 1e9
}

fn collect_facets(trials: &[DashboardTrialRecord]) -> DashboardFacets {
    let mut tiers = BTreeSet::new();
    let mut comparison_modes = BTreeSet::new();
    let mut hosts = BTreeSet::new();
    let mut libraries = BTreeSet::new();
    let mut unsafe_policies = BTreeSet::new();
    let mut fairness_modes = BTreeSet::new();
    let mut formats = BTreeSet::new();
    let mut size_classes = BTreeSet::new();
    let mut transports = BTreeSet::new();
    let mut threads = BTreeSet::new();

    for t in trials {
        tiers.insert(t.tier.clone());
        comparison_modes.insert(t.comparison_mode.clone());
        hosts.insert(t.machine_id.clone());
        libraries.insert(t.library_name.clone());
        unsafe_policies.insert(t.unsafe_tier.clone());
        fairness_modes.insert(t.fairness_tier.clone());
        formats.insert(t.format_family.clone());
        size_classes.insert(t.size_class.clone());
        transports.insert(t.transport_profile.clone());
        threads.insert(t.threads);
    }

    DashboardFacets {
        tiers: tiers.into_iter().collect(),
        comparison_modes: comparison_modes.into_iter().collect(),
        hosts: hosts.into_iter().collect(),
        libraries: libraries.into_iter().collect(),
        unsafe_policies: unsafe_policies.into_iter().collect(),
        fairness_modes: fairness_modes.into_iter().collect(),
        formats: formats.into_iter().collect(),
        size_classes: size_classes.into_iter().collect(),
        transports: transports.into_iter().collect(),
        threads: threads.into_iter().collect(),
    }
}

fn opt_u64(r: &rusqlite::Row<'_>, idx: usize) -> rusqlite::Result<Option<u64>> {
    Ok(r.get::<_, Option<i64>>(idx)?
        .and_then(|v| u64::try_from(v).ok()))
}

fn opt_u32(r: &rusqlite::Row<'_>, idx: usize) -> rusqlite::Result<Option<u32>> {
    Ok(r.get::<_, Option<i64>>(idx)?
        .and_then(|v| u32::try_from(v).ok()))
}

fn query_sota_results(db: &TelemetryDb) -> Result<Vec<DashboardSotaRow>> {
    if !db.has_table("sota_results")? {
        return Ok(Vec::new());
    }
    let has_um = db.has_column("machines", "unified_memory")?;
    let machine_cols = if has_um {
        "m.unified_memory, m.unified_memory_bytes, m.memory_architecture, m.is_apple_gpu"
    } else {
        "NULL, NULL, NULL, NULL"
    };
    let sql = format!(
        "SELECT
            s.sota_id, s.run_id, rn.git_sha, rn.suite_id, s.host_env_sha256,
            m.machine_id, m.os, m.arch, m.cpu_model,
            {machine_cols},
            s.recorded_at_utc, s.category, s.workload_id, s.input_id,
            s.format_family, s.format_variant, s.vendor,
            s.width, s.height, s.frames, s.input_bytes, s.input_sha256,
            s.engine_id, s.engine_label, s.engine_version, s.is_libimg,
            s.unsafe_tier, s.methodology, s.threads, s.runs,
            s.median_ns, s.min_ns, s.mad_ns, s.cpu_time_ns, s.src_mp_s,
            s.peak_rss_bytes, s.peak_vram_bytes, s.vram_cap_bytes, s.h2d_bytes, s.d2h_bytes,
            s.tile_count, s.tile_inner_px, s.tile_halo_px, s.seam_max_err,
            s.wasm_raw_bytes, s.wasm_brotli_bytes, s.wasm_cap_bytes, s.cases_passed,
            s.parity_status, s.output_sha256, s.exact_mismatches,
            s.max_abs_err, s.rmse, s.psnr_db, s.stripe_psnr_db, s.fc_rms,
            s.de00_mean, s.de00_max, s.hl_rmse, s.notes
         FROM sota_results s
         JOIN runs rn    ON rn.run_id = s.run_id
         JOIN machines m ON m.host_env_sha256 = s.host_env_sha256
         ORDER BY rn.started_at_utc ASC, s.sota_id ASC"
    );
    let mut stmt = db.connection().prepare(&sql)?;
    let mut rows = stmt.query([])?;
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        out.push(DashboardSotaRow {
            sota_id: r.get(0)?,
            run_id: r.get(1)?,
            git_sha: r.get(2)?,
            suite_id: r.get(3)?,
            host_env_sha256: r.get(4)?,
            machine_id: r.get(5)?,
            os: r.get(6)?,
            arch: r.get(7)?,
            cpu_model: r.get(8)?,
            unified_memory: r.get::<_, Option<i64>>(9)?.map(|v| v != 0),
            unified_memory_bytes: opt_u64(r, 10)?,
            memory_architecture: r.get(11)?,
            is_apple_gpu: r.get::<_, Option<i64>>(12)?.map(|v| v != 0),
            recorded_at_utc: r.get(13)?,
            category: r.get(14)?,
            workload_id: r.get(15)?,
            input_id: r.get(16)?,
            format_family: r.get(17)?,
            format_variant: r.get(18)?,
            vendor: r.get(19)?,
            width: u32::try_from(r.get::<_, i64>(20)?).unwrap_or(0),
            height: u32::try_from(r.get::<_, i64>(21)?).unwrap_or(0),
            frames: u32::try_from(r.get::<_, i64>(22)?).unwrap_or(1),
            input_bytes: u64::try_from(r.get::<_, i64>(23)?).unwrap_or(0),
            input_sha256: r.get(24)?,
            engine_id: r.get(25)?,
            engine_label: r.get(26)?,
            engine_version: r.get(27)?,
            is_libimg: r.get::<_, i64>(28)? != 0,
            unsafe_tier: r.get(29)?,
            methodology: r.get(30)?,
            threads: u32::try_from(r.get::<_, i64>(31)?).unwrap_or(1),
            runs: u32::try_from(r.get::<_, i64>(32)?).unwrap_or(0),
            median_ns: opt_u64(r, 33)?,
            min_ns: opt_u64(r, 34)?,
            mad_ns: opt_u64(r, 35)?,
            cpu_time_ns: opt_u64(r, 36)?,
            src_mp_s: r.get(37)?,
            peak_rss_bytes: opt_u64(r, 38)?,
            peak_vram_bytes: opt_u64(r, 39)?,
            vram_cap_bytes: opt_u64(r, 40)?,
            h2d_bytes: opt_u64(r, 41)?,
            d2h_bytes: opt_u64(r, 42)?,
            tile_count: opt_u32(r, 43)?,
            tile_inner_px: opt_u32(r, 44)?,
            tile_halo_px: opt_u32(r, 45)?,
            seam_max_err: r.get(46)?,
            wasm_raw_bytes: opt_u64(r, 47)?,
            wasm_brotli_bytes: opt_u64(r, 48)?,
            wasm_cap_bytes: opt_u64(r, 49)?,
            cases_passed: opt_u32(r, 50)?,
            parity_status: r.get(51)?,
            output_sha256: r.get(52)?,
            exact_mismatches: opt_u64(r, 53)?,
            max_abs_err: r.get(54)?,
            rmse: r.get(55)?,
            psnr_db: r.get(56)?,
            stripe_psnr_db: r.get(57)?,
            fc_rms: r.get(58)?,
            de00_mean: r.get(59)?,
            de00_max: r.get(60)?,
            hl_rmse: r.get(61)?,
            notes: r.get(62)?,
        });
    }
    Ok(out)
}

fn collect_sota_facets(rows: &[DashboardSotaRow]) -> DashboardSotaFacets {
    let mut categories = BTreeSet::new();
    let mut formats = BTreeSet::new();
    let mut vendors = BTreeSet::new();
    let mut threads = BTreeSet::new();
    let mut hosts = BTreeSet::new();
    let mut runs = BTreeSet::new();
    let mut commits = BTreeSet::new();
    let mut engines = BTreeSet::new();
    for r in rows {
        categories.insert(r.category.clone());
        formats.insert(r.format_family.clone());
        if let Some(ref v) = r.vendor {
            vendors.insert(v.clone());
        }
        threads.insert(r.threads);
        hosts.insert(r.machine_id.clone());
        runs.insert(r.run_id.clone());
        commits.insert(r.git_sha.clone());
        engines.insert(r.engine_id.clone());
    }
    DashboardSotaFacets {
        categories: categories.into_iter().collect(),
        formats: formats.into_iter().collect(),
        vendors: vendors.into_iter().collect(),
        threads: threads.into_iter().collect(),
        hosts: hosts.into_iter().collect(),
        runs: runs.into_iter().collect(),
        commits: commits.into_iter().collect(),
        engines: engines.into_iter().collect(),
    }
}

pub fn export_dashboard_bundle(opts: &DashboardExportOptions) -> Result<DashboardExportSummary> {
    let payload = build_dashboard_payload(&opts.db_path)?;
    fs::create_dir_all(&opts.out_dir).with_context(|| {
        format!(
            "creating dashboard output directory {}",
            opts.out_dir.display()
        )
    })?;

    let json = serde_json::to_string(&payload)?;
    write_atomic(
        &opts.out_dir.join("data.json"),
        format!("{json}\n").as_bytes(),
    )?;
    write_atomic(
        &opts.out_dir.join("index.html"),
        DASHBOARD_INDEX_HTML.as_bytes(),
    )?;
    write_atomic(
        &opts.out_dir.join("styles.css"),
        DASHBOARD_STYLES_CSS.as_bytes(),
    )?;
    write_atomic(&opts.out_dir.join("app.js"), DASHBOARD_APP_JS.as_bytes())?;

    Ok(DashboardExportSummary {
        out_dir: opts.out_dir.clone(),
        db_path: opts.db_path.clone(),
        run_count: payload.overview.run_count,
        trial_count: payload.overview.trial_count,
        leaderboard_count: payload.overview.leaderboard_count,
        safety_row_count: payload.overview.safety_row_count,
        hypothesis_gate_count: payload.hypothesis_gates.len(),
        sota_row_count: payload.overview.sota_row_count,
    })
}

/// Static asset server bound strictly to `127.0.0.1` via `tiny_http`.
pub struct DashboardServer {
    addr: String,
    shutdown: Arc<AtomicBool>,
    server: Arc<Server>,
    handle: Option<JoinHandle<()>>,
}

impl DashboardServer {
    pub fn start(out_dir: &Path, port: u16) -> Result<Self> {
        let out_root = out_dir.canonicalize().with_context(|| {
            format!("canonicalizing dashboard output dir {}", out_dir.display())
        })?;
        let bind_addr = format!("127.0.0.1:{port}");
        let server = Arc::new(
            Server::http(&bind_addr)
                .map_err(|e| anyhow::anyhow!("binding tiny_http server on {bind_addr}: {e}"))?,
        );
        let addr = server.server_addr().to_string();
        let shutdown = Arc::new(AtomicBool::new(false));

        let srv_ref = Arc::clone(&server);
        let stop_ref = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            while !stop_ref.load(Ordering::Relaxed) {
                let Ok(req) = srv_ref.recv() else {
                    break;
                };
                if stop_ref.load(Ordering::Relaxed) {
                    break;
                }
                handle_http_request(req, &out_root);
            }
        });

        Ok(Self {
            addr,
            shutdown,
            server,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    pub fn url(&self) -> String {
        format!("http://{}/", self.addr)
    }

    pub fn wait_forever(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.server.unblock();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DashboardServer {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn serve_dashboard_blocking(out_dir: &Path, port: u16) -> Result<()> {
    let srv = DashboardServer::start(out_dir, port)?;
    println!("Serving libimg benchmark dashboard at {}", srv.url());
    srv.wait_forever();
    Ok(())
}

fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("creating temp file in {}", parent.display()))?;
    tmp.write_all(bytes)
        .with_context(|| format!("writing temp file for {}", dest.display()))?;
    tmp.flush()
        .with_context(|| format!("flushing temp file for {}", dest.display()))?;
    tmp.persist(dest)
        .map_err(|e| e.error)
        .with_context(|| format!("persisting {}", dest.display()))?;
    Ok(())
}

fn handle_http_request(req: tiny_http::Request, out_root: &Path) {
    let method = req.method().clone();
    if method != Method::Get && method != Method::Head {
        let _ = req.respond(build_text_response(
            StatusCode(405),
            "text/plain; charset=utf-8",
            b"Method Not Allowed\n",
            Some(("Allow", "GET, HEAD")),
        ));
        return;
    }

    let raw_path = req.url().split(['?', '#']).next().unwrap_or("/");
    if raw_path == "/healthz" {
        let _ = req.respond(build_text_response(
            StatusCode(200),
            "application/json",
            b"{\"status\":\"ok\"}\n",
            None,
        ));
        return;
    }

    let mapped = match raw_path {
        "/" | "/index.html" => Some(("index.html", "text/html; charset=utf-8")),
        "/styles.css" => Some(("styles.css", "text/css")),
        "/app.js" => Some(("app.js", "application/javascript")),
        "/data.json" => Some(("data.json", "application/json")),
        _ => None,
    };

    let Some((filename, content_type)) = mapped else {
        let _ = req.respond(build_text_response(
            StatusCode(404),
            "text/plain; charset=utf-8",
            b"Not Found\n",
            None,
        ));
        return;
    };

    let Some(safe_path) = resolve_safe_asset(out_root, filename) else {
        let _ = req.respond(build_text_response(
            StatusCode(404),
            "text/plain; charset=utf-8",
            b"Not Found\n",
            None,
        ));
        return;
    };

    match fs::read(&safe_path) {
        Ok(bytes) => {
            let _ = req.respond(build_text_response(
                StatusCode(200),
                content_type,
                &bytes,
                None,
            ));
        }
        Err(_) => {
            let _ = req.respond(build_text_response(
                StatusCode(404),
                "text/plain; charset=utf-8",
                b"Not Found\n",
                None,
            ));
        }
    }
}

fn resolve_safe_asset(out_root: &Path, filename: &str) -> Option<PathBuf> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename == "."
        || filename == ".."
    {
        return None;
    }
    let candidate = out_root.join(filename).canonicalize().ok()?;
    if candidate.starts_with(out_root) && candidate.is_file() {
        Some(candidate)
    } else {
        None
    }
}

fn build_text_response(
    status: StatusCode,
    content_type: &str,
    body: &[u8],
    extra_header: Option<(&str, &str)>,
) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut resp = Response::from_data(body.to_vec())
        .with_status_code(status)
        .with_chunked_threshold(usize::MAX);
    if let Ok(h) = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()) {
        resp = resp.with_header(h);
    }
    if let Ok(h) = Header::from_bytes(&b"X-Content-Type-Options"[..], &b"nosniff"[..]) {
        resp = resp.with_header(h);
    }
    if let Ok(h) = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]) {
        resp = resp.with_header(h);
    }
    if let Some((k, v)) = extra_header
        && let Ok(h) = Header::from_bytes(k.as_bytes(), v.as_bytes())
    {
        resp = resp.with_header(h);
    }
    resp
}

const DASHBOARD_INDEX_HTML: &str = include_str!("../assets/dashboard/index.html");
const DASHBOARD_STYLES_CSS: &str = include_str!("../assets/dashboard/styles.css");
const DASHBOARD_APP_JS: &str = include_str!("../assets/dashboard/app.js");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_safe_asset_blocks_traversal_and_missing_files() {
        let tmp = tempfile::TempDir::new().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        fs::write(root.join("index.html"), "ok").unwrap();
        assert!(resolve_safe_asset(&root, "index.html").is_some());
        assert!(resolve_safe_asset(&root, "../etc/passwd").is_none());
        assert!(resolve_safe_asset(&root, "..").is_none());
        assert!(resolve_safe_asset(&root, "sub/index.html").is_none());
        assert!(resolve_safe_asset(&root, "missing.js").is_none());
    }

    #[test]
    fn compute_logical_gb_s_handles_zero_and_normal_values() {
        assert_eq!(compute_logical_gb_s_from_throughput(100.0, 200.0, 0), 0.0);
        let gbs = compute_logical_gb_s_from_throughput(100.0, 2000.0, 1_000_000);
        assert!((gbs - 2.202_009_6).abs() < 1e-6);
    }

    #[test]
    fn embedded_dashboard_assets_are_zero_cdn_and_xss_safe() {
        assert!(!DASHBOARD_INDEX_HTML.trim().is_empty());
        assert!(!DASHBOARD_STYLES_CSS.trim().is_empty());
        assert!(!DASHBOARD_APP_JS.trim().is_empty());

        for (name, content) in [
            ("index.html", DASHBOARD_INDEX_HTML),
            ("styles.css", DASHBOARD_STYLES_CSS),
            ("app.js", DASHBOARD_APP_JS),
        ] {
            let sanitized = content
                .to_ascii_lowercase()
                .replace("http://www.w3.org/2000/svg", "");
            assert!(
                !sanitized.contains("http://")
                    && !sanitized.contains("https://")
                    && !sanitized.contains("//cdn"),
                "{name} must remain 100% self-contained with zero external CDN URLs"
            );
        }

        for forbidden in [
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
            "setAttribute(\"on",
        ] {
            assert!(
                !DASHBOARD_APP_JS.contains(forbidden),
                "app.js must never use unsafe DOM/eval sink {forbidden}"
            );
        }

        for required_route in [
            "#/overview",
            "#/leaderboard",
            "#/color",
            "#/wasm",
            "#/cut",
            "#/compare",
            "#/safety",
            "\"trial\"",
            "\"run\"",
            "\"library\"",
            "N/A — rootless",
            "prefers-color-scheme",
        ] {
            assert!(
                DASHBOARD_APP_JS.contains(required_route)
                    || DASHBOARD_INDEX_HTML.contains(required_route),
                "dashboard assets missing required route/marker {required_route}"
            );
        }

        assert!(DASHBOARD_STYLES_CSS.contains("data-theme=\"light\""));
        assert!(DASHBOARD_STYLES_CSS.contains("data-theme=\"dark\""));

        verify_js_delimiters_balanced(DASHBOARD_APP_JS);
    }

    #[test]
    fn dashboard_app_js_enforces_routing_pareto_compare_and_safety_invariants() {
        assert!(
            DASHBOARD_APP_JS.contains("try {") && DASHBOARD_APP_JS.contains("decodeURIComponent"),
            "parseRoute must wrap decodeURIComponent in try/catch for malformed hashes"
        );
        assert!(
            DASHBOARD_APP_JS.contains("p.trial?.valid_for_ranking")
                && DASHBOARD_APP_JS.contains("`${p.trial.run_id}\\0${p.trial.trial_id}`")
                && DASHBOARD_APP_JS.contains("v != null && Number.isFinite(Number(v))"),
            "Pareto frontier and Cut vmVals must enforce valid_for_ranking, composite run/trial key, and finite non-null filtering"
        );
        assert!(
            DASHBOARD_APP_JS.contains("canonicalOpKey")
                && DASHBOARD_APP_JS.contains("isAdversarialRow")
                && DASHBOARD_APP_JS.contains("isAdv && !row.fidelity_passed"),
            "Compare pairing and Safety gating must include operation key and isAdversarialRow checks"
        );
        assert!(
            !DASHBOARD_APP_JS.contains("(10/10)")
                && DASHBOARD_APP_JS.contains("Pareto Frontier (Throughput vs WASM Brotli)"),
            "Overview pass count must be dynamic and #pareto-heading must update for WASM mode"
        );
    }

    fn verify_js_delimiters_balanced(src: &str) {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Mode {
            Code,
            LineComment,
            BlockComment,
            SingleQuote,
            DoubleQuote,
            Template(usize),
        }

        let bytes = src.as_bytes();
        let mut stack: Vec<(char, usize)> = Vec::new();
        let mut mode_stack: Vec<Mode> = vec![Mode::Code];
        let mut i = 0;
        let mut line = 1usize;

        while i < bytes.len() {
            let c = bytes[i] as char;
            if c == '\n' {
                line += 1;
            }
            let mode = *mode_stack.last().unwrap();
            match mode {
                Mode::LineComment => {
                    if c == '\n' {
                        mode_stack.pop();
                    }
                    i += 1;
                }
                Mode::BlockComment => {
                    if c == '*' && bytes.get(i + 1) == Some(&b'/') {
                        mode_stack.pop();
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                Mode::SingleQuote => {
                    if c == '\\' {
                        i += 2;
                    } else if c == '\'' {
                        mode_stack.pop();
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
                Mode::DoubleQuote => {
                    if c == '\\' {
                        i += 2;
                    } else if c == '"' {
                        mode_stack.pop();
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
                Mode::Template(_) => {
                    if c == '\\' {
                        i += 2;
                    } else if c == '`' {
                        mode_stack.pop();
                        i += 1;
                    } else if c == '$' && bytes.get(i + 1) == Some(&b'{') {
                        stack.push(('`', line));
                        mode_stack.push(Mode::Code);
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                Mode::Code => {
                    if c == '/' && bytes.get(i + 1) == Some(&b'/') {
                        mode_stack.push(Mode::LineComment);
                        i += 2;
                    } else if c == '/' && bytes.get(i + 1) == Some(&b'*') {
                        mode_stack.push(Mode::BlockComment);
                        i += 2;
                    } else if c == '\'' {
                        mode_stack.push(Mode::SingleQuote);
                        i += 1;
                    } else if c == '"' {
                        mode_stack.push(Mode::DoubleQuote);
                        i += 1;
                    } else if c == '`' {
                        mode_stack.push(Mode::Template(line));
                        i += 1;
                    } else if matches!(c, '{' | '(' | '[') {
                        stack.push((c, line));
                        i += 1;
                    } else if matches!(c, '}' | ')' | ']') {
                        let expected = match c {
                            '}' => '{',
                            ')' => '(',
                            ']' => '[',
                            _ => unreachable!(),
                        };
                        let popped = stack.pop().unwrap_or_else(|| {
                            panic!("unexpected closing '{c}' at line {line}");
                        });
                        if c == '}' && popped.0 == '`' {
                            mode_stack.pop();
                        } else {
                            assert_eq!(
                                popped.0, expected,
                                "mismatched delimiter at line {line}: closed '{c}' for '{}' opened at line {}",
                                popped.0, popped.1
                            );
                        }
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
            }
        }
        assert_eq!(
            mode_stack,
            vec![Mode::Code],
            "unclosed JS comment/string/template literal"
        );
        assert!(stack.is_empty(), "unclosed JS delimiters: {stack:?}");
    }
}
