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

pub fn export_dashboard_bundle(opts: &DashboardExportOptions) -> Result<DashboardExportSummary> {
    let payload = build_dashboard_payload(&opts.db_path)?;
    fs::create_dir_all(&opts.out_dir).with_context(|| {
        format!(
            "creating dashboard output directory {}",
            opts.out_dir.display()
        )
    })?;

    let json = serde_json::to_string_pretty(&payload)?;
    write_atomic(
        &opts.out_dir.join("data.json"),
        format!("{json}\n").as_bytes(),
    )?;
    write_atomic(
        &opts.out_dir.join("index.html"),
        BOOTSTRAP_INDEX_HTML.as_bytes(),
    )?;
    write_atomic(
        &opts.out_dir.join("styles.css"),
        BOOTSTRAP_STYLES_CSS.as_bytes(),
    )?;
    write_atomic(&opts.out_dir.join("app.js"), BOOTSTRAP_APP_JS.as_bytes())?;

    Ok(DashboardExportSummary {
        out_dir: opts.out_dir.clone(),
        db_path: opts.db_path.clone(),
        run_count: payload.overview.run_count,
        trial_count: payload.overview.trial_count,
        leaderboard_count: payload.overview.leaderboard_count,
        safety_row_count: payload.overview.safety_row_count,
        hypothesis_gate_count: payload.hypothesis_gates.len(),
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

const BOOTSTRAP_INDEX_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>libimg Benchmark Dashboard</title>
  <link rel="stylesheet" href="./styles.css" />
  <script src="./app.js" defer></script>
</head>
<body>
  <header class="site-header">
    <div>
      <h1>libimg Benchmark Telemetry</h1>
      <p id="meta-line" class="muted">Loading telemetry bundle from <code>data.json</code>…</p>
    </div>
    <span id="status-pill" class="pill">Loading</span>
  </header>
  <main class="container">
    <div id="error-banner" class="error-banner" hidden></div>
    <section aria-labelledby="kpi-heading">
      <h2 id="kpi-heading">Overview</h2>
      <div id="kpi-grid" class="kpi-grid"></div>
    </section>
    <section aria-labelledby="gates-heading">
      <h2 id="gates-heading">Hypothesis Gates (H1–H11)</h2>
      <div class="table-wrap">
        <table id="gates-table">
          <thead>
            <tr>
              <th>Gate</th>
              <th>Verdict</th>
              <th>Samples</th>
              <th>Claim</th>
              <th>Detail</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </section>
    <section aria-labelledby="leaderboard-heading">
      <h2 id="leaderboard-heading">Leaderboard Snapshot</h2>
      <div class="table-wrap">
        <table id="leaderboard-table">
          <thead>
            <tr>
              <th>Tier</th>
              <th>Mode</th>
              <th>Binary</th>
              <th>Format</th>
              <th>Size</th>
              <th>Input</th>
              <th>Median (ms)</th>
              <th>Src MP/s</th>
              <th>VmHWM (MiB)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </section>
  </main>
</body>
</html>
"##;

const BOOTSTRAP_STYLES_CSS: &str = r##":root {
  color-scheme: light dark;
  --bg: #f8fafc;
  --card: #ffffff;
  --fg: #0f172a;
  --muted: #475569;
  --border: #cbd5e1;
  --accent: #0f766e;
  --pass: #15803d;
  --fail: #b91c1c;
  --warn: #a16207;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b1120;
    --card: #111827;
    --fg: #f1f5f9;
    --muted: #94a3b8;
    --border: #334155;
    --accent: #2dd4bf;
    --pass: #4ade80;
    --fail: #f87171;
    --warn: #fbbf24;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg);
  color: var(--fg);
  line-height: 1.5;
}
.site-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 1.25rem 2rem;
  border-bottom: 1px solid var(--border);
  background: var(--card);
}
.site-header h1 { margin: 0 0 0.25rem; font-size: 1.35rem; }
.muted { margin: 0; color: var(--muted); font-size: 0.9rem; }
.container { max-width: 1200px; margin: 0 auto; padding: 1.5rem 2rem 3rem; }
h2 { margin: 1.75rem 0 0.75rem; font-size: 1.1rem; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 0.85rem;
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.9rem 1rem;
}
.kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 1.45rem; font-weight: 600; margin-top: 0.25rem; }
.table-wrap {
  overflow-x: auto;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
}
table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
th, td { padding: 0.55rem 0.75rem; border-bottom: 1px solid var(--border); text-align: left; }
th { font-weight: 600; color: var(--muted); }
.pill {
  display: inline-block;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  font-size: 0.78rem;
  font-weight: 600;
}
.pill-pass { color: var(--pass); border-color: var(--pass); }
.pill-fail { color: var(--fail); border-color: var(--fail); }
.pill-warn { color: var(--warn); border-color: var(--warn); }
.error-banner {
  margin-top: 1rem;
  padding: 0.9rem 1rem;
  border: 1px solid var(--fail);
  border-radius: 8px;
  color: var(--fail);
  background: var(--card);
}
"##;

const BOOTSTRAP_APP_JS: &str = r##"async function loadDashboard() {
  const statusPill = document.getElementById("status-pill");
  const metaLine = document.getElementById("meta-line");
  const errorBanner = document.getElementById("error-banner");

  try {
    const resp = await fetch("./data.json", { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading data.json`);
    }
    const data = await resp.json();

    statusPill.textContent = "Ready";
    statusPill.classList.add("pill-pass");
    metaLine.textContent = `Schema ${data.schema_version} | DB: ${data.db_path} | Generated: ${data.generated_at_utc}`;

    const ov = data.overview || {};
    const kpis = [
      ["Runs", ov.run_count ?? 0],
      ["Trials", ov.trial_count ?? 0],
      ["Valid Ranked", ov.valid_for_ranking_count ?? 0],
      ["Leaderboard Rows", ov.leaderboard_count ?? 0],
      ["Binaries", ov.binary_count ?? 0],
      ["Hosts", ov.host_count ?? 0],
      ["Safety Pass", `${ov.safety_pass_count ?? 0} / ${ov.safety_row_count ?? 0}`],
      ["Gates Pass / Fail", `${ov.gates_passed ?? 0} / ${ov.gates_failed ?? 0}`],
    ];

    const kpiGrid = document.getElementById("kpi-grid");
    kpiGrid.replaceChildren();
    for (const [label, value] of kpis) {
      const card = document.createElement("div");
      card.className = "kpi-card";
      const lbl = document.createElement("div");
      lbl.className = "kpi-label";
      lbl.textContent = String(label);
      const val = document.createElement("div");
      val.className = "kpi-value";
      val.textContent = String(value);
      card.append(lbl, val);
      kpiGrid.appendChild(card);
    }

    const gatesBody = document.querySelector("#gates-table tbody");
    gatesBody.replaceChildren();
    for (const gate of data.hypothesis_gates || []) {
      const tr = document.createElement("tr");
      const badgeClass =
        gate.verdict === "PASS"
          ? "pill pill-pass"
          : gate.verdict === "FAIL"
            ? "pill pill-fail"
            : "pill pill-warn";

      const tdId = document.createElement("td");
      tdId.textContent = gate.id;

      const tdVerdict = document.createElement("td");
      const span = document.createElement("span");
      span.className = badgeClass;
      span.textContent = gate.verdict;
      tdVerdict.appendChild(span);

      const tdSamples = document.createElement("td");
      tdSamples.textContent = String(gate.sample_count);

      const tdClaim = document.createElement("td");
      tdClaim.textContent = gate.claim;

      const tdDetail = document.createElement("td");
      tdDetail.textContent = gate.detail;

      tr.append(tdId, tdVerdict, tdSamples, tdClaim, tdDetail);
      gatesBody.appendChild(tr);
    }

    const lbBody = document.querySelector("#leaderboard-table tbody");
    lbBody.replaceChildren();
    for (const row of data.leaderboard || []) {
      const tr = document.createElement("tr");
      const cells = [
        row.tier,
        row.comparison_mode,
        row.binary_id,
        row.format_family,
        row.size_class,
        row.input_id,
        (Number(row.median_ns || 0) / 1e6).toFixed(3),
        Number(row.src_mp_s || 0).toFixed(2),
        (Number(row.vm_hwm_bytes || 0) / (1024 * 1024)).toFixed(2),
      ];
      for (const c of cells) {
        const td = document.createElement("td");
        td.textContent = String(c);
        tr.appendChild(td);
      }
      lbBody.appendChild(tr);
    }
  } catch (err) {
    statusPill.textContent = "Error";
    statusPill.classList.add("pill-fail");
    errorBanner.hidden = false;
    errorBanner.textContent = `Failed to load benchmark telemetry: ${err.message}. Run via "libimg-bench dashboard --serve".`;
  }
}

window.addEventListener("DOMContentLoaded", loadDashboard);
"##;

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
}
