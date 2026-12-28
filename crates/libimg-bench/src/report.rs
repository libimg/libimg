use crate::ingest::ingest_into_in_memory;
use anyhow::{Context, Result, bail};
use libimg_bench_schema::{MultiRepMetrics, MultiRepRegime, ResultsSpec, TelemetryDb, TestSpec};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportView {
    Leaderboard,
    CorpusRates,
    Pareto,
    Regression,
    Wasm,
    Safety,
    All,
}

impl ReportView {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "leaderboard" => Ok(Self::Leaderboard),
            "corpus_rates" => Ok(Self::CorpusRates),
            "pareto" => Ok(Self::Pareto),
            "regression" => Ok(Self::Regression),
            "wasm" => Ok(Self::Wasm),
            "safety" => Ok(Self::Safety),
            "all" => Ok(Self::All),
            other => bail!("unsupported report view '{other}'"),
        }
    }

    pub fn parse_list(s: &str) -> Result<Vec<Self>> {
        let mut views = Vec::new();
        for part in s.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                views.push(Self::parse(trimmed)?);
            }
        }
        if views.is_empty() {
            views.push(Self::Leaderboard);
        }
        Ok(views)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReportFormat {
    Md,
    Json,
    Csv,
}

impl ReportFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim() {
            "md" | "markdown" => Ok(Self::Md),
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            other => bail!("unsupported report format '{other}'"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReportOptions {
    pub db_path: Option<PathBuf>,
    pub jsonl_inputs: Vec<PathBuf>,
    pub view: ReportView,
    pub format: ReportFormat,
    pub tier: Option<String>,
    pub comparison_mode: Option<String>,
    pub host_id: Option<String>,
    pub baseline: Option<String>,
    pub check_hypotheses: bool,
    pub require_all_gates: bool,
    pub strict_single_stratum: bool,
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self {
            db_path: Some(PathBuf::from("data/benchmarks.sqlite")),
            jsonl_inputs: Vec::new(),
            view: ReportView::Leaderboard,
            format: ReportFormat::Md,
            tier: None,
            comparison_mode: None,
            host_id: None,
            baseline: None,
            check_hypotheses: false,
            require_all_gates: false,
            strict_single_stratum: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaderboardRow {
    pub run_id: String,
    pub trial_date_utc: String,
    pub trial_id: String,
    pub test_id: String,
    pub test_spec_sha256: String,
    pub input_spec_sha256: String,
    pub host_env_sha256: String,
    pub tier: String,
    pub comparison_mode: String,
    pub machine_id: String,
    pub binary_id: String,
    pub library_name: String,
    pub version_or_commit: String,
    pub unsafe_tier: String,
    pub fairness_tier: String,
    pub corpus_slice: String,
    pub input_id: String,
    pub format_family: String,
    pub size_class: String,
    pub transport_profile: String,
    pub threads: u32,
    pub median_ns: u64,
    pub mad_ns: u64,
    pub src_mp_s: f64,
    pub vm_hwm_bytes: u64,
    pub peak_live_bytes: u64,
    pub wsa: f64,
    pub bytes_read: u64,
    pub read_amplification: Option<f64>,
    pub ssimulacra2: Option<f64>,
    pub butteraugli: Option<f64>,
    pub de00_p95: Option<f64>,
    pub total_energy_uj: Option<u64>,
    pub ratio_vs_baseline: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StratumRateRow {
    pub tier: String,
    pub comparison_mode: String,
    pub machine_id: String,
    pub test_id: String,
    pub library_name: String,
    pub binary_id: String,
    pub unsafe_tier: String,
    pub fairness_tier: String,
    pub corpus_slice: String,
    pub format_family: String,
    pub size_class: String,
    pub transport_profile: String,
    pub threads: u32,
    pub n_trials: usize,
    pub harmonic_src_mp_s: f64,
    pub geomean_src_mp_s: f64,
    pub geomean_ratio_vs_baseline: Option<f64>,
    pub avg_vm_hwm_bytes: f64,
    pub avg_read_amplification: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SqlCorpusRateRow {
    pub library_name: String,
    pub unsafe_tier: String,
    pub fairness_tier: String,
    pub corpus_slice: String,
    pub format_family: String,
    pub size_class: String,
    pub transport_profile: String,
    pub tier: String,
    pub threads: u32,
    pub n_trials: usize,
    pub avg_src_mp_s: f64,
    pub min_src_mp_s: f64,
    pub max_src_mp_s: f64,
    pub avg_vm_hwm_bytes: f64,
    pub avg_read_amplification: Option<f64>,
    pub geomean_src_mp_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoRow {
    pub run_id: String,
    pub trial_id: String,
    pub binary_id: String,
    pub library_name: String,
    pub version_or_commit: String,
    pub unsafe_tier: String,
    pub tier: String,
    pub comparison_mode: String,
    pub format_family: String,
    pub size_class: String,
    pub machine_id: String,
    pub src_mp_s: f64,
    pub vm_hwm_bytes: u64,
    pub peak_live_bytes: u64,
    pub total_energy_uj: Option<u64>,
    pub edp_j_s: Option<f64>,
    pub ssimulacra2: Option<f64>,
    pub butteraugli: Option<f64>,
    pub de00_p95: Option<f64>,
    pub gpu_t_kernel_pipelined_ns: Option<u64>,
    pub gpu_t_e2e_host_pinned_ns: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegressionRow {
    pub trial_date_utc: String,
    pub git_sha: String,
    pub run_id: String,
    pub trial_id: String,
    pub binary_id: String,
    pub library_name: String,
    pub version_or_commit: String,
    pub unsafe_tier: String,
    pub machine_id: String,
    pub host_env_sha256: String,
    pub median_ns: u64,
    pub mad_ns: u64,
    pub src_mp_s: f64,
    pub vm_hwm_bytes: u64,
    pub valid_for_ranking: bool,
    pub budget_honored: bool,
    pub crash_or_ub: bool,
    pub leaked_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmBundleRow {
    pub run_id: String,
    pub trial_date_utc: String,
    pub binary_id: String,
    pub library_name: String,
    pub version_or_commit: String,
    pub fairness_tier: String,
    pub wasm_features_profile: Option<String>,
    pub wasm_raw_bytes: Option<u64>,
    pub wasm_gzip_bytes: Option<u64>,
    pub wasm_brotli_bytes: Option<u64>,
    pub wasm_host_kind: Option<String>,
    pub wasm_host_version: Option<String>,
    pub wasm_fetch_compile_ms: Option<f64>,
    pub wasm_instantiate_ms: Option<f64>,
    pub src_mp_s: f64,
    pub vm_hwm_bytes: u64,
    pub valid_for_ranking: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyRow {
    pub run_id: String,
    pub trial_id: String,
    pub binary_id: String,
    pub library_name: String,
    pub unsafe_tier: String,
    pub machine_id: String,
    pub corpus_slice: String,
    pub bomb_class: Option<String>,
    pub sanitizer_mode: String,
    pub fidelity_passed: bool,
    pub budget_honored: bool,
    pub leaked_bytes: u64,
    pub crash_or_ub: bool,
    pub abort_latency_ns: Option<u64>,
    pub abort_peak_bytes: Option<u64>,
    pub valid_for_ranking: bool,
    pub invalid_reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum GateVerdict {
    Pass,
    Fail,
    InsufficientData,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HypothesisGateResult {
    pub id: String,
    pub claim: String,
    pub verdict: GateVerdict,
    pub sample_count: usize,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportOutput {
    pub strata_count: usize,
    pub leaderboard: Vec<LeaderboardRow>,
    pub stratum_rates: Vec<StratumRateRow>,
    pub sql_corpus_rates: Vec<SqlCorpusRateRow>,
    pub pareto: Vec<ParetoRow>,
    pub regression: Vec<RegressionRow>,
    pub wasm: Vec<WasmBundleRow>,
    pub safety: Vec<SafetyRow>,
    pub hypotheses: Vec<HypothesisGateResult>,
    pub any_gate_failed: bool,
}

pub fn generate_report(opts: &ReportOptions) -> Result<ReportOutput> {
    let db = if !opts.jsonl_inputs.is_empty() {
        let (mem_db, _summary) = ingest_into_in_memory(&opts.jsonl_inputs, None)?;
        mem_db
    } else {
        let path = opts
            .db_path
            .as_deref()
            .unwrap_or_else(|| std::path::Path::new("data/benchmarks.sqlite"));
        TelemetryDb::open_read_only(path)
            .with_context(|| format!("opening read-only SQLite DB {}", path.display()))?
    };

    build_report_from_db(&db, opts)
}

pub fn build_report_from_db(db: &TelemetryDb, opts: &ReportOptions) -> Result<ReportOutput> {
    let mut leaderboard = query_leaderboard(db, opts)?;
    let strata: BTreeSet<(String, String, String)> = leaderboard
        .iter()
        .map(|r| {
            (
                r.tier.clone(),
                r.comparison_mode.clone(),
                r.machine_id.clone(),
            )
        })
        .collect();

    if opts.strict_single_stratum && strata.len() > 1 {
        bail!(
            "refusing to mix {} (tier, comparison_mode, machine_id) strata in strict mode; pass --tier, --comparison-mode, and --host-id",
            strata.len()
        );
    }

    if let Some(ref baseline_id) = opts.baseline {
        apply_within_stratum_baseline_ratios(&mut leaderboard, baseline_id);
    }

    let stratum_rates = compute_stratum_rates(db, &leaderboard)?;
    let sql_corpus_rates = query_sql_corpus_rates(db, opts)?;
    let pareto = query_pareto(db, opts)?;
    let regression = query_regression(db, opts)?;
    let wasm = query_wasm(db, opts)?;
    let safety = query_safety(db, opts)?;

    let hypotheses = if opts.check_hypotheses {
        evaluate_hypotheses(db, opts, &leaderboard, &stratum_rates, &wasm, &safety)?
    } else {
        Vec::new()
    };

    let any_gate_failed = hypotheses.iter().any(|h| {
        h.verdict == GateVerdict::Fail
            || (opts.require_all_gates && h.verdict == GateVerdict::InsufficientData)
    });

    Ok(ReportOutput {
        strata_count: strata.len(),
        leaderboard,
        stratum_rates,
        sql_corpus_rates,
        pareto,
        regression,
        wasm,
        safety,
        hypotheses,
        any_gate_failed,
    })
}

fn query_leaderboard(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<LeaderboardRow>> {
    let mut stmt = db.connection().prepare(
        "SELECT
            vl.run_id, vl.trial_date_utc, vl.trial_id, t.test_id,
            tr.test_spec_sha256, tr.input_spec_sha256, tr.host_env_sha256,
            vl.tier, vl.comparison_mode, vl.machine_id,
            vl.binary_id, vl.library_name, vl.version_or_commit, vl.unsafe_tier, vl.fairness_tier,
            vl.corpus_slice, vl.input_id, vl.format_family, vl.size_class, vl.transport_profile,
            vl.threads, vl.median_ns, vl.mad_ns, vl.src_mp_s, vl.vm_hwm_bytes, vl.peak_live_bytes,
            vl.wsa, vl.bytes_read, vl.read_amplification, vl.ssimulacra2, vl.butteraugli, vl.de00_p95,
            vl.total_energy_uj
         FROM v_leaderboard vl
         JOIN trials tr ON tr.trial_spec_sha256 = vl.trial_spec_sha256
         JOIN tests t   ON t.test_spec_sha256 = tr.test_spec_sha256
         ORDER BY vl.tier ASC, vl.comparison_mode ASC, vl.machine_id ASC, t.test_id ASC, vl.format_family ASC, vl.size_class ASC, vl.src_mp_s DESC",
    )?;

    let rows = stmt
        .query_map([], |r| {
            Ok(LeaderboardRow {
                run_id: r.get(0)?,
                trial_date_utc: r.get(1)?,
                trial_id: r.get(2)?,
                test_id: r.get(3)?,
                test_spec_sha256: r.get(4)?,
                input_spec_sha256: r.get(5)?,
                host_env_sha256: r.get(6)?,
                tier: r.get(7)?,
                comparison_mode: r.get(8)?,
                machine_id: r.get(9)?,
                binary_id: r.get(10)?,
                library_name: r.get(11)?,
                version_or_commit: r.get(12)?,
                unsafe_tier: r.get(13)?,
                fairness_tier: r.get(14)?,
                corpus_slice: r.get(15)?,
                input_id: r.get(16)?,
                format_family: r.get(17)?,
                size_class: r.get(18)?,
                transport_profile: r.get(19)?,
                threads: u32::try_from(r.get::<_, i64>(20)?).unwrap_or(1),
                median_ns: u64::try_from(r.get::<_, i64>(21)?).unwrap_or(0),
                mad_ns: u64::try_from(r.get::<_, i64>(22)?).unwrap_or(0),
                src_mp_s: r.get(23)?,
                vm_hwm_bytes: u64::try_from(r.get::<_, i64>(24)?).unwrap_or(0),
                peak_live_bytes: u64::try_from(r.get::<_, i64>(25)?).unwrap_or(0),
                wsa: r.get(26)?,
                bytes_read: u64::try_from(r.get::<_, i64>(27)?).unwrap_or(0),
                read_amplification: r.get(28)?,
                ssimulacra2: r.get(29)?,
                butteraugli: r.get(30)?,
                de00_p95: r.get(31)?,
                total_energy_uj: r
                    .get::<_, Option<i64>>(32)?
                    .and_then(|v| u64::try_from(v).ok()),
                ratio_vs_baseline: None,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows
        .into_iter()
        .filter(|row| matches_filters(opts, &row.tier, &row.comparison_mode, &row.machine_id))
        .collect())
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some((values[mid - 1] + values[mid]) * 0.5)
    }
}

fn apply_within_stratum_baseline_ratios(rows: &mut [LeaderboardRow], baseline_binary_id: &str) {
    // Key strictly within identical (tier, comparison_mode, machine_id, host_env_sha256,
    // test_spec_sha256, input_spec_sha256, transport_profile, threads) so ratios NEVER
    // cross tiers, comparison modes, hosts, operations, or transport profiles.
    type BaselineKey = (String, String, String, String, String, String, String, u32);
    let mut base_samples: BTreeMap<BaselineKey, Vec<f64>> = BTreeMap::new();
    for row in rows.iter() {
        if row.binary_id == baseline_binary_id && row.src_mp_s > 0.0 {
            base_samples
                .entry((
                    row.tier.clone(),
                    row.comparison_mode.clone(),
                    row.machine_id.clone(),
                    row.host_env_sha256.clone(),
                    row.test_spec_sha256.clone(),
                    row.input_spec_sha256.clone(),
                    row.transport_profile.clone(),
                    row.threads,
                ))
                .or_default()
                .push(row.src_mp_s);
        }
    }
    let mut base_rates: BTreeMap<BaselineKey, f64> = BTreeMap::new();
    for (k, mut samples) in base_samples {
        if let Some(med) = median_f64(&mut samples)
            && med > 0.0
        {
            base_rates.insert(k, med);
        }
    }
    for row in rows.iter_mut() {
        let key = (
            row.tier.clone(),
            row.comparison_mode.clone(),
            row.machine_id.clone(),
            row.host_env_sha256.clone(),
            row.test_spec_sha256.clone(),
            row.input_spec_sha256.clone(),
            row.transport_profile.clone(),
            row.threads,
        );
        if let Some(&base_mp_s) = base_rates.get(&key)
            && base_mp_s > 0.0
        {
            row.ratio_vs_baseline = Some(row.src_mp_s / base_mp_s);
        }
    }
}

fn compute_stratum_rates(db: &TelemetryDb, rows: &[LeaderboardRow]) -> Result<Vec<StratumRateRow>> {
    // Fetch pixel workloads keyed strictly by input_spec_sha256 for exact harmonic mean Sum(W)/Sum(t)
    let mut px_map: BTreeMap<String, f64> = BTreeMap::new();
    let mut stmt = db
        .connection()
        .prepare("SELECT input_spec_sha256, width, height, frames FROM inputs")?;
    let mut q = stmt.query([])?;
    while let Some(r) = q.next()? {
        let input_sha: String = r.get(0)?;
        let w: i64 = r.get(1)?;
        let h: i64 = r.get(2)?;
        let f: i64 = r.get(3)?;
        let mp = ((w as f64) * (h as f64) * (f as f64)) / 1_000_000.0;
        px_map.insert(input_sha, mp);
    }

    #[derive(Default)]
    struct Acc {
        n: usize,
        sum_mp: f64,
        sum_sec: f64,
        sum_log_mp_s: f64,
        n_pos: usize,
        sum_log_ratio: f64,
        n_ratio: usize,
        sum_hwm: f64,
        sum_ra: f64,
        n_ra: usize,
    }

    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct StratumKey(
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        u32,
    );

    let mut groups: BTreeMap<StratumKey, Acc> = BTreeMap::new();
    for row in rows {
        let key = StratumKey(
            row.tier.clone(),
            row.comparison_mode.clone(),
            row.machine_id.clone(),
            row.test_id.clone(),
            row.library_name.clone(),
            row.binary_id.clone(),
            row.unsafe_tier.clone(),
            row.fairness_tier.clone(),
            row.corpus_slice.clone(),
            row.format_family.clone(),
            row.size_class.clone(),
            row.transport_profile.clone(),
            row.threads,
        );
        let acc = groups.entry(key).or_default();
        acc.n += 1;
        let mp = px_map.get(&row.input_spec_sha256).copied().unwrap_or(0.0);
        let sec = (row.median_ns as f64) * 1e-9;
        acc.sum_mp += mp;
        acc.sum_sec += sec;
        if row.src_mp_s > 0.0 {
            acc.sum_log_mp_s += row.src_mp_s.ln();
            acc.n_pos += 1;
        }
        if let Some(ratio) = row.ratio_vs_baseline
            && ratio > 0.0
        {
            acc.sum_log_ratio += ratio.ln();
            acc.n_ratio += 1;
        }
        acc.sum_hwm += row.vm_hwm_bytes as f64;
        if let Some(ra) = row.read_amplification {
            acc.sum_ra += ra;
            acc.n_ra += 1;
        }
    }

    let out = groups
        .into_iter()
        .map(|(k, acc)| {
            let harmonic = if acc.sum_sec > 0.0 {
                acc.sum_mp / acc.sum_sec
            } else {
                0.0
            };
            let geomean = if acc.n_pos > 0 {
                (acc.sum_log_mp_s / (acc.n_pos as f64)).exp()
            } else {
                0.0
            };
            let geomean_ratio =
                (acc.n_ratio > 0).then(|| (acc.sum_log_ratio / (acc.n_ratio as f64)).exp());
            StratumRateRow {
                tier: k.0,
                comparison_mode: k.1,
                machine_id: k.2,
                test_id: k.3,
                library_name: k.4,
                binary_id: k.5,
                unsafe_tier: k.6,
                fairness_tier: k.7,
                corpus_slice: k.8,
                format_family: k.9,
                size_class: k.10,
                transport_profile: k.11,
                threads: k.12,
                n_trials: acc.n,
                harmonic_src_mp_s: harmonic,
                geomean_src_mp_s: geomean,
                geomean_ratio_vs_baseline: geomean_ratio,
                avg_vm_hwm_bytes: acc.sum_hwm / (acc.n.max(1) as f64),
                avg_read_amplification: if acc.n_ra > 0 {
                    Some(acc.sum_ra / (acc.n_ra as f64))
                } else {
                    None
                },
            }
        })
        .collect();
    Ok(out)
}

fn query_sql_corpus_rates(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<SqlCorpusRateRow>> {
    // When comparison_mode or host_id filters are active, aggregate strictly over filtered
    // v_leaderboard rows so cross-mode/cross-host rows never leak into sql_corpus_rates.
    if opts.comparison_mode.is_some() || opts.host_id.is_some() {
        let lb = query_leaderboard(db, opts)?;
        #[derive(Default)]
        struct SqlAcc {
            n: usize,
            sum_mp_s: f64,
            min_mp_s: f64,
            max_mp_s: f64,
            sum_hwm: f64,
            sum_ra: f64,
            n_ra: usize,
            sum_log: f64,
            n_pos: usize,
        }
        type Key = (
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            String,
            u32,
        );
        let mut groups: BTreeMap<Key, SqlAcc> = BTreeMap::new();
        for r in lb {
            let k = (
                r.library_name,
                r.unsafe_tier,
                r.fairness_tier,
                r.corpus_slice,
                r.format_family,
                r.size_class,
                r.transport_profile,
                r.tier,
                r.threads,
            );
            let a = groups.entry(k).or_insert_with(|| SqlAcc {
                min_mp_s: f64::INFINITY,
                max_mp_s: f64::NEG_INFINITY,
                ..Default::default()
            });
            a.n += 1;
            a.sum_mp_s += r.src_mp_s;
            a.min_mp_s = a.min_mp_s.min(r.src_mp_s);
            a.max_mp_s = a.max_mp_s.max(r.src_mp_s);
            a.sum_hwm += r.vm_hwm_bytes as f64;
            if let Some(ra) = r.read_amplification {
                a.sum_ra += ra;
                a.n_ra += 1;
            }
            if r.src_mp_s > 0.0 {
                a.sum_log += r.src_mp_s.ln();
                a.n_pos += 1;
            }
        }
        return Ok(groups
            .into_iter()
            .map(|(k, a)| {
                let avg = a.sum_mp_s / (a.n.max(1) as f64);
                let gm = if a.n_pos > 0 {
                    (a.sum_log / (a.n_pos as f64)).exp()
                } else {
                    avg
                };
                SqlCorpusRateRow {
                    library_name: k.0,
                    unsafe_tier: k.1,
                    fairness_tier: k.2,
                    corpus_slice: k.3,
                    format_family: k.4,
                    size_class: k.5,
                    transport_profile: k.6,
                    tier: k.7,
                    threads: k.8,
                    n_trials: a.n,
                    avg_src_mp_s: avg,
                    min_src_mp_s: a.min_mp_s,
                    max_src_mp_s: a.max_mp_s,
                    avg_vm_hwm_bytes: a.sum_hwm / (a.n.max(1) as f64),
                    avg_read_amplification: if a.n_ra > 0 {
                        Some(a.sum_ra / (a.n_ra as f64))
                    } else {
                        None
                    },
                    geomean_src_mp_s: gm,
                }
            })
            .collect());
    }

    let geomeans = db.corpus_geomean_rates()?;
    let mut gm_map = BTreeMap::new();
    for g in geomeans {
        gm_map.insert(
            (
                g.library_name,
                g.unsafe_tier,
                g.fairness_tier,
                g.corpus_slice,
                g.format_family,
                g.size_class,
                g.transport_profile,
                g.tier,
                g.threads,
            ),
            g.geomean_src_mp_s,
        );
    }

    let mut stmt = db.connection().prepare(
        "SELECT
            library_name, unsafe_tier, fairness_tier, corpus_slice,
            format_family, size_class, transport_profile, tier, threads,
            n_trials, avg_src_mp_s, min_src_mp_s, max_src_mp_s,
            avg_vm_hwm_bytes, avg_read_amplification
         FROM v_corpus_rates
         ORDER BY tier ASC, library_name ASC, format_family ASC, size_class ASC",
    )?;

    let rows = stmt
        .query_map([], |r| {
            let library_name: String = r.get(0)?;
            let unsafe_tier: String = r.get(1)?;
            let fairness_tier: String = r.get(2)?;
            let corpus_slice: String = r.get(3)?;
            let format_family: String = r.get(4)?;
            let size_class: String = r.get(5)?;
            let transport_profile: String = r.get(6)?;
            let tier: String = r.get(7)?;
            let threads = u32::try_from(r.get::<_, i64>(8)?).unwrap_or(1);
            let n_trials = usize::try_from(r.get::<_, i64>(9)?).unwrap_or(0);
            let avg_src_mp_s: f64 = r.get(10)?;
            let min_src_mp_s: f64 = r.get(11)?;
            let max_src_mp_s: f64 = r.get(12)?;
            let avg_vm_hwm_bytes: f64 = r.get(13)?;
            let avg_read_amplification: Option<f64> = r.get(14)?;
            let gm = gm_map
                .get(&(
                    library_name.clone(),
                    unsafe_tier.clone(),
                    fairness_tier.clone(),
                    corpus_slice.clone(),
                    format_family.clone(),
                    size_class.clone(),
                    transport_profile.clone(),
                    tier.clone(),
                    threads,
                ))
                .copied()
                .unwrap_or(avg_src_mp_s);
            Ok(SqlCorpusRateRow {
                library_name,
                unsafe_tier,
                fairness_tier,
                corpus_slice,
                format_family,
                size_class,
                transport_profile,
                tier,
                threads,
                n_trials,
                avg_src_mp_s,
                min_src_mp_s,
                max_src_mp_s,
                avg_vm_hwm_bytes,
                avg_read_amplification,
                geomean_src_mp_s: gm,
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows
        .into_iter()
        .filter(|row| opts.tier.as_deref().is_none_or(|t| t == row.tier))
        .collect())
}

fn query_pareto(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<ParetoRow>> {
    let mut stmt = db.connection().prepare(
        "SELECT
            run_id, trial_id, binary_id, library_name, version_or_commit,
            unsafe_tier, tier, comparison_mode, format_family, size_class,
            machine_id, src_mp_s, vm_hwm_bytes, peak_live_bytes,
            total_energy_uj, edp_j_s, ssimulacra2, butteraugli, de00_p95,
            gpu_t_kernel_pipelined_ns, gpu_t_e2e_host_pinned_ns
         FROM v_pareto_slices
         ORDER BY tier ASC, comparison_mode ASC, machine_id ASC, src_mp_s DESC",
    )?;

    let rows = stmt
        .query_map([], |r| {
            Ok(ParetoRow {
                run_id: r.get(0)?,
                trial_id: r.get(1)?,
                binary_id: r.get(2)?,
                library_name: r.get(3)?,
                version_or_commit: r.get(4)?,
                unsafe_tier: r.get(5)?,
                tier: r.get(6)?,
                comparison_mode: r.get(7)?,
                format_family: r.get(8)?,
                size_class: r.get(9)?,
                machine_id: r.get(10)?,
                src_mp_s: r.get(11)?,
                vm_hwm_bytes: u64::try_from(r.get::<_, i64>(12)?).unwrap_or(0),
                peak_live_bytes: u64::try_from(r.get::<_, i64>(13)?).unwrap_or(0),
                total_energy_uj: r
                    .get::<_, Option<i64>>(14)?
                    .and_then(|v| u64::try_from(v).ok()),
                edp_j_s: r.get(15)?,
                ssimulacra2: r.get(16)?,
                butteraugli: r.get(17)?,
                de00_p95: r.get(18)?,
                gpu_t_kernel_pipelined_ns: r
                    .get::<_, Option<i64>>(19)?
                    .and_then(|v| u64::try_from(v).ok()),
                gpu_t_e2e_host_pinned_ns: r
                    .get::<_, Option<i64>>(20)?
                    .and_then(|v| u64::try_from(v).ok()),
            })
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows
        .into_iter()
        .filter(|row| matches_filters(opts, &row.tier, &row.comparison_mode, &row.machine_id))
        .collect())
}

fn query_regression(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<RegressionRow>> {
    let mut stmt = db.connection().prepare(
        "SELECT
            r.trial_date_utc, rn.git_sha, r.run_id, r.trial_id, b.binary_id,
            b.library_name, b.version_or_commit, b.unsafe_tier, m.machine_id,
            tr.host_env_sha256, r.median_ns, r.mad_ns, r.src_mp_s, r.vm_hwm_bytes,
            r.valid_for_ranking, r.budget_honored, r.crash_or_ub, r.leaked_bytes,
            t.tier, t.comparison_mode
         FROM results r
         JOIN runs rn    ON rn.run_id = r.run_id
         JOIN trials tr  ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN tests t    ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN machines m ON m.host_env_sha256 = tr.host_env_sha256
         ORDER BY r.trial_date_utc ASC, r.result_id ASC",
    )?;

    let rows = stmt
        .query_map([], |r| {
            let row = RegressionRow {
                trial_date_utc: r.get(0)?,
                git_sha: r.get(1)?,
                run_id: r.get(2)?,
                trial_id: r.get(3)?,
                binary_id: r.get(4)?,
                library_name: r.get(5)?,
                version_or_commit: r.get(6)?,
                unsafe_tier: r.get(7)?,
                machine_id: r.get(8)?,
                host_env_sha256: r.get(9)?,
                median_ns: u64::try_from(r.get::<_, i64>(10)?).unwrap_or(0),
                mad_ns: u64::try_from(r.get::<_, i64>(11)?).unwrap_or(0),
                src_mp_s: r.get(12)?,
                vm_hwm_bytes: u64::try_from(r.get::<_, i64>(13)?).unwrap_or(0),
                valid_for_ranking: r.get::<_, i64>(14)? != 0,
                budget_honored: r.get::<_, i64>(15)? != 0,
                crash_or_ub: r.get::<_, i64>(16)? != 0,
                leaked_bytes: u64::try_from(r.get::<_, i64>(17)?).unwrap_or(0),
            };
            let tier: String = r.get(18)?;
            let mode: String = r.get(19)?;
            Ok((row, tier, mode))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows
        .into_iter()
        .filter(|(row, tier, mode)| matches_filters(opts, tier, mode, &row.machine_id))
        .map(|(row, _, _)| row)
        .collect())
}

fn query_wasm(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<WasmBundleRow>> {
    let mut stmt = db.connection().prepare(
        "WITH latest_valid_wasm AS (
            SELECT
                r.*,
                ROW_NUMBER() OVER (
                    PARTITION BY r.trial_spec_sha256
                    ORDER BY r.trial_date_utc DESC, r.finished_at_utc DESC, r.result_id DESC
                ) AS rn
            FROM results r
            WHERE r.valid_for_ranking = 1
        )
        SELECT
            r.run_id, r.trial_date_utc, b.binary_id, b.library_name, b.version_or_commit,
            b.fairness_tier, b.wasm_features_profile, b.wasm_raw_bytes, b.wasm_gzip_bytes,
            b.wasm_brotli_bytes, m.wasm_host_kind, m.wasm_host_version,
            r.wasm_fetch_compile_ms, r.wasm_instantiate_ms, r.src_mp_s, r.vm_hwm_bytes,
            r.valid_for_ranking, t.tier, t.comparison_mode, m.machine_id
         FROM latest_valid_wasm r
         JOIN trials tr  ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN tests t    ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN machines m ON m.host_env_sha256 = tr.host_env_sha256
         WHERE r.rn = 1 AND (b.wasm_raw_bytes IS NOT NULL OR r.wasm_instantiate_ms IS NOT NULL)
         ORDER BY b.wasm_brotli_bytes ASC, r.src_mp_s DESC",
    )?;

    let rows = stmt
        .query_map([], |r| {
            let row = WasmBundleRow {
                run_id: r.get(0)?,
                trial_date_utc: r.get(1)?,
                binary_id: r.get(2)?,
                library_name: r.get(3)?,
                version_or_commit: r.get(4)?,
                fairness_tier: r.get(5)?,
                wasm_features_profile: r.get(6)?,
                wasm_raw_bytes: r
                    .get::<_, Option<i64>>(7)?
                    .and_then(|v| u64::try_from(v).ok()),
                wasm_gzip_bytes: r
                    .get::<_, Option<i64>>(8)?
                    .and_then(|v| u64::try_from(v).ok()),
                wasm_brotli_bytes: r
                    .get::<_, Option<i64>>(9)?
                    .and_then(|v| u64::try_from(v).ok()),
                wasm_host_kind: r.get(10)?,
                wasm_host_version: r.get(11)?,
                wasm_fetch_compile_ms: r.get(12)?,
                wasm_instantiate_ms: r.get(13)?,
                src_mp_s: r.get(14)?,
                vm_hwm_bytes: u64::try_from(r.get::<_, i64>(15)?).unwrap_or(0),
                valid_for_ranking: r.get::<_, i64>(16)? != 0,
            };
            let tier: String = r.get(17)?;
            let mode: String = r.get(18)?;
            let host: String = r.get(19)?;
            Ok((row, tier, mode, host))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows
        .into_iter()
        .filter(|(_, tier, mode, host)| matches_filters(opts, tier, mode, host))
        .map(|(row, _, _, _)| row)
        .collect())
}

fn query_safety(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<SafetyRow>> {
    let mut stmt = db.connection().prepare(
        "SELECT
            r.run_id, r.trial_id, b.binary_id, b.library_name, b.unsafe_tier,
            m.machine_id, i.corpus_slice, i.bomb_class, r.sanitizer_mode,
            r.fidelity_passed, r.budget_honored, r.leaked_bytes, r.crash_or_ub,
            r.abort_latency_ns, r.abort_peak_bytes, r.valid_for_ranking,
            r.raw_json, t.tier, t.comparison_mode
         FROM results r
         JOIN trials tr  ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN inputs i   ON i.input_spec_sha256 = tr.input_spec_sha256
         JOIN tests t    ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN machines m ON m.host_env_sha256 = tr.host_env_sha256
         WHERE i.corpus_slice = 'adversarial'
            OR i.bomb_class IS NOT NULL
            OR r.budget_honored = 0
            OR r.crash_or_ub = 1
            OR r.leaked_bytes > 0
         ORDER BY r.trial_date_utc DESC, r.result_id DESC",
    )?;

    let rows = stmt
        .query_map([], |r| {
            let raw_json: String = r.get(16)?;
            let invalid_reason = serde_json::from_str::<ResultsSpec>(&raw_json)
                .ok()
                .and_then(|res| res.invalid_reason);
            let row = SafetyRow {
                run_id: r.get(0)?,
                trial_id: r.get(1)?,
                binary_id: r.get(2)?,
                library_name: r.get(3)?,
                unsafe_tier: r.get(4)?,
                machine_id: r.get(5)?,
                corpus_slice: r.get(6)?,
                bomb_class: r.get(7)?,
                sanitizer_mode: r.get(8)?,
                fidelity_passed: r.get::<_, i64>(9)? != 0,
                budget_honored: r.get::<_, i64>(10)? != 0,
                leaked_bytes: u64::try_from(r.get::<_, i64>(11)?).unwrap_or(0),
                crash_or_ub: r.get::<_, i64>(12)? != 0,
                abort_latency_ns: r
                    .get::<_, Option<i64>>(13)?
                    .and_then(|v| u64::try_from(v).ok()),
                abort_peak_bytes: r
                    .get::<_, Option<i64>>(14)?
                    .and_then(|v| u64::try_from(v).ok()),
                valid_for_ranking: r.get::<_, i64>(15)? != 0,
                invalid_reason,
            };
            let tier: String = r.get(17)?;
            let mode: String = r.get(18)?;
            Ok((row, tier, mode))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(rows
        .into_iter()
        .filter(|(row, tier, mode)| matches_filters(opts, tier, mode, &row.machine_id))
        .map(|(row, _, _)| row)
        .collect())
}

fn matches_filters(opts: &ReportOptions, tier: &str, mode: &str, host: &str) -> bool {
    opts.tier.as_deref().is_none_or(|t| t == tier)
        && opts.comparison_mode.as_deref().is_none_or(|m| m == mode)
        && opts.host_id.as_deref().is_none_or(|h| h == host)
}

fn is_libimg_library(library_name: &str) -> bool {
    library_name != "libimg-bench-ref"
        && (library_name == "libimg" || library_name.starts_with("libimg-"))
}

const H4_REQUIRED_REGIMES: [MultiRepRegime; 6] = [
    MultiRepRegime::R0,
    MultiRepRegime::R1,
    MultiRepRegime::R2,
    MultiRepRegime::R3,
    MultiRepRegime::R4,
    MultiRepRegime::R5,
];
const H4_R4_DIRTY_SYNC_SLACK: f64 = 1.25;
const H4_R5_MIN_FG_GAIN_VS_R1: f64 = 3.0;
const H4_R5_MAX_WASTED_SYNC_RATIO: f64 = 0.20;

#[derive(Debug, Clone)]
struct H4Row {
    metrics: MultiRepMetrics,
    leaked_bytes: u64,
    fidelity_passed: bool,
    dirty_frac: Option<f64>,
    width: u32,
    height: u32,
}

/// Spec `H4` `O(d)` upper bound on `R4` `dirty_sync_ratio`:
/// `1.25 * max(d, tile_area / frame_area)` (capped at `1.0`; `0.0` when `d == 0.0`).
fn r4_dirty_sync_bound(dirty_frac: f64, width: u32, height: u32) -> Option<f64> {
    if !dirty_frac.is_finite() || !(0.0..=1.0).contains(&dirty_frac) {
        return None;
    }
    if dirty_frac == 0.0 {
        return Some(0.0);
    }
    let tile_edge = f64::from(libimg::CANONICAL_TILE_EDGE);
    let tile_area = tile_edge * tile_edge;
    let frame_area = f64::from(width) * f64::from(height);
    let tile_frac = if frame_area > 0.0 {
        (tile_area / frame_area).min(1.0)
    } else {
        1.0
    };
    Some((H4_R4_DIRTY_SYNC_SLACK * dirty_frac.max(tile_frac)).min(1.0))
}

fn load_h4_rows(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<H4Row>> {
    // Include `r.leaked_bytes > 0` and `r.fidelity_passed = 0` rows because `sqlite_v1.sql`
    // enforces `valid_for_ranking = 0` for them; filtering solely on `valid_for_ranking = 1`
    // would hide leaking or oracle-failing multi-rep trials from H4.
    let mut stmt = db.connection().prepare(
        "SELECT b.library_name, t.tier, t.comparison_mode, m.machine_id,
                r.leaked_bytes, r.fidelity_passed, r.raw_json, t.raw_json, i.width, i.height
         FROM results r
         JOIN trials tr   ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b  ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN tests t     ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN inputs i    ON i.input_spec_sha256 = tr.input_spec_sha256
         JOIN machines m  ON m.host_env_sha256 = tr.host_env_sha256
         WHERE r.valid_for_ranking = 1 OR r.leaked_bytes > 0 OR r.fidelity_passed = 0",
    )?;
    let mut rows = Vec::new();
    let mut q = stmt.query([])?;
    while let Some(row) = q.next()? {
        let lib: String = row.get(0)?;
        let tier: String = row.get(1)?;
        let mode: String = row.get(2)?;
        let host: String = row.get(3)?;
        if !is_libimg_library(&lib) || !matches_filters(opts, &tier, &mode, &host) {
            continue;
        }
        let sql_leaked = u64::try_from(row.get::<_, i64>(4)?).unwrap_or(u64::MAX);
        let sql_fidelity_passed = row.get::<_, i64>(5)? == 1;
        let res_json: String = row.get(6)?;
        let Ok(res) = serde_json::from_str::<ResultsSpec>(&res_json) else {
            continue;
        };
        let Some(metrics) = res.multi_rep else {
            continue;
        };
        let test_json: String = row.get(7)?;
        let test_spec: TestSpec =
            serde_json::from_str(&test_json).context("parsing TestSpec JSON for H4 gate")?;
        let dirty_frac = test_spec.multi_rep.and_then(|mr| mr.dirty_frac);
        let width = u32::try_from(row.get::<_, i64>(8)?).unwrap_or(0);
        let height = u32::try_from(row.get::<_, i64>(9)?).unwrap_or(0);
        rows.push(H4Row {
            metrics,
            leaked_bytes: res.leaked_bytes.max(sql_leaked),
            fidelity_passed: res.fidelity.passed && sql_fidelity_passed,
            dirty_frac,
            width,
            height,
        });
    }
    Ok(rows)
}

fn evaluate_h4_gate(rows: &[H4Row]) -> HypothesisGateResult {
    let (verdict, detail) = if rows.is_empty() {
        (
            GateVerdict::InsufficientData,
            "no multi_rep R0-R5 trials recorded".to_string(),
        )
    } else {
        let seen: BTreeSet<&'static str> = rows.iter().map(|r| r.metrics.regime.as_str()).collect();
        let missing_regimes: Vec<&'static str> = H4_REQUIRED_REGIMES
            .iter()
            .map(|r| r.as_str())
            .filter(|name| !seen.contains(name))
            .collect();
        let mut failures = Vec::new();
        let mut missing_metrics = 0usize;
        for row in rows {
            let m = &row.metrics;
            if row.leaked_bytes > 0 {
                failures.push(format!(
                    "{} leaked_bytes={}",
                    m.regime.as_str(),
                    row.leaked_bytes
                ));
            }
            if !row.fidelity_passed {
                failures.push(format!("{} fidelity failed", m.regime.as_str()));
            }
            if !m.retained_cache_ratio.is_finite()
                || m.retained_cache_ratio < 0.0
                || !m.cache_hit_rate.is_finite()
                || !(0.0..=1.0).contains(&m.cache_hit_rate)
            {
                failures.push(format!("{} invalid cache ratio", m.regime.as_str()));
            }
            match m.regime {
                MultiRepRegime::R4 => match m.dirty_sync_ratio {
                    None => missing_metrics += 1,
                    Some(ratio) => {
                        let d = row
                            .dirty_frac
                            .unwrap_or(crate::adapters::DEFAULT_MULTI_REP_DIRTY_FRAC);
                        match r4_dirty_sync_bound(d, row.width, row.height) {
                            Some(bound) if ratio.is_finite() && ratio >= 0.0 && ratio <= bound => {}
                            Some(bound) => {
                                failures.push(format!(
                                    "R4 dirty_sync_ratio={ratio:.4} outside [0, {bound:.4}] (d={d})"
                                ));
                            }
                            None => {
                                failures.push(format!("R4 invalid dirty_frac={d}"));
                            }
                        }
                    }
                },
                MultiRepRegime::R5 => {
                    match m.fg_gain_vs_r1 {
                        None => missing_metrics += 1,
                        Some(g) if !g.is_finite() || g < H4_R5_MIN_FG_GAIN_VS_R1 => {
                            failures.push(format!(
                                "R5 fg_gain_vs_r1={g:.2} < {H4_R5_MIN_FG_GAIN_VS_R1:.1}"
                            ));
                        }
                        Some(_) => {}
                    }
                    match m.wasted_sync_ratio {
                        None => missing_metrics += 1,
                        Some(w)
                            if !w.is_finite()
                                || !(0.0..=H4_R5_MAX_WASTED_SYNC_RATIO).contains(&w) =>
                        {
                            failures.push(format!(
                                "R5 wasted_sync_ratio={w:.4} outside [0, {H4_R5_MAX_WASTED_SYNC_RATIO:.2}]"
                            ));
                        }
                        Some(_) => {}
                    }
                    if m.cancel_latency_ns.is_none()
                        || m.fg_delta_p50_ns.is_none()
                        || m.fg_delta_p99_ns.is_none()
                    {
                        missing_metrics += 1;
                    }
                }
                _ => {}
            }
            if m.regime != MultiRepRegime::R5 && m.fg_gain_vs_r1.is_some_and(|g| !g.is_finite()) {
                failures.push(format!("{} fg_gain_vs_r1 is non-finite", m.regime.as_str()));
            }
        }
        if !failures.is_empty() {
            (
                GateVerdict::Fail,
                format!(
                    "{} H4 violation(s) across {} multi-rep trials: {}",
                    failures.len(),
                    rows.len(),
                    failures.join("; ")
                ),
            )
        } else if !missing_regimes.is_empty() {
            (
                GateVerdict::InsufficientData,
                format!(
                    "missing multi_rep regimes: {} (found {} trials)",
                    missing_regimes.join(", "),
                    rows.len()
                ),
            )
        } else if missing_metrics > 0 {
            (
                GateVerdict::InsufficientData,
                format!(
                    "{missing_metrics} required R4/R5 multi_rep metric(s) missing across {} trials",
                    rows.len()
                ),
            )
        } else {
            (
                GateVerdict::Pass,
                format!(
                    "all 6 regimes (R0-R5, {} trials) pass leak=0, R4 O(d) dirty_sync_ratio, R5 gain>={H4_R5_MIN_FG_GAIN_VS_R1:.1}x & wasted<={H4_R5_MAX_WASTED_SYNC_RATIO:.2}",
                    rows.len()
                ),
            )
        }
    };
    HypothesisGateResult {
        id: "H4".to_string(),
        claim: "R0-R5 multi-rep store & passive idle sync accelerate edits without hidden cost"
            .to_string(),
        verdict,
        sample_count: rows.len(),
        detail,
    }
}

struct H6Row {
    trial_id: String,
    gpu: Option<libimg_bench_schema::GpuTimingMetrics>,
    leaked_bytes: u64,
    crash_or_ub: bool,
    budget_honored: bool,
    fidelity_passed: bool,
    vram_peak_bytes: Option<u64>,
    h2d_bytes: Option<u64>,
    d2h_bytes: Option<u64>,
    expected_dst_bytes: Option<u64>,
}

fn sample_type_byte_width(sample_type: &str) -> Option<u64> {
    match sample_type {
        "u8" | "i8" => Some(1),
        "u16" | "i16" | "f16" | "u10" | "u12" | "u14" => Some(2),
        "u32" | "i32" | "f32" => Some(4),
        "f64" => Some(8),
        _ => None,
    }
}

fn checked_input_dst_bytes(
    width: i64,
    height: i64,
    frames: i64,
    channels: i64,
    sample_type: &str,
) -> Option<u64> {
    let w = u64::try_from(width).ok()?;
    let h = u64::try_from(height).ok()?;
    let f = u64::try_from(frames).ok()?;
    let c = u64::try_from(channels).ok()?;
    let bps = sample_type_byte_width(sample_type)?;
    if w == 0 || h == 0 || f == 0 || c == 0 {
        return None;
    }
    w.checked_mul(h)?
        .checked_mul(f)?
        .checked_mul(c)?
        .checked_mul(bps)
}

fn load_h6_rows(db: &TelemetryDb, opts: &ReportOptions) -> Result<Vec<H6Row>> {
    // Include invalid rows (`leaked_bytes > 0`, `fidelity_passed = 0`, `budget_honored = 0`,
    // `crash_or_ub = 1`) so failing GPU trials are never hidden behind `valid_for_ranking = 1`.
    let mut stmt = db.connection().prepare(
        "SELECT b.library_name, b.binary_id, t.tier, t.comparison_mode, m.machine_id,
                b.raw_json, r.leaked_bytes, r.crash_or_ub, r.budget_honored,
                r.fidelity_passed, r.raw_json,
                i.width, i.height, i.frames, i.channels, i.sample_type, t.raw_json
         FROM results r
         JOIN trials tr   ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b  ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN tests t     ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN inputs i    ON i.input_spec_sha256 = tr.input_spec_sha256
         JOIN machines m  ON m.host_env_sha256 = tr.host_env_sha256
         WHERE r.valid_for_ranking = 1
            OR r.leaked_bytes > 0
            OR r.fidelity_passed = 0
            OR r.budget_honored = 0
            OR r.crash_or_ub = 1
         ORDER BY r.finished_at_utc ASC, r.result_id ASC",
    )?;
    let mut rows = Vec::new();
    let mut q = stmt.query([])?;
    while let Some(row) = q.next()? {
        let lib: String = row.get(0)?;
        let bin_id: String = row.get(1)?;
        let tier: String = row.get(2)?;
        let mode: String = row.get(3)?;
        let host: String = row.get(4)?;
        let is_libimg_gpu_lib = lib == "libimg" || lib == "libimg-wgpu";
        if !is_libimg_gpu_lib || !matches_filters(opts, &tier, &mode, &host) {
            continue;
        }
        let bin_json: String = row.get(5)?;
        let sql_leaked = u64::try_from(row.get::<_, i64>(6)?).unwrap_or(u64::MAX);
        let sql_crash = row.get::<_, i64>(7)? != 0;
        let sql_budget = row.get::<_, i64>(8)? == 1;
        let sql_fidelity = row.get::<_, i64>(9)? == 1;
        let res_json: String = row.get(10)?;
        let Ok(res) = serde_json::from_str::<ResultsSpec>(&res_json) else {
            continue;
        };
        let has_gpu_backend_tuning = serde_json::from_str::<serde_json::Value>(&bin_json)
            .ok()
            .and_then(|v| {
                v.get("runtime_tuning")
                    .and_then(|rt| rt.get("backend"))
                    .and_then(serde_json::Value::as_str)
                    .map(|b| matches!(b, "wgpu" | "gpu"))
            })
            .unwrap_or(false);
        let is_gpu_binary =
            bin_id.starts_with("libimg-wgpu") || lib == "libimg-wgpu" || has_gpu_backend_tuning;
        if res.timing.gpu.is_none() && !is_gpu_binary {
            continue;
        }
        let test_json: String = row.get(16)?;
        let is_smartraw = serde_json::from_str::<serde_json::Value>(&test_json)
            .ok()
            .and_then(|v| {
                v.get("operation")
                    .and_then(|op| op.get("nodes"))
                    .and_then(serde_json::Value::as_array)
                    .map(|nodes| {
                        nodes.iter().any(|n| {
                            n.get("op").and_then(serde_json::Value::as_str) == Some("smartraw")
                        })
                    })
            })
            .unwrap_or(false);
        let expected_dst_bytes = if is_smartraw {
            // SmartRAW demosaics a single-plane CFA mosaic into one RGBA f32 frame.
            checked_input_dst_bytes(row.get(11)?, row.get(12)?, 1, 4, "f32")
        } else {
            checked_input_dst_bytes(
                row.get(11)?,
                row.get(12)?,
                row.get(13)?,
                row.get(14)?,
                &row.get::<_, String>(15)?,
            )
        };
        rows.push(H6Row {
            trial_id: res.trial_id,
            gpu: res.timing.gpu,
            leaked_bytes: res.leaked_bytes.max(sql_leaked),
            crash_or_ub: res.crash_or_ub || sql_crash,
            budget_honored: res.budget_honored && sql_budget,
            fidelity_passed: res.fidelity.passed && sql_fidelity,
            vram_peak_bytes: res.memory.vram_peak_bytes,
            h2d_bytes: res.memory.h2d_bytes,
            d2h_bytes: res.memory.d2h_bytes,
            expected_dst_bytes,
        });
    }
    Ok(rows)
}

fn check_h6_row(row: &H6Row) -> std::result::Result<(), String> {
    let Some(ref g) = row.gpu else {
        return Err("missing timing.gpu payload".to_string());
    };
    if g.t_cold_init_ns == 0
        || g.t_kernel_pipelined_ns == 0
        || g.t_e2e_host_pageable_ns == 0
        || g.t_e2e_host_pinned_ns == 0
    {
        return Err(format!(
            "zero 3-number field (cold={}, kernel={}, pageable={}, pinned={})",
            g.t_cold_init_ns,
            g.t_kernel_pipelined_ns,
            g.t_e2e_host_pageable_ns,
            g.t_e2e_host_pinned_ns
        ));
    }
    if g.t_e2e_unified_shared_ns == Some(0) {
        return Err("t_e2e_unified_shared_ns == 0".to_string());
    }
    if g.t_chain_k_ns.is_none_or(|v| v == 0) {
        return Err(format!("t_chain_k_ns invalid ({:?})", g.t_chain_k_ns));
    }
    if row.crash_or_ub {
        return Err("crash_or_ub=true".to_string());
    }
    if !row.budget_honored {
        return Err("budget_honored=false".to_string());
    }
    if row.leaked_bytes > 0 {
        return Err(format!("leaked_bytes={}", row.leaked_bytes));
    }
    if !row.fidelity_passed {
        return Err("fidelity.passed=false".to_string());
    }
    if row.vram_peak_bytes.is_none_or(|v| v == 0) {
        return Err(format!(
            "vram_peak_bytes invalid ({:?})",
            row.vram_peak_bytes
        ));
    }
    if row.h2d_bytes.is_none_or(|v| v == 0) {
        return Err(format!("h2d_bytes invalid ({:?})", row.h2d_bytes));
    }
    let Some(dst_bytes) = row.expected_dst_bytes else {
        return Err("unable to compute expected dst_bytes for input".to_string());
    };
    let Some(d2h_bytes) = row.d2h_bytes else {
        return Err("missing memory.d2h_bytes".to_string());
    };
    if d2h_bytes == 0 {
        return Err("memory.d2h_bytes == 0".to_string());
    }
    if d2h_bytes > dst_bytes {
        return Err(format!(
            "silent readback detected (d2h_bytes={d2h_bytes} > dst_bytes={dst_bytes})"
        ));
    }
    Ok(())
}

fn evaluate_h6_gate(rows: &[H6Row]) -> HypothesisGateResult {
    let claim =
        "Portable wgpu GPU path reports 3-number timing with zero silent readbacks".to_string();
    if rows.is_empty() {
        return HypothesisGateResult {
            id: "H6".to_string(),
            claim,
            verdict: GateVerdict::InsufficientData,
            sample_count: 0,
            detail: "no GPU 3-number timing trials recorded".to_string(),
        };
    }

    let mut failures = Vec::new();
    let mut kern_ns = Vec::with_capacity(rows.len());
    let mut pin_ns = Vec::with_capacity(rows.len());
    let mut chain_ns = Vec::with_capacity(rows.len());
    for row in rows {
        match check_h6_row(row) {
            Ok(()) => {
                if let Some(ref g) = row.gpu {
                    kern_ns.push(g.t_kernel_pipelined_ns);
                    pin_ns.push(g.t_e2e_host_pinned_ns);
                    if let Some(c) = g.t_chain_k_ns {
                        chain_ns.push(c);
                    }
                }
            }
            Err(reason) => failures.push(format!("{}: {reason}", row.trial_id)),
        }
    }

    let (verdict, detail) = if failures.is_empty() {
        kern_ns.sort_unstable();
        pin_ns.sort_unstable();
        chain_ns.sort_unstable();
        let med_ms = |v: &[u64]| (crate::stats::median_sorted_u64(v) as f64) / 1_000_000.0;
        (
            GateVerdict::Pass,
            format!(
                "all {} GPU trials pass 3-number + chain_k timing, oracle fidelity, 0 leaks, 0 silent readbacks (d2h<=dst; median kernel={:.3}ms, pinned_e2e={:.3}ms, chain_k={:.3}ms)",
                rows.len(),
                med_ms(&kern_ns),
                med_ms(&pin_ns),
                med_ms(&chain_ns),
            ),
        )
    } else {
        (
            GateVerdict::Fail,
            format!(
                "{}/{} GPU trials failed H6 ({})",
                failures.len(),
                rows.len(),
                failures[0]
            ),
        )
    };

    HypothesisGateResult {
        id: "H6".to_string(),
        claim,
        verdict,
        sample_count: rows.len(),
        detail,
    }
}

fn evaluate_hypotheses(
    db: &TelemetryDb,
    opts: &ReportOptions,
    leaderboard: &[LeaderboardRow],
    _stratum_rates: &[StratumRateRow],
    wasm: &[WasmBundleRow],
    safety: &[SafetyRow],
) -> Result<Vec<HypothesisGateResult>> {
    // Load latest valid ResultsSpec filtered identically to active (tier, comparison_mode, host_id)
    let mut raw_results = Vec::<(String, String, ResultsSpec)>::new();
    let mut stmt = db.connection().prepare(
        "SELECT b.library_name, t.tier, t.comparison_mode, m.machine_id, r.raw_json
         FROM results r
         JOIN trials tr   ON tr.trial_spec_sha256 = r.trial_spec_sha256
         JOIN binaries b  ON b.binary_spec_sha256 = tr.binary_spec_sha256
         JOIN tests t     ON t.test_spec_sha256 = tr.test_spec_sha256
         JOIN machines m  ON m.host_env_sha256 = tr.host_env_sha256
         WHERE r.valid_for_ranking = 1",
    )?;
    let mut q = stmt.query([])?;
    while let Some(row) = q.next()? {
        let lib: String = row.get(0)?;
        let tier: String = row.get(1)?;
        let mode: String = row.get(2)?;
        let host: String = row.get(3)?;
        if !matches_filters(opts, &tier, &mode, &host) {
            continue;
        }
        let json: String = row.get(4)?;
        if let Ok(parsed) = serde_json::from_str::<ResultsSpec>(&json) {
            raw_results.push((lib, tier, parsed));
        }
    }

    let mut gates = Vec::with_capacity(11);

    // H1: Paired libimg-safe + libimg-native-simd Tier 1 speed vs baselines
    {
        let t1_libimg: Vec<_> = leaderboard
            .iter()
            .filter(|r| r.tier == "micro_kernel" && r.library_name == "libimg")
            .collect();
        let safe_ratios: Vec<f64> = t1_libimg
            .iter()
            .filter(|r| r.unsafe_tier == "forbid_unsafe")
            .filter_map(|r| r.ratio_vs_baseline)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let simd_ratios: Vec<f64> = t1_libimg
            .iter()
            .filter(|r| r.unsafe_tier == "isolated_simd_asm")
            .filter_map(|r| r.ratio_vs_baseline)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let paired_count = safe_ratios.len() + simd_ratios.len();
        let (verdict, detail) = if safe_ratios.is_empty() || simd_ratios.is_empty() {
            (
                GateVerdict::InsufficientData,
                format!(
                    "need paired forbid_unsafe + isolated_simd_asm Tier 1 trials with baseline ratio (forbid_unsafe={}, isolated_simd_asm={}, total_libimg_rows={})",
                    safe_ratios.len(),
                    simd_ratios.len(),
                    t1_libimg.len()
                ),
            )
        } else {
            let safe_gm = geometric_mean(&safe_ratios);
            let simd_gm = geometric_mean(&simd_ratios);
            let all_ratios: Vec<f64> = safe_ratios
                .iter()
                .chain(simd_ratios.iter())
                .copied()
                .collect();
            let gm = geometric_mean(&all_ratios);
            if safe_gm >= 0.90 && simd_gm >= 0.90 && gm >= 0.90 {
                (
                    GateVerdict::Pass,
                    format!(
                        "paired Tier 1 geomean ratio={gm:.3}x (forbid_unsafe={safe_gm:.3}x [n={}], isolated_simd_asm={simd_gm:.3}x [n={}], >= 0.90x)",
                        safe_ratios.len(),
                        simd_ratios.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "paired Tier 1 geomean ratio={gm:.3}x (forbid_unsafe={safe_gm:.3}x [n={}], isolated_simd_asm={simd_gm:.3}x [n={}], requires both >= 0.90x)",
                        safe_ratios.len(),
                        simd_ratios.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H1".to_string(),
            claim: "Paired safe vs isolated-SIMD codecs/kernels match C/C++ ceilings".to_string(),
            verdict,
            sample_count: paired_count,
            detail,
        });
    }

    // H2: Bounded-memory streaming (wsa < 1.0, temp_disk_bytes == 0)
    {
        let streaming: Vec<_> = raw_results
            .iter()
            .filter(|(lib, tier, r)| {
                lib == "libimg"
                    && (tier == "pipeline" || tier == "e2e_serving")
                    && r.abort_latency_ns.is_none()
                    && r.throughput.fusion_speedup.is_none()
                    && matches!(
                        r.transport.profile,
                        libimg_bench_schema::TransportProfile::TStream
                            | libimg_bench_schema::TransportProfile::TColdOoc
                    )
            })
            .collect();
        let (verdict, detail) = if streaming.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no Tier 2/3 libimg streaming results".to_string(),
            )
        } else {
            let bad = streaming
                .iter()
                .filter(|(_, _, r)| r.memory.wsa >= 1.0 || r.memory.temp_disk_bytes > 0)
                .count();
            if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "all {} streaming trials satisfy wsa < 1.0 and temp_disk_bytes == 0",
                        streaming.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} streaming trials violated wsa < 1.0 or temp_disk_bytes == 0",
                        streaming.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H2".to_string(),
            claim: "True bounded-memory streaming (WSA < 1.0, zero temp disk spill)".to_string(),
            verdict,
            sample_count: streaming.len(),
            detail,
        });
    }

    // H3: Zero-JIT DAG fusion speedup >= 1.5x, dram_amplification <= 1.3x
    {
        let fused: Vec<_> = raw_results
            .iter()
            .filter(|(lib, tier, r)| {
                lib == "libimg" && tier == "pipeline" && r.throughput.fusion_speedup.is_some()
            })
            .collect();
        let (verdict, detail) = if fused.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no pipeline fusion_speedup trials recorded".to_string(),
            )
        } else {
            let bad = fused
                .iter()
                .filter(|(_, _, r)| {
                    r.throughput.fusion_speedup.unwrap_or(0.0) < 1.5
                        || r.throughput.dram_amplification.is_some_and(|d| d > 1.3)
                })
                .count();
            if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "all {} fused pipeline trials hit >= 1.5x fusion speedup",
                        fused.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} fused trials below 1.5x speedup or >1.3x DRAM amp",
                        fused.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H3".to_string(),
            claim: "Zero-JIT continuation-passing DAG fusion >= 1.5x unfused".to_string(),
            verdict,
            sample_count: fused.len(),
            detail,
        });
    }

    // H4: Six-regime (R0-R5) multi-rep store
    {
        let h4_rows = load_h4_rows(db, opts)?;
        gates.push(evaluate_h4_gate(&h4_rows));
    }

    // H5: Sparse mask P1-P9 overhead_at_full <= 1.03 & speedup_vs_dense >= 8x at alpha=1%
    {
        let sm: Vec<_> = raw_results
            .iter()
            .filter(|(lib, _, r)| lib == "libimg" && r.sparse_mask.is_some())
            .collect();
        let (verdict, detail) = if sm.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no sparse_mask trials recorded".to_string(),
            )
        } else {
            let bad = sm
                .iter()
                .filter(|(_, _, r)| {
                    let s = r.sparse_mask.as_ref().expect("filtered");
                    let full_bad = (s.alpha - 1.0).abs() < 1e-6
                        && s.overhead_at_full.is_some_and(|o| o > 1.03);
                    let sparse_bad = (s.alpha - 0.01).abs() < 1e-6
                        && s.speedup_vs_dense.is_some_and(|sp| sp < 8.0);
                    full_bad || sparse_bad
                })
                .count();
            if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "{} sparse-mask trials satisfy overhead<=1.03 & 1%-sparse>=8x",
                        sm.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} sparse-mask trials missed overhead or 8x speedup gate",
                        sm.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H5".to_string(),
            claim: "Separate-slab 64x64 sparse masks dominate dense & RLE extremes".to_string(),
            verdict,
            sample_count: sm.len(),
            detail,
        });
    }

    // H6: Portable wgpu GPU 3-number core accounting & zero silent readbacks
    {
        let h6_rows = load_h6_rows(db, opts)?;
        gates.push(evaluate_h6_gate(&h6_rows));
    }

    // H7: Web/WASM bundle size & SIMD128
    {
        let libimg_wasm: Vec<_> = wasm
            .iter()
            .filter(|w| is_libimg_library(&w.library_name))
            .collect();
        let (verdict, detail) = if libimg_wasm.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no libimg WASM bundle trials recorded".to_string(),
            )
        } else {
            let missing_size = libimg_wasm
                .iter()
                .filter(|w| w.wasm_brotli_bytes.is_none())
                .count();
            let bad = libimg_wasm
                .iter()
                .filter(
                    |w| match (w.wasm_features_profile.as_deref(), w.wasm_brotli_bytes) {
                        (Some("minimal"), Some(b)) => b > 250 * 1024,
                        (Some("web_default"), Some(b)) => b > 600 * 1024,
                        _ => false,
                    },
                )
                .count();
            if missing_size > 0 {
                (
                    GateVerdict::InsufficientData,
                    format!(
                        "{missing_size}/{} WASM bundle trials missing wasm_brotli_bytes",
                        libimg_wasm.len()
                    ),
                )
            } else if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "{} WASM bundle trials within Brotli size caps",
                        libimg_wasm.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} WASM bundle trials exceeded Brotli size caps",
                        libimg_wasm.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H7".to_string(),
            claim: "Tier-1 Web/WASM meets Brotli size & SIMD128 speedup caps".to_string(),
            verdict,
            sample_count: libimg_wasm.len(),
            detail,
        });
    }

    // H8: T_range_http read amplification <= 1.5 & fraction < 0.03
    {
        let range: Vec<_> = raw_results
            .iter()
            .filter(|(lib, _, r)| {
                lib == "libimg"
                    && matches!(
                        r.transport.profile,
                        libimg_bench_schema::TransportProfile::TRangeHttp
                    )
            })
            .collect();
        let (verdict, detail) = if range.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no T_range_http trials recorded".to_string(),
            )
        } else {
            let bad = range
                .iter()
                .filter(|(_, _, r)| {
                    r.transport.file_fraction_read >= 0.03
                        || r.transport.read_amplification.is_some_and(|a| a > 1.5)
                        || r.transport.range_requests > 3
                })
                .count();
            if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "{} T_range_http trials satisfy fraction<0.03 & amp<=1.5x",
                        range.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} T_range_http trials exceeded range/read_amp limits",
                        range.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H8".to_string(),
            claim: "Vectored gap-coalesced range transport achieves <=1.5x read amplification"
                .to_string(),
            verdict,
            sample_count: range.len(),
            detail,
        });
    }

    // H9: Clean-room libimg-raw unpack & DNG 1.7.1 de00
    {
        let raw_trials: Vec<_> = raw_results
            .iter()
            .filter(|(lib, _, _)| lib == "libimg-raw")
            .collect();
        let (verdict, detail) = if raw_trials.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no libimg-raw trials recorded".to_string(),
            )
        } else {
            let bad = raw_trials
                .iter()
                .filter(|(_, _, r)| {
                    !r.fidelity.passed
                        || r.fidelity.de00_p95.is_some_and(|d| d >= 0.5)
                        || r.fidelity.de00_max.is_some_and(|d| d >= 1.0)
                })
                .count();
            if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "{} libimg-raw trials pass fidelity & de00 gates",
                        raw_trials.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} libimg-raw trials failed fidelity/de00",
                        raw_trials.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H9".to_string(),
            claim: "Clean-room libimg-raw unpack & DNG develop reach C++ parity".to_string(),
            verdict,
            sample_count: raw_trials.len(),
            detail,
        });
    }

    // H10: M x N serving
    {
        let serving: Vec<_> = raw_results
            .iter()
            .filter(|(lib, tier, r)| {
                is_libimg_library(lib) && tier == "e2e_serving" && r.timing.serving.is_some()
            })
            .collect();
        let (verdict, detail) = if serving.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no Tier 3 e2e_serving trials recorded".to_string(),
            )
        } else {
            let bad = serving
                .iter()
                .filter(|(_, _, r)| {
                    r.timing
                        .serving
                        .as_ref()
                        .is_some_and(|s| s.error_rate > 0.0)
                })
                .count();
            if bad == 0 {
                (
                    GateVerdict::Pass,
                    format!(
                        "{} serving trials recorded with error_rate == 0",
                        serving.len()
                    ),
                )
            } else {
                (
                    GateVerdict::Fail,
                    format!(
                        "{bad}/{} serving trials had non-zero error_rate",
                        serving.len()
                    ),
                )
            }
        };
        gates.push(HypothesisGateResult {
            id: "H10".to_string(),
            claim: "Two-level M x N serving achieves bounded tail latency & zero error rate"
                .to_string(),
            verdict,
            sample_count: serving.len(),
            detail,
        });
    }

    // H11: Adversarial bomb & OSS-Fuzz safety gate (scoped strictly to libimg binaries)
    {
        let libimg_safety: Vec<_> = safety
            .iter()
            .filter(|s| is_libimg_library(&s.library_name))
            .collect();
        let (verdict, detail) = if libimg_safety.is_empty() {
            (
                GateVerdict::InsufficientData,
                "no adversarial / bomb safety trials recorded for libimg".to_string(),
            )
        } else {
            let violations: Vec<_> = libimg_safety
                .iter()
                .filter(|s| {
                    let is_adversarial = s.corpus_slice == "adversarial" || s.bomb_class.is_some();
                    let unrejected = is_adversarial && !s.fidelity_passed;
                    let basic_fail = !s.budget_honored || s.crash_or_ub || s.leaked_bytes > 0;
                    let is_b1_b10 = s.bomb_class.as_deref().is_some_and(|b| b.starts_with('b'));
                    let header_slow =
                        is_b1_b10 && s.abort_latency_ns.is_some_and(|ns| ns >= 100_000);
                    let header_big =
                        is_b1_b10 && s.abort_peak_bytes.is_some_and(|bytes| bytes >= 65_536);
                    unrejected || basic_fail || header_slow || header_big
                })
                .collect();
            if !violations.is_empty() {
                (
                    GateVerdict::Fail,
                    format!(
                        "{}/{} libimg adversarial safety trials failed rejection, budget, crash/UB, leak, or <100us/<64KiB header-abort bounds",
                        violations.len(),
                        libimg_safety.len()
                    ),
                )
            } else {
                let missing_abort_metrics = libimg_safety
                    .iter()
                    .filter(|s| {
                        s.bomb_class.as_deref().is_some_and(|b| b.starts_with('b'))
                            && (s.abort_latency_ns.is_none() || s.abort_peak_bytes.is_none())
                    })
                    .count();
                if missing_abort_metrics > 0 {
                    (
                        GateVerdict::InsufficientData,
                        format!(
                            "{}/{} libimg B1-B10 trials omit abort_latency_ns or abort_peak_bytes",
                            missing_abort_metrics,
                            libimg_safety.len()
                        ),
                    )
                } else {
                    (
                        GateVerdict::Pass,
                        format!(
                            "all {} libimg adversarial trials honored budgets with 0 crashes/UB/leaks and <100us/<64KiB header abort",
                            libimg_safety.len()
                        ),
                    )
                }
            }
        };
        gates.push(HypothesisGateResult {
            id: "H11".to_string(),
            claim: "100% memory-safe deterministic rejection across OSS-Fuzz & B1-B10 bombs"
                .to_string(),
            verdict,
            sample_count: libimg_safety.len(),
            detail,
        });
    }

    Ok(gates)
}

fn geometric_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = values.iter().filter(|&&v| v > 0.0).map(|v| v.ln()).sum();
    let cnt = values.iter().filter(|&&v| v > 0.0).count();
    if cnt == 0 {
        0.0
    } else {
        (sum_ln / (cnt as f64)).exp()
    }
}

pub fn render_report(out: &ReportOutput, opts: &ReportOptions) -> Result<String> {
    render_report_views(out, &[opts.view], opts.format)
}

pub fn render_report_views(
    out: &ReportOutput,
    views: &[ReportView],
    format: ReportFormat,
) -> Result<String> {
    let active: Vec<ReportView> = if views.is_empty() {
        vec![ReportView::Leaderboard]
    } else {
        views.to_vec()
    };
    match format {
        ReportFormat::Json => Ok(serde_json::to_string_pretty(out)?),
        ReportFormat::Md => Ok(render_markdown(out, &active)),
        ReportFormat::Csv => {
            if active.len() > 1 {
                bail!(
                    "CSV format supports a single --view at a time (use md or json for multiple views)"
                );
            }
            let opts = ReportOptions {
                view: active[0],
                format,
                ..Default::default()
            };
            Ok(render_csv(out, &opts))
        }
    }
}

fn render_markdown(out: &ReportOutput, views: &[ReportView]) -> String {
    let mut s = String::new();
    let show = |v: ReportView| views.contains(&ReportView::All) || views.contains(&v);

    if show(ReportView::Leaderboard) {
        let _ = writeln!(
            s,
            "## Leaderboard (Partitioned by Tier / Comparison Mode / Host)\n"
        );
        if out.leaderboard.is_empty() {
            let _ = writeln!(s, "_No valid ranking rows found._\n");
        } else {
            let mut grouped: BTreeMap<(&str, &str, &str), Vec<&LeaderboardRow>> = BTreeMap::new();
            for row in &out.leaderboard {
                grouped
                    .entry((&row.tier, &row.comparison_mode, &row.machine_id))
                    .or_default()
                    .push(row);
            }
            for ((tier, mode, host), rows) in grouped {
                let _ = writeln!(s, "### Stratum: `{tier}` | `{mode}` | host `{host}`\n");
                let _ = writeln!(
                    s,
                    "| Trial | Binary | Library | Unsafe | Fairness | Format | Size | Threads | Median (ms) | Src MP/s | VmHWM (MiB) | Ratio |"
                );
                let _ = writeln!(
                    s,
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
                );
                for r in rows {
                    let ratio = r
                        .ratio_vs_baseline
                        .map(|v| format!("{v:.2}x"))
                        .unwrap_or_else(|| "-".to_string());
                    let _ = writeln!(
                        s,
                        "| {} | {} | {} | {} | {} | {} | {} | {} | {:.3} | {:.2} | {:.2} | {} |",
                        r.trial_id,
                        r.binary_id,
                        r.library_name,
                        r.unsafe_tier,
                        r.fairness_tier,
                        r.format_family,
                        r.size_class,
                        r.threads,
                        (r.median_ns as f64) / 1e6,
                        r.src_mp_s,
                        (r.vm_hwm_bytes as f64) / (1024.0 * 1024.0),
                        ratio
                    );
                }
                let _ = writeln!(s);
            }
        }
    }

    if show(ReportView::CorpusRates) {
        let _ = writeln!(
            s,
            "## Corpus Rates (Harmonic & Geomean, Stratum-Separated)\n"
        );
        if out.stratum_rates.is_empty() {
            let _ = writeln!(s, "_No corpus rate rows found._\n");
        } else {
            let _ = writeln!(
                s,
                "| Tier | Mode | Host | Test | Library | Binary | Unsafe | Slice | Format | Size | Transport | Threads | N | Harmonic MP/s | Geomean MP/s | Avg VmHWM (MiB) |"
            );
            let _ = writeln!(
                s,
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
            );
            for r in &out.stratum_rates {
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {:.2} | {:.2} |",
                    r.tier,
                    r.comparison_mode,
                    r.machine_id,
                    r.test_id,
                    r.library_name,
                    r.binary_id,
                    r.unsafe_tier,
                    r.corpus_slice,
                    r.format_family,
                    r.size_class,
                    r.transport_profile,
                    r.threads,
                    r.n_trials,
                    r.harmonic_src_mp_s,
                    r.geomean_src_mp_s,
                    r.avg_vm_hwm_bytes / (1024.0 * 1024.0)
                );
            }
            let _ = writeln!(s);
        }
    }

    if show(ReportView::Pareto) {
        let _ = writeln!(s, "## Pareto Frontier (`v_pareto_slices`)\n");
        if out.pareto.is_empty() {
            let _ = writeln!(s, "_No Pareto rows found._\n");
        } else {
            let _ = writeln!(
                s,
                "| Tier | Mode | Host | Binary | Format | Size | Src MP/s | VmHWM (MiB) | SSIMULACRA2 | Butteraugli | Energy (mJ) |"
            );
            let _ = writeln!(
                s,
                "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
            );
            for r in &out.pareto {
                let ssim = r
                    .ssimulacra2
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "-".to_string());
                let butt = r
                    .butteraugli
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "-".to_string());
                let mj = r
                    .total_energy_uj
                    .map(|v| format!("{:.2}", (v as f64) / 1000.0))
                    .unwrap_or_else(|| "-".to_string());
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} | {} | {:.2} | {:.2} | {} | {} | {} |",
                    r.tier,
                    r.comparison_mode,
                    r.machine_id,
                    r.binary_id,
                    r.format_family,
                    r.size_class,
                    r.src_mp_s,
                    (r.vm_hwm_bytes as f64) / (1024.0 * 1024.0),
                    ssim,
                    butt,
                    mj
                );
            }
            let _ = writeln!(s);
        }
    }

    if show(ReportView::Regression) {
        let _ = writeln!(s, "## Regression Series (`v_regression_series`)\n");
        if out.regression.is_empty() {
            let _ = writeln!(s, "_No regression history found._\n");
        } else {
            let _ = writeln!(
                s,
                "| Date | Git SHA | Run | Trial | Binary | Host | Median (ms) | Src MP/s | Valid | Budget | Crash/UB |"
            );
            let _ = writeln!(
                s,
                "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: |"
            );
            for r in &out.regression {
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} | {} | {:.3} | {:.2} | {} | {} | {} |",
                    r.trial_date_utc,
                    r.git_sha,
                    r.run_id,
                    r.trial_id,
                    r.binary_id,
                    r.machine_id,
                    (r.median_ns as f64) / 1e6,
                    r.src_mp_s,
                    r.valid_for_ranking,
                    r.budget_honored,
                    r.crash_or_ub
                );
            }
            let _ = writeln!(s);
        }
    }

    if show(ReportView::Wasm) {
        let _ = writeln!(s, "## Web / WASM Bundles (`v_wasm_bundles`)\n");
        if out.wasm.is_empty() {
            let _ = writeln!(s, "_No WASM bundle rows found._\n");
        } else {
            let _ = writeln!(
                s,
                "| Run | Binary | Profile | Raw (KiB) | Brotli (KiB) | Host | Instantiate (ms) | Src MP/s |"
            );
            let _ = writeln!(
                s,
                "| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |"
            );
            for r in &out.wasm {
                let raw_kb = r
                    .wasm_raw_bytes
                    .map(|b| format!("{:.1}", (b as f64) / 1024.0))
                    .unwrap_or_else(|| "-".to_string());
                let br_kb = r
                    .wasm_brotli_bytes
                    .map(|b| format!("{:.1}", (b as f64) / 1024.0))
                    .unwrap_or_else(|| "-".to_string());
                let inst = r
                    .wasm_instantiate_ms
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "-".to_string());
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} | {} | {} | {:.2} |",
                    r.run_id,
                    r.binary_id,
                    r.wasm_features_profile.as_deref().unwrap_or("-"),
                    raw_kb,
                    br_kb,
                    r.wasm_host_kind.as_deref().unwrap_or("-"),
                    inst,
                    r.src_mp_s
                );
            }
            let _ = writeln!(s);
        }
    }

    if show(ReportView::Safety) {
        let _ = writeln!(s, "## Adversarial & Budget Safety (`H11`)\n");
        if out.safety.is_empty() {
            let _ = writeln!(s, "_No adversarial safety rows found._\n");
        } else {
            let _ = writeln!(
                s,
                "| Run | Trial | Binary | Bomb Class | Sanitizer | Rejected | Budget | Leaked (B) | Crash/UB | Abort (us) | Abort Peak (KiB) |"
            );
            let _ = writeln!(
                s,
                "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: |"
            );
            for r in &out.safety {
                let abort_us = r
                    .abort_latency_ns
                    .map(|ns| format!("{:.2}", (ns as f64) / 1000.0))
                    .unwrap_or_else(|| "-".to_string());
                let abort_kb = r
                    .abort_peak_bytes
                    .map(|b| format!("{:.2}", (b as f64) / 1024.0))
                    .unwrap_or_else(|| "-".to_string());
                let _ = writeln!(
                    s,
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    r.run_id,
                    r.trial_id,
                    r.binary_id,
                    r.bomb_class.as_deref().unwrap_or("-"),
                    r.sanitizer_mode,
                    r.fidelity_passed,
                    r.budget_honored,
                    r.leaked_bytes,
                    r.crash_or_ub,
                    abort_us,
                    abort_kb
                );
            }
            let _ = writeln!(s);
        }
    }

    if !out.hypotheses.is_empty() {
        let _ = writeln!(s, "## Hypothesis Gates (`H1–H11`)\n");
        let _ = writeln!(s, "| Gate | Verdict | Samples | Claim | Detail |");
        let _ = writeln!(s, "| :---: | :---: | ---: | :--- | :--- |");
        for h in &out.hypotheses {
            let v = match h.verdict {
                GateVerdict::Pass => "PASS",
                GateVerdict::Fail => "FAIL",
                GateVerdict::InsufficientData => "INSUFFICIENT_DATA",
            };
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} |",
                h.id, v, h.sample_count, h.claim, h.detail
            );
        }
        let _ = writeln!(s);
    }

    s
}

fn render_csv(out: &ReportOutput, opts: &ReportOptions) -> String {
    let mut s = String::new();
    match opts.view {
        ReportView::Leaderboard | ReportView::All => {
            let _ = writeln!(
                s,
                "run_id,trial_date_utc,trial_id,tier,comparison_mode,machine_id,binary_id,library_name,unsafe_tier,fairness_tier,format_family,size_class,threads,median_ns,src_mp_s,vm_hwm_bytes,ratio_vs_baseline"
            );
            for r in &out.leaderboard {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{},{}",
                    csv_esc(&r.run_id),
                    csv_esc(&r.trial_date_utc),
                    csv_esc(&r.trial_id),
                    csv_esc(&r.tier),
                    csv_esc(&r.comparison_mode),
                    csv_esc(&r.machine_id),
                    csv_esc(&r.binary_id),
                    csv_esc(&r.library_name),
                    csv_esc(&r.unsafe_tier),
                    csv_esc(&r.fairness_tier),
                    csv_esc(&r.format_family),
                    csv_esc(&r.size_class),
                    r.threads,
                    r.median_ns,
                    r.src_mp_s,
                    r.vm_hwm_bytes,
                    r.ratio_vs_baseline
                        .map(|v| format!("{v:.6}"))
                        .unwrap_or_default()
                );
            }
        }
        ReportView::CorpusRates => {
            let _ = writeln!(
                s,
                "tier,comparison_mode,machine_id,test_id,library_name,binary_id,unsafe_tier,fairness_tier,corpus_slice,format_family,size_class,transport_profile,threads,n_trials,harmonic_src_mp_s,geomean_src_mp_s,avg_vm_hwm_bytes"
            );
            for r in &out.stratum_rates {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.2}",
                    csv_esc(&r.tier),
                    csv_esc(&r.comparison_mode),
                    csv_esc(&r.machine_id),
                    csv_esc(&r.test_id),
                    csv_esc(&r.library_name),
                    csv_esc(&r.binary_id),
                    csv_esc(&r.unsafe_tier),
                    csv_esc(&r.fairness_tier),
                    csv_esc(&r.corpus_slice),
                    csv_esc(&r.format_family),
                    csv_esc(&r.size_class),
                    csv_esc(&r.transport_profile),
                    r.threads,
                    r.n_trials,
                    r.harmonic_src_mp_s,
                    r.geomean_src_mp_s,
                    r.avg_vm_hwm_bytes
                );
            }
        }
        ReportView::Pareto => {
            let _ = writeln!(
                s,
                "run_id,trial_id,tier,comparison_mode,machine_id,binary_id,format_family,size_class,src_mp_s,vm_hwm_bytes,ssimulacra2,butteraugli,total_energy_uj"
            );
            for r in &out.pareto {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{},{:.6},{},{},{},{}",
                    csv_esc(&r.run_id),
                    csv_esc(&r.trial_id),
                    csv_esc(&r.tier),
                    csv_esc(&r.comparison_mode),
                    csv_esc(&r.machine_id),
                    csv_esc(&r.binary_id),
                    csv_esc(&r.format_family),
                    csv_esc(&r.size_class),
                    r.src_mp_s,
                    r.vm_hwm_bytes,
                    r.ssimulacra2.map(|v| format!("{v:.4}")).unwrap_or_default(),
                    r.butteraugli.map(|v| format!("{v:.4}")).unwrap_or_default(),
                    r.total_energy_uj.map(|v| v.to_string()).unwrap_or_default()
                );
            }
        }
        ReportView::Regression => {
            let _ = writeln!(
                s,
                "trial_date_utc,git_sha,run_id,trial_id,binary_id,machine_id,median_ns,src_mp_s,valid_for_ranking,budget_honored,crash_or_ub,leaked_bytes"
            );
            for r in &out.regression {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{:.6},{},{},{},{}",
                    csv_esc(&r.trial_date_utc),
                    csv_esc(&r.git_sha),
                    csv_esc(&r.run_id),
                    csv_esc(&r.trial_id),
                    csv_esc(&r.binary_id),
                    csv_esc(&r.machine_id),
                    r.median_ns,
                    r.src_mp_s,
                    r.valid_for_ranking,
                    r.budget_honored,
                    r.crash_or_ub,
                    r.leaked_bytes
                );
            }
        }
        ReportView::Wasm => {
            let _ = writeln!(
                s,
                "run_id,trial_date_utc,binary_id,wasm_features_profile,wasm_raw_bytes,wasm_brotli_bytes,wasm_host_kind,wasm_instantiate_ms,src_mp_s,vm_hwm_bytes"
            );
            for r in &out.wasm {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{},{:.6},{}",
                    csv_esc(&r.run_id),
                    csv_esc(&r.trial_date_utc),
                    csv_esc(&r.binary_id),
                    csv_esc(r.wasm_features_profile.as_deref().unwrap_or("")),
                    r.wasm_raw_bytes.map(|v| v.to_string()).unwrap_or_default(),
                    r.wasm_brotli_bytes
                        .map(|v| v.to_string())
                        .unwrap_or_default(),
                    csv_esc(r.wasm_host_kind.as_deref().unwrap_or("")),
                    r.wasm_instantiate_ms
                        .map(|v| format!("{v:.4}"))
                        .unwrap_or_default(),
                    r.src_mp_s,
                    r.vm_hwm_bytes
                );
            }
        }
        ReportView::Safety => {
            let _ = writeln!(
                s,
                "run_id,trial_id,binary_id,bomb_class,sanitizer_mode,fidelity_passed,budget_honored,leaked_bytes,crash_or_ub,abort_latency_ns,abort_peak_bytes,valid_for_ranking"
            );
            for r in &out.safety {
                let _ = writeln!(
                    s,
                    "{},{},{},{},{},{},{},{},{},{},{},{}",
                    csv_esc(&r.run_id),
                    csv_esc(&r.trial_id),
                    csv_esc(&r.binary_id),
                    csv_esc(r.bomb_class.as_deref().unwrap_or("")),
                    csv_esc(&r.sanitizer_mode),
                    r.fidelity_passed,
                    r.budget_honored,
                    r.leaked_bytes,
                    r.crash_or_ub,
                    r.abort_latency_ns
                        .map(|v| v.to_string())
                        .unwrap_or_default(),
                    r.abort_peak_bytes
                        .map(|v| v.to_string())
                        .unwrap_or_default(),
                    r.valid_for_ranking
                );
            }
        }
    }
    s
}

fn csv_esc(val: &str) -> String {
    if val.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", val.replace('"', "\"\""))
    } else {
        val.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_list_and_render_selected_markdown_views() {
        let views = ReportView::parse_list("leaderboard,corpus_rates,safety").unwrap();
        assert_eq!(
            views,
            vec![
                ReportView::Leaderboard,
                ReportView::CorpusRates,
                ReportView::Safety
            ]
        );
        let out = ReportOutput {
            strata_count: 0,
            leaderboard: Vec::new(),
            stratum_rates: Vec::new(),
            sql_corpus_rates: Vec::new(),
            pareto: Vec::new(),
            regression: Vec::new(),
            wasm: Vec::new(),
            safety: Vec::new(),
            hypotheses: Vec::new(),
            any_gate_failed: false,
        };
        let md = render_report_views(&out, &views, ReportFormat::Md).unwrap();
        assert!(md.contains("## Leaderboard"));
        assert!(md.contains("## Corpus Rates"));
        assert!(md.contains("## Adversarial & Budget Safety"));
        assert!(!md.contains("## Pareto Frontier"));
    }

    fn sample_h4_rows() -> Vec<H4Row> {
        H4_REQUIRED_REGIMES
            .into_iter()
            .map(|regime| H4Row {
                metrics: MultiRepMetrics {
                    regime,
                    t_conv_ns: if matches!(regime, MultiRepRegime::R0 | MultiRepRegime::R2) {
                        0
                    } else {
                        1_000
                    },
                    tiles_converted: 0,
                    bytes_converted: 0,
                    retained_cache_ratio: 1.0,
                    cache_hit_rate: 1.0,
                    eviction_count: u64::from(regime == MultiRepRegime::R3),
                    redundant_conversion_bytes: 0,
                    breakeven_k_star: (regime == MultiRepRegime::R3).then_some(2),
                    dirty_sync_ratio: (regime == MultiRepRegime::R4).then_some(0.01),
                    fg_gain_vs_r1: (regime == MultiRepRegime::R5).then_some(4.5),
                    fg_delta_p50_ns: (regime == MultiRepRegime::R5).then_some(100),
                    fg_delta_p99_ns: (regime == MultiRepRegime::R5).then_some(500),
                    cancel_latency_ns: (regime == MultiRepRegime::R5).then_some(2_000),
                    wasted_sync_ratio: (regime == MultiRepRegime::R5).then_some(0.01),
                    total_all_threads_cpu_ns: 10_000,
                    total_all_threads_dram_bytes: 4096,
                    total_all_threads_joules: None,
                },
                leaked_bytes: 0,
                fidelity_passed: true,
                dirty_frac: Some(0.01),
                width: 1920,
                height: 1080,
            })
            .collect()
    }

    #[test]
    fn h4_gate_validates_completeness_leaks_r4_and_r5_bounds() {
        assert_eq!(evaluate_h4_gate(&[]).verdict, GateVerdict::InsufficientData);

        let full = sample_h4_rows();
        assert_eq!(evaluate_h4_gate(&full).verdict, GateVerdict::Pass);

        // Missing any single regime -> InsufficientData.
        for drop_idx in 0..full.len() {
            let mut partial = full.clone();
            let removed = partial.remove(drop_idx);
            let res = evaluate_h4_gate(&partial);
            assert_eq!(res.verdict, GateVerdict::InsufficientData);
            assert!(res.detail.contains(removed.metrics.regime.as_str()));
        }

        // Missing required R4/R5 fields -> InsufficientData.
        let mut missing_r4 = full.clone();
        missing_r4[4].metrics.dirty_sync_ratio = None;
        assert_eq!(
            evaluate_h4_gate(&missing_r4).verdict,
            GateVerdict::InsufficientData
        );
        let mut missing_r5_waste = full.clone();
        missing_r5_waste[5].metrics.wasted_sync_ratio = None;
        assert_eq!(
            evaluate_h4_gate(&missing_r5_waste).verdict,
            GateVerdict::InsufficientData
        );
        let mut missing_r5_cancel = full.clone();
        missing_r5_cancel[5].metrics.cancel_latency_ns = None;
        assert_eq!(
            evaluate_h4_gate(&missing_r5_cancel).verdict,
            GateVerdict::InsufficientData
        );

        // Leak -> Fail (including on a partial < 6-regime run).
        let mut leaked = full.clone();
        leaked[2].leaked_bytes = 64;
        assert_eq!(evaluate_h4_gate(&leaked).verdict, GateVerdict::Fail);
        assert_eq!(evaluate_h4_gate(&leaked[..3]).verdict, GateVerdict::Fail);

        // Non-R5 fg_gain_vs_r1 only requires finiteness when populated.
        let mut r1_gain = full.clone();
        r1_gain[1].metrics.fg_gain_vs_r1 = Some(1.0);
        assert_eq!(evaluate_h4_gate(&r1_gain).verdict, GateVerdict::Pass);
        r1_gain[1].metrics.fg_gain_vs_r1 = Some(f64::NAN);
        assert_eq!(evaluate_h4_gate(&r1_gain).verdict, GateVerdict::Fail);

        // R4 dirty_sync_ratio > 1.25 * max(d, tile_area/frame_area) -> Fail.
        let mut bad_r4 = full.clone();
        bad_r4[4].metrics.dirty_sync_ratio = Some(0.02);
        assert_eq!(evaluate_h4_gate(&bad_r4).verdict, GateVerdict::Fail);

        // R4 dirty_frac = 0.0 requires 0.0.
        let mut zero_r4 = full.clone();
        zero_r4[4].dirty_frac = Some(0.0);
        zero_r4[4].metrics.dirty_sync_ratio = Some(0.001);
        assert_eq!(evaluate_h4_gate(&zero_r4).verdict, GateVerdict::Fail);
        zero_r4[4].metrics.dirty_sync_ratio = Some(0.0);
        assert_eq!(evaluate_h4_gate(&zero_r4).verdict, GateVerdict::Pass);

        // R5 fg_gain_vs_r1 < 3.0 or NaN -> Fail.
        for bad_gain in [2.99, f64::NAN, f64::INFINITY] {
            let mut bad_r5 = full.clone();
            bad_r5[5].metrics.fg_gain_vs_r1 = Some(bad_gain);
            assert_eq!(evaluate_h4_gate(&bad_r5).verdict, GateVerdict::Fail);
        }

        // R5 wasted_sync_ratio > 0.20, negative, or NaN -> Fail.
        for bad_waste in [0.2001, -0.01, f64::NAN] {
            let mut bad_r5 = full.clone();
            bad_r5[5].metrics.wasted_sync_ratio = Some(bad_waste);
            assert_eq!(evaluate_h4_gate(&bad_r5).verdict, GateVerdict::Fail);
        }
    }
}
