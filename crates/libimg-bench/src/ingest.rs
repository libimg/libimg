use anyhow::{Context, Result, bail};
use libimg_bench_schema::{
    BinarySpec, HostEnvSpec, InputSpec, ResultsSpec, RunMetadata, TelemetryDb, TestSpec, TrialSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "record_type", content = "data", rename_all = "snake_case")]
pub enum BenchRecord {
    Run(Box<RunMetadata>),
    HostEnv(Box<HostEnvSpec>),
    Binary(Box<BinarySpec>),
    Input(Box<InputSpec>),
    Test(Box<TestSpec>),
    Trial(Box<TrialSpec>),
    Result(Box<ResultsSpec>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchBundle {
    pub run: RunMetadata,
    #[serde(default)]
    pub trials: Vec<TrialSpec>,
    #[serde(default)]
    pub results: Vec<ResultsSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestSummary {
    pub db_path: String,
    pub journal_mode: String,
    pub files_read: usize,
    pub runs_ingested: usize,
    pub trials_ingested: usize,
    pub results_ingested: usize,
    pub wal_or_shm_present: bool,
}

#[derive(Default)]
struct CollectedRecords {
    runs: BTreeMap<String, RunMetadata>,
    trials: BTreeMap<String, TrialSpec>,
    results: Vec<ResultsSpec>,
    files_read: usize,
}

pub fn ingest_paths(
    inputs: &[PathBuf],
    db_path: &Path,
    run_id_filter: Option<&str>,
) -> Result<IngestSummary> {
    if inputs.is_empty() {
        bail!("ingest requires at least one --in path");
    }
    let collected = collect_from_paths(inputs, run_id_filter)?;
    let mut db = TelemetryDb::open(db_path)
        .with_context(|| format!("opening SQLite DB {}", db_path.display()))?;
    let counts = apply_collected(&mut db, &collected)?;
    let journal_mode = db.journal_mode()?;
    drop(db);

    let wal_or_shm_present = has_wal_or_shm_sidecars(db_path);
    if wal_or_shm_present {
        bail!(
            "SQLite WAL/SHM sidecars detected next to {} (expected clean journal_mode=DELETE)",
            db_path.display()
        );
    }

    Ok(IngestSummary {
        db_path: db_path.to_string_lossy().to_string(),
        journal_mode,
        files_read: collected.files_read,
        runs_ingested: counts.0,
        trials_ingested: counts.1,
        results_ingested: counts.2,
        wal_or_shm_present,
    })
}

pub fn ingest_into_in_memory(
    inputs: &[PathBuf],
    run_id_filter: Option<&str>,
) -> Result<(TelemetryDb, IngestSummary)> {
    let collected = collect_from_paths(inputs, run_id_filter)?;
    let mut db = TelemetryDb::open_in_memory()?;
    let counts = apply_collected(&mut db, &collected)?;
    let journal_mode = db.journal_mode()?;
    let summary = IngestSummary {
        db_path: ":memory:".to_string(),
        journal_mode,
        files_read: collected.files_read,
        runs_ingested: counts.0,
        trials_ingested: counts.1,
        results_ingested: counts.2,
        wal_or_shm_present: false,
    };
    Ok((db, summary))
}

fn apply_collected(
    db: &mut TelemetryDb,
    collected: &CollectedRecords,
) -> Result<(usize, usize, usize)> {
    let mut trials_by_run: BTreeMap<String, Vec<TrialSpec>> = BTreeMap::new();
    let mut results_by_run: BTreeMap<String, Vec<ResultsSpec>> = BTreeMap::new();
    let mut attached_trial_shas = BTreeSet::new();

    for res in &collected.results {
        res.validate()
            .with_context(|| format!("validating result for trial '{}'", res.trial_id))?;
        results_by_run
            .entry(res.run_id.clone())
            .or_default()
            .push(res.clone());
        if let Some(t) = collected.trials.get(&res.trial_spec_sha256) {
            attached_trial_shas.insert(t.trial_spec_sha256.clone());
            trials_by_run
                .entry(res.run_id.clone())
                .or_default()
                .push(t.clone());
        }
    }

    let mut runs_ingested = 0usize;
    let mut trials_ingested = 0usize;
    let mut results_ingested = 0usize;

    for (run_id, run) in &collected.runs {
        run.validate()
            .with_context(|| format!("validating run '{run_id}'"))?;
        let r_trials = trials_by_run.remove(run_id).unwrap_or_default();
        let r_results = results_by_run.remove(run_id).unwrap_or_default();
        let nt = r_trials.len();
        let nr = r_results.len();
        db.ingest_batch(run, &r_trials, &r_results)
            .with_context(|| format!("ingesting batch for run '{run_id}'"))?;
        runs_ingested += 1;
        trials_ingested += nt;
        results_ingested += nr;
    }

    // Ingest standalone trials not tied to a RunMetadata in this batch
    for (sha, trial) in &collected.trials {
        if !attached_trial_shas.contains(sha) {
            trial.validate()?;
            db.ingest_trial(trial)?;
            trials_ingested += 1;
        }
    }

    // Ingest remaining results whose RunMetadata already exists in the DB
    for (run_id, r_results) in results_by_run {
        let r_trials = trials_by_run.remove(&run_id).unwrap_or_default();
        for t in &r_trials {
            t.validate()?;
            db.ingest_trial(t)?;
            trials_ingested += 1;
        }
        for res in &r_results {
            db.ingest_result(res).with_context(|| {
                format!(
                    "ingesting result for trial '{}' (run '{run_id}')",
                    res.trial_id
                )
            })?;
            results_ingested += 1;
        }
    }

    Ok((runs_ingested, trials_ingested, results_ingested))
}

fn collect_from_paths(inputs: &[PathBuf], run_id_filter: Option<&str>) -> Result<CollectedRecords> {
    let files = expand_input_files(inputs)?;
    if files.is_empty() {
        bail!("no ingestible .jsonl/.json/.toml files found in inputs");
    }

    let mut out = CollectedRecords {
        files_read: files.len(),
        ..Default::default()
    };

    for file in files {
        let raw = fs::read_to_string(&file)
            .with_context(|| format!("reading ingest input {}", file.display()))?;
        let ext = file
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ext == "toml" {
            let bundle: BenchBundle =
                toml::from_str(&raw).with_context(|| format!("parsing TOML {}", file.display()))?;
            push_bundle(bundle, run_id_filter, &mut out)?;
        } else if ext == "json" {
            let val: serde_json::Value = serde_json::from_str(&raw)
                .with_context(|| format!("parsing JSON {}", file.display()))?;
            if val.is_array() {
                for item in val.as_array().expect("checked array") {
                    ingest_json_value(item, run_id_filter, &mut out)?;
                }
            } else {
                ingest_json_value(&val, run_id_filter, &mut out)?;
            }
        } else {
            for (line_idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(trimmed).with_context(|| {
                    format!("parsing JSONL {}:{}", file.display(), line_idx + 1)
                })?;
                ingest_json_value(&val, run_id_filter, &mut out).with_context(|| {
                    format!("processing record {}:{}", file.display(), line_idx + 1)
                })?;
            }
        }
    }

    Ok(out)
}

fn push_bundle(
    bundle: BenchBundle,
    run_id_filter: Option<&str>,
    out: &mut CollectedRecords,
) -> Result<()> {
    if run_id_filter.is_none_or(|f| f == bundle.run.run_id) {
        bundle.run.validate()?;
        out.runs.insert(bundle.run.run_id.clone(), bundle.run);
    }
    for t in bundle.trials {
        t.validate()?;
        out.trials.insert(t.trial_spec_sha256.clone(), t);
    }
    for r in bundle.results {
        if run_id_filter.is_none_or(|f| f == r.run_id) {
            r.validate()?;
            out.results.push(r);
        }
    }
    Ok(())
}

fn ingest_json_value(
    val: &serde_json::Value,
    run_id_filter: Option<&str>,
    out: &mut CollectedRecords,
) -> Result<()> {
    if val.get("record_type").is_some() {
        let rec: BenchRecord = serde_json::from_value(val.clone())?;
        return match rec {
            BenchRecord::Run(run) => {
                if run_id_filter.is_none_or(|f| f == run.run_id) {
                    run.validate()?;
                    out.runs.insert(run.run_id.clone(), *run);
                }
                Ok(())
            }
            BenchRecord::Trial(trial) => {
                trial.validate()?;
                out.trials.insert(trial.trial_spec_sha256.clone(), *trial);
                Ok(())
            }
            BenchRecord::Result(res) => {
                if run_id_filter.is_none_or(|f| f == res.run_id) {
                    res.validate()?;
                    out.results.push(*res);
                }
                Ok(())
            }
            BenchRecord::HostEnv(h) => {
                h.validate()?;
                Ok(())
            }
            BenchRecord::Binary(b) => {
                b.validate()?;
                Ok(())
            }
            BenchRecord::Input(i) => {
                i.validate()?;
                Ok(())
            }
            BenchRecord::Test(t) => {
                t.validate()?;
                Ok(())
            }
        };
    }

    if val.get("run").is_some() && (val.get("trials").is_some() || val.get("results").is_some()) {
        let bundle: BenchBundle = serde_json::from_value(val.clone())?;
        return push_bundle(bundle, run_id_filter, out);
    }

    // Untagged detection by distinguishing fields
    if val.get("timing").is_some() && val.get("memory").is_some() && val.get("fidelity").is_some() {
        let res: ResultsSpec = serde_json::from_value(val.clone())?;
        if run_id_filter.is_none_or(|f| f == res.run_id) {
            res.validate()?;
            out.results.push(res);
        }
        return Ok(());
    }
    if val.get("trial_spec_sha256").is_some() && val.get("execution").is_some() {
        let trial: TrialSpec = serde_json::from_value(val.clone())?;
        trial.validate()?;
        out.trials.insert(trial.trial_spec_sha256.clone(), trial);
        return Ok(());
    }
    if val.get("run_id").is_some() && val.get("suite_id").is_some() && val.get("git_sha").is_some()
    {
        let run: RunMetadata = serde_json::from_value(val.clone())?;
        if run_id_filter.is_none_or(|f| f == run.run_id) {
            run.validate()?;
            out.runs.insert(run.run_id.clone(), run);
        }
        return Ok(());
    }
    if val.get("machine_id").is_some() && val.get("cpu_model").is_some() {
        let h: HostEnvSpec = serde_json::from_value(val.clone())?;
        h.validate()?;
        return Ok(());
    }
    if val.get("binary_id").is_some() && val.get("unsafe_tier").is_some() {
        let b: BinarySpec = serde_json::from_value(val.clone())?;
        b.validate()?;
        return Ok(());
    }
    if val.get("input_id").is_some() && val.get("assets").is_some() {
        let i: InputSpec = serde_json::from_value(val.clone())?;
        i.validate()?;
        return Ok(());
    }
    if val.get("test_id").is_some() && val.get("math_contract").is_some() {
        let t: TestSpec = serde_json::from_value(val.clone())?;
        t.validate()?;
        return Ok(());
    }

    bail!("unrecognized JSON record shape during ingest")
}

fn expand_input_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut stack = vec![p.clone()];
            while let Some(dir) = stack.pop() {
                let mut entries: Vec<_> = fs::read_dir(&dir)
                    .with_context(|| format!("reading dir {}", dir.display()))?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .collect();
                entries.sort();
                for path in entries {
                    if path.is_dir() {
                        stack.push(path);
                    } else if is_ingest_file(&path) {
                        files.push(path);
                    }
                }
            }
        } else {
            if !p.is_file() {
                bail!("ingest input path does not exist: {}", p.display());
            }
            files.push(p.clone());
        }
    }
    files.sort();
    Ok(files)
}

fn is_ingest_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("jsonl" | "json" | "toml")
    )
}

pub fn has_wal_or_shm_sidecars(db_path: &Path) -> bool {
    let s = db_path.to_string_lossy();
    PathBuf::from(format!("{s}-wal")).exists() || PathBuf::from(format!("{s}-shm")).exists()
}
