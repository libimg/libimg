use anyhow::{Context, Result, bail};
use libimg_bench_schema::{
    AtomicIngestBatch, BinarySpec, HostEnvSpec, InputSpec, ResultsSpec, RunMetadata,
    SotaResultSpec, TelemetryDb, TestSpec, TrialSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    SotaResult(Box<SotaResultSpec>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchBundle {
    pub run: RunMetadata,
    #[serde(default)]
    pub trials: Vec<TrialSpec>,
    #[serde(default)]
    pub results: Vec<ResultsSpec>,
    #[serde(default)]
    pub sota_results: Vec<SotaResultSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestSummary {
    pub db_path: String,
    pub journal_mode: String,
    pub files_read: usize,
    pub dimensions_ingested: usize,
    pub runs_ingested: usize,
    pub trials_ingested: usize,
    pub results_ingested: usize,
    #[serde(default)]
    pub sota_results_ingested: usize,
    pub wal_or_shm_present: bool,
}

#[derive(Default)]
struct CollectedRecords {
    hosts: BTreeMap<String, HostEnvSpec>,
    binaries: BTreeMap<String, BinarySpec>,
    inputs: BTreeMap<String, InputSpec>,
    tests: BTreeMap<String, TestSpec>,
    runs: BTreeMap<String, RunMetadata>,
    trials: BTreeMap<String, TrialSpec>,
    results: Vec<ResultsSpec>,
    sota_results: Vec<SotaResultSpec>,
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
        dimensions_ingested: counts.0,
        runs_ingested: counts.1,
        trials_ingested: counts.2,
        results_ingested: counts.3,
        sota_results_ingested: counts.4,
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
        dimensions_ingested: counts.0,
        runs_ingested: counts.1,
        trials_ingested: counts.2,
        results_ingested: counts.3,
        sota_results_ingested: counts.4,
        wal_or_shm_present: false,
    };
    Ok((db, summary))
}

fn apply_collected(
    db: &mut TelemetryDb,
    collected: &CollectedRecords,
) -> Result<(usize, usize, usize, usize, usize)> {
    let hosts: Vec<HostEnvSpec> = collected.hosts.values().cloned().collect();
    let binaries: Vec<BinarySpec> = collected.binaries.values().cloned().collect();
    let inputs: Vec<InputSpec> = collected.inputs.values().cloned().collect();
    let tests: Vec<TestSpec> = collected.tests.values().cloned().collect();
    let runs: Vec<RunMetadata> = collected.runs.values().cloned().collect();
    let trials: Vec<TrialSpec> = collected.trials.values().cloned().collect();
    let results: &[ResultsSpec] = &collected.results;
    let sota_results: &[SotaResultSpec] = &collected.sota_results;

    let batch = AtomicIngestBatch {
        hosts: &hosts,
        binaries: &binaries,
        inputs: &inputs,
        tests: &tests,
        runs: &runs,
        trials: &trials,
        results,
        sota_results,
    };
    db.ingest_atomic(&batch)
        .context("atomically ingesting batch into SQLite")?;

    let dims = hosts.len() + binaries.len() + inputs.len() + tests.len();
    Ok((
        dims,
        runs.len(),
        trials.len(),
        results.len(),
        sota_results.len(),
    ))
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
    for s in bundle.sota_results {
        if run_id_filter.is_none_or(|f| f == s.run_id) {
            s.validate()?;
            out.sota_results.push(s);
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
            BenchRecord::SotaResult(row) => {
                if run_id_filter.is_none_or(|f| f == row.run_id) {
                    row.validate()?;
                    out.sota_results.push(*row);
                }
                Ok(())
            }
            BenchRecord::HostEnv(h) => {
                h.validate()?;
                let sha = h.canonical_sha256()?;
                out.hosts.insert(sha, *h);
                Ok(())
            }
            BenchRecord::Binary(b) => {
                b.validate()?;
                let sha = b.canonical_sha256()?;
                out.binaries.insert(sha, *b);
                Ok(())
            }
            BenchRecord::Input(i) => {
                i.validate()?;
                let sha = i.canonical_sha256()?;
                out.inputs.insert(sha, *i);
                Ok(())
            }
            BenchRecord::Test(t) => {
                t.validate()?;
                let sha = t.canonical_sha256()?;
                out.tests.insert(sha, *t);
                Ok(())
            }
        };
    }

    if val.get("run").is_some()
        && (val.get("trials").is_some()
            || val.get("results").is_some()
            || val.get("sota_results").is_some())
    {
        let bundle: BenchBundle = serde_json::from_value(val.clone())?;
        return push_bundle(bundle, run_id_filter, out);
    }

    // Untagged detection by distinguishing fields
    if val.get("category").is_some()
        && val.get("engine_id").is_some()
        && val.get("parity_status").is_some()
    {
        let row: SotaResultSpec = serde_json::from_value(val.clone())?;
        if run_id_filter.is_none_or(|f| f == row.run_id) {
            row.validate()?;
            out.sota_results.push(row);
        }
        return Ok(());
    }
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
        let sha = h.canonical_sha256()?;
        out.hosts.insert(sha, h);
        return Ok(());
    }
    if val.get("binary_id").is_some() && val.get("unsafe_tier").is_some() {
        let b: BinarySpec = serde_json::from_value(val.clone())?;
        b.validate()?;
        let sha = b.canonical_sha256()?;
        out.binaries.insert(sha, b);
        return Ok(());
    }
    if val.get("input_id").is_some() && val.get("assets").is_some() {
        let i: InputSpec = serde_json::from_value(val.clone())?;
        i.validate()?;
        let sha = i.canonical_sha256()?;
        out.inputs.insert(sha, i);
        return Ok(());
    }
    if val.get("test_id").is_some() && val.get("math_contract").is_some() {
        let t: TestSpec = serde_json::from_value(val.clone())?;
        t.validate()?;
        let sha = t.canonical_sha256()?;
        out.tests.insert(sha, t);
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
