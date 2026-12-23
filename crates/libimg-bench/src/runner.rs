use anyhow::{Context, Result, bail};
use libimg_bench_schema::{BenchTier, ComparisonMode, CorpusSlice, OracleClass};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuiteMatrix {
    pub binaries: Vec<String>,
    #[serde(default)]
    pub inner_threads_n: Vec<u32>,
    #[serde(default)]
    pub backends: Vec<String>,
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
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunStubReport {
    pub status: String,
    pub trials_path: String,
    pub suite_id: Option<String>,
    pub hosts: Vec<String>,
    pub passes: Vec<String>,
    pub out_path: Option<String>,
    pub message: String,
}

pub fn run_stub(
    trials_path: &Path,
    hosts: &[String],
    passes: &[String],
    out_path: Option<&Path>,
) -> Result<RunStubReport> {
    let raw = fs::read_to_string(trials_path)
        .with_context(|| format!("reading trials/suite file {}", trials_path.display()))?;
    let suite_id = if trials_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
    {
        Some(SuiteFile::from_toml_str(&raw)?.suite_id)
    } else {
        None
    };

    Ok(RunStubReport {
        status: "step3_not_implemented".to_string(),
        trials_path: trials_path.to_string_lossy().to_string(),
        suite_id,
        hosts: hosts.to_vec(),
        passes: passes.to_vec(),
        out_path: out_path.map(|p| p.to_string_lossy().to_string()),
        message: "Suite validated; multi-pass trial execution (`run`) is scheduled for Step 3."
            .to_string(),
    })
}

pub fn worker_stub(stdio: bool, work_dir: &Path) -> Result<String> {
    let payload = serde_json::json!({
        "status": "step3_not_implemented",
        "stdio": stdio,
        "work_dir": work_dir.to_string_lossy(),
        "message": "Headless stdio worker endpoint (`worker`) is scheduled for Step 3."
    });
    Ok(serde_json::to_string_pretty(&payload)?)
}
