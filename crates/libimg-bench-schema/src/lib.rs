pub mod canonical;
pub mod error;
pub mod sqlite;
pub mod types;

pub use canonical::{canonical_sha256_hex, check_finite, check_opt_finite, to_canonical_json};
pub use error::{Result, SchemaError};
pub use sqlite::SQLITE_V1_DDL;
#[cfg(not(target_arch = "wasm32"))]
pub use sqlite::{AtomicIngestBatch, CorpusGeomeanRate, TelemetryDb};
pub use types::{
    AdversarialBombClass, AssetSpec, BaselineManifest, BenchTier, BinarySpec, BitstreamTier,
    BuildProvenance, CachePolicy, ColorMetadata, ComparisonMode, CompiledKernelRef, CorpusSlice,
    DagNodeSpec, EnergyMetrics, ExecutionConfig, FairnessTier, FidelityMetrics, FilterContract,
    GpuDeviceSpec, GpuTimingMetrics, HostEnvSpec, InputSpec, LinkedDepSpec, MaskKind, MaskSpec,
    MaskTopology, MathContract, MemoryMetrics, MultiRepMetrics, MultiRepRegime, MultiRepSpec,
    OperationKind, OperationSpec, OracleClass, OracleSpec, ResourceBudget, ResultsSpec,
    RunMetadata, SCHEMA_VERSION_V1, SanitizerMode, ServingTimingMetrics, SizeClass, SotaCategory,
    SotaMethodology, SotaParityStatus, SotaResultSpec, SparseMaskMetrics, TargetCapabilitiesSpec,
    TestSpec, ThroughputMetrics, TimingMetrics, TransportMetrics, TransportProfile, TransportSpec,
    TrialSpec, UnsafeTier, WasmArtifactSpec, WasmFeaturesProfile, WasmHostSpec, WasmTimingMetrics,
};

use schemars::schema_for;
use std::path::Path;

/// Return the canonical `(filename, schema_json_value)` pairs for all v1 schemas.
pub fn schema_documents() -> Result<Vec<(&'static str, serde_json::Value)>> {
    Ok(vec![
        (
            "libimg.bench.machine.v1.schema.json",
            serde_json::to_value(schema_for!(HostEnvSpec))?,
        ),
        (
            "libimg.bench.binary.v1.schema.json",
            serde_json::to_value(schema_for!(BinarySpec))?,
        ),
        (
            "libimg.bench.input.v1.schema.json",
            serde_json::to_value(schema_for!(InputSpec))?,
        ),
        (
            "libimg.bench.test.v1.schema.json",
            serde_json::to_value(schema_for!(TestSpec))?,
        ),
        (
            "libimg.bench.trial.v1.schema.json",
            serde_json::to_value(schema_for!(TrialSpec))?,
        ),
        (
            "libimg.bench.results.v1.schema.json",
            serde_json::to_value(schema_for!(ResultsSpec))?,
        ),
        (
            "libimg.bench.run.v1.schema.json",
            serde_json::to_value(schema_for!(RunMetadata))?,
        ),
        (
            "libimg.bench.baselines.v1.schema.json",
            serde_json::to_value(schema_for!(BaselineManifest))?,
        ),
        (
            "libimg.bench.sota.v1.schema.json",
            serde_json::to_value(schema_for!(SotaResultSpec))?,
        ),
    ])
}

/// Emit all canonical v1 JSON Schema documents (`*.v1.schema.json`) into `dir`.
pub fn emit_all_schemas(dir: impl AsRef<Path>) -> Result<()> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)?;

    for (filename, schema) in schema_documents()? {
        let mut pretty = serde_json::to_string_pretty(&schema)?;
        pretty.push('\n');
        std::fs::write(dir.join(filename), pretty)?;
    }
    Ok(())
}
