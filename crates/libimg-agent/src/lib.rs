#![forbid(unsafe_code)]

//! Agent-ergonomic CLI, JSON DAG planner/runner, and stdio MCP server for `libimg`.

pub mod config;
pub mod dag;
pub mod diff;
pub mod error;
pub mod export;
pub mod mcp;
pub mod planner;
pub mod probe;
pub mod runner;
pub mod schema;
pub mod style;

pub use config::{
    AgentContext, BudgetOverrides, DataFormatConfig, HotConfigBundle, LoadedConfigSummary,
};
pub use dag::{
    DAG_SCHEMA_VERSION, DagDocument, DagMaskSpec, DagNodeSpec, DagSinkSpec, DagSourceSpec,
    MAX_DAG_FILE_BYTES, MaskRectSpec, ParsedDagOp, ValidatedDag, ValidatedDagNode,
};
pub use diff::{DiffReport, diff_images, diff_images_with_budget, diff_paths};
pub use error::{AgentError, AgentResult, remediation_for_budget_kind};
pub use export::{
    DagExportSink, DagMetadataPolicy, DagSrcsetSpec, EXPORT_MANIFEST_SCHEMA_VERSION,
    ExportColorSpace, ExportManifest, ExportManifestEntry, MAX_EXPORT_BRANCHES,
    PlannedExportOutput,
};
pub use mcp::{MAX_MCP_REQUEST_BYTES, MAX_MCP_RESPONSE_BYTES, run_mcp_stdio};
pub use planner::{
    BudgetVerdict, DryRunPlan, FusedStageSummary, FusionPlan, HaloPlan, dry_run, dry_run_bytes,
    dry_run_path,
};
pub use probe::{
    AGENT_PROBE_SCHEMA_VERSION, AgentCullSummary, AgentProbeOptions, AgentProbeRecord,
    DEFAULT_BRACKET_MIN_EV_SPAN, DEFAULT_BURST_MAX_GAP_S, DEFAULT_BURST_MAX_HAMMING,
    DEFAULT_CULL_TARGET_EDGE, DEFAULT_MAX_CULL_DECODE_PIXELS, ProbeCapabilities, ProbeCicp,
    ProbeExif, ProbeGps, ProbeHdrgm, ProbeIcc, ProbeOptions, ProbePreviewSpan, ProbeReport,
    ProbeXmp, StreamingTrap, cluster_agent_records, probe_agent_paths, probe_agent_source,
    probe_bytes, probe_bytes_with_options, probe_path, probe_path_with_options, probe_source,
    probe_source_with_options, stream_agent_probe_paths, write_agent_probe_ndjson,
};
pub use runner::{
    ConvertReport, MAX_PREVIEW_EDGE, MAX_PREVIEW_INLINE_BYTES, PreviewReport, RunReport,
    convert_path, export_srcset_path, preview_path, run_dag_path, run_dag_source,
};
pub use schema::{
    CodecDescriptorSummary, DRAFT_2020_12_SCHEMA_URI, OpDescriptorSummary, OpsCatalogReport,
    build_ops_catalog, build_registry_json_schema, codec_registry_to_json_schema,
};
pub use style::{
    ActiveStagesSummary, ApplyModeArg, ApplyStyleReport, ApplyStyleRequest, CropRectReport,
    DEFAULT_OVERRIDE_HALATION_RADIUS, DagApplyStyleOp, DagCropSpec, FitStylePair, FitStyleReport,
    FitStyleRequest, GeometryBorderArg, GeometryFilterArg, GeometryPlanSummary, GeometryReport,
    GeometrySpec, HeadroomSummary, MAX_EDITORIAL_EV, MAX_EDITORIAL_WB_TEMP_K,
    MAX_EDITORIAL_WB_TINT, MAX_ROTATE_DEG, MAX_STYLE_FIT_PAIRS, MAX_STYLE_PROFILE_BYTES,
    PairFitMetrics, STYLE_APPLY_SCHEMA_VERSION, STYLE_FIT_SCHEMA_VERSION, StyleOverrides,
    StyleProfileFormat, StyleStagesSummary, apply_style_path, fit_style_paths, geometry_path,
    parse_anchor_cli, parse_aspect_cli, parse_crop_cli, parse_homography_cli,
    parse_output_size_cli, parse_pair_f64_cli,
};
