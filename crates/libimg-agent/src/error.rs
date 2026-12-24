use libimg_core::{BudgetKind, ImgError, IoErrorKind};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Alias for results returned across `libimg-agent`.
pub type AgentResult<T> = Result<T, AgentError>;

/// Machine-readable, remediation-bearing JSON error emitted by `libimg-agent` CLI and MCP surfaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Error)]
#[error("[{code}] ({category}) {message}")]
pub struct AgentError {
    pub code: Box<str>,
    pub category: Box<str>,
    pub message: Box<str>,
    pub node_id: Option<Box<str>>,
    pub limit: Option<u64>,
    pub observed: Option<u64>,
    pub retryable: bool,
    pub remediation: Option<Box<str>>,
}

impl AgentError {
    /// Construct an `AgentError` for invalid CLI/MCP/API arguments or malformed syntax.
    pub fn invalid_input(message: impl Into<String>, remediation: Option<String>) -> Self {
        Self {
            code: "INVALID_INPUT".into(),
            category: "input".into(),
            message: message.into().into_boxed_str(),
            node_id: None,
            limit: None,
            observed: None,
            retryable: false,
            remediation: remediation.map(String::into_boxed_str),
        }
    }

    /// Construct an `AgentError` for schema or config validation failures.
    pub fn schema_invalid(
        message: impl Into<String>,
        node_id: Option<String>,
        remediation: Option<String>,
    ) -> Self {
        Self {
            code: "SCHEMA_INVALID".into(),
            category: "schema".into(),
            message: message.into().into_boxed_str(),
            node_id: node_id.map(String::into_boxed_str),
            limit: None,
            observed: None,
            retryable: false,
            remediation: remediation.map(String::into_boxed_str),
        }
    }

    /// Construct an `AgentError` when a DAG references an unregistered operator.
    pub fn unknown_op(node_id: impl Into<String>, op_id: &str) -> Self {
        Self {
            code: "UNKNOWN_OP".into(),
            category: "schema".into(),
            message: format!("unknown operator `{op_id}` not found in OpRegistry").into_boxed_str(),
            node_id: Some(node_id.into().into_boxed_str()),
            limit: None,
            observed: None,
            retryable: false,
            remediation: Some(
                "Run `libimg ops --json-schema` to inspect valid operator IDs and parameter schemas."
                    .into(),
            ),
        }
    }

    /// Construct an `AgentError` when a DAG contains a dependency cycle.
    pub fn dag_cycle(node_id: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            code: "DAG_CYCLE".into(),
            category: "validation".into(),
            message: detail.into().into_boxed_str(),
            node_id: Some(node_id.into().into_boxed_str()),
            limit: None,
            observed: None,
            retryable: false,
            remediation: Some(
                "Remove the cyclic `inputs` edge so the DAG is topologically acyclic.".into(),
            ),
        }
    }

    /// Construct an `AgentError` for an explicit `ResourceBudget` limit violation.
    pub fn budget_exceeded(
        kind: BudgetKind,
        limit: u64,
        observed: u64,
        node_id: Option<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: "BUDGET_EXCEEDED".into(),
            category: "budget".into(),
            message: message.into().into_boxed_str(),
            node_id: node_id.map(String::into_boxed_str),
            limit: Some(limit),
            observed: Some(observed),
            retryable: false,
            remediation: Some(remediation_for_budget_kind(kind, limit, observed).into_boxed_str()),
        }
    }

    /// Construct an `AgentError` for unsupported capabilities or codec targets.
    pub fn unsupported(message: impl Into<String>, remediation: Option<String>) -> Self {
        Self {
            code: "UNSUPPORTED_FEATURE".into(),
            category: "capability".into(),
            message: message.into().into_boxed_str(),
            node_id: None,
            limit: None,
            observed: None,
            retryable: false,
            remediation: remediation.map(String::into_boxed_str),
        }
    }

    /// Construct an `AgentError` for I/O failures.
    pub fn io(message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code: "IO_ERROR".into(),
            category: "transport".into(),
            message: message.into().into_boxed_str(),
            node_id: None,
            limit: None,
            observed: None,
            retryable,
            remediation: Some(
                "Verify the file path exists, is readable, and fits within `--max-bytes-read`."
                    .into(),
            ),
        }
    }

    /// Construct an `AgentError` when execution exceeds `--timeout-ms`.
    pub fn timeout(limit_ms: u64, observed_ms: u64) -> Self {
        Self {
            code: "TIMEOUT".into(),
            category: "control".into(),
            message: format!("wall timeout exceeded: {observed_ms} ms > {limit_ms} ms")
                .into_boxed_str(),
            node_id: None,
            limit: Some(limit_ms),
            observed: Some(observed_ms),
            retryable: true,
            remediation: Some(
                "Increase `--timeout-ms`, restrict the processing ROI via a mask, or downscale first."
                    .into(),
            ),
        }
    }

    /// Construct an `AgentError` for internal serialization or state errors.
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            code: "INTERNAL".into(),
            category: "internal".into(),
            message: message.into().into_boxed_str(),
            node_id: None,
            limit: None,
            observed: None,
            retryable: false,
            remediation: None,
        }
    }

    /// Deterministic non-zero CLI exit code for this error category.
    pub fn exit_code(&self) -> u8 {
        match self.code.as_ref() {
            "BUDGET_EXCEEDED" => 2,
            "INVALID_INPUT" | "SCHEMA_INVALID" | "UNKNOWN_OP" | "DAG_CYCLE" => 3,
            "IO_ERROR" => 4,
            "TIMEOUT" => 5,
            "UNSUPPORTED_FEATURE" => 6,
            _ => 1,
        }
    }

    /// Attach a DAG node identifier to this error.
    #[must_use]
    pub fn with_node_id(mut self, node_id: impl Into<String>) -> Self {
        self.node_id = Some(node_id.into().into_boxed_str());
        self
    }

    /// Attach or override remediation guidance.
    #[must_use]
    pub fn with_remediation(mut self, remediation: impl Into<String>) -> Self {
        self.remediation = Some(remediation.into().into_boxed_str());
        self
    }

    /// Serialize this error to pretty JSON without panicking.
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| {
            r#"{"code":"INTERNAL","category":"internal","message":"failed to serialize AgentError","node_id":null,"limit":null,"observed":null,"retryable":false,"remediation":null}"#.to_owned()
        })
    }

    /// Serialize this error to compact single-line JSON without panicking.
    pub fn to_json_compact(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"code":"INTERNAL","category":"internal","message":"failed to serialize AgentError","node_id":null,"limit":null,"observed":null,"retryable":false,"remediation":null}"#.to_owned()
        })
    }
}

impl From<ImgError> for AgentError {
    fn from(err: ImgError) -> Self {
        let ctx = err.context();
        let remediation = match &err {
            ImgError::BudgetExceeded {
                kind,
                limit,
                observed,
                ..
            } => Some(remediation_for_budget_kind(*kind, *limit, *observed)),
            ImgError::MalformedContainer { .. } => Some(
                "Inspect the container header with `libimg probe --json`; reject or re-encode corrupt bitstreams."
                    .to_owned(),
            ),
            ImgError::UnsupportedFeature { .. } => Some(
                "Run `libimg ops --json` to inspect supported codecs/operators or supply a `--config` profile."
                    .to_owned(),
            ),
            ImgError::IoError { io_kind, .. } => Some(match io_kind {
                IoErrorKind::NotFound => "Check that the input/output path exists.".to_owned(),
                IoErrorKind::PermissionDenied => "Verify filesystem read/write permissions.".to_owned(),
                IoErrorKind::NonSeekable => {
                    "Container requires seekable storage or a tiled/streaming-friendly format."
                        .to_owned()
                }
                _ => "Retry I/O or verify source readability and byte limits.".to_owned(),
            }),
            ImgError::CycleDetected { .. } => Some(
                "Container metadata contains cyclic IFD/box offsets; reject input as adversarial."
                    .to_owned(),
            ),
            ImgError::Cancelled { .. } => {
                Some("Increase `--timeout-ms` or narrow the active mask/ROI.".to_owned())
            }
            ImgError::IntegerOverflow { .. } => Some(
                "Input dimensions or strides overflow checked arithmetic; reduce `--max-width`/`--max-height` or crop."
                    .to_owned(),
            ),
        };

        Self {
            code: err.code().into(),
            category: err.category().into(),
            message: err.to_string().into_boxed_str(),
            node_id: None,
            limit: ctx.limit,
            observed: ctx.observed,
            retryable: err.retryable(),
            remediation: remediation.map(String::into_boxed_str),
        }
    }
}

impl From<std::io::Error> for AgentError {
    fn from(err: std::io::Error) -> Self {
        ImgError::from(err).into()
    }
}

/// Produce an actionable remediation hint for any [`BudgetKind`] failure.
pub fn remediation_for_budget_kind(kind: BudgetKind, limit: u64, observed: u64) -> String {
    match kind {
        BudgetKind::Width => format!(
            "Observed width {observed} exceeds limit {limit}; raise `--max-width` or crop/downscale to a smaller ROI."
        ),
        BudgetKind::Height => format!(
            "Observed height {observed} exceeds limit {limit}; raise `--max-height` or crop/downscale to a smaller ROI."
        ),
        BudgetKind::Pixels => format!(
            "Observed pixel count {observed} exceeds limit {limit}; add a crop/mask ROI or raise `--max-width`/`--max-height`."
        ),
        BudgetKind::LiveBytes | BudgetKind::TotalBytes => format!(
            "Estimated memory {observed} B exceeds limit {limit} B; raise `--max-mem`, restrict active mask/ROI, or convert to a tiled COG/TIFF/EXR."
        ),
        BudgetKind::BytesRead => format!(
            "Estimated bytes read {observed} B exceeds limit {limit} B; raise `--max-bytes-read` or use a Tier-A tiled container with an ROI mask."
        ),
        BudgetKind::RangeRequests => format!(
            "Estimated range requests {observed} exceeds limit {limit}; narrow the ROI mask or coalesce range reads."
        ),
        BudgetKind::WallMs => format!(
            "Timeout budget {limit} ms exceeded ({observed} ms); raise `--timeout-ms` or reduce active tiles."
        ),
        BudgetKind::Frames => format!(
            "Frame count {observed} exceeds limit {limit}; target a single frame or raise max_frames."
        ),
        BudgetKind::IfdEntries | BudgetKind::RecursionDepth => format!(
            "Container/DAG structure depth {observed} exceeds limit {limit}; simplify DAG or reject adversarial input."
        ),
        BudgetKind::Scans => format!(
            "Progressive JPEG scan count {observed} exceeds limit {limit}; re-encode as baseline JPEG or tiled TIFF."
        ),
        BudgetKind::DecompressedRatio => format!(
            "Decompression ratio {observed}x exceeds limit {limit}x; reject potential decompression bomb."
        ),
        BudgetKind::ChunkBytes => format!(
            "Chunk size {observed} B exceeds limit {limit} B; reject potential chunk allocation bomb."
        ),
        BudgetKind::MetadataBytes => format!(
            "Metadata size {observed} B exceeds limit {limit} B; strip oversized EXIF/ICC/XMP metadata."
        ),
        BudgetKind::TileCount => format!(
            "Tile count {observed} exceeds limit {limit}; reduce dimensions or raise budget."
        ),
    }
}
