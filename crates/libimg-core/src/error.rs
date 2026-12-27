use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Alias for results returned across `libimg` crates.
pub type ImgResult<T> = Result<T, ImgError>;

/// Resource limit category exceeded during validation, I/O, or execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetKind {
    Width,
    Height,
    Pixels,
    LiveBytes,
    TotalBytes,
    WallMs,
    Frames,
    IfdEntries,
    Scans,
    DecompressedRatio,
    ChunkBytes,
    RecursionDepth,
    BytesRead,
    RangeRequests,
    MetadataBytes,
    TileCount,
}

/// Transport/IO error sub-kind, serializable and `Clone`-safe across FFI/WASM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoErrorKind {
    UnexpectedEof,
    NotFound,
    PermissionDenied,
    TimedOut,
    Interrupted,
    InvalidData,
    OutOfMemory,
    NonSeekable,
    Other,
}

impl From<std::io::ErrorKind> for IoErrorKind {
    fn from(kind: std::io::ErrorKind) -> Self {
        match kind {
            std::io::ErrorKind::UnexpectedEof => Self::UnexpectedEof,
            std::io::ErrorKind::NotFound => Self::NotFound,
            std::io::ErrorKind::PermissionDenied => Self::PermissionDenied,
            std::io::ErrorKind::TimedOut => Self::TimedOut,
            std::io::ErrorKind::Interrupted => Self::Interrupted,
            std::io::ErrorKind::InvalidData => Self::InvalidData,
            std::io::ErrorKind::OutOfMemory => Self::OutOfMemory,
            _ => Self::Other,
        }
    }
}

/// Structured context extracted from any [`ImgError`] for JSON/agent reporting.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ErrorContext {
    pub kind: Option<BudgetKind>,
    pub limit: Option<u64>,
    pub observed: Option<u64>,
    pub offset: Option<u64>,
    pub detail: Option<String>,
}

/// Typed, machine-readable error across all `libimg` seams.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[serde(tag = "error_type", rename_all = "snake_case")]
pub enum ImgError {
    #[error("resource budget exceeded ({kind:?}): observed {observed} > limit {limit}")]
    BudgetExceeded {
        kind: BudgetKind,
        limit: u64,
        observed: u64,
        offset: Option<u64>,
        detail: Option<String>,
    },

    #[error("malformed container: {message}")]
    MalformedContainer {
        kind: Option<BudgetKind>,
        message: String,
        limit: Option<u64>,
        observed: Option<u64>,
        offset: Option<u64>,
    },

    #[error("unsupported feature: {message}")]
    UnsupportedFeature {
        message: String,
        offset: Option<u64>,
    },

    #[error("I/O error ({io_kind:?}): {message}")]
    IoError {
        io_kind: IoErrorKind,
        message: String,
        offset: Option<u64>,
    },

    #[error("cycle detected at offset {offset} (step {step}, depth {depth})")]
    CycleDetected {
        offset: u64,
        step: u64,
        depth: u32,
        limit: Option<u64>,
    },

    #[error("operation cancelled: {reason}")]
    Cancelled { reason: String },

    #[error("integer overflow during {operation}")]
    IntegerOverflow {
        operation: &'static str,
        lhs: Option<u64>,
        rhs: Option<u64>,
        offset: Option<u64>,
    },
}

impl ImgError {
    /// Construct a [`ImgError::BudgetExceeded`] with optional byte offset and detail.
    #[cold]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn budget_exceeded(kind: BudgetKind, limit: u64, observed: u64) -> Self {
        Self::BudgetExceeded {
            kind,
            limit,
            observed,
            offset: None,
            detail: None,
        }
    }

    /// Construct a [`ImgError::BudgetExceeded`] at a specific stream offset.
    #[cold]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn budget_exceeded_at(
        kind: BudgetKind,
        limit: u64,
        observed: u64,
        offset: u64,
        detail: impl Into<String>,
    ) -> Self {
        Self::BudgetExceeded {
            kind,
            limit,
            observed,
            offset: Some(offset),
            detail: Some(detail.into()),
        }
    }

    /// Construct a [`ImgError::MalformedContainer`].
    #[cold]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn malformed(message: impl Into<String>, offset: Option<u64>) -> Self {
        Self::MalformedContainer {
            kind: None,
            message: message.into(),
            limit: None,
            observed: None,
            offset,
        }
    }

    /// Construct a [`ImgError::MalformedContainer`] with expected/observed bounds.
    #[cold]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn malformed_bounds(
        message: impl Into<String>,
        offset: Option<u64>,
        limit: u64,
        observed: u64,
    ) -> Self {
        Self::MalformedContainer {
            kind: None,
            message: message.into(),
            limit: Some(limit),
            observed: Some(observed),
            offset,
        }
    }

    /// Construct a [`ImgError::UnsupportedFeature`].
    #[cold]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn unsupported(message: impl Into<String>, offset: Option<u64>) -> Self {
        Self::UnsupportedFeature {
            message: message.into(),
            offset,
        }
    }

    /// Construct a [`ImgError::IntegerOverflow`].
    #[cold]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn overflow(operation: &'static str, lhs: Option<u64>, rhs: Option<u64>) -> Self {
        Self::IntegerOverflow {
            operation,
            lhs,
            rhs,
            offset: None,
        }
    }

    /// Return the budget kind if applicable.
    pub fn kind(&self) -> Option<BudgetKind> {
        match self {
            Self::BudgetExceeded { kind, .. } => Some(*kind),
            Self::MalformedContainer { kind, .. } => *kind,
            _ => None,
        }
    }

    /// Return the limit associated with this error, if any.
    pub fn limit(&self) -> Option<u64> {
        match self {
            Self::BudgetExceeded { limit, .. } => Some(*limit),
            Self::MalformedContainer { limit, .. } => *limit,
            Self::CycleDetected { limit, .. } => *limit,
            _ => None,
        }
    }

    /// Return the observed value associated with this error, if any.
    pub fn observed(&self) -> Option<u64> {
        match self {
            Self::BudgetExceeded { observed, .. } => Some(*observed),
            Self::MalformedContainer { observed, .. } => *observed,
            Self::CycleDetected { step, .. } => Some(*step),
            _ => None,
        }
    }

    /// Return the byte offset associated with this error, if any.
    pub fn offset(&self) -> Option<u64> {
        match self {
            Self::BudgetExceeded { offset, .. }
            | Self::MalformedContainer { offset, .. }
            | Self::UnsupportedFeature { offset, .. }
            | Self::IoError { offset, .. }
            | Self::IntegerOverflow { offset, .. } => *offset,
            Self::CycleDetected { offset, .. } => Some(*offset),
            Self::Cancelled { .. } => None,
        }
    }

    /// Stable machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::BudgetExceeded { .. } => "BUDGET_EXCEEDED",
            Self::MalformedContainer { .. } => "MALFORMED_CONTAINER",
            Self::UnsupportedFeature { .. } => "UNSUPPORTED_FEATURE",
            Self::IoError { .. } => "IO_ERROR",
            Self::CycleDetected { .. } => "CYCLE_DETECTED",
            Self::Cancelled { .. } => "CANCELLED",
            Self::IntegerOverflow { .. } => "INTEGER_OVERFLOW",
        }
    }

    /// High-level category label for structured diagnostics.
    pub fn category(&self) -> &'static str {
        match self {
            Self::BudgetExceeded { .. } => "budget",
            Self::MalformedContainer { .. } | Self::CycleDetected { .. } => "input",
            Self::UnsupportedFeature { .. } => "capability",
            Self::IoError { .. } => "transport",
            Self::Cancelled { .. } => "control",
            Self::IntegerOverflow { .. } => "arithmetic",
        }
    }

    /// Whether an operation failing with this error is typically transient/retryable.
    pub fn retryable(&self) -> bool {
        matches!(
            self,
            Self::IoError {
                io_kind: IoErrorKind::TimedOut | IoErrorKind::Interrupted,
                ..
            }
        )
    }

    /// Extract unified [`ErrorContext`].
    pub fn context(&self) -> ErrorContext {
        ErrorContext {
            kind: self.kind(),
            limit: self.limit(),
            observed: self.observed(),
            offset: self.offset(),
            detail: Some(self.to_string()),
        }
    }
}

impl From<std::io::Error> for ImgError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError {
            io_kind: err.kind().into(),
            message: err.to_string(),
            offset: None,
        }
    }
}
