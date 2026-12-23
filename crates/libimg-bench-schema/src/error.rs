use thiserror::Error;

/// Typed errors returned by `libimg-bench-schema` validation, canonicalization, and SQLite ingestion.
#[derive(Debug, Error)]
pub enum SchemaError {
    #[error("unsupported schema_version '{found}'; expected '{expected}'")]
    UnsupportedSchemaVersion { expected: String, found: String },

    #[error("non-finite floating-point value at '{path}'")]
    NonFiniteFloat { path: String },

    #[error("digest mismatch for '{field}': expected '{expected}', got '{found}'")]
    DigestMismatch {
        field: String,
        expected: String,
        found: String,
    },

    #[error("validation failed for '{field}': {message}")]
    Validation { field: String, message: String },

    #[error("cannot rank result '{trial_id}': {reason}")]
    InvalidRankingFlag { trial_id: String, reason: String },

    #[error("missing foreign-key dimension '{table}' for key '{key}'")]
    MissingForeignKey { table: String, key: String },

    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("TOML deserialization error: {0}")]
    Toml(#[from] toml::de::Error),

    #[cfg(not(target_arch = "wasm32"))]
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, SchemaError>;
