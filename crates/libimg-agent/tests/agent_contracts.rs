#![forbid(unsafe_code)]

//! Behavioral contract tests for `libimg-agent` (`AgentError`, budget
//! remediations, JSON `load_config_path`, and `diff_paths` error handling).

use libimg::core::{BudgetKind, ImgError, IoErrorKind};
use libimg_agent::{AgentContext, AgentError, diff_paths, remediation_for_budget_kind};

#[test]
fn agent_error_constructors_conversions_and_remediations() {
    let t = AgentError::timeout(100, 250);
    assert_eq!(t.code.as_ref(), "TIMEOUT");
    assert!(t.retryable);
    assert_ne!(t.exit_code(), 0);
    assert!(t.to_json_pretty().contains("TIMEOUT"));
    assert!(t.to_json_compact().contains("250"));

    let i = AgentError::internal("state mismatch");
    assert_eq!(i.code.as_ref(), "INTERNAL");
    assert!(!i.retryable);
    assert_ne!(i.exit_code(), 0);

    for err in [
        ImgError::unsupported("feat", None),
        ImgError::IoError {
            io_kind: IoErrorKind::NotFound,
            message: "nf".into(),
            offset: None,
        },
        ImgError::IoError {
            io_kind: IoErrorKind::PermissionDenied,
            message: "pd".into(),
            offset: None,
        },
        ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            message: "ns".into(),
            offset: None,
        },
        ImgError::Cancelled {
            reason: "stop".into(),
        },
    ] {
        let ae = AgentError::from(err);
        assert!(ae.remediation.is_some());
        assert_ne!(ae.exit_code(), 0);
    }
    let io_ae = AgentError::from(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    assert!(io_ae.remediation.is_some());

    for kind in [
        BudgetKind::Width,
        BudgetKind::Height,
        BudgetKind::Pixels,
        BudgetKind::LiveBytes,
        BudgetKind::TotalBytes,
        BudgetKind::BytesRead,
        BudgetKind::RangeRequests,
        BudgetKind::WallMs,
        BudgetKind::Frames,
        BudgetKind::IfdEntries,
        BudgetKind::RecursionDepth,
        BudgetKind::Scans,
        BudgetKind::DecompressedRatio,
        BudgetKind::ChunkBytes,
        BudgetKind::MetadataBytes,
        BudgetKind::TileCount,
    ] {
        let msg = remediation_for_budget_kind(kind, 10, 20);
        assert!(!msg.is_empty(), "{kind:?}");
    }
}

#[test]
fn agent_config_json_loading_and_diff_missing_right() {
    let dir = tempfile::tempdir().unwrap();
    let mut ctx = AgentContext::new(libimg::core::ResourceBudget::default()).unwrap();

    // Invalid JSON and empty bundle JSON via load_config_path.
    let bad_json = dir.path().join("bad.json");
    std::fs::write(&bad_json, "{not json").unwrap();
    assert!(ctx.load_config_path(&bad_json).is_err());

    let bundle_json = dir.path().join("bundle.json");
    std::fs::write(&bundle_json, "{}").unwrap();
    let _ = ctx.load_config_path(&bundle_json);

    // Unsupported extension rejected.
    let bad_ext = dir.path().join("cfg.yaml");
    std::fs::write(&bad_ext, "a: 1").unwrap();
    assert!(ctx.load_config_path(&bad_ext).is_err());

    // diff_paths when left exists and right is missing.
    let missing = dir.path().join("nope.png");
    assert!(diff_paths(&bad_ext, &missing, 0.0, &ctx).is_err());
}
