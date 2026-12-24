use std::path::Path;
use std::time::Instant;

use libimg_codec::DecodedImage;
use libimg_core::{ImgError, ResourceBudget};
use libimg_io::FileSource;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::AgentContext;
use crate::error::{AgentError, AgentResult};

/// Quantitative image comparison report produced by `libimg diff`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiffReport {
    pub width: u32,
    pub height: u32,
    pub exact_match: bool,
    pub max_abs: f64,
    pub rmse: f64,
    pub psnr_db: Option<f64>,
    pub mismatches: usize,
    pub abs_tol: f64,
    pub sha256_left_rgba: String,
    pub sha256_right_rgba: String,
}

/// Compare two image files under `ctx.budget()`, computing exact SHA-256 RGBA digests,
/// `max_abs`, `rmse`, `psnr_db`, and mismatch count exceeding `abs_tol`.
pub fn diff_paths(
    left: &Path,
    right: &Path,
    abs_tol: f64,
    ctx: &AgentContext,
) -> AgentResult<DiffReport> {
    let started = Instant::now();
    let budget = ctx.budget();
    if !abs_tol.is_finite() || abs_tol < 0.0 {
        return Err(AgentError::invalid_input(
            "abs_tol must be finite and >= 0.0",
            Some("Pass `--abs-tol 0.0` or a small positive tolerance like `1e-3`.".to_owned()),
        ));
    }

    let left_src = FileSource::open(left).map_err(|e| {
        AgentError::io(
            format!("failed to open left image `{}`: {e}", left.display()),
            false,
        )
    })?;
    let right_src = FileSource::open(right).map_err(|e| {
        AgentError::io(
            format!("failed to open right image `{}`: {e}", right.display()),
            false,
        )
    })?;

    let (left_img, left_snap) = ctx
        .img()
        .decode_source(&left_src)
        .map_err(AgentError::from)?;
    check_diff_timeout(started, budget)?;

    let (right_img, right_snap) = ctx
        .img()
        .decode_source(&right_src)
        .map_err(AgentError::from)?;
    check_diff_timeout(started, budget)?;

    let combined_read = left_snap.bytes_read.saturating_add(right_snap.bytes_read);
    budget
        .check_bytes_read(combined_read)
        .map_err(AgentError::from)?;

    let report = diff_images_with_budget(&left_img, &right_img, abs_tol, budget)?;
    check_diff_timeout(started, budget)?;
    Ok(report)
}

/// Compare two already-decoded images under normalized RGBA `f32` semantics.
pub fn diff_images(
    left: &DecodedImage,
    right: &DecodedImage,
    abs_tol: f64,
) -> AgentResult<DiffReport> {
    diff_images_with_budget(left, right, abs_tol, &ResourceBudget::default())
}

/// Compare two already-decoded images under normalized RGBA `f32` semantics while
/// enforcing `budget` before allocating `32 B/px` (`left_rgba + right_rgba`).
pub fn diff_images_with_budget(
    left: &DecodedImage,
    right: &DecodedImage,
    abs_tol: f64,
    budget: &ResourceBudget,
) -> AgentResult<DiffReport> {
    if !abs_tol.is_finite() || abs_tol < 0.0 {
        return Err(AgentError::invalid_input(
            "abs_tol must be finite and >= 0.0",
            None,
        ));
    }
    if (left.spec.width, left.spec.height) != (right.spec.width, right.spec.height) {
        return Err(AgentError::invalid_input(
            format!(
                "image dimensions mismatch: left is {}x{}, right is {}x{}",
                left.spec.width, left.spec.height, right.spec.width, right.spec.height
            ),
            Some("Resize or crop images to matching dimensions before diffing.".to_owned()),
        ));
    }

    let w = left.spec.width;
    let h = left.spec.height;
    budget.check_dimensions(w, h).map_err(AgentError::from)?;
    let px = u64::from(w).checked_mul(u64::from(h)).ok_or_else(|| {
        AgentError::from(ImgError::overflow(
            "diff_pixels",
            Some(u64::from(w)),
            Some(u64::from(h)),
        ))
    })?;
    let f32_pair_bytes = px.checked_mul(32).ok_or_else(|| {
        AgentError::from(ImgError::overflow("diff_rgba_f32_pair", Some(px), Some(32)))
    })?;
    let left_buf = left.spec.buffer_bytes_u64().map_err(AgentError::from)?;
    let right_buf = right.spec.buffer_bytes_u64().map_err(AgentError::from)?;
    let live_total = left_buf
        .checked_add(right_buf)
        .and_then(|v| v.checked_add(f32_pair_bytes))
        .ok_or_else(|| AgentError::from(ImgError::overflow("diff_live_bytes", None, None)))?;
    budget
        .check_alloc_bytes(live_total)
        .map_err(AgentError::from)?;

    let left_rgba = left.to_rgba_f32().map_err(AgentError::from)?;
    let right_rgba = right.to_rgba_f32().map_err(AgentError::from)?;

    let sha256_left_rgba = sha256_rgba_f32(&left_rgba);
    let sha256_right_rgba = sha256_rgba_f32(&right_rgba);

    let mut exact_match = true;
    let mut max_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut mismatches = 0usize;
    let total_lanes = (left_rgba.len() as f64) * 4.0;

    for (a, b) in left_rgba.iter().zip(&right_rgba) {
        for c in 0..4 {
            if a[c].to_bits() != b[c].to_bits() {
                exact_match = false;
            }
            let av = f64::from(a[c]);
            let bv = f64::from(b[c]);
            if !av.is_finite() || !bv.is_finite() {
                if av.to_bits() != bv.to_bits() {
                    mismatches += 1;
                    max_abs = f64::MAX;
                    sum_sq = f64::MAX;
                }
                continue;
            }
            let d = (av - bv).abs();
            if d > max_abs {
                max_abs = d;
            }
            if d > abs_tol {
                mismatches += 1;
            }
            sum_sq += d * d;
        }
    }

    let mse = if total_lanes == 0.0 {
        0.0
    } else {
        sum_sq / total_lanes
    };
    let rmse = mse.sqrt();
    let psnr_db = if mse == 0.0 {
        None
    } else if !mse.is_finite() {
        Some(0.0)
    } else {
        Some(10.0 * (1.0 / mse).log10())
    };

    Ok(DiffReport {
        width: left.spec.width,
        height: left.spec.height,
        exact_match,
        max_abs,
        rmse,
        psnr_db,
        mismatches,
        abs_tol,
        sha256_left_rgba,
        sha256_right_rgba,
    })
}

fn check_diff_timeout(started: Instant, budget: &ResourceBudget) -> AgentResult<()> {
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if elapsed_ms > budget.max_wall_ms {
        return Err(AgentError::timeout(budget.max_wall_ms, elapsed_ms));
    }
    Ok(())
}

fn sha256_rgba_f32(pixels: &[[f32; 4]]) -> String {
    let mut hasher = Sha256::new();
    for px in pixels {
        for ch in px {
            hasher.update(ch.to_le_bytes());
        }
    }
    hex::encode(hasher.finalize())
}
