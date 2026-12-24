use std::path::Path;

use libimg_codec::DecodedImage;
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

    let (left_img, _) = ctx
        .img()
        .decode_source(&left_src)
        .map_err(AgentError::from)?;
    let (right_img, _) = ctx
        .img()
        .decode_source(&right_src)
        .map_err(AgentError::from)?;

    diff_images(&left_img, &right_img, abs_tol)
}

/// Compare two already-decoded images under normalized RGBA `f32` semantics.
pub fn diff_images(
    left: &DecodedImage,
    right: &DecodedImage,
    abs_tol: f64,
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

fn sha256_rgba_f32(pixels: &[[f32; 4]]) -> String {
    let mut hasher = Sha256::new();
    for px in pixels {
        for ch in px {
            hasher.update(ch.to_le_bytes());
        }
    }
    hex::encode(hasher.finalize())
}
