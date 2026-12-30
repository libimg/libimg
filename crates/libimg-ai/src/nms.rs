//! Deterministic, strictly finite Non-Maximum Suppression (NMS) and Soft-NMS
//! over oriented normalized `[x, y, w, h]` detections.
//!
//! Soft-NMS reference: N. Bodla et al., "Soft-NMS — Improving Object Detection
//! With One Line of Code", ICCV 2017.

use core::cmp::Ordering;

use libimg_core::{ImgError, ImgResult, sort_unstable_compact_by};
use serde::{Deserialize, Serialize};

use crate::align::{FaceLandmarks5, NormRect, canon_zero_f32};

/// Single stateless detection in oriented normalized `[0, 1]` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// Bounding box `[x, y, w, h]` in oriented `[0, 1]` space.
    pub rect: NormRect,
    /// Finite confidence score.
    pub score: f32,
    /// Class identifier (`0` for single-class face detection).
    pub class_id: u32,
    /// Optional 5-point facial landmarks in oriented normalized `[0, 1]` space.
    pub landmarks: Option<FaceLandmarks5>,
}

impl Detection {
    /// Validate bounding box, finite score, and optional landmark finiteness.
    pub fn validate(&self) -> ImgResult<()> {
        self.rect.validate()?;
        if !self.score.is_finite() {
            return Err(ImgError::malformed(
                format!("detection score must be finite, got {}", self.score),
                None,
            ));
        }
        if let Some(lm) = &self.landmarks {
            lm.validate()?;
        }
        Ok(())
    }
}

/// Configuration for [`nms_detections`] and [`soft_nms_detections`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NmsConfig {
    /// IoU suppression threshold in `[0.0, 1.0]`. Hard NMS and linear Soft-NMS
    /// act on boxes with `iou > iou_threshold`.
    pub iou_threshold: f32,
    /// Minimum retained score (inclusive; detections with `score < score_threshold`
    /// are discarded).
    pub score_threshold: f32,
    /// Maximum number of returned detections (`0` returns an empty vector).
    pub max_detections: usize,
    /// When `true`, suppress across all classes; when `false`, only suppress
    /// candidates sharing the same `class_id`.
    pub class_agnostic: bool,
}

impl Default for NmsConfig {
    fn default() -> Self {
        Self {
            iou_threshold: 0.45,
            score_threshold: 0.0,
            max_detections: 256,
            class_agnostic: false,
        }
    }
}

impl NmsConfig {
    /// Validate threshold finiteness and range.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.iou_threshold.is_finite() || !(0.0..=1.0).contains(&self.iou_threshold) {
            return Err(ImgError::malformed(
                format!(
                    "NMS iou_threshold must be finite in [0, 1], got {}",
                    self.iou_threshold
                ),
                None,
            ));
        }
        if !self.score_threshold.is_finite() {
            return Err(ImgError::malformed(
                format!(
                    "NMS score_threshold must be finite, got {}",
                    self.score_threshold
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Score-decay rule used by [`soft_nms_detections`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum SoftNmsMethod {
    /// Multiply score by `1 - iou` whenever `iou > config.iou_threshold`.
    Linear,
    /// Multiply score by `exp(-iou^2 / sigma)` for every overlapping candidate
    /// (`sigma` must be finite and strictly positive).
    Gaussian {
        /// Positive Gaussian decay variance parameter (typically `0.5`).
        sigma: f32,
    },
}

impl SoftNmsMethod {
    /// Validate method parameters.
    pub fn validate(&self) -> ImgResult<()> {
        if let Self::Gaussian { sigma } = *self
            && (!sigma.is_finite() || sigma <= 0.0)
        {
            return Err(ImgError::malformed(
                format!("Soft-NMS Gaussian sigma must be finite and > 0, got {sigma}"),
                None,
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct IndexedDet {
    det: Detection,
    orig_idx: usize,
}

/// Deterministic total order: `score` descending (`-0.0` canonicalized to
/// `+0.0`), then `class_id` ascending, then original input index ascending.
#[inline]
fn cmp_best_first(a: &IndexedDet, b: &IndexedDet) -> Ordering {
    b.det
        .score
        .total_cmp(&a.det.score)
        .then_with(|| a.det.class_id.cmp(&b.det.class_id))
        .then_with(|| a.orig_idx.cmp(&b.orig_idx))
}

fn collect_valid_candidates(
    detections: &[Detection],
    score_threshold: f32,
) -> ImgResult<Vec<IndexedDet>> {
    let mut candidates = Vec::new();
    for (orig_idx, det) in detections.iter().enumerate() {
        det.validate()?;
        let mut norm = *det;
        norm.score = canon_zero_f32(norm.score);
        if norm.score >= score_threshold {
            candidates.push(IndexedDet {
                det: norm,
                orig_idx,
            });
        }
    }
    Ok(candidates)
}

/// Run deterministic greedy Non-Maximum Suppression over `detections`.
///
/// Ties break by `(score desc, class_id asc, input_index asc)`. Returns an
/// empty vector for empty input or `max_detections == 0` (still validating
/// `config` and all input detections).
pub fn nms_detections(detections: &[Detection], config: &NmsConfig) -> ImgResult<Vec<Detection>> {
    config.validate()?;
    if detections.is_empty() {
        return Ok(Vec::new());
    }
    let mut candidates = collect_valid_candidates(detections, config.score_threshold)?;
    if config.max_detections == 0 || candidates.is_empty() {
        return Ok(Vec::new());
    }

    sort_unstable_compact_by(&mut candidates, cmp_best_first);

    let cap = config.max_detections.min(candidates.len());
    let mut kept: Vec<Detection> = Vec::with_capacity(cap);
    for cand in candidates {
        if kept.len() >= cap {
            break;
        }
        let suppressed = kept.iter().any(|prev| {
            (config.class_agnostic || prev.class_id == cand.det.class_id)
                && prev.rect.iou(cand.det.rect) > config.iou_threshold
        });
        if !suppressed {
            kept.push(cand.det);
        }
    }
    Ok(kept)
}

/// Run deterministic Soft-NMS over `detections` using `method`.
///
/// At each iteration the remaining candidate ranked first by
/// `(score desc, class_id asc, input_index asc)` is emitted, and overlapping
/// remaining candidates (same class unless `config.class_agnostic`) have their
/// scores decayed in `f64` and pruned once below `config.score_threshold`.
///
/// Retained candidate scores (`>= config.score_threshold`) must be
/// non-negative (`>= 0.0`): multiplicative decay by a weight in `[0, 1)` would
/// otherwise raise negative scores (e.g. raw logits) toward `0`. Any retained
/// negative score fails closed.
pub fn soft_nms_detections(
    detections: &[Detection],
    config: &NmsConfig,
    method: SoftNmsMethod,
) -> ImgResult<Vec<Detection>> {
    config.validate()?;
    method.validate()?;
    if detections.is_empty() {
        return Ok(Vec::new());
    }
    let mut remaining = collect_valid_candidates(detections, config.score_threshold)?;
    for cand in &remaining {
        if cand.det.score < 0.0 {
            return Err(ImgError::malformed(
                format!(
                    "soft_nms_detections requires non-negative retained scores, got {}",
                    cand.det.score
                ),
                None,
            ));
        }
    }
    if config.max_detections == 0 || remaining.is_empty() {
        return Ok(Vec::new());
    }

    let cap = config.max_detections.min(remaining.len());
    let mut kept = Vec::with_capacity(cap);

    while !remaining.is_empty() && kept.len() < cap {
        let mut best_pos = 0usize;
        for i in 1..remaining.len() {
            if cmp_best_first(&remaining[i], &remaining[best_pos]).is_lt() {
                best_pos = i;
            }
        }
        let best = remaining.swap_remove(best_pos);
        if best.det.score < config.score_threshold {
            break;
        }
        kept.push(best.det);

        let mut i = 0usize;
        while i < remaining.len() {
            if config.class_agnostic || remaining[i].det.class_id == best.det.class_id {
                let iou = best.det.rect.iou(remaining[i].det.rect);
                let weight = match method {
                    SoftNmsMethod::Linear => {
                        if iou > config.iou_threshold {
                            (1.0 - f64::from(iou)).clamp(0.0, 1.0)
                        } else {
                            1.0
                        }
                    }
                    SoftNmsMethod::Gaussian { sigma } => {
                        if iou > 0.0 {
                            let d = f64::from(iou);
                            (-(d * d) / f64::from(sigma)).exp().clamp(0.0, 1.0)
                        } else {
                            1.0
                        }
                    }
                };
                if weight < 1.0 {
                    let decayed =
                        canon_zero_f32((f64::from(remaining[i].det.score) * weight) as f32);
                    remaining[i].det.score = decayed;
                    if decayed < config.score_threshold {
                        remaining.swap_remove(i);
                        continue;
                    }
                }
            }
            i += 1;
        }
    }

    Ok(kept)
}
