//! Stateless vision model traits ([`FaceDetector`], [`FaceEmbedder`],
//! [`ImageEmbedder`], [`Segmenter`]) and [`VisionGraph`]-backed implementations.
//!
//! Every trait operates purely via `&self` on single images or small batches
//! with zero catalog database, zero cross-photo clustering, zero persistent
//! identity state, and zero network/model-hub downloads.

use libimg_core::{ImgError, ImgResult, ResourceBudget};
use libimg_ir::{AlphaPrecision, MASK_TILE_EDGE, MASK_TILE_PIXELS, Mask, MaskBuilder};
use serde::{Deserialize, Serialize};

use crate::align::{FaceLandmarks5, NormRect, canon_zero_f32};
use crate::graph::{CpuVisionBackend, VisionGraph, VisionModelBackend, WeightStore};
use crate::nms::{Detection, NmsConfig, SoftNmsMethod, nms_detections, soft_nms_detections};
use crate::preprocess::{ImageInput, ImagePreprocess, PreprocessTransform};
use crate::tensor::{AiTensor, ModelManifest};
use crate::vector::l2_normalize;

/// Number of floats per decoded face candidate:
/// `[score, x, y, w, h, lx0, ly0, lx1, ly1, lx2, ly2, lx3, ly3, lx4, ly4]`.
pub const FACE_CANDIDATE_FIELDS: usize = 15;

/// Stateless single-image face detector emitting oriented normalized
/// `[x, y, w, h]` detections with optional 5-point landmarks.
pub trait FaceDetector: Send + Sync {
    /// Detect faces in `image` under `budget`.
    fn detect_faces(
        &self,
        image: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<Detection>>;
}

/// Stateless aligned-face embedder producing L2-normalized vectors.
pub trait FaceEmbedder: Send + Sync {
    /// Expected output embedding dimensionality (e.g. `512` for ArcFace).
    fn embedding_dim(&self) -> usize;

    /// Compute an L2-normalized embedding for one aligned face crop.
    fn embed_face(
        &self,
        aligned_face: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<f32>>;
}

/// Stateless single/batch whole-image embedder producing L2-normalized vectors.
pub trait ImageEmbedder: Send + Sync {
    /// Expected output embedding dimensionality.
    fn embedding_dim(&self) -> usize;

    /// Compute an L2-normalized embedding for a single image.
    fn embed_image(&self, image: &ImageInput<'_>, budget: &ResourceBudget) -> ImgResult<Vec<f32>>;

    /// Compute L2-normalized embeddings for a non-empty batch of images.
    fn embed_images(
        &self,
        images: &[ImageInput<'_>],
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<Vec<f32>>>;
}

/// Stateless single-image semantic/subject mask segmenter.
pub trait Segmenter: Send + Sync {
    /// Predict a single-channel `[0.0, 1.0]` [`SegmentationMask`] for `image`.
    fn segment_mask(
        &self,
        image: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<SegmentationMask>;
}

/// Dense single-channel `[0.0, 1.0]` alpha mask returned by [`Segmenter`].
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentationMask {
    /// Mask width in pixels.
    pub width: u32,
    /// Mask height in pixels.
    pub height: u32,
    /// Row-major finite coverage values in `[0.0, 1.0]` (`width * height`).
    pub alpha: Vec<f32>,
    /// Preprocessing transform linking the mask's normalized `[0, 1]` space
    /// back to the oriented source image.
    pub transform: PreprocessTransform,
}

impl SegmentationMask {
    /// Convert this dense `[0, 1]` mask into a canonical 4-state `64 × 64`
    /// sparse `libimg_ir::Mask` with `U8` alpha precision under `budget`.
    pub fn to_sparse_mask_u8(&self, budget: &ResourceBudget) -> ImgResult<Mask> {
        budget.validate()?;
        let px = budget.check_dimensions(self.width, self.height)?;
        if self.alpha.len() as u64 != px {
            return Err(ImgError::malformed_bounds(
                "SegmentationMask alpha length does not match dimensions",
                None,
                px,
                self.alpha.len() as u64,
            ));
        }
        let mut builder = MaskBuilder::new((self.width, self.height), AlphaPrecision::U8, budget)?;
        let edge = MASK_TILE_EDGE as usize;
        let w = self.width as usize;
        let h = self.height as usize;
        let tiles_x = self.width.div_ceil(MASK_TILE_EDGE);
        let tiles_y = self.height.div_ceil(MASK_TILE_EDGE);

        for ty in 0..tiles_y {
            let y0 = (ty as usize) * edge;
            let vh = (h - y0).min(edge);
            for tx in 0..tiles_x {
                let x0 = (tx as usize) * edge;
                let vw = (w - x0).min(edge);
                let mut tile = [0u8; MASK_TILE_PIXELS];
                let mut all_zero = true;
                let mut all_full = true;
                for ly in 0..vh {
                    let src_row = &self.alpha[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + vw];
                    let dst_row = &mut tile[ly * edge..ly * edge + vw];
                    for (d, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                        let q = if v.is_finite() {
                            (v.clamp(0.0, 1.0) * 255.0).round() as u8
                        } else {
                            0
                        };
                        *d = q;
                        if q != 0 {
                            all_zero = false;
                        }
                        if q != 255 {
                            all_full = false;
                        }
                    }
                }
                if all_zero {
                    builder.set_empty(tx, ty);
                } else if all_full {
                    builder.set_full(tx, ty);
                } else {
                    builder.set_alpha_u8(tx, ty, tile)?;
                }
            }
        }
        builder.build(budget)
    }
}

/// Output tensor layout decoded by [`GraphFaceDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceHeadLayout {
    /// Dense `NCHW` grid `[1, 15, H, W]` where each spatial cell stores one
    /// candidate `[score, x, y, w, h, lx0, ly0, ..., lx4, ly4]` in normalized
    /// tensor `[0, 1]` coordinates.
    #[default]
    GridNchw,
    /// Flat candidate table `[1, K, 15]` (or `[K, 15]`) in normalized tensor
    /// `[0, 1]` coordinates.
    FlatCandidates,
}

/// Configuration for [`GraphFaceDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceDetectorConfig {
    /// Input preprocessing specification.
    pub preprocess: ImagePreprocess,
    /// Output head tensor layout.
    pub head_layout: FaceHeadLayout,
    /// Apply logistic sigmoid to raw candidate scores before thresholding.
    pub score_is_logit: bool,
    /// NMS threshold and cap configuration.
    pub nms: NmsConfig,
    /// Optional Soft-NMS decay method (`None` uses hard greedy NMS).
    pub soft_nms: Option<SoftNmsMethod>,
}

impl FaceDetectorConfig {
    /// Validate preprocessing and NMS settings.
    pub fn validate(&self) -> ImgResult<()> {
        self.preprocess.validate()?;
        self.nms.validate()?;
        if let Some(method) = self.soft_nms {
            method.validate()?;
        }
        Ok(())
    }
}

/// Stateless [`FaceDetector`] backed by a [`VisionGraph`] and any
/// [`VisionModelBackend`].
#[derive(Debug, Clone)]
pub struct GraphFaceDetector<B: VisionModelBackend = CpuVisionBackend> {
    backend: B,
    graph: VisionGraph,
    weights: WeightStore,
    config: FaceDetectorConfig,
    manifest: Option<ModelManifest>,
}

impl<B: VisionModelBackend> GraphFaceDetector<B> {
    /// Construct and validate a [`GraphFaceDetector`].
    pub fn new(
        backend: B,
        graph: VisionGraph,
        weights: WeightStore,
        config: FaceDetectorConfig,
        manifest: Option<ModelManifest>,
    ) -> ImgResult<Self> {
        config.validate()?;
        validate_single_io_graph(
            &graph,
            &weights,
            manifest.as_ref(),
            config.preprocess.target_encoding,
            "GraphFaceDetector",
        )?;
        Ok(Self {
            backend,
            graph,
            weights,
            config,
            manifest,
        })
    }

    /// Optional attached [`ModelManifest`].
    #[inline]
    pub const fn manifest(&self) -> Option<&ModelManifest> {
        self.manifest.as_ref()
    }
}

impl<B: VisionModelBackend> FaceDetector for GraphFaceDetector<B> {
    fn detect_faces(
        &self,
        image: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<Detection>> {
        let (input_tensor, tf) = self.config.preprocess.apply(image, budget)?;
        let (outputs, _) =
            self.backend
                .execute(&self.graph, &self.weights, &[input_tensor], budget)?;
        let head = first_output(&outputs, "GraphFaceDetector")?;
        head.check_finite("face_detector_head")?;

        let raw = decode_face_candidates(head, &self.config, &tf)?;
        match self.config.soft_nms {
            Some(method) => soft_nms_detections(&raw, &self.config.nms, method),
            None => nms_detections(&raw, &self.config.nms),
        }
    }
}

fn decode_face_candidates(
    head: &AiTensor,
    config: &FaceDetectorConfig,
    tf: &PreprocessTransform,
) -> ImgResult<Vec<Detection>> {
    let data = head.as_slice();
    let mut out = Vec::new();
    match config.head_layout {
        FaceHeadLayout::GridNchw => {
            let [n, c, h, w] = head.shape().as_nchw("GraphFaceDetector GridNchw")?;
            if n != 1 || c != FACE_CANDIDATE_FIELDS {
                return Err(ImgError::malformed(
                    format!(
                        "GraphFaceDetector GridNchw expects [1, {FACE_CANDIDATE_FIELDS}, H, W], got {:?}",
                        head.dims()
                    ),
                    None,
                ));
            }
            let plane = h * w;
            for idx in 0..plane {
                let mut fields = [0.0f32; FACE_CANDIDATE_FIELDS];
                for (f, slot) in fields.iter_mut().enumerate() {
                    *slot = data[f * plane + idx];
                }
                if let Some(det) = decode_one_face(&fields, config, tf)? {
                    out.push(det);
                }
            }
        }
        FaceHeadLayout::FlatCandidates => {
            let count = match head.dims() {
                &[1, k, FACE_CANDIDATE_FIELDS] | &[k, FACE_CANDIDATE_FIELDS] => k,
                other => {
                    return Err(ImgError::malformed(
                        format!(
                            "GraphFaceDetector FlatCandidates expects [1, K, {FACE_CANDIDATE_FIELDS}] or [K, {FACE_CANDIDATE_FIELDS}], got {other:?}"
                        ),
                        None,
                    ));
                }
            };
            let (rows, _) = data.as_chunks::<FACE_CANDIDATE_FIELDS>();
            for fields in rows.iter().take(count) {
                if let Some(det) = decode_one_face(fields, config, tf)? {
                    out.push(det);
                }
            }
        }
    }
    Ok(out)
}

fn decode_one_face(
    fields: &[f32; FACE_CANDIDATE_FIELDS],
    config: &FaceDetectorConfig,
    tf: &PreprocessTransform,
) -> ImgResult<Option<Detection>> {
    let score = if config.score_is_logit {
        sigmoid_f32(fields[0])
    } else {
        canon_zero_f32(fields[0])
    };
    if score < config.nms.score_threshold {
        return Ok(None);
    }
    let x1 = fields[1];
    let y1 = fields[2];
    let w = fields[3].max(0.0);
    let h = fields[4].max(0.0);
    let x2 = (f64::from(x1) + f64::from(w)).clamp(0.0, 1.0) as f32;
    let y2 = (f64::from(y1) + f64::from(h)).clamp(0.0, 1.0) as f32;
    let tensor_rect = NormRect::from_xyxy_clamped(x1, y1, x2, y2)?;
    let rect = tf.map_rect_to_source_norm(tensor_rect)?;
    let tensor_lm = FaceLandmarks5::from_array([
        [fields[5], fields[6]],
        [fields[7], fields[8]],
        [fields[9], fields[10]],
        [fields[11], fields[12]],
        [fields[13], fields[14]],
    ]);
    let landmarks = tf.map_landmarks_to_source_norm(tensor_lm)?;
    Ok(Some(Detection {
        rect,
        score,
        class_id: 0,
        landmarks: Some(landmarks),
    }))
}

/// Stateless [`FaceEmbedder`] backed by a [`VisionGraph`] returning `[1, D]`
/// (or `[D]`) embeddings followed by [`l2_normalize`].
#[derive(Debug, Clone)]
pub struct GraphFaceEmbedder<B: VisionModelBackend = CpuVisionBackend> {
    backend: B,
    graph: VisionGraph,
    weights: WeightStore,
    preprocess: ImagePreprocess,
    embedding_dim: usize,
    manifest: Option<ModelManifest>,
}

impl<B: VisionModelBackend> GraphFaceEmbedder<B> {
    /// Construct and validate a [`GraphFaceEmbedder`].
    pub fn new(
        backend: B,
        graph: VisionGraph,
        weights: WeightStore,
        preprocess: ImagePreprocess,
        embedding_dim: usize,
        manifest: Option<ModelManifest>,
    ) -> ImgResult<Self> {
        preprocess.validate()?;
        if embedding_dim == 0 {
            return Err(ImgError::malformed(
                "GraphFaceEmbedder embedding_dim must be strictly positive",
                None,
            ));
        }
        validate_single_io_graph(
            &graph,
            &weights,
            manifest.as_ref(),
            preprocess.target_encoding,
            "GraphFaceEmbedder",
        )?;
        Ok(Self {
            backend,
            graph,
            weights,
            preprocess,
            embedding_dim,
            manifest,
        })
    }

    /// Optional attached [`ModelManifest`].
    #[inline]
    pub const fn manifest(&self) -> Option<&ModelManifest> {
        self.manifest.as_ref()
    }
}

impl<B: VisionModelBackend> FaceEmbedder for GraphFaceEmbedder<B> {
    fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    fn embed_face(
        &self,
        aligned_face: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<f32>> {
        let (input_tensor, _) = self.preprocess.apply(aligned_face, budget)?;
        let (outputs, _) =
            self.backend
                .execute(&self.graph, &self.weights, &[input_tensor], budget)?;
        let out = first_output(&outputs, "GraphFaceEmbedder")?;
        extract_single_embedding(out, self.embedding_dim, "GraphFaceEmbedder")
    }
}

/// Stateless [`ImageEmbedder`] backed by a [`VisionGraph`] returning `[N, D]`
/// embeddings followed by per-row [`l2_normalize`].
#[derive(Debug, Clone)]
pub struct GraphImageEmbedder<B: VisionModelBackend = CpuVisionBackend> {
    backend: B,
    graph: VisionGraph,
    weights: WeightStore,
    preprocess: ImagePreprocess,
    embedding_dim: usize,
    manifest: Option<ModelManifest>,
}

impl<B: VisionModelBackend> GraphImageEmbedder<B> {
    /// Construct and validate a [`GraphImageEmbedder`].
    pub fn new(
        backend: B,
        graph: VisionGraph,
        weights: WeightStore,
        preprocess: ImagePreprocess,
        embedding_dim: usize,
        manifest: Option<ModelManifest>,
    ) -> ImgResult<Self> {
        preprocess.validate()?;
        if embedding_dim == 0 {
            return Err(ImgError::malformed(
                "GraphImageEmbedder embedding_dim must be strictly positive",
                None,
            ));
        }
        validate_single_io_graph(
            &graph,
            &weights,
            manifest.as_ref(),
            preprocess.target_encoding,
            "GraphImageEmbedder",
        )?;
        Ok(Self {
            backend,
            graph,
            weights,
            preprocess,
            embedding_dim,
            manifest,
        })
    }

    /// Optional attached [`ModelManifest`].
    #[inline]
    pub const fn manifest(&self) -> Option<&ModelManifest> {
        self.manifest.as_ref()
    }
}

impl<B: VisionModelBackend> ImageEmbedder for GraphImageEmbedder<B> {
    fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    fn embed_image(&self, image: &ImageInput<'_>, budget: &ResourceBudget) -> ImgResult<Vec<f32>> {
        let (input_tensor, _) = self.preprocess.apply(image, budget)?;
        let (outputs, _) =
            self.backend
                .execute(&self.graph, &self.weights, &[input_tensor], budget)?;
        let out = first_output(&outputs, "GraphImageEmbedder")?;
        extract_single_embedding(out, self.embedding_dim, "GraphImageEmbedder")
    }

    fn embed_images(
        &self,
        images: &[ImageInput<'_>],
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<Vec<f32>>> {
        let (batch_tensor, _) = self.preprocess.apply_batch(images, budget)?;
        let (outputs, _) =
            self.backend
                .execute(&self.graph, &self.weights, &[batch_tensor], budget)?;
        let out = first_output(&outputs, "GraphImageEmbedder")?;
        let [n, d] = out.shape().as_2d("GraphImageEmbedder batch output")?;
        if n != images.len() || d != self.embedding_dim {
            return Err(ImgError::malformed(
                format!(
                    "GraphImageEmbedder expected output [{}, {}], got [{n}, {d}]",
                    images.len(),
                    self.embedding_dim
                ),
                None,
            ));
        }
        let mut result = Vec::with_capacity(n);
        for row in out.as_slice().chunks_exact(d) {
            result.push(l2_normalize(row)?);
        }
        Ok(result)
    }
}

/// Configuration for [`GraphSegmenter`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SegmenterConfig {
    /// Input preprocessing specification.
    pub preprocess: ImagePreprocess,
    /// Channel index extracted from `[1, C, H, W]` graph output.
    pub class_channel: usize,
    /// Apply logistic sigmoid to raw logits before clamping to `[0, 1]`.
    pub apply_sigmoid: bool,
}

/// Stateless [`Segmenter`] backed by a [`VisionGraph`] emitting `[1, C, H, W]`.
#[derive(Debug, Clone)]
pub struct GraphSegmenter<B: VisionModelBackend = CpuVisionBackend> {
    backend: B,
    graph: VisionGraph,
    weights: WeightStore,
    config: SegmenterConfig,
    manifest: Option<ModelManifest>,
}

impl<B: VisionModelBackend> GraphSegmenter<B> {
    /// Construct and validate a [`GraphSegmenter`].
    pub fn new(
        backend: B,
        graph: VisionGraph,
        weights: WeightStore,
        config: SegmenterConfig,
        manifest: Option<ModelManifest>,
    ) -> ImgResult<Self> {
        config.preprocess.validate()?;
        validate_single_io_graph(
            &graph,
            &weights,
            manifest.as_ref(),
            config.preprocess.target_encoding,
            "GraphSegmenter",
        )?;
        Ok(Self {
            backend,
            graph,
            weights,
            config,
            manifest,
        })
    }

    /// Optional attached [`ModelManifest`].
    #[inline]
    pub const fn manifest(&self) -> Option<&ModelManifest> {
        self.manifest.as_ref()
    }
}

impl<B: VisionModelBackend> Segmenter for GraphSegmenter<B> {
    fn segment_mask(
        &self,
        image: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<SegmentationMask> {
        let (input_tensor, transform) = self.config.preprocess.apply(image, budget)?;
        let (outputs, _) =
            self.backend
                .execute(&self.graph, &self.weights, &[input_tensor], budget)?;
        let out = first_output(&outputs, "GraphSegmenter")?;
        out.check_finite("segmenter_output")?;
        let [n, c, h, w] = out.shape().as_nchw("GraphSegmenter output")?;
        if n != 1 || self.config.class_channel >= c {
            return Err(ImgError::malformed(
                format!(
                    "GraphSegmenter output {:?} invalid for batch=1, class_channel={}",
                    out.dims(),
                    self.config.class_channel
                ),
                None,
            ));
        }
        let width = u32::try_from(w)
            .map_err(|_| ImgError::overflow("segment_mask_width", Some(w as u64), None))?;
        let height = u32::try_from(h)
            .map_err(|_| ImgError::overflow("segment_mask_height", Some(h as u64), None))?;
        let px = budget.check_dimensions(width, height)?;
        let bytes = px
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("segment_mask_bytes", Some(px), Some(4)))?;
        budget.check_alloc_bytes(bytes)?;

        let plane = h * w;
        let src = &out.as_slice()
            [self.config.class_channel * plane..(self.config.class_channel + 1) * plane];
        let mut alpha = Vec::with_capacity(plane);
        for &v in src {
            let a = if self.config.apply_sigmoid {
                sigmoid_f32(v)
            } else {
                canon_zero_f32(v.clamp(0.0, 1.0))
            };
            alpha.push(a);
        }
        Ok(SegmentationMask {
            width,
            height,
            alpha,
            transform,
        })
    }
}

fn validate_single_io_graph(
    graph: &VisionGraph,
    weights: &WeightStore,
    manifest: Option<&ModelManifest>,
    target_encoding: crate::tensor::ColorEncoding,
    label: &str,
) -> ImgResult<()> {
    graph.validate(weights)?;
    if graph.inputs().len() != 1 || graph.outputs().len() != 1 {
        return Err(ImgError::malformed(
            format!(
                "{label} expects a 1-input, 1-output VisionGraph, got {} input(s) and {} output(s)",
                graph.inputs().len(),
                graph.outputs().len()
            ),
            None,
        ));
    }
    if let Some(m) = manifest {
        m.validate()?;
        if m.inputs.len() != 1 || m.outputs.len() != 1 {
            return Err(ImgError::malformed(
                format!(
                    "{label} manifest '{}' must declare 1 input and 1 output, got {} and {}",
                    m.name,
                    m.inputs.len(),
                    m.outputs.len()
                ),
                None,
            ));
        }
        if m.color_encoding != target_encoding {
            return Err(ImgError::malformed(
                format!(
                    "{label} manifest '{}' expects color encoding {:?}, but preprocess targets {:?}",
                    m.name, m.color_encoding, target_encoding
                ),
                None,
            ));
        }
    }
    Ok(())
}

fn first_output<'a>(outputs: &'a [AiTensor], label: &str) -> ImgResult<&'a AiTensor> {
    outputs
        .first()
        .ok_or_else(|| ImgError::malformed(format!("{label} backend returned zero outputs"), None))
}

fn extract_single_embedding(
    out: &AiTensor,
    expected_dim: usize,
    label: &str,
) -> ImgResult<Vec<f32>> {
    let ok = match out.dims() {
        &[1, d] | &[d] => d == expected_dim,
        _ => false,
    };
    if !ok {
        return Err(ImgError::malformed(
            format!(
                "{label} expected output [1, {expected_dim}] or [{expected_dim}], got {:?}",
                out.dims()
            ),
            None,
        ));
    }
    l2_normalize(out.as_slice())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    let d = f64::from(x);
    let s = if d >= 0.0 {
        1.0 / (1.0 + (-d).exp())
    } else {
        let e = d.exp();
        e / (1.0 + e)
    };
    canon_zero_f32(s.clamp(0.0, 1.0) as f32)
}
