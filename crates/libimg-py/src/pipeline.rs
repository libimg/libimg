//! Immutable fluent Python [`PyPipeline`] builder over [`libimg::Pipeline`].

use std::sync::Arc;

use ::libimg::{BorderMode, DecodedImage, ImgContext, ImgResult, Pipeline, ResourceBudget};
use pyo3::prelude::*;

use crate::convert::{border_mode_str, extract_metadata_bytes, img_err_to_py, parse_border_mode};
use crate::{PyImage, PyResourceBudget};

/// Deferred Layer-1 [`libimg::Pipeline`] stage, replayed without holding the GIL.
#[derive(Debug, Clone)]
enum PipelineStep {
    Exposure(f32),
    Gamma(f32),
    Invert,
    WhiteBalance([f32; 3]),
    Levels {
        in_min: f32,
        in_max: f32,
        gamma: f32,
        out_min: f32,
        out_max: f32,
    },
    Threshold(f32),
    SrgbToLinear,
    LinearToSrgb,
    Premul,
    Unpremul,
    Clamp {
        min: f32,
        max: f32,
    },
    ColorMatrix([[f32; 3]; 3]),
    BoxBlur(u32),
    GaussianBlur(f32),
    Sobel,
    Convolve3x3([[f32; 3]; 3]),
    Crop {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    Resize {
        width: u32,
        height: u32,
    },
    ResizeBicubic {
        width: u32,
        height: u32,
    },
    ResizeLanczos3 {
        width: u32,
        height: u32,
    },
    Flip {
        horizontal: bool,
        vertical: bool,
    },
    Rotate90(u32),
    AutoOrient,
    ConvertToSrgb,
    ConvertIcc(Arc<[u8]>),
}

impl PipelineStep {
    fn apply<'a>(&self, pipeline: Pipeline<'a>) -> Pipeline<'a> {
        match *self {
            Self::Exposure(ev) => pipeline.exposure(ev),
            Self::Gamma(gamma) => pipeline.gamma(gamma),
            Self::Invert => pipeline.invert(),
            Self::WhiteBalance(scales) => pipeline.white_balance(scales),
            Self::Levels {
                in_min,
                in_max,
                gamma,
                out_min,
                out_max,
            } => pipeline.levels(in_min, in_max, gamma, out_min, out_max),
            Self::Threshold(threshold) => pipeline.threshold(threshold),
            Self::SrgbToLinear => pipeline.srgb_to_linear(),
            Self::LinearToSrgb => pipeline.linear_to_srgb(),
            Self::Premul => pipeline.premul(),
            Self::Unpremul => pipeline.unpremul(),
            Self::Clamp { min, max } => pipeline.clamp(min, max),
            Self::ColorMatrix(matrix) => pipeline.color_matrix(matrix),
            Self::BoxBlur(radius) => pipeline.box_blur(radius),
            Self::GaussianBlur(sigma) => pipeline.gaussian_blur(sigma),
            Self::Sobel => pipeline.sobel(),
            Self::Convolve3x3(kernel) => pipeline.convolve3x3(kernel),
            Self::Crop {
                x,
                y,
                width,
                height,
            } => pipeline.crop(x, y, width, height),
            Self::Resize { width, height } => pipeline.resize(width, height),
            Self::ResizeBicubic { width, height } => pipeline.resize_bicubic(width, height),
            Self::ResizeLanczos3 { width, height } => pipeline.resize_lanczos3(width, height),
            Self::Flip {
                horizontal,
                vertical,
            } => pipeline.flip(horizontal, vertical),
            Self::Rotate90(quarter_turns) => pipeline.rotate90(quarter_turns),
            Self::AutoOrient => pipeline.auto_orient(),
            Self::ConvertToSrgb => pipeline.convert_to_srgb(),
            Self::ConvertIcc(ref icc) => pipeline.convert_icc(icc.as_ref()),
        }
    }
}

fn execute_pipeline(
    image: &DecodedImage,
    steps: &[PipelineStep],
    border: BorderMode,
    budget: ResourceBudget,
) -> ImgResult<DecodedImage> {
    let ctx = ImgContext::new(budget)?;
    let mut pipeline = ctx.pipeline(image);
    for step in steps {
        pipeline = step.apply(pipeline);
    }
    pipeline.border(border).run()
}

/// Immutable, fluent image-processing pipeline over an [`Image`](PyImage).
///
/// Each builder method returns a new `Pipeline` without mutating the receiver,
/// so pipelines can be safely branched and executed concurrently across threads.
/// Consecutive pointwise operations fuse into a single `OpChain` pass, spatial
/// operations execute in declaration order in RGBA `f32`, and `run()` releases
/// the GIL while validating and executing under the configured `ResourceBudget`.
#[pyclass(name = "Pipeline", module = "libimg", frozen)]
#[derive(Debug, Clone)]
pub struct PyPipeline {
    image: Arc<DecodedImage>,
    steps: Vec<PipelineStep>,
    border: BorderMode,
    budget: ResourceBudget,
}

impl PyPipeline {
    pub(crate) fn from_parts(image: Arc<DecodedImage>, budget: ResourceBudget) -> Self {
        Self {
            image,
            steps: Vec::new(),
            border: BorderMode::default(),
            budget,
        }
    }

    fn with_step(&self, step: PipelineStep) -> Self {
        let mut steps = Vec::with_capacity(self.steps.len() + 1);
        steps.extend_from_slice(&self.steps);
        steps.push(step);
        Self {
            image: Arc::clone(&self.image),
            steps,
            border: self.border,
            budget: self.budget.clone(),
        }
    }
}

#[pymethods]
impl PyPipeline {
    /// Create a new `Pipeline` over `image` with an optional `ResourceBudget`.
    #[new]
    #[pyo3(signature = (image, budget=None))]
    fn new(image: &PyImage, budget: Option<&PyResourceBudget>) -> Self {
        let budget = budget.map_or_else(ResourceBudget::default, |b| b.inner.clone());
        Self::from_parts(Arc::clone(&image.inner), budget)
    }

    /// Adjust photographic RGB exposure by `ev` stops (`2 ** ev`), preserving alpha.
    fn exposure(&self, ev: f32) -> Self {
        self.with_step(PipelineStep::Exposure(ev))
    }

    /// Apply uniform power-law `gamma` (`max(x, 0) ** gamma`) to RGB channels.
    fn gamma(&self, gamma: f32) -> Self {
        self.with_step(PipelineStep::Gamma(gamma))
    }

    /// Invert RGB channels (`1.0 - c`), preserving alpha.
    fn invert(&self) -> Self {
        self.with_step(PipelineStep::Invert)
    }

    /// Multiply RGB channels by `[r, g, b]` white-balance gains, preserving alpha.
    fn white_balance(&self, scales: [f32; 3]) -> Self {
        self.with_step(PipelineStep::WhiteBalance(scales))
    }

    /// Remap RGB `[in_min, in_max]` through `gamma` to `[out_min, out_max]`.
    ///
    /// Alpha is identity-mapped and clamped over `[0.0, 1.0]`.
    fn levels(&self, in_min: f32, in_max: f32, gamma: f32, out_min: f32, out_max: f32) -> Self {
        self.with_step(PipelineStep::Levels {
            in_min,
            in_max,
            gamma,
            out_min,
            out_max,
        })
    }

    /// Apply a uniform binary RGB step threshold, preserving alpha.
    fn threshold(&self, threshold: f32) -> Self {
        self.with_step(PipelineStep::Threshold(threshold))
    }

    /// Convert RGB from IEC 61966-2-1 sRGB to linear light.
    fn srgb_to_linear(&self) -> Self {
        self.with_step(PipelineStep::SrgbToLinear)
    }

    /// Convert RGB from linear light to IEC 61966-2-1 sRGB.
    fn linear_to_srgb(&self) -> Self {
        self.with_step(PipelineStep::LinearToSrgb)
    }

    /// Premultiply RGB channels by alpha.
    fn premul(&self) -> Self {
        self.with_step(PipelineStep::Premul)
    }

    /// Unpremultiply RGB channels by alpha (zero-safe).
    fn unpremul(&self) -> Self {
        self.with_step(PipelineStep::Unpremul)
    }

    /// Clamp all four RGBA channels to `[min, max]`.
    fn clamp(&self, min: f32, max: f32) -> Self {
        self.with_step(PipelineStep::Clamp { min, max })
    }

    /// Apply a row-major 3x3 RGB color matrix, preserving alpha.
    fn color_matrix(&self, matrix: [[f32; 3]; 3]) -> Self {
        self.with_step(PipelineStep::ColorMatrix(matrix))
    }

    /// Append a separable box blur with window `2 * radius + 1` (`radius <= 512`).
    fn box_blur(&self, radius: u32) -> Self {
        self.with_step(PipelineStep::BoxBlur(radius))
    }

    /// Append a separable Gaussian blur with standard deviation `sigma` (`0.0..=256.0`).
    fn gaussian_blur(&self, sigma: f32) -> Self {
        self.with_step(PipelineStep::GaussianBlur(sigma))
    }

    /// Append a Sobel edge-magnitude filter.
    fn sobel(&self) -> Self {
        self.with_step(PipelineStep::Sobel)
    }

    /// Append a row-major 3x3 spatial convolution.
    fn convolve3x3(&self, kernel: [[f32; 3]; 3]) -> Self {
        self.with_step(PipelineStep::Convolve3x3(kernel))
    }

    /// Crop to the rectangle `(x, y, width, height)`.
    fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.with_step(PipelineStep::Crop {
            x,
            y,
            width,
            height,
        })
    }

    /// Resize to `(width, height)` using bilinear resampling.
    fn resize(&self, width: u32, height: u32) -> Self {
        self.with_step(PipelineStep::Resize { width, height })
    }

    /// Resize to `(width, height)` using Catmull-Rom bicubic resampling.
    fn resize_bicubic(&self, width: u32, height: u32) -> Self {
        self.with_step(PipelineStep::ResizeBicubic { width, height })
    }

    /// Resize to `(width, height)` using Lanczos-3 resampling.
    fn resize_lanczos3(&self, width: u32, height: u32) -> Self {
        self.with_step(PipelineStep::ResizeLanczos3 { width, height })
    }

    /// Flip horizontally and/or vertically.
    fn flip(&self, horizontal: bool, vertical: bool) -> Self {
        self.with_step(PipelineStep::Flip {
            horizontal,
            vertical,
        })
    }

    /// Rotate clockwise by `quarter_turns * 90` degrees.
    fn rotate90(&self, quarter_turns: u32) -> Self {
        self.with_step(PipelineStep::Rotate90(quarter_turns))
    }

    /// Apply the source image's EXIF display orientation (`1..=8`) and reset it to `1`.
    fn auto_orient(&self) -> Self {
        self.with_step(PipelineStep::AutoOrient)
    }

    /// Convert the image into standard sRGB using its embedded ICC profile or CICP/color tags.
    fn convert_to_srgb(&self) -> Self {
        self.with_step(PipelineStep::ConvertToSrgb)
    }

    /// Convert the image into the destination ICC profile `icc` (bytes-like).
    ///
    /// Checks `icc`'s length against the pipeline's `ResourceBudget`
    /// (`max_metadata_bytes`, `max_live_bytes`, `max_total_bytes`, `max_bytes_read`)
    /// before copying into owned storage; `run(budget=...)` re-validates under
    /// the execution budget.
    fn convert_icc(&self, icc: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bytes = extract_metadata_bytes(icc, &self.budget)?;
        Ok(self.with_step(PipelineStep::ConvertIcc(bytes)))
    }

    /// Set the border mode (`'clamp'`, `'zero'`, or `'reflect'`) for all
    /// border-aware spatial stages in this pipeline regardless of call order.
    fn border(&self, mode: &str) -> PyResult<Self> {
        let border = parse_border_mode(mode)?;
        Ok(Self {
            image: Arc::clone(&self.image),
            steps: self.steps.clone(),
            border,
            budget: self.budget.clone(),
        })
    }

    /// Validate and execute the pipeline, returning a new `Image`.
    ///
    /// Releases the GIL during execution. If `budget` is provided, it overrides
    /// the budget attached when the pipeline was created.
    #[pyo3(signature = (budget=None))]
    fn run(&self, py: Python<'_>, budget: Option<&PyResourceBudget>) -> PyResult<PyImage> {
        let image = Arc::clone(&self.image);
        let steps = self.steps.clone();
        let border = self.border;
        let budget = budget.map_or_else(|| self.budget.clone(), |b| b.inner.clone());
        let decoded = py
            .detach(move || execute_pipeline(&image, &steps, border, budget))
            .map_err(img_err_to_py)?;
        Ok(PyImage::from_decoded(decoded))
    }

    fn __len__(&self) -> usize {
        self.steps.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Pipeline(image={}x{}, steps={}, border='{}')",
            self.image.width(),
            self.image.height(),
            self.steps.len(),
            border_mode_str(self.border),
        )
    }
}
