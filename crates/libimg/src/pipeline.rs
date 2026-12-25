//! Unified fluent [`Pipeline`] builder composing fused pointwise [`OpChain`] passes and
//! [`SpatialOp`] stages under a [`ResourceBudget`].

use std::fmt;
use std::sync::Arc;

use libimg_codec::{DecodedImage, parse_exif_orientation, set_exif_orientation};
use libimg_core::{AlphaMode, ImageSpec, ImgError, ImgResult, Orientation, ResourceBudget};
use libimg_hal::{CpuBackend, ExecutionStats, SequentialExecutor, TileExecutor};
use libimg_ir::{
    AlphaPrecision, CompiledOpChain, ImageViewF32, ImageViewF32Mut, Mask, Op, OpChain, SpanCtx,
};
#[cfg(feature = "wgpu")]
use libimg_ops::gaussian_kernel_1d;
use libimg_ops::{
    BorderMode, ColorOp, ColorProfile, ColorTransform, SpatialOp,
    estimate_color_transform_scratch_bytes,
};
#[cfg(feature = "wgpu")]
use libimg_wgpu::{GpuStage, GpuTransferStats, WgpuBackend, lower_compiled_opchain};

use crate::context::{ImgContext, is_mask_all_full, merge_execution_stats};

/// Extension trait adding fluent [`.pipeline()`](Self::pipeline) entrypoints to [`DecodedImage`].
pub trait ImagePipelineExt {
    /// Start a fluent [`Pipeline`] over `self` using a default [`ImgContext`]
    /// ([`ResourceBudget::default()`]).
    #[must_use]
    fn pipeline(&self) -> Pipeline<'_>;

    /// Start a fluent [`Pipeline`] over `self` bound to `ctx`'s [`ResourceBudget`] and
    /// [`CpuBackend`].
    #[must_use]
    fn pipeline_with<'a>(&'a self, ctx: &'a ImgContext) -> Pipeline<'a>;
}

impl ImagePipelineExt for DecodedImage {
    #[inline]
    fn pipeline(&self) -> Pipeline<'_> {
        Pipeline::new(self)
    }

    #[inline]
    fn pipeline_with<'a>(&'a self, ctx: &'a ImgContext) -> Pipeline<'a> {
        Pipeline::with_context(ctx, self)
    }
}

/// Execution telemetry returned by [`Pipeline::run_with_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineStats {
    /// Number of fused pointwise [`OpChain`] passes executed (`0` when skipped on an empty mask
    /// or empty pipeline).
    pub pointwise_passes: usize,
    /// Number of [`SpatialOp`] stages executed (`0` when skipped on an empty mask or empty
    /// pipeline).
    pub spatial_passes: usize,
    /// Total raw pointwise [`Op`]s submitted in the pipeline before algebraic fusion.
    pub raw_pointwise_ops: usize,
    /// Total compiled pointwise micro-stages remaining after algebraic fusion.
    pub fused_pointwise_stages: usize,
    /// Aggregated CPU 4-path sparse tile stats across executed CPU pointwise passes and any final
    /// masked blend (zeroed when executed on `wgpu`).
    pub cpu: ExecutionStats,
    /// GPU buffer and host-device transfer telemetry when executed via [`Pipeline::wgpu`].
    #[cfg(feature = "wgpu")]
    pub gpu: Option<GpuTransferStats>,
}

#[derive(Debug, Clone)]
enum PipelineStage {
    Pointwise(OpChain),
    Spatial { op: SpatialOp, inherit_border: bool },
    AutoOrient,
    Color(ColorOp),
    OversizedIcc(u64),
}

enum CompiledPipelineStage {
    Pointwise(CompiledOpChain),
    Spatial(SpatialOp),
    Color {
        src: ColorProfile,
        dst: ColorProfile,
        alpha_mode: AlphaMode,
        scratch_bytes: u64,
    },
}

struct CompiledPlan {
    stages: Vec<CompiledPipelineStage>,
    out_spec: ImageSpec,
    has_spatial: bool,
    has_color: bool,
    raw_pointwise_ops: usize,
    fused_pointwise_stages: usize,
}

/// Internal dyn-compatible wrapper over [`TileExecutor`] (whose generic `for_each_mut_band<T>`
/// prevents direct `dyn TileExecutor` coercion), keeping [`Pipeline`] parameterized only by `'a`.
trait PipelineExecutor: Send + Sync {
    fn max_workers(&self) -> usize;

    fn execute_opchain(
        &self,
        backend: CpuBackend,
        view: &mut ImageViewF32Mut<'_>,
        mask: &Mask,
        compiled: &CompiledOpChain,
    ) -> ImgResult<ExecutionStats>;

    fn execute_spatial(
        &self,
        backend: CpuBackend,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)>;

    fn execute_spatial_owned(
        &self,
        backend: CpuBackend,
        src_width: u32,
        src_height: u32,
        src: Vec<[f32; 4]>,
        op: &SpatialOp,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)>;

    fn blend_masked(
        &self,
        backend: CpuBackend,
        base: &mut ImageViewF32Mut<'_>,
        processed: &ImageViewF32<'_>,
        mask: &Mask,
    ) -> ImgResult<ExecutionStats>;
}

impl<E: TileExecutor> PipelineExecutor for E {
    #[inline]
    fn max_workers(&self) -> usize {
        TileExecutor::max_workers(self)
    }

    fn execute_opchain(
        &self,
        backend: CpuBackend,
        view: &mut ImageViewF32Mut<'_>,
        mask: &Mask,
        compiled: &CompiledOpChain,
    ) -> ImgResult<ExecutionStats> {
        backend.execute_opchain_f32(view, mask, compiled, self)
    }

    fn execute_spatial(
        &self,
        backend: CpuBackend,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        backend.execute_spatial_op_f32_with(src, op, self)
    }

    fn execute_spatial_owned(
        &self,
        backend: CpuBackend,
        src_width: u32,
        src_height: u32,
        src: Vec<[f32; 4]>,
        op: &SpatialOp,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        backend.execute_spatial_op_f32_owned(src_width, src_height, src, op, self)
    }

    fn blend_masked(
        &self,
        backend: CpuBackend,
        base: &mut ImageViewF32Mut<'_>,
        processed: &ImageViewF32<'_>,
        mask: &Mask,
    ) -> ImgResult<ExecutionStats> {
        let width = processed.width as usize;
        let src = processed.pixels;
        backend.execute_span_fn_f32(
            base,
            mask,
            &|ctx: SpanCtx, dst: &mut [[f32; 4]]| {
                let start = (ctx.y as usize) * width + (ctx.x_start as usize);
                dst.copy_from_slice(&src[start..start + dst.len()]);
            },
            self,
        )
    }
}

#[derive(Clone, Copy)]
enum PipelineBackend<'a> {
    Cpu(Option<&'a dyn PipelineExecutor>),
    #[cfg(feature = "wgpu")]
    Wgpu(&'a WgpuBackend),
}

/// Fluent, non-destructive image processing pipeline over a [`DecodedImage`].
///
/// Consecutive pointwise [`Op`] stages are automatically grouped and algebraically compiled into
/// a single fused [`OpChain`] pass. [`SpatialOp`] stages run in declaration order, keeping
/// intermediate pixels in normalized RGBA `f32` (no intermediate `u8`/`u16` re-quantization) and
/// preserving the source image's [`PixelFormat`](libimg_core::PixelFormat) on output.
///
/// All validation—mask dimensions, mask-vs-geometry compatibility, operator parameters,
/// [`ResourceBudget`] peak live-byte bounds, and (when enabled) `wgpu` stage lowering—runs before
/// any pixel working buffer is allocated.
///
/// # Mask semantics
///
/// When [`.mask(m)`](Self::mask) is supplied, `m.dims()` must match the source image dimensions,
/// and any spatial stage that changes dimensions (`Crop` smaller than the image, odd-turn
/// `Rotate90` when `width != height`, or `BilinearResize`/`BicubicResize`/`Lanczos3Resize` to
/// different dimensions) is rejected
/// with [`ImgError::MalformedContainer`].
///
/// - **Pointwise-only pipelines** execute directly through the 4-path sparse tile kernel,
///   skipping `Empty` mask tiles.
/// - **Pipelines containing spatial stages** evaluate the full chain in `f32` and blend the final
///   result over the original pixels via `lerp(base, processed, mask)` (matching the `wgpu`
///   backend's `MaskedLerp` stage without double-masking partial-alpha pixels).
///
/// # Example
///
/// ```
/// use libimg::{
///     BorderMode, DecodeCapabilities, DecodedImage, ImagePipelineExt, ImageSpec, PixelFormat,
/// };
///
/// let spec = ImageSpec::new(8, 8, PixelFormat::RGBA8)?;
/// let img = DecodedImage::new(spec, DecodeCapabilities::default(), vec![128u8; 8 * 8 * 4])?;
///
/// let (out, stats) = img
///     .pipeline()
///     .srgb_to_linear()
///     .exposure(0.5)
///     .white_balance([1.05, 1.0, 0.95])
///     .linear_to_srgb()
///     .gaussian_blur(1.0)
///     .border(BorderMode::Reflect)
///     .clamp(0.0, 1.0)
///     .run_with_stats()?;
///
/// assert_eq!(out.dimensions(), (8, 8));
/// assert_eq!(stats.pointwise_passes, 2);
/// assert_eq!(stats.spatial_passes, 1);
/// # Ok::<(), libimg::ImgError>(())
/// ```
#[derive(Clone)]
pub struct Pipeline<'a> {
    ctx: Option<&'a ImgContext>,
    image: &'a DecodedImage,
    stages: Vec<PipelineStage>,
    border: BorderMode,
    mask: Option<&'a Mask>,
    backend: PipelineBackend<'a>,
}

impl fmt::Debug for Pipeline<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let backend_label = match self.backend {
            PipelineBackend::Cpu(None) => "cpu(sequential)",
            PipelineBackend::Cpu(Some(_)) => "cpu(custom_executor)",
            #[cfg(feature = "wgpu")]
            PipelineBackend::Wgpu(_) => "wgpu",
        };
        f.debug_struct("Pipeline")
            .field("has_context", &self.ctx.is_some())
            .field("image_dims", &self.image.dimensions())
            .field("stages", &self.stages)
            .field("border", &self.border)
            .field("mask_dims", &self.mask.map(Mask::dims))
            .field("backend", &backend_label)
            .finish()
    }
}

impl<'a> Pipeline<'a> {
    /// Create a [`Pipeline`] over `image` that runs under a default [`ImgContext`]
    /// ([`ResourceBudget::default()`]).
    #[must_use]
    #[inline]
    pub fn new(image: &'a DecodedImage) -> Self {
        Self {
            ctx: None,
            image,
            stages: Vec::new(),
            border: BorderMode::default(),
            mask: None,
            backend: PipelineBackend::Cpu(None),
        }
    }

    /// Create a [`Pipeline`] over `image` bound to `ctx`.
    #[must_use]
    #[inline]
    pub fn with_context(ctx: &'a ImgContext, image: &'a DecodedImage) -> Self {
        Self {
            ctx: Some(ctx),
            ..Self::new(image)
        }
    }

    // ---- Pointwise Op stages ----

    /// Append any typed pointwise [`Op`], fusing it into the preceding [`OpChain`] pass when the
    /// previous stage is also pointwise.
    #[must_use]
    pub fn op(mut self, op: Op) -> Self {
        if let Some(PipelineStage::Pointwise(chain)) = self.stages.last_mut() {
            chain.ops.push(op);
        } else {
            self.stages
                .push(PipelineStage::Pointwise(OpChain::new().push(op)));
        }
        self
    }

    /// Adjust photographic RGB exposure by `ev` stops (`2.0_f32.powf(ev)`), preserving alpha.
    #[must_use]
    pub fn exposure(self, ev: f32) -> Self {
        self.op(Op::Exposure { ev })
    }

    /// Apply a uniform power-law `gamma` (`max(x, 0)^gamma`) to RGB channels, preserving alpha.
    ///
    /// For independent per-channel RGBA exponents, call `.op(Op::Gamma { gamma: [r, g, b, a] })`.
    #[must_use]
    pub fn gamma(self, gamma: f32) -> Self {
        self.op(Op::Gamma {
            gamma: [gamma, gamma, gamma, 1.0],
        })
    }

    /// Invert RGB channels (`1.0 - c`), preserving alpha.
    #[must_use]
    pub fn invert(self) -> Self {
        self.op(Op::Invert)
    }

    /// Multiply RGB channels by `[r, g, b]` white-balance gains, preserving alpha.
    #[must_use]
    pub fn white_balance(self, scales: [f32; 3]) -> Self {
        self.op(Op::WhiteBalance { scales })
    }

    /// Remap RGB input range `[in_min, in_max]` through `gamma` to `[out_min, out_max]`, keeping
    /// alpha mapped identically over `[0.0, 1.0]`.
    ///
    /// For independent per-channel RGBA levels, call `.op(Op::Levels { .. })`.
    #[must_use]
    pub fn levels(self, in_min: f32, in_max: f32, gamma: f32, out_min: f32, out_max: f32) -> Self {
        self.op(Op::Levels {
            in_min: [in_min, in_min, in_min, 0.0],
            in_max: [in_max, in_max, in_max, 1.0],
            gamma: [gamma, gamma, gamma, 1.0],
            out_min: [out_min, out_min, out_min, 0.0],
            out_max: [out_max, out_max, out_max, 1.0],
        })
    }

    /// Apply a uniform binary RGB step threshold (`0.0` below, `1.0` at or above `threshold`),
    /// preserving alpha (via [`Op::threshold_scalar`]).
    #[must_use]
    pub fn threshold(self, threshold: f32) -> Self {
        self.op(Op::threshold_scalar(threshold))
    }

    /// Convert RGB from IEC 61966-2-1 sRGB to linear light.
    #[must_use]
    pub fn srgb_to_linear(self) -> Self {
        self.op(Op::SrgbToLinear)
    }

    /// Convert RGB from linear light to IEC 61966-2-1 sRGB.
    #[must_use]
    pub fn linear_to_srgb(self) -> Self {
        self.op(Op::LinearToSrgb)
    }

    /// Premultiply RGB channels by alpha.
    #[must_use]
    pub fn premul(self) -> Self {
        self.op(Op::Premul)
    }

    /// Unpremultiply RGB channels by alpha (zero-safe).
    #[must_use]
    pub fn unpremul(self) -> Self {
        self.op(Op::Unpremul)
    }

    /// Clamp all four RGBA channels to `[min, max]`.
    ///
    /// For independent per-channel bounds, call `.op(Op::Clamp { min, max })`.
    #[must_use]
    pub fn clamp(self, min: f32, max: f32) -> Self {
        self.op(Op::Clamp {
            min: [min; 4],
            max: [max; 4],
        })
    }

    /// Apply a 3×3 RGB color matrix, preserving alpha.
    ///
    /// For a 4×4 RGBA transform, call `.op(Op::ColorMatrix4x4 { matrix })`.
    #[must_use]
    pub fn color_matrix(self, matrix: [[f32; 3]; 3]) -> Self {
        self.op(Op::ColorMatrix3x3 { matrix })
    }

    // ---- Spatial stages ----

    /// Append a pre-built [`SpatialOp`], retaining its own explicit [`BorderMode`] (unaffected by
    /// [`Self::border`]).
    #[must_use]
    pub fn spatial(mut self, op: SpatialOp) -> Self {
        self.stages.push(PipelineStage::Spatial {
            op,
            inherit_border: false,
        });
        self
    }

    fn push_spatial_inherited(mut self, op: SpatialOp) -> Self {
        self.stages.push(PipelineStage::Spatial {
            op,
            inherit_border: true,
        });
        self
    }

    /// Append a separable box blur with window `2 * radius + 1` (`radius <= 512`), using the
    /// pipeline's [`Self::border`] mode.
    #[must_use]
    pub fn box_blur(self, radius: u32) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::BoxBlur { radius, border })
    }

    /// Append a separable Gaussian blur with standard deviation `sigma` (`0.0..=256.0`), using
    /// the pipeline's [`Self::border`] mode.
    #[must_use]
    pub fn gaussian_blur(self, sigma: f32) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::SeparableGaussian { sigma, border })
    }

    /// Append a Sobel edge-magnitude filter, using the pipeline's [`Self::border`] mode.
    #[must_use]
    pub fn sobel(self) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::Sobel { border })
    }

    /// Append a 3×3 convolution with `kernel`, using the pipeline's [`Self::border`] mode.
    #[must_use]
    pub fn convolve3x3(self, kernel: [[f32; 3]; 3]) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::Convolve3x3 { kernel, border })
    }

    /// Crop to the rectangle `(x, y, width, height)`.
    #[must_use]
    pub fn crop(self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.spatial(SpatialOp::Crop {
            x,
            y,
            width,
            height,
        })
    }

    /// Resize to `(width, height)` using bilinear resampling and the pipeline's [`Self::border`]
    /// mode.
    #[must_use]
    pub fn resize(self, width: u32, height: u32) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::BilinearResize {
            dst_width: width,
            dst_height: height,
            border,
        })
    }

    /// Resize to `(width, height)` using separable bicubic (Catmull-Rom) resampling and the
    /// pipeline's [`Self::border`] mode.
    #[must_use]
    pub fn resize_bicubic(self, width: u32, height: u32) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::BicubicResize {
            dst_width: width,
            dst_height: height,
            border,
        })
    }

    /// Resize to `(width, height)` using separable Lanczos-3 resampling and the pipeline's
    /// [`Self::border`] mode.
    #[must_use]
    pub fn resize_lanczos3(self, width: u32, height: u32) -> Self {
        let border = self.border;
        self.push_spatial_inherited(SpatialOp::Lanczos3Resize {
            dst_width: width,
            dst_height: height,
            border,
        })
    }

    /// Flip horizontally and/or vertically.
    #[must_use]
    pub fn flip(self, horizontal: bool, vertical: bool) -> Self {
        self.spatial(SpatialOp::Flip {
            horizontal,
            vertical,
        })
    }

    /// Rotate clockwise by `quarter_turns * 90°`.
    #[must_use]
    pub fn rotate90(self, quarter_turns: u32) -> Self {
        self.spatial(SpatialOp::Rotate90 { quarter_turns })
    }

    /// Apply the image's EXIF [`Orientation`] (`1..=8`) so pixels are stored upright, normalize
    /// `spec.orientation` to `Some(Orientation::Normal)`, and update IFD0 tag `0x0112` inside
    /// `spec.exif` when present.
    ///
    /// Non-identity orientations execute as lossless D4 `Rotate90`/`Flip` spatial stages and drop
    /// any attached [`GainMap`](libimg_codec::GainMap) (matching all other spatial transforms).
    /// Calling `auto_orient()` multiple times is idempotent.
    #[must_use]
    pub fn auto_orient(mut self) -> Self {
        self.stages.push(PipelineStage::AutoOrient);
        self
    }

    // ---- ICC color management ----

    /// Convert pixels from the current image's ICC/CICP color profile to canonical sRGB,
    /// preserving alpha and updating `spec.color`.
    #[must_use]
    pub fn convert_to_srgb(self) -> Self {
        self.color_op(ColorOp::ConvertToSrgb)
    }

    /// Convert pixels from the current image's ICC/CICP color profile to the supplied raw ICC
    /// v2/v4 profile bytes, validated against [`ResourceBudget::check_metadata_bytes`] and
    /// [`ResourceBudget::check_alloc_bytes`] before compiling LUT tables.
    ///
    /// Preserves alpha and updates `spec.color` (including embedding `icc` on completion).
    /// Slices exceeding the pipeline budget's `max_metadata_bytes` or allocation cap are rejected
    /// during [`Self::run`] without copying the slice.
    #[must_use]
    pub fn convert_icc(mut self, icc: &[u8]) -> Self {
        let len = icc.len() as u64;
        let max_copy = self.ctx.map_or_else(
            || {
                let b = ResourceBudget::default();
                b.max_metadata_bytes
                    .min(b.max_live_bytes)
                    .min(b.max_total_bytes)
            },
            |c| {
                let b = c.budget();
                b.max_metadata_bytes
                    .min(b.max_live_bytes)
                    .min(b.max_total_bytes)
            },
        );
        if len > max_copy {
            self.stages.push(PipelineStage::OversizedIcc(len));
            return self;
        }
        self.color_op(ColorOp::ConvertIcc(Arc::from(icc)))
    }

    /// Append a typed ICC [`ColorOp`] stage.
    #[must_use]
    pub fn color_op(mut self, op: ColorOp) -> Self {
        self.stages.push(PipelineStage::Color(op));
        self
    }

    // ---- Execution configuration ----

    /// Set the [`BorderMode`] applied to all border-aware spatial stages added through the
    /// convenience builders (regardless of call order; defaults to [`BorderMode::Clamp`]).
    ///
    /// Stages added via [`Self::spatial`] keep their own explicit [`BorderMode`].
    #[must_use]
    #[inline]
    pub fn border(mut self, mode: BorderMode) -> Self {
        self.border = mode;
        self
    }

    /// Restrict the pipeline output using a sparse `64×64` [`Mask`].
    ///
    /// `mask.dims()` must match the source image dimensions, and combining a mask with any
    /// dimension-changing spatial stage fails with [`ImgError::MalformedContainer`].
    #[must_use]
    #[inline]
    pub fn mask(mut self, mask: &'a Mask) -> Self {
        self.mask = Some(mask);
        self
    }

    /// Select the CPU backend with a custom [`TileExecutor`] (e.g. [`SequentialExecutor`] or
    /// `RayonExecutor` under `feature = "parallel"`), replacing any previously selected backend.
    ///
    /// Note: [`TileExecutor`] carries generic band methods and is therefore not directly
    /// dyn-compatible; `Pipeline` type-erases `executor` internally so `Pipeline<'a>` remains
    /// non-generic across executor choices.
    #[must_use]
    #[inline]
    pub fn executor<E: TileExecutor>(mut self, executor: &'a E) -> Self {
        self.backend = PipelineBackend::Cpu(Some(executor));
        self
    }

    /// Select the `wgpu` compute backend, replacing any previously selected CPU executor.
    ///
    /// Executes the entire pipeline in GPU-resident ping-pong buffers with a single final
    /// readback. Supports pointwise ops accepted by [`lower_compiled_opchain`], separable
    /// [`Self::box_blur`] and [`Self::gaussian_blur`], and optional [`Self::mask`]; other ops
    /// return [`ImgError::UnsupportedFeature`].
    #[cfg(feature = "wgpu")]
    #[must_use]
    #[inline]
    pub fn wgpu(mut self, backend: &'a WgpuBackend) -> Self {
        self.backend = PipelineBackend::Wgpu(backend);
        self
    }

    // ---- Execution ----

    /// Validate and execute the pipeline, returning the resulting [`DecodedImage`].
    pub fn run(&self) -> ImgResult<DecodedImage> {
        self.run_with_stats().map(|(image, _)| image)
    }

    /// Validate and execute the pipeline, returning both the [`DecodedImage`] and
    /// [`PipelineStats`].
    pub fn run_with_stats(&self) -> ImgResult<(DecodedImage, PipelineStats)> {
        let owned_ctx;
        let ctx = match self.ctx {
            Some(ctx) => ctx,
            None => {
                owned_ctx = ImgContext::default_context()?;
                &owned_ctx
            }
        };
        let plan = self.compile_plan(ctx.budget())?;
        match self.backend {
            PipelineBackend::Cpu(custom) => {
                let seq = SequentialExecutor::new();
                let executor: &dyn PipelineExecutor = custom.unwrap_or(&seq);
                self.run_cpu(ctx, plan, executor)
            }
            #[cfg(feature = "wgpu")]
            PipelineBackend::Wgpu(gpu) => self.run_wgpu(ctx, plan, gpu),
        }
    }

    fn compile_plan(&self, budget: &ResourceBudget) -> ImgResult<CompiledPlan> {
        budget.validate()?;
        if let Some(mask) = self.mask
            && self.image.dimensions() != mask.dims()
        {
            return Err(ImgError::malformed(
                format!(
                    "image dims ({}x{}) do not match mask dims ({}x{})",
                    self.image.width(),
                    self.image.height(),
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        budget.check_spec(&self.image.spec)?;
        let expected_bytes = self.image.spec.buffer_bytes()?;
        if self.image.data.len() != expected_bytes {
            return Err(ImgError::malformed_bounds(
                "pipeline source pixel buffer byte length mismatch",
                None,
                expected_bytes as u64,
                self.image.data.len() as u64,
            ));
        }

        let mut cur_spec = self.image.spec.clone();
        let mut compiled_stages = Vec::with_capacity(self.stages.len());
        let mut has_spatial = false;
        let mut has_color = false;
        let mut raw_pointwise_ops = 0usize;
        let mut fused_pointwise_stages = 0usize;

        for stage in &self.stages {
            match stage {
                PipelineStage::Pointwise(chain) => {
                    let compiled = chain.compile_with_budget(budget)?;
                    raw_pointwise_ops += chain.len();
                    fused_pointwise_stages += compiled.stages().len();
                    compiled_stages.push(CompiledPipelineStage::Pointwise(compiled));
                }
                PipelineStage::Spatial { op, inherit_border } => {
                    let resolved = resolve_spatial_border(op, *inherit_border, self.border);
                    push_compiled_spatial(
                        resolved,
                        self.mask,
                        budget,
                        &mut cur_spec,
                        &mut compiled_stages,
                    )?;
                    has_spatial = true;
                }
                PipelineStage::AutoOrient => {
                    let exif_orient = cur_spec
                        .exif
                        .as_deref()
                        .and_then(|e| parse_exif_orientation(e, budget.max_ifd_entries));
                    let orient = cur_spec.orientation.or(exif_orient);
                    if let Some(o) = orient
                        && !o.is_identity()
                    {
                        for op in orientation_spatial_ops(o) {
                            push_compiled_spatial(
                                op,
                                self.mask,
                                budget,
                                &mut cur_spec,
                                &mut compiled_stages,
                            )?;
                        }
                        has_spatial = true;
                    }
                    cur_spec.orientation = Some(Orientation::Normal);
                    if let Some(ref exif) = cur_spec.exif
                        && (exif_orient.is_some_and(|eo| !eo.is_identity())
                            || orient.is_some_and(|o| !o.is_identity()))
                    {
                        cur_spec.exif =
                            Some(set_exif_orientation(exif, Orientation::Normal, budget)?);
                        budget.check_spec(&cur_spec)?;
                    }
                }
                PipelineStage::OversizedIcc(len) => {
                    budget.check_metadata_bytes(*len)?;
                    budget.check_alloc_bytes(*len)?;
                    return Err(ImgError::budget_exceeded(
                        libimg_core::BudgetKind::MetadataBytes,
                        budget.max_metadata_bytes,
                        *len,
                    ));
                }
                PipelineStage::Color(op) => {
                    let src = ColorProfile::from_color_info(&cur_spec.color, budget)?;
                    let dst = op.resolve_destination(budget)?;
                    let alpha_mode = if cur_spec.format.layout.has_alpha() {
                        cur_spec.color.alpha
                    } else {
                        AlphaMode::Opaque
                    };
                    let next_spec =
                        ColorTransform::plan_output_spec(&cur_spec, &src, &dst, budget)?;
                    budget.check_spec(&next_spec)?;
                    let scratch_bytes = estimate_color_transform_scratch_bytes(&src, &dst)?;
                    cur_spec = next_spec;
                    has_color = true;
                    compiled_stages.push(CompiledPipelineStage::Color {
                        src,
                        dst,
                        alpha_mode,
                        scratch_bytes,
                    });
                }
            }
        }

        Ok(CompiledPlan {
            stages: compiled_stages,
            out_spec: cur_spec,
            has_spatial,
            has_color,
            raw_pointwise_ops,
            fused_pointwise_stages,
        })
    }

    fn run_cpu(
        &self,
        ctx: &ImgContext,
        plan: CompiledPlan,
        executor: &dyn PipelineExecutor,
    ) -> ImgResult<(DecodedImage, PipelineStats)> {
        let mut stats = PipelineStats {
            raw_pointwise_ops: plan.raw_pointwise_ops,
            fused_pointwise_stages: plan.fused_pointwise_stages,
            ..PipelineStats::default()
        };
        if plan.stages.is_empty() {
            let mut out = self.image.clone();
            out.spec = plan.out_spec;
            return Ok((out, stats));
        }
        if let Some(mask) = self.mask
            && mask.is_empty()
        {
            let (cols, rows) = mask.grid_dims();
            stats.cpu.tiles_empty_skipped = (cols as usize) * (rows as usize);
            return Ok((self.image.clone(), stats));
        }

        let budget = ctx.budget();
        let backend = ctx.backend();
        let partial_mask = self.mask.filter(|m| !is_mask_all_full(m));
        let peak_live = self.cpu_peak_live_bytes(
            &plan,
            budget,
            backend,
            executor.max_workers(),
            partial_mask.is_some(),
        )?;
        budget.check_alloc_bytes(peak_live)?;

        let (src_w, src_h) = self.image.dimensions();

        // Fast path: single fused pointwise pass runs directly through the 4-path sparse kernel.
        if let [CompiledPipelineStage::Pointwise(compiled)] = plan.stages.as_slice() {
            let mut rgba = ctx.image_to_rgba_f32(self.image)?;
            stats.cpu = {
                let owned_full;
                let active_mask = match self.mask {
                    Some(mask) => mask,
                    None => {
                        owned_full = Mask::new_full((src_w, src_h), AlphaPrecision::U8, budget)?;
                        &owned_full
                    }
                };
                let mut view = ImageViewF32Mut::new(src_w, src_h, &mut rgba)?;
                executor.execute_opchain(backend, &mut view, active_mask, compiled)?
            };
            stats.pointwise_passes = 1;
            let mut out = ctx.image_from_rgba_f32(plan.out_spec, self.image.capabilities, &rgba)?;
            out.gain_map = self.image.gain_map.clone();
            return Ok((out, stats));
        }

        // Fast path: single masked spatial op keeps the decoded base buffer for the final blend
        // without re-converting `self.image` or exceeding `2 * f32_bytes + scratch`.
        if let [CompiledPipelineStage::Spatial(op)] = plan.stages.as_slice()
            && let Some(mask) = partial_mask
        {
            let mut base = ctx.image_to_rgba_f32(self.image)?;
            let (_, _, processed) = {
                let src_view = ImageViewF32::new(src_w, src_h, &base)?;
                executor.execute_spatial(backend, &src_view, op)?
            };
            stats.cpu = {
                let mut base_view = ImageViewF32Mut::new(src_w, src_h, &mut base)?;
                let proc_view = ImageViewF32::new(src_w, src_h, &processed)?;
                executor.blend_masked(backend, &mut base_view, &proc_view, mask)?
            };
            drop(processed);
            stats.spatial_passes = 1;
            let out = ctx.image_from_rgba_f32(plan.out_spec, self.image.capabilities, &base)?;
            return Ok((out, stats));
        }

        // Fold leading unmasked `Crop` stages so we never convert discarded pixels to `f32`
        // (and copy raw bytes directly when the entire pipeline is crops on an identity format).
        let mut stage_start = 0usize;
        let mut crop_x = 0u32;
        let mut crop_y = 0u32;
        let (mut cur_w, mut cur_h) = (src_w, src_h);
        if partial_mask.is_none() {
            while let Some(CompiledPipelineStage::Spatial(SpatialOp::Crop {
                x,
                y,
                width,
                height,
            })) = plan.stages.get(stage_start)
            {
                crop_x += *x;
                crop_y += *y;
                cur_w = *width;
                cur_h = *height;
                stage_start += 1;
            }
            if stage_start == plan.stages.len()
                && let Some(cropped) =
                    ctx.try_crop_image_bytes(self.image, &plan.out_spec, crop_x, crop_y)?
            {
                stats.spatial_passes = stage_start;
                return Ok((cropped, stats));
            }
        }
        stats.spatial_passes += stage_start;

        let mut cur = ctx.image_rect_to_rgba_f32(self.image, (crop_x, crop_y, cur_w, cur_h))?;
        let mut cached_full_mask: Option<Mask> = None;

        for stage in &plan.stages[stage_start..] {
            match stage {
                CompiledPipelineStage::Pointwise(compiled) => {
                    let needs_new = cached_full_mask
                        .as_ref()
                        .is_none_or(|m| m.dims() != (cur_w, cur_h));
                    if needs_new {
                        cached_full_mask =
                            Some(Mask::new_full((cur_w, cur_h), AlphaPrecision::U8, budget)?);
                    }
                    if let Some(ref full_mask) = cached_full_mask {
                        let mut view = ImageViewF32Mut::new(cur_w, cur_h, &mut cur)?;
                        let pass_stats =
                            executor.execute_opchain(backend, &mut view, full_mask, compiled)?;
                        merge_execution_stats(&mut stats.cpu, &pass_stats);
                    }
                    stats.pointwise_passes += 1;
                }
                CompiledPipelineStage::Spatial(op) => {
                    // Drop any cached full-mask tags before spatial scratch allocation if dims
                    // will change, keeping peak live memory tight.
                    let (nw, nh) = op.output_dims(cur_w, cur_h)?;
                    if (nw, nh) != (cur_w, cur_h) {
                        cached_full_mask = None;
                    }
                    let (out_w, out_h, mut next) =
                        executor.execute_spatial_owned(backend, cur_w, cur_h, cur, op)?;
                    // Release excess capacity retained by in-place `Crop` so later stages and
                    // final packing match `cpu_peak_live_bytes` resetting `cur_f32 = dst_f32`
                    // (`cur_f32 + dst_f32` is already budgeted for this stage).
                    if matches!(op, SpatialOp::Crop { .. }) && next.capacity() > next.len() {
                        next.shrink_to_fit();
                    }
                    cur = next;
                    cur_w = out_w;
                    cur_h = out_h;
                    stats.spatial_passes += 1;
                }
                CompiledPipelineStage::Color {
                    src,
                    dst,
                    alpha_mode,
                    ..
                } => {
                    let xform = ColorTransform::new(src, dst, budget)?;
                    xform.apply_rgba_f32_in_place(&mut cur, *alpha_mode)?;
                }
            }
        }
        drop(cached_full_mask);

        if let Some(mask) = partial_mask {
            let mut base = ctx.image_to_rgba_f32(self.image)?;
            let blend_stats = {
                let mut base_view = ImageViewF32Mut::new(cur_w, cur_h, &mut base)?;
                let proc_view = ImageViewF32::new(cur_w, cur_h, &cur)?;
                executor.blend_masked(backend, &mut base_view, &proc_view, mask)?
            };
            cur = base;
            merge_execution_stats(&mut stats.cpu, &blend_stats);
        }

        let mut out = ctx.image_from_rgba_f32(plan.out_spec, self.image.capabilities, &cur)?;
        if !plan.has_spatial {
            out.gain_map = self.image.gain_map.clone();
        }
        Ok((out, stats))
    }

    fn cpu_peak_live_bytes(
        &self,
        plan: &CompiledPlan,
        budget: &ResourceBudget,
        backend: CpuBackend,
        max_workers: usize,
        has_partial_mask: bool,
    ) -> ImgResult<u64> {
        let (mut cur_w, mut cur_h) = self.image.dimensions();
        let mut cur_f32 = rgba_f32_bytes(cur_w, cur_h)?;
        let mut peak = cur_f32;
        let mut cached_mask_bytes = 0u64;
        let uses_general_loop = plan.has_spatial
            || plan.has_color
            || !matches!(
                plan.stages.as_slice(),
                [CompiledPipelineStage::Pointwise(_)]
            );

        for stage in &plan.stages {
            match stage {
                CompiledPipelineStage::Pointwise(_) => {
                    let needs_full_mask = uses_general_loop || self.mask.is_none();
                    if needs_full_mask {
                        let (cols, rows) = Mask::validate_dims((cur_w, cur_h), budget)?;
                        cached_mask_bytes = full_mask_tag_bytes(cols, rows)?;
                        let live = cur_f32.checked_add(cached_mask_bytes).ok_or_else(|| {
                            ImgError::overflow("pipeline_pointwise_live_bytes", None, None)
                        })?;
                        peak = peak.max(live);
                    }
                }
                CompiledPipelineStage::Spatial(op) => {
                    let (nw, nh) = op.output_dims(cur_w, cur_h)?;
                    if (nw, nh) != (cur_w, cur_h) {
                        cached_mask_bytes = 0;
                    }
                    let dst_f32 = rgba_f32_bytes(nw, nh)?;
                    let scratch =
                        backend.spatial_op_scratch_bytes(cur_w, cur_h, op, max_workers)?;
                    let live = cur_f32
                        .checked_add(dst_f32)
                        .and_then(|v| v.checked_add(scratch))
                        .and_then(|v| v.checked_add(cached_mask_bytes))
                        .ok_or_else(|| {
                            ImgError::overflow("pipeline_spatial_live_bytes", None, None)
                        })?;
                    peak = peak.max(live);
                    cur_w = nw;
                    cur_h = nh;
                    cur_f32 = dst_f32;
                }
                CompiledPipelineStage::Color { scratch_bytes, .. } => {
                    let live = cur_f32
                        .checked_add(*scratch_bytes)
                        .and_then(|v| v.checked_add(cached_mask_bytes))
                        .ok_or_else(|| {
                            ImgError::overflow("pipeline_color_live_bytes", None, None)
                        })?;
                    peak = peak.max(live);
                }
            }
        }

        if uses_general_loop && has_partial_mask {
            let blend_live = cur_f32
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("pipeline_blend_live_bytes", None, None))?;
            peak = peak.max(blend_live);
        }

        let pack_live = cur_f32
            .checked_add(plan.out_spec.buffer_bytes_u64()?)
            .ok_or_else(|| ImgError::overflow("pipeline_pack_live_bytes", None, None))?;
        Ok(peak.max(pack_live))
    }

    #[cfg(feature = "wgpu")]
    fn run_wgpu(
        &self,
        ctx: &ImgContext,
        plan: CompiledPlan,
        gpu: &WgpuBackend,
    ) -> ImgResult<(DecodedImage, PipelineStats)> {
        let mut gpu_stages = Vec::new();
        let mut pointwise_passes = 0usize;
        let mut spatial_passes = 0usize;

        // Lower all stages before short-circuiting on an empty mask so unsupported backend ops
        // always fail deterministically.
        for stage in &plan.stages {
            match stage {
                CompiledPipelineStage::Pointwise(compiled) => {
                    gpu_stages.extend(lower_compiled_opchain(compiled)?);
                    pointwise_passes += 1;
                }
                CompiledPipelineStage::Spatial(op) => {
                    match *op {
                        SpatialOp::BoxBlur { radius, border } => {
                            if radius > 0 {
                                gpu_stages.push(GpuStage::box_blur(radius, border)?);
                            }
                        }
                        SpatialOp::SeparableGaussian { sigma, border } => {
                            if sigma > 0.0 && gaussian_kernel_1d(sigma).len() > 1 {
                                gpu_stages.push(GpuStage::separable_gaussian(sigma, border)?);
                            }
                        }
                        ref other => {
                            return Err(ImgError::unsupported(
                                format!(
                                    "spatial op `{}` is not supported by the wgpu backend",
                                    other.id()
                                ),
                                None,
                            ));
                        }
                    }
                    spatial_passes += 1;
                }
                CompiledPipelineStage::Color { .. } => {
                    return Err(ImgError::unsupported(
                        "ICC color conversion is not supported by the wgpu backend",
                        None,
                    ));
                }
            }
        }

        let mut stats = PipelineStats {
            raw_pointwise_ops: plan.raw_pointwise_ops,
            fused_pointwise_stages: plan.fused_pointwise_stages,
            ..PipelineStats::default()
        };
        if plan.stages.is_empty() {
            stats.gpu = Some(GpuTransferStats::default());
            let mut out = self.image.clone();
            out.spec = plan.out_spec;
            return Ok((out, stats));
        }
        if self.mask.is_some_and(Mask::is_empty) {
            stats.gpu = Some(GpuTransferStats::default());
            return Ok((self.image.clone(), stats));
        }

        if let Some(mask) = self.mask
            && !is_mask_all_full(mask)
            && !gpu_stages.is_empty()
        {
            gpu_stages.push(GpuStage::MaskedLerp { mask: mask.clone() });
        }

        let (mut out, gpu_stats) = ctx.execute_wgpu_stages(gpu, self.image, &gpu_stages)?;
        out.spec = plan.out_spec;
        if !plan.has_spatial {
            out.gain_map = self.image.gain_map.clone();
        }
        stats.pointwise_passes = pointwise_passes;
        stats.spatial_passes = spatial_passes;
        stats.gpu = Some(gpu_stats);
        Ok((out, stats))
    }
}

fn push_compiled_spatial(
    resolved: SpatialOp,
    mask: Option<&Mask>,
    budget: &ResourceBudget,
    cur_spec: &mut ImageSpec,
    compiled_stages: &mut Vec<CompiledPipelineStage>,
) -> ImgResult<()> {
    let (next_w, next_h) = resolved.output_dims(cur_spec.width, cur_spec.height)?;
    if let Some(mask) = mask
        && (next_w, next_h) != (cur_spec.width, cur_spec.height)
    {
        return Err(ImgError::malformed(
            format!(
                "pipeline mask ({}x{}) cannot be combined with dimension-changing spatial op `{}` ({}x{} -> {next_w}x{next_h}); omit the mask or run a second pipeline with a post-op mask",
                mask.width(),
                mask.height(),
                resolved.id(),
                cur_spec.width,
                cur_spec.height,
            ),
            None,
        ));
    }
    cur_spec.width = next_w;
    cur_spec.height = next_h;
    // Spatial transforms invalidate any unmodified secondary gain map.
    cur_spec.has_gain_map = false;
    budget.check_spec(cur_spec)?;
    compiled_stages.push(CompiledPipelineStage::Spatial(resolved));
    Ok(())
}

fn orientation_spatial_ops(orientation: Orientation) -> Vec<SpatialOp> {
    match orientation {
        Orientation::Normal => Vec::new(),
        Orientation::FlipHorizontal => vec![SpatialOp::Flip {
            horizontal: true,
            vertical: false,
        }],
        Orientation::Rotate180 => vec![SpatialOp::Rotate90 { quarter_turns: 2 }],
        Orientation::FlipVertical => vec![SpatialOp::Flip {
            horizontal: false,
            vertical: true,
        }],
        Orientation::Transpose => vec![
            SpatialOp::Rotate90 { quarter_turns: 1 },
            SpatialOp::Flip {
                horizontal: true,
                vertical: false,
            },
        ],
        Orientation::Rotate90 => vec![SpatialOp::Rotate90 { quarter_turns: 1 }],
        Orientation::Transverse => vec![
            SpatialOp::Rotate90 { quarter_turns: 1 },
            SpatialOp::Flip {
                horizontal: false,
                vertical: true,
            },
        ],
        Orientation::Rotate270 => vec![SpatialOp::Rotate90 { quarter_turns: 3 }],
    }
}

fn resolve_spatial_border(op: &SpatialOp, inherit_border: bool, border: BorderMode) -> SpatialOp {
    if !inherit_border {
        return op.clone();
    }
    match *op {
        SpatialOp::BoxBlur { radius, .. } => SpatialOp::BoxBlur { radius, border },
        SpatialOp::SeparableGaussian { sigma, .. } => {
            SpatialOp::SeparableGaussian { sigma, border }
        }
        SpatialOp::Sobel { .. } => SpatialOp::Sobel { border },
        SpatialOp::Convolve3x3 { kernel, .. } => SpatialOp::Convolve3x3 { kernel, border },
        SpatialOp::BilinearResize {
            dst_width,
            dst_height,
            ..
        } => SpatialOp::BilinearResize {
            dst_width,
            dst_height,
            border,
        },
        SpatialOp::BicubicResize {
            dst_width,
            dst_height,
            ..
        } => SpatialOp::BicubicResize {
            dst_width,
            dst_height,
            border,
        },
        SpatialOp::Lanczos3Resize {
            dst_width,
            dst_height,
            ..
        } => SpatialOp::Lanczos3Resize {
            dst_width,
            dst_height,
            border,
        },
        SpatialOp::Flip { .. } | SpatialOp::Rotate90 { .. } | SpatialOp::Crop { .. } => op.clone(),
    }
}

fn rgba_f32_bytes(width: u32, height: u32) -> ImgResult<u64> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(16))
        .ok_or_else(|| {
            ImgError::overflow(
                "pipeline_rgba_f32_bytes",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })
}

fn full_mask_tag_bytes(cols: u32, rows: u32) -> ImgResult<u64> {
    let cols = u64::from(cols);
    let rows = u64::from(rows);
    cols.checked_mul(rows)
        .and_then(|tiles| tiles.checked_mul(4))
        .ok_or_else(|| ImgError::overflow("pipeline_mask_tag_bytes", Some(cols), Some(rows)))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use libimg_core::{DecodeCapabilities, PixelFormat};

    use super::*;

    #[derive(Default)]
    struct RecordingExecutor {
        inner: SequentialExecutor,
        owned_inputs: Mutex<Vec<(&'static str, usize, usize)>>,
    }

    impl PipelineExecutor for RecordingExecutor {
        fn max_workers(&self) -> usize {
            TileExecutor::max_workers(&self.inner)
        }

        fn execute_opchain(
            &self,
            backend: CpuBackend,
            view: &mut ImageViewF32Mut<'_>,
            mask: &Mask,
            compiled: &CompiledOpChain,
        ) -> ImgResult<ExecutionStats> {
            self.inner.execute_opchain(backend, view, mask, compiled)
        }

        fn execute_spatial(
            &self,
            backend: CpuBackend,
            src: &ImageViewF32<'_>,
            op: &SpatialOp,
        ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
            self.inner.execute_spatial(backend, src, op)
        }

        fn execute_spatial_owned(
            &self,
            backend: CpuBackend,
            src_width: u32,
            src_height: u32,
            src: Vec<[f32; 4]>,
            op: &SpatialOp,
        ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
            self.owned_inputs
                .lock()
                .unwrap()
                .push((op.id(), src.len(), src.capacity()));
            self.inner
                .execute_spatial_owned(backend, src_width, src_height, src, op)
        }

        fn blend_masked(
            &self,
            backend: CpuBackend,
            base: &mut ImageViewF32Mut<'_>,
            processed: &ImageViewF32<'_>,
            mask: &Mask,
        ) -> ImgResult<ExecutionStats> {
            self.inner.blend_masked(backend, base, processed, mask)
        }
    }

    #[test]
    fn non_leading_crop_shrinks_capacity_before_next_stage() {
        // 200x200 Gray8: 640 KB RGBA f32. Budget of 720 KB fits `invert` (640 KB),
        // `crop(10x10)` (640 KB + 1.6 KB), `resize(200x200)` (1.6 KB + 640 KB + ~13 KB scratch),
        // and pack (680 KB), but would be exceeded (~1.28 MB) if `crop` retained 40_000 capacity.
        let budget = ResourceBudget {
            max_live_bytes: 720_000,
            ..ResourceBudget::default()
        };
        let ctx = ImgContext::new(budget).unwrap();
        let spec = ImageSpec::new(200, 200, PixelFormat::GRAY8).unwrap();
        let img =
            DecodedImage::new(spec, DecodeCapabilities::default(), vec![64u8; 200 * 200]).unwrap();
        let pipe = ctx
            .pipeline(&img)
            .invert()
            .crop(0, 0, 10, 10)
            .resize(200, 200);
        let plan = pipe.compile_plan(ctx.budget()).unwrap();
        let rec = RecordingExecutor::default();
        let (out, stats) = pipe.run_cpu(&ctx, plan, &rec).unwrap();
        assert_eq!(out.dimensions(), (200, 200));
        assert_eq!(stats.spatial_passes, 2);
        let seen = rec.owned_inputs.lock().unwrap().clone();
        assert_eq!(
            seen,
            vec![("crop", 40_000, 40_000), ("bilinear_resize", 100, 100)]
        );
    }
}
