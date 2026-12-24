//! [`ImgContext`] execution context and tile/raster conversion helpers.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "avif")]
use libimg_codec::decode_avif;
#[cfg(feature = "bmp")]
use libimg_codec::decode_bmp;
#[cfg(feature = "dng")]
use libimg_codec::decode_dng;
#[cfg(feature = "exr")]
use libimg_codec::decode_exr;
#[cfg(feature = "gif")]
use libimg_codec::decode_gif;
#[cfg(feature = "hdr")]
use libimg_codec::decode_hdr;
#[cfg(feature = "ico")]
use libimg_codec::decode_ico;
#[cfg(feature = "jpeg")]
use libimg_codec::decode_jpeg;
#[cfg(feature = "png")]
use libimg_codec::decode_png;
#[cfg(feature = "pnm")]
use libimg_codec::decode_pnm;
#[cfg(feature = "qoi")]
use libimg_codec::decode_qoi;
#[cfg(feature = "tga")]
use libimg_codec::decode_tga;
#[cfg(feature = "tiff")]
use libimg_codec::decode_tiff;
#[cfg(feature = "webp")]
use libimg_codec::decode_webp;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, PreflightReport, check_container_preflight,
    encode_format, is_avif_brand, register_builtin_codecs,
};
use libimg_core::{
    ChannelLayout, CodecRegistry, DecodeCapabilities, ImageSpec, ImgError, ImgResult, OpRegistry,
    ResourceBudget, SampleType, SeekTier, TileGridSpec,
};
use libimg_hal::{CpuBackend, ExecutionStats, SequentialExecutor, TileExecutor};
#[cfg(not(target_arch = "wasm32"))]
use libimg_io::FileSource;
use libimg_ir::{
    ImageViewF32, ImageViewF32Mut, MASK_TILE_EDGE, Mask, OpChain, register_builtin_ops,
};
use libimg_ops::SpatialOp;
use libimg_store::{ImageStore, RepKind, StorePool, TileCoord, TileData};
#[cfg(feature = "wgpu")]
use libimg_wgpu::{GpuStage, GpuTransferStats, WgpuBackend, lower_compiled_opchain};

use crate::pipeline::Pipeline;

/// Top-level execution context owning a shared [`ResourceBudget`], [`CodecRegistry`],
/// [`OpRegistry`], [`StorePool`], and [`CpuBackend`].
#[derive(Debug, Clone)]
pub struct ImgContext {
    pub(crate) budget: ResourceBudget,
    codecs: CodecRegistry,
    ops: OpRegistry,
    pool: Arc<StorePool>,
    backend: CpuBackend,
}

impl ImgContext {
    /// Create a new [`ImgContext`] with `budget`, registering all built-in codecs and operators.
    pub fn new(budget: ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let mut codecs = CodecRegistry::new();
        register_builtin_codecs(&mut codecs)?;
        let mut ops = OpRegistry::new();
        register_builtin_ops(&mut ops)?;
        let pool = StorePool::from_budget(budget.clone())?;
        Ok(Self {
            budget,
            codecs,
            ops,
            pool,
            backend: CpuBackend::new(),
        })
    }

    /// Create an [`ImgContext`] with [`ResourceBudget::default()`].
    pub fn default_context() -> ImgResult<Self> {
        Self::new(ResourceBudget::default())
    }

    #[inline]
    pub fn budget(&self) -> &ResourceBudget {
        &self.budget
    }

    #[inline]
    pub fn codecs(&self) -> &CodecRegistry {
        &self.codecs
    }

    #[inline]
    pub fn codecs_mut(&mut self) -> &mut CodecRegistry {
        &mut self.codecs
    }

    #[inline]
    pub fn ops(&self) -> &OpRegistry {
        &self.ops
    }

    #[inline]
    pub fn ops_mut(&mut self) -> &mut OpRegistry {
        &mut self.ops
    }

    #[inline]
    pub fn pool(&self) -> &Arc<StorePool> {
        &self.pool
    }

    #[inline]
    pub fn backend(&self) -> CpuBackend {
        self.backend
    }

    pub fn set_backend(&mut self, backend: CpuBackend) {
        self.backend = backend;
    }

    /// Return `self` with isolated `libimg-simd` execution enabled or disabled on its
    /// [`CpuBackend`] (clamped to `false` when `libimg` is compiled without the `simd` feature).
    #[must_use]
    #[inline]
    pub fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.backend.set_simd_enabled(enabled);
        self
    }

    /// Enable or disable isolated `libimg-simd` kernel dispatch on this context's [`CpuBackend`]
    /// (clamped to `false` when `libimg` is compiled without the `simd` feature).
    #[inline]
    pub fn set_simd_enabled(&mut self, enabled: bool) {
        self.backend.set_simd_enabled(enabled);
    }

    /// Returns `true` when this context dispatches pixel conversions, `OpChain`s, mask blending,
    /// and separable blurs through `libimg-simd`.
    #[inline]
    pub const fn simd_enabled(&self) -> bool {
        self.backend.simd_enabled()
    }

    /// Convert `image` into normalized `[0.0, 1.0]` RGBA `f32` pixels, accelerating `U8` RGB/RGBA
    /// buffers via `self.backend` when [`Self::simd_enabled`] is active and otherwise using
    /// [`DecodedImage::to_rgba_f32`].
    pub fn image_to_rgba_f32(&self, image: &DecodedImage) -> ImgResult<Vec<[f32; 4]>> {
        if self.backend.simd_enabled() && !image.spec.format.is_planar {
            match (image.spec.format.sample_type, image.spec.format.layout) {
                (SampleType::U8, ChannelLayout::Rgba) => {
                    let px_count = usize::try_from(image.spec.pixel_count()?)
                        .map_err(|_| ImgError::overflow("decoded_px_count_usize", None, None))?;
                    let expected = image.spec.buffer_bytes()?;
                    if image.data.len() != expected {
                        return Err(ImgError::malformed_bounds(
                            "RGBA u8 buffer length mismatch",
                            None,
                            expected as u64,
                            image.data.len() as u64,
                        ));
                    }
                    let mut out = vec![[0.0f32; 4]; px_count];
                    self.backend.rgba_u8_to_f32(&image.data, &mut out);
                    return Ok(out);
                }
                (SampleType::U8, ChannelLayout::Rgb) => {
                    let px_count = usize::try_from(image.spec.pixel_count()?)
                        .map_err(|_| ImgError::overflow("decoded_px_count_usize", None, None))?;
                    let expected = image.spec.buffer_bytes()?;
                    if image.data.len() != expected {
                        return Err(ImgError::malformed_bounds(
                            "RGB u8 buffer length mismatch",
                            None,
                            expected as u64,
                            image.data.len() as u64,
                        ));
                    }
                    let mut out = vec![[0.0f32; 4]; px_count];
                    self.backend.rgb_u8_to_rgba_f32(&image.data, &mut out);
                    return Ok(out);
                }
                _ => {}
            }
        }
        image.to_rgba_f32()
    }

    /// Reconstruct a [`DecodedImage`] with `target_spec` from normalized RGBA `f32` pixels,
    /// accelerating `U8` RGB/RGBA quantization via `self.backend` when [`Self::simd_enabled`] is
    /// active and otherwise using [`DecodedImage::from_rgba_f32`].
    pub fn image_from_rgba_f32(
        &self,
        target_spec: ImageSpec,
        capabilities: DecodeCapabilities,
        rgba: &[[f32; 4]],
    ) -> ImgResult<DecodedImage> {
        if self.backend.simd_enabled() && !target_spec.format.is_planar {
            match (target_spec.format.sample_type, target_spec.format.layout) {
                (SampleType::U8, ChannelLayout::Rgba) => {
                    let px_count = usize::try_from(target_spec.pixel_count()?)
                        .map_err(|_| ImgError::overflow("from_rgba_f32_px_usize", None, None))?;
                    if rgba.len() != px_count {
                        return Err(ImgError::malformed_bounds(
                            "RGBA f32 slice length mismatch",
                            None,
                            px_count as u64,
                            rgba.len() as u64,
                        ));
                    }
                    let mut data = vec![0u8; target_spec.buffer_bytes()?];
                    self.backend.rgba_f32_to_u8(rgba, &mut data);
                    return DecodedImage::new(target_spec, capabilities, data);
                }
                (SampleType::U8, ChannelLayout::Rgb) => {
                    let px_count = usize::try_from(target_spec.pixel_count()?)
                        .map_err(|_| ImgError::overflow("from_rgba_f32_px_usize", None, None))?;
                    if rgba.len() != px_count {
                        return Err(ImgError::malformed_bounds(
                            "RGBA f32 slice length mismatch",
                            None,
                            px_count as u64,
                            rgba.len() as u64,
                        ));
                    }
                    let mut data = vec![0u8; target_spec.buffer_bytes()?];
                    self.backend.rgba_f32_to_rgb_u8(rgba, &mut data);
                    return DecodedImage::new(target_spec, capabilities, data);
                }
                _ => {}
            }
        }
        DecodedImage::from_rgba_f32(target_spec, capabilities, rgba)
    }

    /// Start a fluent [`Pipeline`] over `image` executing under this context's
    /// [`ResourceBudget`] and [`CpuBackend`].
    #[must_use]
    #[inline]
    pub fn pipeline<'a>(&'a self, image: &'a DecodedImage) -> Pipeline<'a> {
        Pipeline::with_context(self, image)
    }

    /// Run zero-pixel `B1–B10` container preflight on `src` under `self.budget`.
    pub fn probe(&self, src: &[u8]) -> ImgResult<PreflightReport> {
        check_container_preflight(src, &self.budget)
    }

    /// Open `path` via [`FileSource`] and decode it through [`Self::decode_source`], enforcing
    /// `self.budget` (including `max_bytes_read`) before buffering or allocating pixels.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(&self, path: impl AsRef<Path>) -> ImgResult<DecodedImage> {
        let source = FileSource::open(path)?;
        let (decoded, _io) = self.decode_source(&source)?;
        Ok(decoded)
    }

    /// Probe container magic via the registered [`CodecRegistry`], run `B1–B10` preflight,
    /// and decode bytes under `self.budget`.
    pub fn decode_bytes(&self, src: &[u8]) -> ImgResult<DecodedImage> {
        let report = check_container_preflight(src, &self.budget)?;
        if report.container == ContainerKind::Tiff {
            #[cfg(feature = "dng")]
            if libimg_raw::looks_like_dng(src) && self.codec_can_decode("dng") {
                return self.decode_bytes_as(src, CodecFormat::Dng);
            }
            if self.codec_can_decode("tiff") {
                return self.decode_bytes_as(src, CodecFormat::Tiff);
            }
        }
        // Route footer-sniffed TGA 2.0, multi-magic HDR (`#?RADIANCE`/`#?RGBE`), and
        // multi-brand AVIF (`avif`/`avis`/`mif1`) directly when registered & enabled.
        let direct_fmt = match report.container {
            ContainerKind::Tga => Some(CodecFormat::Tga),
            ContainerKind::Hdr => Some(CodecFormat::Hdr),
            ContainerKind::Isobmff if is_avif_brand(src) => Some(CodecFormat::Avif),
            _ => None,
        };
        if let Some(fmt) = direct_fmt
            && self.codec_can_decode(fmt.id())
        {
            return self.decode_bytes_as(src, fmt);
        }
        if let Some(fmt) = self.resolve_probed_format(src) {
            return self.decode_bytes_as(src, fmt);
        }
        Err(ImgError::unsupported(
            "no registered enabled decoder matched input bytes",
            None,
        ))
    }

    #[inline]
    pub(crate) fn codec_can_decode(&self, id: &str) -> bool {
        self.codecs.get(id).is_some_and(|info| info.can_decode)
    }

    pub(crate) fn resolve_probed_format(&self, src: &[u8]) -> Option<CodecFormat> {
        for info in self.codecs.probe_bytes(src) {
            if info.can_decode
                && let Some(fmt) = CodecFormat::from_id(&info.id)
                && fmt != CodecFormat::Raw
            {
                return Some(fmt);
            }
        }
        None
    }

    /// Decode bytes explicitly using `format` under `self.budget`.
    pub fn decode_bytes_as(&self, src: &[u8], format: CodecFormat) -> ImgResult<DecodedImage> {
        let _ = src;
        match format {
            #[cfg(feature = "png")]
            CodecFormat::Png => decode_png(src, &self.budget),
            #[cfg(feature = "jpeg")]
            CodecFormat::Jpeg => decode_jpeg(src, &self.budget),
            #[cfg(feature = "qoi")]
            CodecFormat::Qoi => decode_qoi(src, &self.budget),
            #[cfg(feature = "pnm")]
            CodecFormat::Pnm => decode_pnm(src, &self.budget),
            #[cfg(feature = "tiff")]
            CodecFormat::Tiff => decode_tiff(src, &self.budget),
            #[cfg(feature = "webp")]
            CodecFormat::Webp => decode_webp(src, &self.budget),
            #[cfg(feature = "exr")]
            CodecFormat::Exr => decode_exr(src, &self.budget),
            #[cfg(feature = "gif")]
            CodecFormat::Gif => decode_gif(src, &self.budget),
            #[cfg(feature = "dng")]
            CodecFormat::Dng => decode_dng(src, &self.budget),
            #[cfg(feature = "bmp")]
            CodecFormat::Bmp => decode_bmp(src, &self.budget),
            #[cfg(feature = "tga")]
            CodecFormat::Tga => decode_tga(src, &self.budget),
            #[cfg(feature = "hdr")]
            CodecFormat::Hdr => decode_hdr(src, &self.budget),
            #[cfg(feature = "ico")]
            CodecFormat::Ico => decode_ico(src, &self.budget),
            #[cfg(feature = "avif")]
            CodecFormat::Avif => decode_avif(src, &self.budget),
            CodecFormat::Raw => Err(ImgError::unsupported(
                "RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer",
                None,
            )),
            #[cfg(not(all(
                feature = "png",
                feature = "jpeg",
                feature = "qoi",
                feature = "pnm",
                feature = "tiff",
                feature = "webp",
                feature = "exr",
                feature = "gif",
                feature = "dng",
                feature = "bmp",
                feature = "tga",
                feature = "hdr",
                feature = "ico",
                feature = "avif",
            )))]
            other => Err(ImgError::unsupported(
                format!("codec feature `{}` is not enabled", other.id()),
                None,
            )),
        }
    }

    /// Encode a [`DecodedImage`] using `format`.
    pub fn encode_bytes(&self, image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>> {
        encode_format(image, format)
    }

    /// Encode `image` and write it to `path`, inferring the format from `path`'s extension via
    /// [`CodecFormat::from_path`].
    ///
    /// Encoding completes before `path` is opened so unsupported formats or extensions never
    /// create or truncate the destination file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(&self, image: &DecodedImage, path: impl AsRef<Path>) -> ImgResult<()> {
        let path = path.as_ref();
        let format = CodecFormat::from_path(path)?;
        self.save_as(image, path, format)
    }

    /// Encode `image` using `format` and write the resulting bytes to `path`.
    ///
    /// Encoding completes before `path` is opened so encode errors never create or truncate the
    /// destination file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_as(
        &self,
        image: &DecodedImage,
        path: impl AsRef<Path>,
        format: CodecFormat,
    ) -> ImgResult<()> {
        let encoded = self.encode_bytes(image, format)?;
        std::fs::write(path, encoded)?;
        Ok(())
    }

    /// Populate a `64x64`-tiled [`ImageStore`] backed by `self.pool` from `image`.
    pub fn store_from_decoded(&self, image: &DecodedImage) -> ImgResult<ImageStore> {
        let mut spec = image.spec.clone();
        spec.tile_grid = Some(TileGridSpec::default());
        let store = ImageStore::with_pool(spec.clone(), Arc::clone(&self.pool))?;

        let rep = if matches!(spec.format.layout, ChannelLayout::Cfa { .. }) {
            RepKind::CfaMosaic
        } else {
            RepKind::Interleaved
        };
        let (cols, rows) = store.grid_dims();
        let grid = store.grid();

        for ty in 0..rows {
            for tx in 0..cols {
                let coord = TileCoord::new(tx, ty);
                let rect = coord.pixel_rect(&spec, &grid)?;
                let tile_data = extract_tile_data(&image.data, &spec, rect)?;
                store.seed_source_tile(rep, coord, tile_data)?;
            }
        }
        Ok(store)
    }

    /// Reconstruct a contiguous interleaved [`DecodedImage`] from `store` in representation `rep`.
    pub fn decoded_from_store(&self, store: &ImageStore, rep: RepKind) -> ImgResult<DecodedImage> {
        if matches!(rep, RepKind::Planar | RepKind::Pyramid) {
            return Err(ImgError::unsupported(
                format!(
                    "decoded_from_store produces an interleaved DecodedImage and does not accept {rep:?}; use RepKind::Interleaved, RepKind::Tiled, or RepKind::CfaMosaic"
                ),
                None,
            ));
        }
        let spec = store.spec().clone();
        self.budget.check_spec(&spec)?;
        let out_bytes = spec.buffer_bytes()?;
        let mut out = vec![0u8; out_bytes];
        let (cols, rows) = store.grid_dims();
        let grid = store.grid();

        for ty in 0..rows {
            for tx in 0..cols {
                let coord = TileCoord::new(tx, ty);
                let rect = coord.pixel_rect(&spec, &grid)?;
                let tile = store.read_tile(rep, coord)?;
                write_tile_to_raster(&tile, &mut out, &spec, rect)?;
            }
        }

        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierATile2D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: spec.format.bit_depth.bits(),
            ..DecodeCapabilities::default()
        }
        .with_normalized_tile_grid(cols, rows);

        DecodedImage::new(spec, capabilities, out)
    }

    /// Execute a fused [`OpChain`] masked by `mask` over `image` using [`SequentialExecutor`],
    /// preserving `image.spec` pixel format.
    pub fn execute_masked_pipeline(
        &self,
        image: &DecodedImage,
        mask: &Mask,
        chain: &OpChain,
    ) -> ImgResult<(DecodedImage, ExecutionStats)> {
        self.execute_masked_pipeline_with(image, mask, chain, &SequentialExecutor::new())
    }

    /// Execute a fused [`OpChain`] masked by `mask` over `image` using a custom [`TileExecutor`],
    /// preserving `image.spec` pixel format.
    pub fn execute_masked_pipeline_with<E: TileExecutor + ?Sized>(
        &self,
        image: &DecodedImage,
        mask: &Mask,
        chain: &OpChain,
        executor: &E,
    ) -> ImgResult<(DecodedImage, ExecutionStats)> {
        if (image.spec.width, image.spec.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "image dims ({}x{}) do not match mask dims ({}x{})",
                    image.spec.width,
                    image.spec.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        self.budget.check_spec(&image.spec)?;
        let rgba_f32_bytes =
            image.spec.pixel_count()?.checked_mul(16).ok_or_else(|| {
                ImgError::overflow("execute_masked_pipeline_rgba_f32", None, None)
            })?;
        self.budget.check_alloc_bytes(rgba_f32_bytes)?;
        let compiled = chain.compile_with_budget(&self.budget)?;
        let mut rgba = self.image_to_rgba_f32(image)?;
        let mut view = ImageViewF32Mut::new(image.spec.width, image.spec.height, &mut rgba)?;
        let stats = self
            .backend
            .execute_opchain_f32(&mut view, mask, &compiled, executor)?;
        let out = self.image_from_rgba_f32(image.spec.clone(), image.capabilities, &rgba)?;
        Ok((out, stats))
    }

    /// Execute a fused [`OpChain`] (optionally masked by `mask`) on `gpu` with GPU-resident
    /// ping-pong storage buffers and a single final readback, honoring `self.budget` and
    /// preserving `image.spec` pixel format (`Rgb8`/`Rgba8` pack directly on-device).
    #[cfg(feature = "wgpu")]
    pub fn execute_wgpu_masked_pipeline(
        &self,
        gpu: &WgpuBackend,
        image: &DecodedImage,
        mask: &Mask,
        chain: &OpChain,
    ) -> ImgResult<(DecodedImage, GpuTransferStats)> {
        if (image.spec.width, image.spec.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "image dims ({}x{}) do not match mask dims ({}x{})",
                    image.spec.width,
                    image.spec.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        self.budget.check_spec(&image.spec)?;
        let compiled = chain.compile_with_budget(&self.budget)?;
        let mut stages = lower_compiled_opchain(&compiled)?;
        if mask.is_empty() {
            let expected = image.spec.buffer_bytes()?;
            if image.data.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "execute_wgpu_masked_pipeline source byte length mismatch",
                    None,
                    expected as u64,
                    image.data.len() as u64,
                ));
            }
            return Ok((image.clone(), GpuTransferStats::default()));
        }
        if !is_mask_all_full(mask) && !stages.is_empty() {
            stages.push(GpuStage::MaskedLerp { mask: mask.clone() });
        }
        self.execute_wgpu_stages(gpu, image, &stages)
    }

    /// Execute already-lowered, dimension-preserving [`GpuStage`]s on `gpu` with a single final
    /// readback, reusing the packed-`u8` fast path for single-frame interleaved `Rgb8`/`Rgba8`.
    #[cfg(feature = "wgpu")]
    pub(crate) fn execute_wgpu_stages(
        &self,
        gpu: &WgpuBackend,
        image: &DecodedImage,
        stages: &[GpuStage],
    ) -> ImgResult<(DecodedImage, GpuTransferStats)> {
        let channels = if !image.spec.format.is_planar && image.spec.frame_count == 1 {
            match (image.spec.format.sample_type, image.spec.format.layout) {
                (SampleType::U8, ChannelLayout::Rgb) => Some(3u32),
                (SampleType::U8, ChannelLayout::Rgba) => Some(4u32),
                _ => None,
            }
        } else {
            None
        };
        if let Some(ch) = channels {
            let out = gpu.execute_chain_packed_u8(
                image.spec.width,
                image.spec.height,
                ch,
                &image.data,
                stages,
                &self.budget,
            )?;
            let decoded = DecodedImage::new(image.spec.clone(), image.capabilities, out.data)?;
            return Ok((decoded, out.stats));
        }
        let f32_bytes = image
            .spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("execute_wgpu_rgba_f32_bytes", None, None))?;
        let host_peak = f32_bytes
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("execute_wgpu_host_peak_bytes", None, None))?
            .max(
                f32_bytes
                    .checked_add(image.spec.buffer_bytes_u64()?)
                    .ok_or_else(|| {
                        ImgError::overflow("execute_wgpu_host_pack_bytes", None, None)
                    })?,
            );
        self.budget.check_alloc_bytes(host_peak)?;
        let rgba = self.image_to_rgba_f32(image)?;
        let out = gpu.execute_chain_rgba_f32(
            image.spec.width,
            image.spec.height,
            &rgba,
            stages,
            &self.budget,
        )?;
        drop(rgba);
        let decoded =
            self.image_from_rgba_f32(image.spec.clone(), image.capabilities, &out.data)?;
        Ok((decoded, out.stats))
    }

    /// Execute a validated [`SpatialOp`] over `image` using [`SequentialExecutor`] under
    /// `self.budget`, preserving `image.spec` pixel format and honoring [`Self::simd_enabled`].
    pub fn execute_spatial_pipeline(
        &self,
        image: &DecodedImage,
        op: &SpatialOp,
    ) -> ImgResult<DecodedImage> {
        self.execute_spatial_pipeline_with(image, op, &SequentialExecutor::new())
    }

    /// Execute a validated [`SpatialOp`] over `image` using `executor` under `self.budget`,
    /// preserving `image.spec` pixel format and honoring [`Self::simd_enabled`].
    pub fn execute_spatial_pipeline_with<E: TileExecutor + ?Sized>(
        &self,
        image: &DecodedImage,
        op: &SpatialOp,
        executor: &E,
    ) -> ImgResult<DecodedImage> {
        self.budget.check_spec(&image.spec)?;
        let (out_w, out_h) = op.output_dims(image.spec.width, image.spec.height)?;
        let mut out_spec = image.spec.clone();
        out_spec.width = out_w;
        out_spec.height = out_h;
        self.budget.check_spec(&out_spec)?;
        let src_f32_bytes = image
            .spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("execute_spatial_src_rgba_f32", None, None))?;
        let dst_f32_bytes = out_spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("execute_spatial_dst_rgba_f32", None, None))?;
        let scratch_bytes = self.backend.spatial_op_scratch_bytes(
            image.spec.width,
            image.spec.height,
            op,
            executor.max_workers(),
        )?;
        let exec_live_bytes = src_f32_bytes
            .checked_add(dst_f32_bytes)
            .and_then(|v| v.checked_add(scratch_bytes))
            .ok_or_else(|| ImgError::overflow("execute_spatial_peak_live_bytes", None, None))?;
        let pack_live_bytes = dst_f32_bytes
            .checked_add(out_spec.buffer_bytes_u64()?)
            .ok_or_else(|| ImgError::overflow("execute_spatial_pack_live_bytes", None, None))?;
        self.budget
            .check_alloc_bytes(exec_live_bytes.max(pack_live_bytes))?;
        let src_rgba = self.image_to_rgba_f32(image)?;
        let (_, _, dst_rgba) = {
            let src_view = ImageViewF32::new(image.spec.width, image.spec.height, &src_rgba)?;
            self.backend
                .execute_spatial_op_f32_with(&src_view, op, executor)?
        };
        drop(src_rgba);
        self.image_from_rgba_f32(out_spec, image.capabilities, &dst_rgba)
    }

    /// Execute a fused [`OpChain`] directly against active `64x64` tiles in an [`ImageStore`],
    /// skipping `Empty` mask tiles without touching or copying their data.
    pub fn execute_store_masked_pipeline(
        &self,
        store: &ImageStore,
        mask: &Mask,
        chain: &OpChain,
    ) -> ImgResult<ExecutionStats> {
        let spec = store.spec();
        if (spec.width, spec.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "store dims ({}x{}) do not match mask dims ({}x{})",
                    spec.width,
                    spec.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        let grid = store.grid();
        if grid.tile_width != MASK_TILE_EDGE || grid.tile_height != MASK_TILE_EDGE {
            return Err(ImgError::unsupported(
                "execute_store_masked_pipeline requires 64x64 tile grid matching Mask",
                None,
            ));
        }
        let layout = spec.format.layout;
        let sample_type = spec.format.sample_type;
        let bit_depth = spec.format.bit_depth.bits();
        if !matches!(
            (sample_type, layout),
            (
                SampleType::U8 | SampleType::U16,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            ) | (SampleType::F32, ChannelLayout::Rgba)
        ) {
            return Err(ImgError::unsupported(
                format!("store masked pipeline does not support {sample_type:?} {layout:?}"),
                None,
            ));
        }

        let compiled = chain.compile_with_budget(&self.budget)?;
        let (cols, rows) = mask.grid_dims();
        let total_tiles = (cols as usize) * (rows as usize);

        if mask.is_empty() || compiled.is_identity() {
            return Ok(ExecutionStats {
                tiles_empty_skipped: total_tiles,
                ..ExecutionStats::default()
            });
        }

        let mut total_stats = ExecutionStats::default();
        let active_tiles = mask.active_tiles();
        total_stats.tiles_empty_skipped = total_tiles.saturating_sub(active_tiles.len());

        for (tx, ty, _tag) in active_tiles {
            let coord = TileCoord::new(tx, ty);
            let (_, _, tw, th) = coord.pixel_rect(spec, &grid)?;
            let mut tile_stats = ExecutionStats::default();
            store.mutate_tile_region(
                RepKind::Interleaved,
                coord,
                (0, 0, tw, th),
                |base, tile_w, _tile_h| {
                    let mut rgba = tile_data_to_rgba_f32(&self.backend, base, layout, bit_depth)?;
                    tile_stats = self.backend.process_standalone_tile(
                        tx,
                        ty,
                        mask,
                        &compiled,
                        &mut rgba,
                        tile_w as usize,
                    )?;
                    rgba_f32_to_tile_data(&self.backend, &rgba, layout, sample_type, bit_depth)
                },
            )?;
            merge_execution_stats(&mut total_stats, &tile_stats);
        }

        Ok(total_stats)
    }
}

#[inline]
pub(crate) fn is_mask_all_full(mask: &Mask) -> bool {
    let counts = mask.tile_counts();
    counts.empty == 0 && counts.partial_binary == 0 && counts.partial_alpha == 0
}

#[inline]
pub(crate) fn merge_execution_stats(dst: &mut ExecutionStats, src: &ExecutionStats) {
    dst.tiles_empty_skipped += src.tiles_empty_skipped;
    dst.tiles_full += src.tiles_full;
    dst.tiles_partial_binary += src.tiles_partial_binary;
    dst.partial_binary_coherent_rows += src.partial_binary_coherent_rows;
    dst.partial_binary_branchless_rows += src.partial_binary_branchless_rows;
    dst.tiles_partial_alpha += src.tiles_partial_alpha;
    dst.partial_alpha_zero_rows += src.partial_alpha_zero_rows;
    dst.partial_alpha_full_rows += src.partial_alpha_full_rows;
    dst.partial_alpha_fringe_rows += src.partial_alpha_fringe_rows;
    dst.pixels_evaluated += src.pixels_evaluated;
}

fn extract_tile_data(
    raster: &[u8],
    spec: &ImageSpec,
    rect: (u32, u32, u32, u32),
) -> ImgResult<TileData> {
    let channels = usize::from(spec.format.channel_count());
    let bpp = spec.format.bytes_per_pixel()?;
    let row_bytes = spec.row_bytes()?;
    let (x0, y0, tw, th) = (
        rect.0 as usize,
        rect.1 as usize,
        rect.2 as usize,
        rect.3 as usize,
    );
    let tile_row_bytes = tw * bpp;
    let sample_count = tw * th * channels;
    match spec.format.sample_type {
        SampleType::U8 => {
            let mut buf = Vec::with_capacity(sample_count);
            for y in 0..th {
                let start = (y0 + y) * row_bytes + x0 * bpp;
                buf.extend_from_slice(&raster[start..start + tile_row_bytes]);
            }
            Ok(TileData::from_u8(buf))
        }
        SampleType::U16 | SampleType::F16 => {
            let mut buf = Vec::with_capacity(sample_count);
            for y in 0..th {
                let start = (y0 + y) * row_bytes + x0 * bpp;
                for pair in raster[start..start + tile_row_bytes].chunks_exact(2) {
                    buf.push(u16::from_ne_bytes([pair[0], pair[1]]));
                }
            }
            if spec.format.sample_type == SampleType::U16 {
                Ok(TileData::from_u16(buf))
            } else {
                Ok(TileData::from_f16_bits(buf))
            }
        }
        SampleType::F32 => {
            let mut buf = Vec::with_capacity(sample_count);
            for y in 0..th {
                let start = (y0 + y) * row_bytes + x0 * bpp;
                for quad in raster[start..start + tile_row_bytes].chunks_exact(4) {
                    buf.push(f32::from_ne_bytes([quad[0], quad[1], quad[2], quad[3]]));
                }
            }
            Ok(TileData::from_f32(buf))
        }
    }
}

fn write_tile_to_raster(
    tile: &TileData,
    raster: &mut [u8],
    spec: &ImageSpec,
    rect: (u32, u32, u32, u32),
) -> ImgResult<()> {
    let bpp = spec.format.bytes_per_pixel()?;
    let row_bytes = spec.row_bytes()?;
    let (x0, y0, tw, th) = (
        rect.0 as usize,
        rect.1 as usize,
        rect.2 as usize,
        rect.3 as usize,
    );
    let tile_row_bytes = tw * bpp;
    match tile {
        TileData::U8(src) => {
            for y in 0..th {
                let dst_start = (y0 + y) * row_bytes + x0 * bpp;
                let src_start = y * tile_row_bytes;
                raster[dst_start..dst_start + tile_row_bytes]
                    .copy_from_slice(&src[src_start..src_start + tile_row_bytes]);
            }
        }
        TileData::U16(src) | TileData::F16(src) => {
            let row_samples = tile_row_bytes / 2;
            for y in 0..th {
                let dst_start = (y0 + y) * row_bytes + x0 * bpp;
                let src_start = y * row_samples;
                for (i, &val) in src[src_start..src_start + row_samples].iter().enumerate() {
                    raster[dst_start + i * 2..dst_start + i * 2 + 2]
                        .copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
        TileData::F32(src) => {
            let row_samples = tile_row_bytes / 4;
            for y in 0..th {
                let dst_start = (y0 + y) * row_bytes + x0 * bpp;
                let src_start = y * row_samples;
                for (i, &val) in src[src_start..src_start + row_samples].iter().enumerate() {
                    raster[dst_start + i * 4..dst_start + i * 4 + 4]
                        .copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
    }
    Ok(())
}

fn tile_data_to_rgba_f32(
    backend: &CpuBackend,
    tile: &TileData,
    layout: ChannelLayout,
    bit_depth: u8,
) -> ImgResult<Vec<[f32; 4]>> {
    match (tile, layout) {
        (TileData::U8(s), ChannelLayout::Gray) => Ok(s
            .iter()
            .map(|&v| {
                let g = f32::from(v) / 255.0;
                [g, g, g, 1.0]
            })
            .collect()),
        (TileData::U8(s), ChannelLayout::GrayAlpha) => Ok(s
            .chunks_exact(2)
            .map(|c| {
                let g = f32::from(c[0]) / 255.0;
                [g, g, g, f32::from(c[1]) / 255.0]
            })
            .collect()),
        (TileData::U8(s), ChannelLayout::Rgb) => {
            let mut out = vec![[0.0f32; 4]; s.len() / 3];
            backend.rgb_u8_to_rgba_f32(s, &mut out);
            Ok(out)
        }
        (TileData::U8(s), ChannelLayout::Rgba) => {
            let mut out = vec![[0.0f32; 4]; s.len() / 4];
            backend.rgba_u8_to_f32(s, &mut out);
            Ok(out)
        }
        (TileData::U16(s), ChannelLayout::Gray) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.iter()
                .map(|&v| {
                    let g = f32::from(v) / scale;
                    [g, g, g, 1.0]
                })
                .collect())
        }
        (TileData::U16(s), ChannelLayout::GrayAlpha) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.chunks_exact(2)
                .map(|c| {
                    let g = f32::from(c[0]) / scale;
                    [g, g, g, f32::from(c[1]) / scale]
                })
                .collect())
        }
        (TileData::U16(s), ChannelLayout::Rgb) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.chunks_exact(3)
                .map(|c| {
                    [
                        f32::from(c[0]) / scale,
                        f32::from(c[1]) / scale,
                        f32::from(c[2]) / scale,
                        1.0,
                    ]
                })
                .collect())
        }
        (TileData::U16(s), ChannelLayout::Rgba) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.chunks_exact(4)
                .map(|c| {
                    [
                        f32::from(c[0]) / scale,
                        f32::from(c[1]) / scale,
                        f32::from(c[2]) / scale,
                        f32::from(c[3]) / scale,
                    ]
                })
                .collect())
        }
        (TileData::F32(s), ChannelLayout::Rgba) => Ok(s
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect()),
        _ => Err(ImgError::unsupported(
            format!(
                "store masked pipeline does not support {:?} {layout:?}",
                tile.sample_type()
            ),
            None,
        )),
    }
}

fn rgba_f32_to_tile_data(
    backend: &CpuBackend,
    rgba: &[[f32; 4]],
    layout: ChannelLayout,
    sample_type: SampleType,
    bit_depth: u8,
) -> ImgResult<TileData> {
    let q8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let scale16 = if sample_type == SampleType::U16 {
        ((1u32 << bit_depth.min(16)) - 1) as f32
    } else {
        0.0
    };
    let q16 = |v: f32| -> u16 { (v.clamp(0.0, 1.0) * scale16).round() as u16 };
    match (sample_type, layout) {
        (SampleType::U8, ChannelLayout::Gray) => Ok(TileData::from_u8(
            rgba.iter().map(|p| q8(p[0])).collect::<Vec<u8>>(),
        )),
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            let mut v = Vec::with_capacity(rgba.len() * 2);
            for p in rgba {
                v.push(q8(p[0]));
                v.push(q8(p[3]));
            }
            Ok(TileData::from_u8(v))
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            let mut v = vec![0u8; rgba.len() * 3];
            backend.rgba_f32_to_rgb_u8(rgba, &mut v);
            Ok(TileData::from_u8(v))
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            let mut v = vec![0u8; rgba.len() * 4];
            backend.rgba_f32_to_u8(rgba, &mut v);
            Ok(TileData::from_u8(v))
        }
        (SampleType::U16, ChannelLayout::Gray) => Ok(TileData::from_u16(
            rgba.iter().map(|p| q16(p[0])).collect::<Vec<u16>>(),
        )),
        (SampleType::U16, ChannelLayout::GrayAlpha) => {
            let mut v = Vec::with_capacity(rgba.len() * 2);
            for p in rgba {
                v.push(q16(p[0]));
                v.push(q16(p[3]));
            }
            Ok(TileData::from_u16(v))
        }
        (SampleType::U16, ChannelLayout::Rgb) => {
            let mut v = Vec::with_capacity(rgba.len() * 3);
            for p in rgba {
                v.push(q16(p[0]));
                v.push(q16(p[1]));
                v.push(q16(p[2]));
            }
            Ok(TileData::from_u16(v))
        }
        (SampleType::U16, ChannelLayout::Rgba) => {
            let mut v = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                v.push(q16(p[0]));
                v.push(q16(p[1]));
                v.push(q16(p[2]));
                v.push(q16(p[3]));
            }
            Ok(TileData::from_u16(v))
        }
        (SampleType::F32, ChannelLayout::Rgba) => {
            let mut v = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                v.extend_from_slice(p);
            }
            Ok(TileData::from_f32(v))
        }
        _ => Err(ImgError::unsupported(
            format!("store masked pipeline does not support {sample_type:?} {layout:?}"),
            None,
        )),
    }
}
