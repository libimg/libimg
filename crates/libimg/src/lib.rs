#![forbid(unsafe_code)]

//! Safe, portable, zero-unsafe top-level facade for `libimg`, composing:
//! - [`core`] (`libimg-core`): `ImageSpec`, `ResourceBudget`, `ImgError`, `CodecRegistry`, `OpRegistry`
//! - [`ops`] (`libimg-ops`): modular pointwise, color, spatial (`SpatialOp`), and compositing (`PorterDuff`) operators
//! - [`io`] (`libimg-io`): `ByteSource`, `MeteredSource`, `IoMeter`, `SafeCursor`, `CycleGuard`
//! - [`codec`] (`libimg-codec`): `B1–B10` preflight, `PNM`/`PAM`, `QOI`, `PNG`, `JPEG`, packed `RAW` Bayer
//! - [`store`] (`libimg-store`): 64-bit tile-epoch `ImageStore`, 4-tier `StorePool`, passive idle sync
//! - [`ir`] (`libimg-ir`): 4-state `64x64` sparse `Mask`, `OpChain`, `DagGraph`
//! - [`hal`] (`libimg-hal`): `CpuBackend`, `SequentialExecutor`, optional `RayonExecutor`

use std::sync::Arc;

#[cfg(all(feature = "tiff", feature = "dng"))]
use libimg_codec::stream::SeekableStreamRowDecoder;
#[cfg(feature = "tiff")]
use libimg_codec::stream::open_seekable_stream_decoder;
#[cfg(any(feature = "png", feature = "pnm", feature = "qoi"))]
use libimg_codec::stream::open_stream_decoder;
use libimg_core::IoErrorKind;

pub use libimg_codec as codec;
pub use libimg_core as core;
pub use libimg_hal as hal;
pub use libimg_io as io;
pub use libimg_ir as ir;
pub use libimg_ops as ops;
pub use libimg_raw as raw;
pub use libimg_store as store;
#[cfg(feature = "wgpu")]
pub use libimg_wgpu as wgpu;

pub mod stream;
pub use libimg_codec::stream::{
    NullStreamSink, RowDecoder, SharedBuffer, StreamEncoderSink, StreamSink,
};
pub use stream::{
    DEFAULT_STREAM_STRIP_ROWS, StreamPipeline, StreamPipelineConfig, StreamReport, StreamSpatial,
    execute_stream_pipeline, execute_stream_to_format,
};

#[cfg(feature = "jpeg")]
pub use libimg_codec::decode_jpeg;
#[cfg(feature = "avif")]
pub use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, decode_avif, encode_avif, encode_avif_with_options,
};
pub use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, PreflightReport, check_container_prefix_preflight,
    check_container_preflight, check_source_preflight, decode_auto, encode_format, is_avif_brand,
    register_builtin_codecs, sniff_container,
};
#[cfg(feature = "gif")]
pub use libimg_codec::{
    GifDecodedFrame, GifDisposal, GifFrameInput, decode_gif, decode_gif_frames, encode_gif,
    encode_gif_frames,
};
#[cfg(feature = "ico")]
pub use libimg_codec::{
    IcoEntryInput, IcoPayloadFormat, decode_ico, decode_ico_entries, encode_ico, encode_ico_entries,
};
#[cfg(feature = "pnm")]
pub use libimg_codec::{PnmKind, decode_pnm, encode_pam, encode_pnm};
#[cfg(feature = "raw")]
pub use libimg_codec::{RawPackFormat, RawUnpackParams, pack_raw_bayer, unpack_raw_bayer};
#[cfg(feature = "bmp")]
pub use libimg_codec::{decode_bmp, encode_bmp};
#[cfg(feature = "dng")]
pub use libimg_codec::{decode_dng, develop_dng, encode_dng};
#[cfg(feature = "exr")]
pub use libimg_codec::{decode_exr, encode_exr};
#[cfg(feature = "hdr")]
pub use libimg_codec::{decode_hdr, encode_hdr};
#[cfg(feature = "png")]
pub use libimg_codec::{decode_png, encode_png};
#[cfg(feature = "qoi")]
pub use libimg_codec::{decode_qoi, encode_qoi};
#[cfg(feature = "tga")]
pub use libimg_codec::{decode_tga, encode_tga};
#[cfg(feature = "tiff")]
pub use libimg_codec::{decode_tiff, decode_tiff_pages, encode_tiff};
#[cfg(feature = "webp")]
pub use libimg_codec::{decode_webp, decode_webp_frames, encode_webp};
pub use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, BudgetTracker, CANONICAL_TILE_EDGE, CfaPattern, ChannelLayout,
    Cicp, CodecInfo, CodecOrigin, CodecRegistry, ColorInfo, DecodeCapabilities, FormatProbe,
    ImageSpec, ImgError, ImgResult, OpDescriptor, OpRegistry, PixelFormat, Primaries,
    ResourceBudget, SampleType, SeekTier, TileGridSpec, TransferFn,
};
#[cfg(feature = "parallel")]
pub use libimg_hal::RayonExecutor;
pub use libimg_hal::{
    CpuBackend, CpuCapabilities, ExecutionStats, PartialBinaryDispatchMode, SequentialExecutor,
    SimdLevel, TileExecutor, TileKernelConfig,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_io::FileSource;
pub use libimg_io::{
    ByteRange, ByteSource, CoalescedSpan, CycleGuard, IoMeter, IoSnapshot, MemorySource,
    MeteredSource, RangeCoalescer, SafeCursor, SliceSource, StreamSource,
};
pub use libimg_ir::{
    AlphaPrecision, CompiledDag, CompiledOpChain, DagGraph, DagPlan, ImageViewF32, ImageViewF32Mut,
    MASK_TILE_EDGE, Mask, MaskBuilder, Op, OpChain, RectU32, TileByteMap, TileState,
    register_builtin_ops,
};
pub use libimg_ops::{BorderMode, Lut1D, OpKind, PorterDuff, SpatialOp};
pub use libimg_store::{
    EvictionTier, FnTileSource, IdleStepReport, IdleSyncPolicy, ImageStore, MipDamage, RepKind,
    RepMask, StorePool, StoreTelemetry, TileCoord, TileData, TileSource,
};
#[cfg(feature = "wgpu")]
pub use libimg_wgpu::{
    DEFAULT_GPU_FRAME_LAG, GpuAdapterInfo, GpuBackendSelection, GpuBenchmarkReport,
    GpuBenchmarkRequest, GpuExecOutput, GpuOpChainParams, GpuSparseDispatchStats, GpuStage,
    GpuTimingBreakdown, GpuTransferStats, PackedU8Input, PinnedStagingRing, WgpuBackend,
    WgpuConfig, lower_compiled_opchain, lower_opchain_unfused, probe_default_adapter,
};

/// Top-level execution context owning a shared [`ResourceBudget`], [`CodecRegistry`],
/// [`OpRegistry`], [`StorePool`], and [`CpuBackend`].
#[derive(Debug, Clone)]
pub struct ImgContext {
    budget: ResourceBudget,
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
    fn codec_can_decode(&self, id: &str) -> bool {
        self.codecs.get(id).is_some_and(|info| info.can_decode)
    }

    fn resolve_probed_format(&self, src: &[u8]) -> Option<CodecFormat> {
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
            #[allow(unreachable_patterns)]
            other => Err(ImgError::unsupported(
                format!("codec feature `{}` is not enabled", other.id()),
                None,
            )),
        }
    }

    /// Decode from any [`ByteSource`] wrapped in [`MeteredSource`] under `self.budget`,
    /// running bounded preflight on at most [`codec::PREFLIGHT_HEADER_WINDOW`] bytes first
    /// and returning I/O telemetry.
    ///
    /// Resident sources (`as_slice() == Some(_)`) decode zero-copy. Larger non-slice sources
    /// stream row-by-row / strip-by-strip without buffering the full encoded payload for
    /// non-interlaced `PNG`, `PNM`/`PAM`, `QOI`, and seekable non-DNG strip `TIFF`, reusing
    /// the already-fetched header prefix with zero duplicate header reads; other containers
    /// (plus Adam7 `PNG`, `DNG`, and non-seekable/tiled/planar `TIFF`) fall back to bounded
    /// full-payload reads.
    pub fn decode_source<S: ByteSource + ?Sized>(
        &self,
        source: &S,
    ) -> ImgResult<(DecodedImage, IoSnapshot)> {
        let metered = MeteredSource::with_budget(BorrowSource(source), self.budget.clone());
        if let Some(total) = source.len() {
            if total == 0 {
                return Err(ImgError::malformed("empty byte source", Some(0)));
            }
            self.budget.check_bytes_read(total)?;
        }

        if let Some(slice) = source.as_slice() {
            let decoded = self.decode_bytes(slice)?;
            metered.meter().record_read(0, slice.len() as u64);
            return Ok((decoded, metered.meter().snapshot()));
        }

        // Read at most PREFLIGHT_HEADER_WINDOW (<= 64 KiB) first and run container bomb preflight
        // before streaming any remaining payload bytes (safe for both seekable and StreamSource).
        let window_cap = usize::try_from(
            self.budget
                .max_bytes_read
                .min(codec::PREFLIGHT_HEADER_WINDOW as u64),
        )
        .unwrap_or(codec::PREFLIGHT_HEADER_WINDOW);
        let first_len = source.len().map_or(window_cap, |n| {
            usize::try_from(n).unwrap_or(window_cap).min(window_cap)
        });
        let mut head = vec![0u8; first_len];
        let mut head_filled = 0usize;
        while head_filled < head.len() {
            let n = read_at_retry_eintr(&metered, head_filled as u64, &mut head[head_filled..])?;
            if n == 0 {
                break;
            }
            head_filled += n;
        }
        head.truncate(head_filled);
        let is_complete =
            head_filled < window_cap || source.len().is_some_and(|n| (head_filled as u64) >= n);
        let preflight = check_container_prefix_preflight(&head, is_complete, &self.budget)?;

        if is_complete {
            let decoded = self.decode_bytes(&head)?;
            return Ok((decoded, metered.meter().snapshot()));
        }

        let decoded = self.decode_incomplete_source(&metered, &preflight, head)?;
        Ok((decoded, metered.meter().snapshot()))
    }

    fn decode_incomplete_source<S: ByteSource + ?Sized>(
        &self,
        metered: &MeteredSource<BorrowSource<'_, S>>,
        preflight: &PreflightReport,
        head: Vec<u8>,
    ) -> ImgResult<DecodedImage> {
        #[cfg(any(feature = "png", feature = "pnm", feature = "qoi"))]
        if let Some(stream_fmt) = self.sequential_stream_format(preflight.container, &head) {
            #[cfg(any(feature = "pnm", feature = "qoi"))]
            if let Some(total) = metered.len() {
                check_known_len_lower_bound(stream_fmt, head.get(..2), preflight, total)?;
            }
            let mut reader = PrefixedSourceReader::new(metered, head);
            let res = (|| {
                let mut decoder = open_stream_decoder(&mut reader, &self.budget)?;
                collect_row_decoder(&mut decoder, stream_fmt, metered.len(), &self.budget)
            })();
            return finish_with_source_error(res, reader.take_error());
        }

        #[cfg(feature = "tiff")]
        if preflight.container == ContainerKind::Tiff
            && metered.is_seekable()
            && self.should_stream_tiff(&head)
        {
            let win_cap = seek_window_cap_for_budget(&self.budget);
            let mut reader = SeekableSourceReader::new(metered, head, win_cap);
            let outcome = (|| -> ImgResult<Option<DecodedImage>> {
                let mut decoder = match open_seekable_stream_decoder(&mut reader, &self.budget) {
                    Ok(dec) => dec,
                    // Tiled/planar TIFFs and trailing-IFD CFA DNGs are unsupported by
                    // TiffStripDecoder; fall back to bounded full-buffer decode.
                    Err(ImgError::UnsupportedFeature { .. }) => return Ok(None),
                    Err(err) => return Err(err),
                };
                #[cfg(feature = "dng")]
                if let SeekableStreamRowDecoder::Tiff(ref tiff_dec) = decoder
                    && tiff_dec.has_dng_version()
                    && self.codec_can_decode("dng")
                {
                    return Ok(None);
                }
                collect_row_decoder(&mut decoder, CodecFormat::Tiff, metered.len(), &self.budget)
                    .map(Some)
            })();
            if let Some(decoded) = finish_with_source_error(outcome, reader.take_error())? {
                return Ok(decoded);
            }
            let (head, cached_win) = reader.into_parts();
            let full = read_source_bounded_from_cached(metered, &self.budget, head, cached_win)?;
            return self.decode_bytes(&full);
        }

        #[cfg(not(any(feature = "png", feature = "pnm", feature = "qoi", feature = "tiff")))]
        let _ = preflight;

        let full = read_source_bounded_from(metered, &self.budget, head)?;
        self.decode_bytes(&full)
    }

    #[cfg(any(feature = "png", feature = "pnm", feature = "qoi"))]
    fn sequential_stream_format(
        &self,
        container: ContainerKind,
        head: &[u8],
    ) -> Option<CodecFormat> {
        let candidate = match container {
            // Adam7 interlaced PNGs require multi-pass full-frame buffering;
            // preflight_png already validated the 8-byte signature and 13-byte IHDR.
            #[cfg(feature = "png")]
            ContainerKind::Png if head.get(PNG_IHDR_INTERLACE_OFFSET) != Some(&1) => {
                CodecFormat::Png
            }
            #[cfg(feature = "pnm")]
            ContainerKind::Pnm => CodecFormat::Pnm,
            #[cfg(feature = "qoi")]
            ContainerKind::Qoi => CodecFormat::Qoi,
            _ => return None,
        };
        (self.resolve_probed_format(head) == Some(candidate)).then_some(candidate)
    }

    #[cfg(feature = "tiff")]
    fn should_stream_tiff(&self, head: &[u8]) -> bool {
        #[cfg(feature = "dng")]
        if self.codec_can_decode("dng") && libimg_raw::looks_like_dng(head) {
            return false;
        }
        #[cfg(not(feature = "dng"))]
        let _ = head;
        self.codec_can_decode("tiff")
    }

    /// Encode a [`DecodedImage`] using `format`.
    pub fn encode_bytes(&self, image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>> {
        encode_format(image, format)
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
        let counts = mask.tile_counts();
        let is_all_full =
            counts.empty == 0 && counts.partial_binary == 0 && counts.partial_alpha == 0;
        if !is_all_full && !stages.is_empty() {
            stages.push(GpuStage::MaskedLerp { mask: mask.clone() });
        }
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
                &stages,
                &self.budget,
            )?;
            let decoded = DecodedImage {
                spec: image.spec.clone(),
                data: out.data,
                capabilities: image.capabilities,
            };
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
            &stages,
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
            total_stats.tiles_full += tile_stats.tiles_full;
            total_stats.tiles_partial_binary += tile_stats.tiles_partial_binary;
            total_stats.partial_binary_coherent_rows += tile_stats.partial_binary_coherent_rows;
            total_stats.partial_binary_branchless_rows += tile_stats.partial_binary_branchless_rows;
            total_stats.tiles_partial_alpha += tile_stats.tiles_partial_alpha;
            total_stats.partial_alpha_zero_rows += tile_stats.partial_alpha_zero_rows;
            total_stats.partial_alpha_full_rows += tile_stats.partial_alpha_full_rows;
            total_stats.partial_alpha_fringe_rows += tile_stats.partial_alpha_fringe_rows;
            total_stats.pixels_evaluated += tile_stats.pixels_evaluated;
        }

        Ok(total_stats)
    }
}

/// Convenience helper: decode `src` using [`ResourceBudget::default()`].
pub fn decode_bytes(src: &[u8]) -> ImgResult<DecodedImage> {
    ImgContext::default_context()?.decode_bytes(src)
}

/// Convenience helper: decode `source` using [`ResourceBudget::default()`].
pub fn decode_source<S: ByteSource + ?Sized>(source: &S) -> ImgResult<(DecodedImage, IoSnapshot)> {
    ImgContext::default_context()?.decode_source(source)
}

/// Convenience helper: encode `image` into `format`.
pub fn encode_bytes(image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>> {
    encode_format(image, format)
}

/// Convenience helper: execute `chain` masked by `mask` over `image` under [`ResourceBudget::default()`].
pub fn execute_masked_pipeline(
    image: &DecodedImage,
    mask: &Mask,
    chain: &OpChain,
) -> ImgResult<(DecodedImage, ExecutionStats)> {
    ImgContext::default_context()?.execute_masked_pipeline(image, mask, chain)
}

struct BorrowSource<'a, S: ?Sized>(&'a S);

impl<S: ByteSource + ?Sized> ByteSource for BorrowSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.0.len()
    }

    fn is_seekable(&self) -> bool {
        self.0.is_seekable()
    }

    fn stream_position(&self) -> Option<u64> {
        self.0.stream_position()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.0.as_slice()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.0.read_at(offset, dst)
    }
}

const SOURCE_READ_WINDOW: usize = 64 * 1024;
/// Byte offset of the `interlace` field inside a validated PNG header
/// (`8` sig + `4` len + `4` `"IHDR"` + `4` width + `4` height + `4` depth/color/comp/filter).
#[cfg(feature = "png")]
const PNG_IHDR_INTERLACE_OFFSET: usize = 28;

fn read_at_retry_eintr<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    dst: &mut [u8],
) -> ImgResult<usize> {
    loop {
        match source.read_at(offset, dst) {
            Ok(n) if n > dst.len() => {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::InvalidData,
                    message: format!(
                        "ByteSource::read_at returned {n} bytes for {}-byte buffer",
                        dst.len()
                    ),
                    offset: Some(offset),
                });
            }
            Ok(n) => return Ok(n),
            Err(ImgError::IoError {
                io_kind: IoErrorKind::Interrupted,
                ..
            }) => continue,
            Err(err) => return Err(err),
        }
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "tiff",
    test
))]
fn img_err_to_io(err: &ImgError) -> std::io::Error {
    let kind = match err {
        ImgError::IoError { io_kind, .. } => match io_kind {
            IoErrorKind::UnexpectedEof => std::io::ErrorKind::UnexpectedEof,
            IoErrorKind::NotFound => std::io::ErrorKind::NotFound,
            IoErrorKind::PermissionDenied => std::io::ErrorKind::PermissionDenied,
            IoErrorKind::TimedOut => std::io::ErrorKind::TimedOut,
            IoErrorKind::Interrupted => std::io::ErrorKind::Interrupted,
            IoErrorKind::InvalidData => std::io::ErrorKind::InvalidData,
            IoErrorKind::OutOfMemory => std::io::ErrorKind::OutOfMemory,
            IoErrorKind::NonSeekable => std::io::ErrorKind::Unsupported,
            IoErrorKind::Other => std::io::ErrorKind::Other,
        },
        ImgError::IntegerOverflow { .. } => std::io::ErrorKind::InvalidInput,
        _ => std::io::ErrorKind::Other,
    };
    std::io::Error::new(kind, err.clone())
}

#[cfg(any(feature = "png", feature = "pnm", feature = "qoi", feature = "tiff"))]
#[inline]
fn finish_with_source_error<T>(res: ImgResult<T>, source_err: Option<ImgError>) -> ImgResult<T> {
    if let Some(err) = source_err {
        return Err(err);
    }
    res
}

/// Sequential `std::io::Read` bridge serving an already-fetched `[0..head.len())` prefix
/// (freed once drained) before issuing bounded `read_at` calls to `source`.
#[cfg(any(feature = "png", feature = "pnm", feature = "qoi", test))]
struct PrefixedSourceReader<'a, S: ?Sized> {
    source: &'a S,
    head: Vec<u8>,
    pos: u64,
    last_err: Option<ImgError>,
}

#[cfg(any(feature = "png", feature = "pnm", feature = "qoi", test))]
impl<'a, S: ByteSource + ?Sized> PrefixedSourceReader<'a, S> {
    fn new(source: &'a S, head: Vec<u8>) -> Self {
        Self {
            source,
            head,
            pos: 0,
            last_err: None,
        }
    }

    fn take_error(&mut self) -> Option<ImgError> {
        self.last_err.take()
    }

    fn record_err(&mut self, err: ImgError) -> std::io::Error {
        let io_err = img_err_to_io(&err);
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        io_err
    }

    #[cfg(test)]
    fn buffered_capacity(&self) -> usize {
        self.head.capacity()
    }
}

#[cfg(any(feature = "png", feature = "pnm", feature = "qoi", test))]
impl<S: ByteSource + ?Sized> std::io::Read for PrefixedSourceReader<'_, S> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if let Some(ref err) = self.last_err {
            return Err(img_err_to_io(err));
        }
        if dst.is_empty() {
            return Ok(0);
        }
        if let Ok(head_pos) = usize::try_from(self.pos)
            && head_pos < self.head.len()
        {
            let avail = &self.head[head_pos..];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            if head_pos + n >= self.head.len() {
                self.head = Vec::new();
            }
            return Ok(n);
        }

        let mut want = dst.len().min(SOURCE_READ_WINDOW);
        if let Some(total) = self.source.len() {
            if self.pos >= total {
                return Ok(0);
            }
            want = want.min(usize::try_from(total - self.pos).unwrap_or(usize::MAX));
        }
        match read_at_retry_eintr(self.source, self.pos, &mut dst[..want]) {
            Ok(n) => {
                let Some(next_pos) = self.pos.checked_add(n as u64) else {
                    return Err(self.record_err(ImgError::overflow(
                        "source_read_offset",
                        Some(self.pos),
                        Some(n as u64),
                    )));
                };
                self.pos = next_pos;
                Ok(n)
            }
            Err(err) => Err(self.record_err(err)),
        }
    }
}

#[cfg(any(feature = "tiff", test))]
#[inline]
fn seek_window_cap_for_budget(budget: &ResourceBudget) -> usize {
    if budget.max_live_bytes <= (SOURCE_READ_WINDOW as u64) * 2 {
        4096
    } else {
        SOURCE_READ_WINDOW
    }
}

/// Seekable `std::io::Read + Seek` bridge retaining `[0..head.len())` so header bytes are
/// never re-fetched, plus a single lazily-allocated bounded tail window (`<= 64 KiB`) to
/// coalesce small TIFF IFD/tag reads without blowing `max_range_requests`.
#[cfg(any(feature = "tiff", test))]
struct SeekableSourceReader<'a, S: ?Sized> {
    source: &'a S,
    head: Vec<u8>,
    pos: u64,
    win_buf: Vec<u8>,
    win_start: u64,
    win_len: usize,
    win_cap: usize,
    last_err: Option<ImgError>,
}

#[cfg(any(feature = "tiff", test))]
impl<'a, S: ByteSource + ?Sized> SeekableSourceReader<'a, S> {
    fn new(source: &'a S, head: Vec<u8>, win_cap: usize) -> Self {
        Self {
            source,
            head,
            pos: 0,
            win_buf: Vec::new(),
            win_start: 0,
            win_len: 0,
            win_cap: win_cap.clamp(1, SOURCE_READ_WINDOW),
            last_err: None,
        }
    }

    fn take_error(&mut self) -> Option<ImgError> {
        self.last_err.take()
    }

    fn into_parts(mut self) -> (Vec<u8>, Option<(u64, Vec<u8>)>) {
        let cached = if self.win_len > 0 {
            self.win_buf.truncate(self.win_len);
            Some((self.win_start, self.win_buf))
        } else {
            None
        };
        (self.head, cached)
    }

    fn record_err(&mut self, err: ImgError) -> std::io::Error {
        let io_err = img_err_to_io(&err);
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        io_err
    }

    fn record_seek_bounds_err(&mut self, base: u64, delta: i64) -> std::io::Error {
        let err = if delta < 0 {
            ImgError::IoError {
                io_kind: IoErrorKind::InvalidData,
                message: format!("invalid seek to negative offset from {base} with delta {delta}"),
                offset: Some(base),
            }
        } else {
            ImgError::overflow("source_seek_offset", Some(base), u64::try_from(delta).ok())
        };
        let io_err = std::io::Error::new(std::io::ErrorKind::InvalidInput, err.clone());
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        io_err
    }

    #[cfg(test)]
    fn buffered_capacity(&self) -> usize {
        self.head.capacity() + self.win_buf.capacity()
    }
}

#[cfg(any(feature = "tiff", test))]
impl<S: ByteSource + ?Sized> std::io::Read for SeekableSourceReader<'_, S> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if let Some(ref err) = self.last_err {
            return Err(img_err_to_io(err));
        }
        if dst.is_empty() {
            return Ok(0);
        }
        if let Ok(head_pos) = usize::try_from(self.pos)
            && head_pos < self.head.len()
        {
            let avail = &self.head[head_pos..];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            return Ok(n);
        }
        if self.win_len > 0
            && self.pos >= self.win_start
            && let Ok(rel) = usize::try_from(self.pos - self.win_start)
            && rel < self.win_len
        {
            let avail = &self.win_buf[rel..self.win_len];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            return Ok(n);
        }

        let mut max_avail = SOURCE_READ_WINDOW;
        if let Some(total) = self.source.len() {
            if self.pos >= total {
                return Ok(0);
            }
            max_avail = max_avail.min(usize::try_from(total - self.pos).unwrap_or(usize::MAX));
        }
        if self.win_len > 0 && self.pos < self.win_start {
            max_avail =
                max_avail.min(usize::try_from(self.win_start - self.pos).unwrap_or(usize::MAX));
        }

        if dst.len() >= self.win_cap || dst.len() >= max_avail {
            let want = dst.len().min(max_avail);
            return match read_at_retry_eintr(self.source, self.pos, &mut dst[..want]) {
                Ok(n) => {
                    let Some(next_pos) = self.pos.checked_add(n as u64) else {
                        return Err(self.record_err(ImgError::overflow(
                            "source_read_offset",
                            Some(self.pos),
                            Some(n as u64),
                        )));
                    };
                    self.pos = next_pos;
                    Ok(n)
                }
                Err(err) => Err(self.record_err(err)),
            };
        }

        let want = self.win_cap.min(max_avail);
        if self.win_buf.len() < want {
            if self.win_buf.capacity() < want {
                self.win_buf.reserve_exact(want - self.win_buf.len());
            }
            self.win_buf.resize(want, 0);
        }
        // Invalidate before reading so EOF/error cannot expose partially overwritten bytes.
        self.win_len = 0;
        match read_at_retry_eintr(self.source, self.pos, &mut self.win_buf[..want]) {
            Ok(0) => Ok(0),
            Ok(n) => {
                if self.pos.checked_add(n as u64).is_none() {
                    return Err(self.record_err(ImgError::overflow(
                        "source_read_offset",
                        Some(self.pos),
                        Some(n as u64),
                    )));
                }
                self.win_start = self.pos;
                self.win_len = n;
                let copied = n.min(dst.len());
                dst[..copied].copy_from_slice(&self.win_buf[..copied]);
                self.pos += copied as u64;
                Ok(copied)
            }
            Err(err) => Err(self.record_err(err)),
        }
    }
}

#[cfg(any(feature = "tiff", test))]
impl<S: ByteSource + ?Sized> std::io::Seek for SeekableSourceReader<'_, S> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        if let Some(ref err) = self.last_err {
            return Err(img_err_to_io(err));
        }
        let next = match pos {
            std::io::SeekFrom::Start(offset) => offset,
            std::io::SeekFrom::Current(delta) => match self.pos.checked_add_signed(delta) {
                Some(v) => v,
                None => return Err(self.record_seek_bounds_err(self.pos, delta)),
            },
            std::io::SeekFrom::End(delta) => {
                let Some(total) = self.source.len() else {
                    return Err(self.record_err(ImgError::IoError {
                        io_kind: IoErrorKind::NonSeekable,
                        message: "cannot seek from end of ByteSource with unknown length"
                            .to_owned(),
                        offset: Some(self.pos),
                    }));
                };
                match total.checked_add_signed(delta) {
                    Some(v) => v,
                    None => return Err(self.record_seek_bounds_err(total, delta)),
                }
            }
        };
        self.pos = next;
        Ok(next)
    }
}

/// Reject known-length truncated binary PNM/PAM and QOI payloads before allocating the
/// full output frame buffer.
#[cfg(any(feature = "pnm", feature = "qoi"))]
fn check_known_len_lower_bound(
    format: CodecFormat,
    magic: Option<&[u8]>,
    preflight: &PreflightReport,
    total_len: u64,
) -> ImgResult<()> {
    #[cfg(not(feature = "pnm"))]
    let _ = magic;

    #[cfg(feature = "pnm")]
    if format == CodecFormat::Pnm {
        let min_wire_bytes = match magic {
            Some(b"P5" | b"P6" | b"P7") => Some(preflight.estimated_live_bytes),
            Some(b"P4") => match (preflight.width, preflight.height) {
                (Some(w), Some(h)) => Some(
                    u64::from(w)
                        .div_ceil(8)
                        .checked_mul(u64::from(h))
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "p4_wire_bytes",
                                Some(u64::from(w)),
                                Some(u64::from(h)),
                            )
                        })?,
                ),
                _ => None,
            },
            _ => None,
        };
        if let Some(min_wire) = min_wire_bytes {
            let data_offset = preflight.metadata_bytes;
            let available = total_len.saturating_sub(data_offset);
            if available < min_wire {
                return Err(ImgError::malformed_bounds(
                    "truncated PNM/PAM raster payload",
                    Some(data_offset),
                    min_wire,
                    available,
                ));
            }
        }
    }
    #[cfg(feature = "qoi")]
    if format == CodecFormat::Qoi
        && let (Some(w), Some(h)) = (preflight.width, preflight.height)
    {
        // QOI has a 14-byte header, 8-byte end marker, and QOI_OP_RUN encodes
        // at most 62 pixels per byte.
        const QOI_OVERHEAD_BYTES: u64 = 14 + 8;
        const QOI_MAX_RUN_PIXELS: u64 = 62;
        let pixels = u64::from(w).checked_mul(u64::from(h)).ok_or_else(|| {
            ImgError::overflow(
                "qoi_min_wire_pixels",
                Some(u64::from(w)),
                Some(u64::from(h)),
            )
        })?;
        let min_wire = QOI_OVERHEAD_BYTES + pixels.div_ceil(QOI_MAX_RUN_PIXELS);
        if total_len < min_wire {
            return Err(ImgError::malformed_bounds(
                "truncated QOI stream",
                Some(total_len),
                min_wire,
                total_len,
            ));
        }
    }
    Ok(())
}

#[cfg(any(feature = "png", feature = "pnm", feature = "qoi", feature = "tiff"))]
fn collect_row_decoder<D: RowDecoder>(
    decoder: &mut D,
    format: CodecFormat,
    known_len: Option<u64>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let spec = decoder.spec().clone();
    let capabilities = *decoder.capabilities();
    // Stream decoders open with a header-only live-byte budget (and trailing-IFD TIFFs
    // defer dimensions past the prefix window), so enforce full-frame bounds before alloc.
    budget.check_spec(&spec)?;

    let out_bytes = spec.buffer_bytes()?;
    let out_bytes_u64 = out_bytes as u64;
    let row_bytes = spec.row_bytes()?;

    match format {
        CodecFormat::Png => {
            let total_frame_bytes = out_bytes_u64
                .checked_mul(u64::from(spec.frame_count.max(1)))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "png_total_frame_bytes",
                        Some(out_bytes_u64),
                        Some(u64::from(spec.frame_count)),
                    )
                })?;
            budget.check_alloc_bytes(total_frame_bytes)?;
            let peak_with_scratch = out_bytes_u64
                .checked_add((row_bytes as u64).saturating_mul(4))
                .ok_or_else(|| ImgError::overflow("png_peak_bytes", Some(out_bytes_u64), None))?;
            budget.check_alloc_bytes(peak_with_scratch)?;
            if out_bytes_u64 > 64 * 1024 {
                let upper_compressed = known_len
                    .unwrap_or(budget.max_bytes_read)
                    .min(budget.max_bytes_read)
                    .max(1);
                budget.check_decompressed_ratio(upper_compressed, out_bytes_u64)?;
            }
        }
        CodecFormat::Tiff => {
            // TiffStripDecoder retains one decoded strip buffer while filling `out`.
            let peak_with_strip = out_bytes_u64
                .checked_add(capabilities.min_working_set_bytes)
                .ok_or_else(|| {
                    ImgError::overflow(
                        "tiff_stream_peak_bytes",
                        Some(out_bytes_u64),
                        Some(capabilities.min_working_set_bytes),
                    )
                })?;
            budget.check_alloc_bytes(peak_with_strip)?;
        }
        _ => {}
    }

    let mut out = vec![0u8; out_bytes];
    for y in 0..spec.height {
        let start = (y as usize) * row_bytes;
        let end = start + row_bytes;
        if !decoder.read_next_row(&mut out[start..end])? {
            return Err(ImgError::malformed_bounds(
                "streaming decoder ended before expected image height",
                Some(decoder.bytes_read()),
                u64::from(spec.height),
                u64::from(y),
            ));
        }
    }
    decoder.finish()?;
    DecodedImage::new(spec, capabilities, out)
}

fn read_source_bounded_from<S: ByteSource + ?Sized>(
    source: &MeteredSource<BorrowSource<'_, S>>,
    budget: &ResourceBudget,
    out: Vec<u8>,
) -> ImgResult<Vec<u8>> {
    read_source_bounded_from_cached(source, budget, out, None)
}

fn read_source_bounded_from_cached<S: ByteSource + ?Sized>(
    source: &MeteredSource<BorrowSource<'_, S>>,
    budget: &ResourceBudget,
    mut out: Vec<u8>,
    cached_win: Option<(u64, Vec<u8>)>,
) -> ImgResult<Vec<u8>> {
    let max_read = usize::try_from(budget.max_bytes_read).unwrap_or(usize::MAX);
    let known_len = source.len();
    if let Some(len) = known_len {
        budget.check_bytes_read(len)?;
        let cap = usize::try_from(len)
            .map_err(|_| ImgError::overflow("source_len_usize", Some(len), None))?;
        if cap > out.len() {
            out.reserve(cap - out.len());
        }
    }

    let mut offset = out.len() as u64;
    let mut chunk = vec![0u8; SOURCE_READ_WINDOW];
    loop {
        if let Some(total) = known_len
            && offset >= total
        {
            break;
        }
        if let Some((win_start, ref win_bytes)) = cached_win
            && offset >= win_start
            && let Ok(rel) = usize::try_from(offset - win_start)
            && rel < win_bytes.len()
        {
            let mut take = win_bytes.len() - rel;
            if let Some(total) = known_len {
                take = take.min(usize::try_from(total - offset).unwrap_or(usize::MAX));
            }
            if out.len().saturating_add(take) > max_read {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::BytesRead,
                    budget.max_bytes_read,
                    out.len().saturating_add(take) as u64,
                ));
            }
            out.extend_from_slice(&win_bytes[rel..rel + take]);
            offset = offset.saturating_add(take as u64);
            continue;
        }

        let mut want = chunk.len();
        if let Some(total) = known_len {
            want = want.min(usize::try_from(total - offset).unwrap_or(usize::MAX));
        }
        if let Some((win_start, ref win_bytes)) = cached_win
            && !win_bytes.is_empty()
            && offset < win_start
        {
            want = want.min(usize::try_from(win_start - offset).unwrap_or(usize::MAX));
        }
        let n = read_at_retry_eintr(source, offset, &mut chunk[..want])?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_read {
            return Err(ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                budget.max_bytes_read,
                out.len().saturating_add(n) as u64,
            ));
        }
        out.extend_from_slice(&chunk[..n]);
        offset = offset.saturating_add(n as u64);
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::Mutex;

    struct RecordingSource {
        data: Vec<u8>,
        known_len: bool,
        seekable: bool,
        max_chunk: usize,
        calls: Mutex<Vec<(u64, usize, usize)>>,
        eintr_once_at: Mutex<Option<u64>>,
        fail_at: Option<(u64, ImgError)>,
        overreport: bool,
    }

    impl RecordingSource {
        fn new(data: Vec<u8>, known_len: bool, seekable: bool, max_chunk: usize) -> Self {
            Self {
                data,
                known_len,
                seekable,
                max_chunk,
                calls: Mutex::new(Vec::new()),
                eintr_once_at: Mutex::new(None),
                fail_at: None,
                overreport: false,
            }
        }

        fn calls(&self) -> Vec<(u64, usize, usize)> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl ByteSource for RecordingSource {
        fn len(&self) -> Option<u64> {
            self.known_len.then_some(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            self.seekable
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
            if self.overreport {
                return Ok(dst.len() + 1);
            }
            {
                let mut eintr = self.eintr_once_at.lock().unwrap();
                if eintr.is_some_and(|at| offset >= at) {
                    *eintr = None;
                    return Err(ImgError::IoError {
                        io_kind: IoErrorKind::Interrupted,
                        message: "synthetic EINTR".to_owned(),
                        offset: Some(offset),
                    });
                }
            }
            if let Some((at, ref err)) = self.fail_at
                && offset >= at
            {
                return Err(err.clone());
            }
            let Ok(start) = usize::try_from(offset) else {
                self.calls.lock().unwrap().push((offset, dst.len(), 0));
                return Ok(0);
            };
            if start >= self.data.len() || dst.is_empty() {
                self.calls.lock().unwrap().push((offset, dst.len(), 0));
                return Ok(0);
            }
            let n = (self.data.len() - start).min(dst.len()).min(self.max_chunk);
            dst[..n].copy_from_slice(&self.data[start..start + n]);
            self.calls.lock().unwrap().push((offset, dst.len(), n));
            Ok(n)
        }
    }

    #[test]
    fn prefixed_reader_drains_and_frees_head_handles_short_reads_eintr_and_eof() {
        let data: Vec<u8> = (0..200_000usize)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let head_len = SOURCE_READ_WINDOW;
        let src = RecordingSource::new(data.clone(), true, false, 17_000);
        *src.eintr_once_at.lock().unwrap() = Some(head_len as u64);

        let budget = ResourceBudget {
            max_bytes_read: data.len() as u64,
            ..ResourceBudget::default()
        };
        let metered = MeteredSource::with_budget(BorrowSource(&src), budget);
        let mut head = vec![0u8; head_len];
        metered.read_exact_at(0, &mut head).unwrap();
        let head_calls = src.calls().len();

        let mut reader = PrefixedSourceReader::new(&metered, head);
        assert_eq!(reader.buffered_capacity(), head_len);
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        assert_eq!(src.calls().len(), head_calls);

        // Read across the head/tail boundary via read_exact.
        let mut first = vec![0u8; head_len - 10];
        reader.read_exact(&mut first).unwrap();
        assert_eq!(&first[..], &data[..head_len - 10]);
        assert_eq!(src.calls().len(), head_calls);

        let mut span = vec![0u8; 25];
        reader.read_exact(&mut span).unwrap();
        assert_eq!(&span[..], &data[head_len - 10..head_len + 15]);
        assert_eq!(reader.buffered_capacity(), 0, "head freed once drained");

        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(&rest[..], &data[head_len + 15..]);
        assert!(reader.take_error().is_none());

        // Past-EOF read on known-length source issues zero extra range requests.
        let calls_after = src.calls();
        let mut probe = [0u8; 8];
        assert_eq!(reader.read(&mut probe).unwrap(), 0);
        assert_eq!(src.calls().len(), calls_after.len());

        // Zero tail calls touch [0..head_len), and telemetry matches exact source reads.
        for &(off, req, _) in &calls_after[head_calls..] {
            assert!(off >= head_len as u64, "duplicate head read at {off}");
            assert!(req <= SOURCE_READ_WINDOW);
        }
        let snap = metered.meter().snapshot();
        assert_eq!(snap.bytes_read, data.len() as u64);
        assert_eq!(snap.range_requests, calls_after.len() as u64);
    }

    #[test]
    fn seekable_reader_seeks_across_head_tail_window_and_preserves_errors() {
        let data: Vec<u8> = (0..180_000usize)
            .map(|i| ((i * 13 + 5) & 0xFF) as u8)
            .collect();
        let head_len = SOURCE_READ_WINDOW;
        let src = RecordingSource::new(data.clone(), true, true, usize::MAX);
        let budget = ResourceBudget::default();
        let metered = MeteredSource::with_budget(BorrowSource(&src), budget.clone());
        let mut head = vec![0u8; head_len];
        metered.read_exact_at(0, &mut head).unwrap();

        assert_eq!(seek_window_cap_for_budget(&budget), SOURCE_READ_WINDOW);
        let tight = ResourceBudget {
            max_live_bytes: 128 * 1024,
            ..ResourceBudget::default()
        };
        assert_eq!(seek_window_cap_for_budget(&tight), 4096);

        let mut reader = SeekableSourceReader::new(&metered, head, 4096);
        assert_eq!(reader.buffered_capacity(), head_len);
        assert_eq!(reader.read(&mut []).unwrap(), 0);

        // SeekFrom::End into trailing 200 bytes; many tiny reads coalesce into 1 request.
        let tail_pos = reader.seek(SeekFrom::End(-200)).unwrap();
        assert_eq!(tail_pos, (data.len() - 200) as u64);
        for i in 0..50usize {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).unwrap();
            let off = data.len() - 200 + i * 4;
            assert_eq!(&b[..], &data[off..off + 4]);
        }
        assert_eq!(src.calls().len(), 2); // 1 head + 1 trailing window
        assert!(reader.buffered_capacity() <= head_len + 4096);

        // Reading 10 bytes straddling right before the cached tail window does not evict it.
        reader.seek(SeekFrom::Current(-204)).unwrap();
        let mut straddle = [0u8; 10];
        reader.read_exact(&mut straddle).unwrap();
        assert_eq!(&straddle[..], &data[data.len() - 204..data.len() - 194]);
        assert_eq!(src.calls().len(), 3);
        assert_eq!(src.calls()[2], ((data.len() - 204) as u64, 4, 4));

        // SeekFrom::Start back into head and read spanning head -> tail.
        reader
            .seek(SeekFrom::Start((head_len - 16) as u64))
            .unwrap();
        let mut span = [0u8; 32];
        reader.read_exact(&mut span).unwrap();
        assert_eq!(&span[..], &data[head_len - 16..head_len + 16]);
        assert_eq!(reader.seek(SeekFrom::Start(0)).unwrap(), 0);
        let mut hdr = [0u8; 8];
        reader.read_exact(&mut hdr).unwrap();
        assert_eq!(&hdr[..], &data[..8]);

        // Seek past EOF returns Ok(0) on read without issuing a request.
        let before_eof = src.calls().len();
        reader.seek(SeekFrom::End(64)).unwrap();
        assert_eq!(reader.read(&mut hdr).unwrap(), 0);
        assert_eq!(src.calls().len(), before_eof);

        // Negative seek and u64 overflow seek preserve typed ImgError and leave pos intact.
        reader.seek(SeekFrom::Start(10)).unwrap();
        assert_eq!(
            reader.seek(SeekFrom::Current(-11)).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(matches!(
            reader.take_error(),
            Some(ImgError::IoError {
                io_kind: IoErrorKind::InvalidData,
                offset: Some(10),
                ..
            })
        ));
        assert_eq!(reader.stream_position().unwrap(), 10);

        reader.seek(SeekFrom::Start(u64::MAX - 2)).unwrap();
        assert_eq!(
            reader.seek(SeekFrom::Current(5)).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(matches!(
            reader.take_error(),
            Some(ImgError::IntegerOverflow {
                operation: "source_seek_offset",
                ..
            })
        ));

        // Every post-head call stayed strictly >= head_len.
        for &(off, _, _) in &src.calls()[1..] {
            assert!(off >= head_len as u64, "duplicate head read at {off}");
        }

        // into_parts + read_source_bounded_from_cached reconstructs full payload without
        // re-fetching head or the cached tail window.
        let (head_out, cached) = reader.into_parts();
        let (cached_start, cached_len) = cached
            .as_ref()
            .map(|(s, b)| (*s, b.len() as u64))
            .expect("tail window cached");
        let calls_before_fb = src.calls().len();
        let full = read_source_bounded_from_cached(&metered, &budget, head_out, cached).unwrap();
        assert_eq!(full, data);
        for &(off, _, ret) in &src.calls()[calls_before_fb..] {
            assert!(off >= head_len as u64);
            let end = off + ret as u64;
            assert!(
                end <= cached_start || off >= cached_start + cached_len,
                "fallback overlapped cached window: [{off}, {end}) vs [{cached_start}, {})",
                cached_start + cached_len
            );
        }

        // Unknown-length SeekFrom::End reports NonSeekable.
        let unk = RecordingSource::new(data.clone(), false, true, usize::MAX);
        let mut unk_reader = SeekableSourceReader::new(&unk, data[..16].to_vec(), 4096);
        assert_eq!(
            unk_reader.seek(SeekFrom::End(-4)).unwrap_err().kind(),
            std::io::ErrorKind::Unsupported
        );
        assert!(matches!(
            unk_reader.take_error(),
            Some(ImgError::IoError {
                io_kind: IoErrorKind::NonSeekable,
                ..
            })
        ));

        // Over-reporting ByteSource fails closed without panicking.
        let mut bad = RecordingSource::new(vec![0u8; 32], true, false, usize::MAX);
        bad.overreport = true;
        let mut bad_reader = PrefixedSourceReader::new(&bad, Vec::new());
        let mut buf = [0u8; 8];
        assert!(bad_reader.read(&mut buf).is_err());
        assert!(matches!(
            bad_reader.take_error(),
            Some(ImgError::IoError {
                io_kind: IoErrorKind::InvalidData,
                offset: Some(0),
                ..
            })
        ));

        // Latched read_at error blocks subsequent reads/seeks and preserves the exact ImgError.
        let injected = ImgError::IoError {
            io_kind: IoErrorKind::TimedOut,
            message: "range timeout".to_owned(),
            offset: Some(16),
        };
        let mut failing = RecordingSource::new(vec![1u8; 64], true, true, usize::MAX);
        failing.fail_at = Some((16, injected.clone()));
        let mut fail_reader = SeekableSourceReader::new(&failing, vec![1u8; 16], 16);
        fail_reader.seek(SeekFrom::Start(16)).unwrap();
        assert_eq!(
            fail_reader.read(&mut buf).unwrap_err().kind(),
            std::io::ErrorKind::TimedOut
        );
        assert_eq!(
            fail_reader.seek(SeekFrom::Start(0)).unwrap_err().kind(),
            std::io::ErrorKind::TimedOut
        );
        assert_eq!(fail_reader.take_error(), Some(injected));
    }
}
