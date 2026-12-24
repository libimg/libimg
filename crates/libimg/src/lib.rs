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

pub use libimg_codec as codec;
pub use libimg_core as core;
pub use libimg_hal as hal;
pub use libimg_io as io;
pub use libimg_ir as ir;
pub use libimg_ops as ops;
pub use libimg_raw as raw;
pub use libimg_store as store;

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
pub use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, PreflightReport, check_container_prefix_preflight,
    check_container_preflight, check_source_preflight, decode_auto, encode_format,
    register_builtin_codecs, sniff_container,
};
#[cfg(feature = "gif")]
pub use libimg_codec::{
    GifDecodedFrame, GifDisposal, GifFrameInput, decode_gif, decode_gif_frames, encode_gif,
    encode_gif_frames,
};
#[cfg(feature = "pnm")]
pub use libimg_codec::{PnmKind, decode_pnm, encode_pam, encode_pnm};
#[cfg(feature = "raw")]
pub use libimg_codec::{RawPackFormat, RawUnpackParams, pack_raw_bayer, unpack_raw_bayer};
#[cfg(feature = "dng")]
pub use libimg_codec::{decode_dng, develop_dng, encode_dng};
#[cfg(feature = "exr")]
pub use libimg_codec::{decode_exr, encode_exr};
#[cfg(feature = "png")]
pub use libimg_codec::{decode_png, encode_png};
#[cfg(feature = "qoi")]
pub use libimg_codec::{decode_qoi, encode_qoi};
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

    /// Probe container magic via the registered [`CodecRegistry`], run `B1–B10` preflight,
    /// and decode bytes under `self.budget`.
    pub fn decode_bytes(&self, src: &[u8]) -> ImgResult<DecodedImage> {
        let report = check_container_preflight(src, &self.budget)?;
        if report.container == ContainerKind::Tiff {
            #[cfg(feature = "dng")]
            if libimg_raw::looks_like_dng(src)
                && self.codecs.get("dng").is_some_and(|info| info.can_decode)
            {
                return self.decode_bytes_as(src, CodecFormat::Dng);
            }
            if self.codecs.get("tiff").is_some_and(|info| info.can_decode) {
                return self.decode_bytes_as(src, CodecFormat::Tiff);
            }
        }
        let probed = self.codecs.probe_bytes(src);
        for info in probed {
            if info.can_decode
                && let Some(fmt) = CodecFormat::from_id(&info.id)
                && fmt != CodecFormat::Raw
            {
                return self.decode_bytes_as(src, fmt);
            }
        }
        Err(ImgError::unsupported(
            "no registered enabled decoder matched input bytes",
            None,
        ))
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
    /// running bounded preflight before reading the full payload and returning I/O telemetry.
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
            let n = metered.read_at(head_filled as u64, &mut head[head_filled..])?;
            if n == 0 {
                break;
            }
            head_filled += n;
        }
        head.truncate(head_filled);
        let is_complete =
            head_filled < window_cap || source.len().is_some_and(|n| (head_filled as u64) >= n);
        let _preflight = check_container_prefix_preflight(&head, is_complete, &self.budget)?;

        let full = if is_complete {
            head
        } else {
            read_source_bounded_from(&metered, &self.budget, head)?
        };
        let decoded = self.decode_bytes(&full)?;
        Ok((decoded, metered.meter().snapshot()))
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
        let mut rgba = image.to_rgba_f32()?;
        let mut view = ImageViewF32Mut::new(image.spec.width, image.spec.height, &mut rgba)?;
        let stats = self
            .backend
            .execute_opchain_f32(&mut view, mask, &compiled, executor)?;
        let out = DecodedImage::from_rgba_f32(image.spec.clone(), image.capabilities, &rgba)?;
        Ok((out, stats))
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
                    let mut rgba = tile_data_to_rgba_f32(base, layout, bit_depth)?;
                    tile_stats = self.backend.process_standalone_tile(
                        tx,
                        ty,
                        mask,
                        &compiled,
                        &mut rgba,
                        tile_w as usize,
                    )?;
                    rgba_f32_to_tile_data(&rgba, layout, sample_type, bit_depth)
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

fn read_source_bounded_from<S: ByteSource + ?Sized>(
    source: &MeteredSource<BorrowSource<'_, S>>,
    budget: &ResourceBudget,
    mut out: Vec<u8>,
) -> ImgResult<Vec<u8>> {
    let max_read = usize::try_from(budget.max_bytes_read).unwrap_or(usize::MAX);
    if let Some(len) = source.len() {
        budget.check_bytes_read(len)?;
        let cap = usize::try_from(len)
            .map_err(|_| ImgError::overflow("source_len_usize", Some(len), None))?;
        if cap > out.capacity() {
            out.reserve(cap - out.capacity());
        }
    }

    let mut offset = out.len() as u64;
    let mut chunk = vec![0u8; 64 * 1024];
    loop {
        let n = source.read_at(offset, &mut chunk)?;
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
        (TileData::U8(s), ChannelLayout::Rgb) => Ok(s
            .chunks_exact(3)
            .map(|c| {
                [
                    f32::from(c[0]) / 255.0,
                    f32::from(c[1]) / 255.0,
                    f32::from(c[2]) / 255.0,
                    1.0,
                ]
            })
            .collect()),
        (TileData::U8(s), ChannelLayout::Rgba) => Ok(s
            .chunks_exact(4)
            .map(|c| {
                [
                    f32::from(c[0]) / 255.0,
                    f32::from(c[1]) / 255.0,
                    f32::from(c[2]) / 255.0,
                    f32::from(c[3]) / 255.0,
                ]
            })
            .collect()),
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
            let mut v = Vec::with_capacity(rgba.len() * 3);
            for p in rgba {
                v.push(q8(p[0]));
                v.push(q8(p[1]));
                v.push(q8(p[2]));
            }
            Ok(TileData::from_u8(v))
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            let mut v = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                v.push(q8(p[0]));
                v.push(q8(p[1]));
                v.push(q8(p[2]));
                v.push(q8(p[3]));
            }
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
