#![forbid(unsafe_code)]

//! Safe, portable, budget-enforced image **read / write / manipulate** library.
//!
//! `libimg` is the `#![forbid(unsafe_code)]` top-level facade over the `libimg-*` workspace.
//! Every decode, probe, and pipeline validates untrusted inputs against a [`ResourceBudget`]
//! (covering adversarial bomb classes `B1–B10`) before allocating pixel buffers.
//!
//! - **Benchmark telemetry:** <https://libimg.github.io/libimg/bench/>
//! - **Repository & full API guide:** <https://github.com/libimg/libimg> (`docs/api.md`)
//!
//! # API Surface (Layers 1–3)
//!
//! Start at **Layer 1** for everyday image work; drop down to **Layer 2** for shared budgets,
//! bounded-memory streaming, parallelism, or GPU execution; use **Layer 3** when you need direct
//! access to a specific sub-crate seam.
//!
//! ## Layer 1 — Core I/O, [`DecodedImage`] & [`Pipeline`]
//!
//! | Capability | Entrypoints |
//! |---|---|
#![cfg_attr(
    not(target_arch = "wasm32"),
    doc = "| File I/O (native, non-`wasm32`) | [`open`], [`open_with`], [`save`], [`save_as`] (streams via [`FileSource`]) |"
)]
#![cfg_attr(
    target_arch = "wasm32",
    doc = "| File I/O (native, non-`wasm32`) | `open`, `open_with`, `save`, `save_as` (disabled on `wasm32`) |"
)]
//! | Memory & source I/O | [`decode_bytes`], [`decode_source`], [`encode_bytes`] |
//! | Zero-pixel header probe | [`probe`], [`probe_source`] → [`PreflightReport`] |
//! | Format detection | [`CodecFormat::from_extension`], [`CodecFormat::from_path`], [`CodecFormat::from_id`] |
//! | Image inspection | [`DecodedImage`] (`width`, `height`, `dimensions`, `pixel_format`, `sample_type`, `channel_layout`, `bit_depth`, `is_planar`, `frame_count`, `as_bytes`, `spec`, `capabilities`) |
//! | Fluent editing | [`Pipeline`], [`ImagePipelineExt`] (`img.pipeline()`), [`PipelineStats`] |
//!
//! ### Quickstart: in-memory encode, probe, decode & fluent pipeline
//!
//! ```
//! use libimg::{
//!     BorderMode, DecodeCapabilities, DecodedImage, ImagePipelineExt, ImageSpec, PixelFormat,
//! };
//!
//! let spec = ImageSpec::new(16, 12, PixelFormat::RGBA8)?;
//! let img = DecodedImage::new(spec, DecodeCapabilities::default(), vec![100u8; 16 * 12 * 4])?;
//! assert_eq!(img.dimensions(), (16, 12));
//! assert_eq!(img.pixel_format(), PixelFormat::RGBA8);
//!
//! // Consecutive pointwise ops fuse into one OpChain pass; spatial ops run in order in f32.
//! let (edited, stats) = img
//!     .pipeline()
//!     .srgb_to_linear()
//!     .exposure(0.5)
//!     .white_balance([1.05, 1.0, 0.95])
//!     .linear_to_srgb()
//!     .gaussian_blur(1.0)
//!     .border(BorderMode::Reflect)
//!     .crop(2, 2, 12, 8)
//!     .clamp(0.0, 1.0)
//!     .run_with_stats()?;
//!
//! assert_eq!(edited.dimensions(), (12, 8));
//! assert_eq!(stats.pointwise_passes, 2);
//! assert_eq!(stats.spatial_passes, 2);
//!
//! # #[cfg(feature = "png")]
//! # {
//! let png = libimg::encode_bytes(&edited, libimg::CodecFormat::Png)?;
//! let report = libimg::probe(&png)?;
//! assert_eq!((report.width, report.height), (Some(12), Some(8)));
//! let roundtrip = libimg::decode_bytes(&png)?;
//! assert_eq!(roundtrip.as_bytes(), edited.as_bytes());
//! # }
//! # Ok::<(), libimg::ImgError>(())
//! ```
//!
//! ### Quickstart: budgeted file `open` / `save` (native)
//!
//! ```
//! # #[cfg(all(feature = "png", not(target_arch = "wasm32")))]
//! # {
//! use libimg::{DecodeCapabilities, DecodedImage, ImageSpec, PixelFormat, ResourceBudget};
//!
//! let dir = tempfile::tempdir().map_err(libimg::ImgError::from)?;
//! let path = dir.path().join("sample.png");
//! let img = DecodedImage::new(
//!     ImageSpec::new(8, 8, PixelFormat::RGBA8)?,
//!     DecodeCapabilities::default(),
//!     vec![200u8; 8 * 8 * 4],
//! )?;
//!
//! libimg::save(&img, &path)?;
//! let loaded = libimg::open_with(&path, ResourceBudget::strict())?;
//! assert_eq!(loaded.dimensions(), (8, 8));
//! # }
//! # Ok::<(), libimg::ImgError>(())
//! ```
//!
//! ## Layer 2 — Budgeted [`ImgContext`], Streaming & Backends
//!
//! | Capability | Entrypoints |
//! |---|---|
//! | Shared context & budgets | [`ImgContext`], [`ResourceBudget`] (`default`, `strict`, `clamped_for_wasm32`), [`ImgError`], [`BudgetKind`] |
//! | Context pipelines | [`ImgContext::pipeline`], [`ImgContext::execute_masked_pipeline`], [`ImgContext::execute_spatial_pipeline`], [`ImgContext::execute_store_masked_pipeline`] |
//! | Sparse masks | [`Mask`], [`MaskBuilder`], [`AlphaPrecision`], [`RectU32`], [`TileState`] |
//! | Bounded-memory streaming | [`stream`], [`StreamPipeline`], [`StreamPipelineConfig`], [`StreamSpatial`], [`StreamReport`], [`execute_stream_pipeline`], [`execute_stream_to_format`] |
//! | Executors & acceleration | [`TileExecutor`], [`SequentialExecutor`], `RayonExecutor` (`feature = "parallel"`), [`ImgContext::with_simd_enabled`] (`feature = "simd"`), `WgpuBackend` (`feature = "wgpu"`) |
#![cfg_attr(
    not(target_arch = "wasm32"),
    doc = "| Runtime codec plugins | [`CodecPlugin`], [`ImgContext::register_codec_plugin`], [`ImgContext::unregister_codec`], [`ImgContext::decode_bytes_as_id`], [`ImgContext::encode_bytes_as_id`], [`SubprocessCodecPlugin`], [`PluginManifest`], [`PluginLimits`] |"
)]
#![cfg_attr(
    target_arch = "wasm32",
    doc = "| Runtime codec plugins | [`CodecPlugin`], [`ImgContext::register_codec_plugin`], [`ImgContext::unregister_codec`], [`ImgContext::decode_bytes_as_id`], [`ImgContext::encode_bytes_as_id`] (`SubprocessCodecPlugin` is non-`wasm32`) |"
)]
//!
//! ```
//! use libimg::ir::from_rect;
//! use libimg::{
//!     AlphaPrecision, DecodeCapabilities, DecodedImage, ImageSpec, ImgContext, PixelFormat,
//!     RectU32, ResourceBudget,
//! };
//!
//! let ctx = ImgContext::new(ResourceBudget::strict())?;
//! let img = DecodedImage::new(
//!     ImageSpec::new(128, 64, PixelFormat::RGBA8)?,
//!     DecodeCapabilities::default(),
//!     vec![80u8; 128 * 64 * 4],
//! )?;
//! let mask = from_rect((128, 64), RectU32::new(0, 0, 64, 64)?, AlphaPrecision::U8, ctx.budget())?;
//!
//! let (_out, stats) = ctx.pipeline(&img).exposure(1.0).mask(&mask).run_with_stats()?;
//! assert_eq!(stats.cpu.tiles_full, 1);
//! assert_eq!(stats.cpu.tiles_empty_skipped, 1);
//! # Ok::<(), libimg::ImgError>(())
//! ```
//!
//! ## Layer 3 — Sub-Crate Seams
//!
//! Every workspace building block is re-exported directly as a module (and key types remain
//! re-exported at the crate root for compatibility):
//!
//! - [`core`] (`libimg-core`): [`ImageSpec`], [`PixelFormat`], [`ColorInfo`], [`ResourceBudget`], [`ImgError`], [`CodecRegistry`], [`OpRegistry`]
//! - [`io`] (`libimg-io`): [`ByteSource`], [`SliceSource`], [`MemorySource`], [`StreamSource`], `FileSource` (non-`wasm32`), [`MeteredSource`], [`IoMeter`], [`RangeCoalescer`], [`SafeCursor`], [`CycleGuard`]
//! - [`codec`] (`libimg-codec`): `B1–B10` preflight, 19 built-in codec families (`PNG`, `JPEG`, `PNM`/`PAM`, `QOI`, `TIFF`, `WebP`, `OpenEXR`, `GIF`, `DNG`, `BMP`, `TGA`, `HDR`, `ICO`, `AVIF`, `farbfeld`, `DDS`, `PSD`/`PSB` decode-only, `JXL` Modular + lossy VarDCT/XYB + `want_icc` behind `feature = "jxl"`, camera `RAW` & packed Bayer), [`RowDecoder`], [`StreamSink`]
//! - [`raw`] (`libimg-raw`): Bayer/X-Trans RAW unpacking, camera TOML profiles, DNG 1.4/1.7 read/write, DNG `OpcodeList1/2/3`, dual-illuminant DCP/LCP, vendor camera RAW (`CR2`/`CR3`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`) decoding, demosaicing (incl. RCD and X-Trans 6×6), and SmartRAW ISP
//! - [`ops`] (`libimg-ops`): [`Op`], [`SpatialOp`], [`BorderMode`], [`Lut1D`], [`PorterDuff`], [`OpKind`]
//! - [`ir`] (`libimg-ir`): 4-state `64×64` sparse [`Mask`], mask algebra, [`OpChain`], [`CompiledOpChain`], [`DagGraph`], [`DagPlan`]
//! - [`store`] (`libimg-store`): 64-bit tile-epoch [`ImageStore`], 4-tier [`StorePool`], [`IdleSyncPolicy`], [`RepKind`]
//! - [`hal`] (`libimg-hal`): [`CpuBackend`], [`CpuCapabilities`], [`SimdLevel`], [`ExecutionStats`], [`SequentialExecutor`], optional `RayonExecutor`
//! - `wgpu` (`libimg-wgpu`, `feature = "wgpu"`): GPU-resident WebGPU/Vulkan/Metal/DX12 compute backend (`WgpuBackend`, `GpuStage`, `GpuTransferStats`)
//!
//! # Cargo Features
//!
//! - `default`: enables all 18 codec families plus baseline JPEG encoding (`png`, `jpeg`,
//!   `jpeg_encode`, `pnm`, `qoi`, `raw`, `tiff`, `webp`, `exr`, `gif`, `dng`, `bmp`, `tga`,
//!   `hdr`, `ico`, `avif`, `farbfeld`, `dds`, `psd`). `jpeg_encode` implies `jpeg`; `ico` implies
//!   `bmp` and `png`.
//! - `parallel`: enables bounded multi-threaded `RayonExecutor` via `libimg-hal/parallel`.
//! - `simd`: compiles opt-in isolated `libimg-simd` kernels (still off by default at runtime until
//!   [`ImgContext::with_simd_enabled`] or [`StreamPipeline::with_simd_enabled`] is called).
//! - `wgpu`: enables the `libimg-wgpu` compute backend and `Pipeline::wgpu`.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

mod context;
pub mod pipeline;
#[cfg(not(target_arch = "wasm32"))]
pub mod plugin;
mod source;
pub mod stream;

pub use context::ImgContext;
#[doc(inline)]
pub use pipeline::{ImagePipelineExt, Pipeline, PipelineStats};
#[cfg(not(target_arch = "wasm32"))]
pub use plugin::{PluginLimits, PluginManifest, SubprocessCodecPlugin};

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

pub use libimg_codec::stream::{
    NullStreamSink, RowDecoder, SharedBuffer, StreamEncoderSink, StreamSink,
};
pub use stream::{
    DEFAULT_STREAM_STRIP_ROWS, StreamPipeline, StreamPipelineConfig, StreamReport, StreamSpatial,
    execute_stream_pipeline, execute_stream_to_format,
};

#[cfg(feature = "psd")]
pub use libimg_codec::decode_psd;
#[cfg(feature = "avif")]
pub use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, decode_avif, decode_avif_frames, encode_avif,
    encode_avif_frames, encode_avif_frames_with_options, encode_avif_with_budget,
    encode_avif_with_gain_map, encode_avif_with_options,
};
pub use libimg_codec::{
    CodecCapabilities, CodecDescriptor, CodecFormat, CodecPlugin, ContainerKind, DecodedImage,
    EncodePixelPolicy, FORMAT_DESCRIPTORS, FrameBlend, FrameDisposal, GainMap, GainMapImageFormat,
    GainMapKind, ImageBufferSink, ImageFrame, ImageSequence, Iso21496Channel, Iso21496Metadata,
    LoopCount, PreflightReport, RowSink, StreamSinkAdapter, TileRect, TileSink,
    build_minimal_exif_orientation, check_container_prefix_preflight, check_container_preflight,
    check_source_preflight, decode_auto, decode_frames, decode_frames_source, decode_rows_into,
    encode_format, encode_format_with_budget, encode_frames, encode_frames_with_budget,
    encode_slice_with_budget, is_avif_brand, parse_exif_orientation, parse_iso_21496_1,
    register_builtin_codecs, resolve_container_format, sequence_format_for_container,
    set_exif_orientation, sniff_container, strip_exif_prefix, unwrap_heif_exif,
    validate_plugin_image, validate_plugin_preflight,
};
#[cfg(feature = "exr")]
pub use libimg_codec::{
    ExrCompression, ExrEncodeOptions, decode_exr, encode_exr, encode_exr_with_options,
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
#[cfg(feature = "jpeg")]
pub use libimg_codec::{
    JPEG_ICC_MAX_CHUNK_BYTES, JPEG_ICC_MAX_TOTAL_BYTES, JpegMetadata, decode_jpeg, embed_jpeg_icc,
    embed_jpeg_metadata,
};
#[cfg(feature = "jpeg_encode")]
pub use libimg_codec::{
    JpegEncodeOptions, JpegSubsampling, encode_jpeg, encode_jpeg_with_budget,
    encode_jpeg_with_options,
};
#[cfg(feature = "pnm")]
pub use libimg_codec::{PnmKind, decode_pnm, encode_pam, encode_pnm};
#[cfg(feature = "raw")]
pub use libimg_codec::{
    RawPackFormat, RawUnpackParams, decode_camera_raw, decode_camera_raw_with_profile,
    decode_camera_raw_with_registry, develop_camera_raw, pack_raw_bayer, unpack_raw_bayer,
};
#[cfg(feature = "tiff")]
pub use libimg_codec::{
    TiffCompression, TiffEncodeOptions, decode_tiff, decode_tiff_frames, decode_tiff_pages,
    encode_tiff, encode_tiff_frames, encode_tiff_frames_with_options, encode_tiff_pages,
    encode_tiff_pages_with_options, encode_tiff_with_options,
};
#[cfg(feature = "bmp")]
pub use libimg_codec::{decode_bmp, encode_bmp};
#[cfg(feature = "dds")]
pub use libimg_codec::{decode_dds, encode_dds};
#[cfg(feature = "dng")]
pub use libimg_codec::{decode_dng, develop_dng, encode_dng};
#[cfg(feature = "farbfeld")]
pub use libimg_codec::{decode_farbfeld, encode_farbfeld};
#[cfg(feature = "hdr")]
pub use libimg_codec::{decode_hdr, encode_hdr};
#[cfg(feature = "jxl")]
pub use libimg_codec::{decode_jxl, encode_jxl, encode_jxl_with_budget};
#[cfg(feature = "png")]
pub use libimg_codec::{decode_png, decode_png_frames, encode_png, encode_png_frames};
#[cfg(feature = "qoi")]
pub use libimg_codec::{decode_qoi, encode_qoi};
#[cfg(feature = "tga")]
pub use libimg_codec::{decode_tga, encode_tga};
#[cfg(feature = "webp")]
pub use libimg_codec::{decode_webp, decode_webp_frames, encode_webp, encode_webp_frames};
pub use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, BudgetTracker, CANONICAL_TILE_EDGE, CfaPattern, ChannelLayout,
    Cicp, CodecInfo, CodecOrigin, CodecRegistry, ColorInfo, DecodeCapabilities, FormatProbe,
    ImageSpec, ImgError, ImgResult, OpDescriptor, OpRegistry, Orientation, PixelFormat, Primaries,
    ResourceBudget, SampleType, SeekTier, TileGridSpec, TransferFn,
};
#[cfg(feature = "parallel")]
pub use libimg_hal::RayonExecutor;
pub use libimg_hal::{
    CpuBackend, CpuCapabilities, CpuIsaFeatures, CpuTopology, ExecutionStats, GpuCapabilities,
    MemoryArchitecture, PartialBinaryDispatchMode, SequentialExecutor, SimdLevel, SimulationSpec,
    SimulationTarget, TargetCapabilities, TileExecutor, TileKernelConfig, TuningOverrides,
    TuningProfile,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_io::FileSource;
pub use libimg_io::{
    ByteRange, ByteSource, CoalescedSpan, CycleGuard, IoMeter, IoSnapshot, MemorySource,
    MeteredSource, RangeCoalescer, SafeCursor, SliceSource, StreamSource,
};
pub use libimg_ir::{
    AlphaPrecision, CompiledDag, CompiledOpChain, DEFAULT_PYRAMID_TILE_EDGE, DagGraph, DagPlan,
    ImageViewF32, ImageViewF32Mut, MASK_TILE_EDGE, MAX_PYRAMID_LEVELS, MAX_PYRAMID_TILE_EDGE, Mask,
    MaskBuilder, MipDownsampleFilter, Op, OpChain, PyramidConfig, PyramidLevel, RectU32,
    TileByteMap, TileCoord as PyramidTileCoord, TilePyramid, TileRange, TileRangeIter, TileState,
    downsample_box2x2_rgba_f32, next_mip_dims, register_builtin_ops,
};
pub use libimg_ops::{
    BorderMode, ClutInterpolation, ColorOp, ColorProfile, ColorTransform, ColorTransformOptions,
    LocalToneMapParams, Lut1D, OpKind, PorterDuff, PreparedToneMap, ProfileColorSpace,
    RenderingIntent, ResampleFilter, ResampleTable, SpatialOp, ToneMapCurve, ToneMapParams,
    apply_color_op_rgba_f32, apply_local_tone_map_rgba_f32, apply_tone_map_rgba_f32,
    estimate_color_transform_scratch_bytes,
};
pub use libimg_store::{
    EvictionTier, FnTileSource, IdleStepReport, IdleSyncPolicy, ImageStore, MipDamage, RepKind,
    RepMask, StorePool, StoreTelemetry, TileCoord, TileData, TileSource,
};
#[cfg(feature = "wgpu")]
pub use libimg_wgpu::{
    DEFAULT_GPU_FRAME_LAG, GpuAdapterInfo, GpuBackendSelection, GpuBayerAlgorithm,
    GpuBayerDemosaicParams, GpuBenchmarkReport, GpuBenchmarkRequest, GpuExecOutput, GpuGraph,
    GpuGraphOp, GpuGraphOutput, GpuGraphPlan, GpuHighlightRecoverParams, GpuHighlightRecoveryMode,
    GpuImageFormat, GpuImageHandle, GpuMemoryArchitecture, GpuOpChainParams,
    GpuSparseDispatchStats, GpuStage, GpuStageTelemetry, GpuStagingMode, GpuTimingBreakdown,
    GpuTransferStats, MAX_CONVOLVE_RADIUS, MAX_GPU_GRAPH_OPS, PackedU8Input, PinnedStagingRing,
    WgpuBackend, WgpuConfig, lower_compiled_opchain, lower_opchain_unfused, probe_default_adapter,
};

/// Open and decode an image file at `path` under [`ResourceBudget::default()`].
///
/// Streams through [`FileSource`] and [`ImgContext::decode_source`], enforcing
/// [`ResourceBudget::max_bytes_read`] and `B1–B10` preflight before buffering.
#[cfg(not(target_arch = "wasm32"))]
pub fn open(path: impl AsRef<Path>) -> ImgResult<DecodedImage> {
    open_with(path, ResourceBudget::default())
}

/// Open and decode an image file at `path` under an explicit [`ResourceBudget`].
///
/// Validates `budget`, opens `path` via [`FileSource`], and decodes through
/// [`ImgContext::decode_source`] so `max_bytes_read` and container preflight are enforced before
/// buffering or allocating pixel memory.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_with(path: impl AsRef<Path>, budget: ResourceBudget) -> ImgResult<DecodedImage> {
    ImgContext::new(budget)?.open(path)
}

/// Encode `image` and write it to `path`, inferring the codec from `path`'s extension via
/// [`CodecFormat::from_path`].
///
/// Returns [`ImgError::UnsupportedFeature`] for missing, non-UTF-8, or unknown extensions (as
/// well as decode-only formats such as PSD/PSB, or JPEG when `jpeg_encode` is disabled).
/// Encoding completes before `path` is opened so errors never create or truncate the destination
/// file.
#[cfg(not(target_arch = "wasm32"))]
pub fn save(image: &DecodedImage, path: impl AsRef<Path>) -> ImgResult<()> {
    let path = path.as_ref();
    let format = CodecFormat::from_path(path)?;
    save_as(image, path, format)
}

/// Encode `image` in `format` and write the resulting bytes to `path`.
///
/// Encoding completes before `path` is opened so encode errors never create or truncate the
/// destination file.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_as(image: &DecodedImage, path: impl AsRef<Path>, format: CodecFormat) -> ImgResult<()> {
    let encoded = encode_format(image, format)?;
    std::fs::write(path, encoded)?;
    Ok(())
}

/// Run zero-pixel `B1–B10` container preflight on `src` using [`ResourceBudget::default()`].
pub fn probe(src: &[u8]) -> ImgResult<PreflightReport> {
    check_container_preflight(src, &ResourceBudget::default())
}

/// Run bounded, zero-pixel `B1–B10` container preflight on `source` using
/// [`ResourceBudget::default()`].
///
/// Resident sources (`as_slice() == Some(_)`) are inspected zero-copy; non-slice sources are
/// wrapped in [`MeteredSource`] and read at most [`codec::PREFLIGHT_HEADER_WINDOW`] bytes.
pub fn probe_source<S: ByteSource + ?Sized>(source: &S) -> ImgResult<PreflightReport> {
    source::probe_source_with_budget(source, &ResourceBudget::default())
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

pub use libimg_hal::{CpuWorkloadKind, GpuBufferPlan, GpuComputeTier, GpuTileSizing};
pub use libimg_ops::{
    DEFAULT_TONE_MAP_SHOULDER, LocalToneMapRolloffParams, PreparedToneMapRolloff,
    ToneMapRolloffCurve, ToneMapRolloffParams, apply_local_tone_map_rolloff_rgba_f32,
    apply_tone_map_rolloff_rgba_f32,
};
pub use libimg_raw::{
    BurstFrame, BurstFrameF32, BurstMergeOptions, BurstMergeOutput, BurstMergeStats,
    MAX_BURST_ALIGN_RADIUS, MAX_BURST_BLOCK_SIZE, MAX_BURST_EV_ABS, MAX_BURST_FRAMES,
    merge_raw_burst, merge_raw_burst_f32,
};
#[cfg(feature = "wgpu")]
pub use libimg_wgpu::{
    GpuCfaDenoiseParams, GpuDefringeParams, GpuHotPixelParams, GpuRawDenoiseParams, GpuTileConfig,
    GpuTilePlan, GpuTileRect, GpuTiledOutput, GpuTuning, GpuXTransDemosaicParams, GpuXTransPattern,
};

/// Convert probed [`GpuAdapterInfo`] into [`libimg_hal::GpuCapabilities`].
///
/// `wgpu` does not directly report hardware dynamic register/threadgroup caching
/// (e.g. Metal Apple9+), GPU core count, or total unified memory pool size, so
/// those fields default to `false` / `None` and may be filled in by the caller
/// when known from the host platform.
#[cfg(feature = "wgpu")]
pub fn gpu_capabilities_from_adapter(info: &GpuAdapterInfo) -> GpuCapabilities {
    let memory_architecture = match info.memory_architecture {
        GpuMemoryArchitecture::Unified => MemoryArchitecture::Unified,
        GpuMemoryArchitecture::Discrete => MemoryArchitecture::Discrete,
        GpuMemoryArchitecture::Software => MemoryArchitecture::Software,
    };
    GpuCapabilities {
        memory_architecture,
        is_apple_gpu: info.is_apple_gpu,
        supports_dynamic_caching: false,
        supports_mappable_primary_buffers: info.supports_mappable_primary_buffers,
        supports_timestamp_query: info.supports_timestamp_query,
        max_workgroup_size: info.max_workgroup_size,
        max_workgroup_invocations: info.max_workgroup_invocations,
        max_workgroup_storage_bytes: info.max_workgroup_storage_bytes,
        core_count: None,
        unified_memory_bytes: None,
        max_buffer_bytes: (info.max_buffer_bytes > 0).then_some(info.max_buffer_bytes),
    }
}

/// Convert a [`libimg_hal::GpuBufferPlan`] into [`libimg_wgpu::GpuTuning`].
#[cfg(feature = "wgpu")]
pub const fn gpu_tuning_from_buffer_plan(plan: &GpuBufferPlan) -> GpuTuning {
    GpuTuning {
        workgroup_2d: plan.workgroup_2d,
        workgroup_storage_budget_bytes: plan.workgroup_storage_budget_bytes,
        tile_edge: plan.tile_edge,
        staging_mode: if plan.zero_copy_preferred {
            GpuStagingMode::ZeroCopy
        } else {
            GpuStagingMode::Staged
        },
        staging_ring_bytes: plan.staging_ring_bytes,
        staging_alignment_bytes: plan.staging_alignment_bytes,
        memory_budget_bytes: plan.max_in_flight_bytes,
    }
}

/// Derive [`libimg_wgpu::GpuTuning`] from a [`TuningProfile`] and optional
/// [`GpuCapabilities`] (e.g. from [`gpu_capabilities_from_adapter`] or a
/// [`SimulationTarget`]).
#[cfg(feature = "wgpu")]
pub fn gpu_tuning_from_profile(
    profile: &TuningProfile,
    gpu: Option<&GpuCapabilities>,
) -> GpuTuning {
    gpu_tuning_from_buffer_plan(&profile.gpu_buffer_plan(gpu))
}

/// Convert a [`libimg_hal::GpuTileSizing`] recommendation into [`GpuTileConfig`].
#[cfg(feature = "wgpu")]
pub const fn gpu_tile_config_from_sizing(sizing: &GpuTileSizing) -> GpuTileConfig {
    GpuTileConfig {
        max_tile_edge: Some(sizing.preferred_inner_edge),
        max_padded_edge: sizing.max_padded_edge,
        max_tile_vram_bytes: sizing.max_tile_vram_bytes,
    }
}

/// Derive a 2D-tiled [`GpuTileConfig`] from a [`TuningProfile`], optional
/// [`GpuCapabilities`], and optional adapter `max_texture_dimension_2d` (e.g.
/// `Some(backend.max_texture_dimension_2d())`).
#[cfg(feature = "wgpu")]
pub fn gpu_tile_config_from_profile(
    profile: &TuningProfile,
    gpu: Option<&GpuCapabilities>,
    max_texture_dim_2d: Option<u32>,
) -> GpuTileConfig {
    gpu_tile_config_from_sizing(&profile.gpu_tile_sizing(gpu, max_texture_dim_2d))
}

#[cfg(feature = "wgpu")]
fn to_gpu_xtrans_pattern(
    xtrans: Option<&libimg_raw::XTransPattern>,
) -> ImgResult<GpuXTransPattern> {
    let Some(xp) = xtrans else {
        return Ok(GpuXTransPattern::STANDARD);
    };
    let mut indices = [0u8; 36];
    for y in 0..6 {
        for x in 0..6 {
            indices[y * 6 + x] = xp.rgb_index_at(x, y) as u8;
        }
    }
    GpuXTransPattern::from_rgb_indices(indices)
}

/// Build a single-submit, GPU-resident [`GpuGraph`] (`BayerF32 -> RgbaF32`)
/// matching [`libimg_raw::develop_raw_pixels`] for the given CFA layout and
/// [`libimg_raw::DevelopParams`], with zero intermediate CPU readbacks.
///
/// Covers pre-demosaic adaptive hot/dead-pixel suppression and CFA denoise,
/// white-balanced demosaic (`Bilinear`, `MalvarHeCutler`, `Rcd`, `Amaze`,
/// `DualRcdAmaze`, `XTransBilinear`), highlight recovery (`Clip`, `ColorRatio`,
/// `Lch`, `Guided`), 3x3 camera-to-linear-sRGB color matrix, radial lateral CA
/// correction (manual and auto) and edge-gated purple/green defringing,
/// post-demosaic edge-preserving luma/chroma denoise, global/local/roll-off tone
/// mapping (including `Sigmoid`), and optional `[0, 1]` output clamping.
///
/// Returns [`ImgError::UnsupportedFeature`] (never silently falling back to CPU)
/// for `DemosaicAlgorithm::{XTransDirectional, XTransMarkesteijn}`,
/// `SmartRawOptions::dcp_profile`, or a non-identity
/// `SmartRawOptions::lens_profile`.
#[cfg(feature = "wgpu")]
pub fn build_smartraw_gpu_graph(
    pattern: CfaPattern,
    xtrans: Option<&libimg_raw::XTransPattern>,
    params: &libimg_raw::DevelopParams,
) -> ImgResult<GpuGraph> {
    use libimg_raw::{DemosaicAlgorithm, HighlightRecoveryMode, RawToneMap};

    params.validate()?;
    params.algorithm.validate_for_pattern(pattern)?;

    let sr = &params.smart_raw;
    if sr.dcp_profile.is_some() {
        return Err(ImgError::unsupported(
            "GPU SmartRAW graph does not support SmartRawOptions::dcp_profile",
            None,
        ));
    }
    if sr.lens_profile.as_deref().is_some_and(|l| !l.is_identity()) {
        return Err(ImgError::unsupported(
            "GPU SmartRAW graph does not support non-identity SmartRawOptions::lens_profile",
            None,
        ));
    }

    let wb_gains = [
        params.as_shot_neutral[1] / params.as_shot_neutral[0],
        1.0f32,
        params.as_shot_neutral[1] / params.as_shot_neutral[2],
    ];
    libimg_ops::point::validate_white_balance(wb_gains)?;
    let cam_wb_to_srgb =
        libimg_raw::camera_wb_to_linear_srgb(&params.color_matrix_1, params.as_shot_neutral)?;
    let gpu_xtrans = if pattern == CfaPattern::XTrans6x6 {
        Some(to_gpu_xtrans_pattern(xtrans)?)
    } else {
        None
    };

    let mut graph = GpuGraph::new();

    if !sr.hot_pixel.is_off() {
        graph.hot_pixel(GpuHotPixelParams {
            pattern,
            xtrans: gpu_xtrans,
            threshold: sr.hot_pixel.threshold,
            strength: sr.hot_pixel.strength,
            suppress_dead: sr.hot_pixel.suppress_dead,
        });
    }

    if sr.denoise.has_cfa_stage() {
        let cfa_p = GpuCfaDenoiseParams {
            pattern,
            xtrans: gpu_xtrans,
            impulse_threshold: sr.denoise.impulse_threshold,
            green_equilibration: sr.denoise.green_equilibration,
            luma_strength: sr.denoise.luma_strength,
            detail_preserve: sr.denoise.detail_preserve,
        };
        if !cfa_p.is_off() {
            graph.cfa_denoise(cfa_p);
        }
    }

    let bayer_algo = match params.algorithm {
        DemosaicAlgorithm::Bilinear => Some(GpuBayerAlgorithm::Bilinear),
        DemosaicAlgorithm::MalvarHeCutler => Some(GpuBayerAlgorithm::MalvarHeCutler),
        DemosaicAlgorithm::Rcd => Some(GpuBayerAlgorithm::Rcd),
        DemosaicAlgorithm::Amaze => Some(GpuBayerAlgorithm::Amaze),
        DemosaicAlgorithm::DualRcdAmaze => Some(GpuBayerAlgorithm::DualRcdAmaze),
        DemosaicAlgorithm::XTransBilinear => None,
        DemosaicAlgorithm::XTransDirectional | DemosaicAlgorithm::XTransMarkesteijn => {
            return Err(ImgError::unsupported(
                format!(
                    "GPU SmartRAW graph does not support DemosaicAlgorithm::{:?}",
                    params.algorithm
                ),
                None,
            ));
        }
    };
    if let Some(algorithm) = bayer_algo {
        graph.bayer_demosaic(GpuBayerDemosaicParams {
            pattern,
            algorithm,
            wb_gains,
        });
    } else {
        graph.xtrans_demosaic(GpuXTransDemosaicParams {
            pattern: gpu_xtrans.unwrap_or(GpuXTransPattern::STANDARD),
            wb_gains,
        });
    }

    if !sr.highlight_recovery.is_off() {
        let mode = match sr.highlight_recovery.mode {
            HighlightRecoveryMode::None => None,
            HighlightRecoveryMode::Clip => Some(GpuHighlightRecoveryMode::Clip),
            HighlightRecoveryMode::ColorRatio => Some(GpuHighlightRecoveryMode::ColorRatio),
            HighlightRecoveryMode::Lch => Some(GpuHighlightRecoveryMode::Lch),
            HighlightRecoveryMode::Guided => Some(GpuHighlightRecoveryMode::Guided),
        };
        if let Some(mode) = mode {
            graph.highlight_recover(GpuHighlightRecoverParams {
                mode,
                threshold: sr.highlight_recovery.threshold,
                strength: sr.highlight_recovery.strength,
                wb_gains,
            });
        }
    }

    let has_defringe = !sr.defringe.is_off();
    let has_rgba_denoise = sr.denoise.has_rgba_stage();
    let has_tone_map = sr.tone_map.is_some();
    let mut cm = GpuOpChainParams::color_matrix_3x3(cam_wb_to_srgb);
    if params.clamp_output && !has_defringe && !has_rgba_denoise && !has_tone_map {
        cm.clamp = Some(([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]));
    }
    graph.opchain(cm);

    if has_defringe {
        graph.defringe(GpuDefringeParams {
            strength: sr.defringe.strength,
            edge_threshold: sr.defringe.edge_threshold,
            lateral_ca_red: sr.defringe.lateral_ca_red,
            lateral_ca_blue: sr.defringe.lateral_ca_blue,
            auto_lateral_ca: sr.defringe.auto_lateral_ca,
        });
    }

    if has_rgba_denoise {
        graph.raw_denoise(GpuRawDenoiseParams {
            luma_strength: sr.denoise.post_luma_strength,
            chroma_strength: sr.denoise.chroma_strength,
            detail_preserve: sr.denoise.detail_preserve,
            chroma_balance: sr.denoise.chroma_balance,
        });
    }

    if let Some(ref tm) = sr.tone_map {
        match tm {
            RawToneMap::Global(p) => {
                graph.tone_map(*p)?;
            }
            RawToneMap::Local(p) => {
                graph.local_tone_map(*p)?;
            }
            RawToneMap::Rolloff(p) => {
                graph.tone_map_rolloff(*p)?;
            }
            RawToneMap::LocalRolloff(p) => {
                graph.local_tone_map_rolloff(*p)?;
            }
        }
    } else if params.clamp_output && (has_defringe || has_rgba_denoise) {
        graph.opchain(GpuOpChainParams {
            clamp: Some(([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0])),
            ..GpuOpChainParams::identity()
        });
    }

    Ok(graph)
}

/// Linearize `mosaic` and execute the full SmartRAW pipeline GPU-resident on
/// `backend` in a single [`GpuGraph`] submission (`1` final readback, `0`
/// intermediate readbacks).
///
/// Validates the GPU graph plan against `backend`'s effective [`ResourceBudget`]
/// before allocating the host-side normalized `f32` CFA upload buffer.
#[cfg(feature = "wgpu")]
pub fn develop_raw_wgpu(
    backend: &WgpuBackend,
    mosaic: &libimg_raw::RawMosaicBuffer,
    params: &libimg_raw::DevelopParams,
    budget: &ResourceBudget,
) -> ImgResult<GpuGraphOutput> {
    let pattern = mosaic.pattern()?;
    let xtrans = mosaic.xtrans_pattern();
    let graph = build_smartraw_gpu_graph(pattern, xtrans.as_ref(), params)?;
    let w = mosaic.width();
    let h = mosaic.height();
    let _ = backend.plan_graph(w, h, GpuImageFormat::BayerF32, &graph, budget)?;
    let eff_budget = backend.effective_budget(budget);
    let norm = libimg_raw::normalize_mosaic_f32(mosaic, params, &eff_budget)?;
    backend.run_graph_bayer_f32(w, h, &norm, &graph, &eff_budget)
}

/// Execute the full SmartRAW pipeline for `mosaic` on `backend` across
/// halo-overlapped 2D tiles, linearizing only one padded CFA tile at a time via
/// [`libimg_raw::normalize_mosaic_rect_f32_into`] and streaming each finished
/// inner RGBA `f32` tile to `emit_tile` (enabling 50+ MP RAWs under tight
/// adapter texture/buffer and [`ResourceBudget`] caps without allocating a
/// full-frame host `f32` input or output buffer).
#[cfg(feature = "wgpu")]
pub fn develop_raw_wgpu_tiled_stream(
    backend: &WgpuBackend,
    mosaic: &libimg_raw::RawMosaicBuffer,
    params: &libimg_raw::DevelopParams,
    config: GpuTileConfig,
    budget: &ResourceBudget,
    emit_tile: impl FnMut(GpuTileRect, &[[f32; 4]]) -> ImgResult<()>,
) -> ImgResult<(GpuTilePlan, GpuStageTelemetry)> {
    let pattern = mosaic.pattern()?;
    let xtrans = mosaic.xtrans_pattern();
    let graph = build_smartraw_gpu_graph(pattern, xtrans.as_ref(), params)?;
    let w = mosaic.width();
    let h = mosaic.height();
    let px = u64::from(w)
        .checked_mul(u64::from(h))
        .ok_or_else(|| ImgError::overflow("develop_raw_wgpu_tiled_px", None, None))?;
    if mosaic.samples.len() as u64 != px {
        return Err(ImgError::malformed_bounds(
            "develop_raw_wgpu_tiled_stream mosaic sample length mismatch",
            None,
            px,
            mosaic.samples.len() as u64,
        ));
    }
    backend.run_graph_bayer_f32_tiled_stream(
        (w, h),
        &graph,
        config,
        budget,
        |pad, dst| {
            libimg_raw::normalize_mosaic_rect_f32_into(
                mosaic,
                params,
                (pad.x, pad.y, pad.width, pad.height),
                dst,
            )
        },
        emit_tile,
    )
}

/// Execute the full SmartRAW pipeline for `mosaic` on `backend` across
/// halo-overlapped 2D tiles and return the assembled RGBA `f32` frame.
///
/// Linearizes each padded CFA tile directly from `mosaic` (avoiding a
/// full-frame normalized `f32` CFA allocation) and validates the tile plan
/// against `budget` minus the full-frame RGBA `f32` output buffer before
/// allocating it.
#[cfg(feature = "wgpu")]
pub fn develop_raw_wgpu_tiled(
    backend: &WgpuBackend,
    mosaic: &libimg_raw::RawMosaicBuffer,
    params: &libimg_raw::DevelopParams,
    config: GpuTileConfig,
    budget: &ResourceBudget,
) -> ImgResult<GpuTiledOutput> {
    budget.validate()?;
    let pattern = mosaic.pattern()?;
    let xtrans = mosaic.xtrans_pattern();
    let graph = build_smartraw_gpu_graph(pattern, xtrans.as_ref(), params)?;
    let w = mosaic.width();
    let h = mosaic.height();
    let px = budget.check_dimensions(w, h)?;
    if mosaic.samples.len() as u64 != px {
        return Err(ImgError::malformed_bounds(
            "develop_raw_wgpu_tiled mosaic sample length mismatch",
            None,
            px,
            mosaic.samples.len() as u64,
        ));
    }
    let out_bytes = px.checked_mul(16).ok_or_else(|| {
        ImgError::overflow("develop_raw_wgpu_tiled_out_bytes", Some(px), Some(16))
    })?;
    budget.check_alloc_bytes(out_bytes)?;
    let rem_live = budget.max_live_bytes.saturating_sub(out_bytes);
    let rem_total = budget.max_total_bytes.saturating_sub(out_bytes);
    if rem_live == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            out_bytes.saturating_add(1),
        ));
    }
    if rem_total == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            out_bytes.saturating_add(1),
        ));
    }
    let mut tile_budget = budget.clone();
    tile_budget.max_live_bytes = rem_live;
    tile_budget.max_total_bytes = rem_total;
    let _ = backend.plan_tiled_graph(w, h, &graph, config, &tile_budget)?;
    let px_usize = usize::try_from(px)
        .map_err(|_| ImgError::overflow("develop_raw_wgpu_tiled_px_usize", Some(px), None))?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(px_usize).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, out_bytes)
    })?;
    pixels.resize(px_usize, [0.0f32; 4]);
    let w0 = w as usize;
    let (plan, telemetry) = backend.run_graph_bayer_f32_tiled_stream(
        (w, h),
        &graph,
        config,
        &tile_budget,
        |pad, dst| {
            libimg_raw::normalize_mosaic_rect_f32_into(
                mosaic,
                params,
                (pad.x, pad.y, pad.width, pad.height),
                dst,
            )
        },
        |inner, src| {
            let iw = inner.width as usize;
            let ix0 = inner.x as usize;
            for ry in 0..inner.height as usize {
                let dy = inner.y as usize + ry;
                pixels[dy * w0 + ix0..dy * w0 + ix0 + iw]
                    .copy_from_slice(&src[ry * iw..(ry + 1) * iw]);
            }
            Ok(())
        },
    )?;
    Ok(GpuTiledOutput {
        width: w,
        height: h,
        pixels,
        plan,
        telemetry,
    })
}
