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
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_core::{
    CrsSettings, MAX_CRS_TONE_CURVE_POINTS, MAX_XMP_ATTRS_PER_ELEM, MAX_XMP_BYTES, MAX_XMP_DEPTH,
    MAX_XMP_ENTITY_REFS, MAX_XMP_NODES, XmpDocument, XmpMetadata,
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
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_io::{
    ByteSink, CapturedRange, ChunkObserver, DEFAULT_HEADER_RING_BYTES, DEFAULT_TEE_CHUNK_BYTES,
    DEFAULT_TEE_IN_FLIGHT_CHUNKS, HeaderRing, MAX_HEADER_RING_BYTES, MAX_RANGE_TAPS,
    MAX_TEE_CHUNK_BYTES, MAX_TEE_IN_FLIGHT_CHUNKS, MAX_TEE_SINKS, MIN_HEADER_RING_BYTES, MultiSink,
    PrefixedReader, SinkFailure, TeeErrorPolicy, TeeFanout, TeeOptions, TeeReport, VecSink,
    WriterSink,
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
#[cfg(all(feature = "raw", not(target_arch = "wasm32")))]
pub use libimg_raw::{
    CrsMappingReport, MAX_CRS_CCT_KELVIN, MAX_CRS_TINT_ABS, MIN_CRS_CCT_KELVIN,
    apply_crs_to_develop_params, cct_tint_to_xy, crs_to_develop_params, develop_params_to_crs,
    xy_to_cct_tint,
};
#[cfg(feature = "raw")]
pub use libimg_raw::{
    MAX_RAW_PREVIEWS, RawPreview, RawPreviewContainer, RawPreviewEntry, RawPreviewKind,
    RawPreviewSelection, extract_raw_preview, extract_raw_preview_entry, extract_raw_preview_with,
    list_raw_previews,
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
    GpuBurstFrameF32, GpuBurstOptions, GpuBurstOutput, GpuBurstStats, GpuCfaDenoiseParams,
    GpuDcpParams, GpuDefringeParams, GpuHotPixelParams, GpuHsvLut, GpuHsvLutEncoding,
    GpuRawDenoiseParams, GpuTileConfig, GpuTilePlan, GpuTileRect, GpuTiledOutput, GpuTuning,
    GpuXTransAlgorithm, GpuXTransDemosaicParams, GpuXTransPattern,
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
        max_storage_buffer_binding_size: (info.max_storage_buffer_binding_size > 0)
            .then_some(info.max_storage_buffer_binding_size),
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

#[cfg(feature = "wgpu")]
fn to_gpu_hsv_lut(lut: &libimg_raw::HsvLut) -> GpuHsvLut {
    GpuHsvLut {
        hue_divs: lut.hue_divs,
        sat_divs: lut.sat_divs,
        val_divs: lut.val_divs,
        encoding: match lut.encoding {
            libimg_raw::HsvLutEncoding::Linear => GpuHsvLutEncoding::Linear,
            libimg_raw::HsvLutEncoding::Srgb => GpuHsvLutEncoding::Srgb,
        },
        data: lut.data.clone(),
    }
}

/// Convert a resolved [`libimg_raw::ResolvedDcpTransform`] into [`GpuDcpParams`].
#[cfg(feature = "wgpu")]
pub fn gpu_dcp_params_from_resolved(
    xform: &libimg_raw::ResolvedDcpTransform<'_>,
    clamp_output: bool,
) -> GpuDcpParams {
    GpuDcpParams {
        cam_wb_to_srgb: xform.cam_wb_to_srgb,
        cam_wb_to_prophoto: xform.cam_wb_to_prophoto(),
        prophoto_to_srgb: xform.prophoto_to_srgb(),
        exposure_gain: xform.exposure_gain(),
        illuminant2_weight: (xform.illuminant2_weight as f32).clamp(0.0, 1.0),
        hue_sat_map_1: xform.hue_sat_map_1().map(to_gpu_hsv_lut),
        hue_sat_map_2: xform.hue_sat_map_2().map(to_gpu_hsv_lut),
        look_table: xform.look_table().map(to_gpu_hsv_lut),
        tone_curve_lut: xform.tone_curve_lut().map(|tc| tc.as_slice().to_vec()),
        clamp_output,
    }
}

/// Build a single-submit, GPU-resident [`GpuGraph`] (`BayerF32 -> RgbaF32`)
/// matching [`libimg_raw::develop_raw_pixels`] for the given CFA layout and
/// [`libimg_raw::DevelopParams`], with zero intermediate CPU readbacks.
///
/// Covers pre-demosaic adaptive hot/dead-pixel suppression and CFA denoise,
/// white-balanced demosaic (`Bilinear`, `MalvarHeCutler`, `Rcd`, `Amaze`,
/// `DualRcdAmaze`, `XTransBilinear`, `XTransDirectional`, `XTransMarkesteijn`),
/// highlight recovery (`Clip`, `ColorRatio`, `Lch`, `Guided`), 3x3
/// camera-to-linear-sRGB color matrix or full dual-illuminant Adobe DCP
/// (`ColorMatrix1/2`, `CameraCalibration1/2`, `ForwardMatrix1/2`,
/// `BaselineExposure`, `HueSatMap1/2`, `LookTable`, `ProfileToneCurve`), radial
/// lateral CA correction (manual and auto) and edge-gated purple/green
/// defringing, post-demosaic edge-preserving luma/chroma denoise,
/// global/local/roll-off tone mapping (including `Sigmoid`), and optional
/// `[0, 1]` output clamping.
///
/// Returns [`ImgError::UnsupportedFeature`] (never silently falling back to CPU)
/// only for a non-identity `SmartRawOptions::lens_profile`.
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

    match params.algorithm {
        DemosaicAlgorithm::Bilinear => {
            graph.bayer_demosaic(GpuBayerDemosaicParams {
                pattern,
                algorithm: GpuBayerAlgorithm::Bilinear,
                wb_gains,
            });
        }
        DemosaicAlgorithm::MalvarHeCutler => {
            graph.bayer_demosaic(GpuBayerDemosaicParams {
                pattern,
                algorithm: GpuBayerAlgorithm::MalvarHeCutler,
                wb_gains,
            });
        }
        DemosaicAlgorithm::Rcd => {
            graph.bayer_demosaic(GpuBayerDemosaicParams {
                pattern,
                algorithm: GpuBayerAlgorithm::Rcd,
                wb_gains,
            });
        }
        DemosaicAlgorithm::Amaze => {
            graph.bayer_demosaic(GpuBayerDemosaicParams {
                pattern,
                algorithm: GpuBayerAlgorithm::Amaze,
                wb_gains,
            });
        }
        DemosaicAlgorithm::DualRcdAmaze => {
            graph.bayer_demosaic(GpuBayerDemosaicParams {
                pattern,
                algorithm: GpuBayerAlgorithm::DualRcdAmaze,
                wb_gains,
            });
        }
        DemosaicAlgorithm::XTransBilinear
        | DemosaicAlgorithm::XTransDirectional
        | DemosaicAlgorithm::XTransMarkesteijn => {
            let algorithm = match params.algorithm {
                DemosaicAlgorithm::XTransDirectional => GpuXTransAlgorithm::Directional,
                DemosaicAlgorithm::XTransMarkesteijn => GpuXTransAlgorithm::Markesteijn,
                _ => GpuXTransAlgorithm::Bilinear,
            };
            graph.xtrans_demosaic(GpuXTransDemosaicParams {
                pattern: gpu_xtrans.unwrap_or(GpuXTransPattern::STANDARD),
                algorithm,
                wb_gains,
            });
        }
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
    let fuse_clamp = params.clamp_output && !has_defringe && !has_rgba_denoise && !has_tone_map;
    if let Some(ref dcp) = sr.dcp_profile {
        let resolved = dcp.resolve_transform_with_tone_curve(
            params.as_shot_neutral,
            sr.apply_profile_tone_curve,
        )?;
        graph.dcp_transform(gpu_dcp_params_from_resolved(&resolved, fuse_clamp));
    } else {
        let mut cm = GpuOpChainParams::color_matrix_3x3(cam_wb_to_srgb);
        if fuse_clamp {
            cm.clamp = Some(([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]));
        }
        graph.opchain(cm);
    }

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

#[cfg(feature = "wgpu")]
const fn to_gpu_burst_options(opts: &BurstMergeOptions) -> GpuBurstOptions {
    GpuBurstOptions {
        reference_index: opts.reference_index,
        clip_threshold: opts.clip_threshold,
        ghost_rejection: opts.ghost_rejection,
        read_noise: opts.read_noise,
        shot_noise: opts.shot_noise,
        block_size: opts.block_size,
        max_align_shift: opts.max_align_shift,
        subpixel_align: opts.subpixel_align,
    }
}

#[cfg(feature = "wgpu")]
fn from_gpu_burst_output(
    out: GpuBurstOutput,
    pattern: CfaPattern,
    xtrans_pattern: Option<libimg_raw::XTransPattern>,
    capabilities: DecodeCapabilities,
) -> (BurstMergeOutput, GpuStageTelemetry, (u32, u32)) {
    let tiles = (out.stats.tiles_x, out.stats.tiles_y);
    let merged = BurstMergeOutput {
        width: out.width,
        height: out.height,
        pattern,
        xtrans_pattern,
        capabilities,
        samples: out.samples,
        stats: BurstMergeStats {
            frame_count: out.stats.frame_count,
            reference_index: out.stats.reference_index,
            reference_ev: out.stats.reference_ev,
            max_scene_value: out.stats.max_scene_value,
            clipped_ref_pixels: out.stats.clipped_ref_pixels,
            recovered_highlight_pixels: out.stats.recovered_highlight_pixels,
            ghost_rejected_samples: out.stats.ghost_rejected_samples,
            frame_shifts: out.stats.frame_shifts,
            frame_shifts_f32: out.stats.frame_shifts_f32,
        },
    };
    (merged, out.telemetry, tiles)
}

/// GPU-accelerated 2D-tiled Burst HDR align+merge over pre-linearized `f32` CFA
/// frames, returning `(merged, telemetry, (tiles_x, tiles_y))`.
#[cfg(feature = "wgpu")]
pub fn merge_raw_burst_f32_wgpu_tiled(
    backend: &WgpuBackend,
    dims: (u32, u32),
    cfa: (CfaPattern, Option<&libimg_raw::XTransPattern>),
    frames: &[BurstFrameF32<'_>],
    options: &BurstMergeOptions,
    config: GpuTileConfig,
    budget: &ResourceBudget,
) -> ImgResult<(BurstMergeOutput, GpuStageTelemetry, (u32, u32))> {
    options.validate()?;
    let (pattern, xtrans) = cfa;
    let (resolved_xt, gpu_xt) = if pattern == CfaPattern::XTrans6x6 {
        let xp = xtrans
            .copied()
            .unwrap_or(libimg_raw::XTransPattern::STANDARD);
        xp.validate()?;
        (Some(xp), Some(to_gpu_xtrans_pattern(Some(&xp))?))
    } else {
        if xtrans.is_some() {
            return Err(ImgError::malformed(
                "xtrans pattern must be None for non-X-Trans CFA burst",
                None,
            ));
        }
        (None, None)
    };
    let gpu_frames: Vec<GpuBurstFrameF32<'_>> = frames
        .iter()
        .map(|f| GpuBurstFrameF32::new(f.samples, f.exposure_ev).with_clip_level(f.clip_level))
        .collect();
    let out = backend.merge_burst_f32_tiled(
        dims,
        (pattern, gpu_xt),
        &gpu_frames,
        &to_gpu_burst_options(options),
        config,
        budget,
    )?;
    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: 32,
        min_working_set_bytes: u64::from(dims.0).saturating_mul(4),
        ..DecodeCapabilities::default()
    };
    Ok(from_gpu_burst_output(out, pattern, resolved_xt, caps))
}

/// GPU-accelerated Burst HDR align+merge over pre-linearized `f32` CFA frames
/// using default automatic 2D tiling.
#[cfg(feature = "wgpu")]
pub fn merge_raw_burst_f32_wgpu(
    backend: &WgpuBackend,
    dims: (u32, u32),
    cfa: (CfaPattern, Option<&libimg_raw::XTransPattern>),
    frames: &[BurstFrameF32<'_>],
    options: &BurstMergeOptions,
    budget: &ResourceBudget,
) -> ImgResult<(BurstMergeOutput, GpuStageTelemetry)> {
    let (merged, tel, _) = merge_raw_burst_f32_wgpu_tiled(
        backend,
        dims,
        cfa,
        frames,
        options,
        GpuTileConfig::default(),
        budget,
    )?;
    Ok((merged, tel))
}

/// GPU-accelerated 2D-tiled Burst HDR align+merge over integer `u16`
/// [`BurstFrame`] mosaics, linearizing each frame under `budget` and matching
/// CPU [`merge_raw_burst`] quantization variance.
#[cfg(feature = "wgpu")]
pub fn merge_raw_burst_wgpu_tiled(
    backend: &WgpuBackend,
    frames: &[BurstFrame<'_>],
    options: &BurstMergeOptions,
    config: GpuTileConfig,
    budget: &ResourceBudget,
) -> ImgResult<(BurstMergeOutput, GpuStageTelemetry, (u32, u32))> {
    budget.validate()?;
    options.validate()?;
    config.validate()?;
    let n = frames.len();
    if n == 0 {
        return Err(ImgError::malformed(
            "burst must contain at least 1 frame",
            None,
        ));
    }
    if n > MAX_BURST_FRAMES {
        return Err(ImgError::malformed_bounds(
            "burst exceeds MAX_BURST_FRAMES",
            None,
            MAX_BURST_FRAMES as u64,
            n as u64,
        ));
    }
    budget.check_frames(n as u32)?;
    if options.reference_index >= n {
        return Err(ImgError::malformed_bounds(
            "burst reference_index out of range",
            None,
            n as u64,
            options.reference_index as u64,
        ));
    }
    let rf = &frames[options.reference_index];
    let w = rf.mosaic.width();
    let h = rf.mosaic.height();
    let pattern = rf.mosaic.pattern()?;
    libimg_raw::validate_cfa_pattern(pattern)?;
    let xtrans = rf.mosaic.xtrans_pattern();
    let px = budget.check_dimensions(w, h)?;
    let frame_bytes = px
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("burst_wgpu_frame_bytes", Some(px), Some(4)))?;
    let all_norm_bytes = frame_bytes
        .checked_mul(n as u64)
        .ok_or_else(|| ImgError::overflow("burst_wgpu_norm_bytes", Some(frame_bytes), None))?;
    budget.check_alloc_bytes(all_norm_bytes)?;
    let rem_live = budget.max_live_bytes.saturating_sub(all_norm_bytes);
    let rem_total = budget.max_total_bytes.saturating_sub(all_norm_bytes);
    if rem_live == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            all_norm_bytes.saturating_add(1),
        ));
    }
    if rem_total == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TotalBytes,
            budget.max_total_bytes,
            all_norm_bytes.saturating_add(1),
        ));
    }
    let mut norms = Vec::with_capacity(n);
    let mut qvars = Vec::with_capacity(n);
    let px_usize = usize::try_from(px)
        .map_err(|_| ImgError::overflow("burst_wgpu_px_usize", Some(px), None))?;
    for (i, f) in frames.iter().enumerate() {
        if f.mosaic.width() != w || f.mosaic.height() != h {
            return Err(ImgError::malformed(
                format!(
                    "burst frame {i} dimensions {}x{} mismatch reference {w}x{h}",
                    f.mosaic.width(),
                    f.mosaic.height()
                ),
                None,
            ));
        }
        if f.mosaic.pattern()? != pattern || f.mosaic.xtrans_pattern() != xtrans {
            return Err(ImgError::malformed(
                format!("burst frame {i} CFA pattern/phase mismatch reference"),
                None,
            ));
        }
        let mut max_inv = 0.0f64;
        for p in 0..4 {
            let b = f.black_level[p];
            let wl = f.white_level[p];
            if !b.is_finite() || !wl.is_finite() || wl <= b {
                return Err(ImgError::malformed(
                    format!("burst frame {i} phase {p} requires finite white_level > black_level"),
                    None,
                ));
            }
            let inv = 1.0 / (wl - b);
            if !inv.is_finite() || inv <= 0.0 {
                return Err(ImgError::malformed(
                    format!("burst frame {i} phase {p} white/black span is non-finite"),
                    None,
                ));
            }
            max_inv = max_inv.max(f64::from(inv));
        }
        let half_lsb = (0.5 * max_inv).min(1.0);
        qvars.push((half_lsb * half_lsb) as f32);
        let mut dp = libimg_raw::DevelopParams::from_mosaic(f.mosaic);
        dp.black_level = f.black_level;
        dp.white_level = f.white_level;
        let mut buf = Vec::new();
        buf.try_reserve_exact(px_usize).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, frame_bytes)
        })?;
        buf.resize(px_usize, 0.0f32);
        libimg_raw::normalize_mosaic_rect_f32_into(f.mosaic, &dp, (0, 0, w, h), &mut buf)?;
        norms.push(buf);
    }
    let gpu_xt = if pattern == CfaPattern::XTrans6x6 {
        Some(to_gpu_xtrans_pattern(xtrans.as_ref())?)
    } else {
        None
    };
    let gpu_frames: Vec<GpuBurstFrameF32<'_>> = frames
        .iter()
        .zip(&norms)
        .zip(&qvars)
        .map(|((f, s), &qv)| GpuBurstFrameF32::new(s, f.exposure_ev).with_quant_var(qv))
        .collect();
    let mut sub_budget = budget.clone();
    sub_budget.max_live_bytes = rem_live;
    sub_budget.max_total_bytes = rem_total;
    let out = backend.merge_burst_f32_tiled(
        (w, h),
        (pattern, gpu_xt),
        &gpu_frames,
        &to_gpu_burst_options(options),
        config,
        &sub_budget,
    )?;
    Ok(from_gpu_burst_output(
        out,
        pattern,
        xtrans,
        rf.mosaic.capabilities,
    ))
}

/// GPU-accelerated Burst HDR align+merge over integer `u16` [`BurstFrame`]
/// mosaics using default automatic 2D tiling.
#[cfg(feature = "wgpu")]
pub fn merge_raw_burst_wgpu(
    backend: &WgpuBackend,
    frames: &[BurstFrame<'_>],
    options: &BurstMergeOptions,
    budget: &ResourceBudget,
) -> ImgResult<(BurstMergeOutput, GpuStageTelemetry)> {
    let (merged, tel, _) =
        merge_raw_burst_wgpu_tiled(backend, frames, options, GpuTileConfig::default(), budget)?;
    Ok((merged, tel))
}

// M21 Wave 4 re-exports (appended at EOF to preserve wasm32 line numbers).
#[cfg(feature = "jxl")]
pub use libimg_codec::encode_jxl_with_gain_map;
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_codec::{
    ComputedGainMap, DEFAULT_GAIN_MAP_OFFSET, GainMapChannelParams, GainMapComputeOptions,
    GainMapParams, HdrReconstructOptions, MAX_GAIN_MAP_GAMMA, MAX_GAIN_MAP_HEADROOM_LOG2,
    MAX_GAIN_MAP_LOG2_ABS, MAX_GAIN_MAP_OFFSET, MAX_GAIN_MAP_SCALE_FACTOR, MAX_HDRGM_XMP_BYTES,
    MIN_GAIN_MAP_GAMMA, UltraHdrMetadataMode, apply_gain_map_rgba_f32, compute_gain_map,
    decode_gain_map_image, encode_hdrgm_xmp, encode_iso_21496_1, parse_hdrgm_xmp, reconstruct_hdr,
    reconstruct_hdr_with_options, resolve_gain_map_params,
};
#[cfg(feature = "exr")]
pub use libimg_codec::{
    DEFAULT_DWA_COMPRESSION_LEVEL, ExrDwaAcCompression, ExrDwaOptions, MAX_DWA_COMPRESSION_LEVEL,
    encode_exr_dwa_with_budget, encode_exr_with_budget,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_codec::{
    ExifScrubReport, apply_metadata_policy, encode_format_with_policy,
    encode_format_with_policy_and_xmp, encode_slice_with_policy, scrub_exif,
    scrub_exif_with_report, scrub_gain_map,
};
#[cfg(all(feature = "jpeg", not(target_arch = "wasm32")))]
pub use libimg_codec::{
    JpegScale, JpegScaledDecodeOptions, decode_jpeg_scaled, decode_jpeg_scaled_with_simd,
};
#[cfg(all(feature = "jxl", not(target_arch = "wasm32")))]
pub use libimg_codec::{
    JxlJhgmBox, encode_gain_map_jxl, encode_jxl_jhgm_box, encode_ultrahdr_jxl, parse_jxl_jhgm_box,
};
#[cfg(feature = "tiff")]
pub use libimg_codec::{
    TiffCmykOptions, TiffInkSet, encode_tiff_cmyk_with_budget, encode_tiff_with_budget,
};
#[cfg(all(feature = "avif", not(target_arch = "wasm32")))]
pub use libimg_codec::{UltraHdrAvifOptions, encode_gain_map_avif, encode_ultrahdr_avif};
#[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
pub use libimg_codec::{UltraHdrJpegOptions, encode_gain_map_jpeg, encode_ultrahdr_jpeg};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_core::{MetadataPolicy, scrub_xmp, scrub_xmp_preserving_gain_map};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    CULL_GRID_SIZE, ChromaticEnvelope, CullOptions, CullTelemetry, DEFAULT_GAMUT_DELTA_E_THRESHOLD,
    EditDelta, ExposureTelemetry, HashCluster, LOOK_HUE_SECTORS, LOOK_PROFILE_VERSION,
    LOOK_QUANTILE_COUNT, LookBounds, LookProfile, LumaPercentiles, MAX_CLUSTER_HASHES,
    MAX_OUTPUT_PPI, MAX_VIEWING_DISTANCE_IN, MIN_OUTPUT_PPI, MIN_VIEWING_DISTANCE_IN,
    MotionBlurTelemetry, OutlierReason, OutputSharpenOptions, PrintMedia, SceneKey, SharpenAmount,
    SharpnessTelemetry, SkinCorridor, SoftProofOptions, SoftProofReport, SoftProofTransform,
    SolveResult, SolveStatus, TemporalSmoothOptions, TonalEnvelope, apply_edit_delta_rgba_f32,
    cluster_hashes_hamming, compute_cull_telemetry, extract_look_profile,
    extract_look_profile_from_refs, hamming_distance, linear_srgb_to_oklab, oklab_to_linear_srgb,
    sharpen_for_output_rgba_f32, smooth_edit_deltas, solve_look_profile,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    ContactSheet, ContactSheetCellLayout, ContactSheetCellMode, ContactSheetItem, ContactSheetSpec,
    CreativeLutRef, CubeLut, CubeLutKind, LutApplyOptions, LutColorSpace,
    MAX_CONTACT_SHEET_BORDER_PX, MAX_CONTACT_SHEET_ITEMS, MAX_CONTACT_SHEET_PADDING_PX,
    MAX_CUBE_1D_SIZE, MAX_CUBE_3D_SIZE, MAX_CUBE_LINE_BYTES, MAX_CUBE_LUT_BYTES,
    MAX_CUBE_TITLE_BYTES, MIN_CUBE_LUT_SIZE, SheetRect, apply_cube_lut_rgba_f32,
    apply_look_profile_rgba_f32, compose_contact_sheet, parse_cube_lut,
    solve_look_profile_with_lut,
};

// M22 Wave 2 re-exports (appended at EOF to preserve wasm32 line numbers).
#[cfg(all(feature = "png", not(target_arch = "wasm32")))]
pub use libimg_codec::encode_png_with_simd;
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_codec::{
    ContainerMetadata, ExifGps, ExifSummary, MetadataProbeOptions, XmpSummary, parse_exif_summary,
    parse_xmp_summary, probe_container_metadata, probe_container_metadata_bytes,
};
#[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
pub use libimg_codec::{
    JpegBandExecutor, JpegBandSlot, JpegBandTask, JpegProgressiveOptions, encode_jpeg_progressive,
    encode_jpeg_progressive_with_budget, encode_jpeg_progressive_with_simd, encode_jpeg_with_bands,
    encode_jpeg_with_simd,
};
#[cfg(all(feature = "jxl", not(target_arch = "wasm32")))]
pub use libimg_codec::{JxlBandExecutor, JxlBandTask, decode_jxl_with_bands, decode_jxl_with_simd};
#[cfg(all(feature = "webp", not(target_arch = "wasm32")))]
pub use libimg_codec::{
    WebpLossyOptions, encode_webp_lossy, encode_webp_lossy_with_budget, encode_webp_lossy_with_simd,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_core::{
    ColorLabelEntry, ColorLabelMap, KeywordBridgeReport, KeywordDelimiter, KeywordDiagnostic,
    KeywordDiagnosticKind, KeywordEscapeMode, MAX_URGENCY, XmpConflictKind, XmpFieldValue,
    XmpMergeConflict, XmpMergeResult, convert_hierarchical_keyword, convert_hierarchical_keywords,
    join_hierarchical_keyword, merge_xmp_disjoint, split_hierarchical_keyword,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_io::{
    DEFAULT_MAX_ZIP_ENTRIES, EipEntryRole, MAX_ZIP_CD_BYTES, MAX_ZIP_ENTRIES, MAX_ZIP_NAME_BYTES,
    ZipArchiveIndex, ZipCompression, ZipEntrySpan, ZipInspectOptions, inspect_zip_bytes,
    inspect_zip_source, inspect_zip_source_with_options,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{IccSummary, inspect_icc_profile};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    MAX_SOFTPROOF_PROGRAM_BYTES, SOFTPROOF_PROGRAM_VERSION, SOFTPROOF_STAGE_NONE, SoftProofProgram,
};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub use libimg_wgpu::{GpuCubeLutParams, GpuSoftProofOutput, GpuSoftProofParams};
#[cfg(feature = "wgpu")]
pub use libimg_wgpu::{
    GpuGraphWorkspace, GpuSharpenMode, GpuSharpenParams, MAX_GPU_SHARPEN_AMOUNT,
    MAX_GPU_SHARPEN_SIGMA,
};

// Camera color-match & StyleProfile re-exports (appended at EOF to preserve wasm32 line numbers).
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    AdaptiveApplyMode, AlignedImagePair, CIE_D50_XYZ, CIE_D65_XYZ, COLORCHECKER_CLASSIC_24,
    COLORCHECKER_CLASSIC_COLS, COLORCHECKER_CLASSIC_ROWS, ChartGeometry, ChartSampleOptions,
    ColorCheckerPatch, ColorGradeStage, ColorMatchOptions, ColorMatchReport, CubeWriteOptions,
    DEFAULT_FIT_LUT_SIZE, FittedLook, HeadroomStats, HighlightCompression, LookApplyReport,
    LookFitOptions, LookStageApply, MAX_CHART_GRID_DIM, MAX_CLARITY_EDGE_EPS, MAX_CLARITY_RADIUS,
    MAX_FIT_LUT_SIZE, MAX_HALATION_RADIUS, MAX_HALATION_THRESHOLD, MAX_SHARPEN_RADIUS,
    MAX_TONE_CURVE_KNOTS, MAX_TOTAL_FIT_SAMPLES, MIN_FIT_LUT_SIZE, MIN_TONE_CURVE_KNOTS,
    PatchRejection, RawEditStage, SampledPatch, SensorFitOptions, SensorMatrixFit, SensorPatchPair,
    SpatialStages, StyleApplyOptions, TonalEnvelopeDelta, ToneCurve1D, apply_clarity_rgba_f32,
    apply_grain_rgba_f32, apply_halation_rgba_f32, apply_look_stages_rgba_f32,
    apply_sharpen_rgba_f32, apply_style_stages_rgba_f32, apply_vignette_rgba_f32,
    bake_combined_look_lut, delta_e_2000_lab, delta_e_2000_rgb, evaluate_color_match,
    evaluate_color_match_rgba_f32, fit_detail_stages_from_pair, fit_look_from_pairs,
    fit_look_from_patches, fit_sensor_matrix, fit_spatial_stages_from_pair, lab_to_xyz,
    linear_srgb_to_lab_d65, linear_srgb_to_xyz_d50, linear_srgb_to_xyz_d65,
    measure_headroom_rgba_f32, parse_cube_comments, sample_chart_patches, srgb_to_lab_d65,
    xyz_to_lab,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_raw::{
    CalibrationIlluminant, ClarityStage, FittedSensorDcp, FittedStyleProfile, GrainStage,
    HalationStage, IlluminantCalibration, RawStyleApply, RawStylePair, STYLE_PROFILE_VERSION,
    SensorDcpOptions, SharpenStage, StyleApplyReport, StyleProfile, VignetteStage,
    develop_raw_with_style, develop_raw_with_style_with_simd, fit_sensor_dcp,
    fit_style_from_raw_pairs, fit_style_from_raw_pairs_with_simd, tone_curve_to_profile_tone_curve,
};

// Editorial geometry & perspective re-exports (appended at EOF to preserve wasm32 line numbers).
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    CropRect, CropSpec, DEFAULT_KEYSTONE_FOCAL, GeometryOutput, GeometryPlan, GeometryTransform,
    Homography, Keystone, MAX_DISTORTION_COEFF, MAX_GEOMETRY_SCALE, MAX_KEYSTONE_FOCAL,
    MAX_KEYSTONE_TILT_DEG, MIN_GEOMETRY_SCALE, MIN_HOMOGRAPHY_DET, MIN_KEYSTONE_FOCAL,
    MIN_PROJECTIVE_W, RadialDistortion, apply_crop_rgba_f32, apply_crop_rgba_f32_in_place,
    apply_geometry_plan_rgba_f32_into, apply_geometry_rgba_f32, compute_auto_crop, plan_geometry,
    resolve_crop,
};

// M25 W1 AVIF SIMD/multi-tile, animated sequence, and MT VP8 re-exports
// (appended at EOF to preserve wasm32 line numbers).
#[cfg(all(feature = "avif", not(target_arch = "wasm32")))]
pub use libimg_codec::{
    AvifBandExecutor, AvifBandSlot, AvifBandTask, AvifEncodeExec, AvifTileGrid,
    encode_avif_with_bands, encode_avif_with_simd,
};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_codec::{
    SequenceBandExecutor, SequenceBandSlot, SequenceBandTask, decode_frames_with_bands,
    encode_frames_with_bands, encode_frames_with_simd,
};
#[cfg(all(feature = "webp", not(target_arch = "wasm32")))]
pub use libimg_codec::{
    WebpBandExecutor, WebpBandTask, WebpTokenPartitions, decode_webp_with_bands,
    encode_webp_frames_delta, encode_webp_lossy_with_partitions,
};

// M25 W2 GPU StyleProfile, single-pass Geometry, display texture export, and
// Apple Silicon Metal / HAL dispatch bridges (appended at EOF to preserve
// wasm32 line numbers).
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_hal::{GpuDispatchProfile, MetalGpuFamily};
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{ResolvedStyleStage2, resolve_style_stage2_rgba_f32};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub use libimg_wgpu::GpuStyleProfileParams;
#[cfg(feature = "wgpu")]
pub use libimg_wgpu::{
    GpuDisplayColorSpace, GpuDisplayExportOptions, GpuDisplayFormat, GpuTextureHandle,
    MAX_GPU_DISPLAY_F16_VALUE,
};

/// Convert probed [`GpuAdapterInfo`] into [`GpuCapabilities`] enriched with a
/// known Apple Silicon [`MetalGpuFamily`] and optional total unified-memory
/// pool size in bytes.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[must_use]
pub fn gpu_capabilities_from_adapter_with_metal(
    info: &GpuAdapterInfo,
    family: MetalGpuFamily,
    unified_memory_bytes: Option<u64>,
) -> GpuCapabilities {
    let caps = gpu_capabilities_from_adapter(info).with_metal_family(family);
    match unified_memory_bytes {
        Some(bytes) => caps.with_unified_memory(bytes),
        None => caps,
    }
}

/// Derive [`GpuTuning`] directly from [`TargetCapabilities`].
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[must_use]
pub fn gpu_tuning_from_capabilities(caps: &TargetCapabilities) -> GpuTuning {
    let profile = TuningProfile::for_capabilities(caps);
    gpu_tuning_from_profile(&profile, caps.gpu.as_ref())
}

/// Derive a 2D-tiled [`GpuTileConfig`] directly from [`TargetCapabilities`]
/// and an optional adapter `max_texture_dimension_2d`.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[must_use]
pub fn gpu_tile_config_from_capabilities(
    caps: &TargetCapabilities,
    max_texture_dim_2d: Option<u32>,
) -> GpuTileConfig {
    let profile = TuningProfile::for_capabilities(caps);
    gpu_tile_config_from_profile(&profile, caps.gpu.as_ref(), max_texture_dim_2d)
}

/// Derive a halo-aware 2D-tiled [`GpuTileConfig`] from a [`TuningProfile`],
/// optional [`GpuCapabilities`], spatial `halo` radius in pixels, per-pixel
/// working-set `bytes_per_px`, and optional adapter `max_texture_dimension_2d`.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[must_use]
pub fn gpu_tile_config_for_halo_from_profile(
    profile: &TuningProfile,
    gpu: Option<&GpuCapabilities>,
    halo: u32,
    bytes_per_px: u64,
    max_texture_dim_2d: Option<u32>,
) -> GpuTileConfig {
    let plan = profile.gpu_buffer_plan(gpu);
    let max_buf = gpu.and_then(|g| g.max_buffer_bytes).filter(|&b| b > 0);
    gpu_tile_config_from_sizing(&plan.tile_sizing_for_halo(
        halo,
        bytes_per_px,
        max_texture_dim_2d,
        max_buf,
    ))
}

/// Apply a [`TuningProfile`] (and optional [`GpuCapabilities`]) to `backend`
/// and return it paired with a [`GpuGraphWorkspace`] seeded with the matching
/// adapter-clamped [`GpuTileConfig`].
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn configure_wgpu_backend_from_profile(
    backend: WgpuBackend,
    profile: &TuningProfile,
    gpu: Option<&GpuCapabilities>,
) -> ImgResult<(WgpuBackend, GpuGraphWorkspace)> {
    let tuning = gpu_tuning_from_profile(profile, gpu);
    let tuned = backend.with_gpu_tuning(tuning)?;
    let max_tex = Some(tuned.max_texture_dimension_2d());
    let adapter_buf = tuned.adapter_info().max_buffer_bytes;
    let clamped_gpu = gpu.map(|g| {
        let mut c = *g;
        if adapter_buf > 0 {
            c.max_buffer_bytes = Some(match c.max_buffer_bytes {
                Some(b) if b > 0 => b.min(adapter_buf),
                _ => adapter_buf,
            });
        }
        c
    });
    let tile_cfg = gpu_tile_config_from_profile(profile, clamped_gpu.as_ref(), max_tex);
    let ws = tuned.create_graph_workspace_with_tile_config(tile_cfg)?;
    Ok((tuned, ws))
}

/// Apply [`TargetCapabilities`] to `backend` and return it paired with a
/// [`GpuGraphWorkspace`] seeded with the matching [`GpuTileConfig`].
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn configure_wgpu_backend_from_capabilities(
    backend: WgpuBackend,
    caps: &TargetCapabilities,
) -> ImgResult<(WgpuBackend, GpuGraphWorkspace)> {
    let profile = TuningProfile::for_capabilities(caps);
    configure_wgpu_backend_from_profile(backend, &profile, caps.gpu.as_ref())
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn style_profile_spatial(profile: &StyleProfile) -> SpatialStages {
    SpatialStages {
        vignette: profile.vignette,
        halation: profile.halation,
        clarity: profile.clarity,
        sharpen: profile.sharpen,
        grain: profile.grain,
    }
}

/// Lower a [`StyleProfile`] (Stages 2–6) into [`GpuStyleProfileParams`] in
/// [`AdaptiveApplyMode::Static`] mode (fails closed on adaptive modes so
/// callers resolve headroom explicitly without a hidden GPU readback).
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn gpu_style_params_from_profile(
    profile: &StyleProfile,
    residual_lut: Option<&CubeLut>,
    opts: &StyleApplyOptions,
) -> ImgResult<GpuStyleProfileParams> {
    profile.validate()?;
    GpuStyleProfileParams::from_look_stages_static(
        &LookStageApply {
            raw_edit: &profile.raw_edit,
            color_grade: &profile.color_grade,
            residual_lut,
            default_mode: profile.default_apply_mode,
            options: *opts,
        },
        style_profile_spatial(profile),
    )
}

/// Resolve a [`StyleProfile`]'s Stage 2 (`Static`, `HighlightsOnly`, or
/// `SceneAdaptive`) against `rgba` and lower Stages 2–6 into
/// [`GpuStyleProfileParams`] without mutating or copying `rgba`.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn gpu_style_params_from_profile_for_rgba_f32(
    profile: &StyleProfile,
    dims: (u32, u32),
    rgba: &[[f32; 4]],
    residual_lut: Option<&CubeLut>,
    opts: &StyleApplyOptions,
    budget: &ResourceBudget,
) -> ImgResult<(GpuStyleProfileParams, ResolvedStyleStage2)> {
    profile.validate()?;
    GpuStyleProfileParams::from_look_stages_for_rgba_f32(
        dims,
        rgba,
        &LookStageApply {
            raw_edit: &profile.raw_edit,
            color_grade: &profile.color_grade,
            residual_lut,
            default_mode: profile.default_apply_mode,
            options: *opts,
        },
        style_profile_spatial(profile),
        budget,
    )
}

/// Build a single-upload, zero-roundtrip `RAW -> StyleProfile (Stages 1–6) ->
/// optional GeometryTransform` [`GpuGraph`] matching [`develop_raw_with_style`]
/// in [`AdaptiveApplyMode::Static`] mode.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn build_smartraw_style_gpu_graph(
    pattern: CfaPattern,
    xtrans: Option<&libimg_raw::XTransPattern>,
    params: &libimg_raw::DevelopParams,
    apply: &RawStyleApply<'_>,
    geometry: Option<&GeometryTransform>,
) -> ImgResult<GpuGraph> {
    if let Some(dcp) = apply.dcp_override {
        dcp.validate()?;
    }
    let style_params =
        gpu_style_params_from_profile(apply.profile, apply.residual_lut, &apply.options)?;
    if let Some(geom) = geometry {
        geom.validate()?;
    }
    let mut dev_params = params.clone();
    dev_params.clamp_output = false;
    apply
        .profile
        .configure_smart_raw(&mut dev_params.smart_raw, apply.dcp_override);
    let mut graph = build_smartraw_gpu_graph(pattern, xtrans, &dev_params)?;
    graph.style_profile(style_params);
    if let Some(geom) = geometry {
        graph.geometry(*geom);
    }
    Ok(graph)
}

/// Execute `RAW -> StyleProfile (Stages 1–6) -> optional GeometryTransform` on
/// `backend` with a single CFA upload and a single `RGBA_F32` readback (`0`
/// intermediate CPU roundtrips).
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub fn develop_raw_with_style_wgpu(
    backend: &WgpuBackend,
    mosaic: &libimg_raw::RawMosaicBuffer,
    params: &libimg_raw::DevelopParams,
    apply: &RawStyleApply<'_>,
    geometry: Option<&GeometryTransform>,
    budget: &ResourceBudget,
) -> ImgResult<GpuGraphOutput> {
    budget.validate()?;
    let pattern = mosaic.pattern()?;
    let xtrans = mosaic.xtrans_pattern();
    let graph = build_smartraw_style_gpu_graph(pattern, xtrans.as_ref(), params, apply, geometry)?;
    let w = mosaic.width();
    let h = mosaic.height();
    let _ = backend.plan_graph(w, h, GpuImageFormat::BayerF32, &graph, budget)?;
    let eff_budget = backend.effective_budget(budget);
    let norm = libimg_raw::normalize_mosaic_f32(mosaic, params, &eff_budget)?;
    backend.run_graph_bayer_f32(w, h, &norm, &graph, &eff_budget)
}

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_io::{
    CancellationToken, CopyMethod, CopyReport, DEFAULT_MAX_IN_FLIGHT, DEFAULT_SLAB_BYTES,
    DEFAULT_STRIPE_BYTES, DEFAULT_TRANSPORT_WORKERS, HeaderTeeAction, HeaderTeeConfig,
    HeaderTeeOutcome, IoBudget, MAX_SLAB_BYTES, MAX_SLAB_COUNT, MAX_STRIPE_BYTES,
    MAX_TRANSPORT_IN_FLIGHT, MAX_TRANSPORT_WORKERS, RateLimiter, RateLimiterStats, SharedSlab,
    SlabHandle, SlabPool, SlabPoolStats, SlabPriority, StripedOptions, StripedReader,
    StripedReport, TransportContext, copy_file_fast, default_transport_workers,
    stream_header_then_tee, stream_header_then_tee_source,
};

// M26 Wave 1 pointwise color grading & extended LUT re-exports (appended at EOF
// so `wasm32` panic-location line numbers remain byte-identical).
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    ChannelCurves, ColorGradeParams, Curve1D, DEFAULT_BAKE_LUT_SIZE,
    DEFAULT_GRADE_PARALLEL_THRESHOLD_PX, DEFAULT_GRADE_WORKERS, DEFAULT_HUE_CHROMA_GATE,
    GRADE_CURVE_LUT_SIZE, HUE_BAND_COUNT, HueBandAdjust, HueBandDelta, IDENTITY_MATRIX_3X3,
    LiftGammaGain, Lut3dlOptions, LutBakeOptions, LutChainStage, LutShaper1D, MAX_3DL_BIT_DEPTH,
    MAX_BAKE_LUT_SIZE, MAX_CSP_METADATA_BYTES, MAX_CSP_PRELUT_LINE_BYTES, MAX_CSP_PRELUT_SIZE,
    MAX_GRADE_WORKERS, MAX_HUE_CHROMA_GATE, MAX_HUE_LUMA_SHIFT, MAX_HUE_SAT_SCALE,
    MAX_HUE_SHIFT_DEG, MAX_LUT_CHAIN_STAGES, MAX_ZONE_GAIN, MAX_ZONE_GAMMA, MAX_ZONE_OFFSET,
    MIN_3DL_BIT_DEPTH, MIN_BAKE_LUT_SIZE, MIN_GRADE_CHUNK_PX, MIN_ZONE_FEATHER, MIN_ZONE_GAMMA,
    PointwiseGradeChain, PreparedGradeChain, PreparedGradeView, PreparedHueBands,
    PreparedZoneGrade, ShapedLut, ZoneGrade, apply_pointwise_grade_rgba_f32,
    apply_pointwise_grade_rgba_f32_parallel, bake_lut_chain, bake_lut_chain_with_options,
    default_grade_workers, for_each_rgba_chunk_parallel, parse_3dl_lut, parse_3dl_lut_with_options,
    parse_3dl_shaped_lut, parse_3dl_shaped_lut_with_options, parse_csp_lut, validate_lut_chain,
};

#[cfg(not(target_arch = "wasm32"))]
const _: () = assert!(DEFAULT_GRADE_WORKERS == DEFAULT_TRANSPORT_WORKERS);

// M26 Wave 2 mathematical blend modes, mask primitives & mask-sparse 256×256
// halo-tiled scheduler re-exports (appended at EOF so `wasm32` panic-location
// line numbers remain byte-identical).
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    BlendMode, BlendOptions, ColorRangeMask, GuidedEdgeRefine, HaloTileJob, HaloTileRect,
    LinearGradientMask, LuminosityRangeMask, MASK_SUMMARY_TILE_SIZE, MAX_COLOR_RANGE_AB,
    MAX_COLOR_RANGE_HUE_DEG, MAX_COLOR_RANGE_TOLERANCE, MAX_GUIDED_REFINE_EPS,
    MAX_GUIDED_REFINE_RADIUS, MAX_MASK_COORD, MAX_MASK_RANGE_LUMA, MAX_MASK_ROTATION_RAD,
    MIN_GUIDED_REFINE_EPS, MIN_MASK_SPAN, MaskFalloff, MaskSpec, MaskTileRect, MaskTileSummary,
    PreparedColorRange, PreparedLinearGradient, PreparedLuminosityRange, PreparedMask,
    PreparedRadialGradient, RadialGradientMask, SparseHaloConfig, SparseTileMut, SparseTileStats,
    TileMaskCoverage, blend_rgba_f32, blend_rgba_f32_parallel, blend_rgba_f32_sparse_parallel,
    blend_span_rgba_f32, blend_tile_rgba_f32, for_each_indexed_chunk_parallel,
    for_each_sparse_tile_strip_parallel, sanitize_mask_coverage,
    try_for_each_sparse_halo_tile_parallel, try_for_each_sparse_halo_tile_with_scratch,
};

// M26 Wave 3 edge-aware/classical spatial primitives, fused WGSL kernel
// descriptors & double-buffered CPU+GPU batch overlap re-exports (appended at
// EOF so `wasm32` panic-location line numbers remain byte-identical).
#[cfg(not(target_arch = "wasm32"))]
pub use libimg_ops::{
    BandpassDetail, BilateralFilter, ConvolveSymHFn, ConvolveSymVFn, GuidedFilter,
    GuidedSeparation, HighPass, MAX_BANDPASS_CONTRAST, MAX_BILATERAL_RADIUS,
    MAX_BILATERAL_SIGMA_RANGE, MAX_BLUR_ANGLE_RAD, MAX_GUIDED_FILTER_EPS, MAX_GUIDED_FILTER_RADIUS,
    MAX_MEDIAN_RADIUS, MAX_MOTION_BLUR_DISTANCE, MAX_RADIAL_BLUR_STEPS, MAX_RADIAL_CENTER,
    MAX_RADIAL_SPIN_RAD, MAX_RADIAL_ZOOM, MAX_SPATIAL_DETAIL_GAIN, MAX_SPATIAL_SAMPLE,
    MAX_SPATIAL_SIGMA, MIN_GUIDED_FILTER_EPS, Median3x3RowFn, MedianFilter, MotionBlur, RadialBlur,
    SpatialFx, SpatialFxKernels, SpatialFxOptions, UnsharpMask, apply_spatial_fx_rgba_f32,
    apply_spatial_fx_rgba_f32_into, apply_spatial_fx_rgba_f32_into_with_kernels,
    apply_spatial_fx_rgba_f32_with_kernels, convolve_sym_h_rgba_f32_safe,
    convolve_sym_v_rgba_f32_safe, gaussian_support_radius, median3x3_row_rgba_f32_safe,
    sanitize_spatial_sample,
};
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub use libimg_wgpu::{
    BatchDoubleBuffer, BatchGpuOp, BatchMode, BatchReport, GpuBlendMask, GpuBlendMaskRequest,
    GpuBlendOutput, GpuMaskImageSource, GpuPointwiseGradeParams, GpuSpatialFx,
};

// M27 Wave 1 opt-in stateless live image AI sub-crate re-export (appended at
// EOF so `wasm32` panic-location line numbers remain byte-identical).
#[cfg(feature = "ai")]
pub use libimg_ai as ai;
