# `libimg` Public API & Budget Reference

This document maps the full public Rust API of the `libimg` facade crate (`crates/libimg`), its execution semantics, and its `ResourceBudget` invariants.

- **Generated Rustdoc:** <https://libimg.github.io/libimg/api/libimg/>
- **Plugin SDK & Tier-2 IPC Guide:** [`plugins/README.md`](../plugins/README.md)
- **Benchmark Dashboard:** <https://libimg.github.io/libimg/bench/>
- **Architecture Spec:** [`specs/architecture.md`](../specs/architecture.md)

## Design & Safety Model

1. **Three-layer facade:**
   - **Layer 1 (Core):** Top-level I/O and probe functions, `CodecFormat`, `DecodedImage` accessors, and the fluent `Pipeline<'a>` builder.
   - **Layer 2 (Context & Execution):** `ImgContext`, `ResourceBudget`, `ImgError`, sparse `64×64` `Mask`, bounded-memory `StreamPipeline`, and CPU/SIMD/parallel/`wgpu` backends.
   - **Layer 3 (Sub-crate seams):** Direct re-exports of `core`, `io`, `codec`, `raw`, `ops`, `ir`, `store`, `hal`, and optional `wgpu`.
2. **Zero-`unsafe` default:** Every crate in the workspace enforces `unsafe_code = "forbid"` via `[workspace.lints.rust]` (with `#![forbid(unsafe_code)]` on the library crates) except `libimg-simd` (isolated SIMD kernels behind safe, bounds-checked slices), `libimg-ffi` (isolated C-ABI boundary enforcing `#![deny(unsafe_op_in_unsafe_fn)]`, `#![forbid(clippy::undocumented_unsafe_blocks)]`, and `catch_unwind` at every `extern "C"` entrypoint), and `libimg-py` (isolated PyO3 / PEP 3118 `Py_buffer` boundary enforcing `#![deny(unsafe_op_in_unsafe_fn)]` and `#![forbid(clippy::undocumented_unsafe_blocks)]`). Even when `feature = "simd"` is compiled in, `CpuBackend::new()`, `ImgContext::new()`, and `StreamPipeline::new()` stay on the portable safe path until you explicitly opt in with `with_simd_enabled(true)` / `set_simd_enabled(true)`.
3. **Validate before allocate:** Container preflight (`B1–B10`), `ResourceBudget` checks, mask dimensions, geometry compatibility, and `wgpu` stage lowering run before pixel working buffers are allocated.
4. **No silent panics or `unwrap`s:** Public APIs return `ImgResult<T>` (`Result<T, ImgError>`) with structured, serializable, `Clone`-safe errors.
5. **Air-gapped runtime:** All 19 built-in codec families (18 always-declared plus `CodecFormat::Jxl` gated on `feature = "jxl"`), RFC 1950/1951 DEFLATE/zlib (`libimg_io::deflate`), ICC v2/v4 + H.273 CICP color management (`libimg_ops::icc`), and IEEE-754 binary16 conversion (`libimg_store::{f16_bits_to_f32, f32_to_f16_bits}`) run with zero third-party runtime codec, compression, color-management, or pixel/numeric crates (under the optional `wgpu` feature only, `naga` pulls `half` transitively for WGSL `f16`), enforced in CI by [`scripts/check-cleanroom`](../scripts/check-cleanroom) (`--check-cargo-tree`).

---

## Layer 1 — Core API

### Top-Level Functions

| Function | Target | Behavior |
|---|---|---|
| `open(path: impl AsRef<Path>) -> ImgResult<DecodedImage>` | non-`wasm32` | Calls `open_with(path, ResourceBudget::default())`. |
| `open_with(path: impl AsRef<Path>, budget: ResourceBudget) -> ImgResult<DecodedImage>` | non-`wasm32` | Validates `budget`, opens `path` read-only via `FileSource::open`, and decodes through `ImgContext::decode_source` (checking `max_bytes_read` and `B1–B10` preflight before buffering). |
| `save(image: &DecodedImage, path: impl AsRef<Path>) -> ImgResult<()>` | non-`wasm32` | Infers `CodecFormat` via `CodecFormat::from_path(path)` and delegates to `save_as`. |
| `save_as(image: &DecodedImage, path: impl AsRef<Path>, format: CodecFormat) -> ImgResult<()>` | non-`wasm32` | Encodes via `encode_format` **before** calling `std::fs::write`, so unsupported formats or encode errors never create or truncate `path`. |
| `probe(src: &[u8]) -> ImgResult<PreflightReport>` | all | Runs zero-pixel `B1–B10` container preflight under `ResourceBudget::default()`. |
| `probe_source<S: ByteSource + ?Sized>(source: &S) -> ImgResult<PreflightReport>` | all | Zero-copy when `source.as_slice()` is `Some`; otherwise wraps `source` in `MeteredSource` and reads at most `min(max_bytes_read, PREFLIGHT_HEADER_WINDOW)` (`64 KiB`) with `EINTR` retry and over-report rejection. |
| `decode_bytes(src: &[u8]) -> ImgResult<DecodedImage>` | all | Decodes `src` via `ImgContext::default_context()?.decode_bytes(src)`. |
| `decode_source<S: ByteSource + ?Sized>(source: &S) -> ImgResult<(DecodedImage, IoSnapshot)>` | all | Decodes `source` via `ImgContext::default_context()?.decode_source(source)` and returns I/O telemetry. |
| `encode_bytes(image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>>` | all | Encodes `image` into `format` via `encode_format`. |
| `decode_frames(src, budget) -> ImgResult<ImageSequence>` | all | Re-exported from `libimg-codec`; decodes animated/multi-frame sequences (GIF, APNG/PNG, WebP, AVIF/`avis`/still/`unci`, and multi-page TIFF/BigTIFF) under `budget`. |
| `decode_frames_source(source, budget) -> ImgResult<(ImageSequence, IoSnapshot)>` | all | Re-exported from `libimg-codec`; decodes an `ImageSequence` from a `ByteSource` with I/O telemetry (rejecting non-AVIF/HEIC ISOBMFF brands before buffering past the prefix window). |
| `encode_frames(seq, format) -> ImgResult<Vec<u8>>` | all | Re-exported from `libimg-codec` (plus `encode_frames_with_budget(seq, format, budget)`); encodes an `ImageSequence` (GIF, APNG, WebP, animated AVIF `avis`, multi-page TIFF). |
| `execute_masked_pipeline(image, mask, chain) -> ImgResult<(DecodedImage, ExecutionStats)>` | all | Runs a fused `OpChain` masked by `mask` under `ResourceBudget::default()`. |

### `PreflightReport`

Returned by `probe`, `probe_source`, `check_container_preflight`, `check_container_prefix_preflight`, and `check_source_preflight` without allocating pixel buffers:

- `container: ContainerKind` (`Png`, `Jpeg`, `Tiff`, `Gif`, `Webp`, `Isobmff`, `OpenExr`, `Jxl`, `Pnm`, `Qoi`, `Bmp`, `Tga`, `Hdr`, `Ico`, `Farbfeld`, `Dds`, `Psd`, `Raw`, `Unknown`)
- `width: Option<u32>`, `height: Option<u32>`
- `estimated_live_bytes: u64`
- `frames: u32`
- `progressive_scans: u32`
- `metadata_bytes: u64`
- `chunks_or_boxes_inspected: u64`
- `orientation: Option<Orientation>` (EXIF display orientation `1..=8`, when present)
- `has_gain_map: bool` (whether an ISO 21496-1, Ultra HDR XMP, or auxiliary HDR gain map was detected)

Note: TGA 2.0 detection relies on its trailing 26-byte footer (`TRUEVISION-XFILE.\0`), so an incomplete prefix (`> 64 KiB` non-slice `probe_source`) reports `ContainerKind::Unknown` until the full payload is inspected.

### `CodecFormat` & Codec Matrix

- `CodecFormat::id(self) -> &'static str` — canonical registry ID.
- `CodecFormat::from_extension(ext: &str) -> Option<Self>` — case-insensitive ASCII lookup, accepting an optional single leading `.` (e.g. `"png"`, `".PNG"`). Excludes headerless `.raw`.
- `CodecFormat::from_path(path: impl AsRef<Path>) -> ImgResult<Self>` — inspects `path.extension()` without touching the filesystem; returns `ImgError::UnsupportedFeature` on missing, non-UTF-8, or unknown extensions.
- `CodecFormat::from_id(id: &str) -> Option<Self>` — accepts all `from_extension` names (without a leading `.`) plus `"raw"` / `"bayer"` (`CodecFormat::Raw`) and `"openexr"` (`CodecFormat::Exr`).

| Variant | Feature | `from_extension` | Decode | Encode | `decode_source` path | `StreamEncoderSink` | `SeekTier` | Max bits |
|---|---|---|---|---|---|---|---|---|
| `Png` | `png` | `png`, `apng` | Yes | Yes | Stream (non-interlaced); buffer (Adam7) | Yes | `TierCSequential` | 16 |
| `Jpeg` | `jpeg`, `jpeg_encode` (`jpeg`) | `jpg`, `jpeg` | Yes | Yes (`jpeg_encode`: baseline 8-bit `SOF0` + `encode_jpeg_with_options`, `encode_jpeg_with_budget`) | Bounded buffer | No | `TierBMinusRestartScan` | 8 |
| `Pnm` | `pnm` | `pnm`, `pam`, `ppm`, `pgm`, `pbm` | Yes (P1–P7) | Yes (P5/P6/P7) | Stream | Yes | `TierBStrip1D` | 16 |
| `Qoi` | `qoi` | `qoi` | Yes | Yes | Stream | Yes | `TierCSequential` | 8 |
| `Tiff` | `tiff` | `tiff`, `tif` | Yes (TIFF/BigTIFF + `decode_tiff_pages`, `decode_tiff_frames`) | Yes (`Uncompressed`/`Lzw`/`Deflate`/`PackBits` + `encode_tiff_with_options`, `encode_tiff_pages*`, `encode_tiff_frames*`) | Stream (seekable non-DNG strip); buffer (other) | No | `TierBStrip1D` | 32 |
| `Webp` | `webp` | `webp` | Yes (+ `decode_webp_frames`) | Yes (+ `encode_webp_frames`) | Bounded buffer | No | `TierCSequential` | 8 |
| `Exr` | `exr` | `exr` | Yes | Yes (`Uncompressed`/`Rle`/`Zips`/`Zip`/`Piz` + `encode_exr_with_options`) | Bounded buffer | No | `TierBStrip1D` | 32 |
| `Gif` | `gif` | `gif` | Yes (+ `decode_gif_frames`) | Yes (+ `encode_gif_frames`) | Bounded buffer | No | `TierCSequential` | 8 |
| `Dng` | `dng` | `dng` | Yes (+ `develop_dng`, CFA & `LinearRaw`, `8..=16` uint & `16`/`24`/`32` float) | Yes (`encode_dng_payload` in `libimg::raw` for float/`LinearRaw`) | Bounded buffer | No | `TierATile2D` | 32 |
| `Bmp` | `bmp` | `bmp`, `dib` | Yes | Yes | Bounded buffer | No | `TierBStrip1D` | 8 |
| `Tga` | `tga` | `tga`, `targa` | Yes | Yes | Bounded buffer | No | `TierBStrip1D` | 8 |
| `Hdr` | `hdr` | `hdr`, `rgbe`, `pic` | Yes | Yes | Bounded buffer | No | `TierCSequential` | 32 |
| `Ico` | `ico` (`bmp`+`png`) | `ico` | Yes (+ `decode_ico_entries`) | Yes (+ `encode_ico_entries`) | Bounded buffer | No | `TierBStrip1D` | 8 |
| `Avif` | `avif` | `avif` | Yes (AV1, `avis` + `decode_avif_frames`, ISO/IEC 23001-17 `unci`) | Yes (+ `encode_avif_with_options`, `encode_avif_with_gain_map`, `encode_avif_with_budget`, `encode_avif_frames`, `encode_avif_frames_with_options`) | Bounded buffer | No | `TierCMinusMultiPass` | 10 (12 for AV1 Profile 2 decode, 16 for `unci` decode) |
| `Farbfeld` | `farbfeld` | `ff` | Yes (RGBA16) | Yes (RGBA16) | Yes | No | `TierBStrip1D` | 16 |
| `Dds` | `dds` | `dds` | Yes (DX9/DX10, BC1–BC5, BC7) | Yes (RGBA8/16F/32F) | Bounded buffer | No | `TierATile2D` | 32 |
| `Psd` | `psd` | `psd`, `psb` | Yes (flattened composite) | No | Bounded buffer | No | `TierCMinusMultiPass` | 32 |
| `Jxl` *(`#[cfg(feature = "jxl")]`)* | `jxl` | `jxl` | Yes (ISO/IEC 18181-1/2 Modular lossless; bare & `jxlc`/`jxlp`) | Yes (Modular lossless + `encode_jxl_with_budget`) | Bounded buffer | No | `TierCMinusMultiPass` | 16 |
| `Raw` | `raw` | `cr2`, `cr3`, `nef`, `arw`, `orf`, `rw2`, `raf`, `pef`, `srw`, `rwl`, `3fr`, `mos`, `erf`, `mrw` | Yes (CR2/CR3/NEF/ARW/ORF/RW2/RAF/PEF/SRW/RWL/3FR/MOS/ERF/MRW + `unpack_raw_bayer`) | `pack_raw_bayer` | Bounded buffer | No | `TierBStrip1D` | 16 |

Notes:
- `save` on `.pbm` maps to `CodecFormat::Pnm` and encodes via `encode_pnm` (`P5` for integer `Gray`, `P6` for integer `Rgb`, `P7` PAM otherwise). Use `encode_pam` to force `P7`.
- `save` on `.jpg`/`.jpeg` maps to `CodecFormat::Jpeg` and, when `feature = "jpeg_encode"` is enabled (default in `libimg-codec`, `libimg`, and `libimg-wasm` `web_default`/`full_raw_hdr`; excluded from `libimg-wasm` `minimal`), encodes baseline 8-bit ITU-T T.81 (`SOF0`) JPEG for interleaved `Gray8` (`4:0:0`) and `Rgb8`/`Rgba8` (alpha dropped; `JpegSubsampling::S420` default or `S444`, `quality` in `1..=100` defaulting to `85`, `0` and `> 100` rejected with `ImgError::MalformedContainer`, dimensions `1..=65535`), preserving non-empty ICC `APP2`, EXIF `APP1` / non-identity `Orientation`, and JPEG-format `GainMap` via `embed_jpeg_metadata` (single-pass when absent; `ImgContext::encode_bytes` enforces `self.budget`, and `encode_format`/`encode_bytes` drop non-JPEG gain maps while `encode_jpeg_with_budget` rejects them with `UnsupportedFeature`). When `jpeg_encode` is disabled, JPEG encoding returns `ImgError::UnsupportedFeature`.
- `save` on `.psd`/`.psb` maps to `CodecFormat::Psd` and `save` on `.cr2`/`.cr3`/`.nef`/`.arw`/`.orf`/`.rw2`/`.raf`/`.pef`/`.srw`/`.rwl`/`.3fr`/`.mos`/`.erf`/`.mrw` maps to `CodecFormat::Raw`; both return `ImgError::UnsupportedFeature` because those built-in container codecs are decode-only (for lossless DNG export of vendor RAW mosaics, use `libimg::raw::{arw_to_dng, cr2_to_dng, cr3_to_dng, erf_to_dng, mos_to_dng, mrw_to_dng, nef_to_dng, orf_to_dng, pef_to_dng, raf_to_dng, rw2_to_dng, rwl_to_dng, srw_to_dng, three_fr_to_dng}` or `raw_to_dng_with_options`). `configs/bench/corpus.lock.toml` locks 37 real `CC0-1.0` RAW/DNG fixtures across DNG (2), Sony ARW (2), Canon CR2 (1: 14-bit multi-slice), Canon CR3 (3: lossless, 2-tile C-RAW v1, C-RAW v2 DualPixel), Olympus/OM System ORF (2), Panasonic RW2 (4: V4, V5, V7, V8 2D-tiled), Fujifilm RAF (4: 2 lossless X-Trans, 1 lossless 2×2 Bayer, 1 lossy `RAFCompression = 3` X-Trans), Nikon NEF (5: 2× 14-bit lossless, 12-bit lossless, 12-bit lossy type 1, 14-bit lossy type 2), Pentax/Ricoh PEF (3: 12-bit packed, 12-bit lossless, 14-bit lossless), Samsung SRW (4: 14-bit unpacked LE, 12-bit packed BE/LE, 12-bit lossless `32772`), Leica RWL (2: 12-bit V4), Hasselblad 3FR (1: 16-bit lossless `Ss = 8`), Leaf MOS (1: 16-bit lossless `Compression = 99`), Epson ERF (1: 12-bit 10-in-16 packed), and Minolta MRW (2: 12-bit unpacked BE, 12-bit packed BE).
- **Animated AVIF (`avis`) & `unci` (`feature = "avif"`):** `is_avif_brand` routes `avif`, `avis`, and non-HEIC/HEVC `mif1`/`msf1`/`unif` ISOBMFF containers (excluding `heic`/`heix`/`hevc`/`hevx`/`heim`/`heis`/`hevm`/`hevs`). `decode_avif` decodes `meta`/`pitm` when present (including ISO/IEC 23001-17 `unci` items: `uncC` v0 + `cmpd` and `uncC` v1 `rgb3`/`rgba`/`abgr`, 8/16-bit unsigned BE/LE `Gray`/`GrayAlpha`/`Rgb`/`Rgba`, component/pixel/row/tile-component interleaving `0`/`1`/`3`/`4`, `pixel_size`/`row_align_size`/`tile_align_size`, `irot`/`imir`/`colr`, optional `auxl` alpha; unsupported modes such as `cmpC`, subsampling, blocking, or other bit depths/formats return `ImgError::UnsupportedFeature`) and falls back to frame 0 of `moov`/`trak` when `meta`/`pitm` is absent. `decode_avif_frames` decodes `moov`/`trak` `av01` sequences (`pict`/`vide` plus optional paired `auxv`/`auxl` alpha track with `prem`, `stts`/`stsc`/`stsz`/`stco`/`co64`, `elst` loop counts) or wraps a still `meta`/`pitm` image as a 1-frame `LoopCount::ONCE` sequence. `encode_avif_frames` / `encode_avif_frames_with_options` require full-canvas `(0, 0)` interleaved `U8`/`U16` frames (`1..=65535` px, `Gray`/`GrayAlpha`/`Rgb`/`Rgba`; `encode_avif_frames` and `encode_frames` default to 8-bit for `U8` and 10-bit when any frame is `U16`, matching `encode_avif`) and emit all-intra `avis`/`msf1` + `moov`/`trak` + `mdat` (1 ms timescale, optional alpha track, frame-0 ICC `colr prof`) with a shared-offset `meta`/`pitm` primary item for single-frame decoders. For still AVIF encoding, `AvifEncodeOptions { quality, alpha_quality, speed, bit_depth }` (defaults `85.0`, `90.0`, `8`, `AvifBitDepth::Eight`; `AvifBitDepth::{Eight, Ten}`) is accepted by `encode_avif_with_options(spec, data, opts)`, `encode_avif_with_gain_map(spec, data, opts, gain_map)` (delegating under `ResourceBudget::default()`), and `encode_avif_with_budget(spec, data, opts, gain_map, budget)` (re-exported from `libimg_codec` and `libimg`; mirrors `encode_jpeg_with_budget`, gating every plane, AV1 OBU, and ISOBMFF allocation through `ResourceBudget::check_alloc_bytes` and `max_total_bytes` prior to `try_reserve_exact`, while preserving optional unmodified AV1 `GainMap`, ICC `colr prof`, CICP `colr nclx`, `prem`, and `Exif` / `orientation`).
- **Multi-page & compressed TIFF (`feature = "tiff"`):** `decode_tiff_frames` / `encode_tiff_frames` provide `ImageSequence` naming parity alongside `decode_tiff_pages` / `encode_tiff_pages`, supporting classic TIFF and BigTIFF (LE/BE) multi-page decoding with heterogeneous page dimensions and pixel formats (`LoopCount::ONCE`, `decode_frames_source` streaming, cumulative per-page pixel/ICC/EXIF budget accounting). `TiffEncodeOptions { compression: TiffCompression }` (`Uncompressed` default / tag `1`, `Lzw` / tag `5`, `Deflate` at balanced level / tag `8`, `PackBits` / tag `32773`) configures lossless strip compression across `U8`, `U16`, and `F32` via `encode_tiff_with_options(spec, data, opts)`, `encode_tiff_pages_with_options(pages, opts)`, and `encode_tiff_frames_with_options(seq, opts)` (re-exported from `libimg_codec` and `libimg`; none of these three entrypoints take a custom `&ResourceBudget`—they enforce `ResourceBudget::default()` spec/metadata/strip-count limits and cap output growth against `max_live_bytes`, and `encode_tiff` delegates to `encode_tiff_with_options` so it likewise enforces `ResourceBudget::default()` end-to-end, matching `encode_tiff_pages` and `encode_tiff_frames`; use `encode_frames_with_budget` for a custom budget on uncompressed `ImageSequence` TIFF output). Multi-page encoding writes 0-based `PageNumber` (tag `297`, `SHORT[2]`) when `len > 1`; decoding treats `PageNumber` as advisory and never trusts it for frame counts or allocation.
- **OpenEXR (`feature = "exr"`):** `ExrEncodeOptions { compression: ExrCompression }` (`Uncompressed` / `0`, `Rle` / `1`, `Zips` / `2`, `Zip` default / `3`, `Piz` / `4`) configures single-part scanline OpenEXR v2 lossless encoding for `F32`/`F16` (`Gray`, `Rgb`, `Rgba`) via `encode_exr_with_options(spec, data, options)` (re-exported from `libimg_codec` and `libimg`; `encode_exr` delegates with `ExrEncodeOptions::default()`), preserving full HDR range (`> 1.0`, `< 0.0`, `-0.0`, `NaN`, `±Inf`).
- Resident `ByteSource`s (`as_slice() == Some(_)`) always decode zero-copy in `decode_source`.

### `DecodedImage`

Owned native-endian pixel raster with public fields `spec: ImageSpec`, `capabilities: DecodeCapabilities`, `data: Vec<u8>`, and `gain_map: Option<GainMap>`.

- **Constructors:** `DecodedImage::new(spec, capabilities, data) -> ImgResult<Self>` (verifies `data.len() == spec.buffer_bytes()`), `with_gain_map(self, gain_map: Option<GainMap>) -> Self`.
- **Accessors:**
  - `width(&self) -> u32`
  - `height(&self) -> u32`
  - `dimensions(&self) -> (u32, u32)`
  - `pixel_format(&self) -> PixelFormat`
  - `sample_type(&self) -> SampleType` (`U8`, `U16`, `F16`, `F32`)
  - `channel_layout(&self) -> ChannelLayout` (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`, `Bgr`, `Bgra`, `Cmyk`, `YCbCr`, `Cfa { pattern }`, `Custom { channels }`)
  - `bit_depth(&self) -> BitDepth` (validated `1..=32`; call `.bits()` for `u8`)
  - `is_planar(&self) -> bool`
  - `frame_count(&self) -> u32`
  - `as_bytes(&self) -> &[u8]`
  - `spec(&self) -> &ImageSpec` (includes `spec.color.icc_profile`, `spec.color.{primaries, transfer, alpha, cicp}`, `spec.has_gain_map`)
  - `capabilities(&self) -> &DecodeCapabilities`
  - `exif(&self) -> Option<&[u8]>`
  - `orientation(&self) -> Option<Orientation>`
  - `gain_map(&self) -> Option<&GainMap>`
- **Conversions:**
  - `samples_u16(&self) -> ImgResult<Vec<u16>>`
  - `samples_f32(&self) -> ImgResult<Vec<f32>>`
  - `to_rgba_f32(&self) -> ImgResult<Vec<[f32; 4]>>` (interleaved `U8`/`U16` `Gray`/`GrayAlpha`/`Rgb`/`Rgba`, and `F32` `Rgb`/`Rgba`)
  - `from_rgba_f32(target_spec, capabilities, rgba) -> ImgResult<Self>`

### Unified `Pipeline<'a>` & `ImagePipelineExt`

Create a pipeline via any of:
- `img.pipeline()` (via `ImagePipelineExt`; uses a default `ImgContext` on `run`)
- `img.pipeline_with(&ctx)` (via `ImagePipelineExt`)
- `ctx.pipeline(&img)`
- `Pipeline::new(&img)` / `Pipeline::with_context(&ctx, &img)`

Consecutive pointwise stages fuse into a single `OpChain` pass and compile algebraically via `OpChain::compile_with_budget` (max `4096` ops per `OpChain`). Spatial stages execute in declaration order. Intermediate buffers remain in RGBA `f32` (no intermediate `u8`/`u16` re-quantization), and the output preserves the source `PixelFormat`.

#### Pointwise stages

| Method | Lowered `Op` | Alpha behavior | `wgpu` support |
|---|---|---|---|
| `.op(op: Op)` | `op` (any `Op` variant) | Per `Op` | Depends on `CompiledStage` (see below) |
| `.exposure(ev: f32)` | `Op::Exposure { ev }` | Preserved | Yes |
| `.gamma(gamma: f32)` | `Op::Gamma { gamma: [g, g, g, 1.0] }` | `max(a, 0)^1` | No |
| `.invert()` | `Op::Invert` | Preserved | Yes |
| `.white_balance(scales: [f32; 3])` | `Op::WhiteBalance { scales }` | Preserved | Yes |
| `.levels(in_min, in_max, gamma, out_min, out_max)` | `Op::Levels` (RGB uniform, A `0..1`) | Clamped/identity on `[0, 1]` | No |
| `.threshold(threshold: f32)` | `Op::threshold_scalar(threshold)` | Preserved | No |
| `.srgb_to_linear()` | `Op::SrgbToLinear` | Preserved | Yes |
| `.linear_to_srgb()` | `Op::LinearToSrgb` | Preserved | Yes |
| `.premul()` | `Op::Premul` | Preserved | Yes |
| `.unpremul()` | `Op::Unpremul` | Preserved (zero-safe) | Yes |
| `.clamp(min: f32, max: f32)` | `Op::Clamp { min: [min; 4], max: [max; 4] }` | Clamped to `[min, max]` | Yes |
| `.color_matrix(matrix: [[f32; 3]; 3])` | `Op::ColorMatrix3x3 { matrix }` | Preserved | Yes |

Additional `Op` variants available via `.op(...)`: `Add`, `Mul`, `Fma`, `ColorMatrix4x4`, `RgbToLuma`, `Swizzle`, `MaskLerp` (all `wgpu`-supported), plus `Lut1D`, `DepthConvert`, and `Dither` (CPU-only).

#### Spatial stages

| Method | Lowered `SpatialOp` | Uses `.border(...)`? | Changes dims? | `wgpu` support |
|---|---|---|---|---|
| `.spatial(op: SpatialOp)` | `op` | No (keeps `op`'s own border) | Per `op` | `BoxBlur` / `SeparableGaussian` only |
| `.box_blur(radius: u32)` | `BoxBlur` (`radius <= 512`) | Yes | No | Yes (`radius == 0` is no-op) |
| `.gaussian_blur(sigma: f32)` | `SeparableGaussian` (`0.0..=256.0`) | Yes | No | Yes (`sigma == 0.0` is no-op) |
| `.sobel()` | `Sobel` | Yes | No | No |
| `.convolve3x3(kernel: [[f32; 3]; 3])` | `Convolve3x3` | Yes | No | No |
| `.crop(x, y, width, height)` | `Crop` | No | When `(width, height) != cur` | No |
| `.resize(width, height)` | `BilinearResize` | Yes | When `(width, height) != cur` | No |
| `.resize_bicubic(width, height)` | `BicubicResize` | Yes | When `(width, height) != cur` | No |
| `.resize_lanczos3(width, height)` | `Lanczos3Resize` | Yes | When `(width, height) != cur` | No |
| `.flip(horizontal, vertical)` | `Flip` | No | No | No |
| `.rotate90(quarter_turns: u32)` | `Rotate90` (clockwise) | No | When `quarter_turns % 2 == 1 && w != h` | No |
| `.auto_orient()` | `Flip` / `Rotate90` per `spec.orientation` | No | For orientations `5..=8` when `w != h` | No |

#### Color-management stages

- `.convert_to_srgb()` — converts RGB/RGBA pixels from the image's embedded ICC profile or `ColorInfo` to sRGB (`Primaries::Srgb`, `TransferFn::Srgb`), preserving alpha (CPU-only).
- `.convert_icc(icc: &[u8])` — converts to the target ICC profile bytes (validated against `max_metadata_bytes` and parsed via `ColorProfile` / `ColorTransform`; CPU-only).
- `.color_op(op: ColorOp)` — appends an explicit `libimg_ops::ColorOp` stage.
- **Direct ICC v2/v4 & CICP API** (re-exported from `libimg_ops` and `libimg`): `ColorProfile` exposes `color_space(&self) -> ProfileColorSpace` (`Rgb`, `Gray`, `Cmyk`, where `Cmyk` is supported as a source for `CMYK -> RGB` LUT transforms) and `rendering_intent(&self) -> RenderingIntent` (`Perceptual = 0` default, `RelativeColorimetric = 1`, `Saturation = 2`, `AbsoluteColorimetric = 3`). `ColorTransform::new_with_options(src, dst, options, budget)` accepts `ColorTransformOptions { rendering_intent: RenderingIntent, interpolation: ClutInterpolation }` (`ClutInterpolation::Tetrahedral` default, or `Trilinear`; `ColorTransform::new` delegates with defaults) and exposes `options()`, `is_identity()`, `scratch_bytes()`, `destination()`, `apply_rgba_f32_in_place`, `apply_f32`, `apply_u8`, and `apply_u16` (preserving source alpha verbatim when both layouts carry alpha, and unpremultiplying + sanitizing to `[0, 1]` when `AlphaMode::Premultiplied` drops alpha, including on identity transforms).

#### Configuration & execution

- `.border(mode: BorderMode)` — sets `Clamp` (default), `Zero`, or `Reflect` (reflect-101) for all border-aware convenience spatial stages regardless of call order. Use `.spatial(op)` for an independent per-stage border.
- `.mask(mask: &'a Mask)` — restricts output with a sparse `64×64` `Mask`:
  - `mask.dims()` must equal `image.dimensions()`, else `ImgError::MalformedContainer`.
  - Any spatial stage whose output dimensions differ from its input dimensions (even if a later stage resizes back) fails with `ImgError::MalformedContainer` before allocation or GPU lowering. Omit the mask or run a second pipeline with a post-op mask.
  - **Empty mask:** after validating all stages, specs, and (on `wgpu`) backend lowering, returns `image.clone()` without allocating working buffers.
  - **Pointwise-only:** executes directly through `CpuBackend::execute_opchain_f32` (4-path sparse tile culling, skipping `Empty` tiles).
  - **With spatial stages (partial mask):** runs the full chain in RGBA `f32`, then blends `lerp(base, processed, mask)` via `CpuBackend::execute_span_fn_f32` (or `GpuStage::MaskedLerp` on `wgpu`), avoiding double-masking of `PartialAlpha` pixels and keeping CPU/GPU semantics aligned.
  - **All-full mask:** skips the final blend pass.
- `.executor<E: TileExecutor>(executor: &'a E)` — selects the CPU backend with `executor` (replacing any prior backend). Because `TileExecutor` exposes generic `for_each_mut_band<T>` / `try_for_each_mut_band<T>` methods and is not directly dyn-compatible, `Pipeline` type-erases `executor` internally so `Pipeline<'a>` stays parameterized only by `'a`.
- `.wgpu(backend: &'a WgpuBackend)` *(`feature = "wgpu"`)* — selects the GPU compute backend (replacing any prior CPU executor), running in GPU-resident ping-pong buffers with a single final readback (and on-device `u8` packing for single-frame interleaved `RGB8`/`RGBA8`). Unsupported ops return `ImgError::UnsupportedFeature`.
- `.run(&self) -> ImgResult<DecodedImage>`
- `.run_with_stats(&self) -> ImgResult<(DecodedImage, PipelineStats)>`

`PipelineStats` fields:
- `pointwise_passes: usize` — fused pointwise passes executed (`0` when skipped).
- `spatial_passes: usize` — spatial stages executed (`0` when skipped).
- `raw_pointwise_ops: usize` — pointwise `Op` count before fusion.
- `fused_pointwise_stages: usize` — compiled micro-stage count after fusion.
- `cpu: ExecutionStats` — aggregated 4-path sparse tile stats across CPU pointwise passes and any final masked blend (zeroed on `wgpu`).
- `gpu: Option<GpuTransferStats>` *(`feature = "wgpu"`)* — `vram_peak_bytes`, `vram_live_bytes`, `h2d_bytes`, `d2h_bytes`, `compute_dispatches`, `readback_count`.

#### `Pipeline` CPU peak-memory check

Before allocating pixel buffers, `Pipeline` validates every intermediate `ImageSpec` with `budget.check_spec` and checks the maximum of:
- `cur_f32` (+ `4 B/tile` full-mask tag array when a full mask is synthesized),
- `src_f32 + dst_f32 + backend.spatial_op_scratch_bytes(...)` (+ retained full-mask tags) for each spatial stage,
- `2 * f32_bytes` for a final partial-mask blend (re-converting `base` after spatial stages finish so peak stays `2×`, not `3×`, for multi-stage chains),
- `out_f32 + out_spec.buffer_bytes_u64()` for final output packing.

After this conservative check passes, unmasked (or all-full-mask), coordinate-independent pipelines running on the default sequential executor over packed interleaved `U8`/`U16` RGB/RGBA avoid full-frame `Vec<[f32; 4]>` intermediates by executing single pointwise passes in L1-resident 512-pixel spans (or a 12 KiB Q20 LUT with exact-`f32` fallback for scalar `RGB8` `Affine4x4` on `>= 4,096` pixels) and streaming `[Pointwise?, SeparableBlur?, SeparableResize?]` tails through bounded row rings. Pipelines passed a custom `TileExecutor` (such as `RayonExecutor`) stay on the full-frame path.

---

## Layer 2 — Context, Budgets, Streaming & Backends

### `ImgContext`

Owns a shared `ResourceBudget`, `CodecRegistry`, `OpRegistry`, `Arc<StorePool>`, and `CpuBackend`.

- **Construction & config:** `new(budget)`, `default_context()`, `budget()`, `codecs()`, `codecs_mut()`, `register_codec_plugin(info, plugin)`, `unregister_codec(id)`, `ops()`, `ops_mut()`, `pool()`, `backend()`, `set_backend(backend)`, `with_simd_enabled(bool)`, `set_simd_enabled(bool)`, `simd_enabled()`.
- **I/O & probing:** `probe(src)`, `probe_source(source)`, `open(path)` *(non-`wasm32`)*, `decode_bytes(src)`, `decode_bytes_as(src, format)`, `decode_bytes_as_id(src, id)`, `decode_source(source)`, `encode_bytes(image, format)`, `encode_bytes_as_id(image, id)`, `decode_frames(src)`, `decode_frames_source(source)`, `encode_frames(seq, format)`, `save(image, path)` *(non-`wasm32`)*, `save_as(image, path, format)` *(non-`wasm32`)*. When `feature = "simd"` is compiled in and `simd_enabled()` is `true`, `decode_bytes` and `decode_bytes_as` (plus `decode_bytes_as_id`) forward SIMD opt-in to PNG, JPEG, WebP, TIFF, OpenEXR, AVIF, PNG-in-ICO, DNG, and camera RAW; `decode_source` forwards it to streaming PNG (and buffered `decode_bytes` paths); and `decode_frames` / `decode_frames_source` forward it to PNG/APNG, WebP, and AVIF/`avis`.
- **Pixel conversion:** `image_to_rgba_f32(image)`, `image_from_rgba_f32(target_spec, capabilities, rgba)` (SIMD-accelerated for interleaved `U8` `Rgb`/`Rgba` when `simd_enabled()`).
- **Pipelines:** `pipeline(image)`, `execute_masked_pipeline(image, mask, chain)`, `execute_masked_pipeline_with(image, mask, chain, executor)`, `execute_spatial_pipeline(image, op)`, `execute_spatial_pipeline_with(image, op, executor)`, `execute_store_masked_pipeline(store, mask, chain)`, and `execute_wgpu_masked_pipeline(gpu, image, mask, chain)` *(`feature = "wgpu"`)*.
- **Tiled store bridge:** `store_from_decoded(image)`, `decoded_from_store(store, rep)` (accepts `RepKind::Interleaved`, `Tiled`, or `CfaMosaic`; rejects `Planar` and `Pyramid`).

### Runtime Codec Plugins & Tier-2 IPC (`CodecPlugin`, `libimg::plugin`)

- **`CodecPlugin: Send + Sync`** (defined in `libimg-codec`, re-exported as `libimg::CodecPlugin`, `#![forbid(unsafe_code)]`): exposes `probe(&self, head: &[u8]) -> bool`, `preflight(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport>`, `decode(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage>`, and `encode(&self, image: &DecodedImage, budget: &ResourceBudget) -> ImgResult<Vec<u8>>`.
- **Registration & dispatch:** `ImgContext::register_codec_plugin(info, Arc<dyn CodecPlugin>)` validates the ID and `FormatProbe`, rejects `CodecOrigin::Builtin`, duplicates, and `can_decode == false && can_encode == false`. `unregister_codec(id)` removes both the `CodecRegistry` descriptor and any attached plugin. `probe`, `probe_source`, `decode_bytes`, and `decode_source` rank active decoding plugins against matching built-ins by descending `priority` (tie-breaking by ascending `id`), running built-in `B1–B10` preflight first and aborting oversized plugin headers on `> 64 KiB` non-slice sources before buffering the remainder. `decode_bytes_as_id` and `encode_bytes_as_id` dispatch to a registered plugin ID or built-in `CodecFormat` ID/alias.
- **Host-side validation:** `validate_plugin_preflight` and `validate_plugin_image` verify dimensions, exact `data.len() == spec.buffer_bytes()`, `tile_grid` against `max_tile_count`, `GainMap` consistency/bounds, `max_metadata_bytes`, and combined `max_live_bytes`/`max_total_bytes` (plus `max_decompressed_ratio` on decode and `check_alloc_bytes` on encode output) before returning.
- **Process-isolated Tier-2 IPC** *(non-`wasm32`, `#![forbid(unsafe_code)]`, no `dlopen`)*: `SubprocessCodecPlugin::new(PluginManifest, PluginLimits)` executes external one-shot binaries over length-prefixed `LIPC` v1 `stdin`/`stdout` frames (`PLUGIN_IPC_MAGIC = b"LIPC"`, `PLUGIN_IPC_VERSION = 1`, `12`-byte header). `SubprocessCodecPlugin::with_extra_probes` / `extra_probes` attach validated secondary `FormatProbe` rules (bounded to `PREFLIGHT_HEADER_WINDOW`) for multi-signature formats in `CodecPlugin::probe` without spawning a child. `PluginManifest` requires a valid SPDX `license` expression (`libimg::plugin::validate_spdx_expression`); `PluginLimits` clamps per-call request/response/metadata caps and `timeout` to the active `ResourceBudget`, drains `stderr` up to `max_stderr_bytes`, validates decode headers before allocating incrementally, and kills/reaps the child process on timeout, error, or drop. See [`plugins/README.md`](../plugins/README.md) and the standalone reference plugin [`plugins/libimg-plugin-example`](../plugins/libimg-plugin-example/Cargo.toml).
- **Native JPEG XL (`feature = "jxl"`):** enabled by default in `libimg-codec`, `libimg`, and `libimg-wasm` `full_raw_hdr` (omitted from `libimg-wasm` `minimal` and `web_default`, where `CodecFormat::Jxl` itself is cfg-gated out for `+0 B` WASM code delta). `decode_jxl` supports bare `0xFF 0x0A` codestreams and ISO/IEC 18181-2 ISOBMFF `JXL ` containers (`jxlc`, `jxlp`, `jxll`, uncompressed `Exif`, container `colr` `prof`/`rICC` ICC), `SizeHeader` + `ImageMetadata` (`Orientation`, bit depth, alpha, `xyb_encoded`, `ColorEncoding`), `B1–B10` preflight guards, and single-frame Modular lossless/near-lossless decoding (global/LF/group sub-images, `RCT`, `Palette`, `Squeeze`, MA trees with Gradient & Weighted predictors, Prefix Huffman + rANS + LZ77 hybrid entropy, 8/16-bit `Gray`/`GrayAlpha`/`Rgb`/`Rgba`). `encode_jxl` / `encode_jxl_with_budget` write lossless Modular JXL (8/16-bit `Gray`/`GrayAlpha`/`Rgb`/`Rgba`). VarDCT (lossy) frames, entropy-coded `want_icc` codestream ICC (after enforcing `max_metadata_bytes`), XYB, animation, and float/unsupported modes fail closed with `ImgError::UnsupportedFeature`; call `register_jxl_plugin` (below) to replace the built-in `CodecOrigin::Builtin` `"jxl"` entry with the Tier-2 `libimg-plugin-jxl` subprocess bridge for full VarDCT/F32 coverage when configured.
- **Tier-2 JPEG XL bridge** *(non-`wasm32`, `libimg::plugin`)*: `JXL_CODEC_ID` (`"jxl"`), `JXL_CODESTREAM_MAGIC` (`0xFF 0x0A`), `JXL_CONTAINER_MAGIC` (12-byte ISO BMFF `JXL ` box), `JXL_DEFAULT_PRIORITY` (`70`), `is_jxl_magic`, `jxl_codestream_probe`, `jxl_container_probe`, `JxlPluginOptions` (`djxl`, `cjxl`, `container`, `priority`, `can_decode`, `can_encode`), `jxl_plugin_manifest`, `jxl_subprocess_plugin`, and `register_jxl_plugin` register the standalone zero-dependency [`plugins/libimg-plugin-jxl`](../plugins/libimg-plugin-jxl/Cargo.toml) binary for both bare and containerized (`jxlc`/`jxlp`) JXL across `ImgContext::{probe, probe_source, decode_bytes, decode_source, open, decode_bytes_as_id, encode_bytes_as_id}`. `Probe`/`Preflight` run purely in Rust (including ISO/IEC 18181-1 `ImageMetadata` orientation, float/alpha/ICC flags, and pre-spawn animation rejection across `jxlc`/`jxlp` up to 512 B); `Decode`/`Encode` bridge external `djxl`/`cjxl` via lossless PAM/PPM/PGM (`Gray`/`GrayAlpha`/`Rgb`/`Rgba`, `U8`/`U16`) and PFM (`Gray`/`Rgb`, `F32`, `max_bit_depth = 32`), preserving ICC profiles (`-x icc_pathname` / `--icc_out`) and uncompressed ISO/IEC 18181-2 `Exif` boxes (single-frame), and return `ImgError::UnsupportedFeature` when the tool is absent.

### `ResourceBudget` Invariants

Every field must be strictly positive (`> 0`), and `max_live_bytes <= max_total_bytes` (checked by `ResourceBudget::validate()`). On `wasm32`, `ResourceBudget::default()` automatically applies `clamped_for_wasm32()`.

| Field | `default()` (native) | `strict()` | `clamped_for_wasm32()` cap |
|---|---|---|---|
| `max_width` | `65_536` | `16_384` | — |
| `max_height` | `65_536` | `16_384` | — |
| `max_pixels` | `268_435_456` (256 MiPx) | `67_108_864` (64 MiPx) | — |
| `max_live_bytes` | `2 GiB` | `256 MiB` | `2 GiB` (`WASM32_MAX_LIVE_BYTES`) |
| `max_total_bytes` | `4 GiB` | `512 MiB` | `3 GiB` (`WASM32_MAX_BYTES`) |
| `max_wall_ms` | `30_000` | `5_000` | — |
| `max_frames` | `10_000` | `1_024` | — |
| `max_ifd_entries` | `2_048` | `1_024` | — |
| `max_scans` | `64` | `16` | — |
| `max_decompressed_ratio` | `256` | `100` | — |
| `max_chunk_bytes` | `256 MiB` | `32 MiB` | `256 MiB` (`WASM32_MAX_CHUNK_BYTES`) |
| `max_recursion_depth` | `64` | `32` | — |
| `max_bytes_read` | `2 GiB` | `256 MiB` | `3 GiB` (`WASM32_MAX_BYTES`) |
| `max_range_requests` | `10_000` | `1_024` | — |
| `max_metadata_bytes` | `16 MiB` | `4 MiB` | — |
| `max_tile_count` | `1_048_576` | `65_536` | — |

`BudgetTracker` provides atomic `try_alloc`, `free`, `live_bytes`, `peak_live_bytes`, and `total_bytes` accounting against a `ResourceBudget`.

### Adversarial Preflight (`B1–B10`)

`check_container_preflight` / `probe` / `probe_source` inspect at most `PREFLIGHT_HEADER_WINDOW` (`64 KiB`) on non-slice sources before decoding:

- **B1** High-ratio decompression & forged header dimensions (`max_width`, `max_height`, `max_pixels`, `max_live_bytes`, `max_decompressed_ratio`).
- **B2** Extreme aspect ratios & integer overflow (checked arithmetic on `W × H × C × bpp` and strides).
- **B3** Progressive JPEG scan bombs (`max_scans`).
- **B4** Cyclic / deep TIFF, EXIF, and DNG IFD chains (`CycleGuard`, `max_ifd_entries`, `max_recursion_depth`, `max_tile_count`).
- **B5** Metadata chunk bombs (`iCCP`, `zTXt`, `iTXt`, `XMP`, `APPn`, out-of-line TIFF tags bounded by `max_metadata_bytes` before allocation).
- **B6** Multi-frame disposal bombs (`max_frames`).
- **B7** ISOBMFF recursive box nesting & `grid`/`iloc` amplification (`max_recursion_depth`, `max_tile_count`, checked offsets).
- **B8** JXL modular squeeze / spline / patch amplification bounds.
- **B9** OpenEXR corrupt chunk tables & `dataWindow` bounds.
- **B10** Truncated mid-entropy streams & malformed DNG opcodes (typed `MalformedContainer` / `BudgetExceeded`, including known-length lower-bound checks for PNM `P4–P7` and QOI before streaming output allocation).

### `ImgError`

All errors are `Clone + PartialEq + Eq + Serialize + Deserialize` and expose `kind()`, `limit()`, `observed()`, `offset()`, `code()`, `category()`, `retryable()`, and `context()`:

- `BudgetExceeded { kind: BudgetKind, limit, observed, offset, detail }`
- `MalformedContainer { kind, message, limit, observed, offset }`
- `UnsupportedFeature { message, offset }`
- `IoError { io_kind: IoErrorKind, message, offset }` (implements `From<std::io::Error>`)
- `CycleDetected { offset, step, depth, limit }`
- `Cancelled { reason }`
- `IntegerOverflow { operation, lhs, rhs, offset }`

### Bounded-Memory Streaming (`libimg::stream`)

For images larger than you want to materialize in memory, `StreamPipeline` executes `Decode -> PreOps -> Spatial -> PostOps -> Sink` in horizontal strips (default `DEFAULT_STREAM_STRIP_ROWS = 64`), enforcing `max_live_bytes` and `max_wall_ms` (on non-`wasm32-unknown-unknown` targets):

- `StreamPipeline::new(budget)`
- Builders: `with_strip_rows`, `with_output_format`, `with_opchain`, `with_pre_ops`, `with_spatial(StreamSpatial)`, `with_post_ops`, `with_simd_enabled` / `set_simd_enabled` / `simd_enabled`
- `StreamSpatial`: `Op(SpatialOp)` or `Unsharp { sigma, amount, threshold, border }`
- Runners: `execute_reader`, `execute_seekable`, `execute_row_decoder`, `execute_to_format`, `execute_seekable_to_format` → `ImgResult<StreamReport>`
- Sinks: `StreamEncoderSink` (`Png`, `Pnm`, `Qoi`), `NullStreamSink`, `SharedBuffer`, or custom `StreamSink`
- Convenience functions: `execute_stream_pipeline`, `execute_stream_to_format`

### Sparse Masks & Execution Backends

- **`Mask` (`64×64` tiles, `MASK_TILE_EDGE = 64`):** 4 canonical states (`Empty`, `Full`, `PartialBinary`, `PartialAlpha`) with `AlphaPrecision::U8` or `U16`. Construct via `Mask::new_empty`, `Mask::new_full`, `Mask::from_parts`, `MaskBuilder`, or `libimg::ir::{from_rect, from_rects, from_bitmap, from_rle, from_predicate, from_predicate_fn}`.
- **`TilePyramid` (`libimg::ir`):** budget-checked, pure-image RGBA `f32` mipmap pyramid (`PyramidConfig`, `PyramidLevel`, `MipDownsampleFilter::{Box2x2, Lanczos}`, `PyramidTileCoord` [alias of `libimg_ir::TileCoord`], `TileRange`, `TileRangeIter`, `downsample_box2x2_rgba_f32`, `next_mip_dims`, `estimate_bytes`, `build`/`from_rgba_f32`/`from_levels`, `select_level_for_scale`/`select_level_for_target`, `project_roi`, `tiles_for_roi`, `read_roi`/`copy_roi_into`/`read_tile`). Both `Box2x2` and `Lanczos` sanitize non-finite inputs and finite-overflow outputs (e.g. `f32::MAX` overshoot) to `0.0`; `project_roi` uses proportional `[0, bw) -> [0, lw)` mapping (which can differ by 1 px from chained right-biased odd-width `Box2x2` buckets at `>= 2` levels).
- **`SequentialExecutor`:** deterministic single-threaded default (native and `wasm32`).
- **`RayonExecutor`** *(`feature = "parallel"`)*: `RayonExecutor::new(threads)` (`threads >= 1`) and `RayonExecutor::from_profile(&TuningProfile)` bounded thread pool.
- **Dynamic HAL Tuning & Offline Simulation (`libimg::hal`):** `TargetCapabilities::detect()` / `probe_uncached()` dynamically probes `CpuIsaFeatures`, `CpuTopology` (cacheline, L1D/L2 from macOS `hw.perflevel0` or the highest-capacity/max-freq Linux `sysfs` P-core, logical/physical and P/E core counts, folding macOS `Super` + `Performance` into `performance_cores`), and optional `GpuCapabilities` (`MemoryArchitecture::{Unified, Discrete, Software}`) with zero hardcoded chip tables. `TuningProfile::for_capabilities(&caps)` (plus `with_overrides(TuningOverrides)`, `validate()`, `should_prefer_gpu(pixels)`, `gpu_buffer_plan(Option<&GpuCapabilities>)` → `GpuBufferPlan` with `GpuComputeTier`, `gpu_tile_sizing(Option<&GpuCapabilities>, Option<u32>)` / `TargetCapabilities::gpu_tile_sizing` / `GpuBufferPlan::tile_sizing_2d` → `GpuTileSizing`, and `TargetCapabilities::preferred_threads_for(CpuWorkloadKind)`) feeds `CpuBackend::{with_tuning_profile, set_tuning_profile}`, `TileKernelConfig`, and `RayonExecutor::from_profile` (`CpuBackend::new()` stays zero-syscall). For offline analytical modeling only, `SimulationTarget` (`ALL`: 22 Apple M1–M6 presets — 21 shipped Base/Pro/Max/Ultra tiers incl. `M2Max30Core`/`M2Max38Core`, `M5Ultra`, and base `M6`, plus speculative `M6MaxPlaceholder` with `is_placeholder = true`; `M5`/`M6` and placeholder marked `microarch_estimated = true`; `from_id` also accepts `"m2-max"` → `M2Max38Core`) and `SimulationSpec` supply explicit parameterized inputs to `TuningProfile::for_capabilities` and `libimg-bench simulate`, and are **never** consulted by `TargetCapabilities::detect()`.
- **SIMD** *(`feature = "simd"`)*: enables `libimg-hal/simd`, `libimg-raw/simd`, `libimg-io/simd`, and `libimg-codec/simd` (which implies `libimg-io/simd`); runtime-detected via `CpuCapabilities::detect()` (`SimdLevel`) and per-kernel hardware feature gates (81/81 kernels on `x86_64`: AVX2, AVX, BMI1/BMI2/LZCNT, FMA, F16C, PCLMULQDQ, SSE4.1/SSE4.2, plus compile-time `target_feature = "sse2"` for AV1 CDF decoding; 81/81 kernels on `aarch64`: runtime-detected NEON across all 80 non-CRC pixel/mask/stencil, Bayer & X-Trans RAW (incl. Sony ARW2 `arw2_unpack_row_u16`, Canon CR3 CRX `crx_inv53_{h,v_even,v_odd}_i32`, `crx_dequant{,_qp}_row_i32`, `crx_clamp_i32_to_u16`, `crx_decode_{ll_row,ll_row_pair,hp_row}`, Panasonic RW2 V5/V7 `rw2_unpack_lsb14_9_u16`, `bayer_rcd_{vh_dir,green}_row_f32`, `bayer_amaze_{hv,var}_row_f32`, `xtrans_green_phase_f32`, `xtrans_chroma_phase_f32`), DNG opcodes (`dng_fix_vignette_radial_row_f32`, `dng_gain_map_span_f32`), TIFF predictors (`tiff_{un,}predict_horizontal_row`, `tiff_{un,}predict_fp_row`), Adler-32, 16-bit byte-swap, PNG unfilter, JPEG, WebP VP8/VP8L, OpenEXR f16/DWA/PIZ, and AV1 kernels — with additive runtime-detected ARMv8.2 `dotprod` [`udot`, 128 B blocks] for `adler32_update` and `fp16` [`fcvtl` with exact signaling-NaN fallback — `scalar` in `exr_f16_to_f32_bits`, baseline NEON in `exr_dwa_idct_8x8_f16` — and `fcvtn` in `exr_f32_to_f16_bits`, matching `scalar`'s quiet-NaN truncation directly under default `FPCR`], plus 4-wide ILP / 128 B-cacheline unrolling and cold HDR sRGB fallbacks — plus runtime-detected ARMv8 `crc` for CRC-32; and 51/81 kernels on `wasm32` under compile-time `target_feature = "simd128"` for pixel/mask/stencil, Bayer RCD/AMaZE (`bayer_rcd_{vh_dir,green}_row_f32`, `bayer_amaze_{hv,var}_row_f32`), CR3 CRX 5/3 IDWT/dequant/clamp, RW2 `rw2_unpack_lsb14_9_u16`, Adler-32, 16-bit byte-swap, PNG unfilter, JPEG, WebP VP8/VP8L, OpenEXR PIZ `wdec14`, and AV1 DC/YUV/smooth/Paeth/2D-coeff kernels; `av1_inv_tx_2d_dc_u8` and `av1_decode_txb_sq_u8` delegate to dispatched `av1_inv_tx_2d_add_u8`/`av1_decode_coeffs_2d` off `x86_64`). Disabled at runtime by default; opt in via `ImgContext::with_simd_enabled(true)`, `StreamPipeline::with_simd_enabled(true)`, or `CpuBackend::new_simd()`.
- **`WgpuBackend`** *(`feature = "wgpu"`)*: `WgpuBackend::new()`, `WgpuBackend::with_gpu_tuning(GpuTuning)`, `WgpuBackend::max_texture_dimension_2d`, `WgpuBackend::plan_graph`, `WgpuBackend::plan_tiled_graph`, `WgpuBackend::run_graph_bayer_f32_tiled`, `WgpuBackend::run_graph_bayer_f32_tiled_stream`, `WgpuConfig` (incl. `enable_mappable_primary_buffers`), `GpuBackendSelection` (incl. `Metal`), `GpuMemoryArchitecture` (`Unified`, `Discrete`, `Software`), `GpuStagingMode` (`Auto`, `Staged`, `ZeroCopy`), `GpuTuning` (`for_adapter`, `validate`, `effective_budget`, `staging_capacity_for`; aggregate `memory_budget_bytes` stays decoupled from single-buffer `max_buffer_size`/`max_storage_buffer_binding_size`, which are enforced per buffer), `probe_default_adapter()`, `GpuStage` (`OpChain`, `SeparableConvolve`, `MaskedLerp`, `ToneMap`, `HighlightRecover` incl. `Guided`), GPU-resident `GpuImageHandle` (`RgbaF32`/`BayerF32`, internally `RwLock`-coordinated for concurrent `&GpuImageHandle` host-map vs. GPU submit) and `GpuGraph` / `GpuGraphOp` / `GpuGraphPlan` / `GpuGraphOutput` (`MAX_GPU_GRAPH_OPS = 256`, `required_halo`, pre-allocation `plan()` accounting for `MaskedLerp` slabs/uniforms, multi-pass demosaic/`Guided`/LTM scratch planes, and shrinking-graph compaction, cross-phase `GpuVramLedger` in `run_graph_*` incl. `run_graph_bayer_f32_pinned`, `0` intermediate readbacks), halo-overlapped 2D-tiled execution (`GpuTileConfig`, `GpuTilePlan`, `GpuTileRect`, `GpuTiledOutput`; reuses one GPU tile buffer set for 50+ MP RAWs with global GPU pre-passes for multi-tile `Guided` highlight recovery and `auto_lateral_ca`), `GpuStageTelemetry` (`t_upload_ns`, `t_shader_ns`, optional `TIMESTAMP_QUERY` `t_gpu_ns`, `t_readback_ns`), `PinnedStagingRing` (incl. `for_tuning`), `lower_compiled_opchain`, `lower_opchain_unfused`, plus facade helpers `gpu_capabilities_from_adapter`, `gpu_tuning_from_buffer_plan`, `gpu_tuning_from_profile`, `gpu_tile_config_from_sizing`, `gpu_tile_config_from_profile`, `build_smartraw_gpu_graph`, `develop_raw_wgpu`, `develop_raw_wgpu_tiled`, and `develop_raw_wgpu_tiled_stream` (supporting `hot_pixel`, `Rcd`, `Amaze`, `DualRcdAmaze`, `HighlightRecoveryMode::Guided`, `defringe` incl. `auto_lateral_ca`, and `ToneMapRolloffCurve::Sigmoid`; returning `UnsupportedFeature` for `dcp_profile`, non-identity `lens_profile`, `XTransDirectional`, and `XTransMarkesteijn`). The 3 core compute pipelines (`u8_to_f32`, `opchain`, `f32_to_u8`) compile eagerly at init and the 21 specialized compute pipelines compile lazily via `OnceLock`; zero-copy `MAPPABLE_PRIMARY_BUFFERS` uploads set `MAP_WRITE` while output/readback handles stay `MAP_READ`-only; `convolve_h`/`convolve_v` use `var<workgroup>` shared-memory tiling (`radius <= 20`, `14,500 B`) on `Unified`/`Discrete` GPUs and barrier-free direct global-memory variants on `Software` adapters, and the SmartRAW shaders (`hot_pixel`, `cfa_denoise`, `bayer_rcd`, `bayer_amaze`, `xtrans_demosaic`, `guided_highlight`, `defringe`, `raw_denoise`, `ltm_prep`, `ltm_box_h`, `ltm_box_v` with `MAX_SHARED_BOX_RADIUS = 56`, `ltm_apply`) keep `var<workgroup> <= 16,384 B` (all 24 built-in + 2 direct WGSL shaders are `naga`-validated and tested for Metal MSL `2.3` and `3.0` translation).

---

## Layer 3 — Sub-Crate Seams & Companion Crates

| Module | Crate | Role |
|---|---|---|
| `libimg::core` | `libimg-core` | `ImageSpec`, `PixelFormat` (`GRAY8`, `GRAY16`, `RGB8`, `RGBA8`, `RGBA16`, `RGBA_F16`, `RGBA_F32`), `ColorInfo`, `Cicp`, `Primaries`, `TransferFn`, `AlphaMode`, `ResourceBudget`, `BudgetTracker`, `ImgError`, `CodecRegistry`, `OpRegistry`, `DecodeCapabilities`, `SeekTier` |
| `libimg::io` | `libimg-io` | `ByteSource`, `SliceSource`, `MemorySource`, `StreamSource`, `FileSource` *(non-`wasm32`)*, `MeteredSource`, `IoMeter`, `IoSnapshot`, `ByteRange`, `RangeCoalescer`, `CoalescedSpan`, `SafeCursor`, `CycleGuard`, shared `isobmff` (ISO/IEC 14496-12 & 23008-12 `meta`) and `container` (TIFF/BigTIFF & RIFF, shared `TiffPredictor` `1`/`2`/`3` & `f16`/`f24`/`f32` IEEE helpers) bricks, `deflate::{Decompressor, Encoder, CompressionLevel, DeflateError, MAX_WINDOW_SIZE, decompress_deflate_bounded, decompress_zlib_bounded, decompress_zlib_into, decompress_zlib_with_budget, compress_deflate, compress_zlib, Adler32, Crc32, adler32, crc32}` (incl. `Decompressor::{with_simd_enabled, set_simd_enabled, simd_enabled}`, `Adler32::update_with_simd`, `Crc32::update_with_simd`; opt-in `libimg-io/simd`) |
| `libimg::codec` | `libimg-codec` | `CodecFormat`, `CodecDescriptor`, `CodecCapabilities`, `EncodePixelPolicy`, `FORMAT_DESCRIPTORS`, `RowSink`, `TileSink`, `TileRect`, `ImageBufferSink`, `StreamSinkAdapter`, `decode_rows_into`, `encode_format_with_budget`, `encode_slice_with_budget`, `CodecPlugin`, `validate_plugin_preflight`, `validate_plugin_image`, `DecodedImage`, `GainMap`, `Iso21496Metadata`, `parse_iso_21496_1`, `ImageSequence`, `ImageFrame`, `decode_frames`, `encode_frames`, `sequence::decode_frames_with_simd`, `sequence::decode_frames_source_with_simd`, `PreflightedBytes::decode_format_with_simd` *(opt-in `libimg-codec/simd`, implying `libimg-io/simd`)*, `AvifBitDepth`, `AvifEncodeOptions`, `decode_avif_frames`, `encode_avif_frames`, `encode_avif_frames_with_options`, `encode_avif_with_options`, `encode_avif_with_gain_map`, `encode_avif_with_budget`, `ExrCompression`, `ExrEncodeOptions`, `encode_exr_with_options`, `decode_tiff_frames`, `encode_tiff_frames`, `TiffCompression`, `TiffEncodeOptions`, `encode_tiff_with_options`, `encode_tiff_pages_with_options`, `encode_tiff_frames_with_options`, `embed_jpeg_icc`, `embed_jpeg_metadata`, `JpegEncodeOptions`, `JpegSubsampling`, `encode_jpeg_with_options`, `encode_jpeg_with_budget`, `decode_camera_raw*`, `develop_camera_raw`, `B1–B10` preflight, per-format `decode_*`/`encode_*`, `decode_auto`, `encode_format`, `stream::{RowDecoder, StreamRowDecoder, SeekableStreamRowDecoder, PngRowDecoder, StreamSink, StreamEncoderSink, ...}` (with `set_simd_enabled` on the three row decoders) |
| `libimg::raw` | `libimg-raw` | `CameraProfile`, `CameraRegistry`, `CameraRawFormat` (14 vendor formats: `Cr2`, `Cr3`, `Nef`, `Arw`, `Orf`, `Rw2`, `Raf`, `Pef`, `Srw`, `Rwl`, `ThreeFr` [serde `"3fr"`], `Mos`, `Erf`, `Mrw`), `CameraRawImage`, `CameraRawMetadata`, `decode_camera_raw`, `decode_camera_raw_with_simd`, `decode_camera_raw_source_with_simd`, `decode_camera_raw_source_with_bands` (`RawBandExecutor`, `RawBandTask`; bridged via `ImgContext::decode_camera_raw_source_with`), `decode_camera_raw_roi_source`, `decode_cr3_frame_source`, `preflight_camera_raw_source`, `{arw,cr2,cr3,erf,mos,mrw,nef,orf,pef,raf,rw2,rwl,srw,three_fr}_to_dng{,_with_options}`, `raw_mosaic_to_dng`, `raw_to_dng_with_options`, `DngImage`, `DngAnyImage`, `DngPayload`, `DngFloatMosaic`, `DngLinearBuffer`, `DngLinearSamples`, `DngSampleFormat`, `DngBandExecutors`, `DngMetadata` (incl. `masked_areas` `50830`, `default_crop` `50719`/`50720`, `orientation` `274`, `as_shot_white_xy` `50729`, `profile_tone_curve` `50940`), `decode_dng`, `decode_dng_with_simd`, `decode_dng_source_with_simd`, `decode_dng_source_with_bands`, `decode_dng_any*` (`RawF32BandExecutor`, `RawF32BandTask`; bridged via `ImgContext::decode_dng{,_any}_source_with`), `decode_and_develop_dng`, `decode_dng_roi_source`, `encode_dng`, `encode_dng_with_budget`, `encode_dng_payload`, DNG 1.3–1.6 `OpcodeList1/2/3` (`DngOpcode`, `DngOpcodeLists`, `OpcodeList`, `OpcodePolicy`, `parse_opcode_list`, `encode_opcode_list`, `apply_opcode_list*`, incl. `apply_opcode_list_with_simd`), DCP/LCP (`DngCameraProfile`, `ProfileToneCurve`, `ProfileToneCurveLut`, `xy_to_camera_neutral`, `HsvLut`, `HsvLutEncoding`, `LensCorrectionProfile`, `ResolvedDcpTransform`, `TcaModel`), SmartRAW ISP (`SmartRawOptions`, `SmartRawPreset`, `HighlightRecoveryMode` (incl. `Guided`), `HighlightRecoveryParams`, `HotPixelParams`, `DefringeParams`, `RawDenoiseParams`, `RawToneMap`, `normalize_mosaic_f32`, `normalize_mosaic_rect_f32_into`, `suppress_hot_pixels_cfa`, `defringe_rgba_f32`, `denoise_cfa_plane`, `denoise_chroma_rgba_f32`, `denoise_rgba_f32`, `recover_highlights_rgba_f32`, `recover_highlights_rgba_f32_with_budget`), multi-frame burst HDR/denoise merge (`merge_raw_burst`, `merge_raw_burst_f32`, `BurstFrame`, `BurstFrameF32`, `BurstMergeOptions`, `BurstMergeOutput`, `BurstMergeStats`, `MAX_BURST_{FRAMES,EV_ABS,ALIGN_RADIUS,BLOCK_SIZE}`; also re-exported at `libimg::`), `demosaic_bayer`, `demosaic_bayer_with_simd`, `demosaic_xtrans`, `demosaic_xtrans_with_bands` (bridged via `ImgContext::demosaic_xtrans_with`), `develop_raw`, `develop_raw_with_simd`, `develop_raw_pixels_with_simd` *(opt-in `libimg-raw/simd`, implying `libimg-io/simd`)*, `DemosaicAlgorithm` (incl. `Rcd`, `Amaze`, `DualRcdAmaze`, `XTransBilinear`, `XTransDirectional`, `XTransMarkesteijn`), `DevelopParams`, `XTransPattern`, packed Bayer/X-Trans unpack/pack (incl. `unpack::unpack_packed_rows_to_ne_bytes`) |
| `libimg::ops` | `libimg-ops` | `Op` (incl. `ToneMap`), `OpKind`, `ToneMapCurve`, `ToneMapParams`, `PreparedToneMap`, `LocalToneMapParams`, `apply_tone_map_rgba_f32`, `apply_local_tone_map_rgba_f32`, `ToneMapRolloffCurve` (incl. `Sigmoid`), `ToneMapRolloffParams`, `PreparedToneMapRolloff`, `LocalToneMapRolloffParams`, `DEFAULT_TONE_MAP_SHOULDER`, `validate_tone_map_rolloff`, `eval_tone_map_rolloff`, `apply_tone_map_rolloff_rgba_f32`, `apply_local_tone_map_rolloff_rgba_f32`, `ColorOp`, `ColorProfile`, `ColorTransform`, `ColorTransformOptions`, `ProfileColorSpace`, `RenderingIntent`, `ClutInterpolation`, `apply_color_op_rgba_f32`, `estimate_color_transform_scratch_bytes`, `SpatialOp` (incl. `BicubicResize`, `Lanczos3Resize`), `ResampleFilter`, `ResampleTable`, `BorderMode`, `Lut1D`, `PorterDuff` (`Over`, `In`, `Out`, `Screen`, `Multiply`), `gaussian_kernel_1d` |
| `libimg::ir` | `libimg-ir` | `Mask`, `MaskBuilder`, mask algebra/morphology/topology (`union`, `intersect`, `dilate`, `erode`, `feather_gaussian`, `connected_components`, `signed_distance`, etc.), `OpChain`, `CompiledOpChain`, `DagGraph`, `CompiledDag`, `DagPlan`, `TileByteMap`, `TilePyramid`, `PyramidLevel`, `PyramidConfig`, `MipDownsampleFilter`, `TileCoord` (re-exported as `libimg::PyramidTileCoord`), `TileRange`, `TileRangeIter`, `downsample_box2x2_rgba_f32`, `next_mip_dims` |
| `libimg::store` | `libimg-store` | 64-bit tile-epoch `ImageStore`, 4-tier LRU `StorePool`, `EvictionTier`, `RepKind`, `RepMask`, `TileCoord`, `TileData`, `TileSource`, `FnTileSource`, `IdleSyncPolicy`, `IdleStepReport`, `MipDamage`, `StoreTelemetry`, `f16_bits_to_f32`, `f32_to_f16_bits` |
| `libimg::hal` | `libimg-hal` | `CpuBackend`, `CpuCapabilities`, `CpuIsaFeatures`, `CpuTopology`, `CpuWorkloadKind`, `GpuCapabilities`, `GpuComputeTier`, `GpuBufferPlan`, `GpuTileSizing`, `MemoryArchitecture`, `TargetCapabilities`, `TuningProfile`, `TuningOverrides`, `SimulationTarget`, `SimulationSpec`, `SimdLevel`, `TileKernelConfig`, `PartialBinaryDispatchMode`, `ExecutionStats`, `TileExecutor`, `SequentialExecutor`, `RayonExecutor` *(`parallel`)* |
| `libimg::wgpu` | `libimg-wgpu` *(`wgpu`)* | 24 Naga-validated WGSL compute shaders (plus 2 direct `Software` convolution variants; MSL 2.3/3.0 tested), `WgpuBackend`, `GpuTuning`, `GpuImageHandle`, `GpuGraph`, `GpuGraphOp`, `GpuGraphPlan`, `GpuGraphOutput`, `GpuTileConfig`, `GpuTilePlan`, `GpuTileRect`, `GpuTiledOutput`, `GpuXTransPattern`, `GpuXTransDemosaicParams`, `GpuHotPixelParams`, `GpuCfaDenoiseParams`, `GpuDefringeParams`, `GpuRawDenoiseParams`, `GpuStage`, `GpuStagingMode`, `GpuMemoryArchitecture`, `GpuStageTelemetry`, `GpuTransferStats`, `GpuTimingBreakdown`, `GpuBenchmarkRequest`/`Report`, `PinnedStagingRing`, `MAX_SHARED_BOX_RADIUS`, `ValidatedShader` |

**M18–M19 (`0.1.0`) `libimg-raw` additive fields & RAW/DNG contracts:**
- **Additive struct fields (all `#[serde(default)]`; `skip_serializing_if` preserves compact wire output when absent/default except on the three `SmartRawOptions` booleans):** because these `0.1.0` structs are not `#[non_exhaustive]`, Rust callers constructing `DngMetadata`, `DngWriteOptions`, `DngCameraProfile`, `SmartRawOptions`, or `RawDenoiseParams` as literals should use `..Default::default()` (or initialize the new fields; `CameraRawMetadata` is returned by preflight/decode):
  - `CameraRawMetadata`: `active_area: Option<[u32; 4]>`, `default_crop: Option<[u32; 4]>`, `serial_number: Option<String>`, `color_space: Option<u16>`, `lens_info: Option<[f32; 4]>`, `contrast_curve: Option<Vec<u16>>`, `dynamic_range: Option<u16>`.
  - `DngMetadata`: `masked_areas: Vec<[u32; 4]>`, `default_crop: Option<[u32; 4]>`, `orientation: Option<u16>`, `xtrans_pattern: Option<XTransPattern>`, `is_linear_raw: bool`, `samples_per_pixel: u16` (default `1`), `sample_format: DngSampleFormat` (default `Uint`), `as_shot_white_xy: Option<[f32; 2]>`, `profile_tone_curve: Option<ProfileToneCurve>`.
  - `DngWriteOptions`: `simd_enabled: bool` (default `false`; bit-exact opt-in for Deflate TIFF predictors `2`/`3` and float sample packing under `libimg-raw/simd`, which now forwards `libimg-io/simd`).
  - `DngCameraProfile`: `tone_curve: Option<ProfileToneCurve>`.
  - `SmartRawOptions`: `apply_profile_tone_curve: bool`, `apply_default_crop: bool`, `refine_black_from_masked_areas: bool` (all default `false`), plus `hot_pixel: HotPixelParams` and `defringe: DefringeParams` (both default off with `skip_serializing_if` to preserve bit-exact baseline output and compact wire format).
  - `RawDenoiseParams`: `detail_preserve: f32`, `chroma_balance: f32`, `post_luma_strength: f32` (all default `0.0` to preserve bit-exact baseline output).
- **DNG 1.4–1.6 & camera RAW semantics:** `ProfileToneCurve` (`50940`) is evaluated inside `DngCameraProfile` directly on **linear** ProPhoto RGB values clamped to `[0.0, 1.0]` (after `BaselineExposure` and `ProfileLookTable`, before converting to linear sRGB), not in gamma-1.8/2.2-encoded ProPhoto RGB; callers needing gamma-encoded evaluation should pre-encode/decode around `ProfileToneCurveLut::apply_rgb`. For 1-channel monochrome `LinearRaw` DNGs (`PhotometricInterpretation = 34892`, `SamplesPerPixel = 1`), a 1-entry `AsShotNeutral` (`50728`) is replicated to `[v, v, v]` and a `1×3` `ColorMatrix1` (`50721`, 3 entries) is validated and yields `color_matrix_1 = None`. For 6×6 X-Trans DNGs, `encode_dng*` emits `BlackLevelRepeatDim` (`50713`) `[1, 1]` when uniform or `[6, 6]` mapped through `XTransPattern` when non-uniform (and Fujifilm RAF `0xF00A` validates/maps all 36 entries, swapping `G1`/`G2` on odd `crop.top`). Fractional `DefaultCropOrigin`/`DefaultCropSize` sums strictly exceeding the active-area limit are rejected via exact `u128` rational arithmetic before rounding. Nikon NEF `0x0084` `LensInfo` maps manual-lens `0/0` rationals to `0.0` (rejecting `n/0`), `0x008C` `ContrastCurve` is capped at `4096` `SHORT` / `8192` `BYTE`|`UNDEFINED` bytes, and `Compression = 34713` supports headerless 12/14-bit lossless DPCM (`0x0096` `(0x46, 0x30)`), 12-bit lossy type 1/2 (`(0x44, 0x10)` / `(0x44, 0x20)`, observed categories `0..=9`; unobserved `1111111` fails closed), and 14-bit lossy type 2 (`(0x44, 0x20)` 257-knot piecewise-linear curve, observed categories `0..=12`; unobserved `111111111` fails closed), while `NEFCompression` `8`/`13`/`14`, other headerless `34713` versions, and encrypted Nikon `02xx` WB remain `UnsupportedFeature` / undecrypted. Fujifilm RAF `0x4953` supports lossless `RAFCompression = 2` (`version = 1`) for both 6×6 X-Trans (`raw_type = 16`) and 2×2 Bayer (`raw_type = 0`, `block_size % 4 == 0`), plus 4-slot near-lossless `RAFCompression = 3` (`version = 0`) for 6×6 X-Trans (`RAFCompression = 3` on 2×2 Bayer remains `UnsupportedFeature`). Canon CR3 supports lossless CRX (`0x0100`/`0x0200`), C-RAW v1 (3-level LeGall 5/3 IDWT with multi-tile border overlap) and C-RAW v2 (per-tile adaptive QP map), DualPixel multi-frame containers (`metadata.frames == 2`, selectable via `decode_cr3_frame_source`), seekable tile ROI, and `CMT1`–`CMT4`/`CTMD` MakerNote metadata (`ColorData` WB/black level, `SensorInfo` crop, `LensInfo`, body serial). Olympus/OM System ORF supports `IIRO`/`MMOR`/`IIRS` (including two-field interlaced 12-bit MSB strips), 12/14-bit compressed ORF, seekable strip ROI, and `OLYMP\0`, `OLYMPUS\0` v3, and `OM SYSTEM\0\0\0` v4 MakerNotes (`0x2010`/`0x2020`/`0x2040`). Panasonic RW2 and Leica RWL (`0x0055` magic with Leica `Make`) support `RawFormat` `1`/`4`/`5`/`6`/`7`/`8` (including `0x4000`/`0x1FF8`-rotated V4/V5 with 12-bit V4 output clamped to `0..=4095`, 11-px/16-B V6, SIMD 14-bit V5/V7 unpack, and 2D-tiled 12/14/16-bit Huffman + 2×2 DPCM V8 with seekable tile ROI) and `PanasonicRaw`/embedded-EXIF MakerNote metadata. Canon CR2 parses `0x00E0` `SensorInfo`, `0x4001` `ColorData` (`582`/`692`-word WB/black level), `0x000C` serial, and `0x00B4` color space (3-component YCbCr sRAW/mRAW remains `UnsupportedFeature`). Pentax/Ricoh PEF supports packed `1`/`32769`/`32773` and lossless 12/14-bit `65535` (per-file embedded `0x0220` Huffman table, `AOC\0` and `PENTAX \0` MakerNotes). Samsung SRW supports `32769` unpacked 16-bit LE (masked to `BitsPerSample`), `32770` packed 12-bit BE/LE without `0xA010`, and `32772` lossless 12-bit Huffman DPCM (with `0xA020`-unkeyed MakerNote WB/black level, `0xA010` `SensorAreas`, and `NX3000`/`NX3300`/`NX mini` `33422` placeholder CFA correction; `32770` with `0xA010` V2 and `32773` V3 remain `UnsupportedFeature`). Hasselblad 3FR supports `Compression = 7` 1-component `Ss = 8` paired lossless JPEG (32-bit LE words MSB-first, clamping single-strip uncompressed `StripByteCounts == w * h * 2` to EOF) plus standard `Ss = 1..=7` and uncompressed `1`. Leaf MOS supports `0x8606` `PKTS` metadata (incl. `NeutObj_neutrals`) with stripped or single-column tiled `Compression = 99` LJPEG-92 (`DRI`, `0`-based `SOF3` / `1`-based `SOS`) and uncompressed `1`. Epson ERF supports `32769` 10-pixels-per-16-bytes 12-bit MSB packing and `EPSON\0\x01\0` MakerNote (`0x020B`/`0x020C`/`0x0401`/`0x0E80`). Minolta MRW supports `\0MRM` (`PRD`/`WBG`/`TTW`) `0x52` unpacked 16-bit BE and `0x59` packed 12-bit MSB. Sony ARW2 `0x7010` `SonyToneCurve` scales 14-bit knees (`0..=16384`) `>> 2` into `0..=4096`, promotes `BitsPerSample < 14` to `14`, and clamps output samples to `16383`; tiled 4-component 2×2 Bayer-quad LJPEG-92 scans are de-interleaved to the full mosaic; inline-only `SR2SubIFD` windows omitting the trailing 4-byte `next_ifd` are accepted when every tag fits inline (`<= 4` bytes).

Companion workspace crates (not re-exported by `libimg`):
- `libimg-simd` — isolated SIMD kernels consumed by `libimg-hal`, `libimg-io`, `libimg-raw`, and `libimg-codec` under their opt-in `simd` features (`libimg-hal/simd`, `libimg-io/simd`, `libimg-raw/simd`, `libimg-codec/simd`, all enabled by `libimg/simd`; `libimg-wasm` does not enable or depend on `libimg-simd`).
- `libimg-ffi` — C99 ABI shared/static library (`cdylib`, `staticlib`, `rlib`, `LIBIMG_FFI_ABI_VERSION = 1`) and `include/libimg.h` over the Layer-1 `libimg` API, including additive M6 types (`LibimgPrimaries`, `LibimgTransferFn`, `LibimgAlphaMode`, `LibimgColorSpace`), metadata/color entrypoints (`libimg_preflight_has_gain_map`, `libimg_image_icc_profile`, `libimg_image_exif`, `libimg_image_orientation`, `libimg_image_has_gain_map`, `libimg_image_color_space`, `libimg_image_convert_to_srgb`, `libimg_image_convert_icc`, `libimg_image_auto_orient`), additive M9 multi-frame/multi-page sequence types and entrypoints (`LIBIMG_LOOP_INFINITE = 0u`, `LibimgFrameDisposal`, `LibimgFrameBlend`, `LibimgSequenceInfo`, `LibimgFrame`, opaque `LibimgSequence`, `libimg_decode_frames`, `libimg_sequence_new`, `libimg_encode_frames`, `libimg_sequence_{width,height,loop_count,len,frame,free}`), and `libimg_decode_bytes_as` / `libimg_encode_bytes` routed through `ImgContext::{decode_bytes_as_id, encode_bytes_as_id}` (supporting farbfeld, DDS, PSD, and camera RAW containers).
- `libimg-py` — PyO3 Python bindings (`cdylib`, `rlib`, `maturin` `pyproject.toml`, opt-in `extension-module` feature) exposing module `libimg` with `ResourceBudget`, `PreflightReport` (incl. `orientation`, `has_gain_map`), frozen `GainMap`, `Image` (incl. `icc_profile`, `exif`, `orientation`, `has_gain_map`, `gain_map`, `color_primaries`, `transfer_function`, and read-only zero-copy PEP 3118 `(H, W, C)` buffer protocol for single-frame interleaved rasters; `'B'`/`'H'`/`'e'`/`'f'`), frozen `ImageFrame` and `ImageSequence` (`loop_count=None` for infinite, `>= 1` for finite, `__len__`/`__getitem__`/`__reversed__`/`encode`; `ImageSequence` intentionally omits PyO3's `sequence` option so it keeps `Py_mp_length` instead of `Py_sq_length`, preventing CPython's `PySequence_GetItem` from double-adding `len` on negative indices before `__getitem__` normalizes them — `len()`, `PyObject_Length`, iteration, `PySequence_Check`, and `reversed()` work, while C-API `PySequence_Size` is unavailable; decoded `ImageFrame.image` normalizes `frame_count` to `1` for direct `memoryview` / NumPy export) with GIL-released `decode_frames` and `encode_frames`, immutable fluent `Pipeline` (incl. `resize_bicubic`, `resize_lanczos3`, `auto_orient`, `convert_to_srgb`, `convert_icc`; each builder method returns a new `Pipeline`), GIL-released I/O/codec/pipeline calls, and typed Python exceptions (`MemoryError`, `ValueError`, `NotImplementedError`, `OSError`, `OverflowError`, `RuntimeError`).
- `libimg-wasm` — `wasm-bindgen` bindings (`minimal` with `png` + decode-only `jpeg`, `web_default` adding `jpeg_encode` + `frames` + web codecs, and `full_raw_hdr`), exposing `WasmProbeReport::has_gain_map`, `WasmDecodedRgba8::{color_primaries, transfer_function, has_gain_map, has_icc_profile, has_exif}`, `#[cfg(feature = "frames")]` multi-frame/multi-page `WasmImageFrame`, `WasmImageSequence`, and `decode_frames` / `encode_frames` (plus `*_raw`, on `WasmEngine` and top-level in `web_default` and `full_raw_hdr`; excluded from `minimal` to preserve its Brotli q9 size budget), and `#[cfg(feature = "raw")]` `develop_camera_raw_to_rgba8` (on `WasmEngine` and top-level in `full_raw_hdr`).
- `libimg-agent` — `libimg` CLI (`probe`, `ops`, `plan`, `run`, `convert`, `preview`, `diff`, `mcp`) and Draft 2020-12 JSON schemas.
- `libimg-bench` & `libimg-bench-schema` — declarative benchmark harness, unified `sota` comparative runner (`configs/bench/suites/m20_sota.toml` + `BenchRecord::SotaResult` / `STRICT` `sota_results` table & `v_sota_latest` view), backward-compatible SQLite telemetry (incl. `TargetCapabilities`/`UnifiedMemory` columns on `machines` and `psnr_db`/`stripe_psnr_db`/`fc_rms`/`de00_mean`/`hl_rmse`/`output_sha256` on `results`), zero-CDN static `/bench` dashboard exporter (`#/overview`, `#/leaderboard`, `#/color`, `#/wasm`, `#/cut`, `#/compare`, `#/safety`, with `prefers-color-scheme` + light/dark toggle), and offline analytical `simulate` roofline/crossover analyzer (paired with optional local [`scripts/bench_apple_silicon.sh`](../scripts/bench_apple_silicon.sh)).
- `libimg-test` — shared workspace test helpers.

## `wasm32` Portability

- `open`, `open_with`, `save`, `save_as`, `ImgContext::{open, save, save_as}`, `FileSource`, and `libimg::plugin` (`SubprocessCodecPlugin`, `PluginManifest`, `PluginLimits`, and the Tier-2 JXL bridge helpers) are gated on `#[cfg(not(target_arch = "wasm32"))]`.
- `CodecFormat::{from_extension, from_path}`, `CodecPlugin`, `probe`, `probe_source`, `decode_bytes`, `decode_source`, `encode_bytes`, `Pipeline`, `ImgContext`, and `StreamPipeline` compile on `wasm32-unknown-unknown` under both `--no-default-features` and `--all-features`.
- `ResourceBudget::default()` applies `clamped_for_wasm32()` on `wasm32`, capping limits strictly below `4 GiB` (`2 GiB` live, `3 GiB` total/read caps, `256 MiB` chunk; `default().max_bytes_read` remains `2 GiB`).
