# libimg

Safe, portable, budget-enforced Rust image **read / write / manipulate** library and declarative benchmark suite (`MIT OR Apache-2.0`, Rust 2024, MSRV `1.90`).

- **Rustdoc API Reference:** <https://libimg.github.io/libimg/api/libimg/>
- **Full API & Budget Guide:** [`docs/api.md`](docs/api.md)
- **Plugin SDK & Tier-2 IPC Guide:** [`plugins/README.md`](plugins/README.md)
- **Testing & Subset Runner Guide:** [`docs/testing.md`](docs/testing.md)
- **Live Benchmark Dashboard:** <https://libimg.github.io/libimg/bench/>
- **Architecture Spec:** [`specs/architecture.md`](specs/architecture.md)
- **Benchmark & SQLite Telemetry Spec:** [`specs/benchmarks.md`](specs/benchmarks.md)

Every workspace crate enforces `unsafe_code = "forbid"` (via `[workspace.lints.rust]`, and `#![forbid(unsafe_code)]` on the library crates) except the opt-in, isolated `libimg-simd` kernel crate (disabled at runtime by default even when the `simd` feature is compiled in), the isolated `libimg-ffi` C-ABI boundary crate (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![forbid(clippy::undocumented_unsafe_blocks)]`, `catch_unwind` at every `extern "C"` entrypoint), and the isolated `libimg-py` PyO3 / PEP 3118 buffer-protocol boundary crate (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![forbid(clippy::undocumented_unsafe_blocks)]`). Every probe, decode, and pipeline validates untrusted inputs against a `ResourceBudget`—covering adversarial container bomb classes `B1–B10`—before allocating pixel buffers.

**Air-gapped runtime (M13–M25):** All 19 built-in codec families (18 always-declared plus native clean-room Modular + lossy VarDCT/XYB JPEG XL under `feature = "jxl"`)—along with RFC 1950/1951 DEFLATE/zlib (`libimg_io::deflate`), ICC v2/v4 + H.273 CICP color management & soft-proofing (`libimg_ops::icc`), IEEE-754 binary16 conversion (`libimg_store`), ISO/TS 21496-1 UltraHDR gain maps (`libimg_codec::ultrahdr`), OpenEXR `DWAA`/`DWAB` encode & decode, and AV1/AVIF encode & decode—are implemented clean-room in-house with **zero** third-party runtime codec, compression, color-management, or pixel/numeric crates (under the optional `wgpu` feature only, `naga` pulls `half` transitively for WGSL `f16`). External codec crates remain strictly in `[dev-dependencies]`, `libimg-test`, and `libimg-bench` as black-box differential oracles and benchmark comparators; [`scripts/check-cleanroom`](scripts/check-cleanroom) (`--self-test` and `--check-cargo-tree`, wired into [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforces a 78-crate blocklist across runtime `Cargo.toml` manifests, `crates/*/src/`, and 15 resolved `cargo tree --locked -e normal` profiles.

**Pure-image architecture, color science, SmartRAW / GPU & Apple Silicon (M17–M25):** Shared `libimg_io::{isobmff, container}` bricks and `CodecDescriptor` / `FORMAT_DESCRIPTORS` + `RowSink` / `TileSink` registry; DNG 1.3–1.6 `OpcodeList1/2/3` (13 opcodes), dual-illuminant `DngCameraProfile` (incl. `HsvLut` & `ProfileToneCurve`) / `LensCorrectionProfile`, SmartRAW ISP (hot-pixel suppression, `Rcd` / `Amaze` / `DualRcdAmaze` Bayer & `XTransDirectional` / `XTransMarkesteijn` 6×6 X-Trans demosaicing, `HighlightRecoveryMode` incl. `Guided`, manual + `auto_lateral_ca` defringe, edge-preserving CFA/luma/chroma denoise, `SmartRawPreset` presets), pure-image multi-frame **Burst HDR & denoise RAW merge** (`merge_raw_burst`, `merge_raw_burst_f32` for Bayer & X-Trans with EV normalization, CFA-phase-preserving alignment, and ghost rejection), `ToneMap` (`Reinhard`, `Aces`, `AgX`, `Filmic`), and `ToneMapRolloffCurve` (`AgXSoft`, `AgXPunchy`, `FilmicShoulder`, `FlatLog`, `Sigmoid`); budget-checked `TilePyramid` IR; dynamic `TargetCapabilities` + `TuningProfile` + `GpuBufferPlan` / `GpuComputeTier` / `GpuTileSizing` / `CpuWorkloadKind` (zero hardcoded runtime chip tables) plus 22 explicit offline M1–M6 `SimulationTarget` presets, `libimg-bench simulate`, and unified `libimg-bench sota`; GPU-resident `GpuImageHandle` / `GpuGraph` (`develop_raw_wgpu`, plus halo-overlapped 2D-tiled `develop_raw_wgpu_tiled` / `develop_raw_wgpu_tiled_stream` for 50+ MP RAWs under strict VRAM caps, `GpuTuning`) with **38 WGSL compute shaders** (3 eager core + 36 lazy `OnceLock` specialized pipelines on native incl. `style_spatial_horiz`; 33 on `wasm32`: 3 eager + 30 lazy — incl. `XTransDirectional`, `XTransMarkesteijn`, full Adobe `DCP`, sub-pixel `Burst` align/merge, 1D/3D `cube_lut`, exact ICC v2/v4 `icc_softproof`, tiled `sharpen`, fused `rgba_mega` / `sharpen_mega`, `style_pointwise` / `style_spatial`, `geometry_warp`, and `display_export`, plus 4 barrier-free direct convolve/sharpen variants on `Software` adapters; Metal MSL 2.3/3.0 validated, `var<workgroup> <= 16,384 B`, and `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging); and runtime-detected `aarch64` `fp16` / `dotprod` + 4-wide / 128 B-cacheline NEON tiers. M22 completes all 14 pure-image primitives in [`specs/mudroom/SPEC.md`](specs/mudroom/SPEC.md) (JPEG `1/2`/`1/4`/`1/8` DCT shrink-on-load, `compose_contact_sheet`, 1D/3D `.cube` LUTs, 8/16-bit CMYK TIFF, `MetadataPolicy` redaction, 3-way disjoint XMP merge & keyword/label bridges, bounded ZIP/ZIP64/`.eip` span inspection, zero-pixel `probe_container_metadata` & `probe --agent` NDJSON, single-decode `srcset` export DAGs, AVIF `grpl`/`altr` & 3-channel UltraHDR gain maps, and SIMD + budget-capped parallel JXL VarDCT decode). M23 adds SIMD/parallel JPEG, SIMD lossy WebP VP8, and SIMD PNG encoding (plus fast DEFLATE), multi-MP JXL VarDCT SIMD/parallel acceleration, GPU 2D-tiled `cube_lut` / `icc_softproof` / `sharpen`, a `−87,077 B` (`−7.8%` vs. W2; `−85,649 B` / `−7.7%` vs. M22 on `rustc 1.101.0`) `full_raw_hdr` WASM Brotli-9 trim, SHA-256-verified persistent `LIBIMG_CORPUS_DIR` / `data/corpus/` caching, and the stateless pure-image Mudroom batch pipeline example ([`examples/README.md`](examples/README.md)). M24 adds progressive `SOF2` JPEG encoding (`JpegProgressiveOptions`) and ultra-fast PNG encoding, fused GPU `RgbaF32` mega-pipelines (`rgba_mega` / `sharpen_mega`, `GpuGraphWorkspace`, `run_graph_rgba_f32_pinned`, and 4 barrier-free `Software` direct variants) with HAL/Apple Silicon runner hardening, OpenEXR `DWAA`/`DWAB` & `RGBA_F16` SIMD plus AV1 10/12-bit SIMD (`110/110` `x86_64` & `aarch64` kernels), and a sub-1 MB `full_raw_hdr` `wasm-release` Brotli-9 trim on both toolchains (`995,759 B` / `−50,246 B` / `−4.8%` on `rustc 1.93.0` and `976,105 B` / `−49,934 B` / `−4.9%` on `rustc 1.101.0` vs. M23; `+0 B` on all `8/8` `minimal`/`web_default` builds), alongside pure-image `.cube` export, CIEDE2000, T1 DCP / scene-adaptive T2 `StyleProfile` (with spatial/texture stages), single-pass editorial `geometry`, and `fit-style` / `apply-style` / `geometry` CLI, DAG, and MCP surfaces. M25 adds wire-bit-exact AV1/AVIF SIMD & multi-tile encoding (`AvifTileGrid`, `encode_avif_with_simd` / `encode_avif_with_bands`), SIMD/parallel animated WebP/GIF/AVIF (`avis`) sequences (`encode_webp_frames_delta`), and multi-threaded RFC 6386 §9.5 VP8 token-partition wavefront decoding (`WebpTokenPartitions`, `decode_webp_with_bands`; `122/122` `x86_64` & `aarch64` kernels), GPU-resident `StyleProfile` Stages 2–6 & single-pass `GeometryTransform` (`develop_raw_with_style_wgpu`, zero-readback `Bgra8UnormSrgb`/`Rgba16Float` display texture export, `MetalGpuFamily` `Apple7`–`Apple10` HAL tuning; 38 built-in + 4 direct WGSL shaders), a sub-900 KB `full_raw_hdr` `wasm-release` Brotli-9 trim on `rustc 1.101.0` (`895,126 B` / `−80,979 B` / `−8.3%` vs. M24, `_bg` `878,427 B`; `911,954 B` / `−83,805 B` / `−8.4%` on `rustc 1.93.0`, `_bg` `896,159 B`; `+0 B` on all `8/8` `minimal`/`web_default` builds) with 10 new `wasm32` `simd128` kernels (`61/122`; `21/21` verified in Chrome V8 via `libimg-bench sota --categories wasm_simd128`), and non-`wasm32` `#![forbid(unsafe_code)]` high-throughput pure-I/O transport bricks (`SlabPool`, `CancellationToken`, `IoBudget`, `RateLimiter`, `stream_header_then_tee`, `copy_file_fast`, `StripedReader`).

**14-vendor-format camera RAW & DNG 1.4–1.6 (M18–M20):** Deep clean-room coverage across **DNG 1.4–1.6** (`SampleFormat = 3` `16`/`24`/`32`-bit IEEE float + shared SIMD TIFF `Predictor` `2`/`3`, 1-ch/3-ch `LinearRaw` `34892`, 6×6 X-Trans CFA + `[1, 1]`/`[6, 6]` `BlackLevelRepeatDim`, `MaskedAreas` / `DefaultCrop` / `AsShotWhiteXY` / `ProfileToneCurve`, parallel `decode_dng_any*`, `encode_dng_payload`) and **14 vendor RAW formats** (each with lossless `*_to_dng` export): **Canon CR2** (14-bit multi-slice), **Canon CR3** (SIMD-accelerated CRX v1/v2 lossless and lossy C-RAW with 3-level LeGall 5/3 IDWT & v2 adaptive QP map, DualPixel `decode_cr3_frame_source`, seekable tile ROI), **Nikon NEF** (12/14-bit lossless & lossy types 1/2, parallel DPCM, seekable ROI), **Sony ARW** (`SR2SubIFD` metadata, `SonyToneCurve`, SIMD ARW2, tiled 4-component Bayer-quad LJPEG-92, seekable ROI), **Olympus / OM System ORF** (12-bit MSB & compressed 12/14-bit ORF), **Panasonic RW2** (`RawFormat` `1`/`4`/`5`/`6`/`7`/`8` incl. SIMD V5/V7 unpack and 2D-tiled V8), **Fujifilm RAF** (lossless `RAFCompression = 2` 6×6 X-Trans & 2×2 Bayer plus lossy `RAFCompression = 3` X-Trans, fast tiled `XTransMarkesteijn` with bit-exact `1T == 8T`), **Pentax / Ricoh PEF** (12-bit packed, 12/14-bit lossless), **Samsung SRW** (14-bit unpacked LE, 12-bit packed BE/LE, 12-bit lossless `32772`), **Leica RWL** (12-bit V4), **Hasselblad 3FR** (16-bit lossless `Ss = 8`), **Leaf MOS** (16-bit lossless `Compression = 99`), **Epson ERF** (12-bit 10-in-16 packed), and **Minolta MRW** (12-bit unpacked/packed BE) — benchmarked across all **37** locked `CC0-1.0` `raw.pixls.us` fixtures against black-box `LibRaw 0.22.1` and `darktable/RawSpeed 5.4.1` (`122/122` `x86_64` & `aarch64`, `61/122` `wasm32` `simd128` `libimg-simd` kernels).

## 30-Second Quickstart

Add `libimg` to your `Cargo.toml` (all 19 built-in codec families / 20 codec features are enabled by default):

```toml
[dependencies]
libimg = { git = "https://github.com/libimg/libimg" }
# Optional acceleration:
# libimg = { git = "https://github.com/libimg/libimg", features = ["parallel", "simd", "wgpu"] }
```

Open an image under a strict budget, run a fused pointwise + spatial pipeline, and save by extension:

```rust
use libimg::{BorderMode, ImagePipelineExt, ResourceBudget};

fn main() -> libimg::ImgResult<()> {
    // Streams via FileSource + ImgContext::decode_source; checks max_bytes_read before buffering.
    let img = libimg::open_with("input.png", ResourceBudget::strict())?;
    println!("{}x{} {:?}", img.width(), img.height(), img.pixel_format());

    // Consecutive pointwise ops fuse into single OpChain passes; intermediates stay in RGBA f32.
    let (out, stats) = img
        .pipeline()
        .srgb_to_linear()
        .exposure(0.5)
        .white_balance([1.05, 1.0, 0.95])
        .linear_to_srgb()
        .gaussian_blur(1.2)
        .border(BorderMode::Reflect)
        .resize(640, 480)
        .clamp(0.0, 1.0)
        .run_with_stats()?;

    println!(
        "pointwise passes: {} ({} -> {} stages), spatial passes: {}",
        stats.pointwise_passes,
        stats.raw_pointwise_ops,
        stats.fused_pointwise_stages,
        stats.spatial_passes,
    );

    // Infers CodecFormat from the extension; encodes before opening the destination file.
    libimg::save(&out, "output.webp")
}
```

For in-memory or `wasm32` callers, use `libimg::probe`, `libimg::probe_source`, `libimg::decode_bytes`, `libimg::decode_source`, and `libimg::encode_bytes`.

## API Surface Map (Layers 1–3)

Start at **Layer 1** for everyday code, step into **Layer 2** for shared budgets, masks, streaming, or acceleration, and reach into **Layer 3** for direct sub-crate seams. See [`docs/api.md`](docs/api.md) for full signatures and invariants.

| Layer | Purpose | Key Entrypoints |
|---|---|---|
| **Layer 1: Core** | File/byte/source I/O, zero-pixel probing, animation, metadata/color, fluent editing | `open`, `open_with`, `save`, `save_as` *(non-`wasm32`)*, `decode_bytes`, `decode_source`, `encode_bytes`, `decode_frames`, `decode_frames_source`, `encode_frames`, `probe`, `probe_source`, `CodecFormat::{from_extension, from_path, from_id}`, `DecodedImage` (incl. `exif`, `orientation`, `gain_map`), `GainMap`, `ImageSequence`, `ColorProfile`, `Pipeline` (incl. `resize_bicubic`, `resize_lanczos3`, `auto_orient`, `convert_to_srgb`, `convert_icc`), `ImagePipelineExt`, `PipelineStats` |
| **Layer 2: Context & Execution** | Shared budgets/registries, runtime codec plugins, sparse masks, bounded-memory strip streaming, CPU/GPU backends | `ImgContext`, `CodecPlugin`, `SubprocessCodecPlugin` / `PluginManifest` / `PluginLimits` *(non-`wasm32`)*, `ResourceBudget` (`default`, `strict`, `clamped_for_wasm32`), `ImgError`, `BudgetKind`, `Mask`, `MaskBuilder`, `StreamPipeline`, `StreamPipelineConfig`, `StreamSpatial`, `StreamReport`, `SequentialExecutor`, `RayonExecutor` *(`parallel`)*, `with_simd_enabled` *(`simd`)*, `TilePyramid`, `TargetCapabilities`, `TuningProfile`, `SimulationTarget`, `WgpuBackend` / `GpuImageHandle` / `GpuGraph` *(`wgpu`)* |
| **Layer 3: Sub-Crates** | Composable low-level seams re-exported as `libimg::<mod>` | `core` (`libimg-core`), `io` (`libimg-io`), `codec` (`libimg-codec`), `raw` (`libimg-raw`), `ops` (`libimg-ops`), `ir` (`libimg-ir`), `store` (`libimg-store`), `hal` (`libimg-hal`), `wgpu` (`libimg-wgpu`, *`wgpu`*) |

### Built-in Codecs

| Format | Feature | Extensions | Decode | Encode | Streaming `decode_source` |
|---|---|---|---|---|---|
| PNG / APNG | `png` | `png`, `apng` | Yes | Yes | Yes (non-interlaced) |
| JPEG | `jpeg`, `jpeg_encode` *(implies `jpeg`)* | `jpg`, `jpeg` | Yes *(incl. `1/2`, `1/4`, `1/8` DCT shrink-on-load)* | Yes *(baseline 8-bit `SOF0`, `jpeg_encode`)* | Bounded buffer |
| PNM / PAM | `pnm` | `pnm`, `pam`, `ppm`, `pgm`, `pbm` | Yes (P1–P7) | Yes (P5/P6/P7) | Yes |
| QOI | `qoi` | `qoi` | Yes | Yes | Yes |
| TIFF / BigTIFF | `tiff` | `tiff`, `tif` | Yes *(incl. multi-page)* | Yes *(`TiffCompression`: `Uncompressed`, `Lzw`, `Deflate`, `PackBits`; multi-page; 8/16-bit CMYK)* | Yes (seekable non-DNG strip) |
| WebP | `webp` | `webp` | Yes | Yes | Bounded buffer |
| OpenEXR | `exr` | `exr` | Yes *(incl. `DWAA`/`DWAB`)* | Yes *(`ExrCompression`: `Uncompressed`, `Rle`, `Zips`, `Zip`, `Piz`, `Dwaa`, `Dwab`)* | Bounded buffer |
| GIF | `gif` | `gif` | Yes | Yes | Bounded buffer |
| DNG | `dng` | `dng` | Yes | Yes | Bounded buffer |
| BMP | `bmp` | `bmp`, `dib` | Yes | Yes | Bounded buffer |
| TGA | `tga` | `tga`, `targa` | Yes | Yes | Bounded buffer |
| Radiance HDR | `hdr` | `hdr`, `rgbe`, `pic` | Yes | Yes | Bounded buffer |
| ICO | `ico` *(implies `bmp`, `png`)* | `ico` | Yes | Yes | Bounded buffer |
| AVIF | `avif` | `avif` | Yes *(AV1, `avis`, `unci`)* | Yes *(incl. `avis`, `tmap` + `grpl`/`altr`)* | Bounded buffer |
| farbfeld | `farbfeld` | `ff` | Yes (RGBA16) | Yes (RGBA16) | Yes |
| DDS | `dds` | `dds` | Yes (DX9/DX10, BC1–BC5, BC7) | Yes (RGBA8/16F/32F) | Bounded buffer |
| PSD / PSB | `psd` | `psd`, `psb` | Yes (flattened composite) | No | Bounded buffer |
| JPEG XL | `jxl` | `jxl` | Yes *(Modular + lossy VarDCT/XYB + `want_icc` + `jhgm`; unsupported modes fail closed to `libimg-plugin-jxl`)* | Yes *(lossless Modular + `jhgm`)* | Bounded buffer |
| Camera RAW & Packed Bayer | `raw` | `cr2`, `cr3`, `nef`, `arw`, `orf`, `rw2`, `raf`, `pef`, `srw`, `rwl`, `3fr`, `mos`, `erf`, `mrw` | Yes (14 vendor formats + `unpack_raw_bayer`) | `pack_raw_bayer` *(+ `*_to_dng`)* | Bounded buffer |

### Cargo Features

- `default`: all 19 codec families above plus `jpeg_encode` (20 codec features; `jpeg_encode` implies `jpeg`, `ico` implies `bmp` and `png`).
- `parallel`: bounded multi-threaded `RayonExecutor` (`libimg-hal/parallel`).
- `simd`: compiles isolated `libimg-simd` kernels (`libimg-hal/simd`, `libimg-raw/simd`, `libimg-io/simd`, `libimg-codec/simd`); opt in at runtime with `ImgContext::with_simd_enabled(true)` or `StreamPipeline::with_simd_enabled(true)`.
- `wgpu`: portable WebGPU/Vulkan/Metal/DX12 compute backend (`libimg-wgpu`) and `Pipeline::wgpu`.

## Bindings, CLI & Companion Crates

- **WebAssembly ([`crates/libimg-wasm`](crates/libimg-wasm/Cargo.toml)):** `wasm-bindgen` bindings for `wasm32-unknown-unknown` (`WasmEngine`, `WasmResourceBudget`, `probe_bytes`, `decode_to_rgba8`, `encode_from_rgba8`, `apply_op_chain_rgba8`, `develop_dng_to_rgba8`, multi-frame/multi-page `WasmImageFrame`, `WasmImageSequence`, and `decode_frames` / `encode_frames` plus `*_raw` under `feature = "frames"`, `develop_camera_raw_to_rgba8` under `feature = "raw"` / `full_raw_hdr`, `WasmProbeReport::has_gain_map`, and `WasmDecodedRgba8::{color_primaries, transfer_function, has_gain_map, has_icc_profile, has_exif}`) with tree-shaken feature profiles `minimal` (`png`, `jpeg` decode-only, excludes `frames`, `H7` Brotli q9 `<= 256,000 B`), `web_default` (default; includes `jpeg_encode` and `frames`, `H7` Brotli q9 `<= 614,400 B`), and `full_raw_hdr` (includes `web_default` plus `exr`, `tiff`, `dng`, `raw`, `bmp`, `tga`, `hdr`, `ico`, `avif`, `farbfeld`, `dds`, `psd`, `jxl`; Brotli q9 `<= 1,572,864 B`).
  ```bash
  cargo build --locked --target wasm32-unknown-unknown --profile wasm-release -p libimg-wasm
  ```
- **Agent CLI & MCP Server ([`crates/libimg-agent`](crates/libimg-agent/Cargo.toml)):** `libimg` binary providing `probe` (incl. `--agent` NDJSON), `ops` (with `--json-schema` Draft 2020-12 schemas), `plan` (zero-pixel `libimg.dag@v1` dry-run), `run`, `export`, `convert`, `preview`, `diff`, `fit-style`, `apply-style`, `geometry`, and `mcp` (JSON-RPC 2.0 stdio server), plus the pure-image visual-loop skill ([`skills/libimg-look-match/SKILL.md`](skills/libimg-look-match/SKILL.md)).
  ```bash
  cargo run --locked -p libimg-agent -- probe path/to/image.png
  cargo run --locked -p libimg-agent -- ops --json-schema
  ```
- **C ABI ([`crates/libimg-ffi`](crates/libimg-ffi/Cargo.toml)):** `cdylib`/`staticlib`/`rlib` C99 bindings (`LIBIMG_FFI_ABI_VERSION = 1`) with a self-contained header ([`include/libimg.h`](crates/libimg-ffi/include/libimg.h)) over the Layer-1 `libimg` API (`LibimgContext`, `LibimgBudget`, `LibimgPreflight`, `LibimgImage`, `LibimgColorSpace`, `libimg_preflight_has_gain_map`, `libimg_image_{icc_profile,exif,orientation,has_gain_map,color_space,convert_to_srgb,convert_icc,auto_orient}`, multi-frame `LibimgSequence`, `LibimgSequenceInfo`, `LibimgFrame`, `LibimgFrameDisposal`, `LibimgFrameBlend`, `LIBIMG_LOOP_INFINITE`, `libimg_decode_frames`, `libimg_sequence_new`, `libimg_encode_frames`, `libimg_sequence_{width,height,loop_count,len,frame,free}`, registry-aware `libimg_decode_bytes_as` / `libimg_encode_bytes`, `libimg_apply_ops`, and owned `char **out_err` reporting).
  ```bash
  cargo build --release --locked -p libimg-ffi
  ```
- **Python ([`crates/libimg-py`](crates/libimg-py/Cargo.toml)):** PyO3 `cdylib`/`rlib` bindings (`pyproject.toml` for `maturin`, module `libimg`) over the Layer-1 `libimg` API (`supported_formats`, `probe`, `open`, `decode`, `decode_as`, `encode`, `decode_frames`, `encode_frames`, `save`, `ResourceBudget`, `PreflightReport` with `orientation`/`has_gain_map`, `GainMap`, `Image` with `icc_profile`/`exif`/`orientation`/`has_gain_map`/`gain_map`/`color_primaries`/`transfer_function`, frozen `ImageFrame` and `ImageSequence` with `loop_count=None` infinite / `>= 1` finite, immutable fluent `Pipeline` incl. `resize_bicubic`/`resize_lanczos3`/`auto_orient`/`convert_to_srgb`/`convert_icc`) with GIL-released execution and a read-only, zero-copy PEP 3118 `(H, W, C)` buffer protocol (`memoryview` / NumPy; `'B'`, `'H'`, `'e'`, `'f'`).
  ```bash
  cargo build --release --locked -p libimg-py --features extension-module
  # Or package a wheel with maturin:
  # maturin build --release -m crates/libimg-py/Cargo.toml
  ```
- **Runtime Codec Plugins & Tier-2 IPC ([`plugins/`](plugins/README.md)):** Register in-process `#![forbid(unsafe_code)]` `CodecPlugin` implementations or process-isolated `SubprocessCodecPlugin` executables (`LIPC` v1 length-prefixed `stdin`/`stdout` framing, mandatory SPDX `license` in `PluginManifest`, `PluginLimits` clamped to `ResourceBudget`, kill-on-drop timeout enforcement — no `dlopen`) on `ImgContext`. Includes two standalone, zero-dependency `MIT OR Apache-2.0` plugins outside workspace `Cargo.toml` / `Cargo.lock`: the reference [`plugins/libimg-plugin-example`](plugins/libimg-plugin-example/Cargo.toml) and the Tier-2 JPEG XL plugin [`plugins/libimg-plugin-jxl`](plugins/libimg-plugin-jxl/Cargo.toml) (pure-Rust `Probe`/`Preflight` for bare `0xFF 0x0A` and ISOBMFF `JXL ` `jxlc`/`jxlp`, plus a bounded `djxl`/`cjxl` `Decode`/`Encode` bridge supporting PAM/PFM (`f32` Gray/RGB) and ICC/EXIF preservation, registered via `libimg::plugin::register_jxl_plugin`).
  ```bash
  cargo build --locked --manifest-path plugins/libimg-plugin-example/Cargo.toml
  cargo build --locked --manifest-path plugins/libimg-plugin-jxl/Cargo.toml
  ```
- **Test utilities ([`crates/libimg-test`](crates/libimg-test/Cargo.toml)):** shared workspace test fixtures and helpers.

## Benchmarks & Docs

The declarative benchmark harness lives in [`crates/libimg-bench`](crates/libimg-bench/Cargo.toml) (backed by [`crates/libimg-bench-schema`](crates/libimg-bench-schema/Cargo.toml), [`specs/bench/schema/`](specs/bench/schema/), and `data/benchmarks.sqlite`). Subcommands: `doctor`, `procure`, `sync`, `run`, `sota`, `ingest`, `report`, `dashboard`, `simulate`, and `worker`.

```bash
# Probe local environment and available tools
cargo run --release --locked -p libimg-bench -- doctor --hosts local --quick

# Procure all corpus slices (ci_fast and adversarial are 100% offline/synthetic; full fetches 51 public URLs)
cargo run --release --locked -p libimg-bench -- \
  procure --manifest configs/bench/corpus.lock.toml --slice all --cache-dir /tmp/libimg-corpus

# Run the comparative real-corpus suites (in-process + ImageMagick 7 + FFmpeg) and paired SIMD suite
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/full_real_cc0_decode.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus \
  --work-dir /tmp/libimg-bench-work --seed 20261227
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/full_real_cc0_pipeline.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus \
  --work-dir /tmp/libimg-bench-work --seed 20261227
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/ci_fast_libimg_simd_paired.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus \
  --work-dir /tmp/libimg-bench-work --seed 20261227

# Run the unified M20 SOTA suite (codecs, JXL, 37-RAW, color science, wgpu tiled, burst HDR)
cargo run --release --locked -p libimg-bench -- \
  sota --config configs/bench/suites/m20_sota.toml --cache-dir /tmp/libimg-corpus \
  --out /tmp/m20-sota.jsonl

# Export the self-contained static benchmark dashboard (read-only SQLite, zero external CDN)
cargo run --release --locked --no-default-features -p libimg-bench -- \
  dashboard --db data/benchmarks.sqlite --out /tmp/libimg-bench-site

# Run offline analytical Apple Silicon roofline simulation (22 M1-M6 presets; never modifies SQLite)
cargo run --release --locked -p libimg-bench -- simulate --target m2-max-38c --format md
cargo run --release --locked -p libimg-bench -- simulate --list-targets

# Build Rustdoc locally and run doctests
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p libimg
cargo test --doc --locked -p libimg
```

### Unified SOTA Comparative Snapshot (M25)

Recorded in `data/benchmarks.sqlite` at clean code commit `5f9b0eb8d03d` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, shared host, sequential pinned execution): **16/18** runnable unfiltered declarative `libimg-bench run` suites (the 2 suites referencing `raw.pixls.us` assets — `full_real_cc0_decode` and `full_real_cc0_raw_families` — were skipped; see outage note below) (`--seed 20261230`, `taskset -c 0-15`, `166` new trials, `166` `valid_for_ranking`) plus the unified `libimg-bench sota` run `run-m25-sota-5f9b0eb8d03d` (`404` `sota_results` rows across 7 categories; `taskset -c 0-7` for `libimg-bench sota`, Lavapipe `llvmpipe`, and Host C/C++ decode/encode & `cwebp`, `taskset -c 0` for RT/DT color science, `taskset -c 0-3` for Chrome V8 `wasm_simd128`) — `17` new runs appended with zero modified or deleted historical rows (**`288` total runs**, **`3,888` trials**, **`3,442` leaderboard rows**, **`381` safety rows**, **`2,308` total SOTA rows** preserving M20 `run-m20-sota-0a6db01a3847`, M21 `run-m21-sota-365acf2534a2`, M22 `run-m22-sota-cb2b72597142`, M23 `run-m23-sota-9869c1593417`, and M24 `run-m24-sota-dfc7b018f420` verbatim for side-by-side comparison). Explore every input, filter, SHA-256, and inline SVG chart on the [live `/bench` dashboard](https://libimg.github.io/libimg/bench/) (`#/overview`, `#/leaderboard`, `#/color`, `#/wasm`, `#/cut`, `#/compare`, `#/safety`).

- **Hypothesis gates (`H1–H11`, `--baseline image-rs-0.25`):** isolated M25 **`11/11` `PASS`** (`H1` `n = 15`, `H6` `n = 4`, `H9` `n = 2`); cumulative **`11/11` `PASS`** (`H1` `n = 494`, `H6` `n = 58`, `H9` `n = 54`). `sota_results` is stored in its own `STRICT` table (FK-linked to `runs` and `machines`) so external black-box baselines never alter `H1–H11`.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks **87** assets: `ci_fast` (24) and `adversarial` (10) are 100% offline/synthetic; `full` (53) holds 2 synthetic S3/S4 PNGs plus **51** SHA-256-pinned public URL assets, including **37** `CC0-1.0` `raw.pixls.us` camera RAW/DNG fixtures across 14 vendor RAW format families + DNG. `libimg-bench procure` and `sota` also consult `LIBIMG_CORPUS_DIR` and gitignored `data/corpus/` with strict `byte_len` + SHA-256 verification (mirroring newly fetched verified URL assets into `LIBIMG_CORPUS_DIR`).
- **`raw.pixls.us` outage disclosure (2026-12-30 UTC):** All 14/14 non-`raw.pixls.us` public URL assets (50/50 non-`raw.pixls.us` assets total) were procured, verified by SHA-256, and cached locally, while `raw.pixls.us` timed out on TCP ports 80 and 443 throughout the M25 sweep (24/24 logged periodic polls, 01:25–01:49 UTC, plus final check at 01:52:02 UTC, all `curl` exit 28). Rather than copying or fabricating rows into `run-m25-sota-5f9b0eb8d03d`, zero `raw.pixls.us`-dependent rows were inserted into M25 (41 missing-asset references skipped by `libimg-bench sota --allow-missing`: 37 `raw`, 2 `codecs` DNGs, and 2 real-RAW `color_science`/`wgpu_tiled` entry-point lookups returning before `real_s2_fuji_xt2_raf`; `full_real_cc0_decode` and `full_real_cc0_raw_families` deferred). `365acf2..5f9b0eb` is **not** a 0-byte diff in those two crates: `crates/libimg-raw` changed `18 files, +3266/-227` (M23 `wasm32`-only `cfg`/`inline(always)` gates, M24 `&dyn ByteSource` de-monomorphization and non-`wasm32` `color_match.rs` + tests, and M25 W3 compact `wasm32` camera-profile TOML parser & `wasm32`-only sort/de-monomorphization), and `crates/libimg-wgpu` changed `4 files, +12091/-2101` (M23 `cube_lut`/`icc_softproof`/`sharpen` + hoisted tiled buffers, M24 fused `rgba_mega`/`sharpen_mega`, `GpuGraphWorkspace`, and 4 direct `Software` variants, and M25 W2 `style_pointwise`/`style_spatial`/`geometry_warp`/`display_export` + `MetalGpuFamily` HAL tuning & W3 `Reflect`/precision polish). On the same `host_env_sha256` `8b7d61a56401`, the affected real-RAW tables below are rendered directly from preserved M21 rows (`run-m21-sota-365acf2534a2` / `run-20261229T022847Z`), were **not** re-measured on `5f9b0eb8`, and are explicitly badged `from 365acf25` on `/bench/`.
- **Methodology & win/loss rule:** Speedup is `reference median_ns / libimg median_ns` (matching `/bench`: `> 1.02×` win, `±2%` tie, `< 0.98×` loss). In-process rows (`libimg`, `image-rs 0.25.10`, Host C/C++ libs, `LibRaw 0.22.1`) decode/encode from preloaded memory. `djxl`/`cjxl 0.11.2`, `cwebp 1.6.0 -m 0`, `ffmpeg` (`libaom-av1` / `librav1e`), `RawTherapee 5.12`, `darktable 5.4.1` (color science), `magick-system`, and `ffmpeg-system` are black-box CLI subprocesses (including startup and file I/O); `darktable/RawSpeed 5.4.1` RAW unpack reports the `-d perf` `[dt_dev_load_raw]` stage only. All numbers below are generated verbatim from `data/benchmarks.sqlite` with zero cherry-picking.

**Real-Corpus Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261229T022847Z`, retained from M21 `365acf25` due to `raw.pixls.us` outage on the 2 DNG assets; see M25 Classic Codecs below for fresh `5f9b0eb8` in-process timings, median ± MAD ms, `n = 15`, `\*` = excluded from ranking due to `valid_for_ranking = false`):

| Asset (dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (64×64) | 0.074 ± 0.002 | 0.070 ± 0.004 | 0.125 ± 0.009 | 0.104 ± 0.002 | 16.95 ± 1.29 | 94.59 ± 6.24 |
| `real_s0_libwebp_lossy_webp` (128×128) | 0.314 ± 0.013 | 0.348 ± 0.015 | 0.598 ± 0.045 | 0.734 ± 0.031 | 19.70 ± 0.86 | 115.51 ± 9.09 |
| `real_s0_paris_avif` (403×302) | 3.19 ± 0.07 | 1.63 ± 0.03 | — | 3.26 ± 0.05 | 33.26 ± 1.90 | 115.11 ± 16.59 |
| `real_s0_wesaturate_alpha_png` (500×500) | 2.77 ± 0.07 | 2.48 ± 0.09 | 3.00 ± 0.03 | 3.11 ± 0.06 | 29.28 ± 2.15 | 101.19 ± 5.01 |
| `real_s0_wesaturate_photo_png` (500×500) | 1.94 ± 0.11 | 1.48 ± 0.03 | 2.18 ± 0.21 | 1.93 ± 0.04 | 27.24 ± 2.74 | 109.80 ± 16.41 |
| `real_s1_canon_5d3_dng` (1920×818) | 14.09 ± 0.24 | 12.27 ± 1.01 | — | 107.80 ± 4.84 | 348.54 ± 12.29\* | 143.51 ± 8.60\* |
| `real_s1_flower_png` (2268×1512) | 31.61 ± 0.48 | 28.58 ± 2.62 | 49.61 ± 2.66 | 35.69 ± 0.98 | 125.35 ± 6.03 | 217.09 ± 8.34 |
| `real_s1_flower_q85_420_jpg` (2268×1512) | 11.07 ± 0.57 | 7.84 ± 0.25 | 15.53 ± 0.50 | 14.79 ± 0.94 | 87.81 ± 10.40 | 145.32 ± 14.16 |
| `real_s1_goldengate_exr` (1262×860) | 17.81 ± 0.49 | 13.31 ± 0.73 | 24.75 ± 1.92 | 22.35 ± 1.94 | 94.52 ± 5.15\* | 175.37 ± 10.49 |
| `real_s1_libwebp_lossless_webp` (2048×396) | 14.32 ± 0.14 | 11.48 ± 0.22 | 20.65 ± 0.64 | 20.79 ± 0.24 | 53.85 ± 5.59 | 167.32 ± 10.43 |
| `real_s1_red_brick_16bit_png` (1024×1024) | 20.15 ± 0.25 | 18.06 ± 0.89 | 29.67 ± 1.55 | 32.55 ± 1.26 | 76.40 ± 1.83 | 196.91 ± 18.67 |
| `real_s1_red_brick_exr` (1024×1024) | 22.62 ± 3.23 | 16.25 ± 0.30 | 20.07 ± 1.08 | 19.75 ± 1.09 | 87.82 ± 6.96 | 190.09 ± 5.00 |
| `real_s1_red_brick_jpg` (1024×1024) | 6.70 ± 0.08 | 5.58 ± 0.11 | 10.80 ± 0.25 | 11.05 ± 0.25 | 51.19 ± 3.59 | 124.13 ± 8.43 |
| `real_s1_sigma_fp_dng` (1936×1090) | 11.15 ± 0.16 | 6.66 ± 0.07 | — | 135.84 ± 2.57 | 534.49 ± 92.20\* | 123.43 ± 2.95\* |

Across the 11 paired `image-rs-0.25` real-corpus decode assets, `libimg-native-simd` achieves **`1.649×`** geomean (`1.21–1.98×`, `11/11` faster) and `libimg-safe` achieves **`1.386×`** geomean (`0.89–1.91×`, `10/11` faster).

**Classic Codecs — In-Process 1T vs. Host C/C++ & `image-rs 0.25.10`** (`run-m25-sota-5f9b0eb8d03d`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, median ms):

| Input (fmt, dims) | `libimg` Safe | `libimg` SIMD | `image-rs` | SIMD / `img-rs` | Host C lib | Host C (ms) | SIMD / Host C |
|---|---:|---:|---:|---:|---|---:|---:|
| `real_s0_dji_16bit_png` (png, 64×64) | 0.072 | 0.065 | 0.090 | 1.39× | libpng 1.6.59 | 0.168 | 2.61× |
| `real_s0_wesaturate_photo_png` (png, 500×500) | 1.92 | 1.47 | 1.92 | 1.31× | libpng 1.6.59 | 3.83 | 2.61× |
| `real_s0_wesaturate_alpha_png` (png, 500×500) | 2.76 | 2.32 | 3.37 | 1.45× | libpng 1.6.59 | 5.67 | 2.45× |
| `real_s1_flower_png` (png, 2268×1512) | 33.86 | 26.57 | 35.90 | 1.35× | libpng 1.6.59 | 60.52 | 2.28× |
| `real_s1_red_brick_16bit_png` (png, 1024×1024) | 19.09 | 16.31 | 23.89 | 1.46× | libpng 1.6.59 | 39.57 | 2.43× |
| `real_s1_red_brick_jpg` (jpeg, 1024×1024) | 6.53 | 5.33 | 10.11 | 1.90× | libjpeg-turbo 3.1.3 | 8.44 | 1.58× |
| `real_s1_flower_q85_420_jpg` (jpeg, 2268×1512) | 10.03 | 7.49 | 13.60 | 1.81× | libjpeg-turbo 3.1.3 | 10.91 | 1.46× |
| `real_s1_goldengate_exr` (exr, 1262×860) | 18.89 | 14.19 | 21.14 | 1.49× | OpenEXR 3.4.16 | 27.66 | 1.95× |
| `real_s1_red_brick_exr` (exr, 1024×1024) | 20.13 | 14.47 | 17.51 | 1.21× | OpenEXR 3.4.16 | 20.32 | 1.40× |
| `real_s0_libwebp_lossy_webp` (webp, 128×128) | 0.266 | 0.247 | 0.555 | 2.25× | libwebp 1.6.0 | 0.359 | 1.45× |
| `real_s1_libwebp_lossless_webp` (webp, 2048×396) | 13.60 | 11.06 | 19.69 | 1.78× | libwebp 1.6.0 | 18.33 | 1.66× |
| `real_s0_paris_avif` (avif, 403×302) | 3.19 | 1.59 | — | — | libavif 1.4.2 (dav1d) | 2.42 | 1.52× |
| `syn_s1_apsc_dng` (dng, 256×256) | 0.305 | 0.183 | — | — | — | — | — |
| `syn_s1_gradient_tiff` (tiff, 256×256) | 0.008 | 0.007 | 0.022 | 3.12× | libtiff 4.7.2 | 0.057 | 8.02× |
| `syn_s0_anim_gif` (gif, 128×128) | 0.014 | 0.015 | 0.060 | 4.12× | giflib 6.1.3 | 0.166 | 11.4× |
| `syn_s1_gradient_bmp` (bmp, 256×256) | 0.055 | 0.055 | 0.184 | 3.33× | — | — | — |
| `syn_s1_uialpha_tga` (tga, 256×256) | 0.045 | 0.044 | 0.090 | 2.06× | — | — | — |
| `syn_s0_gradient_ppm` (pnm, 256×256) | 0.005 | 0.005 | 0.008 | 1.45× | — | — | — |
| `syn_s1_radiance_hdr` (hdr, 256×256) | 0.213 | 0.214 | 0.226 | 1.05× | — | — | — |
| `syn_s0_uialpha_ico` (ico, 128×128) | 0.020 | 0.017 | 0.020 | 1.20× | — | — | — |
| `syn_s1_uialpha_qoi` (qoi, 512×512) | 0.562 | 0.559 | 0.761 | 1.36× | — | — | — |
| `real_s0_wesaturate_photo_qoi` (qoi, 500×500) | 1.23 | 1.23 | 1.45 | 1.18× | — | — | — |

Summary: vs. Host C/C++ (14 paired), `libimg` SIMD is **`14W/0T/0L`** (**`2.39×`** geomean, `1.40–11.42×`; Safe `1.91×` geomean). Vs. `image-rs 0.25.10` (20 paired, including QOI/PPM/BMP/TGA/HDR/ICO), `libimg` SIMD is **`20W/0T/0L`** (**`1.68×`** geomean, `1.05–4.12×`). `libimg` SIMD is `bit_exact` vs. Safe on 21/22 inputs and `within_tol` on the remaining 1 `f32` DNG.

**Encode SIMD (JPEG, Lossy WebP VP8 & PNG) vs. Host C/C++** (`run-m25-sota-5f9b0eb8d03d`, dedicated `libimg-*-enc-{safe,simd}` engine IDs keeping the 14-row Host C decode scoreboard denominator unchanged; `cwebp -m 0` is a CLI subprocess from uncompressed PPM):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | PSNR (dB) | Parity | Notes |
|---|---|---|---:|---:|---:|---|---|
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG Encode (safe) (1T) | 32.23 ms | 106.40 | 41.30 | `verified` | out=544310 B |
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG Encode (SIMD) (1T) | 11.14 ms | 307.97 | 41.30 | `bit_exact` | out=544310 B; 2.89x vs safe; wire_exact=true |
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG Encode (SIMD) (8T) | 3.25 ms | 1054.85 | 41.30 | `bit_exact` | out=544310 B; decoded pixels bit-exact vs 1T (8T) |
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libjpeg-turbo 3.1.3 (1T) | 11.17 ms | 307.10 | 41.17 | `verified` | out=545329 B; tjCompress2 q85 4:2:0 |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG Encode (safe) (1T) | 59.98 ms | 57.18 | 42.66 | `verified` | out=693109 B |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG Encode (SIMD) (1T) | 16.95 ms | 202.34 | 42.66 | `bit_exact` | out=693109 B; 3.54x vs safe; wire_exact=true |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG Encode (SIMD) (8T) | 3.46 ms | 990.98 | 42.66 | `bit_exact` | out=693109 B; decoded pixels bit-exact vs 1T (8T) |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libjpeg-turbo 3.1.3 (1T) | 18.27 ms | 187.71 | 42.51 | `verified` | out=695985 B; tjCompress2 q85 4:4:4 |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | libimg WebP VP8 Encode (safe) (1T) | 105.55 ms | 32.49 | 37.55 | `verified` | out=232078 B |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | libimg WebP VP8 Encode (SIMD) (1T) | 65.05 ms | 52.71 | 37.55 | `bit_exact` | out=232078 B; 1.62x vs safe; wire_exact=true |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | libwebp 1.6.0 (1T) | 301.85 ms | 11.36 | 37.46 | `verified` | out=204828 B; WebPEncodeRGB q75 (default m=4) |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | cwebp 1.6.0 -m 0 (CLI) (1T) | 88.46 ms | 38.77 | 37.18 | `verified` | out=279050 B; cwebp -m 0 -q 75 CLI (PPM input, incl. startup & file I/O) |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | libimg WebP VP8 Encode (safe) (1T) | 123.54 ms | 27.76 | 39.18 | `verified` | out=337118 B |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | libimg WebP VP8 Encode (SIMD) (1T) | 76.66 ms | 44.73 | 39.18 | `bit_exact` | out=337118 B; 1.61x vs safe; wire_exact=true |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | libwebp 1.6.0 (1T) | 348.22 ms | 9.85 | 39.83 | `verified` | out=333542 B; WebPEncodeRGB q85 (default m=4) |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | cwebp 1.6.0 -m 0 (CLI) (1T) | 104.56 ms | 32.80 | 39.59 | `verified` | out=433218 B; cwebp -m 0 -q 85 CLI (PPM input, incl. startup & file I/O) |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libimg PNG Encode (safe) (1T) | 95.89 ms | 35.76 | — | `bit_exact` | out=4602701 B; lossless round-trip |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libimg PNG Encode (SIMD) (1T) | 16.87 ms | 203.30 | — | `bit_exact` | out=4602701 B; 5.68x vs safe; wire_exact=true |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libpng 1.6.59 (default) (1T) | 1.24 s | 2.76 | — | `verified` | out=4408302 B; libpng Z_DEFAULT_COMPRESSION; lossless round-trip verified |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libpng 1.6.59 (fast) (1T) | 262.84 ms | 13.05 | — | `verified` | out=4993984 B; libpng Z_BEST_SPEED (z=1); lossless round-trip verified |

Summary (5/5 `libimg` SIMD 1T `bit_exact` vs. Safe 1T): SIMD 1T is **`2.73×`** geomean vs. Safe 1T (`1.61–5.68×`) and **`4W/1T/0L`** (**`3.24×`** geomean, `1.00–15.58×`) vs. the fastest in-process Host C encoder per input (`libjpeg-turbo 3.1.3`, `libwebp 1.6.0` (default `m=4`), `libpng 1.6.59` fast `z=1`).

**M24 Codec Workloads (Progressive `SOF2` JPEG, Ultra-Fast PNG, EXR `DWAA`/`DWAB` SIMD & AV1 10/12-bit SIMD)** (`run-m25-sota-5f9b0eb8d03d`, 1T in-process; dedicated engine IDs preserving all prior decode/encode scoreboard denominators):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | PSNR (dB) | Parity | Notes |
|---|---|---|---:|---:|---:|---|---|
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG SOF2 Encode (safe) (1T) | 67.13 ms | 51.08 | 41.30 | `verified` | out=519002 B (sof0=544310 B, -4.65%); pixels==SOF0 |
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG SOF2 Encode (SIMD) (1T) | 45.86 ms | 74.78 | 41.30 | `bit_exact` | out=519002 B (-4.65% vs SOF0); 1.46x vs safe; wire_exact=true |
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG SOF2 Encode (safe) (1T) | 94.59 ms | 36.25 | 42.66 | `verified` | out=669494 B (sof0=693109 B, -3.41%); pixels==SOF0 |
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG SOF2 Encode (SIMD) (1T) | 64.63 ms | 53.06 | 42.66 | `bit_exact` | out=669494 B (-3.41% vs SOF0); 1.46x vs safe; wire_exact=true |
| `png_encode_fast` | `real_flower_2268x1512_rgb8_fast` (2268×1512) | libimg Fast PNG Encode (safe) (1T) | 92.81 ms | 36.95 | — | `bit_exact` | out=4602701 B; 0.27x vs image-rs-png-fast-adapt; lossless |
| `png_encode_fast` | `real_flower_2268x1512_rgb8_fast` (2268×1512) | libimg Fast PNG Encode (SIMD) (1T) | 17.99 ms | 190.58 | — | `bit_exact` | out=4602701 B; 5.16x vs safe; 1.41x vs image-rs-png-fast-adapt; wire_exact=true |
| `png_encode_fast` | `real_flower_2268x1512_rgb8_fast` (2268×1512) | image-rs 0.25.10 PNG (Fast+Adaptive) (1T) | 25.38 ms | 135.12 | — | `bit_exact` | out=4750913 B; CompressionType::Fast + FilterType::Adaptive; lossless |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwaa` (1262×860) | libimg EXR DWA (safe) (1T) | 11.82 ms | 91.81 | 77.83 | `verified` | in=304734 B; safe 1T reference |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwaa` (1262×860) | libimg EXR DWA (SIMD) (1T) | 8.25 ms | 131.51 | 77.83 | `bit_exact` | in=304734 B; 1.43x vs safe; bit_exact=true max_abs_err=0.000e0 |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwab` (1262×860) | libimg EXR DWA (safe) (1T) | 10.66 ms | 101.80 | 77.83 | `verified` | in=286523 B; safe 1T reference |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwab` (1262×860) | libimg EXR DWA (SIMD) (1T) | 8.02 ms | 135.25 | 77.83 | `bit_exact` | in=286523 B; 1.33x vs safe; bit_exact=true max_abs_err=0.000e0 |
| `exr_dwa_decode_simd` | `real_s1_red_brick_dwaa` (1024×1024) | libimg EXR DWA (safe) (1T) | 18.14 ms | 57.81 | — | `verified` | in=1591913 B; safe 1T reference |
| `exr_dwa_decode_simd` | `real_s1_red_brick_dwaa` (1024×1024) | libimg EXR DWA (SIMD) (1T) | 14.21 ms | 73.79 | — | `bit_exact` | in=1591913 B; 1.28x vs safe; bit_exact=true max_abs_err=0.000e0 |
| `avif_hbd_decode` | `real_keong_500_10b_native` (500×500) | libimg AV1 10/12b (safe) (1T) | 15.95 ms | 15.67 | — | `verified` | in=73964 B; safe 1T reference |
| `avif_hbd_decode` | `real_keong_500_10b_native` (500×500) | libimg AV1 10/12b (SIMD) (1T) | 8.50 ms | 29.43 | — | `bit_exact` | in=73964 B; 1.88x vs safe; bit_exact=true |
| `avif_hbd_decode` | `real_keong_500_10b_420_aom` (500×500) | libimg AV1 10/12b (safe) (1T) | 28.71 ms | 8.71 | — | `verified` | in=15006 B; safe 1T reference |
| `avif_hbd_decode` | `real_keong_500_10b_420_aom` (500×500) | libimg AV1 10/12b (SIMD) (1T) | 9.13 ms | 27.37 | — | `bit_exact` | in=15006 B; 3.14x vs safe; bit_exact=true |
| `avif_hbd_decode` | `real_keong_500_12b_420_aom` (500×500) | libimg AV1 10/12b (safe) (1T) | 29.80 ms | 8.39 | — | `verified` | in=13276 B; safe 1T reference |
| `avif_hbd_decode` | `real_keong_500_12b_420_aom` (500×500) | libimg AV1 10/12b (SIMD) (1T) | 8.52 ms | 29.34 | — | `bit_exact` | in=13276 B; 3.50x vs safe; bit_exact=true |

Summary: progressive `SOF2` JPEG SIMD **`1.46×`** geomean vs. Safe (2/2 `bit_exact`); fast PNG SIMD **`5.16×`** geomean vs. Safe (1/1 `bit_exact`) and **`1.41×`** vs. `image-rs-png-fast-adapt`; EXR `DWAA`/`DWAB` decode SIMD **`1.34×`** geomean vs. Safe (3/3 `bit_exact`); AV1 10/12-bit decode SIMD **`2.74×`** geomean vs. Safe (3/3 `bit_exact`).

**M25 Codec & Sequence Workloads (AV1/AVIF Encode SIMD & Multi-Tile, MT VP8 Wavefront Decode & Animated Sequences)** (`run-m25-sota-5f9b0eb8d03d`, dedicated `workload_id`/`engine_id`s preserving all prior decode/encode scoreboard denominators; `ffmpeg` rows are black-box CLI subprocesses; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median` for multi-frame sequences):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | PSNR (dB) | Parity | Notes |
|---|---|---|---:|---:|---:|---|---|
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF Safe 1T (1x1) (1T) | 37.40 ms | 7.01 | 39.65 | `reference` | tiles=1x1; out_bytes=41423; psnr_db=39.65 |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF SIMD 1T (1x1) (1T) | 19.81 ms | 13.23 | 39.65 | `bit_exact` | tiles=1x1; out_bytes=41423; wire-exact vs safe |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF Safe 1T (4x2) (1T) | 39.01 ms | 6.72 | 39.66 | `reference` | tiles=4x2 (log2 2,1); out_bytes=42297 |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF SIMD 1T (4x2) (1T) | 18.21 ms | 14.40 | 39.66 | `bit_exact` | tiles=4x2 (log2 2,1); out_bytes=42297; wire-exact vs tile-safe |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF SIMD 8T (4x2) (8T) | 4.68 ms | 56.04 | 39.66 | `bit_exact` | tiles=4x2 (log2 2,1); out_bytes=42297; wire-exact vs tile-safe |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | ffmpeg libaom-av1 CLI (1T) (1T) | 535.23 ms | 0.49 | 37.70 | `verified` | black-box CLI; out_bytes=14608; psnr_db=37.70; args=-c:v libaom-av1 -still-picture 1 -cpu-used 8 -crf 23 -pix_fmt yuv420p -threads 1 |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | ffmpeg librav1e CLI (1T) (1T) | 307.38 ms | 0.85 | 38.58 | `verified` | black-box CLI; out_bytes=21466; psnr_db=38.58; args=-c:v librav1e -speed 8 -qp 92 -pix_fmt yuv420p -rav1e-params threads=1 |
| `webp_vp8_mt` | `real_flower_2268x1512_q80_p8` (2268×1512) | libimg VP8 Safe 1T (1T) | 66.01 ms | 51.95 | — | `reference` | token_partitions=8 |
| `webp_vp8_mt` | `real_flower_2268x1512_q80_p8` (2268×1512) | libimg VP8 SIMD 1T (1T) | 62.87 ms | 54.54 | — | `bit_exact` | token_partitions=8; bit-exact vs safe |
| `webp_vp8_mt` | `real_flower_2268x1512_q80_p8` (2268×1512) | libimg VP8 SIMD 8T (8T) | 44.49 ms | 77.09 | — | `bit_exact` | token_partitions=8; wavefront bit-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_delta_enc_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 7.11 ms | 9.22 | — | `reference` | delta_bytes=10892; full_bytes=46512; composited-exact |
| `seq_anim_simd` | `webp_anim_8f_delta_enc_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 6.79 ms | 9.66 | — | `bit_exact` | delta_bytes=10892; full_bytes=46512; wire-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_enc_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 33.28 ms | 1.97 | — | `reference` | out_bytes=46512 |
| `seq_anim_simd` | `webp_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 32.89 ms | 1.99 | — | `bit_exact` | out_bytes=46512; wire-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 7.94 ms | 8.26 | — | `bit_exact` | out_bytes=46512; wire-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_dec_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 1.09 ms | 60.00 | — | `reference` | frames=8; wire_bytes=10892 |
| `seq_anim_simd` | `webp_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 703.6 µs | 93.15 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 638.7 µs | 102.61 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_enc_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 45.92 ms | 1.43 | — | `reference` | out_bytes=172765 |
| `seq_anim_simd` | `gif_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 45.80 ms | 1.43 | — | `bit_exact` | out_bytes=172765; wire-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 9.49 ms | 6.91 | — | `bit_exact` | out_bytes=172765; wire-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_dec_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 1.81 ms | 36.26 | — | `reference` | frames=8; wire_bytes=172765 |
| `seq_anim_simd` | `gif_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 1.47 ms | 44.55 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 1.62 ms | 40.56 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_enc_128x128` (8×128×128) | libimg Seq Safe 1T (1T) | 14.62 ms | 1.12 | — | `reference` | out_bytes=23455 |
| `seq_anim_simd` | `avis_anim_8f_enc_128x128` (8×128×128) | libimg Seq SIMD 1T (1T) | 6.59 ms | 2.49 | — | `bit_exact` | out_bytes=23455; wire-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_enc_128x128` (8×128×128) | libimg Seq SIMD 8T (8T) | 1.50 ms | 10.93 | — | `bit_exact` | out_bytes=23455; wire-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_dec_128x128` (8×128×128) | libimg Seq Safe 1T (1T) | 4.29 ms | 3.82 | — | `reference` | frames=8; wire_bytes=23455 |
| `seq_anim_simd` | `avis_anim_8f_dec_128x128` (8×128×128) | libimg Seq SIMD 1T (1T) | 2.31 ms | 7.10 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_dec_128x128` (8×128×128) | libimg Seq SIMD 8T (8T) | 861.8 µs | 19.01 | — | `bit_exact` | frames=8; bit-exact vs safe |

Summary: AVIF encode (1×1 SIMD 1T **`1.89×`** vs. Safe 1T, 4×2 tiled SIMD 1T **`2.14×`** & 8T **`8.34×`** vs. tiled Safe 1T); 8-partition VP8 decode SIMD 1T **`1.05×`** & 8T **`1.48×`** vs. Safe 1T (**`1.41×`** vs. SIMD 1T); animated sequences SIMD 1T **`1.35×`** geomean (7 paired) & MT SIMD **`3.52×`** geomean (6 paired) vs. Safe 1T.

**OpenEXR `DWAA`/`DWAB` & ISO/TS 21496-1 UltraHDR Gain Maps (1-ch & 3-ch, AVIF `grpl`/`altr`)** (`run-m25-sota-5f9b0eb8d03d`, `forbid_unsafe`, 1T in-process):

| Workload | Input (dims) | Variant | Median | MP/s | PSNR (dB) | RMSE | Notes |
|---|---|---|---:|---:|---:|---:|---|
| `exr_dwa_encode` | `real_s1_goldengate_dwaa` (1262×860) | `dwaa_32_huff_q45` | 66.06 ms | 16.43 | 77.83 | 0.08801 | encoded 304734 B (ratio 56.98x vs raw RGBA_F32, level=45) |
| `exr_dwa_decode` | `real_s1_goldengate_dwaa` (1262×860) | `dwaa_32_huff_q45` | 11.82 ms | 91.86 | 77.83 | 0.08801 | lossy DCT + lossless RLE alpha (peak=685.50) |
| `exr_dwa_encode` | `real_s1_goldengate_dwab` (1262×860) | `dwab_256_huff_q45` | 60.23 ms | 18.02 | 77.83 | 0.08801 | encoded 286523 B (ratio 60.61x vs raw RGBA_F32, level=45) |
| `exr_dwa_decode` | `real_s1_goldengate_dwab` (1262×860) | `dwab_256_huff_q45` | 10.71 ms | 101.36 | 77.83 | 0.08801 | lossy DCT + lossless RLE alpha (peak=685.50) |
| `ultrahdr_encode` | `synth_ultrahdr_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp` | 30.57 ms | 25.72 | 53.02 | 0.00893 | compute_gain_map(2x, 1ch) + encode -> 38369 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp` | 21.17 ms | 37.16 | 53.02 | 0.00893 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 1ch) |
| `ultrahdr_encode` | `synth_ultrahdr_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr` | 23.37 ms | 8.41 | 51.68 | 0.01043 | compute_gain_map(2x, 1ch) + encode -> 4135 B (ftyp tmap + pixi + grpl/altr) |
| `ultrahdr_reconstruct` | `synth_ultrahdr_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr` | 9.33 ms | 21.07 | 51.68 | 0.01043 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 1ch) |
| `ultrahdr_encode` | `synth_ultrahdr_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0` | 55.99 ms | 14.05 | 57.02 | 0.00564 | compute_gain_map(2x, 1ch) + encode -> 374547 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0` | 50.60 ms | 15.54 | 57.02 | 0.00564 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 1ch) |
| `ultrahdr_encode` | `synth_ultrahdr_mc_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp_3ch` | 36.36 ms | 21.63 | 55.91 | 0.00640 | compute_gain_map(2x, 3ch) + encode -> 41634 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_mc_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp_3ch` | 40.90 ms | 19.23 | 55.91 | 0.00640 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 3ch) |
| `ultrahdr_encode` | `synth_ultrahdr_mc_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr_3ch` | 25.66 ms | 7.66 | 53.83 | 0.00814 | compute_gain_map(2x, 3ch) + encode -> 4647 B (ftyp tmap + pixi + grpl/altr) |
| `ultrahdr_reconstruct` | `synth_ultrahdr_mc_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr_3ch` | 15.41 ms | 12.75 | 53.83 | 0.00814 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 3ch) |
| `ultrahdr_encode` | `synth_ultrahdr_mc_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0_3ch` | 57.09 ms | 13.78 | 67.84 | 0.00162 | compute_gain_map(2x, 3ch) + encode -> 538463 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_mc_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0_3ch` | 75.21 ms | 10.46 | 67.84 | 0.00162 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 3ch) |

**M22 Codec & Agent Primitives (JPEG DCT Shrink-on-Load, CMYK TIFF, `probe --agent` NDJSON)** (`run-m25-sota-5f9b0eb8d03d`, `forbid_unsafe`, 1T in-process; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median`, matching `burst_hdr`):

| Workload | Input (dims) | Variant | Median | MP/s | Notes |
|---|---|---|---:|---:|---|
| `jpeg_decode_scaled` | `real_flower_q85_420_1_1` (2268×1512) | `dct_scale_1_1` | 9.98 ms | 343.67 | out=2268x1512 (10287648 B); 1.00x vs 1/1 |
| `jpeg_decode_scaled` | `real_flower_q85_420_1_2` (2268×1512) | `dct_scale_1_2` | 8.23 ms | 416.56 | out=1134x756 (2571912 B); 1.21x vs 1/1; no full-frame buffer |
| `jpeg_decode_scaled` | `real_flower_q85_420_1_4` (2268×1512) | `dct_scale_1_4` | 4.82 ms | 711.53 | out=567x378 (642978 B); 2.07x vs 1/1; no full-frame buffer |
| `jpeg_decode_scaled` | `real_flower_q85_420_1_8` (2268×1512) | `dct_scale_1_8` | 3.93 ms | 871.49 | out=284x189 (161028 B); 2.54x vs 1/1; no full-frame buffer |
| `tiff_cmyk_encode` | `synth_cmyk8_512x512` (512×512) | `cmyk8_deflate_300ppi` | 28.05 ms | 9.35 | Photometric=5 InkSet=CMYK 300ppi Deflate -> 619446 B |
| `tiff_cmyk_encode` | `synth_cmyk16_512x512` (512×512) | `cmyk16_deflate_300ppi` | 43.03 ms | 6.09 | Photometric=5 InkSet=CMYK 300ppi Deflate -> 744772 B |
| `probe_agent_ndjson` | `synth_batch_50x256_jpeg` (50×256×256) | `libimg_probe_v1_cull_cluster` | 187.79 ms | 0.35 | 50 frames ok=50 bursts=10 ndjson=34625 B (cull+pHash+dHash+cluster) |

**Native JPEG XL (Modular + Lossy VarDCT/XYB, incl. Multi-MP) vs. `djxl`/`cjxl 0.11.2` CLI** (`run-m25-sota-5f9b0eb8d03d`, `n = 7`; `djxl`/`cjxl` are CLI subprocesses including startup & file I/O; matched at equal thread count when `djxl` MT is recorded, else 1T):

| Workload | Case | Engine (Thr) | `libimg` JXL | Oracle CLI | Ratio | Parity |
|---|---|---|---:|---:|---:|---|
| `jxl_encode_lossless` | `synth_rgb8_600x300` | `libimg-jxl-safe` (1T) | 6.52 ms | 56.28 ms (cjxl-0.11.2 1T) | 8.63× | `bit_exact` |
| `jxl_decode_lossless` | `synth_rgb8_600x300_libimg` | `libimg-jxl-safe` (1T) | 11.27 ms | 19.47 ms (djxl-0.11.2 1T) | 1.73× | `bit_exact` |
| `jxl_decode_lossless` | `synth_rgb8_600x300_cjxl_e5` | `libimg-jxl-safe` (1T) | 43.08 ms | 50.11 ms (djxl-0.11.2 1T) | 1.16× | `bit_exact` |
| `jxl_encode_lossless` | `real_dji_16bit` | `libimg-jxl-safe` (1T) | 280.0 µs | 12.33 ms (cjxl-0.11.2 1T) | 44.0× | `bit_exact` |
| `jxl_decode_lossless` | `real_dji_16bit_libimg` | `libimg-jxl-safe` (1T) | 249.1 µs | 11.59 ms (djxl-0.11.2 1T) | 46.5× | `bit_exact` |
| `jxl_decode_lossless` | `real_dji_16bit_cjxl_e5` | `libimg-jxl-safe` (1T) | 1.15 ms | 11.63 ms (djxl-0.11.2 1T) | 10.1× | `bit_exact` |
| `jxl_encode_lossless` | `real_keong_500` | `libimg-jxl-safe` (1T) | 10.19 ms | 72.06 ms (cjxl-0.11.2 1T) | 7.07× | `bit_exact` |
| `jxl_decode_lossless` | `real_keong_500_libimg` | `libimg-jxl-safe` (1T) | 10.02 ms | 23.75 ms (djxl-0.11.2 1T) | 2.37× | `bit_exact` |
| `jxl_decode_lossless` | `real_keong_500_cjxl_e5` | `libimg-jxl-safe` (1T) | 64.43 ms | 74.26 ms (djxl-0.11.2 1T) | 1.15× | `bit_exact` |
| `jxl_encode_lossless` | `real_alpha_500` | `libimg-jxl-safe` (1T) | 10.37 ms | 92.34 ms (cjxl-0.11.2 1T) | 8.91× | `bit_exact` |
| `jxl_decode_lossless` | `real_alpha_500_libimg` | `libimg-jxl-safe` (1T) | 11.98 ms | 28.34 ms (djxl-0.11.2 1T) | 2.37× | `bit_exact` |
| `jxl_decode_lossless` | `real_alpha_500_cjxl_e5` | `libimg-jxl-safe` (1T) | 79.95 ms | 90.99 ms (djxl-0.11.2 1T) | 1.14× | `bit_exact` |
| `jxl_conformance` | `real_s1_bicycles_jxl` | `libimg-jxl-safe` (1T) | 107.68 ms | — | — | `within_tol` (native XYB Modular decode (verified max_abs_err=1 <= 1 LSB vs djxl 0.11.2)) |
| `jxl_conformance` | `real_s1_patches_jxl` | `libimg-jxl-safe` (1T) | — | — | — | `unsupported` (fail-closed UnsupportedFeature (ReferenceOnly frame_type 2 / patches; handled via libimg-plugin-jxl)) |
| `jxl_decode_vardct` | `synth_rgb8_600x300_vardct_d1` | `libimg-jxl-safe` (1T) | 13.23 ms | 19.58 ms (djxl-0.11.2 1T) | 1.48× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.34 dB) |
| `jxl_decode_vardct` | `synth_rgb8_600x300_vardct_d1` | `libimg-jxl-simd` (1T) | 6.98 ms | 19.58 ms (djxl-0.11.2 1T) | 2.81× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.34 dB) |
| `jxl_decode_vardct` | `synth_rgb8_600x300_vardct_d1` | `libimg-jxl-simd` (8T) | 4.95 ms | 19.58 ms (djxl-0.11.2 1T) | 3.95× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.34 dB) |
| `jxl_decode_vardct` | `real_keong_500_vardct_d1` | `libimg-jxl-safe` (1T) | 15.83 ms | 22.95 ms (djxl-0.11.2 1T) | 1.45× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.68 dB) |
| `jxl_decode_vardct` | `real_keong_500_vardct_d1` | `libimg-jxl-simd` (1T) | 6.59 ms | 22.95 ms (djxl-0.11.2 1T) | 3.48× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.68 dB) |
| `jxl_decode_vardct` | `real_keong_500_vardct_d1` | `libimg-jxl-simd` (8T) | 4.15 ms | 22.95 ms (djxl-0.11.2 1T) | 5.53× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.68 dB) |
| `jxl_decode_vardct_multimp` | `synth_rgb8_2268x1512_vardct_d1_e3` | `libimg-jxl-safe` (1T) | 229.54 ms | 140.51 ms (djxl-0.11.2 1T) | 0.61× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.34 dB) |
| `jxl_decode_vardct_multimp` | `synth_rgb8_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (1T) | 113.78 ms | 140.51 ms (djxl-0.11.2 1T) | 1.23× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.34 dB) |
| `jxl_decode_vardct_multimp` | `synth_rgb8_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (8T) | 36.88 ms | 56.21 ms (djxl-0.11.2 8T) | 1.52× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.34 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e3` | `libimg-jxl-safe` (1T) | 233.45 ms | 126.56 ms (djxl-0.11.2 1T) | 0.54× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.21 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (1T) | 82.39 ms | 126.56 ms (djxl-0.11.2 1T) | 1.54× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.21 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (8T) | 34.16 ms | 50.87 ms (djxl-0.11.2 8T) | 1.49× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.21 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e7` | `libimg-jxl-safe` (1T) | 188.75 ms | 123.79 ms (djxl-0.11.2 1T) | 0.66× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 7; max_abs_err=1 LSB vs djxl 0.11.2, 54.20 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e7` | `libimg-jxl-simd` (1T) | 79.73 ms | 123.79 ms (djxl-0.11.2 1T) | 1.55× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 7; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.20 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e7` | `libimg-jxl-simd` (8T) | 33.98 ms | 53.63 ms (djxl-0.11.2 8T) | 1.58× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 7; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.20 dB) |

Summary: lossless decode **`8W/0T/0L`** (**`3.02×`** geomean vs. `djxl 0.11.2`); lossless encode **`4W/0T/0L`** (**`12.44×`** geomean vs. `cjxl 0.11.2`); lossy VarDCT decode (`jxl_decode_vardct`, `≤ 1 LSB` vs. `djxl 0.11.2` 1T): safe 1T **`2W/0T/0L`** (**`1.46×`**), SIMD 1T **`2W/0T/0L`** (**`3.13×`**), SIMD 8T **`2W/0T/0L`** (**`4.68×`**); multi-MP VarDCT (`jxl_decode_vardct_multimp`): SIMD 1T **`3W/0T/0L`** (**`1.43×`** vs. `djxl` 1T), SIMD 8T **`3W/0T/0L`** (**`1.53×`** vs. `djxl` 8T, **`3.72×`** vs. `djxl` 1T).

**14-Vendor 37-RAW Unpack Matrix vs. `LibRaw 0.22.1` & `darktable/RawSpeed 5.4.1`** (`run-m21-sota-365acf2534a2`, retained from M21 `365acf25` — `raw.pixls.us` outage, not re-measured on `5f9b0eb8`; see outage note for `crates/libimg-raw` diff, median ms; `libimg` & `LibRaw` in-process `n = 5`, `darktable` `-d perf` `[dt_dev_load_raw]` `n = 3`):

| Fixture (fmt, dims) | Safe 1T | SIMD 1T | SIMD 8T | LibRaw 1T | LibRaw 8T | vs LR 1T | DT/RS 1T | DT/RS 8T | vs DT 1T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_s1_sigma_fp_dng` (dng, 1936×1090) | 1.32 | 1.31 | 1.63 | 27.67 | 25.96 | 21.1× | 12.00 | 13.00 | 9.13× |
| `real_s1_canon_5d3_dng` (dng, 1920×818) | 7.20 | 7.90 | 7.49 | 56.36 | 37.79 | 7.13× | — | — | — |
| `real_s2_sony_a7s_arw` (arw, 2816×1872) | 16.98 | 3.80 | 3.23 | 27.57 | 27.43 | 7.26× | 47.00 | 43.00 | 12.4× |
| `real_s2_sony_a7m4_arw` (arw, 5120×3584) | 150.08 | 132.41 | 32.53 | 330.59 | 359.39 | 2.50× | 187.00 | 104.00 | 1.41× |
| `real_s2_fuji_xt2_raf` (raf, 6000×4000) | 364.45 | 374.82 | 77.27 | 1171.09 | 164.76 | 3.12× | 1173.00 | 268.00 | 3.13× |
| `real_s2_fuji_xs10_raf` (raf, 6240×4160) | 418.83 | 399.75 | 109.93 | 1290.91 | 338.81 | 3.23× | 1303.00 | 372.00 | 3.26× |
| `real_s3_fuji_gfx50s_raf` (raf, 8256×6192) | 695.07 | 711.09 | 232.47 | 2344.09 | 544.01 | 3.30× | 2080.00 | 518.00 | 2.93× |
| `real_s2_fuji_xs10_lossy_raf` (raf, 6240×4160) | 579.48 | 554.18 | 165.74 | 1560.25 | 368.79 | 2.82× | — | — | — |
| `real_s2_nikon_d3_nef` (nef, 4288×2844) | 54.22 | 52.73 | 52.72 | 237.79 | 245.86 | 4.51× | 75.00 | 80.00 | 1.42× |
| `real_s2_nikon_z30_nef` (nef, 5600×3728) | 89.71 | 118.28 | 133.93 | 410.06 | 443.22 | 3.47× | 141.00 | 155.00 | 1.19× |
| `real_s2_nikon_d3_12ll_nef` (nef, 4288×2844) | 52.22 | 55.31 | 56.52 | 278.20 | 251.65 | 5.03× | 77.00 | 69.00 | 1.39× |
| `real_s2_nikon_d2h_12lossy_nef` (nef, 2496×1648) | 22.40 | 22.11 | 21.94 | 76.84 | 98.98 | 3.47× | 29.00 | 36.00 | 1.31× |
| `real_s2_nikon_d3_14lossy_nef` (nef, 4288×2844) | 64.56 | 76.15 | 75.65 | 230.37 | 236.99 | 3.03× | 83.00 | 102.00 | 1.09× |
| `real_s2_canon_40d_cr2` (cr2, 3944×2622) | 62.47 | 51.80 | 51.80 | 338.82 | 261.64 | 6.54× | 85.00 | 85.00 | 1.64× |
| `real_s2_canon_r6_cr3` (cr3, 3408×2272) | 87.50 | 72.90 | 15.51 | 93.87 | 37.56 | 1.29× | 117.00 | 46.00 | 1.60× |
| `real_s2_canon_m50_craw_cr3` (cr3, 6000×4000) | 283.15 | 192.61 | 58.33 | 383.14 | 124.38 | 1.99× | 439.00 | 185.00 | 2.28× |
| `real_s2_canon_r6m2_craw_dp_cr3` (cr3, 3744×2496) | 116.14 | 86.48 | 16.57 | 127.40 | 52.36 | 1.47× | 163.00 | 59.00 | 1.88× |
| `real_s2_olympus_em1m2_orf` (orf, 5240×3912) | 194.67 | 194.54 | 197.13 | 476.60 | 452.29 | 2.45× | 427.00 | 411.00 | 2.19× |
| `real_s2_om_system_om1_orf` (orf, 5220×3912) | 179.28 | 191.62 | 188.51 | 645.19 | 633.36 | 3.37× | 392.00 | 361.00 | 2.05× |
| `real_s2_panasonic_lx7_rw2` (rw2, 2736×2736) | 37.56 | 40.39 | 9.41 | 78.01 | 82.41 | 1.93× | 55.00 | 35.00 | 1.36× |
| `real_s2_panasonic_gh5s_rw2` (rw2, 2752×2752) | 6.57 | 2.26 | 1.86 | 19.73 | 18.08 | 8.72× | 47.00 | 47.00 | 20.8× |
| `real_s2_panasonic_s5_rw2` (rw2, 6000×4000) | 39.66 | 10.69 | 18.99 | 70.17 | 51.21 | 6.56× | 142.00 | 136.00 | 13.3× |
| `real_s2_panasonic_s9_rw2` (rw2, 6000×4000) | 169.60 | 181.97 | 103.74 | 363.26 | 190.93 | 2.00× | 307.00 | 211.00 | 1.69× |
| `real_s2_pentax_istds_pef` (pef, 3040×2024) | 4.26 | 4.12 | 4.03 | 28.45 | 30.72 | 6.90× | 34.00 | 31.00 | 8.25× |
| `real_s2_pentax_k10d_pef` (pef, 3936×2624) | 50.79 | 54.38 | 52.77 | 168.45 | 179.13 | 3.10× | 76.00 | 80.00 | 1.40× |
| `real_s2_pentax_k1m2_pef` (pef, 4832×3238) | 80.04 | 80.98 | 83.00 | 273.51 | 262.47 | 3.38× | 147.00 | 106.00 | 1.82× |
| `real_s2_samsung_ex1_srw` (srw, 3688×2780) | 1.74 | 1.76 | 1.90 | 12.64 | 13.06 | 7.17× | 41.00 | 54.00 | 23.3× |
| `real_s2_samsung_nx5_srw` (srw, 4704×3124) | 10.41 | 10.26 | 9.97 | 115.58 | 67.26 | 11.3× | 122.00 | 68.00 | 11.9× |
| `real_s2_samsung_nx210_srw` (srw, 5632×3720) | 16.05 | 19.69 | 21.64 | 174.88 | 95.57 | 8.88× | 104.00 | 68.00 | 5.28× |
| `real_s2_samsung_nx3000_srw` (srw, 5600×3714) | 121.90 | 120.00 | 107.94 | 340.95 | 322.49 | 2.84× | 127.00 | 136.00 | 1.06× |
| `real_s2_leica_dlux109_rwl` (rwl, 3088×3088) | 47.55 | 49.55 | 12.09 | 84.60 | 82.12 | 1.71× | 73.00 | 34.00 | 1.47× |
| `real_s2_leica_vlux5_rwl` (rwl, 5472×3648) | 104.31 | 101.50 | 23.54 | 166.47 | 169.23 | 1.64× | 109.00 | 47.00 | 1.07× |
| `real_s3_hasselblad_h3d_3fr` (3fr, 7262×5456) | 216.49 | 217.16 | 212.57 | 640.86 | 616.93 | 2.95× | 225.00 | 219.00 | 1.04× |
| `real_s2_leaf_aptus22_mos` (mos, 4008×5344) | 169.53 | 172.46 | 167.86 | 406.29 | 388.98 | 2.36× | — | — | — |
| `real_s2_epson_rd1_erf` (erf, 3040×2024) | 3.79 | 3.64 | 3.72 | 31.93 | 31.87 | 8.78× | 20.00 | 23.00 | 5.50× |
| `real_s1_minolta_dimage5_mrw` (mrw, 2056×1544) | 0.341 | 0.292 | 0.289 | 4.23 | 4.50 | 14.5× | 12.00 | 12.00 | 41.1× |
| `real_s2_minolta_dynax5d_mrw` (mrw, 3016×2008) | 3.91 | 4.16 | 4.10 | 27.77 | 27.23 | 6.68× | 19.00 | 18.00 | 4.57× |

Summary (37/37 `libimg` `safe == simd == 8T` `bit_exact`): vs. `LibRaw 0.22.1`, `libimg` SIMD 1T is **`37W/0T/0L`** (**`4.02×`** geomean, `1.29–21.06×`) and SIMD 8T is **`37W/0T/0L`** (**`4.45×`** geomean). Vs. `darktable/RawSpeed 5.4.1` (`34/37` loaded, `3` unsupported), SIMD 1T is **`34W/0T/0L`** (**`3.05×`** geomean) and SIMD 8T is **`34W/0T/0L`** (**`3.38×`** geomean). Direct uncropped `LibRaw` `sizes.width×height` active-area SHA-256 matches `libimg` on 9/37 fixtures (the remaining 28 have different crop dimensions recorded in `sota_results.notes`). Zero-pixel `extract_raw_preview` (`raw_preview_extract`) extracted embedded previews on **`35/37`** RAWs (min **`2.8 µs`**, median **`62.8 µs`**, max **`320.8 µs`**).

**Color Science Quality & Speed vs. `RawTherapee 5.12` & `darktable 5.4.1`** (`run-m25-sota-5f9b0eb8d03d`; external rows are 1T black-box CLI on the exact exported DNG charts; real-RAW `real_demosaic_xtrans` / `real_develop_bayer` rows marked `†` are retained from M21 `run-m21-sota-365acf2534a2` due to `raw.pixls.us` outage):

| Workload | Input | Engine | Thr | Median | PSNR (dB) | Stripe (dB) | FC RMS | ΔE00 (mean/max) | HL RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cc24_dcp` | `synth_cc24_dcp` | libimg DCP + AMaZE | 1T | 6.25 ms | — | — | — | 0.01 / 0.02 | — |
| `cc24_dcp` | `synth_cc24_dcp` | libimg DCP + RCD | 1T | 4.34 ms | — | — | — | 0.01 / 0.02 | — |
| `cc24_dcp` | `synth_cc24_dcp` | RawTherapee 5.12 AMaZE | 1T | 79.69 ms | — | — | — | — | — |
| `cc24_dcp` | `synth_cc24_dcp` | darktable 5.4.1 RCD | 1T | 852.88 ms | — | — | — | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg Bilinear | 1T | 1.92 ms | 16.38 | 13.38 | 0.1517 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg MHC | 1T | 3.23 ms | 28.82 | 25.93 | 0.0442 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg RCD (safe) | 1T | 12.43 ms | 57.46 | 92.25 | 0.0016 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg RCD (SIMD) | 1T | 10.75 ms | 57.46 | 92.25 | 0.0016 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg AMaZE (safe) | 1T | 20.76 ms | 61.54 | 91.23 | 0.0009 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg AMaZE (SIMD) | 1T | 17.24 ms | 61.54 | 91.23 | 0.0009 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg DualRcdAmaze (safe) | 1T | 40.41 ms | 60.32 | 91.92 | 0.0010 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg DualRcdAmaze (SIMD) | 1T | 36.54 ms | 60.32 | 91.92 | 0.0010 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | RawTherapee 5.12 AMaZE | 1T | 97.05 ms | 49.78 | — | — | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | RawTherapee 5.12 RCD | 1T | 85.52 ms | 46.80 | — | — | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | darktable 5.4.1 RCD | 1T | 923.83 ms | 48.81 | — | — | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg X-Trans Bilinear | 1T | 37.63 ms | 14.84 | 11.83 | 0.1989 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg X-Trans Directional | 1T | 28.08 ms | 38.31 | 91.19 | 0.0124 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg XTransMarkesteijn | 1T | 44.87 ms | 60.41 | 91.20 | 0.0013 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg XTransMarkesteijn | 8T | 16.05 ms | 60.41 | 91.20 | 0.0013 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | RawTherapee 5.12 3-pass | 1T | 122.05 ms | 44.81 | — | — | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | darktable 5.4.1 Markesteijn | 1T | 894.58 ms | 48.06 | — | — | — | — |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL None | 1T | 50.8 µs | 20.28 | — | — | — | 0.0968 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL Clip | 1T | 166.3 µs | 15.10 | — | — | — | 0.1758 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL ColorRatio | 1T | 962.6 µs | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL LCH | 1T | 999.5 µs | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL Guided | 1T | 3.26 ms | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL None | 1T | 18.2 µs | 20.26 | — | — | — | 0.0971 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL Clip | 1T | 39.7 µs | 12.55 | — | — | — | 0.2358 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL ColorRatio | 1T | 218.3 µs | 30.33 | — | — | — | 0.0304 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL LCH | 1T | 264.1 µs | 20.55 | — | — | — | 0.0939 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL Guided | 1T | 1.11 ms | 35.06 | — | — | — | 0.0177 |
| `lateral_ca_defringe` | `synth_ca_512` | Uncorrected (ref) | 1T | 206.9 µs | 40.40 | — | 0.0117 | — | — |
| `lateral_ca_defringe` | `synth_ca_512` | libimg Auto CA + Defringe | 1T | 31.47 ms | 40.97 | — | 0.0110 | — | — |
| `lateral_ca_defringe` | `synth_ca_512` | libimg Manual CA (±0.003) | 1T | 56.22 ms | 64.88 | — | 0.0007 | — | — |
| `real_demosaic_xtrans`† | `real_s2_fuji_xt2_raf` | libimg X-Trans Directional | 1T | 2.82 s | — | — | — | — | — |
| `real_demosaic_xtrans`† | `real_s2_fuji_xt2_raf` | libimg XTransMarkesteijn | 1T | 4.39 s | — | — | — | — | — |
| `real_demosaic_xtrans`† | `real_s2_fuji_xt2_raf` | libimg XTransMarkesteijn | 8T | 646.52 ms | — | — | — | — | — |
| `real_demosaic_xtrans`† | `real_s2_fuji_xt2_raf` | RawTherapee 5.12 3-pass | 1T | 7.50 s | — | — | — | — | — |
| `real_demosaic_xtrans`† | `real_s2_fuji_xt2_raf` | darktable 5.4.1 Markesteijn | 1T | 6.13 s | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | libimg RCD (SIMD) | 1T | 108.68 ms | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | libimg AMaZE (SIMD) | 1T | 153.02 ms | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | libimg DualRcdAmaze (SIMD) | 1T | 294.33 ms | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | libimg AMaZE+Guided+Sigmoid | 1T | 762.54 ms | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | RawTherapee 5.12 AMaZE | 1T | 407.87 ms | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | RawTherapee 5.12 RCD | 1T | 323.67 ms | — | — | — | — | — |
| `real_develop_bayer`† | `real_s1_sigma_fp_dng` | darktable 5.4.1 RCD | 1T | 1.10 s | — | — | — | — | — |
| `tone_map_sigmoid` | `synth_sigmoid_512` | libimg Sigmoid | 1T | 39.16 ms | — | — | — | — | — |

**Mudroom Pure-Image Primitives & Stateless Batch Pipeline (Cull, `LookProfile`, Soft-Proof, Output Sharpen, `.cube` LUT, `ContactSheet`, Multi-Cam Ingest & Pipeline)** (`run-m25-sota-5f9b0eb8d03d`, 1T in-process; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median`):

| Workload | Input (dims) | Variant | Median | MP/s | Notes |
|---|---|---|---:|---:|---|
| `cull_telemetry` | `synth_proxy_512x512` (512×512) | `linear_fast` | 6.45 ms | 40.66 | 8x8 sharpness+blur+clip+pHash(0x06030e0fae3fee54)+dHash |
| `cull_telemetry` | `synth_proxy_512x512_noise` (512×512) | `linear_with_mad` | 10.23 ms | 25.63 | 8x8 sharpness+blur+clip+pHash(0x06030e0fae3fee54)+dHash+MAD |
| `cull_telemetry` | `synth_proxy_1024x1024_noise` (1024×1024) | `linear_with_mad` | 40.98 ms | 25.59 | 8x8 sharpness+blur+clip+pHash(0x06030e0fae3fee54)+dHash+MAD |
| `look_profile_solve` | `synth_proxy_256x256` (256×256) | `oklab_gauss_newton` | 783.2 µs | 83.68 | status=Matched ev=+0.459 res_l=0.0009 res_c=0.0007 |
| `look_profile_solve` | `synth_proxy_512x512` (512×512) | `oklab_gauss_newton` | 1.45 ms | 180.33 | status=Matched ev=+0.461 res_l=0.0009 res_c=0.0007 |
| `icc_softproof` | `synth_p3_to_srgb_512x512` (512×512) | `relcol_bpc_oog_mask` | 33.28 ms | 7.88 | oog=25.00% max_dE76=34.85 |
| `output_sharpen` | `synth_matte_300ppi_512x512` (512×512) | `matte_300ppi_14in` | 7.01 ms | 37.40 | sigma=1.05px strength=0.90 (incl. buf copy) |
| `cube_lut_parse` | `synth_cube_3d_33` (33³) | `lut_3d_33` | 3.50 ms | — | 35937 RGB triplets (970336 B) |
| `cube_lut_apply` | `synth_512x512_cube3d_33_tetra` (512×512) | `lut_3d_33_tetrahedral` | 5.63 ms | 46.59 | linear_srgb strength=1.0 (incl. buf copy) |
| `cube_lut_apply` | `synth_512x512_cube3d_33_trilin` (512×512) | `lut_3d_33_trilinear` | 7.05 ms | 37.19 | linear_srgb strength=1.0 (incl. buf copy) |
| `cube_lut_apply` | `synth_512x512_cube1d_1024` (512×512) | `lut_1d_1024_linear` | 4.60 ms | 56.99 | linear_srgb strength=1.0 (incl. buf copy) |
| `contact_sheet_compose` | `synth_16x256_4x4_fit` (16×256×256) | `grid_4x4_fit_badges` | 12.58 ms | 5.21 | 16 cells -> 786x786 RGBA8 (2471184 B, border+badges) |
| `contact_sheet_compose` | `synth_16x256_4x4_focus_crop` (16×256×256) | `grid_4x4_focus_crop_badges` | 3.94 ms | 16.65 | 16 cells -> 786x786 RGBA8 (2471184 B, border+badges) |
| `raw_multicam_ingest` | `synth_multicam_4x252x192_dng` (4×252×192) | `rggb_bggr_grbg_xtrans_smartraw` | 116.25 ms | 0.42 | 4 DNG bodies (RGGB/BGGR/GRBG/X-Trans): probe+cluster+decode+SmartRAW Neutral |
| `mudroom_pipeline_batch` | `synth_mudroom_4x252x192_dng` (4×252×192) | `probe_smartraw_lut_proof_srcset_sheet_xmp` | 186.62 ms | 0.26 | 4 DNGs -> 16 srcset outputs (315722 B) + 2x2 sheet + 4 clean XMP merges |

**M25 Style-Match & Editorial Geometry (`style_match_sota`)** (`run-m25-sota-5f9b0eb8d03d`, 1T in-process):

| Input (dims) | Engine | Median | MP/s | PSNR (dB) | ΔE00 (mean/max) | Parity | Notes |
|---|---|---:|---:|---:|---:|---|---|
| `synth_style_fit_single_pair_256x256` (256×256) | libimg StyleProfile Fit (1-pair) | 484.13 ms | 0.14 | 49.80 | 0.17 / 2.55 | `verified` | fit_style_from_raw_pairs(single_pair, lut_size=17); de00_mean=0.169; de00_max=2.549 |
| `synth_style_apply_6stage_256x256` (256×256) | libimg StyleProfile Apply (6-stage) | 53.13 ms | 1.23 | — | — | `verified` | raw_edit+vignette+halation+curve+lut17+clarity+sharpen+grain (deterministic seed=2025) |
| `synth_geom_single_pass_256x256` (256×256) | libimg Geometry Single-Pass (CPU) | 32.97 ms | 1.99 | — | — | `verified` | k1=-0.06 k2=0.01 keystone=(4,-2) rot=3.5deg scale=1.08 auto_crop -> 256x256 |
| `synth_geom_roundtrip_256x256` (256×256) | libimg Geometry Single-Pass (CPU) | 64.49 ms | 1.02 | 79.23 | — | `verified` | rot +15deg then -15deg (Lanczos3); central 50% ROI accuracy |

**2D-Tiled `wgpu` SmartRAW, Color Compute, Fused `RgbaF32` Mega-Pipeline & `StyleProfile`/`Geometry` (51.1 MP `fuji_gfx50s`, X-Trans/DCP, `.cube` LUT, ICC Soft-Proof, Sharpen, `rgba_mega`/`sharpen_mega`, `wgpu_style_geom` & `1024×768` Seam Crops)** (`run-m25-sota-5f9b0eb8d03d`; real-RAW `fuji_gfx50s`/`fuji_xt2` rows marked `†` retained from M21 `run-m21-sota-365acf2534a2` — `raw.pixls.us` outage, not re-measured on `5f9b0eb8`; see outage note for `crates/libimg-wgpu` diff, Lavapipe `llvmpipe` on `taskset -c 0-7` vs. 1T CPU, 38 built-in + 4 direct WGSL shaders, `vram_live_bytes = 0` after every run):

| Pipeline | Input (dims) | Engine | Median | Peak VRAM | Cap | Tiles (inner/halo) | Seam maxΔ | CPU maxΔ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `synth_xtrans_directional` | `synth_xtrans_chart_252x192` (252×192) | libimg CPU 1T (ref) | 2.09 ms | — | — | — | — | — |
| `synth_xtrans_directional` | `synth_xtrans_chart_252x192` (252×192) | libimg wgpu 2D-Tiled | 8.71 ms | 1.16 MiB | — | 4 (126/+10) | 0.000e0 | 1.669e-06 |
| `synth_xtrans_markesteijn` | `synth_xtrans_chart_252x192` (252×192) | libimg CPU 1T (ref) | 9.51 ms | — | — | — | — | — |
| `synth_xtrans_markesteijn` | `synth_xtrans_chart_252x192` (252×192) | libimg wgpu 2D-Tiled | 34.16 ms | 1.53 MiB | — | 4 (126/+15) | 0.000e0 | 5.484e-06 |
| `synth_xtrans_markesteijn_dcp` | `synth_xtrans_chart_252x192` (252×192) | libimg CPU 1T (ref) | 19.64 ms | — | — | — | — | — |
| `synth_xtrans_markesteijn_dcp` | `synth_xtrans_chart_252x192` (252×192) | libimg wgpu 2D-Tiled | 33.79 ms | 1.54 MiB | — | 4 (126/+15) | 0.000e0 | 2.012e-06 |
| `synth_cube_lut` | `synth_rgba_f32_512x512` (512×512) | libimg CPU 1T (ref) | 19.41 ms | — | — | — | — | — |
| `synth_cube_lut` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu 2D-Tiled | 10.03 ms | 0.81 MiB | — | 16 (128/+0) | 0.000e0 | 9.537e-07 |
| `synth_icc_softproof` | `synth_p3_to_srgb_512x512` (512×512) | libimg CPU 1T (ref) | 33.21 ms | — | — | — | — | — |
| `synth_icc_softproof` | `synth_p3_to_srgb_512x512` (512×512) | libimg wgpu 2D-Tiled | 22.25 ms | 1.03 MiB | — | 16 (128/+0) | 0.000e0 | 0.000e0 |
| `synth_sharpen` | `synth_matte_300ppi_512x512` (512×512) | libimg CPU 1T (ref) | 7.65 ms | — | — | — | — | — |
| `synth_sharpen` | `synth_matte_300ppi_512x512` (512×512) | libimg wgpu 2D-Tiled | 20.44 ms | 1.10 MiB | — | 16 (128/+4) | 0.000e0 | 0.000e0 |
| `synth_mega_pointwise` | `synth_rgba_f32_512x512` (512×512) | libimg CPU 1T (mega ref) | 52.09 ms | — | — | — | — | — |
| `synth_mega_pointwise` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega 2D-Tiled | 24.53 ms | 0.96 MiB | — | 16 (128/+0) | 0.000e0 | 9.537e-07 |
| `synth_mega_pointwise` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega Workspace | 12.65 ms | 12.21 MiB | — | 1 (512/+0) | 0.000e0 | 9.537e-07 |
| `synth_mega_sharpen` | `synth_rgba_f32_512x512` (512×512) | libimg CPU 1T (mega ref) | 27.16 ms | — | — | — | — | — |
| `synth_mega_sharpen` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega 2D-Tiled | 27.33 ms | 1.44 MiB | — | 16 (128/+4) | 0.000e0 | 1.013e-06 |
| `synth_mega_sharpen` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega Workspace | 17.32 ms | 20.06 MiB | — | 1 (512/+0) | 0.000e0 | 1.013e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg Style+Geom CPU 1T | 225.43 ms | — | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom Split | 69.18 ms | 24.06 MiB | — | — | — | 4.292e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom Fused | 68.48 ms | 24.06 MiB | — | — | — | 4.292e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom WS Warm | 67.34 ms | 24.06 MiB | — | — | — | 4.292e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom -> BGRA8 P3 | 65.87 ms | 34.06 MiB | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom -> RGBA16F P3 | 69.64 ms | 36.06 MiB | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_tiled_512x512` (512×512) | libimg Style+Geom CPU 1T | 189.48 ms | — | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_tiled_512x512` (512×512) | libimg wgpu Style6 2D-Tiled | 104.82 ms | 2.62 MiB | — | 16 (128/+23) | 0.000e0 | 4.530e-06 |
| `wgpu_style_geom` | `synth_raw_style_geom_512x512` (512×512) | libimg Style+Geom CPU 1T | 202.57 ms | — | — | — | — | — |
| `wgpu_style_geom` | `synth_raw_style_geom_512x512` (512×512) | libimg wgpu RAW->Style+Geom Fused | 71.48 ms | 21.06 MiB | — | — | — | 3.219e-06 |
| `wgpu_style_geom` | `synth_raw_style_geom_512x512` (512×512) | libimg wgpu RAW->Style+Geom WS Warm | 68.03 ms | 21.06 MiB | — | — | — | 3.219e-06 |
| `mhc_sigmoid`† | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg CPU 1T (ref) | 9.21 s | — | — | — | — | — |
| `mhc_sigmoid`† | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg wgpu 2D-Tiled | 1.56 s | 52.28 MiB | 128.00 MiB | 63 (1024/+2) | — | 2.384e-07 |
| `hp_rcd_defringe_sigmoid`† | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg CPU 1T (ref) | 35.90 s | — | — | — | — | — |
| `hp_rcd_defringe_sigmoid`† | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg wgpu 2D-Tiled | 10.32 s | 72.14 MiB | 192.00 MiB | 63 (1024/+20) | — | 3.763e-06 |
| `dual_full_w2`† | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg wgpu 2D-Tiled | 39.51 s | 127.58 MiB | 128.00 MiB | 108 (744/+39) | — | — |
| `crop_rcd`† | `gfx50s_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 46.58 ms | — | — | — | — | — |
| `crop_rcd`† | `gfx50s_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 71.33 ms | 4.39 MiB | — | 20 (251/+6) | 0.000e0 | 4.321e-07 |
| `crop_amaze`† | `gfx50s_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 72.10 ms | — | — | — | — | — |
| `crop_amaze`† | `gfx50s_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 88.44 ms | 5.72 MiB | — | 20 (251/+10) | 0.000e0 | 7.078e-08 |
| `crop_dual_full_w2`† | `gfx50s_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 542.64 ms | — | — | — | — | — |
| `crop_dual_full_w2`† | `gfx50s_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 841.32 ms | 9.12 MiB | — | 12 (256/+21) | 4.470e-08 | 1.192e-07 |
| `crop_xtrans_full_w2`† | `fuji_xt2_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 516.85 ms | — | — | — | — | — |
| `crop_xtrans_full_w2`† | `fuji_xt2_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 847.45 ms | 4.74 MiB | — | 20 (252/+16) | 0.000e0 | 8.941e-08 |

**Burst HDR & Denoise RAW Merge (incl. Sub-Pixel CPU/GPU)** (`run-m25-sota-5f9b0eb8d03d`, pure-image `forbid_unsafe`, `n = 5`):

| Workload | Input (dims) | Engine | Frames | Median | MP/s | PSNR (dB) | RMSE | HL RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `burst_1f_ref` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 1 | 2.99 ms | 262.96 | 43.18 | 0.00693 | 2.5359 |
| `burst_3f_hdr` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 3 | 77.47 ms | 10.15 | 44.85 | 0.00572 | 0.0555 |
| `burst_5f_align_ghost` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 5 | 147.73 ms | 5.32 | 49.61 | 0.00331 | 0.4503 |
| `burst_8f_denoise` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 8 | 256.89 ms | 3.06 | 52.22 | 0.00245 | 2.5359 |
| `burst_3f_hdr` | `synth_burst_xtrans_1020x768` (1020×768) | libimg Burst HDR | 3 | 86.05 ms | 9.10 | 44.80 | 0.00576 | 0.0554 |
| `burst_3f_hdr` | `synth_burst_bayer_2048x1536` (2048×1536) | libimg Burst HDR | 3 | 320.79 ms | 9.81 | 44.88 | 0.00570 | 0.0555 |
| `burst_3f_subpixel_hdr` | `synth_burst_bayer_192x128` (192×128) | libimg Burst HDR Sub-Pixel (CPU) | 3 | 13.36 ms | 1.84 | 66.04 | 0.00050 | 0.3309 |
| `burst_3f_subpixel_hdr` | `synth_burst_bayer_192x128` (192×128) | libimg Burst HDR Sub-Pixel (wgpu) | 3 | 19.98 ms | 1.23 | 66.04 | 0.00050 | 0.3309 |

**WASM Brotli-9 Bundle Sizes** (`run-m25-sota-5f9b0eb8d03d`, pre-`wasm-bindgen` `libimg_wasm.wasm`, `brotli 1.2.0` q9, built with `--remap-path-prefix=<repo>=/libimg` for path-independent parity; all **`12/12`** cells (incl. `release/full_raw_hdr`) are `byte_eq = True`, `raw/code/data = +0 B`, `bg_br9 = +0 B`, `dts_eq = True` vs. `e0a7191c46e4`, and all **`8/8`** `minimal`/`web_default` builds are `raw`/`br9 = +0 B` vs. M24 `dfc7b018f420`; `full_raw_hdr` `wasm-release` drops to **`895,126 B`** (`< 900,000 B`, post-`wasm-bindgen` `_bg` `878,427 B`, `−80,979 B` / `−8.3%` vs. M24) on `rustc 1.101.0` and **`911,954 B`** (`_bg` `896,159 B`, `−83,805 B` / `−8.4%` vs. M24) on `rustc 1.93.0`):

| Artifact | Toolchain | Raw (B) | Brotli-9 (B) | Δ vs M24 br9 | Cap (B) | % of Cap |
|---|---|---:|---:|---:|---:|---:|
| `minimal_release` | `rustc 1.93.0` | 856,341 | 226,489 | +0 B | — | — |
| `minimal_release` | `rustc 1.101.0` | 772,304 | 215,507 | +0 B | — | — |
| `web_default_release` | `rustc 1.93.0` | 1,276,710 | 343,532 | +0 B | — | — |
| `web_default_release` | `rustc 1.101.0` | 1,146,124 | 325,780 | +0 B | — | — |
| `full_raw_hdr_wasm_release` | `rustc 1.93.0` | 2,781,422 | 911,954 | -83,805 B (-8.4%) | 1,572,864 | 58.0% |
| `full_raw_hdr_wasm_release` | `rustc 1.101.0` | 2,637,764 | 895,126 | -80,979 B (-8.3%) | 1,572,864 | 56.9% |
| `minimal_wasm_release` | `rustc 1.93.0` | 550,633 | 176,784 | +0 B | 256,000 | 69.1% |
| `minimal_wasm_release` | `rustc 1.101.0` | 529,049 | 173,007 | +0 B | 256,000 | 67.6% |
| `web_default_wasm_release` | `rustc 1.93.0` | 804,831 | 258,514 | +0 B | 614,400 | 42.1% |
| `web_default_wasm_release` | `rustc 1.101.0` | 771,028 | 252,683 | +0 B | 614,400 | 41.1% |

**Chrome `159.0.8154.112` V8 `wasm32::simd128` (`21/21` Kernels Verified)** (`run-m25-sota-5f9b0eb8d03d`, `n = 9`, `--no-liftoff`, `+simd128` `active_isa = WasmSimd128` vs. separate `-simd128` scalar build and same-module `+simd128` scalar `vs_ss` recorded in `sota_results.notes`):

| Kernel | Cases | `1.93` simd / scalar | `1.93` ratio (`vs_ss`) | `1.101` simd / scalar | `1.101` ratio (`vs_ss`) | maxΔ |
|---|---:|---:|---:|---:|---:|---:|
| `bayer_amaze_hv_row_f32` | 52 | 7.78 / 24.36 ms | 3.13× (3.22×) | 7.92 / 26.71 ms | 3.37× (3.55×) | 0.000e0 |
| `bayer_amaze_var_row_f32` | 26 | 5.34 / 28.02 ms | 5.25× (1.20×) | 5.72 / 29.52 ms | 5.16× (1.13×) | 0.000e0 |
| `bayer_rcd_green_row_f32` | 26 | 24.45 / 36.81 ms | 1.51× (1.54×) | 25.55 / 37.18 ms | 1.45× (1.47×) | 0.000e0 |
| `bayer_rcd_vh_dir_row_f32` | 26 | 11.48 / 25.00 ms | 2.18× (3.02×) | 8.83 / 23.02 ms | 2.61× (1.37×) | 0.000e0 |
| `crx_clamp_i32_to_u16` | 156 | 1.62 / 12.01 ms | 7.39× (3.63×) | 1.89 / 13.59 ms | 7.21× (3.40×) | 0.000e0 |
| `crx_dequant_qp_row_i32` | 156 | 5.05 / 14.20 ms | 2.81× (2.69×) | 4.97 / 13.91 ms | 2.80× (2.57×) | 0.000e0 |
| `crx_dequant_row_i32` | 208 | 2.46 / 9.87 ms | 4.00× (4.60×) | 2.40 / 10.21 ms | 4.26× (8.03×) | 0.000e0 |
| `crx_inv53_h_i32` | 156 | 3.42 / 47.67 ms | 14.0× (14.05×) | 3.63 / 46.56 ms | 12.8× (9.85×) | 0.000e0 |
| `crx_inv53_v_even_i32` | 26 | 4.51 / 28.45 ms | 6.31× (1.90×) | 4.00 / 25.28 ms | 6.31× (2.01×) | 0.000e0 |
| `crx_inv53_v_odd_i32` | 26 | 3.77 / 25.89 ms | 6.88× (1.43×) | 3.86 / 24.41 ms | 6.32× (1.19×) | 0.000e0 |
| `rw2_unpack_lsb14_9_u16` | 128 | 1.26 / 3.02 ms | 2.39× (2.37×) | 1.25 / 3.02 ms | 2.40× (2.50×) | 0.000e0 |
| `av1_quantize_block` | 398 | 8.21 / 11.26 ms | 1.37× (1.53×) | 6.32 / 10.20 ms | 1.61× (1.62×) | 0.000e0 |
| `av1_sad_u16` | 28 | 2.20 / 13.74 ms | 6.25× (3.32×) | 1.73 / 12.54 ms | 7.27× (3.66×) | 0.000e0 |
| `av1_satd_u16` | 21 | 1.24 / 6.93 ms | 5.62× (5.66×) | 1.27 / 7.14 ms | 5.60× (5.68×) | 0.000e0 |
| `av1_sse_i32` | 26 | 3.85 / 13.04 ms | 3.39× (1.31×) | 3.38 / 12.30 ms | 3.64× (1.35×) | 0.000e0 |
| `av1_rgb8_to_yuv444_row` | 182 | 9.14 / 45.28 ms | 4.95× (4.93×) | 6.26 / 52.77 ms | 8.43× (8.35×) | 0.000e0 |
| `av1_rgb8_to_yuv420_pair` | 79 | 8.26 / 50.59 ms | 6.12× (6.19×) | 5.23 / 48.48 ms | 9.27× (9.26×) | 0.000e0 |
| `rgba_blend_over_u8` | 126 | 15.44 / 21.50 ms | 1.39× (1.40×) | 12.24 / 21.91 ms | 1.79× (1.82×) | 0.000e0 |
| `rgba_diff_bounds_u8` | 151 | 4.07 / 10.07 ms | 2.48× (2.43×) | 4.38 / 9.82 ms | 2.24× (2.31×) | 0.000e0 |
| `rgba_to_rgb_copy` | 93 | 5.45 / 10.46 ms | 1.92× (1.92×) | 5.39 / 10.79 ms | 2.00× (1.95×) | 0.000e0 |
| `gif_composite_indexed_row` | 120 | 3.27 / 8.42 ms | 2.58× (2.55×) | 3.29 / 8.63 ms | 2.62× (2.39×) | 0.000e0 |

Summary: **`4,420`** total parity cases (`42/42` `bit_exact`, `maxΔ = 0.000e0`); vs. `-simd128` scalar **`42W/0T/0L`** (**`3.76×`** geomean, peak **`13.96×`**); vs. same-module `+simd128` scalar **`42W/0T/0L`** (**`2.76×`** geomean, min **`1.13×`**).

**Apple Silicon M2 Max Analytical Simulation (`is_simulated = true`, NOT hardware-measured)** (`libimg-bench simulate --target m2-max-38c`, `4096×2160` / `8,847,360 px`, `8P+4E`, `128 B` cacheline, `128 KiB` L1D, `16 MiB` L2, `Apple8` 38-core GPU, `32`-wide SIMD-group, `400 GB/s` peak unified memory; modeled ceilings: CPU 8P `944.6 GFLOP/s` @ `260.0 GB/s` [ridge `3.63 FLOP/B`], GPU `13599.7 GFLOP/s` @ `340.0 GB/s` [ridge `40.00 FLOP/B`], P/E `3.05×`; derived `TuningProfile`: `tile=128`, `l1_block=4096`, `threads=8`, `wg=16×16`, `crossover=131,072 px`, `zero_copy=true`):

| Kernel | AI (F/B) | CPU 1P (ms) | CPU 8P (ms) | GPU ZC (ms) | GPU Staged (ms) | ZC / Staged | ZC / CPU 8P | Xover ZC (px) | Xover Staged (px) | Occ 16×16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gain_bias_rgba_f32` | 0.25 | 2.831 | 1.089 | 0.893 | 2.593 | 2.90× | 1.22× | 2,071,875 | never | 100.0% |
| `affine_4x4_rgba_f32` | 1.00 | 2.831 | 1.089 | 0.893 | 2.593 | 2.90× | 1.22× | 2,071,875 | never | 100.0% |
| `opchain_fused_srgb_tonemap` | 4.38 | 10.490 | 1.311 | 0.893 | 1.344 | 1.51× | 1.47× | 1,109,325 | 13,517,097 | 100.0% |
| `exr_f16_to_f32_rgba` | 0.33 | 2.123 | 0.817 | 0.685 | 1.969 | 2.88× | 1.19× | 2,762,500 | never | 100.0% |
| `convolve_sep_r12_rgba_f32` | 4.62 | 22.178 | 2.772 | 1.725 | 3.426 | 1.99× | 1.61× | 479,572 | never | 33.3% |
| `resample_lanczos3_rgba_f32` | 1.50 | 7.193 | 2.178 | 1.725 | 3.426 | 1.99× | 1.26× | 1,035,938 | never | 66.7% |
| `smartraw_mhc_hl_tonemap` | 3.10 | 19.481 | 2.858 | 2.246 | 3.322 | 1.48× | 1.27× | 789,286 | never | 83.3% |

These analytical roofline estimates are **never** written to `data/benchmarks.sqlite` and **never** consulted by `TargetCapabilities::detect()`; `SimulationTarget::ALL` includes **22** offline M1–M6 presets (21 shipped Base/Pro/Max/Ultra tiers including `m2-max-30c`, `m2-max-38c`, `m5-ultra`, and `m6`, plus 1 speculative `m6-max-placeholder`; `M5`/`M6` and placeholder carry `microarch_estimated = true`; inspect with `libimg-bench simulate --list-targets`). On `convolve_sep_r12_rgba_f32`, the model shows `8P+0E` at `2.784 ms` (`7.97×`), whereas `12T` (`8P+4E`) drops to `5.654 ms` (`3.92×`) under a static equal-strip barrier (E-core straggler) vs. `2.400 ms` (`9.24×`) under ideal dynamic work stealing; in the `convolve_h` `r = 20` workgroup sweep, `32×8` (`9,380 B` shared) lifts modeled SRAM-limited occupancy from `33.3%` (`16×16`, `14,500 B`) to `50.0%` within the `16 KiB` budget. Run [`scripts/bench_apple_silicon.sh`](scripts/bench_apple_silicon.sh) locally on a MacBook (zero `sshd`, optional `sips`/ImageIO and `dcraw_emu` probes) to collect real Apple Silicon measurements into an isolated directory.

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Packaging Notes (crates.io)

17 of the 18 workspace crates are publishable (`libimg-test`, `fuzz`, and `plugins/*` set `publish = false`). Run `cargo package` / `cargo publish` from a Git checkout using the `files` ref format (e.g. `git clone --ref-format=files` or CI; Cargo's `gix` rejects `reftable` checkouts with `ref: refs/heads/.invalid`) on Linux/macOS—or Windows with `core.symlinks=true`—so each crate's `LICENSE-MIT` and `LICENSE-APACHE` symlinks dereference into regular files inside the `.crate` tarball:

```bash
cargo package --locked --workspace --exclude libimg-test
```

The 12 crates whose integration `tests/` depend on `libimg-test` or repo-root files set `exclude = ["tests/"]` (run the full test suite from a workspace checkout). When bumping the release version, update both [`Cargo.toml`](Cargo.toml) and the direct `libimg` dependency version in [`crates/libimg-wasm/Cargo.toml`](crates/libimg-wasm/Cargo.toml).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
