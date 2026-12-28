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

**Air-gapped runtime (M13–M20):** All 19 built-in codec families (18 always-declared plus native clean-room lossless Modular JPEG XL under `feature = "jxl"`)—along with RFC 1950/1951 DEFLATE/zlib (`libimg_io::deflate`), ICC v2/v4 + H.273 CICP color management (`libimg_ops::icc`), IEEE-754 binary16 conversion (`libimg_store`), and AV1/AVIF encode & decode—are implemented clean-room in-house with **zero** third-party runtime codec, compression, color-management, or pixel/numeric crates (under the optional `wgpu` feature only, `naga` pulls `half` transitively for WGSL `f16`). External codec crates remain strictly in `[dev-dependencies]`, `libimg-test`, and `libimg-bench` as black-box differential oracles and benchmark comparators; [`scripts/check-cleanroom`](scripts/check-cleanroom) (`--self-test` and `--check-cargo-tree`, wired into [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforces a 78-crate blocklist across runtime `Cargo.toml` manifests, `crates/*/src/`, and 15 resolved `cargo tree --locked -e normal` profiles.

**Pure-image architecture, color science, SmartRAW / GPU & Apple Silicon (M17–M20):** Shared `libimg_io::{isobmff, container}` bricks and `CodecDescriptor` / `FORMAT_DESCRIPTORS` + `RowSink` / `TileSink` registry; DNG 1.3–1.6 `OpcodeList1/2/3` (13 opcodes), dual-illuminant `DngCameraProfile` (incl. `HsvLut` & `ProfileToneCurve`) / `LensCorrectionProfile`, SmartRAW ISP (hot-pixel suppression, `Rcd` / `Amaze` / `DualRcdAmaze` Bayer & `XTransDirectional` / `XTransMarkesteijn` 6×6 X-Trans demosaicing, `HighlightRecoveryMode` incl. `Guided`, manual + `auto_lateral_ca` defringe, edge-preserving CFA/luma/chroma denoise, `SmartRawPreset` presets), pure-image multi-frame **Burst HDR & denoise RAW merge** (`merge_raw_burst`, `merge_raw_burst_f32` for Bayer & X-Trans with EV normalization, CFA-phase-preserving alignment, and ghost rejection), `ToneMap` (`Reinhard`, `Aces`, `AgX`, `Filmic`), and `ToneMapRolloffCurve` (`AgXSoft`, `AgXPunchy`, `FilmicShoulder`, `FlatLog`, `Sigmoid`); budget-checked `TilePyramid` IR; dynamic `TargetCapabilities` + `TuningProfile` + `GpuBufferPlan` / `GpuComputeTier` / `GpuTileSizing` / `CpuWorkloadKind` (zero hardcoded runtime chip tables) plus 22 explicit offline M1–M6 `SimulationTarget` presets, `libimg-bench simulate`, and unified `libimg-bench sota`; GPU-resident `GpuImageHandle` / `GpuGraph` (`develop_raw_wgpu`, plus halo-overlapped 2D-tiled `develop_raw_wgpu_tiled` / `develop_raw_wgpu_tiled_stream` for 50+ MP RAWs under strict VRAM caps, `GpuTuning`) with **24 WGSL compute shaders** (3 eager core + 21 lazy `OnceLock` specialized, plus 2 barrier-free direct convolve variants on `Software` adapters; Metal MSL 2.3/3.0 validated, `var<workgroup> <= 16,384 B`, and `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging); and runtime-detected `aarch64` `fp16` / `dotprod` + 4-wide / 128 B-cacheline NEON tiers.

**14-vendor-format camera RAW & DNG 1.4–1.6 (M18–M20):** Deep clean-room coverage across **DNG 1.4–1.6** (`SampleFormat = 3` `16`/`24`/`32`-bit IEEE float + shared SIMD TIFF `Predictor` `2`/`3`, 1-ch/3-ch `LinearRaw` `34892`, 6×6 X-Trans CFA + `[1, 1]`/`[6, 6]` `BlackLevelRepeatDim`, `MaskedAreas` / `DefaultCrop` / `AsShotWhiteXY` / `ProfileToneCurve`, parallel `decode_dng_any*`, `encode_dng_payload`) and **14 vendor RAW formats** (each with lossless `*_to_dng` export): **Canon CR2** (14-bit multi-slice), **Canon CR3** (SIMD-accelerated CRX v1/v2 lossless and lossy C-RAW with 3-level LeGall 5/3 IDWT & v2 adaptive QP map, DualPixel `decode_cr3_frame_source`, seekable tile ROI), **Nikon NEF** (12/14-bit lossless & lossy types 1/2, parallel DPCM, seekable ROI), **Sony ARW** (`SR2SubIFD` metadata, `SonyToneCurve`, SIMD ARW2, tiled 4-component Bayer-quad LJPEG-92, seekable ROI), **Olympus / OM System ORF** (12-bit MSB & compressed 12/14-bit ORF), **Panasonic RW2** (`RawFormat` `1`/`4`/`5`/`6`/`7`/`8` incl. SIMD V5/V7 unpack and 2D-tiled V8), **Fujifilm RAF** (lossless `RAFCompression = 2` 6×6 X-Trans & 2×2 Bayer plus lossy `RAFCompression = 3` X-Trans, fast tiled `XTransMarkesteijn` with bit-exact `1T == 8T`), **Pentax / Ricoh PEF** (12-bit packed, 12/14-bit lossless), **Samsung SRW** (14-bit unpacked LE, 12-bit packed BE/LE, 12-bit lossless `32772`), **Leica RWL** (12-bit V4), **Hasselblad 3FR** (16-bit lossless `Ss = 8`), **Leaf MOS** (16-bit lossless `Compression = 99`), **Epson ERF** (12-bit 10-in-16 packed), and **Minolta MRW** (12-bit unpacked/packed BE) — benchmarked across all **37** locked `CC0-1.0` `raw.pixls.us` fixtures against black-box `LibRaw 0.22.1` and `darktable/RawSpeed 5.4.1` (`81/81` `x86_64` & `aarch64`, `51/81` `wasm32` `simd128` `libimg-simd` kernels).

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
| JPEG | `jpeg`, `jpeg_encode` *(implies `jpeg`)* | `jpg`, `jpeg` | Yes | Yes *(baseline 8-bit `SOF0`, `jpeg_encode`)* | Bounded buffer |
| PNM / PAM | `pnm` | `pnm`, `pam`, `ppm`, `pgm`, `pbm` | Yes (P1–P7) | Yes (P5/P6/P7) | Yes |
| QOI | `qoi` | `qoi` | Yes | Yes | Yes |
| TIFF / BigTIFF | `tiff` | `tiff`, `tif` | Yes *(incl. multi-page)* | Yes *(`TiffCompression`: `Uncompressed`, `Lzw`, `Deflate`, `PackBits`; multi-page)* | Yes (seekable non-DNG strip) |
| WebP | `webp` | `webp` | Yes | Yes | Bounded buffer |
| OpenEXR | `exr` | `exr` | Yes | Yes *(`ExrCompression`: `Uncompressed`, `Rle`, `Zips`, `Zip`, `Piz`)* | Bounded buffer |
| GIF | `gif` | `gif` | Yes | Yes | Bounded buffer |
| DNG | `dng` | `dng` | Yes | Yes | Bounded buffer |
| BMP | `bmp` | `bmp`, `dib` | Yes | Yes | Bounded buffer |
| TGA | `tga` | `tga`, `targa` | Yes | Yes | Bounded buffer |
| Radiance HDR | `hdr` | `hdr`, `rgbe`, `pic` | Yes | Yes | Bounded buffer |
| ICO | `ico` *(implies `bmp`, `png`)* | `ico` | Yes | Yes | Bounded buffer |
| AVIF | `avif` | `avif` | Yes *(AV1, `avis`, `unci`)* | Yes *(incl. `avis`)* | Bounded buffer |
| farbfeld | `farbfeld` | `ff` | Yes (RGBA16) | Yes (RGBA16) | Yes |
| DDS | `dds` | `dds` | Yes (DX9/DX10, BC1–BC5, BC7) | Yes (RGBA8/16F/32F) | Bounded buffer |
| PSD / PSB | `psd` | `psd`, `psb` | Yes (flattened composite) | No | Bounded buffer |
| JPEG XL (Modular) | `jxl` | `jxl` | Yes *(lossless Modular; VarDCT/XYB/`want_icc` fail closed to `libimg-plugin-jxl`)* | Yes *(lossless Modular)* | Bounded buffer |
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
- **Agent CLI & MCP Server ([`crates/libimg-agent`](crates/libimg-agent/Cargo.toml)):** `libimg` binary providing `probe`, `ops` (with `--json-schema` Draft 2020-12 schemas), `plan` (zero-pixel `libimg.dag@v1` dry-run), `run`, `convert`, `preview`, `diff`, and `mcp` (JSON-RPC 2.0 stdio server).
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

### Unified SOTA Comparative Snapshot (M20)

Recorded in `data/benchmarks.sqlite` at clean code commit `0a6db01a3847` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, shared host): **18** unfiltered declarative `libimg-bench run` suites (`--seed 20261228`, `taskset -c 16-31`, `279` new trials, `274` `valid_for_ranking`) plus the unified `libimg-bench sota` run `run-m20-sota-0a6db01a3847` (`487` `sota_results` rows across 8 categories, `taskset -c 0-7` for CPU/C/CLI, Lavapipe `llvmpipe` for `wgpu_tiled`, `taskset -c 32-47` for WASM/V8) — `19` new runs appended with zero modified or deleted historical rows (**`201` total runs**, **`2,945` trials**, **`2,604` leaderboard rows**, **`281` safety rows**, **`487` SOTA rows**). Explore every input, filter, SHA-256, and inline SVG chart on the [live `/bench` dashboard](https://libimg.github.io/libimg/bench/) (`#/overview`, `#/leaderboard`, `#/color`, `#/wasm`, `#/cut`, `#/compare`, `#/safety`).

- **Hypothesis gates (`H1–H11`, `--baseline image-rs-0.25`):** isolated M20 **`11/11` `PASS`** (`H1` `n = 37`, `H6` `n = 4`, `H9` `n = 10`); cumulative **`11/11` `PASS`** (`H1` `n = 397`, `H6` `n = 38`, `H9` `n = 36`). `sota_results` is stored in its own `STRICT` table (FK-linked to `runs` and `machines`, with additive `TargetCapabilities`/`UnifiedMemory` columns on `machines` and color-science quality columns on `results`) so external black-box baselines never alter `H1–H11`.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks **87** assets: `ci_fast` (24) and `adversarial` (10) are 100% offline/synthetic; `full` (53) holds 2 synthetic S3/S4 PNGs plus **51** SHA-256-pinned public URL assets, including **37** `CC0-1.0` `raw.pixls.us` camera RAW/DNG fixtures across 14 vendor RAW format families + DNG.
- **Methodology & win/loss rule:** Speedup is `opponent median_ns / libimg median_ns` (matching `/bench`: `> 1.02×` win, `±2%` tie, `< 0.98×` loss). In-process rows (`libimg`, `image-rs 0.25.10`, Host C/C++ libs, `LibRaw 0.22.1`) decode from preloaded memory. `djxl`/`cjxl 0.11.2`, `RawTherapee 5.12`, `darktable 5.4.1` (color science), `magick-system`, and `ffmpeg-system` are black-box CLI subprocesses (including startup and file I/O); `darktable/RawSpeed 5.4.1` RAW unpack reports the `-d perf` `[dt_dev_load_raw]` stage only. All numbers below are generated verbatim from `data/benchmarks.sqlite` with zero cherry-picking.

**Real-Corpus Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261228T194859Z`, median ± MAD ms, `n = 15`, `\*` = excluded from ranking due to `valid_for_ranking = false`):

| Asset (dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (64×64) | 0.075 ± 0.003 | 0.068 ± 0.001 | 0.096 ± 0.002 | 0.095 ± 0.001 | 15.06 ± 0.66 | 85.09 ± 4.11 |
| `real_s0_wesaturate_photo_png` (500×500) | 1.77 ± 0.03 | 1.57 ± 0.03 | 1.86 ± 0.02 | 1.96 ± 0.02 | 24.91 ± 2.15 | 100.07 ± 4.44 |
| `real_s0_wesaturate_alpha_png` (500×500) | 2.70 ± 0.03 | 2.25 ± 0.03 | 3.12 ± 0.08 | 3.19 ± 0.06 | 27.31 ± 0.52 | 106.22 ± 7.46 |
| `real_s1_flower_png` (2268×1512) | 32.16 ± 1.09 | 28.64 ± 1.37 | 35.24 ± 0.84 | 34.36 ± 0.24 | 123.71 ± 1.84 | 213.64 ± 5.63 |
| `real_s1_red_brick_16bit_png` (1024×1024) | 19.97 ± 0.73 | 16.28 ± 0.09 | 28.93 ± 1.04 | 29.24 ± 1.07 | 76.95 ± 2.70 | 174.39 ± 2.11 |
| `real_s1_red_brick_jpg` (1024×1024) | 6.61 ± 0.09 | 5.29 ± 0.03 | 11.09 ± 0.21 | 11.09 ± 0.27 | 39.89 ± 0.27 | 115.59 ± 3.82 |
| `real_s1_flower_q85_420_jpg` (2268×1512) | 9.85 ± 0.06 | 7.26 ± 0.12 | 15.72 ± 1.19 | 13.84 ± 0.25 | 69.60 ± 0.92 | 138.65 ± 12.67 |
| `real_s1_goldengate_exr` (1262×860) | 24.65 ± 1.72 | 16.96 ± 0.09 | 21.19 ± 1.25 | 21.90 ± 1.37 | 94.70 ± 4.08\* | 168.59 ± 4.92 |
| `real_s1_red_brick_exr` (1024×1024) | 18.88 ± 0.39 | 15.42 ± 0.27 | 20.24 ± 0.56 | 20.47 ± 1.02 | 85.90 ± 2.30 | 172.12 ± 3.65 |
| `real_s0_libwebp_lossy_webp` (128×128) | 0.307 ± 0.012 | 0.253 ± 0.015 | 0.542 ± 0.013 | 0.561 ± 0.022 | 16.01 ± 0.74 | 92.50 ± 5.25 |
| `real_s1_libwebp_lossless_webp` (2048×396) | 13.46 ± 0.12 | 11.50 ± 0.56 | 19.61 ± 0.59 | 21.19 ± 0.57 | 49.16 ± 1.12 | 173.95 ± 7.65 |
| `real_s0_paris_avif` (403×302) | 3.69 ± 0.09 | 1.74 ± 0.08 | — | 3.78 ± 0.14 | 31.34 ± 0.58 | 98.30 ± 4.20 |
| `real_s1_sigma_fp_dng` (1936×1090) | 10.00 ± 0.08 | 6.11 ± 0.12 | — | 141.93 ± 6.02 | 404.50 ± 17.85\* | 120.30 ± 2.39\* |
| `real_s1_canon_5d3_dng` (1920×818) | 13.82 ± 0.28 | 11.02 ± 0.08 | — | 107.36 ± 4.13 | 328.39 ± 5.69\* | 130.90 ± 4.80\* |

Across the 11 paired `image-rs-0.25` real-corpus decode assets, `libimg-native-simd` achieves **`1.566×`** geomean (`1.19–2.17×`, `11/11` faster) and `libimg-safe` achieves **`1.284×`** geomean (`0.86–1.77×`, `10/11` faster).

**Classic Codecs — In-Process 1T vs. Host C/C++ & `image-rs 0.25.10`** (`run-m20-sota-0a6db01a3847`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, median ms):

| Input (fmt, dims) | `libimg` Safe | `libimg` SIMD | `image-rs` | SIMD / `img-rs` | Host C lib | Host C (ms) | SIMD / Host C |
|---|---:|---:|---:|---:|---|---:|---:|
| `real_s0_dji_16bit_png` (png, 64×64) | 0.072 | 0.064 | 0.093 | 1.45× | libpng 1.6.59 | 0.265 | 4.14× |
| `real_s0_wesaturate_photo_png` (png, 500×500) | 1.83 | 1.47 | 1.86 | 1.26× | libpng 1.6.59 | 3.76 | 2.55× |
| `real_s0_wesaturate_alpha_png` (png, 500×500) | 2.80 | 2.38 | 3.20 | 1.34× | libpng 1.6.59 | 5.81 | 2.44× |
| `real_s1_flower_png` (png, 2268×1512) | 31.43 | 26.67 | 35.98 | 1.35× | libpng 1.6.59 | 60.11 | 2.25× |
| `real_s1_red_brick_16bit_png` (png, 1024×1024) | 19.53 | 16.72 | 24.84 | 1.49× | libpng 1.6.59 | 40.29 | 2.41× |
| `real_s1_red_brick_jpg` (jpeg, 1024×1024) | 6.81 | 5.93 | 13.46 | 2.27× | libjpeg-turbo 3.1.3 | 8.71 | 1.47× |
| `real_s1_flower_q85_420_jpg` (jpeg, 2268×1512) | 10.58 | 7.95 | 13.86 | 1.74× | libjpeg-turbo 3.1.3 | 11.05 | 1.39× |
| `real_s1_goldengate_exr` (exr, 1262×860) | 26.87 | 19.86 | 18.80 | 0.95× | OpenEXR 3.4.16 | 28.33 | 1.43× |
| `real_s1_red_brick_exr` (exr, 1024×1024) | 18.67 | 15.48 | 16.58 | 1.07× | OpenEXR 3.4.16 | 21.72 | 1.40× |
| `real_s0_libwebp_lossy_webp` (webp, 128×128) | 0.287 | 0.248 | 0.528 | 2.12× | libwebp 1.6.0 | 0.312 | 1.26× |
| `real_s1_libwebp_lossless_webp` (webp, 2048×396) | 13.65 | 11.30 | 19.76 | 1.75× | libwebp 1.6.0 | 18.44 | 1.63× |
| `real_s0_paris_avif` (avif, 403×302) | 3.55 | 1.74 | — | — | libavif 1.4.2 (dav1d) | 2.54 | 1.46× |
| `real_s1_sigma_fp_dng` (dng, 1936×1090) | 12.57 | 8.28 | — | — | — | — | — |
| `real_s1_canon_5d3_dng` (dng, 1920×818) | 14.15 | 12.12 | — | — | — | — | — |
| `syn_s1_apsc_dng` (dng, 256×256) | 0.299 | 0.193 | — | — | — | — | — |
| `syn_s1_gradient_tiff` (tiff, 256×256) | 0.008 | 0.008 | 0.021 | 2.58× | libtiff 4.7.2 | 0.064 | 7.70× |
| `syn_s0_anim_gif` (gif, 128×128) | 0.014 | 0.014 | 0.061 | 4.37× | giflib 6.1.3 | 0.153 | 10.8× |
| `syn_s1_gradient_bmp` (bmp, 256×256) | 0.059 | 0.060 | 0.254 | 4.25× | — | — | — |
| `syn_s1_uialpha_tga` (tga, 256×256) | 0.044 | 0.046 | 0.098 | 2.14× | — | — | — |
| `syn_s0_gradient_ppm` (pnm, 256×256) | 0.005 | 0.006 | 0.008 | 1.40× | — | — | — |
| `syn_s1_radiance_hdr` (hdr, 256×256) | 0.218 | 0.214 | 0.237 | 1.11× | — | — | — |
| `syn_s0_uialpha_ico` (ico, 128×128) | 0.020 | 0.018 | 0.022 | 1.17× | — | — | — |
| `syn_s1_uialpha_qoi` (qoi, 512×512) | 4.17 | 4.21 | 0.829 | 0.20× | — | — | — |
| `real_s0_wesaturate_photo_qoi` (qoi, 500×500) | 4.50 | 4.26 | 1.53 | 0.36× | — | — | — |

Summary: vs. Host C/C++ (14 paired), `libimg` SIMD is **`14W/0T/0L`** (**`2.33×`** geomean, `1.26–10.85×`; Safe `1.92×` geomean). Vs. `image-rs 0.25.10` (20 paired, including QOI/PPM/BMP/TGA/HDR/ICO), `libimg` SIMD is **`17W/0T/3L`** (**`1.41×`** geomean, `0.20–4.37×`). Note: `libimg` SIMD is `bit_exact` vs. Safe on 21/24 inputs and `within_tol` (`max_abs_err <= 2.38e-7`) on the 3 `f32` DNGs.

**Native Lossless Modular JPEG XL vs. `djxl`/`cjxl 0.11.2` CLI** (`run-m20-sota-0a6db01a3847`, `forbid_unsafe`, `n = 7`; `djxl`/`cjxl` include CLI startup & file I/O):

| Workload | Case | `libimg` JXL | Oracle CLI | Ratio | Parity |
|---|---|---:|---:|---:|---|
| `jxl_encode_lossless` | `synth_rgb8_600x300` | 6.86 ms | 62.61 ms (cjxl-0.11.2) | 9.13× | `bit_exact` |
| `jxl_decode_lossless` | `synth_rgb8_600x300_libimg` | 13.70 ms | 20.51 ms (djxl-0.11.2) | 1.50× | `bit_exact` |
| `jxl_decode_lossless` | `synth_rgb8_600x300_cjxl_e5` | 45.69 ms | 57.22 ms (djxl-0.11.2) | 1.25× | `bit_exact` |
| `jxl_encode_lossless` | `real_dji_16bit` | 227.4 µs | 12.37 ms (cjxl-0.11.2) | 54.4× | `bit_exact` |
| `jxl_decode_lossless` | `real_dji_16bit_libimg` | 355.4 µs | 12.94 ms (djxl-0.11.2) | 36.4× | `bit_exact` |
| `jxl_decode_lossless` | `real_dji_16bit_cjxl_e5` | 1.18 ms | 14.36 ms (djxl-0.11.2) | 12.2× | `bit_exact` |
| `jxl_encode_lossless` | `real_keong_500` | 9.74 ms | 79.17 ms (cjxl-0.11.2) | 8.12× | `bit_exact` |
| `jxl_decode_lossless` | `real_keong_500_libimg` | 20.00 ms | 30.28 ms (djxl-0.11.2) | 1.51× | `bit_exact` |
| `jxl_decode_lossless` | `real_keong_500_cjxl_e5` | 84.57 ms | 75.65 ms (djxl-0.11.2) | 0.89× | `bit_exact` |
| `jxl_encode_lossless` | `real_alpha_500` | 10.59 ms | 94.17 ms (cjxl-0.11.2) | 8.89× | `bit_exact` |
| `jxl_decode_lossless` | `real_alpha_500_libimg` | 24.05 ms | 29.80 ms (djxl-0.11.2) | 1.24× | `bit_exact` |
| `jxl_decode_lossless` | `real_alpha_500_cjxl_e5` | 94.81 ms | 97.90 ms (djxl-0.11.2) | 1.03× | `bit_exact` |
| `jxl_conformance` | `real_s1_bicycles_jxl` | — | — | — | `unsupported` (fail-closed UnsupportedFeature (XYB; handled via libimg-plugin-jxl)) |
| `jxl_conformance` | `real_s1_patches_jxl` | — | — | — | `unsupported` (fail-closed UnsupportedFeature (VarDCT/want_icc; handled via libimg-plugin-jxl)) |

**14-Vendor 37-RAW Unpack Matrix vs. `LibRaw 0.22.1` & `darktable/RawSpeed 5.4.1`** (`run-m20-sota-0a6db01a3847`, median ms; `libimg` & `LibRaw` in-process `n = 5`, `darktable` `-d perf` `[dt_dev_load_raw]` `n = 3`):

| Fixture (fmt, dims) | Safe 1T | SIMD 1T | SIMD 8T | LibRaw 1T | LibRaw 8T | vs LR 1T | DT/RS 1T | DT/RS 8T | vs DT 1T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_s1_sigma_fp_dng` (dng, 1936×1090) | 1.45 | 1.41 | 1.80 | 23.04 | 24.18 | 16.3× | 11.00 | 13.00 | 7.79× |
| `real_s1_canon_5d3_dng` (dng, 1920×818) | 7.45 | 7.52 | 7.81 | 36.55 | 34.52 | 4.86× | — | — | — |
| `real_s2_sony_a7s_arw` (arw, 2816×1872) | 18.86 | 3.97 | 3.08 | 29.77 | 30.27 | 7.51× | 44.00 | 27.00 | 11.1× |
| `real_s2_sony_a7m4_arw` (arw, 5120×3584) | 126.20 | 142.29 | 32.55 | 328.67 | 326.64 | 2.31× | 142.00 | 58.00 | 1.00× |
| `real_s2_fuji_xt2_raf` (raf, 6000×4000) | 336.62 | 345.52 | 77.97 | 1315.7 | 195.74 | 3.81× | 1068.0 | 220.00 | 3.09× |
| `real_s2_fuji_xs10_raf` (raf, 6240×4160) | 399.01 | 402.02 | 139.45 | 1465.7 | 334.60 | 3.65× | 1147.0 | 311.00 | 2.85× |
| `real_s3_fuji_gfx50s_raf` (raf, 8256×6192) | 697.68 | 701.13 | 184.44 | 2270.2 | 414.62 | 3.24× | 1875.0 | 446.00 | 2.67× |
| `real_s2_fuji_xs10_lossy_raf` (raf, 6240×4160) | 1234.6 | 1291.2 | 330.01 | 1661.8 | 403.16 | 1.29× | — | — | — |
| `real_s2_nikon_d3_nef` (nef, 4288×2844) | 53.41 | 53.40 | 53.37 | 279.61 | 261.41 | 5.24× | 76.00 | 76.00 | 1.42× |
| `real_s2_nikon_z30_nef` (nef, 5600×3728) | 102.33 | 96.48 | 96.22 | 463.16 | 468.05 | 4.80× | 150.00 | 151.00 | 1.55× |
| `real_s2_nikon_d3_12ll_nef` (nef, 4288×2844) | 53.30 | 53.23 | 55.86 | 272.54 | 282.55 | 5.12× | 69.00 | 71.00 | 1.30× |
| `real_s2_nikon_d2h_12lossy_nef` (nef, 2496×1648) | 21.86 | 21.42 | 22.63 | 85.19 | 76.68 | 3.98× | 31.00 | 29.00 | 1.45× |
| `real_s2_nikon_d3_14lossy_nef` (nef, 4288×2844) | 62.84 | 63.74 | 63.80 | 285.07 | 280.70 | 4.47× | 79.00 | 74.00 | 1.24× |
| `real_s2_canon_40d_cr2` (cr2, 3944×2622) | 49.14 | 48.24 | 52.41 | 259.92 | 239.39 | 5.39× | 62.00 | 62.00 | 1.29× |
| `real_s2_canon_r6_cr3` (cr3, 3408×2272) | 88.17 | 69.86 | 29.68 | 94.55 | 25.03 | 1.35× | 103.00 | 48.00 | 1.47× |
| `real_s2_canon_m50_craw_cr3` (cr3, 6000×4000) | 285.02 | 191.75 | 56.05 | 331.86 | 89.62 | 1.73× | 346.00 | 128.00 | 1.80× |
| `real_s2_canon_r6m2_craw_dp_cr3` (cr3, 3744×2496) | 111.24 | 80.69 | 37.61 | 131.31 | 37.78 | 1.63× | 168.00 | 69.00 | 2.08× |
| `real_s2_olympus_em1m2_orf` (orf, 5240×3912) | 319.05 | 318.81 | 328.03 | 517.55 | 529.49 | 1.62× | 355.00 | 368.00 | 1.11× |
| `real_s2_om_system_om1_orf` (orf, 5220×3912) | 395.87 | 388.47 | 397.72 | 669.08 | 640.15 | 1.72× | 411.00 | 366.00 | 1.06× |
| `real_s2_panasonic_lx7_rw2` (rw2, 2736×2736) | 40.08 | 38.00 | 7.02 | 69.02 | 76.98 | 1.82× | 44.00 | 23.00 | 1.16× |
| `real_s2_panasonic_gh5s_rw2` (rw2, 2752×2752) | 6.22 | 2.07 | 1.76 | 17.59 | 17.83 | 8.51× | 28.00 | 24.00 | 13.5× |
| `real_s2_panasonic_s5_rw2` (rw2, 6000×4000) | 19.65 | 8.11 | 8.05 | 25.57 | 25.08 | 3.15× | 60.00 | 56.00 | 7.40× |
| `real_s2_panasonic_s9_rw2` (rw2, 6000×4000) | 160.71 | 157.29 | 97.88 | 340.73 | 177.81 | 2.17× | 239.00 | 149.00 | 1.52× |
| `real_s2_pentax_istds_pef` (pef, 3040×2024) | 4.42 | 3.99 | 4.11 | 28.80 | 28.16 | 7.22× | 19.00 | 19.00 | 4.76× |
| `real_s2_pentax_k10d_pef` (pef, 3936×2624) | 49.59 | 49.79 | 50.27 | 176.77 | 158.95 | 3.55× | 58.00 | 56.00 | 1.16× |
| `real_s2_pentax_k1m2_pef` (pef, 4832×3238) | 79.69 | 79.70 | 81.26 | 276.45 | 263.31 | 3.47× | 102.00 | 108.00 | 1.28× |
| `real_s2_samsung_ex1_srw` (srw, 3688×2780) | 1.56 | 1.66 | 1.63 | 13.28 | 13.11 | 8.00× | 22.00 | 28.00 | 13.3× |
| `real_s2_samsung_nx5_srw` (srw, 4704×3124) | 10.26 | 11.58 | 11.82 | 66.77 | 73.35 | 5.76× | 54.00 | 52.00 | 4.66× |
| `real_s2_samsung_nx210_srw` (srw, 5632×3720) | 15.54 | 16.26 | 15.72 | 100.38 | 98.37 | 6.17× | 68.00 | 66.00 | 4.18× |
| `real_s2_samsung_nx3000_srw` (srw, 5600×3714) | 95.88 | 90.85 | 90.48 | 364.20 | 320.72 | 4.01× | 131.00 | 130.00 | 1.44× |
| `real_s2_leica_dlux109_rwl` (rwl, 3088×3088) | 50.17 | 47.13 | 9.99 | 119.01 | 109.12 | 2.53× | 55.00 | 36.00 | 1.17× |
| `real_s2_leica_vlux5_rwl` (rwl, 5472×3648) | 100.35 | 104.71 | 19.10 | 231.97 | 213.52 | 2.22× | 112.00 | 67.00 | 1.07× |
| `real_s3_hasselblad_h3d_3fr` (3fr, 7262×5456) | 206.08 | 209.87 | 214.72 | 611.78 | 623.31 | 2.92× | 238.00 | 227.00 | 1.13× |
| `real_s2_leaf_aptus22_mos` (mos, 4008×5344) | 160.51 | 161.48 | 163.26 | 541.16 | 569.30 | 3.35× | — | — | — |
| `real_s2_epson_rd1_erf` (erf, 3040×2024) | 3.32 | 3.53 | 3.73 | 32.70 | 35.80 | 9.28× | 20.00 | 21.00 | 5.67× |
| `real_s1_minolta_dimage5_mrw` (mrw, 2056×1544) | 0.299 | 0.287 | 0.283 | 4.57 | 4.39 | 15.9× | 12.00 | 13.00 | 41.9× |
| `real_s2_minolta_dynax5d_mrw` (mrw, 3016×2008) | 4.23 | 5.23 | 4.70 | 35.95 | 28.26 | 6.87× | 19.00 | 21.00 | 3.63× |

Summary (37/37 `libimg` `safe == simd == 8T` `bit_exact`): vs. `LibRaw 0.22.1`, `libimg` SIMD 1T is **`37W/0T/0L`** (**`3.88×`** geomean, `1.29–16.32×`) and SIMD 8T is **`35W/1T/1L`** (**`4.23×`** geomean). Vs. `darktable/RawSpeed 5.4.1` (`34/37` loaded, `3` unsupported), SIMD 1T is **`33W/1T/0L`** (**`2.53×`** geomean) and SIMD 8T is **`33W/0T/1L`** (**`2.79×`** geomean). Note: the 3 `cr3` fixtures route through `darktable`'s `LibRaw` fallback, and the 3 unsupported `darktable` fixtures are `real_s1_canon_5d3_dng`, `real_s2_fuji_xs10_lossy_raf`, and `real_s2_leaf_aptus22_mos` (all verified `rc = 1` on export). Direct uncropped `LibRaw` `sizes.width×height` active-area SHA-256 matches `libimg` on 9/37 fixtures; the remaining 28/37 have different `sizes.width×height` vs. `libimg` crop dimensions (exact dims recorded in `sota_results.notes`; `libimg-raw` decode code is unchanged from `43aab81fbed4`).

**Color Science Quality & Speed vs. `RawTherapee 5.12` & `darktable 5.4.1`** (`run-m20-sota-0a6db01a3847`; external rows are 1T black-box CLI on the exact exported DNG charts & CC0 RAWs):

| Workload | Input | Engine | Thr | Median | PSNR (dB) | Stripe (dB) | FC RMS | ΔE00 (mean/max) | HL RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cc24_dcp` | `synth_cc24_dcp` | libimg DCP + AMaZE | 1T | 5.96 ms | — | — | — | 0.01 / 0.02 | — |
| `cc24_dcp` | `synth_cc24_dcp` | libimg DCP + RCD | 1T | 4.18 ms | — | — | — | 0.01 / 0.02 | — |
| `cc24_dcp` | `synth_cc24_dcp` | RawTherapee 5.12 AMaZE | 1T | 76.69 ms | — | — | — | 0.00 / 0.01 | — |
| `cc24_dcp` | `synth_cc24_dcp` | darktable 5.4.1 RCD | 1T | 1.06 s | — | — | — | 0.00 / 0.01 | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg Bilinear | 1T | 2.51 ms | 16.38 | 13.38 | 0.1517 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg MHC | 1T | 3.19 ms | 28.82 | 25.93 | 0.0442 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg RCD (safe) | 1T | 15.67 ms | 57.46 | 92.25 | 0.0016 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg RCD (SIMD) | 1T | 11.21 ms | 57.46 | 92.25 | 0.0016 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg AMaZE (safe) | 1T | 24.23 ms | 61.54 | 91.23 | 0.0009 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg AMaZE (SIMD) | 1T | 19.92 ms | 61.54 | 91.23 | 0.0009 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg DualRcdAmaze (safe) | 1T | 43.22 ms | 60.32 | 91.92 | 0.0010 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg DualRcdAmaze (SIMD) | 1T | 37.69 ms | 60.32 | 91.92 | 0.0010 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | RawTherapee 5.12 AMaZE | 1T | 109.94 ms | 49.78 | 47.95 | 0.0039 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | RawTherapee 5.12 RCD | 1T | 92.85 ms | 46.80 | 47.95 | 0.0049 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | darktable 5.4.1 RCD | 1T | 855.43 ms | 48.81 | 88.25 | 0.0036 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg X-Trans Bilinear | 1T | 37.30 ms | 14.84 | 11.83 | 0.1989 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg X-Trans Directional | 1T | 30.02 ms | 38.31 | 91.19 | 0.0124 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg XTransMarkesteijn | 1T | 46.05 ms | 60.41 | 91.20 | 0.0013 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg XTransMarkesteijn | 8T | 13.02 ms | 60.41 | 91.20 | 0.0013 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | RawTherapee 5.12 3-pass | 1T | 133.47 ms | 44.81 | 87.09 | 0.0058 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | darktable 5.4.1 Markesteijn | 1T | 962.81 ms | 48.06 | 84.71 | 0.0038 | — | — |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL None | 1T | 46.0 µs | 20.28 | — | — | — | 0.0968 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL Clip | 1T | 128.3 µs | 15.10 | — | — | — | 0.1758 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL ColorRatio | 1T | 851.5 µs | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL LCH | 1T | 959.4 µs | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL Guided | 1T | 3.37 ms | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL None | 1T | 17.5 µs | 20.26 | — | — | — | 0.0971 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL Clip | 1T | 36.1 µs | 12.55 | — | — | — | 0.2358 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL ColorRatio | 1T | 217.4 µs | 30.33 | — | — | — | 0.0304 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL LCH | 1T | 273.9 µs | 20.55 | — | — | — | 0.0939 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL Guided | 1T | 740.7 µs | 35.06 | — | — | — | 0.0177 |
| `lateral_ca_defringe` | `synth_ca_512` | Uncorrected (ref) | 1T | 274.3 µs | 40.40 | — | 0.0117 | — | — |
| `lateral_ca_defringe` | `synth_ca_512` | libimg Auto CA + Defringe | 1T | 31.40 ms | 40.97 | — | 0.0110 | — | — |
| `lateral_ca_defringe` | `synth_ca_512` | libimg Manual CA (±0.003) | 1T | 53.33 ms | 64.88 | — | 0.0007 | — | — |
| `real_demosaic_xtrans` | `real_s2_fuji_xt2_raf` | libimg X-Trans Directional | 1T | 2.77 s | — | — | — | — | — |
| `real_demosaic_xtrans` | `real_s2_fuji_xt2_raf` | libimg XTransMarkesteijn | 1T | 3.94 s | — | — | — | — | — |
| `real_demosaic_xtrans` | `real_s2_fuji_xt2_raf` | libimg XTransMarkesteijn | 8T | 668.16 ms | — | — | — | — | — |
| `real_demosaic_xtrans` | `real_s2_fuji_xt2_raf` | RawTherapee 5.12 3-pass | 1T | 7.17 s | — | — | — | — | — |
| `real_demosaic_xtrans` | `real_s2_fuji_xt2_raf` | darktable 5.4.1 Markesteijn | 1T | 5.99 s | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | libimg RCD (SIMD) | 1T | 103.44 ms | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | libimg AMaZE (SIMD) | 1T | 174.66 ms | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | libimg DualRcdAmaze (SIMD) | 1T | 306.82 ms | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | libimg AMaZE+Guided+Sigmoid | 1T | 742.11 ms | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | RawTherapee 5.12 AMaZE | 1T | 378.23 ms | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | RawTherapee 5.12 RCD | 1T | 311.58 ms | — | — | — | — | — |
| `real_develop_bayer` | `real_s1_sigma_fp_dng` | darktable 5.4.1 RCD | 1T | 1.12 s | — | — | — | — | — |
| `tone_map_sigmoid` | `synth_sigmoid_512` | libimg Sigmoid | 1T | 37.08 ms | — | — | — | — | — |

**2D-Tiled `wgpu` SmartRAW (51.1 MP `fuji_gfx50s` & `1024×768` Seam Crops)** (`run-m20-sota-0a6db01a3847`, Lavapipe `llvmpipe` multi-threaded vs. 1T CPU, 24 built-in + 2 direct WGSL shaders, `vram_live_bytes = 0` after every run):

| Pipeline | Input (dims) | Engine | Median | Peak VRAM | Cap | Tiles (inner/halo) | Seam maxΔ | CPU maxΔ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mhc_sigmoid` | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg CPU 1T (ref) | 8.83 s | — | — | — | — | — |
| `mhc_sigmoid` | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg wgpu 2D-Tiled | 955.61 ms | 52.28 MiB | 128.00 MiB | 63 (1024/+2) | — | 2.384e-07 |
| `hp_rcd_defringe_sigmoid` | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg CPU 1T (ref) | 34.97 s | — | — | — | — | — |
| `hp_rcd_defringe_sigmoid` | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg wgpu 2D-Tiled | 3.61 s | 72.14 MiB | 192.00 MiB | 63 (1024/+20) | — | 3.763e-06 |
| `dual_full_w2` | `real_s3_fuji_gfx50s_raf` (8256×6192) | libimg wgpu 2D-Tiled | 14.46 s | 127.58 MiB | 128.00 MiB | 108 (744/+39) | — | — |
| `crop_rcd` | `gfx50s_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 48.17 ms | — | — | — | — | — |
| `crop_rcd` | `gfx50s_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 70.06 ms | 4.39 MiB | — | 20 (251/+6) | 0.000e0 | 4.321e-07 |
| `crop_amaze` | `gfx50s_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 71.35 ms | — | — | — | — | — |
| `crop_amaze` | `gfx50s_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 77.75 ms | 5.72 MiB | — | 20 (251/+10) | 0.000e0 | 7.078e-08 |
| `crop_dual_full_w2` | `gfx50s_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 548.94 ms | — | — | — | — | — |
| `crop_dual_full_w2` | `gfx50s_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 440.03 ms | 9.12 MiB | — | 12 (256/+21) | 4.470e-08 | 1.192e-07 |
| `crop_xtrans_full_w2` | `fuji_xt2_crop_1024x768` (1024×768) | libimg CPU 1T (ref) | 511.38 ms | — | — | — | — | — |
| `crop_xtrans_full_w2` | `fuji_xt2_crop_1024x768` (1024×768) | libimg wgpu 2D-Tiled | 347.31 ms | 4.74 MiB | — | 20 (252/+16) | 0.000e0 | 8.941e-08 |

**Burst HDR & Denoise RAW Merge** (`run-m20-sota-0a6db01a3847`, pure-image `forbid_unsafe`, `n = 5`):

| Workload | Input (dims) | CFA | Frames | Median | MP/s | PSNR (dB) | RMSE | HL RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `burst_1f_ref` | `synth_burst_bayer_1024x768` (1024×768) | `rggb_14bit_1f` | 1 | 2.94 ms | 267.25 | 43.18 | 0.00693 | 2.5359 |
| `burst_3f_hdr` | `synth_burst_bayer_1024x768` (1024×768) | `rggb_14bit_3ev` | 3 | 75.56 ms | 10.41 | 44.85 | 0.00572 | 0.0555 |
| `burst_5f_align_ghost` | `synth_burst_bayer_1024x768` (1024×768) | `rggb_14bit_5ev_aligned` | 5 | 161.34 ms | 4.87 | 49.61 | 0.00331 | 0.4503 |
| `burst_8f_denoise` | `synth_burst_bayer_1024x768` (1024×768) | `rggb_14bit_8f_0ev` | 8 | 269.65 ms | 2.92 | 52.22 | 0.00245 | 2.5359 |
| `burst_3f_hdr` | `synth_burst_xtrans_1020x768` (1020×768) | `xtrans_14bit_3ev` | 3 | 80.63 ms | 9.72 | 44.80 | 0.00576 | 0.0554 |
| `burst_3f_hdr` | `synth_burst_bayer_2048x1536` (2048×1536) | `rggb_14bit_3ev_3mp` | 3 | 292.35 ms | 10.76 | 44.88 | 0.00570 | 0.0555 |

**WASM Brotli-9 Bundle Sizes** (`run-m20-sota-0a6db01a3847`, pre-`wasm-bindgen` `libimg_wasm.wasm`, `brotli 1.2.0` q9; `10/10` builds — incl. `8/8` `minimal`/`web_default` — `raw/code/data = +0 B`, `code_eq = True` vs. `43aab81fbed4`; post-`wasm-bindgen` `H7` sizes in `ci_fast_libimg_wasm_v1` are `164.3 KiB` `minimal`, `241.4 KiB` `web_default`, `242.6 KiB` `scalar`, and `1,012.2 KiB` `full_raw_hdr`):

| Artifact | Toolchain | Raw (B) | Brotli-9 (B) | Cap (B) | % of Cap |
|---|---|---:|---:|---:|---:|
| `minimal_wasm_release` | `rustc 1.93.0` | 550,625 | 176,856 | 256,000 | 69.1% |
| `minimal_release` | `rustc 1.93.0` | 856,325 | 226,486 | — | — |
| `web_default_wasm_release` | `rustc 1.93.0` | 804,815 | 258,434 | 614,400 | 42.1% |
| `web_default_release` | `rustc 1.93.0` | 1,276,693 | 343,445 | — | — |
| `full_raw_hdr_wasm_release` | `rustc 1.93.0` | 3,508,173 | 1,075,612 | 1,572,864 | 68.4% |
| `minimal_wasm_release` | `rustc 1.101.0` | 529,049 | 173,007 | 256,000 | 67.6% |
| `minimal_release` | `rustc 1.101.0` | 772,304 | 215,507 | — | — |
| `web_default_wasm_release` | `rustc 1.101.0` | 771,028 | 252,701 | 614,400 | 41.1% |
| `web_default_release` | `rustc 1.101.0` | 1,146,124 | 325,780 | — | — |
| `full_raw_hdr_wasm_release` | `rustc 1.101.0` | 3,339,058 | 1,057,603 | 1,572,864 | 67.2% |

**Chrome `159.0.8154.112` V8 `wasm32::simd128` (`11/11` Kernels Verified)** (`run-m20-sota-0a6db01a3847`, `n = 5`, `+simd128` `active_isa = WasmSimd128` vs. separate no-`+simd128` scalar build; same-module auto-vectorized scalar ratios are stored in `sota_results.notes`):

| Kernel | Cases | `1.93` simd / scalar | `1.93` ratio | `1.101` simd / scalar | `1.101` ratio | maxΔ |
|---|---:|---:|---:|---:|---:|---:|
| `crx_inv53_h_i32` | 80 | 3.70 / 51.80 ms | 14.0× | 3.50 / 50.60 ms | 14.5× | 0.000e0 |
| `crx_inv53_v_even_i32` | 40 | 12.80 / 117.80 ms | 9.20× | 12.30 / 119.60 ms | 9.72× | 0.000e0 |
| `crx_inv53_v_odd_i32` | 40 | 11.40 / 116.90 ms | 10.3× | 11.30 / 116.30 ms | 10.3× | 0.000e0 |
| `crx_dequant_row_i32` | 180 | 42.90 / 34.30 ms | 0.80× | 39.80 / 33.10 ms | 0.83× | 0.000e0 |
| `crx_dequant_qp_row_i32` | 160 | 63.10 / 59.30 ms | 0.94× | 78.60 / 107.60 ms | 1.37× | 0.000e0 |
| `crx_clamp_i32_to_u16` | 140 | 6.80 / 67.60 ms | 9.94× | 4.50 / 66.10 ms | 14.7× | 0.000e0 |
| `rw2_unpack_lsb14_9_u16` | 60 | 21.90 / 16.00 ms | 0.73× | 25.80 / 16.40 ms | 0.64× | 0.000e0 |
| `bayer_rcd_vh_dir_row_f32` | 21 | 96.50 / 123.70 ms | 1.28× | 84.40 / 152.70 ms | 1.81× | 0.000e0 |
| `bayer_rcd_green_row_f32` | 21 | 46.30 / 44.30 ms | 0.96× | 42.90 / 53.10 ms | 1.24× | 0.000e0 |
| `bayer_amaze_hv_row_f32` | 42 | 18.00 / 59.00 ms | 3.28× | 16.90 / 57.30 ms | 3.39× | 0.000e0 |
| `bayer_amaze_var_row_f32` | 21 | 14.50 / 56.60 ms | 3.90× | 14.30 / 58.40 ms | 4.08× | 0.000e0 |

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
