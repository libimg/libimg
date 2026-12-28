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

**Air-gapped runtime (M13–M14):** All 18 built-in codec families—along with RFC 1950/1951 DEFLATE/zlib (`libimg_io::deflate`), ICC v2/v4 + H.273 CICP color management (`libimg_ops::icc`), IEEE-754 binary16 conversion (`libimg_store`), and AV1/AVIF encode & decode—are implemented clean-room in-house with **zero** third-party runtime codec, compression, color-management, or pixel/numeric crates (under the optional `wgpu` feature only, `naga` pulls `half` transitively for WGSL `f16`). External codec crates remain strictly in `[dev-dependencies]`, `libimg-test`, and `libimg-bench` as black-box differential oracles and benchmark comparators; [`scripts/check-cleanroom`](scripts/check-cleanroom) (`--self-test` and `--check-cargo-tree`, wired into [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforces a 78-crate blocklist across runtime `Cargo.toml` manifests, `crates/*/src/`, and 15 resolved `cargo tree --locked -e normal` profiles.

**Pure-image architecture & SmartRAW / GPU / Apple Silicon (M17):** Shared `libimg_io::{isobmff, container}` bricks and `CodecDescriptor` / `FORMAT_DESCRIPTORS` + `RowSink` / `TileSink` registry; Canon `CR3` decode, DNG 1.3–1.6 `OpcodeList1/2/3` (13 opcodes), dual-illuminant `DngCameraProfile` / `LensCorrectionProfile`, SmartRAW ISP (highlight recovery, CFA/chroma denoise), and `ToneMap` (`Reinhard`, `Aces`, `AgX`, `Filmic`); budget-checked `TilePyramid` IR; dynamic `TargetCapabilities` + `TuningProfile` (zero hardcoded runtime chip tables) plus 22 explicit offline M1–M6 `SimulationTarget` presets and `libimg-bench simulate`; GPU-resident `GpuImageHandle` / `GpuGraph` with 12 WGSL compute shaders (Metal MSL 2.3/3.0 validated, lazy `OnceLock` pipelines, `var<workgroup>` tiling on `Unified`/`Discrete` GPUs with barrier-free direct bypass on `Software` adapters, and `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging); and runtime-detected `aarch64` `fp16` / `dotprod` + 4-wide / 128 B-cacheline NEON tiers.

## 30-Second Quickstart

Add `libimg` to your `Cargo.toml` (all 18 built-in codec families / 19 codec features are enabled by default):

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
| Camera RAW & Packed Bayer | `raw` | `cr2`, `cr3`, `nef`, `arw`, `orf`, `rw2`, `raf` | Yes (CR2/CR3/NEF/ARW/ORF/RW2/RAF + `unpack_raw_bayer`) | `pack_raw_bayer` | Bounded buffer |

### Cargo Features

- `default`: all 18 codec families above plus `jpeg_encode` (19 codec features; `jpeg_encode` implies `jpeg`, `ico` implies `bmp` and `png`).
- `parallel`: bounded multi-threaded `RayonExecutor` (`libimg-hal/parallel`).
- `simd`: compiles isolated `libimg-simd` kernels (`libimg-hal/simd`, `libimg-raw/simd`, `libimg-io/simd`, `libimg-codec/simd`); opt in at runtime with `ImgContext::with_simd_enabled(true)` or `StreamPipeline::with_simd_enabled(true)`.
- `wgpu`: portable WebGPU/Vulkan/Metal/DX12 compute backend (`libimg-wgpu`) and `Pipeline::wgpu`.

## Bindings, CLI & Companion Crates

- **WebAssembly ([`crates/libimg-wasm`](crates/libimg-wasm/Cargo.toml)):** `wasm-bindgen` bindings for `wasm32-unknown-unknown` (`WasmEngine`, `WasmResourceBudget`, `probe_bytes`, `decode_to_rgba8`, `encode_from_rgba8`, `apply_op_chain_rgba8`, `develop_dng_to_rgba8`, multi-frame/multi-page `WasmImageFrame`, `WasmImageSequence`, and `decode_frames` / `encode_frames` plus `*_raw` under `feature = "frames"`, `develop_camera_raw_to_rgba8` under `feature = "raw"` / `full_raw_hdr`, `WasmProbeReport::has_gain_map`, and `WasmDecodedRgba8::{color_primaries, transfer_function, has_gain_map, has_icc_profile, has_exif}`) with tree-shaken feature profiles `minimal` (`png`, `jpeg` decode-only, excludes `frames`, `H7` Brotli q9 `<= 256,000 B`), `web_default` (default; includes `jpeg_encode` and `frames`, `H7` Brotli q9 `<= 614,400 B`), and `full_raw_hdr` (includes `web_default` plus `exr`, `tiff`, `dng`, `raw`, `bmp`, `tga`, `hdr`, `ico`, `avif`, `farbfeld`, `dds`, `psd`).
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
- **Runtime Codec Plugins & Tier-2 IPC ([`plugins/`](plugins/README.md)):** Register in-process `#![forbid(unsafe_code)]` `CodecPlugin` implementations or process-isolated `SubprocessCodecPlugin` executables (`LIPC` v1 length-prefixed `stdin`/`stdout` framing, mandatory SPDX `license` in `PluginManifest`, `PluginLimits` clamped to `ResourceBudget`, kill-on-drop timeout enforcement — no `dlopen`) on `ImgContext`. Includes two standalone, zero-dependency `MIT OR Apache-2.0` plugins outside workspace `Cargo.toml` / `Cargo.lock`: the reference [`plugins/libimg-plugin-example`](plugins/libimg-plugin-example/Cargo.toml) and the Tier-2 JPEG XL plugin [`plugins/libimg-plugin-jxl`](plugins/libimg-plugin-jxl/Cargo.toml) (pure-Rust `Probe`/`Preflight` for bare `0xFF 0x0A` and ISOBMFF `JXL ` `jxlc`/`jxlp`, plus a bounded `djxl`/`cjxl` `Decode`/`Encode` bridge registered via `libimg::plugin::register_jxl_plugin`).
  ```bash
  cargo build --locked --manifest-path plugins/libimg-plugin-example/Cargo.toml
  cargo build --locked --manifest-path plugins/libimg-plugin-jxl/Cargo.toml
  ```
- **Test utilities ([`crates/libimg-test`](crates/libimg-test/Cargo.toml)):** shared workspace test fixtures and helpers.

## Benchmarks & Docs

The declarative benchmark harness lives in [`crates/libimg-bench`](crates/libimg-bench/Cargo.toml) (backed by [`crates/libimg-bench-schema`](crates/libimg-bench-schema/Cargo.toml), [`specs/bench/schema/`](specs/bench/schema/), and `data/benchmarks.sqlite`). Subcommands: `doctor`, `procure`, `sync`, `run`, `ingest`, `report`, `dashboard`, `simulate`, and `worker`.

```bash
# Probe local environment and available tools
cargo run --release --locked -p libimg-bench -- doctor --hosts local --quick

# Procure all corpus slices (ci_fast and adversarial are 100% offline/synthetic; full fetches 16 public URLs)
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

### Pareto-Frontier Comparative Snapshot (M17)

Recorded in `data/benchmarks.sqlite` at commit `a6ad9873fb8a` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1`, `seed = 20261227`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `50.5–67.2`; all 16 suites recorded sequentially and appended with zero re-runs — 14 with `inner_threads_n = [1]` and `ci_fast_libimg_opchain_pipeline` / `ci_fast_libimg_masks_ablation` at their declared `[1, 4]` — 243 new trials, 238 `valid_for_ranking`, 4 skipped, 148 total runs / 2,144 trials / 1,878 leaderboard rows / 221 safety rows). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: isolated M17-only `11/11` `PASS` with `0 FAIL`, `0 INSUFFICIENT_DATA`, and no prior-run carryover, `H1` `n = 37` geomean `2.124×`, `forbid_unsafe` `1.905×` [`n = 22`], `isolated_simd_asm` `2.490×` [`n = 15`]; cumulative `11/11` `PASS`, `H1` `n = 286` geomean `1.688×`, `forbid_unsafe` `1.436×` [`n = 206`], `isolated_simd_asm` `2.559×` [`n = 80`]).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd`, runtime-detected AVX2/FMA/F16C/PCLMULQDQ, `isolated_simd_asm`), `image-rs-0.25` (`image` 0.25.10, with `zune-jpeg` 0.5.15's default `x86` feature enabled), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `8.88 ± 0.32 ms`, `ffmpeg -version` `87.67 ± 3.69 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `121.45 ms` sits just above its `80.60–108.93 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 52 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (18) holds 2 synthetic S3/S4 PNGs plus 16 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets (no real `.cr3` asset is locked yet; Canon `CR3` is covered by synthetic tests). Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because in-workspace `libimg` JXL is probe-only (decode/encode lives outside the workspace in `plugins/libimg-plugin-jxl`), `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261227T224639Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 81 executed, 3 skipped, 76 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.076 ± 0.003 | 0.069 ± 0.001 | 0.142 ± 0.002 | 0.109 ± 0.006 | 13.76 ± 0.77 | 121.45 ± 33.03 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 1.74 ± 0.01 | 1.56 ± 0.03 | 2.75 ± 0.28 | 1.93 ± 0.05 | 23.29 ± 0.47 | 98.41 ± 2.43 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 2.72 ± 0.14 | 2.30 ± 0.09 | 3.09 ± 0.04 | 3.01 ± 0.02 | 27.03 ± 1.16 | 96.43 ± 2.55 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 31.12 ± 0.60 | 28.81 ± 0.76 | 35.17 ± 0.33 | 39.78 ± 1.31 | 131.83 ± 5.17 | 221.95 ± 3.23 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 22.37 ± 0.76 | 21.45 ± 1.36 | 38.29 ± 0.31 | 29.31 ± 0.89 | 126.16 ± 13.61 | 179.37 ± 6.08 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 8.37 ± 1.07 | 5.78 ± 0.10 | 10.62 ± 0.18 | 10.55 ± 0.27 | 40.80 ± 2.26 | 119.41 ± 5.66 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 12.72 ± 0.34 | 8.05 ± 0.20 | 14.37 ± 0.36 | 14.64 ± 0.35 | 76.72 ± 1.87 | 134.74 ± 4.65 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 23.07 ± 0.62 | 18.06 ± 1.11 | 45.20 ± 3.63 | 40.72 ± 2.84 | 99.00 ± 5.69\* | 183.07 ± 7.62 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 20.45 ± 0.81 | 16.39 ± 0.46 | 42.71 ± 3.95 | 40.66 ± 1.83 | 87.01 ± 4.58 | 206.85 ± 6.62 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.310 ± 0.012 | 0.245 ± 0.014 | 0.596 ± 0.026 | 0.552 ± 0.011 | 15.86 ± 1.20 | 95.09 ± 4.94 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 15.57 ± 0.55 | 12.57 ± 0.28 | 23.04 ± 0.80 | 22.08 ± 0.65 | 56.97 ± 3.79 | 198.83 ± 14.91 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 4.90 ± 0.13 | 2.45 ± 0.11 | — | 5.35 ± 0.17 | 46.19 ± 2.28 | 100.61 ± 5.93 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 13.47 ± 0.84 | 8.94 ± 0.49 | — | 156.26 ± 4.17 | 468.06 ± 34.32\* | 150.88 ± 6.38\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 18.18 ± 0.11 | 13.09 ± 0.76 | — | 102.95 ± 2.54 | 348.76 ± 17.59\* | 137.34 ± 4.95\* |

Across the 11 paired `image-rs-0.25` assets (within-stratum `src_mp_s` ratios from unrounded `median_ns`), `libimg-native-simd` wins **11/11** at `1.22–2.61×` (`1.877×` geomean), and scalar `forbid(unsafe_code)` `libimg-safe` also wins **11/11** at `1.13–2.09×` (`1.530×` geomean, all 11/11 with non-overlapping MAD bands for both variants; including `real_s1_flower_q85_420_jpg` at `1.13×` safe / `1.78×` SIMD against `zune-jpeg`'s default `x86` SIMD; against `libimg-bench-ref`, both also win 11/11 at `1.392×` safe and `1.707×` SIMD geomean). Both `libimg-safe` and `libimg-native-simd` use lower peak RSS (`VmHWM`) than `image-rs-0.25` on all 7/7 paired S1 assets (`13.5–30.0 MiB` safe and `13.7–29.8 MiB` SIMD vs. `15.6–77.9 MiB` `image-rs-0.25`, e.g. `real_s1_goldengate_exr` `30.0`/`29.8` vs. `77.9 MiB`, `real_s1_red_brick_exr` `28.0`/`28.3` vs. `68.2 MiB`, `real_s1_red_brick_16bit_png` `20.5`/`20.1` vs. `32.6 MiB`, `real_s1_flower_png` `24.5`/`23.6` vs. `33.1 MiB`, `real_s1_flower_q85_420_jpg` `20.4`/`19.8` vs. `28.6 MiB`). In the synthetic `ci_fast_libimg_m3_codecs_v1` and `ci_fast_libimg_m4_codecs_v1` suites (GIF, TIFF, WebP, ICO, BMP, HDR, TGA), `libimg-safe` also wins **7/7** vs. `image-rs-0.25` (`1.10–3.63×`, `2.155×` geomean; `syn_s0_uialpha_ico` `1.10×` overlaps within MAD). In `ci_fast_libimg_streaming_v1` (`run-20261227T225336Z`, `warmup = 1`, `n = 5`), the in-place 12 KiB Q20 `AffineRgb8Lut` (with exact-`f32` fallback and 16-pixel flat-run fast path) completes `syn_s3_gradient_png` in `566.22 ± 23.87 ms` (`VmHWM` `11.6 MiB`, `peak_live` `3.05 MiB`) and `syn_s4_checker_png` in `222.09 ± 1.66 ms` (`VmHWM` `10.2 MiB`, `peak_live` `2.48 MiB`; here `alloc_count = 0`, so `peak_live` reports `vm_hwm - rss_baseline` from the isolated worker child, including file-backed `.text` page-fault and baseline RSS jitter). In `ci_fast_libimg_opchain_pipeline_v1` (`run-20261227T225049Z`, `warmup = 2`, `n = 10`), `libimg-safe` at `t1` uses the fused sequential span/LUT path and reaches `13.66 ± 0.18 ms` (`VmHWM` `27.7 MiB`, `peak_live` `13.11 MiB`) on `syn_s2_noise_png` and `3.38 ± 0.03 ms` (`VmHWM` `11.5 MiB`, `peak_live` `3.59 MiB`) on `syn_s1_uialpha_png`, beating `t4` (`31.22 ± 3.84 ms`, `peak_live` `45.15 MiB`, and `4.86 ± 0.52 ms`, `peak_live` `7.30 MiB`) because custom `RayonExecutor` stays on the full-frame `f32` path. In `ci_fast_libimg_wgpu_v1` (`run-20261227T225415Z`, Lavapipe `llvmpipe`, `warmup = 2`, `n = 7`), lazy `OnceLock` pipeline compilation keeps `t_cold_init` at `81.28 ms` and `VmHWM` at `89.8` / `100.7` / `185.7 MiB` across `syn_s0_checker_png` / `syn_s1_uialpha_png` / `syn_s2_noise_png` despite expanding from 6 to 12 built-in WGSL shaders. On `real_s0_paris_avif`, `libimg-native-simd` reaches `2.45 ± 0.11 ms` (`2.00×` vs. `libimg-safe` at `4.90 ± 0.13 ms`, `2.19×` vs. `libimg-bench-ref` at `5.35 ± 0.17 ms`, which calls scalar `libimg::decode_avif` for AVIF determinism checks). \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM, `libimg-safe`, and `libimg-native-simd` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches with `max_abs_err <= 3.28e-07`, `libimg-native-simd` `<= 2.98e-07`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261227T224848Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 36/36 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 5.31 ± 0.21 | 4.13 ± 0.65 | 12.40 ± 0.45 | 12.42 ± 0.45 | 105.40 ± 4.90 | 115.66 ± 3.96 |
| `real_s1_red_brick_jpg` (504×504) | 18.76 ± 1.02 | 12.09 ± 0.51 | 34.28 ± 1.39 | 32.48 ± 0.71 | 237.78 ± 15.81 | 124.66 ± 5.10 |
| `real_s1_red_brick_16bit_png` (504×504) | 28.92 ± 0.41 | 24.34 ± 0.48 | 56.74 ± 4.54 | 52.19 ± 2.46 | 261.30 ± 5.96 | 219.47 ± 10.33 |
| `real_s1_libwebp_lossless_webp` (960×190) | 22.76 ± 1.03 | 15.35 ± 0.27 | 34.82 ± 0.95 | 37.64 ± 1.08 | 185.38 ± 7.26 | 179.64 ± 3.10 |
| `real_s1_flower_q85_420_jpg` (960×640) | 42.38 ± 2.48 | 23.43 ± 1.33 | 88.53 ± 4.86 | 119.50 ± 5.92 | 508.41 ± 23.13 | 160.53 ± 3.23 |
| `real_s1_flower_png` (960×640) | 59.43 ± 2.25 | 42.40 ± 1.57 | 104.88 ± 4.49 | 106.33 ± 3.04 | 563.74 ± 14.77 | 272.23 ± 5.00 |

Both `libimg` variants win **6/6** pipelines vs. `image-rs-0.25` via `ImgContext::pipeline` (leading-crop folding and bounded row-ring streaming of `[Pointwise?, SeparableBlur?, SeparableResize?]` in `f32` without full-frame `f32` intermediates): `libimg-safe` reaches `1.53–2.33×` (`1.901×` geomean) and `libimg-native-simd` reaches `2.27–3.78×` (`2.737×` geomean; `1.440×` vs. `libimg-safe`), with lower peak RSS on all 6/6 assets (`VmHWM` `11.7–24.8 MiB` safe and `12.0–26.5 MiB` SIMD vs. `18.5–113.7 MiB` `image-rs-0.25`, e.g. `24.8`/`26.5` vs. `113.7 MiB` on `real_s1_flower_png`). `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `87.67 ms` startup median leaves `72.86 ms` on `real_s1_flower_q85_420_jpg` (from unrounded medians; still including warm-cache file read and temp-file write) vs. `42.38 ms` (`libimg-safe`) and `23.43 ms` (`libimg-native-simd`).

**RAW / DNG** ([`ci_fast_libimg_raw.toml`](configs/bench/suites/ci_fast_libimg_raw.toml) `run-20261227T224632Z` [`warmup = 2`, `n = 15`, 3/3 valid], [`ci_fast_libimg_raw_dng.toml`](configs/bench/suites/ci_fast_libimg_raw_dng.toml) `run-20261227T224635Z` [`warmup = 1`, `n = 10`, 4/4 valid], and the two real DNGs from `run-20261227T224639Z` [`warmup = 2`, `n = 15`]; `H9` `n = 2` `PASS`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `libimg-raw-cleanroom` | `libimg-bench-ref` | `VmHWM` safe / SIMD (MiB) | Oracle (safe / SIMD) |
|---|---:|---:|---:|---:|---:|---|
| `syn_s1_raw_bayer` (Bayer u8→u16, 512×512) | 0.060 ± 0.002 | — | 0.050 ± 0.004 | 0.010 ± 0.000 | 10.5 / — | `Class1` 0 mm |
| `syn_s1_apsc_dng` (DNG 14-bit LJPEG, 256×256) | 0.310 ± 0.005 | 0.187 ± 0.002 | 0.357 ± 0.009 | 4.531 ± 0.220 | 11.8 / 11.9 | `Class3` ΔE00 max `4.75e-05` / `4.25e-05` |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 13.47 ± 0.84 | 8.94 ± 0.49 | — | 156.26 ± 4.17 | 45.9 / 46.9 | `Class2` max `1.79e-07` / `1.79e-07` |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 18.18 ± 0.11 | 13.09 ± 0.76 | — | 102.95 ± 2.54 | 36.2 / 37.1 | `Class2` max `3.28e-07` / `2.98e-07` |

Streaming `decode_and_develop_dng` emits 16 B/px linear `RGBA_F32` (5×5 Malvar-He-Cutler demosaic) using a 5-row ring buffer and 256-pixel (`4 KiB`) tiled output scratch (`peak_live` `34.2`/`35.3 MiB` for a `32.2 MiB` `real_s1_sigma_fp_dng` output; `25.9`/`27.2 MiB` for a `24.0 MiB` `real_s1_canon_5d3_dng` output). On `syn_s1_raw_bayer`, `libimg-bench-ref` is a plain `u8` copy, whereas `libimg-safe` and `libimg-raw-cleanroom` widen the 8-bit fixture to `Unpacked16Le` and invoke `unpack_raw_bayer`. On `syn_s1_apsc_dng`, `libimg-raw-cleanroom` also stats `configs/cameras` and its cached `.toml` entries per call to validate its cached `CameraRegistry` signature before calling scalar `decode_and_develop_dng`. See the host C table below for `LibRaw 0.22.1` comparisons.

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261227T225019Z`, `warmup = 2`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 1.23 ± 0.05 | 2.07 ± 0.24 | 5.56 ± 0.07 | 4.91 ± 0.39 | 1.69× | 4.53× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 5.73 ± 0.11 | 10.02 ± 0.88 | 19.43 ± 0.89 | 18.85 ± 0.88 | 1.75× | 3.39× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 37.00 ± 0.87 | 68.01 ± 4.11 | 140.45 ± 3.82 | 151.41 ± 1.70 | 1.84× | 3.80× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.63 ± 0.10 | 4.18 ± 0.26 | 24.06 ± 2.00 | 26.54 ± 1.71 | 2.57× | 14.79× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, both variants beat `image-rs-0.25` on **4/4** and `libimg-native-simd` beats `libimg-safe` on **4/4** (`1.69–2.57×`, `1.933×` geomean): `libimg-native-simd` achieves `5.420×` geomean vs. `image-rs-0.25`, and `libimg-safe` reaches `2.803×` vs. `image-rs-0.25`. The 128-pixel `x`-tiled, tap-outer AVX2/SSE4.2 `convolve_v_row_rgba_f32` keeps `syn_s0_gradient_ppm` at `1.23 ± 0.05 ms` SIMD vs. `2.07 ± 0.24 ms` safe (`1.69×`), and fused bounded row-ring execution holds `syn_s2_noise_png` `VmHWM` at `28.4 MiB` (SIMD) and `28.2 MiB` (safe) vs. `85.6 MiB` (`image-rs-0.25`). **Cross-architecture `libimg-simd` coverage:** across all 56 dispatched kernels (plus 7 `has_hw_*` queries), `x86_64` covers **56/56**, `aarch64` covers **56/56** (55 runtime-detected NEON + 1 runtime-detected ARMv8 `crc` for `crc32_update`, plus additive runtime-detected ARMv8.2 `dotprod` [`adler32_update`] and `fp16` [EXR `f16↔f32` and DWA 8×8 IDCT] tiers and 4-wide / 128 B-cacheline unrolling with baseline NEON fallback intact, all 7 `has_hw_*` wired; parity-tested under `qemu-aarch64` 11.1.4 and inspected via `rustc -C target-cpu=apple-m2 --emit=asm`, not benchmarked on native ARM hardware here), and `wasm32` under compile-time `target_feature = "simd128"` covers **39/56** (`libimg-wasm` itself stays `#![forbid(unsafe_code)]` and does not depend on `libimg-simd`).

**Host C/SIMD Specialist Pareto Comparison** (black-box 1T in-memory harness outside the repo at `a6ad9873fb8a`, zero C-FFI dependencies in `libimg` or `libimg-bench`; `gcc 15.2.0 -O3`, one fresh process and one directly linked `.so` per row, reused output buffer on PNG/JPEG/WebP/EXR/AVIF, `OMP_NUM_THREADS=1`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, `load1` `72.5–79.5`; `libimg-safe` and `libimg-native-simd` columns come verbatim from the `data/benchmarks.sqlite` runs above, where `full_real_cc0_decode_v1` ran at `load1` `52.8–63.6` and `syn_s1_apsc_dng` used `n = 10` at `load1` `52.8`):

| Asset | Host C library (mode) | Host C (ms) | `libimg-safe` (ms) | `libimg-native-simd` (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 0.256 ± 0.014 | 0.076 ± 0.003 | 0.069 ± 0.001 | 3.36× | 3.72× | 2.9 / 10.4 / 10.4 |
| `real_s0_wesaturate_photo_png` | `libpng` 1.6.59 (CRC) | 5.49 ± 0.40 | 1.74 ± 0.01 | 1.56 ± 0.03 | 3.16× | 3.53× | 3.9 / 11.3 / 11.5 |
| `real_s0_wesaturate_alpha_png` | `libpng` 1.6.59 (CRC) | 7.56 ± 0.26 | 2.72 ± 0.14 | 2.30 ± 0.09 | 2.78× | 3.29× | 4.2 / 11.2 / 10.8 |
| `real_s1_flower_png` | `libpng` 1.6.59 (CRC) | 63.34 ± 1.57 | 31.12 ± 0.60 | 28.81 ± 0.76 | 2.04× | 2.20× | 16.9 / 24.5 / 23.6 |
| `real_s1_red_brick_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 45.35 ± 2.76 | 22.37 ± 0.76 | 21.45 ± 1.36 | 2.03× | 2.11× | 14.2 / 20.5 / 20.1 |
| `real_s1_red_brick_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 11.65 ± 0.82 | 8.37 ± 1.07 | 5.78 ± 0.10 | 1.39× | 2.02× | 6.3 / 13.5 / 13.7 |
| `real_s1_flower_q85_420_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 12.84 ± 0.57 | 12.72 ± 0.34 | 8.05 ± 0.20 | 1.01× | 1.59× | 12.9 / 20.4 / 19.8 |
| `real_s1_goldengate_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 39.91 ± 2.30 | 23.07 ± 0.62 | 18.06 ± 1.11 | 1.73× | 2.21× | 21.1 / 30.0 / 29.8 |
| `real_s1_red_brick_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 21.63 ± 1.15 | 20.45 ± 0.81 | 16.39 ± 0.46 | 1.06× | 1.32× | 19.4 / 28.0 / 28.3 |
| `real_s0_libwebp_lossy_webp` | `libwebp` 1.6.0 (RGB8) | 0.337 ± 0.010 | 0.310 ± 0.012 | 0.245 ± 0.014 | 1.09× | 1.37× | 2.7 / 10.4 / 10.6 |
| `real_s1_libwebp_lossless_webp` | `libwebp` 1.6.0 (RGB8) | 20.27 ± 0.48 | 15.57 ± 0.55 | 12.57 ± 0.28 | 1.30× | 1.61× | 9.9 / 14.4 / 14.7 |
| `real_s0_paris_avif` | `libavif` 1.4.2 + `dav1d` 1.5.4 (RGB8) | 2.07 ± 0.09 | 4.90 ± 0.13 | 2.45 ± 0.11 | 0.42× | 0.84× | 8.5 / 11.8 / 11.9 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 116.47 ± 5.81 | 13.47 ± 0.84 | 8.94 ± 0.49 | 8.64× | 13.03× | 40.9 / 45.9 / 46.9 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 293.11 ± 20.89 | 13.47 ± 0.84 | 8.94 ± 0.49 | 21.76× | 32.80× | 41.2 / 45.9 / 46.9 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 132.42 ± 11.93 | 18.18 ± 0.11 | 13.09 ± 0.76 | 7.28× | 10.12× | 31.9 / 36.2 / 37.1 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 227.45 ± 17.17 | 18.18 ± 0.11 | 13.09 ± 0.76 | 12.51× | 17.38× | 32.0 / 36.2 / 37.1 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 4.74 ± 0.51 | 0.310 ± 0.005 | 0.187 ± 0.002 | 15.30× | 25.38× | 7.1 / 11.8 / 11.9 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 8.79 ± 0.81 | 0.310 ± 0.005 | 0.187 ± 0.002 | 28.34× | 47.03× | 14.2 / 11.8 / 11.9 |

**Zlib-only (`libimg_io::deflate` vs. `libdeflate` 1.25)** (concatenated PNG `IDAT` streams, reused decompressor + preallocated exact output buffer on both sides, standalone binaries run back-to-back per stream, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, 6/6 FNV-1a64 output hashes identical; `libimg-io` safe and SIMD each lead on **5/6** medians at `0.99–2.21×` [`1.292×` geomean] and `0.93–2.42×` [`1.264×` geomean], with `real_s1_flower_png` overlapping `libdeflate`'s MAD band for both variants):

| PNG `IDAT` stream (raw bytes) | `libdeflate` 1.25 (ms) | `libimg-io` safe (ms) | `libimg-io` SIMD (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (24,640) | 0.065 ± 0.002 | 0.049 ± 0.001 | 0.052 ± 0.002 | 1.33× | 1.26× | 2.1 / 2.5 / 2.5 |
| `real_s0_wesaturate_photo_png` (750,500) | 1.47 ± 0.11 | 1.22 ± 0.02 | 1.27 ± 0.08 | 1.21× | 1.16× | 3.0 / 3.5 / 3.4 |
| `real_s0_wesaturate_alpha_png` (1,000,500) | 1.88 ± 0.09 | 1.72 ± 0.04 | 1.70 ± 0.03 | 1.09× | 1.11× | 3.2 / 3.7 / 3.8 |
| `real_s1_flower_png` (10,289,160) | 20.25 ± 0.59 | 20.52 ± 0.90 | 21.71 ± 2.21 | 0.99× | 0.93× | 16.0 / 16.4 / 16.5 |
| `real_s1_red_brick_16bit_png` (6,292,480) | 17.34 ± 0.22 | 14.32 ± 0.20 | 15.49 ± 0.92 | 1.21× | 1.12× | 13.3 / 13.8 / 13.6 |
| `syn_s2_noise_png` (6,221,880) | 15.67 ± 0.33 | 7.09 ± 0.85 | 6.49 ± 0.64 | 2.21× | 2.42× | 13.9 / 14.3 / 14.4 |

Host C caveats (`safe / C` and `SIMD / C` are `C_median_ns / libimg_median_ns`; `> 1.00×` means `libimg` is faster): exact host packages are `libpng16-16t64 1.6.59-1` (linked to `zlib1g 1:1.3.dfsg+really1.3.2-4`), `libdeflate0 1.25-1`, `libjpeg62-turbo 1:3.1.3-4` (`JDCT_ISLOW`, `JCS_RGB`, fancy upsampling, 8-row `jpeg_read_scanlines`), `libwebp7 1.6.0-0.1`, `libopenexr-3-4-33 3.4.16+ds-1+build28`, `libavif16 1.4.2-1` (`maxThreads = 1`, `AVIF_CODEC_CHOICE_DAV1D`, default `libyuv` YUV→RGB into a reused buffer), `libdav1d7 1.5.4-1` (`n_threads = 1`; raw OBU-only YUV on `real_s0_paris_avif` is `1.80 ± 0.05 ms`, `VmHWM` `7.2 MiB`), and `libraw25 0.22.1-1` (linear sRGB, camera WB, `no_auto_bright`, 16-bit; `q2` PPG is `133.65 ± 14.90` / `153.55 ± 7.81` / `5.17 ± 0.25 ms` and `unpack`-only is `34.50 ± 3.65` / `47.31 ± 4.46` / `1.07 ± 0.13 ms` on `sigma_fp` / `canon_5d3` / `apsc_dng`). FNV-1a64 output hashes match bit-for-bit on all 6/6 zlib streams, all 5/5 `libpng` decodes, `libwebp` lossless VP8L, and `OpenEXRCore` lossless tiled PIZ `RGB_F32` (`real_s1_goldengate_exr`), and `libimg-safe` vs. `libimg-native-simd` are bit-exact on all 12/12 non-DNG assets (the 3 DNGs agree within `2.39e-7` `f32`, max `2.38e-07`, due to FMA rounding). Output formats differ where noted: `OpenEXRCore` emits 12 B/px `RGB_F32` and `LibRaw` emits 6 B/px `RGB_U16` (bilinear/PPG/AHD), whereas `libimg` emits 16 B/px `RGBA_F32` (Malvar-He-Cutler for DNG) and runs full `B1–B10` preflight. `VmHWM` for the image-decode C binaries reflects tiny single-`.so` executables (pre-load `VmRSS` `2.0–6.0 MiB`), whereas `libimg-safe`/`libimg-native-simd` `VmHWM` comes from the isolated all-in-one `libimg-bench worker` child (~`8 MiB` baseline before input/output; compare the standalone zlib-only rows above, where `VmHWM` is within `0.3–0.5 MiB`, and in zlib decompression `libimg-io/simd` accelerates only Adler-32 so `safe` and `SIMD` overlap within MAD on 5/6 streams). Because the image-decode C harness ran sequentially after the SQLite sweep (not interleaved, and at **higher** shared-host `load1` `72.5–79.5` vs. `52.8–63.6`), treat cross-run ratios alongside their MADs and load — in particular `real_s1_flower_q85_420_jpg` safe `1.01×` and `real_s1_red_brick_exr` safe `1.06×` (both overlap MAD), and `real_s1_flower_png` zlib (`min` `18.73` C / `17.46` safe / `19.28 ms` SIMD; `libimg-io/src/deflate` is unchanged from M16). In this single un-cherry-picked pass, `libimg-native-simd` leads on **17/18** image-decode rows (17/18 with non-overlapping MAD bands) and **5/6** zlib streams, and scalar `libimg-safe` leads on **17/18** image-decode rows (15/18 with non-overlapping MAD bands) and **5/6** zlib streams; both trail `libavif` + `dav1d` (with `libyuv` and reused output buffer) on `real_s0_paris_avif` (`0.42×` safe, `0.84×` SIMD; `min` `1.87` vs. `2.32 ms` SIMD).

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261227T225424Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `88,024 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 483,054 | 180,942 | 167,976 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 708,327 | 268,381 | 246,423 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 714,846 | 269,997 | 247,737 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 2,414,557 | 916,775 | 820,203 | uncapped |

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
