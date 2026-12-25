# libimg

Safe, portable, budget-enforced Rust image **read / write / manipulate** library and declarative benchmark suite (`MIT OR Apache-2.0`, Rust 2024, MSRV `1.89`).

- **Rustdoc API Reference:** <https://libimg.github.io/libimg/api/libimg/>
- **Full API & Budget Guide:** [`docs/api.md`](docs/api.md)
- **Plugin SDK & Tier-2 IPC Guide:** [`plugins/README.md`](plugins/README.md)
- **Testing & Subset Runner Guide:** [`docs/testing.md`](docs/testing.md)
- **Live Benchmark Dashboard:** <https://libimg.github.io/libimg/bench/>
- **Architecture Spec:** [`specs/architecture.md`](specs/architecture.md)
- **Benchmark & SQLite Telemetry Spec:** [`specs/benchmarks.md`](specs/benchmarks.md)

Every workspace crate enforces `unsafe_code = "forbid"` (via `[workspace.lints.rust]`, and `#![forbid(unsafe_code)]` on the library crates) except the opt-in, isolated `libimg-simd` kernel crate (disabled at runtime by default even when the `simd` feature is compiled in), the isolated `libimg-ffi` C-ABI boundary crate (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![forbid(clippy::undocumented_unsafe_blocks)]`, `catch_unwind` at every `extern "C"` entrypoint), and the isolated `libimg-py` PyO3 / PEP 3118 buffer-protocol boundary crate (`#![deny(unsafe_op_in_unsafe_fn)]`, `#![forbid(clippy::undocumented_unsafe_blocks)]`). Every probe, decode, and pipeline validates untrusted inputs against a `ResourceBudget`—covering adversarial container bomb classes `B1–B10`—before allocating pixel buffers.

## 30-Second Quickstart

Add `libimg` to your `Cargo.toml` (all 18 built-in codec features are enabled by default):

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
| **Layer 2: Context & Execution** | Shared budgets/registries, runtime codec plugins, sparse masks, bounded-memory strip streaming, CPU/GPU backends | `ImgContext`, `CodecPlugin`, `SubprocessCodecPlugin` / `PluginManifest` / `PluginLimits` *(non-`wasm32`)*, `ResourceBudget` (`default`, `strict`, `clamped_for_wasm32`), `ImgError`, `BudgetKind`, `Mask`, `MaskBuilder`, `StreamPipeline`, `StreamPipelineConfig`, `StreamSpatial`, `StreamReport`, `SequentialExecutor`, `RayonExecutor` *(`parallel`)*, `with_simd_enabled` *(`simd`)*, `WgpuBackend` *(`wgpu`)* |
| **Layer 3: Sub-Crates** | Composable low-level seams re-exported as `libimg::<mod>` | `core` (`libimg-core`), `io` (`libimg-io`), `codec` (`libimg-codec`), `raw` (`libimg-raw`), `ops` (`libimg-ops`), `ir` (`libimg-ir`), `store` (`libimg-store`), `hal` (`libimg-hal`), `wgpu` (`libimg-wgpu`, *`wgpu`*) |

### Built-in Codecs

| Format | Feature | Extensions | Decode | Encode | Streaming `decode_source` |
|---|---|---|---|---|---|
| PNG / APNG | `png` | `png`, `apng` | Yes | Yes | Yes (non-interlaced) |
| JPEG | `jpeg`, `jpeg_encode` *(implies `jpeg`)* | `jpg`, `jpeg` | Yes | Yes *(baseline 8-bit `SOF0`, `jpeg_encode`)* | Bounded buffer |
| PNM / PAM | `pnm` | `pnm`, `pam`, `ppm`, `pgm`, `pbm` | Yes (P1–P7) | Yes (P5/P6/P7) | Yes |
| QOI | `qoi` | `qoi` | Yes | Yes | Yes |
| TIFF / BigTIFF | `tiff` | `tiff`, `tif` | Yes | Yes | Yes (seekable non-DNG strip) |
| WebP | `webp` | `webp` | Yes | Yes | Bounded buffer |
| OpenEXR | `exr` | `exr` | Yes | Yes | Bounded buffer |
| GIF | `gif` | `gif` | Yes | Yes | Bounded buffer |
| DNG | `dng` | `dng` | Yes | Yes | Bounded buffer |
| BMP | `bmp` | `bmp`, `dib` | Yes | Yes | Bounded buffer |
| TGA | `tga` | `tga`, `targa` | Yes | Yes | Bounded buffer |
| Radiance HDR | `hdr` | `hdr`, `rgbe`, `pic` | Yes | Yes | Bounded buffer |
| ICO | `ico` *(implies `bmp`, `png`)* | `ico` | Yes | Yes | Bounded buffer |
| AVIF | `avif` | `avif` | Yes | Yes | Bounded buffer |
| farbfeld | `farbfeld` | `ff` | Yes (RGBA16) | Yes (RGBA16) | Yes |
| DDS | `dds` | `dds` | Yes (DX9/DX10, BC1–BC5, BC7) | Yes (RGBA8/16F/32F) | Bounded buffer |
| PSD / PSB | `psd` | `psd`, `psb` | Yes (flattened composite) | No | Bounded buffer |
| Camera RAW & Packed Bayer | `raw` | `cr2`, `nef`, `arw`, `orf`, `rw2`, `raf` | Yes (CR2/NEF/ARW/ORF/RW2/RAF + `unpack_raw_bayer`) | `pack_raw_bayer` | Bounded buffer |

### Cargo Features

- `default`: all 18 codec families above plus `jpeg_encode` (19 codec features; `jpeg_encode` implies `jpeg`, `ico` implies `bmp` and `png`).
- `parallel`: bounded multi-threaded `RayonExecutor` (`libimg-hal/parallel`).
- `simd`: compiles isolated `libimg-simd` kernels; opt in at runtime with `ImgContext::with_simd_enabled(true)` or `StreamPipeline::with_simd_enabled(true)`.
- `wgpu`: portable WebGPU/Vulkan/Metal/DX12 compute backend (`libimg-wgpu`) and `Pipeline::wgpu`.

## Bindings, CLI & Companion Crates

- **WebAssembly ([`crates/libimg-wasm`](crates/libimg-wasm/Cargo.toml)):** `wasm-bindgen` bindings for `wasm32-unknown-unknown` (`WasmEngine`, `WasmResourceBudget`, `probe_bytes`, `decode_to_rgba8`, `encode_from_rgba8`, `apply_op_chain_rgba8`, `develop_dng_to_rgba8`, plus `develop_camera_raw_to_rgba8` under `feature = "raw"` / `full_raw_hdr`, `WasmProbeReport::has_gain_map`, and `WasmDecodedRgba8::{color_primaries, transfer_function, has_gain_map, has_icc_profile, has_exif}`) with tree-shaken feature profiles `minimal` (`png`, `jpeg` decode-only, `H7` Brotli q9 `<= 256,000 B`), `web_default` (default; includes `jpeg_encode`), and `full_raw_hdr`.
  ```bash
  cargo build --locked --target wasm32-unknown-unknown --profile wasm-release -p libimg-wasm
  ```
- **Agent CLI & MCP Server ([`crates/libimg-agent`](crates/libimg-agent/Cargo.toml)):** `libimg` binary providing `probe`, `ops` (with `--json-schema` Draft 2020-12 schemas), `plan` (zero-pixel `libimg.dag@v1` dry-run), `run`, `convert`, `preview`, `diff`, and `mcp` (JSON-RPC 2.0 stdio server).
  ```bash
  cargo run --locked -p libimg-agent -- probe path/to/image.png
  cargo run --locked -p libimg-agent -- ops --json-schema
  ```
- **C ABI ([`crates/libimg-ffi`](crates/libimg-ffi/Cargo.toml)):** `cdylib`/`staticlib`/`rlib` C99 bindings (`LIBIMG_FFI_ABI_VERSION = 1`) with a self-contained header ([`include/libimg.h`](crates/libimg-ffi/include/libimg.h)) over the Layer-1 `libimg` API (`LibimgContext`, `LibimgBudget`, `LibimgPreflight`, `LibimgImage`, `LibimgColorSpace`, `libimg_preflight_has_gain_map`, `libimg_image_{icc_profile,exif,orientation,has_gain_map,color_space,convert_to_srgb,convert_icc,auto_orient}`, registry-aware `libimg_decode_bytes_as` / `libimg_encode_bytes`, `libimg_apply_ops`, and owned `char **out_err` reporting).
  ```bash
  cargo build --release --locked -p libimg-ffi
  ```
- **Python ([`crates/libimg-py`](crates/libimg-py/Cargo.toml)):** PyO3 `cdylib`/`rlib` bindings (`pyproject.toml` for `maturin`, module `libimg`) over the Layer-1 `libimg` API (`supported_formats`, `probe`, `open`, `decode`, `decode_as`, `encode`, `save`, `ResourceBudget`, `PreflightReport` with `orientation`/`has_gain_map`, `GainMap`, `Image` with `icc_profile`/`exif`/`orientation`/`has_gain_map`/`gain_map`/`color_primaries`/`transfer_function`, immutable fluent `Pipeline` incl. `resize_bicubic`/`resize_lanczos3`/`auto_orient`/`convert_to_srgb`/`convert_icc`) with GIL-released execution and a read-only, zero-copy PEP 3118 `(H, W, C)` buffer protocol (`memoryview` / NumPy; `'B'`, `'H'`, `'e'`, `'f'`).
  ```bash
  cargo build --release --locked -p libimg-py --features extension-module
  # Or package a wheel with maturin:
  # maturin build --release -m crates/libimg-py/Cargo.toml
  ```
- **Runtime Codec Plugins & Tier-2 IPC ([`plugins/`](plugins/README.md)):** Register in-process `#![forbid(unsafe_code)]` `CodecPlugin` implementations or process-isolated `SubprocessCodecPlugin` executables (`LIPC` v1 length-prefixed `stdin`/`stdout` framing, mandatory SPDX `license` in `PluginManifest`, `PluginLimits` clamped to `ResourceBudget`, kill-on-drop timeout enforcement — no `dlopen`) on `ImgContext`. Includes the standalone, zero-dependency `MIT OR Apache-2.0` reference plugin [`plugins/libimg-plugin-example`](plugins/libimg-plugin-example/Cargo.toml) (outside workspace `Cargo.toml` / `Cargo.lock`).
  ```bash
  cargo build --locked --manifest-path plugins/libimg-plugin-example/Cargo.toml
  ```
- **Test utilities ([`crates/libimg-test`](crates/libimg-test/Cargo.toml)):** shared workspace test fixtures and helpers.

## Benchmarks & Docs

The declarative benchmark harness lives in [`crates/libimg-bench`](crates/libimg-bench/Cargo.toml) (backed by [`crates/libimg-bench-schema`](crates/libimg-bench-schema/Cargo.toml), [`specs/bench/schema/`](specs/bench/schema/), and `data/benchmarks.sqlite`). Subcommands: `doctor`, `procure`, `sync`, `run`, `ingest`, `report`, `dashboard`, and `worker`.

```bash
# Probe local environment and available tools
cargo run --release --locked -p libimg-bench -- doctor --hosts local --quick

# Procure the online real-asset `full` slice (ci_fast and adversarial stay 100% offline/synthetic)
cargo run --release --locked -p libimg-bench -- \
  procure --manifest configs/bench/corpus.lock.toml --slice full --cache-dir /tmp/libimg-corpus

# Run the M5 comparative real-corpus suites (in-process + ImageMagick 7 + FFmpeg)
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/full_real_cc0_decode.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus --seed 20261224
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/full_real_cc0_pipeline.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus --seed 20261224

# Export the self-contained static benchmark dashboard (read-only SQLite, zero external CDN)
cargo run --release --locked --no-default-features -p libimg-bench -- \
  dashboard --db data/benchmarks.sqlite --out /tmp/libimg-bench-site

# Build Rustdoc locally and run doctests
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p libimg
cargo test --doc --locked -p libimg
```

### Real-Corpus Comparative Snapshot (M5)

Recorded in `data/benchmarks.sqlite` at commit `cb3e11b611d1` on `AMD EPYC 7B13` (Linux `x86_64`, `--release`, `threads = 1`, `warmup = 2`, `n = 15` interleaved timed runs, `seed = 20261224`, `comparison_mode = "task_equivalent"`). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `image-rs-0.25` (`image` 0.25.10), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` median `13.50 ms`, `ffmpeg -version` median `98.91 ms`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 52 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (18) holds 2 synthetic S3/S4 PNGs plus 16 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because `libimg` JXL is probe-only, `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261224T233204Z`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 67 executed, 3 skipped, 62 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.14 ± 0.01 | 0.13 ± 0.01 | 0.11 ± 0.00 | 16.53 ± 1.95 | 106.22 ± 7.70 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 2.05 ± 0.09 | 1.95 ± 0.08 | 1.93 ± 0.05 | 21.74 ± 0.66 | 96.50 ± 0.71 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 3.21 ± 0.08 | 3.10 ± 0.05 | 3.09 ± 0.07 | 27.63 ± 2.48 | 118.89 ± 7.56 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 35.81 ± 0.39 | 35.98 ± 0.73 | 36.04 ± 0.71 | 122.69 ± 1.06 | 213.69 ± 2.33 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 31.53 ± 3.04 | 31.92 ± 1.18 | 31.35 ± 1.34 | 80.91 ± 4.82 | 187.11 ± 3.78 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 11.88 ± 0.07 | 11.25 ± 0.43 | 10.59 ± 0.14 | 40.83 ± 0.61 | 115.35 ± 3.33 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 16.23 ± 1.45 | 15.99 ± 0.40 | 15.53 ± 1.12 | 81.30 ± 5.71 | 145.39 ± 4.62 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 50.79 ± 2.49 | 40.39 ± 2.37 | 36.60 ± 2.03 | 91.92 ± 1.53\* | 179.22 ± 3.81 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 54.55 ± 4.42 | 39.83 ± 2.34 | 39.52 ± 1.39 | 87.17 ± 2.10 | 204.87 ± 18.41 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.62 ± 0.03 | 0.58 ± 0.02 | 0.55 ± 0.03 | 20.81 ± 3.86 | 88.07 ± 2.33 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 20.31 ± 0.35 | 20.07 ± 0.58 | 19.56 ± 0.16 | 48.76 ± 0.53 | 168.15 ± 7.34 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 19.50 ± 0.59 | — | 19.22 ± 0.97 | 51.57 ± 1.84 | 104.41 ± 9.28 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 63.03 ± 15.89 | — | 142.33 ± 5.40 | 434.26 ± 29.21\* | 120.03 ± 2.45\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 158.94 ± 4.51 | — | 195.84 ± 11.90 | 388.50 ± 24.48\* | 125.92 ± 1.91\* |

\*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM and `libimg-safe` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches within `3.28e-7`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261224T233402Z`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 30/30 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 17.01 ± 0.74 | 10.43 ± 0.17 | 12.13 ± 0.63 | 104.85 ± 3.65 | 106.56 ± 2.42 |
| `real_s1_red_brick_jpg` (504×504) | 61.18 ± 1.27 | 46.90 ± 4.56 | 40.81 ± 3.11 | 217.64 ± 6.87 | 133.57 ± 4.75 |
| `real_s1_red_brick_16bit_png` (504×504) | 75.47 ± 1.94 | 54.72 ± 3.47 | 52.49 ± 1.45 | 285.03 ± 13.83 | 207.72 ± 6.46 |
| `real_s1_libwebp_lossless_webp` (960×190) | 68.47 ± 4.21 | 45.47 ± 3.99 | 49.17 ± 4.23 | 221.97 ± 13.15 | 205.76 ± 10.30 |
| `real_s1_flower_q85_420_jpg` (960×640) | 143.17 ± 4.90 | 105.62 ± 7.40 | 90.66 ± 7.17 | 535.20 ± 21.02 | 173.46 ± 4.99 |
| `real_s1_flower_png` (960×640) | 154.55 ± 3.80 | 122.42 ± 9.89 | 112.19 ± 3.02 | 577.87 ± 43.10 | 277.16 ± 7.53 |

Note: `libimg-safe` executes scalar `forbid(unsafe_code)` `f32` `SpatialOp::{Crop, SeparableGaussian, BilinearResize}` (1.26–1.63× slower than `image-rs-0.25` in-process here, and `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD, so subtracting `ffmpeg`'s ~99 ms startup leaves its `flower_q85_420_jpg` compute faster than scalar `libimg-safe`).

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
