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
| **Layer 2: Context & Execution** | Shared budgets/registries, runtime codec plugins, sparse masks, bounded-memory strip streaming, CPU/GPU backends | `ImgContext`, `CodecPlugin`, `SubprocessCodecPlugin` / `PluginManifest` / `PluginLimits` *(non-`wasm32`)*, `ResourceBudget` (`default`, `strict`, `clamped_for_wasm32`), `ImgError`, `BudgetKind`, `Mask`, `MaskBuilder`, `StreamPipeline`, `StreamPipelineConfig`, `StreamSpatial`, `StreamReport`, `SequentialExecutor`, `RayonExecutor` *(`parallel`)*, `with_simd_enabled` *(`simd`)*, `WgpuBackend` *(`wgpu`)* |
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
| Camera RAW & Packed Bayer | `raw` | `cr2`, `nef`, `arw`, `orf`, `rw2`, `raf` | Yes (CR2/NEF/ARW/ORF/RW2/RAF + `unpack_raw_bayer`) | `pack_raw_bayer` | Bounded buffer |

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

The declarative benchmark harness lives in [`crates/libimg-bench`](crates/libimg-bench/Cargo.toml) (backed by [`crates/libimg-bench-schema`](crates/libimg-bench-schema/Cargo.toml), [`specs/bench/schema/`](specs/bench/schema/), and `data/benchmarks.sqlite`). Subcommands: `doctor`, `procure`, `sync`, `run`, `ingest`, `report`, `dashboard`, and `worker`.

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
  --work-dir /tmp/libimg-bench-work --seed 20261226
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/full_real_cc0_pipeline.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus \
  --work-dir /tmp/libimg-bench-work --seed 20261226
cargo run --release --locked -p libimg-bench -- \
  run --trials configs/bench/suites/ci_fast_libimg_simd_paired.toml \
  --baselines configs/bench/baselines --cache-dir /tmp/libimg-corpus \
  --work-dir /tmp/libimg-bench-work --seed 20261226

# Export the self-contained static benchmark dashboard (read-only SQLite, zero external CDN)
cargo run --release --locked --no-default-features -p libimg-bench -- \
  dashboard --db data/benchmarks.sqlite --out /tmp/libimg-bench-site

# Build Rustdoc locally and run doctests
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p libimg
cargo test --doc --locked -p libimg
```

### Pareto-Frontier Comparative Snapshot (M14)

Recorded in `data/benchmarks.sqlite` at commit `9c0ebe99edac` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1`, `seed = 20261226`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `44.6–62.7`; 16 suites recorded and appended — the 15 prior sweep suites plus `ci_fast_libimg_raw_dng_v1`, 14 with `inner_threads_n = [1]` and `ci_fast_libimg_opchain_pipeline` / `ci_fast_libimg_masks_ablation` at their declared `[1, 4]` — 243 new trials, 238 `valid_for_ranking`, 4 skipped, 100 total runs / 1,415 trials / 1,224 leaderboard rows / 161 safety rows). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: isolated M14-only `11/11` `PASS` with `0 FAIL`, `0 INSUFFICIENT_DATA`, and no prior-run carryover, `H1` `n = 37` geomean `1.782×`, `forbid_unsafe` `1.768×` [`n = 22`], `isolated_simd_asm` `1.804×` [`n = 15`]; cumulative `11/11` `PASS`, `H1` `n = 175` geomean `1.478×`, `forbid_unsafe` `1.267×` [`n = 140`], `isolated_simd_asm` `2.739×` [`n = 35`]).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd`, runtime-detected AVX2/FMA/F16C/PCLMULQDQ, `isolated_simd_asm`), `image-rs-0.25` (`image` 0.25.10, with `zune-jpeg` 0.5.15's default `x86` feature enabled), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `8.45 ± 0.27 ms`, `ffmpeg -version` `77.08 ± 2.70 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `80.97 ms` overlaps its `72.65–90.08 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 52 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (18) holds 2 synthetic S3/S4 PNGs plus 16 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because in-workspace `libimg` JXL is probe-only (decode/encode lives outside the workspace in `plugins/libimg-plugin-jxl`), `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261227T074801Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 81 executed, 3 skipped, 76 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.095 ± 0.005 | 0.078 ± 0.002 | 0.098 ± 0.004 | 0.101 ± 0.004 | 14.60 ± 0.14 | 80.97 ± 2.01 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 1.81 ± 0.06 | 1.47 ± 0.02 | 2.01 ± 0.10 | 2.01 ± 0.15 | 22.78 ± 0.49 | 95.94 ± 2.45 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 2.71 ± 0.03 | 2.30 ± 0.05 | 3.01 ± 0.03 | 3.13 ± 0.11 | 27.22 ± 0.42 | 97.77 ± 1.57 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 31.70 ± 0.50 | 25.89 ± 0.35 | 36.35 ± 1.46 | 37.71 ± 1.33 | 121.54 ± 0.95 | 213.95 ± 2.98 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 23.66 ± 0.40 | 20.17 ± 0.22 | 27.81 ± 0.90 | 28.56 ± 1.04 | 75.06 ± 1.86 | 176.76 ± 3.84 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 8.84 ± 0.28 | 7.07 ± 0.16 | 11.49 ± 0.33 | 11.28 ± 0.70 | 44.81 ± 2.54 | 123.44 ± 7.25 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 15.03 ± 0.55 | 9.22 ± 0.17 | 13.73 ± 0.17 | 14.10 ± 0.28 | 74.82 ± 1.81 | 130.66 ± 2.28 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 30.91 ± 1.39 | 28.40 ± 1.07 | 40.67 ± 2.32 | 39.06 ± 2.88 | 92.30 ± 2.45\* | 174.71 ± 3.68 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 29.21 ± 1.76 | 24.54 ± 1.06 | 36.46 ± 1.05 | 37.91 ± 1.92 | 89.74 ± 4.97 | 182.80 ± 6.38 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.436 ± 0.008 | 0.425 ± 0.004 | 0.530 ± 0.009 | 0.530 ± 0.007 | 15.34 ± 0.98 | 88.00 ± 2.13 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 14.05 ± 0.16 | 11.75 ± 0.44 | 21.44 ± 0.98 | 20.62 ± 0.81 | 52.46 ± 3.91 | 161.77 ± 2.36 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 8.74 ± 0.40 | 9.25 ± 0.81 | — | 8.63 ± 0.36 | 45.87 ± 0.65 | 91.95 ± 1.86 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 10.47 ± 0.40 | 6.51 ± 0.19 | — | 141.86 ± 2.89 | 407.36 ± 22.23\* | 139.85 ± 5.90\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 15.54 ± 0.45 | 13.55 ± 0.25 | — | 117.92 ± 3.23 | 326.17 ± 7.79\* | 126.98 ± 2.77\* |

Across the 11 paired `image-rs-0.25` assets (within-stratum `src_mp_s` ratios from unrounded `median_ns`), `libimg-native-simd` wins **11/11** at `1.25–1.82×` (`1.430×` geomean), and scalar `forbid(unsafe_code)` `libimg-safe` wins **10/11** at `0.91–1.53×` (`1.181×` geomean; trailing only `real_s1_flower_q85_420_jpg` at `0.91×` against `zune-jpeg`'s default `x86` SIMD, where `libimg-native-simd` is `1.49×`). Both `libimg-safe` and `libimg-native-simd` use lower peak RSS (`VmHWM`) than `image-rs-0.25` on all 7/7 paired S1 assets (e.g. `real_s1_goldengate_exr` `29.2`/`28.8` vs. `80.4 MiB`, `real_s1_red_brick_exr` `27.9`/`27.5` vs. `74.5 MiB`, `real_s1_red_brick_16bit_png` `20.6`/`20.5` vs. `31.3 MiB`, `real_s1_flower_png` `22.6`/`22.7` vs. `32.1 MiB`, `real_s1_flower_q85_420_jpg` `18.8`/`19.1` vs. `29.0 MiB`). In the synthetic `ci_fast_libimg_m3_codecs_v1` and `ci_fast_libimg_m4_codecs_v1` suites (GIF, TIFF, WebP, ICO, BMP, HDR, TGA), `libimg-safe` also wins **7/7** vs. `image-rs-0.25` (`1.19–4.51×`, `2.517×` geomean); in `ci_fast_libimg_streaming_v1` (`run-20261227T075508Z`), `libimg-safe` completes `syn_s3_gradient_png` in `774.90 ± 8.53 ms` (`VmHWM` `10.7 MiB`, `peak_live` `2.62 MiB`) and `syn_s4_checker_png` in `781.42 ± 21.68 ms` (`VmHWM` `10.6 MiB`, `peak_live` `2.80 MiB`). On `real_s0_paris_avif`, `libimg` AV1 has no `libimg-simd` kernels yet, so `safe` and `simd` overlap within MAD. \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM, `libimg-safe`, and `libimg-native-simd` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches within `3.28e-7`, `libimg-native-simd` within `2.98e-7`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261227T075006Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 36/36 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 6.02 ± 0.23 | 4.52 ± 0.16 | 12.94 ± 1.21 | 12.95 ± 0.78 | 104.63 ± 4.46 | 123.66 ± 14.82 |
| `real_s1_red_brick_jpg` (504×504) | 21.65 ± 0.99 | 15.07 ± 0.49 | 36.43 ± 2.48 | 36.65 ± 3.13 | 239.45 ± 11.46 | 122.18 ± 2.05 |
| `real_s1_red_brick_16bit_png` (504×504) | 36.96 ± 1.42 | 29.78 ± 1.01 | 54.70 ± 2.27 | 53.36 ± 1.42 | 247.20 ± 5.65 | 209.66 ± 3.80 |
| `real_s1_libwebp_lossless_webp` (960×190) | 24.75 ± 0.94 | 16.14 ± 0.13 | 36.57 ± 1.57 | 37.41 ± 2.02 | 178.74 ± 7.69 | 181.18 ± 6.90 |
| `real_s1_flower_q85_420_jpg` (960×640) | 44.60 ± 0.68 | 30.28 ± 1.40 | 77.23 ± 1.27 | 77.76 ± 1.52 | 512.01 ± 20.90 | 159.82 ± 5.03 |
| `real_s1_flower_png` (960×640) | 69.47 ± 4.95 | 51.74 ± 2.62 | 108.78 ± 2.20 | 109.30 ± 4.85 | 557.69 ± 13.60 | 275.45 ± 8.64 |

Both `libimg` variants win **6/6** pipelines vs. `image-rs-0.25` via `ImgContext::pipeline` (leading-crop folding, owned in-place ring-buffered separable Gaussian blur, and separable bilinear resize in `f32`): `libimg-safe` reaches `1.48–2.15×` (`1.667×` geomean) and `libimg-native-simd` reaches `1.84–2.87×` (`2.316×` geomean; `1.390×` vs. `libimg-safe`), with lower peak RSS on all 6/6 assets (`VmHWM` `16.1–70.3 MiB` safe and `14.4–68.3 MiB` SIMD vs. `17.4–112.7 MiB` `image-rs-0.25`, e.g. `70.3`/`68.3` vs. `112.7 MiB` on `real_s1_flower_png`). `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `77.08 ms` startup median leaves `82.75 ms` on `real_s1_flower_q85_420_jpg` (from unrounded medians; still including warm-cache file read and temp-file write) vs. `44.60 ms` (`libimg-safe`) and `30.28 ms` (`libimg-native-simd`).

**RAW / DNG** ([`ci_fast_libimg_raw.toml`](configs/bench/suites/ci_fast_libimg_raw.toml) `run-20261227T074754Z` [`warmup = 2`, `n = 15`, 3/3 valid], [`ci_fast_libimg_raw_dng.toml`](configs/bench/suites/ci_fast_libimg_raw_dng.toml) `run-20261227T074757Z` [`warmup = 1`, `n = 10`, 4/4 valid], and the two real DNGs from `run-20261227T074801Z` [`warmup = 2`, `n = 15`]; `H9` `n = 2` `PASS`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `libimg-raw-cleanroom` | `libimg-bench-ref` | `VmHWM` safe / SIMD (MiB) | Oracle (safe / SIMD) |
|---|---:|---:|---:|---:|---:|---|
| `syn_s1_raw_bayer` (Bayer u8→u16, 512×512) | 0.054 ± 0.002 | — | 0.049 ± 0.003 | 0.010 ± 0.000 | 9.3 / — | `Class1` 0 mm |
| `syn_s1_apsc_dng` (DNG 14-bit LJPEG, 256×256) | 0.282 ± 0.001 | 0.187 ± 0.001 | 0.388 ± 0.007 | 4.279 ± 0.016 | 10.7 / 10.4 | `Class3` ΔE00 max `4.75e-05` / `4.25e-05` |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 10.47 ± 0.40 | 6.51 ± 0.19 | — | 141.86 ± 2.89 | 45.4 / 45.4 | `Class2` max `1.79e-07` / `1.79e-07` |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 15.54 ± 0.45 | 13.55 ± 0.25 | — | 117.92 ± 3.23 | 34.8 / 34.7 | `Class2` max `3.28e-07` / `2.98e-07` |

Streaming `decode_and_develop_dng` emits 16 B/px linear `RGBA_F32` (5×5 Malvar-He-Cutler demosaic) using a 5-row ring buffer (`peak_live` `34.1`/`34.5 MiB` for a `32.2 MiB` `real_s1_sigma_fp_dng` output; `25.5`/`25.1 MiB` for a `24.0 MiB` `real_s1_canon_5d3_dng` output). On `syn_s1_raw_bayer`, `libimg-bench-ref` is a plain `u8` copy, whereas `libimg-safe` and `libimg-raw-cleanroom` widen the 8-bit fixture to `Unpacked16Le` and invoke `unpack_raw_bayer`. On `syn_s1_apsc_dng`, `libimg-raw-cleanroom` also stats `configs/cameras` per call to validate its cached `CameraRegistry` signature before calling scalar `decode_and_develop_dng`. See the host C table below for `LibRaw 0.22.1` comparisons.

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261227T075142Z`, `warmup = 2`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 3.35 ± 0.03 | 1.88 ± 0.03 | 3.82 ± 0.16 | 3.86 ± 0.07 | 0.56× | 1.14× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 6.68 ± 0.06 | 8.29 ± 0.13 | 18.71 ± 0.43 | 18.66 ± 0.68 | 1.24× | 2.80× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 51.90 ± 2.52 | 70.96 ± 1.21 | 146.26 ± 10.73 | 145.68 ± 4.86 | 1.37× | 2.82× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.46 ± 0.05 | 3.01 ± 0.08 | 22.01 ± 0.83 | 22.94 ± 1.21 | 2.06× | 15.11× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, both variants beat `image-rs-0.25` on **4/4**: `libimg-native-simd` achieves `3.417×` geomean vs. `image-rs-0.25` (`1.184×` vs. `libimg-safe`), and `libimg-safe` reaches `2.885×` vs. `image-rs-0.25`; in-place ring-buffered blur holds `syn_s2_noise_png` `VmHWM` at `58.7 MiB` (SIMD) and `58.9 MiB` (safe) vs. `84.1 MiB` (`image-rs-0.25`). On `syn_s0_gradient_ppm` (`256×256`, `4,096 B` `RGBA_F32` row stride, 25-tap `σ = 4.0` kernel), `libimg-safe` uses M14's `x`-tiled 2-pair tap-outer `convolve_v_row_safe`, whereas `libimg-native-simd` still uses the `x`-outer / all-25-taps-inner AVX2 `convolve_v_row_rgba_f32` loop (whose 5 prior recorded runs in `data/benchmarks.sqlite` spanned `1.49–2.65 ms` and 4 uningested follow-up checks at `9c0ebe99edac` spanned `2.09–3.33 ms`, leaving `libimg-native-simd` slower than `libimg-safe` on that 256 px row width in this un-cherry-picked run; hardware PMU counters were unavailable on this host, so tiling the AVX2 vertical loop is tracked as follow-up work).

**Host C/SIMD Specialist Pareto Comparison** (black-box 1T in-memory harness outside the repo at `9c0ebe99edac`, zero C-FFI dependencies in `libimg` or `libimg-bench`; `gcc 15.2.0 -O3`, one fresh process and one directly linked `.so` per row, `OMP_NUM_THREADS=1`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, `load1` `60.3–66.7`; `libimg-safe` and `libimg-native-simd` columns come verbatim from the `data/benchmarks.sqlite` runs above, where `full_real_cc0_decode_v1` ran at `load1` `48.0–58.3` and `syn_s1_apsc_dng` used `n = 10` at `load1` `58.3`):

| Asset | Host C library (mode) | Host C (ms) | `libimg-safe` (ms) | `libimg-native-simd` (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 0.176 ± 0.007 | 0.095 ± 0.005 | 0.078 ± 0.002 | 1.86× | 2.27× | 2.9 / 9.8 / 9.9 |
| `real_s0_wesaturate_photo_png` | `libpng` 1.6.59 (CRC) | 3.85 ± 0.13 | 1.81 ± 0.06 | 1.47 ± 0.02 | 2.13× | 2.61× | 4.0 / 10.4 / 10.4 |
| `real_s0_wesaturate_alpha_png` | `libpng` 1.6.59 (CRC) | 5.79 ± 0.15 | 2.71 ± 0.03 | 2.30 ± 0.05 | 2.14× | 2.51× | 4.3 / 11.3 / 10.2 |
| `real_s1_flower_png` | `libpng` 1.6.59 (CRC) | 60.09 ± 1.41 | 31.70 ± 0.50 | 25.89 ± 0.35 | 1.90× | 2.32× | 16.8 / 22.6 / 22.7 |
| `real_s1_red_brick_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 41.29 ± 0.66 | 23.66 ± 0.40 | 20.17 ± 0.22 | 1.75× | 2.05× | 14.1 / 20.6 / 20.5 |
| `real_s1_red_brick_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 8.16 ± 0.09 | 8.84 ± 0.28 | 7.07 ± 0.16 | 0.92× | 1.15× | 6.2 / 12.4 / 12.3 |
| `real_s1_flower_q85_420_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 10.30 ± 0.13 | 15.03 ± 0.55 | 9.22 ± 0.17 | 0.69× | 1.12× | 12.8 / 18.8 / 19.1 |
| `real_s1_goldengate_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 27.63 ± 1.07 | 30.91 ± 1.39 | 28.40 ± 1.07 | 0.89× | 0.97× | 21.4 / 29.2 / 28.8 |
| `real_s1_red_brick_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 20.00 ± 0.13 | 29.21 ± 1.76 | 24.54 ± 1.06 | 0.68× | 0.81× | 19.3 / 27.9 / 27.5 |
| `real_s0_libwebp_lossy_webp` | `libwebp` 1.6.0 (RGB8) | 0.316 ± 0.005 | 0.436 ± 0.008 | 0.425 ± 0.004 | 0.73× | 0.74× | 3.1 / 10.0 / 10.2 |
| `real_s1_libwebp_lossless_webp` | `libwebp` 1.6.0 (RGB8) | 18.39 ± 0.28 | 14.05 ± 0.16 | 11.75 ± 0.44 | 1.31× | 1.56× | 9.9 / 13.5 / 13.8 |
| `real_s0_paris_avif` | `libavif` 1.4.2 + `dav1d` 1.5.4 (RGB8) | 2.46 ± 0.04 | 8.74 ± 0.40 | 9.25 ± 0.81 | 0.28× | 0.27× | 8.2 / 10.8 / 10.4 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 96.14 ± 4.08 | 10.47 ± 0.40 | 6.51 ± 0.19 | 9.18× | 14.77× | 41.2 / 45.4 / 45.4 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 212.13 ± 12.85 | 10.47 ± 0.40 | 6.51 ± 0.19 | 20.25× | 32.59× | 41.9 / 45.4 / 45.4 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 92.71 ± 6.73 | 15.54 ± 0.45 | 13.55 ± 0.25 | 5.97× | 6.84× | 31.9 / 34.8 / 34.7 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 184.15 ± 6.99 | 15.54 ± 0.45 | 13.55 ± 0.25 | 11.85× | 13.60× | 32.1 / 34.8 / 34.7 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 3.70 ± 0.17 | 0.282 ± 0.001 | 0.187 ± 0.001 | 13.13× | 19.76× | 7.1 / 10.7 / 10.4 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 8.26 ± 0.50 | 0.282 ± 0.001 | 0.187 ± 0.001 | 29.31× | 44.11× | 14.0 / 10.7 / 10.4 |

**Zlib-only (`libimg_io::deflate` vs. `libdeflate` 1.25)** (concatenated PNG `IDAT` streams, reused decompressor + preallocated exact output buffer on both sides, standalone binaries run back-to-back per stream, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, 6/6 FNV-1a64 output hashes identical):

| PNG `IDAT` stream (raw bytes) | `libdeflate` 1.25 (ms) | `libimg-io` safe (ms) | `libimg-io` SIMD (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (24,640) | 0.061 ± 0.000 | 0.054 ± 0.001 | 0.053 ± 0.001 | 1.12× | 1.14× | 2.1 / 2.5 / 2.6 |
| `real_s0_wesaturate_photo_png` (750,500) | 1.38 ± 0.05 | 1.18 ± 0.07 | 1.18 ± 0.03 | 1.16× | 1.17× | 3.1 / 3.5 / 3.3 |
| `real_s0_wesaturate_alpha_png` (1,000,500) | 1.78 ± 0.06 | 1.79 ± 0.03 | 1.75 ± 0.02 | 1.00× | 1.02× | 3.4 / 3.7 / 3.6 |
| `real_s1_flower_png` (10,289,160) | 19.44 ± 0.50 | 19.21 ± 0.61 | 18.02 ± 0.35 | 1.01× | 1.08× | 15.9 / 16.4 / 16.3 |
| `real_s1_red_brick_16bit_png` (6,292,480) | 16.92 ± 0.15 | 18.22 ± 0.39 | 18.96 ± 0.85 | 0.93× | 0.89× | 13.3 / 13.7 / 13.6 |
| `syn_s2_noise_png` (6,221,880) | 15.64 ± 0.27 | 15.85 ± 0.35 | 15.28 ± 0.19 | 0.99× | 1.02× | 13.8 / 14.2 / 14.2 |

Host C caveats (`safe / C` and `SIMD / C` are `C_median_ns / libimg_median_ns`; `> 1.00×` means `libimg` is faster): exact host packages are `libpng16-16t64 1.6.59-1` (linked to `zlib1g 1:1.3.dfsg+really1.3.2-4`), `libdeflate0 1.25-1`, `libjpeg62-turbo 1:3.1.3-4` (`JDCT_ISLOW`, `JCS_RGB`, fancy upsampling, 8-row `jpeg_read_scanlines`), `libwebp7 1.6.0-0.1`, `libopenexr-3-4-33 3.4.16+ds-1+build28`, `libavif16 1.4.2-1` (`maxThreads = 1`, `AVIF_CODEC_CHOICE_DAV1D`), `libdav1d7 1.5.4-1` (`n_threads = 1`; raw OBU-only YUV on `real_s0_paris_avif` is `1.73 ± 0.03 ms`, `VmHWM` `4.8 MiB`), and `libraw25 0.22.1-1` (linear sRGB, camera WB, `no_auto_bright`, 16-bit; `q2` PPG is `95.66 ± 4.73` / `86.95 ± 2.38` / `3.78 ± 0.14 ms` and `unpack`-only is `31.50 ± 4.64` / `40.39 ± 3.84` / `0.790 ± 0.014 ms` on `sigma_fp` / `canon_5d3` / `apsc_dng`). Output formats differ where noted: `OpenEXRCore` emits 12 B/px `RGB_F32` and `LibRaw` emits 6 B/px `RGB_U16` (bilinear/PPG/AHD), whereas `libimg` emits 16 B/px `RGBA_F32` (Malvar-He-Cutler for DNG) and runs full `B1–B10` preflight. `VmHWM` for the image-decode C binaries reflects tiny single-`.so` executables (pre-load `VmRSS` `1.8–6.4 MiB`), whereas `libimg-safe`/`libimg-native-simd` `VmHWM` comes from the isolated all-in-one `libimg-bench worker` child (~`8 MiB` baseline before input/output; compare the standalone zlib-only rows above, where `VmHWM` is within `0.1–0.5 MiB`). Because the image-decode C harness ran sequentially after the SQLite sweep (not interleaved, at higher `load1`), treat narrow gaps (e.g. `real_s1_goldengate_exr` `0.97×`, `real_s1_flower_q85_420_jpg` `1.12×`) alongside their MADs; `libimg` clearly trails hand-tuned C/asm on AV1/AVIF (no `libimg-simd` AV1 kernels yet), lossy VP8, and DWAA EXR.

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261227T075603Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `88,252 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 487,519 | 181,412 | 167,748 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 755,341 | 279,048 | 254,255 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 761,202 | 280,668 | 255,457 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 2,517,688 | 855,991 | 758,442 | uncapped |

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Packaging Notes (crates.io)

17 of the 18 workspace crates are publishable (`libimg-test`, `fuzz`, and `plugins/*` set `publish = false`). Run `cargo package` / `cargo publish` from a Git checkout using the `files` ref format (e.g. `git clone --ref-format=files` or CI; Cargo's `gix` rejects `reftable` checkouts with `ref: refs/heads/.invalid`) on Linux/macOS—or Windows with `core.symlinks=true`—so each crate's `LICENSE-MIT` and `LICENSE-APACHE` symlinks dereference into regular files inside the `.crate` tarball:

```bash
cargo package --locked --workspace --exclude libimg-test
```

The 12 crates whose integration `tests/` depend on `libimg-test` or repo-root files set `exclude = ["tests/"]` (run the full test suite from a workspace checkout). When bumping the release version, update both [`Cargo.toml`](Cargo.toml) and the direct `libimg` dependency version in [`crates/libimg-wasm/Cargo.toml`](crates/libimg-wasm/Cargo.toml).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
