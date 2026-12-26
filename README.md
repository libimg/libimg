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
| OpenEXR | `exr` | `exr` | Yes | Yes | Bounded buffer |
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
- `simd`: compiles isolated `libimg-simd` kernels; opt in at runtime with `ImgContext::with_simd_enabled(true)` or `StreamPipeline::with_simd_enabled(true)`.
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

### Real-Corpus, Paired-SIMD & WASM Comparative Snapshot (M9)

Recorded in `data/benchmarks.sqlite` at commit `e21944d4704a` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1`, `warmup = 2` on the three timing tables below, `seed = 20261226`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `84.1–120.7`; 12 suites re-recorded and appended, 185 new trials, 54 total runs / 734 trials / 618 leaderboard rows). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: cumulative `H1` `n = 86` geomean `1.307×`, `forbid_unsafe` `1.100×` [`n = 74`], `isolated_simd_asm` `3.789×` [`n = 12`]; isolated M9-only `8/8` covered gates `PASS` with `H1` `n = 26` geomean `1.537×`, `forbid_unsafe` `1.289×` [`n = 22`], `isolated_simd_asm` `4.050×` [`n = 4`], while `H3`/`H5`/`H8` carry over from prior runs in `data/benchmarks.sqlite`).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd` AVX2+FMA, `isolated_simd_asm`, paired SIMD table below), `image-rs-0.25` (`image` 0.25.10), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `8.97 ± 0.75 ms`, `ffmpeg -version` `96.53 ± 7.94 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `87.62 ms` overlaps its `84.88–114.59 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 52 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (18) holds 2 synthetic S3/S4 PNGs plus 16 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because in-workspace `libimg` JXL is probe-only (decode/encode lives outside the workspace in `plugins/libimg-plugin-jxl`), `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261226T023600Z`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 67 executed, 3 skipped, 62 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.09 ± 0.01 | 0.10 ± 0.00 | 0.11 ± 0.01 | 16.91 ± 1.13 | 87.62 ± 1.94 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 2.07 ± 0.10 | 1.98 ± 0.06 | 2.01 ± 0.08 | 25.19 ± 2.02 | 104.74 ± 2.85 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 3.17 ± 0.05 | 3.20 ± 0.10 | 3.16 ± 0.03 | 27.84 ± 0.66 | 106.99 ± 4.40 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 36.98 ± 2.31 | 35.42 ± 0.56 | 39.46 ± 0.88 | 138.84 ± 7.65 | 230.44 ± 4.11 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 31.74 ± 1.00 | 29.08 ± 0.38 | 32.94 ± 2.64 | 87.82 ± 2.69 | 178.44 ± 4.46 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 14.29 ± 0.49 | 14.01 ± 0.85 | 13.29 ± 0.40 | 47.21 ± 1.45 | 146.72 ± 4.89 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 15.55 ± 0.51 | 14.52 ± 0.45 | 14.76 ± 0.90 | 85.36 ± 3.59 | 172.61 ± 22.22 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 39.34 ± 2.29 | 43.91 ± 3.26 | 45.08 ± 2.86 | 136.35 ± 13.48\* | 200.14 ± 9.42 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 40.66 ± 2.37 | 41.49 ± 3.38 | 49.37 ± 10.11 | 106.54 ± 9.79 | 225.29 ± 20.16 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.55 ± 0.02 | 0.54 ± 0.01 | 0.54 ± 0.01 | 16.86 ± 0.41 | 94.04 ± 4.28 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 23.70 ± 1.02 | 21.26 ± 0.75 | 22.39 ± 0.95 | 57.43 ± 2.76 | 180.78 ± 5.35 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 19.07 ± 0.89 | — | 19.11 ± 0.90 | 50.14 ± 1.36 | 105.04 ± 4.20 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 65.70 ± 9.45 | — | 148.13 ± 4.27 | 488.16 ± 45.50\* | 174.46 ± 12.29\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 158.88 ± 13.93 | — | 187.76 ± 11.40 | 414.14 ± 22.71\* | 152.12 ± 5.05\* |

Across the 11 paired `image-rs-0.25` assets, `libimg-safe` achieves `0.90–1.12×` `image-rs-0.25` throughput (`0.987×` geomean), with single-buffer OpenEXR decoding holding `real_s1_red_brick_exr` `VmHWM` at `49.0` vs. `59.2 MiB`. \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM and `libimg-safe` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches within `3.28e-7`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261226T023810Z`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 30/30 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 9.86 ± 0.65 | 17.47 ± 2.65 | 19.10 ± 1.04 | 126.67 ± 9.07 | 115.07 ± 4.32 |
| `real_s1_red_brick_jpg` (504×504) | 42.61 ± 1.73 | 55.06 ± 2.91 | 49.78 ± 5.32 | 357.11 ± 23.17 | 175.86 ± 6.73 |
| `real_s1_red_brick_16bit_png` (504×504) | 54.17 ± 2.89 | 109.91 ± 4.37 | 88.10 ± 7.68 | 283.93 ± 10.69 | 291.40 ± 12.68 |
| `real_s1_libwebp_lossless_webp` (960×190) | 40.85 ± 1.89 | 41.33 ± 2.28 | 44.51 ± 2.01 | 212.76 ± 12.65 | 228.41 ± 13.33 |
| `real_s1_flower_q85_420_jpg` (960×640) | 93.05 ± 3.95 | 167.07 ± 17.33 | 215.76 ± 32.45 | 573.19 ± 38.14 | 172.34 ± 4.06 |
| `real_s1_flower_png` (960×640) | 121.76 ± 9.05 | 230.40 ± 12.72 | 185.11 ± 46.16 | 668.44 ± 46.59 | 294.53 ± 6.23 |

Note: `libimg-safe` executes scalar `forbid(unsafe_code)` `f32` stages via `ImgContext::pipeline` (leading-crop folding, owned in-place ring-buffered separable Gaussian blur, and separable bilinear resize), reaching `1.01–2.03×` `image-rs-0.25` throughput (`1.587×` geomean; `0.49–0.99×` latency) with lower peak RSS (`VmHWM` `14.4–71.0 MiB` vs. `18.4–112.8 MiB`, e.g. `71.0` vs. `112.8 MiB` on `real_s1_flower_png`); note that this sweep ran under elevated shared-host load (see the `± 46.16 ms` spread on `real_s1_flower_png` `libimg-bench-ref`), which inflates absolute wall times and widens inter-trial spread relative to quieter runs. `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `96.53 ms` startup median leaves `75.81 ms` on `real_s1_flower_q85_420_jpg` (still including warm-cache file read and temp-file write), faster than scalar `libimg-safe` (`93.05 ms`).

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261226T024003Z`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 2.39 ± 0.01 | 4.85 ± 0.21 | 5.19 ± 0.46 | 4.87 ± 0.24 | 2.03× | 2.17× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 9.98 ± 0.21 | 19.52 ± 3.78 | 23.83 ± 0.39 | 22.70 ± 1.24 | 1.96× | 2.39× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 83.88 ± 1.47 | 167.66 ± 10.22 | 235.66 ± 7.32 | 225.38 ± 15.97 | 2.00× | 2.81× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.84 ± 0.25 | 9.57 ± 0.21 | 34.05 ± 2.21 | 33.10 ± 0.68 | 5.19× | 18.46× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, `libimg-native-simd` achieves `2.533×` geomean throughput vs. `libimg-safe` and `4.050×` vs. `image-rs-0.25` (`libimg-safe` is `1.599×` vs. `image-rs-0.25`); in-place ring-buffered blur holds `syn_s2_noise_png` `VmHWM` at `57.9 MiB` (SIMD) and `58.1 MiB` (safe) vs. `84.3 MiB` (`image-rs-0.25`).

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261226T024158Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `39,615 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 622,022 | 236,832 | 216,385 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 947,995 | 350,140 | 314,375 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 954,981 | 351,847 | 315,491 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 4,175,207 | 1,329,906 | 1,135,909 | uncapped |

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
