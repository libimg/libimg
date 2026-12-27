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

# Build Rustdoc locally and run doctests
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p libimg
cargo test --doc --locked -p libimg
```

### Pareto-Frontier Comparative Snapshot (M16)

Recorded in `data/benchmarks.sqlite` at commit `14f8d501772d` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1`, `seed = 20261227`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `26.6–40.2`; all 16 suites recorded sequentially and appended with zero re-runs — 14 with `inner_threads_n = [1]` and `ci_fast_libimg_opchain_pipeline` / `ci_fast_libimg_masks_ablation` at their declared `[1, 4]` — 243 new trials, 238 `valid_for_ranking`, 4 skipped, 132 total runs / 1,901 trials / 1,660 leaderboard rows / 201 safety rows). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: isolated M16-only `11/11` `PASS` with `0 FAIL`, `0 INSUFFICIENT_DATA`, and no prior-run carryover, `H1` `n = 37` geomean `2.063×`, `forbid_unsafe` `1.855×` [`n = 22`], `isolated_simd_asm` `2.410×` [`n = 15`]; cumulative `11/11` `PASS`, `H1` `n = 249` geomean `1.631×`, `forbid_unsafe` `1.388×` [`n = 184`], `isolated_simd_asm` `2.576×` [`n = 65`]).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd`, runtime-detected AVX2/FMA/F16C/PCLMULQDQ, `isolated_simd_asm`), `image-rs-0.25` (`image` 0.25.10, with `zune-jpeg` 0.5.15's default `x86` feature enabled), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `6.80 ± 0.63 ms`, `ffmpeg -version` `74.03 ± 1.71 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `81.68 ms` falls within its `71.55–85.80 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 52 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (18) holds 2 synthetic S3/S4 PNGs plus 16 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because in-workspace `libimg` JXL is probe-only (decode/encode lives outside the workspace in `plugins/libimg-plugin-jxl`), `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261227T183140Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 81 executed, 3 skipped, 76 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.075 ± 0.001 | 0.066 ± 0.000 | 0.100 ± 0.001 | 0.100 ± 0.002 | 13.64 ± 0.42 | 81.68 ± 2.33 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 1.72 ± 0.02 | 1.46 ± 0.02 | 1.85 ± 0.02 | 1.93 ± 0.07 | 21.85 ± 0.91 | 98.86 ± 5.01 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 2.61 ± 0.07 | 2.20 ± 0.01 | 3.01 ± 0.03 | 3.14 ± 0.11 | 27.29 ± 0.87 | 93.83 ± 2.26 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 32.78 ± 2.16 | 27.40 ± 1.15 | 35.66 ± 1.32 | 36.34 ± 1.24 | 125.08 ± 3.99 | 211.62 ± 2.36 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 25.11 ± 4.10 | 16.01 ± 0.04 | 27.97 ± 0.39 | 29.62 ± 1.27 | 77.33 ± 2.49 | 169.52 ± 4.41 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 7.11 ± 0.12 | 5.53 ± 0.08 | 10.22 ± 0.07 | 10.37 ± 0.09 | 38.57 ± 0.67 | 110.15 ± 3.82 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 12.61 ± 0.32 | 8.03 ± 0.38 | 14.93 ± 0.33 | 14.58 ± 0.56 | 71.33 ± 1.34 | 126.95 ± 5.41 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 23.20 ± 0.45 | 17.24 ± 0.20 | 38.14 ± 2.15 | 36.86 ± 1.90 | 89.47 ± 1.68\* | 161.19 ± 3.59 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 19.68 ± 0.23 | 15.85 ± 0.45 | 41.66 ± 2.65 | 39.67 ± 2.28 | 82.39 ± 1.77 | 180.76 ± 6.46 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.291 ± 0.009 | 0.250 ± 0.014 | 0.517 ± 0.005 | 0.525 ± 0.008 | 14.40 ± 0.23 | 85.62 ± 2.23 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 14.04 ± 0.36 | 11.21 ± 0.18 | 19.57 ± 0.63 | 21.48 ± 1.27 | 50.82 ± 1.98 | 154.97 ± 2.05 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 4.59 ± 0.08 | 2.37 ± 0.05 | — | 4.82 ± 0.07 | 44.05 ± 0.46 | 93.31 ± 3.55 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 10.28 ± 0.24 | 5.85 ± 0.17 | — | 143.36 ± 4.51 | 388.88 ± 12.68\* | 122.27 ± 2.14\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 14.88 ± 0.44 | 10.99 ± 0.37 | — | 112.20 ± 5.13 | 322.91 ± 10.55\* | 126.09 ± 0.56\* |

Across the 11 paired `image-rs-0.25` assets (within-stratum `src_mp_s` ratios from unrounded `median_ns`), `libimg-native-simd` wins **11/11** at `1.27–2.63×` (`1.736×` geomean), and scalar `forbid(unsafe_code)` `libimg-safe` also wins **11/11** at `1.07–2.12×` (`1.360×` geomean; including `real_s1_flower_q85_420_jpg` at `1.18×` safe / `1.86×` SIMD against `zune-jpeg`'s default `x86` SIMD; against `libimg-bench-ref`, both also win 11/11 at `1.382×` safe and `1.765×` SIMD geomean). Note that in this un-cherry-picked shared-host run, `libimg-safe` on `real_s1_red_brick_16bit_png` saw bimodal contention (`25.11 ± 4.10 ms`, `min` `18.15 ms`; first 8 samples `25.11–32.71 ms`, last 7 `18.15–21.01 ms`), and its MAD bands overlap `image-rs-0.25` on `real_s1_red_brick_16bit_png` and `real_s1_flower_png`. Both `libimg-safe` and `libimg-native-simd` use lower peak RSS (`VmHWM`) than `image-rs-0.25` on all 7/7 paired S1 assets (`13.6–30.2 MiB` safe and `13.6–30.2 MiB` SIMD vs. `15.3–84.1 MiB` `image-rs-0.25`, e.g. `real_s1_goldengate_exr` `30.2`/`30.2` vs. `84.1 MiB`, `real_s1_red_brick_exr` `28.0`/`28.7` vs. `68.6 MiB`, `real_s1_red_brick_16bit_png` `21.1`/`21.7` vs. `31.8 MiB`, `real_s1_flower_png` `23.0`/`23.9` vs. `32.5 MiB`, `real_s1_flower_q85_420_jpg` `20.1`/`20.6` vs. `28.7 MiB`). In the synthetic `ci_fast_libimg_m3_codecs_v1` and `ci_fast_libimg_m4_codecs_v1` suites (GIF, TIFF, WebP, ICO, BMP, HDR, TGA), `libimg-safe` also wins **7/7** vs. `image-rs-0.25` (`1.08–4.31×`, `2.269×` geomean). In `ci_fast_libimg_streaming_v1` (`run-20261227T183808Z`, `warmup = 1`, `n = 5`), M16's in-place 12 KiB Q20 `AffineRgb8Lut` (with exact-`f32` fallback and 16-pixel flat-run fast path) completes `syn_s3_gradient_png` in `573.68 ± 10.64 ms` (`VmHWM` `11.7 MiB`, `peak_live` `3.59 MiB`) and `syn_s4_checker_png` in `225.81 ± 1.34 ms` (`VmHWM` `12.0 MiB`, `peak_live` `3.58 MiB`; here `alloc_count = 0`, so `peak_live` reports `vm_hwm - rss_baseline` from the isolated worker child, including file-backed `.text` page-fault and baseline RSS jitter). In `ci_fast_libimg_opchain_pipeline_v1` (`run-20261227T183530Z`, `warmup = 2`, `n = 10`), `libimg-safe` at `t1` uses the fused sequential span/LUT path and reaches `12.98 ± 0.17 ms` (`VmHWM` `28.0 MiB`, `peak_live` `13.53 MiB`) on `syn_s2_noise_png` and `3.26 ± 0.07 ms` (`VmHWM` `12.6 MiB`, `peak_live` `4.11 MiB`) on `syn_s1_uialpha_png`, beating `t4` (`25.21 ± 1.34 ms`, `peak_live` `46.09 MiB`, and `3.94 ± 0.07 ms`, `peak_live` `8.22 MiB`) because custom `RayonExecutor` stays on the full-frame `f32` path. On `real_s0_paris_avif`, M16's AV1 decoder and opt-in `libimg-simd` kernels bring `libimg-native-simd` to `2.37 ± 0.05 ms` (`1.94×` vs. `libimg-safe` at `4.59 ± 0.08 ms`, `2.03×` vs. `libimg-bench-ref` at `4.82 ± 0.07 ms`, which calls scalar `libimg::decode_avif` for AVIF determinism checks). \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM, `libimg-safe`, and `libimg-native-simd` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches with `max_abs_err` `3.28e-07`, `libimg-native-simd` `2.98e-07`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261227T183336Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 36/36 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 5.38 ± 0.16 | 3.38 ± 0.03 | 10.75 ± 0.28 | 10.84 ± 0.57 | 102.38 ± 6.22 | 108.38 ± 2.93 |
| `real_s1_red_brick_jpg` (504×504) | 17.23 ± 0.21 | 11.27 ± 0.25 | 32.77 ± 1.21 | 31.98 ± 0.81 | 244.12 ± 18.91 | 121.03 ± 2.25 |
| `real_s1_red_brick_16bit_png` (504×504) | 30.25 ± 1.48 | 23.97 ± 0.23 | 48.33 ± 0.21 | 49.50 ± 1.21 | 241.87 ± 3.86 | 193.79 ± 4.10 |
| `real_s1_libwebp_lossless_webp` (960×190) | 23.03 ± 1.03 | 15.29 ± 0.15 | 34.35 ± 0.69 | 34.12 ± 0.43 | 171.48 ± 3.88 | 167.29 ± 3.73 |
| `real_s1_flower_q85_420_jpg` (960×640) | 37.96 ± 1.26 | 21.43 ± 0.68 | 84.12 ± 1.54 | 81.34 ± 1.80 | 490.78 ± 9.76 | 159.53 ± 6.18 |
| `real_s1_flower_png` (960×640) | 57.25 ± 1.67 | 41.89 ± 1.00 | 104.28 ± 2.33 | 106.97 ± 3.76 | 530.18 ± 15.23 | 269.46 ± 2.26 |

Both `libimg` variants win **6/6** pipelines vs. `image-rs-0.25` via `ImgContext::pipeline` (leading-crop folding and M16's bounded row-ring streaming of `[Pointwise?, SeparableBlur?, SeparableResize?]` in `f32` without full-frame `f32` intermediates): `libimg-safe` reaches `1.49–2.22×` (`1.822×` geomean) and `libimg-native-simd` reaches `2.02–3.93×` (`2.725×` geomean; `1.496×` vs. `libimg-safe`), with lower peak RSS on all 6/6 assets (`VmHWM` `12.4–25.7 MiB` safe and `12.5–25.9 MiB` SIMD vs. `18.4–113.3 MiB` `image-rs-0.25`, e.g. `25.7`/`25.9` vs. `113.3 MiB` on `real_s1_flower_png`). `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `74.03 ms` startup median leaves `85.50 ms` on `real_s1_flower_q85_420_jpg` (from unrounded medians; still including warm-cache file read and temp-file write) vs. `37.96 ms` (`libimg-safe`) and `21.43 ms` (`libimg-native-simd`).

**RAW / DNG** ([`ci_fast_libimg_raw.toml`](configs/bench/suites/ci_fast_libimg_raw.toml) `run-20261227T183133Z` [`warmup = 2`, `n = 15`, 3/3 valid], [`ci_fast_libimg_raw_dng.toml`](configs/bench/suites/ci_fast_libimg_raw_dng.toml) `run-20261227T183137Z` [`warmup = 1`, `n = 10`, 4/4 valid], and the two real DNGs from `run-20261227T183140Z` [`warmup = 2`, `n = 15`]; `H9` `n = 2` `PASS`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `libimg-raw-cleanroom` | `libimg-bench-ref` | `VmHWM` safe / SIMD (MiB) | Oracle (safe / SIMD) |
|---|---:|---:|---:|---:|---:|---|
| `syn_s1_raw_bayer` (Bayer u8→u16, 512×512) | 0.056 ± 0.002 | — | 0.051 ± 0.006 | 0.010 ± 0.000 | 10.3 / — | `Class1` 0 mm |
| `syn_s1_apsc_dng` (DNG 14-bit LJPEG, 256×256) | 0.284 ± 0.001 | 0.182 ± 0.003 | 0.331 ± 0.003 | 4.392 ± 0.027 | 12.0 / 11.9 | `Class3` ΔE00 max `4.75e-05` / `4.25e-05` |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 10.28 ± 0.24 | 5.85 ± 0.17 | — | 143.36 ± 4.51 | 44.5 / 46.3 | `Class2` max `1.79e-07` / `1.79e-07` |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 14.88 ± 0.44 | 10.99 ± 0.37 | — | 112.20 ± 5.13 | 35.9 / 36.6 | `Class2` max `3.28e-07` / `2.98e-07` |

Streaming `decode_and_develop_dng` emits 16 B/px linear `RGBA_F32` (5×5 Malvar-He-Cutler demosaic) using a 5-row ring buffer and 256-pixel (`4 KiB`) tiled output scratch (`peak_live` `33.3`/`34.9 MiB` for a `32.2 MiB` `real_s1_sigma_fp_dng` output; `26.1`/`26.6 MiB` for a `24.0 MiB` `real_s1_canon_5d3_dng` output). On `syn_s1_raw_bayer`, `libimg-bench-ref` is a plain `u8` copy, whereas `libimg-safe` and `libimg-raw-cleanroom` widen the 8-bit fixture to `Unpacked16Le` and invoke `unpack_raw_bayer`. On `syn_s1_apsc_dng`, `libimg-raw-cleanroom` also stats `configs/cameras` and its cached `.toml` entries per call to validate its cached `CameraRegistry` signature before calling scalar `decode_and_develop_dng`. See the host C table below for `LibRaw 0.22.1` comparisons.

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261227T183500Z`, `warmup = 2`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 0.953 ± 0.011 | 1.75 ± 0.04 | 4.04 ± 0.06 | 4.06 ± 0.13 | 1.84× | 4.24× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 4.31 ± 0.22 | 8.52 ± 0.17 | 18.76 ± 0.62 | 18.38 ± 0.85 | 1.98× | 4.35× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 33.53 ± 0.48 | 61.82 ± 1.66 | 139.66 ± 3.98 | 134.54 ± 3.19 | 1.84× | 4.16× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.54 ± 0.03 | 3.23 ± 0.18 | 24.90 ± 1.50 | 25.71 ± 0.62 | 2.10× | 16.19× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, both variants beat `image-rs-0.25` on **4/4** and `libimg-native-simd` beats `libimg-safe` on **4/4** (`1.84–2.10×`, `1.938×` geomean): `libimg-native-simd` achieves `5.938×` geomean vs. `image-rs-0.25`, and `libimg-safe` reaches `3.063×` vs. `image-rs-0.25`. The 128-pixel `x`-tiled, tap-outer AVX2/SSE4.2 `convolve_v_row_rgba_f32` keeps `syn_s0_gradient_ppm` at `0.953 ± 0.011 ms` SIMD vs. `1.75 ± 0.04 ms` safe (`1.84×`), and M16's fused bounded row-ring execution holds `syn_s2_noise_png` `VmHWM` at `29.0 MiB` (SIMD) and `29.1 MiB` (safe) vs. `84.6 MiB` (`image-rs-0.25`). **Cross-architecture `libimg-simd` coverage:** across all 55 dispatched kernels (plus 7 `has_hw_*` queries), `x86_64` covers **55/55**, `aarch64` covers **55/55** (54 runtime-detected NEON + 1 runtime-detected ARMv8 `crc` for `crc32_update`, all 7 `has_hw_*` wired; parity-tested under `qemu-aarch64` 11.1.4, not benchmarked on native ARM hardware here), and `wasm32` under compile-time `target_feature = "simd128"` covers **39/55** (`libimg-wasm` itself stays `#![forbid(unsafe_code)]` and does not depend on `libimg-simd`).

**Host C/SIMD Specialist Pareto Comparison** (black-box 1T in-memory harness outside the repo at `14f8d501772d`, zero C-FFI dependencies in `libimg` or `libimg-bench`; `gcc 15.2.0 -O3`, one fresh process and one directly linked `.so` per row, `OMP_NUM_THREADS=1`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, `load1` `23.3–28.7`; `libimg-safe` and `libimg-native-simd` columns come verbatim from the `data/benchmarks.sqlite` runs above, where `full_real_cc0_decode_v1` ran at `load1` `28.1–31.4` and `syn_s1_apsc_dng` used `n = 10` at `load1` `31.4–31.5`):

| Asset | Host C library (mode) | Host C (ms) | `libimg-safe` (ms) | `libimg-native-simd` (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 0.176 ± 0.003 | 0.075 ± 0.001 | 0.066 ± 0.000 | 2.36× | 2.68× | 2.8 / 9.9 / 10.8 |
| `real_s0_wesaturate_photo_png` | `libpng` 1.6.59 (CRC) | 3.56 ± 0.03 | 1.72 ± 0.02 | 1.46 ± 0.02 | 2.06× | 2.43× | 4.0 / 11.4 / 11.5 |
| `real_s0_wesaturate_alpha_png` | `libpng` 1.6.59 (CRC) | 5.58 ± 0.09 | 2.61 ± 0.07 | 2.20 ± 0.01 | 2.14× | 2.53× | 4.4 / 11.6 / 11.6 |
| `real_s1_flower_png` | `libpng` 1.6.59 (CRC) | 59.60 ± 0.61 | 32.78 ± 2.16 | 27.40 ± 1.15 | 1.82× | 2.18× | 17.0 / 23.0 / 23.9 |
| `real_s1_red_brick_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 39.84 ± 0.58 | 25.11 ± 4.10 | 16.01 ± 0.04 | 1.59× | 2.49× | 14.3 / 21.1 / 21.7 |
| `real_s1_red_brick_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 8.38 ± 0.13 | 7.11 ± 0.12 | 5.53 ± 0.08 | 1.18× | 1.51× | 6.3 / 13.6 / 13.6 |
| `real_s1_flower_q85_420_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 10.37 ± 0.10 | 12.61 ± 0.32 | 8.03 ± 0.38 | 0.82× | 1.29× | 13.0 / 20.1 / 20.6 |
| `real_s1_goldengate_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 26.75 ± 0.25 | 23.20 ± 0.45 | 17.24 ± 0.20 | 1.15× | 1.55× | 21.4 / 30.2 / 30.2 |
| `real_s1_red_brick_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 20.21 ± 0.19 | 19.68 ± 0.23 | 15.85 ± 0.45 | 1.03× | 1.27× | 19.4 / 28.0 / 28.7 |
| `real_s0_libwebp_lossy_webp` | `libwebp` 1.6.0 (RGB8) | 0.312 ± 0.001 | 0.291 ± 0.009 | 0.250 ± 0.014 | 1.07× | 1.25× | 2.9 / 10.8 / 10.7 |
| `real_s1_libwebp_lossless_webp` | `libwebp` 1.6.0 (RGB8) | 20.21 ± 0.39 | 14.04 ± 0.36 | 11.21 ± 0.18 | 1.44× | 1.80× | 10.1 / 14.8 / 14.4 |
| `real_s0_paris_avif` | `libavif` 1.4.2 + `dav1d` 1.5.4 (RGB8) | 2.49 ± 0.12 | 4.59 ± 0.08 | 2.37 ± 0.05 | 0.54× | 1.05× | 8.1 / 11.8 / 11.9 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 91.55 ± 1.41 | 10.28 ± 0.24 | 5.85 ± 0.17 | 8.91× | 15.65× | 40.3 / 44.5 / 46.3 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 202.62 ± 4.72 | 10.28 ± 0.24 | 5.85 ± 0.17 | 19.71× | 34.63× | 41.9 / 44.5 / 46.3 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 88.71 ± 2.04 | 14.88 ± 0.44 | 10.99 ± 0.37 | 5.96× | 8.07× | 31.7 / 35.9 / 36.6 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 175.03 ± 7.42 | 14.88 ± 0.44 | 10.99 ± 0.37 | 11.76× | 15.93× | 32.1 / 35.9 / 36.6 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 3.67 ± 0.05 | 0.284 ± 0.001 | 0.182 ± 0.003 | 12.92× | 20.19× | 7.8 / 12.0 / 11.9 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 6.88 ± 0.12 | 0.284 ± 0.001 | 0.182 ± 0.003 | 24.20× | 37.82× | 14.1 / 12.0 / 11.9 |

**Zlib-only (`libimg_io::deflate` vs. `libdeflate` 1.25)** (concatenated PNG `IDAT` streams, reused decompressor + preallocated exact output buffer on both sides, standalone binaries run back-to-back per stream, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, 6/6 FNV-1a64 output hashes identical; both `libimg-io` safe and SIMD win **6/6** at `1.04–2.62×` [`1.336×` geomean] and `1.05–2.69×` [`1.346×` geomean]):

| PNG `IDAT` stream (raw bytes) | `libdeflate` 1.25 (ms) | `libimg-io` safe (ms) | `libimg-io` SIMD (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (24,640) | 0.061 ± 0.000 | 0.044 ± 0.000 | 0.044 ± 0.000 | 1.37× | 1.38× | 2.2 / 2.4 / 2.6 |
| `real_s0_wesaturate_photo_png` (750,500) | 1.26 ± 0.01 | 1.08 ± 0.01 | 1.09 ± 0.01 | 1.17× | 1.16× | 3.1 / 3.4 / 3.4 |
| `real_s0_wesaturate_alpha_png` (1,000,500) | 1.74 ± 0.02 | 1.67 ± 0.01 | 1.66 ± 0.01 | 1.04× | 1.05× | 3.4 / 3.8 / 3.8 |
| `real_s1_flower_png` (10,289,160) | 19.18 ± 0.42 | 17.37 ± 0.23 | 17.32 ± 0.23 | 1.10× | 1.11× | 16.0 / 16.4 / 16.5 |
| `real_s1_red_brick_16bit_png` (6,292,480) | 16.68 ± 0.15 | 14.11 ± 0.14 | 13.95 ± 0.16 | 1.18× | 1.20× | 13.3 / 13.6 / 13.8 |
| `syn_s2_noise_png` (6,221,880) | 14.99 ± 0.13 | 5.72 ± 0.14 | 5.57 ± 0.21 | 2.62× | 2.69× | 13.9 / 14.4 / 14.4 |

Host C caveats (`safe / C` and `SIMD / C` are `C_median_ns / libimg_median_ns`; `> 1.00×` means `libimg` is faster): exact host packages are `libpng16-16t64 1.6.59-1` (linked to `zlib1g 1:1.3.dfsg+really1.3.2-4`), `libdeflate0 1.25-1`, `libjpeg62-turbo 1:3.1.3-4` (`JDCT_ISLOW`, `JCS_RGB`, fancy upsampling, 8-row `jpeg_read_scanlines`), `libwebp7 1.6.0-0.1`, `libopenexr-3-4-33 3.4.16+ds-1+build28`, `libavif16 1.4.2-1` (`maxThreads = 1`, `AVIF_CODEC_CHOICE_DAV1D`), `libdav1d7 1.5.4-1` (`n_threads = 1`; raw OBU-only YUV on `real_s0_paris_avif` is `1.73 ± 0.05 ms`, `VmHWM` `4.8 MiB`), and `libraw25 0.22.1-1` (linear sRGB, camera WB, `no_auto_bright`, 16-bit; `q2` PPG is `90.47 ± 1.76` / `101.80 ± 3.95` / `3.57 ± 0.04 ms` and `unpack`-only is `22.03 ± 0.22` / `34.79 ± 0.58` / `0.800 ± 0.012 ms` on `sigma_fp` / `canon_5d3` / `apsc_dng`). FNV-1a64 output hashes match bit-for-bit on all 6/6 zlib streams, all 5/5 `libpng` decodes, `libwebp` lossless VP8L, and `OpenEXRCore` lossless tiled PIZ `RGB_F32` (`real_s1_goldengate_exr`), and `libimg-safe` vs. `libimg-native-simd` are bit-exact on all 12/12 non-DNG assets (the 3 DNGs agree within `2.39e-7` `f32`, max `2.38e-7`, due to FMA rounding). Output formats differ where noted: `OpenEXRCore` emits 12 B/px `RGB_F32` and `LibRaw` emits 6 B/px `RGB_U16` (bilinear/PPG/AHD), whereas `libimg` emits 16 B/px `RGBA_F32` (Malvar-He-Cutler for DNG) and runs full `B1–B10` preflight. `VmHWM` for the image-decode C binaries reflects tiny single-`.so` executables (pre-load `VmRSS` `1.9–6.2 MiB`), whereas `libimg-safe`/`libimg-native-simd` `VmHWM` comes from the isolated all-in-one `libimg-bench worker` child (~`8 MiB` baseline before input/output; compare the standalone zlib-only rows above, where `VmHWM` is within `0.2–0.5 MiB`, and in zlib decompression `libimg-io/simd` accelerates only Adler-32 so `safe` and `SIMD` overlap within MAD on all 6/6 streams). Because the image-decode C harness ran sequentially after the SQLite sweep (not interleaved, at slightly lower `load1`), treat narrow gaps alongside their MADs — in particular `real_s0_paris_avif` SIMD `1.05×` (whose MAD bands overlap; `min` `2.31` vs. `2.34 ms`), `real_s1_red_brick_exr` safe `1.03×`, and `real_s0_libwebp_lossy_webp` safe `1.07×`. `libimg-native-simd` leads on **18/18** image-decode rows (17/18 with non-overlapping MAD bands) and **6/6** zlib streams; scalar `libimg-safe` leads on **16/18** image-decode rows (and 6/6 zlib streams), trailing only `libjpeg-turbo` on `real_s1_flower_q85_420_jpg` (`0.82×`) and `libavif` + `dav1d` on `real_s0_paris_avif` (`0.54×`).

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261227T183853Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `91,314 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 471,675 | 177,114 | 164,686 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 692,878 | 262,612 | 241,518 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 698,543 | 264,305 | 242,702 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 2,244,312 | 855,261 | 767,327 | uncapped |

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Packaging Notes (crates.io)

17 of the 18 workspace crates are publishable (`libimg-test`, `fuzz`, and `plugins/*` set `publish = false`). Run `cargo package` / `cargo publish` from a Git checkout using the `files` ref format (e.g. `git clone --ref-format=files` or CI; Cargo's `gix` rejects `reftable` checkouts with `ref: refs/heads/.invalid`) on Linux/macOS—or Windows with `core.symlinks=true`—so each crate's `LICENSE-MIT` and `LICENSE-APACHE` symlinks dereference into regular files inside the `.crate` tarball:

```bash
cargo package --locked --workspace --exclude libimg-test
```

The 12 crates whose integration `tests/` depend on `libimg-test` or repo-root files set `exclude = ["tests/"]` (run the full test suite from a workspace checkout). When bumping the release version, update both [`Cargo.toml`](Cargo.toml) and the direct `libimg` dependency version in [`crates/libimg-wasm/Cargo.toml`](crates/libimg-wasm/Cargo.toml).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
