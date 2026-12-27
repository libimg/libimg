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

**Air-gapped runtime (M13):** All 18 built-in codec families—along with RFC 1950/1951 DEFLATE/zlib (`libimg_io::deflate`), ICC v2/v4 + H.273 CICP color management (`libimg_ops::icc`), IEEE-754 binary16 conversion (`libimg_store`), and AV1/AVIF encode & decode—are implemented clean-room in-house with **zero** third-party runtime codec, compression, color-management, or pixel/numeric crates (under the optional `wgpu` feature only, `naga` pulls `half` transitively for WGSL `f16`). External codec crates remain strictly in `[dev-dependencies]`, `libimg-test`, and `libimg-bench` as black-box differential oracles and benchmark comparators; [`scripts/check-cleanroom`](scripts/check-cleanroom) (`--self-test` and `--check-cargo-tree`, wired into [`.github/workflows/ci.yml`](.github/workflows/ci.yml)) enforces a 78-crate blocklist across runtime `Cargo.toml` manifests, `crates/*/src/`, and 15 resolved `cargo tree --locked -e normal` profiles.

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

### Real-Corpus, Paired-SIMD & WASM Comparative Snapshot (M13)

Recorded in `data/benchmarks.sqlite` at commit `58e71e390867` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1` and `warmup = 2` on the three timing tables below, `seed = 20261226`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `30.2–46.4`; 15 suites re-recorded and appended — 13 with `inner_threads_n = [1]`, plus `ci_fast_libimg_opchain_pipeline` and `ci_fast_libimg_masks_ablation` at their declared `[1, 4]` — 219 new trials, 214 `valid_for_ranking`, 4 skipped, 84 total runs / 1,172 trials / 1,006 leaderboard rows). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: isolated M13-only `11/11` `PASS` with `0 FAIL`, `0 INSUFFICIENT_DATA`, and no prior-run carryover, `H1` `n = 26` geomean `1.569×`, `forbid_unsafe` `1.316×` [`n = 22`], `isolated_simd_asm` `4.130×` [`n = 4`]; cumulative `11/11` `PASS`, `H1` `n = 138` geomean `1.405×`, `forbid_unsafe` `1.190×` [`n = 118`], `isolated_simd_asm` `3.746×` [`n = 20`]).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd` AVX2+FMA, `isolated_simd_asm`, paired SIMD table below), `image-rs-0.25` (`image` 0.25.10), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `7.67 ± 0.40 ms`, `ffmpeg -version` `74.42 ± 1.85 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `80.68 ms` overlaps its `70.29–82.37 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 52 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (18) holds 2 synthetic S3/S4 PNGs plus 16 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because in-workspace `libimg` JXL is probe-only (decode/encode lives outside the workspace in `plugins/libimg-plugin-jxl`), `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261227T013101Z`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 67 executed, 3 skipped, 62 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.14 ± 0.00 | 0.10 ± 0.00 | 0.10 ± 0.00 | 13.27 ± 0.86 | 80.68 ± 3.49 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 2.46 ± 0.02 | 1.84 ± 0.01 | 1.93 ± 0.04 | 21.86 ± 0.17 | 93.84 ± 4.07 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 3.67 ± 0.03 | 3.16 ± 0.08 | 3.01 ± 0.04 | 27.03 ± 0.73 | 98.50 ± 2.26 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 47.25 ± 1.01 | 35.42 ± 0.95 | 35.90 ± 0.71 | 120.58 ± 1.12 | 212.70 ± 4.97 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 32.57 ± 0.39 | 28.34 ± 0.68 | 28.81 ± 1.20 | 76.58 ± 2.72 | 167.41 ± 2.39 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 11.51 ± 0.36 | 10.69 ± 0.32 | 10.61 ± 0.20 | 40.69 ± 0.43 | 114.91 ± 4.14 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 20.42 ± 0.68 | 15.47 ± 0.56 | 14.40 ± 0.32 | 79.45 ± 5.11 | 134.93 ± 2.48 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 35.58 ± 1.84 | 40.32 ± 2.09 | 38.02 ± 2.20 | 92.68 ± 4.30\* | 173.66 ± 7.45 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 39.06 ± 0.87 | 36.45 ± 0.92 | 37.43 ± 1.93 | 86.44 ± 4.05 | 181.28 ± 4.30 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.46 ± 0.01 | 0.53 ± 0.01 | 0.52 ± 0.01 | 14.14 ± 0.14 | 85.14 ± 2.38 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 24.67 ± 0.29 | 21.13 ± 0.81 | 20.71 ± 0.55 | 48.89 ± 1.54 | 156.52 ± 2.09 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 14.73 ± 0.28 | — | 14.90 ± 0.39 | 46.30 ± 1.96 | 98.67 ± 4.83 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 50.19 ± 3.09 | — | 148.15 ± 6.53 | 393.29 ± 13.86\* | 123.27 ± 3.66\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 118.45 ± 2.39 | — | 181.00 ± 2.84 | 326.15 ± 6.13\* | 130.18 ± 3.69\* |

Across the 11 paired `image-rs-0.25` assets, the clean-room scalar `libimg-safe` decoders achieve `0.72–1.16×` `image-rs-0.25` throughput (`0.873×` geomean; faster on `real_s1_goldengate_exr` at `1.13×` and `real_s0_libwebp_lossy_webp` at `1.16×`, trailing on PNG `0.72–0.87×`, JPEG `0.76–0.93×`, VP8L `0.86×`, and DWAA EXR `0.93×`) with lower peak RSS on every paired S1 asset (e.g. `real_s1_goldengate_exr` `VmHWM` `29.2` vs. `79.5 MiB`, `real_s1_red_brick_exr` `26.5` vs. `65.6 MiB`, `real_s1_red_brick_16bit_png` `19.8` vs. `32.2 MiB`, `real_s1_flower_png` `22.8` vs. `31.8 MiB`, `real_s1_flower_q85_420_jpg` `19.1` vs. `28.8 MiB`). \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM and `libimg-safe` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches within `3.28e-7`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261227T013253Z`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 30/30 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 8.76 ± 0.24 | 13.82 ± 0.78 | 11.72 ± 0.50 | 102.44 ± 4.26 | 115.40 ± 12.26 |
| `real_s1_red_brick_jpg` (504×504) | 36.96 ± 1.66 | 37.35 ± 1.55 | 47.66 ± 2.74 | 226.01 ± 12.19 | 120.95 ± 3.66 |
| `real_s1_red_brick_16bit_png` (504×504) | 55.34 ± 1.29 | 53.07 ± 2.52 | 51.79 ± 1.18 | 265.19 ± 7.41 | 196.19 ± 4.74 |
| `real_s1_libwebp_lossless_webp` (960×190) | 41.14 ± 0.88 | 39.19 ± 2.17 | 36.29 ± 1.22 | 177.31 ± 2.77 | 169.45 ± 2.58 |
| `real_s1_flower_q85_420_jpg` (960×640) | 78.19 ± 3.72 | 79.82 ± 0.69 | 80.21 ± 2.19 | 489.08 ± 16.61 | 159.39 ± 4.60 |
| `real_s1_flower_png` (960×640) | 115.78 ± 10.64 | 202.29 ± 9.36 | 149.80 ± 21.80 | 553.29 ± 21.11 | 282.28 ± 6.04 |

Note: `libimg-safe` executes scalar `forbid(unsafe_code)` `f32` stages via `ImgContext::pipeline` (leading-crop folding, owned in-place ring-buffered separable Gaussian blur, and separable bilinear resize), reaching `0.95–1.75×` `image-rs-0.25` throughput (`1.172×` geomean; `0.57–1.05×` latency) with lower peak RSS (`VmHWM` `14.6–71.1 MiB` vs. `17.8–112.9 MiB`, e.g. `71.1` vs. `112.9 MiB` on `real_s1_flower_png`); because this sweep ran unpinned on a shared host, larger trials still show scheduling spread (e.g. `± 10.64 ms` on `real_s1_flower_png` `libimg-safe`, `± 21.80 ms` on `real_s1_flower_png` `libimg-bench-ref`, `± 21.11 ms` on `real_s1_flower_png` `magick-system`, and `± 13.86 ms` on `real_s1_sigma_fp_dng` `magick-system` in decode). `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `74.42 ms` startup median leaves `84.97 ms` on `real_s1_flower_q85_420_jpg` (still including warm-cache file read and temp-file write) vs. `78.19 ms` for in-process scalar `libimg-safe`.

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261227T013422Z`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 1.49 ± 0.06 | 3.33 ± 0.23 | 4.11 ± 0.05 | 4.09 ± 0.03 | 2.24× | 2.76× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 7.49 ± 0.15 | 14.42 ± 0.24 | 20.74 ± 2.60 | 16.15 ± 0.14 | 1.92× | 2.77× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 74.58 ± 0.99 | 126.82 ± 2.61 | 158.68 ± 9.41 | 138.56 ± 2.22 | 1.70× | 2.13× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.31 ± 0.02 | 5.99 ± 0.09 | 23.54 ± 1.41 | 23.56 ± 0.25 | 4.56× | 17.90× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, `libimg-native-simd` achieves `2.404×` geomean throughput vs. `libimg-safe` and `4.130×` vs. `image-rs-0.25` (`libimg-safe` is `1.718×` vs. `image-rs-0.25`); in-place ring-buffered blur holds `syn_s2_noise_png` `VmHWM` at `59.5 MiB` (SIMD) and `59.1 MiB` (safe) vs. `84.5 MiB` (`image-rs-0.25`).

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261227T013909Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `77,240 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 491,455 | 193,024 | 178,760 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 745,306 | 285,234 | 260,895 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 751,138 | 286,775 | 262,104 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 2,314,200 | 828,789 | 739,930 | uncapped |

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Packaging Notes (crates.io)

17 of the 18 workspace crates are publishable (`libimg-test`, `fuzz`, and `plugins/*` set `publish = false`). Run `cargo package` / `cargo publish` from a Git checkout using the `files` ref format (e.g. `git clone --ref-format=files` or CI; Cargo's `gix` rejects `reftable` checkouts with `ref: refs/heads/.invalid`) on Linux/macOS—or Windows with `core.symlinks=true`—so each crate's `LICENSE-MIT` and `LICENSE-APACHE` symlinks dereference into regular files inside the `.crate` tarball:

```bash
cargo package --locked --workspace --exclude libimg-test
```

The 12 crates whose integration `tests/` depend on `libimg-test` or repo-root files set `exclude = ["tests/"]` (run the full test suite from a workspace checkout). When bumping the release version, update both [`Cargo.toml`](Cargo.toml) and the direct `libimg` dependency version in [`crates/libimg-wasm/Cargo.toml`](crates/libimg-wasm/Cargo.toml).

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
