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

**Pure-image architecture & SmartRAW / GPU / Apple Silicon (M17–M19):** Shared `libimg_io::{isobmff, container}` bricks and `CodecDescriptor` / `FORMAT_DESCRIPTORS` + `RowSink` / `TileSink` registry; Canon `CR3` decode, DNG 1.3–1.6 `OpcodeList1/2/3` (13 opcodes), dual-illuminant `DngCameraProfile` / `LensCorrectionProfile`, SmartRAW ISP (highlight recovery, edge-preserving CFA/luma/chroma denoise, `SmartRawPreset` presets), `ToneMap` (`Reinhard`, `Aces`, `AgX`, `Filmic`), and `ToneMapRolloffCurve` (`AgXSoft`, `AgXPunchy`, `FilmicShoulder`, `FlatLog`); budget-checked `TilePyramid` IR; dynamic `TargetCapabilities` + `TuningProfile` + `GpuBufferPlan` / `GpuComputeTier` / `CpuWorkloadKind` (zero hardcoded runtime chip tables) plus 22 explicit offline M1–M6 `SimulationTarget` presets and `libimg-bench simulate`; GPU-resident `GpuImageHandle` / `GpuGraph` (`develop_raw_wgpu`, `GpuTuning`) with 19 WGSL compute shaders (Metal MSL 2.3/3.0 validated, lazy `OnceLock` pipelines, `var<workgroup>` tiling with barrier-free direct convolve bypass on `Software` adapters, and `MAPPABLE_PRIMARY_BUFFERS` zero-copy staging); and runtime-detected `aarch64` `fp16` / `dotprod` + 4-wide / 128 B-cacheline NEON tiers.

**4-family camera RAW & DNG 1.4–1.6 (M18):** Deep clean-room coverage across **Sony ARW** (`SR2SubIFD` cipher/MakerNote metadata, `0x7010` 14-bit `SonyToneCurve`, SIMD ARW2, tiled 4-component 2×2 Bayer-quad LJPEG-92, seekable ROI, `arw_to_dng`), **DNG 1.4–1.6** (`SampleFormat = 3` `16`/`24`/`32`-bit IEEE float + shared SIMD TIFF `Predictor` `2`/`3`, 1-ch/3-ch `LinearRaw` `34892`, 6×6 X-Trans CFA + `[1, 1]`/`[6, 6]` `BlackLevelRepeatDim`, `MaskedAreas` / `DefaultCrop` / `AsShotWhiteXY` / `ProfileToneCurve`, parallel `decode_dng_any*`, `encode_dng_payload`), **Fujifilm RAF** (`RAFCompression = 2` `0x4953` lossless X-Trans/Bayer, `0xF00A` 36-entry black level, SIMD/parallel `XTransDirectional` demosaic, seekable ROI, `raf_to_dng`), and **Nikon NEF** (tiled/stripped seekable ROI, parallel DPCM, headerless 14-bit lossless `Compression = 34713`, `CropHiSpeed`/`CropArea`/`LensInfo`/`ContrastCurve` MakerNote tags, `nef_to_dng`), validated bit-exact against black-box `LibRaw 0.22.1` on 8 locked `CC0-1.0` `raw.pixls.us` fixtures (64/64 `x86_64` & `aarch64` `libimg-simd` kernels).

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

# Procure all corpus slices (ci_fast and adversarial are 100% offline/synthetic; full fetches 22 public URLs)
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

### Pareto-Frontier Comparative Snapshot (M18)

Recorded in `data/benchmarks.sqlite` at commit `fc8cd0eb3d83` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1`, `seed = 20261227`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `54.9–99.4`; all 16 suites recorded sequentially and appended with zero re-runs — 14 with `inner_threads_n = [1]` and `ci_fast_libimg_opchain_pipeline` / `ci_fast_libimg_masks_ablation` at their declared `[1, 4]` — 243 new trials, 238 `valid_for_ranking`, 4 skipped, 164 total runs / 2,387 trials / 2,096 leaderboard rows / 241 safety rows). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: isolated M18-only `11/11` `PASS` with `0 FAIL`, `0 INSUFFICIENT_DATA`, and no prior-run carryover, `H1` `n = 37` geomean `2.075×`, `forbid_unsafe` `1.887×` [`n = 22`], `isolated_simd_asm` `2.386×` [`n = 15`]; cumulative `11/11` `PASS`, `H1` `n = 323` geomean `1.728×`, `forbid_unsafe` `1.474×` [`n = 228`], `isolated_simd_asm` `2.531×` [`n = 95`]).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd`, runtime-detected AVX2/FMA/F16C/PCLMULQDQ, `isolated_simd_asm`), `image-rs-0.25` (`image` 0.25.10, with `zune-jpeg` 0.5.15's default `x86` feature enabled), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `10.27 ± 0.50 ms`, `ffmpeg -version` `85.80 ± 3.47 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `108.44 ms` sits within its `76.67–115.59 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 68 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (34) holds 2 synthetic S3/S4 PNGs plus 32 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets — including the 6 M18 `CC0-1.0` `raw.pixls.us` camera RAW fixtures (`real_s2_sony_a7s_arw`, `real_s2_sony_a7m4_arw`, `real_s2_fuji_xt2_raf`, `real_s2_fuji_xs10_raf`, `real_s2_nikon_d3_nef`, `real_s2_nikon_z30_nef`) benchmarked directly against `LibRaw 0.22.1` in the 4-family RAW table below, plus 10 M19 `CC0-1.0` `raw.pixls.us` fixtures across Canon CR3 (`real_s2_canon_r6_cr3`, `real_s2_canon_m50_craw_cr3`, `real_s2_canon_r6m2_craw_dp_cr3`), Olympus/OM System ORF (`real_s2_olympus_em1m2_orf`, `real_s2_om_system_om1_orf`), Panasonic RW2 (`real_s2_panasonic_lx7_rw2`, `real_s2_panasonic_gh5s_rw2`, `real_s2_panasonic_s9_rw2`), and Fujifilm RAF (`real_s3_fuji_gfx50s_raf`, `real_s2_fuji_xs10_lossy_raf`), keeping `H1–H11` `image-rs-0.25` baselines unchanged. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` but omitted from the oracle-gated decode table because in-workspace `libimg` JXL is probe-only (decode/encode lives outside the workspace in `plugins/libimg-plugin-jxl`), `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate (leaving no independent in-workspace reference oracle for `ffmpeg`'s `libjxl`).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261228T043252Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 81 executed, 3 skipped, 76 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.085 ± 0.006 | 0.075 ± 0.006 | 0.103 ± 0.003 | 0.114 ± 0.006 | 15.12 ± 0.39 | 108.44 ± 3.78 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 1.77 ± 0.04 | 1.55 ± 0.05 | 1.94 ± 0.05 | 2.18 ± 0.18 | 24.10 ± 0.41 | 95.11 ± 1.62 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 2.77 ± 0.11 | 2.43 ± 0.05 | 3.23 ± 0.10 | 3.13 ± 0.11 | 27.54 ± 0.29 | 103.43 ± 2.89 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 32.20 ± 0.58 | 28.85 ± 0.56 | 37.11 ± 0.97 | 36.68 ± 0.73 | 135.15 ± 4.84 | 228.14 ± 6.30 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 18.86 ± 0.32 | 16.96 ± 0.29 | 29.78 ± 1.58 | 29.86 ± 1.51 | 76.98 ± 2.66 | 183.33 ± 5.99 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 7.85 ± 0.33 | 6.29 ± 0.35 | 11.14 ± 0.44 | 10.58 ± 0.15 | 46.18 ± 5.79 | 137.54 ± 9.66 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 12.80 ± 0.56 | 8.22 ± 0.25 | 14.64 ± 0.44 | 15.80 ± 0.47 | 78.53 ± 4.35 | 140.42 ± 2.18 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 23.06 ± 0.34 | 18.26 ± 0.44 | 41.97 ± 1.67 | 38.88 ± 1.15 | 94.52 ± 2.21\* | 177.93 ± 3.77 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 23.61 ± 1.11 | 17.56 ± 0.63 | 55.35 ± 6.58 | 47.80 ± 1.88 | 92.27 ± 2.39 | 200.00 ± 6.32 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.304 ± 0.009 | 0.264 ± 0.023 | 0.584 ± 0.012 | 0.566 ± 0.011 | 18.14 ± 0.94 | 100.94 ± 7.83 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 14.58 ± 0.55 | 11.58 ± 0.31 | 20.92 ± 0.82 | 20.46 ± 0.67 | 50.57 ± 1.44 | 163.82 ± 4.15 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 5.17 ± 0.26 | 2.60 ± 0.08 | — | 4.95 ± 0.34 | 48.15 ± 1.77 | 100.31 ± 1.10 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 13.62 ± 0.19 | 9.02 ± 0.79 | — | 153.02 ± 3.95 | 417.27 ± 19.16\* | 149.01 ± 7.49\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 14.97 ± 0.23 | 12.86 ± 1.91 | — | 105.12 ± 2.24 | 360.56 ± 19.43\* | 147.08 ± 7.99\* |

Across the 11 paired `image-rs-0.25` assets (within-stratum `src_mp_s` ratios from unrounded `median_ns`), `libimg-native-simd` wins **11/11** at `1.25–3.15×` (`1.749×` geomean), and scalar `forbid(unsafe_code)` `libimg-safe` wins **11/11** at `1.10–2.34×` (`1.438×` geomean, all 11/11 with non-overlapping MAD bands for both variants; including `real_s1_flower_q85_420_jpg` at `1.14×` safe / `1.78×` SIMD against `zune-jpeg`'s default `x86` SIMD; against `libimg-bench-ref`, safe wins 11/11 and SIMD wins 11/11 at `1.428×` safe and `1.737×` SIMD geomean). Both `libimg-safe` and `libimg-native-simd` use lower peak RSS (`VmHWM`) than `image-rs-0.25` on all 7/7 paired S1 assets (`13.6–30.0 MiB` safe and `12.7–30.0 MiB` SIMD vs. `15.2–79.6 MiB` `image-rs-0.25`, e.g. `real_s1_goldengate_exr` `30.0`/`30.0` vs. `79.6 MiB`, `real_s1_red_brick_exr` `28.9`/`28.3` vs. `65.9 MiB`, `real_s1_red_brick_16bit_png` `21.1`/`21.0` vs. `33.1 MiB`, `real_s1_flower_png` `24.2`/`23.6` vs. `32.4 MiB`, `real_s1_flower_q85_420_jpg` `19.4`/`20.6` vs. `30.1 MiB`). In the synthetic `ci_fast_libimg_m3_codecs_v1` and `ci_fast_libimg_m4_codecs_v1` suites (GIF, TIFF, WebP, ICO, BMP, HDR, TGA), `libimg-safe` wins **7/7** vs. `image-rs-0.25` (`1.02–3.81×`, `2.274×` geomean; `syn_s0_uialpha_ico` `1.02×` overlaps within MAD). In `ci_fast_libimg_streaming_v1` (`run-20261228T044025Z`, `warmup = 1`, `n = 5`), the in-place 12 KiB Q20 `AffineRgb8Lut` (with exact-`f32` fallback and 16-pixel flat-run fast path) completes `syn_s3_gradient_png` in `563.61 ± 5.58 ms` (`VmHWM` `12.2 MiB`, `peak_live` `3.49 MiB`) and `syn_s4_checker_png` in `257.77 ± 6.75 ms` (`VmHWM` `11.8 MiB`, `peak_live` `3.34 MiB`; here `alloc_count = 0`, so `peak_live` reports `vm_hwm - rss_baseline` from the isolated worker child, including file-backed `.text` page-fault and baseline RSS jitter). In `ci_fast_libimg_opchain_pipeline_v1` (`run-20261228T043732Z`, `warmup = 2`, `n = 10`), `libimg-safe` at `t1` uses the fused sequential span/LUT path and reaches `15.32 ± 0.19 ms` (`VmHWM` `27.5 MiB`, `peak_live` `12.72 MiB`) on `syn_s2_noise_png` and `3.45 ± 0.12 ms` (`VmHWM` `12.3 MiB`, `peak_live` `3.83 MiB`) on `syn_s1_uialpha_png`, beating `t4` (`24.64 ± 1.65 ms`, `peak_live` `43.83 MiB`, and `4.32 ± 0.12 ms`, `peak_live` `7.83 MiB`) because custom `RayonExecutor` stays on the full-frame `f32` path. In `ci_fast_libimg_wgpu_v1` (`run-20261228T044112Z`, Lavapipe `llvmpipe`, `warmup = 2`, `n = 7`, `load1` `83.7–86.0`), lazy `OnceLock` pipeline compilation records `t_cold_init` at `176.95 ms` and `VmHWM` at `88.6` / `99.7` / `183.4 MiB` across `syn_s0_checker_png` / `syn_s1_uialpha_png` / `syn_s2_noise_png` with 12 built-in WGSL shaders. On `real_s0_paris_avif`, `libimg-native-simd` reaches `2.60 ± 0.08 ms` (`1.98×` vs. `libimg-safe` at `5.17 ± 0.26 ms`, `1.90×` vs. `libimg-bench-ref` at `4.95 ± 0.34 ms`, which calls scalar `libimg::decode_avif` for AVIF determinism checks). \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM, `libimg-safe`, and `libimg-native-simd` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches with `max_abs_err <= 3.28e-07`, `libimg-native-simd` `<= 2.98e-07`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261228T043504Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 36/36 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 5.82 ± 0.31 | 3.71 ± 0.13 | 11.93 ± 0.65 | 12.24 ± 0.83 | 115.99 ± 15.21 | 114.42 ± 3.14 |
| `real_s1_red_brick_jpg` (504×504) | 19.82 ± 1.71 | 15.77 ± 0.59 | 41.59 ± 3.90 | 43.89 ± 3.44 | 258.93 ± 23.85 | 144.74 ± 6.38 |
| `real_s1_red_brick_16bit_png` (504×504) | 40.57 ± 2.55 | 33.18 ± 0.12 | 91.85 ± 15.70 | 79.86 ± 5.09 | 324.27 ± 42.06 | 224.27 ± 6.57 |
| `real_s1_libwebp_lossless_webp` (960×190) | 22.96 ± 0.53 | 19.24 ± 1.54 | 43.94 ± 3.95 | 45.97 ± 3.97 | 252.04 ± 23.16 | 184.10 ± 3.97 |
| `real_s1_flower_q85_420_jpg` (960×640) | 47.73 ± 6.77 | 28.45 ± 0.66 | 87.63 ± 5.15 | 124.84 ± 20.42 | 567.16 ± 41.90 | 165.48 ± 8.49 |
| `real_s1_flower_png` (960×640) | 61.97 ± 3.85 | 43.14 ± 2.20 | 168.05 ± 18.30 | 194.50 ± 23.46 | 616.63 ± 46.54 | 292.40 ± 7.93 |

Both `libimg` variants win **6/6** pipelines vs. `image-rs-0.25` via `ImgContext::pipeline` (leading-crop folding and bounded row-ring streaming of `[Pointwise?, SeparableBlur?, SeparableResize?]` in `f32` without full-frame `f32` intermediates): `libimg-safe` reaches `1.84–2.71×` (`2.128×` geomean) and `libimg-native-simd` reaches `2.28–3.90×` (`2.938×` geomean; `1.381×` vs. `libimg-safe`), with lower peak RSS on all 6/6 assets (`VmHWM` `11.7–26.4 MiB` safe and `11.9–26.1 MiB` SIMD vs. `18.5–112.2 MiB` `image-rs-0.25`, e.g. `26.4`/`26.1` vs. `112.2 MiB` on `real_s1_flower_png`). `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `85.80 ms` startup median leaves `79.68 ms` on `real_s1_flower_q85_420_jpg` (from unrounded medians; still including warm-cache file read and temp-file write) vs. `47.73 ms` (`libimg-safe`) and `28.45 ms` (`libimg-native-simd`).

**RAW / DNG** ([`ci_fast_libimg_raw.toml`](configs/bench/suites/ci_fast_libimg_raw.toml) `run-20261228T043245Z` [`warmup = 2`, `n = 15`, 3/3 valid], [`ci_fast_libimg_raw_dng.toml`](configs/bench/suites/ci_fast_libimg_raw_dng.toml) `run-20261228T043248Z` [`warmup = 1`, `n = 10`, 4/4 valid], and the two real DNGs from `run-20261228T043252Z` [`warmup = 2`, `n = 15`]; `H9` `n = 2` `PASS`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `libimg-raw-cleanroom` | `libimg-bench-ref` | `VmHWM` safe / SIMD (MiB) | Oracle (safe / SIMD) |
|---|---:|---:|---:|---:|---:|---|
| `syn_s1_raw_bayer` (Bayer u8→u16, 512×512) | 0.056 ± 0.002 | — | 0.051 ± 0.003 | 0.010 ± 0.000 | 10.2 / — | `Class1` 0 mm |
| `syn_s1_apsc_dng` (DNG 14-bit LJPEG, 256×256) | 0.304 ± 0.005 | 0.206 ± 0.007 | 0.363 ± 0.014 | 5.223 ± 0.228 | 11.9 / 11.9 | `Class3` ΔE00 max `4.75e-05` / `4.25e-05` |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 13.62 ± 0.19 | 9.02 ± 0.79 | — | 153.02 ± 3.95 | 46.7 / 46.5 | `Class2` max `1.79e-07` / `1.79e-07` |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 14.97 ± 0.23 | 12.86 ± 1.91 | — | 105.12 ± 2.24 | 36.7 / 36.1 | `Class2` max `3.28e-07` / `2.98e-07` |

Streaming `decode_and_develop_dng` emits 16 B/px linear `RGBA_F32` (5×5 Malvar-He-Cutler demosaic) using a 5-row ring buffer and 256-pixel (`4 KiB`) tiled output scratch (`peak_live` `34.9`/`34.9 MiB` for a `32.2 MiB` `real_s1_sigma_fp_dng` output; `26.4`/`26.1 MiB` for a `24.0 MiB` `real_s1_canon_5d3_dng` output). On `syn_s1_raw_bayer`, `libimg-bench-ref` is a plain `u8` copy, whereas `libimg-safe` and `libimg-raw-cleanroom` widen the 8-bit fixture to `Unpacked16Le` and invoke `unpack_raw_bayer`. On `syn_s1_apsc_dng`, `libimg-raw-cleanroom` also stats `configs/cameras` and its cached `.toml` entries per call to validate its cached `CameraRegistry` signature before calling scalar `decode_and_develop_dng`. See the host C and 4-family camera RAW tables below for `LibRaw 0.22.1` comparisons.

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261228T043657Z`, `warmup = 2`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 0.891 ± 0.054 | 1.99 ± 0.06 | 4.36 ± 0.17 | 4.67 ± 0.27 | 2.23× | 4.90× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 6.50 ± 0.48 | 9.77 ± 0.30 | 21.38 ± 0.74 | 32.76 ± 1.68 | 1.50× | 3.29× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 40.36 ± 2.05 | 68.89 ± 3.44 | 159.18 ± 9.68 | 169.40 ± 4.79 | 1.71× | 3.94× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.64 ± 0.10 | 4.13 ± 0.30 | 25.52 ± 1.83 | 33.85 ± 0.62 | 2.52× | 15.57× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, both variants beat `image-rs-0.25` on **4/4** and `libimg-native-simd` beats `libimg-safe` on **4/4** (`1.50–2.52×`, `1.950×` geomean): `libimg-native-simd` achieves `5.608×` geomean vs. `image-rs-0.25`, and `libimg-safe` reaches `2.877×` vs. `image-rs-0.25`. The 128-pixel `x`-tiled, tap-outer AVX2/SSE4.2 `convolve_v_row_rgba_f32` keeps `syn_s0_gradient_ppm` at `0.891 ± 0.054 ms` SIMD vs. `1.99 ± 0.06 ms` safe (`2.23×`), and fused bounded row-ring execution holds `syn_s2_noise_png` `VmHWM` at `29.0 MiB` (SIMD) and `27.9 MiB` (safe) vs. `85.5 MiB` (`image-rs-0.25`). **Cross-architecture `libimg-simd` coverage:** across all 67 dispatched kernels (plus 7 `has_hw_*` queries), `x86_64` covers **67/67**, `aarch64` covers **67/67** (66 runtime-detected NEON + 1 runtime-detected ARMv8 `crc` for `crc32_update`, plus additive runtime-detected ARMv8.2 `dotprod` [`adler32_update`] and `fp16` [EXR `f16↔f32` and DWA 8×8 IDCT] tiers and 4-wide / 128 B-cacheline unrolling with baseline NEON fallback intact, all 7 `has_hw_*` wired; parity-tested under `qemu-aarch64` 11.1.4 and inspected via `rustc -C target-cpu=apple-m2 --emit=asm`, not benchmarked on native ARM hardware here), and `wasm32` under compile-time `target_feature = "simd128"` covers **40/67** (`libimg-wasm` itself stays `#![forbid(unsafe_code)]` and does not depend on `libimg-simd`).

**Host C/SIMD Specialist Pareto Comparison** (black-box 1T in-memory harness outside the repo at `fc8cd0eb3d83`, zero C-FFI dependencies in `libimg` or `libimg-bench`; `gcc 15.2.0 -O3`, one fresh process and one directly linked `.so` per row, reused output buffer on PNG/JPEG/WebP/EXR/AVIF, `OMP_NUM_THREADS=1`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, `load1` `40.5–44.8`; `libimg-safe` and `libimg-native-simd` columns come verbatim from the `data/benchmarks.sqlite` runs above, where `full_real_cc0_decode_v1` ran at `load1` `55.1–58.0` and `syn_s1_apsc_dng` used `n = 10` at `load1` `54.9`):

| Asset | Host C library (mode) | Host C (ms) | `libimg-safe` (ms) | `libimg-native-simd` (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 0.171 ± 0.003 | 0.085 ± 0.006 | 0.075 ± 0.006 | 2.02× | 2.27× | 2.9 / 10.8 / 10.5 |
| `real_s0_wesaturate_photo_png` | `libpng` 1.6.59 (CRC) | 3.70 ± 0.08 | 1.77 ± 0.04 | 1.55 ± 0.05 | 2.09× | 2.38× | 4.0 / 11.3 / 11.5 |
| `real_s0_wesaturate_alpha_png` | `libpng` 1.6.59 (CRC) | 5.71 ± 0.07 | 2.77 ± 0.11 | 2.43 ± 0.05 | 2.06× | 2.34× | 4.2 / 11.3 / 11.6 |
| `real_s1_flower_png` | `libpng` 1.6.59 (CRC) | 60.63 ± 0.82 | 32.20 ± 0.58 | 28.85 ± 0.56 | 1.88× | 2.10× | 16.9 / 24.2 / 23.6 |
| `real_s1_red_brick_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 38.74 ± 0.18 | 18.86 ± 0.32 | 16.96 ± 0.29 | 2.05× | 2.28× | 14.3 / 21.1 / 21.0 |
| `real_s1_red_brick_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 8.04 ± 0.06 | 7.85 ± 0.33 | 6.29 ± 0.35 | 1.02× | 1.28× | 6.3 / 13.6 / 13.6 |
| `real_s1_flower_q85_420_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 10.58 ± 0.21 | 12.80 ± 0.56 | 8.22 ± 0.25 | 0.83× | 1.29× | 13.0 / 19.4 / 20.6 |
| `real_s1_goldengate_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 29.28 ± 1.09 | 23.06 ± 0.34 | 18.26 ± 0.44 | 1.27× | 1.60× | 21.0 / 30.0 / 30.0 |
| `real_s1_red_brick_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 20.20 ± 0.29 | 23.61 ± 1.11 | 17.56 ± 0.63 | 0.86× | 1.15× | 19.5 / 28.9 / 28.3 |
| `real_s0_libwebp_lossy_webp` | `libwebp` 1.6.0 (RGB8) | 0.328 ± 0.009 | 0.304 ± 0.009 | 0.264 ± 0.023 | 1.08× | 1.24× | 3.0 / 9.8 / 10.7 |
| `real_s1_libwebp_lossless_webp` | `libwebp` 1.6.0 (RGB8) | 19.08 ± 0.96 | 14.58 ± 0.55 | 11.58 ± 0.31 | 1.31× | 1.65× | 10.0 / 14.5 / 12.7 |
| `real_s0_paris_avif` | `libavif` 1.4.2 + `dav1d` 1.5.4 (RGB8) | 1.90 ± 0.06 | 5.17 ± 0.26 | 2.60 ± 0.08 | 0.37× | 0.73× | 8.8 / 12.0 / 11.0 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 95.50 ± 2.81 | 13.62 ± 0.19 | 9.02 ± 0.79 | 7.01× | 10.58× | 40.8 / 46.7 / 46.5 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 236.88 ± 9.35 | 13.62 ± 0.19 | 9.02 ± 0.79 | 17.39× | 26.25× | 41.5 / 46.7 / 46.5 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 100.54 ± 4.34 | 14.97 ± 0.23 | 12.86 ± 1.91 | 6.72× | 7.82× | 31.2 / 36.7 / 36.1 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 181.48 ± 9.15 | 14.97 ± 0.23 | 12.86 ± 1.91 | 12.13× | 14.12× | 32.0 / 36.7 / 36.1 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 4.25 ± 0.19 | 0.304 ± 0.005 | 0.206 ± 0.007 | 13.97× | 20.62× | 7.3 / 11.9 / 11.9 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 7.71 ± 0.40 | 0.304 ± 0.005 | 0.206 ± 0.007 | 25.34× | 37.40× | 14.1 / 11.9 / 11.9 |

**4-Family Real Camera RAW vs. `LibRaw` 0.22.1** (standalone black-box in-memory binaries outside the repo at `fc8cd0eb3d83`, run back-to-back per asset across all 8 locked `CC0-1.0` `raw.pixls.us` RAW/DNG fixtures; one fresh process per row, `OMP_NUM_THREADS=1`, `warmup = 1`, `n = 7`, `min_sample_ms = 50`, `load1` `40.5–81.1`; `LibRaw` `unpack` and `q0`/`q3` are 1T, `libimg` `8T` uses `RayonExecutor::new(8)` for mosaic unpack; `libimg` develop calls `ImgContext::decode_bytes` emitting 16 B/px `RGBA_F32` [Malvar-He-Cutler for Bayer, `XTransDirectional` for X-Trans] vs. `LibRaw` 6 B/px `RGB_U16` [linear sRGB, camera WB, `no_auto_bright`]):

| Asset (family, decoded dims) | `LibRaw` unpack | `libimg` unpack safe / SIMD / 8T (ms) | Unpack SIMD / 8T vs. C | `LibRaw` `q0` / `q3` (ms) | `libimg` develop safe / SIMD (ms) | Dev SIMD vs. `q0` / `q3` |
|---|---:|---:|---:|---:|---:|---:|
| `real_s2_sony_a7s_arw` (Sony ARW2 14b, 2816×1872) | 31.63 ± 1.11 | 17.27 ± 0.16 / 3.70 ± 0.21 / 3.45 ± 0.18 | 8.54× / 9.16× | 203.34 ± 4.39 / 493.17 ± 13.47 | 45.73 ± 1.00 / 23.03 ± 0.48 | 8.83× / 21.42× |
| `real_s2_sony_a7m4_arw` (Sony ARW4 LJPEG 14b, 5120×3584) | 342.58 ± 11.34 | 142.21 ± 1.72 / 160.65 ± 9.30 / 35.23 ± 1.69 | 2.13× / 9.72× | 855.13 ± 26.18 / 1775.72 ± 67.73 | 278.60 ± 49.21 / 273.98 ± 58.75 | 3.12× / 6.48× |
| `real_s1_sigma_fp_dng` (DNG 12b, 1936×1090) | 22.83 ± 0.60 | 1.36 ± 0.03 / 1.31 ± 0.06 / 1.49 ± 0.04 | 17.39× / 15.30× | 91.98 ± 1.38 / 211.48 ± 1.81 | 12.60 ± 0.20 / 7.89 ± 0.22 | 11.65× / 26.79× |
| `real_s1_canon_5d3_dng` (DNG LJPEG 14b, 1920×818) | 35.13 ± 0.46 | 7.42 ± 0.10 / 7.27 ± 0.27 / 7.28 ± 0.31 | 4.83× / 4.83× | 87.11 ± 1.79 / 174.74 ± 3.44 | 14.32 ± 0.24 / 12.25 ± 0.46 | 7.11× / 14.27× |
| `real_s2_fuji_xt2_raf` (Fuji RAF X-Trans 14b, 6000×4000†) | 1240.31 ± 21.27 | 1187.75 ± 10.67 / 1167.16 ± 32.07 / 227.29 ± 6.39 | 1.06× / 5.46× | 2037.51 ± 22.64 / 18091.65 ± 290.97 | 4298.06 ± 276.41 / 2118.39 ± 99.56 | 0.96× / 8.54× |
| `real_s2_fuji_xs10_raf` (Fuji RAF X-Trans 14b, 6240×4160†) | 1299.48 ± 14.25 | 1281.37 ± 32.01 / 1284.12 ± 26.47 / 331.97 ± 7.44 | 1.01× / 3.91× | 2173.45 ± 30.87 / 19093.22 ± 458.09 | 4722.54 ± 154.65 / 3063.81 ± 140.72 | 0.71× / 6.23× |
| `real_s2_nikon_d3_nef` (Nikon NEF 34713 14b, 4288×2844) | 232.47 ± 8.11 | 61.27 ± 1.91 / 62.63 ± 1.91 / 60.00 ± 1.58 | 3.71× / 3.87× | 699.02 ± 71.01 / 1433.49 ± 106.12 | 118.10 ± 1.30 / 97.37 ± 0.71 | 7.18× / 14.72× |
| `real_s2_nikon_z30_nef` (Nikon NEF 34713 14b, 5600×3728) | 400.89 ± 10.06 | 126.94 ± 8.65 / 134.90 ± 13.63 / 125.92 ± 3.84 | 2.97× / 3.18× | 1119.57 ± 31.36 / 2248.40 ± 41.21 | 244.23 ± 46.79 / 309.33 ± 83.72 | 3.62× / 7.27× |

Across the 8 locked `CC0-1.0` RAW/DNG fixtures, `libimg` leads `LibRaw` 0.22.1 on **8/8** 1T unpack medians (`1.01–16.84×` safe [`2.859×` geomean], `1.01–17.39×` SIMD [`3.407×` geomean], with `real_s2_fuji_xs10_raf` overlapping MAD at 1T; `3.18–15.30×` 8T vs. 1T `LibRaw` [`6.024×` geomean], where multi-tile/multi-strip `sony_a7m4` [70 tiles] and `fuji_xt2`/`fuji_xs10` [8/9 strips] scale strongly while single-strip `sony_a7s`/`dng`/`nef` stay 1T-bound), **6/8** vs. `q0` develop (`0.71–11.65×` SIMD, `3.766×` geomean; `real_s2_fuji_xt2_raf` overlaps MAD and `real_s2_fuji_xs10_raf` trails `q0` while running `XTransDirectional` as `load1` rose from `61.1` to `77.9`), and **8/8** vs. `q3` develop (`4.04–16.78×` safe [`8.481×` geomean], `6.23–26.79×` SIMD [`11.483×` geomean]). All 8/8 unpacked mosaics are **bit-exact** (`0` mismatches) against `LibRaw` 0.22.1 `raw_image` (6/6 direct FNV-1a64 match; †Fujifilm RAF applies the validated RAF sensor crop — `6000×4000` at `(top=21, left=16)` of `6048×4038` on X-T2 and `6240×4160` at `(top=13, left=6)` of `6384×4182` on X-S10 — both `0` mismatches against the matching `LibRaw` `raw_image` window), `safe`/`SIMD`/`8T` unpack hashes are identical on 8/8, both X-Trans develops are bit-exact between `safe` and `SIMD` (the 4 Bayer ARW/NEF develops agree within `4.77e-07` `f32` from FMA rounding), and all 6/6 locked ARW/RAF/NEF files round-trip losslessly through `arw_to_dng` / `raf_to_dng` / `nef_to_dng` → `decode_dng` (`mosaic`, `cfa_pattern`, `xtrans_pattern`, and `black_level` preserved; `5.6–34.1 MiB` DNGs). Note shared-host jitter on un-cherry-picked `real_s2_nikon_z30_nef` develop (`safe` `244.23 ± 46.79` vs. `SIMD` `309.33 ± 83.72 ms`, overlapping MAD, `min` `193.83` vs. `224.31 ms`) and `real_s2_sony_a7m4_arw` 1T unpack (`min` `138.69` safe vs. `147.80 ms` SIMD); 6 additional unlocked `CC0-1.0` `raw.pixls.us` files were also validated against `LibRaw` 0.22.1 during M18 (13/14 bit-exact totaling `178,769,952 px`, plus Sony DSC-RX0 `15,578,368 px` bit-exact after clamping `3,326` saturated highlights where `LibRaw` emits `16404..=16500 > max=16383`; all 13 color `as_shot_neutral` values [mono Leica DNG is `None`] and all 14 `black_level` values agree, with D2H/D3 `None` matching `LibRaw` `0` and `sigma_fp` keeping exact rational `255.86133` vs. `LibRaw` integer `255`).

**Zlib-only (`libimg_io::deflate` vs. `libdeflate` 1.25)** (concatenated PNG `IDAT` streams, reused decompressor + preallocated exact output buffer on both sides, standalone binaries run back-to-back per stream, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, 6/6 FNV-1a64 output hashes identical; `libimg-io` safe leads on **6/6** medians at `1.02–2.41×` [`1.282×` geomean] and SIMD leads on **6/6** at `1.03–1.75×` [`1.226×` geomean], with `real_s0_wesaturate_alpha_png` and `real_s1_flower_png` overlapping `libdeflate`'s MAD band for both variants):

| PNG `IDAT` stream (raw bytes) | `libdeflate` 1.25 (ms) | `libimg-io` safe (ms) | `libimg-io` SIMD (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (24,640) | 0.061 ± 0.001 | 0.048 ± 0.002 | 0.047 ± 0.004 | 1.28× | 1.30× | 2.1 / 2.4 / 2.5 |
| `real_s0_wesaturate_photo_png` (750,500) | 1.27 ± 0.01 | 1.17 ± 0.02 | 1.11 ± 0.04 | 1.09× | 1.15× | 3.1 / 3.6 / 3.5 |
| `real_s0_wesaturate_alpha_png` (1,000,500) | 1.78 ± 0.03 | 1.74 ± 0.07 | 1.69 ± 0.06 | 1.02× | 1.05× | 3.4 / 3.8 / 3.8 |
| `real_s1_flower_png` (10,289,160) | 19.30 ± 0.71 | 18.60 ± 0.68 | 18.69 ± 0.33 | 1.04× | 1.03× | 15.9 / 16.4 / 16.4 |
| `real_s1_red_brick_16bit_png` (6,292,480) | 16.97 ± 0.10 | 13.70 ± 0.13 | 14.13 ± 0.51 | 1.24× | 1.20× | 13.3 / 13.6 / 13.5 |
| `syn_s2_noise_png` (6,221,880) | 15.18 ± 0.22 | 6.29 ± 0.54 | 8.66 ± 0.49 | 2.41× | 1.75× | 13.8 / 14.2 / 14.4 |

Host C caveats (`safe / C` and `SIMD / C` are `C_median_ns / libimg_median_ns`; `> 1.00×` means `libimg` is faster): exact host packages are `libpng16-16t64 1.6.59-1` (linked to `zlib1g 1:1.3.dfsg+really1.3.2-4`), `libdeflate0 1.25-1`, `libjpeg62-turbo 1:3.1.3-4` (`JDCT_ISLOW`, `JCS_RGB`, fancy upsampling, 8-row `jpeg_read_scanlines`), `libwebp7 1.6.0-0.1`, `libopenexr-3-4-33 3.4.16+ds-1+build28`, `libavif16 1.4.2-1` (`maxThreads = 1`, `AVIF_CODEC_CHOICE_DAV1D`, default `libyuv` YUV→RGB into a reused buffer), `libdav1d7 1.5.4-1` (`n_threads = 1`; raw OBU-only YUV on `real_s0_paris_avif` is `1.89 ± 0.05 ms`, `VmHWM` `4.5 MiB`), and `libraw25 0.22.1-1` (linear sRGB, camera WB, `no_auto_bright`, 16-bit; `q2` PPG is `96.24 ± 2.57` / `90.78 ± 5.06` / `3.90 ± 0.14 ms` and `unpack`-only is `24.85 ± 0.56` / `37.26 ± 2.54` / `0.825 ± 0.022 ms` on `sigma_fp` / `canon_5d3` / `apsc_dng`). FNV-1a64 output hashes match bit-for-bit on all 6/6 zlib streams, all 5/5 `libpng` decodes, `libwebp` lossless VP8L, and `OpenEXRCore` lossless tiled PIZ `RGB_F32` (`real_s1_goldengate_exr`), and `libimg-safe` vs. `libimg-native-simd` are bit-exact on all 12/12 non-DNG assets (the 3 DNGs agree within `2.39e-7` `f32`, max `2.38e-07`, due to FMA rounding). Output formats differ where noted: `OpenEXRCore` emits 12 B/px `RGB_F32` and `LibRaw` emits 6 B/px `RGB_U16` (bilinear/PPG/AHD), whereas `libimg` emits 16 B/px `RGBA_F32` (Malvar-He-Cutler for DNG) and runs full `B1–B10` preflight. `VmHWM` for the image-decode C binaries reflects tiny single-`.so` executables (pre-load `VmRSS` `1.8–6.2 MiB`), whereas `libimg-safe`/`libimg-native-simd` `VmHWM` comes from the isolated all-in-one `libimg-bench worker` child (~`8–9 MiB` baseline before input/output; compare the standalone zlib-only rows above, where `VmHWM` is within `0.2–0.6 MiB`, and in zlib decompression `libimg-io/simd` accelerates only Adler-32 so `safe` and `SIMD` overlap within MAD on 4/6 streams). Because the image-decode C harness ran sequentially after the SQLite sweep (not interleaved, and at **lower** shared-host `load1` `40.5–44.8` vs. `55.1–58.0`), treat cross-run ratios alongside their MADs and load — in particular `real_s1_red_brick_jpg` safe `1.02×` (overlapping MAD). In this single un-cherry-picked pass, `libimg-native-simd` leads on **17/18** image-decode rows (17/18 with non-overlapping MAD bands; trailing on `real_s0_paris_avif` (`0.73×`)) and **6/6** zlib streams, and scalar `libimg-safe` leads on **15/18** image-decode rows (14/18 with non-overlapping MAD bands; trailing on `real_s1_flower_q85_420_jpg` (`0.83×`), `real_s1_red_brick_exr` (`0.86×`), `real_s0_paris_avif` (`0.37×`)) and **6/6** zlib streams (on `real_s0_paris_avif`, `min` `1.77` C vs. `2.38 ms` SIMD).

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261228T044122Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `87,722 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 484,421 | 181,240 | 168,278 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 712,617 | 269,264 | 247,242 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 719,166 | 270,833 | 248,686 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 2,621,719 | 992,284 | 885,300 | uncapped |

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
