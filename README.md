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

**7-family camera RAW & DNG 1.4–1.6 (M18–M19):** Deep clean-room coverage across **DNG 1.4–1.6** (`SampleFormat = 3` `16`/`24`/`32`-bit IEEE float + shared SIMD TIFF `Predictor` `2`/`3`, 1-ch/3-ch `LinearRaw` `34892`, 6×6 X-Trans CFA + `[1, 1]`/`[6, 6]` `BlackLevelRepeatDim`, `MaskedAreas` / `DefaultCrop` / `AsShotWhiteXY` / `ProfileToneCurve`, parallel `decode_dng_any*`, `encode_dng_payload`), **Sony ARW** (`SR2SubIFD` cipher/MakerNote metadata, `0x7010` 14-bit `SonyToneCurve`, SIMD ARW2, tiled 4-component 2×2 Bayer-quad LJPEG-92, seekable ROI, `arw_to_dng`), **Fujifilm RAF** (`RAFCompression = 2` `0x4953` lossless 6×6 X-Trans & 2×2 Bayer plus 4-slot near-lossless `RAFCompression = 3` X-Trans, `0xF00A` 36-entry black level, SIMD/parallel `XTransDirectional` demosaic, seekable ROI, `raf_to_dng`), **Nikon NEF** (tiled/stripped seekable ROI, parallel DPCM, headerless 14-bit lossless `Compression = 34713`, `CropHiSpeed`/`CropArea`/`LensInfo`/`ContrastCurve` MakerNote tags, `nef_to_dng`), **Canon CR3** (CRX v1/v2 lossless and lossy C-RAW with 3-level LeGall 5/3 IDWT & v2 adaptive QP map, DualPixel multi-frame `decode_cr3_frame_source`, seekable tile ROI, `CMT1`–`CMT4`/`CTMD` metadata, `cr3_to_dng`), **Olympus / OM System ORF** (`IIRO`/`MMOR`/`IIRS` interlaced 12-bit MSB and compressed 12/14-bit ORF, seekable strip ROI, `OLYMP`/`OLYMPUS` v3/`OM SYSTEM` v4 MakerNotes, `orf_to_dng`), and **Panasonic RW2** (`RawFormat` `1`/`4`/`5`/`6`/`7`/`8` incl. rotated V4/V5, V6, and 2D-tiled V8 Huffman + 2×2 DPCM, seekable ROI, `rw2_to_dng`), validated bit-exact against black-box `LibRaw 0.22.1` on all 18 locked `CC0-1.0` `raw.pixls.us` fixtures (19/19 shots incl. DualPixel frame 1; 67/67 `x86_64` & `aarch64` `libimg-simd` kernels).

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
- **Runtime Codec Plugins & Tier-2 IPC ([`plugins/`](plugins/README.md)):** Register in-process `#![forbid(unsafe_code)]` `CodecPlugin` implementations or process-isolated `SubprocessCodecPlugin` executables (`LIPC` v1 length-prefixed `stdin`/`stdout` framing, mandatory SPDX `license` in `PluginManifest`, `PluginLimits` clamped to `ResourceBudget`, kill-on-drop timeout enforcement — no `dlopen`) on `ImgContext`. Includes two standalone, zero-dependency `MIT OR Apache-2.0` plugins outside workspace `Cargo.toml` / `Cargo.lock`: the reference [`plugins/libimg-plugin-example`](plugins/libimg-plugin-example/Cargo.toml) and the Tier-2 JPEG XL plugin [`plugins/libimg-plugin-jxl`](plugins/libimg-plugin-jxl/Cargo.toml) (pure-Rust `Probe`/`Preflight` for bare `0xFF 0x0A` and ISOBMFF `JXL ` `jxlc`/`jxlp`, plus a bounded `djxl`/`cjxl` `Decode`/`Encode` bridge supporting PAM/PFM (`f32` Gray/RGB) and ICC/EXIF preservation, registered via `libimg::plugin::register_jxl_plugin`).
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

# Procure all corpus slices (ci_fast and adversarial are 100% offline/synthetic; full fetches 32 public URLs)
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

### Pareto-Frontier Comparative Snapshot (M19)

Recorded in `data/benchmarks.sqlite` at commit `c93289c149a6` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, `threads = 1`, `seed = 20261227`, unpinned `cpu_pinning = "none"` on a shared host with 1-min load average `24.2–73.8`; all 18 unfiltered suites recorded sequentially and appended with zero re-runs — the 16 core suites plus `ci_fast_libimg_smartraw` and `full_real_cc0_raw_families`, 16 with `inner_threads_n = [1]` and `ci_fast_libimg_opchain_pipeline` / `ci_fast_libimg_masks_ablation` at their declared `[1, 4]` — 279 new trials, 274 `valid_for_ranking`, 4 skipped, 182 total runs / 2,666 trials / 2,350 leaderboard rows / 261 safety rows; `full_real_cc0_smartraw.toml` is kept intact for GPUs with `>= 384 MB` (`366.2 MiB`) storage-buffer bindings and reported standalone below because host Mesa Lavapipe caps `max_storage_buffer_binding_size` at `128 MiB`). Values are **median ± MAD (ms)**; see the [live dashboard](https://libimg.github.io/libimg/bench/) for full distributions, RSS, and all 11/11 passing `H1–H11` gates (`--baseline image-rs-0.25`: isolated M19-only `11/11` `PASS` with `0 FAIL`, `0 INSUFFICIENT_DATA`, and no prior-run carryover, `H1` `n = 37` geomean `2.091×`, `forbid_unsafe` `1.910×` [`n = 22`], `isolated_simd_asm` `2.386×` [`n = 15`], `H6` `n = 4`, `H9` `n = 10`; cumulative `11/11` `PASS`, `H1` `n = 360` geomean `1.762×`, `forbid_unsafe` `1.508×` [`n = 250`], `isolated_simd_asm` `2.511×` [`n = 110`], `H6` `n = 34`, `H9` `n = 26`).

- **Methodology (in-process vs. subprocess CLI):** `libimg-safe` (`forbid(unsafe_code)` scalar CPU, SIMD off), `libimg-native-simd` (opt-in `libimg-simd`, runtime-detected AVX2/FMA/F16C/PCLMULQDQ, `isolated_simd_asm`), `image-rs-0.25` (`image` 0.25.10, with `zune-jpeg` 0.5.15's default `x86` feature enabled), and `libimg-bench-ref` run **in-process** over a preloaded `T_mem` slice. `magick-system` (`ImageMagick 7.1.2-34 Q16`, non-HDRI, `MAGICK_THREAD_LIMIT=1`, `OMP_NUM_THREADS=1`, `MAGICK_OCL_DEVICE=OFF`) and `ffmpeg-system` (`ffmpeg 9.1-3`, `-threads 1`, `-filter_threads 1`) run **out-of-process** per invocation, so their wall times include CLI process startup (`magick --version` `8.02 ± 0.28 ms`, `ffmpeg -version` `79.33 ± 2.60 ms`, `warmup = 2`, `n = 15`), warm-cache file read, and writing an uncompressed PPM/PAM/PFM temp file (compare the 64×64 `real_s0_dji_16bit_png` floor below; `ffmpeg`'s `82.35 ms` sits within its `71.61–86.73 ms` startup probe range). On small inputs, CLI latency is dominated by startup overhead rather than codec throughput.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](configs/bench/corpus.lock.toml) locks 68 assets: `ci_fast` (24) and `adversarial` (10) remain 100% offline/synthetic; `full` (34) holds 2 synthetic S3/S4 PNGs plus 32 SHA-256-pinned public `CC0-1.0`, `CC-BY-4.0`, `BSD-2-Clause`, and `BSD-3-Clause` URL assets — including 18 `CC0-1.0` `raw.pixls.us` camera RAW/DNG fixtures across 7 families (2 DNG, 6 M18 Sony ARW / Fujifilm RAF / Nikon NEF, and 10 M19 Canon CR3 / Olympus & OM System ORF / Panasonic RW2 / Fujifilm RAF Bayer & lossy fixtures) benchmarked directly against `LibRaw 0.22.1` in the 7-family RAW table below, keeping `H1–H11` `image-rs-0.25` baselines unchanged. Two `CC0-1.0` JXL conformance assets (`real_s1_bicycles_jxl`, `real_s1_patches_jxl`) are verified by `procure --slice full` and benchmarked separately via `plugins/libimg-plugin-jxl` vs. `djxl` `v0.11.2` below (omitted from the in-workspace oracle-gated decode table because in-workspace `libimg` JXL is probe-only, `image-rs` 0.25 has no JXL decoder, and host `ImageMagick 7.1.2-34` lacks a JXL delegate).

**Decode** ([`full_real_cc0_decode.toml`](configs/bench/suites/full_real_cc0_decode.toml), `run-20261228T120210Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `Class2` oracle `max_abs_err <= 0.04`, `max_rmse <= 0.01`; 81 executed, 3 skipped, 76 `valid_for_ranking`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (PNG RGB16, 64×64) | 0.074 ± 0.001 | 0.075 ± 0.006 | 0.107 ± 0.004 | 0.117 ± 0.010 | 14.15 ± 0.56 | 82.35 ± 2.80 |
| `real_s0_wesaturate_photo_png` (PNG RGB8, 500×500) | 1.77 ± 0.05 | 1.46 ± 0.01 | 1.90 ± 0.04 | 1.88 ± 0.01 | 22.32 ± 0.86 | 94.15 ± 2.05 |
| `real_s0_wesaturate_alpha_png` (PNG RGBA8, 500×500) | 2.59 ± 0.01 | 2.23 ± 0.03 | 3.07 ± 0.03 | 3.14 ± 0.06 | 27.53 ± 0.47 | 93.57 ± 1.29 |
| `real_s1_flower_png` (PNG RGB8, 2268×1512) | 30.26 ± 0.13 | 25.72 ± 0.18 | 40.72 ± 1.82 | 35.68 ± 1.09 | 121.38 ± 2.42 | 222.46 ± 10.72 |
| `real_s1_red_brick_16bit_png` (PNG RGB16, 1024×1024) | 18.57 ± 0.18 | 16.61 ± 0.32 | 28.46 ± 0.94 | 30.64 ± 1.53 | 76.68 ± 2.21 | 168.89 ± 1.70 |
| `real_s1_red_brick_jpg` (JPEG 4:2:0, 1024×1024) | 6.71 ± 0.13 | 5.27 ± 0.04 | 10.72 ± 0.37 | 10.72 ± 0.25 | 43.24 ± 2.84 | 112.05 ± 2.46 |
| `real_s1_flower_q85_420_jpg` (JPEG 4:2:0, 2268×1512) | 10.25 ± 0.32 | 7.02 ± 0.05 | 13.78 ± 0.32 | 13.59 ± 0.11 | 73.29 ± 2.20 | 128.22 ± 3.66 |
| `real_s1_goldengate_exr` (EXR PIZ f16, 1262×860) | 22.56 ± 0.13 | 16.81 ± 0.12 | 38.62 ± 1.12 | 39.43 ± 2.70 | 91.75 ± 3.68\* | 161.35 ± 3.80 |
| `real_s1_red_brick_exr` (EXR DWAA f16, 1024×1024) | 17.78 ± 0.32 | 15.80 ± 0.57 | 35.22 ± 1.47 | 35.51 ± 1.02 | 83.85 ± 3.26 | 176.12 ± 5.98 |
| `real_s0_libwebp_lossy_webp` (WebP VP8, 128×128) | 0.295 ± 0.007 | 0.248 ± 0.007 | 0.527 ± 0.008 | 0.528 ± 0.008 | 14.35 ± 0.49 | 83.87 ± 1.70 |
| `real_s1_libwebp_lossless_webp` (WebP VP8L, 2048×396) | 14.04 ± 0.42 | 11.32 ± 0.31 | 19.47 ± 0.32 | 19.43 ± 0.15 | 48.49 ± 1.73 | 161.50 ± 8.07 |
| `real_s0_paris_avif` (AVIF YUV444, 403×302) | 4.47 ± 0.46 | 1.62 ± 0.01 | — | 4.15 ± 0.11 | 44.13 ± 1.76 | 91.85 ± 1.55 |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 11.20 ± 0.38 | 6.70 ± 0.20 | — | 143.93 ± 9.44 | 389.31 ± 6.46\* | 130.53 ± 8.53\* |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 13.36 ± 0.23 | 11.55 ± 0.35 | — | 112.77 ± 3.48 | 323.80 ± 4.03\* | 133.68 ± 6.71\* |

Across the 11 paired `image-rs-0.25` assets (within-stratum `src_mp_s` ratios from unrounded `median_ns`), `libimg-native-simd` wins **11/11** at `1.30–2.30×` (`1.764×` geomean, 11/11 non-overlapping MAD), and scalar `forbid(unsafe_code)` `libimg-safe` wins **11/11** at `1.07–1.98×` (`1.469×` geomean, 11/11 non-overlapping MAD; including `real_s1_flower_q85_420_jpg` at `1.34×` safe / `1.96×` SIMD against `zune-jpeg`'s default `x86` SIMD; against `libimg-bench-ref`, safe wins 11/11 and SIMD wins 11/11 at `1.477×` safe and `1.773×` SIMD geomean). Both `libimg-safe` and `libimg-native-simd` use lower peak RSS (`VmHWM`) than `image-rs-0.25` on all 7/7 paired S1 assets (`13.3–28.5 MiB` safe and `13.4–28.6 MiB` SIMD vs. `15.3–90.4 MiB` `image-rs-0.25`, e.g. `real_s1_goldengate_exr` `28.5`/`28.6` vs. `90.4 MiB`, `real_s1_red_brick_exr` `27.8`/`27.2` vs. `69.9 MiB`, `real_s1_red_brick_16bit_png` `21.4`/`20.5` vs. `31.5 MiB`, `real_s1_flower_png` `23.1`/`22.8` vs. `32.7 MiB`, `real_s1_flower_q85_420_jpg` `19.1`/`18.8` vs. `28.6 MiB`). In the synthetic `ci_fast_libimg_m3_codecs_v1` and `ci_fast_libimg_m4_codecs_v1` suites (GIF, TIFF, WebP, ICO, BMP, HDR, TGA), `libimg-safe` wins **7/7** vs. `image-rs-0.25` (`1.05–4.05×`, `2.255×` geomean; `syn_s0_uialpha_ico` `1.05×` overlaps within MAD). In `ci_fast_libimg_streaming_v1` (`run-20261228T120840Z`, `warmup = 1`, `n = 5`), the in-place 12 KiB Q20 `AffineRgb8Lut` (with exact-`f32` fallback and 16-pixel flat-run fast path) completes `syn_s3_gradient_png` in `587.60 ± 24.38 ms` (`VmHWM` `11.0 MiB`, `peak_live` `3.15 MiB`) and `syn_s4_checker_png` in `232.39 ± 3.43 ms` (`VmHWM` `10.9 MiB`, `peak_live` `2.88 MiB`; here `alloc_count = 0`, so `peak_live` reports `vm_hwm - rss_baseline` from the isolated worker child, including file-backed `.text` page-fault and baseline RSS jitter). In `ci_fast_libimg_opchain_pipeline_v1` (`run-20261228T120600Z`, `warmup = 2`, `n = 10`), `libimg-safe` at `t1` uses the fused sequential span/LUT path and reaches `14.10 ± 0.74 ms` (`VmHWM` `27.6 MiB`, `peak_live` `13.49 MiB`) on `syn_s2_noise_png` and `3.30 ± 0.09 ms` (`VmHWM` `12.2 MiB`, `peak_live` `4.00 MiB`) on `syn_s1_uialpha_png`, beating `t4` (`22.74 ± 0.45 ms`, `peak_live` `45.21 MiB`, and `3.84 ± 0.20 ms`, `peak_live` `7.96 MiB`) because custom `RayonExecutor` stays on the full-frame `f32` path. In `ci_fast_libimg_wgpu_v1` (`run-20261228T120922Z`, Lavapipe `llvmpipe`, `warmup = 2`, `n = 7`, `load1` `54.1–56.9`), lazy `OnceLock` pipeline compilation (3 eager core + 16 lazy specialized pipelines) records `t_cold_init` at `131.37 ms` and `VmHWM` at `90.0` / `101.2` / `185.9 MiB` across `syn_s0_checker_png` / `syn_s1_uialpha_png` / `syn_s2_noise_png` with 19 built-in WGSL shaders. On `real_s0_paris_avif`, `libimg-native-simd` reaches `1.62 ± 0.01 ms` (`2.76×` vs. `libimg-safe` at `4.47 ± 0.46 ms`, `2.56×` vs. `libimg-bench-ref` at `4.15 ± 0.11 ms`, which calls scalar `libimg::decode_avif` for AVIF determinism checks). \*Recorded with `fidelity_passed = false` and `valid_for_ranking = false` (excluded from leaderboard ranking): non-HDRI `ImageMagick` Q16 clamps super-white `GoldenGate.exr` values (peak `685.5`) to `[0, 1]` (`max_abs_err = 684.5`, `rmse = 0.9611`; `ffmpeg` via `zscale`→PFM, `libimg-safe`, and `libimg-native-simd` are bit-exact), and `magick`/`ffmpeg` DNG outputs diverge from the `libimg-bench-ref` linear `f64` DNG develop pipeline (`max_abs_err = 0.386–0.736`, `rmse = 0.0099–0.0351`) due to differing demosaic/white-balance/color-matrix processing (`libimg-safe` matches with `max_abs_err <= 3.28e-07`, `libimg-native-simd` `<= 2.98e-07`). `—` indicates unsupported format skipped by the runner.

**Pipeline** ([`full_real_cc0_pipeline.toml`](configs/bench/suites/full_real_cc0_pipeline.toml), `run-20261228T120407Z`, `warmup = 2`, `n = 15` interleaved timed runs, `comparison_mode = "task_equivalent"`, `decode → crop(16,16,1920,1280 clamped) → blur(σ=1.5) → resize(0.5× bilinear/triangle) → sink`, `Class4` oracle `min_ssim = 0.98`, `min_psnr = 32.0`, `max_rmse = 0.025`; 36/36 `valid_for_ranking`):

| Asset (output dims) | `libimg-safe` | `libimg-native-simd` | `image-rs-0.25` | `libimg-bench-ref` | `magick-system` (CLI) | `ffmpeg-system` (CLI) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_wesaturate_alpha_png` (242×242) | 5.12 ± 0.07 | 3.43 ± 0.02 | 9.67 ± 0.25 | 10.19 ± 0.38 | 95.65 ± 1.90 | 106.35 ± 1.98 |
| `real_s1_red_brick_jpg` (504×504) | 17.21 ± 0.76 | 10.67 ± 0.14 | 35.09 ± 3.23 | 33.23 ± 1.58 | 212.98 ± 3.60 | 123.68 ± 2.35 |
| `real_s1_red_brick_16bit_png` (504×504) | 28.98 ± 0.23 | 23.37 ± 0.23 | 51.29 ± 1.27 | 49.07 ± 1.19 | 249.90 ± 5.00 | 200.88 ± 8.17 |
| `real_s1_libwebp_lossless_webp` (960×190) | 20.99 ± 0.38 | 15.37 ± 0.23 | 36.48 ± 1.90 | 34.51 ± 0.35 | 175.41 ± 3.56 | 171.50 ± 3.31 |
| `real_s1_flower_q85_420_jpg` (960×640) | 36.14 ± 1.61 | 22.59 ± 0.94 | 78.50 ± 1.91 | 78.67 ± 2.07 | 473.55 ± 5.74 | 155.47 ± 3.28 |
| `real_s1_flower_png` (960×640) | 56.18 ± 0.64 | 43.71 ± 2.04 | 100.07 ± 2.07 | 100.91 ± 1.44 | 522.21 ± 14.41 | 264.79 ± 2.25 |

Both `libimg` variants win **6/6** pipelines vs. `image-rs-0.25` via `ImgContext::pipeline` (leading-crop folding and bounded row-ring streaming of `[Pointwise?, SeparableBlur?, SeparableResize?]` in `f32` without full-frame `f32` intermediates): `libimg-safe` reaches `1.74–2.17×` (`1.892×` geomean) and `libimg-native-simd` reaches `2.19–3.48×` (`2.696×` geomean; `1.425×` vs. `libimg-safe`), with lower peak RSS on all 6/6 assets (`VmHWM` `11.5–25.5 MiB` safe and `11.4–25.8 MiB` SIMD vs. `17.7–112.2 MiB` `image-rs-0.25`, e.g. `25.5`/`25.8` vs. `112.2 MiB` on `real_s1_flower_png`). `ffmpeg`'s `gblur=steps=3` runs in 8/16-bit planar RGB with native SIMD; subtracting its `79.33 ms` startup median leaves `76.14 ms` on `real_s1_flower_q85_420_jpg` (from unrounded medians; still including warm-cache file read and temp-file write) vs. `36.14 ms` (`libimg-safe`) and `22.59 ms` (`libimg-native-simd`).

**RAW / DNG** ([`ci_fast_libimg_raw.toml`](configs/bench/suites/ci_fast_libimg_raw.toml) `run-20261228T120203Z` [`warmup = 2`, `n = 15`, 3/3 valid], [`ci_fast_libimg_raw_dng.toml`](configs/bench/suites/ci_fast_libimg_raw_dng.toml) `run-20261228T120206Z` [`warmup = 1`, `n = 10`, 4/4 valid], and the two real DNGs from `run-20261228T120210Z` [`warmup = 2`, `n = 15`]; together with [`full_real_cc0_raw_families.toml`](configs/bench/suites/full_real_cc0_raw_families.toml) `run-20261228T120935Z` [`warmup = 1`, `n = 5`, 32/32 valid across 8 fixtures / 7 families, `load1` `54.6–68.3`], isolated `H9` `n = 10` `PASS`):

| Asset (format, dims) | `libimg-safe` | `libimg-native-simd` | `libimg-raw-cleanroom` | `libimg-bench-ref` | `VmHWM` safe / SIMD (MiB) | Oracle (safe / SIMD) |
|---|---:|---:|---:|---:|---:|---|
| `syn_s1_raw_bayer` (Bayer u8→u16, 512×512) | 0.054 ± 0.003 | — | 0.051 ± 0.002 | 0.009 ± 0.000 | 9.3 / — | `Class1` 0 mm |
| `syn_s1_apsc_dng` (DNG 14-bit LJPEG, 256×256) | 0.305 ± 0.012 | 0.185 ± 0.001 | 0.328 ± 0.003 | 4.609 ± 0.096 | 11.5 / 11.3 | `Class3` ΔE00 max `4.75e-05` / `4.25e-05` |
| `real_s1_sigma_fp_dng` (DNG 12-bit, 1936×1090) | 11.20 ± 0.38 | 6.70 ± 0.20 | — | 143.93 ± 9.44 | 44.8 / 46.4 | `Class2` max `1.79e-07` / `1.79e-07` |
| `real_s1_canon_5d3_dng` (DNG 14-bit LJPEG, 1920×818) | 13.36 ± 0.23 | 11.55 ± 0.35 | — | 112.77 ± 3.48 | 35.9 / 36.3 | `Class2` max `3.28e-07` / `2.98e-07` |

Streaming `decode_and_develop_dng` emits 16 B/px linear `RGBA_F32` (5×5 Malvar-He-Cutler demosaic) using a 5-row ring buffer and 256-pixel (`4 KiB`) tiled output scratch (`peak_live` `33.5`/`35.1 MiB` for a `32.2 MiB` `real_s1_sigma_fp_dng` output; `26.1`/`26.8 MiB` for a `24.0 MiB` `real_s1_canon_5d3_dng` output). On `syn_s1_raw_bayer`, `libimg-bench-ref` is a plain `u8` copy, whereas `libimg-safe` and `libimg-raw-cleanroom` widen the 8-bit fixture to `Unpacked16Le` and invoke `unpack_raw_bayer`. On `syn_s1_apsc_dng`, `libimg-raw-cleanroom` also stats `configs/cameras` and its cached `.toml` entries per call to validate its cached `CameraRegistry` signature before calling scalar `decode_and_develop_dng`. In `full_real_cc0_raw_families_v1` (`run-20261228T120935Z`), all 32/32 trials (`libimg-safe`, `libimg-native-simd`, `libimg-raw-cleanroom`, `libimg-bench-ref` across DNG/ARW/RAF/NEF/CR3/ORF/RW2) pass `Class2` with `max_abs_err <= 4.77e-07` (recorded at rising `load1` `54.6–68.3`, so individual rows such as `real_s2_sony_a7s_arw` safe `45.35 ± 0.45` vs. SIMD `61.05 ± 2.45 ms` and `real_s2_canon_r6_cr3` ref `190.96 ± 1.69` vs. SIMD `271.95 ± 1.03 ms` reflect un-cherry-picked shared-host contention). See the host C and 7-family camera RAW tables below for `LibRaw 0.22.1` comparisons.

**Paired SIMD (`libimg-native-simd` vs. `libimg-safe`)** ([`ci_fast_libimg_simd_paired.toml`](configs/bench/suites/ci_fast_libimg_simd_paired.toml), `run-20261228T120530Z`, `warmup = 2`, `n = 7` interleaved timed runs, `comparison_mode = "kernel_equivalent"`, `decode → opchain (6-op pointwise) → blur(σ=4.0) → sink`, `Class2` oracle `max_lsb = 1.01`, `max_rmse = 0.002`; 16/16 `valid_for_ranking`):

| Asset (format, dims) | `libimg-native-simd` | `libimg-safe` | `image-rs-0.25` | `libimg-bench-ref` | SIMD / safe | SIMD / `image-rs` |
|---|---:|---:|---:|---:|---:|---:|
| `syn_s0_gradient_ppm` (PPM RGB8, 256×256) | 1.000 ± 0.025 | 1.77 ± 0.07 | 4.06 ± 0.09 | 4.26 ± 0.02 | 1.77× | 4.06× |
| `syn_s1_uialpha_png` (PNG RGBA8, 512×512) | 4.45 ± 0.07 | 8.04 ± 0.15 | 16.55 ± 0.38 | 18.23 ± 0.29 | 1.81× | 3.72× |
| `syn_s2_noise_png` (PNG RGB8, 1920×1080) | 33.23 ± 1.35 | 60.64 ± 0.67 | 144.23 ± 8.50 | 134.94 ± 1.95 | 1.82× | 4.34× |
| `syn_strip_65536x2_ppm` (PPM RGB8, 65536×2) | 1.57 ± 0.01 | 3.21 ± 0.04 | 21.43 ± 0.83 | 24.69 ± 2.03 | 2.05× | 13.68× |

Speedup columns are within-stratum `src_mp_s` ratios from `libimg-bench report` (computed from unrounded `median_ns`). Across the 4 assets, both variants beat `image-rs-0.25` on **4/4** and `libimg-native-simd` beats `libimg-safe` on **4/4** (`1.77–2.05×`, `1.860×` geomean): `libimg-native-simd` achieves `5.472×` geomean vs. `image-rs-0.25`, and `libimg-safe` reaches `2.942×` vs. `image-rs-0.25`. The 128-pixel `x`-tiled, tap-outer AVX2/SSE4.2 `convolve_v_row_rgba_f32` keeps `syn_s0_gradient_ppm` at `1.000 ± 0.025 ms` SIMD vs. `1.77 ± 0.07 ms` safe (`1.77×`), and fused bounded row-ring execution holds `syn_s2_noise_png` `VmHWM` at `28.2 MiB` (SIMD) and `28.2 MiB` (safe) vs. `84.8 MiB` (`image-rs-0.25`). **Cross-architecture `libimg-simd` coverage:** across all 67 dispatched kernels (plus 7 `has_hw_*` queries), `x86_64` covers **67/67**, `aarch64` covers **67/67** (66 runtime-detected NEON + 1 runtime-detected ARMv8 `crc` for `crc32_update`, plus additive runtime-detected ARMv8.2 `dotprod` [`adler32_update`] and `fp16` [EXR `f16↔f32` and DWA 8×8 IDCT] tiers and 4-wide / 128 B-cacheline unrolling with baseline NEON fallback intact, all 7 `has_hw_*` wired; parity-tested under `qemu-aarch64` 11.1.4 and inspected via `rustc -C target-cpu=apple-m2`, not benchmarked on native ARM hardware here), and `wasm32` under compile-time `target_feature = "simd128"` covers **40/67** (`libimg-wasm` itself stays `#![forbid(unsafe_code)]` and does not depend on `libimg-simd`).

**Host C/SIMD Specialist Pareto Comparison** (black-box 1T in-memory harness outside the repo at `c93289c149a6`, zero C-FFI dependencies in `libimg` or `libimg-bench`; `gcc 15.2.0 -O3`, one fresh process and one directly linked `.so` per row, reused output buffer on PNG/JPEG/WebP/EXR/AVIF, `OMP_NUM_THREADS=1`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, `load1` `63.8–73.8`; `libimg-safe` and `libimg-native-simd` columns come verbatim from the `data/benchmarks.sqlite` runs above, where `full_real_cc0_decode_v1` ran at `load1` `24.2–31.6` and `syn_s1_apsc_dng` used `n = 10` at `load1` `31.6–33.3`; see same-load back-to-back standalone disclosure in the caveats below):

| Asset | Host C library (mode) | Host C (ms) | `libimg-safe` (ms) | `libimg-native-simd` (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 0.173 ± 0.006 | 0.074 ± 0.001 | 0.075 ± 0.006 | 2.35× | 2.30× | 2.9 / 9.8 / 10.3 |
| `real_s0_wesaturate_photo_png` | `libpng` 1.6.59 (CRC) | 3.71 ± 0.07 | 1.77 ± 0.05 | 1.46 ± 0.01 | 2.10× | 2.54× | 4.0 / 10.5 / 11.3 |
| `real_s0_wesaturate_alpha_png` | `libpng` 1.6.59 (CRC) | 5.73 ± 0.08 | 2.59 ± 0.01 | 2.23 ± 0.03 | 2.21× | 2.56× | 4.4 / 10.5 / 10.3 |
| `real_s1_flower_png` | `libpng` 1.6.59 (CRC) | 59.67 ± 0.92 | 30.26 ± 0.13 | 25.72 ± 0.18 | 1.97× | 2.32× | 16.9 / 23.1 / 22.8 |
| `real_s1_red_brick_16bit_png` | `libpng` 1.6.59 (LE, CRC) | 41.88 ± 1.91 | 18.57 ± 0.18 | 16.61 ± 0.32 | 2.25× | 2.52× | 14.2 / 21.4 / 20.5 |
| `real_s1_red_brick_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 8.40 ± 0.12 | 6.71 ± 0.13 | 5.27 ± 0.04 | 1.25× | 1.60× | 6.2 / 13.3 / 13.7 |
| `real_s1_flower_q85_420_jpg` | `libjpeg-turbo` 3.1.3 (`ISLOW`) | 10.29 ± 0.17 | 10.25 ± 0.32 | 7.02 ± 0.05 | 1.00× | 1.47× | 13.0 / 19.1 / 18.8 |
| `real_s1_goldengate_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 29.09 ± 0.59 | 22.56 ± 0.13 | 16.81 ± 0.12 | 1.29× | 1.73× | 20.8 / 28.5 / 28.6 |
| `real_s1_red_brick_exr` | `OpenEXRCore` 3.4.16 (RGB `f32`) | 21.75 ± 1.44 | 17.78 ± 0.32 | 15.80 ± 0.57 | 1.22× | 1.38× | 19.4 / 27.8 / 27.2 |
| `real_s0_libwebp_lossy_webp` | `libwebp` 1.6.0 (RGB8) | 0.359 ± 0.022 | 0.295 ± 0.007 | 0.248 ± 0.007 | 1.22× | 1.44× | 3.0 / 10.1 / 10.4 |
| `real_s1_libwebp_lossless_webp` | `libwebp` 1.6.0 (RGB8) | 19.32 ± 0.52 | 14.04 ± 0.42 | 11.32 ± 0.31 | 1.38× | 1.71× | 9.8 / 13.5 / 13.4 |
| `real_s0_paris_avif` | `libavif` 1.4.2 + `dav1d` 1.5.4 (RGB8) | 1.96 ± 0.06 | 4.47 ± 0.46 | 1.62 ± 0.01 | 0.44× | 1.21× | 8.7 / 11.2 / 11.6 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 96.78 ± 2.58 | 11.20 ± 0.38 | 6.70 ± 0.20 | 8.64× | 14.45× | 41.3 / 44.8 / 46.4 |
| `real_s1_sigma_fp_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 233.21 ± 10.83 | 11.20 ± 0.38 | 6.70 ± 0.20 | 20.82× | 34.82× | 41.5 / 44.8 / 46.4 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 90.81 ± 3.78 | 13.36 ± 0.23 | 11.55 ± 0.35 | 6.79× | 7.86× | 31.8 / 35.9 / 36.3 |
| `real_s1_canon_5d3_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 170.82 ± 2.84 | 13.36 ± 0.23 | 11.55 ± 0.35 | 12.78× | 14.79× | 31.8 / 35.9 / 36.3 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q0` bilinear, `u16`) | 3.75 ± 0.18 | 0.305 ± 0.012 | 0.185 ± 0.001 | 12.30× | 20.28× | 7.2 / 11.5 / 11.3 |
| `syn_s1_apsc_dng` | `LibRaw` 0.22.1 (`q3` AHD, `u16`) | 7.34 ± 0.17 | 0.305 ± 0.012 | 0.185 ± 0.001 | 24.05× | 39.66× | 14.1 / 11.5 / 11.3 |

**7-Family Real Camera RAW vs. `LibRaw` 0.22.1** (standalone black-box in-memory binaries outside the repo at `c93289c149a6`, run back-to-back per asset across all 18 locked `CC0-1.0` `raw.pixls.us` RAW/DNG fixtures; one fresh process per row, `OMP_NUM_THREADS=1`, `warmup = 1`, `n = 5`, `min_sample_ms = 50`, `load1` `24.8–47.5`; `LibRaw` `unpack` and `q0`/`q3` are 1T, `libimg` `8T` uses `RayonExecutor::new(8)` for mosaic unpack; `libimg` develop calls `ImgContext::decode_bytes` emitting 16 B/px `RGBA_F32` [Malvar-He-Cutler for Bayer, `XTransDirectional` for X-Trans] vs. `LibRaw` 6 B/px `RGB_U16` [linear sRGB, camera WB, `no_auto_bright`]):

| Asset (family, decoded dims) | `LibRaw` unpack | `libimg` unpack safe / SIMD / 8T (ms) | Unpack SIMD / 8T vs. C | `LibRaw` `q0` / `q3` (ms) | `libimg` develop safe / SIMD (ms) | Dev SIMD vs. `q0` / `q3` |
|---|---:|---:|---:|---:|---:|---:|
| `real_s1_sigma_fp_dng` (DNG 12b, 1936×1090) | 22.82 ± 0.74 | 1.26 ± 0.01 / 1.48 ± 0.13 / 1.48 ± 0.03 | 15.39× / 15.39× | 94.82 ± 2.13 / 211.68 ± 3.83 | 12.22 ± 0.11 / 7.94 ± 0.18 | 11.95× / 26.67× |
| `real_s1_canon_5d3_dng` (DNG LJPEG 14b, 1920×818) | 34.00 ± 0.75 | 7.02 ± 0.17 / 7.59 ± 0.42 / 7.14 ± 0.07 | 4.48× / 4.76× | 95.87 ± 1.73 / 164.34 ± 1.59 | 14.49 ± 0.45 / 11.19 ± 0.24 | 8.57× / 14.69× |
| `real_s2_sony_a7s_arw` (Sony ARW2 14b, 2816×1872) | 32.53 ± 1.53 | 15.23 ± 0.14 / 3.27 ± 0.05 / 3.07 ± 0.09 | 9.94× / 10.60× | 191.50 ± 1.64 / 494.82 ± 4.38 | 41.00 ± 0.05 / 21.96 ± 0.13 | 8.72× / 22.54× |
| `real_s2_sony_a7m4_arw` (Sony ARW4 LJPEG 14b, 5120×3584) | 323.95 ± 7.82 | 127.95 ± 1.13 / 129.83 ± 1.39 / 40.18 ± 0.72 | 2.50× / 8.06× | 804.11 ± 8.59 / 1607.31 ± 87.95 | 351.77 ± 44.55 / 308.56 ± 89.88 | 2.61× / 5.21× |
| `real_s2_fuji_xt2_raf` (Fuji RAF X-Trans 14b, 6000×4000†) | 1182.73 ± 15.26 | 1071.55 ± 25.84 / 1090.53 ± 16.72 / 168.94 ± 11.82 | 1.08× / 7.00× | 1998.03 ± 4.33 / 17183.78 ± 181.78 | 4034.22 ± 31.78 / 1959.74 ± 58.40 | 1.02× / 8.77× |
| `real_s2_fuji_xs10_raf` (Fuji RAF X-Trans 14b, 6240×4160†) | 1312.42 ± 29.86 | 1188.12 ± 2.52 / 1205.06 ± 7.85 / 334.39 ± 15.55 | 1.09× / 3.92× | 2182.41 ± 43.47 / 18507.45 ± 140.20 | 4255.38 ± 30.71 / 2114.53 ± 56.62 | 1.03× / 8.75× |
| `real_s3_fuji_gfx50s_raf` (Fuji RAF Bayer 14b, 8256×6192†) | 2284.51 ± 26.02 | 1859.48 ± 15.68 / 1847.40 ± 17.07 / 522.90 ± 64.54 | 1.24× / 4.37× | 4006.27 ± 16.62 / 6730.58 ± 55.16 | 2068.66 ± 18.09 / 1929.05 ± 48.66 | 2.08× / 3.49× |
| `real_s2_fuji_xs10_lossy_raf` (Fuji RAF3 lossy 14b, 6240×4160†) | 1516.20 ± 14.57 | 1325.55 ± 13.44 / 1305.04 ± 9.26 / 347.35 ± 17.11 | 1.16× / 4.37× | 2453.08 ± 4.68 / 18758.07 ± 63.52 | 4415.08 ± 94.62 / 2222.92 ± 22.46 | 1.10× / 8.44× |
| `real_s2_nikon_d3_nef` (Nikon NEF 34713 14b, 4288×2844) | 228.26 ± 0.64 | 49.84 ± 0.10 / 54.81 ± 1.06 / 53.79 ± 1.06 | 4.16× / 4.24× | 624.69 ± 11.47 / 1271.62 ± 1.82 | 113.41 ± 1.72 / 95.51 ± 1.05 | 6.54× / 13.31× |
| `real_s2_nikon_z30_nef` (Nikon NEF 34713 14b, 5600×3728) | 413.54 ± 11.82 | 92.92 ± 1.01 / 104.30 ± 3.98 / 118.79 ± 1.76 | 3.96× / 3.48× | 1113.51 ± 44.59 / 2290.50 ± 35.37 | 251.10 ± 50.80 / 160.18 ± 1.38 | 6.95× / 14.30× |
| `real_s2_canon_r6_cr3` (Canon CR3 lossless 14b, 3408×2272†) | 97.09 ± 1.83 | 153.96 ± 1.52 / 182.60 ± 9.77 / 53.06 ± 3.01 | 0.53× / 1.83× | 337.71 ± 5.28 / 754.72 ± 9.98 | 240.79 ± 30.67 / 247.83 ± 35.01 | 1.36× / 3.05× |
| `real_s2_canon_m50_craw_cr3` (Canon C-RAW v1 14b, 6000×4000†) | 301.10 ± 3.27 | 486.77 ± 5.91 / 479.60 ± 4.36 / 130.74 ± 1.59 | 0.63× / 2.30× | 1193.33 ± 61.16 / 2640.40 ± 24.40 | 728.92 ± 81.23 / 772.16 ± 64.03 | 1.55× / 3.42× |
| `real_s2_canon_r6m2_craw_dp_cr3` (Canon C-RAW v2 DP 14b, 3744×2496†) | 133.02 ± 3.95 | 184.19 ± 12.50 / 200.80 ± 3.75 / 93.70 ± 4.16 | 0.66× / 1.42× | 503.07 ± 45.92 / 923.29 ± 18.60 | 240.55 ± 10.46 / 290.28 ± 8.83 | 1.73× / 3.18× |
| `real_s2_olympus_em1m2_orf` (Olympus ORF 12b, 5240×3912) | 424.42 ± 6.76 | 328.32 ± 2.92 / 302.71 ± 14.10 / 292.63 ± 3.17 | 1.40× / 1.45× | 1090.78 ± 5.49 / 2212.28 ± 63.12 | 389.35 ± 9.11 / 398.23 ± 22.09 | 2.74× / 5.56× |
| `real_s2_om_system_om1_orf` (OM System ORF 12b, 5220×3912) | 601.93 ± 10.17 | 371.49 ± 4.75 / 381.10 ± 4.25 / 368.09 ± 3.17 | 1.58× / 1.64× | 1470.99 ± 50.52 / 2382.00 ± 21.38 | 508.46 ± 35.12 / 582.29 ± 77.73 | 2.53× / 4.09× |
| `real_s2_panasonic_lx7_rw2` (Panasonic RW2 V4 12b, 2736×2736†) | 61.40 ± 1.68 | 36.44 ± 0.14 / 37.28 ± 0.63 / 11.92 ± 0.22 | 1.65× / 5.15× | 359.72 ± 2.68 / 797.78 ± 14.03 | 73.68 ± 0.94 / 135.19 ± 7.14 | 2.66× / 5.90× |
| `real_s2_panasonic_gh5s_rw2` (Panasonic RW2 V5 14b, 2752×2752†) | 18.22 ± 1.00 | 12.72 ± 1.31 / 15.27 ± 1.34 / 9.94 ± 1.16 | 1.19× / 1.83× | 278.02 ± 5.46 / 711.70 ± 13.60 | 51.97 ± 0.05 / 40.21 ± 0.24 | 6.91× / 17.70× |
| `real_s2_panasonic_s9_rw2` (Panasonic RW2 V8 12b, 6000×4000†) | 336.62 ± 0.98 | 162.08 ± 4.82 / 162.63 ± 2.16 / 144.79 ± 1.13 | 2.07× / 2.32× | 1381.23 ± 108.33 / 2784.44 ± 87.33 | 294.67 ± 18.66 / 290.44 ± 24.09 | 4.76× / 9.59× |

Across all 18 locked `CC0-1.0` RAW/DNG fixtures, `libimg` leads `LibRaw` 0.22.1 on **15/18** 1T SIMD unpack medians (`0.53–15.39×`, `1.891×` geomean; trailing on `real_s2_canon_r6_cr3` `0.53×`, `real_s2_canon_m50_craw_cr3` `0.63×`, `real_s2_canon_r6m2_craw_dp_cr3` `0.66×`; safe **15/18**, `0.62–18.09×`, `1.822×` geomean), **18/18** 8T unpack vs. 1T `LibRaw` (`1.42–15.39×`, `3.677×` geomean), **18/18** vs. `q0` develop (`1.02–11.95×` SIMD, `3.063×` geomean; `real_s2_fuji_xt2_raf`, `real_s2_fuji_xs10_raf` overlapping MAD), and **18/18** vs. `q3` develop (`3.13–17.32×` safe [`6.526×` geomean], `3.05–26.67×` SIMD [`7.916×` geomean]). All **19/19** locked unpacked shots (18 primary frames plus `real_s2_canon_r6m2_craw_dp_cr3` DualPixel frame 1 via `decode_cr3_frame_source`, `317,824,000 px` total) are **bit-exact** (`0` mismatches) against `LibRaw` 0.22.1 `raw_image` (8 direct full-frame matches, 11 exact sensor-crop window matches; †validated sensor-crop windows: `real_s2_fuji_xt2_raf` `6000×4000` at `(21,16)` of `6048×4038`, `real_s2_fuji_xs10_raf` `6240×4160` at `(13,6)` of `6384×4182`, `real_s3_fuji_gfx50s_raf` `8256×6192` at `(8,12)` of `9216×6210`, `real_s2_fuji_xs10_lossy_raf` `6240×4160` at `(13,6)` of `6384×4182`, `real_s2_canon_r6_cr3` `3408×2272` at `(108,156)` of `3584×2386`, `real_s2_canon_m50_craw_cr3` `6000×4000` at `(48,276)` of `6288×4056`, `real_s2_canon_r6m2_craw_dp_cr3` `3744×2496` at `(108,180)` of `3936×2612` [both frames], `real_s2_panasonic_lx7_rw2` `2736×2736` at `(8,8)` of `2800×2752`, `real_s2_panasonic_gh5s_rw2` `2752×2752` at `(8,12)` of `2808×2768`, `real_s2_panasonic_s9_rw2` `6000×4000` at `(8,8)` of `6016×4016`), `safe`/`SIMD`/`8T` unpack hashes are identical on 18/18, 3/18 develops are bit-exact between `safe` and `SIMD` (the remaining 15 agree within `4.77e-07` `f32` from FMA rounding), and all **16/16** locked non-DNG files round-trip losslessly through `{arw,raf,nef,cr3,orf,rw2}_to_dng` → `decode_dng` (`mosaic`, `cfa_pattern`, `xtrans_pattern`, and `black_level` preserved; `5.6–49.7 MiB` DNGs). Note un-cherry-picked shared-host jitter on individual `safe` vs. `SIMD` develop rows such as `real_s2_panasonic_lx7_rw2` (`73.68 ± 0.94` safe vs. `135.19 ± 7.14 ms` SIMD, vs. `59.16 ± 0.44 ms` SIMD in `run-20261228T120935Z`). Broader `CC0-1.0` `raw.pixls.us` black-box validation (including unlocked fixtures) also passed during M19 Wave 1 (24 files / **26/26** shots bit-exact, `431,656,656 px`, including 2 DualPixel frame-1 shots, 24/24 ROI and `*_to_dng`) and M18 (14 files: 13/14 bit-exact totaling `178,769,952 px`, plus Sony DSC-RX0 `15,578,368 px` bit-exact after clamping `3,326` saturated highlights where `LibRaw` emits `16404..=16500 > max=16383`).

**SmartRAW CPU vs. GPU-Resident `libimg-wgpu` (Lavapipe)** (`llvmpipe (LLVM 21.1.8, 256 bits)`, Vulkan `Software` adapter, `GpuTuning` `wg = [8, 8]`, `Staged`, zero intermediate CPU readbacks; note Lavapipe executes compute shaders across host worker threads whereas CPU `develop_raw_with_simd` runs at `t1`). In SQLite [`ci_fast_libimg_smartraw.toml`](configs/bench/suites/ci_fast_libimg_smartraw.toml) (`run-20261228T120932Z`, `syn_s1_apsc_dng` 256×256, `HighlightSafe`, `warmup = 1`, `n = 5`, 4/4 valid, `H6` `PASS`), `libimg-wgpu` records distinct `t_e2e_host_pageable` `15.00 ms`, `t_e2e_host_pinned` `15.32 ms` (`PinnedStagingRing`), `t_kernel_pipelined` `12.08 ms`, and `t_chain_k` `14.32 ms` (outer wall `30.79 ± 1.51 ms` covering decode + both pageable and pinned runs; `vram_peak` `5,505,744 B`, `d2h` `1,048,576 B`, `VmHWM` `111.8 MiB`, `max_abs_err = 7.15e-07`) vs. `libimg-safe` `40.72 ± 0.34 ms`, `libimg-native-simd` `38.16 ± 1.05 ms`, and `libimg-bench-ref` `36.32 ± 0.73 ms`. Standalone at `c93289c149a6` (`warmup = 1`, `n = 5`, `load1` `36.8–54.5`), all **40/40** preset runs (8 locked 7-family CC0 RAWs × 5 `SmartRawPreset`s, `510×510` phase-aligned center crop, `XTransBilinear` on X-Trans) pass with `readback_count = 1` and `0` leaked VRAM bytes:

| Preset (`n = 8` fixtures, 510×510) | Worst `max_abs_err` | Worst `mean_abs_err` | Med CPU SIMD `t1` (ms) | Med Lavapipe (ms) | Peak VRAM (B) |
|---|---:|---:|---:|---:|---:|
| `neutral` | `1.25e-06` | `2.00e-08` | 155.96 | 22.67 | 9,364,144 |
| `highlight_safe` | `1.31e-06` | `4.05e-08` | 186.83 | 33.48 | 13,525,920 |
| `high_iso_filmic` | `3.28e-07` | `1.10e-08` | 200.48 | 24.19 | 9,364,208 |
| `flat_log` | `1.79e-07` | `5.00e-09` | 129.79 | 21.36 | 9,364,096 |
| `vivid` | `1.79e-06` | `2.73e-08` | 177.67 | 21.99 | 9,364,144 |

Full-frame [`full_real_cc0_smartraw.toml`](configs/bench/suites/full_real_cc0_smartraw.toml) assets (`HighlightSafe`, standalone `warmup = 1`, `n = 5`, `readback_count = 1`, `0` leaked VRAM bytes on all 4/7 assets fitting Mesa Lavapipe's `128 MiB` single-buffer `max_storage_buffer_binding_size`; the remaining 3/7 — `real_s2_fuji_xt2_raf` `6000×4000` [`366.2 MiB` `RGBA_F32`], `real_s2_nikon_d3_nef` `4288×2844` [`186.1 MiB` `RGBA_F32`], `real_s2_olympus_em1m2_orf` `5240×3912` [`312.8 MiB` `RGBA_F32`] — are rejected cleanly pre-allocation by `WgpuBackend::plan_graph` on Lavapipe and target Metal/discrete GPUs):

| Asset (dims) | CPU SIMD `t1` (ms) | Lavapipe pageable (ms) | Lavapipe pinned (ms) | Kernel (ms) | Peak VRAM (MiB) | `max_abs_err` |
|---|---:|---:|---:|---:|---:|---:|
| `real_s1_sigma_fp_dng` (1936×1090) | 1521.42 ± 31.00 | 220.73 ± 3.47 | 262.71 ± 13.51 | 166.73 ± 1.91 | 144.9 | `1.31e-06` |
| `real_s2_sony_a7s_arw` (2816×1872) | 3794.89 ± 63.61 | 612.22 ± 13.89 | 572.98 ± 7.78 | 378.43 ± 4.22 | 362.0 | `8.64e-07` |
| `real_s2_canon_r6_cr3` (3408×2272) | 5659.88 ± 97.01 | 899.42 ± 16.27 | 834.73 ± 11.44 | 565.81 ± 1.79 | 531.7 | `6.56e-07` |
| `real_s2_panasonic_lx7_rw2` (2736×2736) | 5427.29 ± 67.70 | 913.19 ± 12.33 | 859.42 ± 17.98 | 541.41 ± 7.46 | 514.0 | `7.45e-07` |

**Zlib-only (`libimg_io::deflate` vs. `libdeflate` 1.25)** (concatenated PNG `IDAT` streams, reused decompressor + preallocated exact output buffer on both sides, standalone binaries run back-to-back per stream, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, 6/6 FNV-1a64 output hashes identical; `libimg-io` safe leads on **6/6** medians at `1.04–2.56×` [`1.308×` geomean] and SIMD leads on **6/6** at `1.04–2.58×` [`1.323×` geomean], with `real_s1_flower_png` (safe) overlapping `libdeflate`'s MAD band):

| PNG `IDAT` stream (raw bytes) | `libdeflate` 1.25 (ms) | `libimg-io` safe (ms) | `libimg-io` SIMD (ms) | safe / C | SIMD / C | `VmHWM` C / safe / SIMD (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `real_s0_dji_16bit_png` (24,640) | 0.062 ± 0.001 | 0.048 ± 0.004 | 0.046 ± 0.002 | 1.30× | 1.36× | 2.1 / 2.6 / 2.5 |
| `real_s0_wesaturate_photo_png` (750,500) | 1.29 ± 0.01 | 1.11 ± 0.03 | 1.13 ± 0.03 | 1.17× | 1.14× | 3.2 / 3.6 / 3.6 |
| `real_s0_wesaturate_alpha_png` (1,000,500) | 1.77 ± 0.04 | 1.70 ± 0.01 | 1.68 ± 0.02 | 1.04× | 1.05× | 3.4 / 3.8 / 3.8 |
| `real_s1_flower_png` (10,289,160) | 18.66 ± 0.25 | 18.00 ± 0.46 | 17.86 ± 0.36 | 1.04× | 1.04× | 16.0 / 16.5 / 16.4 |
| `real_s1_red_brick_16bit_png` (6,292,480) | 17.01 ± 0.19 | 14.15 ± 0.18 | 13.88 ± 0.38 | 1.20× | 1.23× | 13.2 / 13.6 / 13.7 |
| `syn_s2_noise_png` (6,221,880) | 15.05 ± 0.10 | 5.88 ± 0.14 | 5.85 ± 0.27 | 2.56× | 2.58× | 14.0 / 14.4 / 14.3 |

**Tier-2 JPEG XL Plugin (`libimg-plugin-jxl` vs. `djxl`/`cjxl` `v0.11.2`)** (standalone `LIPC` v1 subprocess bridge registered via `libimg::plugin::register_jxl_plugin` vs. direct `libjxl-tools 0.11.2-5.1+build2` CLI over PAM in `/tmp`, `load1` `53.1–55.4`; decode `warmup = 2`, `n = 15`; lossless `-d 0` encode `warmup = 1`, `n = 7`; plugin wall time includes spawning `libimg-plugin-jxl`, pure-Rust `B8` preflight, private temp-dir PAM staging, `LIPC` v1 framing, and the `djxl`/`cjxl` child invocation; on encode, the plugin also preserves embedded PNG `iCCP` ICC profiles on all 3 inputs plus the `24,296 B` `eXIf` payload on `real_s0_wesaturate_photo_png`, whereas the direct `cjxl` baseline reads a metadata-free PAM):

| Asset (op, dims) | Direct CLI (ms) | `libimg-plugin-jxl` (ms) | Plugin − CLI (ms) | Output / Parity |
|---|---:|---:|---:|---|
| `real_s1_bicycles_jxl` (decode, 1024×631) | 77.64 ± 1.88 | 93.96 ± 4.83 | +16.33 | FNV-1a64 exact |
| `real_s1_patches_jxl` (decode, 1600×1096) | 115.64 ± 11.86 | 140.18 ± 16.89 | +24.55 | FNV-1a64 exact, ICC `536 B` |
| `real_s0_dji_16bit_png` (encode `-d 0`, 64×64) | 50.70 ± 5.71 | 52.84 ± 1.15 | +2.14 | `17,147 B` (CLI `16,659 B`), round-trip exact |
| `real_s0_wesaturate_photo_png` (encode `-d 0`, 500×500) | 402.47 ± 9.31 | 427.93 ± 18.03 | +25.46 | `284,944 B` (CLI `259,968 B`), round-trip exact |
| `real_s0_wesaturate_alpha_png` (encode `-d 0`, 500×500) | 509.61 ± 2.98 | 542.69 ± 6.46 | +33.08 | `249,075 B` (CLI `248,446 B`), round-trip exact |

Host C caveats (`safe / C` and `SIMD / C` are `C_median_ns / libimg_median_ns`; `> 1.00×` means `libimg` is faster): exact host packages are `libpng16-16t64 1.6.59-1` (linked to `zlib1g 1:1.3.dfsg+really1.3.2-4`), `libdeflate0 1.25-1`, `libjpeg62-turbo 1:3.1.3-4` (`JDCT_ISLOW`, `JCS_RGB`, fancy upsampling, 8-row `jpeg_read_scanlines`), `libwebp7 1.6.0-0.1`, `libopenexr-3-4-33 3.4.16+ds-1+build28`, `libavif16 1.4.2-1` (`maxThreads = 1`, `AVIF_CODEC_CHOICE_DAV1D`, default `libyuv` YUV→RGB into a reused buffer; fresh decoder per call in the table, reused `avifDecoder` is `1.86 ± 0.02 ms`), `libdav1d7 1.5.4-1` (`n_threads = 1`; raw OBU-only YUV on `real_s0_paris_avif` is `1.87 ± 0.11 ms`, `VmHWM` `4.8 MiB`), and `libraw25 0.22.1-1` (linear sRGB, camera WB, `no_auto_bright`, 16-bit; `q2` PPG is `103.99 ± 4.43` / `93.71 ± 2.56` / `3.92 ± 0.16` `ms` and `unpack`-only is `23.46 ± 0.41` / `35.02 ± 0.83` / `0.878 ± 0.047` `ms` on `sigma_fp` / `canon_5d3` / `apsc_dng`). FNV-1a64 output hashes match bit-for-bit on all 6/6 zlib streams, all 5/5 `libpng` decodes, `libwebp` lossless VP8L, and `OpenEXRCore` lossless tiled PIZ `RGB_F32` (`real_s1_goldengate_exr`), and `libimg-safe` vs. `libimg-native-simd` are bit-exact on all 12/12 non-DNG assets (the 3 DNGs agree within `2.38e-07` `f32` due to FMA rounding). Output formats differ where noted: `OpenEXRCore` emits 12 B/px `RGB_F32` and `LibRaw` emits 6 B/px `RGB_U16` (bilinear/PPG/AHD), whereas `libimg` emits 16 B/px `RGBA_F32` (Malvar-He-Cutler for DNG) and runs full `B1–B10` preflight. `VmHWM` for the image-decode C binaries reflects tiny single-`.so` executables (pre-load `VmRSS` `1.8–6.2 MiB`), whereas `libimg-safe`/`libimg-native-simd` `VmHWM` comes from the isolated all-in-one `libimg-bench worker` child (~`8–9 MiB` baseline before input/output; compare the standalone zlib-only rows above, where `VmHWM` is within `0.4–0.6 MiB`, and in zlib decompression `libimg-io/simd` accelerates only Adler-32 so `safe` and `SIMD` overlap within MAD on 6/6 streams). Because the image-decode C harness ran sequentially after the SQLite sweep (not interleaved, and at **higher** shared-host `load1` `63.8–73.8` vs. `24.2–31.6`), treat cross-run ratios alongside their MADs and load — in particular `real_s1_flower_q85_420_jpg` safe `1.004×` (overlapping MAD). In this single un-cherry-picked pass against the verbatim SQLite columns, `libimg-native-simd` leads on **18/18** image-decode rows (18/18 with non-overlapping MAD bands) and **6/6** zlib streams, and scalar `libimg-safe` leads on **17/18** image-decode rows (16/18 with non-overlapping MAD bands; trailing on `real_s0_paris_avif` (`0.44×`)) and **6/6** zlib streams. In an immediate same-load standalone `ImgContext::decode_bytes` check right after the C harness (`load1` `59.2–64.0`, `warmup = 2`, `n = 15`), `libimg-native-simd` leads on **18/18** (18/18 non-overlapping MAD; `real_s0_paris_avif` `1.69 ± 0.05 ms`, `1.16×` vs. fresh / `1.10×` vs. reused `libavif`+`dav1d`) and `libimg-safe` leads on **16/18** (15/18 non-overlapping MAD; `real_s1_red_brick_exr` `20.15 ± 0.75 ms` [`1.08×`], `real_s1_flower_q85_420_jpg` `10.43 ± 0.55 ms` [`0.99×`]).

**WASM Bundle Sizes (`H7`)** ([`ci_fast_libimg_wasm.toml`](configs/bench/suites/ci_fast_libimg_wasm.toml), `run-20261228T121333Z`, `warmup = 1`, `n = 8`, `Class1` oracle, `--profile wasm-release`, `wasm-bindgen 0.2.130`, `Google Chrome 159.0.8154.112`; 8/8 `valid_for_ranking`, `minimal` has `87,724 B` Brotli q9 headroom):

| Binary | Profile | Tier | Raw (B) | Gzip (B) | Brotli q9 (B) | `H7` Cap |
|---|---|---|---:|---:|---:|---:|
| `libimg-wasm-minimal` | `minimal` | `wasm_simd128` | 484,421 | 181,244 | 168,276 | ≤ 256,000 B |
| `libimg-wasm-web-default` | `web_default` | `wasm_simd128` | 712,617 | 269,272 | 247,257 | ≤ 614,400 B |
| `libimg-wasm-scalar` | `web_default` | `wasm_scalar` | 719,166 | 270,842 | 248,685 | ≤ 614,400 B |
| `libimg-wasm-full-raw-hdr` | `full_raw_hdr` | `wasm_simd128` | 2,727,484 | 1,029,787 | 918,889 | uncapped |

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
