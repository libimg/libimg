# `libimg` Benchmarks

Declarative benchmark commands and the verbatim comparative snapshot recorded in
`data/benchmarks.sqlite`.

- **Live Benchmark Dashboard:** <https://libimg.github.io/libimg/bench/>
- **Benchmark & SQLite Telemetry Spec:** [`specs/benchmarks.md`](../specs/benchmarks.md)
- **API & Testing Guides:** [`docs/api.md`](api.md) · [`docs/testing.md`](testing.md)
- **Repository Overview:** [`README.md`](../README.md)

## Running Benchmarks

The declarative benchmark harness lives in [`crates/libimg-bench`](../crates/libimg-bench/Cargo.toml) (backed by [`crates/libimg-bench-schema`](../crates/libimg-bench-schema/Cargo.toml), [`specs/bench/schema/`](../specs/bench/schema/), and `data/benchmarks.sqlite`). Subcommands: `doctor`, `procure`, `sync`, `run`, `sota`, `ingest`, `report`, `dashboard`, `simulate`, and `worker`.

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

# Run the opt-in stateless M27 AI & wgpu tensor benchmark suite (CPU safe/SIMD/MT + wgpu)
cargo run --release --locked -p libimg-bench --features ai -- \
  ai --profile full --runs 3 --warmup 1 --mt-threads 12 --format both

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

## Unified SOTA Comparative Snapshot (M27)

Recorded in `data/benchmarks.sqlite` at clean code commit `527ada5559f1` on `AMD EPYC 7B13` (Linux `x86_64`, 64C/128T, `rustc 1.93.0`, `--release`, shared host, sequential pinned execution): **16/18** runnable unfiltered declarative `libimg-bench run` suites (the 2 suites referencing `raw.pixls.us` assets — `full_real_cc0_decode` and `full_real_cc0_raw_families` — were skipped; see outage note below) (`--seed 20261230`, `taskset -c 0-15`, `166` new trials, `166` `valid_for_ranking`) plus the unified `libimg-bench sota` run `run-m27-sota-527ada5559f1` (`487` `sota_results` rows across 7 categories, incl. 22 `libimg-bench ai --profile full` rows; `taskset -c 0-7` for `libimg-bench sota`, Lavapipe `llvmpipe`, and Host C/C++ decode/encode & `cwebp`, `taskset -c 0` for RT/DT color science, `taskset -c 0-3` for Chrome V8 `wasm_simd128`, `taskset -c 0-11` for `libimg-bench ai --profile full --mt-threads 12`) — `17` new runs appended with zero modified or deleted historical rows (**`322` total runs**, **`4,220` trials**, **`3,734` leaderboard rows**, **`421` safety rows**, **`3,260` total SOTA rows** preserving M20 `run-m20-sota-0a6db01a3847`, M21 `run-m21-sota-365acf2534a2`, M22 `run-m22-sota-cb2b72597142`, M23 `run-m23-sota-9869c1593417`, M24 `run-m24-sota-dfc7b018f420`, M25 `run-m25-sota-5f9b0eb8d03d`, and M26 `run-m26-sota-3f5ab75aa428` verbatim for side-by-side comparison). Explore every input, filter, SHA-256, and inline SVG chart on the [live `/bench` dashboard](https://libimg.github.io/libimg/bench/) (`#/overview`, `#/leaderboard`, `#/color`, `#/wasm`, `#/cut`, `#/compare`, `#/safety`).

- **Hypothesis gates (`H1–H11`, `--baseline image-rs-0.25`):** isolated M27 **`11/11` `PASS`** (`H1` `n = 15`, `H6` `n = 4`, `H9` `n = 2`); cumulative **`11/11` `PASS`** (`H1` `n = 524`, `H6` `n = 66`, `H9` `n = 58`). `sota_results` is stored in its own `STRICT` table (FK-linked to `runs` and `machines`) so external black-box baselines never alter `H1–H11`.
- **Corpus slices:** [`configs/bench/corpus.lock.toml`](../configs/bench/corpus.lock.toml) locks **87** assets: `ci_fast` (24) and `adversarial` (10) are 100% offline/synthetic; `full` (53) holds 2 synthetic S3/S4 PNGs plus **51** SHA-256-pinned public URL assets, including **37** `CC0-1.0` `raw.pixls.us` camera RAW/DNG fixtures across 14 vendor RAW format families + DNG. `libimg-bench procure` and `sota` also consult `LIBIMG_CORPUS_DIR` and gitignored `data/corpus/` with strict `byte_len` + SHA-256 verification (mirroring newly fetched verified URL assets into `LIBIMG_CORPUS_DIR`).
- **`raw.pixls.us` outage disclosure (2026-12-30 UTC):** All 14/14 non-`raw.pixls.us` public URL assets (50/50 non-`raw.pixls.us` assets total) were procured, verified by SHA-256, and cached locally, while `raw.pixls.us` timed out on TCP ports 80 and 443 throughout the M27 sweep (45/45 logged periodic polls, 18:49–19:39 UTC, plus final check at 19:42:30 UTC, all `curl` exit 28). Rather than copying or fabricating rows into `run-m27-sota-527ada5559f1`, zero `raw.pixls.us`-dependent rows were inserted into M27 (41 missing-asset references skipped by `libimg-bench sota --allow-missing`: 37 `raw`, 2 `codecs` DNGs, and 2 real-RAW `color_science`/`wgpu_tiled` entry-point lookups returning before `real_s2_fuji_xt2_raf`; `full_real_cc0_decode` and `full_real_cc0_raw_families` deferred). `365acf2..527ada5` is **not** a 0-byte diff in those two crates: `crates/libimg-raw` changed `18 files, +3266/-227` (M23 `wasm32`-only `cfg`/`inline(always)` gates, M24 `&dyn ByteSource` de-monomorphization and non-`wasm32` `color_match.rs` + tests, and M25 W3 compact `wasm32` camera-profile TOML parser & `wasm32`-only sort/de-monomorphization; untouched in M26 and M27), and `crates/libimg-wgpu` changed `8 files, +24324/-2354` (M23 `cube_lut`/`icc_softproof`/`sharpen` + hoisted tiled buffers, M24 fused `rgba_mega`/`sharpen_mega`, `GpuGraphWorkspace`, and 4 direct `Software` variants, M25 W2 `style_pointwise`/`style_spatial`/`geometry_warp`/`display_export` + `MetalGpuFamily` HAL tuning & W3 `Reflect`/precision polish, M26 W3/W4 `m26_pointwise_grade`/`m26_blend_mask`/`m26_spatial_fx` WGSL mega-kernels, `BatchDoubleBuffer`, `GuidedFilter` zero-variance covariance guard, and `BilateralFilter` fast-math guard, and M27 W2–W4 16 lazy `ALL_TENSOR_SHADERS` in `tensor.rs`, `GpuTensorRunner` / `upload_f32_batch`, oversized pooled-buffer reclamation, overflow-safe bounds, OOB `tensor_conv2d` non-finite guard, `max_aligned` staging reuse, and `GpuAdapterInfo::max_storage_buffer_binding_size`). On the same `host_env_sha256` `8b7d61a56401`, the affected real-RAW tables below are rendered directly from preserved M21 rows (`run-m21-sota-365acf2534a2` / `run-20261229T022847Z`), were **not** re-measured on `527ada55`, and are explicitly badged `from 365acf25` on `/bench/`.
- **Methodology & win/loss rule:** Speedup is `reference median_ns / libimg median_ns` (matching `/bench`: `> 1.02×` win, `±2%` tie, `< 0.98×` loss). In-process rows (`libimg`, `image-rs 0.25.10`, Host C/C++ libs, `LibRaw 0.22.1`) decode/encode from preloaded memory. `djxl`/`cjxl 0.11.2`, `cwebp 1.6.0 -m 0`, `ffmpeg` (`libaom-av1` / `librav1e`), `RawTherapee 5.12`, `darktable 5.4.1` (color science), `magick-system`, and `ffmpeg-system` are black-box CLI subprocesses (including startup and file I/O); `darktable/RawSpeed 5.4.1` RAW unpack reports the `-d perf` `[dt_dev_load_raw]` stage only. All numbers below are generated verbatim from `data/benchmarks.sqlite` with zero cherry-picking.

**Real-Corpus Decode** ([`full_real_cc0_decode.toml`](../configs/bench/suites/full_real_cc0_decode.toml), `run-20261229T022847Z`, retained from M21 `365acf25` due to `raw.pixls.us` outage on the 2 DNG assets; see M27 Classic Codecs below for fresh `527ada55` in-process timings, median ± MAD ms, `n = 15`, `\*` = excluded from ranking due to `valid_for_ranking = false`):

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

**Classic Codecs — In-Process 1T vs. Host C/C++ & `image-rs 0.25.10`** (`run-m27-sota-527ada5559f1`, `warmup = 2`, `n = 15`, `min_sample_ms = 50`, median ms):

| Input (fmt, dims) | `libimg` Safe | `libimg` SIMD | `image-rs` | SIMD / `img-rs` | Host C lib | Host C (ms) | SIMD / Host C |
|---|---:|---:|---:|---:|---|---:|---:|
| `real_s0_dji_16bit_png` (png, 64×64) | 0.077 | 0.064 | 0.080 | 1.24× | libpng 1.6.59 | 0.168 | 2.60× |
| `real_s0_wesaturate_photo_png` (png, 500×500) | 1.82 | 1.51 | 1.85 | 1.23× | libpng 1.6.59 | 3.69 | 2.45× |
| `real_s0_wesaturate_alpha_png` (png, 500×500) | 2.62 | 2.27 | 2.99 | 1.32× | libpng 1.6.59 | 5.53 | 2.44× |
| `real_s1_flower_png` (png, 2268×1512) | 32.66 | 27.60 | 35.94 | 1.30× | libpng 1.6.59 | 60.77 | 2.20× |
| `real_s1_red_brick_16bit_png` (png, 1024×1024) | 22.20 | 19.40 | 25.90 | 1.33× | libpng 1.6.59 | 40.51 | 2.09× |
| `real_s1_red_brick_jpg` (jpeg, 1024×1024) | 6.93 | 5.55 | 10.61 | 1.91× | libjpeg-turbo 3.1.3 | 11.13 | 2.01× |
| `real_s1_flower_q85_420_jpg` (jpeg, 2268×1512) | 10.76 | 7.75 | 13.95 | 1.80× | libjpeg-turbo 3.1.3 | 11.15 | 1.44× |
| `real_s1_goldengate_exr` (exr, 1262×860) | 19.08 | 13.46 | 19.69 | 1.46× | OpenEXR 3.4.16 | 29.01 | 2.16× |
| `real_s1_red_brick_exr` (exr, 1024×1024) | 18.20 | 14.44 | 18.18 | 1.26× | OpenEXR 3.4.16 | 21.80 | 1.51× |
| `real_s0_libwebp_lossy_webp` (webp, 128×128) | 0.277 | 0.231 | 0.524 | 2.27× | libwebp 1.6.0 | 0.311 | 1.35× |
| `real_s1_libwebp_lossless_webp` (webp, 2048×396) | 15.32 | 12.66 | 21.17 | 1.67× | libwebp 1.6.0 | 18.74 | 1.48× |
| `real_s0_paris_avif` (avif, 403×302) | 3.63 | 1.66 | — | — | libavif 1.4.2 (dav1d) | 2.35 | 1.42× |
| `syn_s1_apsc_dng` (dng, 256×256) | 0.293 | 0.184 | — | — | — | — | — |
| `syn_s1_gradient_tiff` (tiff, 256×256) | 0.008 | 0.008 | 0.021 | 2.66× | libtiff 4.7.2 | 0.099 | 12.4× |
| `syn_s0_anim_gif` (gif, 128×128) | 0.014 | 0.015 | 0.062 | 4.19× | giflib 6.1.3 | 0.288 | 19.5× |
| `syn_s1_gradient_bmp` (bmp, 256×256) | 0.057 | 0.057 | 0.200 | 3.51× | — | — | — |
| `syn_s1_uialpha_tga` (tga, 256×256) | 0.039 | 0.039 | 0.077 | 1.97× | — | — | — |
| `syn_s0_gradient_ppm` (pnm, 256×256) | 0.005 | 0.005 | 0.008 | 1.43× | — | — | — |
| `syn_s1_radiance_hdr` (hdr, 256×256) | 0.215 | 0.215 | 0.228 | 1.06× | — | — | — |
| `syn_s0_uialpha_ico` (ico, 128×128) | 0.020 | 0.017 | 0.020 | 1.19× | — | — | — |
| `syn_s1_uialpha_qoi` (qoi, 512×512) | 0.580 | 0.614 | 0.958 | 1.56× | — | — | — |
| `real_s0_wesaturate_photo_qoi` (qoi, 500×500) | 1.25 | 1.25 | 1.50 | 1.20× | — | — | — |

Summary: vs. Host C/C++ (14 paired), `libimg` SIMD is **`14W/0T/0L`** (**`2.54×`** geomean, `1.35–19.47×`; Safe `2.04×` geomean). Vs. `image-rs 0.25.10` (20 paired, including QOI/PPM/BMP/TGA/HDR/ICO), `libimg` SIMD is **`20W/0T/0L`** (**`1.65×`** geomean, `1.06–4.19×`). `libimg` SIMD is `bit_exact` vs. Safe on 21/22 inputs and `within_tol` on the remaining 1 `f32` DNG.

**Encode SIMD (JPEG, Lossy WebP VP8 & PNG) vs. Host C/C++** (`run-m27-sota-527ada5559f1`, dedicated `libimg-*-enc-{safe,simd}` engine IDs keeping the 14-row Host C decode scoreboard denominator unchanged; `cwebp -m 0` is a CLI subprocess from uncompressed PPM):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | PSNR (dB) | Parity | Notes |
|---|---|---|---:|---:|---:|---|---|
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG Encode (safe) (1T) | 31.50 ms | 108.88 | 41.30 | `verified` | out=544310 B |
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG Encode (SIMD) (1T) | 11.43 ms | 300.11 | 41.30 | `bit_exact` | out=544310 B; 2.76x vs safe; wire_exact=true |
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG Encode (SIMD) (8T) | 2.66 ms | 1288.60 | 41.30 | `bit_exact` | out=544310 B; decoded pixels bit-exact vs 1T (8T) |
| `jpeg_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libjpeg-turbo 3.1.3 (1T) | 10.70 ms | 320.55 | 41.17 | `verified` | out=545329 B; tjCompress2 q85 4:2:0 |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG Encode (safe) (1T) | 49.82 ms | 68.83 | 42.66 | `verified` | out=693109 B |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG Encode (SIMD) (1T) | 16.37 ms | 209.50 | 42.66 | `bit_exact` | out=693109 B; 3.04x vs safe; wire_exact=true |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG Encode (SIMD) (8T) | 5.41 ms | 633.80 | 42.66 | `bit_exact` | out=693109 B; decoded pixels bit-exact vs 1T (8T) |
| `jpeg_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libjpeg-turbo 3.1.3 (1T) | 18.65 ms | 183.91 | 42.51 | `verified` | out=695985 B; tjCompress2 q85 4:4:4 |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | libimg WebP VP8 Encode (safe) (1T) | 103.54 ms | 33.12 | 37.55 | `verified` | out=232078 B |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | libimg WebP VP8 Encode (SIMD) (1T) | 65.02 ms | 52.74 | 37.55 | `bit_exact` | out=232078 B; 1.59x vs safe; wire_exact=true |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | libwebp 1.6.0 (1T) | 306.98 ms | 11.17 | 37.46 | `verified` | out=204828 B; WebPEncodeRGB q75 (default m=4) |
| `webp_lossy_encode` | `real_flower_2268x1512_q75` (2268×1512) | cwebp 1.6.0 -m 0 (CLI) (1T) | 86.77 ms | 39.52 | 37.18 | `verified` | out=279050 B; cwebp -m 0 -q 75 CLI (PPM input, incl. startup & file I/O) |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | libimg WebP VP8 Encode (safe) (1T) | 116.28 ms | 29.49 | 39.18 | `verified` | out=337118 B |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | libimg WebP VP8 Encode (SIMD) (1T) | 76.26 ms | 44.97 | 39.18 | `bit_exact` | out=337118 B; 1.52x vs safe; wire_exact=true |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | libwebp 1.6.0 (1T) | 340.86 ms | 10.06 | 39.83 | `verified` | out=333542 B; WebPEncodeRGB q85 (default m=4) |
| `webp_lossy_encode` | `real_flower_2268x1512_q85` (2268×1512) | cwebp 1.6.0 -m 0 (CLI) (1T) | 100.08 ms | 34.26 | 39.59 | `verified` | out=433218 B; cwebp -m 0 -q 85 CLI (PPM input, incl. startup & file I/O) |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libimg PNG Encode (safe) (1T) | 95.60 ms | 35.87 | — | `bit_exact` | out=4602701 B; lossless round-trip |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libimg PNG Encode (SIMD) (1T) | 16.76 ms | 204.65 | — | `bit_exact` | out=4602701 B; 5.71x vs safe; wire_exact=true |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libpng 1.6.59 (default) (1T) | 1.28 s | 2.69 | — | `verified` | out=4408302 B; libpng Z_DEFAULT_COMPRESSION; lossless round-trip verified |
| `png_encode` | `real_flower_2268x1512_rgb8` (2268×1512) | libpng 1.6.59 (fast) (1T) | 236.44 ms | 14.50 | — | `verified` | out=4993984 B; libpng Z_BEST_SPEED (z=1); lossless round-trip verified |

Summary (5/5 `libimg` SIMD 1T `bit_exact` vs. Safe 1T): SIMD 1T is **`2.59×`** geomean vs. Safe 1T (`1.52–5.71×`) and **`4W/0T/1L`** (**`3.16×`** geomean, `0.94–14.11×`) vs. the fastest in-process Host C encoder per input (`libjpeg-turbo 3.1.3`, `libwebp 1.6.0` (default `m=4`), `libpng 1.6.59` fast `z=1`).

**M24 Codec Workloads (Progressive `SOF2` JPEG, Ultra-Fast PNG, EXR `DWAA`/`DWAB` SIMD & AV1 10/12-bit SIMD)** (`run-m27-sota-527ada5559f1`, 1T in-process; dedicated engine IDs preserving all prior decode/encode scoreboard denominators):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | PSNR (dB) | Parity | Notes |
|---|---|---|---:|---:|---:|---|---|
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG SOF2 Encode (safe) (1T) | 69.28 ms | 49.50 | 41.30 | `verified` | out=519002 B (sof0=544310 B, -4.65%); pixels==SOF0 |
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_420` (2268×1512) | libimg JPEG SOF2 Encode (SIMD) (1T) | 47.10 ms | 72.81 | 41.30 | `bit_exact` | out=519002 B (-4.65% vs SOF0); 1.47x vs safe; wire_exact=true |
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG SOF2 Encode (safe) (1T) | 95.98 ms | 35.73 | 42.66 | `verified` | out=669494 B (sof0=693109 B, -3.41%); pixels==SOF0 |
| `jpeg_progressive_encode` | `real_flower_2268x1512_q85_444` (2268×1512) | libimg JPEG SOF2 Encode (SIMD) (1T) | 62.41 ms | 54.95 | 42.66 | `bit_exact` | out=669494 B (-3.41% vs SOF0); 1.54x vs safe; wire_exact=true |
| `png_encode_fast` | `real_flower_2268x1512_rgb8_fast` (2268×1512) | libimg Fast PNG Encode (safe) (1T) | 100.28 ms | 34.20 | — | `bit_exact` | out=4602701 B; 0.25x vs image-rs-png-fast-adapt; lossless |
| `png_encode_fast` | `real_flower_2268x1512_rgb8_fast` (2268×1512) | libimg Fast PNG Encode (SIMD) (1T) | 17.85 ms | 192.16 | — | `bit_exact` | out=4602701 B; 5.62x vs safe; 1.42x vs image-rs-png-fast-adapt; wire_exact=true |
| `png_encode_fast` | `real_flower_2268x1512_rgb8_fast` (2268×1512) | image-rs 0.25.10 PNG (Fast+Adaptive) (1T) | 25.35 ms | 135.27 | — | `bit_exact` | out=4750913 B; CompressionType::Fast + FilterType::Adaptive; lossless |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwaa` (1262×860) | libimg EXR DWA (safe) (1T) | 12.26 ms | 88.52 | 77.83 | `verified` | in=304734 B; safe 1T reference |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwaa` (1262×860) | libimg EXR DWA (SIMD) (1T) | 9.76 ms | 111.25 | 77.83 | `bit_exact` | in=304734 B; 1.26x vs safe; bit_exact=true max_abs_err=0.000e0 |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwab` (1262×860) | libimg EXR DWA (safe) (1T) | 11.50 ms | 94.39 | 77.83 | `verified` | in=286523 B; safe 1T reference |
| `exr_dwa_decode_simd` | `real_s1_goldengate_dwab` (1262×860) | libimg EXR DWA (SIMD) (1T) | 9.70 ms | 111.88 | 77.83 | `bit_exact` | in=286523 B; 1.19x vs safe; bit_exact=true max_abs_err=0.000e0 |
| `exr_dwa_decode_simd` | `real_s1_red_brick_dwaa` (1024×1024) | libimg EXR DWA (safe) (1T) | 18.80 ms | 55.77 | — | `verified` | in=1591913 B; safe 1T reference |
| `exr_dwa_decode_simd` | `real_s1_red_brick_dwaa` (1024×1024) | libimg EXR DWA (SIMD) (1T) | 14.57 ms | 71.95 | — | `bit_exact` | in=1591913 B; 1.29x vs safe; bit_exact=true max_abs_err=0.000e0 |
| `avif_hbd_decode` | `real_keong_500_10b_native` (500×500) | libimg AV1 10/12b (safe) (1T) | 15.92 ms | 15.71 | — | `verified` | in=73964 B; safe 1T reference |
| `avif_hbd_decode` | `real_keong_500_10b_native` (500×500) | libimg AV1 10/12b (SIMD) (1T) | 8.85 ms | 28.26 | — | `bit_exact` | in=73964 B; 1.80x vs safe; bit_exact=true |
| `avif_hbd_decode` | `real_keong_500_10b_420_aom` (500×500) | libimg AV1 10/12b (safe) (1T) | 29.18 ms | 8.57 | — | `verified` | in=15006 B; safe 1T reference |
| `avif_hbd_decode` | `real_keong_500_10b_420_aom` (500×500) | libimg AV1 10/12b (SIMD) (1T) | 9.63 ms | 25.96 | — | `bit_exact` | in=15006 B; 3.03x vs safe; bit_exact=true |
| `avif_hbd_decode` | `real_keong_500_12b_420_aom` (500×500) | libimg AV1 10/12b (safe) (1T) | 28.94 ms | 8.64 | — | `verified` | in=13276 B; safe 1T reference |
| `avif_hbd_decode` | `real_keong_500_12b_420_aom` (500×500) | libimg AV1 10/12b (SIMD) (1T) | 8.36 ms | 29.90 | — | `bit_exact` | in=13276 B; 3.46x vs safe; bit_exact=true |

Summary: progressive `SOF2` JPEG SIMD **`1.50×`** geomean vs. Safe (2/2 `bit_exact`); fast PNG SIMD **`5.62×`** geomean vs. Safe (1/1 `bit_exact`) and **`1.42×`** vs. `image-rs-png-fast-adapt`; EXR `DWAA`/`DWAB` decode SIMD **`1.24×`** geomean vs. Safe (3/3 `bit_exact`); AV1 10/12-bit decode SIMD **`2.66×`** geomean vs. Safe (3/3 `bit_exact`).

**M25 Codec & Sequence Workloads (AV1/AVIF Encode SIMD & Multi-Tile, MT VP8 Wavefront Decode & Animated Sequences)** (`run-m27-sota-527ada5559f1`, dedicated `workload_id`/`engine_id`s preserving all prior decode/encode scoreboard denominators; `ffmpeg` rows are black-box CLI subprocesses; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median` for multi-frame sequences):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | PSNR (dB) | Parity | Notes |
|---|---|---|---:|---:|---:|---|---|
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF Safe 1T (1x1) (1T) | 37.39 ms | 7.01 | 39.65 | `reference` | tiles=1x1; out_bytes=41423; psnr_db=39.65 |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF SIMD 1T (1x1) (1T) | 18.33 ms | 14.30 | 39.65 | `bit_exact` | tiles=1x1; out_bytes=41423; wire-exact vs safe |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF Safe 1T (4x2) (1T) | 37.08 ms | 7.07 | 39.66 | `reference` | tiles=4x2 (log2 2,1); out_bytes=42297 |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF SIMD 1T (4x2) (1T) | 18.34 ms | 14.29 | 39.66 | `bit_exact` | tiles=4x2 (log2 2,1); out_bytes=42297; wire-exact vs tile-safe |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | libimg AVIF SIMD 8T (4x2) (8T) | 3.59 ms | 73.01 | 39.66 | `bit_exact` | tiles=4x2 (log2 2,1); out_bytes=42297; wire-exact vs tile-safe |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | ffmpeg libaom-av1 CLI (1T) (1T) | 468.32 ms | 0.56 | 37.70 | `verified` | black-box CLI; out_bytes=14608; psnr_db=37.70; args=-c:v libaom-av1 -still-picture 1 -cpu-used 8 -crf 23 -pix_fmt yuv420p -threads 1 |
| `avif_encode_simd` | `real_flower_512x512_q85_s8` (512×512) | ffmpeg librav1e CLI (1T) (1T) | 292.29 ms | 0.90 | 38.58 | `verified` | black-box CLI; out_bytes=21466; psnr_db=38.58; args=-c:v librav1e -speed 8 -qp 92 -pix_fmt yuv420p -rav1e-params threads=1 |
| `webp_vp8_mt` | `real_flower_2268x1512_q80_p8` (2268×1512) | libimg VP8 Safe 1T (1T) | 67.30 ms | 50.96 | — | `reference` | token_partitions=8 |
| `webp_vp8_mt` | `real_flower_2268x1512_q80_p8` (2268×1512) | libimg VP8 SIMD 1T (1T) | 58.09 ms | 59.03 | — | `bit_exact` | token_partitions=8; bit-exact vs safe |
| `webp_vp8_mt` | `real_flower_2268x1512_q80_p8` (2268×1512) | libimg VP8 SIMD 8T (8T) | 43.34 ms | 79.11 | — | `bit_exact` | token_partitions=8; wavefront bit-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_delta_enc_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 6.91 ms | 9.48 | — | `reference` | delta_bytes=10892; full_bytes=46512; composited-exact |
| `seq_anim_simd` | `webp_anim_8f_delta_enc_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 6.68 ms | 9.81 | — | `bit_exact` | delta_bytes=10892; full_bytes=46512; wire-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_enc_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 32.89 ms | 1.99 | — | `reference` | out_bytes=46512 |
| `seq_anim_simd` | `webp_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 33.06 ms | 1.98 | — | `bit_exact` | out_bytes=46512; wire-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 7.10 ms | 9.22 | — | `bit_exact` | out_bytes=46512; wire-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_dec_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 1.21 ms | 54.29 | — | `reference` | frames=8; wire_bytes=10892 |
| `seq_anim_simd` | `webp_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 697.8 µs | 93.91 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `webp_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 695.4 µs | 94.24 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_enc_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 38.27 ms | 1.71 | — | `reference` | out_bytes=172765 |
| `seq_anim_simd` | `gif_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 38.71 ms | 1.69 | — | `bit_exact` | out_bytes=172765; wire-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_enc_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 6.92 ms | 9.46 | — | `bit_exact` | out_bytes=172765; wire-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_dec_256x256` (8×256×256) | libimg Seq Safe 1T (1T) | 1.71 ms | 38.42 | — | `reference` | frames=8; wire_bytes=172765 |
| `seq_anim_simd` | `gif_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 1T (1T) | 1.49 ms | 43.96 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `gif_anim_8f_dec_256x256` (8×256×256) | libimg Seq SIMD 8T (8T) | 1.44 ms | 45.52 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_enc_128x128` (8×128×128) | libimg Seq Safe 1T (1T) | 14.60 ms | 1.12 | — | `reference` | out_bytes=23455 |
| `seq_anim_simd` | `avis_anim_8f_enc_128x128` (8×128×128) | libimg Seq SIMD 1T (1T) | 6.62 ms | 2.48 | — | `bit_exact` | out_bytes=23455; wire-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_enc_128x128` (8×128×128) | libimg Seq SIMD 8T (8T) | 1.57 ms | 10.41 | — | `bit_exact` | out_bytes=23455; wire-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_dec_128x128` (8×128×128) | libimg Seq Safe 1T (1T) | 4.91 ms | 3.34 | — | `reference` | frames=8; wire_bytes=23455 |
| `seq_anim_simd` | `avis_anim_8f_dec_128x128` (8×128×128) | libimg Seq SIMD 1T (1T) | 2.57 ms | 6.38 | — | `bit_exact` | frames=8; bit-exact vs safe |
| `seq_anim_simd` | `avis_anim_8f_dec_128x128` (8×128×128) | libimg Seq SIMD 8T (8T) | 908.2 µs | 18.04 | — | `bit_exact` | frames=8; bit-exact vs safe |

Summary: AVIF encode (1×1 SIMD 1T **`2.04×`** vs. Safe 1T, 4×2 tiled SIMD 1T **`2.02×`** & 8T **`10.33×`** vs. tiled Safe 1T); 8-partition VP8 decode SIMD 1T **`1.16×`** & 8T **`1.55×`** vs. Safe 1T (**`1.34×`** vs. SIMD 1T); animated sequences SIMD 1T **`1.36×`** geomean (7 paired) & MT SIMD **`3.72×`** geomean (6 paired) vs. Safe 1T.

**OpenEXR `DWAA`/`DWAB` & ISO/TS 21496-1 UltraHDR Gain Maps (1-ch & 3-ch, AVIF `grpl`/`altr`)** (`run-m27-sota-527ada5559f1`, `forbid_unsafe`, 1T in-process):

| Workload | Input (dims) | Variant | Median | MP/s | PSNR (dB) | RMSE | Notes |
|---|---|---|---:|---:|---:|---:|---|
| `exr_dwa_encode` | `real_s1_goldengate_dwaa` (1262×860) | `dwaa_32_huff_q45` | 66.83 ms | 16.24 | 77.83 | 0.08801 | encoded 304734 B (ratio 56.98x vs raw RGBA_F32, level=45) |
| `exr_dwa_decode` | `real_s1_goldengate_dwaa` (1262×860) | `dwaa_32_huff_q45` | 11.77 ms | 92.24 | 77.83 | 0.08801 | lossy DCT + lossless RLE alpha (peak=685.50) |
| `exr_dwa_encode` | `real_s1_goldengate_dwab` (1262×860) | `dwab_256_huff_q45` | 62.83 ms | 17.27 | 77.83 | 0.08801 | encoded 286523 B (ratio 60.61x vs raw RGBA_F32, level=45) |
| `exr_dwa_decode` | `real_s1_goldengate_dwab` (1262×860) | `dwab_256_huff_q45` | 10.90 ms | 99.57 | 77.83 | 0.08801 | lossy DCT + lossless RLE alpha (peak=685.50) |
| `ultrahdr_encode` | `synth_ultrahdr_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp` | 29.74 ms | 26.45 | 53.02 | 0.00893 | compute_gain_map(2x, 1ch) + encode -> 38369 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp` | 20.10 ms | 39.12 | 53.02 | 0.00893 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 1ch) |
| `ultrahdr_encode` | `synth_ultrahdr_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr` | 23.08 ms | 8.52 | 51.68 | 0.01043 | compute_gain_map(2x, 1ch) + encode -> 4135 B (ftyp tmap + pixi + grpl/altr) |
| `ultrahdr_reconstruct` | `synth_ultrahdr_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr` | 9.43 ms | 20.85 | 51.68 | 0.01043 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 1ch) |
| `ultrahdr_encode` | `synth_ultrahdr_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0` | 49.58 ms | 15.86 | 57.02 | 0.00564 | compute_gain_map(2x, 1ch) + encode -> 374547 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0` | 49.81 ms | 15.79 | 57.02 | 0.00564 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 1ch) |
| `ultrahdr_encode` | `synth_ultrahdr_mc_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp_3ch` | 35.01 ms | 22.46 | 55.91 | 0.00640 | compute_gain_map(2x, 3ch) + encode -> 41634 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_mc_1024x768_jpeg` (1024×768) | `iso21496_app2_mpf_xmp_3ch` | 39.87 ms | 19.73 | 55.91 | 0.00640 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 3ch) |
| `ultrahdr_encode` | `synth_ultrahdr_mc_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr_3ch` | 25.87 ms | 7.60 | 53.83 | 0.00814 | compute_gain_map(2x, 3ch) + encode -> 4647 B (ftyp tmap + pixi + grpl/altr) |
| `ultrahdr_reconstruct` | `synth_ultrahdr_mc_512x384_avif` (512×384) | `iso21496_tmap_auxl_grpl_altr_3ch` | 15.02 ms | 13.09 | 53.83 | 0.00814 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 3ch) |
| `ultrahdr_encode` | `synth_ultrahdr_mc_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0_3ch` | 57.10 ms | 13.77 | 67.84 | 0.00162 | compute_gain_map(2x, 3ch) + encode -> 538463 B |
| `ultrahdr_reconstruct` | `synth_ultrahdr_mc_1024x768_jxl` (1024×768) | `iso21496_jhgm_v0_3ch` | 76.59 ms | 10.27 | 67.84 | 0.00162 | decode_auto + reconstruct_hdr(headroom=2.0 log2, 3ch) |

**M22 Codec & Agent Primitives (JPEG DCT Shrink-on-Load, CMYK TIFF, `probe --agent` NDJSON)** (`run-m27-sota-527ada5559f1`, `forbid_unsafe`, 1T in-process; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median`, matching `burst_hdr`):

| Workload | Input (dims) | Variant | Median | MP/s | Notes |
|---|---|---|---:|---:|---|
| `jpeg_decode_scaled` | `real_flower_q85_420_1_1` (2268×1512) | `dct_scale_1_1` | 10.17 ms | 337.23 | out=2268x1512 (10287648 B); 1.00x vs 1/1 |
| `jpeg_decode_scaled` | `real_flower_q85_420_1_2` (2268×1512) | `dct_scale_1_2` | 8.15 ms | 420.53 | out=1134x756 (2571912 B); 1.25x vs 1/1; no full-frame buffer |
| `jpeg_decode_scaled` | `real_flower_q85_420_1_4` (2268×1512) | `dct_scale_1_4` | 4.91 ms | 698.47 | out=567x378 (642978 B); 2.07x vs 1/1; no full-frame buffer |
| `jpeg_decode_scaled` | `real_flower_q85_420_1_8` (2268×1512) | `dct_scale_1_8` | 4.03 ms | 851.19 | out=284x189 (161028 B); 2.52x vs 1/1; no full-frame buffer |
| `tiff_cmyk_encode` | `synth_cmyk8_512x512` (512×512) | `cmyk8_deflate_300ppi` | 28.29 ms | 9.27 | Photometric=5 InkSet=CMYK 300ppi Deflate -> 619446 B |
| `tiff_cmyk_encode` | `synth_cmyk16_512x512` (512×512) | `cmyk16_deflate_300ppi` | 44.31 ms | 5.92 | Photometric=5 InkSet=CMYK 300ppi Deflate -> 744772 B |
| `probe_agent_ndjson` | `synth_batch_50x256_jpeg` (50×256×256) | `libimg_probe_v1_cull_cluster` | 192.47 ms | 0.34 | 50 frames ok=50 bursts=10 ndjson=34625 B (cull+pHash+dHash+cluster) |

**Native JPEG XL (Modular + Lossy VarDCT/XYB, incl. Multi-MP) vs. `djxl`/`cjxl 0.11.2` CLI** (`run-m27-sota-527ada5559f1`, `n = 7`; `djxl`/`cjxl` are CLI subprocesses including startup & file I/O; matched at equal thread count when `djxl` MT is recorded, else 1T):

| Workload | Case | Engine (Thr) | `libimg` JXL | Oracle CLI | Ratio | Parity |
|---|---|---|---:|---:|---:|---|
| `jxl_encode_lossless` | `synth_rgb8_600x300` | `libimg-jxl-safe` (1T) | 6.29 ms | 64.34 ms (cjxl-0.11.2 1T) | 10.2× | `bit_exact` |
| `jxl_decode_lossless` | `synth_rgb8_600x300_libimg` | `libimg-jxl-safe` (1T) | 8.44 ms | 21.60 ms (djxl-0.11.2 1T) | 2.56× | `bit_exact` |
| `jxl_decode_lossless` | `synth_rgb8_600x300_cjxl_e5` | `libimg-jxl-safe` (1T) | 43.15 ms | 50.66 ms (djxl-0.11.2 1T) | 1.17× | `bit_exact` |
| `jxl_encode_lossless` | `real_dji_16bit` | `libimg-jxl-safe` (1T) | 246.1 µs | 13.18 ms (cjxl-0.11.2 1T) | 53.6× | `bit_exact` |
| `jxl_decode_lossless` | `real_dji_16bit_libimg` | `libimg-jxl-safe` (1T) | 268.9 µs | 11.78 ms (djxl-0.11.2 1T) | 43.8× | `bit_exact` |
| `jxl_decode_lossless` | `real_dji_16bit_cjxl_e5` | `libimg-jxl-safe` (1T) | 1.27 ms | 12.34 ms (djxl-0.11.2 1T) | 9.74× | `bit_exact` |
| `jxl_encode_lossless` | `real_keong_500` | `libimg-jxl-safe` (1T) | 10.63 ms | 73.05 ms (cjxl-0.11.2 1T) | 6.87× | `bit_exact` |
| `jxl_decode_lossless` | `real_keong_500_libimg` | `libimg-jxl-safe` (1T) | 9.83 ms | 24.07 ms (djxl-0.11.2 1T) | 2.45× | `bit_exact` |
| `jxl_decode_lossless` | `real_keong_500_cjxl_e5` | `libimg-jxl-safe` (1T) | 65.35 ms | 78.59 ms (djxl-0.11.2 1T) | 1.20× | `bit_exact` |
| `jxl_encode_lossless` | `real_alpha_500` | `libimg-jxl-safe` (1T) | 10.82 ms | 95.29 ms (cjxl-0.11.2 1T) | 8.80× | `bit_exact` |
| `jxl_decode_lossless` | `real_alpha_500_libimg` | `libimg-jxl-safe` (1T) | 13.55 ms | 29.90 ms (djxl-0.11.2 1T) | 2.21× | `bit_exact` |
| `jxl_decode_lossless` | `real_alpha_500_cjxl_e5` | `libimg-jxl-safe` (1T) | 81.04 ms | 102.35 ms (djxl-0.11.2 1T) | 1.26× | `bit_exact` |
| `jxl_conformance` | `real_s1_bicycles_jxl` | `libimg-jxl-safe` (1T) | 115.89 ms | — | — | `within_tol` (native XYB Modular decode (verified max_abs_err=1 <= 1 LSB vs djxl 0.11.2)) |
| `jxl_conformance` | `real_s1_patches_jxl` | `libimg-jxl-safe` (1T) | — | — | — | `unsupported` (fail-closed UnsupportedFeature (ReferenceOnly frame_type 2 / patches; handled via libimg-plugin-jxl)) |
| `jxl_decode_vardct` | `synth_rgb8_600x300_vardct_d1` | `libimg-jxl-safe` (1T) | 15.34 ms | 20.13 ms (djxl-0.11.2 1T) | 1.31× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.34 dB) |
| `jxl_decode_vardct` | `synth_rgb8_600x300_vardct_d1` | `libimg-jxl-simd` (1T) | 7.81 ms | 20.13 ms (djxl-0.11.2 1T) | 2.58× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.34 dB) |
| `jxl_decode_vardct` | `synth_rgb8_600x300_vardct_d1` | `libimg-jxl-simd` (8T) | 5.52 ms | 20.13 ms (djxl-0.11.2 1T) | 3.65× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.34 dB) |
| `jxl_decode_vardct` | `real_keong_500_vardct_d1` | `libimg-jxl-safe` (1T) | 15.74 ms | 20.21 ms (djxl-0.11.2 1T) | 1.28× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.68 dB) |
| `jxl_decode_vardct` | `real_keong_500_vardct_d1` | `libimg-jxl-simd` (1T) | 6.74 ms | 20.21 ms (djxl-0.11.2 1T) | 3.00× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.68 dB) |
| `jxl_decode_vardct` | `real_keong_500_vardct_d1` | `libimg-jxl-simd` (8T) | 4.67 ms | 20.21 ms (djxl-0.11.2 1T) | 4.32× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.68 dB) |
| `jxl_decode_vardct_multimp` | `synth_rgb8_2268x1512_vardct_d1_e3` | `libimg-jxl-safe` (1T) | 237.52 ms | 152.63 ms (djxl-0.11.2 1T) | 0.64× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.34 dB) |
| `jxl_decode_vardct_multimp` | `synth_rgb8_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (1T) | 123.67 ms | 152.63 ms (djxl-0.11.2 1T) | 1.23× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.34 dB) |
| `jxl_decode_vardct_multimp` | `synth_rgb8_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (8T) | 38.97 ms | 58.89 ms (djxl-0.11.2 8T) | 1.51× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.34 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e3` | `libimg-jxl-safe` (1T) | 232.61 ms | 110.70 ms (djxl-0.11.2 1T) | 0.48× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2, 54.21 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (1T) | 88.59 ms | 110.70 ms (djxl-0.11.2 1T) | 1.25× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.21 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e3` | `libimg-jxl-simd` (8T) | 33.70 ms | 58.45 ms (djxl-0.11.2 8T) | 1.73× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 3; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.21 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e7` | `libimg-jxl-safe` (1T) | 197.71 ms | 126.46 ms (djxl-0.11.2 1T) | 0.64× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 7; max_abs_err=1 LSB vs djxl 0.11.2, 54.20 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e7` | `libimg-jxl-simd` (1T) | 88.34 ms | 126.46 ms (djxl-0.11.2 1T) | 1.43× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 7; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs safe, 54.20 dB) |
| `jxl_decode_vardct_multimp` | `real_flower_2268x1512_vardct_d1_e7` | `libimg-jxl-simd` (8T) | 34.18 ms | 56.26 ms (djxl-0.11.2 8T) | 1.65× | `within_tol` (cjxl 0.11.2 -d 1.0 -e 7; max_abs_err=1 LSB vs djxl 0.11.2; bit-exact vs 1T (8T), 54.20 dB) |

Summary: lossless decode **`8W/0T/0L`** (**`3.18×`** geomean vs. `djxl 0.11.2`); lossless encode **`4W/0T/0L`** (**`13.49×`** geomean vs. `cjxl 0.11.2`); lossy VarDCT decode (`jxl_decode_vardct`, `≤ 1 LSB` vs. `djxl 0.11.2` 1T): safe 1T **`2W/0T/0L`** (**`1.30×`**), SIMD 1T **`2W/0T/0L`** (**`2.78×`**), SIMD 8T **`2W/0T/0L`** (**`3.97×`**); multi-MP VarDCT (`jxl_decode_vardct_multimp`): SIMD 1T **`3W/0T/0L`** (**`1.30×`** vs. `djxl` 1T), SIMD 8T **`3W/0T/0L`** (**`1.63×`** vs. `djxl` 8T, **`3.62×`** vs. `djxl` 1T).

**14-Vendor 37-RAW Unpack Matrix vs. `LibRaw 0.22.1` & `darktable/RawSpeed 5.4.1`** (`run-m21-sota-365acf2534a2`, retained from M21 `365acf25` — `raw.pixls.us` outage, not re-measured on `527ada55`; see outage note for `crates/libimg-raw` diff, median ms; `libimg` & `LibRaw` in-process `n = 5`, `darktable` `-d perf` `[dt_dev_load_raw]` `n = 3`):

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

**Color Science Quality & Speed vs. `RawTherapee 5.12` & `darktable 5.4.1`** (`run-m27-sota-527ada5559f1`; external rows are 1T black-box CLI on the exact exported DNG charts; real-RAW `real_demosaic_xtrans` / `real_develop_bayer` rows marked `†` are retained from M21 `run-m21-sota-365acf2534a2` due to `raw.pixls.us` outage):

| Workload | Input | Engine | Thr | Median | PSNR (dB) | Stripe (dB) | FC RMS | ΔE00 (mean/max) | HL RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cc24_dcp` | `synth_cc24_dcp` | libimg DCP + AMaZE | 1T | 6.88 ms | — | — | — | 0.01 / 0.02 | — |
| `cc24_dcp` | `synth_cc24_dcp` | libimg DCP + RCD | 1T | 4.17 ms | — | — | — | 0.01 / 0.02 | — |
| `cc24_dcp` | `synth_cc24_dcp` | RawTherapee 5.12 AMaZE | 1T | 75.19 ms | — | — | — | — | — |
| `cc24_dcp` | `synth_cc24_dcp` | darktable 5.4.1 RCD | 1T | 1.13 s | — | — | — | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg Bilinear | 1T | 1.98 ms | 16.38 | 13.38 | 0.1517 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg MHC | 1T | 2.76 ms | 28.82 | 25.93 | 0.0442 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg RCD (safe) | 1T | 13.27 ms | 57.46 | 92.25 | 0.0016 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg RCD (SIMD) | 1T | 11.12 ms | 57.46 | 92.25 | 0.0016 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg AMaZE (safe) | 1T | 21.08 ms | 61.54 | 91.23 | 0.0009 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg AMaZE (SIMD) | 1T | 19.08 ms | 61.54 | 91.23 | 0.0009 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg DualRcdAmaze (safe) | 1T | 40.03 ms | 60.32 | 91.92 | 0.0010 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | libimg DualRcdAmaze (SIMD) | 1T | 34.40 ms | 60.32 | 91.92 | 0.0010 | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | RawTherapee 5.12 AMaZE | 1T | 95.54 ms | 49.78 | — | — | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | RawTherapee 5.12 RCD | 1T | 92.47 ms | 46.80 | — | — | — | — |
| `demosaic_bayer_512` | `synth_bayer_512` | darktable 5.4.1 RCD | 1T | 1.05 s | 48.81 | — | — | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg X-Trans Bilinear | 1T | 46.92 ms | 14.84 | 11.83 | 0.1989 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg X-Trans Directional | 1T | 27.90 ms | 38.31 | 91.19 | 0.0124 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg XTransMarkesteijn | 1T | 45.14 ms | 60.41 | 91.20 | 0.0013 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | libimg XTransMarkesteijn | 8T | 12.30 ms | 60.41 | 91.20 | 0.0013 | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | RawTherapee 5.12 3-pass | 1T | 121.00 ms | 44.81 | — | — | — | — |
| `demosaic_xtrans_516` | `synth_xtrans_516` | darktable 5.4.1 Markesteijn | 1T | 1.06 s | 48.06 | — | — | — | — |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL None | 1T | 46.2 µs | 20.28 | — | — | — | 0.0968 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL Clip | 1T | 150.3 µs | 15.10 | — | — | — | 0.1758 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL ColorRatio | 1T | 842.5 µs | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL LCH | 1T | 974.4 µs | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_neutral_256` | libimg HL Guided | 1T | 3.20 ms | 120.00 | — | — | — | 0.0000 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL None | 1T | 10.7 µs | 20.26 | — | — | — | 0.0971 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL Clip | 1T | 34.5 µs | 12.55 | — | — | — | 0.2358 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL ColorRatio | 1T | 211.7 µs | 30.33 | — | — | — | 0.0304 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL LCH | 1T | 257.8 µs | 20.55 | — | — | — | 0.0939 |
| `highlight_recovery` | `synth_hl_warm_128` | libimg HL Guided | 1T | 746.9 µs | 35.06 | — | — | — | 0.0177 |
| `lateral_ca_defringe` | `synth_ca_512` | Uncorrected (ref) | 1T | 238.0 µs | 40.40 | — | 0.0117 | — | — |
| `lateral_ca_defringe` | `synth_ca_512` | libimg Auto CA + Defringe | 1T | 29.88 ms | 40.97 | — | 0.0110 | — | — |
| `lateral_ca_defringe` | `synth_ca_512` | libimg Manual CA (±0.003) | 1T | 52.77 ms | 64.88 | — | 0.0007 | — | — |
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
| `tone_map_sigmoid` | `synth_sigmoid_512` | libimg Sigmoid | 1T | 37.24 ms | — | — | — | — | — |

**Mudroom Pure-Image Primitives & Stateless Batch Pipeline (Cull, `LookProfile`, Soft-Proof, Output Sharpen, `.cube` LUT, `ContactSheet`, Multi-Cam Ingest & Pipeline)** (`run-m27-sota-527ada5559f1`, 1T in-process; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median`):

| Workload | Input (dims) | Variant | Median | MP/s | Notes |
|---|---|---|---:|---:|---|
| `cull_telemetry` | `synth_proxy_512x512` (512×512) | `linear_fast` | 6.09 ms | 43.07 | 8x8 sharpness+blur+clip+pHash(0x06030e0fae3fee54)+dHash |
| `cull_telemetry` | `synth_proxy_512x512_noise` (512×512) | `linear_with_mad` | 9.24 ms | 28.38 | 8x8 sharpness+blur+clip+pHash(0x06030e0fae3fee54)+dHash+MAD |
| `cull_telemetry` | `synth_proxy_1024x1024_noise` (1024×1024) | `linear_with_mad` | 37.25 ms | 28.15 | 8x8 sharpness+blur+clip+pHash(0x06030e0fae3fee54)+dHash+MAD |
| `look_profile_solve` | `synth_proxy_256x256` (256×256) | `oklab_gauss_newton` | 760.7 µs | 86.15 | status=Matched ev=+0.459 res_l=0.0009 res_c=0.0007 |
| `look_profile_solve` | `synth_proxy_512x512` (512×512) | `oklab_gauss_newton` | 1.36 ms | 193.08 | status=Matched ev=+0.461 res_l=0.0009 res_c=0.0007 |
| `icc_softproof` | `synth_p3_to_srgb_512x512` (512×512) | `relcol_bpc_oog_mask` | 33.29 ms | 7.87 | oog=25.00% max_dE76=34.85 |
| `output_sharpen` | `synth_matte_300ppi_512x512` (512×512) | `matte_300ppi_14in` | 6.90 ms | 38.01 | sigma=1.05px strength=0.90 (incl. buf copy) |
| `cube_lut_parse` | `synth_cube_3d_33` (33³) | `lut_3d_33` | 3.54 ms | — | 35937 RGB triplets (970336 B) |
| `cube_lut_apply` | `synth_512x512_cube3d_33_tetra` (512×512) | `lut_3d_33_tetrahedral` | 6.01 ms | 43.62 | linear_srgb strength=1.0 (incl. buf copy) |
| `cube_lut_apply` | `synth_512x512_cube3d_33_trilin` (512×512) | `lut_3d_33_trilinear` | 7.62 ms | 34.42 | linear_srgb strength=1.0 (incl. buf copy) |
| `cube_lut_apply` | `synth_512x512_cube1d_1024` (512×512) | `lut_1d_1024_linear` | 4.82 ms | 54.34 | linear_srgb strength=1.0 (incl. buf copy) |
| `contact_sheet_compose` | `synth_16x256_4x4_fit` (16×256×256) | `grid_4x4_fit_badges` | 12.57 ms | 5.21 | 16 cells -> 786x786 RGBA8 (2471184 B, border+badges) |
| `contact_sheet_compose` | `synth_16x256_4x4_focus_crop` (16×256×256) | `grid_4x4_focus_crop_badges` | 3.78 ms | 17.34 | 16 cells -> 786x786 RGBA8 (2471184 B, border+badges) |
| `raw_multicam_ingest` | `synth_multicam_4x252x192_dng` (4×252×192) | `rggb_bggr_grbg_xtrans_smartraw` | 110.27 ms | 0.44 | 4 DNG bodies (RGGB/BGGR/GRBG/X-Trans): probe+cluster+decode+SmartRAW Neutral |
| `mudroom_pipeline_batch` | `synth_mudroom_4x252x192_dng` (4×252×192) | `probe_smartraw_lut_proof_srcset_sheet_xmp` | 185.38 ms | 0.26 | 4 DNGs -> 16 srcset outputs (315722 B) + 2x2 sheet + 4 clean XMP merges |

**M25 Style-Match & Editorial Geometry (`style_match_sota`)** (`run-m27-sota-527ada5559f1`, 1T in-process):

| Input (dims) | Engine | Median | MP/s | PSNR (dB) | ΔE00 (mean/max) | Parity | Notes |
|---|---|---:|---:|---:|---:|---|---|
| `synth_style_fit_single_pair_256x256` (256×256) | libimg StyleProfile Fit (1-pair) | 508.65 ms | 0.13 | 49.80 | 0.17 / 2.55 | `verified` | fit_style_from_raw_pairs(single_pair, lut_size=17); de00_mean=0.169; de00_max=2.549 |
| `synth_style_apply_6stage_256x256` (256×256) | libimg StyleProfile Apply (6-stage) | 53.29 ms | 1.23 | — | — | `verified` | raw_edit+vignette+halation+curve+lut17+clarity+sharpen+grain (deterministic seed=2025) |
| `synth_geom_single_pass_256x256` (256×256) | libimg Geometry Single-Pass (CPU) | 32.90 ms | 1.99 | — | — | `verified` | k1=-0.06 k2=0.01 keystone=(4,-2) rot=3.5deg scale=1.08 auto_crop -> 256x256 |
| `synth_geom_roundtrip_256x256` (256×256) | libimg Geometry Single-Pass (CPU) | 63.59 ms | 1.03 | 79.23 | — | `verified` | rot +15deg then -15deg (Lanczos3); central 50% ROI accuracy |

**M26 Pure-Image Manipulation Primitives (`m26_grade_sota`, `m26_blend_sota`, `m26_spatial_sota`)** (`run-m27-sota-527ada5559f1`, in-process `RgbaF32`, buffer-poisoned & full-frame SHA-256 verified, dedicated `libimg-m26-*` engine IDs preserving all prior scoreboard denominators; `vs Ref` = same-input `reference` 1T / row; `MP/s` is SQLite `src_mp_s` = single-frame `W×H / median` for `24×512×512`):

| Workload | Input (dims) | Engine (Thr) | Median | MP/s | vs Ref | maxΔ | Parity | Notes |
|---|---|---|---:|---:|---:|---:|---|---|
| `m26_grade_sota` | `synth_grade_chain_4096x4096` (4096×4096) | libimg Grade Safe 1T (1T) | 5.37 s | 3.12 | 1.00× | — | `reference` | in-place fused PointwiseGradeChain; reset & SHA-256 outside timing |
| `m26_grade_sota` | `synth_grade_chain_4096x4096` (4096×4096) | libimg Grade SIMD 1T (1T) | 843.14 ms | 19.90 | 6.37× | 0.000e0 | `bit_exact` | in-place fused PointwiseGradeChain; reset & SHA-256 outside timing |
| `m26_grade_sota` | `synth_grade_chain_4096x4096` (4096×4096) | libimg Grade SIMD MT (8T) | 109.71 ms | 152.93 | 49.0× | 0.000e0 | `bit_exact` | in-place fused PointwiseGradeChain (8T); reset & SHA-256 outside timing |
| `m26_grade_sota` | `synth_grade_chain_4096x4096` (4096×4096) | libimg Baked 65^3 LUT 1T (1T) | 170.23 ms | 98.56 | 31.6× | 8.457e-03 | `within_tol` | in-place baked 65^3 tetrahedral LUT (bake=75.37ms); err vs fused chain; reset outside timing |
| `m26_grade_sota` | `synth_grade_chain_4096x4096` (4096×4096) | libimg Baked 65^3 LUT MT (8T) | 29.14 ms | 575.84 | 184.4× | 0.000e0 | `bit_exact` | in-place baked 65^3 tetrahedral LUT (8T); bit-exact vs 1T LUT (max_abs=8.457e-3 vs fused) |
| `m26_blend_sota` | `synth_blend_softlight_sp10_4096x4096` (4096×4096) | libimg Blend Dense Safe 1T (1T) | 85.79 ms | 195.56 | 1.00× | — | `reference` | in-place dense SoftLight; tiles e=220/u=4/p=32/total=256; reset outside timing |
| `m26_blend_sota` | `synth_blend_softlight_sp10_4096x4096` (4096×4096) | libimg Blend Dense SIMD 1T (1T) | 11.87 ms | 1413.64 | 7.23× | 0.000e0 | `bit_exact` | in-place dense SoftLight; tiles e=220/u=4/p=32/total=256; reset outside timing |
| `m26_blend_sota` | `synth_blend_softlight_sp10_4096x4096` (4096×4096) | libimg Blend Dense SIMD MT (8T) | 4.48 ms | 3745.17 | 19.2× | 0.000e0 | `bit_exact` | in-place dense SoftLight (8T); tiles e=220/u=4/p=32/total=256; reset outside timing |
| `m26_blend_sota` | `synth_blend_softlight_sp10_4096x4096` (4096×4096) | libimg Blend Sparse 10% MT (8T) | 1.87 ms | 8966.69 | 45.9× | 0.000e0 | `bit_exact` | in-place sparse 256x256 tiled SoftLight (8T); tiles e=220/u=4/p=32/total=256; reset outside timing |
| `m26_blend_sota` | `synth_blend_all24_512x512` (24×512×512) | libimg 24-Blend Safe 1T (1T) | 216.04 ms | 1.21 | 1.00× | — | `reference` | all 24 BlendMode::ALL (Straight, opacity=0.8); reset & SHA-256 outside timing |
| `m26_blend_sota` | `synth_blend_all24_512x512` (24×512×512) | libimg 24-Blend SIMD 1T (1T) | 27.52 ms | 9.52 | 7.85× | 0.000e0 | `bit_exact` | all 24 BlendMode::ALL (Straight, opacity=0.8); 24/24 bit-exact |
| `m26_blend_sota` | `synth_blend_all24_512x512` (24×512×512) | libimg 24-Blend SIMD MT (8T) | 21.64 ms | 12.12 | 9.99× | 0.000e0 | `bit_exact` | all 24 BlendMode::ALL (8T, Straight, opacity=0.8); 24/24 bit-exact |
| `m26_spatial_sota` | `synth_usm_s2_4096x4096` (4096×4096) | libimg SpatialFx Safe 1T (1T) | 622.97 ms | 26.93 | 1.00× | — | `reference` | halo-tiled 256x256; poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_usm_s2_4096x4096` (4096×4096) | libimg SpatialFx SIMD 1T (1T) | 343.27 ms | 48.88 | 1.81× | 0.000e0 | `bit_exact` | halo-tiled 256x256; poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_usm_s2_4096x4096` (4096×4096) | libimg SpatialFx SIMD MT (8T) | 55.33 ms | 303.25 | 11.3× | 0.000e0 | `bit_exact` | halo-tiled 256x256 (8T); poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_usm_s2_4096x4096` (4096×4096) | libimg SpatialFx Sparse 10% MT (8T) | 8.92 ms | 1880.96 | 69.8× | 0.000e0 | `bit_exact` | sparse halo-tiled (8T); tiles e=220/u=4/p=32/total=256; active tiles exact vs dense, empty tiles sentinel-verified |
| `m26_spatial_sota` | `synth_median3_4096x4096` (4096×4096) | libimg SpatialFx Safe 1T (1T) | 437.58 ms | 38.34 | 1.00× | — | `reference` | exact 3x3 sorting network; poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_median3_4096x4096` (4096×4096) | libimg SpatialFx SIMD 1T (1T) | 115.86 ms | 144.81 | 3.78× | 0.000e0 | `bit_exact` | exact 3x3 sorting network; poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_median3_4096x4096` (4096×4096) | libimg SpatialFx SIMD MT (8T) | 20.78 ms | 807.39 | 21.1× | 0.000e0 | `bit_exact` | exact 3x3 sorting network (8T); poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_guided_r4_4096x4096` (4096×4096) | libimg SpatialFx Safe 1T (1T) | 730.46 ms | 22.97 | 1.00× | — | `reference` | O(1)-radius box-guided f64; poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_guided_r4_4096x4096` (4096×4096) | libimg SpatialFx Safe MT (8T) | 113.24 ms | 148.16 | 6.45× | 0.000e0 | `bit_exact` | O(1)-radius box-guided f64 (8T); poisoned output & SHA-256 outside timing |
| `m26_spatial_sota` | `synth_bandpass_3b_4096x4096` (4096×4096) | libimg SpatialFx SIMD MT (8T) | 155.22 ms | 108.09 | — | 0.000e0 | `bit_exact` | 3-band telescoping DoG (8T); bit-exact vs 1T Safe; poisoned output |

**M27 Stateless Image AI & `wgpu` Tensor Compute (`m27_ai_sota`, `wgpu_m27_ai`)** (`run-m27-sota-527ada5559f1`, `libimg-bench ai --profile full --runs 3 --warmup 1 --mt-threads 12` on `taskset -c 0-11`, `rustc 1.93.0 --release`, `wgpu` on Lavapipe `llvmpipe`, `vram_cap_bytes = NULL`, dedicated `libimg-m27-*` engine IDs preserving all prior scoreboard denominators; `parse_header` measures zero-copy header validation only in `headers/s`, and `parse_decode_f32` reports decoded `f32` output `MiB/s` = `2×` packed wire size for `F16`/`BF16`; `vs Ref` = same-input `reference` 1T / row):

| Workload | Input | Engine | Thr | Median | vs Ref | Throughput | Peak Live | maxΔ | Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `m27_ai_sota` | `safetensors_f32` | libimg AI SafeTensors Header (1T) | 1T | 1.9 µs | — | 520833.33 headers/s | — | — | `verified` |
| `m27_ai_sota` | `safetensors_f32` | libimg AI SafeTensors Decode f32 (1T) | 1T | 5.70 ms | — | 2805.94 MiB/s (decoded f32) | 16.00 MiB | — | `verified` |
| `m27_ai_sota` | `safetensors_f16` | libimg AI SafeTensors Header (1T) | 1T | 1.9 µs | — | 529380.62 headers/s | — | — | `verified` |
| `m27_ai_sota` | `safetensors_f16` | libimg AI SafeTensors Decode f32 (1T) | 1T | 8.20 ms | — | 1951.76 MiB/s (decoded f32) | 16.00 MiB | — | `verified` |
| `m27_ai_sota` | `safetensors_bf16` | libimg AI SafeTensors Header (1T) | 1T | 1.9 µs | — | 523560.21 headers/s | — | — | `verified` |
| `m27_ai_sota` | `safetensors_bf16` | libimg AI SafeTensors Decode f32 (1T) | 1T | 4.31 ms | — | 3715.63 MiB/s (decoded f32) | 16.00 MiB | — | `verified` |
| `m27_ai_sota` | `umeyama_align_112x112` | libimg AI CPU 1T | 1T | 61.11 ms | — | 1636.50 crops/s | 0.19 MiB | — | `verified` |
| `m27_ai_sota` | `clip_bpe_tokenize_1000` | libimg AI CPU 1T | 1T | 8.98 ms | — | 111368.14 prompts/s | 0.37 MiB | — | `verified` |
| `m27_ai_sota` | `cosine_topk_100000x512` | libimg AI Safe 1T (ref) | 1T | 13.82 ms | 1.00× | 7233456.18 vecs/s | — | — | `reference` |
| `m27_ai_sota` | `cosine_topk_100000x512` | libimg AI SIMD 1T | 1T | 13.50 ms | 1.02× | 7404698.38 vecs/s | — | 0.000e0 | `bit_exact` |
| `m27_ai_sota` | `cosine_topk_100000x512` | libimg AI SIMD 12T | 12T | 4.50 ms | 3.07× | 22231114.67 vecs/s | — | 0.000e0 | `bit_exact` |
| `wgpu_m27_ai` | `cosine_topk_32000x512` | libimg AI CPU SIMD 1T (ref) | 1T | 4.82 ms | 1.00× | 6642545.92 vecs/s | — | — | `reference` |
| `wgpu_m27_ai` | `cosine_topk_32000x512` | libimg wgpu AI (e2e) | 1T | 61.34 ms | 0.08× | 521640.96 vecs/s | 62.75 MiB | 8.941e-08 | `within_tol` |
| `wgpu_m27_ai` | `cosine_topk_32000x512` | libimg wgpu AI (resident) | 1T | 12.70 ms | 0.38× | 2520278.59 vecs/s | 62.75 MiB | 8.941e-08 | `within_tol` |
| `wgpu_m27_ai` | `graph_320x320_conv_dw_lin` | libimg AI CPU SIMD 1T (ref) | 1T | 110.41 ms | 1.00× | 9.06 img/s | 37.50 MiB | — | `reference` |
| `wgpu_m27_ai` | `graph_320x320_conv_dw_lin` | libimg AI SIMD 12T | 12T | 35.45 ms | 3.11× | 28.21 img/s | 37.50 MiB | 0.000e0 | `bit_exact` |
| `wgpu_m27_ai` | `graph_320x320_conv_dw_lin` | libimg wgpu AI (cold compile+upload) | 1T | 281.83 ms | 0.39× | 3.55 img/s | 41.87 MiB | 2.384e-07 | `within_tol` |
| `wgpu_m27_ai` | `graph_320x320_conv_dw_lin` | libimg wgpu AI (steady cached) | 1T | 250.40 ms | 0.44× | 3.99 img/s | 41.87 MiB | 2.384e-07 | `within_tol` |
| `wgpu_m27_ai` | `graph_320x320_conv_dw_lin` | libimg wgpu AI (steady uncached) | 1T | 255.19 ms | 0.43× | 3.92 img/s | 41.87 MiB | 2.384e-07 | `within_tol` |
| `wgpu_m27_ai` | `clip_text_image_e2e_l77_d128` | libimg AI CPU SIMD 1T (ref) | 1T | 27.96 ms | 1.00× | 286.10 queries/s | — | — | `reference` |
| `wgpu_m27_ai` | `clip_text_image_e2e_l77_d128` | libimg AI SIMD 12T | 12T | 23.92 ms | 1.17× | 334.52 queries/s | — | 0.000e0 | `bit_exact` |
| `wgpu_m27_ai` | `clip_text_image_e2e_l77_d128` | libimg wgpu AI (e2e) | 1T | 195.51 ms | 0.14× | 40.92 queries/s | — | 1.714e-07 | `within_tol` |

**2D-Tiled `wgpu` SmartRAW, Color Compute, Fused `RgbaF32` Mega-Pipeline, `StyleProfile`/`Geometry` & M26 Ops (51.1 MP `fuji_gfx50s`, X-Trans/DCP, `.cube` LUT, ICC Soft-Proof, Sharpen, `rgba_mega`/`sharpen_mega`, `wgpu_style_geom`, `wgpu_m26_ops` & `1024×768` Seam Crops)** (`run-m27-sota-527ada5559f1`; real-RAW `fuji_gfx50s`/`fuji_xt2` rows marked `†` retained from M21 `run-m21-sota-365acf2534a2` — `raw.pixls.us` outage, not re-measured on `527ada55`; see outage note for `crates/libimg-wgpu` diff, Lavapipe `llvmpipe` on `taskset -c 0-7` vs. 1T CPU, 57 built-in (41 image + 16 tensor; tensor rows in M27 table above) + 4 direct WGSL shaders, `vram_live_bytes = 0` after every run):

| Pipeline | Input (dims) | Engine | Median | Peak VRAM | Cap | Tiles (inner/halo) | Seam maxΔ | CPU maxΔ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `synth_xtrans_directional` | `synth_xtrans_chart_252x192` (252×192) | libimg CPU 1T (ref) | 1.97 ms | — | — | — | — | — |
| `synth_xtrans_directional` | `synth_xtrans_chart_252x192` (252×192) | libimg wgpu 2D-Tiled | 10.98 ms | 1.16 MiB | — | 4 (126/+10) | 0.000e0 | 1.669e-06 |
| `synth_xtrans_markesteijn` | `synth_xtrans_chart_252x192` (252×192) | libimg CPU 1T (ref) | 9.17 ms | — | — | — | — | — |
| `synth_xtrans_markesteijn` | `synth_xtrans_chart_252x192` (252×192) | libimg wgpu 2D-Tiled | 35.71 ms | 1.53 MiB | — | 4 (126/+15) | 0.000e0 | 5.484e-06 |
| `synth_xtrans_markesteijn_dcp` | `synth_xtrans_chart_252x192` (252×192) | libimg CPU 1T (ref) | 21.24 ms | — | — | — | — | — |
| `synth_xtrans_markesteijn_dcp` | `synth_xtrans_chart_252x192` (252×192) | libimg wgpu 2D-Tiled | 44.80 ms | 1.54 MiB | — | 4 (126/+15) | 0.000e0 | 2.012e-06 |
| `synth_cube_lut` | `synth_rgba_f32_512x512` (512×512) | libimg CPU 1T (ref) | 20.50 ms | — | — | — | — | — |
| `synth_cube_lut` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu 2D-Tiled | 13.70 ms | 0.81 MiB | — | 16 (128/+0) | 0.000e0 | 9.537e-07 |
| `synth_icc_softproof` | `synth_p3_to_srgb_512x512` (512×512) | libimg CPU 1T (ref) | 36.18 ms | — | — | — | — | — |
| `synth_icc_softproof` | `synth_p3_to_srgb_512x512` (512×512) | libimg wgpu 2D-Tiled | 29.03 ms | 1.03 MiB | — | 16 (128/+0) | 0.000e0 | 0.000e0 |
| `synth_sharpen` | `synth_matte_300ppi_512x512` (512×512) | libimg CPU 1T (ref) | 7.26 ms | — | — | — | — | — |
| `synth_sharpen` | `synth_matte_300ppi_512x512` (512×512) | libimg wgpu 2D-Tiled | 23.41 ms | 1.10 MiB | — | 16 (128/+4) | 0.000e0 | 0.000e0 |
| `synth_mega_pointwise` | `synth_rgba_f32_512x512` (512×512) | libimg CPU 1T (mega ref) | 54.52 ms | — | — | — | — | — |
| `synth_mega_pointwise` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega 2D-Tiled | 24.63 ms | 0.96 MiB | — | 16 (128/+0) | 0.000e0 | 9.537e-07 |
| `synth_mega_pointwise` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega Workspace | 16.53 ms | 12.21 MiB | — | 1 (512/+0) | 0.000e0 | 9.537e-07 |
| `synth_mega_sharpen` | `synth_rgba_f32_512x512` (512×512) | libimg CPU 1T (mega ref) | 27.94 ms | — | — | — | — | — |
| `synth_mega_sharpen` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega 2D-Tiled | 26.66 ms | 1.44 MiB | — | 16 (128/+4) | 0.000e0 | 1.013e-06 |
| `synth_mega_sharpen` | `synth_rgba_f32_512x512` (512×512) | libimg wgpu Mega Workspace | 17.86 ms | 20.06 MiB | — | 1 (512/+0) | 0.000e0 | 1.013e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg Style+Geom CPU 1T | 229.76 ms | — | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom Split | 75.48 ms | 24.06 MiB | — | — | — | 4.292e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom Fused | 68.07 ms | 24.06 MiB | — | — | — | 4.292e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom WS Warm | 66.92 ms | 24.06 MiB | — | — | — | 4.292e-06 |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom -> BGRA8 P3 | 69.19 ms | 34.06 MiB | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_geom_512x512` (512×512) | libimg wgpu Style+Geom -> RGBA16F P3 | 66.52 ms | 36.06 MiB | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_tiled_512x512` (512×512) | libimg Style+Geom CPU 1T | 194.54 ms | — | — | — | — | — |
| `wgpu_style_geom` | `synth_rgba_style_tiled_512x512` (512×512) | libimg wgpu Style6 2D-Tiled | 116.69 ms | 2.62 MiB | — | 16 (128/+23) | 0.000e0 | 4.530e-06 |
| `wgpu_style_geom` | `synth_raw_style_geom_512x512` (512×512) | libimg Style+Geom CPU 1T | 218.85 ms | — | — | — | — | — |
| `wgpu_style_geom` | `synth_raw_style_geom_512x512` (512×512) | libimg wgpu RAW->Style+Geom Fused | 77.06 ms | 21.06 MiB | — | — | — | 3.219e-06 |
| `wgpu_style_geom` | `synth_raw_style_geom_512x512` (512×512) | libimg wgpu RAW->Style+Geom WS Warm | 73.93 ms | 21.06 MiB | — | — | — | 3.219e-06 |
| `wgpu_m26_ops` | `synth_m26_grade_1024x1024` (1024×1024) | libimg M26 CPU 1T | 59.09 ms | — | — | — | — | — |
| `wgpu_m26_ops` | `synth_m26_grade_1024x1024` (1024×1024) | libimg wgpu M26 Grade | 39.10 ms | 48.06 MiB | — | — | — | 0.000e0 |
| `wgpu_m26_ops` | `synth_m26_blend_sp10_2048x2048` (2048×2048) | libimg M26 CPU 1T | 10.51 ms | — | — | — | — | — |
| `wgpu_m26_ops` | `synth_m26_blend_sp10_2048x2048` (2048×2048) | libimg wgpu M26 Blend Dense | 215.56 ms | 208.00 MiB | — | — | — | 0.000e0 |
| `wgpu_m26_ops` | `synth_m26_blend_sp10_2048x2048` (2048×2048) | libimg wgpu M26 Blend Sparse | 215.46 ms | 208.00 MiB | — | 64 (256/+0) | — | 0.000e0 |
| `wgpu_m26_ops` | `synth_m26_usm_s2_1024x1024` (1024×1024) | libimg M26 CPU 1T | 23.25 ms | — | — | — | — | — |
| `wgpu_m26_ops` | `synth_m26_usm_s2_1024x1024` (1024×1024) | libimg wgpu M26 UnsharpMask | 69.91 ms | 64.00 MiB | — | — | — | 0.000e0 |
| `wgpu_m26_ops` | `synth_m26_guided_r4_1024x1024` (1024×1024) | libimg M26 CPU 1T | 39.60 ms | — | — | — | — | — |
| `wgpu_m26_ops` | `synth_m26_guided_r4_1024x1024` (1024×1024) | libimg wgpu M26 GuidedFilter | 133.06 ms | 96.00 MiB | — | — | — | 1.192e-07 |
| `wgpu_m26_ops` | `synth_m26_batch_8x1024x1024` (1024×1024) | libimg wgpu Batch Sequential | 451.83 ms | 96.06 MiB | — | — | — | — |
| `wgpu_m26_ops` | `synth_m26_batch_8x1024x1024` (1024×1024) | libimg wgpu Batch Overlapped | 293.99 ms | 96.06 MiB | — | — | — | 0.000e0 |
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

**Burst HDR & Denoise RAW Merge (incl. Sub-Pixel CPU/GPU)** (`run-m27-sota-527ada5559f1`, pure-image `forbid_unsafe`, `n = 5`):

| Workload | Input (dims) | Engine | Frames | Median | MP/s | PSNR (dB) | RMSE | HL RMSE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `burst_1f_ref` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 1 | 3.33 ms | 236.24 | 43.18 | 0.00693 | 2.5359 |
| `burst_3f_hdr` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 3 | 78.99 ms | 9.96 | 44.85 | 0.00572 | 0.0555 |
| `burst_5f_align_ghost` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 5 | 150.04 ms | 5.24 | 49.61 | 0.00331 | 0.4503 |
| `burst_8f_denoise` | `synth_burst_bayer_1024x768` (1024×768) | libimg Burst HDR | 8 | 255.54 ms | 3.08 | 52.22 | 0.00245 | 2.5359 |
| `burst_3f_hdr` | `synth_burst_xtrans_1020x768` (1020×768) | libimg Burst HDR | 3 | 84.36 ms | 9.29 | 44.80 | 0.00576 | 0.0554 |
| `burst_3f_hdr` | `synth_burst_bayer_2048x1536` (2048×1536) | libimg Burst HDR | 3 | 411.12 ms | 7.65 | 44.88 | 0.00570 | 0.0555 |
| `burst_3f_subpixel_hdr` | `synth_burst_bayer_192x128` (192×128) | libimg Burst HDR Sub-Pixel (CPU) | 3 | 13.89 ms | 1.77 | 66.04 | 0.00050 | 0.3309 |
| `burst_3f_subpixel_hdr` | `synth_burst_bayer_192x128` (192×128) | libimg Burst HDR Sub-Pixel (wgpu) | 3 | 19.65 ms | 1.25 | 66.04 | 0.00050 | 0.3309 |

**WASM Brotli-9 Bundle Sizes** (`run-m27-sota-527ada5559f1`, pre-`wasm-bindgen` `libimg_wasm.wasm`, `brotli 1.2.0` q9, built with `--remap-path-prefix=<repo>=/libimg` for path-independent parity; all **`12/12`** cells (incl. `release/full_raw_hdr`) are `byte_eq = True`, `raw/code/data = +0 B`, `bg_br9 = +0 B`, `dts_eq = True` vs. `7afd3de7e1ed`, and all **`8/8`** `minimal`/`web_default` builds are `raw`/`br9 = +0 B` vs. M26 `3f5ab75aa428`; `full_raw_hdr` `wasm-release` holds at **`895,126 B`** (`< 900,000 B`, post-`wasm-bindgen` `_bg` `878,427 B`, `+0 B` vs. M26) on `rustc 1.101.0` and **`911,954 B`** (`_bg` `896,159 B`, `+0 B` vs. M26) on `rustc 1.93.0`):

| Artifact | Toolchain | Raw (B) | Brotli-9 (B) | Δ vs M26 br9 | Cap (B) | % of Cap |
|---|---|---:|---:|---:|---:|---:|
| `minimal_release` | `rustc 1.93.0` | 856,341 | 226,489 | +0 B | — | — |
| `minimal_release` | `rustc 1.101.0` | 772,304 | 215,507 | +0 B | — | — |
| `web_default_release` | `rustc 1.93.0` | 1,276,710 | 343,532 | +0 B | — | — |
| `web_default_release` | `rustc 1.101.0` | 1,146,124 | 325,780 | +0 B | — | — |
| `full_raw_hdr_wasm_release` | `rustc 1.93.0` | 2,781,422 | 911,954 | +0 B | 1,572,864 | 58.0% |
| `full_raw_hdr_wasm_release` | `rustc 1.101.0` | 2,637,764 | 895,126 | +0 B | 1,572,864 | 56.9% |
| `minimal_wasm_release` | `rustc 1.93.0` | 550,633 | 176,784 | +0 B | 256,000 | 69.1% |
| `minimal_wasm_release` | `rustc 1.101.0` | 529,049 | 173,007 | +0 B | 256,000 | 67.6% |
| `web_default_wasm_release` | `rustc 1.93.0` | 804,831 | 258,514 | +0 B | 614,400 | 42.1% |
| `web_default_wasm_release` | `rustc 1.101.0` | 771,028 | 252,683 | +0 B | 614,400 | 41.1% |

**Chrome `159.0.8154.112` V8 `wasm32::simd128` (`28/28` Kernels Verified)** (`run-m27-sota-527ada5559f1`, `n = 9`, `--no-liftoff`, `+simd128` `active_isa = WasmSimd128` vs. separate `-simd128` scalar build and same-module `+simd128` scalar `vs_ss` recorded in `sota_results.notes`):

| Kernel | Cases | `1.93` simd / scalar | `1.93` ratio (`vs_ss`) | `1.101` simd / scalar | `1.101` ratio (`vs_ss`) | maxΔ |
|---|---:|---:|---:|---:|---:|---:|
| `bayer_amaze_hv_row_f32` | 52 | 7.74 / 24.64 ms | 3.18× (3.20×) | 6.73 / 22.07 ms | 3.28× (3.31×) | 0.000e0 |
| `bayer_amaze_var_row_f32` | 26 | 5.38 / 28.79 ms | 5.35× (1.20×) | 5.38 / 28.88 ms | 5.37× (1.21×) | 0.000e0 |
| `bayer_rcd_green_row_f32` | 26 | 23.24 / 36.80 ms | 1.58× (1.57×) | 25.89 / 35.02 ms | 1.35× (1.35×) | 0.000e0 |
| `bayer_rcd_vh_dir_row_f32` | 26 | 9.46 / 25.77 ms | 2.72× (3.24×) | 9.80 / 23.73 ms | 2.42× (1.23×) | 0.000e0 |
| `crx_clamp_i32_to_u16` | 156 | 2.15 / 12.95 ms | 6.02× (3.15×) | 1.81 / 12.49 ms | 6.90× (3.36×) | 0.000e0 |
| `crx_dequant_qp_row_i32` | 156 | 4.95 / 13.86 ms | 2.80× (2.81×) | 5.08 / 13.70 ms | 2.70× (2.63×) | 0.000e0 |
| `crx_dequant_row_i32` | 208 | 2.34 / 10.20 ms | 4.36× (4.46×) | 3.62 / 16.59 ms | 4.59× (6.45×) | 0.000e0 |
| `crx_inv53_h_i32` | 156 | 3.58 / 49.09 ms | 13.7× (14.56×) | 3.38 / 46.74 ms | 13.9× (10.32×) | 0.000e0 |
| `crx_inv53_v_even_i32` | 26 | 3.83 / 25.61 ms | 6.69× (2.06×) | 4.01 / 25.21 ms | 6.28× (2.01×) | 0.000e0 |
| `crx_inv53_v_odd_i32` | 26 | 3.88 / 23.67 ms | 6.11× (1.17×) | 3.79 / 23.55 ms | 6.21× (1.14×) | 0.000e0 |
| `rw2_unpack_lsb14_9_u16` | 128 | 1.28 / 3.00 ms | 2.33× (2.34×) | 1.27 / 2.98 ms | 2.35× (2.44×) | 0.000e0 |
| `av1_quantize_block` | 398 | 6.32 / 10.09 ms | 1.60× (1.59×) | 6.48 / 10.29 ms | 1.59× (1.66×) | 0.000e0 |
| `av1_sad_u16` | 28 | 1.73 / 12.93 ms | 7.49× (3.69×) | 1.80 / 12.39 ms | 6.86× (3.55×) | 0.000e0 |
| `av1_satd_u16` | 21 | 1.35 / 6.88 ms | 5.07× (5.19×) | 1.62 / 8.39 ms | 5.18× (4.85×) | 0.000e0 |
| `av1_sse_i32` | 26 | 3.42 / 12.16 ms | 3.56× (1.42×) | 3.44 / 11.93 ms | 3.47× (1.35×) | 0.000e0 |
| `av1_rgb8_to_yuv444_row` | 182 | 9.11 / 47.09 ms | 5.17× (4.95×) | 6.40 / 54.92 ms | 8.58× (8.79×) | 0.000e0 |
| `av1_rgb8_to_yuv420_pair` | 79 | 8.04 / 50.83 ms | 6.32× (6.76×) | 5.26 / 51.95 ms | 9.87× (9.12×) | 0.000e0 |
| `rgba_blend_over_u8` | 126 | 16.65 / 21.71 ms | 1.30× (1.36×) | 12.35 / 23.52 ms | 1.91× (1.94×) | 0.000e0 |
| `rgba_diff_bounds_u8` | 151 | 4.27 / 10.15 ms | 2.38× (2.38×) | 3.98 / 10.45 ms | 2.63× (2.77×) | 0.000e0 |
| `rgba_to_rgb_copy` | 93 | 5.58 / 11.22 ms | 2.01× (1.95×) | 5.76 / 10.71 ms | 1.86× (1.89×) | 0.000e0 |
| `gif_composite_indexed_row` | 120 | 3.38 / 8.95 ms | 2.65× (2.71×) | 3.35 / 8.63 ms | 2.58× (2.53×) | 0.000e0 |
| `cube_lut_3d_tetra_rgba_f32` | 130 | 11.49 / 22.86 ms | 1.99× (1.98×) | 11.66 / 23.36 ms | 2.00× (1.98×) | 0.000e0 |
| `pointwise_grade_rgba_f32` | 104 | 25.88 / 57.88 ms | 2.24× (2.27×) | 25.82 / 57.96 ms | 2.24× (2.23×) | 0.000e0 |
| `blend_mode_rgba_f32` | 170 | 8.88 / 33.26 ms | 3.74× (3.60×) | 8.96 / 33.41 ms | 3.73× (3.67×) | 0.000e0 |
| `mask_eval_f32` | 104 | 14.58 / 38.53 ms | 2.64× (1.10×) | 14.64 / 37.84 ms | 2.58× (1.05×) | 0.000e0 |
| `convolve_sym_h_rgba_f32` | 144 | 5.61 / 18.64 ms | 3.32× (1.93×) | 4.82 / 13.94 ms | 2.89× (1.31×) | 0.000e0 |
| `convolve_sym_v_rgba_f32` | 181 | 4.83 / 15.67 ms | 3.24× (1.08×) | 5.00 / 15.79 ms | 3.16× (1.15×) | 0.000e0 |
| `median3x3_row_rgba_f32` | 104 | 33.38 / 204.93 ms | 6.14× (4.79×) | 31.91 / 199.04 ms | 6.24× (3.94×) | 0.000e0 |

Summary: **`6,294`** total parity cases (`56/56` `bit_exact`, `maxΔ = 0.000e0`); vs. `-simd128` scalar **`56W/0T/0L`** (**`3.60×`** geomean, peak **`13.85×`**); vs. same-module `+simd128` scalar **`56W/0T/0L`** (**`2.54×`** geomean, min **`1.05×`**).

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

These analytical roofline estimates are **never** written to `data/benchmarks.sqlite` and **never** consulted by `TargetCapabilities::detect()`; `SimulationTarget::ALL` includes **22** offline M1–M6 presets (21 shipped Base/Pro/Max/Ultra tiers including `m2-max-30c`, `m2-max-38c`, `m5-ultra`, and `m6`, plus 1 speculative `m6-max-placeholder`; `M5`/`M6` and placeholder carry `microarch_estimated = true`; inspect with `libimg-bench simulate --list-targets`). On `convolve_sep_r12_rgba_f32`, the model shows `8P+0E` at `2.784 ms` (`7.97×`), whereas `12T` (`8P+4E`) drops to `5.654 ms` (`3.92×`) under a static equal-strip barrier (E-core straggler) vs. `2.400 ms` (`9.24×`) under ideal dynamic work stealing; in the `convolve_h` `r = 20` workgroup sweep, `32×8` (`9,380 B` shared) lifts modeled SRAM-limited occupancy from `33.3%` (`16×16`, `14,500 B`) to `50.0%` within the `16 KiB` budget. Run [`scripts/bench_apple_silicon.sh`](../scripts/bench_apple_silicon.sh) locally on a MacBook (zero `sshd`, optional `sips`/ImageIO and `dcraw_emu` probes) to collect real Apple Silicon measurements into an isolated directory.

Pushes to `main` automatically publish both the Rustdoc reference (`/api/libimg/`) and the benchmark dashboard (`/bench/`) to GitHub Pages via [`.github/workflows/pages.yml`](../.github/workflows/pages.yml).
