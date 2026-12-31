# Testing Guide

All workspace tests run offline against `Cargo.lock` with zero network access
and at default `cargo test` parallelism (no `RUST_TEST_THREADS` override
required). Once dependencies are cached in Cargo, use
[`scripts/test-subset`](../scripts/test-subset) to run focused slices or the
full workspace.

## Subset Runner (`scripts/test-subset`)

```bash
# List available subsets and verify the workspace partition
scripts/test-subset --list
scripts/test-subset --check

# Run a single domain subset or cross-crate profile
scripts/test-subset core
scripts/test-subset ops
scripts/test-subset diff
scripts/test-subset prop
scripts/test-subset fuzz-replay

# Forward libtest filters or flags after `--`
scripts/test-subset ops -- spatial_ops
scripts/test-subset gpu -- --nocapture
scripts/test-subset diff -- --nocapture

# Scale proptest iterations on the property-based profile
PROPTEST_CASES=256 scripts/test-subset prop

# Forward cargo-test flags (such as --test or --features) before `--`
scripts/test-subset codecs --test avif_isobmff -- avif_brand
scripts/test-subset ops --features libimg-hal/parallel,libimg-hal/simd
scripts/test-subset core --features libimg/parallel,libimg/simd,libimg/wgpu
scripts/test-subset bench --test sqlite_and_dashboard
```

The script resolves the repository root automatically (so it can be invoked from
any subdirectory) and executes `cargo test --offline --locked <packages> ...`.
`scripts/test-subset --check` parses `Cargo.toml` to verify that the seven
domain subsets strictly partition every workspace member (no missing, extra, or
duplicate crates) and that every integration test target referenced by `diff`,
`prop`, and `fuzz-replay` exists unambiguously on disk.

### Subsets

The seven domain subsets partition all 19 workspace crates; `fast` and `all`
compose them from shared crate arrays for inner-loop and full-workspace runs,
and `diff`, `prop`, and `fuzz-replay` select focused cross-crate integration
test profiles:

| Subset | Crates / Scope | Notes |
|---|---|---|
| `core` | `libimg-core`, `libimg-io`, `libimg-store`, `libimg-ir`, `libimg-test`, `libimg` | Core types, budgets, I/O, store, IR, fixtures, and top-level facade (default features). |
| `ops` | `libimg-ops`, `libimg-simd`, `libimg-hal`, `libimg-ai` | Point/color/spatial/compose ops, isolated SIMD kernels, CPU HAL, and stateless opt-in `libimg-ai`. Pass `--features libimg-hal/parallel,libimg-hal/simd` for optional HAL features. |
| `codecs` | `libimg-codec` | All 19 built-in codec families (20 codec features incl. `jpeg_encode` and `jxl`; 17 integration test targets), streaming codecs, and `B1–B10` preflight guards. |
| `raw` | `libimg-raw` | Clean-room DNG and vendor camera RAW (`CR2`, `NEF`, `ARW`, `ORF`, `RW2`, `RAF`) decoding, demosaicing (incl. RCD and X-Trans 6×6), and camera TOML profiles. (Packed RAW Bayer in `libimg-codec` lives in `scripts/test-subset codecs --test raw_bayer`; end-to-end vendor RAW dispatch/adversarial tests live in `crates/libimg/tests/m6_raw_formats.rs`.) |
| `gpu` | `libimg-wgpu` | `naga` WGSL validation and `wgpu` compute/timing tests. Requires a Vulkan (e.g. Mesa Lavapipe), Metal, or DX12 adapter. |
| `bindings` | `libimg-ffi`, `libimg-py`, `libimg-wasm`, `libimg-agent` | C99 ABI, PyO3/PEP 3118, host-side WASM API, and agent CLI/MCP tests. |
| `bench` | `libimg-bench-schema`, `libimg-bench` | JSON schema/SQLite views, CLI, dashboard, E2E transports, and backend/SIMD/H1–H11 gates. |
| `fast` | `core` + `ops` + `codecs` + `raw` + `libimg-bench-schema` | Pure-Rust inner loop (13 crates) excluding `gpu`, `bindings`, and `libimg-bench`. |
| `diff` | `libimg-codec:{diff_oracles,format_edge_matrix}`, `libimg-raw:raw_edge_and_diff` | Differential oracles (`image`, `zune-jpeg`, plus optional runtime-probed `magick`/`ffmpeg`) and 14-format + RAW/DNG edge suites. |
| `prop` | `libimg-ops:op_matrix_and_proptest`, `libimg-simd:simd_parity`, `libimg-ai:vision_pre_post_and_vector`, `libimg:pipeline_proptest`, `libimg-store:proxy_roi_invariants`, `libimg-agent:tool_call_boundary` | `proptest` invariants, 30-op matrix, SIMD parity, AI vision pre/post & vector, store proxy/ROI, and agent tool-call boundary suites. |
| `fuzz-replay` | `libimg-codec:fuzz_regressions`, `libimg-ops:fuzz_lut_regressions`, `libimg-ai:fuzz_ai_regressions`, `libimg-raw:fuzz_icc_xmp_dcp_regressions`, `libimg-store:fuzz_store_regressions`, `libimg:fuzz_source_and_ops`, `libimg-agent:fuzz_mcp_regressions`, `libimg-agent:fuzz_zip_style_regressions`, `libimg-ffi:fuzz_ffi_regressions`, `libimg-py:fuzz_py_regressions`, `libimg-wasm:fuzz_wasm_regressions` | Fast deterministic replay of all `fuzz/corpus/` seeds and crash regressions. (Standalone `adversarial_fuzz`, `fuzz_coalesce`, and `fuzz_store` run in `codecs`/`core`.) |
| `all` | `--workspace` | Full workspace; Cargo feature unification also enables `libimg/{parallel,simd,wgpu}` and `libimg-hal/{parallel,simd}` via `libimg-bench`. |

## Modular Integration Test Targets

### `crates/libimg-codec/tests/`

Each format family is isolated in its own feature-gated integration test binary:

- `png_suite.rs`, `jpeg_edge.rs`, `pnm_qoi.rs`, `tiff_suite.rs`, `webp_suite.rs`,
  `exr_hdr.rs`, `gif_anim.rs`, `raw_bayer.rs`
- `bmp_tga_hdr_ico.rs` — BMP, TGA, Radiance HDR, and ICO differential,
  multi-entry, and adversarial/budget tests (`bmp`, `tga`, `hdr`, `ico`
  features)
- `avif_isobmff.rs` — AVIF brand sniffing, 8/10-bit/alpha/mono round-trips,
  ISOBMFF grid/metadata/CICP, and `B7` bomb guards (`avif` feature)
- `m6_formats.rs` — farbfeld, DDS (DX9/DX10, BC1–BC5, BC7 modes 0–7,
  uncompressed encode), and PSD/PSB (Raw/PackBits/ZIP, ICC/EXIF) unit, edge,
  and adversarial/budget tests (`farbfeld`, `dds`, `psd` features)
- `diff_oracles.rs`, `format_edge_matrix.rs` (plus shared `common/mod.rs`) —
  differential pixel oracles and 17-container (18-codec) edge-case matrix
- `codec_tests.rs`, `streaming_codec.rs`, `adversarial_fuzz.rs`,
  `fuzz_regressions.rs` — cross-codec, streaming, adversarial preflight, and
  deterministic fuzz-seed/corpus replay suites

### `crates/libimg/tests/` (M6 facade & plugin suites)

- `m6_color_metadata_sequence.rs` — ICC/CICP color conversion (`moxcms`
  oracles), EXIF orientation & `auto_orient`, JPEG/AVIF `GainMap` (ISO 21496-1 /
  Ultra HDR XMP, incl. AVIF `ftyp` `tmap`, `pixi`, and `grpl`/`altr` v0)
  round-trips, and `ImageSequence` animation tests
- `m6_raw_formats.rs` — end-to-end vendor camera RAW (`CR2`, `NEF`, `ARW`,
  `ORF`, `RW2`, `RAF`) dispatch, streaming parity, and adversarial/budget tests
- `m6_plugins.rs` — in-process `CodecPlugin` registration/priority/override and
  host-side `ResourceBudget` validation, SPDX/`PluginManifest`/`PluginLimits`
  checks, end-to-end `SubprocessCodecPlugin` execution against the standalone
  `plugins/libimg-plugin-example` binary (built offline `--locked` into
  `<target_dir>/plugin-example-target`), and adversarial `LIPC` v1 framing,
  bounded-`stderr`, and timeout/kill-and-reap tests (uses `PYO3_PYTHON` or
  `python3` on non-`wasm32`)
- `m8_jxl_plugin.rs` — standalone `plugins/libimg-plugin-jxl` (built offline
  `--locked` into `<target_dir>/plugin-jxl-target`) and `libimg::plugin` Tier-2
  JXL bridge tests: dual-magic (`0xFF 0x0A` and ISOBMFF `JXL `) routing,
  pure-Rust `Probe`/`Preflight` (`SizeHeader`, `jxlc`/`jxlp`), `B1–B10` and
  container bomb/cycle rejections, hermetic `djxl`/`cjxl` `Decode`/`Encode`
  parity (`Gray`/`GrayAlpha`/`Rgb`/`Rgba` `U8`/`U16`), missing-tool
  `UnsupportedFeature`, env/`PATH` resolution, timeout/kill and RAII temp
  cleanup, ratio-bomb/response-cap guards, and `> 64 KiB` `StreamSource` (uses
  `PYO3_PYTHON` or `python3` for executable shims on Unix)
- `m20_raw_formats.rs` — 14-vendor camera RAW dispatch, `PEF`/`SRW`/`RWL`/`3FR`/
  `MOS`/`ERF`/`MRW` + `CR2`/`CR3`/`NEF`/`RW2` variants, `*_to_dng` round-trips,
  and budget/adversarial bounds
- `m20_color_and_jxl.rs` — `Rcd`/`Amaze`/`DualRcdAmaze`/`XTransMarkesteijn`
  demosaicing, `Guided` highlight recovery, `Sigmoid` tone-map roll-off,
  `DngCameraProfile` / `defringe`, and native lossless Modular JPEG XL
  encode/decode/budget tests
- `m20_wgpu_tiled_and_burst.rs` — 2D-tiled `wgpu` SmartRAW (24 built-in + 2
  direct WGSL shaders, halo/seam/VRAM-cap invariants, `GpuTileSizing`) and
  pure-image `merge_raw_burst` / `merge_raw_burst_f32` HDR/denoise tests
- `m21_jxl_vardct_and_codecs.rs` — native JPEG XL lossy VarDCT/XYB (incl.
  SIMD/parallel `decode_jxl_with_simd` / `decode_jxl_with_bands` /
  `ImgContext::decode_jxl_with` bit-exact parity, tight-budget sequential
  fallback, and error propagation; paired with
  `jxl_codec::vardct::tests::is_srgb_oetf_matches_apply_oetf_dispatch` and JXL
  VarDCT `simd_parity` tests), `want_icc` embedded ICC, and QOI/EXR/AVIF/JXL
  regression tests
- `m21_w3_parity_burst_and_primitives.rs` — CPU↔GPU parity & zero-seam 2D
  tiling for `XTransDirectional`/`XTransMarkesteijn`, full Adobe `DCP`, and
  sub-pixel Burst HDR (now 57 built-in [41 image + 16 tensor] + 4 direct WGSL shaders with M27), plus
  `extract_raw_preview` (optional `LIBIMG_RAW37_DIR`), `HeaderRing`/`MultiSink`,
  and `XmpDocument` ↔ `crs:` round-trips
- `m21_w4_ultrahdr_dwa_and_mudroom.rs` — OpenEXR `DWAA`/`DWAB` encode/decode
  (Huffman & DEFLATE, lossless RLE alpha, fuzz/budget bounds, optional
  `LIBIMG_TEST_DUMP_DIR` / `LIBIMG_TEST_ORACLE_EXR_DIR` black-box interop),
  ISO/TS 21496-1 UltraHDR gain maps (JPEG `APP2`/MPF + `hdrgm:` XMP, AVIF
  `tmap`, JXL `jhgm`, HDR reconstruction, adversarial inputs),
  `compute_cull_telemetry` / `cluster_hashes_hamming`, `LookProfile` OKLab
  solver (`< 3 ms` in release) & `smooth_edit_deltas`, `SoftProofTransform`
  (BPC, paper-white, CMYK LUT, OOG mask), and `sharpen_for_output_rgba_f32`
- `m22_w1_mudroom_part3.rs` — JPEG `1/2`/`1/4`/`1/8` DCT shrink-on-load
  (exact scaled dims, all 8 EXIF orientations, sub-full-frame `max_live_bytes`
  budget proof, truncated/corrupt MCU safety, optional
  `LIBIMG_TEST_ORACLE_JPEG_DIR` progressive/`4:2:2`/`DRI` fixtures),
  deterministic `compose_contact_sheet` (`Fit` & 1:1 `FocusCrop`, borders,
  frame-index badges, ROIs), 1D/3D `.cube` LUT parser & tetrahedral/trilinear
  applier + `LookProfile` `CreativeLutRef` integration, 8/16-bit CMYK TIFF
  encode paired with `SoftProofTransform` (optional `LIBIMG_TEST_DUMP_DIR`
  black-box dump), `MetadataPolicy` redaction across JPEG/PNG/WebP/AVIF/JXL/TIFF
  (incl. gain-map scrubbing), and M21 W4 deferred-nit regressions
- `m22_w2_sidecar_zip_probe.rs` — 3-way disjoint XMP merge
  (`merge_xmp_disjoint`, verbatim foreign namespaces, multi-prefix URI
  resolution & prefix collisions, all 4 `XmpConflictKind`s), hierarchical
  keyword `|` ↔ `/` bridge & `ColorLabelMap`, bounded ZIP/ZIP64/`.eip` span
  inspector (zero-payload-read sparse 50 MiB proof, traversal/symlink/reparse/
  ratio/size/Fifield-overlap bomb rejection), zero-pixel
  `probe_container_metadata` across JPEG/PNG/WebP/AVIF/JXL/TIFF +
  `inspect_icc_profile`, and M22 W1 R2 P3 regressions (paired with
  `crates/libimg-agent/tests/m22_w2_probe_and_export.rs` covering 45 MP DNG
  zero-mosaic-read `probe --agent` NDJSON, burst/bracket clustering,
  `IMG_AGENT=1` / `LIBIMG_AGENT=1`, MCP `probe`, single-decode multi-branch `srcset` & UltraHDR
  exports (incl. 1-ch vs. 3-ch `multichannel_gain_map` /
  `--multichannel-gain-map` and canonical `content_hash` compatibility),
  `MetadataPolicy` redaction, deterministic JSON/NDJSON manifests, and
  optional `LIBIMG_TEST_W2_DUMP_DIR` black-box dump)
- `m23_w1_encode_simd.rs` — `ImgContext` facade tests for SIMD/parallel JPEG,
  SIMD lossy WebP VP8, and SIMD PNG encoding (non-`wasm32`; paired with
  `crates/libimg-simd/tests/simd_parity.rs` and `libimg-io` fast DEFLATE tests)
- `m23_w2_jxl_and_wgpu.rs` — `SoftProofTransform::export_program` budget &
  deduplication checks, plus (under `--features wgpu`) CPU↔GPU parity,
  `NaN`/`Inf` sanitization, bounded VRAM, and zero-seam 2D-tiled execution for
  1D/3D `.cube` LUT (`cube_lut`, tetrahedral & trilinear, `LinearSrgb`/`Srgb`,
  extreme domains), exact ICC v2/v4 soft-proofing (`icc_softproof`, RGB/Gray/
  CMYK `mft1`/`mft2` `v2_lab` + `B2A1` `proof_inv_rel`, `mAB`/`mBA` v4, BPC,
  paper-white, PQ/HLG/gamma/`para` type-2 steep knees, premultiplied alpha,
  OOG overlay, mask & per-pixel `ΔE*ab`), and `var<workgroup>`-tiled separable
  `sharpen` (`OutputLuma`, `UnsharpMask`, `Clarity`, `r <= 20` shared-memory
  and `r > 20` direct fallback, `tile_edge < halo`, chained `RgbaF32` and
  `BayerF32` tiled graphs); M23 W2's JXL VarDCT unit, integration, and SIMD
  parity tests live in `crates/libimg-codec/src/jxl_codec/vardct.rs`,
  `crates/libimg/tests/m21_jxl_vardct_and_codecs.rs`, and
  `crates/libimg-simd/tests/simd_parity.rs`
- `crates/libimg-agent/tests/m23_w3_mudroom_pipeline.rs` — end-to-end
  integration tests for the stateless pure-image Mudroom batch pipeline example
  (`crates/libimg-agent/examples/mudroom_pipeline.rs`) and companion CLI script
  (`examples/mudroom_cli_pipeline.sh`), verifying `libimg.probe@v1`,
  `libimg.manifest@v1`, contact sheet, and 3-way XMP merge outputs
- `crates/libimg-agent/tests/img_cli_human_and_agent.rs` — `img` CLI binary
  integration tests covering grouped `--help`, `img info` alias, default
  human-readable views across commands and errors, `--no-color` / `NO_COLOR`
  ANSI-free output, `IMG_*` environment variables with `LIBIMG_*` fallback and
  precedence, and strict `--agent` / `--json` / `--ndjson` / `img mcp` parity
- `m24_w1_prog_jpeg_and_png.rs` — `ImgContext` facade tests for progressive
  `SOF2` JPEG encoding (`JpegProgressiveOptions`, round-trip, metadata, budget)
  and ultra-fast PNG encoding (non-`wasm32`; paired with
  `crates/libimg-codec/tests/encode_simd_parity.rs` and `libimg-io` fast
  DEFLATE tests)
- `m24_w2_wgpu_mega_and_hal.rs` — fused GPU `RgbaF32` mega-pipeline
  (`rgba_mega` & `sharpen_mega` + barrier-free `Software` direct variants,
  under `--features wgpu`) CPU↔GPU parity, dispatch-count reduction, `0.0`
  tile-seam error on non-multiple dims (`73×53`) & tight VRAM caps, compact ROI
  readback, `run_graph_rgba_f32_pinned`, `GpuGraphWorkspace` warm-reuse/shrink/
  budget accounting, and `libimg-hal` M1–M6+ `TargetCapabilities`/`TuningProfile`
  facade checks
- `m24_w3_exr_dwa_and_av1_hbd.rs` — `ImgContext` facade tests for EXR
  `DWAA`/`DWAB` (odd/multi-block dims, `Gray`/`RGB`/`RGBA` `F16`/`F32`, opaque
  & varying lossless RLE alpha, clipped `displayWindow` vs direct-path parity,
  `RGBA_F16` ZIP/RLE/ZIPS/PIZ unpack) and AVIF/AV1 10-bit & 12-bit (native
  10-bit odd dims + optional `ffmpeg` `libaom-av1` 10/12-bit CDEF/LR/QM)
  `safe == SIMD` bit-exact determinism
- `m25_w1_avif_seq_vp8.rs` — AV1/AVIF SIMD & multi-tile encoding
  (`AvifTileGrid`, `encode_avif_with_simd` / `encode_avif_with_bands`,
  wire-bit-exact `safe == SIMD` and `1T == MT`, tight-budget sequential
  fallback), animated WebP/GIF/AVIF (`avis`) sequence SIMD/parallel
  decode & encode (`encode_webp_frames_delta`, `decode_frames_with_bands`,
  `encode_frames_with_bands`), and multi-threaded RFC 6386 §9.5 VP8
  token-partition wavefront decode (`WebpTokenPartitions`,
  `decode_webp_with_bands`) parity, deadlock-freedom, and adversarial bounds
- `m25_w2_wgpu_style_geom_metal.rs` — GPU-resident `StyleProfile` Stages 2–6
  (`style_pointwise` & `style_spatial`, under `--features wgpu`) and single-pass
  `GeometryTransform` (`geometry_warp`) CPU↔GPU parity (`<= 1e-4`), `0.000e0`
  tile-seam error across `GpuTilePlan` (final compact-ROI & non-final),
  end-to-end `RAW -> StyleProfile -> Geometry` (`develop_raw_with_style_wgpu`,
  `GpuGraphWorkspace` Bayer/resident/tiled warm reuse & retune invalidation),
  zero-readback `Bgra8UnormSrgb` / `Rgba16Float` (sRGB & Display P3, EDR clamp,
  IEEE-754 RTNE subnormals) display texture export, exact `ResourceBudget` &
  fail-closed validation, and `MetalGpuFamily` (`Apple7`–`Apple10`) /
  `GpuDispatchProfile` HAL↔`GpuTuning` parity
- `m26_w1_grade_and_lut.rs` — `ImgContext` facade tests for composable
  `PointwiseGradeChain` (algebraic fusion, `safe == SIMD` and `1T == MT`
  0-ULP parity), `.3dl`/`.csp` LUT parsing, and multi-LUT `CubeLut` baking
- `m26_w2_blend_and_mask.rs` — `ImgContext` facade tests for all 24
  mathematical `BlendMode`s, analytical/range/guided masks, and mask-sparse
  `256×256` halo-tiled `safe == SIMD` / `1T == MT` execution
- `m26_w3_spatial_and_wgpu.rs` — `ImgContext` / `WgpuBackend` facade tests for
  `SpatialFx` (`GuidedFilter`, `BilateralFilter`, `BandpassDetail`,
  `UnsharpMask`, `HighPass`, `MedianFilter`, `MotionBlur`, `RadialBlur`),
  mask-sparse tile skipping, fused M26 WGSL mega-kernels, and
  `BatchDoubleBuffer` (under `--features wgpu`)
- `m27_w1_ai_facade.rs` — opt-in `libimg::ai` facade and weak feature-forwarding
  tests across `ai`, `ai,simd`, `ai,wgpu`, and `ai,wgpu,simd,parallel`

### `crates/libimg-bench/tests/`

- `procure_and_cli.rs` — `doctor`, offline `corpus.lock.toml` procurement,
  baseline/suite validation, `sync`, CLI aliases, and path/SSH boundary guards
- `sqlite_and_dashboard.rs` — atomic SQLite ingest, report views, stratum
  separation/filtering, `libimg-bench sota` idempotent ingest round-trip, and
  static `/bench` dashboard export/serve (incl. lazy per-run
  `sota-run-<slug>.json` bundles, `sota_run_index`, and `<10%`
  `sota-meta.json`/`data.json` + `<5%` non-SOTA metadata bounds; paired with
  `embedded_dashboard_assets_are_zero_cdn_and_xss_safe` in `dashboard.rs` and
  backward-compatible migration / `TargetCapabilities` / `sota_results` tests
  in `crates/libimg-bench-schema/tests/schema_and_sqlite.rs`)
- `e2e_transports_and_gates.rs` — full 4-pass E2E pipeline, stdio worker & host
  lock, all five transports (including range HTTP), and `H7`/`H9`/`H10`/`H11`
  gates
- `backends_and_simd.rs` — `H1` SIMD/safe pairing, `libimg-native-simd` adapter,
  `H6` GPU gate invariants, suite backend validation, and `wgpu` feature routing
  (both `wgpu` and `not(wgpu)`)
- `ai_bench_smoke.rs` — `libimg-bench ai --profile smoke` unit/JSON/Markdown
  contract (incl. `parse_header` `headers/s` and `parse_decode_f32`
  `MiB/s (decoded f32)` throughput units, under `--features ai`)
- `common/mod.rs` and `common/fixtures.rs` — shared helpers placed under
  `tests/common/` (not `tests/common.rs`) so Cargo does not compile them as
  standalone test binaries

*(Additional crate-local suites include `crates/libimg-io/tests/transport_tests.rs`
for `SlabPool` priority reservation/anti-starvation, `CancellationToken`,
`RateLimiter`, `MultiSink` finish-time cancellation & bounded fan-out,
`stream_header_then_tee`, `copy_file_fast` incl. Unix `0600`/`0400` buffered
creation modes, and `StripedReader` panic-abort/budget/deadlock-freedom — paired
with `crates/libimg-io/examples/transport_bench.rs` —
`crates/libimg-ops/tests/{grade_and_lut_ext,blend_and_mask,spatial_fx}.rs`
(incl. the `GuidedFilter` `row[0]=65504, row[1..60]` alternating `0/0.001`,
`eps=1e-8` HDR-outlier regression and extreme `BilateralFilter` `sigma_range`
guard), `crates/libimg-wgpu/tests/m26_w3_gpu_parity.rs` (M26 WGSL CPU↔GPU
parity, HDR-outlier/bilateral guards, and `BatchDoubleBuffer` producer-panic
precedence), `crates/libimg-wgpu/tests/tensor_compute_and_shaders.rs` (all 16 `ALL_TENSOR_SHADERS` `naga`/MSL `2.3`–`3.2` validation, `var<workgroup> <= 2,048 B`, overflow-safe offset bounds, OOB `tensor_conv2d` non-finite weight guard, `max_aligned` staging reuse, and `upload_f32_batch`), `crates/libimg-ai/tests/{safetensors_and_tensor,vision_pre_post_and_vector,graph_and_pipeline_e2e,tokenizer_attention_and_provider,wgpu_vision_parity}.rs` (SafeTensors/Umeyama/NMS/SIMD cosine, CLIP BPE truncation & `unk_id` decode, `BackendSelector` `max_storage_buffer_binding_size` & peak-activation fallback, and CPU↔GPU parity across all 17 `TensorOp`s), and the opt-in `libimg-bench sota --categories wasm_simd128`
28-kernel Chrome V8 parity/timing harness, `3,147` cases per toolchain.)*

## Fuzzing & Regression Replay (`fuzz/`)

`fuzz/` is a standalone Cargo workspace (`[workspace]` +
`[package.metadata] cargo-fuzz = true` in `fuzz/Cargo.toml`, pinned by its own
`fuzz/Cargo.lock`) so `libfuzzer-sys` and `arbitrary` stay isolated from the
root workspace, `scripts/test-subset`, and `cargo test --workspace`. Every fuzz
source file enforces `#![forbid(unsafe_code)]`, and `arbitrary::Arbitrary` is
implemented manually (no `derive` feature required) so offline builds succeed
without `derive_arbitrary`.

### Targets

All ten targets run under strict `ResourceBudget` caps (`fuzz_budget`:
`<= 2048x2048`, `<= 512*512` pixels, `<= 16 MiB` live, `<= 256 KiB` metadata;
`tight_fuzz_budget`: `<= 256x256`, `<= 512 KiB` live, `<= 1024 B` metadata;
`pipeline_fuzz_budget`: `<= 128x128`, `<= 8 MiB` live;
`parser_fuzz_budget`: `<= 256 KiB` live, `<= 64 KiB` metadata, plus
`clamped_parser_budget`: `<= 16 KiB` live, `<= 8 KiB` metadata):

| Target | Entrypoints & Invariants |
|---|---|
| `fuzz_probe` | `sniff_container`, `is_avif_brand`, `check_container_preflight`, `check_container_prefix_preflight`, `check_source_preflight`, `ImgContext::{probe,probe_source}`, and `libimg_agent::probe_bytes`; asserts slice/probe parity, budget bounds on every `Ok(PreflightReport)`, and `<= PREFLIGHT_HEADER_WINDOW` (64 KiB) bytes read. |
| `fuzz_decode` | `decode_auto`, `ImgContext::{decode_bytes,decode_bytes_as}` across all 18 container-capable codec formats (incl. `CodecFormat::Raw` for `CR2`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`), plus multi-frame/page/entry decoders (GIF, TIFF, WebP, ICO); asserts `decode_auto` vs `decode_bytes` parity and `spec`/`data`/budget consistency. |
| `fuzz_decode_source` | Chunked/interrupted non-seekable `StreamSource` (unknown, exact, and forged lengths), chunked seekable `ByteSource`, `ImgContext::decode_source`, `open_stream_decoder`, and `open_seekable_stream_decoder` parity against slice decode. |
| `fuzz_dng_parse` | `looks_like_dng`, `preflight_dng_source`, `decode_dng_source`, `decode_dng_roi_source`, `looks_like_camera_raw`, `preflight_camera_raw_source`, `decode_camera_raw_source`, `develop_raw` (metadata, neutral, and extreme/fuzzed `DevelopParams`), `libimg_codec::{decode_dng,decode_camera_raw}`, `unpack_raw_bayer`, and `CameraProfile::from_toml_str`. |
| `fuzz_pipeline_and_agent` | Structured `Arbitrary` `Pipeline` op chains (point, color, spatial, mask, compose), raw & structured `DagDocument` (JSON/TOML) validation/canonicalization/dry-run, and `libimg_agent::run_mcp_stdio` (with all file-path arguments for path-taking MCP tools rewritten into a per-call `tempfile::TempDir` sandbox so fuzzing never reads or writes arbitrary host paths). |
| `fuzz_ai_and_ops` | `SafeTensorsFile::{from_bytes,from_bytes_verified}`, `TensorView::{to_f32_tensor,to_f32_tensor_dequant}`, `ModelManifest` JSON deserialization/validation/digest & I/O-shape checks, and `ClipBpeTokenizer::from_json_vocab_and_merges_str` + `encode`/`encode_batch`/`decode` (plus synthetic byte-level & `unk_token` tokenizers stressing UTF-8 and `> 64`-byte BPE heap-threshold tokens) under `parser_fuzz_budget` and `clamped_parser_budget`. |
| `fuzz_lut_and_color` | `libimg_ops::lut::{parse_cube_lut,parse_cube_comments,parse_3dl_lut,parse_3dl_lut_with_options,parse_3dl_shaped_lut,parse_3dl_shaped_lut_with_options,parse_csp_lut}`; asserts `validate()`, `ResourceBudget` & `MAX_CSP_METADATA_BYTES` bounds, finite `eval_rgb` (tetrahedral & trilinear, incl. `NaN`/`±Inf` inputs), alpha preservation, and `ShapedLut::{to_cube_lut,try_into_cube_lut}`. |
| `fuzz_icc_xmp_dcp` | `ColorProfile::{from_icc,from_cicp}`, `inspect_icc_profile`, `ColorTransform::new_with_options` (RGB/Gray/CMYK, tetrahedral & trilinear, all 4 rendering intents), `XmpDocument::{parse,to_xml_with_budget,redact}`, `merge_xmp_disjoint`, `scrub_xmp`, `scrub_xmp_preserving_gain_map`, hierarchical keyword & `ColorLabelMap` sidecar helpers, `DngCameraProfile::{from_dcp_bytes,from_toml_str,resolve_transform_with_tone_curve}`, `LensCorrectionProfile::from_toml_str`, and `parse_opcode_list` / `validate_opcode_list_header` / `encode_opcode_list` / `apply_opcode_list_{raw_u16,rgba_f32}`. |
| `fuzz_zip_style_store` | `inspect_zip_bytes`, `inspect_zip_source`, `inspect_zip_source_with_options` (incl. `ChunkedByteSource` with forged lengths, short reads, and `EINTR`; asserts non-overlapping spans and `SliceSource` parity), `StyleProfile` TOML/JSON + `validate` + `apply_rgba_f32`, `StyleOverrides`/`GeometrySpec` JSON, `parse_{crop,aspect,anchor,pair_f64,output_size,homography}_cli`, and `libimg_store` multi-rep tile store op streams (asserts `live_bytes <= hard_budget` and `0` on drop). |
| `fuzz_wasm_ffi_py` | `libimg_wasm` (`full_raw_hdr`: `WasmResourceBudget::from_json_str`, `WasmEngine::*_raw`, `apply_op_chain_rgba8_raw`, `WasmImageFrame`/`WasmImageSequence` `*_raw`), `libimg_ffi::boundary` safe C-ABI null/alignment/length/overflow/UTF-8/NUL-sanitization validators & `Libimg*` enum/budget/preflight/color-space conversions (keeping `fuzz/` `#![forbid(unsafe_code)]`), and `libimg_py::libimg` PyO3 module registration (`ResourceBudget` kwargs, `bytes`/`bytearray`/`memoryview`/sliced-`memoryview` inputs, `probe`/`decode`/`decode_as`/`decode_frames`/`encode`/`convert_icc`, and PEP 3118 `memoryview` export/release). |

### Running `fuzz/` Offline

Check, lint, and format-check the standalone package:

```bash
cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check
cargo check --offline --locked --manifest-path fuzz/Cargo.toml --all-targets
cargo clippy --offline --locked --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings
```

On Linux with a host C++ compiler (e.g. `g++`), you can compile and run
coverage-guided `libFuzzer` sweeps directly on stable `rustc` using LLVM
SanitizerCoverage (pass `--target` so build scripts and proc-macros are not
instrumented, and pass a scratch output corpus directory *before*
`fuzz/corpus/<target>` so committed seeds stay clean):

```bash
CARGO_TARGET_DIR=/tmp/libimg-fuzz-sancov \
RUSTFLAGS="-C passes=sancov-module -C llvm-args=-sanitizer-coverage-level=4 -C llvm-args=-sanitizer-coverage-inline-8bit-counters -C llvm-args=-sanitizer-coverage-pc-table -C llvm-args=-sanitizer-coverage-trace-compares -C debug-assertions -C overflow-checks" \
cargo build --offline --locked --manifest-path fuzz/Cargo.toml \
  --target x86_64-unknown-linux-gnu --all-targets

mkdir -p /tmp/libimg-fuzz-out/probe /tmp/libimg-fuzz-out/artifacts
/tmp/libimg-fuzz-sancov/x86_64-unknown-linux-gnu/debug/fuzz_probe \
  -runs=5000 -rss_limit_mb=512 -timeout=10 \
  -artifact_prefix=/tmp/libimg-fuzz-out/artifacts/ \
  /tmp/libimg-fuzz-out/probe fuzz/corpus/fuzz_probe
```

With nightly `rustc` and `cargo-fuzz` installed, the same targets also run via
`cargo +nightly fuzz run <target>`.

### Deterministic Seed Corpus & Replay Suites

Curated, 100% synthetic/clean-room seeds and minimized crash regressions
(`reg_*`) live under `fuzz/corpus/<target>/` and are replayed deterministically
(each suite `< 3s`) inside standard `cargo test --offline --locked --workspace`:

- `crates/libimg-codec/tests/fuzz_regressions.rs` — `B1–B10` bombs, extreme
  aspect/overflow/metadata bombs, truncated/inline DNG `OpcodeList1–3` (classic
  TIFF & BigTIFF, LE & BE), all-14-format truncation & `mutate_bytes` sweeps,
  HDR/PNM/PAM/QOI `max_metadata_bytes` boundary regressions, and replay of
  `fuzz/corpus/{fuzz_probe,fuzz_decode,fuzz_dng_parse}`.
- `crates/libimg/tests/fuzz_source_and_ops.rs` — chunked `probe_source` /
  `decode_source` bomb rejection, all-14-format chunked stream parity (including
  forged lengths and splits across the 64 KiB preflight window), structured
  `Pipeline` boundary/fuzz seeds, and replay of
  `fuzz/corpus/fuzz_decode_source`.
- `crates/libimg-agent/tests/fuzz_mcp_regressions.rs` — pathological/mutated
  JSON & TOML `DagDocument` seeds, sandboxed `run_mcp_stdio` fuzz seeds, and
  replay of `fuzz/corpus/fuzz_pipeline_and_agent`.
- `crates/libimg-ai/tests/fuzz_ai_regressions.rs` — SafeTensors header/widening
  bombs, `ModelManifest` verification/rejection, CLIP BPE heap-threshold,
  Unicode lowercasing, and special-token edge cases, deterministic byte
  mutations, and replay of `fuzz/corpus/fuzz_ai_and_ops`.
- `crates/libimg-ops/tests/fuzz_lut_regressions.rs` — `.cube`/`.3dl`/`.csp`
  dimension, shaper-knot, `NaN`/`Inf`, NUL/UTF-8, and `BEGIN METADATA` bombs,
  `mutate_bytes` sweeps, and replay of `fuzz/corpus/fuzz_lut_and_color`.
- `crates/libimg-raw/tests/fuzz_icc_xmp_dcp_regressions.rs` — ICC v2/v4
  (RGB/Gray/CMYK), XMP/3-way merge/sidecar, DCP, lens TOML, and DNG opcode-list
  contract checks, `mutate_bytes` sweeps, and replay of
  `fuzz/corpus/fuzz_icc_xmp_dcp`.
- `crates/libimg-agent/tests/fuzz_zip_style_regressions.rs` &
  `crates/libimg-store/tests/fuzz_store_regressions.rs` — ZIP/EIP span/bomb
  checks, `StyleProfile` & CLI geometry parsers, multi-rep tile-store
  accounting, `mutate_bytes` sweeps, and replay of
  `fuzz/corpus/fuzz_zip_style_store`.
- `crates/libimg-ffi/tests/fuzz_ffi_regressions.rs`,
  `crates/libimg-py/tests/fuzz_py_regressions.rs`, &
  `crates/libimg-wasm/tests/fuzz_wasm_regressions.rs` — C-ABI (`boundary` +
  `extern "C"`), PyO3/PEP 3118 `memoryview`, and `libimg-wasm` `*_raw` replay of
  `fuzz/corpus/fuzz_wasm_ffi_py`.

When a fuzz run finds a bug, minimize the input, commit it as
`fuzz/corpus/<target>/reg_<short_name>.<ext>`, and add a targeted assertion to
the matching replay suite before landing the fix.

## Clean-Room Guard (`scripts/check-cleanroom`)

[`scripts/check-cleanroom`](../scripts/check-cleanroom) is a zero-dependency
Python 3 (3.11+) guard enforcing `libimg`'s `MIT OR Apache-2.0` clean-room and
public-repository boundaries without embedding any third-party copyleft
constants or camera model names:

- **Color-matrix SHA-256 blocklist:** Stores only sorted 64-hex SHA-256 digests
  of normalized comma-joined signed 9-integer sequences (computed from upstream
  LibRaw `0.22.2` `src/tables/colordata.cpp`, commit `b93f6e45`). Scans flat and
  nested 3×3 integer literals, rational pairs (`(num, den)` and `num / den`
  scaled to `10000`), and floating-point literals (scaled `× 10000`, plus
  unscaled exact-integer floats).
- **License & dependency boundaries:** Flags copyleft SPDX headers, GPL/LGPL/
  AGPL/CDDL license boilerplate, copyleft `license =` declarations (exempting
  external comparator metadata in `configs/bench/baselines/*.toml` and policy
  prose in `docs/`, `specs/`, and `README.md`), copyleft source/table filenames
  (such as `colordata.cpp`, `dcraw.c`, `cameras.xml`, `camconst.json`), and
  known copyleft RAW/image crate dependencies in `Cargo.toml`.
- **Internal paths & secrets:** Flags hardcoded developer home paths, internal
  depot paths and corporate hostnames (including a hashed lowercase token set),
  private-key headers, and common API/VCS token prefixes.

```bash
scripts/check-cleanroom --self-test
scripts/check-cleanroom
```

## Full Local Verification Checks & CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs these gates on
`ubuntu-latest` (installing `gcc`, `g++`, `python3-dev`,
`libvulkan1` + `mesa-vulkan-drivers` for headless Lavapipe Vulkan tests, and the
`wasm32-unknown-unknown` target plus SHA-256-pinned `wasm-bindgen` CLI matching
`Cargo.lock` for the `libimg-bench` `H7` headless Chrome WASM test) on every
push to `main` and pull request:

```bash
scripts/check-cleanroom --self-test
scripts/check-cleanroom
scripts/test-subset --check
cargo fmt --all -- --check
cargo fmt --manifest-path fuzz/Cargo.toml --all -- --check
cargo fmt --manifest-path plugins/libimg-plugin-example/Cargo.toml --all -- --check
cargo fmt --manifest-path plugins/libimg-plugin-jxl/Cargo.toml --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo clippy --offline --locked -p libimg-ai --all-features --all-targets -- -D warnings
cargo clippy --offline --locked -p libimg --features ai,wgpu,simd,parallel --all-targets -- -D warnings
cargo clippy --offline --locked -p libimg-bench --features ai --all-targets -- -D warnings
cargo test --offline --locked --workspace
LIBIMG_REQUIRE_WGPU=1 cargo test --offline --locked -p libimg-ai --all-features
LIBIMG_REQUIRE_WGPU=1 cargo test --offline --locked -p libimg --features ai,wgpu,simd,parallel
LIBIMG_REQUIRE_WGPU=1 cargo test --offline --locked -p libimg-bench --features ai
cargo check --offline --locked -p libimg-py --features extension-module
cargo check --offline --locked -p libimg-wasm --target wasm32-unknown-unknown
cargo check --offline --locked --manifest-path fuzz/Cargo.toml --all-targets
cargo clippy --offline --locked --manifest-path fuzz/Cargo.toml --all-targets -- -D warnings
cargo clippy --offline --locked --manifest-path plugins/libimg-plugin-example/Cargo.toml --all-targets -- -D warnings
cargo clippy --offline --locked --manifest-path plugins/libimg-plugin-jxl/Cargo.toml --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --offline --locked --no-deps -p libimg -p libimg-ffi -p libimg-py
RUSTDOCFLAGS="-D warnings" cargo doc --offline --locked --no-deps -p libimg-ai --all-features
```

## Concurrency & Timing Notes

- **Parallel `wgpu` / Vulkan tests:** `libimg-wgpu` serializes `wgpu` instance
  creation, adapter enumeration, `request_device` (including
  `vkGetDeviceProcAddr`), and final device/queue/instance teardown behind a
  process-wide lifecycle mutex (including when a `PinnedStagingRing` outlives
  its `WgpuBackend`). This prevents a data race in the Khronos Vulkan loader
  where `loader_get_icd_and_device` walks the global instance/ICD/device lists
  concurrently with `vkEnumeratePhysicalDevices` unloading unused ICDs or
  `vkCreateDevice`/`vkDestroyDevice` mutating those lists. (The lock covers only
  `libimg-wgpu`'s own instances within a process; external Vulkan or `wgpu`
  instances created concurrently by an embedding host remain outside it.) Shader
  validation, pipeline compilation, and GPU command execution remain parallel.
- **`H11` header-abort latency:** When the `timing` pass runs, `libimg-bench`
  records the median per-iteration `abort_latency_ns` across the warmed-up
  Pass 1 samples (falling back to the single-shot oracle/memory measurement only
  when `timing` is skipped) and stops the abort clock before formatting error
  strings. The `H11` gate in `report` remains strictly `< 100 µs` and
  `< 64 KiB`.
- **Offline corpus slices:** `ci_fast` and `adversarial` in
  `configs/bench/corpus.lock.toml` are 100% synthetic/offline. Only
  `procure --slice full` (or `--slice all`) fetches external URL assets
  (consulting `LIBIMG_CORPUS_DIR` and gitignored `data/corpus/` with strict
  `byte_len` + SHA-256 verification, and mirroring newly fetched verified URL
  assets into `LIBIMG_CORPUS_DIR`), and no workspace test invokes either against
  the locked corpus.
