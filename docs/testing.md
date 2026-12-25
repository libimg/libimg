# Testing Guide

All workspace tests run offline against `Cargo.lock` with zero network access
and at default `cargo test` parallelism (no `RUST_TEST_THREADS` override
required). Once dependencies are cached in Cargo, use
[`scripts/test-subset`](../scripts/test-subset) to run focused slices or the
full workspace.

## Subset Runner (`scripts/test-subset`)

```bash
# List available subsets
scripts/test-subset --list

# Run a single subset
scripts/test-subset core
scripts/test-subset ops

# Forward libtest filters or flags after `--`
scripts/test-subset ops -- spatial_ops
scripts/test-subset gpu -- --nocapture

# Forward cargo-test flags (such as --test or --features) before `--`
scripts/test-subset codecs --test avif_isobmff -- avif_brand
scripts/test-subset ops --features libimg-hal/parallel,libimg-hal/simd
scripts/test-subset core --features libimg/parallel,libimg/simd,libimg/wgpu
scripts/test-subset bench --test sqlite_and_dashboard
```

The script resolves the repository root automatically (so it can be invoked from
any subdirectory) and executes `cargo test --offline --locked <packages> ...`.

### Subsets

The seven domain subsets partition all 18 workspace crates; `fast` and `all`
compose them for inner-loop and full-workspace runs:

| Subset | Crates / Scope | Notes |
|---|---|---|
| `core` | `libimg-core`, `libimg-io`, `libimg-store`, `libimg-ir`, `libimg-test`, `libimg` | Core types, budgets, I/O, store, IR, fixtures, and top-level facade (default features). |
| `ops` | `libimg-ops`, `libimg-simd`, `libimg-hal` | Point/color/spatial/compose ops, isolated SIMD kernels, and CPU HAL. Pass `--features libimg-hal/parallel,libimg-hal/simd` for optional HAL features. |
| `codecs` | `libimg-codec` | All 15 built-in codec targets, streaming codecs, and `B1–B10` preflight guards. |
| `raw` | `libimg-raw` | Clean-room DNG decoding, demosaicing, and camera TOML profiles. (Packed RAW Bayer in `libimg-codec` lives in `scripts/test-subset codecs --test raw_bayer`.) |
| `gpu` | `libimg-wgpu` | `naga` WGSL validation and `wgpu` compute/timing tests. Requires a Vulkan (e.g. Mesa Lavapipe), Metal, or DX12 adapter. |
| `bindings` | `libimg-ffi`, `libimg-py`, `libimg-wasm`, `libimg-agent` | C99 ABI, PyO3/PEP 3118, host-side WASM API, and agent CLI/MCP tests. |
| `bench` | `libimg-bench-schema`, `libimg-bench` | JSON schema/SQLite views, CLI, dashboard, E2E transports, and backend/SIMD/H1–H11 gates. |
| `fast` | `core` + `ops` + `codecs` + `raw` + `libimg-bench-schema` | Pure-Rust inner loop excluding `gpu`, `bindings`, and `libimg-bench`. |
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
- `codec_tests.rs`, `streaming_codec.rs`, `adversarial_fuzz.rs` — cross-codec,
  streaming, and adversarial preflight suites

### `crates/libimg-bench/tests/`

- `procure_and_cli.rs` — `doctor`, offline `corpus.lock.toml` procurement,
  baseline/suite validation, `sync`, CLI aliases, and path/SSH boundary guards
- `sqlite_and_dashboard.rs` — atomic SQLite ingest, report views, stratum
  separation/filtering, and static dashboard export/serve
- `e2e_transports_and_gates.rs` — full 4-pass E2E pipeline, stdio worker & host
  lock, all five transports (including range HTTP), and `H7`/`H9`/`H10`/`H11`
  gates
- `backends_and_simd.rs` — `H1` SIMD/safe pairing, `libimg-native-simd` adapter,
  `H6` GPU gate invariants, suite backend validation, and `wgpu` feature routing
  (both `wgpu` and `not(wgpu)`)
- `common/mod.rs` and `common/fixtures.rs` — shared helpers placed under
  `tests/common/` (not `tests/common.rs`) so Cargo does not compile them as
  standalone test binaries

## Full Local Verification Checks

```bash
cargo fmt --all -- --check
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo test --offline --locked --workspace
cargo check --offline --locked -p libimg-wasm --target wasm32-unknown-unknown
RUSTDOCFLAGS="-D warnings" cargo doc --offline --locked --no-deps -p libimg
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
  `procure --slice full` (or `--slice all`) fetches external URL assets, and no
  workspace test invokes either against the locked corpus.
