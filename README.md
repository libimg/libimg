# libimg

Clean-room imaging, bounded by design.

`libimg` is a safe, portable, budget-enforced Rust image library and `img` CLI
for reading, writing, and transforming images (Rust 2024, MSRV `1.90`):

- **Codecs & RAW** — 19 clean-room codec families (including PNG, JPEG, WebP,
  AVIF, JPEG XL, TIFF, OpenEXR, and DNG 1.4–1.6), 14 vendor camera RAW formats,
  ICC v2/v4 + CICP color management, and ISO/TS 21496-1 UltraHDR gain maps, with
  zero third-party runtime codec, compression, or color crates.
- **Compute & AI** — fused `RGBA f32` pipelines, SmartRAW ISP and burst HDR
  merge, grading, LUTs, masks, and geometry; opt-in SIMD (`131`
  `x86_64`/`aarch64`, `70` `wasm32` `simd128` kernels), `wgpu` compute (`57`
  WGSL shaders), and stateless `libimg-ai` (SafeTensors, preprocessing, cosine
  top-k, CLIP BPE, 17-op `VisionGraph`).
- **Safety & Determinism** — `unsafe_code = "forbid"` across the workspace
  (isolated only in opt-in `libimg-simd` and the `libimg-ffi`/`libimg-py` ABI
  boundaries), `ResourceBudget` preflight against `B1–B10` container bombs
  before pixel allocation, and portable scalar-reference parity.

## Getting started

**CLI (`img`)** — install the latest SHA-256-verified release binary (Linux
`x86_64`/`aarch64`, macOS `arm64`/`x86_64`), or build from source:

```sh
curl -fsSL https://raw.githubusercontent.com/libimg/libimg/main/install.sh | sh
img --version

# Or build from source:
cargo build --release --locked -p libimg-agent --bin img
./target/release/img --help
```

**Rust library** — add `libimg` to `Cargo.toml` (all 19 built-in codec families
are enabled by default):

```toml
[dependencies]
libimg = { git = "https://github.com/libimg/libimg" }
# Optional acceleration & AI:
# libimg = { git = "https://github.com/libimg/libimg", features = ["parallel", "simd", "wgpu", "ai"] }
```

Open an image under a strict budget, run a fused pipeline, and save by extension:

```rust
use libimg::{ImagePipelineExt, ResourceBudget};

fn main() -> libimg::ImgResult<()> {
    let img = libimg::open_with("input.png", ResourceBudget::strict())?;
    let out = img
        .pipeline()
        .srgb_to_linear()
        .exposure(0.5)
        .linear_to_srgb()
        .resize(640, 480)
        .clamp(0.0, 1.0)
        .run()?;
    libimg::save(&out, "output.webp")
}
```

For in-memory or `wasm32` callers, use `probe`, `decode_bytes`, and
`encode_bytes`. WebAssembly (`libimg-wasm`), C99 (`libimg-ffi`), and Python
(`libimg-py`) bindings are documented in [`docs/api.md`](docs/api.md).

## CLI (`img`)

`img` prints crisp, human-readable output by default (ANSI color is enabled only
on TTYs and disabled by `--no-color`, `NO_COLOR`, or `TERM=dumb`).

### Inspect & Diff

- `img probe` (alias `img info`) — zero-pixel header probe for dimensions,
  format, budget headroom, and optional `--exif`, `--icc`, `--xmp`, `--previews`.
- `img diff` — quantitative RGBA pixel comparison (`max_abs`, RMSE, PSNR,
  mismatch count, SHA-256; supports `--abs-tol`).
- `img ops` — list operators, codecs, and camera profiles, or emit Draft
  2020-12 schemas with `--json-schema`.

### Transform & Style

- `img convert` — convert an image between formats under `ResourceBudget`.
- `img geometry` — single-pass distortion, keystone, rotate, scale, and crop.
- `img fit-style` — fit a 6-stage `StyleProfile` and optional residual `.cube`
  LUT from aligned `(RAW, target)` pairs.
- `img apply-style` — apply a `StyleProfile`, `.cube` LUT, editorial overrides,
  and single-pass geometry.
- `img export` — single-decode responsive `srcset` export with a deterministic
  manifest.
- `img preview` — render a bounded downscaled preview (`<= 1024` px long edge).

### Pipelines & Agent Mode

- `img plan` — zero-pixel `libimg.dag@v1` dry-run (fusion stages, content hash,
  and `ResourceBudget` verdict).
- `img run` — execute a `libimg.dag@v1` pipeline after dry-run preflight.
- `--agent` / `IMG_AGENT=1` (`LIBIMG_AGENT=1` fallback) — compact,
  deterministic, ANSI-free JSON/NDJSON output and structured stderr errors
  (also `--json` and `--ndjson` for explicit structured output).
- `img mcp` — run the JSON-RPC 2.0 MCP server over stdio.

### Maintenance

- `img upgrade` — check for updates (`--check`), install a SHA-256-verified
  GitHub Release (`--release`, `--version <TAG>`), build from git `main`
  (`--head`), inspect the install receipt (`--status`), or restore the previous
  `.img.lkg` binary (`--rollback`).

### Examples

```sh
# Inspect metadata and compare two renders
img info photo.dng --exif --icc --previews
img diff before.png after.png --abs-tol 1e-3

# Convert, export a responsive srcset, or fit and apply a look
img convert hero.png hero.webp
img export hero.png -o dist --widths 640,1280,2048 --formats webp,avif,jpeg
img fit-style --pair ref.dng ref.jpg -o warm.toml --cube warm.cube
img apply-style shot.dng --profile warm.toml --rotate -1.2 --auto-crop -o out.jpg

# Preflight/run a DAG, stream agent NDJSON, or start the MCP server
img plan pipeline.json --dry-run && img run pipeline.json -o out.png
img --agent probe shots/*.dng
img mcp
```

Global options: `--agent`, `--json`, `--ndjson`, `--format <FMT>`, `--no-color`,
`--config <PATH>`, `--max-width`, `--max-height`, `--max-mem`,
`--max-bytes-read`, and `--timeout-ms`. Run `img <command> --help` for all flags.

## Docs & Benchmarks

- **Live Benchmark Dashboard:** <https://libimg.github.io/libimg/bench/>
- **Benchmark Snapshot & Runner:** [`docs/benchmarks.md`](docs/benchmarks.md)
- **Rustdoc API Reference:** <https://libimg.github.io/libimg/api/libimg/>
- **API, Codecs, Bindings & Budgets:** [`docs/api.md`](docs/api.md)
- **Testing & Subset Runner:** [`docs/testing.md`](docs/testing.md)
- **Examples & Look-Match Skill:** [`examples/README.md`](examples/README.md) · [`skills/libimg-look-match/SKILL.md`](skills/libimg-look-match/SKILL.md)
- **Plugin SDK & Tier-2 IPC:** [`plugins/README.md`](plugins/README.md)
- **Specs:** [`specs/architecture.md`](specs/architecture.md) · [`specs/benchmarks.md`](specs/benchmarks.md)
- **Maintenance:** [`MAINTENANCE.md`](MAINTENANCE.md) · [`MAINTAINER.md`](MAINTAINER.md)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
