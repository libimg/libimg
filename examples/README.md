# `libimg` Pure-Image Workflow Examples

All examples are strictly **host-agnostic, stateless, and pure-image**: they
read input files, execute bounded `libimg` / `libimg-agent` operations under
`ResourceBudget`, and write plain image/NDJSON/JSON/XMP artifacts with **zero**
catalogs, project databases, or persistent document stores.

## Mudroom Batch Pipeline

Stages:

1. **Ingest / `probe --agent`** — deterministic `libimg.probe@v1` NDJSON with
   cull telemetry, perceptual hashes, and burst/bracket clustering.
2. **SmartRAW develop** — DNG and vendor camera RAW development using
   `SmartRawPreset` (`neutral`, `highlight-safe`, `high-iso-filmic`,
   `flat-log`), with standard raster fallback.
3. **`.cube` LUT grade** — bounded 1D/3D `.cube` parsing and tetrahedral
   application in linear sRGB.
4. **ICC soft-proof** — Display P3 → sRGB soft-proofing with out-of-gamut
   percentage and CIE76 `ΔE*ab` telemetry, writing `masters/<stem>.png`.
5. **Single-decode `srcset` export** — responsive multi-width, multi-format
   export (`srcset/`) with metadata redaction (`web-safe` by default) and
   deterministic manifests (`manifests/`).
6. **Contact sheet + sidecar XMP merge** — labeled thumbnail grid
   (`contact_sheet.png`) and 3-way disjoint `merge_xmp_disjoint` sidecar merge
   (`sidecars/<stem>.xmp`) preserving foreign namespaces and reporting
   same-field conflicts without clobbering `base`.

### Run the Rust example (self-contained 4-camera synthetic DNG demo)

```sh
cargo run --locked -p libimg-agent --example mudroom_pipeline -- \
  --demo --out-dir /tmp/mudroom-out
```

Source: [`crates/libimg-agent/examples/mudroom_pipeline.rs`](../crates/libimg-agent/examples/mudroom_pipeline.rs).

### Run on your own images with a custom `.cube` LUT and sidecars

```sh
cargo run --locked -p libimg-agent --example mudroom_pipeline -- \
  --out-dir /tmp/mudroom-out \
  --inputs shot1.dng shot2.raf \
  --lut look.cube \
  --preset neutral \
  --widths 640,1280,2048 \
  --formats jpeg,webp,jxl \
  --metadata web-safe
```

Per-frame sidecars named `<stem>.base.xmp`, `<stem>.ours.xmp`, and
`<stem>.theirs.xmp` next to each input are merged automatically (or override
with `--xmp-base`, `--xmp-ours`, `--xmp-theirs`).

### Run the companion `img` CLI shell workflow

```sh
./examples/mudroom_cli_pipeline.sh /tmp/mudroom-cli-out
```

Set `IMG_BIN` (falls back to `LIBIMG_BIN`) and `MUDROOM_EXAMPLE_BIN` to point at
prebuilt binaries and skip `cargo run`.
