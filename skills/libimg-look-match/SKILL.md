---
name: libimg-look-match
description: Fit a 6-stage pure-image StyleProfile from aligned (RAW, target) exemplar pairs and run a closed-loop single-image visual refinement workflow (preview inspection, editorial color/texture overrides, perspective/lens geometry, crop verification, and full-resolution export) using the img CLI or MCP server. Use when matching a camera/film look from RAW+JPEG pairs, tuning a single photo's exposure/WB/spatial stages, or straightening/keystoning/cropping an image with libimg-agent. Do not use for multi-photo catalog management, scene clustering, or batch sidecar orchestration (those belong in an external application layer such as Mudroom).
license: MIT OR Apache-2.0
---

# `libimg` Single-Image Look Matching & Visual-Loop Editing

This skill drives `libimg-agent`'s `img` binary (or its stdio JSON-RPC 2.0
MCP server, `img mcp`) through a deterministic, closed-loop, **pure-image**
workflow:

1. **Probe** exemplar and target inputs (zero-pixel header check).
2. **Fit** a 6-stage `StyleProfile` (`.toml` or `.json`) + optional
   SHA-256-linked residual 3D `.cube` LUT from `1..=64` aligned `(RAW, target)`
   pairs.
3. **Render & preview** a single RAW or decoded image with `apply-style` +
   `preview`.
4. **Inspect visually** (plus JSON headroom diagnostics) for highlight clipping,
   skin/white-balance cast, spatial/texture balance, leaning verticals, tilted
   horizon, lens distortion, and crop framing.
5. **Iterate** single-image editorial and geometry flags (always keeping the
   original source untouched).
6. **Export** the final full-resolution asset and verify output metadata/hash.

> **Scope boundary:** `libimg` and `libimg-agent` are strictly pure-image. Do
> not implement or expect SQLite catalogs, multi-photo scene clustering,
> contact-sheet review loops, or override-collection sidecars inside `libimg`.
> For scaling across hundreds of culled RAWs in an external app layer, see
> [`specs/mudroom/SPEC.md`](../../specs/mudroom/SPEC.md).

## Running the CLI / MCP Server

If `img` is not already on `PATH`, build it from the repository root:

```bash
cargo build --locked --release -p libimg-agent --bin img
# Binary: ./target/release/img
```

All commands emit human-readable text by default; pass `--agent` (or set
`IMG_AGENT=1`, with `LIBIMG_AGENT=1` fallback) for compact, ANSI-free,
schema-bound JSON/NDJSON, or `--json` / `--ndjson` for explicit structured
output (`--format human` selects text). All commands honor
global `ResourceBudget` flags: `--max-width`, `--max-height`, `--max-mem`
(e.g. `512M`, `2G`), `--max-bytes-read`, and `--timeout-ms`. Budget violations
exit with code `2` (`BUDGET_EXCEEDED`).

## Step 1 — Probe Inputs

Verify that each exemplar `(RAW, target)` pair has **identical** pixel
dimensions (transposed `W×H` vs `H×W` is rejected) and inspect the source
container before fitting:

```bash
img probe --exif --icc exemplar.dng exemplar_target.jpg subject.dng
```

## Step 2 — Fit a `StyleProfile`

Fit from a single aligned `(RAW, target)` pair (defaults to `scene-adaptive`
Stage 2 mode with stronger LUT regularization) or repeat `--pair` for `2..=64`
pairs (defaults to `static` mode):

```bash
img fit-style \
  --pair exemplar.dng exemplar_target.jpg \
  -o looks/warm.toml \
  --cube looks/warm.cube \
  --lut-size 33 \
  --name "Warm Editorial" \
  --grain-seed 42
```

Key options and behavior:
- **Output format:** inferred from `.toml` or `.json` (override with
  `--profile-format toml|json`).
- **Residual `.cube` LUT (`--cube`):**
  - When supplied, writes the Stage 4 residual 3D `.cube` LUT, records its
    SHA-256 digest in `color_grade.residual_lut.digest`, and sets
    `residual_lut_path` to a relative path **only** when `--cube` sits inside
    `--output`'s parent directory (`residual_lut_linked: true`). If placed
    elsewhere, pass `--cube` explicitly to `apply-style`.
  - When omitted, `color_grade.residual_lut` is cleared so the saved profile is
    self-contained (Stages 1–3, Stage 4 1D tone curve, Stages 5–6) and directly
    applicable without a `.cube` file (including inline inside a
    `libimg.dag@v1` `apply_style` node).
- **Sensor profile & camera:** pass `--dcp sensor.dcp` to apply and embed a
  Stage 1 binary `.dcp`, and `--camera-profile <id>` (with `--config` if
  hot-loaded) to override camera calibration lookup.
- **Spatial stages:** all 6 stages fit by default; pass `--no-spatial` to skip
  Stages 3, 5, and 6 (vignette, halation, clarity, sharpen, grain).
- **Adaptation mode:** override the default with
  `--mode static|highlights-only|scene-adaptive`.
- **Reading the report (`libimg.style_fit@v1`):** check `mean_de2000`,
  `p95_de2000`, `max_de2000`, `psnr_db`, `learned_ev_delta`,
  `learned_wb_temp_delta`, `learned_wb_tint_delta`,
  `reference_source_headroom`, `target_headroom`, and `stages`. Accuracy
  metrics score the emitted profile's Stages 1–5 (with the residual LUT when
  `--cube` is written; stochastic Stage 6 grain is omitted during scoring to
  avoid double-counting uncorrelated noise variance). For multi-pair fits,
  `mean_de2000` is sample-weighted, `p95_de2000` is the worst-pair p95, and
  `psnr_db` is pooled from sample-weighted sRGB MSE (`null`/omitted when MSE is
  `0`).

## Step 3 — Render & Generate an Inspection Preview

Apply the profile to a single RAW/DNG or decoded image (always writing to a
distinct output path — overwriting inputs, profiles, or `.cube` files is
rejected), then render a bounded preview (`1..=1024` px long edge) to inspect:

```bash
img apply-style subject.dng \
  --profile looks/warm.toml \
  -o work/pass1.png

img preview work/pass1.png --max-edge 768 -o work/pass1_preview.png
```

Over MCP, `preview` returns inline base64 (capped at `64 KiB` raw encoded
bytes; keep `max_edge` around `256–512` or write to `output` and inspect the
file directly to avoid truncation).

## Step 4 — Visual Inspection Checklist

Inspect **both** the rendered preview image and the `libimg.style_apply@v1` JSON
report (`output_headroom`, `raw_clipped_fraction`, `adaptive_ev_offset`,
`active_stages`, `geometry`):

1. **Exposure & highlight clipping:** Check `output_headroom.clipped_fraction`
   and `peak_p99` alongside bright skies, speculars, and white clothing. Check
   `luma_p01`/`luma_p05` for crushed shadows and `luma_p50` for midtone key.
2. **White balance & skin tones:** Look for cool/blue or warm/amber casts and
   green/magenta tint shifts on neutral surfaces and skin.
3. **Spatial & texture stages:** Check corner falloff (vignette), red-orange
   glow around bright highlights (halation), midtone crunch/halos (clarity),
   edge ringing (sharpen), and grain strength/consistency.
4. **Horizon & perspective:** Check whether the horizon tilts, vertical
   architectural lines converge toward the top/bottom, or horizontal edges
   converge toward the left/right.
5. **Lens distortion:** Check straight edges near frame borders for outward
   bowing (barrel) or inward pinching (pincushion).
6. **Crop & framing:** Confirm zero unwanted transparent/black border triangles
   (use `--auto-crop`), verify subject headroom and anchor placement, and check
   `geometry.auto_crop_rect` and `geometry.output_rect` so you do not crop away
   essential content.

## Step 5 — Iterate Editorial & Geometry Overrides

Re-run `apply-style` from the **original** `subject.dng` (never chain lossy
edits onto `pass1.png`) so resampling stays single-pass in linear sRGB.

### Editorial Override Flags (and MCP/DAG keys)

| CLI flag | MCP / DAG key | Range | Semantics |
| :--- | :--- | :--- | :--- |
| `--ev` | `ev` | `[-16, 16]` | Additive exposure shift in stops (combined `ev_delta` also in `[-16, 16]`). |
| `--wb-temp` | `wb_temp` | `[-8000, 8000]` | Additive WB temperature delta in Kelvin (`+` warms, `-` cools). |
| `--wb-tint` | `wb_tint` | `[-250, 250]` | Additive green-magenta tint delta (`+` magenta, `-` green). |
| `--vignette` | `vignette` | `[-2, 2]` | Stage 3a radial `k2` override (`-` darkens corners, `0` disables). |
| `--halation` | `halation` | `[0, 2]` | Stage 3b halation strength override (`0` disables bloom & halation; defaults radius to `5.0` px if `0`). |
| `--clarity` | `clarity` | `[-1, 2]` | Stage 5a edge-preserving clarity amount (`0` disables). |
| `--sharpen` | `sharpen` | `[-1, 3]` | Stage 5b acutance/sharpen amount (`0` disables). |
| `--grain` | `grain` | `[0, 1]` | Stage 6 deterministic film-grain strength (`0` disables). |
| `--grain-seed` | `grain_seed` | `u32` | Deterministic Stage 6 PRNG seed override (same seed = bit-exact output). |

Omit `--profile` for standalone editorial edits (with optional `--cube`); in
standalone mode only `--mode static` is valid.

### Single-Pass Geometry & Crop Flags (shared by `apply-style` and `geometry`)

Composed in one inverse warp: `undistort → keystone → homography → rotate →
scale`, followed by optional inscribed `auto_crop` and editorial `crop`.

| CLI flag | MCP / DAG key | Range / Format | Sign convention & notes |
| :--- | :--- | :--- | :--- |
| `--keystone-v` | `keystone_v` | `[-60, 60]` deg | `+` widens top (fixes camera pitched up / verticals converging upward). |
| `--keystone-h` | `keystone_h` | `[-60, 60]` deg | `+` widens left (fixes horizontals converging toward the left). |
| `--focal` | `focal` | `[0.25, 16]` | Normalized focal length `f = focal * max(w, h)` (default `1.0`). |
| `--homography` | `homography` | 9 CSV floats (`3×3` array in JSON) | Row-major forward `src -> canvas` matrix; finite, non-singular. |
| `--rotate` | `rotate_deg` | `[-360, 360]` deg | Clockwise rotation (`+` lowers right side / lifts left side). |
| `--scale` | `scale` | `[0.05, 20]` | Uniform zoom around canvas center (default `1.0`). |
| `--k1`, `--k2` | `k1`, `k2` | `[-2, 2]` | `k1 < 0` corrects barrel; `k1 > 0` corrects pincushion. |
| `--distortion-center` | `distortion_center` | `cx,cy` in `[0, 1]` (`[cx, cy]` in JSON) | Optical center (default `0.5,0.5`). |
| `--output-size` | `output_size` | `WxH` (`[w, h]` in JSON) | Destination canvas before cropping. |
| `--auto-crop` | `auto_crop` | bool | Inscribed rectangle of strictly valid in-bounds source pixels. |
| `--crop` | `crop` | `x,y,w,h` or `norm:x,y,w,h` (JSON: `{"kind":"pixels"\|"normalized",x,y,width,height}` or `{"kind":"aspect",aspect_w,aspect_h,anchor?,offset?}`) | Mutually exclusive with `--aspect`. Prefer `norm:` for resolution-independent crops. |
| `--aspect` | `aspect` | `W:H` (e.g. `4:5`, `16:9`) | Mutually exclusive with `--crop`. |
| `--anchor` | `anchor` | `ax,ay` or named (`[ax, ay]` in JSON) | Requires `--aspect`. Names: `center`, `top`, `bottom`, `left`, `right`, `top-left`, `top-right`, `bottom-left`, `bottom-right`. |
| `--offset` | `offset` | `ox,oy` in `[-1, 1]` (`[ox, oy]` in JSON) | Requires `--aspect`; clamped frame-fraction shift. |
| `--filter` | `filter` | `bilinear\|bicubic\|lanczos3` | Default `bicubic`; use `lanczos3` for crisp final exports. |
| `--border` | `border` | `zero\|clamp\|reflect` | Default `zero` (in-domain edge taps clamped to avoid fringes). |

Example refinement pass:

```bash
img apply-style subject.dng \
  --profile looks/warm.toml \
  --ev -0.35 --wb-temp 250 --wb-tint -4 \
  --vignette -0.18 --halation 0.06 --clarity 0.15 --sharpen 0.25 \
  --grain 0.03 --grain-seed 101 \
  --k1 -0.08 --keystone-v 9.5 --rotate -1.4 \
  --auto-crop --aspect 4:5 --anchor top --offset 0.0,0.05 \
  --filter lanczos3 \
  -o work/pass2.png

img preview work/pass2.png --max-edge 768 -o work/pass2_preview.png
```

For geometry-only adjustments on an already-graded image (preserving pixel
format and color metadata, with a direct byte-copy fast path for identity-warp
crops):

```bash
img geometry graded.png -o final_crop.png \
  --keystone-v 6.0 --rotate -0.8 --auto-crop --aspect 3:2 --anchor center
```

Stop iterating once highlights/shadows, WB/skin tones, verticals/horizon, and
framing meet the goal (typically 1–3 passes).

## Step 6 — Full-Resolution Export & Verification

- **Display formats** (`.jpg`, `.png`, `.webp`, `.avif`, `.jxl`, `.tiff`, etc.)
  are encoded by `apply-style` as IEC 61966-2-1 **sRGB**
  (`output_transfer: "srgb"`).
- **Linear HDR formats** (`.exr`, `.hdr`) keep **linear sRGB** `RGBA_F32`
  (`output_transfer: "linear"`).
- Record the exact final command, `output_width`×`output_height`,
  `output_bytes`, `output_sha256`, and `grain_seed` for reproducibility. Use
  `img diff a.png b.png` to verify exact/quantitative parity between two
  renders, or `img export` for a single-decode responsive `srcset` pyramid.

## MCP & `libimg.dag@v1` Parity

- **MCP tools (`img mcp`):** `fit_style`, `apply_style`, and `geometry`
  mirror the CLI flags above (snake_case keys, `mode` values `static` /
  `highlights_only` / `scene_adaptive`, `rotate_deg` instead of `rotate`, and
  `pairs: [{"raw": "...", "target": "..."}]`). Unknown keys are rejected and
  per-call budget fields can only tighten the server's `ResourceBudget`.
- **DAG ops (`img ops --json-schema`, `plan`, `run`):**
  - `geometry` (category `spatial`): accepts all `GeometrySpec` fields, with
    zero-pixel `plan_geometry` preflight in `img plan`.
  - `apply_style` (category `style`): strictly **path-free** and
    content-addressed — accepts an optional inline serialized `StyleProfile`
    JSON object (without an external `residual_lut` reference), `mode`, and
    editorial overrides. For profiles referencing an external `.cube` LUT, use
    `img apply-style` or MCP `apply_style`.

## Safety & Failure Modes

- **Untrusted `StyleProfile` hints:** `apply-style` only auto-loads
  `residual_lut_path` when it is a plain relative path inside the profile's
  directory (rejecting `..`, `.`, absolute paths, `\`, NUL bytes, colon/drive
  prefixes, and symlinks) and verifies `CreativeLutRef.digest` (SHA-256) when
  present. Pass `--cube` explicitly for external or symlinked LUTs.
- **Horizon-crossing / singular warps:** extreme keystone with tiny `--focal`
  (e.g. `--keystone-v 60 --focal 0.25`) or singular `--homography` matrices fail
  closed before writing any output. Increase `--focal` or reduce tilt.
- **Regular files only:** directories, empty/NUL paths, and non-regular files
  are rejected; `--output` must never collide with any input, profile, or
  `.cube` path.
