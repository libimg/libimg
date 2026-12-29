# Mudroom — End-to-End Photo Pipeline & Catalog Specification

- **Status:** Design specification only (**not implemented yet**).
- **Location:** Kept inside the `libimg` repository for now to drive `libimg`'s
  modular, high-performance pure-image primitives. Mudroom itself is **not** a
  `libimg` runtime crate and will be implemented as a separate application layer
  (or sibling repository) on top of `libimg`.
- **Companion document:** [`ADAPTERS.md`](ADAPTERS.md) (bidirectional catalog
  and sidecar interoperability for 6 photography applications).

## 1. Purpose & Architectural Boundary

Mudroom is a fast, local-first, agent-friendly photography workflow covering
four stages — **Ingest → Review & Cull → Consistent-Look Edit → Publish** —
backed by a durable, interoperable catalog manager.

Its core design invariant is a **strict boundary between `libimg` and
Mudroom**:

| Responsibility | Owner | Notes |
| :--- | :--- | :--- |
| Bounded I/O traits (`ByteSource`, `ByteSink`/`MultiSink` tee), ZIP/`.eip` span inspection, header probing, embedded RAW preview extraction | `libimg` | Zero cloud SDKs, zero network auth, zero catalog logic. |
| Codecs, RAW unpack/demosaic, `SmartRAW`, `ImageStore` tile/mip pyramids, `libimg-wgpu` tiled GPU compute | `libimg` | Pure-image, `ResourceBudget`-enforced, Safe/SIMD/GPU parity. |
| EXIF/IPTC/XMP packet parsing & lossless-passthrough serialization | `libimg` | Pure byte/DOM transform; no filesystem watcher or DB. |
| Programmatic cull metrics (sharpness, clipping, blur, perceptual hash), `LookProfile` math solver & outlier score | `libimg` | Deterministic, pure-image, zero ML weights or LLM calls. |
| 6-stage `StyleProfile` fit/apply (`T1` `.dcp`, adaptive RAW tone/highlight recovery, vignette/halation, `T2` 1D tone curve + `.cube` 3D LUT, clarity/sharpen, grain), single-pass editorial geometry/crop, `compose_contact_sheet`, single-image CLI/MCP & `SKILL.md` | `libimg` | Strictly pure-image & single-image (`1..=64` exemplar fit, 1-image apply/geometry); zero batch workflow state. |
| ICC/CICP color management, soft-proofing, resampling, output sharpening, multi-format encoding | `libimg` | Linear-light, reproducible, one color engine. |
| Concrete cloud/NAS transports (S3, GCS, SMB, SFTP), retry/resume journals, rename/path templates | **Mudroom** | Implements `libimg-io` traits. |
| Catalog DB (SQLite `WAL` + `FTS5`), `.xmp` sidecar sync, `blake3` asset identity, collections, virtual copies | **Mudroom** | Zero catalog state inside `libimg`. |
| Multi-photo 4-tier batch stylistic orchestration (parallel proxy fan-out, scene/lighting clustering, contact-sheet review loops, outlier triage, `.mudroom.toml` / catalog override sidecars) | **Mudroom** | Orchestrates `libimg` / `libimg-agent` pure-image primitives; never lives inside `libimg` crates. |
| Bidirectional 3rd-party catalog adapters (Lightroom, Photo Mechanic, Capture One, darktable, digiKam, Apple Photos) | **Mudroom** | Specified in [`ADAPTERS.md`](ADAPTERS.md). |
| UI, keyboard culling loop, agent orchestration/prompts, book layout (PDF/pagination), web gallery HTML/hosting | **Mudroom** | Calls `libimg` / `libimg-agent` APIs. |

## 2. The Four-Step Pipeline

### Step 1 — Modular Single-Read, Multi-Destination Ingest

**Goal:** Move images from any source (SD/CFexpress card, local disk, NAS,
object store) into the right metadata-derived paths across `N` destinations
simultaneously, reading each source byte **at most once**.

- **Pluggable sources & destinations:**
  - `IngestSource` wraps `libimg-io`'s `ByteSource` (or a sequential
    `StreamSource`) plus directory/prefix listing, optional size/mtime hints,
    and a `ConcurrencyHint` (e.g., `Sequential` for single-channel SD cards or
    spinning HDDs; `Parallel(k)` for NVMe, SMB/NFS, or high-latency object
    stores).
  - `IngestDest` wraps `libimg-io`'s `ByteSink` trait (open staging target, write
    chunk, `fsync`/commit, atomic rename/finalize, abort/cleanup, optional
    same-filesystem `reflink` / `copy_file_range` fast path). Adding a new
    backend (local FS, NAS/SMB, S3, GCS, SFTP) requires implementing only one
    trait — zero changes to the ingest pipeline or `libimg`.
- **Single-pass header buffer + tee fan-out:**
  1. Read the initial `64–256 KiB` into a bounded header buffer in RAM.
  2. Parse format, dimensions, and EXIF/IPTC/XMP capture metadata (date, camera,
     serial, lens, sequence number) *plus* check for an embedded preview byte
     range. (If a format stores EXIF past the initial window — e.g., tail-placed
     ISOBMFF/TIFF metadata — stream into a temporary staging path on each
     destination and finalize the destination path on commit, or issue one
     bounded range read when the source is seekable.)
  3. Resolve destination paths from the user's template (e.g.,
     `{yyyy}/{yyyy-mm-dd}/{camera}/{orig_stem}.{ext}`) before writing.
  4. Flush the header buffer and stream remaining chunks concurrently through a
     bounded-backpressure `MultiSink` tee to all `N` destinations while
     updating a streaming **`blake3`** digest (and optionally capturing the
     embedded JPEG preview bytes on the fly as the stream passes their offset!).
  5. Finalize each destination atomically (temp file → verify byte count &
     optional read-back/remote checksum → rename). Record per-destination
     completion in an idempotent ingest journal so interrupted transfers resume
     without duplicating or corrupting files, and a slow cloud sink can
     optionally be decoupled into an async spool behind fast local sinks.
- **Adaptive parallelism:** Separate the **source-read concurrency** (1–2 for
  removable flash/HDD to avoid seek thrash; 8–32 for high-RTT network/cloud to
  hide latency), **CPU parse/hash pool** (bounded by cores), and **per-sink
  write concurrency** (independent bounded queues per destination).
- **Performance target:** Saturate source link bandwidth; `< 0.5 ms` header
  parse overhead per file; zero duplicate source reads on the happy path;
  idempotent re-runs via `blake3` + `(size, mtime)` skip index.

### Step 2 — Instant Review & Cull + Token-Cheap Agent Hooks

**Goal:** Match or beat Photo Mechanic's perceived-instant browsing from the
first millisecond after ingest, while enabling optional AI agents to assist with
flagging, grouping, and tagging at minimal bandwidth and token cost.

- **Tiered progressive preview ladder (never demosaic 45 MP just to browse):**
  1. **Tier 0 — Embedded RAW preview (`< 1 ms` extract):** Range-read the
     camera's embedded full/medium JPEG (or thumbnail) straight out of the RAW
     container via `ByteSource` without decoding the mosaic, and decode it with
     SIMD JPEG + EXIF orientation (plus DCT shrink-on-load for grid views).
  2. **Tier 1 — Fast `SmartRAW` proxy (`1–5 ms` warm):** Cached mip levels in
     `libimg-store` (`ImageStore` / `TileSource`) at `512 px` and `2048 px` for
     consistent color-managed browsing when embedded previews are tiny, absent,
     or baked with unwanted camera picture styles.
  3. **Tier 2 — 1:1 / 2:1 loupe ROI:** On-demand seekable tile/ROI RAW decode
     and tiled `libimg-wgpu` (or CPU SIMD) demosaic around the cursor/focus
     point, prefetching `±K` neighbor frames on a cancelable background queue
     (using `IdleSyncPolicy` / `FgGuard` so foreground navigation always wins).
- **Programmatic cull telemetry (computed locally in `libimg`, 0 LLM tokens):**
  - **Sharpness / focus score:** Multi-scale Laplacian/Tenengrad variance
    (global, center, and a coarse `8×8` spatial grid so off-center subjects and
    AF-point regions are scored accurately).
  - **Motion-blur indicator:** Directional gradient anisotropy / edge-width
    ratio distinguishing soft defocus from directional camera shake.
  - **Exposure health:** Clipped-highlight % (per-channel and all-channel,
    distinguishing specular glints from large blown regions), crushed-shadow %,
    and key luminance percentiles (`p1, p5, p25, p50, p75, p95, p99`).
  - **Burst & near-duplicate clustering:** 64-bit/256-bit perceptual hash
    (`pHash` / `dHash`) + capture-timestamp delta + exposure-bracket detection
    (for HDR/burst stacking).
  - **Optional noise estimate:** Flat-patch high-frequency MAD in linear/luma
    space.
- **Token-minimal agent hook:**
  - Agents never receive raw 45 MP files. Mudroom streams a compact NDJSON
    manifest of per-frame telemetry + burst group IDs, paired with either
    `256–384 px` thumbnails (`~6–12 KiB` WebP/JPEG/JXL each) or tiled **contact
    sheets** (e.g., `4×4` or `5×5` labeled grids with frame indices and focus
    crops), letting an agent triage, flag, and keyword **50+ photos per turn**.
  - Agent outputs are **proposals** (structured JSON: `pick | reject |
    unflagged`, `rating`, `color_label`, `keywords`, `confidence`, `reason`)
    written into a reviewable namespace/layer — never silently deleting files
    or overwriting explicit human picks.

### Step 3 — Deterministic "Fixed Look" Grading (95% Math, ~5% Agent)

**Goal:** Instead of copying a fixed slider delta (`+0.7 EV`, `+400 K`) across
changing light, define a **target `LookProfile`** and solve deterministically
for the *per-image delta* that brings each photo into that look — flagging
photos that are too different instead of mangling them.

- **`LookProfile` representation (compact, versioned, style-agnostic):**
  - **Target tonal envelope (in `OKLab` / CIE `Lab`):** Target luminance
    percentiles (`p1, p5, p10, p25, p50, p75, p90, p95, p99`), midtone contrast
    slope, black-point lift, shadow/highlight headroom, and optional
    scene-key weighting (low-key / neutral / high-key).
  - **Target chromatic envelope:** Neutral-axis white-balance anchor, global
    and shadow/midtone/highlight chroma distribution, hue-sector chroma/shift
    targets, and an optional protected skin-tone hue/chroma corridor.
  - **Creative transform (arbitrary styles):** Parametric tone curve (e.g.,
    `Sigmoid` / filmic / spline), split-toning, HSL/OKLCH curve, and/or an
    optional referenced 3D LUT (`.cube` or compact binary, addressed by
    `blake3`) applied *after* normalization.
  - **Solver bounds & outlier thresholds:** Maximum allowed `|ΔEV|`,
    `|Δtemp_K|`, `|Δtint|`, `|Δblack|`, `|Δhighlight|`, `|Δcontrast|`,
    `|Δchroma|`, plus residual-error and clipping-risk thresholds.
  - **Size:** A few hundred bytes to a few KiB of JSON/TOML (excluding optional
    3D LUT), trivially shareable over a network or authored from 1–N reference
    "hero" edits.
- **Fast deterministic solver (`< 3 ms` per image on a `256–512 px` linear proxy):**
  1. Downsample the linear, camera-profiled (`DCP`/matrix) `SmartRAW` proxy to
     `~256×256` (or `512 px` long edge) and compute robust masked statistics
     (excluding clipped pixels and extreme specular outliers).
  2. Solve a bounded, regularized optimization (closed-form initialization +
     small-dimension coordinate/Gauss-Newton refinement in `OKLab`) for the
     minimal parametric `EditDelta`:
     `(ev_delta, wb_temp_delta, wb_tint_delta, black_lift, shadow_lift,
     highlight_protect, contrast_delta, chroma_scale)`
     such that applying `EditDelta` followed by the `LookProfile`'s creative
     transform matches the target envelope while respecting parameter bounds
     and preserving temporal/burst smoothness across adjacent frames in a
     sequence.
  3. Emit `SolveResult { delta, residual_l, residual_c, wb_confidence,
     clipped_hl_pct, status: Matched | Clamped | Outlier, reasons: [...] }`.
- **Outlier callout & minimal agent escalation:**
  - Flag `Outlier` when any of: residual `OKLab` distance exceeds threshold,
    required adjustment hits a clamp bound, scene dynamic range exceeds
    headroom (extreme backlight / blown highlights), bimodal chromaticity
    indicates mixed lighting (e.g., neon + tungsten), or the frame is
    monochrome/extreme-key relative to the profile.
  - Only the **~5–10% flagged outliers** are sent to an agent or human review
    queue — packaged as a tiny `384 px` before/after contact strip plus the
    compact JSON `SolveResult` and `LookProfile` summary (never full RAWs, and
    never asking an LLM to eyeball sliders for 1,000 normal frames).
  - The solver is **100% deterministic** across runs and outputs pure
    parametric `SmartRAW` adjustments stored in `.xmp` sidecars (no baked
    pixels, instant re-solving when a `LookProfile` changes).

#### 4-Tier Batch Stylistic Editing Workflow (Mudroom-Orchestrated)

**Goal:** Scale `libimg`'s pure-image 6-stage `StyleProfile` matching and
single-pass editorial geometry/crop operations cleanly to **hundreds of culled
RAWs** while keeping all multi-photo orchestration, clustering, review loops,
and override persistence strictly inside **Mudroom** (never inside `libimg` or
`libimg-agent` crates).

- **Tier 1 — Exemplar `StyleProfile` Fit & Parallel Deterministic First Pass:**
  - Fit one (or more) 6-stage `StyleProfile` recipes (`.toml`/`.json` + optional
    SHA-256-linked residual `.cube` 3D LUT) from `1..N` user-picked aligned
    `(RAW, target JPEG)` exemplars via `libimg fit-style` /
    `fit_style_from_raw_pairs` (zero-shot single-pair `SceneAdaptive` default,
    or multi-pair `Static` sweep; optional Stage 1 `T1` `.dcp`).
  - Mudroom's bounded worker pool then runs the fitted 6-stage `StyleProfile` +
    scene-adaptive RAW edits across all culled RAWs in parallel via `libimg`
    (`develop_raw_with_style` / `libimg apply-style`), emitting fast
    `512–1024 px` proxy previews plus compact per-photo diagnostics:
    `highlight_clip_%`, `shadow_clip_%`, `wb_shift`, `estimated_tilt_deg`,
    `exif_timestamp`, and `luma_hist` (sourcing `HeadroomStats`,
    `StyleApplyReport`, `compute_cull_telemetry`, and EXIF from `libimg`, with
    `estimated_tilt_deg` computed as a Mudroom-side horizon/edge heuristic).
- **Tier 2 — Scene / Burst Clustering + Contact-Sheet Review ("Edit 1 Hero → Propagate to Scene"):**
  - Mudroom groups shoots of hundreds of photos into `~15–30` lighting/location
    scene clusters using EXIF timestamp gaps, capture metadata/burst IDs, and
    lighting/luminance histogram similarity (assigning per-cluster
    `StyleProfile`s when a shoot spans distinct lighting setups).
  - For each cluster, Mudroom renders numbered `4×4` / `5×4` contact-sheet
    mosaics by calling `libimg`'s pure-image `compose_contact_sheet` primitive,
    enabling single-call visual review (human or agent) or 1-hero-per-scene
    tweaking.
  - Approved per-scene `StyleProfile` selection and WB/exposure/highlight/style
    deltas are propagated by Mudroom across every member of the cluster and
    re-applied individually through `libimg`.
- **Tier 3 — Outlier-Only Bespoke Visual-Loop Editorial Refinement (~5–10% of photos):**
  - Mudroom auto-flags only photos exceeding configurable diagnostic thresholds
    (e.g., `highlight_clip_% > 2%`, `|estimated_tilt_deg| > 1°` for crooked
    horizons or architectural keystone, `SolveStatus::Outlier`, or explicit
    hero selects) rather than running an agent over every frame.
  - For each flagged photo, Mudroom invokes a closed-loop visual review using
    `libimg-agent` (`apply-style`, `geometry`, `preview`, or MCP `apply_style` /
    `geometry` / `preview`) guided by the pure-image visual-loop skill
    ([`skills/libimg-look-match/SKILL.md`](../../skills/libimg-look-match/SKILL.md))
    to compute per-photo editorial overrides (EV, WB temp/tint,
    highlight/shadow/mode adjustments, vignette, halation, clarity, sharpen,
    grain/seed) and single-pass geometry/crop overrides (vertical/horizontal
    keystone, horizon straighten, `k1`/`k2` radial distortion, `auto_crop`,
    crop/aspect/anchor/offset).
- **Tier 4 — Two-Resolution Non-Destructive Persistence & Full-Resolution Export:**
  - All interactive and agent preview iterations run on fast proxy buffers and
    write lightweight, non-destructive per-photo override records — persisted
    by Mudroom in portable `.mudroom.toml` override/collection sidecars (and
    mirrored in `mudroom:`-namespaced `.xmp` sidecars, indexed in the
    rebuildable SQLite cache; raw originals are never mutated and zero pixels
    are baked during iteration).
  - Crops are stored in resolution-independent form (`CropSpec::Normalized` /
    `norm:x,y,w,h` or `CropSpec::Aspect` with `anchor`/`offset`, or scaled
    explicitly from proxy to full-res coordinates) alongside the deterministic
    `grain_seed`, `StyleProfile` reference, and residual `.cube` digest.
  - Once review is approved, Mudroom triggers one final parallel
    full-resolution `libimg` re-render/export pass (directly from each original
    RAW through `develop_raw_with_style` + `apply_geometry_rgba_f32`, or
    `libimg apply-style` / `libimg export`), verifying output hashes into the
    publish manifest.

### Step 4 — Print, Book & Web Publishing (One Color Engine)

**Goal:** Render directly from the canonical linear `SmartRAW` / `ImageIR`
graph to every output target in a single color-managed pass (zero repeated
lossy intermediate round-trips).

- **Print & fine-art targets:**
  - Exact physical sizing (`width_in × height_in × target_ppi`, e.g., 300/360
    PPI) with linear-light resampling and **output-PPI / viewing-distance /
    media-tuned sharpening** (matte vs. glossy).
  - **ICC v2/v4 soft-proofing & conversion:** Perceptual, relative
    colorimetric, and saturation intents, black-point compensation (BPC),
    paper-white simulation, out-of-gamut mask/percentage telemetry, and
    16-bit RGB or CMYK TIFF (plus PNG/JPEG where required by labs).
- **Book targets:**
  - Batch-render color-consistent, bleed-aware, spread-matched plates (with
    shared `LookProfile` + paper-profile soft-proof and minimum-effective-PPI
    warnings). Page layout, typography, and PDF/X assembly live in Mudroom (or
    an external layout tool), consuming `libimg`-rendered plates.
- **Web & archival targets:**
  - One decode → multi-branch `libimg.dag@v1` fan-out emitting responsive
    `srcset` pyramids (e.g., `640 / 1280 / 2048 / 3840 px`) in `sRGB` and
    `Display P3` (plus HDR / `ISO 21496-1` gain-map Ultra HDR where desired)
    across `JXL`, `AVIF`, `WebP`, and `JPEG`.
  - Configurable metadata policy per preset (strip GPS/serial/private notes,
    preserve copyright/creator/ICC/CICP, embed `sRGB`/`P3` profile).
  - Output manifests emitted as deterministic JSON/NDJSON (paths, dimensions,
    byte sizes, `blake3`/SHA-256, color space) for static-site generators or
    gallery uploaders.

## 3. Catalog Architecture: `.xmp` Truth + Rebuildable SQLite Cache

- **Source of truth — standard `.xmp` sidecars:**
  - Every rating, pick/reject flag, color label, hierarchical keyword, caption,
    copyright, GPS tag, crop, and parametric edit recipe is persisted to a
    standard `.xmp` sidecar (`xmp:`, `dc:`, `photoshop:`, `Iptc4xmpCore:`,
    `lr:`, plus a versioned `mudroom:` namespace for `LookProfile` refs,
    `EditDelta`, `blake3` ID, and agent proposals).
  - Sidecar writes are **atomic** (temp file + `fsync` + rename) and preserve
    all unknown/foreign XML namespaces, attributes, and RDF subtrees verbatim.
  - Collection/album membership and virtual copies are also mirrored in a
    portable, human-readable catalog manifest (`.mudroom/collections.json` or
    per-collection files) alongside sidecars so **deleting the SQLite database
    loses zero user metadata**.
  - Raw camera originals are **never mutated in place**.
- **Content-addressed identity (`blake3`):**
  - Every asset is keyed by the `blake3` digest of its original file bytes
    (with a fast `(size, mtime_ns, inode)` stat guard to skip re-hashing
    unchanged files).
  - Renamed, moved, or duplicated files across drives/NAS auto-relink cleanly
    without ever becoming permanently "missing".
  - `RAW + JPEG` pairs and burst/HDR stacks link by `(capture_time, stem,
    camera_serial)` while retaining distinct per-file `blake3` IDs.
- **Instant rebuildable index — SQLite (`WAL` + `FTS5`):**
  - `PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA
    foreign_keys = ON;` for concurrent readers (UI, cull prefetcher, agent) and
    a single batched writer.
  - `FTS5` virtual table indexing filenames, titles, captions, keywords,
    locations, camera/lens, and agent-proposed tags for sub-millisecond search.
  - Stores cached telemetry, preview-cache keys, `sidecar_mtime` +
    `sidecar_blake3` for 3-way conflict detection when an external app edits an
    `.xmp` file, and adapter sync cursors.
  - Full cold rebuild scans originals + `.xmp` sidecars + collection manifests
    in parallel and reproduces the identical logical catalog state.
- **Conflict policy:** When both Mudroom and an external app modify a sidecar
  since the last recorded `sidecar_blake3`, merge disjoint fields
  automatically and surface true same-field conflicts explicitly (never
  silently clobber either side).

## 4. Pure-Image `libimg` Primitives Contract

This table maps every Mudroom requirement to the exact `libimg` crate and
primitive. All 16 pure-image primitive rows below are now **Existing** (the 14
core rows landed modularly through M22, plus the 6-stage `StyleProfile` and
single-pass editorial geometry/CLI rows, without pulling Mudroom catalog/DB or
batch-orchestration state into `libimg`):

| Primitive | Crate | Status | Contract & Target |
| :--- | :--- | :---: | :--- |
| `ByteSource`, `FileSource`, `SliceSource`, `StreamSource`, `MeteredSource`, `ByteRange` coalescing | `libimg-io` | Existing | Stateless bounded range reads & streaming under `ResourceBudget`. |
| `ByteSink` & `MultiSink` single-read tee + bounded header-peek buffer | `libimg-io` | Existing | 1 read → `N` sinks (`ByteSink`, `MultiSink`, `HeaderRing`, `TeeFanout`) with bounded RAM (`64–256 KiB` peek), inline byte-range tap (for previews) & caller-supplied hasher hook (keeps `blake3` dep optional/external). |
| Bounded ZIP / `.eip` container span inspector | `libimg-io`, `libimg` | Existing | Zero-new-dep central-directory & local-header span reader (`inspect_zip_{bytes,source,source_with_options}`, `ZipArchiveIndex`, `ZipEntrySpan`, `EipEntryRole`, ZIP64 support) rejecting `..`/absolute/null/backslash/drive paths, Unix symlinks/special files & NTFS reparse points, duplicate names, encryption (default), compressed-overlap bombs, and ratio/size/entry bombs under `ResourceBudget` without reading payloads (non-`wasm32`). |
| Zero-pixel `probe` & `libimg-agent` (`ops --json-schema`, `libimg.dag@v1`, `--dry-run`, MCP) | `libimg`, `libimg-codec`, `libimg-ops`, `libimg-agent` | Existing | Header/capability probe (`<= 64 KiB` default), unified zero-pixel `probe --exif/--icc/--xmp/--previews` (`probe_container_metadata`, `inspect_icc_profile`, `list_raw_previews`), compact ANSI-free `--agent` / `LIBIMG_AGENT=1` NDJSON manifest streaming (`libimg.probe@v1`: EXIF/EV + preview span + `compute_cull_telemetry` via embedded preview or JPEG DCT shrink-on-load + `pHash`/`dHash` + deterministic burst/bracket cluster IDs, zero RAW mosaic decode), schema-bound DAG, and budget preflight (non-`wasm32`). |
| Embedded RAW preview extraction (`extract_raw_preview`) | `libimg-raw` | Existing | Range-read embedded JPEG/thumbnail span(s) + orientation (`list_raw_previews`, `extract_raw_preview`) across all 14 vendor RAW formats + DNG; `< 1 ms` extract, zero mosaic decode, `ResourceBudget`-bounded. |
| 14-vendor RAW + DNG unpack, seekable tile ROI, `SmartRAW`, `DCP`, demosaic, highlight recovery, `Sigmoid`, burst HDR | `libimg-raw` | Existing | Safe/SIMD/parallel bit-exact unpack; `Rcd`/`Amaze`/`DualRcdAmaze`/`XTransMarkesteijn`; sub-pixel burst HDR align+merge. |
| Multi-rep tiled/mipmapped store (`ImageStore`, `TileSource`, `IdleSyncPolicy`, `FgGuard`, `MipDamage`) | `libimg-store` | Existing | Foreground-priority proxy/ROI tile caching and cancelable background sync. |
| 2D-tiled GPU `SmartRAW` | `libimg-wgpu` | Existing | VRAM-capped 50+ MP tiled GPU execution with `XTransDirectional`/`XTransMarkesteijn`, full Adobe `DCP`, and sub-pixel burst HDR parity (`0.0` tile-seam error). |
| XMP / IPTC / `crs:` lossless-passthrough sidecar R/W, 3-way merge & adapter bridges | `libimg-core`, `libimg-raw`, `libimg` | Existing | Bounded XML/RDF parser & serializer (`XmpDocument`, `apply_crs_to_develop_params`, `develop_params_to_crs`) preserving unknown namespaces/attributes/nodes verbatim, 3-way disjoint merge (`merge_xmp_disjoint`, explicit `XmpMergeConflict` diagnostics retaining `base` on collision, multi-prefix URI resolution), hierarchical keyword `\|` ↔ `/` bridge (`convert_hierarchical_keyword{,s}`, `Escape`/`WarnOnly` + collision diagnostics), and `ColorLabelMap` (`photoshop:Urgency` ↔ `xmp:Label`, Lightroom/Photo Mechanic/custom presets); `max_metadata_bytes` enforced; zero XXE/entity expansion (non-`wasm32`). |
| Programmatic cull telemetry (`focus`, `blur`, `clipping`, `pHash`, `noise`) | `libimg-ops`, `libimg` | Existing | Deterministic `compute_cull_telemetry` (global/center/`8×8` Laplacian & Tenengrad, Sobel gradient anisotropy, per-channel clip/crush % & `p1..p99`, 64-bit `pHash`/`dHash` + `cluster_hashes_hamming`, optional flat-patch MAD noise); `ResourceBudget`-bounded. |
| Contact-sheet / grid tiling & fast shrink-on-load thumbnails | `libimg-ops`, `libimg-codec`, `libimg` | Existing | Clean-room JPEG DCT shrink-on-load `decode_jpeg_scaled` (`JpegScale::{Full, Half, Quarter, Eighth}`: `4×4`/`2×2`/`1×1` DC scaled IDCT, zero full-frame intermediate pixel buffer, optional EXIF orientation) + deterministic `compose_contact_sheet` (`ContactSheetSpec`, `Fit` thumbnails or 1:1 `FocusCrop`, optional border & frame-index badges, per-cell `cell_roi`/`image_roi`/`source_roi` layout metadata); `ResourceBudget`-bounded (non-`wasm32`). |
| `LookProfile` statistics, deterministic solver & outlier scorer | `libimg-ops`, `libimg` | Existing | `extract_look_profile` / `solve_look_profile` (`OKLab` 9-quantile/chroma/skin-corridor stats, bounded damped Gauss-Newton `EditDelta` solver `< 3 ms` on `256–512 px` proxy, `Matched \| Clamped \| Outlier` + `OutlierReason` codes, `smooth_edit_deltas`) + bounded 1D/3D `.cube` LUT parser (`parse_cube_lut` / `CubeLut`, `LUT_1D_SIZE <= 65536`, `LUT_3D_SIZE <= 128`, `DOMAIN_MIN`/`DOMAIN_MAX`, `NaN`/`Inf` rejection) with tetrahedral/trilinear `apply_cube_lut_rgba_f32` wired into `LookProfile::creative_lut` (`CreativeLutRef`, `apply_look_profile_rgba_f32`, `solve_look_profile_with_lut`). |
| 6-stage `StyleProfile` fit/apply, `.cube` export & CIEDE2000 | `libimg-ops`, `libimg-raw`, `libimg`, `libimg-agent` | Existing | `fit_sensor_dcp` (`T1` `.dcp`), `fit_style_from_raw_pairs` / `develop_raw_with_style` / `StyleProfile` (TOML/JSON, `AdaptiveApplyMode::{Static, HighlightsOnly, SceneAdaptive}`, `HeadroomStats`, Stage 3 vignette/halation, Stage 4 monotonic `ToneCurve1D` + regularized residual 3D `CubeLut` + `to_cube_bytes_with_options`, Stage 5 clarity/sharpen, Stage 6 deterministic luminance-keyed grain, `SpatialStages::peak_scratch_bytes`), `evaluate_color_match_rgba_f32` (CIEDE2000 + PSNR), plus pure-image `libimg fit-style` / `apply-style` CLI, MCP `fit_style` / `apply_style`, path-free `apply_style` DAG op, and [`skills/libimg-look-match/SKILL.md`](../../skills/libimg-look-match/SKILL.md) (non-`wasm32`). |
| Single-pass editorial geometry, perspective & crop | `libimg-ops`, `libimg`, `libimg-agent` | Existing | `GeometryTransform` (`RadialDistortion` `k1`/`k2` with monotonic fold-over guard → `Keystone` → `Homography` → `rotate_deg` → `scale`), `0 B`-heap inscribed `compute_auto_crop`, `CropSpec::{Pixels, Normalized, Aspect}`, zero-pixel `plan_geometry`, `apply_geometry_rgba_f32` / `ImgContext::apply_geometry` (`Bilinear`/`Bicubic`/`Lanczos3`, `BorderMode::{Zero, Clamp, Reflect}`), plus `libimg geometry` CLI, MCP `geometry`, and `geometry` DAG op (non-`wasm32`). |
| ICC v2/v4 soft-proofing, BPC, gamut mask & PPI-tuned sharpening | `libimg-ops`, `libimg-codec`, `libimg` | Existing | `SoftProofTransform` (Perceptual/RelCol/Saturation/AbsCol intents, ISO 18619 BPC, paper-white simulation, RGB/Gray/CMYK-LUT proof profiles, out-of-gamut mask/% & `ΔE*ab`, `convert_to_cmyk_u8`/`convert_to_cmyk_u16` + `proof_icc_profile`) + `sharpen_for_output_rgba_f32` (`Matte`/`Glossy`, PPI & viewing distance) + 8-bit & 16-bit CMYK TIFF encode (`encode_tiff_cmyk_with_budget` / `encode_tiff_with_budget`, `PhotometricInterpretation = 5`, `SamplesPerPixel = 4`, optional `TiffInkSet` tag `332`, PPI resolution, ICC embed, `Uncompressed`/`Lzw`/`Deflate`/`PackBits`). |
| Multi-format web/HDR export (`JPEG`, `WebP`, `AVIF`, `JXL`, `PNG`, `TIFF`, `EXR`, `ISO 21496-1` gain maps) | `libimg-core`, `libimg-codec`, `libimg`, `libimg-agent` | Existing | Single-decode multi-branch `srcset` DAG fan-out (`libimg.dag@v1` `sinks`/`srcset`, `libimg export`, `export_srcset_path`, `run_dag_source`, `sRGB`/`DisplayP3`/UltraHDR across `JXL`/`AVIF`/`WebP`/`JPEG`, optional 3-channel `multichannel_gain_map` / `--multichannel-gain-map` on `DagExportSink`/`DagSrcsetSpec`/`libimg export`, deterministic `libimg.manifest@v1` JSON/NDJSON manifests with paths, dims, bytes, SHA-256, color space); clean-room `ISO 21496-1` UltraHDR gain-map encode/decode & linear HDR reconstruction (`JPEG` `APP2`/MPF + `hdrgm:` XMP, `AVIF` `ftyp tmap`/`tmap`/`auxl`/`pixi` + ISO/IEC 23008-12 `grpl`/`altr` entity group, `JXL` `jhgm`), OpenEXR `DWAA`/`DWAB`, and SIMD + `ResourceBudget`-capped parallel `PassGroup` JXL VarDCT (`decode_jxl_with_{simd,bands}`, `ImgContext::decode_jxl_with`), plus typed `MetadataPolicy` (`KeepAll`, `WebSafe`, `StripAllExceptColor`), `scrub_exif{,_with_report}`, `scrub_xmp{,_preserving_gain_map}`, `scrub_gain_map`, `apply_metadata_policy`, and `encode_{format,slice}_with_policy` / `ImgContext::{encode_bytes,save,save_as}_with_policy` across JPEG, PNG, WebP, AVIF, JXL, and TIFF (non-`wasm32`). |

## 5. Non-Goals (For This Spec & `libimg`)

- Implementing Mudroom crates, UI, SQLite catalog code, or cloud SDKs in this
  repository today.
- Embedding ML models, face-recognition weights, or LLM clients inside `libimg`
  (Mudroom may plug those in externally as optional cull/tag hooks).
- Adding a custom scripting/filter DSL (use typed APIs, CLI flags, and
  `libimg.dag@v1` JSON).
- Guaranteeing pixel-identical reproduction of proprietary third-party RAW
  develop engines (see [`ADAPTERS.md`](ADAPTERS.md) for exact fidelity tiers).
