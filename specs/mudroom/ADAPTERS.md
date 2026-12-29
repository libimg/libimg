# Mudroom — Bidirectional Catalog & Sidecar Adapters

- **Status:** Design specification only (**not implemented yet**).
- **Companion document:** [`SPEC.md`](SPEC.md).
- **Clean-room note:** All adapters must be implemented strictly from public
  specifications (Adobe XMP Parts 1–3, IPTC Photo Metadata, MWG Guidelines,
  Apple PhotoKit public APIs), documented schemas, and black-box inspection of
  user-owned / synthetic sample catalogs and sidecars — never by copying or
  reading third-party imaging/codec source code.

## 1. Common `CatalogAdapter` Contract

Every external application integrates through one bidirectional trait in
Mudroom (outside `libimg`), translating between the external store and
Mudroom's canonical `.xmp` + collection-manifest model:

```text
External Catalog / Sidecars
   │  import(opts) -> ImportStream<CanonicalRecord, Diagnostic>
   ▼
Mudroom Canonical Model (.xmp sidecars + blake3 IDs + collections manifest)
   │  export(plan, opts) -> ExportReport { written, skipped, conflicts, warnings }
   ▼
External Catalog / Sidecars (atomic write; dry-run supported)
```

### 1.1 Universal Safety Invariants

1. **Never mutate a live external database:** Open foreign SQLite catalogs
   strictly read-only (`SQLITE_OPEN_READONLY` / snapshot copy) during import.
   Detect active lock files (e.g., `.lrcat-lock`, `.lrcat.lock`,
   `library.db.lock`) and refuse direct DB writes while the host app is open.
2. **Prefer sidecar/API export over raw DB mutation:** Default export writes
   standard `.xmp` sidecars (or invokes the official OS API such as PhotoKit).
   Direct foreign-SQLite writes are opt-in, always target a **backup-verified
   copy** (or newly generated catalog), and require an explicit `--dry-run`
   preview first.
3. **Lossless foreign-namespace passthrough:** When reading and rewriting an
   `.xmp` sidecar, preserve every unmapped XML namespace, prefix, attribute,
   and RDF subtree byte-for-byte (or canonically equivalent XML) so editing a
   rating or keyword in Mudroom **never** wipes Adobe `crs:`, `darktable:`,
   `digiKam:`, or `photomechanic:` adjustments.
4. **Never mutate original camera RAW files:** All metadata flows through
   sidecars, manifests, or the target catalog (embedded-metadata writeback for
   JPEG/TIFF/DNG is strictly opt-in).
5. **Idempotent & content-addressed:** Re-importing or re-exporting unchanged
   state is a no-op. Assets match by `blake3` digest first, falling back to
   `(normalized_rel_path, byte_len, capture_time)` when a foreign catalog does
   not store file hashes, then recording `blake3` once read.
6. **Explicit fidelity reporting:** Every mapped field carries one of three
   fidelity tiers, emitted in `ImportReport` / `ExportReport`:
   - **Lossless (`L`):** Exact semantic round-trip (e.g., 0–5 star rating,
     IPTC caption, flat/hierarchical keywords, GPS, timestamps).
   - **Approximate (`A`):** Best-effort parametric mapping (e.g., exposure EV,
     WB temp/tint, crop, tone sliders); original foreign parameters remain
     preserved untouched alongside the mapped `mudroom:` recipe, and callers
     may optionally export a **baked 16-bit TIFF/DNG** when exact visual parity
     is required.
   - **Passthrough / Unmapped (`P`):** Preserved verbatim in foreign XMP (or
     recorded as a diagnostic warning when stored only in a proprietary DB),
     never silently dropped or faked.

### 1.2 Canonical Metadata Mapping (XMP / MWG Baseline)

| Concept | Canonical XMP Field | Notes |
| :--- | :--- | :--- |
| Rating (`0..=5`, `-1` reject) | `xmp:Rating` | `-1` mapped consistently with pick/reject flag per adapter. |
| Color label | `xmp:Label` | Normalized via configurable label-set table (e.g., `Red`, `Yellow`, `Green`, `Blue`, `Purple`) + `photoshop:Urgency` where used. |
| Pick / Reject flag | `mudroom:Flag` (`pick` / `reject` / `none`) | Bridged to each app's native flag/tag/rating convention (see §2). |
| Title / Caption / Creator | `dc:title`, `dc:description`, `dc:creator` | MWG-compliant `rdf:Alt` / `rdf:Seq`. |
| Copyright / Usage | `dc:rights`, `xmpRights:Marked`, `photoshop:Credit` | Preserved across all 6 adapters. |
| Flat & hierarchical keywords | `dc:subject`, `lr:hierarchicalSubject` | Pipe-delimited (`A\|B\|C`) hierarchy; synced symmetrically. |
| IPTC location & contact | `Iptc4xmpCore:*`, `Iptc4xmpExt:*`, `photoshop:City/State/Country` | Standard IPTC Photo Metadata. |
| Capture time & GPS | `exif:DateTimeOriginal`, `xmp:CreateDate`, `exif:GPS*` | Preserve timezone offset and sub-second precision when present. |
| Orientation | `tiff:Orientation` | `1..=8`; reconciled with crop rotation. |
| Asset identity & recipe | `mudroom:Blake3`, `mudroom:LookProfileId`, `mudroom:EditDelta` | Ignored harmlessly by external apps as an unknown XMP namespace. |

## 2. Six-Application Adapter Matrix

### Summary

| Application | Primary Artifacts | Import | Export | Ratings / Labels / Keywords | Flags / Picks | Albums / Collections | Core Edits (EV, WB, Crop, Curves) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adobe Lightroom Classic** | `.lrcat` (SQLite) + `<stem>.xmp` (`crs:`) | DB + XMP | XMP *(+ opt-in `.lrcat` copy)* | `L` | `L` *(DB)* / `A` *(XMP)* | `L` *(DB)* | `A` *(+ `P` for full `crs:`)* |
| **Photo Mechanic** | `<stem>.xmp` (+ optional PM Plus catalog) | XMP | XMP | `L` | `L` *(tagged)* | `P` *(PM Plus optional)* | `A` *(crop only)* |
| **Capture One** | `.cocatalogdb` / `.cosessiondb` (SQLite), `.cos`, `.eip`, `.xmp` | DB + `.cos` + XMP | XMP *(+ opt-in `.cos` / baked TIFF)* | `L` | `A` *(via color/tag/rating)* | `L` *(DB)* | `A` *(+ `P` for `.cos` layers)* |
| **darktable** | `library.db` + `data.db` (SQLite), `<file>.<ext>.xmp` | DB + XMP | XMP *(+ opt-in DB copy)* | `L` | `L` *(reject = `-1`)* | `L` *(tags/film rolls)* | `A` *(+ `P` for `darktable:history`)* |
| **digiKam** | `digikam4.db` (SQLite) + `<file>.<ext>.xmp` | DB + XMP | XMP *(+ opt-in DB copy)* | `L` | `L` *(PickLabel 0–3)* | `L` *(albums/tags)* | `P` *(versioned/baked)* |
| **Apple Photos** | PhotoKit (macOS/iOS) / `.photoslibrary` export + XMP | PhotoKit / export | PhotoKit / XMP + rendered | `A` *(favorite/keywords)* | `A` *(favorite/hidden)* | `L` *(albums/folders)* | `P` *(+ baked/original pair)* |

### 2.1 Adobe Lightroom Classic

- **Artifacts:** `.lrcat` SQLite catalog (read-only snapshot; check
  `.lrcat-lock` / `.lrcat.lock`) and `<stem>.xmp` sidecars (`crs:` Camera Raw
  Settings namespace; embedded XMP for DNG/JPEG/TIFF).
- **Metadata & organization:**
  - Folder trees, static collections, collection sets, stacks, and virtual
    copies imported from `.lrcat`. Smart collections are imported as saved
    query definitions where predicates match, otherwise flagged `P`.
  - Stars (`xmp:Rating`), color labels (`xmp:Label` using the catalog's active
    color-label set), flat/hierarchical keywords (`dc:subject`,
    `lr:hierarchicalSubject`), and IPTC fields map losslessly (`L`).
  - Pick/reject flags live in `.lrcat` (`pick = -1 | 0 | 1`) and are not
    standard in Adobe's `.xmp` sidecar; export records `xmp:Rating = -1` only
    when configured, preserves `mudroom:Flag`, and writes native pick flags
    when exporting to an opt-in `.lrcat` copy.
  - Virtual copies map to Mudroom virtual-copy records (one `blake3` original,
    multiple named recipes); XMP-only export writes the master sidecar plus
    optional named snapshot entries (`crs:HasSettings` / `mudroom:Variant`).
- **Parametric edits (`A` + `P`):**
  - Map core `crs:` fields ↔ Mudroom `SmartRAW` params: `Exposure2012`,
    `Temperature`, `Tint`, `Highlights2012`, `Shadows2012`, `Whites2012`,
    `Blacks2012`, `Contrast2012`, `Saturation`, `Vibrance`, `CropTop` /
    `CropLeft` / `CropBottom` / `CropRight` / `CropAngle`, `HasCrop`, and
    `ToneCurvePV2012*`.
  - Note: `crs:` uses Adobe's Process Version curve, so mapped sliders are
    explicitly **approximate (`A`)**; AI masks, healing brushes, lens blur,
    local adjustments, and proprietary camera profiles stay untouched as
    passthrough (`P`) in `crs:`.

### 2.2 Photo Mechanic (and Photo Mechanic Plus)

- **Artifacts:** `<stem>.xmp` sidecars (primary; standard IPTC/XMP workflow)
  and optional embedded IPTC-IIM/XMP on JPEG/TIFF/DNG.
- **Metadata & organization:**
  - **100% native `.xmp` cull parity (`L`):** Star ratings (`xmp:Rating`),
    color classes (`photoshop:Urgency` `0..=8` ↔ `xmp:Label` via user-selectable
    Photo Mechanic / Lightroom color-class preset), tagged/pick state
    (`photomechanic:Tagged` + `photomechanic:ColorClass`), captions,
    structured/hierarchical keywords, and full IPTC stationery fields flow
    both ways instantaneously with zero DB import step.
  - Photo Mechanic crop (`photomechanic:Crop*` / `crs:Crop*`) maps as `A`.
  - Photo Mechanic Plus catalog collections (when present) are optional
    read-only/manifest metadata; unmapped `photomechanic:*` fields (e.g.,
    `PMVersion`, `Prefs`) remain verbatim (`P`).
- **Workflow synergy:** Because both tools treat `<stem>.xmp` as canonical,
  Mudroom's `sidecar_blake3` watcher picks up Photo Mechanic cull passes in
  real time without a manual import/export wizard.

### 2.3 Capture One

- **Artifacts:** `.cocatalogdb` (catalog) and `.cosessiondb` (session) SQLite
  databases, `CaptureOne/Settings*/<file>.cos` XML adjustment sidecars, `.eip`
  (ZIP-packaged RAW + `.cos` + ICC/LCC), and `<stem>.xmp` sidecars.
- **Metadata & organization:**
  - Import projects, groups, albums, session folders (Capture/Selects/Output/
    Trash), variants (mapped to virtual copies), stars, color tags (7-color
    Capture One palette mapped via explicit table), and hierarchical keywords.
  - Capture One has no dedicated Lightroom-style pick/reject boolean; map
    `Selects` / green-or-configured color tag or `mudroom:Flag` explicitly
    (`A`, configurable, never ambiguous).
  - For `.eip` archives, inspect strictly as bounded ZIP containers (rejecting
    path traversal and zip bombs) and compute `blake3` over the inner original
    RAW bytes so packed and unpacked copies share one identity.
- **Parametric edits (`A` + `P`):**
  - Import core exposure, Kelvin/tint WB, contrast, brightness, saturation,
    highlight/shadow recovery, and crop/rotation from `.cos` into approximate
    `SmartRAW` params (`A`).
  - Export writes `<stem>.xmp` by default (compatible with Capture One's
    "Load Metadata" / "Full Sync" XMP setting) and keeps `.cos` files (layers,
    masks, styles, LCC, film curves) completely untouched (`P`), with optional
    baked 16-bit TIFF export for exact visual transfer.

### 2.4 darktable

- **Artifacts:** `library.db` and `data.db` (SQLite; check `.lock` files) and
  **full-filename** sidecars `<file>.<ext>.xmp` (e.g., `IMG_0001.CR3.xmp`,
  plus `<file>_01.<ext>.xmp` for duplicate/virtual-copy versions).
- **Sidecar naming bridge:** Mudroom explicitly maps between `<stem>.xmp`
  (Lightroom/Photo Mechanic/Capture One convention) and `<file>.<ext>.xmp`
  (darktable/digiKam convention), handling `RAW + JPEG` same-stem pairs
  without collision!
- **Metadata & organization:**
  - Stars (`xmp:Rating` `0..=5`), reject (`xmp:Rating = -1`, `L`), multi-color
    labels (`darktable:colorlabels` `rdf:Seq` of `0..=4` — note darktable
    allows *multiple* simultaneous color labels, so preserve the full sequence
    in `darktable:colorlabels` while mapping the primary label to `xmp:Label`),
    hierarchical tags (`lr:hierarchicalSubject` + `dc:subject`, stripping or
    namespacing internal `darktable|*` tags), film rolls, and duplicate
    versions (`_NN` sidecars ↔ virtual copies).
- **Parametric edits (`A` + `P`):**
  - `darktable:history` stores versioned, module-specific binary-encoded
    (hex/base64) `iop` parameters. Preserve `darktable:history`,
    `darktable:history_end`, `darktable:masks_history`, and
    `darktable:iop_order*` **verbatim (`P`)** on round-trip.
  - Map only publicly documented/stable core fields (e.g., `exposure` EV,
    crop bounds, basic WB when readable from black-box-verified XMP schema) as
    `A`; never emit guessed binary `iop` blobs back into `darktable:history`.

### 2.5 digiKam

- **Artifacts:** `digikam4.db` (SQLite; optional separate `thumbnails-*.db` and
  `recognition.db` are ignored/not required) and `<file>.<ext>.xmp` (or
  `<stem>.xmp` per digiKam's configurable sidecar mode).
- **Metadata & organization:**
  - Physical album roots/albums, hierarchical tag trees (`digiKam:TagsList`
    slash-delimited `A/B/C` ↔ `lr:hierarchicalSubject` pipe-delimited `A|B|C`,
    `L`), captions/titles (multi-language `rdf:Alt`), ratings (`xmp:Rating`),
    color labels (`digiKam:ColorLabel` `0..=9` mapped via explicit table), and
    pick labels (`digiKam:PickLabel`: `0 = none`, `1 = rejected`,
    `2 = pending`, `3 = accepted` ↔ `mudroom:Flag`, preserving `pending`
    losslessly in `digiKam:PickLabel` and `mudroom:Flag`).
  - Optional MWG face/region rectangles (`mwg-rs:Regions`) pass through
    losslessly (`P` / `L` when preserved in XMP).
- **Edits (`P`):** digiKam primarily stores non-destructive history as
  versioned derived files (`digiKam:ImageHistory` XML) rather than a shared
  parametric RAW recipe; preserve `digiKam:ImageHistory` verbatim (`P`) and
  link derived outputs to their original `blake3` parent when present.

### 2.6 Apple Photos

- **Artifacts:**
  - **macOS / iOS (preferred):** Official **PhotoKit** (`PHPhotoLibrary` /
    `PHAsset` / `PHAssetResource`) API via a thin platform helper.
  - **Cross-platform / offline:** User-exported "Unmodified Originals + XMP"
    bundles (and read-only inspection of exported `.photoslibrary` packages;
    **never** write directly into a `.photoslibrary` internal SQLite database,
    as its schema is private and managed by `photolibraryd` / iCloud Photos).
- **Metadata & organization:**
  - Albums and folder hierarchies (`L` via PhotoKit; manifest on offline
    export), titles, captions/descriptions, flat keywords (`dc:subject`),
    creation date, timezone, and GPS (`L`).
  - Apple Photos has **no** native 1–5 star rating or color label: map
    `isFavorite` ↔ `pick` (or configurable `rating >= 4` on export) and
    `isHidden` ↔ configurable `reject`/hidden attribute (`A`), and optionally
    mirror stars/labels as round-trippable keywords (e.g., `mudroom:rating=5`,
    opt-in) while keeping exact values in `.xmp` sidecars.
  - Live Photos (still + paired `.mov`), bursts, and `RAW + JPEG` pairs remain
    linked as companion resources; original and adjusted/rendered resources are
    kept distinct.
- **Edits (`P`):** Apple Photos adjustment envelopes (`AAE` / `PHAdjustmentData`)
  are opaque/proprietary. Import both the unmodified original (for `blake3`
  identity and `libimg` editing) and, optionally, the rendered preview/output;
  preserve `.aae` files untouched (`P`). Export sends unmodified originals +
  optional rendered 16-bit TIFF/JPEG/HEIF/PNG (via PhotoKit or folder + XMP).

## 3. Sidecar Naming, Color-Label & Conflict Edge Cases

1. **`<stem>.xmp` vs. `<file>.<ext>.xmp`:** Default to `<stem>.xmp` for single
   RAWs and `<file>.<ext>.xmp` when exporting to darktable/digiKam or when a
   `RAW + JPEG` pair shares a stem with divergent metadata. On import, check
   both; if both exist and differ, report a conflict rather than silently
   picking one.
2. **Color-label vocabularies:** Lightroom, Photo Mechanic, Capture One,
   darktable, and digiKam use different numeric codes and localized strings.
   Every adapter ships a versioned, user-overridable TOML mapping table and
   preserves the source app's raw tag on passthrough.
3. **Hierarchical keyword delimiters:** Normalize `|` (`lr:hierarchicalSubject`)
   and `/` (`digiKam:TagsList`) cleanly; escape or warn when a literal keyword
   contains the target delimiter.
4. **Duplicate / moved originals:** Reconcile by `blake3` so importing the same
   shoot from both Photo Mechanic sidecars and a Lightroom `.lrcat` merges into
   one asset record instead of creating duplicates.
5. **XMP parser safety:** Enforce `ResourceBudget::max_metadata_bytes`, reject
   DTDs/external entities (XXE) and deeply nested RDF bombs, and preserve
   UTF-8 encoding and XML comments/processing instructions (`<?xpacket ...?>`).
