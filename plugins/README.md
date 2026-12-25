# `libimg` Runtime Codec Plugins & Tier-2 IPC Bridge

`libimg` separates codec extensibility into two layers so the core workspace stays
`#![forbid(unsafe_code)]`, permissive (`MIT OR Apache-2.0`), and compact on `wasm32`:

1. **In-process Rust plugins (`libimg::CodecPlugin`, defined in `libimg-codec`):**
   `libimg-core`'s `CodecRegistry` stays strictly metadata-only. Any safe Rust type
   implementing `CodecPlugin: Send + Sync` (`probe`, `preflight`, `decode`, `encode`) can be
   registered at runtime on an `ImgContext` via `register_codec_plugin(info, Arc::new(plugin))`
   and removed with `unregister_codec(id)`.
2. **Process-isolated Tier-2 subprocess plugins (`libimg::SubprocessCodecPlugin`, non-`wasm32`):**
   External, native, or differently licensed codecs execute in a separate OS process spawned
   per request via `std::process::Command` — never loaded in-process via `dlopen` or dynamic
   library linking. Each plugin lives in its own standalone package outside the root Cargo
   workspace so `Cargo.lock`, `fuzz/Cargo.lock`, and the 18-crate workspace remain isolated.

## Host-Side Safety & Dispatch Contract

- **Priority ordering:** `ImgContext::{probe, probe_source, decode_bytes, decode_source}`
  rank matching active plugins and built-in codecs by descending `priority`, breaking ties
  lexicographically by `id` (matching `CodecRegistry::probe_bytes`). Plugins cannot register
  with `CodecOrigin::Builtin`; to replace a built-in ID (such as `"png"`), call
  `ctx.unregister_codec("png")` first.
- **Explicit ID dispatch:** `ImgContext::decode_bytes_as_id` and
  `ImgContext::encode_bytes_as_id` resolve registered plugin IDs first, then built-in
  `CodecFormat` IDs and aliases (honoring `unregister_codec`, `can_decode`, and `can_encode`).
- **Preflight first & streaming parity:** Host `B1–B10` container preflight runs before any
  plugin is called. On non-slice `ByteSource` inputs larger than 64 KiB, built-in streaming
  decoders are skipped whenever a higher-priority plugin matches the header window (or
  declares a magic window extending past it), and a winning plugin's `preflight` runs on the
  leading `<= 64 KiB` prefix before buffering the rest of the source.
- **Mandatory SPDX license metadata:** `PluginManifest::license` is required and validated
  syntactically by `libimg::plugin::validate_spdx_expression` (uppercase `AND` / `OR` / `WITH`,
  balanced parentheses up to depth 32, optional trailing `+` on license IDs, and
  `DocumentRef-*:LicenseRef-*`). Empty strings, `NONE`, and `NOASSERTION` are rejected.
- **Budget-clamped IPC limits (`PluginLimits`):** Every invocation clamps `PluginLimits`
  downward against the active `ResourceBudget` via `PluginLimits::clamped_to_budget`:
  - `max_request_bytes` / `max_response_bytes` (`1..=u32::MAX`, clamped to
    `min(max_live_bytes, max_total_bytes)`). Both cover the full `LIPC` v1 frame payload,
    including the fixed 52-byte budget envelope and 36-byte image header (or 44-byte preflight
    report).
  - `max_metadata_bytes` (clamped to
    `min(budget.max_metadata_bytes, max_live_bytes, max_total_bytes, u32::MAX)`; frame caps
    still bound actual decode/encode payloads).
  - `max_stderr_bytes` (default `16 KiB`, hard cap `1 MiB`, preserved by `clamped_to_budget`;
    excess `stderr` is drained and discarded so noisy plugins cannot deadlock OS pipe buffers
    or exhaust host memory).
  - `timeout` (clamped to `budget.max_wall_ms`; strictly `> 0`).
- **Incremental reads & kill-on-drop:** The host checks `payload_len` and (for `decode`)
  validates the 36-byte image header, `ImageSpec`, metadata total, live-byte total, and
  `max_decompressed_ratio` *before* reading or allocating ICC, EXIF, or pixel bytes. Payloads
  are read incrementally starting at `<= 64 KiB` so a lying `payload_len` followed by EOF
  never eagerly allocates the claimed size. On timeout, malformed frame, error, or panic, an
  RAII guard calls `kill()` and `wait()` on the child process to prevent orphans and zombies.
- **Host-side output validation:** Every `PreflightReport` is checked with
  `validate_plugin_preflight` and every `DecodedImage` with `validate_plugin_image` (plus
  `ResourceBudget::check_decompressed_ratio` on decode and `check_alloc_bytes` on encode).
- **Operational notes:**
  - `CodecPlugin::probe` on `SubprocessCodecPlugin` matches `PluginManifest::probe` in-process
    without spawning a subprocess; call `SubprocessCodecPlugin::probe_ipc` to invoke `OP_PROBE`
    over IPC explicitly.
  - Never place secrets in `PluginManifest::args`. `SubprocessCodecPlugin` also inherits the
    host process environment, so scrub sensitive environment variables in the caller or
    sandbox wrapper (for example `env -i`).
  - Plugins must not leak inherited `stdin`/`stdout`/`stderr` file descriptors to background
    descendant processes; in production, wrap untrusted Tier-2 executables in an OS sandbox
    (for example `seccomp`, `bubblewrap`, or `rlimit`).

## `LIPC` v1 Wire Protocol

All multi-byte integers and pixel samples are **little-endian**. Each subprocess handles
exactly one request frame on `stdin`, writes exactly one response frame on `stdout` (no
trailing bytes), closes `stdout`, and exits with status `0`.

### Frame Header (12 bytes)

| Offset | Type | Description |
|---|---|---|
| `0..4` | `[u8; 4]` | Magic `b"LIPC"` |
| `4..6` | `u16` | Protocol version (`1`) |
| `6` | `u8` | Request opcode or response status (below) |
| `7` | `u8` | Flags (must be `0` in v1) |
| `8..12` | `u32` | `payload_len` in bytes |

- **Request opcodes:** `1 = Probe`, `2 = Preflight`, `3 = Decode`, `4 = Encode`.
- **Response statuses:** `0 = Ok`, `1 = ErrMalformed`, `2 = ErrUnsupported`,
  `3 = ErrBudgetExceeded`, `4 = ErrIo`. Error payloads are UTF-8 diagnostics (`<= 4096` bytes).

### Budget Envelope (52 bytes)

Prefixed to `Preflight`, `Decode`, and `Encode` request payloads:

| Offset | Type | Field |
|---|---|---|
| `0..4` | `u32` | `max_width` |
| `4..8` | `u32` | `max_height` |
| `8..16` | `u64` | `max_pixels` |
| `16..24` | `u64` | `max_response_bytes` (clamped `max_live_bytes`) |
| `24..32` | `u64` | `max_metadata_bytes` |
| `32..36` | `u32` | `max_frames` |
| `36..40` | `u32` | `max_scans` |
| `40..44` | `u32` | `max_decompressed_ratio` |
| `44..52` | `u64` | `max_wall_ms` |

### Image Header (36 bytes)

Used in `Encode` requests and `Decode` `Ok` responses, followed immediately by
`icc[icc_len]`, `exif[exif_len]`, and `pixels[pixel_len]` (little-endian samples):

| Offset | Type | Field |
|---|---|---|
| `0..4` | `u32` | `width` (`>= 1`) |
| `4..8` | `u32` | `height` (`>= 1`) |
| `8` | `u8` | `layout`: `0=Gray, 1=GrayAlpha, 2=Rgb, 3=Rgba, 4=Bgr, 5=Bgra, 6=Cmyk, 7=YCbCr` |
| `9` | `u8` | `sample_type`: `0=U8, 1=U16, 2=F16, 3=F32` |
| `10` | `u8` | `bit_depth` (`1..=sample_type` width) |
| `11` | `u8` | `is_planar` (`0` or `1`) |
| `12` | `u8` | `primaries`: `0=Unspecified, 1=Srgb, 2=DisplayP3, 3=Rec2020, 4=AdobeRgb, 5=ProPhotoRgb, 6=Xyz, 7=Custom` |
| `13` | `u8` | `primaries_custom` (raw code when `primaries == 7`, else `0`) |
| `14` | `u8` | `transfer`: `0=Unspecified, 1=Srgb, 2=Linear, 3=Pq, 4=Hlg, 5=Gamma22, 6=Gamma24, 7=Custom` |
| `15` | `u8` | `transfer_custom` (raw code when `transfer == 7`, else `0`) |
| `16` | `u8` | `alpha`: `0=Straight, 1=Premultiplied, 2=Opaque` |
| `17` | `u8` | `orientation`: `0=None`, `1..=8` EXIF orientation |
| `18` | `u8` | `has_gain_map` (`0` or `1`; attached `GainMap` blobs are not transported in v1) |
| `19` | `u8` | `reserved` (must be `0`) |
| `20..24` | `u32` | `frame_count` (`>= 1`) |
| `24..28` | `u32` | `icc_len` |
| `28..32` | `u32` | `exif_len` |
| `32..36` | `u32` | `pixel_len` |

### Payloads by Opcode

- **`Probe` (`1`):** request `head[..]`; `Ok` response is 1 byte (`0` or `1`).
- **`Preflight` (`2`):** request `budget[52] || src[..]`; `Ok` response is 44 bytes:
  `has_dims: u8` (`0`), `orientation: u8` (`1`), `has_gain_map: u8` (`2`),
  `container: u8` (`3`, `0=Unknown, 1=Png, 2=Jpeg, 3=Tiff, 4=Gif, 5=Webp, 6=Isobmff, 7=OpenExr, 8=Jxl, 9=Pnm, 10=Qoi, 11=Bmp, 12=Tga, 13=Hdr, 14=Ico, 15=Farbfeld, 16=Dds, 17=Psd, 18=Raw`),
  `width: u32` (`4..8`), `height: u32` (`8..12`), `frames: u32` (`12..16`),
  `progressive_scans: u32` (`16..20`), `estimated_live_bytes: u64` (`20..28`),
  `metadata_bytes: u64` (`28..36`), `chunks_or_boxes_inspected: u64` (`36..44`).
  When `has_dims == 0`, both `width` and `height` must be `0`.
- **`Decode` (`3`):** request `budget[52] || src[..]`; `Ok` response is
  `image_header[36] || icc || exif || pixels`.
- **`Encode` (`4`):** request `budget[52] || image_header[36] || icc || exif || pixels`;
  `Ok` response is raw encoded container bytes.

## Reference Plugin: `plugins/libimg-plugin-example`

`libimg-plugin-example` is a clean-room, `MIT OR Apache-2.0`, zero-dependency,
`#![forbid(unsafe_code)]` reference plugin implementing the `LMGX` v1 container
(magic `b"LMGX\x01\x00"`, `Gray`/`GrayAlpha`/`Rgb`/`Rgba`, `U8`/`U16`, color tags, EXIF
orientation, and ICC/EXIF metadata round-trip).

Build it in its own target directory (leaving the root workspace lockfiles untouched):

```bash
cargo build --offline --locked \
  --manifest-path plugins/libimg-plugin-example/Cargo.toml \
  --target-dir /tmp/libimg-plugin-example-target
```

Register and invoke it through `ImgContext`:

```rust,no_run
use std::path::PathBuf;
use std::sync::Arc;
use libimg::{
    DecodeCapabilities, FormatProbe, ImgContext, PluginLimits, PluginManifest, ResourceBudget,
    SubprocessCodecPlugin,
};

# fn main() -> libimg::ImgResult<()> {
let budget = ResourceBudget::strict();
let mut ctx = ImgContext::new(budget.clone())?;
let manifest = PluginManifest {
    id: "lmgx".to_owned(),
    display_name: "LMGX Example Plugin".to_owned(),
    version: "0.1.0".to_owned(),
    license: "MIT OR Apache-2.0".to_owned(),
    executable: PathBuf::from("/tmp/libimg-plugin-example-target/debug/libimg-plugin-example"),
    args: Vec::new(),
    probe: FormatProbe::new(
        "lmgx",
        "image/x-libimg-example",
        vec!["lmgx".to_owned()],
        0,
        b"LMGX\x01\x00".to_vec(),
        None,
    )?,
    capabilities: DecodeCapabilities::default(),
    can_decode: true,
    can_encode: true,
    priority: 40,
};
let plugin = SubprocessCodecPlugin::new(manifest, PluginLimits::from_budget(&budget)?)?;
ctx.register_codec_plugin(plugin.codec_info(), Arc::new(plugin))?;
# Ok(())
# }
```

End-to-end and adversarial IPC tests live in `crates/libimg/tests/m6_plugins.rs`.
