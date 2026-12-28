// SPDX-License-Identifier: MIT OR Apache-2.0
#![forbid(unsafe_code)]

//! Clean-room, zero-dependency `LIPC` v1 Tier-2 JPEG XL plugin for `libimg`.
//!
//! - `Probe` (`1`) and `Preflight` (`2`) run purely in Rust with zero external tools, supporting
//!   both bare `0xFF 0x0A` codestreams and ISOBMFF `JXL ` containers (`jxlc` and `jxlp`).
//! - `Decode` (`3`) and `Encode` (`4`) invoke external `djxl` / `cjxl` binaries in a private,
//!   RAII-cleaned temporary directory using lossless binary Netpbm (`P7` PAM, `P6` PPM, `P5` PGM)
//!   pixel exchange under `WireBudget` (`max_wall_ms`, `max_decompressed_ratio`, and
//!   `max_response_bytes`). Missing `djxl` / `cjxl` binaries return `STATUS_ERR_UNSUPPORTED`.
//!
//! CLI flags (never pass secrets in `argv`):
//! - `--djxl <path>` / `--djxl=<path>` (overrides `LIBIMG_JXL_DJXL`, default `djxl` on `PATH`)
//! - `--cjxl <path>` / `--cjxl=<path>` (overrides `LIBIMG_JXL_CJXL`, default `cjxl` on `PATH`)
//! - `--container` (passes `--container=1` to `cjxl` to emit an ISOBMFF `JXL ` container)

mod bridge;
mod jxl;
mod pnm;

use std::env;
use std::ffi::{OsStr, OsString};
use std::io::{self, ErrorKind, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use crate::bridge::{Deadlines, EncodeMetadata, ToolConfig, decode_with_djxl, encode_with_cjxl};
use crate::jxl::{CONTAINER_KIND_JXL, JXL_CONTAINER_MAGIC, ScanMode, inspect_jxl, is_jxl_magic};
use crate::pnm::{PnmWriteSpec, RasterLayout, RasterSample};

const IPC_MAGIC: [u8; 4] = *b"LIPC";
const IPC_VERSION: u16 = 1;
const IPC_HEADER_LEN: usize = 12;
const BUDGET_WIRE_LEN: usize = 52;
pub(crate) const IMAGE_HEADER_LEN: usize = 36;
const PREFLIGHT_WIRE_LEN: usize = 44;
const MAX_REQUEST_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 4096;
pub(crate) const READ_CHUNK: usize = 64 * 1024;
pub(crate) const MAX_GROW_STEP: usize = 4 * 1024 * 1024;

const OP_PROBE: u8 = 1;
const OP_PREFLIGHT: u8 = 2;
const OP_DECODE: u8 = 3;
const OP_ENCODE: u8 = 4;

const STATUS_OK: u8 = 0;
const STATUS_ERR_MALFORMED: u8 = 1;
const STATUS_ERR_UNSUPPORTED: u8 = 2;
const STATUS_ERR_BUDGET_EXCEEDED: u8 = 3;
const STATUS_ERR_IO: u8 = 4;

const PRIMARIES_SRGB: u8 = 1;
const TRANSFER_SRGB: u8 = 1;

#[derive(Debug)]
pub(crate) struct PluginError {
    status: u8,
    message: String,
}

impl PluginError {
    pub(crate) fn malformed(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_MALFORMED,
            message: msg.into(),
        }
    }

    pub(crate) fn unsupported(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_UNSUPPORTED,
            message: msg.into(),
        }
    }

    pub(crate) fn budget(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_BUDGET_EXCEEDED,
            message: msg.into(),
        }
    }

    pub(crate) fn io(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_IO,
            message: msg.into(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct WireBudget {
    pub(crate) max_width: u32,
    pub(crate) max_height: u32,
    pub(crate) max_pixels: u64,
    pub(crate) max_response_bytes: u64,
    pub(crate) max_metadata_bytes: u64,
    pub(crate) max_frames: u32,
    pub(crate) max_scans: u32,
    pub(crate) max_decompressed_ratio: u32,
    pub(crate) max_wall_ms: u64,
}

impl WireBudget {
    fn parse(buf: &[u8; BUDGET_WIRE_LEN]) -> Result<Self, PluginError> {
        let budget = Self {
            max_width: read_u32(buf, 0),
            max_height: read_u32(buf, 4),
            max_pixels: read_u64(buf, 8),
            max_response_bytes: read_u64(buf, 16),
            max_metadata_bytes: read_u64(buf, 24),
            max_frames: read_u32(buf, 32),
            max_scans: read_u32(buf, 36),
            max_decompressed_ratio: read_u32(buf, 40),
            max_wall_ms: read_u64(buf, 44),
        };
        if budget.max_width == 0
            || budget.max_height == 0
            || budget.max_pixels == 0
            || budget.max_response_bytes == 0
            || budget.max_metadata_bytes == 0
            || budget.max_frames == 0
            || budget.max_scans == 0
            || budget.max_decompressed_ratio == 0
            || budget.max_wall_ms == 0
        {
            return Err(PluginError::budget(
                "all LIPC WireBudget fields must be strictly positive",
            ));
        }
        Ok(budget)
    }

    pub(crate) fn check_dimensions(&self, width: u32, height: u32) -> Result<u64, PluginError> {
        if width == 0 || height == 0 {
            return Err(PluginError::malformed("image dimensions must be non-zero"));
        }
        if width > self.max_width || height > self.max_height {
            return Err(PluginError::budget(format!(
                "JXL dimensions {width}x{height} exceed {}x{}",
                self.max_width, self.max_height
            )));
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| PluginError::budget("JXL pixel count overflow"))?;
        if pixels > self.max_pixels {
            return Err(PluginError::budget(format!(
                "JXL pixel count {pixels} exceeds {}",
                self.max_pixels
            )));
        }
        Ok(pixels)
    }

    pub(crate) fn check_decompressed_ratio(
        &self,
        compressed_bytes: u64,
        decompressed_bytes: u64,
    ) -> Result<(), PluginError> {
        if decompressed_bytes == 0 {
            return Ok(());
        }
        if compressed_bytes == 0 {
            return Err(PluginError::budget(
                "decompression ratio exceeded for empty compressed input",
            ));
        }
        let max_allowed = u128::from(compressed_bytes) * u128::from(self.max_decompressed_ratio);
        if u128::from(decompressed_bytes) > max_allowed {
            let observed = decompressed_bytes.div_ceil(compressed_bytes);
            return Err(PluginError::budget(format!(
                "JXL decompression ratio {observed} exceeds max_decompressed_ratio {}",
                self.max_decompressed_ratio
            )));
        }
        Ok(())
    }
}

pub(crate) fn check_deadline(deadline: Instant, max_wall_ms: u64) -> Result<(), PluginError> {
    if Instant::now() >= deadline {
        return Err(PluginError::budget(format!(
            "JXL plugin exceeded wall-clock budget ({max_wall_ms} ms)"
        )));
    }
    Ok(())
}

enum Response {
    Probe(u8),
    Preflight([u8; PREFLIGHT_WIRE_LEN]),
    Decode {
        header: [u8; IMAGE_HEADER_LEN],
        icc: Vec<u8>,
        exif: Vec<u8>,
        pixels: Vec<u8>,
    },
    Encode(Vec<u8>),
}

fn main() -> ExitCode {
    let started = Instant::now();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();

    let mut error_cap = MAX_ERROR_BYTES;
    let outcome = parse_config(env::args_os().skip(1))
        .and_then(|config| process_request(&config, &mut reader, started, &mut error_cap));

    let write_res = match outcome {
        Ok(Response::Probe(flag)) => write_frame(&mut writer, STATUS_OK, &[&[flag]]),
        Ok(Response::Preflight(buf)) => write_frame(&mut writer, STATUS_OK, &[&buf]),
        Ok(Response::Decode {
            header,
            icc,
            exif,
            pixels,
        }) => write_frame(&mut writer, STATUS_OK, &[&header, &icc, &exif, &pixels]),
        Ok(Response::Encode(bytes)) => write_frame(&mut writer, STATUS_OK, &[&bytes]),
        Err(err) => {
            let msg = truncate_utf8(&err.message, error_cap);
            write_frame(&mut writer, err.status, &[msg.as_bytes()])
        }
    };

    if write_res.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn parse_config<I>(args: I) -> Result<ToolConfig, PluginError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut djxl_arg: Option<PathBuf> = None;
    let mut cjxl_arg: Option<PathBuf> = None;
    let mut container = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == OsStr::new("--djxl") {
            let val = iter
                .next()
                .ok_or_else(|| PluginError::malformed("missing path argument after --djxl"))?;
            djxl_arg = Some(non_empty_tool_path(val, "--djxl")?);
        } else if arg == OsStr::new("--cjxl") {
            let val = iter
                .next()
                .ok_or_else(|| PluginError::malformed("missing path argument after --cjxl"))?;
            cjxl_arg = Some(non_empty_tool_path(val, "--cjxl")?);
        } else if let Some(val) = strip_os_prefix(&arg, "--djxl=") {
            djxl_arg = Some(non_empty_tool_path(val, "--djxl")?);
        } else if let Some(val) = strip_os_prefix(&arg, "--cjxl=") {
            cjxl_arg = Some(non_empty_tool_path(val, "--cjxl")?);
        } else if arg == OsStr::new("--container") {
            container = true;
        } else {
            return Err(PluginError::malformed(format!(
                "unknown libimg-plugin-jxl argument `{}`",
                arg.to_string_lossy()
            )));
        }
    }

    let djxl = djxl_arg
        .or_else(|| non_empty_env_path("LIBIMG_JXL_DJXL"))
        .unwrap_or_else(|| PathBuf::from("djxl"));
    let cjxl = cjxl_arg
        .or_else(|| non_empty_env_path("LIBIMG_JXL_CJXL"))
        .unwrap_or_else(|| PathBuf::from("cjxl"));

    Ok(ToolConfig {
        djxl,
        cjxl,
        container,
    })
}

fn strip_os_prefix(arg: &OsStr, prefix: &str) -> Option<OsString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        arg.as_bytes()
            .strip_prefix(prefix.as_bytes())
            .map(|rest| OsStr::from_bytes(rest).to_os_string())
    }
    #[cfg(not(unix))]
    {
        arg.to_str()
            .and_then(|s| s.strip_prefix(prefix))
            .map(OsString::from)
    }
}

fn non_empty_tool_path(val: OsString, flag: &str) -> Result<PathBuf, PluginError> {
    if val.is_empty() {
        return Err(PluginError::malformed(format!(
            "{flag} path cannot be empty"
        )));
    }
    Ok(PathBuf::from(val))
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn process_request<R: Read>(
    config: &ToolConfig,
    reader: &mut R,
    started: Instant,
    error_cap: &mut usize,
) -> Result<Response, PluginError> {
    let mut hdr = [0u8; IPC_HEADER_LEN];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| PluginError::io(format!("failed to read LIPC header: {e}")))?;
    if hdr[0..4] != IPC_MAGIC {
        return Err(PluginError::malformed("invalid LIPC request magic"));
    }
    let version = u16::from_le_bytes([hdr[4], hdr[5]]);
    if version != IPC_VERSION {
        return Err(PluginError::unsupported(format!(
            "unsupported LIPC version {version}"
        )));
    }
    let opcode = hdr[6];
    if hdr[7] != 0 {
        return Err(PluginError::malformed("non-zero LIPC request flags"));
    }
    let payload_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if u64::from(payload_len) > MAX_REQUEST_BYTES {
        return Err(PluginError::budget(format!(
            "request payload {payload_len} exceeds plugin cap {MAX_REQUEST_BYTES}"
        )));
    }
    let payload_usize = usize::try_from(payload_len)
        .map_err(|_| PluginError::budget("request payload length exceeds usize"))?;

    if opcode == OP_PROBE {
        return handle_probe(reader, payload_usize);
    }
    if !matches!(opcode, OP_PREFLIGHT | OP_DECODE | OP_ENCODE) {
        return Err(PluginError::unsupported(format!(
            "unknown LIPC opcode {opcode}"
        )));
    }

    if payload_usize < BUDGET_WIRE_LEN {
        return Err(PluginError::malformed(
            "request missing 52-byte LIPC budget",
        ));
    }
    let mut budget_buf = [0u8; BUDGET_WIRE_LEN];
    reader
        .read_exact(&mut budget_buf)
        .map_err(|e| PluginError::io(format!("failed to read LIPC budget: {e}")))?;
    let raw_resp_cap = read_u64(&budget_buf, 16);
    if let Ok(cap) = usize::try_from(raw_resp_cap) {
        *error_cap = MAX_ERROR_BYTES.min(cap);
    }
    let budget = WireBudget::parse(&budget_buf)?;
    let deadlines = Deadlines::from_budget(started, budget.max_wall_ms);
    let body_len = payload_usize - BUDGET_WIRE_LEN;

    match opcode {
        OP_PREFLIGHT => handle_preflight(reader, body_len, &budget, deadlines),
        OP_DECODE => handle_decode(config, reader, body_len, &budget, deadlines),
        _ => handle_encode(config, reader, body_len, &budget, deadlines),
    }
}

fn handle_probe<R: Read>(reader: &mut R, payload_len: usize) -> Result<Response, PluginError> {
    let prefix_len = payload_len.min(JXL_CONTAINER_MAGIC.len());
    let mut prefix = [0u8; JXL_CONTAINER_MAGIC.len()];
    if prefix_len > 0 {
        reader
            .read_exact(&mut prefix[..prefix_len])
            .map_err(|e| PluginError::io(format!("failed to read LIPC probe payload: {e}")))?;
    }
    discard_exact(reader, payload_len - prefix_len, None, "LIPC probe payload")?;
    ensure_eof(reader, "LIPC request frame")?;
    Ok(Response::Probe(u8::from(is_jxl_magic(
        &prefix[..prefix_len],
    ))))
}

fn handle_preflight<R: Read>(
    reader: &mut R,
    body_len: usize,
    budget: &WireBudget,
    deadlines: Deadlines,
) -> Result<Response, PluginError> {
    if (PREFLIGHT_WIRE_LEN as u64) > budget.max_response_bytes {
        return Err(PluginError::budget(format!(
            "preflight response ({PREFLIGHT_WIRE_LEN} bytes) exceeds max_response_bytes {}",
            budget.max_response_bytes
        )));
    }
    let src = read_request_body(reader, body_len, budget, deadlines.overall)?;
    let report = inspect_jxl(&src, budget, ScanMode::Preflight, deadlines.overall)?;
    let (has_dims, width, height) = match report.dims {
        Some((w, h)) => (1u8, w, h),
        None => (0u8, 0u32, 0u32),
    };

    let mut out = [0u8; PREFLIGHT_WIRE_LEN];
    out[0] = has_dims;
    out[1] = report.image_meta.map_or(0, |m| m.orientation);
    out[2] = u8::from(report.has_gain_map);
    out[3] = CONTAINER_KIND_JXL;
    out[4..8].copy_from_slice(&width.to_le_bytes());
    out[8..12].copy_from_slice(&height.to_le_bytes());
    out[12..16].copy_from_slice(&1u32.to_le_bytes()); // frames
    out[16..20].copy_from_slice(&0u32.to_le_bytes()); // progressive_scans
    out[20..28].copy_from_slice(&report.estimated_live_bytes.to_le_bytes());
    out[28..36].copy_from_slice(&report.metadata_bytes.to_le_bytes());
    out[36..44].copy_from_slice(&report.boxes_inspected.to_le_bytes());
    Ok(Response::Preflight(out))
}

fn handle_decode<R: Read>(
    config: &ToolConfig,
    reader: &mut R,
    body_len: usize,
    budget: &WireBudget,
    deadlines: Deadlines,
) -> Result<Response, PluginError> {
    if body_len == 0 {
        return Err(PluginError::malformed("empty JXL decode input"));
    }
    let src = read_request_body(reader, body_len, budget, deadlines.overall)?;
    let report = inspect_jxl(&src, budget, ScanMode::Decode, deadlines.overall)?;
    let decoded = decode_with_djxl(config, src, &report, budget, deadlines)?;
    let raster = decoded.raster;
    let icc_u32 = u32::try_from(decoded.icc.len())
        .map_err(|_| PluginError::budget("decoded JXL ICC payload exceeds u32::MAX"))?;
    let exif_u32 = u32::try_from(decoded.exif.len())
        .map_err(|_| PluginError::budget("decoded JXL Exif payload exceeds u32::MAX"))?;
    let pixel_u32 = u32::try_from(raster.pixels_le.len())
        .map_err(|_| PluginError::budget("decoded JXL pixel payload exceeds u32::MAX"))?;

    let mut header = [0u8; IMAGE_HEADER_LEN];
    header[0..4].copy_from_slice(&raster.width.to_le_bytes());
    header[4..8].copy_from_slice(&raster.height.to_le_bytes());
    header[8] = raster.layout.wire_tag();
    header[9] = raster.sample.wire_tag();
    header[10] = raster.sample.bit_depth();
    header[11] = 0; // interleaved
    header[12] = PRIMARIES_SRGB;
    header[13] = 0;
    header[14] = TRANSFER_SRGB;
    header[15] = 0;
    header[16] = raster.layout.default_alpha_wire();
    header[17] = 0; // djxl applies codestream orientation to output pixels
    header[18] = 0; // PAM/PPM/PFM exchange does not carry gain-map blobs
    header[19] = 0; // reserved
    header[20..24].copy_from_slice(&1u32.to_le_bytes());
    header[24..28].copy_from_slice(&icc_u32.to_le_bytes());
    header[28..32].copy_from_slice(&exif_u32.to_le_bytes());
    header[32..36].copy_from_slice(&pixel_u32.to_le_bytes());

    Ok(Response::Decode {
        header,
        icc: decoded.icc,
        exif: decoded.exif,
        pixels: raster.pixels_le,
    })
}

fn handle_encode<R: Read>(
    config: &ToolConfig,
    reader: &mut R,
    body_len: usize,
    budget: &WireBudget,
    deadlines: Deadlines,
) -> Result<Response, PluginError> {
    if body_len < IMAGE_HEADER_LEN {
        return Err(PluginError::malformed(
            "encode request missing 36-byte LIPC image header",
        ));
    }
    let mut hdr = [0u8; IMAGE_HEADER_LEN];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| PluginError::io(format!("failed to read LIPC image header: {e}")))?;

    let (spec, icc_len, exif_len, pixel_len) =
        parse_encode_header(&hdr, body_len - IMAGE_HEADER_LEN, budget)?;

    let deadline_opt = Some((deadlines.overall, budget.max_wall_ms));
    let mut icc = Vec::new();
    if icc_len > 0 {
        read_exact_into_incremental(reader, &mut icc, icc_len, deadline_opt, "LIPC encode ICC")?;
    }
    let mut exif = Vec::new();
    if exif_len > 0 {
        read_exact_into_incremental(
            reader,
            &mut exif,
            exif_len,
            deadline_opt,
            "LIPC encode EXIF",
        )?;
    }

    let mut pixels_le = Vec::new();
    read_exact_into_incremental(
        reader,
        &mut pixels_le,
        pixel_len,
        deadline_opt,
        "LIPC encode pixels",
    )?;
    ensure_eof(reader, "LIPC request frame")?;

    let encoded = encode_with_cjxl(
        config,
        spec,
        pixels_le,
        EncodeMetadata { icc, exif },
        budget,
        deadlines,
    )?;
    Ok(Response::Encode(encoded))
}

fn parse_encode_header(
    hdr: &[u8; IMAGE_HEADER_LEN],
    remaining_body: usize,
    budget: &WireBudget,
) -> Result<(PnmWriteSpec, usize, usize, usize), PluginError> {
    let width = read_u32(hdr, 0);
    let height = read_u32(hdr, 4);
    let is_planar = hdr[11];
    if is_planar > 1 {
        return Err(PluginError::malformed(
            "invalid is_planar byte in LIPC encode header",
        ));
    }
    if is_planar == 1 {
        return Err(PluginError::unsupported(
            "JXL plugin only encodes interleaved pixel buffers",
        ));
    }
    if !is_valid_color_pair(hdr[12], hdr[13]) || !is_valid_color_pair(hdr[14], hdr[15]) {
        return Err(PluginError::malformed(
            "invalid primaries or transfer pair in LIPC encode header",
        ));
    }
    if hdr[16] > 2 || hdr[17] > 8 || hdr[18] > 1 || hdr[19] != 0 {
        return Err(PluginError::malformed(
            "invalid alpha, orientation, has_gain_map, or reserved byte in LIPC encode header",
        ));
    }

    let frame_count = read_u32(hdr, 20);
    if frame_count == 0 {
        return Err(PluginError::malformed(
            "LIPC encode frame_count must be >= 1",
        ));
    }
    if frame_count > budget.max_frames {
        return Err(PluginError::budget(format!(
            "encode frame_count {frame_count} exceeds max_frames {}",
            budget.max_frames
        )));
    }

    let layout = RasterLayout::from_wire(hdr[8])?;
    let sample = RasterSample::from_wire(hdr[9], hdr[10])?;
    if sample == RasterSample::F32 && !matches!(layout, RasterLayout::Gray | RasterLayout::Rgb) {
        return Err(PluginError::unsupported(
            "JXL plugin F32 PFM exchange only supports Gray and Rgb layouts",
        ));
    }
    let pixels = budget.check_dimensions(width, height)?;
    let expected_pixels = pixels
        .checked_mul(layout.channels())
        .and_then(|v| v.checked_mul(sample.byte_size()))
        .ok_or_else(|| PluginError::budget("encode pixel byte count overflow"))?;

    let icc_len = u64::from(read_u32(hdr, 24));
    let exif_len = u64::from(read_u32(hdr, 28));
    let pixel_len = u64::from(read_u32(hdr, 32));
    let meta_len = icc_len + exif_len;
    if meta_len > budget.max_metadata_bytes {
        return Err(PluginError::budget(format!(
            "encode metadata bytes {meta_len} exceed max_metadata_bytes {}",
            budget.max_metadata_bytes
        )));
    }
    if pixel_len != expected_pixels {
        return Err(PluginError::malformed("encode pixel_len mismatch"));
    }
    let expected_body = meta_len
        .checked_add(pixel_len)
        .ok_or_else(|| PluginError::malformed("encode body length overflow"))?;
    if remaining_body as u64 != expected_body {
        return Err(PluginError::malformed("encode payload length mismatch"));
    }

    let icc_usize = usize::try_from(icc_len)
        .map_err(|_| PluginError::budget("encode ICC length exceeds usize"))?;
    let exif_usize = usize::try_from(exif_len)
        .map_err(|_| PluginError::budget("encode EXIF length exceeds usize"))?;
    let pixel_usize = usize::try_from(pixel_len)
        .map_err(|_| PluginError::budget("encode pixel length exceeds usize"))?;
    Ok((
        PnmWriteSpec {
            width,
            height,
            layout,
            sample,
        },
        icc_usize,
        exif_usize,
        pixel_usize,
    ))
}

const fn is_valid_color_pair(tag: u8, custom: u8) -> bool {
    (tag <= 6 && custom == 0) || tag == 7
}

fn read_request_body<R: Read>(
    reader: &mut R,
    len: usize,
    budget: &WireBudget,
    deadline: Instant,
) -> Result<Vec<u8>, PluginError> {
    let mut out = Vec::new();
    read_exact_into_incremental(
        reader,
        &mut out,
        len,
        Some((deadline, budget.max_wall_ms)),
        "LIPC payload",
    )?;
    ensure_eof(reader, "LIPC request frame")?;
    Ok(out)
}

fn discard_exact<R: Read>(
    reader: &mut R,
    mut remaining: usize,
    deadline: Option<(Instant, u64)>,
    label: &str,
) -> Result<(), PluginError> {
    if remaining == 0 {
        return Ok(());
    }
    let mut scratch = vec![0u8; READ_CHUNK.min(remaining)];
    while remaining > 0 {
        if let Some((dl, wall_ms)) = deadline {
            check_deadline(dl, wall_ms)?;
        }
        let step = remaining.min(scratch.len());
        reader
            .read_exact(&mut scratch[..step])
            .map_err(|e| PluginError::io(format!("failed to read {label}: {e}")))?;
        remaining -= step;
    }
    Ok(())
}

pub(crate) fn read_exact_into_incremental<R: Read>(
    reader: &mut R,
    out: &mut Vec<u8>,
    mut remaining: usize,
    deadline: Option<(Instant, u64)>,
    label: &str,
) -> Result<(), PluginError> {
    while remaining > 0 {
        if let Some((dl, wall_ms)) = deadline {
            check_deadline(dl, wall_ms)?;
        }
        let step = remaining.min(READ_CHUNK);
        if out.capacity() - out.len() < step {
            let grow = out.len().clamp(step, MAX_GROW_STEP).min(remaining);
            out.try_reserve_exact(grow)
                .map_err(|_| PluginError::io(format!("out of memory reading {label}")))?;
        }
        let start = out.len();
        out.resize(start + step, 0);
        reader.read_exact(&mut out[start..]).map_err(|e| {
            if e.kind() == ErrorKind::UnexpectedEof {
                PluginError::malformed(format!("truncated {label}"))
            } else {
                PluginError::io(format!("failed to read {label}: {e}"))
            }
        })?;
        remaining -= step;
    }
    Ok(())
}

pub(crate) fn ensure_eof<R: Read>(reader: &mut R, label: &str) -> Result<(), PluginError> {
    let mut extra = [0u8; 1];
    loop {
        match reader.read(&mut extra) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                return Err(PluginError::malformed(format!(
                    "unexpected trailing bytes after {label}"
                )));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(PluginError::io(format!(
                    "failed to verify EOF after {label}: {e}"
                )));
            }
        }
    }
}

fn write_frame<W: Write>(writer: &mut W, status: u8, parts: &[&[u8]]) -> io::Result<()> {
    let mut total = 0u64;
    for part in parts {
        total = total
            .checked_add(part.len() as u64)
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "response length overflow"))?;
    }
    let len = u32::try_from(total)
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "response exceeds u32::MAX"))?;
    let mut hdr = [0u8; IPC_HEADER_LEN];
    hdr[0..4].copy_from_slice(&IPC_MAGIC);
    hdr[4..6].copy_from_slice(&IPC_VERSION.to_le_bytes());
    hdr[6] = status;
    hdr[7] = 0;
    hdr[8..12].copy_from_slice(&len.to_le_bytes());
    writer.write_all(&hdr)?;
    for part in parts {
        writer.write_all(part)?;
    }
    writer.flush()
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
