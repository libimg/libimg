// SPDX-License-Identifier: MIT OR Apache-2.0
#![forbid(unsafe_code)]

//! Clean-room, zero-dependency `LIPC` v1 reference Tier-2 codec plugin for `libimg`.
//!
//! Implements the self-contained `LMGX` v1 toy raster container over one-shot `stdin`/`stdout`
//! IPC frames:
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | `0..6` | 6 | Magic `b"LMGX\x01\x00"` |
//! | `6` | 1 | `layout` (`0=Gray, 1=GrayAlpha, 2=Rgb, 3=Rgba`) |
//! | `7` | 1 | `sample_type` (`0=U8, 1=U16`) |
//! | `8` | 1 | `primaries` (`0..=6`, matching `LIPC` v1 non-custom tags) |
//! | `9` | 1 | `transfer` (`0..=6`, matching `LIPC` v1 non-custom tags) |
//! | `10` | 1 | `alpha` (`0=Straight, 1=Premultiplied, 2=Opaque`) |
//! | `11` | 1 | `orientation` (`0=None, 1..=8=EXIF`) |
//! | `12..16` | 4 | `width: u32` (LE, `>= 1`) |
//! | `16..20` | 4 | `height: u32` (LE, `>= 1`) |
//! | `20..24` | 4 | `icc_len: u32` (LE) |
//! | `24..28` | 4 | `exif_len: u32` (LE) |
//! | `28..` | var | `icc[icc_len]`, `exif[exif_len]`, interleaved LE `pixels` |

use std::io::{self, Read, Write};
use std::process::ExitCode;

const IPC_MAGIC: [u8; 4] = *b"LIPC";
const IPC_VERSION: u16 = 1;
const IPC_HEADER_LEN: usize = 12;
const BUDGET_WIRE_LEN: usize = 52;
const IMAGE_HEADER_LEN: usize = 36;
const PREFLIGHT_WIRE_LEN: usize = 44;
const MAX_REQUEST_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 4096;
const READ_CHUNK: usize = 64 * 1024;

const OP_PROBE: u8 = 1;
const OP_PREFLIGHT: u8 = 2;
const OP_DECODE: u8 = 3;
const OP_ENCODE: u8 = 4;

const STATUS_OK: u8 = 0;
const STATUS_ERR_MALFORMED: u8 = 1;
const STATUS_ERR_UNSUPPORTED: u8 = 2;
const STATUS_ERR_BUDGET_EXCEEDED: u8 = 3;
const STATUS_ERR_IO: u8 = 4;

const LMGX_MAGIC: [u8; 6] = *b"LMGX\x01\x00";
const LMGX_HEADER_LEN: usize = 28;

struct PluginError {
    status: u8,
    message: String,
}

impl PluginError {
    fn malformed(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_MALFORMED,
            message: msg.into(),
        }
    }

    fn unsupported(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_UNSUPPORTED,
            message: msg.into(),
        }
    }

    fn budget(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_BUDGET_EXCEEDED,
            message: msg.into(),
        }
    }

    fn io(msg: impl Into<String>) -> Self {
        Self {
            status: STATUS_ERR_IO,
            message: msg.into(),
        }
    }
}

struct WireBudget {
    max_width: u32,
    max_height: u32,
    max_pixels: u64,
    max_response_bytes: u64,
    max_metadata_bytes: u64,
    max_frames: u32,
}

struct LmgxHeader {
    layout: u8,
    sample_type: u8,
    bit_depth: u8,
    primaries: u8,
    transfer: u8,
    alpha: u8,
    orientation: u8,
    width: u32,
    height: u32,
    icc_len: u32,
    exif_len: u32,
    pixel_len: u64,
}

fn main() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();

    let result = handle_request(&mut reader, &mut writer);
    if let Err(err) = result {
        let mut msg = err.message.into_bytes();
        msg.truncate(MAX_ERROR_BYTES);
        if write_frame(&mut writer, err.status, &[&msg]).is_err() {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

fn handle_request<R: Read, W: Write>(reader: &mut R, writer: &mut W) -> Result<(), PluginError> {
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

    let payload = read_exact_incremental(reader, payload_len as usize)?;
    match opcode {
        OP_PROBE => {
            let matched = u8::from(payload.starts_with(&LMGX_MAGIC));
            write_frame(writer, STATUS_OK, &[&[matched]])
        }
        OP_PREFLIGHT => handle_preflight(&payload, writer),
        OP_DECODE => handle_decode(&payload, writer),
        OP_ENCODE => handle_encode(&payload, writer),
        other => Err(PluginError::unsupported(format!(
            "unknown LIPC opcode {other}"
        ))),
    }
}

fn handle_preflight<W: Write>(payload: &[u8], writer: &mut W) -> Result<(), PluginError> {
    let (budget, src) = split_budget(payload)?;
    let hdr = parse_lmgx_header(src, &budget)?;
    let meta_bytes = u64::from(hdr.icc_len) + u64::from(hdr.exif_len);
    let mut out = [0u8; PREFLIGHT_WIRE_LEN];
    out[0] = 1; // has_dims
    out[1] = hdr.orientation;
    out[2] = 0; // has_gain_map
    out[3] = 0; // ContainerKind::Unknown
    out[4..8].copy_from_slice(&hdr.width.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.height.to_le_bytes());
    out[12..16].copy_from_slice(&1u32.to_le_bytes()); // frames
    out[16..20].copy_from_slice(&0u32.to_le_bytes()); // progressive_scans
    out[20..28].copy_from_slice(&hdr.pixel_len.to_le_bytes());
    out[28..36].copy_from_slice(&meta_bytes.to_le_bytes());
    out[36..44].copy_from_slice(&1u64.to_le_bytes()); // chunks_or_boxes_inspected
    write_frame(writer, STATUS_OK, &[&out])
}

fn handle_decode<W: Write>(payload: &[u8], writer: &mut W) -> Result<(), PluginError> {
    let (budget, src) = split_budget(payload)?;
    let hdr = parse_lmgx_header(src, &budget)?;
    let meta_len = u64::from(hdr.icc_len) + u64::from(hdr.exif_len);
    let expected_src = (LMGX_HEADER_LEN as u64)
        .checked_add(meta_len)
        .and_then(|s| s.checked_add(hdr.pixel_len))
        .ok_or_else(|| PluginError::malformed("LMGX length overflow"))?;
    if src.len() as u64 != expected_src {
        return Err(PluginError::malformed(format!(
            "LMGX length mismatch: expected {expected_src}, got {}",
            src.len()
        )));
    }
    let resp_len = (IMAGE_HEADER_LEN as u64)
        .checked_add(meta_len)
        .and_then(|s| s.checked_add(hdr.pixel_len))
        .ok_or_else(|| PluginError::budget("LMGX decode response length overflow"))?;
    if resp_len > budget.max_response_bytes {
        return Err(PluginError::budget(format!(
            "LMGX decode response {resp_len} exceeds max_response_bytes {}",
            budget.max_response_bytes
        )));
    }
    let pixel_u32 = u32::try_from(hdr.pixel_len)
        .map_err(|_| PluginError::budget("LMGX pixel payload exceeds u32::MAX"))?;

    let mut img_hdr = [0u8; IMAGE_HEADER_LEN];
    img_hdr[0..4].copy_from_slice(&hdr.width.to_le_bytes());
    img_hdr[4..8].copy_from_slice(&hdr.height.to_le_bytes());
    img_hdr[8] = hdr.layout;
    img_hdr[9] = hdr.sample_type;
    img_hdr[10] = hdr.bit_depth;
    img_hdr[11] = 0; // interleaved
    img_hdr[12] = hdr.primaries;
    img_hdr[13] = 0;
    img_hdr[14] = hdr.transfer;
    img_hdr[15] = 0;
    img_hdr[16] = hdr.alpha;
    img_hdr[17] = hdr.orientation;
    img_hdr[18] = 0; // has_gain_map
    img_hdr[19] = 0; // reserved
    img_hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
    img_hdr[24..28].copy_from_slice(&hdr.icc_len.to_le_bytes());
    img_hdr[28..32].copy_from_slice(&hdr.exif_len.to_le_bytes());
    img_hdr[32..36].copy_from_slice(&pixel_u32.to_le_bytes());

    let body = &src[LMGX_HEADER_LEN..];
    write_frame(writer, STATUS_OK, &[&img_hdr, body])
}

fn handle_encode<W: Write>(payload: &[u8], writer: &mut W) -> Result<(), PluginError> {
    let (budget, rest) = split_budget(payload)?;
    if rest.len() < IMAGE_HEADER_LEN {
        return Err(PluginError::malformed(
            "encode request missing image header",
        ));
    }
    let hdr = &rest[..IMAGE_HEADER_LEN];
    let width = read_u32(hdr, 0);
    let height = read_u32(hdr, 4);
    let layout = hdr[8];
    let sample_type = hdr[9];
    let bit_depth = hdr[10];
    let is_planar = hdr[11];
    let primaries = hdr[12];
    let primaries_custom = hdr[13];
    let transfer = hdr[14];
    let transfer_custom = hdr[15];
    let alpha = hdr[16];
    let orientation = hdr[17];
    let icc_len = read_u32(hdr, 24);
    let exif_len = read_u32(hdr, 28);
    let pixel_len = read_u32(hdr, 32);

    if is_planar != 0 {
        return Err(PluginError::unsupported(
            "LMGX only encodes interleaved pixel buffers",
        ));
    }
    let (channels, sample_bytes, expected_bits) = layout_and_sample(layout, sample_type)?;
    if bit_depth != expected_bits {
        return Err(PluginError::unsupported(format!(
            "LMGX requires full-width bit depth {expected_bits}, got {bit_depth}"
        )));
    }
    if primaries > 6 || primaries_custom != 0 || transfer > 6 || transfer_custom != 0 {
        return Err(PluginError::unsupported(
            "LMGX does not encode custom primaries or transfer tags",
        ));
    }
    if alpha > 2 || orientation > 8 || hdr[19] != 0 {
        return Err(PluginError::malformed(
            "invalid alpha, orientation, or reserved byte in encode header",
        ));
    }
    let expected_pixels = check_dims_and_meta(
        width,
        height,
        channels,
        sample_bytes,
        icc_len,
        exif_len,
        &budget,
    )?;
    if u64::from(pixel_len) != expected_pixels {
        return Err(PluginError::malformed("encode pixel_len mismatch"));
    }
    let meta_len = u64::from(icc_len) + u64::from(exif_len);
    let expected_body = meta_len
        .checked_add(expected_pixels)
        .ok_or_else(|| PluginError::malformed("encode body length overflow"))?;
    let body = &rest[IMAGE_HEADER_LEN..];
    if body.len() as u64 != expected_body {
        return Err(PluginError::malformed("encode payload length mismatch"));
    }
    let out_len = (LMGX_HEADER_LEN as u64)
        .checked_add(expected_body)
        .ok_or_else(|| PluginError::budget("LMGX output length overflow"))?;
    if out_len > budget.max_response_bytes {
        return Err(PluginError::budget(format!(
            "LMGX encoded size {out_len} exceeds max_response_bytes {}",
            budget.max_response_bytes
        )));
    }

    let mut out_hdr = [0u8; LMGX_HEADER_LEN];
    out_hdr[0..6].copy_from_slice(&LMGX_MAGIC);
    out_hdr[6] = layout;
    out_hdr[7] = sample_type;
    out_hdr[8] = primaries;
    out_hdr[9] = transfer;
    out_hdr[10] = alpha;
    out_hdr[11] = orientation;
    out_hdr[12..16].copy_from_slice(&width.to_le_bytes());
    out_hdr[16..20].copy_from_slice(&height.to_le_bytes());
    out_hdr[20..24].copy_from_slice(&icc_len.to_le_bytes());
    out_hdr[24..28].copy_from_slice(&exif_len.to_le_bytes());
    write_frame(writer, STATUS_OK, &[&out_hdr, body])
}

fn split_budget(payload: &[u8]) -> Result<(WireBudget, &[u8]), PluginError> {
    if payload.len() < BUDGET_WIRE_LEN {
        return Err(PluginError::malformed(
            "request missing 52-byte LIPC budget",
        ));
    }
    let b = &payload[..BUDGET_WIRE_LEN];
    let budget = WireBudget {
        max_width: read_u32(b, 0),
        max_height: read_u32(b, 4),
        max_pixels: read_u64(b, 8),
        max_response_bytes: read_u64(b, 16),
        max_metadata_bytes: read_u64(b, 24),
        max_frames: read_u32(b, 32),
    };
    Ok((budget, &payload[BUDGET_WIRE_LEN..]))
}

fn parse_lmgx_header(src: &[u8], budget: &WireBudget) -> Result<LmgxHeader, PluginError> {
    if src.len() < LMGX_HEADER_LEN {
        return Err(PluginError::malformed("truncated LMGX header"));
    }
    if src[0..6] != LMGX_MAGIC {
        return Err(PluginError::malformed("invalid LMGX magic"));
    }
    let layout = src[6];
    let sample_type = src[7];
    let primaries = src[8];
    let transfer = src[9];
    let alpha = src[10];
    let orientation = src[11];
    let (channels, sample_bytes, bit_depth) = layout_and_sample(layout, sample_type)?;
    if primaries > 6 || transfer > 6 || alpha > 2 || orientation > 8 {
        return Err(PluginError::malformed("invalid LMGX color/orientation tag"));
    }
    let width = read_u32(src, 12);
    let height = read_u32(src, 16);
    let icc_len = read_u32(src, 20);
    let exif_len = read_u32(src, 24);
    let pixel_len = check_dims_and_meta(
        width,
        height,
        channels,
        sample_bytes,
        icc_len,
        exif_len,
        budget,
    )?;
    Ok(LmgxHeader {
        layout,
        sample_type,
        bit_depth,
        primaries,
        transfer,
        alpha,
        orientation,
        width,
        height,
        icc_len,
        exif_len,
        pixel_len,
    })
}

fn layout_and_sample(layout: u8, sample_type: u8) -> Result<(u64, u64, u8), PluginError> {
    let channels = match layout {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        other => {
            return Err(PluginError::unsupported(format!(
                "unsupported LMGX channel layout {other}"
            )));
        }
    };
    let (sample_bytes, bit_depth) = match sample_type {
        0 => (1, 8),
        1 => (2, 16),
        other => {
            return Err(PluginError::unsupported(format!(
                "unsupported LMGX sample type {other}"
            )));
        }
    };
    Ok((channels, sample_bytes, bit_depth))
}

fn check_dims_and_meta(
    width: u32,
    height: u32,
    channels: u64,
    sample_bytes: u64,
    icc_len: u32,
    exif_len: u32,
    budget: &WireBudget,
) -> Result<u64, PluginError> {
    if width == 0 || height == 0 {
        return Err(PluginError::malformed("LMGX dimensions must be non-zero"));
    }
    if budget.max_frames < 1 {
        return Err(PluginError::budget("max_frames exceeded"));
    }
    if width > budget.max_width || height > budget.max_height {
        return Err(PluginError::budget(format!(
            "LMGX dimensions {width}x{height} exceed {}x{}",
            budget.max_width, budget.max_height
        )));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| PluginError::budget("LMGX pixel count overflow"))?;
    if pixels > budget.max_pixels {
        return Err(PluginError::budget(format!(
            "LMGX pixel count {pixels} exceeds {}",
            budget.max_pixels
        )));
    }
    let meta = u64::from(icc_len) + u64::from(exif_len);
    if meta > budget.max_metadata_bytes {
        return Err(PluginError::budget(format!(
            "LMGX metadata {meta} exceeds {}",
            budget.max_metadata_bytes
        )));
    }
    let pixel_len = pixels
        .checked_mul(channels)
        .and_then(|v| v.checked_mul(sample_bytes))
        .ok_or_else(|| PluginError::budget("LMGX pixel byte count overflow"))?;
    if pixel_len > budget.max_response_bytes {
        return Err(PluginError::budget(format!(
            "LMGX pixel bytes {pixel_len} exceed {}",
            budget.max_response_bytes
        )));
    }
    Ok(pixel_len)
}

fn read_exact_incremental<R: Read>(reader: &mut R, len: usize) -> Result<Vec<u8>, PluginError> {
    let mut out = Vec::new();
    let mut remaining = len;
    while remaining > 0 {
        let step = remaining.min(READ_CHUNK);
        if out.capacity() - out.len() < step {
            let grow = out.len().clamp(step, 4 * 1024 * 1024).min(remaining);
            out.try_reserve_exact(grow)
                .map_err(|_| PluginError::io("out of memory reading LIPC request"))?;
        }
        let start = out.len();
        out.resize(start + step, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| PluginError::io(format!("failed to read LIPC payload: {e}")))?;
        remaining -= step;
    }
    Ok(out)
}

fn write_frame<W: Write>(writer: &mut W, status: u8, parts: &[&[u8]]) -> Result<(), PluginError> {
    let mut total = 0u64;
    for part in parts {
        total = total
            .checked_add(part.len() as u64)
            .ok_or_else(|| PluginError::budget("response frame length overflow"))?;
    }
    let len =
        u32::try_from(total).map_err(|_| PluginError::budget("response frame exceeds u32::MAX"))?;
    let mut hdr = [0u8; IPC_HEADER_LEN];
    hdr[0..4].copy_from_slice(&IPC_MAGIC);
    hdr[4..6].copy_from_slice(&IPC_VERSION.to_le_bytes());
    hdr[6] = status;
    hdr[7] = 0;
    hdr[8..12].copy_from_slice(&len.to_le_bytes());
    writer
        .write_all(&hdr)
        .map_err(|e| PluginError::io(format!("failed to write LIPC header: {e}")))?;
    for part in parts {
        writer
            .write_all(part)
            .map_err(|e| PluginError::io(format!("failed to write LIPC payload: {e}")))?;
    }
    writer
        .flush()
        .map_err(|e| PluginError::io(format!("failed to flush LIPC response: {e}")))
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
