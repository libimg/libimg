//! Strict clean-room ISO/IEC 18181-1 §B.3.7 entropy-coded ICC profile codec
//! (`want_icc` decode and `encode_jxl` embedded ICC emission).

use std::sync::Arc;

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use super::bits::{BitReader, BitWriter, try_alloc_cap, try_alloc_filled};
use super::entropy::{EncPrefixCode, EntropyCode, HybridUintConfig, write_prefix_entropy_header};

/// Number of entropy-coding contexts for the predicted ICC byte stream.
const ICC_NUM_CONTEXTS: usize = 41;

/// Hard upper bound on ICC stream sizes (256 MiB), further clamped by
/// [`ResourceBudget::max_metadata_bytes`].
const MAX_ICC_BYTES: u64 = 1 << 28;

const CMD_TAG_UNKNOWN: u8 = 1;
const CMD_TAG_TRC: u8 = 2;
const CMD_TAG_XYZ: u8 = 3;
const CMD_TAG_STRING_FIRST: u8 = 4;
const FLAG_BIT_OFFSET: u8 = 64;
const FLAG_BIT_SIZE: u8 = 128;

const CMD_INSERT: u8 = 1;
const CMD_SHUFFLE2: u8 = 2;
const CMD_SHUFFLE4: u8 = 3;
const CMD_PREDICT: u8 = 4;
const CMD_XYZ: u8 = 10;
const CMD_TYPE_START_FIRST: u8 = 16;

/// ISO/IEC 18181-1 §B.3.7 predefined 4-byte ICC tag signatures (codes `4..=20`).
const TAG_STRINGS: [[u8; 4]; 17] = [
    *b"cprt", *b"wtpt", *b"bkpt", *b"rXYZ", *b"gXYZ", *b"bXYZ", *b"kXYZ", *b"rTRC", *b"gTRC",
    *b"bTRC", *b"kTRC", *b"chad", *b"desc", *b"chrm", *b"dmnd", *b"dmdd", *b"lumi",
];

/// ISO/IEC 18181-1 §B.3.7 predefined 4-byte ICC tag type signatures (codes `16..=23`).
const TYPE_STRINGS: [[u8; 4]; 8] = [
    *b"XYZ ", *b"desc", *b"text", *b"mluc", *b"para", *b"curv", *b"sf32", *b"gbd ",
];

/// ISO/IEC 18181-1 §B.3.7 initial 128-byte ICC header prediction.
fn initial_header_prediction(output_size: usize) -> [u8; 128] {
    let mut pred = [0u8; 128];
    if let Ok(sz) = u32::try_from(output_size) {
        pred[0..4].copy_from_slice(&sz.to_be_bytes());
    }
    pred[8] = 4; // ICC version 4.0.0.0
    pred[12..16].copy_from_slice(b"mntr");
    pred[16..20].copy_from_slice(b"RGB ");
    pred[20..24].copy_from_slice(b"XYZ ");
    pred[36..40].copy_from_slice(b"acsp");
    // D50 PCS illuminant (0x0000F6D6, 0x00010000, 0x0000D32D).
    pred[68..80].copy_from_slice(&[0, 0, 246, 214, 0, 1, 0, 0, 0, 0, 211, 45]);
    pred
}

/// ISO/IEC 18181-1 §B.3.7 context-dependent header byte prediction at offset
/// `i < 128`, given the already-decoded (or original, when encoding) prefix `hdr[..i]`.
#[inline]
fn header_pred_byte(base: &[u8; 128], hdr: &[u8], i: usize) -> u8 {
    match i {
        41..=43 if hdr[40] == b'A' => b"PPL"[i - 41],
        41..=43 if hdr[40] == b'M' => b"SFT"[i - 41],
        42..=43 if hdr[40] == b'S' && hdr[41] == b'G' => b"I "[i - 42],
        42..=43 if hdr[40] == b'S' && hdr[41] == b'U' => b"NW"[i - 42],
        80..=83 => hdr[i - 76],
        _ => base[i],
    }
}

/// ISO/IEC 18181-1 §B.3.7 41-context model for predicted ICC byte `i`.
#[inline]
fn icc_context(i: usize, b1: u8, b2: u8) -> usize {
    if i <= 128 {
        return 0;
    }
    let p1 = match b1 {
        b'A'..=b'Z' | b'a'..=b'z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0 => 2,
        1 => 3,
        2..=15 => 4,
        241..=254 => 5,
        255 => 6,
        _ => 7,
    };
    let p2 = match b2 {
        b'A'..=b'Z' | b'a'..=b'z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=15 => 2,
        241..=255 => 3,
        _ => 4,
    };
    1 + p1 + 8 * p2
}

fn read_varint(buf: &[u8], pos: &mut usize, off: u64) -> ImgResult<u64> {
    let mut val = 0u64;
    for shift in (0..63).step_by(7) {
        let Some(&b) = buf.get(*pos) else {
            return Err(ImgError::malformed(
                "truncated varint in JXL ICC stream",
                Some(off),
            ));
        };
        *pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
    }
    Err(ImgError::malformed(
        "overlong varint in JXL ICC stream",
        Some(off),
    ))
}

fn write_varint(out: &mut Vec<u8>, mut val: u64) {
    while val >= 0x80 {
        out.push(((val as u8) & 0x7F) | 0x80);
        val >>= 7;
    }
    out.push(val as u8);
}

#[inline]
fn is_xyz_default_tag(tag: [u8; 4]) -> bool {
    matches!(
        &tag,
        b"wtpt" | b"bkpt" | b"rXYZ" | b"gXYZ" | b"bXYZ" | b"kXYZ" | b"lumi"
    )
}

fn unshuffle_into(src: &[u8], width: usize, dst: &mut Vec<u8>) {
    if width <= 1 || src.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    let stride = src.len().div_ceil(width);
    for j in 0..stride {
        for k in 0..width {
            let idx = j + k * stride;
            if idx < src.len() {
                dst.push(src[idx]);
            }
        }
    }
}

#[inline]
fn read_be_prev(out: &[u8], base: usize, back: usize, width: usize) -> u32 {
    let Some(start) = base.checked_sub(back) else {
        return 0;
    };
    let mut v = 0u32;
    for k in 0..width {
        v = (v << 8) | u32::from(out[start + k]);
    }
    v
}

#[inline]
fn linear_predict_byte(
    out: &[u8],
    start: usize,
    pos: usize,
    width: usize,
    stride: usize,
    order: usize,
) -> u8 {
    let p = (pos - start) % width;
    let base = pos - p;
    let a = read_be_prev(out, base, stride, width);
    let pred = if order == 0 {
        a
    } else {
        let b = read_be_prev(out, base, stride.saturating_mul(2), width);
        if order == 1 {
            a.wrapping_mul(2).wrapping_sub(b)
        } else {
            let c = read_be_prev(out, base, stride.saturating_mul(3), width);
            a.wrapping_mul(3)
                .wrapping_sub(b.wrapping_mul(3))
                .wrapping_add(c)
        }
    };
    (pred >> (8 * (width - 1 - p))) as u8
}

/// Maximum framing overhead (two varints + `numtags_raw` + `CMD_INSERT` + varint)
/// added by [`write_icc`] above the raw decoded ICC length. `unpredict_icc` still
/// enforces `out_size <= max_metadata_bytes` strictly.
const ICC_ENC_OVERHEAD: u64 = 32;

fn check_icc_size(n: u64, budget: &ResourceBudget, off: u64) -> ImgResult<usize> {
    budget.check_metadata_bytes(n)?;
    budget.check_alloc_bytes(n)?;
    if n > MAX_ICC_BYTES {
        return Err(ImgError::malformed(
            "JXL ICC profile exceeds 256 MiB limit",
            Some(off),
        ));
    }
    usize::try_from(n).map_err(|_| ImgError::overflow("jxl_icc_size", Some(n), None))
}

fn check_icc_enc_size(n: u64, budget: &ResourceBudget, off: u64) -> ImgResult<usize> {
    budget.check_metadata_bytes(n.saturating_sub(ICC_ENC_OVERHEAD))?;
    budget.check_alloc_bytes(n)?;
    if n > MAX_ICC_BYTES + ICC_ENC_OVERHEAD {
        return Err(ImgError::malformed(
            "JXL ICC profile exceeds 256 MiB limit",
            Some(off),
        ));
    }
    usize::try_from(n).map_err(|_| ImgError::overflow("jxl_icc_size", Some(n), None))
}

fn unpredict_icc(
    enc: &[u8],
    compressed_bytes: u64,
    budget: &ResourceBudget,
    off: u64,
) -> ImgResult<Vec<u8>> {
    let mut pos = 0usize;
    let out_size_u64 = read_varint(enc, &mut pos, off)?;
    let out_size = check_icc_size(out_size_u64, budget, off)?;
    budget.check_decompressed_ratio(compressed_bytes, out_size_u64)?;
    let cmd_size_u64 = read_varint(enc, &mut pos, off)?;
    let cmd_size = usize::try_from(cmd_size_u64)
        .map_err(|_| ImgError::malformed("invalid JXL ICC command size", Some(off)))?;
    let cmd_end = pos
        .checked_add(cmd_size)
        .filter(|&e| e <= enc.len())
        .ok_or_else(|| ImgError::malformed("JXL ICC commands out of bounds", Some(off)))?;

    let cmds = &enc[pos..cmd_end];
    let data = &enc[cmd_end..];
    let mut cpos = 0usize;
    let mut dpos = 0usize;

    let mut out = try_alloc_cap::<u8>(out_size, budget)?;
    let pred = initial_header_prediction(out_size);
    let hdr_len = out_size.min(128);
    if data.len() < hdr_len {
        return Err(ImgError::malformed(
            "truncated JXL ICC header data",
            Some(off),
        ));
    }
    for (i, &b) in data[..hdr_len].iter().enumerate() {
        let p = header_pred_byte(&pred, &out, i);
        out.push(b.wrapping_add(p));
    }
    dpos += hdr_len;

    if out_size <= 128 {
        if dpos != data.len() || cpos != cmds.len() {
            return Err(ImgError::malformed(
                "trailing bytes in short JXL ICC stream",
                Some(off),
            ));
        }
        return Ok(out);
    }

    // Tag table section.
    let numtags_raw = read_varint(cmds, &mut cpos, off)?;
    if numtags_raw != 0 {
        let numtags = numtags_raw - 1;
        if out.len() + 4 > out_size || numtags > (out_size as u64) {
            return Err(ImgError::malformed("invalid JXL ICC tag count", Some(off)));
        }
        let numtags_u32 = u32::try_from(numtags)
            .map_err(|_| ImgError::malformed("JXL ICC tag count overflow", Some(off)))?;
        out.extend_from_slice(&numtags_u32.to_be_bytes());
        let mut prev_start = numtags.saturating_mul(12).saturating_add(128);
        let mut prev_size = 0u64;
        loop {
            let Some(&cmd) = cmds.get(cpos) else {
                return Err(ImgError::malformed(
                    "unterminated JXL ICC tag command list",
                    Some(off),
                ));
            };
            cpos += 1;
            if cmd == 0 {
                break;
            }
            let tagcode = cmd & 63;
            let (tags, count): ([[u8; 4]; 3], usize) = match tagcode {
                CMD_TAG_UNKNOWN => {
                    if dpos + 4 > data.len() {
                        return Err(ImgError::malformed(
                            "truncated JXL ICC unknown tag signature",
                            Some(off),
                        ));
                    }
                    let t = [data[dpos], data[dpos + 1], data[dpos + 2], data[dpos + 3]];
                    dpos += 4;
                    ([t, [0; 4], [0; 4]], 1)
                }
                CMD_TAG_TRC => ([*b"rTRC", *b"gTRC", *b"bTRC"], 3),
                CMD_TAG_XYZ => ([*b"rXYZ", *b"gXYZ", *b"bXYZ"], 3),
                c if (CMD_TAG_STRING_FIRST..CMD_TAG_STRING_FIRST + TAG_STRINGS.len() as u8)
                    .contains(&c) =>
                {
                    let t = TAG_STRINGS[(c - CMD_TAG_STRING_FIRST) as usize];
                    ([t, [0; 4], [0; 4]], 1)
                }
                _ => {
                    return Err(ImgError::malformed(
                        "invalid JXL ICC tag command",
                        Some(off),
                    ));
                }
            };
            if out.len().saturating_add(count * 12) > out_size {
                return Err(ImgError::malformed(
                    "JXL ICC tag table exceeds output size",
                    Some(off),
                ));
            }
            let tag_start = if (cmd & FLAG_BIT_OFFSET) != 0 {
                read_varint(cmds, &mut cpos, off)?
            } else {
                prev_start.wrapping_add(prev_size)
            };
            let tag_size = if (cmd & FLAG_BIT_SIZE) != 0 {
                read_varint(cmds, &mut cpos, off)?
            } else if tagcode == CMD_TAG_XYZ || is_xyz_default_tag(tags[0]) {
                20
            } else {
                prev_size
            };
            let mut cur_start = tag_start;
            for (k, tag) in tags.iter().enumerate().take(count) {
                if k > 0 && tagcode == CMD_TAG_XYZ {
                    cur_start = cur_start.wrapping_add(tag_size);
                }
                out.extend_from_slice(tag);
                out.extend_from_slice(&(cur_start as u32).to_be_bytes());
                out.extend_from_slice(&(tag_size as u32).to_be_bytes());
            }
            prev_start = cur_start;
            prev_size = tag_size;
        }
    }

    // Main content command stream.
    while cpos < cmds.len() {
        let cmd = cmds[cpos];
        cpos += 1;
        match cmd {
            CMD_INSERT => {
                let num = usize::try_from(read_varint(cmds, &mut cpos, off)?)
                    .map_err(|_| ImgError::malformed("JXL ICC insert overflow", Some(off)))?;
                if num > data.len() - dpos || num > out_size - out.len() {
                    return Err(ImgError::malformed(
                        "JXL ICC insert out of bounds",
                        Some(off),
                    ));
                }
                out.extend_from_slice(&data[dpos..dpos + num]);
                dpos += num;
            }
            CMD_SHUFFLE2 | CMD_SHUFFLE4 => {
                let width = if cmd == CMD_SHUFFLE2 { 2 } else { 4 };
                let num = usize::try_from(read_varint(cmds, &mut cpos, off)?)
                    .map_err(|_| ImgError::malformed("JXL ICC shuffle overflow", Some(off)))?;
                if num > data.len() - dpos || num > out_size - out.len() {
                    return Err(ImgError::malformed(
                        "JXL ICC shuffle out of bounds",
                        Some(off),
                    ));
                }
                unshuffle_into(&data[dpos..dpos + num], width, &mut out);
                dpos += num;
            }
            CMD_PREDICT => {
                let Some(&flags) = cmds.get(cpos) else {
                    return Err(ImgError::malformed(
                        "truncated JXL ICC predict flags",
                        Some(off),
                    ));
                };
                cpos += 1;
                let width = ((flags & 3) + 1) as usize;
                if width == 3 {
                    return Err(ImgError::malformed(
                        "invalid JXL ICC predict width 3",
                        Some(off),
                    ));
                }
                let order = ((flags >> 2) & 3) as usize;
                if order == 3 {
                    return Err(ImgError::malformed(
                        "invalid JXL ICC predict order 3",
                        Some(off),
                    ));
                }
                let stride = if (flags & 0x10) != 0 {
                    let s = usize::try_from(read_varint(cmds, &mut cpos, off)?)
                        .map_err(|_| ImgError::malformed("JXL ICC stride overflow", Some(off)))?;
                    if s < width {
                        return Err(ImgError::malformed(
                            "JXL ICC predict stride smaller than width",
                            Some(off),
                        ));
                    }
                    s
                } else {
                    width
                };
                let num = usize::try_from(read_varint(cmds, &mut cpos, off)?)
                    .map_err(|_| ImgError::malformed("JXL ICC predict overflow", Some(off)))?;
                if num > data.len() - dpos || num > out_size - out.len() {
                    return Err(ImgError::malformed(
                        "JXL ICC predict out of bounds",
                        Some(off),
                    ));
                }
                let start = out.len();
                unshuffle_into(&data[dpos..dpos + num], width, &mut out);
                dpos += num;
                for i in start..start + num {
                    let p = linear_predict_byte(&out, start, i, width, stride, order);
                    out[i] = out[i].wrapping_add(p);
                }
            }
            CMD_XYZ => {
                if 12 > data.len() - dpos || 20 > out_size - out.len() {
                    return Err(ImgError::malformed(
                        "JXL ICC XYZ command out of bounds",
                        Some(off),
                    ));
                }
                out.extend_from_slice(b"XYZ \0\0\0\0");
                out.extend_from_slice(&data[dpos..dpos + 12]);
                dpos += 12;
            }
            c if (CMD_TYPE_START_FIRST..CMD_TYPE_START_FIRST + TYPE_STRINGS.len() as u8)
                .contains(&c) =>
            {
                if 8 > out_size - out.len() {
                    return Err(ImgError::malformed(
                        "JXL ICC type command out of bounds",
                        Some(off),
                    ));
                }
                out.extend_from_slice(&TYPE_STRINGS[(c - CMD_TYPE_START_FIRST) as usize]);
                out.extend_from_slice(&[0, 0, 0, 0]);
            }
            _ => {
                return Err(ImgError::malformed(
                    format!("unknown JXL ICC command {cmd}"),
                    Some(off),
                ));
            }
        }
    }

    if dpos != data.len() || out.len() != out_size {
        return Err(ImgError::malformed(
            "JXL ICC decoded size mismatch or trailing data",
            Some(off),
        ));
    }
    Ok(out)
}

/// Decode an embedded ISO/IEC 18181-1 §B.3.7 entropy-coded ICC profile stream,
/// strictly bounded by [`ResourceBudget::max_metadata_bytes`].
pub(super) fn read_icc(
    br: &mut BitReader<'_>,
    compressed_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Arc<[u8]>> {
    let off = br.byte_offset() as u64;
    let enc_size_u64 = br.read_u64()?;
    let enc_size = check_icc_enc_size(enc_size_u64, budget, off)?;
    budget.check_decompressed_ratio(compressed_bytes, enc_size_u64)?;

    let code = EntropyCode::read(br, ICC_NUM_CONTEXTS, budget)?;
    let mut reader = code.reader(br, 0, budget)?;
    let mut enc = try_alloc_filled(enc_size, 0u8, budget)?;
    let mut b1 = 0u8;
    let mut b2 = 0u8;
    for (i, slot) in enc.iter_mut().enumerate() {
        let ctx = icc_context(i, b1, b2);
        let sym = reader.read_symbol(br, ctx)?;
        if sym >= 256 {
            return Err(ImgError::malformed(
                "JXL ICC entropy symbol >= 256",
                Some(br.byte_offset() as u64),
            ));
        }
        let byte = sym as u8;
        *slot = byte;
        b2 = b1;
        b1 = byte;
    }
    reader.check_final_state(br)?;

    let raw = unpredict_icc(&enc, compressed_bytes, budget, off)?;
    Ok(Arc::from(raw))
}

/// Encode an arbitrary ICC profile as an ISO/IEC 18181-1 §B.3.7 entropy-coded
/// `want_icc` stream (header-predicted + `CMD_INSERT`, single-cluster canonical
/// prefix code over all 41 contexts).
pub(super) fn write_icc(bw: &mut BitWriter, icc: &[u8], budget: &ResourceBudget) -> ImgResult<()> {
    let _ = check_icc_size(icc.len() as u64, budget, 0)?;
    let mut cmds = Vec::with_capacity(12);
    if icc.len() > 128 {
        cmds.push(0); // numtags_raw = 0 (no predicted tag table)
        cmds.push(CMD_INSERT);
        write_varint(&mut cmds, (icc.len() - 128) as u64);
    }
    let mut enc = try_alloc_cap::<u8>(icc.len() + cmds.len() + 16, budget)?;
    write_varint(&mut enc, icc.len() as u64);
    write_varint(&mut enc, cmds.len() as u64);
    enc.extend_from_slice(&cmds);

    let pred = initial_header_prediction(icc.len());
    let hdr_len = icc.len().min(128);
    for i in 0..hdr_len {
        let p = header_pred_byte(&pred, &icc[..i], i);
        enc.push(icc[i].wrapping_sub(p));
    }
    if icc.len() > 128 {
        enc.extend_from_slice(&icc[128..]);
    }

    let mut freqs = [0u64; 256];
    for &b in &enc {
        freqs[b as usize] += 1;
    }
    let cfg = HybridUintConfig {
        split_exp: 8,
        msb_in_token: 0,
        lsb_in_token: 0,
    };
    let code = EncPrefixCode::from_freqs(&freqs);
    let cluster_map = [0u8; ICC_NUM_CONTEXTS];
    bw.write_u64(enc.len() as u64);
    write_prefix_entropy_header(bw, &cluster_map, &[cfg], core::slice::from_ref(&code));
    for &b in &enc {
        code.write_token(bw, u32::from(b));
    }
    Ok(())
}
