use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::{ByteSource, MeteredSource, SliceSource};

use crate::generators::SplitMix64;

/// Return a truncated prefix of `src` clamped to `keep_len`.
pub fn truncate_bytes(src: &[u8], keep_len: usize) -> Vec<u8> {
    let len = keep_len.min(src.len());
    src[..len].to_vec()
}

/// Flip `count` deterministic bits in `src` using `SplitMix64(seed)`.
pub fn flip_bits(src: &[u8], seed: u64, count: usize) -> Vec<u8> {
    let mut out = src.to_vec();
    if out.is_empty() || count == 0 {
        return out;
    }
    let mut rng = SplitMix64::new(seed);
    for _ in 0..count {
        let byte_idx = (rng.next_u64() as usize) % out.len();
        let bit = (rng.next_u64() % 8) as u8;
        out[byte_idx] ^= 1u8 << bit;
    }
    out
}

/// Flip bits at a specific byte `offset` using `xor_mask`.
pub fn flip_byte_at(src: &[u8], offset: usize, xor_mask: u8) -> Vec<u8> {
    let mut out = src.to_vec();
    if let Some(b) = out.get_mut(offset) {
        *b ^= xor_mask;
    }
    out
}

/// Build a single PNG chunk (`len | type | payload | zero_crc`) for synthetic container tests.
pub fn build_png_chunk(chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    out.extend_from_slice(&0u32.to_be_bytes());
    out
}

/// Build a synthetic PNG header bomb declaring `width x height` without allocating pixel memory.
pub fn build_png_header_bomb(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    extra_chunks: &[(&[u8; 4], &[u8])],
) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(bit_depth);
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    out.extend_from_slice(&build_png_chunk(b"IHDR", &ihdr));
    for (tag, payload) in extra_chunks {
        out.extend_from_slice(&build_png_chunk(tag, payload));
    }
    out.extend_from_slice(&build_png_chunk(b"IEND", &[]));
    out
}

/// Build a synthetic JPEG SOF0 header bomb declaring `width x height` and `components`.
pub fn build_jpeg_sof0_bomb(width: u16, height: u16, components: u8) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8]; // SOI
    let seg_len = 8u16 + 3 * u16::from(components);
    out.extend_from_slice(&[0xFF, 0xC0]); // SOF0
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.push(8); // sample precision
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(components);
    for c in 1..=components {
        out.push(c);
        out.push(0x11);
        out.push(0);
    }
    out.extend_from_slice(&[0xFF, 0xD9]); // EOI
    out
}

/// Build a synthetic PNM/PAM header bomb (`P5`, `P6`, or `P7`) declaring `width x height`.
pub fn build_pnm_header_bomb(kind: &str, width: u32, height: u32, maxval: u32) -> Vec<u8> {
    match kind {
        "P7" => format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL {maxval}\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
        )
        .into_bytes(),
        _ => format!("{kind}\n{width} {height}\n{maxval}\n").into_bytes(),
    }
}

/// Build a synthetic QOI header bomb declaring `width x height`.
pub fn build_qoi_header_bomb(width: u32, height: u32, channels: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(22);
    out.extend_from_slice(b"qoif");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.push(channels);
    out.push(0); // sRGB
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]); // QOI end marker
    out
}

/// Build a synthetic TIFF container with an IFD0 self-loop cycle (`next_ifd = 8`).
pub fn build_tiff_ifd_cycle(big_endian: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if big_endian {
        out.extend_from_slice(b"MM\x00\x2A");
        out.extend_from_slice(&8u32.to_be_bytes()); // IFD0 at offset 8
        out.extend_from_slice(&0u16.to_be_bytes()); // 0 entries
        out.extend_from_slice(&8u32.to_be_bytes()); // next IFD loops back to 8
    } else {
        out.extend_from_slice(b"II\x2A\x00");
        out.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at offset 8
        out.extend_from_slice(&0u16.to_le_bytes()); // 0 entries
        out.extend_from_slice(&8u32.to_le_bytes()); // next IFD loops back to 8
    }
    out
}

/// Assert that an error is [`ImgError::BudgetExceeded`] with `expected_kind`.
pub fn assert_budget_exceeded(err: &ImgError, expected_kind: BudgetKind) {
    match err {
        ImgError::BudgetExceeded { kind, .. } => {
            assert_eq!(
                *kind, expected_kind,
                "expected BudgetKind::{expected_kind:?}, got {err:?}"
            );
        }
        other => panic!("expected BudgetExceeded({expected_kind:?}), got {other:?}"),
    }
}

/// Assert that an operation returned an `Err` safely without panicking.
pub fn assert_rejected_safely<T: std::fmt::Debug>(res: ImgResult<T>, context: &str) {
    assert!(
        res.is_err(),
        "{context}: expected Err rejection, got Ok({:?})",
        res.unwrap()
    );
}

/// Verify that reading through [`MeteredSource`] + [`SliceSource`] stays bounded by `budget.max_bytes_read`.
pub fn assert_slice_source_within_budget(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<()> {
    budget.validate()?;
    let src = MeteredSource::with_budget(SliceSource::new(bytes), budget.clone());
    let mut buf = vec![0u8; 4096];
    let mut off = 0u64;
    loop {
        let n = src.read_at(off, &mut buf)?;
        if n == 0 {
            break;
        }
        off = off.saturating_add(n as u64);
    }
    assert!(src.meter().snapshot().bytes_read <= budget.max_bytes_read);
    Ok(())
}
