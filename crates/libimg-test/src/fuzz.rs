use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::{ByteSource, MeteredSource, SliceSource};

use crate::containers::{png_chunk_crc, zlib_compress};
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

/// Strict fuzz/replay [`ResourceBudget`] (`max_dims <= 2048x2048`, `max_live_bytes <= 16 MiB`).
pub fn strict_fuzz_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 2048,
        max_height: 2048,
        max_pixels: 512 * 512,
        max_live_bytes: 16 * 1024 * 1024,
        max_total_bytes: 32 * 1024 * 1024,
        max_wall_ms: 2_000,
        max_frames: 16,
        max_ifd_entries: 256,
        max_scans: 16,
        max_decompressed_ratio: 64,
        max_chunk_bytes: 4 * 1024 * 1024,
        max_recursion_depth: 16,
        max_bytes_read: 4 * 1024 * 1024,
        max_range_requests: 4_096,
        max_metadata_bytes: 256 * 1024,
        max_tile_count: 256,
    }
}

/// Apply a deterministic mutation (bit-flip, interesting-integer overwrite, truncation,
/// deletion, or trailing garbage) to `src` using `SplitMix64(seed)`.
///
/// When `preserve_prefix > 0`, bit-flip, integer-overwrite, deletion, and insertion
/// mutations stay after `preserve_prefix` (if the input is longer) so valid container
/// magic bytes stay intact and reach deep parser paths; truncation and the
/// whole-buffer flip-plus-append arm may still alter the prefix.
pub fn mutate_bytes(src: &[u8], seed: u64, preserve_prefix: usize) -> Vec<u8> {
    const INTERESTING_U32: [u32; 8] = [0, 1, 0x7F, 0xFF, 0x7FFF, 0xFFFF, 0x7FFF_FFFF, 0xFFFF_FFFF];

    let mut rng = SplitMix64::new(seed);
    if src.is_empty() {
        let len = (rng.next_u64() % 16) as usize;
        return (0..len).map(|_| rng.next_u64() as u8).collect();
    }

    let mut out = src.to_vec();
    let start = preserve_prefix.min(out.len().saturating_sub(1));
    let span = (out.len() - start).max(1);

    match rng.next_u64() % 6 {
        0 => {
            // 1..=6 bit flips after prefix.
            let flips = 1 + (rng.next_u64() % 6) as usize;
            for _ in 0..flips {
                let idx = start + (rng.next_u64() as usize % span);
                let bit = (rng.next_u64() % 8) as u8;
                out[idx] ^= 1u8 << bit;
            }
        }
        1 => {
            // Overwrite with an interesting 16- or 32-bit integer (LE or BE).
            let val = INTERESTING_U32[rng.next_u64() as usize % INTERESTING_U32.len()];
            let bytes = if rng.next_u64() & 1 == 0 {
                val.to_le_bytes()
            } else {
                val.to_be_bytes()
            };
            let width = if rng.next_u64() & 1 == 0 { 2 } else { 4 };
            let idx = start + (rng.next_u64() as usize % span);
            for (k, &b) in bytes.iter().take(width).enumerate() {
                if let Some(slot) = out.get_mut(idx + k) {
                    *slot = b;
                }
            }
        }
        2 => {
            // Truncate to an arbitrary prefix.
            let keep = rng.next_u64() as usize % out.len();
            out.truncate(keep);
        }
        3 => {
            // Delete a short slice after prefix.
            let idx = start + (rng.next_u64() as usize % span);
            let del = (1 + (rng.next_u64() as usize % 8)).min(out.len() - idx);
            out.drain(idx..idx + del);
        }
        4 => {
            // Insert a short run of 0x00 / 0xFF / random bytes after prefix.
            let idx = start + (rng.next_u64() as usize % span);
            let ins = 1 + (rng.next_u64() as usize % 8);
            let fill = match rng.next_u64() % 3 {
                0 => 0x00,
                1 => 0xFF,
                _ => rng.next_u64() as u8,
            };
            out.splice(idx..idx, std::iter::repeat_n(fill, ins));
        }
        _ => {
            // Flip a byte anywhere (including magic) and append trailing bytes.
            let idx = rng.next_u64() as usize % out.len();
            out[idx] ^= (rng.next_u64() as u8).max(1);
            let extra = 1 + (rng.next_u64() as usize % 8);
            for _ in 0..extra {
                out.push(rng.next_u64() as u8);
            }
        }
    }
    out
}

/// Build a minimal synthetic classic TIFF or BigTIFF (LE or BE) carrying a single DNG
/// `OpcodeList1–3` tag (`0xC740`, `0xC741`, or `0xC74E`, type `UNDEFINED = 7`) alongside
/// `DNGVersion` (`1.4.0.0`) and `4x4` dimensions.
///
/// `declared_count` may exceed `payload.len()` to synthesize truncated out-of-line tags.
pub fn build_dng_opcode_list_tiff(
    tag: u16,
    declared_count: u64,
    payload: &[u8],
    big_endian: bool,
    big_tiff: bool,
) -> Vec<u8> {
    let push_u16 = |buf: &mut Vec<u8>, v: u16| {
        if big_endian {
            buf.extend_from_slice(&v.to_be_bytes());
        } else {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_u32 = |buf: &mut Vec<u8>, v: u32| {
        if big_endian {
            buf.extend_from_slice(&v.to_be_bytes());
        } else {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };
    let push_u64 = |buf: &mut Vec<u8>, v: u64| {
        if big_endian {
            buf.extend_from_slice(&v.to_be_bytes());
        } else {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    };

    let mut out = Vec::new();
    out.extend_from_slice(if big_endian { b"MM" } else { b"II" });

    // 4 sorted entries: ImageWidth (0x0100), ImageLength (0x0101), DNGVersion (0xC612), tag.
    let entry_count = 4u64;
    if big_tiff {
        push_u16(&mut out, 43);
        push_u16(&mut out, 8);
        push_u16(&mut out, 0);
        push_u64(&mut out, 16); // IFD0 offset
        push_u64(&mut out, entry_count);
        let data_off = 16 + 8 + entry_count * 20 + 8;

        let push_long_entry = |buf: &mut Vec<u8>, t: u16, val: u32| {
            push_u16(buf, t);
            push_u16(buf, 4); // LONG
            push_u64(buf, 1);
            push_u32(buf, val);
            buf.extend_from_slice(&[0u8; 4]);
        };
        push_long_entry(&mut out, 0x0100, 4);
        push_long_entry(&mut out, 0x0101, 4);
        // DNGVersion (BYTE x 4)
        push_u16(&mut out, 0xC612);
        push_u16(&mut out, 1);
        push_u64(&mut out, 4);
        out.extend_from_slice(&[1, 4, 0, 0, 0, 0, 0, 0]);
        // OpcodeList (UNDEFINED x declared_count)
        push_u16(&mut out, tag);
        push_u16(&mut out, 7);
        push_u64(&mut out, declared_count);
        if declared_count <= 8 {
            let mut inline = [0u8; 8];
            let copy_len = payload.len().min(8);
            inline[..copy_len].copy_from_slice(&payload[..copy_len]);
            out.extend_from_slice(&inline);
            push_u64(&mut out, 0); // next IFD
        } else {
            push_u64(&mut out, data_off);
            push_u64(&mut out, 0); // next IFD
            out.extend_from_slice(payload);
        }
    } else {
        push_u16(&mut out, 42);
        push_u32(&mut out, 8); // IFD0 offset
        push_u16(&mut out, entry_count as u16);
        let data_off = (8 + 2 + entry_count * 12 + 4) as u32;

        let push_long_entry = |buf: &mut Vec<u8>, t: u16, val: u32| {
            push_u16(buf, t);
            push_u16(buf, 4); // LONG
            push_u32(buf, 1);
            push_u32(buf, val);
        };
        push_long_entry(&mut out, 0x0100, 4);
        push_long_entry(&mut out, 0x0101, 4);
        // DNGVersion (BYTE x 4)
        push_u16(&mut out, 0xC612);
        push_u16(&mut out, 1);
        push_u32(&mut out, 4);
        out.extend_from_slice(&[1, 4, 0, 0]);
        // OpcodeList (UNDEFINED x declared_count)
        let count32 = u32::try_from(declared_count).unwrap_or(u32::MAX);
        push_u16(&mut out, tag);
        push_u16(&mut out, 7);
        push_u32(&mut out, count32);
        if count32 <= 4 {
            let mut inline = [0u8; 4];
            let copy_len = payload.len().min(4);
            inline[..copy_len].copy_from_slice(&payload[..copy_len]);
            out.extend_from_slice(&inline);
            push_u32(&mut out, 0); // next IFD
        } else {
            push_u32(&mut out, data_off);
            push_u32(&mut out, 0); // next IFD
            out.extend_from_slice(payload);
        }
    }
    out
}

/// Build compact (`< 16 KiB` each), deterministic, 100% synthetic seeds covering all ten
/// adversarial bomb classes `B1–B10` (every entry must be rejected under [`strict_fuzz_budget`]).
pub fn build_b1_to_b10_bombs() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    // B1: 65535x65535 PNG DEFLATE dimension/inflation bomb.
    let mut b1 = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&65_535u32.to_be_bytes());
    ihdr.extend_from_slice(&65_535u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    b1.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
    b1.extend_from_slice(&png_chunk_crc(b"IDAT", &zlib_compress(&[0u8; 4096])));
    b1.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    seeds.push(("b1_png_deflate_65535", b1));

    // B1b: in-dimension 512x512 RGBA8 PNG with tiny IDAT exceeding max_decompressed_ratio (64).
    let mut b1_ratio = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr_r = Vec::with_capacity(13);
    ihdr_r.extend_from_slice(&512u32.to_be_bytes());
    ihdr_r.extend_from_slice(&512u32.to_be_bytes());
    ihdr_r.extend_from_slice(&[8, 6, 0, 0, 0]);
    b1_ratio.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr_r));
    b1_ratio.extend_from_slice(&png_chunk_crc(b"IDAT", &zlib_compress(&[0u8; 1024])));
    b1_ratio.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    seeds.push(("b1_png_ratio_512", b1_ratio));

    // B2: extreme aspect ratio & integer overflow headers.
    seeds.push((
        "b2_png_aspect_1x100m",
        build_png_header_bomb(1, 100_000_000, 8, 6, &[]),
    ));
    seeds.push((
        "b2_png_aspect_100mx1",
        build_png_header_bomb(100_000_000, 1, 8, 6, &[]),
    ));
    seeds.push((
        "b2_qoi_u32_max",
        build_qoi_header_bomb(u32::MAX, u32::MAX, 4),
    ));
    seeds.push((
        "b2_pnm_u32_max",
        build_pnm_header_bomb("P7", u32::MAX, u32::MAX, 65_535),
    ));

    // B3: progressive JPEG 500-SOS scan bomb.
    let mut b3 = Vec::with_capacity(6200);
    b3.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]);
    b3.extend_from_slice(b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00");
    b3.extend_from_slice(&[
        0xFF, 0xC2, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11,
        0x00, 0x03, 0x11, 0x00,
    ]);
    for s in 0..500u16 {
        b3.extend_from_slice(&[
            0xFF,
            0xDA,
            0x00,
            0x08,
            0x01,
            ((s % 3) + 1) as u8,
            0x00,
            0x00,
            0x3F,
            0x00,
            0x00,
        ]);
    }
    b3.extend_from_slice(&[0xFF, 0xD9]);
    seeds.push(("b3_jpeg_500_sos", b3));

    // B4: cyclic TIFF (LE/BE self-loop + SubIFD/IFD0->IFD1->IFD0 + BigTIFF self-loop).
    seeds.push(("b4_tiff_cycle_le", build_tiff_ifd_cycle(false)));
    seeds.push(("b4_tiff_cycle_be", build_tiff_ifd_cycle(true)));
    let mut b4_sub = Vec::new();
    b4_sub.extend_from_slice(b"II*\0");
    b4_sub.extend_from_slice(&8u32.to_le_bytes());
    b4_sub.extend_from_slice(&3u16.to_le_bytes());
    b4_sub.extend_from_slice(&0x0100u16.to_le_bytes());
    b4_sub.extend_from_slice(&4u16.to_le_bytes());
    b4_sub.extend_from_slice(&1u32.to_le_bytes());
    b4_sub.extend_from_slice(&16u32.to_le_bytes());
    b4_sub.extend_from_slice(&0x0101u16.to_le_bytes());
    b4_sub.extend_from_slice(&4u16.to_le_bytes());
    b4_sub.extend_from_slice(&1u32.to_le_bytes());
    b4_sub.extend_from_slice(&16u32.to_le_bytes());
    b4_sub.extend_from_slice(&0x014Au16.to_le_bytes()); // SubIFDs -> IFD0
    b4_sub.extend_from_slice(&4u16.to_le_bytes());
    b4_sub.extend_from_slice(&1u32.to_le_bytes());
    b4_sub.extend_from_slice(&8u32.to_le_bytes());
    b4_sub.extend_from_slice(&50u32.to_le_bytes());
    b4_sub.extend_from_slice(&1u16.to_le_bytes());
    b4_sub.extend_from_slice(&0x0100u16.to_le_bytes());
    b4_sub.extend_from_slice(&4u16.to_le_bytes());
    b4_sub.extend_from_slice(&1u32.to_le_bytes());
    b4_sub.extend_from_slice(&16u32.to_le_bytes());
    b4_sub.extend_from_slice(&8u32.to_le_bytes());
    seeds.push(("b4_tiff_subifd_cycle", b4_sub));

    let mut b4_big = Vec::new();
    b4_big.extend_from_slice(b"II+\0");
    b4_big.extend_from_slice(&8u16.to_le_bytes());
    b4_big.extend_from_slice(&0u16.to_le_bytes());
    b4_big.extend_from_slice(&16u64.to_le_bytes());
    b4_big.extend_from_slice(&0u64.to_le_bytes());
    b4_big.extend_from_slice(&16u64.to_le_bytes());
    seeds.push(("b4_bigtiff_cycle_le", b4_big));

    // B5: PNG iCCP claiming 100 MiB ICC profile inside a tiny zlib stream.
    let mut b5 = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr5 = Vec::with_capacity(13);
    ihdr5.extend_from_slice(&16u32.to_be_bytes());
    ihdr5.extend_from_slice(&16u32.to_be_bytes());
    ihdr5.extend_from_slice(&[8, 2, 0, 0, 0]);
    b5.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr5));
    let mut fake_icc = vec![0u8; 2048];
    fake_icc[0..4].copy_from_slice(&104_857_600u32.to_be_bytes());
    let mut iccp = b"bomb_icc\x00\x00".to_vec();
    iccp.extend_from_slice(&zlib_compress(&fake_icc));
    b5.extend_from_slice(&png_chunk_crc(b"iCCP", &iccp));
    b5.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    seeds.push(("b5_png_iccp_100mib", b5));

    // B6: 256-frame GIF bomb + 100,000-frame APNG acTL bomb.
    let mut b6_gif = b"GIF89a".to_vec();
    b6_gif.extend_from_slice(&16u16.to_le_bytes());
    b6_gif.extend_from_slice(&16u16.to_le_bytes());
    b6_gif.extend_from_slice(&[0x80, 0x00, 0x00, 0, 0, 0, 255, 255, 255]);
    for _ in 0..256 {
        b6_gif.extend_from_slice(&[0x21, 0xF9, 0x04, 0x04, 0x01, 0x00, 0x00, 0x00]);
        b6_gif.extend_from_slice(&[
            0x2C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x4C, 0x01,
            0x00,
        ]);
    }
    b6_gif.push(0x3B);
    seeds.push(("b6_gif_256_frames", b6_gif));

    let mut actl = Vec::with_capacity(8);
    actl.extend_from_slice(&100_000u32.to_be_bytes());
    actl.extend_from_slice(&0u32.to_be_bytes());
    seeds.push((
        "b6_apng_100k_frames",
        build_png_header_bomb(8, 8, 8, 6, &[(b"acTL", &actl)]),
    ));

    // B7: ISOBMFF/AVIF 64-bit iloc overflow + deeply nested meta/iprp boxes.
    let mut b7_iloc = Vec::new();
    b7_iloc.extend_from_slice(&20u32.to_be_bytes());
    b7_iloc.extend_from_slice(b"ftypavif\0\0\0\0avif");
    b7_iloc.extend_from_slice(&0u32.to_be_bytes());
    b7_iloc.extend_from_slice(b"meta\0\0\0\0");
    b7_iloc.extend_from_slice(&36u32.to_be_bytes());
    b7_iloc.extend_from_slice(b"iloc\x01\x00\x00\x00\x88\x00\x00\x01");
    b7_iloc.extend_from_slice(&1u16.to_be_bytes());
    b7_iloc.extend_from_slice(&0u16.to_be_bytes());
    b7_iloc.extend_from_slice(&0xFFFF_FFFF_FFFF_FFF0u64.to_be_bytes());
    b7_iloc.extend_from_slice(&0x00FF_FFFFu32.to_be_bytes());
    b7_iloc.extend_from_slice(&[0x00, 0x00, 255, 255]);
    seeds.push(("b7_isobmff_iloc_overflow", b7_iloc));

    let mut b7_nest = Vec::new();
    b7_nest.extend_from_slice(&20u32.to_be_bytes());
    b7_nest.extend_from_slice(b"ftypavif\0\0\0\0avif");
    for _ in 0..32 {
        b7_nest.extend_from_slice(&0u32.to_be_bytes()); // extends to EOF
        b7_nest.extend_from_slice(b"meta\0\0\0\0");
    }
    seeds.push(("b7_isobmff_nested_meta", b7_nest));

    // B8: JXL bare codestream modular amplification bomb.
    let mut b8 = vec![0xFF, 0x0A, 0xF8, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00, 0x00];
    b8.extend_from_slice(b"JXL_MODULAR_AMP_BOMB_V1");
    seeds.push(("b8_jxl_modular_amp", b8));

    // B9: OpenEXR huge dataWindow + corrupt past-EOF chunk offset.
    let mut b9 = vec![0x76, 0x2F, 0x31, 0x01];
    b9.extend_from_slice(&2u32.to_le_bytes());
    b9.extend_from_slice(b"dataWindow\0box2i\0");
    b9.extend_from_slice(&16u32.to_le_bytes());
    b9.extend_from_slice(&0i32.to_le_bytes());
    b9.extend_from_slice(&0i32.to_le_bytes());
    b9.extend_from_slice(&65_535i32.to_le_bytes());
    b9.extend_from_slice(&65_535i32.to_le_bytes());
    b9.push(0);
    b9.extend_from_slice(&0x7FFF_FFFF_0000_0000u64.to_le_bytes());
    seeds.push(("b9_exr_corrupt_chunk", b9));

    // B10: DNG OpcodeList1 out-of-line overflow + truncated inline OpcodeList2 + truncated PNG.
    seeds.push((
        "b10_dng_opcode1_overflow",
        build_dng_opcode_list_tiff(
            0xC740,
            0x7FFF_FFFF,
            &0x7FFF_FFFFu32.to_be_bytes(),
            false,
            false,
        ),
    ));
    seeds.push((
        "b10_dng_opcode2_trunc_2b",
        build_dng_opcode_list_tiff(0xC741, 2, &[0, 1], false, false),
    ));
    seeds.push((
        "b10_dng_opcode3_inline_bigtiff",
        build_dng_opcode_list_tiff(0xC74E, 8, &[0, 0, 0, 1, 0, 0, 0, 0], true, true),
    ));
    seeds.push((
        "b10_png_truncated_mid_header",
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00".to_vec(),
    ));

    seeds
}
