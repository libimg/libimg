//! Public-API end-to-end conformance tests for `libimg_io::deflate` against
//! RFC 1950 (zlib), RFC 1951 (DEFLATE), RFC 1952 / ISO 3309 (CRC-32), and
//! `ResourceBudget` / bounded-output contracts.

use std::collections::BTreeSet;

use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_io::deflate::{
    Adler32, CompressionLevel, Crc32, Decompressor, DeflateError, Encoder, MAX_WINDOW_SIZE,
    adler32, compress_deflate, compress_zlib, crc32, decompress_deflate_bounded,
    decompress_zlib_bounded, decompress_zlib_into, decompress_zlib_with_budget,
};
use libimg_test::generators::SplitMix64;

/// Minimal LSB-first bitstream builder for crafting RFC 1951 test vectors.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    buf: u64,
    nbits: u32,
}

impl Bits {
    fn put(&mut self, val: u32, count: u32) {
        self.buf |= u64::from(val & ((1u64 << count) - 1) as u32) << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            self.bytes.push(self.buf as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }

    fn put_huff(&mut self, code_msb: u32, count: u32) {
        let rev = if count == 0 {
            0
        } else {
            code_msb.reverse_bits() >> (32 - count)
        };
        self.put(rev, count);
    }

    fn put_fixed_litlen(&mut self, sym: u16) {
        match sym {
            0..=143 => self.put_huff(0b0011_0000 + u32::from(sym), 8),
            144..=255 => self.put_huff(0b1_1001_0000 + u32::from(sym - 144), 9),
            256..=279 => self.put_huff(u32::from(sym - 256), 7),
            280..=287 => self.put_huff(0b1100_0000 + u32::from(sym - 280), 8),
            _ => panic!("invalid fixed litlen symbol {sym}"),
        }
    }

    fn put_fixed_dist(&mut self, code: u8) {
        self.put_huff(u32::from(code), 5);
    }

    fn align_with(&mut self, pad_bit: u32) {
        while self.nbits != 0 {
            self.put(pad_bit, 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_with(0);
        self.bytes
    }
}

fn make_zlib_header(cm: u8, cinfo: u8, fdict: bool, flevel: u8) -> [u8; 2] {
    let cmf = (cinfo << 4) | (cm & 0x0F);
    let mut flg = (flevel << 6) | (u8::from(fdict) << 5);
    let rem = ((u16::from(cmf) << 8) | u16::from(flg)) % 31;
    if rem != 0 {
        flg |= (31 - rem) as u8;
    }
    [cmf, flg]
}

fn wrap_zlib(cinfo: u8, flevel: u8, raw_deflate: &[u8], expected_plain: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw_deflate.len() + 6);
    out.extend_from_slice(&make_zlib_header(8, cinfo, false, flevel));
    out.extend_from_slice(raw_deflate);
    out.extend_from_slice(&adler32(expected_plain).to_be_bytes());
    out
}

fn canonical_codes_msb(lengths: &[u8]) -> Vec<u32> {
    let mut counts = [0u32; 16];
    for &l in lengths {
        if l > 0 {
            counts[usize::from(l)] += 1;
        }
    }
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for b in 1..=15 {
        code = (code + counts[b - 1]) << 1;
        next[b] = code;
    }
    lengths
        .iter()
        .map(|&l| {
            if l == 0 {
                0
            } else {
                let c = next[usize::from(l)];
                next[usize::from(l)] += 1;
                c
            }
        })
        .collect()
}

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Emit a dynamic block header using a flat 4-bit code-length alphabet covering `0..=15`
/// (all 16 codes of length 4 -> complete tree, `hclen = 19`).
fn write_flat_dyn_header(bits: &mut Bits, is_final: bool, lit_lens: &[u8], dist_lens: &[u8]) {
    bits.put(u32::from(is_final) | (2 << 1), 3);
    bits.put((lit_lens.len() - 257) as u32, 5);
    bits.put((dist_lens.len() - 1) as u32, 5);
    bits.put(19 - 4, 4);
    for &sym in &CL_ORDER {
        let len = if sym < 16 { 4 } else { 0 };
        bits.put(len, 3);
    }
    for &l in lit_lens.iter().chain(dist_lens.iter()) {
        assert!(l < 16);
        bits.put_huff(u32::from(l), 4);
    }
}

fn naive_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u64;
    let mut s2 = 0u64;
    for &b in data {
        s1 = (s1 + u64::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    ((s2 << 16) | s1) as u32
}

fn stream_with_window(
    input: &[u8],
    zlib: bool,
    buf_cap: usize,
    in_chunk: usize,
) -> Result<(Vec<u8>, u64), DeflateError> {
    assert!(buf_cap > MAX_WINDOW_SIZE);
    let mut dec = if zlib {
        Decompressor::new_zlib()
    } else {
        Decompressor::new_deflate()
    };
    let mut win = vec![0u8; buf_cap];
    let mut filled = 0usize;
    let mut in_pos = 0usize;
    let mut out = Vec::new();

    while !dec.is_done() {
        if filled == win.len() {
            let drop = filled - MAX_WINDOW_SIZE;
            win.copy_within(drop..filled, 0);
            filled = MAX_WINDOW_SIZE;
        }
        let end = (in_pos + in_chunk).min(input.len());
        let eof = end == input.len();
        let (consumed, produced) = dec.read(&input[in_pos..end], &mut win, filled, eof)?;
        out.extend_from_slice(&win[filled..filled + produced]);
        in_pos += consumed;
        filled += produced;
        assert!(
            consumed > 0 || produced > 0 || dec.is_done() || filled == win.len(),
            "streaming decoder stalled at in_pos={in_pos}/{}, filled={filled}/{buf_cap}",
            input.len()
        );
    }
    assert_eq!(dec.total_in(), in_pos as u64);
    assert_eq!(dec.total_out(), out.len() as u64);
    Ok((out, dec.total_in()))
}

#[test]
fn adler32_rfc_vectors_nmax_boundaries_and_streaming() {
    assert_eq!(Adler32::default().finalize(), 1);
    assert_eq!(adler32(b""), 0x0000_0001);
    assert_eq!(adler32(b"a"), 0x0062_0062);
    assert_eq!(adler32(b"abc"), 0x024D_0127);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    assert_eq!(adler32(b"123456789"), 0x091E_01DE);

    // All-0xFF across 5552 (NMAX) and 16-byte chunk boundaries checks against u32 overflow.
    for len in [
        0, 1, 15, 16, 17, 31, 32, 33, 5551, 5552, 5553, 11_103, 11_104, 11_105, 20_000,
    ] {
        let data = vec![0xFFu8; len];
        assert_eq!(adler32(&data), naive_adler32(&data), "all-0xFF len={len}");
    }

    // Drive s1 to 65520 (256 * 255 + 239 + 1 = 65520), then feed 5552 bytes of 0xFF.
    let mut prefix = vec![0xFFu8; 256];
    prefix.push(239);
    let mut full = prefix.clone();
    full.extend(std::iter::repeat_n(0xFFu8, 5552));
    let mut h = Adler32::new();
    h.update(&prefix);
    assert_eq!(h.finalize() & 0xFFFF, 65_520);
    h.update(&full[prefix.len()..]);
    assert_eq!(h.finalize(), naive_adler32(&full));

    // Streaming invariance and reset.
    let mut rng = SplitMix64::new(0xAD1E_5320);
    let sample: Vec<u8> = (0..12_345).map(|_| rng.next_u8()).collect();
    let expected = naive_adler32(&sample);
    for chunk in [1, 3, 15, 16, 17, 5551, 5552, 5553] {
        h.reset();
        assert_eq!(h.finalize(), 1);
        for part in sample.chunks(chunk) {
            h.update(part);
        }
        assert_eq!(h.finalize(), expected, "chunk={chunk}");
    }
}

#[test]
fn crc32_rfc_vectors_streaming_reset_and_combine() {
    let mut c = Crc32::default();
    assert_eq!(c.finalize(), 0);
    assert_eq!(c.amount(), 0);

    assert_eq!(crc32(b""), 0x0000_0000);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(b"hello"), 0x3610_A686);
    assert_eq!(
        crc32(b"The quick brown fox jumps over the lazy dog"),
        0x414F_A339
    );

    let mut rng = SplitMix64::new(0xC5C3_2026);
    let data: Vec<u8> = (0..10_007).map(|_| rng.next_u8()).collect();
    let expected = crc32(&data);

    for chunk in [1, 2, 3, 4, 5, 7, 16, 1024] {
        c.reset();
        assert_eq!(c.finalize(), 0);
        assert_eq!(c.amount(), 0);
        for part in data.chunks(chunk) {
            c.update(part);
        }
        assert_eq!(c.finalize(), expected, "chunk={chunk}");
        assert_eq!(c.amount(), data.len() as u64);
    }

    for split in [0, 1, 2, 3, 4, 17, 5000, data.len() - 1, data.len()] {
        let mut a = Crc32::new();
        let mut b = Crc32::new();
        a.update(&data[..split]);
        b.update(&data[split..]);
        a.combine(&b);
        assert_eq!(a.finalize(), expected, "split={split}");
        assert_eq!(a.amount(), data.len() as u64);
    }

    let mut empty_a = Crc32::new();
    empty_a.combine(&Crc32::new());
    assert_eq!(empty_a.finalize(), 0);
    assert_eq!(empty_a.amount(), 0);
}

#[test]
fn zlib_header_validation_and_cinfo_window_enforcement() {
    let empty_fixed = [0x03u8, 0x00];
    for cinfo in 0..=7 {
        for flevel in 0..=3 {
            let z = wrap_zlib(cinfo, flevel, &empty_fixed, b"");
            assert_eq!(decompress_zlib_bounded(&z, 0).unwrap(), b"");
        }
    }

    // Invalid compression methods (even with valid FCHECK).
    for cm in 0..=15 {
        if cm == 8 {
            continue;
        }
        let hdr = make_zlib_header(cm, 7, false, 2);
        assert_eq!(
            decompress_zlib_bounded(&hdr, 16),
            Err(DeflateError::InvalidHeader),
            "cm={cm}"
        );
    }

    // CINFO > 7 (even with valid FCHECK).
    for cinfo in 8..=15 {
        let hdr = make_zlib_header(8, cinfo, false, 2);
        assert_eq!(
            decompress_zlib_bounded(&hdr, 16),
            Err(DeflateError::InvalidHeader),
            "cinfo={cinfo}"
        );
    }

    // Bad FCHECK.
    let mut bad_fcheck = wrap_zlib(7, 2, &empty_fixed, b"");
    bad_fcheck[1] ^= 1;
    assert_eq!(
        decompress_zlib_bounded(&bad_fcheck, 16),
        Err(DeflateError::InvalidHeader)
    );

    // Preset dictionary (FDICT = 1) with valid FCHECK.
    let fdict = make_zlib_header(8, 7, true, 2);
    assert_eq!(
        decompress_zlib_bounded(&fdict, 16),
        Err(DeflateError::PresetDictionaryUnsupported)
    );

    // CINFO = 0 declares a 256-byte window: dist = 256 succeeds, dist = 257 fails.
    for (dist, dist_code, extra, extra_bits, ok) in [
        (256usize, 15u8, 63u32, 6u32, true), // 193 + 63 = 256
        (257usize, 16u8, 0u32, 7u32, false), // 257 + 0 = 257
    ] {
        let mut plain: Vec<u8> = (0..300).map(|i| (i & 0xFF) as u8).collect();
        let copy = [plain[300 - dist], plain[301 - dist], plain[302 - dist]];
        plain.extend_from_slice(&copy);

        let mut bits = Bits::default();
        bits.put(0b011, 3); // final fixed
        for &b in &plain[..300] {
            bits.put_fixed_litlen(u16::from(b));
        }
        bits.put_fixed_litlen(257); // len = 3
        bits.put_fixed_dist(dist_code);
        bits.put(extra, extra_bits);
        bits.put_fixed_litlen(256);
        let raw = bits.finish();
        let z = wrap_zlib(0, 0, &raw, &plain);
        if ok {
            assert_eq!(decompress_zlib_bounded(&z, 1024).unwrap(), plain);
        } else {
            assert_eq!(
                decompress_zlib_bounded(&z, 1024),
                Err(DeflateError::DistanceTooFarBack)
            );
            // Same raw stream succeeds under CINFO = 1 (512-byte window).
            let z1 = wrap_zlib(1, 0, &raw, &plain);
            assert_eq!(decompress_zlib_bounded(&z1, 1024).unwrap(), plain);
        }
    }
}

#[test]
fn stored_blocks_and_reserved_block_type() {
    // Non-zero padding bits between 3-bit stored header and byte-aligned LEN/NLEN must be ignored.
    let mut bits = Bits::default();
    bits.put(0b001, 3); // final stored
    bits.align_with(1); // 5 one-bits of padding
    let mut raw = bits.finish();
    raw.extend_from_slice(&5u16.to_le_bytes());
    raw.extend_from_slice(&(!5u16).to_le_bytes());
    raw.extend_from_slice(b"hello");
    assert_eq!(decompress_deflate_bounded(&raw, 5).unwrap(), b"hello");

    // Corrupted NLEN.
    let mut bad_nlen = raw.clone();
    bad_nlen[3] ^= 0x01;
    assert_eq!(
        decompress_deflate_bounded(&bad_nlen, 16),
        Err(DeflateError::InvalidStoredLength)
    );

    // Reserved BTYPE = 3 (both final and non-final).
    assert_eq!(
        decompress_deflate_bounded(&[0b110], 16),
        Err(DeflateError::InvalidBlockType)
    );
    assert_eq!(
        decompress_deflate_bounded(&[0b111], 16),
        Err(DeflateError::InvalidBlockType)
    );

    // Stored block boundaries 0, 1, 65535, 65536, 131071.
    for len in [0usize, 1, 65_535, 65_536, 131_071] {
        let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(131) + 7) as u8).collect();
        let z = compress_zlib(&data, CompressionLevel::None);
        assert_eq!((z[2] >> 1) & 3, 0, "expected BTYPE=0 stored block");
        let out = decompress_zlib_bounded(&z, len).unwrap();
        assert_eq!(out, data);
        assert!(out.capacity() <= len);
    }
}

#[test]
fn fixed_huffman_literals_reserved_symbols_len258_and_overlaps() {
    assert_eq!(decompress_deflate_bounded(&[0x03, 0x00], 0).unwrap(), b"");

    // All 256 literal bytes (8-bit 0..=143 and 9-bit 144..=255).
    let mut bits = Bits::default();
    bits.put(0b011, 3);
    for b in 0u16..=255 {
        bits.put_fixed_litlen(b);
    }
    bits.put_fixed_litlen(256);
    let expected: Vec<u8> = (0u16..=255).map(|b| b as u8).collect();
    assert_eq!(
        decompress_deflate_bounded(&bits.finish(), 256).unwrap(),
        expected
    );

    // Reserved literal/length symbols 286 and 287.
    for bad_sym in [286u16, 287] {
        let mut b = Bits::default();
        b.put(0b011, 3);
        b.put_fixed_litlen(bad_sym);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 64),
            Err(DeflateError::InvalidSymbol)
        );
    }

    // Reserved distance codes 30 and 31 (also padded so fast path sees >= 8 bytes).
    for bad_dist in [30u8, 31] {
        let mut b = Bits::default();
        b.put(0b011, 3);
        b.put_fixed_litlen(u16::from(b'A'));
        b.put_fixed_litlen(257);
        b.put_fixed_dist(bad_dist);
        let mut raw = b.finish();
        assert_eq!(
            decompress_deflate_bounded(&raw, 64),
            Err(DeflateError::InvalidDistance)
        );
        raw.extend_from_slice(&[0u8; 16]);
        assert_eq!(
            decompress_deflate_bounded(&raw, 1024),
            Err(DeflateError::InvalidDistance)
        );
    }

    // Both 284 + extra 31 (227 + 31 = 258) and 285 decode to length 258.
    for use_285 in [false, true] {
        let mut b = Bits::default();
        b.put(0b011, 3);
        b.put_fixed_litlen(u16::from(b'Z'));
        if use_285 {
            b.put_fixed_litlen(285);
        } else {
            b.put_fixed_litlen(284);
            b.put(31, 5);
        }
        b.put_fixed_dist(0); // dist = 1
        b.put_fixed_litlen(256);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 259).unwrap(),
            vec![b'Z'; 259]
        );
    }

    // Overlapping matches of length 258 for periods 1, 2, 3, 5, 7, 13.
    let dist_enc = [
        (1usize, 0u8, 0u32, 0u32),
        (2, 1, 0, 0),
        (3, 2, 0, 0),
        (5, 4, 0, 1),
        (7, 5, 0, 1),
        (13, 7, 0, 2),
    ];
    for (dist, dc, ex, eb) in dist_enc {
        let seed: Vec<u8> = (0..dist).map(|i| (i * 19 + 3) as u8).collect();
        let mut b = Bits::default();
        b.put(0b011, 3);
        for &s in &seed {
            b.put_fixed_litlen(u16::from(s));
        }
        b.put_fixed_litlen(285);
        b.put_fixed_dist(dc);
        if eb > 0 {
            b.put(ex, eb);
        }
        b.put_fixed_litlen(256);
        let raw = b.finish();
        let want: Vec<u8> = seed.iter().copied().cycle().take(dist + 258).collect();
        assert_eq!(decompress_deflate_bounded(&raw, 1024).unwrap(), want);
    }

    // Distance past start of output.
    let mut b = Bits::default();
    b.put(0b011, 3);
    b.put_fixed_litlen(257);
    b.put_fixed_dist(0);
    assert_eq!(
        decompress_deflate_bounded(&b.finish(), 64),
        Err(DeflateError::DistanceTooFarBack)
    );
}

#[test]
fn dynamic_huffman_edge_cases_and_invalid_trees() {
    // 1. Single-symbol litlen tree (only EOB 256, len 1) + empty dist tree.
    let mut lit = vec![0u8; 257];
    lit[256] = 1;
    let dist = [0u8; 1];
    {
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &lit, &dist);
        b.put_huff(0, 1); // EOB
        assert_eq!(decompress_deflate_bounded(&b.finish(), 0).unwrap(), b"");
    }
    {
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &lit, &dist);
        b.put_huff(1, 1); // unused code
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidSymbol)
        );
    }

    // 2. Empty distance tree: literals succeed, length symbol returns InvalidDistance immediately.
    let mut lit3 = vec![0u8; 258];
    lit3[usize::from(b'X')] = 1; // 0
    lit3[256] = 2; // 10
    lit3[257] = 2; // 11
    {
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &lit3, &[0]);
        b.put_huff(0, 1);
        b.put_huff(0, 1);
        b.put_huff(0b10, 2);
        assert_eq!(decompress_deflate_bounded(&b.finish(), 8).unwrap(), b"XX");
    }
    {
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &lit3, &[0]);
        b.put_huff(0, 1);
        b.put_huff(0b11, 2); // len 3, no distance codes exist
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 8),
            Err(DeflateError::InvalidDistance)
        );
    }

    // 3. Single-symbol distance tree (dist 0, len 1): code 0 works, unused code 1 fails.
    {
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &lit3, &[1]);
        b.put_huff(0, 1); // 'X'
        b.put_huff(0b11, 2); // len 3
        b.put_huff(0, 1); // dist 1
        b.put_huff(0b10, 2); // EOB
        assert_eq!(decompress_deflate_bounded(&b.finish(), 8).unwrap(), b"XXXX");
    }
    {
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &lit3, &[1]);
        b.put_huff(0, 1);
        b.put_huff(0b11, 2);
        b.put_huff(1, 1); // unused
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 8),
            Err(DeflateError::InvalidDistance)
        );
    }

    // 4. Missing EOB (lengths[256] == 0) despite complete tree.
    {
        let mut no_eob = vec![0u8; 257];
        no_eob[0] = 1;
        no_eob[1] = 1;
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &no_eob, &[0]);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }

    // 5. HLIT > 286 and HDIST > 30.
    for (hlit_raw, hdist_raw) in [(30u32, 0u32), (31, 0), (0, 30), (0, 31)] {
        let mut b = Bits::default();
        b.put(0b101, 3);
        b.put(hlit_raw, 5);
        b.put(hdist_raw, 5);
        b.put(0, 4);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }

    // 6. Over-subscribed and incomplete litlen/dist/codelen trees.
    {
        let mut over = vec![0u8; 257];
        over[0] = 1;
        over[1] = 1;
        over[256] = 1;
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &over, &[0]);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        let mut incomp = vec![0u8; 257];
        incomp[0] = 2;
        incomp[256] = 2;
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &incomp, &[0]);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        // Single-symbol litlen with length 2 (not 1) is invalid.
        let mut bad_single = vec![0u8; 257];
        bad_single[256] = 2;
        let mut b = Bits::default();
        write_flat_dyn_header(&mut b, true, &bad_single, &[0]);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        // Empty code-length tree (hclen = 4, all 0).
        let mut b = Bits::default();
        b.put(0b101, 3);
        b.put(0, 5);
        b.put(0, 5);
        b.put(0, 4);
        b.put(0, 12);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        // Incomplete code-length tree (single symbol of length 1).
        let mut b = Bits::default();
        b.put(0b101, 3);
        b.put(0, 5);
        b.put(0, 5);
        b.put(0, 4);
        b.put(1, 3);
        b.put(0, 9);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }

    // 7. Repeat code 16 at idx == 0, and repeat codes 16/17/18 overflowing hlit + hdist.
    // Code-length tree with symbols {0, 16, 17, 18} each length 2 (hclen = 4: [16, 17, 18, 0]).
    // Canonical order: 0 -> 00, 16 -> 01, 17 -> 10, 18 -> 11.
    let start_rle_hdr = || {
        let mut b = Bits::default();
        b.put(0b101, 3);
        b.put(0, 5); // hlit = 257
        b.put(0, 5); // hdist = 1 (total = 258)
        b.put(0, 4); // hclen = 4
        for _ in 0..4 {
            b.put(2, 3);
        }
        b
    };
    {
        let mut b = start_rle_hdr();
        b.put_huff(0b01, 2); // sym 16 at idx 0
        b.put(0, 2);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        // 138 + 138 = 276 > 258 via sym 18.
        let mut b = start_rle_hdr();
        b.put_huff(0b11, 2);
        b.put(127, 7);
        b.put_huff(0b11, 2);
        b.put(127, 7);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        // 138 + 118 = 256, then sym 17 repeat 3 -> 259 > 258.
        let mut b = start_rle_hdr();
        b.put_huff(0b11, 2);
        b.put(127, 7);
        b.put_huff(0b11, 2);
        b.put(107, 7);
        b.put_huff(0b10, 2);
        b.put(0, 3);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }
    {
        // 138 + 118 = 256, then sym 16 repeat 3 -> 259 > 258.
        let mut b = start_rle_hdr();
        b.put_huff(0b11, 2);
        b.put(127, 7);
        b.put_huff(0b11, 2);
        b.put(107, 7);
        b.put_huff(0b01, 2);
        b.put(0, 2);
        assert_eq!(
            decompress_deflate_bounded(&b.finish(), 16),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }

    // 8. Repeat code 16 crossing the hlit -> hdist boundary (RFC 1951 §3.2.7).
    // hlit = 257, hdist = 2 (total = 259).
    // lit[0..255] = 0 (138 + 117), lit[255] = 1, then repeat 1 three times ->
    // lit[256] = 1, dist[0] = 1, dist[1] = 1! Both litlen and dist are complete!
    // Code-length alphabet: {1, 16, 18, 0} each len 2 (canonical: 0->00, 1->01, 16->10, 18->11).
    {
        let mut b = Bits::default();
        b.put(0b101, 3);
        b.put(0, 5); // hlit = 257
        b.put(1, 5); // hdist = 2
        b.put(19 - 4, 4);
        for &sym in &CL_ORDER {
            let l = if matches!(sym, 0 | 1 | 16 | 18) { 2 } else { 0 };
            b.put(l, 3);
        }
        b.put_huff(0b11, 2);
        b.put(127, 7); // 138 zeros
        b.put_huff(0b11, 2);
        b.put(106, 7); // 117 zeros (total 255)
        b.put_huff(0b01, 2); // lit[255] = 1
        b.put_huff(0b10, 2); // sym 16
        b.put(0, 2); // repeat 3 -> lit[256]=1, dist[0]=1, dist[1]=1
        b.put_huff(0, 1); // literal 255
        b.put_huff(1, 1); // EOB 256
        assert_eq!(decompress_deflate_bounded(&b.finish(), 8).unwrap(), &[255]);
    }
}

#[test]
fn deep_15_bit_huffman_codes_and_encoder_length_limiting() {
    // Build a complete 16-symbol tree with depths 1, 2, 3, ..., 14, 15, 15 for BOTH
    // litlen (0..=13, 256, 257) and dist (0..=15), exercising codes past 9 bits.
    let mut lit_lens = vec![0u8; 258];
    for (i, slot) in lit_lens[..14].iter_mut().enumerate() {
        *slot = (i + 1) as u8;
    }
    lit_lens[256] = 15;
    lit_lens[257] = 15;
    let mut dist_lens = [0u8; 16];
    for (i, slot) in dist_lens[..14].iter_mut().enumerate() {
        *slot = (i + 1) as u8;
    }
    dist_lens[14] = 15; // dist base 129, 6 extra bits
    dist_lens[15] = 15; // dist base 193, 6 extra bits

    let lit_codes = canonical_codes_msb(&lit_lens);
    let dist_codes = canonical_codes_msb(&dist_lens);

    let mut plain = Vec::new();
    let mut b = Bits::default();
    write_flat_dyn_header(&mut b, true, &lit_lens, &dist_lens);
    for i in 0..300 {
        let sym = (i % 14) as u8;
        plain.push(sym);
        b.put_huff(
            lit_codes[usize::from(sym)],
            u32::from(lit_lens[usize::from(sym)]),
        );
    }
    // Emit a match using 15-bit length symbol 257 (len 3) and 15-bit dist symbol 15 (dist 193 + 5 = 198).
    let d = 198usize;
    let base = plain.len() - d;
    let copied = [plain[base], plain[base + 1], plain[base + 2]];
    plain.extend_from_slice(&copied);
    b.put_huff(lit_codes[257], 15);
    b.put_huff(dist_codes[15], 15);
    b.put(5, 6);
    // Emit 15-bit EOB.
    b.put_huff(lit_codes[256], 15);
    let raw = b.finish();

    // Whole-buffer (fast path + fallback) and 1-byte streaming (exact bit-boundary).
    assert_eq!(decompress_deflate_bounded(&raw, 1024).unwrap(), plain);
    let (streamed, consumed) = stream_with_window(&raw, false, MAX_WINDOW_SIZE + 1, 1).unwrap();
    assert_eq!(streamed, plain);
    assert_eq!(consumed, raw.len() as u64);

    // Fibonacci-like skewed literal frequencies shuffled to defeat LZ77, forcing the
    // encoder's Huffman tree past 15 bits so length-limiting executes.
    let mut fib = [1usize, 1];
    let mut skewed = Vec::new();
    for sym in 0u8..22 {
        let count = fib[0];
        skewed.extend(std::iter::repeat_n(sym, count));
        fib = [fib[1], fib[0] + fib[1]];
    }
    let mut rng = SplitMix64::new(0xF1B0_1951);
    for i in (1..skewed.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        skewed.swap(i, j);
    }
    for level in [
        CompressionLevel::Fast,
        CompressionLevel::Default,
        CompressionLevel::Best,
    ] {
        let z = compress_zlib(&skewed, level);
        assert_eq!(decompress_zlib_bounded(&z, skewed.len()).unwrap(), skewed);
    }
}

#[test]
fn mixed_multiblock_and_sliding_window_32k_plus_1() {
    // Mixed stream: stored -> fixed -> dynamic -> empty stored -> final stored.
    let mut b = Bits::default();
    // 1. Non-final stored "ABC"
    b.put(0b000, 3);
    b.align_with(0);
    b.bytes.extend_from_slice(&3u16.to_le_bytes());
    b.bytes.extend_from_slice(&(!3u16).to_le_bytes());
    b.bytes.extend_from_slice(b"ABC");
    // 2. Non-final fixed: copy "ABC" (len 3, dist 3) + 'D'
    b.put(0b010, 3);
    b.put_fixed_litlen(257);
    b.put_fixed_dist(2);
    b.put_fixed_litlen(u16::from(b'D'));
    b.put_fixed_litlen(256);
    // 3. Non-final dynamic: 'E' + EOB
    let mut lit = vec![0u8; 257];
    lit[usize::from(b'E')] = 1;
    lit[256] = 1;
    write_flat_dyn_header(&mut b, false, &lit, &[0]);
    b.put_huff(0, 1);
    b.put_huff(1, 1);
    // 4. Non-final empty stored
    b.put(0b000, 3);
    b.align_with(1);
    b.bytes.extend_from_slice(&[0, 0, 0xFF, 0xFF]);
    // 5. Final stored "FG"
    b.put(0b001, 3);
    b.align_with(0);
    b.bytes.extend_from_slice(&2u16.to_le_bytes());
    b.bytes.extend_from_slice(&(!2u16).to_le_bytes());
    b.bytes.extend_from_slice(b"FG");
    let raw = b.finish();
    let z = wrap_zlib(7, 2, &raw, b"ABCABCDEFG");
    assert_eq!(decompress_zlib_bounded(&z, 10).unwrap(), b"ABCABCDEFG");
    let (s, n) = stream_with_window(&z, true, MAX_WINDOW_SIZE + 1, 1).unwrap();
    assert_eq!(s, b"ABCABCDEFG");
    assert_eq!(n, z.len() as u64);

    // 160 KiB with exact 32,768-byte period so back-references hit dist = 32,768
    // across a 64 KiB and a 32 KiB + 17 sliding window (splitting matches mid-copy).
    let mut rng = SplitMix64::new(0x3276_8000);
    let block: Vec<u8> = (0..MAX_WINDOW_SIZE).map(|_| rng.next_u8()).collect();
    let data: Vec<u8> = block
        .iter()
        .copied()
        .cycle()
        .take(5 * MAX_WINDOW_SIZE)
        .collect();
    let z = compress_zlib(&data, CompressionLevel::Default);
    assert!(
        z.len() < 2 * MAX_WINDOW_SIZE,
        "expected 32 KiB matches, got {}",
        z.len()
    );
    for (cap, chunk) in [
        (2 * MAX_WINDOW_SIZE, 4096),
        (MAX_WINDOW_SIZE + 17, 13),
        (MAX_WINDOW_SIZE + 1, 65_536),
    ] {
        let (out, consumed) = stream_with_window(&z, true, cap, chunk).unwrap();
        assert_eq!(out, data, "cap={cap} chunk={chunk}");
        assert_eq!(consumed, z.len() as u64);
    }
}

#[test]
fn bounded_into_budget_and_api_contracts() {
    let payload = b"bounded decompression contract payload 0123456789!".repeat(8);
    for level in [
        CompressionLevel::None,
        CompressionLevel::Fast,
        CompressionLevel::Default,
        CompressionLevel::Best,
    ] {
        let z = compress_zlib(&payload, level);
        let d = compress_deflate(&payload, level);

        assert_eq!(
            decompress_zlib_bounded(&z, 0),
            Err(DeflateError::OutputTooLarge)
        );
        assert_eq!(
            decompress_zlib_bounded(&z, payload.len() - 1),
            Err(DeflateError::OutputTooLarge)
        );
        let exact = decompress_zlib_bounded(&z, payload.len()).unwrap();
        assert_eq!(exact, payload);
        assert!(exact.capacity() <= payload.len());
        assert_eq!(
            decompress_deflate_bounded(&d, payload.len()).unwrap(),
            payload
        );
        assert_eq!(
            decompress_deflate_bounded(&d, payload.len() - 1),
            Err(DeflateError::OutputTooLarge)
        );

        // Corrupt Adler-32 is still caught at exact max_output.
        let mut bad = z.clone();
        *bad.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            decompress_zlib_bounded(&bad, payload.len()),
            Err(DeflateError::ChecksumMismatch)
        );

        // Truncated right before trailer at exact max_output is UnexpectedEof, not OutputTooLarge.
        assert_eq!(
            decompress_zlib_bounded(&z[..z.len() - 1], payload.len()),
            Err(DeflateError::UnexpectedEof)
        );

        // decompress_zlib_into: exact, larger (shorter stream), smaller, corrupt.
        let mut buf = vec![0u8; payload.len()];
        assert_eq!(decompress_zlib_into(&z, &mut buf).unwrap(), payload.len());
        assert_eq!(buf, payload);
        let mut bigger = vec![0xAAu8; payload.len() + 10];
        assert_eq!(
            decompress_zlib_into(&z, &mut bigger).unwrap(),
            payload.len()
        );
        assert_eq!(&bigger[..payload.len()], &payload[..]);
        let mut smaller = vec![0u8; payload.len() - 1];
        assert_eq!(
            decompress_zlib_into(&z, &mut smaller),
            Err(DeflateError::OutputTooLarge)
        );
        assert_eq!(
            decompress_zlib_into(&bad, &mut buf),
            Err(DeflateError::ChecksumMismatch)
        );
    }

    // InvalidOutputPosition & has_pending_output.
    let z_small = compress_zlib(b"aaaaaaaaaa", CompressionLevel::Fast);
    let mut dec = Decompressor::default();
    assert_eq!(
        dec.read(&z_small, &mut [0u8; 4], 5, false),
        Err(DeflateError::InvalidOutputPosition)
    );
    let (c0, p0) = dec.read(&z_small, &mut [], 0, false).unwrap();
    assert_eq!(p0, 0);
    assert!(dec.has_pending_output());
    let mut out = [0u8; 10];
    let (c1, p1) = dec.read(&z_small[c0..], &mut out[..2], 0, false).unwrap();
    assert_eq!(p1, 2);
    assert!(dec.has_pending_output());
    let (c2, p2) = dec.read(&z_small[c0 + c1..], &mut out, 2, true).unwrap();
    assert_eq!(p2, 8);
    assert!(dec.is_done());
    assert!(!dec.has_pending_output());
    assert_eq!(c0 + c1 + c2, z_small.len());
    assert_eq!(&out, b"aaaaaaaaaa");
    assert!(!dec.needs_output());

    // Stored-block output stall sets needs_output() even though whole unused bytes are pushed back.
    let z_stored = compress_zlib(b"stored-payload", CompressionLevel::None);
    let mut sdec = Decompressor::new_zlib();
    let mut sout = [0u8; 14];
    let (sc0, sp0) = sdec.read(&z_stored, &mut sout[..6], 0, false).unwrap();
    assert_eq!(sp0, 6);
    assert!(sdec.needs_output());
    assert!(!sdec.has_pending_output());
    let (sc1, sp1) = sdec.read(&z_stored[sc0..], &mut sout, 6, true).unwrap();
    assert_eq!(sp1, 8);
    assert!(sdec.is_done());
    assert!(!sdec.needs_output());
    assert_eq!(sc0 + sc1, z_stored.len());
    assert_eq!(&sout, b"stored-payload");

    // Back-reference distance must be clamped against `total_out + (op - output_pos)`, never
    // trusting pre-existing bytes in `output[..output_pos]` (both slow and fast-path headroom).
    let mut b_dist1 = Bits::default();
    b_dist1.put(0b011, 3); // BFINAL=1, BTYPE=fixed
    b_dist1.put_fixed_litlen(257); // len=3
    b_dist1.put_fixed_dist(0); // dist=1
    b_dist1.put_fixed_litlen(256); // EOB
    let dist1_short = b_dist1.finish();
    let mut dist1_padded = dist1_short.clone();
    dist1_padded.extend_from_slice(&[0u8; 32]);
    let mut small_buf = [0xAAu8; 32];
    assert_eq!(
        Decompressor::new_deflate().read(&dist1_short, &mut small_buf, 16, true),
        Err(DeflateError::DistanceTooFarBack)
    );
    let mut big_buf = [0xAAu8; 512];
    assert_eq!(
        Decompressor::new_deflate().read(&dist1_padded, &mut big_buf, 16, true),
        Err(DeflateError::DistanceTooFarBack)
    );
    // After emitting 1 literal at output_pos=16, dist=1 succeeds while dist=2 fails.
    for (dist_code, expect_ok) in [(0u8, true), (1u8, false)] {
        let mut b = Bits::default();
        b.put(0b011, 3);
        b.put_fixed_litlen(u16::from(b'Z'));
        b.put_fixed_litlen(257); // len=3
        b.put_fixed_dist(dist_code);
        b.put_fixed_litlen(256);
        let mut stream = b.finish();
        for pad in [0usize, 32] {
            stream.resize(stream.len() + pad, 0);
            let mut buf = vec![0xBBu8; if pad == 0 { 32 } else { 512 }];
            let res = Decompressor::new_deflate().read(&stream, &mut buf, 16, true);
            if expect_ok {
                let (_, produced) = res.unwrap();
                assert_eq!(produced, 4);
                assert_eq!(&buf[16..20], b"ZZZZ");
            } else {
                assert_eq!(res, Err(DeflateError::DistanceTooFarBack));
            }
        }
    }

    // ResourceBudget enforcement.
    let zeros_128k = vec![0u8; 128 * 1024];
    let z_zeros = compress_zlib(&zeros_128k, CompressionLevel::Default);
    let tight_live = ResourceBudget {
        max_live_bytes: 1000,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decompress_zlib_with_budget(&z_zeros, 1 << 20, &tight_live),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let tight_total = ResourceBudget {
        max_total_bytes: 1000,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decompress_zlib_with_budget(&z_zeros, 1 << 20, &tight_total),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TotalBytes,
            ..
        })
    ));
    assert!(matches!(
        decompress_zlib_with_budget(&z_zeros, 500, &ResourceBudget::default()),
        Err(ImgError::MalformedContainer { .. })
    ));
    let tight_ratio = ResourceBudget {
        max_decompressed_ratio: 10,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decompress_zlib_with_budget(&z_zeros, 1 << 20, &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    // Trailing padding cannot disguise the ratio bomb.
    let mut padded = z_zeros;
    padded.resize(64 * 1024, 0x55);
    assert!(matches!(
        decompress_zlib_with_budget(&padded, 1 << 20, &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    // Small (<= 64 KiB) stream passes ratio floor.
    let z_small_zeros = compress_zlib(&vec![0u8; 4096], CompressionLevel::Default);
    assert_eq!(
        decompress_zlib_with_budget(&z_small_zeros, 4096, &tight_ratio)
            .unwrap()
            .len(),
        4096
    );
    // Corrupt stream maps to MalformedContainer.
    assert!(matches!(
        decompress_zlib_with_budget(b"\xff\xff", 64, &ResourceBudget::default()),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Encoder take_output, output, total_in, reset.
    let mut enc = Encoder::new_zlib(CompressionLevel::Default);
    enc.write(b"first stream ignored after reset");
    assert_eq!(enc.total_in(), 32);
    enc.reset();
    assert_eq!(enc.total_in(), 0);
    assert_eq!(enc.output().len(), 2);
    enc.write(b"part-one-");
    enc.flush_sync();
    let mut assembled = enc.take_output();
    assert!(enc.output().is_empty());
    enc.write(b"part-two");
    assert_eq!(enc.total_in(), 17);
    assembled.extend_from_slice(&enc.finish());
    assert_eq!(
        decompress_zlib_bounded(&assembled, 64).unwrap(),
        b"part-one-part-two"
    );

    // Cross-check against libimg-test's flate2 helper.
    let oracle_z = libimg_test::containers::zlib_compress(&payload);
    assert_eq!(
        decompress_zlib_bounded(&oracle_z, payload.len()).unwrap(),
        payload
    );

    // All DeflateError variants have distinct, non-empty Display strings and implement Error.
    let all = [
        DeflateError::InvalidHeader,
        DeflateError::PresetDictionaryUnsupported,
        DeflateError::InvalidBlockType,
        DeflateError::InvalidStoredLength,
        DeflateError::InvalidHuffmanTree,
        DeflateError::InvalidSymbol,
        DeflateError::InvalidDistance,
        DeflateError::DistanceTooFarBack,
        DeflateError::ChecksumMismatch,
        DeflateError::UnexpectedEof,
        DeflateError::OutputTooLarge,
        DeflateError::InvalidOutputPosition,
    ];
    let mut seen = BTreeSet::new();
    for err in all {
        let e: &dyn std::error::Error = &err;
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert_eq!(msg, err.as_str());
        assert!(seen.insert(msg), "duplicate error message for {err:?}");
    }
}

#[test]
fn adler32_and_crc32_simd_and_batch_boundaries_match_reference() {
    fn ref_adler32(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (1u32, 0u32);
        for &b in data {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        (s2 << 16) | s1
    }
    fn ref_crc32(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    (c >> 1) ^ 0xEDB8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    }

    let mut rng = SplitMix64::new(0xC0DE_1950);
    let mut rand_buf = vec![0u8; 11_105];
    for b in &mut rand_buf {
        *b = rng.next_u64() as u8;
    }
    let ff_buf = vec![0xFFu8; 11_105];
    let mut lens: Vec<usize> = (0..=400).collect();
    lens.extend([735, 736, 737, 5_551, 5_552, 5_553, 11_104, 11_105]);

    for &len in &lens {
        for data in [&rand_buf[..len], &ff_buf[..len]] {
            let ea = ref_adler32(data);
            assert_eq!(adler32(data), ea, "adler len={len}");
            for simd in [false, true] {
                let mut h = Adler32::new();
                let mid = len / 3;
                h.update_with_simd(&data[..mid], simd);
                h.update_with_simd(&data[mid..], simd);
                assert_eq!(h.finalize(), ea, "adler simd={simd} len={len}");
            }

            let ec = ref_crc32(data);
            assert_eq!(crc32(data), ec, "crc len={len}");
            for simd in [false, true] {
                let mid = len / 3;
                let mut c1 = Crc32::new();
                let mut c2 = Crc32::new();
                c1.update_with_simd(&data[..mid], simd);
                c2.update_with_simd(&data[mid..], simd);
                let mut combined = c1;
                combined.combine(&c2);
                assert_eq!(combined.finalize(), ec, "crc combine simd={simd} len={len}");
                c1.update_with_simd(&data[mid..], simd);
                assert_eq!(c1.finalize(), ec, "crc stream simd={simd} len={len}");
            }
        }
    }
}

#[test]
fn decompressor_compact_fast_transition_and_simd_reset_parity() {
    let mut rng = SplitMix64::new(0xDEF1_A7E2);

    // Build payloads covering: tiny (< 1024 B compressed, compact loop), RLE dist 1..=32 + 32768,
    // skewed low-entropy literals (2- and 3-literal 12-bit fusion), and high-entropy (> 1024 B).
    let mut rle = Vec::new();
    for dist in 1usize..=32 {
        let pat: Vec<u8> = (0..dist).map(|i| (i * 17 + dist) as u8).collect();
        for _ in 0..(300 / dist + 2) {
            rle.extend_from_slice(&pat);
        }
    }
    let mut far = vec![0u8; MAX_WINDOW_SIZE];
    for b in &mut far {
        *b = (rng.next_u64() & 0x3F) as u8;
    }
    let copy_head = far[..512].to_vec();
    far.extend_from_slice(&copy_head);

    let mut skewed = Vec::with_capacity(24_000);
    for _ in 0..24_000 {
        let r = rng.next_u64() & 0xFF;
        skewed.push(if r < 140 {
            0
        } else if r < 200 {
            1
        } else if r < 230 {
            2
        } else {
            r as u8
        });
    }
    let tiny = b"compact-loop-payload-".repeat(16);

    let mut dec = Decompressor::new_zlib().with_simd_enabled(true);
    assert_eq!(dec.simd_enabled(), cfg!(feature = "simd"));

    for (name, payload) in [
        ("tiny", tiny.as_slice()),
        ("rle", rle.as_slice()),
        ("far", far.as_slice()),
        ("skewed", skewed.as_slice()),
    ] {
        let z = compress_zlib(payload, CompressionLevel::Default);
        for simd in [false, true] {
            dec.set_simd_enabled(simd);
            for &chunk_sz in &[1usize, 32, 256, 512, z.len().max(1)] {
                dec.reset();
                assert_eq!(dec.simd_enabled(), cfg!(feature = "simd") && simd);
                let mut out = vec![0u8; payload.len() + 512];
                let (mut ip, mut op) = (0usize, 0usize);
                while !dec.is_done() {
                    let end = (ip + chunk_sz).min(z.len());
                    let eof = end == z.len();
                    let (used, prod) = dec
                        .read(&z[ip..end], &mut out, op, eof)
                        .unwrap_or_else(|e| panic!("{name} simd={simd} chunk={chunk_sz}: {e}"));
                    assert!(used > 0 || prod > 0 || dec.is_done());
                    ip += used;
                    op += prod;
                }
                assert_eq!(ip, z.len(), "{name} simd={simd} chunk={chunk_sz} consumed");
                assert_eq!(&out[..op], payload, "{name} simd={simd} chunk={chunk_sz}");
            }

            // Flipping the trailing Adler-32 byte must fail with ChecksumMismatch.
            let mut bad = z.clone();
            *bad.last_mut().unwrap() ^= 1;
            dec.reset();
            let mut out = vec![0u8; payload.len() + 512];
            assert_eq!(
                dec.read(&bad, &mut out, 0, true),
                Err(DeflateError::ChecksumMismatch),
                "{name} simd={simd} bad adler"
            );
        }
    }

    // Malformed BTYPE=3 and fixed-Huffman distance > out.len() rejected on both paths.
    for simd in [false, true] {
        let mut raw = Decompressor::new_deflate().with_simd_enabled(simd);
        let mut out = vec![0u8; 1024];
        assert_eq!(
            raw.read(&[0b111, 0, 0, 0, 0, 0, 0, 0, 0], &mut out, 0, true),
            Err(DeflateError::InvalidBlockType)
        );
        // BFINAL=1, BTYPE=1 (fixed), sym 257 (7-bit code 0000001 -> reversed 0b100_0000), dist 0
        // (5-bit 00000 -> distance 1 > op 0), padded with > 8 bytes to enter the fast/compact loop.
        let mut b = Bits::default();
        b.put(1, 1);
        b.put(1, 2);
        b.put(0b100_0000, 7);
        b.put(0, 5);
        b.put(0, 7);
        let mut stream = b.finish();
        for pad in [16usize, 1200] {
            stream.resize(pad, 0);
            raw.reset();
            assert_eq!(
                raw.read(&stream, &mut out, 0, true),
                Err(DeflateError::DistanceTooFarBack),
                "simd={simd} pad={pad}"
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn write_zeros_and_sampled_histogram_edge_cases() {
    // 1. `write_zeros` across split boundaries (257..=261, 516..=518), 63/64 threshold,
    //    inline RLE absorption (<= 4096), flush-back (> 4096), `flush_sync`, and `reset`.
    let runs = [
        0usize, 1, 2, 3, 63, 64, 257, 258, 259, 260, 261, 516, 517, 518, 2048,
    ];
    for level in [
        CompressionLevel::None,
        CompressionLevel::Fast,
        CompressionLevel::Default,
        CompressionLevel::Best,
    ] {
        let mut enc = Encoder::new_zlib(level);
        enc.write(b"discard-me");
        enc.write_zeros(128);
        enc.reset();

        let mut expected = Vec::new();
        for (i, &n) in runs.iter().enumerate() {
            let tag = [(i as u8) % 3];
            enc.write(&tag);
            expected.extend_from_slice(&tag);
            enc.write_zeros(n);
            expected.resize(expected.len() + n, 0);
            if i == 7 {
                let row: Vec<u8> = (0..1000)
                    .map(|k| if k % 64 < 4 { 0x5A } else { 0xCC })
                    .collect();
                enc.write(&row);
                expected.extend_from_slice(&row);
            }
            if i == 10 {
                enc.flush_sync();
                let big: Vec<u8> = (0..5000).map(|k| ((k * 37 + 11) & 0xFF) as u8).collect();
                enc.write(&big);
                expected.extend_from_slice(&big);
            }
        }
        assert_eq!(enc.total_in(), expected.len() as u64);
        let z = enc.finish();
        let dec = decompress_zlib_bounded(&z, expected.len()).unwrap();
        assert_eq!(dec, expected, "level={level:?}");
    }

    // 2. Single `write_zeros` crossing the 2 MiB `ZERO_BLOCK_MAX_RAW` boundary.
    let big_n = 2_100_003usize;
    let mut enc = Encoder::new_zlib(CompressionLevel::Fast);
    enc.write(&[2]);
    enc.write_zeros(big_n);
    enc.write(&[0x7E]);
    assert_eq!(enc.total_in(), (big_n + 2) as u64);
    let z_big = enc.finish();
    assert!(
        z_big.len() < 4096,
        "expected tight RLE, got {}",
        z_big.len()
    );
    let dec_big = decompress_zlib_bounded(&z_big, big_n + 2).unwrap();
    assert_eq!(dec_big.len(), big_n + 2);
    assert_eq!(dec_big[0], 2);
    assert_eq!(dec_big[big_n + 1], 0x7E);
    assert!(dec_big[1..=big_n].iter().all(|&b| b == 0));

    // 3. Adversarial stride-7 payload: every sampled byte (`i % 7 == 0`) is 0x00 while all other
    //    bytes are uniform pseudo-random `1..=255`. Must roll back cleanly to a stored block.
    let mut adv = vec![0u8; 65_535];
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    for (i, b) in adv.iter_mut().enumerate() {
        if i % 7 != 0 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *b = 1 + ((state >> 32) % 255) as u8;
        }
    }
    let z_adv = compress_zlib(&adv, CompressionLevel::Fast);
    assert!(
        z_adv.len() <= adv.len() + 11,
        "sampled block must not expand past stored: {} > {}",
        z_adv.len(),
        adv.len() + 11
    );
    assert_eq!(decompress_zlib_bounded(&z_adv, adv.len()).unwrap(), adv);

    // 4. Transition from > 64 KiB noise (RLE-first + `discard_window`) into repeating text.
    let mut mixed = adv.clone();
    let pat = b"0123456789abcdef-repeating-structured-block-payload-xyz!";
    while mixed.len() < 160_000 {
        mixed.extend_from_slice(pat);
    }
    let z_mix = compress_zlib(&mixed, CompressionLevel::Fast);
    assert_eq!(decompress_zlib_bounded(&z_mix, mixed.len()).unwrap(), mixed);
    assert!(
        z_mix.len() < 100_000,
        "expected repeating tail to compress after noise, got {}",
        z_mix.len()
    );
}
