#![cfg(all(feature = "png", feature = "psd"))]

//! Public-API end-to-end differential oracle tests for `libimg_io::deflate`
//! against `flate2` and `fdeflate`, plus PSD/PSB Deflate and PNG `iCCP` /
//! `zTXt` / `iTXt` codec integration round-trips.

use std::io::{Read, Write};
use std::sync::Arc;

use flate2::read::{DeflateDecoder as FlateDeflateDec, ZlibDecoder as FlateZlibDec};
use flate2::write::{DeflateEncoder as FlateDeflateEnc, ZlibEncoder as FlateZlibEnc};
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use libimg_codec::{decode_png, decode_psd, encode_png};
use libimg_core::{BudgetKind, ImageSpec, ImgError, PixelFormat, ResourceBudget};
use libimg_io::deflate::{
    CompressionLevel, Crc32, Decompressor, DeflateError, Encoder, MAX_WINDOW_SIZE, adler32,
    compress_deflate, compress_zlib, crc32, decompress_deflate_bounded, decompress_zlib_bounded,
};
use libimg_test::containers::png_chunk_crc;
use libimg_test::fuzz::mutate_bytes;
use libimg_test::generators::SplitMix64;

fn flate_zlib_enc(data: &[u8], level: Compression) -> Vec<u8> {
    let mut enc = FlateZlibEnc::new(Vec::new(), level);
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn flate_zlib_dec(data: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    FlateZlibDec::new(data).read_to_end(&mut out)?;
    Ok(out)
}

fn flate_deflate_enc(data: &[u8], level: Compression) -> Vec<u8> {
    let mut enc = FlateDeflateEnc::new(Vec::new(), level);
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn flate_deflate_dec(data: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    FlateDeflateDec::new(data).read_to_end(&mut out)?;
    Ok(out)
}

fn decode_chunked(
    input: &[u8],
    zlib: bool,
    in_chunk: usize,
    out_step: usize,
) -> Result<(Vec<u8>, u64), DeflateError> {
    let mut dec = if zlib {
        Decompressor::new_zlib()
    } else {
        Decompressor::new_deflate()
    };
    let mut out = Vec::new();
    let mut out_len = 0usize;
    let mut in_pos = 0usize;
    while !dec.is_done() {
        if out.len() == out_len {
            out.resize(out_len + out_step, 0);
        }
        let end = (in_pos + in_chunk).min(input.len());
        let eof = end == input.len();
        let (consumed, produced) = dec.read(&input[in_pos..end], &mut out, out_len, eof)?;
        in_pos += consumed;
        out_len += produced;
        assert!(
            consumed > 0 || produced > 0 || dec.is_done() || out_len == out.len(),
            "stalled: in_pos={in_pos}/{} out_len={out_len}/{}",
            input.len(),
            out.len()
        );
    }
    out.truncate(out_len);
    assert_eq!(dec.total_in(), in_pos as u64);
    assert_eq!(dec.total_out(), out.len() as u64);
    Ok((out, dec.total_in()))
}

fn decode_hex(hex: &str) -> Vec<u8> {
    let (pairs, rem) = hex.as_bytes().as_chunks::<2>();
    assert!(rem.is_empty());
    pairs
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn assert_bidirectional_roundtrip(data: &[u8], levels: &[CompressionLevel]) {
    for &lvl in levels {
        let z = compress_zlib(data, lvl);
        assert_eq!(decompress_zlib_bounded(&z, data.len()).unwrap(), data);
        assert_eq!(flate_zlib_dec(&z).unwrap(), data, "flate2 zlib lvl={lvl:?}");
        assert_eq!(
            fdeflate::decompress_to_vec(&z).unwrap(),
            data,
            "fdeflate zlib lvl={lvl:?}"
        );

        let d = compress_deflate(data, lvl);
        assert_eq!(decompress_deflate_bounded(&d, data.len()).unwrap(), data);
        assert_eq!(
            flate_deflate_dec(&d).unwrap(),
            data,
            "flate2 deflate lvl={lvl:?}"
        );
    }

    let fz = fdeflate::compress_to_vec(data);
    assert_eq!(decompress_zlib_bounded(&fz, data.len()).unwrap(), data);
}

#[test]
fn flate2_and_fdeflate_basic_constant_and_random_roundtrips() {
    let all_levels = [
        CompressionLevel::None,
        CompressionLevel::Fast,
        CompressionLevel::Default,
        CompressionLevel::Best,
    ];
    // Empty, 1-byte, fdeflate `it_works`, and fdeflate `constant`.
    assert_bidirectional_roundtrip(b"", &all_levels);
    assert_bidirectional_roundtrip(&[0x00], &all_levels);
    assert_bidirectional_roundtrip(&[0xFF], &all_levels);
    assert_bidirectional_roundtrip(b"Hello world!", &all_levels);
    assert_bidirectional_roundtrip(&[0u8; 50], &all_levels);
    assert_bidirectional_roundtrip(&vec![5u8; 2048], &all_levels);
    assert_bidirectional_roundtrip(&vec![128u8; 2048], &all_levels);
    assert_bidirectional_roundtrip(&vec![254u8; 2048], &all_levels);

    // flate2 `roundtrip`: 200 variable-length prefixes of a 1024-byte random block.
    let mut rng = SplitMix64::new(0xF1A7_E201);
    let seed: Vec<u8> = (0..1024).map(|_| rng.next_u8()).collect();
    let mut real = Vec::new();
    let mut z_enc = Encoder::new_zlib(CompressionLevel::Default);
    let mut d_enc = Encoder::new_deflate(CompressionLevel::Default);
    for _ in 0..200 {
        let n = (rng.next_u64() as usize) % seed.len();
        real.extend_from_slice(&seed[..n]);
        z_enc.write(&seed[..n]);
        d_enc.write(&seed[..n]);
    }
    let z = z_enc.finish();
    let d = d_enc.finish();
    assert_eq!(flate_zlib_dec(&z).unwrap(), real);
    assert_eq!(fdeflate::decompress_to_vec(&z).unwrap(), real);
    assert_eq!(decompress_zlib_bounded(&z, real.len()).unwrap(), real);
    assert_eq!(flate_deflate_dec(&d).unwrap(), real);
    assert_eq!(decompress_deflate_bounded(&d, real.len()).unwrap(), real);

    // Every flate2 compression level 0..=9 decoded by libimg.
    for lvl in 0..=9 {
        let fz = flate_zlib_enc(&real, Compression::new(lvl));
        assert_eq!(
            decompress_zlib_bounded(&fz, real.len()).unwrap(),
            real,
            "flate2 zlib level {lvl}"
        );
        let fd = flate_deflate_enc(&real, Compression::new(lvl));
        assert_eq!(
            decompress_deflate_bounded(&fd, real.len()).unwrap(),
            real,
            "flate2 deflate level {lvl}"
        );
    }

    // fdeflate `random`: 10 x 50,000 bytes mod 5 (deterministic).
    for _ in 0..10 {
        let data: Vec<u8> = (0..50_000).map(|_| rng.next_u8() % 5).collect();
        for lvl in [0, 1, 6, 9] {
            let fz = flate_zlib_enc(&data, Compression::new(lvl));
            assert_eq!(decompress_zlib_bounded(&fz, data.len()).unwrap(), data);
        }
        assert_bidirectional_roundtrip(&data, &[CompressionLevel::Fast, CompressionLevel::Default]);
    }
}

#[test]
fn multi_mib_payloads_and_compression_levels_effective() {
    let mut rng = SplitMix64::new(0x1024_2048);

    // 1 MiB incompressible random (flate2 `roundtrip2`/`roundtrip3`).
    let rand_1m: Vec<u8> = (0..(1024 * 1024)).map(|_| rng.next_u8()).collect();
    let max_stored_overhead = rand_1m.len() + 6 + 5 * rand_1m.len().div_ceil(65_535);
    for lvl in [
        CompressionLevel::None,
        CompressionLevel::Fast,
        CompressionLevel::Default,
    ] {
        let z = compress_zlib(&rand_1m, lvl);
        assert!(
            z.len() <= max_stored_overhead,
            "incompressible bloat lvl={lvl:?}: {} > {max_stored_overhead}",
            z.len()
        );
        assert_eq!(flate_zlib_dec(&z).unwrap(), rand_1m);
        assert_eq!(decompress_zlib_bounded(&z, rand_1m.len()).unwrap(), rand_1m);
    }
    let fz_rand = flate_zlib_enc(&rand_1m, Compression::default());
    assert_eq!(
        decompress_zlib_bounded(&fz_rand, rand_1m.len()).unwrap(),
        rand_1m
    );

    // 2 MiB mixed payload (zeros + structured ramp + periodic text + random).
    let mut mixed = Vec::with_capacity(2 * 1024 * 1024);
    mixed.extend(std::iter::repeat_n(0u8, 512 * 1024));
    mixed.extend((0..(512 * 1024)).map(|i| ((i / 3) ^ (i >> 9)) as u8));
    let phrase = b"libimg clean-room RFC 1950/1951 DEFLATE streaming conformance vector! ";
    mixed.extend(phrase.iter().copied().cycle().take(512 * 1024));
    mixed.extend((0..(512 * 1024)).map(|_| rng.next_u8()));
    assert_bidirectional_roundtrip(
        &mixed,
        &[
            CompressionLevel::None,
            CompressionLevel::Fast,
            CompressionLevel::Default,
        ],
    );
    for lvl in [0, 1, 6, 9] {
        let fz = flate_zlib_enc(&mixed, Compression::new(lvl));
        assert_eq!(decompress_zlib_bounded(&fz, mixed.len()).unwrap(), mixed);
    }

    // Compression levels are effective (flate2 `capabilities::compression_levels_are_effective`).
    let mut text = Vec::with_capacity(128 * 1024);
    while text.len() < 128 * 1024 {
        let idx = (rng.next_u64() as usize) % 64;
        let line = format!(
            "row-{idx:02}: alpha=0x{:02x} beta=repeat-pattern-xyz\n",
            idx * 3
        );
        text.extend_from_slice(line.as_bytes());
    }
    let z_none = compress_zlib(&text, CompressionLevel::None);
    let z_fast = compress_zlib(&text, CompressionLevel::Fast);
    let z_def = compress_zlib(&text, CompressionLevel::Default);
    let z_best = compress_zlib(&text, CompressionLevel::Best);
    assert!(z_none.len() > text.len());
    assert!(z_fast.len() < z_none.len() / 2);
    assert!(z_def.len() <= z_fast.len());
    assert!(z_best.len() <= z_def.len());
    for z in [&z_none, &z_fast, &z_def, &z_best] {
        assert_eq!(flate_zlib_dec(z).unwrap(), text);
        assert_eq!(fdeflate::decompress_to_vec(z).unwrap(), text);
        assert_eq!(decompress_zlib_bounded(z, text.len()).unwrap(), text);
    }
}

#[test]
fn total_in_trailing_extra_data_and_reset() {
    let mut rng = SplitMix64::new(0x707A_1100);
    let data: Vec<u8> = (0..20_000).map(|_| rng.next_u8() % 19).collect();
    let junk: Vec<u8> = (0..4096).map(|_| rng.next_u8()).collect();

    for (zlib, encoded) in [
        (true, flate_zlib_enc(&data, Compression::none())),
        (true, flate_zlib_enc(&data, Compression::fast())),
        (true, flate_zlib_enc(&data, Compression::default())),
        (false, flate_deflate_enc(&data, Compression::none())),
        (false, flate_deflate_enc(&data, Compression::fast())),
        (false, flate_deflate_enc(&data, Compression::default())),
        (true, compress_zlib(&data, CompressionLevel::Default)),
        (false, compress_deflate(&data, CompressionLevel::Default)),
    ] {
        let exact_len = encoded.len();
        let mut padded = encoded;
        padded.extend_from_slice(&junk);
        for in_chunk in [1, 3, 7, 64, padded.len()] {
            let (out, consumed) = decode_chunked(&padded, zlib, in_chunk, 257).unwrap();
            assert_eq!(out, data);
            assert_eq!(
                consumed, exact_len as u64,
                "zlib={zlib} in_chunk={in_chunk}: over-consumed trailing bytes"
            );
        }
    }

    // Reset after complete, incomplete, corrupt, and mid-stream states.
    let z = flate_zlib_enc(&data, Compression::default());
    let mut dec = Decompressor::new_zlib();
    let mut out = vec![0u8; data.len()];

    let (c, p) = dec.read(&z, &mut out, 0, true).unwrap();
    assert!(dec.is_done());
    assert_eq!((c, p), (z.len(), data.len()));
    assert_eq!(out, data);
    // Repeated read after finish is a no-op.
    assert_eq!(dec.read(&junk, &mut out, p, true).unwrap(), (0, 0));

    // Reset after incomplete stream.
    dec.reset();
    assert!(!dec.is_done());
    assert_eq!(dec.total_in(), 0);
    assert_eq!(dec.total_out(), 0);
    assert_eq!(
        dec.read(&z[..1], &mut out, 0, true),
        Err(DeflateError::UnexpectedEof)
    );

    // Reset after corrupt stream.
    dec.reset();
    let bad: Vec<u8> = (0u8..255).cycle().take(1024).collect();
    assert!(dec.read(&bad, &mut out, 0, true).is_err());

    // Reset after mid-stream partial output (with pending bytes).
    dec.reset();
    let _ = dec.read(&z, &mut out[..10], 0, false).unwrap();
    assert!(!dec.is_done());

    // Fresh decode after all resets matches identically.
    dec.reset();
    out.fill(0);
    let (c2, p2) = dec.read(&z, &mut out, 0, true).unwrap();
    assert!(dec.is_done());
    assert_eq!((c2, p2), (z.len(), data.len()));
    assert_eq!(out, data);
}

#[test]
fn rejects_every_incomplete_prefix_and_empty_reads() {
    let msg = b"Lorem ipsum dolor sit amet, consectetur adipiscing elit.";
    for (zlib, stream) in [
        (true, flate_zlib_enc(msg, Compression::none())),
        (true, flate_zlib_enc(msg, Compression::fast())),
        (true, flate_zlib_enc(msg, Compression::default())),
        (false, flate_deflate_enc(msg, Compression::none())),
        (false, flate_deflate_enc(msg, Compression::default())),
        (true, compress_zlib(msg, CompressionLevel::Default)),
        (false, compress_deflate(msg, CompressionLevel::Default)),
    ] {
        // Every strict prefix 0..len must fail with UnexpectedEof (and succeed without error
        // while end_of_input == false).
        for end in 0..stream.len() {
            let prefix = &stream[..end];
            let res = if zlib {
                decompress_zlib_bounded(prefix, 1024)
            } else {
                decompress_deflate_bounded(prefix, 1024)
            };
            assert_eq!(
                res,
                Err(DeflateError::UnexpectedEof),
                "zlib={zlib} end={end}/{}",
                stream.len()
            );

            let mut dec = if zlib {
                Decompressor::new_zlib()
            } else {
                Decompressor::new_deflate()
            };
            let mut out = vec![0u8; 1024];
            let (c, p) = dec.read(prefix, &mut out, 0, false).unwrap();
            assert!(!dec.is_done());
            assert_eq!(c, prefix.len());
            assert_eq!(&out[..p], &msg[..p]);
            assert_eq!(
                dec.read(&[], &mut out, p, true),
                Err(DeflateError::UnexpectedEof)
            );
        }

        // Empty-output reads interleaved before and during decoding (flate2 `empty-read.rs`).
        let mut dec = if zlib {
            Decompressor::new_zlib()
        } else {
            Decompressor::new_deflate()
        };
        let mut out = vec![0u8; msg.len()];
        let mut ip = 0usize;
        let mut op = 0usize;
        while !dec.is_done() {
            let (c0, p0) = dec.read(&stream[ip..], &mut out[..op], op, false).unwrap();
            assert_eq!(p0, 0);
            ip += c0;
            let (c1, p1) = dec.read(&stream[ip..], &mut out[..op], op, false).unwrap();
            assert_eq!(p1, 0);
            ip += c1;
            if dec.is_done() {
                break;
            }
            let cap = (op + 7).min(msg.len());
            let (c2, p2) = dec.read(&stream[ip..], &mut out[..cap], op, true).unwrap();
            ip += c2;
            op += p2;
        }
        assert_eq!(ip, stream.len());
        assert_eq!(&out[..op], msg);
    }
}

#[test]
fn early_flush_and_sync_flush_parity() {
    // flate2 `tests/early-flush.rs::decoder_flush_drains_pending_output_after_a_short_chunk`.
    let input: Vec<u8> = (0..65_537).map(|i| (i / 263 % 251) as u8).collect();
    let mut fenc = FlateDeflateEnc::new(Vec::new(), Compression::default());
    fenc.write_all(&input).unwrap();
    fenc.flush().unwrap();
    let flushed_stream = fenc.get_ref();

    let mut out = vec![0u8; input.len()];
    for end in 0..=flushed_stream.len() {
        let mut dec = Decompressor::new_deflate();
        let mut op = 0usize;
        for chunk in flushed_stream[..end].chunks(256) {
            let (c, p) = dec.read(chunk, &mut out, op, false).unwrap();
            assert_eq!(c, chunk.len());
            op += p;
        }
        let (c2, p2) = dec.read(&[], &mut out, op, false).unwrap();
        assert_eq!((c2, p2), (0, 0), "prefix {end}");
        assert_eq!(&out[..op], &input[..op], "prefix {end}");
    }

    // flate2 `tests/early-flush.rs::flush_drains_all_input_without_finishing` (cross-oracle).
    for zlib in [false, true] {
        for len in [0, 32_763, 32_768, 32_769, 65_531, 65_536, 65_537, 131_072] {
            for level in [CompressionLevel::None, CompressionLevel::Default] {
                let zeros = vec![0u8; len];
                let mut enc = if zlib {
                    Encoder::new_zlib(level)
                } else {
                    Encoder::new_deflate(level)
                };
                let mut dec = if zlib {
                    Decompressor::new_zlib()
                } else {
                    Decompressor::new_deflate()
                };
                let mut dec_out = vec![0u8; 2 * len];
                let mut consumed = 0usize;
                let mut produced = 0usize;

                for round in 1..=2 {
                    enc.write(&zeros);
                    enc.flush_sync();
                    enc.flush_sync();
                    let slice = &enc.output()[consumed..];
                    let (c, p) = dec.read(slice, &mut dec_out, produced, false).unwrap();
                    assert_eq!(c, slice.len());
                    consumed += c;
                    produced += p;
                    assert_eq!(produced, round * len);
                    assert!(dec_out[..produced].iter().all(|&b| b == 0));
                }

                let full = enc.finish();
                let (c, p) = dec
                    .read(&full[consumed..], &mut dec_out, produced, true)
                    .unwrap();
                assert_eq!(consumed + c, full.len());
                assert_eq!(produced + p, 2 * len);
                assert!(dec.is_done());

                let oracle = if zlib {
                    flate_zlib_dec(&full).unwrap()
                } else {
                    flate_deflate_dec(&full).unwrap()
                };
                assert_eq!(oracle.len(), 2 * len);
                assert!(oracle.iter().all(|&b| b == 0));
            }
        }
    }
}

#[test]
fn fdeflate_checksum_zero_length_and_chunking_sensitivity() {
    // Corrupt Adler-32: every single bit flip in the 4-byte trailer.
    let input = b"Hello world!";
    let compressed = fdeflate::compress_to_vec(input);
    for off in (compressed.len() - 4)..compressed.len() {
        for bit in 0..8 {
            let mut bad = compressed.clone();
            bad[off] ^= 1 << bit;
            assert_eq!(
                decompress_zlib_bounded(&bad, 1024),
                Err(DeflateError::ChecksumMismatch)
            );
            assert!(matches!(
                fdeflate::decompress_to_vec(&bad),
                Err(fdeflate::DecompressionError::WrongChecksum)
            ));
        }
    }

    // fdeflate `checksum_after_eof`: final checksum byte arrives with 0 remaining output space.
    for z in [
        &compressed,
        &compress_zlib(input, CompressionLevel::Default),
    ] {
        let mut dec = Decompressor::new_zlib();
        let mut out = vec![0u8; 1024];
        let (c1, p1) = dec.read(&z[..z.len() - 1], &mut out, 0, false).unwrap();
        assert_eq!(p1, input.len());
        assert_eq!(c1, z.len() - 1);
        assert!(!dec.is_done());

        let (c2, p2) = dec.read(&z[c1..], &mut out[..p1], p1, true).unwrap();
        assert!(dec.is_done());
        assert_eq!((c2, p2), (1, 0));
        assert_eq!(&out[..input.len()], input);
    }

    // fdeflate `zero_length`: 10 spliced empty stored blocks decoded into `&mut []`.
    for base in [
        fdeflate::compress_to_vec(b""),
        compress_zlib(b"", CompressionLevel::Default),
    ] {
        let mut spliced = base;
        for _ in 0..10 {
            spliced.splice(2..2, [0u8, 0, 0, 0xFF, 0xFF]);
        }
        for eof in [true, false] {
            let mut dec = Decompressor::new_zlib();
            let (c, p) = dec.read(&spliced, &mut [], 0, eof).unwrap();
            assert!(dec.is_done());
            assert_eq!((c, p), (spliced.len(), 0));
        }
    }

    // fdeflate `input-chunking-sensitivity-example{1,2,3}.zz` (MIT/Apache-2.0 regression vectors).
    let ex1 = decode_hex(
        "78daecbd779415d5d6eefd9b553b7484ee069a9c73ce39a324c9490424239845515010c580a8783083822822202828024a101010090292730e0d74d374ce7bef9adf1fab1bf7b9de733eeff19cf7bedf77efffffff1fc2e2ff87bdff0cb3a2dcd67fe1dfa89aa173374d139a9c7306c99241721245044104092219548282a20411050445250992949c44c939e79c333434341de838e7acf17ea86e9dfb78d63aeeb5f6dee77ff6f53e1fb89ad9d535eb79ea0923dce3beb501de99c2d8e56aff5c5c5cfffffffffff60000fd9b39a3",
    );
    let mut ex1_fixed_adler = ex1.clone();
    let ex1_len = ex1_fixed_adler.len();
    ex1_fixed_adler[ex1_len - 4..].copy_from_slice(&751_299u32.to_be_bytes());
    let ex1_oracle = flate_zlib_dec(&ex1_fixed_adler).unwrap();
    assert_eq!(ex1_oracle.len(), 281);

    let ex2 = decode_hex(
        "5809ecc8210a00000010b8010100001a007f7a07ff7f0000008104000030005b020000ffffff00c2c2",
    );
    let ex3 = decode_hex(
        "5809ed40c8210a8f0004c5c5c5000000000000000000000000000000000000000000000000030001000000000000ffffffff",
    );

    for chunk in [1, 2, 3, 7, 13, 64, 512] {
        // Raw DEFLATE body of ex1 succeeds with exact 281 bytes, adler 751299, 4 unused trailer bytes.
        let (raw_out, raw_in) = decode_chunked(&ex1[2..], false, chunk, 19).unwrap();
        assert_eq!(raw_out, ex1_oracle);
        assert_eq!(adler32(&raw_out), 751_299);
        assert_eq!(raw_in, (ex1.len() - 6) as u64);

        // Original ex1 has a mismatched Adler-32 trailer; repaired ex1 succeeds in zlib mode.
        assert_eq!(
            decode_chunked(&ex1, true, chunk, 19),
            Err(DeflateError::ChecksumMismatch)
        );
        let (z_out, z_in) = decode_chunked(&ex1_fixed_adler, true, chunk, 19).unwrap();
        assert_eq!(z_out, ex1_oracle);
        assert_eq!(z_in, ex1_fixed_adler.len() as u64);

        // ex2 and ex3 both lack EOB symbol 256.
        assert_eq!(
            decode_chunked(&ex2, true, chunk, 19),
            Err(DeflateError::InvalidHuffmanTree)
        );
        assert_eq!(
            decode_chunked(&ex3, true, chunk, 19),
            Err(DeflateError::InvalidHuffmanTree)
        );
    }

    // Arbitrary input x output chunk matrix across stored, fixed, and dynamic streams.
    let mut rng = SplitMix64::new(0xC400_1234);
    let sample: Vec<u8> = (0..4099).map(|_| rng.next_u8() % 11).collect();
    for stream in [
        flate_zlib_enc(&sample, Compression::none()),
        flate_zlib_enc(b"short fixed block payload!", Compression::fast()),
        flate_zlib_enc(&sample, Compression::best()),
        fdeflate::compress_to_vec(&sample),
    ] {
        let want = flate_zlib_dec(&stream).unwrap();
        for in_chunk in [1, 2, 3, 7, 8, 15, 63, 257, 4096] {
            for out_step in [1, 3, 17, 257, 4096] {
                let (got, consumed) = decode_chunked(&stream, true, in_chunk, out_step).unwrap();
                assert_eq!(got, want, "in={in_chunk} out={out_step}");
                assert_eq!(consumed, stream.len() as u64);
            }
        }
    }
}

#[test]
fn window_bits_checksum_oracles_and_deterministic_fuzz_diff() {
    // Zlib window sizes wbits = 8..=15 (CINFO = 0..=7, 256 B..=32 KiB) via flate2 raw Compress.
    let mut rng = SplitMix64::new(0x9150_2026);
    let data: Vec<u8> = (0..32_768)
        .map(|i| ((i % 97) as u8) ^ (rng.next_u8() & 3))
        .collect();
    for wbits in 8u8..=15 {
        let wsize = 1usize << wbits;
        let slice = &data[..wsize];
        let mut comp = Compress::new(Compression::default(), false);
        let mut raw = vec![0u8; slice.len() + 1024];
        let mut ip = 0usize;
        let mut op = 0usize;
        loop {
            let before_in = comp.total_in();
            let before_out = comp.total_out();
            let status = comp
                .compress(&slice[ip..], &mut raw[op..], FlushCompress::Finish)
                .unwrap();
            ip += (comp.total_in() - before_in) as usize;
            op += (comp.total_out() - before_out) as usize;
            if status == Status::StreamEnd {
                break;
            }
            if op == raw.len() {
                raw.resize(raw.len() * 2, 0);
            }
        }
        raw.truncate(op);
        let cmf = ((wbits - 8) << 4) | 8;
        let mut flg = 2u8 << 6;
        let rem = ((u16::from(cmf) << 8) | u16::from(flg)) % 31;
        if rem != 0 {
            flg |= (31 - rem) as u8;
        }
        let mut z = Vec::with_capacity(raw.len() + 6);
        z.extend_from_slice(&[cmf, flg]);
        z.extend_from_slice(&raw);
        z.extend_from_slice(&adler32(slice).to_be_bytes());
        assert_eq!(flate_zlib_dec(&z).unwrap(), slice, "oracle wbits={wbits}");
        assert_eq!(
            decompress_zlib_bounded(&z, slice.len()).unwrap(),
            slice,
            "wbits={wbits}"
        );
    }

    // CRC-32 vs flate2::Crc (and png_chunk_crc / crc32fast) + Adler-32 vs flate2 zlib trailer.
    for i in 0..100 {
        let len = match i {
            0 => 0,
            1 => 1,
            2 => 5551,
            3 => 5552,
            4 => 5553,
            5 => 11_105,
            _ => (rng.next_u64() as usize) % 8192,
        };
        let buf: Vec<u8> = (0..len).map(|_| rng.next_u8()).collect();
        let mut fc = Crc::new();
        fc.update(&buf);
        assert_eq!(crc32(&buf), fc.sum(), "crc len={len}");

        let split = if len == 0 {
            0
        } else {
            (rng.next_u64() as usize) % (len + 1)
        };
        let mut a = Crc32::new();
        let mut b = Crc32::new();
        a.update(&buf[..split]);
        b.update(&buf[split..]);
        a.combine(&b);
        assert_eq!(a.finalize(), fc.sum());
        assert_eq!(a.amount(), u64::from(fc.amount()));

        let chunk = png_chunk_crc(b"tEXt", &buf);
        let chunk_crc = u32::from_be_bytes(chunk[chunk.len() - 4..].try_into().unwrap());
        assert_eq!(crc32(&chunk[4..chunk.len() - 4]), chunk_crc);

        let fz = flate_zlib_enc(&buf, Compression::none());
        let trailer = u32::from_be_bytes(fz[fz.len() - 4..].try_into().unwrap());
        assert_eq!(adler32(&buf), trailer, "adler len={len}");
    }

    // 140 varied-alphabet valid round-trips.
    for alpha in [1u16, 2, 3, 5, 16, 64, 256] {
        for _ in 0..20 {
            let len = (rng.next_u64() as usize) % 24_000;
            let buf: Vec<u8> = (0..len)
                .map(|_| (rng.next_u64() % u64::from(alpha)) as u8)
                .collect();
            let lvl = match rng.next_u64() % 4 {
                0 => CompressionLevel::None,
                1 => CompressionLevel::Fast,
                2 => CompressionLevel::Default,
                _ => CompressionLevel::Best,
            };
            let z = compress_zlib(&buf, lvl);
            assert_eq!(flate_zlib_dec(&z).unwrap(), buf);
            assert_eq!(fdeflate::decompress_to_vec(&z).unwrap(), buf);
            let fz = flate_zlib_enc(&buf, Compression::new((rng.next_u64() % 10) as u32));
            assert_eq!(decompress_zlib_bounded(&fz, len).unwrap(), buf);
        }
    }

    // 400 mutated/corrupted streams: zero panics, bounded output, agreement whenever both succeed.
    let base_z = flate_zlib_enc(&data[..2048], Compression::default());
    for seed in 0u64..400 {
        let mutated = mutate_bytes(&base_z, seed, if seed % 2 == 0 { 2 } else { 0 });
        let ours = decompress_zlib_bounded(&mutated, 64 * 1024);
        if seed < 64 && ours != Err(DeflateError::OutputTooLarge) {
            let bytewise = decode_chunked(&mutated, true, 1, 31).map(|(v, _)| v);
            assert_eq!(
                bytewise, ours,
                "chunking sensitivity on mutated seed={seed}"
            );
        }
        if let Ok(ref out) = ours {
            assert!(out.len() <= 64 * 1024);
            let mut oracle = Vec::new();
            if FlateZlibDec::new(mutated.as_slice())
                .take(64 * 1024 + 1)
                .read_to_end(&mut oracle)
                .is_ok()
            {
                assert_eq!(out, &oracle, "seed={seed}");
            }
        }
    }
}

struct PsdHdr {
    version: u16,
    width: u32,
    height: u32,
    channels: u16,
    depth: u16,
    mode: u16,
    compression: u16,
}

fn build_psd(hdr: &PsdHdr, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"8BPS");
    out.extend_from_slice(&hdr.version.to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    out.extend_from_slice(&hdr.channels.to_be_bytes());
    out.extend_from_slice(&hdr.height.to_be_bytes());
    out.extend_from_slice(&hdr.width.to_be_bytes());
    out.extend_from_slice(&hdr.depth.to_be_bytes());
    out.extend_from_slice(&hdr.mode.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // color mode data
    out.extend_from_slice(&0u32.to_be_bytes()); // image resources
    if hdr.version == 2 {
        out.extend_from_slice(&0u64.to_be_bytes()); // layer/mask
    } else {
        out.extend_from_slice(&0u32.to_be_bytes());
    }
    out.extend_from_slice(&hdr.compression.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn psd_deflate_cross_oracle_and_error_matrix() {
    let budget = ResourceBudget {
        max_width: 200_000,
        ..ResourceBudget::default()
    };

    // 1. > 128 KiB PSB Gray8 crossing multiple 32 KiB / 64 KiB window slides (period 32,768).
    let mut rng = SplitMix64::new(0x95D0_2026);
    let period: Vec<u8> = (0..MAX_WINDOW_SIZE).map(|_| rng.next_u8()).collect();
    let gray: Vec<u8> = period.iter().copied().cycle().take(150_000).collect();
    let psb_gray = PsdHdr {
        version: 2,
        width: 150_000,
        height: 1,
        channels: 1,
        depth: 8,
        mode: 1,
        compression: 2,
    };
    for z in [
        compress_zlib(&gray, CompressionLevel::None),
        compress_zlib(&gray, CompressionLevel::Fast),
        compress_zlib(&gray, CompressionLevel::Default),
        flate_zlib_enc(&gray, Compression::best()),
        fdeflate::compress_to_vec(&gray),
    ] {
        let psd = build_psd(&psb_gray, &z);
        let dec = decode_psd(&psd, &budget).unwrap();
        assert_eq!(dec.data, gray);
    }

    // 2. PSD RGB8 ZIP with horizontal prediction (compression = 3), 32x16.
    let (w, h) = (32usize, 16usize);
    let mut interleaved = vec![0u8; w * h * 3];
    let mut planar_pred = Vec::with_capacity(w * h * 3);
    for c in 0..3 {
        for y in 0..h {
            let mut prev = 0u8;
            for x in 0..w {
                let v = ((x * 7 + y * 13 + c * 53) & 0xFF) as u8;
                interleaved[(y * w + x) * 3 + c] = v;
                planar_pred.push(v.wrapping_sub(prev));
                prev = v;
            }
        }
    }
    let psd_rgb_pred = PsdHdr {
        version: 1,
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: 8,
        mode: 3,
        compression: 3,
    };
    for z in [
        compress_zlib(&planar_pred, CompressionLevel::Default),
        flate_zlib_enc(&planar_pred, Compression::default()),
        fdeflate::compress_to_vec(&planar_pred),
    ] {
        let psd = build_psd(&psd_rgb_pred, &z);
        let dec = decode_psd(&psd, &budget).unwrap();
        assert_eq!(dec.data, interleaved);
    }

    // 3. PSD Gray16 ZIP (compression = 2), big-endian samples.
    let psd_gray16 = PsdHdr {
        version: 1,
        width: 8,
        height: 8,
        channels: 1,
        depth: 16,
        mode: 1,
        compression: 2,
    };
    let samples: Vec<u16> = (0..64).map(|i| i * 1009 + 7).collect();
    let be_bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_be_bytes()).collect();
    let ne_bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
    let z16 = compress_zlib(&be_bytes, CompressionLevel::Best);
    let dec16 = decode_psd(&build_psd(&psd_gray16, &z16), &budget).unwrap();
    assert_eq!(dec16.data, ne_bytes);

    // 4. Errors: corrupt Adler-32, truncated, +1 byte, -1 byte.
    let mut bad_adler = z16.clone();
    *bad_adler.last_mut().unwrap() ^= 0x80;
    assert!(decode_psd(&build_psd(&psd_gray16, &bad_adler), &budget).is_err());
    assert!(decode_psd(&build_psd(&psd_gray16, &z16[..z16.len() - 1]), &budget).is_err());
    let mut plus1 = be_bytes.clone();
    plus1.push(0);
    assert!(
        decode_psd(
            &build_psd(&psd_gray16, &compress_zlib(&plus1, CompressionLevel::Fast)),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_psd(
            &build_psd(
                &psd_gray16,
                &compress_zlib(&be_bytes[..be_bytes.len() - 1], CompressionLevel::Fast)
            ),
            &budget
        )
        .is_err()
    );
}

fn build_png_chunk_inhouse(ctype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let sum = crc32(&out[4..]);
    out.extend_from_slice(&sum.to_be_bytes());
    out
}

fn inject_after_ihdr(png: &[u8], chunk: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(png.len() + chunk.len());
    out.extend_from_slice(&png[..33]);
    out.extend_from_slice(chunk);
    out.extend_from_slice(&png[33..]);
    out
}

#[test]
fn png_iccp_and_ztxt_itxt_roundtrips_and_caps() {
    let spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
    let px: Vec<u8> = (0..16).map(|i| i * 15 + 1).collect();
    let base = encode_png(&spec, &px).unwrap();
    let budget = ResourceBudget::default();

    // iCCP across <128, 128, 512, 64 KiB, and >64 KiB (70,000 B) from all 3 encoders.
    for len in [32usize, 128, 512, 65_536, 70_000] {
        let mut icc: Vec<u8> = (0..len).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
        if len >= 128 {
            icc[..4].copy_from_slice(&(len as u32).to_be_bytes());
        }
        for z in [
            compress_zlib(&icc, CompressionLevel::None),
            compress_zlib(&icc, CompressionLevel::Fast),
            compress_zlib(&icc, CompressionLevel::Default),
            compress_zlib(&icc, CompressionLevel::Best),
            flate_zlib_enc(&icc, Compression::default()),
            fdeflate::compress_to_vec(&icc),
        ] {
            let mut payload = b"prof\0\0".to_vec();
            payload.extend_from_slice(&z);
            let chunk = build_png_chunk_inhouse(b"iCCP", &payload);
            assert_eq!(chunk, png_chunk_crc(b"iCCP", &payload));
            let png = inject_after_ihdr(&base, &chunk);
            let dec = decode_png(&png, &budget).unwrap();
            assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
            assert_eq!(dec.data, px);
        }
    }

    // Exact max_metadata_bytes succeeds; corrupt Adler-32 at exact cap fails; +1 byte fails.
    let mut icc_exact = vec![0x42u8; 512];
    icc_exact[..4].copy_from_slice(&512u32.to_be_bytes());
    let z_exact = compress_zlib(&icc_exact, CompressionLevel::Default);
    let mut p_exact = b"p\0\0".to_vec();
    p_exact.extend_from_slice(&z_exact);
    let png_exact = inject_after_ihdr(&base, &build_png_chunk_inhouse(b"iCCP", &p_exact));
    let cap_512 = ResourceBudget {
        max_metadata_bytes: 512,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_png(&png_exact, &cap_512)
            .unwrap()
            .spec
            .color
            .icc_profile
            .as_deref(),
        Some(icc_exact.as_slice())
    );
    let mut p_bad = p_exact.clone();
    *p_bad.last_mut().unwrap() ^= 0x01;
    let png_bad = inject_after_ihdr(&base, &build_png_chunk_inhouse(b"iCCP", &p_bad));
    assert!(matches!(
        decode_png(&png_bad, &cap_512),
        Err(ImgError::MalformedContainer { .. })
    ));
    let cap_511 = ResourceBudget {
        max_metadata_bytes: 511,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_png(&png_exact, &cap_511),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Under-declared iCCP of 513 bytes with declared=128 hits exact max_meta=512 bound.
    let mut icc_513 = vec![0x42u8; 513];
    icc_513[..4].copy_from_slice(&128u32.to_be_bytes());
    let mut p_513 = b"p\0\0".to_vec();
    p_513.extend_from_slice(&compress_zlib(&icc_513, CompressionLevel::Default));
    let png_513 = inject_after_ihdr(&base, &build_png_chunk_inhouse(b"iCCP", &p_513));
    assert!(matches!(
        decode_png(&png_513, &cap_512),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // encode_png -> decode_png iCCP round-trip.
    let mut spec_icc = spec;
    spec_icc.color.icc_profile = Some(Arc::from(icc_exact.as_slice()));
    let encoded_icc = encode_png(&spec_icc, &px).unwrap();
    assert_eq!(
        decode_png(&encoded_icc, &budget)
            .unwrap()
            .spec
            .color
            .icc_profile
            .as_deref(),
        Some(icc_exact.as_slice())
    );

    // PNG zTXt (keyword\0 + method 0 + zlib) and iTXt (keyword\0 + flag 1 + method 0 +
    // lang\0 + translated\0 + zlib) payload round-trips + CRC parity + decode_png handling
    // (note: decode_png currently ignores text chunks via set_ignore_text_chunk(true)).
    let latin1_text = b"Clean-room PNG zTXt metadata payload! ".repeat(20);
    let z_latin1 = compress_zlib(&latin1_text, CompressionLevel::Default);
    let mut ztxt_payload = b"Comment\0\0".to_vec();
    ztxt_payload.extend_from_slice(&z_latin1);
    let ztxt_chunk = build_png_chunk_inhouse(b"zTXt", &ztxt_payload);
    assert_eq!(ztxt_chunk, png_chunk_crc(b"zTXt", &ztxt_payload));
    assert_eq!(flate_zlib_dec(&ztxt_payload[9..]).unwrap(), latin1_text);
    assert_eq!(
        decompress_zlib_bounded(&ztxt_payload[9..], latin1_text.len()).unwrap(),
        latin1_text
    );
    assert_eq!(
        decompress_zlib_bounded(&ztxt_payload[9..], latin1_text.len() - 1),
        Err(DeflateError::OutputTooLarge)
    );

    let utf8_text = "Clean-room PNG iTXt — 日本語 / café / λ! ".repeat(20);
    let z_utf8 = flate_zlib_enc(utf8_text.as_bytes(), Compression::default());
    let mut itxt_payload = b"Description\0\x01\x00en\0Desc\0".to_vec();
    let itxt_hdr_len = itxt_payload.len();
    itxt_payload.extend_from_slice(&z_utf8);
    let itxt_chunk = build_png_chunk_inhouse(b"iTXt", &itxt_payload);
    assert_eq!(itxt_chunk, png_chunk_crc(b"iTXt", &itxt_payload));
    assert_eq!(
        decompress_zlib_bounded(&itxt_payload[itxt_hdr_len..], utf8_text.len()).unwrap(),
        utf8_text.as_bytes()
    );

    let with_text = inject_after_ihdr(&inject_after_ihdr(&base, &ztxt_chunk), &itxt_chunk);
    assert_eq!(decode_png(&with_text, &budget).unwrap().data, px);

    let tiny_meta = ResourceBudget {
        max_metadata_bytes: 16,
        ..ResourceBudget::default()
    };
    assert!(decode_png(&with_text, &tiny_meta).is_err());
}
