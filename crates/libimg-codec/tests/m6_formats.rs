#![cfg(all(feature = "farbfeld", feature = "dds", feature = "psd"))]
#![forbid(unsafe_code)]

//! Comprehensive unit, conformance, streaming, and adversarial (`B1–B10`) tests for
//! M6 clean-room codecs: farbfeld, DDS (DX9/DX10, BC1–BC5, BC7 modes 0–7), and
//! flattened PSD/PSB (Raw, PackBits RLE, ZIP, ZIP with horizontal prediction).

use std::fs;
use std::io::{self, Cursor, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use libimg_codec::preflight::{
    PREFLIGHT_HEADER_WINDOW, check_container_prefix_preflight, check_container_preflight,
};
use libimg_codec::stream::{RowDecoder, open_stream_decoder};
use libimg_codec::{
    CodecFormat, ContainerKind, decode_auto, decode_dds, decode_farbfeld, decode_psd, encode_dds,
    encode_farbfeld, encode_format, register_builtin_codecs,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, CodecOrigin, CodecRegistry, ColorInfo,
    ImageSpec, ImgError, Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier,
    TransferFn,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn u16_slice_to_ne(samples: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_ne_bytes());
    }
    out
}

fn f32_slice_to_ne(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        out.extend_from_slice(&s.to_ne_bytes());
    }
    out
}

fn f32_slice_to_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn u16_slice_to_le(samples: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

struct ChunkedEintrReader<'a> {
    data: &'a [u8],
    pos: usize,
    chunk: usize,
    calls: usize,
}

impl Read for ChunkedEintrReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.calls.is_multiple_of(3) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "synthetic EINTR",
            ));
        }
        let rem = &self.data[self.pos..];
        let n = rem.len().min(buf.len()).min(self.chunk);
        buf[..n].copy_from_slice(&rem[..n]);
        self.pos += n;
        Ok(n)
    }
}

struct DdsDx9Spec {
    width: u32,
    height: u32,
    flags: u32,
    pitch: u32,
    depth: u32,
    mips: u32,
    pf_flags: u32,
    fourcc: [u8; 4],
    bits: u32,
    masks: [u32; 4],
    caps2: u32,
}

impl DdsDx9Spec {
    fn uncompressed(width: u32, height: u32, pf_flags: u32, bits: u32, masks: [u32; 4]) -> Self {
        Self {
            width,
            height,
            flags: 0x100F,
            pitch: width * (bits / 8),
            depth: 0,
            mips: 1,
            pf_flags,
            fourcc: [0; 4],
            bits,
            masks,
            caps2: 0,
        }
    }

    fn fourcc(width: u32, height: u32, fourcc: [u8; 4], linear_size: u32) -> Self {
        Self {
            width,
            height,
            flags: 0x8_1007,
            pitch: linear_size,
            depth: 0,
            mips: 1,
            pf_flags: 0x4,
            fourcc,
            bits: 0,
            masks: [0; 4],
            caps2: 0,
        }
    }

    fn build(&self, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + payload.len());
        out.extend_from_slice(b"DDS ");
        for v in [
            124u32,
            self.flags,
            self.height,
            self.width,
            self.pitch,
            self.depth,
            self.mips,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&[0u8; 44]);
        out.extend_from_slice(&32u32.to_le_bytes());
        out.extend_from_slice(&self.pf_flags.to_le_bytes());
        out.extend_from_slice(&self.fourcc);
        out.extend_from_slice(&self.bits.to_le_bytes());
        for m in self.masks {
            out.extend_from_slice(&m.to_le_bytes());
        }
        for v in [0x1000u32, self.caps2, 0, 0, 0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(out.len(), 128);
        out.extend_from_slice(payload);
        out
    }
}

struct DdsDx10Spec {
    base: DdsDx9Spec,
    dxgi: u32,
    dim: u32,
    misc: u32,
    array_size: u32,
    misc2: u32,
}

impl DdsDx10Spec {
    fn new(width: u32, height: u32, dxgi: u32) -> Self {
        let mut base = DdsDx9Spec::fourcc(width, height, *b"DX10", 0);
        base.flags = 0x1007;
        Self {
            base,
            dxgi,
            dim: 3,
            misc: 0,
            array_size: 1,
            misc2: 1,
        }
    }

    fn build(&self, payload: &[u8]) -> Vec<u8> {
        let mut out = self.base.build(&[]);
        for v in [self.dxgi, self.dim, self.misc, self.array_size, self.misc2] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(out.len(), 148);
        out.extend_from_slice(payload);
        out
    }
}

struct BitWriter128 {
    bits: u128,
    pos: u32,
}

impl BitWriter128 {
    fn new() -> Self {
        Self { bits: 0, pos: 0 }
    }

    fn write(&mut self, val: u8, count: u32) {
        if count == 0 {
            return;
        }
        assert!(count <= 8 && self.pos + count <= 128);
        assert!(u128::from(val) < (1u128 << count), "val {val} >= 2^{count}");
        self.bits |= u128::from(val) << self.pos;
        self.pos += count;
    }

    fn finish(self) -> [u8; 16] {
        assert_eq!(self.pos, 128, "BC7 block must be exactly 128 bits");
        self.bits.to_le_bytes()
    }
}

struct PsdSpec<'a> {
    version: u16,
    width: u32,
    height: u32,
    channels: u16,
    depth: u16,
    mode: u16,
    compression: u16,
    color_mode_data: &'a [u8],
    resources: &'a [u8],
    layer_mask: &'a [u8],
}

impl<'a> PsdSpec<'a> {
    fn new(width: u32, height: u32, channels: u16, depth: u16, mode: u16) -> Self {
        Self {
            version: 1,
            width,
            height,
            channels,
            depth,
            mode,
            compression: 0,
            color_mode_data: &[],
            resources: &[],
            layer_mask: &[],
        }
    }

    fn build(&self, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"8BPS");
        out.extend_from_slice(&self.version.to_be_bytes());
        out.extend_from_slice(&[0u8; 6]);
        out.extend_from_slice(&self.channels.to_be_bytes());
        out.extend_from_slice(&self.height.to_be_bytes());
        out.extend_from_slice(&self.width.to_be_bytes());
        out.extend_from_slice(&self.depth.to_be_bytes());
        out.extend_from_slice(&self.mode.to_be_bytes());
        out.extend_from_slice(&(self.color_mode_data.len() as u32).to_be_bytes());
        out.extend_from_slice(self.color_mode_data);
        out.extend_from_slice(&(self.resources.len() as u32).to_be_bytes());
        out.extend_from_slice(self.resources);
        if self.version == 2 {
            out.extend_from_slice(&(self.layer_mask.len() as u64).to_be_bytes());
        } else {
            out.extend_from_slice(&(self.layer_mask.len() as u32).to_be_bytes());
        }
        out.extend_from_slice(self.layer_mask);
        out.extend_from_slice(&self.compression.to_be_bytes());
        out.extend_from_slice(payload);
        out
    }
}

fn bim_block(res_id: u16, name: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"8BIM");
    out.extend_from_slice(&res_id.to_be_bytes());
    out.push(name.len() as u8);
    out.extend_from_slice(name);
    if !(1 + name.len()).is_multiple_of(2) {
        out.push(0);
    }
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(data);
    if !data.len().is_multiple_of(2) {
        out.push(0);
    }
    out
}

fn make_exif_orientation(tag: u16) -> Vec<u8> {
    let mut out = Vec::from(*b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00");
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    out
}

fn packbits_encode(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < row.len() {
        let mut j = i + 1;
        while j < row.len() && j - i < 128 && row[j] == row[i] {
            j += 1;
        }
        if j - i >= 2 {
            out.push((1 - (j - i) as i16) as i8 as u8);
            out.push(row[i]);
            i = j;
        } else {
            let mut k = i + 1;
            while k < row.len() && k - i < 128 && !(k + 1 < row.len() && row[k] == row[k + 1]) {
                k += 1;
            }
            out.push((k - i - 1) as u8);
            out.extend_from_slice(&row[i..k]);
            i = k;
        }
    }
    out
}

fn predict_psd_row(be_row: &[u8], depth: u16) -> Vec<u8> {
    match depth {
        8 => {
            let mut out = Vec::with_capacity(be_row.len());
            let mut prev = 0u8;
            for &b in be_row {
                out.push(b.wrapping_sub(prev));
                prev = b;
            }
            out
        }
        16 => {
            let mut out = Vec::with_capacity(be_row.len());
            let mut prev = 0u16;
            for pair in be_row.as_chunks::<2>().0 {
                let v = u16::from_be_bytes(*pair);
                out.extend_from_slice(&v.wrapping_sub(prev).to_be_bytes());
                prev = v;
            }
            out
        }
        32 => {
            let w = be_row.len() / 4;
            let mut shuffled = vec![0u8; be_row.len()];
            for x in 0..w {
                for p in 0..4 {
                    shuffled[p * w + x] = be_row[x * 4 + p];
                }
            }
            predict_psd_row(&shuffled, 8)
        }
        _ => unreachable!(),
    }
}

fn bc7_unq(raw: u8, bits: u32, p: Option<u8>) -> u8 {
    let (v, prec) = match p {
        Some(pb) => ((u16::from(raw) << 1) | u16::from(pb), bits + 1),
        None => (u16::from(raw), bits),
    };
    let s = v << (8 - prec);
    (s | (s >> prec)) as u8
}

fn bc7_lerp(e0: u8, e1: u8, w: u32) -> u8 {
    (((64 - w) * u32::from(e0) + w * u32::from(e1) + 32) >> 6) as u8
}

// ---------------------------------------------------------------------------
// Registry & CodecFormat wiring
// ---------------------------------------------------------------------------

#[test]
fn registry_and_codec_format_promotion() {
    assert_eq!(
        CodecFormat::from_id("farbfeld"),
        Some(CodecFormat::Farbfeld)
    );
    assert_eq!(CodecFormat::from_id("dds"), Some(CodecFormat::Dds));
    assert_eq!(CodecFormat::from_id("psd"), Some(CodecFormat::Psd));

    assert_eq!(
        CodecFormat::from_extension("ff"),
        Some(CodecFormat::Farbfeld)
    );
    assert_eq!(CodecFormat::from_extension("dds"), Some(CodecFormat::Dds));
    assert_eq!(CodecFormat::from_extension("psd"), Some(CodecFormat::Psd));
    assert_eq!(CodecFormat::from_extension("psb"), Some(CodecFormat::Psd));

    assert_eq!(
        CodecFormat::from_path("a/b.ff").unwrap(),
        CodecFormat::Farbfeld
    );
    assert_eq!(CodecFormat::from_path("a/b.DDS").unwrap(), CodecFormat::Dds);
    assert_eq!(CodecFormat::from_path("a/b.psb").unwrap(), CodecFormat::Psd);

    let mut reg = CodecRegistry::new();
    register_builtin_codecs(&mut reg).unwrap();

    for (id, enc, tier, streaming, depth) in [
        ("farbfeld", true, SeekTier::TierBStrip1D, true, 16),
        ("dds", true, SeekTier::TierATile2D, false, 32),
        ("psd", false, SeekTier::TierCMinusMultiPass, false, 32),
    ] {
        let info = reg
            .get(id)
            .unwrap_or_else(|| panic!("missing builtin {id}"));
        assert_eq!(info.origin, CodecOrigin::Builtin);
        assert!(info.can_decode);
        assert_eq!(info.can_encode, enc);
        assert_eq!(info.capabilities.seek_tier, tier);
        assert_eq!(info.capabilities.supports_streaming, streaming);
        assert_eq!(info.capabilities.max_bit_depth, depth);
    }
}

// ---------------------------------------------------------------------------
// Farbfeld
// ---------------------------------------------------------------------------

#[test]
fn farbfeld_roundtrip_wire_endianness_and_preflight() {
    let budget = ResourceBudget::default();
    let corner = [
        0x0000u16, 0x00FF, 0xFF00, 0x1234, 0xFFFF, 0x8001, 0x0102, 0xABCD,
    ];

    for (w, h) in [(1u32, 1u32), (3, 5), (17, 13)] {
        let count = (w * h * 4) as usize;
        let samples: Vec<u16> = (0..count)
            .map(|i| corner[i % corner.len()].wrapping_add((i as u16).wrapping_mul(0x0101)))
            .collect();
        let spec = ImageSpec::new(w, h, PixelFormat::RGBA16).unwrap();
        let ne = u16_slice_to_ne(&samples);
        let wire = encode_farbfeld(&spec, &ne).unwrap();

        assert_eq!(wire.len(), 16 + count * 2);
        assert_eq!(&wire[..8], b"farbfeld");
        assert_eq!(&wire[8..12], &w.to_be_bytes());
        assert_eq!(&wire[12..16], &h.to_be_bytes());
        for (i, &s) in samples.iter().enumerate() {
            assert_eq!(&wire[16 + 2 * i..18 + 2 * i], &s.to_be_bytes());
        }

        // Zero-pixel preflight and incomplete prefixes 8..16.
        for n in 8..16 {
            let r = check_container_prefix_preflight(&wire[..n], false, &budget).unwrap();
            assert_eq!(r.container, ContainerKind::Farbfeld);
            assert_eq!(r.width, None);
            assert_eq!(r.height, None);
            assert_eq!(r.metadata_bytes, n as u64);
        }
        let r = check_container_prefix_preflight(&wire[..16], false, &budget).unwrap();
        assert_eq!(r.container, ContainerKind::Farbfeld);
        assert_eq!((r.width, r.height), (Some(w), Some(h)));
        assert_eq!(r.metadata_bytes, 16);
        assert_eq!(r.estimated_live_bytes, u64::from(w) * u64::from(h) * 8);

        let (fmt, dec) = decode_auto(&wire, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Farbfeld);
        assert_eq!(dec.spec.format, PixelFormat::RGBA16);
        assert_eq!(dec.spec.color.transfer, TransferFn::Srgb);
        assert_eq!(dec.spec.color.alpha, AlphaMode::Straight);
        assert_eq!(dec.samples_u16().unwrap(), samples);
        assert_eq!(encode_format(&dec, CodecFormat::Farbfeld).unwrap(), wire);
    }

    let one = b"farbfeld\0\0\0\x01\0\0\0\x01\x12\x34\x56\x78\x9a\xbc\xde\xf0";
    let b15 = ResourceBudget {
        max_metadata_bytes: 15,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        check_container_preflight(one, &b15),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let b16 = ResourceBudget {
        max_metadata_bytes: 16,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_farbfeld(one, &b16).unwrap().samples_u16().unwrap(),
        vec![0x1234, 0x5678, 0x9ABC, 0xDEF0]
    );
}

#[test]
fn farbfeld_adversarial_and_encoder_rejections() {
    let budget = ResourceBudget::default();
    let valid = b"farbfeld\0\0\0\x01\0\0\0\x01\0\x01\0\x02\0\x03\0\x04";

    for n in 8..16 {
        assert!(matches!(
            decode_farbfeld(&valid[..n], &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
    assert!(matches!(
        decode_farbfeld(b"notfarbf\0\0\0\x01\0\0\0\x01\0\0\0\0\0\0\0\0", &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    for (w, h) in [(0u32, 1u32), (1, 0), (0, 0)] {
        let mut hdr = Vec::from(*b"farbfeld");
        hdr.extend_from_slice(&w.to_be_bytes());
        hdr.extend_from_slice(&h.to_be_bytes());
        assert!(decode_farbfeld(&hdr, &budget).is_err());
    }

    let max_hdr = b"farbfeld\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF";
    assert!(matches!(
        decode_farbfeld(max_hdr, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let relaxed = ResourceBudget {
        max_width: u32::MAX,
        max_height: u32::MAX,
        max_pixels: u64::MAX,
        max_live_bytes: u64::MAX,
        max_total_bytes: u64::MAX,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_farbfeld(max_hdr, &relaxed),
        Err(ImgError::IntegerOverflow { .. })
    ));

    let tight_live = ResourceBudget {
        max_live_bytes: 7,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_farbfeld(valid, &tight_live),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // Truncated by 1 byte and trailing by 1 / 100 bytes.
    assert!(matches!(
        decode_farbfeld(&valid[..valid.len() - 1], &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    for extra in [1usize, 100] {
        let mut buf = valid.to_vec();
        buf.extend(std::iter::repeat_n(0xAA, extra));
        assert!(matches!(
            decode_farbfeld(&buf, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }

    // Encoder rejections.
    let bad_formats = [
        PixelFormat::RGBA8,
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap(),
        PixelFormat::new(ChannelLayout::Rgba, SampleType::U16, BitDepth::B16, true).unwrap(),
        PixelFormat::new(ChannelLayout::Rgba, SampleType::U16, BitDepth::B10, false).unwrap(),
    ];
    for fmt in bad_formats {
        let spec = ImageSpec::new(2, 2, fmt).unwrap();
        let buf = vec![0u8; spec.buffer_bytes().unwrap()];
        assert!(matches!(
            encode_farbfeld(&spec, &buf),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    let spec = ImageSpec::new(2, 2, PixelFormat::RGBA16).unwrap();
    assert!(matches!(
        encode_farbfeld(&spec, &[0u8; 31]),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn farbfeld_streaming_decoder_bounds_and_eintr() {
    // 128 x 128 x 8 = 131_072 bytes (> 64 KiB PREFLIGHT_HEADER_WINDOW).
    let (w, h) = (128u32, 128u32);
    let samples: Vec<u16> = (0..(w * h * 4) as usize)
        .map(|i| ((i * 0x2469 + 0x1357) & 0xFFFF) as u16)
        .collect();
    let spec = ImageSpec::new(w, h, PixelFormat::RGBA16).unwrap();
    let expected = u16_slice_to_ne(&samples);
    let wire = encode_farbfeld(&spec, &expected).unwrap();
    assert!(wire.len() > PREFLIGHT_HEADER_WINDOW * 2);

    // Stream with max_live_bytes (96 KiB) strictly smaller than full frame (128 KiB)
    // and exact max_bytes_read == wire.len(), plus small chunks and EINTR.
    let stream_budget = ResourceBudget {
        max_live_bytes: 96 * 1024,
        max_bytes_read: wire.len() as u64,
        ..ResourceBudget::default()
    };
    let reader = ChunkedEintrReader {
        data: &wire,
        pos: 0,
        chunk: 733,
        calls: 0,
    };
    let mut dec = open_stream_decoder(reader, &stream_budget).unwrap();
    assert_eq!(dec.spec().width, w);
    assert_eq!(dec.spec().height, h);
    assert_eq!(dec.capabilities().seek_tier, SeekTier::TierBStrip1D);
    let row_bytes = dec.spec().row_bytes().unwrap();

    // Wrong dst length and early finish are rejected.
    assert!(dec.read_next_row(&mut vec![0u8; row_bytes - 1]).is_err());
    assert!(dec.finish().is_err());

    let mut got = Vec::with_capacity(expected.len());
    let mut row = vec![0u8; row_bytes];
    while dec.read_next_row(&mut row).unwrap() {
        got.extend_from_slice(&row);
    }
    assert!(!dec.read_next_row(&mut row).unwrap());
    dec.finish().unwrap();
    dec.finish().unwrap(); // idempotent
    assert_eq!(dec.bytes_read(), wire.len() as u64);
    assert_eq!(got, expected);

    // Trailing byte past 64 KiB rejected in finish() (and under exact max_bytes_read).
    let mut trailing = wire.clone();
    trailing.push(0x99);
    let default_budget = ResourceBudget::default();
    let mut dec = open_stream_decoder(Cursor::new(&trailing), &default_budget).unwrap();
    while dec.read_next_row(&mut row).unwrap() {}
    assert!(matches!(
        dec.finish(),
        Err(ImgError::MalformedContainer { .. })
    ));

    let mut dec = open_stream_decoder(Cursor::new(&trailing), &stream_budget).unwrap();
    let mut err_seen = false;
    loop {
        match dec.read_next_row(&mut row) {
            Ok(true) => {}
            Ok(false) => break,
            Err(_) => {
                err_seen = true;
                break;
            }
        }
    }
    assert!(err_seen || dec.finish().is_err());

    // Truncated stream past 64 KiB rejected.
    let mut dec =
        open_stream_decoder(Cursor::new(&wire[..wire.len() - 1]), &default_budget).unwrap();
    let mut failed = false;
    for _ in 0..h {
        if dec.read_next_row(&mut row).is_err() {
            failed = true;
            break;
        }
    }
    assert!(failed);
}

// ---------------------------------------------------------------------------
// DDS
// ---------------------------------------------------------------------------

#[test]
fn dds_dx9_and_dx10_uncompressed_and_encode_roundtrip() {
    let budget = ResourceBudget::default();

    // DX9 8-bit formats (2x1).
    type Dx9Case = (
        &'static str,
        u32,
        u32,
        [u32; 4],
        &'static [u8],
        PixelFormat,
        &'static [u8],
    );
    let cases_8: [Dx9Case; 8] = [
        (
            "rgb8",
            0x40,
            24,
            [0xFF, 0xFF00, 0xFF_0000, 0],
            &[1, 2, 3, 4, 5, 6],
            PixelFormat::RGB8,
            &[1, 2, 3, 4, 5, 6],
        ),
        (
            "bgr8",
            0x40,
            24,
            [0xFF_0000, 0xFF00, 0xFF, 0],
            &[3, 2, 1, 6, 5, 4],
            PixelFormat::RGB8,
            &[1, 2, 3, 4, 5, 6],
        ),
        (
            "rgba8",
            0x41,
            32,
            [0xFF, 0xFF00, 0xFF_0000, 0xFF00_0000],
            &[1, 2, 3, 4, 5, 6, 7, 8],
            PixelFormat::RGBA8,
            &[1, 2, 3, 4, 5, 6, 7, 8],
        ),
        (
            "rgbx8",
            0x40,
            32,
            [0xFF, 0xFF00, 0xFF_0000, 0],
            &[1, 2, 3, 99, 5, 6, 7, 88],
            PixelFormat::RGB8,
            &[1, 2, 3, 5, 6, 7],
        ),
        (
            "bgra8",
            0x41,
            32,
            [0xFF_0000, 0xFF00, 0xFF, 0xFF00_0000],
            &[3, 2, 1, 4, 7, 6, 5, 8],
            PixelFormat::RGBA8,
            &[1, 2, 3, 4, 5, 6, 7, 8],
        ),
        (
            "bgrx8",
            0x40,
            32,
            [0xFF_0000, 0xFF00, 0xFF, 0],
            &[3, 2, 1, 99, 7, 6, 5, 88],
            PixelFormat::RGB8,
            &[1, 2, 3, 5, 6, 7],
        ),
        (
            "l8",
            0x2_0000,
            8,
            [0xFF, 0, 0, 0],
            &[10, 200],
            PixelFormat::GRAY8,
            &[10, 200],
        ),
        (
            "a8",
            0x2,
            8,
            [0, 0, 0, 0xFF],
            &[10, 200],
            PixelFormat::RGBA8,
            &[0, 0, 0, 10, 0, 0, 0, 200],
        ),
    ];
    for (name, pf, bits, masks, raw, exp_fmt, exp) in cases_8 {
        let wire = DdsDx9Spec::uncompressed(2, 1, pf, bits, masks).build(raw);
        let dec = decode_dds(&wire, &budget).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(dec.spec.format, exp_fmt, "{name}");
        assert_eq!(dec.data, exp, "{name}");
    }

    // Padded pitch (2x2 RGB8, tight=6, pitch=8) and under-tight pitch rejection.
    let mut padded = DdsDx9Spec::uncompressed(2, 2, 0x40, 24, [0xFF, 0xFF00, 0xFF_0000, 0]);
    padded.pitch = 8;
    let dec = decode_dds(
        &padded.build(&[
            1, 2, 3, 4, 5, 6, 0xEE, 0xEE, 7, 8, 9, 10, 11, 12, 0xDD, 0xDD,
        ]),
        &budget,
    )
    .unwrap();
    assert_eq!(dec.data, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    padded.pitch = 5;
    assert!(matches!(
        decode_dds(&padded.build(&[0u8; 16]), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // DX9 float FourCCs: 111 (R16F), 113 (RGBA16F), 114 (R32F), 116 (RGBA32F).
    let f16_1 = [0x3C00u16, 0x8000];
    let dec = decode_dds(
        &DdsDx9Spec::fourcc(2, 1, 111u32.to_le_bytes(), 4).build(&u16_slice_to_le(&f16_1)),
        &budget,
    )
    .unwrap();
    assert_eq!(dec.spec.format.sample_type, SampleType::F16);
    assert_eq!(dec.spec.format.layout, ChannelLayout::Gray);
    assert_eq!(dec.data, u16_slice_to_ne(&f16_1));

    let f16_4 = [0x0000u16, 0x0001, 0x3C00, 0x7BFF];
    let dec = decode_dds(
        &DdsDx9Spec::fourcc(1, 1, 113u32.to_le_bytes(), 8).build(&u16_slice_to_le(&f16_4)),
        &budget,
    )
    .unwrap();
    assert_eq!(dec.spec.format, PixelFormat::RGBA_F16);
    assert_eq!(dec.data, u16_slice_to_ne(&f16_4));

    let f32_1 = [-0.5f32, 3.25];
    let dec = decode_dds(
        &DdsDx9Spec::fourcc(2, 1, 114u32.to_le_bytes(), 8).build(&f32_slice_to_le(&f32_1)),
        &budget,
    )
    .unwrap();
    assert_eq!(dec.samples_f32().unwrap(), f32_1);

    let f32_4 = [-1.0f32, 0.0, 2.5, 1.0];
    let dec = decode_dds(
        &DdsDx9Spec::fourcc(1, 1, 116u32.to_le_bytes(), 16).build(&f32_slice_to_le(&f32_4)),
        &budget,
    )
    .unwrap();
    assert_eq!(dec.spec.format, PixelFormat::RGBA_F32);
    assert_eq!(dec.samples_f32().unwrap(), f32_4);

    // DX10 uncompressed formats + transfer function.
    for (dxgi, raw, exp_tf, exp) in [
        (
            28u32,
            &[1u8, 2, 3, 4][..],
            TransferFn::Linear,
            &[1u8, 2, 3, 4][..],
        ),
        (29, &[1, 2, 3, 4], TransferFn::Srgb, &[1, 2, 3, 4]),
        (87, &[3, 2, 1, 4], TransferFn::Linear, &[1, 2, 3, 4]),
        (88, &[3, 2, 1, 9], TransferFn::Linear, &[1, 2, 3]),
        (91, &[3, 2, 1, 4], TransferFn::Srgb, &[1, 2, 3, 4]),
        (93, &[3, 2, 1, 9], TransferFn::Srgb, &[1, 2, 3]),
        (61, &[42], TransferFn::Linear, &[42]),
        (65, &[42], TransferFn::Linear, &[0, 0, 0, 42]),
    ] {
        let dec = decode_dds(&DdsDx10Spec::new(1, 1, dxgi).build(raw), &budget).unwrap();
        assert_eq!(dec.spec.color.transfer, exp_tf, "dxgi {dxgi}");
        assert_eq!(dec.data, exp, "dxgi {dxgi}");
    }
    assert_eq!(
        decode_dds(
            &DdsDx10Spec::new(1, 1, 54).build(&0x3800u16.to_le_bytes()),
            &budget
        )
        .unwrap()
        .data,
        0x3800u16.to_ne_bytes()
    );
    assert_eq!(
        decode_dds(
            &DdsDx10Spec::new(1, 1, 41).build(&1.25f32.to_le_bytes()),
            &budget
        )
        .unwrap()
        .samples_f32()
        .unwrap(),
        vec![1.25]
    );

    // DX10 alpha modes 0..=4 valid, 5..=7 rejected.
    for mode in 0..=7u32 {
        let mut s = DdsDx10Spec::new(1, 1, 28);
        s.misc2 = mode;
        let res = decode_dds(&s.build(&[1, 2, 3, 4]), &budget);
        if mode <= 4 {
            let dec = res.unwrap();
            let exp = match mode {
                2 => AlphaMode::Premultiplied,
                3 => AlphaMode::Opaque,
                _ => AlphaMode::Straight,
            };
            assert_eq!(dec.spec.color.alpha, exp);
        } else {
            assert!(matches!(res, Err(ImgError::MalformedContainer { .. })));
        }
    }

    // DX10 1D, 3D with mip chain, cubemap array with mip chain.
    let mut t1d = DdsDx10Spec::new(4, 1, 61);
    t1d.dim = 2;
    assert_eq!(
        decode_dds(&t1d.build(&[1, 2, 3, 4]), &budget).unwrap().data,
        [1, 2, 3, 4]
    );

    let mut t3d = DdsDx10Spec::new(4, 4, 61);
    t3d.dim = 4;
    t3d.base.flags |= 0x80_0000 | 0x2_0000;
    t3d.base.depth = 2;
    t3d.base.mips = 3; // (4x4x2=32, 2 slices) + (2x2x1=4, 1) + (1x1x1=1, 1) = 37B, 4 slices
    let mut v3 = vec![0u8; 37];
    v3[0] = 77;
    let r3 = check_container_preflight(&t3d.build(&v3), &budget).unwrap();
    assert_eq!((r3.frames, r3.chunks_or_boxes_inspected), (4, 3));
    assert_eq!(decode_dds(&t3d.build(&v3), &budget).unwrap().data[0], 77);
    assert!(decode_dds(&t3d.build(&v3[..36]), &budget).is_err());

    let mut cube = DdsDx10Spec::new(2, 2, 61);
    cube.misc = 0x4;
    cube.array_size = 2; // 12 faces * (4 + 1) = 60B, 24 subresources
    cube.base.flags |= 0x2_0000;
    cube.base.mips = 2;
    let rc = check_container_preflight(&cube.build(&[9u8; 60]), &budget).unwrap();
    assert_eq!((rc.frames, rc.chunks_or_boxes_inspected), (24, 24));
    assert!(decode_dds(&cube.build(&[9u8; 59]), &budget).is_err());

    // encode_dds round-trips: RGBA8 (sRGB/linear x 3 alpha modes), RGBA16F, RGBA32F.
    for tf in [TransferFn::Srgb, TransferFn::Linear] {
        for alpha in [
            AlphaMode::Straight,
            AlphaMode::Premultiplied,
            AlphaMode::Opaque,
        ] {
            let mut spec = ImageSpec::new(3, 2, PixelFormat::RGBA8).unwrap();
            spec.color = ColorInfo {
                primaries: Primaries::Srgb,
                transfer: tf,
                alpha,
                cicp: None,
                icc_profile: None,
            };
            let px: Vec<u8> = (0..24).map(|i| i * 10 + 3).collect();
            let wire = encode_dds(&spec, &px).unwrap();
            let (fmt, dec) = decode_auto(&wire, &budget).unwrap();
            assert_eq!(fmt, CodecFormat::Dds);
            assert_eq!(dec.spec.color.transfer, tf);
            assert_eq!(dec.spec.color.alpha, alpha);
            assert_eq!(dec.data, px);
        }
    }

    let f16_bits = [
        0x0000u16, 0x8000, 0x3C00, 0x0001, 0x7BFF, 0xFBFF, 0x3800, 0x4000,
    ];
    let f16_spec = ImageSpec::new(2, 1, PixelFormat::RGBA_F16).unwrap();
    let f16_ne = u16_slice_to_ne(&f16_bits);
    let f16_dec = decode_dds(&encode_dds(&f16_spec, &f16_ne).unwrap(), &budget).unwrap();
    assert_eq!(f16_dec.spec.format, PixelFormat::RGBA_F16);
    assert_eq!(f16_dec.data, f16_ne);

    let f32_vals = [-0.0f32, -12.5, 1.0, 64.25, 0.0, 1e-6, 1000.5, 0.75];
    let f32_spec = ImageSpec::new(2, 1, PixelFormat::RGBA_F32).unwrap();
    let f32_ne = f32_slice_to_ne(&f32_vals);
    let f32_dec = decode_dds(&encode_dds(&f32_spec, &f32_ne).unwrap(), &budget).unwrap();
    assert_eq!(f32_dec.spec.format, PixelFormat::RGBA_F32);
    assert_eq!(f32_dec.data, f32_ne);

    // Encoder rejections.
    for fmt in [
        PixelFormat::RGB8,
        PixelFormat::RGBA16,
        PixelFormat::new(ChannelLayout::Rgba, SampleType::U8, BitDepth::B8, true).unwrap(),
    ] {
        let s = ImageSpec::new(1, 1, fmt).unwrap();
        assert!(matches!(
            encode_dds(&s, &vec![0u8; s.buffer_bytes().unwrap()]),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    let s = ImageSpec::new(1, 1, PixelFormat::RGBA8).unwrap();
    assert!(matches!(
        encode_dds(&s, &[0u8; 3]),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn dds_bc1_through_bc5_conformance_and_clipping() {
    let budget = ResourceBudget::default();

    // BC1 4-color (c0=0xF800 red > c1=0x001F blue), indices 0,1,2,3 on every row.
    let bc1_4 = [0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4];
    let dec = decode_dds(
        &DdsDx9Spec::fourcc(4, 4, *b"DXT1", 8).build(&bc1_4),
        &budget,
    )
    .unwrap();
    assert_eq!(
        &dec.data[..16],
        &[
            255, 0, 0, 255, 0, 0, 255, 255, 170, 0, 85, 255, 85, 0, 170, 255
        ]
    );

    // BC1 3-color (c0=0x001F blue <= c1=0x07E0 green): transparent vs opaque alpha mode.
    let bc1_3 = [0x1F, 0x00, 0xE0, 0x07, 0xE4, 0xE4, 0xE4, 0xE4];
    let dec = decode_dds(&DdsDx10Spec::new(4, 4, 71).build(&bc1_3), &budget).unwrap();
    assert_eq!(
        &dec.data[..16],
        &[0, 0, 255, 255, 0, 255, 0, 255, 0, 127, 127, 255, 0, 0, 0, 0]
    );
    let mut opq = DdsDx10Spec::new(4, 4, 72);
    opq.misc2 = 3;
    let dec = decode_dds(&opq.build(&bc1_3), &budget).unwrap();
    assert_eq!(dec.spec.color.transfer, TransferFn::Srgb);
    assert_eq!(&dec.data[12..16], &[0, 0, 0, 255]);

    // Non-multiple-of-4 clipping: 1x1, 3x2, 5x7.
    for (w, h) in [(1u32, 1u32), (3, 2), (5, 7)] {
        let nblk = (w.div_ceil(4) * h.div_ceil(4)) as usize;
        let payload: Vec<u8> = bc1_4.iter().copied().cycle().take(nblk * 8).collect();
        let dec = decode_dds(&DdsDx10Spec::new(w, h, 71).build(&payload), &budget).unwrap();
        assert_eq!(dec.data.len(), (w * h * 4) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 4;
                let exp_r = [255u8, 0, 170, 85][x % 4];
                assert_eq!(dec.data[off], exp_r);
            }
        }
    }

    // BC2: DXT2 premultiplied, DXT3 straight, forces 4-color even when c0 <= c1.
    let mut bc2 = Vec::from(0xFEDC_BA98_7654_3210u64.to_le_bytes());
    bc2.extend_from_slice(&bc1_3);
    let d2 = decode_dds(&DdsDx9Spec::fourcc(4, 4, *b"DXT2", 16).build(&bc2), &budget).unwrap();
    assert_eq!(d2.spec.color.alpha, AlphaMode::Premultiplied);
    let d3 = decode_dds(&DdsDx9Spec::fourcc(4, 4, *b"DXT3", 16).build(&bc2), &budget).unwrap();
    assert_eq!(d3.spec.color.alpha, AlphaMode::Straight);
    for t in 0..16 {
        assert_eq!(d3.data[t * 4 + 3], (t as u8) * 0x11);
    }
    assert_eq!(&d3.data[12..15], &[0, 170, 85]); // 4-color p3, NOT transparent black!
    assert_eq!(
        decode_dds(&DdsDx10Spec::new(4, 4, 74).build(&bc2), &budget)
            .unwrap()
            .data,
        d3.data
    );
    assert_eq!(
        decode_dds(&DdsDx10Spec::new(4, 4, 75).build(&bc2), &budget)
            .unwrap()
            .spec
            .color
            .transfer,
        TransferFn::Srgb
    );

    // BC3: indices 0..=7 packed into 24 bits = 0xFA_C6_88, repeated twice.
    let a_hi = [240u8, 16, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
    let a_lo = [16u8, 240, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
    let mut bc3_hi = Vec::from(a_hi);
    bc3_hi.extend_from_slice(&bc1_3);
    let d4 = decode_dds(
        &DdsDx9Spec::fourcc(4, 4, *b"DXT4", 16).build(&bc3_hi),
        &budget,
    )
    .unwrap();
    assert_eq!(d4.spec.color.alpha, AlphaMode::Premultiplied);
    let d5 = decode_dds(
        &DdsDx9Spec::fourcc(4, 4, *b"DXT5", 16).build(&bc3_hi),
        &budget,
    )
    .unwrap();
    assert_eq!(d5.spec.color.alpha, AlphaMode::Straight);
    let got_a: Vec<u8> = (0..8).map(|t| d5.data[t * 4 + 3]).collect();
    assert_eq!(got_a, [240, 16, 208, 176, 144, 112, 80, 48]);
    assert_eq!(&d5.data[12..15], &[0, 170, 85]);
    assert_eq!(
        decode_dds(&DdsDx10Spec::new(4, 4, 77).build(&bc3_hi), &budget)
            .unwrap()
            .data,
        d5.data
    );
    let mut bc3_lo = Vec::from(a_lo);
    bc3_lo.extend_from_slice(&bc1_4);
    let d_lo = decode_dds(&DdsDx10Spec::new(4, 4, 78).build(&bc3_lo), &budget).unwrap();
    let got_lo: Vec<u8> = (0..8).map(|t| d_lo.data[t * 4 + 3]).collect();
    assert_eq!(got_lo, [16, 240, 61, 106, 150, 195, 0, 255]);

    // BC4 UNORM (ATI1, BC4U, DXGI 80) and SNORM (BC4S, DXGI 81).
    for fcc in [*b"ATI1", *b"BC4U"] {
        let d = decode_dds(&DdsDx9Spec::fourcc(4, 4, fcc, 8).build(&a_hi), &budget).unwrap();
        assert_eq!(d.spec.format, PixelFormat::GRAY8);
        assert_eq!(&d.data[..8], &[240, 16, 208, 176, 144, 112, 80, 48]);
    }
    let d80 = decode_dds(&DdsDx10Spec::new(4, 4, 80).build(&a_lo), &budget).unwrap();
    assert_eq!(&d80.data[..8], &[16, 240, 61, 106, 150, 195, 0, 255]);

    let s_hi = [
        127i8 as u8,
        (-128i8) as u8,
        0x88,
        0xC6,
        0xFA,
        0x88,
        0xC6,
        0xFA,
    ];
    let ds = decode_dds(&DdsDx9Spec::fourcc(4, 4, *b"BC4S", 8).build(&s_hi), &budget)
        .unwrap()
        .samples_f32()
        .unwrap();
    assert_eq!((ds[0], ds[1]), (1.0, -1.0));
    assert!((ds[2] - (5.0 / 7.0)).abs() < 1e-6);
    assert!((ds[7] - (-5.0 / 7.0)).abs() < 1e-6);

    // (-127, -128) both clamp to -127, so e0 <= e1 -> 6-value mode with -1.0 and +1.0!
    let s_eq = [
        (-127i8) as u8,
        (-128i8) as u8,
        0x88,
        0xC6,
        0xFA,
        0x88,
        0xC6,
        0xFA,
    ];
    let ds_eq = decode_dds(&DdsDx10Spec::new(4, 4, 81).build(&s_eq), &budget)
        .unwrap()
        .samples_f32()
        .unwrap();
    assert_eq!(
        (ds_eq[0], ds_eq[1], ds_eq[6], ds_eq[7]),
        (-1.0, -1.0, -1.0, 1.0)
    );

    // BC5 UNORM (ATI2, BC5U, DXGI 83) and SNORM (BC5S, DXGI 84).
    let mut bc5 = Vec::from(a_hi);
    bc5.extend_from_slice(&a_lo);
    for fcc in [*b"ATI2", *b"BC5U"] {
        let d = decode_dds(&DdsDx9Spec::fourcc(4, 4, fcc, 16).build(&bc5), &budget).unwrap();
        assert_eq!(d.spec.format, PixelFormat::RGB8);
        assert_eq!(&d.data[..6], &[240, 16, 0, 16, 240, 0]);
        assert_eq!(&d.data[21..24], &[48, 255, 0]);
    }
    assert_eq!(
        decode_dds(&DdsDx10Spec::new(4, 4, 83).build(&bc5), &budget)
            .unwrap()
            .data[18..21],
        [80, 0, 0]
    );
    let mut bc5s = Vec::from(s_hi);
    bc5s.extend_from_slice(&s_eq);
    let d5s = decode_dds(&DdsDx10Spec::new(4, 4, 84).build(&bc5s), &budget)
        .unwrap()
        .samples_f32()
        .unwrap();
    assert_eq!(&d5s[..3], &[1.0, -1.0, 0.0]);
    assert_eq!(d5s[22], 1.0);
    assert_eq!(d5s[23], 0.0);
    assert_eq!(
        decode_dds(
            &DdsDx9Spec::fourcc(4, 4, *b"BC5S", 16).build(&bc5s),
            &budget
        )
        .unwrap()
        .samples_f32()
        .unwrap(),
        d5s
    );
}

#[test]
fn dds_bc7_all_modes_partitions_rotations_and_reserved() {
    let budget = ResourceBudget::default();
    let w2 = [0u32, 21, 43, 64];
    let w3 = [0u32, 9, 18, 27, 37, 46, 55, 64];
    let w4 = [
        0u32, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64,
    ];
    let decode1 = |blk: [u8; 16]| -> [[u8; 4]; 16] {
        let dec = decode_dds(&DdsDx10Spec::new(4, 4, 98).build(&blk), &budget).unwrap();
        let mut out = [[0u8; 4]; 16];
        for (i, px) in dec.data.as_chunks::<4>().0.iter().enumerate() {
            out[i] = *px;
        }
        out
    };

    // Mode 0: 3 subsets, part=4 (0xA5A5_0000: t0..7=0, t8,9,12,13=1, t10,11,14,15=2),
    // anchors 0, 8, 15, cb=4, epb=1, ib=3.
    {
        let mut bw = BitWriter128::new();
        bw.write(1, 1);
        bw.write(4, 4);
        let r = [0u8, 15, 0, 0, 0, 0];
        let g = [0u8, 0, 2, 12, 0, 0];
        let b = [0u8, 0, 0, 0, 3, 14];
        let p = [0u8, 1, 1, 0, 0, 1];
        for ch in [r, g, b] {
            for v in ch {
                bw.write(v, 4);
            }
        }
        for v in p {
            bw.write(v, 1);
        }
        for t in 0..16 {
            if t == 0 || t == 8 || t == 15 {
                bw.write(3, 2); // anchor MSB=0 -> index 3
            } else {
                bw.write(7, 3);
            }
        }
        let px = decode1(bw.finish());
        assert_eq!(
            px[0],
            [
                bc7_lerp(bc7_unq(0, 4, Some(0)), bc7_unq(15, 4, Some(1)), w3[3]),
                bc7_lerp(0, bc7_unq(0, 4, Some(1)), w3[3]),
                bc7_lerp(0, bc7_unq(0, 4, Some(1)), w3[3]),
                255
            ]
        );
        assert_eq!(px[1][0], 255);
        assert_eq!(
            px[8][1],
            bc7_lerp(bc7_unq(2, 4, Some(1)), bc7_unq(12, 4, Some(0)), w3[3])
        );
        assert_eq!(px[9][1], bc7_unq(12, 4, Some(0)));
        assert_eq!(
            px[15][2],
            bc7_lerp(bc7_unq(3, 4, Some(0)), bc7_unq(14, 4, Some(1)), w3[3])
        );
        assert_eq!(px[10][2], bc7_unq(14, 4, Some(1)));
    }

    // Mode 1: 2 subsets, part=0 (0xCCCC: cols 0,1=s0, cols 2,3=s1), anchor 0, 15,
    // cb=6, SHARED P-bits (p0=1 applies to BOTH ep0 & ep1; p1=0 applies to BOTH ep2 & ep3).
    {
        let mut bw = BitWriter128::new();
        bw.write(0b10, 2);
        bw.write(0, 6);
        let r = [10u8, 20, 10, 20];
        for ch in [r, [0; 4], [0; 4]] {
            for v in ch {
                bw.write(v, 6);
            }
        }
        bw.write(1, 1); // subset 0 shared P-bit
        bw.write(0, 1); // subset 1 shared P-bit
        for t in 0..16 {
            if t == 0 || t == 15 {
                bw.write(0, 2);
            } else {
                bw.write(7, 3);
            }
        }
        let px = decode1(bw.finish());
        assert_eq!(px[0][0], bc7_unq(10, 6, Some(1)));
        assert_eq!(px[1][0], bc7_unq(20, 6, Some(1)));
        assert_eq!(px[15][0], bc7_unq(10, 6, Some(0)));
        assert_eq!(px[2][0], bc7_unq(20, 6, Some(0)));
    }

    // Mode 2: 3 subsets, verify partitions 59 (anchors 0,13,15), 60 (0,15,3), and 63 (0,3,8).
    for (part, a1, a2) in [(59u8, 13usize, 15usize), (60, 15, 3), (63, 3, 8)] {
        let mut bw = BitWriter128::new();
        bw.write(0b100, 3);
        bw.write(part, 6);
        for ch in [
            [0u8, 31, 0, 0, 0, 0],
            [0, 0, 0, 31, 0, 0],
            [0, 0, 0, 0, 0, 31],
        ] {
            for v in ch {
                bw.write(v, 5);
            }
        }
        for t in 0..16 {
            if t == 0 || t == a1 || t == a2 {
                bw.write(1, 1); // index 1 -> w2[1]=21
            } else {
                bw.write(3, 2); // index 3 -> w2[3]=64
            }
        }
        let px = decode1(bw.finish());
        let mid = bc7_lerp(0, 255, w2[1]);
        assert_eq!(px[0], [mid, 0, 0, 255], "part {part} a0");
        assert_eq!(px[a1], [0, mid, 0, 255], "part {part} a1");
        assert_eq!(px[a2], [0, 0, mid, 255], "part {part} a2");
    }

    // Mode 3: 2 subsets, cb=7, epb=1 (prec=8), ib=2, part=13 (0xFF00, anchor 15).
    {
        let mut bw = BitWriter128::new();
        bw.write(0b1000, 4);
        bw.write(13, 6);
        for ch in [[0x7Fu8, 0x00, 0x40, 0x55], [0; 4], [0; 4]] {
            for v in ch {
                bw.write(v, 7);
            }
        }
        for p in [1u8, 0, 0, 1] {
            bw.write(p, 1);
        }
        for t in 0..16 {
            if t == 0 || t == 15 {
                bw.write(0, 1);
            } else {
                bw.write(3, 2);
            }
        }
        let px = decode1(bw.finish());
        assert_eq!(px[0][0], 0xFF);
        assert_eq!(px[1][0], 0x00);
        assert_eq!(px[15][0], 0x80);
        assert_eq!(px[8][0], 0xAB);
    }

    // Mode 4: 1 subset, all 4 rotations x both idx_sel (0 and 1).
    for rot in 0..4u8 {
        for isel in 0..2u8 {
            let mut bw = BitWriter128::new();
            bw.write(0b1_0000, 5);
            bw.write(rot, 2);
            bw.write(isel, 1);
            for (e0, e1) in [(0u8, 31), (0, 20), (0, 10)] {
                bw.write(e0, 5);
                bw.write(e1, 5);
            }
            bw.write(0, 6);
            bw.write(63, 6);
            // idx1 (2-bit): t0=0, t1=2 (w=43)
            for t in 0..16 {
                bw.write(if t == 1 { 2 } else { 0 }, if t == 0 { 1 } else { 2 });
            }
            // idx2 (3-bit): t0=0, t1=5 (w=46)
            for t in 0..16 {
                bw.write(if t == 1 { 5 } else { 0 }, if t == 0 { 2 } else { 3 });
            }
            let (cw, aw) = if isel == 1 {
                (w3[5], w2[2])
            } else {
                (w2[2], w3[5])
            };
            let mut exp = [
                bc7_lerp(0, bc7_unq(31, 5, None), cw),
                bc7_lerp(0, bc7_unq(20, 5, None), cw),
                bc7_lerp(0, bc7_unq(10, 5, None), cw),
                bc7_lerp(0, 255, aw),
            ];
            match rot {
                1 => exp.swap(3, 0),
                2 => exp.swap(3, 1),
                3 => exp.swap(3, 2),
                _ => {}
            }
            assert_eq!(decode1(bw.finish())[1], exp, "mode 4 rot={rot} isel={isel}");
        }
    }

    // Mode 5: 1 subset, all 4 rotations, cb=7, ab=8 (prec=8), ib=2, ib2=2.
    for rot in 0..4u8 {
        let mut bw = BitWriter128::new();
        bw.write(0b10_0000, 6);
        bw.write(rot, 2);
        for (e0, e1) in [(0u8, 127), (0, 64), (0, 32)] {
            bw.write(e0, 7);
            bw.write(e1, 7);
        }
        bw.write(0x11, 8);
        bw.write(0xFE, 8);
        for t in 0..16 {
            bw.write(if t == 0 { 0 } else { 3 }, if t == 0 { 1 } else { 2 });
        }
        for t in 0..16 {
            bw.write(if t == 0 { 0 } else { 3 }, if t == 0 { 1 } else { 2 });
        }
        let mut exp = [255, bc7_unq(64, 7, None), bc7_unq(32, 7, None), 0xFE];
        match rot {
            1 => exp.swap(3, 0),
            2 => exp.swap(3, 1),
            3 => exp.swap(3, 2),
            _ => {}
        }
        assert_eq!(decode1(bw.finish())[1], exp, "mode 5 rot={rot}");
    }

    // Mode 6: 1 subset, cb=7, ab=7, epb=1 (prec=8), ib=4 (all 16 weights 0..=15).
    {
        let mut bw = BitWriter128::new();
        bw.write(0b100_0000, 7);
        for _ in 0..4 {
            bw.write(0, 7);
            bw.write(127, 7);
        }
        bw.write(0, 1);
        bw.write(1, 1);
        for t in 0..16u8 {
            bw.write(t, if t == 0 { 3 } else { 4 });
        }
        let px = decode1(bw.finish());
        for t in 0..16 {
            let v = bc7_lerp(0, 255, w4[t]);
            assert_eq!(px[t], [v, v, v, v], "mode 6 t={t}");
        }
    }

    // Mode 7: 2 subsets, cb=5, ab=5, epb=1, ib=2, part=0 (0xCCCC, anchor 15).
    {
        let mut bw = BitWriter128::new();
        bw.write(0b1000_0000, 8);
        bw.write(0, 6);
        for ch in [
            [0u8, 31, 0, 0],
            [0, 0, 0, 31],
            [0, 0, 0, 0],
            [4, 28, 10, 20],
        ] {
            for v in ch {
                bw.write(v, 5);
            }
        }
        for p in [0u8, 1, 1, 0] {
            bw.write(p, 1);
        }
        for t in 0..16 {
            if t == 0 || t == 15 {
                bw.write(0, 1);
            } else {
                bw.write(3, 2);
            }
        }
        let px = decode1(bw.finish());
        assert_eq!(px[0], [0, 0, 0, bc7_unq(4, 5, Some(0))]);
        assert_eq!(px[1][0], 255);
        assert_eq!(px[1][3], bc7_unq(28, 5, Some(1)));
        assert_eq!(px[15][3], bc7_unq(10, 5, Some(1)));
        assert_eq!(px[2][3], bc7_unq(20, 5, Some(0)));
    }

    // Sweep all 16 partitions (mode 0) and all 64 partitions (modes 1, 2, 3, 7).
    for (mode, count) in [(0u32, 16u8), (1, 64), (2, 64), (3, 64), (7, 64)] {
        for part in 0..count {
            let bits = (1u128 << mode) | (u128::from(part) << (mode + 1));
            let _ = decode1(bits.to_le_bytes());
        }
    }

    // Reserved mode 0x00 -> MalformedContainer with exact byte offset (block 0 and block 1).
    let mut bad = [0xFFu8; 16];
    bad[0] = 0x00;
    assert!(matches!(
        decode_dds(&DdsDx10Spec::new(4, 4, 98).build(&bad), &budget),
        Err(ImgError::MalformedContainer {
            offset: Some(148),
            ..
        })
    ));
    let mut two = vec![0u8; 32];
    two[0] = 0x40; // valid mode 6
    two[16..].copy_from_slice(&bad);
    assert!(matches!(
        decode_dds(&DdsDx10Spec::new(8, 4, 99).build(&two), &budget),
        Err(ImgError::MalformedContainer {
            offset: Some(164),
            ..
        })
    ));

    // Non-multiple-of-4 BC7 (5x3 -> 2x1 blocks) + sRGB DXGI 99.
    two[16] = 0x40;
    let dec = decode_dds(&DdsDx10Spec::new(5, 3, 99).build(&two), &budget).unwrap();
    assert_eq!(dec.spec.color.transfer, TransferFn::Srgb);
    assert_eq!(dec.data.len(), 5 * 3 * 4);
}

#[test]
fn dds_adversarial_headers_and_budgets() {
    let budget = ResourceBudget::default();
    let valid_dx9 = DdsDx9Spec::uncompressed(1, 1, 0x2_0000, 8, [0xFF, 0, 0, 0]).build(&[0]);
    let valid_dx10 = DdsDx10Spec::new(1, 1, 61).build(&[0]);

    for n in [4usize, 64, 127] {
        assert!(decode_dds(&valid_dx9[..n], &budget).is_err());
        let r = check_container_prefix_preflight(&valid_dx9[..n], false, &budget).unwrap();
        assert_eq!(r.width, None);
    }
    for n in [128usize, 147] {
        assert!(decode_dds(&valid_dx10[..n], &budget).is_err());
        let r = check_container_prefix_preflight(&valid_dx10[..n], false, &budget).unwrap();
        assert_eq!(r.width, None);
    }

    let mut bad = valid_dx9.clone();
    bad[4..8].copy_from_slice(&120u32.to_le_bytes());
    assert!(matches!(
        decode_dds(&bad, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    let mut bad = valid_dx9.clone();
    bad[76..80].copy_from_slice(&28u32.to_le_bytes());
    assert!(matches!(
        decode_dds(&bad, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    for (w, h) in [(0, 1), (1, 0), (u32::MAX, u32::MAX)] {
        assert!(decode_dds(&DdsDx10Spec::new(w, h, 28).build(&[]), &budget).is_err());
    }

    // depth == 0 across DX9 and DX10.
    let mut s = DdsDx9Spec::uncompressed(1, 1, 0x2_0000, 8, [0xFF, 0, 0, 0]);
    s.flags |= 0x80_0000;
    assert!(decode_dds(&s.build(&[0]), &budget).is_err());
    let mut s = DdsDx9Spec::uncompressed(1, 1, 0x2_0000, 8, [0xFF, 0, 0, 0]);
    s.caps2 = 0x20_0000;
    assert!(decode_dds(&s.build(&[0]), &budget).is_err());
    let mut s = DdsDx10Spec::new(1, 1, 61);
    s.dim = 4;
    assert!(decode_dds(&s.build(&[0]), &budget).is_err());
    let mut s = DdsDx10Spec::new(1, 1, 61);
    s.base.flags |= 0x80_0000;
    assert!(decode_dds(&s.build(&[0]), &budget).is_err());

    // DX10 array/dim/cubemap/mipmap errors.
    let mut s = DdsDx10Spec::new(1, 1, 61);
    s.array_size = 0;
    assert!(decode_dds(&s.build(&[0]), &budget).is_err());
    s.array_size = u32::MAX;
    s.misc = 0x4;
    assert!(matches!(
        decode_dds(&s.build(&[0]), &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));
    let mut s = DdsDx10Spec::new(1, 1, 61);
    s.dim = 4;
    s.base.depth = 1;
    s.array_size = 2;
    assert!(decode_dds(&s.build(&[0, 0]), &budget).is_err());
    let mut s = DdsDx10Spec::new(2, 2, 61);
    s.dim = 2;
    assert!(decode_dds(&s.build(&[0; 4]), &budget).is_err());

    let mut s = DdsDx9Spec::uncompressed(1, 1, 0x2_0000, 8, [0xFF, 0, 0, 0]);
    s.caps2 = 0x200; // cubemap with 0 faces
    assert!(decode_dds(&s.build(&[0]), &budget).is_err());
    s.caps2 = 0x200 | 0xFC00 | 0x20_0000; // cubemap + volume
    s.depth = 1;
    assert!(decode_dds(&s.build(&[0; 6]), &budget).is_err());

    for mips in [0u32, 4, u32::MAX] {
        let mut s = DdsDx10Spec::new(4, 4, 61);
        s.base.flags |= 0x2_0000;
        s.base.mips = mips;
        assert!(
            decode_dds(&s.build(&[0; 64]), &budget).is_err(),
            "mips={mips}"
        );
    }

    // Unsupported FourCC / DXGI.
    assert!(matches!(
        decode_dds(
            &DdsDx9Spec::fourcc(4, 4, *b"DXT9", 8).build(&[0; 8]),
            &budget
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    for dxgi in [95u32, 999] {
        assert!(matches!(
            decode_dds(&DdsDx10Spec::new(4, 4, dxgi).build(&[0; 16]), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // Budget caps: pitch > max_chunk_bytes, total_wire > max_total_bytes, live > max_live_bytes.
    let mut s = DdsDx9Spec::uncompressed(1, 1, 0x2_0000, 8, [0xFF, 0, 0, 0]);
    s.pitch = 1024;
    let tight_chunk = ResourceBudget {
        max_chunk_bytes: 512,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_dds(&s.build(&[0; 1024]), &tight_chunk),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    let mut arr = DdsDx10Spec::new(4, 4, 61);
    arr.array_size = 4; // 64 wire bytes, 16 base decoded bytes
    let tight_total = ResourceBudget {
        max_live_bytes: 32,
        max_total_bytes: 32,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_dds(&arr.build(&[0; 64]), &tight_total),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TotalBytes,
            ..
        })
    ));
    let tight_live = ResourceBudget {
        max_live_bytes: 15,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_dds(&arr.build(&[0; 64]), &tight_live),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    // BC1 ratio cap: 256x128 RGBA8 = 131_072 B decoded from 16_384 B wire (ratio 8 > 4).
    let bc1_big = DdsDx10Spec::new(256, 128, 71).build(&vec![0u8; 16_384]);
    let tight_ratio = ResourceBudget {
        max_decompressed_ratio: 4,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_dds(&bc1_big, &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
}

// ---------------------------------------------------------------------------
// PSD / PSB
// ---------------------------------------------------------------------------

#[test]
fn psd_psb_full_mode_depth_compression_matrix() {
    let budget = ResourceBudget::default();
    let (w, h) = (5u32, 3u32);
    let configs = [
        (1u16, 1u16, ChannelLayout::Gray),
        (1, 2, ChannelLayout::GrayAlpha),
        (1, 4, ChannelLayout::GrayAlpha), // 2 extra spot channels discarded
        (3, 3, ChannelLayout::Rgb),
        (3, 4, ChannelLayout::Rgba),
        (3, 6, ChannelLayout::Rgba), // 2 extra spot channels discarded
        (4, 4, ChannelLayout::Rgb),
        (4, 5, ChannelLayout::Rgba),
        (4, 6, ChannelLayout::Rgba), // 1 extra spot channel discarded
    ];

    for version in [1u16, 2] {
        for (mode, channels, exp_layout) in configs {
            for depth in [8u16, 16, 32] {
                let mut rows: Vec<Vec<u8>> = Vec::new();
                for ch in 0..channels {
                    for y in 0..h {
                        let mut row = Vec::new();
                        for x in 0..w {
                            let idx = (u32::from(ch) * 31 + y * 17 + x * 13) % 251;
                            match depth {
                                8 => row.push(if x == 1 { 0xFF } else { idx as u8 }),
                                16 => {
                                    let v = if x == 1 {
                                        0xFFF0u16
                                    } else {
                                        (idx as u16).wrapping_mul(0x0107)
                                    };
                                    row.extend_from_slice(&v.to_be_bytes());
                                }
                                32 => {
                                    let v = (idx as f32) / 250.0;
                                    row.extend_from_slice(&v.to_be_bytes());
                                }
                                _ => unreachable!(),
                            }
                        }
                        rows.push(row);
                    }
                }
                let raw: Vec<u8> = rows.iter().flatten().copied().collect();
                let mut base = PsdSpec::new(w, h, channels, depth, mode);
                base.version = version;
                base.layer_mask = &[0xAA, 0xBB, 0xCC, 0xDD];
                let ref_dec = decode_psd(&base.build(&raw), &budget).unwrap();
                assert_eq!(ref_dec.spec.format.layout, exp_layout);
                assert_eq!(
                    ref_dec.spec.color.transfer,
                    if depth == 32 {
                        TransferFn::Linear
                    } else {
                        TransferFn::Srgb
                    }
                );

                // Compression 1: PackBits RLE (with 0x80 no-op injected on row 0).
                let mut packed_rows: Vec<Vec<u8>> =
                    rows.iter().map(|r| packbits_encode(r)).collect();
                packed_rows[0].insert(0, 0x80);
                let mut rle = Vec::new();
                for pr in &packed_rows {
                    if version == 2 {
                        rle.extend_from_slice(&(pr.len() as u32).to_be_bytes());
                    } else {
                        rle.extend_from_slice(&(pr.len() as u16).to_be_bytes());
                    }
                }
                for pr in &packed_rows {
                    rle.extend_from_slice(pr);
                }
                base.compression = 1;
                assert_eq!(
                    decode_psd(&base.build(&rle), &budget).unwrap().data,
                    ref_dec.data
                );

                // Compression 2: ZIP without prediction.
                base.compression = 2;
                assert_eq!(
                    decode_psd(&base.build(&zlib_compress(&raw)), &budget)
                        .unwrap()
                        .data,
                    ref_dec.data
                );

                // Compression 3: ZIP with horizontal prediction.
                let pred: Vec<u8> = rows
                    .iter()
                    .flat_map(|r| predict_psd_row(r, depth))
                    .collect();
                base.compression = 3;
                assert_eq!(
                    decode_psd(&base.build(&zlib_compress(&pred)), &budget)
                        .unwrap()
                        .data,
                    ref_dec.data,
                    "v{version} mode={mode} ch={channels} depth={depth} zip_pred"
                );
            }
        }
    }
}

#[test]
fn psd_cmyk_polarity_and_zip_sliding_window_boundaries() {
    let budget = ResourceBudget::default();

    // Inverted CMYK (1 - ink): white, black, cyan, magenta, yellow, (0,191,255,127).
    let c = [255u8, 255, 0, 255, 255, 0];
    let m = [255u8, 255, 255, 0, 255, 191];
    let y = [255u8, 255, 255, 255, 0, 255];
    let k = [255u8, 0, 255, 255, 255, 127];
    let raw: Vec<u8> = [c, m, y, k].into_iter().flatten().collect();
    let dec = decode_psd(&PsdSpec::new(6, 1, 4, 8, 4).build(&raw), &budget).unwrap();
    assert_eq!(
        dec.data,
        [
            255, 255, 255, // white
            0, 0, 0, // black
            0, 255, 255, // cyan
            255, 0, 255, // magenta
            255, 255, 0, // yellow
            0, 95, 127, // (191*127+127)/255 = 95
        ]
    );

    // CMYK f32 NaN and out-of-range clamping.
    let mut raw_f32 = Vec::new();
    for v in [f32::NAN, -0.5, 2.0, 0.5] {
        raw_f32.extend_from_slice(&v.to_be_bytes());
    }
    let dec = decode_psd(&PsdSpec::new(1, 1, 4, 32, 4).build(&raw_f32), &budget).unwrap();
    assert_eq!(dec.samples_f32().unwrap(), vec![0.0, 0.0, 0.5]);

    // ZIP sliding-window boundaries (1, 32767, 32768, 32769, 65535, 65536, 65537, 131072).
    let wide_budget = ResourceBudget {
        max_width: 200_000,
        ..ResourceBudget::default()
    };
    for len in [
        1usize, 32_767, 32_768, 32_769, 65_535, 65_536, 65_537, 131_072,
    ] {
        // Repeating 16,381-byte period mixed with pseudo-random bytes so DEFLATE emits
        // long-distance back-references while staying well inside max_decompressed_ratio.
        let data: Vec<u8> = (0..len)
            .map(|i| {
                let p = i % 16_381;
                ((p.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) as u8
            })
            .collect();
        let mut s = PsdSpec::new(len as u32, 1, 1, 8, 1);
        s.version = 2;
        s.compression = 2;
        let z = zlib_compress(&data);
        let dec =
            decode_psd(&s.build(&z), &wide_budget).unwrap_or_else(|e| panic!("zip len={len}: {e}"));
        assert_eq!(dec.data, data, "zip len={len}");
    }

    // 1 extra byte, 1 short byte, corrupt Adler-32.
    let mut s = PsdSpec::new(4, 2, 1, 8, 1);
    s.compression = 2;
    assert!(decode_psd(&s.build(&zlib_compress(&[1u8; 9])), &budget).is_err());
    assert!(decode_psd(&s.build(&zlib_compress(&[1u8; 7])), &budget).is_err());
    let mut bad_adler = zlib_compress(&[1u8; 8]);
    *bad_adler.last_mut().unwrap() ^= 0x01;
    assert!(decode_psd(&s.build(&bad_adler), &budget).is_err());

    // ZIP bomb ratio rejected both raw and padded with trailing junk bytes.
    let zeros = vec![0u8; 128 * 1024];
    let z_zeros = zlib_compress(&zeros);
    let mut bomb_spec = PsdSpec::new(512, 256, 1, 8, 1);
    bomb_spec.compression = 2;
    let tight_ratio = ResourceBudget {
        max_decompressed_ratio: 10,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_psd(&bomb_spec.build(&z_zeros), &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    let mut padded = z_zeros;
    padded.resize(64 * 1024, 0x55);
    assert!(matches!(
        decode_psd(&bomb_spec.build(&padded), &tight_ratio),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
}

#[test]
fn psd_image_resources_metadata_and_adversarial() {
    let budget = ResourceBudget::default();

    // Odd/even Pascal names & data lengths, ICC 1039, EXIF 1059 before 1058 (1058 wins!).
    let exif3 = make_exif_orientation(3);
    let mut exif1 = Vec::from(*b"Exif\0\0");
    exif1.extend_from_slice(&make_exif_orientation(6));
    let mut res = Vec::new();
    res.extend_from_slice(&bim_block(1005, b"", &[1, 2, 3])); // empty name, odd data
    res.extend_from_slice(&bim_block(1039, b"a", b"ICC_ODD_5")); // odd name, odd data
    res.extend_from_slice(&bim_block(1059, b"ab", &exif3)); // even name, even data
    res.extend_from_slice(&bim_block(1058, b"", &exif1));
    let mut s = PsdSpec::new(1, 1, 3, 8, 3);
    s.resources = &res;
    let wire = s.build(&[10, 20, 30]);
    let rep = check_container_preflight(&wire, &budget).unwrap();
    assert_eq!(rep.orientation, Some(Orientation::Rotate90));
    let dec = decode_psd(&wire, &budget).unwrap();
    assert_eq!(dec.spec.orientation, Some(Orientation::Rotate90));
    assert_eq!(
        dec.spec.color.icc_profile.as_deref(),
        Some(&b"ICC_ODD_5"[..])
    );
    assert_eq!(dec.exif(), Some(make_exif_orientation(6).as_slice()));
    assert!(matches!(
        encode_format(&dec, CodecFormat::Psd),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Every incomplete prefix 4..wire.len() succeeds without exceeding budget.
    for n in 4..wire.len() {
        let r = check_container_prefix_preflight(&wire[..n], false, &budget).unwrap();
        assert_eq!(r.container, ContainerKind::Psd);
        assert!(r.metadata_bytes <= budget.max_metadata_bytes);
    }

    // EXIF 1059 fallback when 1058 is absent.
    let res3 = bim_block(1059, b"", &exif3);
    s.resources = &res3;
    assert_eq!(
        decode_psd(&s.build(&[1, 2, 3]), &budget)
            .unwrap()
            .spec
            .orientation,
        Some(Orientation::Rotate180)
    );

    // ICC >= 128 declared-size bomb.
    let mut icc_bomb = vec![0u8; 128];
    icc_bomb[..4].copy_from_slice(&u32::MAX.to_be_bytes());
    let res_bomb = bim_block(1039, b"", &icc_bomb);
    s.resources = &res_bomb;
    assert!(matches!(
        decode_psd(&s.build(&[1, 2, 3]), &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // > max_ifd_entries 8BIM blocks.
    let mut many = Vec::new();
    for _ in 0..3 {
        many.extend_from_slice(&bim_block(1000, b"", &[]));
    }
    s.resources = &many;
    let tight_ifd = ResourceBudget {
        max_ifd_entries: 2,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_psd(&s.build(&[1, 2, 3]), &tight_ifd),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));

    // Bad 8BIM signature & block overrunning ir_len.
    let mut bad_sig = bim_block(1000, b"", &[]);
    bad_sig[0] = b'9';
    s.resources = &bad_sig;
    assert!(decode_psd(&s.build(&[1, 2, 3]), &budget).is_err());
    let mut overrun = bim_block(1000, b"", &[1, 2]);
    overrun[8..12].copy_from_slice(&100u32.to_be_bytes());
    s.resources = &overrun;
    assert!(decode_psd(&s.build(&[1, 2, 3]), &budget).is_err());

    // Metadata budget on Color Mode, Image Resources, Layer & Mask, and PSB u64::MAX.
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 64,
        ..ResourceBudget::default()
    };
    let big = [0u8; 64];
    let mut cm = PsdSpec::new(1, 1, 3, 8, 3);
    cm.color_mode_data = &big;
    assert!(matches!(
        decode_psd(&cm.build(&[0; 3]), &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(matches!(
        decode_psd(&cm.build(&[0; 3]), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut ir = PsdSpec::new(1, 1, 3, 8, 3);
    ir.resources = &big;
    assert!(matches!(
        decode_psd(&ir.build(&[0; 3]), &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let mut lm = PsdSpec::new(1, 1, 3, 8, 3);
    lm.layer_mask = &big;
    assert!(matches!(
        decode_psd(&lm.build(&[0; 3]), &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    let psb_u64 = b"8BPS\x00\x02\0\0\0\0\0\0\x00\x03\0\0\0\x01\0\0\0\x01\x00\x08\x00\x03\
                    \0\0\0\0\0\0\0\0\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF";
    assert!(matches!(
        decode_psd(psb_u64, &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));

    // Header field validations.
    for ver in [0u16, 3] {
        let mut h = PsdSpec::new(1, 1, 1, 8, 1);
        h.version = ver;
        assert!(decode_psd(&h.build(&[0]), &budget).is_err());
    }
    let mut rsv = PsdSpec::new(1, 1, 1, 8, 1).build(&[0]);
    rsv[6] = 1;
    assert!(decode_psd(&rsv, &budget).is_err());
    for (mode, ch) in [(1, 0), (1, 57), (3, 2), (4, 3)] {
        assert!(decode_psd(&PsdSpec::new(1, 1, ch, 8, mode).build(&[0; 64]), &budget).is_err());
    }
    assert!(matches!(
        decode_psd(&PsdSpec::new(1, 1, 1, 1, 1).build(&[0]), &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        decode_psd(&PsdSpec::new(1, 1, 1, 24, 1).build(&[0; 3]), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    for mode in [0u16, 2, 7, 8, 9] {
        assert!(matches!(
            decode_psd(&PsdSpec::new(1, 1, 3, 8, mode).build(&[0; 3]), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }
    assert!(matches!(
        decode_psd(&PsdSpec::new(1, 1, 3, 8, 5).build(&[0; 3]), &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // PSD v1 max 30_000 vs PSB v2 max 300_000.
    let huge_dim = ResourceBudget {
        max_width: 400_000,
        ..ResourceBudget::default()
    };
    let v1_over = PsdSpec::new(30_001, 1, 1, 8, 1).build(&[]);
    assert!(matches!(
        check_container_prefix_preflight(&v1_over, false, &huge_dim),
        Err(ImgError::MalformedContainer { .. })
    ));
    let mut v2_ok = PsdSpec::new(30_001, 1, 1, 8, 1);
    v2_ok.version = 2;
    assert!(check_container_prefix_preflight(&v2_ok.build(&[]), false, &huge_dim).is_ok());
    v2_ok.width = 300_001;
    assert!(matches!(
        check_container_prefix_preflight(&v2_ok.build(&[]), false, &huge_dim),
        Err(ImgError::MalformedContainer { .. })
    ));

    // RLE adversarial: truncated table, zero count, overrun, overflow, short, truncated runs.
    let mut rle = PsdSpec::new(2, 1, 1, 8, 1);
    rle.compression = 1;
    for bad in [
        &[0x00u8][..],             // truncated table
        &[0x00, 0x00],             // zero count
        &[0x00, 0x05, 0x00],       // count exceeds payload
        &[0x00, 0x02, 0xFE, 0x11], // repeat 3 > width 2 (overflow)
        &[0x00, 0x02, 0x00, 0x11], // literal 1 < width 2 (short)
        &[0x00, 0x02, 0x01, 0x11], // truncated literal
        &[0x00, 0x01, 0xFF],       // truncated repeat
    ] {
        assert!(matches!(
            decode_psd(&rle.build(bad), &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }

    // Corrupt extra spot channel (ch 2 of 3-channel grayscale) must still be rejected.
    let mut spot = PsdSpec::new(1, 1, 3, 8, 1);
    spot.compression = 1;
    let spot_bad = [0, 2, 0, 2, 0, 1, 0x00, 0x10, 0x00, 0x20, 0xFF];
    assert!(decode_psd(&spot.build(&spot_bad), &budget).is_err());

    // 56-channel raw_total_bytes > max_total_bytes rejected before alloc.
    let tight_total = ResourceBudget {
        max_live_bytes: 32,
        max_total_bytes: 32,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_psd(&PsdSpec::new(1, 1, 56, 8, 1).build(&[0; 56]), &tight_total),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TotalBytes,
            ..
        })
    ));
}

#[test]
fn curated_m6_fuzz_corpus_seeds_match_expected_outcomes() {
    let budget = ResourceBudget::default();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_decode");
    let valid = [
        ("valid_farbfeld.bin", CodecFormat::Farbfeld),
        ("valid_dds_dx9_bgra8.bin", CodecFormat::Dds),
        ("valid_dds_dx10_rgba8.bin", CodecFormat::Dds),
        ("valid_dds_dx10_rgba16f.bin", CodecFormat::Dds),
        ("valid_dds_dx10_rgba32f.bin", CodecFormat::Dds),
        ("valid_dds_bc1.bin", CodecFormat::Dds),
        ("valid_dds_bc2.bin", CodecFormat::Dds),
        ("valid_dds_bc3.bin", CodecFormat::Dds),
        ("valid_dds_bc4.bin", CodecFormat::Dds),
        ("valid_dds_bc5.bin", CodecFormat::Dds),
        ("valid_dds_bc7.bin", CodecFormat::Dds),
        ("valid_psd_raw.bin", CodecFormat::Psd),
        ("valid_psd_rle.bin", CodecFormat::Psd),
        ("valid_psb_rle_cmyk.bin", CodecFormat::Psd),
        ("valid_psd_zip.bin", CodecFormat::Psd),
        ("valid_psb_zip_pred16.bin", CodecFormat::Psd),
    ];
    for (name, exp_fmt) in valid {
        let bytes = fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (fmt, _) = decode_auto(&bytes, &budget).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(fmt, exp_fmt, "{name}");
    }
    for name in [
        "b2_farbfeld_u32_max.bin",
        "b6_dds_dx10_array_bomb.bin",
        "b9_dds_bc7_reserved_mode.bin",
        "b5_psb_layer_u64_max.bin",
    ] {
        let bytes = fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(decode_auto(&bytes, &budget).is_err(), "{name} must fail");
    }
}
