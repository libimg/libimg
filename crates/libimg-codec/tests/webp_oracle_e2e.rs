#![cfg(feature = "webp")]
#![forbid(unsafe_code)]

//! Public-API end-to-end WebP conformance and differential oracle suite
//! (IETF RFC 6386 VP8 & IETF RFC 9649 RIFF/VP8X/ALPH/ANIM/ANMF/VP8L) against
//! `image-webp 0.2` and `image 0.25`.
//!
//! Strictly exercises `libimg-codec`'s public API (zero internal unit tests).

use std::io::Cursor;
use std::sync::Arc;

use image::{AnimationDecoder as _, ExtendedColorType, ImageDecoder as _, ImageEncoder as _};
use image_webp::{
    ColorType as IwColorType, LoopCount as IwLoopCount, WebPDecoder as IwDecoder,
    WebPEncoder as IwEncoder,
};
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, FrameBlend, FrameDisposal, ImageFrame, ImageSequence,
    LoopCount, build_minimal_exif_orientation, check_container_preflight, decode_auto,
    decode_frames, decode_frames_source, decode_webp, decode_webp_frames, encode_format,
    encode_frames, encode_frames_with_budget, encode_webp, encode_webp_frames, sniff_container,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, Orientation, PixelFormat, ResourceBudget, SampleType,
};
use libimg_io::StreamSource;

// ---------------------------------------------------------------------------
// Deterministic PRNG & RIFF container helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn riff_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if (payload.len() & 1) == 1 {
        out.push(0);
    }
    out
}

fn make_webp(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (tag, payload) in chunks {
        body.extend_from_slice(&riff_chunk(tag, payload));
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn make_vp8x(flags: u8, w: u32, h: u32) -> [u8; 10] {
    let wb = (w - 1).to_le_bytes();
    let hb = (h - 1).to_le_bytes();
    [flags, 0, 0, 0, wb[0], wb[1], wb[2], hb[0], hb[1], hb[2]]
}

fn make_anim(bgra: [u8; 4], loop_count: u16) -> [u8; 6] {
    let lb = loop_count.to_le_bytes();
    [bgra[0], bgra[1], bgra[2], bgra[3], lb[0], lb[1]]
}

fn make_anmf(rect: (u32, u32, u32, u32), delay_ms: u32, flags: u8, nested: &[u8]) -> Vec<u8> {
    let (x, y, w, h) = rect;
    let mut p = Vec::with_capacity(16 + nested.len());
    for v in [x / 2, y / 2, w - 1, h - 1, delay_ms] {
        p.extend_from_slice(&v.to_le_bytes()[..3]);
    }
    p.push(flags);
    p.extend_from_slice(nested);
    p
}

fn extract_chunk<'a>(webp: &'a [u8], want: &[u8; 4]) -> &'a [u8] {
    let mut pos = 12usize;
    while pos + 8 <= webp.len() {
        let tag = &webp[pos..pos + 4];
        let sz = u32::from_le_bytes(webp[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        if tag == want {
            return &webp[start..start + sz];
        }
        pos = start + sz + (sz & 1);
    }
    panic!("chunk {want:?} not found");
}

fn iw_decode_still(bytes: &[u8]) -> (u32, u32, bool, Vec<u8>) {
    let mut dec = IwDecoder::new(Cursor::new(bytes)).expect("image-webp open");
    let (w, h) = dec.dimensions();
    let has_alpha = dec.has_alpha();
    let mut buf = vec![0u8; dec.output_buffer_size().unwrap()];
    dec.read_image(&mut buf).expect("image-webp read_image");
    (w, h, has_alpha, buf)
}

fn assert_pixels_tol(
    actual: &[u8],
    expected: &[u8],
    bpp: usize,
    rgb_tol: u8,
    a_tol: u8,
    lbl: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{lbl}: byte len mismatch");
    for (px, (a, e)) in actual
        .chunks_exact(bpp)
        .zip(expected.chunks_exact(bpp))
        .enumerate()
    {
        for c in 0..3 {
            assert!(
                a[c].abs_diff(e[c]) <= rgb_tol,
                "{lbl} px{px} ch{c}: got {}, expected {} (tol {rgb_tol})",
                a[c],
                e[c]
            );
        }
        if bpp == 4 {
            assert!(
                a[3].abs_diff(e[3]) <= a_tol,
                "{lbl} px{px} alpha: got {}, expected {} (tol {a_tol})",
                a[3],
                e[3]
            );
        }
    }
}

fn make_u8_image(w: u32, h: u32, layout: ChannelLayout, data: Vec<u8>) -> DecodedImage {
    let fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut spec = ImageSpec::new(w, h, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    spec.color.alpha = if layout.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn make_solid_rgba(w: u32, h: u32, rgba: [u8; 4]) -> DecodedImage {
    make_u8_image(
        w,
        h,
        ChannelLayout::Rgba,
        rgba.repeat((w as usize) * (h as usize)),
    )
}

fn iw_encode_vp8l_chunk(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    IwEncoder::new(&mut out)
        .encode(rgba, w, h, IwColorType::Rgba8)
        .unwrap();
    extract_chunk(&out, b"VP8L").to_vec()
}

// ---------------------------------------------------------------------------
// Minimal programmatic RFC 9649 §3 VP8L bitstream builder (independent of
// `libimg-codec` internals) for exercising every transform/entropy corner case.
// ---------------------------------------------------------------------------

const CL_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

struct BitW {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitW {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }

    fn put(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.buf |= u64::from(val) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn put_vp8l_header(&mut self, w: u32, h: u32, alpha: bool, version: u32) {
        self.put(0x2F, 8);
        self.put(w - 1, 14);
        self.put(h - 1, 14);
        self.put(u32::from(alpha), 1);
        self.put(version, 3);
    }

    fn put_simple1(&mut self, sym: u8, force_8bit: bool) {
        self.put(1, 1);
        self.put(0, 1);
        if !force_8bit && sym <= 1 {
            self.put(0, 1);
            self.put(u32::from(sym), 1);
        } else {
            self.put(1, 1);
            self.put(u32::from(sym), 8);
        }
    }

    fn put_simple2(&mut self, s0: u8, s1: u8) {
        self.put(1, 1);
        self.put(1, 1);
        self.put(1, 1);
        self.put(u32::from(s0), 8);
        self.put(u32::from(s1), 8);
    }

    /// Write a fixed-width normal code-length code using raw literal lengths
    /// `0..=15` encoded with a uniform 4-bit code-length tree (symbols `0..=15`
    /// all have length 4, so `cl_code(v) = reverse4(v)`).
    fn put_normal_raw_lens(&mut self, lens: &[u8], use_max_sym: bool) {
        let mut cl_lens = [0u8; 19];
        for slot in &mut cl_lens[..16] {
            *slot = 4;
        }
        self.put(0, 1); // normal
        self.put(19 - 4, 4);
        for &idx in &CL_ORDER {
            self.put(u32::from(cl_lens[idx]), 3);
        }
        if use_max_sym {
            assert!(lens.len() >= 2);
            self.put(1, 1);
            // length_nbits = 2 + 2 * 5 = 12 (covers up to 4097).
            self.put(5, 3);
            self.put((lens.len() - 2) as u32, 12);
        } else {
            self.put(0, 1);
        }
        for &l in lens {
            assert!(l < 16);
            self.put(rev(u16::from(l), 4), 4);
        }
    }

    /// Write a uniform 8-bit prefix code over symbols `0..256` (for alphabet >= 256).
    fn put_flat_256(&mut self, alphabet_size: usize) {
        // Single-symbol code-length tree for length 8 when alphabet == 256,
        // or two-symbol {0, 8} when alphabet > 256.
        let mut cl_lens = [0u8; 19];
        if alphabet_size == 256 {
            cl_lens[8] = 1;
            self.put(0, 1);
            self.put(19 - 4, 4);
            for &idx in &CL_ORDER {
                self.put(u32::from(cl_lens[idx]), 3);
            }
            self.put(0, 1); // 256 reads of 0-bit symbol 8!
        } else {
            cl_lens[0] = 1;
            cl_lens[8] = 1;
            self.put(0, 1);
            self.put(19 - 4, 4);
            for &idx in &CL_ORDER {
                self.put(u32::from(cl_lens[idx]), 3);
            }
            self.put(0, 1);
            for i in 0..alphabet_size {
                self.put(u32::from(i < 256), 1);
            }
        }
    }

    /// Write a raw-literal entropy-coded image using flat 8-bit prefix codes.
    fn put_flat_image(&mut self, px: &[[u8; 4]], allow_meta: bool) {
        self.put(0, 1); // no color cache
        if allow_meta {
            self.put(0, 1); // no meta prefix
        }
        self.put_flat_256(280);
        self.put_flat_256(256);
        self.put_flat_256(256);
        self.put_flat_256(256);
        self.put_simple1(0, false);
        for &p in px {
            self.put(rev(u16::from(p[1]), 8), 8);
            self.put(rev(u16::from(p[0]), 8), 8);
            self.put(rev(u16::from(p[2]), 8), 8);
            self.put(rev(u16::from(p[3]), 8), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push(self.buf as u8);
        }
        self.out
    }
}

fn rev(code: u16, len: u32) -> u32 {
    u32::from(code.reverse_bits() >> (16 - len))
}

fn canonical_codes(lens: &[u8]) -> Vec<(u32, u32)> {
    let mut counts = [0u32; 16];
    let mut active = 0usize;
    for &l in lens {
        if l > 0 {
            counts[usize::from(l)] += 1;
            active += 1;
        }
    }
    let mut out = vec![(0u32, 0u32); lens.len()];
    if active <= 1 {
        return out;
    }
    let mut next = [0u32; 16];
    let mut code = 0u32;
    for l in 1..=15 {
        code = (code + counts[l - 1]) << 1;
        next[l] = code;
    }
    for (s, &l) in lens.iter().enumerate() {
        if l > 0 {
            let c = next[usize::from(l)] as u16;
            next[usize::from(l)] += 1;
            out[s] = (rev(c, u32::from(l)), u32::from(l));
        }
    }
    out
}

/// Build a balanced complete canonical code over `0..n` (lengths `k` and `k+1`).
fn balanced_lens(n: usize) -> Vec<u8> {
    assert!(n >= 2);
    let k = (usize::BITS - 1 - n.leading_zeros()) as usize;
    let extra = n - (1 << k);
    let short = n - 2 * extra;
    let mut lens = vec![0u8; n];
    for l in &mut lens[..short] {
        *l = k as u8;
    }
    for l in &mut lens[short..] {
        *l = (k + 1) as u8;
    }
    lens
}

fn lz77_prefix(val: u32) -> (usize, u32, u32) {
    let v = val - 1;
    if v < 4 {
        return (v as usize, 0, 0);
    }
    let hi = 31 - v.leading_zeros();
    let sec = (v >> (hi - 1)) & 1;
    let eb = hi - 1;
    ((2 * hi + sec) as usize, v & ((1 << eb) - 1), eb)
}

fn wrap_vp8l(payload: &[u8]) -> Vec<u8> {
    make_webp(&[(b"VP8L", payload)])
}

fn assert_vp8l_matches_oracle(webp: &[u8], lbl: &str) -> DecodedImage {
    let budget = ResourceBudget::default();
    let dec = decode_webp(webp, &budget).unwrap_or_else(|e| panic!("{lbl}: decode_webp: {e}"));
    let (ow, oh, oa, obuf) = iw_decode_still(webp);
    assert_eq!(dec.dimensions(), (ow, oh), "{lbl}: dims");
    let want_fmt = if oa {
        PixelFormat::RGBA8
    } else {
        PixelFormat::RGB8
    };
    assert_eq!(dec.pixel_format(), want_fmt, "{lbl}: format");
    assert_eq!(dec.data, obuf, "{lbl}: pixel mismatch vs image-webp");
    let dec_simd = libimg_codec::PreflightedBytes::check(webp, &budget)
        .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Webp, true))
        .unwrap_or_else(|e| panic!("{lbl}: decode_format_with_simd: {e}"));
    assert_eq!(dec_simd.data, dec.data, "{lbl}: simd vs scalar mismatch");
    dec
}

// ---------------------------------------------------------------------------
// 1. VP8 lossy conformance (modes, partitions 0..=7, loop filters, segments)
// ---------------------------------------------------------------------------

#[test]
fn e2e_vp8_lossy_modes_partitions_loop_filters_and_segmentation() {
    let budget = ResourceBudget::default();
    let fixtures: &[(&str, &[u8])] = &[
        ("vp8_1x1", VP8_1X1),
        ("vp8_1x17", VP8_1X17),
        ("vp8_17x1", VP8_17X1),
        ("vp8_2x2", VP8_2X2),
        ("vp8_15x15_q0", VP8_15X15_Q0),
        ("vp8_16x16_q99", VP8_16X16_Q99),
        ("vp8_32x32_normal_s0", VP8_32X32_NORMAL_S0),
        ("vp8_33x33_normal_s5", VP8_33X33_NORMAL_S5),
        ("vp8_33x34_simple_s7", VP8_33X34_SIMPLE_S7),
        ("vp8_34x33_simple_s3", VP8_34X33_SIMPLE_S3),
        ("vp8_33x145_part8", VP8_33X145_PART8),
        ("vp8_16x16_solid", VP8_16X16_SOLID),
        ("vp8_alph_33x31_lossless", VP8_ALPH_33X31_LOSSLESS),
        (
            "vp8_custom_all_modes_delta_seg",
            VP8_CUSTOM_ALL_MODES_DELTA_SEG,
        ),
        ("vp8_custom_lf0_seg_override", VP8_CUSTOM_LF0_SEG_OVERRIDE),
        ("vp8_custom_hev_boundaries", VP8_CUSTOM_HEV_BOUNDARIES),
        ("vp8_custom_cat6_valid", VP8_CUSTOM_CAT6_VALID),
        ("vp8_custom_all_skip_part8", VP8_CUSTOM_ALL_SKIP_PART8),
    ];

    for &(name, bytes) in fixtures {
        assert_eq!(sniff_container(bytes), ContainerKind::Webp, "{name}");
        let report = check_container_preflight(bytes, &budget).unwrap();
        assert_eq!(report.container, ContainerKind::Webp, "{name}");

        let (fmt, dec) = decode_auto(bytes, &budget).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(fmt, CodecFormat::Webp, "{name}");
        let (ow, oh, oa, obuf) = iw_decode_still(bytes);
        assert_eq!(dec.dimensions(), (ow, oh), "{name}: dims");
        assert_eq!(report.width, Some(ow), "{name}: preflight w");
        assert_eq!(report.height, Some(oh), "{name}: preflight h");
        let bpp = if oa { 4 } else { 3 };
        assert_eq!(
            dec.pixel_format(),
            if oa {
                PixelFormat::RGBA8
            } else {
                PixelFormat::RGB8
            },
            "{name}: fmt"
        );
        // Full-precision 14-bit ITU-R BT.601 vs image-webp mulhi: <= 1 LSB RGB, exact alpha.
        assert_pixels_tol(&dec.data, &obuf, bpp, 1, 0, name);

        // Also cross-check against `image` crate's WebPDecoder.
        let img_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(bytes)).unwrap();
        let mut img_buf = vec![0u8; img_dec.total_bytes() as usize];
        img_dec.read_image(&mut img_buf).unwrap();
        assert_pixels_tol(&dec.data, &img_buf, bpp, 1, 0, name);
    }

    // Extreme `dct_cat6 = +/-2114` at `q = 127` + max deltas exercises the
    // overflow-free `i64` 4x4 IDCT fallback (and `version = 3` + simple LF 63).
    let ext = decode_webp(VP8_CUSTOM_CAT6_EXTREME, &budget).unwrap();
    assert_eq!(ext.dimensions(), (16, 16));
    assert_eq!(ext.pixel_format(), PixelFormat::RGB8);
    assert_eq!(ext.data.len(), 16 * 16 * 3);

    // Strip the 8 empty 4-byte flushed token partitions of `VP8_CUSTOM_ALL_SKIP_PART8`
    // down to truly 0-byte partitions (7 * 3 zero-length entries, 0 token bytes).
    let vp8 = extract_chunk(VP8_CUSTOM_ALL_SKIP_PART8, b"VP8 ");
    let tag = u32::from_le_bytes([vp8[0], vp8[1], vp8[2], 0]);
    let part0_sz = (tag >> 5) as usize;
    let mut zero_parts = vp8[..10 + part0_sz].to_vec();
    zero_parts.extend_from_slice(&[0u8; 7 * 3]);
    let zero_webp = make_webp(&[(b"VP8 ", &zero_parts)]);
    let dec_zero = decode_webp(&zero_webp, &budget).unwrap();
    let dec_orig = decode_webp(VP8_CUSTOM_ALL_SKIP_PART8, &budget).unwrap();
    assert_eq!(dec_zero.data, dec_orig.data);

    // `show_frame = 0` on a valid keyframe still decodes identically.
    let mut hidden = VP8_16X16_SOLID.to_vec();
    hidden[20] &= !0x10;
    assert_eq!(
        decode_webp(&hidden, &budget).unwrap().data,
        decode_webp(VP8_16X16_SOLID, &budget).unwrap().data
    );

    // Real libwebp method=6 VP8L fixture is bit-exact.
    assert_vp8l_matches_oracle(VP8L_49X37_M6, "vp8l_49x37_m6");
}

// ---------------------------------------------------------------------------
// 2. VP8 + ALPH (raw & lossless VP8L, all 4 filter modes, flag combinations)
// ---------------------------------------------------------------------------

#[test]
fn e2e_vp8_plus_alph_raw_and_lossless_all_filters() {
    let budget = ResourceBudget::default();
    let mut rng = Rng(0xA1F4_2026);
    let bases: &[(&str, u32, u32, &[u8])] = &[
        ("1x1", 1, 1, VP8_1X1),
        ("1x17", 1, 17, VP8_1X17),
        ("17x1", 17, 1, VP8_17X1),
        ("2x2", 2, 2, VP8_2X2),
        ("15x15", 15, 15, VP8_15X15_Q0),
        ("33x33", 33, 33, VP8_33X33_NORMAL_S5),
    ];

    for &(name, w, h, base) in bases {
        let vp8 = extract_chunk(base, b"VP8 ");
        let n = (w as usize) * (h as usize);
        let deltas: Vec<u8> = (0..n).map(|_| rng.next_u8()).collect();
        let vp8x = make_vp8x(0x10, w, h);

        // Encode `deltas` into the green channel of a VP8L image (both via
        // `image-webp` and via our own `encode_webp`) and strip the 5-byte header.
        let mut green_rgba = Vec::with_capacity(n * 4);
        for &d in &deltas {
            green_rgba.extend_from_slice(&[0, d, 0, 255]);
        }
        let iw_vp8l = iw_encode_vp8l_chunk(w, h, &green_rgba);
        let our_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
        let our_webp = encode_webp(&our_spec, &green_rgba).unwrap();
        let our_vp8l = extract_chunk(&our_webp, b"VP8L");

        for filter in 0u8..=3 {
            // Raw ALPH (comp = 0)
            let mut raw_alph = Vec::with_capacity(1 + n);
            raw_alph.push(filter << 2);
            raw_alph.extend_from_slice(&deltas);
            let raw_webp = make_webp(&[(b"VP8X", &vp8x), (b"ALPH", &raw_alph), (b"VP8 ", vp8)]);
            let dec_raw = decode_webp(&raw_webp, &budget).unwrap();
            let (_, _, oa, obuf) = iw_decode_still(&raw_webp);
            assert!(oa);
            assert_eq!(dec_raw.pixel_format(), PixelFormat::RGBA8);
            assert_pixels_tol(
                &dec_raw.data,
                &obuf,
                4,
                1,
                0,
                &format!("raw alph {name} f={filter}"),
            );

            // Lossless ALPH (comp = 1) from both `image-webp` and `libimg` streams.
            for (src_lbl, stream) in [("iw", &iw_vp8l[5..]), ("ours", &our_vp8l[5..])] {
                let mut ll_alph = Vec::with_capacity(1 + stream.len());
                ll_alph.push((filter << 2) | 1);
                ll_alph.extend_from_slice(stream);
                let ll_webp = make_webp(&[(b"VP8X", &vp8x), (b"ALPH", &ll_alph), (b"VP8 ", vp8)]);
                let dec_ll = decode_webp(&ll_webp, &budget).unwrap();
                assert_eq!(
                    dec_ll.data, dec_raw.data,
                    "lossless alph ({src_lbl}) {name} f={filter} vs raw"
                );
                let (_, _, _, ll_obuf) = iw_decode_still(&ll_webp);
                assert_pixels_tol(
                    &dec_ll.data,
                    &ll_obuf,
                    4,
                    1,
                    0,
                    &format!("ll alph ({src_lbl}) {name} f={filter}"),
                );
            }
        }
    }

    // ALPH reserved bits (0xC0) and preprocessing=1 (0x10) ignored per RFC 9649 §2.7.1.2.
    let vp8_2 = extract_chunk(VP8_2X2, b"VP8 ");
    let vp8x_a = make_vp8x(0x10, 2, 2);
    let alph_plain = [0x04u8, 10, 20, 30, 40];
    let alph_rsv = [0xD4u8, 10, 20, 30, 40];
    let d_plain = decode_webp(
        &make_webp(&[(b"VP8X", &vp8x_a), (b"ALPH", &alph_plain), (b"VP8 ", vp8_2)]),
        &budget,
    )
    .unwrap();
    let d_rsv = decode_webp(
        &make_webp(&[(b"VP8X", &vp8x_a), (b"ALPH", &alph_rsv), (b"VP8 ", vp8_2)]),
        &budget,
    )
    .unwrap();
    assert_eq!(d_plain.data, d_rsv.data);

    // VP8X alpha=1 + bare VP8 (no ALPH) -> RGBA8 with alpha = 255.
    let bare_a = decode_webp(&make_webp(&[(b"VP8X", &vp8x_a), (b"VP8 ", vp8_2)]), &budget).unwrap();
    assert_eq!(bare_a.pixel_format(), PixelFormat::RGBA8);
    assert!(bare_a.data.as_chunks::<4>().0.iter().all(|p| p[3] == 255));

    // VP8X alpha=0 + ALPH + VP8 -> RGB8 (ALPH ignored).
    let vp8x_noa = make_vp8x(0x00, 2, 2);
    let ign_a = decode_webp(
        &make_webp(&[
            (b"VP8X", &vp8x_noa),
            (b"ALPH", &alph_plain),
            (b"VP8 ", vp8_2),
        ]),
        &budget,
    )
    .unwrap();
    assert_eq!(ign_a.pixel_format(), PixelFormat::RGB8);
    assert_eq!(ign_a.data, decode_webp(VP8_2X2, &budget).unwrap().data);

    // VP8X alpha=0 + VP8L (alpha_is_used=1) -> RGB8; VP8X alpha=1 + ALPH + VP8L -> VP8L alpha kept.
    let rgba = [10u8, 20, 30, 77, 40, 50, 60, 88, 70, 80, 90, 99, 1, 2, 3, 4];
    let vp8l_rgba = iw_encode_vp8l_chunk(2, 2, &rgba);
    let d_noa = decode_webp(
        &make_webp(&[(b"VP8X", &vp8x_noa), (b"VP8L", &vp8l_rgba)]),
        &budget,
    )
    .unwrap();
    assert_eq!(d_noa.pixel_format(), PixelFormat::RGB8);
    assert_eq!(d_noa.data, [10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3]);

    let d_keep = decode_webp(
        &make_webp(&[
            (b"VP8X", &vp8x_a),
            (b"ALPH", &alph_plain),
            (b"VP8L", &vp8l_rgba),
        ]),
        &budget,
    )
    .unwrap();
    assert_eq!(d_keep.data, rgba);

    // VP8X alpha=1 + VP8L (alpha_is_used=0) -> RGBA8 with alpha = 255.
    let rgb = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3];
    let mut rgb_w = Vec::new();
    IwEncoder::new(&mut rgb_w)
        .encode(&rgb, 2, 2, IwColorType::Rgb8)
        .unwrap();
    let vp8l_rgb = extract_chunk(&rgb_w, b"VP8L");
    let d_up = decode_webp(
        &make_webp(&[(b"VP8X", &vp8x_a), (b"VP8L", vp8l_rgb)]),
        &budget,
    )
    .unwrap();
    assert_eq!(d_up.pixel_format(), PixelFormat::RGBA8);
    assert_eq!(
        d_up.data,
        [
            10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 1, 2, 3, 255
        ]
    );
}

// ---------------------------------------------------------------------------
// 3. VP8L all 4 transforms (Predictor 0..=13, Color, SubtractGreen, Palette)
// ---------------------------------------------------------------------------

#[test]
fn e2e_vp8l_all_four_transforms_and_odd_dims() {
    let mut rng = Rng(0x5081_7701);

    // All 14 predictor modes individually across odd dims & size_bits 2 and 9.
    for mode in 0u8..14 {
        for &(w, h, sbits) in &[
            (1u32, 1u32, 2u32),
            (1, 5, 2),
            (5, 1, 2),
            (2, 2, 2),
            (3, 3, 2),
            (7, 5, 9),
        ] {
            let tw = (w as usize).div_ceil(1 << sbits);
            let th = (h as usize).div_ceil(1 << sbits);
            let modes = vec![[0u8, mode, 0, 255]; tw * th];
            let px: Vec<[u8; 4]> = (0..(w * h) as usize)
                .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
                .collect();
            let mut bw = BitW::new();
            bw.put_vp8l_header(w, h, true, 0);
            bw.put(1, 1);
            bw.put(0, 2); // Predictor
            bw.put(sbits - 2, 3);
            bw.put_flat_image(&modes, false);
            bw.put(0, 1);
            bw.put_flat_image(&px, true);
            assert_vp8l_matches_oracle(
                &wrap_vp8l(&bw.finish()),
                &format!("pred m={mode} {w}x{h} sb={sbits}"),
            );
        }
    }

    // Mixed 14 predictor modes in one 17x19 image (size_bits = 2 -> 5x5 = 25 blocks).
    {
        let (w, h, sbits) = (17u32, 19u32, 2u32);
        let modes: Vec<[u8; 4]> = (0..25).map(|i| [0, (i % 14) as u8, 0, 255]).collect();
        let px: Vec<[u8; 4]> = (0..(w * h) as usize)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        bw.put(1, 1);
        bw.put(0, 2);
        bw.put(sbits - 2, 3);
        bw.put_flat_image(&modes, false);
        bw.put(0, 1);
        bw.put_flat_image(&px, true);
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "pred mixed 17x19");
    }

    // Explicit mode 13 ClampAddSubtractHalf negative odd truncation toward zero:
    // TL=101, T=100, L=100 -> avg=100, 100 + (100 - 101)/2 = 100 (NOT 99!).
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(2, 2, true, 0);
        bw.put(1, 1);
        bw.put(0, 2);
        bw.put(0, 3);
        bw.put_flat_image(&[[0, 13, 0, 255]], false);
        bw.put(0, 1);
        // Residuals: (0,0) -> 101 (pred [0,0,0,255]), (1,0) -> 100 (L=101, res=255),
        // (0,1) -> 100 (T=101, res=255), (1,1) -> res=0.
        bw.put_flat_image(
            &[
                [101, 101, 101, 101u8.wrapping_sub(255)],
                [255, 255, 255, 255],
                [255, 255, 255, 255],
                [0, 0, 0, 0],
            ],
            true,
        );
        let dec = assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "pred13 trunc zero");
        assert_eq!(&dec.data[12..16], &[100, 100, 100, 100]);
    }

    // Explicit rightmost-column TR = cur[0] wrap-around (mode 3 on 2x2).
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(2, 2, true, 0);
        bw.put(1, 1);
        bw.put(0, 2);
        bw.put(0, 3);
        bw.put_flat_image(&[[0, 3, 0, 255]], false);
        bw.put(0, 1);
        // (0,0)=[10,20,30,255], (1,0)=[50,60,70,255], (0,1)=[15,25,35,200], (1,1)=TR+[1,2,3,4].
        bw.put_flat_image(
            &[
                [10, 20, 30, 0],
                [40, 40, 40, 0],
                [5, 5, 5, 200u8.wrapping_sub(255)],
                [1, 2, 3, 4],
            ],
            true,
        );
        let dec = assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "pred3 TR wrap");
        assert_eq!(&dec.data[12..16], &[16, 27, 38, 204]);
    }

    // Color transform with extreme signed i8 coefficients (-128, -1, 0, 1, 32, 127).
    {
        let (w, h, sbits) = (11u32, 9u32, 2u32); // 3x3 blocks
        let ctes = [
            [128u8, 127, 128, 255],
            [255, 1, 32, 255],
            [127, 128, 127, 255],
            [0, 0, 0, 255],
            [32, 224, 64, 255],
            [192, 95, 200, 255],
            [1, 255, 128, 255],
            [127, 32, 255, 255],
            [63, 193, 17, 255],
        ];
        let px: Vec<[u8; 4]> = (0..(w * h) as usize)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        bw.put(1, 1);
        bw.put(1, 2); // Color
        bw.put(sbits - 2, 3);
        bw.put_flat_image(&ctes, false);
        bw.put(0, 1);
        bw.put_flat_image(&px, true);
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "color extreme 11x9");
    }

    // SubtractGreen wrapping mod 256 (both RGB and RGBA).
    for alpha in [false, true] {
        let px: Vec<[u8; 4]> = (0..35)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        let mut bw = BitW::new();
        bw.put_vp8l_header(7, 5, alpha, 0);
        bw.put(1, 1);
        bw.put(2, 2); // SubtractGreen
        bw.put(0, 1);
        bw.put_flat_image(&px, true);
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), &format!("subgreen a={alpha}"));
    }

    // ColorIndexing across all 4 width_bits (palette sizes 1,2,3,4,5,16,17,256),
    // odd widths, wrapping deltas, AND out-of-range indices -> [0,0,0,0].
    for &pal_sz in &[1usize, 2, 3, 4, 5, 16, 17, 256] {
        let wbits = if pal_sz <= 2 {
            3
        } else if pal_sz <= 4 {
            2
        } else if pal_sz <= 16 {
            1
        } else {
            0
        };
        let deltas: Vec<[u8; 4]> = (0..pal_sz)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        for &w in &[1u32, 2, 3, 5, 7, 8, 9, 15, 17] {
            let h = 3u32;
            let pw = (w as usize).div_ceil(1 << wbits);
            // Random full-byte green includes out-of-range indices (e.g. >= pal_sz).
            let px: Vec<[u8; 4]> = (0..pw * h as usize)
                .map(|i| [0, if i == 0 { 0xFF } else { rng.next_u8() }, 0, 255])
                .collect();
            let mut bw = BitW::new();
            bw.put_vp8l_header(w, h, true, 0);
            bw.put(1, 1);
            bw.put(3, 2); // ColorIndexing
            bw.put((pal_sz - 1) as u32, 8);
            bw.put_flat_image(&deltas, false);
            bw.put(0, 1);
            bw.put_flat_image(&px, true);
            let dec = assert_vp8l_matches_oracle(
                &wrap_vp8l(&bw.finish()),
                &format!("palette sz={pal_sz} w={w}"),
            );
            if matches!(pal_sz, 1 | 3 | 5 | 17) {
                // First packed byte is 0xFF -> index >= pal_sz -> transparent black!
                assert_eq!(&dec.data[0..4], &[0, 0, 0, 0], "oob pal sz={pal_sz} w={w}");
            }
        }
    }

    // All 4 transforms combined in two orders:
    // (a) SubtractGreen -> Predictor -> Color -> ColorIndexing
    // (b) ColorIndexing (4 colors, width_bits=2) -> SubtractGreen -> Predictor -> Color
    for palette_first in [false, true] {
        let (w, h) = (13u32, 7u32);
        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        let mut cw = w as usize;
        let pal_deltas = [
            [11u8, 22, 33, 44],
            [100, 200, 50, 150],
            [77, 88, 99, 10],
            [250, 13, 127, 64],
        ];
        if palette_first {
            bw.put(1, 1);
            bw.put(3, 2);
            bw.put(3, 8);
            bw.put_flat_image(&pal_deltas, false);
            cw = cw.div_ceil(4);
        }
        bw.put(1, 1);
        bw.put(2, 2); // SubtractGreen
        let tw = cw.div_ceil(4);
        let th = (h as usize).div_ceil(4);
        let modes: Vec<[u8; 4]> = (0..tw * th)
            .map(|i| [0, ((i * 5 + 3) % 14) as u8, 0, 255])
            .collect();
        bw.put(1, 1);
        bw.put(0, 2); // Predictor
        bw.put(0, 3);
        bw.put_flat_image(&modes, false);
        let ctes: Vec<[u8; 4]> = (0..tw * th)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), 255])
            .collect();
        bw.put(1, 1);
        bw.put(1, 2); // Color
        bw.put(0, 3);
        bw.put_flat_image(&ctes, false);
        if !palette_first {
            bw.put(1, 1);
            bw.put(3, 2);
            bw.put(3, 8);
            bw.put_flat_image(&pal_deltas, false);
            cw = cw.div_ceil(4);
        }
        bw.put(0, 1);
        let px: Vec<[u8; 4]> = (0..cw * h as usize)
            .map(|_| [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()])
            .collect();
        bw.put_flat_image(&px, true);
        assert_vp8l_matches_oracle(
            &wrap_vp8l(&bw.finish()),
            &format!("all4 palette_first={palette_first}"),
        );
    }
}

// ---------------------------------------------------------------------------
// 4. VP8L color cache (1..=11), LZ77 (all 120 dist codes, len=4096), Huffman
// ---------------------------------------------------------------------------

#[test]
fn e2e_vp8l_color_cache_lz77_distance_map_and_prefix_codes() {
    let mut rng = Rng(0xCACE_1277);

    // Color cache across ALL valid bit widths 1..=11, mixing literals, cache hits
    // (including initial zero slot), dist=1, non-overlapping, and overlapping LZ77.
    for cbits in 1u32..=11 {
        let csize = 1usize << cbits;
        let g_alpha = 280 + csize;
        let g_lens = balanced_lens(g_alpha);
        let g_codes = canonical_codes(&g_lens);
        let d_lens = balanced_lens(40);
        let d_codes = canonical_codes(&d_lens);
        let (w, h) = (12u32, 4u32);
        let total = (w * h) as usize;

        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        bw.put(0, 1); // no transforms
        bw.put(1, 1);
        bw.put(cbits, 4);
        bw.put(0, 1); // no meta
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_normal_raw_lens(&d_lens, false);

        let mut pos = 0usize;
        let emit_lit = |bw: &mut BitW, p: [u8; 4]| {
            let (b, l) = g_codes[usize::from(p[1])];
            bw.put(b, l);
            bw.put(rev(u16::from(p[0]), 8), 8);
            bw.put(rev(u16::from(p[2]), 8), 8);
            bw.put(rev(u16::from(p[3]), 8), 8);
        };
        let emit_ref = |bw: &mut BitW, len: u32, dist_code: u32| {
            let (lp, le, leb) = lz77_prefix(len);
            let (b, l) = g_codes[256 + lp];
            bw.put(b, l);
            bw.put(le, leb);
            let (dp, de, deb) = lz77_prefix(dist_code);
            let (db, dl) = d_codes[dp];
            bw.put(db, dl);
            bw.put(de, deb);
        };
        // Initial zero-slot cache lookup at pos 0.
        let (b, l) = g_codes[280];
        bw.put(b, l);
        pos += 1;
        // 6 random literals.
        for _ in 0..6 {
            emit_lit(
                &mut bw,
                [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()],
            );
            pos += 1;
        }
        // dist = 1 (code 2), len = 5.
        emit_ref(&mut bw, 5, 2);
        pos += 5;
        // overlapping dist = 3 (code 123), len = 10.
        emit_ref(&mut bw, 10, 123);
        pos += 10;
        // non-overlapping dist = 18 (code 138), len = 6.
        emit_ref(&mut bw, 6, 138);
        pos += 6;
        // Mix cache probes (including last slot csize-1) and literals to end.
        while pos < total {
            if pos.is_multiple_of(2) {
                let slot = if pos + 2 >= total {
                    csize - 1
                } else {
                    rng.next_usize(csize)
                };
                let (cb, cl) = g_codes[280 + slot];
                bw.put(cb, cl);
            } else {
                emit_lit(
                    &mut bw,
                    [rng.next_u8(), rng.next_u8(), rng.next_u8(), rng.next_u8()],
                );
            }
            pos += 1;
        }
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), &format!("cache bits={cbits}"));
    }

    // All 120 distance-map entries + dist_code 121 and 270 on a 20x15 image
    // (seed 160 distinct literals so max offset 8 + 7*20 = 148 <= pos).
    {
        let (w, h) = (20u32, 15u32);
        let g_lens = balanced_lens(280);
        let g_codes = canonical_codes(&g_lens);
        let d_lens = balanced_lens(40);
        let d_codes = canonical_codes(&d_lens);
        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_normal_raw_lens(&d_lens, false);
        for i in 0..160u32 {
            let p = [i as u8, (i * 3) as u8, (i * 7) as u8, (255 - i) as u8];
            let (b, l) = g_codes[usize::from(p[1])];
            bw.put(b, l);
            bw.put(rev(u16::from(p[0]), 8), 8);
            bw.put(rev(u16::from(p[2]), 8), 8);
            bw.put(rev(u16::from(p[3]), 8), 8);
        }
        // Emit 120 backrefs (len=1) for dist_code 1..=120, plus 20 for 121..=140.
        for dc in 1u32..=140 {
            let (b, l) = g_codes[256]; // len = 1
            bw.put(b, l);
            let (dp, de, deb) = lz77_prefix(dc);
            let (db, dl) = d_codes[dp];
            bw.put(db, dl);
            bw.put(de, deb);
        }
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "all 120 dist codes");
    }

    // Narrow images (width 1, 2, 3, 6) where `xi + yi * width < 1` clamps to `dist = 1`
    // (RFC 9649 §3.5.2 `dist_code = 80` is `(-7, 1)`).
    for &w in &[1u32, 2, 3, 6] {
        let g_lens = balanced_lens(280);
        let g_codes = canonical_codes(&g_lens);
        let d_lens = balanced_lens(40);
        let d_codes = canonical_codes(&d_lens);
        let h = 2u32;
        let total = (w * h) as usize;
        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_normal_raw_lens(&d_lens, false);
        // First pixel literal [12, 34, 56, 78], rest copied with dist_code 80 ((-7, 1) -> <= 0 -> 1).
        let (b, l) = g_codes[34];
        bw.put(b, l);
        bw.put(rev(12, 8), 8);
        bw.put(rev(56, 8), 8);
        bw.put(rev(78, 8), 8);
        let (lp, le, leb) = lz77_prefix((total - 1) as u32);
        let (lb, ll) = g_codes[256 + lp];
        bw.put(lb, ll);
        bw.put(le, leb);
        let (dp, de, deb) = lz77_prefix(80);
        let (db, dl) = d_codes[dp];
        bw.put(db, dl);
        bw.put(de, deb);
        let dec =
            assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), &format!("dist clamp w={w}"));
        assert!(
            dec.data
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&p| p == [12, 34, 56, 78])
        );
    }

    // Max LZ77 match length 4096 (prefix code 23, 10 extra bits = 1023) on 4099x1
    // with overlapping dist = 3.
    {
        let g_lens = balanced_lens(280);
        let g_codes = canonical_codes(&g_lens);
        let mut bw = BitW::new();
        bw.put_vp8l_header(4099, 1, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        // dist_code = 123 (dist = 3) -> prefix code via simple1.
        let (dp, de, deb) = lz77_prefix(123);
        bw.put_simple1(dp as u8, true);
        for p in [[1u8, 2, 3, 255], [40, 50, 60, 128], [200, 210, 220, 0]] {
            let (b, l) = g_codes[usize::from(p[1])];
            bw.put(b, l);
            bw.put(rev(u16::from(p[0]), 8), 8);
            bw.put(rev(u16::from(p[2]), 8), 8);
            bw.put(rev(u16::from(p[3]), 8), 8);
        }
        let (lp, le, leb) = lz77_prefix(4096);
        assert_eq!((lp, le, leb), (23, 1023, 10));
        let (lb, ll) = g_codes[256 + lp];
        bw.put(lb, ll);
        bw.put(le, leb);
        bw.put(de, deb);
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "lz77 max len 4096");
    }

    // Simple 2-symbol sorted (s0 < s1), reversed (s0 > s1), and duplicate (s0 == s1), plus
    // simple 1-sym 1-bit & 8-bit. RFC 9649 §3.7.2.1.1 sets `code_lengths[s0] = 1;
    // code_lengths[s1] = 1;`, so canonical ordering assigns `0` to `min(s0, s1)` and duplicate
    // symbols collapse to a single 0-bit leaf (both verified bit-exact vs libwebp 1.6.0;
    // image-webp 0.2 does not sort reversed pairs and rejects duplicate pairs, so compare the
    // sorted case against image-webp and all three against the exact RFC 9649 output).
    for (s0, s1, dup, vs_iw) in [
        (10u8, 200u8, false, true),
        (200, 10, false, false),
        (200, 10, true, false),
    ] {
        let mut bw = BitW::new();
        bw.put_vp8l_header(4, 1, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_simple2(s0, s1);
        if dup {
            bw.put_simple2(77, 77); // duplicate: single leaf 77 (0 bits)
        } else {
            bw.put_simple1(77, true);
        }
        bw.put_simple1(1, false); // 1-bit
        bw.put_simple1(0, true); // 8-bit
        bw.put_simple1(0, false);
        for bit in [0u32, 1, 1, 0] {
            bw.put(bit, 1);
        }
        let webp = wrap_vp8l(&bw.finish());
        let dec = if vs_iw {
            assert_vp8l_matches_oracle(&webp, "simple2 sorted")
        } else {
            decode_webp(&webp, &ResourceBudget::default()).unwrap()
        };
        assert_eq!(
            dec.data,
            [77, 10, 1, 0, 77, 200, 1, 0, 77, 200, 1, 0, 77, 10, 1, 0]
        );
    }

    // Normal single-symbol prefix code for cache symbol 280 (len=1, 0 bits consumed).
    {
        let mut g_lens = vec![0u8; 282];
        g_lens[280] = 1;
        let mut bw = BitW::new();
        bw.put_vp8l_header(3, 2, true, 0);
        bw.put(0, 1);
        bw.put(1, 1);
        bw.put(1, 4); // cache_bits = 1
        bw.put(0, 1);
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_simple1(0, false);
        bw.put_simple1(0, false);
        bw.put_simple1(0, false);
        bw.put_simple1(0, false);
        let dec = assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "normal single sym 280");
        assert_eq!(dec.data, vec![0u8; 3 * 2 * 4]);
    }

    // RLE code 16 BEFORE any nonzero code length (repeats 8 per RFC 9649 §3.7.2.1.2)
    // + RLE 17 (zeros) + RLE 18 (zeros) + `use_length = 1` (`max_symbol`).
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(4, 1, false, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        // Green: 256 symbols of length 8 coded purely as 42 * (code 16, +3 = 6) + (code 16, +1 = 4)
        // = 256, using single-symbol CL tree {16: 1} and `use_length = 1, max_symbol = 43`!
        let mut cl_lens = [0u8; 19];
        cl_lens[16] = 1;
        bw.put(0, 1);
        bw.put(19 - 4, 4);
        for &idx in &CL_ORDER {
            bw.put(u32::from(cl_lens[idx]), 3);
        }
        bw.put(1, 1); // use_length = 1
        bw.put(2, 3); // nbits = 2 + 4 = 6
        bw.put(43 - 2, 6);
        for _ in 0..42 {
            bw.put(3, 2); // repeat 6
        }
        bw.put(1, 2); // repeat 4
        bw.put_simple1(5, true);
        bw.put_simple1(9, true);
        bw.put_simple1(255, true);
        bw.put_simple1(0, false);
        for g in [0u16, 42, 128, 255] {
            bw.put(rev(g, 8), 8);
        }
        let dec = assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "rle16 initial 8 + max_sym");
        assert_eq!(dec.data, [5, 0, 9, 5, 42, 9, 5, 128, 9, 5, 255, 9]);
    }

    // Deep 15-bit canonical Huffman tree (lengths 1,2,3,...,14,15,15) exercising
    // secondary subtables beyond the 10-bit root table in both fast and tail loops.
    {
        let mut g_lens = vec![0u8; 16];
        for (i, slot) in g_lens[..15].iter_mut().enumerate() {
            *slot = (i + 1) as u8;
        }
        g_lens[15] = 15;
        let g_codes = canonical_codes(&g_lens);
        let mut bw = BitW::new();
        bw.put_vp8l_header(64, 1, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_normal_raw_lens(&g_lens, true); // use_length = 1, max_symbol = 16
        bw.put_normal_raw_lens(&g_lens, true);
        bw.put_normal_raw_lens(&g_lens, true);
        bw.put_normal_raw_lens(&g_lens, true);
        bw.put_simple1(0, false);
        for i in 0..64usize {
            for ch in 0..4usize {
                let s = (i + ch * 5) % 16;
                let (b, l) = g_codes[s];
                bw.put(b, l);
            }
        }
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "deep 15-bit huffman");
    }
}

// ---------------------------------------------------------------------------
// 5. VP8L spatial meta-prefix codes
// ---------------------------------------------------------------------------

#[test]
fn e2e_vp8l_spatial_meta_prefix_codes() {
    // (a) `use_meta = 1` with `num_groups = 1` and `prefix_bits = 9`.
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(5, 3, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(1, 1); // use_meta
        bw.put(7, 3); // prefix_bits = 9
        bw.put_flat_image(&[[0, 0, 0, 255]], false);
        bw.put_simple1(20, true);
        bw.put_simple1(10, true);
        bw.put_simple1(30, true);
        bw.put_simple1(40, true);
        bw.put_simple1(0, false);
        let dec = assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "meta single group pb=9");
        assert_eq!(dec.data, [10u8, 20, 30, 40].repeat(15));
    }

    // (b) `prefix_bits = 2` on 10x6 (3x2 meta blocks), sparse IDs (0, 2, 3; 1 unused),
    // trivial group, trivial-literal group, non-trivial group with color cache +
    // LZ77 backref spanning across meta-prefix block and row boundaries!
    {
        let (w, h) = (10u32, 6u32);
        let meta = [
            [0u8, 0, 0, 255], // (0,0): trivial solid [11, 22, 33, 255]
            [0, 2, 0, 255],   // (1,0): full group (emits literals + cross-row backref)
            [0, 3, 0, 255],   // (2,0): trivial-literal (R=9, B=8, A=200, G in {50, 60})
            [0, 3, 0, 255],   // (0,1)
            [0, 0, 0, 255],   // (1,1)
            [0, 2, 0, 255],   // (2,1)
        ];
        let g_lens = balanced_lens(284); // cache_bits = 2
        let g_codes = canonical_codes(&g_lens);
        let mut bw = BitW::new();
        bw.put_vp8l_header(w, h, true, 0);
        bw.put(0, 1);
        bw.put(1, 1);
        bw.put(2, 4); // cache_bits = 2
        bw.put(1, 1); // use_meta
        bw.put(0, 3); // prefix_bits = 2
        bw.put_flat_image(&meta, false);

        // Group 0: trivial [11, 22, 33, 255]
        bw.put_simple1(22, true);
        bw.put_simple1(11, true);
        bw.put_simple1(33, true);
        bw.put_simple1(255, true);
        bw.put_simple1(0, false);
        // Group 1: unused dummy
        for _ in 0..5 {
            bw.put_simple1(0, false);
        }
        // Group 2: full with dist_code = 2 (dist = 1)
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_flat_256(256);
        bw.put_simple1(1, false); // prefix 1 -> dist_code 2 -> (1,0) -> dist 1
        // Group 3: trivial-literal G in {50, 60}
        bw.put_simple2(50, 60);
        bw.put_simple1(9, true);
        bw.put_simple1(8, true);
        bw.put_simple1(200, true);
        bw.put_simple1(0, false);

        let mut pos = 0usize;
        let total = (w * h) as usize;
        while pos < total {
            let x = pos % (w as usize);
            let y = pos / (w as usize);
            let gi = meta[(y >> 2) * 3 + (x >> 2)][1];
            match gi {
                0 => pos += 1,
                2 => {
                    if pos == 4 {
                        // Emit a 27-pixel backref jumping from (4,0) to (1,3) across 3 rows!
                        let (lp, le, leb) = lz77_prefix(27);
                        let (b, l) = g_codes[256 + lp];
                        bw.put(b, l);
                        bw.put(le, leb);
                        pos += 27;
                    } else if pos.is_multiple_of(3) {
                        // Cache lookup
                        let (b, l) = g_codes[280 + (pos % 4)];
                        bw.put(b, l);
                        pos += 1;
                    } else {
                        let (b, l) = g_codes[(pos * 7) & 255];
                        bw.put(b, l);
                        bw.put(rev((pos * 3) as u16 & 255, 8), 8);
                        bw.put(rev((pos * 5) as u16 & 255, 8), 8);
                        bw.put(rev(180, 8), 8);
                        pos += 1;
                    }
                }
                3 => {
                    bw.put((pos & 1) as u32, 1);
                    pos += 1;
                }
                _ => unreachable!(),
            }
        }
        assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "meta sparse cross-row backref");
    }

    // (c) 16-bit meta-prefix index > 255 (`r = 1, g = 0` -> group 256), `prefix_bits = 3`.
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(9, 1, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(1, 1);
        bw.put(1, 3); // prefix_bits = 3 (block 8 -> 2x1 meta blocks)
        bw.put_flat_image(&[[0, 0, 0, 255], [1, 0, 0, 255]], false);
        for g in 0..=256usize {
            if g == 0 {
                bw.put_simple1(1, false);
                bw.put_simple1(2, true);
                bw.put_simple1(3, true);
                bw.put_simple1(255, true);
                bw.put_simple1(0, false);
            } else if g == 256 {
                bw.put_simple1(99, true);
                bw.put_simple1(88, true);
                bw.put_simple1(77, true);
                bw.put_simple1(66, true);
                bw.put_simple1(0, false);
            } else {
                for _ in 0..5 {
                    bw.put_simple1(0, false);
                }
            }
        }
        let dec = assert_vp8l_matches_oracle(&wrap_vp8l(&bw.finish()), "meta 16-bit group 256");
        assert_eq!(&dec.data[0..4], &[2, 1, 3, 255]);
        assert_eq!(&dec.data[32..36], &[88, 99, 77, 66]);
    }
}

// ---------------------------------------------------------------------------
// 6. VP8X metadata (ICCP, EXIF, XMP ), unknown chunks, RIFF boundary edges
// ---------------------------------------------------------------------------

#[test]
fn e2e_vp8x_metadata_iccp_exif_xmp_and_container_edges() {
    let budget = ResourceBudget::default();
    let rgba = [
        12u8, 34, 56, 78, 90, 12, 34, 56, 78, 90, 12, 34, 56, 78, 90, 255,
    ];
    let vp8l = iw_encode_vp8l_chunk(2, 2, &rgba);

    // All 8 EXIF orientations, with and without `Exif\0\0` preamble, odd/even ICC & XMP,
    // duplicate ICCP/EXIF/XMP (first wins), unknown chunks, and VP8X reserved bits set.
    let orientations = [
        Orientation::Normal,
        Orientation::FlipHorizontal,
        Orientation::Rotate180,
        Orientation::FlipVertical,
        Orientation::Transpose,
        Orientation::Rotate90,
        Orientation::Transverse,
        Orientation::Rotate270,
    ];
    for (idx, &ori) in orientations.iter().enumerate() {
        let raw_exif = build_minimal_exif_orientation(ori);
        let mut exif1 = Vec::new();
        if idx % 2 == 1 {
            exif1.extend_from_slice(b"Exif\0\0");
        }
        exif1.extend_from_slice(&raw_exif);
        if idx % 3 == 0 {
            exif1.push(0); // odd length check
        }
        let exif2 = build_minimal_exif_orientation(Orientation::Normal);
        let icc1 = if idx % 2 == 0 {
            b"first-icc-odd".as_slice()
        } else {
            b"first-icc-even".as_slice()
        };
        let icc2 = b"second-icc-ignored";
        let xmp1 = b"<x:xmpmeta>odd!</x:xmpmeta>";
        let xmp2 = b"<x:xmpmeta>dup</x:xmpmeta>";
        // Flags: ICC(0x20)|ALPHA(0x10)|EXIF(0x08)|XMP(0x04) + reserved bits 0xC1.
        let mut vp8x = make_vp8x(0x3C | 0xC1, 2, 2);
        vp8x[1..4].copy_from_slice(&[0xAA, 0xBB, 0xCC]);

        let webp = make_webp(&[
            (b"VP8X", &vp8x),
            (b"ICCP", icc1),
            (b"JUNK", b"abc"),
            (b"VP8L", &vp8l),
            (b"ICCP", icc2),
            (b"EXIF", &exif1),
            (b"EXIF", &exif2),
            (b"XMP ", xmp1),
            (b"XMP ", xmp2),
            (b"FOO!", b"1234"),
        ]);
        let dec = decode_webp(&webp, &budget).unwrap();
        assert_eq!(dec.data, rgba);
        assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc1));
        assert_eq!(dec.spec.orientation, Some(ori));
        let want_exif = exif1.strip_prefix(b"Exif\0\0").unwrap_or(&exif1);
        assert_eq!(dec.spec.exif.as_deref(), Some(want_exif));
    }

    // Odd-length final chunk without trailing RIFF pad byte is accepted cleanly.
    let vp8x = make_vp8x(0x14, 2, 2);
    let mut unpadded = make_webp(&[(b"VP8X", &vp8x), (b"VP8L", &vp8l), (b"XMP ", b"xyz")]);
    unpadded.pop(); // drop trailing pad byte
    let new_sz = (unpadded.len() - 8) as u32;
    unpadded[4..8].copy_from_slice(&new_sz.to_le_bytes());
    assert_eq!(decode_webp(&unpadded, &budget).unwrap().data, rgba);

    // Trailing bytes / fake ICCP chunk past `riff_size + 8` are strictly ignored.
    let mut with_tail = make_webp(&[(b"VP8X", &make_vp8x(0x10, 2, 2)), (b"VP8L", &vp8l)]);
    with_tail.extend_from_slice(&riff_chunk(b"ICCP", b"smuggled"));
    let dec_tail = decode_webp(&with_tail, &budget).unwrap();
    assert_eq!(dec_tail.data, rgba);
    assert!(dec_tail.spec.color.icc_profile.is_none());

    // `ANIM`/`ANMF` ignored when `VP8X` animation flag is unset.
    let anim = make_anim([0, 0, 0, 0], 0);
    let anmf = make_anmf((0, 0, 2, 2), 50, 0x02, &riff_chunk(b"VP8L", &vp8l));
    let still_with_anim = make_webp(&[
        (b"VP8X", &make_vp8x(0x10, 2, 2)),
        (b"ANIM", &anim),
        (b"ANMF", &anmf),
        (b"VP8L", &vp8l),
    ]);
    let seq = decode_frames(&still_with_anim, &budget).unwrap();
    assert_eq!(seq.len(), 1);
    assert_eq!(seq.loop_count, LoopCount::ONCE);
    assert_eq!(seq.frames[0].image.data, rgba);

    // Non-WebP container rejected by `decode_webp`.
    let fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
    assert!(decode_webp(fake_png, &budget).is_err());
}

// ---------------------------------------------------------------------------
// 7. ANIM / ANMF disposal, blend, loop count, background, bare-VP8-after-dispose
// ---------------------------------------------------------------------------

#[test]
fn e2e_anim_anmf_disposal_blend_loop_and_background() {
    let budget = ResourceBudget::default();

    // Loop counts (0 -> Infinite, 1, 5, 65535), delays (0, 1, 0x00FF_FFFF),
    // non-zero BGRA background, sub-rect frame 0, and unknown trailing ANMF subchunk.
    let bg_bgra = [200u8, 100, 50, 180];
    let bg_rgba = [50u8, 100, 200, 180];
    let sub_vp8l = iw_encode_vp8l_chunk(2, 2, &[255, 0, 0, 255].repeat(4));
    for (raw_loop, want_loop) in [
        (0u16, LoopCount::Infinite),
        (1, LoopCount::Finite(1)),
        (5, LoopCount::Finite(5)),
        (65_535, LoopCount::Finite(65_535)),
    ] {
        let mut nested0 = riff_chunk(b"VP8L", &sub_vp8l);
        nested0.extend_from_slice(&riff_chunk(b"JUNK", b"odd"));
        let a0 = make_anmf((2, 2, 2, 2), 0, 0x03, &nested0); // Source, Background
        let a1 = make_anmf((0, 0, 2, 2), 1, 0x02, &riff_chunk(b"VP8L", &sub_vp8l));
        let a2 = make_anmf(
            (4, 4, 2, 2),
            0x00FF_FFFF,
            0x00,
            &riff_chunk(b"VP8L", &sub_vp8l),
        );
        let webp = make_webp(&[
            (b"VP8X", &make_vp8x(0x12, 6, 6)),
            (b"ANIM", &make_anim(bg_bgra, raw_loop)),
            (b"ANMF", &a0),
            (b"ANMF", &a1),
            (b"ANMF", &a2),
        ]);
        let seq = decode_frames(&webp, &budget).unwrap();
        assert_eq!(seq.loop_count, want_loop);
        assert_eq!(seq.len(), 3);
        let seq_simd =
            libimg_codec::sequence::decode_frames_with_simd(&webp, &budget, true).unwrap();
        assert_eq!(seq_simd.len(), seq.len());
        for (fi, (fs, fr)) in seq_simd.frames.iter().zip(&seq.frames).enumerate() {
            assert_eq!(
                fs.image.data, fr.image.data,
                "anim frame {fi}: simd vs scalar"
            );
        }
        assert_eq!(seq.frames[0].delay_ms, 0);
        assert_eq!(seq.frames[1].delay_ms, 1);
        assert_eq!(seq.frames[2].delay_ms, 0x00FF_FFFF);
        // `decode_webp` matches frame 0 (including `bg_rgba` outside sub-rect).
        let f0_still = decode_webp(&webp, &budget).unwrap();
        assert_eq!(f0_still.spec.frame_count, 3);
        assert_eq!(f0_still.data, seq.frames[0].image.data);
        assert_eq!(&seq.frames[0].image.data[0..4], &bg_rgba);
        let o22 = (2 * 6 + 2) * 4;
        assert_eq!(&seq.frames[0].image.data[o22..o22 + 4], &[255, 0, 0, 255]);
        // Frame 1 disposed (2,2) back to bg_rgba.
        assert_eq!(&seq.frames[1].image.data[o22..o22 + 4], &bg_rgba);
        assert_eq!(&seq.frames[1].image.data[0..4], &[255, 0, 0, 255]);
    }

    // Exact f64 RFC 9649 §2.7.1.1 Blend::Over sweep (sa=0, 1, 64, 128, 200, 254, 255
    // x da=0, 1, 64, 128, 200, 254, 255) + <= 1 LSB vs image-webp.
    let alphas = [0u8, 1, 64, 128, 200, 254, 255];
    let n = alphas.len();
    let mut dst_buf = Vec::with_capacity(n * n * 4);
    let mut src_buf = Vec::with_capacity(n * n * 4);
    for &da in &alphas {
        for &sa in &alphas {
            dst_buf.extend_from_slice(&[37, 191, 240, da]);
            src_buf.extend_from_slice(&[213, 42, 11, sa]);
        }
    }
    let f_dst = iw_encode_vp8l_chunk(n as u32, n as u32, &dst_buf);
    let f_src = iw_encode_vp8l_chunk(n as u32, n as u32, &src_buf);
    let blend_webp = make_webp(&[
        (b"VP8X", &make_vp8x(0x12, n as u32, n as u32)),
        (b"ANIM", &make_anim([0, 0, 0, 0], 1)),
        (
            b"ANMF",
            &make_anmf(
                (0, 0, n as u32, n as u32),
                10,
                0x02,
                &riff_chunk(b"VP8L", &f_dst),
            ),
        ),
        (
            b"ANMF",
            &make_anmf(
                (0, 0, n as u32, n as u32),
                10,
                0x00,
                &riff_chunk(b"VP8L", &f_src),
            ),
        ),
    ]);
    let frames = decode_webp_frames(&blend_webp, &budget).unwrap();
    for (yi, &da) in alphas.iter().enumerate() {
        for (xi, &sa) in alphas.iter().enumerate() {
            let o = (yi * n + xi) * 4;
            let got = &frames[1].data[o..o + 4];
            if sa == 0 {
                assert_eq!(got, &[37, 191, 240, da]);
            } else if sa == 255 || da == 0 {
                assert_eq!(got, &[213, 42, 11, sa]);
            } else {
                let sf = f64::from(sa);
                let df = f64::from(da) * (1.0 - sf / 255.0);
                let ba = sf + df;
                let want_a = ba.round() as u8;
                assert_eq!(got[3], want_a, "sa={sa} da={da} alpha");
                for (c, (&sc, &dc)) in [213u8, 42, 11].iter().zip(&[37u8, 191, 240]).enumerate() {
                    let want_c = ((f64::from(sc) * sf + f64::from(dc) * df) / ba).round() as u8;
                    assert!(
                        got[c].abs_diff(want_c) <= 1,
                        "sa={sa} da={da} c={c}: got {}, want {want_c}",
                        got[c]
                    );
                }
            }
        }
    }

    // Bare lossy VP8 sub-rect (no ALPH) following a Background-disposed frame:
    // verifies RFC 9649 background clearing at true 4-byte RGBA stride (no corruption!).
    let base_8 = iw_encode_vp8l_chunk(8, 8, &[1, 2, 3, 255].repeat(64));
    let mid_4 = iw_encode_vp8l_chunk(4, 4, &[250, 240, 230, 255].repeat(16));
    let vp8_2 = extract_chunk(VP8_2X2, b"VP8 ");
    let bare_anim = make_webp(&[
        (b"VP8X", &make_vp8x(0x12, 8, 8)),
        (b"ANIM", &make_anim([90, 80, 70, 123], 0)), // RGBA [70, 80, 90, 123]
        (
            b"ANMF",
            &make_anmf((0, 0, 8, 8), 20, 0x02, &riff_chunk(b"VP8L", &base_8)),
        ),
        (
            b"ANMF",
            &make_anmf((2, 2, 4, 4), 20, 0x03, &riff_chunk(b"VP8L", &mid_4)),
        ),
        (
            b"ANMF",
            &make_anmf((6, 6, 2, 2), 20, 0x02, &riff_chunk(b"VP8 ", vp8_2)),
        ),
    ]);
    let bf = decode_webp_frames(&bare_anim, &budget).unwrap();
    let vp8_2_rgb = decode_webp(VP8_2X2, &budget).unwrap().data;
    for y in 0..8usize {
        for x in 0..8usize {
            let px = &bf[2].data[(y * 8 + x) * 4..(y * 8 + x + 1) * 4];
            if (2..6).contains(&x) && (2..6).contains(&y) {
                assert_eq!(px, &[70, 80, 90, 123], "disposed ({x},{y})");
            } else if x >= 6 && y >= 6 {
                let o = ((y - 6) * 2 + (x - 6)) * 3;
                assert_eq!(
                    px,
                    &[vp8_2_rgb[o], vp8_2_rgb[o + 1], vp8_2_rgb[o + 2], 255],
                    "vp8 ({x},{y})"
                );
            } else {
                assert_eq!(px, &[1, 2, 3, 255], "untouched ({x},{y})");
            }
        }
    }

    // Animated RGB (VP8X alpha=0): `has_alpha` parity with `image-webp` + single-frame ANIM.
    let rgb_anim = make_webp(&[
        (b"VP8X", &make_vp8x(0x02, 2, 2)),
        (b"ANIM", &make_anim([0, 0, 0, 255], 3)),
        (
            b"ANMF",
            &make_anmf((0, 0, 2, 2), 40, 0x02, &riff_chunk(b"VP8 ", vp8_2)),
        ),
    ]);
    let iw_rgb = IwDecoder::new(Cursor::new(&rgb_anim)).unwrap();
    assert_eq!(
        iw_rgb.loop_count(),
        IwLoopCount::Times(3.try_into().unwrap())
    );
    let dec_rgb_anim = decode_frames(&rgb_anim, &budget).unwrap();
    assert_eq!(dec_rgb_anim.len(), 1);
    assert_eq!(dec_rgb_anim.loop_count, LoopCount::Finite(3));
    assert_eq!(
        dec_rgb_anim.frames[0]
            .image
            .pixel_format()
            .layout
            .has_alpha(),
        iw_rgb.has_alpha()
    );
    assert_eq!(dec_rgb_anim.frames[0].image.data, vp8_2_rgb);
    assert_eq!(decode_webp(&rgb_anim, &budget).unwrap().data, vp8_2_rgb);

    // 2-frame RGB animation (VP8X alpha=0) exercises non-last RGB copy + last-frame compaction.
    let rgb_seq = ImageSequence::new(
        2,
        2,
        vec![
            ImageFrame::new(make_u8_image(2, 2, ChannelLayout::Rgb, [1, 2, 3].repeat(4)))
                .with_delay_ms(10),
            ImageFrame::new(make_u8_image(2, 2, ChannelLayout::Rgb, [4, 5, 6].repeat(4)))
                .with_delay_ms(20),
        ],
    )
    .unwrap();
    let enc_rgb_seq = encode_webp_frames(&rgb_seq).unwrap();
    let dec_rgb_seq = decode_frames(&enc_rgb_seq, &budget).unwrap();
    assert_eq!(
        dec_rgb_seq.frames[0].image.pixel_format(),
        PixelFormat::RGB8
    );
    assert_eq!(dec_rgb_seq.frames[0].image.data, [1, 2, 3].repeat(4));
    assert_eq!(dec_rgb_seq.frames[1].image.data, [4, 5, 6].repeat(4));

    // Single-frame still fallback via `decode_webp_frames` & `decode_frames`.
    let still_seq = decode_frames(VP8_2X2, &budget).unwrap();
    assert_eq!(still_seq.len(), 1);
    assert_eq!(still_seq.loop_count, LoopCount::ONCE);
    assert_eq!(still_seq.frames[0].image.data, vp8_2_rgb);
}

// ---------------------------------------------------------------------------
// 8. Corrupt, truncated, adversarial bombs, ResourceBudget B1-B10, & fuzz
// ---------------------------------------------------------------------------

#[test]
fn e2e_corrupt_truncated_bombs_and_resource_budgets() {
    let budget = ResourceBudget::default();
    let vp8_2 = extract_chunk(VP8_2X2, b"VP8 ");
    let vp8l_2 = iw_encode_vp8l_chunk(2, 2, &[1, 2, 3, 4].repeat(4));

    let mut bad: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("bad_magic", b"NOPE\x04\x00\x00\x00WEBP".to_vec()),
        ("riff_sz_lt4", b"RIFF\x03\x00\x00\x00WEBP".to_vec()),
        ("riff_sz_lt12", b"RIFF\x08\x00\x00\x00WEBPVP8 ".to_vec()),
        ("unknown_first", make_webp(&[(b"JUNK", &[0; 10])])),
        ("vp8x_short", make_webp(&[(b"VP8X", &[0; 9])])),
        ("vp8x_long", make_webp(&[(b"VP8X", &[0; 12])])),
        ("vp8x_no_img", make_webp(&[(b"VP8X", &make_vp8x(0, 2, 2))])),
        (
            "vp8x_anim_no_anim",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x02, 2, 2)),
                (
                    b"ANMF",
                    &make_anmf((0, 0, 2, 2), 10, 2, &riff_chunk(b"VP8L", &vp8l_2)),
                ),
            ]),
        ),
        (
            "vp8x_anim_no_anmf",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x02, 2, 2)),
                (b"ANIM", &make_anim([0; 4], 0)),
            ]),
        ),
        (
            "vp8x_anim_bad_sz",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x02, 2, 2)),
                (b"ANIM", &[0; 5]),
                (
                    b"ANMF",
                    &make_anmf((0, 0, 2, 2), 10, 2, &riff_chunk(b"VP8L", &vp8l_2)),
                ),
            ]),
        ),
        (
            "anmf_short",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x02, 2, 2)),
                (b"ANIM", &[0; 6]),
                (b"ANMF", &[0; 15]),
            ]),
        ),
        (
            "anmf_oob",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x02, 2, 2)),
                (b"ANIM", &[0; 6]),
                (
                    b"ANMF",
                    &make_anmf((2, 0, 2, 2), 10, 2, &riff_chunk(b"VP8L", &vp8l_2)),
                ),
            ]),
        ),
        (
            "anmf_no_img",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x02, 2, 2)),
                (b"ANIM", &[0; 6]),
                (b"ANMF", &make_anmf((0, 0, 2, 2), 10, 2, &[])),
            ]),
        ),
        (
            "anmf_alph_vp8l",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x12, 2, 2)),
                (b"ANIM", &[0; 6]),
                (
                    b"ANMF",
                    &make_anmf(
                        (0, 0, 2, 2),
                        10,
                        2,
                        &[riff_chunk(b"ALPH", &[0; 5]), riff_chunk(b"VP8L", &vp8l_2)].concat(),
                    ),
                ),
            ]),
        ),
        (
            "anmf_dup_alph",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x12, 2, 2)),
                (b"ANIM", &[0; 6]),
                (
                    b"ANMF",
                    &make_anmf(
                        (0, 0, 2, 2),
                        10,
                        2,
                        &[
                            riff_chunk(b"ALPH", &[0; 5]),
                            riff_chunk(b"ALPH", &[0; 5]),
                            riff_chunk(b"VP8 ", vp8_2),
                        ]
                        .concat(),
                    ),
                ),
            ]),
        ),
        (
            "anmf_alph_only",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x12, 2, 2)),
                (b"ANIM", &[0; 6]),
                (
                    b"ANMF",
                    &make_anmf((0, 0, 2, 2), 10, 2, &riff_chunk(b"ALPH", &[0; 5])),
                ),
            ]),
        ),
        (
            "anmf_dim_mismatch",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x12, 4, 4)),
                (b"ANIM", &[0; 6]),
                (
                    b"ANMF",
                    &make_anmf((0, 0, 4, 4), 10, 2, &riff_chunk(b"VP8L", &vp8l_2)),
                ),
            ]),
        ),
        (
            "alph_empty",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x10, 2, 2)),
                (b"ALPH", &[]),
                (b"VP8 ", vp8_2),
            ]),
        ),
        (
            "alph_comp2",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x10, 2, 2)),
                (b"ALPH", &[2, 0, 0, 0, 0]),
                (b"VP8 ", vp8_2),
            ]),
        ),
        (
            "alph_comp3",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x10, 2, 2)),
                (b"ALPH", &[3, 0, 0, 0, 0]),
                (b"VP8 ", vp8_2),
            ]),
        ),
        (
            "alph_raw_short",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x10, 2, 2)),
                (b"ALPH", &[0, 1, 2, 3]),
                (b"VP8 ", vp8_2),
            ]),
        ),
        (
            "alph_raw_long",
            make_webp(&[
                (b"VP8X", &make_vp8x(0x10, 2, 2)),
                (b"ALPH", &[0, 1, 2, 3, 4, 5]),
                (b"VP8 ", vp8_2),
            ]),
        ),
        (
            "vp8_dim_mismatch",
            make_webp(&[(b"VP8X", &make_vp8x(0, 4, 4)), (b"VP8 ", vp8_2)]),
        ),
    ];

    // First chunk larger than declared `riff_size` (even though `src` is long enough).
    let mut first_over = VP8_2X2.to_vec();
    first_over[4..8].copy_from_slice(&16u32.to_le_bytes());
    bad.push(("first_chunk_over_riff", first_over));

    // VP8 header corruptions.
    let mut v = VP8_2X2.to_vec();
    v[20] |= 1;
    bad.push(("vp8_non_keyframe", v));
    let mut v = VP8_2X2.to_vec();
    v[20] |= 0x08;
    bad.push(("vp8_experimental_v4", v));
    let mut v = VP8_2X2.to_vec();
    v[23] = 0x9E;
    bad.push(("vp8_bad_start_code", v));
    let mut v = VP8_2X2.to_vec();
    v[26] = 0;
    v[27] = 0;
    bad.push(("vp8_zero_width", v));
    let mut v = VP8_2X2.to_vec();
    v[28] = 0;
    v[29] = 0;
    bad.push(("vp8_zero_height", v));
    let mut v = VP8_2X2.to_vec();
    v[20] &= 0x1F;
    v[21] = 0;
    v[22] = 0;
    bad.push(("vp8_part0_zero", v));
    let mut v = VP8_2X2.to_vec();
    v[22] = 0xFF;
    bad.push(("vp8_part0_oob", v));
    // Truncated part0 mid-header (part0_sz = 1, valid RIFF size).
    let mut v_hdr = vp8_2[..11].to_vec();
    v_hdr[0] = (v_hdr[0] & 0x1F) | (1 << 5);
    v_hdr[1] = 0;
    v_hdr[2] = 0;
    bad.push(("vp8_part0_trunc_hdr", make_webp(&[(b"VP8 ", &v_hdr)])));
    // Reserved color_space = 1 (first bool bit >= 128).
    let mut v = VP8_2X2.to_vec();
    v[30] = 0xFF;
    bad.push(("vp8_reserved_cs", v));
    // Truncated token partition size table & length on 8-partition frame.
    let vp8_p8 = extract_chunk(VP8_33X145_PART8, b"VP8 ");
    let p0 = (u32::from_le_bytes([vp8_p8[0], vp8_p8[1], vp8_p8[2], 0]) >> 5) as usize;
    bad.push((
        "vp8_trunc_part_tbl",
        make_webp(&[(b"VP8 ", &vp8_p8[..10 + p0 + 5])]),
    ));
    let mut v_plen = vp8_p8.to_vec();
    v_plen[10 + p0 + 2] = 0x7F;
    bad.push(("vp8_part_len_oob", make_webp(&[(b"VP8 ", &v_plen)])));

    // VP8L corruptions.
    bad.push(("vp8l_bad_sig", wrap_vp8l(&[0x2E, 0, 0, 0, 0])));
    bad.push(("vp8l_bad_ver", wrap_vp8l(&[0x2F, 0, 0, 0, 0x20])));
    // Duplicate SubtractGreen transform.
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, false, 0);
        bw.put(1, 1);
        bw.put(2, 2);
        bw.put(1, 1);
        bw.put(2, 2);
        bad.push(("vp8l_dup_subgreen", wrap_vp8l(&bw.finish())));
    }
    // Invalid predictor mode 14 and 255.
    for m in [14u8, 255] {
        let mut bw = BitW::new();
        bw.put_vp8l_header(2, 2, true, 0);
        bw.put(1, 1);
        bw.put(0, 2);
        bw.put(0, 3);
        bw.put_flat_image(&[[0, m, 0, 255]], false);
        bw.put(0, 1);
        bw.put_flat_image(&[[0; 4]; 4], true);
        bad.push(("vp8l_bad_pred_mode", wrap_vp8l(&bw.finish())));
    }
    // Invalid color cache bits 0, 12, 15.
    for cb in [0u32, 12, 15] {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, false, 0);
        bw.put(0, 1);
        bw.put(1, 1);
        bw.put(cb, 4);
        bad.push(("vp8l_bad_cache_bits", wrap_vp8l(&bw.finish())));
    }
    // Simple prefix symbol >= 40 in distance alphabet.
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, false, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        for _ in 0..4 {
            bw.put_simple1(0, false);
        }
        bw.put_simple1(40, true);
        bad.push(("vp8l_dist_sym_oob", wrap_vp8l(&bw.finish())));
    }
    // Empty, single-sym len=2, over-subscribed (incl. 15-bit), and incomplete Huffman trees.
    for (lbl, lens) in [
        ("vp8l_huff_empty", vec![0u8, 0]),
        ("vp8l_huff_single_len2", vec![2u8, 0]),
        ("vp8l_huff_oversub", vec![1u8, 1, 1]),
        ("vp8l_huff_oversub_15", vec![1u8, 1, 15, 15]),
        ("vp8l_huff_incomplete", vec![1u8, 2]),
    ] {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, false, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_normal_raw_lens(&lens, true);
        for _ in 0..4 {
            bw.put_simple1(0, false);
        }
        bad.push((lbl, wrap_vp8l(&bw.finish())));
    }
    // `max_symbol > alphabet_size`.
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, false, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 4);
        bw.put(1, 3); // cl_lens[17] = 1
        bw.put(0, 9);
        bw.put(1, 1);
        bw.put(5, 3); // nbits = 12
        bw.put(281 - 2, 12);
        bad.push(("vp8l_max_sym_oob", wrap_vp8l(&bw.finish())));
    }
    // RLE 18 repeat exceeding distance alphabet size (40).
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, false, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        for _ in 0..4 {
            bw.put_simple1(0, false);
        }
        bw.put(0, 1);
        bw.put(0, 4);
        bw.put(0, 3); // 17
        bw.put(1, 3); // 18 = len 1
        bw.put(0, 6);
        bw.put(0, 1);
        bw.put(127, 7); // 11 + 127 = 138 > 40
        bad.push(("vp8l_rle_overflow", wrap_vp8l(&bw.finish())));
    }
    // LZ77 dist > pos (backref at pos 0) and len > remaining.
    for (lbl, at_zero) in [("vp8l_lz77_dist_oob", true), ("vp8l_lz77_len_oob", false)] {
        let g_lens = balanced_lens(280);
        let g_codes = canonical_codes(&g_lens);
        let mut bw = BitW::new();
        bw.put_vp8l_header(2, 1, false, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put_normal_raw_lens(&g_lens, false);
        bw.put_simple1(0, false);
        bw.put_simple1(0, false);
        bw.put_simple1(255, true);
        bw.put_simple1(1, false); // dist_code 2 -> dist 1
        if !at_zero {
            let (b, l) = g_codes[0];
            bw.put(b, l);
        }
        let (b, l) = g_codes[257]; // len = 2 (exceeds remaining 1 when !at_zero)
        bw.put(b, l);
        bad.push((lbl, wrap_vp8l(&bw.finish())));
    }
    // 65,536-group meta-prefix bomb in a tiny 1x1 VP8L file (rejected in O(1)).
    {
        let mut bw = BitW::new();
        bw.put_vp8l_header(1, 1, true, 0);
        bw.put(0, 1);
        bw.put(0, 1);
        bw.put(1, 1); // use_meta
        bw.put(0, 3); // prefix_bits = 2
        bw.put(0, 1); // no cache for entropy image
        bw.put_simple1(255, true); // G = 255
        bw.put_simple1(255, true); // R = 255 -> group 65535 -> 65536 groups!
        bw.put_simple1(0, false);
        bw.put_simple1(255, true);
        bw.put_simple1(0, false);
        bad.push(("vp8l_meta_65536_bomb", wrap_vp8l(&bw.finish())));
    }

    for (lbl, data) in &bad {
        assert!(
            decode_webp(data, &budget).is_err(),
            "{lbl}: expected decode_webp error"
        );
    }

    // Every-byte-prefix truncation of VP8, VP8+ALPH, and VP8L must fail cleanly.
    for sample in [VP8_2X2, VP8_ALPH_33X31_LOSSLESS, VP8L_49X37_M6] {
        for cut in 0..sample.len() {
            assert!(
                decode_webp(&sample[..cut], &budget).is_err(),
                "prefix {cut}/{} unexpectedly succeeded",
                sample.len()
            );
        }
    }

    // ResourceBudget B1-B10 checks.
    assert!(matches!(
        decode_webp(
            VP8_33X33_NORMAL_S5,
            &ResourceBudget {
                max_width: 32,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));
    assert!(matches!(
        decode_webp(
            VP8_33X33_NORMAL_S5,
            &ResourceBudget {
                max_height: 32,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Height,
            ..
        })
    ));
    assert!(matches!(
        decode_webp(
            VP8_33X33_NORMAL_S5,
            &ResourceBudget {
                max_pixels: 1000,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Pixels,
            ..
        })
    ));
    assert!(matches!(
        decode_webp(
            VP8_33X33_NORMAL_S5,
            &ResourceBudget {
                max_chunk_bytes: 100,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));
    // Cumulative ICCP + EXIF + XMP metadata budget.
    let meta_webp = make_webp(&[
        (b"VP8X", &make_vp8x(0x3C, 2, 2)),
        (b"ICCP", &[1u8; 40]),
        (b"VP8L", &vp8l_2),
        (b"EXIF", &[2u8; 40]),
        (b"XMP ", &[3u8; 40]),
    ]);
    assert!(matches!(
        decode_webp(
            &meta_webp,
            &ResourceBudget {
                max_metadata_bytes: 119,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(
        decode_webp(
            &meta_webp,
            &ResourceBudget {
                max_metadata_bytes: 120,
                ..ResourceBudget::default()
            }
        )
        .is_ok()
    );
    // Tight `max_live_bytes` and `max_total_bytes` (including VP8L RGB8 4-bpp scratch).
    let rgb_solid = encode_webp(
        &ImageSpec::new(32, 32, PixelFormat::RGB8).unwrap(),
        &[7u8; 32 * 32 * 3],
    )
    .unwrap();
    assert!(matches!(
        decode_webp(
            &rgb_solid,
            &ResourceBudget {
                max_live_bytes: 32 * 32 * 3, // fits 3-bpp, not 4-bpp VP8L scratch
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    // `ResourceBudget::validate()` rejects `max_live_bytes > max_total_bytes`;
    // tightening both caps rejects with `LiveBytes`, and inconsistent `max_total_bytes` also fails.
    assert!(matches!(
        decode_webp(
            VP8_33X33_NORMAL_S5,
            &ResourceBudget {
                max_live_bytes: 1024,
                max_total_bytes: 1024,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_webp(
            VP8_33X33_NORMAL_S5,
            &ResourceBudget {
                max_total_bytes: 1024,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert!(matches!(
        decode_frames_source(
            &StreamSource::new(Cursor::new(VP8_2X2.to_vec())),
            &ResourceBudget {
                max_bytes_read: 16,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));

    // Deterministic seeded mutation fuzzing (600 mutations, zero panics).
    let fuzz_budget = ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 65_536,
        max_frames: 8,
        max_live_bytes: 2 * 1024 * 1024,
        max_metadata_bytes: 16 * 1024,
        ..ResourceBudget::default()
    };
    let anim_seed = make_webp(&[
        (b"VP8X", &make_vp8x(0x12, 2, 2)),
        (b"ANIM", &make_anim([1, 2, 3, 4], 0)),
        (
            b"ANMF",
            &make_anmf((0, 0, 2, 2), 10, 0x03, &riff_chunk(b"VP8L", &vp8l_2)),
        ),
        (
            b"ANMF",
            &make_anmf((0, 0, 2, 2), 20, 0x00, &riff_chunk(b"VP8 ", vp8_2)),
        ),
    ]);
    let seeds: [&[u8]; 5] = [
        VP8_33X33_NORMAL_S5,
        VP8_33X145_PART8,
        VP8_ALPH_33X31_LOSSLESS,
        VP8L_49X37_M6,
        &anim_seed,
    ];
    let mut rng = Rng(0xF022_7015);
    for i in 0..600usize {
        let mut buf = seeds[i % seeds.len()].to_vec();
        let flips = 1 + rng.next_usize(4);
        for _ in 0..flips {
            let idx = 12 + rng.next_usize(buf.len() - 12);
            buf[idx] ^= 1u8 << rng.next_usize(8);
        }
        let _ = decode_webp(&buf, &fuzz_budget);
        let _ = decode_webp_frames(&buf, &fuzz_budget);
    }
}

// ---------------------------------------------------------------------------
// 9. Bidirectional encode_webp / encode_webp_frames <-> image-webp & image
// ---------------------------------------------------------------------------

#[test]
fn e2e_bidirectional_encode_webp_and_frames_vs_oracles() {
    let budget = ResourceBudget::default();
    let mut rng = Rng(0xE4C0_DE09);

    let dims = [
        (1u32, 1u32),
        (1, 2),
        (2, 1),
        (1, 100),
        (100, 1),
        (3, 3),
        (7, 9),
        (15, 17),
        (16, 16),
        (17, 15),
        (33, 31),
        (64, 64),
        (129, 65),
    ];
    for &(w, h) in &dims {
        for (layout, iw_ct) in [
            (ChannelLayout::Gray, IwColorType::L8),
            (ChannelLayout::GrayAlpha, IwColorType::La8),
            (ChannelLayout::Rgb, IwColorType::Rgb8),
            (ChannelLayout::Rgba, IwColorType::Rgba8),
        ] {
            let ch = layout.channel_count() as usize;
            let data: Vec<u8> = (0..(w as usize) * (h as usize) * ch)
                .map(|_| rng.next_u8())
                .collect();
            let img = make_u8_image(w, h, layout, data.clone());
            let enc = encode_format(&img, CodecFormat::Webp).unwrap();
            let dec = assert_vp8l_matches_oracle(&enc, &format!("enc {layout:?} {w}x{h}"));
            if matches!(layout, ChannelLayout::Rgb | ChannelLayout::Rgba) {
                assert_eq!(dec.data, data);
            }

            // Reverse: image-webp -> libimg.
            let mut iw_out = Vec::new();
            IwEncoder::new(&mut iw_out)
                .encode(&data, w, h, iw_ct)
                .unwrap();
            let dec_rev = decode_webp(&iw_out, &budget).unwrap();
            assert_eq!(dec_rev.data, dec.data, "rev {layout:?} {w}x{h}");
        }
    }

    // Solid colors (incl. transparent black & opaque RGBA preserving RGBA8) + >4096 RLE run.
    for rgba in [[0u8, 0, 0, 0], [255, 255, 255, 255], [12, 34, 56, 255]] {
        let img = make_solid_rgba(17, 13, rgba);
        let enc = encode_webp(&img.spec, &img.data).unwrap();
        let dec = assert_vp8l_matches_oracle(&enc, "solid");
        assert_eq!(dec.pixel_format(), PixelFormat::RGBA8);
        assert_eq!(dec.data, img.data);
    }
    {
        // 10,000-px run with 2 colors (forces >4096 LZ77 split) and 300 colors (non-palette).
        let mut data = [10u8, 20, 30, 40].repeat(10_000);
        data[0..4].copy_from_slice(&[99, 88, 77, 66]);
        let img = make_u8_image(100, 100, ChannelLayout::Rgba, data.clone());
        let enc = encode_webp(&img.spec, &img.data).unwrap();
        let dec = assert_vp8l_matches_oracle(&enc, "rle >4096 pal");
        assert_eq!(dec.data, data);

        for i in 0..300usize {
            data[i * 4..i * 4 + 4].copy_from_slice(&[(i & 255) as u8, (i >> 8) as u8, 5, 255]);
        }
        let img2 = make_u8_image(100, 100, ChannelLayout::Rgba, data.clone());
        let enc2 = encode_webp(&img2.spec, &img2.data).unwrap();
        let dec2 = assert_vp8l_matches_oracle(&enc2, "rle >4096 non-pal");
        assert_eq!(dec2.data, data);
    }

    // Palette-size boundaries crossing every width_bits threshold & 256->257 cutoff.
    for &ncols in &[2usize, 3, 4, 5, 16, 17, 255, 256, 257] {
        let (w, h) = (33u32, 25u32); // 825 >= 2 * 256
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for i in 0..(w * h) as usize {
            let c = i % ncols;
            data.extend_from_slice(&[
                (c & 255) as u8,
                ((c * 7) & 255) as u8,
                (c >> 8) as u8,
                ((c * 13 + 1) & 255) as u8,
            ]);
        }
        let img = make_u8_image(w, h, ChannelLayout::Rgba, data.clone());
        let enc = encode_webp(&img.spec, &img.data).unwrap();
        let dec = assert_vp8l_matches_oracle(&enc, &format!("enc pal ncols={ncols}"));
        assert_eq!(dec.data, data);
    }

    // Skewed Fibonacci-like symbol frequencies forcing Huffman depth > 15 clamping.
    {
        let mut data = Vec::new();
        let mut a = 1usize;
        let mut b = 1usize;
        for sym in 0u8..19 {
            for _ in 0..a {
                // Alternate with unique-ish random R/B/A so LZ77 can't collapse it,
                // keeping green residuals heavily skewed on a 1-row image (no predictor).
                data.extend_from_slice(&[rng.next_u8(), sym, rng.next_u8(), rng.next_u8()]);
            }
            let next = a + b;
            a = b;
            b = next;
        }
        let w = (data.len() / 4) as u32;
        assert!(w <= 16_384);
        let img = make_u8_image(w, 1, ChannelLayout::Rgba, data.clone());
        let enc = encode_webp(&img.spec, &img.data).unwrap();
        let dec = assert_vp8l_matches_oracle(&enc, "enc fibonacci >15-bit huffman");
        assert_eq!(dec.data, data);
    }

    // Reverse `image-webp` encoder with ICC + EXIF + XMP metadata.
    {
        let icc = b"oracle-icc-13".to_vec();
        let exif = build_minimal_exif_orientation(Orientation::Rotate90);
        let xmp = b"<x:xmpmeta/>".to_vec();
        let px = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut out = Vec::new();
        let mut enc = IwEncoder::new(&mut out);
        enc.set_icc_profile(icc.clone());
        enc.set_exif_metadata(exif.clone());
        enc.set_xmp_metadata(xmp);
        enc.encode(&px, 2, 2, IwColorType::Rgb8).unwrap();
        let dec = decode_webp(&out, &budget).unwrap();
        assert_eq!(dec.data, px);
        assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(dec.spec.exif.as_deref(), Some(exif.as_slice()));
        assert_eq!(dec.spec.orientation, Some(Orientation::Rotate90));
    }

    // `image::codecs::webp::WebPEncoder` -> `decode_webp`.
    {
        let px: Vec<u8> = (0..23 * 19 * 3).map(|i| ((i * 37) & 255) as u8).collect();
        let mut out = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(Cursor::new(&mut out))
            .write_image(&px, 23, 19, ExtendedColorType::Rgb8)
            .unwrap();
        assert_eq!(decode_webp(&out, &budget).unwrap().data, px);
    }

    // `encode_webp` error rejections.
    assert!(
        encode_webp(
            &ImageSpec::new(16_385, 1, PixelFormat::RGB8).unwrap(),
            &vec![0u8; 16_385 * 3]
        )
        .is_err()
    );
    assert!(
        encode_webp(
            &ImageSpec::new(1, 16_385, PixelFormat::RGB8).unwrap(),
            &vec![0u8; 16_385 * 3]
        )
        .is_err()
    );
    assert!(
        encode_webp(
            &ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap(),
            &[0u8; 11]
        )
        .is_err()
    );
    let u16_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();
    assert!(encode_webp(&ImageSpec::new(1, 1, u16_fmt).unwrap(), &[0u8; 6]).is_err());
    let planar_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap();
    assert!(encode_webp(&ImageSpec::new(1, 1, planar_fmt).unwrap(), &[0u8; 3]).is_err());
    let cmyk_fmt =
        PixelFormat::new(ChannelLayout::Cmyk, SampleType::U8, BitDepth::B8, false).unwrap();
    assert!(encode_webp(&ImageSpec::new(1, 1, cmyk_fmt).unwrap(), &[0u8; 4]).is_err());

    // `encode_webp_frames`: 1-frame fast path (simple VP8L), 1-frame with delay (ANIM),
    // and multi-frame mixed layouts + LoopCount::Finite(65535) + max delay.
    let one_fast = ImageSequence::new(4, 4, vec![ImageFrame::new(make_solid_rgba(4, 4, [9; 4]))])
        .unwrap()
        .with_loop_count(LoopCount::ONCE);
    let enc_fast = encode_webp_frames(&one_fast).unwrap();
    assert_eq!(&enc_fast[12..16], b"VP8L");
    assert_vp8l_matches_oracle(&enc_fast, "enc_frames 1-frame fast");

    let one_anim = ImageSequence::new(
        4,
        4,
        vec![ImageFrame::new(make_solid_rgba(4, 4, [9; 4])).with_delay_ms(50)],
    )
    .unwrap()
    .with_loop_count(LoopCount::Infinite);
    let enc_one_anim = encode_webp_frames(&one_anim).unwrap();
    assert_eq!(&enc_one_anim[12..16], b"VP8X");
    let dec_one_anim = decode_frames(&enc_one_anim, &budget).unwrap();
    assert_eq!(dec_one_anim.frames[0].delay_ms, 50);
    assert_eq!(dec_one_anim.loop_count, LoopCount::Infinite);

    let mut f0 = make_u8_image(8, 8, ChannelLayout::Gray, vec![120; 64]);
    f0.spec.color.icc_profile = Some(Arc::from(b"anim-icc!".as_slice()));
    f0.spec.orientation = Some(Orientation::FlipHorizontal);
    let f1 = make_u8_image(4, 4, ChannelLayout::GrayAlpha, [200u8, 128].repeat(16));
    let f2 = make_u8_image(6, 4, ChannelLayout::Rgb, [10u8, 200, 30].repeat(24));
    let seq = ImageSequence::new(
        8,
        8,
        vec![
            ImageFrame::new(f0)
                .with_delay_ms(0)
                .with_blend(FrameBlend::Source)
                .with_disposal(FrameDisposal::None),
            ImageFrame::new(f1)
                .with_offset(2, 2)
                .with_delay_ms(0x00FF_FFFF)
                .with_blend(FrameBlend::Over)
                .with_disposal(FrameDisposal::Background),
            ImageFrame::new(f2)
                .with_offset(2, 4)
                .with_delay_ms(33)
                .with_blend(FrameBlend::Source)
                .with_disposal(FrameDisposal::None),
        ],
    )
    .unwrap()
    .with_loop_count(LoopCount::Finite(65_535));
    let enc_seq = encode_frames(&seq, CodecFormat::Webp).unwrap();
    let dec_seq = decode_frames(&enc_seq, &budget).unwrap();
    assert_eq!(dec_seq.loop_count, LoopCount::Finite(65_535));
    assert_eq!(dec_seq.frames[1].delay_ms, 0x00FF_FFFF);
    assert_eq!(
        dec_seq.frames[0].image.spec.color.icc_profile.as_deref(),
        Some(b"anim-icc!".as_slice())
    );
    assert_eq!(
        dec_seq.frames[0].image.spec.orientation,
        Some(Orientation::FlipHorizontal)
    );
    let mut ref_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&enc_seq)).unwrap();
    ref_dec
        .set_background_color(image::Rgba([0, 0, 0, 0]))
        .unwrap();
    let ref_frames = ref_dec.into_frames().collect_frames().unwrap();
    assert_eq!(ref_frames.len(), 3);
    for (i, (o, r)) in dec_seq.frames.iter().zip(&ref_frames).enumerate() {
        let tol = u8::from(i == 1);
        assert_pixels_tol(
            &o.image.data,
            r.buffer().as_raw(),
            4,
            tol,
            tol,
            &format!("enc_seq f{i}"),
        );
    }

    // `encode_webp_frames` rejections (loop 0, loop 65536, tight budget).
    for bad_loop in [LoopCount::Finite(0), LoopCount::Finite(65_536)] {
        let s = ImageSequence::new(
            4,
            4,
            vec![ImageFrame::new(make_solid_rgba(4, 4, [1; 4])).with_delay_ms(10)],
        )
        .unwrap()
        .with_loop_count(bad_loop);
        assert!(encode_webp_frames(&s).is_err());
    }
    assert!(
        encode_frames_with_budget(
            &seq,
            CodecFormat::Webp,
            &ResourceBudget {
                max_live_bytes: 16,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// Offline-hermetic deterministic synthetic WebP fixtures (5,256 bytes total)
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const VP8_15X15_Q0: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0xb4, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0xa8, 0x00, 0x00, 0x00, 0xb4, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x0f, 0x00, 0x0f, 0x00, 0x00, 0x00,
    0x34, 0x25, 0xb0, 0x02, 0x74, 0x3d, 0x80, 0x32, 0x80, 0x3c, 0x98, 0x07, 0xb0, 0x02, 0x49, 0xf2,
    0xc4, 0x0c, 0x00, 0xfe, 0xfc, 0x0b, 0x14, 0x9a, 0x04, 0x2d, 0x53, 0x72, 0xbf, 0x50, 0xfc, 0xcf,
    0xa8, 0x44, 0x9d, 0x5d, 0xb9, 0x0c, 0x63, 0x2b, 0xf0, 0x76, 0xfb, 0x58, 0x18, 0x2e, 0x57, 0x34,
    0x31, 0x9f, 0x24, 0x08, 0x78, 0x24, 0xaa, 0x2a, 0x0b, 0x39, 0x96, 0xef, 0x30, 0xf7, 0x40, 0x49,
    0x4c, 0x73, 0xff, 0x11, 0xee, 0xd8, 0x51, 0x93, 0x30, 0x99, 0xbe, 0x1e, 0x7f, 0xa3, 0xe5, 0x2d,
    0x6d, 0xd2, 0x6f, 0xa6, 0xab, 0x6a, 0x37, 0x7c, 0xdb, 0xf2, 0x84, 0x03, 0xeb, 0x4f, 0xea, 0x60,
    0x86, 0x1d, 0x68, 0x03, 0xb0, 0xf1, 0xdd, 0xa1, 0x18, 0x78, 0x79, 0xc4, 0xe1, 0xf6, 0xf1, 0x22,
    0x58, 0xfa, 0xb4, 0x77, 0x6f, 0xa8, 0x7e, 0xde, 0x9a, 0x89, 0xfa, 0xbb, 0xe9, 0xbd, 0x77, 0xf1,
    0xfd, 0xeb, 0xe5, 0x6e, 0x4c, 0x98, 0x91, 0x23, 0xfa, 0xf3, 0x7f, 0xd5, 0xff, 0x27, 0x97, 0xce,
    0x6d, 0x66, 0x24, 0xff, 0x7c, 0xd4, 0x8f, 0x35, 0x9d, 0xe9, 0x60, 0x00,
];

#[rustfmt::skip]
const VP8_16X16_Q99: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x7c, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x70, 0x01, 0x00, 0x00, 0x90, 0x0a, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x25, 0xb0, 0x02, 0x74, 0xba, 0x00, 0xf8, 0x00, 0xda, 0x00, 0xde, 0x33, 0xe0, 0x00, 0xf2,
    0x66, 0xfd, 0x40, 0xf8, 0x00, 0xfd, 0x80, 0xf4, 0x3e, 0xa3, 0x01, 0xf8, 0x01, 0xfb, 0x1d, 0xfc,
    0x77, 0x30, 0x13, 0xd5, 0x7f, 0x06, 0xb4, 0x40, 0x7d, 0x99, 0xfe, 0x30, 0x65, 0xa4, 0xfe, 0x19,
    0xfe, 0x80, 0x5b, 0x80, 0x79, 0x80, 0x7a, 0x1a, 0x66, 0x09, 0x50, 0x0f, 0xe2, 0x9f, 0xc1, 0x7f,
    0xa0, 0xfe, 0x43, 0x7f, 0x2d, 0xe4, 0x00, 0xfd, 0x00, 0x3a, 0xd9, 0xf2, 0x27, 0x44, 0xdd, 0x86,
    0x40, 0x00, 0xfe, 0xff, 0xff, 0x86, 0xcf, 0x3b, 0x2e, 0xdb, 0x43, 0x15, 0xff, 0xd0, 0xce, 0xea,
    0xc2, 0x1c, 0x02, 0xbf, 0xf4, 0x33, 0xba, 0xb0, 0x5c, 0xba, 0xc7, 0xff, 0xda, 0x7e, 0x77, 0x07,
    0x9a, 0xfd, 0x5f, 0xd8, 0xd1, 0x1b, 0x2f, 0xb8, 0x18, 0x54, 0x91, 0x3f, 0xb3, 0x3a, 0xe3, 0xd2,
    0x01, 0x0e, 0x7c, 0xe5, 0x7b, 0x52, 0x64, 0x5e, 0xa9, 0x04, 0x13, 0xcf, 0x1f, 0x3d, 0x9e, 0x3a,
    0xd4, 0x50, 0x40, 0xf7, 0x2c, 0xaa, 0x10, 0xa7, 0xfe, 0x86, 0x90, 0xde, 0xd9, 0xfe, 0x68, 0xbf,
    0x5c, 0x3b, 0x63, 0x2e, 0xeb, 0x6c, 0xfd, 0x6c, 0xce, 0x73, 0x5b, 0xf5, 0x09, 0x09, 0x17, 0xfc,
    0xd7, 0x27, 0xe7, 0x32, 0x56, 0x39, 0x9f, 0x1e, 0xe4, 0xfe, 0x04, 0xa0, 0x8c, 0x90, 0x3f, 0xe6,
    0xe3, 0xf9, 0xdb, 0x0d, 0x0f, 0xdb, 0xf2, 0x3f, 0xfe, 0x4b, 0x50, 0xfa, 0xd7, 0x50, 0xad, 0xa1,
    0x67, 0x4f, 0xbf, 0xf5, 0x15, 0x69, 0x0b, 0x8b, 0x2a, 0xfc, 0x0d, 0xc3, 0x3f, 0xae, 0x52, 0x61,
    0x0c, 0x24, 0xce, 0xdf, 0x85, 0x43, 0xd9, 0xae, 0xf8, 0xdd, 0x76, 0x9d, 0x6d, 0x73, 0xd2, 0x7c,
    0xae, 0xa2, 0x31, 0xac, 0xd5, 0x19, 0xbb, 0x6f, 0xfe, 0x94, 0x7f, 0xf8, 0xb9, 0xe4, 0xbd, 0x76,
    0x55, 0x38, 0xcb, 0x97, 0xeb, 0xc0, 0xb8, 0xb4, 0x9b, 0x57, 0x5f, 0x59, 0xef, 0x6f, 0xfe, 0x05,
    0xa4, 0xb5, 0xe6, 0x4a, 0x94, 0x74, 0xd0, 0x0e, 0x5d, 0x3a, 0x3c, 0xbf, 0xfd, 0x28, 0xe8, 0xdf,
    0xfd, 0xa1, 0x7d, 0x0f, 0xf5, 0xc2, 0x8e, 0xe5, 0x74, 0x81, 0xff, 0xfe, 0xff, 0xcc, 0x56, 0x3e,
    0x91, 0xb7, 0x91, 0xff, 0xd0, 0xf3, 0xd5, 0xd3, 0xfb, 0xfc, 0xaf, 0xe7, 0x3b, 0x4e, 0x55, 0x5b,
    0x90, 0xcf, 0x59, 0xff, 0xe0, 0x81, 0xff, 0x95, 0x7f, 0xaa, 0x66, 0x94, 0x55, 0x1f, 0xd5, 0xec,
    0x0e, 0x17, 0x97, 0x82, 0xfc, 0x6c, 0xea, 0x2a, 0x09, 0xb5, 0xc6, 0x55, 0xbf, 0xe6, 0xeb, 0xda,
    0x63, 0x2c, 0xc0, 0x00,
];

#[rustfmt::skip]
const VP8_16X16_SOLID: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x34, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x28, 0x00, 0x00, 0x00, 0x90, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x10, 0x00, 0x02, 0xc0,
    0x4c, 0x25, 0xa0, 0x02, 0x74, 0xba, 0x00, 0x03, 0x98, 0x00, 0xfe, 0xec, 0xbd, 0x8f, 0xfc, 0x94,
    0xfe, 0xbb, 0xbc, 0xa2, 0xe0, 0xbb, 0x91, 0x48, 0xb1, 0xda, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_17X1: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x54, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x48, 0x00, 0x00, 0x00, 0x70, 0x03, 0x00, 0x9d, 0x01, 0x2a, 0x11, 0x00, 0x01, 0x00, 0x3e, 0x91,
    0x3a, 0x9a, 0x47, 0xa4, 0xa2, 0xa2, 0x18, 0x04, 0x00, 0x48, 0x09, 0x04, 0xb5, 0x00, 0x4e, 0x99,
    0x42, 0x3b, 0x80, 0x0f, 0x41, 0xf8, 0x44, 0xa0, 0x00, 0xfe, 0xfb, 0x1e, 0x77, 0x7a, 0xbc, 0x62,
    0xd0, 0x54, 0x23, 0xc3, 0x2a, 0xdc, 0xd1, 0x73, 0xb6, 0xd3, 0xf9, 0xa2, 0x82, 0x58, 0xf9, 0x08,
    0x27, 0xf9, 0x11, 0x8f, 0x34, 0xbb, 0x94, 0x90, 0xd8, 0xf8, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_1X1: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x18, 0x00, 0x00, 0x00, 0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x00, 0x01, 0x00, 0x02, 0x00,
    0x34, 0x25, 0xa4, 0x00, 0x03, 0x70, 0x00, 0xfe, 0xfb, 0xfd, 0x50, 0x00,
];

#[rustfmt::skip]
const VP8_1X17: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x6e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x62, 0x00, 0x00, 0x00, 0x90, 0x04, 0x00, 0x9d, 0x01, 0x2a, 0x01, 0x00, 0x11, 0x00, 0x3e, 0x91,
    0x3a, 0x98, 0x47, 0xa4, 0xa2, 0xa2, 0x18, 0x04, 0x00, 0x48, 0x09, 0x04, 0xb5, 0x00, 0x4e, 0x99,
    0x42, 0x38, 0x0f, 0x78, 0x1f, 0xd5, 0x6e, 0x3f, 0xee, 0xc0, 0x3f, 0x40, 0x00, 0xc0, 0xa2, 0x98,
    0x70, 0x00, 0xfe, 0xf9, 0xde, 0x0f, 0xc6, 0x28, 0x2b, 0x6a, 0x84, 0x15, 0xec, 0xcc, 0x00, 0x63,
    0x15, 0xa6, 0xb7, 0xc3, 0x3b, 0x93, 0x89, 0xfd, 0x85, 0x73, 0xb4, 0x6e, 0x11, 0x02, 0xc1, 0x2b,
    0x1b, 0xfe, 0xe5, 0x6a, 0x7f, 0xe2, 0x4a, 0x7f, 0xf0, 0xd9, 0xbf, 0xf8, 0x6c, 0xdf, 0xfc, 0x49,
    0x2f, 0x95, 0x15, 0xff, 0x20, 0x00,
];

#[rustfmt::skip]
const VP8_2X2: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x2e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x22, 0x00, 0x00, 0x00, 0xb0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x02, 0x00, 0x02, 0x00, 0x01, 0x40,
    0x26, 0x25, 0x9c, 0x00, 0x02, 0xe7, 0x86, 0x53, 0x44, 0x00, 0x00, 0xfe, 0xfe, 0xbf, 0x47, 0xea,
    0xe8, 0xdd, 0xfd, 0xee, 0x08, 0x00,
];

#[rustfmt::skip]
const VP8_32X32_NORMAL_S0: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x94, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x88, 0x00, 0x00, 0x00, 0xf0, 0x05, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x3e, 0xb5,
    0x48, 0x9f, 0x49, 0xa9, 0x25, 0xa4, 0x21, 0xb0, 0x18, 0x0c, 0x01, 0x20, 0x56, 0x89, 0x6c, 0x00,
    0x9d, 0x32, 0x84, 0x70, 0x37, 0xaa, 0xf0, 0xe1, 0x95, 0x8f, 0x1c, 0x1f, 0x7a, 0x8a, 0xc5, 0xd8,
    0x10, 0x44, 0x52, 0xd3, 0xfc, 0x7b, 0x33, 0x2c, 0x11, 0xbf, 0x78, 0x00, 0x00, 0x33, 0x00, 0x00,
    0xfe, 0xf7, 0x80, 0x60, 0x3a, 0x8f, 0xfd, 0x4b, 0xbc, 0x78, 0xbf, 0xa8, 0x74, 0x9d, 0x7d, 0x26,
    0xbb, 0xde, 0x5d, 0x19, 0xda, 0x49, 0xde, 0xfb, 0x99, 0xbf, 0x31, 0xbc, 0x5d, 0x07, 0x05, 0x64,
    0x1d, 0x83, 0xe0, 0x50, 0xb5, 0xf4, 0xc2, 0x03, 0xb9, 0x35, 0x1f, 0xf1, 0x28, 0xfd, 0xb1, 0x08,
    0x28, 0x20, 0x00, 0xd2, 0x5a, 0x86, 0x4e, 0x18, 0xb0, 0x6a, 0x14, 0xf6, 0x7f, 0x9c, 0xc3, 0x4c,
    0xd1, 0x72, 0x80, 0xfe, 0x08, 0xd0, 0x6e, 0x59, 0x70, 0x06, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_33X145_PART8: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x78, 0x02, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x6c, 0x02, 0x00, 0x00, 0x90, 0x1c, 0x00, 0x9d, 0x01, 0x2a, 0x21, 0x00, 0x91, 0x00, 0x3e, 0xfd,
    0x6a, 0xa8, 0x4e, 0xab, 0x26, 0x23, 0xa2, 0x31, 0x18, 0xfc, 0x01, 0x64, 0xdf, 0x89, 0x6c, 0x00,
    0xa4, 0xb9, 0xc0, 0xd3, 0x9e, 0x1f, 0xfd, 0xf7, 0xcc, 0xb2, 0x8c, 0xfd, 0x8b, 0xf9, 0x0f, 0xea,
    0x9c, 0xc9, 0xb8, 0x20, 0x78, 0x80, 0x74, 0x80, 0xe7, 0xff, 0xe8, 0xff, 0xf4, 0x00, 0xdd, 0xc0,
    0xf6, 0x66, 0xc0, 0x69, 0xff, 0x01, 0xd2, 0x01, 0xee, 0xcd, 0xdc, 0x92, 0xb6, 0x4c, 0x28, 0xe3,
    0x1c, 0xa1, 0x31, 0x46, 0x8e, 0xad, 0x2e, 0xd7, 0xb1, 0x43, 0xc7, 0x58, 0xdc, 0x83, 0xef, 0xd0,
    0xf9, 0xef, 0x3a, 0x02, 0xb7, 0x07, 0xe1, 0xad, 0xcd, 0xc9, 0x3f, 0xca, 0xee, 0x1d, 0xf7, 0x74,
    0x2a, 0xba, 0x82, 0xa3, 0x07, 0x87, 0xe4, 0xde, 0x6a, 0xcf, 0xd6, 0x89, 0x4a, 0x5e, 0xd3, 0xfa,
    0x4f, 0x1c, 0x55, 0x7d, 0xdd, 0x3d, 0x7a, 0x17, 0xae, 0x99, 0xad, 0x70, 0x26, 0xf7, 0x0f, 0x6f,
    0x4f, 0xf5, 0x69, 0x49, 0x08, 0x13, 0xbb, 0xe1, 0x60, 0xcd, 0xe8, 0x90, 0x9b, 0xfe, 0x4e, 0xd7,
    0x7e, 0x65, 0x3a, 0x03, 0x58, 0xe0, 0x4d, 0x6c, 0x17, 0xe0, 0x95, 0x76, 0xf9, 0x0d, 0xff, 0xdc,
    0x8a, 0xd4, 0x9b, 0x4f, 0xe6, 0x7f, 0xad, 0xf2, 0x2b, 0xbb, 0x6c, 0xd8, 0xff, 0xef, 0xa7, 0x6b,
    0xd9, 0xfa, 0x91, 0x70, 0x16, 0x5f, 0x8c, 0x5f, 0x45, 0xde, 0x09, 0x62, 0x70, 0xc4, 0x81, 0x1e,
    0x7f, 0x4f, 0x49, 0x1f, 0xd0, 0xea, 0xf4, 0x3e, 0x98, 0x7b, 0x93, 0xef, 0x47, 0x1d, 0x52, 0xaa,
    0xc0, 0x41, 0x3e, 0xdc, 0x35, 0x68, 0x45, 0xf8, 0x50, 0xad, 0x73, 0xc7, 0x7a, 0xdc, 0x76, 0xcc,
    0x00, 0x00, 0x40, 0x00, 0x00, 0x37, 0x00, 0x00, 0x22, 0x00, 0x00, 0x20, 0x00, 0x00, 0x28, 0x00,
    0x00, 0x4a, 0x00, 0x00, 0x1a, 0x00, 0x00, 0xfd, 0xc4, 0xa3, 0xd7, 0x2d, 0xe8, 0x4f, 0x1e, 0x3a,
    0x40, 0xe7, 0xbd, 0x9b, 0x6f, 0x95, 0x00, 0xa0, 0xe7, 0xaf, 0xfc, 0x14, 0x40, 0x21, 0x71, 0xd9,
    0x3b, 0x5f, 0x41, 0xe5, 0x63, 0xb8, 0xb5, 0x9b, 0x23, 0x2f, 0xe1, 0x21, 0x24, 0x78, 0x0a, 0x11,
    0x3a, 0xeb, 0x52, 0x2f, 0x8c, 0x8d, 0xd4, 0x5b, 0x38, 0xcb, 0x85, 0xb9, 0xf4, 0xed, 0x85, 0xd1,
    0xa6, 0xb4, 0xc9, 0x85, 0x25, 0xd0, 0x00, 0xce, 0x50, 0x36, 0x10, 0xe4, 0xbb, 0xbb, 0x3f, 0x96,
    0xff, 0x68, 0x39, 0x99, 0xca, 0x14, 0xcf, 0x18, 0x95, 0x80, 0x77, 0x6b, 0x11, 0x1b, 0x78, 0xe0,
    0x43, 0xd7, 0x4f, 0x8e, 0x2c, 0xfe, 0x86, 0x56, 0xa3, 0x5b, 0x38, 0x71, 0x36, 0x6d, 0x5b, 0xd2,
    0xa4, 0x13, 0x59, 0xe6, 0xe6, 0xb5, 0xf6, 0xa3, 0x6a, 0x36, 0xa3, 0x5b, 0x00, 0x00, 0xe5, 0x3b,
    0xa0, 0x69, 0x07, 0x4e, 0xa2, 0xec, 0xff, 0x66, 0xc8, 0xf4, 0xd8, 0xab, 0xbb, 0x4f, 0x03, 0x3a,
    0x46, 0x3c, 0x20, 0x7a, 0xe5, 0x41, 0x72, 0x86, 0x59, 0x56, 0x00, 0xe4, 0x81, 0x5f, 0x00, 0x00,
    0xed, 0x04, 0xbe, 0x5a, 0x20, 0x37, 0xba, 0x3f, 0xb8, 0x26, 0x4e, 0x0a, 0x0e, 0x6e, 0xcb, 0x76,
    0xcc, 0xe9, 0x6b, 0xdc, 0x90, 0x2c, 0xa2, 0xbd, 0x8c, 0xaf, 0x97, 0x13, 0x08, 0xf9, 0x00, 0x00,
    0xf5, 0x6f, 0x28, 0xae, 0x5d, 0xc3, 0xed, 0xa2, 0xf0, 0x46, 0x3f, 0xb5, 0x05, 0x9b, 0xf8, 0x09,
    0x1d, 0xd0, 0x4a, 0xae, 0x32, 0x4d, 0x04, 0x5a, 0xc6, 0x4f, 0x54, 0x70, 0x44, 0xbf, 0x6b, 0x79,
    0xdd, 0x95, 0x82, 0xa9, 0x70, 0x34, 0x00, 0x00, 0xfb, 0x44, 0xcd, 0x12, 0xdc, 0x5e, 0x6d, 0x11,
    0xf9, 0xbf, 0x4a, 0x4b, 0x68, 0xc7, 0xca, 0x98, 0xb3, 0x89, 0x94, 0x9c, 0x2d, 0xb5, 0x0e, 0x21,
    0x7d, 0x12, 0xc8, 0xaa, 0xe8, 0x2a, 0xe1, 0x6d, 0x74, 0xf1, 0xad, 0xfa, 0x74, 0x8d, 0xff, 0xde,
    0xbd, 0x28, 0xe1, 0xe6, 0x51, 0x2d, 0xe7, 0x70, 0x2a, 0x6f, 0x07, 0x37, 0x8b, 0x86, 0xdf, 0x1f,
    0xde, 0x2c, 0x4a, 0x32, 0x3b, 0x2c, 0xce, 0x96, 0xbd, 0xc7, 0xa2, 0x74, 0x8c, 0x78, 0x0f, 0xd3,
    0x80, 0x00, 0xe9, 0x7a, 0x68, 0x84, 0x4e, 0xe5, 0x47, 0xed, 0xc4, 0x61, 0x49, 0x24, 0x97, 0x48,
    0xb0, 0xb2, 0xb3, 0x7f, 0x6c, 0x84, 0xc5, 0x7e, 0x4d, 0x92, 0xc0, 0x00, 0xd7, 0x32, 0xfc, 0x56,
    0x86, 0x2f, 0x4f, 0x18, 0x72, 0x7a, 0x79, 0x93, 0xa4, 0x84, 0xc1, 0x42, 0x6b, 0xd6, 0x04, 0x69,
    0xab, 0x56, 0x21, 0x2f, 0x6c, 0xa5, 0xa2, 0x46, 0x80, 0xe7, 0xbc, 0x61, 0xc6, 0x00, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_33X33_NORMAL_S5: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0xac, 0x03, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0xa0, 0x03, 0x00, 0x00, 0xb0, 0x17, 0x00, 0x9d, 0x01, 0x2a, 0x21, 0x00, 0x21, 0x00, 0x3e, 0xa9,
    0x4c, 0x9c, 0x4a, 0x24, 0xa3, 0xa2, 0x21, 0x2e, 0x3b, 0xf8, 0x00, 0x9a, 0x95, 0x09, 0x6c, 0x00,
    0x9d, 0x32, 0x84, 0x80, 0x9c, 0x81, 0x2a, 0x0f, 0xd2, 0x7e, 0xf3, 0x7e, 0x2a, 0xfc, 0x33, 0xfe,
    0x81, 0xc8, 0x27, 0x00, 0x7f, 0x72, 0xfb, 0x00, 0xf7, 0xc2, 0xfa, 0x3f, 0xb0, 0x1f, 0x8a, 0xbe,
    0xcc, 0xff, 0xa6, 0xfe, 0x24, 0xf5, 0xf0, 0xf2, 0x80, 0x7a, 0x8a, 0xfd, 0x39, 0xfe, 0xdd, 0xed,
    0x97, 0xfd, 0x03, 0xf5, 0x57, 0xb0, 0x03, 0xfc, 0x97, 0xf1, 0xdf, 0x41, 0xdf, 0x60, 0x0f, 0x40,
    0x0f, 0xda, 0xaf, 0x46, 0x5f, 0xf5, 0xff, 0xd6, 0x3f, 0x7f, 0xfe, 0x8b, 0xff, 0x6f, 0x3d, 0x6d,
    0x7f, 0x90, 0x52, 0xfa, 0x7b, 0xde, 0xfc, 0xef, 0x14, 0xfe, 0xd7, 0xba, 0x3f, 0xf4, 0xa6, 0xb4,
    0xa5, 0x54, 0xa3, 0x34, 0xf1, 0xbf, 0xf3, 0x9f, 0xb0, 0x2f, 0x94, 0xbf, 0xac, 0xbf, 0xd8, 0x72,
    0xe2, 0x35, 0xb5, 0xdd, 0x5c, 0xc9, 0x5f, 0xf7, 0x24, 0x5f, 0xf2, 0x1a, 0xca, 0x1d, 0x6a, 0x1c,
    0x73, 0x95, 0x48, 0x8f, 0x7b, 0x37, 0x38, 0xc7, 0x64, 0x24, 0xcc, 0x63, 0x5e, 0x64, 0x94, 0xa1,
    0xd6, 0x7c, 0x7a, 0x9f, 0x50, 0x5d, 0xba, 0x77, 0x0c, 0xae, 0x8a, 0x3d, 0xae, 0xf5, 0xdb, 0x25,
    0xe3, 0x91, 0x15, 0x41, 0xd1, 0x4b, 0xff, 0xf1, 0x1c, 0x90, 0x00, 0x20, 0x01, 0x00, 0x32, 0x01,
    0x00, 0x7b, 0x00, 0x00, 0xfe, 0xf6, 0xe3, 0x84, 0xbd, 0x7f, 0x61, 0x19, 0x6e, 0xf8, 0xfb, 0xa0,
    0x8b, 0x2b, 0x92, 0xe2, 0x4f, 0xa6, 0x15, 0x73, 0xad, 0x93, 0x22, 0x23, 0x9d, 0x5e, 0x44, 0x92,
    0xed, 0xbc, 0xbb, 0xe9, 0xa1, 0x4c, 0x33, 0x68, 0x3c, 0x5e, 0xca, 0x72, 0x6c, 0x7e, 0x02, 0xb2,
    0x28, 0xb9, 0xc3, 0x42, 0x64, 0xef, 0x88, 0x0a, 0x99, 0x9d, 0xdd, 0x63, 0x58, 0x81, 0xfa, 0x8f,
    0xb5, 0x53, 0x78, 0x0b, 0x68, 0xbf, 0x95, 0xa4, 0x52, 0x34, 0x02, 0x06, 0xe3, 0xe6, 0x4f, 0xd6,
    0xb1, 0xf2, 0xf6, 0x09, 0xc2, 0x10, 0x6d, 0x79, 0x53, 0xed, 0x32, 0xdd, 0x2a, 0xde, 0x9a, 0xea,
    0xee, 0x57, 0xee, 0xb6, 0x31, 0x83, 0x91, 0x89, 0x96, 0xf4, 0x34, 0xc6, 0xb2, 0x77, 0x7e, 0x41,
    0x29, 0x46, 0xda, 0x49, 0xc5, 0xd1, 0xd1, 0x10, 0xd8, 0x07, 0x9c, 0x46, 0xfb, 0x01, 0xfc, 0x6d,
    0x69, 0xaf, 0x64, 0x8b, 0xcd, 0x9d, 0xa9, 0x05, 0x29, 0x39, 0x73, 0xb4, 0x83, 0xa5, 0x9d, 0xb6,
    0x45, 0xbb, 0x94, 0x29, 0xc0, 0xf4, 0x25, 0xef, 0x30, 0x60, 0xf6, 0xf5, 0x36, 0x30, 0xdc, 0x01,
    0x62, 0xd3, 0x9b, 0x7b, 0x6e, 0x12, 0xcd, 0x28, 0x09, 0xfb, 0xd3, 0x66, 0xbe, 0x1a, 0x46, 0x6f,
    0x27, 0x1b, 0x12, 0x41, 0x79, 0x4f, 0xef, 0x2f, 0x4e, 0x3e, 0xde, 0x97, 0xe5, 0x25, 0x99, 0xcc,
    0x8b, 0xfd, 0x4a, 0xf6, 0x2f, 0x31, 0x5f, 0xe2, 0xb1, 0x14, 0x3e, 0xce, 0x44, 0x26, 0xfe, 0xb3,
    0x24, 0xf0, 0x9a, 0x37, 0x10, 0x0b, 0x0e, 0xed, 0x6f, 0x06, 0xe1, 0xf7, 0x71, 0x7f, 0x44, 0x5a,
    0x3d, 0xb3, 0xf1, 0x03, 0x75, 0x7c, 0xf0, 0x25, 0xe3, 0x80, 0x51, 0x81, 0x2f, 0x1c, 0x02, 0x8c,
    0x09, 0x78, 0xe0, 0x57, 0x2d, 0x24, 0x7d, 0x80, 0xaa, 0x90, 0x2c, 0x18, 0xd0, 0x16, 0x4d, 0x3c,
    0xee, 0xb7, 0x39, 0x93, 0x6c, 0x3e, 0x54, 0x8d, 0x5e, 0xdd, 0xf1, 0x5d, 0xd9, 0xe1, 0x00, 0xb6,
    0xa1, 0x48, 0xd5, 0xed, 0xbb, 0x7f, 0xd0, 0xcf, 0x36, 0x86, 0x2e, 0x09, 0xbc, 0xe5, 0xd9, 0x6a,
    0x7e, 0xe0, 0x00, 0x00, 0xa1, 0xaf, 0x8c, 0x23, 0x7c, 0x03, 0xc4, 0xf0, 0x13, 0x3b, 0xce, 0xb6,
    0x50, 0xc6, 0xe2, 0xc2, 0xa1, 0x33, 0x82, 0x5c, 0xf9, 0x2e, 0xed, 0xf5, 0x11, 0xf3, 0x82, 0x2f,
    0x1a, 0x2d, 0x95, 0x16, 0x04, 0x03, 0x74, 0x5d, 0xbb, 0xb1, 0xef, 0x66, 0x66, 0xfa, 0x44, 0x47,
    0x80, 0x5e, 0x13, 0x9d, 0x87, 0xc1, 0xf6, 0x6f, 0x4c, 0x63, 0xb1, 0x4a, 0x6b, 0xee, 0xa6, 0x28,
    0xfa, 0x03, 0x78, 0x93, 0xb6, 0x67, 0x50, 0x05, 0x37, 0x70, 0x36, 0x16, 0x59, 0x45, 0x04, 0xc3,
    0x4d, 0x27, 0x55, 0x23, 0x87, 0xf0, 0x2e, 0x3f, 0x75, 0x62, 0xf4, 0xf8, 0x63, 0x40, 0xd5, 0x98,
    0xde, 0x92, 0xd0, 0x62, 0x91, 0x9c, 0x45, 0xcd, 0x71, 0xb3, 0x78, 0x37, 0x9a, 0x7c, 0x16, 0x36,
    0x77, 0x40, 0x61, 0x03, 0x09, 0xa4, 0x8a, 0xd6, 0xdc, 0xd9, 0xde, 0xa7, 0xc0, 0x72, 0xea, 0x22,
    0x47, 0x3e, 0x87, 0xc1, 0x2a, 0x15, 0xec, 0x37, 0x73, 0x23, 0x89, 0x42, 0x5a, 0x3b, 0x48, 0x8b,
    0xe4, 0xdc, 0xf1, 0x6d, 0xbe, 0x76, 0x6d, 0x09, 0x0d, 0x18, 0xc5, 0x9d, 0x03, 0x65, 0xd2, 0xc4,
    0x4d, 0x29, 0x68, 0xaf, 0x14, 0xce, 0x3b, 0xec, 0x55, 0xf1, 0xb9, 0xd0, 0xee, 0x8b, 0x5f, 0xf2,
    0xd3, 0xfb, 0xbd, 0xfe, 0xd6, 0xf5, 0x2d, 0x0d, 0x88, 0x3e, 0x5e, 0x41, 0xea, 0x9e, 0x6c, 0x29,
    0x9d, 0x76, 0x27, 0x99, 0x2d, 0x49, 0xc0, 0x1b, 0x78, 0x33, 0xeb, 0x01, 0x8e, 0x74, 0x6e, 0x4f,
    0xa1, 0x71, 0xb5, 0x4d, 0x05, 0x0d, 0x17, 0x1f, 0xb5, 0x7c, 0x4a, 0xd3, 0x34, 0x8c, 0xa4, 0x50,
    0x50, 0xc3, 0x72, 0x11, 0x9d, 0xf5, 0xbe, 0x40, 0xdd, 0x7d, 0x16, 0xba, 0xe5, 0x33, 0x9f, 0x71,
    0x3c, 0xdb, 0x15, 0x10, 0x40, 0x12, 0x41, 0x71, 0xc0, 0x06, 0xcd, 0xef, 0x33, 0x25, 0x4b, 0x8a,
    0xba, 0x5f, 0xe9, 0xdf, 0xef, 0x5b, 0x85, 0xb5, 0x1e, 0x6d, 0x3d, 0x1e, 0x5a, 0x8c, 0xc5, 0x9f,
    0xf9, 0x99, 0xb3, 0x0d, 0x14, 0x46, 0xee, 0xba, 0x59, 0x53, 0x76, 0x50, 0xeb, 0x34, 0x8c, 0x7e,
    0xe4, 0xef, 0x48, 0x6f, 0xfb, 0x93, 0xbd, 0x9a, 0x0a, 0x17, 0xb0, 0x2d, 0xaa, 0x62, 0x68, 0xe3,
    0x42, 0x89, 0x4b, 0x83, 0x40, 0x00, 0xfd, 0x12, 0xc4, 0x29, 0x3e, 0x83, 0xf5, 0x8a, 0xb4, 0x07,
    0x61, 0x3a, 0xe4, 0xe7, 0x27, 0x9b, 0x12, 0x08, 0x52, 0x7d, 0x08, 0x31, 0x08, 0x45, 0xb3, 0xad,
    0x92, 0xd0, 0x69, 0xc6, 0x4d, 0xf0, 0x3f, 0xce, 0x45, 0x50, 0x69, 0x64, 0x67, 0x7e, 0x67, 0x5f,
    0xe7, 0x13, 0xf5, 0x7f, 0x9d, 0xdb, 0x6b, 0x5f, 0xe8, 0x30, 0x94, 0x61, 0x23, 0x7f, 0x28, 0xc2,
    0x7b, 0x58, 0x78, 0xbb, 0x9f, 0xca, 0x30, 0xa0, 0x58, 0x5a, 0xe9, 0xee, 0x82, 0xc9, 0x71, 0x4d,
    0xd4, 0x82, 0xb3, 0x18, 0x19, 0x24, 0x4b, 0x99, 0x89, 0x6b, 0x5d, 0x9c, 0xc6, 0x1a, 0x95, 0x87,
    0x4d, 0xc9, 0x3a, 0x7c, 0xd1, 0x5f, 0x93, 0x0d, 0x0e, 0x49, 0x84, 0x7a, 0xce, 0xa3, 0xb0, 0xde,
    0x73, 0xb1, 0x0f, 0x73, 0x08, 0xd7, 0x64, 0xe3, 0x98, 0x72, 0x49, 0xd0, 0x8a, 0x59, 0x4d, 0x80,
    0x00, 0x00, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_33X34_SIMPLE_S7: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0xda, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0xce, 0x00, 0x00, 0x00, 0x32, 0x09, 0x00, 0x9d, 0x01, 0x2a, 0x21, 0x00, 0x22, 0x00, 0x3e, 0xc1,
    0x30, 0xb0, 0x58, 0x2b, 0x23, 0x2b, 0x2b, 0x17, 0x15, 0x6e, 0x58, 0x09, 0x6a, 0x00, 0x9d, 0x32,
    0x84, 0x7b, 0x5f, 0xa8, 0x79, 0x82, 0x55, 0x3f, 0xbd, 0x3a, 0x3f, 0xf7, 0x40, 0x01, 0xe4, 0x1c,
    0x03, 0xd1, 0x6c, 0x6e, 0x1a, 0x50, 0x89, 0x5b, 0xac, 0xfd, 0x10, 0x80, 0xf9, 0x37, 0xde, 0xb1,
    0x5d, 0xe5, 0xbc, 0x5c, 0x1a, 0x7a, 0x0f, 0x6f, 0x94, 0xbc, 0x4d, 0x04, 0xd1, 0xf0, 0x2f, 0x17,
    0x74, 0x99, 0x36, 0x39, 0xed, 0x00, 0x00, 0x61, 0x00, 0x00, 0xfe, 0xf4, 0x29, 0x17, 0xe0, 0xe1,
    0xfa, 0x0c, 0x73, 0xab, 0xee, 0x44, 0x83, 0x08, 0xaf, 0x54, 0x20, 0x3c, 0xcd, 0x51, 0x66, 0xe1,
    0xd0, 0x75, 0xbc, 0xbb, 0x0d, 0xbf, 0x1e, 0x2c, 0x11, 0x8f, 0xc3, 0xdd, 0xb1, 0xbf, 0xa4, 0xa3,
    0xb0, 0xe0, 0xa3, 0xc5, 0xc0, 0xa1, 0xb9, 0xf7, 0x66, 0x1a, 0xca, 0xbb, 0x77, 0x65, 0xe0, 0xd1,
    0x94, 0x41, 0xf1, 0x4a, 0x21, 0x17, 0x7f, 0xff, 0xe0, 0xee, 0x94, 0xd1, 0x7f, 0xff, 0xfe, 0x0e,
    0xe9, 0x4d, 0x2d, 0x7e, 0x5c, 0x06, 0x8a, 0xd7, 0xed, 0xbb, 0xa8, 0xf1, 0x76, 0x3f, 0xe7, 0x76,
    0x47, 0x9c, 0x6b, 0xb1, 0xf5, 0x6b, 0x94, 0xaf, 0x88, 0x40, 0x00, 0xce, 0x4f, 0xd7, 0xbe, 0x44,
    0x84, 0x3d, 0xf7, 0xf5, 0x5e, 0x8d, 0x7e, 0xa7, 0x29, 0x7e, 0x92, 0xc2, 0x26, 0x44, 0x65, 0x36,
    0x10, 0x00,
];

#[rustfmt::skip]
const VP8_34X33_SIMPLE_S3: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x70, 0x03, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x64, 0x03, 0x00, 0x00, 0x32, 0x15, 0x00, 0x9d, 0x01, 0x2a, 0x22, 0x00, 0x21, 0x00, 0x3e, 0xd1,
    0x60, 0xa3, 0x4d, 0x23, 0x22, 0xa1, 0x17, 0x1d, 0xfc, 0x02, 0x33, 0x4d, 0x04, 0xb6, 0x00, 0x4e,
    0x99, 0x42, 0x41, 0xf2, 0x40, 0x95, 0x67, 0xea, 0xbf, 0x7d, 0xbf, 0x1b, 0xbe, 0x15, 0xf1, 0x89,
    0xc3, 0x1e, 0x59, 0x9a, 0xcd, 0xf8, 0xab, 0xec, 0xa7, 0xfa, 0xaf, 0xd9, 0x2f, 0xd0, 0x0f, 0x2e,
    0x1e, 0x50, 0x0f, 0x50, 0x1f, 0xab, 0x5f, 0xaa, 0xbe, 0xf9, 0x1f, 0x80, 0x1e, 0xe0, 0x3c, 0xf4,
    0x7c, 0xc0, 0x3d, 0x80, 0x3d, 0x00, 0x3f, 0x40, 0x3d, 0x20, 0x7f, 0xed, 0x7f, 0x6a, 0xf8, 0x2c,
    0xfd, 0xb1, 0xf5, 0xb2, 0xab, 0x59, 0xcc, 0x57, 0x33, 0x6e, 0x59, 0xde, 0x9f, 0xb4, 0x06, 0xb5,
    0xa6, 0x55, 0xe3, 0x67, 0xea, 0x1e, 0x9a, 0x3f, 0x59, 0xbf, 0xad, 0xc5, 0xc4, 0x3f, 0xe3, 0x65,
    0xf6, 0x32, 0x19, 0x9d, 0xe6, 0xe2, 0xc7, 0xfc, 0x7d, 0xeb, 0xf9, 0x5f, 0xf0, 0x95, 0x80, 0x3d,
    0x1f, 0x1d, 0xf3, 0x40, 0x52, 0x4b, 0x26, 0xff, 0x90, 0xa4, 0x59, 0xd4, 0x96, 0xc8, 0x91, 0x21,
    0xf5, 0xbe, 0xcd, 0x19, 0x60, 0xd0, 0x65, 0x74, 0x38, 0x8b, 0x81, 0x76, 0xb8, 0xb7, 0x7d, 0x8a,
    0x7b, 0x04, 0x4c, 0x04, 0x7d, 0x70, 0x00, 0x0e, 0x01, 0x00, 0x22, 0x01, 0x00, 0x76, 0x00, 0x00,
    0xfe, 0xf1, 0x73, 0x91, 0x79, 0x20, 0x6b, 0x57, 0x84, 0xd5, 0xa4, 0x41, 0x03, 0x4a, 0xf0, 0x9b,
    0x75, 0x3b, 0x49, 0xfb, 0x33, 0x88, 0xcc, 0x15, 0xb2, 0xdd, 0x5e, 0x94, 0x55, 0x39, 0x08, 0xef,
    0x1a, 0xb7, 0x54, 0x77, 0x36, 0x72, 0x98, 0x22, 0xe0, 0x15, 0x39, 0xcb, 0xa7, 0x64, 0xdd, 0xa3,
    0x2c, 0x6a, 0xb8, 0x19, 0xfb, 0xd5, 0x8e, 0x08, 0x74, 0xc3, 0xd1, 0x9a, 0x9d, 0x07, 0x35, 0x54,
    0x7f, 0x5b, 0xdf, 0x39, 0xfb, 0x76, 0x28, 0x92, 0x87, 0xd6, 0xb8, 0xfb, 0xf9, 0x5d, 0x8c, 0xbf,
    0x51, 0x05, 0xc0, 0x65, 0x31, 0x62, 0xe4, 0x74, 0x84, 0x9c, 0x26, 0xbf, 0x17, 0xaf, 0x2f, 0x59,
    0xf8, 0x9c, 0xc8, 0x2f, 0xb7, 0x96, 0xeb, 0xee, 0xc5, 0xe5, 0x03, 0x2d, 0x3d, 0x86, 0x8c, 0x1d,
    0xc7, 0xe3, 0xff, 0x10, 0xe5, 0x7b, 0xcf, 0x74, 0x9c, 0x59, 0x7c, 0x8b, 0xe7, 0x5f, 0xab, 0x3b,
    0x1a, 0xf4, 0x80, 0x84, 0xc0, 0xb5, 0xff, 0x3a, 0xfa, 0x95, 0xa5, 0xd5, 0x9e, 0xdf, 0x4d, 0xf6,
    0x31, 0x01, 0x9e, 0x20, 0x35, 0x70, 0xbe, 0x17, 0xbe, 0x48, 0x97, 0xd7, 0xf6, 0x78, 0x59, 0x77,
    0xd9, 0x2e, 0x98, 0x23, 0x86, 0x08, 0xe3, 0x98, 0xb5, 0xff, 0xca, 0x5f, 0x54, 0xa7, 0x85, 0x04,
    0xa0, 0x2e, 0xae, 0xbd, 0x84, 0xbc, 0x96, 0xa1, 0x00, 0xf5, 0xcc, 0x29, 0x50, 0x5d, 0x0d, 0xc8,
    0x80, 0x3c, 0x08, 0x52, 0x42, 0xa8, 0x6b, 0x1f, 0x87, 0xcd, 0xbe, 0x13, 0x25, 0x8d, 0xa1, 0xac,
    0x7e, 0x18, 0x05, 0x7c, 0x26, 0x4c, 0xa7, 0x86, 0x84, 0x03, 0x9b, 0x8e, 0x95, 0xb1, 0x0d, 0xeb,
    0x9d, 0xfa, 0x3a, 0x89, 0x88, 0xf6, 0xd5, 0xfa, 0xc4, 0x91, 0xbb, 0x4c, 0xa9, 0x86, 0x14, 0xcd,
    0xd9, 0xcd, 0xa6, 0x63, 0x5f, 0xe2, 0x10, 0x3a, 0x8b, 0xda, 0x89, 0xb0, 0xed, 0x1a, 0x8a, 0xd2,
    0xe7, 0xe8, 0xdf, 0x34, 0xd3, 0xec, 0x23, 0x95, 0x2c, 0x38, 0x88, 0xa0, 0x00, 0x00, 0x90, 0xad,
    0x18, 0x8c, 0x71, 0x54, 0x5d, 0x61, 0x3d, 0x83, 0xb5, 0xbe, 0xc1, 0xe5, 0x27, 0xca, 0x87, 0x73,
    0xd5, 0xef, 0x0e, 0x9b, 0xfb, 0xb2, 0xee, 0xf4, 0x76, 0x02, 0x1b, 0x5e, 0xc4, 0x31, 0xa9, 0x6d,
    0x67, 0xdd, 0x1f, 0x1e, 0xe5, 0xbf, 0x45, 0x76, 0x02, 0x22, 0x93, 0x11, 0x55, 0xb3, 0xa8, 0xaa,
    0x18, 0x4f, 0x34, 0x4a, 0x68, 0x94, 0x46, 0xbc, 0x52, 0xa4, 0xe4, 0x7c, 0xae, 0xe1, 0x9c, 0x70,
    0x69, 0xab, 0xb5, 0xa4, 0x47, 0x27, 0x8d, 0x50, 0x8b, 0x68, 0xe8, 0x40, 0x39, 0xa5, 0xbb, 0x2e,
    0xc1, 0x6c, 0x5b, 0xf7, 0x6a, 0xad, 0x68, 0xbe, 0xfd, 0xe3, 0x61, 0xcb, 0xf6, 0x41, 0x74, 0x37,
    0x21, 0xdb, 0xac, 0xdb, 0x36, 0xf3, 0xa8, 0xc4, 0xf7, 0x56, 0x1e, 0x28, 0xe6, 0xc8, 0x59, 0x58,
    0x16, 0x9a, 0x50, 0xb4, 0xdf, 0xc2, 0x64, 0xab, 0xc9, 0xfb, 0x57, 0x42, 0x89, 0xc2, 0xc0, 0x9d,
    0x72, 0x5f, 0xca, 0xab, 0x07, 0xdb, 0x5d, 0x0f, 0x07, 0x02, 0x74, 0x7a, 0xda, 0x0b, 0x66, 0x01,
    0x2b, 0x0e, 0x9f, 0x3b, 0x2f, 0xb7, 0x04, 0xf8, 0x5e, 0x86, 0x25, 0x12, 0x6a, 0xb1, 0xf6, 0xf9,
    0xf8, 0x34, 0x43, 0x55, 0x25, 0x6f, 0x50, 0x95, 0x0d, 0x02, 0x5e, 0x30, 0x58, 0x5d, 0xf9, 0x6c,
    0x6b, 0x63, 0x79, 0x12, 0x55, 0x66, 0x8c, 0x37, 0x66, 0x10, 0xc6, 0xcb, 0x06, 0x3a, 0xe3, 0xde,
    0xfa, 0xb5, 0x2e, 0x94, 0x6b, 0xeb, 0xc0, 0xa7, 0xa5, 0xd9, 0x13, 0xbd, 0xbc, 0xda, 0x55, 0xe3,
    0x96, 0x0d, 0x48, 0xb4, 0x03, 0xc8, 0x71, 0xbc, 0x47, 0x90, 0xc5, 0xbc, 0x52, 0x64, 0x9b, 0xee,
    0xd2, 0xe7, 0x33, 0x0c, 0x93, 0xec, 0x5f, 0xff, 0xfa, 0x77, 0xd8, 0x34, 0xc7, 0xcc, 0xda, 0xf1,
    0x9a, 0xbb, 0x8f, 0xdc, 0x0a, 0x56, 0xa7, 0x51, 0xfd, 0x7f, 0xc5, 0x15, 0x9d, 0x0b, 0x46, 0x9f,
    0x8c, 0x90, 0x1f, 0xad, 0x67, 0xfe, 0x0a, 0xaf, 0x65, 0x5f, 0xf0, 0x55, 0x85, 0x3f, 0x69, 0x30,
    0x3d, 0x95, 0x64, 0x32, 0x15, 0x60, 0xe0, 0x17, 0xf3, 0xa1, 0x19, 0x3b, 0x01, 0x6c, 0x10, 0x00,
    0xfd, 0xbb, 0x70, 0x2b, 0x43, 0x57, 0x90, 0xfc, 0xbc, 0x1c, 0x88, 0x76, 0x0d, 0x3d, 0xe4, 0x06,
    0xc5, 0x5f, 0x30, 0x13, 0x4c, 0x92, 0x2a, 0x2d, 0xe3, 0xa8, 0xe5, 0xb4, 0x89, 0x23, 0x2f, 0xe1,
    0x51, 0xf4, 0x8e, 0x31, 0x51, 0xed, 0x3f, 0xfa, 0x2a, 0x3e, 0x91, 0xc6, 0x2a, 0x3f, 0x25, 0x87,
    0x97, 0x1f, 0xfe, 0x13, 0x8f, 0x74, 0x99, 0xe4, 0x41, 0x7f, 0xc2, 0x71, 0xf0, 0x8b, 0x6f, 0xb4,
    0x0d, 0x8d, 0x05, 0x5a, 0xb0, 0xf0, 0x02, 0x1b, 0x36, 0x1d, 0x67, 0x7a, 0xef, 0x59, 0x5c, 0x24,
    0x51, 0xba, 0x1b, 0x92, 0x3f, 0xdf, 0x65, 0xa4, 0x2b, 0xa9, 0x2a, 0x84, 0x77, 0x6f, 0xfe, 0xf6,
    0x5a, 0x42, 0xba, 0x92, 0xa8, 0x47, 0xcd, 0x6e, 0x1e, 0xf4, 0x1b, 0x14, 0x69, 0xe5, 0xe5, 0xc9,
    0xa3, 0x61, 0x3d, 0xb0, 0x00, 0x00, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_ALPH_33X31_LOSSLESS: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0xca, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58,
    0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x1e, 0x00, 0x00, 0x41, 0x4c,
    0x50, 0x48, 0x17, 0x00, 0x00, 0x00, 0x01, 0xb9, 0x8c, 0xe8, 0x7f, 0x80, 0x48, 0xdb, 0x66, 0x6c,
    0x68, 0xfe, 0x35, 0x1f, 0x9f, 0x44, 0x4c, 0xc0, 0x04, 0x30, 0x73, 0x9d, 0x1b, 0x00, 0x56, 0x50,
    0x38, 0x20, 0x8c, 0x00, 0x00, 0x00, 0x10, 0x05, 0x00, 0x9d, 0x01, 0x2a, 0x21, 0x00, 0x1f, 0x00,
    0x3e, 0xb5, 0x4a, 0x9e, 0x4b, 0x3f, 0xa2, 0xa1, 0xa1, 0x30, 0x15, 0x5a, 0xab, 0xf0, 0x16, 0x89,
    0x6a, 0x01, 0x84, 0x01, 0xb0, 0x87, 0x0c, 0x34, 0x3e, 0x93, 0xc3, 0x1d, 0xcc, 0x41, 0x31, 0x38,
    0xcc, 0x06, 0x25, 0xaa, 0xbd, 0x76, 0x00, 0x00, 0xfe, 0xf0, 0x42, 0x7a, 0x2f, 0x60, 0xb6, 0xcc,
    0xbf, 0x53, 0xb9, 0xcc, 0x5f, 0x96, 0x06, 0x2b, 0xa4, 0x30, 0xf6, 0x29, 0x38, 0xdb, 0x4f, 0x37,
    0x39, 0xe2, 0xfa, 0xf8, 0xf7, 0xd9, 0xe7, 0x40, 0xba, 0x57, 0x60, 0x28, 0x93, 0x35, 0x15, 0xae,
    0x25, 0xfd, 0x4a, 0x3f, 0x6c, 0x42, 0x0a, 0x89, 0xff, 0x00, 0xf6, 0x4c, 0xae, 0xa0, 0x9e, 0xda,
    0xf6, 0x1b, 0x5a, 0x0d, 0xd1, 0xb6, 0x3c, 0xf1, 0xb0, 0xac, 0x76, 0xc7, 0x1f, 0xc6, 0xfa, 0x19,
    0xe3, 0xf6, 0x74, 0x07, 0xe5, 0xeb, 0x4f, 0x0c, 0x52, 0x38, 0x68, 0x34, 0x08, 0xaa, 0xf2, 0x00,
    0x00, 0x00,
];

#[rustfmt::skip]
const VP8_CUSTOM_ALL_MODES_DELTA_SEG: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x50, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x44, 0x01, 0x00, 0x00, 0x90, 0x0b, 0x00, 0x9d, 0x01, 0x2a, 0x2f, 0x00, 0x2d, 0x00, 0x7a, 0x2b,
    0x0a, 0x8f, 0x42, 0xea, 0x56, 0x52, 0x97, 0x8c, 0x60, 0xa4, 0xe2, 0xa1, 0xe1, 0x20, 0xe4, 0x02,
    0x32, 0x59, 0xa9, 0x8a, 0x3f, 0xf6, 0x4f, 0xf9, 0x02, 0x54, 0x99, 0xb2, 0x6c, 0x81, 0x67, 0x90,
    0x91, 0x9b, 0x9f, 0xea, 0xa8, 0xc6, 0x52, 0x35, 0x86, 0xd1, 0xdc, 0xf8, 0x31, 0xb2, 0xce, 0x41,
    0x95, 0x30, 0xda, 0x8a, 0x73, 0x7c, 0x16, 0x73, 0x1c, 0x13, 0x56, 0xb5, 0x9e, 0xc6, 0x32, 0xff,
    0xaf, 0x09, 0x44, 0xc9, 0x06, 0x9e, 0xf3, 0xd1, 0x4e, 0xcb, 0x2e, 0x7c, 0x10, 0xe0, 0x97, 0x4f,
    0x40, 0x56, 0x37, 0x19, 0xf0, 0x98, 0xa0, 0x13, 0x8e, 0xc0, 0x6b, 0x00, 0x00, 0xfe, 0x86, 0x05,
    0xf6, 0xd1, 0x52, 0xec, 0x5e, 0x07, 0x62, 0xf0, 0x3b, 0x16, 0x92, 0xec, 0x5a, 0x4b, 0xb1, 0x69,
    0x2e, 0xc6, 0x13, 0xf3, 0x24, 0x3e, 0x64, 0x82, 0xc5, 0xfe, 0xe5, 0xff, 0xe5, 0x72, 0xff, 0xff,
    0xd9, 0x53, 0xff, 0xe5, 0x04, 0x57, 0xf8, 0x15, 0x53, 0xfb, 0xaa, 0x70, 0x01, 0xaa, 0x3c, 0x46,
    0x1f, 0x28, 0x18, 0x53, 0xe5, 0xf2, 0x37, 0xe3, 0x42, 0xa3, 0xf2, 0x88, 0x4b, 0xc7, 0x6b, 0x77,
    0x1a, 0x10, 0x08, 0x18, 0x44, 0x54, 0x3a, 0xb9, 0x18, 0x35, 0xd9, 0xa9, 0x51, 0xd0, 0x3d, 0x37,
    0x61, 0x55, 0x57, 0x7d, 0xa5, 0x3e, 0xd0, 0x92, 0x8f, 0xce, 0x36, 0x9b, 0xf2, 0xa7, 0x32, 0x87,
    0x78, 0x3d, 0xe7, 0xb3, 0x94, 0x5d, 0xff, 0x00, 0xfe, 0xe0, 0x3d, 0x25, 0x7e, 0x2f, 0x74, 0xdf,
    0x3e, 0x58, 0x63, 0xe0, 0xa5, 0x67, 0xb3, 0x69, 0xe2, 0xb3, 0xdd, 0xb2, 0x15, 0x08, 0x6e, 0x58,
    0xa5, 0x39, 0x08, 0x0d, 0xba, 0xdd, 0xb7, 0x84, 0x0f, 0x1b, 0x70, 0xa7, 0x48, 0xeb, 0x3e, 0x38,
    0x6b, 0x1f, 0xac, 0x38, 0x17, 0xfc, 0x9c, 0xab, 0xc0, 0x68, 0x9d, 0xf4, 0xe9, 0xbe, 0xdb, 0x16,
    0x0a, 0x1e, 0xf8, 0xb6, 0xab, 0xeb, 0x6e, 0xbf, 0xf8, 0x12, 0xac, 0x7e, 0xac, 0x93, 0xf7, 0x67,
    0x25, 0x51, 0x28, 0xd4, 0x76, 0x71, 0xd5, 0xa6, 0x8d, 0xa4, 0x08, 0x51, 0x9d, 0xc1, 0xae, 0xed,
    0x7f, 0x58, 0xf2, 0x57, 0x56, 0x74, 0xde, 0x6a, 0x4d, 0xdf, 0xbc, 0xea, 0xfe, 0x5d, 0xda, 0x64,
    0x1d, 0x6b, 0x39, 0x40, 0x7f, 0xf2, 0xb6, 0xb8,
];

#[rustfmt::skip]
const VP8_CUSTOM_ALL_SKIP_PART8: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x5c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x50, 0x00, 0x00, 0x00, 0x30, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x90, 0x00, 0x17, 0xab,
    0x14, 0x08, 0x00, 0x19, 0x3f, 0xae, 0x6e, 0x26, 0x84, 0x5e, 0x15, 0x61, 0x63, 0x25, 0x60, 0x04,
    0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x00,
    0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_CUSTOM_CAT6_EXTREME: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0xa2, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x95, 0x00, 0x00, 0x00, 0x56, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x10, 0x00, 0x1f, 0xf8,
    0xff, 0xf7, 0xdf, 0x7d, 0xf4, 0x00, 0x06, 0xe0, 0xfe, 0xff, 0xff, 0xff, 0xff, 0xed, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xdb, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xfc, 0x4f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xdf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xfe, 0xdf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfd,
    0xbf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xed, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xdf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xdf, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xc8, 0x3f, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xfb, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xe0, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_CUSTOM_CAT6_VALID: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x3e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x31, 0x00, 0x00, 0x00, 0x50, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x00, 0x08, 0x00, 0x0b, 0xa7, 0xb2, 0x81, 0x53, 0x58, 0xfa, 0xcb, 0x85, 0x79, 0x0e, 0xcd, 0x00,
    0xfe, 0xff, 0xfe, 0xe8, 0x97, 0xff, 0x88, 0x90, 0x04, 0x7f, 0x80, 0x03, 0x6f, 0xff, 0xff, 0x07,
    0x57, 0xff, 0x81, 0x3c, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_CUSTOM_HEV_BOUNDARIES: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x08, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0xfc, 0x00, 0x00, 0x00, 0x32, 0x08, 0x00, 0x9d, 0x01, 0x2a, 0x30, 0x00, 0x20, 0x00, 0x3e, 0x29,
    0x14, 0x8a, 0x45, 0x27, 0x27, 0xb3, 0xb4, 0x30, 0x18, 0x0c, 0x00, 0xf0, 0x85, 0x02, 0x00, 0x0a,
    0x48, 0xa3, 0xc6, 0x9c, 0xfd, 0x8f, 0x5c, 0x98, 0x3c, 0x6c, 0xa0, 0x44, 0xc3, 0x62, 0x5f, 0xe7,
    0x13, 0x3b, 0xc6, 0x14, 0x49, 0x96, 0x87, 0xe0, 0xb1, 0x6d, 0xaa, 0x5c, 0x24, 0x89, 0x8c, 0x65,
    0xff, 0x5e, 0x12, 0x85, 0x3d, 0x76, 0x9e, 0xf3, 0xd1, 0x4e, 0xcb, 0x2e, 0x7c, 0x0f, 0x80, 0x2e,
    0x00, 0x00, 0x72, 0x00, 0x00, 0x04, 0x00, 0x00, 0xfe, 0xd7, 0x33, 0x4c, 0xc8, 0x75, 0x98, 0x74,
    0x38, 0xc3, 0xa1, 0xc6, 0x1c, 0xbc, 0x18, 0x72, 0xf0, 0x61, 0xcb, 0xc1, 0x87, 0x55, 0xff, 0xd9,
    0xa6, 0x7f, 0xcc, 0xc9, 0xe1, 0xff, 0xd2, 0x7f, 0xf9, 0x5c, 0xbf, 0xff, 0xf6, 0x54, 0xff, 0xf9,
    0x42, 0x29, 0xff, 0xd5, 0x07, 0x00, 0xfe, 0xf4, 0x5f, 0xac, 0x7f, 0x5b, 0x75, 0xff, 0xc0, 0x95,
    0x63, 0xf5, 0x64, 0x9f, 0xe9, 0x72, 0x1c, 0x9b, 0x2d, 0xc7, 0x9c, 0x8e, 0xda, 0xd9, 0x54, 0xf7,
    0xcd, 0xa7, 0x34, 0xac, 0x6a, 0x68, 0x0b, 0xbd, 0xeb, 0x77, 0xcb, 0xd7, 0xef, 0x81, 0x4a, 0x8f,
    0xe8, 0xf7, 0x8b, 0xff, 0xf6, 0xe0, 0xca, 0x1e, 0xfd, 0x7f, 0xd4, 0x52, 0x1b, 0xfd, 0x0d, 0xf5,
    0xc9, 0xea, 0xe3, 0x3a, 0x7e, 0x73, 0x60, 0x5f, 0x5c, 0xc9, 0x47, 0xe4, 0x06, 0x9b, 0x36, 0x2b,
    0x1b, 0xb6, 0x02, 0x03, 0x5b, 0x78, 0xea, 0x9a, 0x47, 0xda, 0xab, 0x09, 0xa9, 0xe2, 0x5c, 0xdd,
    0xf0, 0x46, 0xaa, 0xef, 0xb4, 0xa7, 0xda, 0x12, 0x51, 0xf9, 0xc6, 0xd3, 0x58, 0xfb, 0x81, 0x5c,
    0xe9, 0xc0, 0x89, 0xff, 0x44, 0x41, 0x61, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8_CUSTOM_LF0_SEG_OVERRIDE: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0xa8, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x9b, 0x00, 0x00, 0x00, 0x54, 0x07, 0x00, 0x9d, 0x01, 0x2a, 0x20, 0x00, 0x20, 0x00, 0x3d, 0xfe,
    0x81, 0x7f, 0x39, 0x3f, 0xb4, 0x27, 0xb0, 0x18, 0x0c, 0x00, 0x01, 0xca, 0x09, 0x40, 0x00, 0xff,
    0xff, 0xfe, 0xfa, 0x00, 0x0a, 0xc0, 0xb7, 0x18, 0x75, 0xfe, 0x1c, 0x43, 0xf2, 0x42, 0xb7, 0xa7,
    0xb4, 0x10, 0x31, 0x35, 0xed, 0xef, 0xe1, 0x5d, 0xd4, 0xb9, 0x28, 0xf0, 0x58, 0xba, 0x66, 0x93,
    0x51, 0x33, 0x8c, 0x65, 0xff, 0x5e, 0x12, 0x00, 0xfe, 0xd7, 0x33, 0x4c, 0xc8, 0x75, 0x98, 0x74,
    0x38, 0xc3, 0xa1, 0xc6, 0x1c, 0xbc, 0x18, 0x72, 0xf0, 0x61, 0xcb, 0xc1, 0x87, 0x55, 0xff, 0xd9,
    0xa6, 0x7f, 0xcc, 0xca, 0xf9, 0x11, 0xce, 0x9f, 0x9c, 0xd8, 0x17, 0xd7, 0x32, 0x51, 0xf9, 0x01,
    0xa6, 0xef, 0x0a, 0xaa, 0xb7, 0xcc, 0x4d, 0xd5, 0x5e, 0xce, 0x42, 0xf1, 0xb5, 0xd2, 0xbd, 0xe7,
    0x43, 0x90, 0x15, 0xbb, 0xcc, 0xf4, 0x95, 0xd5, 0x9d, 0x37, 0x9a, 0x93, 0x77, 0xef, 0x3a, 0xbf,
    0xff, 0xf9, 0x39, 0x57, 0x80, 0xd1, 0x3f, 0xdf, 0x4e, 0x9b, 0xed, 0xb1, 0x60, 0x28, 0x00, 0x00,
];

#[rustfmt::skip]
const VP8L_49X37_M6: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x68, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
    0x5c, 0x00, 0x00, 0x00, 0x2f, 0x30, 0x00, 0x09, 0x10, 0xb9, 0x8c, 0xe8, 0x7f, 0xec, 0x22, 0xa2,
    0xff, 0x61, 0x50, 0xd0, 0x48, 0x8a, 0x43, 0xb0, 0x82, 0x02, 0x9c, 0xe0, 0x5f, 0x0a, 0x02, 0xf8,
    0xde, 0x6b, 0xd4, 0xb4, 0x6d, 0x04, 0x27, 0x3b, 0x7f, 0x77, 0x34, 0x8e, 0xca, 0xd1, 0xa9, 0x9a,
    0x00, 0x04, 0x18, 0xa3, 0xa1, 0x34, 0x5a, 0x88, 0xeb, 0x15, 0xd2, 0xa6, 0xa1, 0xa1, 0x50, 0x57,
    0xda, 0xb6, 0x01, 0x53, 0x58, 0xb4, 0x9f, 0x90, 0x6b, 0x08, 0xf8, 0x5f, 0x17, 0x4c, 0x9e, 0x3b,
    0xe1, 0x3a, 0x00, 0xbe, 0x46, 0x00, 0xfe, 0xa9, 0x44, 0xd3, 0xe7, 0x2d, 0xe0, 0x87, 0xdc, 0x01,
];
