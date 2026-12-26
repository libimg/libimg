#![cfg(feature = "gif")]
#![forbid(unsafe_code)]

//! Public-API end-to-end GIF87a / GIF89a conformance and bidirectional differential oracle
//! tests against `gif 0.14` and `image 0.25` (dev-dependencies only).

use std::borrow::Cow;
use std::io::Cursor;

use gif::{ColorOutput, DecodeOptions, DisposalMethod, Encoder, Frame, Repeat};
use image::AnimationDecoder as _;
use libimg_codec::{
    CodecFormat, DecodedImage, FrameBlend, FrameDisposal, GifDisposal, GifFrameInput, ImageFrame,
    ImageSequence, LoopCount, decode_auto, decode_frames, decode_frames_source, decode_gif,
    decode_gif_frames, encode_frames, encode_frames_with_budget, encode_gif, encode_gif_frames,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError,
    PixelFormat, ResourceBudget, SampleType, SeekTier,
};
use libimg_io::{SliceSource, StreamSource};
use libimg_test::generators::SplitMix64;

fn make_palette(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| {
            [
                ((i * 37 + seed * 17 + 5) & 0xFF) as u8,
                ((i * 73 + seed * 41 + 19) & 0xFF) as u8,
                ((i * 131 + seed * 83 + 43) & 0xFF) as u8,
            ]
        })
        .collect()
}

fn oracle_image_frames(bytes: &[u8]) -> Vec<(Vec<u8>, u32)> {
    let dec =
        image::codecs::gif::GifDecoder::new(Cursor::new(bytes)).expect("image-rs GifDecoder::new");
    dec.into_frames()
        .collect_frames()
        .expect("image-rs collect_frames")
        .into_iter()
        .map(|f| {
            let (num, den) = f.delay().numer_denom_ms();
            assert_eq!(num % den, 0, "expected integer ms delay");
            (f.buffer().as_raw().clone(), num / den)
        })
        .collect()
}

fn oracle_gif_repeat_and_meta(bytes: &[u8]) -> (Repeat, Vec<(u16, DisposalMethod)>) {
    let mut opts = DecodeOptions::new();
    opts.set_color_output(ColorOutput::RGBA);
    let mut dec = opts
        .read_info(Cursor::new(bytes))
        .expect("gif::DecodeOptions::read_info");
    let mut meta = Vec::new();
    while let Some(f) = dec.read_next_frame().expect("gif::read_next_frame") {
        meta.push((f.delay, f.dispose));
    }
    (dec.repeat(), meta)
}

fn assert_matches_oracles(bytes: &[u8], label: &str) {
    let budget = ResourceBudget::default();
    let f0 = decode_gif(bytes, &budget).unwrap_or_else(|e| panic!("{label}: decode_gif: {e}"));
    let (fmt, auto) =
        decode_auto(bytes, &budget).unwrap_or_else(|e| panic!("{label}: decode_auto: {e}"));
    assert_eq!(fmt, CodecFormat::Gif, "{label}: auto fmt");
    assert_eq!(auto.data, f0.data, "{label}: auto vs f0");
    assert_eq!(f0.spec.format, PixelFormat::RGBA8, "{label}: format");
    assert_eq!(f0.spec.color.alpha, AlphaMode::Straight, "{label}: alpha");
    assert_eq!(
        f0.capabilities.seek_tier,
        SeekTier::TierCSequential,
        "{label}: seek_tier"
    );

    let frames = decode_gif_frames(bytes, &budget)
        .unwrap_or_else(|e| panic!("{label}: decode_gif_frames: {e}"));
    let seq =
        decode_frames(bytes, &budget).unwrap_or_else(|e| panic!("{label}: decode_frames: {e}"));
    let ref_frames = oracle_image_frames(bytes);
    let (ref_repeat, ref_meta) = oracle_gif_repeat_and_meta(bytes);

    assert_eq!(frames.len(), ref_frames.len(), "{label}: frame count");
    assert_eq!(seq.frames.len(), ref_frames.len(), "{label}: seq count");
    assert_eq!(f0.spec.frame_count, frames.len() as u32, "{label}: f0 fc");
    assert_eq!(f0.data, frames[0].image.data, "{label}: f0 vs frames[0]");

    let expected_loop = match ref_repeat {
        Repeat::Infinite => LoopCount::Infinite,
        Repeat::Finite(n) => LoopCount::Finite(u32::from(n) + 1),
    };
    assert_eq!(seq.loop_count, expected_loop, "{label}: loop_count");

    for (i, (((ours, sf), (ref_px, ref_ms)), (ref_cs, ref_disp))) in frames
        .iter()
        .zip(&seq.frames)
        .zip(&ref_frames)
        .zip(&ref_meta)
        .enumerate()
    {
        assert_eq!(&ours.image.data, ref_px, "{label}: frame {i} pixels");
        assert_eq!(&sf.image.data, ref_px, "{label}: seq frame {i} pixels");
        assert_eq!(ours.delay_cs, *ref_cs, "{label}: frame {i} delay_cs");
        assert_eq!(sf.delay_ms, *ref_ms, "{label}: frame {i} delay_ms");
        assert_eq!(sf.blend, FrameBlend::Over, "{label}: frame {i} blend");
        assert_eq!((sf.x_offset, sf.y_offset), (0, 0), "{label}: frame {i} off");
        let exp_disp = match ref_disp {
            DisposalMethod::Any => GifDisposal::Any,
            DisposalMethod::Keep => GifDisposal::Keep,
            DisposalMethod::Background => GifDisposal::Background,
            DisposalMethod::Previous => GifDisposal::Previous,
        };
        assert_eq!(ours.disposal, exp_disp, "{label}: frame {i} disposal");
        let exp_fd = match ref_disp {
            DisposalMethod::Any | DisposalMethod::Keep => FrameDisposal::None,
            DisposalMethod::Background => FrameDisposal::Background,
            DisposalMethod::Previous => FrameDisposal::Previous,
        };
        assert_eq!(sf.disposal, exp_fd, "{label}: seq frame {i} disposal");
    }
}

struct LsbBits {
    bytes: Vec<u8>,
    buf: u32,
    count: u32,
}

impl LsbBits {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            buf: 0,
            count: 0,
        }
    }

    fn push(&mut self, code: u16, width: u32) {
        self.buf |= u32::from(code) << self.count;
        self.count += width;
        while self.count >= 8 {
            self.bytes.push(self.buf as u8);
            self.buf >>= 8;
            self.count -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.bytes.push(self.buf as u8);
        }
        self.bytes
    }
}

fn push_subblocks(out: &mut Vec<u8>, data: &[u8], pattern: &[usize]) {
    let mut pos = 0;
    let mut pi = 0;
    while pos < data.len() {
        let step = pattern[pi % pattern.len()].clamp(1, 255);
        pi += 1;
        let end = (pos + step).min(data.len());
        out.push((end - pos) as u8);
        out.extend_from_slice(&data[pos..end]);
        pos = end;
    }
    out.push(0);
}

fn push_gif_header(out: &mut Vec<u8>, sig: &[u8; 6], w: u16, h: u16, gct: Option<&[u8]>) {
    out.extend_from_slice(sig);
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    if let Some(pal) = gct {
        let entries = pal.len() / 3;
        assert!(entries.is_power_of_two() && (2..=256).contains(&entries));
        let bits = entries.trailing_zeros() as u8 - 1;
        out.extend_from_slice(&[0x80 | bits, 0, 0]);
        out.extend_from_slice(pal);
    } else {
        out.extend_from_slice(&[0, 0, 0]);
    }
}

fn push_raw_image(
    out: &mut Vec<u8>,
    rect: (u16, u16, u16, u16),
    lct: Option<&[u8]>,
    interlaced: bool,
    min_code_size: u8,
    lzw_bytes: &[u8],
    sb_pattern: &[usize],
) {
    let (left, top, w, h) = rect;
    out.push(0x2C);
    out.extend_from_slice(&left.to_le_bytes());
    out.extend_from_slice(&top.to_le_bytes());
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    let mut packed = if interlaced { 0x40 } else { 0 };
    if let Some(pal) = lct {
        let entries = pal.len() / 3;
        assert!(entries.is_power_of_two() && (2..=256).contains(&entries));
        packed |= 0x80 | (entries.trailing_zeros() as u8 - 1);
    }
    out.push(packed);
    if let Some(pal) = lct {
        out.extend_from_slice(pal);
    }
    out.push(min_code_size);
    push_subblocks(out, lzw_bytes, sb_pattern);
}

/// Independent GIF LZW encoder supporting deferred clear codes (freezing at 4096 entries for
/// `defer_misses` misses before emitting a clear code) and optional omitted/repeated clears.
fn encode_gif_lzw_custom(
    indices: &[u8],
    min_code_size: u8,
    leading_clears: usize,
    defer_misses: usize,
    emit_eoi: bool,
) -> (Vec<u8>, bool) {
    use std::collections::HashMap;
    let clear = 1u16 << min_code_size;
    let eoi = clear + 1;
    let first_code = clear + 2;
    let init_bits = u32::from(min_code_size) + 1;

    let mut bits = LsbBits::new();
    let mut code_size = init_bits;
    let mut next_code = first_code;
    let mut dict: HashMap<(u16, u8), u16> = HashMap::new();
    let mut deferred = 0usize;
    let mut hit_deferred = false;

    for _ in 0..leading_clears {
        bits.push(clear, code_size);
    }

    if let Some((&first, rest)) = indices.split_first() {
        let mut prefix = u16::from(first);
        for &b in rest {
            if let Some(&c) = dict.get(&(prefix, b)) {
                prefix = c;
                continue;
            }
            bits.push(prefix, code_size);
            if next_code < 4096 {
                dict.insert((prefix, b), next_code);
                if u32::from(next_code) == (1u32 << code_size) && code_size < 12 {
                    code_size += 1;
                }
                next_code += 1;
            } else if deferred < defer_misses {
                deferred += 1;
                hit_deferred = true;
            } else {
                bits.push(clear, code_size);
                dict.clear();
                code_size = init_bits;
                next_code = first_code;
                deferred = 0;
            }
            prefix = u16::from(b);
        }
        bits.push(prefix, code_size);
        if u32::from(next_code) == (1u32 << code_size) && code_size < 12 {
            code_size += 1;
        }
    }
    if emit_eoi {
        bits.push(eoi, code_size);
    }
    (bits.finish(), hit_deferred)
}

#[test]
fn gif_e2e_color_tables_and_versions_matrix() {
    let mut rng = SplitMix64::new(0x61F0_0001);
    let dims = [(1u16, 1u16), (1, 7), (7, 1), (2, 3), (17, 13), (33, 19)];
    let sizes = [2usize, 4, 8, 16, 32, 64, 128, 256];

    for (si, &n) in sizes.iter().enumerate() {
        let (w, h) = dims[si % dims.len()];
        let px_count = usize::from(w) * usize::from(h);
        let indices: Vec<u8> = (0..px_count)
            .map(|_| (rng.next_u8() as usize % n) as u8)
            .collect();
        let gpal = make_palette(n, si + 1);
        let lpal = make_palette(n, si + 50);

        for mode in 0..3 {
            for trns in [None, Some(0u8), Some((n - 1) as u8), Some(255u8)] {
                let mut buf = Vec::new();
                {
                    let g = if mode == 1 { &[][..] } else { &gpal[..] };
                    let mut enc = Encoder::new(&mut buf, w, h, g).unwrap();
                    let frame = Frame {
                        width: w,
                        height: h,
                        transparent: trns,
                        palette: (mode != 0).then(|| lpal.clone()),
                        buffer: Cow::Borrowed(&indices),
                        ..Frame::default()
                    };
                    enc.write_frame(&frame).unwrap();
                }
                // Exercise LSD sort flag, color resolution bits, bg index, and aspect ratio.
                if mode == 0 {
                    buf[10] |= 0x78;
                    buf[11] = (n - 1) as u8;
                    buf[12] = 49;
                }
                assert_matches_oracles(&buf, &format!("89a n={n} mode={mode} trns={trns:?}"));

                if trns.is_none() {
                    buf[..6].copy_from_slice(b"GIF87a");
                    assert_matches_oracles(&buf, &format!("87a n={n} mode={mode}"));
                }
            }
        }
    }

    // GCT (256 colors) overridden by smaller LCT (4 colors) and vice versa in one animation.
    let mut mixed = Vec::new();
    {
        let gpal = make_palette(256, 7);
        let mut enc = Encoder::new(&mut mixed, 5, 4, &gpal).unwrap();
        let f0: Vec<u8> = (0..20).map(|i| (i * 11) as u8).collect();
        enc.write_frame(&Frame {
            width: 5,
            height: 4,
            buffer: Cow::Owned(f0),
            ..Frame::default()
        })
        .unwrap();
        let f1: Vec<u8> = (0..20).map(|i| (i % 4) as u8).collect();
        enc.write_frame(&Frame {
            width: 5,
            height: 4,
            palette: Some(make_palette(4, 99)),
            transparent: Some(1),
            buffer: Cow::Owned(f1),
            ..Frame::default()
        })
        .unwrap();
        // Frame 2 reverts to GCT after frame 1's LCT.
        let f2: Vec<u8> = (0..20).map(|i| (255 - i * 3) as u8).collect();
        enc.write_frame(&Frame {
            width: 5,
            height: 4,
            buffer: Cow::Owned(f2),
            ..Frame::default()
        })
        .unwrap();
    }
    assert_matches_oracles(&mixed, "gct_lct_revert");

    // Out-of-palette index on frame 1 over an opaque frame 0 (2-color palette, index 3).
    let mut oop = Vec::new();
    push_gif_header(&mut oop, b"GIF89a", 2, 1, Some(&[10, 20, 30, 40, 50, 60]));
    let (lzw0, _) = encode_gif_lzw_custom(&[0, 1], 2, 1, 0, true);
    let (lzw1, _) = encode_gif_lzw_custom(&[3, 0], 2, 1, 0, true);
    push_raw_image(&mut oop, (0, 0, 2, 1), None, false, 2, &lzw0, &[255]);
    push_raw_image(&mut oop, (0, 0, 2, 1), None, false, 2, &lzw1, &[255]);
    oop.push(0x3B);
    assert_matches_oracles(&oop, "oop_frame1_over_opaque");
}

#[test]
fn gif_e2e_interlacing_all_heights_and_subrects() {
    let gpal = make_palette(16, 12);
    let widths = [1u16, 2, 3, 5, 8, 13];
    let mut heights: Vec<u16> = (1..=17).collect();
    heights.push(33);

    for (hi, &h) in heights.iter().enumerate() {
        let w = widths[hi % widths.len()];
        let indices: Vec<u8> = (0..usize::from(w) * usize::from(h))
            .map(|i| ((i * 3 + i / usize::from(w)) % 16) as u8)
            .collect();

        // Full-canvas interlaced frame 0.
        let mut buf = Vec::new();
        {
            let mut enc = Encoder::new(&mut buf, w, h, &gpal).unwrap();
            enc.write_frame(&Frame {
                width: w,
                height: h,
                interlaced: true,
                transparent: (hi % 2 == 0).then_some(5),
                buffer: Cow::Borrowed(&indices),
                ..Frame::default()
            })
            .unwrap();
        }
        assert_matches_oracles(&buf, &format!("interlaced_full_{w}x{h}"));

        // Offset sub-frame interlaced on a larger canvas across all 4 disposal modes.
        let cw = w + 3;
        let ch = h + 2;
        let mut sub = Vec::new();
        {
            let mut enc = Encoder::new(&mut sub, cw, ch, &gpal).unwrap();
            for (fi, disp) in [
                DisposalMethod::Keep,
                DisposalMethod::Previous,
                DisposalMethod::Background,
                DisposalMethod::Any,
            ]
            .into_iter()
            .enumerate()
            {
                let mut f_idx = indices.clone();
                for v in &mut f_idx {
                    *v = (*v + fi as u8) % 16;
                }
                enc.write_frame(&Frame {
                    left: (fi as u16) % 3,
                    top: (fi as u16) % 2,
                    width: w,
                    height: h,
                    interlaced: true,
                    dispose: disp,
                    delay: (fi as u16) * 7,
                    transparent: Some(3),
                    palette: (fi == 1).then(|| make_palette(16, 77)),
                    buffer: Cow::Owned(f_idx),
                    ..Frame::default()
                })
                .unwrap();
            }
        }
        assert_matches_oracles(&sub, &format!("interlaced_sub_{w}x{h}"));
    }
}

#[test]
fn gif_e2e_disposal_gce_extensions_and_loop_counts() {
    let budget = ResourceBudget::default();
    let gpal = make_palette(8, 3);
    let disposals = [
        DisposalMethod::Any,
        DisposalMethod::Keep,
        DisposalMethod::Background,
        DisposalMethod::Previous,
    ];

    // Full 4x4 disposal transition matrix with overlapping sub-frames and transparency.
    for (ai, &d0) in disposals.iter().enumerate() {
        for (bi, &d1) in disposals.iter().enumerate() {
            let mut buf = Vec::new();
            {
                let mut enc = Encoder::new(&mut buf, 8, 8, &gpal).unwrap();
                enc.write_frame(&Frame {
                    left: 1,
                    top: 1,
                    width: 5,
                    height: 5,
                    dispose: d0,
                    delay: 0,
                    transparent: Some(0),
                    buffer: Cow::Owned((0..25).map(|i| (i % 4) as u8).collect()),
                    ..Frame::default()
                })
                .unwrap();
                enc.write_frame(&Frame {
                    left: 2,
                    top: 2,
                    width: 5,
                    height: 5,
                    dispose: d1,
                    delay: 255,
                    transparent: Some(1),
                    buffer: Cow::Owned((0..25).map(|i| ((i + 1) % 5) as u8).collect()),
                    ..Frame::default()
                })
                .unwrap();
                // Probe frame with transparent pixels to observe disposal of frame 1.
                enc.write_frame(&Frame {
                    left: 0,
                    top: 0,
                    width: 8,
                    height: 8,
                    dispose: DisposalMethod::Keep,
                    delay: 65535,
                    transparent: Some(0),
                    buffer: Cow::Owned((0..64).map(|i| if i % 7 == 0 { 7 } else { 0 }).collect()),
                    ..Frame::default()
                })
                .unwrap();
            }
            assert_matches_oracles(&buf, &format!("disp_{ai}_{bi}"));
        }
    }

    // Reserved GCE disposal codes 4..=7, user-input flag, and transparent_flag=0 with index=0.
    let (lzw_01, _) = encode_gif_lzw_custom(&[0, 1], 2, 1, 0, true);
    for raw_disp in 4u8..=7 {
        let mut buf = Vec::new();
        push_gif_header(&mut buf, b"GIF89a", 2, 1, Some(&[10, 20, 30, 40, 50, 60]));
        // packed: disposal=raw_disp, user_input=1 (bit 1), transparent_flag=0 (bit 0).
        buf.extend_from_slice(&[
            0x21,
            0xF9,
            0x04,
            (raw_disp << 2) | 0x02,
            0x0A,
            0x00,
            0x00,
            0x00,
        ]);
        push_raw_image(&mut buf, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
        buf.push(0x3B);
        let frames = decode_gif_frames(&buf, &budget).unwrap();
        assert_eq!(frames[0].disposal, GifDisposal::Any);
        assert_eq!(frames[0].delay_cs, 10);
        // Index 0 must remain opaque because transparent_flag is 0.
        assert_eq!(frames[0].image.data, [10, 20, 30, 255, 40, 50, 60, 255]);
        assert_matches_oracles(&buf, &format!("reserved_disp_{raw_disp}"));
    }

    // Comment, unknown app extension, empty app extension, and unknown label between GCE & image
    // preserve the pending GCE; Plain Text extension consumes the pending GCE (GIF89a §23/§25).
    let mut ext_gif = Vec::new();
    push_gif_header(
        &mut ext_gif,
        b"GIF89a",
        2,
        1,
        Some(&[10, 20, 30, 40, 50, 60]),
    );
    // GCE: Background, delay=25, transparent=0
    ext_gif.extend_from_slice(&[0x21, 0xF9, 0x04, (2 << 2) | 1, 25, 0, 0, 0]);
    // Multi-subblock comment (255 + 3 bytes) + empty comment
    ext_gif.extend_from_slice(&[0x21, 0xFE]);
    push_subblocks(&mut ext_gif, &[b'c'; 258], &[255]);
    ext_gif.extend_from_slice(&[0x21, 0xFE, 0x00]);
    // Unknown application extensions (11-byte, non-11-byte, empty)
    ext_gif.extend_from_slice(&[0x21, 0xFF, 11]);
    ext_gif.extend_from_slice(b"XMP DataXMP");
    ext_gif.extend_from_slice(&[2, 0xAA, 0xBB, 0x00]);
    ext_gif.extend_from_slice(&[0x21, 0xFF, 4, b'T', b'E', b'S', b'T', 0x00]);
    ext_gif.extend_from_slice(&[0x21, 0xFF, 0x00]);
    // Unknown extension label 0x42
    ext_gif.extend_from_slice(&[0x21, 0x42, 3, 1, 2, 3, 0x00]);
    push_raw_image(&mut ext_gif, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
    // GCE followed by Plain Text Extension (0x01) -> consumed before frame 1.
    ext_gif.extend_from_slice(&[0x21, 0xF9, 0x04, (3 << 2) | 1, 99, 0, 1, 0]);
    ext_gif.extend_from_slice(&[0x21, 0x01, 12]);
    ext_gif.extend_from_slice(&[0u8; 12]);
    ext_gif.extend_from_slice(&[2, b'h', b'i', 0x00]);
    push_raw_image(&mut ext_gif, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
    ext_gif.push(0x3B);
    let ext_frames = decode_gif_frames(&ext_gif, &budget).unwrap();
    assert_eq!(ext_frames[0].delay_cs, 25);
    assert_eq!(ext_frames[0].disposal, GifDisposal::Background);
    assert_eq!(ext_frames[0].image.data, [0, 0, 0, 0, 40, 50, 60, 255]);
    assert_eq!(ext_frames[1].delay_cs, 0);
    assert_eq!(ext_frames[1].disposal, GifDisposal::Keep);
    assert_eq!(ext_frames[1].image.data, [10, 20, 30, 255, 40, 50, 60, 255]);

    // NETSCAPE2.0 and ANIMEXTS1.0 loop counts (before frame 0, after frame 0, with sub-block 0x02).
    for (ident, wire, after_frame, expected) in [
        (None, 0u16, false, LoopCount::Finite(1)),
        (Some(b"NETSCAPE2.0"), 0, false, LoopCount::Infinite),
        (Some(b"NETSCAPE2.0"), 1, false, LoopCount::Finite(2)),
        (Some(b"NETSCAPE2.0"), 2, false, LoopCount::Finite(3)),
        (Some(b"NETSCAPE2.0"), 255, false, LoopCount::Finite(256)),
        (Some(b"NETSCAPE2.0"), 65535, false, LoopCount::Finite(65536)),
        (Some(b"NETSCAPE2.0"), 0, true, LoopCount::Infinite),
        (Some(b"ANIMEXTS1.0"), 0, false, LoopCount::Infinite),
        (Some(b"ANIMEXTS1.0"), 5, false, LoopCount::Finite(6)),
    ] {
        let mut buf = Vec::new();
        push_gif_header(&mut buf, b"GIF89a", 2, 1, Some(&[1, 2, 3, 4, 5, 6]));
        let push_loop = |b: &mut Vec<u8>, id: &[u8; 11]| {
            let [lo, hi] = wire.to_le_bytes();
            b.extend_from_slice(&[0x21, 0xFF, 11]);
            b.extend_from_slice(id);
            // Non-loop buffering sub-block (0x02) ignored when present on NETSCAPE2.0.
            if after_frame {
                b.extend_from_slice(&[2, 0x02, 0x10]);
            }
            b.extend_from_slice(&[3, 0x01, lo, hi, 0x00]);
        };
        if !after_frame && let Some(id) = ident {
            push_loop(&mut buf, id);
        }
        push_raw_image(&mut buf, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
        if after_frame && let Some(id) = ident {
            push_loop(&mut buf, id);
        }
        buf.push(0x3B);
        let seq = decode_frames(&buf, &budget).unwrap();
        assert_eq!(seq.loop_count, expected, "ident={ident:?} wire={wire}");
        if !after_frame && ident != Some(b"ANIMEXTS1.0") {
            assert_matches_oracles(&buf, &format!("loop_{wire}"));
        }
    }

    // encode_frames loop-count round-trip & delay_ms rounding.
    let make_px = |c: [u8; 4]| {
        DecodedImage::new(
            ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap(),
            DecodeCapabilities::default(),
            c.repeat(4),
        )
        .unwrap()
    };
    for (lc, exp_rep) in [
        (LoopCount::Infinite, Repeat::Infinite),
        (LoopCount::Finite(1), Repeat::Finite(0)),
        (LoopCount::Finite(2), Repeat::Finite(1)),
        (LoopCount::Finite(65536), Repeat::Finite(65535)),
    ] {
        let seq = ImageSequence::new(
            2,
            2,
            vec![
                ImageFrame::new(make_px([255, 0, 0, 255])).with_delay_ms(4),
                ImageFrame::new(make_px([0, 255, 0, 255])).with_delay_ms(5),
                ImageFrame::new(make_px([0, 0, 255, 255])).with_delay_ms(14),
                ImageFrame::new(make_px([9, 9, 9, 255])).with_delay_ms(15),
                ImageFrame::new(make_px([1, 2, 3, 255])).with_delay_ms(u32::MAX),
            ],
        )
        .unwrap()
        .with_loop_count(lc);
        let enc = encode_frames(&seq, CodecFormat::Gif).unwrap();
        let (rep, meta) = oracle_gif_repeat_and_meta(&enc);
        assert_eq!(rep, exp_rep, "loop {lc:?}");
        let delays: Vec<u16> = meta.iter().map(|m| m.0).collect();
        assert_eq!(delays, [0, 1, 1, 2, u16::MAX]);
        assert_matches_oracles(&enc, &format!("enc_loop_{lc:?}"));
    }
    for bad_lc in [LoopCount::Finite(0), LoopCount::Finite(65537)] {
        let seq = ImageSequence::new(2, 2, vec![ImageFrame::new(make_px([1, 2, 3, 255]))])
            .unwrap()
            .with_loop_count(bad_lc);
        assert!(matches!(
            encode_frames(&seq, CodecFormat::Gif),
            Err(ImgError::MalformedContainer { .. })
        ));
    }
}

#[test]
fn gif_e2e_lzw_edge_cases_and_deferred_clear() {
    let budget = ResourceBudget::default();
    let mut rng = SplitMix64::new(0x61F0_0004);

    // Every min_code_size 2..=8 across exact code-width bump lengths (incl. final prefix + EOI).
    for mcs in 2u8..=8 {
        let n = 1usize << mcs;
        let pal = make_palette(n, usize::from(mcs));
        let mut lengths: Vec<u16> = (1..=20).collect();
        lengths.extend([
            31, 32, 33, 63, 64, 65, 127, 128, 129, 254, 255, 256, 257, 511, 512, 1025,
        ]);
        for len in lengths {
            let indices: Vec<u8> = (0..usize::from(len))
                .map(|i| ((i * 7 + rng.next_u8() as usize) % n) as u8)
                .collect();
            // gif 0.14 -> libimg
            let mut gbuf = Vec::new();
            {
                let mut enc = Encoder::new(&mut gbuf, len, 1, &pal).unwrap();
                enc.write_frame(&Frame {
                    width: len,
                    height: 1,
                    buffer: Cow::Borrowed(&indices),
                    ..Frame::default()
                })
                .unwrap();
            }
            assert_matches_oracles(&gbuf, &format!("gif_to_us mcs={mcs} len={len}"));

            // libimg -> gif 0.14 & image 0.25 (exact palette)
            let rgba: Vec<u8> = indices
                .iter()
                .flat_map(|&idx| {
                    let i = usize::from(idx) * 3;
                    [pal[i], pal[i + 1], pal[i + 2], 255]
                })
                .collect();
            let spec = ImageSpec::new(u32::from(len), 1, PixelFormat::RGBA8).unwrap();
            let ours = encode_gif(&spec, &rgba).unwrap();
            assert_matches_oracles(&ours, &format!("us_to_gif mcs={mcs} len={len}"));
            assert_eq!(decode_gif(&ours, &budget).unwrap().data, rgba);
        }
    }

    // KwKwK repeated patterns (constant, ABAB, ABCABC) and large 256x256 multi-reset noise.
    let pal256 = make_palette(256, 19);
    let patterns: Vec<(&str, u16, u16, Vec<u8>)> = vec![
        ("const_10k", 100, 100, vec![3u8; 10_000]),
        ("ab_4k", 64, 64, (0..4096).map(|i| (i % 2) as u8).collect()),
        (
            "abc_9k",
            90,
            100,
            (0..9000).map(|i| (i % 3) as u8).collect(),
        ),
        (
            "noise_256x256",
            256,
            256,
            (0..65_536).map(|_| rng.next_u8()).collect(),
        ),
    ];
    for (name, w, h, indices) in patterns {
        let mut gbuf = Vec::new();
        {
            let mut enc = Encoder::new(&mut gbuf, w, h, &pal256).unwrap();
            enc.write_frame(&Frame {
                width: w,
                height: h,
                buffer: Cow::Borrowed(&indices),
                ..Frame::default()
            })
            .unwrap();
        }
        assert_matches_oracles(&gbuf, &format!("pat_gif_{name}"));

        let rgba: Vec<u8> = indices
            .iter()
            .flat_map(|&idx| {
                let i = usize::from(idx) * 3;
                [pal256[i], pal256[i + 1], pal256[i + 2], 255]
            })
            .collect();
        let spec = ImageSpec::new(u32::from(w), u32::from(h), PixelFormat::RGBA8).unwrap();
        let ours = encode_gif(&spec, &rgba).unwrap();
        assert_matches_oracles(&ours, &format!("pat_ours_{name}"));
        assert_eq!(decode_gif(&ours, &budget).unwrap().data, rgba, "{name}");
    }

    // Deferred clear code: fill all 4096 entries, stay frozen for 600 misses (repeating earlier
    // tail so entry 4095 and other frozen entries are exercised), then clear and continue.
    let (dw, dh) = (128u16, 128u16);
    let mut deferred_idx: Vec<u8> = (0..10_000).map(|_| rng.next_u8()).collect();
    let replay = deferred_idx[3500..9884].to_vec();
    deferred_idx.extend_from_slice(&replay);
    assert_eq!(deferred_idx.len(), usize::from(dw) * usize::from(dh));
    let (lzw_def, hit_deferred) = encode_gif_lzw_custom(&deferred_idx, 8, 1, 600, true);
    assert!(hit_deferred, "expected deferred-clear path to trigger");
    for (sb_name, sb_pat) in [
        ("sb255", &[255usize][..]),
        ("sb1", &[1usize][..]),
        ("sb_irreg", &[1usize, 2, 3, 7, 255, 1][..]),
    ] {
        let mut buf = Vec::new();
        push_gif_header(&mut buf, b"GIF89a", dw, dh, Some(&pal256));
        push_raw_image(&mut buf, (0, 0, dw, dh), None, false, 8, &lzw_def, sb_pat);
        buf.push(0x3B);
        assert_matches_oracles(&buf, &format!("deferred_clear_{sb_name}"));
    }

    // Multiple consecutive leading clears, omitted initial clear, and trailing sub-block after EOI.
    let sample: Vec<u8> = (0..64).map(|i| (i % 4) as u8).collect();
    let pal4 = make_palette(4, 2);
    for leading_clears in [0usize, 1, 4] {
        let (lzw, _) = encode_gif_lzw_custom(&sample, 2, leading_clears, 0, true);
        let mut buf = Vec::new();
        push_gif_header(&mut buf, b"GIF89a", 8, 8, Some(&pal4));
        push_raw_image(&mut buf, (0, 0, 8, 8), None, false, 2, &lzw, &[1, 3, 2]);
        buf.push(0x3B);
        assert_matches_oracles(&buf, &format!("leading_clears_{leading_clears}"));
    }
    // Trailing sub-block after EOI followed by a valid second frame.
    let (lzw_a, _) = encode_gif_lzw_custom(&[0, 1, 2, 3], 2, 1, 0, true);
    let (lzw_b, _) = encode_gif_lzw_custom(&[3, 2, 1, 0], 2, 1, 0, true);
    let mut trail = Vec::new();
    push_gif_header(&mut trail, b"GIF89a", 2, 2, Some(&pal4));
    trail.extend_from_slice(&[0x2C, 0, 0, 0, 0, 2, 0, 2, 0, 0, 2]);
    trail.push(lzw_a.len() as u8);
    trail.extend_from_slice(&lzw_a);
    trail.extend_from_slice(&[3, 0xDE, 0xAD, 0xBE, 0x00]); // trailing bytes after EOI
    push_raw_image(&mut trail, (0, 0, 2, 2), None, false, 2, &lzw_b, &[255]);
    trail.push(0x3B);
    let tf = decode_gif_frames(&trail, &budget).unwrap();
    assert_eq!(tf.len(), 2);
    assert_eq!(&tf[0].image.data[..3], &pal4[0..3]);
    assert_eq!(&tf[1].image.data[..3], &pal4[9..12]);

    // Extra LZW pixels past w*h (stream has 6 pixels for a 2x2 frame) stops cleanly at 4.
    let (lzw_extra, _) = encode_gif_lzw_custom(&[0, 1, 2, 3, 0, 1], 2, 1, 0, true);
    let mut extra_buf = Vec::new();
    push_gif_header(&mut extra_buf, b"GIF89a", 2, 2, Some(&pal4));
    push_raw_image(
        &mut extra_buf,
        (0, 0, 2, 2),
        None,
        false,
        2,
        &lzw_extra,
        &[255],
    );
    extra_buf.push(0x3B);
    let dec_extra = decode_gif(&extra_buf, &budget).unwrap();
    assert_eq!(dec_extra.data, tf[0].image.data);
}

#[test]
fn gif_e2e_encoder_quantization_and_layouts_bidirectional() {
    let budget = ResourceBudget::default();

    // All 4 U8 layouts (Gray, GrayAlpha, Rgb, Rgba).
    for (layout, data, expected_rgba) in [
        (
            ChannelLayout::Gray,
            vec![0u8, 128, 255, 42],
            vec![
                0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255, 42, 42, 42, 255,
            ],
        ),
        (
            ChannelLayout::GrayAlpha,
            vec![10, 0, 20, 127, 30, 128, 40, 255],
            vec![0, 0, 0, 0, 0, 0, 0, 0, 30, 30, 30, 255, 40, 40, 40, 255],
        ),
        (
            ChannelLayout::Rgb,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 255, 255, 255],
            vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 255, 255, 255, 255],
        ),
        (
            ChannelLayout::Rgba,
            vec![9, 8, 7, 0, 9, 8, 7, 1, 9, 8, 7, 127, 9, 8, 7, 128],
            vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 8, 7, 255],
        ),
    ] {
        let fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false).unwrap();
        let spec = ImageSpec::new(2, 2, fmt).unwrap();
        let enc = encode_gif(&spec, &data).unwrap();
        assert_matches_oracles(&enc, &format!("layout_{layout:?}"));
        assert_eq!(decode_gif(&enc, &budget).unwrap().data, expected_rgba);
    }

    // Exact-palette boundaries including [255, 255, 255] at index 255 and 255 + transparent.
    for n in [1usize, 2, 3, 4, 127, 128, 255, 256] {
        let mut rgba = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = if i == n - 1 && n == 256 {
                255u8
            } else {
                i as u8
            };
            rgba.extend_from_slice(&[v, v, v, 255]);
        }
        let spec = ImageSpec::new(n as u32, 1, PixelFormat::RGBA8).unwrap();
        let enc = encode_gif(&spec, &rgba).unwrap();
        assert_matches_oracles(&enc, &format!("exact_{n}"));
        assert_eq!(decode_gif(&enc, &budget).unwrap().data, rgba, "exact_{n}");
    }
    // 255 opaque + 1 transparent -> lossless; 256 opaque + 1 transparent -> quantized, alpha exact.
    for opaque in [0usize, 1, 255, 256] {
        let mut rgba = Vec::with_capacity((opaque + 1) * 4);
        for i in 0..opaque {
            rgba.extend_from_slice(&[i as u8, (255 - i) as u8, ((i * 3) & 0xFF) as u8, 255]);
        }
        rgba.extend_from_slice(&[123, 45, 67, 0]);
        let spec = ImageSpec::new((opaque + 1) as u32, 1, PixelFormat::RGBA8).unwrap();
        let enc = encode_gif(&spec, &rgba).unwrap();
        assert_matches_oracles(&enc, &format!("opaque_{opaque}_plus_trns"));
        let dec = decode_gif(&enc, &budget).unwrap();
        assert_eq!(&dec.data[opaque * 4..], &[0, 0, 0, 0]);
        if opaque <= 255 {
            assert_eq!(&dec.data[..opaque * 4], &rgba[..opaque * 4]);
        }
    }

    // > 256 colors: 128x128 smooth RGB gradient with transparent stripe (determinism + MAE).
    let (gw, gh) = (128u32, 128u32);
    let mut grad = Vec::with_capacity((gw * gh * 4) as usize);
    for y in 0..gh {
        for x in 0..gw {
            let a = if x == 0 && y % 4 == 0 { 0 } else { 255 };
            grad.extend_from_slice(&[(x * 2) as u8, (y * 2) as u8, ((x + y) & 0xFF) as u8, a]);
        }
    }
    let gspec = ImageSpec::new(gw, gh, PixelFormat::RGBA8).unwrap();
    let enc1 = encode_gif(&gspec, &grad).unwrap();
    let enc2 = encode_gif(&gspec, &grad).unwrap();
    assert_eq!(enc1, enc2, "GIF quantization must be deterministic");
    assert_matches_oracles(&enc1, "median_cut_gradient");
    let dec = decode_gif(&enc1, &budget).unwrap();
    let mut abs_sum = 0u64;
    let mut count = 0u64;
    for (s, d) in grad
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dec.data.as_chunks::<4>().0)
    {
        if s[3] == 0 {
            assert_eq!(*d, [0, 0, 0, 0]);
        } else {
            assert_eq!(d[3], 255);
            for c in 0..3 {
                abs_sum += u64::from(s[c].abs_diff(d[c]));
                count += 1;
            }
        }
    }
    let mae = abs_sum as f64 / count as f64;
    assert!(mae < 8.0, "expected gradient MAE < 8.0, got {mae:.2}");

    // encode_frames with offset sub-frames and mixed U8 layouts.
    let f_gray = DecodedImage::new(
        ImageSpec::new(6, 6, PixelFormat::GRAY8).unwrap(),
        DecodeCapabilities::default(),
        vec![100u8; 36],
    )
    .unwrap();
    let f_rgb = DecodedImage::new(
        ImageSpec::new(3, 3, PixelFormat::RGB8).unwrap(),
        DecodeCapabilities::default(),
        [250u8, 10, 20].repeat(9),
    )
    .unwrap();
    let f_rgba = DecodedImage::new(
        ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        vec![0, 0, 0, 0, 10, 200, 30, 255, 10, 200, 30, 255, 0, 0, 0, 0],
    )
    .unwrap();
    let seq = ImageSequence::new(
        6,
        6,
        vec![
            ImageFrame::new(f_gray).with_disposal(FrameDisposal::None),
            ImageFrame::new(f_rgb)
                .with_offset(1, 2)
                .with_delay_ms(40)
                .with_disposal(FrameDisposal::Previous),
            ImageFrame::new(f_rgba)
                .with_offset(2, 2)
                .with_delay_ms(80)
                .with_disposal(FrameDisposal::Background),
        ],
    )
    .unwrap()
    .with_loop_count(LoopCount::Infinite);
    let seq_enc = encode_frames(&seq, CodecFormat::Gif).unwrap();
    assert_matches_oracles(&seq_enc, "mixed_layout_subframes");

    // encode_frames_with_budget exact output-cap check on a small multi-color frame where
    // encoded GIF (header + palette + LZW) exceeds raw RGBA bytes.
    let tiny = DecodedImage::new(
        ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255],
    )
    .unwrap();
    let tiny_seq = ImageSequence::new(2, 2, vec![ImageFrame::new(tiny)]).unwrap();
    let tiny_full = encode_frames(&tiny_seq, CodecFormat::Gif).unwrap();
    assert!(tiny_full.len() > 16);
    assert!(matches!(
        encode_frames_with_budget(
            &tiny_seq,
            CodecFormat::Gif,
            &ResourceBudget {
                max_live_bytes: (tiny_full.len() - 1) as u64,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert_eq!(
        encode_frames_with_budget(
            &tiny_seq,
            CodecFormat::Gif,
            &ResourceBudget {
                max_live_bytes: tiny_full.len() as u64,
                ..ResourceBudget::default()
            }
        )
        .unwrap(),
        tiny_full
    );

    // Encoder rejection matrix.
    assert!(matches!(
        encode_gif(&ImageSpec::new(1, 1, PixelFormat::GRAY16).unwrap(), &[0, 0]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_gif(
            &ImageSpec::new(1, 1, PixelFormat::RGBA_F32).unwrap(),
            &[0u8; 16]
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let planar = PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap();
    assert!(matches!(
        encode_gif(&ImageSpec::new(1, 1, planar).unwrap(), &[0, 0, 0]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_gif(
            &ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap(),
            &[0u8; 8]
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        encode_gif(
            &ImageSpec::new(65_536, 1, PixelFormat::GRAY8).unwrap(),
            &vec![0u8; 65_536]
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        encode_gif(
            &ImageSpec::new(1, 65_536, PixelFormat::GRAY8).unwrap(),
            &vec![0u8; 65_536]
        ),
        Err(ImgError::MalformedContainer { .. })
    ));
    let one = GifFrameInput {
        rgba8: &[0, 0, 0, 255],
        delay_cs: 0,
        disposal: GifDisposal::Any,
    };
    assert!(encode_gif_frames(0, 1, std::slice::from_ref(&one), false).is_err());
    assert!(encode_gif_frames(1, 0, std::slice::from_ref(&one), false).is_err());
    assert!(encode_gif_frames(1, 1, &[], false).is_err());
    assert!(encode_gif_frames(2, 1, std::slice::from_ref(&one), false).is_err());
}

#[test]
fn gif_e2e_corrupt_truncated_and_budget_bombs() {
    let budget = ResourceBudget::default();
    let pal2 = [10u8, 20, 30, 40, 50, 60];
    let (lzw_01, _) = encode_gif_lzw_custom(&[0, 1], 2, 1, 0, true);

    // Invalid signatures, zero dims, zero frames, missing trailer, unknown introducers.
    assert!(decode_gif(&[], &budget).is_err());
    for sig in [b"GIF88a", b"GIF90a", b"NOTGIF"] {
        let mut b = Vec::new();
        push_gif_header(&mut b, sig, 2, 1, Some(&pal2));
        push_raw_image(&mut b, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
        b.push(0x3B);
        assert!(decode_gif(&b, &budget).is_err(), "sig={sig:?}");
    }
    for (w, h) in [(0u16, 1u16), (1, 0), (0, 0)] {
        let mut b = Vec::new();
        push_gif_header(&mut b, b"GIF89a", w, h, Some(&pal2));
        b.push(0x3B);
        assert!(decode_gif(&b, &budget).is_err());
    }
    let mut no_frames = Vec::new();
    push_gif_header(&mut no_frames, b"GIF89a", 2, 1, Some(&pal2));
    no_frames.push(0x3B);
    assert!(decode_gif(&no_frames, &budget).is_err());
    for bad_intro in [0x00u8, 0x2D, 0xFF] {
        let mut b = Vec::new();
        push_gif_header(&mut b, b"GIF89a", 2, 1, Some(&pal2));
        b.push(bad_intro);
        b.push(0x3B);
        assert!(decode_gif(&b, &budget).is_err());
    }

    // Invalid GCE block sizes and non-zero GCE terminator.
    for gce in [
        vec![0x21, 0xF9, 0x00],
        vec![0x21, 0xF9, 0x03, 0, 0, 0, 0],
        vec![0x21, 0xF9, 0x05, 0, 0, 0, 0, 0, 0],
        vec![0x21, 0xF9, 0x04, 0, 0, 0, 0, 0x01, 0x00, 0x00],
    ] {
        let mut b = Vec::new();
        push_gif_header(&mut b, b"GIF89a", 2, 1, Some(&pal2));
        b.extend_from_slice(&gce);
        push_raw_image(&mut b, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
        b.push(0x3B);
        assert!(matches!(
            decode_gif(&b, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }

    // Out-of-bounds frame rectangles (including u16 addition overflow).
    for rect in [
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (1, 0, 2, 1),
        (0, 1, 1, 1),
        (65535, 0, 2, 1),
        (0, 65535, 1, 2),
    ] {
        let mut b = Vec::new();
        push_gif_header(&mut b, b"GIF89a", 2, 1, Some(&pal2));
        push_raw_image(&mut b, rect, None, false, 2, &lzw_01, &[255]);
        b.push(0x3B);
        assert!(matches!(
            decode_gif(&b, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
    }

    // Frame 0 has LCT only, frame 1 has neither GCT nor LCT -> frame 0 ok, decode_gif_frames err.
    let mut f1_no_pal = Vec::new();
    push_gif_header(&mut f1_no_pal, b"GIF89a", 2, 1, None);
    push_raw_image(
        &mut f1_no_pal,
        (0, 0, 2, 1),
        Some(&pal2),
        false,
        2,
        &lzw_01,
        &[255],
    );
    push_raw_image(
        &mut f1_no_pal,
        (0, 0, 2, 1),
        None,
        false,
        2,
        &lzw_01,
        &[255],
    );
    f1_no_pal.push(0x3B);
    assert!(decode_gif(&f1_no_pal, &budget).is_ok());
    assert!(matches!(
        decode_gif_frames(&f1_no_pal, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Invalid LZW min_code_size.
    for bad_mcs in [0u8, 1, 9, 11, 12, 13, 255] {
        let mut b = Vec::new();
        push_gif_header(&mut b, b"GIF89a", 2, 1, Some(&pal2));
        push_raw_image(
            &mut b,
            (0, 0, 2, 1),
            None,
            false,
            bad_mcs,
            &[0x00, 0x00],
            &[255],
        );
        b.push(0x3B);
        assert!(
            matches!(
                decode_gif(&b, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "bad_mcs={bad_mcs}"
        );
    }

    // Invalid LZW codes: first_code (6) right after clear (4); code 7 > next_code (6); short LZW.
    let mut bad_kwkwk = LsbBits::new();
    bad_kwkwk.push(4, 3);
    bad_kwkwk.push(6, 3);
    bad_kwkwk.push(5, 3);
    let mut bad_oob = LsbBits::new();
    bad_oob.push(4, 3);
    bad_oob.push(0, 3);
    bad_oob.push(7, 3);
    bad_oob.push(5, 3);
    let (short_lzw, _) = encode_gif_lzw_custom(&[0], 2, 1, 0, true);
    for (lbl, payload) in [
        ("kwkwk_no_prev", bad_kwkwk.finish()),
        ("code_gt_next", bad_oob.finish()),
        ("short_eoi", short_lzw),
        ("empty_subblocks", Vec::new()),
    ] {
        let mut b = Vec::new();
        push_gif_header(&mut b, b"GIF89a", 2, 1, Some(&pal2));
        push_raw_image(&mut b, (0, 0, 2, 1), None, false, 2, &payload, &[255]);
        b.push(0x3B);
        assert!(
            matches!(
                decode_gif(&b, &budget),
                Err(ImgError::MalformedContainer { .. })
            ),
            "{lbl}"
        );
    }

    // Every-prefix truncation sweep + SliceSource/StreamSource parity + budget guards.
    let mut anim = Vec::new();
    {
        let mut enc = Encoder::new(&mut anim, 8, 8, &make_palette(4, 1)).unwrap();
        enc.set_repeat(Repeat::Finite(2)).unwrap();
        for fi in 0..3u8 {
            enc.write_frame(&Frame {
                width: 8,
                height: 8,
                interlaced: fi == 1,
                delay: 5 + u16::from(fi),
                dispose: DisposalMethod::Background,
                transparent: Some(0),
                buffer: Cow::Owned((0..64).map(|i| (i + fi) % 4).collect()),
                ..Frame::default()
            })
            .unwrap();
        }
    }
    for cut in 0..anim.len() {
        assert!(decode_gif(&anim[..cut], &budget).is_err(), "cut={cut}");
        assert!(
            decode_gif_frames(&anim[..cut], &budget).is_err(),
            "cut={cut}"
        );
    }
    let seq = decode_frames(&anim, &budget).unwrap();
    let (s1, _) = decode_frames_source(&SliceSource::new(&anim), &budget).unwrap();
    let (s2, _) =
        decode_frames_source(&StreamSource::new(Cursor::new(anim.clone())), &budget).unwrap();
    assert_eq!(seq, s1);
    assert_eq!(seq, s2);

    // 8x8 RGBA8 = 256 B/frame, 3 frames: decode_gif=256, decode_gif_frames=768, decode_frames=1024.
    assert!(matches!(
        decode_gif(
            &anim,
            &ResourceBudget {
                max_live_bytes: 255,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_gif(
            &anim,
            &ResourceBudget {
                max_live_bytes: 256,
                ..ResourceBudget::default()
            }
        )
        .is_ok()
    );
    assert!(matches!(
        decode_gif_frames(
            &anim,
            &ResourceBudget {
                max_live_bytes: 767,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(matches!(
        decode_frames(
            &anim,
            &ResourceBudget {
                max_live_bytes: 1023,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_frames(
            &anim,
            &ResourceBudget {
                max_live_bytes: 1024,
                ..ResourceBudget::default()
            }
        )
        .is_ok()
    );
    assert!(matches!(
        decode_gif(
            &anim,
            &ResourceBudget {
                max_height: 7,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Height,
            ..
        })
    ));
    assert!(matches!(
        decode_gif(
            &anim,
            &ResourceBudget {
                max_bytes_read: (anim.len() - 1) as u64,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));

    // Extension block storm hits max_ifd_entries.
    let mut storm = Vec::new();
    push_gif_header(&mut storm, b"GIF89a", 2, 1, Some(&pal2));
    for _ in 0..32 {
        storm.extend_from_slice(&[0x21, 0xFE, 0x00]);
    }
    push_raw_image(&mut storm, (0, 0, 2, 1), None, false, 2, &lzw_01, &[255]);
    storm.push(0x3B);
    assert!(matches!(
        decode_gif(
            &storm,
            &ResourceBudget {
                max_ifd_entries: 16,
                max_frames: 4,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));
}
