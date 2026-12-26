#![cfg(feature = "gif")]
#![forbid(unsafe_code)]

use std::io::Cursor;

use gif::{DisposalMethod, Encoder, Frame, Repeat};
use image::AnimationDecoder as _;
use image::ImageDecoder as _;
use libimg_codec::preflight::check_container_preflight;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, GifDisposal, GifFrameInput, decode_auto, decode_gif,
    decode_gif_frames, encode_format, encode_gif, encode_gif_frames,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

fn solid_rgba(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for _ in 0..(w * h) {
        out.extend_from_slice(&rgba);
    }
    out
}

#[test]
fn gif_single_frame_roundtrip_and_differential() {
    let budget = ResourceBudget::default();

    let w = 16u32;
    let h = 12u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            if (x + y) % 2 == 0 {
                rgba.extend_from_slice(&[220, 40, 20, 255]);
            } else {
                rgba.extend_from_slice(&[30, 180, 240, 255]);
            }
        }
    }
    let fmt = PixelFormat::new(ChannelLayout::Rgba, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut spec = ImageSpec::new(w, h, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    spec.color.alpha = AlphaMode::Straight;
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), rgba.clone()).unwrap();

    let encoded = encode_gif(&img.spec, &img.data).unwrap();
    let report = check_container_preflight(&encoded, &budget).unwrap();
    assert_eq!(report.container, ContainerKind::Gif);
    assert_eq!(report.width, Some(w));
    assert_eq!(report.height, Some(h));
    assert_eq!(report.frames, 1);

    let (detected, decoded) = decode_auto(&encoded, &budget).unwrap();
    assert_eq!(detected, CodecFormat::Gif);
    assert_eq!(decoded.spec.format, PixelFormat::RGBA8);
    assert_eq!(decoded.capabilities.seek_tier, SeekTier::TierCSequential);
    assert_eq!(decoded.data, rgba);

    // Differential check against image crate's GIF decoder.
    let ref_dec = image::codecs::gif::GifDecoder::new(Cursor::new(&encoded)).unwrap();
    let mut ref_buf = vec![0u8; ref_dec.total_bytes() as usize];
    ref_dec.read_image(&mut ref_buf).unwrap();
    assert_eq!(decoded.data, ref_buf);

    let via_dispatch = encode_format(&img, CodecFormat::Gif).unwrap();
    assert_eq!(decode_gif(&via_dispatch, &budget).unwrap().data, rgba);
}

#[test]
fn gif_multiframe_subframe_disposal_and_differential() {
    let budget = ResourceBudget::default();

    // Build a 3-frame 10x8 GIF with sub-frame offsets, transparency, and Keep + Background disposal.
    let f0_bytes = solid_rgba(10, 8, [10, 20, 200, 255]);
    let mut f1_bytes = solid_rgba(4, 4, [240, 30, 30, 255]);
    // Make top-left pixel of sub-frame 1 transparent so underlying blue shows through.
    f1_bytes[3] = 0;
    let f2_bytes = solid_rgba(2, 2, [20, 220, 40, 255]);

    let mut gif_bytes = Vec::new();
    {
        let mut enc = Encoder::new(&mut gif_bytes, 10, 8, &[]).unwrap();
        enc.set_repeat(Repeat::Infinite).unwrap();

        let mut frame0 = Frame::from_rgba_speed(10, 8, &mut f0_bytes.clone(), 1);
        frame0.delay = 5;
        frame0.dispose = DisposalMethod::Keep;
        enc.write_frame(&frame0).unwrap();

        let mut frame1 = Frame::from_rgba_speed(4, 4, &mut f1_bytes.clone(), 1);
        frame1.left = 2;
        frame1.top = 2;
        frame1.delay = 10;
        frame1.dispose = DisposalMethod::Background;
        enc.write_frame(&frame1).unwrap();

        let mut frame2 = Frame::from_rgba_speed(2, 2, &mut f2_bytes.clone(), 1);
        frame2.left = 4;
        frame2.top = 4;
        frame2.delay = 15;
        frame2.dispose = DisposalMethod::Keep;
        enc.write_frame(&frame2).unwrap();
    }

    let report = check_container_preflight(&gif_bytes, &budget).unwrap();
    assert_eq!(report.container, ContainerKind::Gif);
    assert_eq!(report.frames, 3);

    let frames = decode_gif_frames(&gif_bytes, &budget).unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].delay_cs, 5);
    assert_eq!(frames[1].delay_cs, 10);
    assert_eq!(frames[2].delay_cs, 15);
    assert_eq!(frames[1].disposal, GifDisposal::Background);

    // Differential against image::codecs::gif::GifDecoder::into_frames!
    let ref_dec = image::codecs::gif::GifDecoder::new(Cursor::new(&gif_bytes)).unwrap();
    let ref_frames = ref_dec.into_frames().collect_frames().unwrap();
    assert_eq!(ref_frames.len(), 3);
    for (idx, (ours, theirs)) in frames.iter().zip(ref_frames.iter()).enumerate() {
        assert_eq!(
            ours.image.data,
            theirs.buffer().as_raw().as_slice(),
            "composited frame {idx} mismatch vs image crate"
        );
    }

    // Roundtrip encode_gif_frames + decode_gif_frames (including GifDisposal::Previous).
    let f0 = solid_rgba(8, 8, [255, 0, 0, 255]);
    let f1 = solid_rgba(8, 8, [0, 255, 0, 255]);
    let mut f2 = solid_rgba(8, 8, [0, 0, 255, 255]);
    // Transparent pixel 0 in f2 must reveal f0's red (restored by f1's Previous disposal), not f1's green.
    f2[..4].copy_from_slice(&[0, 0, 0, 0]);
    let anim = encode_gif_frames(
        8,
        8,
        &[
            GifFrameInput {
                rgba8: &f0,
                delay_cs: 8,
                disposal: GifDisposal::Keep,
            },
            GifFrameInput {
                rgba8: &f1,
                delay_cs: 12,
                disposal: GifDisposal::Previous,
            },
            GifFrameInput {
                rgba8: &f2,
                delay_cs: 16,
                disposal: GifDisposal::Background,
            },
        ],
        true,
    )
    .unwrap();
    let dec_anim = decode_gif_frames(&anim, &budget).unwrap();
    assert_eq!(dec_anim.len(), 3);
    assert_eq!(dec_anim[0].image.data, f0);
    assert_eq!(dec_anim[1].image.data, f1);
    assert_eq!(dec_anim[1].disposal, GifDisposal::Previous);
    assert_eq!(&dec_anim[2].image.data[..4], &[255, 0, 0, 255]);
    assert_eq!(&dec_anim[2].image.data[4..8], &[0, 0, 255, 255]);
    assert_eq!(dec_anim[2].disposal, GifDisposal::Background);
}

#[test]
fn gif_adversarial_bombs_and_truncation() {
    let f0 = solid_rgba(16, 16, [10, 20, 30, 255]);
    let f1 = solid_rgba(16, 16, [40, 50, 60, 255]);
    let anim = encode_gif_frames(
        16,
        16,
        &[
            GifFrameInput {
                rgba8: &f0,
                delay_cs: 5,
                disposal: GifDisposal::Keep,
            },
            GifFrameInput {
                rgba8: &f1,
                delay_cs: 5,
                disposal: GifDisposal::Keep,
            },
        ],
        false,
    )
    .unwrap();

    let tight_frames = ResourceBudget {
        max_frames: 1,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_gif_frames(&anim, &tight_frames),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));

    // Craft GIF89a bomb claiming 65535 x 65535 logical screen -> BudgetExceeded(Pixels) under
    // default budget and BudgetExceeded(Width) under tight width budget.
    let mut bomb = b"GIF89a".to_vec();
    bomb.extend_from_slice(&65535u16.to_le_bytes());
    bomb.extend_from_slice(&65535u16.to_le_bytes());
    bomb.extend_from_slice(&[0x00, 0x00, 0x00, 0x3B]);
    assert!(matches!(
        decode_gif(&bomb, &ResourceBudget::default()),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Pixels,
            ..
        })
    ));
    let tight_width = ResourceBudget {
        max_width: 4096,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_gif(&bomb, &tight_width),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    // Truncated stream fails cleanly.
    let err = decode_gif(&anim[..14], &ResourceBudget::default()).unwrap_err();
    assert!(matches!(
        err,
        ImgError::MalformedContainer { .. } | ImgError::IoError { .. }
    ));
}

#[test]
fn gif_frame0_fast_path_matches_frames_for_subframe_interlaced_oop_and_missing_palette() {
    use std::borrow::Cow;

    let budget = ResourceBudget::default();

    // 1. Offset sub-frame (left=1, top=1, 2x2 on 4x3) with local palette + transparent index 1
    // whose RGB entry is non-zero (must composite to [0, 0, 0, 0], not [200, 100, 50, 0]).
    let mut sub_buf = Vec::new();
    {
        let mut enc = Encoder::new(&mut sub_buf, 4, 3, &[9, 9, 9, 8, 8, 8]).unwrap();
        let frame = Frame {
            left: 1,
            top: 1,
            width: 2,
            height: 2,
            transparent: Some(1),
            palette: Some(vec![10, 20, 30, 200, 100, 50]),
            buffer: Cow::Borrowed(&[0, 1, 1, 0]),
            ..Frame::default()
        };
        enc.write_frame(&frame).unwrap();
    }
    let sub_img = decode_gif(&sub_buf, &budget).unwrap();
    let sub_frames = decode_gif_frames(&sub_buf, &budget).unwrap();
    assert_eq!(sub_img.data, sub_frames[0].image.data);
    // (0,0) outside sub-frame, (1,1) opaque idx 0, (2,1) transparent idx 1 -> [0,0,0,0].
    assert_eq!(&sub_img.data[0..4], &[0, 0, 0, 0]);
    assert_eq!(&sub_img.data[(4 + 1) * 4..(4 + 2) * 4], &[10, 20, 30, 255]);
    assert_eq!(&sub_img.data[(4 + 2) * 4..(4 + 3) * 4], &[0, 0, 0, 0]);
    assert_eq!(
        &sub_img.data[(2 * 4 + 2) * 4..(2 * 4 + 3) * 4],
        &[10, 20, 30, 255]
    );

    // 2. Interlaced 4x9 frame 0 with global palette + transparent index 2.
    let mut inter_buf = Vec::new();
    {
        let gpal = [255, 0, 0, 0, 255, 0, 0, 0, 255, 40, 50, 60];
        let mut enc = Encoder::new(&mut inter_buf, 4, 9, &gpal).unwrap();
        let indices: Vec<u8> = (0u8..36).map(|i| (i + i / 4) % 4).collect();
        let frame = Frame {
            width: 4,
            height: 9,
            interlaced: true,
            transparent: Some(2),
            buffer: Cow::Owned(indices),
            ..Frame::default()
        };
        enc.write_frame(&frame).unwrap();
    }
    let inter_img = decode_gif(&inter_buf, &budget).unwrap();
    let inter_frames = decode_gif_frames(&inter_buf, &budget).unwrap();
    assert_eq!(inter_img.data, inter_frames[0].image.data);

    // 3. Out-of-palette index (2-color palette, pixel index 3) -> [0, 0, 0, 0], matching frames.
    // Raw LZW (min_code_size = 2): clear=4, idx=0, idx=3, eoi=5 (3-bit codes: 100 000 011 101).
    let oop_gif: Vec<u8> = vec![
        b'G',
        b'I',
        b'F',
        b'8',
        b'9',
        b'a',
        2,
        0,
        1,
        0, // 2x1
        0x80,
        0,
        0, // GCT flag, 2 entries (size field 0)
        11,
        22,
        33,
        44,
        55,
        66, // 2 RGB entries
        0x2C,
        0,
        0,
        0,
        0,
        2,
        0,
        1,
        0,
        0x00, // image descriptor
        0x02, // LZW min code size = 2
        0x02,
        0b1100_0100,
        0b0000_1010, // 4, 0, 3, 5 packed LSB-first
        0x00,
        0x3B,
    ];
    let oop_img = decode_gif(&oop_gif, &budget).unwrap();
    let oop_frames = decode_gif_frames(&oop_gif, &budget).unwrap();
    assert_eq!(oop_img.data, oop_frames[0].image.data);
    assert_eq!(oop_img.data, vec![11, 22, 33, 255, 0, 0, 0, 0]);

    // 4. Missing both global and local color tables -> MalformedContainer.
    let no_pal_gif: Vec<u8> = vec![
        b'G',
        b'I',
        b'F',
        b'8',
        b'9',
        b'a',
        2,
        0,
        1,
        0,
        0x00,
        0,
        0, // no GCT
        0x2C,
        0,
        0,
        0,
        0,
        2,
        0,
        1,
        0,
        0x00, // no LCT
        0x02,
        0x02,
        0b1100_0100,
        0b0000_1010,
        0x00,
        0x3B,
    ];
    assert!(matches!(
        decode_gif(&no_pal_gif, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
}
