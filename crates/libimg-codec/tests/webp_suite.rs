#![cfg(feature = "webp")]
#![forbid(unsafe_code)]

use std::io::Cursor;
use std::sync::Arc;

use image::AnimationDecoder as _;
use image::ImageDecoder as _;
use image::ImageEncoder as _;
use libimg_codec::preflight::{check_container_prefix_preflight, check_container_preflight};
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, decode_auto, decode_webp, decode_webp_frames,
    encode_format, encode_webp,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType,
};

fn make_image(width: u32, height: u32, layout: ChannelLayout) -> DecodedImage {
    let ch = layout.channel_count() as usize;
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * ch);
    for y in 0..height {
        for x in 0..width {
            for c in 0..ch {
                let v = ((x * 29 + y * 13 + (c as u32) * 71) & 0xFF) as u8;
                data.push(if c == 3 && (x + y) % 5 == 0 { 128 } else { v });
            }
        }
    }
    let fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false).unwrap();
    let mut spec = ImageSpec::new(width, height, fmt).unwrap();
    spec.color = ColorInfo::srgb();
    spec.color.alpha = if layout.has_alpha() {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn riff_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() & 1 == 1 {
        out.push(0);
    }
    out
}

fn make_webp_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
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

#[test]
fn webp_roundtrip_rgb_rgba_gray_and_icc_differential() {
    let budget = ResourceBudget::default();

    for layout in [
        ChannelLayout::Rgb,
        ChannelLayout::Rgba,
        ChannelLayout::Gray,
        ChannelLayout::GrayAlpha,
    ] {
        let mut img = make_image(29, 21, layout);
        let icc: Arc<[u8]> = Arc::from(b"fake-webp-icc-profile-payload".to_vec());
        img.spec.color.icc_profile = Some(Arc::clone(&icc));

        let encoded = encode_webp(&img.spec, &img.data).unwrap();
        let report = check_container_preflight(&encoded, &budget).unwrap();
        assert_eq!(report.container, ContainerKind::Webp);
        assert_eq!(report.width, Some(29));
        assert_eq!(report.height, Some(21));

        let (fmt, decoded) = decode_auto(&encoded, &budget).unwrap();
        assert_eq!(fmt, CodecFormat::Webp);
        assert_eq!(decoded.spec.width, 29);
        assert_eq!(decoded.spec.height, 21);
        assert_eq!(decoded.spec.color.icc_profile.as_deref(), Some(&*icc));

        // Differential check against image crate's WebP decoder.
        let ref_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&encoded)).unwrap();
        let mut ref_buf = vec![0u8; ref_dec.total_bytes() as usize];
        ref_dec.read_image(&mut ref_buf).unwrap();
        assert_eq!(decoded.data, ref_buf);
    }

    // Encode via image crate and decode with libimg-codec.
    let rgba = make_image(19, 13, ChannelLayout::Rgba);
    let mut img_webp = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(Cursor::new(&mut img_webp))
        .write_image(&rgba.data, 19, 13, image::ExtendedColorType::Rgba8)
        .unwrap();
    let decoded = decode_webp(&img_webp, &budget).unwrap();
    assert_eq!(decoded.data, rgba.data);

    let via_dispatch = encode_format(&rgba, CodecFormat::Webp).unwrap();
    assert_eq!(decode_webp(&via_dispatch, &budget).unwrap().data, rgba.data);
}

#[test]
fn webp_animated_vp8x_anmf_and_adversarial_bombs() {
    // Extract raw VP8L chunk payload from two encoded frames to assemble a valid animated WebP.
    let f0 = make_image(16, 16, ChannelLayout::Rgba);
    let mut f1 = make_image(8, 8, ChannelLayout::Rgba);
    for px in f1.data.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[255, 10, 20, 255]);
    }
    let f0_webp = encode_webp(&f0.spec, &f0.data).unwrap();
    let f1_webp = encode_webp(&f1.spec, &f1.data).unwrap();
    assert_eq!(&f0_webp[12..16], b"VP8L");
    assert_eq!(&f1_webp[12..16], b"VP8L");
    let f0_vp8l = &f0_webp[20..];
    let f1_vp8l = &f1_webp[20..];

    // Build VP8X (10 bytes): flags = ICC(0)|ALPHA(4)|ANIM(1) = 0x12, canvas 16x16 (stored minus 1).
    let mut vp8x = vec![0x12u8, 0, 0, 0];
    vp8x.extend_from_slice(&15u32.to_le_bytes()[..3]);
    vp8x.extend_from_slice(&15u32.to_le_bytes()[..3]);
    // ANIM (6 bytes): bgra=[0,0,0,0], loop=0
    let anim = [0u8; 6];

    let build_anmf = |x: u32, y: u32, w: u32, h: u32, dur: u32, vp8l: &[u8]| -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&(x / 2).to_le_bytes()[..3]);
        p.extend_from_slice(&(y / 2).to_le_bytes()[..3]);
        p.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
        p.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
        p.extend_from_slice(&dur.to_le_bytes()[..3]);
        p.push(0x02); // bit 1 = 1 => do not alpha-blend (overwrite); bit 0 = 0 => dispose=none
        p.extend_from_slice(&riff_chunk(b"VP8L", vp8l));
        p
    };

    let anmf0 = build_anmf(0, 0, 16, 16, 50, f0_vp8l);
    let anmf1 = build_anmf(4, 4, 8, 8, 80, f1_vp8l);
    let anim_webp = make_webp_container(&[
        (b"VP8X", &vp8x),
        (b"ANIM", &anim),
        (b"ANMF", &anmf0),
        (b"ANMF", &anmf1),
    ]);

    let report = check_container_preflight(&anim_webp, &ResourceBudget::default()).unwrap();
    assert_eq!(report.container, ContainerKind::Webp);
    assert_eq!(report.frames, 2);

    let frames = decode_webp_frames(&anim_webp, &ResourceBudget::default()).unwrap();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].spec.width, 16);
    assert_eq!(frames[1].spec.width, 16);
    // Center pixel at (6, 6) in frame 1 comes from red sub-frame f1.
    let idx = (6 * 16 + 6) * 4;
    assert_eq!(&frames[1].data[idx..idx + 4], &[255, 10, 20, 255]);

    // Differential check against image::codecs::webp::WebPDecoder::into_frames.
    let ref_dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&anim_webp)).unwrap();
    let ref_frames = ref_dec.into_frames().collect_frames().unwrap();
    assert_eq!(ref_frames.len(), 2);
    for (i, (ours, theirs)) in frames.iter().zip(ref_frames.iter()).enumerate() {
        assert_eq!(
            ours.data,
            theirs.buffer().as_raw().as_slice(),
            "animated WebP frame {i} mismatch vs image crate"
        );
    }

    // 1-frame budget rejects animated WebP during preflight.
    let one_frame_budget = ResourceBudget {
        max_frames: 1,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_webp_frames(&anim_webp, &one_frame_budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));

    // Bomb VP8X claiming 16384x16384 canvas fails width/height/live budget before decoder runs.
    let mut bomb_vp8x = vec![0x10u8, 0, 0, 0];
    bomb_vp8x.extend_from_slice(&16383u32.to_le_bytes()[..3]);
    bomb_vp8x.extend_from_slice(&16383u32.to_le_bytes()[..3]);
    let bomb = make_webp_container(&[(b"VP8X", &bomb_vp8x)]);
    let tight = ResourceBudget {
        max_width: 4096,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_webp(&bomb, &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    // Truncated RIFF header fails cleanly.
    assert!(matches!(
        decode_webp(&anim_webp[..18], &ResourceBudget::default()),
        Err(ImgError::MalformedContainer { .. })
    ));

    // VP8 lossy keyframe header bomb (16000x12000) fails preflight width/pixel check before decoder runs.
    let mut vp8_lossy_bomb = vec![0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A];
    vp8_lossy_bomb.extend_from_slice(&16000u16.to_le_bytes());
    vp8_lossy_bomb.extend_from_slice(&12000u16.to_le_bytes());
    let lossy_bomb = make_webp_container(&[(b"VP8 ", &vp8_lossy_bomb)]);
    assert!(matches!(
        decode_webp(&lossy_bomb, &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    // P1.1 regressions:
    // (a) VP8X declaring 1x1 canvas wrapping inner VP8 declaring 16383x16383.
    let vp8x_1x1 = [0x00u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut vp8_16k = vec![0x00, 0x00, 0x00, 0x9D, 0x01, 0x2A];
    vp8_16k.extend_from_slice(&16383u16.to_le_bytes());
    vp8_16k.extend_from_slice(&16383u16.to_le_bytes());
    let smuggled_vp8x = make_webp_container(&[(b"VP8X", &vp8x_1x1), (b"VP8 ", &vp8_16k)]);
    assert!(matches!(
        decode_webp(&smuggled_vp8x, &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    // (b) VP8X + ANIM + ANMF (1x1) wrapping ALPH + VP8 (16383x16383).
    let mut vp8x_anim_1x1 = [0x12u8, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    vp8x_anim_1x1[0] = 0x12;
    let mut anmf_smuggled = Vec::new();
    anmf_smuggled.extend_from_slice(&[0u8; 16]); // x=0, y=0, fw=1, fh=1, dur=0, flags=0
    anmf_smuggled.extend_from_slice(&riff_chunk(b"ALPH", &[0u8; 4]));
    anmf_smuggled.extend_from_slice(&riff_chunk(b"VP8 ", &vp8_16k));
    let smuggled_anim = make_webp_container(&[
        (b"VP8X", &vp8x_anim_1x1),
        (b"ANIM", &[0u8; 6]),
        (b"ANMF", &anmf_smuggled),
    ]);
    assert!(matches!(
        decode_webp_frames(&smuggled_anim, &tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        })
    ));

    // (c) Prefix preflight catches oversized ICCP metadata chunk before reading full metadata payload.
    let mut iccp_bomb = make_webp_container(&[(b"VP8X", &[0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0])]);
    let declared_riff_size = 4u32 + 18 + 8 + 1024 * 1024;
    iccp_bomb[4..8].copy_from_slice(&declared_riff_size.to_le_bytes());
    iccp_bomb.extend_from_slice(b"ICCP");
    iccp_bomb.extend_from_slice(&(1024u32 * 1024).to_le_bytes());
    iccp_bomb.extend_from_slice(&[0u8; 16]); // truncated prefix
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 256,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        check_container_prefix_preflight(&iccp_bomb, false, &tight_meta),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
}
