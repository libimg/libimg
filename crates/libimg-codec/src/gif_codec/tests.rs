use super::*;
use crate::sequence::{FrameDisposal, ImageFrame, LoopCount};

#[test]
fn gif_sequence_reference_roundtrip_matches_fast_path_and_rejects_invalid() {
    let budget = ResourceBudget::default();
    let f0 = vec![
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let f1 = vec![0, 0, 0, 0, 10, 20, 30, 255, 40, 50, 60, 255, 0, 0, 0, 0];
    let f2 = vec![
        200, 100, 50, 255, 200, 100, 50, 255, 0, 0, 0, 0, 12, 34, 56, 255,
    ];
    let spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();

    // Encode via encode_gif_frames with all disposal modes, then decode via reference decode_gif_sequence.
    let raw = encode_gif_frames(
        2,
        2,
        &[
            GifFrameInput {
                rgba8: &f0,
                delay_cs: 5,
                disposal: GifDisposal::Keep,
            },
            GifFrameInput {
                rgba8: &f1,
                delay_cs: 10,
                disposal: GifDisposal::Background,
            },
            GifFrameInput {
                rgba8: &f2,
                delay_cs: 0,
                disposal: GifDisposal::Previous,
            },
            GifFrameInput {
                rgba8: &f0,
                delay_cs: 2,
                disposal: GifDisposal::Any,
            },
        ],
        true,
    )
    .unwrap();

    let seq = decode_gif_sequence(&raw, &budget).unwrap();
    assert_eq!((seq.width, seq.height), (2, 2));
    assert_eq!(seq.frames.len(), 4);
    assert_eq!(seq.loop_count, LoopCount::Infinite);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let fast = decode_gif_sequence_with_simd(&raw, &budget, false).unwrap();
        assert_eq!(seq.frames.len(), fast.frames.len());
        for (a, b) in seq.frames.iter().zip(fast.frames.iter()) {
            assert_eq!(a.image.data, b.image.data);
            assert_eq!(a.disposal, b.disposal);
            assert_eq!(a.delay_ms, b.delay_ms);
        }
    }

    // Re-encode via reference encode_gif_sequence for Infinite, Finite, and Once loop counts.
    for lc in [
        LoopCount::Infinite,
        LoopCount::Finite(3),
        LoopCount::Finite(1),
    ] {
        let mut s = seq.clone();
        s.loop_count = lc;
        s.frames[0].disposal = FrameDisposal::None;
        s.frames[1].disposal = FrameDisposal::Background;
        s.frames[2].disposal = FrameDisposal::Previous;
        let enc = encode_gif_sequence(&s, &budget).unwrap();
        let back = decode_gif_sequence(&enc, &budget).unwrap();
        assert_eq!(back.frames.len(), 4);
    }

    // Also test RGB8 & Gray8 frame conversion and invalid dimensions/empty/frame-count budget.
    let rgb_spec = ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap();
    let mut rgb_seq = seq.clone();
    rgb_seq.frames = vec![ImageFrame {
        image: DecodedImage {
            spec: rgb_spec,
            data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            capabilities: seq.frames[0].image.capabilities,
            gain_map: None,
        },
        ..seq.frames[0].clone()
    }];
    assert!(encode_gif_sequence(&rgb_seq, &budget).is_ok());

    let mut bad_w = seq.clone();
    bad_w.width = 70_000;
    assert!(encode_gif_sequence(&bad_w, &budget).is_err());
    let mut bad_h = seq.clone();
    bad_h.height = 70_000;
    assert!(encode_gif_sequence(&bad_h, &budget).is_err());
    let mut bad_empty = seq.clone();
    bad_empty.frames.clear();
    if let Ok(empty_gif) = encode_gif_sequence(&bad_empty, &budget) {
        assert!(decode_gif_sequence(&empty_gif, &budget).is_err());
        assert!(decode_gif_frames(&empty_gif, &budget).is_err());
    }
    let mut bad_fmt = seq.clone();
    bad_fmt.frames[0].image.spec = ImageSpec::new(2, 2, PixelFormat::RGBA16).unwrap();
    bad_fmt.frames[0].image.data = vec![0; 32];
    assert!(encode_gif_sequence(&bad_fmt, &budget).is_err());
    assert!(
        encode_gif(
            &ImageSpec::new(2, 2, PixelFormat::RGBA16).unwrap(),
            &[0; 32]
        )
        .is_err()
    );
    assert!(encode_gif(&spec, &f0[..4]).is_err());

    let tight_frames = ResourceBudget {
        max_frames: 2,
        ..budget.clone()
    };
    assert!(decode_gif_sequence(&raw, &tight_frames).is_err());
    assert!(decode_gif_frames(&raw, &tight_frames).is_err());
}
