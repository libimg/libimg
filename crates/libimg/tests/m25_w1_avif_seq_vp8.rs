//! M25 Wave 1 parity, deadlock-freedom, budget, and adversarial tests for:
//! - AV1/AVIF SIMD + multi-tile parallel encode
//! - Animated WebP (`ANIM`/`ANMF`), GIF, and AVIF (`avis`) sequences
//! - Multi-threaded RFC 6386 §9.5 VP8 token-partition (`1/2/4/8`) wavefront decode

#![cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "avif", feature = "webp", feature = "gif")
))]

use libimg::{DecodeCapabilities, DecodedImage, ImageSpec, ImgResult, PixelFormat};

fn patterned_image(w: u32, h: u32, fmt: PixelFormat, seed: u64) -> DecodedImage {
    let spec = ImageSpec::new(w, h, fmt).unwrap();
    let mut data = vec![0u8; spec.buffer_bytes().unwrap()];
    let bpp = fmt.bytes_per_pixel().unwrap();
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for y in 0..h as usize {
        for x in 0..w as usize {
            // Mix smooth gradients, sharp directional edges, and pseudo-random texture
            // so encoders hit DC/V/H/TM/directional/B_PRED, DCT & ADST, and skip/non-skip.
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let edge = if ((x / 4 + y / 4) & 1) == 0 {
                48u8
            } else {
                0u8
            };
            let grad = ((x * 7 + y * 13) & 0xFF) as u8;
            let noise = if x >= (w as usize) / 2 {
                (s as u8) & 0x3F
            } else {
                0
            };
            let base = (y * w as usize + x) * bpp;
            for c in 0..bpp {
                data[base + c] = grad
                    .wrapping_add(edge)
                    .wrapping_add(noise)
                    .wrapping_add((c * 59) as u8);
            }
            if fmt == PixelFormat::RGBA8 {
                data[base + 3] = match (x + y) % 5 {
                    0 => 0,
                    1 => 255,
                    _ => (64 + ((x * 19 + y * 31) % 180)) as u8,
                };
            }
        }
    }
    DecodedImage {
        spec,
        capabilities: DecodeCapabilities::default(),
        data,
        gain_map: None,
    }
}

/// Bounded-concurrency `std::thread::scope` band runner (works without `feature = "parallel"`).
fn run_scoped<T: Send>(
    threads: usize,
    bands: &mut [&mut [T]],
    task: &(dyn Fn(usize, &mut [T]) -> ImgResult<()> + Send + Sync),
) -> ImgResult<()> {
    use std::sync::Mutex;
    let queue: Vec<Mutex<Option<&mut [T]>>> = bands
        .iter_mut()
        .map(|b| Mutex::new(Some(&mut **b)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let n_threads = threads.max(1).min(queue.len().max(1));
    let mut first_err: Option<libimg::ImgError> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let q = &queue;
            let nx = &next;
            handles.push(scope.spawn(move || -> ImgResult<()> {
                loop {
                    let idx = nx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= q.len() {
                        return Ok(());
                    }
                    let slice = q[idx].lock().unwrap().take().unwrap();
                    task(idx, slice)?;
                }
            }));
        }
        for h in handles {
            if let Err(e) = h.join().unwrap()
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
    });
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Sequential executor that intentionally runs bands one-by-one even when the
/// caller advertises `max_workers = 8` (verifies deadlock freedom).
#[cfg(any(feature = "avif", feature = "webp"))]
fn run_seq_fake_mt<T: Send>(
    bands: &mut [&mut [T]],
    task: &(dyn Fn(usize, &mut [T]) -> ImgResult<()> + Send + Sync),
) -> ImgResult<()> {
    for (i, b) in bands.iter_mut().enumerate() {
        task(i, b)?;
    }
    Ok(())
}

#[cfg(feature = "avif")]
#[test]
fn avif_encode_simd_bit_exact_across_formats_speeds_and_dims() {
    use libimg::{
        AlphaMode, AvifBitDepth, AvifEncodeOptions, CodecFormat, ImgContext, ResourceBudget,
        decode_avif, encode_avif_with_budget, encode_avif_with_simd,
    };

    let budget = ResourceBudget::default();
    let cases = [
        (1, 1, PixelFormat::RGB8, 85.0, 8, AvifBitDepth::Eight),
        (17, 13, PixelFormat::RGB8, 85.0, 6, AvifBitDepth::Eight),
        (65, 35, PixelFormat::RGB8, 40.0, 2, AvifBitDepth::Eight),
        (96, 64, PixelFormat::RGB8, 98.0, 8, AvifBitDepth::Eight),
        (33, 29, PixelFormat::RGB8, 100.0, 8, AvifBitDepth::Eight),
        (67, 37, PixelFormat::RGBA8, 80.0, 8, AvifBitDepth::Eight),
        (64, 64, PixelFormat::GRAY8, 75.0, 10, AvifBitDepth::Eight),
        (48, 32, PixelFormat::RGBA16, 85.0, 8, AvifBitDepth::Ten),
    ];
    for (idx, (w, h, fmt, quality, speed, bit_depth)) in cases.into_iter().enumerate() {
        let mut img = patterned_image(w, h, fmt, 100 + idx as u64);
        if fmt == PixelFormat::RGBA8 {
            img.spec.color.alpha = AlphaMode::Straight;
        }
        let opts = AvifEncodeOptions {
            quality,
            alpha_quality: 90.0,
            speed,
            bit_depth,
        };
        let safe = encode_avif_with_budget(&img.spec, &img.data, opts, None, &budget).unwrap();
        let simd_off =
            encode_avif_with_simd(&img.spec, &img.data, opts, None, &budget, false).unwrap();
        let simd_on =
            encode_avif_with_simd(&img.spec, &img.data, opts, None, &budget, true).unwrap();
        assert_eq!(safe, simd_off, "case {idx} ({w}x{h} {fmt:?}) safe!=off");
        assert_eq!(safe, simd_on, "case {idx} ({w}x{h} {fmt:?}) safe!=simd");

        let dec = decode_avif(&simd_on, &budget).unwrap();
        assert_eq!((dec.width(), dec.height()), (w, h));
    }

    // Premultiplied RGBA8 (disables alpha-weighted YUV420) + ImgContext::encode_bytes.
    let mut prem = patterned_image(65, 33, PixelFormat::RGBA8, 777);
    prem.spec.color.alpha = AlphaMode::Premultiplied;
    let ctx_safe = ImgContext::new(budget.clone()).unwrap();
    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    assert_eq!(
        ctx_safe.encode_bytes(&prem, CodecFormat::Avif).unwrap(),
        ctx_simd.encode_bytes(&prem, CodecFormat::Avif).unwrap()
    );

    // U16 ImgContext::encode_bytes picks 10-bit identically.
    let u16_img = patterned_image(32, 32, PixelFormat::RGBA16, 888);
    assert_eq!(
        ctx_safe.encode_bytes(&u16_img, CodecFormat::Avif).unwrap(),
        ctx_simd.encode_bytes(&u16_img, CodecFormat::Avif).unwrap()
    );
}

#[cfg(feature = "avif")]
#[test]
fn avif_encode_multitile_parallel_parity_and_budget_fallback() {
    use libimg::{
        AvifBandSlot, AvifBandTask, AvifEncodeExec, AvifEncodeOptions, AvifTileGrid, ImgContext,
        ImgError, ResourceBudget, SequentialExecutor, decode_avif, encode_avif_with_bands,
        encode_avif_with_budget,
    };

    let budget = ResourceBudget::default();
    let img = patterned_image(257, 195, PixelFormat::RGB8, 42);
    let opts = AvifEncodeOptions {
        quality: 80.0,
        alpha_quality: 90.0,
        speed: 8,
        ..Default::default()
    };

    // Invalid tile_cols_log2 / tile_rows_log2 (> 6) fail closed.
    for bad in [AvifTileGrid::new(7, 0), AvifTileGrid::new(0, 7)] {
        let err = encode_avif_with_bands(
            &img.spec,
            &img.data,
            opts,
            None,
            &budget,
            AvifEncodeExec {
                simd_enabled: true,
                tiles: bad,
                parallel: None,
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, ImgError::MalformedContainer { .. }),
            "{err:?}"
        );
    }

    let exec4 =
        |bands: &mut [&mut [AvifBandSlot]], task: &AvifBandTask<'_>| run_scoped(4, bands, task);
    let exec_seq =
        |bands: &mut [&mut [AvifBandSlot]], task: &AvifBandTask<'_>| run_seq_fake_mt(bands, task);

    let base_single = encode_avif_with_budget(&img.spec, &img.data, opts, None, &budget).unwrap();
    let grids = [
        AvifTileGrid::SINGLE,
        AvifTileGrid::new(1, 0),
        AvifTileGrid::new(0, 1),
        AvifTileGrid::new(1, 1),
        AvifTileGrid::new(2, 1),
        AvifTileGrid::for_workers(img.width(), img.height(), 8),
    ];
    for grid in grids {
        let safe_seq = encode_avif_with_bands(
            &img.spec,
            &img.data,
            opts,
            None,
            &budget,
            AvifEncodeExec {
                simd_enabled: false,
                tiles: grid,
                parallel: None,
            },
        )
        .unwrap();
        let simd_seq = encode_avif_with_bands(
            &img.spec,
            &img.data,
            opts,
            None,
            &budget,
            AvifEncodeExec {
                simd_enabled: true,
                tiles: grid,
                parallel: Some((8, &exec_seq)),
            },
        )
        .unwrap();
        let simd_par = encode_avif_with_bands(
            &img.spec,
            &img.data,
            opts,
            None,
            &budget,
            AvifEncodeExec {
                simd_enabled: true,
                tiles: grid,
                parallel: Some((4, &exec4)),
            },
        )
        .unwrap();
        assert_eq!(safe_seq, simd_seq, "grid {grid:?} safe_seq != simd_seq");
        assert_eq!(safe_seq, simd_par, "grid {grid:?} safe_seq != simd_par");
        if grid == AvifTileGrid::SINGLE {
            assert_eq!(safe_seq, base_single);
        }
        let dec = decode_avif(&simd_par, &budget).unwrap();
        assert_eq!((dec.width(), dec.height()), (img.width(), img.height()));
    }

    // Lossless multi-tile (2x2) round-trips pixel-exact and matches RayonExecutor.
    let small = patterned_image(130, 130, PixelFormat::RGB8, 99);
    let ll_opts = AvifEncodeOptions {
        quality: 100.0,
        speed: 8,
        ..Default::default()
    };
    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    let ll_seq = ctx_simd
        .encode_avif_with(
            &small,
            ll_opts,
            AvifTileGrid::new(1, 1),
            &SequentialExecutor,
        )
        .unwrap();
    let ll_dec = decode_avif(&ll_seq, &budget).unwrap();
    assert_eq!(ll_dec.data, small.data);

    #[cfg(feature = "parallel")]
    {
        let ray = libimg::RayonExecutor::new(4).unwrap();
        let ll_ray = ctx_simd
            .encode_avif_with(&small, ll_opts, AvifTileGrid::new(1, 1), &ray)
            .unwrap();
        assert_eq!(ll_seq, ll_ray);
    }

    // Tight budget that forces sequential fallback still yields identical bytes;
    // impossibly small budget fails closed with BudgetExceeded.
    let mut tight = budget.clone();
    tight.max_live_bytes = 256 * 1024;
    let tight_seq = encode_avif_with_bands(
        &small.spec,
        &small.data,
        opts,
        None,
        &tight,
        AvifEncodeExec {
            simd_enabled: false,
            tiles: AvifTileGrid::new(1, 1),
            parallel: None,
        },
    );
    if let Ok(expected) = tight_seq {
        let tight_par = encode_avif_with_bands(
            &small.spec,
            &small.data,
            opts,
            None,
            &tight,
            AvifEncodeExec {
                simd_enabled: true,
                tiles: AvifTileGrid::new(1, 1),
                parallel: Some((4, &exec4)),
            },
        )
        .unwrap();
        assert_eq!(expected, tight_par);
    }
    let mut tiny = budget;
    tiny.max_live_bytes = 1024;
    assert!(matches!(
        encode_avif_with_bands(
            &small.spec,
            &small.data,
            opts,
            None,
            &tiny,
            AvifEncodeExec {
                simd_enabled: true,
                tiles: AvifTileGrid::new(1, 1),
                parallel: Some((4, &exec4)),
            },
        ),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[cfg(feature = "webp")]
#[test]
fn webp_animated_parity_delta_and_adversarial() {
    use libimg::{
        CodecFormat, FrameBlend, FrameDisposal, ImageFrame, ImageSequence, ImgContext, ImgError,
        LoopCount, ResourceBudget, SequenceBandSlot, SequenceBandTask, decode_frames,
        decode_frames_with_bands, decode_webp_frames, encode_frames_with_bands,
        encode_frames_with_budget, encode_frames_with_simd, encode_webp_frames_delta,
    };

    let budget = ResourceBudget::default();
    let exec4 = |bands: &mut [&mut [SequenceBandSlot]], task: &SequenceBandTask<'_>| {
        run_scoped(4, bands, task)
    };

    // RGBA8: all 4 (disposal, blend) combos, odd sub-frame dims, even offsets,
    // growing/shrinking sub-frame scratch, duplicate consecutive frame, and
    // full-canvas Source overwrite after Background disposal.
    let f0 = ImageFrame {
        image: patterned_image(64, 48, PixelFormat::RGBA8, 1),
        delay_ms: 40,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Source,
        x_offset: 0,
        y_offset: 0,
    };
    let f1 = ImageFrame {
        image: f0.image.clone(),
        delay_ms: 60,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Source,
        x_offset: 0,
        y_offset: 0,
    };
    let f2 = ImageFrame {
        image: patterned_image(19, 15, PixelFormat::RGBA8, 2),
        delay_ms: 50,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Over,
        x_offset: 6,
        y_offset: 4,
    };
    let f3 = ImageFrame {
        image: patterned_image(37, 29, PixelFormat::RGBA8, 3),
        delay_ms: 30,
        disposal: FrameDisposal::Background,
        blend: FrameBlend::Over,
        x_offset: 10,
        y_offset: 8,
    };
    let f4 = ImageFrame {
        image: patterned_image(13, 11, PixelFormat::RGBA8, 4),
        delay_ms: 20,
        disposal: FrameDisposal::Background,
        blend: FrameBlend::Source,
        x_offset: 2,
        y_offset: 2,
    };
    let f5 = ImageFrame {
        image: patterned_image(64, 48, PixelFormat::RGBA8, 5),
        delay_ms: 80,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Source,
        x_offset: 0,
        y_offset: 0,
    };
    let seq = ImageSequence::new(64, 48, vec![f0, f1, f2, f3, f4, f5])
        .unwrap()
        .with_loop_count(LoopCount::Finite(3));

    let enc_safe = encode_frames_with_budget(&seq, CodecFormat::Webp, &budget).unwrap();
    let enc_simd = encode_frames_with_simd(&seq, CodecFormat::Webp, &budget, true).unwrap();
    let enc_par =
        encode_frames_with_bands(&seq, CodecFormat::Webp, &budget, true, Some((4, &exec4)))
            .unwrap();
    assert_eq!(enc_safe, enc_simd);
    assert_eq!(enc_safe, enc_par);

    let ref_imgs = decode_webp_frames(&enc_safe, &budget).unwrap();
    let dec_safe = decode_frames(&enc_safe, &budget).unwrap();
    let dec_simd = decode_frames_with_bands(&enc_safe, &budget, true, None).unwrap();
    let dec_par = decode_frames_with_bands(&enc_safe, &budget, true, Some((4, &exec4))).unwrap();
    assert_eq!(dec_safe.loop_count, LoopCount::Finite(3));
    assert_eq!(ref_imgs.len(), 6);
    for (i, rimg) in ref_imgs.iter().enumerate() {
        assert_eq!(dec_safe.frames[i].image.data, rimg.data, "frame {i}");
        assert_eq!(dec_simd.frames[i].image.data, rimg.data, "frame {i}");
        assert_eq!(dec_par.frames[i].image.data, rimg.data, "frame {i}");
        assert_eq!(dec_par.frames[i].delay_ms, seq.frames[i].delay_ms);
    }

    // Opaque RGB8 sequence (exercises SIMD rgba_to_rgb_copy snapshot path).
    let rgb_frames: Vec<ImageFrame> = (0..4)
        .map(|i| ImageFrame {
            image: patterned_image(53, 31, PixelFormat::RGB8, 20 + i),
            delay_ms: 25,
            disposal: if i == 1 {
                FrameDisposal::Background
            } else {
                FrameDisposal::None
            },
            blend: FrameBlend::Source,
            x_offset: 0,
            y_offset: 0,
        })
        .collect();
    let rgb_seq = ImageSequence::new(53, 31, rgb_frames).unwrap();
    let rgb_enc = encode_frames_with_bands(
        &rgb_seq,
        CodecFormat::Webp,
        &budget,
        true,
        Some((4, &exec4)),
    )
    .unwrap();
    let rgb_ref = decode_webp_frames(&rgb_enc, &budget).unwrap();
    let rgb_simd = decode_frames_with_bands(&rgb_enc, &budget, true, None).unwrap();
    let rgb_par = decode_frames_with_bands(&rgb_enc, &budget, true, Some((4, &exec4))).unwrap();
    for (i, rimg) in rgb_ref.iter().enumerate() {
        assert_eq!(rgb_simd.frames[i].image.data, rimg.data);
        assert_eq!(rgb_par.frames[i].image.data, rimg.data);
    }

    // Delta-cropped WebP: odd dirty-pixel coords + identical frame -> strictly smaller & pixel-exact.
    let base = patterned_image(128, 96, PixelFormat::RGBA8, 300);
    let mut patched = base.clone();
    for y in 13..18 {
        for x in 17..23 {
            let off = (y * 128 + x) * 4;
            patched.data[off..off + 4].copy_from_slice(&[250, 10, 90, 200]);
        }
    }
    let mk = |image: DecodedImage| ImageFrame {
        image,
        delay_ms: 33,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Source,
        x_offset: 0,
        y_offset: 0,
    };
    let dseq = ImageSequence::new(
        128,
        96,
        vec![mk(base.clone()), mk(patched.clone()), mk(patched.clone())],
    )
    .unwrap();
    let full_bytes = encode_frames_with_budget(&dseq, CodecFormat::Webp, &budget).unwrap();
    let delta_safe = encode_webp_frames_delta(&dseq, &budget, false).unwrap();
    let delta_simd = encode_webp_frames_delta(&dseq, &budget, true).unwrap();
    assert_eq!(delta_safe, delta_simd);
    assert!(
        delta_simd.len() < full_bytes.len(),
        "{} vs {}",
        delta_simd.len(),
        full_bytes.len()
    );
    let delta_dec =
        decode_frames_with_bands(&delta_simd, &budget, true, Some((4, &exec4))).unwrap();
    for i in 0..3 {
        assert_eq!(delta_dec.frames[i].image.data, dseq.frames[i].image.data);
    }

    #[cfg(feature = "parallel")]
    {
        let ctx = ImgContext::new(budget.clone())
            .unwrap()
            .with_simd_enabled(true);
        let ray = libimg::RayonExecutor::new(4).unwrap();
        assert_eq!(
            ctx.encode_frames_with(&seq, CodecFormat::Webp, &ray)
                .unwrap(),
            enc_safe
        );
        let d = ctx.decode_frames_with(&enc_safe, &ray).unwrap();
        for (i, rimg) in ref_imgs.iter().enumerate() {
            assert_eq!(d.frames[i].image.data, rimg.data);
        }
    }
    let _ = ImgContext::new(budget.clone());

    // Adversarial: odd offset, Previous disposal, delay overflow, bad loop count, max_frames, truncated.
    let mut bad_odd = seq.clone();
    bad_odd.frames[2].x_offset = 3;
    assert!(encode_frames_with_budget(&bad_odd, CodecFormat::Webp, &budget).is_err());
    let mut bad_disp = seq.clone();
    bad_disp.frames[0].disposal = FrameDisposal::Previous;
    assert!(encode_frames_with_budget(&bad_disp, CodecFormat::Webp, &budget).is_err());
    let mut bad_delay = seq.clone();
    bad_delay.frames[0].delay_ms = 0x0100_0000;
    assert!(encode_frames_with_budget(&bad_delay, CodecFormat::Webp, &budget).is_err());
    assert!(
        encode_frames_with_budget(
            &seq.clone().with_loop_count(LoopCount::Finite(0)),
            CodecFormat::Webp,
            &budget
        )
        .is_err()
    );
    let mut few_frames = budget.clone();
    few_frames.max_frames = 3;
    assert!(matches!(
        decode_frames_with_bands(&enc_safe, &few_frames, true, Some((4, &exec4))),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let trunc = &enc_safe[..enc_safe.len() - 12];
    assert!(decode_frames_with_bands(trunc, &budget, true, Some((4, &exec4))).is_err());

    // Mutate first ANMF width-1 (at offset 44 + 8 + 6 = 58) to overflow canvas.
    let mut overflow_anmf = enc_safe.clone();
    assert_eq!(&overflow_anmf[44..48], b"ANMF");
    overflow_anmf[58..61].copy_from_slice(&[0xFF, 0x00, 0x00]);
    assert!(decode_frames_with_bands(&overflow_anmf, &budget, true, Some((4, &exec4))).is_err());
}

#[cfg(feature = "gif")]
#[test]
fn gif_animated_parity_and_adversarial() {
    use libimg::{
        CodecFormat, FrameBlend, FrameDisposal, ImageFrame, ImageSequence, ImgError, LoopCount,
        ResourceBudget, SequenceBandSlot, SequenceBandTask, decode_frames,
        decode_frames_with_bands, decode_gif_frames, encode_frames_with_bands,
        encode_frames_with_budget, encode_frames_with_simd,
    };

    let budget = ResourceBudget::default();
    let exec4 = |bands: &mut [&mut [SequenceBandSlot]], task: &SequenceBandTask<'_>| {
        run_scoped(4, bands, task)
    };

    let f0 = ImageFrame {
        image: patterned_image(48, 36, PixelFormat::RGB8, 11),
        delay_ms: 50,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Over,
        x_offset: 0,
        y_offset: 0,
    };
    let f1 = f0.clone(); // identical consecutive frame (dedup path)
    let f2 = ImageFrame {
        image: patterned_image(25, 19, PixelFormat::RGBA8, 12),
        delay_ms: 40,
        disposal: FrameDisposal::Previous,
        blend: FrameBlend::Over,
        x_offset: 7,
        y_offset: 5,
    };
    let f3 = ImageFrame {
        image: patterned_image(20, 14, PixelFormat::GRAY8, 13),
        delay_ms: 30,
        disposal: FrameDisposal::Background,
        blend: FrameBlend::Over,
        x_offset: 3,
        y_offset: 9,
    };
    let f4 = ImageFrame {
        image: patterned_image(
            16,
            12,
            PixelFormat {
                layout: libimg::ChannelLayout::GrayAlpha,
                sample_type: libimg::SampleType::U8,
                bit_depth: libimg::BitDepth::B8,
                is_planar: false,
            },
            14,
        ),
        delay_ms: 20,
        disposal: FrameDisposal::None,
        blend: FrameBlend::Over,
        x_offset: 11,
        y_offset: 2,
    };
    let seq = ImageSequence::new(48, 36, vec![f0, f1, f2, f3, f4])
        .unwrap()
        .with_loop_count(LoopCount::Infinite);

    let enc_safe = encode_frames_with_budget(&seq, CodecFormat::Gif, &budget).unwrap();
    let enc_simd = encode_frames_with_simd(&seq, CodecFormat::Gif, &budget, true).unwrap();
    let enc_par =
        encode_frames_with_bands(&seq, CodecFormat::Gif, &budget, true, Some((4, &exec4))).unwrap();
    assert_eq!(enc_safe, enc_simd);
    assert_eq!(enc_safe, enc_par);

    let ref_frames = decode_gif_frames(&enc_safe, &budget).unwrap();
    let dec_safe = decode_frames(&enc_safe, &budget).unwrap();
    let dec_simd = decode_frames_with_bands(&enc_safe, &budget, true, None).unwrap();
    assert_eq!(dec_simd.loop_count, LoopCount::Infinite);
    assert_eq!(ref_frames.len(), 5);
    for (i, rf) in ref_frames.iter().enumerate() {
        assert_eq!(dec_safe.frames[i].image.data, rf.image.data);
        assert_eq!(dec_simd.frames[i].image.data, rf.image.data);
    }

    // Adversarial: loop > 65536, max_frames, tiny live budget, truncated, zero-frame GIF.
    assert!(
        encode_frames_with_budget(
            &seq.clone().with_loop_count(LoopCount::Finite(65_537)),
            CodecFormat::Gif,
            &budget
        )
        .is_err()
    );
    let mut few = budget.clone();
    few.max_frames = 2;
    assert!(matches!(
        decode_frames_with_bands(&enc_safe, &few, true, None),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let mut tiny = budget.clone();
    tiny.max_live_bytes = 512;
    assert!(decode_frames_with_bands(&enc_safe, &tiny, true, None).is_err());
    assert!(
        decode_frames_with_bands(&enc_safe[..enc_safe.len() / 2], &budget, true, None).is_err()
    );
    let empty_gif = b"GIF89a\x04\x00\x04\x00\x00\x00\x00;";
    assert!(decode_frames_with_bands(empty_gif, &budget, true, None).is_err());
}

#[cfg(feature = "avif")]
#[test]
fn avis_animated_parallel_parity_and_adversarial() {
    use libimg::{
        CodecFormat, ImageFrame, ImageSequence, ImgError, LoopCount, ResourceBudget,
        SequenceBandSlot, SequenceBandTask, decode_avif_frames, decode_frames_with_bands,
        encode_frames_with_bands, encode_frames_with_budget, encode_frames_with_simd,
    };

    let budget = ResourceBudget::default();
    let exec4 = |bands: &mut [&mut [SequenceBandSlot]], task: &SequenceBandTask<'_>| {
        run_scoped(4, bands, task)
    };

    for fmt in [PixelFormat::RGB8, PixelFormat::RGBA8] {
        let a = patterned_image(64, 48, fmt, 501);
        let b = patterned_image(64, 48, fmt, 502);
        let c = patterned_image(64, 48, fmt, 503);
        let seq = ImageSequence::from_frames(vec![
            ImageFrame::new(a.clone()).with_delay_ms(40),
            ImageFrame::new(a).with_delay_ms(60), // duplicate keyframe
            ImageFrame::new(b).with_delay_ms(50),
            ImageFrame::new(c).with_delay_ms(70),
        ])
        .unwrap()
        .with_loop_count(LoopCount::Finite(2));

        let enc_safe = encode_frames_with_budget(&seq, CodecFormat::Avif, &budget).unwrap();
        let enc_simd = encode_frames_with_simd(&seq, CodecFormat::Avif, &budget, true).unwrap();
        let enc_par =
            encode_frames_with_bands(&seq, CodecFormat::Avif, &budget, true, Some((4, &exec4)))
                .unwrap();
        assert_eq!(enc_safe, enc_simd, "{fmt:?} safe!=simd");
        assert_eq!(enc_safe, enc_par, "{fmt:?} safe!=par");

        let ref_seq = decode_avif_frames(&enc_safe, &budget).unwrap();
        let dec_simd = decode_frames_with_bands(&enc_safe, &budget, true, None).unwrap();
        let dec_par =
            decode_frames_with_bands(&enc_safe, &budget, true, Some((4, &exec4))).unwrap();
        assert_eq!(dec_par.loop_count, LoopCount::Finite(2));
        for i in 0..4 {
            assert_eq!(dec_simd.frames[i].image.data, ref_seq.frames[i].image.data);
            assert_eq!(dec_par.frames[i].image.data, ref_seq.frames[i].image.data);
            assert_eq!(dec_par.frames[i].delay_ms, ref_seq.frames[i].delay_ms);
        }

        let mut few = budget.clone();
        few.max_frames = 2;
        assert!(matches!(
            decode_frames_with_bands(&enc_safe, &few, true, Some((4, &exec4))),
            Err(ImgError::BudgetExceeded { .. })
        ));
        assert!(
            decode_frames_with_bands(
                &enc_safe[..enc_safe.len() - 16],
                &budget,
                true,
                Some((4, &exec4))
            )
            .is_err()
        );

        // Counting executor: all-intra `avis` dispatches in parallel, whereas a
        // sample failing the self-contained keyframe scanner stays sequential.
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let counting = |bands: &mut [&mut [SequenceBandSlot]], task: &SequenceBandTask<'_>| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            run_scoped(4, bands, task)
        };
        let _ = decode_frames_with_bands(&enc_safe, &budget, true, Some((4, &counting))).unwrap();
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "{fmt:?} all-intra avis should invoke parallel executor once"
        );
        let mdat_pos = enc_safe
            .windows(4)
            .position(|w| w == b"mdat")
            .expect("encoded avis must contain mdat box");
        {
            let sample0 = mdat_pos + 4;
            // Replace the first OBU header with (a) leading OBU_TILE_GROUP (0x22)
            // and (b) extension-flag-set OBU header; also (c) drop inline
            // OBU_SEQUENCE_HEADER by turning it into OBU_PADDING (0x7a).
            for patch in [0x22u8, enc_safe[sample0] | 0x04] {
                let mut mutated = enc_safe.clone();
                mutated[sample0] = patch;
                calls.store(0, std::sync::atomic::Ordering::Relaxed);
                let _ = decode_frames_with_bands(&mutated, &budget, true, Some((4, &counting)));
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::Relaxed),
                    0,
                    "{fmt:?} non-self-contained avis (patch=0x{patch:02x}) must stay sequential"
                );
            }
            // Locate the first OBU_SEQUENCE_HEADER (0x0a) inside sample 0 and turn it
            // into OBU_PADDING (0x7a) so the sequence still decodes sequentially via av1C.
            let mut p = sample0;
            while p + 1 < enc_safe.len() && enc_safe[p] == 0x12 && enc_safe[p + 1] == 0x00 {
                p += 2;
            }
            assert_eq!(
                enc_safe.get(p),
                Some(&0x0a),
                "{fmt:?} expected inline OBU_SEQUENCE_HEADER at sample 0"
            );
            {
                let mut no_seq = enc_safe.clone();
                no_seq[p] = 0x7a;
                calls.store(0, std::sync::atomic::Ordering::Relaxed);
                let _ = decode_frames_with_bands(&no_seq, &budget, true, Some((4, &counting)));
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::Relaxed),
                    0,
                    "{fmt:?} avis missing inline OBU_SEQUENCE_HEADER must stay sequential"
                );
            }
        }
    }
}

#[cfg(feature = "webp")]
#[test]
fn vp8_multipartition_decode_parity_deadlock_freedom_and_adversarial() {
    use libimg::{
        ImgContext, ResourceBudget, SequentialExecutor, WebpBandTask, WebpLossyOptions,
        WebpTokenPartitions, decode_webp, decode_webp_with_bands, encode_webp_lossy_with_budget,
        encode_webp_lossy_with_partitions,
    };

    let budget = ResourceBudget::default();
    let exec_seq = |bands: &mut [&mut [u8]], task: &WebpBandTask<'_>| run_seq_fake_mt(bands, task);
    let exec2 = |bands: &mut [&mut [u8]], task: &WebpBandTask<'_>| run_scoped(2, bands, task);
    let exec8 = |bands: &mut [&mut [u8]], task: &WebpBandTask<'_>| run_scoped(8, bands, task);

    let cases = [
        (32, 32, PixelFormat::RGB8, 75), // small frame fallback (mb_cols < 8)
        (193, 131, PixelFormat::RGB8, 30), // odd dims, strong normal loopfilter
        (257, 145, PixelFormat::RGB8, 75), // odd dims, >= 9 MB rows, B_PRED + LF
        (192, 160, PixelFormat::RGB8, 100), // lf_level == 0
        (195, 133, PixelFormat::RGBA8, 70), // ALPH + VP8 Rgba8PreserveAlpha
    ];

    for (idx, (w, h, fmt, quality)) in cases.into_iter().enumerate() {
        let img = patterned_image(w, h, fmt, 900 + idx as u64);
        let opts = WebpLossyOptions { quality };
        let base_wire = encode_webp_lossy_with_budget(&img.spec, &img.data, opts, &budget).unwrap();
        let base_dec = decode_webp(&base_wire, &budget).unwrap();

        for parts in [
            WebpTokenPartitions::One,
            WebpTokenPartitions::Two,
            WebpTokenPartitions::Four,
            WebpTokenPartitions::Eight,
        ] {
            let wire_safe = encode_webp_lossy_with_partitions(
                &img.spec, &img.data, opts, parts, &budget, false,
            )
            .unwrap();
            let wire_simd =
                encode_webp_lossy_with_partitions(&img.spec, &img.data, opts, parts, &budget, true)
                    .unwrap();
            assert_eq!(wire_safe, wire_simd, "case {idx} {parts:?} enc safe!=simd");
            if parts == WebpTokenPartitions::One {
                assert_eq!(wire_safe, base_wire);
            }

            let d_st_safe = decode_webp(&wire_safe, &budget).unwrap();
            let d_st_simd = decode_webp_with_bands(&wire_safe, &budget, true, None).unwrap();
            // Sequential executor advertising 8 workers + 2T undersubscribed pool on 8 parts.
            let d_fake8 =
                decode_webp_with_bands(&wire_safe, &budget, false, Some((8, &exec_seq))).unwrap();
            let d_2t =
                decode_webp_with_bands(&wire_safe, &budget, true, Some((8, &exec2))).unwrap();
            let d_8t =
                decode_webp_with_bands(&wire_safe, &budget, true, Some((8, &exec8))).unwrap();

            assert_eq!(d_st_safe.data, base_dec.data, "case {idx} {parts:?} vs p1");
            assert_eq!(d_st_simd.data, base_dec.data, "case {idx} {parts:?} simd");
            assert_eq!(d_fake8.data, base_dec.data, "case {idx} {parts:?} fake8");
            assert_eq!(d_2t.data, base_dec.data, "case {idx} {parts:?} 2t");
            assert_eq!(d_8t.data, base_dec.data, "case {idx} {parts:?} 8t");
        }
    }

    // Tight budget: fits RGB output + 2-row streaming scratch, NOT full-frame wavefront strips.
    let img = patterned_image(256, 256, PixelFormat::RGB8, 1234);
    let wire8 = encode_webp_lossy_with_partitions(
        &img.spec,
        &img.data,
        WebpLossyOptions { quality: 75 },
        WebpTokenPartitions::Eight,
        &budget,
        true,
    )
    .unwrap();
    let expected = decode_webp(&wire8, &budget).unwrap();
    let mut tight = budget.clone();
    tight.max_live_bytes = 256 * 256 * 3 + 32 * 1024;
    let d_tight = decode_webp_with_bands(&wire8, &tight, true, Some((8, &exec8))).unwrap();
    assert_eq!(d_tight.data, expected.data);

    // ImgContext facade + RayonExecutor.
    let ctx = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);
    let ctx_wire = ctx
        .encode_webp_lossy_with_partitions(
            &img,
            WebpLossyOptions { quality: 75 },
            WebpTokenPartitions::Eight,
        )
        .unwrap();
    assert_eq!(ctx_wire, wire8);
    assert_eq!(
        ctx.decode_webp_with(&wire8, &SequentialExecutor)
            .unwrap()
            .data,
        expected.data
    );
    #[cfg(feature = "parallel")]
    {
        let ray = libimg::RayonExecutor::new(4).unwrap();
        assert_eq!(
            ctx.decode_webp_with(&wire8, &ray).unwrap().data,
            expected.data
        );
    }

    // Adversarial: truncated container, overflowing 24-bit partition-size entry,
    // and valid-RIFF-length truncated final token partition (must fail without hanging).
    assert!(
        decode_webp_with_bands(&wire8[..wire8.len() - 64], &budget, true, Some((8, &exec8)))
            .is_err()
    );
    assert_eq!(&wire8[12..16], b"VP8 ");
    let tag = u32::from_le_bytes([wire8[20], wire8[21], wire8[22], 0]);
    let part0_len = (tag >> 5) as usize;
    let table_off = 20 + 10 + part0_len;
    let mut bad_tbl = wire8.clone();
    bad_tbl[table_off..table_off + 3].copy_from_slice(&[0xFF, 0xFF, 0xFF]);
    assert!(decode_webp_with_bands(&bad_tbl, &budget, true, Some((8, &exec8))).is_err());

    // Shrink partition 0's declared token size to 0 (forces EOF inside wavefront worker).
    let mut zero_p1 = wire8.clone();
    zero_p1[table_off..table_off + 3].copy_from_slice(&[0, 0, 0]);
    assert!(decode_webp_with_bands(&zero_p1, &budget, true, Some((8, &exec8))).is_err());
    assert!(decode_webp(&zero_p1, &budget).is_err());

    // No-op (and phase-2-skipping) executors must fail closed even when lf_level == 0 (q=100).
    let img_q100 = patterned_image(192, 160, PixelFormat::RGB8, 901);
    let wire_q100 = encode_webp_lossy_with_partitions(
        &img_q100.spec,
        &img_q100.data,
        WebpLossyOptions { quality: 100 },
        WebpTokenPartitions::Four,
        &budget,
        false,
    )
    .unwrap();
    let noop_exec = |_bands: &mut [&mut [u8]], _task: &WebpBandTask<'_>| Ok(());
    assert!(decode_webp_with_bands(&wire_q100, &budget, true, Some((4, &noop_exec))).is_err());
    let phase = std::sync::atomic::AtomicUsize::new(0);
    let skip_emit = |bands: &mut [&mut [u8]], task: &WebpBandTask<'_>| {
        if phase.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            run_seq_fake_mt(bands, task)
        } else {
            Ok(())
        }
    };
    assert!(decode_webp_with_bands(&wire_q100, &budget, true, Some((4, &skip_emit))).is_err());
}
