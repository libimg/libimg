//! M23 Wave 1 encode parity, edge-case, budget, and black-box oracle tests for
//! JPEG (safe == SIMD == MT), WebP lossy VP8 (safe == SIMD + lossless `ALPH`),
//! and PNG (safe == SIMD == `encode_png`, 8/16-bit + palette + fast DEFLATE).

#![cfg(not(target_arch = "wasm32"))]

#[cfg(any(feature = "jpeg_encode", feature = "webp", feature = "png"))]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(any(feature = "jpeg_encode", feature = "webp", feature = "png"))]
fn make_pattern_u8(w: u32, h: u32, ch: usize, kind: u8, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; w as usize * h as usize * ch];
    let mut rng = seed;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let base = (y * w as usize + x) * ch;
            for c in 0..ch {
                out[base + c] = match kind {
                    // Smooth gradient + sharp edges + diagonal step (exercises all intra/filter modes)
                    0 => {
                        let gx = (x * 7 + c * 31) & 0xFF;
                        let gy = (y * 5 + c * 17) & 0xFF;
                        let edge = if (x / 12 + y / 12) & 1 == 0 { 0 } else { 40 };
                        let diag = if x > y { 18 } else { 0 };
                        ((gx / 2 + gy / 2 + edge + diag) & 0xFF) as u8
                    }
                    // High-entropy pseudo-random (exercises PCAT1..6, 0xFF stuffing, carry, miss-skip)
                    1 => (splitmix64(&mut rng) >> 24) as u8,
                    // Extreme 0/255 checkerboard (max AC energy & DC/AC clamp)
                    2 => {
                        if ((x + y + c) & 1) == 0 {
                            0
                        } else {
                            255
                        }
                    }
                    // Constant flat (exercises skip_coeff, EOB, RLE)
                    _ => 128u8.wrapping_add((c * 37) as u8),
                };
            }
        }
    }
    out
}

#[cfg(any(feature = "webp", feature = "png"))]
const fn pf(
    layout: libimg_core::ChannelLayout,
    sample_type: libimg_core::SampleType,
    bit_depth: libimg_core::BitDepth,
) -> libimg_core::PixelFormat {
    libimg_core::PixelFormat {
        layout,
        sample_type,
        bit_depth,
        is_planar: false,
    }
}

#[cfg(any(feature = "jpeg_encode", feature = "webp"))]
fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = i32::from(x) - i32::from(y);
        sse += (d * d) as u64;
    }
    if sse == 0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 / (sse as f64 / a.len() as f64)).log10()
}

#[cfg(feature = "jpeg_encode")]
mod jpeg_parity {
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use libimg_codec::{
        JpegBandSlot, JpegBandTask, JpegEncodeOptions, JpegSubsampling, decode_jpeg,
        encode_jpeg_with_bands, encode_jpeg_with_budget, encode_jpeg_with_simd,
    };
    use libimg_core::{ImageSpec, ImgError, PixelFormat, ResourceBudget};

    use super::{make_pattern_u8, psnr_u8};

    fn run_scoped_reverse(
        bands: &mut [&mut [JpegBandSlot]],
        task: &JpegBandTask<'_>,
    ) -> Result<(), ImgError> {
        let mut results = Vec::with_capacity(bands.len());
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(bands.len());
            for (idx, band) in bands.iter_mut().enumerate().rev() {
                handles.push(s.spawn(move || task(idx, band)));
            }
            for h in handles {
                results.push(h.join().expect("band worker panicked"));
            }
        });
        for r in results {
            r?;
        }
        Ok(())
    }

    #[test]
    fn jpeg_safe_simd_mt_bit_exact_and_oracle_matrix() {
        let budget = ResourceBudget::default();
        let dims = [(1, 1), (7, 13), (17, 19), (257, 131)];
        let fmts = [
            (PixelFormat::GRAY8, 1usize),
            (PixelFormat::RGB8, 3),
            (PixelFormat::RGBA8, 4),
        ];
        for (w, h) in dims {
            for (fmt, ch) in fmts {
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                for kind in [0u8, 1, 2, 3] {
                    let data = make_pattern_u8(w, h, ch, kind, 0x1000 + u64::from(w * 31 + h));
                    for sub in [JpegSubsampling::S420, JpegSubsampling::S444] {
                        for q in [1u8, 50, 85, 100] {
                            if (w, h) == (257, 131) && kind > 1 && q != 85 {
                                continue;
                            }
                            let opts = JpegEncodeOptions {
                                quality: q,
                                subsampling: sub,
                            };
                            let safe =
                                encode_jpeg_with_budget(&spec, &data, opts, None, &budget).unwrap();
                            let simd_off =
                                encode_jpeg_with_simd(&spec, &data, opts, None, &budget, false)
                                    .unwrap();
                            let simd_on =
                                encode_jpeg_with_simd(&spec, &data, opts, None, &budget, true)
                                    .unwrap();
                            assert_eq!(safe, simd_off, "safe!=off {w}x{h} {fmt:?} {sub:?} q{q}");
                            assert_eq!(safe, simd_on, "safe!=simd {w}x{h} {fmt:?} {sub:?} q{q}");

                            if (w, h) == (257, 131) {
                                for workers in [1usize, 2, 4, 8] {
                                    let exec =
                                        |b: &mut [&mut [JpegBandSlot]], t: &JpegBandTask<'_>| {
                                            run_scoped_reverse(b, t)
                                        };
                                    let mt = encode_jpeg_with_bands(
                                        &spec,
                                        &data,
                                        opts,
                                        None,
                                        &budget,
                                        true,
                                        Some((workers, &exec)),
                                    )
                                    .unwrap();
                                    assert_eq!(
                                        safe, mt,
                                        "safe!=mt({workers}) {w}x{h} {fmt:?} {sub:?} q{q} k{kind}"
                                    );
                                }
                            }

                            // Verify both libimg and independent zune-jpeg decode cleanly.
                            if q == 85 || (w, h) != (257, 131) {
                                let dec = decode_jpeg(&simd_on, &budget).unwrap();
                                assert_eq!(dec.dimensions(), (w, h));
                                let zopts = if fmt == PixelFormat::GRAY8 {
                                    zune_core::options::DecoderOptions::default()
                                        .jpeg_set_out_colorspace(
                                            zune_core::colorspace::ColorSpace::Luma,
                                        )
                                } else {
                                    zune_core::options::DecoderOptions::default()
                                };
                                let mut zdec = zune_jpeg::JpegDecoder::new_with_options(
                                    Cursor::new(&simd_on),
                                    zopts,
                                );
                                let zpx = zdec.decode().expect("zune-jpeg decode");
                                assert_eq!(zpx.len(), dec.data.len());
                                if kind == 0 && q == 85 && fmt == PixelFormat::RGB8 && w >= 17 {
                                    assert!(psnr_u8(&dec.data, &zpx) > 40.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn jpeg_bands_dispatch_error_propagation_and_tight_budget_fallback() {
        let (w, h) = (257, 131);
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let data = make_pattern_u8(w, h, 3, 1, 0xBEEF);
        let opts = JpegEncodeOptions::default();
        let budget = ResourceBudget::default();
        let ref_out = encode_jpeg_with_budget(&spec, &data, opts, None, &budget).unwrap();

        // Confirm executor is genuinely invoked with > 1 band on 257x131 (17x9 = 153 MCUs >= 64).
        let seen_bands = AtomicUsize::new(0);
        let count_exec = |bands: &mut [&mut [JpegBandSlot]], task: &JpegBandTask<'_>| {
            seen_bands.store(bands.len(), Ordering::Relaxed);
            for (i, b) in bands.iter_mut().enumerate() {
                task(i, b)?;
            }
            Ok(())
        };
        let got = encode_jpeg_with_bands(
            &spec,
            &data,
            opts,
            None,
            &budget,
            true,
            Some((4, &count_exec)),
        )
        .unwrap();
        assert_eq!(got, ref_out);
        assert!(seen_bands.load(Ordering::Relaxed) >= 2);

        // Executor errors must propagate directly.
        let fail_exec = |_bands: &mut [&mut [JpegBandSlot]], _task: &JpegBandTask<'_>| {
            Err(ImgError::unsupported("injected band failure", None))
        };
        let err = encode_jpeg_with_bands(
            &spec,
            &data,
            opts,
            None,
            &budget,
            true,
            Some((4, &fail_exec)),
        )
        .unwrap_err();
        assert!(matches!(err, ImgError::UnsupportedFeature { .. }));

        // Tight budget on high-entropy q=100 4:4:4 noise: fits input + sequential output, while
        // `scratch_cap = max_live_bytes / 2` is strictly smaller than the compressed stream,
        // forcing parallel band overflow and bit-exact sequential fallback.
        let q100 = JpegEncodeOptions {
            quality: 100,
            subsampling: JpegSubsampling::S444,
        };
        let ref_q100 = encode_jpeg_with_budget(&spec, &data, q100, None, &budget).unwrap();
        let tight_cap = (ref_q100.len().max(data.len()) as u64) + 64;
        assert!((ref_q100.len() as u64) > tight_cap / 2);
        let tight = ResourceBudget {
            max_live_bytes: tight_cap,
            max_total_bytes: tight_cap,
            ..ResourceBudget::default()
        };
        let tight_out = encode_jpeg_with_bands(
            &spec,
            &data,
            q100,
            None,
            &tight,
            true,
            Some((8, &count_exec)),
        )
        .unwrap();
        assert_eq!(tight_out, ref_q100);

        // Budget smaller than output must fail closed.
        let too_small = ResourceBudget {
            max_live_bytes: 128,
            max_total_bytes: 128,
            ..ResourceBudget::default()
        };
        assert!(encode_jpeg_with_simd(&spec, &data, opts, None, &too_small, true).is_err());
    }

    #[test]
    fn jpeg_progressive_fixture_decode_and_baseline_reencode_parity() {
        // libimg's JPEG encoder emits baseline SOF0 (not SOF2); verify a genuine progressive
        // (SOF2) input decodes and re-encodes to baseline SOF0 with bit-exact safe == SIMD == MT
        // parity and zero DRI restart-marker overhead.
        let (w, h) = (128u16, 64u16);
        let data = make_pattern_u8(u32::from(w), u32::from(h), 3, 0, 0x50F2);
        let budget = ResourceBudget::default();
        let prog_jpg = libimg_test::containers::encode_jpeg_synthetic(
            w,
            h,
            libimg_test::containers::JpegSubsampling::S420,
            libimg_test::containers::JpegMode::ProgressiveSof2,
            2,
            &data,
        );
        let in_rep = libimg_codec::check_container_preflight(&prog_jpg, &budget).unwrap();
        assert!(in_rep.progressive_scans > 1);
        let dec = decode_jpeg(&prog_jpg, &budget).unwrap();
        let opts = JpegEncodeOptions {
            quality: 85,
            subsampling: JpegSubsampling::S444,
        };
        let safe = encode_jpeg_with_budget(&dec.spec, &dec.data, opts, None, &budget).unwrap();
        let simd = encode_jpeg_with_simd(&dec.spec, &dec.data, opts, None, &budget, true).unwrap();
        let exec = |b: &mut [&mut [JpegBandSlot]], t: &JpegBandTask<'_>| run_scoped_reverse(b, t);
        let mt = encode_jpeg_with_bands(
            &dec.spec,
            &dec.data,
            opts,
            None,
            &budget,
            true,
            Some((4, &exec)),
        )
        .unwrap();
        assert_eq!(safe, simd);
        assert_eq!(safe, mt);
        let out_rep = libimg_codec::check_container_preflight(&mt, &budget).unwrap();
        assert_eq!(out_rep.progressive_scans, 1);
        assert!(mt.windows(2).any(|m| m == [0xFF, 0xC0]));
    }
}

#[cfg(feature = "webp")]
mod webp_lossy_parity {
    use std::io::Cursor;
    use std::sync::Arc;

    use libimg_codec::{
        WebpLossyOptions, decode_webp, encode_webp_lossy, encode_webp_lossy_with_budget,
        encode_webp_lossy_with_simd,
    };
    use libimg_core::{ImageSpec, ImgError, Orientation, PixelFormat, ResourceBudget};

    use super::{make_pattern_u8, psnr_u8};

    #[test]
    fn webp_lossy_safe_simd_bit_exact_and_oracle_matrix() {
        let budget = ResourceBudget {
            max_decompressed_ratio: 4096,
            ..ResourceBudget::default()
        };
        let dims = [(1, 1), (7, 13), (17, 19), (257, 131)];
        let ga8 = super::pf(
            libimg_core::ChannelLayout::GrayAlpha,
            libimg_core::SampleType::U8,
            libimg_core::BitDepth::B8,
        );
        let fmts = [
            (PixelFormat::GRAY8, 1usize, false),
            (ga8, 2, true),
            (PixelFormat::RGB8, 3, false),
            (PixelFormat::RGBA8, 4, true),
        ];
        for (w, h) in dims {
            for (fmt, ch, has_alpha) in fmts {
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                for kind in [0u8, 1, 2, 3] {
                    let data = make_pattern_u8(w, h, ch, kind, 0x2000 + u64::from(w * 17 + h));
                    let qs: &[u8] = if (w, h) == (257, 131) && kind > 1 {
                        &[75]
                    } else {
                        &[1, 50, 75, 85, 100]
                    };
                    for &q in qs {
                        let opts = WebpLossyOptions { quality: q };
                        let safe = encode_webp_lossy_with_budget(&spec, &data, opts, &budget)
                            .expect("vp8 safe encode");
                        let simd = encode_webp_lossy_with_simd(&spec, &data, opts, &budget, true)
                            .expect("vp8 simd encode");
                        assert_eq!(safe, simd, "vp8 safe!=simd {w}x{h} {fmt:?} k{kind} q{q}");

                        assert_eq!(&simd[0..4], b"RIFF");
                        assert_eq!(&simd[8..12], b"WEBP");
                        if has_alpha {
                            assert_eq!(&simd[12..16], b"VP8X");
                        } else {
                            assert_eq!(&simd[12..16], b"VP8 ");
                        }

                        let dec = decode_webp(&simd, &budget).expect("libimg decode_webp");
                        assert_eq!(dec.dimensions(), (w, h));
                        let expected_ch = if has_alpha { 4 } else { 3 };
                        assert_eq!(dec.data.len(), w as usize * h as usize * expected_ch);

                        // Independent image-webp black-box oracle decode.
                        let mut odec = image_webp::WebPDecoder::new(Cursor::new(&simd))
                            .expect("image-webp header");
                        assert_eq!(odec.dimensions(), (w, h));
                        assert_eq!(odec.has_alpha(), has_alpha);
                        let mut opx = vec![0u8; odec.output_buffer_size().unwrap()];
                        odec.read_image(&mut opx).expect("image-webp decode");
                        assert_eq!(opx.len(), dec.data.len());

                        // Lossless ALPH check against both decoders.
                        if has_alpha {
                            let a_idx = ch - 1;
                            for i in 0..(w as usize * h as usize) {
                                let want = data[i * ch + a_idx];
                                assert_eq!(dec.data[i * 4 + 3], want, "libimg alpha mismatch");
                                assert_eq!(opx[i * 4 + 3], want, "oracle alpha mismatch");
                            }
                        }

                        // Decoder agreement (VP8 chroma upsampling / YUV rounding may differ by
                        // a couple LSBs between independent decoders).
                        if kind == 0 && w >= 17 && q >= 75 {
                            assert!(
                                psnr_u8(&dec.data, &opx) > 35.0,
                                "decoder drift {w}x{h} {fmt:?} q{q}: {}",
                                psnr_u8(&dec.data, &opx)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn webp_lossy_quality_monotonicity_metadata_and_validation() {
        let (w, h) = (128, 96);
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let data = make_pattern_u8(w, h, 3, 0, 0xCAFE);
        let budget = ResourceBudget::default();

        // Smooth non-wrapping gradient (no 1-px chroma wraparound) for high-PSNR 4:2:0 check.
        let mut smooth = vec![0u8; w as usize * h as usize * 3];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let o = (y * w as usize + x) * 3;
                smooth[o] = (x * 2).min(255) as u8;
                smooth[o + 1] = (y * 2 + 20).min(255) as u8;
                smooth[o + 2] = (240 - x).max(16) as u8;
            }
        }
        let mut prev_psnr = 0.0f64;
        for q in [1u8, 50, 85, 100] {
            let enc = encode_webp_lossy(&spec, &smooth, WebpLossyOptions { quality: q }).unwrap();
            let dec = decode_webp(&enc, &budget).unwrap();
            let p = psnr_u8(&smooth, &dec.data);
            assert!(p > prev_psnr, "q={q} psnr {p} <= prev {prev_psnr}");
            prev_psnr = p;
        }
        assert!(prev_psnr > 40.0, "q=100 smooth psnr={prev_psnr}");

        // VP8X with ICCP + ALPH + EXIF/Orientation roundtrip.
        let mut mspec = ImageSpec::new(17, 19, PixelFormat::RGBA8).unwrap();
        let mut icc = vec![0u8; 128];
        icc[0..4].copy_from_slice(&128u32.to_be_bytes());
        icc[36..40].copy_from_slice(b"acsp");
        mspec.color.icc_profile = Some(Arc::from(icc.as_slice()));
        mspec.orientation = Some(Orientation::Rotate90);
        let mdata = make_pattern_u8(17, 19, 4, 0, 0x7777);
        let menc =
            encode_webp_lossy_with_simd(&mspec, &mdata, WebpLossyOptions::default(), &budget, true)
                .unwrap();
        assert_eq!(&menc[12..16], b"VP8X");
        let mdec = decode_webp(&menc, &budget).unwrap();
        assert_eq!(mdec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(mdec.spec.orientation, Some(Orientation::Rotate90));
        for (a, b) in mdata
            .as_chunks::<4>()
            .0
            .iter()
            .zip(mdec.data.as_chunks::<4>().0)
        {
            assert_eq!(a[3], b[3]);
        }

        // Validation & error paths.
        for bad_q in [0u8, 101, 255] {
            let err =
                encode_webp_lossy(&spec, &data, WebpLossyOptions { quality: bad_q }).unwrap_err();
            assert!(matches!(err, ImgError::MalformedContainer { .. }));
        }
        let big_w = ImageSpec::new(16_384, 1, PixelFormat::GRAY8).unwrap();
        assert!(matches!(
            encode_webp_lossy(&big_w, &[], WebpLossyOptions::default()),
            Err(ImgError::MalformedContainer { .. })
        ));
        let big_h = ImageSpec::new(1, 16_384, PixelFormat::GRAY8).unwrap();
        assert!(matches!(
            encode_webp_lossy(&big_h, &[], WebpLossyOptions::default()),
            Err(ImgError::MalformedContainer { .. })
        ));
        let u16_spec = ImageSpec::new(4, 4, PixelFormat::RGBA16).unwrap();
        assert!(matches!(
            encode_webp_lossy(&u16_spec, &[0u8; 4 * 4 * 8], WebpLossyOptions::default()),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            encode_webp_lossy(&spec, &data[..data.len() - 1], WebpLossyOptions::default()),
            Err(ImgError::MalformedContainer { .. })
        ));
        let tiny_budget = ResourceBudget {
            max_live_bytes: 64,
            max_total_bytes: 64,
            ..ResourceBudget::default()
        };
        assert!(
            encode_webp_lossy_with_budget(&spec, &data, WebpLossyOptions::default(), &tiny_budget)
                .is_err()
        );
    }
}

#[cfg(feature = "png")]
mod png_parity {
    use std::io::Cursor;
    use std::sync::Arc;

    use libimg_codec::{decode_png, encode_png, encode_png_with_simd};
    use libimg_core::{Cicp, ImageSpec, Orientation, PixelFormat, ResourceBudget};

    use super::make_pattern_u8;

    #[test]
    fn png_safe_simd_bit_exact_all_depths_palette_and_oracle() {
        let budget = ResourceBudget {
            max_decompressed_ratio: 4096,
            ..ResourceBudget::default()
        };
        let dims = [(1, 1), (7, 13), (17, 19), (257, 131)];
        let ga8 = super::pf(
            libimg_core::ChannelLayout::GrayAlpha,
            libimg_core::SampleType::U8,
            libimg_core::BitDepth::B8,
        );
        let ga16 = super::pf(
            libimg_core::ChannelLayout::GrayAlpha,
            libimg_core::SampleType::U16,
            libimg_core::BitDepth::B16,
        );
        let rgb16 = super::pf(
            libimg_core::ChannelLayout::Rgb,
            libimg_core::SampleType::U16,
            libimg_core::BitDepth::B16,
        );
        let fmts = [
            (PixelFormat::GRAY8, 1usize),
            (ga8, 2),
            (PixelFormat::RGB8, 3),
            (PixelFormat::RGBA8, 4),
            (PixelFormat::GRAY16, 2),
            (ga16, 4),
            (rgb16, 6),
            (PixelFormat::RGBA16, 8),
        ];
        for (w, h) in dims {
            for (fmt, bpp) in fmts {
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                for kind in [0u8, 1, 2, 3] {
                    if (w, h) == (257, 131) && kind == 2 {
                        continue;
                    }
                    let data = make_pattern_u8(w, h, bpp, kind, 0x3000 + u64::from(w * 29 + h));
                    let std_out = encode_png(&spec, &data).unwrap();
                    let safe_out = encode_png_with_simd(&spec, &data, false).unwrap();
                    let simd_out = encode_png_with_simd(&spec, &data, true).unwrap();
                    assert_eq!(std_out, safe_out, "std!=safe {w}x{h} {fmt:?} k{kind}");
                    assert_eq!(safe_out, simd_out, "safe!=simd {w}x{h} {fmt:?} k{kind}");

                    let dec = decode_png(&simd_out, &budget).unwrap();
                    assert_eq!(dec.data, data, "roundtrip {w}x{h} {fmt:?} k{kind}");

                    // Independent `png` crate oracle decode.
                    let decoder = png::Decoder::new(Cursor::new(&simd_out));
                    let mut reader = decoder.read_info().expect("png oracle header");
                    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
                    let info = reader.next_frame(&mut buf).expect("png oracle frame");
                    let got = &mut buf[..info.buffer_size()];
                    if info.bit_depth == png::BitDepth::Sixteen && cfg!(target_endian = "little") {
                        for pair in got.as_chunks_mut::<2>().0 {
                            pair.swap(0, 1);
                        }
                    }
                    assert_eq!(got, data.as_slice(), "oracle {w}x{h} {fmt:?} k{kind}");
                }
            }
        }

        // Palette (PLTE + tRNS) PNG decoded -> re-encoded bit-exact parity.
        let mut pal_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut pal_png, 17, 19);
            enc.set_color(png::ColorType::Indexed);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_palette(vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 12, 34, 56]);
            enc.set_trns(vec![255, 128, 0, 200]);
            let mut writer = enc.write_header().unwrap();
            let idx: Vec<u8> = (0..(17 * 19))
                .map(|i| ((i * 3 + i / 7) % 4) as u8)
                .collect();
            writer.write_image_data(&idx).unwrap();
        }
        let pal_dec = decode_png(&pal_png, &budget).unwrap();
        let p_std = encode_png(&pal_dec.spec, &pal_dec.data).unwrap();
        let p_simd = encode_png_with_simd(&pal_dec.spec, &pal_dec.data, true).unwrap();
        assert_eq!(p_std, p_simd);
        assert_eq!(decode_png(&p_simd, &budget).unwrap().data, pal_dec.data);

        // Metadata (iCCP + cICP + eXIf/Orientation) + match-split lengths 258/259/260/261.
        let mut mspec = ImageSpec::new(260, 16, PixelFormat::RGBA8).unwrap();
        let mut icc = vec![0u8; 128];
        icc[0..4].copy_from_slice(&128u32.to_be_bytes());
        icc[36..40].copy_from_slice(b"acsp");
        mspec.color.icc_profile = Some(Arc::from(icc.as_slice()));
        mspec.color.cicp = Some(Cicp {
            color_primaries: 1,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        });
        mspec.orientation = Some(Orientation::Rotate180);
        let mut mdata = vec![0u8; 260 * 16 * 4];
        for (row, run) in [258usize, 259, 260, 261].into_iter().enumerate() {
            mdata[row * 260 * 4 + run] = 0x7F;
        }
        let m_std = encode_png(&mspec, &mdata).unwrap();
        let m_simd = encode_png_with_simd(&mspec, &mdata, true).unwrap();
        assert_eq!(m_std, m_simd);
        let m_dec = decode_png(&m_simd, &budget).unwrap();
        assert_eq!(m_dec.data, mdata);
        assert_eq!(
            m_dec.spec.color.icc_profile.as_deref(),
            Some(icc.as_slice())
        );
        assert_eq!(m_dec.spec.orientation, Some(Orientation::Rotate180));
    }

    #[test]
    fn png_fast_equal_rows_bands_odd_dims_and_stride7_adversarial() {
        use super::pf;
        use libimg_core::{BitDepth, ChannelLayout, SampleType};
        let budget = ResourceBudget {
            max_decompressed_ratio: 16_384,
            ..ResourceBudget::default()
        };
        let formats = [
            PixelFormat::GRAY8,
            pf(ChannelLayout::GrayAlpha, SampleType::U8, BitDepth::B8),
            PixelFormat::RGB8,
            PixelFormat::RGBA8,
            PixelFormat::GRAY16,
            pf(ChannelLayout::GrayAlpha, SampleType::U16, BitDepth::B16),
            pf(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16),
            PixelFormat::RGBA16,
        ];
        for fmt in formats {
            let bpp = fmt.bytes_per_pixel().unwrap();
            for (w, h) in [(1u32, 1u32), (13, 7), (65, 33), (257, 49)] {
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                let rb = spec.row_bytes().unwrap();
                for mode in 0..4u8 {
                    let mut data = vec![0u8; rb * h as usize];
                    let mut rng = 0x9000 + u64::from(w * 31 + h * 7 + u32::from(mode));
                    match mode {
                        // All-zero rows (exercises `row == prev` -> `None` filter 0 tie-break).
                        0 => {}
                        // Equal non-zero rows (exercises `row == prev` -> `Up` filter 2 +
                        // `write_zeros` + U16 pre-swap skip).
                        1 => {
                            for y in 0..h as usize {
                                for x in 0..rb {
                                    data[y * rb + x] = ((x * 13 + 0x37) & 0xFF) as u8;
                                }
                            }
                        }
                        // Alternating flat bands and transition rows (exercises `push_data_rle`).
                        2 => {
                            for y in 0..h as usize {
                                let band = (y / 8) as u8;
                                for x in 0..w as usize {
                                    let v: u8 = if ((x / 8) as u8 + band) & 1 == 0 {
                                        0x00
                                    } else {
                                        0xAB
                                    };
                                    for c in 0..bpp {
                                        data[y * rb + x * bpp + c] = v.wrapping_add(c as u8);
                                    }
                                }
                            }
                        }
                        // High-entropy noise with stride-7 zero bias (exercises sampled hist).
                        _ => {
                            for (i, b) in data.iter_mut().enumerate() {
                                *b = if i % 7 == 0 {
                                    0
                                } else {
                                    (super::splitmix64(&mut rng) >> 24) as u8
                                };
                            }
                        }
                    }
                    let std_out = encode_png(&spec, &data).unwrap();
                    let safe_out = encode_png_with_simd(&spec, &data, false).unwrap();
                    let simd_out = encode_png_with_simd(&spec, &data, true).unwrap();
                    assert_eq!(std_out, safe_out, "std!=safe {w}x{h} {fmt:?} m{mode}");
                    assert_eq!(safe_out, simd_out, "safe!=simd {w}x{h} {fmt:?} m{mode}");

                    let dec = decode_png(&simd_out, &budget).unwrap();
                    assert_eq!(dec.data, data, "roundtrip {w}x{h} {fmt:?} m{mode}");

                    let decoder = png::Decoder::new(Cursor::new(&simd_out));
                    let mut reader = decoder.read_info().expect("png oracle header");
                    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
                    let info = reader.next_frame(&mut buf).expect("png oracle frame");
                    let got = &mut buf[..info.buffer_size()];
                    if info.bit_depth == png::BitDepth::Sixteen && cfg!(target_endian = "little") {
                        for pair in got.as_chunks_mut::<2>().0 {
                            pair.swap(0, 1);
                        }
                    }
                    assert_eq!(got, data.as_slice(), "oracle {w}x{h} {fmt:?} m{mode}");
                }
            }
        }
    }
}

#[cfg(feature = "jpeg_encode")]
mod jpeg_progressive_parity {
    use std::io::Cursor;
    use std::sync::Arc;

    use libimg_codec::{
        GainMap, GainMapImageFormat, GainMapKind, JPEG_ICC_MAX_CHUNK_BYTES, JpegEncodeOptions,
        JpegMetadata, JpegProgressiveOptions, JpegSubsampling, check_container_preflight,
        decode_jpeg, embed_jpeg_metadata, encode_jpeg_progressive,
        encode_jpeg_progressive_with_budget, encode_jpeg_progressive_with_simd,
        encode_jpeg_with_budget,
    };
    use libimg_core::{
        BitDepth, BudgetKind, ChannelLayout, ImageSpec, ImgError, Orientation, PixelFormat,
        ResourceBudget, SampleType,
    };

    use super::make_pattern_u8;

    struct MarkerStats {
        sof0: usize,
        sof2: usize,
        sos: usize,
        dri: usize,
        rst: usize,
        rst_seen_mask: u8,
        eoi: usize,
    }

    fn scan_markers(bytes: &[u8]) -> MarkerStats {
        assert!(bytes.starts_with(&[0xFF, 0xD8]), "missing SOI");
        let mut st = MarkerStats {
            sof0: 0,
            sof2: 0,
            sos: 0,
            dri: 0,
            rst: 0,
            rst_seen_mask: 0,
            eoi: 0,
        };
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            assert_eq!(bytes[i], 0xFF, "expected marker at {i}");
            let m = bytes[i + 1];
            i += 2;
            match m {
                0xD9 => {
                    st.eoi += 1;
                    assert_eq!(i, bytes.len(), "trailing bytes after EOI");
                    break;
                }
                0xD0..=0xD7 | 0x01 => {}
                0xDA => {
                    st.sos += 1;
                    let len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
                    i += len;
                    // Scan entropy-coded segment until next non-stuffed, non-RST marker.
                    while i + 1 < bytes.len() {
                        if bytes[i] == 0xFF {
                            let next = bytes[i + 1];
                            if next == 0x00 {
                                i += 2;
                            } else if (0xD0..=0xD7).contains(&next) {
                                st.rst += 1;
                                st.rst_seen_mask |= 1 << (next - 0xD0);
                                i += 2;
                            } else {
                                break;
                            }
                        } else {
                            i += 1;
                        }
                    }
                }
                other => {
                    if other == 0xC0 {
                        st.sof0 += 1;
                    } else if other == 0xC2 {
                        st.sof2 += 1;
                    } else if other == 0xDD {
                        st.dri += 1;
                    }
                    let len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
                    i += len;
                }
            }
        }
        st
    }

    fn zune_decode(bytes: &[u8], gray: bool) -> Vec<u8> {
        let zopts = if gray {
            zune_core::options::DecoderOptions::default()
                .jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::Luma)
        } else {
            zune_core::options::DecoderOptions::default()
        };
        let mut zdec = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(bytes), zopts);
        zdec.decode().expect("zune-jpeg decode")
    }

    #[test]
    fn sof2_matrix_safe_simd_and_sof0_oracle_parity() {
        let budget = ResourceBudget {
            max_decompressed_ratio: 16_384,
            ..ResourceBudget::default()
        };
        let dims = [(1u32, 1u32), (7, 13), (17, 19), (257, 131)];
        let fmts = [
            (PixelFormat::GRAY8, 1usize),
            (PixelFormat::RGB8, 3),
            (PixelFormat::RGBA8, 4),
        ];
        for (w, h) in dims {
            for (fmt, ch) in fmts {
                let is_gray = fmt == PixelFormat::GRAY8;
                let subs: &[JpegSubsampling] = if is_gray {
                    &[JpegSubsampling::S420]
                } else {
                    &[JpegSubsampling::S444, JpegSubsampling::S420]
                };
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                for &sub in subs {
                    for q in [10u8, 85, 95, 100] {
                        for kind in [0u8, 1, 2, 3] {
                            if (w, h) == (257, 131)
                                && (fmt == PixelFormat::RGBA8 || (q == 95 && kind == 2))
                            {
                                continue;
                            }
                            let data = make_pattern_u8(
                                w,
                                h,
                                ch,
                                kind,
                                0x50F2 + u64::from(w * 131 + h * 17 + u32::from(q)),
                            );
                            let base_opts = JpegEncodeOptions {
                                quality: q,
                                subsampling: sub,
                            };
                            let popts = base_opts.progressive();
                            assert_eq!(popts, JpegProgressiveOptions::from(base_opts));

                            let std_out = encode_jpeg_progressive(&spec, &data, popts).unwrap();
                            let safe_out = encode_jpeg_progressive_with_simd(
                                &spec, &data, popts, None, &budget, false,
                            )
                            .unwrap();
                            let simd_out = encode_jpeg_progressive_with_simd(
                                &spec, &data, popts, None, &budget, true,
                            )
                            .unwrap();
                            assert_eq!(std_out, safe_out);
                            assert_eq!(
                                safe_out, simd_out,
                                "safe!=simd {w}x{h} {fmt:?} {sub:?} q{q} k{kind}"
                            );

                            let st = scan_markers(&simd_out);
                            assert_eq!(st.sof0, 0);
                            assert_eq!(st.sof2, 1);
                            assert_eq!(st.sos, if is_gray { 6 } else { 10 });
                            assert_eq!(st.dri, 0);
                            assert_eq!(st.rst, 0);
                            assert_eq!(st.eoi, 1);

                            // Progressive SOF2 carries the exact same quantized DCT coefficients
                            // as baseline SOF0, so every decoder matches its own SOF0 decode.
                            let sof0 =
                                encode_jpeg_with_budget(&spec, &data, base_opts, None, &budget)
                                    .unwrap();
                            let li_p = decode_jpeg(&simd_out, &budget).unwrap();
                            let li_b = decode_jpeg(&sof0, &budget).unwrap();
                            assert_eq!(li_p.dimensions(), (w, h));
                            assert_eq!(
                                li_p.data, li_b.data,
                                "libimg SOF2!=SOF0 {w}x{h} {fmt:?} {sub:?} q{q} k{kind}"
                            );

                            let z_p = zune_decode(&simd_out, is_gray);
                            let z_b = zune_decode(&sof0, is_gray);
                            assert_eq!(
                                z_p, z_b,
                                "zune SOF2!=SOF0 {w}x{h} {fmt:?} {sub:?} q{q} k{kind}"
                            );

                            if fmt == PixelFormat::RGBA8 && q == 85 && kind == 0 {
                                let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
                                let rgb: Vec<u8> = data
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .flat_map(|p| [p[0], p[1], p[2]])
                                    .collect();
                                let rgb_out =
                                    encode_jpeg_progressive(&rgb_spec, &rgb, popts).unwrap();
                                assert_eq!(simd_out, rgb_out, "RGBA must drop alpha identically");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sof2_restart_intervals_and_wraparound() {
        let budget = ResourceBudget::default();
        for (w, h) in [(17u32, 19u32), (65, 49)] {
            for (fmt, ch, sub) in [
                (PixelFormat::GRAY8, 1usize, JpegSubsampling::S420),
                (PixelFormat::RGB8, 3, JpegSubsampling::S444),
                (PixelFormat::RGB8, 3, JpegSubsampling::S420),
            ] {
                let is_gray = fmt == PixelFormat::GRAY8;
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                let data = make_pattern_u8(w, h, ch, 0, 0x7777 + u64::from(w));
                for q in [85u8, 95] {
                    let ref_bytes = encode_jpeg_progressive(
                        &spec,
                        &data,
                        JpegProgressiveOptions {
                            quality: q,
                            subsampling: sub,
                            restart_interval: 0,
                        },
                    )
                    .unwrap();
                    let ref_li = decode_jpeg(&ref_bytes, &budget).unwrap().data;
                    let ref_z = zune_decode(&ref_bytes, is_gray);

                    for ri in [1u16, 2, 3, 7, 16, 65535] {
                        let opts = JpegProgressiveOptions {
                            quality: q,
                            subsampling: sub,
                            restart_interval: ri,
                        };
                        let safe = encode_jpeg_progressive_with_simd(
                            &spec, &data, opts, None, &budget, false,
                        )
                        .unwrap();
                        let simd = encode_jpeg_progressive_with_simd(
                            &spec, &data, opts, None, &budget, true,
                        )
                        .unwrap();
                        assert_eq!(safe, simd);
                        let st = scan_markers(&simd);
                        assert_eq!(st.sof2, 1);
                        assert_eq!(st.dri, 1);
                        if ri == 1 && (w, h) == (65, 49) {
                            assert_eq!(st.rst_seen_mask, 0xFF, "expected RST0..=RST7 wrap");
                        }
                        if ri == 65535 {
                            assert_eq!(st.rst, 0);
                        }
                        assert_eq!(
                            decode_jpeg(&simd, &budget).unwrap().data,
                            ref_li,
                            "libimg rst mismatch {w}x{h} {fmt:?} {sub:?} q{q} ri={ri}"
                        );
                        assert_eq!(
                            zune_decode(&simd, is_gray),
                            ref_z,
                            "zune rst mismatch {w}x{h} {fmt:?} {sub:?} q{q} ri={ri}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sof2_long_eobrun_over_32767_and_refine_buffer_flush() {
        let budget = ResourceBudget {
            max_decompressed_ratio: 100_000,
            ..ResourceBudget::default()
        };
        // 192 x 176 = 33,792 blocks > MAX_EOBRUN (32,767), forcing EOB14 split in every AC scan.
        let (w, h) = (1536u32, 1408u32);
        let spec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
        let flat = vec![42u8; (w * h) as usize];
        for q in [10u8, 100] {
            let base = JpegEncodeOptions {
                quality: q,
                subsampling: JpegSubsampling::S420,
            };
            let sof2 = encode_jpeg_progressive_with_simd(
                &spec,
                &flat,
                base.progressive(),
                None,
                &budget,
                true,
            )
            .unwrap();
            let sof0 = encode_jpeg_with_budget(&spec, &flat, base, None, &budget).unwrap();
            assert!(sof2.len() < sof0.len(), "flat SOF2 should beat SOF0");
            assert_eq!(
                decode_jpeg(&sof2, &budget).unwrap().data,
                decode_jpeg(&sof0, &budget).unwrap().data
            );
            assert_eq!(zune_decode(&sof2, true), zune_decode(&sof0, true));
        }

        // 512 x 512 = 4,096 blocks of strong 0/255 4x4 step (16 nonzero AC coeffs/block):
        // q=100 has min |c| = 33 (forcing ~32 `REFINE_CAP_BITS = 2048` flushes inside EOBRUN
        // in both al=1 and al=0); q=95 has min |c| = 3 (3 >> 1 == 1 enters `new_mask` in
        // al=1, and still forces ~32 `REFINE_CAP_BITS` flushes in al=0).
        let (rw, rh) = (512u32, 512u32);
        let rspec = ImageSpec::new(rw, rh, PixelFormat::GRAY8).unwrap();
        let mut step = vec![0u8; (rw * rh) as usize];
        for y in 0..rh as usize {
            for x in 0..rw as usize {
                step[y * rw as usize + x] = if ((x & 7) < 4) ^ ((y & 7) < 4) {
                    255
                } else {
                    0
                };
            }
        }
        for q in [95u8, 100] {
            let base = JpegEncodeOptions {
                quality: q,
                subsampling: JpegSubsampling::S420,
            };
            let sof2 = encode_jpeg_progressive_with_simd(
                &rspec,
                &step,
                base.progressive(),
                None,
                &budget,
                true,
            )
            .unwrap();
            let sof0 = encode_jpeg_with_budget(&rspec, &step, base, None, &budget).unwrap();
            assert_eq!(
                decode_jpeg(&sof2, &budget).unwrap().data,
                decode_jpeg(&sof0, &budget).unwrap().data
            );
            assert_eq!(zune_decode(&sof2, true), zune_decode(&sof0, true));
        }
    }

    #[test]
    fn sof2_budgets_validation_and_metadata() {
        let gspec = ImageSpec::new(32, 32, PixelFormat::GRAY8).unwrap();
        let gdata = make_pattern_u8(32, 32, 1, 0, 1);
        let cspec = ImageSpec::new(32, 32, PixelFormat::RGB8).unwrap();
        let cdata = make_pattern_u8(32, 32, 3, 0, 2);
        let opts = JpegProgressiveOptions::default();

        // max_scans boundary: 6 for gray, 10 for color.
        let b5 = ResourceBudget {
            max_scans: 5,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            encode_jpeg_progressive_with_budget(&gspec, &gdata, opts, None, &b5),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Scans,
                ..
            })
        ));
        let b6 = ResourceBudget {
            max_scans: 6,
            ..ResourceBudget::default()
        };
        assert!(encode_jpeg_progressive_with_budget(&gspec, &gdata, opts, None, &b6).is_ok());

        let b9 = ResourceBudget {
            max_scans: 9,
            ..ResourceBudget::default()
        };
        assert!(matches!(
            encode_jpeg_progressive_with_budget(&cspec, &cdata, opts, None, &b9),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Scans,
                ..
            })
        ));
        let b10 = ResourceBudget {
            max_scans: 10,
            ..ResourceBudget::default()
        };
        let full = encode_jpeg_progressive_with_budget(&cspec, &cdata, opts, None, &b10).unwrap();
        let report = check_container_preflight(&full, &b10).unwrap();
        assert_eq!(report.progressive_scans, 10);

        // Joint coefficient-plane + output live-byte cap (32x32 4:2:0: 16 Y + 4 Cb + 4 Cr = 24 blocks).
        let coeff_bytes = 24u64 * 136;
        let exact_joint = coeff_bytes + full.len() as u64;
        for too_small in [coeff_bytes, coeff_bytes + 200, exact_joint - 1] {
            let tight = ResourceBudget {
                max_live_bytes: too_small,
                max_total_bytes: too_small,
                ..ResourceBudget::default()
            };
            assert!(
                encode_jpeg_progressive_with_budget(&cspec, &cdata, opts, None, &tight).is_err(),
                "expected failure at cap={too_small}"
            );
        }
        let exact_b = ResourceBudget {
            max_live_bytes: exact_joint,
            max_total_bytes: exact_joint,
            ..ResourceBudget::default()
        };
        assert_eq!(
            encode_jpeg_progressive_with_budget(&cspec, &cdata, opts, None, &exact_b).unwrap(),
            full
        );

        // Validation errors.
        for bad_q in [0u8, 101] {
            assert!(
                encode_jpeg_progressive(
                    &cspec,
                    &cdata,
                    JpegProgressiveOptions {
                        quality: bad_q,
                        ..opts
                    }
                )
                .is_err()
            );
        }
        assert!(encode_jpeg_progressive(&cspec, &cdata[..cdata.len() - 1], opts).is_err());
        let g16 = ImageSpec::new(8, 8, PixelFormat::GRAY16).unwrap();
        assert!(encode_jpeg_progressive(&g16, &[0u8; 128], opts).is_err());
        let planar = ImageSpec::new(
            8,
            8,
            PixelFormat {
                layout: ChannelLayout::Rgb,
                sample_type: SampleType::U8,
                bit_depth: BitDepth::B8,
                is_planar: true,
            },
        )
        .unwrap();
        assert!(encode_jpeg_progressive(&planar, &[0u8; 192], opts).is_err());
        let wide = ImageSpec::new(65_536, 1, PixelFormat::GRAY8).unwrap();
        assert!(encode_jpeg_progressive(&wide, &[0u8; 65_536], opts).is_err());

        let bad_gm = GainMap {
            kind: GainMapKind::Iso21496,
            image_format: GainMapImageFormat::Av1,
            image_data: Arc::from([1u8, 2, 3].as_slice()),
            width: Some(8),
            height: Some(8),
            iso_21496: None,
            xmp: None,
            primary_xmp: None,
            av1c: None,
        };
        assert!(matches!(
            encode_jpeg_progressive_with_budget(
                &cspec,
                &cdata,
                opts,
                Some(&bad_gm),
                &ResourceBudget::default(),
            ),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // ICC + Orientation preservation on SOF2 (byte-exact vs `embed_jpeg_metadata`).
        let def_budget = ResourceBudget::default();
        let mut icc = vec![0u8; 128];
        icc[0..4].copy_from_slice(&128u32.to_be_bytes());
        icc[36..40].copy_from_slice(b"acsp");

        // Tight-budget SOF2 + 128 B ICC regression (W1 P2-1): must not double-count
        // decoder `jcoef_bytes` via SOF2 preflight or allocate a duplicate `out` copy.
        let mut icc_spec = cspec.clone();
        icc_spec.color.icc_profile = Some(Arc::from(icc.as_slice()));
        let expected_icc = embed_jpeg_metadata(
            &full,
            &JpegMetadata {
                icc_profile: Some(&icc),
                exif: None,
                orientation: None,
                gain_map: None,
            },
            &def_budget,
        )
        .unwrap();
        let tight_icc_cap = coeff_bytes + full.len() as u64 + 512;
        let tight_icc_budget = ResourceBudget {
            max_live_bytes: tight_icc_cap,
            max_total_bytes: tight_icc_cap,
            ..def_budget
        };
        let tight_icc_out =
            encode_jpeg_progressive_with_budget(&icc_spec, &cdata, opts, None, &tight_icc_budget)
                .expect("tight SOF2 + 128 B ICC budget must succeed without jcoef double-count");
        assert_eq!(tight_icc_out, expected_icc);

        let exact_icc_cap = coeff_bytes + expected_icc.len() as u64;
        let exact_icc_budget = ResourceBudget {
            max_live_bytes: exact_icc_cap,
            max_total_bytes: exact_icc_cap,
            ..def_budget
        };
        assert_eq!(
            encode_jpeg_progressive_with_budget(&icc_spec, &cdata, opts, None, &exact_icc_budget)
                .unwrap(),
            expected_icc
        );
        let short_icc_budget = ResourceBudget {
            max_live_bytes: exact_icc_cap - 1,
            max_total_bytes: exact_icc_cap - 1,
            ..def_budget
        };
        assert!(matches!(
            encode_jpeg_progressive_with_budget(&icc_spec, &cdata, opts, None, &short_icc_budget),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TotalBytes,
                ..
            })
        ));

        // Multi-chunk ICC (> 65,519 B) + JPEG gain-map (MPF + primary/secondary XMP)
        // match `embed_jpeg_metadata` byte-for-byte, and a large ICC also succeeds when
        // `max_live_bytes` fits `max(coeff_bytes + bare_out, total_out)` after dropping planes.
        let mut big_icc = vec![0x5Au8; JPEG_ICC_MAX_CHUNK_BYTES + 37];
        let big_icc_len = (big_icc.len() as u32).to_be_bytes();
        big_icc[0..4].copy_from_slice(&big_icc_len);
        big_icc[36..40].copy_from_slice(b"acsp");
        let mut big_spec = cspec.clone();
        big_spec.color.icc_profile = Some(Arc::from(big_icc.as_slice()));
        let expected_big = embed_jpeg_metadata(
            &full,
            &JpegMetadata {
                icc_profile: Some(&big_icc),
                exif: None,
                orientation: None,
                gain_map: None,
            },
            &def_budget,
        )
        .unwrap();
        let big_live_only = ResourceBudget {
            max_live_bytes: expected_big.len() as u64,
            max_total_bytes: coeff_bytes + expected_big.len() as u64,
            ..def_budget
        };
        assert_eq!(
            encode_jpeg_progressive_with_budget(&big_spec, &cdata, opts, None, &big_live_only)
                .unwrap(),
            expected_big
        );
        let big_live_short = ResourceBudget {
            max_live_bytes: expected_big.len() as u64 - 1,
            max_total_bytes: coeff_bytes + expected_big.len() as u64,
            ..def_budget
        };
        assert!(matches!(
            encode_jpeg_progressive_with_budget(&big_spec, &cdata, opts, None, &big_live_short),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));

        let sec_jpeg = encode_jpeg_with_budget(
            &gspec,
            &gdata,
            JpegEncodeOptions::default(),
            None,
            &def_budget,
        )
        .unwrap();
        let gm = GainMap {
            kind: GainMapKind::UltraHdrXmp,
            image_format: GainMapImageFormat::Jpeg,
            image_data: Arc::from(sec_jpeg.as_slice()),
            width: Some(32),
            height: Some(32),
            iso_21496: None,
            xmp: Some(Arc::from(b"<x:xmpmeta hdrgm:Version=\"1.0\"/>".as_slice())),
            primary_xmp: Some(Arc::from(
                b"<x:xmpmeta Item:Semantic=\"GainMap\"/>".as_slice(),
            )),
            av1c: None,
        };
        let gm_out =
            encode_jpeg_progressive_with_budget(&icc_spec, &cdata, opts, Some(&gm), &def_budget)
                .unwrap();
        let expected_gm = embed_jpeg_metadata(
            &full,
            &JpegMetadata {
                icc_profile: Some(&icc),
                exif: None,
                orientation: None,
                gain_map: Some(&gm),
            },
            &def_budget,
        )
        .unwrap();
        assert_eq!(gm_out, expected_gm);

        let mut mspec = cspec;
        mspec.color.icc_profile = Some(Arc::from(icc.as_slice()));
        mspec.orientation = Some(Orientation::Rotate90);
        let mout = encode_jpeg_progressive(&mspec, &cdata, opts).unwrap();
        let expected_m = embed_jpeg_metadata(
            &full,
            &JpegMetadata {
                icc_profile: Some(&icc),
                exif: None,
                orientation: Some(Orientation::Rotate90),
                gain_map: None,
            },
            &def_budget,
        )
        .unwrap();
        assert_eq!(mout, expected_m);
        let mst = scan_markers(&mout);
        assert_eq!((mst.sof2, mst.sos, mst.eoi), (1, 10, 1));
        let mdec = decode_jpeg(&mout, &def_budget).unwrap();
        assert_eq!(mdec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(mdec.spec.orientation, Some(Orientation::Rotate90));
    }
}
