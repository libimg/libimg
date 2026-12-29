//! M24 Wave 3 `ImgContext` facade tests for EXR `DWAA`/`DWAB` (and `RGBA_F16` unpack)
//! and AVIF/AV1 10-bit & 12-bit `safe == SIMD` determinism across odd dimensions and
//! channel layouts.

#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

#[cfg(feature = "exr")]
fn patch_display_window(exr: &[u8], x0: i32, y0: i32, x1: i32, y1: i32) -> Vec<u8> {
    let needle = b"displayWindow\0box2i\0\x10\0\0\0";
    let pos = exr
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("displayWindow attribute");
    let mut out = exr.to_vec();
    let base = pos + needle.len();
    for (i, v) in [x0, y0, x1, y1].into_iter().enumerate() {
        out[base + i * 4..base + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(feature = "exr")]
#[test]
fn exr_dwaa_dwab_layouts_odd_dims_and_clipped_safe_eq_simd() {
    use libimg::{
        BitDepth, ChannelLayout, CodecFormat, ExrCompression, ExrDwaAcCompression, ExrDwaOptions,
        ExrEncodeOptions, ImageSpec, ImgContext, PixelFormat, ResourceBudget, SampleType,
        encode_exr, encode_exr_dwa_with_budget, encode_exr_with_options,
    };

    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(true);

    let rgb_f16 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F16, BitDepth::B16, false).unwrap();
    let rgb_f32 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap();
    let gray_f16 =
        PixelFormat::new(ChannelLayout::Gray, SampleType::F16, BitDepth::B16, false).unwrap();
    let gray_f32 =
        PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false).unwrap();

    // Non-trivial finite binary16 palette (covers 0, subnormal, midtones, HDR > 1.0, negative).
    const F16_VALS: [u16; 12] = [
        0x0000, 0x0001, 0x0400, 0x2c00, 0x3400, 0x3800, 0x3a40, 0x3c00, 0x3e80, 0x4200, 0x4800,
        0xb400,
    ];
    // Alpha f16 palette including subnormal, -0.0, 1.0, +inf, -inf, qNaN.
    const F16_ALPHA: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x3800, 0x3c00, 0x7c00, 0xfc00, 0x7e01,
    ];

    for &(w, h) in &[
        (1u32, 1u32),
        (7, 9),
        (17, 33),
        (65, 19),
        (64, 64),
        (131, 257),
    ] {
        let layouts: &[(PixelFormat, bool)] = if w == 131 {
            // Keep the 257-row DWAB multi-block case focused on the 4 core RGB/RGBA paths.
            &[
                (rgb_f16, false),
                (PixelFormat::RGBA_F16, true),
                (PixelFormat::RGBA_F16, false),
                (PixelFormat::RGBA_F32, false),
            ]
        } else {
            &[
                (gray_f16, false),
                (gray_f32, false),
                (rgb_f16, false),
                (rgb_f32, false),
                (PixelFormat::RGBA_F16, true),  // opaque 1.0 fast-skip
                (PixelFormat::RGBA_F16, false), // varying + special alpha (RLE)
                (PixelFormat::RGBA_F32, true),  // opaque 1.0 fast-skip
                (PixelFormat::RGBA_F32, false), // varying + special alpha (RLE)
            ]
        };
        for &(fmt, opaque_alpha) in layouts {
            let spec = ImageSpec::new(w, h, fmt).unwrap();
            let ch = usize::from(fmt.layout.channel_count());
            let is_f16 = fmt.sample_type == SampleType::F16;
            let mut data = Vec::with_capacity(spec.buffer_bytes().unwrap());
            for y in 0..h as usize {
                for x in 0..w as usize {
                    for c in 0..ch {
                        if is_f16 {
                            let hbits = if c == 3 {
                                if opaque_alpha {
                                    0x3c00
                                } else {
                                    F16_ALPHA[(x * 3 + y * 5) % F16_ALPHA.len()]
                                }
                            } else {
                                F16_VALS[(x * 7 + y * 11 + c * 5) % F16_VALS.len()]
                            };
                            data.extend_from_slice(&hbits.to_ne_bytes());
                        } else {
                            let v: f32 = if c == 3 {
                                if opaque_alpha {
                                    1.0
                                } else {
                                    match (x + y * 3) % 7 {
                                        0 => 0.0,
                                        1 => -0.0,
                                        2 => f32::from_bits(1),
                                        3 => 0.375,
                                        4 => 1.0,
                                        5 => f32::INFINITY,
                                        _ => f32::from_bits(0x7fc0_1234),
                                    }
                                }
                            } else {
                                let t = ((x * 13 + y * 17 + c * 29) % 97) as f32 / 32.0;
                                t - 0.1
                            };
                            data.extend_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
            }

            for comp in [ExrCompression::Dwaa, ExrCompression::Dwab] {
                let opts_list: &[ExrDwaOptions] = if (w, h) == (65, 19) {
                    &[
                        ExrDwaOptions {
                            compression_level: 0.0,
                            ac_compression: ExrDwaAcCompression::Deflate,
                        },
                        ExrDwaOptions::default(),
                    ]
                } else {
                    &[ExrDwaOptions {
                        compression_level: 45.0,
                        ac_compression: ExrDwaAcCompression::StaticHuffman,
                    }]
                };
                for &opts in opts_list {
                    let wire =
                        encode_exr_dwa_with_budget(&spec, &data, comp, opts, &budget).unwrap();
                    let safe = ctx_safe.decode_bytes_as(&wire, CodecFormat::Exr).unwrap();
                    let simd = ctx_simd.decode_bytes_as(&wire, CodecFormat::Exr).unwrap();
                    assert_eq!(safe.spec.width, w);
                    assert_eq!(safe.spec.height, h);
                    assert_eq!(
                        safe.data, simd.data,
                        "EXR {comp:?} {w}x{h} {fmt:?} opaque={opaque_alpha} opts={opts:?}"
                    );

                    // Lossless RLE alpha must match source bit-for-bit for F32 (and 1.0 when opaque).
                    if ch == 4 && !is_f16 {
                        for (src_px, dst_px) in data
                            .as_chunks::<16>()
                            .0
                            .iter()
                            .zip(simd.data.as_chunks::<16>().0)
                        {
                            assert_eq!(
                                &dst_px[12..16],
                                &src_px[12..16],
                                "F32 alpha mismatch {comp:?} {w}x{h} opaque={opaque_alpha}"
                            );
                        }
                    } else if ch == 4 && opaque_alpha {
                        let one = 1.0f32.to_ne_bytes();
                        assert!(
                            simd.data
                                .as_chunks::<16>()
                                .0
                                .iter()
                                .all(|p| p[12..16] == one)
                        );
                    }

                    // On (65, 19), clip displayWindow to force the non-direct block_buf path
                    // (decode_dct_group + exr_dwa_csc709_inv_8x8 + write_dct_block + blit_block_le)
                    // and verify it matches the unclipped direct path pixel-for-pixel!
                    if (w, h) == (65, 19) && ch >= 3 {
                        let (x0, y0, x1, y1) = (3i32, 2i32, 61i32, 16i32);
                        let clipped = patch_display_window(&wire, x0, y0, x1, y1);
                        let c_safe = ctx_safe
                            .decode_bytes_as(&clipped, CodecFormat::Exr)
                            .unwrap();
                        let c_simd = ctx_simd
                            .decode_bytes_as(&clipped, CodecFormat::Exr)
                            .unwrap();
                        assert_eq!(
                            c_safe.data, c_simd.data,
                            "clipped safe!=simd {comp:?} {fmt:?} opaque={opaque_alpha}"
                        );
                        let cw = (x1 - x0 + 1) as usize;
                        let ch_h = (y1 - y0 + 1) as usize;
                        for dy in 0..ch_h {
                            let s_off = ((y0 as usize + dy) * w as usize + x0 as usize) * 16;
                            let c_off = dy * cw * 16;
                            assert_eq!(
                                &c_simd.data[c_off..c_off + cw * 16],
                                &simd.data[s_off..s_off + cw * 16],
                                "clipped vs direct {comp:?} {fmt:?} opaque={opaque_alpha} dy={dy}"
                            );
                        }
                    }
                }
            }

            // Also verify default ZIP encode_exr + RGBA_F16 SIMD unpack & non-DWA compressions.
            if fmt == PixelFormat::RGBA_F16 && !opaque_alpha && w <= 65 {
                let zip = encode_exr(&spec, &data).unwrap();
                let zs = ctx_safe.decode_bytes_as(&zip, CodecFormat::Exr).unwrap();
                let zf = ctx_simd.decode_bytes_as(&zip, CodecFormat::Exr).unwrap();
                assert_eq!(zs.data, zf.data, "ZIP RGBA_F16 {w}x{h}");
                if (w, h) == (17, 33) {
                    for comp in [
                        ExrCompression::Uncompressed,
                        ExrCompression::Rle,
                        ExrCompression::Zips,
                        ExrCompression::Piz,
                    ] {
                        let w2 = encode_exr_with_options(
                            &spec,
                            &data,
                            ExrEncodeOptions { compression: comp },
                        )
                        .unwrap();
                        let d2 = ctx_simd.decode_bytes_as(&w2, CodecFormat::Exr).unwrap();
                        assert_eq!(d2.data, zs.data, "{comp:?} RGBA_F16 round-trip");
                    }
                }
            }
        }
    }
}

#[cfg(feature = "avif")]
#[test]
fn avif_10bit_native_odd_dims_safe_eq_simd() {
    use libimg::{
        AvifBitDepth, AvifEncodeOptions, CodecFormat, ImageSpec, ImgContext, PixelFormat,
        ResourceBudget, encode_avif_with_options,
    };

    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget).unwrap().with_simd_enabled(true);

    for &(w, h) in &[(1u32, 1u32), (7, 9), (33, 19), (65, 49), (129, 67)] {
        for fmt in [PixelFormat::RGB8, PixelFormat::RGBA8, PixelFormat::RGBA16] {
            let spec = ImageSpec::new(w, h, fmt).unwrap();
            let mut data = vec![0u8; spec.buffer_bytes().unwrap()];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37).wrapping_add(i >> 5).wrapping_add(13)) & 0xff) as u8;
            }
            for quality in [50.0f32, 85.0, 100.0] {
                if w == 129 && quality != 50.0 {
                    continue;
                }
                let wire = encode_avif_with_options(
                    &spec,
                    &data,
                    AvifEncodeOptions {
                        quality,
                        alpha_quality: 80.0,
                        speed: 8,
                        bit_depth: AvifBitDepth::Ten,
                    },
                )
                .unwrap();
                let safe = ctx_safe.decode_bytes_as(&wire, CodecFormat::Avif).unwrap();
                let simd = ctx_simd.decode_bytes_as(&wire, CodecFormat::Avif).unwrap();
                assert_eq!(safe.spec.width, w);
                assert_eq!(safe.spec.height, h);
                assert_eq!(
                    safe.data, simd.data,
                    "AVIF 10b {w}x{h} {fmt:?} q={quality} safe!=simd"
                );
            }
        }
    }
}

#[cfg(all(feature = "avif", feature = "png"))]
#[test]
fn avif_10_and_12bit_ffmpeg_cdef_lr_qm_safe_eq_simd_when_present() {
    use libimg::{CodecFormat, ImageSpec, ImgContext, PixelFormat, ResourceBudget, encode_png};
    use std::process::{Command, Stdio};

    let has_ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !has_ffmpeg {
        return;
    }

    let tmp = std::env::temp_dir().join(format!(
        "libimg_m24_w3_av1_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&tmp).unwrap();

    let budget = ResourceBudget::default();
    let ctx_safe = ImgContext::new(budget.clone())
        .unwrap()
        .with_simd_enabled(false);
    let ctx_simd = ImgContext::new(budget).unwrap().with_simd_enabled(true);

    let cases: &[(u32, u32, &str)] = &[
        (128, 128, "yuv420p10le"),
        (128, 128, "yuv420p12le"),
        (65, 49, "yuv444p10le"),
        (65, 49, "yuv444p12le"),
    ];
    for (idx, &(w, h, pix_fmt)) in cases.iter().enumerate() {
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 5 + y * 3) ^ ((x >> 3) * 17)) as u8;
                let g = ((x * 2 + y * 7 + 40) ^ ((y >> 2) * 31)) as u8;
                let b = ((x * 11).wrapping_sub(y * 3).wrapping_add(90)) as u8;
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
        let png_path = tmp.join(format!("in_{idx}.png"));
        let avif_path = tmp.join(format!("out_{idx}.avif"));
        std::fs::write(&png_path, encode_png(&spec, &rgb).unwrap()).unwrap();
        let ok = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&png_path)
            .args([
                "-c:v",
                "libaom-av1",
                "-still-picture",
                "1",
                "-cpu-used",
                "8",
                "-crf",
                "32",
                "-aom-params",
                "enable-cdef=1:enable-restoration=1:enable-qm=1",
                "-pix_fmt",
                pix_fmt,
            ])
            .arg(&avif_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            continue;
        }
        let wire = std::fs::read(&avif_path).unwrap();
        let safe = ctx_safe.decode_bytes_as(&wire, CodecFormat::Avif).unwrap();
        let simd = ctx_simd.decode_bytes_as(&wire, CodecFormat::Avif).unwrap();
        assert_eq!(safe.spec.width, w);
        assert_eq!(safe.spec.height, h);
        assert_eq!(
            safe.data, simd.data,
            "AVIF ffmpeg {w}x{h} {pix_fmt} safe!=simd"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
