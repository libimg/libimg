//! Integration tests for M20 Wave 3:
//! - Pure-image multi-frame Burst HDR & Denoise RAW merge (`merge_raw_burst`,
//!   `merge_raw_burst_f32`) across Bayer and 6x6 X-Trans mosaics.
//! - `normalize_mosaic_rect_f32_into` sub-rectangle linearization parity.
//! - `libimg-hal` `GpuTileSizing` (`TargetCapabilities` / `TuningProfile` /
//!   `GpuBufferPlan`).
//! - (Under `--features wgpu`) CPU-vs-GPU parity & `NaN`/`Inf` sanitization for
//!   `HotPixel`, `Rcd`, `Amaze`, `DualRcdAmaze`, `Guided` highlight recovery,
//!   `Defringe` (manual + `auto_lateral_ca`), and `ToneMapRolloffCurve::Sigmoid`,
//!   plus halo-overlapped 2D-tiled SmartRAW zero-seam parity and 50+ MP planning.

use libimg::raw::{
    DemosaicAlgorithm, DevelopParams, RawMosaicBuffer, RawToneMap, XTransPattern,
    develop_raw_pixels, normalize_mosaic_f32, normalize_mosaic_rect_f32_into,
};
use libimg::{
    BitDepth, BurstFrame, BurstFrameF32, BurstMergeOptions, CfaPattern, GpuCapabilities,
    GpuComputeTier, GpuTileSizing, ImgError, MAX_BURST_ALIGN_RADIUS, MAX_BURST_BLOCK_SIZE,
    MAX_BURST_FRAMES, MemoryArchitecture, ResourceBudget, SimulationTarget, TargetCapabilities,
    ToneMapRolloffCurve, ToneMapRolloffParams, TuningProfile, merge_raw_burst, merge_raw_burst_f32,
};

fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32) / ((1u32 << 24) as f32)
}

fn cfa_rgb_index(pattern: CfaPattern, xtrans: Option<&XTransPattern>, x: u32, y: u32) -> usize {
    if pattern == CfaPattern::XTrans6x6 {
        return xtrans
            .unwrap_or(&XTransPattern::STANDARD)
            .rgb_index_at(x as usize, y as usize);
    }
    let pat_xor = match pattern {
        CfaPattern::Rggb => 0,
        CfaPattern::Grbg => 1,
        CfaPattern::Gbrg => 2,
        CfaPattern::Bggr => 3,
        _ => unreachable!(),
    };
    match (((y & 1) << 1) | (x & 1)) ^ pat_xor {
        0 => 0,
        1 | 2 => 1,
        _ => 2,
    }
}

fn hdr_scene_rgb(x: u32, y: u32, w: u32, h: u32) -> [f32; 3] {
    let u = x as f32 / w.max(1) as f32;
    let v = y as f32 / h.max(1) as f32;
    // Bright HDR highlight disc (up to ~4.5 scene-linear, clipped at 0 EV, clean at -3 EV).
    let dx = u - 0.72;
    let dy = v - 0.28;
    if dx * dx + dy * dy < 0.025 {
        return [4.2, 3.6, 2.4];
    }
    // Deep shadow quadrant for SNR stacking.
    if u < 0.45 && v > 0.55 {
        return [0.025, 0.035, 0.030];
    }
    // Textured midtones.
    let wave = 0.08 * (u * 29.0).sin() * (v * 23.0).cos();
    [
        (0.18 + 0.35 * u + wave).clamp(0.02, 0.80),
        (0.22 + 0.30 * v - 0.5 * wave).clamp(0.02, 0.80),
        (0.15 + 0.25 * (1.0 - u) + 0.7 * wave).clamp(0.02, 0.80),
    ]
}

fn sample_mosaic_u16(
    w: u32,
    h: u32,
    pattern: CfaPattern,
    xtrans: Option<XTransPattern>,
    mut f: impl FnMut(u32, u32, usize) -> f32,
    black: [f32; 4],
    white: [f32; 4],
) -> RawMosaicBuffer {
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let ch = cfa_rgb_index(pattern, xtrans.as_ref(), x, y);
            let phase = if pattern == CfaPattern::XTrans6x6 {
                match ch {
                    0 => 0,
                    1 => 1,
                    _ => 3,
                }
            } else {
                (((y & 1) << 1) | (x & 1)) as usize
            };
            let lin = f(x, y, ch).clamp(0.0, 1.0);
            let dn = (black[phase] + lin * (white[phase] - black[phase]))
                .round()
                .clamp(0.0, 16383.0) as u16;
            samples.push(dn);
        }
    }
    let bd = BitDepth::new(14).unwrap();
    if pattern == CfaPattern::XTrans6x6 {
        RawMosaicBuffer::new_xtrans(w, h, xtrans.unwrap_or(XTransPattern::STANDARD), bd, samples)
            .unwrap()
    } else {
        RawMosaicBuffer::new(w, h, pattern, bd, samples).unwrap()
    }
}

#[test]
fn normalize_mosaic_rect_matches_full_frame_bit_exact() {
    let budget = ResourceBudget::default();
    let (w, h) = (37, 29);
    let black = [512.0, 520.0, 516.0, 524.0];
    let white = [15800.0, 15900.0, 15850.0, 15750.0];
    let cases = [
        (CfaPattern::Rggb, None, DemosaicAlgorithm::Bilinear),
        (CfaPattern::Grbg, None, DemosaicAlgorithm::Rcd),
        (CfaPattern::Gbrg, None, DemosaicAlgorithm::Amaze),
        (CfaPattern::Bggr, None, DemosaicAlgorithm::DualRcdAmaze),
        (
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD.shifted(2, 5)),
            DemosaicAlgorithm::XTransBilinear,
        ),
    ];
    for (pat, xp, algo) in cases {
        let mosaic = sample_mosaic_u16(
            w,
            h,
            pat,
            xp,
            |x, y, c| hdr_scene_rgb(x, y, w, h)[c],
            black,
            white,
        );
        let params = DevelopParams {
            algorithm: algo,
            black_level: black,
            white_level: white,
            ..DevelopParams::default()
        };
        let full = normalize_mosaic_f32(&mosaic, &params, &budget).unwrap();
        for (rx, ry, rw, rh) in [(0, 0, w, h), (1, 3, 17, 11), (36, 28, 1, 1), (5, 7, 13, 19)] {
            let mut sub = vec![-1.0f32; (rw * rh) as usize];
            normalize_mosaic_rect_f32_into(&mosaic, &params, (rx, ry, rw, rh), &mut sub).unwrap();
            for y in 0..rh {
                for x in 0..rw {
                    let g = sub[(y * rw + x) as usize];
                    let e = full[((ry + y) * w + (rx + x)) as usize];
                    assert_eq!(g.to_bits(), e.to_bits(), "{pat:?} ({rx},{ry}) at ({x},{y})");
                }
            }
        }
        let mut bad = vec![0.0f32; 4];
        assert!(normalize_mosaic_rect_f32_into(&mosaic, &params, (36, 0, 2, 2), &mut bad).is_err());
        assert!(normalize_mosaic_rect_f32_into(&mosaic, &params, (0, 0, 3, 2), &mut bad).is_err());
    }
}

#[test]
fn burst_merge_single_frame_identity_and_conversions() {
    let budget = ResourceBudget::default();
    let black = [512.0, 518.0, 514.0, 522.0];
    let white = [16000.0, 16050.0, 16020.0, 15980.0];
    let opts = BurstMergeOptions::default();

    for (pat, xp, algo, (w, h)) in [
        (CfaPattern::Rggb, None, DemosaicAlgorithm::Rcd, (17, 13)),
        (CfaPattern::Bggr, None, DemosaicAlgorithm::Bilinear, (1, 1)),
        (
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD.shifted(3, 1)),
            DemosaicAlgorithm::XTransBilinear,
            (19, 15),
        ),
    ] {
        let mosaic = sample_mosaic_u16(
            w,
            h,
            pat,
            xp,
            |x, y, c| hdr_scene_rgb(x, y, w, h)[c],
            black,
            white,
        );
        let params = DevelopParams {
            algorithm: algo,
            black_level: black,
            white_level: white,
            ..DevelopParams::default()
        };
        let norm = normalize_mosaic_f32(&mosaic, &params, &budget).unwrap();
        let frame = BurstFrame::from_params(&mosaic, -0.5, &params);
        let merged = merge_raw_burst(&[frame], &opts, &budget).unwrap();
        assert_eq!(merged.width, w);
        assert_eq!(merged.height, h);
        assert_eq!(merged.pattern, pat);
        assert_eq!(merged.xtrans_pattern, xp);
        assert_eq!(merged.stats.frame_count, 1);
        assert_eq!(merged.stats.frame_shifts, vec![(0, 0)]);
        assert_eq!(merged.stats.recovered_highlight_pixels, 0);
        for (g, e) in merged.samples.iter().zip(&norm) {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "single-frame u16 identity {pat:?}"
            );
        }

        let dev_burst = merged.develop_pixels(&params, &budget).unwrap();
        let dev_ref = develop_raw_pixels(&mosaic, &params, &budget).unwrap();
        assert_eq!(dev_burst, dev_ref, "develop_pixels identity {pat:?}");

        let fm = merged.to_float_mosaic(&budget).unwrap();
        assert_eq!(fm.width, w);
        assert_eq!(fm.height, h);
        assert_eq!(fm.samples, merged.samples);

        let u16_out = merged
            .to_u16_mosaic(BitDepth::new(16).unwrap(), 0.0, &budget)
            .unwrap();
        assert_eq!(u16_out.width(), w);
        assert_eq!(u16_out.height(), h);
        assert_eq!(u16_out.pattern().unwrap(), pat);
        assert_eq!(u16_out.xtrans_pattern(), xp);
        for (&s, &lin) in u16_out.samples.iter().zip(&merged.samples) {
            let back = s as f32 / 65535.0;
            assert!((back - lin.clamp(0.0, 1.0)).abs() <= 1.0 / 65535.0 + 1e-6);
        }

        // Single-frame f32 identity preserves unclipped HDR values > 1.0.
        let hdr_f32: Vec<f32> = norm.iter().map(|&v| v * 3.5).collect();
        let mf = merge_raw_burst_f32(
            (w, h),
            pat,
            xp.as_ref(),
            &[BurstFrameF32::new(&hdr_f32, 0.0).with_clip_level(8.0)],
            &opts,
            &budget,
        )
        .unwrap();
        assert_eq!(mf.samples, hdr_f32);
    }
}

#[test]
fn burst_merge_hdr_highlights_shadow_snr_and_ghost_rejection() {
    let budget = ResourceBudget::default();
    let (w, h) = (64, 48);
    let black = [512.0; 4];
    let white = [16000.0; 4];

    for (pat, xp, algo) in [
        (CfaPattern::Rggb, None, DemosaicAlgorithm::DualRcdAmaze),
        (CfaPattern::Grbg, None, DemosaicAlgorithm::Rcd),
        (
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD),
            DemosaicAlgorithm::XTransBilinear,
        ),
        (
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD.shifted(1, 4)),
            DemosaicAlgorithm::XTransBilinear,
        ),
    ] {
        // 1. Multi-EV HDR (-3, 0, +2 EV) with a moving ghost patch in -3 and +2 EV.
        let in_ghost = |x: u32, y: u32| (10..22).contains(&x) && (8..18).contains(&y);
        let mk_ev = |ev: f32, ghost: bool, seed: u64| {
            let gain = 2.0f32.powf(ev);
            let mut rng = seed;
            sample_mosaic_u16(
                w,
                h,
                pat,
                xp,
                |x, y, c| {
                    let mut v = hdr_scene_rgb(x, y, w, h)[c];
                    if ghost && in_ghost(x, y) {
                        v = if ev < 0.0 { 0.02 } else { 0.90 };
                    }
                    let noise = (lcg_next(&mut rng) - 0.5) * 0.002;
                    v * gain + noise
                },
                black,
                white,
            )
        };
        let m_short = mk_ev(-3.0, true, 11);
        let m_ref = mk_ev(0.0, false, 22);
        let m_long = mk_ev(2.0, true, 33);
        let frames = [
            BurstFrame::new(&m_short, -3.0).with_levels(black, white),
            BurstFrame::new(&m_ref, 0.0).with_levels(black, white),
            BurstFrame::new(&m_long, 2.0).with_levels(black, white),
        ];
        let opts = BurstMergeOptions {
            reference_index: 1,
            ghost_rejection: 1.5,
            ..BurstMergeOptions::default()
        };
        let out = merge_raw_burst(&frames, &opts, &budget).unwrap();
        let out_again = merge_raw_burst(&frames, &opts, &budget).unwrap();
        assert_eq!(out.samples, out_again.samples, "deterministic {pat:?}");
        assert!(
            out.stats.clipped_ref_pixels > 40,
            "{pat:?}: {:?}",
            out.stats
        );
        assert_eq!(
            out.stats.recovered_highlight_pixels, out.stats.clipped_ref_pixels,
            "{pat:?}: all clipped ref pixels should recover from -3 EV"
        );
        assert!(
            out.stats.max_scene_value > 4.0,
            "{pat:?}: {}",
            out.stats.max_scene_value
        );
        assert!(
            out.stats.ghost_rejected_samples > 0,
            "{pat:?}: {:?}",
            out.stats
        );

        // Verify HDR highlight reconstruction accuracy.
        let mut hl_max_err = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let c = cfa_rgb_index(pat, xp.as_ref(), x, y);
                let gt = hdr_scene_rgb(x, y, w, h)[c];
                if gt > 2.0 {
                    let err = (out.samples[(y * w + x) as usize] - gt).abs();
                    hl_max_err = hl_max_err.max(err);
                }
            }
        }
        assert!(hl_max_err < 0.05, "{pat:?}: hl_max_err={hl_max_err}");

        // Compare ghost-patch RMSE with ghost_rejection=1.5 vs 0.0.
        let out_noghost = merge_raw_burst(
            &frames,
            &BurstMergeOptions {
                reference_index: 1,
                ghost_rejection: 0.0,
                ..BurstMergeOptions::default()
            },
            &budget,
        )
        .unwrap();
        let ghost_rmse = |buf: &[f32]| {
            let mut sse = 0.0f64;
            let mut n = 0usize;
            for y in 8..18 {
                for x in 10..22 {
                    let c = cfa_rgb_index(pat, xp.as_ref(), x, y);
                    let d = f64::from(buf[(y * w + x) as usize] - hdr_scene_rgb(x, y, w, h)[c]);
                    sse += d * d;
                    n += 1;
                }
            }
            (sse / n as f64).sqrt()
        };
        let r_on = ghost_rmse(&out.samples);
        let r_off = ghost_rmse(&out_noghost.samples);
        assert!(
            r_on < 0.02 && r_on * 3.0 < r_off,
            "{pat:?}: ghost rmse on={r_on:.5} off={r_off:.5}"
        );

        // Develop merged HDR burst with Sigmoid tone map.
        let mut dp = DevelopParams {
            algorithm: algo,
            black_level: black,
            white_level: white,
            ..DevelopParams::default()
        };
        dp.smart_raw.tone_map = Some(RawToneMap::Rolloff(ToneMapRolloffParams {
            curve: ToneMapRolloffCurve::Sigmoid,
            white_point: 6.0,
            shoulder: 0.6,
            ..ToneMapRolloffParams::default()
        }));
        let dev = out.develop_pixels(&dp, &budget).unwrap();
        assert_eq!(dev.len(), (w * h) as usize);
        assert!(
            dev.iter()
                .flatten()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );

        // 2. Shadow-SNR stacking (1 noisy 0 EV ref + 7 noisy +2 EV frames).
        let mut noisy_mosaics = Vec::with_capacity(8);
        for i in 0..8u64 {
            let ev = if i == 0 { 0.0 } else { 2.0 };
            let gain = 2.0f32.powf(ev);
            let mut rng = 1000 + i * 97;
            noisy_mosaics.push((
                ev,
                sample_mosaic_u16(
                    w,
                    h,
                    pat,
                    xp,
                    |x, y, c| {
                        let v = hdr_scene_rgb(x, y, w, h)[c];
                        // Sensor-domain read noise ~0.015 amplitude.
                        let n = (lcg_next(&mut rng) - 0.5) * 0.03;
                        v * gain + n
                    },
                    black,
                    white,
                ),
            ));
        }
        let nframes: Vec<BurstFrame<'_>> = noisy_mosaics
            .iter()
            .map(|(ev, m)| BurstFrame::new(m, *ev).with_levels(black, white))
            .collect();
        let stacked = merge_raw_burst(
            &nframes,
            &BurstMergeOptions {
                reference_index: 0,
                read_noise: 0.015,
                shot_noise: 0.002,
                ghost_rejection: 1.0,
                ..BurstMergeOptions::default()
            },
            &budget,
        )
        .unwrap();
        let ref_norm = normalize_mosaic_f32(&noisy_mosaics[0].1, &dp, &budget).unwrap();
        let shadow_rmse = |buf: &[f32]| {
            let mut sse = 0.0f64;
            let mut n = 0usize;
            for y in 28..h {
                for x in 0..26 {
                    let c = cfa_rgb_index(pat, xp.as_ref(), x, y);
                    let d = f64::from(buf[(y * w + x) as usize] - hdr_scene_rgb(x, y, w, h)[c]);
                    sse += d * d;
                    n += 1;
                }
            }
            (sse / n as f64).sqrt()
        };
        let sr_ref = shadow_rmse(&ref_norm);
        let sr_stk = shadow_rmse(&stacked.samples);
        assert!(
            sr_stk * 3.0 < sr_ref,
            "{pat:?}: shadow rmse ref={sr_ref:.5} stacked={sr_stk:.5}"
        );
    }
}

#[test]
fn burst_merge_alignment_nan_immunity_and_error_bounds() {
    let budget = ResourceBudget::default();
    let (w, h) = (72, 60);
    let black = [0.0; 4];
    let white = [16383.0; 4];

    // CFA-phase-preserving global translation alignment on Bayer and X-Trans.
    for (pat, xp, (sx, sy), radius) in [
        (CfaPattern::Rggb, None, (4i32, -2i32), 8u32),
        (
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD),
            (6i32, -6i32),
            12u32,
        ),
    ] {
        let base_fn = |x: i32, y: i32, c: usize| {
            let cx = x.clamp(0, w as i32 - 1) as f32;
            let cy = y.clamp(0, h as i32 - 1) as f32;
            let box_v = if (20.0..48.0).contains(&cx) && (16.0..40.0).contains(&cy) {
                0.55
            } else {
                0.15
            };
            let g = 0.08 * (cx * 0.25).sin() + 0.06 * (cy * 0.21).cos() + 0.03 * c as f32;
            (box_v + g).clamp(0.02, 0.9)
        };
        let m_ref = sample_mosaic_u16(
            w,
            h,
            pat,
            xp,
            |x, y, c| base_fn(x as i32, y as i32, c),
            black,
            white,
        );
        // alt(x + sx, y + sy) == ref(x, y) => alt(x, y) = ref(x - sx, y - sy).
        let m_alt = sample_mosaic_u16(
            w,
            h,
            pat,
            xp,
            |x, y, c| base_fn(x as i32 - sx, y as i32 - sy, c),
            black,
            white,
        );
        let out = merge_raw_burst(
            &[BurstFrame::new(&m_ref, 0.0), BurstFrame::new(&m_alt, 0.0)],
            &BurstMergeOptions {
                max_align_shift: radius,
                ..BurstMergeOptions::default()
            },
            &budget,
        )
        .unwrap();
        assert_eq!(out.stats.frame_shifts, vec![(0, 0), (sx, sy)], "{pat:?}");
    }

    // NaN / +Inf / -Inf / negative / extreme f32 immunity.
    let (nw, nh) = (16, 12);
    let mut f0 = vec![0.3f32; (nw * nh) as usize];
    let mut f1 = vec![0.15f32; (nw * nh) as usize];
    let mut f2 = vec![0.6f32; (nw * nh) as usize];
    for (i, v) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e9, 1e30, 0.0]
        .into_iter()
        .enumerate()
    {
        f0[i] = v;
        f1[i + 20] = v;
        f2[i + 40] = v;
    }
    let nan_out = merge_raw_burst_f32(
        (nw, nh),
        CfaPattern::Rggb,
        None,
        &[
            BurstFrameF32::new(&f0, 0.0),
            BurstFrameF32::new(&f1, -1.0),
            BurstFrameF32::new(&f2, 1.0),
        ],
        &BurstMergeOptions {
            max_align_shift: 2,
            ..BurstMergeOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert!(nan_out.samples.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(nan_out.stats.max_scene_value.is_finite());

    // Error handling & tight ResourceBudget.
    let bd = BitDepth::new(14).unwrap();
    let a = RawMosaicBuffer::new(8, 8, CfaPattern::Rggb, bd, vec![1000; 64]).unwrap();
    let b_dim = RawMosaicBuffer::new(8, 6, CfaPattern::Rggb, bd, vec![1000; 48]).unwrap();
    let b_cfa = RawMosaicBuffer::new(8, 8, CfaPattern::Grbg, bd, vec![1000; 64]).unwrap();
    let xa =
        RawMosaicBuffer::new_xtrans(6, 6, XTransPattern::STANDARD, bd, vec![1000; 36]).unwrap();
    let xb = RawMosaicBuffer::new_xtrans(
        6,
        6,
        XTransPattern::STANDARD.shifted(1, 0),
        bd,
        vec![1000; 36],
    )
    .unwrap();
    let opts = BurstMergeOptions::default();

    assert!(merge_raw_burst(&[], &opts, &budget).is_err());
    let too_many: Vec<BurstFrame<'_>> = (0..=MAX_BURST_FRAMES)
        .map(|_| BurstFrame::new(&a, 0.0))
        .collect();
    assert!(merge_raw_burst(&too_many, &opts, &budget).is_err());
    assert!(
        merge_raw_burst(
            &[BurstFrame::new(&a, 0.0)],
            &BurstMergeOptions {
                reference_index: 1,
                ..opts
            },
            &budget
        )
        .is_err()
    );
    assert!(
        merge_raw_burst(
            &[BurstFrame::new(&a, 0.0), BurstFrame::new(&b_dim, 0.0)],
            &opts,
            &budget
        )
        .is_err()
    );
    assert!(
        merge_raw_burst(
            &[BurstFrame::new(&a, 0.0), BurstFrame::new(&b_cfa, 0.0)],
            &opts,
            &budget
        )
        .is_err()
    );
    assert!(
        merge_raw_burst(
            &[BurstFrame::new(&xa, 0.0), BurstFrame::new(&xb, 0.0)],
            &opts,
            &budget
        )
        .is_err()
    );
    assert!(merge_raw_burst(&[BurstFrame::new(&a, f32::NAN)], &opts, &budget).is_err());
    assert!(merge_raw_burst(&[BurstFrame::new(&a, 17.0)], &opts, &budget).is_err());
    assert!(
        merge_raw_burst(
            &[BurstFrame::new(&a, 0.0).with_levels([500.0; 4], [500.0; 4])],
            &opts,
            &budget
        )
        .is_err()
    );
    for bad_opts in [
        BurstMergeOptions {
            clip_threshold: 0.0,
            ..opts
        },
        BurstMergeOptions {
            block_size: 0,
            ..opts
        },
        BurstMergeOptions {
            block_size: MAX_BURST_BLOCK_SIZE + 1,
            ..opts
        },
        BurstMergeOptions {
            max_align_shift: MAX_BURST_ALIGN_RADIUS + 1,
            ..opts
        },
        BurstMergeOptions {
            ghost_rejection: f32::NAN,
            ..opts
        },
        BurstMergeOptions {
            ghost_rejection: 5.0,
            ..opts
        },
    ] {
        assert!(merge_raw_burst(&[BurstFrame::new(&a, 0.0)], &bad_opts, &budget).is_err());
    }
    assert!(
        merge_raw_burst_f32(
            (4, 4),
            CfaPattern::Rggb,
            Some(&XTransPattern::STANDARD),
            &[BurstFrameF32::new(&[0.5; 16], 0.0)],
            &opts,
            &budget
        )
        .is_err()
    );
    assert!(
        merge_raw_burst_f32(
            (4, 4),
            CfaPattern::Rggb,
            None,
            &[BurstFrameF32::new(&[0.5; 15], 0.0)],
            &opts,
            &budget
        )
        .is_err()
    );

    let tight_live = ResourceBudget {
        max_live_bytes: 128,
        max_total_bytes: 128,
        ..budget.clone()
    };
    assert!(matches!(
        merge_raw_burst(
            &[BurstFrame::new(&a, 0.0), BurstFrame::new(&a, -1.0)],
            &opts,
            &tight_live
        ),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let tight_px = ResourceBudget {
        max_pixels: 32,
        ..budget
    };
    assert!(matches!(
        merge_raw_burst(&[BurstFrame::new(&a, 0.0)], &opts, &tight_px),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[test]
fn hal_gpu_tile_sizing_respects_tiers_and_caps() {
    let mut caps = TargetCapabilities::detect();
    caps.gpu = Some(GpuCapabilities {
        memory_architecture: MemoryArchitecture::Software,
        is_apple_gpu: false,
        supports_dynamic_caching: false,
        supports_mappable_primary_buffers: false,
        supports_timestamp_query: false,
        max_workgroup_size: [256, 256, 64],
        max_workgroup_invocations: 256,
        max_workgroup_storage_bytes: 16384,
        core_count: None,
        unified_memory_bytes: None,
        max_buffer_bytes: Some(16 * 512 * 512),
        max_storage_buffer_binding_size: None,
    });
    let sw: GpuTileSizing = caps.gpu_tile_sizing(Some(4096));
    assert!(sw.preferred_inner_edge <= 512 && sw.preferred_inner_edge >= 16);
    assert_eq!(sw.max_padded_edge, Some(4096));
    assert_eq!(
        sw.preferred_inner_edge % sw.workgroup_2d[0].max(sw.workgroup_2d[1]),
        0
    );

    let sw_tex = caps.gpu_tile_sizing(Some(300));
    assert!(sw_tex.preferred_inner_edge <= 300);
    assert_eq!(sw_tex.max_padded_edge, Some(300));

    let m1_caps = SimulationTarget::M1Max.capabilities();
    let m1_prof = TuningProfile::for_capabilities(&m1_caps);
    let m1_plan = m1_prof.gpu_buffer_plan(m1_caps.gpu.as_ref());
    assert_eq!(m1_plan.tier, GpuComputeTier::UnifiedStatic);
    let m1_sz = m1_prof.gpu_tile_sizing(m1_caps.gpu.as_ref(), Some(16384));
    assert!((512..=2048).contains(&m1_sz.preferred_inner_edge));

    let mut dyn_gpu = m1_caps.gpu.unwrap();
    dyn_gpu.supports_dynamic_caching = true;
    dyn_gpu.max_workgroup_storage_bytes = 32768;
    let dyn_sz = m1_prof.gpu_tile_sizing(Some(&dyn_gpu), Some(16384));
    assert!(dyn_sz.preferred_inner_edge >= 1024);

    let mut zero_plan = m1_plan;
    zero_plan.max_in_flight_bytes = Some(0);
    let z_sz = zero_plan.tile_sizing_2d(Some(0), Some(0));
    assert_eq!(z_sz.max_padded_edge, None);
    assert_eq!(z_sz.max_tile_vram_bytes, None);
}

#[cfg(feature = "wgpu")]
mod wgpu_m20_w3 {
    use super::*;
    use libimg::raw::{
        DefringeParams, HighlightRecoveryMode, HighlightRecoveryParams, HotPixelParams,
        RawDenoiseParams, defringe_rgba_f32, recover_highlights_rgba_f32,
    };
    use libimg::{
        GpuBayerAlgorithm, GpuBayerDemosaicParams, GpuDefringeParams, GpuGraph,
        GpuHighlightRecoverParams, GpuHighlightRecoveryMode, GpuHotPixelParams, GpuStage,
        GpuTileConfig, LocalToneMapRolloffParams, Mask, ResampleFilter, WgpuBackend,
        apply_local_tone_map_rolloff_rgba_f32, apply_tone_map_rolloff_rgba_f32,
        build_smartraw_gpu_graph, develop_raw_wgpu, develop_raw_wgpu_tiled,
        develop_raw_wgpu_tiled_stream, gpu_capabilities_from_adapter, gpu_tile_config_from_profile,
    };

    fn max_diff(got: &[[f32; 4]], exp: &[[f32; 4]], label: &str) -> f32 {
        assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
        let mut md = 0.0f32;
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    g[c].is_finite(),
                    "{label}: non-finite got[{i}][{c}]={}",
                    g[c]
                );
                assert!(
                    e[c].is_finite(),
                    "{label}: non-finite exp[{i}][{c}]={}",
                    e[c]
                );
                md = md.max((g[c] - e[c]).abs());
            }
        }
        md
    }

    fn assert_close(got: &[[f32; 4]], exp: &[[f32; 4]], tol: f32, label: &str) -> f32 {
        assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
        let mut md = 0.0f32;
        let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    g[c].is_finite(),
                    "{label}: non-finite got[{i}][{c}]={}",
                    g[c]
                );
                let d = (g[c] - e[c]).abs();
                if d > md {
                    md = d;
                    worst = (i, c, g[c], e[c]);
                }
            }
        }
        assert!(
            md <= tol,
            "{label}: max_err={md:.3e} > tol={tol:.3e} at px={} ch={} (got={}, exp={})",
            worst.0,
            worst.1,
            worst.2,
            worst.3
        );
        md
    }

    fn rich_mosaic(
        w: u32,
        h: u32,
        pattern: CfaPattern,
        xtrans: Option<XTransPattern>,
        with_defects: bool,
    ) -> RawMosaicBuffer {
        let black = [512.0, 516.0, 514.0, 520.0];
        let white = [15800.0, 15850.0, 15820.0, 15780.0];
        sample_mosaic_u16(
            w,
            h,
            pattern,
            xtrans,
            |x, y, c| {
                let u = x as f32 / w.max(1) as f32;
                let v = y as f32 / h.max(1) as f32;
                // High-frequency zone + sharp diagonal edge + clipped highlight blob.
                let dx = u - 0.65;
                let dy = v - 0.35;
                let r2 = dx * dx + dy * dy;
                let mut rgb = if r2 < 0.012 {
                    [1.0, 1.0, 1.0] // fully clipped
                } else if r2 < 0.032 {
                    [0.72, 1.0, 0.58] // partially clipped green
                } else if (u - 0.30).abs() < 0.03 && v > 0.2 && v < 0.8 {
                    [0.85, 0.18, 0.82] // purple fringe candidate near bright edge
                } else if u > 0.33 && u < 0.42 && v > 0.2 && v < 0.8 {
                    [0.90, 0.92, 0.88]
                } else {
                    let hf = 0.10 * (x as f32 * 0.65).sin() * (y as f32 * 0.45).cos();
                    [
                        (0.22 + 0.38 * u + hf).clamp(0.03, 0.88),
                        (0.26 + 0.34 * v - 0.6 * hf).clamp(0.03, 0.88),
                        (0.18 + 0.30 * (1.0 - u) + 0.5 * hf).clamp(0.03, 0.88),
                    ]
                };
                if with_defects && w > 8 && h > 8 {
                    if (x, y) == (5, 5) || (x, y) == (w / 2, h / 2) {
                        rgb = [0.99, 0.99, 0.99];
                    } else if (x, y) == (7, 9) || (x, y) == (w - 4, h - 4) {
                        rgb = [0.0, 0.0, 0.0];
                    }
                }
                rgb[c]
            },
            black,
            white,
        )
    }

    fn base_params(algo: DemosaicAlgorithm) -> DevelopParams {
        DevelopParams {
            algorithm: algo,
            black_level: [512.0, 516.0, 514.0, 520.0],
            white_level: [15800.0, 15850.0, 15820.0, 15780.0],
            as_shot_neutral: [0.58, 1.0, 0.72],
            clamp_output: false,
            ..DevelopParams::default()
        }
    }

    #[test]
    fn gpu_w2_demosaic_hot_pixel_guided_defringe_sigmoid_parity() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // 1. Rcd / Amaze / DualRcdAmaze across all 4 Bayer phases + tiny & odd dims.
        for algo in [
            DemosaicAlgorithm::Rcd,
            DemosaicAlgorithm::Amaze,
            DemosaicAlgorithm::DualRcdAmaze,
        ] {
            for pat in [
                CfaPattern::Rggb,
                CfaPattern::Grbg,
                CfaPattern::Gbrg,
                CfaPattern::Bggr,
            ] {
                let m = rich_mosaic(67, 53, pat, None, false);
                let p = base_params(algo);
                let cpu = develop_raw_pixels(&m, &p, &budget).unwrap();
                let out = develop_raw_wgpu(&gpu, &m, &p, &budget).unwrap();
                assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                assert_close(&out.pixels, &cpu, 2e-4, &format!("{algo:?}/{pat:?}/67x53"));
            }
            for (w, h) in [(1, 1), (1, 5), (5, 1), (2, 2), (3, 3)] {
                let m = rich_mosaic(w, h, CfaPattern::Rggb, None, false);
                let p = base_params(algo);
                let cpu = develop_raw_pixels(&m, &p, &budget).unwrap();
                let out = develop_raw_wgpu(&gpu, &m, &p, &budget).unwrap();
                assert_close(&out.pixels, &cpu, 2e-4, &format!("{algo:?}/{w}x{h}"));
            }
        }

        // 2. HotPixel across Bayer & X-Trans (standard + shifted), suppress_dead true/false.
        for (pat, xp, algo) in [
            (CfaPattern::Rggb, None, DemosaicAlgorithm::Bilinear),
            (CfaPattern::Grbg, None, DemosaicAlgorithm::Bilinear),
            (CfaPattern::Gbrg, None, DemosaicAlgorithm::Bilinear),
            (CfaPattern::Bggr, None, DemosaicAlgorithm::Bilinear),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD),
                DemosaicAlgorithm::XTransBilinear,
            ),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD.shifted(2, 3)),
                DemosaicAlgorithm::XTransBilinear,
            ),
        ] {
            for suppress_dead in [true, false] {
                let m = rich_mosaic(37, 29, pat, xp, true);
                let mut p = base_params(algo);
                p.smart_raw.hot_pixel = HotPixelParams {
                    threshold: 0.15,
                    strength: 0.7,
                    suppress_dead,
                };
                let cpu = develop_raw_pixels(&m, &p, &budget).unwrap();
                let out = develop_raw_wgpu(&gpu, &m, &p, &budget).unwrap();
                assert_close(
                    &out.pixels,
                    &cpu,
                    1e-4,
                    &format!("hot_pixel/{pat:?}/dead={suppress_dead}"),
                );
            }
        }

        // 3. Guided highlight recovery via both GpuGraph and GpuStage.
        let wb = [1.7f32, 1.0, 1.4];
        for (w, h) in [(1, 1), (4, 4), (67, 53)] {
            let mut src = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let u = x as f32 / w as f32;
                    let v = y as f32 / h as f32;
                    let r2 = (u - 0.5).powi(2) + (v - 0.5).powi(2);
                    let px = if w > 8 && r2 < 0.02 {
                        [wb[0], wb[1], wb[2], 1.0]
                    } else if w > 8 && r2 < 0.06 {
                        [1.25, wb[1], 0.85, 1.0]
                    } else {
                        [0.35 + 0.5 * u, 0.30 + 0.4 * v, 0.25 + 0.3 * (1.0 - u), 1.0]
                    };
                    src.push(px);
                }
            }
            for strength in [0.0, 0.65, 1.0] {
                let mut cpu = src.clone();
                recover_highlights_rgba_f32(
                    w,
                    h,
                    &mut cpu,
                    wb,
                    HighlightRecoveryParams {
                        mode: HighlightRecoveryMode::Guided,
                        threshold: 0.95,
                        strength,
                    },
                )
                .unwrap();
                let gp = GpuHighlightRecoverParams {
                    mode: GpuHighlightRecoveryMode::Guided,
                    threshold: 0.95,
                    strength,
                    wb_gains: wb,
                };
                let mut g = GpuGraph::new();
                g.highlight_recover(gp);
                let go = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
                assert_close(
                    &go.pixels,
                    &cpu,
                    2e-4,
                    &format!("guided_graph/{w}x{h}/s={strength}"),
                );

                let so = gpu
                    .execute_chain_rgba_f32(w, h, &src, &[GpuStage::HighlightRecover(gp)], &budget)
                    .unwrap();
                assert_close(
                    &so.data,
                    &cpu,
                    2e-4,
                    &format!("guided_stage/{w}x{h}/s={strength}"),
                );
            }
        }

        // 4. Defringe: manual CA, fringe-only, combined, passthrough, and auto_lateral_ca.
        let (cw, ch) = (128u32, 96u32);
        let cx = 0.5 * (cw - 1) as f32;
        let cy = 0.5 * (ch - 1) as f32;
        let ring = |fx: f32, fy: f32| {
            let r = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
            0.45 + 0.35 * (r * 0.45).sin()
        };
        let mut ca_src = Vec::with_capacity((cw * ch) as usize);
        for y in 0..ch {
            for x in 0..cw {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let mut px = [
                    ring(cx + dx * 0.997, cy + dy * 0.997),
                    ring(x as f32, y as f32),
                    ring(cx + dx * 1.0025, cy + dy * 1.0025),
                    1.0,
                ];
                if x == 30 && (20..70).contains(&y) {
                    px = [0.85, 0.15, 0.85, 1.0];
                } else if x == 31 && (20..70).contains(&y) {
                    px = [0.95, 0.95, 0.95, 1.0];
                }
                ca_src.push(px);
            }
        }
        for (label, dp) in [
            ("off", DefringeParams::default()),
            (
                "manual_ca",
                DefringeParams {
                    lateral_ca_red: 0.008,
                    lateral_ca_blue: -0.006,
                    ..DefringeParams::default()
                },
            ),
            (
                "fringe_only",
                DefringeParams {
                    strength: 0.8,
                    edge_threshold: 0.06,
                    ..DefringeParams::default()
                },
            ),
            (
                "manual_plus_fringe",
                DefringeParams {
                    strength: 0.75,
                    edge_threshold: 0.08,
                    lateral_ca_red: -0.004,
                    lateral_ca_blue: 0.005,
                    auto_lateral_ca: false,
                },
            ),
            (
                "auto_ca_plus_fringe",
                DefringeParams {
                    strength: 0.6,
                    edge_threshold: 0.08,
                    lateral_ca_red: 0.001,
                    lateral_ca_blue: -0.001,
                    auto_lateral_ca: true,
                },
            ),
        ] {
            let mut cpu = ca_src.clone();
            defringe_rgba_f32(cw, ch, &mut cpu, dp, &budget).unwrap();
            let mut g = GpuGraph::new();
            g.defringe(GpuDefringeParams {
                strength: dp.strength,
                edge_threshold: dp.edge_threshold,
                lateral_ca_red: dp.lateral_ca_red,
                lateral_ca_blue: dp.lateral_ca_blue,
                auto_lateral_ca: dp.auto_lateral_ca,
            });
            let go = gpu
                .run_graph_rgba_f32(cw, ch, &ca_src, &g, &budget)
                .unwrap();
            assert_close(&go.pixels, &cpu, 2e-4, &format!("defringe/{label}"));
        }

        // 5. ToneMapRolloffCurve::Sigmoid (global & local) parity.
        let (sw, sh) = (33u32, 25u32);
        let mut hdr = Vec::with_capacity((sw * sh) as usize);
        for y in 0..sh {
            for x in 0..sw {
                let t = (x as f32 / sw as f32) * 8.0;
                let s = y as f32 / sh as f32;
                hdr.push([t * (0.2 + s), t * 0.7, t * (1.2 - 0.8 * s), 1.0]);
            }
        }
        for shoulder in [0.0, 0.5, 1.0] {
            for chroma_preserve in [0.0, 0.5, 1.0] {
                let rp = ToneMapRolloffParams {
                    curve: ToneMapRolloffCurve::Sigmoid,
                    exposure_ev: 0.35,
                    white_point: 8.0,
                    shoulder,
                    chroma_preserve,
                };
                let mut cpu = hdr.clone();
                apply_tone_map_rolloff_rgba_f32(sw, sh, &mut cpu, rp).unwrap();
                let mut g = GpuGraph::new();
                g.tone_map_rolloff(rp).unwrap();
                let go = gpu.run_graph_rgba_f32(sw, sh, &hdr, &g, &budget).unwrap();
                assert_close(
                    &go.pixels,
                    &cpu,
                    2e-4,
                    &format!("sigmoid/sh={shoulder}/cp={chroma_preserve}"),
                );
            }
        }
        let lrp = LocalToneMapRolloffParams {
            rolloff: ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::Sigmoid,
                white_point: 8.0,
                shoulder: 0.6,
                chroma_preserve: 0.5,
                exposure_ev: 0.0,
            },
            radius: 4,
            edge_eps: 0.08,
            shadows: 0.35,
            highlights: -0.25,
            detail: 1.15,
        };
        let mut lcpu = hdr.clone();
        apply_local_tone_map_rolloff_rgba_f32(sw, sh, &mut lcpu, lrp, &budget).unwrap();
        let mut lg = GpuGraph::new();
        lg.local_tone_map_rolloff(lrp).unwrap();
        let lgo = gpu.run_graph_rgba_f32(sw, sh, &hdr, &lg, &budget).unwrap();
        assert_close(&lgo.pixels, &lcpu, 3e-4, "local_sigmoid");
    }

    #[test]
    fn gpu_w2_nan_inf_sanitization() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let (w, h) = (32u32, 24u32);
        let mut cfa = vec![0.4f32; (w * h) as usize];
        for (i, v) in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0e6,
            1.0e20,
            f32::MIN_POSITIVE,
        ]
        .into_iter()
        .enumerate()
        {
            cfa[i * 7] = v;
            cfa[(w * h) as usize - 1 - i * 5] = v;
        }
        for algo in [
            GpuBayerAlgorithm::Rcd,
            GpuBayerAlgorithm::Amaze,
            GpuBayerAlgorithm::DualRcdAmaze,
        ] {
            let mut g = GpuGraph::new();
            g.hot_pixel(GpuHotPixelParams {
                pattern: CfaPattern::Rggb,
                xtrans: None,
                threshold: 0.2,
                strength: 0.8,
                suppress_dead: true,
            });
            g.bayer_demosaic(GpuBayerDemosaicParams {
                pattern: CfaPattern::Rggb,
                algorithm: algo,
                wb_gains: [1.8, 1.0, 1.5],
            });
            g.highlight_recover(GpuHighlightRecoverParams {
                mode: GpuHighlightRecoveryMode::Guided,
                threshold: 0.95,
                strength: 1.0,
                wb_gains: [1.8, 1.0, 1.5],
            });
            g.defringe(GpuDefringeParams {
                strength: 0.8,
                edge_threshold: 0.05,
                lateral_ca_red: 0.005,
                lateral_ca_blue: -0.005,
                auto_lateral_ca: true,
            });
            let out = gpu.run_graph_bayer_f32(w, h, &cfa, &g, &budget).unwrap();
            assert!(
                out.pixels.iter().flatten().all(|v| v.is_finite()),
                "non-finite output in {algo:?}"
            );
            g.tone_map_rolloff(ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::Sigmoid,
                ..ToneMapRolloffParams::default()
            })
            .unwrap();
            let out_tm = gpu.run_graph_bayer_f32(w, h, &cfa, &g, &budget).unwrap();
            assert!(
                out_tm
                    .pixels
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "non-finite/unclamped sigmoid output in {algo:?}"
            );
        }

        // Direct NaN/Inf RGBA into Guided, Defringe (auto_ca), and Sigmoid.
        let mut rgba = vec![[0.5f32, 0.4, 0.3, 1.0]; (w * h) as usize];
        rgba[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        rgba[100] = [1.0e20, -1.0e6, f32::NAN, 1.0];
        rgba[250] = [f32::INFINITY, f32::INFINITY, f32::INFINITY, 1.0];
        let mut g = GpuGraph::new();
        g.highlight_recover(GpuHighlightRecoverParams {
            mode: GpuHighlightRecoveryMode::Guided,
            threshold: 0.9,
            strength: 1.0,
            wb_gains: [1.6, 1.0, 1.3],
        });
        g.defringe(GpuDefringeParams {
            strength: 1.0,
            edge_threshold: 0.05,
            lateral_ca_red: 0.01,
            lateral_ca_blue: -0.01,
            auto_lateral_ca: true,
        });
        let go = gpu.run_graph_rgba_f32(w, h, &rgba, &g, &budget).unwrap();
        assert!(
            go.pixels
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        );
    }

    #[test]
    fn gpu_2d_tiled_zero_seam_parity_bayer_xtrans_and_full_pipeline() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // Odd frame + odd inner tile edge (29) exercises non-even Bayer and non-mod-6 X-Trans phases.
        let (w, h) = (97u32, 73u32);
        for (pat, xp, algo) in [
            (CfaPattern::Rggb, None, DemosaicAlgorithm::Bilinear),
            (CfaPattern::Grbg, None, DemosaicAlgorithm::MalvarHeCutler),
            (CfaPattern::Gbrg, None, DemosaicAlgorithm::Rcd),
            (CfaPattern::Bggr, None, DemosaicAlgorithm::Amaze),
            (CfaPattern::Rggb, None, DemosaicAlgorithm::DualRcdAmaze),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD),
                DemosaicAlgorithm::XTransBilinear,
            ),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD.shifted(4, 2)),
                DemosaicAlgorithm::XTransBilinear,
            ),
        ] {
            let m = rich_mosaic(w, h, pat, xp, true);
            let mut p = base_params(algo);
            p.smart_raw.hot_pixel = HotPixelParams {
                threshold: 0.18,
                strength: 0.85,
                suppress_dead: true,
            };
            p.smart_raw.denoise = RawDenoiseParams {
                impulse_threshold: 0.3,
                green_equilibration: 0.25,
                luma_strength: 0.2,
                post_luma_strength: 0.2,
                chroma_strength: 0.3,
                detail_preserve: 0.5,
                chroma_balance: 0.0,
            };
            p.smart_raw.defringe = DefringeParams {
                strength: 0.7,
                edge_threshold: 0.08,
                lateral_ca_red: 0.008,
                lateral_ca_blue: -0.006,
                auto_lateral_ca: false,
            };
            p.smart_raw.tone_map = Some(RawToneMap::Rolloff(ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::Sigmoid,
                white_point: 4.0,
                shoulder: 0.55,
                ..ToneMapRolloffParams::default()
            }));
            let untiled = develop_raw_wgpu(&gpu, &m, &p, &budget).unwrap();
            let tiled = develop_raw_wgpu_tiled(
                &gpu,
                &m,
                &p,
                GpuTileConfig {
                    max_tile_edge: Some(29),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
            assert!(tiled.plan.tile_count >= 12, "{:?}", tiled.plan);
            assert!(!tiled.plan.has_guided_prepass);
            assert!(!tiled.plan.has_auto_ca_prepass);
            assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);
            assert!(
                tiled.telemetry.transfer.vram_peak_bytes <= tiled.plan.estimated_peak_vram_bytes,
                "peak {} > est {}",
                tiled.telemetry.transfer.vram_peak_bytes,
                tiled.plan.estimated_peak_vram_bytes
            );
            assert_eq!(
                tiled.telemetry.transfer.d2h_bytes,
                u64::from(w) * u64::from(h) * 16
            );
            assert_close(
                &tiled.pixels,
                &untiled.pixels,
                1e-6,
                &format!("tiled_vs_untiled/{algo:?}/{pat:?}"),
            );
            let cpu = develop_raw_pixels(&m, &p, &budget).unwrap();
            assert_close(
                &tiled.pixels,
                &cpu,
                5e-4,
                &format!("tiled_vs_cpu/{algo:?}/{pat:?}"),
            );
        }

        // Full combined pipeline with Guided pre-pass + auto_lateral_ca pre-pass + LocalRolloff(Sigmoid).
        let (fw, fh) = (131u32, 99u32);
        let fm = rich_mosaic(fw, fh, CfaPattern::Rggb, None, true);
        let mut fp = base_params(DemosaicAlgorithm::DualRcdAmaze);
        fp.clamp_output = true;
        fp.smart_raw.hot_pixel = HotPixelParams {
            threshold: 0.15,
            strength: 0.8,
            suppress_dead: true,
        };
        fp.smart_raw.highlight_recovery = HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Guided,
            threshold: 0.95,
            strength: 0.9,
        };
        fp.smart_raw.defringe = DefringeParams {
            strength: 0.65,
            edge_threshold: 0.08,
            lateral_ca_red: 0.004,
            lateral_ca_blue: -0.003,
            auto_lateral_ca: true,
        };
        fp.smart_raw.denoise = RawDenoiseParams {
            post_luma_strength: 0.15,
            chroma_strength: 0.25,
            ..RawDenoiseParams::default()
        };
        fp.smart_raw.tone_map = Some(RawToneMap::LocalRolloff(LocalToneMapRolloffParams {
            rolloff: ToneMapRolloffParams {
                curve: ToneMapRolloffCurve::Sigmoid,
                white_point: 4.0,
                shoulder: 0.5,
                chroma_preserve: 0.5,
                exposure_ev: 0.1,
            },
            radius: 3,
            edge_eps: 0.1,
            shadows: 0.2,
            highlights: -0.2,
            detail: 1.1,
        }));
        let f_untiled = develop_raw_wgpu(&gpu, &fm, &fp, &budget).unwrap();
        let f_cpu = develop_raw_pixels(&fm, &fp, &budget).unwrap();
        let mut streamed = vec![[0.0f32; 4]; (fw * fh) as usize];
        let mut seen_px = 0u64;
        let (plan, tel) = develop_raw_wgpu_tiled_stream(
            &gpu,
            &fm,
            &fp,
            GpuTileConfig {
                max_tile_edge: Some(32),
                ..GpuTileConfig::default()
            },
            &budget,
            |rect, tile| {
                seen_px += u64::from(rect.width) * u64::from(rect.height);
                for ry in 0..rect.height as usize {
                    let dy = rect.y as usize + ry;
                    let dx = rect.x as usize;
                    let rw = rect.width as usize;
                    streamed[dy * fw as usize + dx..dy * fw as usize + dx + rw]
                        .copy_from_slice(&tile[ry * rw..(ry + 1) * rw]);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen_px, u64::from(fw) * u64::from(fh));
        assert!(plan.has_guided_prepass && plan.has_auto_ca_prepass);
        assert!(plan.tile_count >= 16);
        assert_eq!(tel.transfer.vram_live_bytes, 0);
        assert!(tel.transfer.vram_peak_bytes <= plan.estimated_peak_vram_bytes);
        assert_eq!(
            tel.transfer.d2h_bytes,
            u64::from(fw) * u64::from(fh) * 16 + 48 * plan.tile_count
        );
        let seam_err = max_diff(&streamed, &f_untiled.pixels, "full_tiled_vs_untiled");
        assert!(
            seam_err <= 2e-5,
            "full_tiled_vs_untiled seam_err={seam_err:.3e}"
        );
        assert_close(&streamed, &f_cpu, 1e-3, "full_tiled_vs_cpu");

        // Single-tile fast path when frame fits all limits.
        let single =
            develop_raw_wgpu_tiled(&gpu, &fm, &fp, GpuTileConfig::default(), &budget).unwrap();
        assert!(single.plan.is_single_tile());
        assert_close(
            &single.pixels,
            &f_untiled.pixels,
            1e-6,
            "single_tile_fast_path",
        );

        // Burst HDR merge -> GPU 2D-tiled develop end-to-end.
        let m_s = rich_mosaic(64, 48, CfaPattern::Rggb, None, false);
        let bp = base_params(DemosaicAlgorithm::Rcd);
        let merged = merge_raw_burst(
            &[
                BurstFrame::from_params(&m_s, -1.0, &bp),
                BurstFrame::from_params(&m_s, 0.0, &bp),
            ],
            &BurstMergeOptions {
                reference_index: 1,
                ..BurstMergeOptions::default()
            },
            &budget,
        )
        .unwrap();
        let bg = build_smartraw_gpu_graph(CfaPattern::Rggb, None, &bp).unwrap();
        let b_gpu = gpu
            .run_graph_bayer_f32_tiled(
                (64, 48),
                &merged.samples,
                &bg,
                GpuTileConfig {
                    max_tile_edge: Some(23),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        let b_cpu = merged.develop_pixels(&bp, &budget).unwrap();
        assert_close(&b_gpu.pixels, &b_cpu, 2e-4, "burst_to_gpu_tiled");
    }

    #[test]
    fn gpu_2d_tiled_50mp_planning_and_validation_errors() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget {
            max_width: 16384,
            max_height: 16384,
            max_pixels: 120_000_000,
            ..ResourceBudget::default()
        };
        let mut p = base_params(DemosaicAlgorithm::DualRcdAmaze);
        p.smart_raw.hot_pixel = HotPixelParams {
            threshold: 0.15,
            strength: 1.0,
            suppress_dead: true,
        };
        p.smart_raw.highlight_recovery = HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Guided,
            threshold: 0.95,
            strength: 1.0,
        };
        p.smart_raw.defringe = DefringeParams {
            strength: 0.5,
            lateral_ca_red: 0.002,
            lateral_ca_blue: -0.002,
            auto_lateral_ca: true,
            ..DefringeParams::default()
        };
        p.smart_raw.tone_map = Some(RawToneMap::Rolloff(ToneMapRolloffParams {
            curve: ToneMapRolloffCurve::Sigmoid,
            ..ToneMapRolloffParams::default()
        }));
        let graph = build_smartraw_gpu_graph(CfaPattern::Rggb, None, &p).unwrap();

        // 51.1 MP fuji_gfx50s (8256x6192) under 2048 padded cap and 128 MiB VRAM cap.
        let vram_cap = 128 * 1024 * 1024;
        let plan_50 = gpu
            .plan_tiled_graph(
                8256,
                6192,
                &graph,
                GpuTileConfig {
                    max_tile_edge: None,
                    max_padded_edge: Some(2048),
                    max_tile_vram_bytes: Some(vram_cap),
                },
                &budget,
            )
            .unwrap();
        assert!(plan_50.max_padded_w <= 2048 && plan_50.max_padded_h <= 2048);
        assert!(plan_50.max_padded_w <= gpu.max_texture_dimension_2d());
        assert!(plan_50.estimated_peak_vram_bytes <= vram_cap);
        assert!(plan_50.has_guided_prepass && plan_50.has_auto_ca_prepass);
        assert!(plan_50.tile_count > 16);

        // 102 MP (11648x8736) via HAL-derived TuningProfile config.
        let gcaps = gpu_capabilities_from_adapter(gpu.adapter_info());
        let mut tcaps = TargetCapabilities::detect();
        tcaps.gpu = Some(gcaps);
        let prof = TuningProfile::for_capabilities(&tcaps);
        let hal_cfg =
            gpu_tile_config_from_profile(&prof, Some(&gcaps), Some(gpu.max_texture_dimension_2d()));
        let plan_102 = gpu
            .plan_tiled_graph(11648, 8736, &graph, hal_cfg, &budget)
            .unwrap();
        assert!(plan_102.max_padded_w <= gpu.max_texture_dimension_2d());
        assert!(plan_102.estimated_peak_vram_bytes <= budget.max_live_bytes);

        // Tight ResourceBudget & invalid config errors.
        let tight = ResourceBudget {
            max_live_bytes: 4096,
            max_total_bytes: 4096,
            ..budget.clone()
        };
        assert!(matches!(
            gpu.plan_tiled_graph(8256, 6192, &graph, GpuTileConfig::default(), &tight),
            Err(ImgError::BudgetExceeded { .. })
        ));
        assert!(
            gpu.plan_tiled_graph(
                64,
                64,
                &graph,
                GpuTileConfig {
                    max_tile_edge: Some(0),
                    ..GpuTileConfig::default()
                },
                &budget
            )
            .is_err()
        );
        assert!(
            gpu.plan_tiled_graph(
                64,
                64,
                &graph,
                GpuTileConfig {
                    max_tile_edge: Some(3),
                    ..GpuTileConfig::default()
                },
                &budget
            )
            .is_err()
        );

        // Unsupported ops & ordering constraints.
        let mut g_res = graph.clone();
        g_res.resample(32, 32, ResampleFilter::Bilinear, libimg::BorderMode::Clamp);
        assert!(matches!(
            gpu.plan_tiled_graph(64, 64, &g_res, GpuTileConfig::default(), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let mut g_mip = graph.clone();
        g_mip.mipmap_2x2();
        assert!(matches!(
            gpu.plan_tiled_graph(64, 64, &g_mip, GpuTileConfig::default(), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let mut g_mask = graph.clone();
        g_mask.masked_lerp(Mask::new_full((64, 64), libimg::AlphaPrecision::U8, &budget).unwrap());
        assert!(matches!(
            gpu.plan_tiled_graph(64, 64, &g_mask, GpuTileConfig::default(), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let mut g_two = graph.clone();
        g_two.highlight_recover(GpuHighlightRecoverParams {
            mode: GpuHighlightRecoveryMode::Guided,
            threshold: 0.9,
            strength: 0.5,
            wb_gains: [1.0, 1.0, 1.0],
        });
        assert!(matches!(
            gpu.plan_tiled_graph(64, 64, &g_two, GpuTileConfig::default(), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let mut g_ord = GpuGraph::new();
        g_ord.bayer_demosaic(GpuBayerDemosaicParams {
            pattern: CfaPattern::Rggb,
            algorithm: GpuBayerAlgorithm::Bilinear,
            wb_gains: [1.0, 1.0, 1.0],
        });
        g_ord.defringe(GpuDefringeParams {
            auto_lateral_ca: true,
            ..GpuDefringeParams::default()
        });
        g_ord.highlight_recover(GpuHighlightRecoverParams {
            mode: GpuHighlightRecoveryMode::Guided,
            threshold: 0.9,
            strength: 0.5,
            wb_gains: [1.0, 1.0, 1.0],
        });
        assert!(matches!(
            gpu.plan_tiled_graph(64, 64, &g_ord, GpuTileConfig::default(), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // Tiny 1x1 / 1x5 tiled, runtime max_tile_vram_bytes + equal live/total budget,
        // and X-Trans tiled with Guided + auto_lateral_ca pre-passes.
        for (tw, th) in [(1, 1), (1, 5), (5, 1)] {
            let tm = rich_mosaic(tw, th, CfaPattern::Rggb, None, false);
            let tp = base_params(DemosaicAlgorithm::DualRcdAmaze);
            let to = develop_raw_wgpu_tiled(
                &gpu,
                &tm,
                &tp,
                GpuTileConfig {
                    max_tile_edge: Some(2),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
            let tc = develop_raw_pixels(&tm, &tp, &budget).unwrap();
            assert_close(&to.pixels, &tc, 1e-5, &format!("tiny_tiled/{tw}x{th}"));
        }
        let eq_cap = 256 * 1024u64;
        let eq_budget = ResourceBudget {
            max_live_bytes: eq_cap,
            max_total_bytes: eq_cap,
            ..budget.clone()
        };
        let sm = rich_mosaic(96, 80, CfaPattern::Rggb, None, false);
        let sp = base_params(DemosaicAlgorithm::Rcd);
        let (sp_plan, sp_tel) = develop_raw_wgpu_tiled_stream(
            &gpu,
            &sm,
            &sp,
            GpuTileConfig {
                max_tile_vram_bytes: Some(192 * 1024),
                ..GpuTileConfig::default()
            },
            &eq_budget,
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(sp_plan.tile_count > 1);
        assert!(sp_tel.transfer.vram_peak_bytes <= 192 * 1024);
        assert_eq!(sp_tel.transfer.vram_live_bytes, 0);

        let xm = rich_mosaic(
            79,
            61,
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD.shifted(5, 1)),
            true,
        );
        let mut xp = p.clone();
        xp.algorithm = DemosaicAlgorithm::XTransBilinear;
        let xu = develop_raw_wgpu(&gpu, &xm, &xp, &budget).unwrap();
        let xt = develop_raw_wgpu_tiled(
            &gpu,
            &xm,
            &xp,
            GpuTileConfig {
                max_tile_edge: Some(28),
                ..GpuTileConfig::default()
            },
            &budget,
        )
        .unwrap();
        assert!(xt.plan.has_guided_prepass && xt.plan.has_auto_ca_prepass);
        assert_close(&xt.pixels, &xu.pixels, 2e-5, "xtrans_guided_autoca_tiled");

        // Parameter validation for GpuHotPixelParams & GpuDefringeParams.
        assert!(
            GpuHotPixelParams {
                xtrans: Some(libimg::GpuXTransPattern::STANDARD),
                ..GpuHotPixelParams::new(CfaPattern::Rggb)
            }
            .validate()
            .is_err()
        );
        assert!(
            GpuHotPixelParams {
                threshold: f32::NAN,
                ..GpuHotPixelParams::new(CfaPattern::Rggb)
            }
            .validate()
            .is_err()
        );
        assert!(
            GpuDefringeParams {
                lateral_ca_red: 0.021,
                ..GpuDefringeParams::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            GpuDefringeParams {
                strength: -0.1,
                ..GpuDefringeParams::default()
            }
            .validate()
            .is_err()
        );
    }
}
