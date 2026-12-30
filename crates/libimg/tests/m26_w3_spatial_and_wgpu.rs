#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use libimg::{
    BandpassDetail, BilateralFilter, CpuBackend, GuidedFilter, HighPass, ImgContext,
    LinearGradientMask, MaskSpec, MaskTileSummary, MedianFilter, MotionBlur, RadialBlur,
    RadialGradientMask, ResourceBudget, SpatialFx, SpatialFxOptions, TileMaskCoverage, UnsharpMask,
};

fn make_rgba(w: u32, h: u32, mut rng: u64) -> Vec<[f32; 4]> {
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        ((rng >> 40) as f32) / ((1u32 << 24) as f32)
    };
    let n = (w as usize) * (h as usize);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if i == 0 {
            out.push([f32::NAN, f32::INFINITY, -0.0, 0.42]);
        } else if i == 1 {
            out.push([f32::NEG_INFINITY, 1.0e9, -1.0e9, 0.91]);
        } else {
            out.push([next(), next(), next(), next()]);
        }
    }
    out
}

fn assert_bits_eq(a: &[[f32; 4]], b: &[[f32; 4]], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len");
    for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        for c in 0..4 {
            assert_eq!(
                pa[c].to_bits(),
                pb[c].to_bits(),
                "{ctx}: px {i} ch {c}: {:#010x} != {:#010x}",
                pa[c].to_bits(),
                pb[c].to_bits()
            );
        }
    }
}

#[test]
fn facade_spatial_fx_safe_vs_simd_bit_exact_and_eval_mask_row_parity() {
    let budget = ResourceBudget::default();
    let (w, h) = (530u32, 270u32);
    let src = make_rgba(w, h, 0x7583_cafe);
    let ctx_safe = ImgContext::default_context().unwrap();
    let ctx_simd = ImgContext::default_context()
        .unwrap()
        .with_simd_enabled(true);

    let fxs = [
        SpatialFx::Guided(GuidedFilter {
            radius: 3,
            eps: 0.01,
            detail_gain: 0.5,
        }),
        SpatialFx::Bilateral(BilateralFilter {
            radius: 2,
            sigma_spatial: 1.5,
            sigma_range: 0.2,
        }),
        SpatialFx::Bandpass(BandpassDetail::three_band(1.0, 2.5, 4.0, 1.5, 0.7, 1.2)),
        SpatialFx::UnsharpMask(UnsharpMask {
            radius: 2.0,
            amount: 1.4,
            threshold: 0.03,
        }),
        SpatialFx::HighPass(HighPass {
            radius: 2.5,
            contrast: 1.25,
        }),
        SpatialFx::Median(MedianFilter { radius: 1 }),
        SpatialFx::Median(MedianFilter { radius: 2 }),
        SpatialFx::MotionBlur(MotionBlur {
            angle_rad: 0.4,
            distance: 6.0,
        }),
        SpatialFx::RadialBlur(RadialBlur {
            center: [0.5, 0.5],
            zoom: 0.2,
            spin_rad: 0.1,
            steps: 5,
        }),
    ];

    for fx in fxs {
        let (safe_out, _) = ctx_safe
            .apply_spatial_fx_rgba_f32((w, h), &src, fx, SpatialFxOptions::sequential(), &budget)
            .unwrap();
        let (simd_out, _) = ctx_simd
            .apply_spatial_fx_rgba_f32(
                (w, h),
                &src,
                fx,
                SpatialFxOptions::parallel(Some(4)),
                &budget,
            )
            .unwrap();
        assert_bits_eq(&simd_out, &safe_out, &format!("safe vs simd {fx:?}"));
    }

    // Sparse _into parity via ImgContext.
    let summary = MaskTileSummary::from_tiles(
        w,
        h,
        vec![
            TileMaskCoverage::Empty,
            TileMaskCoverage::Partial,
            TileMaskCoverage::Empty,
            TileMaskCoverage::Uniform(0.5),
            TileMaskCoverage::Empty,
            TileMaskCoverage::Partial,
        ],
        &budget,
    )
    .unwrap();
    let sentinel = [-55.0f32; 4];
    let mut a = vec![sentinel; src.len()];
    let mut b = vec![sentinel; src.len()];
    let fx = SpatialFx::UnsharpMask(UnsharpMask {
        radius: 3.0,
        amount: 1.5,
        threshold: 0.0,
    });
    let sa = ctx_safe
        .apply_spatial_fx_rgba_f32_into(
            (w, h),
            &src,
            &mut a,
            fx,
            SpatialFxOptions::sequential().with_mask_summary(&summary),
            &budget,
        )
        .unwrap();
    let sb = ctx_simd
        .apply_spatial_fx_rgba_f32_into(
            (w, h),
            &src,
            &mut b,
            fx,
            SpatialFxOptions::parallel(Some(4)).with_mask_summary(&summary),
            &budget,
        )
        .unwrap();
    assert_eq!((sa.active_tiles(), sa.empty_tiles), (3, 3));
    assert_eq!((sb.active_tiles(), sb.empty_tiles), (3, 3));
    assert_bits_eq(&a, &b, "sparse _into");
    assert_eq!(a[0], sentinel);

    // W2 P3: CpuBackend::eval_mask_row_f32 rejects mismatched Some(rgba) on
    // Linear & Radial masks (both safe and SIMD backends).
    let lin = MaskSpec::Linear(LinearGradientMask {
        start: [0.0, 0.0],
        end: [8.0, 0.0],
        ..LinearGradientMask::default()
    })
    .prepare()
    .unwrap();
    let rad = MaskSpec::Radial(RadialGradientMask {
        center: [4.0, 0.0],
        radii: [4.0, 4.0],
        ..RadialGradientMask::default()
    })
    .prepare()
    .unwrap();
    let short = vec![[0.0f32; 4]; 5];
    let ok = vec![[0.0f32; 4]; 8];
    for be in [CpuBackend::new(), CpuBackend::new_simd()] {
        for m in [lin, rad] {
            let mut out = vec![0.0f32; 8];
            assert!(
                be.eval_mask_row_f32(&m, 0, 0, Some(&short), &mut out)
                    .is_err()
            );
            be.eval_mask_row_f32(&m, 0, 0, Some(&ok), &mut out).unwrap();
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn facade_m26_wgpu_reexports_smoke() {
    use libimg::{
        BatchDoubleBuffer, BatchGpuOp, BatchMode, GpuBlendMask, GpuBlendMaskRequest,
        GpuMaskImageSource, GpuPointwiseGradeParams, GpuSpatialFx, PointwiseGradeChain,
        WgpuBackend,
    };

    let budget = ResourceBudget::default();
    let gpu = WgpuBackend::new().expect("wgpu backend");
    let params = GpuPointwiseGradeParams::from_chain(&PointwiseGradeChain::new(), &budget).unwrap();
    assert!(params.is_identity());
    let src = [[0.25f32, 0.5, 0.75, 1.0]; 4];
    let b = gpu
        .apply_blend_mask_rgba_f32(
            (2, 2),
            &src,
            &src,
            &GpuBlendMaskRequest {
                mask: GpuBlendMask::None,
                ..GpuBlendMaskRequest::default()
            },
            &budget,
        )
        .unwrap();
    assert_eq!(b.output.telemetry.transfer.vram_live_bytes, 0);
    let _ = GpuMaskImageSource::Dst;
    let mut batch = BatchDoubleBuffer::new(&gpu, 2, 2, &budget).unwrap();
    let rep = batch
        .run_op(
            &gpu,
            2,
            BatchGpuOp::SpatialFx(GpuSpatialFx::HighPass(HighPass::default())),
            BatchMode::Overlapped,
            &budget,
            (
                |_, dst| {
                    dst.copy_from_slice(&src);
                    Ok(())
                },
                |_, _| Ok(()),
            ),
        )
        .unwrap();
    assert_eq!(rep.frames_processed, 2);
    assert_eq!(batch.into_stats().vram_live_bytes, 0);
}
