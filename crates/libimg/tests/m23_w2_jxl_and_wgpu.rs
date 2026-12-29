//! M23 Wave 2 integration tests:
//! - `SoftProofTransform::export_program` deduplication, version, and budget guards.
//! - (Under `--features wgpu`) Lavapipe/GPU CPU↔GPU parity, `NaN`/`Inf` sanitization,
//!   bounded VRAM, and zero-seam 2D-tiled execution for:
//!   1. 1D/3D Adobe `.cube` LUT (`cube_lut`, tetrahedral & trilinear, `LinearSrgb`/`Srgb`),
//!   2. Exact ICC v2/v4 soft-proofing (`icc_softproof`, RGB/Gray/CMYK `mft1`/`mft2`
//!      `v2_lab` + `B2A1` `proof_inv_rel`, `mAB`/`mBA` v4, BPC, paper-white,
//!      PQ/HLG/gamma/`para` type-2 steep knees, premultiplied alpha, OOG overlay,
//!      mask & per-pixel `ΔE*ab`),
//!   3. `var<workgroup>`-tiled separable `sharpen` (`OutputLuma`, `UnsharpMask`,
//!      `Clarity`, `r <= 20` shared-memory & `r > 20` direct fallback, `tile_edge < halo`,
//!      chained `RgbaF32` and `BayerF32` tiled graphs).

#![cfg(not(target_arch = "wasm32"))]

use libimg::{
    ColorProfile, ImgError, MAX_SOFTPROOF_PROGRAM_BYTES, ResourceBudget, SOFTPROOF_PROGRAM_VERSION,
    SOFTPROOF_STAGE_NONE, SoftProofOptions, SoftProofTransform,
};

#[test]
fn softproof_program_export_version_dedup_and_budget() {
    let budget = ResourceBudget::default();
    let srgb = ColorProfile::srgb();
    let p3 = ColorProfile::display_p3();
    let tf = SoftProofTransform::new(&p3, &srgb, &srgb, SoftProofOptions::default(), &budget)
        .expect("compile softproof");
    let prog = tf.export_program(&budget).expect("export program");
    assert_eq!(
        prog.words().first().copied(),
        Some(SOFTPROOF_PROGRAM_VERSION)
    );
    assert_eq!(prog.byte_len(), prog.words().len() * 4);
    assert!((prog.byte_len() as u64) <= MAX_SOFTPROOF_PROGRAM_BYTES);
    assert_eq!(prog.stage_offsets()[3], SOFTPROOF_STAGE_NONE);
    assert!(!prog.disp_is_gray());
    assert_eq!(prog.src_black_point_y(), tf.src_black_point_y());
    assert_eq!(prog.proof_black_point_y(), tf.proof_black_point_y());
    assert_eq!(prog.options(), SoftProofOptions::default());

    // Explicit deduplication check: each active RgbMatrix stage (0, 1, 2, 4)
    // stores 3 curve descriptor offsets at `stage + 14..17` (count at `+26`),
    // and each curve descriptor stores `[kind, fb_kind, data_off, len, ...]`.
    // Shared R/G/B TRCs must reuse the same curve payload (and descriptor for
    // uniform LUTs), keeping the exported stream strictly smaller than the
    // un-deduplicated sum of referenced curve tables.
    let words = prog.words();
    let mut undedup_curve_words = 0usize;
    let mut unique_payloads = std::collections::BTreeSet::new();
    for &si in &[0usize, 1, 2, 4] {
        let so = prog.stage_offsets()[si] as usize;
        assert_eq!(words[so + 26], 3, "stage {si} curve count");
        let [cr, cg, cb] = [words[so + 14], words[so + 15], words[so + 16]];
        assert_ne!(cr, 0, "stage {si} expected non-identity sRGB TRC");
        let (dr, lr) = (words[cr as usize + 2], words[cr as usize + 3] as usize);
        let (dg, lg) = (words[cg as usize + 2], words[cg as usize + 3] as usize);
        let (db, lb) = (words[cb as usize + 2], words[cb as usize + 3] as usize);
        assert_eq!((dr, lr), (dg, lg), "stage {si} R/G TRC payload dedup");
        assert_eq!((dr, lr), (db, lb), "stage {si} R/B TRC payload dedup");
        if words[cr as usize] == 1 {
            assert_eq!((cr, cg), (cg, cb), "stage {si} uniform TRC desc dedup");
        }
        assert!(lr > 0, "stage {si} curve table non-empty");
        unique_payloads.insert((dr, lr));
        undedup_curve_words += lr * 3;
    }
    assert!(
        unique_payloads.len() <= 4,
        "expected <= 4 unique TRC payloads across 12 channel refs, got {}",
        unique_payloads.len()
    );
    assert!(
        words.len() < undedup_curve_words,
        "expected deduplicated program ({} words) < un-deduplicated curve tables ({undedup_curve_words} words)",
        words.len()
    );

    // Exact-byte budget succeeds; 1 byte below fails closed with BudgetExceeded.
    let mut exact = budget.clone();
    exact.max_live_bytes = prog.byte_len() as u64;
    let prog2 = tf.export_program(&exact).expect("exact budget export");
    assert_eq!(prog2, prog);

    let mut tight = budget.clone();
    tight.max_live_bytes = (prog.byte_len() as u64) - 1;
    assert!(matches!(
        tf.export_program(&tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

#[cfg(feature = "wgpu")]
mod wgpu_tests {
    use std::sync::Arc;

    use libimg::ir::{AlphaPrecision, ImageViewF32, ImageViewF32Mut, Mask, StencilMode, unsharp};
    use libimg::ops::spatial::{gaussian_kernel_1d, resolve_border_coord};
    use libimg::wgpu::{
        GpuBayerAlgorithm, GpuBayerDemosaicParams, GpuGraph, GpuImageFormat, WgpuBackend,
    };
    use libimg::{
        BorderMode, CfaPattern, Cicp, ClutInterpolation, ColorProfile, CubeLut, GpuCubeLutParams,
        GpuSharpenMode, GpuSharpenParams, GpuSoftProofParams, GpuTileConfig, LutApplyOptions,
        LutColorSpace, MAX_GPU_SHARPEN_AMOUNT, MAX_GPU_SHARPEN_SIGMA, OutputSharpenOptions,
        PrintMedia, RenderingIntent, ResourceBudget, SOFTPROOF_STAGE_NONE, SharpenAmount,
        SoftProofOptions, SoftProofTransform, sharpen_for_output_rgba_f32,
    };

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn make_rgba(w: u32, h: u32, mut seed: u64) -> Vec<[f32; 4]> {
        (0..(w * h) as usize)
            .map(|i| {
                let x = (i as u32 % w) as f32 / w.max(1) as f32;
                let y = (i as u32 / w) as f32 / h.max(1) as f32;
                let r = (0.55 * lcg(&mut seed) + 0.45 * x).clamp(0.0, 1.0);
                let g = (0.55 * lcg(&mut seed) + 0.45 * y).clamp(0.0, 1.0);
                let b = (0.7 * lcg(&mut seed) + 0.3 * (1.0 - x)).clamp(0.0, 1.0);
                let a = lcg(&mut seed);
                [r, g, b, a]
            })
            .collect()
    }

    fn assert_rgba_close(got: &[[f32; 4]], exp: &[[f32; 4]], tol: f32, label: &str) {
        assert_eq!(got.len(), exp.len(), "{label}: len");
        let mut max_err = 0.0f32;
        let mut worst = 0usize;
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            for c in 0..4 {
                let d = (g[c] - e[c]).abs();
                if !d.is_finite() || d > max_err {
                    max_err = d;
                    worst = i;
                }
            }
        }
        assert!(
            max_err.is_finite() && max_err <= tol,
            "{label}: max_err={max_err} > {tol} at px {worst}: got={:?} exp={:?}",
            got[worst],
            exp[worst]
        );
    }

    fn assert_rgba_bit_eq(a: &[[f32; 4]], b: &[[f32; 4]], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: len");
        for (i, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
            for c in 0..4 {
                assert_eq!(
                    pa[c].to_bits(),
                    pb[c].to_bits(),
                    "{label}: tile seam at px {i} ch {c}: {pa:?} vs {pb:?}"
                );
            }
        }
    }

    fn s15f16(v: f64) -> [u8; 4] {
        ((v * 65536.0).round() as i32).to_be_bytes()
    }

    fn xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
        let mut b = Vec::with_capacity(20);
        b.extend_from_slice(b"XYZ \0\0\0\0");
        b.extend_from_slice(&s15f16(x));
        b.extend_from_slice(&s15f16(y));
        b.extend_from_slice(&s15f16(z));
        b
    }

    fn curv_tag(entries: &[u16]) -> Vec<u8> {
        let mut b = Vec::with_capacity(12 + entries.len() * 2);
        b.extend_from_slice(b"curv\0\0\0\0");
        b.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for &e in entries {
            b.extend_from_slice(&e.to_be_bytes());
        }
        b
    }

    fn para_tag(func_type: u16, params: &[f64]) -> Vec<u8> {
        let mut b = Vec::with_capacity(12 + params.len() * 4);
        b.extend_from_slice(b"para\0\0\0\0");
        b.extend_from_slice(&func_type.to_be_bytes());
        b.extend_from_slice(&[0, 0]);
        for &p in params {
            b.extend_from_slice(&s15f16(p));
        }
        b
    }

    fn build_icc(
        ver: [u8; 4],
        class: &[u8; 4],
        space: &[u8; 4],
        pcs: &[u8; 4],
        tags: &[(&[u8; 4], Vec<u8>)],
    ) -> Vec<u8> {
        let table_len = 4 + tags.len() * 12;
        let mut off = 128 + table_len;
        let mut table = Vec::with_capacity(table_len);
        table.extend_from_slice(&(tags.len() as u32).to_be_bytes());
        let mut body = Vec::new();
        for (sig, payload) in tags {
            table.extend_from_slice(*sig);
            table.extend_from_slice(&(off as u32).to_be_bytes());
            table.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            body.extend_from_slice(payload);
            let pad = (4 - (payload.len() % 4)) % 4;
            body.resize(body.len() + pad, 0);
            off += payload.len() + pad;
        }
        let total = 128 + table.len() + body.len();
        let mut hdr = vec![0u8; 128];
        hdr[0..4].copy_from_slice(&(total as u32).to_be_bytes());
        hdr[8..12].copy_from_slice(&ver);
        hdr[12..16].copy_from_slice(class);
        hdr[16..20].copy_from_slice(space);
        hdr[20..24].copy_from_slice(pcs);
        hdr[36..40].copy_from_slice(b"acsp");
        hdr[68..72].copy_from_slice(&s15f16(0.9642));
        hdr[72..76].copy_from_slice(&s15f16(1.0));
        hdr[76..80].copy_from_slice(&s15f16(0.8249));
        hdr.extend_from_slice(&table);
        hdr.extend_from_slice(&body);
        hdr
    }

    fn build_mft1_tag(in_ch: u8, out_ch: u8, grid: u8, clut: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"mft1\0\0\0\0");
        b.extend_from_slice(&[in_ch, out_ch, grid, 0]);
        for r in 0..3 {
            for c in 0..3 {
                b.extend_from_slice(&s15f16(if r == c { 1.0 } else { 0.0 }));
            }
        }
        for _ in 0..in_ch {
            for i in 0..=255u8 {
                b.push(i);
            }
        }
        b.extend_from_slice(clut);
        for _ in 0..out_ch {
            for i in 0..=255u8 {
                b.push(i);
            }
        }
        b
    }

    fn build_mft2_tag(in_ch: u8, out_ch: u8, grid: u8, clut: &[u16]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"mft2\0\0\0\0");
        b.extend_from_slice(&[in_ch, out_ch, grid, 0]);
        for r in 0..3 {
            for c in 0..3 {
                b.extend_from_slice(&s15f16(if r == c { 1.0 } else { 0.0 }));
            }
        }
        let in_n = 3u16;
        let out_n = 3u16;
        b.extend_from_slice(&in_n.to_be_bytes());
        b.extend_from_slice(&out_n.to_be_bytes());
        // Slightly non-identity 1D curves to exercise TableU16 export.
        for _ in 0..in_ch {
            for v in [0u16, 30_000, 65_535] {
                b.extend_from_slice(&v.to_be_bytes());
            }
        }
        for &v in clut {
            b.extend_from_slice(&v.to_be_bytes());
        }
        for _ in 0..out_ch {
            for v in [0u16, 34_000, 65_535] {
                b.extend_from_slice(&v.to_be_bytes());
            }
        }
        b
    }

    fn build_mab_or_mba_rgb(
        sig: &[u8; 4],
        mat_diag: [f64; 3],
        bias: [f64; 3],
        scale: f64,
    ) -> Vec<u8> {
        let pad4 = |v: &mut Vec<u8>| {
            let p = (4 - (v.len() % 4)) % 4;
            v.resize(v.len() + p, 0);
        };
        let mut buf = vec![0u8; 32];
        buf[0..4].copy_from_slice(sig);
        buf[8] = 3;
        buf[9] = 3;

        let b_off = buf.len() as u32;
        for _ in 0..3 {
            buf.extend_from_slice(&curv_tag(&[0, 31_000, 65_535]));
            pad4(&mut buf);
        }
        let mat_off = buf.len() as u32;
        for (r, &d) in mat_diag.iter().enumerate() {
            for c in 0..3 {
                buf.extend_from_slice(&s15f16(if r == c { d } else { 0.02 }));
            }
        }
        for &bv in &bias {
            buf.extend_from_slice(&s15f16(bv));
        }
        let m_off = buf.len() as u32;
        for _ in 0..3 {
            buf.extend_from_slice(&curv_tag(&[0, 35_000, 65_535]));
            pad4(&mut buf);
        }
        let clut_off = buf.len() as u32;
        let mut chdr = [0u8; 20];
        chdr[0] = 2;
        chdr[1] = 2;
        chdr[2] = 2;
        chdr[16] = 2; // 16-bit precision
        buf.extend_from_slice(&chdr);
        for ix in 0..2u16 {
            for iy in 0..2u16 {
                for iz in 0..2u16 {
                    for v in [ix, iy, iz] {
                        let q = ((f64::from(v) * scale).clamp(0.0, 1.0) * 65535.0).round() as u16;
                        buf.extend_from_slice(&q.to_be_bytes());
                    }
                }
            }
        }
        pad4(&mut buf);
        let a_off = buf.len() as u32;
        for _ in 0..3 {
            buf.extend_from_slice(&curv_tag(&[0, 29_000, 65_535]));
            pad4(&mut buf);
        }
        buf[12..16].copy_from_slice(&b_off.to_be_bytes());
        buf[16..20].copy_from_slice(&mat_off.to_be_bytes());
        buf[20..24].copy_from_slice(&m_off.to_be_bytes());
        buf[24..28].copy_from_slice(&clut_off.to_be_bytes());
        buf[28..32].copy_from_slice(&a_off.to_be_bytes());
        buf
    }

    #[test]
    fn gpu_cube_lut_1d_3d_parity_edges_and_tiled_zero_seam() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // 1. Parsed 3D .cube with non-unit domain.
        let cube_txt = "\
TITLE \"Warm Film\"\n\
DOMAIN_MIN -0.25 0.0 -0.1\n\
DOMAIN_MAX 1.75 1.5 2.0\n\
LUT_3D_SIZE 2\n\
0.02 0.01 0.04\n\
1.10 0.12 0.05\n\
0.08 0.95 0.15\n\
1.05 0.98 0.22\n\
0.04 0.18 0.92\n\
0.88 0.24 1.02\n\
0.19 0.89 0.96\n\
1.20 1.08 0.97\n";
        let parsed = Arc::new(CubeLut::parse(cube_txt.as_bytes(), &budget).unwrap());

        // 2. Non-linear 5^3 and 17^3 3D LUTs (all 6 simplices differ from trilinear) + 1D LUT.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let make_3d = |n: usize, s: &mut u64| {
            let entries: Vec<[f32; 3]> = (0..n * n * n)
                .map(|_| [lcg(s) * 1.3 - 0.1, lcg(s) * 1.2, lcg(s) * 1.4 - 0.05])
                .collect();
            Arc::new(CubeLut::from_3d(n, [0.0; 3], [1.0; 3], entries, &budget).unwrap())
        };
        let lut5 = make_3d(5, &mut seed);
        let lut17 = make_3d(17, &mut seed);
        let entries_1d: Vec<[f32; 3]> = (0..13)
            .map(|i| {
                let t = i as f32 / 12.0;
                [t * t, t.sqrt(), (1.0 - 0.7 * t) * t + 0.05]
            })
            .collect();
        let lut1d = Arc::new(
            CubeLut::from_1d(13, [-0.5, 0.0, 0.1], [2.5, 1.0, 1.5], entries_1d, &budget).unwrap(),
        );

        let (w, h) = (73u32, 53u32);
        let mut src = make_rgba(w, h, 42);
        // Inject all 6 simplex orderings, diagonal ties, out-of-domain, HDR, and NaN/Inf.
        let specials = [
            [0.8, 0.5, 0.2, 0.1],
            [0.8, 0.2, 0.5, 0.2],
            [0.5, 0.2, 0.8, 0.3],
            [0.5, 0.8, 0.2, 0.4],
            [0.2, 0.8, 0.5, 0.5],
            [0.2, 0.5, 0.8, 0.6],
            [0.5, 0.5, 0.5, 0.7],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [-1.5, 2.5, 0.3, 0.9],
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.42],
            [1.4, f32::NAN, -0.2, 0.88],
        ];
        src[..specials.len()].copy_from_slice(&specials);

        let mut tetra_sample = Vec::new();
        let mut trilin_sample = Vec::new();
        for (name, lut) in [
            ("parsed2", &parsed),
            ("lut5", &lut5),
            ("lut17", &lut17),
            ("lut1d", &lut1d),
        ] {
            for interp in [ClutInterpolation::Tetrahedral, ClutInterpolation::Trilinear] {
                for cs in [LutColorSpace::LinearSrgb, LutColorSpace::Srgb] {
                    for strength in [0.0f32, 0.37, 1.0] {
                        let opts = LutApplyOptions {
                            interpolation: interp,
                            color_space: cs,
                            strength,
                        };
                        let mut cpu = src.clone();
                        lut.apply_rgba_f32_with_options(&mut cpu, opts).unwrap();
                        let out = gpu
                            .apply_cube_lut_rgba_f32(
                                (w, h),
                                &src,
                                GpuCubeLutParams::from_arc(Arc::clone(lut), opts),
                                &budget,
                            )
                            .unwrap();
                        // Steep random 17^3 LUT amplifies <1e-6 sRGB OETF poly delta by up to ~16x.
                        let tol = if cs == LutColorSpace::Srgb && name == "lut17" {
                            5e-5
                        } else {
                            1e-5
                        };
                        assert_rgba_close(
                            &out.pixels,
                            &cpu,
                            tol,
                            &format!("{name} {interp:?} {cs:?} s={strength}"),
                        );
                        for (g, s) in out.pixels.iter().zip(&src) {
                            assert_eq!(g[3].to_bits(), s[3].to_bits());
                        }
                        assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
                        assert_eq!(out.telemetry.transfer.readback_count, 1);
                        if name == "lut5" && cs == LutColorSpace::LinearSrgb && strength == 1.0 {
                            if interp == ClutInterpolation::Tetrahedral {
                                tetra_sample = out.pixels;
                            } else {
                                trilin_sample = out.pixels;
                            }
                        }
                    }
                }
            }
        }
        assert_ne!(
            tetra_sample, trilin_sample,
            "tetrahedral vs trilinear must differ"
        );

        // 3. Extreme overflow-safe domain [-2e38, 2e38] (span overflows f32) + 1x1 dim.
        let extreme = CubeLut::from_1d(
            2,
            [-2e38; 3],
            [2e38; 3],
            vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            &budget,
        )
        .unwrap();
        let ex_src = vec![[0.0f32, -1e38, 2e38, 0.75]];
        let mut ex_cpu = ex_src.clone();
        extreme
            .apply_rgba_f32_with_options(&mut ex_cpu, LutApplyOptions::default())
            .unwrap();
        let ex_gpu = gpu
            .apply_cube_lut_rgba_f32(
                (1, 1),
                &ex_src,
                GpuCubeLutParams::new(extreme, LutApplyOptions::default()),
                &budget,
            )
            .unwrap();
        assert_rgba_close(&ex_gpu.pixels, &ex_cpu, 1e-6, "extreme domain 1x1");

        // 4. Multi-tile 0-ULP parity on 73x53 with odd tile edge 19.
        let mut g = GpuGraph::new();
        g.cube_lut(GpuCubeLutParams::from_arc(
            Arc::clone(&lut5),
            LutApplyOptions {
                interpolation: ClutInterpolation::Tetrahedral,
                color_space: LutColorSpace::Srgb,
                strength: 0.65,
            },
        ));
        assert_eq!(g.required_halo(w, h).unwrap(), 0);
        let full = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
        let tiled = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &src,
                &g,
                GpuTileConfig {
                    max_tile_edge: Some(19),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(tiled.plan.tile_count > 1);
        assert_rgba_bit_eq(&tiled.pixels, &full.pixels, "cube_lut tiled");
        assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);
        // CubeLut table is uploaded once and reused across all tiles (halo == 0,
        // so pixel H2D equals exact frame bytes; per-tile overhead is uniform-only).
        let px_bytes = u64::from(w) * u64::from(h) * 16;
        let lut_bytes = lut5.table_bytes() as u64;
        assert!(
            tiled.telemetry.transfer.h2d_bytes < px_bytes + lut_bytes * 2,
            "expected single CubeLut upload across {} tiles, got h2d={} (px={px_bytes}, lut={lut_bytes})",
            tiled.plan.tile_count,
            tiled.telemetry.transfer.h2d_bytes
        );

        // 5. Validation & budget errors.
        for bad_s in [-0.1, 1.01, f32::NAN, f32::INFINITY] {
            let p = GpuCubeLutParams::from_arc(
                Arc::clone(&lut5),
                LutApplyOptions {
                    strength: bad_s,
                    ..LutApplyOptions::default()
                },
            );
            assert!(p.validate().is_err());
        }
        let mut tiny = budget.clone();
        tiny.max_live_bytes = 64;
        assert!(
            gpu.apply_cube_lut_rgba_f32(
                (w, h),
                &src,
                GpuCubeLutParams::from_arc(lut17, LutApplyOptions::default()),
                &tiny,
            )
            .is_err()
        );
    }

    #[test]
    fn gpu_icc_softproof_exact_parity_overlay_delta_e_and_tiled() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let srgb = ColorProfile::srgb();
        let p3 = ColorProfile::display_p3();
        let adobe = ColorProfile::adobe_rgb();

        // Warm matte paper RGB ICC v2 with elevated black point (~0.06).
        let trc: Vec<u16> = (0..=16)
            .map(|i| {
                let t = i as f64 / 16.0;
                ((0.06 + 0.94 * t.powf(2.0)) * 65535.0).round() as u16
            })
            .collect();
        let paper = ColorProfile::from_icc(
            &build_icc(
                [2, 0x40, 0, 0],
                b"prtr",
                b"RGB ",
                b"XYZ ",
                &[
                    (b"wtpt", xyz_tag(0.86, 0.85, 0.60)),
                    (b"rXYZ", xyz_tag(0.4360747, 0.2225045, 0.0139322)),
                    (b"gXYZ", xyz_tag(0.3850649, 0.7168786, 0.0971045)),
                    (b"bXYZ", xyz_tag(0.1430804, 0.0606169, 0.7141733)),
                    (b"rTRC", curv_tag(&trc)),
                    (b"gTRC", curv_tag(&trc)),
                    (b"bTRC", curv_tag(&trc)),
                ],
            ),
            &budget,
        )
        .unwrap();

        // CMYK mft1 (u8, Lab PCS).
        let mut a2b_u8 = Vec::new();
        for c in 0..2u8 {
            for m in 0..2u8 {
                for y in 0..2u8 {
                    for k in 0..2u8 {
                        let l = if k == 1 {
                            25
                        } else {
                            235u8.saturating_sub((c + m + y) * 55)
                        };
                        let a = 128u8 + m * 35 - c * 25;
                        let b = 128u8 + y * 40 - c * 15;
                        a2b_u8.extend_from_slice(&[l, a, b]);
                    }
                }
            }
        }
        let mut b2a_u8 = Vec::new();
        for l in 0..2u8 {
            for a in 0..2u8 {
                for b in 0..2u8 {
                    b2a_u8.extend_from_slice(&[(1 - a) * 180, a * 200, b * 210, (1 - l) * 220]);
                }
            }
        }
        let cmyk_u8 = ColorProfile::from_icc(
            &build_icc(
                [2, 0x40, 0, 0],
                b"prtr",
                b"CMYK",
                b"Lab ",
                &[
                    (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
                    (b"A2B0", build_mft1_tag(4, 3, 2, &a2b_u8)),
                    (b"B2A0", build_mft1_tag(3, 4, 2, &b2a_u8)),
                ],
            ),
            &budget,
        )
        .unwrap();

        // CMYK mft2 (u16, v2 Lab PCS) with distinct B2A0 (Perceptual) & B2A1 (RelCol).
        let a2b_u16: Vec<u16> = a2b_u8.iter().map(|&v| u16::from(v) * 256).collect();
        let b2a0_u16: Vec<u16> = b2a_u8.iter().map(|&v| u16::from(v) * 200).collect();
        let b2a1_u16: Vec<u16> = b2a_u8.iter().map(|&v| u16::from(v) * 250).collect();
        let cmyk_u16 = ColorProfile::from_icc(
            &build_icc(
                [2, 0x40, 0, 0],
                b"prtr",
                b"CMYK",
                b"Lab ",
                &[
                    (b"wtpt", xyz_tag(0.92, 0.94, 0.75)),
                    (b"A2B0", build_mft2_tag(4, 3, 2, &a2b_u16)),
                    (b"A2B1", build_mft2_tag(4, 3, 2, &a2b_u16)),
                    (b"B2A0", build_mft2_tag(3, 4, 2, &b2a0_u16)),
                    (b"B2A1", build_mft2_tag(3, 4, 2, &b2a1_u16)),
                ],
            ),
            &budget,
        )
        .unwrap();

        // ICC v4 mAB/mBA RGB profile (XYZ PCS).
        let mab_rgb = ColorProfile::from_icc(
            &build_icc(
                [4, 0x30, 0, 0],
                b"prtr",
                b"RGB ",
                b"XYZ ",
                &[
                    (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
                    (
                        b"A2B0",
                        build_mab_or_mba_rgb(b"mAB ", [0.45, 0.46, 0.38], [0.01, 0.01, 0.01], 0.9),
                    ),
                    (
                        b"B2A0",
                        build_mab_or_mba_rgb(b"mBA ", [1.6, 1.6, 1.8], [-0.01, -0.01, -0.01], 0.95),
                    ),
                ],
            ),
            &budget,
        )
        .unwrap();

        // Gray XYZ (gamma 2.2) & Gray Lab & para type-2 (steep knee near c=0.05) profiles.
        let gray_xyz = ColorProfile::from_icc(
            &build_icc(
                [2, 0x40, 0, 0],
                b"mntr",
                b"GRAY",
                b"XYZ ",
                &[
                    (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
                    (b"kTRC", curv_tag(&[0x0233])), // ~2.2
                ],
            ),
            &budget,
        )
        .unwrap();
        let gray_lab = ColorProfile::from_icc(
            &build_icc(
                [2, 0x40, 0, 0],
                b"mntr",
                b"GRAY",
                b"Lab ",
                &[
                    (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
                    (b"kTRC", curv_tag(&[0, 32_768, 65_535])),
                ],
            ),
            &budget,
        )
        .unwrap();
        let para2 = para_tag(2, &[2.2, 0.9, 0.05, 0.05]);
        let para2_rgb = ColorProfile::from_icc(
            &build_icc(
                [4, 0x30, 0, 0],
                b"mntr",
                b"RGB ",
                b"XYZ ",
                &[
                    (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
                    (b"rXYZ", xyz_tag(0.4360747, 0.2225045, 0.0139322)),
                    (b"gXYZ", xyz_tag(0.3850649, 0.7168786, 0.0971045)),
                    (b"bXYZ", xyz_tag(0.1430804, 0.0606169, 0.7141733)),
                    (b"rTRC", para2.clone()),
                    (b"gTRC", para2.clone()),
                    (b"bTRC", para2),
                ],
            ),
            &budget,
        )
        .unwrap();
        let pq = ColorProfile::from_cicp(Cicp {
            color_primaries: 9,
            transfer_characteristics: 16,
            matrix_coefficients: 0,
            full_range: true,
        })
        .unwrap();
        let hlg = ColorProfile::from_cicp(Cicp {
            color_primaries: 9,
            transfer_characteristics: 18,
            matrix_coefficients: 0,
            full_range: true,
        })
        .unwrap();

        let (w, h) = (37u32, 23u32);
        let mut src = make_rgba(w, h, 0x50f7);
        let edge_px = [
            [1.0, 0.0, 0.0, 1.0], // strong P3 OOG red
            [0.0, 1.0, 0.0, 1.0], // strong P3 OOG green
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.001, 0.002, 0.0005, 1.0],  // steep-knee < 1/256
            [0.0505, 0.0495, 0.051, 1.0], // near para type-2 c=0.05
            [0.2, 0.1, 0.05, 0.0],        // alpha = 0
            [0.2, 0.05, 0.01, 0.25],      // premul
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0],
            [-0.5, 1.5, 0.5, f32::NAN],
        ];
        src[..edge_px.len()].copy_from_slice(&edge_px);

        let cases: Vec<(
            &str,
            &ColorProfile,
            &ColorProfile,
            &ColorProfile,
            SoftProofOptions,
            bool,
        )> = vec![
            (
                "p3_srgb_rel",
                &p3,
                &srgb,
                &srgb,
                SoftProofOptions::default(),
                false,
            ),
            (
                "p3_srgb_t0",
                &p3,
                &srgb,
                &srgb,
                SoftProofOptions {
                    gamut_delta_e_threshold: 0.0,
                    ..SoftProofOptions::default()
                },
                false,
            ),
            (
                "p3_srgb_nomask_premul",
                &p3,
                &srgb,
                &srgb,
                SoftProofOptions {
                    emit_mask: false,
                    intent: RenderingIntent::Saturation,
                    ..SoftProofOptions::default()
                },
                true,
            ),
            (
                "paper_bpc_pw",
                &p3,
                &paper,
                &srgb,
                SoftProofOptions {
                    black_point_compensation: true,
                    simulate_paper_white: true,
                    ..SoftProofOptions::default()
                },
                false,
            ),
            (
                "paper_abs",
                &srgb,
                &paper,
                &srgb,
                SoftProofOptions {
                    intent: RenderingIntent::AbsoluteColorimetric,
                    black_point_compensation: false,
                    simulate_paper_white: false,
                    ..SoftProofOptions::default()
                },
                false,
            ),
            (
                "cmyk_u8_tetra",
                &srgb,
                &cmyk_u8,
                &srgb,
                SoftProofOptions::default(),
                false,
            ),
            (
                "cmyk_u8_trilin",
                &srgb,
                &cmyk_u8,
                &srgb,
                SoftProofOptions {
                    interpolation: ClutInterpolation::Trilinear,
                    ..SoftProofOptions::default()
                },
                false,
            ),
            (
                "cmyk_u16_perc_rel",
                &p3,
                &cmyk_u16,
                &srgb,
                SoftProofOptions {
                    intent: RenderingIntent::Perceptual,
                    simulate_paper_white: true,
                    ..SoftProofOptions::default()
                },
                false,
            ),
            (
                "mab_v4",
                &srgb,
                &mab_rgb,
                &srgb,
                SoftProofOptions::default(),
                false,
            ),
            (
                "gray_xyz_disp",
                &srgb,
                &srgb,
                &gray_xyz,
                SoftProofOptions::default(),
                false,
            ),
            (
                "gray_lab_proof",
                &srgb,
                &gray_lab,
                &gray_lab,
                SoftProofOptions::default(),
                false,
            ),
            (
                "adobe_gamma",
                &p3,
                &adobe,
                &adobe,
                SoftProofOptions::default(),
                false,
            ),
            (
                "para2_knee",
                &srgb,
                &para2_rgb,
                &para2_rgb,
                SoftProofOptions::default(),
                false,
            ),
            (
                "pq_disp",
                &srgb,
                &srgb,
                &pq,
                SoftProofOptions::default(),
                false,
            ),
            (
                "hlg_disp",
                &srgb,
                &srgb,
                &hlg,
                SoftProofOptions::default(),
                false,
            ),
        ];

        for (label, sp, pp, dp, opts, premul) in cases {
            let tf = SoftProofTransform::new(sp, pp, dp, opts, &budget).expect(label);
            let mut cpu_px = vec![[0.0f32; 4]; src.len()];
            let cpu_rep = tf
                .apply_rgba_f32(&src, &mut cpu_px, premul, &budget)
                .expect(label);
            let mut gp = GpuSoftProofParams::from_transform(&tf, &budget).expect(label);
            gp.premultiplied = premul;
            gp.emit_delta_e = true;
            if label == "cmyk_u16_perc_rel" {
                assert_ne!(gp.program.stage_offsets()[3], SOFTPROOF_STAGE_NONE);
            }
            let out = gpu
                .soft_proof_rgba_f32((w, h), &src, &gp, &budget)
                .expect(label);
            assert_rgba_close(&out.pixels, &cpu_px, 1e-4, label);
            assert_eq!(out.report.total_pixels, cpu_rep.total_pixels, "{label}");
            assert_eq!(
                out.report.out_of_gamut_mask.len(),
                cpu_rep.out_of_gamut_mask.len(),
                "{label}"
            );
            assert_eq!(
                out.report.out_of_gamut_mask, cpu_rep.out_of_gamut_mask,
                "{label}: oog mask"
            );
            assert_eq!(
                out.report.out_of_gamut_pixels, cpu_rep.out_of_gamut_pixels,
                "{label}: oog count"
            );
            assert!(
                (out.report.max_gamut_delta_e - cpu_rep.max_gamut_delta_e).abs() <= 5e-3,
                "{label}: max_de gpu={} cpu={}",
                out.report.max_gamut_delta_e,
                cpu_rep.max_gamut_delta_e
            );
            assert!(
                (out.report.mean_gamut_delta_e - cpu_rep.mean_gamut_delta_e).abs() <= 1e-3,
                "{label}: mean_de gpu={} cpu={}",
                out.report.mean_gamut_delta_e,
                cpu_rep.mean_gamut_delta_e
            );
            assert_eq!(out.delta_e.len(), src.len());
            // Spot-check per-pixel deltaE against 1-pixel CPU evaluation.
            for &i in &[0usize, 1, 2, 3, 4, 5, 6, 17, 100, src.len() - 1] {
                let mut one = [[0.0f32; 4]; 1];
                let r1 = tf
                    .apply_rgba_f32(&src[i..i + 1], &mut one, premul, &budget)
                    .unwrap();
                assert!(
                    (out.delta_e[i] - r1.max_gamut_delta_e).abs() <= 5e-3,
                    "{label} px {i}: de gpu={} cpu={}",
                    out.delta_e[i],
                    r1.max_gamut_delta_e
                );
            }
            assert_eq!(out.telemetry.transfer.vram_live_bytes, 0);
            assert_eq!(out.telemetry.transfer.readback_count, 1);
            if label == "p3_srgb_rel" {
                assert!(out.report.out_of_gamut_pixels > 0);
            }
        }

        // Out-of-gamut overlay (straight & premultiplied) + GpuGraphOp::SoftProof parity.
        let tf = SoftProofTransform::new(&p3, &srgb, &srgb, SoftProofOptions::default(), &budget)
            .unwrap();
        let overlay = [1.0f32, 0.0, 0.75, 0.6];
        for premul in [false, true] {
            let mut base_p = GpuSoftProofParams::from_transform(&tf, &budget).unwrap();
            base_p.premultiplied = premul;
            let base = gpu
                .soft_proof_rgba_f32((w, h), &src, &base_p, &budget)
                .unwrap();
            let mut ov_p = base_p.clone();
            ov_p.overlay = Some(overlay);
            let ov = gpu
                .soft_proof_rgba_f32((w, h), &src, &ov_p, &budget)
                .unwrap();
            assert_eq!(ov.report.out_of_gamut_mask, base.report.out_of_gamut_mask);
            for (i, &m) in base.report.out_of_gamut_mask.iter().enumerate() {
                if m == 0 {
                    assert_eq!(ov.pixels[i], base.pixels[i], "in-gamut px {i} changed");
                } else {
                    let a = base.pixels[i][3];
                    let scale = if premul { a } else { 1.0 };
                    for c in 0..3 {
                        let exp = base.pixels[i][c] * (1.0 - overlay[3])
                            + overlay[c] * overlay[3] * scale;
                        assert!(
                            (ov.pixels[i][c] - exp).abs() <= 1e-5,
                            "overlay premul={premul} px {i} ch {c}: {} vs {exp}",
                            ov.pixels[i][c]
                        );
                    }
                }
            }
            let mut g = GpuGraph::new();
            g.soft_proof(ov_p);
            let gout = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
            assert_rgba_bit_eq(&gout.pixels, &ov.pixels, "graph softproof == direct");
        }

        // Multi-tile bounded-VRAM soft-proof on 73x53 (single program upload, 0-ULP parity).
        let (tw, th) = (73u32, 53u32);
        let tsrc = make_rgba(tw, th, 999);
        let mut gp = GpuSoftProofParams::from_transform(&tf, &budget).unwrap();
        gp.emit_delta_e = true;
        gp.overlay = Some([0.0, 1.0, 1.0, 0.5]);
        let single = gpu
            .soft_proof_rgba_f32((tw, th), &tsrc, &gp, &budget)
            .unwrap();
        let prog_b = gp.program.byte_len() as u64;
        let vram_cap = prog_b + 64 * 1024;
        let tiled = gpu
            .soft_proof_rgba_f32_tiled(
                (tw, th),
                &tsrc,
                &gp,
                GpuTileConfig {
                    max_tile_edge: Some(19),
                    max_tile_vram_bytes: Some(vram_cap),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(tiled.plan.tile_count >= 12);
        assert_rgba_bit_eq(&tiled.pixels, &single.pixels, "softproof tiled");
        assert_eq!(tiled.delta_e, single.delta_e);
        assert_eq!(
            tiled.report.out_of_gamut_mask,
            single.report.out_of_gamut_mask
        );
        assert_eq!(
            tiled.report.out_of_gamut_pixels,
            single.report.out_of_gamut_pixels
        );
        assert!(tiled.telemetry.transfer.vram_peak_bytes <= tiled.plan.estimated_peak_vram_bytes);
        assert!(tiled.telemetry.transfer.vram_peak_bytes <= vram_cap);
        assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);
        // Program uploaded once, not once per tile.
        let expected_h2d = prog_b + (tw as u64 * th as u64 * 16) + tiled.plan.tile_count * 112;
        assert_eq!(tiled.telemetry.transfer.h2d_bytes, expected_h2d);

        // Invalid overlay rejected.
        gp.overlay = Some([0.5, -0.1, 0.5, 0.5]);
        assert!(gp.validate().is_err());
        gp.overlay = Some([0.5, 0.5, f32::NAN, 0.5]);
        assert!(gp.validate().is_err());
    }

    fn cpu_clarity_ref(w: u32, h: u32, src: &[[f32; 4]], p: GpuSharpenParams) -> Vec<[f32; 4]> {
        let su = |v: f32| {
            let lo = if v > 0.0 { v } else { 0.0 };
            if lo < 1.0 { lo } else { 1.0 }
        };
        let (wu, hu) = (w as usize, h as usize);
        let k = if p.halo_radius() == 0 {
            vec![1.0f32]
        } else {
            gaussian_kernel_1d(p.sigma)
        };
        let rad = (k.len() / 2) as isize;
        let luma: Vec<f32> = src
            .iter()
            .map(|px| 0.2126 * su(px[0]) + 0.7152 * su(px[1]) + 0.0722 * su(px[2]))
            .collect();
        let mut hblur = vec![0.0f32; wu * hu];
        for y in 0..hu {
            for x in 0..wu {
                let mut acc = 0.0f32;
                for (i, &wt) in k.iter().enumerate() {
                    if let Some(sx) =
                        resolve_border_coord(x as isize + i as isize - rad, wu, p.border)
                    {
                        acc += luma[y * wu + sx] * wt;
                    }
                }
                hblur[y * wu + x] = acc;
            }
        }
        let mut out = src.to_vec();
        for y in 0..hu {
            for x in 0..wu {
                let mut blur = 0.0f32;
                for (i, &wt) in k.iter().enumerate() {
                    if let Some(sy) =
                        resolve_border_coord(y as isize + i as isize - rad, hu, p.border)
                    {
                        blur += hblur[sy * wu + x] * wt;
                    }
                }
                let idx = y * wu + x;
                let (r, g, b) = (su(src[idx][0]), su(src[idx][1]), su(src[idx][2]));
                let yv = luma[idx];
                let diff = yv - blur;
                let ad = diff.abs();
                let delta = if ad > p.threshold {
                    let mag = (ad - p.threshold) * p.amount * (4.0 * yv * (1.0 - yv));
                    let mut sd = if diff >= 0.0 { mag } else { -mag };
                    if let Some(hl) = p.halo_limit {
                        sd = sd.clamp(-hl, hl);
                    }
                    sd
                } else {
                    0.0
                };
                out[idx] = [
                    (r + delta).clamp(0.0, 1.0),
                    (g + delta).clamp(0.0, 1.0),
                    (b + delta).clamp(0.0, 1.0),
                    src[idx][3],
                ];
            }
        }
        out
    }

    #[test]
    fn gpu_sharpen_unsharp_clarity_parity_zero_seam_and_chained_graphs() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();

        // 1. OutputLuma vs libimg_ops::sharpen_for_output_rgba_f32 across dims & presets.
        for &(w, h) in &[(1u32, 1u32), (7, 5), (73, 53)] {
            let mut src = make_rgba(w, h, 0x777 ^ u64::from(w));
            if src.len() >= 4 {
                src[0] = [f32::NAN, f32::INFINITY, -0.3, 0.25];
                src[1] = [1.5, f32::NEG_INFINITY, 0.5, 0.75];
            }
            for (media, amt, ppi, thresh, halo) in [
                (PrintMedia::Glossy, SharpenAmount::Low, 300.0, 0.0, 0.25),
                (PrintMedia::Matte, SharpenAmount::High, 300.0, 0.02, 0.15),
                (
                    PrintMedia::Matte,
                    SharpenAmount::Standard,
                    1200.0,
                    0.008,
                    0.3,
                ),
            ] {
                let opts = OutputSharpenOptions {
                    media,
                    target_ppi: ppi,
                    viewing_distance_in: 14.0,
                    amount: amt,
                    threshold: thresh,
                    halo_limit: halo,
                };
                let mut cpu = src.clone();
                sharpen_for_output_rgba_f32(w, h, &mut cpu, &opts, &budget).unwrap();
                let sp = GpuSharpenParams::from_output_sharpen(&opts).unwrap();
                let mut g = GpuGraph::new();
                g.sharpen(sp);
                let full = gpu.run_graph_rgba_f32(w, h, &src, &g, &budget).unwrap();
                assert_rgba_close(
                    &full.pixels,
                    &cpu,
                    1e-5,
                    &format!("output_luma {w}x{h} {media:?} {amt:?} ppi={ppi}"),
                );
                if w == 73 {
                    let tiled = gpu
                        .sharpen_rgba_f32_tiled(
                            (w, h),
                            &src,
                            sp,
                            GpuTileConfig {
                                max_tile_edge: Some(13),
                                ..GpuTileConfig::default()
                            },
                            &budget,
                        )
                        .unwrap();
                    assert!(tiled.plan.tile_count > 1);
                    assert_rgba_bit_eq(
                        &tiled.pixels,
                        &full.pixels,
                        &format!("output_luma seam ppi={ppi}"),
                    );
                    assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);
                }
            }
        }

        // 2. UnsharpMask vs libimg_ir::unsharp (incl. sigma=0, amount=0, r=24 > 20, negative, HDR).
        let (w, h) = (73u32, 53u32);
        let mut hdr_src = make_rgba(w, h, 0xbeef);
        hdr_src[10] = [2.4, 0.1, 1.8, 0.5];
        hdr_src[250] = [0.0, 3.1, 0.2, 0.9];
        let full_mask = Mask::new_full((w, h), AlphaPrecision::U8, &budget).unwrap();
        for (sigma, amount, thresh) in [
            (0.0f32, 1.2f32, 0.0f32),
            (2.0, 0.0, 0.0),
            (1.5, 1.1, 0.0),
            (3.0, 0.85, 0.05),
            (2.0, -0.5, 0.0),
            (8.0, 1.0, 0.0), // radius = 24 > MAX_SHARED_RADIUS (20)
        ] {
            let mut cpu = vec![[0.0f32; 4]; hdr_src.len()];
            unsharp(
                &ImageViewF32::new(w, h, &hdr_src).unwrap(),
                &mut ImageViewF32Mut::new(w, h, &mut cpu).unwrap(),
                &full_mask,
                sigma,
                amount,
                thresh,
                StencilMode::ReadThrough,
            )
            .unwrap();
            let sp = GpuSharpenParams::unsharp_mask(sigma, amount, thresh).unwrap();
            let mut g = GpuGraph::new();
            g.sharpen(sp);
            let full = gpu.run_graph_rgba_f32(w, h, &hdr_src, &g, &budget).unwrap();
            assert_rgba_close(
                &full.pixels,
                &cpu,
                1e-5,
                &format!("unsharp s={sigma} a={amount} t={thresh}"),
            );
            // Tile edge 13 < halo 24 for sigma=8.0!
            let tiled = gpu
                .sharpen_rgba_f32_tiled(
                    (w, h),
                    &hdr_src,
                    sp,
                    GpuTileConfig {
                        max_tile_edge: Some(13),
                        ..GpuTileConfig::default()
                    },
                    &budget,
                )
                .unwrap();
            assert_rgba_bit_eq(
                &tiled.pixels,
                &full.pixels,
                &format!("unsharp seam s={sigma}"),
            );
        }

        // 3. Clarity (+ and -, shared-mem r=15 and direct r=27, all 3 BorderModes, black/white=0).
        let mut csrc = make_rgba(w, h, 0xc1a4);
        csrc[20 * w as usize + 20] = [0.0, 0.0, 0.0, 0.3];
        csrc[20 * w as usize + 21] = [1.0, 1.0, 1.0, 0.7];
        for (sigma, amount, border) in [
            (5.0f32, 0.8f32, BorderMode::Clamp),
            (5.0, -0.6, BorderMode::Zero),
            (9.0, 0.9, BorderMode::Reflect), // radius = 27 > 20
        ] {
            let mut sp = GpuSharpenParams::clarity(sigma, amount, 0.25).unwrap();
            sp.border = border;
            sp.threshold = 0.01;
            let cpu = cpu_clarity_ref(w, h, &csrc, sp);
            let mut g = GpuGraph::new();
            g.sharpen(sp);
            let full = gpu.run_graph_rgba_f32(w, h, &csrc, &g, &budget).unwrap();
            assert_rgba_close(
                &full.pixels,
                &cpu,
                1e-5,
                &format!("clarity s={sigma} a={amount} {border:?}"),
            );
            assert_eq!(full.pixels[20 * w as usize + 20], [0.0, 0.0, 0.0, 0.3]);
            assert_eq!(full.pixels[20 * w as usize + 21], [1.0, 1.0, 1.0, 0.7]);
            let tiled = gpu
                .sharpen_rgba_f32_tiled(
                    (w, h),
                    &csrc,
                    sp,
                    GpuTileConfig {
                        max_tile_edge: Some(19),
                        ..GpuTileConfig::default()
                    },
                    &budget,
                )
                .unwrap();
            assert_rgba_bit_eq(
                &tiled.pixels,
                &full.pixels,
                &format!("clarity seam s={sigma} {border:?}"),
            );
        }

        // 4. Chained RgbaF32 graph: CubeLut -> Clarity -> SoftProof(overlay) -> OutputLuma
        //    (full vs tiled vs streaming, bounded VRAM, exact halo sum).
        let (cw, ch) = (131u32, 97u32);
        let chain_src = make_rgba(cw, ch, 0x2026);
        let lut = CubeLut::identity_3d(5, &budget).unwrap();
        let clarity = GpuSharpenParams::clarity(2.5, 0.6, 0.2).unwrap();
        let out_sh =
            GpuSharpenParams::from_output_sharpen(&OutputSharpenOptions::default()).unwrap();
        let tf = SoftProofTransform::new(
            &ColorProfile::display_p3(),
            &ColorProfile::srgb(),
            &ColorProfile::srgb(),
            SoftProofOptions::default(),
            &budget,
        )
        .unwrap();
        let mut sp_p = GpuSoftProofParams::from_transform(&tf, &budget).unwrap();
        sp_p.overlay = Some([1.0, 0.0, 0.5, 0.4]);

        // Single-op Sharpen skips the unused `pong` slot (pass 0 uses scratch.a):
        // estimated peak holds in + ping + scratch.a + small weights/uniforms (< 4x frame).
        let mut single_sh = GpuGraph::new();
        single_sh.sharpen(out_sh);
        let sh_plan = gpu
            .plan_graph(cw, ch, GpuImageFormat::RgbaF32, &single_sh, &budget)
            .unwrap();
        let frame_b = u64::from(cw) * u64::from(ch) * 16;
        assert_eq!(sh_plan.kernel_steps, 2);
        assert!(
            sh_plan.estimated_peak_bytes < frame_b * 4,
            "single-op Sharpen should omit pong slot: peak={} vs 4*frame={}",
            sh_plan.estimated_peak_bytes,
            frame_b * 4
        );
        let sh_tplan = gpu
            .plan_tiled_graph_rgba(
                cw,
                ch,
                &single_sh,
                GpuTileConfig {
                    max_tile_edge: Some(64),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        let pad_b = u64::from(sh_tplan.max_padded_w) * u64::from(sh_tplan.max_padded_h) * 16;
        let inner_b = u64::from(sh_tplan.inner_tile_w) * u64::from(sh_tplan.inner_tile_h) * 16;
        assert!(
            sh_tplan.estimated_peak_vram_bytes < pad_b * 4 + inner_b,
            "tiled single-op Sharpen should omit pong slot: peak={} vs 4*pad+rb={}",
            sh_tplan.estimated_peak_vram_bytes,
            pad_b * 4 + inner_b
        );

        // Multi-tile CubeLut + SoftProof graph uploads both immutable buffers once.
        let mut lut_sp = GpuGraph::new();
        let lut_b = lut.table_bytes() as u64;
        let sp_b = sp_p.program.byte_len() as u64;
        lut_sp
            .cube_lut(GpuCubeLutParams::new(
                lut.clone(),
                LutApplyOptions::default(),
            ))
            .soft_proof(sp_p.clone());
        let lut_sp_tiled = gpu
            .run_graph_rgba_f32_tiled(
                (cw, ch),
                &chain_src,
                &lut_sp,
                GpuTileConfig {
                    max_tile_edge: Some(32),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(lut_sp_tiled.plan.tile_count >= 12);
        assert_eq!(lut_sp_tiled.telemetry.transfer.vram_live_bytes, 0);
        assert!(
            lut_sp_tiled.telemetry.transfer.h2d_bytes < frame_b + (lut_b + sp_b) * 2,
            "expected single CubeLut+SoftProof upload across {} tiles, got h2d={} (frame={frame_b}, lut={lut_b}, sp={sp_b})",
            lut_sp_tiled.plan.tile_count,
            lut_sp_tiled.telemetry.transfer.h2d_bytes
        );

        let mut chain = GpuGraph::new();
        chain
            .cube_lut(GpuCubeLutParams::new(lut, LutApplyOptions::default()))
            .sharpen(clarity)
            .soft_proof(sp_p)
            .sharpen(out_sh);
        assert_eq!(
            chain.required_halo(cw, ch).unwrap(),
            clarity.halo_radius() + out_sh.halo_radius()
        );
        let gplan = gpu
            .plan_graph(cw, ch, GpuImageFormat::RgbaF32, &chain, &budget)
            .unwrap();
        let full = gpu
            .run_graph_rgba_f32(cw, ch, &chain_src, &chain, &budget)
            .unwrap();
        assert!(
            full.telemetry.transfer.vram_peak_bytes
                <= gplan.estimated_peak_bytes + (cw as u64 * ch as u64 * 16)
        );
        let vram_cap = 384 * 1024;
        let tcfg = GpuTileConfig {
            max_tile_edge: Some(32),
            max_tile_vram_bytes: Some(vram_cap),
            ..GpuTileConfig::default()
        };
        let tplan = gpu
            .plan_tiled_graph_rgba(cw, ch, &chain, tcfg, &budget)
            .unwrap();
        assert!(tplan.tile_count > 1);
        let tiled = gpu
            .run_graph_rgba_f32_tiled((cw, ch), &chain_src, &chain, tcfg, &budget)
            .unwrap();
        assert_rgba_bit_eq(&tiled.pixels, &full.pixels, "chained rgba tiled");
        assert!(tiled.telemetry.transfer.vram_peak_bytes <= tiled.plan.estimated_peak_vram_bytes);
        assert!(tiled.telemetry.transfer.vram_peak_bytes <= vram_cap);
        assert_eq!(tiled.telemetry.transfer.vram_live_bytes, 0);

        // Streaming callback matches bit-for-bit.
        let mut streamed = vec![[0.0f32; 4]; (cw * ch) as usize];
        let (splan, stel) = gpu
            .run_graph_rgba_f32_tiled_stream(
                (cw, ch),
                &chain,
                tcfg,
                &budget,
                |pad, dst| {
                    for ry in 0..pad.height as usize {
                        let sy = pad.y as usize + ry;
                        let sx = pad.x as usize;
                        let pw = pad.width as usize;
                        dst[ry * pw..(ry + 1) * pw].copy_from_slice(
                            &chain_src[sy * cw as usize + sx..sy * cw as usize + sx + pw],
                        );
                    }
                    Ok(())
                },
                |inner, tile| {
                    for ry in 0..inner.height as usize {
                        let dy = inner.y as usize + ry;
                        let dx = inner.x as usize;
                        let iw = inner.width as usize;
                        streamed[dy * cw as usize + dx..dy * cw as usize + dx + iw]
                            .copy_from_slice(&tile[ry * iw..(ry + 1) * iw]);
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(splan, tplan);
        assert_eq!(stel.transfer.vram_live_bytes, 0);
        assert_rgba_bit_eq(&streamed, &full.pixels, "chained rgba stream");

        // 5. Chained after BayerDemosaic in run_graph_bayer_f32_tiled (0-ULP).
        let (bw, bh) = (67u32, 51u32);
        let mut bseed = 77u64;
        let cfa: Vec<f32> = (0..(bw * bh) as usize).map(|_| lcg(&mut bseed)).collect();
        let mut bg = GpuGraph::new();
        bg.bayer_demosaic(GpuBayerDemosaicParams {
            pattern: CfaPattern::Rggb,
            algorithm: GpuBayerAlgorithm::Bilinear,
            wb_gains: [1.0, 1.0, 1.0],
        });
        for op in chain.ops() {
            bg.push(op.clone());
        }
        let bfull = gpu.run_graph_bayer_f32(bw, bh, &cfa, &bg, &budget).unwrap();
        let btiled = gpu
            .run_graph_bayer_f32_tiled(
                (bw, bh),
                &cfa,
                &bg,
                GpuTileConfig {
                    max_tile_edge: Some(23),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert!(btiled.plan.tile_count > 1);
        assert_rgba_bit_eq(&btiled.pixels, &bfull.pixels, "chained bayer tiled");

        // 6. Empty RgbaF32 tiled graph passthrough.
        let empty = GpuGraph::new();
        let et = gpu
            .run_graph_rgba_f32_tiled(
                (w, h),
                &csrc,
                &empty,
                GpuTileConfig {
                    max_tile_edge: Some(17),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
        assert_rgba_bit_eq(&et.pixels, &csrc, "empty rgba tiled");

        // 7. Parameter validation & tiny sigma halo consistency.
        assert!(GpuSharpenParams::unsharp_mask(-0.1, 1.0, 0.0).is_err());
        assert!(GpuSharpenParams::unsharp_mask(f32::NAN, 1.0, 0.0).is_err());
        assert!(GpuSharpenParams::unsharp_mask(MAX_GPU_SHARPEN_SIGMA + 1.0, 1.0, 0.0).is_err());
        assert!(GpuSharpenParams::unsharp_mask(1.0, MAX_GPU_SHARPEN_AMOUNT + 0.1, 0.0).is_err());
        assert!(GpuSharpenParams::unsharp_mask(1.0, 1.0, -0.01).is_err());
        assert!(GpuSharpenParams::clarity(2.0, 0.5, 1.5).is_err());
        let mut neg_out = out_sh;
        neg_out.mode = GpuSharpenMode::OutputLuma;
        neg_out.amount = -0.1;
        assert!(neg_out.validate().is_err());
        let tiny_sig = GpuSharpenParams::unsharp_mask(1e-30, 1.0, 0.0).unwrap();
        assert_eq!(tiny_sig.halo_radius(), 0);
        // Invalid sharpen rejected by required_halo.
        let mut bad_g = GpuGraph::new();
        bad_g.sharpen(neg_out);
        assert!(bad_g.required_halo(16, 16).is_err());
    }
}
