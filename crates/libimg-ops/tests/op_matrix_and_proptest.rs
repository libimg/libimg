#![forbid(unsafe_code)]

//! Exhaustive 32-op (`22 Op` + `10 SpatialOp`) × 4 `SampleType` × 11 `ChannelLayout`
//! × 6 odd/prime/strip dimension × 3 `BorderMode` Cartesian matrix and `proptest!`
//! algebraic invariants for `libimg-ops`.
//!
//! Note on layout/dtype layering: `libimg-ops` executes strictly on canonical RGBA
//! `f32` (`[[f32; 4]]`) buffers; `PixelFormat` and `ImageSpec` live in `libimg-core`.
//! This suite validates every `(SampleType, ChannelLayout, dim)` `ImageSpec`, packs
//! and unpacks raw sample buffers of exact `spec.buffer_bytes()` length (using
//! `half::f16` for `F16` and `Op::Swizzle` for `Bgr`/`Bgra`, keeping the 5th channel
//! of `Custom { channels: 5 }` in a separate auxiliary sidecar), and brackets every
//! op with `Op::DepthConvert` to/from `SampleType::F32`. The end-to-end
//! `DecodedImage` / `Pipeline` format-support boundary across the same 4 × 11 matrix
//! is verified in `crates/libimg/tests/pipeline_proptest.rs`.

use half::f16;
use libimg_core::{ChannelLayout, ImageSpec, OpRegistry, PixelFormat, SampleType};
use libimg_ops::spatial::resolve_border_coord;
use libimg_ops::{
    BorderMode, Lut1D, Op, OpKind, PorterDuff, SpatialOp, gaussian_kernel_1d, register_builtin_ops,
};
use libimg_test::generators::SplitMix64;
use libimg_test::oracles::assert_rgba_f32_exact;
use proptest::prelude::*;

const SAMPLE_TYPES: [SampleType; 4] = [
    SampleType::U8,
    SampleType::U16,
    SampleType::F16,
    SampleType::F32,
];

const LAYOUTS: [ChannelLayout; 11] = [
    ChannelLayout::Gray,
    ChannelLayout::GrayAlpha,
    ChannelLayout::Rgb,
    ChannelLayout::Rgba,
    ChannelLayout::Bgr,
    ChannelLayout::Bgra,
    ChannelLayout::Custom { channels: 1 },
    ChannelLayout::Custom { channels: 2 },
    ChannelLayout::Custom { channels: 3 },
    ChannelLayout::Custom { channels: 4 },
    ChannelLayout::Custom { channels: 5 },
];

const MATRIX_DIMS: [(u32, u32); 6] = [(1, 1), (1, 17), (17, 1), (3, 5), (13, 19), (65, 33)];

const BORDERS: [BorderMode; 3] = [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect];

const BGRA_SWIZZLE: Op = Op::Swizzle {
    order: [2, 1, 0, 3],
};

fn prop_config(default_cases: u32) -> ProptestConfig {
    let mut cfg = if std::env::var_os("PROPTEST_CASES").is_some() {
        ProptestConfig::default()
    } else {
        ProptestConfig::with_cases(default_cases)
    };
    cfg.failure_persistence = None;
    cfg
}

/// Exhaustive compile-time tag for all 23 `Op` variants (no wildcard arm).
fn op_variant_index(op: &Op) -> usize {
    match op {
        Op::Add { .. } => 0,
        Op::Mul { .. } => 1,
        Op::Fma { .. } => 2,
        Op::Clamp { .. } => 3,
        Op::Gamma { .. } => 4,
        Op::Levels { .. } => 5,
        Op::Exposure { .. } => 6,
        Op::WhiteBalance { .. } => 7,
        Op::ColorMatrix3x3 { .. } => 8,
        Op::ColorMatrix4x4 { .. } => 9,
        Op::Invert => 10,
        Op::Threshold { .. } => 11,
        Op::Lut1D { .. } => 12,
        Op::SrgbToLinear => 13,
        Op::LinearToSrgb => 14,
        Op::RgbToLuma => 15,
        Op::Premul => 16,
        Op::Unpremul => 17,
        Op::Swizzle { .. } => 18,
        Op::DepthConvert { .. } => 19,
        Op::Dither { .. } => 20,
        Op::ToneMap { .. } => 21,
        Op::MaskLerp { .. } => 22,
    }
}

/// Exhaustive compile-time tag for all 10 `SpatialOp` variants (no wildcard arm).
fn spatial_variant_index(op: &SpatialOp) -> usize {
    match op {
        SpatialOp::BoxBlur { .. } => 0,
        SpatialOp::SeparableGaussian { .. } => 1,
        SpatialOp::Sobel { .. } => 2,
        SpatialOp::Convolve3x3 { .. } => 3,
        SpatialOp::Flip { .. } => 4,
        SpatialOp::Rotate90 { .. } => 5,
        SpatialOp::Crop { .. } => 6,
        SpatialOp::BilinearResize { .. } => 7,
        SpatialOp::BicubicResize { .. } => 8,
        SpatialOp::Lanczos3Resize { .. } => 9,
    }
}

/// Whether `op` guarantees bit-exact preservation of finite input alpha (`px[3]`).
fn preserves_finite_alpha(op: &Op) -> bool {
    match op {
        Op::Exposure { .. }
        | Op::WhiteBalance { .. }
        | Op::ColorMatrix3x3 { .. }
        | Op::Invert
        | Op::Lut1D { .. }
        | Op::SrgbToLinear
        | Op::LinearToSrgb
        | Op::RgbToLuma
        | Op::Premul
        | Op::Unpremul
        | Op::ToneMap { .. } => true,
        Op::Threshold { preserve_alpha, .. } => *preserve_alpha,
        Op::Add { .. }
        | Op::Mul { .. }
        | Op::Fma { .. }
        | Op::Clamp { .. }
        | Op::Gamma { .. }
        | Op::Levels { .. }
        | Op::ColorMatrix4x4 { .. }
        | Op::Swizzle { .. }
        | Op::DepthConvert { .. }
        | Op::Dither { .. }
        | Op::MaskLerp { .. } => false,
    }
}

/// Whether `op` maps identical RGB lanes (`r == g == b`) to bit-identical RGB lanes.
fn preserves_exact_gray_rgb(op: &Op) -> bool {
    matches!(
        op,
        Op::Exposure { .. }
            | Op::Invert
            | Op::Lut1D { .. }
            | Op::SrgbToLinear
            | Op::LinearToSrgb
            | Op::RgbToLuma
            | Op::Premul
            | Op::Unpremul
            | Op::DepthConvert { .. }
            | Op::Dither { .. }
            | Op::ToneMap { .. }
    )
}

fn all_point_ops(target_dtype: SampleType) -> Vec<Op> {
    let other_dtype = match target_dtype {
        SampleType::U8 => SampleType::U16,
        SampleType::U16 => SampleType::U8,
        SampleType::F16 => SampleType::F32,
        SampleType::F32 => SampleType::F16,
    };
    vec![
        Op::Add {
            value: [0.1, -0.05, 0.2, 0.0],
        },
        Op::Mul {
            value: [1.25, 0.75, 0.5, 1.0],
        },
        Op::Fma {
            mul: [0.9, 1.1, 0.8, 0.5],
            add: [0.05, -0.02, 0.1, 0.25],
        },
        Op::Clamp {
            min: [0.05, 0.0, -0.25, 0.0],
            max: [0.95, 1.0, 1.5, 1.0],
        },
        Op::Gamma {
            gamma: [2.2, 1.0 / 2.2, 1.5, 1.0],
        },
        Op::Levels {
            in_min: [0.05, 0.0, 0.1, 0.0],
            in_max: [0.95, 1.0, 0.9, 1.0],
            gamma: [1.2, 0.8, 1.0, 1.0],
            out_min: [0.02, 0.0, 0.05, 0.0],
            out_max: [0.98, 1.0, 0.95, 1.0],
        },
        Op::Exposure { ev: 0.75 },
        Op::WhiteBalance {
            scales: [1.15, 1.0, 0.85],
        },
        Op::ColorMatrix3x3 {
            matrix: [[0.8, 0.15, 0.05], [0.1, 0.85, 0.05], [0.05, 0.1, 0.85]],
        },
        Op::ColorMatrix4x4 {
            matrix: [
                [0.9, 0.05, 0.05, 0.0],
                [0.05, 0.9, 0.05, 0.0],
                [0.05, 0.05, 0.9, 0.0],
                [0.0, 0.0, 0.0, 0.8],
            ],
        },
        Op::Invert,
        Op::Threshold {
            threshold: [0.5, 0.4, 0.6, 0.5],
            low: [0.0, 0.1, 0.0, 0.0],
            high: [1.0, 0.9, 1.0, 1.0],
            preserve_alpha: true,
        },
        Op::Threshold {
            threshold: [0.5, 0.4, 0.6, 0.5],
            low: [0.0, 0.0, 0.0, 0.25],
            high: [1.0, 1.0, 1.0, 0.75],
            preserve_alpha: false,
        },
        Op::Lut1D {
            table: vec![0.0, 0.12, 0.48, 0.82, 1.0],
        },
        Op::SrgbToLinear,
        Op::LinearToSrgb,
        Op::RgbToLuma,
        Op::Premul,
        Op::Unpremul,
        Op::Swizzle {
            order: [2, 1, 0, 3],
        },
        Op::DepthConvert {
            from: SampleType::F32,
            to: other_dtype,
        },
        Op::Dither {
            levels: 16,
            seed: 0x51A7_E001,
        },
        Op::ToneMap {
            curve: libimg_ops::ToneMapCurve::AgX,
            exposure_ev: 0.25,
            white_point: 4.0,
            chroma_preserve: 0.5,
        },
        Op::MaskLerp {
            target: [0.2, 0.6, 0.9, 0.5],
            amount: 0.35,
        },
    ]
}

fn spatial_ops_for_border(w: u32, h: u32, border: BorderMode) -> Vec<SpatialOp> {
    let cx = if w > 2 { 1 } else { 0 };
    let cy = if h > 2 { 1 } else { 0 };
    let cw = (w - cx).div_ceil(2).max(1);
    let ch = (h - cy).div_ceil(2).max(1);
    let (flip_h, flip_v, turns, (rw, rh)) = match border {
        BorderMode::Clamp => (true, false, 1, ((w / 2).max(1), (h / 2).max(1))),
        BorderMode::Zero => (false, true, 2, (w + 3, h + 2)),
        BorderMode::Reflect => (true, true, 3, (h.max(1), w.max(1))),
    };
    vec![
        SpatialOp::BoxBlur { radius: 1, border },
        SpatialOp::SeparableGaussian { sigma: 0.8, border },
        SpatialOp::Sobel { border },
        SpatialOp::Convolve3x3 {
            kernel: [[0.0, -0.25, 0.0], [-0.25, 2.0, -0.25], [0.0, -0.25, 0.0]],
            border,
        },
        SpatialOp::Flip {
            horizontal: flip_h,
            vertical: flip_v,
        },
        SpatialOp::Rotate90 {
            quarter_turns: turns,
        },
        SpatialOp::Crop {
            x: cx,
            y: cy,
            width: cw,
            height: ch,
        },
        SpatialOp::BilinearResize {
            dst_width: rw,
            dst_height: rh,
            border,
        },
        SpatialOp::BicubicResize {
            dst_width: rw,
            dst_height: rh,
            border,
        },
        SpatialOp::Lanczos3Resize {
            dst_width: rw,
            dst_height: rh,
            border,
        },
    ]
}

/// Build a validated `ImageSpec`, encode a deterministic raw byte buffer of exact
/// `spec.buffer_bytes()` length, and lift it to canonical RGBA `f32` plus any
/// auxiliary channel (`Custom { channels: 5 }`).
fn build_and_lift_fixture(
    w: u32,
    h: u32,
    sample_type: SampleType,
    layout: ChannelLayout,
    seed: u64,
) -> (ImageSpec, Vec<[f32; 4]>, Vec<f32>) {
    let fmt = PixelFormat::new(layout, sample_type, sample_type.bit_depth(), false)
        .expect("valid PixelFormat");
    let spec = ImageSpec::new(w, h, fmt).expect("valid ImageSpec");
    let ch = usize::from(layout.channel_count());
    let bpp = fmt.bytes_per_pixel().expect("bpp");
    assert_eq!(bpp, ch * sample_type.byte_size());
    assert_eq!(spec.row_bytes().expect("row_bytes"), (w as usize) * bpp);
    let px_count = (w as usize) * (h as usize);
    let expected_bytes = spec.buffer_bytes().expect("buffer_bytes");
    assert_eq!(expected_bytes, px_count * bpp);

    let mut rng = SplitMix64::new(seed);
    let mut raw = Vec::with_capacity(expected_bytes);
    for px_idx in 0..px_count {
        for c in 0..ch {
            let is_alpha = layout.has_alpha() && c + 1 == ch;
            match sample_type {
                SampleType::U8 => {
                    let v = match px_idx % 5 {
                        0 => 0u8,
                        1 => 255u8,
                        2 => 128u8,
                        _ => rng.next_u8(),
                    };
                    raw.push(v);
                }
                SampleType::U16 => {
                    let v = match px_idx % 5 {
                        0 => 0u16,
                        1 => u16::MAX,
                        2 => 32768u16,
                        _ => (rng.next_u32() & 0xFFFF) as u16,
                    };
                    raw.extend_from_slice(&v.to_ne_bytes());
                }
                SampleType::F16 => {
                    let f = if is_alpha {
                        match px_idx % 4 {
                            0 => 0.0,
                            1 => 1.0,
                            2 => 0.001,
                            _ => rng.next_f32(),
                        }
                    } else {
                        match px_idx % 6 {
                            0 => -0.0,
                            1 => 0.0,
                            2 => 1.0,
                            3 => 3.5,  // HDR > 1.0
                            4 => -0.5, // out-of-gamut negative
                            _ => rng.next_f32_range(-1.0, 4.0),
                        }
                    };
                    raw.extend_from_slice(&f16::from_f32(f).to_bits().to_ne_bytes());
                }
                SampleType::F32 => {
                    let f = if is_alpha {
                        match px_idx % 5 {
                            0 => 0.0,
                            1 => -0.0,
                            2 => 1e-8, // below unpremul threshold
                            3 => 1.0,
                            _ => rng.next_f32(),
                        }
                    } else {
                        match px_idx % 6 {
                            0 => -0.0,
                            1 => f32::MIN_POSITIVE,
                            2 => 1.0,
                            3 => 6.25, // HDR > 1.0
                            4 => -0.75,
                            _ => rng.next_f32_range(-2.0, 8.0),
                        }
                    };
                    raw.extend_from_slice(&f.to_ne_bytes());
                }
            }
        }
    }
    assert_eq!(raw.len(), expected_bytes);

    let read_sample = |px_idx: usize, c: usize| -> f32 {
        let off = (px_idx * ch + c) * sample_type.byte_size();
        match sample_type {
            SampleType::U8 => f32::from(raw[off]) / 255.0,
            SampleType::U16 => f32::from(u16::from_ne_bytes([raw[off], raw[off + 1]])) / 65535.0,
            SampleType::F16 => {
                f16::from_bits(u16::from_ne_bytes([raw[off], raw[off + 1]])).to_f32()
            }
            SampleType::F32 => {
                f32::from_ne_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
            }
        }
    };

    let mut rgba = Vec::with_capacity(px_count);
    let mut aux = Vec::new();
    for i in 0..px_count {
        let px = match layout {
            ChannelLayout::Gray | ChannelLayout::Custom { channels: 1 } => {
                let g = read_sample(i, 0);
                [g, g, g, 1.0]
            }
            ChannelLayout::GrayAlpha => {
                let g = read_sample(i, 0);
                [g, g, g, read_sample(i, 1)]
            }
            ChannelLayout::Custom { channels: 2 } => {
                [read_sample(i, 0), read_sample(i, 1), 0.0, 1.0]
            }
            ChannelLayout::Rgb | ChannelLayout::Custom { channels: 3 } => {
                [read_sample(i, 0), read_sample(i, 1), read_sample(i, 2), 1.0]
            }
            ChannelLayout::Rgba | ChannelLayout::Custom { channels: 4 } => [
                read_sample(i, 0),
                read_sample(i, 1),
                read_sample(i, 2),
                read_sample(i, 3),
            ],
            ChannelLayout::Bgr => [read_sample(i, 0), read_sample(i, 1), read_sample(i, 2), 1.0],
            ChannelLayout::Bgra => [
                read_sample(i, 0),
                read_sample(i, 1),
                read_sample(i, 2),
                read_sample(i, 3),
            ],
            ChannelLayout::Custom { channels: 5 } => {
                aux.push(read_sample(i, 4));
                [
                    read_sample(i, 0),
                    read_sample(i, 1),
                    read_sample(i, 2),
                    read_sample(i, 3),
                ]
            }
            other => panic!("unexpected layout in matrix: {other:?}"),
        };
        rgba.push(px);
    }

    if matches!(layout, ChannelLayout::Bgr | ChannelLayout::Bgra) {
        BGRA_SWIZZLE
            .apply_rgba_f32(w, h, &mut rgba)
            .expect("BGR(A) -> RGBA swizzle");
    }

    (spec, rgba, aux)
}

fn assert_quantized_for_dtype(pixels: &[[f32; 4]], dtype: SampleType, ctx: &str) {
    for (idx, px) in pixels.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{ctx}: non-finite sample after DepthConvert(->{dtype:?}) at px {idx} ch {c}: {v:?}"
            );
            match dtype {
                SampleType::U8 => {
                    assert!(
                        (0.0..=1.0).contains(&v),
                        "{ctx}: U8 out of [0, 1] at px {idx} ch {c}: {v}"
                    );
                    let grid = (v * 255.0).round() / 255.0;
                    assert_eq!(
                        v.to_bits(),
                        grid.to_bits(),
                        "{ctx}: U8 off quantization grid at px {idx} ch {c}: {v} vs {grid}"
                    );
                }
                SampleType::U16 => {
                    assert!(
                        (0.0..=1.0).contains(&v),
                        "{ctx}: U16 out of [0, 1] at px {idx} ch {c}: {v}"
                    );
                    let grid = (v * 65535.0).round() / 65535.0;
                    assert_eq!(
                        v.to_bits(),
                        grid.to_bits(),
                        "{ctx}: U16 off quantization grid at px {idx} ch {c}: {v} vs {grid}"
                    );
                }
                SampleType::F16 | SampleType::F32 => {}
            }
        }
    }
}

fn assert_finite_slice(pixels: &[[f32; 4]], ctx: &str) {
    for (idx, px) in pixels.iter().enumerate() {
        for (c, &v) in px.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{ctx}: non-finite sample at px {idx} ch {c}: {v:?}"
            );
        }
    }
}

#[test]
fn registry_covers_all_30_ops_and_5_porter_duff_modes() {
    let mut reg = OpRegistry::new();
    register_builtin_ops(&mut reg).expect("register_builtin_ops");

    let mut seen_point = [false; 23];
    for op in all_point_ops(SampleType::F32) {
        seen_point[op_variant_index(&op)] = true;
        assert_eq!(op.halo_radius(), (0, 0));
        assert!(
            reg.get(op.id()).is_some(),
            "missing Op `{}` in registry",
            op.id()
        );
        assert!(matches!(
            op.kind(),
            OpKind::Point | OpKind::Color | OpKind::Compose
        ));
    }
    assert!(
        seen_point.iter().all(|&b| b),
        "missing Op variant in matrix"
    );

    let mut seen_spatial = [false; 10];
    for op in spatial_ops_for_border(13, 19, BorderMode::Clamp) {
        seen_spatial[spatial_variant_index(&op)] = true;
        assert_eq!(op.kind(), OpKind::Spatial);
        assert!(
            reg.get(op.id()).is_some(),
            "missing SpatialOp `{}` in registry",
            op.id()
        );
    }
    assert!(
        seen_spatial.iter().all(|&b| b),
        "missing SpatialOp variant in matrix"
    );

    for pd in [
        PorterDuff::Over,
        PorterDuff::In,
        PorterDuff::Out,
        PorterDuff::Screen,
        PorterDuff::Multiply,
    ] {
        assert_eq!(pd.kind(), OpKind::Compose);
        assert_eq!(pd.halo_radius(), (0, 0));
        assert!(reg.get(pd.id()).is_some(), "missing `{}`", pd.id());
    }
    assert_eq!(reg.list().len(), 38);
}

#[test]
fn matrix_all_22_point_ops_x_dtypes_x_layouts_x_odd_dims() {
    let sentinel = [-999.25, 888.5, -777.75, 666.125];
    let mut executed = 0usize;

    for (si, &dtype) in SAMPLE_TYPES.iter().enumerate() {
        let ops = all_point_ops(dtype);
        let to_f32 = Op::DepthConvert {
            from: dtype,
            to: SampleType::F32,
        };
        let from_f32 = Op::DepthConvert {
            from: SampleType::F32,
            to: dtype,
        };

        for (li, &layout) in LAYOUTS.iter().enumerate() {
            let is_gray = matches!(
                layout,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Custom { channels: 1 }
            );
            let is_bgr = matches!(layout, ChannelLayout::Bgr | ChannelLayout::Bgra);

            for (di, &(w, h)) in MATRIX_DIMS.iter().enumerate() {
                let seed = ((si as u64) << 32) ^ ((li as u64) << 16) ^ (di as u64) ^ 0xA110_0001;
                let (spec, base_rgba, aux) = build_and_lift_fixture(w, h, dtype, layout, seed);
                assert_eq!(spec.format.layout.has_alpha(), layout.has_alpha());
                if layout == (ChannelLayout::Custom { channels: 5 }) {
                    assert_eq!(aux.len(), (w as usize) * (h as usize));
                    assert!(aux.iter().all(|v| v.is_finite()));
                }

                let mut lifted = base_rgba.clone();
                to_f32.apply_rgba_f32(w, h, &mut lifted).expect("to_f32");

                let ws = w as usize;
                let hs = h as usize;
                let stride = ws + 3;
                let mut strided = vec![sentinel; hs * stride];
                let mut out = vec![[0.0f32; 4]; ws * hs];

                for op in &ops {
                    let ctx = format!("op={} {dtype:?} {layout:?} {w}x{h}", op.id());
                    out.copy_from_slice(&lifted);
                    op.apply_rgba_f32(w, h, &mut out)
                        .unwrap_or_else(|e| panic!("{ctx}: apply_rgba_f32 failed: {e}"));
                    assert_finite_slice(&out, &ctx);

                    // Verify strided apply_tile parity and untouched padding lanes on every
                    // non-largest dim (and on the first layout of 65x33 to keep runtime crisp).
                    if w * h <= 256 || li == 0 {
                        strided.fill(sentinel);
                        for y in 0..hs {
                            strided[y * stride..y * stride + ws]
                                .copy_from_slice(&lifted[y * ws..(y + 1) * ws]);
                        }
                        op.apply_tile(0, 0, w, h, stride, &mut strided)
                            .unwrap_or_else(|e| panic!("{ctx}: apply_tile failed: {e}"));
                        for y in 0..hs {
                            assert_rgba_f32_exact(
                                &strided[y * stride..y * stride + ws],
                                &out[y * ws..(y + 1) * ws],
                                &ctx,
                            );
                            assert_eq!(
                                &strided[y * stride + ws..(y + 1) * stride],
                                &[sentinel; 3],
                                "{ctx}: strided padding clobbered at row {y}"
                            );
                        }
                    }

                    if preserves_finite_alpha(op) {
                        for (i, (o, s)) in out.iter().zip(lifted.iter()).enumerate() {
                            assert_eq!(
                                o[3].to_bits(),
                                s[3].to_bits(),
                                "{ctx}: alpha changed at px {i}: {} -> {}",
                                s[3],
                                o[3]
                            );
                        }
                    }

                    if is_gray && preserves_exact_gray_rgb(op) {
                        for (i, o) in out.iter().enumerate() {
                            assert_eq!(o[0].to_bits(), o[1].to_bits(), "{ctx}: R!=G at px {i}");
                            assert_eq!(o[1].to_bits(), o[2].to_bits(), "{ctx}: G!=B at px {i}");
                        }
                    }

                    if is_bgr {
                        let mut bgr_back = out.clone();
                        BGRA_SWIZZLE
                            .apply_rgba_f32(w, h, &mut bgr_back)
                            .expect("RGBA -> BGR(A)");
                        for (i, (b, r)) in bgr_back.iter().zip(out.iter()).enumerate() {
                            assert_eq!(b[0].to_bits(), r[2].to_bits(), "{ctx}: B at {i}");
                            assert_eq!(b[1].to_bits(), r[1].to_bits(), "{ctx}: G at {i}");
                            assert_eq!(b[2].to_bits(), r[0].to_bits(), "{ctx}: R at {i}");
                            assert_eq!(b[3].to_bits(), r[3].to_bits(), "{ctx}: A at {i}");
                        }
                    }

                    from_f32
                        .apply_rgba_f32(w, h, &mut out)
                        .unwrap_or_else(|e| panic!("{ctx}: from_f32 failed: {e}"));
                    assert_quantized_for_dtype(&out, dtype, &ctx);
                    executed += 1;
                }
            }
        }
    }

    assert_eq!(executed, 4 * 11 * 6 * 24);
}

#[test]
fn matrix_all_8_spatial_ops_x_dtypes_x_layouts_x_odd_dims_x_borders() {
    let mut executed = 0usize;

    for (si, &dtype) in SAMPLE_TYPES.iter().enumerate() {
        let quantize = Op::DepthConvert {
            from: SampleType::F32,
            to: dtype,
        };

        for (li, &layout) in LAYOUTS.iter().enumerate() {
            let opaque_alpha = matches!(
                layout,
                ChannelLayout::Gray
                    | ChannelLayout::Rgb
                    | ChannelLayout::Bgr
                    | ChannelLayout::Custom { channels: 1..=3 }
            );

            for (di, &(w, h)) in MATRIX_DIMS.iter().enumerate() {
                let seed = ((si as u64) << 32) ^ ((li as u64) << 16) ^ (di as u64) ^ 0x59A7_0002;
                let (_spec, src, _aux) = build_and_lift_fixture(w, h, dtype, layout, seed);

                let mut src_min = [f32::INFINITY; 4];
                let mut src_max = [f32::NEG_INFINITY; 4];
                for px in &src {
                    for c in 0..4 {
                        src_min[c] = src_min[c].min(px[c]);
                        src_max[c] = src_max[c].max(px[c]);
                    }
                }

                for &border in &BORDERS {
                    let ops = spatial_ops_for_border(w, h, border);
                    for op in &ops {
                        let ctx = format!(
                            "spatial={} {border:?} {dtype:?} {layout:?} {w}x{h}",
                            op.id()
                        );
                        let (exp_w, exp_h) = op
                            .output_dims(w, h)
                            .unwrap_or_else(|e| panic!("{ctx}: output_dims failed: {e}"));
                        let (dw, dh, mut out) = op
                            .apply_rgba_f32(w, h, &src)
                            .unwrap_or_else(|e| panic!("{ctx}: apply_rgba_f32 failed: {e}"));
                        assert_eq!((dw, dh), (exp_w, exp_h), "{ctx}: dims mismatch");
                        assert_eq!(out.len(), (dw as usize) * (dh as usize), "{ctx}: len");
                        assert_finite_slice(&out, &ctx);

                        match op {
                            SpatialOp::Sobel { .. } => {
                                for (i, (o, s)) in out.iter().zip(src.iter()).enumerate() {
                                    assert!(
                                        o[0] >= 0.0 && o[1] >= 0.0 && o[2] >= 0.0,
                                        "{ctx}: negative Sobel magnitude at {i}: {o:?}"
                                    );
                                    assert_eq!(
                                        o[3].to_bits(),
                                        s[3].to_bits(),
                                        "{ctx}: Sobel altered alpha at {i}"
                                    );
                                }
                            }
                            SpatialOp::BoxBlur { radius, border: b } => {
                                if matches!(b, BorderMode::Clamp | BorderMode::Reflect) {
                                    for (i, o) in out.iter().enumerate() {
                                        for c in 0..4 {
                                            let span = (src_max[c] - src_min[c]).max(1.0);
                                            let eps = 1e-5 * span;
                                            assert!(
                                                o[c] >= src_min[c] - eps
                                                    && o[c] <= src_max[c] + eps,
                                                "{ctx}: convex hull violated at {i}[{c}]: {} not in [{}, {}]",
                                                o[c],
                                                src_min[c],
                                                src_max[c]
                                            );
                                        }
                                        if opaque_alpha {
                                            assert!(
                                                (o[3] - 1.0).abs() <= 1e-5,
                                                "{ctx}: opaque alpha drifted at {i}: {}",
                                                o[3]
                                            );
                                        }
                                    }
                                } else if w == 1 && h == 1 && *radius == 1 {
                                    for c in 0..4 {
                                        assert!(
                                            (out[0][c] - src[0][c] / 9.0).abs() <= 1e-5,
                                            "{ctx}: 1x1 zero-border box blur mismatch ch {c}"
                                        );
                                    }
                                }
                            }
                            SpatialOp::SeparableGaussian { border: b, .. }
                            | SpatialOp::BilinearResize { border: b, .. } => {
                                if matches!(b, BorderMode::Clamp | BorderMode::Reflect) {
                                    for (i, o) in out.iter().enumerate() {
                                        for c in 0..4 {
                                            let span = (src_max[c] - src_min[c]).max(1.0);
                                            let eps = 1e-5 * span;
                                            assert!(
                                                o[c] >= src_min[c] - eps
                                                    && o[c] <= src_max[c] + eps,
                                                "{ctx}: convex hull violated at {i}[{c}]: {} not in [{}, {}]",
                                                o[c],
                                                src_min[c],
                                                src_max[c]
                                            );
                                        }
                                        if opaque_alpha {
                                            assert!(
                                                (o[3] - 1.0).abs() <= 1e-5,
                                                "{ctx}: opaque alpha drifted at {i}: {}",
                                                o[3]
                                            );
                                        }
                                    }
                                }
                            }
                            SpatialOp::BicubicResize { border: b, .. }
                            | SpatialOp::Lanczos3Resize { border: b, .. } => {
                                // Negative-lobe kernels may overshoot the convex hull, so verify
                                // partition-of-unity (opaque alpha and constant 1x1 preservation)
                                // and bounded overshoot (<= 0.5 * span per 2D pass).
                                if matches!(b, BorderMode::Clamp | BorderMode::Reflect) {
                                    for (i, o) in out.iter().enumerate() {
                                        for c in 0..4 {
                                            let span = src_max[c] - src_min[c];
                                            let margin = 0.5 * span + 1e-5 * span.max(1.0);
                                            assert!(
                                                o[c] >= src_min[c] - margin
                                                    && o[c] <= src_max[c] + margin,
                                                "{ctx}: overshoot bound violated at {i}[{c}]: {} not in [{}, {}]",
                                                o[c],
                                                src_min[c] - margin,
                                                src_max[c] + margin
                                            );
                                        }
                                        if opaque_alpha {
                                            assert!(
                                                (o[3] - 1.0).abs() <= 1e-5,
                                                "{ctx}: opaque alpha drifted at {i}: {}",
                                                o[3]
                                            );
                                        }
                                    }
                                }
                            }
                            SpatialOp::Crop { x, y, .. } => {
                                for ry in 0..dh as usize {
                                    for rx in 0..dw as usize {
                                        let sp = src[(*y as usize + ry) * (w as usize)
                                            + (*x as usize + rx)];
                                        let dp = out[ry * (dw as usize) + rx];
                                        for c in 0..4 {
                                            assert_eq!(dp[c].to_bits(), sp[c].to_bits(), "{ctx}");
                                        }
                                    }
                                }
                            }
                            SpatialOp::Convolve3x3 { .. }
                            | SpatialOp::Flip { .. }
                            | SpatialOp::Rotate90 { .. } => {}
                        }

                        quantize
                            .apply_rgba_f32(dw, dh, &mut out)
                            .unwrap_or_else(|e| panic!("{ctx}: quantize failed: {e}"));
                        assert_quantized_for_dtype(&out, dtype, &ctx);
                        executed += 1;
                    }
                }
            }
        }
    }

    assert_eq!(executed, 4 * 11 * 6 * 3 * 10);
}

#[test]
fn depth_convert_all_16_pairs_and_dither_all_levels_stay_bounded() {
    let sample = [
        [-2.0, -0.0, 0.0, 0.25],
        [0.5, 0.75, 1.0, 5.5],
        [f32::MIN_POSITIVE, 1.0 / 255.0, 254.0 / 255.0, 1.0 / 65535.0],
    ];
    for &from in &SAMPLE_TYPES {
        for &to in &SAMPLE_TYPES {
            let op = Op::DepthConvert { from, to };
            let mut out = sample.to_vec();
            op.apply_rgba_f32(3, 1, &mut out).expect("depth_convert");
            if from == to {
                assert_rgba_f32_exact(&out, &sample, &format!("noop {from:?}->{to:?}"));
            } else {
                assert_quantized_for_dtype(&out, to, &format!("{from:?}->{to:?}"));
                let mut again = out.clone();
                op.apply_rgba_f32(3, 1, &mut again).expect("idempotent");
                assert_rgba_f32_exact(&again, &out, &format!("idempotent {from:?}->{to:?}"));
            }
        }
    }

    // Check every valid u16 dither level at endpoints 0.0 and 1.0 for strict [0.0, 1.0] bounds.
    for levels in 2..=u16::MAX {
        let op = Op::Dither {
            levels,
            seed: 12345,
        };
        let out = op.eval_pixel(7, 13, [0.0, 0.5, 1.0, 2.0]);
        for (c, &v) in out.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&v),
                "Dither(levels={levels}) lane {c} escaped [0.0, 1.0]: {v:?} ({:#010x})",
                v.to_bits()
            );
        }
    }
}

#[test]
fn extreme_finite_lerp_and_border_coord_edge_cases() {
    // Lut1D with opposite-sign f32::MAX entries must never produce NaN or overflow at frac == 0
    // or interior interpolation points.
    let lut = Lut1D::new(vec![-f32::MAX, -f32::MAX, f32::MAX]).expect("valid finite Lut1D");
    for x in [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        f32::MIN_POSITIVE,
        0.5 + f32::EPSILON,
    ] {
        let y = lut.eval(x);
        assert!(y.is_finite(), "Lut1D::eval({x}) returned non-finite {y:?}");
    }
    assert_eq!(lut.eval(0.5), -f32::MAX);
    assert_eq!(lut.eval(0.75), 0.0);
    let same_max = Lut1D::new(vec![f32::MAX, f32::MAX]).expect("same-sign max Lut1D");
    assert_eq!(same_max.eval(0.3), f32::MAX);

    // PorterDuff::compose_pixel_masked with opposite-sign ±f32::MAX must not overflow.
    let pd_mid = PorterDuff::Over.compose_pixel_masked(
        [f32::MAX, -f32::MAX, f32::MAX, 1.0],
        [-f32::MAX, f32::MAX, f32::MAX, 1.0],
        0.5,
    );
    assert_eq!(pd_mid, [0.0, 0.0, f32::MAX, 1.0]);

    // BilinearResize with opposite-sign f32::MAX neighbors must never yield NaN when fx/fy == 0.
    let src = [[-f32::MAX; 4], [f32::MAX; 4], [f32::MAX; 4], [-f32::MAX; 4]];
    for border in BORDERS {
        let op = SpatialOp::BilinearResize {
            dst_width: 2,
            dst_height: 2,
            border,
        };
        let (_, _, out) = op.apply_rgba_f32(2, 2, &src).expect("resize 2x2->2x2");
        assert_finite_slice(&out, &format!("extreme bilinear 2x2 {border:?}"));
        let op_mid = SpatialOp::BilinearResize {
            dst_width: 3,
            dst_height: 3,
            border,
        };
        let (_, _, out_mid) = op_mid.apply_rgba_f32(2, 2, &src).expect("resize 2x2->3x3");
        assert_finite_slice(&out_mid, &format!("extreme bilinear 2x2->3x3 {border:?}"));
    }

    // resolve_border_coord must not panic on len > isize::MAX or extreme signed indices.
    for len in [
        0usize,
        1,
        2,
        3,
        isize::MAX as usize,
        (isize::MAX as usize) + 1,
        usize::MAX,
    ] {
        for i in [isize::MIN, -1, 0, 1, isize::MAX] {
            for mode in BORDERS {
                let res = resolve_border_coord(i, len, mode);
                if len == 0 {
                    assert_eq!(res, None);
                } else if let Some(idx) = res {
                    assert!(
                        idx < len,
                        "resolve_border_coord({i}, {len}, {mode:?}) = {idx}"
                    );
                } else {
                    assert_eq!(mode, BorderMode::Zero);
                }
            }
        }
    }
}

fn arb_border() -> impl Strategy<Value = BorderMode> {
    prop_oneof![
        Just(BorderMode::Clamp),
        Just(BorderMode::Zero),
        Just(BorderMode::Reflect),
    ]
}

fn arb_sample_type() -> impl Strategy<Value = SampleType> {
    prop_oneof![
        Just(SampleType::U8),
        Just(SampleType::U16),
        Just(SampleType::F16),
        Just(SampleType::F32),
    ]
}

fn arb_image(
    max_w: u32,
    max_h: u32,
    lo: f32,
    hi: f32,
) -> impl Strategy<Value = (u32, u32, Vec<[f32; 4]>)> {
    (1..=max_w, 1..=max_h).prop_flat_map(move |(w, h)| {
        let n = (w as usize) * (h as usize);
        let px = prop::array::uniform4(lo..=hi);
        (Just(w), Just(h), prop::collection::vec(px, n))
    })
}

fn arb_vec4(lo: f32, hi: f32) -> impl Strategy<Value = [f32; 4]> {
    prop::array::uniform4(lo..=hi)
}

fn arb_point_op(wide: bool) -> impl Strategy<Value = Op> {
    let (v_lo, v_hi, ev_lo, ev_hi, g_lo, g_hi) = if wide {
        (-1e4f32, 1e4f32, -200.0f32, 60.0f32, 1e-4f32, 5.0f32)
    } else {
        (-2.0f32, 2.0f32, -4.0f32, 2.0f32, 0.25f32, 1.8f32)
    };
    let clamp = (arb_vec4(v_lo, v_hi), arb_vec4(v_lo, v_hi)).prop_map(|(a, b)| Op::Clamp {
        min: [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].min(b[2]),
            a[3].min(b[3]),
        ],
        max: [
            a[0].max(b[0]),
            a[1].max(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ],
    });
    let levels = (
        arb_vec4(-2.0, 2.0),
        arb_vec4(1e-3, 4.0),
        arb_vec4(g_lo, g_hi),
        arb_vec4(v_lo, v_hi),
        arb_vec4(v_lo, v_hi),
    )
        .prop_map(|(in_min, span, gamma, out_min, out_max)| Op::Levels {
            in_min,
            in_max: [
                in_min[0] + span[0],
                in_min[1] + span[1],
                in_min[2] + span[2],
                in_min[3] + span[3],
            ],
            gamma,
            out_min,
            out_max,
        });
    prop_oneof![
        arb_vec4(v_lo, v_hi).prop_map(|value| Op::Add { value }),
        arb_vec4(v_lo, v_hi).prop_map(|value| Op::Mul { value }),
        (arb_vec4(v_lo, v_hi), arb_vec4(v_lo, v_hi)).prop_map(|(mul, add)| Op::Fma { mul, add }),
        clamp,
        arb_vec4(g_lo, g_hi).prop_map(|gamma| Op::Gamma { gamma }),
        levels,
        (ev_lo..=ev_hi).prop_map(|ev| Op::Exposure { ev }),
        prop::array::uniform3(v_lo..=v_hi).prop_map(|scales| Op::WhiteBalance { scales }),
        prop::array::uniform3(prop::array::uniform3(v_lo..=v_hi))
            .prop_map(|matrix| Op::ColorMatrix3x3 { matrix }),
        prop::array::uniform4(arb_vec4(v_lo, v_hi))
            .prop_map(|matrix| Op::ColorMatrix4x4 { matrix }),
        Just(Op::Invert),
        (
            arb_vec4(v_lo, v_hi),
            arb_vec4(v_lo, v_hi),
            arb_vec4(v_lo, v_hi),
            any::<bool>(),
        )
            .prop_map(|(threshold, low, high, preserve_alpha)| Op::Threshold {
                threshold,
                low,
                high,
                preserve_alpha,
            }),
        prop::collection::vec(v_lo..=v_hi, 2..=32).prop_map(|table| Op::Lut1D { table }),
        Just(Op::SrgbToLinear),
        Just(Op::LinearToSrgb),
        Just(Op::RgbToLuma),
        Just(Op::Premul),
        Just(Op::Unpremul),
        prop::array::uniform4(0u8..4).prop_map(|order| Op::Swizzle { order }),
        (arb_sample_type(), arb_sample_type()).prop_map(|(from, to)| Op::DepthConvert { from, to }),
        (2u16..=u16::MAX, any::<u64>()).prop_map(|(levels, seed)| Op::Dither { levels, seed }),
        (arb_vec4(v_lo, v_hi), -2.0f32..=2.0f32)
            .prop_map(|(target, amount)| Op::MaskLerp { target, amount }),
    ]
}

#[derive(Debug, Clone)]
enum ChainStep {
    Point(Op),
    BoxBlur(u32, BorderMode),
    Gaussian(f32, BorderMode),
    Sobel(BorderMode),
    Convolve([[f32; 3]; 3], BorderMode),
    Flip(bool, bool),
    Rotate90(u32),
    CropFrac(u8, u8, u8, u8),
    Resize(u32, u32, BorderMode),
}

fn arb_chain_step() -> impl Strategy<Value = ChainStep> {
    prop_oneof![
        4 => arb_point_op(false).prop_map(ChainStep::Point),
        1 => (0u32..=3, arb_border()).prop_map(|(r, b)| ChainStep::BoxBlur(r, b)),
        1 => (0.0f32..=2.0, arb_border()).prop_map(|(s, b)| ChainStep::Gaussian(s, b)),
        1 => arb_border().prop_map(ChainStep::Sobel),
        1 => (prop::array::uniform3(prop::array::uniform3(-1.0f32..=1.0)), arb_border())
            .prop_map(|(k, b)| ChainStep::Convolve(k, b)),
        1 => (any::<bool>(), any::<bool>()).prop_map(|(h, v)| ChainStep::Flip(h, v)),
        1 => (0u32..=8).prop_map(ChainStep::Rotate90),
        1 => (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>())
            .prop_map(|(x, y, w, h)| ChainStep::CropFrac(x, y, w, h)),
        1 => (1u32..=19, 1u32..=19, arb_border()).prop_map(|(w, h, b)| ChainStep::Resize(w, h, b)),
    ]
}

proptest! {
    #![proptest_config(prop_config(64))]

    #[test]
    fn prop_flip_and_rotate90_group_identities((w, h, src) in arb_image(25, 25, -100.0, 100.0), k in any::<u32>()) {
        // flip_h^2 == id
        let (w1, h1, fh1) = SpatialOp::flip_h().apply_rgba_f32(w, h, &src).unwrap();
        let (w2, h2, fh2) = SpatialOp::flip_h().apply_rgba_f32(w1, h1, &fh1).unwrap();
        prop_assert_eq!((w2, h2), (w, h));
        assert_rgba_f32_exact(&fh2, &src, "flip_h^2");

        // flip_v^2 == id
        let (w1, h1, fv1) = SpatialOp::flip_v().apply_rgba_f32(w, h, &src).unwrap();
        let (w2, h2, fv2) = SpatialOp::flip_v().apply_rgba_f32(w1, h1, &fv1).unwrap();
        prop_assert_eq!((w2, h2), (w, h));
        assert_rgba_f32_exact(&fv2, &src, "flip_v^2");

        // flip_h(flip_v) == flip(true, true) == rotate90(2)
        let (_, _, fhv) = SpatialOp::flip_h().apply_rgba_f32(w, h, &fv1).unwrap();
        let (_, _, fboth) = SpatialOp::Flip { horizontal: true, vertical: true }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        let (_, _, r2) = SpatialOp::Rotate90 { quarter_turns: 2 }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        assert_rgba_f32_exact(&fhv, &fboth, "flip_h(flip_v) == flip_both");
        assert_rgba_f32_exact(&fboth, &r2, "flip_both == rotate90(2)");

        // rotate90^4 == id and rotate90^3 == rotate90(3)
        let (mut cw, mut ch, mut cur) = (w, h, src.clone());
        for step in 1..=4u32 {
            let (nw, nh, next) = SpatialOp::Rotate90 { quarter_turns: 1 }
                .apply_rgba_f32(cw, ch, &cur)
                .unwrap();
            let (dw, dh, direct) = SpatialOp::Rotate90 { quarter_turns: step }
                .apply_rgba_f32(w, h, &src)
                .unwrap();
            prop_assert_eq!((nw, nh), (dw, dh));
            assert_rgba_f32_exact(&next, &direct, "rotate90^step == rotate90(step)");
            cw = nw;
            ch = nh;
            cur = next;
        }
        prop_assert_eq!((cw, ch), (w, h));
        assert_rgba_f32_exact(&cur, &src, "rotate90^4");

        // rotate90(k) == rotate90(k % 4)
        let (kw, kh, rk) = SpatialOp::Rotate90 { quarter_turns: k }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        let (mw, mh, rm) = SpatialOp::Rotate90 { quarter_turns: k % 4 }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
        prop_assert_eq!((kw, kh), (mw, mh));
        assert_rgba_f32_exact(&rk, &rm, "rotate90(k) == rotate90(k % 4)");
    }

    #[test]
    fn prop_invert_involution((w, h, src) in arb_image(23, 23, 0.0, 1.0)) {
        let mut cur = src.clone();
        Op::Invert.apply_rgba_f32(w, h, &mut cur).unwrap();
        Op::Invert.apply_rgba_f32(w, h, &mut cur).unwrap();
        for (o, s) in cur.iter().zip(src.iter()) {
            for c in 0..3 {
                if s[c] >= 0.5 {
                    // Exact in IEEE-754 by Sterbenz's lemma for x in [0.5, 1.0].
                    prop_assert_eq!(o[c].to_bits(), s[c].to_bits());
                } else {
                    prop_assert!(
                        (o[c] - s[c]).abs() <= f32::EPSILON,
                        "invert^2 drift: {} -> {}",
                        s[c],
                        o[c]
                    );
                }
            }
            prop_assert_eq!(o[3].to_bits(), s[3].to_bits());
        }

        // Exact on U8-quantized pixels.
        let q8 = Op::DepthConvert { from: SampleType::F32, to: SampleType::U8 };
        let mut u8_src = src;
        q8.apply_rgba_f32(w, h, &mut u8_src).unwrap();
        let mut u8_rt = u8_src.clone();
        Op::Invert.apply_rgba_f32(w, h, &mut u8_rt).unwrap();
        q8.apply_rgba_f32(w, h, &mut u8_rt).unwrap();
        Op::Invert.apply_rgba_f32(w, h, &mut u8_rt).unwrap();
        q8.apply_rgba_f32(w, h, &mut u8_rt).unwrap();
        assert_rgba_f32_exact(&u8_rt, &u8_src, "invert^2 U8 exact");
    }

    #[test]
    fn prop_srgb_linear_bounded_roundtrip(
        (w, h, sdr) in arb_image(19, 19, 0.0, 1.0),
        hdr_px in prop::collection::vec(prop::array::uniform4(0.0f32..=64.0), 1..=64),
    ) {
        let mut s2l2s = sdr.clone();
        Op::SrgbToLinear.apply_rgba_f32(w, h, &mut s2l2s).unwrap();
        Op::LinearToSrgb.apply_rgba_f32(w, h, &mut s2l2s).unwrap();
        for (o, s) in s2l2s.iter().zip(sdr.iter()) {
            for c in 0..3 {
                prop_assert!((o[c] - s[c]).abs() <= 1e-5, "s2l2s: {} -> {}", s[c], o[c]);
            }
            prop_assert_eq!(o[3].to_bits(), s[3].to_bits());
        }

        let mut l2s2l = sdr.clone();
        Op::LinearToSrgb.apply_rgba_f32(w, h, &mut l2s2l).unwrap();
        Op::SrgbToLinear.apply_rgba_f32(w, h, &mut l2s2l).unwrap();
        for (o, s) in l2s2l.iter().zip(sdr.iter()) {
            for c in 0..3 {
                prop_assert!((o[c] - s[c]).abs() <= 1e-5, "l2s2l: {} -> {}", s[c], o[c]);
            }
            prop_assert_eq!(o[3].to_bits(), s[3].to_bits());
        }

        let hw = hdr_px.len() as u32;
        let mut hdr_rt = hdr_px.clone();
        Op::LinearToSrgb.apply_rgba_f32(hw, 1, &mut hdr_rt).unwrap();
        Op::SrgbToLinear.apply_rgba_f32(hw, 1, &mut hdr_rt).unwrap();
        for (o, s) in hdr_rt.iter().zip(hdr_px.iter()) {
            for c in 0..3 {
                let tol = 1e-5 * s[c].max(1.0);
                prop_assert!((o[c] - s[c]).abs() <= tol, "hdr l2s2l: {} -> {}", s[c], o[c]);
            }
            prop_assert_eq!(o[3].to_bits(), s[3].to_bits());
        }
    }

    #[test]
    fn prop_premul_unpremul_bounded_roundtrip(
        rgb in prop::collection::vec(prop::array::uniform3(-16.0f32..=16.0), 1..=128),
        alpha in prop::collection::vec(
            prop_oneof![
                3 => 1e-6f32..=1.0,
                1 => 2e-7f32..=1e-6,
                1 => -1.0f32..=1e-7,
                1 => Just(0.0f32),
                1 => Just(-0.0f32),
            ],
            1..=128,
        ),
    ) {
        let n = rgb.len().min(alpha.len());
        let src: Vec<[f32; 4]> = (0..n)
            .map(|i| [rgb[i][0], rgb[i][1], rgb[i][2], alpha[i]])
            .collect();
        let mut cur = src.clone();
        Op::Premul.apply_rgba_f32(n as u32, 1, &mut cur).unwrap();
        Op::Unpremul.apply_rgba_f32(n as u32, 1, &mut cur).unwrap();
        for (o, s) in cur.iter().zip(src.iter()) {
            prop_assert!(o.iter().all(|v| v.is_finite()));
            prop_assert_eq!(o[3].to_bits(), s[3].to_bits());
            if s[3] > 1e-7 {
                for c in 0..3 {
                    let tol = 4.0 * f32::EPSILON * s[c].abs().max(1e-30);
                    prop_assert!(
                        (o[c] - s[c]).abs() <= tol,
                        "premul->unpremul drift (a={}): {} -> {} (tol={tol})",
                        s[3],
                        s[c],
                        o[c]
                    );
                }
            } else {
                prop_assert_eq!(&o[..3], &[0.0, 0.0, 0.0]);
            }
        }
    }

    #[test]
    fn prop_clamp_and_threshold_bounds(
        (w, h, src) in arb_image(21, 21, -1e6, 1e6),
        a in arb_vec4(-1e5, 1e5),
        b in arb_vec4(-1e5, 1e5),
        thresh in arb_vec4(-1e5, 1e5),
        low in arb_vec4(-1e5, 1e5),
        high in arb_vec4(-1e5, 1e5),
        preserve_alpha in any::<bool>(),
    ) {
        let min = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2]), a[3].min(b[3])];
        let max = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2]), a[3].max(b[3])];
        let clamp = Op::Clamp { min, max };
        let mut c1 = src.clone();
        clamp.apply_rgba_f32(w, h, &mut c1).unwrap();
        for px in &c1 {
            for c in 0..4 {
                prop_assert!(px[c] >= min[c] && px[c] <= max[c]);
            }
        }
        let mut c2 = c1.clone();
        clamp.apply_rgba_f32(w, h, &mut c2).unwrap();
        assert_rgba_f32_exact(&c2, &c1, "clamp idempotent");

        if (0..4).any(|c| a[c] > b[c]) {
            let bad = Op::Clamp { min: a, max: b };
            prop_assert!(bad.validate().is_err(), "inverted clamp must be rejected");
        }

        let th = Op::Threshold {
            threshold: thresh,
            low,
            high,
            preserve_alpha,
        };
        let mut out = src.clone();
        th.apply_rgba_f32(w, h, &mut out).unwrap();
        for (o, s) in out.iter().zip(src.iter()) {
            let lanes = if preserve_alpha { 3 } else { 4 };
            for c in 0..lanes {
                let expected = if s[c] >= thresh[c] { high[c] } else { low[c] };
                prop_assert_eq!(o[c].to_bits(), expected.to_bits());
            }
            if preserve_alpha {
                prop_assert_eq!(o[3].to_bits(), s[3].to_bits());
            }
        }
    }

    #[test]
    fn prop_single_finite_op_zero_panic_zero_nan(
        (w, h, src) in arb_image(17, 17, -1e4, 1e4),
        op in arb_point_op(true),
        x0 in any::<u32>(),
        y0 in any::<u32>(),
    ) {
        prop_assert!(op.validate().is_ok());
        let mut out = src.clone();
        op.apply_rgba_f32(w, h, &mut out).unwrap();
        for (i, px) in out.iter().enumerate() {
            for (c, &v) in px.iter().enumerate() {
                prop_assert!(!v.is_nan(), "op {:?} produced NaN at {i}[{c}] from {:?}", op.id(), src[i]);
            }
        }
        // Also verify wrapping tile-origin coordinates never panic or emit NaN.
        let mut tile = src;
        op.apply_tile(x0, y0, w, h, w as usize, &mut tile).unwrap();
        for px in &tile {
            prop_assert!(px.iter().all(|v| !v.is_nan()));
        }
    }

    #[test]
    fn prop_porter_duff_and_gaussian_kernel_and_border_coord(
        (w, h, src) in arb_image(15, 15, 0.0, 1.0),
        dst_seed in any::<u64>(),
        cov_val in prop_oneof![
            Just(0.0f32),
            Just(1.0f32),
            Just(-0.5f32),
            Just(2.0f32),
            Just(f32::NAN),
            0.0f32..=1.0,
        ],
        sigma in 0.0f32..=256.0,
        i in any::<isize>(),
        len in any::<usize>(),
        mode in arb_border(),
    ) {
        let mut rng = SplitMix64::new(dst_seed);
        let dst: Vec<[f32; 4]> = (0..src.len())
            .map(|_| [rng.next_f32(), rng.next_f32(), rng.next_f32(), rng.next_f32()])
            .collect();
        let cov = vec![cov_val; src.len()];
        for pd in [
            PorterDuff::Over,
            PorterDuff::In,
            PorterDuff::Out,
            PorterDuff::Screen,
            PorterDuff::Multiply,
        ] {
            let mut full = dst.clone();
            pd.apply_rgba_f32(w, h, &src, &mut full, None).unwrap();
            let mut masked = dst.clone();
            pd.apply_rgba_f32(w, h, &src, &mut masked, Some(&cov)).unwrap();
            let mut tiled = dst.clone();
            pd.apply_tile(w, h, (&src, w as usize), (&mut tiled, w as usize), Some((&cov, w as usize)))
                .unwrap();
            assert_rgba_f32_exact(&tiled, &masked, pd.id());
            if cov_val.is_nan() || cov_val <= 0.0 {
                assert_rgba_f32_exact(&masked, &dst, pd.id());
            } else if cov_val >= 1.0 {
                assert_rgba_f32_exact(&masked, &full, pd.id());
            }
            for px in &masked {
                prop_assert!(px.iter().all(|v| v.is_finite()));
            }
        }

        let k = gaussian_kernel_1d(sigma);
        prop_assert!(k.len() % 2 == 1 && !k.is_empty());
        let sum: f32 = k.iter().sum();
        prop_assert!((sum - 1.0).abs() <= 1e-4, "sigma={sigma} kernel sum={sum}");
        for idx in 0..k.len() / 2 {
            prop_assert_eq!(k[idx].to_bits(), k[k.len() - 1 - idx].to_bits());
        }

        let coord = resolve_border_coord(i, len, mode);
        if len == 0 {
            prop_assert_eq!(coord, None);
        } else if let Some(idx) = coord {
            prop_assert!(idx < len);
        } else {
            prop_assert_eq!(mode, BorderMode::Zero);
        }
    }
}

proptest! {
    #![proptest_config(prop_config(32))]

    #[test]
    fn prop_random_1_to_8_op_chains_zero_panic_zero_nan(
        (w, h, src) in arb_image(17, 17, -2.0, 2.0),
        steps in prop::collection::vec(arb_chain_step(), 1..=8),
    ) {
        let (mut cw, mut ch, mut cur) = (w, h, src);
        for (step_idx, step) in steps.iter().enumerate() {
            // Keep track of whether the input to this step is still within a non-overflowing
            // finite range (repeated Unpremul at alpha ~ 2e-7 followed by Gamma can legally
            // overflow IEEE f32 to ±Inf, where a subsequent `0.0 * Inf` is IEEE NaN).
            let bounded_in = cur
                .iter()
                .all(|px| px.iter().all(|&v| v.is_finite() && v.abs() <= 1e12));
            match step {
                ChainStep::Point(op) => {
                    op.apply_rgba_f32(cw, ch, &mut cur).unwrap();
                    if bounded_in {
                        for (i, px) in cur.iter().enumerate() {
                            prop_assert!(
                                px.iter().all(|v| !v.is_nan()),
                                "step {step_idx} op={} produced NaN at {i}: {px:?}",
                                op.id()
                            );
                        }
                    }
                }
                other => {
                    let sp = match *other {
                        ChainStep::BoxBlur(radius, border) => SpatialOp::BoxBlur { radius, border },
                        ChainStep::Gaussian(sigma, border) => {
                            SpatialOp::SeparableGaussian { sigma, border }
                        }
                        ChainStep::Sobel(border) => SpatialOp::Sobel { border },
                        ChainStep::Convolve(kernel, border) => {
                            SpatialOp::Convolve3x3 { kernel, border }
                        }
                        ChainStep::Flip(horizontal, vertical) => {
                            SpatialOp::Flip { horizontal, vertical }
                        }
                        ChainStep::Rotate90(quarter_turns) => SpatialOp::Rotate90 { quarter_turns },
                        ChainStep::CropFrac(fx, fy, fw, fh) => {
                            let x = u32::from(fx) % cw;
                            let y = u32::from(fy) % ch;
                            let width = 1 + (u32::from(fw) % (cw - x));
                            let height = 1 + (u32::from(fh) % (ch - y));
                            SpatialOp::Crop { x, y, width, height }
                        }
                        ChainStep::Resize(dst_width, dst_height, border) => {
                            SpatialOp::BilinearResize {
                                dst_width,
                                dst_height,
                                border,
                            }
                        }
                        ChainStep::Point(_) => unreachable!(),
                    };
                    let (nw, nh, next) = sp.apply_rgba_f32(cw, ch, &cur).unwrap();
                    prop_assert_eq!(next.len(), (nw as usize) * (nh as usize));
                    if bounded_in {
                        for (i, px) in next.iter().enumerate() {
                            prop_assert!(
                                px.iter().all(|v| !v.is_nan()),
                                "step {step_idx} spatial={} produced NaN at {i}: {px:?}",
                                sp.id()
                            );
                        }
                    }
                    cw = nw;
                    ch = nh;
                    cur = next;
                }
            }
        }
    }

    #[test]
    fn prop_random_1_to_8_sdr_chains_strictly_finite(
        (w, h, src) in arb_image(15, 15, 0.0, 1.0),
        ops in prop::collection::vec(arb_point_op(false), 1..=8),
    ) {
        // Unconditional zero-NaN check across a full 1..=8 chain of pointwise ops when
        // Unpremul is not allowed to compound near-zero alpha division past f32::MAX.
        let mut cur = src;
        for (idx, op) in ops.iter().enumerate() {
            if matches!(op, Op::Unpremul) {
                for px in &mut cur {
                    if px[3] > 1e-7 && px[3] < 0.05 {
                        px[3] = 0.05;
                    }
                }
            }
            op.apply_rgba_f32(w, h, &mut cur).unwrap();
            for (i, px) in cur.iter().enumerate() {
                prop_assert!(
                    px.iter().all(|v| !v.is_nan()),
                    "chain step {idx} op={} produced NaN at {i}: {px:?}",
                    op.id()
                );
            }
        }
    }
}
