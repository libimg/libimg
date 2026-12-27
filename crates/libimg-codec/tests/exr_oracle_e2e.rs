#![cfg(feature = "exr")]
#![forbid(unsafe_code)]

//! Public-API end-to-end OpenEXR conformance and differential oracle suite
//! against `exr 1.74` and `image 0.25` (zero internal/private-helper tests).

use std::io::Cursor;

use exr::image::{Levels, RipMaps};
use exr::math::RoundingMode;
use exr::prelude::{
    AnyChannel, AnyChannels, Blocks, Compression, Encoding, FlatSamples, Image as ExrImage,
    ImageAttributes, IntegerBounds, Layer, LayerAttributes, LineOrder, ReadChannels as _,
    ReadLayers as _, SmallVec, Text, Vec2, WritableImage, f16 as ExrF16, read,
};
use image::ImageDecoder as _;
use libimg_codec::preflight::{check_container_prefix_preflight, check_container_preflight};
use libimg_codec::{
    CodecFormat, ContainerKind, ExrCompression, ExrEncodeOptions, decode_auto, decode_exr,
    encode_exr, encode_exr_with_options,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ImageSpec, ImgError, PixelFormat,
    ResourceBudget, SampleType,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn sample_at(samples: &FlatSamples, idx: usize) -> f32 {
    match samples {
        FlatSamples::F16(v) => v[idx].to_f32(),
        FlatSamples::F32(v) => v[idx],
        FlatSamples::U32(v) => v[idx] as f32,
    }
}

/// Decode an EXR container via the `exr 1.74` public API into display-window
/// `RGBA_F32` using the same first-eligible-layer selection rule as `decode_exr`.
fn oracle_decode_rgba(bytes: &[u8], pedantic: bool) -> (u32, u32, bool, Vec<f32>) {
    let builder = read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .all_layers()
        .all_attributes()
        .non_parallel();
    let img = if pedantic {
        builder
            .pedantic()
            .from_buffered(Cursor::new(bytes))
            .expect("exr 1.74 pedantic oracle decode failed")
    } else {
        builder
            .from_buffered(Cursor::new(bytes))
            .expect("exr 1.74 oracle decode failed")
    };

    let disp = img.attributes.display_window;
    let dw = disp.size.width();
    let dh = disp.size.height();
    let mut out = vec![0.0f32; dw * dh * 4];

    for layer in &img.layer_data {
        let list = &layer.channel_data.list;
        let find = |n: &[u8]| list.iter().find(|c| c.name.bytes() == n);
        let (r, g, b, a, y) = (find(b"R"), find(b"G"), find(b"B"), find(b"A"), find(b"Y"));
        let (lw, lh) = (layer.size.width(), layer.size.height());
        let ox = i64::from(layer.attributes.layer_position.x()) - i64::from(disp.position.x());
        let oy = i64::from(layer.attributes.layer_position.y()) - i64::from(disp.position.y());

        if let (Some(rc), Some(gc), Some(bc)) = (r, g, b) {
            for sy in 0..lh {
                let dy = sy as i64 + oy;
                if dy < 0 || dy >= dh as i64 {
                    continue;
                }
                for sx in 0..lw {
                    let dx = sx as i64 + ox;
                    if dx < 0 || dx >= dw as i64 {
                        continue;
                    }
                    let si = sy * lw + sx;
                    let di = (dy as usize * dw + dx as usize) * 4;
                    out[di] = sample_at(&rc.sample_data, si);
                    out[di + 1] = sample_at(&gc.sample_data, si);
                    out[di + 2] = sample_at(&bc.sample_data, si);
                    out[di + 3] = a.map_or(1.0, |ac| sample_at(&ac.sample_data, si));
                }
            }
            return (dw as u32, dh as u32, a.is_some(), out);
        }
        let gray = y.or_else(|| if list.len() == 1 { list.first() } else { None });
        if let Some(gc) = gray {
            for sy in 0..lh {
                let dy = sy as i64 + oy;
                if dy < 0 || dy >= dh as i64 {
                    continue;
                }
                for sx in 0..lw {
                    let dx = sx as i64 + ox;
                    if dx < 0 || dx >= dw as i64 {
                        continue;
                    }
                    let v = sample_at(&gc.sample_data, sy * lw + sx);
                    let di = (dy as usize * dw + dx as usize) * 4;
                    out[di..di + 4].copy_from_slice(&[v, v, v, 1.0]);
                }
            }
            return (dw as u32, dh as u32, false, out);
        }
    }
    panic!("oracle found no eligible layer");
}

fn assert_f32_exact(got: &[f32], exp: &[f32], label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{label}[{i}]: got {g} (0x{:08x}), exp {e} (0x{:08x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
}

fn f16_ordered(h: u16) -> i32 {
    if (h & 0x8000) != 0 {
        -i32::from(h & 0x7fff)
    } else {
        i32::from(h)
    }
}

/// Assert `got` matches `exp` within `max_f16_ulp` binary16 ULPs (used for
/// `DWAA`/`DWAB` where `0.5 * cos(k * pi / 16)` vs `3.14159` or FMA rounding
/// can shift an `f16` value by 1 ULP before `toLinear`, which scales by ~2.2x).
fn assert_f32_close_f16_ulp(got: &[f32], exp: &[f32], max_ulp: i32, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else if g.to_bits() == e.to_bits() {
            continue;
        } else if e.is_infinite() || g.is_infinite() {
            let gh = ExrF16::from_f32(g).to_bits();
            let eh = ExrF16::from_f32(e).to_bits();
            let diff = (f16_ordered(gh) - f16_ordered(eh)).abs();
            assert!(
                diff <= max_ulp,
                "{label}[{i}]: inf mismatch got {g} (0x{gh:04x}) vs exp {e} (0x{eh:04x})"
            );
        } else {
            let gh = ExrF16::from_f32(g).to_bits();
            let eh = ExrF16::from_f32(e).to_bits();
            let diff = (f16_ordered(gh) - f16_ordered(eh)).abs();
            assert!(
                diff <= max_ulp,
                "{label}[{i}]: got {g} (0x{gh:04x}) vs exp {e} (0x{eh:04x}), ulp_diff={diff} > {max_ulp}"
            );
        }
    }
}

fn check_vs_oracle(bytes: &[u8], budget: &ResourceBudget, max_f16_ulp: Option<i32>, label: &str) {
    let dec = decode_exr(bytes, budget).unwrap_or_else(|e| panic!("{label}: decode_exr: {e}"));
    let dec_simd = libimg_codec::PreflightedBytes::check(bytes, budget)
        .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Exr, true))
        .unwrap_or_else(|e| panic!("{label}: decode_format_with_simd: {e}"));
    assert_eq!(dec_simd.data, dec.data, "{label}: simd vs scalar mismatch");
    let (ow, oh, has_alpha, exp) = oracle_decode_rgba(bytes, false);
    assert_eq!((dec.spec.width, dec.spec.height), (ow, oh), "{label}: dims");
    assert_eq!(dec.spec.format, PixelFormat::RGBA_F32, "{label}: format");
    assert_eq!(
        dec.spec.color.alpha,
        if has_alpha {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        "{label}: alpha mode"
    );
    let got = dec.samples_f32().unwrap();
    match max_f16_ulp {
        None => assert_f32_exact(&got, &exp, label),
        Some(ulp) => assert_f32_close_f16_ulp(&got, &exp, ulp, label),
    }
}

fn write_single_layer(
    w: usize,
    h: usize,
    encoding: Encoding,
    channels: Vec<AnyChannel<FlatSamples>>,
) -> Vec<u8> {
    let layer = Layer::new(
        (w, h),
        LayerAttributes::named("main"),
        encoding,
        AnyChannels::sort(SmallVec::from_vec(channels)),
    );
    let mut buf = Vec::new();
    ExrImage::from_layer(layer)
        .write()
        .non_parallel()
        .to_buffered(Cursor::new(&mut buf))
        .expect("exr 1.74 write failed");
    buf
}

fn smooth_hdr_planes(w: usize, h: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut r = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let mut a = Vec::with_capacity(n);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            // Smooth waves with HDR highlights (> 1.0) and a flat corner for B44A/RLE/DC-only.
            if x < 8 && y < 8 {
                r.push(0.25);
                g.push(0.5);
                b.push(1.5);
                a.push(1.0);
            } else {
                r.push(0.1 + 1.8 * (fx * 6.0).sin().abs() + 0.3 * fy);
                g.push(0.05 + 1.2 * (fy * 5.0).cos().abs() + 0.4 * fx);
                b.push(0.2 + 3.0 * fx * fy);
                a.push(if (x / 4 + y / 4) % 2 == 0 { 1.0 } else { 0.5 });
            }
        }
    }
    (r, g, b, a)
}

fn all_ten_compressions() -> [Compression; 10] {
    [
        Compression::Uncompressed,
        Compression::RLE,
        Compression::ZIP1,
        Compression::ZIP16,
        Compression::PIZ,
        Compression::PXR24,
        Compression::B44,
        Compression::B44A,
        Compression::DWAA(Some(45.0)),
        Compression::DWAB(Some(45.0)),
    ]
}

fn tol_for(comp: Compression) -> Option<i32> {
    match comp {
        Compression::DWAA(_) | Compression::DWAB(_) => Some(4),
        _ => None,
    }
}

/// Inspect a single-part scanline EXR's chunk payloads and return `true` if
/// their combined byte size is strictly smaller than `raw_total_bytes`.
fn has_compressed_chunk(bytes: &[u8], raw_total_bytes: usize) -> bool {
    let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(bytes), false).unwrap();
    let count = meta.headers[0].chunk_count;
    let table_start = find_single_part_header_end(bytes);
    let mut sum = 0usize;
    for i in 0..count {
        let off = u64::from_le_bytes(
            bytes[table_start + i * 8..table_start + (i + 1) * 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let dsz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        sum += dsz;
    }
    sum < raw_total_bytes
}

#[test]
fn e2e_all_ten_compressions_scanline_half_float_uint_vs_exr_oracle() {
    let budget = ResourceBudget::default();

    for &(w, h) in &[(1usize, 1usize), (3, 5), (17, 19), (37, 35), (64, 64)] {
        let (r, g, b, a) = smooth_hdr_planes(w, h);
        let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());
        let to_u =
            |v: &[f32], mul: f32| FlatSamples::U32(v.iter().map(|&x| (x * mul) as u32).collect());

        for comp in all_ten_compressions() {
            let enc = Encoding {
                compression: comp,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            };
            let tol = tol_for(comp);

            // HALF RGBA
            let buf_h = write_single_layer(
                w,
                h,
                enc,
                vec![
                    AnyChannel::new("R", to_h(&r)),
                    AnyChannel::new("G", to_h(&g)),
                    AnyChannel::new("B", to_h(&b)),
                    AnyChannel::new("A", to_h(&a)),
                ],
            );
            if (w, h) == (64, 64) && comp != Compression::Uncompressed {
                assert!(
                    has_compressed_chunk(&buf_h, w * h * 8),
                    "expected {comp:?} 64x64 HALF RGBA to actually compress"
                );
            }
            check_vs_oracle(&buf_h, &budget, tol, &format!("scan {comp:?} f16 {w}x{h}"));

            // FLOAT RGBA
            let buf_f = write_single_layer(
                w,
                h,
                enc,
                vec![
                    AnyChannel::new("R", FlatSamples::F32(r.clone())),
                    AnyChannel::new("G", FlatSamples::F32(g.clone())),
                    AnyChannel::new("B", FlatSamples::F32(b.clone())),
                    AnyChannel::new("A", FlatSamples::F32(a.clone())),
                ],
            );
            check_vs_oracle(&buf_f, &budget, tol, &format!("scan {comp:?} f32 {w}x{h}"));

            // UINT RGBA (on DWA, R/G/B are UNKNOWN and A is RLE; lossless everywhere)
            let buf_u = write_single_layer(
                w,
                h,
                enc,
                vec![
                    AnyChannel::new("R", to_u(&r, 100.0)),
                    AnyChannel::new("G", to_u(&g, 1000.0)),
                    AnyChannel::new("B", to_u(&b, 10_000.0)),
                    AnyChannel::new("A", to_u(&a, 2.0)),
                ],
            );
            check_vs_oracle(&buf_u, &budget, None, &format!("scan {comp:?} u32 {w}x{h}"));

            // Mixed sample types (R: HALF, G: FLOAT, B: UINT, A: HALF)
            let buf_m = write_single_layer(
                w,
                h,
                enc,
                vec![
                    AnyChannel::new("R", to_h(&r)),
                    AnyChannel::new("G", FlatSamples::F32(g.clone())),
                    AnyChannel::new("B", to_u(&b, 50.0)),
                    AnyChannel::new("A", to_h(&a)),
                ],
            );
            check_vs_oracle(&buf_m, &budget, tol, &format!("scan {comp:?} mix {w}x{h}"));
        }
    }

    // DWAB crossing the 256-line scanline block boundary + multiple DWA quality levels.
    let (w, h) = (19usize, 260usize);
    let (r, g, b, a) = smooth_hdr_planes(w, h);
    let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());
    for comp in [
        Compression::DWAA(Some(0.0)),
        Compression::DWAA(Some(200.0)),
        Compression::DWAB(None),
        Compression::DWAB(Some(45.0)),
        Compression::DWAB(Some(150.0)),
    ] {
        let buf = write_single_layer(
            w,
            h,
            Encoding {
                compression: comp,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
            vec![
                AnyChannel::new("R", to_h(&r)),
                AnyChannel::new("G", to_h(&g)),
                AnyChannel::new("B", to_h(&b)),
                AnyChannel::new("A", to_h(&a)),
            ],
        );
        if comp != Compression::DWAA(Some(0.0)) {
            assert!(
                has_compressed_chunk(&buf, w * h * 8),
                "expected {comp:?} 19x260 to compress"
            );
        }
        check_vs_oracle(&buf, &budget, Some(4), &format!("dwa {comp:?} 19x260"));
    }

    // PXR24 with negative, NaN, +/-Inf, -0.0, subnormals, and large U32 values.
    let (pw, ph) = (32usize, 17usize);
    let mut pr = Vec::with_capacity(pw * ph);
    let mut pg = Vec::with_capacity(pw * ph);
    let mut pb = Vec::with_capacity(pw * ph);
    for i in 0..pw * ph {
        pr.push(match i % 8 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 1e-40,
            5 => -1234.567,
            6 => 0.0,
            _ => (i as f32) * 0.03125,
        });
        pg.push(ExrF16::from_bits(((i * 13) & 0xffff) as u16));
        pb.push(if i % 3 == 0 {
            u32::MAX - (i as u32)
        } else {
            i as u32 * 7
        });
    }
    let pxr_buf = write_single_layer(
        pw,
        ph,
        Encoding {
            compression: Compression::PXR24,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![
            AnyChannel::new("R", FlatSamples::F32(pr)),
            AnyChannel::new("G", FlatSamples::F16(pg)),
            AnyChannel::new("B", FlatSamples::U32(pb)),
        ],
    );
    assert!(has_compressed_chunk(&pxr_buf, pw * ph * 10));
    check_vs_oracle(&pxr_buf, &budget, None, "pxr24 specials");
}

#[test]
fn e2e_channel_layouts_extra_channels_plinear_and_dwa_variants() {
    let budget = ResourceBudget::default();

    // Gray (Y), single non-Y (depth), RGB, RGBA + extra channels (incl. prefixed CSC sets & long name).
    let (w, h) = (32usize, 32usize);
    let (r, g, b, a) = smooth_hdr_planes(w, h);
    let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());
    let z_f32: Vec<f32> = (0..w * h).map(|i| (i % 16) as f32 * 0.5).collect();
    let id_u32: Vec<u32> = (0..w * h).map(|i| (i / 8) as u32).collect();
    let long_name = "custom_extra_channel_name_exceeding_thirty_one_bytes";

    for comp in all_ten_compressions() {
        let enc = Encoding {
            compression: comp,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        };
        let tol = tol_for(comp);

        // Y (Gray)
        let buf_y = write_single_layer(w, h, enc, vec![AnyChannel::new("Y", to_h(&r))]);
        check_vs_oracle(&buf_y, &budget, tol, &format!("layout Y {comp:?}"));

        // Single non-Y channel (UNKNOWN in DWA)
        let buf_d = write_single_layer(
            w,
            h,
            enc,
            vec![AnyChannel::new("depth", FlatSamples::F32(z_f32.clone()))],
        );
        check_vs_oracle(&buf_d, &budget, None, &format!("layout depth {comp:?}"));

        // RGB + extra channels including long name, UINT id, and prefixed RGB sets.
        let buf_extra = write_single_layer(
            w,
            h,
            enc,
            vec![
                AnyChannel::new("R", to_h(&r)),
                AnyChannel::new("G", to_h(&g)),
                AnyChannel::new("B", to_h(&b)),
                AnyChannel::new("A", to_h(&a)),
                AnyChannel::new("Z", FlatSamples::F32(z_f32.clone())),
                AnyChannel::new("id", FlatSamples::U32(id_u32.clone())),
                AnyChannel::new(long_name, to_h(&a)),
                AnyChannel::new("A.R", to_h(&b)),
                AnyChannel::new("A.G", to_h(&r)),
                AnyChannel::new("A.B", to_h(&g)),
                AnyChannel::new("diffuse.R", to_h(&g)),
                AnyChannel::new("diffuse.G", to_h(&b)),
                AnyChannel::new("diffuse.B", to_h(&r)),
            ],
        );
        check_vs_oracle(&buf_extra, &budget, tol, &format!("layout extra {comp:?}"));

        // [N, Y, Z] selects Y
        let buf_nyz = write_single_layer(
            w,
            h,
            enc,
            vec![
                AnyChannel::new("N", to_h(&g)),
                AnyChannel::new("Y", to_h(&r)),
                AnyChannel::new("Z", FlatSamples::U32(id_u32.clone())),
            ],
        );
        check_vs_oracle(&buf_nyz, &budget, tol, &format!("layout NYZ {comp:?}"));
    }

    // [N, Z] (no RGB, no Y, >1 channel) -> UnsupportedFeature.
    let buf_nz = write_single_layer(
        4,
        4,
        Encoding::UNCOMPRESSED,
        vec![
            AnyChannel::new("N", FlatSamples::F32(vec![1.0; 16])),
            AnyChannel::new("Z", FlatSamples::F32(vec![2.0; 16])),
        ],
    );
    assert!(matches!(
        decode_exr(&buf_nz, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // B44 & B44A with pLinear=true and pLinear=false, inline (13x11) and LUT (128x32) paths,
    // including negative, zero, HDR, and flat 4x4 blocks.
    for &(bw, bh) in &[(13usize, 11usize), (128, 32)] {
        let mut r_h = Vec::with_capacity(bw * bh);
        let mut g_h = Vec::with_capacity(bw * bh);
        let mut b_h = Vec::with_capacity(bw * bh);
        for y in 0..bh {
            for x in 0..bw {
                if x < 8 && y < 8 {
                    r_h.push(ExrF16::from_f32(0.0));
                    g_h.push(ExrF16::from_f32(2.0));
                    b_h.push(ExrF16::from_f32(-1.5));
                } else {
                    let v = ((x as f32) * 0.15 - (y as f32) * 0.1) - 1.0;
                    r_h.push(ExrF16::from_f32(v));
                    g_h.push(ExrF16::from_f32(v.abs() * 3.0));
                    b_h.push(ExrF16::from_f32((x % 5) as f32 * 0.5));
                }
            }
        }
        for comp in [Compression::B44, Compression::B44A] {
            for p_linear in [false, true] {
                let mk = |name: &str, data: Vec<ExrF16>| {
                    let mut ch = AnyChannel::new(name, FlatSamples::F16(data));
                    ch.quantize_linearly = p_linear;
                    ch
                };
                let buf = write_single_layer(
                    bw,
                    bh,
                    Encoding {
                        compression: comp,
                        blocks: Blocks::ScanLines,
                        line_order: LineOrder::Increasing,
                    },
                    vec![
                        mk("R", r_h.clone()),
                        mk("G", g_h.clone()),
                        mk("B", b_h.clone()),
                    ],
                );
                assert!(has_compressed_chunk(&buf, bw * bh * 6));
                check_vs_oracle(
                    &buf,
                    &budget,
                    None,
                    &format!("{comp:?} pLinear={p_linear} {bw}x{bh}"),
                );
            }
        }
    }

    // DWA standalone Y with pLinear=true/false, negative & super-white HDR, and LUT (128x32) vs inline (64x32).
    for &(dw, dh) in &[(64usize, 32usize), (128, 32)] {
        let vals: Vec<ExrF16> = (0..dw * dh)
            .map(|i| {
                let x = (i % dw) as f32 / dw as f32;
                let y = (i / dw) as f32 / dh as f32;
                ExrF16::from_f32((x - 0.3) * 8.0 + (y * 3.0).sin() * 2.0)
            })
            .collect();
        for p_linear in [false, true] {
            let mut ch = AnyChannel::new("Y", FlatSamples::F16(vals.clone()));
            ch.quantize_linearly = p_linear;
            let buf = write_single_layer(
                dw,
                dh,
                Encoding {
                    compression: Compression::DWAA(Some(45.0)),
                    blocks: Blocks::ScanLines,
                    line_order: LineOrder::Increasing,
                },
                vec![ch],
            );
            assert!(has_compressed_chunk(&buf, dw * dh * 2));
            check_vs_oracle(
                &buf,
                &budget,
                Some(4),
                &format!("dwaa Y pLinear={p_linear} {dw}x{dh}"),
            );
        }
    }

    // DWA CSC prefix ordering when `A.B` sorts alphabetically before `B` (no `A` channel).
    let buf_csc_order = write_single_layer(
        w,
        h,
        Encoding {
            compression: Compression::DWAA(Some(45.0)),
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![
            AnyChannel::new("A.R", to_h(&b)),
            AnyChannel::new("A.G", to_h(&r)),
            AnyChannel::new("A.B", to_h(&g)),
            AnyChannel::new("R", to_h(&r)),
            AnyChannel::new("G", to_h(&g)),
            AnyChannel::new("B", to_h(&b)),
        ],
    );
    assert!(has_compressed_chunk(&buf_csc_order, w * h * 12));
    check_vs_oracle(
        &buf_csc_order,
        &budget,
        Some(4),
        "dwaa csc prefix A.* before RGB",
    );

    // Synthetic DWA v1 (legacy rules, no inline rule table) with AC_DEFLATE (mode 1)
    // and EOB (0xff00) + zero-run (0xff02), cross-checked against exr 1.74.
    let dwa_v1 = build_synthetic_dwa_v1_deflate_16x16();
    check_vs_oracle(&dwa_v1, &budget, Some(4), "dwa v1 legacy rules AC_DEFLATE");

    // Synthetic DWA v0 (legacy rules, zero-run 0xff3f without EOB) with AC_DEFLATE.
    let dwa_v0 = build_synthetic_dwa_v0_deflate_16x16();
    check_vs_oracle(&dwa_v0, &budget, Some(4), "dwa v0 legacy rules AC_DEFLATE");
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    use std::io::Write as _;
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn exr_zip_compress(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let half = n.div_ceil(2);
    let mut tmp = vec![0u8; n];
    for (i, &b) in data.iter().enumerate() {
        if i % 2 == 0 {
            tmp[i / 2] = b;
        } else {
            tmp[half + i / 2] = b;
        }
    }
    if n > 0 {
        let mut prev = tmp[0];
        for s in &mut tmp[1..] {
            let cur = *s;
            *s = cur.wrapping_sub(prev).wrapping_add(128);
            prev = cur;
        }
    }
    zlib_compress(&tmp)
}

fn push_attr(out: &mut Vec<u8>, name: &[u8], ty: &[u8], val: &[u8]) {
    out.extend_from_slice(name);
    out.push(0);
    out.extend_from_slice(ty);
    out.push(0);
    out.extend_from_slice(&(val.len() as u32).to_le_bytes());
    out.extend_from_slice(val);
}

fn build_single_scanline_exr(
    w: u32,
    h: u32,
    comp: u8,
    channels: &[(&[u8], i32, u8)],
    chunk_payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01]);
    out.extend_from_slice(&2u32.to_le_bytes());
    let mut chlist = Vec::new();
    for &(name, ptype, plin) in channels {
        chlist.extend_from_slice(name);
        chlist.push(0);
        chlist.extend_from_slice(&ptype.to_le_bytes());
        chlist.extend_from_slice(&[plin, 0, 0, 0]);
        chlist.extend_from_slice(&1i32.to_le_bytes());
        chlist.extend_from_slice(&1i32.to_le_bytes());
    }
    chlist.push(0);
    let mut bx = [0u8; 16];
    bx[8..12].copy_from_slice(&((w - 1) as i32).to_le_bytes());
    bx[12..16].copy_from_slice(&((h - 1) as i32).to_le_bytes());
    push_attr(&mut out, b"channels", b"chlist", &chlist);
    push_attr(&mut out, b"compression", b"compression", &[comp]);
    push_attr(&mut out, b"dataWindow", b"box2i", &bx);
    push_attr(&mut out, b"displayWindow", b"box2i", &bx);
    push_attr(&mut out, b"lineOrder", b"lineOrder", &[0]);
    push_attr(
        &mut out,
        b"pixelAspectRatio",
        b"float",
        &1.0f32.to_le_bytes(),
    );
    push_attr(&mut out, b"screenWindowCenter", b"v2f", &[0u8; 8]);
    push_attr(
        &mut out,
        b"screenWindowWidth",
        b"float",
        &1.0f32.to_le_bytes(),
    );
    out.push(0);
    let chunk_off = (out.len() + 8) as u64;
    out.extend_from_slice(&chunk_off.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&(chunk_payload.len() as i32).to_le_bytes());
    out.extend_from_slice(chunk_payload);
    out
}

fn build_synthetic_dwa_deflate_16x16(version: u64, use_eob: bool) -> Vec<u8> {
    // 16x16 HALF RGB -> 2x2 = 4 blocks per channel, 12 blocks total (raw = 1536 B).
    let mut dc_bytes = Vec::new();
    for comp in 0..3 {
        for blk in 0..4 {
            let v = match comp {
                0 => 4.0 + blk as f32 * 0.5,
                1 => -0.25 + blk as f32 * 0.1,
                _ => 0.3 - blk as f32 * 0.1,
            };
            dc_bytes.extend_from_slice(&ExrF16::from_f32(v).to_bits().to_le_bytes());
        }
    }
    let mut ac_words: Vec<u16> = Vec::new();
    for blk in 0..4 {
        for comp in 0..3 {
            if blk == 0 && comp == 0 {
                // Skip 2 zeros, emit 1 AC coeff at zigzag 3, then finish remaining 60.
                ac_words.push(0xff02);
                ac_words.push(ExrF16::from_f32(0.75).to_bits());
                ac_words.push(if use_eob { 0xff00 } else { 0xff00 | 60 });
            } else {
                ac_words.push(if use_eob { 0xff00 } else { 0xff00 | 63 });
            }
        }
    }
    let ac_raw: Vec<u8> = ac_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ac_comp = zlib_compress(&ac_raw);
    let dc_comp = exr_zip_compress(&dc_bytes);
    let hdr: [u64; 11] = [
        version,
        0,
        0,
        ac_comp.len() as u64,
        dc_comp.len() as u64,
        0,
        0,
        0,
        ac_words.len() as u64,
        12,
        1, // AC_DEFLATE
    ];
    let mut payload = Vec::new();
    for f in hdr {
        payload.extend_from_slice(&f.to_le_bytes());
    }
    payload.extend_from_slice(&ac_comp);
    payload.extend_from_slice(&dc_comp);
    assert!(payload.len() < 16 * 16 * 6);
    build_single_scanline_exr(
        16,
        16,
        8,
        &[(b"B", 1, 0), (b"G", 1, 0), (b"R", 1, 0)],
        &payload,
    )
}

fn build_synthetic_dwa_v1_deflate_16x16() -> Vec<u8> {
    build_synthetic_dwa_deflate_16x16(1, true)
}

fn build_synthetic_dwa_v0_deflate_16x16() -> Vec<u8> {
    build_synthetic_dwa_deflate_16x16(0, false)
}

#[test]
fn e2e_piz_16bit_wavelet_all_65536_half_values_and_huffman_edges() {
    let budget = ResourceBudget::default();

    // 1. Exhaustive all-65536 binary16 bit patterns (256x256 Y) via Uncompressed & PIZ.
    let all_h: Vec<ExrF16> = (0u32..65_536)
        .map(|b| ExrF16::from_bits(b as u16))
        .collect();
    let raw_h: Vec<u8> = all_h
        .iter()
        .flat_map(|h| h.to_bits().to_ne_bytes())
        .collect();
    let fmt16 =
        PixelFormat::new(ChannelLayout::Gray, SampleType::F16, BitDepth::B16, false).unwrap();
    let spec16 = ImageSpec::new(256, 256, fmt16).unwrap();
    for comp in [ExrCompression::Uncompressed, ExrCompression::Piz] {
        let enc = encode_exr_with_options(&spec16, &raw_h, ExrEncodeOptions { compression: comp })
            .unwrap();
        let dec = decode_exr(&enc, &budget).unwrap();
        let got = dec.samples_f32().unwrap();
        for (b, &hf) in all_h.iter().enumerate() {
            let e = hf.to_f32();
            let g = got[b * 4];
            if e.is_nan() {
                assert!(
                    g.is_nan(),
                    "f16 0x{b:04x} ({comp:?}): expected NaN, got {g}"
                );
            } else {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "f16 0x{b:04x} ({comp:?}): got 0x{:08x}, exp 0x{:08x}",
                    g.to_bits(),
                    e.to_bits()
                );
            }
        }
    }

    // 2. PIZ 16-bit modulo Haar wavelet (max_val >= 16384 in a single 32-line block!).
    //    601x31 odd dims -> 18,631 distinct sequential values (0..18631), compresses well
    //    because adjacent differences are constant!
    let (w, h) = (601usize, 31usize);
    let ramp: Vec<ExrF16> = (0..w * h).map(|i| ExrF16::from_bits(i as u16)).collect();
    let exr_piz16 = write_single_layer(
        w,
        h,
        Encoding {
            compression: Compression::PIZ,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![AnyChannel::new("Y", FlatSamples::F16(ramp.clone()))],
    );
    assert!(
        has_compressed_chunk(&exr_piz16, w * h * 2),
        "expected 601x31 16-bit PIZ ramp to compress"
    );
    check_vs_oracle(&exr_piz16, &budget, None, "piz wdec16 exr->libimg");

    let ramp_bytes: Vec<u8> = ramp
        .iter()
        .flat_map(|v| v.to_bits().to_ne_bytes())
        .collect();
    let ramp_spec = ImageSpec::new(w as u32, h as u32, fmt16).unwrap();
    let our_piz16 = encode_exr_with_options(
        &ramp_spec,
        &ramp_bytes,
        ExrEncodeOptions {
            compression: ExrCompression::Piz,
        },
    )
    .unwrap();
    assert!(
        has_compressed_chunk(&our_piz16, w * h * 2),
        "expected our 601x31 16-bit PIZ ramp to compress"
    );
    let (_, _, _, exp16) = oracle_decode_rgba(&our_piz16, true);
    let our_dec16 = decode_exr(&our_piz16, &budget).unwrap();
    let our_dec16_simd = libimg_codec::PreflightedBytes::check(&our_piz16, &budget)
        .and_then(|p| p.decode_format_with_simd(libimg_codec::CodecFormat::Exr, true))
        .unwrap();
    assert_eq!(our_dec16_simd.data, our_dec16.data, "piz16 simd vs scalar");
    assert_f32_exact(
        &our_dec16.samples_f32().unwrap(),
        &exp16,
        "piz wenc16 libimg->exr",
    );

    // 3. PIZ with >14-bit Huffman codes (1x16384 -> no wavelet, skewed Fibonacci-like
    //    frequencies creating codes up to ~19 bits) + long RLE runs (>255).
    let mut skewed = Vec::new();
    let mut fib_a = 1usize;
    let mut fib_b = 1usize;
    for sym in 1u16..=20 {
        for _ in 0..fib_a {
            skewed.push(ExrF16::from_bits(sym * 37));
        }
        let next = fib_a + fib_b;
        fib_a = fib_b;
        fib_b = next;
    }
    // Include 0xFFFF in the bitmap too (and note `piz` 2D ramp below produces
    // wavelet delta -1 == 0xFFFF so Huffman `iM == 65536` is exercised as well).
    skewed.push(ExrF16::from_bits(0xFFFF));
    let sw = skewed.len();
    let exr_skew = write_single_layer(
        sw,
        1,
        Encoding {
            compression: Compression::PIZ,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![AnyChannel::new("Y", FlatSamples::F16(skewed.clone()))],
    );
    assert!(has_compressed_chunk(&exr_skew, sw * 2));
    check_vs_oracle(
        &exr_skew,
        &budget,
        None,
        "piz long huf + iM=65536 exr->libimg",
    );

    let skew_bytes: Vec<u8> = skewed
        .iter()
        .flat_map(|v| v.to_bits().to_ne_bytes())
        .collect();
    let skew_spec = ImageSpec::new(sw as u32, 1, fmt16).unwrap();
    let our_skew = encode_exr_with_options(
        &skew_spec,
        &skew_bytes,
        ExrEncodeOptions {
            compression: ExrCompression::Piz,
        },
    )
    .unwrap();
    assert!(has_compressed_chunk(&our_skew, sw * 2));
    let (_, _, _, exp_skew) = oracle_decode_rgba(&our_skew, true);
    assert_f32_exact(
        &decode_exr(&our_skew, &budget)
            .unwrap()
            .samples_f32()
            .unwrap(),
        &exp_skew,
        "piz long huf + iM=65536 libimg->exr",
    );

    // 4. All-zero PIZ block (minNonZero > maxNonZero) and odd 1D/2D dimensions.
    let zero_buf = write_single_layer(
        32,
        32,
        Encoding {
            compression: Compression::PIZ,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![AnyChannel::new(
            "Y",
            FlatSamples::F16(vec![ExrF16::ZERO; 1024]),
        )],
    );
    assert!(has_compressed_chunk(&zero_buf, 2048));
    check_vs_oracle(&zero_buf, &budget, None, "piz all-zero");

    for &(ow, oh) in &[
        (1usize, 33usize),
        (33, 1),
        (3, 3),
        (5, 7),
        (31, 33),
        (65, 35),
    ] {
        let (r, g, b, _) = smooth_hdr_planes(ow, oh);
        let buf = write_single_layer(
            ow,
            oh,
            Encoding {
                compression: Compression::PIZ,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
            vec![
                AnyChannel::new("R", FlatSamples::F32(r)),
                AnyChannel::new("G", FlatSamples::F32(g)),
                AnyChannel::new("B", FlatSamples::F32(b)),
            ],
        );
        check_vs_oracle(&buf, &budget, None, &format!("piz odd f32 {ow}x{oh}"));
    }
}

fn mip_sizes(w: usize, h: usize, rounding: RoundingMode) -> Vec<(usize, usize)> {
    exr::meta::mip_map_levels(rounding, Vec2(w, h))
        .map(|(_, sz)| (sz.width(), sz.height()))
        .collect()
}

#[test]
fn e2e_tiled_one_level_mipmap_ripmap_and_partial_edge_tiles() {
    let budget = ResourceBudget::default();

    // ONE_LEVEL tiled with partial edge tiles across all 10 compressions.
    let (w, h) = (37usize, 29usize);
    let (r, g, b, a) = smooth_hdr_planes(w, h);
    let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());
    for comp in all_ten_compressions() {
        for &(tx, ty) in &[(16usize, 16usize), (13, 11), (7, 5), (64, 64)] {
            let buf = write_single_layer(
                w,
                h,
                Encoding {
                    compression: comp,
                    blocks: Blocks::Tiles(Vec2(tx, ty)),
                    line_order: LineOrder::Increasing,
                },
                vec![
                    AnyChannel::new("R", to_h(&r)),
                    AnyChannel::new("G", to_h(&g)),
                    AnyChannel::new("B", to_h(&b)),
                    AnyChannel::new("A", to_h(&a)),
                ],
            );
            check_vs_oracle(
                &buf,
                &budget,
                tol_for(comp),
                &format!("tiled {comp:?} {w}x{h} tile={tx}x{ty}"),
            );
        }
    }

    // 1x1 image with 8x8 tile.
    let tiny = write_single_layer(
        1,
        1,
        Encoding {
            compression: Compression::PIZ,
            blocks: Blocks::Tiles(Vec2(8, 8)),
            line_order: LineOrder::Increasing,
        },
        vec![AnyChannel::new("Y", FlatSamples::F32(vec![42.25]))],
    );
    check_vs_oracle(&tiny, &budget, None, "tiled 1x1 in 8x8");

    // MIPMAP (Down & Up) on odd non-square 37x23; higher levels filled with sentinel 999.0.
    let (mw, mh) = (37usize, 23usize);
    let (mr, mg, mb, _) = smooth_hdr_planes(mw, mh);
    for rounding in [RoundingMode::Down, RoundingMode::Up] {
        let sizes = mip_sizes(mw, mh, rounding);
        assert!(sizes.len() > 1);
        for &(tx, ty) in &[(8usize, 8usize), (16, 12)] {
            for comp in [
                Compression::Uncompressed,
                Compression::ZIP16,
                Compression::PIZ,
                Compression::B44A,
                Compression::DWAA(Some(45.0)),
            ] {
                let mk_mip = |name: &str, base: &[f32]| {
                    let level_data = sizes
                        .iter()
                        .enumerate()
                        .map(|(li, &(lw, lh))| {
                            if li == 0 {
                                to_h(base)
                            } else {
                                FlatSamples::F16(vec![ExrF16::from_f32(999.0); lw * lh])
                            }
                        })
                        .collect();
                    AnyChannel::new(
                        name,
                        Levels::Mip {
                            rounding_mode: rounding,
                            level_data,
                        },
                    )
                };
                let layer = Layer::new(
                    (mw, mh),
                    LayerAttributes::named("mip"),
                    Encoding {
                        compression: comp,
                        blocks: Blocks::Tiles(Vec2(tx, ty)),
                        line_order: LineOrder::Increasing,
                    },
                    AnyChannels::sort(SmallVec::from_vec(vec![
                        mk_mip("R", &mr),
                        mk_mip("G", &mg),
                        mk_mip("B", &mb),
                    ])),
                );
                let mut buf = Vec::new();
                ExrImage::from_layer(layer)
                    .write()
                    .non_parallel()
                    .to_buffered(Cursor::new(&mut buf))
                    .unwrap();
                check_vs_oracle(
                    &buf,
                    &budget,
                    tol_for(comp),
                    &format!("mipmap {rounding:?} {comp:?} tile={tx}x{ty}"),
                );
            }
        }
    }

    // RIPMAP (Down & Up) on odd non-square 29x19; non-(0,0) levels filled with sentinel 777.0.
    let (rw, rh) = (29usize, 19usize);
    let (rr, rg, rb, _) = smooth_hdr_planes(rw, rh);
    for rounding in [RoundingMode::Down, RoundingMode::Up] {
        let rip_entries: Vec<(Vec2<usize>, Vec2<usize>)> =
            exr::meta::rip_map_levels(rounding, Vec2(rw, rh)).collect();
        let nx = rip_entries.iter().map(|(i, _)| i.x()).max().unwrap() + 1;
        let ny = rip_entries.iter().map(|(i, _)| i.y()).max().unwrap() + 1;
        assert_eq!(rip_entries.len(), nx * ny);
        for comp in [
            Compression::Uncompressed,
            Compression::ZIP16,
            Compression::PIZ,
        ] {
            let mk_rip = |name: &str, base: &[f32]| {
                let mut map_data = vec![FlatSamples::F16(Vec::new()); nx * ny];
                for &(idx, sz) in &rip_entries {
                    let slot = idx.y() * nx + idx.x();
                    map_data[slot] = if idx == Vec2(0, 0) {
                        to_h(base)
                    } else {
                        FlatSamples::F16(vec![ExrF16::from_f32(777.0); sz.width() * sz.height()])
                    };
                }
                AnyChannel::new(
                    name,
                    Levels::Rip {
                        rounding_mode: rounding,
                        level_data: RipMaps {
                            map_data,
                            level_count: Vec2(nx, ny),
                        },
                    },
                )
            };
            let layer = Layer::new(
                (rw, rh),
                LayerAttributes::named("rip"),
                Encoding {
                    compression: comp,
                    blocks: Blocks::Tiles(Vec2(8, 8)),
                    line_order: LineOrder::Increasing,
                },
                AnyChannels::sort(SmallVec::from_vec(vec![
                    mk_rip("R", &rr),
                    mk_rip("G", &rg),
                    mk_rip("B", &rb),
                ])),
            );
            let mut buf = Vec::new();
            ExrImage::from_layer(layer)
                .write()
                .non_parallel()
                .to_buffered(Cursor::new(&mut buf))
                .unwrap();
            check_vs_oracle(
                &buf,
                &budget,
                None,
                &format!("ripmap {rounding:?} {comp:?}"),
            );
        }
    }
}

#[test]
fn e2e_line_orders_increasing_decreasing_random_y() {
    let budget = ResourceBudget::default();
    let (w, h) = (33usize, 67usize); // crosses multiple 1/16/32-line blocks
    let (r, g, b, _) = smooth_hdr_planes(w, h);
    let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());

    for comp in all_ten_compressions() {
        for order in [LineOrder::Increasing, LineOrder::Decreasing] {
            let buf = write_single_layer(
                w,
                h,
                Encoding {
                    compression: comp,
                    blocks: Blocks::ScanLines,
                    line_order: order,
                },
                vec![
                    AnyChannel::new("R", to_h(&r)),
                    AnyChannel::new("G", to_h(&g)),
                    AnyChannel::new("B", to_h(&b)),
                ],
            );
            check_vs_oracle(
                &buf,
                &budget,
                tol_for(comp),
                &format!("scan order={order:?} {comp:?}"),
            );
        }
    }

    for comp in [
        Compression::Uncompressed,
        Compression::ZIP16,
        Compression::PIZ,
        Compression::B44A,
        Compression::DWAA(Some(45.0)),
    ] {
        for order in [
            LineOrder::Increasing,
            LineOrder::Decreasing,
            LineOrder::Unspecified,
        ] {
            let buf = write_single_layer(
                w,
                h,
                Encoding {
                    compression: comp,
                    blocks: Blocks::Tiles(Vec2(16, 16)),
                    line_order: order,
                },
                vec![
                    AnyChannel::new("R", to_h(&r)),
                    AnyChannel::new("G", to_h(&g)),
                    AnyChannel::new("B", to_h(&b)),
                ],
            );
            check_vs_oracle(
                &buf,
                &budget,
                tol_for(comp),
                &format!("tiled order={order:?} {comp:?}"),
            );

            // Physically shuffle tile chunks on disk for RANDOM_Y and update offset table.
            if order == LineOrder::Unspecified {
                let shuffled = shuffle_single_part_tiled_chunks(&buf, 3 * 5);
                check_vs_oracle(
                    &shuffled,
                    &budget,
                    tol_for(comp),
                    &format!("tiled shuffled RANDOM_Y {comp:?}"),
                );
            }
        }
    }
}

fn find_single_part_header_end(bytes: &[u8]) -> usize {
    let mut pos = 8usize;
    while bytes[pos] != 0 {
        pos += bytes[pos..].iter().position(|&b| b == 0).unwrap() + 1;
        pos += bytes[pos..].iter().position(|&b| b == 0).unwrap() + 1;
        let sz = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4 + sz;
    }
    pos + 1
}

fn shuffle_single_part_tiled_chunks(bytes: &[u8], num_chunks: usize) -> Vec<u8> {
    let table_start = find_single_part_header_end(bytes);
    let table_end = table_start + num_chunks * 8;
    let mut chunks = Vec::with_capacity(num_chunks);
    for i in 0..num_chunks {
        let off = u64::from_le_bytes(
            bytes[table_start + i * 8..table_start + (i + 1) * 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let dsz = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap()) as usize;
        chunks.push(bytes[off..off + 20 + dsz].to_vec());
    }
    let mut order: Vec<usize> = (0..num_chunks).collect();
    let mut rng = Rng::new(0x5A17_C0DE);
    for i in (1..num_chunks).rev() {
        let j = rng.next_usize(i + 1);
        order.swap(i, j);
    }
    let mut out = bytes[..table_end].to_vec();
    for idx in order {
        let new_off = out.len() as u64;
        out[table_start + idx * 8..table_start + (idx + 1) * 8]
            .copy_from_slice(&new_off.to_le_bytes());
        out.extend_from_slice(&chunks[idx]);
    }
    out
}

#[test]
fn e2e_multipart_files_and_part_selection() {
    let budget = ResourceBudget::default();
    let (w, h) = (25usize, 19usize);
    let (r, g, b, a) = smooth_hdr_planes(w, h);
    let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());

    let aux = Layer::new(
        (w, h),
        LayerAttributes::named("aux"),
        Encoding {
            compression: Compression::ZIP16,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Decreasing,
        },
        AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("N", FlatSamples::F32(vec![99.0; w * h])),
            AnyChannel::new("Z", FlatSamples::F32(vec![88.0; w * h])),
        ])),
    );
    let mut beauty_attrs = LayerAttributes::named("beauty");
    beauty_attrs.layer_position = Vec2(2, -1);
    let beauty = Layer::new(
        (w, h),
        beauty_attrs,
        Encoding {
            compression: Compression::PIZ,
            blocks: Blocks::Tiles(Vec2(12, 10)),
            line_order: LineOrder::Unspecified,
        },
        AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("R", to_h(&r)),
            AnyChannel::new("G", to_h(&g)),
            AnyChannel::new("B", to_h(&b)),
            AnyChannel::new("A", to_h(&a)),
        ])),
    );
    let luma = Layer::new(
        (w, h),
        LayerAttributes::named("luma"),
        Encoding {
            compression: Compression::RLE,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        AnyChannels::sort(SmallVec::from_vec(vec![AnyChannel::new("Y", to_h(&g))])),
    );
    let dwa_rgb = Layer::new(
        (w, h),
        LayerAttributes::named("dwa"),
        Encoding {
            compression: Compression::DWAA(Some(45.0)),
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Decreasing,
        },
        AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("R", to_h(&r)),
            AnyChannel::new("G", to_h(&g)),
            AnyChannel::new("B", to_h(&b)),
        ])),
    );

    let attrs = ImageAttributes::new(IntegerBounds::from_dimensions((w, h)));

    // 1. [aux(N,Z), beauty(RGBA, tiled PIZ, offset, RANDOM_Y)] -> selects beauty.
    let mut mp1 = Vec::new();
    ExrImage::empty(attrs.clone())
        .with_layer(aux.clone())
        .with_layer(beauty.clone())
        .write()
        .non_parallel()
        .to_buffered(Cursor::new(&mut mp1))
        .unwrap();
    check_vs_oracle(&mp1, &budget, None, "multipart aux+beauty");

    // 2. [aux, luma, beauty] -> selects first eligible (luma).
    let mut mp2 = Vec::new();
    ExrImage::empty(attrs.clone())
        .with_layer(aux.clone())
        .with_layer(luma)
        .with_layer(beauty)
        .write()
        .non_parallel()
        .to_buffered(Cursor::new(&mut mp2))
        .unwrap();
    check_vs_oracle(&mp2, &budget, None, "multipart aux+luma+beauty");

    // 3. [aux, dwa_rgb] -> selects dwa_rgb.
    let mut mp3 = Vec::new();
    ExrImage::empty(attrs)
        .with_layer(aux)
        .with_layer(dwa_rgb)
        .write()
        .non_parallel()
        .to_buffered(Cursor::new(&mut mp3))
        .unwrap();
    check_vs_oracle(&mp3, &budget, Some(4), "multipart aux+dwa");

    // 4. Prefix preflight succeeds cleanly on every prefix of mp2.
    for cut in (8..mp2.len().min(600)).step_by(7) {
        let rep = check_container_prefix_preflight(&mp2[..cut], false, &budget)
            .unwrap_or_else(|e| panic!("multipart prefix cut={cut}: {e}"));
        assert_eq!(rep.container, ContainerKind::OpenExr);
    }

    // 5. max_frames budget rejects 3-part file when max_frames = 2.
    let tight_frames = ResourceBudget {
        max_frames: 2,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_exr(&mp2, &tight_frames),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::Frames,
            ..
        })
    ));

    // 6. Synthetic single-part deepscanline -> UnsupportedFeature.
    let mut deep = Vec::new();
    deep.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01]);
    deep.extend_from_slice(&(2u32 | 0x0800).to_le_bytes());
    let mut ch = Vec::new();
    ch.extend_from_slice(b"Y\0");
    ch.extend_from_slice(&2i32.to_le_bytes());
    ch.extend_from_slice(&[0, 0, 0, 0]);
    ch.extend_from_slice(&1i32.to_le_bytes());
    ch.extend_from_slice(&1i32.to_le_bytes());
    ch.push(0);
    push_attr(&mut deep, b"channels", b"chlist", &ch);
    push_attr(&mut deep, b"chunkCount", b"int", &1i32.to_le_bytes());
    push_attr(&mut deep, b"compression", b"compression", &[0]);
    push_attr(&mut deep, b"dataWindow", b"box2i", &[0u8; 16]);
    push_attr(&mut deep, b"displayWindow", b"box2i", &[0u8; 16]);
    push_attr(&mut deep, b"lineOrder", b"lineOrder", &[0]);
    push_attr(&mut deep, b"type", b"string", b"deepscanline");
    deep.push(0);
    let off = (deep.len() + 8) as u64;
    deep.extend_from_slice(&off.to_le_bytes());
    deep.extend_from_slice(&[0u8; 32]);
    assert!(matches!(
        decode_exr(&deep, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

#[test]
fn e2e_data_window_and_display_window_variants() {
    let budget = ResourceBudget::default();
    let cases = [
        ("neg_origin", (-50, -30), (20, 16), (-55, -33), (30, 24)),
        ("inset", (10, 20), (32, 28), (15, 25), (17, 13)),
        ("overscan", (0, 0), (12, 10), (-10, -8), (36, 34)),
        ("left_clip", (0, 0), (16, 16), (-12, 4), (16, 16)),
        ("right_clip", (0, 0), (16, 16), (12, -4), (16, 16)),
        ("disjoint", (0, 0), (12, 12), (100, -200), (16, 16)),
    ];
    for &(tag, dpos, dsz, lpos, lsz) in &cases {
        let (r, g, b, a) = smooth_hdr_planes(lsz.0, lsz.1);
        let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());
        for comp in [
            Compression::Uncompressed,
            Compression::ZIP16,
            Compression::PIZ,
            Compression::PXR24,
            Compression::B44A,
            Compression::DWAA(Some(45.0)),
        ] {
            for blocks in [Blocks::ScanLines, Blocks::Tiles(Vec2(10, 9))] {
                let mut lattrs = LayerAttributes::named(tag);
                lattrs.layer_position = Vec2(lpos.0, lpos.1);
                let layer = Layer::new(
                    lsz,
                    lattrs,
                    Encoding {
                        compression: comp,
                        blocks,
                        line_order: LineOrder::Increasing,
                    },
                    AnyChannels::sort(SmallVec::from_vec(vec![
                        AnyChannel::new("R", to_h(&r)),
                        AnyChannel::new("G", to_h(&g)),
                        AnyChannel::new("B", to_h(&b)),
                        AnyChannel::new("A", to_h(&a)),
                    ])),
                );
                let iattrs = ImageAttributes::new(IntegerBounds::new(dpos, dsz));
                let mut buf = Vec::new();
                ExrImage::new(iattrs, layer)
                    .write()
                    .non_parallel()
                    .to_buffered(Cursor::new(&mut buf))
                    .unwrap();
                check_vs_oracle(
                    &buf,
                    &budget,
                    tol_for(comp),
                    &format!("win {tag} {comp:?} {blocks:?}"),
                );
            }
        }
    }
}

#[test]
fn e2e_encode_exr_all_five_compressions_bidirectional_vs_exr_and_image() {
    let budget = ResourceBudget::default();
    let modes = [
        (ExrCompression::Uncompressed, Compression::Uncompressed),
        (ExrCompression::Rle, Compression::RLE),
        (ExrCompression::Zips, Compression::ZIP1),
        (ExrCompression::Zip, Compression::ZIP16),
        (ExrCompression::Piz, Compression::PIZ),
    ];

    for &(w, h) in &[(1u32, 1u32), (1, 17), (17, 1), (7, 13), (33, 35), (64, 64)] {
        let (r, g, b, a) = smooth_hdr_planes(w as usize, h as usize);
        for layout in [ChannelLayout::Gray, ChannelLayout::Rgb, ChannelLayout::Rgba] {
            let nch = layout.channel_count() as usize;
            for is_half in [false, true] {
                let (st, bd) = if is_half {
                    (SampleType::F16, BitDepth::B16)
                } else {
                    (SampleType::F32, BitDepth::B32)
                };
                let fmt = PixelFormat::new(layout, st, bd, false).unwrap();
                let spec = ImageSpec::new(w, h, fmt).unwrap();
                let mut raw =
                    Vec::with_capacity((w * h) as usize * nch * if is_half { 2 } else { 4 });
                let mut expected_rgba = Vec::with_capacity((w * h) as usize * 4);

                for i in 0..(w * h) as usize {
                    let mut vals = [r[i], g[i], b[i], a[i]];
                    // Inject HDR special values on a few pixels.
                    if i == 0 && w * h >= 4 {
                        vals = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0];
                    } else if i == 1 && w * h >= 4 {
                        vals = [-12.5, 685.5, 1e-6, 0.0];
                    }
                    let mut px = [0.0f32, 0.0, 0.0, 1.0];
                    for c in 0..nch {
                        if is_half {
                            let hf = ExrF16::from_f32(vals[c]);
                            raw.extend_from_slice(&hf.to_bits().to_ne_bytes());
                            px[c] = hf.to_f32();
                        } else {
                            raw.extend_from_slice(&vals[c].to_ne_bytes());
                            px[c] = vals[c];
                        }
                    }
                    if layout == ChannelLayout::Gray {
                        px = [px[0], px[0], px[0], 1.0];
                    }
                    expected_rgba.extend_from_slice(&px);
                }

                let mut uncomp_len = 0usize;
                for &(our_comp, exr_comp) in &modes {
                    let lbl = format!("enc {our_comp:?} half={is_half} {layout:?} {w}x{h}");
                    let encoded = encode_exr_with_options(
                        &spec,
                        &raw,
                        ExrEncodeOptions {
                            compression: our_comp,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{lbl}: {e}"));

                    // Verify header compression matches and passes exr 1.74 pedantic reader!
                    let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(&encoded), true)
                        .unwrap_or_else(|e| panic!("{lbl}: pedantic meta: {e}"));
                    assert_eq!(meta.headers[0].compression, exr_comp, "{lbl}: comp tag");

                    if our_comp == ExrCompression::Uncompressed {
                        uncomp_len = encoded.len();
                    } else if (w, h) == (64, 64) {
                        assert!(
                            encoded.len() < uncomp_len,
                            "{lbl}: expected {} < {uncomp_len}",
                            encoded.len()
                        );
                    }

                    let (ow, oh, _, oracle_rgba) = oracle_decode_rgba(&encoded, true);
                    assert_eq!((ow, oh), (w, h), "{lbl}: oracle dims");
                    assert_f32_exact(&oracle_rgba, &expected_rgba, &format!("{lbl} exr-oracle"));

                    let (auto_fmt, ours) = decode_auto(&encoded, &budget).unwrap();
                    assert_eq!(auto_fmt, CodecFormat::Exr);
                    assert_f32_exact(
                        &ours.samples_f32().unwrap(),
                        &expected_rgba,
                        &format!("{lbl} self"),
                    );

                    // Cross-check RGB/RGBA against image 0.25 OpenExrDecoder.
                    if layout != ChannelLayout::Gray {
                        let idec =
                            image::codecs::openexr::OpenExrDecoder::new(Cursor::new(&encoded))
                                .unwrap_or_else(|e| panic!("{lbl}: image open: {e}"));
                        let mut ibuf = vec![0u8; idec.total_bytes() as usize];
                        idec.read_image(&mut ibuf)
                            .unwrap_or_else(|e| panic!("{lbl}: image read: {e}"));
                        let ifloats: Vec<f32> = ibuf
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|q| f32::from_ne_bytes(*q))
                            .collect();
                        let irgba = if layout == ChannelLayout::Rgba {
                            ifloats
                        } else {
                            ifloats
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .flat_map(|c| [c[0], c[1], c[2], 1.0])
                                .collect()
                        };
                        assert_f32_exact(&irgba, &expected_rgba, &format!("{lbl} image-oracle"));
                    }
                }

                // Default encode_exr matches ExrCompression::Zip.
                if (w, h) == (7, 13) {
                    let def = encode_exr(&spec, &raw).unwrap();
                    let zip = encode_exr_with_options(
                        &spec,
                        &raw,
                        ExrEncodeOptions {
                            compression: ExrCompression::Zip,
                        },
                    )
                    .unwrap();
                    assert_eq!(def, zip);
                }
            }
        }
    }

    // Incompressible random noise cleanly falls back to uncompressed chunks.
    let mut rng = Rng::new(0xDEAD_BEEF);
    let noise: Vec<u8> = (0..16 * 16 * 16).map(|_| rng.next_u64() as u8).collect();
    let nspec = ImageSpec::new(16, 16, PixelFormat::RGBA_F32).unwrap();
    for &(our_comp, _) in &modes {
        let enc = encode_exr_with_options(
            &nspec,
            &noise,
            ExrEncodeOptions {
                compression: our_comp,
            },
        )
        .unwrap();
        let (_, _, _, exp) = oracle_decode_rgba(&enc, true);
        let got = decode_exr(&enc, &budget).unwrap().samples_f32().unwrap();
        assert_f32_exact(&got, &exp, &format!("noise {our_comp:?}"));
    }

    // Encoder error cases.
    let u8_spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
    assert!(matches!(
        encode_exr(&u8_spec, &[0u8; 16]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let ga_fmt = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::F32,
        BitDepth::B32,
        false,
    )
    .unwrap();
    let ga_spec = ImageSpec::new(2, 2, ga_fmt).unwrap();
    assert!(matches!(
        encode_exr(&ga_spec, &[0u8; 32]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let planar_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, true).unwrap();
    let planar_spec = ImageSpec::new(2, 2, planar_fmt).unwrap();
    assert!(matches!(
        encode_exr(&planar_spec, &[0u8; 48]),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        encode_exr(&nspec, &[0u8; 10]),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Tight-budget fallback parity: PIZ 16x16 HALF Y (out=4 KiB) with max_live_bytes=32 KiB
    // skips the optional 64 KiB Huffman fast LUT and must match default budget bit-for-bit.
    let (r16, _, _, _) = smooth_hdr_planes(16, 16);
    let piz_small = write_single_layer(
        16,
        16,
        Encoding {
            compression: Compression::PIZ,
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![AnyChannel::new(
            "Y",
            FlatSamples::F16(r16.iter().map(|&x| ExrF16::from_f32(x)).collect()),
        )],
    );
    let tight_32k = ResourceBudget {
        max_live_bytes: 32 * 1024,
        max_total_bytes: 64 * 1024,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_exr(&piz_small, &tight_32k).unwrap().data,
        decode_exr(&piz_small, &budget).unwrap().data
    );

    // DWAA 128x32 HALF Y (out=64 KiB, block=8 KiB) with max_live_bytes=160 KiB skips the
    // optional 128 KiB toLinear LUT and must match default budget bit-for-bit.
    let (rd, _, _, _) = smooth_hdr_planes(128, 32);
    let dwa_med = write_single_layer(
        128,
        32,
        Encoding {
            compression: Compression::DWAA(Some(45.0)),
            blocks: Blocks::ScanLines,
            line_order: LineOrder::Increasing,
        },
        vec![AnyChannel::new(
            "Y",
            FlatSamples::F16(rd.iter().map(|&x| ExrF16::from_f32(x)).collect()),
        )],
    );
    let tight_160k = ResourceBudget {
        max_live_bytes: 160 * 1024,
        max_total_bytes: 320 * 1024,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_exr(&dwa_med, &tight_160k).unwrap().data,
        decode_exr(&dwa_med, &budget).unwrap().data
    );
}

#[test]
fn e2e_corrupt_truncated_bombs_budgets_and_seeded_mutations() {
    let budget = ResourceBudget::default();
    let valid = build_single_scanline_exr(2, 1, 0, &[(b"Y", 2, 0)], &[0u8; 8]);
    assert!(decode_exr(&valid, &budget).is_ok());

    // Header & version flag errors.
    for (tag, mutate) in [
        (
            "bad_magic",
            (|b: &mut Vec<u8>| b[0] = 0x00) as fn(&mut Vec<u8>),
        ),
        ("ver_1", |b| b[4..8].copy_from_slice(&1u32.to_le_bytes())),
        ("ver_3", |b| b[4..8].copy_from_slice(&3u32.to_le_bytes())),
        ("unknown_flag", |b| {
            b[4..8].copy_from_slice(&(2u32 | 0x2000).to_le_bytes())
        }),
        ("tile_and_mp", |b| {
            b[4..8].copy_from_slice(&(2u32 | 0x0200 | 0x1000).to_le_bytes())
        }),
        ("tile_and_deep", |b| {
            b[4..8].copy_from_slice(&(2u32 | 0x0200 | 0x0800).to_le_bytes())
        }),
    ] {
        let mut bad = valid.clone();
        mutate(&mut bad);
        assert!(decode_exr(&bad, &budget).is_err(), "{tag} must fail");
    }

    // Empty multipart (0 parts).
    let mut empty_mp = vec![0x76, 0x2F, 0x31, 0x01];
    empty_mp.extend_from_slice(&(2u32 | 0x1000).to_le_bytes());
    empty_mp.push(0);
    assert!(decode_exr(&empty_mp, &budget).is_err());

    // Duplicate channel name, zero channels, invalid pixel type.
    assert!(
        decode_exr(
            &build_single_scanline_exr(1, 1, 0, &[(b"Y", 2, 0), (b"Y", 2, 0)], &[0u8; 8]),
            &budget
        )
        .is_err()
    );
    assert!(decode_exr(&build_single_scanline_exr(1, 1, 0, &[], &[]), &budget).is_err());
    assert!(
        decode_exr(
            &build_single_scanline_exr(1, 1, 0, &[(b"Y", 7, 0)], &[0u8; 4]),
            &budget
        )
        .is_err()
    );

    // Unsupported compression methods.
    for comp in [10u8, 11, 12, 13, 99] {
        let bad = build_single_scanline_exr(1, 1, comp, &[(b"Y", 2, 0)], &[0u8; 4]);
        assert!(
            matches!(
                decode_exr(&bad, &budget),
                Err(ImgError::UnsupportedFeature { .. })
            ),
            "comp {comp} must be UnsupportedFeature"
        );
    }

    // Chunk size mismatches & wrong y_coord & negative data_size.
    assert!(
        decode_exr(
            &build_single_scanline_exr(2, 1, 0, &[(b"Y", 2, 0)], &[0u8; 4]),
            &budget
        )
        .is_err()
    );
    assert!(
        decode_exr(
            &build_single_scanline_exr(2, 1, 3, &[(b"Y", 2, 0)], &[0u8; 12]),
            &budget
        )
        .is_err()
    );
    let mut bad_y = valid.clone();
    let hend = find_single_part_header_end(&bad_y);
    bad_y[hend + 8..hend + 12].copy_from_slice(&5i32.to_le_bytes());
    assert!(decode_exr(&bad_y, &budget).is_err());
    let mut neg_sz = valid.clone();
    neg_sz[hend + 12..hend + 16].copy_from_slice(&(-1i32).to_le_bytes());
    assert!(decode_exr(&neg_sz, &budget).is_err());

    // Invalid tiledesc level/rounding mode.
    for bad_mode in [3u8, 0x20, 0xFF] {
        let mut t = vec![0x76, 0x2F, 0x31, 0x01];
        t.extend_from_slice(&(2u32 | 0x0200).to_le_bytes());
        push_attr(&mut t, b"dataWindow", b"box2i", &[0u8; 16]);
        let mut td = [0u8; 9];
        td[0..4].copy_from_slice(&8u32.to_le_bytes());
        td[4..8].copy_from_slice(&8u32.to_le_bytes());
        td[8] = bad_mode;
        push_attr(&mut t, b"tiles", b"tiledesc", &td);
        t.push(0);
        assert!(check_container_preflight(&t, &budget).is_err());
    }

    // Corrupt PIZ maxNonZero >= 8192 & corrupt Huffman (overlapping lengths [2, 1]).
    let mut bad_piz = Vec::new();
    bad_piz.extend_from_slice(&0u16.to_le_bytes());
    bad_piz.extend_from_slice(&8192u16.to_le_bytes());
    assert!(
        decode_exr(
            &build_single_scanline_exr(32, 1, 4, &[(b"Y", 1, 0)], &bad_piz),
            &budget
        )
        .is_err()
    );

    let mut bad_huf_piz = Vec::new();
    bad_huf_piz.extend_from_slice(&8191u16.to_le_bytes()); // min > max (empty bitmap)
    bad_huf_piz.extend_from_slice(&0u16.to_le_bytes());
    // 20B huf header + 2B table (sym 0 len=2, sym 1 len=1 -> overlapping!) + 1B data
    let mut huf = Vec::new();
    huf.extend_from_slice(&0u32.to_le_bytes()); // im
    huf.extend_from_slice(&1u32.to_le_bytes()); // iM
    huf.extend_from_slice(&2u32.to_le_bytes()); // tableLen
    huf.extend_from_slice(&1u32.to_le_bytes()); // nBits
    huf.extend_from_slice(&0u32.to_le_bytes()); // reserved
    // 6-bit 2 (000010) + 6-bit 1 (000001) + 4 pad = 0x08, 0x10
    huf.extend_from_slice(&[0x08, 0x10, 0x00]);
    bad_huf_piz.extend_from_slice(&(huf.len() as u32).to_le_bytes());
    bad_huf_piz.extend_from_slice(&huf);
    assert!(
        decode_exr(
            &build_single_scanline_exr(32, 1, 4, &[(b"Y", 1, 0)], &bad_huf_piz),
            &budget
        )
        .is_err()
    );

    // Corrupt DWA headers: version 3, negative counter, bogus ac_compression, ac_count overflow,
    // and v2 rule assigning LOSSY_DCT to UINT.
    let mk_dwa_hdr = |fields: [u64; 11], extra: &[u8]| {
        let mut p = Vec::new();
        for f in fields {
            p.extend_from_slice(&f.to_le_bytes());
        }
        p.extend_from_slice(extra);
        p
    };
    let dwa_v3 = mk_dwa_hdr([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[]);
    assert!(matches!(
        decode_exr(
            &build_single_scanline_exr(16, 16, 8, &[(b"Y", 1, 0)], &dwa_v3),
            &budget
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let dwa_neg = mk_dwa_hdr([1, u64::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[]);
    assert!(
        decode_exr(
            &build_single_scanline_exr(16, 16, 8, &[(b"Y", 1, 0)], &dwa_neg),
            &budget
        )
        .is_err()
    );
    let dwa_bad_ac_mode = mk_dwa_hdr([1, 0, 0, 1, 1, 0, 0, 0, 1, 4, 9], &[0, 0]);
    assert!(
        decode_exr(
            &build_single_scanline_exr(16, 16, 8, &[(b"Y", 1, 0)], &dwa_bad_ac_mode),
            &budget
        )
        .is_err()
    );
    let dwa_ac_bomb = mk_dwa_hdr([1, 0, 0, 1, 1, 0, 0, 0, 10_000, 4, 1], &[0, 0]);
    assert!(
        decode_exr(
            &build_single_scanline_exr(16, 16, 8, &[(b"Y", 1, 0)], &dwa_ac_bomb),
            &budget
        )
        .is_err()
    );
    // v2 rule: rule_size=6, "Y\0", value=(csc=-1->0, scheme=LOSSY_DCT->1<<2), type=UINT(0)
    let dwa_uint_dct = mk_dwa_hdr(
        [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[6, 0, b'Y', 0, 1 << 2, 0],
    );
    assert!(
        decode_exr(
            &build_single_scanline_exr(16, 16, 8, &[(b"Y", 0, 0)], &dwa_uint_dct),
            &budget
        )
        .is_err()
    );

    // ResourceBudget guards: Width, Height, Pixels, LiveBytes, TileCount, MetadataBytes,
    // ChunkBytes, and DecompressedRatio bomb.
    let (r32, g32, b32, a32) = smooth_hdr_planes(32, 32);
    let sample_32 = write_single_layer(
        32,
        32,
        Encoding::UNCOMPRESSED,
        vec![
            AnyChannel::new("R", FlatSamples::F32(r32)),
            AnyChannel::new("G", FlatSamples::F32(g32)),
            AnyChannel::new("B", FlatSamples::F32(b32)),
            AnyChannel::new("A", FlatSamples::F32(a32)),
        ],
    );
    for (kind, b) in [
        (
            BudgetKind::Width,
            ResourceBudget {
                max_width: 16,
                ..ResourceBudget::default()
            },
        ),
        (
            BudgetKind::Height,
            ResourceBudget {
                max_height: 16,
                ..ResourceBudget::default()
            },
        ),
        (
            BudgetKind::Pixels,
            ResourceBudget {
                max_pixels: 512,
                ..ResourceBudget::default()
            },
        ),
        (
            BudgetKind::LiveBytes,
            ResourceBudget {
                max_live_bytes: 8192,
                ..ResourceBudget::default()
            },
        ),
        (
            BudgetKind::TileCount,
            ResourceBudget {
                max_tile_count: 16,
                ..ResourceBudget::default()
            },
        ),
        (
            BudgetKind::MetadataBytes,
            ResourceBudget {
                max_metadata_bytes: 32,
                ..ResourceBudget::default()
            },
        ),
        (
            BudgetKind::ChunkBytes,
            ResourceBudget {
                max_chunk_bytes: 128,
                ..ResourceBudget::default()
            },
        ),
    ] {
        let err = decode_exr(&sample_32, &b).unwrap_err();
        assert!(
            matches!(err, ImgError::BudgetExceeded { kind: k, .. } if k == kind),
            "expected BudgetExceeded({kind:?}), got {err:?}"
        );
    }

    // 512x512 all-zero RGBA_F32 ZIP bomb (4 MiB raw -> ~few KiB compressed, ratio > 256x).
    let bomb_spec = ImageSpec::new(512, 512, PixelFormat::RGBA_F32).unwrap();
    let bomb_raw = vec![0u8; 512 * 512 * 16];
    let zip_bomb = encode_exr(&bomb_spec, &bomb_raw).unwrap();
    assert!(
        (bomb_raw.len() / zip_bomb.len()) > 256,
        "expected ratio > 256, got {}/{}",
        bomb_raw.len(),
        zip_bomb.len()
    );
    assert!(matches!(
        decode_exr(&zip_bomb, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    let relaxed = ResourceBudget {
        max_decompressed_ratio: 100_000,
        ..ResourceBudget::default()
    };
    let bomb_dec = decode_exr(&zip_bomb, &relaxed).unwrap();
    assert_eq!(bomb_dec.data.len(), bomb_raw.len());
    assert!(bomb_dec.data.iter().all(|&b| b == 0));

    // Seeded truncation + 1,000 mutation sweep across all 10 compressions (never panics).
    let (rs, gs, bs, as_) = smooth_hdr_planes(24, 20);
    let to_h = |v: &[f32]| FlatSamples::F16(v.iter().map(|&x| ExrF16::from_f32(x)).collect());
    let mut seeds = Vec::new();
    for comp in all_ten_compressions() {
        seeds.push(write_single_layer(
            24,
            20,
            Encoding {
                compression: comp,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
            vec![
                AnyChannel::new(Text::from("R"), to_h(&rs)),
                AnyChannel::new(Text::from("G"), to_h(&gs)),
                AnyChannel::new(Text::from("B"), to_h(&bs)),
                AnyChannel::new(Text::from("A"), to_h(&as_)),
            ],
        ));
    }
    seeds.push(build_synthetic_dwa_v1_deflate_16x16());

    let fuzz_budget = ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 65_536,
        max_live_bytes: 2 * 1024 * 1024,
        max_total_bytes: 4 * 1024 * 1024,
        max_tile_count: 1024,
        max_frames: 16,
        ..ResourceBudget::strict()
    };

    for seed in &seeds {
        for cut in (0..seed.len()).step_by((seed.len() / 24).max(1)) {
            let _ = decode_exr(&seed[..cut], &fuzz_budget);
        }
    }

    let mut rng = Rng::new(0xE702_0202_6122_6000);
    for iter in 0..1000 {
        let base = &seeds[iter % seeds.len()];
        let mut mutated = base.clone();
        let flips = 1 + rng.next_usize(6);
        for _ in 0..flips {
            let idx = rng.next_usize(mutated.len());
            mutated[idx] ^= (rng.next_u64() as u8) | 1;
        }
        if iter % 7 == 0 && !mutated.is_empty() {
            let new_len = rng.next_usize(mutated.len());
            mutated.truncate(new_len);
        }
        let _ = decode_exr(&mutated, &fuzz_budget);
    }
}
