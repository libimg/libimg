#![forbid(unsafe_code)]

//! Behavioral contract tests for `libimg-ops::icc` (`inspect_icc_profile`
//! v2 `desc` / v4 `mluc` / TRC classification, and `ColorTransform::apply_f32`
//! RGBA matrix-shaper & built-in profile round-trips).

use libimg_core::{AlphaMode, ChannelLayout, Primaries, ResourceBudget, TransferFn};
use libimg_ops::icc::{ColorProfile, ColorTransform, inspect_icc_profile};

fn s15f16(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
    let mut t = Vec::with_capacity(20);
    t.extend_from_slice(b"XYZ \0\0\0\0");
    t.extend_from_slice(&s15f16(x));
    t.extend_from_slice(&s15f16(y));
    t.extend_from_slice(&s15f16(z));
    t
}

fn curv_gamma_tag(gamma: f64) -> Vec<u8> {
    let mut t = Vec::with_capacity(16);
    t.extend_from_slice(b"curv\0\0\0\0");
    t.extend_from_slice(&1u32.to_be_bytes());
    t.extend_from_slice(&((gamma * 256.0).round() as u16).to_be_bytes());
    t.extend_from_slice(&[0, 0]);
    t
}

fn v2_desc_tag(text: &str) -> Vec<u8> {
    let mut t = Vec::new();
    t.extend_from_slice(b"desc\0\0\0\0");
    let n = (text.len() + 1) as u32;
    t.extend_from_slice(&n.to_be_bytes());
    t.extend_from_slice(text.as_bytes());
    t.push(0);
    while t.len() % 4 != 0 {
        t.push(0);
    }
    t
}

fn build_v2_rgb_icc(desc: &str, trc: &[u8]) -> Vec<u8> {
    let tags: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"desc", v2_desc_tag(desc)),
        (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
        (b"rXYZ", xyz_tag(0.4360747, 0.2225045, 0.0139322)),
        (b"gXYZ", xyz_tag(0.3850649, 0.7168786, 0.0971045)),
        (b"bXYZ", xyz_tag(0.1430804, 0.0606169, 0.7141733)),
        (b"rTRC", trc.to_vec()),
        (b"gTRC", trc.to_vec()),
        (b"bTRC", trc.to_vec()),
    ];
    let mut hdr = vec![0u8; 128];
    hdr[8] = 2; // v2.1
    hdr[9] = 0x10;
    hdr[12..16].copy_from_slice(b"mntr");
    hdr[16..20].copy_from_slice(b"RGB ");
    hdr[20..24].copy_from_slice(b"XYZ ");
    hdr[36..40].copy_from_slice(b"acsp");
    hdr[68..72].copy_from_slice(&s15f16(0.9642));
    hdr[72..76].copy_from_slice(&s15f16(1.0));
    hdr[76..80].copy_from_slice(&s15f16(0.8249));

    let mut out = hdr;
    out.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    let mut offset = 132 + tags.len() * 12;
    let mut body = Vec::new();
    for (sig, payload) in &tags {
        out.extend_from_slice(*sig);
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        body.extend_from_slice(payload);
        offset += payload.len();
    }
    out.extend_from_slice(&body);
    let total = out.len() as u32;
    out[0..4].copy_from_slice(&total.to_be_bytes());
    out
}

#[test]
fn icc_inspect_v2_desc_and_transfer_classification_and_rgba_f32_transform() {
    let budget = ResourceBudget::default();

    for (gamma, want_tf) in [
        (1.0, Some(TransferFn::Linear)),
        (2.2, Some(TransferFn::Gamma22)),
        (2.4, Some(TransferFn::Gamma24)),
        (1.7, None),
    ] {
        let raw = build_v2_rgb_icc("  Synth\tV2  ", &curv_gamma_tag(gamma));
        let sum = inspect_icc_profile(&raw, &budget).unwrap();
        assert_eq!(sum.version.as_deref(), Some("2.1"));
        assert_eq!(sum.color_space.as_deref(), Some("rgb"));
        assert_eq!(sum.primaries, Some(Primaries::Srgb));
        assert_eq!(sum.transfer, want_tf, "gamma={gamma}");
        assert!(sum.description.as_deref().unwrap().contains("Synth"));
    }

    // Built-in sRGB, Display P3, Adobe RGB, ProPhoto RGB, Rec.2020 inspection.
    for prof in [
        ColorProfile::srgb(),
        ColorProfile::display_p3(),
        ColorProfile::adobe_rgb(),
        ColorProfile::pro_photo_rgb(),
        ColorProfile::rec2020(),
    ] {
        let bytes = prof.to_icc_bytes().unwrap();
        let sum = inspect_icc_profile(&bytes, &budget).unwrap();
        assert_eq!(sum.color_space.as_deref(), Some("rgb"));
        assert!(sum.description.is_some());
    }

    // MatrixShaperRgb::apply_rgba_f32 (both uniform-LUT fast path and non-uniform/fallback).
    let srgb = ColorProfile::srgb();
    let p3 = ColorProfile::display_p3();
    let g24 =
        ColorProfile::from_icc(&build_v2_rgb_icc("G24", &curv_gamma_tag(2.4)), &budget).unwrap();
    for (src_p, dst_p) in [(&srgb, &p3), (&p3, &srgb), (&srgb, &g24), (&g24, &srgb)] {
        let tx = ColorTransform::new(src_p, dst_p, &budget).unwrap();
        let src = [0.2f32, 0.5, 0.8, 0.35, 1.0, 0.0, 0.0, 1.0];
        let mut dst = [0.0f32; 8];
        tx.apply_f32(
            &src,
            ChannelLayout::Rgba,
            &mut dst,
            ChannelLayout::Rgba,
            AlphaMode::Straight,
        )
        .unwrap();
        assert_eq!(dst[3], 0.35);
        assert_eq!(dst[7], 1.0);
        let mut inplace = [[0.2f32, 0.5, 0.8, 0.35], [1.0, 0.0, 0.0, 1.0]];
        tx.apply_rgba_f32_in_place(&mut inplace, AlphaMode::Straight)
            .unwrap();
        for i in 0..4 {
            assert!((dst[i] - inplace[0][i]).abs() < 1e-5);
            assert!((dst[4 + i] - inplace[1][i]).abs() < 1e-5);
        }
    }
}
