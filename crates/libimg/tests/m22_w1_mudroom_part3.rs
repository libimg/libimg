//! M22 Wave 1/4 integration tests:
//! - Clean-room JPEG `1/2`, `1/4`, `1/8` DCT shrink-on-load (`decode_jpeg_scaled`)
//! - Deterministic `compose_contact_sheet` (`Fit` & 1:1 `FocusCrop`, ROIs, borders, badges)
//! - Bounded 1D/3D `.cube` LUT parser & tetrahedral/trilinear applier + `LookProfile` integration
//! - 8-bit & 16-bit CMYK TIFF encode (`PhotometricInterpretation = 5`) + `SoftProofTransform`
//! - `MetadataPolicy` redaction across JPEG, PNG, WebP, AVIF, JXL, and TIFF (+ gain maps)
//! - Regressions for the 7 deferred M21 W4 review nits

#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "jpeg",
    feature = "jpeg_encode",
    feature = "png",
    feature = "webp",
    feature = "avif",
    feature = "jxl",
    feature = "tiff",
    feature = "pnm",
))]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use libimg::codec::{
    JpegEncodeOptions, JpegSubsampling, TiffCompression, decode_jpeg, decode_tiff,
    encode_jpeg_with_budget, encode_tiff,
};
use libimg::core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
    XmpDocument,
};
use libimg::{
    ClutInterpolation, CodecFormat, ColorProfile, ContactSheetCellMode, ContactSheetItem,
    ContactSheetSpec, CreativeLutRef, CubeLut, CubeLutKind, CullOptions, DecodedImage, EditDelta,
    GainMapComputeOptions, ImgContext, JpegScale, JpegScaledDecodeOptions, LutApplyOptions,
    LutColorSpace, MAX_CONTACT_SHEET_BORDER_PX, MAX_CONTACT_SHEET_PADDING_PX, MAX_CUBE_1D_SIZE,
    MAX_CUBE_3D_SIZE, MAX_CUBE_LINE_BYTES, MAX_CUBE_TITLE_BYTES, MetadataPolicy, ProfileColorSpace,
    SoftProofOptions, SoftProofTransform, SolveStatus, TiffCmykOptions, TiffInkSet,
    UltraHdrMetadataMode, apply_cube_lut_rgba_f32, apply_edit_delta_rgba_f32,
    apply_look_profile_rgba_f32, apply_metadata_policy, compose_contact_sheet,
    compute_cull_telemetry, compute_gain_map, decode_bytes, decode_jpeg_scaled,
    decode_jpeg_scaled_with_simd, encode_format_with_policy, encode_format_with_policy_and_xmp,
    encode_gain_map_jpeg, encode_tiff_cmyk_with_budget, encode_tiff_with_budget,
    extract_look_profile, parse_cube_lut, parse_hdrgm_xmp, reconstruct_hdr, scrub_exif,
    scrub_exif_with_report, scrub_gain_map, scrub_xmp, scrub_xmp_preserving_gain_map,
    solve_look_profile_with_lut,
};

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

fn maybe_dump(name: &str, bytes: &[u8]) {
    if let Ok(dir) = std::env::var("LIBIMG_TEST_DUMP_DIR")
        && !dir.is_empty()
    {
        let p = PathBuf::from(dir);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join(name), bytes).unwrap();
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

fn build_icc_v2(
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
    hdr[8..12].copy_from_slice(&[2, 0x40, 0, 0]);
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

fn build_rgb_icc_v2() -> Arc<[u8]> {
    let gamma22 = curv_tag(&[0x0233]);
    Arc::from(build_icc_v2(
        b"mntr",
        b"RGB ",
        b"XYZ ",
        &[
            (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
            (b"rXYZ", xyz_tag(0.4360, 0.2225, 0.0139)),
            (b"gXYZ", xyz_tag(0.3851, 0.7169, 0.0971)),
            (b"bXYZ", xyz_tag(0.1431, 0.0606, 0.7141)),
            (b"rTRC", gamma22.clone()),
            (b"gTRC", gamma22.clone()),
            (b"bTRC", gamma22),
        ],
    ))
}

fn build_cmyk_icc_v2() -> Arc<[u8]> {
    let mut a2b_clut = Vec::with_capacity(16 * 3);
    for c in 0..2u8 {
        for m in 0..2u8 {
            for y in 0..2u8 {
                for k in 0..2u8 {
                    let l = if k == 1 {
                        20
                    } else {
                        240u8.saturating_sub((c + m + y) * 60)
                    };
                    a2b_clut.extend_from_slice(&[l, 128, 128]);
                }
            }
        }
    }
    let mut b2a_clut = Vec::with_capacity(8 * 4);
    for l in 0..2u8 {
        for a in 0..2u8 {
            for b in 0..2u8 {
                let k = if l == 0 { 255 } else { 0 };
                let c = if l == 1 && a == 0 { 80 } else { 0 };
                let m = if l == 1 && a == 1 { 80 } else { 0 };
                let y = if l == 1 && b == 1 { 80 } else { 0 };
                b2a_clut.extend_from_slice(&[c, m, y, k]);
            }
        }
    }
    Arc::from(build_icc_v2(
        b"prtr",
        b"CMYK",
        b"Lab ",
        &[
            (b"wtpt", xyz_tag(0.9642, 1.0, 0.8249)),
            (b"A2B0", build_mft1_tag(4, 3, 2, &a2b_clut)),
            (b"B2A0", build_mft1_tag(3, 4, 2, &b2a_clut)),
        ],
    ))
}

fn make_smooth_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    let wf = (w.max(2) - 1) as f32;
    let hf = (h.max(2) - 1) as f32;
    for y in 0..h {
        let v = y as f32 / hf;
        for x in 0..w {
            let u = x as f32 / wf;
            let r = (20.0 + 210.0 * u).round() as u8;
            let g = (25.0 + 200.0 * v).round() as u8;
            let b = (128.0
                + 95.0 * (u * core::f32::consts::PI).sin() * (v * core::f32::consts::PI).cos())
            .round() as u8;
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn box_downsample_mae(
    full: &[u8],
    (fw, fh): (u32, u32),
    scaled: &[u8],
    (sw, sh): (u32, u32),
    ch: usize,
    denom: u32,
) -> f64 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for sy in 0..sh {
        let y0 = sy * denom;
        let y1 = (y0 + denom).min(fh);
        for sx in 0..sw {
            let x0 = sx * denom;
            let x1 = (x0 + denom).min(fw);
            let cnt = ((x1 - x0) * (y1 - y0)) as f64;
            for c in 0..ch {
                let mut acc = 0u64;
                for y in y0..y1 {
                    for x in x0..x1 {
                        acc += u64::from(full[((y * fw + x) as usize) * ch + c]);
                    }
                }
                let ref_v = acc as f64 / cnt;
                let got_v = f64::from(scaled[((sy * sw + sx) as usize) * ch + c]);
                sum += (got_v - ref_v).abs();
                n += 1;
            }
        }
    }
    sum / n as f64
}

fn parse_classic_tiff_ifd0(bytes: &[u8]) -> BTreeMap<u16, (u16, u32, Vec<u8>)> {
    assert!(bytes.len() >= 8);
    let be = match &bytes[0..2] {
        b"II" => false,
        b"MM" => true,
        other => panic!("bad TIFF endian: {other:?}"),
    };
    let r16 = |s: &[u8]| {
        if be {
            u16::from_be_bytes([s[0], s[1]])
        } else {
            u16::from_le_bytes([s[0], s[1]])
        }
    };
    let r32 = |s: &[u8]| {
        if be {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        }
    };
    assert_eq!(r16(&bytes[2..4]), 42);
    let off = r32(&bytes[4..8]) as usize;
    let count = r16(&bytes[off..off + 2]) as usize;
    let mut prev_tag = None;
    let mut map = BTreeMap::new();
    for i in 0..count {
        let e = &bytes[off + 2 + i * 12..off + 2 + (i + 1) * 12];
        let tag = r16(&e[0..2]);
        if let Some(p) = prev_tag {
            assert!(tag > p, "TIFF IFD0 tags not strictly sorted: {p} -> {tag}");
        }
        prev_tag = Some(tag);
        let ty = r16(&e[2..4]);
        let cnt = r32(&e[4..8]);
        let unit = match ty {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 => 8,
            _ => panic!("unexpected TIFF type {ty}"),
        };
        let len = cnt as usize * unit;
        let val = if len <= 4 {
            e[8..8 + len].to_vec()
        } else {
            let vo = r32(&e[8..12]) as usize;
            bytes[vo..vo + len].to_vec()
        };
        map.insert(tag, (ty, cnt, val));
    }
    map
}

fn push_u16(v: &mut Vec<u8>, x: u16, be: bool) {
    v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
}

fn push_u32(v: &mut Vec<u8>, x: u32, be: bool) {
    v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
}

fn u16_bytes(x: u16, be: bool) -> Vec<u8> {
    if be {
        x.to_be_bytes().to_vec()
    } else {
        x.to_le_bytes().to_vec()
    }
}

fn u32_bytes(x: u32, be: bool) -> Vec<u8> {
    if be {
        x.to_be_bytes().to_vec()
    } else {
        x.to_le_bytes().to_vec()
    }
}

fn rat_bytes(n: u32, d: u32, be: bool) -> Vec<u8> {
    let mut v = u32_bytes(n, be);
    v.extend_from_slice(&u32_bytes(d, be));
    v
}

fn ifd_len(entries: &[(u16, u16, u32, Vec<u8>)]) -> usize {
    let mut n = 2 + entries.len() * 12 + 4;
    for (_, _, _, b) in entries {
        if b.len() > 4 {
            n += b.len() + (b.len() & 1);
        }
    }
    n
}

fn write_ifd(out: &mut Vec<u8>, entries: &mut [(u16, u16, u32, Vec<u8>)], next_ifd: u32, be: bool) {
    entries.sort_by_key(|e| e.0);
    let base = out.len();
    push_u16(out, entries.len() as u16, be);
    let mut cur = base + 2 + entries.len() * 12 + 4;
    for (tag, ty, cnt, b) in entries.iter() {
        push_u16(out, *tag, be);
        push_u16(out, *ty, be);
        push_u32(out, *cnt, be);
        if b.len() <= 4 {
            let mut inl = [0u8; 4];
            inl[..b.len()].copy_from_slice(b);
            out.extend_from_slice(&inl);
        } else {
            push_u32(out, cur as u32, be);
            cur += b.len() + (b.len() & 1);
        }
    }
    push_u32(out, next_ifd, be);
    for (_, _, _, b) in entries.iter() {
        if b.len() > 4 {
            out.extend_from_slice(b);
            if b.len() & 1 == 1 {
                out.push(0);
            }
        }
    }
}

const RICH_XMP: &str = concat!(
    "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>",
    "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"SecretToolkit 9.9\">",
    "<!-- SECRET-COMMENT-XYZ -->",
    "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
    "<rdf:Description rdf:about=\"file:///secret/path/frame.dng\"",
    " xmlns:dc=\"http://purl.org/dc/elements/1.1/\"",
    " xmlns:xmpRights=\"http://ns.adobe.com/xap/1.0/rights/\"",
    " xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"",
    " xmlns:exifEX=\"http://cipa.jp/exif/1.0/\"",
    " xmlns:aux=\"http://ns.adobe.com/exif/1.0/aux/\"",
    " xmlns:photoshop=\"http://ns.adobe.com/photoshop/1.0/\"",
    " xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"",
    " xmlns:mudroom=\"https://example.invalid/ns/mudroom-private/1.0/\"",
    " xmpRights:Marked=\"True\"",
    " exif:GPSLatitude=\"37,46.1234N\"",
    " exif:GPSLongitude=\"122,25.5678W\"",
    " exif:FNumber=\"28/10\"",
    " exifEX:LensSerialNumber=\"XMP-LENS-777\"",
    " aux:SerialNumber=\"XMP-SN-888\"",
    " photoshop:City=\"SecretCity\"",
    " photoshop:Credit=\"Studio Example Credit\"",
    " crs:RawFileName=\"SECRET_RAW.CR3\"",
    " mudroom:PrivateTag=\"MUDROOM-SECRET\">",
    "<dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">Harbor Dusk</rdf:li></rdf:Alt></dc:title>",
    "<dc:creator><rdf:Seq><rdf:li>Ada Photographer</rdf:li></rdf:Seq></dc:creator>",
    "<dc:rights><rdf:Alt><rdf:li xml:lang=\"x-default\">Copyright 2026 Studio Example</rdf:li></rdf:Alt></dc:rights>",
    "<mudroom:Notes>MUDROOM-NOTE-SECRET</mudroom:Notes>",
    "</rdf:Description>",
    "</rdf:RDF>",
    "</x:xmpmeta>",
    "<?xpacket end=\"w\"?>"
);

const SECRET_SENTINELS: &[&[u8]] = &[
    b"DNG-SN-999111",
    b"SECRET-HOST",
    b"BODY-SN-123456",
    b"LENS-SN-654321",
    b"SECRET-OWNER",
    b"UID-SECRET-777",
    b"MAKER-SECRET-BLOB",
    b"PRIVATE-NOTE-42",
    b"GPS-SECRET-LOC",
    b"SLACK-SECRET-THUMB",
    b"SECRET-COMMENT-XYZ",
    b"SecretToolkit",
    b"file:///secret/path",
    b"37,46.1234N",
    b"122,25.5678W",
    b"XMP-LENS-777",
    b"XMP-SN-888",
    b"SecretCity",
    b"SECRET_RAW.CR3",
    b"MUDROOM-SECRET",
    b"MUDROOM-NOTE-SECRET",
    b"mudroom-private",
    b"xmlns:mudroom",
];

fn build_rich_exif(be: bool, include_embedded_xmp: bool) -> Vec<u8> {
    let ascii = |tag: u16, s: &[u8]| (tag, 2u16, s.len() as u32, s.to_vec());
    let undef = |tag: u16, s: &[u8]| (tag, 7u16, s.len() as u32, s.to_vec());

    let mut exif_ifd = vec![
        (0x829A, 5, 1, rat_bytes(1, 250, be)), // ExposureTime
        undef(0x927C, b"MAKER-SECRET-BLOB"),
        undef(0x9286, b"ASCII\0\0\0PRIVATE-NOTE-42"),
        ascii(0xA420, b"UID-SECRET-777\0"),
        ascii(0xA430, b"SECRET-OWNER\0"),
        ascii(0xA431, b"BODY-SN-123456\0"),
        ascii(0xA435, b"LENS-SN-654321\0"),
    ];
    let mut gps_lat = rat_bytes(37, 1, be);
    gps_lat.extend_from_slice(&rat_bytes(46, 1, be));
    gps_lat.extend_from_slice(&rat_bytes(1234, 100, be));
    let mut gps_ifd = vec![
        ascii(0x0001, b"N\0"),
        (0x0002, 5, 3, gps_lat),
        undef(0x001B, b"ASCII\0\0\0GPS-SECRET-LOC"),
    ];

    let mut ifd0 = vec![
        ascii(0x010F, b"ExampleCam\0"),
        ascii(0x0110, b"ModelX\0"),
        (0x0112, 3, 1, u16_bytes(6, be)), // Rotate90
        ascii(0x013B, b"Ada Photographer\0"),
        ascii(0x013C, b"SECRET-HOST\0"),
        ascii(0x8298, b"Copyright 2026 Studio Example\0"),
        ascii(0xC62F, b"DNG-SN-999111\0"),
        (0x8769, 4, 1, vec![0; 4]),
        (0x8825, 4, 1, vec![0; 4]),
    ];
    if include_embedded_xmp {
        ifd0.push((
            0x02BC,
            1,
            RICH_XMP.len() as u32,
            RICH_XMP.as_bytes().to_vec(),
        ));
    }

    let ifd0_off = 8usize;
    let exif_off = ifd0_off + ifd_len(&ifd0);
    let gps_off = exif_off + ifd_len(&exif_ifd);
    let ifd1_off = gps_off + ifd_len(&gps_ifd);
    for e in &mut ifd0 {
        if e.0 == 0x8769 {
            e.3 = u32_bytes(exif_off as u32, be);
        } else if e.0 == 0x8825 {
            e.3 = u32_bytes(gps_off as u32, be);
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(if be { b"MM" } else { b"II" });
    push_u16(&mut out, 42, be);
    push_u32(&mut out, ifd0_off as u32, be);
    write_ifd(&mut out, &mut ifd0, ifd1_off as u32, be);
    assert_eq!(out.len(), exif_off);
    write_ifd(&mut out, &mut exif_ifd, 0, be);
    assert_eq!(out.len(), gps_off);
    write_ifd(&mut out, &mut gps_ifd, 0, be);
    assert_eq!(out.len(), ifd1_off);
    // Minimal IFD1 + trailing slack thumbnail sentinel.
    let mut ifd1 = vec![(0x0103, 3, 1, u16_bytes(6, be))];
    write_ifd(&mut out, &mut ifd1, 0, be);
    out.extend_from_slice(b"SLACK-SECRET-THUMB");
    out
}

#[test]
fn jpeg_dct_shrink_on_load_dims_accuracy_orientation_and_budget() {
    let budget = ResourceBudget::default();

    assert_eq!(JpegScale::from_denominator(1).unwrap(), JpegScale::Full);
    assert_eq!(JpegScale::from_denominator(2).unwrap(), JpegScale::Half);
    assert_eq!(JpegScale::from_denominator(4).unwrap(), JpegScale::Quarter);
    assert_eq!(JpegScale::from_denominator(8).unwrap(), JpegScale::Eighth);
    for bad in [0, 3, 5, 16, u32::MAX] {
        assert!(JpegScale::from_denominator(bad).is_err(), "denom={bad}");
    }
    assert_eq!(
        JpegScale::for_target_max_edge(4000, 3000, 384),
        JpegScale::Eighth
    );
    assert_eq!(
        JpegScale::for_target_max_edge(4000, 3000, 1000),
        JpegScale::Quarter
    );
    assert_eq!(
        JpegScale::for_target_max_edge(4000, 3000, 1500),
        JpegScale::Half
    );
    assert_eq!(
        JpegScale::for_target_max_edge(4000, 3000, 3000),
        JpegScale::Full
    );

    // Exact & odd/non-MCU dimensions across S420, S444, and Gray8.
    for (w, h) in [(1, 1), (7, 9), (17, 33), (129, 97), (256, 192)] {
        let rgb = make_smooth_rgb(w, h);
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        for sub in [JpegSubsampling::S420, JpegSubsampling::S444] {
            let jpeg = encode_jpeg_with_budget(
                &spec,
                &rgb,
                JpegEncodeOptions {
                    quality: 95,
                    subsampling: sub,
                },
                None,
                &budget,
            )
            .unwrap();
            let full = decode_jpeg(&jpeg, &budget).unwrap();
            let full_scaled = decode_jpeg_scaled(
                &jpeg,
                JpegScaledDecodeOptions {
                    scale: JpegScale::Full,
                    apply_orientation: false,
                },
                &budget,
            )
            .unwrap();
            assert_eq!(full_scaled.data, full.data);

            for scale in [JpegScale::Half, JpegScale::Quarter, JpegScale::Eighth] {
                let d = scale.denominator();
                let (ew, eh) = (w.div_ceil(d), h.div_ceil(d));
                assert_eq!(scale.scaled_dims(w, h), (ew, eh));
                let opts = JpegScaledDecodeOptions {
                    scale,
                    apply_orientation: false,
                };
                let dec = decode_jpeg_scaled(&jpeg, opts, &budget).unwrap();
                let dec_simd = decode_jpeg_scaled_with_simd(&jpeg, opts, &budget, true).unwrap();
                assert_eq!((dec.spec.width, dec.spec.height), (ew, eh));
                assert_eq!(dec.spec.format, PixelFormat::RGB8);
                assert_eq!(dec.data, dec_simd.data);
                if w >= 128 && h >= 96 {
                    let mae = box_downsample_mae(&full.data, (w, h), &dec.data, (ew, eh), 3, d);
                    assert!(
                        mae < 3.5,
                        "JPEG {w}x{h} {sub:?} {scale:?} MAE too high: {mae:.3}"
                    );
                }
            }
        }

        // Gray8
        let gray: Vec<u8> = rgb.as_chunks::<3>().0.iter().map(|p| p[0]).collect();
        let gspec = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
        let gjpeg = encode_jpeg_with_budget(
            &gspec,
            &gray,
            JpegEncodeOptions {
                quality: 95,
                subsampling: JpegSubsampling::S444,
            },
            None,
            &budget,
        )
        .unwrap();
        let gfull = decode_jpeg(&gjpeg, &budget).unwrap();
        for scale in [JpegScale::Half, JpegScale::Quarter, JpegScale::Eighth] {
            let d = scale.denominator();
            let (ew, eh) = scale.scaled_dims(w, h);
            let dec = decode_jpeg_scaled(
                &gjpeg,
                JpegScaledDecodeOptions {
                    scale,
                    apply_orientation: false,
                },
                &budget,
            )
            .unwrap();
            assert_eq!((dec.spec.width, dec.spec.height), (ew, eh));
            assert_eq!(dec.spec.format, PixelFormat::GRAY8);
            if w >= 128 && h >= 96 {
                let mae = box_downsample_mae(&gfull.data, (w, h), &dec.data, (ew, eh), 1, d);
                assert!(mae < 2.5, "Gray {w}x{h} {scale:?} MAE={mae:.3}");
            }
        }
    }

    // All 8 EXIF orientations (asymmetric 96x64).
    let (ow_in, oh_in) = (96u32, 64u32);
    let orgb = make_smooth_rgb(ow_in, oh_in);
    for code in 1u16..=8 {
        let orient = Orientation::from_exif(code).unwrap();
        let mut spec = ImageSpec::new(ow_in, oh_in, PixelFormat::RGB8).unwrap();
        spec.orientation = Some(orient);
        let jpeg = encode_jpeg_with_budget(
            &spec,
            &orgb,
            JpegEncodeOptions {
                quality: 92,
                subsampling: JpegSubsampling::S420,
            },
            None,
            &budget,
        )
        .unwrap();
        let raw = decode_jpeg_scaled(
            &jpeg,
            JpegScaledDecodeOptions {
                scale: JpegScale::Quarter,
                apply_orientation: false,
            },
            &budget,
        )
        .unwrap();
        let upright = decode_jpeg_scaled(
            &jpeg,
            JpegScaledDecodeOptions {
                scale: JpegScale::Quarter,
                apply_orientation: true,
            },
            &budget,
        )
        .unwrap();
        let (rw, rh) = (raw.spec.width as usize, raw.spec.height as usize);
        let (exp_w, exp_h) = orient.oriented_dims(raw.spec.width, raw.spec.height);
        assert_eq!((upright.spec.width, upright.spec.height), (exp_w, exp_h));
        if !orient.is_identity() {
            assert_eq!(upright.spec.orientation, Some(Orientation::Normal));
            let exif = upright.spec.exif.as_deref().unwrap();
            assert_eq!(
                libimg::codec::exif::parse_exif_orientation(exif, 1024),
                Some(Orientation::Normal)
            );
        }
        for oy in 0..exp_h as usize {
            for ox in 0..exp_w as usize {
                let (sx, sy) = orient.map_oriented_to_source(ox, oy, rw, rh);
                let got = &upright.data[(oy * exp_w as usize + ox) * 3..][..3];
                let exp = &raw.data[(sy * rw + sx) * 3..][..3];
                assert_eq!(got, exp, "orient={orient:?} at ({ox},{oy})");
            }
        }
    }

    // Zero full-frame intermediate pixel buffer proof:
    // 1024x1024 RGB full frame = 3,145,728 B; 1/8 = 49,152 B; 1/4 = 196,608 B.
    let big_rgb = make_smooth_rgb(1024, 1024);
    let big_spec = ImageSpec::new(1024, 1024, PixelFormat::RGB8).unwrap();
    let big_jpeg = encode_jpeg_with_budget(
        &big_spec,
        &big_rgb,
        JpegEncodeOptions::default(),
        None,
        &budget,
    )
    .unwrap();
    let tight_eighth = ResourceBudget {
        max_live_bytes: 256 * 1024,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_jpeg(&big_jpeg, &tight_eighth).unwrap_err().kind(),
        Some(BudgetKind::LiveBytes)
    );
    let ctx = ImgContext::new(tight_eighth.clone()).unwrap();
    let dec8 = ctx
        .decode_jpeg_scaled(
            &big_jpeg,
            JpegScaledDecodeOptions {
                scale: JpegScale::Eighth,
                apply_orientation: false,
            },
        )
        .unwrap();
    assert_eq!((dec8.spec.width, dec8.spec.height), (128, 128));

    let tight_quarter = ResourceBudget {
        max_live_bytes: 512 * 1024,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_jpeg(&big_jpeg, &tight_quarter).unwrap_err().kind(),
        Some(BudgetKind::LiveBytes)
    );
    let dec4 = decode_jpeg_scaled(
        &big_jpeg,
        JpegScaledDecodeOptions {
            scale: JpegScale::Quarter,
            apply_orientation: false,
        },
        &tight_quarter,
    )
    .unwrap();
    assert_eq!((dec4.spec.width, dec4.spec.height), (256, 256));

    // Too tight even for 1/8 output buffer (49,152 B).
    let too_tight = ResourceBudget {
        max_live_bytes: 16 * 1024,
        ..ResourceBudget::default()
    };
    assert_eq!(
        decode_jpeg_scaled(
            &big_jpeg,
            JpegScaledDecodeOptions {
                scale: JpegScale::Eighth,
                apply_orientation: false,
            },
            &too_tight,
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );

    // Dimension limits still enforced on full coded dimensions.
    let small_dim = ResourceBudget {
        max_width: 512,
        ..ResourceBudget::default()
    };
    assert!(
        decode_jpeg_scaled(
            &big_jpeg,
            JpegScaledDecodeOptions {
                scale: JpegScale::Eighth,
                apply_orientation: false,
            },
            &small_dim,
        )
        .is_err()
    );

    // Adversarial: empty, bad SOI, truncated MCU runs, and byte-flipped scan data.
    for scale in [JpegScale::Half, JpegScale::Quarter, JpegScale::Eighth] {
        let opts = JpegScaledDecodeOptions {
            scale,
            apply_orientation: true,
        };
        assert!(decode_jpeg_scaled(&[], opts, &budget).is_err());
        assert!(decode_jpeg_scaled(b"NOTJPEG", opts, &budget).is_err());
        for frac in 1..20 {
            let cut = (big_jpeg.len() * frac) / 20;
            let res = decode_jpeg_scaled(&big_jpeg[..cut], opts, &budget);
            assert!(
                res.is_err(),
                "expected error for truncated {cut}/{}",
                big_jpeg.len()
            );
        }
        // Corrupt scan bytes (must never panic).
        for step in 1..=10 {
            let mut bad = big_jpeg.clone();
            let idx = (bad.len() / 2) + (step * 17) % (bad.len() / 2 - 2);
            bad[idx] ^= 0xFF;
            let _ = decode_jpeg_scaled(&bad, opts, &budget);
        }
    }

    // Optional black-box cjpeg fixtures (progressive, 4:2:2, DRI restart intervals).
    if let Ok(dir) = std::env::var("LIBIMG_TEST_ORACLE_JPEG_DIR")
        && !dir.is_empty()
    {
        let mut checked = 0usize;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("jpg") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let full = decode_jpeg(&bytes, &budget).unwrap();
            let ch = full.spec.format.bytes_per_pixel().unwrap();
            for scale in [JpegScale::Half, JpegScale::Quarter, JpegScale::Eighth] {
                let d = scale.denominator();
                let dec = decode_jpeg_scaled(
                    &bytes,
                    JpegScaledDecodeOptions {
                        scale,
                        apply_orientation: false,
                    },
                    &budget,
                )
                .unwrap();
                let mae = box_downsample_mae(
                    &full.data,
                    (full.spec.width, full.spec.height),
                    &dec.data,
                    (dec.spec.width, dec.spec.height),
                    ch,
                    d,
                );
                assert!(
                    mae < 4.5,
                    "oracle JPEG {} {scale:?} MAE={mae:.3}",
                    path.display()
                );
                eprintln!(
                    "ORACLE_JPEG_OK {} {scale:?} {}x{} mae={mae:.3}",
                    path.file_name().unwrap().to_string_lossy(),
                    dec.spec.width,
                    dec.spec.height
                );
            }
            checked += 1;
        }
        assert!(checked > 0, "LIBIMG_TEST_ORACLE_JPEG_DIR had no .jpg files");
    }
}

#[test]
fn contact_sheet_fit_focus_crop_orientation_borders_and_bounds() {
    let budget = ResourceBudget::default();

    // 40x20 RGB with unique (x, y) encoding for exact 1:1 FocusCrop verification.
    let (w, h) = (40u32, 20u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[x as u8, y as u8, 123]);
        }
    }
    let spec_rgb = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    let mut spec_rot = spec_rgb.clone();
    spec_rot.orientation = Some(Orientation::Rotate90);

    // Small 8x6 Gray8, 12x12 RGBA16, 10x10 RGBA_F32.
    let gray = vec![200u8; 8 * 6];
    let spec_gray = ImageSpec::new(8, 6, PixelFormat::GRAY8).unwrap();
    let mut rgba16 = Vec::new();
    for _ in 0..12 * 12 {
        for s in [65535u16, 0, 32768, 65535] {
            rgba16.extend_from_slice(&s.to_ne_bytes());
        }
    }
    let spec_rgba16 = ImageSpec::new(12, 12, PixelFormat::RGBA16).unwrap();
    let mut rgbaf32 = Vec::new();
    for _ in 0..10 * 10 {
        for s in [0.0f32, 1.0, 0.5, 1.0] {
            rgbaf32.extend_from_slice(&s.to_ne_bytes());
        }
    }
    let spec_rgbaf32 = ImageSpec::new(10, 10, PixelFormat::RGBA_F32).unwrap();

    let items = [
        ContactSheetItem {
            frame_index: 10,
            spec: &spec_rgb,
            data: &rgb,
            mode: ContactSheetCellMode::Fit,
        },
        ContactSheetItem {
            frame_index: 21,
            spec: &spec_rot,
            data: &rgb,
            mode: ContactSheetCellMode::Fit,
        },
        ContactSheetItem {
            frame_index: 32,
            spec: &spec_rgb,
            data: &rgb,
            mode: ContactSheetCellMode::FocusCrop {
                center_x: 20,
                center_y: 10,
            },
        },
        ContactSheetItem {
            frame_index: 43,
            spec: &spec_rgb,
            data: &rgb,
            mode: ContactSheetCellMode::FocusCrop {
                center_x: u32::MAX,
                center_y: 0,
            },
        },
        ContactSheetItem {
            frame_index: 54,
            spec: &spec_gray,
            data: &gray,
            mode: ContactSheetCellMode::FocusCrop {
                center_x: 4,
                center_y: 3,
            },
        },
        ContactSheetItem {
            frame_index: 65,
            spec: &spec_rgba16,
            data: &rgba16,
            mode: ContactSheetCellMode::Fit,
        },
        ContactSheetItem {
            frame_index: 76,
            spec: &spec_rgbaf32,
            data: &rgbaf32,
            mode: ContactSheetCellMode::Fit,
        },
    ];

    let cfg = ContactSheetSpec {
        columns: 3,
        cell_width: 16,
        cell_height: 12,
        padding: 2,
        border_px: 1,
        background: [11, 22, 33, 255],
        border_color: [240, 10, 20, 255],
        apply_orientation: true,
        draw_frame_indices: false,
    };
    let s1 = compose_contact_sheet(&items, &cfg, &budget).unwrap();
    let s2 = compose_contact_sheet(&items, &cfg, &budget).unwrap();
    assert_eq!(s1.data, s2.data, "contact sheet must be deterministic");
    assert_eq!(s1.columns, 3);
    assert_eq!(s1.rows, 3);
    assert_eq!(s1.cells.len(), items.len());
    assert_eq!(s1.spec.format, PixelFormat::RGBA8);

    let sw = s1.spec.width as usize;
    let px_at = |d: &[u8], x: u32, y: u32| -> [u8; 4] {
        let i = (y as usize * sw + x as usize) * 4;
        [d[i], d[i + 1], d[i + 2], d[i + 3]]
    };

    // Check non-overlapping ROIs, containment, and 1px border ring.
    for (i, c) in s1.cells.iter().enumerate() {
        assert_eq!(c.item_index, i);
        assert_eq!(c.frame_index, items[i].frame_index);
        assert!(c.cell_roi.x + c.cell_roi.width <= s1.spec.width);
        assert!(c.cell_roi.y + c.cell_roi.height <= s1.spec.height);
        assert!(c.image_roi.x >= c.cell_roi.x && c.image_roi.y >= c.cell_roi.y);
        assert!(c.image_roi.x + c.image_roi.width <= c.cell_roi.x + c.cell_roi.width);
        assert!(c.image_roi.y + c.image_roi.height <= c.cell_roi.y + c.cell_roi.height);
        assert_eq!(
            px_at(&s1.data, c.cell_roi.x - 1, c.cell_roi.y),
            cfg.border_color
        );
        assert_eq!(
            px_at(&s1.data, c.cell_roi.x, c.cell_roi.y - 1),
            cfg.border_color
        );
        assert_eq!(
            px_at(&s1.data, c.cell_roi.x + c.cell_roi.width, c.cell_roi.y),
            cfg.border_color
        );
        assert_eq!(
            px_at(&s1.data, c.cell_roi.x, c.cell_roi.y + c.cell_roi.height),
            cfg.border_color
        );
        for other in &s1.cells[i + 1..] {
            let disjoint = c.cell_roi.x + c.cell_roi.width <= other.cell_roi.x
                || other.cell_roi.x + other.cell_roi.width <= c.cell_roi.x
                || c.cell_roi.y + c.cell_roi.height <= other.cell_roi.y
                || other.cell_roi.y + other.cell_roi.height <= c.cell_roi.y;
            assert!(disjoint, "cells {i} and {} overlap", other.item_index);
        }
    }

    // Rotated item swaps oriented dimensions (40x20 -> 20x40).
    assert_eq!(s1.cells[1].applied_orientation, Orientation::Rotate90);
    assert_eq!(
        (
            s1.cells[1].source_oriented_width,
            s1.cells[1].source_oriented_height
        ),
        (20, 40)
    );
    assert!(s1.cells[1].image_roi.height > s1.cells[1].image_roi.width);

    // Exact 1:1 FocusCrop pixel verification (cells 2 and 3).
    for idx in [2usize, 3usize] {
        let c = &s1.cells[idx];
        assert!(c.is_focus_crop);
        assert_eq!((c.image_roi.width, c.image_roi.height), (16, 12));
        for dy in 0..c.image_roi.height {
            for dx in 0..c.image_roi.width {
                let got = px_at(&s1.data, c.image_roi.x + dx, c.image_roi.y + dy);
                assert_eq!(
                    got,
                    [
                        (c.source_roi.x + dx) as u8,
                        (c.source_roi.y + dy) as u8,
                        123,
                        255
                    ]
                );
            }
        }
    }
    assert_eq!(s1.cells[3].source_roi.x + s1.cells[3].source_roi.width, w);
    assert_eq!(s1.cells[3].source_roi.y, 0);

    // Smaller-than-cell FocusCrop centered inside cell.
    let c4 = &s1.cells[4];
    assert_eq!((c4.image_roi.width, c4.image_roi.height), (8, 6));
    assert_eq!(c4.image_roi.x - c4.cell_roi.x, 4);
    assert_eq!(c4.image_roi.y - c4.cell_roi.y, 3);
    assert_eq!(
        px_at(&s1.data, c4.cell_roi.x, c4.cell_roi.y),
        cfg.background
    );

    // Frame-index badges toggle cleanly and distinguish frame indices.
    let mut cfg_badge = cfg;
    cfg_badge.cell_width = 32;
    cfg_badge.cell_height = 24;
    cfg_badge.draw_frame_indices = true;
    let b_a = compose_contact_sheet(&items[..1], &cfg_badge, &budget).unwrap();
    let mut alt_item = items[0];
    alt_item.frame_index = 99;
    let b_b = compose_contact_sheet(&[alt_item], &cfg_badge, &budget).unwrap();
    assert_ne!(b_a.data, b_b.data);

    // All 8 orientations in FocusCrop match map_oriented_to_source.
    for code in 1u16..=8 {
        let orient = Orientation::from_exif(code).unwrap();
        let mut sp = spec_rgb.clone();
        sp.orientation = Some(orient);
        let it = ContactSheetItem {
            frame_index: u32::from(code),
            spec: &sp,
            data: &rgb,
            mode: ContactSheetCellMode::FocusCrop {
                center_x: 0,
                center_y: 0,
            },
        };
        let sh = compose_contact_sheet(
            &[it],
            &ContactSheetSpec {
                columns: 1,
                cell_width: 40,
                cell_height: 40,
                padding: 0,
                border_px: 0,
                apply_orientation: true,
                draw_frame_indices: false,
                ..ContactSheetSpec::default()
            },
            &budget,
        )
        .unwrap();
        let c = &sh.cells[0];
        let (sx, sy) = orient.map_oriented_to_source(3, 5, w as usize, h as usize);
        let i = ((c.image_roi.y + 5) * sh.spec.width + (c.image_roi.x + 3)) as usize * 4;
        assert_eq!(&sh.data[i..i + 3], &[sx as u8, sy as u8, 123], "{orient:?}");
    }

    // Adversarial & budget checks.
    assert!(compose_contact_sheet(&[], &cfg, &budget).is_err());
    for bad in [
        ContactSheetSpec { columns: 0, ..cfg },
        ContactSheetSpec {
            cell_width: 0,
            ..cfg
        },
        ContactSheetSpec {
            cell_height: 0,
            ..cfg
        },
        ContactSheetSpec {
            border_px: MAX_CONTACT_SHEET_BORDER_PX + 1,
            ..cfg
        },
        ContactSheetSpec {
            padding: MAX_CONTACT_SHEET_PADDING_PX + 1,
            ..cfg
        },
    ] {
        assert!(compose_contact_sheet(&items[..1], &bad, &budget).is_err());
    }
    let bad_item = ContactSheetItem {
        data: &rgb[..rgb.len() - 1],
        ..items[0]
    };
    assert!(compose_contact_sheet(&[bad_item], &cfg, &budget).is_err());
    assert!(
        compose_contact_sheet(
            &items,
            &cfg,
            &ResourceBudget {
                max_tile_count: 4,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert_eq!(
        compose_contact_sheet(
            &items,
            &cfg,
            &ResourceBudget {
                max_live_bytes: 128,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
}

#[test]
fn cube_lut_parse_tetrahedral_trilinear_adversarial_and_look_profile() {
    let budget = ResourceBudget::default();

    // 1D LUT with BOM, CRLF, comments, TITLE, DOMAIN_MIN/MAX, scientific notation.
    let cube_1d = "\u{feff}# header comment\r\nTITLE \"Warm 1D\"\r\nDOMAIN_MIN -1.0 0.0 0.0\r\nDOMAIN_MAX 1.0 2.0 1.0\r\nLUT_1D_SIZE 3\r\n0.0 0.0 0.0e0\r\n0.5 0.25 0.5\r\n1.0 1.0 1.0\r\n";
    let l1 = parse_cube_lut(cube_1d.as_bytes(), &budget).unwrap();
    assert_eq!(l1.kind(), CubeLutKind::OneD);
    assert_eq!(l1.size(), 3);
    assert_eq!(l1.title(), Some("Warm 1D"));
    let v = l1.eval_rgb([0.0, 1.0, 0.5], ClutInterpolation::Tetrahedral);
    assert!((v[0] - 0.5).abs() < 1e-6 && (v[1] - 0.25).abs() < 1e-6 && (v[2] - 0.5).abs() < 1e-6);
    // Clamping outside domain & non-finite safety.
    assert_eq!(
        l1.eval_rgb([-5.0, 9.0, 2.0], ClutInterpolation::Trilinear),
        [0.0, 1.0, 1.0]
    );
    let nf = l1.eval_rgb(
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        ClutInterpolation::Tetrahedral,
    );
    assert!(nf.iter().all(|x| x.is_finite()));

    // 2x2x2 3D LUT (red fastest, green middle, blue slowest) with neutral diagonal
    // (0,0,0)->(0,0,0) and (1,1,1)->(1,1,1), but biased off-diagonal corners so
    // tetrahedral stays strictly on the gray axis while trilinear pulls off-axis!
    let cube_3d = "\
TITLE \"Neutral Test\"
LUT_3D_SIZE 2
0.0 0.0 0.0
0.9 0.2 0.1
0.1 0.9 0.2
0.8 0.8 0.0
0.2 0.1 0.9
0.8 0.0 0.8
0.0 0.8 0.8
1.0 1.0 1.0
";
    let l3 = CubeLut::parse(cube_3d.as_bytes(), &budget).unwrap();
    assert_eq!(l3.kind(), CubeLutKind::ThreeD);
    assert_eq!(l3.size(), 2);
    assert_eq!(
        l3.eval_rgb([1.0, 0.0, 0.0], ClutInterpolation::Tetrahedral),
        [0.9, 0.2, 0.1]
    );
    assert_eq!(
        l3.eval_rgb([0.0, 1.0, 0.0], ClutInterpolation::Tetrahedral),
        [0.1, 0.9, 0.2]
    );
    assert_eq!(
        l3.eval_rgb([0.0, 0.0, 1.0], ClutInterpolation::Tetrahedral),
        [0.2, 0.1, 0.9]
    );
    let tet_mid = l3.eval_rgb([0.5, 0.5, 0.5], ClutInterpolation::Tetrahedral);
    let tri_mid = l3.eval_rgb([0.5, 0.5, 0.5], ClutInterpolation::Trilinear);
    for c in 0..3 {
        assert!((tet_mid[c] - 0.5).abs() < 1e-6, "tet_mid={tet_mid:?}");
        assert!((tri_mid[c] - 0.475).abs() < 1e-6, "tri_mid={tri_mid:?}");
    }

    // All 6 simplex permutations on an affine 3x3x3 LUT match exact affine map.
    let mut affine_entries = Vec::new();
    let affine = |r: f32, g: f32, b: f32| {
        [
            0.1 + 0.7 * r + 0.1 * g - 0.05 * b,
            0.05 + 0.15 * r + 0.8 * g + 0.05 * b,
            0.2 - 0.1 * r + 0.05 * g + 0.65 * b,
        ]
    };
    for ib in 0..3 {
        for ig in 0..3 {
            for ir in 0..3 {
                affine_entries.push(affine(ir as f32 * 0.5, ig as f32 * 0.5, ib as f32 * 0.5));
            }
        }
    }
    let la = CubeLut::from_3d(3, [0.0; 3], [1.0; 3], affine_entries, &budget).unwrap();
    for pt in [
        [0.4, 0.25, 0.1],
        [0.4, 0.1, 0.25],
        [0.25, 0.4, 0.1],
        [0.1, 0.4, 0.25],
        [0.25, 0.1, 0.4],
        [0.1, 0.25, 0.4],
    ] {
        let exp = affine(pt[0], pt[1], pt[2]);
        for interp in [ClutInterpolation::Tetrahedral, ClutInterpolation::Trilinear] {
            let got = la.eval_rgb(pt, interp);
            for c in 0..3 {
                assert!(
                    (got[c] - exp[c]).abs() < 1e-5,
                    "{interp:?} {pt:?}: {got:?} vs {exp:?}"
                );
            }
        }
    }

    // Identity 3D in Srgb color space round-trips cleanly & preserves alpha; strength blends.
    let id3 = CubeLut::identity_3d(5, &budget).unwrap();
    let mut px = [[0.2, 0.5, 0.8, 0.37]];
    apply_cube_lut_rgba_f32(
        &mut px,
        &id3,
        LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: LutColorSpace::Srgb,
            strength: 1.0,
        },
    )
    .unwrap();
    assert!((px[0][0] - 0.2).abs() < 1e-5 && (px[0][1] - 0.5).abs() < 1e-5);
    assert!((px[0][2] - 0.8).abs() < 1e-5 && px[0][3] == 0.37);

    let mut half = [[0.4, 0.25, 0.1, 0.9]];
    apply_cube_lut_rgba_f32(
        &mut half,
        &la,
        LutApplyOptions {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: LutColorSpace::LinearSrgb,
            strength: 0.5,
        },
    )
    .unwrap();
    let exp_full = affine(0.4, 0.25, 0.1);
    for (c, orig) in [0.4f32, 0.25, 0.1].into_iter().enumerate() {
        assert!((half[0][c] - 0.5 * (orig + exp_full[c])).abs() < 1e-5);
    }
    assert_eq!(half[0][3], 0.9);
    for bad_s in [-0.1, 1.01, f32::NAN, f32::INFINITY] {
        assert!(
            LutApplyOptions {
                strength: bad_s,
                ..LutApplyOptions::default()
            }
            .validate()
            .is_err()
        );
    }

    // Adversarial .cube inputs.
    let over_3d = format!("LUT_3D_SIZE {}\n", MAX_CUBE_3D_SIZE + 1);
    let over_1d = format!("LUT_1D_SIZE {}\n", MAX_CUBE_1D_SIZE + 1);
    let long_title = format!(
        "TITLE \"{}\"\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
        "a".repeat(MAX_CUBE_TITLE_BYTES + 1)
    );
    let long_line = format!(
        "# {}\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
        "x".repeat(MAX_CUBE_LINE_BYTES + 10)
    );
    let bad_cubes: &[&[u8]] = &[
        b"",
        b"0 0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
        b"LUT_3D_SIZE 1\n0 0 0\n",
        b"LUT_1D_SIZE 0\n",
        b"LUT_3D_SIZE 99999999999999999999\n",
        over_3d.as_bytes(),
        over_1d.as_bytes(),
        b"DOMAIN_MIN 1 0 0\nDOMAIN_MAX 1 1 1\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
        b"DOMAIN_MIN NaN 0 0\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n0 NaN 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n0 inf 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n-inf 0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n0 0 0\n",
        b"LUT_1D_SIZE 2\n0 0 0\n1 1 1\n0 0 0\n",
        b"LUT_1D_SIZE 2\n0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n0 0 0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n0 0 0\nTITLE \"late\"\n1 1 1\n",
        b"BOGUS_KEY 42\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
        b"LUT_1D_SIZE 2\n\xff\xfe\n",
        long_title.as_bytes(),
        long_line.as_bytes(),
    ];
    for (i, bad) in bad_cubes.iter().enumerate() {
        assert!(
            parse_cube_lut(bad, &budget).is_err(),
            "bad cube #{i} accepted"
        );
    }
    // Tight budget rejects 65^3 table (65^3 * 12 = 3.29 MiB) before allocation.
    assert_eq!(
        parse_cube_lut(
            b"LUT_3D_SIZE 65\n0 0 0\n",
            &ResourceBudget {
                max_live_bytes: 64 * 1024,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
    assert_eq!(
        parse_cube_lut(
            cube_1d.as_bytes(),
            &ResourceBudget {
                max_bytes_read: 16,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::BytesRead)
    );

    // LookProfile + CreativeLutRef integration.
    let mut warm_entries = Vec::new();
    for ib in 0..5 {
        for ig in 0..5 {
            for ir in 0..5 {
                let (r, g, b) = (ir as f32 * 0.25, ig as f32 * 0.25, ib as f32 * 0.25);
                warm_entries.push([(r * 1.06).min(1.0), g, (b * 0.92).min(1.0)]);
            }
        }
    }
    let warm_lut = CubeLut::from_3d(5, [0.0; 3], [1.0; 3], warm_entries, &budget).unwrap();
    let digest = [0xABu8; 32];
    let lut_ref = CreativeLutRef {
        digest: Some(digest),
        color_space: LutColorSpace::LinearSrgb,
        interpolation: ClutInterpolation::Tetrahedral,
        strength: 0.75,
    };
    assert!(lut_ref.matches_digest(&digest));
    assert!(!lut_ref.matches_digest(&[0u8; 32]));

    let side = 64u32;
    let mut src = Vec::with_capacity((side * side) as usize);
    for y in 0..side {
        for x in 0..side {
            let u = x as f32 / (side - 1) as f32;
            let v = y as f32 / (side - 1) as f32;
            src.push([
                0.05 + 0.55 * u,
                0.05 + 0.50 * (0.5 * u + 0.5 * v),
                0.05 + 0.45 * v,
                1.0,
            ]);
        }
    }
    let target_delta = EditDelta {
        ev_delta: 0.35,
        ..EditDelta::default()
    };
    let mut graded_ref = src.clone();
    apply_edit_delta_rgba_f32(&mut graded_ref, &target_delta).unwrap();
    apply_cube_lut_rgba_f32(&mut graded_ref, &warm_lut, lut_ref.to_apply_options()).unwrap();

    let profile = extract_look_profile(side, side, &graded_ref, &budget)
        .unwrap()
        .with_creative_lut(Some(lut_ref));

    // Missing LUT fails closed without mutating input.
    let mut untouched = src.clone();
    assert!(apply_look_profile_rgba_f32(&mut untouched, &profile, &target_delta, None).is_err());
    assert_eq!(untouched, src);
    assert!(solve_look_profile_with_lut(side, side, &src, &profile, None, &budget).is_err());

    // Single-pass apply matches two-step edit + LUT.
    let mut single = src.clone();
    apply_look_profile_rgba_f32(&mut single, &profile, &target_delta, Some(&warm_lut)).unwrap();
    for (a, b) in single.iter().zip(&graded_ref) {
        for c in 0..4 {
            assert!((a[c] - b[c]).abs() < 1e-6);
        }
    }

    // Solver with creative LUT converges closely to target_delta.
    let solved =
        solve_look_profile_with_lut(side, side, &src, &profile, Some(&warm_lut), &budget).unwrap();
    assert_eq!(solved.status, SolveStatus::Matched, "solved={solved:?}");
    assert!(
        (solved.delta.ev_delta - 0.35).abs() < 0.15,
        "ev_delta={}",
        solved.delta.ev_delta
    );
}

#[test]
fn cmyk_tiff_8_and_16_encode_softproof_pairing_and_adversarial() {
    let budget = ResourceBudget::default();
    let cmyk_icc = build_cmyk_icc_v2();
    let (w, h) = (23u32, 17u32);

    let mut cmyk8 = Vec::with_capacity((w * h * 4) as usize);
    let mut cmyk16 = Vec::with_capacity((w * h * 8) as usize);
    for y in 0..h {
        for x in 0..w {
            let vals = [
                ((x * 11) & 0xFF) as u8,
                ((y * 15) & 0xFF) as u8,
                (((x + y) * 7) & 0xFF) as u8,
                ((x * 3 + y * 5) & 0x7F) as u8,
            ];
            cmyk8.extend_from_slice(&vals);
            for v in vals {
                let s = u16::from(v) * 257;
                cmyk16.extend_from_slice(&s.to_ne_bytes());
            }
        }
    }

    let mut spec8 = ImageSpec::new(w, h, PixelFormat::CMYK8).unwrap();
    spec8.color.icc_profile = Some(Arc::clone(&cmyk_icc));
    let mut spec16 = ImageSpec::new(w, h, PixelFormat::CMYK16).unwrap();
    spec16.color.icc_profile = Some(Arc::clone(&cmyk_icc));

    let read_u16s = |b: &[u8]| -> Vec<u16> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    };
    let read_u32 = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);

    for (comp, comp_tag, label) in [
        (TiffCompression::Uncompressed, 1u16, "none"),
        (TiffCompression::Lzw, 5, "lzw"),
        (TiffCompression::Deflate, 8, "deflate"),
        (TiffCompression::PackBits, 32773, "packbits"),
    ] {
        let opts = TiffCmykOptions {
            compression: comp,
            ink_set: Some(TiffInkSet::Cmyk),
            ppi: Some(300),
        };
        for (bits, spec, data) in [(8u16, &spec8, &cmyk8), (16u16, &spec16, &cmyk16)] {
            let enc = encode_tiff_cmyk_with_budget(spec, data, opts, &budget).unwrap();
            maybe_dump(&format!("cmyk{bits}_{label}.tif"), &enc);
            let tags = parse_classic_tiff_ifd0(&enc);
            assert_eq!(read_u16s(&tags[&258].2), vec![bits; 4]);
            assert_eq!(read_u16s(&tags[&259].2), vec![comp_tag]);
            assert_eq!(read_u16s(&tags[&262].2), vec![5]); // Separated (CMYK)
            assert_eq!(read_u16s(&tags[&277].2), vec![4]); // SamplesPerPixel
            assert_eq!(read_u32(&tags[&282].2[0..4]), 300);
            assert_eq!(read_u32(&tags[&282].2[4..8]), 1);
            assert_eq!(read_u32(&tags[&283].2[0..4]), 300);
            assert_eq!(read_u16s(&tags[&296].2), vec![2]); // inch
            assert_eq!(read_u16s(&tags[&332].2), vec![1]); // InkSet = CMYK
            assert!(!tags.contains_key(&338), "CMYK must not emit ExtraSamples");
            assert_eq!(read_u16s(&tags[&339].2), vec![1; 4]); // UINT
            assert_eq!(tags[&34675].2.as_slice(), cmyk_icc.as_ref());

            if comp == TiffCompression::Uncompressed {
                let strip_off = read_u32(&tags[&273].2) as usize;
                let strip_len = read_u32(&tags[&279].2) as usize;
                assert_eq!(&enc[strip_off..strip_off + strip_len], data.as_slice());
            }

            let dec = decode_tiff(&enc, &budget).unwrap();
            assert_eq!((dec.spec.width, dec.spec.height), (w, h));
            assert_eq!(
                dec.spec.color.icc_profile.as_deref(),
                Some(cmyk_icc.as_ref())
            );
        }
    }

    // InkSet::NotCmyk and InkSet omitted, plus generic encode_tiff / encode_tiff_with_budget.
    let enc_not = encode_tiff_cmyk_with_budget(
        &spec8,
        &cmyk8,
        TiffCmykOptions {
            ink_set: Some(TiffInkSet::NotCmyk),
            ..TiffCmykOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(
        read_u16s(&parse_classic_tiff_ifd0(&enc_not)[&332].2),
        vec![2]
    );
    let enc_omit = encode_tiff_cmyk_with_budget(
        &spec8,
        &cmyk8,
        TiffCmykOptions {
            ink_set: None,
            ..TiffCmykOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert!(!parse_classic_tiff_ifd0(&enc_omit).contains_key(&332));
    assert!(encode_tiff(&spec16, &cmyk16).is_ok());
    assert!(
        encode_tiff_with_budget(
            &spec16,
            &cmyk16,
            libimg::codec::TiffEncodeOptions {
                compression: TiffCompression::Deflate,
            },
            &budget,
        )
        .is_ok()
    );

    // SoftProofTransform -> CMYK8/CMYK16 TIFF pairing.
    let srgb = ColorProfile::srgb();
    let proof = ColorProfile::from_icc(&cmyk_icc, &budget).unwrap();
    let tf = SoftProofTransform::new(&srgb, &proof, &srgb, SoftProofOptions::default(), &budget)
        .unwrap();
    assert_eq!(tf.proof_color_space(), ProfileColorSpace::Cmyk);
    assert_eq!(tf.proof_icc_profile().as_deref(), Some(cmyk_icc.as_ref()));
    let src_rgba = [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ];
    let out8 = tf.convert_to_cmyk_u8(&src_rgba, false, &budget).unwrap();
    let out16 = tf.convert_to_cmyk_u16(&src_rgba, false, &budget).unwrap();
    assert_eq!(out8.len(), 16);
    assert_eq!(out16.len(), 32);
    assert!(out8[3] > 200 && out8[7] < 10, "black/white K8: {out8:?}");
    let k16_blk = u16::from_ne_bytes([out16[6], out16[7]]);
    let k16_wht = u16::from_ne_bytes([out16[14], out16[15]]);
    assert!(k16_blk > 50_000 && k16_wht < 2_500);
    let mut sp_out = ImageSpec::new(2, 2, PixelFormat::CMYK16).unwrap();
    sp_out.color.icc_profile = tf.proof_icc_profile();
    let tif =
        encode_tiff_cmyk_with_budget(&sp_out, &out16, TiffCmykOptions::default(), &budget).unwrap();
    assert_eq!(
        decode_tiff(&tif, &budget)
            .unwrap()
            .spec
            .color
            .icc_profile
            .as_deref(),
        Some(cmyk_icc.as_ref())
    );

    // Non-CMYK proof profile rejected; tight budget rejected.
    let tf_rgb =
        SoftProofTransform::new(&srgb, &srgb, &srgb, SoftProofOptions::default(), &budget).unwrap();
    assert!(matches!(
        tf_rgb.convert_to_cmyk_u8(&src_rgba, false, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        tf_rgb.convert_to_cmyk_u16(&src_rgba, false, &budget),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert_eq!(
        tf.convert_to_cmyk_u16(
            &src_rgba,
            false,
            &ResourceBudget {
                max_live_bytes: 8,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );

    // Adversarial CMYK TIFF inputs.
    let rgb_spec = ImageSpec::new(2, 2, PixelFormat::RGB8).unwrap();
    assert!(
        encode_tiff_cmyk_with_budget(&rgb_spec, &[0; 12], TiffCmykOptions::default(), &budget)
            .is_err()
    );
    let f32_fmt =
        PixelFormat::new(ChannelLayout::Cmyk, SampleType::F32, BitDepth::B32, false).unwrap();
    let f32_spec = ImageSpec::new(2, 2, f32_fmt).unwrap();
    assert!(
        encode_tiff_cmyk_with_budget(&f32_spec, &[0; 64], TiffCmykOptions::default(), &budget)
            .is_err()
    );
    let planar_fmt =
        PixelFormat::new(ChannelLayout::Cmyk, SampleType::U8, BitDepth::B8, true).unwrap();
    let planar_spec = ImageSpec::new(2, 2, planar_fmt).unwrap();
    assert!(
        encode_tiff_cmyk_with_budget(&planar_spec, &[0; 16], TiffCmykOptions::default(), &budget)
            .is_err()
    );
    assert!(
        encode_tiff_cmyk_with_budget(
            &spec8,
            &cmyk8,
            TiffCmykOptions {
                ppi: Some(0),
                ..TiffCmykOptions::default()
            },
            &budget
        )
        .is_err()
    );
    let mut zero_spec = spec8.clone();
    zero_spec.width = 0;
    assert!(
        encode_tiff_cmyk_with_budget(&zero_spec, &[], TiffCmykOptions::default(), &budget).is_err()
    );
    assert!(
        encode_tiff_cmyk_with_budget(
            &spec8,
            &cmyk8[..cmyk8.len() - 1],
            TiffCmykOptions::default(),
            &budget
        )
        .is_err()
    );
    assert!(
        encode_tiff_cmyk_with_budget(
            &spec8,
            &cmyk8,
            TiffCmykOptions::default(),
            &ResourceBudget {
                max_live_bytes: 64,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert!(
        encode_tiff_cmyk_with_budget(
            &spec8,
            &cmyk8,
            TiffCmykOptions::default(),
            &ResourceBudget {
                max_metadata_bytes: 16,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
}

#[test]
fn metadata_policy_exif_xmp_and_six_format_roundtrip() {
    let budget = ResourceBudget::default();

    // 1. EXIF scrubbing (LE & BE, with Exif\0\0 preamble and embedded 0x02BC XMP).
    for be in [false, true] {
        let mut raw = b"Exif\0\0".to_vec();
        raw.extend_from_slice(&build_rich_exif(be, true));

        let (kept, _) = scrub_exif_with_report(&raw, MetadataPolicy::KeepAll, &budget).unwrap();
        assert_eq!(kept.as_deref(), Some(&raw[6..]));

        let (clean, rep) =
            scrub_exif_with_report(&raw, MetadataPolicy::web_safe(), &budget).unwrap();
        let clean = clean.unwrap();
        assert_eq!(&clean[0..2], b"II");
        assert_eq!(rep.stripped_gps_tags, 3, "be={be} rep={rep:?}");
        assert!(rep.stripped_serial_tags >= 7, "be={be} rep={rep:?}");
        assert!(rep.stripped_private_tags >= 2, "be={be} rep={rep:?}");
        assert_eq!(rep.stripped_copyright_tags, 0);
        assert!(rep.stripped_thumbnail_ifd);
        assert!(rep.kept_tags >= 6);
        for s in SECRET_SENTINELS {
            assert!(
                !contains_subslice(&clean, s),
                "be={be} leaked {:?}",
                String::from_utf8_lossy(s)
            );
        }
        assert!(contains_subslice(&clean, b"Copyright 2026 Studio Example"));
        assert!(contains_subslice(&clean, b"Ada Photographer"));
        assert!(contains_subslice(&clean, b"Harbor Dusk"));
        assert_eq!(
            libimg::codec::exif::parse_exif_orientation(&clean, 1024),
            Some(Orientation::Rotate90)
        );
        // Embedded 0x02BC XMP parses cleanly as XmpDocument.
        let tags = parse_classic_tiff_ifd0(&clean);
        assert!(!tags.contains_key(&0x8825));
        assert!(XmpDocument::parse(&tags[&0x02BC].2, &budget).is_ok());

        // Selective flags: keep GPS, drop copyright.
        let (sel, srep) = scrub_exif_with_report(
            &raw,
            MetadataPolicy::WebSafe {
                strip_gps: false,
                strip_serial: true,
                strip_private_xmp: true,
                keep_copyright: false,
                keep_icc_cicp: true,
            },
            &budget,
        )
        .unwrap();
        let sel = sel.unwrap();
        assert_eq!(srep.stripped_gps_tags, 0);
        assert_eq!(srep.stripped_copyright_tags, 2);
        assert!(contains_subslice(&sel, b"GPS-SECRET-LOC"));
        assert!(!contains_subslice(&sel, b"Copyright 2026 Studio Example"));
        assert!(!contains_subslice(&sel, b"Ada Photographer"));
        assert!(!contains_subslice(&sel, b"BODY-SN-123456"));

        assert_eq!(
            scrub_exif(&raw, MetadataPolicy::StripAllExceptColor, &budget).unwrap(),
            None
        );
    }

    // 2. XMP scrubbing, XmpDocument::redact, and gain-map-preserving XMP scrub.
    let doc = XmpDocument::parse(RICH_XMP.as_bytes(), &budget).unwrap();
    let redacted = doc
        .redact(MetadataPolicy::web_safe(), &budget)
        .unwrap()
        .unwrap();
    let rxml = redacted.to_xml().unwrap();
    for s in SECRET_SENTINELS {
        assert!(
            !contains_subslice(rxml.as_bytes(), s),
            "XMP leaked {:?}",
            String::from_utf8_lossy(s)
        );
    }
    assert!(rxml.contains("Copyright 2026 Studio Example"));
    assert!(rxml.contains("Ada Photographer"));
    assert!(rxml.contains("Studio Example Credit"));
    assert!(rxml.contains("rdf:about=\"\""));
    assert!(
        doc.redact(MetadataPolicy::StripAllExceptColor, &budget)
            .unwrap()
            .is_none()
    );

    let only_priv = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:m="https://example.invalid/m/" m:k="secret"/></rdf:RDF></x:xmpmeta>"#;
    assert_eq!(
        scrub_xmp(only_priv, MetadataPolicy::web_safe(), &budget).unwrap(),
        None
    );

    let gm_xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:mudroom="https://example.invalid/ns/mudroom-private/1.0/" hdrgm:Version="1.0" hdrgm:GainMapMax="2.0" hdrgm:HDRCapacityMax="2.0" exif:GPSLatitude="37,46.1234N" mudroom:PrivateTag="MUDROOM-SECRET"/></rdf:RDF></x:xmpmeta>"#;
    let gm_clean =
        scrub_xmp_preserving_gain_map(gm_xmp, MetadataPolicy::StripAllExceptColor, &budget)
            .unwrap()
            .unwrap();
    assert!(!contains_subslice(&gm_clean, b"37,46.1234N"));
    assert!(!contains_subslice(&gm_clean, b"MUDROOM-SECRET"));
    assert!(!contains_subslice(&gm_clean, b"xmlns:mudroom"));
    let parsed_gm = parse_hdrgm_xmp(&gm_clean, &budget).unwrap();
    assert!((parsed_gm.alternate_hdr_headroom - 2.0).abs() < 1e-5);

    // 3. All 6 formats: JPEG, PNG, WebP, AVIF, JXL, TIFF.
    let icc = build_rgb_icc_v2();
    let cicp_p3 = Cicp {
        color_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };
    let (w, h) = (16u32, 16u32);
    let rgb = make_smooth_rgb(w, h);
    let mut spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    spec.color = ColorInfo::from_cicp(cicp_p3, AlphaMode::Opaque);
    spec.color.icc_profile = Some(Arc::clone(&icc));
    spec.orientation = Some(Orientation::Rotate90);
    spec.exif = Some(Arc::from(build_rich_exif(false, false)));
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), rgb.clone()).unwrap();

    let formats = [
        (CodecFormat::Jpeg, "jpg", true, false),
        (CodecFormat::Png, "png", true, true),
        (CodecFormat::Webp, "webp", true, false),
        (CodecFormat::Avif, "avif", true, true),
        (CodecFormat::Jxl, "jxl", true, false),
        (CodecFormat::Tiff, "tif", true, false),
    ];

    for (fmt, ext, expect_icc, expect_cicp) in formats {
        // KeepAll
        let keep = encode_format_with_policy_and_xmp(
            &img,
            Some(RICH_XMP.as_bytes()),
            fmt,
            MetadataPolicy::KeepAll,
            &budget,
        )
        .unwrap();
        assert!(decode_bytes(&keep).is_ok(), "KeepAll decode {fmt:?}");
        assert!(
            contains_subslice(&keep, b"MUDROOM-SECRET"),
            "KeepAll XMP {fmt:?}"
        );
        assert!(
            contains_subslice(&keep, b"BODY-SN-123456"),
            "KeepAll EXIF {fmt:?}"
        );

        // WebSafe
        let ws = encode_format_with_policy_and_xmp(
            &img,
            Some(RICH_XMP.as_bytes()),
            fmt,
            MetadataPolicy::web_safe(),
            &budget,
        )
        .unwrap();
        maybe_dump(&format!("websafe.{ext}"), &ws);
        for s in SECRET_SENTINELS {
            assert!(
                !contains_subslice(&ws, s),
                "{fmt:?} WebSafe leaked {:?}",
                String::from_utf8_lossy(s)
            );
        }
        assert!(
            contains_subslice(&ws, b"Copyright 2026 Studio Example"),
            "{fmt:?}"
        );
        assert!(contains_subslice(&ws, b"Ada Photographer"), "{fmt:?}");
        assert!(contains_subslice(&ws, b"Harbor Dusk"), "{fmt:?}");
        match fmt {
            CodecFormat::Jpeg => assert!(contains_subslice(&ws, b"http://ns.adobe.com/xap/1.0/\0")),
            CodecFormat::Png => assert!(contains_subslice(&ws, b"iTXtXML:com.adobe.xmp\0\0\0\0\0")),
            CodecFormat::Webp => {
                assert_eq!(&ws[12..16], b"VP8X");
                assert_ne!(ws[20] & 0x04, 0, "VP8X XMP flag");
                assert!(contains_subslice(&ws, b"XMP "));
            }
            CodecFormat::Avif => {
                assert!(contains_subslice(&ws, b"application/rdf+xml"));
                assert!(contains_subslice(&ws, b"cdsc"));
            }
            CodecFormat::Jxl => assert!(contains_subslice(&ws, b"xml ")),
            CodecFormat::Tiff => {
                let tags = parse_classic_tiff_ifd0(&ws);
                assert!(tags.contains_key(&700), "TIFF missing XMP tag 700");
                assert!(XmpDocument::parse(&tags[&700].2, &budget).is_ok());
            }
            _ => unreachable!(),
        }
        let dec_ws = decode_bytes(&ws).unwrap();
        assert_eq!(
            dec_ws.spec.orientation,
            Some(Orientation::Rotate90),
            "{fmt:?}"
        );
        if expect_icc {
            assert_eq!(
                dec_ws.spec.color.icc_profile.as_deref(),
                Some(icc.as_ref()),
                "{fmt:?} ICC"
            );
        }
        if expect_cicp {
            let c = dec_ws
                .spec
                .color
                .cicp
                .unwrap_or_else(|| panic!("{fmt:?} missing CICP"));
            assert_eq!(c.color_primaries, 12, "{fmt:?} CICP primaries");
            assert_eq!(c.transfer_characteristics, 13, "{fmt:?} CICP transfer");
        }

        // StripAllExceptColor
        let stripped = encode_format_with_policy_and_xmp(
            &img,
            Some(RICH_XMP.as_bytes()),
            fmt,
            MetadataPolicy::StripAllExceptColor,
            &budget,
        )
        .unwrap();
        for s in SECRET_SENTINELS {
            assert!(!contains_subslice(&stripped, s), "{fmt:?} Strip leaked");
        }
        assert!(
            !contains_subslice(&stripped, b"Copyright 2026 Studio Example"),
            "{fmt:?}"
        );
        assert!(!contains_subslice(&stripped, b"Harbor Dusk"), "{fmt:?}");
        let dec_st = decode_bytes(&stripped).unwrap();
        assert!(dec_st.spec.exif.is_none(), "{fmt:?} Strip left EXIF");
        assert!(
            dec_st.spec.orientation.is_none()
                || dec_st.spec.orientation == Some(Orientation::Normal),
            "{fmt:?} Strip left orientation {:?}",
            dec_st.spec.orientation
        );
        if expect_icc {
            assert_eq!(
                dec_st.spec.color.icc_profile.as_deref(),
                Some(icc.as_ref()),
                "{fmt:?} Strip ICC"
            );
        }

        // WebSafe with keep_icc_cicp = false, keep_copyright = false
        let no_color = encode_format_with_policy_and_xmp(
            &img,
            Some(RICH_XMP.as_bytes()),
            fmt,
            MetadataPolicy::WebSafe {
                strip_gps: true,
                strip_serial: true,
                strip_private_xmp: true,
                keep_copyright: false,
                keep_icc_cicp: false,
            },
            &budget,
        )
        .unwrap();
        assert!(
            !contains_subslice(&no_color, b"Copyright 2026 Studio Example"),
            "{fmt:?}"
        );
        let dec_nc = decode_bytes(&no_color).unwrap();
        assert!(dec_nc.spec.color.icc_profile.is_none(), "{fmt:?} left ICC");
    }

    // Simple WebP VP8L (no ICC/EXIF, RGBA with alpha) -> VP8X + XMP upgrade,
    // and bare JXL codestream (no EXIF) -> container + xml box.
    let rgba_spec = ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap();
    let rgba_data = [100u8, 150, 200, 128].repeat(64);
    let rgba_img = DecodedImage::new(rgba_spec, DecodeCapabilities::default(), rgba_data).unwrap();
    let webp_up = encode_format_with_policy_and_xmp(
        &rgba_img,
        Some(RICH_XMP.as_bytes()),
        CodecFormat::Webp,
        MetadataPolicy::web_safe(),
        &budget,
    )
    .unwrap();
    assert_eq!(&webp_up[12..16], b"VP8X");
    assert_eq!(webp_up[20] & 0x14, 0x14, "expected ALPHA | XMP flags");
    assert_eq!(
        decode_bytes(&webp_up).unwrap().spec.format,
        PixelFormat::RGBA8
    );

    let jxl_up = encode_format_with_policy_and_xmp(
        &rgba_img,
        Some(RICH_XMP.as_bytes()),
        CodecFormat::Jxl,
        MetadataPolicy::web_safe(),
        &budget,
    )
    .unwrap();
    assert_eq!(&jxl_up[4..8], b"JXL ");
    assert!(contains_subslice(&jxl_up, b"xml "));
    assert_eq!(decode_bytes(&jxl_up).unwrap().data, rgba_img.data);

    // JXL CICP-only (no ICC, since ISO/IEC 18181-1 want_icc and enum CICP are exclusive).
    let mut jxl_cicp_img = img.clone();
    jxl_cicp_img.spec.color.icc_profile = None;
    for pol in [
        MetadataPolicy::web_safe(),
        MetadataPolicy::StripAllExceptColor,
    ] {
        let enc = encode_format_with_policy(&jxl_cicp_img, CodecFormat::Jxl, pol, &budget).unwrap();
        let dec = decode_bytes(&enc).unwrap();
        let c = dec
            .spec
            .color
            .cicp
            .expect("JXL CICP-only should preserve CICP");
        assert_eq!((c.color_primaries, c.transfer_characteristics), (12, 13));
    }

    // Unsupported format rejects surviving XMP, succeeds when stripped.
    assert!(matches!(
        encode_format_with_policy_and_xmp(
            &img,
            Some(RICH_XMP.as_bytes()),
            CodecFormat::Pnm,
            MetadataPolicy::web_safe(),
            &budget,
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(
        encode_format_with_policy_and_xmp(
            &img,
            Some(RICH_XMP.as_bytes()),
            CodecFormat::Pnm,
            MetadataPolicy::StripAllExceptColor,
            &budget,
        )
        .is_ok()
    );

    // ImgContext::save_with_policy + fail-before-create on malformed EXIF.
    let tmp = tempfile::tempdir().unwrap();
    let ctx = ImgContext::default_context().unwrap();
    let ok_path = tmp.path().join("out.jpg");
    ctx.save_with_policy(&img, &ok_path, MetadataPolicy::web_safe())
        .unwrap();
    let saved = std::fs::read(&ok_path).unwrap();
    assert!(!contains_subslice(&saved, b"BODY-SN-123456"));
    assert!(contains_subslice(&saved, b"Copyright 2026 Studio Example"));

    let mut bad_img = img.clone();
    bad_img.spec.exif = Some(Arc::from(b"II*\0\xff\xff\xff\xff".as_slice()));
    let bad_path = tmp.path().join("must_not_exist.jpg");
    assert!(
        ctx.save_as_with_policy(
            &bad_img,
            &bad_path,
            CodecFormat::Jpeg,
            MetadataPolicy::web_safe()
        )
        .is_err()
    );
    assert!(!bad_path.exists());

    // apply_metadata_policy clears cicp when keep_icc_cicp = false.
    let nc_spec = apply_metadata_policy(
        &img.spec,
        MetadataPolicy::WebSafe {
            strip_gps: true,
            strip_serial: true,
            strip_private_xmp: true,
            keep_copyright: true,
            keep_icc_cicp: false,
        },
        &budget,
    )
    .unwrap();
    assert!(nc_spec.color.cicp.is_none() && nc_spec.color.icc_profile.is_none());

    // Adversarial EXIF & XMP: cyclic ExifIFD -> IFD0, max_ifd_entries, DTD, oversized JPEG XMP.
    let mut cyclic = Vec::new();
    cyclic.extend_from_slice(b"II");
    push_u16(&mut cyclic, 42, false);
    push_u32(&mut cyclic, 8, false);
    write_ifd(
        &mut cyclic,
        &mut [(0x8769, 4, 1, u32_bytes(8, false))],
        0,
        false,
    );
    assert!(scrub_exif(&cyclic, MetadataPolicy::web_safe(), &budget).is_err());
    assert!(
        scrub_exif(
            &build_rich_exif(false, false),
            MetadataPolicy::web_safe(),
            &ResourceBudget {
                max_ifd_entries: 2,
                ..ResourceBudget::default()
            }
        )
        .is_err()
    );
    assert!(
        scrub_xmp(
            b"<!DOCTYPE x [<!ENTITY a 'b'>]><rdf:RDF/>",
            MetadataPolicy::web_safe(),
            &budget
        )
        .is_err()
    );
    assert!(scrub_xmp(b"\xff\xfe", MetadataPolicy::web_safe(), &budget).is_err());
    let huge_xmp = format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title>{}</dc:title></rdf:Description></rdf:RDF></x:xmpmeta>",
        "a".repeat(66_000)
    );
    assert!(
        encode_format_with_policy_and_xmp(
            &img,
            Some(huge_xmp.as_bytes()),
            CodecFormat::Jpeg,
            MetadataPolicy::KeepAll,
            &budget,
        )
        .is_err()
    );

    // Gain-map scrubbing (secondary JPEG APP1 Exif + COM + XMP with hdrgm + GPS).
    let mut sdr_spec = ImageSpec::new(16, 16, PixelFormat::RGB8).unwrap();
    sdr_spec.color.primaries = Primaries::Srgb;
    sdr_spec.color.transfer = TransferFn::Srgb;
    let sdr = DecodedImage::new(
        sdr_spec,
        DecodeCapabilities::default(),
        vec![128u8; 16 * 16 * 3],
    )
    .unwrap();
    let mut hdr_spec = ImageSpec::new(16, 16, PixelFormat::RGBA_F32).unwrap();
    hdr_spec.color.transfer = TransferFn::Linear;
    let mut hdr_bytes = Vec::new();
    for _ in 0..16 * 16 {
        for v in [1.2f32, 1.2, 1.2, 1.0] {
            hdr_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let hdr = DecodedImage::new(hdr_spec, DecodeCapabilities::default(), hdr_bytes).unwrap();
    let computed =
        compute_gain_map(&sdr, &hdr, &GainMapComputeOptions::default(), &budget).unwrap();
    let mut gm = encode_gain_map_jpeg(
        &computed.image,
        &computed.params,
        JpegEncodeOptions::default(),
        UltraHdrMetadataMode::Iso21496AndXmp,
        &budget,
    )
    .unwrap();
    // Inject a COM segment and tainted XMP into the secondary JPEG.
    let com = b"COM-SECRET-GAINMAP";
    let mut tainted = Vec::new();
    tainted.extend_from_slice(&gm.image_data[..2]);
    tainted.extend_from_slice(&[0xFF, 0xFE]);
    tainted.extend_from_slice(&((2 + com.len()) as u16).to_be_bytes());
    tainted.extend_from_slice(com);
    let exif_seg = build_rich_exif(false, false);
    tainted.extend_from_slice(&[0xFF, 0xE1]);
    tainted.extend_from_slice(&((2 + 6 + exif_seg.len()) as u16).to_be_bytes());
    tainted.extend_from_slice(b"Exif\0\0");
    tainted.extend_from_slice(&exif_seg);
    tainted.extend_from_slice(&gm.image_data[2..]);
    gm.image_data = Arc::from(tainted);
    gm.xmp = Some(Arc::from(gm_xmp.as_slice()));

    let clean_gm = scrub_gain_map(&gm, MetadataPolicy::web_safe(), &budget).unwrap();
    assert!(!contains_subslice(&clean_gm.image_data, com));
    assert!(!contains_subslice(&clean_gm.image_data, b"BODY-SN-123456"));
    assert!(!contains_subslice(&clean_gm.image_data, b"GPS-SECRET-LOC"));
    assert!(!contains_subslice(
        clean_gm.xmp.as_deref().unwrap(),
        b"37,46.1234N"
    ));
    assert!(contains_subslice(
        clean_gm.xmp.as_deref().unwrap(),
        b"hdrgm:GainMapMax"
    ));

    let mut uhdr_img = sdr.clone();
    uhdr_img.spec.has_gain_map = true;
    uhdr_img.gain_map = Some(gm);
    let uhdr_ws = encode_format_with_policy(
        &uhdr_img,
        CodecFormat::Jpeg,
        MetadataPolicy::web_safe(),
        &budget,
    )
    .unwrap();
    assert!(!contains_subslice(&uhdr_ws, com));
    assert!(!contains_subslice(&uhdr_ws, b"BODY-SN-123456"));
    let uhdr_dec = decode_bytes(&uhdr_ws).unwrap();
    assert!(reconstruct_hdr(&uhdr_dec, 2.0, &budget).is_ok());
    // Conflicting dual primary_xmp rejected cleanly.
    assert!(matches!(
        encode_format_with_policy_and_xmp(
            &uhdr_img,
            Some(RICH_XMP.as_bytes()),
            CodecFormat::Jpeg,
            MetadataPolicy::web_safe(),
            &budget,
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

#[test]
fn m21_w4_deferred_nit_regressions() {
    let budget = ResourceBudget::default();

    // Nit 1: compute_gain_map stores floored kb/ka (1e-6) when caller passes < 1e-6.
    let sdr_spec = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    let sdr = DecodedImage::new(
        sdr_spec,
        DecodeCapabilities::default(),
        vec![0u8; 8 * 8 * 3],
    )
    .unwrap();
    let mut hdr_spec = ImageSpec::new(8, 8, PixelFormat::RGBA_F32).unwrap();
    hdr_spec.color.transfer = TransferFn::Linear;
    let mut hdr_bytes = Vec::new();
    for _ in 0..8 * 8 {
        for v in [0.0f32, 0.0, 0.0, 1.0] {
            hdr_bytes.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let hdr = DecodedImage::new(hdr_spec, DecodeCapabilities::default(), hdr_bytes).unwrap();
    let gm_opts = GainMapComputeOptions {
        base_offset: 0.0,
        alternate_offset: 1e-9,
        ..GainMapComputeOptions::default()
    };
    let computed = compute_gain_map(&sdr, &hdr, &gm_opts, &budget).unwrap();
    for ch in &computed.params.channels {
        assert_eq!(ch.base_offset, 1e-6);
        assert_eq!(ch.alternate_offset, 1e-6);
    }

    // Nit 2: parse_hdrgm_xmp charges ns_map/undo/pending_attrs scratch to max_live_bytes.
    let mut many_ns = String::from(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\" hdrgm:Version=\"1.0\" hdrgm:GainMapMax=\"1.0\" hdrgm:HDRCapacityMax=\"1.0\"",
    );
    for i in 0..200 {
        many_ns.push_str(&format!(" xmlns:n{i}=\"urn:x:{i}\""));
    }
    many_ns.push_str("/></rdf:RDF></x:xmpmeta>");
    assert!(parse_hdrgm_xmp(many_ns.as_bytes(), &budget).is_ok());
    assert_eq!(
        parse_hdrgm_xmp(
            many_ns.as_bytes(),
            &ResourceBudget {
                max_live_bytes: 512,
                max_metadata_bytes: 1024 * 1024,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );

    // Nit 3: cull.rs low-contrast isotropic frame with trace in (1e-12, 2e-12)
    // (so l1 ≈ l2 < 1e-12) reports axis_ratio ≈ 1.0 instead of MAX_AXIS_RATIO (1000).
    let side = 16u32;
    let interior = ((side - 2) * (side - 2)) as f64;
    let mut hit_window = false;
    let mut amp = 1e-8f32;
    while amp < 1e-5 {
        let mut frame = Vec::with_capacity((side * side) as usize);
        for y in 0..side {
            for x in 0..side {
                let fx = (x as f32 * 0.7).sin();
                let fy = (y as f32 * 0.7).sin();
                let v = amp * (2.0 + fx + fy);
                frame.push([v, v, v, 1.0]);
            }
        }
        let tel =
            compute_cull_telemetry(side, side, &frame, &CullOptions::default(), &budget).unwrap();
        let trace = f64::from(tel.motion_blur.gradient_energy) * interior;
        if trace > 1.05e-12 && trace < 1.95e-12 {
            hit_window = true;
            assert!(
                tel.motion_blur.axis_ratio < 1.2,
                "trace={trace:e} axis_ratio={} (expected ~1.0)",
                tel.motion_blur.axis_ratio
            );
        }
        amp *= 1.1;
    }
    assert!(
        hit_window,
        "sweep did not hit trace in (1.05e-12, 1.95e-12)"
    );

    // Nit 4: TransferFn::Custom rejected; XmpOnly rejects use_base_color_space = false.
    let mut custom_sdr = sdr.clone();
    custom_sdr.spec.color.transfer = TransferFn::Custom(99);
    assert!(matches!(
        compute_gain_map(
            &custom_sdr,
            &hdr,
            &GainMapComputeOptions::default(),
            &budget
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let mut alt_params = computed.params;
    alt_params.use_base_color_space = false;
    assert!(matches!(
        encode_gain_map_jpeg(
            &computed.image,
            &alt_params,
            JpegEncodeOptions::default(),
            UltraHdrMetadataMode::XmpOnly,
            &budget,
        ),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(
        encode_gain_map_jpeg(
            &computed.image,
            &alt_params,
            JpegEncodeOptions::default(),
            UltraHdrMetadataMode::Iso21496Only,
            &budget,
        )
        .is_ok()
    );
}

#[test]
fn metadata_policy_nested_xmp_and_secondary_jpeg_hardening() {
    use libimg::codec::{GainMap, GainMapImageFormat, GainMapKind};

    let budget = ResourceBudget::default();

    // P1-1a: nested GPS/serial/private attributes, child elements, rdf:about, and
    // unused xmlns:* inside a preserved Container:Directory gain-map subtree.
    let nested_gm = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:Container=\"http://ns.google.com/photos/1.0/container/\"",
        " xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\"",
        " xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"",
        " xmlns:aux=\"http://ns.adobe.com/exif/1.0/aux/\"",
        " xmlns:priv=\"https://example.invalid/priv/\">",
        "<Container:Directory><rdf:Seq><rdf:li rdf:parseType=\"Resource\" rdf:about=\"file:///nested/secret\">",
        "<Container:Item xmlns:inner=\"https://example.invalid/inner/\"",
        " Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"123\"",
        " exif:GPSLatitude=\"37,46N\" aux:SerialNumber=\"SN123\" priv:Secret=\"x\" inner:K=\"y\">",
        "<priv:Child>HIDDEN</priv:Child>",
        "<rdf:Seq><rdf:li><rdf:Seq><rdf:li><rdf:Description exif:GPSLatitude=\"99,99N\"/></rdf:li></rdf:Seq></rdf:li></rdf:Seq>",
        "</Container:Item>",
        "</rdf:li></rdf:Seq></Container:Directory>",
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    );
    for pol in [
        MetadataPolicy::web_safe(),
        MetadataPolicy::StripAllExceptColor,
    ] {
        let out = scrub_xmp_preserving_gain_map(nested_gm.as_bytes(), pol, &budget)
            .unwrap()
            .unwrap();
        let s = std::str::from_utf8(&out).unwrap();
        for forbidden in [
            "37,46N",
            "99,99N",
            "SN123",
            "priv:Secret",
            "inner:K",
            "HIDDEN",
            "file:///nested/secret",
            "xmlns:exif",
            "xmlns:aux",
            "xmlns:priv",
            "xmlns:inner",
        ] {
            assert!(!s.contains(forbidden), "{pol:?} leaked {forbidden} in {s}");
        }
        assert!(s.contains("Item:Semantic=\"GainMap\""));
        assert!(s.contains("Item:Length=\"123\""));
        assert!(s.contains("xmlns:Container="));
        assert!(s.contains("xmlns:Item="));
        assert!(XmpDocument::parse(&out, &budget).is_ok());
    }

    // P1-1b: nested private attr + stripped nested exif:GPSLatitude inside dc:description,
    // plus keeping owning-namespace subfields (plus:CopyrightOwnerName, exif:Flash/Fired).
    let nested_desc = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\"",
        " xmlns:dc=\"http://purl.org/dc/elements/1.1/\"",
        " xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"",
        " xmlns:priv=\"https://example.invalid/priv/\"",
        " xmlns:plus=\"http://ns.useplus.org/ldf/xmp/1.0/\">",
        "<dc:description><rdf:Alt>",
        "<rdf:li xml:lang=\"x-default\" priv:Secret=\"x\" exif:GPSLatitude=\"37,46N\">hi</rdf:li>",
        "</rdf:Alt></dc:description>",
        "<plus:CopyrightOwner><rdf:Seq><rdf:li rdf:parseType=\"Resource\">",
        "<plus:CopyrightOwnerName>Studio Example</plus:CopyrightOwnerName>",
        "<priv:Note>DROPME</priv:Note>",
        "</rdf:li></rdf:Seq></plus:CopyrightOwner>",
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    );
    let out = scrub_xmp(nested_desc.as_bytes(), MetadataPolicy::web_safe(), &budget)
        .unwrap()
        .unwrap();
    let s = std::str::from_utf8(&out).unwrap();
    for forbidden in [
        "priv:Secret",
        "DROPME",
        "37,46N",
        "xmlns:priv",
        "xmlns:exif",
    ] {
        assert!(!s.contains(forbidden), "leaked {forbidden} in {s}");
    }
    assert!(s.contains(">hi</rdf:li>"));
    assert!(s.contains("plus:CopyrightOwnerName>Studio Example"));
    assert!(s.contains("xmlns:plus="));
    assert!(XmpDocument::parse(&out, &budget).is_ok());

    // P3-1: sibling of rdf:RDF scrubbed when strip_private = false; Iptc4xmpExt kept when strip_gps = false.
    let sib_xmp = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" xmlns:exif=\"http://ns.adobe.com/exif/1.0/\">",
        "<x:extra exif:GPSLatitude=\"11,22N\"/>",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description xmlns:dc=\"http://purl.org/dc/elements/1.1/\"",
        " xmlns:Iptc4xmpExt=\"http://iptc.org/std/Iptc4xmpExt/2008-02-29/\" dc:format=\"image/jpeg\">",
        "<Iptc4xmpExt:LocationCreated><rdf:Bag><rdf:li Iptc4xmpExt:City=\"Kyoto\"/></rdf:Bag></Iptc4xmpExt:LocationCreated>",
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    );
    let sib_out = scrub_xmp(
        sib_xmp.as_bytes(),
        MetadataPolicy::WebSafe {
            strip_gps: true,
            strip_serial: true,
            strip_private_xmp: false,
            keep_copyright: true,
            keep_icc_cicp: true,
        },
        &budget,
    )
    .unwrap()
    .unwrap();
    assert!(!contains_subslice(&sib_out, b"11,22N"));
    assert!(!contains_subslice(&sib_out, b"Kyoto"));
    let loc_kept = scrub_xmp(
        sib_xmp.as_bytes(),
        MetadataPolicy::WebSafe {
            strip_gps: false,
            strip_serial: true,
            strip_private_xmp: true,
            keep_copyright: true,
            keep_icc_cicp: true,
        },
        &budget,
    )
    .unwrap()
    .unwrap();
    assert!(contains_subslice(&loc_kept, b"Kyoto"));
    assert!(!contains_subslice(&loc_kept, b"x:extra"));

    // P1-2: 100,000 empty COM segments in secondary gain-map JPEG must fail with
    // BudgetKind::LiveBytes under max_live_bytes = 64 KiB (and BytesRead under tight max_bytes_read).
    let mut bomb = Vec::with_capacity(4 + 100_000 * 4);
    bomb.extend_from_slice(&[0xFF, 0xD8]);
    for _ in 0..100_000 {
        bomb.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x02]);
    }
    bomb.extend_from_slice(&[0xFF, 0xD9]);
    let bomb_gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(bomb),
        width: None,
        height: None,
        iso_21496: None,
        xmp: None,
        primary_xmp: None,
        av1c: None,
    };
    assert_eq!(
        scrub_gain_map(
            &bomb_gm,
            MetadataPolicy::web_safe(),
            &ResourceBudget {
                max_live_bytes: 64 * 1024,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::LiveBytes)
    );
    assert_eq!(
        scrub_gain_map(
            &bomb_gm,
            MetadataPolicy::web_safe(),
            &ResourceBudget {
                max_bytes_read: 1024,
                ..ResourceBudget::default()
            }
        )
        .unwrap_err()
        .kind(),
        Some(BudgetKind::BytesRead)
    );
    // Even with default budget, > 65,536 marker segments is rejected.
    assert!(scrub_gain_map(&bomb_gm, MetadataPolicy::web_safe(), &budget).is_err());

    // P2-1 & P2-2: opaque APP11/APP15/unknown APP1/unknown APP2, inter-scan COM,
    // and trailing post-EOI bytes dropped; APP0/APP14/ISO 21496-1 APP2 preserved;
    // primary_xmp GainMap Item:Length updated to match new image_data length.
    let push_seg = |v: &mut Vec<u8>, m: u8, p: &[u8]| {
        v.extend_from_slice(&[0xFF, m]);
        v.extend_from_slice(&((2 + p.len()) as u16).to_be_bytes());
        v.extend_from_slice(p);
    };
    let mut sec = vec![0xFF, 0xD8];
    push_seg(&mut sec, 0xE0, b"JFIF\0KEEP");
    push_seg(&mut sec, 0xE1, b"UNKNOWN-APP1-SECRET");
    push_seg(&mut sec, 0xE2, b"urn:iso:std:iso:ts:21496:-1\0\x00\x00");
    push_seg(&mut sec, 0xE2, b"OPAQUE-APP2-SECRET");
    push_seg(&mut sec, 0xEB, b"APP11-JUMBF-SECRET");
    push_seg(&mut sec, 0xEE, b"Adobe\0KEEP");
    push_seg(&mut sec, 0xEF, b"APP15-SECRET");
    push_seg(&mut sec, 0xDA, b"\x01\x00"); // SOS header
    sec.extend_from_slice(&[0x12, 0xFF, 0x00, 0xFF, 0xD0, 0x34]); // stuffed + RST0
    push_seg(&mut sec, 0xFE, b"INTERSCAN-COM-SECRET");
    sec.extend_from_slice(&[0xFF, 0xD9]);
    sec.extend_from_slice(b"POST-EOI-SECRET");

    let pxmp = format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
<rdf:Description rdf:about=\"\" xmlns:Container=\"http://ns.google.com/photos/1.0/container/\" xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\">\
<Container:Directory><rdf:Seq>\
<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"Primary\" Item:Mime=\"image/jpeg\"/></rdf:li>\
<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"{}\"/></rdf:li>\
</rdf:Seq></Container:Directory></rdf:Description></rdf:RDF></x:xmpmeta>",
        sec.len()
    );
    let sec_gm = GainMap {
        image_data: Arc::from(sec),
        primary_xmp: Some(Arc::from(pxmp.into_bytes())),
        ..bomb_gm
    };
    let cleaned = scrub_gain_map(&sec_gm, MetadataPolicy::StripAllExceptColor, &budget).unwrap();
    for bad in [
        b"UNKNOWN-APP1-SECRET".as_slice(),
        b"OPAQUE-APP2-SECRET",
        b"APP11-JUMBF-SECRET",
        b"APP15-SECRET",
        b"INTERSCAN-COM-SECRET",
        b"POST-EOI-SECRET",
    ] {
        assert!(!contains_subslice(&cleaned.image_data, bad));
    }
    assert!(contains_subslice(&cleaned.image_data, b"JFIF\0KEEP"));
    assert!(contains_subslice(&cleaned.image_data, b"Adobe\0KEEP"));
    assert!(contains_subslice(
        &cleaned.image_data,
        b"urn:iso:std:iso:ts:21496:-1\0"
    ));
    assert!(cleaned.image_data.ends_with(&[0xFF, 0xD9]));
    let expected_len_attr = format!("Item:Length=\"{}\"", cleaned.image_data.len());
    assert!(contains_subslice(
        cleaned.primary_xmp.as_deref().unwrap(),
        expected_len_attr.as_bytes()
    ));

    // P2-3: EXIF 3.0 Photographer (0xA437) / ImageEditor (0xA438) dropped when
    // keep_copyright = false; GPSInfoIFD tags > 0x001F (incl. misplaced 0x02BC) dropped.
    let ascii = |tag: u16, s: &[u8]| (tag, 2u16, s.len() as u32, s.to_vec());
    let mut exif_ifd = vec![
        ascii(0xA437, b"PHOTOGRAPHER-30\0"),
        ascii(0xA438, b"EDITOR-30\0"),
    ];
    let mut gps_ifd = vec![
        ascii(0x0001, b"N\0"),
        ascii(0x02BC, b"MISPLACED-GPS-XMP\0"),
        ascii(0x0050, b"BOGUS-GPS-TAG\0"),
    ];
    let mut ifd0 = vec![(0x8769, 4, 1, vec![0; 4]), (0x8825, 4, 1, vec![0; 4])];
    let e_off = 8 + ifd_len(&ifd0);
    let g_off = e_off + ifd_len(&exif_ifd);
    ifd0[0].3 = u32_bytes(e_off as u32, false);
    ifd0[1].3 = u32_bytes(g_off as u32, false);
    let mut ex = b"II".to_vec();
    push_u16(&mut ex, 42, false);
    push_u32(&mut ex, 8, false);
    write_ifd(&mut ex, &mut ifd0, 0, false);
    write_ifd(&mut ex, &mut exif_ifd, 0, false);
    write_ifd(&mut ex, &mut gps_ifd, 0, false);

    let (scrubbed, rep) = scrub_exif_with_report(
        &ex,
        MetadataPolicy::WebSafe {
            strip_gps: false,
            strip_serial: true,
            strip_private_xmp: true,
            keep_copyright: false,
            keep_icc_cicp: true,
        },
        &budget,
    )
    .unwrap();
    let scrubbed = scrubbed.unwrap();
    assert_eq!(rep.stripped_copyright_tags, 2);
    assert_eq!(rep.stripped_private_tags, 2);
    assert_eq!(rep.kept_tags, 1);
    assert!(!contains_subslice(&scrubbed, b"PHOTOGRAPHER-30"));
    assert!(!contains_subslice(&scrubbed, b"EDITOR-30"));
    assert!(!contains_subslice(&scrubbed, b"MISPLACED-GPS-XMP"));
    assert!(!contains_subslice(&scrubbed, b"BOGUS-GPS-TAG"));
}
