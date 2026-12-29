//! M21 Wave 3 integration tests:
//! - CPU↔GPU parity, 2D-tiled zero-seam checks, `NaN`/`Inf` sanitization, and
//!   `ResourceBudget` guards for `XTransDirectional`, `XTransMarkesteijn`, full
//!   Adobe `DCP` (dual-illuminant `ForwardMatrix1/2`, `CameraCalibration1/2`,
//!   `HueSatMap1/2` Linear & sRGB, `LookTable`, `ProfileToneCurve`), and
//!   sub-pixel Burst HDR align+merge (CPU + GPU).
//! - Mudroom Part-1 pure-image primitives: zero-pixel `extract_raw_preview`
//!   across `DNG` + all 14 `CameraRawFormat` families (plus adversarial bounds
//!   and optional `LIBIMG_RAW37_DIR` real-corpus `< 1 ms` sweep), `HeaderRing`
//!   and `MultiSink` inline preview range-tap, and `XmpDocument` ↔ `crs:` ↔
//!   `DevelopParams` round-trip.

#![cfg(all(feature = "raw", not(target_arch = "wasm32")))]

use std::sync::atomic::{AtomicU64, Ordering};

use libimg::raw::{
    BurstFrame, BurstFrameF32, BurstMergeOptions, CfaChannel, DemosaicAlgorithm, DevelopParams,
    RawMosaicBuffer, XTransPattern, bayer_channel_at, merge_raw_burst, merge_raw_burst_f32,
};
use libimg::{
    BitDepth, BudgetKind, ByteSink, ByteSource, CfaPattern, HeaderRing, ImgError, ImgResult,
    MultiSink, Orientation, RawPreviewContainer, RawPreviewKind, RawPreviewSelection,
    ResourceBudget, SliceSource, TeeFanout, TeeOptions, VecSink, XmpDocument,
    apply_crs_to_develop_params, develop_params_to_crs, extract_raw_preview,
    extract_raw_preview_entry, extract_raw_preview_with, list_raw_previews,
};

fn cfa_idx(pattern: CfaPattern, xt: Option<&XTransPattern>, x: u32, y: u32) -> usize {
    let ch = if pattern == CfaPattern::XTrans6x6 {
        xt.unwrap_or(&XTransPattern::STANDARD).channel_at(x, y)
    } else {
        bayer_channel_at(pattern, x, y).unwrap()
    };
    match ch {
        CfaChannel::Red => 0,
        CfaChannel::GreenOnRedRow | CfaChannel::GreenOnBlueRow => 1,
        CfaChannel::Blue => 2,
    }
}

fn smooth_hdr_scene(fx: f32, fy: f32, w: f32, h: f32) -> [f32; 3] {
    let base = 0.28
        + 0.19 * (fx * 0.13).sin() * (fy * 0.11).cos()
        + 0.09 * ((fx * 0.07) - (fy * 0.05)).cos()
        + 0.06 * ((fx + fy) * 0.09).sin();
    let dx = fx - w * 0.5;
    let dy = fy - h * 0.5;
    let hl = if dx * dx + dy * dy < 100.0 { 1.4 } else { 0.0 };
    [
        (base + 0.05 + hl).max(0.01),
        (base + hl * 0.95).max(0.01),
        (base - 0.04 + hl * 0.85).max(0.01),
    ]
}

fn make_shifted_f32_frame(
    w: u32,
    h: u32,
    pattern: CfaPattern,
    xt: Option<&XTransPattern>,
    shift: (f32, f32),
    ev: f32,
) -> Vec<f32> {
    let gain = ev.exp2();
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let rgb = smooth_hdr_scene(x as f32 - shift.0, y as f32 - shift.1, w as f32, h as f32);
            let c = cfa_idx(pattern, xt, x, y);
            out.push((rgb[c] * gain).clamp(0.0, 1.0));
        }
    }
    out
}

#[test]
fn cpu_subpixel_burst_align_recovers_fractional_shifts_and_keeps_identity() {
    let budget = ResourceBudget::default();
    let (w, h) = (96u32, 72u32);

    for (pattern, xt, shifts) in [
        (
            CfaPattern::Rggb,
            None,
            [(0.0, 0.0, 0.0), (1.25, -0.75, -2.0), (-0.5, 1.5, 1.0)],
        ),
        (
            CfaPattern::XTrans6x6,
            Some(XTransPattern::STANDARD),
            [(0.0, 0.0, 0.0), (2.5, -1.5, -2.0), (-1.25, 2.0, 0.0)],
        ),
    ] {
        let bufs: Vec<Vec<f32>> = shifts
            .iter()
            .map(|&(dx, dy, ev)| make_shifted_f32_frame(w, h, pattern, xt.as_ref(), (dx, dy), ev))
            .collect();
        let frames: Vec<BurstFrameF32<'_>> = bufs
            .iter()
            .zip(shifts.iter())
            .map(|(s, &(_, _, ev))| BurstFrameF32 {
                samples: s,
                exposure_ev: ev,
                clip_level: 1.0,
            })
            .collect();

        // Single-frame identity is bit-exact even with subpixel_align = true.
        let single_int = merge_raw_burst_f32(
            (w, h),
            pattern,
            xt.as_ref(),
            &frames[..1],
            &BurstMergeOptions::default(),
            &budget,
        )
        .unwrap();
        let single_sub = merge_raw_burst_f32(
            (w, h),
            pattern,
            xt.as_ref(),
            &frames[..1],
            &BurstMergeOptions {
                max_align_shift: 6,
                subpixel_align: true,
                ..BurstMergeOptions::default()
            },
            &budget,
        )
        .unwrap();
        assert_eq!(single_int.samples, single_sub.samples);
        assert_eq!(single_sub.stats.frame_shifts_f32, vec![(0.0, 0.0)]);

        // Integer-only vs sub-pixel alignment on fractional shifts.
        let int_opts = BurstMergeOptions {
            max_align_shift: 6,
            subpixel_align: false,
            ghost_rejection: 0.0,
            ..BurstMergeOptions::default()
        };
        let sub_opts = BurstMergeOptions {
            subpixel_align: true,
            ..int_opts
        };
        let int_out =
            merge_raw_burst_f32((w, h), pattern, xt.as_ref(), &frames, &int_opts, &budget).unwrap();
        let sub_out =
            merge_raw_burst_f32((w, h), pattern, xt.as_ref(), &frames, &sub_opts, &budget).unwrap();

        for (i, &(dx, dy, _)) in shifts.iter().enumerate() {
            let (gx, gy) = sub_out.stats.frame_shifts_f32[i];
            assert!(
                (gx - dx).abs() <= 0.5 && (gy - dy).abs() <= 0.5,
                "{pattern:?} frame {i}: expected ({dx}, {dy}), got ({gx}, {gy})"
            );
        }

        let rmse = |samples: &[f32]| -> f64 {
            let (mut sq, mut n) = (0.0f64, 0u64);
            for y in 12..h - 12 {
                for x in 12..w - 12 {
                    let gt = smooth_hdr_scene(x as f32, y as f32, w as f32, h as f32)
                        [cfa_idx(pattern, xt.as_ref(), x, y)];
                    let d = f64::from(samples[(y * w + x) as usize] - gt);
                    sq += d * d;
                    n += 1;
                }
            }
            (sq / n as f64).sqrt()
        };
        let r_int = rmse(&int_out.samples);
        let r_sub = rmse(&sub_out.samples);
        assert!(
            r_sub < r_int,
            "{pattern:?}: expected sub-pixel RMSE ({r_sub:.5}) < integer RMSE ({r_int:.5})"
        );
        assert!(sub_out.stats.recovered_highlight_pixels > 0);
    }

    // Also verify u16 BurstFrame integer-mode matches exact phase-aligned shift.
    let bd = BitDepth::new(14).unwrap();
    let f0: Vec<u16> = make_shifted_f32_frame(w, h, CfaPattern::Rggb, None, (0.0, 0.0), 0.0)
        .into_iter()
        .map(|v| (v * 16383.0).round() as u16)
        .collect();
    let f1: Vec<u16> = make_shifted_f32_frame(w, h, CfaPattern::Rggb, None, (2.0, -2.0), -2.0)
        .into_iter()
        .map(|v| (v * 16383.0).round() as u16)
        .collect();
    let m0 = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, bd, f0).unwrap();
    let m1 = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, bd, f1).unwrap();
    let out = merge_raw_burst(
        &[BurstFrame::new(&m0, 0.0), BurstFrame::new(&m1, -2.0)],
        &BurstMergeOptions {
            max_align_shift: 4,
            subpixel_align: false,
            ..BurstMergeOptions::default()
        },
        &budget,
    )
    .unwrap();
    assert_eq!(out.stats.frame_shifts, vec![(0, 0), (2, -2)]);
    assert_eq!(out.stats.frame_shifts_f32, vec![(0.0, 0.0), (2.0, -2.0)]);
}

// ============================================================================
// Synthetic RAW preview builders (DNG + all 14 CameraRawFormat families)
// ============================================================================

fn fake_jpeg(w: u16, h: u16, sof_marker: u8, pad: usize) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8];
    // SOF segment: len=17 (8 + 3*3), precision=8, h, w, comps=3
    v.extend_from_slice(&[0xFF, sof_marker, 0x00, 17, 8]);
    v.extend_from_slice(&h.to_be_bytes());
    v.extend_from_slice(&w.to_be_bytes());
    v.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
    v.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 0, 63, 0]);
    v.resize(v.len() + pad, 0x5A);
    v.extend_from_slice(&[0xFF, 0xD9]);
    v
}

struct TiffEntry {
    tag: u16,
    typ: u16,
    count: u32,
    val_or_off: u32,
}

fn write_ifd_le(buf: &mut Vec<u8>, entries: &[TiffEntry], next_ifd: u32) {
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for e in entries {
        buf.extend_from_slice(&e.tag.to_le_bytes());
        buf.extend_from_slice(&e.typ.to_le_bytes());
        buf.extend_from_slice(&e.count.to_le_bytes());
        buf.extend_from_slice(&e.val_or_off.to_le_bytes());
    }
    buf.extend_from_slice(&next_ifd.to_le_bytes());
}

fn build_tiff_jpeg_preview(
    magic: u16,
    cr2_hdr: bool,
    make: Option<&str>,
    is_dng: bool,
    orient: u16,
    jpeg: &[u8],
    use_rw2_tag: bool,
) -> Vec<u8> {
    let mut buf = Vec::new();
    let ifd0_off: u32 = if cr2_hdr { 16 } else { 8 };
    buf.extend_from_slice(b"II");
    buf.extend_from_slice(&magic.to_le_bytes());
    buf.extend_from_slice(&ifd0_off.to_le_bytes());
    if cr2_hdr {
        buf.extend_from_slice(b"CR\x02\x00\x00\x00\x00\x00");
    }
    let make_bytes = make.map(|m| {
        let mut b = m.as_bytes().to_vec();
        b.push(0);
        b
    });
    let mut n_entries = 1usize; // orientation
    if make_bytes.is_some() {
        n_entries += 1;
    }
    if is_dng {
        n_entries += 1;
    }
    n_entries += if use_rw2_tag { 1 } else { 2 };

    let mut data_off = ifd0_off + 2 + (n_entries as u32) * 12 + 4;
    let mut entries = Vec::new();
    let mut tail = Vec::new();

    if use_rw2_tag {
        entries.push(TiffEntry {
            tag: 0x002E,
            typ: 7,
            count: jpeg.len() as u32,
            val_or_off: data_off,
        });
        tail.extend_from_slice(jpeg);
        data_off += jpeg.len() as u32;
    }
    if let Some(ref mb) = make_bytes {
        let val = if mb.len() <= 4 {
            let mut a = [0u8; 4];
            a[..mb.len()].copy_from_slice(mb);
            u32::from_le_bytes(a)
        } else {
            let o = data_off;
            tail.extend_from_slice(mb);
            data_off += mb.len() as u32;
            o
        };
        entries.push(TiffEntry {
            tag: 271,
            typ: 2,
            count: mb.len() as u32,
            val_or_off: val,
        });
    }
    entries.push(TiffEntry {
        tag: 274,
        typ: 3,
        count: 1,
        val_or_off: u32::from(orient),
    });
    if !use_rw2_tag {
        entries.push(TiffEntry {
            tag: 513,
            typ: 4,
            count: 1,
            val_or_off: data_off,
        });
        entries.push(TiffEntry {
            tag: 514,
            typ: 4,
            count: 1,
            val_or_off: jpeg.len() as u32,
        });
        tail.extend_from_slice(jpeg);
    }
    if is_dng {
        entries.push(TiffEntry {
            tag: 50706,
            typ: 1,
            count: 4,
            val_or_off: u32::from_le_bytes([1, 4, 0, 0]),
        });
    }
    write_ifd_le(&mut buf, &entries, 0);
    buf.extend_from_slice(&tail);
    buf
}

fn build_tiff_rgb8_preview(make: &str, w: u32, h: u32) -> Vec<u8> {
    let mut buf = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    let mut mb = make.as_bytes().to_vec();
    mb.push(0);
    let rgb = vec![0x77u8; (w * h * 3) as usize];
    let n = 9u32;
    let make_off = 8 + 2 + n * 12 + 4;
    let bps_off = make_off + mb.len() as u32;
    let rgb_off = bps_off + 6;
    let entries = [
        TiffEntry {
            tag: 256,
            typ: 4,
            count: 1,
            val_or_off: w,
        },
        TiffEntry {
            tag: 257,
            typ: 4,
            count: 1,
            val_or_off: h,
        },
        TiffEntry {
            tag: 258,
            typ: 3,
            count: 3,
            val_or_off: bps_off,
        },
        TiffEntry {
            tag: 259,
            typ: 3,
            count: 1,
            val_or_off: 1,
        },
        TiffEntry {
            tag: 262,
            typ: 3,
            count: 1,
            val_or_off: 2,
        },
        TiffEntry {
            tag: 271,
            typ: 2,
            count: mb.len() as u32,
            val_or_off: make_off,
        },
        TiffEntry {
            tag: 273,
            typ: 4,
            count: 1,
            val_or_off: rgb_off,
        },
        TiffEntry {
            tag: 277,
            typ: 3,
            count: 1,
            val_or_off: 3,
        },
        TiffEntry {
            tag: 279,
            typ: 4,
            count: 1,
            val_or_off: rgb.len() as u32,
        },
    ];
    write_ifd_le(&mut buf, &entries, 0);
    buf.extend_from_slice(&mb);
    buf.extend_from_slice(&[8, 0, 8, 0, 8, 0]);
    buf.extend_from_slice(&rgb);
    buf
}

fn mp4_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn build_cr3_preview(thumb: &[u8], prvw: &[u8], full: &[u8]) -> Vec<u8> {
    let ftyp = mp4_box(b"ftyp", b"crx \x00\x00\x00\x00crx isom");
    // CMT1 with Orientation = 6 (Rotate90).
    let mut cmt1 = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    write_ifd_le(
        &mut cmt1,
        &[TiffEntry {
            tag: 274,
            typ: 3,
            count: 1,
            val_or_off: 6,
        }],
        0,
    );
    // THMB v0 (16-byte body header).
    let mut thmb_body = vec![0u8; 16];
    thmb_body[4..6].copy_from_slice(&160u16.to_be_bytes());
    thmb_body[6..8].copy_from_slice(&120u16.to_be_bytes());
    thmb_body[8..12].copy_from_slice(&(thumb.len() as u32).to_be_bytes());
    thmb_body.extend_from_slice(thumb);
    let mut meta_uuid = vec![
        0x85, 0xc0, 0xb6, 0x87, 0x82, 0x0f, 0x11, 0xe0, 0x81, 0x11, 0xf4, 0xce, 0x46, 0x2b, 0x6a,
        0x48,
    ];
    meta_uuid.extend_from_slice(&mp4_box(b"CMT1", &cmt1));
    meta_uuid.extend_from_slice(&mp4_box(b"THMB", &thmb_body));
    let meta_box = mp4_box(b"uuid", &meta_uuid);

    // PRVW uuid box.
    let mut prvw_body = vec![0u8; 16];
    prvw_body[6..8].copy_from_slice(&1620u16.to_be_bytes());
    prvw_body[8..10].copy_from_slice(&1080u16.to_be_bytes());
    prvw_body[12..16].copy_from_slice(&(prvw.len() as u32).to_be_bytes());
    prvw_body.extend_from_slice(prvw);
    let mut prvw_uuid = vec![
        0xea, 0xf4, 0x2b, 0x5e, 0x1c, 0x98, 0x4b, 0x88, 0xb9, 0xfb, 0xb7, 0xdc, 0x40, 0x6e, 0x4d,
        0x16, 0, 0, 0, 0, 0, 0, 0, 1,
    ];
    prvw_uuid.extend_from_slice(&mp4_box(b"PRVW", &prvw_body));
    let prvw_box = mp4_box(b"uuid", &prvw_uuid);

    // Build trak with placeholder co64, then compute exact mdat payload offset.
    let make_moov = |full_off: u64| {
        let mut co64 = vec![0, 0, 0, 0, 0, 0, 0, 1];
        co64.extend_from_slice(&full_off.to_be_bytes());
        let mut stsz = vec![0, 0, 0, 0];
        stsz.extend_from_slice(&(full.len() as u32).to_be_bytes());
        stsz.extend_from_slice(&1u32.to_be_bytes());
        let mut stbl_body = mp4_box(b"co64", &co64);
        stbl_body.extend_from_slice(&mp4_box(b"stsz", &stsz));
        let trak = mp4_box(
            b"trak",
            &mp4_box(b"mdia", &mp4_box(b"minf", &mp4_box(b"stbl", &stbl_body))),
        );
        let mut mb = meta_box.clone();
        mb.extend_from_slice(&trak);
        mp4_box(b"moov", &mb)
    };
    let moov_len = make_moov(0).len();
    let full_off = (ftyp.len() + moov_len + prvw_box.len() + 8) as u64;
    let mut out = ftyp;
    out.extend_from_slice(&make_moov(full_off));
    out.extend_from_slice(&prvw_box);
    out.extend_from_slice(&mp4_box(b"mdat", full));
    out
}

fn build_orf_preview(jpeg: &[u8], om_system: bool) -> Vec<u8> {
    let mut mn = if om_system {
        b"OM SYSTEM\0\0\0II\x04\x00".to_vec()
    } else {
        b"OLYMPUS\0II\x03\x00".to_vec()
    };
    let hdr_len = mn.len() as u32;
    let cs_off = hdr_len + 2 + 12 + 4;
    let jpg_off = cs_off + 2 + 3 * 12 + 4;
    write_ifd_le(
        &mut mn,
        &[TiffEntry {
            tag: 0x2020,
            typ: 13,
            count: 1,
            val_or_off: cs_off,
        }],
        0,
    );
    write_ifd_le(
        &mut mn,
        &[
            TiffEntry {
                tag: 0x0100,
                typ: 4,
                count: 1,
                val_or_off: 1,
            },
            TiffEntry {
                tag: 0x0101,
                typ: 4,
                count: 1,
                val_or_off: jpg_off,
            },
            TiffEntry {
                tag: 0x0102,
                typ: 4,
                count: 1,
                val_or_off: jpeg.len() as u32,
            },
        ],
        0,
    );
    mn.extend_from_slice(jpeg);

    let mut buf = vec![b'I', b'I', b'R', b'O', 8, 0, 0, 0];
    let exif_off = 8 + 2 + 12 + 4;
    let mn_off = exif_off + 2 + 12 + 4;
    write_ifd_le(
        &mut buf,
        &[TiffEntry {
            tag: 0x8769,
            typ: 4,
            count: 1,
            val_or_off: exif_off,
        }],
        0,
    );
    write_ifd_le(
        &mut buf,
        &[TiffEntry {
            tag: 0x927C,
            typ: 7,
            count: mn.len() as u32,
            val_or_off: mn_off,
        }],
        0,
    );
    buf.extend_from_slice(&mn);
    buf
}

fn build_mos_preview(jpeg: &[u8]) -> Vec<u8> {
    let mut pkts = Vec::new();
    pkts.extend_from_slice(b"PKTS\x00\x00\x00\x01");
    let mut name = [0u8; 40];
    name[..17].copy_from_slice(b"JPEG_preview_data");
    pkts.extend_from_slice(&name);
    pkts.extend_from_slice(&(jpeg.len() as u32).to_be_bytes());
    pkts.extend_from_slice(jpeg);

    let mut buf = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    let pkts_off = 8 + 2 + 12 + 4;
    write_ifd_le(
        &mut buf,
        &[TiffEntry {
            tag: 0x8606,
            typ: 7,
            count: pkts.len() as u32,
            val_or_off: pkts_off,
        }],
        0,
    );
    buf.extend_from_slice(&pkts);
    buf
}

fn build_mrw_preview(jpeg: &[u8]) -> Vec<u8> {
    let mut patched = jpeg.to_vec();
    patched[0] = 0x02; // Minolta non-0xFF leading byte quirk.
    let mut ttw = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    let exif_off = 8 + 2 + 12 + 4;
    let mn_off = exif_off + 2 + 12 + 4;
    let mn_len = 2 + 2 * 12 + 4;
    let jpg_off = mn_off + mn_len;
    write_ifd_le(
        &mut ttw,
        &[TiffEntry {
            tag: 0x8769,
            typ: 4,
            count: 1,
            val_or_off: exif_off,
        }],
        0,
    );
    write_ifd_le(
        &mut ttw,
        &[TiffEntry {
            tag: 0x927C,
            typ: 7,
            count: mn_len,
            val_or_off: mn_off,
        }],
        0,
    );
    write_ifd_le(
        &mut ttw,
        &[
            TiffEntry {
                tag: 0x0088,
                typ: 4,
                count: 1,
                val_or_off: jpg_off,
            },
            TiffEntry {
                tag: 0x0089,
                typ: 4,
                count: 1,
                val_or_off: patched.len() as u32,
            },
        ],
        0,
    );
    ttw.extend_from_slice(&patched);

    let mut out = b"\0MRM".to_vec();
    out.extend_from_slice(&((8 + ttw.len()) as u32).to_be_bytes());
    out.extend_from_slice(b"\0TTW");
    out.extend_from_slice(&(ttw.len() as u32).to_be_bytes());
    out.extend_from_slice(&ttw);
    out
}

struct TrapSource<'a> {
    data: &'a [u8],
    forbidden_from: u64,
    bytes_read: AtomicU64,
}

impl ByteSource for TrapSource<'_> {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }
    fn is_seekable(&self) -> bool {
        true
    }
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        assert!(
            offset + dst.len() as u64 <= self.forbidden_from,
            "extract_raw_preview touched RAW mosaic region at {offset}..{}",
            offset + dst.len() as u64
        );
        let s = offset as usize;
        let n = dst.len().min(self.data.len().saturating_sub(s));
        dst[..n].copy_from_slice(&self.data[s..s + n]);
        self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

#[test]
fn extract_raw_preview_covers_dng_and_all_14_families_zero_pixel() {
    let budget = ResourceBudget::default();
    let jpg = fake_jpeg(640, 480, 0xC0, 64);

    let tiff_cases = [
        (
            build_tiff_jpeg_preview(0x2A, false, None, true, 1, &jpg, false),
            RawPreviewContainer::Dng,
        ),
        (
            build_tiff_jpeg_preview(0x2A, true, Some("Canon"), false, 6, &jpg, false),
            RawPreviewContainer::Cr2,
        ),
        (
            build_tiff_jpeg_preview(
                0x2A,
                false,
                Some("NIKON CORPORATION"),
                false,
                1,
                &jpg,
                false,
            ),
            RawPreviewContainer::Nef,
        ),
        (
            build_tiff_jpeg_preview(0x2A, false, Some("SONY"), false, 1, &jpg, false),
            RawPreviewContainer::Arw,
        ),
        (
            build_tiff_jpeg_preview(0x2A, false, Some("PENTAX"), false, 1, &jpg, false),
            RawPreviewContainer::Pef,
        ),
        (
            build_tiff_jpeg_preview(0x2A, false, Some("SAMSUNG"), false, 1, &jpg, false),
            RawPreviewContainer::Srw,
        ),
        (
            build_tiff_jpeg_preview(0x55, false, Some("Panasonic"), false, 1, &jpg, true),
            RawPreviewContainer::Rw2,
        ),
        (
            build_tiff_jpeg_preview(0x55, false, Some("LEICA"), false, 1, &jpg, true),
            RawPreviewContainer::Rwl,
        ),
        (build_orf_preview(&jpg, false), RawPreviewContainer::Orf),
        (build_orf_preview(&jpg, true), RawPreviewContainer::Orf),
        (build_mos_preview(&jpg), RawPreviewContainer::Mos),
        (build_mrw_preview(&jpg), RawPreviewContainer::Mrw),
    ];
    for (mut raw, expected) in tiff_cases {
        let preview_end = raw.len() as u64;
        // Append fake 64 KiB RAW mosaic tail guarded by TrapSource.
        raw.resize(raw.len() + 65_536, 0xEE);
        let src = TrapSource {
            data: &raw,
            forbidden_from: preview_end,
            bytes_read: AtomicU64::new(0),
        };
        let prev = extract_raw_preview(&src, &budget)
            .unwrap_or_else(|e| panic!("{expected:?}: {e}"))
            .unwrap_or_else(|| panic!("{expected:?}: missing preview"));
        assert_eq!(prev.entry.container, expected);
        assert_eq!(prev.entry.kind, RawPreviewKind::Jpeg);
        assert_eq!(
            (prev.entry.width, prev.entry.height),
            (Some(640), Some(480))
        );
        assert_eq!(
            prev.bytes, jpg,
            "{expected:?} JPEG bytes (incl. MRW SOI fixup)"
        );
        if expected == RawPreviewContainer::Mrw {
            assert!(prev.entry.soi_byte_fixup);
        }
        if expected == RawPreviewContainer::Cr2 {
            assert_eq!(prev.entry.orientation, Some(Orientation::Rotate90));
        }
        assert!(src.bytes_read.load(Ordering::Relaxed) < 8192);
    }

    // RAF + single-read HeaderRing -> MultiSink inline range-tap!
    let mut raf = vec![0u8; 148];
    raf[..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
    raf[84..88].copy_from_slice(&148u32.to_be_bytes());
    raf[88..92].copy_from_slice(&(jpg.len() as u32).to_be_bytes());
    raf.extend_from_slice(&jpg);
    let raf_prev_end = raf.len() as u64;
    raf.resize(raf.len() + 4096, 0xAA);
    let raf_trap = TrapSource {
        data: &raf,
        forbidden_from: raf_prev_end,
        bytes_read: AtomicU64::new(0),
    };
    let entries = list_raw_previews(&raf_trap, &budget).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].container, RawPreviewContainer::Raf);
    let mut ring = HeaderRing::new(128).unwrap();
    let mut cur = &raf[..];
    ring.fill_from_reader(&mut cur, &budget).unwrap();
    let mut tee = MultiSink::new(TeeOptions {
        chunk_bytes: 256,
        fanout: TeeFanout::Parallel,
        ..TeeOptions::default()
    });
    tee.add_range_tap(entries[0].byte_range().unwrap()).unwrap();
    let mut dst_a = VecSink::new("a");
    let mut dst_b = VecSink::new("b");
    let mut sinks: [&mut dyn ByteSink; 2] = [&mut dst_a, &mut dst_b];
    let rep = tee
        .pump_reader(Some(&ring), &mut cur, &mut sinks, &budget, None)
        .unwrap();
    assert_eq!(rep.range_taps[0].bytes, jpg);
    assert_eq!(dst_a.as_slice(), raf.as_slice());
    assert_eq!(dst_b.as_slice(), raf.as_slice());

    // CR3: THMB (160x120), PRVW (1620x1080), full track (3000x2000) + selection modes.
    let cr3 = build_cr3_preview(
        &fake_jpeg(160, 120, 0xC0, 16),
        &fake_jpeg(1620, 1080, 0xC0, 32),
        &fake_jpeg(3000, 2000, 0xC2, 64),
    );
    let cr3_src = SliceSource::new(&cr3);
    let cr3_list = list_raw_previews(&cr3_src, &budget).unwrap();
    assert_eq!(cr3_list.len(), 3);
    let largest = extract_raw_preview(&cr3_src, &budget).unwrap().unwrap();
    assert_eq!(
        (largest.entry.width, largest.entry.height),
        (Some(3000), Some(2000))
    );
    assert_eq!(largest.entry.orientation, Some(Orientation::Rotate90));
    let smallest = extract_raw_preview_with(&cr3_src, RawPreviewSelection::Smallest, &budget)
        .unwrap()
        .unwrap();
    assert_eq!(smallest.entry.width, Some(160));
    let mid = extract_raw_preview_with(
        &cr3_src,
        RawPreviewSelection::AtLeast { min_edge: 1200 },
        &budget,
    )
    .unwrap()
    .unwrap();
    assert_eq!(mid.entry.width, Some(1620));

    // 3FR & ERF uncompressed RGB8 thumbnails.
    for (make, expected) in [
        ("Hasselblad", RawPreviewContainer::ThreeFr),
        ("SEIKO EPSON CORP.", RawPreviewContainer::Erf),
    ] {
        let raw = build_tiff_rgb8_preview(make, 16, 12);
        let src = SliceSource::new(&raw);
        let p = extract_raw_preview(&src, &budget).unwrap().unwrap();
        assert_eq!(p.entry.container, expected);
        assert_eq!(p.entry.kind, RawPreviewKind::Rgb8);
        assert_eq!(p.bytes.len(), 16 * 12 * 3);
        assert!(
            extract_raw_preview_with(&src, RawPreviewSelection::LargestJpeg, &budget)
                .unwrap()
                .is_none()
        );
    }

    // Optional real 37-RAW CC0 corpus sweep (run via LIBIMG_RAW37_DIR in Gate 16).
    if let Ok(dir) = std::env::var("LIBIMG_RAW37_DIR") {
        let mut paths: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .collect();
        paths.sort();
        assert!(!paths.is_empty());
        let mut found = 0usize;
        for path in &paths {
            let src = libimg::FileSource::open(path).unwrap();
            let _ = extract_raw_preview(&src, &budget).unwrap();
            let mut list_samples = [0.0f64; 5];
            let mut ext_samples = [0.0f64; 5];
            let mut list = Vec::new();
            let mut prev = None;
            for i in 0..5 {
                let t0 = std::time::Instant::now();
                list = list_raw_previews(&src, &budget).unwrap();
                list_samples[i] = t0.elapsed().as_secs_f64() * 1e6;
                let t1 = std::time::Instant::now();
                prev = extract_raw_preview(&src, &budget).unwrap();
                ext_samples[i] = t1.elapsed().as_secs_f64() * 1e6;
            }
            list_samples.sort_by(f64::total_cmp);
            ext_samples.sort_by(f64::total_cmp);
            let list_us = list_samples[2];
            let ext_us = ext_samples[2];
            if let Some(ref p) = prev {
                found += 1;
                if p.entry.kind == RawPreviewKind::Jpeg {
                    assert_eq!(&p.bytes[..2], &[0xFF, 0xD8]);
                }
                println!(
                    "RAW_PREVIEW {:48} {:?} n={} {:?} {:?}x{:?} len={} list={:.1}us ext={:.1}us",
                    path.file_name().unwrap().to_string_lossy(),
                    p.entry.container,
                    list.len(),
                    p.entry.kind,
                    p.entry.width,
                    p.entry.height,
                    p.bytes.len(),
                    list_us,
                    ext_us
                );
            } else {
                println!(
                    "RAW_PREVIEW {:48} NONE list={:.1}us ext={:.1}us",
                    path.file_name().unwrap().to_string_lossy(),
                    list_us,
                    ext_us
                );
            }
        }
        println!("RAW_PREVIEW_TOTAL={}/{}", found, paths.len());
    }
}

#[test]
fn extract_raw_preview_rejects_adversarial_inputs_and_skips_sof3_raw() {
    let budget = ResourceBudget::default();

    // Lossless LJPEG-92 (SOF3) strip with Compression=6 must NOT be returned as a preview,
    // even when larger than a tight max_chunk_bytes.
    let sof3 = fake_jpeg(4000, 3000, 0xC3, 2048);
    let mut buf = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    let off = 8 + 2 + 3 * 12 + 4;
    write_ifd_le(
        &mut buf,
        &[
            TiffEntry {
                tag: 259,
                typ: 3,
                count: 1,
                val_or_off: 6,
            },
            TiffEntry {
                tag: 273,
                typ: 4,
                count: 1,
                val_or_off: off,
            },
            TiffEntry {
                tag: 279,
                typ: 4,
                count: 1,
                val_or_off: sof3.len() as u32,
            },
        ],
        0,
    );
    buf.extend_from_slice(&sof3);
    let tight = ResourceBudget {
        max_chunk_bytes: 512,
        ..ResourceBudget::default()
    };
    assert!(
        extract_raw_preview(&SliceSource::new(&buf), &tight)
            .unwrap()
            .is_none()
    );

    // OOB JPEGInterchangeFormat offset.
    let mut oob = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    write_ifd_le(
        &mut oob,
        &[
            TiffEntry {
                tag: 513,
                typ: 4,
                count: 1,
                val_or_off: 100,
            },
            TiffEntry {
                tag: 514,
                typ: 4,
                count: 1,
                val_or_off: 999_999,
            },
        ],
        0,
    );
    assert!(extract_raw_preview(&SliceSource::new(&oob), &budget).is_err());

    // Header-overlapping offset.
    let mut overlap = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    write_ifd_le(
        &mut overlap,
        &[
            TiffEntry {
                tag: 513,
                typ: 4,
                count: 1,
                val_or_off: 2,
            },
            TiffEntry {
                tag: 514,
                typ: 4,
                count: 1,
                val_or_off: 16,
            },
        ],
        0,
    );
    assert!(extract_raw_preview(&SliceSource::new(&overlap), &budget).is_err());

    // Self-referencing IFD cycle.
    let mut cyc = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    write_ifd_le(&mut cyc, &[], 8);
    assert!(matches!(
        extract_raw_preview(&SliceSource::new(&cyc), &budget).unwrap_err(),
        ImgError::CycleDetected { .. }
    ));

    // max_chunk_bytes and max_bytes_read caps + u64 overflow in extract_raw_preview_entry.
    let jpg = fake_jpeg(640, 480, 0xC0, 1024);
    let dng = build_tiff_jpeg_preview(0x2A, false, None, true, 1, &jpg, false);
    let src = SliceSource::new(&dng);
    let err = extract_raw_preview(&src, &tight).unwrap_err();
    assert_eq!(err.kind(), Some(BudgetKind::ChunkBytes));

    let read_tight = ResourceBudget {
        max_bytes_read: 32,
        ..ResourceBudget::default()
    };
    assert_eq!(
        extract_raw_preview(&src, &read_tight).unwrap_err().kind(),
        Some(BudgetKind::BytesRead)
    );

    let mut entry = list_raw_previews(&src, &budget).unwrap()[0];
    entry.offset = u64::MAX - 2;
    assert!(matches!(
        extract_raw_preview_entry(&src, &entry, &budget).unwrap_err(),
        ImgError::IntegerOverflow { .. }
    ));

    // Preview-less DNG returns Ok(None).
    let mut empty_dng = vec![b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
    write_ifd_le(
        &mut empty_dng,
        &[TiffEntry {
            tag: 50706,
            typ: 1,
            count: 4,
            val_or_off: u32::from_le_bytes([1, 4, 0, 0]),
        }],
        0,
    );
    assert!(
        extract_raw_preview(&SliceSource::new(&empty_dng), &budget)
            .unwrap()
            .is_none()
    );
}

#[test]
fn xmp_multi_description_and_crs_develop_params_facade_round_trip() {
    let budget = ResourceBudget::default();
    let xml = concat!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">",
        "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">",
        "<rdf:Description rdf:about=\"\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\">",
        "<xmp:Rating>2</xmp:Rating>",
        "</rdf:Description>",
        "<rdf:Description rdf:about=\"\" xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\" ",
        "xmlns:ext=\"https://example.invalid/ext\" ext:tag=\"stay\" ",
        "crs:Exposure2012=\"-0.75\" crs:Shadows2012=\"40\" crs:Highlights2012=\"-30\" ",
        "crs:Clarity2012=\"20\" crs:AutoLateralCA=\"1\" crs:LookName=\"CustomFilm\"/>",
        "</rdf:RDF></x:xmpmeta>"
    );
    let mut doc = XmpDocument::parse(xml.as_bytes(), &budget).unwrap();
    assert_eq!(doc.metadata.rating, Some(2));
    let mut params = DevelopParams {
        algorithm: DemosaicAlgorithm::Rcd,
        ..DevelopParams::default()
    };
    let rep = apply_crs_to_develop_params(&doc.crs, &mut params).unwrap();
    assert!(rep.mapped_fields.contains(&"AutoLateralCA"));
    let exported = develop_params_to_crs(&params).unwrap();
    doc.metadata.rating = Some(4);
    doc.crs.exposure_2012 = exported.exposure_2012;
    doc.crs.shadows_2012 = Some(50.0);
    let out = doc.to_xml().unwrap();
    assert!(out.contains("ext:tag=\"stay\""));
    assert!(out.contains("crs:LookName=\"CustomFilm\""));
    assert!(out.contains("crs:Exposure2012=\"-0.75\"")); // untouched stays verbatim
    let back = XmpDocument::parse(out.as_bytes(), &budget).unwrap();
    assert_eq!(back.metadata.rating, Some(4));
    assert_eq!(back.crs.shadows_2012, Some(50.0));
    assert_eq!(back.crs.highlights_2012, Some(-30.0));
}

// ============================================================================
// GPU (Lavapipe) parity, 2D-tiled seams, NaN/Inf, and ResourceBudget tests
// ============================================================================

#[cfg(feature = "wgpu")]
mod gpu_tests {
    use super::*;
    use libimg::raw::{
        DngCameraProfile, HsvLut, HsvLutEncoding, ProfileToneCurve, develop_raw_pixels,
    };
    use libimg::wgpu::{
        GpuGraph, GpuGraphOp, GpuTileConfig, GpuXTransAlgorithm, GpuXTransDemosaicParams,
        GpuXTransPattern, WgpuBackend,
    };

    const XYZ_D65_TO_SRGB: [[f32; 3]; 3] = [
        [3.240_454_2, -1.537_138_5, -0.498_531_4],
        [-0.969_266, 1.876_010_8, 0.041_556],
        [0.055_643_4, -0.204_025_9, 1.057_225_2],
    ];
    const SRGB_TO_XYZ_D50: [[f32; 3]; 3] = [
        [0.436_074_7, 0.385_064_9, 0.143_080_4],
        [0.222_504_5, 0.716_878_6, 0.060_616_9],
        [0.013_932_2, 0.097_104_5, 0.714_173_3],
    ];

    fn diff_rgba(got: &[[f32; 4]], exp: &[[f32; 4]], label: &str) -> (f32, f64) {
        assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
        let mut max_d = 0.0f32;
        let mut sq = 0.0f64;
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    g[c].is_finite(),
                    "{label}: non-finite GPU value at px {i} ch {c}: {}",
                    g[c]
                );
                let d = (g[c] - e[c]).abs();
                if d > max_d {
                    max_d = d;
                }
                sq += f64::from(d) * f64::from(d);
            }
        }
        (max_d, (sq / (got.len() * 4) as f64).sqrt())
    }

    fn make_xtrans_mosaic(w: u32, h: u32, xp: XTransPattern) -> RawMosaicBuffer {
        let bd = BitDepth::new(14).unwrap();
        let mut samples = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let edge = if x > w / 2 { 0.25 } else { 0.0 };
                let diag = if x + y > (w + h) / 2 { 0.15 } else { 0.0 };
                let rgb = [
                    (0.12 + 0.45 * fx + 0.15 * (x as f32 * 0.23).sin() + edge).clamp(0.0, 1.0),
                    (0.15 + 0.40 * fy + 0.15 * (y as f32 * 0.19).cos() + diag).clamp(0.0, 1.0),
                    (0.18 + 0.35 * (1.0 - fx) + 0.12 * ((x + y) as f32 * 0.17).sin())
                        .clamp(0.0, 1.0),
                ];
                let c = cfa_idx(CfaPattern::XTrans6x6, Some(&xp), x, y);
                samples.push((rgb[c] * 16383.0).round() as u16);
            }
        }
        RawMosaicBuffer::new_xtrans(w, h, xp, bd, samples).unwrap()
    }

    fn make_rich_dcp(hsm_enc: HsvLutEncoding, look_enc: HsvLutEncoding) -> DngCameraProfile {
        let mut d1 = Vec::with_capacity(6 * 3 * 2);
        let mut d2 = Vec::with_capacity(6 * 3 * 2);
        for v in 0..2 {
            for h in 0..6 {
                for s in 0..3 {
                    d1.push([
                        (h as f32 - 2.5) * 3.5,
                        0.92 + 0.08 * s as f32,
                        0.96 + 0.06 * v as f32,
                    ]);
                    d2.push([
                        (2.5 - h as f32) * 2.5,
                        1.05 - 0.04 * s as f32,
                        1.02 - 0.03 * v as f32,
                    ]);
                }
            }
        }
        let look_data: Vec<[f32; 3]> = (0..12)
            .map(|i| [((i % 6) as f32 - 2.0) * 1.5, 1.1, 0.97])
            .collect();
        DngCameraProfile {
            name: Some("M21 W3 Rich Dual-Illuminant DCP".to_owned()),
            calibration_illuminant1: 17,       // StdA 2856 K
            calibration_illuminant2: Some(21), // D65 6504 K
            color_matrix_1: XYZ_D65_TO_SRGB,
            color_matrix_2: Some(XYZ_D65_TO_SRGB),
            camera_calibration_1: Some([[1.02, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.98]]),
            camera_calibration_2: Some([[0.99, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.03]]),
            forward_matrix_1: Some(SRGB_TO_XYZ_D50),
            forward_matrix_2: Some(SRGB_TO_XYZ_D50),
            baseline_exposure: 0.35,
            hue_sat_map_1: Some(HsvLut {
                hue_divs: 6,
                sat_divs: 3,
                val_divs: 2,
                encoding: hsm_enc,
                data: d1,
            }),
            hue_sat_map_2: Some(HsvLut {
                hue_divs: 6,
                sat_divs: 3,
                val_divs: 2,
                encoding: hsm_enc,
                data: d2,
            }),
            look_table: Some(HsvLut {
                hue_divs: 6,
                sat_divs: 2,
                val_divs: 1,
                encoding: look_enc,
                data: look_data,
            }),
            tone_curve: Some(
                ProfileToneCurve::new(vec![
                    [0.0, 0.0],
                    [0.2, 0.14],
                    [0.5, 0.52],
                    [0.8, 0.86],
                    [1.0, 1.0],
                ])
                .unwrap(),
            ),
            ..DngCameraProfile::default()
        }
    }

    #[test]
    fn gpu_xtrans_directional_and_markesteijn_parity_and_2d_tile_seams() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        for (w, h, xp) in [
            (108u32, 90u32, XTransPattern::STANDARD),
            (101u32, 83u32, XTransPattern::STANDARD.shifted(2, 3)),
        ] {
            let mos = make_xtrans_mosaic(w, h, xp);
            for algo in [
                DemosaicAlgorithm::XTransDirectional,
                DemosaicAlgorithm::XTransMarkesteijn,
            ] {
                let mut params = DevelopParams::from_mosaic(&mos);
                params.algorithm = algo;
                params.as_shot_neutral = [0.62, 1.0, 0.74];
                params.clamp_output = false;
                let cpu = develop_raw_pixels(&mos, &params, &budget).unwrap();
                let untiled = libimg::develop_raw_wgpu(&gpu, &mos, &params, &budget).unwrap();
                let tiled = libimg::develop_raw_wgpu_tiled(
                    &gpu,
                    &mos,
                    &params,
                    GpuTileConfig {
                        max_tile_edge: Some(48),
                        ..GpuTileConfig::default()
                    },
                    &budget,
                )
                .unwrap();
                assert!(
                    tiled.plan.tile_count >= 4,
                    "expected >=4 tiles, got {}",
                    tiled.plan.tile_count
                );
                let label = format!("{algo:?} {w}x{h}");
                let (cpu_max, cpu_rmse) = diff_rgba(&untiled.pixels, &cpu, &label);
                let (seam_max, _) = diff_rgba(&tiled.pixels, &untiled.pixels, &label);
                println!(
                    "PARITY {label}: cpu_max={cpu_max:.3e} cpu_rmse={cpu_rmse:.3e} seam_max={seam_max:.3e} tiles={}",
                    tiled.plan.tile_count
                );
                assert!(seam_max <= 1.0e-5, "{label}: seam_max={seam_max}");
                assert!(
                    cpu_max <= 2.0e-4,
                    "{label}: cpu_max={cpu_max} rmse={cpu_rmse}"
                );
            }
        }
    }

    #[test]
    fn gpu_full_adobe_dcp_parity_tiled_and_nan_inf_and_budget() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let (w, h) = (96u32, 72u32);
        let bd = BitDepth::new(14).unwrap();
        let mut bayer_samples = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let rgb = [
                    (x as f32 / w as f32).clamp(0.0, 1.0),
                    (y as f32 / h as f32).clamp(0.0, 1.0),
                    (0.5 + 0.45 * ((x + y) as f32 * 0.1).sin()).clamp(0.0, 1.0),
                ];
                bayer_samples.push((rgb[cfa_idx(CfaPattern::Rggb, None, x, y)] * 16383.0) as u16);
            }
        }
        let bayer = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, bd, bayer_samples).unwrap();
        let xt = make_xtrans_mosaic(w, h, XTransPattern::STANDARD);

        for (hsm_enc, look_enc, clamp_output) in [
            (HsvLutEncoding::Linear, HsvLutEncoding::Linear, true),
            (HsvLutEncoding::Srgb, HsvLutEncoding::Srgb, false),
            (HsvLutEncoding::Linear, HsvLutEncoding::Srgb, true),
        ] {
            let dcp = make_rich_dcp(hsm_enc, look_enc);
            for (mos, algo) in [
                (&bayer, DemosaicAlgorithm::MalvarHeCutler),
                (&xt, DemosaicAlgorithm::XTransMarkesteijn),
            ] {
                let mut params = DevelopParams::from_mosaic(mos);
                params.algorithm = algo;
                // Warm-neutral (~4200 K) so dual-illuminant weight is strictly between 0 and 1.
                params.as_shot_neutral = [1.0, 0.85, 0.62];
                params.clamp_output = clamp_output;
                params.smart_raw.dcp_profile = Some(Box::new(dcp.clone()));
                params.smart_raw.apply_profile_tone_curve = true;

                let cpu = develop_raw_pixels(mos, &params, &budget).unwrap();
                let untiled = libimg::develop_raw_wgpu(&gpu, mos, &params, &budget).unwrap();
                let tiled = libimg::develop_raw_wgpu_tiled(
                    &gpu,
                    mos,
                    &params,
                    GpuTileConfig {
                        max_tile_edge: Some(48),
                        ..GpuTileConfig::default()
                    },
                    &budget,
                )
                .unwrap();
                let label = format!("DCP {algo:?} {hsm_enc:?}/{look_enc:?} clamp={clamp_output}");
                let (cpu_max, cpu_rmse) = diff_rgba(&untiled.pixels, &cpu, &label);
                let (seam_max, _) = diff_rgba(&tiled.pixels, &untiled.pixels, &label);
                println!(
                    "PARITY {label}: cpu_max={cpu_max:.3e} cpu_rmse={cpu_rmse:.3e} seam_max={seam_max:.3e}"
                );
                assert!(seam_max <= 1.0e-5, "{label}: seam_max={seam_max}");
                assert!(
                    cpu_max <= 5.0e-4,
                    "{label}: cpu_max={cpu_max} rmse={cpu_rmse}"
                );
            }
        }

        // NaN/Inf sanitization for XTransDirectional, XTransMarkesteijn, and DcpTransform.
        let (nw, nh) = (36u32, 30u32);
        let mut cfa = vec![0.35f32; (nw * nh) as usize];
        for (i, v) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0e6, 1.0e20]
            .into_iter()
            .enumerate()
        {
            cfa[i * 11] = v;
            cfa[(nw * nh) as usize - 1 - i * 7] = v;
        }
        let dcp = make_rich_dcp(HsvLutEncoding::Srgb, HsvLutEncoding::Linear);
        let resolved = dcp
            .resolve_transform_with_tone_curve([1.0, 0.85, 0.62], true)
            .unwrap();
        let gpu_dcp = libimg::gpu_dcp_params_from_resolved(&resolved, false);
        for algo in [
            GpuXTransAlgorithm::Directional,
            GpuXTransAlgorithm::Markesteijn,
        ] {
            let mut g = GpuGraph::new();
            g.push(GpuGraphOp::XTransDemosaic(
                GpuXTransDemosaicParams::new(GpuXTransPattern::default()).with_algorithm(algo),
            ));
            g.push(GpuGraphOp::DcpTransform(Box::new(gpu_dcp.clone())));
            let out = gpu.run_graph_bayer_f32(nw, nh, &cfa, &g, &budget).unwrap();
            assert!(
                out.pixels.iter().flatten().all(|v| v.is_finite()),
                "{algo:?}+DCP produced non-finite output"
            );
        }
        // Direct NaN/Inf RGBA into DcpTransform.
        let mut dg = GpuGraph::new();
        dg.push(GpuGraphOp::DcpTransform(Box::new(gpu_dcp)));
        let bad_rgba = vec![
            [f32::NAN, 0.5, 0.2, 1.0],
            [f32::INFINITY, f32::NEG_INFINITY, 1.0e30, 1.0],
            [-5.0, 0.0, 0.0, 1.0],
            [0.4, 0.4, 0.4, f32::NAN],
        ];
        let dout = gpu
            .run_graph_rgba_f32(2, 2, &bad_rgba, &dg, &budget)
            .unwrap();
        assert!(dout.pixels.iter().flatten().all(|v| v.is_finite()));

        // Tight ResourceBudget rejects oversized GPU execution.
        let tiny = ResourceBudget {
            max_live_bytes: 1024,
            ..ResourceBudget::default()
        };
        let mut p = DevelopParams::from_mosaic(&xt);
        p.algorithm = DemosaicAlgorithm::XTransMarkesteijn;
        assert_eq!(
            libimg::develop_raw_wgpu(&gpu, &xt, &p, &tiny)
                .unwrap_err()
                .kind(),
            Some(BudgetKind::LiveBytes)
        );
    }

    #[test]
    fn gpu_subpixel_burst_hdr_parity_tiled_nan_and_budget() {
        let gpu = WgpuBackend::new().expect("wgpu backend");
        let budget = ResourceBudget::default();
        let (w, h) = (96u32, 72u32);

        for (pattern, xt, shifts, subpixel) in [
            (
                CfaPattern::Rggb,
                None,
                [(0.0, 0.0, 0.0), (2.0, -2.0, -2.0), (0.0, 0.0, 1.0)],
                false,
            ),
            (
                CfaPattern::Rggb,
                None,
                [(0.0, 0.0, 0.0), (1.25, -0.75, -2.0), (-0.5, 1.5, 1.0)],
                true,
            ),
            (
                CfaPattern::XTrans6x6,
                Some(XTransPattern::STANDARD),
                [(0.0, 0.0, 0.0), (2.5, -1.5, -2.0), (-1.25, 2.0, 0.0)],
                true,
            ),
        ] {
            let bufs: Vec<Vec<f32>> = shifts
                .iter()
                .map(|&(dx, dy, ev)| {
                    make_shifted_f32_frame(w, h, pattern, xt.as_ref(), (dx, dy), ev)
                })
                .collect();
            let frames: Vec<BurstFrameF32<'_>> = bufs
                .iter()
                .zip(shifts.iter())
                .map(|(s, &(_, _, ev))| BurstFrameF32 {
                    samples: s,
                    exposure_ev: ev,
                    clip_level: 1.0,
                })
                .collect();
            let opts = BurstMergeOptions {
                max_align_shift: 6,
                subpixel_align: subpixel,
                ghost_rejection: 1.0,
                read_noise: 0.005,
                shot_noise: 0.001,
                ..BurstMergeOptions::default()
            };
            let cpu =
                merge_raw_burst_f32((w, h), pattern, xt.as_ref(), &frames, &opts, &budget).unwrap();
            let (gpu_u, _) = libimg::merge_raw_burst_f32_wgpu(
                &gpu,
                (w, h),
                (pattern, xt.as_ref()),
                &frames,
                &opts,
                &budget,
            )
            .unwrap();
            let (gpu_t, _, (tx, ty)) = libimg::merge_raw_burst_f32_wgpu_tiled(
                &gpu,
                (w, h),
                (pattern, xt.as_ref()),
                &frames,
                &opts,
                GpuTileConfig {
                    max_tile_edge: Some(48),
                    ..GpuTileConfig::default()
                },
                &budget,
            )
            .unwrap();
            assert!(tx * ty >= 4, "expected >=4 tiles, got {tx}x{ty}");
            assert_eq!(
                gpu_u.stats.frame_shifts_f32, cpu.stats.frame_shifts_f32,
                "{pattern:?} sub={subpixel} shifts"
            );
            let cpu_max = gpu_u
                .samples
                .iter()
                .zip(cpu.samples.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let seam_max = gpu_t
                .samples
                .iter()
                .zip(gpu_u.samples.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "BURST {pattern:?} sub={subpixel}: shifts={:?} cpu_max={cpu_max:.3e} seam_max={seam_max:.3e} tiles={tx}x{ty}",
                gpu_u.stats.frame_shifts_f32
            );
            assert!(
                seam_max <= 1.0e-5,
                "{pattern:?} sub={subpixel}: seam_max={seam_max}"
            );
            assert!(
                cpu_max <= 2.0e-4,
                "{pattern:?} sub={subpixel}: cpu_max={cpu_max}"
            );
        }

        // NaN/Inf safety + ResourceBudget check.
        let mut f0 = vec![0.4f32; 32 * 32];
        let mut f1 = vec![0.2f32; 32 * 32];
        f0[0] = f32::NAN;
        f0[5] = f32::INFINITY;
        f0[9] = f32::NEG_INFINITY;
        f1[1] = f32::NAN;
        f1[5] = 0.7;
        f1[12] = f32::INFINITY;
        let frames = [
            BurstFrameF32 {
                samples: &f0,
                exposure_ev: 0.0,
                clip_level: 1.0,
            },
            BurstFrameF32 {
                samples: &f1,
                exposure_ev: -1.0,
                clip_level: 1.0,
            },
        ];
        let opts = BurstMergeOptions {
            max_align_shift: 2,
            subpixel_align: true,
            ..BurstMergeOptions::default()
        };
        let (out, _) = libimg::merge_raw_burst_f32_wgpu(
            &gpu,
            (32, 32),
            (CfaPattern::Rggb, None),
            &frames,
            &opts,
            &budget,
        )
        .unwrap();
        assert!(out.samples.iter().all(|v| v.is_finite()));

        let tiny = ResourceBudget {
            max_live_bytes: 512,
            ..ResourceBudget::default()
        };
        assert_eq!(
            libimg::merge_raw_burst_f32_wgpu(
                &gpu,
                (32, 32),
                (CfaPattern::Rggb, None),
                &frames,
                &opts,
                &tiny,
            )
            .unwrap_err()
            .kind(),
            Some(BudgetKind::LiveBytes)
        );
    }
}
