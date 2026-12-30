//! M22 Wave 2/4 integration tests for `libimg-agent`:
//! - Unified zero-pixel `probe` (`--exif`, `--icc`, `--xmp`, `--previews`)
//! - Token-minimal `--agent` / `LIBIMG_AGENT=1` NDJSON manifest streaming,
//!   zero-mosaic-read proof on a 45 MP synthetic DNG, burst/bracket clustering,
//!   deterministic path order, and MCP `probe` extensions
//! - Single-decode multi-branch `srcset` export DAG (`libimg.dag@v1` `sinks` &
//!   `srcset`), `sRGB` / `DisplayP3` / `UltraHDR` (`jpeg`/`avif`/`jxl`),
//!   `MetadataPolicy` redaction, deterministic JSON/NDJSON manifests, and CLI

use std::io::Cursor;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use libimg_agent::{
    AGENT_PROBE_SCHEMA_VERSION, AgentContext, AgentProbeOptions, AgentProbeRecord,
    DAG_SCHEMA_VERSION, DagDocument, DagExportSink, DagMetadataPolicy, DagSrcsetSpec,
    EXPORT_MANIFEST_SCHEMA_VERSION, ExportColorSpace, ExportManifest, ExportManifestEntry,
    MAX_EXPORT_BRANCHES, ProbeOptions, cluster_agent_records, dry_run, export_srcset_path,
    probe_agent_paths, probe_agent_source, probe_bytes_with_options, probe_source_with_options,
    run_dag_path, run_dag_source, run_mcp_stdio, stream_agent_probe_paths,
};
use libimg_codec::{
    CodecFormat, DecodedImage, JpegEncodeOptions, MetadataProbeOptions, encode_format,
    encode_format_with_policy_and_xmp, encode_jpeg_with_budget, probe_container_metadata_bytes,
};
use libimg_core::{
    AlphaMode, Cicp, ColorInfo, DecodeCapabilities, ImageSpec, ImgError, ImgResult, MetadataPolicy,
    Orientation, PixelFormat, Primaries, ResourceBudget, TransferFn,
};
use libimg_io::{ByteSource, MeteredSource, SliceSource};
use libimg_ops::MAX_CLUSTER_HASHES;
use libimg_ops::icc::ColorProfile;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

fn libimg_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_img"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

/// Virtual `ByteSource` with a real header/preview prefix followed by a huge
/// forbidden raw-mosaic tail starting at `mosaic_offset`.
struct GuardedDngSource {
    head: Vec<u8>,
    mosaic_offset: u64,
    total_len: u64,
    mosaic_hits: AtomicU64,
}

impl ByteSource for GuardedDngSource {
    fn len(&self) -> Option<u64> {
        Some(self.total_len)
    }
    fn is_seekable(&self) -> bool {
        true
    }
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if offset >= self.total_len || dst.is_empty() {
            return Ok(0);
        }
        let n = usize::try_from((self.total_len - offset).min(dst.len() as u64)).unwrap();
        if offset + n as u64 > self.mosaic_offset {
            self.mosaic_hits.fetch_add(1, Ordering::Relaxed);
            return Err(ImgError::malformed(
                "forbidden read into 45 MP RAW mosaic",
                Some(offset),
            ));
        }
        dst[..n].fill(0);
        if (offset as usize) < self.head.len() {
            let s = offset as usize;
            let copy = (self.head.len() - s).min(n);
            dst[..copy].copy_from_slice(&self.head[s..s + copy]);
        }
        Ok(n)
    }
}

struct TiffEntry {
    tag: u16,
    ty: u16,
    count: u32,
    data: Vec<u8>,
}

fn write_le_ifd(buf: &mut Vec<u8>, mut entries: Vec<TiffEntry>) -> u32 {
    entries.sort_by_key(|e| e.tag);
    let start = buf.len() as u32;
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    let table = buf.len();
    buf.resize(table + entries.len() * 12 + 4, 0);
    for (i, e) in entries.iter().enumerate() {
        let ep = table + i * 12;
        buf[ep..ep + 2].copy_from_slice(&e.tag.to_le_bytes());
        buf[ep + 2..ep + 4].copy_from_slice(&e.ty.to_le_bytes());
        buf[ep + 4..ep + 8].copy_from_slice(&e.count.to_le_bytes());
        if e.data.len() <= 4 {
            buf[ep + 8..ep + 8 + e.data.len()].copy_from_slice(&e.data);
        } else {
            let off = buf.len() as u32;
            buf.extend_from_slice(&e.data);
            if buf.len() % 2 == 1 {
                buf.push(0);
            }
            buf[ep + 8..ep + 12].copy_from_slice(&off.to_le_bytes());
        }
    }
    start
}

fn ascii_entry(tag: u16, s: &str) -> TiffEntry {
    let mut data = s.as_bytes().to_vec();
    data.push(0);
    TiffEntry {
        tag,
        ty: 2,
        count: data.len() as u32,
        data,
    }
}

fn rat_le(n: u32, d: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(8);
    v.extend_from_slice(&n.to_le_bytes());
    v.extend_from_slice(&d.to_le_bytes());
    v
}

fn srat_le(n: i32, d: i32) -> Vec<u8> {
    let mut v = Vec::with_capacity(8);
    v.extend_from_slice(&n.to_le_bytes());
    v.extend_from_slice(&d.to_le_bytes());
    v
}

fn build_exif(time: &str, subsec: &str, serial: &str, bias_num: i32, shutter_den: u32) -> Vec<u8> {
    let mut buf = vec![b'I', b'I', 42, 0, 0, 0, 0, 0];
    let exif_off = write_le_ifd(
        &mut buf,
        vec![
            TiffEntry {
                tag: 0x829A,
                ty: 5,
                count: 1,
                data: rat_le(1, shutter_den),
            },
            TiffEntry {
                tag: 0x829D,
                ty: 5,
                count: 1,
                data: rat_le(40, 10),
            },
            TiffEntry {
                tag: 0x8827,
                ty: 3,
                count: 1,
                data: 200u16.to_le_bytes().to_vec(),
            },
            ascii_entry(0x9003, time),
            ascii_entry(0x9011, "+00:00"),
            TiffEntry {
                tag: 0x9204,
                ty: 10,
                count: 1,
                data: srat_le(bias_num, 1),
            },
            ascii_entry(0x9291, subsec),
            ascii_entry(0xA431, serial),
            ascii_entry(0xA434, "35mm f/1.8"),
        ],
    );
    let mut lat = Vec::new();
    lat.extend(rat_le(37, 1));
    lat.extend(rat_le(45, 1));
    lat.extend(rat_le(0, 1));
    let mut lon = Vec::new();
    lon.extend(rat_le(122, 1));
    lon.extend(rat_le(30, 1));
    lon.extend(rat_le(0, 1));
    let gps_off = write_le_ifd(
        &mut buf,
        vec![
            ascii_entry(0x0001, "N"),
            TiffEntry {
                tag: 0x0002,
                ty: 5,
                count: 3,
                data: lat,
            },
            ascii_entry(0x0003, "W"),
            TiffEntry {
                tag: 0x0004,
                ty: 5,
                count: 3,
                data: lon,
            },
        ],
    );
    let ifd0_off = write_le_ifd(
        &mut buf,
        vec![
            ascii_entry(0x010F, "TestCam"),
            ascii_entry(0x0110, "Pro 45"),
            TiffEntry {
                tag: 0x0112,
                ty: 3,
                count: 1,
                data: 1u16.to_le_bytes().to_vec(),
            },
            ascii_entry(0x8298, "Copyright 2026 Mudroom"),
            TiffEntry {
                tag: 0x8769,
                ty: 4,
                count: 1,
                data: exif_off.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x8825,
                ty: 4,
                count: 1,
                data: gps_off.to_le_bytes().to_vec(),
            },
        ],
    );
    buf[4..8].copy_from_slice(&ifd0_off.to_le_bytes());
    buf
}

fn make_pattern_rgb(w: u32, h: u32, pattern: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let (r, g, b) = if pattern == 0 {
                let block = if (x / 16 + y / 16).is_multiple_of(2) {
                    40.0
                } else {
                    0.0
                };
                (
                    (fx * 180.0 + block).clamp(0.0, 255.0) as u8,
                    (fy * 160.0 + 30.0).clamp(0.0, 255.0) as u8,
                    ((1.0 - fx) * 140.0 + 40.0).clamp(0.0, 255.0) as u8,
                )
            } else {
                let v = if ((x * 5 / w) + (y * 3 / h)).is_multiple_of(2) {
                    220
                } else {
                    30
                };
                (v, 255 - v, (fy * 200.0) as u8)
            };
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

fn make_jpeg(w: u32, h: u32, pattern: u8, exif: Option<Vec<u8>>) -> Vec<u8> {
    let budget = ResourceBudget::default();
    let mut spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    spec.exif = exif.map(Arc::from);
    let px = make_pattern_rgb(w, h, pattern);
    encode_jpeg_with_budget(&spec, &px, JpegEncodeOptions::default(), None, &budget).unwrap()
}

/// Build a synthetic 45 MP (`8192x5464`, ~89.5 MiB) DNG whose raw mosaic strip
/// lives at `mosaic_offset = 128 KiB` (well past the 64 KiB header window and
/// optional embedded JPEG preview).
fn build_45mp_dng(with_preview: bool) -> GuardedDngSource {
    let raw_w: u32 = 8192;
    let raw_h: u32 = 5464;
    let mosaic_offset: u64 = 128 * 1024;
    let mosaic_bytes: u32 = raw_w * raw_h * 2; // 89,522,176 bytes

    let mut head = vec![b'I', b'I', 42, 0, 0, 0, 0, 0];
    let exif_off = write_le_ifd(
        &mut head,
        vec![
            TiffEntry {
                tag: 0x829A,
                ty: 5,
                count: 1,
                data: rat_le(1, 500),
            },
            TiffEntry {
                tag: 0x829D,
                ty: 5,
                count: 1,
                data: rat_le(28, 10),
            },
            TiffEntry {
                tag: 0x8827,
                ty: 3,
                count: 1,
                data: 100u16.to_le_bytes().to_vec(),
            },
            ascii_entry(0x9003, "2026:12:28 12:00:00"),
        ],
    );

    let mut ifd0 = vec![
        ascii_entry(0x010F, "TestCam"),
        ascii_entry(0x0110, "DNG-45MP"),
        TiffEntry {
            tag: 0x0112,
            ty: 3,
            count: 1,
            data: 1u16.to_le_bytes().to_vec(),
        },
        TiffEntry {
            tag: 0x8769,
            ty: 4,
            count: 1,
            data: exif_off.to_le_bytes().to_vec(),
        },
        // DNGVersion 1.4.0.0
        TiffEntry {
            tag: 0xC612,
            ty: 1,
            count: 4,
            data: vec![1, 4, 0, 0],
        },
    ];

    if with_preview {
        let preview_jpg = make_jpeg(320, 240, 0, None);
        let prev_off = head.len() as u32;
        head.extend_from_slice(&preview_jpg);
        if head.len() % 2 == 1 {
            head.push(0);
        }
        // Raw 45 MP CFA SubIFD pointing strictly at `mosaic_offset`.
        let raw_sub = write_le_ifd(
            &mut head,
            vec![
                TiffEntry {
                    tag: 0x00FE,
                    ty: 4,
                    count: 1,
                    data: 0u32.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0100,
                    ty: 4,
                    count: 1,
                    data: raw_w.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0101,
                    ty: 4,
                    count: 1,
                    data: raw_h.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0102,
                    ty: 3,
                    count: 1,
                    data: 16u16.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0103,
                    ty: 3,
                    count: 1,
                    data: 1u16.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0106,
                    ty: 3,
                    count: 1,
                    data: 32803u16.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0111,
                    ty: 4,
                    count: 1,
                    data: (mosaic_offset as u32).to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0115,
                    ty: 3,
                    count: 1,
                    data: 1u16.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0116,
                    ty: 4,
                    count: 1,
                    data: raw_h.to_le_bytes().to_vec(),
                },
                TiffEntry {
                    tag: 0x0117,
                    ty: 4,
                    count: 1,
                    data: mosaic_bytes.to_le_bytes().to_vec(),
                },
            ],
        );
        // IFD0 holds the embedded JPEG preview (NewSubfileType = 1, JPEGInterchangeFormat).
        ifd0.extend([
            TiffEntry {
                tag: 0x00FE,
                ty: 4,
                count: 1,
                data: 1u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0100,
                ty: 4,
                count: 1,
                data: 320u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0101,
                ty: 4,
                count: 1,
                data: 240u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0103,
                ty: 3,
                count: 1,
                data: 6u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x014A,
                ty: 4,
                count: 1,
                data: raw_sub.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0201,
                ty: 4,
                count: 1,
                data: prev_off.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0202,
                ty: 4,
                count: 1,
                data: (preview_jpg.len() as u32).to_le_bytes().to_vec(),
            },
        ]);
    } else {
        // Primary 45 MP CFA directly in IFD0, no embedded preview.
        ifd0.extend([
            TiffEntry {
                tag: 0x00FE,
                ty: 4,
                count: 1,
                data: 0u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0100,
                ty: 4,
                count: 1,
                data: raw_w.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0101,
                ty: 4,
                count: 1,
                data: raw_h.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0102,
                ty: 3,
                count: 1,
                data: 16u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0103,
                ty: 3,
                count: 1,
                data: 1u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0106,
                ty: 3,
                count: 1,
                data: 32803u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0111,
                ty: 4,
                count: 1,
                data: (mosaic_offset as u32).to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0115,
                ty: 3,
                count: 1,
                data: 1u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0116,
                ty: 4,
                count: 1,
                data: raw_h.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0117,
                ty: 4,
                count: 1,
                data: mosaic_bytes.to_le_bytes().to_vec(),
            },
        ]);
    }
    let ifd0_off = write_le_ifd(&mut head, ifd0);
    head[4..8].copy_from_slice(&ifd0_off.to_le_bytes());
    assert!((head.len() as u64) < 64 * 1024);

    GuardedDngSource {
        head,
        mosaic_offset,
        total_len: mosaic_offset + u64::from(mosaic_bytes),
        mosaic_hits: AtomicU64::new(0),
    }
}

#[test]
fn probe_45mp_dng_never_touches_raw_mosaic_and_omits_default_fields() {
    let budget = ResourceBudget {
        max_bytes_read: 512 * 1024, // far smaller than the 89.5 MiB DNG!
        max_pixels: 64_000_000,
        max_live_bytes: 512 * 1024 * 1024,
        max_total_bytes: 1024 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    let ctx = AgentContext::new(ResourceBudget::default())
        .unwrap()
        .with_budget(budget)
        .unwrap();

    // Default ProbeOptions omits optional metadata keys.
    let jpg = make_jpeg(
        64,
        64,
        0,
        Some(build_exif("2026:12:28 10:00:00", "0", "SN1", 0, 250)),
    );
    let plain = probe_bytes_with_options(&jpg, ProbeOptions::default(), &ctx).unwrap();
    let plain_val = serde_json::to_value(&plain).unwrap();
    for k in ["exif", "icc", "xmp", "previews"] {
        assert!(
            plain_val.get(k).is_none(),
            "unexpected key {k} in default probe"
        );
    }

    // 45 MP DNG WITH embedded JPEG preview.
    let dng = build_45mp_dng(true);
    let rep = probe_source_with_options(
        &dng,
        ProbeOptions {
            exif: true,
            icc: true,
            xmp: true,
            previews: true,
        },
        &ctx,
    )
    .unwrap();
    assert_eq!(dng.mosaic_hits.load(Ordering::Relaxed), 0);
    assert_eq!(
        rep.exif.as_ref().unwrap().model.as_deref(),
        Some("DNG-45MP")
    );
    let previews = rep.previews.as_ref().unwrap();
    assert_eq!(previews.len(), 1);
    assert_eq!(previews[0].kind, "jpeg");
    assert_eq!(previews[0].width, Some(320));
    assert_eq!(previews[0].height, Some(240));

    let rec = probe_agent_source(0, "shot.dng", &dng, &AgentProbeOptions::default(), &ctx);
    assert!(rec.ok, "agent probe failed: {:?}", rec.error);
    assert_eq!(rec.v, AGENT_PROBE_SCHEMA_VERSION);
    assert_eq!(dng.mosaic_hits.load(Ordering::Relaxed), 0);
    assert_eq!(rec.cull_source.as_deref(), Some("embedded_preview_jpeg"));
    assert!(rec.cull.is_some());
    assert_eq!(rec.phash.as_ref().unwrap().len(), 16);
    assert_eq!(rec.dhash.as_ref().unwrap().len(), 16);
    assert!(rec.ev.is_some());
    assert!(rec.bytes_read.unwrap() < 256 * 1024);

    // 45 MP DNG WITHOUT embedded preview: skips cull without touching mosaic.
    let dng_no_prev = build_45mp_dng(false);
    let rec2 = probe_agent_source(
        1,
        "bare.dng",
        &dng_no_prev,
        &AgentProbeOptions::default(),
        &ctx,
    );
    assert!(rec2.ok, "bare dng failed: {:?}", rec2.error);
    assert_eq!(dng_no_prev.mosaic_hits.load(Ordering::Relaxed), 0);
    assert!(rec2.cull.is_none());
    assert!(
        matches!(
            rec2.cull_skipped.as_deref(),
            Some("no_embedded_preview" | "exceeds_proxy_pixel_cap")
        ),
        "got {:?}",
        rec2.cull_skipped
    );

    // 1024x768 JPEG uses DCT shrink-on-load (`jpeg_scaled`) down to <= 256 px.
    let big_jpg = make_jpeg(1024, 768, 0, None);
    let jrec = probe_agent_source(
        2,
        "big.jpg",
        &SliceSource::new(&big_jpg),
        &AgentProbeOptions::default(),
        &ctx,
    );
    assert!(jrec.ok, "{:?}", jrec.error);
    assert_eq!(jrec.cull_source.as_deref(), Some("jpeg_scaled"));
    assert_eq!(jrec.cull.unwrap().proxy_w, 256);
}

#[test]
fn agent_probe_ndjson_clustering_cli_env_and_mcp() {
    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::new(ResourceBudget::default()).unwrap();

    // Burst of 3 identical-scene frames (same EV, within 1s, camera SN-A).
    let b1 = dir.path().join("01_burst_a.jpg");
    let b2 = dir.path().join("02_burst_b.jpg");
    let b3 = dir.path().join("03_burst_c.jpg");
    std::fs::write(
        &b1,
        make_jpeg(
            128,
            96,
            0,
            Some(build_exif("2026:12:28 10:00:00", "100", "SN-A", 0, 250)),
        ),
    )
    .unwrap();
    std::fs::write(
        &b2,
        make_jpeg(
            128,
            96,
            0,
            Some(build_exif("2026:12:28 10:00:00", "500", "SN-A", 0, 250)),
        ),
    )
    .unwrap();
    std::fs::write(
        &b3,
        make_jpeg(
            128,
            96,
            0,
            Some(build_exif("2026:12:28 10:00:01", "000", "SN-A", 0, 250)),
        ),
    )
    .unwrap();

    // Exposure bracket of 3 frames (pattern 1, -1/0/+1 EV, within 1s, SN-A).
    let k1 = dir.path().join("04_brk_m1.jpg");
    let k2 = dir.path().join("05_brk_0.jpg");
    let k3 = dir.path().join("06_brk_p1.jpg");
    std::fs::write(
        &k1,
        make_jpeg(
            128,
            96,
            1,
            Some(build_exif("2026:12:28 10:05:00", "0", "SN-A", -1, 500)),
        ),
    )
    .unwrap();
    std::fs::write(
        &k2,
        make_jpeg(
            128,
            96,
            1,
            Some(build_exif("2026:12:28 10:05:01", "0", "SN-A", 0, 250)),
        ),
    )
    .unwrap();
    std::fs::write(
        &k3,
        make_jpeg(
            128,
            96,
            1,
            Some(build_exif("2026:12:28 10:05:02", "0", "SN-A", 1, 125)),
        ),
    )
    .unwrap();

    // Same scene 60s later -> singleton; same scene & time, different serial -> singleton.
    let late = dir.path().join("07_late.jpg");
    let other_cam = dir.path().join("08_other_cam.jpg");
    std::fs::write(
        &late,
        make_jpeg(
            128,
            96,
            0,
            Some(build_exif("2026:12:28 10:01:30", "0", "SN-A", 0, 250)),
        ),
    )
    .unwrap();
    std::fs::write(
        &other_cam,
        make_jpeg(
            128,
            96,
            0,
            Some(build_exif("2026:12:28 10:00:00", "200", "SN-B", 0, 250)),
        ),
    )
    .unwrap();

    // Missing file + oversized (for budget-remediation check).
    let missing = dir.path().join("09_missing.jpg");

    // Pass in scrambled order -> must emit deterministic lexicographical order.
    let scrambled = vec![
        missing.clone(),
        k2.clone(),
        b3.clone(),
        late.clone(),
        b1.clone(),
        other_cam.clone(),
        k3.clone(),
        b2.clone(),
        k1.clone(),
    ];
    let recs = probe_agent_paths(&scrambled, &AgentProbeOptions::default(), &ctx).unwrap();
    assert_eq!(recs.len(), 9);
    assert!(recs[0].path.ends_with("01_burst_a.jpg"));
    assert!(recs[8].path.ends_with("09_missing.jpg"));
    assert_eq!(recs[0].burst_id.as_deref(), Some("b0000"));
    assert_eq!(recs[1].burst_id.as_deref(), Some("b0000"));
    assert_eq!(recs[2].burst_id.as_deref(), Some("b0000"));
    assert!(recs[0].bracket_id.is_none());
    assert_eq!(recs[3].burst_id.as_deref(), Some("b0001"));
    assert_eq!(recs[4].burst_id.as_deref(), Some("b0001"));
    assert_eq!(recs[5].burst_id.as_deref(), Some("b0001"));
    assert_eq!(recs[3].bracket_id.as_deref(), Some("br0000"));
    assert_eq!(recs[4].bracket_id.as_deref(), Some("br0000"));
    assert_eq!(recs[5].bracket_id.as_deref(), Some("br0000"));
    assert!(recs[6].burst_id.is_none());
    assert!(recs[7].burst_id.is_none());
    assert!(!recs[8].ok && recs[8].error.is_some());

    // Stream with --no-cluster and budget violation -> remediation preserved.
    let narrow_ctx = ctx
        .with_budget(ResourceBudget {
            max_width: 64,
            ..ResourceBudget::default()
        })
        .unwrap();
    let mut ndjson_buf = Vec::new();
    let failed = stream_agent_probe_paths(
        std::slice::from_ref(&b1),
        &AgentProbeOptions {
            cluster: false,
            ..Default::default()
        },
        &narrow_ctx,
        &mut ndjson_buf,
    )
    .unwrap();
    assert_eq!(failed, 1);
    let err_rec: AgentProbeRecord = serde_json::from_slice(&ndjson_buf).unwrap();
    assert!(!err_rec.ok);
    assert!(err_rec.error.unwrap().remediation.is_some());

    // CLI `--agent` == `IMG_AGENT=1` == `LIBIMG_AGENT=1`, compact single-line NDJSON, zero ANSI.
    let out_flag = Command::new(libimg_bin())
        .env_remove("IMG_AGENT")
        .env_remove("LIBIMG_AGENT")
        .args(["probe", "--agent"])
        .args([&b2, &b1])
        .output()
        .unwrap();
    assert!(
        out_flag.status.success(),
        "{}",
        String::from_utf8_lossy(&out_flag.stderr)
    );
    let out_env = Command::new(libimg_bin())
        .env_remove("IMG_AGENT")
        .env("LIBIMG_AGENT", "1")
        .arg("probe")
        .args([&b1, &b2])
        .output()
        .unwrap();
    assert!(out_env.status.success());
    assert_eq!(out_flag.stdout, out_env.stdout);
    let out_img_env = Command::new(libimg_bin())
        .env("IMG_AGENT", "1")
        .env_remove("LIBIMG_AGENT")
        .arg("probe")
        .args([&b1, &b2])
        .output()
        .unwrap();
    assert!(out_img_env.status.success());
    assert_eq!(out_flag.stdout, out_img_env.stdout);
    assert!(!out_flag.stdout.contains(&0x1b));
    let lines: Vec<&str> = std::str::from_utf8(&out_flag.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(lines.len(), 2);
    let r0: AgentProbeRecord = serde_json::from_str(lines[0]).unwrap();
    assert!(r0.path.ends_with("01_burst_a.jpg"));
    assert_eq!(r0.burst_id.as_deref(), Some("b0000"));

    // `--format human` overrides `LIBIMG_AGENT=1` (and stays ANSI-free).
    let out_human = Command::new(libimg_bin())
        .env_remove("IMG_AGENT")
        .env("LIBIMG_AGENT", "1")
        .args(["--format", "human", "probe"])
        .arg(&b1)
        .output()
        .unwrap();
    assert!(out_human.status.success());
    let human_text = String::from_utf8_lossy(&out_human.stdout);
    assert!(!out_human.stdout.contains(&0x1b));
    assert!(
        human_text.contains("Format") && human_text.contains("jpeg"),
        "{human_text}"
    );

    // CLI `probe --exif --icc --xmp` compact JSON.
    let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="5"/></rdf:RDF></x:xmpmeta>"#;
    let mut spec = ImageSpec::new(16, 16, PixelFormat::RGB8).unwrap();
    spec.color = ColorProfile::display_p3()
        .to_color_info(AlphaMode::Opaque, ctx.budget())
        .unwrap();
    spec.exif = Some(Arc::from(build_exif(
        "2026:12:28 11:00:00",
        "0",
        "SN-X",
        0,
        100,
    )));
    let img =
        DecodedImage::new(spec, DecodeCapabilities::default(), vec![90u8; 16 * 16 * 3]).unwrap();
    let rich_path = dir.path().join("rich.jpg");
    std::fs::write(
        &rich_path,
        encode_format_with_policy_and_xmp(
            &img,
            Some(xmp),
            CodecFormat::Jpeg,
            MetadataPolicy::KeepAll,
            ctx.budget(),
        )
        .unwrap(),
    )
    .unwrap();
    let out_meta = Command::new(libimg_bin())
        .env_remove("IMG_AGENT")
        .env_remove("LIBIMG_AGENT")
        .args(["--json", "probe", "--exif", "--icc", "--xmp"])
        .arg(&rich_path)
        .output()
        .unwrap();
    assert!(out_meta.status.success());
    let mv: Value = serde_json::from_slice(&out_meta.stdout).unwrap();
    assert_eq!(mv["exif"]["serial_number"], "SN-X");
    assert_eq!(mv["icc"]["primaries"], "display_p3");
    assert_eq!(mv["xmp"]["rating"], 5);

    // MCP `probe` with `agent: true` and `> 512` path cap.
    let req_ok = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": "probe", "arguments": {
            "path": b2.display().to_string(),
            "extra_paths": [b1.display().to_string()],
            "agent": true
        }}
    });
    let too_many: Vec<String> = vec![b1.display().to_string(); 512];
    let req_cap = json!({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": { "name": "probe", "arguments": {
            "path": b1.display().to_string(),
            "extra_paths": too_many,
            "agent": true,
            "no_cluster": true
        }}
    });
    let input = format!("{req_ok}\n{req_cap}\n");
    let mut mcp_out = Vec::new();
    run_mcp_stdio(&ctx, Cursor::new(input.as_bytes()), &mut mcp_out).unwrap();
    let resp_lines: Vec<Value> = std::str::from_utf8(&mcp_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(resp_lines[0]["result"]["isError"], false);
    assert_eq!(resp_lines[1]["result"]["isError"], true);

    // `MAX_CLUSTER_HASHES` guard.
    let mut stub = recs[8].clone();
    stub.error = None;
    let mut over = vec![stub; MAX_CLUSTER_HASHES + 1];
    assert!(cluster_agent_records(&mut over, &AgentProbeOptions::default()).is_err());
}

#[test]
fn srcset_export_single_decode_deterministic_manifest_and_policy() {
    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::new(ResourceBudget::default()).unwrap();

    // 128x96 source JPEG with GPS, serial, and copyright.
    let exif = build_exif("2026:12:28 15:00:00", "0", "SECRET-SERIAL-42", 0, 250);
    let mut spec = ImageSpec::new(128, 96, PixelFormat::RGB8).unwrap();
    spec.exif = Some(Arc::from(exif));
    spec.orientation = Some(Orientation::Normal);
    let src_jpg = encode_jpeg_with_budget(
        &spec,
        &make_pattern_rgb(128, 96, 0),
        JpegEncodeOptions::default(),
        None,
        ctx.budget(),
    )
    .unwrap();
    let src_path = dir.path().join("hero.jpg");
    std::fs::write(&src_path, &src_jpg).unwrap();

    // Compare single-branch vs 16-branch (widths [64, 128, 256, 512] clamp &
    // dedup to [64, 128] x 4 formats x 2 color spaces = 16 outputs) I/O reads.
    let one_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: vec![DagExportSink {
            format: Some("jpeg".to_owned()),
            ..Default::default()
        }],
        srcset: None,
    };
    let m1 = MeteredSource::new(SliceSource::new(&src_jpg));
    let r1 = run_dag_source(&one_dag, &m1, Some(&src_path), None, None, &ctx).unwrap();

    let out_dir = dir.path().join("out");
    let srcset_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: Vec::new(),
        srcset: Some(DagSrcsetSpec {
            from: None,
            out_dir: Some(out_dir.display().to_string()),
            stem: None,
            widths: vec![512, 64, 256, 128, 64],
            formats: vec!["jxl".into(), "avif".into(), "webp".into(), "jpeg".into()],
            color_spaces: vec![ExportColorSpace::DisplayP3, ExportColorSpace::Srgb],
            metadata_policy: DagMetadataPolicy::WebSafe,
            embed_icc: None,
            allow_upscale: false,
            multichannel_gain_map: false,
        }),
    };

    // Zero-pixel dry_run reports all 16 clamped/deduped outputs.
    let plan = dry_run(&srcset_dag, Some(&SliceSource::new(&src_jpg)), &ctx).unwrap();
    assert!(plan.verdict.is_pass());
    assert_eq!(plan.export_outputs.len(), 16);

    let m16 = MeteredSource::new(SliceSource::new(&src_jpg));
    let r16 = run_dag_source(&srcset_dag, &m16, Some(&src_path), None, None, &ctx).unwrap();
    assert_eq!(r16.io_snapshot.bytes_read, r1.io_snapshot.bytes_read);
    assert_eq!(
        m16.meter().snapshot().bytes_read,
        m1.meter().snapshot().bytes_read,
        "16-branch export must read source identically to 1-branch export"
    );

    let manifest = r16.manifest.unwrap();
    assert_eq!(manifest.schema_version, EXPORT_MANIFEST_SCHEMA_VERSION);
    assert_eq!(manifest.decode_count, 1);
    assert_eq!(manifest.outputs.len(), 16);

    let mut sum = 0u64;
    let dump_dir = std::env::var_os("LIBIMG_TEST_W2_DUMP_DIR").map(PathBuf::from);
    if let Some(ref d) = dump_dir {
        std::fs::create_dir_all(d).unwrap();
    }
    for entry in &manifest.outputs {
        let p = PathBuf::from(entry.path.as_ref().unwrap());
        let data = std::fs::read(&p).unwrap();
        assert_eq!(data.len(), entry.bytes);
        assert_eq!(sha256_hex(&data), entry.sha256);
        assert!(matches!((entry.width, entry.height), (64, 48) | (128, 96)));
        assert!(!entry.has_gain_map);
        let dec = ctx.img().decode_bytes(&data).unwrap();
        assert_eq!(
            (dec.spec.width, dec.spec.height),
            (entry.width, entry.height)
        );
        // WebSafe: GPS & serial stripped, copyright kept (no raw serial substring).
        assert!(
            !data
                .windows(b"SECRET-SERIAL-42".len())
                .any(|w| w == b"SECRET-SERIAL-42"),
            "serial leaked in {}",
            entry.id
        );
        let cm = probe_container_metadata_bytes(
            &data,
            MetadataProbeOptions {
                exif: true,
                icc: true,
                xmp: false,
            },
            ctx.budget(),
        )
        .unwrap();
        if let Some(ex) = cm.exif {
            assert!(ex.gps.is_none(), "GPS leaked in {}", entry.id);
            assert!(ex.serial_number.is_none(), "serial leaked in {}", entry.id);
        }
        if entry.format == "jpeg" {
            assert!(
                data.windows(b"Copyright 2026 Mudroom".len())
                    .any(|w| w == b"Copyright 2026 Mudroom")
            );
        }
        if let (Some(d), Some(name)) = (&dump_dir, &entry.name)
            && entry.width == 64
        {
            std::fs::write(d.join(name), &data).unwrap();
        }
        sum += entry.bytes as u64;
    }
    assert_eq!(manifest.total_bytes, sum);

    // Determinism across repeated run + NDJSON round-trip.
    let manifest2 =
        export_srcset_path(&src_path, srcset_dag.srcset.clone().unwrap(), &ctx).unwrap();
    assert_eq!(
        serde_json::to_string(&manifest).unwrap(),
        serde_json::to_string(&manifest2).unwrap()
    );
    let ndjson = manifest.to_ndjson().unwrap();
    let parsed_entries: Vec<ExportManifestEntry> = ndjson
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(parsed_entries, manifest.outputs);

    // KeepAll vs StripAllExceptColor on explicit sinks.
    let keep_p = dir.path().join("keep.jpg");
    let strip_p = dir.path().join("strip.jpg");
    let pol_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: vec![
            DagExportSink {
                id: Some("keep".into()),
                path: Some(keep_p.display().to_string()),
                color_space: Some(ExportColorSpace::DisplayP3),
                metadata_policy: Some(DagMetadataPolicy::KeepAll),
                ..Default::default()
            },
            DagExportSink {
                id: Some("strip".into()),
                path: Some(strip_p.display().to_string()),
                color_space: Some(ExportColorSpace::DisplayP3),
                metadata_policy: Some(DagMetadataPolicy::StripAllExceptColor),
                ..Default::default()
            },
        ],
        srcset: None,
    };
    run_dag_path(&pol_dag, Some(&src_path), None, None, &ctx).unwrap();
    let keep_cm = probe_container_metadata_bytes(
        &std::fs::read(&keep_p).unwrap(),
        MetadataProbeOptions {
            exif: true,
            icc: true,
            xmp: false,
        },
        ctx.budget(),
    )
    .unwrap();
    assert!(keep_cm.exif.as_ref().unwrap().gps.is_some());
    assert_eq!(
        keep_cm.exif.unwrap().serial_number.as_deref(),
        Some("SECRET-SERIAL-42")
    );
    let strip_cm = probe_container_metadata_bytes(
        &std::fs::read(&strip_p).unwrap(),
        MetadataProbeOptions {
            exif: true,
            icc: true,
            xmp: false,
        },
        ctx.budget(),
    )
    .unwrap();
    assert!(strip_cm.exif.is_none());
    assert!(strip_cm.icc_profile.is_some());

    // CLI `libimg export --ndjson --manifest`.
    let cli_out = dir.path().join("cli_out");
    let cli_man = dir.path().join("manifest.ndjson");
    let res = Command::new(libimg_bin())
        .args([
            "export",
            "--widths",
            "32,64",
            "--formats",
            "jpeg,webp",
            "--color-spaces",
            "srgb",
            "--ndjson",
            "--out-dir",
        ])
        .arg(&cli_out)
        .arg("--manifest")
        .arg(&cli_man)
        .arg(&src_path)
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert_eq!(res.stdout, std::fs::read(&cli_man).unwrap());
    assert_eq!(std::str::from_utf8(&res.stdout).unwrap().lines().count(), 4);
}

#[test]
fn srcset_export_ultrahdr_multiterminal_and_validation_errors() {
    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::new(ResourceBudget::default()).unwrap();

    // 1. Linear HDR F32 EXR -> UltraHDR JPEG, AVIF, JXL (+ UltraHDR P3 JPEG).
    let (w, h) = (64u32, 48u32);
    let mut hdr_px = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = if x >= w / 2 {
                3.5
            } else {
                0.2 + 0.5 * (y as f32 / h as f32)
            };
            hdr_px.push([v, v * 0.8, v * 0.6, 1.0]);
        }
    }
    let mut hdr_spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();
    hdr_spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: Some(Cicp {
            color_primaries: 1,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: None,
    };
    let hdr_img =
        DecodedImage::from_rgba_f32(hdr_spec, DecodeCapabilities::default(), &hdr_px).unwrap();
    let exr_bytes = encode_format(&hdr_img, CodecFormat::Exr).unwrap();
    let exr_path = dir.path().join("hdr.exr");
    std::fs::write(&exr_path, &exr_bytes).unwrap();

    let uhdr_dir = dir.path().join("uhdr");
    let uhdr_manifest = export_srcset_path(
        &exr_path,
        DagSrcsetSpec {
            from: None,
            out_dir: Some(uhdr_dir.display().to_string()),
            stem: Some("sun".into()),
            widths: vec![32, 64],
            formats: vec!["jpeg".into(), "avif".into(), "jxl".into()],
            color_spaces: vec![ExportColorSpace::UltraHdr],
            metadata_policy: DagMetadataPolicy::WebSafe,
            embed_icc: None,
            allow_upscale: false,
            multichannel_gain_map: false,
        },
        &ctx,
    )
    .unwrap();
    assert_eq!(uhdr_manifest.outputs.len(), 6);
    let dump_dir = std::env::var_os("LIBIMG_TEST_W2_DUMP_DIR").map(PathBuf::from);
    for e in &uhdr_manifest.outputs {
        assert!(e.has_gain_map, "{}", e.id);
        let data = std::fs::read(e.path.as_ref().unwrap()).unwrap();
        let dec = ctx.img().decode_bytes(&data).unwrap();
        assert!(
            dec.gain_map.is_some(),
            "missing gain map on decoded {}",
            e.id
        );
        if let (Some(d), Some(name)) = (&dump_dir, &e.name)
            && e.width == 64
        {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join(name), &data).unwrap();
        }
    }

    // 2. Existing UltraHDR JPEG source -> resize/transcode (AVIF) + gamut convert (UltraHdrP3 JPEG).
    let uhdr_jpg = uhdr_dir.join("sun-64w-ultrahdr.jpg");
    let re_avif = dir.path().join("re.avif");
    let re_p3 = dir.path().join("re_p3.jpg");
    let re_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: vec![
            DagExportSink {
                path: Some(re_avif.display().to_string()),
                width: Some(32),
                color_space: Some(ExportColorSpace::UltraHdr),
                ..Default::default()
            },
            DagExportSink {
                path: Some(re_p3.display().to_string()),
                width: Some(32),
                color_space: Some(ExportColorSpace::UltraHdrP3),
                ..Default::default()
            },
        ],
        srcset: None,
    };
    let re_rep = run_dag_path(&re_dag, Some(&uhdr_jpg), None, None, &ctx).unwrap();
    assert!(
        re_rep
            .manifest
            .unwrap()
            .outputs
            .iter()
            .all(|o| o.has_gain_map)
    );
    assert!(
        ctx.img()
            .decode_bytes(&std::fs::read(&re_avif).unwrap())
            .unwrap()
            .gain_map
            .is_some()
    );
    assert!(
        ctx.img()
            .decode_bytes(&std::fs::read(&re_p3).unwrap())
            .unwrap()
            .gain_map
            .is_some()
    );

    // 3. Multi-terminal DAG tapping `source`, intermediate point-op `n1` (must
    //    NOT be fused away!), and two distinct terminals `n2` and `n3`.
    let ppm_path = dir.path().join("in.ppm");
    std::fs::write(
        &ppm_path,
        b"P6\n2 2\n255\n\x10\x20\x30\x10\x20\x30\x10\x20\x30\x10\x20\x30",
    )
    .unwrap();
    let p_src = dir.path().join("t_src.png");
    let p_n1 = dir.path().join("t_n1.png");
    let p_n2 = dir.path().join("t_n2.png");
    let p_n3 = dir.path().join("t_n3.png");
    let branch_json = json!({
        "version": DAG_SCHEMA_VERSION,
        "nodes": [
            { "id": "n1", "inputs": ["source"], "op": "invert" },
            { "id": "n2", "inputs": ["n1"], "op": "invert" },
            { "id": "n3", "inputs": ["source"], "op": "invert" }
        ],
        "sinks": [
            { "id": "s_src", "from": "source", "path": p_src.display().to_string() },
            { "id": "s_n1", "from": "n1", "path": p_n1.display().to_string() },
            { "id": "s_n2", "from": "n2", "path": p_n2.display().to_string() },
            { "id": "s_n3", "from": "n3", "path": p_n3.display().to_string(), "width": 4, "allow_upscale": true }
        ]
    });
    let branch_dag = DagDocument::from_json_str(&branch_json.to_string()).unwrap();
    let dag_file = dir.path().join("branch.json");
    let man_file = dir.path().join("branch_manifest.json");
    std::fs::write(&dag_file, branch_json.to_string()).unwrap();
    let run_cli = Command::new(libimg_bin())
        .args(["run", "--input"])
        .arg(&ppm_path)
        .arg("--manifest")
        .arg(&man_file)
        .arg(&dag_file)
        .output()
        .unwrap();
    assert!(
        run_cli.status.success(),
        "{}",
        String::from_utf8_lossy(&run_cli.stderr)
    );
    let bm: ExportManifest = serde_json::from_slice(&std::fs::read(&man_file).unwrap()).unwrap();
    assert_eq!(bm.outputs.len(), 4);
    let d_src = ctx
        .img()
        .decode_bytes(&std::fs::read(&p_src).unwrap())
        .unwrap();
    let d_n1 = ctx
        .img()
        .decode_bytes(&std::fs::read(&p_n1).unwrap())
        .unwrap();
    let d_n2 = ctx
        .img()
        .decode_bytes(&std::fs::read(&p_n2).unwrap())
        .unwrap();
    let d_n3 = ctx
        .img()
        .decode_bytes(&std::fs::read(&p_n3).unwrap())
        .unwrap();
    assert_eq!(d_src.data[0], 0x10);
    assert_eq!(d_n1.data[0], 255 - 0x10); // intermediate preserved!
    assert_eq!(d_n2.data[0], 0x10);
    assert_eq!((d_n3.spec.width, d_n3.spec.height), (4, 4));

    // Passing `--output` on multi-terminal DAG is rejected.
    assert!(
        run_dag_path(
            &branch_dag,
            Some(&ppm_path),
            Some(&dir.path().join("amb.png")),
            None,
            &ctx
        )
        .is_err()
    );

    // 4. Validation & fail-closed rejections.
    let bad_cases = [
        // WebP + UltraHDR
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [], "srcset": {"widths": [32], "formats": ["webp"], "color_spaces": ["ultra_hdr"]}}),
        // Path traversal in stem
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [], "srcset": {"stem": "../evil", "widths": [32], "formats": ["png"]}}),
        // Zero width
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [], "srcset": {"widths": [0], "formats": ["png"]}}),
        // Dangling terminal node
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [
            {"id": "a", "inputs": ["source"], "op": "invert"},
            {"id": "b", "inputs": ["source"], "op": "invert"}
        ], "sinks": [{"from": "a", "format": "png"}]}),
        // Ambiguous top-level sink with multiple terminals
        json!({"version": DAG_SCHEMA_VERSION, "sink": {"format": "png"}, "nodes": [
            {"id": "a", "inputs": ["source"], "op": "invert"},
            {"id": "b", "inputs": ["source"], "op": "invert"}
        ], "sinks": [{"from": "a", "format": "png"}, {"from": "b", "format": "png"}]}),
        // > MAX_EXPORT_BRANCHES
        json!({"version": DAG_SCHEMA_VERSION, "nodes": [], "srcset": {
            "widths": (1..=(MAX_EXPORT_BRANCHES as u32 + 1)).collect::<Vec<_>>(),
            "formats": ["png"]
        }}),
    ];
    for case in bad_cases {
        let doc = DagDocument::from_json_str(&case.to_string()).unwrap();
        assert!(
            doc.validate(&ctx).is_err(),
            "expected validation failure for {case}"
        );
    }

    // Duplicate output path & colliding sink/srcset id rejected in dry_run.
    let dup_path = DagDocument::from_json_str(
        &json!({
            "version": DAG_SCHEMA_VERSION,
            "source": {"width": 16, "height": 16},
            "nodes": [],
            "sinks": [{"path": "same.png"}, {"path": "same.png"}]
        })
        .to_string(),
    )
    .unwrap();
    assert!(dry_run(&dup_path, None, &ctx).is_err());

    let dup_id = DagDocument::from_json_str(
        &json!({
            "version": DAG_SCHEMA_VERSION,
            "source": {"width": 16, "height": 16},
            "nodes": [],
            "sinks": [{"id": "srcset-16w-srgb-png", "format": "png"}],
            "srcset": {"widths": [16], "formats": ["png"]}
        })
        .to_string(),
    )
    .unwrap();
    assert!(dry_run(&dup_id, None, &ctx).is_err());

    // SDR-only source + UltraHDR fails closed.
    let sdr_uhdr = DagDocument::from_json_str(
        &json!({
            "version": DAG_SCHEMA_VERSION,
            "nodes": [],
            "sinks": [{"format": "jpeg", "color_space": "ultra_hdr"}]
        })
        .to_string(),
    )
    .unwrap();
    assert!(run_dag_path(&sdr_uhdr, Some(&ppm_path), None, None, &ctx).is_err());

    // ColorLabelMap serde round-trip & invalid-entry rejection.
    let cmap = libimg_core::ColorLabelMap::from_entries([(1, "Rot"), (3, "Grün")]).unwrap();
    let cmap_json = serde_json::to_string(&cmap).unwrap();
    assert_eq!(
        serde_json::from_str::<libimg_core::ColorLabelMap>(&cmap_json).unwrap(),
        cmap
    );
    assert!(
        serde_json::from_str::<libimg_core::ColorLabelMap>(r#"[{"urgency":0,"label":"Bad"}]"#)
            .is_err()
    );
}

#[test]
fn r1_review_regressions_p3_ultrahdr_redaction_and_large_header_jpeg() {
    use libimg_agent::dry_run_path;
    use libimg_codec::{
        GainMapComputeOptions, UltraHdrMetadataMode, compute_gain_map, encode_gain_map_jpeg,
        parse_exif_summary, reconstruct_hdr,
    };
    use libimg_ops::icc::inspect_icc_profile;

    let dir = TempDir::new().unwrap();
    let ctx = AgentContext::new(ResourceBudget::default()).unwrap();
    let budget = ctx.budget();

    // P1-1: Display P3 UltraHDR JPEG re-export in both directions + Source label
    // + unsupported ICC (Adobe RGB) fail-closed.
    let (w, h) = (32u32, 32u32);
    let p3_icc = ColorProfile::display_p3().to_icc_bytes().unwrap();
    // Saturated Display P3 green SDR base (110, 200, 60) + bright P3 HDR alternate
    // (0.45, 2.0, 0.18); P3 -> sRGB's -0.225*G term produces a large, unmistakable R drop.
    let sdr_px: Vec<u8> = [110u8, 200, 60].repeat((w * h) as usize);
    let mut sdr_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    sdr_spec.color = ColorInfo {
        primaries: Primaries::DisplayP3,
        transfer: TransferFn::Srgb,
        alpha: AlphaMode::Opaque,
        cicp: Some(Cicp {
            color_primaries: 12,
            transfer_characteristics: 13,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: Some(p3_icc),
    };
    let sdr_img = DecodedImage::new(
        sdr_spec.clone(),
        DecodeCapabilities::default(),
        sdr_px.clone(),
    )
    .unwrap();
    let mut hdr_spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();
    hdr_spec.color = ColorInfo {
        primaries: Primaries::DisplayP3,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: None,
        icc_profile: None,
    };
    let hdr_px = vec![[0.45f32, 2.0, 0.18, 1.0]; (w * h) as usize];
    let hdr_img =
        DecodedImage::from_rgba_f32(hdr_spec, DecodeCapabilities::default(), &hdr_px).unwrap();
    let computed = compute_gain_map(
        &sdr_img,
        &hdr_img,
        &GainMapComputeOptions::default(),
        budget,
    )
    .unwrap();
    let p3_gm = encode_gain_map_jpeg(
        &computed.image,
        &computed.params,
        JpegEncodeOptions::default(),
        UltraHdrMetadataMode::Iso21496AndXmp,
        budget,
    )
    .unwrap();
    let p3_uhdr_bytes = encode_jpeg_with_budget(
        &sdr_spec,
        &sdr_px,
        JpegEncodeOptions {
            quality: 98,
            ..Default::default()
        },
        Some(&p3_gm),
        budget,
    )
    .unwrap();
    let p3_uhdr_path = dir.path().join("p3_uhdr.jpg");
    std::fs::write(&p3_uhdr_path, &p3_uhdr_bytes).unwrap();
    let src_dec = ctx.img().decode_bytes(&p3_uhdr_bytes).unwrap();
    // Confirm JPEG decoder left `primaries == Srgb` with P3 ICC attached.
    assert_eq!(src_dec.spec.color.primaries, Primaries::Srgb);
    assert!(src_dec.spec.color.icc_profile.is_some());

    let out_p3 = dir.path().join("re_p3_to_p3.jpg");
    let out_srgb = dir.path().join("re_p3_to_srgb.jpg");
    let out_src = dir.path().join("re_p3_source.jpg");
    let p3_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: vec![
            DagExportSink {
                id: Some("to_p3".into()),
                path: Some(out_p3.display().to_string()),
                color_space: Some(ExportColorSpace::UltraHdrP3),
                metadata_policy: Some(DagMetadataPolicy::KeepAll),
                ..Default::default()
            },
            DagExportSink {
                id: Some("to_srgb".into()),
                path: Some(out_srgb.display().to_string()),
                color_space: Some(ExportColorSpace::UltraHdr),
                metadata_policy: Some(DagMetadataPolicy::KeepAll),
                ..Default::default()
            },
            DagExportSink {
                id: Some("as_src".into()),
                path: Some(out_src.display().to_string()),
                color_space: Some(ExportColorSpace::Source),
                ..Default::default()
            },
        ],
        srcset: None,
    };
    let p3_rep = run_dag_path(&p3_dag, Some(&p3_uhdr_path), None, None, &ctx).unwrap();
    let p3_man = p3_rep.manifest.unwrap();
    let src_entry = p3_man.outputs.iter().find(|o| o.id == "as_src").unwrap();
    assert_eq!(src_entry.color_space, "display-p3");

    // P3 -> UltraHdrP3: exact same-gamut gain-map passthrough, no double conversion, P3 ICC kept.
    let dec_p3 = ctx
        .img()
        .decode_bytes(&std::fs::read(&out_p3).unwrap())
        .unwrap();
    assert_eq!(
        dec_p3.gain_map.as_ref().unwrap().image_data,
        src_dec.gain_map.as_ref().unwrap().image_data,
        "P3 -> UltraHdrP3 must take same-gamut gain-map passthrough"
    );
    assert_eq!(
        inspect_icc_profile(dec_p3.spec.color.icc_profile.as_ref().unwrap(), budget)
            .unwrap()
            .primaries,
        Some(Primaries::DisplayP3)
    );
    assert!(
        (i32::from(dec_p3.data[0]) - 110).abs() <= 4,
        "R={}",
        dec_p3.data[0]
    );
    assert!(
        (i32::from(dec_p3.data[1]) - 200).abs() <= 4,
        "G={}",
        dec_p3.data[1]
    );

    // P3 -> UltraHdr (sRGB): real P3 -> sRGB gamut conversion (not raw passthrough
    // and not unconverted P3 primaries). Verify against the D65 Display P3 -> sRGB
    // matrix followed by the exporter's per-channel Reinhard SDR base (since
    // `GainMapComputeOptions::default()` uses a single-channel luminance gain map).
    let dec_srgb = ctx
        .img()
        .decode_bytes(&std::fs::read(&out_srgb).unwrap())
        .unwrap();
    assert!(dec_srgb.spec.color.icc_profile.is_none());
    let src_gm_ref = src_dec.gain_map.as_ref().unwrap();
    let srgb_gm_ref = dec_srgb.gain_map.as_ref().unwrap();
    assert_ne!(
        srgb_gm_ref.image_data, src_gm_ref.image_data,
        "P3 -> UltraHdr (sRGB) must not pass through the raw P3 gain map"
    );
    let src_params = libimg_codec::resolve_gain_map_params(src_gm_ref, budget).unwrap();
    let rec_p3 = reconstruct_hdr(&src_dec, src_params.alternate_hdr_headroom, budget)
        .unwrap()
        .to_rgba_f32()
        .unwrap()[0];
    let mut exp_srgb = [[
        (1.224_940_2 * rec_p3[0] - 0.224_940_18 * rec_p3[1]).max(0.0),
        (-0.042_056_955 * rec_p3[0] + 1.042_057 * rec_p3[1]).max(0.0),
        (-0.019_637_555 * rec_p3[0] - 0.078_636_04 * rec_p3[1] + 1.098_273_6 * rec_p3[2]).max(0.0),
        1.0,
    ]];
    let mut unconv = [rec_p3];
    let tm = libimg_ops::tonemap::ToneMapParams {
        curve: libimg_ops::tonemap::ToneMapCurve::Reinhard,
        ..Default::default()
    };
    libimg_ops::tonemap::apply_tone_map_rgba_f32(1, 1, &mut exp_srgb, tm).unwrap();
    libimg_ops::tonemap::apply_tone_map_rgba_f32(1, 1, &mut unconv, tm).unwrap();
    let to_u8 = |v: f32| {
        (libimg_ops::color::linear_to_srgb_channel(v.clamp(0.0, 1.0)) * 255.0).round() as i32
    };
    let exp_rgb = [
        to_u8(exp_srgb[0][0]),
        to_u8(exp_srgb[0][1]),
        to_u8(exp_srgb[0][2]),
    ];
    let unconv_rgb = [
        to_u8(unconv[0][0]),
        to_u8(unconv[0][1]),
        to_u8(unconv[0][2]),
    ];
    let got_rgb = [
        i32::from(dec_srgb.data[0]),
        i32::from(dec_srgb.data[1]),
        i32::from(dec_srgb.data[2]),
    ];
    for c in 0..3 {
        assert!(
            (got_rgb[c] - exp_rgb[c]).abs() <= 4,
            "P3->sRGB SDR base mismatch: got={got_rgb:?} exp={exp_rgb:?} unconv={unconv_rgb:?}"
        );
    }
    assert!(
        unconv_rgb[0] - got_rgb[0] >= 20,
        "expected P3->sRGB R drop vs unconverted P3: got={got_rgb:?} unconv={unconv_rgb:?}"
    );
    let rec_srgb = reconstruct_hdr(&dec_srgb, 4.0, budget).unwrap();
    let px0 = rec_srgb.to_rgba_f32().unwrap()[0];
    assert!(px0[1] > 1.5, "expected HDR headroom preserved, got {px0:?}");

    // Unsupported ICC (Adobe RGB, gamma 2.2) fails closed on UltraHDR export.
    let mut adobe_spec = sdr_spec;
    adobe_spec.color.icc_profile = Some(ColorProfile::adobe_rgb().to_icc_bytes().unwrap());
    let adobe_jpg = encode_jpeg_with_budget(
        &adobe_spec,
        &sdr_px,
        JpegEncodeOptions::default(),
        Some(&p3_gm),
        budget,
    )
    .unwrap();
    let adobe_path = dir.path().join("adobe_uhdr.jpg");
    std::fs::write(&adobe_path, &adobe_jpg).unwrap();
    assert!(run_dag_path(&p3_dag, Some(&adobe_path), None, None, &ctx).is_err());

    // P1-2: `RunReport.output_spec` must not retain unredacted EXIF/orientation.
    let mut ex_spec = ImageSpec::new(16, 16, PixelFormat::RGB8).unwrap();
    ex_spec.exif = Some(Arc::from(build_exif(
        "2026:12:28 16:00:00",
        "0",
        "SECRET-SERIAL-42",
        0,
        250,
    )));
    ex_spec.orientation = Some(Orientation::Rotate90);
    let ex_jpg = encode_jpeg_with_budget(
        &ex_spec,
        &vec![100u8; 16 * 16 * 3],
        JpegEncodeOptions::default(),
        None,
        budget,
    )
    .unwrap();
    let ex_path = dir.path().join("hero.jpg");
    std::fs::write(&ex_path, &ex_jpg).unwrap();

    for pol in [
        DagMetadataPolicy::StripAllExceptColor,
        DagMetadataPolicy::WebSafe,
    ] {
        let dag = DagDocument {
            version: DAG_SCHEMA_VERSION.to_owned(),
            name: None,
            source: None,
            mask: None,
            sink: None,
            nodes: Vec::new(),
            sinks: vec![DagExportSink {
                format: Some("jpeg".into()),
                metadata_policy: Some(pol),
                ..Default::default()
            }],
            srcset: None,
        };
        let rep = run_dag_path(&dag, Some(&ex_path), None, None, &ctx).unwrap();
        if pol == DagMetadataPolicy::StripAllExceptColor {
            assert!(rep.output_spec.exif.is_none());
            assert!(rep.output_spec.orientation.is_none());
        } else if let Some(ref raw_ex) = rep.output_spec.exif {
            assert!(
                !raw_ex
                    .windows(b"SECRET-SERIAL-42".len())
                    .any(|w| w == b"SECRET-SERIAL-42")
            );
            let sum = parse_exif_summary(raw_ex, budget).unwrap();
            assert!(sum.gps.is_none() && sum.serial_number.is_none());
        }
    }

    // P1-3: JPEG with > 64 KiB of COM padding before SOF0 still picks scaled DCT decode.
    let raw_jpg = make_jpeg(1024, 768, 0, None);
    assert_eq!(&raw_jpg[..2], &[0xFF, 0xD8]);
    let mut padded = vec![0xFF, 0xD8];
    for _ in 0..2 {
        let pad_len = 40_000usize;
        padded.extend_from_slice(&[0xFF, 0xFE]);
        padded.extend_from_slice(&((pad_len + 2) as u16).to_be_bytes());
        padded.resize(padded.len() + pad_len, b'A');
    }
    padded.extend_from_slice(&raw_jpg[2..]);
    let plain = probe_bytes_with_options(&padded, ProbeOptions::default(), &ctx).unwrap();
    assert!(plain.width.is_none(), "SOF0 must lie past 64 KiB window");
    let opts_mid = AgentProbeOptions {
        max_cull_decode_pixels: 100_000, // 256*192=49,152 fits; 1024*768=786,432 does not
        ..Default::default()
    };
    let prec = probe_agent_source(0, "padded.jpg", &SliceSource::new(&padded), &opts_mid, &ctx);
    assert!(prec.ok, "{:?}", prec.error);
    assert_eq!(prec.cull_source.as_deref(), Some("jpeg_scaled"));
    assert_eq!(prec.cull.unwrap().proxy_w, 256);
    let opts_tiny = AgentProbeOptions {
        max_cull_decode_pixels: 1_000,
        ..Default::default()
    };
    let prec_skip = probe_agent_source(
        0,
        "padded.jpg",
        &SliceSource::new(&padded),
        &opts_tiny,
        &ctx,
    );
    assert!(prec_skip.ok && prec_skip.cull.is_none());
    assert_eq!(
        prec_skip.cull_skipped.as_deref(),
        Some("exceeds_proxy_pixel_cap")
    );

    // P2-1 & P3-4: dry_run_path threads input_path_override stem & collapses `a/../b`.
    let out_dir = dir.path().join("plan_out");
    let plan_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: Vec::new(),
        srcset: Some(DagSrcsetSpec {
            from: None,
            out_dir: Some(out_dir.display().to_string()),
            stem: None,
            widths: vec![16],
            formats: vec!["jpeg".into()],
            color_spaces: vec![ExportColorSpace::Srgb],
            metadata_policy: DagMetadataPolicy::WebSafe,
            embed_icc: None,
            allow_upscale: false,
            multichannel_gain_map: false,
        }),
    };
    let pl = dry_run_path(&plan_dag, Some(&ex_path), &ctx).unwrap();
    assert!(
        pl.export_outputs[0]
            .path
            .as_ref()
            .unwrap()
            .ends_with("hero-16w-srgb.jpg")
    );
    let mut coll_dag = plan_dag;
    coll_dag.sinks.push(DagExportSink {
        path: Some(
            out_dir
                .join("sub")
                .join("..")
                .join("hero-16w-srgb.jpg")
                .display()
                .to_string(),
        ),
        ..Default::default()
    });
    assert!(dry_run_path(&coll_dag, Some(&ex_path), &ctx).is_err());

    // P2-2: oversized Rgb8 preview pointing into guarded region is skipped before extraction.
    let mut rgb_head = vec![b'I', b'I', 42, 0, 0, 0, 0, 0];
    let ifd0_off = write_le_ifd(
        &mut rgb_head,
        vec![
            TiffEntry {
                tag: 0x00FE,
                ty: 4,
                count: 1,
                data: 1u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0100,
                ty: 4,
                count: 1,
                data: 100u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0101,
                ty: 4,
                count: 1,
                data: 100u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0102,
                ty: 3,
                count: 3,
                data: [8u16, 8, 8]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            },
            TiffEntry {
                tag: 0x0103,
                ty: 3,
                count: 1,
                data: 1u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0106,
                ty: 3,
                count: 1,
                data: 2u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0111,
                ty: 4,
                count: 1,
                data: (128u32 * 1024).to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0115,
                ty: 3,
                count: 1,
                data: 3u16.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0116,
                ty: 4,
                count: 1,
                data: 100u32.to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0x0117,
                ty: 4,
                count: 1,
                data: (100u32 * 100 * 3).to_le_bytes().to_vec(),
            },
            TiffEntry {
                tag: 0xC612,
                ty: 1,
                count: 4,
                data: vec![1, 4, 0, 0],
            },
        ],
    );
    rgb_head[4..8].copy_from_slice(&ifd0_off.to_le_bytes());
    let rgb_dng = GuardedDngSource {
        head: rgb_head,
        mosaic_offset: 128 * 1024,
        total_len: 128 * 1024 + 30_000,
        mosaic_hits: AtomicU64::new(0),
    };
    let rrec = probe_agent_source(0, "rgb.dng", &rgb_dng, &opts_tiny, &ctx);
    assert!(rrec.ok, "{:?}", rrec.error);
    assert_eq!(rgb_dng.mosaic_hits.load(Ordering::Relaxed), 0);
    assert_eq!(
        rrec.cull_skipped.as_deref(),
        Some("exceeds_proxy_pixel_cap")
    );

    // P3-1: UltraHDR pre-check prevents writing earlier SDR sink on failure.
    let early_sdr = dir.path().join("must_not_exist.jpg");
    let mixed_dag = DagDocument {
        version: DAG_SCHEMA_VERSION.to_owned(),
        name: None,
        source: None,
        mask: None,
        sink: None,
        nodes: Vec::new(),
        sinks: vec![
            DagExportSink {
                path: Some(early_sdr.display().to_string()),
                width: Some(8),
                color_space: Some(ExportColorSpace::Srgb),
                ..Default::default()
            },
            DagExportSink {
                path: Some(dir.path().join("bad_uhdr.jpg").display().to_string()),
                width: Some(16),
                color_space: Some(ExportColorSpace::UltraHdr),
                ..Default::default()
            },
        ],
        srcset: None,
    };
    assert!(run_dag_path(&mixed_dag, Some(&ex_path), None, None, &ctx).is_err());
    assert!(
        !early_sdr.exists(),
        "earlier SDR branch was written before UltraHDR failure"
    );

    // P3-3: cluster_agent_records idempotency + all-member camera check with EXIF-less leader.
    let mut r_no_exif = prec.clone();
    r_no_exif.exif = None;
    r_no_exif.burst_id = Some("stale".into());
    r_no_exif.bracket_id = Some("stale_br".into());
    let mut r_a = r_no_exif.clone();
    r_a.exif = Some(libimg_agent::ProbeExif {
        serial_number: Some("A".into()),
        ..Default::default()
    });
    let mut r_b = r_no_exif.clone();
    r_b.exif = Some(libimg_agent::ProbeExif {
        serial_number: Some("B".into()),
        ..Default::default()
    });
    let mut trio = vec![r_no_exif, r_a, r_b];
    cluster_agent_records(&mut trio, &AgentProbeOptions::default()).unwrap();
    assert_eq!(trio[0].burst_id.as_deref(), Some("b0000"));
    assert_eq!(trio[1].burst_id.as_deref(), Some("b0000"));
    assert!(trio[2].burst_id.is_none() && trio[2].bracket_id.is_none());

    // P3-3: CLI `run --manifest` on single-sink DAG fails before writing `-o`.
    let single_dag = dir.path().join("single.json");
    std::fs::write(
        &single_dag,
        json!({"version": DAG_SCHEMA_VERSION, "nodes": []}).to_string(),
    )
    .unwrap();
    let single_out = dir.path().join("single_out.png");
    let cli_res = Command::new(libimg_bin())
        .args(["run", "--input"])
        .arg(&ex_path)
        .arg("-o")
        .arg(&single_out)
        .arg("--manifest")
        .arg(dir.path().join("m.json"))
        .arg(&single_dag)
        .output()
        .unwrap();
    assert!(!cli_res.status.success());
    assert!(!single_out.exists());
}

#[test]
fn ultrahdr_multichannel_gain_map_export_and_hash_compat() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = AgentContext::default_context().unwrap();
    let budget = ResourceBudget::default();

    // 1. Default `multichannel_gain_map = false` is omitted from serialized JSON and preserves
    //    canonical `content_hash`; setting `true` changes `content_hash`.
    let legacy: DagDocument = serde_json::from_value(json!({
        "version": DAG_SCHEMA_VERSION,
        "nodes": [],
        "sinks": [{ "id": "s1", "path": "a.avif", "color_space": "ultra_hdr" }],
        "srcset": { "widths": [64], "formats": ["avif"], "color_spaces": ["ultra_hdr"] }
    }))
    .unwrap();
    assert!(!legacy.sinks[0].multichannel_gain_map);
    assert!(!legacy.srcset.as_ref().unwrap().multichannel_gain_map);
    let ser = serde_json::to_string(&legacy).unwrap();
    assert!(!ser.contains("multichannel_gain_map"), "{ser}");

    let mut explicit_mc = legacy.clone();
    explicit_mc.sinks[0].multichannel_gain_map = true;
    assert_ne!(
        legacy.content_hash().unwrap(),
        explicit_mc.content_hash().unwrap()
    );
    let mut srcset_mc = legacy.clone();
    srcset_mc.srcset.as_mut().unwrap().multichannel_gain_map = true;
    assert_ne!(
        legacy.content_hash().unwrap(),
        srcset_mc.content_hash().unwrap()
    );

    // 2. Saturated linear HDR source (bright primaries + neutral) exported with single- vs
    //    multi-channel gain map across JPEG/AVIF/JXL (plus non-UltraHDR sRGB branch).
    let (w, h) = (64u32, 48u32);
    let mut hdr_px = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let px = match (x >= w / 2, y >= h / 2) {
                (false, false) => [4.0, 0.08, 0.04, 1.0],
                (true, false) => [0.04, 4.0, 0.08, 1.0],
                (false, true) => [0.08, 0.04, 4.0, 1.0],
                (true, true) => [0.3, 0.3, 0.3, 1.0],
            };
            hdr_px.push(px);
        }
    }
    let mut hdr_spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();
    hdr_spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        alpha: AlphaMode::Opaque,
        cicp: Some(Cicp {
            color_primaries: 1,
            transfer_characteristics: 8,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: None,
    };
    let hdr_img =
        DecodedImage::from_rgba_f32(hdr_spec, DecodeCapabilities::default(), &hdr_px).unwrap();
    let exr_path = dir.path().join("sat_hdr.exr");
    std::fs::write(
        &exr_path,
        encode_format(&hdr_img, CodecFormat::Exr).unwrap(),
    )
    .unwrap();

    let run_mode = |stem: &str, mc: bool| {
        let out_dir = dir.path().join(stem);
        export_srcset_path(
            &exr_path,
            DagSrcsetSpec {
                from: None,
                out_dir: Some(out_dir.display().to_string()),
                stem: Some(stem.into()),
                widths: vec![64],
                formats: vec!["jpeg".into(), "avif".into(), "jxl".into()],
                color_spaces: vec![
                    ExportColorSpace::Srgb,
                    ExportColorSpace::UltraHdr,
                    ExportColorSpace::UltraHdrP3,
                ],
                metadata_policy: DagMetadataPolicy::WebSafe,
                embed_icc: None,
                allow_upscale: false,
                multichannel_gain_map: mc,
            },
            &ctx,
        )
        .unwrap()
    };
    let m_sc = run_mode("sc", false);
    let m_mc = run_mode("mc", true);
    assert_eq!(m_sc.outputs.len(), 9);
    assert_eq!(m_mc.outputs.len(), 9);

    let rmse_vs_hdr = |path: &str| -> f64 {
        let bytes = std::fs::read(path).unwrap();
        let dec = ctx.img().decode_bytes(&bytes).unwrap();
        let gm = dec.gain_map.as_ref().expect("gain map");
        let params = libimg_codec::resolve_gain_map_params(gm, &budget).unwrap();
        let rec =
            libimg_codec::reconstruct_hdr(&dec, params.alternate_hdr_headroom, &budget).unwrap();
        let rec_px = rec.to_rgba_f32().unwrap();
        let mut sq = 0.0f64;
        for (a, b) in rec_px.iter().zip(&hdr_px) {
            for c in 0..3 {
                let d = f64::from(a[c] - b[c]);
                sq += d * d;
            }
        }
        (sq / ((hdr_px.len() * 3) as f64)).sqrt()
    };

    for (es, em) in m_sc.outputs.iter().zip(&m_mc.outputs) {
        assert_eq!((&es.format, &es.color_space), (&em.format, &em.color_space));
        if es.color_space == ExportColorSpace::Srgb.as_str() {
            assert!(!es.has_gain_map && !em.has_gain_map);
            assert_eq!(es.sha256, em.sha256, "sRGB branch unaffected by mc flag");
            continue;
        }
        let bs = std::fs::read(es.path.as_ref().unwrap()).unwrap();
        let bm = std::fs::read(em.path.as_ref().unwrap()).unwrap();
        let ds = ctx.img().decode_bytes(&bs).unwrap();
        let dm = ctx.img().decode_bytes(&bm).unwrap();
        let gms = ds.gain_map.as_ref().unwrap();
        let gmm = dm.gain_map.as_ref().unwrap();
        let imgs = libimg_codec::decode_gain_map_image(gms, &budget).unwrap();
        let imgm = libimg_codec::decode_gain_map_image(gmm, &budget).unwrap();
        assert_eq!(imgs.spec.format.channel_count(), 1, "sc {}", es.id);
        assert_eq!(imgm.spec.format.channel_count(), 3, "mc {}", em.id);

        if es.format == "avif" {
            for (raw, gm, expect_mono) in [(&bs, gms, true), (&bm, gmm, false)] {
                let ftyp_len = u32::from_be_bytes(raw[0..4].try_into().unwrap()) as usize;
                assert!(
                    raw[16..ftyp_len]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|b| b == b"tmap")
                );
                assert!(raw.windows(4).any(|w| w == b"grpl"));
                assert!(raw.windows(4).any(|w| w == b"altr"));
                let av1c = gm.av1c.as_ref().unwrap();
                assert_eq!((av1c[2] & 0x10) != 0, expect_mono);
            }
        }
        if es.color_space == ExportColorSpace::UltraHdr.as_str() {
            let r_sc = rmse_vs_hdr(es.path.as_ref().unwrap());
            let r_mc = rmse_vs_hdr(em.path.as_ref().unwrap());
            assert!(
                r_mc < r_sc,
                "{}: expected multichannel RMSE ({r_mc:.4}) < single-channel ({r_sc:.4})",
                es.format
            );
        }
    }

    // 3. CLI `libimg export --multichannel-gain-map` matches API output.
    let cli_dir = dir.path().join("cli_mc");
    let out = Command::new(libimg_bin())
        .args([
            "export",
            "--widths",
            "64",
            "--formats",
            "avif",
            "--color-spaces",
            "ultrahdr",
        ])
        .args(["--stem", "cli", "--multichannel-gain-map", "--out-dir"])
        .arg(&cli_dir)
        .arg(&exr_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cli_avif = std::fs::read(cli_dir.join("cli-64w-ultrahdr.avif")).unwrap();
    let api_mc_avif = m_mc
        .outputs
        .iter()
        .find(|e| e.format == "avif" && e.color_space == ExportColorSpace::UltraHdr.as_str())
        .unwrap();
    assert_eq!(
        cli_avif,
        std::fs::read(api_mc_avif.path.as_ref().unwrap()).unwrap()
    );
}
