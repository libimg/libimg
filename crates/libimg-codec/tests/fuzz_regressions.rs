#![forbid(unsafe_code)]

//! Fast (`< 3s`), deterministic fuzz-seed and regression replay suite for `libimg-codec`
//! and `libimg-raw`: covers all 17 container formats, `B1–B10` adversarial bombs,
//! truncated/inline DNG `OpcodeList1–3` (classic TIFF & BigTIFF, LE & BE), extreme aspect
//! and metadata bombs, and replays every seed committed under `fuzz/corpus/{fuzz_probe,
//! fuzz_decode,fuzz_dng_parse}`.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use libimg_codec::{
    DecodedImage, PREFLIGHT_HEADER_WINDOW, PreflightReport, check_container_prefix_preflight,
    check_container_preflight, check_source_preflight, decode_auto, is_avif_brand, sniff_container,
};
use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_io::{MeteredSource, StreamSource};
use libimg_test::containers::{png_chunk_crc, zlib_compress};
use libimg_test::fuzz::{
    assert_rejected_safely, build_b1_to_b10_bombs, build_dng_opcode_list_tiff,
    build_jpeg_sof0_bomb, build_png_header_bomb, build_pnm_header_bomb, build_qoi_header_bomb,
    mutate_bytes, strict_fuzz_budget,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root two levels above crates/libimg-codec")
        .to_path_buf()
}

fn read_corpus_dir(target: &str) -> Vec<(String, Vec<u8>)> {
    let dir = repo_root().join("fuzz").join("corpus").join(target);
    let mut entries: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read corpus dir {}: {e}", dir.display()))
        .map(|res| {
            let entry = res.expect("corpus dir entry");
            let path = entry.path();
            assert!(
                path.is_file(),
                "expected regular file in corpus: {}",
                path.display()
            );
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            (name, bytes)
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        !entries.is_empty(),
        "corpus directory {} must contain at least one seed",
        dir.display()
    );
    entries
}

fn assert_preflight_within_budget(report: &PreflightReport, budget: &ResourceBudget, ctx: &str) {
    if let Some(w) = report.width {
        assert!(
            w <= budget.max_width,
            "{ctx}: width {w} > {}",
            budget.max_width
        );
    }
    if let Some(h) = report.height {
        assert!(
            h <= budget.max_height,
            "{ctx}: height {h} > {}",
            budget.max_height
        );
    }
    if let (Some(w), Some(h)) = (report.width, report.height) {
        assert!(
            u64::from(w) * u64::from(h) <= budget.max_pixels,
            "{ctx}: pixels {} > {}",
            u64::from(w) * u64::from(h),
            budget.max_pixels
        );
    }
    assert!(
        report.estimated_live_bytes <= budget.max_live_bytes,
        "{ctx}: estimated_live_bytes {} > {}",
        report.estimated_live_bytes,
        budget.max_live_bytes
    );
    assert!(
        report.frames <= budget.max_frames,
        "{ctx}: frames {} > {}",
        report.frames,
        budget.max_frames
    );
    assert!(
        report.progressive_scans <= budget.max_scans,
        "{ctx}: scans {} > {}",
        report.progressive_scans,
        budget.max_scans
    );
    assert!(
        report.metadata_bytes <= budget.max_metadata_bytes,
        "{ctx}: metadata_bytes {} > {}",
        report.metadata_bytes,
        budget.max_metadata_bytes
    );
}

fn assert_decoded_within_budget(img: &DecodedImage, budget: &ResourceBudget, ctx: &str) {
    assert!(
        img.spec.width > 0 && img.spec.width <= budget.max_width,
        "{ctx}: width {} out of range",
        img.spec.width
    );
    assert!(
        img.spec.height > 0 && img.spec.height <= budget.max_height,
        "{ctx}: height {} out of range",
        img.spec.height
    );
    assert!(
        u64::from(img.spec.width) * u64::from(img.spec.height) <= budget.max_pixels,
        "{ctx}: pixel count exceeds max_pixels"
    );
    assert_eq!(
        img.data.len(),
        img.spec.buffer_bytes().expect("valid buffer_bytes"),
        "{ctx}: buffer_bytes mismatch"
    );
    assert!(
        (img.data.len() as u64) <= budget.max_live_bytes,
        "{ctx}: data len {} > max_live_bytes {}",
        img.data.len(),
        budget.max_live_bytes
    );
}

fn build_bmp_header(width: i32, height: i32, bpp: u16, compression: u32) -> Vec<u8> {
    let mut out = vec![0u8; 54];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&54u32.to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&width.to_le_bytes());
    out[22..26].copy_from_slice(&height.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&bpp.to_le_bytes());
    out[30..34].copy_from_slice(&compression.to_le_bytes());
    out
}

fn build_tga_header_with_footer(width: u16, height: u16, bpp: u8, image_type: u8) -> Vec<u8> {
    let mut out = vec![0u8; 18];
    out[2] = image_type;
    out[12..14].copy_from_slice(&width.to_le_bytes());
    out[14..16].copy_from_slice(&height.to_le_bytes());
    out[16] = bpp;
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(b"TRUEVISION-XFILE.\0");
    out
}

fn build_exr_data_window(
    xmin: i32,
    ymin: i32,
    xmax: i32,
    ymax: i32,
    tile: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut out = vec![0x76, 0x2F, 0x31, 0x01];
    let ver: u32 = 2 | if tile.is_some() { 0x200 } else { 0 };
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(b"dataWindow\0box2i\0");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&xmin.to_le_bytes());
    out.extend_from_slice(&ymin.to_le_bytes());
    out.extend_from_slice(&xmax.to_le_bytes());
    out.extend_from_slice(&ymax.to_le_bytes());
    if let Some((tx, ty)) = tile {
        out.extend_from_slice(b"tiles\0tiledesc\0");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&tx.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.push(0);
    }
    out.push(0);
    out
}

fn build_webp_vp8x(
    width_minus_1: u32,
    height_minus_1: u32,
    flags: u8,
    extra: &[(&[u8; 4], &[u8])],
) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    body.extend_from_slice(b"VP8X");
    body.extend_from_slice(&10u32.to_le_bytes());
    body.extend_from_slice(&[flags, 0, 0, 0]);
    body.extend_from_slice(&width_minus_1.to_le_bytes()[..3]);
    body.extend_from_slice(&height_minus_1.to_le_bytes()[..3]);
    for (fourcc, payload) in extra {
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn b1_to_b10_bombs_rejected_within_header_window() {
    let budget = strict_fuzz_budget();
    let bombs = build_b1_to_b10_bombs();
    assert!(bombs.len() >= 20);

    for (name, bytes) in &bombs {
        assert!(bytes.len() < 16 * 1024, "{name}: seed exceeds 16 KiB");
        assert_rejected_safely(
            check_container_preflight(bytes, &budget),
            &format!("preflight {name}"),
        );
        assert_rejected_safely(decode_auto(bytes, &budget), &format!("decode_auto {name}"));

        // Append a 128 KiB tail to confirm streaming preflight never reads past 64 KiB.
        let mut padded = bytes.clone();
        padded.resize(bytes.len() + 128 * 1024, 0xAA);
        let metered = MeteredSource::new(StreamSource::new(Cursor::new(padded)));
        if let Ok(report) = check_source_preflight(&metered, &budget) {
            assert_preflight_within_budget(&report, &budget, name);
        }
        assert!(
            metered.meter().snapshot().bytes_read <= PREFLIGHT_HEADER_WINDOW as u64,
            "{name}: preflight read {} > 64 KiB",
            metered.meter().snapshot().bytes_read
        );

        // Deterministic mutations of each bomb must never panic or exceed budget.
        for i in 0..8u64 {
            let mutated = mutate_bytes(bytes, 0xB001_0000 ^ (i * 0x9E37) ^ bytes.len() as u64, 4);
            if let Ok(r) = check_container_preflight(&mutated, &budget) {
                assert_preflight_within_budget(&r, &budget, name);
            }
            if let Ok(r) = check_container_prefix_preflight(&mutated, false, &budget) {
                assert_preflight_within_budget(&r, &budget, name);
            }
            if let Ok((_, img)) = decode_auto(&mutated, &budget) {
                assert_decoded_within_budget(&img, &budget, name);
            }
        }
    }
}

#[test]
fn extreme_aspect_overflow_and_metadata_bombs_rejected() {
    let budget = ResourceBudget {
        max_metadata_bytes: 512,
        ..strict_fuzz_budget()
    };

    let mut ico_overflow = vec![0, 0, 1, 0, 1, 0]; // 1 entry
    ico_overflow.extend_from_slice(&[0, 0, 0, 0, 1, 0, 32, 0]); // 256x256
    ico_overflow.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // bytes_in_res
    ico_overflow.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes()); // image_offset

    let mut ico_many = vec![0, 0, 1, 0];
    ico_many.extend_from_slice(&1000u16.to_le_bytes());

    let mut gif_max = b"GIF89a".to_vec();
    gif_max.extend_from_slice(&u16::MAX.to_le_bytes());
    gif_max.extend_from_slice(&u16::MAX.to_le_bytes());
    gif_max.extend_from_slice(&[0, 0, 0, 0x3B]);

    let mut tiff_max = b"II*\0".to_vec();
    tiff_max.extend_from_slice(&8u32.to_le_bytes());
    tiff_max.extend_from_slice(&2u16.to_le_bytes());
    tiff_max.extend_from_slice(&0x0100u16.to_le_bytes());
    tiff_max.extend_from_slice(&4u16.to_le_bytes());
    tiff_max.extend_from_slice(&1u32.to_le_bytes());
    tiff_max.extend_from_slice(&u32::MAX.to_le_bytes());
    tiff_max.extend_from_slice(&0x0101u16.to_le_bytes());
    tiff_max.extend_from_slice(&4u16.to_le_bytes());
    tiff_max.extend_from_slice(&1u32.to_le_bytes());
    tiff_max.extend_from_slice(&u32::MAX.to_le_bytes());
    tiff_max.extend_from_slice(&0u32.to_le_bytes());

    // Deep 64-IFD linear chain exceeding max_frames / max_recursion_depth.
    let mut tiff_deep = b"II*\0".to_vec();
    tiff_deep.extend_from_slice(&8u32.to_le_bytes());
    for i in 0..64u32 {
        tiff_deep.extend_from_slice(&0u16.to_le_bytes());
        let next = if i == 63 { 0 } else { 8 + (i + 1) * 6 };
        tiff_deep.extend_from_slice(&next.to_le_bytes());
    }

    // TIFF with 4096-byte XMP tag (700) exceeding max_metadata_bytes (512).
    let mut tiff_xmp = b"II*\0".to_vec();
    tiff_xmp.extend_from_slice(&8u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&1u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&700u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&1u16.to_le_bytes());
    tiff_xmp.extend_from_slice(&4096u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&26u32.to_le_bytes());
    tiff_xmp.extend_from_slice(&0u32.to_le_bytes());
    tiff_xmp.resize(26 + 4096, b'x');

    // JPEG oversized APP1 EXIF segment (1024 bytes > 512).
    let mut jpg_app1 = vec![0xFF, 0xD8, 0xFF, 0xE1];
    jpg_app1.extend_from_slice(&1026u16.to_be_bytes());
    jpg_app1.extend_from_slice(b"Exif\0\0");
    jpg_app1.resize(jpg_app1.len() + 1018, 0);
    jpg_app1.extend_from_slice(&[0xFF, 0xD9]);

    // PNG oversized zTXt / iTXt / eXIf chunks.
    let big_meta = vec![b'A'; 1024];
    let mut ztxt = b"Comment\0\0".to_vec();
    ztxt.extend_from_slice(&zlib_compress(&vec![b'Z'; 4096]));
    let mut png_ztxt_raw = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_ztxt_raw.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
    png_ztxt_raw.extend_from_slice(&png_chunk_crc(b"zTXt", &ztxt));
    png_ztxt_raw.extend_from_slice(&png_chunk_crc(b"IEND", &[]));

    // ISOBMFF 64-bit largesize underflow (< 16) and overflow (u64::MAX).
    let mut iso_small64 = Vec::new();
    iso_small64.extend_from_slice(&20u32.to_be_bytes());
    iso_small64.extend_from_slice(b"ftypavif\0\0\0\0avif");
    iso_small64.extend_from_slice(&1u32.to_be_bytes());
    iso_small64.extend_from_slice(b"meta");
    iso_small64.extend_from_slice(&8u64.to_be_bytes());

    let mut iso_huge64 = Vec::new();
    iso_huge64.extend_from_slice(&20u32.to_be_bytes());
    iso_huge64.extend_from_slice(b"ftypavif\0\0\0\0avif");
    iso_huge64.extend_from_slice(&1u32.to_be_bytes());
    iso_huge64.extend_from_slice(b"meta");
    iso_huge64.extend_from_slice(&u64::MAX.to_be_bytes());

    // WebP ANMF 32-frame bomb (> max_frames = 16).
    let anmf_payload = [0u8; 16];
    let anmf_chunks: Vec<(&[u8; 4], &[u8])> =
        (0..32).map(|_| (b"ANMF", &anmf_payload[..])).collect();
    let webp_anmf = build_webp_vp8x(7, 7, 0x02, &anmf_chunks);

    // JXL ISOBMFF container signature.
    let jxl_box =
        b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a\x00\x00\x00\x14ftypjxl \x00\x00\x00\x00jxl "
            .to_vec();

    // OpenEXR non-monotonic chunk offsets on a 4x4 scanline header.
    let mut exr_nonmono = build_exr_data_window(0, 0, 3, 3, None);
    for off in [200u64, 100, 150, 50] {
        exr_nonmono.extend_from_slice(&off.to_le_bytes());
    }

    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "png_u32_max",
            build_png_header_bomb(u32::MAX, u32::MAX, 16, 6, &[]),
        ),
        ("png_zero_dim", build_png_header_bomb(0, 16, 8, 6, &[])),
        (
            "png_itxt_meta",
            build_png_header_bomb(4, 4, 8, 6, &[(b"iTXt", &big_meta)]),
        ),
        (
            "png_exif_meta",
            build_png_header_bomb(4, 4, 8, 6, &[(b"eXIf", &big_meta)]),
        ),
        ("png_ztxt_zlib", png_ztxt_raw),
        ("jpeg_65535", build_jpeg_sof0_bomb(u16::MAX, u16::MAX, 4)),
        ("jpeg_app1_meta", jpg_app1),
        ("qoi_1x100m", build_qoi_header_bomb(1, 100_000_000, 4)),
        (
            "pnm_100mx1",
            build_pnm_header_bomb("P6", 100_000_000, 1, 255),
        ),
        ("pnm_zero_maxval", build_pnm_header_bomb("P5", 4, 4, 0)),
        ("bmp_i32_min_h", build_bmp_header(4, i32::MIN, 24, 0)),
        ("bmp_i32_max_w", build_bmp_header(i32::MAX, 1, 32, 0)),
        ("bmp_neg_w", build_bmp_header(-16, 16, 24, 0)),
        (
            "tga_65535",
            build_tga_header_with_footer(u16::MAX, u16::MAX, 32, 2),
        ),
        (
            "hdr_1x100m",
            b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 100000000 +X 1\n".to_vec(),
        ),
        (
            "hdr_i32_max",
            b"#?RGBE\n\n-Y 2147483647 +X 2147483647\n".to_vec(),
        ),
        (
            "hdr_u64_overflow",
            b"#?RADIANCE\n\n-Y 99999999999999999999 +X 1\n".to_vec(),
        ),
        ("gif_65535", gif_max),
        (
            "webp_max_24bit",
            build_webp_vp8x(0x00FF_FFFF, 0x00FF_FFFF, 0x10, &[]),
        ),
        (
            "webp_exif_meta",
            build_webp_vp8x(3, 3, 0x08, &[(b"EXIF", &big_meta)]),
        ),
        (
            "webp_iccp_meta",
            build_webp_vp8x(3, 3, 0x20, &[(b"ICCP", &big_meta)]),
        ),
        (
            "webp_xmp_meta",
            build_webp_vp8x(3, 3, 0x04, &[(b"XMP ", &big_meta)]),
        ),
        ("webp_anmf_32", webp_anmf),
        ("ico_offset_overflow", ico_overflow),
        ("ico_1000_entries", ico_many),
        ("tiff_u32_max", tiff_max),
        ("tiff_deep_64", tiff_deep),
        ("tiff_xmp_meta", tiff_xmp),
        ("iso_largesize_underflow", iso_small64),
        ("iso_largesize_overflow", iso_huge64),
        ("jxl_container_box", jxl_box),
        (
            "exr_i32_span",
            build_exr_data_window(i32::MIN, i32::MIN, i32::MAX, i32::MAX, None),
        ),
        ("exr_inverted", build_exr_data_window(10, 10, 5, 5, None)),
        (
            "exr_zero_tile",
            build_exr_data_window(0, 0, 7, 7, Some((0, 4))),
        ),
        ("exr_nonmono_offsets", exr_nonmono),
        (
            "farbfeld_u32_max",
            b"farbfeld\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF".to_vec(),
        ),
        (
            "farbfeld_zero_dim",
            b"farbfeld\x00\x00\x00\x00\x00\x00\x00\x01".to_vec(),
        ),
        ("dds_bad_dwsize", {
            let mut d = vec![0u8; 128];
            d[..4].copy_from_slice(b"DDS ");
            d[4..8].copy_from_slice(&120u32.to_le_bytes());
            d
        }),
        (
            "psb_layer_u64_max",
            b"8BPS\x00\x02\0\0\0\0\0\0\x00\x03\0\0\0\x01\0\0\0\x01\x00\x08\x00\x03\
              \0\0\0\0\0\0\0\0\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF"
                .to_vec(),
        ),
        ("empty", Vec::new()),
        ("single_nul", vec![0]),
        ("all_ff_64", vec![0xFF; 64]),
    ];

    for (name, bytes) in &cases {
        let _ = sniff_container(bytes);
        let _ = is_avif_brand(bytes);
        if let Ok(report) = check_container_preflight(bytes, &budget) {
            assert_preflight_within_budget(&report, &budget, name);
        }
        assert_rejected_safely(decode_auto(bytes, &budget), &format!("decode_auto {name}"));
    }

    // Spot-check that PNG/JPEG/WebP/TIFF metadata bombs specifically fail with MetadataBytes.
    for name in [
        "png_itxt_meta",
        "png_exif_meta",
        "jpeg_app1_meta",
        "webp_exif_meta",
        "tiff_xmp_meta",
    ] {
        let bytes = &cases.iter().find(|(n, _)| *n == name).unwrap().1;
        let err = check_container_preflight(bytes, &budget).unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::MetadataBytes,
                    ..
                }
            ),
            "{name}: expected BudgetExceeded(MetadataBytes), got {err:?}"
        );
    }
}

#[test]
fn dng_opcode_list_1_2_3_truncated_and_inline_matrix() {
    let budget = strict_fuzz_budget();
    let tags = [
        (0xC740u16, "OpcodeList1"),
        (0xC741u16, "OpcodeList2"),
        (0xC74Eu16, "OpcodeList3"),
    ];

    for (tag, label) in tags {
        for big_endian in [false, true] {
            for big_tiff in [false, true] {
                let ctx = format!("{label} be={big_endian} bigtiff={big_tiff}");

                // 0..=3 bytes: missing 4-byte opcode_count header -> must reject in preflight.
                for len in 0..=3u64 {
                    let bytes = build_dng_opcode_list_tiff(
                        tag,
                        len,
                        &[0u8; 4][..len as usize],
                        big_endian,
                        big_tiff,
                    );
                    assert_rejected_safely(
                        check_container_preflight(&bytes, &budget),
                        &format!("{ctx} trunc len={len}"),
                    );
                }

                // 4-byte inline count=0 is a valid empty opcode list at preflight level.
                let empty_ok =
                    build_dng_opcode_list_tiff(tag, 4, &[0, 0, 0, 0], big_endian, big_tiff);
                let report = check_container_preflight(&empty_ok, &budget)
                    .unwrap_or_else(|e| panic!("{ctx} inline count=0 should pass preflight: {e}"));
                assert_preflight_within_budget(&report, &budget, &ctx);

                // Inline count >= 1 cannot fit even one 16-byte opcode header (4 + 16 = 20 > 8).
                let inline_lens: &[u64] = if big_tiff { &[4, 5, 7, 8] } else { &[4] };
                for &len in inline_lens {
                    for bad_count in [1u32, 2, 0x7FFF_FFFF, u32::MAX] {
                        let mut payload = [0u8; 8];
                        payload[..4].copy_from_slice(&bad_count.to_be_bytes());
                        let bytes = build_dng_opcode_list_tiff(
                            tag,
                            len,
                            &payload[..len as usize],
                            big_endian,
                            big_tiff,
                        );
                        assert_rejected_safely(
                            check_container_preflight(&bytes, &budget),
                            &format!("{ctx} inline len={len} count={bad_count}"),
                        );
                    }
                }

                // Out-of-line truncated payload and overflowing opcode_count.
                let ool_trunc = build_dng_opcode_list_tiff(
                    tag,
                    19,
                    &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    big_endian,
                    big_tiff,
                );
                assert_rejected_safely(
                    check_container_preflight(&ool_trunc, &budget),
                    &format!("{ctx} ool 19B count=1"),
                );

                let ool_short =
                    build_dng_opcode_list_tiff(tag, 64, &[0, 0, 0, 1], big_endian, big_tiff);
                assert_rejected_safely(
                    check_container_preflight(&ool_short, &budget),
                    &format!("{ctx} ool short 64B"),
                );

                // Out-of-line 20B with count=1 and param_size=u32::MAX (must never panic).
                let mut ool_param = vec![0u8; 20];
                ool_param[0..4].copy_from_slice(&1u32.to_be_bytes());
                ool_param[4..8].copy_from_slice(&9u32.to_be_bytes()); // GainMap opcode id
                ool_param[8..12].copy_from_slice(&0x0103_0000u32.to_be_bytes());
                ool_param[16..20].copy_from_slice(&u32::MAX.to_be_bytes());
                let ool_param_tiff =
                    build_dng_opcode_list_tiff(tag, 20, &ool_param, big_endian, big_tiff);
                if let Ok(r) = check_container_preflight(&ool_param_tiff, &budget) {
                    assert_preflight_within_budget(&r, &budget, &ctx);
                }
                assert_rejected_safely(
                    decode_auto(&ool_param_tiff, &budget),
                    &format!("{ctx} ool param_size=u32::MAX"),
                );
            }
        }
    }
}

fn tight_replay_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 16_384,
        max_live_bytes: 512 * 1024,
        max_total_bytes: 1024 * 1024,
        max_wall_ms: 1_000,
        max_frames: 4,
        max_ifd_entries: 32,
        max_scans: 4,
        max_decompressed_ratio: 16,
        max_chunk_bytes: 128 * 1024,
        max_recursion_depth: 4,
        max_bytes_read: 256 * 1024,
        max_range_requests: 512,
        max_metadata_bytes: 1024,
        max_tile_count: 16,
    }
}

#[test]
fn replay_fuzz_probe_corpus() {
    let budget = strict_fuzz_budget();
    let tight = tight_replay_budget();

    for (name, bytes) in read_corpus_dir("fuzz_probe") {
        let _ = sniff_container(&bytes);
        let _ = is_avif_brand(&bytes);
        for b in [&budget, &tight] {
            if let Ok(r) = check_container_preflight(&bytes, b) {
                assert_preflight_within_budget(&r, b, &name);
            }
            if let Ok(r) = check_container_prefix_preflight(&bytes, false, b) {
                assert_preflight_within_budget(&r, b, &name);
            }
        }
        let metered = MeteredSource::new(StreamSource::new(Cursor::new(&bytes)));
        if let Ok(r) = check_source_preflight(&metered, &budget) {
            assert_preflight_within_budget(&r, &budget, &name);
        }
        assert!(metered.meter().snapshot().bytes_read <= PREFLIGHT_HEADER_WINDOW as u64);
    }
}

#[test]
fn hdr_prefix_and_pnm_header_metadata_budget_regressions() {
    let tight = ResourceBudget {
        max_metadata_bytes: 1024,
        ..strict_fuzz_budget()
    };

    // Unterminated Radiance HDR header line in an incomplete streaming prefix
    // (discovered by `fuzz_probe`): 1024 bytes is accepted, 1025 must fail closed
    // with BudgetKind::MetadataBytes instead of returning metadata_bytes = 1025.
    let mut hdr_ok = b"#?RADIANCE\n".to_vec();
    hdr_ok.resize(1024, b'A');
    let rep = check_container_prefix_preflight(&hdr_ok, false, &tight)
        .expect("1024-byte incomplete HDR header fits max_metadata_bytes=1024");
    assert_eq!(rep.metadata_bytes, 1024);

    let mut hdr_over = hdr_ok;
    hdr_over.push(b'A');
    assert!(
        matches!(
            check_container_prefix_preflight(&hdr_over, false, &tight),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ),
        "1025-byte unterminated HDR prefix must fail MetadataBytes"
    );

    // PNM P6 header whose final `255\n` pushes `data_offset` past `max_metadata_bytes` (1028 > 1024).
    let mut pnm = b"P6\n1 1\n#".to_vec();
    pnm.resize(1023, b'c');
    pnm.extend_from_slice(b"\n255\n\x01\x02\x03");
    assert!(
        matches!(
            check_container_preflight(&pnm, &tight),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ),
        "PNM header with data_offset=1028 must fail MetadataBytes"
    );

    // PAM P7 header whose `ENDHDR\n` lands at index 1024 (`data_offset` = 1025 > 1024).
    let pam_head = b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 1\nMAXVAL 255\nTUPLTYPE GRAYSCALE\n#";
    let pam_tail = b"\nENDHDR\n";
    let mut pam = pam_head.to_vec();
    pam.resize(1025 - pam_tail.len(), b'c');
    pam.extend_from_slice(pam_tail);
    pam.push(0x7f);
    assert!(
        matches!(
            check_container_preflight(&pam, &tight),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ),
        "PAM header with data_offset=1025 must fail MetadataBytes"
    );

    // Exact 1024-byte PAM header still succeeds.
    let mut pam_ok = pam_head.to_vec();
    pam_ok.resize(1024 - pam_tail.len(), b'c');
    pam_ok.extend_from_slice(pam_tail);
    pam_ok.push(0x7f);
    let rep = check_container_preflight(&pam_ok, &tight)
        .expect("1024-byte PAM header fits max_metadata_bytes=1024");
    assert_eq!(rep.metadata_bytes, 1024);

    // QOI fixed 14-byte header reported as `metadata_bytes: 14` must also honor `max_metadata_bytes`.
    let qoi = b"qoif\x00\x00\x00\x01\x00\x00\x00\x01\x03\x00";
    let qoi_tight = ResourceBudget {
        max_metadata_bytes: 13,
        ..strict_fuzz_budget()
    };
    assert!(matches!(
        check_container_prefix_preflight(qoi, false, &qoi_tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Farbfeld (16B) and incomplete farbfeld/DDS/PSD prefixes must honor `max_metadata_bytes`.
    for (prefix, limit) in [
        (
            b"farbfeld\x00\x00\x00\x01\x00\x00\x00\x01".as_slice(),
            15u64,
        ),
        (b"farbfeld\x00\x00".as_slice(), 9u64),
        (b"DDS \x7c\x00\x00\x00".as_slice(), 7u64),
        (b"8BPS\x00\x01\0\0\0\0".as_slice(), 9u64),
    ] {
        let tight = ResourceBudget {
            max_metadata_bytes: limit,
            ..strict_fuzz_budget()
        };
        assert!(matches!(
            check_container_prefix_preflight(prefix, false, &tight),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::MetadataBytes,
                ..
            })
        ));
    }
}

#[cfg(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
    feature = "raw",
    feature = "tiff",
    feature = "webp",
    feature = "exr",
    feature = "gif",
    feature = "dng",
    feature = "bmp",
    feature = "tga",
    feature = "hdr",
    feature = "ico",
    feature = "avif",
    feature = "farbfeld",
    feature = "dds",
    feature = "psd",
))]
mod all_formats {
    use super::*;
    use libimg_codec::{
        AvifBitDepth, AvifEncodeOptions, CodecFormat, GifDisposal, GifFrameInput, IcoEntryInput,
        IcoPayloadFormat, decode_avif, decode_bmp, decode_camera_raw, decode_dds, decode_dng,
        decode_exr, decode_farbfeld, decode_gif, decode_gif_frames, decode_hdr, decode_ico,
        decode_ico_entries, decode_jpeg, decode_png, decode_pnm, decode_psd, decode_qoi,
        decode_tga, decode_tiff, decode_tiff_pages, decode_webp, decode_webp_frames,
        encode_avif_with_options, encode_bmp, encode_dds, encode_exr, encode_farbfeld,
        encode_gif_frames, encode_hdr, encode_ico_entries, encode_pam, encode_png, encode_pnm,
        encode_qoi, encode_tga, encode_tiff, encode_webp,
    };
    use libimg_core::{BitDepth, CfaPattern, ImageSpec, PixelFormat};
    use libimg_io::SliceSource;
    use libimg_raw::{
        CameraProfile, DemosaicAlgorithm, DevelopParams, DngCompression, DngEndianness,
        DngMetadata, DngWriteOptions, RawMosaicBuffer, RawPackFormat, RawUnpackParams,
        decode_camera_raw_source, decode_dng_roi_source, decode_dng_source, develop_raw,
        encode_dng, looks_like_camera_raw, looks_like_dng, preflight_camera_raw_prefix,
        preflight_camera_raw_source, preflight_dng_source, unpack_raw_bayer,
    };
    use libimg_test::containers::{JpegMode, JpegSubsampling, encode_jpeg_synthetic};
    use libimg_test::fuzz::truncate_bytes;
    use libimg_test::generators::random_rgba_u8;

    /// Clean-room synthetic color matrix copied from `configs/cameras/synthetic_apsc_14bit.toml`.
    const SYNTHETIC_CM1: [[f32; 3]; 3] = [
        [1.25, -0.15, -0.10],
        [-0.20, 1.35, -0.15],
        [-0.05, -0.25, 1.30],
    ];

    fn decode_explicit(
        fmt: CodecFormat,
        bytes: &[u8],
        budget: &ResourceBudget,
    ) -> libimg_core::ImgResult<DecodedImage> {
        match fmt {
            CodecFormat::Png => decode_png(bytes, budget),
            CodecFormat::Jpeg => decode_jpeg(bytes, budget),
            CodecFormat::Pnm => decode_pnm(bytes, budget),
            CodecFormat::Qoi => decode_qoi(bytes, budget),
            CodecFormat::Tiff => decode_tiff(bytes, budget),
            CodecFormat::Webp => decode_webp(bytes, budget),
            CodecFormat::Exr => decode_exr(bytes, budget),
            CodecFormat::Gif => decode_gif(bytes, budget),
            CodecFormat::Dng => decode_dng(bytes, budget),
            CodecFormat::Bmp => decode_bmp(bytes, budget),
            CodecFormat::Tga => decode_tga(bytes, budget),
            CodecFormat::Hdr => decode_hdr(bytes, budget),
            CodecFormat::Ico => decode_ico(bytes, budget),
            CodecFormat::Avif => decode_avif(bytes, budget),
            CodecFormat::Farbfeld => decode_farbfeld(bytes, budget),
            CodecFormat::Dds => decode_dds(bytes, budget),
            CodecFormat::Psd => decode_psd(bytes, budget),
            CodecFormat::Raw => decode_camera_raw(bytes, budget),
            #[cfg(feature = "jxl")]
            CodecFormat::Jxl => libimg_codec::decode_jxl(bytes, budget),
        }
    }

    fn exercise_multi(fmt: CodecFormat, bytes: &[u8], budget: &ResourceBudget, ctx: &str) {
        match fmt {
            CodecFormat::Gif => {
                if let Ok(frames) = decode_gif_frames(bytes, budget) {
                    assert!(frames.len() <= budget.max_frames as usize);
                    for f in &frames {
                        assert_decoded_within_budget(&f.image, budget, ctx);
                    }
                }
            }
            CodecFormat::Tiff => {
                if let Ok(pages) = decode_tiff_pages(bytes, budget) {
                    assert!(pages.len() <= budget.max_frames as usize);
                    for p in &pages {
                        assert_decoded_within_budget(p, budget, ctx);
                    }
                }
            }
            CodecFormat::Webp => {
                if let Ok(frames) = decode_webp_frames(bytes, budget) {
                    assert!(frames.len() <= budget.max_frames as usize);
                    for f in &frames {
                        assert_decoded_within_budget(f, budget, ctx);
                    }
                }
            }
            CodecFormat::Ico => {
                if let Ok(entries) = decode_ico_entries(bytes, budget) {
                    assert!(entries.len() <= budget.max_frames as usize);
                    for e in &entries {
                        assert_decoded_within_budget(e, budget, ctx);
                    }
                }
            }
            _ => {}
        }
    }

    fn build_synthetic_dng(opts: DngWriteOptions, pattern: CfaPattern) -> Vec<u8> {
        let (w, h) = (8u32, 8u32);
        let samples: Vec<u16> = (0..(w * h))
            .map(|i| 512 + ((i * 211) % 15_000) as u16)
            .collect();
        let mosaic = RawMosaicBuffer::new(w, h, pattern, BitDepth::B14, samples).unwrap();
        let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
        meta.black_level = Some([512.0; 4]);
        meta.white_level = Some([16_383.0; 4]);
        meta.as_shot_neutral = Some([0.5, 1.0, 0.625]);
        meta.color_matrix_1 = Some(SYNTHETIC_CM1);
        encode_dng(&mosaic, &meta, &opts).unwrap()
    }

    fn build_all_17_seeds() -> Vec<(&'static str, CodecFormat, usize, Vec<u8>)> {
        let (w, h) = (8u32, 8u32);
        let rgba = random_rgba_u8(w, h, 0x55AA_1234);
        let rgba2 = random_rgba_u8(w, h, 0x55AA_5678);
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let rgba_f32: Vec<u8> = rgba
            .iter()
            .flat_map(|&b| (f32::from(b) / 255.0).to_ne_bytes())
            .collect();

        let rgba_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
        let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let f32_spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();

        let avif = encode_avif_with_options(
            &rgba_spec,
            &rgba,
            AvifEncodeOptions {
                quality: 60.0,
                alpha_quality: 60.0,
                speed: 10,
                bit_depth: AvifBitDepth::Eight,
            },
        )
        .unwrap();

        let gif = encode_gif_frames(
            w as u16,
            h as u16,
            &[
                GifFrameInput {
                    rgba8: &rgba,
                    delay_cs: 4,
                    disposal: GifDisposal::Keep,
                },
                GifFrameInput {
                    rgba8: &rgba2,
                    delay_cs: 4,
                    disposal: GifDisposal::Previous,
                },
            ],
            true,
        )
        .unwrap();

        let ico = encode_ico_entries(&[
            IcoEntryInput {
                spec: &rgba_spec,
                data: &rgba,
                payload: IcoPayloadFormat::Png,
            },
            IcoEntryInput {
                spec: &rgba_spec,
                data: &rgba2,
                payload: IcoPayloadFormat::Bmp,
            },
        ])
        .unwrap();

        let dng_uncomp = build_synthetic_dng(DngWriteOptions::default(), CfaPattern::Rggb);
        let dng_ljpeg = build_synthetic_dng(
            DngWriteOptions {
                endianness: DngEndianness::Big,
                compression: DngCompression::LosslessJpeg,
                ljpeg_predictor: 1,
                ljpeg_two_component: true,
                tile_size: Some((4, 4)),
                emit_subifd_preview: true,
                ..DngWriteOptions::default()
            },
            CfaPattern::Bggr,
        );
        let dng_deflate = build_synthetic_dng(
            DngWriteOptions {
                compression: DngCompression::Deflate,
                tiff_predictor: 2,
                ..DngWriteOptions::default()
            },
            CfaPattern::Grbg,
        );

        vec![
            (
                "png",
                CodecFormat::Png,
                8,
                encode_png(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "jpeg_base",
                CodecFormat::Jpeg,
                2,
                encode_jpeg_synthetic(8, 8, JpegSubsampling::S420, JpegMode::BaselineSof0, 0, &rgb),
            ),
            (
                "jpeg_prog",
                CodecFormat::Jpeg,
                2,
                encode_jpeg_synthetic(
                    8,
                    8,
                    JpegSubsampling::S444,
                    JpegMode::ProgressiveSof2,
                    1,
                    &rgb,
                ),
            ),
            (
                "pnm_p6",
                CodecFormat::Pnm,
                2,
                encode_pnm(&rgb_spec, &rgb).unwrap(),
            ),
            (
                "pnm_pam",
                CodecFormat::Pnm,
                2,
                encode_pam(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "qoi",
                CodecFormat::Qoi,
                4,
                encode_qoi(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "tiff",
                CodecFormat::Tiff,
                4,
                encode_tiff(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "webp",
                CodecFormat::Webp,
                12,
                encode_webp(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "exr",
                CodecFormat::Exr,
                4,
                encode_exr(&f32_spec, &rgba_f32).unwrap(),
            ),
            ("gif", CodecFormat::Gif, 6, gif),
            ("dng_uncomp", CodecFormat::Dng, 4, dng_uncomp),
            ("dng_ljpeg", CodecFormat::Dng, 4, dng_ljpeg),
            ("dng_deflate", CodecFormat::Dng, 4, dng_deflate),
            (
                "bmp",
                CodecFormat::Bmp,
                2,
                encode_bmp(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "tga",
                CodecFormat::Tga,
                0,
                encode_tga(&rgba_spec, &rgba).unwrap(),
            ),
            (
                "hdr",
                CodecFormat::Hdr,
                10,
                encode_hdr(&f32_spec, &rgba_f32).unwrap(),
            ),
            ("ico", CodecFormat::Ico, 4, ico),
            ("avif", CodecFormat::Avif, 12, avif),
            ("farbfeld", CodecFormat::Farbfeld, 8, {
                let ff_spec =
                    ImageSpec::new(rgba_spec.width, rgba_spec.height, PixelFormat::RGBA16).unwrap();
                let ff_data: Vec<u8> = rgba
                    .iter()
                    .flat_map(|&b| (u16::from(b) * 257).to_ne_bytes())
                    .collect();
                encode_farbfeld(&ff_spec, &ff_data).unwrap()
            }),
            (
                "dds_dx10_rgba8",
                CodecFormat::Dds,
                4,
                encode_dds(&rgba_spec, &rgba).unwrap(),
            ),
            ("dds_bc7", CodecFormat::Dds, 4, {
                let mut d = Vec::with_capacity(148 + 16);
                d.extend_from_slice(b"DDS ");
                for f in [124u32, 0x8_1007, 4, 4, 16, 0, 1] {
                    d.extend_from_slice(&f.to_le_bytes());
                }
                d.extend_from_slice(&[0u8; 44]);
                d.extend_from_slice(&32u32.to_le_bytes());
                d.extend_from_slice(&4u32.to_le_bytes());
                d.extend_from_slice(b"DX10");
                d.extend_from_slice(&[0u8; 20]);
                d.extend_from_slice(&0x1000u32.to_le_bytes());
                d.extend_from_slice(&[0u8; 16]);
                for f in [98u32, 3, 0, 1, 1] {
                    d.extend_from_slice(&f.to_le_bytes());
                }
                d.extend_from_slice(&[
                    0x40, 0x55, 0xAA, 0x33, 0xCC, 0x11, 0xEE, 0x77, 0x10, 0x32, 0x54, 0x76, 0x98,
                    0xBA, 0xDC, 0xFE,
                ]);
                d
            }),
            ("psd_zip", CodecFormat::Psd, 4, {
                let mut planar = Vec::with_capacity(rgba.len());
                for ch in 0..4 {
                    for px in rgba.as_chunks::<4>().0 {
                        planar.push(px[ch]);
                    }
                }
                let z = zlib_compress(&planar);
                let mut p = Vec::with_capacity(40 + z.len());
                p.extend_from_slice(b"8BPS\x00\x01\0\0\0\0\0\0\x00\x04");
                p.extend_from_slice(&rgba_spec.height.to_be_bytes());
                p.extend_from_slice(&rgba_spec.width.to_be_bytes());
                p.extend_from_slice(&8u16.to_be_bytes());
                p.extend_from_slice(&3u16.to_be_bytes());
                p.extend_from_slice(&[0u8; 12]);
                p.extend_from_slice(&2u16.to_be_bytes());
                p.extend_from_slice(&z);
                p
            }),
        ]
    }

    #[test]
    fn all_17_formats_truncation_and_deterministic_mutation_sweep() {
        let budget = strict_fuzz_budget();
        let seeds = build_all_17_seeds();

        for (idx, (name, fmt, prefix, bytes)) in seeds.iter().enumerate() {
            // Baseline valid seed must decode cleanly and honor budget.
            let (auto_fmt, auto_img) = decode_auto(bytes, &budget)
                .unwrap_or_else(|e| panic!("{name}: baseline decode_auto failed: {e}"));
            assert_eq!(auto_fmt, *fmt, "{name}: unexpected sniffed format");
            assert_decoded_within_budget(&auto_img, &budget, name);
            exercise_multi(*fmt, bytes, &budget, name);

            // B10 mid-entropy truncations: 0, 1, 1%, 25%, 50%, 75%, 99%, len - 1.
            let cuts = [
                0,
                1,
                bytes.len() / 100,
                bytes.len() / 4,
                bytes.len() / 2,
                (bytes.len() * 3) / 4,
                (bytes.len() * 99) / 100,
                bytes.len().saturating_sub(1),
            ];
            for cut in cuts {
                let trunc = truncate_bytes(bytes, cut);
                if let Ok(r) = check_container_preflight(&trunc, &budget) {
                    assert_preflight_within_budget(&r, &budget, name);
                }
                if let Ok(r) = check_container_prefix_preflight(&trunc, false, &budget) {
                    assert_preflight_within_budget(&r, &budget, name);
                }
                if let Ok((_, img)) = decode_auto(&trunc, &budget) {
                    assert_decoded_within_budget(&img, &budget, name);
                }
                if let Ok(img) = decode_explicit(*fmt, &trunc, &budget) {
                    assert_decoded_within_budget(&img, &budget, name);
                }
                exercise_multi(*fmt, &trunc, &budget, name);
            }

            // Valid-header-preserving deterministic mutations (32 per seed).
            for iter in 0..32u64 {
                let seed = 0x6879_0000_0000u64 ^ ((idx as u64) << 16) ^ iter;
                let mutated = mutate_bytes(bytes, seed, *prefix);
                if let Ok(r) = check_container_preflight(&mutated, &budget) {
                    assert_preflight_within_budget(&r, &budget, name);
                }
                if let Ok((_, img)) = decode_auto(&mutated, &budget) {
                    assert_decoded_within_budget(&img, &budget, name);
                }
                if let Ok(img) = decode_explicit(*fmt, &mutated, &budget) {
                    assert_decoded_within_budget(&img, &budget, name);
                }
                if iter < 8 {
                    exercise_multi(*fmt, &mutated, &budget, name);
                }
            }
        }
    }

    #[test]
    fn dng_raw_unpack_and_camera_toml_pathological_seeds() {
        let budget = strict_fuzz_budget();
        let dng_bytes = build_synthetic_dng(
            DngWriteOptions {
                compression: DngCompression::LosslessJpeg,
                emit_subifd_preview: true,
                ..DngWriteOptions::default()
            },
            CfaPattern::Gbrg,
        );
        let src = SliceSource::new(&dng_bytes);
        let dng = decode_dng_source(&src, &budget).unwrap();

        // Extreme / overflowing ROIs must be rejected cleanly.
        for rect in [
            (0, 0, 0, 0),
            (0, 0, 0, 4),
            (0, 0, 4, 0),
            (u32::MAX, 0, 1, 1),
            (0, u32::MAX, 1, 1),
            (0, 0, u32::MAX, u32::MAX),
            (7, 7, 2, 2),
            (8, 0, 1, 1),
        ] {
            assert_rejected_safely(
                decode_dng_roi_source(&src, rect, &budget),
                &format!("dng roi {rect:?}"),
            );
        }
        // Valid odd-offset ROI succeeds.
        let roi = decode_dng_roi_source(&src, (1, 1, 3, 5), &budget).unwrap();
        assert_eq!((roi.width(), roi.height()), (3, 5));

        // Pathological DevelopParams (NaN, Inf, inverted black/white, zero WB, singular matrix).
        let base = DevelopParams::from_dng_metadata(&dng.metadata, None).unwrap();
        let bad_params = [
            DevelopParams {
                black_level: [f32::NAN, 0.0, 0.0, 0.0],
                ..base.clone()
            },
            DevelopParams {
                white_level: [f32::INFINITY; 4],
                ..base.clone()
            },
            DevelopParams {
                black_level: [1000.0; 4],
                white_level: [1000.0; 4],
                ..base.clone()
            },
            DevelopParams {
                as_shot_neutral: [0.0, 1.0, 1.0],
                ..base.clone()
            },
            DevelopParams {
                as_shot_neutral: [-0.5, 1.0, 1.0],
                ..base.clone()
            },
            DevelopParams {
                color_matrix_1: [[0.0; 3]; 3],
                ..base.clone()
            },
            DevelopParams {
                color_matrix_1: [
                    [f32::MAX, 0.0, 0.0],
                    [0.0, f32::MAX, 0.0],
                    [0.0, 0.0, f32::MAX],
                ],
                ..base.clone()
            },
        ];
        for (i, p) in bad_params.iter().enumerate() {
            if let Ok((spec, _, out)) = develop_raw(&dng.mosaic, p, &budget) {
                assert_eq!(out.len(), spec.buffer_bytes().unwrap(), "param {i}");
                assert!((out.len() as u64) <= budget.max_live_bytes, "param {i}");
            }
            if i < 6 {
                assert_rejected_safely(
                    develop_raw(&dng.mosaic, p, &budget),
                    &format!("bad DevelopParams[{i}]"),
                );
            }
        }

        // Packed RAW Bayer overflow & stride boundary cases.
        for (w, h, pack, stride) in [
            (0, 8, RawPackFormat::Packed12Be, None),
            (u32::MAX, u32::MAX, RawPackFormat::Packed12Le, None),
            (4096, 1, RawPackFormat::Packed14Be, None),
            (4, 4, RawPackFormat::Packed14Le, Some(0)),
            (4, 4, RawPackFormat::Packed12Be, Some(usize::MAX)),
            (4, 4, RawPackFormat::Unpacked16Le { bit_depth: 0 }, None),
            (4, 4, RawPackFormat::Unpacked16Be { bit_depth: 255 }, None),
        ] {
            let params = RawUnpackParams {
                width: w,
                height: h,
                pattern: CfaPattern::Rggb,
                pack,
                row_stride_bytes: stride,
            };
            assert_rejected_safely(
                unpack_raw_bayer(&[0u8; 64], params, &budget),
                &format!("unpack {w}x{h} {pack:?} stride={stride:?}"),
            );
        }

        // CameraProfile TOML pathological inputs (must never panic).
        let valid_toml =
            std::fs::read_to_string(repo_root().join("configs/cameras/synthetic_apsc_14bit.toml"))
                .unwrap();
        let prof = CameraProfile::from_toml_str(&valid_toml).unwrap();
        assert!(DevelopParams::from_camera_profile(&prof).is_ok());
        for bad in [
            "",
            "[[[[",
            "id = 'x'\nbit_depth = 999999\n",
            &valid_toml.replace("1.25", "nan"),
            &valid_toml.replace("16383.0", "inf"),
            &valid_toml.replace("0.5", "0.0"),
        ] {
            assert_rejected_safely(CameraProfile::from_toml_str(bad), "bad camera toml");
        }
    }

    #[test]
    fn replay_fuzz_decode_and_dng_corpora() {
        let budget = strict_fuzz_budget();
        let tight = tight_replay_budget();
        let all_fmts = [
            CodecFormat::Png,
            CodecFormat::Jpeg,
            CodecFormat::Pnm,
            CodecFormat::Qoi,
            CodecFormat::Tiff,
            CodecFormat::Webp,
            CodecFormat::Exr,
            CodecFormat::Gif,
            CodecFormat::Dng,
            CodecFormat::Bmp,
            CodecFormat::Tga,
            CodecFormat::Hdr,
            CodecFormat::Ico,
            CodecFormat::Avif,
            CodecFormat::Farbfeld,
            CodecFormat::Dds,
            CodecFormat::Psd,
            CodecFormat::Raw,
        ];

        for (name, bytes) in read_corpus_dir("fuzz_decode") {
            if let Ok((fmt, img)) = decode_auto(&bytes, &budget) {
                assert_decoded_within_budget(&img, &budget, &name);
                exercise_multi(fmt, &bytes, &budget, &name);
            }
            if let Some((&sel, tail)) = bytes.split_first() {
                let fmt = all_fmts[(sel as usize & 0x1F) % all_fmts.len()];
                let active = if sel & 0x80 != 0 { &tight } else { &budget };
                let target = if sel & 0x40 != 0 { &bytes[..] } else { tail };
                if let Ok(img) = decode_explicit(fmt, target, active) {
                    assert_decoded_within_budget(&img, active, &name);
                }
                if sel & 0x20 != 0 {
                    exercise_multi(fmt, target, active, &name);
                }
                if sel & 0x10 != 0
                    && let Ok((_, img)) = decode_auto(tail, active)
                {
                    assert_decoded_within_budget(&img, active, &name);
                }
            }
        }

        for (name, bytes) in read_corpus_dir("fuzz_dng_parse") {
            let _ = looks_like_dng(&bytes);
            let src = SliceSource::new(&bytes);
            for b in [&budget, &tight] {
                if let Ok(meta) = preflight_dng_source(&src, b) {
                    assert!(meta.width > 0 && meta.width <= b.max_width, "{name}");
                    assert!(meta.height > 0 && meta.height <= b.max_height, "{name}");
                    assert!(
                        u64::from(meta.width) * u64::from(meta.height) <= b.max_pixels,
                        "{name}"
                    );
                }
            }
            if let Ok(dng) = decode_dng_source(&src, &budget) {
                for algo in [
                    DemosaicAlgorithm::Bilinear,
                    DemosaicAlgorithm::MalvarHeCutler,
                    DemosaicAlgorithm::Rcd,
                ] {
                    if let Ok(mut p) = DevelopParams::from_dng_metadata(&dng.metadata, None) {
                        p.algorithm = algo;
                        if let Ok((spec, _, out)) = develop_raw(&dng.mosaic, &p, &budget) {
                            assert_eq!(out.len(), spec.buffer_bytes().unwrap(), "{name}");
                            assert!((out.len() as u64) <= budget.max_live_bytes, "{name}");
                        }
                    }
                }
            }
            if let Ok(img) = decode_dng(&bytes, &budget) {
                assert_decoded_within_budget(&img, &budget, &name);
            }
            let _ = looks_like_camera_raw(&bytes);
            for b in [&budget, &tight] {
                if let Ok(meta) = preflight_camera_raw_source(&src, b) {
                    assert!(meta.width > 0 && meta.width <= b.max_width, "{name}");
                    assert!(meta.height > 0 && meta.height <= b.max_height, "{name}");
                    assert!(
                        u64::from(meta.width) * u64::from(meta.height) <= b.max_pixels,
                        "{name}"
                    );
                    assert!(meta.estimated_live_bytes <= b.max_live_bytes, "{name}");
                    assert!(meta.metadata_bytes <= b.max_metadata_bytes, "{name}");
                    assert!(meta.frames <= b.max_frames, "{name}");
                }
                if let Ok(pre) = preflight_camera_raw_prefix(&bytes, false, b) {
                    if let (Some(w), Some(h)) = (pre.width, pre.height) {
                        assert!(w > 0 && w <= b.max_width, "{name}");
                        assert!(h > 0 && h <= b.max_height, "{name}");
                        assert!(u64::from(w) * u64::from(h) <= b.max_pixels, "{name}");
                    }
                    assert!(pre.estimated_live_bytes <= b.max_live_bytes, "{name}");
                    assert!(pre.metadata_bytes <= b.max_metadata_bytes, "{name}");
                }
            }
            if let Ok(raw) = decode_camera_raw_source(&src, &budget) {
                let algos: &[DemosaicAlgorithm] =
                    if raw.metadata.cfa_pattern == CfaPattern::XTrans6x6 {
                        &[
                            DemosaicAlgorithm::XTransBilinear,
                            DemosaicAlgorithm::XTransDirectional,
                        ]
                    } else {
                        &[
                            DemosaicAlgorithm::Bilinear,
                            DemosaicAlgorithm::MalvarHeCutler,
                            DemosaicAlgorithm::Rcd,
                        ]
                    };
                for &algo in algos {
                    if let Ok(mut p) = DevelopParams::from_camera_raw_metadata(&raw.metadata, None)
                    {
                        p.algorithm = algo;
                        if let Ok((spec, _, out)) = develop_raw(&raw.mosaic, &p, &budget) {
                            assert_eq!(out.len(), spec.buffer_bytes().unwrap(), "{name}");
                            assert!((out.len() as u64) <= budget.max_live_bytes, "{name}");
                        }
                    }
                }
            }
            if let Ok(img) = decode_camera_raw(&bytes, &budget) {
                assert_decoded_within_budget(&img, &budget, &name);
            }
            if let Some((&0x7E, rest)) = bytes.split_first()
                && rest.len() >= 17
            {
                // Matches `fuzz_dng_parse`'s `Unstructured` LE header layout.
                let mode = rest[0];
                let w = u32::from_le_bytes([rest[1], rest[2], rest[3], rest[4]]);
                let h = u32::from_le_bytes([rest[5], rest[6], rest[7], rest[8]]);
                let (width, height) = if mode & 1 == 0 {
                    (w % 129, h % 129)
                } else {
                    (w, h)
                };
                let pattern = match rest[9] % 6 {
                    0 => CfaPattern::Rggb,
                    1 => CfaPattern::Bggr,
                    2 => CfaPattern::Grbg,
                    3 => CfaPattern::Gbrg,
                    4 => CfaPattern::XTrans6x6,
                    _ => CfaPattern::FourColor,
                };
                let depth = rest[11];
                let pack = match rest[10] % 6 {
                    0 => RawPackFormat::Packed12Be,
                    1 => RawPackFormat::Packed12Le,
                    2 => RawPackFormat::Packed14Be,
                    3 => RawPackFormat::Packed14Le,
                    4 => RawPackFormat::Unpacked16Le { bit_depth: depth },
                    _ => RawPackFormat::Unpacked16Be { bit_depth: depth },
                };
                let has_stride = rest[12] & 1 == 1;
                let stride = u32::from_le_bytes([rest[13], rest[14], rest[15], rest[16]]);
                let params = RawUnpackParams {
                    width,
                    height,
                    pattern,
                    pack,
                    row_stride_bytes: has_stride.then_some(stride as usize),
                };
                if let Ok(mosaic) = unpack_raw_bayer(&rest[17..], params, &budget) {
                    let byte_len = mosaic.samples.len() * 2;
                    assert!(mosaic.spec.width > 0 && mosaic.spec.width <= budget.max_width);
                    assert!(mosaic.spec.height > 0 && mosaic.spec.height <= budget.max_height);
                    assert!(
                        u64::from(mosaic.spec.width) * u64::from(mosaic.spec.height)
                            <= budget.max_pixels
                    );
                    assert_eq!(mosaic.spec.buffer_bytes().unwrap(), byte_len, "{name}");
                    assert!((byte_len as u64) <= budget.max_live_bytes, "{name}");
                }
            } else if let Some((&0x7F, rest)) = bytes.split_first()
                && rest.len() <= 16 * 1024
                && let Ok(text) = std::str::from_utf8(rest)
                && let Ok(profile) = CameraProfile::from_toml_str(text)
            {
                let _ = DevelopParams::from_camera_profile(&profile);
            }
        }
    }
}
