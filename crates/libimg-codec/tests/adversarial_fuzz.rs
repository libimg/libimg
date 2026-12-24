#![cfg(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
    feature = "raw",
    feature = "tiff",
    feature = "webp",
    feature = "exr",
    feature = "gif"
))]

use std::io::Cursor;

use image::codecs::openexr::OpenExrEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat};
use libimg_codec::{
    ContainerKind, check_container_prefix_preflight, check_container_preflight,
    check_source_preflight, decode_auto, decode_exr, decode_gif, decode_jpeg, decode_png,
    decode_pnm, decode_qoi, decode_tiff, decode_webp, encode_exr, encode_gif, encode_png,
    encode_qoi, encode_tiff, encode_webp, sniff_container,
};
use libimg_core::{BudgetKind, ImageSpec, ImgError, PixelFormat, ResourceBudget};
use libimg_io::{MeteredSource, StreamSource};
use libimg_testkit::containers::{
    JpegMode, JpegSubsampling, encode_jpeg_synthetic, inject_png_chunk_before_iend, png_chunk_crc,
    zlib_compress,
};
use libimg_testkit::fuzz::{
    assert_budget_exceeded, assert_rejected_safely, flip_bits, truncate_bytes,
};
use libimg_testkit::generators::SplitMix64;

fn build_synthetic_exr_uncompressed(
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    tile_size: Option<(u32, u32)>,
    compression: u8,
    use_f16: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x76, 0x2F, 0x31, 0x01]);
    let version_field: u32 = 2 | if tile_size.is_some() { 0x200 } else { 0 };
    out.extend_from_slice(&version_field.to_le_bytes());

    let push_attr = |buf: &mut Vec<u8>, name: &str, ty: &str, payload: &[u8]| {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(ty.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    };

    let mut ch = Vec::new();
    let ptype: i32 = if use_f16 { 1 } else { 2 };
    for cname in [b"A", b"B", b"G", b"R"] {
        ch.extend_from_slice(cname);
        ch.push(0);
        ch.extend_from_slice(&ptype.to_le_bytes());
        ch.extend_from_slice(&[0u8; 4]);
        ch.extend_from_slice(&1i32.to_le_bytes());
        ch.extend_from_slice(&1i32.to_le_bytes());
    }
    ch.push(0);
    push_attr(&mut out, "channels", "chlist", &ch);
    push_attr(&mut out, "compression", "compression", &[compression]);

    let mut dw = Vec::with_capacity(16);
    dw.extend_from_slice(&origin_x.to_le_bytes());
    dw.extend_from_slice(&origin_y.to_le_bytes());
    dw.extend_from_slice(&(origin_x + width as i32 - 1).to_le_bytes());
    dw.extend_from_slice(&(origin_y + height as i32 - 1).to_le_bytes());
    push_attr(&mut out, "dataWindow", "box2i", &dw);
    push_attr(&mut out, "displayWindow", "box2i", &dw);
    push_attr(&mut out, "lineOrder", "lineOrder", &[0]);
    push_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    push_attr(&mut out, "screenWindowCenter", "v2f", &[0u8; 8]);
    push_attr(
        &mut out,
        "screenWindowWidth",
        "float",
        &1.0f32.to_le_bytes(),
    );
    if let Some((tx, ty)) = tile_size {
        let mut td = Vec::with_capacity(9);
        td.extend_from_slice(&tx.to_le_bytes());
        td.extend_from_slice(&ty.to_le_bytes());
        td.push(0);
        push_attr(&mut out, "tiles", "tiledesc", &td);
    }
    out.push(0);

    let chunk_count: usize = if let Some((tx, ty)) = tile_size {
        (width.div_ceil(tx) * height.div_ceil(ty)) as usize
    } else {
        let lpb = match compression {
            0..=2 => 1,
            3 | 5 => 16,
            4 | 6..=8 | 10 => 32,
            9 | 11 => 256,
            _ => 1,
        };
        height.div_ceil(lpb) as usize
    };
    let table_start = out.len();
    out.resize(table_start + chunk_count * 8, 0);
    for idx in 0..chunk_count {
        let chunk_off = out.len() as u64;
        out[table_start + idx * 8..table_start + (idx + 1) * 8]
            .copy_from_slice(&chunk_off.to_le_bytes());
        if tile_size.is_some() {
            out.extend_from_slice(&[0u8; 20]);
        } else {
            out.extend_from_slice(&(origin_y + idx as i32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    out
}

#[test]
fn adversarial_png_jpeg_qoi_pnm_bombs_and_sub_64kib_source_abort() {
    let tight = ResourceBudget {
        max_width: 1024,
        max_height: 1024,
        max_pixels: 512 * 512,
        max_live_bytes: 1024 * 1024,
        max_decompressed_ratio: 16,
        max_frames: 4,
        max_scans: 4,
        max_metadata_bytes: 256,
        max_ifd_entries: 8,
        max_tile_count: 16,
        ..ResourceBudget::default()
    };

    // 1. PNG 100k x 100k bomb + StreamSource < 64 KiB read bound check.
    let mut png_dim = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_dim.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
    png_dim.extend_from_slice(&vec![0u8; 128 * 1024]); // large trailing body must NOT be read
    png_dim.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    assert_eq!(sniff_container(&png_dim), ContainerKind::Png);

    let metered = MeteredSource::new(StreamSource::new(Cursor::new(png_dim.clone())));
    let err_src = check_source_preflight(&metered, &tight).unwrap_err();
    assert_budget_exceeded(&err_src, BudgetKind::Width);
    assert!(
        metered.meter().snapshot().bytes_read <= 65536,
        "bomb preflight read {} > 64 KiB",
        metered.meter().snapshot().bytes_read
    );

    // 2. PNG zlib inflation ratio bomb.
    let zero_spec = ImageSpec::new(512, 512, PixelFormat::RGBA8).unwrap();
    let png_zlib_bomb = encode_png(&zero_spec, &vec![0u8; 512 * 512 * 4]).unwrap();
    let err_live = check_container_preflight(&png_zlib_bomb, &tight).unwrap_err();
    assert_budget_exceeded(&err_live, BudgetKind::LiveBytes);
    let ratio_budget = ResourceBudget {
        max_live_bytes: 2 * 1024 * 1024,
        ..tight
    };
    let err_ratio = check_container_preflight(&png_zlib_bomb, &ratio_budget).unwrap_err();
    assert_budget_exceeded(&err_ratio, BudgetKind::DecompressedRatio);

    // 3. PNG iCCP profile zlib bomb before IDAT.
    let small_spec = ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap();
    let small_png = encode_png(&small_spec, &[42u8; 8 * 8 * 4]).unwrap();
    let idat_pos = small_png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    let mut iccp_payload = b"icc\0\x00".to_vec();
    iccp_payload.extend_from_slice(&zlib_compress(&vec![0u8; 64 * 1024]));
    let mut png_iccp = Vec::new();
    png_iccp.extend_from_slice(&small_png[..idat_pos]);
    png_iccp.extend_from_slice(&png_chunk_crc(b"iCCP", &iccp_payload));
    png_iccp.extend_from_slice(&small_png[idat_pos..]);
    assert_rejected_safely(decode_png(&png_iccp, &tight), "PNG iCCP bomb");

    // 4. APNG frame count bomb (`acTL num_frames = 50 > max_frames(4)`).
    let mut actl = Vec::new();
    actl.extend_from_slice(&50u32.to_be_bytes());
    actl.extend_from_slice(&0u32.to_be_bytes());
    let apng_bomb = inject_png_chunk_before_iend(&small_png, b"acTL", &actl);
    let err_apng = check_container_preflight(&apng_bomb, &tight).unwrap_err();
    assert_budget_exceeded(&err_apng, BudgetKind::Frames);

    // 5. JPEG width & height bombs + QOI & PNM dimension/metadata bombs.
    let mut jpg_dim = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 11, 8];
    jpg_dim.extend_from_slice(&65_000u16.to_be_bytes());
    jpg_dim.extend_from_slice(&65_000u16.to_be_bytes());
    jpg_dim.extend_from_slice(&[1, 1, 0x11, 0, 0xFF, 0xD9]);
    assert_budget_exceeded(
        &check_container_preflight(&jpg_dim, &tight).unwrap_err(),
        BudgetKind::Width,
    );
    assert_rejected_safely(decode_jpeg(&jpg_dim, &tight), "JPEG 65k SOF0");

    let mut jpg_tall = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 11, 8];
    jpg_tall.extend_from_slice(&65_000u16.to_be_bytes());
    jpg_tall.extend_from_slice(&16u16.to_be_bytes());
    jpg_tall.extend_from_slice(&[1, 1, 0x11, 0, 0xFF, 0xD9]);
    assert_budget_exceeded(
        &check_container_preflight(&jpg_tall, &tight).unwrap_err(),
        BudgetKind::Height,
    );

    let mut qoi_dim = b"qoif".to_vec();
    qoi_dim.extend_from_slice(&100_000u32.to_be_bytes());
    qoi_dim.extend_from_slice(&100_000u32.to_be_bytes());
    qoi_dim.extend_from_slice(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    assert_budget_exceeded(
        &decode_qoi(&qoi_dim, &tight).unwrap_err(),
        BudgetKind::Width,
    );

    assert_budget_exceeded(
        &decode_pnm(b"P6\n100000 100000\n255\n", &tight).unwrap_err(),
        BudgetKind::Width,
    );
    let mut pnm_comment = b"P5\n# ".to_vec();
    pnm_comment.extend(std::iter::repeat_n(b'A', 1024));
    pnm_comment.extend_from_slice(b"\n2 2\n255\n\x00\x00\x00\x00");
    assert_budget_exceeded(
        &decode_pnm(&pnm_comment, &tight).unwrap_err(),
        BudgetKind::MetadataBytes,
    );
}

#[test]
fn adversarial_tiff_cycles_isobmff_and_exr_piz_tiled_preflight() {
    // 1. TIFF cyclic `next_ifd` and cyclic SubIFD pointers caught by `CycleGuard`.
    let mut tiff_cycle = Vec::new();
    tiff_cycle.extend_from_slice(b"II*\0");
    tiff_cycle.extend_from_slice(&8u32.to_le_bytes());
    tiff_cycle.extend_from_slice(&1u16.to_le_bytes());
    tiff_cycle.extend_from_slice(&256u16.to_le_bytes());
    tiff_cycle.extend_from_slice(&4u16.to_le_bytes());
    tiff_cycle.extend_from_slice(&1u32.to_le_bytes());
    tiff_cycle.extend_from_slice(&16u32.to_le_bytes());
    tiff_cycle.extend_from_slice(&8u32.to_le_bytes());
    assert!(matches!(
        check_container_preflight(&tiff_cycle, &ResourceBudget::default()).unwrap_err(),
        ImgError::CycleDetected { .. }
    ));

    let mut sub_cycle = Vec::new();
    sub_cycle.extend_from_slice(b"II*\0");
    sub_cycle.extend_from_slice(&8u32.to_le_bytes());
    sub_cycle.extend_from_slice(&1u16.to_le_bytes());
    sub_cycle.extend_from_slice(&330u16.to_le_bytes());
    sub_cycle.extend_from_slice(&4u16.to_le_bytes());
    sub_cycle.extend_from_slice(&1u32.to_le_bytes());
    sub_cycle.extend_from_slice(&26u32.to_le_bytes());
    sub_cycle.extend_from_slice(&0u32.to_le_bytes());
    sub_cycle.extend_from_slice(&1u16.to_le_bytes());
    sub_cycle.extend_from_slice(&330u16.to_le_bytes());
    sub_cycle.extend_from_slice(&4u16.to_le_bytes());
    sub_cycle.extend_from_slice(&1u32.to_le_bytes());
    sub_cycle.extend_from_slice(&8u32.to_le_bytes());
    sub_cycle.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        check_container_preflight(&sub_cycle, &ResourceBudget::default()).unwrap_err(),
        ImgError::CycleDetected { .. }
    ));

    // 2. ISOBMFF `largesize < 16` invalid box.
    let mut bad_isobmff = Vec::new();
    bad_isobmff.extend_from_slice(&24u32.to_be_bytes());
    bad_isobmff.extend_from_slice(b"ftypheic");
    bad_isobmff.extend_from_slice(&[0u8; 12]);
    bad_isobmff.extend_from_slice(&1u32.to_be_bytes());
    bad_isobmff.extend_from_slice(b"mdat");
    bad_isobmff.extend_from_slice(&8u64.to_be_bytes());
    assert_rejected_safely(
        check_container_preflight(&bad_isobmff, &ResourceBudget::default()),
        "ISOBMFF largesize < 16",
    );

    // 3. OpenEXR real encode + scanline/tiled/PIZ(32-line block)/negative dataWindow + prefix mode.
    let (w, h) = (37u32, 41u32);
    let f32_bytes: Vec<u8> = vec![0.5f32; (w * h * 4) as usize]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut real_exr = Vec::new();
    OpenExrEncoder::new(Cursor::new(&mut real_exr))
        .write_image(&f32_bytes, w, h, ExtendedColorType::Rgba32F)
        .unwrap();
    let real_rep = check_container_preflight(&real_exr, &ResourceBudget::default()).unwrap();
    assert_eq!((real_rep.width, real_rep.height), (Some(w), Some(h)));
    let ext = image::load_from_memory_with_format(&real_exr, ImageFormat::OpenExr).unwrap();
    assert_eq!((ext.width(), ext.height()), (w, h));

    for (origin_x, origin_y, tile, comp, use_f16) in [
        (0, 0, None, 0u8, false),
        (-12, -4, None, 3, true),
        (5, -7, None, 4, true),
        (-8, 10, Some((16, 16)), 3, false),
        (0, 0, Some((16, 16)), 4, true),
    ] {
        let exr_bytes =
            build_synthetic_exr_uncompressed(origin_x, origin_y, 37, 41, tile, comp, use_f16);
        let rep = check_container_preflight(&exr_bytes, &ResourceBudget::default()).unwrap();
        assert_eq!((rep.width, rep.height), (Some(37), Some(41)));
        let prefix = &exr_bytes[..exr_bytes.len().min(192)];
        let prefix_rep =
            check_container_prefix_preflight(prefix, false, &ResourceBudget::default()).unwrap();
        assert_eq!(prefix_rep.container, ContainerKind::OpenExr);
    }

    // 4. OpenEXR chunk count table OOM bomb & malformed headers.
    let mut exr_bomb = vec![0x76, 0x2F, 0x31, 0x01, 0x02, 0x00, 0x00, 0x00];
    exr_bomb.extend_from_slice(b"compression\0compression\0");
    exr_bomb.extend_from_slice(&1u32.to_le_bytes());
    exr_bomb.push(0);
    exr_bomb.extend_from_slice(b"dataWindow\0box2i\0");
    exr_bomb.extend_from_slice(&16u32.to_le_bytes());
    exr_bomb.extend_from_slice(&0i32.to_le_bytes());
    exr_bomb.extend_from_slice(&0i32.to_le_bytes());
    exr_bomb.extend_from_slice(&31i32.to_le_bytes());
    exr_bomb.extend_from_slice(&9999i32.to_le_bytes());
    exr_bomb.push(0);
    let err_exr = check_container_preflight(
        &exr_bomb,
        &ResourceBudget {
            max_tile_count: 64,
            ..ResourceBudget::default()
        },
    )
    .unwrap_err();
    assert_budget_exceeded(&err_exr, BudgetKind::TileCount);
}

#[test]
fn adversarial_deterministic_seeded_fuzz_never_panics() {
    let spec = ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap();
    let base_png = encode_png(&spec, &[123u8; 8 * 8 * 4]).unwrap();
    let base_qoi = encode_qoi(&spec, &[123u8; 8 * 8 * 4]).unwrap();
    let base_jpg = encode_jpeg_synthetic(
        8,
        8,
        JpegSubsampling::S420,
        JpegMode::BaselineSof0,
        0,
        &[123u8; 8 * 8 * 3],
    );
    let base_pnm = b"P6\n8 8\n255\n"
        .iter()
        .copied()
        .chain([99u8; 8 * 8 * 3])
        .collect::<Vec<_>>();
    let base_tiff = encode_tiff(&spec, &[123u8; 8 * 8 * 4]).unwrap();
    let base_webp = encode_webp(&spec, &[123u8; 8 * 8 * 4]).unwrap();
    let base_gif = encode_gif(&spec, &[123u8; 8 * 8 * 4]).unwrap();
    let exr_spec = ImageSpec::new(8, 8, PixelFormat::RGBA_F32).unwrap();
    let base_exr = encode_exr(&exr_spec, &[0u8; 8 * 8 * 16]).unwrap();

    let budget = ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 65536,
        max_live_bytes: 512 * 1024,
        ..ResourceBudget::default()
    };

    let mut rng = SplitMix64::new(0xF00D_C0DE);
    for iter in 0..100usize {
        let seed = rng.next_u64();
        let mutated_png = if iter % 4 == 0 {
            truncate_bytes(&base_png, (seed as usize) % base_png.len())
        } else {
            flip_bits(&base_png, seed, 6)
        };
        let _ = check_container_preflight(&mutated_png, &budget);
        let _ = decode_png(&mutated_png, &budget);

        let mutated_jpg = if iter % 4 == 1 {
            truncate_bytes(&base_jpg, (seed as usize) % base_jpg.len())
        } else {
            flip_bits(&base_jpg, seed ^ 1, 6)
        };
        let _ = check_container_preflight(&mutated_jpg, &budget);
        let _ = decode_jpeg(&mutated_jpg, &budget);

        let mutated_qoi = flip_bits(&base_qoi, seed ^ 2, 4);
        let _ = decode_qoi(&mutated_qoi, &budget);

        let mutated_pnm = flip_bits(&base_pnm, seed ^ 3, 4);
        let _ = decode_pnm(&mutated_pnm, &budget);

        let mutated_tiff = if iter % 4 == 2 {
            truncate_bytes(&base_tiff, (seed as usize) % base_tiff.len())
        } else {
            flip_bits(&base_tiff, seed ^ 4, 6)
        };
        let _ = check_container_preflight(&mutated_tiff, &budget);
        let _ = decode_tiff(&mutated_tiff, &budget);

        let mutated_webp = if iter % 4 == 3 {
            truncate_bytes(&base_webp, (seed as usize) % base_webp.len())
        } else {
            flip_bits(&base_webp, seed ^ 5, 6)
        };
        let _ = check_container_preflight(&mutated_webp, &budget);
        let _ = decode_webp(&mutated_webp, &budget);

        let mutated_gif = if iter % 5 == 0 {
            truncate_bytes(&base_gif, (seed as usize) % base_gif.len())
        } else {
            flip_bits(&base_gif, seed ^ 6, 6)
        };
        let _ = check_container_preflight(&mutated_gif, &budget);
        let _ = decode_gif(&mutated_gif, &budget);

        let mutated_exr = if iter % 5 == 1 {
            truncate_bytes(&base_exr, (seed as usize) % base_exr.len())
        } else {
            flip_bits(&base_exr, seed ^ 7, 6)
        };
        let _ = check_container_preflight(&mutated_exr, &budget);
        let _ = decode_exr(&mutated_exr, &budget);
        let _ = decode_auto(&mutated_exr, &budget);
    }

    // Explicit WebP/GIF/TIFF/EXR dimension & frame bombs fail preflight without panics or OOM.
    let tight_bomb = ResourceBudget {
        max_width: 512,
        max_height: 512,
        max_pixels: 512 * 512,
        max_frames: 2,
        max_live_bytes: 1024 * 1024,
        ..ResourceBudget::default()
    };
    let mut gif_bomb = b"GIF89a".to_vec();
    gif_bomb.extend_from_slice(&4096u16.to_le_bytes());
    gif_bomb.extend_from_slice(&4096u16.to_le_bytes());
    gif_bomb.extend_from_slice(&[0, 0, 0, 0x3B]);
    assert_budget_exceeded(
        &decode_gif(&gif_bomb, &tight_bomb).unwrap_err(),
        BudgetKind::Width,
    );

    let mut webp_bomb = b"RIFF\x16\x00\x00\x00WEBPVP8X\x0A\x00\x00\x00\x10\x00\x00\x00".to_vec();
    webp_bomb.extend_from_slice(&4095u32.to_le_bytes()[..3]);
    webp_bomb.extend_from_slice(&4095u32.to_le_bytes()[..3]);
    assert_budget_exceeded(
        &decode_webp(&webp_bomb, &tight_bomb).unwrap_err(),
        BudgetKind::Width,
    );
}
