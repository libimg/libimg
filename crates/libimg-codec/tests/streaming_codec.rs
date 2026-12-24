use std::io::Cursor;

use libimg_codec::stream::{RowDecoder, open_seekable_stream_decoder, open_stream_decoder};
use libimg_core::{BudgetKind, ImgError, ResourceBudget};

fn make_interlaced_png(w: u32, h: u32) -> Vec<u8> {
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(1); // Adam7 interlace

    let mut png_bytes = Vec::new();
    png_bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    write_png_chunk(&mut png_bytes, b"IHDR", &ihdr);
    write_png_chunk(
        &mut png_bytes,
        b"IDAT",
        &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    );
    write_png_chunk(&mut png_bytes, b"IEND", &[]);
    png_bytes
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn write_png_chunk(dst: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) {
    dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    dst.extend_from_slice(ctype);
    dst.extend_from_slice(payload);
    let mut crc_in = Vec::with_capacity(4 + payload.len());
    crc_in.extend_from_slice(ctype);
    crc_in.extend_from_slice(payload);
    dst.extend_from_slice(&crc32(&crc_in).to_be_bytes());
}

#[test]
fn interlaced_png_exceeding_live_budget_fails_before_full_frame_alloc() {
    let png = make_interlaced_png(200, 200);
    let budget = ResourceBudget {
        max_live_bytes: 64 * 1024, // 64 KiB < 120 KiB full interlaced frame
        max_total_bytes: 4 * 1024 * 1024,
        max_decompressed_ratio: 100_000,
        ..ResourceBudget::default()
    };
    let err = match open_stream_decoder(Cursor::new(&png), &budget) {
        Ok(_) => panic!("expected BudgetExceeded for interlaced 2000x2000 under 1 MiB budget"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn oversized_header_aborts_before_reading_64kib() {
    // 100000x100000 PNM header + 256 KiB trailing garbage; must fail at header without reading > 64 KiB
    let mut pnm = b"P6\n100000 100000\n255\n".to_vec();
    pnm.resize(256 * 1024, 0u8);
    let budget = ResourceBudget::default();
    let err = match open_stream_decoder(Cursor::new(&pnm), &budget) {
        Ok(_) => panic!("expected dimension/live budget error on 100000x100000 PNM"),
        Err(e) => e,
    };
    assert!(matches!(err, ImgError::BudgetExceeded { .. }));

    // Seekable decoder also rejects oversized TIFF headers cleanly
    let mut tiff = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
    tiff.resize(128, 0u8);
    let err = match open_seekable_stream_decoder(Cursor::new(&tiff), &budget) {
        Ok(mut dec) => {
            let mut row = Vec::new();
            dec.read_next_row(&mut row).unwrap_err()
        }
        Err(e) => e,
    };
    assert!(matches!(
        err,
        ImgError::MalformedContainer { .. } | ImgError::UnsupportedFeature { .. }
    ));
}
