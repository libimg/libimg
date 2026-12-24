use std::io::{self, Cursor, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use libimg_codec::encode_png;
use libimg_codec::stream::{
    NullStreamSink, PngStreamSink, QoiStreamSink, RowDecoder, SharedBuffer, StreamSink,
    open_seekable_stream_decoder, open_stream_decoder, rgba_f32_to_row_bytes,
};
use libimg_core::{
    BudgetKind, ChannelLayout, ImageSpec, ImgError, PixelFormat, ResourceBudget, SampleType,
};

struct CountingReader<R> {
    inner: R,
    bytes: Arc<AtomicU64>,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

struct CountingSeekReader<R> {
    inner: R,
    bytes: Arc<AtomicU64>,
}

impl<R: Read> Read for CountingSeekReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

impl<R: io::Seek> io::Seek for CountingSeekReader<R> {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

struct InterruptingReader<R> {
    inner: R,
    reads_done: usize,
    inject_on_read: usize,
}

impl<R: Read> Read for InterruptingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reads_done += 1;
        if self.reads_done == self.inject_on_read {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "injected EINTR"));
        }
        self.inner.read(buf)
    }
}

struct FailingWrite {
    fail_after_bytes: usize,
    written: usize,
}

impl Write for FailingWrite {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.written >= self.fail_after_bytes {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected broken pipe",
            ));
        }
        let allow = (self.fail_after_bytes - self.written).min(buf.len());
        self.written += allow;
        if allow < buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected broken pipe",
            ));
        }
        Ok(allow)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.written >= self.fail_after_bytes {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected flush broken pipe",
            ));
        }
        Ok(())
    }
}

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

fn make_minimal_png(w: u32, h: u32, fill: u8) -> Vec<u8> {
    let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    let data = vec![fill; spec.buffer_bytes().unwrap()];
    encode_png(&spec, &data).unwrap()
}

fn insert_pre_idat_chunk(png: &[u8], ctype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    // Splice chunk right after IHDR (8 byte sig + 4 len + 4 type + 13 IHDR + 4 crc = 33).
    let mut out = Vec::with_capacity(png.len() + payload.len() + 12);
    out.extend_from_slice(&png[..33]);
    write_png_chunk(&mut out, ctype, payload);
    out.extend_from_slice(&png[33..]);
    out
}

fn make_le_tiff_single_strip(
    w: u32,
    h: u32,
    rows_per_strip: u32,
    planar_config: u16,
    pixel_bytes: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"II\x2a\x00");
    out.extend_from_slice(&8u32.to_le_bytes()); // IFD at offset 8

    // 10 entries: ImageWidth, ImageLength, BitsPerSample, Compression, Photometric,
    // StripOffsets, SamplesPerPixel, RowsPerStrip, StripByteCounts, PlanarConfiguration
    let num_entries = 10u16;
    let ifd_len = 2 + usize::from(num_entries) * 12 + 4;
    let bps_offset = 8 + ifd_len as u32;
    let is_planar = planar_config == 2;
    let strip_arrays_len = if is_planar { 24u32 } else { 0u32 }; // 3 * 4B offsets + 3 * 4B counts
    let pixel_offset = bps_offset + 6 + strip_arrays_len;

    out.extend_from_slice(&num_entries.to_le_bytes());
    let mut push_entry = |tag: u16, ty: u16, count: u32, val: u32| {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };
    push_entry(256, 4, 1, w); // ImageWidth (LONG)
    push_entry(257, 4, 1, h); // ImageLength (LONG)
    push_entry(258, 3, 3, bps_offset); // BitsPerSample = [8,8,8]
    push_entry(259, 3, 1, 1); // Compression = None
    push_entry(262, 3, 1, 2); // Photometric = RGB
    if is_planar {
        push_entry(273, 4, 3, bps_offset + 6); // StripOffsets (3 planes)
    } else {
        push_entry(273, 4, 1, pixel_offset); // StripOffsets
    }
    push_entry(277, 3, 1, 3); // SamplesPerPixel = 3
    push_entry(278, 4, 1, rows_per_strip); // RowsPerStrip
    if is_planar {
        push_entry(279, 4, 3, bps_offset + 18); // StripByteCounts (3 planes)
    } else {
        push_entry(279, 4, 1, pixel_bytes.len() as u32); // StripByteCounts
    }
    push_entry(284, 3, 1, u32::from(planar_config)); // PlanarConfiguration
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    for _ in 0..3 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    if is_planar {
        let plane_len = (pixel_bytes.len() / 3) as u32;
        for p in 0..3u32 {
            out.extend_from_slice(&(pixel_offset + p * plane_len).to_le_bytes());
        }
        for _ in 0..3u32 {
            out.extend_from_slice(&plane_len.to_le_bytes());
        }
    }
    out.extend_from_slice(pixel_bytes);
    out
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
        Ok(_) => panic!("expected BudgetExceeded for interlaced 200x200 under 64 KiB budget"),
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
    let pnm_read = Arc::new(AtomicU64::new(0));
    let err = match open_stream_decoder(
        CountingReader {
            inner: Cursor::new(&pnm),
            bytes: Arc::clone(&pnm_read),
        },
        &budget,
    ) {
        Ok(_) => panic!("expected dimension/live budget error on 100000x100000 PNM"),
        Err(e) => e,
    };
    assert!(matches!(err, ImgError::BudgetExceeded { .. }));
    assert!(
        pnm_read.load(Ordering::Relaxed) <= 64 * 1024,
        "read {} bytes (> 64 KiB) before aborting",
        pnm_read.load(Ordering::Relaxed)
    );

    // Seekable decoder rejects oversized TIFF headers (200000x200000) cleanly without reading > 64 KiB
    let mut big_tiff = make_le_tiff_single_strip(200_000, 200_000, 16, 1, &[0u8; 64]);
    big_tiff.resize(256 * 1024, 0u8);
    let tiff_read = Arc::new(AtomicU64::new(0));
    let err = match open_seekable_stream_decoder(
        CountingSeekReader {
            inner: Cursor::new(&big_tiff),
            bytes: Arc::clone(&tiff_read),
        },
        &budget,
    ) {
        Ok(_) => panic!("expected dimension budget error on 200000x200000 TIFF"),
        Err(e) => e,
    };
    assert!(matches!(err, ImgError::BudgetExceeded { .. }));
    assert!(
        tiff_read.load(Ordering::Relaxed) <= 64 * 1024,
        "TIFF read {} bytes (> 64 KiB) before aborting",
        tiff_read.load(Ordering::Relaxed)
    );
}

#[test]
fn png_large_pre_idat_text_succeeds_and_corrupt_iccp_or_overbudget_iccp_fails() {
    let base_png = make_minimal_png(256, 256, 77);
    let budget = ResourceBudget::default();

    // (a) Valid > 64 KiB PNG with a 70 KiB tEXt chunk crossing the 64 KiB preflight boundary
    let mut big_text = b"Comment\0".to_vec();
    big_text.resize(70 * 1024, b'x');
    let png_big_text = insert_pre_idat_chunk(&base_png, b"tEXt", &big_text);
    assert!(png_big_text.len() > 64 * 1024);
    let mut dec = open_stream_decoder(Cursor::new(&png_big_text), &budget).unwrap();
    let mut row = vec![0u8; dec.spec().row_bytes().unwrap()];
    while dec.read_next_row(&mut row).unwrap() {}
    dec.finish().unwrap();

    // (b) > 64 KiB PNG with small corrupt iCCP zlib bytes must fail closed (never swallowed)
    let mut png_pad = insert_pre_idat_chunk(&base_png, b"tEXt", &big_text);
    let corrupt_iccp = b"icc\0\x00\xff\xff\x00\x00";
    png_pad = insert_pre_idat_chunk(&png_pad, b"iCCP", corrupt_iccp);
    assert!(png_pad.len() > 64 * 1024);
    assert!(
        open_stream_decoder(Cursor::new(&png_pad), &budget).is_err(),
        "corrupt iCCP in >64KiB PNG must fail closed"
    );

    // (c) Valid iCCP inflating to 4 MiB under max_live_bytes = 2 MiB (max_metadata_bytes = 16 MiB) must fail LiveBytes
    let mut iccp_payload = b"icc\0\x00".to_vec();
    let mut fake_icc = vec![0x41u8; 4 * 1024 * 1024];
    fake_icc[0..4].copy_from_slice(&(4 * 1024 * 1024u32).to_be_bytes());
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(&fake_icc).unwrap();
    iccp_payload.extend_from_slice(&encoder.finish().unwrap());
    let png_big_iccp = insert_pre_idat_chunk(&base_png, b"iCCP", &iccp_payload);
    let tight_live = ResourceBudget {
        max_live_bytes: 2 * 1024 * 1024,
        max_metadata_bytes: 16 * 1024 * 1024,
        max_decompressed_ratio: 100_000,
        ..ResourceBudget::default()
    };
    let err = match open_stream_decoder(Cursor::new(&png_big_iccp), &tight_live) {
        Ok(_) => {
            panic!("expected LiveBytes budget error for 4 MiB iCCP under 2 MiB max_live_bytes")
        }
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
        "unexpected error for 4 MiB iCCP: {err:?}"
    );
}

#[test]
fn png_stream_sink_propagates_write_errors_on_finish() {
    let spec = ImageSpec::new(16, 16, PixelFormat::RGB8).unwrap();
    let mut sink = PngStreamSink::new(FailingWrite {
        fail_after_bytes: 0,
        written: 0,
    });
    // Header write or row write or finish must fail cleanly — never Ok(())
    let res = sink
        .begin(&spec, &ResourceBudget::default())
        .and_then(|()| {
            let row = vec![12u8; spec.row_bytes().unwrap()];
            for y in 0..16 {
                sink.write_row(y, &row)?;
            }
            sink.finish()
        });
    assert!(
        res.is_err(),
        "FailingWrite must error during stream PNG encode"
    );

    // Fail specifically after header (during finish IDAT/IEND/flush)
    let mut sink2 = PngStreamSink::new(FailingWrite {
        fail_after_bytes: 33, // after PNG sig + IHDR
        written: 0,
    });
    sink2.begin(&spec, &ResourceBudget::default()).unwrap();
    let row = vec![12u8; spec.row_bytes().unwrap()];
    let mut saw_err = false;
    for y in 0..16 {
        if sink2.write_row(y, &row).is_err() {
            saw_err = true;
            break;
        }
    }
    if !saw_err {
        assert!(
            sink2.finish().is_err(),
            "finish() must propagate IDAT/IEND/flush I/O errors"
        );
    }
}

#[test]
fn budgeted_buf_read_handles_eintr_without_stale_replay() {
    // Use high-entropy pixels so encoded PNG > 64 KiB (preflight reads 16x4KiB, then BudgetedBufRead::fill_buf reads rest).
    let spec = ImageSpec::new(256, 256, PixelFormat::RGB8).unwrap();
    let mut raw = Vec::with_capacity(spec.buffer_bytes().unwrap());
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..spec.buffer_bytes().unwrap() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        raw.push((state >> 56) as u8);
    }
    let png = encode_png(&spec, &raw).unwrap();
    assert!(png.len() > 64 * 1024);

    // Inject EINTR after 64 KiB preflight window (read #18 lands inside BudgetedBufRead::fill_buf).
    let mut dec = open_stream_decoder(
        InterruptingReader {
            inner: Cursor::new(&png),
            reads_done: 0,
            inject_on_read: 18,
        },
        &ResourceBudget::default(),
    )
    .unwrap();
    let row_bytes = dec.spec().row_bytes().unwrap();
    let mut out = Vec::with_capacity(raw.len());
    let mut row = vec![0u8; row_bytes];
    while dec.read_next_row(&mut row).unwrap() {
        out.extend_from_slice(&row);
    }
    dec.finish().unwrap();
    assert_eq!(out, raw);
}

#[test]
fn tiff_strip_rejects_planar_and_handles_u32_max_rows_per_strip() {
    let w = 8u32;
    let h = 16u32;
    let pixels: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i % 253) as u8).collect();

    // PlanarConfiguration = 2 must be rejected cleanly
    let planar_tiff = make_le_tiff_single_strip(w, h, 16, 2, &pixels);
    let err =
        match open_seekable_stream_decoder(Cursor::new(&planar_tiff), &ResourceBudget::default()) {
            Ok(_) => panic!("planar strip TIFF should be rejected"),
            Err(e) => e,
        };
    assert!(
        matches!(err, ImgError::UnsupportedFeature { .. }),
        "unexpected error for planar TIFF: {err:?}"
    );

    // RowsPerStrip = u32::MAX (valid TIFF 6.0 single-strip sentinel) must decode cleanly
    let max_rps_tiff = make_le_tiff_single_strip(w, h, u32::MAX, 1, &pixels);
    let mut dec =
        open_seekable_stream_decoder(Cursor::new(&max_rps_tiff), &ResourceBudget::default())
            .unwrap();
    let mut out = Vec::new();
    let mut row = vec![0u8; dec.spec().row_bytes().unwrap()];
    while dec.read_next_row(&mut row).unwrap() {
        out.extend_from_slice(&row);
    }
    dec.finish().unwrap();
    assert_eq!(out, pixels);
}

#[test]
fn large_png_missing_iend_and_high_ratio_bomb_fail_closed() {
    // > 64 KiB all-zero PNG (16384x512 = 24 MiB raw, ~32 KiB IDAT + 40 KiB tEXt -> ratio > 256).
    let base_png = make_minimal_png(16_384, 512, 0);
    let mut pad_text = b"Pad\0".to_vec();
    pad_text.resize(40 * 1024, b'a');
    let large_bomb = insert_pre_idat_chunk(&base_png, b"tEXt", &pad_text);
    assert!(large_bomb.len() > 64 * 1024);
    let err = match open_stream_decoder(Cursor::new(&large_bomb), &ResourceBudget::default()) {
        Ok(mut dec) => {
            let mut row = vec![0u8; dec.spec().row_bytes().unwrap()];
            let loop_err = loop {
                match dec.read_next_row(&mut row) {
                    Ok(true) => {}
                    Ok(false) => break dec.finish().err(),
                    Err(e) => break Some(e),
                }
            };
            loop_err.expect("expected DecompressedRatio budget error on > 64 KiB PNG bomb")
        }
        Err(e) => e,
    };
    assert!(
        matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::DecompressedRatio,
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    // > 64 KiB valid PNG with stripped IEND (last 12 bytes removed) must fail on finish()
    let valid_base = make_minimal_png(128, 128, 55);
    let mut pad2 = b"Pad\0".to_vec();
    pad2.resize(68 * 1024, b'b');
    let valid_large = insert_pre_idat_chunk(&valid_base, b"tEXt", &pad2);
    assert!(valid_large.len() > 64 * 1024);
    let missing_iend = &valid_large[..valid_large.len() - 12];
    let mut dec =
        open_stream_decoder(Cursor::new(missing_iend), &ResourceBudget::default()).unwrap();
    let mut row = vec![0u8; dec.spec().row_bytes().unwrap()];
    let eof_or_finish_err = loop {
        match dec.read_next_row(&mut row) {
            Ok(true) => {}
            Ok(false) => break dec.finish().err(),
            Err(e) => break Some(e),
        }
    }
    .expect("PNG missing IEND must fail");
    assert!(
        matches!(
            eof_or_finish_err,
            ImgError::IoError { .. } | ImgError::MalformedContainer { .. }
        ),
        "PNG missing IEND must fail: {eof_or_finish_err:?}"
    );
}

#[test]
fn stream_edge_cases_read_strip_zero_qoi_double_finish_null_sink_and_planar_guard() {
    let budget = ResourceBudget::default();
    let png = make_minimal_png(8, 8, 9);
    let mut dec = open_stream_decoder(Cursor::new(&png), &budget).unwrap();
    let mut strip = vec![1u8; 64];
    assert_eq!(dec.read_strip(0, &mut strip).unwrap(), 0);
    assert!(strip.is_empty());

    // QoiStreamSink::finish idempotency
    let spec = ImageSpec::new(4, 2, PixelFormat::RGB8).unwrap();
    let buf = SharedBuffer::default();
    let mut qoi = QoiStreamSink::new(buf.clone());
    qoi.begin(&spec, &budget).unwrap();
    for y in 0..2 {
        qoi.write_row(y, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
            .unwrap();
    }
    qoi.finish().unwrap();
    let len_after_first = buf.clone_bytes().len();
    qoi.finish().unwrap();
    assert_eq!(buf.clone_bytes().len(), len_after_first);

    // NullStreamSink rejects out-of-order y
    let mut null_sink = NullStreamSink::new();
    null_sink.begin(&spec, &budget).unwrap();
    assert!(null_sink.write_row(1, &[0u8; 12]).is_err());

    // rgba_f32_to_row_bytes rejects planar PixelFormat
    let planar_fmt = PixelFormat::new(
        ChannelLayout::Rgb,
        SampleType::U8,
        libimg_core::BitDepth::B8,
        true,
    )
    .unwrap();
    let planar_spec = ImageSpec::new(2, 1, planar_fmt).unwrap();
    let mut out = [0u8; 6];
    assert!(matches!(
        rgba_f32_to_row_bytes(&planar_spec, &[[0.0; 4]; 2], &mut out),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}
