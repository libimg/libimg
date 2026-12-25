#![forbid(unsafe_code)]

//! Fast (`< 3s`), deterministic fuzz-seed and regression replay suite for `libimg`:
//! chunked non-seekable `StreamSource` & seekable non-resident `ByteSource` boundary splits
//! (including `> 64 KiB` `PREFLIGHT_HEADER_WINDOW` crossings and `EINTR`), `open_stream_decoder`
//! / `decode_source` parity vs slice, `fuzz/corpus/fuzz_decode_source` replay, and structured
//! `Pipeline` op-chain fuzz seeds across all 7 pixel formats, 22 `Op`s, and 8 `SpatialOp`s.

use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "tiff")]
use libimg::codec::stream::SeekableStreamRowDecoder;
use libimg::codec::stream::{RowDecoder, open_seekable_stream_decoder, open_stream_decoder};
use libimg::codec::{DecodedImage, PREFLIGHT_HEADER_WINDOW};
use libimg::core::{BudgetKind, IoErrorKind};
use libimg::ir::mask::{AlphaPrecision, Mask, RectU32};
use libimg::ir::mask_ops::{from_rect, from_rects};
use libimg::{
    BorderMode, ByteSource, DecodeCapabilities, ImageSpec, ImgContext, ImgError, ImgResult,
    MeteredSource, Op, PixelFormat, ResourceBudget, SampleType, SpatialOp, StreamSource,
};
use libimg_test::fuzz::{assert_rejected_safely, build_b1_to_b10_bombs, strict_fuzz_budget};
use libimg_test::generators::SplitMix64;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root two levels above crates/libimg")
        .to_path_buf()
}

fn read_corpus_dir(target: &str) -> Vec<(String, Vec<u8>)> {
    let dir = repo_root().join("fuzz").join("corpus").join(target);
    let mut entries: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read corpus dir {}: {e}", dir.display()))
        .map(|res| {
            let entry = res.expect("corpus entry");
            let path = entry.path();
            assert!(path.is_file(), "expected file: {}", path.display());
            (
                entry.file_name().to_string_lossy().into_owned(),
                std::fs::read(&path).expect("read corpus seed"),
            )
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!entries.is_empty(), "corpus dir {} is empty", dir.display());
    entries
}

struct ScheduledReader<'a> {
    data: &'a [u8],
    pos: usize,
    schedule: [usize; 4],
    step: usize,
    interrupt_every: usize,
    calls: usize,
}

impl<'a> ScheduledReader<'a> {
    fn new(data: &'a [u8], schedule: [usize; 4], interrupt_every: usize) -> Self {
        Self {
            data,
            pos: 0,
            schedule: schedule.map(|c| c.max(1)),
            step: 0,
            interrupt_every: if interrupt_every == 1 {
                2
            } else {
                interrupt_every
            },
            calls: 0,
        }
    }
}

impl Read for ScheduledReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.data.len() {
            return Ok(0);
        }
        self.calls = self.calls.saturating_add(1);
        if self.interrupt_every >= 2 && self.calls.is_multiple_of(self.interrupt_every) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "synthetic EINTR",
            ));
        }
        let chunk = self.schedule[self.step % self.schedule.len()];
        self.step = self.step.wrapping_add(1);
        let n = (self.data.len() - self.pos).min(buf.len()).min(chunk);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

struct ScheduledSeekReader<'a> {
    inner: ScheduledReader<'a>,
    cursor: u64,
}

impl<'a> ScheduledSeekReader<'a> {
    fn new(data: &'a [u8], schedule: [usize; 4], interrupt_every: usize) -> Self {
        Self {
            inner: ScheduledReader::new(data, schedule, interrupt_every),
            cursor: 0,
        }
    }
}

impl Read for ScheduledSeekReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.cursor >= self.inner.data.len() as u64 {
            return Ok(0);
        }
        self.inner.pos = self.cursor as usize;
        let n = self.inner.read(buf)?;
        self.cursor = self.cursor.saturating_add(n as u64);
        Ok(n)
    }
}

impl Seek for ScheduledSeekReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let (base, off) = match pos {
            SeekFrom::Start(n) => {
                self.cursor = n;
                return Ok(n);
            }
            SeekFrom::End(n) => (self.inner.data.len() as u64, n),
            SeekFrom::Current(n) => (self.cursor, n),
        };
        let next = base
            .checked_add_signed(off)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek underflow"))?;
        self.cursor = next;
        Ok(next)
    }
}

struct ChunkedByteSource<'a> {
    data: &'a [u8],
    reported_len: Option<u64>,
    schedule: [usize; 4],
    interrupt_every: usize,
    calls: AtomicUsize,
    steps: AtomicUsize,
}

impl<'a> ChunkedByteSource<'a> {
    fn new(
        data: &'a [u8],
        reported_len: Option<u64>,
        schedule: [usize; 4],
        interrupt_every: usize,
    ) -> Self {
        Self {
            data,
            reported_len,
            schedule: schedule.map(|c| c.max(1)),
            interrupt_every: if interrupt_every == 1 {
                2
            } else {
                interrupt_every
            },
            calls: AtomicUsize::new(0),
            steps: AtomicUsize::new(0),
        }
    }
}

impl ByteSource for ChunkedByteSource<'_> {
    fn len(&self) -> Option<u64> {
        self.reported_len
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> ImgResult<usize> {
        if buf.is_empty() || offset >= self.data.len() as u64 {
            return Ok(0);
        }
        let call = self.calls.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if self.interrupt_every >= 2 && call.is_multiple_of(self.interrupt_every) {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::Interrupted,
                message: "synthetic EINTR".to_owned(),
                offset: Some(offset),
            });
        }
        let step = self.steps.fetch_add(1, Ordering::Relaxed);
        let chunk = self.schedule[step % self.schedule.len()];
        let start = offset as usize;
        let n = (self.data.len() - start).min(buf.len()).min(chunk);
        buf[..n].copy_from_slice(&self.data[start..start + n]);
        Ok(n)
    }
}

fn drain_rows<D: RowDecoder>(
    dec: &mut D,
    strip_rows: u32,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, Vec<u8>)> {
    let spec = dec.spec().clone();
    let row_bytes = spec.row_bytes()?;
    let total = row_bytes * spec.height as usize;
    assert!((total as u64) <= budget.max_live_bytes);
    let mut out = Vec::with_capacity(total);
    let mut seen = 0u32;
    if strip_rows == 0 {
        let mut row = vec![0u8; row_bytes];
        while dec.read_next_row(&mut row)? {
            out.extend_from_slice(&row);
            seen += 1;
        }
    } else {
        let mut strip = Vec::new();
        loop {
            let n = dec.read_strip(strip_rows, &mut strip)?;
            if n == 0 {
                break;
            }
            out.extend_from_slice(&strip);
            seen += n;
        }
    }
    assert_eq!(seen, spec.height);
    dec.finish()?;
    assert!(dec.bytes_read() <= budget.max_bytes_read);
    Ok((spec, out))
}

fn decode_chunk_byte(raw: u8, min_chunk: usize) -> usize {
    let base = match raw {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 7,
        4 => 15,
        5 => 16,
        6 => 63,
        7 => 64,
        8 => 255,
        9 => 1024,
        10 => 4096,
        11 => 16_384,
        12 => 65_535,
        13 => 65_536,
        n => (n as usize) * 8,
    };
    base.max(min_chunk)
}

fn assert_decoded_within_budget(img: &DecodedImage, budget: &ResourceBudget, ctx: &str) {
    assert!(
        img.spec.width > 0 && img.spec.width <= budget.max_width,
        "{ctx}"
    );
    assert!(
        img.spec.height > 0 && img.spec.height <= budget.max_height,
        "{ctx}"
    );
    assert!(
        u64::from(img.spec.width) * u64::from(img.spec.height) <= budget.max_pixels,
        "{ctx}"
    );
    assert_eq!(img.data.len(), img.spec.buffer_bytes().unwrap(), "{ctx}");
    assert!((img.data.len() as u64) <= budget.max_live_bytes, "{ctx}");
}

#[test]
fn b1_to_b10_bombs_rejected_via_chunked_probe_and_decode_source() {
    let budget = strict_fuzz_budget();
    let ctx = ImgContext::new(budget.clone()).unwrap();

    for (name, bytes) in build_b1_to_b10_bombs() {
        let metered = MeteredSource::new(StreamSource::new(ScheduledReader::new(
            &bytes,
            [3, 7, 19, 64],
            5,
        )));
        assert_rejected_safely(ctx.probe_source(&metered), &format!("probe_source {name}"));
        assert!(
            metered.meter().snapshot().bytes_read <= PREFLIGHT_HEADER_WINDOW as u64,
            "{name}: probe_source exceeded 64 KiB"
        );

        let stream = StreamSource::new(ScheduledReader::new(&bytes, [5, 11, 31, 128], 0));
        assert_rejected_safely(ctx.decode_source(&stream), &format!("decode_source {name}"));

        // Forged u64::MAX known length must reject immediately without reading.
        let forged = MeteredSource::new(StreamSource::with_len(Cursor::new(&bytes), u64::MAX));
        assert_rejected_safely(ctx.decode_source(&forged), &format!("forged len {name}"));
        assert_eq!(forged.meter().snapshot().bytes_read, 0);
    }
    assert_eq!(ctx.pool().live_bytes(), 0);
}

#[test]
fn replay_fuzz_decode_source_corpus() {
    let budget = strict_fuzz_budget();
    let ctx = ImgContext::new(budget.clone()).unwrap();

    for (name, raw) in read_corpus_dir("fuzz_decode_source") {
        if raw.len() < 7 {
            continue;
        }
        let payload = &raw[7..];
        let min_chunk = if payload.len() <= 2048 {
            1
        } else {
            payload.len().div_ceil(2048)
        };
        let schedule = [raw[0], raw[1], raw[2], raw[3]].map(|b| decode_chunk_byte(b, min_chunk));
        let interrupt_every = if raw[4] & 0x03 == 0 && (raw[4] >> 2) != 0 {
            ((raw[4] >> 2) as usize % 16) + 2
        } else {
            0
        };
        let strip_rows = u32::from(raw[6] % 17);
        let (reported_len, truthful) = match raw[5] % 6 {
            0 | 1 => (None, true),
            2 | 3 => (Some(payload.len() as u64), true),
            4 => (
                Some(payload.len().saturating_sub(1) as u64),
                payload.is_empty(),
            ),
            _ => (
                Some(if raw[5] & 0x80 != 0 {
                    u64::MAX
                } else {
                    (payload.len() as u64).saturating_add(17)
                }),
                false,
            ),
        };

        let slice_res = ctx.decode_bytes(payload);
        let reader = ScheduledReader::new(payload, schedule, interrupt_every);
        let src = match reported_len {
            Some(l) => StreamSource::with_len(reader, l),
            None => StreamSource::new(reader),
        };
        let stream_res = ctx.decode_source(&src);
        if let Ok((ref img, snap)) = stream_res {
            assert_decoded_within_budget(img, &budget, &name);
            assert!(snap.bytes_read <= budget.max_bytes_read);
            assert!(snap.range_requests <= budget.max_range_requests);
        }
        if truthful {
            match (&slice_res, &stream_res) {
                (Ok(exp), Ok((got, _))) => {
                    assert_eq!(got.spec, exp.spec, "{name}: spec mismatch");
                    assert_eq!(got.data, exp.data, "{name}: pixel mismatch");
                }
                (Ok(_), Err(err)) => {
                    let expected_stream_err = match err {
                        ImgError::BudgetExceeded {
                            kind:
                                BudgetKind::RangeRequests
                                | BudgetKind::BytesRead
                                | BudgetKind::LiveBytes
                                | BudgetKind::TotalBytes,
                            ..
                        } => true,
                        ImgError::IoError { .. } if interrupt_every > 0 => true,
                        _ => false,
                    };
                    assert!(
                        expected_stream_err,
                        "{name}: StreamSource decode_source failed while slice succeeded (schedule={schedule:?}, len={reported_len:?}): {err}"
                    );
                }
                _ => {}
            }
        }

        let seek_src = ChunkedByteSource::new(payload, reported_len, schedule, interrupt_every);
        if let Ok((got, snap)) = ctx.decode_source(&seek_src) {
            assert_decoded_within_budget(&got, &budget, &name);
            assert!(snap.bytes_read <= budget.max_bytes_read);
            if truthful && let Ok(ref exp) = slice_res {
                assert_eq!(got.spec, exp.spec, "{name}: seek spec mismatch");
                assert_eq!(got.data, exp.data, "{name}: seek pixel mismatch");
            }
        }

        if let Ok(mut dec) = open_stream_decoder(
            ScheduledReader::new(payload, schedule, interrupt_every),
            &budget,
        ) && let Ok((spec, pixels)) = drain_rows(&mut dec, strip_rows, &budget)
            && let Ok(ref exp) = slice_res
        {
            assert_eq!(spec, exp.spec, "{name}: open_stream_decoder spec");
            assert_eq!(pixels, exp.data, "{name}: open_stream_decoder pixels");
        }

        if let Ok(mut dec) = open_seekable_stream_decoder(
            ScheduledSeekReader::new(payload, schedule, interrupt_every),
            &budget,
        ) {
            #[cfg(feature = "tiff")]
            let has_dng_or_raw_tag = matches!(
                &dec,
                SeekableStreamRowDecoder::Tiff(t)
                    if t.has_dng_version() || t.has_camera_raw_hint()
            );
            #[cfg(not(feature = "tiff"))]
            let has_dng_or_raw_tag = {
                let _ = &dec;
                false
            };
            let is_dng_or_raw = libimg::raw::looks_like_dng(payload)
                || libimg::raw::looks_like_camera_raw(payload)
                || has_dng_or_raw_tag;
            if let Ok((spec, pixels)) = drain_rows(&mut dec, strip_rows, &budget)
                && !is_dng_or_raw
                && let Ok(ref exp) = slice_res
            {
                assert_eq!(spec, exp.spec, "{name}: open_seekable_stream_decoder spec");
                assert_eq!(
                    pixels, exp.data,
                    "{name}: open_seekable_stream_decoder pixels"
                );
            }
        }
    }
    assert_eq!(ctx.pool().live_bytes(), 0);
}

#[cfg(all(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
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
mod streaming_parity {
    use super::*;
    use libimg::codec::{
        AvifBitDepth, AvifEncodeOptions, encode_avif_with_options, encode_bmp, encode_dds,
        encode_exr, encode_farbfeld, encode_gif, encode_hdr, encode_ico, encode_png, encode_pnm,
        encode_qoi, encode_tga, encode_tiff, encode_webp,
    };
    use libimg::core::{BitDepth, CfaPattern};
    use libimg::raw::{RawMosaicBuffer, encode_dng_simple};
    use libimg_test::containers::{JpegMode, JpegSubsampling, encode_jpeg_synthetic};
    use libimg_test::fuzz::mutate_bytes;
    use libimg_test::generators::random_rgba_u8;

    #[test]
    fn chunked_stream_parity_across_all_17_formats_and_forged_lengths() {
        let budget = strict_fuzz_budget();
        let ctx = ImgContext::new(budget.clone()).unwrap();
        let (w, h) = (8u32, 8u32);
        let rgba = random_rgba_u8(w, h, 0xC0DE_6879);
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let f32b: Vec<u8> = rgba
            .iter()
            .flat_map(|&b| (f32::from(b) / 255.0).to_ne_bytes())
            .collect();
        let rgba_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
        let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let f32_spec = ImageSpec::new(w, h, PixelFormat::RGBA_F32).unwrap();
        let mosaic = RawMosaicBuffer::new(
            w,
            h,
            CfaPattern::Rggb,
            BitDepth::B14,
            (0..64).map(|i| 256 + i * 200).collect(),
        )
        .unwrap();

        let samples: Vec<(&str, Vec<u8>)> = vec![
            ("png", encode_png(&rgba_spec, &rgba).unwrap()),
            (
                "jpeg",
                encode_jpeg_synthetic(8, 8, JpegSubsampling::S420, JpegMode::BaselineSof0, 0, &rgb),
            ),
            ("pnm", encode_pnm(&rgb_spec, &rgb).unwrap()),
            ("qoi", encode_qoi(&rgba_spec, &rgba).unwrap()),
            ("tiff", encode_tiff(&rgba_spec, &rgba).unwrap()),
            ("webp", encode_webp(&rgba_spec, &rgba).unwrap()),
            ("exr", encode_exr(&f32_spec, &f32b).unwrap()),
            ("gif", encode_gif(&rgba_spec, &rgba).unwrap()),
            ("dng", encode_dng_simple(&mosaic).unwrap()),
            ("bmp", encode_bmp(&rgba_spec, &rgba).unwrap()),
            ("tga", encode_tga(&rgba_spec, &rgba).unwrap()),
            ("hdr", encode_hdr(&f32_spec, &f32b).unwrap()),
            ("ico", encode_ico(&rgba_spec, &rgba).unwrap()),
            (
                "avif",
                encode_avif_with_options(
                    &rgba_spec,
                    &rgba,
                    AvifEncodeOptions {
                        quality: 60.0,
                        alpha_quality: 60.0,
                        speed: 10,
                        bit_depth: AvifBitDepth::Eight,
                    },
                )
                .unwrap(),
            ),
            ("farbfeld", {
                let ff_spec = ImageSpec::new(w, h, PixelFormat::RGBA16).unwrap();
                let ff_data: Vec<u8> = rgba
                    .iter()
                    .flat_map(|&b| (u16::from(b) * 257).to_ne_bytes())
                    .collect();
                encode_farbfeld(&ff_spec, &ff_data).unwrap()
            }),
            ("dds", encode_dds(&rgba_spec, &rgba).unwrap()),
            ("psd", {
                let mut psd = Vec::with_capacity(40 + rgb.len());
                psd.extend_from_slice(b"8BPS\x00\x01\0\0\0\0\0\0\x00\x03");
                psd.extend_from_slice(&h.to_be_bytes());
                psd.extend_from_slice(&w.to_be_bytes());
                psd.extend_from_slice(&8u16.to_be_bytes());
                psd.extend_from_slice(&3u16.to_be_bytes());
                psd.extend_from_slice(&[0u8; 14]);
                for ch in 0..3 {
                    for px in rgb.as_chunks::<3>().0 {
                        psd.push(px[ch]);
                    }
                }
                psd
            }),
        ];

        for (name, bytes) in &samples {
            let expected = ctx
                .decode_bytes(bytes)
                .unwrap_or_else(|e| panic!("{name}: slice decode failed: {e}"));

            for (schedule, eintr) in [([1, 1, 1, 1], 0), ([1, 3, 7, 15], 3), ([2, 16, 63, 255], 7)]
            {
                let needed = (bytes.len() as u64) + 64;
                let run_budget = ResourceBudget {
                    max_range_requests: budget.max_range_requests.max(needed * 2),
                    ..budget.clone()
                };
                let run_ctx = ImgContext::new(run_budget).unwrap();

                for known in [None, Some(bytes.len() as u64)] {
                    let r = ScheduledReader::new(bytes, schedule, eintr);
                    let src = match known {
                        Some(l) => StreamSource::with_len(r, l),
                        None => StreamSource::new(r),
                    };
                    let (got, snap) = run_ctx.decode_source(&src).unwrap_or_else(|e| {
                        panic!("{name} schedule={schedule:?} eintr={eintr} known={known:?}: {e}")
                    });
                    assert_eq!(got.spec, expected.spec, "{name}");
                    assert_eq!(got.data, expected.data, "{name}");
                    assert!(snap.bytes_read <= bytes.len() as u64, "{name}");
                }
            }

            // Forged lengths must never panic or exceed budget.
            for forged in [
                0u64,
                bytes.len().saturating_sub(1) as u64,
                bytes.len() as u64 + 17,
                u64::MAX,
            ] {
                let src = StreamSource::with_len(
                    ScheduledReader::new(bytes, [7, 13, 64, 128], 0),
                    forged,
                );
                if let Ok((got, _)) = ctx.decode_source(&src) {
                    assert_decoded_within_budget(&got, &budget, name);
                }
            }

            // Mutated chunked stream replay (8 per format).
            for i in 0..8u64 {
                let mutated = mutate_bytes(bytes, 0x57EA_0000 ^ (i << 8) ^ bytes.len() as u64, 4);
                let slice_res = ctx.decode_bytes(&mutated);
                let src = StreamSource::new(ScheduledReader::new(&mutated, [3, 17, 64, 255], 0));
                if let Ok((got, _)) = ctx.decode_source(&src) {
                    assert_decoded_within_budget(&got, &budget, name);
                    if let Ok(ref exp) = slice_res {
                        assert_eq!(got.spec, exp.spec, "{name} mut {i}");
                        assert_eq!(got.data, exp.data, "{name} mut {i}");
                    }
                }
            }
        }
        assert_eq!(ctx.pool().live_bytes(), 0);
    }

    #[test]
    fn chunked_stream_parity_across_64kib_preflight_window_boundary() {
        let budget = strict_fuzz_budget();
        let ctx = ImgContext::new(budget.clone()).unwrap();

        // 160x160 random RGBA8 = 102,400 B (incompressible, so PNG/PNM/QOI/TIFF all exceed 64 KiB).
        let (w, h) = (160u32, 160u32);
        let rgba = random_rgba_u8(w, h, 0x6400_BEEF);
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let rgba_spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
        let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();

        let large: Vec<(&str, Vec<u8>, bool)> = vec![
            ("png_gt64k", encode_png(&rgba_spec, &rgba).unwrap(), true),
            ("pnm_gt64k", encode_pnm(&rgb_spec, &rgb).unwrap(), true),
            ("qoi_gt64k", encode_qoi(&rgba_spec, &rgba).unwrap(), true),
            ("tiff_gt64k", encode_tiff(&rgba_spec, &rgba).unwrap(), false),
        ];

        for (name, bytes, sequential_row) in &large {
            assert!(
                bytes.len() > PREFLIGHT_HEADER_WINDOW,
                "{name}: expected > 64 KiB, got {}",
                bytes.len()
            );
            let expected = ctx.decode_bytes(bytes).unwrap();

            for schedule in [
                [65_535, 1, 1, 4096],
                [65_536, 1, 4096, 8192],
                [511, 1023, 4097, 8191],
            ] {
                let src = StreamSource::new(ScheduledReader::new(bytes, schedule, 0));
                let (got, snap) = ctx
                    .decode_source(&src)
                    .unwrap_or_else(|e| panic!("{name} stream {schedule:?}: {e}"));
                assert_eq!(got.spec, expected.spec, "{name}");
                assert_eq!(got.data, expected.data, "{name}");
                assert!(snap.bytes_read <= bytes.len() as u64, "{name}");

                let seek_src = ChunkedByteSource::new(bytes, Some(bytes.len() as u64), schedule, 0);
                let (got_s, _) = ctx
                    .decode_source(&seek_src)
                    .unwrap_or_else(|e| panic!("{name} seek {schedule:?}: {e}"));
                assert_eq!(got_s.spec, expected.spec, "{name}");
                assert_eq!(got_s.data, expected.data, "{name}");
            }

            if *sequential_row {
                let mut dec = open_stream_decoder(
                    ScheduledReader::new(bytes, [65_535, 1, 2048, 4096], 5),
                    &budget,
                )
                .unwrap();
                let (spec, pixels) = drain_rows(&mut dec, 7, &budget).unwrap();
                assert_eq!(spec, expected.spec, "{name}");
                assert_eq!(pixels, expected.data, "{name}");
            } else {
                let mut dec = open_seekable_stream_decoder(
                    ScheduledSeekReader::new(bytes, [65_535, 1, 2048, 4096], 0),
                    &budget,
                )
                .unwrap();
                let (spec, pixels) = drain_rows(&mut dec, 7, &budget).unwrap();
                assert_eq!(spec, expected.spec, "{name}");
                assert_eq!(pixels, expected.data, "{name}");
            }
        }

        // Exact 65535 / 65536 / 65537 byte P5 PGMs (padded with a comment line in the header).
        for target_len in [
            PREFLIGHT_HEADER_WINDOW - 1,
            PREFLIGHT_HEADER_WINDOW,
            PREFLIGHT_HEADER_WINDOW + 1,
        ] {
            let pixels_len = 256 * 255; // 65,280 bytes
            let base_hdr = "P5\n#\n256 255\n255\n";
            let pad = target_len - pixels_len - base_hdr.len();
            let mut pgm = format!("P5\n#{}\n256 255\n255\n", "c".repeat(pad)).into_bytes();
            pgm.extend((0..pixels_len).map(|i| (i * 31) as u8));
            assert_eq!(pgm.len(), target_len);

            let expected = ctx.decode_bytes(&pgm).unwrap();
            for known in [None, Some(target_len as u64)] {
                let r = ScheduledReader::new(&pgm, [65_535, 1, 1, 16], 0);
                let src = match known {
                    Some(l) => StreamSource::with_len(r, l),
                    None => StreamSource::new(r),
                };
                let (got, _) = ctx.decode_source(&src).unwrap();
                assert_eq!(
                    got.spec, expected.spec,
                    "pgm len={target_len} known={known:?}"
                );
                assert_eq!(
                    got.data, expected.data,
                    "pgm len={target_len} known={known:?}"
                );
            }
        }
    }
}

fn pipeline_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 128,
        max_height: 128,
        max_pixels: 16_384,
        max_live_bytes: 8 * 1024 * 1024,
        max_total_bytes: 16 * 1024 * 1024,
        ..strict_fuzz_budget()
    }
}

fn rand_f32(rng: &mut SplitMix64) -> f32 {
    match rng.next_u64() % 14 {
        0 => 0.0,
        1 => -0.0,
        2 => 1.0,
        3 => -1.0,
        4 => 0.5,
        5 => f32::NAN,
        6 => f32::INFINITY,
        7 => f32::NEG_INFINITY,
        8 => f32::MIN_POSITIVE,
        9 => f32::from_bits(1),
        10 => f32::MAX,
        11 => f32::MIN,
        12 => ((rng.next_u64() as i16) as f32) / 1000.0,
        _ => f32::from_bits(rng.next_u64() as u32),
    }
}

fn rand_f32_3(rng: &mut SplitMix64) -> [f32; 3] {
    [rand_f32(rng), rand_f32(rng), rand_f32(rng)]
}

fn rand_f32_4(rng: &mut SplitMix64) -> [f32; 4] {
    [rand_f32(rng), rand_f32(rng), rand_f32(rng), rand_f32(rng)]
}

fn rand_border(rng: &mut SplitMix64) -> BorderMode {
    match rng.next_u64() % 3 {
        0 => BorderMode::Clamp,
        1 => BorderMode::Zero,
        _ => BorderMode::Reflect,
    }
}

fn rand_sample_type(rng: &mut SplitMix64) -> SampleType {
    match rng.next_u64() % 4 {
        0 => SampleType::U8,
        1 => SampleType::U16,
        2 => SampleType::F16,
        _ => SampleType::F32,
    }
}

fn rand_dim(rng: &mut SplitMix64) -> u32 {
    match rng.next_u64() % 8 {
        0 => 0,
        1 => 1,
        2 => u32::MAX,
        3 => 4096,
        4 => 129,
        _ => (rng.next_u64() % 32) as u32 + 1,
    }
}

#[test]
fn pipeline_extreme_boundaries_and_structured_fuzz_seeds() {
    let budget = pipeline_budget();
    let ctx = ImgContext::new(budget.clone()).unwrap();

    // Explicit boundary rejections on a 4x4 RGBA8 image.
    let spec4 = ImageSpec::new(4, 4, PixelFormat::RGBA8).unwrap();
    let img4 = DecodedImage::new(spec4, DecodeCapabilities::default(), vec![128u8; 64]).unwrap();
    assert_rejected_safely(
        ctx.pipeline(&img4).resize(u32::MAX, u32::MAX).run(),
        "resize u32::MAX",
    );
    assert_rejected_safely(ctx.pipeline(&img4).resize(4096, 4096).run(), "resize 4096");
    assert_rejected_safely(ctx.pipeline(&img4).resize(0, 4).run(), "resize 0");
    assert_rejected_safely(ctx.pipeline(&img4).box_blur(513).run(), "box_blur 513");
    assert_rejected_safely(
        ctx.pipeline(&img4).box_blur(u32::MAX).run(),
        "box_blur u32::MAX",
    );
    for bad_sigma in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 257.0] {
        assert_rejected_safely(
            ctx.pipeline(&img4).gaussian_blur(bad_sigma).run(),
            &format!("gaussian_blur({bad_sigma})"),
        );
    }
    assert_rejected_safely(
        ctx.pipeline(&img4).crop(u32::MAX, u32::MAX, 1, 1).run(),
        "crop overflow",
    );
    assert_rejected_safely(ctx.pipeline(&img4).crop(0, 0, 0, 1).run(), "crop zero w");
    assert_rejected_safely(ctx.pipeline(&img4).clamp(1.0, 0.0).run(), "clamp inverted");
    assert_rejected_safely(ctx.pipeline(&img4).clamp(f32::NAN, 1.0).run(), "clamp nan");
    let bad_mask = Mask::new_full((5, 4), AlphaPrecision::U8, &budget).unwrap();
    assert_rejected_safely(
        ctx.pipeline(&img4).mask(&bad_mask).invert().run(),
        "mismatched mask",
    );

    // Radius=512 on 1x1 across all 3 border modes must succeed cleanly without panic.
    let spec1 = ImageSpec::new(1, 1, PixelFormat::RGBA_F32).unwrap();
    let img1 = DecodedImage::new(
        spec1,
        DecodeCapabilities::default(),
        [0.5f32, -1.0, 2.0, 1.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect(),
    )
    .unwrap();
    for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
        let out = ctx
            .pipeline(&img1)
            .spatial(SpatialOp::BoxBlur {
                radius: 512,
                border,
            })
            .run()
            .unwrap();
        assert_decoded_within_budget(&out, &budget, "1x1 box_blur 512");
    }

    // Deterministic sweep of 250 structured Pipeline chains covering all 7 formats, 22 Ops,
    // 8 SpatialOps, and tile-boundary dimensions (1, 17, 64, 65).
    let formats = [
        PixelFormat::GRAY8,
        PixelFormat::GRAY16,
        PixelFormat::RGB8,
        PixelFormat::RGBA8,
        PixelFormat::RGBA16,
        PixelFormat::RGBA_F16,
        PixelFormat::RGBA_F32,
    ];
    let dims = [(1, 1), (1, 17), (17, 1), (3, 5), (8, 8), (64, 64), (65, 65)];
    let mut rng = SplitMix64::new(0x0F02_6879_2026);
    let mut ok_count = 0usize;

    for iter in 0..250usize {
        let fmt = formats[iter % formats.len()];
        let (w, h) = if iter % 10 == 0 {
            dims[5 + (iter / 10) % 2]
        } else {
            dims[iter % 5]
        };
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let len = spec.buffer_bytes().unwrap();
        let data: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap();

        let prec = if iter % 2 == 0 {
            AlphaPrecision::U8
        } else {
            AlphaPrecision::U16
        };
        let mask = match rng.next_u64() % 5 {
            0 => None,
            1 => Mask::new_empty((w, h), prec, &budget).ok(),
            2 => Mask::new_full((w, h), prec, &budget).ok(),
            3 => RectU32::new(0, 0, w.div_ceil(2), h.div_ceil(2))
                .ok()
                .and_then(|r| from_rect((w, h), r, prec, &budget).ok()),
            _ => {
                let r1 = RectU32::new(0, 0, 1, 1).unwrap();
                let r2 = RectU32::new(w - 1, h - 1, 1, 1).unwrap();
                from_rects((w, h), &[r1, r2], prec, &budget).ok()
            }
        };

        let mut pipe = ctx.pipeline(&img).border(rand_border(&mut rng));
        if let Some(ref m) = mask {
            pipe = pipe.mask(m);
        }
        let n_steps = (rng.next_u64() % 6) + 1;
        for s in 0..n_steps {
            let kind = (iter as u64 + s * 7 + rng.next_u64()) % 30;
            pipe = match kind {
                0 => pipe.op(Op::Add {
                    value: rand_f32_4(&mut rng),
                }),
                1 => pipe.op(Op::Mul {
                    value: rand_f32_4(&mut rng),
                }),
                2 => pipe.op(Op::Fma {
                    mul: rand_f32_4(&mut rng),
                    add: rand_f32_4(&mut rng),
                }),
                3 => pipe.op(Op::Clamp {
                    min: rand_f32_4(&mut rng),
                    max: rand_f32_4(&mut rng),
                }),
                4 => pipe.op(Op::Gamma {
                    gamma: rand_f32_4(&mut rng),
                }),
                5 => pipe.op(Op::Levels {
                    in_min: rand_f32_4(&mut rng),
                    in_max: rand_f32_4(&mut rng),
                    gamma: rand_f32_4(&mut rng),
                    out_min: rand_f32_4(&mut rng),
                    out_max: rand_f32_4(&mut rng),
                }),
                6 => pipe.exposure(rand_f32(&mut rng)),
                7 => pipe.white_balance(rand_f32_3(&mut rng)),
                8 => pipe.color_matrix([
                    rand_f32_3(&mut rng),
                    rand_f32_3(&mut rng),
                    rand_f32_3(&mut rng),
                ]),
                9 => pipe.op(Op::ColorMatrix4x4 {
                    matrix: [
                        rand_f32_4(&mut rng),
                        rand_f32_4(&mut rng),
                        rand_f32_4(&mut rng),
                        rand_f32_4(&mut rng),
                    ],
                }),
                10 => pipe.invert(),
                11 => pipe.op(Op::Threshold {
                    threshold: rand_f32_4(&mut rng),
                    low: rand_f32_4(&mut rng),
                    high: rand_f32_4(&mut rng),
                    preserve_alpha: rng.next_u64() & 1 == 0,
                }),
                12 => {
                    let n = (rng.next_u64() % 17) as usize;
                    pipe.op(Op::Lut1D {
                        table: (0..n).map(|_| rand_f32(&mut rng)).collect(),
                    })
                }
                13 => pipe.srgb_to_linear(),
                14 => pipe.linear_to_srgb(),
                15 => pipe.op(Op::RgbToLuma),
                16 => pipe.premul(),
                17 => pipe.unpremul(),
                18 => pipe.op(Op::Swizzle {
                    order: [
                        (rng.next_u64() % 6) as u8,
                        (rng.next_u64() % 6) as u8,
                        (rng.next_u64() % 6) as u8,
                        (rng.next_u64() % 6) as u8,
                    ],
                }),
                19 => pipe.op(Op::DepthConvert {
                    from: rand_sample_type(&mut rng),
                    to: rand_sample_type(&mut rng),
                }),
                20 => pipe.op(Op::Dither {
                    levels: rng.next_u64() as u16,
                    seed: rng.next_u64(),
                }),
                21 => pipe.op(Op::MaskLerp {
                    target: rand_f32_4(&mut rng),
                    amount: rand_f32(&mut rng),
                }),
                22 => {
                    let r = match rng.next_u64() % 6 {
                        0 => 0,
                        1 => 513,
                        2 => u32::MAX,
                        _ => (rng.next_u64() % 6) as u32 + 1,
                    };
                    pipe.box_blur(r)
                }
                23 => pipe.gaussian_blur(rand_f32(&mut rng)),
                24 => pipe.sobel(),
                25 => pipe.convolve3x3([
                    rand_f32_3(&mut rng),
                    rand_f32_3(&mut rng),
                    rand_f32_3(&mut rng),
                ]),
                26 => pipe.flip(rng.next_u64() & 1 == 0, rng.next_u64() & 1 == 0),
                27 => pipe.rotate90(rng.next_u64() as u32),
                28 => pipe.crop(
                    rand_dim(&mut rng),
                    rand_dim(&mut rng),
                    rand_dim(&mut rng),
                    rand_dim(&mut rng),
                ),
                _ => pipe.resize(rand_dim(&mut rng), rand_dim(&mut rng)),
            };
        }

        if let Ok((out, _stats)) = pipe.run_with_stats() {
            assert_decoded_within_budget(&out, &budget, &format!("pipeline iter {iter}"));
            ok_count += 1;
        }
    }
    assert!(
        ok_count > 20,
        "expected meaningful valid pipeline executions, got {ok_count}"
    );
    assert_eq!(ctx.pool().live_bytes(), 0);
}
