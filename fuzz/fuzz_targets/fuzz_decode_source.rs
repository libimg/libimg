#![no_main]
#![forbid(unsafe_code)]

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::{Corpus, fuzz_target};
use libimg::ImgContext;
use libimg_codec::stream::{
    RowDecoder, SeekableStreamRowDecoder, open_seekable_stream_decoder, open_stream_decoder,
};
use libimg_core::{BudgetKind, ImageSpec, ImgError, ImgResult, ResourceBudget};
use libimg_fuzz::{
    ChunkedByteSource, MAX_STREAM_FUZZ_INPUT_BYTES, ScheduledReader, ScheduledSeekReader,
    assert_decoded_within_budget, fuzz_budget, sanitize_interrupt_every,
};
use libimg_io::StreamSource;
use libimg_raw::{looks_like_camera_raw, looks_like_dng};

#[derive(Debug)]
struct StreamFuzzInput<'a> {
    raw_chunks: [u8; 4],
    interrupt_raw: u8,
    len_mode: u8,
    strip_rows: u8,
    payload: &'a [u8],
}

impl<'a> Arbitrary<'a> for StreamFuzzInput<'a> {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let raw_chunks = [
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
        ];
        let interrupt_raw = u.arbitrary()?;
        let len_mode = u.arbitrary()?;
        let strip_rows = u.arbitrary()?;
        let payload = u.arbitrary()?;
        Ok(Self {
            raw_chunks,
            interrupt_raw,
            len_mode,
            strip_rows,
            payload,
        })
    }

    fn arbitrary_take_rest(mut u: Unstructured<'a>) -> arbitrary::Result<Self> {
        let raw_chunks = [
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
            u.arbitrary()?,
        ];
        let interrupt_raw = u.arbitrary()?;
        let len_mode = u.arbitrary()?;
        let strip_rows = u.arbitrary()?;
        let payload = u.take_rest();
        Ok(Self {
            raw_chunks,
            interrupt_raw,
            len_mode,
            strip_rows,
            payload,
        })
    }

    fn size_hint(_depth: usize) -> (usize, Option<usize>) {
        (7, None)
    }
}

fn decode_chunk_size(raw: u8, min_chunk: usize) -> usize {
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

/// Drain a [`RowDecoder`] while honoring `budget.max_live_bytes` before allocating a full
/// comparison buffer. Returns `Ok((spec, Some(pixels)))` when buffered, or `Ok((spec, None))`
/// when drained row-by-row without buffering.
fn drain_row_decoder<D: RowDecoder>(
    dec: &mut D,
    strip_rows: u32,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSpec, Option<Vec<u8>>)> {
    let spec = dec.spec().clone();
    assert!(spec.width > 0 && spec.width <= budget.max_width);
    assert!(spec.height > 0 && spec.height <= budget.max_height);
    assert!(u64::from(spec.width) * u64::from(spec.height) <= budget.max_pixels);
    let row_bytes = spec.row_bytes()?;
    let total_bytes = (row_bytes as u64).saturating_mul(u64::from(spec.height));
    let mut collected = if total_bytes <= budget.max_live_bytes {
        Some(Vec::with_capacity(total_bytes as usize))
    } else {
        None
    };

    let mut rows_seen = 0u64;
    if strip_rows == 0 {
        let mut row = vec![0u8; row_bytes];
        while dec.read_next_row(&mut row)? {
            rows_seen += 1;
            assert!(
                rows_seen <= u64::from(spec.height),
                "RowDecoder yielded more than height={} rows",
                spec.height
            );
            if let Some(ref mut out) = collected {
                out.extend_from_slice(&row);
            }
        }
    } else {
        let cap = strip_rows.min(16);
        let mut strip = Vec::new();
        loop {
            let n = dec.read_strip(cap, &mut strip)?;
            if n == 0 {
                break;
            }
            assert_eq!(strip.len(), (n as usize) * row_bytes);
            rows_seen += u64::from(n);
            assert!(
                rows_seen <= u64::from(spec.height),
                "RowDecoder::read_strip yielded more than height={} rows",
                spec.height
            );
            if let Some(ref mut out) = collected {
                out.extend_from_slice(&strip);
            }
        }
    }

    assert_eq!(
        rows_seen,
        u64::from(spec.height),
        "RowDecoder stopped early without returning Err"
    );
    dec.finish()?;
    assert!(
        dec.bytes_read() <= budget.max_bytes_read,
        "RowDecoder read {} > max_bytes_read {}",
        dec.bytes_read(),
        budget.max_bytes_read
    );
    Ok((spec, collected))
}

fn is_expected_stream_only_err(err: &ImgError, has_eintr: bool) -> bool {
    match err {
        ImgError::BudgetExceeded {
            kind:
                BudgetKind::RangeRequests
                | BudgetKind::BytesRead
                | BudgetKind::LiveBytes
                | BudgetKind::TotalBytes,
            ..
        } => true,
        ImgError::IoError { .. } if has_eintr => true,
        _ => false,
    }
}

fuzz_target!(|input: StreamFuzzInput<'_>| -> Corpus {
    let payload = input.payload;
    if payload.len() > MAX_STREAM_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    // Keep total read iterations bounded for large payloads while allowing 1-byte chunks up to 2 KiB.
    let min_chunk = if payload.len() <= 2048 {
        1
    } else {
        payload.len().div_ceil(2048)
    };
    let schedule = input.raw_chunks.map(|b| decode_chunk_size(b, min_chunk));
    let interrupt_every = if input.interrupt_raw & 0x03 == 0 {
        sanitize_interrupt_every(input.interrupt_raw >> 2)
    } else {
        0
    };
    let strip_rows = u32::from(input.strip_rows % 17);

    let budget = fuzz_budget();
    let ctx = ImgContext::new(budget.clone()).expect("valid fuzz budget");

    let slice_res = ctx.decode_bytes(payload);
    if let Ok(ref img) = slice_res {
        assert_decoded_within_budget(img, &budget);
    }

    // 1. Non-seekable StreamSource (unknown, exact, or forged length).
    let (reported_len, len_is_truthful) = match input.len_mode % 6 {
        0 | 1 => (None, true),
        2 | 3 => (Some(payload.len() as u64), true),
        4 => (
            Some(payload.len().saturating_sub(1) as u64),
            payload.is_empty(),
        ),
        _ => (
            Some(if input.len_mode & 0x80 != 0 {
                u64::MAX
            } else {
                (payload.len() as u64).saturating_add(17)
            }),
            false,
        ),
    };

    let reader = ScheduledReader::new(payload, schedule, interrupt_every);
    let stream_src = match reported_len {
        Some(len) => StreamSource::with_len(reader, len),
        None => StreamSource::new(reader),
    };
    let stream_res = ctx.decode_source(&stream_src);
    if let Ok((ref img, snap)) = stream_res {
        assert_decoded_within_budget(img, &budget);
        assert!(snap.bytes_read <= budget.max_bytes_read);
        assert!(snap.range_requests <= budget.max_range_requests);
    }
    if len_is_truthful {
        match (&slice_res, &stream_res) {
            (Ok(expected), Ok((actual, _))) => {
                assert_eq!(
                    actual.spec, expected.spec,
                    "StreamSource spec != slice spec"
                );
                assert_eq!(
                    actual.data, expected.data,
                    "StreamSource pixels != slice pixels"
                );
            }
            (Ok(_), Err(err)) if !is_expected_stream_only_err(err, interrupt_every > 0) => {
                panic!(
                    "StreamSource decode_source failed while slice succeeded (schedule={schedule:?}, len={reported_len:?}): {err}"
                );
            }
            _ => {}
        }
    }

    // 2. Seekable non-resident ByteSource (exercises seekable TIFF strip streaming & range reads).
    let seek_src = ChunkedByteSource::new(payload, reported_len, schedule, interrupt_every);
    let seek_res = ctx.decode_source(&seek_src);
    if let Ok((ref img, snap)) = seek_res {
        assert_decoded_within_budget(img, &budget);
        assert!(snap.bytes_read <= budget.max_bytes_read);
        assert!(snap.range_requests <= budget.max_range_requests);
    }
    if len_is_truthful && let (Ok(expected), Ok((actual, _))) = (&slice_res, &seek_res) {
        assert_eq!(
            actual.spec, expected.spec,
            "ChunkedByteSource spec != slice spec"
        );
        assert_eq!(
            actual.data, expected.data,
            "ChunkedByteSource pixels != slice pixels"
        );
    }

    // 3. Direct non-seekable open_stream_decoder (PNG / PNM / QOI).
    let row_reader = ScheduledReader::new(payload, schedule, interrupt_every);
    if let Ok(mut dec) = open_stream_decoder(row_reader, &budget)
        && let Ok((spec, Some(pixels))) = drain_row_decoder(&mut dec, strip_rows, &budget)
        && let Ok(ref expected) = slice_res
    {
        assert_eq!(
            spec, expected.spec,
            "open_stream_decoder spec != slice spec"
        );
        assert_eq!(
            pixels, expected.data,
            "open_stream_decoder pixels != slice pixels"
        );
    }

    // 4. Direct seekable open_seekable_stream_decoder (PNG / PNM / QOI / strip TIFF).
    let seek_reader = ScheduledSeekReader::new(payload, schedule, interrupt_every);
    if let Ok(mut dec) = open_seekable_stream_decoder(seek_reader, &budget) {
        let is_dng_or_raw = looks_like_dng(payload)
            || looks_like_camera_raw(payload)
            || matches!(
                &dec,
                SeekableStreamRowDecoder::Tiff(tiff_dec)
                    if tiff_dec.has_dng_version() || tiff_dec.has_camera_raw_hint()
            );
        if let Ok((spec, Some(pixels))) = drain_row_decoder(&mut dec, strip_rows, &budget)
            && !is_dng_or_raw
            && let Ok(ref expected) = slice_res
        {
            assert_eq!(
                spec, expected.spec,
                "open_seekable_stream_decoder spec != slice spec"
            );
            assert_eq!(
                pixels, expected.data,
                "open_seekable_stream_decoder pixels != slice pixels"
            );
        }
    }

    Corpus::Keep
});
