use std::io::{Cursor, Read};

use libimg_core::{BudgetKind, ImgError, IoErrorKind, ResourceBudget};
use libimg_io::{
    ByteRange, ByteSource, CycleGuard, MemorySource, MeteredSource, RangeCoalescer, SafeCursor,
    SliceSource, StreamSource,
};
use libimg_testkit::fuzz::assert_budget_exceeded;
use libimg_testkit::generators::SplitMix64;

struct ChunkedReader {
    data: Vec<u8>,
    pos: usize,
    max_chunk: usize,
}

impl Read for ChunkedReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let n = (self.data.len() - self.pos)
            .min(buf.len())
            .min(self.max_chunk);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[test]
fn io_edge_range_coalescer_gaps_overlaps_unsorted_and_max_span() {
    let payload: Vec<u8> = (0..4096u32).map(|i| ((i * 37) ^ (i >> 3)) as u8).collect();
    let coalescer = RangeCoalescer {
        max_gap: 64,
        max_span: 512,
        align: 1,
    };

    // Unsorted, overlapping, zero-length, exact-threshold (`gap == 64` vs `gap == 65`) ranges.
    let ranges = vec![
        ByteRange::new(1000, 50).unwrap(), // isolated high offset
        ByteRange::new(10, 0).unwrap(),    // zero-length range -> empty slice returned
        ByteRange::new(100, 40).unwrap(),  // [100..140)
        ByteRange::new(120, 40).unwrap(),  // overlaps [120..160) -> merged [100..160)
        ByteRange::new(224, 30).unwrap(),  // gap = 224 - 160 = 64 (== max_gap -> merges!)
        ByteRange::new(319, 20).unwrap(),  // gap = 319 - 254 = 65 (> max_gap -> splits!)
        ByteRange::new(350, 300).unwrap(), // gap = 11, but 650 - 319 = 331 <= 512 -> merges
        ByteRange::new(660, 250).unwrap(), // 910 - 319 = 591 > max_span(512) -> splits!
    ];

    let spans = coalescer.plan(&ranges, Some(payload.len() as u64)).unwrap();
    assert_eq!(spans.len(), 4, "expected 4 coalesced spans, got {spans:?}");
    assert_eq!((spans[0].offset, spans[0].len), (100, 154)); // [100..254)
    assert_eq!((spans[1].offset, spans[1].len), (319, 331)); // [319..650)
    assert_eq!((spans[2].offset, spans[2].len), (660, 250)); // [660..910)
    assert_eq!((spans[3].offset, spans[3].len), (1000, 50)); // [1000..1050)

    let metered = MeteredSource::new(SliceSource::new(&payload));
    let out = metered
        .read_vectored_coalesced(&ranges, &coalescer)
        .unwrap();
    assert_eq!(out.len(), ranges.len());
    for (idx, r) in ranges.iter().enumerate() {
        let start = r.offset as usize;
        let end = start + (r.len as usize);
        assert_eq!(
            out[idx],
            payload[start..end],
            "slice mismatch at range {idx}"
        );
    }
    let snap = metered.meter().snapshot();
    assert_eq!(snap.range_requests, 4);
    assert_eq!(snap.coalesced_spans, 4);
    assert_eq!(snap.wasted_gap_bytes, 64 + 11);
}

#[test]
fn io_edge_stream_source_chunked_skip_backward_nonseekable_and_budget() {
    let payload: Vec<u8> = (0..256u16).map(|i| i as u8).collect();
    let stream = StreamSource::new(ChunkedReader {
        data: payload.clone(),
        pos: 0,
        max_chunk: 5,
    });
    assert!(!stream.is_seekable());
    assert_eq!(stream.len(), None);
    assert_eq!(stream.stream_position(), Some(0));

    // Forward skip from 0 -> 17, then read_exact_at 23 bytes across chunk=5 boundaries.
    let mut dst = [0u8; 23];
    stream.read_exact_at(17, &mut dst).unwrap();
    assert_eq!(&dst, &payload[17..40]);
    assert_eq!(stream.position(), 40);

    // Backward seek must fail immediately with NonSeekable.
    let mut dummy = [0u8; 4];
    let back_err = stream.read_at(39, &mut dummy).unwrap_err();
    assert!(matches!(
        back_err,
        ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            ..
        }
    ));

    // `read_suffix` on unknown-length StreamSource fails with NonSeekable.
    let suf_err = stream.read_suffix(16).unwrap_err();
    assert!(matches!(
        suf_err,
        ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            ..
        }
    ));

    // `read_exact_at` past EOF returns UnexpectedEof.
    let eof_err = stream.read_exact_at(250, &mut [0u8; 16]).unwrap_err();
    assert!(matches!(
        eof_err,
        ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }
    ));

    // `MemorySource::read_suffix` clamps to available length cleanly.
    let mem = MemorySource::from(payload.clone());
    assert_eq!(mem.read_suffix(300).unwrap(), payload);
    assert_eq!(mem.read_suffix(10).unwrap(), payload[246..256]);

    // `MeteredSource` enforces `max_bytes_read` and `max_range_requests`.
    let tight_bytes = MeteredSource::with_budget(
        StreamSource::with_len(Cursor::new(payload.clone()), payload.len() as u64),
        ResourceBudget {
            max_bytes_read: 32,
            ..ResourceBudget::default()
        },
    );
    let mut ok_buf = [0u8; 16];
    tight_bytes.read_exact_at(0, &mut ok_buf).unwrap();
    let err = tight_bytes.read_exact_at(16, &mut [0u8; 20]).unwrap_err();
    assert_budget_exceeded(&err, BudgetKind::BytesRead);

    let tight_reqs = MeteredSource::with_budget(
        SliceSource::new(&payload),
        ResourceBudget {
            max_range_requests: 2,
            ..ResourceBudget::default()
        },
    );
    let mut b = [0u8; 4];
    tight_reqs.read_exact_at(0, &mut b).unwrap();
    tight_reqs.read_exact_at(10, &mut b).unwrap();
    let err_req = tight_reqs.read_exact_at(20, &mut b).unwrap_err();
    assert_budget_exceeded(&err_req, BudgetKind::RangeRequests);
}

#[test]
fn io_edge_file_source_cursor_and_cycle_guard() {
    use std::io::Write;
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    let data: Vec<u8> = (0..512u32).map(|i| (i * 13) as u8).collect();
    tmp.write_all(&data).unwrap();
    tmp.flush().unwrap();

    let fsrc = libimg_io::FileSource::open(tmp.path()).unwrap();
    assert_eq!(fsrc.len(), Some(512));
    assert!(fsrc.is_seekable());
    assert_eq!(fsrc.read_suffix(32).unwrap(), data[480..512]);
    let mut mid = [0u8; 19];
    fsrc.read_exact_at(123, &mut mid).unwrap();
    assert_eq!(mid, data[123..142]);

    // SafeCursor bounds & sub_cursor checks.
    let mut cur = SafeCursor::new(&data[..10]);
    assert_eq!(
        cur.read_u32_be().unwrap(),
        u32::from_be_bytes([data[0], data[1], data[2], data[3]])
    );
    assert!(cur.sub_cursor(8).is_err());
    let sub = cur.sub_cursor(4).unwrap();
    assert_eq!(sub.remaining(), 4);
    assert_eq!(cur.remaining(), 2);
    assert!(cur.read_u32_le().is_err());

    // CycleGuard offset cycle & recursion depth bounds.
    let budget = ResourceBudget {
        max_recursion_depth: 3,
        ..ResourceBudget::default()
    };
    let mut guard = CycleGuard::from_budget(&budget);
    guard.visit_offset(8).unwrap();
    guard.visit_offset(24).unwrap();
    let cyc = guard.visit_offset(8).unwrap_err();
    assert!(matches!(cyc, ImgError::CycleDetected { .. }));

    let mut depth_guard = CycleGuard::from_budget(&budget);
    depth_guard.enter_box(0, 100, 8).unwrap();
    depth_guard.enter_box(8, 80, 8).unwrap();
    depth_guard.enter_box(16, 40, 8).unwrap();
    let depth_err = depth_guard.enter_box(24, 16, 8).unwrap_err();
    assert_budget_exceeded(&depth_err, BudgetKind::RecursionDepth);
}

#[test]
fn fuzz_coalesce_seeded_property_and_u64_overflow_guards() {
    // 1. u64 arithmetic overflow on `ByteRange::new` and `CycleGuard::enter_box`.
    assert!(ByteRange::new(u64::MAX - 4, 16).is_err());
    let mut ov_guard = CycleGuard::from_budget(&ResourceBudget::default());
    assert!(ov_guard.enter_box(u64::MAX - 4, 32, 8).is_err());

    // 2. Contained sub-range inside a single range whose len > max_span coalesces without re-reading.
    let tight_span = RangeCoalescer {
        max_gap: 16,
        max_span: 64,
        align: 1,
    };
    let contained = vec![
        ByteRange::new(0, 128).unwrap(),
        ByteRange::new(32, 32).unwrap(),
    ];
    let c_spans = tight_span.plan(&contained, Some(512)).unwrap();
    assert_eq!(c_spans.len(), 1);
    assert_eq!((c_spans[0].offset, c_spans[0].len), (0, 128));

    // 3. Seeded property sweep over random unsorted/overlapping ranges & coalescing configs.
    let payload: Vec<u8> = (0..8192u32)
        .map(|i| (i.wrapping_mul(73) ^ (i >> 4)) as u8)
        .collect();
    let mut rng = SplitMix64::new(0xC0A1_E5CE);
    for case in 0..64usize {
        let max_gap = u64::from((rng.next_u32() % 256) as u16);
        let max_span = u64::from(128 + (rng.next_u32() % 1024));
        let align = 1u64 << (rng.next_u32() % 5); // 1, 2, 4, 8, 16
        let coalescer = RangeCoalescer {
            max_gap,
            max_span,
            align,
        };
        let n_ranges = 1 + (rng.next_u32() as usize % 24);
        let mut ranges = Vec::with_capacity(n_ranges);
        for _ in 0..n_ranges {
            let off = u64::from(rng.next_u32() % 7800);
            let len = u64::from(rng.next_u32() % 300);
            ranges.push(ByteRange::new(off, len).unwrap());
        }
        let spans = coalescer.plan(&ranges, Some(payload.len() as u64)).unwrap();
        let non_empty = ranges.iter().filter(|r| r.len > 0).count();
        assert!(spans.len() <= non_empty, "case {case}: spans > non_empty");
        for pair in spans.windows(2) {
            assert!(
                pair[0].offset <= pair[1].offset,
                "case {case}: unsorted output spans"
            );
            assert!(
                pair[0].offset + pair[0].len > pair[1].offset
                    || pair[1].offset - (pair[0].offset + pair[0].len) > max_gap
                    || (pair[1].offset + pair[1].len - pair[0].offset) > max_span,
                "case {case}: adjacent spans should have merged"
            );
        }

        let metered = MeteredSource::new(SliceSource::new(&payload));
        let out = metered
            .read_vectored_coalesced(&ranges, &coalescer)
            .unwrap();
        for (idx, r) in ranges.iter().enumerate() {
            let s = r.offset as usize;
            let e = s + r.len as usize;
            assert_eq!(out[idx], payload[s..e]);
        }
    }
}
