use std::io::{Cursor, Read};
use std::time::{Duration, Instant};

use libimg_core::{BudgetKind, ImgError, IoErrorKind, ResourceBudget};
use libimg_io::{
    ByteRange, ByteSource, CycleGuard, FileSource, IoMeter, MemorySource, MeteredSource,
    RangeCoalescer, SafeCursor, SliceSource, StreamSource, read_vectored_coalesced,
};

#[test]
fn safe_cursor_truncation_and_endian_reads_never_panic() {
    let payload = [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
    let mut cur = SafeCursor::with_base_offset(&payload, 100);
    assert_eq!(cur.read_u32_be().unwrap(), 0x1234_5678);
    assert_eq!(cur.stream_offset(), 104);
    assert_eq!(cur.read_u32_le().unwrap(), 0xF0DE_BC9A);
    assert!(cur.is_empty());

    // Truncated read reports exact stream offset and zero panic
    let err = cur.read_u8().unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));
    assert_eq!(err.offset(), Some(108));

    // Empty slice and usize::MAX read_bytes overflow
    let mut empty = SafeCursor::new(&[]);
    assert!(empty.read_u16_be().is_err());
    assert!(matches!(
        empty.read_bytes(usize::MAX),
        Err(ImgError::MalformedContainer { .. })
    ));

    let mut parent = SafeCursor::with_base_offset(&payload, 1000);
    let mut child = parent.sub_cursor(4).unwrap();
    assert_eq!(child.read_u16_be().unwrap(), 0x1234);
    assert_eq!(child.stream_offset(), 1002);
    assert_eq!(parent.stream_offset(), 1004);
}

#[test]
fn cycle_guard_aborts_circular_and_deep_ifd_bombs_fast_and_bounded() {
    let budget = ResourceBudget::default();

    // 1. Direct self-loop and 2-node IFD cycle (B4).
    // Warm up once (thread-local RandomState and allocator init) and take the
    // minimum of 32 samples so a single OS scheduling preemption on a shared
    // CI runner cannot flake the < 100 us sanity check; formal B1..B10 abort
    // latency gating lives in `libimg-bench`.
    let mut best = Duration::MAX;
    for iter in 0..=32 {
        let start = Instant::now();
        let mut guard = CycleGuard::from_budget(&budget);
        guard.visit_offset(8).unwrap();
        guard.visit_offset(4096).unwrap();
        let err = guard.visit_offset(8).unwrap_err();
        let elapsed = start.elapsed();
        assert!(matches!(
            err,
            ImgError::CycleDetected {
                offset: 8,
                step: 2,
                ..
            }
        ));
        assert_eq!(guard.steps(), 2);
        assert_eq!(guard.visited_count(), 2);
        if iter > 0 {
            best = best.min(elapsed);
        }
    }
    assert!(
        best.as_micros() < 100,
        "best-of-32 cycle abort took {}us (>= 100us)",
        best.as_micros()
    );

    // 2. 10,000-node linear IFD chain hits max_ifd_entries (< 64 KiB visited set)
    let mut chain_guard = CycleGuard::from_budget(&budget);
    let mut chain_err = None;
    for i in 0..10_000u64 {
        if let Err(e) = chain_guard.visit_offset(i * 64 + 8) {
            chain_err = Some(e);
            break;
        }
    }
    let chain_err = chain_err.expect("10k IFD chain must fail budget");
    assert_eq!(chain_err.kind(), Some(BudgetKind::IfdEntries));
    assert!(chain_guard.visited_count() <= budget.max_ifd_entries as usize);
    // Rough upper bound for HashSet<u64> bytes: visited_count * 16 B < 64 KiB
    assert!(chain_guard.visited_count() * 16 < 64 * 1024);

    // 3. Recursive ISOBMFF box nesting depth bomb (B7) + box size overflow
    let mut box_guard = CycleGuard::from_budget(&budget);
    assert!(matches!(
        box_guard.enter_box(u64::MAX - 4, 16, 8),
        Err(ImgError::IntegerOverflow { .. })
    ));
    let mut depth_err = None;
    for i in 0..200u64 {
        if let Err(e) = box_guard.enter_box(1024 + i * 32, 32, 8) {
            depth_err = Some(e);
            break;
        }
    }
    assert_eq!(depth_err.unwrap().kind(), Some(BudgetKind::RecursionDepth));
}

#[test]
fn range_coalescer_merges_sparse_tiles_with_low_amplification() {
    // Simulate a 4 MiB tiled image where each 64x64 RGBA8 tile is 16 KiB and tiles in a row
    // are separated by small 2 KiB gaps, while rows are 256 KiB apart.
    let data: Vec<u8> = (0usize..(4 * 1024 * 1024))
        .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
        .collect();
    let src = MeteredSource::new(MemorySource::new(data.clone()));

    let mut ranges = Vec::new();
    let tile_bytes = 16 * 1024u64;
    // 3 adjacent-ish tiles in row 0 (2 KiB gap each) + 2 tiles in row 2 (far away)
    ranges.push(ByteRange::new(100_000, tile_bytes).unwrap());
    ranges.push(ByteRange::new(100_000 + tile_bytes + 2048, tile_bytes).unwrap());
    ranges.push(ByteRange::new(100_000 + 2 * (tile_bytes + 2048), tile_bytes).unwrap());
    ranges.push(ByteRange::new(500_000, tile_bytes).unwrap());
    ranges.push(ByteRange::new(500_000 + tile_bytes + 1024, tile_bytes).unwrap());

    let useful_bytes: u64 = ranges.iter().map(|r| r.len).sum();
    let coalescer = RangeCoalescer {
        max_gap: 8 * 1024,
        max_span: 512 * 1024,
        align: 1,
    };

    let slices = src.read_vectored_coalesced(&ranges, &coalescer).unwrap();
    assert_eq!(slices.len(), ranges.len());
    for (r, s) in ranges.iter().zip(&slices) {
        let start = r.offset as usize;
        let end = start + r.len as usize;
        assert_eq!(s.as_slice(), &data[start..end]);
    }

    let snap = src.meter().snapshot();
    assert_eq!(snap.range_requests, 2);
    assert_eq!(snap.coalesced_spans, 2);
    assert_eq!(snap.wasted_gap_bytes, 2048 + 2048 + 1024);
    let amp = snap.read_amplification(useful_bytes);
    assert!(
        amp <= 1.5,
        "expected read_amplification <= 1.5x, got {amp:.4}"
    );
}

#[test]
fn range_coalescer_property_sparse_tile_grid_and_edge_cases() {
    // Overflow checks
    assert!(ByteRange::new(u64::MAX - 4, 8).is_err());
    let coalescer = RangeCoalescer::local_nvme();
    assert!(
        coalescer
            .plan(
                &[ByteRange {
                    offset: u64::MAX - 2,
                    len: 10
                }],
                None
            )
            .is_err()
    );

    // Deterministic multi-seed property check across unsorted, overlapping, and zero-length ranges
    let total_len = 2 * 1024 * 1024usize;
    let backing: Vec<u8> = (0..total_len)
        .map(|i| ((i * 17 + 3) & 0xFF) as u8)
        .collect();
    let source = MemorySource::new(backing.clone());

    for seed in 1u64..=16 {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut ranges = Vec::new();
        // Inject one zero-length range and duplicate/overlapping ranges
        ranges.push(ByteRange::new(128, 0).unwrap());
        for _ in 0..12 {
            let offset = (next_u64() % ((total_len - 32_768) as u64)) & !63;
            let len = 4096 + (next_u64() % 12_288);
            ranges.push(ByteRange::new(offset, len).unwrap());
        }
        // Duplicate an existing range out-of-order
        ranges.push(ranges[1]);

        let meter = IoMeter::new();
        let policy = RangeCoalescer {
            max_gap: 4096,
            max_span: 256 * 1024,
            align: 4096,
        };
        let got = read_vectored_coalesced(&source, &ranges, &policy, Some(&meter), None).unwrap();
        assert_eq!(got.len(), ranges.len());
        for (r, bytes) in ranges.iter().zip(&got) {
            let s = r.offset as usize;
            let e = s + r.len as usize;
            assert_eq!(bytes.as_slice(), &backing[s..e]);
        }
        assert!(meter.range_requests() <= ranges.len() as u64);
    }
}

#[test]
fn sources_memory_slice_stream_and_native_file_work_and_meter_backward_seeks() {
    let payload: Vec<u8> = (0u8..=255).cycle().take(4096).collect();

    // SliceSource + suffix
    let slice_src = SliceSource::new(&payload);
    assert!(slice_src.is_seekable());
    assert_eq!(slice_src.as_slice().unwrap().len(), 4096);
    assert_eq!(slice_src.read_suffix(16).unwrap(), &payload[4080..]);

    // Metered backward seek tracking
    let metered = MeteredSource::new(slice_src);
    let mut buf = [0u8; 32];
    metered.read_exact_at(512, &mut buf).unwrap();
    metered.read_exact_at(544, &mut buf).unwrap(); // sequential -> no backward seek
    assert_eq!(metered.meter().backward_seeks(), 0);
    metered.read_exact_at(128, &mut buf).unwrap(); // backward!
    assert_eq!(metered.meter().backward_seeks(), 1);

    // StreamSource sequential forward skip + backward seek rejection
    let stream = StreamSource::with_len(Cursor::new(payload.clone()), payload.len() as u64);
    assert!(!stream.is_seekable());
    let mut head = [0u8; 16];
    stream.read_exact_at(100, &mut head).unwrap();
    assert_eq!(&head, &payload[100..116]);
    let back_err = stream.read_at(50, &mut head).unwrap_err();
    assert!(matches!(
        back_err,
        ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            ..
        }
    ));

    // Native FileSource
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), &payload).unwrap();
    let fsrc = FileSource::open(tmp.path()).unwrap();
    assert_eq!(fsrc.len(), Some(4096));
    assert_eq!(fsrc.read_suffix(32).unwrap(), &payload[4064..]);
}

struct EintrReader {
    data: Vec<u8>,
    pos: usize,
    fail_next: bool,
}

impl Read for EintrReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.fail_next {
            self.fail_next = false;
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "simulated EINTR",
            ));
        }
        self.fail_next = true;
        let rem = &self.data[self.pos..];
        let n = rem.len().min(buf.len()).min(13);
        buf[..n].copy_from_slice(&rem[..n]);
        self.pos += n;
        Ok(n)
    }
}

#[test]
fn read_vectored_coalesced_rejects_aliased_oom_and_pre_alloc_eof() {
    // 1. Classic TIFF TileOffsets aliasing OOM bomb: 4096 aliased 512 KiB ranges
    let backing = vec![0xABu8; 512 * 1024];
    let src = MemorySource::new(backing);
    let aliased = vec![ByteRange::new(0, 512 * 1024).unwrap(); 4096];
    let budget = ResourceBudget {
        max_live_bytes: 1024 * 1024,
        max_total_bytes: 2 * 1024 * 1024,
        max_bytes_read: 1024 * 1024,
        ..ResourceBudget::strict()
    };
    let err = read_vectored_coalesced(
        &src,
        &aliased,
        &RangeCoalescer::default(),
        None,
        Some(&budget),
    )
    .unwrap_err();
    assert_eq!(err.kind(), Some(BudgetKind::LiveBytes));

    // 2. Single 1 GiB range against a 64-byte source fails pre-alloc with UnexpectedEof
    let tiny = MemorySource::new(vec![1u8; 64]);
    let oob = [ByteRange::new(0, 1024 * 1024 * 1024).unwrap()];
    let oob_err =
        read_vectored_coalesced(&tiny, &oob, &RangeCoalescer::default(), None, None).unwrap_err();
    assert!(matches!(
        oob_err,
        ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        }
    ));

    // 3. Unknown-length StreamSource with align=4096 tolerates trailing alignment pad at EOF
    let stream_payload: Vec<u8> = (0u8..=199).collect();
    let stream = StreamSource::new(Cursor::new(stream_payload.clone()));
    let meter = IoMeter::new();
    let slices = read_vectored_coalesced(
        &stream,
        &[ByteRange::new(16, 112).unwrap()],
        &RangeCoalescer::local_nvme(),
        Some(&meter),
        Some(&budget),
    )
    .unwrap();
    assert_eq!(slices[0], &stream_payload[16..128]);
    assert_eq!(meter.bytes_read(), 200);

    // 4. Non-power-of-two and absurd align values rejected cleanly
    assert!(
        RangeCoalescer {
            max_gap: 0,
            max_span: 4096,
            align: u64::MAX,
        }
        .plan(&[ByteRange::new(1, 1).unwrap()], None)
        .is_err()
    );
    assert!(
        RangeCoalescer {
            max_gap: 0,
            max_span: 4096,
            align: 3,
        }
        .plan(&[ByteRange::new(1, 1).unwrap()], None)
        .is_err()
    );
}

#[test]
fn metered_source_enforces_budget_across_streams_probes_and_vectored() {
    let strict = ResourceBudget {
        max_bytes_read: 1024,
        ..ResourceBudget::strict()
    };

    // 1. StreamSource 10 GiB forward skip blocked by MeteredSource before draining
    let stream = StreamSource::new(Cursor::new(vec![7u8; 4096]));
    let metered_stream = MeteredSource::with_budget(stream, strict.clone());
    let mut small = [0u8; 8];
    let skip_err = metered_stream
        .read_at(10_000_000_000, &mut small)
        .unwrap_err();
    assert_eq!(skip_err.kind(), Some(BudgetKind::BytesRead));
    assert_eq!(metered_stream.inner().position(), 0);

    // 2. Header probe (4096-byte buffer on 100-byte source) succeeds without false rejection
    let tiny = MeteredSource::with_budget(MemorySource::new(vec![42u8; 100]), strict.clone());
    let mut probe_buf = [0u8; 4096];
    assert_eq!(tiny.read_at(0, &mut probe_buf).unwrap(), 100);
    assert_eq!(tiny.meter().bytes_read(), 100);
    assert!(tiny.as_slice().is_none());

    // 3. Large read_exact_at on 5000-byte source hits max_bytes_read = 1024 cleanly
    let big = MeteredSource::with_budget(MemorySource::new(vec![9u8; 5000]), strict);
    let mut too_much = [0u8; 2048];
    let read_err = big.read_exact_at(0, &mut too_much).unwrap_err();
    assert_eq!(read_err.kind(), Some(BudgetKind::BytesRead));

    // 4. ByteSource::read_vectored on MeteredSource records coalesced_spans & wasted_gap_bytes
    let backing = vec![5u8; 8192];
    let metered_vec = MeteredSource::new(MemorySource::new(backing));
    let out = metered_vec
        .read_vectored(
            &[
                ByteRange::new(0, 512).unwrap(),
                ByteRange::new(1024, 512).unwrap(),
            ],
            &RangeCoalescer::default(),
        )
        .unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(metered_vec.meter().coalesced_spans(), 1);
    assert_eq!(metered_vec.meter().wasted_gap_bytes(), 512);

    // 5. EINTR retries transparently in StreamSource + read_exact_at
    let eintr_payload: Vec<u8> = (0u8..120).collect();
    let eintr_src = StreamSource::new(EintrReader {
        data: eintr_payload.clone(),
        pos: 0,
        fail_next: true,
    });
    let mut out_eintr = [0u8; 80];
    eintr_src.read_exact_at(20, &mut out_eintr).unwrap();
    assert_eq!(&out_eintr, &eintr_payload[20..100]);
}

#[test]
fn cycle_guard_inline_to_overflow_preserves_cycles_and_counts() {
    let mut guard = CycleGuard::new(20, 4);
    assert_eq!(guard.visited_count(), 0);

    // Fill all 8 inline slots (including offset 0, which matches the zeroed backing array).
    for i in 0u64..8 {
        guard.visit_offset(i * 16).unwrap();
        assert_eq!(guard.visited_count(), (i + 1) as usize);
    }
    assert!(matches!(
        guard.visit_offset(0),
        Err(ImgError::CycleDetected { offset: 0, .. })
    ));
    assert!(matches!(
        guard.visit_offset(7 * 16),
        Err(ImgError::CycleDetected { offset: 112, .. })
    ));
    assert_eq!(guard.visited_count(), 8);

    // Spill past the inline capacity into the HashSet overflow up to max_steps = 20.
    for i in 8u64..20 {
        guard.visit_offset(i * 16).unwrap();
        assert_eq!(guard.visited_count(), (i + 1) as usize);
    }
    // Both inline-era and overflow-era offsets must still trigger CycleDetected.
    for dup in [0u64, 7 * 16, 8 * 16, 15 * 16, 19 * 16] {
        assert!(
            matches!(
                guard.visit_offset(dup),
                Err(ImgError::CycleDetected { offset, .. }) if offset == dup
            ),
            "expected CycleDetected for offset {dup}"
        );
    }
    // A fresh 21st offset exceeds max_steps.
    assert_eq!(
        guard.visit_offset(20 * 16).unwrap_err().kind(),
        Some(BudgetKind::IfdEntries)
    );
    assert_eq!(guard.visited_count(), 20);
}
