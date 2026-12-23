use std::io::Cursor;
use std::time::Instant;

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

    // 1. Direct self-loop and 2-node IFD cycle (B4)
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
    assert!(
        elapsed.as_micros() < 100,
        "cycle abort took {}us (>= 100us)",
        elapsed.as_micros()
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
