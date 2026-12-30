#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, PoisonError};
use std::time::{Duration, Instant};

use libimg_core::{BudgetKind, ImgError, ImgResult, IoErrorKind, ResourceBudget};
use libimg_io::{
    ByteRange, ByteSink, ByteSource, CancellationToken, CopyMethod, DEFAULT_TRANSPORT_WORKERS,
    FileSource, HeaderRing, HeaderTeeAction, HeaderTeeConfig, HeaderTeeOutcome, IoBudget, IoMeter,
    MAX_SLAB_BYTES, MAX_SLAB_COUNT, MAX_STRIPE_BYTES, MAX_TRANSPORT_IN_FLIGHT,
    MAX_TRANSPORT_WORKERS, MemorySource, MultiSink, RangeCoalescer, RateLimiter, SlabPool,
    SlabPriority, StreamSource, StripedOptions, StripedReader, TeeErrorPolicy, TeeFanout,
    TeeOptions, TransportContext, VecSink, WriterSink, copy_file_fast, default_transport_workers,
    read_vectored_coalesced, stream_header_then_tee, stream_header_then_tee_source,
};

fn pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for i in 0..len {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        out.push(((x >> 33) as u8) ^ (i as u8));
    }
    out
}

fn lock_ok<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn collect_pool_ptrs(pool: &SlabPool) -> BTreeSet<usize> {
    let mut handles = Vec::with_capacity(pool.total_slabs());
    let mut ptrs = BTreeSet::new();
    for _ in 0..pool.total_slabs() {
        let mut h = pool.acquire(SlabPriority::Priority);
        ptrs.insert(h.buf_mut().as_ptr() as usize);
        handles.push(h);
    }
    ptrs
}

struct PtrRecordingSink {
    label: &'static str,
    data: Vec<u8>,
    ptrs: Vec<usize>,
    finished: bool,
    delay: Duration,
    fail_after: Option<usize>,
}

impl PtrRecordingSink {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            data: Vec::new(),
            ptrs: Vec::new(),
            finished: false,
            delay: Duration::ZERO,
            fail_after: None,
        }
    }
}

impl ByteSink for PtrRecordingSink {
    fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        if let Some(limit) = self.fail_after
            && self.data.len() + chunk.len() > limit
        {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::PermissionDenied,
                message: format!("{} injected failure", self.label),
                offset: Some(self.data.len() as u64),
            });
        }
        self.ptrs.push(chunk.as_ptr() as usize);
        self.data.extend_from_slice(chunk);
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        self.finished = true;
        Ok(())
    }

    fn label(&self) -> &str {
        self.label
    }
}

struct CountingReader<'a> {
    data: &'a [u8],
    pos: usize,
    max_step: usize,
    bytes_served: u64,
    calls: u64,
}

impl<'a> CountingReader<'a> {
    fn new(data: &'a [u8], max_step: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_step,
            bytes_served: 0,
            calls: 0,
        }
    }
}

impl Read for CountingReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.calls += 1;
        let rem = self.data.len() - self.pos;
        let n = rem.min(buf.len()).min(self.max_step);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        self.bytes_served += n as u64;
        Ok(n)
    }
}

struct ScriptedSource {
    data: Arc<[u8]>,
    known_len: bool,
    max_step: usize,
    interrupt_first: AtomicBool,
    delay_offset: Option<(u64, Duration)>,
    fail_offsets: Vec<(u64, IoErrorKind)>,
    calls: AtomicU64,
    bytes_served: AtomicU64,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

impl ScriptedSource {
    fn new(data: Vec<u8>) -> Self {
        Self {
            data: Arc::from(data),
            known_len: true,
            max_step: usize::MAX,
            interrupt_first: AtomicBool::new(false),
            delay_offset: None,
            fail_offsets: Vec::new(),
            calls: AtomicU64::new(0),
            bytes_served: AtomicU64::new(0),
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
        }
    }
}

impl ByteSource for ScriptedSource {
    fn len(&self) -> Option<u64> {
        self.known_len.then_some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        self.peak_in_flight.fetch_max(cur, Ordering::AcqRel);
        let res = (|| {
            if self.interrupt_first.swap(false, Ordering::AcqRel) {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::Interrupted,
                    message: "injected EINTR".to_owned(),
                    offset: Some(offset),
                });
            }
            if let Some((target, dur)) = self.delay_offset
                && offset == target
            {
                std::thread::sleep(dur);
            }
            for &(target, kind) in &self.fail_offsets {
                if offset == target {
                    return Err(ImgError::IoError {
                        io_kind: kind,
                        message: format!("injected error at {offset}"),
                        offset: Some(offset),
                    });
                }
            }
            let Ok(start) = usize::try_from(offset) else {
                return Ok(0);
            };
            if start >= self.data.len() || dst.is_empty() {
                return Ok(0);
            }
            let n = (self.data.len() - start).min(dst.len()).min(self.max_step);
            dst[..n].copy_from_slice(&self.data[start..start + n]);
            self.bytes_served.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        })();
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
        res
    }
}

#[test]
fn slab_pool_validation_and_budget_bounds() -> ImgResult<()> {
    assert!(SlabPool::new(0, 4, 0).is_err());
    assert!(SlabPool::new(MAX_SLAB_BYTES + 1, 1, 0).is_err());
    assert!(SlabPool::new(64, 0, 0).is_err());
    assert!(SlabPool::new(64, MAX_SLAB_COUNT + 1, 0).is_err());
    assert!(SlabPool::new(64, 4, 4).is_err());
    assert!(SlabPool::new(64, 4, 5).is_err());
    assert!(SlabPool::new(64, 1, 1).is_err());

    let single = SlabPool::new(64, 1, 0)?;
    assert_eq!(single.class_limit(SlabPriority::Bulk), 1);
    assert_eq!(single.class_limit(SlabPriority::Priority), 1);

    let chunk_tight = ResourceBudget {
        max_chunk_bytes: 512,
        ..ResourceBudget::default()
    };
    assert_eq!(
        SlabPool::with_budget(1024, 1, 0, &chunk_tight)
            .err()
            .and_then(|e| e.kind()),
        Some(BudgetKind::ChunkBytes)
    );

    let live_tight = ResourceBudget {
        max_live_bytes: 4096,
        ..ResourceBudget::default()
    };
    assert_eq!(
        SlabPool::with_budget(1024, 5, 1, &live_tight)
            .err()
            .and_then(|e| e.kind()),
        Some(BudgetKind::LiveBytes)
    );
    let pool = SlabPool::with_budget(1024, 4, 1, &live_tight)?;
    assert_eq!(pool.slab_bytes(), 1024);
    assert_eq!(pool.total_slabs(), 4);
    assert_eq!(pool.reserved_priority_slabs(), 1);
    assert_eq!(pool.class_limit(SlabPriority::Bulk), 3);
    assert_eq!(pool.class_limit(SlabPriority::Priority), 4);

    let mut h = pool.acquire(SlabPriority::Bulk);
    assert!(h.is_empty());
    assert_eq!(h.capacity(), 1024);
    assert!(h.set_len(1025).is_err());
    h.buf_mut()[..5].copy_from_slice(b"hello");
    h.set_len(5)?;
    assert_eq!(h.as_slice(), b"hello");
    h.as_mut_slice()[0] = b'H';
    let shared = h.freeze();
    assert_eq!(&*shared, b"Hello");
    assert_eq!(shared.capacity(), 1024);
    assert_eq!(shared.priority(), SlabPriority::Bulk);
    drop(shared);
    assert!(pool.acquire(SlabPriority::Bulk).freeze_len(1025).is_err());

    let st = pool.stats();
    assert_eq!(st.available, 4);
    assert_eq!(st.bulk_in_use, 0);
    assert_eq!(st.priority_in_use, 0);
    assert_eq!(st.acquires_bulk, 2);
    assert_eq!(st.releases, 2);
    assert_eq!(st.total_allocated_bytes, 4096);

    // Exact-fit 4 KiB budget omits alignment padding; spacious >= 4 KiB slabs
    // are 64-byte aligned and offset off 4 KiB page boundaries (no 4K aliasing).
    let exact_4k = SlabPool::with_budget(4096, 1, 0, &live_tight)?;
    assert_eq!(exact_4k.stats().total_allocated_bytes, 4096);
    let big = SlabPool::new(256 * 1024, 4, 1)?;
    for ptr in collect_pool_ptrs(&big) {
        assert!(ptr.is_multiple_of(64), "slab ptr {ptr:#x} not 64B-aligned");
        assert!(
            !ptr.is_multiple_of(4096),
            "slab ptr {ptr:#x} aliases 4 KiB page boundary"
        );
    }
    Ok(())
}

#[test]
fn slab_pool_priority_reservation_anti_starvation_and_cancel() -> ImgResult<()> {
    // 4 total slabs, 2 reserved for priority => bulk_limit = 2.
    let pool = SlabPool::new(256, 4, 2)?;
    let b1 = pool.acquire(SlabPriority::Bulk);
    let b2 = pool.acquire(SlabPriority::Bulk);
    assert!(pool.try_acquire(SlabPriority::Bulk).is_none());
    assert!(
        pool.acquire_timeout(SlabPriority::Bulk, Duration::from_millis(10))
            .is_none()
    );

    // Both reserved priority slots remain immediately available under bulk saturation.
    let p1 = pool.try_acquire(SlabPriority::Priority);
    let p2 = pool.try_acquire(SlabPriority::Priority);
    assert!(p1.is_some() && p2.is_some());
    assert!(pool.try_acquire(SlabPriority::Priority).is_none());

    // Under bulk saturation (bulk_in_use == bulk_limit == 2), freeing a
    // reserved priority slot strictly serves the priority waiter even with a
    // concurrent bulk waiter; freeing a bulk slot then unblocks bulk.
    // (Strict priority-before-bulk ordering when `b1` frees first is verified
    // deterministically by polling `state.priority_waiters == 1` in
    // `transport::tests::slab_pool_priority_waiter_precedes_bulk`.)
    let order = Arc::new(Mutex::new(Vec::new()));
    let prio_got = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(Barrier::new(3));
    let cancel_bulk = CancellationToken::new();
    std::thread::scope(|scope| {
        let pool_b = pool.clone();
        let order_b = Arc::clone(&order);
        let ready_b = Arc::clone(&ready);
        let cancel_b = cancel_bulk.clone();
        let bulk_th = scope.spawn(move || {
            ready_b.wait();
            let res = pool_b.acquire_cancellable(SlabPriority::Bulk, &cancel_b);
            if let Ok(h) = res {
                lock_ok(&order_b).push("bulk");
                drop(h);
                true
            } else {
                false
            }
        });

        let pool_p = pool.clone();
        let order_p = Arc::clone(&order);
        let ready_p = Arc::clone(&ready);
        let prio_got_p = Arc::clone(&prio_got);
        let prio_th = scope.spawn(move || {
            ready_p.wait();
            let h = pool_p.acquire(SlabPriority::Priority);
            lock_ok(&order_p).push("priority");
            prio_got_p.store(true, Ordering::Release);
            h
        });

        ready.wait();
        drop(p1);
        let p3 = prio_th.join().ok();
        assert!(p3.is_some());
        assert!(prio_got.load(Ordering::Acquire));
        assert_eq!(*lock_ok(&order), vec!["priority"]);

        // Now free p3 and b1 so bulk waiter can acquire cleanly.
        drop(p3);
        drop(b1);
        assert_eq!(bulk_th.join().ok(), Some(true));
    });
    assert_eq!(*lock_ok(&order), vec!["priority", "bulk"]);

    // Cancelling a blocked priority waiter returns Cancelled promptly and
    // leaves no leaked priority_waiters count blocking future bulk acquires.
    // (`b2` and `p2` are still held, so acquiring `b3` and `p4` fills all 4.)
    let b3 = pool.acquire(SlabPriority::Bulk);
    let p4 = pool.acquire(SlabPriority::Priority);
    assert_eq!(pool.stats().available, 0);
    let cancel_p = CancellationToken::new();
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let cp = cancel_p.clone();
        let pool_p = pool.clone();
        let th = scope.spawn(move || pool_p.acquire_cancellable(SlabPriority::Priority, &cp));
        std::thread::sleep(Duration::from_millis(15));
        cancel_p.cancel();
        let res = th.join().ok();
        assert!(matches!(res, Some(Err(ImgError::Cancelled { .. }))));
    });
    assert!(t0.elapsed() < Duration::from_secs(2));
    drop((b2, b3, p2, p4));
    assert!(pool.try_acquire(SlabPriority::Bulk).is_some());

    let st = pool.stats();
    assert_eq!(st.available, 4);
    assert_eq!(st.acquires_bulk + st.acquires_priority, st.releases);
    Ok(())
}

#[test]
fn shared_slab_concurrent_clone_drop_never_leaks_or_reallocates() -> ImgResult<()> {
    let pool = SlabPool::new(512, 3, 1)?;
    let initial_ptrs = collect_pool_ptrs(&pool);
    assert_eq!(initial_ptrs.len(), 3);

    // Force 4 threads to drop clones of the same SharedSlab simultaneously at a barrier.
    for round in 0..40u8 {
        let prio = if round % 3 == 0 {
            SlabPriority::Priority
        } else {
            SlabPriority::Bulk
        };
        let mut h = pool.acquire(prio);
        assert!(initial_ptrs.contains(&(h.buf_mut().as_ptr() as usize)));
        h.buf_mut()[..16].fill(round);
        let shared = h.freeze_len(16)?;
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(4);
            for _ in 0..4 {
                let c = shared.clone();
                let b = &barrier;
                handles.push(scope.spawn(move || {
                    assert!(c.iter().all(|&v| v == round));
                    b.wait();
                    drop(c);
                }));
            }
            drop(shared);
            for th in handles {
                assert!(th.join().is_ok());
            }
        });
    }

    let st = pool.stats();
    assert_eq!(st.available, 3);
    assert_eq!(st.bulk_in_use, 0);
    assert_eq!(st.priority_in_use, 0);
    assert_eq!(st.acquires_bulk + st.acquires_priority, st.releases);
    Ok(())
}

#[test]
fn io_budget_worker_cap_and_rate_limiter_pacing_and_cancel() -> ImgResult<()> {
    const {
        assert!(DEFAULT_TRANSPORT_WORKERS >= 8 && DEFAULT_TRANSPORT_WORKERS <= 16);
    }
    let dw = default_transport_workers();
    assert!((1..=DEFAULT_TRANSPORT_WORKERS).contains(&dw));
    assert_eq!(IoBudget::default().effective_workers(), dw);
    assert!(!IoBudget::unlimited().is_rate_limited());

    for bad in [
        IoBudget {
            max_bytes_per_sec: Some(0),
            ..IoBudget::default()
        },
        IoBudget {
            burst_bytes: Some(0),
            ..IoBudget::default()
        },
        IoBudget {
            max_iops: Some(0),
            ..IoBudget::default()
        },
        IoBudget {
            burst_iops: Some(0),
            ..IoBudget::default()
        },
        IoBudget {
            max_workers: Some(0),
            ..IoBudget::default()
        },
        IoBudget {
            max_workers: Some(MAX_TRANSPORT_WORKERS + 1),
            ..IoBudget::default()
        },
        IoBudget {
            max_in_flight: Some(0),
            ..IoBudget::default()
        },
        IoBudget {
            max_in_flight: Some(MAX_TRANSPORT_IN_FLIGHT + 1),
            ..IoBudget::default()
        },
    ] {
        assert!(bad.validate().is_err());
        assert!(RateLimiter::new(bad).is_err());
    }

    // Byte-rate pacing: burst 1000, rate 10_000 B/s, acquire 2000 (> burst) => ~100 ms.
    let byte_lim = RateLimiter::new(IoBudget {
        max_bytes_per_sec: Some(10_000),
        burst_bytes: Some(1_000),
        ..IoBudget::default()
    })?;
    assert!(byte_lim.is_rate_limited());
    assert!(!byte_lim.try_acquire(1_001, 0));
    let t0 = Instant::now();
    byte_lim.acquire(2_000, 1, None)?;
    let elapsed = t0.elapsed();
    assert!(
        elapsed >= Duration::from_millis(80),
        "expected >= 80ms byte pacing, got {elapsed:?}"
    );
    let st = byte_lim.stats();
    assert_eq!(st.bytes_granted, 2_000);
    assert_eq!(st.ops_granted, 1);
    assert!(st.waits >= 1);

    // IOPS pacing: burst 1, rate 20 ops/s, acquire 3 ops => ~100 ms.
    let iops_lim = RateLimiter::new(IoBudget {
        max_iops: Some(20),
        burst_iops: Some(1),
        ..IoBudget::default()
    })?;
    let t0 = Instant::now();
    for _ in 0..3 {
        iops_lim.acquire(0, 1, None)?;
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed >= Duration::from_millis(80),
        "expected >= 80ms IOPS pacing, got {elapsed:?}"
    );

    // Instant mid-wait cancellation via CancellationToken::cancel.
    let slow = RateLimiter::new(IoBudget {
        max_bytes_per_sec: Some(1),
        burst_bytes: Some(1),
        ..IoBudget::default()
    })?;
    let cancel = CancellationToken::new();
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let c = cancel.clone();
        let l = slow.clone();
        let th = scope.spawn(move || l.acquire(10_000, 0, Some(&c)));
        std::thread::sleep(Duration::from_millis(20));
        cancel.cancel();
        assert!(matches!(
            th.join().ok(),
            Some(Err(ImgError::Cancelled { .. }))
        ));
    });
    assert!(t0.elapsed() < Duration::from_secs(1));

    // External Arc<AtomicBool> flip without calling token.cancel().
    let raw_flag = Arc::new(AtomicBool::new(false));
    let ext_token = CancellationToken::from_flag(Arc::clone(&raw_flag));
    assert!(!ext_token.as_flag().load(Ordering::Acquire));
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let t = ext_token.clone();
        let th = scope.spawn(move || t.wait_timeout(Duration::from_secs(10)));
        std::thread::sleep(Duration::from_millis(15));
        raw_flag.store(true, Ordering::Release);
        assert_eq!(th.join().ok(), Some(true));
    });
    assert!(t0.elapsed() < Duration::from_secs(1));
    assert!(matches!(
        ext_token.check("test"),
        Err(ImgError::Cancelled { .. })
    ));
    Ok(())
}

#[test]
fn multisink_slab_reuse_1to1_1to2_and_zero_copy_prefix() -> ImgResult<()> {
    let payload = pattern_bytes(64 * 1024 + 333, 7);
    let budget = ResourceBudget::default();
    let pool = SlabPool::new(1024, 5, 1)?;
    let pool_ptrs = collect_pool_ptrs(&pool);

    // Undersized pool is rejected before reading.
    let too_small = SlabPool::new(512, 2, 0)?;
    let mut dummy = VecSink::new("d");
    let mut sinks: [&mut dyn ByteSink; 1] = [&mut dummy];
    let mut cur = &payload[..];
    assert!(
        MultiSink::new(TeeOptions {
            chunk_bytes: 1024,
            ..TeeOptions::default()
        })
        .pump_reader_with_transport(
            None,
            &mut cur,
            &mut sinks,
            &budget,
            &TransportContext {
                pool: Some(&too_small),
                ..TransportContext::new()
            },
            None,
        )
        .is_err()
    );
    assert_eq!(cur.len(), payload.len());

    // 1->1 sequential and 1->2 parallel with HeaderRing prefix + range tap + observer.
    for fanout in [TeeFanout::Sequential, TeeFanout::Parallel] {
        let mut reader = CountingReader::new(&payload, 1024);
        let mut ring = HeaderRing::new(512)?;
        assert_eq!(ring.fill_from_reader(&mut reader, &budget)?, 512);
        let prefix_ptr = ring.as_slice().as_ptr() as usize;

        let mut s1 = PtrRecordingSink::new("s1");
        let mut s2 = PtrRecordingSink::new("s2");
        let meter = IoMeter::new();
        let limiter = RateLimiter::new(IoBudget::unlimited())?;
        let ctx = TransportContext {
            pool: Some(&pool),
            priority: SlabPriority::Bulk,
            limiter: Some(&limiter),
            meter: Some(&meter),
            cancel: None,
        };
        let mut tee = MultiSink::new(TeeOptions {
            chunk_bytes: 1024,
            fanout,
            in_flight_chunks: 2,
            error_policy: TeeErrorPolicy::FailFast,
        });
        tee.add_range_tap(ByteRange::new(400, 1500)?)?;
        let mut observed = Vec::new();
        let mut obs = |chunk: &[u8]| -> ImgResult<()> {
            observed.extend_from_slice(chunk);
            Ok(())
        };

        let report = if fanout == TeeFanout::Sequential {
            let mut one: [&mut dyn ByteSink; 1] = [&mut s1];
            tee.pump_reader_with_transport(
                Some(&ring),
                &mut reader,
                &mut one,
                &budget,
                &ctx,
                Some(&mut obs),
            )?
        } else {
            let mut two: [&mut dyn ByteSink; 2] = [&mut s1, &mut s2];
            tee.pump_reader_with_transport(
                Some(&ring),
                &mut reader,
                &mut two,
                &budget,
                &ctx,
                Some(&mut obs),
            )?
        };

        assert_eq!(report.header_bytes_flushed, 512);
        assert_eq!(report.bytes_read_from_input, (payload.len() - 512) as u64);
        assert_eq!(report.total_bytes, payload.len() as u64);
        assert_eq!(reader.bytes_served, payload.len() as u64);
        assert_eq!(meter.bytes_read(), (payload.len() - 512) as u64);
        assert_eq!(limiter.stats().bytes_granted, (payload.len() - 512) as u64);
        assert_eq!(observed, payload);
        assert_eq!(report.range_taps[0].bytes, &payload[400..1900]);
        assert!(s1.finished && s1.data == payload);
        // First chunk borrows directly from HeaderRing; every remaining chunk
        // comes strictly from the preallocated SlabPool backing buffers.
        assert_eq!(s1.ptrs[0], prefix_ptr);
        for &ptr in &s1.ptrs[1..] {
            assert!(pool_ptrs.contains(&ptr), "unexpected non-pool chunk ptr");
        }
        if fanout == TeeFanout::Parallel {
            assert!(s2.finished && s2.data == payload);
            assert_eq!(s2.ptrs, s1.ptrs);
        }
    }

    // Parallel 1->2 with only 1 bulk slab (total=2, reserved=1) never deadlocks.
    let tight_pool = SlabPool::new(512, 2, 1)?;
    let mut s1 = PtrRecordingSink::new("s1");
    let mut s2 = PtrRecordingSink::new("s2");
    let mut two: [&mut dyn ByteSink; 2] = [&mut s1, &mut s2];
    let src = MemorySource::from(payload[..8192].to_vec());
    let ctx = TransportContext {
        pool: Some(&tight_pool),
        priority: SlabPriority::Bulk,
        ..TransportContext::new()
    };
    let rep = MultiSink::new(TeeOptions {
        chunk_bytes: 512,
        fanout: TeeFanout::Parallel,
        in_flight_chunks: 4,
        error_policy: TeeErrorPolicy::FailFast,
    })
    .pump_source_with_transport(None, &src, &mut two, &budget, &ctx, None)?;
    assert_eq!(rep.total_bytes, 8192);
    assert_eq!(s1.data, &payload[..8192]);
    assert_eq!(s2.data, &payload[..8192]);
    assert_eq!(tight_pool.stats().peak_in_use, 1);
    assert_eq!(tight_pool.stats().available, 2);

    // BestEffort with pooled parallel fan-out returns all slabs and finishes healthy sink.
    let mut bad = PtrRecordingSink::new("bad");
    bad.fail_after = Some(600);
    let mut good = PtrRecordingSink::new("good");
    let mut pair: [&mut dyn ByteSink; 2] = [&mut bad, &mut good];
    let rep = MultiSink::new(TeeOptions {
        chunk_bytes: 512,
        fanout: TeeFanout::Parallel,
        in_flight_chunks: 2,
        error_policy: TeeErrorPolicy::BestEffort,
    })
    .pump_source_with_transport(None, &src, &mut pair, &budget, &ctx, None)?;
    assert_eq!(rep.sink_errors.len(), 1);
    assert_eq!(rep.sink_errors[0].label, "bad");
    assert!(!bad.finished && good.finished && good.data == payload[..8192]);
    assert_eq!(tight_pool.stats().available, 2);
    Ok(())
}

#[test]
fn multisink_4to4_shared_pool_with_priority_headroom_and_cancel() -> ImgResult<()> {
    let budget = ResourceBudget::default();
    // 4 concurrent bulk transfers contend for 3 bulk slabs while 1 priority
    // slab remains reserved and immediately usable by a foreground transfer.
    let pool = SlabPool::new(1024, 4, 1)?;
    let payloads: Vec<Vec<u8>> = (0..4).map(|i| pattern_bytes(32 * 1024, 100 + i)).collect();
    let prio_payload = pattern_bytes(16 * 1024, 999);
    let meter = IoMeter::new();

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for data in &payloads {
            let pool_ref = &pool;
            let meter_ref = &meter;
            let budget_ref = &budget;
            handles.push(scope.spawn(move || -> ImgResult<Vec<u8>> {
                let mut sink = PtrRecordingSink::new("bulk");
                sink.delay = Duration::from_micros(200);
                let mut sinks: [&mut dyn ByteSink; 1] = [&mut sink];
                let ctx = TransportContext {
                    pool: Some(pool_ref),
                    priority: SlabPriority::Bulk,
                    meter: Some(meter_ref),
                    ..TransportContext::new()
                };
                let mut cur = &data[..];
                MultiSink::new(TeeOptions {
                    chunk_bytes: 1024,
                    ..TeeOptions::default()
                })
                .pump_reader_with_transport(None, &mut cur, &mut sinks, budget_ref, &ctx, None)?;
                assert!(sink.finished);
                Ok(sink.data)
            }));
        }

        // Foreground priority read completes concurrently without starving.
        let prio_th = scope.spawn(|| -> ImgResult<Vec<u8>> {
            let mut sink = VecSink::new("prio");
            let mut sinks: [&mut dyn ByteSink; 1] = [&mut sink];
            let ctx = TransportContext {
                pool: Some(&pool),
                priority: SlabPriority::Priority,
                meter: Some(&meter),
                ..TransportContext::new()
            };
            let mut cur = &prio_payload[..];
            MultiSink::new(TeeOptions {
                chunk_bytes: 1024,
                ..TeeOptions::default()
            })
            .pump_reader_with_transport(None, &mut cur, &mut sinks, &budget, &ctx, None)?;
            assert!(sink.is_finished());
            Ok(sink.into_inner())
        });

        for (i, h) in handles.into_iter().enumerate() {
            assert_eq!(h.join().ok(), Some(Ok(payloads[i].clone())));
        }
        assert_eq!(prio_th.join().ok(), Some(Ok(prio_payload.clone())));
    });

    assert_eq!(meter.bytes_read(), (4 * 32 * 1024 + 16 * 1024) as u64);
    let st = pool.stats();
    assert_eq!(st.available, 4);
    assert_eq!(st.acquires_bulk + st.acquires_priority, st.releases);

    // Mid-transfer cancellation (both Sequential and Parallel, incl. BestEffort)
    // aborts promptly, returns Cancelled, and never calls finish().
    for (fanout, error_policy) in [
        (TeeFanout::Sequential, TeeErrorPolicy::FailFast),
        (TeeFanout::Parallel, TeeErrorPolicy::BestEffort),
    ] {
        let cancel = CancellationToken::new();
        let slow = RateLimiter::new(IoBudget {
            max_bytes_per_sec: Some(256),
            burst_bytes: Some(256),
            ..IoBudget::default()
        })?;
        let data = pattern_bytes(16 * 1024, 55);
        let mut s1 = VecSink::new("s1");
        let mut s2 = VecSink::new("s2");
        let t0 = Instant::now();
        std::thread::scope(|scope| {
            let c = cancel.clone();
            let killer = scope.spawn(move || {
                std::thread::sleep(Duration::from_millis(25));
                c.cancel();
            });
            let mut sinks: [&mut dyn ByteSink; 2] = [&mut s1, &mut s2];
            let ctx = TransportContext {
                pool: Some(&pool),
                limiter: Some(&slow),
                cancel: Some(&cancel),
                ..TransportContext::new()
            };
            let mut cur = &data[..];
            let res = MultiSink::new(TeeOptions {
                chunk_bytes: 256,
                fanout,
                in_flight_chunks: 2,
                error_policy,
            })
            .pump_reader_with_transport(None, &mut cur, &mut sinks, &budget, &ctx, None);
            assert!(matches!(res, Err(ImgError::Cancelled { .. })), "{res:?}");
            assert!(killer.join().is_ok());
        });
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert!(!s1.is_finished() && !s2.is_finished());
        assert_eq!(pool.stats().available, 4);
    }
    Ok(())
}

#[test]
fn stream_header_then_tee_reader_and_source_accounting() -> ImgResult<()> {
    let payload = pattern_bytes(4096 + 77, 19);
    let budget = ResourceBudget::default();
    let pool = SlabPool::new(512, 4, 1)?;

    // Skip stops immediately after reading only the header.
    let mut reader = CountingReader::new(&payload, 128);
    let meter = IoMeter::new();
    let cfg = HeaderTeeConfig {
        header_bytes: 256,
        tee: TeeOptions {
            chunk_bytes: 512,
            fanout: TeeFanout::Parallel,
            in_flight_chunks: 2,
            error_policy: TeeErrorPolicy::FailFast,
        },
        transport: TransportContext {
            pool: Some(&pool),
            meter: Some(&meter),
            ..TransportContext::new()
        },
    };
    let out = stream_header_then_tee::<_, VecSink, _>(
        &mut reader,
        &cfg,
        &budget,
        |hdr| {
            assert_eq!(hdr, &payload[..256]);
            Ok(HeaderTeeAction::Skip)
        },
        None,
    )?;
    assert!(matches!(
        out,
        HeaderTeeOutcome::Skipped {
            header_bytes_read: 256,
            reached_eof: false
        }
    ));
    assert_eq!(reader.bytes_served, 256);
    assert_eq!(meter.bytes_read(), 256);

    // Callback error reads zero remainder bytes.
    let mut reader = CountingReader::new(&payload, 512);
    let err = stream_header_then_tee::<_, VecSink, _>(
        &mut reader,
        &cfg,
        &budget,
        |_| Err(ImgError::unsupported("rejected magic", Some(0))),
        None,
    );
    assert!(matches!(err, Err(ImgError::UnsupportedFeature { .. })));
    assert_eq!(reader.bytes_served, 256);

    // Homogeneous 1->2 Tee with exact 1-read accounting, range tap, and observer.
    let mut reader = CountingReader::new(&payload, 300);
    let meter = IoMeter::new();
    let cfg = HeaderTeeConfig {
        transport: TransportContext {
            pool: Some(&pool),
            meter: Some(&meter),
            ..TransportContext::new()
        },
        ..cfg
    };
    let mut seen = Vec::new();
    let mut obs = |c: &[u8]| -> ImgResult<()> {
        seen.extend_from_slice(c);
        Ok(())
    };
    let out = stream_header_then_tee(
        &mut reader,
        &cfg,
        &budget,
        |hdr| {
            assert_eq!(hdr, &payload[..256]);
            Ok(HeaderTeeAction::Tee {
                sinks: vec![VecSink::new("a"), VecSink::new("b")],
                range_taps: vec![ByteRange::new(200, 600)?],
            })
        },
        Some(&mut obs),
    )?;
    match out {
        HeaderTeeOutcome::Streamed { sinks, report } => {
            assert_eq!(report.header_bytes_flushed, 256);
            assert_eq!(report.bytes_read_from_input, (payload.len() - 256) as u64);
            assert_eq!(report.total_bytes, payload.len() as u64);
            assert_eq!(report.range_taps[0].bytes, &payload[200..800]);
            assert_eq!(sinks.len(), 2);
            for s in &sinks {
                assert!(s.is_finished());
                assert_eq!(s.as_slice(), payload.as_slice());
            }
        }
        HeaderTeeOutcome::Skipped { .. } => {
            return Err(ImgError::malformed("unexpected Skip", None));
        }
    }
    assert_eq!(reader.bytes_served, payload.len() as u64);
    assert_eq!(meter.bytes_read(), payload.len() as u64);
    assert_eq!(seen, payload);

    // Heterogeneous Box<dyn ByteSink> and 0-sink hash-only pass.
    let tmp = tempfile::tempdir()?;
    let dst_path = tmp.path().join("het.bin");
    let dst_file = fs::File::create(&dst_path)?;
    let mut cur = &payload[..];
    let het = stream_header_then_tee(
        &mut cur,
        &cfg,
        &budget,
        |_| {
            let sinks: Vec<Box<dyn ByteSink>> = vec![
                Box::new(VecSink::new("mem")),
                Box::new(WriterSink::new("file", dst_file)),
            ];
            Ok(HeaderTeeAction::Tee {
                sinks,
                range_taps: Vec::new(),
            })
        },
        None,
    )?;
    assert!(matches!(het, HeaderTeeOutcome::Streamed { .. }));
    assert_eq!(fs::read(&dst_path)?, payload);

    // Empty, short EOF, and exact header_bytes EOF + 0 sinks.
    for len in [0usize, 100, 256] {
        let mut r = CountingReader::new(&payload[..len], 512);
        let mut got = Vec::new();
        let mut cb = |c: &[u8]| -> ImgResult<()> {
            got.extend_from_slice(c);
            Ok(())
        };
        let res = stream_header_then_tee::<_, VecSink, _>(
            &mut r,
            &cfg,
            &budget,
            |hdr| {
                assert_eq!(hdr, &payload[..len]);
                Ok(HeaderTeeAction::Tee {
                    sinks: Vec::new(),
                    range_taps: Vec::new(),
                })
            },
            Some(&mut cb),
        )?;
        assert!(matches!(res, HeaderTeeOutcome::Streamed { .. }));
        assert_eq!(got, &payload[..len]);
        assert_eq!(r.bytes_served, len as u64);
    }

    // Source variant enforces combined max_range_requests across header + remainder:
    // 256B header (1 req) + 1024B remainder at 512B chunks (2 reqs) = 3 total reqs.
    let src = ScriptedSource::new(payload[..1280].to_vec());
    let mut req_budget = ResourceBudget {
        max_range_requests: 2,
        ..ResourceBudget::default()
    };
    let err = stream_header_then_tee_source::<_, VecSink, _>(
        &src,
        &cfg,
        &req_budget,
        |_| {
            Ok(HeaderTeeAction::Tee {
                sinks: vec![VecSink::new("s")],
                range_taps: Vec::new(),
            })
        },
        None,
    );
    assert_eq!(
        err.err().and_then(|e| e.kind()),
        Some(BudgetKind::RangeRequests)
    );

    req_budget.max_range_requests = 3;
    let src_meter = IoMeter::new();
    let src_cfg = HeaderTeeConfig {
        transport: TransportContext {
            pool: Some(&pool),
            meter: Some(&src_meter),
            ..TransportContext::new()
        },
        ..cfg
    };
    let src2 = ScriptedSource::new(payload[..1280].to_vec());
    let ok = stream_header_then_tee_source(
        &src2,
        &src_cfg,
        &req_budget,
        |_| {
            Ok(HeaderTeeAction::Tee {
                sinks: vec![VecSink::new("s")],
                range_taps: Vec::new(),
            })
        },
        None,
    )?;
    assert!(matches!(ok, HeaderTeeOutcome::Streamed { .. }));
    assert_eq!(src2.calls.load(Ordering::Relaxed), 3);
    assert_eq!(src2.bytes_served.load(Ordering::Relaxed), 1280);
    assert_eq!(src_meter.bytes_read(), 1280);
    assert_eq!(src_meter.range_requests(), 3);

    // Skipping a file larger than max_bytes_read succeeds when header fits.
    let small_read = ResourceBudget {
        max_bytes_read: 256,
        ..ResourceBudget::default()
    };
    let skipped = stream_header_then_tee_source::<_, VecSink, _>(
        &src2,
        &src_cfg,
        &small_read,
        |_| Ok(HeaderTeeAction::Skip),
        None,
    )?;
    assert!(matches!(
        skipped,
        HeaderTeeOutcome::Skipped {
            header_bytes_read: 256,
            reached_eof: false
        }
    ));
    Ok(())
}

#[test]
fn copy_file_fast_kernel_buffered_guards_and_cancel() -> ImgResult<()> {
    let tmp = tempfile::tempdir()?;
    let payload = pattern_bytes(32 * 1024 + 19, 31);
    let src = tmp.path().join("src.bin");
    let dst = tmp.path().join("dst.bin");
    fs::write(&src, &payload)?;
    let budget = ResourceBudget::default();

    // KernelCopy fast path.
    let meter = IoMeter::new();
    let rep = copy_file_fast(
        &src,
        &dst,
        &budget,
        &TransportContext {
            meter: Some(&meter),
            ..TransportContext::new()
        },
    )?;
    assert_eq!(rep.method, CopyMethod::KernelCopy);
    assert_eq!(rep.bytes_copied, payload.len() as u64);
    assert_eq!(meter.bytes_read(), payload.len() as u64);
    assert_eq!(fs::read(&dst)?, payload);

    // Empty file.
    let empty_src = tmp.path().join("empty.bin");
    let empty_dst = tmp.path().join("empty_dst.bin");
    fs::write(&empty_src, b"")?;
    let rep = copy_file_fast(&empty_src, &empty_dst, &budget, &TransportContext::new())?;
    assert_eq!(rep.bytes_copied, 0);
    assert_eq!(fs::read(&empty_dst)?, b"");

    // Same-file guard refuses to truncate src (including via hard link on Unix).
    assert!(copy_file_fast(&src, &src, &budget, &TransportContext::new()).is_err());
    assert_eq!(fs::read(&src)?, payload);
    #[cfg(unix)]
    {
        let link = tmp.path().join("src_link.bin");
        fs::hard_link(&src, &link)?;
        assert!(copy_file_fast(&src, &link, &budget, &TransportContext::new()).is_err());
        assert_eq!(fs::read(&src)?, payload);
    }

    // Directory source rejected.
    assert!(
        copy_file_fast(
            tmp.path(),
            tmp.path().join("dir_out"),
            &budget,
            &TransportContext::new()
        )
        .is_err()
    );

    // max_bytes_read enforced before copying.
    let tight = ResourceBudget {
        max_bytes_read: (payload.len() - 1) as u64,
        ..ResourceBudget::default()
    };
    let over_dst = tmp.path().join("over.bin");
    assert_eq!(
        copy_file_fast(&src, &over_dst, &tight, &TransportContext::new())
            .err()
            .and_then(|e| e.kind()),
        Some(BudgetKind::BytesRead)
    );
    assert!(!over_dst.exists());

    // Rate-limited copy routes through BufferedFallback and reuses SlabPool.
    let pool = SlabPool::new(4096, 2, 1)?;
    let lim = RateLimiter::new(IoBudget {
        max_bytes_per_sec: Some(10_000_000),
        burst_bytes: Some(10_000_000),
        ..IoBudget::default()
    })?;
    let bmeter = IoMeter::new();
    let bdst = tmp.path().join("buffered.bin");
    let rep = copy_file_fast(
        &src,
        &bdst,
        &budget,
        &TransportContext {
            pool: Some(&pool),
            limiter: Some(&lim),
            meter: Some(&bmeter),
            ..TransportContext::new()
        },
    )?;
    assert_eq!(rep.method, CopyMethod::BufferedFallback);
    assert_eq!(rep.bytes_copied, payload.len() as u64);
    assert_eq!(bmeter.bytes_read(), payload.len() as u64);
    assert_eq!(pool.stats().acquires_bulk, 1);
    assert_eq!(pool.stats().available, 2);
    assert_eq!(fs::read(&bdst)?, payload);

    // Pre-cancelled copy fails before creating dst.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let cdst = tmp.path().join("cancelled.bin");
    assert!(matches!(
        copy_file_fast(
            &src,
            &cdst,
            &budget,
            &TransportContext {
                cancel: Some(&cancel),
                ..TransportContext::new()
            }
        ),
        Err(ImgError::Cancelled { .. })
    ));
    assert!(!cdst.exists());
    Ok(())
}

#[test]
fn striped_reader_coalesced_ranges_parity_budget_and_errors() -> ImgResult<()> {
    let budget = ResourceBudget::default();
    assert!(
        StripedOptions {
            stripe_bytes: 0,
            ..StripedOptions::default()
        }
        .validate(&budget)
        .is_err()
    );
    assert!(
        StripedOptions {
            stripe_bytes: MAX_STRIPE_BYTES + 1,
            ..StripedOptions::default()
        }
        .validate(&budget)
        .is_err()
    );
    assert!(
        StripedOptions {
            workers: Some(0),
            ..StripedOptions::default()
        }
        .validate(&budget)
        .is_err()
    );
    assert!(
        StripedOptions {
            max_in_flight: 0,
            ..StripedOptions::default()
        }
        .validate(&budget)
        .is_err()
    );
    assert!(
        StripedOptions {
            coalescer: RangeCoalescer {
                align: 3,
                ..RangeCoalescer::default()
            },
            ..StripedOptions::default()
        }
        .validate(&budget)
        .is_err()
    );

    let payload = pattern_bytes(128 * 1024 + 500, 77);
    let ranges = vec![
        ByteRange::new(90_000, 1200)?,
        ByteRange::new(100, 200)?,
        ByteRange::new(250, 300)?, // overlaps previous
        ByteRange::new(100, 200)?, // duplicate
        ByteRange::new(5000, 0)?,  // empty
        ByteRange::new(600, 150)?, // within gap of [100..550)
        ByteRange::new(40_000, 4096)?,
        ByteRange::new(44_200, 1024)?,
        ByteRange::new(120_000, 3000)?,
        ByteRange::new(131_000, 572)?, // touches exact EOF
    ];
    let coalescer = RangeCoalescer {
        max_gap: 512,
        max_span: 16 * 1024,
        align: 1,
    };

    let mem = MemorySource::from(payload.clone());
    let ref_meter = IoMeter::new();
    let expected =
        read_vectored_coalesced(&mem, &ranges, &coalescer, Some(&ref_meter), Some(&budget))?;

    // Small slab pool (1024 B) exercises both pooled spans and oversized-span fallback.
    let pool = SlabPool::new(1024, 3, 1)?;
    let mut scripted = ScriptedSource::new(payload.clone());
    scripted.max_step = 333;
    scripted.interrupt_first.store(true, Ordering::Release);
    let dyn_src: Arc<dyn ByteSource> = Arc::new(scripted);

    let meter = IoMeter::new();
    let reader = StripedReader::new(StripedOptions {
        workers: Some(4),
        max_in_flight: 4,
        coalescer,
        ..StripedOptions::default()
    });
    let got = reader.read_ranges(
        dyn_src.as_ref(),
        &ranges,
        &budget,
        &TransportContext {
            pool: Some(&pool),
            meter: Some(&meter),
            ..TransportContext::new()
        },
    )?;
    assert_eq!(got, expected);
    assert_eq!(meter.bytes_read(), ref_meter.bytes_read());
    assert_eq!(meter.coalesced_spans(), ref_meter.coalesced_spans());
    assert_eq!(meter.wasted_gap_bytes(), ref_meter.wasted_gap_bytes());
    assert!(pool.stats().acquires_bulk >= 1);
    assert_eq!(pool.stats().available, 3);

    // Non-seekable StreamSource falls back to sequential cleanly.
    let stream = StreamSource::new(std::io::Cursor::new(payload.clone()));
    let got_stream = reader.read_ranges(&stream, &ranges, &budget, &TransportContext::new())?;
    assert_eq!(got_stream, expected);

    // Unknown-length aligned source with tight max_bytes_read never exceeds budget.
    let mut unk = ScriptedSource::new(payload[..10_000].to_vec());
    unk.known_len = false;
    let aligned = StripedReader::new(StripedOptions {
        workers: Some(4),
        max_in_flight: 4,
        coalescer: RangeCoalescer {
            max_gap: 0,
            max_span: 4096,
            align: 1024,
        },
        ..StripedOptions::default()
    });
    let unk_ranges = vec![ByteRange::new(0, 100)?, ByteRange::new(4096, 100)?];
    let unk_budget = ResourceBudget {
        max_bytes_read: 250,
        max_live_bytes: 4096,
        max_chunk_bytes: 2048,
        ..ResourceBudget::default()
    };
    let unk_meter = IoMeter::new();
    let unk_got = aligned.read_ranges(
        &unk,
        &unk_ranges,
        &unk_budget,
        &TransportContext {
            meter: Some(&unk_meter),
            ..TransportContext::new()
        },
    )?;
    assert_eq!(unk_got[0], &payload[..100]);
    assert_eq!(unk_got[1], &payload[4096..4196]);
    assert!(unk_meter.bytes_read() <= 250);

    // Too-tight max_live_bytes fails closed with LiveBytes.
    let tiny_live = ResourceBudget {
        max_live_bytes: 128,
        ..ResourceBudget::default()
    };
    assert_eq!(
        StripedReader::default()
            .read_ranges(
                &mem,
                &[ByteRange::new(0, 256)?],
                &tiny_live,
                &TransportContext::new()
            )
            .err()
            .and_then(|e| e.kind()),
        Some(BudgetKind::LiveBytes)
    );

    // Out-of-bounds range rejected before reading.
    let oob_src = ScriptedSource::new(payload[..100].to_vec());
    assert!(matches!(
        reader.read_ranges(
            &oob_src,
            &[ByteRange::new(90, 20)?],
            &budget,
            &TransportContext::new()
        ),
        Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            ..
        })
    ));
    assert_eq!(oob_src.calls.load(Ordering::Relaxed), 0);

    // Deterministic lowest-span-index error when multiple spans fail (and not masked by abort).
    let mut err_src = ScriptedSource::new(payload[..8192].to_vec());
    err_src.fail_offsets = vec![
        (0, IoErrorKind::PermissionDenied),
        (4096, IoErrorKind::TimedOut),
    ];
    err_src.delay_offset = Some((0, Duration::from_millis(20)));
    let err_res = reader.read_ranges(
        &err_src,
        &[ByteRange::new(0, 64)?, ByteRange::new(4096, 64)?],
        &budget,
        &TransportContext::new(),
    );
    assert!(matches!(
        err_res,
        Err(ImgError::IoError {
            io_kind: IoErrorKind::PermissionDenied | IoErrorKind::TimedOut,
            ..
        })
    ));
    Ok(())
}

#[test]
fn striped_reader_stream_range_order_no_deadlock_and_read_into() -> ImgResult<()> {
    let payload = pattern_bytes(64 * 1024 + 123, 2026);
    let budget = ResourceBudget::default();

    // Delayed stripe 0 while later stripes finish first: output stays strictly in order.
    let mut src = ScriptedSource::new(payload.clone());
    src.delay_offset = Some((1000, Duration::from_millis(30)));
    src.max_step = 700;
    src.interrupt_first.store(true, Ordering::Release);

    let pool = SlabPool::new(2048, 5, 1)?;
    let pool_ptrs = collect_pool_ptrs(&pool);
    let meter = IoMeter::new();
    let reader = StripedReader::new(StripedOptions {
        stripe_bytes: 2048,
        workers: Some(4),
        max_in_flight: 4,
        ..StripedOptions::default()
    });

    let range = ByteRange::new(1000, 40_000)?;
    let mut collected = Vec::new();
    let mut next_expected = 1000u64;
    let rep = reader.stream_range(
        &src,
        range,
        &budget,
        &TransportContext {
            pool: Some(&pool),
            meter: Some(&meter),
            ..TransportContext::new()
        },
        |off, chunk| {
            assert_eq!(off, next_expected);
            assert!(pool_ptrs.contains(&(chunk.as_ptr() as usize)));
            next_expected += chunk.len() as u64;
            collected.extend_from_slice(chunk);
            Ok(())
        },
    )?;
    assert_eq!(rep.bytes_read, 40_000);
    assert_eq!(rep.stripes_read, 40_000u64.div_ceil(2048));
    assert_eq!(rep.workers_used, 4);
    assert_eq!(collected, &payload[1000..41_000]);
    assert_eq!(meter.bytes_read(), 40_000);
    assert_eq!(pool.stats().available, 5);

    // Parallel acquire-before-claim deadlock test: pool has 4 bulk slabs
    // (so workers_used = 4 enters the parallel path), but 3 are held externally,
    // leaving strictly 1 free bulk slab for all 4 workers!
    let held = [
        pool.acquire(SlabPriority::Bulk),
        pool.acquire(SlabPriority::Bulk),
        pool.acquire(SlabPriority::Bulk),
    ];
    let mut out_one = Vec::new();
    let rep_one = reader.stream_range(
        &MemorySource::from(payload.clone()),
        ByteRange::new(0, 16 * 1024)?,
        &budget,
        &TransportContext {
            pool: Some(&pool),
            ..TransportContext::new()
        },
        |_, chunk| {
            out_one.extend_from_slice(chunk);
            Ok(())
        },
    )?;
    assert_eq!(rep_one.workers_used, 4);
    assert_eq!(out_one, &payload[..16 * 1024]);
    // Reserved priority slot was never touched and stays available.
    assert!(pool.try_acquire(SlabPriority::Priority).is_some());
    drop(held);
    assert_eq!(pool.stats().available, 5);

    // Pool with class_limit(Bulk) == 1 falls back to 1 worker cleanly.
    let one_pool = SlabPool::new(2048, 2, 1)?;
    let mut out_seq = Vec::new();
    let rep_seq = reader.stream_range(
        &MemorySource::from(payload.clone()),
        ByteRange::new(0, 8192)?,
        &budget,
        &TransportContext {
            pool: Some(&one_pool),
            ..TransportContext::new()
        },
        |_, c| {
            out_seq.extend_from_slice(c);
            Ok(())
        },
    )?;
    assert_eq!(rep_seq.workers_used, 1);
    assert_eq!(out_seq, &payload[..8192]);

    // Tight ResourceBudget clamps workers_used to fit max_live_bytes (2 * 2048 = 4096).
    let clamp_budget = ResourceBudget {
        max_live_bytes: 4096,
        ..ResourceBudget::default()
    };
    let rep_clamp = reader.stream_range(
        &MemorySource::from(payload.clone()),
        ByteRange::new(0, 16 * 1024)?,
        &clamp_budget,
        &TransportContext::new(),
        |_, _| Ok(()),
    )?;
    assert_eq!(rep_clamp.workers_used, 2);

    // IoBudget max_workers / max_in_flight cap enforced via RateLimiter & from_io_budget.
    let ib = IoBudget {
        max_workers: Some(2),
        max_in_flight: Some(2),
        ..IoBudget::default()
    };
    assert_eq!(StripedOptions::from_io_budget(&ib).effective_workers(), 2);
    let cap_lim = RateLimiter::new(ib)?;
    let rep_ib = reader.stream_range(
        &MemorySource::from(payload.clone()),
        ByteRange::new(0, 16 * 1024)?,
        &budget,
        &TransportContext {
            limiter: Some(&cap_lim),
            ..TransportContext::new()
        },
        |_, _| Ok(()),
    )?;
    assert_eq!(rep_ib.workers_used, 2);

    // Empty range & undersized pool & callback abort & mid-stream cancellation.
    let empty_rep = reader.stream_range(
        &MemorySource::from(payload.clone()),
        ByteRange::new(0, 0)?,
        &budget,
        &TransportContext::new(),
        |_, _| Err(ImgError::malformed("must not run", None)),
    )?;
    assert_eq!(empty_rep.bytes_read, 0);
    assert_eq!(empty_rep.workers_used, 0);

    let small_pool = SlabPool::new(1024, 2, 0)?;
    assert!(
        reader
            .stream_range(
                &MemorySource::from(payload.clone()),
                ByteRange::new(0, 4096)?,
                &budget,
                &TransportContext {
                    pool: Some(&small_pool),
                    ..TransportContext::new()
                },
                |_, _| Ok(()),
            )
            .is_err()
    );

    let cb_err = reader.stream_range(
        &MemorySource::from(payload.clone()),
        ByteRange::new(0, 32 * 1024)?,
        &budget,
        &TransportContext {
            pool: Some(&pool),
            ..TransportContext::new()
        },
        |off, _| {
            if off >= 4096 {
                Err(ImgError::unsupported("stop consumer", Some(off)))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(cb_err, Err(ImgError::UnsupportedFeature { .. })));
    assert_eq!(pool.stats().available, 5);

    // Mid-stream cancellation with slow RateLimiter.
    let slow = RateLimiter::new(IoBudget {
        max_bytes_per_sec: Some(512),
        burst_bytes: Some(512),
        ..IoBudget::default()
    })?;
    let cancel = CancellationToken::new();
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let c = cancel.clone();
        let killer = scope.spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            c.cancel();
        });
        let res = reader.stream_range(
            &MemorySource::from(payload.clone()),
            ByteRange::new(0, 32 * 1024)?,
            &budget,
            &TransportContext {
                pool: Some(&pool),
                limiter: Some(&slow),
                cancel: Some(&cancel),
                ..TransportContext::new()
            },
            |_, _| Ok(()),
        );
        assert!(matches!(res, Err(ImgError::Cancelled { .. })), "{res:?}");
        assert!(killer.join().is_ok());
        Ok::<(), ImgError>(())
    })?;
    assert!(t0.elapsed() < Duration::from_secs(2));
    assert_eq!(pool.stats().available, 5);

    // Non-seekable stream_range fallback with forward skip.
    let stream = StreamSource::new(std::io::Cursor::new(payload.clone()));
    let mut seq_buf = Vec::new();
    let srep = reader.stream_range(
        &stream,
        ByteRange::new(500, 5000)?,
        &budget,
        &TransportContext::new(),
        |_, c| {
            seq_buf.extend_from_slice(c);
            Ok(())
        },
    )?;
    assert_eq!(srep.workers_used, 1);
    assert_eq!(seq_buf, &payload[500..5500]);

    // read_into over a real FileSource (parallel pread on Unix).
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("striped.bin");
    fs::write(&path, &payload)?;
    let fsrc = FileSource::open(&path)?;
    let mut dst = vec![0u8; payload.len()];
    let rmeter = IoMeter::new();
    let rrep = reader.read_into(
        &fsrc,
        0,
        &mut dst,
        &budget,
        &TransportContext {
            meter: Some(&rmeter),
            ..TransportContext::new()
        },
    )?;
    assert_eq!(rrep.bytes_read, payload.len() as u64);
    assert_eq!(rrep.workers_used, 4);
    assert_eq!(rmeter.bytes_read(), payload.len() as u64);
    assert_eq!(dst, payload);
    assert_eq!(
        reader
            .read_into(&fsrc, 0, &mut [], &budget, &TransportContext::new())?
            .workers_used,
        0
    );
    Ok(())
}

struct CancelOnFinishSink {
    token: CancellationToken,
    data: Vec<u8>,
}

impl ByteSink for CancelOnFinishSink {
    fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
        self.data.extend_from_slice(chunk);
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        self.token.cancel();
        Err(ImgError::Cancelled {
            reason: "sink finish cancelled".to_owned(),
        })
    }

    fn label(&self) -> &str {
        "cancel-on-finish"
    }
}

struct PanicFirstSpanSource {
    data: Vec<u8>,
    calls: AtomicUsize,
}

impl ByteSource for PanicFirstSpanSource {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let call = self.calls.fetch_add(1, Ordering::AcqRel);
        if call == 0 {
            std::panic::panic_any("injected span worker panic");
        }
        let start = offset as usize;
        let end = (start + dst.len()).min(self.data.len());
        let n = end.saturating_sub(start);
        dst[..n].copy_from_slice(&self.data[start..end]);
        Ok(n)
    }
}

#[test]
fn transport_backoff_finish_cancel_panic_abort_and_copy_mode() -> ImgResult<()> {
    let budget = ResourceBudget::default();

    // Sequential BestEffort surfaces Cancelled when the final sink's finish()
    // cancels the token and returns Cancelled (matching parallel fan-out).
    let payload = pattern_bytes(32 * 1024, 0x55);
    for fanout in [TeeFanout::Sequential, TeeFanout::Parallel] {
        let cancel = CancellationToken::new();
        let mut ok_sink = VecSink::new("ok");
        let mut fin_sink = CancelOnFinishSink {
            token: cancel.clone(),
            data: Vec::new(),
        };
        let mut sinks: [&mut dyn ByteSink; 2] = [&mut ok_sink, &mut fin_sink];
        let tee = MultiSink::new(TeeOptions {
            chunk_bytes: 4096,
            in_flight_chunks: 1,
            fanout,
            error_policy: TeeErrorPolicy::BestEffort,
        });
        let res = tee.pump_reader_with_transport(
            None,
            &mut std::io::Cursor::new(&payload),
            &mut sinks,
            &budget,
            &TransportContext {
                cancel: Some(&cancel),
                ..TransportContext::new()
            },
            None,
        );
        assert!(matches!(res, Err(ImgError::Cancelled { .. })), "{res:?}");
    }

    // Parallel fan-out with cancel token, depth=1 (exercises adaptive backoff),
    // and last-live-sink move (including when the trailing sink fails early).
    let pool = SlabPool::new(4096, 3, 0)?;
    let cancel = CancellationToken::new();
    let mut s0 = PtrRecordingSink::new("s0");
    s0.delay = Duration::from_micros(150);
    let mut s1 = PtrRecordingSink::new("s1");
    s1.fail_after = Some(4096);
    let mut sinks: [&mut dyn ByteSink; 2] = [&mut s0, &mut s1];
    let tee = MultiSink::new(TeeOptions {
        chunk_bytes: 4096,
        in_flight_chunks: 1,
        fanout: TeeFanout::Parallel,
        error_policy: TeeErrorPolicy::BestEffort,
    });
    let rep = tee.pump_reader_with_transport(
        None,
        &mut std::io::Cursor::new(&payload),
        &mut sinks,
        &budget,
        &TransportContext {
            pool: Some(&pool),
            cancel: Some(&cancel),
            ..TransportContext::new()
        },
        None,
    )?;
    assert_eq!(rep.sink_errors.len(), 1);
    assert_eq!(rep.sink_errors[0].index, 1);
    assert_eq!(s0.data, payload);
    assert_eq!(pool.stats().available, 3);
    assert_eq!(
        pool.stats().acquires_bulk + pool.stats().acquires_priority,
        pool.stats().releases
    );

    // AbortOnPanic in read_spans_parallel wakes/aborts a rate-limited sibling
    // promptly instead of waiting out the remaining spans.
    let src = PanicFirstSpanSource {
        data: pattern_bytes(16 * 1024, 0x77),
        calls: AtomicUsize::new(0),
    };
    let ranges: Vec<ByteRange> = (0..8u64)
        .map(|i| ByteRange::new(i * 1024, 512))
        .collect::<ImgResult<_>>()?;
    let slow = RateLimiter::new(IoBudget {
        max_iops: Some(1),
        burst_iops: Some(1),
        ..IoBudget::default()
    })?;
    let reader = StripedReader::new(StripedOptions {
        workers: Some(2),
        max_in_flight: 4,
        coalescer: RangeCoalescer::zero_copy(),
        ..StripedOptions::default()
    });
    let t0 = Instant::now();
    let res = reader.read_ranges(
        &src,
        &ranges,
        &budget,
        &TransportContext {
            limiter: Some(&slow),
            ..TransportContext::new()
        },
    );
    assert!(matches!(res, Err(ImgError::IoError { .. })), "{res:?}");
    assert!(t0.elapsed() < Duration::from_secs(3));
    assert!(src.calls.load(Ordering::Acquire) < ranges.len());

    // On Unix, copy_file_buffered creates dst with src's mode immediately
    // (never exposing a 0600 source as 0644 mid-copy before set_permissions)
    // and also succeeds for a read-only 0400 source.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir()?;
        let src_priv = tmp.path().join("priv.bin");
        fs::write(&src_priv, &payload)?;
        fs::set_permissions(&src_priv, fs::Permissions::from_mode(0o600))?;

        let dst_partial = tmp.path().join("priv_partial.bin");
        let slow_copy = RateLimiter::new(IoBudget {
            max_bytes_per_sec: Some(1024),
            burst_bytes: Some(1024),
            ..IoBudget::default()
        })?;
        let cancel_copy = CancellationToken::new();
        std::thread::scope(|scope| -> ImgResult<()> {
            let dst_ref = &dst_partial;
            let cc = cancel_copy.clone();
            let watcher = scope.spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !dst_ref.exists() && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                let mode = fs::metadata(dst_ref).map(|m| m.permissions().mode() & 0o777);
                cc.cancel();
                mode
            });
            let copy_res = copy_file_fast(
                &src_priv,
                &dst_partial,
                &budget,
                &TransportContext {
                    limiter: Some(&slow_copy),
                    cancel: Some(&cancel_copy),
                    ..TransportContext::new()
                },
            );
            assert!(
                matches!(copy_res, Err(ImgError::Cancelled { .. })),
                "{copy_res:?}"
            );
            let mid_mode = watcher.join().ok().and_then(Result::ok);
            assert!(
                mid_mode.is_some_and(|m| m & 0o077 == 0),
                "unexpected mid-copy mode: {mid_mode:?}"
            );
            Ok(())
        })?;
        assert_eq!(fs::metadata(&dst_partial)?.permissions().mode() & 0o077, 0);

        let fast_lim = RateLimiter::new(IoBudget {
            max_bytes_per_sec: Some(1024 * 1024 * 1024),
            burst_bytes: Some(1024 * 1024 * 1024),
            ..IoBudget::default()
        })?;
        let src_ro = tmp.path().join("ro.bin");
        let dst_ro = tmp.path().join("ro_copy.bin");
        fs::write(&src_ro, &payload)?;
        fs::set_permissions(&src_ro, fs::Permissions::from_mode(0o400))?;
        let crep = copy_file_fast(
            &src_ro,
            &dst_ro,
            &budget,
            &TransportContext {
                limiter: Some(&fast_lim),
                ..TransportContext::new()
            },
        )?;
        assert_eq!(crep.method, CopyMethod::BufferedFallback);
        assert_eq!(crep.bytes_copied, payload.len() as u64);
        assert_eq!(fs::metadata(&dst_ro)?.permissions().mode() & 0o777, 0o400);
        assert_eq!(fs::read(&dst_ro)?, payload);
    }

    Ok(())
}
