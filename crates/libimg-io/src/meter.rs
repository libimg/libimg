use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Point-in-time snapshot of [`IoMeter`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IoSnapshot {
    pub bytes_read: u64,
    pub range_requests: u64,
    pub backward_seeks: u64,
    pub coalesced_spans: u64,
    pub wasted_gap_bytes: u64,
}

impl IoSnapshot {
    /// Compute read amplification (`bytes_read / useful_bytes`), returning `1.0` when both are `0`
    /// and `f64::INFINITY` when `useful_bytes == 0` with `bytes_read > 0`.
    pub fn read_amplification(self, useful_bytes: u64) -> f64 {
        if useful_bytes == 0 {
            if self.bytes_read == 0 {
                1.0
            } else {
                f64::INFINITY
            }
        } else {
            (self.bytes_read as f64) / (useful_bytes as f64)
        }
    }
}

/// Lock-free atomic I/O meter tracking bytes read, range requests, backward seeks,
/// coalesced spans, and wasted gap bytes.
#[derive(Debug, Default)]
pub struct IoMeter {
    bytes_read: AtomicU64,
    range_requests: AtomicU64,
    backward_seeks: AtomicU64,
    coalesced_spans: AtomicU64,
    wasted_gap_bytes: AtomicU64,
    has_last_end: AtomicBool,
    last_end_offset: AtomicU64,
}

impl IoMeter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an actual read request at `[offset, offset + bytes)`.
    pub fn record_read(&self, offset: u64, bytes: u64) {
        self.range_requests.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(bytes, Ordering::Relaxed);

        let had_prev = self.has_last_end.swap(true, Ordering::Relaxed);
        let next_end = offset.saturating_add(bytes);
        let prev_end = self.last_end_offset.swap(next_end, Ordering::Relaxed);
        if had_prev && offset < prev_end {
            self.backward_seeks.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record coalesced span metadata from a vectored read plan.
    pub fn record_coalesced_batch(&self, spans: u64, wasted_gap_bytes: u64) {
        self.coalesced_spans.fetch_add(spans, Ordering::Relaxed);
        self.wasted_gap_bytes
            .fetch_add(wasted_gap_bytes, Ordering::Relaxed);
    }

    /// Total physical bytes read from the underlying [`crate::ByteSource`].
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    /// Total individual read/range requests issued.
    pub fn range_requests(&self) -> u64 {
        self.range_requests.load(Ordering::Relaxed)
    }

    /// Total backward seeks observed (`next_offset < prev_end_offset`).
    pub fn backward_seeks(&self) -> u64 {
        self.backward_seeks.load(Ordering::Relaxed)
    }

    /// Total coalesced spans executed.
    pub fn coalesced_spans(&self) -> u64 {
        self.coalesced_spans.load(Ordering::Relaxed)
    }

    /// Total gap/alignment padding bytes read beyond requested useful bytes.
    pub fn wasted_gap_bytes(&self) -> u64 {
        self.wasted_gap_bytes.load(Ordering::Relaxed)
    }

    /// Compute read amplification (`bytes_read / useful_bytes`).
    pub fn read_amplification(&self, useful_bytes: u64) -> f64 {
        self.snapshot().read_amplification(useful_bytes)
    }

    /// Capture a consistent snapshot of all counters.
    pub fn snapshot(&self) -> IoSnapshot {
        IoSnapshot {
            bytes_read: self.bytes_read(),
            range_requests: self.range_requests(),
            backward_seeks: self.backward_seeks(),
            coalesced_spans: self.coalesced_spans(),
            wasted_gap_bytes: self.wasted_gap_bytes(),
        }
    }

    /// Reset all counters to zero.
    pub fn reset(&self) {
        self.bytes_read.store(0, Ordering::Relaxed);
        self.range_requests.store(0, Ordering::Relaxed);
        self.backward_seeks.store(0, Ordering::Relaxed);
        self.coalesced_spans.store(0, Ordering::Relaxed);
        self.wasted_gap_bytes.store(0, Ordering::Relaxed);
        self.has_last_end.store(false, Ordering::Relaxed);
        self.last_end_offset.store(0, Ordering::Relaxed);
    }
}
