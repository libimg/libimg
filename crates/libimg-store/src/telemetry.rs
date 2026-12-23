use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Snapshot of `R0-R5` multi-representation cache, conversion, eviction, and idle-sync telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StoreTelemetry {
    pub tiles_converted_fg: u64,
    pub tiles_synced_idle: u64,
    pub tiles_aborted_cas: u64,
    pub tiles_synced_unread: u64,
    pub bytes_copied: u64,
    pub redundant_conversion_bytes: u64,
    pub fg_ns: u64,
    pub idle_ns: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub eviction_count: u64,
    pub bytes_evicted: u64,
    pub bytes_synced_idle: u64,
    pub bytes_synced_unread: u64,
}

impl StoreTelemetry {
    /// Foreground read cache hit rate in `[0.0, 1.0]`.
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits.saturating_add(self.cache_misses);
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }

    /// Fraction of idle-synced bytes that have not been read by foreground (`specs/benchmarks.md`).
    pub fn wasted_sync_ratio(&self) -> f64 {
        if self.bytes_synced_idle == 0 {
            0.0
        } else {
            self.bytes_synced_unread as f64 / self.bytes_synced_idle as f64
        }
    }
}

/// Lock-free atomic accumulator backing [`StoreTelemetry`].
#[derive(Debug, Default)]
pub struct AtomicStoreTelemetry {
    tiles_converted_fg: AtomicU64,
    tiles_synced_idle: AtomicU64,
    tiles_aborted_cas: AtomicU64,
    tiles_synced_unread: AtomicU64,
    bytes_copied: AtomicU64,
    redundant_conversion_bytes: AtomicU64,
    fg_ns: AtomicU64,
    idle_ns: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    eviction_count: AtomicU64,
    bytes_evicted: AtomicU64,
    bytes_synced_idle: AtomicU64,
    bytes_synced_unread: AtomicU64,
}

impl AtomicStoreTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_cache_miss(&self) {
        self.cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_fg_conversion(&self, bytes: u64, redundant_bytes: u64) {
        self.tiles_converted_fg.fetch_add(1, Ordering::Relaxed);
        self.bytes_copied.fetch_add(bytes, Ordering::Relaxed);
        if redundant_bytes > 0 {
            self.redundant_conversion_bytes
                .fetch_add(redundant_bytes, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_fg_ns(&self, ns: u64) {
        if ns > 0 {
            self.fg_ns.fetch_add(ns, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_idle_sync(&self, bytes: u64) {
        self.tiles_synced_idle.fetch_add(1, Ordering::Relaxed);
        self.tiles_synced_unread.fetch_add(1, Ordering::Relaxed);
        self.bytes_copied.fetch_add(bytes, Ordering::Relaxed);
        self.bytes_synced_idle.fetch_add(bytes, Ordering::Relaxed);
        self.bytes_synced_unread.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_idle_tile_consumed(&self, bytes: u64) {
        saturating_sub_atomic(&self.tiles_synced_unread, 1);
        saturating_sub_atomic(&self.bytes_synced_unread, bytes);
    }

    #[inline]
    pub fn record_idle_aborted_cas(&self, wasted_bytes: u64) {
        self.tiles_aborted_cas.fetch_add(1, Ordering::Relaxed);
        if wasted_bytes > 0 {
            self.redundant_conversion_bytes
                .fetch_add(wasted_bytes, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_idle_ns(&self, ns: u64) {
        if ns > 0 {
            self.idle_ns.fetch_add(ns, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_bytes_copied(&self, bytes: u64) {
        if bytes > 0 {
            self.bytes_copied.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_eviction(&self, bytes: u64) {
        self.eviction_count.fetch_add(1, Ordering::Relaxed);
        self.bytes_evicted.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StoreTelemetry {
        StoreTelemetry {
            tiles_converted_fg: self.tiles_converted_fg.load(Ordering::Relaxed),
            tiles_synced_idle: self.tiles_synced_idle.load(Ordering::Relaxed),
            tiles_aborted_cas: self.tiles_aborted_cas.load(Ordering::Relaxed),
            tiles_synced_unread: self.tiles_synced_unread.load(Ordering::Relaxed),
            bytes_copied: self.bytes_copied.load(Ordering::Relaxed),
            redundant_conversion_bytes: self.redundant_conversion_bytes.load(Ordering::Relaxed),
            fg_ns: self.fg_ns.load(Ordering::Relaxed),
            idle_ns: self.idle_ns.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            eviction_count: self.eviction_count.load(Ordering::Relaxed),
            bytes_evicted: self.bytes_evicted.load(Ordering::Relaxed),
            bytes_synced_idle: self.bytes_synced_idle.load(Ordering::Relaxed),
            bytes_synced_unread: self.bytes_synced_unread.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.tiles_converted_fg.store(0, Ordering::Relaxed);
        self.tiles_synced_idle.store(0, Ordering::Relaxed);
        self.tiles_aborted_cas.store(0, Ordering::Relaxed);
        self.tiles_synced_unread.store(0, Ordering::Relaxed);
        self.bytes_copied.store(0, Ordering::Relaxed);
        self.redundant_conversion_bytes.store(0, Ordering::Relaxed);
        self.fg_ns.store(0, Ordering::Relaxed);
        self.idle_ns.store(0, Ordering::Relaxed);
        self.cache_hits.store(0, Ordering::Relaxed);
        self.cache_misses.store(0, Ordering::Relaxed);
        self.eviction_count.store(0, Ordering::Relaxed);
        self.bytes_evicted.store(0, Ordering::Relaxed);
        self.bytes_synced_idle.store(0, Ordering::Relaxed);
        self.bytes_synced_unread.store(0, Ordering::Relaxed);
    }
}

#[inline]
fn saturating_sub_atomic(atom: &AtomicU64, delta: u64) {
    let mut cur = atom.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(delta);
        match atom.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}
