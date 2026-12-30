//! Pure-I/O high-throughput transport primitives: bounded preallocated
//! [`SlabPool`] with reserved foreground priority headroom, cooperative
//! [`CancellationToken`], capped-worker [`IoBudget`], exact integer
//! token-bucket [`RateLimiter`], shared [`TransportContext`], and safe
//! [`copy_file_fast`] with buffered fallback.
//!
//! All primitives are strictly `#![forbid(unsafe_code)]`, carry zero
//! application/metadata/catalog policy, and avoid floating-point arithmetic.

use std::fmt;
use std::fs;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use libimg_core::{ImgError, ImgResult, IoErrorKind, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::meter::IoMeter;
use crate::tee::{
    DEFAULT_TEE_CHUNK_BYTES, MAX_TEE_CHUNK_BYTES, MultiSink, TeeOptions, WriterSink, io_err,
    try_alloc_vec,
};

/// Default fixed slab size for [`SlabPool`] (`256 KiB`).
pub const DEFAULT_SLAB_BYTES: usize = DEFAULT_TEE_CHUNK_BYTES;
/// Hard upper bound on a single [`SlabPool`] slab (`64 MiB`).
pub const MAX_SLAB_BYTES: usize = MAX_TEE_CHUNK_BYTES;
/// Hard upper bound on the number of preallocated slabs in one [`SlabPool`].
pub const MAX_SLAB_COUNT: usize = 4096;

/// Default upper cap on parallel transport worker threads (`12`, in `8..=16`).
///
/// Capping default parallelism avoids kernel page-cache, tmpfs, and allocator
/// contention observed when spawning `available_parallelism()` threads on
/// high-core-count hosts.
pub const DEFAULT_TRANSPORT_WORKERS: usize = 12;
/// Hard upper bound on explicitly configured transport worker threads.
pub const MAX_TRANSPORT_WORKERS: usize = 64;
/// Default maximum number of concurrently in-flight transport ranges/stripes.
pub const DEFAULT_MAX_IN_FLIGHT: usize = 16;
/// Hard upper bound on concurrently in-flight transport ranges/stripes.
pub const MAX_TRANSPORT_IN_FLIGHT: usize = 256;

const NANOS_PER_SEC: u128 = 1_000_000_000;
const MAX_WAIT_SLICE_NS: u128 = 60 * NANOS_PER_SEC;
const CANCEL_POLL_SLICE: Duration = Duration::from_millis(5);
// Cache-line alignment + 1-line offset away from 4 KiB page boundaries avoids
// both unaligned `mmap` allocator headers (`page + 0x10`) and 4K-aliasing
// stalls against page-aligned kernel page-cache pages during `read`/`write`.
const SLAB_CACHE_LINE: usize = 64;
const SLAB_PAGE_BYTES: usize = 4096;
const SLAB_ALIGN_PAD: usize = SLAB_CACHE_LINE * 2 - 1;

#[derive(Clone)]
struct SlabBuf {
    raw: Box<[u8]>,
    offset: usize,
    len: usize,
}

impl SlabBuf {
    fn allocate(slab_bytes: usize, pad: usize) -> ImgResult<Self> {
        let alloc_len = slab_bytes.checked_add(pad).ok_or_else(|| {
            ImgError::overflow(
                "slab_buf_alloc_len",
                Some(slab_bytes as u64),
                Some(pad as u64),
            )
        })?;
        let mut buf = try_alloc_vec(alloc_len, "SlabPool slab")?;
        buf.resize(alloc_len, 0);
        let raw = buf.into_boxed_slice();
        let offset = if pad >= SLAB_ALIGN_PAD {
            let addr = raw.as_ptr() as usize;
            let mut off = (SLAB_CACHE_LINE - (addr % SLAB_CACHE_LINE)) % SLAB_CACHE_LINE;
            if addr.wrapping_add(off).is_multiple_of(SLAB_PAGE_BYTES) {
                off += SLAB_CACHE_LINE;
            }
            off
        } else {
            0
        };
        Ok(Self {
            raw,
            offset,
            len: slab_bytes,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.raw[self.offset..self.offset + self.len]
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        let start = self.offset;
        let end = start + self.len;
        &mut self.raw[start..end]
    }
}

pub(crate) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Return the default transport worker count for the current host, clamped to
/// `1..=DEFAULT_TRANSPORT_WORKERS`.
pub fn default_transport_workers() -> usize {
    std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .clamp(1, DEFAULT_TRANSPORT_WORKERS)
}

/// Cooperative, thread-safe cancellation signal backed by an [`AtomicBool`] and
/// a [`Condvar`] for prompt wakeup of sleeping waiters.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    inner: Arc<CancelInner>,
}

#[derive(Debug)]
struct CancelInner {
    flag: Arc<AtomicBool>,
    external_flag: bool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    /// Create a new uncancelled token with instant [`Condvar`] wakeup on
    /// [`Self::cancel`].
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelInner {
                flag: Arc::new(AtomicBool::new(false)),
                external_flag: false,
                lock: Mutex::new(()),
                cv: Condvar::new(),
            }),
        }
    }

    /// Wrap a caller-owned shared [`AtomicBool`].
    ///
    /// Calling [`Self::cancel`] wakes waiters immediately; if a caller flips
    /// `flag` directly, [`Self::wait_timeout`] observes the change within a
    /// bounded `5 ms` poll interval.
    pub fn from_flag(flag: Arc<AtomicBool>) -> Self {
        Self {
            inner: Arc::new(CancelInner {
                flag,
                external_flag: true,
                lock: Mutex::new(()),
                cv: Condvar::new(),
            }),
        }
    }

    /// Trigger cancellation and wake all threads blocked in
    /// [`Self::wait_timeout`]. Idempotent.
    pub fn cancel(&self) {
        let _guard = lock_unpoisoned(&self.inner.lock);
        self.inner.flag.store(true, Ordering::Release);
        self.inner.cv.notify_all();
    }

    /// Returns `true` once cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.inner.flag.load(Ordering::Acquire)
    }

    /// Borrow the underlying [`AtomicBool`] for integration with external
    /// polling loops.
    ///
    /// Prefer [`Self::cancel`] when triggering cancellation so sleeping waiters
    /// wake immediately (or construct via [`Self::from_flag`] if an external
    /// caller mutates the flag directly).
    #[inline]
    pub fn as_flag(&self) -> &AtomicBool {
        &self.inner.flag
    }

    /// Return `Err(ImgError::Cancelled)` if cancellation has been requested.
    #[inline]
    pub fn check(&self, context: &str) -> ImgResult<()> {
        if self.is_cancelled() {
            Err(ImgError::Cancelled {
                reason: format!("{context}: cancelled"),
            })
        } else {
            Ok(())
        }
    }

    /// Wait up to `timeout` for cancellation. Returns `true` if cancelled
    /// before or during the wait, `false` if `timeout` elapsed.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.is_cancelled() {
            return true;
        }
        if timeout.is_zero() {
            return false;
        }
        let start = Instant::now();
        let mut guard = lock_unpoisoned(&self.inner.lock);
        loop {
            if self.is_cancelled() {
                return true;
            }
            let elapsed = start.elapsed();
            if elapsed >= timeout {
                return false;
            }
            let mut slice = timeout - elapsed;
            if self.inner.external_flag {
                slice = slice.min(CANCEL_POLL_SLICE);
            }
            let (next_guard, _) = self
                .inner
                .cv
                .wait_timeout(guard, slice)
                .unwrap_or_else(PoisonError::into_inner);
            guard = next_guard;
        }
    }
}

pub(crate) fn check_cancel_pair(
    primary: Option<&CancellationToken>,
    secondary: Option<&CancellationToken>,
    context: &str,
) -> ImgResult<()> {
    if let Some(c) = primary {
        c.check(context)?;
    }
    if let Some(c) = secondary {
        c.check(context)?;
    }
    Ok(())
}

pub(crate) fn wait_cancel_pair(
    timeout: Duration,
    primary: Option<&CancellationToken>,
    secondary: Option<&CancellationToken>,
) -> bool {
    match (primary, secondary) {
        (None, None) => {
            if !timeout.is_zero() {
                std::thread::sleep(timeout);
            }
            false
        }
        (Some(c), None) | (None, Some(c)) => c.wait_timeout(timeout),
        (Some(c1), Some(c2)) => {
            let start = Instant::now();
            loop {
                if c1.is_cancelled() || c2.is_cancelled() {
                    return true;
                }
                let elapsed = start.elapsed();
                if elapsed >= timeout {
                    return false;
                }
                let slice = (timeout - elapsed).min(CANCEL_POLL_SLICE);
                if c1.wait_timeout(slice) || c2.is_cancelled() {
                    return true;
                }
            }
        }
    }
}

/// Scheduling class for acquiring buffers from a [`SlabPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlabPriority {
    /// Background/bulk transfer. Capped at
    /// `total_slabs - reserved_priority_slabs` and yields while any
    /// [`SlabPriority::Priority`] waiter is queued.
    #[default]
    Bulk,
    /// Interactive foreground read (e.g. single-file or preview/tile fetch).
    /// May draw from the reserved headroom and wakes ahead of bulk waiters.
    Priority,
}

/// Point-in-time occupancy and reuse counters for a [`SlabPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlabPoolStats {
    pub slab_bytes: usize,
    pub total_slabs: usize,
    pub reserved_priority_slabs: usize,
    pub available: usize,
    pub bulk_in_use: usize,
    pub priority_in_use: usize,
    pub peak_in_use: usize,
    pub acquires_bulk: u64,
    pub acquires_priority: u64,
    pub releases: u64,
    pub total_allocated_bytes: u64,
}

struct SlabPoolState {
    free: Vec<Arc<SlabBuf>>,
    bulk_in_use: usize,
    priority_in_use: usize,
    priority_waiters: usize,
    peak_in_use: usize,
    acquires_bulk: u64,
    acquires_priority: u64,
    releases: u64,
}

struct SlabPoolInner {
    slab_bytes: usize,
    total_slabs: usize,
    reserved_priority_slabs: usize,
    bulk_limit: usize,
    total_allocated_bytes: u64,
    state: Mutex<SlabPoolState>,
    priority_cv: Condvar,
    bulk_cv: Condvar,
}

impl SlabPoolInner {
    fn can_acquire(&self, state: &SlabPoolState, priority: SlabPriority) -> bool {
        if state.free.is_empty() {
            return false;
        }
        match priority {
            SlabPriority::Priority => true,
            SlabPriority::Bulk => {
                state.bulk_in_use < self.bulk_limit && state.priority_waiters == 0
            }
        }
    }

    fn take_locked(
        &self,
        state: &mut SlabPoolState,
        priority: SlabPriority,
    ) -> Option<Arc<SlabBuf>> {
        if !self.can_acquire(state, priority) {
            return None;
        }
        let buf = state.free.pop()?;
        match priority {
            SlabPriority::Bulk => {
                state.bulk_in_use += 1;
                state.acquires_bulk = state.acquires_bulk.saturating_add(1);
            }
            SlabPriority::Priority => {
                state.priority_in_use += 1;
                state.acquires_priority = state.acquires_priority.saturating_add(1);
            }
        }
        let in_use = state.bulk_in_use + state.priority_in_use;
        if in_use > state.peak_in_use {
            state.peak_in_use = in_use;
        }
        Some(buf)
    }

    fn notify_after_priority_exit(&self, state: &SlabPoolState) {
        if state.free.is_empty() {
            return;
        }
        if state.priority_waiters > 0 {
            self.priority_cv.notify_one();
        } else if state.bulk_in_use < self.bulk_limit {
            // Multiple slabs may have returned while the last priority waiter
            // was queued; wake all eligible bulk waiters so none stays parked.
            self.bulk_cv.notify_all();
        }
    }

    fn release(&self, mut buf: Arc<SlabBuf>, priority: SlabPriority) {
        let mut state = lock_unpoisoned(&self.state);
        if Arc::get_mut(&mut buf).is_some() {
            state.free.push(buf);
            match priority {
                SlabPriority::Bulk => state.bulk_in_use = state.bulk_in_use.saturating_sub(1),
                SlabPriority::Priority => {
                    state.priority_in_use = state.priority_in_use.saturating_sub(1);
                }
            }
            state.releases = state.releases.saturating_add(1);
            if state.priority_waiters > 0 {
                self.priority_cv.notify_one();
            } else if state.bulk_in_use < self.bulk_limit {
                self.bulk_cv.notify_one();
            }
        } else {
            // Drop the non-final clone while holding `state` so the final
            // concurrent dropper strictly observes unique ownership and
            // recycles the slab instead of leaking capacity.
            drop(buf);
        }
    }
}

/// Bounded, preallocated fixed-size byte-slab pool with reserved foreground
/// priority headroom.
///
/// Every slab buffer and its `Arc` control block are allocated once at
/// construction. Acquiring a [`SlabHandle`], freezing it into a [`SharedSlab`],
/// cloning it across fan-out workers, and returning it on drop perform zero
/// heap allocations.
///
/// Invariant: `bulk_in_use <= total_slabs - reserved_priority_slabs`, so
/// whenever `priority_in_use < reserved_priority_slabs`, at least
/// `reserved_priority_slabs - priority_in_use` slabs remain immediately free
/// for [`SlabPriority::Priority`] callers even under full bulk saturation.
#[derive(Clone)]
pub struct SlabPool {
    inner: Arc<SlabPoolInner>,
}

impl fmt::Debug for SlabPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlabPool")
            .field("slab_bytes", &self.inner.slab_bytes)
            .field("total_slabs", &self.inner.total_slabs)
            .field(
                "reserved_priority_slabs",
                &self.inner.reserved_priority_slabs,
            )
            .finish()
    }
}

fn validate_slab_pool_params(
    slab_bytes: usize,
    total_slabs: usize,
    reserved_priority_slabs: usize,
) -> ImgResult<u64> {
    if slab_bytes == 0 || slab_bytes > MAX_SLAB_BYTES {
        return Err(ImgError::malformed_bounds(
            "SlabPool slab_bytes must be in 1..=MAX_SLAB_BYTES",
            None,
            MAX_SLAB_BYTES as u64,
            slab_bytes as u64,
        ));
    }
    if total_slabs == 0 || total_slabs > MAX_SLAB_COUNT {
        return Err(ImgError::malformed_bounds(
            "SlabPool total_slabs must be in 1..=MAX_SLAB_COUNT",
            None,
            MAX_SLAB_COUNT as u64,
            total_slabs as u64,
        ));
    }
    if reserved_priority_slabs >= total_slabs {
        return Err(ImgError::malformed_bounds(
            "SlabPool reserved_priority_slabs must be strictly less than total_slabs",
            None,
            (total_slabs - 1) as u64,
            reserved_priority_slabs as u64,
        ));
    }
    (slab_bytes as u64)
        .checked_mul(total_slabs as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "slab_pool_total_bytes",
                Some(slab_bytes as u64),
                Some(total_slabs as u64),
            )
        })
}

impl SlabPool {
    /// Preallocate `total_slabs` fixed buffers of `slab_bytes` each, reserving
    /// `reserved_priority_slabs` (`< total_slabs`) for
    /// [`SlabPriority::Priority`] callers so bulk transfers always leave
    /// foreground headroom while retaining at least one bulk slot.
    pub fn new(
        slab_bytes: usize,
        total_slabs: usize,
        reserved_priority_slabs: usize,
    ) -> ImgResult<Self> {
        let _ = validate_slab_pool_params(slab_bytes, total_slabs, reserved_priority_slabs)?;
        let pad = if slab_bytes >= SLAB_PAGE_BYTES {
            SLAB_ALIGN_PAD
        } else {
            0
        };
        Self::allocate(slab_bytes, total_slabs, reserved_priority_slabs, pad)
    }

    fn allocate(
        slab_bytes: usize,
        total_slabs: usize,
        reserved_priority_slabs: usize,
        pad: usize,
    ) -> ImgResult<Self> {
        let per_slab = (slab_bytes as u64).checked_add(pad as u64).ok_or_else(|| {
            ImgError::overflow(
                "slab_pool_per_slab_bytes",
                Some(slab_bytes as u64),
                Some(pad as u64),
            )
        })?;
        let total_allocated_bytes = per_slab.checked_mul(total_slabs as u64).ok_or_else(|| {
            ImgError::overflow(
                "slab_pool_total_bytes",
                Some(per_slab),
                Some(total_slabs as u64),
            )
        })?;
        let mut free = Vec::new();
        free.try_reserve_exact(total_slabs)
            .map_err(|_| ImgError::IoError {
                io_kind: IoErrorKind::OutOfMemory,
                message: format!("failed to reserve {total_slabs} SlabPool slots"),
                offset: None,
            })?;
        for _ in 0..total_slabs {
            free.push(Arc::new(SlabBuf::allocate(slab_bytes, pad)?));
        }
        Ok(Self {
            inner: Arc::new(SlabPoolInner {
                slab_bytes,
                total_slabs,
                reserved_priority_slabs,
                bulk_limit: total_slabs - reserved_priority_slabs,
                total_allocated_bytes,
                state: Mutex::new(SlabPoolState {
                    free,
                    bulk_in_use: 0,
                    priority_in_use: 0,
                    priority_waiters: 0,
                    peak_in_use: 0,
                    acquires_bulk: 0,
                    acquires_priority: 0,
                    releases: 0,
                }),
                priority_cv: Condvar::new(),
                bulk_cv: Condvar::new(),
            }),
        })
    }

    /// Preallocate a [`SlabPool`] after validating `slab_bytes` and total pool
    /// footprint against `budget`.
    ///
    /// For slabs `>= 4 KiB`, adds up to `127` bytes of cache-line alignment
    /// padding per slab only when the padded footprint also fits within
    /// `budget` (so exact-fit budgets never fail or exceed `budget`).
    pub fn with_budget(
        slab_bytes: usize,
        total_slabs: usize,
        reserved_priority_slabs: usize,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        let total_bytes =
            validate_slab_pool_params(slab_bytes, total_slabs, reserved_priority_slabs)?;
        budget.check_chunk_bytes(slab_bytes as u64)?;
        budget.check_alloc_bytes(total_bytes)?;
        let pad = if slab_bytes >= SLAB_PAGE_BYTES
            && let Some(per_slab) = (slab_bytes as u64).checked_add(SLAB_ALIGN_PAD as u64)
            && let Some(padded_total) = per_slab.checked_mul(total_slabs as u64)
            && budget.check_chunk_bytes(per_slab).is_ok()
            && budget.check_alloc_bytes(padded_total).is_ok()
        {
            SLAB_ALIGN_PAD
        } else {
            0
        };
        Self::allocate(slab_bytes, total_slabs, reserved_priority_slabs, pad)
    }

    /// Fixed byte capacity of each slab.
    #[inline]
    pub fn slab_bytes(&self) -> usize {
        self.inner.slab_bytes
    }

    /// Total number of preallocated slabs.
    #[inline]
    pub fn total_slabs(&self) -> usize {
        self.inner.total_slabs
    }

    /// Number of slabs reserved as headroom for [`SlabPriority::Priority`].
    #[inline]
    pub fn reserved_priority_slabs(&self) -> usize {
        self.inner.reserved_priority_slabs
    }

    /// Maximum number of slabs concurrently acquirable by `priority`.
    #[inline]
    pub fn class_limit(&self, priority: SlabPriority) -> usize {
        match priority {
            SlabPriority::Bulk => self.inner.bulk_limit,
            SlabPriority::Priority => self.inner.total_slabs,
        }
    }

    /// Capture a consistent snapshot of pool occupancy and reuse counters.
    pub fn stats(&self) -> SlabPoolStats {
        let state = lock_unpoisoned(&self.inner.state);
        SlabPoolStats {
            slab_bytes: self.inner.slab_bytes,
            total_slabs: self.inner.total_slabs,
            reserved_priority_slabs: self.inner.reserved_priority_slabs,
            available: state.free.len(),
            bulk_in_use: state.bulk_in_use,
            priority_in_use: state.priority_in_use,
            peak_in_use: state.peak_in_use,
            acquires_bulk: state.acquires_bulk,
            acquires_priority: state.acquires_priority,
            releases: state.releases,
            total_allocated_bytes: self.inner.total_allocated_bytes,
        }
    }

    /// Attempt to acquire a slab without blocking.
    pub fn try_acquire(&self, priority: SlabPriority) -> Option<SlabHandle> {
        let mut state = lock_unpoisoned(&self.inner.state);
        let buf = self.inner.take_locked(&mut state, priority)?;
        Some(self.make_handle(buf, priority))
    }

    /// Block until a slab is available for `priority`.
    pub fn acquire(&self, priority: SlabPriority) -> SlabHandle {
        let mut state = lock_unpoisoned(&self.inner.state);
        if let Some(buf) = self.inner.take_locked(&mut state, priority) {
            return self.make_handle(buf, priority);
        }
        if priority == SlabPriority::Priority {
            state.priority_waiters += 1;
        }
        let cv = match priority {
            SlabPriority::Priority => &self.inner.priority_cv,
            SlabPriority::Bulk => &self.inner.bulk_cv,
        };
        let buf = loop {
            if let Some(buf) = self.inner.take_locked(&mut state, priority) {
                break buf;
            }
            state = cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        };
        if priority == SlabPriority::Priority {
            state.priority_waiters = state.priority_waiters.saturating_sub(1);
            self.inner.notify_after_priority_exit(&state);
        }
        self.make_handle(buf, priority)
    }

    /// Block until a slab is available for `priority` or `timeout` elapses.
    pub fn acquire_timeout(&self, priority: SlabPriority, timeout: Duration) -> Option<SlabHandle> {
        self.acquire_inner(priority, Some(timeout), None, None)
            .ok()
            .flatten()
    }

    /// Block until a slab is available for `priority` or `cancel` fires.
    pub fn acquire_cancellable(
        &self,
        priority: SlabPriority,
        cancel: &CancellationToken,
    ) -> ImgResult<SlabHandle> {
        self.acquire_cancellable_pair(priority, Some(cancel), None)
    }

    pub(crate) fn acquire_cancellable_pair(
        &self,
        priority: SlabPriority,
        c1: Option<&CancellationToken>,
        c2: Option<&CancellationToken>,
    ) -> ImgResult<SlabHandle> {
        if c1.is_none() && c2.is_none() {
            return Ok(self.acquire(priority));
        }
        loop {
            if let Some(handle) = self.acquire_inner(priority, None, c1, c2)? {
                return Ok(handle);
            }
        }
    }

    fn acquire_inner(
        &self,
        priority: SlabPriority,
        timeout: Option<Duration>,
        c1: Option<&CancellationToken>,
        c2: Option<&CancellationToken>,
    ) -> ImgResult<Option<SlabHandle>> {
        check_cancel_pair(c1, c2, "SlabPool::acquire")?;
        let mut state = lock_unpoisoned(&self.inner.state);
        if let Some(buf) = self.inner.take_locked(&mut state, priority) {
            return Ok(Some(self.make_handle(buf, priority)));
        }
        if timeout.is_some_and(|t| t.is_zero()) {
            return Ok(None);
        }
        let has_cancel = c1.is_some() || c2.is_some();
        let start = Instant::now();
        if priority == SlabPriority::Priority {
            state.priority_waiters += 1;
        }
        let cv = match priority {
            SlabPriority::Priority => &self.inner.priority_cv,
            SlabPriority::Bulk => &self.inner.bulk_cv,
        };
        let outcome = loop {
            if let Err(err) = check_cancel_pair(c1, c2, "SlabPool::acquire") {
                break Err(err);
            }
            if let Some(buf) = self.inner.take_locked(&mut state, priority) {
                break Ok(Some(buf));
            }
            let slice = match timeout {
                Some(limit) => {
                    let elapsed = start.elapsed();
                    if elapsed >= limit {
                        break Ok(None);
                    }
                    let rem = limit - elapsed;
                    if has_cancel {
                        rem.min(CANCEL_POLL_SLICE)
                    } else {
                        rem
                    }
                }
                None => CANCEL_POLL_SLICE,
            };
            let (next_state, _) = cv
                .wait_timeout(state, slice)
                .unwrap_or_else(PoisonError::into_inner);
            state = next_state;
        };
        if priority == SlabPriority::Priority {
            state.priority_waiters = state.priority_waiters.saturating_sub(1);
            self.inner.notify_after_priority_exit(&state);
        }
        outcome.map(|opt| opt.map(|buf| self.make_handle(buf, priority)))
    }

    fn make_handle(&self, buf: Arc<SlabBuf>, priority: SlabPriority) -> SlabHandle {
        SlabHandle {
            pool: Arc::clone(&self.inner),
            buf: Some(buf),
            len: 0,
            priority,
        }
    }
}

/// Exclusive, mutable RAII lease on a preallocated [`SlabPool`] buffer.
///
/// Dropping the handle returns the buffer to its originating pool immediately.
/// Call [`Self::freeze`] or [`Self::freeze_len`] to share the filled prefix
/// immutably across worker threads without copying or allocating.
pub struct SlabHandle {
    pool: Arc<SlabPoolInner>,
    buf: Option<Arc<SlabBuf>>,
    len: usize,
    priority: SlabPriority,
}

impl fmt::Debug for SlabHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlabHandle")
            .field("len", &self.len)
            .field("capacity", &self.pool.slab_bytes)
            .field("priority", &self.priority)
            .finish()
    }
}

impl SlabHandle {
    /// Fixed backing capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.pool.slab_bytes
    }

    /// Number of valid bytes currently marked via [`Self::set_len`].
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Priority class under which this slab was acquired.
    #[inline]
    pub const fn priority(&self) -> SlabPriority {
        self.priority
    }

    /// Set the valid filled prefix length (`0..=capacity()`).
    pub fn set_len(&mut self, len: usize) -> ImgResult<()> {
        if len > self.pool.slab_bytes {
            return Err(ImgError::malformed_bounds(
                "SlabHandle length exceeds slab capacity",
                None,
                self.pool.slab_bytes as u64,
                len as u64,
            ));
        }
        self.len = len;
        Ok(())
    }

    /// Mutably borrow the full preallocated backing buffer (`0..capacity()`)
    /// for reading directly into the slab.
    ///
    /// Because `SlabPool` only recycles uniquely owned `Arc`s and `SlabHandle`
    /// is never cloned, `Arc::make_mut` performs no allocation.
    #[inline]
    pub fn buf_mut(&mut self) -> &mut [u8] {
        match self.buf.as_mut() {
            Some(arc) => Arc::make_mut(arc).as_mut_slice(),
            None => &mut [],
        }
    }

    /// Borrow the valid filled prefix (`0..len()`).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self.buf.as_ref() {
            Some(arc) => &arc.as_slice()[..self.len],
            None => &[],
        }
    }

    /// Mutably borrow the valid filled prefix (`0..len()`).
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.len;
        match self.buf.as_mut() {
            Some(arc) => &mut Arc::make_mut(arc).as_mut_slice()[..len],
            None => &mut [],
        }
    }

    /// Convert this exclusive handle into a cloneable, read-only [`SharedSlab`]
    /// exposing `0..len()` with zero heap allocations.
    pub fn freeze(mut self) -> SharedSlab {
        SharedSlab {
            pool: Arc::clone(&self.pool),
            buf: self.buf.take(),
            len: self.len,
            priority: self.priority,
        }
    }

    /// Set the valid prefix length to `len` and freeze into a [`SharedSlab`].
    pub fn freeze_len(mut self, len: usize) -> ImgResult<SharedSlab> {
        self.set_len(len)?;
        Ok(self.freeze())
    }
}

impl Drop for SlabHandle {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.release(buf, self.priority);
        }
    }
}

/// Cloneable, read-only RAII view of a frozen [`SlabPool`] buffer.
///
/// The underlying slab is recycled back into its [`SlabPool`] automatically
/// when the final clone is dropped, with zero per-chunk heap allocations.
pub struct SharedSlab {
    pool: Arc<SlabPoolInner>,
    buf: Option<Arc<SlabBuf>>,
    len: usize,
    priority: SlabPriority,
}

impl Clone for SharedSlab {
    fn clone(&self) -> Self {
        Self {
            pool: Arc::clone(&self.pool),
            buf: self.buf.clone(),
            len: self.len,
            priority: self.priority,
        }
    }
}

impl fmt::Debug for SharedSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSlab")
            .field("len", &self.len)
            .field("capacity", &self.pool.slab_bytes)
            .field("priority", &self.priority)
            .finish()
    }
}

impl SharedSlab {
    /// Borrow the valid filled prefix (`0..len()`).
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self.buf.as_ref() {
            Some(arc) => &arc.as_slice()[..self.len],
            None => &[],
        }
    }

    /// Number of valid bytes exposed by this view.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `len() == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fixed backing slab capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.pool.slab_bytes
    }

    /// Priority class under which the underlying slab was acquired.
    #[inline]
    pub const fn priority(&self) -> SlabPriority {
        self.priority
    }
}

impl Deref for SharedSlab {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[u8]> for SharedSlab {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for SharedSlab {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.release(buf, self.priority);
        }
    }
}

/// Transport rate, worker-count, and in-flight concurrency policy.
///
/// `None` for rate fields means unlimited; `None` for `max_workers` resolves to
/// [`default_transport_workers`] (capped at [`DEFAULT_TRANSPORT_WORKERS`]);
/// `None` for `max_in_flight` resolves to [`DEFAULT_MAX_IN_FLIGHT`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IoBudget {
    /// Sustained byte throughput limit in bytes/sec (`Some(0)` is rejected).
    pub max_bytes_per_sec: Option<u64>,
    /// Maximum byte burst capacity (defaults to `max_bytes_per_sec` when `None`).
    pub burst_bytes: Option<u64>,
    /// Sustained operation-rate limit in ops/sec (`Some(0)` is rejected).
    pub max_iops: Option<u64>,
    /// Maximum operation burst capacity (defaults to `max_iops` when `None`).
    pub burst_iops: Option<u64>,
    /// Maximum parallel worker threads (`1..=MAX_TRANSPORT_WORKERS`).
    pub max_workers: Option<usize>,
    /// Maximum concurrently in-flight ranges/stripes (`1..=MAX_TRANSPORT_IN_FLIGHT`).
    pub max_in_flight: Option<usize>,
}

impl IoBudget {
    /// Construct an unthrottled budget using the capped default worker and
    /// in-flight limits.
    pub const fn unlimited() -> Self {
        Self {
            max_bytes_per_sec: None,
            burst_bytes: None,
            max_iops: None,
            burst_iops: None,
            max_workers: None,
            max_in_flight: None,
        }
    }

    /// Validate all configured limits (rejecting zero rates/bursts and
    /// out-of-range worker or in-flight caps).
    pub fn validate(&self) -> ImgResult<()> {
        for (val, msg) in [
            (
                self.max_bytes_per_sec,
                "IoBudget::max_bytes_per_sec must be >= 1 when set",
            ),
            (
                self.burst_bytes,
                "IoBudget::burst_bytes must be >= 1 when set",
            ),
            (self.max_iops, "IoBudget::max_iops must be >= 1 when set"),
            (
                self.burst_iops,
                "IoBudget::burst_iops must be >= 1 when set",
            ),
        ] {
            if val == Some(0) {
                return Err(ImgError::malformed_bounds(msg, None, u64::MAX, 0));
            }
        }
        if let Some(w) = self.max_workers
            && (w == 0 || w > MAX_TRANSPORT_WORKERS)
        {
            return Err(ImgError::malformed_bounds(
                "IoBudget::max_workers must be in 1..=MAX_TRANSPORT_WORKERS",
                None,
                MAX_TRANSPORT_WORKERS as u64,
                w as u64,
            ));
        }
        if let Some(inf) = self.max_in_flight
            && (inf == 0 || inf > MAX_TRANSPORT_IN_FLIGHT)
        {
            return Err(ImgError::malformed_bounds(
                "IoBudget::max_in_flight must be in 1..=MAX_TRANSPORT_IN_FLIGHT",
                None,
                MAX_TRANSPORT_IN_FLIGHT as u64,
                inf as u64,
            ));
        }
        Ok(())
    }

    /// Effective worker count (`default_transport_workers()` when unset).
    pub fn effective_workers(&self) -> usize {
        self.max_workers
            .map_or_else(default_transport_workers, |w| {
                w.clamp(1, MAX_TRANSPORT_WORKERS)
            })
    }

    /// Effective in-flight cap (`DEFAULT_MAX_IN_FLIGHT` when unset).
    pub fn effective_in_flight(&self) -> usize {
        self.max_in_flight.map_or(DEFAULT_MAX_IN_FLIGHT, |n| {
            n.clamp(1, MAX_TRANSPORT_IN_FLIGHT)
        })
    }

    /// Returns `true` when either `max_bytes_per_sec` or `max_iops` is active.
    #[inline]
    pub const fn is_rate_limited(&self) -> bool {
        self.max_bytes_per_sec.is_some() || self.max_iops.is_some()
    }
}

/// Point-in-time accounting snapshot for a [`RateLimiter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RateLimiterStats {
    pub bytes_granted: u64,
    pub ops_granted: u64,
    pub waits: u64,
    pub wait_ns: u64,
}

#[derive(Debug)]
struct TokenBucket {
    rate_per_sec: u64,
    burst: u64,
    burst_scaled: u128,
    tokens_scaled: u128,
    last: Instant,
}

impl TokenBucket {
    fn new(rate_per_sec: u64, burst: u64, now: Instant) -> Self {
        let burst_scaled = u128::from(burst) * NANOS_PER_SEC;
        Self {
            rate_per_sec,
            burst,
            burst_scaled,
            tokens_scaled: burst_scaled,
            last: now,
        }
    }

    fn refill(&mut self, now: Instant) {
        if now <= self.last {
            return;
        }
        let elapsed_ns = now.duration_since(self.last).as_nanos();
        self.last = now;
        let added = elapsed_ns.saturating_mul(u128::from(self.rate_per_sec));
        self.tokens_scaled = self
            .tokens_scaled
            .saturating_add(added)
            .min(self.burst_scaled);
    }

    fn avail_whole(&self) -> u64 {
        u64::try_from(self.tokens_scaled / NANOS_PER_SEC).unwrap_or(u64::MAX)
    }

    fn consume_up_to(&mut self, want: u64) -> u64 {
        let take = want.min(self.avail_whole());
        self.tokens_scaled -= u128::from(take) * NANOS_PER_SEC;
        take
    }

    fn wait_for(&self, rem: u64) -> Duration {
        if rem == 0 {
            return Duration::ZERO;
        }
        let target = rem.min(self.burst);
        let target_scaled = u128::from(target) * NANOS_PER_SEC;
        let deficit = target_scaled.saturating_sub(self.tokens_scaled);
        if deficit == 0 {
            return Duration::ZERO;
        }
        let wait_ns = deficit.div_ceil(u128::from(self.rate_per_sec));
        let clamped = u64::try_from(wait_ns.min(MAX_WAIT_SLICE_NS)).unwrap_or(u64::MAX);
        Duration::from_nanos(clamped.max(1))
    }
}

#[derive(Debug)]
struct BucketPair {
    bytes: Option<TokenBucket>,
    ops: Option<TokenBucket>,
}

impl BucketPair {
    fn try_acquire_at(&mut self, bytes: u64, ops: u64, now: Instant) -> bool {
        if let Some(b) = self.bytes.as_mut() {
            b.refill(now);
        }
        if let Some(o) = self.ops.as_mut() {
            o.refill(now);
        }
        let bytes_ok = self.bytes.as_ref().is_none_or(|b| b.avail_whole() >= bytes);
        let ops_ok = self.ops.as_ref().is_none_or(|o| o.avail_whole() >= ops);
        if !bytes_ok || !ops_ok {
            return false;
        }
        if let Some(b) = self.bytes.as_mut() {
            let _ = b.consume_up_to(bytes);
        }
        if let Some(o) = self.ops.as_mut() {
            let _ = o.consume_up_to(ops);
        }
        true
    }

    /// Incrementally drain available whole tokens toward `(rem_bytes, rem_ops)`
    /// and return `(taken_bytes, taken_ops, next_wait)`.
    ///
    /// Draining incrementally lets requests larger than `burst` make steady
    /// progress without deadlocking and avoids charging cancelled callers'
    /// future debt to sibling threads.
    fn acquire_step_at(
        &mut self,
        rem_bytes: u64,
        rem_ops: u64,
        now: Instant,
    ) -> (u64, u64, Duration) {
        let (taken_b, wait_b, over_b) = match self.bytes.as_mut() {
            Some(b) if rem_bytes > 0 => {
                b.refill(now);
                let taken = b.consume_up_to(rem_bytes);
                let left = rem_bytes - taken;
                (taken, b.wait_for(left), left > b.burst)
            }
            _ => (rem_bytes, Duration::ZERO, false),
        };
        let (taken_o, wait_o, over_o) = match self.ops.as_mut() {
            Some(o) if rem_ops > 0 => {
                o.refill(now);
                let taken = o.consume_up_to(rem_ops);
                let left = rem_ops - taken;
                (taken, o.wait_for(left), left > o.burst)
            }
            _ => (rem_ops, Duration::ZERO, false),
        };
        // Wake at the shorter non-zero wait when that bucket still exceeds its
        // burst so it can drain instead of saturating and forfeiting refill.
        let next_wait = if !wait_b.is_zero()
            && !wait_o.is_zero()
            && ((wait_b < wait_o && over_b) || (wait_o < wait_b && over_o))
        {
            wait_b.min(wait_o)
        } else {
            wait_b.max(wait_o)
        };
        (taken_b, taken_o, next_wait)
    }
}

#[derive(Debug)]
struct RateLimiterInner {
    budget: IoBudget,
    buckets: Mutex<BucketPair>,
    bytes_granted: AtomicU64,
    ops_granted: AtomicU64,
    waits: AtomicU64,
    wait_ns: AtomicU64,
}

/// Thread-safe, cancellable dual token-bucket rate limiter enforcing
/// [`IoBudget::max_bytes_per_sec`] and [`IoBudget::max_iops`] using exact
/// overflow-safe `u128` nano-token arithmetic.
///
/// Buckets start full at their configured burst capacity. Requests exceeding
/// `burst` drain incrementally across refill intervals rather than deadlocking,
/// and all sleeps happen outside the internal mutex.
#[derive(Debug, Clone)]
pub struct RateLimiter {
    inner: Arc<RateLimiterInner>,
}

impl RateLimiter {
    /// Construct a [`RateLimiter`] from a validated [`IoBudget`].
    pub fn new(budget: IoBudget) -> ImgResult<Self> {
        budget.validate()?;
        let now = Instant::now();
        let bytes = budget.max_bytes_per_sec.map(|rate| {
            let burst = budget.burst_bytes.unwrap_or(rate);
            TokenBucket::new(rate, burst, now)
        });
        let ops = budget.max_iops.map(|rate| {
            let burst = budget.burst_iops.unwrap_or(rate);
            TokenBucket::new(rate, burst, now)
        });
        Ok(Self {
            inner: Arc::new(RateLimiterInner {
                budget,
                buckets: Mutex::new(BucketPair { bytes, ops }),
                bytes_granted: AtomicU64::new(0),
                ops_granted: AtomicU64::new(0),
                waits: AtomicU64::new(0),
                wait_ns: AtomicU64::new(0),
            }),
        })
    }

    /// Return the configured [`IoBudget`].
    #[inline]
    pub fn budget(&self) -> IoBudget {
        self.inner.budget
    }

    /// Returns `true` when either byte-rate or IOPS throttling is enabled.
    #[inline]
    pub fn is_rate_limited(&self) -> bool {
        self.inner.budget.is_rate_limited()
    }

    /// Capture a snapshot of granted tokens and wait counters.
    pub fn stats(&self) -> RateLimiterStats {
        RateLimiterStats {
            bytes_granted: self.inner.bytes_granted.load(Ordering::Relaxed),
            ops_granted: self.inner.ops_granted.load(Ordering::Relaxed),
            waits: self.inner.waits.load(Ordering::Relaxed),
            wait_ns: self.inner.wait_ns.load(Ordering::Relaxed),
        }
    }

    /// Atomically acquire `(bytes, ops)` without blocking.
    ///
    /// Returns `false` without consuming from either bucket if either limit
    /// lacks sufficient available tokens (including requests larger than burst).
    pub fn try_acquire(&self, bytes: u64, ops: u64) -> bool {
        if bytes == 0 && ops == 0 {
            return true;
        }
        if !self.is_rate_limited() {
            self.record_granted(bytes, ops);
            return true;
        }
        let ok = {
            let mut buckets = lock_unpoisoned(&self.inner.buckets);
            buckets.try_acquire_at(bytes, ops, Instant::now())
        };
        if ok {
            self.record_granted(bytes, ops);
        }
        ok
    }

    /// Acquire `(bytes, ops)`, sleeping as needed until satisfied or `cancel`
    /// triggers (`Err(ImgError::Cancelled)`).
    pub fn acquire(
        &self,
        bytes: u64,
        ops: u64,
        cancel: Option<&CancellationToken>,
    ) -> ImgResult<()> {
        self.acquire_pair(bytes, ops, cancel, None)
    }

    pub(crate) fn acquire_pair(
        &self,
        bytes: u64,
        ops: u64,
        c1: Option<&CancellationToken>,
        c2: Option<&CancellationToken>,
    ) -> ImgResult<()> {
        check_cancel_pair(c1, c2, "RateLimiter::acquire")?;
        if bytes == 0 && ops == 0 {
            return Ok(());
        }
        if !self.is_rate_limited() {
            self.record_granted(bytes, ops);
            return Ok(());
        }
        let mut rem_bytes = bytes;
        let mut rem_ops = ops;
        while rem_bytes > 0 || rem_ops > 0 {
            check_cancel_pair(c1, c2, "RateLimiter::acquire")?;
            let (taken_b, taken_o, wait) = {
                let mut buckets = lock_unpoisoned(&self.inner.buckets);
                buckets.acquire_step_at(rem_bytes, rem_ops, Instant::now())
            };
            self.record_granted(taken_b, taken_o);
            rem_bytes -= taken_b;
            rem_ops -= taken_o;
            if rem_bytes == 0 && rem_ops == 0 {
                break;
            }
            if !wait.is_zero() {
                let t0 = Instant::now();
                let cancelled = wait_cancel_pair(wait, c1, c2);
                let slept = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.inner.waits.fetch_add(1, Ordering::Relaxed);
                self.inner.wait_ns.fetch_add(slept, Ordering::Relaxed);
                if cancelled {
                    return Err(ImgError::Cancelled {
                        reason: "RateLimiter::acquire: cancelled".to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn record_granted(&self, bytes: u64, ops: u64) {
        if bytes > 0 {
            self.inner.bytes_granted.fetch_add(bytes, Ordering::Relaxed);
        }
        if ops > 0 {
            self.inner.ops_granted.fetch_add(ops, Ordering::Relaxed);
        }
    }
}

/// Optional borrowed transport resources shared across [`MultiSink`],
/// [`crate::stream_header_then_tee`], [`copy_file_fast`], and
/// [`crate::StripedReader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct TransportContext<'a> {
    /// Optional preallocated [`SlabPool`] for zero-allocation chunk reuse.
    pub pool: Option<&'a SlabPool>,
    /// Priority class used when acquiring slabs from `pool`.
    pub priority: SlabPriority,
    /// Optional dual token-bucket [`RateLimiter`].
    pub limiter: Option<&'a RateLimiter>,
    /// Optional [`IoMeter`] receiving completed read and coalescing counters.
    pub meter: Option<&'a IoMeter>,
    /// Optional cooperative [`CancellationToken`].
    pub cancel: Option<&'a CancellationToken>,
}

impl<'a> TransportContext<'a> {
    /// Construct an empty default context (no external pool, limiter, meter, or
    /// cancellation token; [`SlabPriority::Bulk`]).
    pub const fn new() -> Self {
        Self {
            pool: None,
            priority: SlabPriority::Bulk,
            limiter: None,
            meter: None,
            cancel: None,
        }
    }

    /// Check `self.cancel`, returning `Err(ImgError::Cancelled)` if set.
    #[inline]
    pub fn check_cancel(&self, context: &str) -> ImgResult<()> {
        if let Some(c) = self.cancel {
            c.check(context)?;
        }
        Ok(())
    }

    /// Charge `1` I/O operation (if `limiter` is set) and check cancellation
    /// before issuing a read.
    pub(crate) fn before_read(
        &self,
        abort: Option<&CancellationToken>,
        context: &str,
    ) -> ImgResult<()> {
        check_cancel_pair(self.cancel, abort, context)?;
        if let Some(limiter) = self.limiter {
            limiter.acquire_pair(0, 1, self.cancel, abort)?;
        }
        Ok(())
    }

    /// Record a completed non-empty read into `meter` and charge exact `bytes`
    /// against `limiter` so short reads and EOF never overcharge.
    pub(crate) fn after_read(
        &self,
        offset: u64,
        bytes: u64,
        abort: Option<&CancellationToken>,
    ) -> ImgResult<()> {
        if bytes > 0 {
            if let Some(meter) = self.meter {
                meter.record_read(offset, bytes);
            }
            if let Some(limiter) = self.limiter {
                limiter.acquire_pair(bytes, 0, self.cancel, abort)?;
            }
        }
        Ok(())
    }
}

/// Execution path taken by [`copy_file_fast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CopyMethod {
    /// Completed via [`std::fs::copy`] (leveraging OS `copy_file_range`,
    /// `fcopyfile`/`clonefile`, or `CopyFileEx` when available).
    KernelCopy,
    /// Completed via buffered, slab-reusing [`MultiSink`] streaming (used when
    /// rate limiting is active or when [`std::fs::copy`] returns a
    /// cross-device/unsupported fallback error).
    BufferedFallback,
}

/// Summary returned by [`copy_file_fast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyReport {
    pub bytes_copied: u64,
    pub method: CopyMethod,
}

fn is_fallback_copy_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::CrossesDevices
            | std::io::ErrorKind::Unsupported
            | std::io::ErrorKind::InvalidInput
    )
}

fn is_same_file(src: &Path, src_meta: &fs::Metadata, dst: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = src;
        fs::metadata(dst).is_ok_and(|dst_meta| {
            (src_meta.dev(), src_meta.ino()) == (dst_meta.dev(), dst_meta.ino())
        })
    }
    #[cfg(not(unix))]
    {
        let _ = src_meta;
        match (fs::canonicalize(src), fs::canonicalize(dst)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }
}

fn copy_file_buffered(
    src: &Path,
    dst: &Path,
    src_perms: fs::Permissions,
    budget: &ResourceBudget,
    transport: &TransportContext<'_>,
) -> ImgResult<CopyReport> {
    let base_chunk = transport
        .pool
        .map_or(DEFAULT_TEE_CHUNK_BYTES, SlabPool::slab_bytes);
    let budget_cap = budget
        .max_chunk_bytes
        .min(budget.max_live_bytes)
        .min(budget.max_total_bytes);
    let chunk_bytes = if budget_cap == 0 {
        base_chunk
    } else {
        base_chunk.min(usize::try_from(budget_cap).unwrap_or(usize::MAX))
    };
    let opts = TeeOptions {
        chunk_bytes,
        ..TeeOptions::default()
    };
    opts.validate(budget)?;

    let mut reader = fs::File::open(src).map_err(|e| io_err(e, "copy_file_fast open src", None))?;
    let mut open_opts = fs::OpenOptions::new();
    open_opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        open_opts.mode(src_perms.mode());
    }
    let writer = open_opts
        .open(dst)
        .map_err(|e| io_err(e, "copy_file_fast create dst", None))?;
    let mut sink = WriterSink::new("copy_file_fast", writer);
    let mut sinks: [&mut dyn crate::tee::ByteSink; 1] = [&mut sink];
    let report = MultiSink::new(opts).pump_reader_with_transport(
        None,
        &mut reader,
        &mut sinks,
        budget,
        transport,
        None,
    )?;
    fs::set_permissions(dst, src_perms)
        .map_err(|e| io_err(e, "copy_file_fast set_permissions", None))?;
    Ok(CopyReport {
        bytes_copied: report.total_bytes,
        method: CopyMethod::BufferedFallback,
    })
}

/// Copy a regular file from `src` to `dst` under `#![forbid(unsafe_code)]`.
///
/// Rejects non-regular sources (directories, FIFOs, devices), files exceeding
/// `budget.max_bytes_read`, and `src`/`dst` referring to the same existing file
/// (preventing silent truncation).
///
/// When `transport.limiter` is unset or unthrottled, delegates to
/// [`std::fs::copy`] (which leverages kernel `copy_file_range` / `fcopyfile` /
/// `CopyFileEx` where supported), falling back to a slab-reusing buffered
/// [`MultiSink`] copy on `CrossesDevices`, `Unsupported`, or `InvalidInput`.
/// When `transport.limiter` is actively rate-limited, always uses the buffered
/// path so byte-rate, IOPS, and per-chunk cancellation are enforced. Callers
/// requiring atomic replacement should copy to a sibling temporary path and
/// rename after return.
pub fn copy_file_fast(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    budget: &ResourceBudget,
    transport: &TransportContext<'_>,
) -> ImgResult<CopyReport> {
    let src = src.as_ref();
    let dst = dst.as_ref();
    budget.validate()?;
    transport.check_cancel("copy_file_fast")?;

    let src_meta = fs::metadata(src).map_err(|e| io_err(e, "copy_file_fast stat src", None))?;
    if !src_meta.is_file() {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::InvalidData,
            message: format!(
                "copy_file_fast requires a regular file source: {}",
                src.display()
            ),
            offset: None,
        });
    }
    budget.check_bytes_read(src_meta.len())?;
    if is_same_file(src, &src_meta, dst) {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::InvalidData,
            message: "copy_file_fast source and destination refer to the same file".to_owned(),
            offset: None,
        });
    }

    let rate_limited = transport.limiter.is_some_and(RateLimiter::is_rate_limited);
    if rate_limited {
        return copy_file_buffered(src, dst, src_meta.permissions(), budget, transport);
    }

    loop {
        transport.check_cancel("copy_file_fast")?;
        match fs::copy(src, dst) {
            Ok(copied) => {
                budget.check_bytes_read(copied)?;
                if copied > 0 {
                    if let Some(meter) = transport.meter {
                        meter.record_read(0, copied);
                    }
                    if let Some(limiter) = transport.limiter {
                        limiter.record_granted(copied, 1);
                    }
                }
                return Ok(CopyReport {
                    bytes_copied: copied,
                    method: CopyMethod::KernelCopy,
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) if is_fallback_copy_error(&e) => {
                return copy_file_buffered(src, dst, src_meta.permissions(), budget, transport);
            }
            Err(e) => return Err(io_err(e, "copy_file_fast", None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bucket_exact_math_burst_overflow_and_try_acquire() {
        let t0 = Instant::now();
        let mut pair = BucketPair {
            bytes: Some(TokenBucket::new(1000, 500, t0)),
            ops: Some(TokenBucket::new(10, 2, t0)),
        };

        // Atomic all-or-nothing try_acquire: ops succeeds, bytes exceeds burst.
        assert!(!pair.try_acquire_at(501, 1, t0));
        // Neither bucket was mutated.
        assert!(!pair.try_acquire_at(100, 3, t0));
        assert!(pair.try_acquire_at(500, 2, t0));
        assert!(!pair.try_acquire_at(1, 0, t0));

        // Request larger than burst drains incrementally without deadlocking.
        let (tb, to, wait) = pair.acquire_step_at(1200, 1, t0);
        assert_eq!((tb, to), (0, 0));
        // max(500 / 1000 = 500ms, 1 / 10 = 100ms) = 500ms.
        assert_eq!(wait, Duration::from_millis(500));

        let t1 = t0 + Duration::from_millis(500);
        let (tb, to, wait) = pair.acquire_step_at(1200, 1, t1);
        assert_eq!((tb, to), (500, 1));
        assert_eq!(wait, Duration::from_millis(500));

        let t2 = t1 + Duration::from_millis(500);
        let (tb, to, wait) = pair.acquire_step_at(700, 0, t2);
        assert_eq!((tb, to), (500, 0));
        assert_eq!(wait, Duration::from_millis(200));

        // Sub-token fractional remainder is preserved across steps.
        let t3 = t2 + Duration::from_micros(500);
        let (tb, _, wait) = pair.acquire_step_at(200, 0, t3);
        assert_eq!(tb, 0);
        assert_eq!(wait, Duration::from_micros(199_500));

        let t4 = t3 + Duration::from_micros(199_500);
        let (tb, _, wait) = pair.acquire_step_at(200, 0, t4);
        assert_eq!(tb, 200);
        assert_eq!(wait, Duration::ZERO);

        // Non-monotonic earlier timestamp does not underflow or add tokens.
        let (tb, _, _) = pair.acquire_step_at(1, 0, t0);
        assert_eq!(tb, 0);

        // When the shorter-wait bucket still has `rem > burst`, wake at `min`
        // so it drains incrementally instead of saturating and losing refill.
        let mut asym = BucketPair {
            bytes: Some(TokenBucket::new(1000, 100, t0)),
            ops: Some(TokenBucket::new(1, 1, t0)),
        };
        assert!(asym.try_acquire_at(100, 1, t0));
        assert_eq!(
            asym.acquire_step_at(350, 1, t0),
            (0, 0, Duration::from_millis(100))
        );
        assert_eq!(
            asym.acquire_step_at(350, 1, t0 + Duration::from_millis(100)),
            (100, 0, Duration::from_millis(100))
        );
        assert_eq!(
            asym.acquire_step_at(250, 1, t0 + Duration::from_millis(200)),
            (100, 0, Duration::from_millis(100))
        );
        // Once `left == 50 <= burst (100)`, fall back to `max(50ms, 700ms)`.
        assert_eq!(
            asym.acquire_step_at(150, 1, t0 + Duration::from_millis(300)),
            (100, 0, Duration::from_millis(700))
        );
        assert_eq!(
            asym.acquire_step_at(50, 1, t0 + Duration::from_millis(1000)),
            (50, 1, Duration::ZERO)
        );

        // Symmetric case: ops has the shorter wait and `rem_ops > burst_ops`.
        let mut asym_ops = BucketPair {
            bytes: Some(TokenBucket::new(100, 100, t0)),
            ops: Some(TokenBucket::new(10, 2, t0)),
        };
        assert!(asym_ops.try_acquire_at(100, 2, t0));
        assert_eq!(
            asym_ops.acquire_step_at(100, 5, t0),
            (0, 0, Duration::from_millis(200))
        );
        // Exact `left == burst` does not forfeit refill, so `max` is kept.
        assert_eq!(
            asym_ops.acquire_step_at(100, 2, t0),
            (0, 0, Duration::from_millis(1000))
        );

        // Extreme u64::MAX rate/burst and 1 B/s huge burst never overflow.
        let mut huge = TokenBucket::new(u64::MAX, u64::MAX, t0);
        assert_eq!(huge.consume_up_to(u64::MAX), u64::MAX);
        huge.refill(t0 + Duration::from_secs(3600));
        assert_eq!(huge.avail_whole(), u64::MAX);

        let mut slow = TokenBucket::new(1, u64::MAX, t0);
        assert_eq!(slow.consume_up_to(u64::MAX), u64::MAX);
        assert_eq!(slow.wait_for(u64::MAX), Duration::from_secs(60));
    }

    #[test]
    fn fallback_copy_error_classification() {
        for kind in [
            std::io::ErrorKind::CrossesDevices,
            std::io::ErrorKind::Unsupported,
            std::io::ErrorKind::InvalidInput,
        ] {
            assert!(is_fallback_copy_error(&std::io::Error::from(kind)));
        }
        for kind in [
            std::io::ErrorKind::NotFound,
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::AlreadyExists,
            std::io::ErrorKind::Interrupted,
            std::io::ErrorKind::Other,
        ] {
            assert!(!is_fallback_copy_error(&std::io::Error::from(kind)));
        }
    }

    fn wait_for_priority_waiters(pool: &SlabPool, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while lock_unpoisoned(&pool.inner.state).priority_waiters != expected {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for priority_waiters == {expected}"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn slab_pool_priority_waiter_precedes_bulk() -> ImgResult<()> {
        // 4 total slabs, 2 reserved for priority => bulk_limit = 2.
        let pool = SlabPool::new(256, 4, 2)?;
        let b1 = pool.acquire(SlabPriority::Bulk);
        let b2 = pool.acquire(SlabPriority::Bulk);
        let p1 = pool.acquire(SlabPriority::Priority);
        let p2 = pool.acquire(SlabPriority::Priority);

        let order = Arc::new(Mutex::new(Vec::new()));
        let ready = Arc::new(std::sync::Barrier::new(3));
        let cancel_bulk = CancellationToken::new();
        std::thread::scope(|scope| {
            let pool_b = pool.clone();
            let order_b = Arc::clone(&order);
            let ready_b = Arc::clone(&ready);
            let cancel_b = cancel_bulk.clone();
            let bulk_th = scope.spawn(move || {
                ready_b.wait();
                if let Ok(h) = pool_b.acquire_cancellable(SlabPriority::Bulk, &cancel_b) {
                    lock_unpoisoned(&order_b).push("bulk");
                    drop(h);
                    true
                } else {
                    false
                }
            });

            let pool_p = pool.clone();
            let order_p = Arc::clone(&order);
            let ready_p = Arc::clone(&ready);
            let prio_th = scope.spawn(move || {
                ready_p.wait();
                let h = pool_p.acquire(SlabPriority::Priority);
                lock_unpoisoned(&order_p).push("priority");
                h
            });

            ready.wait();
            // Deterministically wait until `prio_th` is registered in `state`
            // before freeing `b1`; `bulk_th` cannot steal `b1` while
            // `priority_waiters == 1` regardless of OS scheduling.
            wait_for_priority_waiters(&pool, 1);
            drop(b1);

            let p3 = prio_th.join().ok();
            assert!(p3.is_some());
            assert_eq!(*lock_unpoisoned(&order), vec!["priority"]);

            drop(p3);
            drop(p1);
            assert_eq!(bulk_th.join().ok(), Some(true));
        });
        assert_eq!(*lock_unpoisoned(&order), vec!["priority", "bulk"]);

        // Cancelling a registered priority waiter restores `priority_waiters == 0`.
        let b3 = pool.acquire(SlabPriority::Bulk);
        let p4 = pool.acquire(SlabPriority::Priority);
        let cancel_p = CancellationToken::new();
        std::thread::scope(|scope| {
            let pool_p = pool.clone();
            let cp = cancel_p.clone();
            let th = scope.spawn(move || pool_p.acquire_cancellable(SlabPriority::Priority, &cp));
            wait_for_priority_waiters(&pool, 1);
            cancel_p.cancel();
            assert!(matches!(
                th.join().ok(),
                Some(Err(ImgError::Cancelled { .. }))
            ));
        });
        assert_eq!(lock_unpoisoned(&pool.inner.state).priority_waiters, 0);
        drop((b2, b3, p2, p4));
        assert!(pool.try_acquire(SlabPriority::Bulk).is_some());
        Ok(())
    }
}
