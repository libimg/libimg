//! Striped, bounded-concurrency parallel [`ByteSource`] reader reusing
//! [`RangeCoalescer`], [`SlabPool`], [`RateLimiter`](crate::RateLimiter),
//! [`IoMeter`], and [`CancellationToken`].
//!
//! Exposed only on non-`wasm32` targets (`#[cfg(not(target_arch = "wasm32"))]`
//! in `lib.rs`). Automatically falls back to sequential execution on
//! non-seekable sources, when `workers <= 1`, when only a single span/stripe is
//! planned, or on `wasm32` if compiled directly.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Condvar, Mutex, PoisonError};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use libimg_core::{ImgError, ImgResult, IoErrorKind, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::coalesce::{ByteRange, CoalescedSpan, RangeCoalescer};
use crate::meter::IoMeter;
use crate::source::ByteSource;
use crate::tee::try_alloc_vec;
use crate::transport::{
    CancellationToken, DEFAULT_MAX_IN_FLIGHT, DEFAULT_SLAB_BYTES, IoBudget, MAX_SLAB_BYTES,
    MAX_TRANSPORT_IN_FLIGHT, MAX_TRANSPORT_WORKERS, SlabHandle, TransportContext,
    check_cancel_pair, default_transport_workers,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::{SlabPool, lock_unpoisoned};

/// Default stripe size for [`StripedReader`] (`256 KiB`, matching
/// [`DEFAULT_SLAB_BYTES`]).
pub const DEFAULT_STRIPE_BYTES: usize = DEFAULT_SLAB_BYTES;
/// Hard upper bound on a single [`StripedReader`] stripe (`64 MiB`).
pub const MAX_STRIPE_BYTES: usize = MAX_SLAB_BYTES;

#[cfg(not(target_arch = "wasm32"))]
const COORD_POLL_SLICE: Duration = Duration::from_millis(5);

/// Configuration for [`StripedReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StripedOptions {
    /// Chunk size used by [`StripedReader::stream_range`] and
    /// [`StripedReader::read_into`] (`1..=MAX_STRIPE_BYTES`).
    pub stripe_bytes: usize,
    /// Maximum worker threads (`None` uses [`default_transport_workers`],
    /// capped at [`crate::DEFAULT_TRANSPORT_WORKERS`]).
    pub workers: Option<usize>,
    /// Maximum concurrently in-flight spans or stripes
    /// (`1..=MAX_TRANSPORT_IN_FLIGHT`).
    pub max_in_flight: usize,
    /// Coalescing policy used by [`StripedReader::read_ranges`].
    pub coalescer: RangeCoalescer,
}

impl Default for StripedOptions {
    fn default() -> Self {
        Self {
            stripe_bytes: DEFAULT_STRIPE_BYTES,
            workers: None,
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            coalescer: RangeCoalescer::default(),
        }
    }
}

impl StripedOptions {
    /// Derive [`StripedOptions`] inheriting worker and in-flight caps from an
    /// [`IoBudget`].
    pub fn from_io_budget(io_budget: &IoBudget) -> Self {
        Self {
            stripe_bytes: DEFAULT_STRIPE_BYTES,
            workers: io_budget.max_workers,
            max_in_flight: io_budget.effective_in_flight(),
            coalescer: RangeCoalescer::default(),
        }
    }

    fn validate_common(&self, budget: &ResourceBudget) -> ImgResult<()> {
        budget.validate()?;
        if self.stripe_bytes == 0 || self.stripe_bytes > MAX_STRIPE_BYTES {
            return Err(ImgError::malformed_bounds(
                "StripedOptions::stripe_bytes must be in 1..=MAX_STRIPE_BYTES",
                None,
                MAX_STRIPE_BYTES as u64,
                self.stripe_bytes as u64,
            ));
        }
        if let Some(w) = self.workers
            && (w == 0 || w > MAX_TRANSPORT_WORKERS)
        {
            return Err(ImgError::malformed_bounds(
                "StripedOptions::workers must be in 1..=MAX_TRANSPORT_WORKERS",
                None,
                MAX_TRANSPORT_WORKERS as u64,
                w as u64,
            ));
        }
        if self.max_in_flight == 0 || self.max_in_flight > MAX_TRANSPORT_IN_FLIGHT {
            return Err(ImgError::malformed_bounds(
                "StripedOptions::max_in_flight must be in 1..=MAX_TRANSPORT_IN_FLIGHT",
                None,
                MAX_TRANSPORT_IN_FLIGHT as u64,
                self.max_in_flight as u64,
            ));
        }
        let _ = self.coalescer.plan(&[], None)?;
        Ok(())
    }

    /// Validate options against hard limits and `budget`.
    pub fn validate(&self, budget: &ResourceBudget) -> ImgResult<()> {
        self.validate_common(budget)?;
        let stripe_u64 = self.stripe_bytes as u64;
        budget.check_chunk_bytes(stripe_u64)?;
        budget.check_alloc_bytes(stripe_u64)?;
        Ok(())
    }

    /// Effective worker count (`default_transport_workers()` when unset).
    pub fn effective_workers(&self) -> usize {
        self.workers.map_or_else(default_transport_workers, |w| {
            w.clamp(1, MAX_TRANSPORT_WORKERS)
        })
    }

    fn resolve_limits(&self, transport: &TransportContext<'_>) -> (usize, usize) {
        let mut workers = self.effective_workers();
        let mut in_flight = self.max_in_flight;
        if let Some(limiter) = transport.limiter {
            let ib = limiter.budget();
            if let Some(w) = ib.max_workers {
                workers = workers.min(w.clamp(1, MAX_TRANSPORT_WORKERS));
            }
            if let Some(inf) = ib.max_in_flight {
                in_flight = in_flight.min(inf.clamp(1, MAX_TRANSPORT_IN_FLIGHT));
            }
        }
        (workers, in_flight)
    }
}

/// Summary returned by [`StripedReader::stream_range`] and
/// [`StripedReader::read_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StripedReport {
    /// Total payload bytes read from the requested range.
    pub bytes_read: u64,
    /// Number of stripes executed.
    pub stripes_read: u64,
    /// Number of reader workers used (`0` for an empty range, `1` for
    /// sequential execution).
    pub workers_used: usize,
}

/// Reusable bounded-concurrency striped and coalesced reader over any
/// [`ByteSource`].
///
/// Works directly with borrowed sources (`&FileSource`, `&MemorySource`,
/// `&SliceSource`, `&dyn ByteSource`, or `arc.as_ref()` for
/// `Arc<dyn ByteSource>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StripedReader {
    options: StripedOptions,
}

impl StripedReader {
    /// Construct a [`StripedReader`] with `options`.
    pub const fn new(options: StripedOptions) -> Self {
        Self { options }
    }

    /// Return the active [`StripedOptions`].
    #[inline]
    pub const fn options(&self) -> StripedOptions {
        self.options
    }

    /// Read multiple disjoint, adjacent, or overlapping [`ByteRange`]s by
    /// coalescing them with [`RangeCoalescer`] and fetching spans concurrently
    /// across bounded workers.
    ///
    /// Returns one `Vec<u8>` per input range in original input order. Under a
    /// tight [`ResourceBudget`], active concurrency is clamped down so peak
    /// live bytes never exceed `min(max_live_bytes, max_total_bytes)`, and
    /// fails with [`ImgError::BudgetExceeded`] if even a single span plus all
    /// output buffers cannot fit.
    pub fn read_ranges<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        ranges: &[ByteRange],
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
    ) -> ImgResult<Vec<Vec<u8>>> {
        self.options.validate_common(budget)?;
        transport.check_cancel("StripedReader::read_ranges")?;

        let source_len = source.len();
        let spans = self.options.coalescer.plan(ranges, source_len)?;

        if let Some(total_len) = source_len {
            for r in ranges {
                if r.len > 0 {
                    let end = r.end()?;
                    if end > total_len {
                        return Err(ImgError::IoError {
                            io_kind: IoErrorKind::UnexpectedEof,
                            message: format!(
                                "range [{}, {end}) exceeds source length {total_len}",
                                r.offset
                            ),
                            offset: Some(total_len),
                        });
                    }
                }
            }
        }

        let vec_header_bytes = (ranges.len() as u64)
            .checked_mul(std::mem::size_of::<Vec<u8>>() as u64)
            .ok_or_else(|| {
                ImgError::overflow("striped_header_bytes", Some(ranges.len() as u64), None)
            })?;
        let mut total_output_bytes = vec_header_bytes;
        for r in ranges {
            total_output_bytes = total_output_bytes.checked_add(r.len).ok_or_else(|| {
                ImgError::overflow(
                    "striped_output_bytes",
                    Some(total_output_bytes),
                    Some(r.len),
                )
            })?;
        }

        let mut max_span_bytes = 0u64;
        let mut planned_min_bytes = 0u64;
        let mut stream_cursor = if !source.is_seekable() {
            source.stream_position()
        } else {
            None
        };
        for span in &spans {
            let required_len = span.required_end.saturating_sub(span.offset);
            let min_span_bytes = if source_len.is_some() {
                span.len
            } else {
                required_len
            };
            let skip_bytes = stream_cursor.map_or(0, |pos| span.offset.saturating_sub(pos));
            if let Some(ref mut pos) = stream_cursor {
                *pos = span.offset.saturating_add(min_span_bytes);
            }
            planned_min_bytes = planned_min_bytes
                .checked_add(skip_bytes)
                .and_then(|v| v.checked_add(min_span_bytes))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "striped_planned_bytes",
                        Some(planned_min_bytes),
                        Some(min_span_bytes),
                    )
                })?;
            max_span_bytes = max_span_bytes.max(span.len);
        }

        let current_requests = transport.meter.map_or(0, IoMeter::range_requests);
        budget.check_range_requests(current_requests.saturating_add(spans.len() as u64))?;
        let current_bytes = transport.meter.map_or(0, IoMeter::bytes_read);
        let total_planned = current_bytes
            .checked_add(planned_min_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "striped_budget_bytes_read",
                    Some(current_bytes),
                    Some(planned_min_bytes),
                )
            })?;
        budget.check_bytes_read(total_planned)?;
        if max_span_bytes > 0 {
            budget.check_chunk_bytes(max_span_bytes)?;
        }
        let min_peak_live = total_output_bytes
            .checked_add(max_span_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "striped_peak_live",
                    Some(total_output_bytes),
                    Some(max_span_bytes),
                )
            })?;
        budget.check_alloc_bytes(min_peak_live)?;

        let mut out = vec![Vec::new(); ranges.len()];
        if spans.is_empty() {
            return Ok(out);
        }

        let extra_pad_budget = AtomicU64::new(budget.max_bytes_read.saturating_sub(total_planned));
        let live_cap = budget.max_live_bytes.min(budget.max_total_bytes);
        let rem_for_spans = live_cap.saturating_sub(total_output_bytes);
        let budget_slots = usize::try_from(rem_for_spans / max_span_bytes.max(1))
            .unwrap_or(usize::MAX)
            .max(1);
        let (workers, in_flight) = self.options.resolve_limits(transport);
        let active_workers = if source.is_seekable() {
            workers.min(in_flight).min(spans.len()).min(budget_slots)
        } else {
            1
        };

        let ctx = SpanReadCtx {
            source_len,
            extra_pad_budget: &extra_pad_budget,
            transport,
        };

        #[cfg(not(target_arch = "wasm32"))]
        let total_wasted = if active_workers > 1 {
            read_spans_parallel(source, &spans, active_workers, &ctx, &mut out)?
        } else {
            read_spans_sequential(source, &spans, &ctx, &mut out)?
        };
        #[cfg(target_arch = "wasm32")]
        let total_wasted = {
            let _ = active_workers;
            read_spans_sequential(source, &spans, &ctx, &mut out)?
        };

        if let Some(meter) = transport.meter {
            meter.record_coalesced_batch(spans.len() as u64, total_wasted);
            budget.check_bytes_read(meter.bytes_read())?;
        }
        Ok(out)
    }

    /// Stream `range` in strict ascending offset order using bounded parallel
    /// `read_at` stripes of `stripe_bytes`, invoking `on_chunk(offset, bytes)`
    /// for each non-empty stripe.
    ///
    /// Reuses `transport.pool` (requiring `pool.slab_bytes() >= stripe_bytes`)
    /// or allocates a single bounded local [`SlabPool`] for the call so no
    /// per-stripe heap allocations occur. Workers acquire a slab *before*
    /// claiming the next stripe index, preventing head-of-line deadlock even on
    /// a shared single-slab pool.
    pub fn stream_range<S, F>(
        &self,
        source: &S,
        range: ByteRange,
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
        mut on_chunk: F,
    ) -> ImgResult<StripedReport>
    where
        S: ByteSource + ?Sized,
        F: FnMut(u64, &[u8]) -> ImgResult<()>,
    {
        self.options.validate(budget)?;
        transport.check_cancel("StripedReader::stream_range")?;
        if let Some(pool) = transport.pool
            && pool.slab_bytes() < self.options.stripe_bytes
        {
            return Err(ImgError::malformed_bounds(
                "SlabPool::slab_bytes must be >= StripedOptions::stripe_bytes",
                None,
                self.options.stripe_bytes as u64,
                pool.slab_bytes() as u64,
            ));
        }

        let Some(total_stripes) =
            preflight_range(source, range, self.options.stripe_bytes, budget, transport)?
        else {
            return Ok(StripedReport::default());
        };

        let stripe_u64 = self.options.stripe_bytes as u64;
        let live_cap = budget.max_live_bytes.min(budget.max_total_bytes);
        let budget_window = usize::try_from(live_cap / stripe_u64)
            .unwrap_or(usize::MAX)
            .max(1);
        let pool_window = transport
            .pool
            .map_or(usize::MAX, |p| p.class_limit(transport.priority));
        let stripes_cap = usize::try_from(total_stripes).unwrap_or(usize::MAX);
        let (workers, in_flight) = self.options.resolve_limits(transport);
        let window = in_flight
            .min(budget_window)
            .min(pool_window)
            .min(stripes_cap)
            .max(1);
        let active_workers = if source.is_seekable() {
            workers.min(window)
        } else {
            1
        };

        #[cfg(not(target_arch = "wasm32"))]
        if active_workers > 1 {
            stream_range_parallel(
                source,
                StreamPlan {
                    range,
                    stripe_bytes: self.options.stripe_bytes,
                    total_stripes,
                    window,
                    workers: active_workers,
                },
                budget,
                transport,
                &mut on_chunk,
            )?;
            return Ok(StripedReport {
                bytes_read: range.len,
                stripes_read: total_stripes,
                workers_used: active_workers,
            });
        }

        #[cfg(target_arch = "wasm32")]
        let _ = active_workers;
        stream_range_sequential(
            source,
            range,
            self.options.stripe_bytes,
            total_stripes,
            transport,
            &mut on_chunk,
        )?;
        Ok(StripedReport {
            bytes_read: range.len,
            stripes_read: total_stripes,
            workers_used: 1,
        })
    }

    /// Read exactly `dst.len()` bytes starting at `offset` directly into
    /// disjoint `stripe_bytes` slices of `dst` with zero intermediate slab
    /// copies or allocations.
    pub fn read_into<S: ByteSource + ?Sized>(
        &self,
        source: &S,
        offset: u64,
        dst: &mut [u8],
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
    ) -> ImgResult<StripedReport> {
        self.options.validate_common(budget)?;
        if !dst.is_empty() {
            budget.check_chunk_bytes(self.options.stripe_bytes.min(dst.len()) as u64)?;
        }
        transport.check_cancel("StripedReader::read_into")?;
        let range = ByteRange::new(offset, dst.len() as u64)?;
        let Some(total_stripes) =
            preflight_range(source, range, self.options.stripe_bytes, budget, transport)?
        else {
            return Ok(StripedReport::default());
        };

        let stripes_cap = usize::try_from(total_stripes).unwrap_or(usize::MAX);
        let (workers, in_flight) = self.options.resolve_limits(transport);
        let active_workers = if source.is_seekable() {
            workers.min(in_flight).min(stripes_cap).max(1)
        } else {
            1
        };

        #[cfg(not(target_arch = "wasm32"))]
        if active_workers > 1 {
            read_into_parallel(
                source,
                offset,
                dst,
                self.options.stripe_bytes,
                active_workers,
                transport,
            )?;
            return Ok(StripedReport {
                bytes_read: range.len,
                stripes_read: total_stripes,
                workers_used: active_workers,
            });
        }

        #[cfg(target_arch = "wasm32")]
        let _ = active_workers;
        let stripe_u64 = self.options.stripe_bytes as u64;
        for (idx, chunk) in dst.chunks_mut(self.options.stripe_bytes).enumerate() {
            let cur_off = offset + (idx as u64) * stripe_u64;
            let need = chunk.len();
            let _ = read_span_into(
                source,
                cur_off,
                chunk,
                need,
                transport,
                None,
                "StripedReader::read_into",
            )?;
        }
        Ok(StripedReport {
            bytes_read: range.len,
            stripes_read: total_stripes,
            workers_used: 1,
        })
    }
}

fn preflight_range<S: ByteSource + ?Sized>(
    source: &S,
    range: ByteRange,
    stripe_bytes: usize,
    budget: &ResourceBudget,
    transport: &TransportContext<'_>,
) -> ImgResult<Option<u64>> {
    let end = range.end()?;
    if range.len == 0 {
        return Ok(None);
    }
    if let Some(total_len) = source.len()
        && end > total_len
    {
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            message: format!(
                "range [{}, {end}) exceeds source length {total_len}",
                range.offset
            ),
            offset: Some(total_len),
        });
    }
    let total_stripes = range.len.div_ceil(stripe_bytes as u64);
    let current_requests = transport.meter.map_or(0, IoMeter::range_requests);
    budget.check_range_requests(current_requests.saturating_add(total_stripes))?;
    let skip = if !source.is_seekable() {
        source
            .stream_position()
            .map_or(0, |pos| range.offset.saturating_sub(pos))
    } else {
        0
    };
    let current_bytes = transport.meter.map_or(0, IoMeter::bytes_read);
    let total_planned = current_bytes
        .checked_add(skip)
        .and_then(|v| v.checked_add(range.len))
        .ok_or_else(|| {
            ImgError::overflow(
                "striped_range_bytes_read",
                Some(current_bytes),
                Some(range.len),
            )
        })?;
    budget.check_bytes_read(total_planned)?;
    Ok(Some(total_stripes))
}

fn read_span_into<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    dst: &mut [u8],
    required_len: usize,
    transport: &TransportContext<'_>,
    abort: Option<&CancellationToken>,
    context: &str,
) -> ImgResult<usize> {
    transport.before_read(abort, context)?;
    let prev_pos = if !source.is_seekable() {
        source.stream_position()
    } else {
        None
    };
    let mut filled = 0usize;
    while filled < dst.len() {
        check_cancel_pair(transport.cancel, abort, context)?;
        let cur_off = offset.checked_add(filled as u64).ok_or_else(|| {
            ImgError::overflow("striped_read_offset", Some(offset), Some(filled as u64))
        })?;
        match source.read_at(cur_off, &mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n.min(dst.len() - filled),
            Err(ImgError::IoError {
                io_kind: IoErrorKind::Interrupted,
                ..
            }) => continue,
            Err(e) => return Err(e),
        }
    }
    let (rec_off, rec_bytes) = match prev_pos {
        Some(p0) => {
            let p1 = source
                .stream_position()
                .unwrap_or_else(|| offset.saturating_add(filled as u64));
            (p0, p1.saturating_sub(p0))
        }
        None => (offset, filled as u64),
    };
    if filled < required_len {
        if rec_bytes > 0
            && let Some(meter) = transport.meter
        {
            meter.record_read(rec_off, rec_bytes);
        }
        let eof_off = offset.saturating_add(filled as u64);
        return Err(ImgError::IoError {
            io_kind: IoErrorKind::UnexpectedEof,
            message: format!(
                "unexpected EOF at offset {eof_off} (needed {required_len} bytes, got {filled})"
            ),
            offset: Some(eof_off),
        });
    }
    transport.after_read(rec_off, rec_bytes, abort)?;
    Ok(filled)
}

struct SpanReadCtx<'a> {
    source_len: Option<u64>,
    extra_pad_budget: &'a AtomicU64,
    transport: &'a TransportContext<'a>,
}

fn reserve_padding(pool: &AtomicU64, want: u64) -> u64 {
    if want == 0 {
        return 0;
    }
    let mut avail = pool.load(Ordering::Acquire);
    loop {
        let take = avail.min(want);
        if take == 0 {
            return 0;
        }
        match pool.compare_exchange_weak(avail, avail - take, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return take,
            Err(cur) => avail = cur,
        }
    }
}

fn extract_span_members(
    span: &CoalescedSpan,
    buf: &[u8],
    dest: &mut Vec<(usize, Vec<u8>)>,
) -> ImgResult<()> {
    for member in &span.members {
        let end = member
            .offset_in_span
            .checked_add(member.len)
            .ok_or_else(|| {
                ImgError::overflow(
                    "striped_span_member_slice",
                    Some(member.offset_in_span as u64),
                    Some(member.len as u64),
                )
            })?;
        let slice = buf.get(member.offset_in_span..end).ok_or_else(|| {
            ImgError::malformed(
                "coalesced span slice out of bounds",
                Some(span.offset.saturating_add(member.offset_in_span as u64)),
            )
        })?;
        let mut copy = try_alloc_vec(slice.len(), "StripedReader range output")?;
        copy.extend_from_slice(slice);
        dest.push((member.input_index, copy));
    }
    Ok(())
}

fn fetch_one_span<S: ByteSource + ?Sized>(
    source: &S,
    span: &CoalescedSpan,
    ctx: &SpanReadCtx<'_>,
    abort: Option<&CancellationToken>,
    dest: &mut Vec<(usize, Vec<u8>)>,
) -> ImgResult<u64> {
    let required_len_u64 = span.required_end.saturating_sub(span.offset);
    let reserved_pad = if ctx.source_len.is_none() {
        reserve_padding(
            ctx.extra_pad_budget,
            span.len.saturating_sub(required_len_u64),
        )
    } else {
        0
    };
    let read_len_u64 = if ctx.source_len.is_none() {
        required_len_u64.saturating_add(reserved_pad)
    } else {
        span.len
    };
    let buf_len = usize::try_from(read_len_u64)
        .map_err(|_| ImgError::overflow("striped_span_buf_len", Some(read_len_u64), None))?;
    let required_len = usize::try_from(required_len_u64).map_err(|_| {
        ImgError::overflow("striped_span_required_len", Some(required_len_u64), None)
    })?;

    let filled = if span.members.len() == 1
        && span.members[0].offset_in_span == 0
        && span.members[0].len == buf_len
    {
        let mut buf = try_alloc_vec(buf_len, "StripedReader direct range output")?;
        buf.resize(buf_len, 0);
        let n = read_span_into(
            source,
            span.offset,
            &mut buf,
            required_len,
            ctx.transport,
            abort,
            "StripedReader::read_ranges",
        )?;
        dest.push((span.members[0].input_index, buf));
        n
    } else if let Some(pool) = ctx.transport.pool
        && buf_len <= pool.slab_bytes()
    {
        let mut slab =
            pool.acquire_cancellable_pair(ctx.transport.priority, ctx.transport.cancel, abort)?;
        let n = read_span_into(
            source,
            span.offset,
            &mut slab.buf_mut()[..buf_len],
            required_len,
            ctx.transport,
            abort,
            "StripedReader::read_ranges",
        )?;
        slab.set_len(n)?;
        extract_span_members(span, slab.as_slice(), dest)?;
        n
    } else {
        let mut buf = try_alloc_vec(buf_len, "StripedReader span buffer")?;
        buf.resize(buf_len, 0);
        let n = read_span_into(
            source,
            span.offset,
            &mut buf,
            required_len,
            ctx.transport,
            abort,
            "StripedReader::read_ranges",
        )?;
        extract_span_members(span, &buf[..n], dest)?;
        n
    };

    if reserved_pad > 0 {
        let used_pad = (filled as u64).saturating_sub(required_len_u64);
        let unused = reserved_pad.saturating_sub(used_pad);
        if unused > 0 {
            ctx.extra_pad_budget.fetch_add(unused, Ordering::Release);
        }
    }
    Ok((filled as u64).saturating_sub(span.useful_bytes))
}

fn read_spans_sequential<S: ByteSource + ?Sized>(
    source: &S,
    spans: &[CoalescedSpan],
    ctx: &SpanReadCtx<'_>,
    out: &mut [Vec<u8>],
) -> ImgResult<u64> {
    let mut total_wasted = 0u64;
    let mut scratch = Vec::new();
    for span in spans {
        scratch.clear();
        let wasted = fetch_one_span(source, span, ctx, None, &mut scratch)?;
        total_wasted = total_wasted.saturating_add(wasted);
        for (idx, bytes) in scratch.drain(..) {
            out[idx] = bytes;
        }
    }
    Ok(total_wasted)
}

#[cfg(not(target_arch = "wasm32"))]
fn is_internal_abort(
    err: &ImgError,
    abort: &CancellationToken,
    external: Option<&CancellationToken>,
) -> bool {
    matches!(err, ImgError::Cancelled { .. })
        && abort.is_cancelled()
        && !external.is_some_and(CancellationToken::is_cancelled)
}

#[cfg(not(target_arch = "wasm32"))]
fn record_lowest_err(slot: &mut Option<(u64, ImgError)>, idx: u64, err: ImgError) {
    match slot {
        Some((prev_idx, _)) if *prev_idx <= idx => {}
        _ => *slot = Some((idx, err)),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_panic_err(context: &str) -> ImgError {
    ImgError::IoError {
        io_kind: IoErrorKind::Other,
        message: format!("{context} worker panicked"),
        offset: None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct AbortOnPanic<'a>(&'a CancellationToken);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.cancel();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_spans_parallel<S: ByteSource + ?Sized>(
    source: &S,
    spans: &[CoalescedSpan],
    workers: usize,
    ctx: &SpanReadCtx<'_>,
    out: &mut [Vec<u8>],
) -> ImgResult<u64> {
    let next_span = AtomicUsize::new(0);
    let abort = CancellationToken::new();
    let results = std::thread::scope(|scope| {
        let _spawn_abort = AbortOnPanic(&abort);
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next_ref = &next_span;
            let abort_ref = &abort;
            handles.push(scope.spawn(move || {
                let _abort_guard = AbortOnPanic(abort_ref);
                let mut local = Vec::new();
                let mut wasted = 0u64;
                loop {
                    if abort_ref.is_cancelled() {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= spans.len() {
                        break;
                    }
                    match fetch_one_span(source, &spans[idx], ctx, Some(abort_ref), &mut local) {
                        Ok(w) => wasted = wasted.saturating_add(w),
                        Err(err) => {
                            let internal = is_internal_abort(&err, abort_ref, ctx.transport.cancel);
                            abort_ref.cancel();
                            return (
                                local,
                                wasted,
                                if internal {
                                    None
                                } else {
                                    Some((idx as u64, err))
                                },
                            );
                        }
                    }
                }
                (local, wasted, None)
            }));
        }
        handles.into_iter().map(|h| h.join()).collect::<Vec<_>>()
    });

    let mut best_err: Option<(u64, ImgError)> = None;
    let mut total_wasted = 0u64;
    let mut batches = Vec::with_capacity(results.len());
    for joined in results {
        match joined {
            Ok((local, wasted, err)) => {
                if let Some((idx, e)) = err {
                    record_lowest_err(&mut best_err, idx, e);
                }
                total_wasted = total_wasted.saturating_add(wasted);
                batches.push(local);
            }
            Err(_) => record_lowest_err(
                &mut best_err,
                u64::MAX,
                worker_panic_err("StripedReader::read_ranges"),
            ),
        }
    }
    if let Some((_, err)) = best_err {
        return Err(err);
    }
    for local in batches {
        for (idx, bytes) in local {
            out[idx] = bytes;
        }
    }
    Ok(total_wasted)
}

fn stripe_bounds(range: ByteRange, stripe_bytes: usize, idx: u64) -> (u64, usize) {
    let rel = idx * (stripe_bytes as u64);
    let off = range.offset + rel;
    let rem = range.len - rel;
    let len = usize::try_from(rem.min(stripe_bytes as u64)).unwrap_or(stripe_bytes);
    (off, len)
}

fn stream_range_sequential<S: ByteSource + ?Sized>(
    source: &S,
    range: ByteRange,
    stripe_bytes: usize,
    total_stripes: u64,
    transport: &TransportContext<'_>,
    on_chunk: &mut dyn FnMut(u64, &[u8]) -> ImgResult<()>,
) -> ImgResult<()> {
    let mut pooled: Option<SlabHandle> = None;
    let mut owned: Vec<u8> = Vec::new();
    if let Some(pool) = transport.pool {
        pooled = Some(pool.acquire_cancellable_pair(transport.priority, transport.cancel, None)?);
    } else {
        owned = try_alloc_vec(stripe_bytes, "StripedReader stripe buffer")?;
        owned.resize(stripe_bytes, 0);
    }

    for idx in 0..total_stripes {
        let (off, len) = stripe_bounds(range, stripe_bytes, idx);
        let buf = match pooled.as_mut() {
            Some(slab) => &mut slab.buf_mut()[..len],
            None => &mut owned[..len],
        };
        let _ = read_span_into(
            source,
            off,
            buf,
            len,
            transport,
            None,
            "StripedReader::stream_range",
        )?;
        on_chunk(off, buf)?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct StreamPlan {
    range: ByteRange,
    stripe_bytes: usize,
    total_stripes: u64,
    window: usize,
    workers: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct StreamCoord {
    next_idx: u64,
    next_emit: u64,
    ready: Vec<Option<SlabHandle>>,
    stopped: bool,
    first_err: Option<(u64, ImgError)>,
    live_workers: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct WorkerExitGuard<'a> {
    coord: &'a Mutex<StreamCoord>,
    cv: &'a Condvar,
    abort: &'a CancellationToken,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut state = lock_unpoisoned(self.coord);
        state.live_workers = state.live_workers.saturating_sub(1);
        if std::thread::panicking() {
            state.stopped = true;
            record_lowest_err(
                &mut state.first_err,
                u64::MAX,
                worker_panic_err("StripedReader::stream_range"),
            );
            self.abort.cancel();
        }
        self.cv.notify_all();
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct ConsumerStopGuard<'a> {
    coord: &'a Mutex<StreamCoord>,
    cv: &'a Condvar,
    abort: &'a CancellationToken,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ConsumerStopGuard<'_> {
    fn drop(&mut self) {
        let drained = {
            let mut state = lock_unpoisoned(self.coord);
            state.stopped = true;
            let drained = std::mem::take(&mut state.ready);
            self.abort.cancel();
            self.cv.notify_all();
            drained
        };
        drop(drained);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_range_parallel<S: ByteSource + ?Sized>(
    source: &S,
    plan: StreamPlan,
    budget: &ResourceBudget,
    transport: &TransportContext<'_>,
    on_chunk: &mut dyn FnMut(u64, &[u8]) -> ImgResult<()>,
) -> ImgResult<()> {
    let pool = match transport.pool {
        Some(p) => p.clone(),
        None => SlabPool::with_budget(plan.stripe_bytes, plan.window, 0, budget)?,
    };
    let pool = &pool;

    let mut ready = Vec::with_capacity(plan.window);
    ready.resize_with(plan.window, || None);
    let coord = Mutex::new(StreamCoord {
        next_idx: 0,
        next_emit: 0,
        ready,
        stopped: false,
        first_err: None,
        live_workers: plan.workers,
    });
    let cv = Condvar::new();
    let abort = CancellationToken::new();
    let window_u64 = plan.window as u64;

    std::thread::scope(|scope| {
        // Install before spawning so a spawn failure on worker k still stops
        // and drains workers 0..k before `thread::scope` joins them.
        let stop_guard = ConsumerStopGuard {
            coord: &coord,
            cv: &cv,
            abort: &abort,
        };
        let mut handles = Vec::with_capacity(plan.workers);
        for _ in 0..plan.workers {
            let coord_ref = &coord;
            let cv_ref = &cv;
            let abort_ref = &abort;
            handles.push(scope.spawn(move || {
                let _exit = WorkerExitGuard {
                    coord: coord_ref,
                    cv: cv_ref,
                    abort: abort_ref,
                };
                loop {
                    // Wait for an open window slot without holding a slab.
                    {
                        let mut state = lock_unpoisoned(coord_ref);
                        while !state.stopped
                            && state.next_idx < plan.total_stripes
                            && state.next_idx >= state.next_emit.saturating_add(window_u64)
                        {
                            state = cv_ref.wait(state).unwrap_or_else(PoisonError::into_inner);
                        }
                        if state.stopped || state.next_idx >= plan.total_stripes {
                            break;
                        }
                    }

                    // Acquire a slab BEFORE claiming `next_idx` so a later
                    // stripe can never hold the last slab ahead of `next_emit`.
                    let mut slab = match pool.acquire_cancellable_pair(
                        transport.priority,
                        transport.cancel,
                        Some(abort_ref),
                    ) {
                        Ok(s) => s,
                        Err(err) => {
                            let internal = is_internal_abort(&err, abort_ref, transport.cancel);
                            let mut state = lock_unpoisoned(coord_ref);
                            state.stopped = true;
                            if !internal {
                                let idx = state.next_idx;
                                record_lowest_err(&mut state.first_err, idx, err);
                            }
                            abort_ref.cancel();
                            cv_ref.notify_all();
                            break;
                        }
                    };

                    let idx = {
                        let mut state = lock_unpoisoned(coord_ref);
                        if state.stopped || state.next_idx >= plan.total_stripes {
                            drop(state);
                            drop(slab);
                            break;
                        }
                        if state.next_idx >= state.next_emit.saturating_add(window_u64) {
                            drop(state);
                            drop(slab);
                            continue;
                        }
                        let claimed = state.next_idx;
                        state.next_idx += 1;
                        claimed
                    };

                    let (off, len) = stripe_bounds(plan.range, plan.stripe_bytes, idx);
                    let read_res = read_span_into(
                        source,
                        off,
                        &mut slab.buf_mut()[..len],
                        len,
                        transport,
                        Some(abort_ref),
                        "StripedReader::stream_range",
                    )
                    .and_then(|n| slab.set_len(n));

                    if let Err(err) = read_res {
                        drop(slab);
                        let internal = is_internal_abort(&err, abort_ref, transport.cancel);
                        let mut state = lock_unpoisoned(coord_ref);
                        state.stopped = true;
                        if !internal {
                            record_lowest_err(&mut state.first_err, idx, err);
                        }
                        abort_ref.cancel();
                        cv_ref.notify_all();
                        break;
                    }

                    let mut state = lock_unpoisoned(coord_ref);
                    if state.stopped {
                        drop(state);
                        drop(slab);
                        break;
                    }
                    let slot = (idx % window_u64) as usize;
                    state.ready[slot] = Some(slab);
                    cv_ref.notify_all();
                }
            }));
        }

        let mut consumer_err: Option<ImgError> = None;
        let mut emitted = 0u64;
        while emitted < plan.total_stripes {
            let slot = (emitted % window_u64) as usize;
            let slab = {
                let mut state = lock_unpoisoned(&coord);
                loop {
                    if let Err(err) = transport.check_cancel("StripedReader::stream_range") {
                        state.stopped = true;
                        abort.cancel();
                        cv.notify_all();
                        consumer_err = Some(err);
                        break None;
                    }
                    if let Some(s) = state.ready[slot].take() {
                        break Some(s);
                    }
                    if state.stopped || state.live_workers == 0 {
                        break None;
                    }
                    if transport.cancel.is_some() {
                        let (next, _) = cv
                            .wait_timeout(state, COORD_POLL_SLICE)
                            .unwrap_or_else(PoisonError::into_inner);
                        state = next;
                    } else {
                        state = cv.wait(state).unwrap_or_else(PoisonError::into_inner);
                    }
                }
            };

            let Some(slab) = slab else {
                break;
            };
            let (off, _) = stripe_bounds(plan.range, plan.stripe_bytes, emitted);
            let cb_res = on_chunk(off, slab.as_slice());
            // Drop the slab before advancing `next_emit` so live slabs stay
            // strictly bounded by `plan.window`.
            drop(slab);
            if let Err(err) = cb_res {
                let mut state = lock_unpoisoned(&coord);
                state.stopped = true;
                abort.cancel();
                cv.notify_all();
                consumer_err = Some(err);
                break;
            }
            emitted += 1;
            let mut state = lock_unpoisoned(&coord);
            state.next_emit = emitted;
            cv.notify_all();
        }

        // Wake any worker still waiting on `pool.acquire` after all stripes
        // completed (or on early exit), and release any buffered slabs.
        let completed_all = emitted == plan.total_stripes && consumer_err.is_none();
        drop(stop_guard);

        let mut panicked = false;
        for handle in handles {
            if handle.join().is_err() {
                panicked = true;
            }
        }

        if let Some(err) = consumer_err {
            return Err(err);
        }
        if completed_all {
            if panicked {
                return Err(worker_panic_err("StripedReader::stream_range"));
            }
            return Ok(());
        }
        let mut state = lock_unpoisoned(&coord);
        if let Some((_, err)) = state.first_err.take() {
            return Err(err);
        }
        if panicked {
            return Err(worker_panic_err("StripedReader::stream_range"));
        }
        Err(ImgError::IoError {
            io_kind: IoErrorKind::Other,
            message: "StripedReader::stream_range stopped before completing all stripes".to_owned(),
            offset: Some(
                plan.range
                    .offset
                    .saturating_add(emitted * plan.stripe_bytes as u64),
            ),
        })
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_into_parallel<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    dst: &mut [u8],
    stripe_bytes: usize,
    workers: usize,
    transport: &TransportContext<'_>,
) -> ImgResult<()> {
    let queue = Mutex::new(dst.chunks_mut(stripe_bytes).enumerate());
    let abort = CancellationToken::new();
    let stripe_u64 = stripe_bytes as u64;

    let results = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let queue_ref = &queue;
            let abort_ref = &abort;
            handles.push(scope.spawn(move || -> Option<(u64, ImgError)> {
                loop {
                    if abort_ref.is_cancelled() {
                        return None;
                    }
                    let next = {
                        let mut q = lock_unpoisoned(queue_ref);
                        q.next()
                    };
                    let (idx, chunk) = next?;
                    let cur_off = offset + (idx as u64) * stripe_u64;
                    let need = chunk.len();
                    if let Err(err) = read_span_into(
                        source,
                        cur_off,
                        chunk,
                        need,
                        transport,
                        Some(abort_ref),
                        "StripedReader::read_into",
                    ) {
                        let internal = is_internal_abort(&err, abort_ref, transport.cancel);
                        abort_ref.cancel();
                        return if internal {
                            None
                        } else {
                            Some((idx as u64, err))
                        };
                    }
                }
            }));
        }
        handles.into_iter().map(|h| h.join()).collect::<Vec<_>>()
    });

    let mut best_err: Option<(u64, ImgError)> = None;
    for joined in results {
        match joined {
            Ok(Some((idx, err))) => record_lowest_err(&mut best_err, idx, err),
            Ok(None) => {}
            Err(_) => record_lowest_err(
                &mut best_err,
                u64::MAX,
                worker_panic_err("StripedReader::read_into"),
            ),
        }
    }
    if let Some((_, err)) = best_err {
        return Err(err);
    }
    Ok(())
}
