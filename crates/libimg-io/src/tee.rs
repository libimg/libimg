//! Single-read bounded prefix capture ([`HeaderRing`]) and fan-out
//! [`MultiSink`] tee streaming with optional inline [`ByteRange`] taps and
//! bounded-backpressure parallel dispatch.
//!
//! Designed for zero-double-read ingest pipelines:
//! 1. Read the initial `64–256 KiB` prefix once into a [`HeaderRing`].
//! 2. Probe format, metadata, and optional embedded preview [`ByteRange`]s from
//!    [`HeaderRing::as_source`].
//! 3. Flush the captured prefix and stream the remaining input chunks once
//!    through [`MultiSink`] to `N` [`ByteSink`] destinations while feeding an
//!    optional caller-supplied chunk observer (e.g. a streaming hash digest)
//!    and capturing any requested [`ByteRange`] taps on the fly.

use std::io::{Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, TrySendError};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use libimg_core::{BudgetKind, ImgError, ImgResult, IoErrorKind, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::coalesce::ByteRange;
use crate::source::{ByteSource, SliceSource};
#[cfg(not(target_arch = "wasm32"))]
use crate::transport::{CancellationToken, SharedSlab, SlabPool};
use crate::transport::{SlabHandle, TransportContext};

/// Recommended minimum [`HeaderRing`] prefix size (`64 KiB`).
pub const MIN_HEADER_RING_BYTES: usize = 64 * 1024;
/// Default [`HeaderRing`] prefix size (`256 KiB`).
pub const DEFAULT_HEADER_RING_BYTES: usize = 256 * 1024;
/// Hard upper bound on [`HeaderRing`] prefix capacity (`16 MiB`).
pub const MAX_HEADER_RING_BYTES: usize = 16 * 1024 * 1024;
/// Default streaming chunk size for [`MultiSink`] (`256 KiB`).
pub const DEFAULT_TEE_CHUNK_BYTES: usize = 256 * 1024;
/// Hard upper bound on a single [`MultiSink`] streaming chunk (`64 MiB`).
pub const MAX_TEE_CHUNK_BYTES: usize = 64 * 1024 * 1024;
/// Default per-sink bounded channel depth for [`TeeFanout::Parallel`].
pub const DEFAULT_TEE_IN_FLIGHT_CHUNKS: usize = 2;
/// Hard upper bound on per-sink bounded channel depth for [`TeeFanout::Parallel`].
pub const MAX_TEE_IN_FLIGHT_CHUNKS: usize = 16;
/// Maximum number of concurrent [`ByteSink`] targets in a single [`MultiSink`] call.
pub const MAX_TEE_SINKS: usize = 64;
/// Maximum number of inline [`ByteRange`] taps in a single [`MultiSink`] call.
pub const MAX_RANGE_TAPS: usize = 32;

/// Optional caller-supplied streaming chunk callback (e.g. a streaming hash
/// digest) invoked in exact stream order for every non-empty chunk.
pub type ChunkObserver<'a> = &'a mut (dyn FnMut(&[u8]) -> ImgResult<()> + 'a);

pub(crate) fn try_alloc_vec(cap: usize, label: &str) -> ImgResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap).map_err(|_| ImgError::IoError {
        io_kind: IoErrorKind::OutOfMemory,
        message: format!("failed to reserve {cap} bytes for {label}"),
        offset: None,
    })?;
    Ok(buf)
}

pub(crate) fn io_err(err: std::io::Error, context: &str, offset: Option<u64>) -> ImgError {
    ImgError::IoError {
        io_kind: IoErrorKind::from(err.kind()),
        message: format!("{context}: {err}"),
        offset,
    }
}

/// Bounded prefix buffer capturing `[0..min(stream_len, capacity)]` during a
/// single stream read so callers can probe headers before fanning out without
/// re-reading from the underlying transport.
///
/// Once full, subsequent [`HeaderRing::push`] calls never overwrite byte `0` or
/// grow the allocation; they only advance [`HeaderRing::total_observed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderRing {
    buf: Vec<u8>,
    capacity: usize,
    total_observed: u64,
    reached_eof: bool,
}

impl HeaderRing {
    /// Allocate a [`HeaderRing`] with `capacity` in `1..=MAX_HEADER_RING_BYTES`.
    ///
    /// For typical container probing, use [`MIN_HEADER_RING_BYTES`] (`64 KiB`)
    /// through [`DEFAULT_HEADER_RING_BYTES`] (`256 KiB`).
    pub fn new(capacity: usize) -> ImgResult<Self> {
        if capacity == 0 || capacity > MAX_HEADER_RING_BYTES {
            return Err(ImgError::malformed_bounds(
                "HeaderRing capacity must be in 1..=MAX_HEADER_RING_BYTES",
                None,
                MAX_HEADER_RING_BYTES as u64,
                capacity as u64,
            ));
        }
        let buf = try_alloc_vec(capacity, "HeaderRing")?;
        Ok(Self {
            buf,
            capacity,
            total_observed: 0,
            reached_eof: false,
        })
    }

    /// Allocate a [`HeaderRing`] after validating `capacity` against `budget`.
    pub fn with_budget(capacity: usize, budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        if capacity == 0 || capacity > MAX_HEADER_RING_BYTES {
            return Err(ImgError::malformed_bounds(
                "HeaderRing capacity must be in 1..=MAX_HEADER_RING_BYTES",
                None,
                MAX_HEADER_RING_BYTES as u64,
                capacity as u64,
            ));
        }
        let bytes = capacity as u64;
        budget.check_chunk_bytes(bytes)?;
        budget.check_alloc_bytes(bytes)?;
        Self::new(capacity)
    }

    /// Allocate a [`HeaderRing`] with [`DEFAULT_HEADER_RING_BYTES`] (`256 KiB`).
    pub fn default_prefix() -> ImgResult<Self> {
        Self::new(DEFAULT_HEADER_RING_BYTES)
    }

    /// Maximum number of prefix bytes retained.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of prefix bytes currently retained.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` when no prefix bytes have been captured yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns `true` when `len() == capacity()`.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.buf.len() == self.capacity
    }

    /// Returns `true` when a `fill_from_*` call observed EOF before overflowing capacity.
    #[inline]
    pub const fn reached_eof(&self) -> bool {
        self.reached_eof
    }

    /// Total bytes offered via [`Self::push`] or read via `fill_from_*`.
    #[inline]
    pub const fn total_observed(&self) -> u64 {
        self.total_observed
    }

    /// Returns `true` when more bytes were observed than fit in `capacity`.
    #[inline]
    pub fn is_truncated(&self) -> bool {
        self.total_observed > self.buf.len() as u64
    }

    /// Borrow the captured contiguous prefix bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Wrap the captured prefix as a zero-copy [`SliceSource`] for probing.
    #[inline]
    pub fn as_source(&self) -> SliceSource<'_> {
        SliceSource::new(&self.buf)
    }

    /// Reset captured bytes and counters while keeping the allocated capacity.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.total_observed = 0;
        self.reached_eof = false;
    }

    /// Append up to `capacity - len()` bytes from `data`, returning the number
    /// of bytes retained. Never reallocates or overwrites earlier prefix bytes.
    pub fn push(&mut self, data: &[u8]) -> usize {
        self.total_observed = self.total_observed.saturating_add(data.len() as u64);
        let rem = self.capacity.saturating_sub(self.buf.len());
        let take = rem.min(data.len());
        if take > 0 {
            self.buf.extend_from_slice(&data[..take]);
        }
        take
    }

    /// Fill the remaining prefix capacity once from `reader` (retrying `EINTR`),
    /// enforcing `budget.max_bytes_read`. Returns the number of newly read bytes.
    pub fn fill_from_reader<R: Read + ?Sized>(
        &mut self,
        reader: &mut R,
        budget: &ResourceBudget,
    ) -> ImgResult<usize> {
        self.fill_from_reader_with_transport(reader, budget, &TransportContext::new())
    }

    pub(crate) fn fill_from_reader_with_transport<R: Read + ?Sized>(
        &mut self,
        reader: &mut R,
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
    ) -> ImgResult<usize> {
        budget.validate()?;
        transport.check_cancel("HeaderRing::fill_from_reader")?;
        if self.reached_eof || self.is_full() {
            return Ok(0);
        }
        let start_len = self.buf.len();
        while self.buf.len() < self.capacity {
            let cur = self.buf.len();
            let rem_cap = self.capacity - cur;
            let allowed = budget
                .max_bytes_read
                .checked_sub(cur as u64)
                .ok_or_else(|| {
                    ImgError::budget_exceeded(
                        BudgetKind::BytesRead,
                        budget.max_bytes_read,
                        cur as u64,
                    )
                })?;
            if allowed == 0 {
                // Probe 1 byte only to distinguish exact EOF from exceeding max_bytes_read.
                transport.before_read(None, "HeaderRing::fill_from_reader")?;
                let mut probe = [0u8; 1];
                match reader.read(&mut probe) {
                    Ok(0) => {
                        self.reached_eof = true;
                        break;
                    }
                    Ok(_) => {
                        return Err(ImgError::budget_exceeded(
                            BudgetKind::BytesRead,
                            budget.max_bytes_read,
                            (cur as u64).saturating_add(1),
                        ));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        return Err(io_err(e, "HeaderRing::fill_from_reader", Some(cur as u64)));
                    }
                }
            }
            let step = usize::try_from(allowed).unwrap_or(usize::MAX).min(rem_cap);
            transport.before_read(None, "HeaderRing::fill_from_reader")?;
            self.buf.resize(cur + step, 0);
            match reader.read(&mut self.buf[cur..cur + step]) {
                Ok(0) => {
                    self.buf.truncate(cur);
                    self.reached_eof = true;
                    break;
                }
                Ok(n) => {
                    let new_len = cur + n.min(step);
                    let got = (new_len - cur) as u64;
                    self.buf.truncate(new_len);
                    self.total_observed = self.total_observed.saturating_add(got);
                    transport.after_read(cur as u64, got, None)?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                    self.buf.truncate(cur);
                    continue;
                }
                Err(e) => {
                    self.buf.truncate(cur);
                    return Err(io_err(e, "HeaderRing::fill_from_reader", Some(cur as u64)));
                }
            }
        }
        Ok(self.buf.len() - start_len)
    }

    /// Fill the remaining prefix capacity from `source` starting at offset
    /// `self.len()`, enforcing `budget.max_bytes_read` and
    /// `budget.max_range_requests`. Returns the number of newly read bytes.
    pub fn fill_from_source<S: ByteSource + ?Sized>(
        &mut self,
        source: &S,
        budget: &ResourceBudget,
    ) -> ImgResult<usize> {
        self.fill_from_source_with_transport(source, budget, &TransportContext::new())
            .map(|(n, _)| n)
    }

    pub(crate) fn fill_from_source_with_transport<S: ByteSource + ?Sized>(
        &mut self,
        source: &S,
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
    ) -> ImgResult<(usize, u64)> {
        budget.validate()?;
        transport.check_cancel("HeaderRing::fill_from_source")?;
        if self.reached_eof || self.is_full() {
            return Ok((0, 0));
        }
        let start_len = self.buf.len();
        let mut requests = 0u64;
        while self.buf.len() < self.capacity {
            let cur = self.buf.len();
            if let Some(total) = source.len()
                && (cur as u64) >= total
            {
                self.reached_eof = true;
                break;
            }
            let rem_cap = self.capacity - cur;
            let allowed = budget
                .max_bytes_read
                .checked_sub(cur as u64)
                .ok_or_else(|| {
                    ImgError::budget_exceeded(
                        BudgetKind::BytesRead,
                        budget.max_bytes_read,
                        cur as u64,
                    )
                })?;
            if allowed == 0 {
                if let Some(total) = source.len() {
                    return Err(ImgError::budget_exceeded(
                        BudgetKind::BytesRead,
                        budget.max_bytes_read,
                        total,
                    ));
                }
                requests = requests.saturating_add(1);
                budget.check_range_requests(requests)?;
                transport.before_read(None, "HeaderRing::fill_from_source")?;
                let mut probe = [0u8; 1];
                match source.read_at(cur as u64, &mut probe) {
                    Ok(0) => {
                        self.reached_eof = true;
                        break;
                    }
                    Ok(_) => {
                        return Err(ImgError::budget_exceeded(
                            BudgetKind::BytesRead,
                            budget.max_bytes_read,
                            (cur as u64).saturating_add(1),
                        ));
                    }
                    Err(ImgError::IoError {
                        io_kind: IoErrorKind::Interrupted,
                        ..
                    }) => continue,
                    Err(e) => return Err(e),
                }
            }
            let mut step = usize::try_from(allowed).unwrap_or(usize::MAX).min(rem_cap);
            if let Some(total) = source.len() {
                let rem_src = total.saturating_sub(cur as u64);
                step = step.min(usize::try_from(rem_src).unwrap_or(usize::MAX));
            }
            requests = requests.saturating_add(1);
            budget.check_range_requests(requests)?;
            transport.before_read(None, "HeaderRing::fill_from_source")?;
            self.buf.resize(cur + step, 0);
            match source.read_at(cur as u64, &mut self.buf[cur..cur + step]) {
                Ok(0) => {
                    self.buf.truncate(cur);
                    self.reached_eof = true;
                    break;
                }
                Ok(n) => {
                    let new_len = cur + n.min(step);
                    let got = (new_len - cur) as u64;
                    self.buf.truncate(new_len);
                    self.total_observed = self.total_observed.saturating_add(got);
                    transport.after_read(cur as u64, got, None)?;
                }
                Err(ImgError::IoError {
                    io_kind: IoErrorKind::Interrupted,
                    ..
                }) => {
                    self.buf.truncate(cur);
                    continue;
                }
                Err(e) => {
                    self.buf.truncate(cur);
                    return Err(e);
                }
            }
        }
        if let Some(total) = source.len()
            && (self.buf.len() as u64) >= total
        {
            self.reached_eof = true;
        }
        Ok((self.buf.len() - start_len, requests))
    }

    /// Chain this already-captured prefix in front of `reader` for a single
    /// contiguous [`Read`] pass without re-reading the prefix.
    pub fn chain_reader<'a, R: Read + ?Sized>(
        &'a self,
        reader: &'a mut R,
    ) -> PrefixedReader<'a, R> {
        PrefixedReader {
            prefix: &self.buf,
            pos: 0,
            reached_eof: self.reached_eof,
            inner: reader,
        }
    }
}

/// [`Read`] adapter yielding a [`HeaderRing`]'s captured prefix followed by the
/// remainder of the underlying reader.
pub struct PrefixedReader<'a, R: ?Sized> {
    prefix: &'a [u8],
    pos: usize,
    reached_eof: bool,
    inner: &'a mut R,
}

impl<R: Read + ?Sized> Read for PrefixedReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.pos < self.prefix.len() {
            let n = (self.prefix.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        if self.reached_eof {
            return Ok(0);
        }
        self.inner.read(buf)
    }
}

/// Sequential destination sink trait implemented by [`MultiSink`] targets.
pub trait ByteSink: Send {
    /// Write the full `chunk` in stream order.
    fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()>;

    /// Flush/finalize the sink after the entire stream has been delivered.
    ///
    /// Not invoked when streaming aborts early due to a read error, budget
    /// violation, or (under [`TeeErrorPolicy::FailFast`]) a sibling sink error.
    fn finish(&mut self) -> ImgResult<()> {
        Ok(())
    }

    /// Optional diagnostic label reported in [`SinkFailure`].
    fn label(&self) -> &str {
        "sink"
    }
}

impl<T: ByteSink + ?Sized> ByteSink for Box<T> {
    fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
        (**self).write_chunk(chunk)
    }

    fn finish(&mut self) -> ImgResult<()> {
        (**self).finish()
    }

    fn label(&self) -> &str {
        (**self).label()
    }
}

/// In-memory [`ByteSink`] backed by a `Vec<u8>` with an optional byte cap.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VecSink {
    label: String,
    data: Vec<u8>,
    max_bytes: Option<u64>,
    finished: bool,
}

impl VecSink {
    /// Create an unbounded in-memory sink with `label`.
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            data: Vec::new(),
            max_bytes: None,
            finished: false,
        }
    }

    /// Create an in-memory sink capped at `max_bytes`.
    pub fn with_limit(label: impl Into<String>, max_bytes: u64) -> Self {
        Self {
            label: label.into(),
            data: Vec::new(),
            max_bytes: Some(max_bytes),
            finished: false,
        }
    }

    /// Borrow all bytes written so far.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Consume the sink and return the written buffer.
    #[inline]
    pub fn into_inner(self) -> Vec<u8> {
        self.data
    }

    /// Returns `true` if [`ByteSink::finish`] completed successfully.
    #[inline]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }
}

impl ByteSink for VecSink {
    fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
        let next = (self.data.len() as u64)
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "vec_sink_len",
                    Some(self.data.len() as u64),
                    Some(chunk.len() as u64),
                )
            })?;
        if let Some(limit) = self.max_bytes
            && next > limit
        {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                limit,
                next,
            ));
        }
        self.data
            .try_reserve(chunk.len())
            .map_err(|_| ImgError::IoError {
                io_kind: IoErrorKind::OutOfMemory,
                message: format!(
                    "VecSink '{}' failed to reserve {} bytes",
                    self.label,
                    chunk.len()
                ),
                offset: Some(self.data.len() as u64),
            })?;
        self.data.extend_from_slice(chunk);
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        self.finished = true;
        Ok(())
    }

    fn label(&self) -> &str {
        if self.label.is_empty() {
            "vec"
        } else {
            &self.label
        }
    }
}

/// [`ByteSink`] adapter wrapping any `std::io::Write + Send` destination.
#[derive(Debug)]
pub struct WriterSink<W> {
    label: String,
    writer: W,
    written: u64,
}

impl<W> WriterSink<W> {
    /// Wrap `writer` with a diagnostic `label`.
    pub fn new(label: impl Into<String>, writer: W) -> Self {
        Self {
            label: label.into(),
            writer,
            written: 0,
        }
    }

    /// Total bytes written through this adapter.
    #[inline]
    pub const fn bytes_written(&self) -> u64 {
        self.written
    }

    /// Borrow the underlying writer.
    #[inline]
    pub const fn get_ref(&self) -> &W {
        &self.writer
    }

    /// Unwrap the underlying writer.
    #[inline]
    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl<W: Write + Send> ByteSink for WriterSink<W> {
    fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
        self.writer
            .write_all(chunk)
            .map_err(|e| io_err(e, self.label(), Some(self.written)))?;
        self.written = self.written.saturating_add(chunk.len() as u64);
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        self.writer
            .flush()
            .map_err(|e| io_err(e, self.label(), Some(self.written)))
    }

    fn label(&self) -> &str {
        if self.label.is_empty() {
            "writer"
        } else {
            &self.label
        }
    }
}

/// Dispatch strategy for [`MultiSink`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeeFanout {
    /// Write each chunk to every sink sequentially on the calling thread.
    #[default]
    Sequential,
    /// Spawn one scoped worker thread per sink with a bounded-backpressure
    /// channel (falls back to sequential on `wasm32` or when `sinks.len() <= 1`).
    Parallel,
}

/// Error-handling policy when an individual [`ByteSink`] fails.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeeErrorPolicy {
    /// Abort streaming on the first sink failure without calling `finish()` on
    /// remaining sinks, returning the lowest-index failing sink's error.
    #[default]
    FailFast,
    /// Drop failed sinks, keep streaming and calling `finish()` on healthy
    /// sinks, and record every failure in [`TeeReport::sink_errors`].
    BestEffort,
}

/// Configuration for a [`MultiSink`] streaming pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeeOptions {
    /// Size of each streaming chunk read after the [`HeaderRing`] prefix.
    pub chunk_bytes: usize,
    /// Sequential or bounded-backpressure parallel fan-out.
    pub fanout: TeeFanout,
    /// Per-sink bounded queue depth used by [`TeeFanout::Parallel`] (`1..=16`).
    pub in_flight_chunks: usize,
    /// Behavior when an individual sink returns an error.
    pub error_policy: TeeErrorPolicy,
}

impl Default for TeeOptions {
    fn default() -> Self {
        Self {
            chunk_bytes: DEFAULT_TEE_CHUNK_BYTES,
            fanout: TeeFanout::Sequential,
            in_flight_chunks: DEFAULT_TEE_IN_FLIGHT_CHUNKS,
            error_policy: TeeErrorPolicy::FailFast,
        }
    }
}

impl TeeOptions {
    /// Validate options against hard limits and `budget`.
    pub fn validate(&self, budget: &ResourceBudget) -> ImgResult<()> {
        budget.validate()?;
        if self.chunk_bytes == 0 || self.chunk_bytes > MAX_TEE_CHUNK_BYTES {
            return Err(ImgError::malformed_bounds(
                "TeeOptions::chunk_bytes must be in 1..=MAX_TEE_CHUNK_BYTES",
                None,
                MAX_TEE_CHUNK_BYTES as u64,
                self.chunk_bytes as u64,
            ));
        }
        if self.in_flight_chunks == 0 || self.in_flight_chunks > MAX_TEE_IN_FLIGHT_CHUNKS {
            return Err(ImgError::malformed_bounds(
                "TeeOptions::in_flight_chunks must be in 1..=MAX_TEE_IN_FLIGHT_CHUNKS",
                None,
                MAX_TEE_IN_FLIGHT_CHUNKS as u64,
                self.in_flight_chunks as u64,
            ));
        }
        let chunk_u64 = self.chunk_bytes as u64;
        budget.check_chunk_bytes(chunk_u64)?;
        // Parallel fan-out can concurrently hold `scratch` + `shared` blocked
        // in `tx.send` + `in_flight_chunks` queued + 1 active in `write_chunk`.
        let slots = match self.fanout {
            TeeFanout::Sequential => 1u64,
            TeeFanout::Parallel => (self.in_flight_chunks as u64).saturating_add(3),
        };
        let live = chunk_u64
            .checked_mul(slots)
            .ok_or_else(|| ImgError::overflow("tee_live_bytes", Some(chunk_u64), Some(slots)))?;
        budget.check_alloc_bytes(live)?;
        Ok(())
    }
}

/// Bytes captured inline for a requested [`ByteRange`] during a [`MultiSink`] pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedRange {
    /// Requested byte range `[offset, offset + len)`.
    pub range: ByteRange,
    /// Bytes observed within `range` (shorter than `range.len` if EOF arrived early).
    pub bytes: Vec<u8>,
}

impl CapturedRange {
    /// Returns `true` when the entire requested [`ByteRange`] was captured.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.bytes.len() as u64 == self.range.len
    }
}

/// Per-sink error recorded under [`TeeErrorPolicy::BestEffort`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkFailure {
    /// Zero-based index into the `sinks` slice passed to [`MultiSink`].
    pub index: usize,
    /// Diagnostic label returned by [`ByteSink::label`].
    pub label: String,
    /// Error returned by `write_chunk` or `finish`.
    pub error: ImgError,
}

/// Summary returned by a completed [`MultiSink`] streaming pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeeReport {
    /// Bytes flushed from the pre-filled [`HeaderRing`] prefix.
    pub header_bytes_flushed: u64,
    /// Additional bytes read directly from the underlying input during the pump.
    pub bytes_read_from_input: u64,
    /// Total stream bytes dispatched (`header_bytes_flushed + bytes_read_from_input`).
    pub total_bytes: u64,
    /// Number of non-empty chunks dispatched.
    pub chunks_dispatched: u64,
    /// Number of sinks targeted.
    pub sink_count: usize,
    /// Inline range-tap captures in the same order as registered.
    pub range_taps: Vec<CapturedRange>,
    /// Per-sink failures (empty under [`TeeErrorPolicy::FailFast`]).
    pub sink_errors: Vec<SinkFailure>,
}

struct ActiveTap {
    range: ByteRange,
    end: u64,
    buf: Vec<u8>,
}

impl ActiveTap {
    fn feed(&mut self, chunk_offset: u64, chunk: &[u8]) -> ImgResult<()> {
        if self.range.len == 0 || (self.buf.len() as u64) >= self.range.len {
            return Ok(());
        }
        let chunk_end = chunk_offset.saturating_add(chunk.len() as u64);
        let lo = chunk_offset.max(self.range.offset);
        let hi = chunk_end.min(self.end);
        if lo >= hi {
            return Ok(());
        }
        let src_lo = (lo - chunk_offset) as usize;
        let src_hi = (hi - chunk_offset) as usize;
        let need = src_hi - src_lo;
        if self.buf.capacity() == 0 {
            let full = usize::try_from(self.range.len)
                .map_err(|_| ImgError::overflow("range_tap_usize", Some(self.range.len), None))?;
            self.buf
                .try_reserve_exact(full)
                .map_err(|_| ImgError::IoError {
                    io_kind: IoErrorKind::OutOfMemory,
                    message: format!("failed to reserve {full} bytes for range tap"),
                    offset: Some(self.range.offset),
                })?;
        }
        debug_assert!(self.buf.len() + need <= self.buf.capacity());
        self.buf.extend_from_slice(&chunk[src_lo..src_hi]);
        Ok(())
    }
}

/// Reusable single-read fan-out tee configuration with optional inline
/// [`ByteRange`] taps (for example, capturing an embedded RAW JPEG preview as
/// the stream passes its offset).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MultiSink {
    options: TeeOptions,
    taps: Vec<ByteRange>,
}

impl MultiSink {
    /// Construct a [`MultiSink`] with `options` and no range taps.
    pub fn new(options: TeeOptions) -> Self {
        Self {
            options,
            taps: Vec::new(),
        }
    }

    /// Borrow the active [`TeeOptions`].
    #[inline]
    pub const fn options(&self) -> TeeOptions {
        self.options
    }

    /// Register an inline [`ByteRange`] tap to capture during the single pass.
    pub fn add_range_tap(&mut self, range: ByteRange) -> ImgResult<&mut Self> {
        let _ = range.end()?;
        if self.taps.len() >= MAX_RANGE_TAPS {
            return Err(ImgError::malformed_bounds(
                "too many MultiSink range taps",
                None,
                MAX_RANGE_TAPS as u64,
                (self.taps.len() + 1) as u64,
            ));
        }
        self.taps.push(range);
        Ok(self)
    }

    /// Borrow the registered [`ByteRange`] taps.
    #[inline]
    pub fn range_taps(&self) -> &[ByteRange] {
        &self.taps
    }

    /// Flush an optional pre-filled [`HeaderRing`] prefix and stream the
    /// remainder of `reader` once to all `sinks`, invoking `on_chunk` in exact
    /// stream order for every non-empty chunk.
    pub fn pump_reader<R: Read + ?Sized>(
        &self,
        header: Option<&HeaderRing>,
        reader: &mut R,
        sinks: &mut [&mut dyn ByteSink],
        budget: &ResourceBudget,
        on_chunk: Option<ChunkObserver<'_>>,
    ) -> ImgResult<TeeReport> {
        self.pump_reader_with_transport(
            header,
            reader,
            sinks,
            budget,
            &TransportContext::new(),
            on_chunk,
        )
    }

    /// Like [`Self::pump_reader`], reusing slabs from `transport.pool` (when
    /// provided; requires `pool.slab_bytes() >= options.chunk_bytes`), pacing
    /// reads with `transport.limiter`, recording completed non-empty reads into
    /// `transport.meter`, and honoring `transport.cancel`.
    pub fn pump_reader_with_transport<R: Read + ?Sized>(
        &self,
        header: Option<&HeaderRing>,
        reader: &mut R,
        sinks: &mut [&mut dyn ByteSink],
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
        on_chunk: Option<ChunkObserver<'_>>,
    ) -> ImgResult<TeeReport> {
        let mut pull = |offset: u64, dst: &mut [u8]| -> ImgResult<usize> {
            loop {
                transport.before_read(None, "MultiSink::pump_reader")?;
                match reader.read(dst) {
                    Ok(n) => {
                        let got = n.min(dst.len());
                        transport.after_read(offset, got as u64, None)?;
                        return Ok(got);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(io_err(e, "MultiSink::pump_reader", Some(offset))),
                }
            }
        };
        let input = PumpInput {
            header,
            known_len: None,
            budget,
            transport,
        };
        self.pump_inner(input, &mut pull, sinks, on_chunk)
    }

    /// Flush an optional pre-filled [`HeaderRing`] prefix and stream the
    /// remainder of `source` starting at `header.len()` once to all `sinks`,
    /// enforcing `budget.max_bytes_read` and `budget.max_range_requests`.
    pub fn pump_source<S: ByteSource + ?Sized>(
        &self,
        header: Option<&HeaderRing>,
        source: &S,
        sinks: &mut [&mut dyn ByteSink],
        budget: &ResourceBudget,
        on_chunk: Option<ChunkObserver<'_>>,
    ) -> ImgResult<TeeReport> {
        self.pump_source_with_transport(
            header,
            source,
            sinks,
            budget,
            &TransportContext::new(),
            on_chunk,
        )
    }

    /// Like [`Self::pump_source`], integrating optional [`SlabPool`] reuse,
    /// [`RateLimiter`](crate::RateLimiter) pacing,
    /// [`IoMeter`](crate::IoMeter) accounting, and
    /// [`CancellationToken`] cancellation via `transport`.
    pub fn pump_source_with_transport<S: ByteSource + ?Sized>(
        &self,
        header: Option<&HeaderRing>,
        source: &S,
        sinks: &mut [&mut dyn ByteSink],
        budget: &ResourceBudget,
        transport: &TransportContext<'_>,
        on_chunk: Option<ChunkObserver<'_>>,
    ) -> ImgResult<TeeReport> {
        let input = PumpInput {
            header,
            known_len: source.len(),
            budget,
            transport,
        };
        self.pump_source_inner(input, source, 0, sinks, on_chunk)
    }

    fn pump_source_inner<S: ByteSource + ?Sized>(
        &self,
        input: PumpInput<'_>,
        source: &S,
        initial_requests: u64,
        sinks: &mut [&mut dyn ByteSink],
        on_chunk: Option<ChunkObserver<'_>>,
    ) -> ImgResult<TeeReport> {
        let known_len = input.known_len;
        let budget = input.budget;
        let transport = input.transport;
        let mut requests = initial_requests;
        let mut pull = |offset: u64, dst: &mut [u8]| -> ImgResult<usize> {
            if let Some(total) = known_len
                && offset >= total
            {
                return Ok(0);
            }
            let cap = match known_len {
                Some(total) => dst
                    .len()
                    .min(usize::try_from(total - offset).unwrap_or(usize::MAX)),
                None => dst.len(),
            };
            loop {
                requests = requests.saturating_add(1);
                budget.check_range_requests(requests)?;
                transport.before_read(None, "MultiSink::pump_source")?;
                match source.read_at(offset, &mut dst[..cap]) {
                    Ok(n) => {
                        let got = n.min(cap);
                        transport.after_read(offset, got as u64, None)?;
                        return Ok(got);
                    }
                    Err(ImgError::IoError {
                        io_kind: IoErrorKind::Interrupted,
                        ..
                    }) => continue,
                    Err(e) => return Err(e),
                }
            }
        };
        self.pump_inner(input, &mut pull, sinks, on_chunk)
    }

    fn prepare_taps(
        &self,
        header_len: u64,
        sink_count: usize,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<ActiveTap>> {
        self.options.validate(budget)?;
        if sink_count > MAX_TEE_SINKS {
            return Err(ImgError::malformed_bounds(
                "too many MultiSink destinations",
                None,
                MAX_TEE_SINKS as u64,
                sink_count as u64,
            ));
        }
        let slots = match self.options.fanout {
            TeeFanout::Sequential => 1u64,
            TeeFanout::Parallel if sink_count > 1 => {
                (self.options.in_flight_chunks as u64).saturating_add(3)
            }
            TeeFanout::Parallel => 1u64,
        };
        let mut live = (self.options.chunk_bytes as u64)
            .checked_mul(slots)
            .and_then(|v| v.checked_add(header_len))
            .ok_or_else(|| ImgError::overflow("tee_total_live_bytes", Some(header_len), None))?;
        let mut active = Vec::with_capacity(self.taps.len());
        for &range in &self.taps {
            let end = range.end()?;
            budget.check_chunk_bytes(range.len)?;
            live = live.checked_add(range.len).ok_or_else(|| {
                ImgError::overflow("tee_tap_live_bytes", Some(live), Some(range.len))
            })?;
            active.push(ActiveTap {
                range,
                end,
                buf: Vec::new(),
            });
        }
        budget.check_alloc_bytes(live)?;
        Ok(active)
    }

    fn pump_inner(
        &self,
        input: PumpInput<'_>,
        pull: &mut dyn FnMut(u64, &mut [u8]) -> ImgResult<usize>,
        sinks: &mut [&mut dyn ByteSink],
        on_chunk: Option<ChunkObserver<'_>>,
    ) -> ImgResult<TeeReport> {
        let PumpInput {
            header,
            known_len,
            budget,
            transport,
        } = input;
        transport.check_cancel("MultiSink::pump")?;
        validate_pool_chunk(transport, self.options.chunk_bytes)?;
        let (prefix, header_eof) = match header {
            Some(h) => {
                if h.is_truncated() {
                    return Err(ImgError::malformed(
                        "HeaderRing observed bytes past its capacity and cannot be flushed losslessly",
                        Some(h.len() as u64),
                    ));
                }
                (h.as_slice(), h.reached_eof())
            }
            None => (&[][..], false),
        };
        let header_len = prefix.len() as u64;
        budget.check_bytes_read(header_len)?;
        if let Some(total) = known_len {
            budget.check_bytes_read(total)?;
        }
        let mut taps = self.prepare_taps(header_len, sinks.len(), budget)?;
        let sink_count = sinks.len();
        let mut state = PumpState {
            prefix,
            header_eof,
            known_len,
            chunk_bytes: self.options.chunk_bytes,
            budget,
            transport,
            taps: &mut taps,
            on_chunk,
            header_bytes_flushed: 0,
            bytes_read_from_input: 0,
            total_bytes: 0,
            chunks_dispatched: 0,
        };

        #[cfg(not(target_arch = "wasm32"))]
        let sink_errors = if self.options.fanout == TeeFanout::Parallel && sink_count > 1 {
            dispatch_parallel(&mut state, pull, sinks, self.options)?
        } else {
            dispatch_sequential(&mut state, pull, sinks, self.options.error_policy)?
        };
        #[cfg(target_arch = "wasm32")]
        let sink_errors = dispatch_sequential(&mut state, pull, sinks, self.options.error_policy)?;

        let header_bytes_flushed = state.header_bytes_flushed;
        let bytes_read_from_input = state.bytes_read_from_input;
        let total_bytes = state.total_bytes;
        let chunks_dispatched = state.chunks_dispatched;

        let range_taps = taps
            .into_iter()
            .map(|t| CapturedRange {
                range: t.range,
                bytes: t.buf,
            })
            .collect();

        Ok(TeeReport {
            header_bytes_flushed,
            bytes_read_from_input,
            total_bytes,
            chunks_dispatched,
            sink_count,
            range_taps,
            sink_errors,
        })
    }
}

fn validate_pool_chunk(transport: &TransportContext<'_>, chunk_bytes: usize) -> ImgResult<()> {
    if let Some(pool) = transport.pool
        && pool.slab_bytes() < chunk_bytes
    {
        return Err(ImgError::malformed_bounds(
            "SlabPool::slab_bytes must be >= TeeOptions::chunk_bytes",
            None,
            chunk_bytes as u64,
            pool.slab_bytes() as u64,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct PumpInput<'a> {
    header: Option<&'a HeaderRing>,
    known_len: Option<u64>,
    budget: &'a ResourceBudget,
    transport: &'a TransportContext<'a>,
}

struct PumpState<'a, 'cb> {
    prefix: &'a [u8],
    header_eof: bool,
    known_len: Option<u64>,
    chunk_bytes: usize,
    budget: &'a ResourceBudget,
    transport: &'a TransportContext<'a>,
    taps: &'a mut [ActiveTap],
    on_chunk: Option<ChunkObserver<'cb>>,
    header_bytes_flushed: u64,
    bytes_read_from_input: u64,
    total_bytes: u64,
    chunks_dispatched: u64,
}

impl<'a, 'cb> PumpState<'a, 'cb> {
    fn observe_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
        let offset = self.total_bytes;
        for tap in self.taps.iter_mut() {
            tap.feed(offset, chunk)?;
        }
        if let Some(cb) = self.on_chunk.as_deref_mut() {
            cb(chunk)?;
        }
        Ok(())
    }

    fn record_dispatched(&mut self, len: usize) -> ImgResult<()> {
        let offset = self.total_bytes;
        self.total_bytes = self
            .total_bytes
            .checked_add(len as u64)
            .ok_or_else(|| ImgError::overflow("tee_total_bytes", Some(offset), Some(len as u64)))?;
        self.chunks_dispatched = self.chunks_dispatched.saturating_add(1);
        Ok(())
    }

    fn emit_chunk(
        &mut self,
        chunk: &[u8],
        send: &mut dyn FnMut(&[u8]) -> ImgResult<bool>,
    ) -> ImgResult<bool> {
        if chunk.is_empty() {
            return Ok(true);
        }
        self.observe_chunk(chunk)?;
        let keep_going = send(chunk)?;
        self.record_dispatched(chunk.len())?;
        Ok(keep_going)
    }

    fn has_more_input(&self) -> bool {
        if self.header_eof {
            return false;
        }
        self.known_len.is_none_or(|total| self.total_bytes < total)
    }

    fn next_read_step(
        &self,
        pull: &mut dyn FnMut(u64, &mut [u8]) -> ImgResult<usize>,
    ) -> ImgResult<Option<usize>> {
        self.transport.check_cancel("MultiSink::pump")?;
        let offset = self.total_bytes;
        if let Some(total) = self.known_len
            && offset >= total
        {
            return Ok(None);
        }
        let allowed = self
            .budget
            .max_bytes_read
            .checked_sub(offset)
            .ok_or_else(|| {
                ImgError::budget_exceeded(BudgetKind::BytesRead, self.budget.max_bytes_read, offset)
            })?;
        if allowed == 0 {
            if let Some(total) = self.known_len {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::BytesRead,
                    self.budget.max_bytes_read,
                    total,
                ));
            }
            let mut probe = [0u8; 1];
            let n = pull(offset, &mut probe)?;
            if n == 0 {
                return Ok(None);
            }
            return Err(ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                self.budget.max_bytes_read,
                offset.saturating_add(1),
            ));
        }
        let step = usize::try_from(allowed)
            .unwrap_or(usize::MAX)
            .min(self.chunk_bytes);
        Ok(Some(step))
    }

    /// Drive prefix + remaining input into `send`, reusing a single pooled slab
    /// (when provided) or a single scratch buffer. Returns `Ok(true)` on clean
    /// EOF, `Ok(false)` when `send` requested an early stop (sink failure).
    fn drive(
        &mut self,
        pull: &mut dyn FnMut(u64, &mut [u8]) -> ImgResult<usize>,
        send: &mut dyn FnMut(&[u8]) -> ImgResult<bool>,
    ) -> ImgResult<bool> {
        let prefix = self.prefix;
        for part in prefix.chunks(self.chunk_bytes) {
            self.transport.check_cancel("MultiSink::pump")?;
            let keep = self.emit_chunk(part, send)?;
            self.header_bytes_flushed = self.header_bytes_flushed.saturating_add(part.len() as u64);
            if !keep {
                return Ok(false);
            }
        }
        if !self.has_more_input() {
            return Ok(true);
        }
        let mut pooled: Option<SlabHandle> = None;
        let mut scratch: Vec<u8> = Vec::new();
        if let Some(pool) = self.transport.pool {
            pooled = Some(pool.acquire_cancellable_pair(
                self.transport.priority,
                self.transport.cancel,
                None,
            )?);
        } else {
            scratch = try_alloc_vec(self.chunk_bytes, "MultiSink chunk buffer")?;
            scratch.resize(self.chunk_bytes, 0);
        }
        let work_buf: &mut [u8] = match pooled.as_mut() {
            Some(slab) => slab.buf_mut(),
            None => &mut scratch[..],
        };
        while let Some(step) = self.next_read_step(pull)? {
            let offset = self.total_bytes;
            let buf = &mut work_buf[..step];
            let n = pull(offset, buf)?;
            if n == 0 {
                return Ok(true);
            }
            self.bytes_read_from_input = self.bytes_read_from_input.saturating_add(n as u64);
            if !self.emit_chunk(&buf[..n], send)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Drive borrowed prefix slices and slab-pooled input chunks into parallel
    /// sink workers with zero per-chunk heap allocations and zero extra copy.
    #[cfg(not(target_arch = "wasm32"))]
    fn drive_slabs(
        &mut self,
        pool: Option<&SlabPool>,
        pull: &mut dyn FnMut(u64, &mut [u8]) -> ImgResult<usize>,
        send_msg: &mut dyn FnMut(WorkerMsg<'a>) -> ImgResult<bool>,
    ) -> ImgResult<bool> {
        let prefix = self.prefix;
        for part in prefix.chunks(self.chunk_bytes) {
            if part.is_empty() {
                continue;
            }
            self.transport.check_cancel("MultiSink::pump")?;
            self.observe_chunk(part)?;
            let keep = send_msg(WorkerMsg::Prefix(part))?;
            self.record_dispatched(part.len())?;
            self.header_bytes_flushed = self.header_bytes_flushed.saturating_add(part.len() as u64);
            if !keep {
                return Ok(false);
            }
        }
        if !self.has_more_input() {
            return Ok(true);
        }
        let Some(pool) = pool else {
            return Ok(true);
        };
        while let Some(step) = self.next_read_step(pull)? {
            let offset = self.total_bytes;
            let mut slab = pool.acquire_cancellable_pair(
                self.transport.priority,
                self.transport.cancel,
                None,
            )?;
            let n = pull(offset, &mut slab.buf_mut()[..step])?;
            if n == 0 {
                return Ok(true);
            }
            self.bytes_read_from_input = self.bytes_read_from_input.saturating_add(n as u64);
            let shared = slab.freeze_len(n)?;
            self.observe_chunk(shared.as_slice())?;
            // Move `shared` into `send_msg` so the producer releases its clone
            // before acquiring the next slab (deadlock-free even with 1 slab).
            let keep = send_msg(WorkerMsg::Slab(shared))?;
            self.record_dispatched(n)?;
            if !keep {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn dispatch_sequential(
    state: &mut PumpState<'_, '_>,
    pull: &mut dyn FnMut(u64, &mut [u8]) -> ImgResult<usize>,
    sinks: &mut [&mut dyn ByteSink],
    policy: TeeErrorPolicy,
) -> ImgResult<Vec<SinkFailure>> {
    let mut failed: Vec<Option<ImgError>> = vec![None; sinks.len()];
    let cancel = state.transport.cancel;
    let mut send = |chunk: &[u8]| -> ImgResult<bool> {
        for (idx, sink) in sinks.iter_mut().enumerate() {
            if failed[idx].is_some() {
                continue;
            }
            if let Some(c) = cancel {
                c.check("MultiSink::pump")?;
            }
            if let Err(err) = sink.write_chunk(chunk) {
                match policy {
                    TeeErrorPolicy::FailFast => return Err(err),
                    TeeErrorPolicy::BestEffort => failed[idx] = Some(err),
                }
            }
        }
        Ok(true)
    };
    let completed = state.drive(pull, &mut send)?;
    if completed {
        state.transport.check_cancel("MultiSink::pump")?;
        for (idx, sink) in sinks.iter_mut().enumerate() {
            if failed[idx].is_some() {
                continue;
            }
            state.transport.check_cancel("MultiSink::pump")?;
            if let Err(err) = sink.finish() {
                match policy {
                    TeeErrorPolicy::FailFast => return Err(err),
                    TeeErrorPolicy::BestEffort => failed[idx] = Some(err),
                }
            }
        }
    }
    let failures: Vec<SinkFailure> = failed
        .into_iter()
        .enumerate()
        .filter_map(|(index, err)| {
            err.map(|error| SinkFailure {
                index,
                label: sinks[index].label().to_owned(),
                error,
            })
        })
        .collect();
    if let Some(c) = cancel
        && c.is_cancelled()
        && failures
            .iter()
            .any(|f| matches!(f.error, ImgError::Cancelled { .. }))
    {
        return Err(ImgError::Cancelled {
            reason: "MultiSink::pump: cancelled".to_owned(),
        });
    }
    Ok(failures)
}

#[cfg(not(target_arch = "wasm32"))]
const SEND_CANCEL_YIELDS: u32 = 2;
#[cfg(not(target_arch = "wasm32"))]
const SEND_CANCEL_POLL_MIN: Duration = Duration::from_micros(50);
#[cfg(not(target_arch = "wasm32"))]
const SEND_CANCEL_POLL_MAX: Duration = Duration::from_millis(1);

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
enum WorkerMsg<'a> {
    Prefix(&'a [u8]),
    Slab(SharedSlab),
    Finish,
}

#[cfg(not(target_arch = "wasm32"))]
fn send_cancellable<'a>(
    tx: &mpsc::SyncSender<WorkerMsg<'a>>,
    mut msg: WorkerMsg<'a>,
    cancel: Option<&CancellationToken>,
) -> ImgResult<bool> {
    let Some(token) = cancel else {
        return Ok(tx.send(msg).is_ok());
    };
    let mut yields = 0u32;
    let mut backoff = SEND_CANCEL_POLL_MIN;
    loop {
        token.check("MultiSink::pump")?;
        match tx.try_send(msg) {
            Ok(()) => return Ok(true),
            Err(TrySendError::Disconnected(_)) => return Ok(false),
            Err(TrySendError::Full(returned)) => {
                if yields < SEND_CANCEL_YIELDS {
                    yields += 1;
                    std::thread::yield_now();
                } else {
                    if token.wait_timeout(backoff) {
                        return Err(ImgError::Cancelled {
                            reason: "MultiSink::pump: cancelled".to_owned(),
                        });
                    }
                    backoff = backoff.saturating_mul(2).min(SEND_CANCEL_POLL_MAX);
                }
                msg = returned;
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_parallel<'a>(
    state: &mut PumpState<'a, '_>,
    pull: &mut dyn FnMut(u64, &mut [u8]) -> ImgResult<usize>,
    sinks: &mut [&mut dyn ByteSink],
    options: TeeOptions,
) -> ImgResult<Vec<SinkFailure>> {
    let labels: Vec<String> = sinks.iter().map(|s| s.label().to_owned()).collect();
    let policy = options.error_policy;
    let depth = options.in_flight_chunks;
    let cancel = state.transport.cancel;
    let needs_input_pool = !state.header_eof
        && state
            .known_len
            .is_none_or(|total| (state.prefix.len() as u64) < total);
    let pool = if needs_input_pool {
        Some(match state.transport.pool {
            Some(p) => p.clone(),
            // `depth + 2` fits within `TeeOptions::validate`'s `depth + 3` slot budget.
            None => SlabPool::with_budget(options.chunk_bytes, depth + 2, 0, state.budget)?,
        })
    } else {
        None
    };

    std::thread::scope(|scope| {
        let mut senders: Vec<Option<mpsc::SyncSender<WorkerMsg<'a>>>> =
            Vec::with_capacity(sinks.len());
        let mut handles = Vec::with_capacity(sinks.len());
        for sink in sinks.iter_mut() {
            let (tx, rx) = mpsc::sync_channel::<WorkerMsg<'a>>(depth);
            let sink_ref: &mut dyn ByteSink = &mut **sink;
            let handle = scope.spawn(move || -> ImgResult<()> {
                while let Ok(msg) = rx.recv() {
                    if let Some(c) = cancel {
                        c.check("MultiSink::worker")?;
                    }
                    match msg {
                        WorkerMsg::Prefix(chunk) => sink_ref.write_chunk(chunk)?,
                        WorkerMsg::Slab(slab) => sink_ref.write_chunk(slab.as_slice())?,
                        WorkerMsg::Finish => return sink_ref.finish(),
                    }
                }
                // Channel closed without Finish: aborted upstream; skip finish().
                Ok(())
            });
            senders.push(Some(tx));
            handles.push(handle);
        }

        let mut send = |msg: WorkerMsg<'a>| -> ImgResult<bool> {
            let Some(last_live) = senders.iter().rposition(Option::is_some) else {
                return Ok(true);
            };
            for slot in &mut senders[..last_live] {
                let Some(tx) = slot.as_ref() else {
                    continue;
                };
                if !send_cancellable(tx, msg.clone(), cancel)? {
                    *slot = None;
                    if policy == TeeErrorPolicy::FailFast {
                        return Ok(false);
                    }
                }
            }
            // Move into the final live sink to avoid an extra SharedSlab clone/drop lock.
            if let Some(tx) = senders[last_live].as_ref()
                && !send_cancellable(tx, msg, cancel)?
            {
                senders[last_live] = None;
                if policy == TeeErrorPolicy::FailFast {
                    return Ok(false);
                }
            }
            Ok(true)
        };

        let mut drive_res = state.drive_slabs(pool.as_ref(), pull, &mut send);
        if matches!(drive_res, Ok(true))
            && let Err(err) = state.transport.check_cancel("MultiSink::pump")
        {
            drive_res = Err(err);
        }
        if matches!(drive_res, Ok(true)) {
            for slot in &mut senders {
                if let Some(tx) = slot.take()
                    && let Err(err) = send_cancellable(&tx, WorkerMsg::Finish, cancel)
                {
                    drive_res = Err(err);
                    break;
                }
            }
            if drive_res.is_err() {
                senders.clear();
            }
        } else {
            // Drop all senders without Finish so workers exit without finalizing partial output.
            senders.clear();
        }

        let mut failures = Vec::new();
        for (index, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => failures.push(SinkFailure {
                    index,
                    label: labels[index].clone(),
                    error,
                }),
                Err(_) => failures.push(SinkFailure {
                    index,
                    label: labels[index].clone(),
                    error: ImgError::IoError {
                        io_kind: IoErrorKind::Other,
                        message: format!("MultiSink worker '{}' panicked", labels[index]),
                        offset: None,
                    },
                }),
            }
        }

        drive_res?;
        if let Some(c) = cancel
            && c.is_cancelled()
            && failures
                .iter()
                .any(|f| matches!(f.error, ImgError::Cancelled { .. }))
        {
            return Err(ImgError::Cancelled {
                reason: "MultiSink::pump: cancelled".to_owned(),
            });
        }
        if policy == TeeErrorPolicy::FailFast && !failures.is_empty() {
            return Err(failures.swap_remove(0).error);
        }
        Ok(failures)
    })
}

/// Configuration for [`stream_header_then_tee`] and
/// [`stream_header_then_tee_source`].
#[derive(Debug, Clone, Copy)]
pub struct HeaderTeeConfig<'a> {
    /// Prefix bytes captured once into a [`HeaderRing`] before invoking the
    /// caller callback (`1..=MAX_HEADER_RING_BYTES`; defaults to
    /// [`DEFAULT_HEADER_RING_BYTES`], `256 KiB`).
    pub header_bytes: usize,
    /// [`MultiSink`] options used when the callback selects
    /// [`HeaderTeeAction::Tee`].
    pub tee: TeeOptions,
    /// Optional shared [`SlabPool`], [`RateLimiter`](crate::RateLimiter),
    /// [`IoMeter`](crate::IoMeter), and [`CancellationToken`].
    pub transport: TransportContext<'a>,
}

impl Default for HeaderTeeConfig<'_> {
    fn default() -> Self {
        Self {
            header_bytes: DEFAULT_HEADER_RING_BYTES,
            tee: TeeOptions::default(),
            transport: TransportContext::new(),
        }
    }
}

/// Decision returned by the caller's header-inspection callback in
/// [`stream_header_then_tee`] and [`stream_header_then_tee_source`].
#[derive(Debug)]
pub enum HeaderTeeAction<S> {
    /// Stop immediately after capturing the header without reading the
    /// remainder of the input or writing to any sink.
    Skip,
    /// Flush the captured header prefix and stream the remainder once through
    /// [`MultiSink`] to `sinks`, capturing any requested inline `range_taps`.
    Tee {
        sinks: Vec<S>,
        range_taps: Vec<ByteRange>,
    },
}

/// Outcome of [`stream_header_then_tee`] or [`stream_header_then_tee_source`].
#[derive(Debug)]
pub enum HeaderTeeOutcome<S> {
    /// The callback returned [`HeaderTeeAction::Skip`]; no remainder was read.
    Skipped {
        header_bytes_read: u64,
        reached_eof: bool,
    },
    /// The header and remainder were streamed once through [`MultiSink`].
    /// Ownership of `sinks` is returned so callers can inspect, sync, or
    /// finalize their destinations.
    Streamed { sinks: Vec<S>, report: TeeReport },
}

/// Read up to `config.header_bytes` once into a [`HeaderRing`], pass the
/// captured `&[u8]` prefix to `on_header`, and (when
/// [`HeaderTeeAction::Tee`] is returned) flush the prefix plus the remaining
/// bytes of `reader` once through [`MultiSink`] with exact byte accounting.
///
/// Use `S = Box<dyn ByteSink>` for heterogeneous destination sets.
pub fn stream_header_then_tee<R, S, F>(
    reader: &mut R,
    config: &HeaderTeeConfig<'_>,
    budget: &ResourceBudget,
    on_header: F,
    on_chunk: Option<ChunkObserver<'_>>,
) -> ImgResult<HeaderTeeOutcome<S>>
where
    R: Read + ?Sized,
    S: ByteSink,
    F: FnOnce(&[u8]) -> ImgResult<HeaderTeeAction<S>>,
{
    config.tee.validate(budget)?;
    validate_pool_chunk(&config.transport, config.tee.chunk_bytes)?;
    config.transport.check_cancel("stream_header_then_tee")?;
    let mut ring = HeaderRing::with_budget(config.header_bytes, budget)?;
    let _ = ring.fill_from_reader_with_transport(reader, budget, &config.transport)?;
    config.transport.check_cancel("stream_header_then_tee")?;

    match on_header(ring.as_slice())? {
        HeaderTeeAction::Skip => Ok(HeaderTeeOutcome::Skipped {
            header_bytes_read: ring.len() as u64,
            reached_eof: ring.reached_eof(),
        }),
        HeaderTeeAction::Tee {
            mut sinks,
            range_taps,
        } => {
            let mut tee = MultiSink::new(config.tee);
            for range in range_taps {
                tee.add_range_tap(range)?;
            }
            let report = {
                let mut refs: Vec<&mut dyn ByteSink> =
                    sinks.iter_mut().map(|s| s as &mut dyn ByteSink).collect();
                tee.pump_reader_with_transport(
                    Some(&ring),
                    reader,
                    &mut refs,
                    budget,
                    &config.transport,
                    on_chunk,
                )?
            };
            Ok(HeaderTeeOutcome::Streamed { sinks, report })
        }
    }
}

/// [`ByteSource`] counterpart to [`stream_header_then_tee`], enforcing
/// `budget.max_bytes_read` and a single combined `budget.max_range_requests`
/// count across header capture and remainder streaming.
pub fn stream_header_then_tee_source<Src, S, F>(
    source: &Src,
    config: &HeaderTeeConfig<'_>,
    budget: &ResourceBudget,
    on_header: F,
    on_chunk: Option<ChunkObserver<'_>>,
) -> ImgResult<HeaderTeeOutcome<S>>
where
    Src: ByteSource + ?Sized,
    S: ByteSink,
    F: FnOnce(&[u8]) -> ImgResult<HeaderTeeAction<S>>,
{
    config.tee.validate(budget)?;
    validate_pool_chunk(&config.transport, config.tee.chunk_bytes)?;
    config
        .transport
        .check_cancel("stream_header_then_tee_source")?;
    let mut ring = HeaderRing::with_budget(config.header_bytes, budget)?;
    let (_, header_requests) =
        ring.fill_from_source_with_transport(source, budget, &config.transport)?;
    config
        .transport
        .check_cancel("stream_header_then_tee_source")?;

    match on_header(ring.as_slice())? {
        HeaderTeeAction::Skip => Ok(HeaderTeeOutcome::Skipped {
            header_bytes_read: ring.len() as u64,
            reached_eof: ring.reached_eof(),
        }),
        HeaderTeeAction::Tee {
            mut sinks,
            range_taps,
        } => {
            let mut tee = MultiSink::new(config.tee);
            for range in range_taps {
                tee.add_range_tap(range)?;
            }
            let input = PumpInput {
                header: Some(&ring),
                known_len: source.len(),
                budget,
                transport: &config.transport,
            };
            let report = {
                let mut refs: Vec<&mut dyn ByteSink> =
                    sinks.iter_mut().map(|s| s as &mut dyn ByteSink).collect();
                tee.pump_source_inner(input, source, header_requests, &mut refs, on_chunk)?
            };
            Ok(HeaderTeeOutcome::Streamed { sinks, report })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::MemorySource;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct CountingReader<'a> {
        data: &'a [u8],
        pos: usize,
        max_step: usize,
        bytes_served: u64,
        calls: u64,
        interrupt_once: bool,
    }

    impl Read for CountingReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.calls += 1;
            if self.interrupt_once {
                self.interrupt_once = false;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            let rem = self.data.len() - self.pos;
            let n = rem.min(buf.len()).min(self.max_step);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            self.bytes_served += n as u64;
            Ok(n)
        }
    }

    struct FailingSink {
        label: &'static str,
        fail_after: usize,
        written: usize,
        finished: bool,
    }

    impl ByteSink for FailingSink {
        fn write_chunk(&mut self, chunk: &[u8]) -> ImgResult<()> {
            if self.written + chunk.len() > self.fail_after {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::PermissionDenied,
                    message: format!("{} failed", self.label),
                    offset: Some(self.written as u64),
                });
            }
            self.written += chunk.len();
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

    struct CountingSource {
        inner: MemorySource,
        bytes_read: AtomicU64,
    }

    impl ByteSource for CountingSource {
        fn len(&self) -> Option<u64> {
            self.inner.len()
        }
        fn is_seekable(&self) -> bool {
            true
        }
        fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
            let n = self.inner.read_at(offset, dst)?;
            self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
    }

    fn sample_payload(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn header_ring_and_multisink_single_read_seq_and_parallel() {
        let payload = sample_payload(300_000);
        let budget = ResourceBudget::default();
        for fanout in [TeeFanout::Sequential, TeeFanout::Parallel] {
            let mut reader = CountingReader {
                data: &payload,
                pos: 0,
                max_step: 19_997,
                bytes_served: 0,
                calls: 0,
                interrupt_once: true,
            };
            let mut ring = HeaderRing::with_budget(MIN_HEADER_RING_BYTES, &budget).unwrap();
            let filled = ring.fill_from_reader(&mut reader, &budget).unwrap();
            assert_eq!(filled, MIN_HEADER_RING_BYTES);
            assert!(ring.is_full());
            assert!(!ring.reached_eof());
            assert_eq!(ring.as_slice(), &payload[..MIN_HEADER_RING_BYTES]);

            let mut tee = MultiSink::new(TeeOptions {
                chunk_bytes: 32 * 1024,
                fanout,
                in_flight_chunks: 2,
                error_policy: TeeErrorPolicy::FailFast,
            });
            // Tap inside header, straddling header boundary, deep in body, and past EOF.
            tee.add_range_tap(ByteRange::new(100, 500).unwrap())
                .unwrap();
            tee.add_range_tap(ByteRange::new(60_000, 16_000).unwrap())
                .unwrap();
            tee.add_range_tap(ByteRange::new(200_000, 40_000).unwrap())
                .unwrap();
            tee.add_range_tap(ByteRange::new(299_500, 1_000).unwrap())
                .unwrap();

            let mut s1 = VecSink::new("primary");
            let mut s2 = WriterSink::new("backup", Vec::<u8>::new());
            let mut s3 = VecSink::with_limit("mirror", payload.len() as u64);
            let mut observed = Vec::new();
            let mut obs = |chunk: &[u8]| -> ImgResult<()> {
                observed.extend_from_slice(chunk);
                Ok(())
            };
            let mut sinks: [&mut dyn ByteSink; 3] = [&mut s1, &mut s2, &mut s3];
            let report = tee
                .pump_reader(
                    Some(&ring),
                    &mut reader,
                    &mut sinks,
                    &budget,
                    Some(&mut obs),
                )
                .unwrap();

            assert_eq!(
                reader.bytes_served,
                payload.len() as u64,
                "zero double read"
            );
            assert_eq!(report.header_bytes_flushed, MIN_HEADER_RING_BYTES as u64);
            assert_eq!(
                report.bytes_read_from_input,
                (payload.len() - MIN_HEADER_RING_BYTES) as u64
            );
            assert_eq!(report.total_bytes, payload.len() as u64);
            assert!(report.sink_errors.is_empty());
            assert_eq!(s1.as_slice(), payload.as_slice());
            assert!(s1.is_finished());
            assert_eq!(s2.into_inner(), payload);
            assert_eq!(s3.as_slice(), payload.as_slice());
            assert!(s3.is_finished());
            assert_eq!(observed, payload);

            assert!(report.range_taps[0].is_complete());
            assert_eq!(report.range_taps[0].bytes, &payload[100..600]);
            assert!(report.range_taps[1].is_complete());
            assert_eq!(report.range_taps[1].bytes, &payload[60_000..76_000]);
            assert!(report.range_taps[2].is_complete());
            assert_eq!(report.range_taps[2].bytes, &payload[200_000..240_000]);
            assert!(!report.range_taps[3].is_complete());
            assert_eq!(report.range_taps[3].bytes, &payload[299_500..]);
        }
    }

    #[test]
    fn header_ring_short_eof_and_source_single_read() {
        let payload = sample_payload(1024);
        let budget = ResourceBudget::default();
        let src = CountingSource {
            inner: MemorySource::from(payload.clone()),
            bytes_read: AtomicU64::new(0),
        };
        let mut ring = HeaderRing::default_prefix().unwrap();
        assert_eq!(ring.fill_from_source(&src, &budget).unwrap(), 1024);
        assert!(ring.reached_eof());
        let mut sink = VecSink::new("only");
        let mut sinks: [&mut dyn ByteSink; 1] = [&mut sink];
        let report = MultiSink::default()
            .pump_source(Some(&ring), &src, &mut sinks, &budget, None)
            .unwrap();
        assert_eq!(report.bytes_read_from_input, 0);
        assert_eq!(report.total_bytes, 1024);
        assert_eq!(src.bytes_read.load(Ordering::Relaxed), 1024);
        assert_eq!(sink.as_slice(), payload.as_slice());

        // PrefixedReader drains prefix then tail.
        let mut small = HeaderRing::new(10).unwrap();
        let mut cur = &payload[..];
        assert_eq!(small.fill_from_reader(&mut cur, &budget).unwrap(), 10);
        let mut out = Vec::new();
        small.chain_reader(&mut cur).read_to_end(&mut out).unwrap();
        assert_eq!(out, payload);
    }

    #[test]
    fn multisink_error_policies_and_budget_enforcement() {
        let payload = sample_payload(4096);
        let budget = ResourceBudget::default();

        for fanout in [TeeFanout::Sequential, TeeFanout::Parallel] {
            // FailFast aborts and surfaces sink error.
            let mut bad = FailingSink {
                label: "bad",
                fail_after: 100,
                written: 0,
                finished: false,
            };
            let mut good = VecSink::new("good");
            let mut sinks: [&mut dyn ByteSink; 2] = [&mut bad, &mut good];
            let tee = MultiSink::new(TeeOptions {
                chunk_bytes: 256,
                fanout,
                in_flight_chunks: 1,
                error_policy: TeeErrorPolicy::FailFast,
            });
            let mut cur = &payload[..];
            let err = tee
                .pump_reader(None, &mut cur, &mut sinks, &budget, None)
                .unwrap_err();
            assert!(matches!(
                err,
                ImgError::IoError {
                    io_kind: IoErrorKind::PermissionDenied,
                    ..
                }
            ));
            assert!(!bad.finished);
            assert!(!good.is_finished());

            // BestEffort finishes healthy sink and records failure.
            let mut bad = FailingSink {
                label: "bad",
                fail_after: 100,
                written: 0,
                finished: false,
            };
            let mut good = VecSink::new("good");
            let mut sinks: [&mut dyn ByteSink; 2] = [&mut bad, &mut good];
            let tee = MultiSink::new(TeeOptions {
                chunk_bytes: 256,
                fanout,
                in_flight_chunks: 2,
                error_policy: TeeErrorPolicy::BestEffort,
            });
            let mut cur = &payload[..];
            let report = tee
                .pump_reader(None, &mut cur, &mut sinks, &budget, None)
                .unwrap();
            assert_eq!(report.sink_errors.len(), 1);
            assert_eq!(report.sink_errors[0].index, 0);
            assert_eq!(report.sink_errors[0].label, "bad");
            assert!(good.is_finished());
            assert_eq!(good.as_slice(), payload.as_slice());
        }

        // max_bytes_read exact boundary succeeds; +1 fails.
        let mut tight = ResourceBudget {
            max_bytes_read: 4096,
            ..ResourceBudget::default()
        };
        let mut cur = &payload[..];
        let mut sink = VecSink::new("ok");
        let mut sinks: [&mut dyn ByteSink; 1] = [&mut sink];
        MultiSink::default()
            .pump_reader(None, &mut cur, &mut sinks, &tight, None)
            .unwrap();
        tight.max_bytes_read = 4095;
        let mut cur = &payload[..];
        let mut sink = VecSink::new("over");
        let mut sinks: [&mut dyn ByteSink; 1] = [&mut sink];
        let err = MultiSink::default()
            .pump_reader(None, &mut cur, &mut sinks, &tight, None)
            .unwrap_err();
        assert_eq!(err.kind(), Some(BudgetKind::BytesRead));
        assert!(!sink.is_finished());

        // Truncated HeaderRing cannot be flushed losslessly.
        let mut ring = HeaderRing::new(8).unwrap();
        assert_eq!(ring.push(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 8);
        assert!(ring.is_truncated());
        assert_eq!(ring.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut cur = &[][..];
        let mut sinks: [&mut dyn ByteSink; 0] = [];
        assert!(
            MultiSink::default()
                .pump_reader(Some(&ring), &mut cur, &mut sinks, &budget, None)
                .is_err()
        );

        // Oversized range tap rejected against budget before reading.
        let tap_budget = ResourceBudget {
            max_chunk_bytes: 512,
            ..ResourceBudget::default()
        };
        let mut tee = MultiSink::new(TeeOptions {
            chunk_bytes: 256,
            ..TeeOptions::default()
        });
        tee.add_range_tap(ByteRange::new(0, 1024).unwrap()).unwrap();
        let mut cur = &payload[..];
        let err = tee
            .pump_reader(None, &mut cur, &mut sinks, &tap_budget, None)
            .unwrap_err();
        assert_eq!(err.kind(), Some(BudgetKind::ChunkBytes));

        // Parallel fan-out budgets `in_flight_chunks + 3` live chunk slots.
        let par_opts = TeeOptions {
            chunk_bytes: 256,
            fanout: TeeFanout::Parallel,
            in_flight_chunks: 2,
            error_policy: TeeErrorPolicy::FailFast,
        };
        let four_slots = ResourceBudget {
            max_live_bytes: 256 * 4,
            ..ResourceBudget::default()
        };
        assert_eq!(
            par_opts.validate(&four_slots).unwrap_err().kind(),
            Some(BudgetKind::LiveBytes)
        );
        let five_slots = ResourceBudget {
            max_live_bytes: 256 * 5,
            ..ResourceBudget::default()
        };
        assert!(par_opts.validate(&five_slots).is_ok());
    }
}
