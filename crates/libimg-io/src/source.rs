use std::io::Read;
use std::sync::{Arc, Mutex};

use libimg_core::{BudgetKind, ImgError, ImgResult, IoErrorKind, ResourceBudget};

use crate::coalesce::{ByteRange, RangeCoalescer, read_vectored_coalesced};
use crate::meter::IoMeter;

/// Positional random-access or streaming byte source shared across codecs and containers.
pub trait ByteSource: Send + Sync {
    /// Total byte length if known ahead of time (`None` for unbounded streams).
    fn len(&self) -> Option<u64>;

    /// Whether `len()` is known to be `0`.
    fn is_empty(&self) -> Option<bool> {
        self.len().map(|n| n == 0)
    }

    /// Whether arbitrary backward/random positional `read_at` seeks are supported.
    fn is_seekable(&self) -> bool;

    /// Current stream cursor position for non-seekable sequential sources (`None` if stateless).
    fn stream_position(&self) -> Option<u64> {
        None
    }

    /// Zero-copy fast path when the entire payload resides in contiguous memory.
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    /// Read up to `dst.len()` bytes starting at `offset`, returning the number of bytes read.
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize>;

    /// Read exactly `dst.len()` bytes starting at `offset`, retrying `EINTR` and failing on EOF.
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<()> {
        let mut filled = 0usize;
        while filled < dst.len() {
            let cur_offset = offset.checked_add(filled as u64).ok_or_else(|| {
                ImgError::overflow("read_exact_at_offset", Some(offset), Some(filled as u64))
            })?;
            match self.read_at(cur_offset, &mut dst[filled..]) {
                Ok(0) => {
                    return Err(ImgError::IoError {
                        io_kind: IoErrorKind::UnexpectedEof,
                        message: format!(
                            "unexpected EOF at offset {cur_offset} (needed {} more bytes)",
                            dst.len() - filled
                        ),
                        offset: Some(cur_offset),
                    });
                }
                Ok(n) => filled += n,
                Err(ImgError::IoError {
                    io_kind: IoErrorKind::Interrupted,
                    ..
                }) => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Read multiple disjoint or adjacent byte ranges, coalescing per `coalescer`.
    fn read_vectored(
        &self,
        ranges: &[ByteRange],
        coalescer: &RangeCoalescer,
    ) -> ImgResult<Vec<Vec<u8>>>
    where
        Self: Sized,
    {
        read_vectored_coalesced(self, ranges, coalescer, None, None)
    }

    /// Read up to `len` trailing bytes from the end of a seekable source with known length.
    fn read_suffix(&self, len: u64) -> ImgResult<Vec<u8>> {
        let total = self.len().ok_or_else(|| ImgError::IoError {
            io_kind: IoErrorKind::NonSeekable,
            message: "cannot read_suffix from source with unknown length".to_owned(),
            offset: None,
        })?;
        let to_read = len.min(total);
        let buf_len = usize::try_from(to_read)
            .map_err(|_| ImgError::overflow("read_suffix_len", Some(to_read), None))?;
        let start = total - to_read;
        let mut buf = vec![0u8; buf_len];
        self.read_exact_at(start, &mut buf)?;
        Ok(buf)
    }
}

/// Owned in-memory [`ByteSource`].
#[derive(Debug, Clone)]
pub struct MemorySource {
    data: Arc<[u8]>,
}

impl MemorySource {
    pub fn new(data: impl Into<Arc<[u8]>>) -> Self {
        Self { data: data.into() }
    }
}

impl From<Vec<u8>> for MemorySource {
    fn from(v: Vec<u8>) -> Self {
        Self { data: Arc::from(v) }
    }
}

impl From<Arc<[u8]>> for MemorySource {
    fn from(data: Arc<[u8]>) -> Self {
        Self { data }
    }
}

impl ByteSource for MemorySource {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(&self.data)
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        read_slice_at(&self.data, offset, dst)
    }
}

/// Borrowed byte-slice [`ByteSource`].
#[derive(Debug, Clone, Copy)]
pub struct SliceSource<'a> {
    data: &'a [u8],
}

impl<'a> SliceSource<'a> {
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data }
    }
}

impl ByteSource for SliceSource<'_> {
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(self.data)
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        read_slice_at(self.data, offset, dst)
    }
}

fn read_slice_at(data: &[u8], offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    let Ok(start) = usize::try_from(offset) else {
        return Ok(0);
    };
    if start >= data.len() {
        return Ok(0);
    }
    let available = &data[start..];
    let n = available.len().min(dst.len());
    dst[..n].copy_from_slice(&available[..n]);
    Ok(n)
}

#[derive(Debug)]
struct StreamInner<R> {
    reader: R,
    pos: u64,
}

/// Non-seekable sequential Tier-C wrapper over any `std::io::Read + Send`.
///
/// Forward gaps are skipped cleanly; backward seeks fail immediately with
/// [`IoErrorKind::NonSeekable`].
#[derive(Debug)]
pub struct StreamSource<R> {
    inner: Mutex<StreamInner<R>>,
    known_len: Option<u64>,
}

impl<R: Read + Send> StreamSource<R> {
    pub fn new(reader: R) -> Self {
        Self {
            inner: Mutex::new(StreamInner { reader, pos: 0 }),
            known_len: None,
        }
    }

    pub fn with_len(reader: R, len: u64) -> Self {
        Self {
            inner: Mutex::new(StreamInner { reader, pos: 0 }),
            known_len: Some(len),
        }
    }

    /// Current byte position consumed from the underlying reader.
    pub fn position(&self) -> u64 {
        self.inner
            .lock()
            .map(|guard| guard.pos)
            .unwrap_or_else(|poisoned| poisoned.into_inner().pos)
    }
}

impl<R: Read + Send> ByteSource for StreamSource<R> {
    fn len(&self) -> Option<u64> {
        self.known_len
    }

    fn is_seekable(&self) -> bool {
        false
    }

    fn stream_position(&self) -> Option<u64> {
        Some(self.position())
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let mut state = self.inner.lock().map_err(|_| ImgError::IoError {
            io_kind: IoErrorKind::Other,
            message: "stream source mutex poisoned".to_owned(),
            offset: Some(offset),
        })?;

        if offset < state.pos {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::NonSeekable,
                message: format!(
                    "cannot seek backward from {} to {offset} on non-seekable StreamSource",
                    state.pos
                ),
                offset: Some(offset),
            });
        }

        if offset > state.pos {
            let mut to_skip = offset - state.pos;
            let mut discard = [0u8; 8192];
            while to_skip > 0 {
                let chunk = to_skip.min(discard.len() as u64) as usize;
                match state.reader.read(&mut discard[..chunk]) {
                    Ok(0) => return Ok(0),
                    Ok(n) => {
                        state.pos = state.pos.saturating_add(n as u64);
                        to_skip -= n as u64;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }

        if dst.is_empty() {
            return Ok(0);
        }

        loop {
            match state.reader.read(dst) {
                Ok(n) => {
                    state.pos = state.pos.saturating_add(n as u64);
                    return Ok(n);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}

/// Native filesystem positional reader (`#![forbid(unsafe_code)]`, Unix `pread`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct FileSource {
    #[cfg(unix)]
    file: std::fs::File,
    #[cfg(not(unix))]
    file: Mutex<std::fs::File>,
    len: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileSource {
    /// Open a file path read-only and capture its byte length.
    pub fn open(path: impl AsRef<std::path::Path>) -> ImgResult<Self> {
        let file = std::fs::File::open(path)?;
        Self::from_file(file)
    }

    /// Wrap an already-opened [`std::fs::File`].
    pub fn from_file(file: std::fs::File) -> ImgResult<Self> {
        let len = file.metadata()?.len();
        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            len,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteSource for FileSource {
    fn len(&self) -> Option<u64> {
        Some(self.len)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            loop {
                match self.file.read_at(dst, offset) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
        #[cfg(not(unix))]
        {
            use std::io::Seek;
            let mut f = self.file.lock().map_err(|_| ImgError::IoError {
                io_kind: IoErrorKind::Other,
                message: "file source mutex poisoned".to_owned(),
                offset: Some(offset),
            })?;
            f.seek(std::io::SeekFrom::Start(offset))?;
            loop {
                match f.read(dst) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
    }
}

/// [`ByteSource`] decorator that enforces optional [`ResourceBudget`] read/request limits and
/// records all transport activity into an [`IoMeter`].
#[derive(Debug)]
pub struct MeteredSource<S> {
    inner: S,
    meter: IoMeter,
    budget: Option<ResourceBudget>,
}

impl<S: ByteSource> MeteredSource<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            meter: IoMeter::new(),
            budget: None,
        }
    }

    pub fn with_budget(inner: S, budget: ResourceBudget) -> Self {
        Self {
            inner,
            meter: IoMeter::new(),
            budget: Some(budget),
        }
    }

    pub fn meter(&self) -> &IoMeter {
        &self.meter
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Perform a coalesced vectored read while recording spans, gap waste, and budget checks.
    pub fn read_vectored_coalesced(
        &self,
        ranges: &[ByteRange],
        coalescer: &RangeCoalescer,
    ) -> ImgResult<Vec<Vec<u8>>> {
        read_vectored_coalesced(
            &self.inner,
            ranges,
            coalescer,
            Some(&self.meter),
            self.budget.as_ref(),
        )
    }
}

impl<S: ByteSource> ByteSource for MeteredSource<S> {
    fn len(&self) -> Option<u64> {
        self.inner.len()
    }

    fn is_seekable(&self) -> bool {
        self.inner.is_seekable()
    }

    fn stream_position(&self) -> Option<u64> {
        self.inner.stream_position()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let prev_pos = if !self.inner.is_seekable() {
            self.inner.stream_position()
        } else {
            None
        };

        // Fail fast on backward seeks for non-seekable streams before budget accounting.
        if let Some(p0) = prev_pos
            && offset < p0
        {
            return self.inner.read_at(offset, dst);
        }

        let skip = prev_pos.map_or(0, |p0| offset.saturating_sub(p0));

        let slice_len = if let Some(ref b) = self.budget {
            let next_req = self.meter.range_requests().saturating_add(1);
            b.check_range_requests(next_req)?;

            let used = self.meter.bytes_read();
            let remaining = b.max_bytes_read.saturating_sub(used);
            if skip > remaining {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::BytesRead,
                    b.max_bytes_read,
                    used.saturating_add(skip),
                ));
            }
            let rem_after_skip = remaining - skip;
            if !dst.is_empty() && rem_after_skip == 0 {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::BytesRead,
                    b.max_bytes_read,
                    used.saturating_add(skip).saturating_add(1),
                ));
            }
            dst.len()
                .min(usize::try_from(rem_after_skip).unwrap_or(usize::MAX))
        } else {
            dst.len()
        };

        let n = self.inner.read_at(offset, &mut dst[..slice_len])?;
        if let Some(p0) = prev_pos {
            let p1 = self
                .inner
                .stream_position()
                .unwrap_or_else(|| offset.saturating_add(n as u64));
            self.meter.record_read(p0, p1.saturating_sub(p0));
        } else {
            self.meter.record_read(offset, n as u64);
        }
        Ok(n)
    }

    fn read_vectored(
        &self,
        ranges: &[ByteRange],
        coalescer: &RangeCoalescer,
    ) -> ImgResult<Vec<Vec<u8>>>
    where
        Self: Sized,
    {
        self.read_vectored_coalesced(ranges, coalescer)
    }
}
