#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
use std::io::BufRead;
#[cfg(any(feature = "png", feature = "pnm", feature = "qoi"))]
use std::io::BufWriter;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(any(feature = "png", feature = "pnm"))]
use libimg_core::BitDepth;
#[cfg(any(feature = "png", feature = "pnm", feature = "qoi"))]
use libimg_core::ColorInfo;
#[cfg(any(feature = "png", feature = "pnm", feature = "qoi"))]
use libimg_core::PixelFormat;
#[cfg(any(feature = "png", feature = "pnm", feature = "qoi", feature = "tiff"))]
use libimg_core::SeekTier;
#[cfg(feature = "png")]
use libimg_core::{AlphaMode, Cicp};
use libimg_core::{
    BudgetKind, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError, ImgResult, ResourceBudget,
    SampleType,
};
#[cfg(feature = "qoi")]
use libimg_core::{Primaries, TransferFn};

use crate::{CodecFormat, preflight};

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
const STREAM_BUF_CAP: usize = 64 * 1024;

/// Shared atomic byte counter + budget cap for streaming readers.
#[derive(Debug, Clone)]
struct ReadCounter {
    bytes_read: Arc<AtomicU64>,
    exceeded: Arc<AtomicBool>,
    max_bytes_read: u64,
}

impl ReadCounter {
    fn new(initial: u64, max_bytes_read: u64) -> Self {
        Self {
            bytes_read: Arc::new(AtomicU64::new(initial)),
            exceeded: Arc::new(AtomicBool::new(false)),
            max_bytes_read,
        }
    }

    #[inline]
    fn get(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    #[inline]
    #[cfg(any(feature = "png", feature = "tiff"))]
    fn is_exceeded(&self) -> bool {
        self.exceeded.load(Ordering::Relaxed)
    }

    fn record(&self, n: usize) -> ImgResult<()> {
        let add = u64::try_from(n).unwrap_or(u64::MAX);
        let prev = self.bytes_read.fetch_add(add, Ordering::Relaxed);
        let next = prev.saturating_add(add);
        if next > self.max_bytes_read {
            self.exceeded.store(true, Ordering::Relaxed);
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::BytesRead,
                self.max_bytes_read,
                next,
                next,
                "streaming reader exceeded budget.max_bytes_read",
            ));
        }
        Ok(())
    }
}

/// [`Read`] adapter enforcing [`ResourceBudget::max_bytes_read`] incrementally.
pub struct BudgetedRead<R> {
    inner: R,
    counter: ReadCounter,
    pending_budget_err: Option<ImgError>,
}

impl<R: Read> BudgetedRead<R> {
    pub fn new(inner: R, max_bytes_read: u64) -> Self {
        Self {
            inner,
            counter: ReadCounter::new(0, max_bytes_read),
            pending_budget_err: None,
        }
    }

    #[cfg(any(
        feature = "png",
        feature = "pnm",
        feature = "qoi",
        feature = "farbfeld"
    ))]
    fn with_initial(inner: R, initial_bytes: u64, max_bytes_read: u64) -> Self {
        Self {
            inner,
            counter: ReadCounter::new(initial_bytes, max_bytes_read),
            pending_budget_err: None,
        }
    }

    /// Total bytes read from the underlying stream so far.
    #[inline]
    pub fn bytes_read(&self) -> u64 {
        self.counter.get()
    }

    #[inline]
    #[cfg(any(feature = "png", feature = "tiff"))]
    fn counter(&self) -> ReadCounter {
        self.counter.clone()
    }

    /// Extract any budget error encountered inside [`Read::read`].
    pub fn take_budget_error(&mut self) -> Option<ImgError> {
        self.pending_budget_err.take()
    }
}

impl<R: Read> Read for BudgetedRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(ref err) = self.pending_budget_err {
            return Err(io::Error::other(err.to_string()));
        }
        let remaining = self
            .counter
            .max_bytes_read
            .saturating_sub(self.counter.get());
        let cap = usize::try_from(remaining.saturating_add(1))
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let n = self.inner.read(&mut buf[..cap])?;
        if let Err(budget_err) = self.counter.record(n) {
            let msg = budget_err.to_string();
            self.pending_budget_err = Some(budget_err);
            return Err(io::Error::other(msg));
        }
        Ok(n)
    }
}

impl<R: Read + Seek> Seek for BudgetedRead<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Chains an in-memory leading header prefix (<= 64 KiB) with the remaining `R: Read` stream.
#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
struct PrefixAndRest<R> {
    prefix: Vec<u8>,
    pos: usize,
    rest: R,
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
impl<R: Read> PrefixAndRest<R> {
    fn new(prefix: Vec<u8>, start_pos: usize, rest: R) -> Self {
        Self {
            prefix,
            pos: start_pos,
            rest,
        }
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
impl<R: Read> Read for PrefixAndRest<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.prefix.len() {
            let avail = &self.prefix[self.pos..];
            let n = avail.len().min(buf.len());
            buf[..n].copy_from_slice(&avail[..n]);
            self.pos += n;
            if self.pos >= self.prefix.len() {
                self.prefix = Vec::new();
            }
            return Ok(n);
        }
        self.rest.read(buf)
    }
}

/// Bounded [`BufRead`] + non-backward [`Seek`] wrapper over [`BudgetedRead`] for streaming codecs.
#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
struct BudgetedBufRead<R> {
    inner: BudgetedRead<PrefixAndRest<R>>,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
    delivered: u64,
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
impl<R: Read> BudgetedBufRead<R> {
    fn new(inner: BudgetedRead<PrefixAndRest<R>>, buf_cap: usize) -> Self {
        let cap = buf_cap.clamp(4096, STREAM_BUF_CAP);
        Self {
            inner,
            buf: vec![0u8; cap],
            pos: 0,
            filled: 0,
            delivered: 0,
        }
    }

    #[inline]
    #[cfg(feature = "png")]
    fn counter(&self) -> ReadCounter {
        self.inner.counter()
    }

    #[inline]
    #[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
    fn bytes_read(&self) -> u64 {
        self.inner.bytes_read()
    }

    #[inline]
    #[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
    fn read_u8_opt(&mut self) -> ImgResult<Option<u8>> {
        let avail = self.fill_buf_img()?;
        if avail.is_empty() {
            return Ok(None);
        }
        let b = avail[0];
        self.consume(1);
        Ok(Some(b))
    }

    #[inline]
    #[cfg(feature = "qoi")]
    fn read_u8_req(&mut self) -> ImgResult<u8> {
        self.read_u8_opt()?
            .ok_or_else(|| ImgError::malformed("unexpected EOF in stream", Some(self.bytes_read())))
    }

    #[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
    fn fill_buf_img(&mut self) -> ImgResult<&[u8]> {
        if self.pos >= self.filled {
            self.pos = 0;
            self.filled = 0;
            loop {
                match self.inner.read(&mut self.buf) {
                    Ok(n) => {
                        self.filled = n;
                        break;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        if let Some(budget_err) = self.inner.take_budget_error() {
                            return Err(budget_err);
                        }
                        return Err(err.into());
                    }
                }
            }
        }
        Ok(&self.buf[self.pos..self.filled])
    }

    #[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
    fn read_exact_img(&mut self, mut dst: &mut [u8]) -> ImgResult<()> {
        while !dst.is_empty() {
            let avail = self.fill_buf_img()?;
            if avail.is_empty() {
                return Err(ImgError::malformed(
                    "unexpected EOF in stream",
                    Some(self.bytes_read()),
                ));
            }
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.consume(n);
            dst = &mut dst[n..];
        }
        Ok(())
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
impl<R: Read> Read for BudgetedBufRead<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.filled {
            let avail = &self.buf[self.pos..self.filled];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n;
            self.delivered = self.delivered.saturating_add(n as u64);
            return Ok(n);
        }
        if dst.len() >= self.buf.len() {
            let n = self.inner.read(dst)?;
            self.delivered = self.delivered.saturating_add(n as u64);
            return Ok(n);
        }
        let avail = self.fill_buf()?;
        let n = avail.len().min(dst.len());
        dst[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
impl<R: Read> BufRead for BudgetedBufRead<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.pos >= self.filled {
            self.pos = 0;
            self.filled = 0;
            loop {
                match self.inner.read(&mut self.buf) {
                    Ok(n) => {
                        self.filled = n;
                        break;
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(&self.buf[self.pos..self.filled])
    }

    fn consume(&mut self, amt: usize) {
        let step = amt.min(self.filled.saturating_sub(self.pos));
        self.pos += step;
        self.delivered = self.delivered.saturating_add(step as u64);
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
impl<R: Read> Seek for BudgetedBufRead<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match pos {
            SeekFrom::Current(0) => Ok(self.delivered),
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "streaming reader does not support seeking",
            )),
        }
    }
}

fn header_only_budget(budget: &ResourceBudget) -> ResourceBudget {
    let mut b = budget.clone();
    b.max_live_bytes = u64::MAX;
    b.max_total_bytes = u64::MAX;
    b
}

fn read_preflight_window<R: Read>(
    reader: &mut R,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<u8>, bool, preflight::PreflightReport)> {
    budget.validate()?;
    let cap = usize::try_from(
        budget
            .max_bytes_read
            .min(preflight::PREFLIGHT_HEADER_WINDOW as u64),
    )
    .unwrap_or(preflight::PREFLIGHT_HEADER_WINDOW);

    let mut head = Vec::with_capacity(cap.min(4096));
    let mut chunk = [0u8; 4096];
    while head.len() < cap {
        let want = (cap - head.len()).min(chunk.len());
        match reader.read(&mut chunk[..want]) {
            Ok(0) => break,
            Ok(n) => {
                budget.check_alloc_bytes((head.len() + n) as u64)?;
                head.extend_from_slice(&chunk[..n]);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    let filled = head.len();

    if filled == 0 {
        return Err(ImgError::malformed("empty input stream", Some(0)));
    }

    let mut is_complete = filled < cap;
    if !is_complete && (filled as u64) >= budget.max_bytes_read {
        let mut probe = [0u8; 1];
        loop {
            match reader.read(&mut probe) {
                Ok(0) => {
                    is_complete = true;
                    break;
                }
                Ok(_) => {
                    return Err(ImgError::budget_exceeded_at(
                        BudgetKind::BytesRead,
                        budget.max_bytes_read,
                        budget.max_bytes_read.saturating_add(1),
                        budget.max_bytes_read.saturating_add(1),
                        "stream exceeded budget.max_bytes_read during preflight",
                    ));
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.into()),
            }
        }
    }

    let header_budget = header_only_budget(budget);
    let report = preflight::check_container_prefix_preflight(&head, is_complete, &header_budget)?;
    Ok((head, is_complete, report))
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
#[inline]
fn stream_buf_cap_for_budget(budget: &ResourceBudget) -> usize {
    if budget.max_live_bytes <= (STREAM_BUF_CAP as u64) * 2 {
        4096
    } else {
        STREAM_BUF_CAP
    }
}

/// Incremental row/scanline decoder interface for bounded-memory streaming.
pub trait RowDecoder {
    fn spec(&self) -> &ImageSpec;
    fn capabilities(&self) -> &DecodeCapabilities;
    fn bytes_read(&self) -> u64;
    /// Read the next decoded scanline into `dst` (`dst.len() == spec().row_bytes()`).
    /// Returns `Ok(false)` only after all `height` rows have been read cleanly.
    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool>;
    /// Verify end-of-stream integrity (e.g. QOI padding, PNG IEND/CRC) after reading all rows.
    fn finish(&mut self) -> ImgResult<()>;

    /// Read up to `max_rows` scanlines into `dst`, resizing `dst` to `rows_read * row_bytes`.
    fn read_strip(&mut self, max_rows: u32, dst: &mut Vec<u8>) -> ImgResult<u32> {
        if max_rows == 0 {
            dst.clear();
            return Ok(0);
        }
        let row_bytes = self.spec().row_bytes()?;
        let cap_rows = max_rows as usize;
        let needed = cap_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| ImgError::overflow("stream_strip_bytes", None, None))?;
        if dst.len() < needed {
            dst.resize(needed, 0);
        }
        let mut count = 0u32;
        for row_idx in 0..cap_rows {
            let start = row_idx * row_bytes;
            let end = start + row_bytes;
            if !self.read_next_row(&mut dst[start..end])? {
                break;
            }
            count += 1;
        }
        dst.truncate((count as usize) * row_bytes);
        Ok(count)
    }
}

/// Row-streaming decoder over any `R: Read` (`PNG`, `PNM`/`PAM`, `QOI`, `farbfeld`).
pub enum StreamRowDecoder<R: Read> {
    #[cfg(feature = "png")]
    Png(Box<PngRowDecoder<R>>),
    #[cfg(feature = "pnm")]
    Pnm(Box<PnmRowDecoder<R>>),
    #[cfg(feature = "qoi")]
    Qoi(Box<QoiRowDecoder<R>>),
    #[cfg(feature = "farbfeld")]
    Farbfeld(Box<FarbfeldRowDecoder<R>>),
    #[cfg(not(any(
        feature = "png",
        feature = "pnm",
        feature = "qoi",
        feature = "farbfeld"
    )))]
    #[doc(hidden)]
    _Disabled(std::convert::Infallible, std::marker::PhantomData<R>),
}

impl<R: Read> RowDecoder for StreamRowDecoder<R> {
    fn spec(&self) -> &ImageSpec {
        match self {
            #[cfg(feature = "png")]
            Self::Png(d) => &d.spec,
            #[cfg(feature = "pnm")]
            Self::Pnm(d) => &d.spec,
            #[cfg(feature = "qoi")]
            Self::Qoi(d) => &d.spec,
            #[cfg(feature = "farbfeld")]
            Self::Farbfeld(d) => &d.spec,
            #[cfg(not(any(
                feature = "png",
                feature = "pnm",
                feature = "qoi",
                feature = "farbfeld"
            )))]
            Self::_Disabled(never, _) => match *never {},
        }
    }

    fn capabilities(&self) -> &DecodeCapabilities {
        match self {
            #[cfg(feature = "png")]
            Self::Png(d) => &d.capabilities,
            #[cfg(feature = "pnm")]
            Self::Pnm(d) => &d.capabilities,
            #[cfg(feature = "qoi")]
            Self::Qoi(d) => &d.capabilities,
            #[cfg(feature = "farbfeld")]
            Self::Farbfeld(d) => &d.capabilities,
            #[cfg(not(any(
                feature = "png",
                feature = "pnm",
                feature = "qoi",
                feature = "farbfeld"
            )))]
            Self::_Disabled(never, _) => match *never {},
        }
    }

    fn bytes_read(&self) -> u64 {
        match self {
            #[cfg(feature = "png")]
            Self::Png(d) => d.bytes_read(),
            #[cfg(feature = "pnm")]
            Self::Pnm(d) => d.bytes_read(),
            #[cfg(feature = "qoi")]
            Self::Qoi(d) => d.bytes_read(),
            #[cfg(feature = "farbfeld")]
            Self::Farbfeld(d) => d.bytes_read(),
            #[cfg(not(any(
                feature = "png",
                feature = "pnm",
                feature = "qoi",
                feature = "farbfeld"
            )))]
            Self::_Disabled(never, _) => match *never {},
        }
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        match self {
            #[cfg(feature = "png")]
            Self::Png(d) => d.read_next_row(dst),
            #[cfg(feature = "pnm")]
            Self::Pnm(d) => d.read_next_row(dst),
            #[cfg(feature = "qoi")]
            Self::Qoi(d) => d.read_next_row(dst),
            #[cfg(feature = "farbfeld")]
            Self::Farbfeld(d) => d.read_next_row(dst),
            #[cfg(not(any(
                feature = "png",
                feature = "pnm",
                feature = "qoi",
                feature = "farbfeld"
            )))]
            Self::_Disabled(never, _) => {
                let _ = dst;
                match *never {}
            }
        }
    }

    fn finish(&mut self) -> ImgResult<()> {
        match self {
            #[cfg(feature = "png")]
            Self::Png(d) => d.finish(),
            #[cfg(feature = "pnm")]
            Self::Pnm(d) => d.finish(),
            #[cfg(feature = "qoi")]
            Self::Qoi(d) => d.finish(),
            #[cfg(feature = "farbfeld")]
            Self::Farbfeld(d) => d.finish(),
            #[cfg(not(any(
                feature = "png",
                feature = "pnm",
                feature = "qoi",
                feature = "farbfeld"
            )))]
            Self::_Disabled(never, _) => match *never {},
        }
    }
}

/// Row/strip-streaming decoder over `R: Read + Seek` (`PNG`, `PNM`/`PAM`, `QOI`, strip `TIFF`).
pub enum SeekableStreamRowDecoder<R: Read + Seek> {
    Sequential(Box<StreamRowDecoder<R>>),
    #[cfg(feature = "tiff")]
    Tiff(Box<TiffStripDecoder<R>>),
}

impl<R: Read + Seek> RowDecoder for SeekableStreamRowDecoder<R> {
    fn spec(&self) -> &ImageSpec {
        match self {
            Self::Sequential(d) => d.spec(),
            #[cfg(feature = "tiff")]
            Self::Tiff(d) => &d.spec,
        }
    }

    fn capabilities(&self) -> &DecodeCapabilities {
        match self {
            Self::Sequential(d) => d.capabilities(),
            #[cfg(feature = "tiff")]
            Self::Tiff(d) => &d.capabilities,
        }
    }

    fn bytes_read(&self) -> u64 {
        match self {
            Self::Sequential(d) => d.bytes_read(),
            #[cfg(feature = "tiff")]
            Self::Tiff(d) => d.bytes_read(),
        }
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        match self {
            Self::Sequential(d) => d.read_next_row(dst),
            #[cfg(feature = "tiff")]
            Self::Tiff(d) => d.read_next_row(dst),
        }
    }

    fn finish(&mut self) -> ImgResult<()> {
        match self {
            Self::Sequential(d) => d.finish(),
            #[cfg(feature = "tiff")]
            Self::Tiff(d) => d.finish(),
        }
    }
}

/// Open a bounded-memory row-streaming decoder from any `R: Read`.
///
/// Runs `< 64 KiB` preflight before allocating any row buffer. Supports `PNG`, `PNM`/`PAM`,
/// `QOI`, and `farbfeld`.
pub fn open_stream_decoder<R: Read>(
    mut reader: R,
    budget: &ResourceBudget,
) -> ImgResult<StreamRowDecoder<R>> {
    let (head, is_complete, report) = read_preflight_window(&mut reader, budget)?;
    open_stream_decoder_from_head(head, is_complete, report, reader, budget)
}

fn open_stream_decoder_from_head<R: Read>(
    head: Vec<u8>,
    is_complete: bool,
    report: preflight::PreflightReport,
    reader: R,
    budget: &ResourceBudget,
) -> ImgResult<StreamRowDecoder<R>> {
    #[cfg(not(feature = "png"))]
    let _ = is_complete;
    #[cfg(not(any(
        feature = "png",
        feature = "pnm",
        feature = "qoi",
        feature = "farbfeld"
    )))]
    let _ = (head, reader, budget);

    match report.container {
        #[cfg(feature = "png")]
        preflight::ContainerKind::Png => {
            let dec = PngRowDecoder::from_head(head, is_complete, report, reader, budget)?;
            Ok(StreamRowDecoder::Png(Box::new(dec)))
        }
        #[cfg(feature = "pnm")]
        preflight::ContainerKind::Pnm => {
            let dec = PnmRowDecoder::from_head(head, reader, budget)?;
            Ok(StreamRowDecoder::Pnm(Box::new(dec)))
        }
        #[cfg(feature = "qoi")]
        preflight::ContainerKind::Qoi => {
            let dec = QoiRowDecoder::from_head(head, reader, budget)?;
            Ok(StreamRowDecoder::Qoi(Box::new(dec)))
        }
        #[cfg(feature = "farbfeld")]
        preflight::ContainerKind::Farbfeld => {
            let dec = FarbfeldRowDecoder::from_head(head, reader, budget)?;
            Ok(StreamRowDecoder::Farbfeld(Box::new(dec)))
        }
        preflight::ContainerKind::Tiff => Err(ImgError::unsupported(
            "TIFF strip streaming requires Read + Seek; use open_seekable_stream_decoder",
            Some(0),
        )),
        other => Err(ImgError::unsupported(
            format!("streaming row decode is not supported for container {other:?}"),
            Some(0),
        )),
    }
}

/// Open a bounded-memory row/strip-streaming decoder from any `R: Read + Seek` (`PNG`, `PNM`/`PAM`, `QOI`, strip `TIFF`).
pub fn open_seekable_stream_decoder<R: Read + Seek>(
    mut reader: R,
    budget: &ResourceBudget,
) -> ImgResult<SeekableStreamRowDecoder<R>> {
    let start_pos = reader.stream_position()?;
    let (head, is_complete, report) = read_preflight_window(&mut reader, budget)?;
    if report.container == preflight::ContainerKind::Tiff {
        #[cfg(feature = "tiff")]
        {
            let is_bigtiff = matches!(
                head.get(..4),
                Some([b'I', b'I', 43, 0] | [b'M', b'M', 0, 43])
            );
            reader.seek(SeekFrom::Start(start_pos))?;
            let dec = TiffStripDecoder::new(reader, report.frames, is_bigtiff, budget)?;
            return Ok(SeekableStreamRowDecoder::Tiff(Box::new(dec)));
        }
        #[cfg(not(feature = "tiff"))]
        {
            let _ = start_pos;
            return Err(ImgError::unsupported(
                "TIFF codec feature is disabled",
                Some(0),
            ));
        }
    }
    let seq = open_stream_decoder_from_head(head, is_complete, report, reader, budget)?;
    Ok(SeekableStreamRowDecoder::Sequential(Box::new(seq)))
}

#[cfg(feature = "png")]
pub struct PngRowDecoder<R: Read> {
    reader: png::Reader<BudgetedBufRead<R>>,
    counter: ReadCounter,
    budget: ResourceBudget,
    spec: ImageSpec,
    capabilities: DecodeCapabilities,
    row_bytes: usize,
    rows_read: u32,
    finished: bool,
}

#[cfg(feature = "png")]
impl<R: Read> PngRowDecoder<R> {
    fn from_head(
        head: Vec<u8>,
        is_complete: bool,
        report: preflight::PreflightReport,
        rest: R,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        use png::{
            BitDepth as PngBitDepth, ColorType as PngColorType, Decoder, Limits, Transformations,
        };

        let icc = crate::png_codec::extract_png_iccp_bounded_prefix(&head, is_complete, budget)?;
        let head_exif_prior = icc.as_ref().map_or(0u64, |b| b.len() as u64);
        let (head_orientation, head_exif) = crate::png_codec::extract_png_exif_bounded_prefix(
            &head,
            is_complete,
            head_exif_prior,
            budget,
        )?;

        let max_scanline_bytes = u64::from(report.width.unwrap_or(budget.max_width))
            .saturating_mul(8)
            .saturating_add(64);
        let internal_limit_u64 = report
            .metadata_bytes
            .saturating_add(budget.max_metadata_bytes)
            .saturating_add(max_scanline_bytes)
            .min(budget.max_live_bytes)
            .max(1);
        let internal_limit_bytes = usize::try_from(internal_limit_u64).unwrap_or(usize::MAX);

        let buf_cap = stream_buf_cap_for_budget(budget);
        let prefix_stream = PrefixAndRest::new(head, 0, rest);
        let budgeted = BudgetedRead::with_initial(prefix_stream, 0, budget.max_bytes_read);
        let buf_read = BudgetedBufRead::new(budgeted, buf_cap);
        let counter = buf_read.counter();

        let mut decoder = Decoder::new_with_limits(
            buf_read,
            Limits {
                bytes: internal_limit_bytes,
            },
        );
        decoder.set_transformations(Transformations::EXPAND);
        decoder.set_ignore_text_chunk(true);
        // Only ignore iCCP when already extracted from the leading prefix (avoid double inflation).
        decoder.set_ignore_iccp_chunk(icc.is_some() || is_complete);

        let reader = decoder.read_info().map_err(|err| {
            if counter.is_exceeded() {
                return ImgError::budget_exceeded(
                    BudgetKind::BytesRead,
                    budget.max_bytes_read,
                    counter.get(),
                );
            }
            match err {
                png::DecodingError::LimitsExceeded => ImgError::budget_exceeded(
                    BudgetKind::MetadataBytes,
                    budget.max_metadata_bytes,
                    budget.max_metadata_bytes.saturating_add(1),
                ),
                other => crate::png_codec::map_png_error(other, budget.max_live_bytes),
            }
        })?;

        let (out_color, out_depth) = reader.output_color_type();
        let info = reader.info();
        let width = info.width;
        let height = info.height;
        let interlaced = info.interlaced;
        let frame_count = info
            .animation_control()
            .map_or(1, |ac| ac.num_frames.max(1));

        let layout = match out_color {
            PngColorType::Grayscale => ChannelLayout::Gray,
            PngColorType::GrayscaleAlpha => ChannelLayout::GrayAlpha,
            PngColorType::Rgb => ChannelLayout::Rgb,
            PngColorType::Rgba => ChannelLayout::Rgba,
            PngColorType::Indexed => {
                return Err(ImgError::malformed(
                    "PNG indexed color remained unexpanded",
                    None,
                ));
            }
        };
        let (sample_type, bit_depth) = match out_depth {
            PngBitDepth::Eight => (SampleType::U8, BitDepth::B8),
            PngBitDepth::Sixteen => (SampleType::U16, BitDepth::B16),
            other => {
                return Err(ImgError::unsupported(
                    format!("unexpected expanded PNG bit depth {other:?}"),
                    None,
                ));
            }
        };

        let format = PixelFormat::new(layout, sample_type, bit_depth, false)?;
        let mut spec = ImageSpec::new(width, height, format)?;
        spec.frame_count = frame_count.max(report.frames);

        let alpha = if layout.has_alpha() {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        };
        let mut color = if let Some(cicp) = info.coding_independent_code_points {
            let mapped = Cicp {
                color_primaries: cicp.color_primaries,
                transfer_characteristics: cicp.transfer_function,
                matrix_coefficients: cicp.matrix_coefficients,
                full_range: cicp.is_video_full_range_image,
            };
            ColorInfo::from_cicp(mapped, alpha)
        } else {
            let mut c = ColorInfo::srgb();
            c.alpha = alpha;
            c
        };
        if let Some(icc_bytes) = icc {
            color.icc_profile = Some(Arc::from(icc_bytes));
        } else if let Some(ref icc_bytes) = info.icc_profile {
            budget.check_metadata_bytes(icc_bytes.len() as u64)?;
            budget.check_alloc_bytes(icc_bytes.len() as u64)?;
            color.icc_profile = Some(Arc::from(icc_bytes.as_ref()));
        }
        let icc_len = color.icc_profile.as_ref().map_or(0u64, |b| b.len() as u64);
        spec.color = color;
        if head_exif.is_some() {
            spec.orientation = head_orientation;
            spec.exif = head_exif;
        } else if let Some(ref exif_bytes) = info.exif_metadata {
            let (orientation, exif) = crate::exif::copy_exif_bounded(exif_bytes, icc_len, budget)?;
            spec.orientation = orientation;
            spec.exif = exif;
        }

        budget.check_dimensions(width, height)?;
        budget.check_frames(spec.frame_count)?;
        if interlaced {
            let frame_bytes = spec.buffer_bytes_u64()?;
            budget.check_alloc_bytes(frame_bytes)?;
            return Err(ImgError::unsupported(
                "interlaced PNG requires multi-pass full-frame buffering and is unsupported in bounded-memory streaming",
                None,
            ));
        }

        let row_bytes = spec.row_bytes()?;
        budget.check_alloc_bytes(row_bytes as u64)?;
        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: bit_depth.bits(),
            min_working_set_bytes: row_bytes as u64,
            ..DecodeCapabilities::default()
        };

        Ok(Self {
            reader,
            counter,
            budget: budget.clone(),
            spec,
            capabilities,
            row_bytes,
            rows_read: 0,
            finished: false,
        })
    }

    fn bytes_read(&self) -> u64 {
        self.counter.get()
    }

    fn map_err(&self, err: png::DecodingError) -> ImgError {
        if self.counter.is_exceeded() {
            return ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                self.counter.max_bytes_read,
                self.counter.get(),
            );
        }
        crate::png_codec::map_png_error(err, self.budget.max_live_bytes)
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        if dst.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "PNG streaming row buffer length mismatch",
                None,
                self.row_bytes as u64,
                dst.len() as u64,
            ));
        }
        if self.rows_read >= self.spec.height {
            self.finish()?;
            return Ok(false);
        }
        match self.reader.read_row(dst) {
            Ok(Some(_)) => {
                if self.spec.format.sample_type == SampleType::U16 {
                    for pair in dst.as_chunks_mut::<2>().0 {
                        let val = u16::from_be_bytes([pair[0], pair[1]]);
                        pair.copy_from_slice(&val.to_ne_bytes());
                    }
                }
                self.rows_read += 1;
                let decoded_bytes = u64::from(self.rows_read).saturating_mul(self.row_bytes as u64);
                if decoded_bytes > 64 * 1024 {
                    self.budget
                        .check_decompressed_ratio(self.bytes_read().max(1), decoded_bytes)?;
                }
                Ok(true)
            }
            Ok(None) => {
                if self.rows_read < self.spec.height {
                    self.finished = true;
                    return Err(ImgError::malformed_bounds(
                        "truncated PNG scanline stream",
                        Some(self.bytes_read()),
                        u64::from(self.spec.height),
                        u64::from(self.rows_read),
                    ));
                }
                self.finish()?;
                Ok(false)
            }
            Err(err) => Err(self.map_err(err)),
        }
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.rows_read < self.spec.height {
            return Err(ImgError::malformed_bounds(
                "PNG stream finished before reading all scanlines",
                Some(self.bytes_read()),
                u64::from(self.spec.height),
                u64::from(self.rows_read),
            ));
        }
        if !self.finished {
            let mut empty = [];
            match self.reader.read_row(&mut empty) {
                Ok(None) => {}
                Ok(Some(_)) => {
                    return Err(ImgError::malformed(
                        "unexpected trailing PNG scanline after height",
                        Some(self.bytes_read()),
                    ));
                }
                Err(err) => return Err(self.map_err(err)),
            }
            self.reader.finish().map_err(|err| self.map_err(err))?;
            self.finished = true;
        }
        let decoded_bytes = u64::from(self.rows_read).saturating_mul(self.row_bytes as u64);
        if decoded_bytes > 64 * 1024 {
            self.budget
                .check_decompressed_ratio(self.bytes_read().max(1), decoded_bytes)?;
        }
        Ok(())
    }
}

#[cfg(feature = "pnm")]
pub struct PnmRowDecoder<R: Read> {
    reader: BudgetedBufRead<R>,
    kind: crate::pnm::PnmKind,
    maxval: u32,
    spec: ImageSpec,
    capabilities: DecodeCapabilities,
    row_bytes: usize,
    wire_scratch: Vec<u8>,
    rows_read: u32,
}

#[cfg(feature = "pnm")]
impl<R: Read> PnmRowDecoder<R> {
    fn from_head(head: Vec<u8>, rest: R, budget: &ResourceBudget) -> ImgResult<Self> {
        let info = crate::pnm::parse_pnm_header(&head, budget)?;
        let is_u16 = info.maxval > 255;
        let sample_type = if is_u16 {
            SampleType::U16
        } else {
            SampleType::U8
        };
        let bit_depth = if is_u16 { BitDepth::B16 } else { BitDepth::B8 };
        let format = PixelFormat::new(info.layout, sample_type, bit_depth, false)?;
        let mut spec = ImageSpec::new(info.width, info.height, format)?;
        spec.color = ColorInfo::srgb();

        budget.check_dimensions(spec.width, spec.height)?;
        let row_bytes = spec.row_bytes()?;
        budget.check_alloc_bytes(row_bytes as u64)?;

        let wire_scratch = match info.kind {
            crate::pnm::PnmKind::P4BitmapBinary => vec![0u8; (info.width as usize).div_ceil(8)],
            _ => Vec::new(),
        };

        let initial_bytes = info.data_offset as u64;
        let prefix_stream = PrefixAndRest::new(head, info.data_offset, rest);
        let budgeted =
            BudgetedRead::with_initial(prefix_stream, initial_bytes, budget.max_bytes_read);
        let reader = BudgetedBufRead::new(budgeted, stream_buf_cap_for_budget(budget));

        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: bit_depth.bits(),
            min_working_set_bytes: row_bytes as u64,
            ..DecodeCapabilities::default()
        };

        Ok(Self {
            reader,
            kind: info.kind,
            maxval: info.maxval,
            spec,
            capabilities,
            row_bytes,
            wire_scratch,
            rows_read: 0,
        })
    }

    fn bytes_read(&self) -> u64 {
        self.reader.bytes_read()
    }

    fn peek_skip_ws_and_comments(&mut self) -> ImgResult<Option<u8>> {
        loop {
            let avail = self.reader.fill_buf_img()?;
            if avail.is_empty() {
                return Ok(None);
            }
            let b = avail[0];
            if b.is_ascii_whitespace() {
                self.reader.consume(1);
                continue;
            }
            if b == b'#' {
                self.reader.consume(1);
                while let Some(c) = self.reader.read_u8_opt()? {
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                }
                continue;
            }
            return Ok(Some(b));
        }
    }

    fn read_ascii_u32(&mut self) -> ImgResult<u32> {
        let _ = self.peek_skip_ws_and_comments()?.ok_or_else(|| {
            ImgError::malformed("truncated PNM ASCII raster", Some(self.bytes_read()))
        })?;
        let mut digits = 0usize;
        let mut val: u32 = 0;
        loop {
            let avail = self.reader.fill_buf_img()?;
            if avail.is_empty() {
                break;
            }
            let b = avail[0];
            if !b.is_ascii_digit() {
                if digits == 0 {
                    return Err(ImgError::malformed(
                        format!("unexpected byte 0x{b:02X} in PNM ASCII raster"),
                        Some(self.bytes_read()),
                    ));
                }
                break;
            }
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add(u32::from(b - b'0')))
                .ok_or_else(|| {
                    ImgError::malformed("overflow in PNM ASCII sample", Some(self.bytes_read()))
                })?;
            digits += 1;
            self.reader.consume(1);
        }
        if val > self.maxval {
            return Err(ImgError::malformed_bounds(
                "PNM ASCII sample exceeds maxval",
                Some(self.bytes_read()),
                u64::from(self.maxval),
                u64::from(val),
            ));
        }
        Ok(val)
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        if dst.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "PNM streaming row buffer length mismatch",
                None,
                self.row_bytes as u64,
                dst.len() as u64,
            ));
        }
        if self.rows_read >= self.spec.height {
            return Ok(false);
        }
        match self.kind {
            crate::pnm::PnmKind::P1BitmapAscii => {
                for px in dst.iter_mut() {
                    let b = self.peek_skip_ws_and_comments()?.ok_or_else(|| {
                        ImgError::malformed(
                            "truncated P1 PBM ASCII raster",
                            Some(self.bytes_read()),
                        )
                    })?;
                    self.reader.consume(1);
                    *px = match b {
                        b'0' => 255u8,
                        b'1' => 0u8,
                        _ => {
                            return Err(ImgError::malformed(
                                format!("unexpected byte 0x{b:02X} in P1 PBM ASCII raster"),
                                Some(self.bytes_read()),
                            ));
                        }
                    };
                }
            }
            crate::pnm::PnmKind::P4BitmapBinary => {
                self.reader.read_exact_img(&mut self.wire_scratch)?;
                for (x, px) in dst.iter_mut().enumerate() {
                    let bit = (self.wire_scratch[x >> 3] >> (7 - (x & 7))) & 1;
                    *px = if bit == 1 { 0 } else { 255 };
                }
            }
            crate::pnm::PnmKind::P2GrayAscii | crate::pnm::PnmKind::P3RgbAscii => {
                let is_u16 = self.spec.format.sample_type == SampleType::U16;
                if is_u16 {
                    for pair in dst.as_chunks_mut::<2>().0 {
                        let v = self.read_ascii_u32()?;
                        let scaled = crate::pnm::scale_pnm_u16(v as u16, self.maxval);
                        pair.copy_from_slice(&scaled.to_ne_bytes());
                    }
                } else {
                    for b in dst.iter_mut() {
                        let v = self.read_ascii_u32()?;
                        *b = crate::pnm::scale_pnm_u8(v, self.maxval);
                    }
                }
            }
            crate::pnm::PnmKind::P5Gray
            | crate::pnm::PnmKind::P6Rgb
            | crate::pnm::PnmKind::P7Pam => {
                self.reader.read_exact_img(dst)?;
                if self.spec.format.sample_type == SampleType::U16 {
                    for pair in dst.as_chunks_mut::<2>().0 {
                        let raw_val = u16::from_be_bytes([pair[0], pair[1]]);
                        let scaled = crate::pnm::scale_pnm_u16(raw_val, self.maxval);
                        pair.copy_from_slice(&scaled.to_ne_bytes());
                    }
                } else if self.maxval != 255 {
                    for b in dst.iter_mut() {
                        *b = crate::pnm::scale_pnm_u8(u32::from(*b), self.maxval);
                    }
                }
            }
        }
        self.rows_read += 1;
        Ok(true)
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.rows_read < self.spec.height {
            return Err(ImgError::malformed_bounds(
                "PNM stream finished before reading all scanlines",
                Some(self.bytes_read()),
                u64::from(self.spec.height),
                u64::from(self.rows_read),
            ));
        }
        Ok(())
    }
}

/// Bounded-memory row-streaming decoder for farbfeld (`RGBA16`) streams.
#[cfg(feature = "farbfeld")]
pub struct FarbfeldRowDecoder<R: Read> {
    reader: BudgetedBufRead<R>,
    spec: ImageSpec,
    capabilities: DecodeCapabilities,
    row_bytes: usize,
    rows_read: u32,
    finished: bool,
}

#[cfg(feature = "farbfeld")]
impl<R: Read> FarbfeldRowDecoder<R> {
    fn from_head(head: Vec<u8>, rest: R, budget: &ResourceBudget) -> ImgResult<Self> {
        let prefix_stream = PrefixAndRest::new(head, 0, rest);
        let budgeted = BudgetedRead::with_initial(prefix_stream, 0, budget.max_bytes_read);
        let mut reader = BudgetedBufRead::new(budgeted, stream_buf_cap_for_budget(budget));

        let mut hdr = [0u8; preflight::FARBFELD_HEADER_BYTES];
        reader.read_exact_img(&mut hdr)?;
        if &hdr[..8] != b"farbfeld" {
            return Err(ImgError::malformed("invalid farbfeld magic", Some(0)));
        }
        budget.check_metadata_bytes(preflight::FARBFELD_HEADER_BYTES as u64)?;
        let width = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let height = u32::from_be_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let pixels = budget.check_dimensions(width, height)?;
        let _ = pixels
            .checked_mul(8)
            .ok_or_else(|| ImgError::overflow("farbfeld_live_bytes", Some(pixels), Some(8)))?;

        let (spec, capabilities) = crate::farbfeld::farbfeld_spec_and_caps(width, height)?;
        let row_bytes = spec.row_bytes()?;
        budget.check_alloc_bytes(row_bytes as u64)?;

        Ok(Self {
            reader,
            spec,
            capabilities,
            row_bytes,
            rows_read: 0,
            finished: false,
        })
    }

    fn bytes_read(&self) -> u64 {
        self.reader.bytes_read()
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        if self.rows_read >= self.spec.height {
            return Ok(false);
        }
        if dst.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "farbfeld row destination buffer length mismatch",
                None,
                self.row_bytes as u64,
                dst.len() as u64,
            ));
        }
        self.reader.read_exact_img(dst)?;
        crate::farbfeld::be_u16_to_ne_in_place(dst);
        self.rows_read += 1;
        Ok(true)
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.finished {
            return Ok(());
        }
        if self.rows_read < self.spec.height {
            return Err(ImgError::malformed_bounds(
                "farbfeld stream finished before reading all scanlines",
                Some(self.bytes_read()),
                u64::from(self.spec.height),
                u64::from(self.rows_read),
            ));
        }
        if self.reader.read_u8_opt()?.is_some() {
            let expected = (self.row_bytes as u64) * u64::from(self.spec.height);
            return Err(ImgError::malformed_bounds(
                "trailing bytes after farbfeld pixel payload",
                Some(preflight::FARBFELD_HEADER_BYTES as u64 + expected),
                expected,
                expected.saturating_add(1),
            ));
        }
        self.finished = true;
        Ok(())
    }
}

#[cfg(feature = "qoi")]
pub struct QoiRowDecoder<R: Read> {
    reader: BudgetedBufRead<R>,
    spec: ImageSpec,
    capabilities: DecodeCapabilities,
    channels: usize,
    row_bytes: usize,
    index: [[u8; 4]; 64],
    px: [u8; 4],
    run: u8,
    rows_read: u32,
    finished: bool,
}

#[cfg(feature = "qoi")]
impl<R: Read> QoiRowDecoder<R> {
    fn from_head(head: Vec<u8>, rest: R, budget: &ResourceBudget) -> ImgResult<Self> {
        if head.len() < 14 {
            return Err(ImgError::malformed("truncated QOI header", Some(0)));
        }
        if &head[0..4] != b"qoif" {
            return Err(ImgError::malformed("invalid QOI magic", Some(0)));
        }
        let width = u32::from_be_bytes([head[4], head[5], head[6], head[7]]);
        let height = u32::from_be_bytes([head[8], head[9], head[10], head[11]]);
        let channels = head[12];
        let colorspace = head[13];

        let format = match channels {
            3 => PixelFormat::RGB8,
            4 => PixelFormat::RGBA8,
            _ => {
                return Err(ImgError::malformed(
                    format!("unsupported QOI channel count {channels}"),
                    Some(12),
                ));
            }
        };
        let mut spec = ImageSpec::new(width, height, format)?;
        spec.color = if colorspace == 1 {
            ColorInfo {
                primaries: Primaries::Srgb,
                transfer: TransferFn::Linear,
                ..ColorInfo::srgb()
            }
        } else {
            ColorInfo::srgb()
        };

        budget.check_dimensions(width, height)?;
        let row_bytes = spec.row_bytes()?;
        budget.check_alloc_bytes(row_bytes as u64)?;

        let prefix_stream = PrefixAndRest::new(head, 14, rest);
        let budgeted = BudgetedRead::with_initial(prefix_stream, 14, budget.max_bytes_read);
        let reader = BudgetedBufRead::new(budgeted, stream_buf_cap_for_budget(budget));

        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 8,
            min_working_set_bytes: row_bytes as u64,
            ..DecodeCapabilities::default()
        };

        Ok(Self {
            reader,
            spec,
            capabilities,
            channels: usize::from(channels),
            row_bytes,
            index: [[0u8; 4]; 64],
            px: [0u8, 0u8, 0u8, 255u8],
            run: 0,
            rows_read: 0,
            finished: false,
        })
    }

    fn bytes_read(&self) -> u64 {
        self.reader.bytes_read()
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        use crate::qoi::{
            QOI_MASK_2, QOI_OP_DIFF, QOI_OP_INDEX, QOI_OP_LUMA, QOI_OP_RGB, QOI_OP_RGBA,
            QOI_OP_RUN, qoi_hash,
        };

        if dst.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "QOI streaming row buffer length mismatch",
                None,
                self.row_bytes as u64,
                dst.len() as u64,
            ));
        }
        if self.rows_read >= self.spec.height {
            self.finish()?;
            return Ok(false);
        }

        let ch = self.channels;
        for pixel_out in dst.chunks_exact_mut(ch) {
            if self.run > 0 {
                self.run -= 1;
            } else {
                let b1 = self.reader.read_u8_req()?;
                if b1 == QOI_OP_RGB {
                    self.px[0] = self.reader.read_u8_req()?;
                    self.px[1] = self.reader.read_u8_req()?;
                    self.px[2] = self.reader.read_u8_req()?;
                } else if b1 == QOI_OP_RGBA {
                    self.px[0] = self.reader.read_u8_req()?;
                    self.px[1] = self.reader.read_u8_req()?;
                    self.px[2] = self.reader.read_u8_req()?;
                    self.px[3] = self.reader.read_u8_req()?;
                } else {
                    match b1 & QOI_MASK_2 {
                        QOI_OP_INDEX => {
                            self.px = self.index[(b1 & 0x3F) as usize];
                        }
                        QOI_OP_DIFF => {
                            self.px[0] =
                                self.px[0].wrapping_add(((b1 >> 4) & 0x03).wrapping_sub(2));
                            self.px[1] =
                                self.px[1].wrapping_add(((b1 >> 2) & 0x03).wrapping_sub(2));
                            self.px[2] = self.px[2].wrapping_add((b1 & 0x03).wrapping_sub(2));
                        }
                        QOI_OP_LUMA => {
                            let b2 = self.reader.read_u8_req()?;
                            let vg = (b1 & 0x3F).wrapping_sub(32);
                            self.px[0] = self.px[0]
                                .wrapping_add(vg)
                                .wrapping_add(((b2 >> 4) & 0x0F).wrapping_sub(8));
                            self.px[1] = self.px[1].wrapping_add(vg);
                            self.px[2] = self.px[2]
                                .wrapping_add(vg)
                                .wrapping_add((b2 & 0x0F).wrapping_sub(8));
                        }
                        QOI_OP_RUN => {
                            let r = b1 & 0x3F;
                            if r > 61 {
                                return Err(ImgError::malformed(
                                    "invalid QOI_OP_RUN count > 62",
                                    Some(self.bytes_read()),
                                ));
                            }
                            self.run = r;
                        }
                        _ => unreachable!(),
                    }
                }
                self.index[qoi_hash(self.px)] = self.px;
            }
            pixel_out.copy_from_slice(&self.px[..ch]);
        }

        self.rows_read += 1;
        Ok(true)
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.rows_read < self.spec.height {
            return Err(ImgError::malformed_bounds(
                "QOI stream finished before reading all scanlines",
                Some(self.bytes_read()),
                u64::from(self.spec.height),
                u64::from(self.rows_read),
            ));
        }
        if !self.finished {
            if self.run != 0 {
                return Err(ImgError::malformed(
                    "overlong final QOI_OP_RUN at end of stream",
                    Some(self.bytes_read()),
                ));
            }
            let mut pad = [0u8; 8];
            self.reader.read_exact_img(&mut pad)?;
            if pad != crate::qoi::QOI_PADDING {
                return Err(ImgError::malformed(
                    "invalid QOI end marker",
                    Some(self.bytes_read()),
                ));
            }
            if self.reader.read_u8_opt()?.is_some() {
                return Err(ImgError::malformed(
                    "trailing bytes after QOI end marker",
                    Some(self.bytes_read()),
                ));
            }
            self.finished = true;
        }
        Ok(())
    }
}

#[cfg(feature = "tiff")]
pub struct TiffStripDecoder<R: Read + Seek> {
    decoder: tiff::decoder::Decoder<BudgetedRead<R>>,
    counter: ReadCounter,
    budget: ResourceBudget,
    spec: ImageSpec,
    capabilities: DecodeCapabilities,
    is_l1: bool,
    is_cmyk: bool,
    has_dng_version: bool,
    has_camera_raw_hint: bool,
    has_more_images: bool,
    strip_count: u32,
    next_strip: u32,
    strip_rows: u32,
    strip_row_idx: u32,
    strip_data: Vec<u8>,
    row_bytes: usize,
    rows_read: u32,
}

#[cfg(feature = "tiff")]
impl<R: Read + Seek> TiffStripDecoder<R> {
    fn map_tiff_or_budget(
        err: tiff::TiffError,
        counter: &ReadCounter,
        budget: &ResourceBudget,
    ) -> ImgError {
        if counter.is_exceeded() {
            return ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                budget.max_bytes_read,
                counter.get(),
            );
        }
        crate::tiff_codec::map_tiff_error(err, budget)
    }

    fn new(
        reader: R,
        report_frames: u32,
        is_bigtiff: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        use tiff::decoder::{ChunkType, Decoder, Limits};
        use tiff::tags::Tag;

        let budgeted = BudgetedRead::new(reader, budget.max_bytes_read);
        let counter = budgeted.counter();
        let mut limits = Limits::default();
        limits.decoding_buffer_size =
            usize::try_from(budget.max_live_bytes.min(budget.max_chunk_bytes))
                .unwrap_or(usize::MAX);
        limits.ifd_value_size =
            usize::try_from(budget.max_metadata_bytes.min(budget.max_live_bytes))
                .unwrap_or(usize::MAX);
        limits.intermediate_buffer_size =
            usize::try_from(budget.max_chunk_bytes.min(budget.max_live_bytes))
                .unwrap_or(usize::MAX);

        let mut decoder = Decoder::new(budgeted)
            .map_err(|e| Self::map_tiff_or_budget(e, &counter, budget))?
            .with_limits(limits);

        // Inspect raw directory entries instead of `tag_iter()`: `tiff-0.11` ignores
        // `Limits::ifd_value_size` and eagerly reads/boxes every tag value (32 B/byte
        // `Vec<Value>` for BYTE/UNDEFINED, strict ASCII validation, and duplicate reads
        // against `BudgetedRead`). Enforce IFD entry, tile-count, and out-of-line
        // metadata budgets here (matching `preflight::scan_single_tiff_ifd`) before
        // `inspect_tiff_page_spec` reads `IccProfile`.
        const TAG_DNG_VERSION: u16 = 50706;
        let inline_cap: u64 = if is_bigtiff { 8 } else { 4 };
        let mut tag_count = 0u32;
        let mut metadata_bytes = 0u64;
        let mut has_dng_version = false;
        let mut has_camera_raw_hint = false;
        for (tag, entry) in decoder.image_ifd().directory().iter() {
            tag_count = tag_count.saturating_add(1);
            budget.check_ifd_entries(tag_count)?;
            let tag_id = tag.to_u16();
            if tag_id == TAG_DNG_VERSION {
                has_dng_version = true;
            }
            if matches!(
                tag_id,
                330 | 0x0093
                    | 0x0096
                    | 0x7000
                    | 0x7010
                    | 0x7038
                    | 0x7310
                    | 0x7313
                    | 0x74C7
                    | 0x74C8
                    | 0x787F
                    | 0xC640
            ) {
                has_camera_raw_hint = true;
            }
            let count = entry.count();
            let is_strip_or_tile_array = preflight::tiff_is_strip_or_tile_array(tag_id);
            if is_strip_or_tile_array {
                budget.check_tile_count(count)?;
            }
            let type_size = preflight::tiff_field_type_size(entry.field_type().to_u16());
            let payload_bytes = count.checked_mul(type_size).ok_or_else(|| {
                ImgError::overflow("tiff_tag_payload_bytes", Some(count), Some(type_size))
            })?;
            if payload_bytes > inline_cap
                && !is_strip_or_tile_array
                && !preflight::tiff_is_subifd_ptr(tag_id)
            {
                budget.check_metadata_bytes(payload_bytes)?;
                metadata_bytes = metadata_bytes.checked_add(payload_bytes).ok_or_else(|| {
                    ImgError::overflow(
                        "tiff_metadata_bytes",
                        Some(metadata_bytes),
                        Some(payload_bytes),
                    )
                })?;
                budget.check_metadata_bytes(metadata_bytes)?;
            }
        }

        let (spec, is_l1, is_cmyk) =
            crate::tiff_codec::inspect_tiff_page_spec(&mut decoder, report_frames, budget)
                .map_err(|e| {
                    if counter.is_exceeded() {
                        ImgError::budget_exceeded(
                            BudgetKind::BytesRead,
                            budget.max_bytes_read,
                            counter.get(),
                        )
                    } else {
                        e
                    }
                })?;
        let has_more_images = decoder.more_images();
        if budget.max_frames < 2 && has_more_images {
            budget.check_frames(2)?;
        }
        if !has_camera_raw_hint
            && let Some(comp) = decoder
                .find_tag_unsigned::<u32>(Tag::Compression)
                .map_err(|e| Self::map_tiff_or_budget(e, &counter, budget))?
            && matches!(comp, 34713 | 32767 | 32766)
        {
            has_camera_raw_hint = true;
        }

        let planar_cfg = decoder
            .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)
            .map_err(|e| Self::map_tiff_or_budget(e, &counter, budget))?;
        match planar_cfg {
            None | Some(1) => {}
            Some(2) => {
                return Err(ImgError::unsupported(
                    "planar TIFF strip streaming is not supported",
                    None,
                ));
            }
            Some(other) => {
                return Err(ImgError::malformed(
                    format!("invalid TIFF PlanarConfiguration {other}"),
                    None,
                ));
            }
        }

        if decoder.get_chunk_type() != ChunkType::Strip {
            return Err(ImgError::unsupported(
                "TIFF strip streaming requires ChunkType::Strip",
                None,
            ));
        }

        let (_cw, ch_dim) = decoder.chunk_dimensions();
        if ch_dim == 0 {
            return Err(ImgError::malformed("TIFF RowsPerStrip must be >= 1", None));
        }
        let eff_rps = ch_dim.min(spec.height.max(1));
        let strip_count = spec.height.div_ceil(eff_rps);
        budget.check_tile_count(u64::from(strip_count))?;

        let row_bytes = spec.row_bytes()?;
        let raw_channels = if is_cmyk {
            4u64
        } else {
            u64::from(spec.format.channel_count())
        };
        let raw_row_bytes = u64::from(spec.width)
            .checked_mul(raw_channels)
            .and_then(|s| s.checked_mul(spec.format.bytes_per_sample() as u64))
            .ok_or_else(|| ImgError::overflow("tiff_raw_row_bytes", None, None))?;
        let est_strip_bytes = u64::from(eff_rps)
            .checked_mul(raw_row_bytes.max(row_bytes as u64))
            .ok_or_else(|| ImgError::overflow("tiff_strip_bytes", None, None))?;
        budget.check_alloc_bytes(est_strip_bytes)?;

        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: !(is_l1 || is_cmyk),
            supports_streaming: true,
            max_bit_depth: spec.format.bit_depth.bits(),
            min_working_set_bytes: est_strip_bytes.max(row_bytes as u64),
            ..DecodeCapabilities::default()
        };

        Ok(Self {
            decoder,
            counter,
            budget: budget.clone(),
            spec,
            capabilities,
            is_l1,
            is_cmyk,
            has_dng_version,
            has_camera_raw_hint,
            has_more_images,
            strip_count,
            next_strip: 0,
            strip_rows: 0,
            strip_row_idx: 0,
            strip_data: Vec::new(),
            row_bytes,
            rows_read: 0,
        })
    }

    /// Returns `true` when IFD0 carries the `DNGVersion` tag (`50706`).
    #[inline]
    pub fn has_dng_version(&self) -> bool {
        self.has_dng_version
    }

    /// Returns `true` when IFD0 carries a `SubIFDs` pointer (`330`), a vendor
    /// camera RAW tag, or a vendor RAW compression code (`34713`/`32767`/`32766`)
    /// that requires full-buffer RAW dispatch.
    #[inline]
    pub fn has_camera_raw_hint(&self) -> bool {
        self.has_camera_raw_hint
    }

    /// Returns `true` when IFD0 chains to another IFD via a non-zero `next_ifd`.
    #[inline]
    pub fn has_more_images(&self) -> bool {
        self.has_more_images
    }

    fn bytes_read(&self) -> u64 {
        self.counter.get()
    }

    fn load_next_strip(&mut self) -> ImgResult<()> {
        if self.next_strip >= self.strip_count {
            return Err(ImgError::malformed(
                "TIFF strip stream ended before image height",
                Some(self.bytes_read()),
            ));
        }
        self.strip_data = Vec::new();
        let strip_idx = self.next_strip;
        let (sw, sh) = self.decoder.chunk_data_dimensions(strip_idx);
        let buf = self
            .decoder
            .read_chunk(strip_idx)
            .map_err(|e| Self::map_tiff_or_budget(e, &self.counter, &self.budget))?;
        self.strip_data = crate::tiff_codec::decode_single_plane_result(
            buf,
            sw.max(self.spec.width),
            sh,
            self.is_l1,
            self.is_cmyk,
        )?;
        self.strip_rows = sh;
        self.strip_row_idx = 0;
        self.next_strip += 1;
        Ok(())
    }

    fn read_next_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        if dst.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "TIFF streaming row buffer length mismatch",
                None,
                self.row_bytes as u64,
                dst.len() as u64,
            ));
        }
        if self.rows_read >= self.spec.height {
            return Ok(false);
        }
        while self.strip_row_idx >= self.strip_rows {
            self.load_next_strip()?;
        }
        let start = (self.strip_row_idx as usize) * self.row_bytes;
        let end = start + self.row_bytes;
        if end > self.strip_data.len() {
            return Err(ImgError::malformed_bounds(
                "TIFF decoded strip shorter than expected row_bytes",
                Some(self.bytes_read()),
                end as u64,
                self.strip_data.len() as u64,
            ));
        }
        dst.copy_from_slice(&self.strip_data[start..end]);
        self.strip_row_idx += 1;
        self.rows_read += 1;
        Ok(true)
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.rows_read < self.spec.height {
            return Err(ImgError::malformed_bounds(
                "TIFF stream finished before reading all scanlines",
                Some(self.bytes_read()),
                u64::from(self.spec.height),
                u64::from(self.rows_read),
            ));
        }
        Ok(())
    }
}

/// Sink interface receiving streamed rows after decoding and pipeline evaluation.
pub trait StreamSink {
    fn begin(&mut self, spec: &ImageSpec, budget: &ResourceBudget) -> ImgResult<()>;
    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()>;
    fn finish(&mut self) -> ImgResult<()>;
}

impl<S: StreamSink + ?Sized> StreamSink for Box<S> {
    fn begin(&mut self, spec: &ImageSpec, budget: &ResourceBudget) -> ImgResult<()> {
        (**self).begin(spec, budget)
    }

    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()> {
        (**self).write_row(y, row_bytes)
    }

    fn finish(&mut self) -> ImgResult<()> {
        (**self).finish()
    }
}

/// Zero-allocation benchmark/verification sink tracking row count, byte count, and FNV-1a checksum.
#[derive(Debug, Clone)]
pub struct NullStreamSink {
    rows_written: u64,
    bytes_written: u64,
    checksum: u64,
    expected_row_bytes: usize,
    expected_height: u32,
}

impl Default for NullStreamSink {
    fn default() -> Self {
        Self::new()
    }
}

impl NullStreamSink {
    pub const fn new() -> Self {
        Self {
            rows_written: 0,
            bytes_written: 0,
            checksum: 0xcbf2_9ce4_8422_2325,
            expected_row_bytes: 0,
            expected_height: 0,
        }
    }

    #[inline]
    pub const fn rows_written(&self) -> u64 {
        self.rows_written
    }

    #[inline]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    #[inline]
    pub const fn checksum(&self) -> u64 {
        self.checksum
    }
}

impl StreamSink for NullStreamSink {
    fn begin(&mut self, spec: &ImageSpec, _budget: &ResourceBudget) -> ImgResult<()> {
        self.rows_written = 0;
        self.bytes_written = 0;
        self.checksum = 0xcbf2_9ce4_8422_2325;
        self.expected_row_bytes = spec.row_bytes()?;
        self.expected_height = spec.height;
        Ok(())
    }

    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()> {
        if u64::from(y) != self.rows_written
            || y >= self.expected_height
            || row_bytes.len() != self.expected_row_bytes
        {
            return Err(ImgError::malformed_bounds(
                "NullStreamSink row length or index mismatch",
                None,
                self.expected_row_bytes as u64,
                row_bytes.len() as u64,
            ));
        }
        self.rows_written += 1;
        self.bytes_written = self.bytes_written.saturating_add(row_bytes.len() as u64);
        for &b in row_bytes {
            self.checksum ^= u64::from(b);
            self.checksum = self.checksum.wrapping_mul(0x0100_0000_01b3);
        }
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.rows_written != u64::from(self.expected_height) {
            return Err(ImgError::malformed_bounds(
                "NullStreamSink finished before receiving all rows",
                None,
                u64::from(self.expected_height),
                self.rows_written,
            ));
        }
        Ok(())
    }
}

/// Thread-safe `'static` in-memory [`Write`] buffer for collecting streaming encoder output.
#[derive(Debug, Clone, Default)]
pub struct SharedBuffer {
    buf: Arc<std::sync::Mutex<Vec<u8>>>,
}

impl SharedBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn take(&self) -> Vec<u8> {
        match self.buf.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        }
    }

    pub fn clone_bytes(&self) -> Vec<u8> {
        match self.buf.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .buf
            .lock()
            .map_err(|_| io::Error::other("SharedBuffer lock poisoned"))?;
        guard.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Error-capturing [`Write`] wrapper so [`png::StreamWriter`] drop-time `IEND` / `BufWriter`
/// flush failures are never swallowed.
#[cfg(feature = "png")]
struct CheckedPngWriter<W: Write + 'static> {
    inner: Arc<std::sync::Mutex<BufWriter<W>>>,
    io_err: Arc<std::sync::Mutex<Option<io::Error>>>,
}

#[cfg(feature = "png")]
impl<W: Write + 'static> CheckedPngWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            inner: Arc::new(std::sync::Mutex::new(BufWriter::with_capacity(
                STREAM_BUF_CAP,
                writer,
            ))),
            io_err: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    fn record_err(&self, err: &io::Error) {
        let mut slot = match self.io_err.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if slot.is_none() {
            *slot = Some(io::Error::new(err.kind(), err.to_string()));
        }
    }
}

#[cfg(feature = "png")]
impl<W: Write + 'static> Clone for CheckedPngWriter<W> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            io_err: Arc::clone(&self.io_err),
        }
    }
}

#[cfg(feature = "png")]
impl<W: Write + 'static> Write for CheckedPngWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("CheckedPngWriter lock poisoned"))?;
        match guard.write(buf) {
            Ok(n) => Ok(n),
            Err(err) => {
                if err.kind() != io::ErrorKind::Interrupted {
                    self.record_err(&err);
                }
                Err(err)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("CheckedPngWriter lock poisoned"))?;
        match guard.flush() {
            Ok(()) => Ok(()),
            Err(err) => {
                self.record_err(&err);
                Err(err)
            }
        }
    }
}

/// Streaming PNG row encoder backed by `png::StreamWriter`.
#[cfg(feature = "png")]
struct PngStreamEncoderState<W: Write + 'static> {
    writer: png::StreamWriter<'static, CheckedPngWriter<W>>,
    checked: CheckedPngWriter<W>,
    spec: ImageSpec,
    row_bytes: usize,
    be_scratch: Vec<u8>,
    rows_written: u32,
}

#[cfg(feature = "png")]
enum PngWriterLifecycle<W: Write + 'static> {
    Pending(Option<W>),
    Active(Box<PngStreamEncoderState<W>>),
    Finished,
}

#[cfg(feature = "png")]
pub struct PngStreamSink<W: Write + 'static> {
    state: PngWriterLifecycle<W>,
}

#[cfg(feature = "png")]
impl<W: Write + 'static> PngStreamSink<W> {
    pub fn new(writer: W) -> Self {
        Self {
            state: PngWriterLifecycle::Pending(Some(writer)),
        }
    }
}

#[cfg(feature = "png")]
impl<W: Write + 'static> StreamSink for PngStreamSink<W> {
    fn begin(&mut self, spec: &ImageSpec, budget: &ResourceBudget) -> ImgResult<()> {
        spec.format.validate()?;
        if spec.format.is_planar || spec.format.sample_type.is_float() {
            return Err(ImgError::unsupported(
                "PNG streaming encoder requires interleaved U8 or U16 pixels",
                None,
            ));
        }
        let color_type = match spec.format.layout {
            ChannelLayout::Gray => png::ColorType::Grayscale,
            ChannelLayout::GrayAlpha => png::ColorType::GrayscaleAlpha,
            ChannelLayout::Rgb => png::ColorType::Rgb,
            ChannelLayout::Rgba => png::ColorType::Rgba,
            other => {
                return Err(ImgError::unsupported(
                    format!("PNG streaming encoder does not support layout {other:?}"),
                    None,
                ));
            }
        };
        let bit_depth = match spec.format.sample_type {
            SampleType::U8 => png::BitDepth::Eight,
            SampleType::U16 => png::BitDepth::Sixteen,
            _ => unreachable!(),
        };

        let raw_w = match &mut self.state {
            PngWriterLifecycle::Pending(slot) => slot.take().ok_or_else(|| {
                ImgError::malformed("PngStreamSink::begin called without pending writer", None)
            })?,
            _ => {
                return Err(ImgError::malformed(
                    "PngStreamSink::begin called more than once",
                    None,
                ));
            }
        };

        let row_bytes = spec.row_bytes()?;
        if spec.format.sample_type == SampleType::U16 {
            budget.check_alloc_bytes(row_bytes as u64)?;
        }

        let checked = CheckedPngWriter::new(raw_w);
        let mut info = png::Info::with_size(spec.width, spec.height);
        info.color_type = color_type;
        info.bit_depth = bit_depth;
        if let Some(ref icc) = spec.color.icc_profile {
            info.icc_profile = Some(std::borrow::Cow::Borrowed(icc.as_ref()));
        }
        let encoder = png::Encoder::with_info(checked.clone(), info)
            .map_err(crate::png_codec::map_png_encode_error)?;
        let mut header_writer = encoder
            .write_header()
            .map_err(crate::png_codec::map_png_encode_error)?;
        if let Some(cicp) = spec.color.cicp {
            header_writer
                .write_chunk(
                    png::chunk::cICP,
                    &[
                        cicp.color_primaries,
                        cicp.transfer_characteristics,
                        cicp.matrix_coefficients,
                        u8::from(cicp.full_range),
                    ],
                )
                .map_err(crate::png_codec::map_png_encode_error)?;
        }
        let stream_writer = header_writer
            .into_stream_writer_with_size(STREAM_BUF_CAP)
            .map_err(crate::png_codec::map_png_encode_error)?;
        let be_scratch = if spec.format.sample_type == SampleType::U16 {
            vec![0u8; row_bytes]
        } else {
            Vec::new()
        };
        self.state = PngWriterLifecycle::Active(Box::new(PngStreamEncoderState {
            writer: stream_writer,
            checked,
            spec: spec.clone(),
            row_bytes,
            be_scratch,
            rows_written: 0,
        }));
        Ok(())
    }

    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()> {
        let state = match &mut self.state {
            PngWriterLifecycle::Active(st) => st,
            _ => {
                return Err(ImgError::malformed(
                    "PngStreamSink::write_row called when sink is not active",
                    None,
                ));
            }
        };
        if y != state.rows_written || y >= state.spec.height || row_bytes.len() != state.row_bytes {
            return Err(ImgError::malformed_bounds(
                "PngStreamSink row index or byte length mismatch",
                None,
                state.row_bytes as u64,
                row_bytes.len() as u64,
            ));
        }
        if state.spec.format.sample_type == SampleType::U16 {
            for (dst_pair, src_pair) in state
                .be_scratch
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(row_bytes.as_chunks::<2>().0)
            {
                let v = u16::from_ne_bytes([src_pair[0], src_pair[1]]);
                dst_pair.copy_from_slice(&v.to_be_bytes());
            }
            state
                .writer
                .write_all(&state.be_scratch)
                .map_err(ImgError::from)?;
        } else {
            state.writer.write_all(row_bytes).map_err(ImgError::from)?;
        }
        state.rows_written += 1;
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        let prev = std::mem::replace(&mut self.state, PngWriterLifecycle::Finished);
        match prev {
            PngWriterLifecycle::Active(st) => {
                if st.rows_written != st.spec.height {
                    return Err(ImgError::malformed_bounds(
                        "PngStreamSink finished before writing all rows",
                        None,
                        u64::from(st.spec.height),
                        u64::from(st.rows_written),
                    ));
                }
                let mut checked = st.checked;
                let finish_res = st.writer.finish();
                let flush_res = checked.flush();
                if let Ok(mut slot) = checked.io_err.lock()
                    && let Some(err) = slot.take()
                {
                    return Err(err.into());
                }
                flush_res?;
                finish_res.map_err(crate::png_codec::map_png_encode_error)?;
                Ok(())
            }
            PngWriterLifecycle::Finished => Ok(()),
            PngWriterLifecycle::Pending(_) => Err(ImgError::malformed(
                "PngStreamSink::finish called before begin",
                None,
            )),
        }
    }
}

/// Streaming `PNM` (`P5`/`P6`) or `PAM` (`P7`) row encoder.
#[cfg(feature = "pnm")]
pub struct PnmStreamSink<W: Write> {
    writer: BufWriter<W>,
    force_pam: bool,
    spec: Option<ImageSpec>,
    row_bytes: usize,
    be_scratch: Vec<u8>,
    rows_written: u32,
    finished: bool,
}

#[cfg(feature = "pnm")]
impl<W: Write> PnmStreamSink<W> {
    pub fn new(writer: W, force_pam: bool) -> Self {
        Self {
            writer: BufWriter::with_capacity(STREAM_BUF_CAP, writer),
            force_pam,
            spec: None,
            row_bytes: 0,
            be_scratch: Vec::new(),
            rows_written: 0,
            finished: false,
        }
    }
}

#[cfg(feature = "pnm")]
impl<W: Write> StreamSink for PnmStreamSink<W> {
    fn begin(&mut self, spec: &ImageSpec, budget: &ResourceBudget) -> ImgResult<()> {
        spec.format.validate()?;
        if spec.format.is_planar || spec.format.sample_type.is_float() {
            return Err(ImgError::unsupported(
                "PNM/PAM streaming encoder requires interleaved U8 or U16 pixels",
                None,
            ));
        }
        let maxval = match spec.format.sample_type {
            SampleType::U8 => 255u32,
            SampleType::U16 => 65_535u32,
            _ => unreachable!(),
        };
        let row_bytes = spec.row_bytes()?;
        if spec.format.sample_type == SampleType::U16 {
            budget.check_alloc_bytes(row_bytes as u64)?;
        }
        let channels = spec.format.channel_count();
        let header = if !self.force_pam
            && matches!(spec.format.layout, ChannelLayout::Gray | ChannelLayout::Rgb)
        {
            let magic = match spec.format.layout {
                ChannelLayout::Gray => "P5",
                ChannelLayout::Rgb => "P6",
                _ => unreachable!(),
            };
            format!("{magic}\n{} {}\n{maxval}\n", spec.width, spec.height)
        } else {
            let tupltype = match spec.format.layout {
                ChannelLayout::Gray => "GRAYSCALE",
                ChannelLayout::GrayAlpha => "GRAYSCALE_ALPHA",
                ChannelLayout::Rgb => "RGB",
                ChannelLayout::Rgba => "RGB_ALPHA",
                _ => "CUSTOM",
            };
            format!(
                "P7\nWIDTH {}\nHEIGHT {}\nDEPTH {channels}\nMAXVAL {maxval}\nTUPLTYPE {tupltype}\nENDHDR\n",
                spec.width, spec.height
            )
        };
        self.writer.write_all(header.as_bytes())?;
        self.row_bytes = row_bytes;
        self.be_scratch = if spec.format.sample_type == SampleType::U16 {
            vec![0u8; self.row_bytes]
        } else {
            Vec::new()
        };
        self.spec = Some(spec.clone());
        self.rows_written = 0;
        self.finished = false;
        Ok(())
    }

    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()> {
        let Some(ref spec) = self.spec else {
            return Err(ImgError::malformed(
                "PnmStreamSink::write_row called before begin",
                None,
            ));
        };
        if y != self.rows_written || y >= spec.height || row_bytes.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "PnmStreamSink row index or byte length mismatch",
                None,
                self.row_bytes as u64,
                row_bytes.len() as u64,
            ));
        }
        if spec.format.sample_type == SampleType::U16 {
            for (dst_pair, src_pair) in self
                .be_scratch
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(row_bytes.as_chunks::<2>().0)
            {
                let v = u16::from_ne_bytes([src_pair[0], src_pair[1]]);
                dst_pair.copy_from_slice(&v.to_be_bytes());
            }
            self.writer.write_all(&self.be_scratch)?;
        } else {
            self.writer.write_all(row_bytes)?;
        }
        self.rows_written += 1;
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.finished {
            return Ok(());
        }
        let Some(ref spec) = self.spec else {
            return Err(ImgError::malformed(
                "PnmStreamSink::finish called before begin",
                None,
            ));
        };
        if self.rows_written != spec.height {
            return Err(ImgError::malformed_bounds(
                "PnmStreamSink finished before writing all rows",
                None,
                u64::from(spec.height),
                u64::from(self.rows_written),
            ));
        }
        self.writer.flush()?;
        self.finished = true;
        Ok(())
    }
}

/// Streaming `QOI` row encoder.
#[cfg(feature = "qoi")]
pub struct QoiStreamSink<W: Write> {
    writer: BufWriter<W>,
    spec: Option<ImageSpec>,
    channels: usize,
    row_bytes: usize,
    index: [[u8; 4]; 64],
    prev: [u8; 4],
    run: u8,
    rows_written: u32,
    row_out: Vec<u8>,
    finished: bool,
}

#[cfg(feature = "qoi")]
impl<W: Write> QoiStreamSink<W> {
    pub fn new(writer: W) -> Self {
        Self {
            writer: BufWriter::with_capacity(STREAM_BUF_CAP, writer),
            spec: None,
            channels: 0,
            row_bytes: 0,
            index: [[0u8; 4]; 64],
            prev: [0u8, 0u8, 0u8, 255u8],
            run: 0,
            rows_written: 0,
            row_out: Vec::new(),
            finished: false,
        }
    }
}

#[cfg(feature = "qoi")]
impl<W: Write> StreamSink for QoiStreamSink<W> {
    fn begin(&mut self, spec: &ImageSpec, budget: &ResourceBudget) -> ImgResult<()> {
        spec.format.validate()?;
        if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
            return Err(ImgError::unsupported(
                "QOI streaming encoder requires interleaved U8 RGB or RGBA",
                None,
            ));
        }
        let ch: usize = match spec.format.layout {
            ChannelLayout::Rgb => 3,
            ChannelLayout::Rgba => 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("QOI only supports RGB and RGBA, got {other:?}"),
                    None,
                ));
            }
        };
        let row_bytes = spec.row_bytes()?;
        budget.check_alloc_bytes(row_bytes as u64)?;
        let colorspace = u8::from(spec.color.transfer == TransferFn::Linear);
        let mut header = [0u8; 14];
        header[0..4].copy_from_slice(b"qoif");
        header[4..8].copy_from_slice(&spec.width.to_be_bytes());
        header[8..12].copy_from_slice(&spec.height.to_be_bytes());
        header[12] = ch as u8;
        header[13] = colorspace;
        self.writer.write_all(&header)?;

        self.channels = ch;
        self.row_bytes = row_bytes;
        self.index = [[0u8; 4]; 64];
        self.prev = [0u8, 0u8, 0u8, 255u8];
        self.run = 0;
        self.rows_written = 0;
        self.row_out.clear();
        self.spec = Some(spec.clone());
        self.finished = false;
        Ok(())
    }

    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()> {
        use crate::qoi::{
            QOI_OP_DIFF, QOI_OP_INDEX, QOI_OP_LUMA, QOI_OP_RGB, QOI_OP_RGBA, QOI_OP_RUN, qoi_hash,
        };

        let Some(ref spec) = self.spec else {
            return Err(ImgError::malformed(
                "QoiStreamSink::write_row called before begin",
                None,
            ));
        };
        if y != self.rows_written || y >= spec.height || row_bytes.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "QoiStreamSink row index or byte length mismatch",
                None,
                self.row_bytes as u64,
                row_bytes.len() as u64,
            ));
        }

        self.row_out.clear();
        let ch = self.channels;
        let last_row = y + 1 == spec.height;
        let row_pixels = row_bytes.len() / ch;
        for (px_idx, chunk) in row_bytes.chunks_exact(ch).enumerate() {
            let px = if ch == 4 {
                [chunk[0], chunk[1], chunk[2], chunk[3]]
            } else {
                [chunk[0], chunk[1], chunk[2], 255]
            };
            let is_very_last_pixel = last_row && (px_idx + 1 == row_pixels);

            if px == self.prev {
                self.run += 1;
                if self.run == 62 || is_very_last_pixel {
                    self.row_out.push(QOI_OP_RUN | (self.run - 1));
                    self.run = 0;
                }
                continue;
            }

            if self.run > 0 {
                self.row_out.push(QOI_OP_RUN | (self.run - 1));
                self.run = 0;
            }

            let hash = qoi_hash(px);
            if self.index[hash] == px {
                self.row_out.push(QOI_OP_INDEX | (hash as u8));
            } else {
                self.index[hash] = px;
                if px[3] == self.prev[3] {
                    let vr = px[0].wrapping_sub(self.prev[0]) as i8;
                    let vg = px[1].wrapping_sub(self.prev[1]) as i8;
                    let vb = px[2].wrapping_sub(self.prev[2]) as i8;
                    let vg_r = vr.wrapping_sub(vg);
                    let vg_b = vb.wrapping_sub(vg);

                    if (-2..=1).contains(&vr) && (-2..=1).contains(&vg) && (-2..=1).contains(&vb) {
                        self.row_out.push(
                            QOI_OP_DIFF
                                | (((vr + 2) as u8) << 4)
                                | (((vg + 2) as u8) << 2)
                                | ((vb + 2) as u8),
                        );
                    } else if (-8..=7).contains(&vg_r)
                        && (-32..=31).contains(&vg)
                        && (-8..=7).contains(&vg_b)
                    {
                        self.row_out.push(QOI_OP_LUMA | ((vg + 32) as u8));
                        self.row_out
                            .push((((vg_r + 8) as u8) << 4) | ((vg_b + 8) as u8));
                    } else {
                        self.row_out.push(QOI_OP_RGB);
                        self.row_out.extend_from_slice(&px[..3]);
                    }
                } else {
                    self.row_out.push(QOI_OP_RGBA);
                    self.row_out.extend_from_slice(&px);
                }
            }
            self.prev = px;
        }
        self.writer.write_all(&self.row_out)?;
        self.rows_written += 1;
        Ok(())
    }

    fn finish(&mut self) -> ImgResult<()> {
        if self.finished {
            return Ok(());
        }
        let Some(ref spec) = self.spec else {
            return Err(ImgError::malformed(
                "QoiStreamSink::finish called before begin",
                None,
            ));
        };
        if self.rows_written != spec.height {
            return Err(ImgError::malformed_bounds(
                "QoiStreamSink finished before writing all rows",
                None,
                u64::from(spec.height),
                u64::from(self.rows_written),
            ));
        }
        if self.run > 0 {
            self.writer
                .write_all(&[crate::qoi::QOI_OP_RUN | (self.run - 1)])?;
            self.run = 0;
        }
        self.writer.write_all(&crate::qoi::QOI_PADDING)?;
        self.writer.flush()?;
        self.finished = true;
        Ok(())
    }
}

/// Format-dispatched streaming row encoder (`PNG`, `PNM`/`PAM`, `QOI`).
pub enum StreamEncoderSink<W: Write + 'static> {
    #[cfg(feature = "png")]
    Png(PngStreamSink<W>),
    #[cfg(feature = "pnm")]
    Pnm(PnmStreamSink<W>),
    #[cfg(feature = "qoi")]
    Qoi(Box<QoiStreamSink<W>>),
    #[cfg(not(any(feature = "png", feature = "pnm", feature = "qoi")))]
    #[doc(hidden)]
    _Disabled(std::convert::Infallible, std::marker::PhantomData<W>),
}

impl<W: Write + 'static> StreamEncoderSink<W> {
    pub fn new(writer: W, format: CodecFormat) -> ImgResult<Self> {
        #[cfg(not(any(feature = "png", feature = "pnm", feature = "qoi")))]
        let _ = writer;

        match format {
            #[cfg(feature = "png")]
            CodecFormat::Png => Ok(Self::Png(PngStreamSink::new(writer))),
            #[cfg(feature = "pnm")]
            CodecFormat::Pnm => Ok(Self::Pnm(PnmStreamSink::new(writer, false))),
            #[cfg(feature = "qoi")]
            CodecFormat::Qoi => Ok(Self::Qoi(Box::new(QoiStreamSink::new(writer)))),
            other => Err(ImgError::unsupported(
                format!(
                    "streaming encode is not supported for format `{}`",
                    other.id()
                ),
                None,
            )),
        }
    }
}

impl<W: Write + 'static> StreamSink for StreamEncoderSink<W> {
    fn begin(&mut self, spec: &ImageSpec, budget: &ResourceBudget) -> ImgResult<()> {
        match self {
            #[cfg(feature = "png")]
            Self::Png(s) => s.begin(spec, budget),
            #[cfg(feature = "pnm")]
            Self::Pnm(s) => s.begin(spec, budget),
            #[cfg(feature = "qoi")]
            Self::Qoi(s) => s.begin(spec, budget),
            #[cfg(not(any(feature = "png", feature = "pnm", feature = "qoi")))]
            Self::_Disabled(never, _) => {
                let _ = (spec, budget);
                match *never {}
            }
        }
    }

    fn write_row(&mut self, y: u32, row_bytes: &[u8]) -> ImgResult<()> {
        match self {
            #[cfg(feature = "png")]
            Self::Png(s) => s.write_row(y, row_bytes),
            #[cfg(feature = "pnm")]
            Self::Pnm(s) => s.write_row(y, row_bytes),
            #[cfg(feature = "qoi")]
            Self::Qoi(s) => s.write_row(y, row_bytes),
            #[cfg(not(any(feature = "png", feature = "pnm", feature = "qoi")))]
            Self::_Disabled(never, _) => {
                let _ = (y, row_bytes);
                match *never {}
            }
        }
    }

    fn finish(&mut self) -> ImgResult<()> {
        match self {
            #[cfg(feature = "png")]
            Self::Png(s) => s.finish(),
            #[cfg(feature = "pnm")]
            Self::Pnm(s) => s.finish(),
            #[cfg(feature = "qoi")]
            Self::Qoi(s) => s.finish(),
            #[cfg(not(any(feature = "png", feature = "pnm", feature = "qoi")))]
            Self::_Disabled(never, _) => match *never {},
        }
    }
}

/// Convert a single encoded/interleaved scanline matching `spec` into `[f32; 4]` RGBA pixels.
pub fn row_bytes_to_rgba_f32(spec: &ImageSpec, row: &[u8], out: &mut [[f32; 4]]) -> ImgResult<()> {
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "row_bytes_to_rgba_f32 requires interleaved pixels",
            None,
        ));
    }
    let expected_row_bytes = spec.row_bytes()?;
    if row.len() != expected_row_bytes {
        return Err(ImgError::malformed_bounds(
            "row_bytes_to_rgba_f32 byte length mismatch",
            None,
            expected_row_bytes as u64,
            row.len() as u64,
        ));
    }
    let expected_px = spec.width as usize;
    if out.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "row_bytes_to_rgba_f32 pixel slice length mismatch",
            None,
            expected_px as u64,
            out.len() as u64,
        ));
    }

    match (spec.format.sample_type, spec.format.layout) {
        (SampleType::U8, ChannelLayout::Gray) => {
            for (dst, &v) in out.iter_mut().zip(row.iter()) {
                let f = f32::from(v) / 255.0;
                *dst = [f, f, f, 1.0];
            }
        }
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            for (dst, px) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                let g = f32::from(px[0]) / 255.0;
                *dst = [g, g, g, f32::from(px[1]) / 255.0];
            }
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            for (dst, px) in out.iter_mut().zip(row.as_chunks::<3>().0) {
                *dst = [
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                    1.0,
                ];
            }
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            for (dst, px) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                *dst = [
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                    f32::from(px[3]) / 255.0,
                ];
            }
        }
        (SampleType::U16, ChannelLayout::Gray) => {
            let scale =
                f32::from((1u32 << spec.format.bit_depth.bits().min(16)).saturating_sub(1) as u16);
            for (dst, pair) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                let g = f32::from(u16::from_ne_bytes([pair[0], pair[1]])) / scale;
                *dst = [g, g, g, 1.0];
            }
        }
        (SampleType::U16, ChannelLayout::GrayAlpha) => {
            let scale =
                f32::from((1u32 << spec.format.bit_depth.bits().min(16)).saturating_sub(1) as u16);
            for (dst, chunk) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                let g = f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale;
                let a = f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale;
                *dst = [g, g, g, a];
            }
        }
        (SampleType::U16, ChannelLayout::Rgb) => {
            let scale =
                f32::from((1u32 << spec.format.bit_depth.bits().min(16)).saturating_sub(1) as u16);
            for (dst, chunk) in out.iter_mut().zip(row.as_chunks::<6>().0) {
                *dst = [
                    f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale,
                    f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale,
                    f32::from(u16::from_ne_bytes([chunk[4], chunk[5]])) / scale,
                    1.0,
                ];
            }
        }
        (SampleType::U16, ChannelLayout::Rgba) => {
            let scale =
                f32::from((1u32 << spec.format.bit_depth.bits().min(16)).saturating_sub(1) as u16);
            for (dst, chunk) in out.iter_mut().zip(row.as_chunks::<8>().0) {
                *dst = [
                    f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale,
                    f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale,
                    f32::from(u16::from_ne_bytes([chunk[4], chunk[5]])) / scale,
                    f32::from(u16::from_ne_bytes([chunk[6], chunk[7]])) / scale,
                ];
            }
        }
        (SampleType::F32, ChannelLayout::Rgba) => {
            for (dst, chunk) in out.iter_mut().zip(row.as_chunks::<16>().0) {
                *dst = [
                    f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    f32::from_ne_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                ];
            }
        }
        (st, layout) => {
            return Err(ImgError::unsupported(
                format!("row_bytes_to_rgba_f32 does not support {st:?} {layout:?}"),
                None,
            ));
        }
    }
    Ok(())
}

/// Convert a single `[f32; 4]` RGBA scanline into encoded/interleaved bytes matching `target_spec`.
pub fn rgba_f32_to_row_bytes(
    target_spec: &ImageSpec,
    rgba: &[[f32; 4]],
    out: &mut [u8],
) -> ImgResult<()> {
    if target_spec.format.is_planar {
        return Err(ImgError::unsupported(
            "rgba_f32_to_row_bytes requires interleaved pixels",
            None,
        ));
    }
    let expected_px = target_spec.width as usize;
    if rgba.len() != expected_px {
        return Err(ImgError::malformed_bounds(
            "rgba_f32_to_row_bytes pixel slice length mismatch",
            None,
            expected_px as u64,
            rgba.len() as u64,
        ));
    }
    let expected_row_bytes = target_spec.row_bytes()?;
    if out.len() != expected_row_bytes {
        return Err(ImgError::malformed_bounds(
            "rgba_f32_to_row_bytes byte length mismatch",
            None,
            expected_row_bytes as u64,
            out.len() as u64,
        ));
    }

    let q8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let scale16 = if target_spec.format.sample_type == SampleType::U16 {
        let bits = target_spec.format.bit_depth.bits().min(16);
        ((1u32 << bits) - 1) as f32
    } else {
        0.0
    };
    let q16 = |v: f32| -> u16 { (v.clamp(0.0, 1.0) * scale16).round() as u16 };

    match (target_spec.format.sample_type, target_spec.format.layout) {
        (SampleType::U8, ChannelLayout::Gray) => {
            for (dst, p) in out.iter_mut().zip(rgba.iter()) {
                *dst = q8(p[0]);
            }
        }
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            for (dst, p) in out.as_chunks_mut::<2>().0.iter_mut().zip(rgba.iter()) {
                dst[0] = q8(p[0]);
                dst[1] = q8(p[3]);
            }
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            for (dst, p) in out.as_chunks_mut::<3>().0.iter_mut().zip(rgba.iter()) {
                dst[0] = q8(p[0]);
                dst[1] = q8(p[1]);
                dst[2] = q8(p[2]);
            }
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            for (dst, p) in out.as_chunks_mut::<4>().0.iter_mut().zip(rgba.iter()) {
                dst[0] = q8(p[0]);
                dst[1] = q8(p[1]);
                dst[2] = q8(p[2]);
                dst[3] = q8(p[3]);
            }
        }
        (SampleType::U16, ChannelLayout::Gray) => {
            for (dst, p) in out.as_chunks_mut::<2>().0.iter_mut().zip(rgba.iter()) {
                dst.copy_from_slice(&q16(p[0]).to_ne_bytes());
            }
        }
        (SampleType::U16, ChannelLayout::GrayAlpha) => {
            for (dst, p) in out.as_chunks_mut::<4>().0.iter_mut().zip(rgba.iter()) {
                dst[0..2].copy_from_slice(&q16(p[0]).to_ne_bytes());
                dst[2..4].copy_from_slice(&q16(p[3]).to_ne_bytes());
            }
        }
        (SampleType::U16, ChannelLayout::Rgb) => {
            for (dst, p) in out.as_chunks_mut::<6>().0.iter_mut().zip(rgba.iter()) {
                dst[0..2].copy_from_slice(&q16(p[0]).to_ne_bytes());
                dst[2..4].copy_from_slice(&q16(p[1]).to_ne_bytes());
                dst[4..6].copy_from_slice(&q16(p[2]).to_ne_bytes());
            }
        }
        (SampleType::U16, ChannelLayout::Rgba) => {
            for (dst, p) in out.as_chunks_mut::<8>().0.iter_mut().zip(rgba.iter()) {
                dst[0..2].copy_from_slice(&q16(p[0]).to_ne_bytes());
                dst[2..4].copy_from_slice(&q16(p[1]).to_ne_bytes());
                dst[4..6].copy_from_slice(&q16(p[2]).to_ne_bytes());
                dst[6..8].copy_from_slice(&q16(p[3]).to_ne_bytes());
            }
        }
        (SampleType::F32, ChannelLayout::Rgba) => {
            for (dst, p) in out.as_chunks_mut::<16>().0.iter_mut().zip(rgba.iter()) {
                dst[0..4].copy_from_slice(&p[0].to_ne_bytes());
                dst[4..8].copy_from_slice(&p[1].to_ne_bytes());
                dst[8..12].copy_from_slice(&p[2].to_ne_bytes());
                dst[12..16].copy_from_slice(&p[3].to_ne_bytes());
            }
        }
        (st, layout) => {
            return Err(ImgError::unsupported(
                format!("rgba_f32_to_row_bytes does not support {st:?} {layout:?}"),
                None,
            ));
        }
    }
    Ok(())
}
