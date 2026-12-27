//! Bounded, metered [`ByteSource`] preflight, streaming, and range-read adapters.

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    feature = "tiff"
))]
use libimg_codec::stream::RowDecoder;
#[cfg(all(feature = "tiff", any(feature = "dng", feature = "raw")))]
use libimg_codec::stream::SeekableStreamRowDecoder;
#[cfg(feature = "tiff")]
use libimg_codec::stream::open_seekable_stream_decoder;
#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld"
))]
use libimg_codec::stream::open_stream_decoder;
#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    feature = "tiff"
))]
use libimg_codec::{CodecFormat, ContainerKind};
use libimg_codec::{
    DecodedImage, PREFLIGHT_HEADER_WINDOW, PreflightReport, check_container_prefix_preflight,
    check_container_preflight,
};
use libimg_core::{BudgetKind, ImgError, ImgResult, IoErrorKind, ResourceBudget};
use libimg_io::{ByteSource, IoSnapshot, MeteredSource};

use crate::context::ImgContext;

impl ImgContext {
    /// Run bounded, zero-pixel `B1–B10` container preflight on `source` under `self.budget`.
    ///
    /// Resident sources (`as_slice() == Some(_)`) are inspected zero-copy; non-slice sources are
    /// wrapped in [`MeteredSource`] and read at most [`crate::codec::PREFLIGHT_HEADER_WINDOW`]
    /// bytes (clamped to `self.budget.max_bytes_read`). When a registered
    /// [`crate::CodecPlugin`] outranks any matching built-in decoder on the inspected slice or
    /// header window, its preflight is invoked and validated against `self.budget`.
    pub fn probe_source<S: ByteSource + ?Sized>(&self, source: &S) -> ImgResult<PreflightReport> {
        if !self.has_plugins() {
            return probe_source_with_budget(source, &self.budget);
        }
        self.budget.validate()?;
        check_source_known_len(source, &self.budget)?;
        if let Some(slice) = source.as_slice() {
            return self.probe(slice);
        }
        let metered = MeteredSource::with_budget(BorrowSource(source), self.budget.clone());
        let (head, _is_complete, preflight) =
            read_preflight_head(&metered, source.len(), &self.budget)?;
        if let Some(plugin) = self.winning_plugin_for(preflight.container, &head) {
            return self.preflight_with_plugin(plugin, &head);
        }
        Ok(preflight)
    }

    /// Decode from any [`ByteSource`] wrapped in [`MeteredSource`] under `self.budget`,
    /// running bounded preflight on at most [`crate::codec::PREFLIGHT_HEADER_WINDOW`] bytes first
    /// and returning I/O telemetry.
    ///
    /// Resident sources (`as_slice() == Some(_)`) decode zero-copy. Larger non-slice sources
    /// stream row-by-row / strip-by-strip without buffering the full encoded payload for
    /// non-interlaced `PNG`, `PNM`/`PAM`, `QOI`, and seekable non-DNG strip `TIFF`, reusing
    /// the already-fetched header prefix with zero duplicate header reads; other containers
    /// (plus Adam7 `PNG`, `DNG`, and non-seekable/tiled/planar `TIFF`) fall back to bounded
    /// full-payload reads.
    pub fn decode_source<S: ByteSource + ?Sized>(
        &self,
        source: &S,
    ) -> ImgResult<(DecodedImage, IoSnapshot)> {
        let metered = MeteredSource::with_budget(BorrowSource(source), self.budget.clone());
        check_source_known_len(source, &self.budget)?;

        if let Some(slice) = source.as_slice() {
            let decoded = self.decode_bytes(slice)?;
            metered.meter().record_read(0, slice.len() as u64);
            return Ok((decoded, metered.meter().snapshot()));
        }

        // Read at most PREFLIGHT_HEADER_WINDOW (<= 64 KiB) first and run container bomb preflight
        // before streaming any remaining payload bytes (safe for both seekable and StreamSource).
        let (head, is_complete, preflight) =
            read_preflight_head(&metered, source.len(), &self.budget)?;

        if is_complete {
            let decoded = self.decode_bytes(&head)?;
            return Ok((decoded, metered.meter().snapshot()));
        }

        let decoded = self.decode_incomplete_source(&metered, &preflight, head)?;
        Ok((decoded, metered.meter().snapshot()))
    }

    fn decode_incomplete_source<S: ByteSource + ?Sized>(
        &self,
        metered: &MeteredSource<BorrowSource<'_, S>>,
        preflight: &PreflightReport,
        head: Vec<u8>,
    ) -> ImgResult<DecodedImage> {
        #[cfg(any(
            feature = "png",
            feature = "pnm",
            feature = "qoi",
            feature = "farbfeld"
        ))]
        if let Some(stream_fmt) = self.sequential_stream_format(preflight.container, &head) {
            #[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
            if let Some(total) = metered.len() {
                check_known_len_lower_bound(stream_fmt, head.get(..2), preflight, total)?;
            }
            let mut reader = PrefixedSourceReader::new(metered, head);
            let res = (|| {
                let mut decoder = open_stream_decoder(&mut reader, &self.budget)?;
                decoder.set_simd_enabled(self.simd_enabled());
                collect_row_decoder(&mut decoder, stream_fmt, metered.len(), &self.budget)
            })();
            return finish_with_source_error(res, reader.take_error());
        }

        #[cfg(feature = "tiff")]
        if preflight.container == ContainerKind::Tiff
            && metered.is_seekable()
            && self.should_stream_tiff(&head)
        {
            #[cfg(feature = "raw")]
            let raw_may_follow_prefix =
                self.codec_can_decode("raw") && libimg_raw::may_be_camera_raw_prefix(&head);
            let win_cap = seek_window_cap_for_budget(&self.budget);
            let mut reader = SeekableSourceReader::new(metered, head, win_cap);
            let outcome = (|| -> ImgResult<Option<DecodedImage>> {
                let mut decoder = match open_seekable_stream_decoder(&mut reader, &self.budget) {
                    Ok(dec) => dec,
                    // Tiled/planar TIFFs and trailing-IFD CFA DNGs are unsupported by
                    // TiffStripDecoder; fall back to bounded full-buffer decode.
                    Err(ImgError::UnsupportedFeature { .. }) => return Ok(None),
                    Err(err) => return Err(err),
                };
                #[cfg(feature = "dng")]
                if let SeekableStreamRowDecoder::Tiff(ref tiff_dec) = decoder
                    && tiff_dec.has_dng_version()
                    && self.codec_can_decode("dng")
                {
                    return Ok(None);
                }
                #[cfg(feature = "raw")]
                if let SeekableStreamRowDecoder::Tiff(ref tiff_dec) = decoder
                    && self.codec_can_decode("raw")
                    && (tiff_dec.has_camera_raw_hint()
                        || (raw_may_follow_prefix && tiff_dec.has_more_images()))
                {
                    return Ok(None);
                }
                collect_row_decoder(&mut decoder, CodecFormat::Tiff, metered.len(), &self.budget)
                    .map(Some)
            })();
            if let Some(decoded) = finish_with_source_error(outcome, reader.take_error())? {
                return Ok(decoded);
            }
            let (head, cached_win) = reader.into_parts();
            let full = read_source_bounded_from_cached(metered, &self.budget, head, cached_win)?;
            return self.decode_bytes(&full);
        }

        // Reject oversized plugin headers before buffering the remainder of a > 64 KiB source.
        if self.has_plugins()
            && let Some(plugin) = self.winning_plugin_for(preflight.container, &head)
        {
            self.preflight_with_plugin(plugin, &head)?;
        }

        let full = read_source_bounded_from(metered, &self.budget, head)?;
        self.decode_bytes(&full)
    }

    #[cfg(any(
        feature = "png",
        feature = "pnm",
        feature = "qoi",
        feature = "farbfeld"
    ))]
    fn sequential_stream_format(
        &self,
        container: ContainerKind,
        head: &[u8],
    ) -> Option<CodecFormat> {
        let candidate = match container {
            // Adam7 interlaced PNGs require multi-pass full-frame buffering;
            // preflight_png already validated the 8-byte signature and 13-byte IHDR.
            #[cfg(feature = "png")]
            ContainerKind::Png if head.get(PNG_IHDR_INTERLACE_OFFSET) != Some(&1) => {
                CodecFormat::Png
            }
            #[cfg(feature = "pnm")]
            ContainerKind::Pnm => CodecFormat::Pnm,
            #[cfg(feature = "qoi")]
            ContainerKind::Qoi => CodecFormat::Qoi,
            #[cfg(feature = "farbfeld")]
            ContainerKind::Farbfeld => CodecFormat::Farbfeld,
            _ => return None,
        };
        (self.resolve_probed_format(head) == Some(candidate)
            && !self.plugin_may_override_builtin(candidate.id(), head))
        .then_some(candidate)
    }

    #[cfg(feature = "tiff")]
    fn should_stream_tiff(&self, head: &[u8]) -> bool {
        #[cfg(feature = "dng")]
        if self.codec_can_decode("dng") && libimg_raw::looks_like_dng(head) {
            return false;
        }
        #[cfg(feature = "raw")]
        if self.codec_can_decode("raw")
            && (libimg_raw::looks_like_camera_raw(head)
                || (!is_classic_tiff_first_ifd_past_prefix(head)
                    && libimg_raw::may_be_camera_raw_prefix(head)))
        {
            return false;
        }
        self.builtin_can_decode("tiff") && !self.plugin_may_override_builtin("tiff", head)
    }
}

/// Returns `true` when `head` is a classic TIFF-42 header whose `first_ifd` lies at or
/// beyond `head.len()`. Single-page trailing-IFD TIFFs still stream via `TiffStripDecoder`
/// and only fall back to full-buffer decode if `IFD0` exposes a RAW hint or `next_ifd != 0`.
#[cfg(all(feature = "tiff", feature = "raw"))]
fn is_classic_tiff_first_ifd_past_prefix(head: &[u8]) -> bool {
    if head.len() < 8 {
        return false;
    }
    let first_ifd = match &head[0..4] {
        [b'I', b'I', 42, 0] => u32::from_le_bytes([head[4], head[5], head[6], head[7]]),
        [b'M', b'M', 0, 42] => u32::from_be_bytes([head[4], head[5], head[6], head[7]]),
        _ => return false,
    };
    u64::from(first_ifd) >= head.len() as u64
}

pub(crate) fn probe_source_with_budget<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<PreflightReport> {
    budget.validate()?;
    check_source_known_len(source, budget)?;
    if let Some(slice) = source.as_slice() {
        return check_container_preflight(slice, budget);
    }
    let metered = MeteredSource::with_budget(BorrowSource(source), budget.clone());
    let (_head, _is_complete, preflight) = read_preflight_head(&metered, source.len(), budget)?;
    Ok(preflight)
}

fn check_source_known_len<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if let Some(total) = source.len() {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)));
        }
        budget.check_bytes_read(total)?;
    }
    Ok(())
}

fn read_preflight_head<S: ByteSource + ?Sized>(
    metered: &MeteredSource<BorrowSource<'_, S>>,
    known_len: Option<u64>,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<u8>, bool, PreflightReport)> {
    let window_cap = usize::try_from(budget.max_bytes_read.min(PREFLIGHT_HEADER_WINDOW as u64))
        .unwrap_or(PREFLIGHT_HEADER_WINDOW);
    let first_len = known_len.map_or(window_cap, |n| {
        usize::try_from(n).unwrap_or(window_cap).min(window_cap)
    });
    let mut head = vec![0u8; first_len];
    let mut head_filled = 0usize;
    while head_filled < head.len() {
        let n = read_at_retry_eintr(metered, head_filled as u64, &mut head[head_filled..])?;
        if n == 0 {
            break;
        }
        head_filled += n;
    }
    head.truncate(head_filled);
    let is_complete =
        head_filled < window_cap || known_len.is_some_and(|n| (head_filled as u64) >= n);
    let preflight = check_container_prefix_preflight(&head, is_complete, budget)?;
    Ok((head, is_complete, preflight))
}

struct BorrowSource<'a, S: ?Sized>(&'a S);

impl<S: ByteSource + ?Sized> ByteSource for BorrowSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.0.len()
    }

    fn is_seekable(&self) -> bool {
        self.0.is_seekable()
    }

    fn stream_position(&self) -> Option<u64> {
        self.0.stream_position()
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.0.as_slice()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.0.read_at(offset, dst)
    }
}

const SOURCE_READ_WINDOW: usize = 64 * 1024;
/// Byte offset of the `interlace` field inside a validated PNG header
/// (`8` sig + `4` len + `4` `"IHDR"` + `4` width + `4` height + `4` depth/color/comp/filter).
#[cfg(feature = "png")]
const PNG_IHDR_INTERLACE_OFFSET: usize = 28;

fn read_at_retry_eintr<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    dst: &mut [u8],
) -> ImgResult<usize> {
    loop {
        match source.read_at(offset, dst) {
            Ok(n) if n > dst.len() => {
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::InvalidData,
                    message: format!(
                        "ByteSource::read_at returned {n} bytes for {}-byte buffer",
                        dst.len()
                    ),
                    offset: Some(offset),
                });
            }
            Ok(n) => return Ok(n),
            Err(ImgError::IoError {
                io_kind: IoErrorKind::Interrupted,
                ..
            }) => continue,
            Err(err) => return Err(err),
        }
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    feature = "tiff",
    test
))]
fn img_err_to_io(err: &ImgError) -> std::io::Error {
    let kind = match err {
        ImgError::IoError { io_kind, .. } => match io_kind {
            IoErrorKind::UnexpectedEof => std::io::ErrorKind::UnexpectedEof,
            IoErrorKind::NotFound => std::io::ErrorKind::NotFound,
            IoErrorKind::PermissionDenied => std::io::ErrorKind::PermissionDenied,
            IoErrorKind::TimedOut => std::io::ErrorKind::TimedOut,
            IoErrorKind::Interrupted => std::io::ErrorKind::Interrupted,
            IoErrorKind::InvalidData => std::io::ErrorKind::InvalidData,
            IoErrorKind::OutOfMemory => std::io::ErrorKind::OutOfMemory,
            IoErrorKind::NonSeekable => std::io::ErrorKind::Unsupported,
            IoErrorKind::Other => std::io::ErrorKind::Other,
        },
        ImgError::IntegerOverflow { .. } => std::io::ErrorKind::InvalidInput,
        _ => std::io::ErrorKind::Other,
    };
    std::io::Error::new(kind, err.clone())
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    feature = "tiff"
))]
#[inline]
fn finish_with_source_error<T>(res: ImgResult<T>, source_err: Option<ImgError>) -> ImgResult<T> {
    if let Some(err) = source_err {
        return Err(err);
    }
    res
}

/// Sequential `std::io::Read` bridge serving an already-fetched `[0..head.len())` prefix
/// (freed once drained) before issuing bounded `read_at` calls to `source`.
#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    test
))]
struct PrefixedSourceReader<'a, S: ?Sized> {
    source: &'a S,
    head: Vec<u8>,
    pos: u64,
    last_err: Option<ImgError>,
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    test
))]
impl<'a, S: ByteSource + ?Sized> PrefixedSourceReader<'a, S> {
    fn new(source: &'a S, head: Vec<u8>) -> Self {
        Self {
            source,
            head,
            pos: 0,
            last_err: None,
        }
    }

    fn take_error(&mut self) -> Option<ImgError> {
        self.last_err.take()
    }

    fn record_err(&mut self, err: ImgError) -> std::io::Error {
        let io_err = img_err_to_io(&err);
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        io_err
    }

    #[cfg(test)]
    fn buffered_capacity(&self) -> usize {
        self.head.capacity()
    }
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    test
))]
impl<S: ByteSource + ?Sized> std::io::Read for PrefixedSourceReader<'_, S> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if let Some(ref err) = self.last_err {
            return Err(img_err_to_io(err));
        }
        if dst.is_empty() {
            return Ok(0);
        }
        if let Ok(head_pos) = usize::try_from(self.pos)
            && head_pos < self.head.len()
        {
            let avail = &self.head[head_pos..];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            if head_pos + n >= self.head.len() {
                self.head = Vec::new();
            }
            return Ok(n);
        }

        let mut want = dst.len().min(SOURCE_READ_WINDOW);
        if let Some(total) = self.source.len() {
            if self.pos >= total {
                return Ok(0);
            }
            want = want.min(usize::try_from(total - self.pos).unwrap_or(usize::MAX));
        }
        match read_at_retry_eintr(self.source, self.pos, &mut dst[..want]) {
            Ok(n) => {
                let Some(next_pos) = self.pos.checked_add(n as u64) else {
                    return Err(self.record_err(ImgError::overflow(
                        "source_read_offset",
                        Some(self.pos),
                        Some(n as u64),
                    )));
                };
                self.pos = next_pos;
                Ok(n)
            }
            Err(err) => Err(self.record_err(err)),
        }
    }
}

#[cfg(any(feature = "tiff", test))]
#[inline]
fn seek_window_cap_for_budget(budget: &ResourceBudget) -> usize {
    if budget.max_live_bytes <= (SOURCE_READ_WINDOW as u64) * 2 {
        4096
    } else {
        SOURCE_READ_WINDOW
    }
}

/// Seekable `std::io::Read + Seek` bridge retaining `[0..head.len())` so header bytes are
/// never re-fetched, plus a single lazily-allocated bounded tail window (`<= 64 KiB`) to
/// coalesce small TIFF IFD/tag reads without blowing `max_range_requests`.
#[cfg(any(feature = "tiff", test))]
struct SeekableSourceReader<'a, S: ?Sized> {
    source: &'a S,
    head: Vec<u8>,
    pos: u64,
    win_buf: Vec<u8>,
    win_start: u64,
    win_len: usize,
    win_cap: usize,
    last_err: Option<ImgError>,
}

#[cfg(any(feature = "tiff", test))]
impl<'a, S: ByteSource + ?Sized> SeekableSourceReader<'a, S> {
    fn new(source: &'a S, head: Vec<u8>, win_cap: usize) -> Self {
        Self {
            source,
            head,
            pos: 0,
            win_buf: Vec::new(),
            win_start: 0,
            win_len: 0,
            win_cap: win_cap.clamp(1, SOURCE_READ_WINDOW),
            last_err: None,
        }
    }

    fn take_error(&mut self) -> Option<ImgError> {
        self.last_err.take()
    }

    fn into_parts(mut self) -> (Vec<u8>, Option<(u64, Vec<u8>)>) {
        let cached = if self.win_len > 0 {
            self.win_buf.truncate(self.win_len);
            Some((self.win_start, self.win_buf))
        } else {
            None
        };
        (self.head, cached)
    }

    fn record_err(&mut self, err: ImgError) -> std::io::Error {
        let io_err = img_err_to_io(&err);
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        io_err
    }

    fn record_seek_bounds_err(&mut self, base: u64, delta: i64) -> std::io::Error {
        let err = if delta < 0 {
            ImgError::IoError {
                io_kind: IoErrorKind::InvalidData,
                message: format!("invalid seek to negative offset from {base} with delta {delta}"),
                offset: Some(base),
            }
        } else {
            ImgError::overflow("source_seek_offset", Some(base), u64::try_from(delta).ok())
        };
        let io_err = std::io::Error::new(std::io::ErrorKind::InvalidInput, err.clone());
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        io_err
    }

    #[cfg(test)]
    fn buffered_capacity(&self) -> usize {
        self.head.capacity() + self.win_buf.capacity()
    }
}

#[cfg(any(feature = "tiff", test))]
impl<S: ByteSource + ?Sized> std::io::Read for SeekableSourceReader<'_, S> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if let Some(ref err) = self.last_err {
            return Err(img_err_to_io(err));
        }
        if dst.is_empty() {
            return Ok(0);
        }
        if let Ok(head_pos) = usize::try_from(self.pos)
            && head_pos < self.head.len()
        {
            let avail = &self.head[head_pos..];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            return Ok(n);
        }
        if self.win_len > 0
            && self.pos >= self.win_start
            && let Ok(rel) = usize::try_from(self.pos - self.win_start)
            && rel < self.win_len
        {
            let avail = &self.win_buf[rel..self.win_len];
            let n = avail.len().min(dst.len());
            dst[..n].copy_from_slice(&avail[..n]);
            self.pos += n as u64;
            return Ok(n);
        }

        let mut max_avail = SOURCE_READ_WINDOW;
        if let Some(total) = self.source.len() {
            if self.pos >= total {
                return Ok(0);
            }
            max_avail = max_avail.min(usize::try_from(total - self.pos).unwrap_or(usize::MAX));
        }
        if self.win_len > 0 && self.pos < self.win_start {
            max_avail =
                max_avail.min(usize::try_from(self.win_start - self.pos).unwrap_or(usize::MAX));
        }

        if dst.len() >= self.win_cap || dst.len() >= max_avail {
            let want = dst.len().min(max_avail);
            return match read_at_retry_eintr(self.source, self.pos, &mut dst[..want]) {
                Ok(n) => {
                    let Some(next_pos) = self.pos.checked_add(n as u64) else {
                        return Err(self.record_err(ImgError::overflow(
                            "source_read_offset",
                            Some(self.pos),
                            Some(n as u64),
                        )));
                    };
                    self.pos = next_pos;
                    Ok(n)
                }
                Err(err) => Err(self.record_err(err)),
            };
        }

        let want = self.win_cap.min(max_avail);
        if self.win_buf.len() < want {
            if self.win_buf.capacity() < want {
                self.win_buf.reserve_exact(want - self.win_buf.len());
            }
            self.win_buf.resize(want, 0);
        }
        // Invalidate before reading so EOF/error cannot expose partially overwritten bytes.
        self.win_len = 0;
        match read_at_retry_eintr(self.source, self.pos, &mut self.win_buf[..want]) {
            Ok(0) => Ok(0),
            Ok(n) => {
                if self.pos.checked_add(n as u64).is_none() {
                    return Err(self.record_err(ImgError::overflow(
                        "source_read_offset",
                        Some(self.pos),
                        Some(n as u64),
                    )));
                }
                self.win_start = self.pos;
                self.win_len = n;
                let copied = n.min(dst.len());
                dst[..copied].copy_from_slice(&self.win_buf[..copied]);
                self.pos += copied as u64;
                Ok(copied)
            }
            Err(err) => Err(self.record_err(err)),
        }
    }
}

#[cfg(any(feature = "tiff", test))]
impl<S: ByteSource + ?Sized> std::io::Seek for SeekableSourceReader<'_, S> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        if let Some(ref err) = self.last_err {
            return Err(img_err_to_io(err));
        }
        let next = match pos {
            std::io::SeekFrom::Start(offset) => offset,
            std::io::SeekFrom::Current(delta) => match self.pos.checked_add_signed(delta) {
                Some(v) => v,
                None => return Err(self.record_seek_bounds_err(self.pos, delta)),
            },
            std::io::SeekFrom::End(delta) => {
                let Some(total) = self.source.len() else {
                    return Err(self.record_err(ImgError::IoError {
                        io_kind: IoErrorKind::NonSeekable,
                        message: "cannot seek from end of ByteSource with unknown length"
                            .to_owned(),
                        offset: Some(self.pos),
                    }));
                };
                match total.checked_add_signed(delta) {
                    Some(v) => v,
                    None => return Err(self.record_seek_bounds_err(total, delta)),
                }
            }
        };
        self.pos = next;
        Ok(next)
    }
}

/// Reject known-length truncated binary PNM/PAM and QOI payloads (and truncated or
/// over-length farbfeld payloads) before allocating the full output frame buffer.
#[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
fn check_known_len_lower_bound(
    format: CodecFormat,
    magic: Option<&[u8]>,
    preflight: &PreflightReport,
    total_len: u64,
) -> ImgResult<()> {
    #[cfg(not(feature = "pnm"))]
    let _ = magic;

    #[cfg(feature = "pnm")]
    if format == CodecFormat::Pnm {
        let min_wire_bytes = match magic {
            Some(b"P5" | b"P6" | b"P7") => Some(preflight.estimated_live_bytes),
            Some(b"P4") => match (preflight.width, preflight.height) {
                (Some(w), Some(h)) => Some(
                    u64::from(w)
                        .div_ceil(8)
                        .checked_mul(u64::from(h))
                        .ok_or_else(|| {
                            ImgError::overflow(
                                "p4_wire_bytes",
                                Some(u64::from(w)),
                                Some(u64::from(h)),
                            )
                        })?,
                ),
                _ => None,
            },
            _ => None,
        };
        if let Some(min_wire) = min_wire_bytes {
            let data_offset = preflight.metadata_bytes;
            let available = total_len.saturating_sub(data_offset);
            if available < min_wire {
                return Err(ImgError::malformed_bounds(
                    "truncated PNM/PAM raster payload",
                    Some(data_offset),
                    min_wire,
                    available,
                ));
            }
        }
    }
    #[cfg(feature = "qoi")]
    if format == CodecFormat::Qoi
        && let (Some(w), Some(h)) = (preflight.width, preflight.height)
    {
        // QOI has a 14-byte header, 8-byte end marker, and QOI_OP_RUN encodes
        // at most 62 pixels per byte.
        const QOI_OVERHEAD_BYTES: u64 = 14 + 8;
        const QOI_MAX_RUN_PIXELS: u64 = 62;
        let pixels = u64::from(w).checked_mul(u64::from(h)).ok_or_else(|| {
            ImgError::overflow(
                "qoi_min_wire_pixels",
                Some(u64::from(w)),
                Some(u64::from(h)),
            )
        })?;
        let min_wire = QOI_OVERHEAD_BYTES + pixels.div_ceil(QOI_MAX_RUN_PIXELS);
        if total_len < min_wire {
            return Err(ImgError::malformed_bounds(
                "truncated QOI stream",
                Some(total_len),
                min_wire,
                total_len,
            ));
        }
    }
    #[cfg(feature = "farbfeld")]
    if format == CodecFormat::Farbfeld && preflight.width.is_some() {
        const FARBFELD_HEADER_BYTES: u64 = 16;
        let expected = preflight.estimated_live_bytes;
        let available = total_len.saturating_sub(FARBFELD_HEADER_BYTES);
        if total_len < FARBFELD_HEADER_BYTES || available < expected {
            return Err(ImgError::malformed_bounds(
                "truncated farbfeld pixel payload",
                Some(FARBFELD_HEADER_BYTES),
                expected,
                available,
            ));
        }
        if available > expected {
            return Err(ImgError::malformed_bounds(
                "trailing bytes after farbfeld pixel payload",
                Some(FARBFELD_HEADER_BYTES.saturating_add(expected)),
                expected,
                available,
            ));
        }
    }
    Ok(())
}

#[cfg(any(
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "farbfeld",
    feature = "tiff"
))]
fn collect_row_decoder<D: RowDecoder>(
    decoder: &mut D,
    format: CodecFormat,
    known_len: Option<u64>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let spec = decoder.spec().clone();
    let capabilities = *decoder.capabilities();
    // Stream decoders open with a header-only live-byte budget (and trailing-IFD TIFFs
    // defer dimensions past the prefix window), so enforce full-frame bounds before alloc.
    budget.check_spec(&spec)?;

    let out_bytes = spec.buffer_bytes()?;
    let out_bytes_u64 = out_bytes as u64;
    let row_bytes = spec.row_bytes()?;

    match format {
        CodecFormat::Png => {
            let total_frame_bytes = out_bytes_u64
                .checked_mul(u64::from(spec.frame_count.max(1)))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "png_total_frame_bytes",
                        Some(out_bytes_u64),
                        Some(u64::from(spec.frame_count)),
                    )
                })?;
            budget.check_alloc_bytes(total_frame_bytes)?;
            let peak_with_scratch = out_bytes_u64
                .checked_add((row_bytes as u64).saturating_mul(4))
                .ok_or_else(|| ImgError::overflow("png_peak_bytes", Some(out_bytes_u64), None))?;
            budget.check_alloc_bytes(peak_with_scratch)?;
            if out_bytes_u64 > 64 * 1024 {
                let upper_compressed = known_len
                    .unwrap_or(budget.max_bytes_read)
                    .min(budget.max_bytes_read)
                    .max(1);
                budget.check_decompressed_ratio(upper_compressed, out_bytes_u64)?;
            }
        }
        CodecFormat::Tiff => {
            // TiffStripDecoder retains one decoded strip buffer while filling `out`.
            let peak_with_strip = out_bytes_u64
                .checked_add(capabilities.min_working_set_bytes)
                .ok_or_else(|| {
                    ImgError::overflow(
                        "tiff_stream_peak_bytes",
                        Some(out_bytes_u64),
                        Some(capabilities.min_working_set_bytes),
                    )
                })?;
            budget.check_alloc_bytes(peak_with_strip)?;
        }
        _ => {}
    }

    let mut out = vec![0u8; out_bytes];
    for y in 0..spec.height {
        let start = (y as usize) * row_bytes;
        let end = start + row_bytes;
        if !decoder.read_next_row(&mut out[start..end])? {
            return Err(ImgError::malformed_bounds(
                "streaming decoder ended before expected image height",
                Some(decoder.bytes_read()),
                u64::from(spec.height),
                u64::from(y),
            ));
        }
    }
    decoder.finish()?;
    DecodedImage::new(spec, capabilities, out)
}

fn read_source_bounded_from<S: ByteSource + ?Sized>(
    source: &MeteredSource<BorrowSource<'_, S>>,
    budget: &ResourceBudget,
    out: Vec<u8>,
) -> ImgResult<Vec<u8>> {
    read_source_bounded_from_cached(source, budget, out, None)
}

fn read_source_bounded_from_cached<S: ByteSource + ?Sized>(
    source: &MeteredSource<BorrowSource<'_, S>>,
    budget: &ResourceBudget,
    mut out: Vec<u8>,
    cached_win: Option<(u64, Vec<u8>)>,
) -> ImgResult<Vec<u8>> {
    let max_read = usize::try_from(budget.max_bytes_read).unwrap_or(usize::MAX);
    let known_len = source.len();
    if let Some(len) = known_len {
        budget.check_bytes_read(len)?;
        let cap = usize::try_from(len)
            .map_err(|_| ImgError::overflow("source_len_usize", Some(len), None))?;
        if cap > out.len() {
            out.reserve(cap - out.len());
        }
    }

    let mut offset = out.len() as u64;
    let mut chunk = vec![0u8; SOURCE_READ_WINDOW];
    loop {
        if let Some(total) = known_len
            && offset >= total
        {
            break;
        }
        if let Some((win_start, ref win_bytes)) = cached_win
            && offset >= win_start
            && let Ok(rel) = usize::try_from(offset - win_start)
            && rel < win_bytes.len()
        {
            let mut take = win_bytes.len() - rel;
            if let Some(total) = known_len {
                take = take.min(usize::try_from(total - offset).unwrap_or(usize::MAX));
            }
            if out.len().saturating_add(take) > max_read {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::BytesRead,
                    budget.max_bytes_read,
                    out.len().saturating_add(take) as u64,
                ));
            }
            out.extend_from_slice(&win_bytes[rel..rel + take]);
            offset = offset.saturating_add(take as u64);
            continue;
        }

        let mut want = chunk.len();
        if let Some(total) = known_len {
            want = want.min(usize::try_from(total - offset).unwrap_or(usize::MAX));
        }
        if let Some((win_start, ref win_bytes)) = cached_win
            && !win_bytes.is_empty()
            && offset < win_start
        {
            want = want.min(usize::try_from(win_start - offset).unwrap_or(usize::MAX));
        }
        let n = read_at_retry_eintr(source, offset, &mut chunk[..want])?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_read {
            return Err(ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                budget.max_bytes_read,
                out.len().saturating_add(n) as u64,
            ));
        }
        out.extend_from_slice(&chunk[..n]);
        offset = offset.saturating_add(n as u64);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::Mutex;

    struct RecordingSource {
        data: Vec<u8>,
        known_len: bool,
        seekable: bool,
        max_chunk: usize,
        calls: Mutex<Vec<(u64, usize, usize)>>,
        eintr_once_at: Mutex<Option<u64>>,
        fail_at: Option<(u64, ImgError)>,
        overreport: bool,
    }

    impl RecordingSource {
        fn new(data: Vec<u8>, known_len: bool, seekable: bool, max_chunk: usize) -> Self {
            Self {
                data,
                known_len,
                seekable,
                max_chunk,
                calls: Mutex::new(Vec::new()),
                eintr_once_at: Mutex::new(None),
                fail_at: None,
                overreport: false,
            }
        }

        fn calls(&self) -> Vec<(u64, usize, usize)> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl ByteSource for RecordingSource {
        fn len(&self) -> Option<u64> {
            self.known_len.then_some(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            self.seekable
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
            if self.overreport {
                return Ok(dst.len() + 1);
            }
            {
                let mut eintr = self.eintr_once_at.lock().unwrap();
                if eintr.is_some_and(|at| offset >= at) {
                    *eintr = None;
                    return Err(ImgError::IoError {
                        io_kind: IoErrorKind::Interrupted,
                        message: "synthetic EINTR".to_owned(),
                        offset: Some(offset),
                    });
                }
            }
            if let Some((at, ref err)) = self.fail_at
                && offset >= at
            {
                return Err(err.clone());
            }
            let Ok(start) = usize::try_from(offset) else {
                self.calls.lock().unwrap().push((offset, dst.len(), 0));
                return Ok(0);
            };
            if start >= self.data.len() || dst.is_empty() {
                self.calls.lock().unwrap().push((offset, dst.len(), 0));
                return Ok(0);
            }
            let n = (self.data.len() - start).min(dst.len()).min(self.max_chunk);
            dst[..n].copy_from_slice(&self.data[start..start + n]);
            self.calls.lock().unwrap().push((offset, dst.len(), n));
            Ok(n)
        }
    }

    #[test]
    fn prefixed_reader_drains_and_frees_head_handles_short_reads_eintr_and_eof() {
        let data: Vec<u8> = (0..200_000usize)
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let head_len = SOURCE_READ_WINDOW;
        let src = RecordingSource::new(data.clone(), true, false, 17_000);
        *src.eintr_once_at.lock().unwrap() = Some(head_len as u64);

        let budget = ResourceBudget {
            max_bytes_read: data.len() as u64,
            ..ResourceBudget::default()
        };
        let metered = MeteredSource::with_budget(BorrowSource(&src), budget);
        let mut head = vec![0u8; head_len];
        metered.read_exact_at(0, &mut head).unwrap();
        let head_calls = src.calls().len();

        let mut reader = PrefixedSourceReader::new(&metered, head);
        assert_eq!(reader.buffered_capacity(), head_len);
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        assert_eq!(src.calls().len(), head_calls);

        // Read across the head/tail boundary via read_exact.
        let mut first = vec![0u8; head_len - 10];
        reader.read_exact(&mut first).unwrap();
        assert_eq!(&first[..], &data[..head_len - 10]);
        assert_eq!(src.calls().len(), head_calls);

        let mut span = vec![0u8; 25];
        reader.read_exact(&mut span).unwrap();
        assert_eq!(&span[..], &data[head_len - 10..head_len + 15]);
        assert_eq!(reader.buffered_capacity(), 0, "head freed once drained");

        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(&rest[..], &data[head_len + 15..]);
        assert!(reader.take_error().is_none());

        // Past-EOF read on known-length source issues zero extra range requests.
        let calls_after = src.calls();
        let mut probe = [0u8; 8];
        assert_eq!(reader.read(&mut probe).unwrap(), 0);
        assert_eq!(src.calls().len(), calls_after.len());

        // Zero tail calls touch [0..head_len), and telemetry matches exact source reads.
        for &(off, req, _) in &calls_after[head_calls..] {
            assert!(off >= head_len as u64, "duplicate head read at {off}");
            assert!(req <= SOURCE_READ_WINDOW);
        }
        let snap = metered.meter().snapshot();
        assert_eq!(snap.bytes_read, data.len() as u64);
        assert_eq!(snap.range_requests, calls_after.len() as u64);
    }

    #[test]
    fn seekable_reader_seeks_across_head_tail_window_and_preserves_errors() {
        let data: Vec<u8> = (0..180_000usize)
            .map(|i| ((i * 13 + 5) & 0xFF) as u8)
            .collect();
        let head_len = SOURCE_READ_WINDOW;
        let src = RecordingSource::new(data.clone(), true, true, usize::MAX);
        let budget = ResourceBudget::default();
        let metered = MeteredSource::with_budget(BorrowSource(&src), budget.clone());
        let mut head = vec![0u8; head_len];
        metered.read_exact_at(0, &mut head).unwrap();

        assert_eq!(seek_window_cap_for_budget(&budget), SOURCE_READ_WINDOW);
        let tight = ResourceBudget {
            max_live_bytes: 128 * 1024,
            ..ResourceBudget::default()
        };
        assert_eq!(seek_window_cap_for_budget(&tight), 4096);

        let mut reader = SeekableSourceReader::new(&metered, head, 4096);
        assert_eq!(reader.buffered_capacity(), head_len);
        assert_eq!(reader.read(&mut []).unwrap(), 0);

        // SeekFrom::End into trailing 200 bytes; many tiny reads coalesce into 1 request.
        let tail_pos = reader.seek(SeekFrom::End(-200)).unwrap();
        assert_eq!(tail_pos, (data.len() - 200) as u64);
        for i in 0..50usize {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b).unwrap();
            let off = data.len() - 200 + i * 4;
            assert_eq!(&b[..], &data[off..off + 4]);
        }
        assert_eq!(src.calls().len(), 2); // 1 head + 1 trailing window
        assert!(reader.buffered_capacity() <= head_len + 4096);

        // Reading 10 bytes straddling right before the cached tail window does not evict it.
        reader.seek(SeekFrom::Current(-204)).unwrap();
        let mut straddle = [0u8; 10];
        reader.read_exact(&mut straddle).unwrap();
        assert_eq!(&straddle[..], &data[data.len() - 204..data.len() - 194]);
        assert_eq!(src.calls().len(), 3);
        assert_eq!(src.calls()[2], ((data.len() - 204) as u64, 4, 4));

        // SeekFrom::Start back into head and read spanning head -> tail.
        reader
            .seek(SeekFrom::Start((head_len - 16) as u64))
            .unwrap();
        let mut span = [0u8; 32];
        reader.read_exact(&mut span).unwrap();
        assert_eq!(&span[..], &data[head_len - 16..head_len + 16]);
        assert_eq!(reader.seek(SeekFrom::Start(0)).unwrap(), 0);
        let mut hdr = [0u8; 8];
        reader.read_exact(&mut hdr).unwrap();
        assert_eq!(&hdr[..], &data[..8]);

        // Seek past EOF returns Ok(0) on read without issuing a request.
        let before_eof = src.calls().len();
        reader.seek(SeekFrom::End(64)).unwrap();
        assert_eq!(reader.read(&mut hdr).unwrap(), 0);
        assert_eq!(src.calls().len(), before_eof);

        // Negative seek and u64 overflow seek preserve typed ImgError and leave pos intact.
        reader.seek(SeekFrom::Start(10)).unwrap();
        assert_eq!(
            reader.seek(SeekFrom::Current(-11)).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(matches!(
            reader.take_error(),
            Some(ImgError::IoError {
                io_kind: IoErrorKind::InvalidData,
                offset: Some(10),
                ..
            })
        ));
        assert_eq!(reader.stream_position().unwrap(), 10);

        reader.seek(SeekFrom::Start(u64::MAX - 2)).unwrap();
        assert_eq!(
            reader.seek(SeekFrom::Current(5)).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(matches!(
            reader.take_error(),
            Some(ImgError::IntegerOverflow {
                operation: "source_seek_offset",
                ..
            })
        ));

        // Every post-head call stayed strictly >= head_len.
        for &(off, _, _) in &src.calls()[1..] {
            assert!(off >= head_len as u64, "duplicate head read at {off}");
        }

        // into_parts + read_source_bounded_from_cached reconstructs full payload without
        // re-fetching head or the cached tail window.
        let (head_out, cached) = reader.into_parts();
        let (cached_start, cached_len) = cached
            .as_ref()
            .map(|(s, b)| (*s, b.len() as u64))
            .expect("tail window cached");
        let calls_before_fb = src.calls().len();
        let full = read_source_bounded_from_cached(&metered, &budget, head_out, cached).unwrap();
        assert_eq!(full, data);
        for &(off, _, ret) in &src.calls()[calls_before_fb..] {
            assert!(off >= head_len as u64);
            let end = off + ret as u64;
            assert!(
                end <= cached_start || off >= cached_start + cached_len,
                "fallback overlapped cached window: [{off}, {end}) vs [{cached_start}, {})",
                cached_start + cached_len
            );
        }

        // Unknown-length SeekFrom::End reports NonSeekable.
        let unk = RecordingSource::new(data.clone(), false, true, usize::MAX);
        let mut unk_reader = SeekableSourceReader::new(&unk, data[..16].to_vec(), 4096);
        assert_eq!(
            unk_reader.seek(SeekFrom::End(-4)).unwrap_err().kind(),
            std::io::ErrorKind::Unsupported
        );
        assert!(matches!(
            unk_reader.take_error(),
            Some(ImgError::IoError {
                io_kind: IoErrorKind::NonSeekable,
                ..
            })
        ));

        // Over-reporting ByteSource fails closed without panicking.
        let mut bad = RecordingSource::new(vec![0u8; 32], true, false, usize::MAX);
        bad.overreport = true;
        let mut bad_reader = PrefixedSourceReader::new(&bad, Vec::new());
        let mut buf = [0u8; 8];
        assert!(bad_reader.read(&mut buf).is_err());
        assert!(matches!(
            bad_reader.take_error(),
            Some(ImgError::IoError {
                io_kind: IoErrorKind::InvalidData,
                offset: Some(0),
                ..
            })
        ));

        // Latched read_at error blocks subsequent reads/seeks and preserves the exact ImgError.
        let injected = ImgError::IoError {
            io_kind: IoErrorKind::TimedOut,
            message: "range timeout".to_owned(),
            offset: Some(16),
        };
        let mut failing = RecordingSource::new(vec![1u8; 64], true, true, usize::MAX);
        failing.fail_at = Some((16, injected.clone()));
        let mut fail_reader = SeekableSourceReader::new(&failing, vec![1u8; 16], 16);
        fail_reader.seek(SeekFrom::Start(16)).unwrap();
        assert_eq!(
            fail_reader.read(&mut buf).unwrap_err().kind(),
            std::io::ErrorKind::TimedOut
        );
        assert_eq!(
            fail_reader.seek(SeekFrom::Start(0)).unwrap_err().kind(),
            std::io::ErrorKind::TimedOut
        );
        assert_eq!(fail_reader.take_error(), Some(injected));
    }
}
