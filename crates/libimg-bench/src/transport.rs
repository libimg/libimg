use anyhow::{Context, Result, bail};
use libimg_bench_schema::{TransportMetrics, TransportProfile, TransportSpec};
use std::fs::File;
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Response, Server, StatusCode};

/// Pre-fault an in-memory buffer by touching one byte per 4 KiB page outside the timed loop.
pub fn prefault_bytes(buf: &[u8]) {
    let mut acc = 0u8;
    for i in (0..buf.len()).step_by(4096) {
        acc = acc.wrapping_add(buf[i]);
    }
    if let Some(&last) = buf.last() {
        acc = acc.wrapping_add(last);
    }
    black_box(acc);
}

/// Build `TransportMetrics` for a true zero-preload `T_stream` execution directly from `path`.
pub fn stat_stream_transport(path: &Path, theoretical_min_bytes: u64) -> Result<TransportMetrics> {
    let meta_len = std::fs::metadata(path)
        .with_context(|| format!("stating T_stream asset {}", path.display()))?
        .len();
    let t_min = theoretical_min_bytes.max(1);
    Ok(TransportMetrics {
        profile: TransportProfile::TStream,
        file_size_bytes: meta_len,
        bytes_read: meta_len,
        bytes_written: 0,
        file_fraction_read: 1.0,
        theoretical_min_bytes: t_min,
        read_amplification: Some((meta_len as f64) / (t_min as f64)),
        range_requests: 0,
        coalesced_ranges: 0,
        header_ingest_bytes: meta_len.min(65_536),
        seek_count: 0,
        backward_seeks: 0,
        redundant_tiles: 0,
        redundant_bytes: 0,
        fileopen_ns: 0,
        fileio_ns: 0,
    })
}

/// Non-seekable chunked stream reader (`T_stream`) tracking read bytes and I/O wall time.
pub struct ChunkedStreamReader<'a> {
    data: &'a [u8],
    pos: usize,
    chunk_bytes: usize,
    pub bytes_read: u64,
    pub fileio_ns: u64,
}

impl<'a> ChunkedStreamReader<'a> {
    pub fn new(data: &'a [u8], chunk_bytes: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_bytes: chunk_bytes.max(1),
            bytes_read: 0,
            fileio_ns: 0,
        }
    }
}

impl Read for ChunkedStreamReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let t0 = Instant::now();
        if self.pos >= self.data.len() || out.is_empty() {
            return Ok(0);
        }
        let avail = self.data.len() - self.pos;
        let to_copy = avail.min(out.len()).min(self.chunk_bytes);
        out[..to_copy].copy_from_slice(&self.data[self.pos..self.pos + to_copy]);
        self.pos += to_copy;
        self.bytes_read = self.bytes_read.saturating_add(to_copy as u64);
        self.fileio_ns = self
            .fileio_ns
            .saturating_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
        Ok(to_copy)
    }
}

/// Execute a transport read for `T_mem`, `T_stream`, `T_warm_fs`, `T_cold_ooc`, or `T_range_http`
/// and return the payload bytes alongside exact `TransportMetrics`.
pub fn load_via_transport(
    path: &Path,
    spec: &TransportSpec,
    theoretical_min_bytes: u64,
) -> Result<(Vec<u8>, TransportMetrics)> {
    let meta_len = std::fs::metadata(path)
        .with_context(|| format!("stating asset {}", path.display()))?
        .len();
    let t_min = theoretical_min_bytes.max(1);

    match spec.profile {
        TransportProfile::TMem => {
            let t_open = Instant::now();
            let bytes = std::fs::read(path)
                .with_context(|| format!("reading T_mem asset {}", path.display()))?;
            let open_ns = u64::try_from(t_open.elapsed().as_nanos()).unwrap_or(u64::MAX);
            prefault_bytes(&bytes);
            let len = bytes.len() as u64;
            let metrics = TransportMetrics {
                profile: TransportProfile::TMem,
                file_size_bytes: meta_len,
                bytes_read: len,
                bytes_written: 0,
                file_fraction_read: if meta_len > 0 {
                    (len as f64) / (meta_len as f64)
                } else {
                    1.0
                },
                theoretical_min_bytes: t_min,
                read_amplification: Some((len as f64) / (t_min as f64)),
                range_requests: 0,
                coalesced_ranges: 0,
                header_ingest_bytes: len.min(4096),
                seek_count: 0,
                backward_seeks: 0,
                redundant_tiles: 0,
                redundant_bytes: 0,
                fileopen_ns: open_ns,
                fileio_ns: 0,
            };
            Ok((bytes, metrics))
        }
        TransportProfile::TStream => {
            let raw = std::fs::read(path).with_context(|| {
                format!("loading backing bytes for T_stream {}", path.display())
            })?;
            let chunk = usize::try_from(spec.chunk_bytes.unwrap_or(65_536)).unwrap_or(65_536);
            let mut reader = ChunkedStreamReader::new(&raw, chunk);
            let mut out = Vec::with_capacity(raw.len());
            reader.read_to_end(&mut out)?;
            let bytes_read = reader.bytes_read;
            let metrics = TransportMetrics {
                profile: TransportProfile::TStream,
                file_size_bytes: meta_len,
                bytes_read,
                bytes_written: 0,
                file_fraction_read: if meta_len > 0 {
                    (bytes_read as f64) / (meta_len as f64)
                } else {
                    1.0
                },
                theoretical_min_bytes: t_min,
                read_amplification: Some((bytes_read as f64) / (t_min as f64)),
                range_requests: 0,
                coalesced_ranges: 0,
                header_ingest_bytes: bytes_read.min(4096),
                seek_count: 0,
                backward_seeks: 0,
                redundant_tiles: 0,
                redundant_bytes: 0,
                fileopen_ns: 0,
                fileio_ns: reader.fileio_ns,
            };
            Ok((out, metrics))
        }
        TransportProfile::TWarmFs => {
            // Ensure page cache warmth before timed read when requested.
            let _ = std::fs::read(path);
            let t_open = Instant::now();
            let mut f = File::open(path)
                .with_context(|| format!("opening T_warm_fs {}", path.display()))?;
            let open_ns = u64::try_from(t_open.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let t_io = Instant::now();
            let mut out = Vec::with_capacity(usize::try_from(meta_len).unwrap_or(0));
            f.read_to_end(&mut out)?;
            let io_ns = u64::try_from(t_io.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let bytes_read = out.len() as u64;
            let metrics = TransportMetrics {
                profile: TransportProfile::TWarmFs,
                file_size_bytes: meta_len,
                bytes_read,
                bytes_written: 0,
                file_fraction_read: if meta_len > 0 {
                    (bytes_read as f64) / (meta_len as f64)
                } else {
                    1.0
                },
                theoretical_min_bytes: t_min,
                read_amplification: Some((bytes_read as f64) / (t_min as f64)),
                range_requests: 0,
                coalesced_ranges: 0,
                header_ingest_bytes: bytes_read.min(4096),
                seek_count: 0,
                backward_seeks: 0,
                redundant_tiles: 0,
                redundant_bytes: 0,
                fileopen_ns: open_ns,
                fileio_ns: io_ns,
            };
            Ok((out, metrics))
        }
        TransportProfile::TColdOoc => {
            let t_open = Instant::now();
            let mut f = File::open(path)
                .with_context(|| format!("opening T_cold_ooc {}", path.display()))?;
            let open_ns = u64::try_from(t_open.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if spec.cold_evict {
                drop_file_page_cache(&f, meta_len);
                let _ = f.seek(SeekFrom::Start(0));
            }
            let t_io = Instant::now();
            let mut out = Vec::with_capacity(usize::try_from(meta_len).unwrap_or(0));
            f.read_to_end(&mut out)?;
            let io_ns = u64::try_from(t_io.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let bytes_read = out.len() as u64;
            let metrics = TransportMetrics {
                profile: TransportProfile::TColdOoc,
                file_size_bytes: meta_len,
                bytes_read,
                bytes_written: 0,
                file_fraction_read: if meta_len > 0 {
                    (bytes_read as f64) / (meta_len as f64)
                } else {
                    1.0
                },
                theoretical_min_bytes: t_min,
                read_amplification: Some((bytes_read as f64) / (t_min as f64)),
                range_requests: 0,
                coalesced_ranges: 0,
                header_ingest_bytes: bytes_read.min(4096),
                seek_count: 0,
                backward_seeks: 0,
                redundant_tiles: 0,
                redundant_bytes: 0,
                fileopen_ns: open_ns,
                fileio_ns: io_ns,
            };
            Ok((out, metrics))
        }
        TransportProfile::TRangeHttp => {
            let backing = std::fs::read(path)
                .with_context(|| format!("loading asset for T_range_http {}", path.display()))?;
            let server = LoopbackRangeServer::start(backing, spec.rtt_ms)?;
            let client = RangeHttpClient::new(server.base_url());
            let t_open = Instant::now();
            let total_len = client.head_len()?;
            let open_ns = u64::try_from(t_open.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let t_io = Instant::now();
            let chunk_size = spec.chunk_bytes.unwrap_or(total_len.max(1));
            let mut out = Vec::with_capacity(usize::try_from(total_len).unwrap_or(0));
            let mut off = 0u64;
            while off < total_len {
                let end = off.saturating_add(chunk_size).min(total_len) - 1;
                let part = client.get_range(off, end)?;
                out.extend_from_slice(&part);
                off = end.saturating_add(1);
            }
            let io_ns = u64::try_from(t_io.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let mut metrics = server.snapshot_metrics(t_min);
            metrics.fileopen_ns = open_ns;
            metrics.fileio_ns = io_ns;
            Ok((out, metrics))
        }
    }
}

/// Coalesced HTTP Range preflight (`T_range_http` + `range_coalesce` operation).
/// Uses `libimg::RangeCoalescer` to coalesce nearby header/metadata byte spans and fetches
/// strictly the coalesced ranges via `LoopbackRangeServer`.
pub fn load_coalesced_range_preflight(
    path: &Path,
    spec: &TransportSpec,
) -> Result<(Vec<u8>, TransportMetrics)> {
    let backing = std::fs::read(path)
        .with_context(|| format!("loading asset for T_range_http {}", path.display()))?;
    let server = LoopbackRangeServer::start(backing, spec.rtt_ms)?;
    let client = RangeHttpClient::new(server.base_url());
    let t_open = Instant::now();
    let total_len = client.head_len()?;
    let open_ns = u64::try_from(t_open.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let max_gap = spec.coalesce_max_gap_bytes;
    let coalescer = libimg::RangeCoalescer {
        max_gap,
        max_span: 4 * 1024 * 1024,
        align: 1,
    };
    let mut ranges = Vec::new();
    let mut requested_sum = 0u64;
    if total_len > 65_536 {
        ranges.push(libimg::ByteRange::new(0, 32_768)?);
        ranges.push(libimg::ByteRange::new(34_816, 65_536 - 34_816)?);
        requested_sum = 32_768 + (65_536 - 34_816);
    } else if total_len > 0 {
        let head_len = total_len.min(65_536);
        ranges.push(libimg::ByteRange::new(0, head_len)?);
        requested_sum = head_len;
    }
    let spans = coalescer.plan(&ranges, Some(total_len))?;

    let t_io = Instant::now();
    let mut out = Vec::new();
    for span in &spans {
        if span.len > 0 {
            let end_inclusive = span.offset.saturating_add(span.len).saturating_sub(1);
            let part = client.get_range(span.offset, end_inclusive)?;
            let start_us = usize::try_from(span.offset).unwrap_or(0);
            if start_us == out.len() {
                out.extend_from_slice(&part);
            } else {
                let end_us = start_us.saturating_add(part.len());
                if end_us > out.len() {
                    out.resize(end_us, 0);
                }
                out[start_us..start_us + part.len()].copy_from_slice(&part);
            }
        }
    }
    let io_ns = u64::try_from(t_io.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let mut metrics = server.snapshot_metrics(requested_sum.max(1));
    metrics.coalesced_ranges = u64::try_from(spans.len()).unwrap_or(u64::MAX);
    metrics.fileopen_ns = open_ns;
    metrics.fileio_ns = io_ns;
    Ok((out, metrics))
}

/// Safe `posix_fadvise(..., POSIX_FADV_DONTNEED)` wrapper (or `F_NOCACHE` on
/// Apple platforms, which lack `posix_fadvise`) using `rustix` (zero `unsafe`).
pub fn drop_file_page_cache(file: &File, len: u64) {
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        let _ = rustix::fs::fadvise(
            file,
            0,
            std::num::NonZeroU64::new(len),
            rustix::fs::Advice::DontNeed,
        );
    }
    #[cfg(target_vendor = "apple")]
    {
        let _ = len;
        let _ = rustix::fs::fcntl_nocache(file, true);
    }
    #[cfg(not(unix))]
    {
        let _ = (file, len);
    }
}

#[derive(Debug, Default)]
struct ServerCounters {
    bytes_read: AtomicU64,
    range_requests: AtomicU64,
    header_ingest_bytes: AtomicU64,
    seek_count: AtomicU64,
    backward_seeks: AtomicU64,
    last_end_offset: Mutex<Option<u64>>,
    covered_intervals: Mutex<Vec<(u64, u64)>>,
}

/// Deterministic local loopback HTTP/1.1 range server backed by `tiny_http`.
pub struct LoopbackRangeServer {
    addr: String,
    file_size_bytes: u64,
    counters: Arc<ServerCounters>,
    coalesced_ranges: AtomicU64,
    shutdown: Arc<AtomicBool>,
    server: Arc<Server>,
    handle: Option<JoinHandle<()>>,
}

impl LoopbackRangeServer {
    pub fn start(payload: Vec<u8>, rtt_ms: f64) -> Result<Self> {
        let server = Arc::new(
            Server::http("127.0.0.1:0").map_err(|e| anyhow::anyhow!("tiny_http bind: {e}"))?,
        );
        let addr = server.server_addr().to_string();
        let file_size_bytes = payload.len() as u64;
        let payload = Arc::new(payload);
        let counters = Arc::new(ServerCounters::default());
        let shutdown = Arc::new(AtomicBool::new(false));
        let rtt = if rtt_ms > 0.0 && rtt_ms.is_finite() {
            Duration::from_secs_f64(rtt_ms / 1000.0)
        } else {
            Duration::ZERO
        };

        let srv_ref = Arc::clone(&server);
        let cnt_ref = Arc::clone(&counters);
        let stop_ref = Arc::clone(&shutdown);
        let data_ref = Arc::clone(&payload);

        let handle = thread::spawn(move || {
            while !stop_ref.load(Ordering::Relaxed) {
                let req = match srv_ref.recv_timeout(Duration::from_millis(50)) {
                    Ok(Some(r)) => r,
                    Ok(None) => continue,
                    Err(_) => break,
                };
                if !rtt.is_zero() {
                    thread::sleep(rtt);
                }

                let method = req.method().clone();
                let range_hdr = req
                    .headers()
                    .iter()
                    .find(|h| h.field.equiv("Range"))
                    .map(|h| h.value.as_str().to_string());

                let accept_ranges =
                    Header::from_bytes(&b"Accept-Ranges"[..], &b"bytes"[..]).expect("valid header");

                if method == Method::Head {
                    let len_hdr = Header::from_bytes(
                        &b"Content-Length"[..],
                        data_ref.len().to_string().as_bytes(),
                    )
                    .expect("valid header");
                    let resp = Response::empty(StatusCode(200))
                        .with_header(accept_ranges)
                        .with_header(len_hdr)
                        .with_chunked_threshold(usize::MAX);
                    let _ = req.respond(resp);
                    continue;
                }

                if let Some(raw_range) = range_hdr {
                    if let Some((start, end)) = parse_http_byte_range(&raw_range, data_ref.len()) {
                        let s_usize = usize::try_from(start).unwrap_or(0);
                        let e_usize = usize::try_from(end).unwrap_or(0);
                        let slice = &data_ref[s_usize..=e_usize];
                        let len = slice.len() as u64;
                        cnt_ref.range_requests.fetch_add(1, Ordering::Relaxed);
                        cnt_ref.bytes_read.fetch_add(len, Ordering::Relaxed);
                        if start < 4096 {
                            let h_end = end.min(4095);
                            cnt_ref
                                .header_ingest_bytes
                                .fetch_add(h_end - start + 1, Ordering::Relaxed);
                        }
                        if let Ok(mut prev) = cnt_ref.last_end_offset.lock() {
                            if let Some(p) = *prev {
                                if start != p {
                                    cnt_ref.seek_count.fetch_add(1, Ordering::Relaxed);
                                }
                                if start < p {
                                    cnt_ref.backward_seeks.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            *prev = Some(end + 1);
                        }
                        if let Ok(mut ivs) = cnt_ref.covered_intervals.lock() {
                            ivs.push((start, end + 1));
                        }

                        let cr = Header::from_bytes(
                            &b"Content-Range"[..],
                            format!("bytes {start}-{end}/{}", data_ref.len()).as_bytes(),
                        )
                        .expect("valid header");
                        let resp = Response::from_data(slice.to_vec())
                            .with_status_code(StatusCode(206))
                            .with_header(accept_ranges)
                            .with_header(cr)
                            .with_chunked_threshold(usize::MAX);
                        let _ = req.respond(resp);
                    } else {
                        let cr = Header::from_bytes(
                            &b"Content-Range"[..],
                            format!("bytes */{}", data_ref.len()).as_bytes(),
                        )
                        .expect("valid header");
                        let resp = Response::empty(StatusCode(416)).with_header(cr);
                        let _ = req.respond(resp);
                    }
                } else {
                    let len = data_ref.len() as u64;
                    cnt_ref.bytes_read.fetch_add(len, Ordering::Relaxed);
                    cnt_ref
                        .header_ingest_bytes
                        .fetch_add(len.min(4096), Ordering::Relaxed);
                    if let Ok(mut ivs) = cnt_ref.covered_intervals.lock() {
                        ivs.push((0, len));
                    }
                    let resp = Response::from_data(data_ref.as_ref().clone())
                        .with_status_code(StatusCode(200))
                        .with_header(accept_ranges)
                        .with_chunked_threshold(usize::MAX);
                    let _ = req.respond(resp);
                }
            }
        });

        Ok(Self {
            addr,
            file_size_bytes,
            counters,
            coalesced_ranges: AtomicU64::new(0),
            shutdown,
            server,
            handle: Some(handle),
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://{}/asset", self.addr)
    }

    pub fn record_coalesced_ranges(&self, count: u64) {
        self.coalesced_ranges.fetch_add(count, Ordering::Relaxed);
    }

    pub fn snapshot_metrics(&self, theoretical_min_bytes: u64) -> TransportMetrics {
        let bytes_read = self.counters.bytes_read.load(Ordering::Relaxed);
        let range_requests = self.counters.range_requests.load(Ordering::Relaxed);
        let seek_count = self.counters.seek_count.load(Ordering::Relaxed);
        let backward_seeks = self.counters.backward_seeks.load(Ordering::Relaxed);
        let header_ingest_bytes = self.counters.header_ingest_bytes.load(Ordering::Relaxed);

        let unique_bytes = if let Ok(ivs) = self.counters.covered_intervals.lock() {
            merged_interval_coverage(&ivs)
        } else {
            bytes_read
        };
        let redundant_bytes = bytes_read.saturating_sub(unique_bytes);
        let t_min = theoretical_min_bytes.max(1);
        let file_fraction_read = if self.file_size_bytes > 0 {
            (bytes_read as f64) / (self.file_size_bytes as f64)
        } else {
            0.0
        };

        TransportMetrics {
            profile: TransportProfile::TRangeHttp,
            file_size_bytes: self.file_size_bytes,
            bytes_read,
            bytes_written: 0,
            file_fraction_read,
            theoretical_min_bytes: t_min,
            read_amplification: Some((bytes_read as f64) / (t_min as f64)),
            range_requests,
            coalesced_ranges: self.coalesced_ranges.load(Ordering::Relaxed),
            header_ingest_bytes,
            seek_count,
            backward_seeks,
            redundant_tiles: 0,
            redundant_bytes,
            fileopen_ns: 0,
            fileio_ns: 0,
        }
    }
}

impl Drop for LoopbackRangeServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.server.unblock();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub fn parse_http_byte_range(hdr: &str, total_len: usize) -> Option<(u64, u64)> {
    if total_len == 0 {
        return None;
    }
    let spec = hdr.trim().strip_prefix("bytes=")?;
    let (s_str, e_str) = spec.split_once('-')?;
    let total = total_len as u64;
    if s_str.is_empty() {
        // Suffix byte range `-N`
        let suffix = e_str.trim().parse::<u64>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total.saturating_sub(suffix);
        return Some((start, total - 1));
    }
    let start = s_str.trim().parse::<u64>().ok()?;
    if start >= total {
        return None;
    }
    let end = if e_str.trim().is_empty() {
        total - 1
    } else {
        e_str.trim().parse::<u64>().ok()?.min(total - 1)
    };
    (start <= end).then_some((start, end))
}

fn merged_interval_coverage(intervals: &[(u64, u64)]) -> u64 {
    if intervals.is_empty() {
        return 0;
    }
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();
    let mut total = 0u64;
    let mut cur_s = sorted[0].0;
    let mut cur_e = sorted[0].1;
    for &(s, e) in &sorted[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total = total.saturating_add(cur_e.saturating_sub(cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    total.saturating_add(cur_e.saturating_sub(cur_s))
}

/// Coalesce nearby byte intervals `[start, end_excl)` when gap <= `max_gap_bytes`.
pub fn coalesce_byte_ranges(ranges: &[(u64, u64)], max_gap_bytes: u64) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut merged = Vec::new();
    let mut cur = sorted[0];
    for &(s, e) in &sorted[1..] {
        if s <= cur.1.saturating_add(max_gap_bytes) {
            cur.1 = cur.1.max(e);
        } else {
            merged.push(cur);
            cur = (s, e);
        }
    }
    merged.push(cur);
    merged
}

/// HTTP range client backed by `ureq`.
pub struct RangeHttpClient {
    url: String,
    agent: ureq::Agent,
}

impl RangeHttpClient {
    pub fn new(url: String) -> Self {
        let cfg = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .build();
        Self {
            url,
            agent: cfg.into(),
        }
    }

    pub fn head_len(&self) -> Result<u64> {
        let resp = self
            .agent
            .head(&self.url)
            .call()
            .with_context(|| format!("HTTP HEAD {}", self.url))?;
        let cl = resp
            .headers()
            .get("Content-Length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .context("missing or invalid Content-Length on HEAD response")?;
        Ok(cl)
    }

    pub fn get_range(&self, start: u64, end_inclusive: u64) -> Result<Vec<u8>> {
        if start > end_inclusive {
            bail!("invalid HTTP range {start}-{end_inclusive}");
        }
        let mut resp = self
            .agent
            .get(&self.url)
            .header("Range", format!("bytes={start}-{end_inclusive}"))
            .call()
            .with_context(|| format!("HTTP GET Range {start}-{end_inclusive}"))?;
        let bytes = resp
            .body_mut()
            .read_to_vec()
            .context("reading HTTP range body")?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_range_http_counts_bytes_requests_seeks_and_rtt() {
        let payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let srv = LoopbackRangeServer::start(payload.clone(), 5.0).unwrap();
        let client = RangeHttpClient::new(srv.base_url());
        assert_eq!(client.head_len().unwrap(), 4096);

        let r1 = client.get_range(0, 127).unwrap();
        assert_eq!(r1, &payload[0..128]);
        let r2 = client.get_range(256, 511).unwrap();
        assert_eq!(r2, &payload[256..512]);
        // Backward seek overlapping [0..128)
        let r3 = client.get_range(64, 191).unwrap();
        assert_eq!(r3, &payload[64..192]);

        let metrics = srv.snapshot_metrics(448);
        assert_eq!(metrics.profile, TransportProfile::TRangeHttp);
        assert_eq!(metrics.file_size_bytes, 4096);
        assert_eq!(metrics.range_requests, 3);
        assert_eq!(metrics.bytes_read, 128 + 256 + 128);
        assert_eq!(metrics.seek_count, 2);
        assert_eq!(metrics.backward_seeks, 1);
        assert_eq!(metrics.redundant_bytes, 64);
        assert!(metrics.read_amplification.unwrap() > 1.0);
    }

    #[test]
    fn loopback_range_http_large_head_preserves_content_length() {
        let payload = vec![0xA5u8; 100_000];
        let srv = LoopbackRangeServer::start(payload.clone(), 0.0).unwrap();
        let client = RangeHttpClient::new(srv.base_url());
        assert_eq!(client.head_len().unwrap(), 100_000);
        let full = client.get_range(0, 99_999).unwrap();
        assert_eq!(full.len(), 100_000);
    }

    #[test]
    fn coalesce_ranges_merges_within_gap() {
        let merged = coalesce_byte_ranges(&[(0, 100), (120, 200), (500, 600)], 32);
        assert_eq!(merged, vec![(0, 200), (500, 600)]);
    }
}
