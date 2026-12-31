#![forbid(unsafe_code)]

//! Shared strict budgets, invariant assertions, and bounded I/O adapters for `libimg` fuzz targets.

use std::io::{self, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};

use libimg_codec::{CodecFormat, DecodedImage, PreflightReport};
use libimg_core::{ImgError, ImgResult, IoErrorKind, ResourceBudget};
use libimg_io::ByteSource;

/// Hard input cap for raw container fuzz targets (allows inputs well past the 64 KiB header window).
pub const MAX_FUZZ_INPUT_BYTES: usize = 2 * 1024 * 1024;

/// Hard input cap for chunked streaming parity fuzzing (4x `PREFLIGHT_HEADER_WINDOW`).
pub const MAX_STREAM_FUZZ_INPUT_BYTES: usize = 256 * 1024;

/// Hard input cap for raw DAG / MCP text fuzzing.
pub const MAX_AGENT_FUZZ_INPUT_BYTES: usize = 64 * 1024;

/// Hard input cap for `libimg-ai` (SafeTensors, `ModelManifest`, CLIP BPE) fuzzing.
pub const MAX_AI_FUZZ_INPUT_BYTES: usize = 64 * 1024;

/// Hard input cap for `libimg-ops::lut` (`.cube`, `.3dl`, `.csp`) parser fuzzing.
pub const MAX_LUT_FUZZ_INPUT_BYTES: usize = 128 * 1024;

/// Hard input cap for ICC, XMP/sidecar, DCP, opcode-list, and ZIP/EIP fuzzing.
pub const MAX_META_FUZZ_INPUT_BYTES: usize = 128 * 1024;

/// Hard input cap for `libimg-wasm` / `libimg-ffi` / `libimg-py` boundary fuzzing.
pub const MAX_BOUNDARY_FUZZ_INPUT_BYTES: usize = 64 * 1024;

/// Truncate `s` to at most `max_bytes` on a valid UTF-8 char boundary (MSRV 1.90 safe).
pub fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// All 19 container-capable codec formats (including `CodecFormat::Raw` for vendor camera RAW
/// containers; headerless Bayer bytes return `UnsupportedFeature` from `decode_bytes_as`).
pub const CONTAINER_FORMATS: [CodecFormat; 19] = [
    CodecFormat::Png,
    CodecFormat::Jpeg,
    CodecFormat::Pnm,
    CodecFormat::Qoi,
    CodecFormat::Tiff,
    CodecFormat::Webp,
    CodecFormat::Exr,
    CodecFormat::Gif,
    CodecFormat::Dng,
    CodecFormat::Bmp,
    CodecFormat::Tga,
    CodecFormat::Hdr,
    CodecFormat::Ico,
    CodecFormat::Avif,
    CodecFormat::Farbfeld,
    CodecFormat::Dds,
    CodecFormat::Psd,
    CodecFormat::Raw,
    CodecFormat::Jxl,
];

/// Strict default fuzz budget (`max_dims <= 2048x2048`, `max_live_bytes <= 16 MiB`).
pub fn fuzz_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 2048,
        max_height: 2048,
        max_pixels: 512 * 512,
        max_live_bytes: 16 * 1024 * 1024,
        max_total_bytes: 32 * 1024 * 1024,
        max_wall_ms: 2_000,
        max_frames: 16,
        max_ifd_entries: 256,
        max_scans: 16,
        max_decompressed_ratio: 64,
        max_chunk_bytes: 4 * 1024 * 1024,
        max_recursion_depth: 16,
        max_bytes_read: 4 * 1024 * 1024,
        max_range_requests: 4_096,
        max_metadata_bytes: 256 * 1024,
        max_tile_count: 256,
    }
}

/// Tighter fuzz budget to stress rejection paths on small headers and metadata.
pub fn tight_fuzz_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 16_384,
        max_live_bytes: 512 * 1024,
        max_total_bytes: 1024 * 1024,
        max_wall_ms: 1_000,
        max_frames: 4,
        max_ifd_entries: 32,
        max_scans: 4,
        max_decompressed_ratio: 16,
        max_chunk_bytes: 128 * 1024,
        max_recursion_depth: 4,
        max_bytes_read: 256 * 1024,
        max_range_requests: 512,
        max_metadata_bytes: 1024,
        max_tile_count: 16,
    }
}

/// Strict budget for `Pipeline` execution and `libimg-agent` DAG/MCP fuzzing.
pub fn pipeline_fuzz_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 128,
        max_height: 128,
        max_pixels: 16_384,
        max_live_bytes: 8 * 1024 * 1024,
        max_total_bytes: 16 * 1024 * 1024,
        max_wall_ms: 2_000,
        max_frames: 8,
        max_ifd_entries: 64,
        max_scans: 8,
        max_decompressed_ratio: 64,
        max_chunk_bytes: 1024 * 1024,
        max_recursion_depth: 12,
        max_bytes_read: 1024 * 1024,
        max_range_requests: 1_024,
        max_metadata_bytes: 64 * 1024,
        max_tile_count: 64,
    }
}

/// Bounded budget for `libimg-ai` and `libimg-ops::lut` parser fuzzing.
pub fn parser_fuzz_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 16_384,
        max_live_bytes: 256 * 1024,
        max_total_bytes: 512 * 1024,
        max_wall_ms: 1_000,
        max_frames: 4,
        max_ifd_entries: 32,
        max_scans: 4,
        max_decompressed_ratio: 16,
        max_chunk_bytes: 128 * 1024,
        max_recursion_depth: 8,
        max_bytes_read: 128 * 1024,
        max_range_requests: 256,
        max_metadata_bytes: 64 * 1024,
        max_tile_count: 16,
    }
}

/// Derive a valid, tightly clamped [`ResourceBudget`] from leading fuzzer bytes so
/// rejection boundaries are exercised without ever allowing large allocations.
pub fn clamped_parser_budget(seed: &[u8]) -> ResourceBudget {
    let b = |i: usize, default: u8| -> u64 { u64::from(seed.get(i).copied().unwrap_or(default)) };
    let max_live_bytes = (b(0, 8) + 1) * 64; // 64 B ..= 16 KiB
    let max_total_bytes = max_live_bytes.saturating_add(b(1, 8) * 64); // >= max_live_bytes, <= ~32 KiB
    let max_metadata_bytes = (b(2, 4) + 1) * 32; // 32 B ..= 8 KiB
    let max_bytes_read = (b(3, 16) + 1) * 64; // 64 B ..= 16 KiB
    ResourceBudget {
        max_live_bytes,
        max_total_bytes,
        max_metadata_bytes,
        max_bytes_read,
        ..tight_fuzz_budget()
    }
}

/// Verify that an accepted [`PreflightReport`] honors every enforced field of `budget`.
pub fn assert_preflight_within_budget(report: &PreflightReport, budget: &ResourceBudget) {
    if let Some(w) = report.width {
        assert!(
            w <= budget.max_width,
            "preflight width {w} > max_width {} ({report:?})",
            budget.max_width
        );
    }
    if let Some(h) = report.height {
        assert!(
            h <= budget.max_height,
            "preflight height {h} > max_height {} ({report:?})",
            budget.max_height
        );
    }
    if let (Some(w), Some(h)) = (report.width, report.height) {
        let px = u64::from(w) * u64::from(h);
        assert!(
            px <= budget.max_pixels,
            "preflight pixels {px} > max_pixels {} ({report:?})",
            budget.max_pixels
        );
    }
    assert!(
        report.estimated_live_bytes <= budget.max_live_bytes,
        "preflight estimated_live_bytes {} > max_live_bytes {} ({report:?})",
        report.estimated_live_bytes,
        budget.max_live_bytes
    );
    assert!(
        report.frames <= budget.max_frames,
        "preflight frames {} > max_frames {} ({report:?})",
        report.frames,
        budget.max_frames
    );
    assert!(
        report.progressive_scans <= budget.max_scans,
        "preflight scans {} > max_scans {} ({report:?})",
        report.progressive_scans,
        budget.max_scans
    );
    assert!(
        report.metadata_bytes <= budget.max_metadata_bytes,
        "preflight metadata_bytes {} > max_metadata_bytes {} ({report:?})",
        report.metadata_bytes,
        budget.max_metadata_bytes
    );
}

/// Verify that a decoded image has consistent `spec`/`data` and honors `budget`.
pub fn assert_decoded_within_budget(img: &DecodedImage, budget: &ResourceBudget) {
    assert!(
        img.spec.width > 0 && img.spec.width <= budget.max_width,
        "decoded width {} out of 1..={}",
        img.spec.width,
        budget.max_width
    );
    assert!(
        img.spec.height > 0 && img.spec.height <= budget.max_height,
        "decoded height {} out of 1..={}",
        img.spec.height,
        budget.max_height
    );
    let px = u64::from(img.spec.width) * u64::from(img.spec.height);
    assert!(
        px <= budget.max_pixels,
        "decoded pixels {px} > max_pixels {}",
        budget.max_pixels
    );
    let expected = img
        .spec
        .buffer_bytes()
        .expect("decoded ImageSpec must compute buffer_bytes");
    assert_eq!(
        img.data.len(),
        expected,
        "decoded data len {} != spec buffer_bytes {expected}",
        img.data.len()
    );
    assert!(
        (img.data.len() as u64) <= budget.max_live_bytes,
        "decoded data len {} > max_live_bytes {}",
        img.data.len(),
        budget.max_live_bytes
    );
}

/// Normalize an arbitrary interrupt cadence so `1` can never cause an infinite `EINTR` loop.
#[inline]
pub const fn sanitize_interrupt_every(raw: u8) -> usize {
    if raw == 0 { 0 } else { (raw as usize % 16) + 2 }
}

/// Non-seekable `Read` adapter cycling through a fixed positive chunk-size schedule and
/// optionally injecting `io::ErrorKind::Interrupted` (never on consecutive calls).
pub struct ScheduledReader<'a> {
    data: &'a [u8],
    pos: usize,
    schedule: [usize; 4],
    step: usize,
    interrupt_every: usize,
    calls: usize,
}

impl<'a> ScheduledReader<'a> {
    pub fn new(data: &'a [u8], schedule: [usize; 4], interrupt_every: usize) -> Self {
        let schedule = schedule.map(|c| c.max(1));
        let interrupt_every = if interrupt_every == 1 {
            2
        } else {
            interrupt_every
        };
        Self {
            data,
            pos: 0,
            schedule,
            step: 0,
            interrupt_every,
            calls: 0,
        }
    }
}

impl Read for ScheduledReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.data.len() {
            return Ok(0);
        }
        self.calls = self.calls.saturating_add(1);
        if self.interrupt_every >= 2 && self.calls.is_multiple_of(self.interrupt_every) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "synthetic fuzz EINTR",
            ));
        }
        let chunk = self.schedule[self.step % self.schedule.len()];
        self.step = self.step.wrapping_add(1);
        let rem = self.data.len() - self.pos;
        let n = rem.min(buf.len()).min(chunk);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Seekable `Read + Seek` adapter with the same scheduled short reads as [`ScheduledReader`].
pub struct ScheduledSeekReader<'a> {
    inner: ScheduledReader<'a>,
    cursor: u64,
}

impl<'a> ScheduledSeekReader<'a> {
    pub fn new(data: &'a [u8], schedule: [usize; 4], interrupt_every: usize) -> Self {
        Self {
            inner: ScheduledReader::new(data, schedule, interrupt_every),
            cursor: 0,
        }
    }
}

impl Read for ScheduledSeekReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.cursor >= self.inner.data.len() as u64 {
            return Ok(0);
        }
        self.inner.pos = self.cursor as usize;
        let n = self.inner.read(buf)?;
        self.cursor = self.cursor.saturating_add(n as u64);
        Ok(n)
    }
}

impl Seek for ScheduledSeekReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let (base, offset) = match pos {
            SeekFrom::Start(n) => {
                self.cursor = n;
                return Ok(n);
            }
            SeekFrom::End(n) => (self.inner.data.len() as u64, n),
            SeekFrom::Current(n) => (self.cursor, n),
        };
        let next = base
            .checked_add_signed(offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before byte 0"))?;
        self.cursor = next;
        Ok(next)
    }
}

/// Seekable, non-resident (`as_slice() == None`) [`ByteSource`] returning scheduled short reads
/// to exercise `ImgContext::decode_source` and `libimg-raw` range-read paths.
pub struct ChunkedByteSource<'a> {
    data: &'a [u8],
    reported_len: Option<u64>,
    schedule: [usize; 4],
    interrupt_every: usize,
    calls: AtomicUsize,
    steps: AtomicUsize,
}

impl<'a> ChunkedByteSource<'a> {
    pub fn new(
        data: &'a [u8],
        reported_len: Option<u64>,
        schedule: [usize; 4],
        interrupt_every: usize,
    ) -> Self {
        let schedule = schedule.map(|c| c.max(1));
        let interrupt_every = if interrupt_every == 1 {
            2
        } else {
            interrupt_every
        };
        Self {
            data,
            reported_len,
            schedule,
            interrupt_every,
            calls: AtomicUsize::new(0),
            steps: AtomicUsize::new(0),
        }
    }
}

impl ByteSource for ChunkedByteSource<'_> {
    fn len(&self) -> Option<u64> {
        self.reported_len
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> ImgResult<usize> {
        if buf.is_empty() || offset >= self.data.len() as u64 {
            return Ok(0);
        }
        let call = self.calls.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if self.interrupt_every >= 2 && call.is_multiple_of(self.interrupt_every) {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::Interrupted,
                message: "synthetic fuzz EINTR".to_owned(),
                offset: Some(offset),
            });
        }
        let step = self.steps.fetch_add(1, Ordering::Relaxed);
        let chunk = self.schedule[step % self.schedule.len()];
        let start = offset as usize;
        let n = (self.data.len() - start).min(buf.len()).min(chunk);
        buf[..n].copy_from_slice(&self.data[start..start + n]);
        Ok(n)
    }
}
