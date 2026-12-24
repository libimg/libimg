use libimg_core::{ImgError, ImgResult, IoErrorKind, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::meter::IoMeter;
use crate::source::ByteSource;

/// Maximum supported alignment granularity (`64 MiB`) for [`RangeCoalescer`].
pub const MAX_COALESCE_ALIGN: u64 = 64 * 1024 * 1024;

/// Explicit byte range `[offset, offset + len)` with overflow-checked bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

impl ByteRange {
    /// Construct a [`ByteRange`], verifying `offset + len` does not overflow `u64`.
    pub fn new(offset: u64, len: u64) -> ImgResult<Self> {
        let range = Self { offset, len };
        let _ = range.end()?;
        Ok(range)
    }

    /// Checked exclusive end offset (`offset + len`).
    pub fn end(&self) -> ImgResult<u64> {
        self.offset
            .checked_add(self.len)
            .ok_or_else(|| ImgError::overflow("byte_range_end", Some(self.offset), Some(self.len)))
    }

    /// Returns `true` when `len == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Mapping from an original input range index into a [`CoalescedSpan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpanMember {
    pub input_index: usize,
    pub offset_in_span: usize,
    pub len: usize,
}

/// Single merged read request covering one or more input [`ByteRange`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedSpan {
    pub offset: u64,
    pub len: u64,
    /// Exclusive byte offset of the highest raw requested byte within this span.
    pub required_end: u64,
    pub useful_bytes: u64,
    pub wasted_gap_bytes: u64,
    pub members: Vec<SpanMember>,
}

/// Policy for sorting and merging adjacent positional range reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeCoalescer {
    /// Maximum unrequested gap (in bytes) tolerated between adjacent ranges when merging.
    pub max_gap: u64,
    /// Maximum total byte length of a single merged span (`0` disables multi-range merging).
    pub max_span: u64,
    /// Alignment granularity in bytes (`<= 1` means unaligned).
    pub align: u64,
}

impl Default for RangeCoalescer {
    fn default() -> Self {
        Self {
            max_gap: 16 * 1024,
            max_span: 4 * 1024 * 1024,
            align: 1,
        }
    }
}

impl RangeCoalescer {
    /// Zero-gap coalescer suitable for zero-copy slice/memory sources.
    pub const fn zero_copy() -> Self {
        Self {
            max_gap: 0,
            max_span: 1024 * 1024,
            align: 1,
        }
    }

    /// Local NVMe / OPFS coalescing profile (`4 KiB` aligned, `16 KiB` gap).
    pub const fn local_nvme() -> Self {
        Self {
            max_gap: 16 * 1024,
            max_span: 4 * 1024 * 1024,
            align: 4096,
        }
    }

    /// HTTP/2 & browser `fetch` + `Range` coalescing profile (`64 KiB` gap, `4 MiB` span).
    pub const fn http_range() -> Self {
        Self {
            max_gap: 64 * 1024,
            max_span: 4 * 1024 * 1024,
            align: 1,
        }
    }

    /// Build a sorted, merged coalescing plan for `ranges`, validating all bounds for overflow.
    pub fn plan(
        &self,
        ranges: &[ByteRange],
        source_len: Option<u64>,
    ) -> ImgResult<Vec<CoalescedSpan>> {
        if self.align > 1 && (!self.align.is_power_of_two() || self.align > MAX_COALESCE_ALIGN) {
            return Err(ImgError::malformed_bounds(
                "RangeCoalescer align must be 0, 1, or a power of two <= 64 MiB",
                None,
                MAX_COALESCE_ALIGN,
                self.align,
            ));
        }

        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        let align = self.align.max(1);
        let mut items = Vec::with_capacity(ranges.len());

        for (idx, r) in ranges.iter().enumerate() {
            let raw_end = r.end()?;
            if r.len == 0 {
                continue;
            }
            if usize::try_from(r.len).is_err() {
                return Err(ImgError::overflow("range_len_usize", Some(r.len), None));
            }
            let aligned_start = if align > 1 {
                (r.offset / align) * align
            } else {
                r.offset
            };
            let aligned_end = if align > 1 {
                let rem = raw_end % align;
                let padded = if rem == 0 {
                    raw_end
                } else {
                    raw_end.checked_add(align - rem).ok_or_else(|| {
                        ImgError::overflow("range_align_end", Some(raw_end), Some(align - rem))
                    })?
                };
                match source_len {
                    Some(total) if raw_end <= total => padded.min(total),
                    _ => padded,
                }
            } else {
                raw_end
            };

            items.push(PlannedItem {
                input_index: idx,
                raw_start: r.offset,
                raw_end,
                aligned_start,
                aligned_end,
            });
        }

        if items.is_empty() {
            return Ok(Vec::new());
        }

        items.sort_by(|a, b| {
            a.aligned_start
                .cmp(&b.aligned_start)
                .then_with(|| a.aligned_end.cmp(&b.aligned_end))
                .then_with(|| a.input_index.cmp(&b.input_index))
        });

        let mut spans: Vec<CoalescedSpan> = Vec::new();
        let mut group_start_idx = 0;

        while group_start_idx < items.len() {
            let mut span_start = items[group_start_idx].aligned_start;
            let mut span_end = items[group_start_idx].aligned_end;
            let mut group_end_idx = group_start_idx + 1;

            while group_end_idx < items.len() {
                let next = &items[group_end_idx];
                let candidate_end = span_end.max(next.aligned_end);
                let gap = next.aligned_start.saturating_sub(span_end);
                let candidate_span_len = candidate_end - span_start;

                let within_gap = gap <= self.max_gap;
                let within_span = if candidate_end <= span_end {
                    true
                } else if self.max_span == 0 {
                    // Only coalesce true overlaps/adjacent ranges when max_span == 0.
                    next.aligned_start <= span_end
                } else {
                    candidate_span_len <= self.max_span
                };

                if within_gap && within_span {
                    span_start = span_start.min(next.aligned_start);
                    span_end = candidate_end;
                    group_end_idx += 1;
                } else {
                    break;
                }
            }

            let span_len = span_end - span_start;
            if usize::try_from(span_len).is_err() {
                return Err(ImgError::overflow(
                    "coalesced_span_usize",
                    Some(span_len),
                    None,
                ));
            }

            // Compute exact union of raw requested intervals inside this span for accurate
            // useful_bytes vs wasted_gap_bytes accounting.
            let group = &items[group_start_idx..group_end_idx];
            let mut raw_intervals: Vec<(u64, u64)> =
                group.iter().map(|it| (it.raw_start, it.raw_end)).collect();
            raw_intervals.sort_unstable();
            let mut useful_bytes: u64 = 0;
            let mut cur_raw_start = raw_intervals[0].0;
            let mut cur_raw_end = raw_intervals[0].1;
            for &(s, e) in &raw_intervals[1..] {
                if s <= cur_raw_end {
                    cur_raw_end = cur_raw_end.max(e);
                } else {
                    useful_bytes = useful_bytes.saturating_add(cur_raw_end - cur_raw_start);
                    cur_raw_start = s;
                    cur_raw_end = e;
                }
            }
            useful_bytes = useful_bytes.saturating_add(cur_raw_end - cur_raw_start);
            let wasted_gap_bytes = span_len.saturating_sub(useful_bytes);

            let required_end = group
                .iter()
                .map(|it| it.raw_end)
                .max()
                .unwrap_or(span_start);
            let mut members = Vec::with_capacity(group.len());
            for it in group {
                let offset_in_span = usize::try_from(it.raw_start - span_start).map_err(|_| {
                    ImgError::overflow("span_member_offset", Some(it.raw_start - span_start), None)
                })?;
                let len = usize::try_from(it.raw_end - it.raw_start).map_err(|_| {
                    ImgError::overflow("span_member_len", Some(it.raw_end - it.raw_start), None)
                })?;
                members.push(SpanMember {
                    input_index: it.input_index,
                    offset_in_span,
                    len,
                });
            }

            spans.push(CoalescedSpan {
                offset: span_start,
                len: span_len,
                required_end,
                useful_bytes,
                wasted_gap_bytes,
                members,
            });

            group_start_idx = group_end_idx;
        }

        Ok(spans)
    }
}

#[derive(Debug, Clone, Copy)]
struct PlannedItem {
    input_index: usize,
    raw_start: u64,
    raw_end: u64,
    aligned_start: u64,
    aligned_end: u64,
}

/// Execute a vectored read over `source` using `coalescer`, optionally recording metrics in
/// `meter` and enforcing read/request/live-memory caps in `budget` prior to allocation.
pub fn read_vectored_coalesced(
    source: &dyn ByteSource,
    ranges: &[ByteRange],
    coalescer: &RangeCoalescer,
    meter: Option<&IoMeter>,
    budget: Option<&ResourceBudget>,
) -> ImgResult<Vec<Vec<u8>>> {
    let source_len = source.len();
    let spans = coalescer.plan(ranges, source_len)?;

    // Reject out-of-bounds ranges against known source length before allocating any buffers.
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

    // Account for cumulative live memory of all materialized output slices (including aliased
    // ranges) plus the largest temporary span buffer before allocating.
    let vec_header_bytes = (ranges.len() as u64)
        .checked_mul(std::mem::size_of::<Vec<u8>>() as u64)
        .ok_or_else(|| {
            ImgError::overflow("vectored_header_bytes", Some(ranges.len() as u64), None)
        })?;
    let mut total_output_bytes = vec_header_bytes;
    for r in ranges {
        total_output_bytes = total_output_bytes.checked_add(r.len).ok_or_else(|| {
            ImgError::overflow(
                "vectored_output_bytes",
                Some(total_output_bytes),
                Some(r.len),
            )
        })?;
    }

    let mut max_span_bytes: u64 = 0;
    let mut planned_min_bytes: u64 = 0;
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
        let skip_bytes = stream_cursor
            .map(|pos| span.offset.saturating_sub(pos))
            .unwrap_or(0);
        if let Some(ref mut pos) = stream_cursor {
            *pos = span.offset.saturating_add(min_span_bytes);
        }

        planned_min_bytes = planned_min_bytes
            .checked_add(skip_bytes)
            .and_then(|v| v.checked_add(min_span_bytes))
            .ok_or_else(|| {
                ImgError::overflow(
                    "planned_bytes_read",
                    Some(planned_min_bytes),
                    Some(min_span_bytes),
                )
            })?;
        max_span_bytes = max_span_bytes.max(span.len);
    }

    if let Some(b) = budget {
        let planned_spans = spans.len() as u64;
        let current_requests = meter.map_or(0, IoMeter::range_requests);
        b.check_range_requests(current_requests.saturating_add(planned_spans))?;

        let current_bytes = meter.map_or(0, IoMeter::bytes_read);
        let total_planned = current_bytes
            .checked_add(planned_min_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "budget_bytes_read",
                    Some(current_bytes),
                    Some(planned_min_bytes),
                )
            })?;
        b.check_bytes_read(total_planned)?;

        let peak_live = total_output_bytes
            .checked_add(max_span_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "vectored_peak_live",
                    Some(total_output_bytes),
                    Some(max_span_bytes),
                )
            })?;
        b.check_alloc_bytes(peak_live)?;
    }

    let mut out = vec![Vec::new(); ranges.len()];
    let mut total_wasted: u64 = 0;

    for span in &spans {
        // On unknown-length streams, clamp trailing alignment padding to remaining read budget
        // (while always keeping >= required_len, already verified above).
        let required_len_u64 = span.required_end.saturating_sub(span.offset);
        let max_read_len = match (source_len, budget) {
            (None, Some(b)) => {
                let used = meter.map_or(0, IoMeter::bytes_read);
                let skip = if !source.is_seekable() {
                    source
                        .stream_position()
                        .map_or(0, |pos| span.offset.saturating_sub(pos))
                } else {
                    0
                };
                let rem = b.max_bytes_read.saturating_sub(used).saturating_sub(skip);
                span.len.min(rem.max(required_len_u64))
            }
            _ => span.len,
        };

        let buf_len = usize::try_from(max_read_len)
            .map_err(|_| ImgError::overflow("span_buf_len", Some(max_read_len), None))?;
        let required_len = usize::try_from(required_len_u64)
            .map_err(|_| ImgError::overflow("span_required_len", Some(required_len_u64), None))?;

        let prev_pos = if !source.is_seekable() {
            source.stream_position()
        } else {
            None
        };

        let mut buf = vec![0u8; buf_len];
        let mut filled = 0usize;
        while filled < buf.len() {
            let cur_off = span.offset.checked_add(filled as u64).ok_or_else(|| {
                ImgError::overflow("span_read_offset", Some(span.offset), Some(filled as u64))
            })?;
            match source.read_at(cur_off, &mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(ImgError::IoError {
                    io_kind: IoErrorKind::Interrupted,
                    ..
                }) => continue,
                Err(e) => return Err(e),
            }
        }

        if filled < required_len {
            let eof_off = span.offset.saturating_add(filled as u64);
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::UnexpectedEof,
                message: format!(
                    "unexpected EOF at offset {eof_off} (needed {required_len} bytes, got {filled})"
                ),
                offset: Some(eof_off),
            });
        }

        let actual_span_bytes = filled as u64;
        let actual_wasted = actual_span_bytes.saturating_sub(span.useful_bytes);
        if let Some(m) = meter {
            if let Some(p0) = prev_pos {
                let p1 = source
                    .stream_position()
                    .unwrap_or_else(|| span.offset.saturating_add(actual_span_bytes));
                m.record_read(p0, p1.saturating_sub(p0));
            } else {
                m.record_read(span.offset, actual_span_bytes);
            }
        }
        total_wasted = total_wasted.saturating_add(actual_wasted);

        for member in &span.members {
            let end = member
                .offset_in_span
                .checked_add(member.len)
                .ok_or_else(|| {
                    ImgError::overflow(
                        "span_member_slice",
                        Some(member.offset_in_span as u64),
                        Some(member.len as u64),
                    )
                })?;
            let slice = buf.get(member.offset_in_span..end).ok_or_else(|| {
                ImgError::malformed(
                    "coalesced span slice out of bounds",
                    Some(span.offset + member.offset_in_span as u64),
                )
            })?;
            out[member.input_index] = slice.to_vec();
        }

        if let (Some(b), Some(m)) = (budget, meter) {
            b.check_bytes_read(m.bytes_read())?;
        }
    }

    if let Some(m) = meter
        && !spans.is_empty()
    {
        m.record_coalesced_batch(spans.len() as u64, total_wasted);
    }

    Ok(out)
}
