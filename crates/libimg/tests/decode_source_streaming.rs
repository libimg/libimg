#![cfg(all(feature = "png", feature = "pnm", feature = "qoi", feature = "tiff"))]

use std::io::{self, Cursor, Read};
use std::sync::{Arc, Mutex};

use libimg::codec::PREFLIGHT_HEADER_WINDOW;
use libimg::codec::stream::rgba_f32_to_row_bytes;
use libimg::core::IoErrorKind;
use libimg::{
    BitDepth, BudgetKind, ByteSource, ChannelLayout, CodecFormat, DecodeCapabilities, DecodedImage,
    ImageSpec, ImgContext, ImgError, ImgResult, IoSnapshot, PixelFormat, ResourceBudget,
    SampleType, StreamSource,
};
use libimg_test::containers::{png_chunk_crc, zlib_compress};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RangeRequest {
    offset: u64,
    requested_len: usize,
    returned_len: usize,
}

/// Non-slice seekable [`ByteSource`] simulating HTTP `Range` fetches with optional
/// short reads, unknown `Content-Length`, one-shot `EINTR`, and deterministic fault injection.
struct MockHttpRangeSource {
    data: Arc<[u8]>,
    known_len: bool,
    max_chunk: usize,
    eintr_once_at: Mutex<Option<u64>>,
    fail_at: Option<(u64, ImgError)>,
    requests: Mutex<Vec<RangeRequest>>,
}

impl MockHttpRangeSource {
    fn new(data: impl Into<Arc<[u8]>>) -> Self {
        Self {
            data: data.into(),
            known_len: true,
            max_chunk: usize::MAX,
            eintr_once_at: Mutex::new(None),
            fail_at: None,
            requests: Mutex::new(Vec::new()),
        }
    }

    fn with_unknown_len(mut self) -> Self {
        self.known_len = false;
        self
    }

    fn with_max_chunk(mut self, max_chunk: usize) -> Self {
        self.max_chunk = max_chunk.max(1);
        self
    }

    fn with_eintr_once_at(self, offset: u64) -> Self {
        *self.eintr_once_at.lock().unwrap() = Some(offset);
        self
    }

    fn with_fail_at(mut self, offset: u64, err: ImgError) -> Self {
        self.fail_at = Some((offset, err));
        self
    }

    fn requests(&self) -> Vec<RangeRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn total_bytes_read(&self) -> u64 {
        self.requests().iter().map(|r| r.returned_len as u64).sum()
    }

    fn max_requested_len(&self) -> usize {
        self.requests()
            .iter()
            .map(|r| r.requested_len)
            .max()
            .unwrap_or(0)
    }

    fn assert_no_duplicate_header_reads(&self, head_window: usize) {
        let reqs = self.requests();
        let zero_reads = reqs.iter().filter(|r| r.offset == 0).count();
        assert!(
            zero_reads <= 1,
            "expected at most 1 offset-0 read, got {zero_reads}: {reqs:?}"
        );
        let win = head_window.min(self.data.len());
        let mut head_spans: Vec<(u64, u64)> = reqs
            .iter()
            .filter(|r| r.offset < win as u64 && r.returned_len > 0)
            .map(|r| (r.offset, (r.offset + r.returned_len as u64).min(win as u64)))
            .collect();
        head_spans.sort_unstable();
        for pair in head_spans.windows(2) {
            assert!(
                pair[0].1 <= pair[1].0,
                "duplicate header fetch in [0..{win}): {:?} overlaps {:?} (all: {reqs:?})",
                pair[0],
                pair[1]
            );
        }
    }

    fn assert_matches_snapshot(&self, snap: IoSnapshot) {
        let reqs = self.requests();
        let sum: u64 = reqs.iter().map(|r| r.returned_len as u64).sum();
        assert_eq!(snap.bytes_read, sum, "bytes_read mismatch for {reqs:?}");
        assert_eq!(
            snap.range_requests,
            reqs.len() as u64,
            "range_requests mismatch for {reqs:?}"
        );
    }
}

impl ByteSource for MockHttpRangeSource {
    fn len(&self) -> Option<u64> {
        self.known_len.then_some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        {
            let mut eintr = self.eintr_once_at.lock().unwrap();
            if eintr.is_some_and(|at| offset >= at) {
                *eintr = None;
                return Err(ImgError::IoError {
                    io_kind: IoErrorKind::Interrupted,
                    message: "mock transient EINTR".to_owned(),
                    offset: Some(offset),
                });
            }
        }
        if let Some((at, ref err)) = self.fail_at
            && offset >= at
        {
            return Err(err.clone());
        }
        let start = usize::try_from(offset).unwrap_or(self.data.len());
        let returned = if start >= self.data.len() || dst.is_empty() {
            0
        } else {
            let n = (self.data.len() - start).min(dst.len()).min(self.max_chunk);
            dst[..n].copy_from_slice(&self.data[start..start + n]);
            n
        };
        self.requests.lock().unwrap().push(RangeRequest {
            offset,
            requested_len: dst.len(),
            returned_len: returned,
        });
        Ok(returned)
    }
}

/// Sequential `Read` wrapper producing short reads and an optional one-shot `EINTR`.
struct ChunkedReader {
    inner: Cursor<Arc<[u8]>>,
    max_chunk: usize,
    eintr_once_at: Option<u64>,
}

impl Read for ChunkedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self
            .eintr_once_at
            .is_some_and(|at| self.inner.position() >= at)
        {
            self.eintr_once_at = None;
            return Err(io::Error::new(io::ErrorKind::Interrupted, "mock EINTR"));
        }
        let cap = buf.len().min(self.max_chunk);
        self.inner.read(&mut buf[..cap])
    }
}

/// Resident [`ByteSource`] that fails if `decode_source` ever calls `read_at`.
struct SliceGuardSource<'a>(&'a [u8]);

impl ByteSource for SliceGuardSource<'_> {
    fn len(&self) -> Option<u64> {
        Some(self.0.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(self.0)
    }

    fn read_at(&self, offset: u64, _dst: &mut [u8]) -> ImgResult<usize> {
        panic!("as_slice() fast path must not invoke read_at (offset={offset})");
    }
}

fn make_noise_image(w: u32, h: u32, format: PixelFormat) -> DecodedImage {
    let spec = ImageSpec::new(w, h, format).unwrap();
    let row_bytes = spec.row_bytes().unwrap();
    let mut data = vec![0u8; row_bytes * (h as usize)];
    let mut rgba_row = vec![[0.0f32; 4]; w as usize];
    for y in 0..h {
        for x in 0..w {
            let mut z = (u64::from(x).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ (u64::from(y).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ 0x243F_6A88_85A3_08D3;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            rgba_row[x as usize] = [
                ((z & 0xFF) as f32) / 255.0,
                (((z >> 8) & 0xFF) as f32) / 255.0,
                (((z >> 16) & 0xFF) as f32) / 255.0,
                (((z >> 24) & 0xFF) as f32) / 255.0,
            ];
        }
        let dst = &mut data[(y as usize) * row_bytes..(y as usize + 1) * row_bytes];
        rgba_f32_to_row_bytes(&spec, &rgba_row, dst).unwrap();
    }
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn push_tiff_entry(out: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: [u8; 4]) {
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&ty.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&val);
}

fn short_val(v: u16) -> [u8; 4] {
    let b = v.to_le_bytes();
    [b[0], b[1], 0, 0]
}

/// Build a little-endian uncompressed RGB8 multi-strip TIFF with IFD0 at offset 8.
fn make_le_tiff_rgb8_leading_ifd(
    w: u32,
    h: u32,
    rows_per_strip: u32,
    rgb_interleaved: &[u8],
    planar: bool,
    trailing_pad: usize,
) -> Vec<u8> {
    assert_eq!(rgb_interleaved.len(), (w as usize) * (h as usize) * 3);
    let rps = rows_per_strip.max(1);
    let strips_per_plane = h.div_ceil(rps) as usize;
    let mut strips: Vec<Vec<u8>> = Vec::new();
    if planar {
        for plane in 0..3usize {
            for s in 0..strips_per_plane {
                let y0 = s * (rps as usize);
                let y1 = (y0 + rps as usize).min(h as usize);
                let mut buf = Vec::with_capacity((y1 - y0) * (w as usize));
                for y in y0..y1 {
                    for x in 0..(w as usize) {
                        buf.push(rgb_interleaved[(y * (w as usize) + x) * 3 + plane]);
                    }
                }
                strips.push(buf);
            }
        }
    } else {
        let row_bytes = (w as usize) * 3;
        for s in 0..strips_per_plane {
            let y0 = s * (rps as usize);
            let y1 = (y0 + rps as usize).min(h as usize);
            strips.push(rgb_interleaved[y0 * row_bytes..y1 * row_bytes].to_vec());
        }
    }

    let num_tags: u16 = 10;
    let ifd_off = 8usize;
    let ifd_end = ifd_off + 2 + (num_tags as usize) * 12 + 4;
    let bps_off = ifd_end; // 3 * u16 = 6 bytes
    let mut cursor = bps_off + 6;
    let strip_count = strips.len();
    let (offsets_table_off, counts_table_off) = if strip_count > 1 {
        let o = cursor;
        cursor += strip_count * 4;
        let c = cursor;
        cursor += strip_count * 4;
        (Some(o), Some(c))
    } else {
        (None, None)
    };
    let mut strip_offsets = Vec::with_capacity(strip_count);
    let mut strip_counts = Vec::with_capacity(strip_count);
    for s in &strips {
        strip_offsets.push(u32::try_from(cursor).unwrap());
        strip_counts.push(u32::try_from(s.len()).unwrap());
        cursor += s.len();
    }

    let mut out = Vec::with_capacity(cursor + trailing_pad);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd_off as u32).to_le_bytes());
    out.extend_from_slice(&num_tags.to_le_bytes());

    push_tiff_entry(&mut out, 256, 4, 1, w.to_le_bytes()); // ImageWidth
    push_tiff_entry(&mut out, 257, 4, 1, h.to_le_bytes()); // ImageLength
    push_tiff_entry(&mut out, 258, 3, 3, (bps_off as u32).to_le_bytes()); // BitsPerSample
    push_tiff_entry(&mut out, 259, 3, 1, short_val(1)); // Compression = None
    push_tiff_entry(&mut out, 262, 3, 1, short_val(2)); // Photometric = RGB
    let off_val = offsets_table_off.map_or(strip_offsets[0], |o| o as u32);
    push_tiff_entry(&mut out, 273, 4, strip_count as u32, off_val.to_le_bytes()); // StripOffsets
    push_tiff_entry(&mut out, 277, 3, 1, short_val(3)); // SamplesPerPixel
    push_tiff_entry(&mut out, 278, 4, 1, rps.to_le_bytes()); // RowsPerStrip
    let cnt_val = counts_table_off.map_or(strip_counts[0], |c| c as u32);
    push_tiff_entry(&mut out, 279, 4, strip_count as u32, cnt_val.to_le_bytes()); // StripByteCounts
    push_tiff_entry(&mut out, 284, 3, 1, short_val(if planar { 2 } else { 1 })); // PlanarConfiguration
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    for _ in 0..3 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    if strip_count > 1 {
        for o in &strip_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for c in &strip_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for s in &strips {
        out.extend_from_slice(s);
    }
    out.resize(out.len() + trailing_pad, 0xAA);
    out
}

struct ExtraTiffTag<'a> {
    tag: u16,
    ty: u16,
    count: u32,
    /// When `Some`, appended after the IFD and its offset is written into the entry.
    payload: Option<&'a [u8]>,
    inline_val: [u8; 4],
}

/// Build a little-endian uncompressed RGB8 TIFF with IFD0 placed AFTER the pixel data
/// (and optional `leading_pad`), with out-of-line tag values immediately after IFD0.
fn make_le_tiff_rgb8_trailing_ifd(
    w: u32,
    h: u32,
    rgb_interleaved: &[u8],
    planar: bool,
    with_dng_version: bool,
    leading_pad: usize,
) -> Vec<u8> {
    let dng = [ExtraTiffTag {
        tag: 50706,
        ty: 1,
        count: 4,
        payload: None,
        inline_val: [1, 4, 0, 0], // DNGVersion
    }];
    let extra = if with_dng_version { &dng[..] } else { &[] };
    make_le_tiff_rgb8_trailing_ifd_with_tags(w, h, rgb_interleaved, planar, leading_pad, extra)
}

fn make_le_tiff_rgb8_trailing_ifd_with_tags(
    w: u32,
    h: u32,
    rgb_interleaved: &[u8],
    planar: bool,
    leading_pad: usize,
    extra_tags: &[ExtraTiffTag<'_>],
) -> Vec<u8> {
    assert_eq!(rgb_interleaved.len(), (w as usize) * (h as usize) * 3);
    let mut strips: Vec<Vec<u8>> = Vec::new();
    if planar {
        for plane in 0..3usize {
            strips.push(
                rgb_interleaved
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|px| px[plane])
                    .collect(),
            );
        }
    } else {
        strips.push(rgb_interleaved.to_vec());
    }

    let mut out = vec![0u8; 8 + leading_pad];
    out[0..2].copy_from_slice(b"II");
    out[2..4].copy_from_slice(&42u16.to_le_bytes());

    let mut strip_offsets = Vec::with_capacity(strips.len());
    let mut strip_counts = Vec::with_capacity(strips.len());
    for s in &strips {
        strip_offsets.push(u32::try_from(out.len()).unwrap());
        strip_counts.push(u32::try_from(s.len()).unwrap());
        out.extend_from_slice(s);
    }

    let ifd_off = out.len();
    out[4..8].copy_from_slice(&u32::try_from(ifd_off).unwrap().to_le_bytes());
    let num_tags = u16::try_from(10 + extra_tags.len()).unwrap();
    let ifd_end = ifd_off + 2 + (num_tags as usize) * 12 + 4;
    let bps_off = ifd_end;
    let mut cursor = bps_off + 6;
    let strip_count = strips.len();
    let (offsets_table_off, counts_table_off) = if strip_count > 1 {
        let o = cursor;
        cursor += strip_count * 4;
        let c = cursor;
        cursor += strip_count * 4;
        (Some(o), Some(c))
    } else {
        (None, None)
    };

    let off_val = offsets_table_off.map_or(strip_offsets[0], |o| o as u32);
    let cnt_val = counts_table_off.map_or(strip_counts[0], |c| c as u32);
    let mut entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
        (256, 4, 1, w.to_le_bytes()),
        (257, 4, 1, h.to_le_bytes()),
        (258, 3, 3, (bps_off as u32).to_le_bytes()),
        (259, 3, 1, short_val(1)),
        (262, 3, 1, short_val(2)),
        (273, 4, strip_count as u32, off_val.to_le_bytes()),
        (277, 3, 1, short_val(3)),
        (278, 4, 1, h.to_le_bytes()),
        (279, 4, strip_count as u32, cnt_val.to_le_bytes()),
        (284, 3, 1, short_val(if planar { 2 } else { 1 })),
    ];
    for extra in extra_tags {
        let val = if let Some(payload) = extra.payload {
            let off = u32::try_from(cursor).unwrap();
            cursor += payload.len();
            off.to_le_bytes()
        } else {
            extra.inline_val
        };
        entries.push((extra.tag, extra.ty, extra.count, val));
    }
    entries.sort_by_key(|e| e.0);

    out.extend_from_slice(&num_tags.to_le_bytes());
    for (tag, ty, count, val) in entries {
        push_tiff_entry(&mut out, tag, ty, count, val);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..3 {
        out.extend_from_slice(&8u16.to_le_bytes());
    }
    if strip_count > 1 {
        for o in &strip_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for c in &strip_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for extra in extra_tags {
        if let Some(payload) = extra.payload {
            out.extend_from_slice(payload);
        }
    }
    out
}

fn make_adam7_png_rgb8(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    const PASSES: [(u32, u32, u32, u32); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let mut raw = Vec::new();
    for (x0, y0, dx, dy) in PASSES {
        if x0 >= w || y0 >= h {
            continue;
        }
        let mut y = y0;
        while y < h {
            raw.push(0); // filter None
            let mut x = x0;
            while x < w {
                let idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
                raw.extend_from_slice(&rgb[idx..idx + 3]);
                x += dx;
            }
            y += dy;
        }
    }
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    ihdr[12] = 1; // Adam7 interlace

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    out.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
    out.extend_from_slice(&png_chunk_crc(b"IDAT", &zlib_compress(&raw)));
    out.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    out
}

fn insert_png_chunk_after_ihdr(png: &[u8], chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let chunk = png_chunk_crc(chunk_type, payload);
    let mut out = Vec::with_capacity(png.len() + chunk.len());
    out.extend_from_slice(&png[..33]);
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&png[33..]);
    out
}

#[test]
fn decode_source_png_pnm_qoi_parity_stream_and_http_range() {
    let ctx = ImgContext::default_context().unwrap();
    let rgb16 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B16, false).unwrap();

    let mut payloads: Vec<(&str, Vec<u8>)> = Vec::new();
    for (label, fmt, px, w, h) in [
        ("png_rgb8", CodecFormat::Png, PixelFormat::RGB8, 220, 210),
        ("png_rgba8", CodecFormat::Png, PixelFormat::RGBA8, 200, 190),
        (
            "png_rgba16",
            CodecFormat::Png,
            PixelFormat::RGBA16,
            160,
            150,
        ),
        ("pnm_rgb8", CodecFormat::Pnm, PixelFormat::RGB8, 200, 180),
        ("pnm_rgba8", CodecFormat::Pnm, PixelFormat::RGBA8, 180, 160),
        ("pnm_rgb16", CodecFormat::Pnm, rgb16, 150, 120),
        ("qoi_rgb8", CodecFormat::Qoi, PixelFormat::RGB8, 200, 180),
        ("qoi_rgba8", CodecFormat::Qoi, PixelFormat::RGBA8, 180, 160),
    ] {
        let img = make_noise_image(w, h, px);
        let bytes = ctx.encode_bytes(&img, fmt).unwrap();
        payloads.push((label, bytes));
    }

    // Also include a > 64 KiB ASCII P3 PNM.
    let ascii_img = make_noise_image(120, 80, PixelFormat::RGB8);
    let mut p3 = String::from("P3\n# streaming ascii pnm\n120 80\n255\n");
    for (i, &b) in ascii_img.data.iter().enumerate() {
        p3.push_str(&b.to_string());
        p3.push(if i % 12 == 11 { '\n' } else { ' ' });
    }
    payloads.push(("pnm_p3_ascii", p3.into_bytes()));

    for (label, raw) in payloads {
        assert!(
            raw.len() > PREFLIGHT_HEADER_WINDOW,
            "{label} must exceed 64 KiB, got {}",
            raw.len()
        );
        let expected = ctx.decode_bytes(&raw).unwrap();
        let shared: Arc<[u8]> = Arc::from(raw);
        let total = shared.len() as u64;

        let exact_ctx = ImgContext::new(ResourceBudget {
            max_bytes_read: total,
            ..ResourceBudget::default()
        })
        .unwrap();

        // 1. Unknown-length non-seekable StreamSource.
        let s1 = StreamSource::new(Cursor::new(Arc::clone(&shared)));
        let (d1, snap1) = ctx.decode_source(&s1).unwrap();
        assert_eq!(d1.spec, expected.spec, "{label} stream spec");
        assert_eq!(d1.data, expected.data, "{label} stream data");
        assert_eq!(snap1.bytes_read, total, "{label} stream bytes_read");
        assert_eq!(snap1.backward_seeks, 0, "{label} stream backward_seeks");

        // 2. Unknown-length StreamSource with short reads + EINTR past the 64 KiB head.
        let s2 = StreamSource::new(ChunkedReader {
            inner: Cursor::new(Arc::clone(&shared)),
            max_chunk: 13_337,
            eintr_once_at: Some(PREFLIGHT_HEADER_WINDOW as u64),
        });
        let (d2, snap2) = ctx.decode_source(&s2).unwrap();
        assert_eq!(d2.spec, expected.spec, "{label} chunked stream spec");
        assert_eq!(d2.data, expected.data, "{label} chunked stream data");
        assert_eq!(snap2.bytes_read, total, "{label} chunked bytes_read");
        assert_eq!(snap2.backward_seeks, 0);

        // 3. Known-length StreamSource with exact-fit max_bytes_read.
        let s3 = StreamSource::with_len(Cursor::new(Arc::clone(&shared)), total);
        let (d3, snap3) = exact_ctx.decode_source(&s3).unwrap();
        assert_eq!(d3.data, expected.data, "{label} exact stream data");
        assert_eq!(snap3.bytes_read, total);

        // 4. Known-length MockHttpRangeSource with exact-fit max_bytes_read.
        let h1 = MockHttpRangeSource::new(Arc::clone(&shared));
        let (d4, snap4) = exact_ctx.decode_source(&h1).unwrap();
        assert_eq!(d4.spec, expected.spec, "{label} http spec");
        assert_eq!(d4.data, expected.data, "{label} http data");
        h1.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        h1.assert_matches_snapshot(snap4);
        assert_eq!(snap4.bytes_read, total, "{label} http bytes_read");
        assert_eq!(snap4.backward_seeks, 0, "{label} http backward_seeks");
        assert!(h1.max_requested_len() <= PREFLIGHT_HEADER_WINDOW);

        // 5. Unknown-length MockHttpRangeSource with short reads + EINTR past the 64 KiB head.
        let h2 = MockHttpRangeSource::new(Arc::clone(&shared))
            .with_unknown_len()
            .with_max_chunk(11_111)
            .with_eintr_once_at(PREFLIGHT_HEADER_WINDOW as u64);
        let (d5, snap5) = ctx.decode_source(&h2).unwrap();
        assert_eq!(d5.data, expected.data, "{label} http short data");
        h2.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        h2.assert_matches_snapshot(snap5);
        assert_eq!(snap5.bytes_read, total);
        assert_eq!(snap5.backward_seeks, 0);
        assert!(h2.max_requested_len() <= PREFLIGHT_HEADER_WINDOW);
    }
}

#[test]
fn decode_source_seekable_tiff_parity_and_range_telemetry() {
    let ctx = ImgContext::default_context().unwrap();

    let mut cases: Vec<(&str, Vec<u8>, bool)> = Vec::new();
    for (label, px, w, h) in [
        ("tiff_rgb8", PixelFormat::RGB8, 220, 200),
        ("tiff_rgba8", PixelFormat::RGBA8, 200, 180),
        ("tiff_rgba16", PixelFormat::RGBA16, 140, 120),
        // > 2 MiB so TiffEncoder emits multiple ~1 MB strips with trailing IFD.
        ("tiff_rgba8_multistrip_enc", PixelFormat::RGBA8, 1024, 600),
    ] {
        let img = make_noise_image(w, h, px);
        cases.push((
            label,
            ctx.encode_bytes(&img, CodecFormat::Tiff).unwrap(),
            false,
        ));
    }

    // Leading-IFD 64-strip RGB8 TIFF (512x512 = 768 KiB, 12 KiB per strip).
    let ms_img = make_noise_image(512, 512, PixelFormat::RGB8);
    let ms_tiff = make_le_tiff_rgb8_leading_ifd(512, 512, 8, &ms_img.data, false, 0);
    cases.push(("tiff_rgb8_64strips_leading_ifd", ms_tiff, true));

    for (label, raw, leading_ifd) in cases {
        assert!(raw.len() > PREFLIGHT_HEADER_WINDOW, "{label}");
        let expected = ctx.decode_bytes(&raw).unwrap();
        let shared: Arc<[u8]> = Arc::from(raw);
        let total = shared.len() as u64;

        // Full-chunk known-length MockHttpRangeSource.
        let h1 = MockHttpRangeSource::new(Arc::clone(&shared));
        let (d1, snap1) = ctx.decode_source(&h1).unwrap();
        assert_eq!(d1.spec, expected.spec, "{label} spec");
        assert_eq!(d1.data, expected.data, "{label} data");
        h1.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        h1.assert_matches_snapshot(snap1);
        assert!(
            h1.max_requested_len() <= PREFLIGHT_HEADER_WINDOW,
            "{label} max_req={}",
            h1.max_requested_len()
        );
        if leading_ifd {
            assert_eq!(snap1.bytes_read, total, "{label} zero duplicate bytes");
            assert_eq!(snap1.backward_seeks, 0, "{label} zero backward seeks");
            // 64 strips of 12 KiB coalesce into ~13 64 KiB range requests, not 64+.
            assert!(
                snap1.range_requests <= 16,
                "{label} reqs={}",
                snap1.range_requests
            );

            // Exact-fit max_bytes_read succeeds because directory scanning does not
            // re-read out-of-line BitsPerSample/StripOffsets/StripByteCounts through
            // BudgetedRead. (TiffEncoder output additionally writes out-of-line
            // SampleFormat, read by both tiff::Decoder and inspect_tiff_page_spec.)
            let exact_ctx = ImgContext::new(ResourceBudget {
                max_bytes_read: total,
                ..ResourceBudget::default()
            })
            .unwrap();
            let h_exact = MockHttpRangeSource::new(Arc::clone(&shared));
            let (d_exact, snap_exact) = exact_ctx.decode_source(&h_exact).unwrap();
            assert_eq!(d_exact.data, expected.data, "{label} exact-fit data");
            assert_eq!(snap_exact.bytes_read, total, "{label} exact-fit bytes_read");
        }

        // Short-read unknown-length MockHttpRangeSource with EINTR.
        let h2 = MockHttpRangeSource::new(Arc::clone(&shared))
            .with_unknown_len()
            .with_max_chunk(9_999)
            .with_eintr_once_at(PREFLIGHT_HEADER_WINDOW as u64);
        let (d2, snap2) = ctx.decode_source(&h2).unwrap();
        assert_eq!(d2.data, expected.data, "{label} short data");
        h2.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        h2.assert_matches_snapshot(snap2);

        // Non-seekable StreamSource falls back cleanly to bounded full read.
        let stream = StreamSource::new(Cursor::new(Arc::clone(&shared)));
        let (d3, snap3) = ctx.decode_source(&stream).unwrap();
        assert_eq!(d3.data, expected.data, "{label} non-seekable fallback");
        assert_eq!(snap3.bytes_read, total);
    }
}

#[test]
fn decode_source_slice_fast_path_and_small_complete_payloads() {
    let ctx = ImgContext::default_context().unwrap();
    let big = make_noise_image(200, 180, PixelFormat::RGBA8);
    for fmt in [CodecFormat::Png, CodecFormat::Tiff] {
        let bytes = ctx.encode_bytes(&big, fmt).unwrap();
        assert!(bytes.len() > PREFLIGHT_HEADER_WINDOW);
        let guard = SliceGuardSource(&bytes);
        let (decoded, snap) = ctx.decode_source(&guard).unwrap();
        assert_eq!(decoded.data, big.data);
        assert_eq!(snap.bytes_read, bytes.len() as u64);
        assert_eq!(snap.range_requests, 1);
    }

    let small = make_noise_image(32, 24, PixelFormat::RGB8);
    for fmt in [
        CodecFormat::Png,
        CodecFormat::Pnm,
        CodecFormat::Qoi,
        CodecFormat::Tiff,
    ] {
        let bytes = ctx.encode_bytes(&small, fmt).unwrap();
        assert!(bytes.len() < PREFLIGHT_HEADER_WINDOW);
        let expected = ctx.decode_bytes(&bytes).unwrap();
        let src = MockHttpRangeSource::new(bytes.clone());
        let (decoded, snap) = ctx.decode_source(&src).unwrap();
        assert_eq!(decoded.spec, expected.spec);
        assert_eq!(decoded.data, expected.data);
        assert_eq!(snap.range_requests, 1);
        assert_eq!(snap.bytes_read, bytes.len() as u64);
        src.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
    }
}

#[test]
fn decode_source_avoids_full_payload_reads_on_streamable_formats() {
    let ctx = ImgContext::default_context().unwrap();

    // 1. Multi-strip TIFF (384 KiB raster, 6 KiB strips) + 2 MiB unreferenced tail.
    let tiff_img = make_noise_image(256, 512, PixelFormat::RGB8);
    let sparse_tiff =
        make_le_tiff_rgb8_leading_ifd(256, 512, 8, &tiff_img.data, false, 2 * 1024 * 1024);
    let tiff_src = MockHttpRangeSource::new(sparse_tiff.clone());
    let (decoded_tiff, tiff_snap) = ctx.decode_source(&tiff_src).unwrap();
    assert_eq!(decoded_tiff.data, tiff_img.data);
    tiff_src.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
    tiff_src.assert_matches_snapshot(tiff_snap);
    assert!(
        tiff_snap.bytes_read < (sparse_tiff.len() as u64) / 4,
        "expected streaming TIFF to skip 2 MiB tail: read {} of {}",
        tiff_snap.bytes_read,
        sparse_tiff.len()
    );
    assert!(tiff_src.max_requested_len() <= PREFLIGHT_HEADER_WINDOW);
    assert!(decoded_tiff.capabilities.min_working_set_bytes < (sparse_tiff.len() as u64) / 100);

    // 2. > 1 MiB multi-IDAT PNG with a corrupted CRC at the end of its first 80 KiB IDAT
    //    chunk (past the 64 KiB preflight window) fails early without draining the rest.
    let png_img = make_noise_image(512, 600, PixelFormat::RGBA8);
    let mut raw_png = Vec::with_capacity(600 * (1 + 512 * 4));
    for row in png_img.data.as_chunks::<{ 512 * 4 }>().0 {
        raw_png.push(0); // filter None
        raw_png.extend_from_slice(row);
    }
    let compressed = zlib_compress(&raw_png);
    assert!(compressed.len() > 1024 * 1024);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&512u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&600u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6; // RGBA
    let split = 80 * 1024;
    let mut first_idat = png_chunk_crc(b"IDAT", &compressed[..split]);
    *first_idat.last_mut().unwrap() ^= 0xFF; // corrupt CRC at ~80 KiB
    let mut corrupt_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    corrupt_png.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
    corrupt_png.extend_from_slice(&first_idat);
    corrupt_png.extend_from_slice(&png_chunk_crc(b"IDAT", &compressed[split..]));
    corrupt_png.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    let png_src = MockHttpRangeSource::new(corrupt_png.clone());
    let png_err = ctx.decode_source(&png_src).unwrap_err();
    assert!(
        matches!(png_err, ImgError::MalformedContainer { .. }),
        "expected MalformedContainer, got {png_err:?}"
    );
    assert!(
        png_src.total_bytes_read() < (corrupt_png.len() as u64) / 4,
        "expected early PNG abort: read {} of {}",
        png_src.total_bytes_read(),
        corrupt_png.len()
    );
    assert!(png_src.max_requested_len() <= PREFLIGHT_HEADER_WINDOW);

    // 3. P6 PNM (~108 KiB) + 1 MiB trailing bytes stops after the raster window.
    let pnm_img = make_noise_image(200, 180, PixelFormat::RGB8);
    let mut pnm_padded = ctx.encode_bytes(&pnm_img, CodecFormat::Pnm).unwrap();
    let pnm_len = pnm_padded.len();
    pnm_padded.resize(pnm_len + 1024 * 1024, 0);
    let pnm_src = MockHttpRangeSource::new(pnm_padded.clone());
    let (decoded_pnm, pnm_snap) = ctx.decode_source(&pnm_src).unwrap();
    assert_eq!(decoded_pnm.data, pnm_img.data);
    assert!(
        pnm_snap.bytes_read <= (pnm_len + PREFLIGHT_HEADER_WINDOW) as u64,
        "PNM read {} (raster {pnm_len})",
        pnm_snap.bytes_read
    );

    // 4. QOI (~140 KiB) + 1 MiB trailing garbage rejects immediately after the end marker.
    let qoi_img = make_noise_image(200, 180, PixelFormat::RGB8);
    let mut qoi_padded = ctx.encode_bytes(&qoi_img, CodecFormat::Qoi).unwrap();
    let qoi_len = qoi_padded.len();
    qoi_padded.resize(qoi_len + 1024 * 1024, 0x55);
    let qoi_src = MockHttpRangeSource::new(qoi_padded);
    let qoi_err = ctx.decode_source(&qoi_src).unwrap_err();
    assert!(matches!(qoi_err, ImgError::MalformedContainer { .. }));
    assert!(
        qoi_src.total_bytes_read() <= (qoi_len + PREFLIGHT_HEADER_WINDOW) as u64,
        "QOI read {} (payload {qoi_len})",
        qoi_src.total_bytes_read()
    );
}

#[test]
fn decode_source_enforces_budgets_and_preserves_exact_errors() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_noise_image(240, 220, PixelFormat::RGB8);
    let tiff_ms = make_le_tiff_rgb8_leading_ifd(240, 220, 8, &img.data, false, 0);
    let formats: Vec<(&str, Arc<[u8]>)> = vec![
        (
            "png",
            Arc::from(ctx.encode_bytes(&img, CodecFormat::Png).unwrap()),
        ),
        (
            "pnm",
            Arc::from(ctx.encode_bytes(&img, CodecFormat::Pnm).unwrap()),
        ),
        (
            "qoi",
            Arc::from(ctx.encode_bytes(&img, CodecFormat::Qoi).unwrap()),
        ),
        ("tiff", Arc::from(tiff_ms)),
    ];

    let read_cap = (PREFLIGHT_HEADER_WINDOW + 16 * 1024) as u64;
    let tight_read_ctx = ImgContext::new(ResourceBudget {
        max_bytes_read: read_cap,
        ..ResourceBudget::default()
    })
    .unwrap();
    let tight_req_ctx = ImgContext::new(ResourceBudget {
        max_range_requests: 2,
        ..ResourceBudget::default()
    })
    .unwrap();

    for (label, bytes) in &formats {
        assert!(bytes.len() as u64 > read_cap + 16 * 1024, "{label}");

        // Known-length upfront rejection issues 0 range requests.
        let known = MockHttpRangeSource::new(Arc::clone(bytes));
        let err = tight_read_ctx.decode_source(&known).unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::BytesRead,
                    limit,
                    ..
                } if limit == read_cap
            ),
            "{label} upfront: {err:?}"
        );
        assert!(known.requests().is_empty(), "{label}");

        // Unknown-length mid-stream max_bytes_read rejection preserves exact BudgetExceeded.
        let unk = MockHttpRangeSource::new(Arc::clone(bytes)).with_unknown_len();
        let err = tight_read_ctx.decode_source(&unk).unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::BytesRead,
                    limit,
                    ..
                } if limit == read_cap
            ),
            "{label} mid-stream http: {err:?}"
        );
        assert!(unk.total_bytes_read() <= read_cap, "{label}");

        let stream = StreamSource::new(Cursor::new(Arc::clone(bytes)));
        let err = tight_read_ctx.decode_source(&stream).unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::BytesRead,
                    limit,
                    ..
                } if limit == read_cap
            ),
            "{label} mid-stream stream: {err:?}"
        );

        // max_range_requests exceeded mid-stream preserves exact BudgetExceeded.
        let req_src = MockHttpRangeSource::new(Arc::clone(bytes)).with_max_chunk(32 * 1024);
        let err = tight_req_ctx.decode_source(&req_src).unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::RangeRequests,
                    limit: 2,
                    observed: 3,
                    ..
                }
            ),
            "{label} max_range_requests: {err:?}"
        );

        // Exact transport ImgError variants propagate without flattening to IoErrorKind::Other.
        for injected in [
            ImgError::IoError {
                io_kind: IoErrorKind::TimedOut,
                message: "upstream 504".to_owned(),
                offset: Some(PREFLIGHT_HEADER_WINDOW as u64),
            },
            ImgError::IoError {
                io_kind: IoErrorKind::PermissionDenied,
                message: "upstream 403".to_owned(),
                offset: Some(PREFLIGHT_HEADER_WINDOW as u64),
            },
            ImgError::Cancelled {
                reason: "caller aborted".to_owned(),
            },
        ] {
            let failing = MockHttpRangeSource::new(Arc::clone(bytes))
                .with_fail_at(PREFLIGHT_HEADER_WINDOW as u64, injected.clone());
            let got = ctx.decode_source(&failing).unwrap_err();
            assert_eq!(got, injected, "{label} error propagation");
        }
    }

    // max_width and max_live_bytes reject > 64 KiB PNG during preflight (<= 64 KiB read).
    let png_bytes = &formats[0].1;
    let narrow_ctx = ImgContext::new(ResourceBudget {
        max_width: 64,
        ..ResourceBudget::default()
    })
    .unwrap();
    let narrow_src = MockHttpRangeSource::new(Arc::clone(png_bytes));
    assert!(matches!(
        narrow_ctx.decode_source(&narrow_src).unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));
    assert_eq!(
        narrow_src.total_bytes_read(),
        PREFLIGHT_HEADER_WINDOW as u64
    );

    // Trailing-IFD TIFF (512x512 RGB8 = 768 KiB) rejects max_live_bytes = 256 KiB before
    // reading the pixel body (prefix preflight could not see the trailing IFD).
    let big_img = make_noise_image(512, 512, PixelFormat::RGB8);
    let trailing_tiff = ctx.encode_bytes(&big_img, CodecFormat::Tiff).unwrap();
    let low_live_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 256 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let trailing_src = MockHttpRangeSource::new(trailing_tiff.clone());
    let err = low_live_ctx.decode_source(&trailing_src).unwrap_err();
    assert!(
        matches!(
            err,
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ),
        "trailing TIFF live_bytes: {err:?}"
    );
    assert!(
        trailing_src.total_bytes_read() < (trailing_tiff.len() as u64) / 4,
        "trailing TIFF should fail before reading strips: read {} of {}",
        trailing_src.total_bytes_read(),
        trailing_tiff.len()
    );

    // Peak-live check: 768 KiB RGB8 TIFF under 800 KiB max_live_bytes succeeds when split
    // into 12 KiB strips (768 + 12 <= 800 KiB) and rejects when single-strip (768 + 768 > 800 KiB).
    let mid_live_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 800 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let multi_strip = make_le_tiff_rgb8_leading_ifd(512, 512, 8, &big_img.data, false, 0);
    let (ok_dec, _) = mid_live_ctx
        .decode_source(&MockHttpRangeSource::new(multi_strip))
        .unwrap();
    assert_eq!(ok_dec.data, big_img.data);
    let single_strip = make_le_tiff_rgb8_leading_ifd(512, 512, 512, &big_img.data, false, 0);
    assert!(matches!(
        mid_live_ctx
            .decode_source(&MockHttpRangeSource::new(single_strip))
            .unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        }
    ));

    // > 64 KiB PNG decompression-ratio bomb (16384x512 RGB = 24 MiB raw, ~72 KiB encoded).
    let bomb_spec = ImageSpec::new(16_384, 512, PixelFormat::RGB8).unwrap();
    let bomb_img = DecodedImage::new(
        bomb_spec,
        DecodeCapabilities::default(),
        vec![0u8; 16_384 * 512 * 3],
    )
    .unwrap();
    let base_bomb = ctx.encode_bytes(&bomb_img, CodecFormat::Png).unwrap();
    let mut pad_text = b"Pad\0".to_vec();
    pad_text.resize(40 * 1024, b'a');
    let large_bomb = insert_png_chunk_after_ihdr(&base_bomb, b"tEXt", &pad_text);
    assert!(large_bomb.len() > PREFLIGHT_HEADER_WINDOW);
    let bomb_arc: Arc<[u8]> = Arc::from(large_bomb);

    let bomb_http = MockHttpRangeSource::new(Arc::clone(&bomb_arc));
    assert!(matches!(
        ctx.decode_source(&bomb_http).unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        }
    ));
    let bomb_stream = StreamSource::new(Cursor::new(bomb_arc));
    assert!(matches!(
        ctx.decode_source(&bomb_stream).unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        }
    ));
}

#[test]
fn decode_source_fallbacks_adam7_planar_tiff_non_streaming_and_registry() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_noise_image(200, 180, PixelFormat::RGB8);

    // 1. > 64 KiB Adam7 interlaced PNG falls back cleanly on both StreamSource & HTTP range.
    let adam7 = make_adam7_png_rgb8(200, 180, &img.data);
    assert!(adam7.len() > PREFLIGHT_HEADER_WINDOW);
    let expected_adam7 = ctx.decode_bytes(&adam7).unwrap();
    assert_eq!(expected_adam7.data, img.data);

    let (d_stream, snap_s) = ctx
        .decode_source(&StreamSource::new(Cursor::new(adam7.clone())))
        .unwrap();
    assert_eq!(d_stream.data, expected_adam7.data);
    assert_eq!(snap_s.bytes_read, adam7.len() as u64);

    let adam7_http = MockHttpRangeSource::new(adam7.clone());
    let (d_http, snap_h) = ctx.decode_source(&adam7_http).unwrap();
    assert_eq!(d_http.data, expected_adam7.data);
    adam7_http.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
    assert_eq!(snap_h.bytes_read, adam7.len() as u64);

    // 2. > 64 KiB planar TIFF (leading IFD and trailing IFD) falls back without re-fetching
    //    head or the cached trailing IFD window.
    for (label, planar_tiff) in [
        (
            "leading_planar",
            make_le_tiff_rgb8_leading_ifd(200, 180, 180, &img.data, true, 0),
        ),
        (
            "trailing_planar",
            make_le_tiff_rgb8_trailing_ifd(200, 180, &img.data, true, false, 0),
        ),
    ] {
        assert!(planar_tiff.len() > PREFLIGHT_HEADER_WINDOW, "{label}");
        let expected = ctx.decode_bytes(&planar_tiff).unwrap();
        let exact_ctx = ImgContext::new(ResourceBudget {
            max_bytes_read: planar_tiff.len() as u64,
            ..ResourceBudget::default()
        })
        .unwrap();
        let src = MockHttpRangeSource::new(planar_tiff.clone());
        let (decoded, snap) = exact_ctx.decode_source(&src).unwrap();
        assert_eq!(decoded.data, expected.data, "{label}");
        src.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        src.assert_matches_snapshot(snap);
        assert_eq!(snap.bytes_read, planar_tiff.len() as u64, "{label}");
    }

    // 3. Non-streaming containers (> 64 KiB) fall back cleanly with zero duplicate head reads.
    #[cfg(feature = "bmp")]
    {
        let bmp = ctx.encode_bytes(&img, CodecFormat::Bmp).unwrap();
        assert!(bmp.len() > PREFLIGHT_HEADER_WINDOW);
        let expected = ctx.decode_bytes(&bmp).unwrap();
        let src = MockHttpRangeSource::new(bmp.clone());
        let (decoded, snap) = ctx.decode_source(&src).unwrap();
        assert_eq!(decoded.data, expected.data);
        src.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        assert_eq!(snap.bytes_read, bmp.len() as u64);
    }
    #[cfg(feature = "webp")]
    {
        let webp = ctx.encode_bytes(&img, CodecFormat::Webp).unwrap();
        assert!(webp.len() > PREFLIGHT_HEADER_WINDOW);
        let expected = ctx.decode_bytes(&webp).unwrap();
        let src = MockHttpRangeSource::new(webp.clone());
        let (decoded, snap) = ctx.decode_source(&src).unwrap();
        assert_eq!(decoded.data, expected.data);
        src.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        assert_eq!(snap.bytes_read, webp.len() as u64);
    }

    // 4. Unregistered codec in CodecRegistry is honored instead of bypassing via streaming.
    let png = ctx.encode_bytes(&img, CodecFormat::Png).unwrap();
    assert!(png.len() > PREFLIGHT_HEADER_WINDOW);
    let mut no_png_ctx = ImgContext::default_context().unwrap();
    no_png_ctx.codecs_mut().unregister("png");
    assert!(matches!(
        no_png_ctx
            .decode_source(&MockHttpRangeSource::new(png))
            .unwrap_err(),
        ImgError::UnsupportedFeature { .. }
    ));
}

#[cfg(feature = "dng")]
#[test]
fn decode_source_preserves_dng_in_tiff_routing_over_64kib() {
    use libimg::CfaPattern;
    use libimg::raw::{DngCompression, DngMetadata, DngWriteOptions, RawMosaicBuffer, encode_dng};

    let ctx = ImgContext::default_context().unwrap();
    let (w, h) = (256u32, 256u32);
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let base = match (x & 1, y & 1) {
                (0, 0) => 1100u16,
                (1, 0) | (0, 1) => 1900u16,
                _ => 1500u16,
            };
            samples.push(base + ((x.wrapping_mul(7) ^ y.wrapping_mul(13)) & 0xFF) as u16);
        }
    }
    let mosaic = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::B12, samples).unwrap();
    let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    meta.black_level = Some([0.0; 4]);
    meta.white_level = Some([4095.0; 4]);
    meta.as_shot_neutral = Some([0.6, 1.0, 0.8]);

    for emit_subifd_preview in [false, true] {
        let dng = encode_dng(
            &mosaic,
            &meta,
            &DngWriteOptions {
                compression: DngCompression::Uncompressed,
                emit_subifd_preview,
                ..DngWriteOptions::default()
            },
        )
        .unwrap();
        assert!(dng.len() > PREFLIGHT_HEADER_WINDOW);
        assert!(libimg::raw::looks_like_dng(&dng[..PREFLIGHT_HEADER_WINDOW]));

        let expected = ctx.decode_bytes(&dng).unwrap();
        assert_eq!((expected.spec.width, expected.spec.height), (w, h));
        let src = MockHttpRangeSource::new(dng.clone());
        let (decoded, snap) = ctx.decode_source(&src).unwrap();
        assert_eq!(decoded.spec, expected.spec, "preview={emit_subifd_preview}");
        assert_eq!(decoded.data, expected.data, "preview={emit_subifd_preview}");
        src.assert_no_duplicate_header_reads(PREFLIGHT_HEADER_WINDOW);
        assert_eq!(snap.bytes_read, dng.len() as u64);

        if emit_subifd_preview {
            // Corrupt CFARepeatPatternDim in the SubIFD: must fail closed via decode_dng
            // rather than silently returning the IFD0 RGB preview via TiffStripDecoder.
            let mut bad = dng;
            let needle = [
                0x8Du8, 0x82, 0x03, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00,
            ];
            let pos = bad
                .windows(needle.len())
                .position(|win| win == needle)
                .unwrap();
            bad[pos + 8..pos + 12].copy_from_slice(&[3, 0, 3, 0]);
            assert!(ctx.decode_bytes(&bad).is_err());
            assert!(ctx.decode_source(&MockHttpRangeSource::new(bad)).is_err());
        }
    }

    // Trailing-IFD TIFF with DNGVersion (50706) past 64 KiB and a valid RGB strip (no CFA):
    // looks_like_dng(&head) is false, yet decode_source must still route to decode_dng.
    let tiny_rgb = vec![128u8; 4 * 4 * 3];
    let trailing_dng =
        make_le_tiff_rgb8_trailing_ifd(4, 4, &tiny_rgb, false, true, PREFLIGHT_HEADER_WINDOW + 64);
    assert!(!libimg::raw::looks_like_dng(
        &trailing_dng[..PREFLIGHT_HEADER_WINDOW]
    ));
    assert!(libimg::raw::looks_like_dng(&trailing_dng));
    let expected_err = ctx.decode_bytes(&trailing_dng).unwrap_err();
    let got_err = ctx
        .decode_source(&MockHttpRangeSource::new(trailing_dng))
        .unwrap_err();
    assert_eq!(got_err, expected_err);
}

#[test]
fn decode_source_tiff_directory_metadata_budgets_and_no_eager_tag_reads() {
    let rgb = vec![0x42u8; 4 * 4 * 3];
    let pad = PREFLIGHT_HEADER_WINDOW + 64;
    let default_ctx = ImgContext::default_context().unwrap();

    // (a1) Trailing-IFD TIFF with a real 60 KiB XMP tag (700, BYTE) under
    //      max_metadata_bytes = 1024 must match decode_bytes and reject.
    let tight_meta_ctx = ImgContext::new(ResourceBudget {
        max_metadata_bytes: 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let xmp_60k = vec![b'x'; 60 * 1024];
    let tiff_xmp_60k = make_le_tiff_rgb8_trailing_ifd_with_tags(
        4,
        4,
        &rgb,
        false,
        pad,
        &[ExtraTiffTag {
            tag: 700,
            ty: 1, // BYTE
            count: xmp_60k.len() as u32,
            payload: Some(&xmp_60k),
            inline_val: [0; 4],
        }],
    );
    for (label, err) in [
        (
            "decode_bytes",
            tight_meta_ctx.decode_bytes(&tiff_xmp_60k).unwrap_err(),
        ),
        (
            "decode_source",
            tight_meta_ctx
                .decode_source(&MockHttpRangeSource::new(tiff_xmp_60k))
                .unwrap_err(),
        ),
    ] {
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::MetadataBytes,
                    limit: 1024,
                    ..
                }
            ),
            "{label}: expected MetadataBytes, got {err:?}"
        );
    }

    // (a2) Cumulative out-of-line metadata across multiple tags (600 + 600 > 1024).
    let chunk_600 = vec![b'a'; 600];
    let tiff_cum = make_le_tiff_rgb8_trailing_ifd_with_tags(
        4,
        4,
        &rgb,
        false,
        pad,
        &[
            ExtraTiffTag {
                tag: 270,
                ty: 2, // ASCII
                count: 600,
                payload: Some(&chunk_600),
                inline_val: [0; 4],
            },
            ExtraTiffTag {
                tag: 700,
                ty: 1, // BYTE
                count: 600,
                payload: Some(&chunk_600),
                inline_val: [0; 4],
            },
        ],
    );
    assert!(matches!(
        tight_meta_ctx
            .decode_source(&MockHttpRangeSource::new(tiff_cum))
            .unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            limit: 1024,
            ..
        }
    ));

    // (a3) Huge-count ASCII/BYTE tags on a ~65 KiB trailing-IFD TIFF reject on
    //      max_metadata_bytes without eagerly allocating tag values.
    let one_mib_meta_ctx = ImgContext::new(ResourceBudget {
        max_metadata_bytes: 1024 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    for (label, ctx, tag, ty, count) in [
        ("ascii_200m", &default_ctx, 270u16, 2u16, 200_000_000u32),
        ("byte_20m", &default_ctx, 700u16, 1u16, 20_000_000u32),
        (
            "byte_8m_1mib_cap",
            &one_mib_meta_ctx,
            700u16,
            1u16,
            8_000_000u32,
        ),
    ] {
        let bomb = make_le_tiff_rgb8_trailing_ifd_with_tags(
            4,
            4,
            &rgb,
            false,
            pad,
            &[ExtraTiffTag {
                tag,
                ty,
                count,
                payload: None,
                inline_val: 8u32.to_le_bytes(),
            }],
        );
        let err = ctx
            .decode_source(&MockHttpRangeSource::new(bomb))
            .unwrap_err();
        assert!(
            matches!(
                err,
                ImgError::BudgetExceeded {
                    kind: BudgetKind::MetadataBytes,
                    observed,
                    ..
                } if observed == u64::from(count)
            ),
            "{label}: expected MetadataBytes({count}), got {err:?}"
        );
    }

    // (a4) Trailing-IFD max_tile_count is checked on StripOffsets/StripByteCounts
    //      (3-plane planar TIFF has 3 strips > max_tile_count = 2).
    let tight_tile_ctx = ImgContext::new(ResourceBudget {
        max_tile_count: 2,
        ..ResourceBudget::default()
    })
    .unwrap();
    let planar_3 = make_le_tiff_rgb8_trailing_ifd(4, 4, &rgb, true, false, pad);
    assert!(matches!(
        tight_tile_ctx
            .decode_source(&MockHttpRangeSource::new(planar_3))
            .unwrap_err(),
        ImgError::BudgetExceeded {
            kind: BudgetKind::TileCount,
            limit: 2,
            observed: 3,
            ..
        }
    ));

    // (b1) Valid > 64 KiB TIFF with a 512 KiB XMP tag under max_live_bytes = 8 MiB
    //      succeeds (no 32 B/byte Vec<Value> boxing -> 16 MiB) and skips reading XMP.
    let live_8m_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 8 * 1024 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let xmp_512k = vec![b' '; 512 * 1024];
    let tiff_xmp_512k = make_le_tiff_rgb8_trailing_ifd_with_tags(
        4,
        4,
        &rgb,
        false,
        pad,
        &[ExtraTiffTag {
            tag: 700,
            ty: 1, // BYTE
            count: xmp_512k.len() as u32,
            payload: Some(&xmp_512k),
            inline_val: [0; 4],
        }],
    );
    let expected = live_8m_ctx.decode_bytes(&tiff_xmp_512k).unwrap();
    let src = MockHttpRangeSource::new(tiff_xmp_512k.clone());
    let (decoded, snap) = live_8m_ctx.decode_source(&src).unwrap();
    assert_eq!(decoded.spec, expected.spec);
    assert_eq!(decoded.data, expected.data);
    assert!(
        snap.bytes_read < (tiff_xmp_512k.len() as u64) / 2,
        "expected ancillary XMP payload to stay unread: {} of {}",
        snap.bytes_read,
        tiff_xmp_512k.len()
    );

    // (b2) Valid > 64 KiB TIFF with a non-UTF-8, non-NUL-terminated Software (305)
    //      ASCII tag matches decode_bytes instead of failing on eager tag decoding.
    let bad_ascii = b"cam\xFF\xFEv1";
    let tiff_sw = make_le_tiff_rgb8_trailing_ifd_with_tags(
        4,
        4,
        &rgb,
        false,
        pad,
        &[ExtraTiffTag {
            tag: 305,
            ty: 2, // ASCII
            count: bad_ascii.len() as u32,
            payload: Some(bad_ascii),
            inline_val: [0; 4],
        }],
    );
    let expected_sw = default_ctx.decode_bytes(&tiff_sw).unwrap();
    let (decoded_sw, _) = default_ctx
        .decode_source(&MockHttpRangeSource::new(tiff_sw))
        .unwrap();
    assert_eq!(decoded_sw.data, expected_sw.data);
}

#[test]
fn decode_source_rejects_truncated_known_len_pnm_and_qoi_upfront() {
    let ctx = ImgContext::default_context().unwrap();
    let total_len = PREFLIGHT_HEADER_WINDOW + 4096;

    // P6 claiming 4096x4096 RGB8 (48 MiB) in a 68 KiB known-length source.
    let mut p6 = b"P6\n4096 4096\n255\n".to_vec();
    p6.resize(total_len, 0);
    let expected_p6 = ctx.decode_bytes(&p6).unwrap_err();
    let p6_src = MockHttpRangeSource::new(p6);
    assert_eq!(ctx.decode_source(&p6_src).unwrap_err(), expected_p6);
    assert_eq!(p6_src.total_bytes_read(), PREFLIGHT_HEADER_WINDOW as u64);

    // P4 claiming 8192x8192 (8 MiB packed wire bytes) in a 68 KiB known-length source.
    let mut p4 = b"P4\n8192 8192\n".to_vec();
    p4.resize(total_len, 0);
    let expected_p4 = ctx.decode_bytes(&p4).unwrap_err();
    let p4_src = MockHttpRangeSource::new(p4);
    assert_eq!(ctx.decode_source(&p4_src).unwrap_err(), expected_p4);
    assert_eq!(p4_src.total_bytes_read(), PREFLIGHT_HEADER_WINDOW as u64);

    // QOI claiming 4096x4096 RGB (min 14 + 8 + ceil(16_777_216 / 62) = 270,623 B).
    let mut qoi = vec![0u8; total_len];
    qoi[0..4].copy_from_slice(b"qoif");
    qoi[4..8].copy_from_slice(&4096u32.to_be_bytes());
    qoi[8..12].copy_from_slice(&4096u32.to_be_bytes());
    qoi[12] = 3; // RGB
    qoi[13] = 0; // sRGB
    qoi[total_len - 1] = 1; // end marker
    let qoi_src = MockHttpRangeSource::new(qoi);
    assert!(matches!(
        ctx.decode_source(&qoi_src).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));
    assert_eq!(qoi_src.total_bytes_read(), PREFLIGHT_HEADER_WINDOW as u64);
}

#[cfg(target_os = "linux")]
mod rss_check {
    use super::*;

    fn read_proc_status_bytes(key: &str) -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix(key) {
                let kib: u64 = rest
                    .split_whitespace()
                    .next()
                    .expect("kB value")
                    .parse()
                    .expect("numeric kB");
                return kib * 1024;
            }
        }
        panic!("missing {key} in /proc/self/status");
    }

    /// Virtual 32 MiB uncompressed RGBA8 multi-strip TIFF (1024x8192, 512 strips of 64 KiB)
    /// storing only its ~4.3 KiB header/IFD in RAM and synthesizing strip bytes on read.
    struct VirtualMultiStripTiff {
        header: Vec<u8>,
        pixel_bytes: u64,
    }

    impl VirtualMultiStripTiff {
        fn new(w: u32, h: u32, rows_per_strip: u32) -> Self {
            let strip_count = h.div_ceil(rows_per_strip) as usize;
            let row_bytes = (w as usize) * 4;
            let strip_bytes = (rows_per_strip as usize) * row_bytes;
            let num_tags: u16 = 11;
            let ifd_off = 8usize;
            let ifd_end = ifd_off + 2 + (num_tags as usize) * 12 + 4;
            let bps_off = ifd_end; // 4 * u16 = 8 bytes
            let offsets_off = bps_off + 8;
            let counts_off = offsets_off + strip_count * 4;
            let data_off = counts_off + strip_count * 4;

            let mut header = Vec::with_capacity(data_off);
            header.extend_from_slice(b"II");
            header.extend_from_slice(&42u16.to_le_bytes());
            header.extend_from_slice(&(ifd_off as u32).to_le_bytes());
            header.extend_from_slice(&num_tags.to_le_bytes());
            push_tiff_entry(&mut header, 256, 4, 1, w.to_le_bytes());
            push_tiff_entry(&mut header, 257, 4, 1, h.to_le_bytes());
            push_tiff_entry(&mut header, 258, 3, 4, (bps_off as u32).to_le_bytes());
            push_tiff_entry(&mut header, 259, 3, 1, short_val(1));
            push_tiff_entry(&mut header, 262, 3, 1, short_val(2));
            push_tiff_entry(
                &mut header,
                273,
                4,
                strip_count as u32,
                (offsets_off as u32).to_le_bytes(),
            );
            push_tiff_entry(&mut header, 277, 3, 1, short_val(4));
            push_tiff_entry(&mut header, 278, 4, 1, rows_per_strip.to_le_bytes());
            push_tiff_entry(
                &mut header,
                279,
                4,
                strip_count as u32,
                (counts_off as u32).to_le_bytes(),
            );
            push_tiff_entry(&mut header, 284, 3, 1, short_val(1));
            push_tiff_entry(&mut header, 338, 3, 1, short_val(2)); // ExtraSamples = UnassociatedAlpha
            header.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..4 {
                header.extend_from_slice(&8u16.to_le_bytes());
            }
            for s in 0..strip_count {
                let off = data_off + s * strip_bytes;
                header.extend_from_slice(&u32::try_from(off).unwrap().to_le_bytes());
            }
            for _ in 0..strip_count {
                header.extend_from_slice(&u32::try_from(strip_bytes).unwrap().to_le_bytes());
            }
            assert_eq!(header.len(), data_off);
            Self {
                header,
                pixel_bytes: u64::from(w) * u64::from(h) * 4,
            }
        }
    }

    impl ByteSource for VirtualMultiStripTiff {
        fn len(&self) -> Option<u64> {
            Some(self.header.len() as u64 + self.pixel_bytes)
        }

        fn is_seekable(&self) -> bool {
            true
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
            let total = self.header.len() as u64 + self.pixel_bytes;
            if offset >= total || dst.is_empty() {
                return Ok(0);
            }
            let n = dst.len().min((total - offset) as usize);
            let hlen = self.header.len() as u64;
            let mut written = 0usize;
            if offset < hlen {
                let take = n.min((hlen - offset) as usize);
                dst[..take].copy_from_slice(&self.header[offset as usize..offset as usize + take]);
                written = take;
            }
            if written < n {
                dst[written..n].fill(0x5A);
            }
            Ok(n)
        }
    }

    /// Virtual ~32 MiB stored-DEFLATE RGBA8 PNG (1024x8192) holding only ~66 KiB of
    /// template chunks in RAM while serving 1,024 full-size IDAT chunks on demand.
    struct VirtualStoredPng {
        prefix: Vec<u8>,
        mid_idat: Vec<u8>,
        mid_count: u64,
        suffix: Vec<u8>,
    }

    impl VirtualStoredPng {
        fn new(w: u32, rows_per_block: u32, block_count: u32, fill: u8) -> Self {
            let h = rows_per_block * block_count;
            let row_len = 1 + (w as usize) * 4;
            let block_len = (rows_per_block as usize) * row_len;
            assert!(block_len <= u16::MAX as usize);
            let mut block = vec![fill; block_len];
            for r in 0..(rows_per_block as usize) {
                block[r * row_len] = 0; // filter None
            }

            // Compute exact Adler-32 across `block_count` repetitions of `block`.
            const MOD_ADLER: u64 = 65_521;
            let mut block_sum = 0u64;
            let mut block_s2 = 0u64;
            for &b in &block {
                block_sum = (block_sum + u64::from(b)) % MOD_ADLER;
                block_s2 = (block_s2 + block_sum) % MOD_ADLER;
            }
            let mut s1 = 1u64;
            let mut s2 = 0u64;
            let blen_mod = (block_len as u64) % MOD_ADLER;
            for _ in 0..block_count {
                s2 = (s2 + s1 * blen_mod + block_s2) % MOD_ADLER;
                s1 = (s1 + block_sum) % MOD_ADLER;
            }
            let adler = ((s2 as u32) << 16) | (s1 as u32);

            let len_u16 = block_len as u16;
            let nlen_u16 = !len_u16;
            let mut mid_payload = Vec::with_capacity(5 + block_len);
            mid_payload.push(0x00); // BFINAL=0, BTYPE=00 (stored)
            mid_payload.extend_from_slice(&len_u16.to_le_bytes());
            mid_payload.extend_from_slice(&nlen_u16.to_le_bytes());
            mid_payload.extend_from_slice(&block);
            let mid_idat = png_chunk_crc(b"IDAT", &mid_payload);

            let mut last_payload = mid_payload;
            last_payload[0] = 0x01; // BFINAL=1, BTYPE=00
            last_payload.extend_from_slice(&adler.to_be_bytes());
            let mut suffix = png_chunk_crc(b"IDAT", &last_payload);
            suffix.extend_from_slice(&png_chunk_crc(b"IEND", &[]));

            let mut ihdr = [0u8; 13];
            ihdr[0..4].copy_from_slice(&w.to_be_bytes());
            ihdr[4..8].copy_from_slice(&h.to_be_bytes());
            ihdr[8] = 8;
            ihdr[9] = 6; // RGBA
            let mut prefix = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
            prefix.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
            prefix.extend_from_slice(&png_chunk_crc(b"IDAT", &[0x78, 0x01])); // zlib header

            Self {
                prefix,
                mid_idat,
                mid_count: u64::from(block_count - 1),
                suffix,
            }
        }

        fn total_len(&self) -> u64 {
            self.prefix.len() as u64
                + self.mid_count * (self.mid_idat.len() as u64)
                + self.suffix.len() as u64
        }
    }

    impl ByteSource for VirtualStoredPng {
        fn len(&self) -> Option<u64> {
            Some(self.total_len())
        }

        fn is_seekable(&self) -> bool {
            false
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
            let total = self.total_len();
            if offset >= total || dst.is_empty() {
                return Ok(0);
            }
            let n = dst.len().min((total - offset) as usize);
            let p_end = self.prefix.len() as u64;
            let m_len = self.mid_idat.len() as u64;
            let m_end = p_end + self.mid_count * m_len;
            let mut written = 0usize;
            while written < n {
                let cur = offset + written as u64;
                let rem = n - written;
                let slice = if cur < p_end {
                    &self.prefix[cur as usize..]
                } else if cur < m_end {
                    let in_mid = ((cur - p_end) % m_len) as usize;
                    &self.mid_idat[in_mid..]
                } else {
                    &self.suffix[(cur - m_end) as usize..]
                };
                let take = rem.min(slice.len());
                dst[written..written + take].copy_from_slice(&slice[..take]);
                written += take;
            }
            Ok(n)
        }
    }

    fn assert_low_peak_rss<S: ByteSource>(label: &str, warm: &S, src: &S, expected_fill: u8) {
        let payload_len = src.len().unwrap();
        let ctx = ImgContext::default_context().unwrap();
        // Warm a small (> 64 KiB) streaming decode so first-call `.text` page faults
        // are excluded from the 32 MiB payload's VmHWM delta.
        assert!(warm.len().unwrap() > PREFLIGHT_HEADER_WINDOW as u64);
        drop(ctx.decode_source(warm).unwrap());
        let hwm_before = read_proc_status_bytes("VmHWM:");
        let (decoded, snap) = ctx.decode_source(src).unwrap();
        let hwm_after = read_proc_status_bytes("VmHWM:");

        let decoded_len = decoded.data.len() as u64;
        assert_eq!(decoded_len, 32 * 1024 * 1024);
        assert_eq!(decoded.data[0], expected_fill);
        assert_eq!(decoded.data[decoded.data.len() - 1], expected_fill);
        assert_eq!(snap.bytes_read, payload_len);

        // Full-file buffering would add >= payload_len (32 MiB) on top of decoded_len (32 MiB).
        let delta = hwm_after.saturating_sub(hwm_before);
        let source_overhead = delta.saturating_sub(decoded_len);
        println!(
            "RSS_METRICS {label}: payload={payload_len} decoded={decoded_len} delta={delta} overhead={source_overhead}"
        );
        assert!(
            source_overhead < payload_len / 4,
            "{label}: peak RSS overhead {source_overhead} B (delta={delta}, decoded={decoded_len}) \
             must be << payload {payload_len} B"
        );
    }

    #[test]
    fn decode_source_peak_rss_overhead_below_payload_on_large_png_and_tiff() {
        const ENV_KEY: &str = "LIBIMG_M5_RSS_CHILD";
        match std::env::var(ENV_KEY).as_deref() {
            Ok("tiff") => {
                let warm = VirtualMultiStripTiff::new(1024, 32, 16);
                let src = VirtualMultiStripTiff::new(1024, 8192, 16);
                assert_low_peak_rss("tiff_32mib", &warm, &src, 0x5A);
                return;
            }
            Ok("png") => {
                let warm = VirtualStoredPng::new(1024, 8, 4, 0x3C);
                let src = VirtualStoredPng::new(1024, 8, 1024, 0x3C);
                assert_low_peak_rss("png_32mib", &warm, &src, 0x3C);
                return;
            }
            _ => {}
        }

        let exe = std::env::current_exe().unwrap();
        for kind in ["tiff", "png"] {
            let out = std::process::Command::new(&exe)
                .env(ENV_KEY, kind)
                .args([
                    "rss_check::decode_source_peak_rss_overhead_below_payload_on_large_png_and_tiff",
                    "--exact",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success()
                    && stdout.contains("1 passed")
                    && stdout.contains("RSS_METRICS"),
                "RSS child ({kind}) failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            for line in stdout.lines().filter(|l| l.contains("RSS_METRICS")) {
                println!("{line}");
            }
        }
    }
}
