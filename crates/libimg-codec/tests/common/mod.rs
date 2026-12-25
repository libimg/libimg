//! Shared helpers and minimal offline-hermetic fixtures for `diff_oracles` and
//! `format_edge_matrix`.

use std::io::{self, Cursor, Read, Seek, SeekFrom};

use libimg_codec::stream::{RowDecoder, open_seekable_stream_decoder, open_stream_decoder};
use libimg_codec::{
    CodecFormat, DecodedImage, PREFLIGHT_HEADER_WINDOW, check_container_preflight,
    check_source_preflight, decode_auto,
};
use libimg_core::{ImgResult, ResourceBudget};
use libimg_io::{ByteSource, MeteredSource, StreamSource};

/// Minimal valid 17x13 lossy `VP8 ` WebP (108 bytes, odd non-macroblock dims),
/// encoded from a deterministic synthetic RGB gradient (`r=x*15, g=y*20, b=(x+y)*8`).
pub const VP8_LOSSY_17X13: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x64, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    0x58, 0x00, 0x00, 0x00, 0xd0, 0x03, 0x00, 0x9d, 0x01, 0x2a, 0x11, 0x00, 0x0d, 0x00, 0x3e, 0x91,
    0x3e, 0x9a, 0x48, 0x25, 0xa3, 0xa2, 0xa1, 0x30, 0x08, 0x00, 0xb0, 0x12, 0x09, 0x6c, 0x00, 0x9d,
    0x32, 0x84, 0x77, 0x37, 0xa4, 0x80, 0x61, 0x05, 0xcb, 0x88, 0xf0, 0x00, 0xfe, 0xf9, 0x52, 0x7c,
    0x69, 0x0d, 0xd0, 0xb6, 0xb1, 0x20, 0xa5, 0x24, 0xc9, 0xc8, 0x7d, 0xa0, 0x73, 0x73, 0x5c, 0xb2,
    0xbc, 0xbb, 0x7f, 0xe3, 0xef, 0xe2, 0x79, 0x3a, 0x7d, 0x7f, 0x65, 0xd2, 0x75, 0xbc, 0x86, 0x08,
    0x51, 0x39, 0x36, 0xc3, 0x42, 0x76, 0x35, 0xfb, 0x83, 0x00, 0x00, 0x00,
];

/// Minimal valid 13x11 `VP8X` + compressed `ALPH` (25 bytes, odd-length RIFF
/// padded) + lossy `VP8 ` WebP (140 bytes), encoded from a synthetic RGBA gradient.
pub const VP8X_ALPH_13X11: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x84, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x58,
    0x0a, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x41, 0x4c,
    0x50, 0x48, 0x19, 0x00, 0x00, 0x00, 0x01, 0xb9, 0x8c, 0xe8, 0x7f, 0x40, 0x4d, 0xdb, 0x46, 0x50,
    0x5f, 0x06, 0xe5, 0x0f, 0xf7, 0xc6, 0x9b, 0x23, 0x26, 0x60, 0x02, 0x70, 0xce, 0xf5, 0x00, 0x00,
    0x56, 0x50, 0x38, 0x20, 0x44, 0x00, 0x00, 0x00, 0xb0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x0d, 0x00,
    0x0b, 0x00, 0x02, 0x00, 0x34, 0x25, 0xb0, 0x02, 0x74, 0x01, 0x0e, 0xbb, 0x03, 0x78, 0x00, 0xfe,
    0x04, 0xce, 0x13, 0x5f, 0x78, 0xc7, 0x7a, 0x31, 0x94, 0x12, 0xe6, 0xb7, 0x0f, 0x6c, 0x17, 0xf9,
    0x4c, 0xc0, 0xbf, 0xcb, 0x41, 0x5b, 0xe2, 0xe6, 0xca, 0x77, 0xff, 0x98, 0xcf, 0x1b, 0x1b, 0xa7,
    0x5c, 0x39, 0x0f, 0xee, 0x8d, 0x3f, 0x87, 0xa2, 0x5c, 0xe3, 0x00, 0x00,
];

/// Strictly non-seekable `Read` adapter returning at most `max_chunk` bytes per
/// call, optionally injecting `io::ErrorKind::Interrupted` every `interrupt_every` calls.
pub struct ChunkedReader {
    data: Vec<u8>,
    pos: usize,
    max_chunk: usize,
    interrupt_every: usize,
    calls: usize,
}

impl ChunkedReader {
    pub fn new(data: &[u8], max_chunk: usize) -> Self {
        Self::with_interrupts(data, max_chunk, 0)
    }

    pub fn with_interrupts(data: &[u8], max_chunk: usize, interrupt_every: usize) -> Self {
        assert!(max_chunk > 0, "max_chunk must be positive");
        Self {
            data: data.to_vec(),
            pos: 0,
            max_chunk,
            interrupt_every,
            calls: 0,
        }
    }
}

impl Read for ChunkedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.calls += 1;
        if self.interrupt_every > 0
            && self.pos < self.data.len()
            && self.calls.is_multiple_of(self.interrupt_every)
        {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "synthetic EINTR",
            ));
        }
        let rem = self.data.len().saturating_sub(self.pos);
        let n = rem.min(buf.len()).min(self.max_chunk);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Seekable `Read + Seek` adapter returning at most `max_chunk` bytes per read.
pub struct ChunkedSeekReader {
    inner: Cursor<Vec<u8>>,
    max_chunk: usize,
}

impl ChunkedSeekReader {
    pub fn new(data: &[u8], max_chunk: usize) -> Self {
        assert!(max_chunk > 0, "max_chunk must be positive");
        Self {
            inner: Cursor::new(data.to_vec()),
            max_chunk,
        }
    }
}

impl Read for ChunkedSeekReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let cap = buf.len().min(self.max_chunk);
        self.inner.read(&mut buf[..cap])
    }
}

impl Seek for ChunkedSeekReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Drain every scanline from a [`RowDecoder`] and call [`RowDecoder::finish`].
pub fn read_all_rows<D: RowDecoder>(dec: &mut D) -> ImgResult<Vec<u8>> {
    let row_bytes = dec.spec().row_bytes()?;
    let height = dec.spec().height as usize;
    let mut out = Vec::with_capacity(row_bytes * height);
    let mut row = vec![0u8; row_bytes];
    let mut count = 0usize;
    while dec.read_next_row(&mut row)? {
        out.extend_from_slice(&row);
        count += 1;
    }
    assert_eq!(count, height, "RowDecoder row count mismatch");
    dec.finish()?;
    Ok(out)
}

/// Verify `open_stream_decoder` over a non-seekable [`ChunkedReader`] matches `expected`.
pub fn assert_row_stream_parity(
    bytes: &[u8],
    expected: &DecodedImage,
    budget: &ResourceBudget,
    chunk_size: usize,
    interrupt_every: usize,
    label: &str,
) {
    let reader = ChunkedReader::with_interrupts(bytes, chunk_size, interrupt_every);
    let mut dec = open_stream_decoder(reader, budget)
        .unwrap_or_else(|e| panic!("{label}: open_stream_decoder(chunk={chunk_size}) failed: {e}"));
    assert_eq!(
        dec.spec(),
        &expected.spec,
        "{label}: stream spec mismatch (chunk={chunk_size})"
    );
    let data = read_all_rows(&mut dec)
        .unwrap_or_else(|e| panic!("{label}: read_all_rows(chunk={chunk_size}) failed: {e}"));
    assert_eq!(
        data, expected.data,
        "{label}: stream pixels mismatch (chunk={chunk_size})"
    );
}

/// Verify `open_seekable_stream_decoder` over a [`ChunkedSeekReader`] matches `expected`.
pub fn assert_seekable_stream_parity(
    bytes: &[u8],
    expected: &DecodedImage,
    budget: &ResourceBudget,
    chunk_size: usize,
    label: &str,
) {
    let reader = ChunkedSeekReader::new(bytes, chunk_size);
    let mut dec = open_seekable_stream_decoder(reader, budget).unwrap_or_else(|e| {
        panic!("{label}: open_seekable_stream_decoder(chunk={chunk_size}) failed: {e}")
    });
    assert_eq!(
        dec.spec(),
        &expected.spec,
        "{label}: seekable stream spec mismatch (chunk={chunk_size})"
    );
    let data = read_all_rows(&mut dec).unwrap_or_else(|e| {
        panic!("{label}: seekable read_all_rows(chunk={chunk_size}) failed: {e}")
    });
    assert_eq!(
        data, expected.data,
        "{label}: seekable stream pixels mismatch (chunk={chunk_size})"
    );
}

/// Verify non-seekable `StreamSource` preflight (unknown & known length) and
/// forward-only chunked drain + `decode_auto` match slice decode with zero backward seeks.
pub fn assert_chunked_source_parity(
    bytes: &[u8],
    expected_fmt: CodecFormat,
    expected: &DecodedImage,
    budget: &ResourceBudget,
    chunk_size: usize,
    label: &str,
) {
    let slice_report = check_container_preflight(bytes, budget)
        .unwrap_or_else(|e| panic!("{label}: slice preflight failed: {e}"));

    // Allow enough range requests for tiny (e.g. 1-byte) chunked reads.
    let needed_reqs = (bytes.len() as u64).div_ceil(chunk_size as u64) + 16;
    let meter_budget = ResourceBudget {
        max_range_requests: budget.max_range_requests.max(needed_reqs),
        ..budget.clone()
    };

    for known_len in [false, true] {
        let reader = ChunkedReader::new(bytes, chunk_size);
        let stream = if known_len {
            StreamSource::with_len(reader, bytes.len() as u64)
        } else {
            StreamSource::new(reader)
        };
        assert!(!stream.is_seekable());
        assert!(stream.as_slice().is_none());
        let metered = MeteredSource::with_budget(stream, meter_budget.clone());
        let src_report = check_source_preflight(&metered, &meter_budget).unwrap_or_else(|e| {
            panic!(
                "{label}: check_source_preflight(known_len={known_len}, chunk={chunk_size}) failed: {e}"
            )
        });
        let snap = metered.meter().snapshot();
        assert_eq!(
            snap.backward_seeks, 0,
            "{label}: unexpected backward seek in preflight"
        );
        assert!(
            snap.bytes_read <= PREFLIGHT_HEADER_WINDOW as u64,
            "{label}: preflight read {} > window",
            snap.bytes_read
        );
        if bytes.len() < PREFLIGHT_HEADER_WINDOW
            || (known_len && bytes.len() == PREFLIGHT_HEADER_WINDOW)
        {
            assert_eq!(
                src_report, slice_report,
                "{label}: preflight report mismatch (known_len={known_len}, chunk={chunk_size})"
            );
        } else {
            assert_eq!(src_report.container, slice_report.container, "{label}");
            assert_eq!(src_report.width, slice_report.width, "{label}");
            assert_eq!(src_report.height, slice_report.height, "{label}");
        }
    }

    // Forward-only chunked drain through a non-seekable StreamSource.
    let metered = MeteredSource::with_budget(
        StreamSource::new(ChunkedReader::new(bytes, chunk_size)),
        meter_budget,
    );
    let mut drained = Vec::new();
    let mut scratch = vec![0u8; chunk_size.max(1)];
    loop {
        let n = metered
            .read_at(drained.len() as u64, &mut scratch)
            .unwrap_or_else(|e| panic!("{label}: chunked read_at failed: {e}"));
        if n == 0 {
            break;
        }
        drained.extend_from_slice(&scratch[..n]);
    }
    let snap = metered.meter().snapshot();
    assert_eq!(
        snap.backward_seeks, 0,
        "{label}: backward seek during drain"
    );
    assert_eq!(
        snap.bytes_read,
        bytes.len() as u64,
        "{label}: bytes_read mismatch"
    );
    let (fmt, dec) = decode_auto(&drained, budget)
        .unwrap_or_else(|e| panic!("{label}: decode_auto on drained stream failed: {e}"));
    assert_eq!(fmt, expected_fmt, "{label}: format mismatch");
    assert_eq!(dec.spec, expected.spec, "{label}: spec mismatch");
    assert_eq!(dec.data, expected.data, "{label}: pixel mismatch");
}

/// Build a RIFF chunk with mandatory even-byte zero padding.
pub fn riff_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if !payload.len().is_multiple_of(2) {
        out.push(0);
    }
    out
}

/// Assemble a `RIFF....WEBP` container from `(fourcc, payload)` chunks.
pub fn make_webp_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (cc, payload) in chunks {
        body.extend_from_slice(&riff_chunk(cc, payload));
    }
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Extract the exact (unpadded) payload of the first matching RIFF chunk inside a WebP.
pub fn extract_webp_chunk<'a>(webp: &'a [u8], target: &[u8; 4]) -> &'a [u8] {
    assert_eq!(&webp[..4], b"RIFF");
    assert_eq!(&webp[8..12], b"WEBP");
    let mut pos = 12;
    while pos + 8 <= webp.len() {
        let cc = &webp[pos..pos + 4];
        let len = u32::from_le_bytes(webp[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if cc == target {
            return &webp[pos + 8..pos + 8 + len];
        }
        pos += 8 + len + (len & 1);
    }
    panic!("missing WebP chunk {:?}", std::str::from_utf8(target));
}
