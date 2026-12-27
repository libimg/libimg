//! Clean-room ISO/IEC 15948 (PNG) & APNG 1.0 streaming chunk and scanline decoder
//! built over `libimg_io::deflate::{Crc32, Decompressor}`.

use std::io::{self, BufRead};

use libimg_core::{BudgetKind, Cicp, ImgError, ImgResult, ResourceBudget};
use libimg_io::deflate::{Crc32, Decompressor, MAX_WINDOW_SIZE};

use crate::sequence::{FrameBlend, FrameDisposal, check_frame_rect};

use super::filter::{
    ADAM7_PASSES, RowExpander, adam7_pass_dims, scatter_adam7_row, swap_u16_be_ne_with_simd,
    unfilter_first_row, unfilter_row,
};
use super::{
    ApngControl, ApngFrameCtrl, MAX_PNG_U31, PNG_SIGNATURE, PngBitDepth, PngColorType, PngInfo,
    PngTransparency,
};

/// Sliding-window zlib output buffer cap for bounded-memory row streaming (32 KiB window + 32 KiB).
pub(crate) const STREAM_ZBUF_CAP: usize = 64 * 1024;
/// Sliding-window zlib output buffer cap for medium budgets (amortizes 32 KiB slides).
pub(crate) const SLICE_ZBUF_CAP: usize = 128 * 1024;
/// Sliding-window zlib output buffer cap when `max_live_bytes >= 2 MiB` (cuts 32 KiB slide
/// traffic to ~14% while staying inside L2 cache).
pub(crate) const LARGE_ZBUF_CAP: usize = 256 * 1024;
/// Matches `libimg_io::deflate`'s fast-loop output headroom so the final scanline bytes stay on
/// the fast inflate path instead of falling back to the byte-at-a-time state machine.
const ZBUF_FAST_HEADROOM: usize = 320;

/// Configuration for [`PngReader::read_info`].
#[derive(Clone, Copy)]
pub(crate) struct PngReaderOptions {
    /// Stream-inflate the first pre-`IDAT` `iCCP` chunk into [`PngInfo::icc_profile`].
    pub(crate) capture_iccp: bool,
    /// Copy the first pre-`IDAT` `eXIf` chunk into [`PngInfo::exif`].
    pub(crate) capture_exif: bool,
    /// Maximum sliding-window zlib buffer size in bytes (clamped to `>= STREAM_ZBUF_CAP`).
    pub(crate) zbuf_cap: usize,
    /// Enable opt-in isolated `libimg-simd` kernels for CRC-32, Adler-32, row unfiltering, and
    /// 16-bit BE→NE swapping (clamped to `false` when compiled without the `simd` feature).
    pub(crate) simd_enabled: bool,
}

#[derive(Clone, Copy)]
struct ChunkHeader {
    len: u32,
    ctype: [u8; 4],
    offset: u64,
}

impl ChunkHeader {
    fn is_critical(self) -> bool {
        self.ctype[0].is_ascii_uppercase()
    }

    fn name(self) -> String {
        String::from_utf8_lossy(&self.ctype).into_owned()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DataKind {
    Idat,
    Fdat,
}

struct ChunkIo<R: BufRead> {
    reader: R,
    pos: u64,
    budget: ResourceBudget,
    non_data_chunks: u32,
    metadata_bytes: u64,
    pending: Option<ChunkHeader>,
    simd_enabled: bool,
}

impl<R: BufRead> ChunkIo<R> {
    fn new(reader: R, budget: ResourceBudget, simd_enabled: bool) -> Self {
        Self {
            reader,
            pos: 0,
            budget,
            non_data_chunks: 0,
            metadata_bytes: 0,
            pending: None,
            simd_enabled: cfg!(feature = "simd") && simd_enabled,
        }
    }

    fn read_exact(&mut self, mut dst: &mut [u8]) -> ImgResult<()> {
        while !dst.is_empty() {
            let avail = match self.reader.fill_buf() {
                Ok(b) => b,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            if avail.is_empty() {
                return Err(ImgError::malformed(
                    "unexpected EOF in PNG stream",
                    Some(self.pos),
                ));
            }
            let take = avail.len().min(dst.len());
            dst[..take].copy_from_slice(&avail[..take]);
            self.reader.consume(take);
            self.pos = self.pos.saturating_add(take as u64);
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn read_u32_be(&mut self) -> ImgResult<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_be_bytes(buf))
    }

    fn next_chunk_header(&mut self) -> ImgResult<ChunkHeader> {
        if let Some(hdr) = self.pending.take() {
            return Ok(hdr);
        }
        let offset = self.pos;
        let mut raw = [0u8; 8];
        self.read_exact(&mut raw)?;
        let len = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let ctype = [raw[4], raw[5], raw[6], raw[7]];
        self.budget.check_chunk_bytes(u64::from(len))?;
        if len > MAX_PNG_U31 {
            return Err(ImgError::malformed(
                "PNG chunk length exceeds 2^31 - 1",
                Some(offset),
            ));
        }
        if !ctype.iter().all(u8::is_ascii_alphabetic) {
            return Err(ImgError::malformed(
                "invalid non-ASCII-alphabetic PNG chunk type",
                Some(offset),
            ));
        }
        let is_data_chunk = matches!(&ctype, b"IDAT" | b"fdAT") && len > 0;
        if !is_data_chunk {
            self.non_data_chunks = self.non_data_chunks.saturating_add(1);
            self.budget.check_ifd_entries(self.non_data_chunks)?;
        }
        Ok(ChunkHeader { len, ctype, offset })
    }

    fn charge_metadata(&mut self, len: u32) -> ImgResult<()> {
        let len_u64 = u64::from(len);
        self.metadata_bytes = self.metadata_bytes.checked_add(len_u64).ok_or_else(|| {
            ImgError::overflow(
                "png_metadata_bytes",
                Some(self.metadata_bytes),
                Some(len_u64),
            )
        })?;
        self.budget.check_metadata_bytes(self.metadata_bytes)
    }

    fn verify_crc(&mut self, crc: &Crc32, hdr: ChunkHeader) -> ImgResult<()> {
        let expected = self.read_u32_be()?;
        let actual = crc.finalize();
        if actual != expected {
            return Err(ImgError::malformed(
                format!("PNG {} chunk CRC mismatch", hdr.name()),
                Some(hdr.offset),
            ));
        }
        Ok(())
    }

    fn read_chunk_exact(&mut self, hdr: ChunkHeader, dst: &mut [u8]) -> ImgResult<()> {
        self.read_exact(dst)?;
        let mut crc = Crc32::new();
        crc.update(&hdr.ctype);
        crc.update_with_simd(dst, self.simd_enabled);
        self.verify_crc(&crc, hdr)
    }

    fn drain_into_crc(&mut self, mut rem: u32, crc: &mut Crc32) -> ImgResult<()> {
        while rem > 0 {
            let avail = match self.reader.fill_buf() {
                Ok(b) => b,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            if avail.is_empty() {
                return Err(ImgError::malformed(
                    "unexpected EOF in PNG chunk payload",
                    Some(self.pos),
                ));
            }
            let take = avail.len().min(rem as usize);
            crc.update_with_simd(&avail[..take], self.simd_enabled);
            self.reader.consume(take);
            self.pos = self.pos.saturating_add(take as u64);
            rem -= take as u32;
        }
        Ok(())
    }

    fn skip_chunk(&mut self, hdr: ChunkHeader) -> ImgResult<()> {
        let mut crc = Crc32::new();
        crc.update(&hdr.ctype);
        self.drain_into_crc(hdr.len, &mut crc)?;
        self.verify_crc(&crc, hdr)
    }

    fn read_iccp_streaming(&mut self, hdr: ChunkHeader) -> ImgResult<Vec<u8>> {
        let mut crc = Crc32::new();
        crc.update(&hdr.ctype);
        let mut rem = hdr.len;

        // ISO/IEC 15948 §11.3.3.3: 1..=79 byte profile name + NUL + 1-byte compression method (0).
        let mut name_len = 0usize;
        let mut found_nul = false;
        let mut byte = [0u8; 1];
        for _ in 0..80 {
            if rem == 0 {
                break;
            }
            self.read_exact(&mut byte)?;
            crc.update(&byte);
            rem -= 1;
            if byte[0] == 0 {
                found_nul = true;
                break;
            }
            name_len += 1;
        }
        if !found_nul || name_len == 0 {
            return Err(ImgError::malformed(
                "invalid PNG iCCP profile name",
                Some(hdr.offset),
            ));
        }
        if rem == 0 {
            return Err(ImgError::malformed(
                "invalid PNG iCCP compression method",
                Some(hdr.offset),
            ));
        }
        self.read_exact(&mut byte)?;
        crc.update(&byte);
        rem -= 1;
        if byte[0] != 0 {
            return Err(ImgError::malformed(
                "invalid PNG iCCP compression method",
                Some(hdr.offset),
            ));
        }

        let effective_cap = self
            .budget
            .max_metadata_bytes
            .min(self.budget.max_live_bytes);
        let max_meta = usize::try_from(effective_cap).unwrap_or(usize::MAX);
        let mut dec = Decompressor::new_zlib();
        let mut out = Vec::new();
        let mut out_len = 0usize;
        let mut checked_icc_header = false;

        while !dec.is_done() {
            if rem == 0 {
                let (_, prod) = dec.read(&[], &mut out, out_len, true).map_err(|err| {
                    ImgError::malformed(
                        format!("invalid PNG iCCP zlib stream: {}", err.as_str()),
                        Some(hdr.offset),
                    )
                })?;
                out_len += prod;
            } else {
                let avail = match self.reader.fill_buf() {
                    Ok(b) => b,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                };
                if avail.is_empty() {
                    return Err(ImgError::malformed(
                        "unexpected EOF in PNG iCCP chunk",
                        Some(self.pos),
                    ));
                }
                let take = avail.len().min(rem as usize);
                let (consumed, prod) =
                    dec.read(&avail[..take], &mut out, out_len, false)
                        .map_err(|err| {
                            ImgError::malformed(
                                format!("invalid PNG iCCP zlib stream: {}", err.as_str()),
                                Some(hdr.offset),
                            )
                        })?;
                if consumed > 0 {
                    crc.update(&avail[..consumed]);
                    self.reader.consume(consumed);
                    self.pos = self.pos.saturating_add(consumed as u64);
                    rem -= consumed as u32;
                }
                out_len += prod;
                if consumed == 0 && prod == 0 && !dec.needs_output() && !dec.is_done() {
                    return Err(ImgError::malformed(
                        "PNG iCCP zlib decompressor made no progress",
                        Some(hdr.offset),
                    ));
                }
            }

            if !checked_icc_header && out_len >= 128 {
                checked_icc_header = true;
                let declared = u32::from_be_bytes([out[0], out[1], out[2], out[3]]);
                self.budget.check_metadata_bytes(u64::from(declared))?;
            }

            if dec.needs_output() {
                let grown = if out.is_empty() {
                    (hdr.len as usize).saturating_mul(2).clamp(256, 64 * 1024)
                } else {
                    out.len().saturating_mul(2)
                };
                let next = grown.min(max_meta);
                if next <= out.len() {
                    return Err(iccp_over_budget_err(max_meta, &self.budget));
                }
                out.try_reserve_exact(next - out.len())
                    .map_err(|_| iccp_over_budget_err(max_meta, &self.budget))?;
                out.resize(next, 0);
            }
        }

        if rem > 0 {
            self.drain_into_crc(rem, &mut crc)?;
        }
        self.verify_crc(&crc, hdr)?;
        out.truncate(out_len);
        Ok(out)
    }
}

pub(super) fn iccp_over_budget_err(max_meta: usize, budget: &ResourceBudget) -> ImgError {
    let observed = (max_meta as u64).saturating_add(1);
    if observed > budget.max_live_bytes {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, observed)
    } else {
        ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            budget.max_metadata_bytes,
            observed,
        )
    }
}

struct ZlibFrameStream {
    kind: DataKind,
    active: Option<(ChunkHeader, u32, Crc32)>,
    data_eof: bool,
    frame_done: bool,
    dec: Decompressor,
    zbuf: Vec<u8>,
    zpos: usize,
    zlen: usize,
    produced: u64,
    expected: u64,
    zbuf_cap: usize,
}

impl ZlibFrameStream {
    #[inline]
    fn new(zbuf_cap: usize) -> Self {
        Self {
            kind: DataKind::Idat,
            active: None,
            data_eof: false,
            frame_done: false,
            dec: Decompressor::new_zlib(),
            zbuf: Vec::new(),
            zpos: 0,
            zlen: 0,
            produced: 0,
            expected: 0,
            zbuf_cap: zbuf_cap.max(STREAM_ZBUF_CAP),
        }
    }

    fn begin_frame(
        &mut self,
        kind: DataKind,
        hdr: ChunkHeader,
        rem: u32,
        crc: Crc32,
        expected: u64,
    ) {
        self.kind = kind;
        self.active = Some((hdr, rem, crc));
        self.data_eof = false;
        self.frame_done = false;
        self.dec.reset();
        self.zpos = 0;
        self.zlen = 0;
        self.produced = 0;
        self.expected = expected;
    }

    fn ensure_zbuf(&mut self) {
        let want = self
            .expected
            .saturating_add(ZBUF_FAST_HEADROOM as u64)
            .min(self.zbuf_cap as u64) as usize;
        let want = want.max(1);
        if self.zbuf.len() < want {
            self.zbuf.resize(want, 0);
        }
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        (self.zpos < self.zlen).then(|| self.zbuf[self.zpos])
    }

    fn advance_data_chunk<R: BufRead>(
        &mut self,
        io: &mut ChunkIo<R>,
        next_seq: &mut u32,
    ) -> ImgResult<()> {
        loop {
            if let Some((hdr, rem, crc)) = self.active.take() {
                if rem > 0 {
                    self.active = Some((hdr, rem, crc));
                    return Ok(());
                }
                io.verify_crc(&crc, hdr)?;
            }
            if self.data_eof {
                return Ok(());
            }
            let hdr = io.next_chunk_header()?;
            match (self.kind, &hdr.ctype) {
                (DataKind::Idat, b"IDAT") => {
                    let mut crc = Crc32::new();
                    crc.update(&hdr.ctype);
                    self.active = Some((hdr, hdr.len, crc));
                }
                (DataKind::Fdat, b"fdAT") => {
                    let (rem, crc) = open_fdat_chunk(io, hdr, next_seq)?;
                    self.active = Some((hdr, rem, crc));
                }
                _ => {
                    io.pending = Some(hdr);
                    self.data_eof = true;
                    return Ok(());
                }
            }
        }
    }

    fn refill<R: BufRead>(&mut self, io: &mut ChunkIo<R>, next_seq: &mut u32) -> ImgResult<usize> {
        if self.produced > self.expected
            || (self.produced == self.expected && self.dec.needs_output())
        {
            return Err(ImgError::malformed(
                "PNG zlib stream contains extra decompressed bytes",
                Some(io.pos),
            ));
        }
        if self.dec.is_done() {
            return Ok(0);
        }
        self.ensure_zbuf();

        let rem_expected = self.expected - self.produced;
        if self.zlen > MAX_WINDOW_SIZE
            && (self.zlen == self.zbuf.len()
                || (self.zbuf.len() - self.zlen < ZBUF_FAST_HEADROOM && rem_expected > 0))
        {
            let drop = self.zlen - MAX_WINDOW_SIZE;
            self.zbuf.copy_within(drop..self.zlen, 0);
            self.zlen = MAX_WINDOW_SIZE;
            self.zpos = MAX_WINDOW_SIZE;
        }

        let want_room = if rem_expected == 0 {
            0
        } else {
            usize::try_from(rem_expected.saturating_add(ZBUF_FAST_HEADROOM as u64))
                .unwrap_or(usize::MAX)
        };
        let max_room = (self.zbuf.len() - self.zlen).min(want_room);
        let out_end = self.zlen + max_room;

        if self.dec.has_pending_output() {
            if rem_expected == 0 {
                return Err(ImgError::malformed(
                    "PNG zlib stream contains extra decompressed bytes",
                    Some(io.pos),
                ));
            }
            let (_, prod) = self
                .dec
                .read(&[], &mut self.zbuf[..out_end], self.zlen, false)
                .map_err(|err| {
                    ImgError::malformed(
                        format!("invalid PNG zlib stream: {}", err.as_str()),
                        Some(io.pos),
                    )
                })?;
            self.produced += prod as u64;
            if self.produced > self.expected
                || (self.produced == self.expected && self.dec.needs_output())
            {
                return Err(ImgError::malformed(
                    "PNG zlib stream contains extra decompressed bytes",
                    Some(io.pos),
                ));
            }
            self.zlen += prod;
            if prod > 0 || self.dec.is_done() {
                return Ok(prod);
            }
        }

        loop {
            self.advance_data_chunk(io, next_seq)?;
            let Some((_, rem, crc)) = self.active.as_mut() else {
                let (_, prod) = self
                    .dec
                    .read(&[], &mut self.zbuf[..out_end], self.zlen, true)
                    .map_err(|err| {
                        ImgError::malformed(
                            format!("invalid PNG zlib stream: {}", err.as_str()),
                            Some(io.pos),
                        )
                    })?;
                self.produced += prod as u64;
                if self.produced > self.expected
                    || (self.produced == self.expected && self.dec.needs_output())
                {
                    return Err(ImgError::malformed(
                        "PNG zlib stream contains extra decompressed bytes",
                        Some(io.pos),
                    ));
                }
                self.zlen += prod;
                if prod > 0 || self.dec.is_done() {
                    return Ok(prod);
                }
                return Err(ImgError::malformed(
                    "incomplete PNG zlib stream",
                    Some(io.pos),
                ));
            };

            let avail = match io.reader.fill_buf() {
                Ok(b) => b,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            if avail.is_empty() {
                return Err(ImgError::malformed(
                    "unexpected EOF inside PNG image data chunk",
                    Some(io.pos),
                ));
            }
            let take = avail.len().min(*rem as usize);
            let (consumed, prod) = self
                .dec
                .read(&avail[..take], &mut self.zbuf[..out_end], self.zlen, false)
                .map_err(|err| {
                    ImgError::malformed(
                        format!("invalid PNG zlib stream: {}", err.as_str()),
                        Some(io.pos),
                    )
                })?;
            if consumed > 0 {
                crc.update_with_simd(&avail[..consumed], io.simd_enabled);
                io.reader.consume(consumed);
                io.pos = io.pos.saturating_add(consumed as u64);
                *rem -= consumed as u32;
            }
            self.produced += prod as u64;
            if self.produced > self.expected
                || (self.produced == self.expected && self.dec.needs_output())
            {
                return Err(ImgError::malformed(
                    "PNG zlib stream contains extra decompressed bytes",
                    Some(io.pos),
                ));
            }
            self.zlen += prod;
            if prod > 0 || self.dec.is_done() {
                return Ok(prod);
            }
            if consumed == 0 {
                return Err(ImgError::malformed(
                    "PNG zlib decompressor made no progress",
                    Some(io.pos),
                ));
            }
        }
    }

    #[inline]
    fn read_scanline_into<R: BufRead>(
        &mut self,
        io: &mut ChunkIo<R>,
        next_seq: &mut u32,
        dst: &mut [u8],
    ) -> ImgResult<u8> {
        let need = dst.len() + 1;
        if self.zlen - self.zpos >= need {
            let filter = self.zbuf[self.zpos];
            dst.copy_from_slice(&self.zbuf[self.zpos + 1..self.zpos + need]);
            self.zpos += need;
            return Ok(filter);
        }
        self.read_scanline_into_slow(io, next_seq, dst)
    }

    fn read_scanline_into_slow<R: BufRead>(
        &mut self,
        io: &mut ChunkIo<R>,
        next_seq: &mut u32,
        mut dst: &mut [u8],
    ) -> ImgResult<u8> {
        if self.zpos == self.zlen && self.refill(io, next_seq)? == 0 {
            return Err(ImgError::malformed(
                "truncated PNG scanline stream",
                Some(io.pos),
            ));
        }
        let filter = self.zbuf[self.zpos];
        self.zpos += 1;
        while !dst.is_empty() {
            if self.zpos == self.zlen && self.refill(io, next_seq)? == 0 {
                return Err(ImgError::malformed(
                    "truncated PNG scanline stream",
                    Some(io.pos),
                ));
            }
            let take = (self.zlen - self.zpos).min(dst.len());
            dst[..take].copy_from_slice(&self.zbuf[self.zpos..self.zpos + take]);
            self.zpos += take;
            dst = &mut dst[take..];
        }
        Ok(filter)
    }

    #[inline]
    fn read_scanline_append<R: BufRead>(
        &mut self,
        io: &mut ChunkIo<R>,
        next_seq: &mut u32,
        row_bytes: usize,
        out: &mut Vec<u8>,
    ) -> ImgResult<u8> {
        let need = row_bytes + 1;
        if self.zlen - self.zpos >= need {
            let filter = self.zbuf[self.zpos];
            out.extend_from_slice(&self.zbuf[self.zpos + 1..self.zpos + need]);
            self.zpos += need;
            return Ok(filter);
        }
        self.read_scanline_append_slow(io, next_seq, row_bytes, out)
    }

    fn read_scanline_append_slow<R: BufRead>(
        &mut self,
        io: &mut ChunkIo<R>,
        next_seq: &mut u32,
        mut rem: usize,
        out: &mut Vec<u8>,
    ) -> ImgResult<u8> {
        if self.zpos == self.zlen && self.refill(io, next_seq)? == 0 {
            return Err(ImgError::malformed(
                "truncated PNG scanline stream",
                Some(io.pos),
            ));
        }
        let filter = self.zbuf[self.zpos];
        self.zpos += 1;
        while rem > 0 {
            if self.zpos == self.zlen && self.refill(io, next_seq)? == 0 {
                return Err(ImgError::malformed(
                    "truncated PNG scanline stream",
                    Some(io.pos),
                ));
            }
            let take = (self.zlen - self.zpos).min(rem);
            out.extend_from_slice(&self.zbuf[self.zpos..self.zpos + take]);
            self.zpos += take;
            rem -= take;
        }
        Ok(filter)
    }

    fn finish_frame<R: BufRead>(
        &mut self,
        io: &mut ChunkIo<R>,
        next_seq: &mut u32,
    ) -> ImgResult<()> {
        if self.frame_done {
            return Ok(());
        }
        if self.zpos != self.zlen || self.produced != self.expected {
            return Err(ImgError::malformed(
                "PNG zlib stream length mismatch",
                Some(io.pos),
            ));
        }
        while !self.dec.is_done() {
            let prod = self.refill(io, next_seq)?;
            if prod > 0 {
                return Err(ImgError::malformed(
                    "PNG zlib stream contains extra decompressed bytes",
                    Some(io.pos),
                ));
            }
        }
        // Drain and CRC-verify any remaining bytes in the active chunk and any trailing
        // consecutive IDAT/fdAT chunks (e.g. empty trailing IDAT chunks).
        loop {
            if let Some((hdr, rem, mut crc)) = self.active.take() {
                if rem > 0 {
                    io.drain_into_crc(rem, &mut crc)?;
                }
                io.verify_crc(&crc, hdr)?;
            }
            if self.data_eof {
                break;
            }
            let hdr = io.next_chunk_header()?;
            match (self.kind, &hdr.ctype) {
                (DataKind::Idat, b"IDAT") => {
                    let mut crc = Crc32::new();
                    crc.update(&hdr.ctype);
                    self.active = Some((hdr, hdr.len, crc));
                }
                (DataKind::Fdat, b"fdAT") => {
                    let (rem, crc) = open_fdat_chunk(io, hdr, next_seq)?;
                    self.active = Some((hdr, rem, crc));
                }
                _ => {
                    io.pending = Some(hdr);
                    self.data_eof = true;
                    break;
                }
            }
        }
        self.frame_done = true;
        Ok(())
    }
}

fn check_apng_seq(actual: u32, next_seq: &mut u32, offset: u64) -> ImgResult<()> {
    if actual != *next_seq {
        return Err(ImgError::malformed(
            format!(
                "APNG sequence number mismatch: expected {}, got {actual}",
                *next_seq
            ),
            Some(offset),
        ));
    }
    *next_seq = next_seq
        .checked_add(1)
        .ok_or_else(|| ImgError::overflow("apng_sequence_number", Some(u64::from(actual)), None))?;
    Ok(())
}

fn open_fdat_chunk<R: BufRead>(
    io: &mut ChunkIo<R>,
    hdr: ChunkHeader,
    next_seq: &mut u32,
) -> ImgResult<(u32, Crc32)> {
    if hdr.len < 4 {
        return Err(ImgError::malformed(
            "APNG fdAT chunk shorter than 4-byte sequence number",
            Some(hdr.offset),
        ));
    }
    let mut seq_bytes = [0u8; 4];
    io.read_exact(&mut seq_bytes)?;
    let mut crc = Crc32::new();
    crc.update(&hdr.ctype);
    crc.update(&seq_bytes);
    check_apng_seq(u32::from_be_bytes(seq_bytes), next_seq, hdr.offset)?;
    Ok((hdr.len - 4, crc))
}

pub(super) fn parse_fctl_payload(
    payload: &[u8; 26],
    canvas_w: u32,
    canvas_h: u32,
    offset: u64,
) -> ImgResult<(u32, ApngFrameCtrl)> {
    let seq = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let width = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let height = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]);
    let x_offset = u32::from_be_bytes([payload[12], payload[13], payload[14], payload[15]]);
    let y_offset = u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
    check_frame_rect(
        canvas_w,
        canvas_h,
        x_offset,
        y_offset,
        width,
        height,
        "APNG fcTL",
    )?;
    let delay_num = u16::from_be_bytes([payload[20], payload[21]]);
    let delay_den = u16::from_be_bytes([payload[22], payload[23]]);
    let den = if delay_den == 0 {
        100u64
    } else {
        u64::from(delay_den)
    };
    let delay_ms = u32::try_from((u64::from(delay_num) * 1000 + den / 2) / den).unwrap_or(u32::MAX);
    let disposal = match payload[24] {
        0 => FrameDisposal::None,
        1 => FrameDisposal::Background,
        2 => FrameDisposal::Previous,
        other => {
            return Err(ImgError::malformed(
                format!("invalid APNG fcTL dispose_op {other}"),
                Some(offset),
            ));
        }
    };
    let blend = match payload[25] {
        0 => FrameBlend::Source,
        1 => FrameBlend::Over,
        other => {
            return Err(ImgError::malformed(
                format!("invalid APNG fcTL blend_op {other}"),
                Some(offset),
            ));
        }
    };
    Ok((
        seq,
        ApngFrameCtrl {
            width,
            height,
            x_offset,
            y_offset,
            delay_ms,
            disposal,
            blend,
        },
    ))
}

fn check_pre_plte_unique(
    hdr: ChunkHeader,
    saw_plte: bool,
    seen: &mut bool,
    expected_len: Option<u32>,
) -> ImgResult<()> {
    if *seen {
        return Err(ImgError::malformed(
            format!("duplicate PNG {} chunk", hdr.name()),
            Some(hdr.offset),
        ));
    }
    if saw_plte {
        return Err(ImgError::malformed(
            format!("PNG {} chunk must precede PLTE", hdr.name()),
            Some(hdr.offset),
        ));
    }
    if let Some(exp) = expected_len
        && hdr.len != exp
    {
        return Err(ImgError::malformed(
            format!("invalid PNG {} chunk length {}", hdr.name(), hdr.len),
            Some(hdr.offset),
        ));
    }
    *seen = true;
    Ok(())
}

/// Streaming PNG/APNG reader operating over any [`BufRead`].
///
/// Row and zlib sliding-window buffers are allocated lazily on the first scanline or frame read,
/// so header inspection and budget rejection never allocate raster scratch.
pub(crate) struct PngReader<R: BufRead> {
    io: ChunkIo<R>,
    info: PngInfo,
    stream: ZlibFrameStream,
    frame_width: u32,
    frame_height: u32,
    frame_row: u32,
    next_seq: u32,
    fctl_count: u32,
    prev_raw: Vec<u8>,
    cur_raw: Vec<u8>,
    saw_iend: bool,
}

struct ParsedPngHeader<R: BufRead> {
    io: ChunkIo<R>,
    info: PngInfo,
    first_idat: ChunkHeader,
    expected_raw: u64,
    next_seq: u32,
    fctl_count: u32,
}

impl<R: BufRead> PngReader<R> {
    /// Parse and CRC-verify the PNG signature, `IHDR`, and all pre-`IDAT` chunks, stopping at the
    /// start of the first `IDAT` chunk payload without inflating any image data.
    ///
    /// Inlined around the compact [`Self::read_info_header`] so the `~25 KiB` [`Decompressor`] is
    /// initialized directly in the caller's slot instead of being copied out of `Result<Self>`.
    #[inline]
    pub(crate) fn read_info(
        reader: R,
        budget: &ResourceBudget,
        opts: PngReaderOptions,
    ) -> ImgResult<Self> {
        let hdr = Self::read_info_header(reader, budget, opts)?;
        let width = hdr.info.width;
        let height = hdr.info.height;
        let mut crc = Crc32::new();
        crc.update(&hdr.first_idat.ctype);
        let mut stream = ZlibFrameStream::new(opts.zbuf_cap);
        stream.dec.set_simd_enabled(opts.simd_enabled);
        stream.active = Some((hdr.first_idat, hdr.first_idat.len, crc));
        stream.expected = hdr.expected_raw;
        Ok(Self {
            io: hdr.io,
            info: hdr.info,
            stream,
            frame_width: width,
            frame_height: height,
            frame_row: 0,
            next_seq: hdr.next_seq,
            fctl_count: hdr.fctl_count,
            prev_raw: Vec::new(),
            cur_raw: Vec::new(),
            saw_iend: false,
        })
    }

    fn read_info_header(
        reader: R,
        budget: &ResourceBudget,
        opts: PngReaderOptions,
    ) -> ImgResult<ParsedPngHeader<R>> {
        let mut io = ChunkIo::new(reader, budget.clone(), opts.simd_enabled);

        let mut sig = [0u8; 8];
        io.read_exact(&mut sig)?;
        if sig != PNG_SIGNATURE {
            return Err(ImgError::malformed("invalid PNG signature", Some(0)));
        }

        // Read IHDR directly so `non_data_chunks` matches `preflight.rs` (IHDR excluded).
        let mut ihdr_raw_hdr = [0u8; 8];
        io.read_exact(&mut ihdr_raw_hdr)?;
        let ihdr_hdr = ChunkHeader {
            len: u32::from_be_bytes([
                ihdr_raw_hdr[0],
                ihdr_raw_hdr[1],
                ihdr_raw_hdr[2],
                ihdr_raw_hdr[3],
            ]),
            ctype: [
                ihdr_raw_hdr[4],
                ihdr_raw_hdr[5],
                ihdr_raw_hdr[6],
                ihdr_raw_hdr[7],
            ],
            offset: 8,
        };
        if &ihdr_hdr.ctype != b"IHDR" || ihdr_hdr.len != 13 {
            return Err(ImgError::malformed(
                "PNG must start with 13-byte IHDR chunk",
                Some(8),
            ));
        }
        let mut ihdr = [0u8; 13];
        io.read_chunk_exact(ihdr_hdr, &mut ihdr)?;

        let width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
        let height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
        let (color_type, bit_depth) = PngColorType::parse_with_depth(ihdr[9], ihdr[8])?;
        if ihdr[10] != 0 || ihdr[11] != 0 || ihdr[12] > 1 {
            return Err(ImgError::malformed(
                "invalid PNG IHDR compression/filter/interlace method",
                Some(8),
            ));
        }
        budget.check_dimensions(width, height)?;
        if width == 0 || height == 0 || width > MAX_PNG_U31 || height > MAX_PNG_U31 {
            return Err(ImgError::malformed(
                "PNG IHDR dimensions out of range (1..=2^31-1)",
                Some(8),
            ));
        }

        let mut info = PngInfo {
            width,
            height,
            color_type,
            bit_depth,
            interlaced: ihdr[12] == 1,
            palette: Vec::new(),
            trns: PngTransparency::None,
            cicp: None,
            icc_profile: None,
            exif: None,
            animation: None,
        };

        let mut saw_plte = false;
        let mut saw_trns = false;
        let mut saw_srgb = false;
        let mut saw_gama = false;
        let mut saw_chrm = false;
        let mut saw_cicp = false;
        let mut saw_iccp = false;
        let mut saw_phys = false;
        let mut saw_fctl = false;
        let mut next_seq = 0u32;
        let mut fctl_count = 0u32;

        let first_idat = loop {
            let hdr = io.next_chunk_header()?;
            match &hdr.ctype {
                b"IDAT" => break hdr,
                b"IHDR" => {
                    return Err(ImgError::malformed(
                        "duplicate PNG IHDR chunk",
                        Some(hdr.offset),
                    ));
                }
                b"IEND" => {
                    return Err(ImgError::malformed(
                        "PNG missing IDAT chunk before IEND",
                        Some(hdr.offset),
                    ));
                }
                b"fdAT" => {
                    return Err(ImgError::malformed(
                        "APNG fdAT chunk before IDAT",
                        Some(hdr.offset),
                    ));
                }
                b"PLTE" => {
                    io.charge_metadata(hdr.len)?;
                    if saw_plte {
                        return Err(ImgError::malformed(
                            "duplicate PNG PLTE chunk",
                            Some(hdr.offset),
                        ));
                    }
                    if saw_trns {
                        return Err(ImgError::malformed(
                            "PNG PLTE chunk must precede tRNS",
                            Some(hdr.offset),
                        ));
                    }
                    if matches!(
                        color_type,
                        PngColorType::Grayscale | PngColorType::GrayscaleAlpha
                    ) {
                        return Err(ImgError::malformed(
                            "PNG PLTE chunk is forbidden for grayscale color types",
                            Some(hdr.offset),
                        ));
                    }
                    if hdr.len == 0 || hdr.len > 768 || !hdr.len.is_multiple_of(3) {
                        return Err(ImgError::malformed(
                            format!("invalid PNG PLTE chunk length {}", hdr.len),
                            Some(hdr.offset),
                        ));
                    }
                    let entries = (hdr.len / 3) as usize;
                    if color_type == PngColorType::Indexed && entries > (1usize << bit_depth.bits())
                    {
                        return Err(ImgError::malformed(
                            format!(
                                "PNG PLTE has {entries} entries, exceeding {}-bit index range",
                                bit_depth.bits()
                            ),
                            Some(hdr.offset),
                        ));
                    }
                    let mut raw = [0u8; 768];
                    let slice = &mut raw[..hdr.len as usize];
                    io.read_chunk_exact(hdr, slice)?;
                    if color_type == PngColorType::Indexed {
                        info.palette.reserve_exact(entries);
                        for &rgb in slice.as_chunks::<3>().0 {
                            info.palette.push(rgb);
                        }
                    }
                    saw_plte = true;
                }
                b"tRNS" => {
                    io.charge_metadata(hdr.len)?;
                    if saw_trns {
                        return Err(ImgError::malformed(
                            "duplicate PNG tRNS chunk",
                            Some(hdr.offset),
                        ));
                    }
                    info.trns = match color_type {
                        PngColorType::Grayscale => {
                            if hdr.len != 2 {
                                return Err(ImgError::malformed(
                                    "PNG grayscale tRNS chunk must be 2 bytes",
                                    Some(hdr.offset),
                                ));
                            }
                            let mut buf = [0u8; 2];
                            io.read_chunk_exact(hdr, &mut buf)?;
                            PngTransparency::Gray(u16::from_be_bytes(buf))
                        }
                        PngColorType::Rgb => {
                            if hdr.len != 6 {
                                return Err(ImgError::malformed(
                                    "PNG RGB tRNS chunk must be 6 bytes",
                                    Some(hdr.offset),
                                ));
                            }
                            let mut buf = [0u8; 6];
                            io.read_chunk_exact(hdr, &mut buf)?;
                            PngTransparency::Rgb(
                                u16::from_be_bytes([buf[0], buf[1]]),
                                u16::from_be_bytes([buf[2], buf[3]]),
                                u16::from_be_bytes([buf[4], buf[5]]),
                            )
                        }
                        PngColorType::Indexed => {
                            if !saw_plte {
                                return Err(ImgError::malformed(
                                    "PNG indexed tRNS chunk must follow PLTE",
                                    Some(hdr.offset),
                                ));
                            }
                            if hdr.len as usize > info.palette.len() {
                                return Err(ImgError::malformed(
                                    "PNG indexed tRNS chunk exceeds PLTE entry count",
                                    Some(hdr.offset),
                                ));
                            }
                            if hdr.len == 0 {
                                // All palette entries default to opaque 255 (ISO/IEC 15948
                                // §11.3.2.1); still verify the chunk CRC and track `saw_trns`.
                                io.read_chunk_exact(hdr, &mut [])?;
                                PngTransparency::None
                            } else {
                                let mut alphas = vec![0u8; hdr.len as usize];
                                io.read_chunk_exact(hdr, &mut alphas)?;
                                PngTransparency::Palette(alphas)
                            }
                        }
                        PngColorType::GrayscaleAlpha | PngColorType::Rgba => {
                            return Err(ImgError::malformed(
                                "PNG tRNS chunk is forbidden for color types with alpha",
                                Some(hdr.offset),
                            ));
                        }
                    };
                    saw_trns = true;
                }
                b"sRGB" => {
                    io.charge_metadata(hdr.len)?;
                    check_pre_plte_unique(hdr, saw_plte, &mut saw_srgb, Some(1))?;
                    let mut buf = [0u8; 1];
                    io.read_chunk_exact(hdr, &mut buf)?;
                    if buf[0] > 3 {
                        return Err(ImgError::malformed(
                            format!("invalid PNG sRGB rendering intent {}", buf[0]),
                            Some(hdr.offset),
                        ));
                    }
                }
                b"gAMA" => {
                    io.charge_metadata(hdr.len)?;
                    check_pre_plte_unique(hdr, saw_plte, &mut saw_gama, Some(4))?;
                    let mut buf = [0u8; 4];
                    io.read_chunk_exact(hdr, &mut buf)?;
                }
                b"cHRM" => {
                    io.charge_metadata(hdr.len)?;
                    check_pre_plte_unique(hdr, saw_plte, &mut saw_chrm, Some(32))?;
                    let mut buf = [0u8; 32];
                    io.read_chunk_exact(hdr, &mut buf)?;
                }
                b"cICP" => {
                    io.charge_metadata(hdr.len)?;
                    check_pre_plte_unique(hdr, saw_plte, &mut saw_cicp, Some(4))?;
                    let mut buf = [0u8; 4];
                    io.read_chunk_exact(hdr, &mut buf)?;
                    if buf[3] > 1 {
                        return Err(ImgError::malformed(
                            format!("invalid PNG cICP video full-range flag {}", buf[3]),
                            Some(hdr.offset),
                        ));
                    }
                    info.cicp = Some(Cicp {
                        color_primaries: buf[0],
                        transfer_characteristics: buf[1],
                        matrix_coefficients: buf[2],
                        full_range: buf[3] == 1,
                    });
                }
                b"pHYs" => {
                    io.charge_metadata(hdr.len)?;
                    check_pre_plte_unique(hdr, false, &mut saw_phys, Some(9))?;
                    let mut buf = [0u8; 9];
                    io.read_chunk_exact(hdr, &mut buf)?;
                    if buf[8] > 1 {
                        return Err(ImgError::malformed(
                            format!("invalid PNG pHYs unit specifier {}", buf[8]),
                            Some(hdr.offset),
                        ));
                    }
                }
                b"iCCP" => {
                    io.charge_metadata(hdr.len)?;
                    check_pre_plte_unique(hdr, saw_plte, &mut saw_iccp, None)?;
                    if opts.capture_iccp && budget.max_metadata_bytes > 0 {
                        info.icc_profile = Some(io.read_iccp_streaming(hdr)?);
                    } else {
                        io.skip_chunk(hdr)?;
                    }
                }
                b"eXIf" => {
                    io.charge_metadata(hdr.len)?;
                    if opts.capture_exif && info.exif.is_none() {
                        budget.check_alloc_bytes(u64::from(hdr.len))?;
                        let mut buf = vec![0u8; hdr.len as usize];
                        io.read_chunk_exact(hdr, &mut buf)?;
                        info.exif = Some(buf);
                    } else {
                        io.skip_chunk(hdr)?;
                    }
                }
                b"acTL" => {
                    if info.animation.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate APNG acTL chunk",
                            Some(hdr.offset),
                        ));
                    }
                    if hdr.len != 8 {
                        return Err(ImgError::malformed(
                            "APNG acTL chunk must be 8 bytes",
                            Some(hdr.offset),
                        ));
                    }
                    let mut buf = [0u8; 8];
                    io.read_chunk_exact(hdr, &mut buf)?;
                    let num_frames = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
                    let num_plays = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
                    if num_frames == 0 {
                        return Err(ImgError::malformed(
                            "APNG acTL num_frames must be >= 1",
                            Some(hdr.offset),
                        ));
                    }
                    budget.check_frames(num_frames)?;
                    info.animation = Some(ApngControl {
                        num_frames,
                        num_plays,
                    });
                }
                b"fcTL" => {
                    if saw_fctl {
                        return Err(ImgError::malformed(
                            "multiple APNG fcTL chunks before IDAT",
                            Some(hdr.offset),
                        ));
                    }
                    if hdr.len != 26 {
                        return Err(ImgError::malformed(
                            "APNG fcTL chunk must be 26 bytes",
                            Some(hdr.offset),
                        ));
                    }
                    let mut buf = [0u8; 26];
                    io.read_chunk_exact(hdr, &mut buf)?;
                    let (seq, fc) = parse_fctl_payload(&buf, width, height, hdr.offset)?;
                    check_apng_seq(seq, &mut next_seq, hdr.offset)?;
                    if fc.width != width
                        || fc.height != height
                        || fc.x_offset != 0
                        || fc.y_offset != 0
                    {
                        return Err(ImgError::malformed(
                            "APNG fcTL before IDAT must match full IHDR canvas",
                            Some(hdr.offset),
                        ));
                    }
                    fctl_count = fctl_count.saturating_add(1);
                    budget.check_frames(fctl_count)?;
                    saw_fctl = true;
                }
                _ => {
                    if hdr.is_critical() {
                        return Err(ImgError::malformed(
                            format!("unknown critical PNG chunk {}", hdr.name()),
                            Some(hdr.offset),
                        ));
                    }
                    io.charge_metadata(hdr.len)?;
                    io.skip_chunk(hdr)?;
                }
            }
        };

        if color_type == PngColorType::Indexed && !saw_plte {
            return Err(ImgError::malformed(
                "PNG indexed image missing required PLTE chunk",
                Some(first_idat.offset),
            ));
        }
        if saw_fctl && info.animation.is_none() {
            return Err(ImgError::malformed(
                "APNG fcTL chunk present without acTL",
                Some(first_idat.offset),
            ));
        }

        let expected_raw = info.frame_raw_bytes(width, height)?;
        Ok(ParsedPngHeader {
            io,
            info,
            first_idat,
            expected_raw,
            next_seq,
            fctl_count,
        })
    }

    #[inline]
    pub(crate) fn set_simd_enabled(&mut self, enabled: bool) {
        let active = cfg!(feature = "simd") && enabled;
        self.io.simd_enabled = active;
        self.stream.dec.set_simd_enabled(active);
    }

    pub(crate) fn info(&self) -> &PngInfo {
        &self.info
    }

    pub(crate) fn take_icc_profile(&mut self) -> Option<Vec<u8>> {
        self.info.icc_profile.take()
    }

    pub(crate) fn take_exif(&mut self) -> Option<Vec<u8>> {
        self.info.exif.take()
    }

    /// Read the next expanded, native-endian scanline of a non-interlaced frame into `dst`.
    ///
    /// Returns `Ok(false)` once all `height` rows have been read, after finishing and verifying
    /// the frame's zlib stream (Adler-32) and remaining consecutive `IDAT` CRCs.
    pub(crate) fn read_row(&mut self, dst: &mut [u8]) -> ImgResult<bool> {
        if self.info.interlaced {
            return Err(ImgError::unsupported(
                "row-by-row PNG reading does not support Adam7 interlacing",
                None,
            ));
        }
        if self.frame_row >= self.frame_height {
            self.stream.finish_frame(&mut self.io, &mut self.next_seq)?;
            return Ok(false);
        }

        let width = self.frame_width as usize;
        let raw_row_bytes = self.info.raw_row_bytes(width)?;
        let bpp = self.info.filter_bpp();
        let is_first = self.frame_row == 0;

        if self.prev_raw.len() < raw_row_bytes {
            self.prev_raw.resize(raw_row_bytes, 0);
        }

        let simd = self.io.simd_enabled;
        if self.info.is_direct_layout() {
            let filter = self
                .stream
                .read_scanline_into(&mut self.io, &mut self.next_seq, dst)?;
            if is_first {
                unfilter_first_row(filter, dst, bpp, simd)?;
            } else {
                unfilter_row(filter, dst, &self.prev_raw[..raw_row_bytes], bpp, simd)?;
            }
            // Filters 0 (None) and 1 (Sub) never read the preceding row, so skip copying `dst`
            // into `prev_raw` whenever the next scanline's filter byte is already buffered and
            // does not depend on `prev_raw`.
            if self.frame_row + 1 < self.frame_height
                && !matches!(self.stream.peek_byte(), Some(0 | 1))
            {
                self.prev_raw[..raw_row_bytes].copy_from_slice(dst);
            }
            if self.info.bit_depth == PngBitDepth::Sixteen {
                swap_u16_be_ne_with_simd(dst, simd);
            }
        } else {
            if self.cur_raw.len() < raw_row_bytes {
                self.cur_raw.resize(raw_row_bytes, 0);
            }
            let cur = &mut self.cur_raw[..raw_row_bytes];
            let filter = self
                .stream
                .read_scanline_into(&mut self.io, &mut self.next_seq, cur)?;
            if is_first {
                unfilter_first_row(filter, cur, bpp, simd)?;
            } else {
                unfilter_row(filter, cur, &self.prev_raw[..raw_row_bytes], bpp, simd)?;
            }
            let expander = RowExpander {
                color_type: self.info.color_type,
                bit_depth: self.info.bit_depth,
                palette: &self.info.palette,
                trns: &self.info.trns,
            };
            expander.expand_row(cur, width, dst)?;
            std::mem::swap(&mut self.prev_raw, &mut self.cur_raw);
        }

        self.frame_row += 1;
        Ok(true)
    }

    /// Decode the current frame into a newly allocated, exact-capacity native-endian `Vec<u8>`.
    ///
    /// For non-interlaced direct 8-bit and 16-bit formats, avoids zero-filling the output buffer
    /// and unfilters each row directly against the previous row already in `out` (deferring the
    /// 16-bit BE→NE byte swap of row `y - 1` until immediately after row `y` is unfiltered so
    /// both rows remain hot in L1 cache with zero extra row copy).
    pub(super) fn read_frame_vec(&mut self, expected_out: usize) -> ImgResult<Vec<u8>> {
        let width = self.frame_width as usize;
        let height = self.frame_height as usize;
        let out_row_bytes = self.info.output_row_bytes(width)?;

        if !self.info.interlaced && self.info.is_direct_layout() {
            let bpp = self.info.filter_bpp();
            let is_u16 = self.info.bit_depth == PngBitDepth::Sixteen;
            let simd = self.io.simd_enabled;
            let mut out = Vec::with_capacity(expected_out);

            for y in 0..height {
                let start = out.len();
                let filter = self.stream.read_scanline_append(
                    &mut self.io,
                    &mut self.next_seq,
                    out_row_bytes,
                    &mut out,
                )?;
                if y == 0 {
                    unfilter_first_row(filter, &mut out[start..], bpp, simd)?;
                } else {
                    let (head, cur) = out.split_at_mut(start);
                    let prev = &mut head[start - out_row_bytes..start];
                    unfilter_row(filter, cur, prev, bpp, simd)?;
                    if is_u16 {
                        swap_u16_be_ne_with_simd(prev, simd);
                    }
                }
            }
            if is_u16 && height > 0 {
                let last = out.len() - out_row_bytes;
                swap_u16_be_ne_with_simd(&mut out[last..], simd);
            }
            self.frame_row = self.frame_height;
            self.stream.finish_frame(&mut self.io, &mut self.next_seq)?;
            return Ok(out);
        }

        if !self.info.interlaced {
            let mut out = Vec::with_capacity(expected_out);
            let mut row_scratch = vec![0u8; out_row_bytes];
            for _ in 0..height {
                if !self.read_row(&mut row_scratch)? {
                    return Err(ImgError::malformed(
                        "truncated PNG scanline stream",
                        Some(self.io.pos),
                    ));
                }
                out.extend_from_slice(&row_scratch);
            }
            self.stream.finish_frame(&mut self.io, &mut self.next_seq)?;
            return Ok(out);
        }

        let mut out = vec![0u8; expected_out];
        self.read_interlaced_into(&mut out)?;
        Ok(out)
    }

    /// Decode the next frame (`IDAT` initially, then subsequent APNG `fcTL` + `fdAT` frames) into
    /// `dst` in expanded native-endian layout, returning `(width, height, bytes_written)`.
    pub(super) fn next_frame_into(&mut self, dst: &mut [u8]) -> ImgResult<(u32, u32, usize)> {
        if self.stream.frame_done {
            self.advance_to_next_apng_frame()?;
        }
        let width = self.frame_width as usize;
        let height = self.frame_height as usize;
        let out_row_bytes = self.info.output_row_bytes(width)?;
        let total = out_row_bytes
            .checked_mul(height)
            .ok_or_else(|| ImgError::overflow("png_frame_bytes", None, None))?;
        if total > dst.len() {
            return Err(ImgError::malformed_bounds(
                "PNG frame output buffer too small",
                None,
                total as u64,
                dst.len() as u64,
            ));
        }
        let target = &mut dst[..total];
        if self.info.interlaced {
            self.read_interlaced_into(target)?;
        } else if self.info.is_direct_layout() {
            let bpp = self.info.filter_bpp();
            let is_u16 = self.info.bit_depth == PngBitDepth::Sixteen;
            let simd = self.io.simd_enabled;
            for y in 0..height {
                let start = y * out_row_bytes;
                let (head, tail) = target.split_at_mut(start);
                let cur = &mut tail[..out_row_bytes];
                let filter =
                    self.stream
                        .read_scanline_into(&mut self.io, &mut self.next_seq, cur)?;
                if y == 0 {
                    unfilter_first_row(filter, cur, bpp, simd)?;
                } else {
                    let prev = &mut head[start - out_row_bytes..start];
                    unfilter_row(filter, cur, prev, bpp, simd)?;
                    if is_u16 {
                        swap_u16_be_ne_with_simd(prev, simd);
                    }
                }
            }
            if is_u16 && height > 0 {
                swap_u16_be_ne_with_simd(&mut target[total - out_row_bytes..], simd);
            }
            self.frame_row = self.frame_height;
            self.stream.finish_frame(&mut self.io, &mut self.next_seq)?;
        } else {
            for row in target.chunks_exact_mut(out_row_bytes) {
                if !self.read_row(row)? {
                    return Err(ImgError::malformed(
                        "truncated PNG scanline stream",
                        Some(self.io.pos),
                    ));
                }
            }
            self.stream.finish_frame(&mut self.io, &mut self.next_seq)?;
        }
        Ok((self.frame_width, self.frame_height, total))
    }

    fn read_interlaced_into(&mut self, dst: &mut [u8]) -> ImgResult<()> {
        let width = self.frame_width as usize;
        let height = self.frame_height as usize;
        let bpp = self.info.filter_bpp();
        let out_bpp = self.info.output_bpp();
        let out_stride = width * out_bpp;
        let max_raw_row = self.info.raw_row_bytes(width)?;
        if self.prev_raw.len() < max_raw_row {
            self.prev_raw.resize(max_raw_row, 0);
        }
        if self.cur_raw.len() < max_raw_row {
            self.cur_raw.resize(max_raw_row, 0);
        }
        let mut expanded = vec![0u8; out_stride];
        let expander = RowExpander {
            color_type: self.info.color_type,
            bit_depth: self.info.bit_depth,
            palette: &self.info.palette,
            trns: &self.info.trns,
        };

        for pass in ADAM7_PASSES {
            let (pw, ph) = adam7_pass_dims(width, height, pass);
            if pw == 0 || ph == 0 {
                continue;
            }
            let (x0, y0, dx, dy) = pass;
            let pass_raw_bytes = self.info.raw_row_bytes(pw)?;
            let pass_out_bytes = pw * out_bpp;
            for py in 0..ph {
                let cur = &mut self.cur_raw[..pass_raw_bytes];
                let filter =
                    self.stream
                        .read_scanline_into(&mut self.io, &mut self.next_seq, cur)?;
                if py == 0 {
                    unfilter_first_row(filter, cur, bpp, self.io.simd_enabled)?;
                } else {
                    unfilter_row(
                        filter,
                        cur,
                        &self.prev_raw[..pass_raw_bytes],
                        bpp,
                        self.io.simd_enabled,
                    )?;
                }
                let dst_y = y0 + py * dy;
                let dst_row = &mut dst[dst_y * out_stride..(dst_y + 1) * out_stride];
                if x0 == 0 && dx == 1 {
                    expander.expand_row(cur, pw, dst_row)?;
                } else {
                    expander.expand_row(cur, pw, &mut expanded[..pass_out_bytes])?;
                    scatter_adam7_row(&expanded[..pass_out_bytes], dst_row, pw, x0, dx, out_bpp);
                }
                std::mem::swap(&mut self.prev_raw, &mut self.cur_raw);
            }
        }

        self.frame_row = self.frame_height;
        self.stream.finish_frame(&mut self.io, &mut self.next_seq)
    }

    fn advance_to_next_apng_frame(&mut self) -> ImgResult<()> {
        let mut pending_fctl: Option<ApngFrameCtrl> = None;
        loop {
            let hdr = self.io.next_chunk_header()?;
            match &hdr.ctype {
                b"fcTL" => {
                    if pending_fctl.is_some() {
                        return Err(ImgError::malformed(
                            "APNG fcTL missing corresponding fdAT chunk",
                            Some(hdr.offset),
                        ));
                    }
                    if hdr.len != 26 {
                        return Err(ImgError::malformed(
                            "APNG fcTL chunk must be 26 bytes",
                            Some(hdr.offset),
                        ));
                    }
                    let mut buf = [0u8; 26];
                    self.io.read_chunk_exact(hdr, &mut buf)?;
                    let (seq, fc) =
                        parse_fctl_payload(&buf, self.info.width, self.info.height, hdr.offset)?;
                    check_apng_seq(seq, &mut self.next_seq, hdr.offset)?;
                    self.fctl_count = self.fctl_count.saturating_add(1);
                    self.io.budget.check_frames(self.fctl_count)?;
                    pending_fctl = Some(fc);
                }
                b"fdAT" => {
                    let Some(fc) = pending_fctl else {
                        return Err(ImgError::malformed(
                            "APNG fdAT chunk without preceding fcTL",
                            Some(hdr.offset),
                        ));
                    };
                    let (rem, crc) = open_fdat_chunk(&mut self.io, hdr, &mut self.next_seq)?;
                    let expected_raw = self.info.frame_raw_bytes(fc.width, fc.height)?;
                    self.frame_width = fc.width;
                    self.frame_height = fc.height;
                    self.frame_row = 0;
                    self.stream
                        .begin_frame(DataKind::Fdat, hdr, rem, crc, expected_raw);
                    return Ok(());
                }
                b"IDAT" => {
                    return Err(ImgError::malformed(
                        "non-consecutive PNG IDAT chunk",
                        Some(hdr.offset),
                    ));
                }
                b"IHDR" | b"PLTE" | b"tRNS" | b"acTL" => {
                    return Err(ImgError::malformed(
                        format!("unexpected PNG {} chunk after IDAT", hdr.name()),
                        Some(hdr.offset),
                    ));
                }
                b"IEND" => {
                    return Err(ImgError::malformed(
                        "APNG stream ended before expected frame",
                        Some(hdr.offset),
                    ));
                }
                _ => {
                    if hdr.is_critical() {
                        return Err(ImgError::malformed(
                            format!("unknown critical PNG chunk {}", hdr.name()),
                            Some(hdr.offset),
                        ));
                    }
                    self.io.charge_metadata(hdr.len)?;
                    self.io.skip_chunk(hdr)?;
                }
            }
        }
    }

    /// Finish verifying the current frame's zlib stream and walk/CRC-verify all remaining chunks
    /// through `IEND`, stopping immediately after `IEND`.
    ///
    /// When `reject_trailing_apng` is `true`, any remaining `fcTL`/`fdAT` chunks are rejected.
    pub(crate) fn finish(&mut self, reject_trailing_apng: bool) -> ImgResult<()> {
        if !self.stream.frame_done {
            self.stream.finish_frame(&mut self.io, &mut self.next_seq)?;
        }
        while !self.saw_iend {
            let hdr = self.io.next_chunk_header()?;
            match &hdr.ctype {
                b"IEND" => {
                    if hdr.len != 0 {
                        return Err(ImgError::malformed(
                            "PNG IEND chunk must be empty",
                            Some(hdr.offset),
                        ));
                    }
                    let mut crc = Crc32::new();
                    crc.update(&hdr.ctype);
                    self.io.verify_crc(&crc, hdr)?;
                    self.saw_iend = true;
                }
                b"IDAT" => {
                    return Err(ImgError::malformed(
                        "non-consecutive PNG IDAT chunk",
                        Some(hdr.offset),
                    ));
                }
                b"IHDR" | b"PLTE" | b"tRNS" | b"acTL" => {
                    return Err(ImgError::malformed(
                        format!("unexpected PNG {} chunk after IDAT", hdr.name()),
                        Some(hdr.offset),
                    ));
                }
                b"fcTL" | b"fdAT" => {
                    if reject_trailing_apng || self.info.animation.is_none() {
                        return Err(ImgError::malformed(
                            format!("unexpected APNG {} chunk", hdr.name()),
                            Some(hdr.offset),
                        ));
                    }
                    self.io.skip_chunk(hdr)?;
                }
                _ => {
                    if hdr.is_critical() {
                        return Err(ImgError::malformed(
                            format!("unknown critical PNG chunk {}", hdr.name()),
                            Some(hdr.offset),
                        ));
                    }
                    self.io.charge_metadata(hdr.len)?;
                    self.io.skip_chunk(hdr)?;
                }
            }
        }
        Ok(())
    }
}
