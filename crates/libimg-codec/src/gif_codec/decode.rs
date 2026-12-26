//! Clean-room GIF87a / GIF89a container parser and LSB-first variable-width LZW decoder.
//!
//! Implemented strictly from the GIF87a and GIF89a specifications (including Appendix E
//! 4-pass interlacing, Appendix F variable-length-code LZW with deferred clear codes, and
//! the Netscape 2.0 / ANIMEXTS 1.0 looping application extension).

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::GifDisposal;

const BLOCK_EXTENSION: u8 = 0x21;
const BLOCK_IMAGE: u8 = 0x2C;
const BLOCK_TRAILER: u8 = 0x3B;

const EXT_PLAIN_TEXT: u8 = 0x01;
const EXT_GRAPHIC_CONTROL: u8 = 0xF9;
const EXT_APPLICATION: u8 = 0xFF;

const LZW_MAX_BITS: u32 = 12;
const LZW_TABLE_SIZE: usize = 1 << LZW_MAX_BITS;

/// GIF89a Appendix E 4-pass interlace schedule as `(start_row, row_step)`.
pub(super) const INTERLACE_PASSES: [(usize, usize); 4] = [(0, 8), (4, 8), (2, 4), (1, 2)];

/// Repeat count parsed from a `NETSCAPE2.0` or `ANIMEXTS1.0` application extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GifRepeat {
    /// Loop forever (wire value `0`).
    Infinite,
    /// Number of *additional* repetitions after the initial play (`0` = play once).
    Finite(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraphicControl {
    disposal: GifDisposal,
    delay_cs: u16,
    transparent: Option<u8>,
}

impl Default for GraphicControl {
    fn default() -> Self {
        Self {
            // Frames without a preceding GCE leave the rendered pixels in place (matching
            // `gif` 0.14's default `DisposalMethod::Keep` and prior `libimg` behavior).
            disposal: GifDisposal::Keep,
            delay_cs: 0,
            transparent: None,
        }
    }
}

/// Parsed metadata for a single GIF image descriptor, positioned right before its LZW payload.
#[derive(Debug, Clone, Copy)]
pub(super) struct GifFrameHeader<'a> {
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub interlaced: bool,
    pub delay_cs: u16,
    pub disposal: GifDisposal,
    pub transparent: Option<u8>,
    pub local_palette: Option<&'a [u8]>,
}

/// Zero-copy sequential GIF87a/89a reader over a validated byte slice.
pub(super) struct GifReader<'a> {
    src: &'a [u8],
    pos: usize,
    width: u16,
    height: u16,
    global_palette: Option<&'a [u8]>,
    repeat: GifRepeat,
    pending_gce: GraphicControl,
    blocks_seen: u32,
    max_blocks: u32,
    done: bool,
}

impl<'a> GifReader<'a> {
    /// Parse the 6-byte GIF signature, 7-byte Logical Screen Descriptor, and optional GCT.
    pub(super) fn new(src: &'a [u8], budget: &ResourceBudget) -> ImgResult<Self> {
        let header = src.get(..13).ok_or_else(|| {
            ImgError::malformed_bounds("truncated GIF header", Some(0), 13, src.len() as u64)
        })?;
        let sig = &header[..6];
        if sig != b"GIF87a" && sig != b"GIF89a" {
            return Err(ImgError::malformed("invalid GIF signature", Some(0)));
        }
        let width = u16::from_le_bytes([header[6], header[7]]);
        let height = u16::from_le_bytes([header[8], header[9]]);
        let packed = header[10];
        let mut pos = 13usize;

        let global_palette = if (packed & 0x80) != 0 {
            let entries = 1usize << ((packed & 0x07) + 1);
            let len = entries * 3;
            let end = pos + len;
            let pal = src.get(pos..end).ok_or_else(|| {
                ImgError::malformed_bounds(
                    "truncated GIF global color table",
                    Some(pos as u64),
                    end as u64,
                    src.len() as u64,
                )
            })?;
            pos = end;
            Some(pal)
        } else {
            None
        };

        let max_blocks = budget
            .max_ifd_entries
            .max(budget.max_frames.saturating_mul(2));

        Ok(Self {
            src,
            pos,
            width,
            height,
            global_palette,
            repeat: GifRepeat::Finite(0),
            pending_gce: GraphicControl::default(),
            blocks_seen: 0,
            max_blocks,
            done: false,
        })
    }

    #[inline]
    pub(super) fn width(&self) -> u16 {
        self.width
    }

    #[inline]
    pub(super) fn height(&self) -> u16 {
        self.height
    }

    #[inline]
    pub(super) fn global_palette(&self) -> Option<&'a [u8]> {
        self.global_palette
    }

    #[inline]
    pub(super) fn repeat(&self) -> GifRepeat {
        self.repeat
    }

    /// Advance through extension blocks to the next image descriptor, or return `Ok(None)`
    /// upon reaching the `0x3B` trailer.
    ///
    /// Callers must call [`Self::read_frame_indices`] after every `Ok(Some(header))` before
    /// calling `next_frame_header` again.
    pub(super) fn next_frame_header(&mut self) -> ImgResult<Option<GifFrameHeader<'a>>> {
        if self.done {
            return Ok(None);
        }
        loop {
            let off = self.pos as u64;
            let Some(&intro) = self.src.get(self.pos) else {
                return Err(ImgError::malformed(
                    "truncated GIF missing trailer",
                    Some(off),
                ));
            };
            self.blocks_seen = self.blocks_seen.saturating_add(1);
            if self.blocks_seen > self.max_blocks {
                return Err(ImgError::budget_exceeded_at(
                    BudgetKind::IfdEntries,
                    u64::from(self.max_blocks),
                    u64::from(self.blocks_seen),
                    off,
                    "GIF block count exceeds budget",
                ));
            }
            self.pos += 1;

            match intro {
                BLOCK_TRAILER => {
                    self.done = true;
                    return Ok(None);
                }
                BLOCK_EXTENSION => self.parse_extension()?,
                BLOCK_IMAGE => return self.parse_image_descriptor(off).map(Some),
                other => {
                    return Err(ImgError::malformed(
                        format!("unexpected GIF block introducer 0x{other:02X}"),
                        Some(off),
                    ));
                }
            }
        }
    }

    /// Decode the current frame's LZW-compressed index stream into `out` (in stored scanline
    /// order; interlaced frames remain in 4-pass order for direct de-interlacing during
    /// compositing) and advance past the trailing `0x00` sub-block terminator.
    pub(super) fn read_frame_indices(&mut self, out: &mut [u8]) -> ImgResult<()> {
        let off = self.pos as u64;
        let &min_code_size = self.src.get(self.pos).ok_or_else(|| {
            ImgError::malformed("truncated GIF missing LZW minimum code size", Some(off))
        })?;
        self.pos += 1;
        self.pos = decode_lzw_subblocks(self.src, self.pos, min_code_size, out)?;
        Ok(())
    }

    fn parse_extension(&mut self) -> ImgResult<()> {
        let label_off = self.pos as u64;
        let &label = self
            .src
            .get(self.pos)
            .ok_or_else(|| ImgError::malformed("truncated GIF extension label", Some(label_off)))?;
        self.pos += 1;

        match label {
            EXT_GRAPHIC_CONTROL => self.parse_gce(),
            EXT_APPLICATION => self.parse_application_extension(),
            EXT_PLAIN_TEXT => {
                // GIF89a §23/§25: a Plain Text Extension is a graphic-rendering block and
                // consumes any preceding Graphic Control Extension.
                self.pending_gce = GraphicControl::default();
                self.pos = skip_subblocks(self.src, self.pos)?;
                Ok(())
            }
            _ => {
                self.pos = skip_subblocks(self.src, self.pos)?;
                Ok(())
            }
        }
    }

    fn parse_gce(&mut self) -> ImgResult<()> {
        let off = self.pos as u64;
        let &block_size = self
            .src
            .get(self.pos)
            .ok_or_else(|| ImgError::malformed("truncated GIF GCE block size", Some(off)))?;
        if block_size != 4 {
            return Err(ImgError::malformed_bounds(
                "invalid GIF graphic control extension block size",
                Some(off),
                4,
                u64::from(block_size),
            ));
        }
        let body = self.src.get(self.pos + 1..self.pos + 6).ok_or_else(|| {
            ImgError::malformed("truncated GIF graphic control extension", Some(off))
        })?;
        if body[4] != 0 {
            return Err(ImgError::malformed(
                "missing GIF graphic control extension block terminator",
                Some((self.pos + 5) as u64),
            ));
        }
        self.pos += 6;

        let packed = body[0];
        let disposal = match (packed >> 2) & 0x07 {
            1 => GifDisposal::Keep,
            2 => GifDisposal::Background,
            3 => GifDisposal::Previous,
            // 0 = unspecified; 4..=7 are reserved in GIF89a §23 and treated as unspecified.
            _ => GifDisposal::Any,
        };
        let delay_cs = u16::from_le_bytes([body[1], body[2]]);
        let transparent = ((packed & 0x01) != 0).then_some(body[3]);
        self.pending_gce = GraphicControl {
            disposal,
            delay_cs,
            transparent,
        };
        Ok(())
    }

    fn parse_application_extension(&mut self) -> ImgResult<()> {
        let off = self.pos as u64;
        let &block_size = self
            .src
            .get(self.pos)
            .ok_or_else(|| ImgError::malformed("truncated GIF application extension", Some(off)))?;
        self.pos += 1;
        if block_size == 0 {
            return Ok(());
        }
        let end = self.pos + usize::from(block_size);
        let ident = self.src.get(self.pos..end).ok_or_else(|| {
            ImgError::malformed("truncated GIF application extension header", Some(off))
        })?;
        self.pos = end;

        if block_size == 11 && (ident == b"NETSCAPE2.0" || ident == b"ANIMEXTS1.0") {
            let mut saw_loop = false;
            loop {
                let sb_off = self.pos as u64;
                let &len = self.src.get(self.pos).ok_or_else(|| {
                    ImgError::malformed("truncated GIF application sub-block", Some(sb_off))
                })?;
                self.pos += 1;
                if len == 0 {
                    break;
                }
                let sb_end = self.pos + usize::from(len);
                let data = self.src.get(self.pos..sb_end).ok_or_else(|| {
                    ImgError::malformed("truncated GIF application sub-block data", Some(sb_off))
                })?;
                if !saw_loop && len == 3 && data[0] == 0x01 {
                    let count = u16::from_le_bytes([data[1], data[2]]);
                    self.repeat = if count == 0 {
                        GifRepeat::Infinite
                    } else {
                        GifRepeat::Finite(count)
                    };
                    saw_loop = true;
                }
                self.pos = sb_end;
            }
            return Ok(());
        }

        self.pos = skip_subblocks(self.src, self.pos)?;
        Ok(())
    }

    fn parse_image_descriptor(&mut self, off: u64) -> ImgResult<GifFrameHeader<'a>> {
        let desc = self
            .src
            .get(self.pos..self.pos + 9)
            .ok_or_else(|| ImgError::malformed("truncated GIF image descriptor", Some(off)))?;
        self.pos += 9;

        let left = u16::from_le_bytes([desc[0], desc[1]]);
        let top = u16::from_le_bytes([desc[2], desc[3]]);
        let width = u16::from_le_bytes([desc[4], desc[5]]);
        let height = u16::from_le_bytes([desc[6], desc[7]]);
        let packed = desc[8];

        if width == 0
            || height == 0
            || u32::from(left) + u32::from(width) > u32::from(self.width)
            || u32::from(top) + u32::from(height) > u32::from(self.height)
        {
            return Err(ImgError::malformed(
                "GIF frame rectangle out of logical screen bounds",
                Some(off),
            ));
        }

        let interlaced = (packed & 0x40) != 0;
        let local_palette = if (packed & 0x80) != 0 {
            let entries = 1usize << ((packed & 0x07) + 1);
            let len = entries * 3;
            let end = self.pos + len;
            let pal = self.src.get(self.pos..end).ok_or_else(|| {
                ImgError::malformed_bounds(
                    "truncated GIF local color table",
                    Some(self.pos as u64),
                    end as u64,
                    self.src.len() as u64,
                )
            })?;
            self.pos = end;
            Some(pal)
        } else {
            None
        };

        let gce = std::mem::take(&mut self.pending_gce);
        Ok(GifFrameHeader {
            left,
            top,
            width,
            height,
            interlaced,
            delay_cs: gce.delay_cs,
            disposal: gce.disposal,
            transparent: gce.transparent,
            local_palette,
        })
    }
}

fn skip_subblocks(src: &[u8], mut pos: usize) -> ImgResult<usize> {
    loop {
        let &len = src.get(pos).ok_or_else(|| {
            ImgError::malformed("truncated GIF sub-block length", Some(pos as u64))
        })?;
        pos += 1;
        if len == 0 {
            return Ok(pos);
        }
        let end = pos + usize::from(len);
        if end > src.len() {
            return Err(ImgError::malformed_bounds(
                "truncated GIF sub-block payload",
                Some((pos - 1) as u64),
                end as u64,
                src.len() as u64,
            ));
        }
        pos = end;
    }
}

/// LSB-first bit reader streaming directly across GIF data sub-blocks (1..=255 bytes each).
struct SubBlockBits<'a> {
    src: &'a [u8],
    pos: usize,
    sb_end: usize,
    eof: bool,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> SubBlockBits<'a> {
    #[inline]
    fn new(src: &'a [u8], pos: usize) -> Self {
        Self {
            src,
            pos,
            sb_end: pos,
            eof: false,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn refill(&mut self, need: u32) -> ImgResult<bool> {
        while self.bit_count < need {
            if self.pos == self.sb_end {
                if self.eof {
                    return Ok(false);
                }
                let &len = self.src.get(self.pos).ok_or_else(|| {
                    ImgError::malformed("truncated GIF LZW sub-block", Some(self.pos as u64))
                })?;
                self.pos += 1;
                if len == 0 {
                    self.sb_end = self.pos;
                    self.eof = true;
                    return Ok(false);
                }
                let end = self.pos + usize::from(len);
                if end > self.src.len() {
                    return Err(ImgError::malformed_bounds(
                        "truncated GIF LZW sub-block payload",
                        Some((self.pos - 1) as u64),
                        end as u64,
                        self.src.len() as u64,
                    ));
                }
                self.sb_end = end;
            }
            if self.bit_count <= 32 && self.sb_end - self.pos >= 4 {
                let b = &self.src[self.pos..self.pos + 4];
                let word = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                self.bit_buf |= u64::from(word) << self.bit_count;
                self.bit_count += 32;
                self.pos += 4;
            }
            while self.bit_count <= 56 && self.pos < self.sb_end {
                self.bit_buf |= u64::from(self.src[self.pos]) << self.bit_count;
                self.bit_count += 8;
                self.pos += 1;
            }
        }
        Ok(true)
    }

    #[inline]
    fn next_code(&mut self, code_size: u32, code_mask: u64) -> ImgResult<Option<u16>> {
        if self.bit_count < code_size && !self.refill(code_size)? {
            return Ok(None);
        }
        let code = (self.bit_buf & code_mask) as u16;
        self.bit_buf >>= code_size;
        self.bit_count -= code_size;
        Ok(Some(code))
    }

    fn drain_remaining(self) -> ImgResult<usize> {
        if self.eof {
            Ok(self.pos)
        } else {
            skip_subblocks(self.src, self.sb_end)
        }
    }
}

/// Decode a GIF89a Appendix F LSB-first LZW stream framed in data sub-blocks into `out`.
///
/// Uses an offset/length dictionary referencing already-emitted bytes in `out`: whenever
/// `prev` occupies `out[prev_pos..prev_pos + prev_len]` and the next code's first byte is
/// emitted at `out[prev_pos + prev_len]`, the new entry `prev + first` is already stored
/// contiguously at `out[prev_pos..prev_pos + prev_len + 1]`. Because `out` is append-only,
/// clear codes only reset `next_code`, `code_size`, and `prev_len` without clearing tables.
fn decode_lzw_subblocks(
    src: &[u8],
    start_pos: usize,
    min_code_size: u8,
    out: &mut [u8],
) -> ImgResult<usize> {
    if !(2..=8).contains(&min_code_size) {
        return Err(ImgError::malformed(
            format!("invalid GIF LZW minimum code size {min_code_size} (expected 2..=8)"),
            Some(start_pos.saturating_sub(1) as u64),
        ));
    }
    let out_len = out.len();
    if u32::try_from(out_len).is_err() {
        return Err(ImgError::overflow(
            "gif_lzw_output_len",
            Some(out_len as u64),
            None,
        ));
    }

    let clear_code: u16 = 1u16 << min_code_size;
    let eoi_code: u16 = clear_code + 1;
    let first_code: u16 = clear_code + 2;
    let init_code_size = u32::from(min_code_size) + 1;

    let mut entry_off = [0u32; LZW_TABLE_SIZE];
    let mut entry_len = [0u16; LZW_TABLE_SIZE];

    let mut code_size = init_code_size;
    let mut code_mask = (1u64 << code_size) - 1;
    let mut next_code = first_code;
    let mut prev_pos = 0u32;
    let mut prev_len = 0u16;
    let mut out_pos = 0usize;

    let mut bits = SubBlockBits::new(src, start_pos);

    while let Some(code) = bits.next_code(code_size, code_mask)? {
        if code == clear_code {
            code_size = init_code_size;
            code_mask = (1u64 << code_size) - 1;
            next_code = first_code;
            prev_len = 0;
            continue;
        }
        if code == eoi_code {
            break;
        }
        if out_pos == out_len {
            // Stop emitting once the frame rectangle is full; drain remaining sub-blocks below.
            break;
        }

        let cur_pos = out_pos as u32;
        let emitted_len: u16 = if code < clear_code {
            out[out_pos] = code as u8;
            out_pos += 1;
            1
        } else if code < next_code {
            let idx = usize::from(code);
            let off = entry_off[idx] as usize;
            let len = usize::from(entry_len[idx]);
            let rem = out_len - out_pos;
            if len > rem {
                out.copy_within(off..off + rem, out_pos);
                out_pos = out_len;
                break;
            }
            if len <= 8 && rem >= 8 && off + 8 <= out_pos {
                let (head, tail) = out.split_at_mut(out_pos);
                tail[..8].copy_from_slice(&head[off..off + 8]);
            } else {
                out.copy_within(off..off + len, out_pos);
            }
            out_pos += len;
            entry_len[idx]
        } else if code == next_code && prev_len > 0 {
            // KwKwK: string(prev) followed by its own first byte.
            let off = prev_pos as usize;
            let plen = usize::from(prev_len);
            let rem = out_len - out_pos;
            if plen >= rem {
                out.copy_within(off..off + rem, out_pos);
                out_pos = out_len;
                break;
            }
            let first = out[off];
            out.copy_within(off..off + plen, out_pos);
            out[out_pos + plen] = first;
            out_pos += plen + 1;
            prev_len + 1
        } else {
            return Err(ImgError::malformed(
                format!("invalid GIF LZW code {code} (table size {next_code})"),
                Some(bits.pos as u64),
            ));
        };

        // Deferred clear codes (GIF89a Appendix F): once the 4096-entry table is full,
        // stop adding entries and continue decoding at 12 bits until a clear code or EOI.
        if prev_len > 0 && usize::from(next_code) < LZW_TABLE_SIZE {
            let slot = usize::from(next_code);
            entry_off[slot] = prev_pos;
            entry_len[slot] = prev_len + 1;
            next_code += 1;
            if u32::from(next_code) == (1u32 << code_size) && code_size < LZW_MAX_BITS {
                code_size += 1;
                code_mask = (1u64 << code_size) - 1;
            }
        }

        prev_pos = cur_pos;
        prev_len = emitted_len;
    }

    if out_pos < out_len {
        return Err(ImgError::malformed_bounds(
            "GIF decoded frame shorter than frame bounds",
            Some(bits.pos as u64),
            out_len as u64,
            out_pos as u64,
        ));
    }

    bits.drain_remaining()
}
