//! Clean-room GIF89a encoder with exact-palette fast path, deterministic 5-bit median-cut
//! color quantization, and LSB-first variable-width LZW compression.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use super::GifDisposal;
use super::decode::GifRepeat;

const ALPHA_OPAQUE_THRESHOLD: u8 = 0x80;
const EXACT_HASH_SLOTS: usize = 512;
const EXACT_HASH_MASK: usize = EXACT_HASH_SLOTS - 1;
const HIST_BINS: usize = 32 * 32 * 32;

const LZW_MAX_BITS: u32 = 12;
const LZW_TABLE_SIZE: u16 = 1 << LZW_MAX_BITS;
const LZW_HASH_SLOTS: usize = 8192;
const LZW_HASH_MASK: usize = LZW_HASH_SLOTS - 1;
const MAX_SUBBLOCK_LEN: usize = 255;

/// Per-frame parameters for [`GifWriter::write_frame`].
pub(super) struct EncodedGifFrame<'a> {
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub delay_cs: u16,
    pub disposal: GifDisposal,
    pub rgba8: &'a [u8],
}

/// Output byte buffer optionally bounded by `ResourceBudget::max_live_bytes`.
struct BoundedOut {
    buf: Vec<u8>,
    limit: Option<u64>,
}

impl BoundedOut {
    fn new(limit: Option<u64>) -> Self {
        Self {
            buf: Vec::new(),
            limit,
        }
    }

    fn reserve_for(&mut self, add: usize) -> ImgResult<()> {
        let needed = (self.buf.len() as u64)
            .checked_add(add as u64)
            .ok_or_else(|| ImgError::overflow("gif_encode_output_len", None, None))?;
        if let Some(limit) = self.limit
            && needed > limit
        {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                limit,
                needed,
            ));
        }
        let needed_usize = usize::try_from(needed)
            .map_err(|_| ImgError::overflow("gif_encode_output_len", Some(needed), None))?;
        if needed_usize > self.buf.capacity() {
            let cap_limit = self
                .limit
                .and_then(|l| usize::try_from(l).ok())
                .unwrap_or(usize::MAX);
            let target = self
                .buf
                .capacity()
                .saturating_mul(2)
                .max(needed_usize)
                .min(cap_limit);
            if self.buf.try_reserve_exact(target - self.buf.len()).is_err() {
                let lim = self.limit.unwrap_or(needed);
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    lim,
                    needed,
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn push(&mut self, b: u8) -> ImgResult<()> {
        self.reserve_for(1)?;
        self.buf.push(b);
        Ok(())
    }

    #[inline]
    fn extend(&mut self, bytes: &[u8]) -> ImgResult<()> {
        self.reserve_for(bytes.len())?;
        self.buf.extend_from_slice(bytes);
        Ok(())
    }
}

/// Streaming GIF89a writer emitting per-frame local color tables (no global color table).
pub(super) struct GifWriter {
    out: BoundedOut,
    lzw_hash: Vec<u32>,
}

impl GifWriter {
    pub(super) fn new(
        width: u16,
        height: u16,
        repeat: Option<GifRepeat>,
        budget: Option<&ResourceBudget>,
    ) -> ImgResult<Self> {
        let mut out = BoundedOut::new(budget.map(|b| b.max_live_bytes));
        let mut header = [0u8; 13];
        header[..6].copy_from_slice(b"GIF89a");
        header[6..8].copy_from_slice(&width.to_le_bytes());
        header[8..10].copy_from_slice(&height.to_le_bytes());
        // No global color table, background index 0, aspect ratio 0.
        out.extend(&header)?;

        if let Some(rep) = repeat
            && rep != GifRepeat::Finite(0)
        {
            let count: u16 = match rep {
                GifRepeat::Infinite => 0,
                GifRepeat::Finite(n) => n,
            };
            let [lo, hi] = count.to_le_bytes();
            let mut ext = [0u8; 19];
            ext[..3].copy_from_slice(&[0x21, 0xFF, 0x0B]);
            ext[3..14].copy_from_slice(b"NETSCAPE2.0");
            ext[14..19].copy_from_slice(&[0x03, 0x01, lo, hi, 0x00]);
            out.extend(&ext)?;
        }

        let mut lzw_hash = Vec::new();
        if lzw_hash.try_reserve_exact(LZW_HASH_SLOTS).is_err() {
            return Err(ImgError::overflow(
                "gif_lzw_hash_alloc",
                Some((LZW_HASH_SLOTS * 4) as u64),
                None,
            ));
        }
        lzw_hash.resize(LZW_HASH_SLOTS, 0);

        Ok(Self { out, lzw_hash })
    }

    pub(super) fn write_frame(&mut self, frame: &EncodedGifFrame<'_>) -> ImgResult<()> {
        let quantized = quantize_rgba8(frame.rgba8, self.out.limit)?;

        if frame.delay_cs != 0
            || quantized.transparent.is_some()
            || frame.disposal != GifDisposal::Keep
        {
            let disp_bits: u8 = match frame.disposal {
                GifDisposal::Any => 0,
                GifDisposal::Keep => 1,
                GifDisposal::Background => 2,
                GifDisposal::Previous => 3,
            };
            let trans_flag = u8::from(quantized.transparent.is_some());
            let packed = (disp_bits << 2) | trans_flag;
            let [d_lo, d_hi] = frame.delay_cs.to_le_bytes();
            let trans_idx = quantized.transparent.unwrap_or(0);
            self.out
                .extend(&[0x21, 0xF9, 0x04, packed, d_lo, d_hi, trans_idx, 0x00])?;
        }

        let color_count = quantized.palette.len().max(2);
        let lct_entries = color_count.next_power_of_two().clamp(2, 256);
        let lct_bits = lct_entries.trailing_zeros() as u8; // 1..=8
        let lpacked = 0x80 | (lct_bits - 1);

        let mut desc = [0u8; 10];
        desc[0] = 0x2C;
        desc[1..3].copy_from_slice(&frame.left.to_le_bytes());
        desc[3..5].copy_from_slice(&frame.top.to_le_bytes());
        desc[5..7].copy_from_slice(&frame.width.to_le_bytes());
        desc[7..9].copy_from_slice(&frame.height.to_le_bytes());
        desc[9] = lpacked;
        self.out.extend(&desc)?;

        let mut pal_bytes = [0u8; 256 * 3];
        for (i, rgb) in quantized.palette.iter().enumerate() {
            pal_bytes[i * 3..i * 3 + 3].copy_from_slice(rgb);
        }
        self.out.extend(&pal_bytes[..lct_entries * 3])?;

        let min_code_size = lct_bits.max(2);
        self.out.push(min_code_size)?;
        encode_lzw_subblocks(
            &quantized.indices,
            min_code_size,
            &mut self.lzw_hash,
            &mut self.out,
        )?;
        Ok(())
    }

    pub(super) fn finish(mut self) -> ImgResult<Vec<u8>> {
        self.out.push(0x3B)?;
        Ok(self.out.buf)
    }
}

struct QuantizedFrame {
    palette: Vec<[u8; 3]>,
    transparent: Option<u8>,
    indices: Vec<u8>,
}

fn alloc_vec_u8(len: usize, limit: Option<u64>) -> ImgResult<Vec<u8>> {
    let mut v = Vec::new();
    if v.try_reserve_exact(len).is_err() {
        let lim = limit.unwrap_or(len as u64);
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            lim,
            len as u64,
        ));
    }
    Ok(v)
}

#[inline]
fn hash_rgb24(rgb: u32) -> usize {
    (rgb.wrapping_mul(0x9E37_79B1) >> 23) as usize & EXACT_HASH_MASK
}

/// Map RGBA8 pixels to a `<= 256`-entry palette and index buffer.
///
/// Pixels with `alpha < 128` are mapped to a single transparent palette index. When the
/// distinct opaque RGB count fits in `256` (or `255` with transparency), the exact palette
/// is emitted losslessly; otherwise a deterministic 5-bit-per-channel median-cut quantizer
/// produces the palette.
fn quantize_rgba8(rgba: &[u8], limit: Option<u64>) -> ImgResult<QuantizedFrame> {
    let pixels = rgba.as_chunks::<4>().0;
    if let Some(exact) = try_exact_palette(pixels, limit)? {
        return Ok(exact);
    }
    median_cut_palette(pixels, limit)
}

fn try_exact_palette(pixels: &[[u8; 4]], limit: Option<u64>) -> ImgResult<Option<QuantizedFrame>> {
    let mut keys = [u32::MAX; EXACT_HASH_SLOTS];
    let mut vals = [0u8; EXACT_HASH_SLOTS];
    let mut palette = [[0u8; 3]; 256];
    let mut opaque_count = 0usize;
    let mut has_transparent = false;

    for &[r, g, b, a] in pixels {
        if a < ALPHA_OPAQUE_THRESHOLD {
            has_transparent = true;
            if opaque_count == 256 {
                return Ok(None);
            }
            continue;
        }
        let rgb = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        let mut slot = hash_rgb24(rgb);
        loop {
            let k = keys[slot];
            if k == rgb {
                break;
            }
            if k == u32::MAX {
                let max_opaque = if has_transparent { 255 } else { 256 };
                if opaque_count >= max_opaque {
                    return Ok(None);
                }
                keys[slot] = rgb;
                vals[slot] = opaque_count as u8;
                palette[opaque_count] = [r, g, b];
                opaque_count += 1;
                break;
            }
            slot = (slot + 1) & EXACT_HASH_MASK;
        }
    }

    let transparent = if has_transparent {
        let idx = opaque_count as u8;
        palette[opaque_count] = [0, 0, 0];
        Some(idx)
    } else {
        None
    };
    let total_colors = opaque_count + usize::from(has_transparent);
    let trans_idx = transparent.unwrap_or(0);

    let mut indices = alloc_vec_u8(pixels.len(), limit)?;
    for &[r, g, b, a] in pixels {
        if a < ALPHA_OPAQUE_THRESHOLD {
            indices.push(trans_idx);
            continue;
        }
        let rgb = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        let mut slot = hash_rgb24(rgb);
        while keys[slot] != rgb {
            slot = (slot + 1) & EXACT_HASH_MASK;
        }
        indices.push(vals[slot]);
    }

    Ok(Some(QuantizedFrame {
        palette: palette[..total_colors].to_vec(),
        transparent,
        indices,
    }))
}

#[derive(Clone, Copy)]
struct ColorBin {
    rgb: [u8; 3],
    key: u16,
    count: u32,
}

#[derive(Clone, Copy)]
struct ColorBox {
    start: usize,
    end: usize,
    total: u64,
    score: u64,
    axis: u8,
}

#[inline]
fn rgb_to_key15(r: u8, g: u8, b: u8) -> usize {
    ((usize::from(r) >> 3) << 10) | ((usize::from(g) >> 3) << 5) | (usize::from(b) >> 3)
}

#[inline]
fn expand5(v: u8) -> u8 {
    (v << 3) | (v >> 2)
}

fn compute_box(bins: &[ColorBin], start: usize, end: usize) -> ColorBox {
    let mut lo = [255u8; 3];
    let mut hi = [0u8; 3];
    let mut total = 0u64;
    for bin in &bins[start..end] {
        for c in 0..3 {
            lo[c] = lo[c].min(bin.rgb[c]);
            hi[c] = hi[c].max(bin.rgb[c]);
        }
        total += u64::from(bin.count);
    }
    let dr = hi[0].saturating_sub(lo[0]);
    let dg = hi[1].saturating_sub(lo[1]);
    let db = hi[2].saturating_sub(lo[2]);
    let (axis, max_range) = if dr >= dg && dr >= db {
        (0u8, dr)
    } else if dg >= db {
        (1u8, dg)
    } else {
        (2u8, db)
    };
    let score = if end - start < 2 || max_range == 0 {
        0
    } else {
        total.saturating_mul(u64::from(max_range))
    };
    ColorBox {
        start,
        end,
        total,
        score,
        axis,
    }
}

fn median_cut_palette(pixels: &[[u8; 4]], limit: Option<u64>) -> ImgResult<QuantizedFrame> {
    let mut hist = vec![0u32; HIST_BINS];
    let mut has_transparent = false;
    for &[r, g, b, a] in pixels {
        if a < ALPHA_OPAQUE_THRESHOLD {
            has_transparent = true;
        } else {
            let slot = &mut hist[rgb_to_key15(r, g, b)];
            *slot = slot.saturating_add(1);
        }
    }

    let max_opaque = if has_transparent { 255usize } else { 256usize };
    let mut bins = Vec::new();
    for (key, &count) in hist.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let r5 = ((key >> 10) & 0x1F) as u8;
        let g5 = ((key >> 5) & 0x1F) as u8;
        let b5 = (key & 0x1F) as u8;
        bins.push(ColorBin {
            rgb: [expand5(r5), expand5(g5), expand5(b5)],
            key: key as u16,
            count,
        });
    }
    drop(hist);

    let mut boxes = Vec::with_capacity(max_opaque);
    if !bins.is_empty() {
        boxes.push(compute_box(&bins, 0, bins.len()));
    }

    while boxes.len() < max_opaque {
        let mut best_idx = 0usize;
        let mut best_score = 0u64;
        for (i, bx) in boxes.iter().enumerate() {
            if bx.score > best_score {
                best_score = bx.score;
                best_idx = i;
            }
        }
        if best_score == 0 {
            break;
        }
        let bx = boxes[best_idx];
        let axis = usize::from(bx.axis);
        libimg_core::sort_unstable_compact_by(&mut bins[bx.start..bx.end], |a, b| {
            (a.rgb[axis], a.key).cmp(&(b.rgb[axis], b.key))
        });
        let half = bx.total / 2;
        let mut acc = 0u64;
        let mut mid = bx.start + 1;
        for (i, bin) in bins[bx.start..bx.end - 1].iter().enumerate() {
            acc += u64::from(bin.count);
            mid = bx.start + i + 1;
            if acc >= half {
                break;
            }
        }
        boxes[best_idx] = compute_box(&bins, bx.start, mid);
        boxes.push(compute_box(&bins, mid, bx.end));
    }

    let mut palette = Vec::with_capacity(boxes.len() + usize::from(has_transparent));
    for bx in &boxes {
        let mut sum = [0u64; 3];
        for bin in &bins[bx.start..bx.end] {
            let w = u64::from(bin.count);
            sum[0] += u64::from(bin.rgb[0]) * w;
            sum[1] += u64::from(bin.rgb[1]) * w;
            sum[2] += u64::from(bin.rgb[2]) * w;
        }
        let denom = bx.total.max(1);
        let half = denom / 2;
        palette.push([
            ((sum[0] + half) / denom) as u8,
            ((sum[1] + half) / denom) as u8,
            ((sum[2] + half) / denom) as u8,
        ]);
    }

    let mut lut = vec![0u8; HIST_BINS];
    for bin in &bins {
        let br = i32::from(bin.rgb[0]);
        let bg = i32::from(bin.rgb[1]);
        let bb = i32::from(bin.rgb[2]);
        let mut best_idx = 0u8;
        let mut best_dist = i32::MAX;
        for (i, &[pr, pg, pb]) in palette.iter().enumerate() {
            let dr = br - i32::from(pr);
            let dg = bg - i32::from(pg);
            let db = bb - i32::from(pb);
            let dist = dr * dr + dg * dg + db * db;
            if dist < best_dist {
                best_dist = dist;
                best_idx = i as u8;
                if dist == 0 {
                    break;
                }
            }
        }
        lut[usize::from(bin.key)] = best_idx;
    }

    let transparent = if has_transparent {
        let idx = palette.len() as u8;
        palette.push([0, 0, 0]);
        Some(idx)
    } else {
        None
    };
    let trans_idx = transparent.unwrap_or(0);

    let mut indices = alloc_vec_u8(pixels.len(), limit)?;
    for &[r, g, b, a] in pixels {
        if a < ALPHA_OPAQUE_THRESHOLD {
            indices.push(trans_idx);
        } else {
            indices.push(lut[rgb_to_key15(r, g, b)]);
        }
    }

    Ok(QuantizedFrame {
        palette,
        transparent,
        indices,
    })
}

/// LSB-first bit writer that frames emitted bytes into GIF data sub-blocks (`<= 255` bytes).
struct SubBlockWriter<'a> {
    out: &'a mut BoundedOut,
    block: [u8; MAX_SUBBLOCK_LEN],
    block_len: usize,
    bit_buf: u32,
    bit_count: u32,
}

impl<'a> SubBlockWriter<'a> {
    fn new(out: &'a mut BoundedOut) -> Self {
        Self {
            out,
            block: [0u8; MAX_SUBBLOCK_LEN],
            block_len: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn flush_block(&mut self) -> ImgResult<()> {
        if self.block_len > 0 {
            self.out.reserve_for(1 + self.block_len)?;
            self.out.buf.push(self.block_len as u8);
            self.out
                .buf
                .extend_from_slice(&self.block[..self.block_len]);
            self.block_len = 0;
        }
        Ok(())
    }

    #[inline]
    fn write_code(&mut self, code: u16, code_size: u32) -> ImgResult<()> {
        self.bit_buf |= u32::from(code) << self.bit_count;
        self.bit_count += code_size;
        while self.bit_count >= 8 {
            self.block[self.block_len] = self.bit_buf as u8;
            self.block_len += 1;
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            if self.block_len == MAX_SUBBLOCK_LEN {
                self.flush_block()?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> ImgResult<()> {
        if self.bit_count > 0 {
            self.block[self.block_len] = self.bit_buf as u8;
            self.block_len += 1;
        }
        self.flush_block()?;
        self.out.push(0x00)
    }
}

#[inline]
fn hash_lzw_key(key: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B1) >> 19) as usize & LZW_HASH_MASK
}

/// Encode `indices` using GIF89a Appendix F LSB-first LZW (no early code-width change).
///
/// Each non-zero slot in `hash` packs `(key << 12) | code`, where `key = (prefix << 8) | byte`
/// and `code >= first_code >= 6` (so `0` is unambiguously the empty sentinel).
fn encode_lzw_subblocks(
    indices: &[u8],
    min_code_size: u8,
    hash: &mut [u32],
    out: &mut BoundedOut,
) -> ImgResult<()> {
    let clear_code: u16 = 1u16 << min_code_size;
    let eoi_code: u16 = clear_code + 1;
    let first_code: u16 = clear_code + 2;
    let init_code_size = u32::from(min_code_size) + 1;

    let mut code_size = init_code_size;
    let mut next_code = first_code;
    hash.fill(0);

    let mut writer = SubBlockWriter::new(out);
    writer.write_code(clear_code, code_size)?;

    if let Some((&first, rest)) = indices.split_first() {
        let mut prefix = u16::from(first);
        for &byte in rest {
            let key = (u32::from(prefix) << 8) | u32::from(byte);
            let mut slot = hash_lzw_key(key);
            let mut found = None;
            loop {
                let entry = hash[slot];
                if entry == 0 {
                    break;
                }
                if (entry >> 12) == key {
                    found = Some((entry & 0x0FFF) as u16);
                    break;
                }
                slot = (slot + 1) & LZW_HASH_MASK;
            }

            if let Some(code) = found {
                prefix = code;
                continue;
            }

            writer.write_code(prefix, code_size)?;
            if next_code < LZW_TABLE_SIZE {
                hash[slot] = (key << 12) | u32::from(next_code);
                // GIF has no early change: widen immediately after inserting `1 << code_size`
                // (when the decoder, one entry behind, has just inserted `(1 << code_size) - 1`).
                if u32::from(next_code) == (1u32 << code_size) && code_size < LZW_MAX_BITS {
                    code_size += 1;
                }
                next_code += 1;
            } else {
                writer.write_code(clear_code, code_size)?;
                hash.fill(0);
                code_size = init_code_size;
                next_code = first_code;
            }
            prefix = u16::from(byte);
        }
        writer.write_code(prefix, code_size)?;
        // Match the decoder's code-width bump after receiving the final `prefix` so `eoi_code`
        // is emitted at the exact bit width the decoder expects (even on a byte boundary).
        if u32::from(next_code) == (1u32 << code_size) && code_size < LZW_MAX_BITS {
            code_size += 1;
        }
    }

    writer.write_code(eoi_code, code_size)?;
    writer.finish()
}

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
impl GifWriter {
    pub(super) fn byte_len(&self) -> usize {
        self.out.buf.len()
    }

    pub(super) fn append_raw(&mut self, bytes: &[u8]) -> ImgResult<()> {
        self.out.extend(bytes)
    }

    pub(super) fn repeat_range(&mut self, start: usize, end: usize) -> ImgResult<()> {
        let len = end - start;
        let needed = self.out.buf.len().saturating_add(len);
        if let Some(limit) = self.out.limit
            && (needed as u64) > limit
        {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                limit,
                needed as u64,
            ));
        }
        if needed > self.out.buf.capacity() && self.out.buf.try_reserve(len).is_err() {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.out.limit.unwrap_or((needed as u64).saturating_sub(1)),
                needed as u64,
            ));
        }
        self.out.buf.extend_from_within(start..end);
        Ok(())
    }

    pub(super) fn encode_frame_standalone(
        frame: &EncodedGifFrame<'_>,
        limit: Option<u64>,
    ) -> ImgResult<Vec<u8>> {
        let mut lzw_hash = Vec::new();
        if lzw_hash.try_reserve_exact(LZW_HASH_SLOTS).is_err() {
            return Err(ImgError::overflow(
                "gif_lzw_hash_alloc",
                Some(LZW_HASH_SLOTS as u64),
                None,
            ));
        }
        lzw_hash.resize(LZW_HASH_SLOTS, 0);
        let mut w = Self {
            out: BoundedOut::new(limit),
            lzw_hash,
        };
        w.write_frame(frame)?;
        Ok(w.out.buf)
    }
}
