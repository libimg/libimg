//! Zero-heap streaming RFC 1950 (zlib) and RFC 1951 (DEFLATE) decoder.

use libimg_core::{ImgError, ImgResult, ResourceBudget};

use super::{
    Adler32, CODE_LENGTH_ORDER, DIST_BASE, DIST_EXTRA, DeflateError, LEN_BASE, LEN_EXTRA, MAX_BITS,
    MAX_WINDOW_SIZE,
};

#[cfg(not(target_arch = "wasm32"))]
const FAST_BITS: usize = 9;
#[cfg(not(target_arch = "wasm32"))]
const FAST_SIZE: usize = 1 << FAST_BITS;
#[cfg(not(target_arch = "wasm32"))]
const FAST_MASK: u64 = (FAST_SIZE - 1) as u64;

/// Minimum decompressed size above which [`decompress_zlib_with_budget`] enforces
/// `ResourceBudget::max_decompressed_ratio`, matching `libimg`'s container decoders.
const RATIO_CHECK_FLOOR: usize = 64 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TreeKind {
    CodeLen,
    LitLen,
    Dist,
}

const DECODE_NEED_INPUT: i32 = -1;
const DECODE_INVALID: i32 = -2;

/// Canonical Huffman table with `counts[0]` storing the maximum active code length
/// (`0` for an empty distance tree) and `counts[1..=15]` storing per-length symbol counts.
#[derive(Clone)]
struct Huffman<const N: usize> {
    counts: [u16; MAX_BITS + 1],
    symbols: [u16; N],
    #[cfg(not(target_arch = "wasm32"))]
    fast: [u16; FAST_SIZE],
}

impl<const N: usize> Huffman<N> {
    const fn empty() -> Self {
        Self {
            counts: [0; MAX_BITS + 1],
            symbols: [0; N],
            #[cfg(not(target_arch = "wasm32"))]
            fast: [0; FAST_SIZE],
        }
    }

    #[inline]
    fn build(&mut self, lengths: &[u8], kind: TreeKind) -> Result<(), DeflateError> {
        build_huffman(
            lengths,
            kind,
            &mut self.counts,
            &mut self.symbols,
            #[cfg(not(target_arch = "wasm32"))]
            &mut self.fast,
        )
    }

    #[inline]
    fn decode(&self, bit_buf: &mut u64, nbits: &mut u32) -> i32 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let entry = self.fast[(*bit_buf & FAST_MASK) as usize];
            if entry != 0 {
                let len = u32::from(entry & 0xF);
                if *nbits >= len {
                    *bit_buf >>= len;
                    *nbits -= len;
                    return i32::from(entry >> 4);
                }
                return DECODE_NEED_INPUT;
            }
        }
        decode_canonical(&self.counts, &self.symbols, bit_buf, nbits)
    }
}

fn build_huffman(
    lengths: &[u8],
    kind: TreeKind,
    counts: &mut [u16; MAX_BITS + 1],
    symbols: &mut [u16],
    #[cfg(not(target_arch = "wasm32"))] fast: &mut [u16; FAST_SIZE],
) -> Result<(), DeflateError> {
    counts.fill(0);
    let mut total = 0usize;
    let mut max_len = 0u8;
    for &len in lengths {
        if len != 0 {
            let Some(slot) = counts.get_mut(usize::from(len)) else {
                return Err(DeflateError::InvalidHuffmanTree);
            };
            *slot += 1;
            total += 1;
            if len > max_len {
                max_len = len;
            }
        }
    }
    counts[0] = u16::from(max_len);

    if total == 0 {
        if kind == TreeKind::Dist {
            #[cfg(not(target_arch = "wasm32"))]
            fast.fill(0);
            return Ok(());
        }
        return Err(DeflateError::InvalidHuffmanTree);
    }

    let mut left: i32 = 1;
    for &c in &counts[1..=MAX_BITS] {
        left = (left << 1) - i32::from(c);
        if left < 0 {
            return Err(DeflateError::InvalidHuffmanTree);
        }
    }
    // RFC 1951 §3.2.7 permits a single-symbol tree of length 1 (one unused code) for
    // literal/length and distance alphabets; all other incomplete trees are invalid.
    if left > 0 && !(kind != TreeKind::CodeLen && total == 1 && counts[1] == 1) {
        return Err(DeflateError::InvalidHuffmanTree);
    }

    let mut offsets = [0u16; MAX_BITS + 1];
    for len in 1..MAX_BITS {
        offsets[len + 1] = offsets[len] + counts[len];
    }
    for (sym, &len) in lengths.iter().enumerate() {
        if len != 0
            && let Some(slot) = offsets.get_mut(usize::from(len))
            && let Some(dst) = symbols.get_mut(usize::from(*slot))
        {
            *dst = sym as u16;
            *slot += 1;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        fast.fill(0);
        let mut code = 0u32;
        let mut idx = 0usize;
        for (len, &count) in counts.iter().enumerate().take(FAST_BITS + 1).skip(1) {
            let step = 1usize << len;
            for _ in 0..count {
                let sym = symbols[idx];
                idx += 1;
                let rev = (code.reverse_bits() >> (32 - len)) as usize;
                let entry = (sym << 4) | (len as u16);
                let mut slot = rev;
                while slot < FAST_SIZE {
                    fast[slot] = entry;
                    slot += step;
                }
                code += 1;
            }
            code <<= 1;
        }
    }

    Ok(())
}

fn decode_canonical(
    counts: &[u16; MAX_BITS + 1],
    symbols: &[u16],
    bit_buf: &mut u64,
    nbits: &mut u32,
) -> i32 {
    let max_len = usize::from(counts[0]);
    let mut code = 0i32;
    let mut first = 0i32;
    let mut index = 0usize;
    let mut len = 1usize;
    while len <= max_len {
        if (len as u32) > *nbits {
            return DECODE_NEED_INPUT;
        }
        code |= ((*bit_buf >> (len - 1)) & 1) as i32;
        let count = i32::from(counts.get(len).copied().unwrap_or(0));
        if code - count < first {
            *bit_buf >>= len;
            *nbits -= len as u32;
            return symbols
                .get(index + (code - first) as usize)
                .map_or(DECODE_INVALID, |&s| i32::from(s));
        }
        index += count as usize;
        first = (first + count) << 1;
        code <<= 1;
        len += 1;
    }
    DECODE_INVALID
}

#[inline]
fn copy_match(output: &mut [u8], out_pos: usize, dist: usize, len: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    if dist >= len {
        output.copy_within(out_pos - dist..out_pos - dist + len, out_pos);
    } else if dist == 1 {
        let b = output[out_pos - 1];
        output[out_pos..out_pos + len].fill(b);
    } else {
        let mut copied = 0usize;
        while copied < len {
            let chunk = (len - copied).min(dist + copied);
            let src = out_pos - dist;
            output.copy_within(src..src + chunk, out_pos + copied);
            copied += chunk;
        }
    }
    #[cfg(target_arch = "wasm32")]
    for i in 0..len {
        if let Some(&b) = output.get(out_pos + i - dist)
            && let Some(dst) = output.get_mut(out_pos + i)
        {
            *dst = b;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum State {
    ZlibHeader,
    BlockHeader,
    StoredHeader,
    StoredData,
    DynHeader,
    DynCodeLens,
    DynLengths,
    DynRepeat,
    Symbol,
    PendingLiteral,
    LenExtra,
    Dist,
    DistExtra,
    Copy,
    Checksum,
    Done,
}

/// Zero-heap streaming RFC 1950 (zlib) and RFC 1951 (raw DEFLATE) decompressor.
///
/// The caller owns the output buffer and must keep at least the trailing
/// `min(total_out, MAX_WINDOW_SIZE)` (32 KiB) previously emitted bytes immediately
/// preceding `output_pos` whenever sliding the buffer across [`Self::read`] calls.
#[derive(Clone)]
pub struct Decompressor {
    zlib: bool,
    state: State,
    is_final: bool,
    need_output: bool,
    hdist: u8,
    hclen: u8,
    extra: u8,
    pending_byte: u8,
    hlit: u16,
    idx: u16,
    cur_len: u16,
    cur_dist: u16,
    window_size: usize,
    bit_buf: u64,
    nbits: u32,
    adler: Adler32,
    total_in: u64,
    total_out: u64,
    litlen: Huffman<288>,
    /// Holds the distance tree during block decoding and is temporarily reused for
    /// the 19-symbol code-length tree while parsing a dynamic block header.
    dist: Huffman<32>,
    code_lengths: [u8; 320],
}

impl Default for Decompressor {
    fn default() -> Self {
        Self::new_zlib()
    }
}

impl Decompressor {
    /// Create a streaming RFC 1950 zlib decompressor (verifies header and Adler-32 trailer).
    pub const fn new_zlib() -> Self {
        Self::new_with_mode(true)
    }

    /// Create a streaming RFC 1951 raw DEFLATE decompressor (no zlib header or trailer).
    pub const fn new_deflate() -> Self {
        Self::new_with_mode(false)
    }

    const fn new_with_mode(zlib: bool) -> Self {
        Self {
            zlib,
            state: if zlib {
                State::ZlibHeader
            } else {
                State::BlockHeader
            },
            is_final: false,
            need_output: false,
            hdist: 0,
            hclen: 0,
            extra: 0,
            pending_byte: 0,
            hlit: 0,
            idx: 0,
            cur_len: 0,
            cur_dist: 0,
            window_size: MAX_WINDOW_SIZE,
            bit_buf: 0,
            nbits: 0,
            adler: Adler32::new(),
            total_in: 0,
            total_out: 0,
            litlen: Huffman::empty(),
            dist: Huffman::empty(),
            code_lengths: [0; 320],
        }
    }

    /// Reset the decompressor to decode a fresh stream in the same mode (zlib or raw DEFLATE).
    pub fn reset(&mut self) {
        self.state = if self.zlib {
            State::ZlibHeader
        } else {
            State::BlockHeader
        };
        self.is_final = false;
        self.need_output = false;
        self.window_size = MAX_WINDOW_SIZE;
        self.bit_buf = 0;
        self.nbits = 0;
        self.adler.reset();
        self.total_in = 0;
        self.total_out = 0;
    }

    /// Return `true` once the final block (and zlib Adler-32 trailer, if enabled) has finished.
    pub const fn is_done(&self) -> bool {
        matches!(self.state, State::Done)
    }

    /// Return `true` if decoded output bytes are already buffered waiting for output space.
    pub const fn has_pending_output(&self) -> bool {
        match self.state {
            State::PendingLiteral | State::Copy => true,
            State::StoredData => self.cur_len > 0 && self.nbits >= 8,
            _ => false,
        }
    }

    /// Total compressed input bytes consumed so far (never counts trailing bytes past stream end).
    pub const fn total_in(&self) -> u64 {
        self.total_in
    }

    /// Total decompressed output bytes emitted so far.
    pub const fn total_out(&self) -> u64 {
        self.total_out
    }

    #[inline]
    fn refill(&mut self, input: &[u8], in_pos: &mut usize) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.nbits < 56
            && let Some(chunk) = input[*in_pos..].first_chunk::<8>()
        {
            let word = u64::from_le_bytes(*chunk);
            self.bit_buf |= word << self.nbits;
            let add = ((63 - self.nbits) >> 3) as usize;
            *in_pos += add;
            self.nbits += (add * 8) as u32;
            self.bit_buf &= (1u64 << self.nbits) - 1;
            return;
        }
        while self.nbits <= 55 && *in_pos < input.len() {
            self.bit_buf |= u64::from(input[*in_pos]) << self.nbits;
            self.nbits += 8;
            *in_pos += 1;
        }
    }

    #[inline]
    fn take_bits(&mut self, n: u32) -> i64 {
        if self.nbits < n {
            return -1;
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as i64;
        self.bit_buf >>= n;
        self.nbits -= n;
        val
    }

    #[inline]
    fn align_to_byte(&mut self) {
        let drop = self.nbits & 7;
        self.bit_buf >>= drop;
        self.nbits -= drop;
    }

    fn finish_block(&mut self) {
        if self.is_final {
            self.align_to_byte();
            self.state = if self.zlib {
                State::Checksum
            } else {
                State::Done
            };
        } else {
            self.state = State::BlockHeader;
        }
    }

    fn init_fixed_lengths(&mut self) {
        self.code_lengths[..144].fill(8);
        self.code_lengths[144..256].fill(9);
        self.code_lengths[256..280].fill(7);
        self.code_lengths[280..288].fill(8);
        self.code_lengths[288..320].fill(5);
        self.hlit = 288;
        self.hdist = 32;
        self.idx = 320;
        self.state = State::DynLengths;
    }

    /// Fast-path loop using 9-bit lookup tables when ample input and output headroom exist.
    /// Falls back cleanly (restoring bit state) to the general loop on any code > 9 bits,
    /// invalid symbol, or boundary condition.
    #[cfg(not(target_arch = "wasm32"))]
    fn decode_symbols_fast(
        &mut self,
        input: &[u8],
        in_pos: &mut usize,
        output: &mut [u8],
        out_pos: &mut usize,
    ) -> Result<bool, DeflateError> {
        let mut bits = self.bit_buf;
        let mut nb = self.nbits;
        let mut ip = *in_pos;
        let mut op = *out_pos;
        let in_limit = input.len().saturating_sub(8);
        let out_limit = output.len().saturating_sub(258);
        let mut hit_eob = false;

        while ip <= in_limit && op <= out_limit {
            if nb < 36
                && let Some(chunk) = input[ip..].first_chunk::<8>()
            {
                let word = u64::from_le_bytes(*chunk);
                bits |= word << nb;
                let add = ((63 - nb) >> 3) as usize;
                ip += add;
                nb += (add * 8) as u32;
            }
            let saved_bits = bits;
            let saved_nb = nb;

            let entry = self.litlen.fast[(bits & FAST_MASK) as usize];
            if entry == 0 {
                break;
            }
            let clen = u32::from(entry & 0xF);
            let sym = entry >> 4;
            bits >>= clen;
            nb -= clen;

            if sym < 256 {
                output[op] = sym as u8;
                op += 1;
                continue;
            }
            if sym == 256 {
                hit_eob = true;
                break;
            }
            if sym > 285 {
                bits = saved_bits;
                nb = saved_nb;
                break;
            }

            let li = usize::from(sym - 257);
            let lextra = u32::from(LEN_EXTRA[li]);
            let len = usize::from(LEN_BASE[li]) + (bits & ((1u64 << lextra) - 1)) as usize;
            bits >>= lextra;
            nb -= lextra;

            let dentry = self.dist.fast[(bits & FAST_MASK) as usize];
            if dentry == 0 {
                bits = saved_bits;
                nb = saved_nb;
                break;
            }
            let dclen = u32::from(dentry & 0xF);
            let dsym = dentry >> 4;
            if dsym >= 30 {
                bits = saved_bits;
                nb = saved_nb;
                break;
            }
            bits >>= dclen;
            nb -= dclen;

            let di = usize::from(dsym);
            let dextra = u32::from(DIST_EXTRA[di]);
            let dist = usize::from(DIST_BASE[di]) + (bits & ((1u64 << dextra) - 1)) as usize;
            bits >>= dextra;
            nb -= dextra;

            if dist > op || dist > self.window_size {
                return Err(DeflateError::DistanceTooFarBack);
            }
            copy_match(output, op, dist, len);
            op += len;
        }

        // Mask off any speculative high bits loaded above `nb` by `word << nb`.
        self.bit_buf = if nb < 64 {
            bits & ((1u64 << nb) - 1)
        } else {
            bits
        };
        self.nbits = nb;
        *in_pos = ip;
        *out_pos = op;
        Ok(hit_eob)
    }

    /// Decompress from `input` into `output[output_pos..]`, returning `(consumed, produced)`.
    ///
    /// `output[..output_pos]` must retain the trailing `min(total_out, 32 KiB)` bytes of
    /// already-decompressed output so backward references remain valid.
    ///
    /// When `end_of_input` is `true` and the stream still needs more input bytes after
    /// producing `0` bytes in this call, returns [`DeflateError::UnexpectedEof`].
    /// Whole unused bytes are never consumed past the end of the stream.
    pub fn read(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        output_pos: usize,
        end_of_input: bool,
    ) -> Result<(usize, usize), DeflateError> {
        if output_pos > output.len() {
            return Err(DeflateError::InvalidOutputPosition);
        }
        let mut in_pos = 0usize;
        let mut out_pos = output_pos;
        let mut adler_pos = output_pos;
        let mut need_input = false;
        self.need_output = false;

        macro_rules! need_bits {
            ($n:expr) => {{
                let v = self.take_bits($n);
                if v < 0 {
                    need_input = true;
                    break;
                }
                v as u32
            }};
        }

        loop {
            #[cfg(not(target_arch = "wasm32"))]
            let skip_refill = matches!(
                self.state,
                State::StoredData | State::PendingLiteral | State::Copy | State::Done
            );
            #[cfg(target_arch = "wasm32")]
            let skip_refill = matches!(
                self.state,
                State::PendingLiteral | State::Copy | State::Done
            );
            if !skip_refill {
                self.refill(input, &mut in_pos);
            }
            match self.state {
                State::ZlibHeader => {
                    let hdr = need_bits!(16);
                    let cmf = hdr as u8;
                    let flg = (hdr >> 8) as u8;
                    let cinfo = cmf >> 4;
                    let check = (u16::from(cmf) << 8) | u16::from(flg);
                    if (cmf & 0x0F) != 8 || cinfo > 7 || !check.is_multiple_of(31) {
                        return Err(DeflateError::InvalidHeader);
                    }
                    if (flg & 0x20) != 0 {
                        return Err(DeflateError::PresetDictionaryUnsupported);
                    }
                    self.window_size = 1usize << (cinfo + 8);
                    self.state = State::BlockHeader;
                }
                State::BlockHeader => {
                    let hdr = need_bits!(3);
                    self.is_final = (hdr & 1) != 0;
                    match hdr >> 1 {
                        0 => {
                            self.align_to_byte();
                            self.state = State::StoredHeader;
                        }
                        1 => self.init_fixed_lengths(),
                        2 => self.state = State::DynHeader,
                        _ => return Err(DeflateError::InvalidBlockType),
                    }
                }
                State::StoredHeader => {
                    let v = need_bits!(32);
                    let len = v as u16;
                    if len != !((v >> 16) as u16) {
                        return Err(DeflateError::InvalidStoredLength);
                    }
                    self.cur_len = len;
                    self.state = State::StoredData;
                }
                State::StoredData => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        while self.cur_len > 0 && out_pos < output.len() && self.nbits >= 8 {
                            output[out_pos] = self.bit_buf as u8;
                            self.bit_buf >>= 8;
                            self.nbits -= 8;
                            out_pos += 1;
                            self.cur_len -= 1;
                        }
                        let n = usize::from(self.cur_len)
                            .min(output.len() - out_pos)
                            .min(input.len() - in_pos);
                        if n > 0 {
                            output[out_pos..out_pos + n]
                                .copy_from_slice(&input[in_pos..in_pos + n]);
                            in_pos += n;
                            out_pos += n;
                            self.cur_len -= n as u16;
                        }
                        if self.cur_len == 0 {
                            self.finish_block();
                        } else {
                            if self.nbits < 8 && in_pos == input.len() {
                                need_input = true;
                            } else {
                                self.need_output = true;
                            }
                            break;
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        if self.cur_len == 0 {
                            self.finish_block();
                        } else if self.nbits < 8 {
                            need_input = true;
                            break;
                        } else if let Some(dst) = output.get_mut(out_pos) {
                            *dst = self.take_bits(8) as u8;
                            out_pos += 1;
                            self.cur_len -= 1;
                        } else {
                            self.need_output = true;
                            break;
                        }
                    }
                }
                State::DynHeader => {
                    let v = need_bits!(14);
                    let hlit = (v & 0x1F) as u16 + 257;
                    let hdist = ((v >> 5) & 0x1F) as u8 + 1;
                    if hlit > 286 || hdist > 30 {
                        return Err(DeflateError::InvalidHuffmanTree);
                    }
                    self.hlit = hlit;
                    self.hdist = hdist;
                    self.hclen = ((v >> 10) & 0x0F) as u8 + 4;
                    self.idx = 0;
                    self.code_lengths[..19].fill(0);
                    self.state = State::DynCodeLens;
                }
                State::DynCodeLens => {
                    if self.idx < u16::from(self.hclen) {
                        let len = need_bits!(3) as u8;
                        if let Some(&pos) = CODE_LENGTH_ORDER.get(usize::from(self.idx)) {
                            self.code_lengths[usize::from(pos)] = len;
                        }
                        self.idx += 1;
                    } else {
                        self.dist
                            .build(&self.code_lengths[..19], TreeKind::CodeLen)?;
                        self.idx = 0;
                        self.state = State::DynLengths;
                    }
                }
                State::DynLengths => {
                    let total = self.hlit + u16::from(self.hdist);
                    if self.idx < total {
                        let sym = self.dist.decode(&mut self.bit_buf, &mut self.nbits);
                        if sym == DECODE_NEED_INPUT {
                            need_input = true;
                            break;
                        }
                        if sym < 0 {
                            return Err(DeflateError::InvalidHuffmanTree);
                        }
                        if sym < 16 {
                            if let Some(slot) = self.code_lengths.get_mut(usize::from(self.idx)) {
                                *slot = sym as u8;
                            }
                            self.idx += 1;
                        } else {
                            self.pending_byte = sym as u8;
                            self.state = State::DynRepeat;
                        }
                    } else {
                        // RFC 1951 §3.2.7: symbol 256 (end-of-block) must be present.
                        let hl = usize::from(self.hlit);
                        let tot = usize::from(total);
                        let (Some(lit_slice), Some(dist_slice)) =
                            (self.code_lengths.get(..hl), self.code_lengths.get(hl..tot))
                        else {
                            return Err(DeflateError::InvalidHuffmanTree);
                        };
                        if self.code_lengths[256] == 0 {
                            return Err(DeflateError::InvalidHuffmanTree);
                        }
                        self.litlen.build(lit_slice, TreeKind::LitLen)?;
                        self.dist.build(dist_slice, TreeKind::Dist)?;
                        self.state = State::Symbol;
                    }
                }
                State::DynRepeat => {
                    let (extra, base, val) = match self.pending_byte {
                        16 => {
                            let Some(&prev) = self
                                .idx
                                .checked_sub(1)
                                .and_then(|i| self.code_lengths.get(usize::from(i)))
                            else {
                                return Err(DeflateError::InvalidHuffmanTree);
                            };
                            (2u32, 3u16, prev)
                        }
                        17 => (3, 3, 0),
                        _ => (7, 11, 0),
                    };
                    let end = self.idx + base + need_bits!(extra) as u16;
                    if end > self.hlit + u16::from(self.hdist) {
                        return Err(DeflateError::InvalidHuffmanTree);
                    }
                    let Some(span) = self
                        .code_lengths
                        .get_mut(usize::from(self.idx)..usize::from(end))
                    else {
                        return Err(DeflateError::InvalidHuffmanTree);
                    };
                    span.fill(val);
                    self.idx = end;
                    self.state = State::DynLengths;
                }
                State::Symbol => {
                    #[cfg(not(target_arch = "wasm32"))]
                    if input.len() - in_pos >= 8 && output.len() - out_pos >= 258 {
                        if self.decode_symbols_fast(input, &mut in_pos, output, &mut out_pos)? {
                            self.finish_block();
                            continue;
                        }
                        self.refill(input, &mut in_pos);
                    }
                    let sym = self.litlen.decode(&mut self.bit_buf, &mut self.nbits);
                    if sym == DECODE_NEED_INPUT {
                        need_input = true;
                        break;
                    }
                    if !(0..=285).contains(&sym) {
                        return Err(DeflateError::InvalidSymbol);
                    }
                    if sym < 256 {
                        if let Some(dst) = output.get_mut(out_pos) {
                            *dst = sym as u8;
                            out_pos += 1;
                        } else {
                            self.pending_byte = sym as u8;
                            self.state = State::PendingLiteral;
                            self.need_output = true;
                            break;
                        }
                    } else if sym == 256 {
                        self.finish_block();
                    } else {
                        let i = (sym - 257) as usize;
                        self.cur_len = LEN_BASE[i];
                        self.extra = LEN_EXTRA[i];
                        self.state = State::LenExtra;
                    }
                }
                State::PendingLiteral => {
                    let Some(dst) = output.get_mut(out_pos) else {
                        self.need_output = true;
                        break;
                    };
                    *dst = self.pending_byte;
                    out_pos += 1;
                    self.state = State::Symbol;
                }
                State::LenExtra => {
                    self.cur_len += need_bits!(u32::from(self.extra)) as u16;
                    self.state = State::Dist;
                }
                State::Dist => {
                    let d = self.dist.decode(&mut self.bit_buf, &mut self.nbits);
                    if d == DECODE_NEED_INPUT {
                        need_input = true;
                        break;
                    }
                    if !(0..30).contains(&d) {
                        return Err(DeflateError::InvalidDistance);
                    }
                    let i = d as usize;
                    self.cur_dist = DIST_BASE[i];
                    self.extra = DIST_EXTRA[i];
                    self.state = State::DistExtra;
                }
                State::DistExtra => {
                    self.cur_dist += need_bits!(u32::from(self.extra)) as u16;
                    self.state = State::Copy;
                }
                State::Copy => {
                    let d = usize::from(self.cur_dist);
                    if d > out_pos || d > self.window_size {
                        return Err(DeflateError::DistanceTooFarBack);
                    }
                    let n = usize::from(self.cur_len).min(output.len() - out_pos);
                    copy_match(output, out_pos, d, n);
                    out_pos += n;
                    self.cur_len -= n as u16;
                    if self.cur_len == 0 {
                        self.state = State::Symbol;
                    } else {
                        self.need_output = true;
                        break;
                    }
                }
                State::Checksum => {
                    let raw_le = need_bits!(32);
                    if let Some(span) = output.get(adler_pos..out_pos) {
                        self.adler.update(span);
                    }
                    adler_pos = out_pos;
                    if self.adler.finalize() != raw_le.swap_bytes() {
                        return Err(DeflateError::ChecksumMismatch);
                    }
                    self.state = State::Done;
                }
                State::Done => break,
            }
        }

        if self.zlib
            && adler_pos < out_pos
            && let Some(span) = output.get(adler_pos..out_pos)
        {
            self.adler.update(span);
        }

        // Return any whole unused bytes read during this call whenever we are not
        // waiting on more input, keeping `consumed` and `total_in` exact even with
        // trailing padding after the stream.
        if !need_input {
            let unget = (self.nbits as usize / 8).min(in_pos);
            in_pos -= unget;
            self.nbits -= (unget * 8) as u32;
            self.bit_buf &= (1u64 << self.nbits) - 1;
        }

        let produced = out_pos - output_pos;
        self.total_in = self.total_in.saturating_add(in_pos as u64);
        self.total_out = self.total_out.saturating_add(produced as u64);

        if need_input && end_of_input && produced == 0 {
            return Err(DeflateError::UnexpectedEof);
        }
        Ok((in_pos, produced))
    }
}

fn next_output_cap(cur: usize, input_len: usize, cap: usize) -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    let grown = if cur == 0 {
        input_len.saturating_mul(2).clamp(256, 64 * 1024)
    } else {
        cur.saturating_mul(2)
    };
    #[cfg(target_arch = "wasm32")]
    let grown = {
        let _ = input_len;
        cur.saturating_mul(2).max(256)
    };
    grown.min(cap)
}

fn decompress_bounded(
    input: &[u8],
    max_output: usize,
    zlib: bool,
) -> Result<Vec<u8>, DeflateError> {
    let mut dec = Decompressor::new_with_mode(zlib);
    let mut out = Vec::new();
    let mut in_pos = 0usize;
    let mut out_len = 0usize;
    while !dec.is_done() {
        let (consumed, produced) = dec.read(&input[in_pos..], &mut out, out_len, true)?;
        in_pos += consumed;
        out_len += produced;
        if dec.need_output {
            let next = next_output_cap(out.len(), input.len(), max_output);
            if next <= out.len() {
                return Err(DeflateError::OutputTooLarge);
            }
            #[cfg(not(target_arch = "wasm32"))]
            out.try_reserve_exact(next - out.len())
                .map_err(|_| DeflateError::OutputTooLarge)?;
            #[cfg(target_arch = "wasm32")]
            out.reserve_exact(next - out.len());
            out.resize(next, 0);
        }
    }
    out.truncate(out_len);
    Ok(out)
}

/// Decompress an RFC 1950 zlib stream, never allocating or emitting more than `max_output` bytes.
///
/// Exact-`max_output` streams still have their trailing Adler-32 checksum verified without
/// allocating an extra byte.
pub fn decompress_zlib_bounded(input: &[u8], max_output: usize) -> Result<Vec<u8>, DeflateError> {
    decompress_bounded(input, max_output, true)
}

/// Decompress an RFC 1951 raw DEFLATE stream, never allocating or emitting more than
/// `max_output` bytes.
pub fn decompress_deflate_bounded(
    input: &[u8],
    max_output: usize,
) -> Result<Vec<u8>, DeflateError> {
    decompress_bounded(input, max_output, false)
}

/// Decompress an RFC 1950 zlib stream directly into a caller-allocated slice `out`,
/// returning the number of decompressed bytes written and verifying the trailing Adler-32.
///
/// Returns [`DeflateError::OutputTooLarge`] if the stream produces more than `out.len()` bytes.
pub fn decompress_zlib_into(input: &[u8], out: &mut [u8]) -> Result<usize, DeflateError> {
    let mut dec = Decompressor::new_zlib();
    let mut in_pos = 0usize;
    let mut out_len = 0usize;
    while !dec.is_done() {
        let (consumed, produced) = dec.read(&input[in_pos..], out, out_len, true)?;
        in_pos += consumed;
        out_len += produced;
        if dec.need_output {
            return Err(DeflateError::OutputTooLarge);
        }
    }
    Ok(out_len)
}

/// Decompress an RFC 1950 zlib stream enforcing both `max_output` and `budget`.
///
/// Checks [`ResourceBudget::check_alloc_bytes`] before every output allocation growth and
/// [`ResourceBudget::check_decompressed_ratio`] once output exceeds 64 KiB (re-checked
/// against exact consumed zlib bytes at stream end so trailing padding cannot hide a bomb).
pub fn decompress_zlib_with_budget(
    input: &[u8],
    max_output: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let budget_cap = budget.max_live_bytes.min(budget.max_total_bytes);
    let cap = max_output.min(usize::try_from(budget_cap).unwrap_or(usize::MAX));
    let mut dec = Decompressor::new_zlib();
    let mut out = Vec::new();
    let mut in_pos = 0usize;
    let mut out_len = 0usize;
    while !dec.is_done() {
        let (consumed, produced) = dec
            .read(&input[in_pos..], &mut out, out_len, true)
            .map_err(|err| ImgError::malformed(err.as_str(), Some(in_pos as u64)))?;
        in_pos += consumed;
        out_len += produced;
        if out_len > RATIO_CHECK_FLOOR {
            budget.check_decompressed_ratio(input.len() as u64, out_len as u64)?;
        }
        if dec.need_output {
            let next = next_output_cap(out.len(), input.len(), cap);
            if next <= out.len() {
                let observed = (cap as u64).saturating_add(1);
                budget.check_alloc_bytes(observed)?;
                return Err(ImgError::malformed_bounds(
                    "zlib stream exceeds maximum output size",
                    Some(in_pos as u64),
                    max_output as u64,
                    observed,
                ));
            }
            budget.check_alloc_bytes(next as u64)?;
            out.try_reserve_exact(next - out.len()).map_err(|_| {
                ImgError::malformed_bounds(
                    "zlib output allocation failed",
                    Some(in_pos as u64),
                    cap as u64,
                    next as u64,
                )
            })?;
            out.resize(next, 0);
        }
    }
    if out_len > RATIO_CHECK_FLOOR {
        budget.check_decompressed_ratio(dec.total_in().max(1), out_len as u64)?;
    }
    out.truncate(out_len);
    Ok(out)
}
