//! LSB-first bitstream primitives and fallible budget-checked allocation helpers
//! for ISO/IEC 18181-1 (JPEG XL) codestreams.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

/// Ceiling of `log2(x)` for `x >= 1`, returning `0` for `x <= 1`.
#[inline]
pub(super) const fn ceil_log2(x: u32) -> u32 {
    if x <= 1 {
        0
    } else {
        32 - (x - 1).leading_zeros()
    }
}

/// ISO/IEC 18181-1 §B.2.6 `UnpackSigned` (zig-zag decode).
#[inline]
pub(super) const fn unpack_signed(u: u32) -> i32 {
    if (u & 1) == 0 {
        (u >> 1) as i32
    } else {
        !((u >> 1) as i32)
    }
}

/// Inverse of [`unpack_signed`] (zig-zag encode).
#[inline]
pub(super) const fn pack_signed(s: i32) -> u32 {
    if s >= 0 {
        (s as u32) << 1
    } else {
        ((!s as u32) << 1) | 1
    }
}

/// Allocate a `Vec<T>` of length `len` filled with `val`, checking `budget` and
/// using fallible `try_reserve_exact`.
pub(super) fn try_alloc_filled<T: Copy>(
    len: usize,
    val: T,
    budget: &ResourceBudget,
) -> ImgResult<Vec<T>> {
    let bytes = (len as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("jxl_alloc_bytes", Some(len as u64), None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    v.resize(len, val);
    Ok(v)
}

/// Push `val` onto `v`, growing geometrically up to `max_cap` with a
/// [`ResourceBudget::check_alloc_bytes`] check and fallible `try_reserve_exact`.
#[inline]
pub(super) fn try_push_budgeted<T>(
    v: &mut Vec<T>,
    val: T,
    max_cap: usize,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if v.len() == v.capacity() {
        let grow = v.len().max(4).min(max_cap.saturating_sub(v.len())).max(1);
        let new_cap = v
            .len()
            .checked_add(grow)
            .ok_or_else(|| ImgError::overflow("jxl_vec_cap", Some(v.len() as u64), None))?;
        let bytes = (new_cap as u64)
            .checked_mul(core::mem::size_of::<T>() as u64)
            .ok_or_else(|| ImgError::overflow("jxl_alloc_bytes", Some(new_cap as u64), None))?;
        budget.check_alloc_bytes(bytes)?;
        v.try_reserve_exact(grow).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
        })?;
    }
    v.push(val);
    Ok(())
}

/// Allocate an empty `Vec<T>` with exact capacity `cap`, checking `budget`.
pub(super) fn try_alloc_cap<T>(cap: usize, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let bytes = (cap as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("jxl_alloc_cap", Some(cap as u64), None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    Ok(v)
}

/// Fast `u64`-buffered LSB-first bit reader (ISO/IEC 18181-1 §B.2).
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    buf: u64,
    bits_in_buf: u32,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub(super) const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            buf: 0,
            bits_in_buf: 0,
        }
    }

    #[inline]
    pub(super) const fn bit_pos(&self) -> usize {
        self.byte_pos * 8 - self.bits_in_buf as usize
    }

    #[inline]
    pub(super) const fn byte_offset(&self) -> usize {
        self.bit_pos() >> 3
    }

    #[inline]
    pub(super) const fn remaining_bits(&self) -> usize {
        (self.data.len() - self.byte_pos) * 8 + self.bits_in_buf as usize
    }

    #[inline]
    fn refill(&mut self) {
        if self.bits_in_buf <= 56 {
            let rem = &self.data[self.byte_pos..];
            if let Some(chunk) = rem.get(..8) {
                let word = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let take = ((64 - self.bits_in_buf) >> 3) as usize;
                self.buf |= word << self.bits_in_buf;
                self.byte_pos += take;
                self.bits_in_buf += (take as u32) * 8;
            } else {
                while self.bits_in_buf <= 56 && self.byte_pos < self.data.len() {
                    self.buf |= u64::from(self.data[self.byte_pos]) << self.bits_in_buf;
                    self.byte_pos += 1;
                    self.bits_in_buf += 8;
                }
            }
        }
    }

    /// Peek up to `n` (`0..=32`) bits without advancing; pads past EOF with zeros.
    #[inline]
    pub(super) fn peek_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.bits_in_buf < n {
            self.refill();
        }
        let mask = if n == 32 { u64::MAX } else { (1u64 << n) - 1 };
        (self.buf & mask) as u32
    }

    /// Consume `n` (`0..=32`) bits, failing if fewer than `n` bits remain.
    #[inline]
    pub(super) fn consume(&mut self, n: u32) -> ImgResult<()> {
        if self.bits_in_buf < n {
            self.refill();
            if self.bits_in_buf < n {
                return Err(ImgError::malformed(
                    "unexpected end of JXL bitstream",
                    Some(self.byte_offset() as u64),
                ));
            }
        }
        self.buf >>= n;
        self.bits_in_buf -= n;
        Ok(())
    }

    /// Read `n` (`0..=32`) unsigned bits LSB-first.
    #[inline]
    pub(super) fn read_bits(&mut self, n: u32) -> ImgResult<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits_in_buf < n {
            self.refill();
            if self.bits_in_buf < n {
                return Err(ImgError::malformed(
                    "unexpected end of JXL bitstream",
                    Some(self.byte_offset() as u64),
                ));
            }
        }
        let mask = if n == 32 { u64::MAX } else { (1u64 << n) - 1 };
        let val = (self.buf & mask) as u32;
        self.buf >>= n;
        self.bits_in_buf -= n;
        Ok(val)
    }

    #[inline]
    pub(super) fn read_bool(&mut self) -> ImgResult<bool> {
        Ok(self.read_bits(1)? != 0)
    }

    /// ISO/IEC 18181-1 §B.2.3 `U32(d0, d1, d2, d3)` with `(offset, extra_bits)` entries.
    #[inline]
    pub(super) fn read_u32(&mut self, dist: [(u32, u32); 4]) -> ImgResult<u32> {
        let sel = self.read_bits(2)? as usize;
        let (off, nb) = dist[sel];
        let extra = self.read_bits(nb)?;
        off.checked_add(extra).ok_or_else(|| {
            ImgError::overflow("jxl_u32", Some(u64::from(off)), Some(u64::from(extra)))
        })
    }

    /// ISO/IEC 18181-1 §B.2.4 `Enum()` = `U32(0, 1, 2 + u(4), 18 + u(6))`.
    #[inline]
    pub(super) fn read_enum(&mut self) -> ImgResult<u32> {
        self.read_u32([(0, 0), (1, 0), (2, 4), (18, 6)])
    }

    /// ISO/IEC 18181-1 §B.2.4 `U64()`.
    pub(super) fn read_u64(&mut self) -> ImgResult<u64> {
        match self.read_bits(2)? {
            0 => Ok(0),
            1 => Ok(1 + u64::from(self.read_bits(4)?)),
            2 => Ok(17 + u64::from(self.read_bits(8)?)),
            _ => {
                let mut val = u64::from(self.read_bits(12)?);
                let mut shift = 12u32;
                while self.read_bool()? {
                    if shift == 60 {
                        val |= u64::from(self.read_bits(4)?) << 60;
                        break;
                    }
                    val |= u64::from(self.read_bits(8)?) << shift;
                    shift += 8;
                }
                Ok(val)
            }
        }
    }

    /// ISO/IEC 18181-1 §B.2.5 `F16()` validated finite (rejects `Inf`/`NaN`).
    pub(super) fn read_f16_bits(&mut self) -> ImgResult<u16> {
        let bits = self.read_bits(16)? as u16;
        if (bits & 0x7C00) == 0x7C00 {
            return Err(ImgError::malformed(
                "non-finite F16 value in JXL header",
                Some(self.byte_offset() as u64),
            ));
        }
        Ok(bits)
    }

    /// ISO/IEC 18181-1 §B.2.5 `F16()` decoded to a guaranteed-finite `f32`.
    pub(super) fn read_f16(&mut self) -> ImgResult<f32> {
        let h = self.read_f16_bits()?;
        let sign = u32::from(h >> 15) << 31;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        if exp == 0 {
            let v = (mant as f32) * (1.0 / 16_777_216.0); // 2^-24
            return Ok(if sign != 0 { -v } else { v });
        }
        Ok(f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)))
    }

    /// ISO/IEC 18181-1 §C.2.3 variable-length `U8()` used in rANS histograms.
    #[inline]
    pub(super) fn read_u8_ans(&mut self) -> ImgResult<u32> {
        if !self.read_bool()? {
            return Ok(0);
        }
        let n = self.read_bits(3)?;
        Ok((1u32 << n) + self.read_bits(n)?)
    }

    /// Skip `n` bits, failing if fewer than `n` bits remain.
    pub(super) fn skip_bits(&mut self, n: u64) -> ImgResult<()> {
        if n > self.remaining_bits() as u64 {
            return Err(ImgError::malformed(
                "unexpected end of JXL bitstream while skipping",
                Some(self.byte_offset() as u64),
            ));
        }
        let mut rem = n as usize;
        if rem <= self.bits_in_buf as usize {
            if rem == 64 {
                self.buf = 0;
            } else {
                self.buf >>= rem as u32;
            }
            self.bits_in_buf -= rem as u32;
            return Ok(());
        }
        rem -= self.bits_in_buf as usize;
        self.buf = 0;
        self.bits_in_buf = 0;
        self.byte_pos += rem >> 3;
        let tail = (rem & 7) as u32;
        if tail > 0 {
            self.consume(tail)?;
        }
        Ok(())
    }

    /// ISO/IEC 18181-1 §B.2.2 `ZeroPadToByte()`.
    pub(super) fn zero_pad_to_byte(&mut self) -> ImgResult<()> {
        let pad = ((8 - (self.bit_pos() & 7)) & 7) as u32;
        if pad > 0 {
            let v = self.read_bits(pad)?;
            if v != 0 {
                return Err(ImgError::malformed(
                    "non-zero JXL byte-alignment padding",
                    Some(self.byte_offset() as u64),
                ));
            }
        }
        Ok(())
    }

    /// Return the remaining byte-aligned slice (caller must have called `zero_pad_to_byte`).
    pub(super) fn remaining_aligned_bytes(&self) -> &'a [u8] {
        &self.data[self.byte_offset()..]
    }
}

/// LSB-first bit writer for encoding ISO/IEC 18181-1 codestreams.
pub(super) struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    pub(super) fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        let mask = if n == 32 { u64::MAX } else { (1u64 << n) - 1 };
        self.buf |= (u64::from(val) & mask) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            let bytes = (self.buf as u32).to_le_bytes();
            self.out.extend_from_slice(&bytes);
            self.buf >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    pub(super) fn write_bool(&mut self, v: bool) {
        self.write_bits(u32::from(v), 1);
    }

    /// Write `U32` using the first matching `(offset, extra_bits)` selector.
    pub(super) fn write_u32(&mut self, val: u32, dist: [(u32, u32); 4]) -> ImgResult<()> {
        for (sel, &(off, nb)) in dist.iter().enumerate() {
            if val >= off {
                let d = val - off;
                let fits = if nb == 0 {
                    d == 0
                } else if nb >= 32 {
                    true
                } else {
                    d < (1u32 << nb)
                };
                if fits {
                    self.write_bits(sel as u32, 2);
                    self.write_bits(d, nb);
                    return Ok(());
                }
            }
        }
        Err(ImgError::malformed("JXL U32 value out of range", None))
    }

    pub(super) fn write_enum(&mut self, val: u32) -> ImgResult<()> {
        self.write_u32(val, [(0, 0), (1, 0), (2, 4), (18, 6)])
    }

    pub(super) fn write_u64_zero(&mut self) {
        self.write_bits(0, 2);
    }

    /// ISO/IEC 18181-1 §B.2.4 `U64()` encoder.
    pub(super) fn write_u64(&mut self, mut val: u64) {
        if val == 0 {
            self.write_bits(0, 2);
        } else if val <= 16 {
            self.write_bits(1, 2);
            self.write_bits((val - 1) as u32, 4);
        } else if val <= 272 {
            self.write_bits(2, 2);
            self.write_bits((val - 17) as u32, 8);
        } else {
            self.write_bits(3, 2);
            self.write_bits((val & 0xFFF) as u32, 12);
            val >>= 12;
            let mut shift = 12u32;
            while val > 0 {
                self.write_bool(true);
                if shift == 60 {
                    self.write_bits((val & 0xF) as u32, 4);
                    return;
                }
                self.write_bits((val & 0xFF) as u32, 8);
                val >>= 8;
                shift += 8;
            }
            self.write_bool(false);
        }
    }

    pub(super) fn zero_pad_to_byte(&mut self) {
        while self.bits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.out.push(self.buf as u8);
            self.buf = 0;
            self.bits = 0;
        }
    }

    pub(super) fn write_aligned_bytes(&mut self, bytes: &[u8]) {
        self.zero_pad_to_byte();
        self.out.extend_from_slice(bytes);
    }

    pub(super) fn into_bytes(mut self) -> Vec<u8> {
        self.zero_pad_to_byte();
        self.out
    }
}
