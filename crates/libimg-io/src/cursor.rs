use std::collections::HashSet;

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

/// Bounds-checked slice reader with accurate stream offsets and zero panics on truncated inputs.
#[derive(Debug, Clone, Copy)]
pub struct SafeCursor<'a> {
    data: &'a [u8],
    pos: usize,
    base_offset: u64,
}

impl<'a> SafeCursor<'a> {
    /// Construct a cursor starting at byte `0` of `data`.
    #[inline]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            base_offset: 0,
        }
    }

    /// Construct a cursor whose local index `0` maps to `base_offset` in the outer container.
    #[inline]
    pub const fn with_base_offset(data: &'a [u8], base_offset: u64) -> Self {
        Self {
            data,
            pos: 0,
            base_offset,
        }
    }

    #[inline]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn stream_offset(&self) -> u64 {
        self.base_offset.saturating_add(self.pos as u64)
    }

    #[inline]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    #[inline]
    pub const fn as_slice(&self) -> &'a [u8] {
        self.data
    }

    #[inline]
    pub fn remaining_slice(&self) -> &'a [u8] {
        self.data.get(self.pos..).unwrap_or(&[])
    }

    /// Seek to an absolute cursor position `pos <= data.len()`.
    pub fn seek(&mut self, pos: usize) -> ImgResult<()> {
        if pos > self.data.len() {
            return Err(ImgError::malformed_bounds(
                "cursor seek past end of buffer",
                Some(self.base_offset.saturating_add(pos as u64)),
                self.data.len() as u64,
                pos as u64,
            ));
        }
        self.pos = pos;
        Ok(())
    }

    /// Advance the cursor by `len` bytes without allocating.
    pub fn skip(&mut self, len: usize) -> ImgResult<()> {
        let _ = self.read_bytes(len)?;
        Ok(())
    }

    /// Slice out a child [`SafeCursor`] of `len` bytes and advance `self` past it.
    pub fn sub_cursor(&mut self, len: usize) -> ImgResult<SafeCursor<'a>> {
        let child_offset = self.stream_offset();
        let slice = self.read_bytes(len)?;
        Ok(SafeCursor::with_base_offset(slice, child_offset))
    }

    /// Peek `len` bytes at the current position without advancing `pos`.
    pub fn peek_bytes(&self, len: usize) -> ImgResult<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            ImgError::overflow("cursor_peek_bytes", Some(self.pos as u64), Some(len as u64))
        })?;
        self.data.get(self.pos..end).ok_or_else(|| {
            ImgError::malformed_bounds(
                format!(
                    "truncated buffer: needed {len} bytes, {} remaining",
                    self.remaining()
                ),
                Some(self.stream_offset()),
                len as u64,
                self.remaining() as u64,
            )
        })
    }

    /// Read `len` bytes and advance `pos`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn read_bytes(&mut self, len: usize) -> ImgResult<&'a [u8]> {
        let slice = self.peek_bytes(len)?;
        self.pos += len;
        Ok(slice)
    }

    /// Read a fixed `[u8; N]` array and advance `pos`.
    pub fn read_array<const N: usize>(&mut self) -> ImgResult<[u8; N]> {
        let slice = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    /// Read `len` bytes at an arbitrary local offset without moving `pos`.
    pub fn read_slice_at(&self, offset: usize, len: usize) -> ImgResult<&'a [u8]> {
        let end = offset.checked_add(len).ok_or_else(|| {
            ImgError::overflow(
                "cursor_read_slice_at",
                Some(offset as u64),
                Some(len as u64),
            )
        })?;
        self.data.get(offset..end).ok_or_else(|| {
            ImgError::malformed_bounds(
                format!(
                    "out-of-bounds cursor slice at local offset {offset} (len {len}, total {})",
                    self.data.len()
                ),
                Some(self.base_offset.saturating_add(offset as u64)),
                self.data.len() as u64,
                end as u64,
            )
        })
    }

    pub fn read_u8(&mut self) -> ImgResult<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    pub fn read_i8(&mut self) -> ImgResult<i8> {
        Ok(i8::from_be_bytes(self.read_array::<1>()?))
    }

    pub fn read_u16_be(&mut self) -> ImgResult<u16> {
        Ok(u16::from_be_bytes(self.read_array::<2>()?))
    }

    pub fn read_u16_le(&mut self) -> ImgResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    pub fn read_i16_be(&mut self) -> ImgResult<i16> {
        Ok(i16::from_be_bytes(self.read_array::<2>()?))
    }

    pub fn read_i16_le(&mut self) -> ImgResult<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }

    pub fn read_u32_be(&mut self) -> ImgResult<u32> {
        Ok(u32::from_be_bytes(self.read_array::<4>()?))
    }

    pub fn read_u32_le(&mut self) -> ImgResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_i32_be(&mut self) -> ImgResult<i32> {
        Ok(i32::from_be_bytes(self.read_array::<4>()?))
    }

    pub fn read_i32_le(&mut self) -> ImgResult<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_u64_be(&mut self) -> ImgResult<u64> {
        Ok(u64::from_be_bytes(self.read_array::<8>()?))
    }

    pub fn read_u64_le(&mut self) -> ImgResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    pub fn read_i64_be(&mut self) -> ImgResult<i64> {
        Ok(i64::from_be_bytes(self.read_array::<8>()?))
    }

    pub fn read_i64_le(&mut self) -> ImgResult<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    pub fn read_f32_be(&mut self) -> ImgResult<f32> {
        Ok(f32::from_be_bytes(self.read_array::<4>()?))
    }

    pub fn read_f32_le(&mut self) -> ImgResult<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_f64_be(&mut self) -> ImgResult<f64> {
        Ok(f64::from_be_bytes(self.read_array::<8>()?))
    }

    pub fn read_f64_le(&mut self) -> ImgResult<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }
}

/// Inline offset slots checked before spilling to a heap-allocated [`HashSet`].
const INLINE_VISITED_CAP: usize = 8;

/// Hard cap on initial hash-set preallocation so untrusted configs never cause OOM on construction.
const INITIAL_VISITED_CAP: usize = 64;

/// Cycle-proof and depth/step-bounded traversal guard for TIFF/DNG IFDs, ISOBMFF boxes, and
/// container chunk tables.
///
/// Guarantees fail-closed rejection on cyclic pointers, excessive nesting depth, or oversized
/// node chains in microseconds and bounded memory (`< 64 KiB` under default [`ResourceBudget`]).
#[derive(Debug, Clone)]
pub struct CycleGuard {
    inline: [u64; INLINE_VISITED_CAP],
    inline_len: usize,
    overflow: Option<HashSet<u64>>,
    steps: u64,
    max_steps: u64,
    depth: u32,
    max_depth: u32,
}

impl CycleGuard {
    /// Construct a [`CycleGuard`] with explicit `max_steps` and `max_depth` limits.
    pub fn new(max_steps: u32, max_depth: u32) -> Self {
        Self {
            inline: [0; INLINE_VISITED_CAP],
            inline_len: 0,
            overflow: None,
            steps: 0,
            max_steps: u64::from(max_steps),
            depth: 0,
            max_depth,
        }
    }

    /// Construct a [`CycleGuard`] derived from [`ResourceBudget`].
    pub fn from_budget(budget: &ResourceBudget) -> Self {
        Self::new(budget.max_ifd_entries, budget.max_recursion_depth)
    }

    /// Visit a container node at `offset` in a flat chain (does not increase nesting depth).
    pub fn visit_offset(&mut self, offset: u64) -> ImgResult<()> {
        self.record_visit(offset, self.depth)
    }

    /// Enter a nested container/SubIFD/ISOBMFF box at `offset`, increasing recursion depth by 1.
    pub fn enter(&mut self, offset: u64) -> ImgResult<()> {
        let next_depth = self.depth.checked_add(1).ok_or_else(|| {
            ImgError::overflow("cycle_guard_depth", Some(u64::from(self.depth)), Some(1))
        })?;
        if next_depth > self.max_depth {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::RecursionDepth,
                u64::from(self.max_depth),
                u64::from(next_depth),
                offset,
                "container recursion depth exceeded",
            ));
        }
        self.record_visit(offset, next_depth)?;
        self.depth = next_depth;
        Ok(())
    }

    /// Leave the current nested container/box level (saturating at `0`).
    pub fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    /// Validate a container box/chunk `[offset, offset + size)` with minimum `header_bytes`,
    /// entering its offset and verifying no `u64` size/offset overflow.
    pub fn enter_box(&mut self, offset: u64, size: u64, header_bytes: u64) -> ImgResult<u64> {
        if size < header_bytes {
            return Err(ImgError::malformed_bounds(
                "container box smaller than header",
                Some(offset),
                header_bytes,
                size,
            ));
        }
        let end = offset
            .checked_add(size)
            .ok_or_else(|| ImgError::overflow("box_end_offset", Some(offset), Some(size)))?;
        self.enter(offset)?;
        Ok(end)
    }

    fn record_visit(&mut self, offset: u64, effective_depth: u32) -> ImgResult<()> {
        let seen = match &self.overflow {
            Some(set) => set.contains(&offset),
            None => self.inline[..self.inline_len].contains(&offset),
        };
        if seen {
            return Err(ImgError::CycleDetected {
                offset,
                step: self.steps,
                depth: effective_depth,
                limit: Some(self.max_steps),
            });
        }
        let next_step = self.steps.saturating_add(1);
        if next_step > self.max_steps {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::IfdEntries,
                self.max_steps,
                next_step,
                offset,
                "container entry/step limit exceeded",
            ));
        }
        if let Some(set) = &mut self.overflow {
            set.insert(offset);
        } else if self.inline_len < INLINE_VISITED_CAP {
            self.inline[self.inline_len] = offset;
            self.inline_len += 1;
        } else {
            let cap = usize::try_from(self.max_steps)
                .unwrap_or(INITIAL_VISITED_CAP)
                .clamp(INLINE_VISITED_CAP + 1, INITIAL_VISITED_CAP);
            let mut set = HashSet::with_capacity(cap);
            set.extend(self.inline);
            set.insert(offset);
            self.overflow = Some(set);
        }
        self.steps = next_step;
        Ok(())
    }

    #[inline]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    #[inline]
    pub fn depth(&self) -> u32 {
        self.depth
    }

    #[inline]
    pub fn visited_count(&self) -> usize {
        self.overflow.as_ref().map_or(self.inline_len, HashSet::len)
    }
}
