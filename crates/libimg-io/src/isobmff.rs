//! Clean-room, zero-external-dependency ISO Base Media File Format (ISOBMFF,
//! ISO/IEC 14496-12) and HEIF/MIAF `meta` item container parser (ISO/IEC 23008-12).
//!
//! Shared by `libimg-codec` (AVIF/`avis`, `unci`, future HEIC/JXL-ISOBMFF) and
//! `libimg-raw` (ISOBMFF-wrapped camera RAW frontends). Codec-specific `ipco`
//! properties (such as `av1C`, `cmpd`, `uncC`, `cmpC`) are preserved verbatim as
//! [`ItemProperty::Other`] so this module stays strictly container-level.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};

use crate::{ByteSource, CycleGuard, SafeCursor};

/// Hard upper bound on ISOBMFF box nesting depth and `iref` reference-chain depth
/// enforced by [`guard_from_budget`], [`BoxIter`], [`parse_container`], and
/// [`parse_meta_box`], even when a caller supplies a larger
/// [`ResourceBudget::max_recursion_depth`].
pub const MAX_ISOBMFF_DEPTH: u32 = 32;

/// Maximum directed edge count accepted by [`check_iref_acyclic`] so compact
/// `u16` adjacency indices cannot overflow or truncate.
pub const MAX_IREF_EDGES: usize = u16::MAX as usize;

/// Minimum assembled multi-extent item size before checking decompression ratio.
const RATIO_CHECK_MIN_BYTES: u64 = 64 * 1024;

/// Maximum trailing bytes inspected in [`ftyp_brand_slice`] when sniffing brands.
const FTYP_SNIFF_MAX_BYTES: usize = 512;

/// Construct a [`CycleGuard`] for ISOBMFF traversal with depth clamped to
/// `budget.max_recursion_depth.min(MAX_ISOBMFF_DEPTH)`.
#[inline]
pub fn guard_from_budget(budget: &ResourceBudget) -> CycleGuard {
    CycleGuard::new(
        budget.max_ifd_entries,
        budget.max_recursion_depth.min(MAX_ISOBMFF_DEPTH),
    )
}

/// Checked accumulation against [`ResourceBudget::max_ifd_entries`].
#[inline]
pub fn add_entry_count(total: &mut u32, delta: u32, budget: &ResourceBudget) -> ImgResult<()> {
    *total = total.checked_add(delta).ok_or_else(|| {
        ImgError::budget_exceeded(
            BudgetKind::IfdEntries,
            u64::from(budget.max_ifd_entries),
            u64::from(u32::MAX),
        )
    })?;
    budget.check_ifd_entries(*total)
}

/// Parsed ISOBMFF box header and borrowed payload slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxHeader<'a> {
    /// Absolute stream offset of the box header.
    pub offset: u64,
    /// 4-byte box type code.
    pub fourcc: [u8; 4],
    /// Borrowed box payload immediately following the 8- or 16-byte header.
    pub body: &'a [u8],
    /// Absolute stream offset of the first byte of `body`.
    pub body_offset: u64,
    /// Header length in bytes (`8` for standard/to-EOF, `16` for 64-bit `largesize`).
    pub header_bytes: u64,
    /// Total box size in bytes (`header_bytes + body.len()`).
    pub size: u64,
    /// `true` when the wire `size32` field was `0` (extends to end of enclosing slice).
    pub extends_to_eof: bool,
}

impl<'a> BoxHeader<'a> {
    /// Open a [`SafeCursor`] over `self.body` anchored at `self.body_offset`.
    #[inline]
    pub fn cursor(&self) -> SafeCursor<'a> {
        SafeCursor::with_base_offset(self.body, self.body_offset)
    }
}

/// Positional ISOBMFF box header read from a [`ByteSource`] without reading its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxSpan {
    /// Absolute stream offset of the box header.
    pub offset: u64,
    /// 4-byte box type code.
    pub fourcc: [u8; 4],
    /// Absolute stream offset of the first payload byte.
    pub body_offset: u64,
    /// Header length in bytes (`8` for standard/to-EOF, `16` for 64-bit `largesize`).
    pub header_bytes: u64,
    /// Payload length in bytes (`None` only when `extends_to_eof` and `end_limit` is unknown).
    pub body_len: Option<u64>,
    /// `true` when the wire `size32` field was `0` (extends to end of container).
    pub extends_to_eof: bool,
}

impl BoxSpan {
    /// Exclusive end offset of this box when its length is known.
    #[inline]
    pub const fn end_offset(&self) -> Option<u64> {
        match self.body_len {
            Some(len) => self.body_offset.checked_add(len),
            None => None,
        }
    }
}

/// Read an 8- or 16-byte ISOBMFF box header at `offset` from `source` without
/// buffering the box payload, enabling seek-efficient scanning of large `mdat`
/// or preview boxes.
///
/// When `end_limit` is `Some(limit)`, both the header and declared box end are
/// strictly checked against `limit`. When `end_limit` is `None` (e.g. a
/// possibly-incomplete prefix), `size32 == 0` yields `body_len = None`.
pub fn read_box_span_at<S: ByteSource + ?Sized>(
    source: &S,
    offset: u64,
    end_limit: Option<u64>,
) -> ImgResult<BoxSpan> {
    let hdr8_end = offset
        .checked_add(8)
        .ok_or_else(|| ImgError::overflow("isobmff_box_header_end", Some(offset), Some(8)))?;
    if let Some(limit) = end_limit
        && hdr8_end > limit
    {
        return Err(ImgError::malformed_bounds(
            "truncated ISOBMFF box header",
            Some(offset),
            8,
            limit.saturating_sub(offset),
        ));
    }
    let mut hdr = [0u8; 8];
    source.read_exact_at(offset, &mut hdr)?;
    let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let fourcc = [hdr[4], hdr[5], hdr[6], hdr[7]];

    let (header_bytes, body_len, extends_to_eof) = if size32 == 1 {
        let hdr16_end = offset
            .checked_add(16)
            .ok_or_else(|| ImgError::overflow("isobmff_box_header_end", Some(offset), Some(16)))?;
        if let Some(limit) = end_limit
            && hdr16_end > limit
        {
            return Err(ImgError::malformed_bounds(
                "truncated ISOBMFF 64-bit largesize header",
                Some(offset),
                16,
                limit.saturating_sub(offset),
            ));
        }
        let mut ext = [0u8; 8];
        source.read_exact_at(hdr8_end, &mut ext)?;
        let large = u64::from_be_bytes(ext);
        if large < 16 {
            return Err(ImgError::malformed_bounds(
                "container box smaller than header",
                Some(offset),
                16,
                large,
            ));
        }
        let end = offset
            .checked_add(large)
            .ok_or_else(|| ImgError::overflow("box_end_offset", Some(offset), Some(large)))?;
        if let Some(limit) = end_limit
            && end > limit
        {
            return Err(ImgError::malformed_bounds(
                "ISOBMFF box extends past enclosing bound",
                Some(offset),
                limit.saturating_sub(offset),
                large,
            ));
        }
        (16u64, Some(large - 16), false)
    } else if size32 == 0 {
        let len = end_limit.map(|limit| limit - hdr8_end);
        (8u64, len, true)
    } else {
        let size = u64::from(size32);
        if size < 8 {
            return Err(ImgError::malformed_bounds(
                "container box smaller than header",
                Some(offset),
                8,
                size,
            ));
        }
        let end = offset
            .checked_add(size)
            .ok_or_else(|| ImgError::overflow("box_end_offset", Some(offset), Some(size)))?;
        if let Some(limit) = end_limit
            && end > limit
        {
            return Err(ImgError::malformed_bounds(
                "ISOBMFF box extends past enclosing bound",
                Some(offset),
                limit.saturating_sub(offset),
                size,
            ));
        }
        (8u64, Some(size - 8), false)
    };

    Ok(BoxSpan {
        offset,
        fourcc,
        body_offset: offset + header_bytes,
        header_bytes,
        body_len,
        extends_to_eof,
    })
}

/// Parsed 4-byte ISOBMFF `FullBox` `version` (8-bit) and `flags` (24-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FullBoxHeader {
    pub version: u8,
    pub flags: u32,
}

/// Read a 4-byte ISOBMFF `FullBox` header (`version` + 24-bit big-endian `flags`).
#[inline]
pub fn read_full_box(cur: &mut SafeCursor<'_>) -> ImgResult<FullBoxHeader> {
    let version = cur.read_u8()?;
    let f = cur.read_array::<3>()?;
    Ok(FullBoxHeader {
        version,
        flags: (u32::from(f[0]) << 16) | (u32::from(f[1]) << 8) | u32::from(f[2]),
    })
}

/// Read and enter the next ISOBMFF box from `cur`, validating `size == 0`
/// (to-EOF), `size == 1` (64-bit `largesize >= 16`), `size >= 8`, offset/size
/// overflow, payload bounds, and `guard` depth/step/cycle limits.
///
/// On `Ok`, the caller **must** invoke `guard.leave()` when finished with the
/// box (prefer [`for_each_box`] to guarantee balanced `leave()` calls). On
/// `Err`, `guard` depth is left unchanged.
pub fn next_box<'a>(cur: &mut SafeCursor<'a>, guard: &mut CycleGuard) -> ImgResult<BoxHeader<'a>> {
    let offset = cur.stream_offset();
    let size32 = cur.read_u32_be()?;
    let fourcc = cur.read_array::<4>()?;
    let (box_size, header_bytes, extends_to_eof) = if size32 == 1 {
        (cur.read_u64_be()?, 16u64, false)
    } else if size32 == 0 {
        let rem = (cur.remaining() as u64)
            .checked_add(8)
            .ok_or_else(|| ImgError::overflow("isobmff_eof_box_size", None, None))?;
        (rem, 8u64, true)
    } else {
        (u64::from(size32), 8u64, false)
    };
    let _end = guard.enter_box(offset, box_size, header_bytes)?;
    if guard.depth() > MAX_ISOBMFF_DEPTH {
        let depth = guard.depth();
        guard.leave();
        return Err(ImgError::budget_exceeded_at(
            BudgetKind::RecursionDepth,
            u64::from(MAX_ISOBMFF_DEPTH),
            u64::from(depth),
            offset,
            "ISOBMFF box nesting depth exceeded",
        ));
    }
    let body_u64 = box_size - header_bytes;
    let body_len = match usize::try_from(body_u64) {
        Ok(n) => n,
        Err(_) => {
            guard.leave();
            return Err(ImgError::overflow(
                "isobmff_box_body_usize",
                Some(body_u64),
                None,
            ));
        }
    };
    let body_offset = cur.stream_offset();
    let body = match cur.read_bytes(body_len) {
        Ok(b) => b,
        Err(e) => {
            guard.leave();
            return Err(e);
        }
    };
    Ok(BoxHeader {
        offset,
        fourcc,
        body,
        body_offset,
        header_bytes,
        size: box_size,
        extends_to_eof,
    })
}

/// Iterate every sibling ISOBMFF box in `body` (anchored at `base_offset`),
/// invoking `visit` while `guard` is entered for that box and always calling
/// `guard.leave()` before returning or advancing.
pub fn for_each_box<'a, F>(
    body: &'a [u8],
    base_offset: u64,
    guard: &mut CycleGuard,
    mut visit: F,
) -> ImgResult<()>
where
    F: FnMut(BoxHeader<'a>, &mut CycleGuard) -> ImgResult<()>,
{
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = visit(bx, guard);
        guard.leave();
        res?;
    }
    Ok(())
}

/// Zero-allocation, depth- and per-level-count-bounded iterator over sibling ISOBMFF boxes.
///
/// Use [`BoxIter::children`] (or [`BoxIter::children_after`]) to descend into a
/// container box while enforcing `max_depth <= MAX_ISOBMFF_DEPTH`. Because
/// `remaining_boxes` is tracked per iterator level, use [`for_each_box`] with a
/// shared [`CycleGuard`] when a single global box-count cap across nested
/// containers is required.
#[derive(Debug, Clone)]
pub struct BoxIter<'a> {
    cur: SafeCursor<'a>,
    depth: u32,
    max_depth: u32,
    max_boxes: u32,
    remaining_boxes: u32,
    done: bool,
}

impl<'a> BoxIter<'a> {
    /// Create a top-level iterator bounded by `budget` (depth clamped to
    /// [`MAX_ISOBMFF_DEPTH`]).
    #[inline]
    pub fn new(src: &'a [u8], budget: &ResourceBudget) -> Self {
        Self::with_limits(src, 0, budget.max_ifd_entries, budget.max_recursion_depth)
    }

    /// Create a top-level iterator anchored at `base_offset` with explicit
    /// `max_boxes` and `max_depth` (clamped to [`MAX_ISOBMFF_DEPTH`]).
    #[inline]
    pub fn with_limits(src: &'a [u8], base_offset: u64, max_boxes: u32, max_depth: u32) -> Self {
        Self {
            cur: SafeCursor::with_base_offset(src, base_offset),
            depth: 1,
            max_depth: max_depth.min(MAX_ISOBMFF_DEPTH),
            max_boxes,
            remaining_boxes: max_boxes,
            done: false,
        }
    }

    /// Current 1-based nesting depth of boxes yielded by this iterator.
    #[inline]
    pub const fn depth(&self) -> u32 {
        self.depth
    }

    /// Descend into the child boxes of `parent`, failing with
    /// [`ImgError::BudgetExceeded`] if `self.depth + 1 > self.max_depth`.
    #[inline]
    pub fn children(&self, parent: &BoxHeader<'a>) -> ImgResult<Self> {
        self.children_after(parent, 0)
    }

    /// Descend into the child boxes of `parent` after skipping `skip_bytes`
    /// (for example `4` bytes for a `FullBox` header or `16` for a `uuid` box).
    pub fn children_after(&self, parent: &BoxHeader<'a>, skip_bytes: usize) -> ImgResult<Self> {
        let next_depth = self.depth.saturating_add(1);
        if next_depth > self.max_depth {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::RecursionDepth,
                u64::from(self.max_depth),
                u64::from(next_depth),
                parent.offset,
                "ISOBMFF box nesting depth exceeded",
            ));
        }
        let Some(sub) = parent.body.get(skip_bytes..) else {
            return Err(ImgError::malformed_bounds(
                "ISOBMFF container header exceeds box payload",
                Some(parent.body_offset),
                skip_bytes as u64,
                parent.body.len() as u64,
            ));
        };
        let sub_offset = parent
            .body_offset
            .checked_add(skip_bytes as u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "isobmff_child_offset",
                    Some(parent.body_offset),
                    Some(skip_bytes as u64),
                )
            })?;
        Ok(Self {
            cur: SafeCursor::with_base_offset(sub, sub_offset),
            depth: next_depth,
            max_depth: self.max_depth,
            max_boxes: self.max_boxes,
            remaining_boxes: self.remaining_boxes,
            done: false,
        })
    }

    fn read_next(&mut self) -> ImgResult<BoxHeader<'a>> {
        let offset = self.cur.stream_offset();
        if self.depth > self.max_depth {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::RecursionDepth,
                u64::from(self.max_depth),
                u64::from(self.depth),
                offset,
                "ISOBMFF box nesting depth exceeded",
            ));
        }
        if self.remaining_boxes == 0 {
            let limit = u64::from(self.max_boxes);
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::IfdEntries,
                limit,
                limit.saturating_add(1),
                offset,
                "ISOBMFF box count limit exceeded",
            ));
        }
        self.remaining_boxes -= 1;
        let size32 = self.cur.read_u32_be()?;
        let fourcc = self.cur.read_array::<4>()?;
        let (box_size, header_bytes, extends_to_eof) = if size32 == 1 {
            (self.cur.read_u64_be()?, 16u64, false)
        } else if size32 == 0 {
            let rem = (self.cur.remaining() as u64)
                .checked_add(8)
                .ok_or_else(|| ImgError::overflow("isobmff_eof_box_size", None, None))?;
            (rem, 8u64, true)
        } else {
            (u64::from(size32), 8u64, false)
        };
        if box_size < header_bytes {
            return Err(ImgError::malformed_bounds(
                "container box smaller than header",
                Some(offset),
                header_bytes,
                box_size,
            ));
        }
        let _end = offset
            .checked_add(box_size)
            .ok_or_else(|| ImgError::overflow("box_end_offset", Some(offset), Some(box_size)))?;
        let body_u64 = box_size - header_bytes;
        let body_len = usize::try_from(body_u64)
            .map_err(|_| ImgError::overflow("isobmff_box_body_usize", Some(body_u64), None))?;
        let body_offset = self.cur.stream_offset();
        let body = self.cur.read_bytes(body_len)?;
        Ok(BoxHeader {
            offset,
            fourcc,
            body,
            body_offset,
            header_bytes,
            size: box_size,
            extends_to_eof,
        })
    }
}

impl<'a> Iterator for BoxIter<'a> {
    type Item = ImgResult<BoxHeader<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.cur.is_empty() {
            return None;
        }
        match self.read_next() {
            Ok(bx) => Some(Ok(bx)),
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

/// Parsed ISOBMFF `ftyp` (File Type) box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FtypBox<'a> {
    pub major_brand: [u8; 4],
    pub minor_version: u32,
    pub compatible_brands: &'a [[u8; 4]],
}

impl FtypBox<'_> {
    /// Return `true` when `brand` matches `major_brand` or any entry in `compatible_brands`.
    #[inline]
    pub fn has_brand(&self, brand: &[u8; 4]) -> bool {
        &self.major_brand == brand || self.compatible_brands.contains(brand)
    }
}

/// Parse an ISOBMFF `ftyp` box payload (`major_brand`, `minor_version`, and
/// zero or more 4-byte `compatible_brands`).
pub fn parse_ftyp<'a>(body: &'a [u8], box_offset: u64) -> ImgResult<FtypBox<'a>> {
    if body.len() < 4 {
        return Err(ImgError::malformed("truncated ftyp box", Some(box_offset)));
    }
    let major_brand = [body[0], body[1], body[2], body[3]];
    let minor_version = if body.len() >= 8 {
        u32::from_be_bytes([body[4], body[5], body[6], body[7]])
    } else {
        0
    };
    let compatible_brands = body.get(8..).unwrap_or(&[]).as_chunks::<4>().0;
    Ok(FtypBox {
        major_brand,
        minor_version,
        compatible_brands,
    })
}

/// Fast, bounded `ftyp` brand sniffer returning `(major_brand, compatible_bytes)`
/// from a possibly truncated leading container prefix (inspecting at most 512 bytes
/// of the `ftyp` payload).
pub fn ftyp_brand_slice(head: &[u8]) -> Option<(&[u8], &[u8])> {
    if head.len() < 12 || &head[4..8] != b"ftyp" {
        return None;
    }
    let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let (brand_off, ftyp_end) = if size32 == 1 {
        if head.len() < 20 {
            return None;
        }
        let large = u64::from_be_bytes([
            head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
        ]);
        if large < 20 {
            return None;
        }
        (16usize, usize::try_from(large).unwrap_or(head.len()))
    } else if size32 == 0 {
        (8usize, head.len())
    } else if size32 < 12 {
        return None;
    } else {
        (8usize, size32 as usize)
    };
    let end = ftyp_end
        .min(head.len())
        .min(brand_off.saturating_add(FTYP_SNIFF_MAX_BYTES));
    let major = head.get(brand_off..brand_off + 4)?;
    let compat = head.get(brand_off + 8..end).unwrap_or(&[]);
    Some((major, compat))
}

/// Parse an ISOBMFF `hdlr` (Handler Reference) `FullBox` and return its 4-byte `handler_type`.
pub fn parse_hdlr(body: &[u8], body_offset: u64) -> ImgResult<[u8; 4]> {
    let mut cur = SafeCursor::with_base_offset(body, body_offset);
    let _fb = read_full_box(&mut cur)?;
    let _pre_defined = cur.read_u32_be()?;
    cur.read_array::<4>()
}

/// CICP/NCLX color signaling parsed from an ISOBMFF `colr` (`nclx`) box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NclxColor {
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub full_range: bool,
}

/// Parsed ISOBMFF `colr` (Colour Information) box payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColrBox<'a> {
    Nclx(NclxColor),
    Icc(&'a [u8]),
    Other([u8; 4]),
}

/// Parse an ISOBMFF `colr` box payload, charging `prof`/`rICC` profile bytes
/// against `metadata_bytes` and `budget.max_metadata_bytes`.
pub fn parse_colr<'a>(
    body: &'a [u8],
    body_offset: u64,
    metadata_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<ColrBox<'a>> {
    let mut cur = SafeCursor::with_base_offset(body, body_offset);
    let kind = cur.read_array::<4>()?;
    match &kind {
        b"nclx" => {
            let primaries = cur.read_u16_be()?;
            let transfer = cur.read_u16_be()?;
            let matrix = cur.read_u16_be()?;
            let flags = cur.read_u8()?;
            Ok(ColrBox::Nclx(NclxColor {
                primaries,
                transfer,
                matrix,
                full_range: (flags & 0x80) != 0,
            }))
        }
        b"prof" | b"rICC" => {
            let icc = &body[4..];
            *metadata_bytes = metadata_bytes.saturating_add(icc.len() as u64);
            budget.check_metadata_bytes(*metadata_bytes)?;
            Ok(ColrBox::Icc(icc))
        }
        _ => Ok(ColrBox::Other(kind)),
    }
}

/// Parse an `ispe` (Image Spatial Extents) `FullBox`, rejecting zero dimensions
/// and enforcing [`ResourceBudget::check_dimensions`].
pub fn parse_ispe(
    body: &[u8],
    box_offset: u64,
    body_offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32)> {
    let mut cur = SafeCursor::with_base_offset(body, body_offset);
    let _fb = read_full_box(&mut cur)?;
    let width = cur.read_u32_be()?;
    let height = cur.read_u32_be()?;
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "ISOBMFF ispe has zero dimension",
            Some(box_offset),
        ));
    }
    budget.check_dimensions(width, height)?;
    Ok((width, height))
}

/// Parse a `pixi` (Pixel Information) `FullBox`, returning the per-channel
/// `bits_per_channel` slice.
pub fn parse_pixi(body: &[u8], body_offset: u64) -> ImgResult<&[u8]> {
    let mut cur = SafeCursor::with_base_offset(body, body_offset);
    let _fb = read_full_box(&mut cur)?;
    let n = usize::from(cur.read_u8()?);
    cur.read_bytes(n)
}

/// Parse a `FullBox` carrying a NUL-terminated UTF-8 URN (such as `auxC` or `auxi`),
/// charging the post-header payload against `metadata_bytes` and `budget`.
pub fn parse_urn_full_box<'a>(
    body: &'a [u8],
    box_offset: u64,
    label: &str,
    metadata_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<&'a str> {
    if body.len() < 4 {
        return Err(ImgError::malformed(
            format!("truncated ISOBMFF {label} box"),
            Some(box_offset),
        ));
    }
    let rest = &body[4..];
    *metadata_bytes = metadata_bytes.saturating_add(rest.len() as u64);
    budget.check_metadata_bytes(*metadata_bytes)?;
    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    std::str::from_utf8(&rest[..nul]).map_err(|_| {
        ImgError::malformed(
            format!("invalid UTF-8 in ISOBMFF {label} URN"),
            Some(box_offset),
        )
    })
}

/// Single resolved `iloc` byte extent (`base_offset + extent_offset`, `extent_length`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItemExtent {
    pub offset: u64,
    pub length: u64,
}

/// Parsed `iloc` entry describing where an item's bytes reside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItemLocation {
    /// `0` = file offset, `1` = `idat` offset, `2` = item offset (unsupported).
    pub construction_method: u8,
    pub extents: Vec<ItemExtent>,
}

/// Parsed `ipco` item property (1-indexed via [`PropAssoc::index`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemProperty<'a> {
    Ispe {
        width: u32,
        height: u32,
    },
    ColrNclx(NclxColor),
    ColrIcc(&'a [u8]),
    ColrOther([u8; 4]),
    AuxC(&'a str),
    Pixi(&'a [u8]),
    Irot(u8),
    Imir(u8),
    /// Codec-specific or unrecognized property box preserved verbatim for frontends.
    Other {
        fourcc: [u8; 4],
        offset: u64,
        body: &'a [u8],
    },
}

/// Single `ipma` item-to-property association (`index >= 1` into `ipco`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropAssoc {
    pub essential: bool,
    pub index: u16,
}

/// Parsed ISOBMFF `meta` box (`hdlr`, `pitm`, `idat`, `iinf`/`infe`, `iloc`,
/// `iprp`/`ipco`/`ipma`, and `iref`).
#[derive(Debug, Clone, Default)]
pub struct IsobmffMeta<'a> {
    pub version: u8,
    pub flags: u32,
    pub handler_type: Option<[u8; 4]>,
    pub primary_item_id: Option<u32>,
    pub idat: Option<&'a [u8]>,
    pub item_types: BTreeMap<u32, [u8; 4]>,
    pub locations: BTreeMap<u32, ItemLocation>,
    pub properties: Vec<ItemProperty<'a>>,
    pub associations: BTreeMap<u32, Vec<PropAssoc>>,
    pub dimg: BTreeMap<u32, Vec<u32>>,
    pub auxl: Vec<(u32, u32)>,
    pub cdsc: Vec<(u32, u32)>,
    pub prem: HashSet<(u32, u32)>,
    /// Additional `iref` edges `(fourcc, from_id, to_id)` (e.g. `thmb`), checked
    /// independently per `fourcc` for cycles and reference-chain depth by
    /// [`parse_meta_box`].
    pub other_refs: Vec<([u8; 4], u32, u32)>,
    pub metadata_bytes: u64,
    saw_iinf: bool,
    saw_iloc: bool,
    saw_iref: bool,
    total_iinf_items: u32,
    total_iloc_items: u32,
    total_iloc_extents: u32,
    total_ipma_entries: u32,
    total_ipma_assocs: u32,
    total_iref_refs: u32,
}

/// Top-level ISOBMFF container slices parsed by [`parse_container`].
#[derive(Debug, Clone, Default)]
pub struct IsobmffContainer<'a> {
    pub ftyp: Option<FtypBox<'a>>,
    pub meta: Option<IsobmffMeta<'a>>,
    pub moov: Option<(&'a [u8], u64)>,
    pub mdat: Vec<(&'a [u8], u64)>,
}

/// Parse top-level ISOBMFF boxes (`ftyp`, first `meta`, unique `moov`, and
/// `mdat` payload spans) from a complete container slice under `budget`.
pub fn parse_container<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<IsobmffContainer<'a>> {
    let mut guard = guard_from_budget(budget);
    let mut out = IsobmffContainer::default();

    for_each_box(src, 0, &mut guard, |bx, guard| {
        match &bx.fourcc {
            b"ftyp" if out.ftyp.is_none() => {
                out.ftyp = Some(parse_ftyp(bx.body, bx.offset)?);
            }
            b"meta" if out.meta.is_none() => {
                out.meta = Some(parse_meta_box(bx.body, bx.body_offset, budget, guard)?);
            }
            b"moov" => {
                if out.moov.is_some() {
                    return Err(ImgError::malformed(
                        "duplicate top-level moov box in ISOBMFF container",
                        Some(bx.offset),
                    ));
                }
                out.moov = Some((bx.body, bx.body_offset));
            }
            b"mdat" => {
                let next_len = (out.mdat.len() as u64).saturating_add(1);
                let storage = next_len.saturating_mul(std::mem::size_of::<(&[u8], u64)>() as u64);
                budget.check_alloc_bytes(storage)?;
                out.mdat.push((bx.body, bx.body_offset));
            }
            _ => {}
        }
        Ok(())
    })?;

    Ok(out)
}

/// Parse an ISOBMFF `meta` `FullBox` body (version `0`) under `budget` and `guard`.
pub fn parse_meta_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
) -> ImgResult<IsobmffMeta<'a>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let fb = read_full_box(&mut cur)?;
    if fb.version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported ISOBMFF meta version {}", fb.version),
            Some(base_offset),
        ));
    }
    let mut meta = IsobmffMeta {
        version: fb.version,
        flags: fb.flags,
        ..IsobmffMeta::default()
    };
    let max_depth = budget.max_recursion_depth.min(MAX_ISOBMFF_DEPTH);
    let rest_offset = cur.stream_offset();
    let rest = cur.read_bytes(cur.remaining())?;

    for_each_box(rest, rest_offset, guard, |bx, guard| match &bx.fourcc {
        b"meta" => Err(ImgError::CycleDetected {
            offset: bx.offset,
            step: guard.steps(),
            depth: guard.depth(),
            limit: Some(u64::from(max_depth)),
        }),
        b"hdlr" => {
            meta.handler_type = Some(parse_hdlr(bx.body, bx.body_offset)?);
            Ok(())
        }
        b"pitm" => {
            meta.primary_item_id = Some(parse_pitm(bx.body, bx.body_offset)?);
            Ok(())
        }
        b"idat" => {
            meta.idat = Some(bx.body);
            Ok(())
        }
        b"iinf" => parse_iinf(bx.body, bx.body_offset, budget, guard, &mut meta),
        b"iloc" => parse_iloc(bx.body, bx.body_offset, budget, &mut meta),
        b"iprp" => parse_iprp(bx.body, bx.body_offset, budget, guard, &mut meta),
        b"iref" => parse_iref(bx.body, bx.body_offset, budget, guard, &mut meta),
        _ => Ok(()),
    })?;

    Ok(meta)
}

/// Parse a `pitm` (Primary Item) `FullBox` (version `0` or `1`).
pub fn parse_pitm(body: &[u8], base_offset: u64) -> ImgResult<u32> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let fb = read_full_box(&mut cur)?;
    match fb.version {
        0 => Ok(u32::from(cur.read_u16_be()?)),
        1 => cur.read_u32_be(),
        other => Err(ImgError::malformed(
            format!("unsupported ISOBMFF pitm version {other}"),
            Some(base_offset),
        )),
    }
}

fn parse_iinf(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut IsobmffMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iinf {
        return Err(ImgError::malformed(
            "duplicate ISOBMFF iinf box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iinf = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let fb = read_full_box(&mut cur)?;
    let count = if fb.version == 0 {
        u32::from(cur.read_u16_be()?)
    } else {
        cur.read_u32_be()?
    };
    add_entry_count(&mut meta.total_iinf_items, count, budget)?;

    let mut seen = 0u32;
    while !cur.is_empty() && seen < count {
        let bx = next_box(&mut cur, guard)?;
        if &bx.fourcc == b"infe" {
            let mut ic = bx.cursor();
            let res = (|| -> ImgResult<()> {
                let ifb = read_full_box(&mut ic)?;
                if ifb.version == 2 || ifb.version == 3 {
                    let item_id = if ifb.version == 2 {
                        u32::from(ic.read_u16_be()?)
                    } else {
                        ic.read_u32_be()?
                    };
                    let _protection_idx = ic.read_u16_be()?;
                    let item_type = ic.read_array::<4>()?;
                    meta.item_types.insert(item_id, item_type);
                }
                Ok(())
            })();
            guard.leave();
            res?;
            seen += 1;
        } else {
            guard.leave();
        }
    }
    Ok(())
}

#[inline]
fn validate_iloc_field_size(size: u8, offset: u64) -> ImgResult<()> {
    if matches!(size, 0 | 4 | 8) {
        Ok(())
    } else {
        Err(ImgError::malformed(
            format!("invalid ISOBMFF iloc field size {size}"),
            Some(offset),
        ))
    }
}

#[inline]
fn read_sized_be(cur: &mut SafeCursor<'_>, size: u8) -> ImgResult<u64> {
    match size {
        0 => Ok(0),
        4 => Ok(u64::from(cur.read_u32_be()?)),
        8 => cur.read_u64_be(),
        other => Err(ImgError::malformed(
            format!("invalid ISOBMFF iloc field size {other}"),
            Some(cur.stream_offset()),
        )),
    }
}

fn parse_iloc(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    meta: &mut IsobmffMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iloc {
        return Err(ImgError::malformed(
            "duplicate ISOBMFF iloc box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iloc = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let fb = read_full_box(&mut cur)?;
    let s1 = cur.read_u8()?;
    let s2 = cur.read_u8()?;
    let offset_size = s1 >> 4;
    let length_size = s1 & 0x0F;
    let base_offset_size = s2 >> 4;
    let index_size = if fb.version == 1 || fb.version == 2 {
        s2 & 0x0F
    } else {
        0
    };
    let item_count = match fb.version {
        0 | 1 => u32::from(cur.read_u16_be()?),
        2 => cur.read_u32_be()?,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported ISOBMFF iloc version {other}"),
                Some(base_offset),
            ));
        }
    };
    validate_iloc_field_size(offset_size, base_offset.saturating_add(4))?;
    validate_iloc_field_size(length_size, base_offset.saturating_add(4))?;
    validate_iloc_field_size(base_offset_size, base_offset.saturating_add(5))?;
    validate_iloc_field_size(index_size, base_offset.saturating_add(5))?;
    let extent_wire = u64::from(offset_size) + u64::from(length_size) + u64::from(index_size);

    add_entry_count(&mut meta.total_iloc_items, item_count, budget)?;
    for _ in 0..item_count {
        let item_id = if fb.version < 2 {
            u32::from(cur.read_u16_be()?)
        } else {
            cur.read_u32_be()?
        };
        let construction_method = if fb.version == 1 || fb.version == 2 {
            (cur.read_u16_be()? & 0x0F) as u8
        } else {
            0
        };
        let data_ref_idx = cur.read_u16_be()?;
        if data_ref_idx != 0 {
            return Err(ImgError::unsupported(
                format!("ISOBMFF external iloc data_reference_index {data_ref_idx} is unsupported"),
                Some(cur.stream_offset()),
            ));
        }
        let item_base = read_sized_be(&mut cur, base_offset_size)?;
        let ext_count = cur.read_u16_be()?;
        add_entry_count(&mut meta.total_iloc_extents, u32::from(ext_count), budget)?;
        if extent_wire > 0 {
            let needed = u64::from(ext_count) * extent_wire;
            let avail = cur.remaining() as u64;
            if needed > avail {
                return Err(ImgError::malformed_bounds(
                    "truncated ISOBMFF iloc extent table",
                    Some(cur.stream_offset()),
                    needed,
                    avail,
                ));
            }
        }
        let ext_storage = u64::from(meta.total_iloc_extents)
            .saturating_mul(std::mem::size_of::<ItemExtent>() as u64);
        budget.check_alloc_bytes(ext_storage)?;
        let mut extents = Vec::with_capacity(usize::from(ext_count));
        for _ in 0..ext_count {
            if index_size > 0 {
                let _ = read_sized_be(&mut cur, index_size)?;
            }
            let ext_off = read_sized_be(&mut cur, offset_size)?;
            let ext_len = read_sized_be(&mut cur, length_size)?;
            let abs_off = item_base.checked_add(ext_off).ok_or_else(|| {
                ImgError::overflow("isobmff_iloc_offset", Some(item_base), Some(ext_off))
            })?;
            let _ = abs_off.checked_add(ext_len).ok_or_else(|| {
                ImgError::overflow("isobmff_iloc_end", Some(abs_off), Some(ext_len))
            })?;
            extents.push(ItemExtent {
                offset: abs_off,
                length: ext_len,
            });
        }
        meta.locations.insert(
            item_id,
            ItemLocation {
                construction_method,
                extents,
            },
        );
    }
    Ok(())
}

fn parse_iprp<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut IsobmffMeta<'a>,
) -> ImgResult<()> {
    for_each_box(body, base_offset, guard, |bx, guard| match &bx.fourcc {
        b"ipco" => parse_ipco(bx.body, bx.body_offset, budget, guard, meta),
        b"ipma" => parse_ipma(bx.body, bx.body_offset, budget, meta),
        _ => Ok(()),
    })
}

fn parse_ipco<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut IsobmffMeta<'a>,
) -> ImgResult<()> {
    for_each_box(body, base_offset, guard, |bx, _guard| {
        let prop = match &bx.fourcc {
            b"ispe" => {
                let (width, height) = parse_ispe(bx.body, bx.offset, bx.body_offset, budget)?;
                ItemProperty::Ispe { width, height }
            }
            b"colr" => {
                match parse_colr(bx.body, bx.body_offset, &mut meta.metadata_bytes, budget)? {
                    ColrBox::Nclx(n) => ItemProperty::ColrNclx(n),
                    ColrBox::Icc(icc) => ItemProperty::ColrIcc(icc),
                    ColrBox::Other(kind) => ItemProperty::ColrOther(kind),
                }
            }
            b"auxC" => ItemProperty::AuxC(parse_urn_full_box(
                bx.body,
                bx.offset,
                "auxC",
                &mut meta.metadata_bytes,
                budget,
            )?),
            b"pixi" => ItemProperty::Pixi(parse_pixi(bx.body, bx.body_offset)?),
            b"irot" => {
                let &b = bx.body.first().ok_or_else(|| {
                    ImgError::malformed("truncated ISOBMFF irot property", Some(bx.offset))
                })?;
                ItemProperty::Irot(b & 0x03)
            }
            b"imir" => {
                let &b = bx.body.first().ok_or_else(|| {
                    ImgError::malformed("truncated ISOBMFF imir property", Some(bx.offset))
                })?;
                ItemProperty::Imir(b & 0x01)
            }
            _ => ItemProperty::Other {
                fourcc: bx.fourcc,
                offset: bx.offset,
                body: bx.body,
            },
        };
        let next_count = u32::try_from(meta.properties.len())
            .unwrap_or(u32::MAX)
            .saturating_add(1);
        budget.check_ifd_entries(next_count)?;
        meta.properties.push(prop);
        Ok(())
    })
}

fn parse_ipma(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    meta: &mut IsobmffMeta<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let fb = read_full_box(&mut cur)?;
    let wide_index = (fb.flags & 1) != 0;
    let entry_count = cur.read_u32_be()?;
    add_entry_count(&mut meta.total_ipma_entries, entry_count, budget)?;
    for _ in 0..entry_count {
        let item_id = if fb.version < 1 {
            u32::from(cur.read_u16_be()?)
        } else {
            cur.read_u32_be()?
        };
        let assoc_count = cur.read_u8()?;
        add_entry_count(&mut meta.total_ipma_assocs, u32::from(assoc_count), budget)?;
        let assoc_storage = u64::from(meta.total_ipma_assocs)
            .saturating_mul(std::mem::size_of::<PropAssoc>() as u64);
        budget.check_alloc_bytes(assoc_storage)?;
        let list = meta.associations.entry(item_id).or_default();
        for _ in 0..assoc_count {
            let (essential, index) = if wide_index {
                let v = cur.read_u16_be()?;
                ((v & 0x8000) != 0, v & 0x7FFF)
            } else {
                let v = cur.read_u8()?;
                ((v & 0x80) != 0, u16::from(v & 0x7F))
            };
            if index != 0 {
                list.push(PropAssoc { essential, index });
            }
        }
    }
    Ok(())
}

fn parse_iref(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut IsobmffMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iref {
        return Err(ImgError::malformed(
            "duplicate ISOBMFF iref box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iref = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let fb = read_full_box(&mut cur)?;
    if fb.version > 1 {
        return Err(ImgError::malformed(
            format!("unsupported ISOBMFF iref version {}", fb.version),
            Some(base_offset),
        ));
    }
    let max_depth = budget.max_recursion_depth.min(MAX_ISOBMFF_DEPTH);
    let id_wire = if fb.version == 0 { 2u64 } else { 4u64 };
    let rest_offset = cur.stream_offset();
    let rest = cur.read_bytes(cur.remaining())?;
    let mut dimg_edges_count = 0usize;

    for_each_box(rest, rest_offset, guard, |bx, guard| {
        let mut rc = bx.cursor();
        let from_id = if fb.version == 0 {
            u32::from(rc.read_u16_be()?)
        } else {
            rc.read_u32_be()?
        };
        let ref_count = rc.read_u16_be()?;
        add_entry_count(&mut meta.total_iref_refs, u32::from(ref_count), budget)?;
        let needed = u64::from(ref_count) * id_wire;
        let avail = rc.remaining() as u64;
        if needed > avail {
            return Err(ImgError::malformed_bounds(
                "truncated ISOBMFF iref entry",
                Some(rc.stream_offset()),
                needed,
                avail,
            ));
        }
        let ref_storage =
            u64::from(meta.total_iref_refs)
                .saturating_mul(std::mem::size_of::<([u8; 4], u32, u32)>() as u64);
        budget.check_alloc_bytes(ref_storage)?;
        for _ in 0..ref_count {
            let to_id = if fb.version == 0 {
                u32::from(rc.read_u16_be()?)
            } else {
                rc.read_u32_be()?
            };
            if from_id == to_id {
                return Err(ImgError::CycleDetected {
                    offset: bx.offset,
                    step: guard.steps(),
                    depth: guard.depth(),
                    limit: Some(u64::from(max_depth)),
                });
            }
            match &bx.fourcc {
                b"dimg" => {
                    meta.dimg.entry(from_id).or_default().push(to_id);
                    dimg_edges_count = dimg_edges_count.saturating_add(1);
                }
                b"auxl" => meta.auxl.push((from_id, to_id)),
                b"cdsc" => meta.cdsc.push((from_id, to_id)),
                b"prem" => {
                    meta.prem.insert((from_id, to_id));
                }
                _ => meta.other_refs.push((bx.fourcc, from_id, to_id)),
            }
        }
        Ok(())
    })?;

    // Check `dimg`, `auxl`, `cdsc`, `prem`, and each distinct `other_refs` fourcc
    // independently so valid cross-type pairs (`auxl: alpha -> primary` +
    // `prem: primary -> alpha`) are not flagged as cycles. Self-loops are already
    // rejected above, so graphs with at most one edge cannot contain a cycle or
    // exceed `max_depth >= 1`.
    if dimg_edges_count > 1 || (dimg_edges_count == 1 && max_depth == 0) {
        let mut edges = Vec::with_capacity(dimg_edges_count);
        for (&from_id, targets) in &meta.dimg {
            for &to_id in targets {
                edges.push((from_id, to_id));
            }
        }
        check_iref_acyclic(&mut edges, max_depth, base_offset, guard.steps())?;
    }
    if meta.auxl.len() > 1 || (meta.auxl.len() == 1 && max_depth == 0) {
        let mut edges = meta.auxl.clone();
        check_iref_acyclic(&mut edges, max_depth, base_offset, guard.steps())?;
    }
    if meta.cdsc.len() > 1 || (meta.cdsc.len() == 1 && max_depth == 0) {
        let mut edges = meta.cdsc.clone();
        check_iref_acyclic(&mut edges, max_depth, base_offset, guard.steps())?;
    }
    if meta.prem.len() > 1 || (meta.prem.len() == 1 && max_depth == 0) {
        let mut edges: Vec<(u32, u32)> = meta.prem.iter().copied().collect();
        check_iref_acyclic(&mut edges, max_depth, base_offset, guard.steps())?;
    }
    if meta.other_refs.len() > 1 || (meta.other_refs.len() == 1 && max_depth == 0) {
        let mut sorted = meta.other_refs.clone();
        libimg_core::sort_unstable_compact(&mut sorted);
        let mut edges = Vec::new();
        let mut start = 0usize;
        while start < sorted.len() {
            let tag = sorted[start].0;
            let mut end = start + 1;
            while end < sorted.len() && sorted[end].0 == tag {
                end += 1;
            }
            let count = end - start;
            if count > 1 || (count == 1 && max_depth == 0) {
                edges.clear();
                edges.reserve(count);
                for &(_, from_id, to_id) in &sorted[start..end] {
                    edges.push((from_id, to_id));
                }
                check_iref_acyclic(&mut edges, max_depth, base_offset, guard.steps())?;
            }
            start = end;
        }
    }
    Ok(())
}

/// Iterative 3-color DFS over a bounded directed edge list to reject `iref`
/// cycles and chains deeper than `max_depth` without recursive stack growth.
///
/// Fails closed with [`ImgError::BudgetExceeded`] if `edges.len() > MAX_IREF_EDGES`
/// so compact `u16` adjacency indices remain strictly bounded.
pub fn check_iref_acyclic(
    edges: &mut Vec<(u32, u32)>,
    max_depth: u32,
    offset: u64,
    base_step: u64,
) -> ImgResult<()> {
    if edges.is_empty() {
        return Ok(());
    }
    if edges.len() > MAX_IREF_EDGES {
        return Err(ImgError::budget_exceeded_at(
            BudgetKind::IfdEntries,
            MAX_IREF_EDGES as u64,
            edges.len() as u64,
            offset,
            "ISOBMFF iref edge count exceeds tracking cap",
        ));
    }
    libimg_core::sort_unstable_compact(edges);
    edges.dedup();

    // Compact table of unique source nodes with their `(start, end)` slice in `edges`.
    let mut sources: Vec<(u32, u16, u16)> = Vec::new();
    let mut i = 0usize;
    while i < edges.len() {
        let from = edges[i].0;
        let start = i;
        while i < edges.len() && edges[i].0 == from {
            i += 1;
        }
        sources.push((from, start as u16, i as u16));
    }

    // 0 = unvisited, 1 = on active stack, 2 = finished.
    let mut color = vec![0u8; sources.len()];
    // Longest source-node chain starting at each node (1 = points only to leaves),
    // memoized so decreasing-ID chains cannot bypass `max_depth` via `color == 2`.
    let mut height = vec![1u16; sources.len()];
    let mut stack: Vec<(usize, u16)> = Vec::new();
    let mut step = base_step;

    for root in 0..sources.len() {
        if color[root] != 0 {
            continue;
        }
        if max_depth == 0 {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::RecursionDepth,
                0,
                1,
                offset,
                "ISOBMFF iref reference chain exceeds max_recursion_depth",
            ));
        }
        color[root] = 1;
        stack.push((root, sources[root].1));
        while let Some((node_idx, edge_idx)) = stack.last_mut() {
            let cur_node = *node_idx;
            let end = sources[cur_node].2;
            if *edge_idx >= end {
                color[cur_node] = 2;
                let child_h = height[cur_node];
                stack.pop();
                if let Some(&(parent_idx, _)) = stack.last() {
                    let cand = child_h.saturating_add(1);
                    if u32::from(cand) > max_depth {
                        return Err(ImgError::budget_exceeded_at(
                            BudgetKind::RecursionDepth,
                            u64::from(max_depth),
                            u64::from(cand),
                            offset,
                            "ISOBMFF iref reference chain exceeds max_recursion_depth",
                        ));
                    }
                    height[parent_idx] = height[parent_idx].max(cand);
                }
                continue;
            }
            let to_id = edges[*edge_idx as usize].1;
            *edge_idx += 1;
            step = step.saturating_add(1);
            if let Ok(next_idx) = sources.binary_search_by_key(&to_id, |&(id, _, _)| id) {
                match color[next_idx] {
                    1 => {
                        return Err(ImgError::CycleDetected {
                            offset,
                            step,
                            depth: stack.len() as u32,
                            limit: Some(u64::from(max_depth)),
                        });
                    }
                    0 => {
                        let next_depth = (stack.len() as u32).saturating_add(1);
                        if next_depth > max_depth {
                            return Err(ImgError::budget_exceeded_at(
                                BudgetKind::RecursionDepth,
                                u64::from(max_depth),
                                u64::from(next_depth),
                                offset,
                                "ISOBMFF iref reference chain exceeds max_recursion_depth",
                            ));
                        }
                        color[next_idx] = 1;
                        stack.push((next_idx, sources[next_idx].1));
                    }
                    _ => {
                        let child_h = height[next_idx];
                        let chain_depth = (stack.len() as u32).saturating_add(u32::from(child_h));
                        if chain_depth > max_depth {
                            return Err(ImgError::budget_exceeded_at(
                                BudgetKind::RecursionDepth,
                                u64::from(max_depth),
                                u64::from(chain_depth),
                                offset,
                                "ISOBMFF iref reference chain exceeds max_recursion_depth",
                            ));
                        }
                        height[cur_node] = height[cur_node].max(child_h.saturating_add(1));
                    }
                }
            }
        }
    }
    Ok(())
}

impl<'a> IsobmffMeta<'a> {
    /// Return the last associated `auxC` URN for `item_id`, validating `ipma`
    /// property indices without rejecting unrelated essential properties.
    pub fn item_aux_type(&self, item_id: u32) -> ImgResult<Option<&'a str>> {
        let Some(assocs) = self.associations.get(&item_id) else {
            return Ok(None);
        };
        let mut aux_type = None;
        for assoc in assocs {
            let idx = usize::from(assoc.index).checked_sub(1).ok_or_else(|| {
                ImgError::malformed_bounds(
                    "ISOBMFF ipma property index out of range",
                    None,
                    self.properties.len() as u64,
                    0,
                )
            })?;
            let prop = self.properties.get(idx).ok_or_else(|| {
                ImgError::malformed_bounds(
                    "ISOBMFF ipma property index out of range",
                    None,
                    self.properties.len() as u64,
                    u64::from(assoc.index),
                )
            })?;
            if let ItemProperty::AuxC(urn) = prop {
                aux_type = Some(*urn);
            }
        }
        Ok(aux_type)
    }

    /// Resolve an item's `iloc` extents against `src` (file offset) or `self.idat`
    /// (`construction_method == 1`), borrowing zero-copy for single-extent items
    /// and enforcing chunk, allocation, and decompression-ratio budgets for
    /// multi-extent items.
    pub fn read_item_data(
        &self,
        src: &'a [u8],
        item_id: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<Cow<'a, [u8]>> {
        let loc = self.locations.get(&item_id).ok_or_else(|| {
            ImgError::malformed(format!("ISOBMFF item {item_id} missing iloc entry"), None)
        })?;
        let backing = match loc.construction_method {
            0 => src,
            1 => self.idat.ok_or_else(|| {
                ImgError::malformed(
                    format!("ISOBMFF item {item_id} uses idat construction without idat box"),
                    None,
                )
            })?,
            other => {
                return Err(ImgError::unsupported(
                    format!("ISOBMFF iloc construction_method {other} is unsupported"),
                    None,
                ));
            }
        };
        if loc.extents.is_empty() {
            return Err(ImgError::malformed(
                format!("ISOBMFF item {item_id} has zero iloc extents"),
                None,
            ));
        }

        let resolve_extent = |ext: ItemExtent| -> ImgResult<&'a [u8]> {
            let start = usize::try_from(ext.offset)
                .map_err(|_| ImgError::overflow("isobmff_extent_start", Some(ext.offset), None))?;
            if start > backing.len() {
                return Err(ImgError::malformed_bounds(
                    "ISOBMFF iloc extent offset exceeds container length",
                    Some(ext.offset),
                    backing.len() as u64,
                    ext.offset,
                ));
            }
            let len = if ext.length == 0 {
                backing.len() - start
            } else {
                usize::try_from(ext.length)
                    .map_err(|_| ImgError::overflow("isobmff_extent_len", Some(ext.length), None))?
            };
            let end = start.checked_add(len).ok_or_else(|| {
                ImgError::overflow("isobmff_extent_end", Some(start as u64), Some(len as u64))
            })?;
            backing.get(start..end).ok_or_else(|| {
                ImgError::malformed_bounds(
                    "ISOBMFF iloc extent extends past container length",
                    Some(ext.offset),
                    end as u64,
                    backing.len() as u64,
                )
            })
        };

        if loc.extents.len() == 1 {
            let slice = resolve_extent(loc.extents[0])?;
            budget.check_chunk_bytes(slice.len() as u64)?;
            return Ok(Cow::Borrowed(slice));
        }

        let mut total = 0u64;
        for &ext in &loc.extents {
            let slice = resolve_extent(ext)?;
            total = total.checked_add(slice.len() as u64).ok_or_else(|| {
                ImgError::overflow(
                    "isobmff_item_total_bytes",
                    Some(total),
                    Some(slice.len() as u64),
                )
            })?;
        }
        budget.check_chunk_bytes(total)?;
        budget.check_alloc_bytes(total)?;
        if total > RATIO_CHECK_MIN_BYTES {
            budget.check_decompressed_ratio(src.len() as u64, total)?;
        }
        let cap = usize::try_from(total)
            .map_err(|_| ImgError::overflow("isobmff_item_total_usize", Some(total), None))?;
        let mut buf = Vec::with_capacity(cap);
        for &ext in &loc.extents {
            buf.extend_from_slice(resolve_extent(ext)?);
        }
        Ok(Cow::Owned(buf))
    }

    /// Compute the total byte length of an item's `iloc` extents without allocating.
    pub fn item_byte_len(&self, src: &[u8], item_id: u32) -> ImgResult<u64> {
        let loc = self.locations.get(&item_id).ok_or_else(|| {
            ImgError::malformed(format!("ISOBMFF item {item_id} missing iloc entry"), None)
        })?;
        let backing_len = match loc.construction_method {
            0 => src.len() as u64,
            1 => self
                .idat
                .ok_or_else(|| {
                    ImgError::malformed(
                        format!("ISOBMFF item {item_id} uses idat construction without idat box"),
                        None,
                    )
                })?
                .len() as u64,
            other => {
                return Err(ImgError::unsupported(
                    format!("ISOBMFF iloc construction_method {other} is unsupported"),
                    None,
                ));
            }
        };
        if loc.extents.is_empty() {
            return Err(ImgError::malformed(
                format!("ISOBMFF item {item_id} has zero iloc extents"),
                None,
            ));
        }
        let mut total = 0u64;
        for ext in &loc.extents {
            if ext.offset > backing_len {
                return Err(ImgError::malformed_bounds(
                    "ISOBMFF iloc extent offset exceeds container length",
                    Some(ext.offset),
                    backing_len,
                    ext.offset,
                ));
            }
            let len = if ext.length == 0 {
                backing_len - ext.offset
            } else {
                ext.length
            };
            let end = ext.offset.checked_add(len).ok_or_else(|| {
                ImgError::overflow("isobmff_extent_end", Some(ext.offset), Some(len))
            })?;
            if end > backing_len {
                return Err(ImgError::malformed_bounds(
                    "ISOBMFF iloc extent extends past container length",
                    Some(ext.offset),
                    end,
                    backing_len,
                ));
            }
            total = total
                .checked_add(len)
                .ok_or_else(|| ImgError::overflow("isobmff_item_len", Some(total), Some(len)))?;
        }
        Ok(total)
    }
}
