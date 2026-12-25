// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust, clean-room JPEG XL header and container inspection (ISO/IEC 18181-1 / 18181-2).
//!
//! Handles both bare `0xFF 0x0A` codestreams and ISOBMFF `JXL ` containers (`jxlc` and
//! sequential `jxlp` partial codestream boxes) without allocating pixel buffers or spawning
//! external tools.

use std::collections::BTreeSet;
use std::time::Instant;

use crate::{PluginError, WireBudget, check_deadline};

/// Two-byte bare JPEG XL codestream signature (ISO/IEC 18181-1 §A.1).
pub const JXL_CODESTREAM_MAGIC: [u8; 2] = [0xFF, 0x0A];

/// Twelve-byte ISO BMFF JPEG XL container signature box (ISO/IEC 18181-2 §A.2.1).
pub const JXL_CONTAINER_MAGIC: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// `LIPC` v1 wire tag for `ContainerKind::Jxl`.
pub const CONTAINER_KIND_JXL: u8 = 8;

/// Maximum ISOBMFF boxes inspected per container (matches `ResourceBudget::default()`).
const MAX_CONTAINER_BOXES: u64 = 2048;

/// Maximum nested ISOBMFF box depth (matches `ResourceBudget::strict()`).
const MAX_CONTAINER_DEPTH: u32 = 32;

/// Maximum codestream prefix bytes accumulated across `jxlc`/`jxlp` to parse `SizeHeader`
/// (a full `0xFF 0x0A` + `SizeHeader` is at most 11 bytes).
const MAX_CODESTREAM_PREFIX: usize = 64;

/// Conservative 4-byte-per-pixel estimate matching host `preflight_jxl_codestream`.
const PREFLIGHT_ESTIMATED_BPP: u64 = 4;

/// Inspection strictness for [`inspect_jxl`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScanMode {
    /// Prefix-tolerant `OP_PREFLIGHT` (may receive a leading `<= 64 KiB` header window).
    /// Checks `pixels * 4 <= budget.max_response_bytes` when dimensions are present.
    Preflight,
    /// Complete-stream `OP_DECODE` pre-check (rejects truncated boxes, missing `ftyp`,
    /// missing codestream, and unterminated `jxlp` sequences). Caller enforces the exact
    /// 1 B/px pre-spawn and post-spawn `max_response_bytes` and ratio bounds.
    Decode,
    /// Complete-stream verification of `cjxl`-produced output bytes.
    VerifyEncoded,
}

impl ScanMode {
    const fn is_complete(self) -> bool {
        !matches!(self, Self::Preflight)
    }

    const fn check_estimated_live(self) -> bool {
        matches!(self, Self::Preflight)
    }
}

/// Summary returned by [`inspect_jxl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JxlInspection {
    pub dims: Option<(u32, u32)>,
    pub estimated_live_bytes: u64,
    pub metadata_bytes: u64,
    pub boxes_inspected: u64,
    pub has_gain_map: bool,
}

/// Return `true` when `head` begins with either the bare JXL codestream or `JXL ` container magic.
pub fn is_jxl_magic(head: &[u8]) -> bool {
    head.starts_with(&JXL_CODESTREAM_MAGIC) || head.starts_with(&JXL_CONTAINER_MAGIC)
}

/// Inspect a bare JXL codestream or ISOBMFF `JXL ` container under `budget` and `deadline`.
pub fn inspect_jxl(
    src: &[u8],
    budget: &WireBudget,
    mode: ScanMode,
    deadline: Instant,
) -> Result<JxlInspection, PluginError> {
    check_deadline(deadline, budget.max_wall_ms)?;
    if src.starts_with(&JXL_CONTAINER_MAGIC) {
        return inspect_container(src, budget, mode, deadline);
    }
    if src.starts_with(&JXL_CODESTREAM_MAGIC) {
        let (width, height) = match parse_size_header(src) {
            Ok(dims) => dims,
            Err(SizeHeaderError::Truncated) => {
                return Err(PluginError::malformed(
                    "truncated JXL codestream SizeHeader",
                ));
            }
            Err(SizeHeaderError::InvalidMagic) => {
                return Err(PluginError::malformed("invalid JXL codestream signature"));
            }
            Err(SizeHeaderError::Overflow) => {
                return Err(PluginError::budget("JXL SizeHeader dimension overflow"));
            }
        };
        let estimated_live_bytes = validate_dims(width, height, budget, mode)?;
        return Ok(JxlInspection {
            dims: Some((width, height)),
            estimated_live_bytes,
            metadata_bytes: 0,
            boxes_inspected: 1,
            has_gain_map: false,
        });
    }
    Err(PluginError::malformed(
        "input is neither a bare JXL codestream nor a JXL ISOBMFF container",
    ))
}

fn validate_dims(
    width: u32,
    height: u32,
    budget: &WireBudget,
    mode: ScanMode,
) -> Result<u64, PluginError> {
    let pixels = budget.check_dimensions(width, height)?;
    let estimated = pixels
        .checked_mul(PREFLIGHT_ESTIMATED_BPP)
        .ok_or_else(|| PluginError::budget("JXL estimated live byte count overflow"))?;
    if mode.check_estimated_live() && estimated > budget.max_response_bytes {
        return Err(PluginError::budget(format!(
            "JXL estimated live bytes {estimated} exceed max_response_bytes {}",
            budget.max_response_bytes
        )));
    }
    Ok(estimated)
}

enum SizeHeaderError {
    InvalidMagic,
    Truncated,
    Overflow,
}

/// Parse a bare JXL `0xFF 0x0A` signature and `SizeHeader` (ISO/IEC 18181-1 §A.2).
fn parse_size_header(src: &[u8]) -> Result<(u32, u32), SizeHeaderError> {
    if let Some(&b0) = src.first()
        && b0 != JXL_CODESTREAM_MAGIC[0]
    {
        return Err(SizeHeaderError::InvalidMagic);
    }
    if let Some(&b1) = src.get(1)
        && b1 != JXL_CODESTREAM_MAGIC[1]
    {
        return Err(SizeHeaderError::InvalidMagic);
    }
    if src.len() < 4 {
        return Err(SizeHeaderError::Truncated);
    }

    let mut br = LsbBitReader::new(&src[2..]);
    let div8 = br.read_bits(1)? == 1;
    let height = if div8 {
        (br.read_bits(5)? + 1) * 8
    } else {
        read_jxl_u32(&mut br, [9, 13, 18, 30])?
    };
    let ratio = br.read_bits(3)?;
    let width_u64 = match ratio {
        0 => {
            if div8 {
                u64::from((br.read_bits(5)? + 1) * 8)
            } else {
                u64::from(read_jxl_u32(&mut br, [9, 13, 18, 30])?)
            }
        }
        1 => u64::from(height),
        2 => u64::from(height) * 12 / 10,
        3 => u64::from(height) * 4 / 3,
        4 => u64::from(height) * 3 / 2,
        5 => u64::from(height) * 16 / 9,
        6 => u64::from(height) * 5 / 4,
        _ => u64::from(height) * 2,
    };
    let width = u32::try_from(width_u64).map_err(|_| SizeHeaderError::Overflow)?;
    Ok((width, height))
}

fn read_jxl_u32(br: &mut LsbBitReader<'_>, bits: [u8; 4]) -> Result<u32, SizeHeaderError> {
    let sel = br.read_bits(2)? as usize;
    let val = br.read_bits(bits[sel])?;
    val.checked_add(1).ok_or(SizeHeaderError::Overflow)
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_idx: usize,
    bit_pos: u8,
}

impl<'a> LsbBitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_idx: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, SizeHeaderError> {
        let mut out = 0u32;
        for shift in 0..count {
            let Some(&byte) = self.data.get(self.byte_idx) else {
                return Err(SizeHeaderError::Truncated);
            };
            let bit = u32::from((byte >> self.bit_pos) & 1);
            out |= bit << shift;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_idx += 1;
            }
        }
        Ok(out)
    }
}

struct BoxGuard {
    steps: u64,
    depth: u32,
    visited: BTreeSet<u64>,
}

impl BoxGuard {
    const fn new() -> Self {
        Self {
            steps: 0,
            depth: 0,
            visited: BTreeSet::new(),
        }
    }

    fn enter_box(
        &mut self,
        offset: u64,
        box_size: u64,
        header_bytes: u64,
    ) -> Result<(), PluginError> {
        if box_size < header_bytes {
            return Err(PluginError::malformed(format!(
                "JXL container box at offset {offset} smaller than header ({box_size} < {header_bytes})"
            )));
        }
        if offset.checked_add(box_size).is_none() {
            return Err(PluginError::malformed(format!(
                "JXL container box end offset overflow at offset {offset}"
            )));
        }
        let next_depth = self
            .depth
            .checked_add(1)
            .ok_or_else(|| PluginError::budget("JXL container nesting depth overflow"))?;
        if next_depth > MAX_CONTAINER_DEPTH {
            return Err(PluginError::budget(format!(
                "JXL container nesting depth {next_depth} exceeds limit {MAX_CONTAINER_DEPTH}"
            )));
        }
        if self.visited.contains(&offset) {
            return Err(PluginError::malformed(format!(
                "JXL container box cycle detected at offset {offset}"
            )));
        }
        let next_steps = self.steps.saturating_add(1);
        if next_steps > MAX_CONTAINER_BOXES {
            return Err(PluginError::budget(format!(
                "JXL container box count {next_steps} exceeds limit {MAX_CONTAINER_BOXES}"
            )));
        }
        self.visited.insert(offset);
        self.steps = next_steps;
        self.depth = next_depth;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
}

struct ContainerState<'a> {
    budget: &'a WireBudget,
    mode: ScanMode,
    deadline: Instant,
    guard: BoxGuard,
    saw_ftyp: bool,
    saw_jxlc: bool,
    saw_jxlp: bool,
    jxlp_finished: bool,
    next_jxlp_idx: u32,
    in_meta: bool,
    in_metadata: bool,
    cs_prefix: Vec<u8>,
    dims: Option<(u32, u32)>,
    estimated_live_bytes: u64,
    metadata_bytes: u64,
    has_gain_map: bool,
}

impl<'a> ContainerState<'a> {
    fn new(budget: &'a WireBudget, mode: ScanMode, deadline: Instant) -> Self {
        Self {
            budget,
            mode,
            deadline,
            guard: BoxGuard::new(),
            saw_ftyp: false,
            saw_jxlc: false,
            saw_jxlp: false,
            jxlp_finished: false,
            next_jxlp_idx: 0,
            in_meta: false,
            in_metadata: false,
            cs_prefix: Vec::new(),
            dims: None,
            estimated_live_bytes: 0,
            metadata_bytes: 0,
            has_gain_map: false,
        }
    }

    fn charge_metadata(&mut self, bytes: u64) -> Result<(), PluginError> {
        if self.in_metadata || bytes == 0 {
            return Ok(());
        }
        let next = self
            .metadata_bytes
            .checked_add(bytes)
            .ok_or_else(|| PluginError::budget("JXL container metadata byte count overflow"))?;
        if next > self.budget.max_metadata_bytes {
            return Err(PluginError::budget(format!(
                "JXL metadata bytes {next} exceed max_metadata_bytes {}",
                self.budget.max_metadata_bytes
            )));
        }
        self.metadata_bytes = next;
        Ok(())
    }

    fn feed_codestream(&mut self, chunk: &[u8], codestream_ended: bool) -> Result<(), PluginError> {
        if self.dims.is_some() {
            return Ok(());
        }
        let room = MAX_CODESTREAM_PREFIX.saturating_sub(self.cs_prefix.len());
        if room > 0 && !chunk.is_empty() {
            let take = chunk.len().min(room);
            self.cs_prefix.extend_from_slice(&chunk[..take]);
        }
        match parse_size_header(&self.cs_prefix) {
            Ok((width, height)) => {
                let est = validate_dims(width, height, self.budget, self.mode)?;
                self.dims = Some((width, height));
                self.estimated_live_bytes = self.estimated_live_bytes.max(est);
                Ok(())
            }
            Err(SizeHeaderError::InvalidMagic) => Err(PluginError::malformed(
                "JXL container codestream missing 0xFF 0x0A signature",
            )),
            Err(SizeHeaderError::Overflow) => {
                Err(PluginError::budget("JXL SizeHeader dimension overflow"))
            }
            Err(SizeHeaderError::Truncated) if codestream_ended => Err(PluginError::malformed(
                "truncated JXL SizeHeader inside container codestream",
            )),
            Err(SizeHeaderError::Truncated) => Ok(()),
        }
    }
}

struct BoxView<'a> {
    offset: u64,
    payload_offset: u64,
    box_type: [u8; 4],
    payload_len: u64,
    avail: &'a [u8],
    size_known: bool,
    complete: bool,
}

fn inspect_container(
    src: &[u8],
    budget: &WireBudget,
    mode: ScanMode,
    deadline: Instant,
) -> Result<JxlInspection, PluginError> {
    let mut state = ContainerState::new(budget, mode, deadline);
    scan_boxes(src, 0, mode.is_complete(), &mut state)?;

    if mode.is_complete() {
        if !state.saw_ftyp {
            return Err(PluginError::malformed("JXL container missing ftyp box"));
        }
        if !state.saw_jxlc && !state.saw_jxlp {
            return Err(PluginError::malformed(
                "JXL container missing jxlc or jxlp codestream box",
            ));
        }
        if state.saw_jxlp && !state.jxlp_finished {
            return Err(PluginError::malformed(
                "unterminated JXL jxlp sequence (missing final-box flag)",
            ));
        }
        if state.dims.is_none() {
            return Err(PluginError::malformed(
                "truncated JXL SizeHeader inside container codestream",
            ));
        }
    }

    Ok(JxlInspection {
        dims: state.dims,
        estimated_live_bytes: state.estimated_live_bytes,
        metadata_bytes: state.metadata_bytes,
        boxes_inspected: state.guard.steps,
        has_gain_map: state.has_gain_map,
    })
}

fn scan_boxes(
    buf: &[u8],
    base_offset: u64,
    is_complete: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    let mut pos = 0usize;
    while pos < buf.len() {
        if state.guard.steps.is_multiple_of(256) {
            check_deadline(state.deadline, state.budget.max_wall_ms)?;
        }
        let rem = &buf[pos..];
        if rem.len() < 8 {
            if is_complete {
                return Err(PluginError::malformed("truncated JXL container box header"));
            }
            break;
        }
        let box_offset = base_offset
            .checked_add(pos as u64)
            .ok_or_else(|| PluginError::malformed("JXL container box offset overflow"))?;
        let size32 = u32::from_be_bytes([rem[0], rem[1], rem[2], rem[3]]);
        let box_type = [rem[4], rem[5], rem[6], rem[7]];

        let (box_size, header_len) = if size32 == 1 {
            if rem.len() < 16 {
                if is_complete {
                    return Err(PluginError::malformed(
                        "truncated JXL container extended box size",
                    ));
                }
                break;
            }
            let large = u64::from_be_bytes([
                rem[8], rem[9], rem[10], rem[11], rem[12], rem[13], rem[14], rem[15],
            ]);
            (large, 16usize)
        } else if size32 == 0 {
            (rem.len() as u64, 8usize)
        } else {
            (u64::from(size32), 8usize)
        };

        state
            .guard
            .enter_box(box_offset, box_size, header_len as u64)?;
        let payload_len = box_size - header_len as u64;
        let after_hdr = &rem[header_len..];
        let truncated = (after_hdr.len() as u64) < payload_len;
        if truncated && is_complete {
            state.guard.leave();
            return Err(PluginError::malformed(format!(
                "truncated JXL container box payload at offset {box_offset} (expected {payload_len}, available {})",
                after_hdr.len()
            )));
        }

        let avail_len = if truncated {
            after_hdr.len()
        } else {
            usize::try_from(payload_len)
                .map_err(|_| PluginError::malformed("JXL container box length exceeds usize"))?
        };
        let size_known = size32 != 0 || is_complete;
        let view = BoxView {
            offset: box_offset,
            payload_offset: box_offset + header_len as u64,
            box_type,
            payload_len,
            avail: &after_hdr[..avail_len],
            size_known,
            complete: !truncated && size_known,
        };

        let res = inspect_box(&view, state);
        state.guard.leave();
        res?;

        if truncated || size32 == 0 {
            break;
        }
        pos += header_len + avail_len;
    }
    Ok(())
}

fn inspect_box(view: &BoxView<'_>, state: &mut ContainerState<'_>) -> Result<(), PluginError> {
    let top_level = state.guard.depth == 1;
    if top_level && view.offset > 0 && !state.saw_ftyp && &view.box_type != b"ftyp" {
        return Err(PluginError::malformed(
            "JXL container must place ftyp box immediately after signature box",
        ));
    }

    match &view.box_type {
        b"JXL " => {
            if !top_level || view.offset != 0 {
                return Err(PluginError::malformed(
                    "unexpected duplicate or nested JXL signature box",
                ));
            }
        }
        b"ftyp" => inspect_ftyp(view, top_level, state)?,
        b"jxll" => {
            if view.size_known && view.payload_len != 1 {
                return Err(PluginError::malformed(
                    "JXL jxll codestream level box must have a 1-byte payload",
                ));
            }
            if let Some(&0) = view.avail.first() {
                return Err(PluginError::malformed("invalid JXL jxll level 0"));
            }
        }
        b"jxlc" => inspect_jxlc(view, top_level, state)?,
        b"jxlp" => inspect_jxlp(view, top_level, state)?,
        b"Exif" => {
            state.charge_metadata(view.payload_len)?;
            if view.size_known && view.payload_len < 4 {
                return Err(PluginError::malformed("truncated JXL Exif box"));
            }
            if view.size_known && view.avail.len() >= 4 {
                let tiff_off = u32::from_be_bytes([
                    view.avail[0],
                    view.avail[1],
                    view.avail[2],
                    view.avail[3],
                ]);
                if 4u64 + u64::from(tiff_off) > view.payload_len {
                    return Err(PluginError::malformed(
                        "JXL Exif tiff_header_offset exceeds box payload",
                    ));
                }
            }
        }
        b"brob" => {
            state.charge_metadata(view.payload_len)?;
            if view.size_known && view.payload_len < 4 {
                return Err(PluginError::malformed("truncated JXL brob box"));
            }
            if view.avail.len() >= 4 {
                let inner = &view.avail[..4];
                if matches!(
                    inner,
                    b"brob" | b"jxlc" | b"jxlp" | b"JXL " | b"ftyp" | b"jxll"
                ) {
                    return Err(PluginError::malformed(
                        "JXL brob box wraps forbidden or recursive box type",
                    ));
                }
            }
        }
        b"xml " | b"jbrd" => {
            state.charge_metadata(view.payload_len)?;
        }
        b"jhgm" => {
            state.charge_metadata(view.payload_len)?;
            state.has_gain_map = true;
        }
        b"colr" => {
            if view.avail.len() >= 4 && matches!(&view.avail[..4], b"prof" | b"rICC") {
                state.charge_metadata(view.payload_len.saturating_sub(4))?;
            }
        }
        b"jumb" => {
            state.charge_metadata(view.payload_len)?;
            let prev = state.in_metadata;
            state.in_metadata = true;
            let res = scan_boxes(view.avail, view.payload_offset, view.complete, state);
            state.in_metadata = prev;
            res?;
        }
        b"ispe" => {
            if view.size_known && view.payload_len < 12 {
                return Err(PluginError::malformed("truncated ISOBMFF ispe box"));
            }
            if view.avail.len() >= 12 {
                let w = u32::from_be_bytes([
                    view.avail[4],
                    view.avail[5],
                    view.avail[6],
                    view.avail[7],
                ]);
                let h = u32::from_be_bytes([
                    view.avail[8],
                    view.avail[9],
                    view.avail[10],
                    view.avail[11],
                ]);
                let _ = validate_dims(w, h, state.budget, state.mode)?;
            }
        }
        b"meta" => {
            if state.in_meta {
                return Err(PluginError::malformed(format!(
                    "nested ISOBMFF meta box cycle at offset {}",
                    view.offset
                )));
            }
            if view.size_known && view.payload_len < 4 {
                return Err(PluginError::malformed("truncated ISOBMFF meta box"));
            }
            if view.avail.len() >= 4 {
                state.in_meta = true;
                let res = scan_boxes(
                    &view.avail[4..],
                    view.payload_offset + 4,
                    view.complete,
                    state,
                );
                state.in_meta = false;
                res?;
            }
        }
        b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"tref" | b"iprp" | b"ipco"
        | b"dinf" | b"udta" => {
            scan_boxes(view.avail, view.payload_offset, view.complete, state)?;
        }
        _ => {}
    }
    Ok(())
}

fn inspect_ftyp(
    view: &BoxView<'_>,
    top_level: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    if !top_level || state.saw_ftyp {
        return Err(PluginError::malformed(
            "unexpected duplicate or nested ftyp box in JXL container",
        ));
    }
    if view.size_known && (view.payload_len < 8 || !view.payload_len.is_multiple_of(4)) {
        return Err(PluginError::malformed("invalid JXL ftyp box length"));
    }
    if view.complete {
        let major = &view.avail[..4];
        let compat = view.avail[8..].as_chunks::<4>().0;
        if major != b"jxl " && !compat.contains(b"jxl ") {
            return Err(PluginError::malformed(
                "JXL container ftyp box missing 'jxl ' brand",
            ));
        }
    }
    state.saw_ftyp = true;
    Ok(())
}

fn inspect_jxlc(
    view: &BoxView<'_>,
    top_level: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    if !top_level {
        return Err(PluginError::malformed("unexpected nested jxlc box"));
    }
    if state.saw_jxlc {
        return Err(PluginError::malformed(
            "duplicate jxlc box in JXL container",
        ));
    }
    if state.saw_jxlp {
        return Err(PluginError::malformed(
            "JXL container cannot mix jxlc and jxlp boxes",
        ));
    }
    state.saw_jxlc = true;
    state.feed_codestream(view.avail, view.complete)
}

fn inspect_jxlp(
    view: &BoxView<'_>,
    top_level: bool,
    state: &mut ContainerState<'_>,
) -> Result<(), PluginError> {
    if !top_level {
        return Err(PluginError::malformed("unexpected nested jxlp box"));
    }
    if state.saw_jxlc {
        return Err(PluginError::malformed(
            "JXL container cannot mix jxlc and jxlp boxes",
        ));
    }
    if state.jxlp_finished {
        return Err(PluginError::malformed(
            "unexpected jxlp box after final jxlp box",
        ));
    }
    if view.size_known && view.payload_len < 4 {
        return Err(PluginError::malformed("truncated JXL jxlp box"));
    }
    if view.avail.len() < 4 {
        return Ok(());
    }
    let raw_idx = u32::from_be_bytes([view.avail[0], view.avail[1], view.avail[2], view.avail[3]]);
    let is_last = (raw_idx & 0x8000_0000) != 0;
    let idx = raw_idx & 0x7FFF_FFFF;
    if idx != state.next_jxlp_idx {
        return Err(PluginError::malformed(format!(
            "out-of-order or duplicate JXL jxlp index {idx} (expected {})",
            state.next_jxlp_idx
        )));
    }
    state.next_jxlp_idx = idx
        .checked_add(1)
        .ok_or_else(|| PluginError::malformed("JXL jxlp index overflow"))?;
    state.saw_jxlp = true;
    if is_last {
        state.jxlp_finished = true;
    }
    state.feed_codestream(&view.avail[4..], is_last && view.complete)
}
