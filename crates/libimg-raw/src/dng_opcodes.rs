//! Clean-room, pure-image Adobe DNG 1.3–1.6 `OpcodeList1`/`OpcodeList2`/`OpcodeList3`
//! parser, encoder, and bounded execution engine.
//!
//! Supports all 13 standard DNG opcodes (big-endian wire format):
//! 1. [`DngOpcode::WarpRectilinear`]
//! 2. [`DngOpcode::WarpFisheye`]
//! 3. [`DngOpcode::FixVignetteRadial`]
//! 4. [`DngOpcode::FixBadPixelsConstant`]
//! 5. [`DngOpcode::FixBadPixelsList`]
//! 6. [`DngOpcode::TrimBounds`]
//! 7. [`DngOpcode::MapTable`]
//! 8. [`DngOpcode::MapPolynomial`]
//! 9. [`DngOpcode::GainMap`]
//! 10. [`DngOpcode::DeltaPerRow`]
//! 11. [`DngOpcode::DeltaPerColumn`]
//! 12. [`DngOpcode::ScalePerRow`]
//! 13. [`DngOpcode::ScalePerColumn`]
//!
//! All payload lengths, element counts, and grid allocations are verified with
//! checked arithmetic against both the wire payload size and [`ResourceBudget`]
//! before allocating. Non-finite floating-point parameters are rejected at
//! parse/validation time; out-of-bounds warp coordinates clamp safely to image
//! edges.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::SafeCursor;
use serde::{Deserialize, Serialize};

use crate::unpack::{try_alloc_vec_cap, try_alloc_vec_filled};

/// Highest DNG opcode specification version supported by this engine (`1.6.0.0`).
pub const MAX_SUPPORTED_OPCODE_VERSION: u32 = 0x0106_0000;

/// Maximum serialized byte size accepted for a single `OpcodeList` tag (16 MiB).
pub const MAX_OPCODE_LIST_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum total `f32` entries (`map_points_v * map_points_h * map_planes`) in a `GainMap`.
pub const MAX_GAIN_MAP_ENTRIES: u64 = 4 * 1024 * 1024;

/// Maximum entries in a `MapTable` opcode (`65536`).
pub const MAX_MAP_TABLE_ENTRIES: u32 = 65_536;

/// Maximum polynomial degree in a `MapPolynomial` opcode (`8`).
pub const MAX_MAP_POLY_DEGREE: u32 = 8;

/// Maximum number of opcodes accepted in a single `OpcodeList`.
pub const MAX_OPCODES_PER_LIST: u32 = 4096;

/// Maximum finite linear sample clamp after multiplicative/additive opcodes.
pub(crate) const MAX_OPCODE_SAMPLE: f32 = 1.0e6;

/// DNG opcode flag bitmask (`flags` field in each 16-byte opcode header).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct OpcodeFlags(pub u32);

impl OpcodeFlags {
    /// Bit 0: opcode is optional and may be skipped if unrecognized or unsupported.
    pub const OPTIONAL: u32 = 1 << 0;
    /// Bit 1: opcode may be skipped when rendering a preview image.
    pub const SKIP_FOR_PREVIEW: u32 = 1 << 1;

    /// Return `true` when the opcode carries the DNG optional bit (`bit 0`).
    #[inline]
    pub const fn is_optional(self) -> bool {
        (self.0 & Self::OPTIONAL) != 0
    }

    /// Return `true` when the opcode may be skipped for preview-quality renders (`bit 1`).
    #[inline]
    pub const fn skip_for_preview(self) -> bool {
        (self.0 & Self::SKIP_FOR_PREVIEW) != 0
    }
}

/// Policy controlling optional, unknown, and preview-skippable DNG opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OpcodePolicy {
    /// When `true` (default), unknown or newer-version opcodes marked
    /// [`OpcodeFlags::OPTIONAL`] are ignored; required ones always return
    /// [`ImgError::UnsupportedFeature`].
    #[serde(default = "default_true")]
    pub ignore_if_optional: bool,
    /// When `true`, skip opcodes marked [`OpcodeFlags::SKIP_FOR_PREVIEW`].
    #[serde(default)]
    pub is_preview: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for OpcodePolicy {
    fn default() -> Self {
        Self {
            ignore_if_optional: true,
            is_preview: false,
        }
    }
}

/// Rectangular sub-region and plane/pitch specification shared by DNG opcodes 7–13.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpcodeAreaSpec {
    pub top: u32,
    pub left: u32,
    pub bottom: u32,
    pub right: u32,
    pub plane: u32,
    pub planes: u32,
    pub row_pitch: u32,
    pub col_pitch: u32,
}

impl OpcodeAreaSpec {
    /// Validate internal non-empty geometry and pitch invariants.
    pub fn validate(&self, offset: Option<u64>) -> ImgResult<()> {
        if self.top >= self.bottom || self.left >= self.right {
            return Err(ImgError::malformed(
                "DNG opcode AreaSpec has empty or inverted bounds",
                offset,
            ));
        }
        if self.planes == 0 || self.row_pitch == 0 || self.col_pitch == 0 {
            return Err(ImgError::malformed(
                "DNG opcode AreaSpec planes, row_pitch, and col_pitch must be >= 1",
                offset,
            ));
        }
        self.plane.checked_add(self.planes).ok_or_else(|| {
            ImgError::overflow(
                "dng_opcode_area_planes",
                Some(u64::from(self.plane)),
                Some(u64::from(self.planes)),
            )
        })?;
        Ok(())
    }

    /// Validate that this area fits inside a `(width, height, num_planes)` image.
    pub fn validate_for_image(&self, width: u32, height: u32, num_planes: u32) -> ImgResult<()> {
        self.validate(None)?;
        if self.bottom > height || self.right > width {
            return Err(ImgError::malformed_bounds(
                "DNG opcode AreaSpec exceeds image dimensions",
                None,
                u64::from(width.max(height)),
                u64::from(self.right.max(self.bottom)),
            ));
        }
        let plane_end = self.plane.saturating_add(self.planes);
        if plane_end > num_planes {
            return Err(ImgError::malformed_bounds(
                "DNG opcode AreaSpec plane range exceeds image plane count",
                None,
                u64::from(num_planes),
                u64::from(plane_end),
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn sampled_rows(&self) -> u32 {
        (self.bottom - self.top).div_ceil(self.row_pitch)
    }

    #[inline]
    pub const fn sampled_cols(&self) -> u32 {
        (self.right - self.left).div_ceil(self.col_pitch)
    }

    fn read(cur: &mut SafeCursor<'_>, offset: Option<u64>) -> ImgResult<Self> {
        let spec = Self {
            top: cur.read_u32_be()?,
            left: cur.read_u32_be()?,
            bottom: cur.read_u32_be()?,
            right: cur.read_u32_be()?,
            plane: cur.read_u32_be()?,
            planes: cur.read_u32_be()?,
            row_pitch: cur.read_u32_be()?,
            col_pitch: cur.read_u32_be()?,
        };
        spec.validate(offset)?;
        Ok(spec)
    }

    fn write(&self, out: &mut Vec<u8>) {
        for v in [
            self.top,
            self.left,
            self.bottom,
            self.right,
            self.plane,
            self.planes,
            self.row_pitch,
            self.col_pitch,
        ] {
            out.extend_from_slice(&v.to_be_bytes());
        }
    }
}

/// Parameters for DNG opcode 9 (`GainMap`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GainMapOpcode {
    pub area: OpcodeAreaSpec,
    pub map_points_v: u32,
    pub map_points_h: u32,
    pub map_spacing_v: f64,
    pub map_spacing_h: f64,
    pub map_origin_v: f64,
    pub map_origin_h: f64,
    pub map_planes: u32,
    /// Row-major gains indexed `[v][h][p]`, all finite and `>= 0.0`.
    pub gains: Vec<f32>,
}

impl GainMapOpcode {
    /// Return `true` when every gain entry is identically `1.0`.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.gains.iter().all(|&g| g == 1.0)
    }
}

/// Typed DNG 1.3–1.6 opcode payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DngOpcode {
    /// Opcode 1: per-plane `[kr0, kr1, kr2, kr3, kt0, kt1]` rectilinear warp.
    WarpRectilinear {
        coeffs: Vec<[f64; 6]>,
        cx: f64,
        cy: f64,
    },
    /// Opcode 2: per-plane `[kr0, kr1, kr2, kr3]` fisheye-to-rectilinear warp.
    WarpFisheye {
        coeffs: Vec<[f64; 4]>,
        cx: f64,
        cy: f64,
    },
    /// Opcode 3: radial vignette gain `1 + k0*r^2 + k1*r^4 + k2*r^6 + k3*r^8 + k4*r^10`.
    FixVignetteRadial { coeffs: [f64; 5], cx: f64, cy: f64 },
    /// Opcode 4: replace pixels equal to `constant` using same-phase Bayer neighbors.
    FixBadPixelsConstant { constant: u32, bayer_phase: u32 },
    /// Opcode 5: replace listed bad points `(row, col)` and rects `(top, left, bottom, right)`.
    FixBadPixelsList {
        bayer_phase: u32,
        points: Vec<[u32; 2]>,
        rects: Vec<[u32; 4]>,
    },
    /// Opcode 6: trim image bounds to `[top..bottom, left..right]`.
    TrimBounds {
        top: u32,
        left: u32,
        bottom: u32,
        right: u32,
    },
    /// Opcode 7: 16-bit lookup table (`1..=65536` entries).
    MapTable {
        area: OpcodeAreaSpec,
        table: Vec<u16>,
    },
    /// Opcode 8: polynomial `sum_{i=0..=d} coeffs[i] * x^i` (`d <= 8`).
    MapPolynomial {
        area: OpcodeAreaSpec,
        coeffs: Vec<f64>,
    },
    /// Opcode 9: bilinearly interpolated 2D gain map.
    GainMap(GainMapOpcode),
    /// Opcode 10: additive per-row offset.
    DeltaPerRow {
        area: OpcodeAreaSpec,
        deltas: Vec<f32>,
    },
    /// Opcode 11: additive per-column offset.
    DeltaPerColumn {
        area: OpcodeAreaSpec,
        deltas: Vec<f32>,
    },
    /// Opcode 12: multiplicative per-row scale.
    ScalePerRow {
        area: OpcodeAreaSpec,
        scales: Vec<f32>,
    },
    /// Opcode 13: multiplicative per-column scale.
    ScalePerColumn {
        area: OpcodeAreaSpec,
        scales: Vec<f32>,
    },
    /// Unrecognized or newer-than-supported opcode (retained for optional/required handling).
    Unknown { id: u32, payload_len: u32 },
}

impl DngOpcode {
    /// Numeric DNG opcode identifier.
    #[inline]
    pub const fn id(&self) -> u32 {
        match self {
            Self::WarpRectilinear { .. } => 1,
            Self::WarpFisheye { .. } => 2,
            Self::FixVignetteRadial { .. } => 3,
            Self::FixBadPixelsConstant { .. } => 4,
            Self::FixBadPixelsList { .. } => 5,
            Self::TrimBounds { .. } => 6,
            Self::MapTable { .. } => 7,
            Self::MapPolynomial { .. } => 8,
            Self::GainMap(_) => 9,
            Self::DeltaPerRow { .. } => 10,
            Self::DeltaPerColumn { .. } => 11,
            Self::ScalePerRow { .. } => 12,
            Self::ScalePerColumn { .. } => 13,
            Self::Unknown { id, .. } => *id,
        }
    }

    /// Return `true` when this opcode is a verified mathematical identity on a
    /// `(width, height, num_planes)` image (including bounds/plane/AST validation).
    pub fn is_identity_for(&self, width: u32, height: u32, num_planes: u32) -> bool {
        match self {
            Self::WarpRectilinear { coeffs, cx, cy } => {
                valid_optical_center(*cx, *cy)
                    && (coeffs.len() == 1 || coeffs.len() == num_planes as usize)
                    && coeffs.iter().all(|c| *c == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            }
            Self::FixVignetteRadial { coeffs, cx, cy } => {
                valid_optical_center(*cx, *cy) && *coeffs == [0.0; 5]
            }
            Self::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            } => *bayer_phase <= 3 && points.is_empty() && rects.is_empty(),
            Self::TrimBounds {
                top,
                left,
                bottom,
                right,
            } => {
                width > 0
                    && height > 0
                    && *top == 0
                    && *left == 0
                    && *bottom == height
                    && *right == width
            }
            Self::GainMap(gm) => {
                validate_gain_map_layout(gm, width, height, num_planes).is_ok() && gm.is_identity()
            }
            Self::DeltaPerRow { area, deltas } => {
                area.validate_for_image(width, height, num_planes).is_ok()
                    && deltas.len() == area.sampled_rows() as usize
                    && deltas.iter().all(|&d| d == 0.0)
            }
            Self::DeltaPerColumn { area, deltas } => {
                area.validate_for_image(width, height, num_planes).is_ok()
                    && deltas.len() == area.sampled_cols() as usize
                    && deltas.iter().all(|&d| d == 0.0)
            }
            Self::ScalePerRow { area, scales } => {
                area.validate_for_image(width, height, num_planes).is_ok()
                    && scales.len() == area.sampled_rows() as usize
                    && scales.iter().all(|&s| s == 1.0)
            }
            Self::ScalePerColumn { area, scales } => {
                area.validate_for_image(width, height, num_planes).is_ok()
                    && scales.len() == area.sampled_cols() as usize
                    && scales.iter().all(|&s| s == 1.0)
            }
            // WarpFisheye maps via atan(r)/r; MapPolynomial clamps to [0, 1];
            // MapTable/FixBadPixelsConstant depend on sample values; Unknown depends on policy.
            Self::WarpFisheye { .. }
            | Self::FixBadPixelsConstant { .. }
            | Self::MapTable { .. }
            | Self::MapPolynomial { .. }
            | Self::Unknown { .. } => false,
        }
    }
}

/// One parsed opcode record from an `OpcodeList` tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpcodeEntry {
    pub min_dng_version: u32,
    pub flags: OpcodeFlags,
    pub opcode: DngOpcode,
}

impl OpcodeEntry {
    /// Construct a DNG 1.3.0.0 entry with explicit `flags`.
    pub const fn new(opcode: DngOpcode, flags: OpcodeFlags) -> Self {
        Self {
            min_dng_version: 0x0103_0000,
            flags,
            opcode,
        }
    }

    fn should_skip(&self, policy: OpcodePolicy) -> ImgResult<bool> {
        if policy.is_preview && self.flags.skip_for_preview() {
            return Ok(true);
        }
        if let DngOpcode::Unknown { id, .. } = self.opcode {
            if self.flags.is_optional() && policy.ignore_if_optional {
                return Ok(true);
            }
            return Err(ImgError::unsupported(
                format!(
                    "unsupported required DNG opcode {id} (min version 0x{:08X})",
                    self.min_dng_version
                ),
                None,
            ));
        }
        if self.min_dng_version > MAX_SUPPORTED_OPCODE_VERSION {
            if self.flags.is_optional() && policy.ignore_if_optional {
                return Ok(true);
            }
            return Err(ImgError::unsupported(
                format!(
                    "DNG opcode {} requires unsupported DNG version 0x{:08X}",
                    self.opcode.id(),
                    self.min_dng_version
                ),
                None,
            ));
        }
        Ok(false)
    }
}

/// Ordered sequence of parsed DNG opcodes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OpcodeList {
    pub entries: Vec<OpcodeEntry>,
}

impl OpcodeList {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` when every entry is either skipped under `policy` or a
    /// verified exact mathematical identity for `(width, height, num_planes)`.
    pub fn is_identity_for(
        &self,
        width: u32,
        height: u32,
        num_planes: u32,
        policy: OpcodePolicy,
    ) -> bool {
        for entry in &self.entries {
            match entry.should_skip(policy) {
                Ok(true) => continue,
                Ok(false) => {
                    if !entry.opcode.is_identity_for(width, height, num_planes) {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
        true
    }
}

/// The three DNG opcode lists extracted from a DNG container (`51008`, `51009`, `51022`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DngOpcodeLists {
    /// Tag `51008`: applied immediately after reading raw sensor samples.
    #[serde(default, skip_serializing_if = "OpcodeList::is_empty")]
    pub list1: OpcodeList,
    /// Tag `51009`: applied after black/white linearization, before demosaicing.
    #[serde(default, skip_serializing_if = "OpcodeList::is_empty")]
    pub list2: OpcodeList,
    /// Tag `51022`: applied after demosaicing on 3-plane linear RGB.
    #[serde(default, skip_serializing_if = "OpcodeList::is_empty")]
    pub list3: OpcodeList,
}

impl DngOpcodeLists {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.list1.is_empty() && self.list2.is_empty() && self.list3.is_empty()
    }

    /// Return `true` when all three lists are verified no-ops for the given
    /// active/raw dimensions and `policy`.
    pub fn is_identity_for(
        &self,
        raw_dims: (u32, u32),
        active_dims: (u32, u32),
        policy: OpcodePolicy,
    ) -> bool {
        self.list1
            .is_identity_for(raw_dims.0, raw_dims.1, 1, policy)
            && self
                .list2
                .is_identity_for(active_dims.0, active_dims.1, 1, policy)
            && self
                .list3
                .is_identity_for(active_dims.0, active_dims.1, 3, policy)
    }
}

/// Validate the 4-byte `opcode_count` header of an `OpcodeList` tag against
/// `payload_bytes`, preserving the caller's exact `err_offset` (`None` for inline tags).
pub fn validate_opcode_list_header(
    hdr4: [u8; 4],
    payload_bytes: u64,
    err_offset: Option<u64>,
) -> ImgResult<u32> {
    let opcode_count = u32::from_be_bytes(hdr4);
    let min_needed = u64::from(opcode_count)
        .checked_mul(16)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| {
            ImgError::overflow("dng_opcode_count", Some(u64::from(opcode_count)), Some(16))
        })?;
    if min_needed > payload_bytes {
        return Err(ImgError::malformed_bounds(
            "DNG OpcodeList opcode_count exceeds tag payload size",
            err_offset,
            payload_bytes,
            min_needed,
        ));
    }
    Ok(opcode_count)
}

/// Parse a big-endian DNG `OpcodeList` payload under `budget` and `policy`.
///
/// `base_offset` is `None` for inline TIFF tags and `Some(file_offset)` for
/// out-of-line tags.
pub fn parse_opcode_list(
    bytes: &[u8],
    base_offset: Option<u64>,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
) -> ImgResult<OpcodeList> {
    budget.validate()?;
    let total_len = bytes.len() as u64;
    if total_len < 4 {
        return Err(ImgError::malformed_bounds(
            "DNG OpcodeList tag shorter than 4-byte opcode_count header",
            base_offset,
            4,
            total_len,
        ));
    }
    let count = validate_opcode_list_header(
        [bytes[0], bytes[1], bytes[2], bytes[3]],
        total_len,
        base_offset,
    )?;
    if total_len > MAX_OPCODE_LIST_BYTES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            MAX_OPCODE_LIST_BYTES,
            total_len,
        ));
    }
    budget.check_metadata_bytes(total_len)?;
    let max_ops = budget.max_ifd_entries.min(MAX_OPCODES_PER_LIST);
    if count > max_ops {
        return Err(ImgError::budget_exceeded(
            BudgetKind::IfdEntries,
            u64::from(max_ops),
            u64::from(count),
        ));
    }
    if count == 0 {
        return Ok(OpcodeList::default());
    }

    let entry_bytes = u64::from(count)
        .checked_mul(std::mem::size_of::<OpcodeEntry>() as u64)
        .ok_or_else(|| ImgError::overflow("dng_opcode_entries_bytes", None, None))?;
    budget.check_alloc_bytes(entry_bytes)?;

    let mut cur = SafeCursor::with_base_offset(bytes, base_offset.unwrap_or(0));
    let _ = cur.read_u32_be()?;
    let mut entries = try_alloc_vec_cap::<OpcodeEntry>(count as usize, budget)?;
    let mut total_alloc = entry_bytes;

    for _ in 0..count {
        let entry_off = base_offset.map(|b| b.saturating_add(cur.pos() as u64));
        if cur.remaining() < 16 {
            return Err(ImgError::malformed_bounds(
                "truncated DNG opcode 16-byte header",
                entry_off,
                16,
                cur.remaining() as u64,
            ));
        }
        let id = cur.read_u32_be()?;
        let min_dng_version = cur.read_u32_be()?;
        let flags = OpcodeFlags(cur.read_u32_be()?);
        let param_size = cur.read_u32_be()?;
        if u64::from(param_size) > cur.remaining() as u64 {
            return Err(ImgError::malformed_bounds(
                "DNG opcode parameter payload exceeds OpcodeList bounds",
                entry_off,
                cur.remaining() as u64,
                u64::from(param_size),
            ));
        }
        let body = cur.read_bytes(param_size as usize)?;
        let opcode = if min_dng_version > MAX_SUPPORTED_OPCODE_VERSION {
            if flags.is_optional() && policy.ignore_if_optional {
                DngOpcode::Unknown {
                    id,
                    payload_len: param_size,
                }
            } else {
                return Err(ImgError::unsupported(
                    format!(
                        "DNG opcode {id} requires unsupported DNG version 0x{min_dng_version:08X}"
                    ),
                    entry_off,
                ));
            }
        } else {
            parse_opcode_body(id, flags, body, entry_off, policy, budget, &mut total_alloc)?
        };
        entries.push(OpcodeEntry {
            min_dng_version,
            flags,
            opcode,
        });
    }

    if !cur.is_empty() {
        return Err(ImgError::malformed_bounds(
            "DNG OpcodeList contains unexpected trailing bytes",
            base_offset,
            cur.pos() as u64,
            total_len,
        ));
    }

    Ok(OpcodeList { entries })
}

fn charge_alloc(total: &mut u64, add: u64, budget: &ResourceBudget) -> ImgResult<()> {
    *total = total
        .checked_add(add)
        .ok_or_else(|| ImgError::overflow("dng_opcode_alloc_bytes", Some(*total), Some(add)))?;
    budget.check_alloc_bytes(*total)
}

fn expect_exact_len(body: &[u8], expected: u64, label: &str, offset: Option<u64>) -> ImgResult<()> {
    if body.len() as u64 != expected {
        return Err(ImgError::malformed_bounds(
            format!("DNG {label} opcode parameter length mismatch"),
            offset,
            expected,
            body.len() as u64,
        ));
    }
    Ok(())
}

fn read_finite_f64(cur: &mut SafeCursor<'_>, label: &str, offset: Option<u64>) -> ImgResult<f64> {
    let v = cur.read_f64_be()?;
    if !v.is_finite() {
        return Err(ImgError::malformed(
            format!("DNG {label} contains non-finite f64 coefficient"),
            offset,
        ));
    }
    Ok(v)
}

fn read_finite_f32(cur: &mut SafeCursor<'_>, label: &str, offset: Option<u64>) -> ImgResult<f32> {
    let v = cur.read_f32_be()?;
    if !v.is_finite() {
        return Err(ImgError::malformed(
            format!("DNG {label} contains non-finite f32 value"),
            offset,
        ));
    }
    Ok(v)
}

fn read_optical_center(
    cur: &mut SafeCursor<'_>,
    label: &str,
    offset: Option<u64>,
) -> ImgResult<(f64, f64)> {
    let cx = read_finite_f64(cur, label, offset)?;
    let cy = read_finite_f64(cur, label, offset)?;
    if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) {
        return Err(ImgError::malformed(
            format!("DNG {label} optical center ({cx}, {cy}) must be in [0.0, 1.0]"),
            offset,
        ));
    }
    Ok((cx, cy))
}

fn parse_opcode_body(
    id: u32,
    flags: OpcodeFlags,
    body: &[u8],
    offset: Option<u64>,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
    total_alloc: &mut u64,
) -> ImgResult<DngOpcode> {
    let mut cur = SafeCursor::with_base_offset(body, offset.unwrap_or(0));
    match id {
        1 => {
            if body.len() < 4 {
                return Err(ImgError::malformed_bounds(
                    "truncated DNG WarpRectilinear opcode",
                    offset,
                    4,
                    body.len() as u64,
                ));
            }
            let planes = cur.read_u32_be()?;
            if !(1..=3).contains(&planes) {
                return Err(ImgError::malformed_bounds(
                    "DNG WarpRectilinear planes must be in 1..=3",
                    offset,
                    3,
                    u64::from(planes),
                ));
            }
            expect_exact_len(
                body,
                4 + u64::from(planes) * 48 + 16,
                "WarpRectilinear",
                offset,
            )?;
            let mut coeffs = Vec::with_capacity(planes as usize);
            for _ in 0..planes {
                let mut c = [0.0f64; 6];
                for slot in &mut c {
                    *slot = read_finite_f64(&mut cur, "WarpRectilinear", offset)?;
                }
                coeffs.push(c);
            }
            let (cx, cy) = read_optical_center(&mut cur, "WarpRectilinear", offset)?;
            Ok(DngOpcode::WarpRectilinear { coeffs, cx, cy })
        }
        2 => {
            if body.len() < 4 {
                return Err(ImgError::malformed_bounds(
                    "truncated DNG WarpFisheye opcode",
                    offset,
                    4,
                    body.len() as u64,
                ));
            }
            let planes = cur.read_u32_be()?;
            if !(1..=3).contains(&planes) {
                return Err(ImgError::malformed_bounds(
                    "DNG WarpFisheye planes must be in 1..=3",
                    offset,
                    3,
                    u64::from(planes),
                ));
            }
            expect_exact_len(body, 4 + u64::from(planes) * 32 + 16, "WarpFisheye", offset)?;
            let mut coeffs = Vec::with_capacity(planes as usize);
            for _ in 0..planes {
                let mut c = [0.0f64; 4];
                for slot in &mut c {
                    *slot = read_finite_f64(&mut cur, "WarpFisheye", offset)?;
                }
                coeffs.push(c);
            }
            let (cx, cy) = read_optical_center(&mut cur, "WarpFisheye", offset)?;
            Ok(DngOpcode::WarpFisheye { coeffs, cx, cy })
        }
        3 => {
            expect_exact_len(body, 56, "FixVignetteRadial", offset)?;
            let mut coeffs = [0.0f64; 5];
            for slot in &mut coeffs {
                *slot = read_finite_f64(&mut cur, "FixVignetteRadial", offset)?;
            }
            let (cx, cy) = read_optical_center(&mut cur, "FixVignetteRadial", offset)?;
            Ok(DngOpcode::FixVignetteRadial { coeffs, cx, cy })
        }
        4 => {
            expect_exact_len(body, 8, "FixBadPixelsConstant", offset)?;
            let constant = cur.read_u32_be()?;
            let bayer_phase = cur.read_u32_be()?;
            if bayer_phase > 3 {
                return Err(ImgError::malformed_bounds(
                    "DNG FixBadPixelsConstant bayer_phase must be in 0..=3",
                    offset,
                    3,
                    u64::from(bayer_phase),
                ));
            }
            Ok(DngOpcode::FixBadPixelsConstant {
                constant,
                bayer_phase,
            })
        }
        5 => {
            if body.len() < 12 {
                return Err(ImgError::malformed_bounds(
                    "truncated DNG FixBadPixelsList opcode",
                    offset,
                    12,
                    body.len() as u64,
                ));
            }
            let bayer_phase = cur.read_u32_be()?;
            if bayer_phase > 3 {
                return Err(ImgError::malformed_bounds(
                    "DNG FixBadPixelsList bayer_phase must be in 0..=3",
                    offset,
                    3,
                    u64::from(bayer_phase),
                ));
            }
            let pt_count = cur.read_u32_be()?;
            let rect_count = cur.read_u32_be()?;
            let pt_bytes = u64::from(pt_count)
                .checked_mul(8)
                .ok_or_else(|| ImgError::overflow("dng_bad_points_bytes", None, None))?;
            let rect_bytes = u64::from(rect_count)
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("dng_bad_rects_bytes", None, None))?;
            let expected = 12u64
                .checked_add(pt_bytes)
                .and_then(|v| v.checked_add(rect_bytes))
                .ok_or_else(|| ImgError::overflow("dng_bad_pixels_len", None, None))?;
            expect_exact_len(body, expected, "FixBadPixelsList", offset)?;
            charge_alloc(total_alloc, pt_bytes + rect_bytes, budget)?;
            let mut points = try_alloc_vec_cap::<[u32; 2]>(pt_count as usize, budget)?;
            for _ in 0..pt_count {
                points.push([cur.read_u32_be()?, cur.read_u32_be()?]);
            }
            let mut rects = try_alloc_vec_cap::<[u32; 4]>(rect_count as usize, budget)?;
            for _ in 0..rect_count {
                let r = [
                    cur.read_u32_be()?,
                    cur.read_u32_be()?,
                    cur.read_u32_be()?,
                    cur.read_u32_be()?,
                ];
                if r[0] >= r[2] || r[1] >= r[3] {
                    return Err(ImgError::malformed(
                        "DNG FixBadPixelsList contains empty or inverted rectangle",
                        offset,
                    ));
                }
                rects.push(r);
            }
            Ok(DngOpcode::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            })
        }
        6 => {
            expect_exact_len(body, 16, "TrimBounds", offset)?;
            let top = cur.read_u32_be()?;
            let left = cur.read_u32_be()?;
            let bottom = cur.read_u32_be()?;
            let right = cur.read_u32_be()?;
            if top >= bottom || left >= right {
                return Err(ImgError::malformed(
                    "DNG TrimBounds has empty or inverted bounds",
                    offset,
                ));
            }
            Ok(DngOpcode::TrimBounds {
                top,
                left,
                bottom,
                right,
            })
        }
        7 => {
            if body.len() < 36 {
                return Err(ImgError::malformed_bounds(
                    "truncated DNG MapTable opcode",
                    offset,
                    36,
                    body.len() as u64,
                ));
            }
            let area = OpcodeAreaSpec::read(&mut cur, offset)?;
            let table_size = cur.read_u32_be()?;
            if !(1..=MAX_MAP_TABLE_ENTRIES).contains(&table_size) {
                return Err(ImgError::malformed_bounds(
                    "DNG MapTable table_size must be in 1..=65536",
                    offset,
                    u64::from(MAX_MAP_TABLE_ENTRIES),
                    u64::from(table_size),
                ));
            }
            let tbl_bytes = u64::from(table_size) * 2;
            expect_exact_len(body, 36 + tbl_bytes, "MapTable", offset)?;
            charge_alloc(total_alloc, tbl_bytes, budget)?;
            let mut table = try_alloc_vec_cap::<u16>(table_size as usize, budget)?;
            for _ in 0..table_size {
                table.push(cur.read_u16_be()?);
            }
            Ok(DngOpcode::MapTable { area, table })
        }
        8 => {
            if body.len() < 36 {
                return Err(ImgError::malformed_bounds(
                    "truncated DNG MapPolynomial opcode",
                    offset,
                    36,
                    body.len() as u64,
                ));
            }
            let area = OpcodeAreaSpec::read(&mut cur, offset)?;
            let degree = cur.read_u32_be()?;
            if degree > MAX_MAP_POLY_DEGREE {
                return Err(ImgError::malformed_bounds(
                    "DNG MapPolynomial degree must be in 0..=8",
                    offset,
                    u64::from(MAX_MAP_POLY_DEGREE),
                    u64::from(degree),
                ));
            }
            let n = degree + 1;
            expect_exact_len(body, 36 + u64::from(n) * 8, "MapPolynomial", offset)?;
            let mut coeffs = Vec::with_capacity(n as usize);
            for _ in 0..n {
                coeffs.push(read_finite_f64(&mut cur, "MapPolynomial", offset)?);
            }
            Ok(DngOpcode::MapPolynomial { area, coeffs })
        }
        9 => parse_gain_map(body, offset, budget, total_alloc).map(DngOpcode::GainMap),
        10..=13 => {
            let (label, is_row) = match id {
                10 => ("DeltaPerRow", true),
                11 => ("DeltaPerColumn", false),
                12 => ("ScalePerRow", true),
                _ => ("ScalePerColumn", false),
            };
            if body.len() < 36 {
                return Err(ImgError::malformed_bounds(
                    format!("truncated DNG {label} opcode"),
                    offset,
                    36,
                    body.len() as u64,
                ));
            }
            let area = OpcodeAreaSpec::read(&mut cur, offset)?;
            let count = cur.read_u32_be()?;
            let expected_count = if is_row {
                area.sampled_rows()
            } else {
                area.sampled_cols()
            };
            if count != expected_count {
                return Err(ImgError::malformed_bounds(
                    format!("DNG {label} count does not match AreaSpec sampled span"),
                    offset,
                    u64::from(expected_count),
                    u64::from(count),
                ));
            }
            let data_bytes = u64::from(count)
                .checked_mul(4)
                .ok_or_else(|| ImgError::overflow("dng_row_col_opcode_bytes", None, None))?;
            expect_exact_len(body, 36 + data_bytes, label, offset)?;
            charge_alloc(total_alloc, data_bytes, budget)?;
            let mut vals = try_alloc_vec_cap::<f32>(count as usize, budget)?;
            for _ in 0..count {
                vals.push(read_finite_f32(&mut cur, label, offset)?);
            }
            Ok(match id {
                10 => DngOpcode::DeltaPerRow { area, deltas: vals },
                11 => DngOpcode::DeltaPerColumn { area, deltas: vals },
                12 => DngOpcode::ScalePerRow { area, scales: vals },
                _ => DngOpcode::ScalePerColumn { area, scales: vals },
            })
        }
        _ => {
            if flags.is_optional() && policy.ignore_if_optional {
                Ok(DngOpcode::Unknown {
                    id,
                    payload_len: body.len() as u32,
                })
            } else {
                Err(ImgError::unsupported(
                    format!("unsupported required DNG opcode {id}"),
                    offset,
                ))
            }
        }
    }
}

fn parse_gain_map(
    body: &[u8],
    offset: Option<u64>,
    budget: &ResourceBudget,
    total_alloc: &mut u64,
) -> ImgResult<GainMapOpcode> {
    if body.len() < 76 {
        return Err(ImgError::malformed_bounds(
            "truncated DNG GainMap opcode header",
            offset,
            76,
            body.len() as u64,
        ));
    }
    let mut cur = SafeCursor::with_base_offset(body, offset.unwrap_or(0));
    let area = OpcodeAreaSpec::read(&mut cur, offset)?;
    let map_points_v = cur.read_u32_be()?;
    let map_points_h = cur.read_u32_be()?;
    if map_points_v == 0 || map_points_h == 0 {
        return Err(ImgError::malformed(
            "DNG GainMap map_points_v and map_points_h must be >= 1",
            offset,
        ));
    }
    let map_spacing_v = read_finite_f64(&mut cur, "GainMap", offset)?;
    let map_spacing_h = read_finite_f64(&mut cur, "GainMap", offset)?;
    let map_origin_v = read_finite_f64(&mut cur, "GainMap", offset)?;
    let map_origin_h = read_finite_f64(&mut cur, "GainMap", offset)?;
    if map_spacing_v < 0.0
        || map_spacing_h < 0.0
        || (map_points_v > 1 && map_spacing_v <= 0.0)
        || (map_points_h > 1 && map_spacing_h <= 0.0)
    {
        return Err(ImgError::malformed(
            "DNG GainMap spacing must be non-negative (and > 0 when grid axis > 1)",
            offset,
        ));
    }
    let map_planes = cur.read_u32_be()?;
    if map_planes != 1 && map_planes != area.planes {
        return Err(ImgError::malformed(
            "DNG GainMap map_planes must be 1 or equal to AreaSpec.planes",
            offset,
        ));
    }
    let entries = u64::from(map_points_v)
        .checked_mul(u64::from(map_points_h))
        .and_then(|v| v.checked_mul(u64::from(map_planes)))
        .ok_or_else(|| {
            ImgError::overflow(
                "dng_gain_map_entries",
                Some(u64::from(map_points_v)),
                Some(u64::from(map_points_h)),
            )
        })?;
    if entries > MAX_GAIN_MAP_ENTRIES {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            MAX_GAIN_MAP_ENTRIES * 4,
            entries.saturating_mul(4),
        ));
    }
    let gain_bytes = entries * 4;
    expect_exact_len(body, 76 + gain_bytes, "GainMap", offset)?;
    charge_alloc(total_alloc, gain_bytes, budget)?;
    let n = usize::try_from(entries)
        .map_err(|_| ImgError::overflow("dng_gain_map_usize", Some(entries), None))?;
    let mut gains = try_alloc_vec_cap::<f32>(n, budget)?;
    for _ in 0..n {
        let g = read_finite_f32(&mut cur, "GainMap", offset)?;
        if g < 0.0 {
            return Err(ImgError::malformed(
                "DNG GainMap gain entry must be >= 0.0",
                offset,
            ));
        }
        gains.push(g);
    }
    Ok(GainMapOpcode {
        area,
        map_points_v,
        map_points_h,
        map_spacing_v,
        map_spacing_h,
        map_origin_v,
        map_origin_h,
        map_planes,
        gains,
    })
}

/// Serialize a typed [`OpcodeList`] to big-endian DNG wire bytes.
pub fn encode_opcode_list(list: &OpcodeList) -> ImgResult<Vec<u8>> {
    let count = u32::try_from(list.entries.len())
        .map_err(|_| ImgError::overflow("dng_opcode_encode_count", None, None))?;
    let mut out = Vec::with_capacity(4 + list.entries.len() * 32);
    out.extend_from_slice(&count.to_be_bytes());
    let mut body = Vec::new();
    for entry in &list.entries {
        body.clear();
        match &entry.opcode {
            DngOpcode::WarpRectilinear { coeffs, cx, cy } => {
                body.extend_from_slice(&(coeffs.len() as u32).to_be_bytes());
                for c in coeffs {
                    for &v in c {
                        body.extend_from_slice(&v.to_be_bytes());
                    }
                }
                body.extend_from_slice(&cx.to_be_bytes());
                body.extend_from_slice(&cy.to_be_bytes());
            }
            DngOpcode::WarpFisheye { coeffs, cx, cy } => {
                body.extend_from_slice(&(coeffs.len() as u32).to_be_bytes());
                for c in coeffs {
                    for &v in c {
                        body.extend_from_slice(&v.to_be_bytes());
                    }
                }
                body.extend_from_slice(&cx.to_be_bytes());
                body.extend_from_slice(&cy.to_be_bytes());
            }
            DngOpcode::FixVignetteRadial { coeffs, cx, cy } => {
                for &v in coeffs {
                    body.extend_from_slice(&v.to_be_bytes());
                }
                body.extend_from_slice(&cx.to_be_bytes());
                body.extend_from_slice(&cy.to_be_bytes());
            }
            DngOpcode::FixBadPixelsConstant {
                constant,
                bayer_phase,
            } => {
                body.extend_from_slice(&constant.to_be_bytes());
                body.extend_from_slice(&bayer_phase.to_be_bytes());
            }
            DngOpcode::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            } => {
                body.extend_from_slice(&bayer_phase.to_be_bytes());
                body.extend_from_slice(&(points.len() as u32).to_be_bytes());
                body.extend_from_slice(&(rects.len() as u32).to_be_bytes());
                for p in points {
                    body.extend_from_slice(&p[0].to_be_bytes());
                    body.extend_from_slice(&p[1].to_be_bytes());
                }
                for r in rects {
                    for &v in r {
                        body.extend_from_slice(&v.to_be_bytes());
                    }
                }
            }
            DngOpcode::TrimBounds {
                top,
                left,
                bottom,
                right,
            } => {
                for &v in [top, left, bottom, right] {
                    body.extend_from_slice(&v.to_be_bytes());
                }
            }
            DngOpcode::MapTable { area, table } => {
                area.write(&mut body);
                body.extend_from_slice(&(table.len() as u32).to_be_bytes());
                for &v in table {
                    body.extend_from_slice(&v.to_be_bytes());
                }
            }
            DngOpcode::MapPolynomial { area, coeffs } => {
                if coeffs.is_empty() {
                    return Err(ImgError::malformed(
                        "DNG MapPolynomial requires at least 1 coefficient",
                        None,
                    ));
                }
                area.write(&mut body);
                body.extend_from_slice(&((coeffs.len() - 1) as u32).to_be_bytes());
                for &v in coeffs {
                    body.extend_from_slice(&v.to_be_bytes());
                }
            }
            DngOpcode::GainMap(gm) => {
                gm.area.write(&mut body);
                body.extend_from_slice(&gm.map_points_v.to_be_bytes());
                body.extend_from_slice(&gm.map_points_h.to_be_bytes());
                body.extend_from_slice(&gm.map_spacing_v.to_be_bytes());
                body.extend_from_slice(&gm.map_spacing_h.to_be_bytes());
                body.extend_from_slice(&gm.map_origin_v.to_be_bytes());
                body.extend_from_slice(&gm.map_origin_h.to_be_bytes());
                body.extend_from_slice(&gm.map_planes.to_be_bytes());
                for &g in &gm.gains {
                    body.extend_from_slice(&g.to_be_bytes());
                }
            }
            DngOpcode::DeltaPerRow { area, deltas: vals }
            | DngOpcode::DeltaPerColumn { area, deltas: vals }
            | DngOpcode::ScalePerRow { area, scales: vals }
            | DngOpcode::ScalePerColumn { area, scales: vals } => {
                area.write(&mut body);
                body.extend_from_slice(&(vals.len() as u32).to_be_bytes());
                for &v in vals {
                    body.extend_from_slice(&v.to_be_bytes());
                }
            }
            DngOpcode::Unknown { id, .. } => {
                return Err(ImgError::unsupported(
                    format!("cannot encode unknown DNG opcode {id} without raw payload"),
                    None,
                ));
            }
        }
        let body_len = u32::try_from(body.len())
            .map_err(|_| ImgError::overflow("dng_opcode_encode_body_len", None, None))?;
        out.extend_from_slice(&entry.opcode.id().to_be_bytes());
        out.extend_from_slice(&entry.min_dng_version.to_be_bytes());
        out.extend_from_slice(&entry.flags.0.to_be_bytes());
        out.extend_from_slice(&body_len.to_be_bytes());
        out.extend_from_slice(&body);
    }
    Ok(out)
}

/// Pure-image interleaved `f32` buffer operated on by [`apply_opcode_list`].
///
/// `planes` is the number of active color planes (`1` for CFA mosaic, `3` for RGB).
#[derive(Debug, Clone, PartialEq)]
pub struct OpcodeImage {
    pub width: u32,
    pub height: u32,
    pub planes: u32,
    /// Interleaved samples of length `width * height * planes`.
    pub data: Vec<f32>,
    /// Cumulative `(top, left)` shift introduced by [`DngOpcode::TrimBounds`].
    pub trim_origin: (u32, u32),
}

impl OpcodeImage {
    /// Construct a validated `OpcodeImage` with `planes` in `1..=3`.
    pub fn new(width: u32, height: u32, planes: u32, data: Vec<f32>) -> ImgResult<Self> {
        if width == 0 || height == 0 || !(1..=3).contains(&planes) {
            return Err(ImgError::malformed(
                "OpcodeImage requires non-zero dimensions and planes in 1..=3",
                None,
            ));
        }
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(u64::from(planes)))
            .ok_or_else(|| ImgError::overflow("opcode_image_len", None, None))?;
        if data.len() as u64 != expected {
            return Err(ImgError::malformed_bounds(
                "OpcodeImage sample count mismatch",
                None,
                expected,
                data.len() as u64,
            ));
        }
        Ok(Self {
            width,
            height,
            planes,
            data,
            trim_origin: (0, 0),
        })
    }
}

/// Execute `list` on a normalized `f32` [`OpcodeImage`] under `policy` and `budget`.
///
/// `FixBadPixelsConstant` and `MapTable` map normalized `[0, 1]` samples through
/// the 16-bit `0..=65535` integer domain.
pub fn apply_opcode_list(
    img: &mut OpcodeImage,
    list: &OpcodeList,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    apply_opcode_list_inner(img, list, policy, 65535.0, budget, false)
}

/// Same as [`apply_opcode_list`], with explicit runtime SIMD opt-in for eligible
/// opcodes (`FixVignetteRadial`, `GainMap`) when compiled with `feature = "simd"`.
pub fn apply_opcode_list_with_simd(
    img: &mut OpcodeImage,
    list: &OpcodeList,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    apply_opcode_list_inner(img, list, policy, 65535.0, budget, simd_enabled)
}

/// Geometry and execution flags for [`apply_opcode_list_raw_u16_planes`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawU16OpcodeSpec {
    pub width: u32,
    pub height: u32,
    pub planes: u32,
    pub max_sample: u16,
    pub policy: OpcodePolicy,
    pub simd_enabled: bool,
}

/// Execute `OpcodeList1` on a raw single-plane `u16` sensor buffer (clamped to
/// `max_sample`), returning `(new_width, new_height, trim_top, trim_left)`.
pub fn apply_opcode_list_raw_u16(
    width: u32,
    height: u32,
    max_sample: u16,
    samples: &mut Vec<u16>,
    list: &OpcodeList,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, u32, u32)> {
    apply_opcode_list_raw_u16_planes(
        RawU16OpcodeSpec {
            width,
            height,
            planes: 1,
            max_sample,
            policy,
            simd_enabled: false,
        },
        samples,
        list,
        budget,
    )
}

pub(crate) fn apply_opcode_list_raw_u16_planes(
    spec: RawU16OpcodeSpec,
    samples: &mut Vec<u16>,
    list: &OpcodeList,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, u32, u32)> {
    let RawU16OpcodeSpec {
        width,
        height,
        planes,
        max_sample,
        policy,
        simd_enabled,
    } = spec;
    budget.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    let count_u64 = px_u64.checked_mul(u64::from(planes)).ok_or_else(|| {
        ImgError::overflow(
            "opcode_list1_samples",
            Some(px_u64),
            Some(u64::from(planes)),
        )
    })?;
    if samples.len() as u64 != count_u64 {
        return Err(ImgError::malformed_bounds(
            "raw u16 sample count mismatch for OpcodeList1",
            None,
            count_u64,
            samples.len() as u64,
        ));
    }
    if list.is_identity_for(width, height, planes, policy) {
        return Ok((width, height, 0, 0));
    }
    let scale = 65535.0_f32;
    let inv_scale = 1.0_f32 / scale;
    let caller_bytes = count_u64
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("opcode_list1_caller_bytes", Some(count_u64), Some(2)))?;
    let live = count_u64
        .checked_mul(6)
        .ok_or_else(|| ImgError::overflow("opcode_list1_live_bytes", Some(count_u64), Some(6)))?;
    budget.check_alloc_bytes(live)?;
    let inner_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.saturating_sub(caller_bytes),
        ..budget.clone()
    };
    let mut fdata = try_alloc_vec_cap::<f32>(samples.len(), &inner_budget)?;
    for &s in samples.iter() {
        fdata.push(f32::from(s) * inv_scale);
    }
    let mut img = OpcodeImage::new(width, height, planes, fdata)?;
    apply_opcode_list_inner(&mut img, list, policy, scale, &inner_budget, simd_enabled)?;
    let max_f = f32::from(max_sample);
    samples.truncate(img.data.len());
    for (dst, &v) in samples.iter_mut().zip(&img.data) {
        let scaled = (v * scale).round();
        *dst = if scaled.is_finite() {
            scaled.clamp(0.0, max_f) as u16
        } else {
            0
        };
    }
    Ok((img.width, img.height, img.trim_origin.0, img.trim_origin.1))
}

/// Execute `OpcodeList3` on a demosaiced interleaved `[R, G, B, A]` `f32` buffer
/// (setting alpha to `1.0`), returning `(new_width, new_height, trim_top, trim_left)`.
pub fn apply_opcode_list_rgba_f32(
    width: u32,
    height: u32,
    pixels: &mut Vec<[f32; 4]>,
    list: &OpcodeList,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, u32, u32)> {
    apply_opcode_list_rgba_f32_with_simd(width, height, pixels, list, policy, budget, false)
}

pub(crate) fn apply_opcode_list_rgba_f32_with_simd(
    width: u32,
    height: u32,
    pixels: &mut Vec<[f32; 4]>,
    list: &OpcodeList,
    policy: OpcodePolicy,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<(u32, u32, u32, u32)> {
    budget.validate()?;
    let px_u64 = budget.check_dimensions(width, height)?;
    if pixels.len() as u64 != px_u64 {
        return Err(ImgError::malformed_bounds(
            "RGBA f32 pixel count mismatch for OpcodeList3",
            None,
            px_u64,
            pixels.len() as u64,
        ));
    }
    if list.is_identity_for(width, height, 3, policy) {
        return Ok((width, height, 0, 0));
    }
    let rgb_len = px_u64
        .checked_mul(3)
        .ok_or_else(|| ImgError::overflow("opcode_list3_rgb_len", Some(px_u64), Some(3)))?;
    let caller_bytes = px_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("opcode_list3_caller_bytes", Some(px_u64), Some(16)))?;
    let live = px_u64
        .checked_mul(28)
        .ok_or_else(|| ImgError::overflow("opcode_list3_live_bytes", Some(px_u64), Some(28)))?;
    budget.check_alloc_bytes(live)?;
    let inner_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.saturating_sub(caller_bytes),
        ..budget.clone()
    };
    let mut rgb = try_alloc_vec_cap::<f32>(rgb_len as usize, &inner_budget)?;
    for px in pixels.iter() {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    let mut img = OpcodeImage::new(width, height, 3, rgb)?;
    apply_opcode_list_inner(&mut img, list, policy, 65535.0, &inner_budget, simd_enabled)?;
    let out_px = (img.width as usize) * (img.height as usize);
    pixels.truncate(out_px);
    for (dst, c) in pixels.iter_mut().zip(img.data.as_chunks::<3>().0) {
        *dst = [c[0], c[1], c[2], 1.0];
    }
    Ok((img.width, img.height, img.trim_origin.0, img.trim_origin.1))
}

fn apply_opcode_list_inner(
    img: &mut OpcodeImage,
    list: &OpcodeList,
    policy: OpcodePolicy,
    raw_scale: f32,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    budget.validate()?;
    let px = budget.check_dimensions(img.width, img.height)?;
    let expected = px
        .checked_mul(u64::from(img.planes))
        .ok_or_else(|| ImgError::overflow("opcode_image_len", None, None))?;
    if img.data.len() as u64 != expected || !(1..=3).contains(&img.planes) {
        return Err(ImgError::malformed_bounds(
            "OpcodeImage dimensions/planes do not match buffer length",
            None,
            expected,
            img.data.len() as u64,
        ));
    }

    for entry in &list.entries {
        if entry.should_skip(policy)? {
            continue;
        }
        if entry
            .opcode
            .is_identity_for(img.width, img.height, img.planes)
        {
            continue;
        }
        apply_single_opcode(img, &entry.opcode, raw_scale, budget, simd_enabled)?;
    }
    Ok(())
}

fn apply_single_opcode(
    img: &mut OpcodeImage,
    opcode: &DngOpcode,
    raw_scale: f32,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    match opcode {
        DngOpcode::WarpRectilinear { coeffs, cx, cy } => {
            apply_warp_rectilinear(img, coeffs, *cx, *cy, budget)
        }
        DngOpcode::WarpFisheye { coeffs, cx, cy } => {
            apply_warp_fisheye(img, coeffs, *cx, *cy, budget)
        }
        DngOpcode::FixVignetteRadial { coeffs, cx, cy } => {
            apply_fix_vignette_radial(img, coeffs, *cx, *cy, budget, simd_enabled)
        }
        DngOpcode::FixBadPixelsConstant {
            constant,
            bayer_phase,
        } => apply_fix_bad_pixels_constant(img, *constant, *bayer_phase, raw_scale, budget),
        DngOpcode::FixBadPixelsList {
            bayer_phase,
            points,
            rects,
        } => apply_fix_bad_pixels_list(img, *bayer_phase, points, rects, budget),
        DngOpcode::TrimBounds {
            top,
            left,
            bottom,
            right,
        } => apply_trim_bounds(img, *top, *left, *bottom, *right),
        DngOpcode::MapTable { area, table } => apply_map_table(img, *area, table, raw_scale),
        DngOpcode::MapPolynomial { area, coeffs } => apply_map_polynomial(img, *area, coeffs),
        DngOpcode::GainMap(gm) => apply_gain_map(img, gm, budget, simd_enabled),
        DngOpcode::DeltaPerRow { area, deltas } => apply_row_op(img, *area, deltas, false),
        DngOpcode::DeltaPerColumn { area, deltas } => apply_col_op(img, *area, deltas, false),
        DngOpcode::ScalePerRow { area, scales } => apply_row_op(img, *area, scales, true),
        DngOpcode::ScalePerColumn { area, scales } => apply_col_op(img, *area, scales, true),
        DngOpcode::Unknown { id, .. } => Err(ImgError::unsupported(
            format!("unsupported DNG opcode {id}"),
            None,
        )),
    }
}

struct RadialFrame {
    x0: f64,
    y0: f64,
    m: f64,
    inv_m: f64,
}

#[inline]
fn valid_optical_center(cx: f64, cy: f64) -> bool {
    cx.is_finite() && cy.is_finite() && (0.0..=1.0).contains(&cx) && (0.0..=1.0).contains(&cy)
}

impl RadialFrame {
    fn new(width: u32, height: u32, cx: f64, cy: f64, label: &str) -> ImgResult<Self> {
        if !valid_optical_center(cx, cy) {
            return Err(ImgError::malformed(
                format!("DNG {label} optical center must be finite and in [0.0, 1.0]"),
                None,
            ));
        }
        let wf = f64::from(width);
        let hf = f64::from(height);
        let x0 = cx * wf;
        let y0 = cy * hf;
        let mx = x0.max(wf - x0);
        let my = y0.max(hf - y0);
        let m = (mx * mx + my * my).sqrt().max(1.0e-12);
        Ok(Self {
            x0,
            y0,
            m,
            inv_m: 1.0 / m,
        })
    }
}

#[inline]
pub(crate) fn clamp_coord(v: f64, max_idx: f64) -> f64 {
    if v.is_nan() || v <= 0.0 {
        0.0
    } else if v >= max_idx {
        max_idx
    } else {
        v
    }
}

#[inline]
fn sample_bilinear_plane(
    src: &[f32],
    w: usize,
    h: usize,
    planes: usize,
    p: usize,
    sx: f64,
    sy: f64,
) -> f32 {
    let x = clamp_coord(sx, (w - 1) as f64);
    let y = clamp_coord(sy, (h - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let r0 = y0 * w * planes;
    let r1 = y1 * w * planes;
    let v00 = src[r0 + x0 * planes + p];
    let v10 = src[r0 + x1 * planes + p];
    let v01 = src[r1 + x0 * planes + p];
    let v11 = src[r1 + x1 * planes + p];
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

fn alloc_warp_scratch(img: &OpcodeImage, budget: &ResourceBudget) -> ImgResult<Vec<f32>> {
    let bytes = (img.data.len() as u64)
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("dng_warp_live_bytes", None, None))?;
    budget.check_alloc_bytes(bytes)?;
    try_alloc_vec_filled(img.data.len(), 0.0f32, budget)
}

fn apply_warp_rectilinear(
    img: &mut OpcodeImage,
    coeffs: &[[f64; 6]],
    cx: f64,
    cy: f64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let planes = img.planes as usize;
    if coeffs.len() != 1 && coeffs.len() != planes {
        return Err(ImgError::malformed(
            "DNG WarpRectilinear plane count must be 1 or match image planes",
            None,
        ));
    }
    if coeffs.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ImgError::malformed(
            "DNG WarpRectilinear contains non-finite coefficient",
            None,
        ));
    }
    let frame = RadialFrame::new(img.width, img.height, cx, cy, "WarpRectilinear")?;
    let mut dst = alloc_warp_scratch(img, budget)?;
    let w = img.width as usize;
    let h = img.height as usize;

    for y in 0..h {
        let dy = (y as f64 + 0.5 - frame.y0) * frame.inv_m;
        let dy2 = dy * dy;
        let row_off = y * w * planes;
        for x in 0..w {
            let dx = (x as f64 + 0.5 - frame.x0) * frame.inv_m;
            let dx2 = dx * dx;
            let r2 = dx2 + dy2;
            let two_dx_dy = 2.0 * dx * dy;
            for p in 0..planes {
                let c = coeffs[if coeffs.len() == 1 { 0 } else { p }];
                let f = c[0] + r2 * (c[1] + r2 * (c[2] + r2 * c[3]));
                let dx_t = c[4] * two_dx_dy + c[5] * (r2 + 2.0 * dx2);
                let dy_t = c[5] * two_dx_dy + c[4] * (r2 + 2.0 * dy2);
                let sx = frame.x0 + frame.m * (f * dx + dx_t) - 0.5;
                let sy = frame.y0 + frame.m * (f * dy + dy_t) - 0.5;
                dst[row_off + x * planes + p] =
                    sample_bilinear_plane(&img.data, w, h, planes, p, sx, sy);
            }
        }
    }
    img.data = dst;
    Ok(())
}

fn apply_warp_fisheye(
    img: &mut OpcodeImage,
    coeffs: &[[f64; 4]],
    cx: f64,
    cy: f64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let planes = img.planes as usize;
    if coeffs.len() != 1 && coeffs.len() != planes {
        return Err(ImgError::malformed(
            "DNG WarpFisheye plane count must be 1 or match image planes",
            None,
        ));
    }
    if coeffs.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ImgError::malformed(
            "DNG WarpFisheye contains non-finite coefficient",
            None,
        ));
    }
    let frame = RadialFrame::new(img.width, img.height, cx, cy, "WarpFisheye")?;
    let mut dst = alloc_warp_scratch(img, budget)?;
    let w = img.width as usize;
    let h = img.height as usize;

    for y in 0..h {
        let dy = (y as f64 + 0.5 - frame.y0) * frame.inv_m;
        let row_off = y * w * planes;
        for x in 0..w {
            let dx = (x as f64 + 0.5 - frame.x0) * frame.inv_m;
            let r = (dx * dx + dy * dy).sqrt();
            let t = r.atan();
            let t2 = t * t;
            for p in 0..planes {
                let c = coeffs[if coeffs.len() == 1 { 0 } else { p }];
                let scale = if r > 1.0e-12 {
                    let f = t * (c[0] + t2 * (c[1] + t2 * (c[2] + t2 * c[3])));
                    f / r
                } else {
                    c[0]
                };
                let sx = frame.x0 + frame.m * (dx * scale) - 0.5;
                let sy = frame.y0 + frame.m * (dy * scale) - 0.5;
                dst[row_off + x * planes + p] =
                    sample_bilinear_plane(&img.data, w, h, planes, p, sx, sy);
            }
        }
    }
    img.data = dst;
    Ok(())
}

#[inline]
fn apply_vignette_row_slice(
    row: &mut [f32],
    dx2: &[f64],
    dy2: f64,
    coeffs: &[f64; 5],
    planes: usize,
    simd_enabled: bool,
) {
    #[cfg(feature = "simd")]
    if simd_enabled {
        libimg_simd::dng_fix_vignette_radial_row_f32(
            row,
            dx2,
            dy2,
            coeffs,
            planes,
            MAX_OPCODE_SAMPLE,
        );
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd_enabled;
    let max_f64 = f64::from(MAX_OPCODE_SAMPLE);
    for (x, &dx2_x) in dx2.iter().enumerate() {
        let r2 = dx2_x + dy2;
        let g64 = 1.0
            + r2 * (coeffs[0]
                + r2 * (coeffs[1] + r2 * (coeffs[2] + r2 * (coeffs[3] + r2 * coeffs[4]))));
        let g = if g64.is_finite() {
            g64.clamp(0.0, max_f64) as f32
        } else if g64.is_sign_positive() {
            MAX_OPCODE_SAMPLE
        } else {
            0.0
        };
        let px = &mut row[x * planes..(x + 1) * planes];
        for v in px {
            *v = clamp_finite_sample(*v * g);
        }
    }
}

fn apply_fix_vignette_radial(
    img: &mut OpcodeImage,
    coeffs: &[f64; 5],
    cx: f64,
    cy: f64,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    if coeffs.iter().any(|v| !v.is_finite()) {
        return Err(ImgError::malformed(
            "DNG FixVignetteRadial contains non-finite coefficient",
            None,
        ));
    }
    let frame = RadialFrame::new(img.width, img.height, cx, cy, "FixVignetteRadial")?;
    let w = img.width as usize;
    let h = img.height as usize;
    let planes = img.planes as usize;
    let img_bytes = (img.data.len() as u64).saturating_mul(4);
    let dx2_bytes = (w as u64).saturating_mul(8);

    if w <= 65_536
        && img_bytes.saturating_add(dx2_bytes) <= budget.max_live_bytes
        && let Ok(mut dx2) = try_alloc_vec_cap::<f64>(w, budget)
    {
        for x in 0..w {
            let dx = (x as f64 + 0.5 - frame.x0) * frame.inv_m;
            dx2.push(dx * dx);
        }
        let row_stride = w * planes;
        for y in 0..h {
            let dy = (y as f64 + 0.5 - frame.y0) * frame.inv_m;
            let row = &mut img.data[y * row_stride..(y + 1) * row_stride];
            apply_vignette_row_slice(row, &dx2, dy * dy, coeffs, planes, simd_enabled);
        }
        return Ok(());
    }

    // Zero-heap fallback for tight budgets or very wide rows.
    const TILE_W: usize = 256;
    let mut dx2 = [0.0_f64; TILE_W];
    let row_stride = w * planes;
    let mut x0 = 0usize;
    while x0 < w {
        let tw = (w - x0).min(TILE_W);
        for (i, slot) in dx2[..tw].iter_mut().enumerate() {
            let dx = ((x0 + i) as f64 + 0.5 - frame.x0) * frame.inv_m;
            *slot = dx * dx;
        }
        for y in 0..h {
            let dy = (y as f64 + 0.5 - frame.y0) * frame.inv_m;
            let start = y * row_stride + x0 * planes;
            let row = &mut img.data[start..start + tw * planes];
            apply_vignette_row_slice(row, &dx2[..tw], dy * dy, coeffs, planes, simd_enabled);
        }
        x0 += tw;
    }
    Ok(())
}

fn apply_fix_bad_pixels_constant(
    img: &mut OpcodeImage,
    constant: u32,
    bayer_phase: u32,
    raw_scale: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if bayer_phase > 3 {
        return Err(ImgError::malformed(
            "DNG FixBadPixelsConstant bayer_phase must be in 0..=3",
            None,
        ));
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let planes = img.planes as usize;
    let live = (img.data.len() as u64)
        .checked_mul(5)
        .ok_or_else(|| ImgError::overflow("dng_bad_pixel_mask_bytes", None, None))?;
    budget.check_alloc_bytes(live)?;
    let mut mask = try_alloc_vec_filled(w * h, 0u8, budget)?;

    for p in 0..planes {
        let mut any_bad = false;
        for (i, slot) in mask.iter_mut().enumerate() {
            let v = img.data[i * planes + p];
            let q = if v.is_finite() && v >= 0.0 {
                (v * raw_scale).round() as u64
            } else {
                u64::MAX
            };
            let bad = q == u64::from(constant);
            *slot = u8::from(bad);
            any_bad |= bad;
        }
        if any_bad {
            inpaint_bad_plane(img, p, &mask, bayer_phase, planes == 1);
        }
    }
    Ok(())
}

fn apply_fix_bad_pixels_list(
    img: &mut OpcodeImage,
    bayer_phase: u32,
    points: &[[u32; 2]],
    rects: &[[u32; 4]],
    budget: &ResourceBudget,
) -> ImgResult<()> {
    if bayer_phase > 3 {
        return Err(ImgError::malformed(
            "DNG FixBadPixelsList bayer_phase must be in 0..=3",
            None,
        ));
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let planes = img.planes as usize;
    let live = (img.data.len() as u64)
        .checked_mul(4)
        .and_then(|v| v.checked_add((w * h) as u64))
        .ok_or_else(|| ImgError::overflow("dng_bad_pixel_mask_bytes", None, None))?;
    budget.check_alloc_bytes(live)?;
    let mut mask = try_alloc_vec_filled(w * h, 0u8, budget)?;
    let mut any_bad = false;

    for &[r, c] in points {
        if r < img.height && c < img.width {
            mask[(r as usize) * w + (c as usize)] = 1;
            any_bad = true;
        }
    }
    let px = w * h;
    let px_u64 = px as u64;
    let mut total_rect_area = 0u64;
    let mut covers_full_frame = false;
    for &[top, left, bottom, right] in rects {
        if top >= bottom || left >= right {
            return Err(ImgError::malformed(
                "DNG FixBadPixelsList contains empty or inverted rectangle",
                None,
            ));
        }
        let y0 = top.min(img.height);
        let y1 = bottom.min(img.height);
        let x0 = left.min(img.width);
        let x1 = right.min(img.width);
        if x0 < x1 && y0 < y1 {
            if x0 == 0 && y0 == 0 && x1 == img.width && y1 == img.height {
                covers_full_frame = true;
            }
            let area = u64::from(x1 - x0).saturating_mul(u64::from(y1 - y0));
            total_rect_area = total_rect_area.saturating_add(area);
        }
    }
    if covers_full_frame {
        mask.fill(1);
        any_bad = true;
    } else if total_rect_area > px_u64 {
        // O(R + W*H) 2D difference array prevents quadratic/cubic memset storms from
        // heavily overlapping near-full-frame rectangles.
        if rects.len() > i32::MAX as usize {
            return Err(ImgError::overflow(
                "dng_bad_pixel_rect_count",
                Some(rects.len() as u64),
                None,
            ));
        }
        let diff_bytes = px_u64
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("dng_bad_pixel_diff_bytes", Some(px_u64), Some(4)))?;
        let diff_live = live
            .checked_add(diff_bytes)
            .ok_or_else(|| ImgError::overflow("dng_bad_pixel_diff_live", None, None))?;
        budget.check_alloc_bytes(diff_live)?;
        let mut diff = try_alloc_vec_filled(px, 0i32, budget)?;
        for &[top, left, bottom, right] in rects {
            let y0 = top.min(img.height) as usize;
            let y1 = bottom.min(img.height) as usize;
            let x0 = left.min(img.width) as usize;
            let x1 = right.min(img.width) as usize;
            if x0 < x1 && y0 < y1 {
                diff[y0 * w + x0] += 1;
                if x1 < w {
                    diff[y0 * w + x1] -= 1;
                }
                if y1 < h {
                    diff[y1 * w + x0] -= 1;
                    if x1 < w {
                        diff[y1 * w + x1] += 1;
                    }
                }
            }
        }
        for y in 0..h {
            let row = y * w;
            let mut run = 0i32;
            for x in 0..w {
                let mut v = diff[row + x];
                if y > 0 {
                    v += diff[row - w + x];
                }
                diff[row + x] = v;
                run += v;
                if run > 0 {
                    mask[row + x] = 1;
                    any_bad = true;
                }
            }
        }
    } else if total_rect_area > 0 {
        for &[top, left, bottom, right] in rects {
            let y0 = top.min(img.height) as usize;
            let y1 = bottom.min(img.height) as usize;
            let x0 = left.min(img.width) as usize;
            let x1 = right.min(img.width) as usize;
            if x0 < x1 && y0 < y1 {
                for y in y0..y1 {
                    mask[y * w + x0..y * w + x1].fill(1);
                }
                any_bad = true;
            }
        }
    }
    if !any_bad {
        return Ok(());
    }
    for p in 0..planes {
        inpaint_bad_plane(img, p, &mask, bayer_phase, planes == 1);
    }
    Ok(())
}

/// DNG `BayerPhase` `0..=3`: `0 = GRBG`, `1 = RGGB`, `2 = BGGR`, `3 = GBRG`.
#[inline]
fn is_bayer_green(x: usize, y: usize, bayer_phase: u32) -> bool {
    let green_parity = match bayer_phase {
        0 | 3 => 0,
        _ => 1,
    };
    ((x ^ y) & 1) == green_parity
}

fn inpaint_bad_plane(
    img: &mut OpcodeImage,
    p: usize,
    mask: &[u8],
    bayer_phase: u32,
    is_bayer: bool,
) {
    let w = img.width as usize;
    let h = img.height as usize;
    let planes = img.planes as usize;
    // `mask` stays immutable so repaired pixels never contaminate subsequent neighbors.
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] == 0 {
                continue;
            }
            let green = is_bayer && is_bayer_green(x, y, bayer_phase);
            let mut sum = 0.0f64;
            let mut count = 0u32;
            for radius in 1isize..=6 {
                if is_bayer && !green && (radius & 1) != 0 {
                    continue;
                }
                for dy in -radius..=radius {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= h as isize {
                        continue;
                    }
                    for dx in -radius..=radius {
                        if dx.abs().max(dy.abs()) != radius {
                            continue;
                        }
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= w as isize {
                            continue;
                        }
                        let (ux, uy) = (nx as usize, ny as usize);
                        if is_bayer {
                            if green {
                                if !is_bayer_green(ux, uy, bayer_phase) {
                                    continue;
                                }
                            } else if ((ux ^ x) & 1) != 0 || ((uy ^ y) & 1) != 0 {
                                continue;
                            }
                        }
                        if mask[uy * w + ux] == 0 {
                            sum += f64::from(img.data[(uy * w + ux) * planes + p]);
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    break;
                }
            }
            if count > 0 {
                img.data[(y * w + x) * planes + p] = (sum / f64::from(count)) as f32;
            }
        }
    }
}

fn apply_trim_bounds(
    img: &mut OpcodeImage,
    top: u32,
    left: u32,
    bottom: u32,
    right: u32,
) -> ImgResult<()> {
    if top >= bottom || left >= right || bottom > img.height || right > img.width {
        return Err(ImgError::malformed(
            "DNG TrimBounds is empty or exceeds current image dimensions",
            None,
        ));
    }
    let nw = right - left;
    let nh = bottom - top;
    let planes = img.planes as usize;
    let old_stride = (img.width as usize) * planes;
    let new_stride = (nw as usize) * planes;
    let left_off = (left as usize) * planes;
    for (dy, y) in (top..bottom).enumerate() {
        let src = (y as usize) * old_stride + left_off;
        let dst = dy * new_stride;
        if src != dst {
            img.data.copy_within(src..src + new_stride, dst);
        }
    }
    img.data.truncate(new_stride * (nh as usize));
    img.width = nw;
    img.height = nh;
    img.trim_origin.0 = img.trim_origin.0.saturating_add(top);
    img.trim_origin.1 = img.trim_origin.1.saturating_add(left);
    Ok(())
}

fn apply_map_table(
    img: &mut OpcodeImage,
    area: OpcodeAreaSpec,
    table: &[u16],
    raw_scale: f32,
) -> ImgResult<()> {
    area.validate_for_image(img.width, img.height, img.planes)?;
    if table.is_empty() || table.len() > MAX_MAP_TABLE_ENTRIES as usize {
        return Err(ImgError::malformed(
            "DNG MapTable length must be in 1..=65536",
            None,
        ));
    }
    let w = img.width as usize;
    let planes = img.planes as usize;
    let last = table.len() - 1;
    let inv_scale = 1.0 / raw_scale;
    for y in (area.top as usize..area.bottom as usize).step_by(area.row_pitch as usize) {
        let row_off = y * w * planes;
        for x in (area.left as usize..area.right as usize).step_by(area.col_pitch as usize) {
            let base = row_off + x * planes + area.plane as usize;
            for v in &mut img.data[base..base + area.planes as usize] {
                let clamped = if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let idx = ((clamped * raw_scale).round() as usize).min(last);
                *v = f32::from(table[idx]) * inv_scale;
            }
        }
    }
    Ok(())
}

fn apply_map_polynomial(
    img: &mut OpcodeImage,
    area: OpcodeAreaSpec,
    coeffs: &[f64],
) -> ImgResult<()> {
    area.validate_for_image(img.width, img.height, img.planes)?;
    if coeffs.is_empty() || coeffs.len() > (MAX_MAP_POLY_DEGREE as usize + 1) {
        return Err(ImgError::malformed(
            "DNG MapPolynomial coefficient count must be in 1..=9",
            None,
        ));
    }
    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err(ImgError::malformed(
            "DNG MapPolynomial contains non-finite coefficient",
            None,
        ));
    }
    let w = img.width as usize;
    let planes = img.planes as usize;
    for y in (area.top as usize..area.bottom as usize).step_by(area.row_pitch as usize) {
        let row_off = y * w * planes;
        for x in (area.left as usize..area.right as usize).step_by(area.col_pitch as usize) {
            let base = row_off + x * planes + area.plane as usize;
            for v in &mut img.data[base..base + area.planes as usize] {
                let xf = if v.is_finite() {
                    f64::from(v.clamp(0.0, 1.0))
                } else {
                    0.0
                };
                let mut acc = 0.0f64;
                for &c in coeffs.iter().rev() {
                    acc = acc * xf + c;
                }
                *v = if acc.is_nan() {
                    0.0
                } else {
                    acc.clamp(0.0, 1.0) as f32
                };
            }
        }
    }
    Ok(())
}

fn validate_gain_map_layout(
    gm: &GainMapOpcode,
    width: u32,
    height: u32,
    num_planes: u32,
) -> ImgResult<()> {
    gm.area.validate_for_image(width, height, num_planes)?;
    if gm.map_points_v == 0
        || gm.map_points_h == 0
        || (gm.map_planes != 1 && gm.map_planes != gm.area.planes)
    {
        return Err(ImgError::malformed("invalid DNG GainMap dimensions", None));
    }
    let expected = u64::from(gm.map_points_v)
        .checked_mul(u64::from(gm.map_points_h))
        .and_then(|v| v.checked_mul(u64::from(gm.map_planes)))
        .ok_or_else(|| ImgError::overflow("dng_gain_map_entries", None, None))?;
    if gm.gains.len() as u64 != expected {
        return Err(ImgError::malformed_bounds(
            "DNG GainMap gains slice length mismatch",
            None,
            expected,
            gm.gains.len() as u64,
        ));
    }
    if !gm.map_spacing_v.is_finite()
        || !gm.map_spacing_h.is_finite()
        || !gm.map_origin_v.is_finite()
        || !gm.map_origin_h.is_finite()
        || (gm.map_points_v > 1 && gm.map_spacing_v <= 0.0)
        || (gm.map_points_h > 1 && gm.map_spacing_h <= 0.0)
    {
        return Err(ImgError::malformed(
            "invalid DNG GainMap spacing or origin",
            None,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct GainMapHSpan {
    h0: usize,
    h1: usize,
    start: usize,
    end: usize,
}

#[inline]
fn apply_gain_map_span_slice(
    row: &mut [f32],
    fx: &[f32],
    params: &[f32; 6],
    stride: usize,
    simd_enabled: bool,
) {
    #[cfg(feature = "simd")]
    if simd_enabled {
        libimg_simd::dng_gain_map_span_f32(row, fx, params, stride);
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = simd_enabled;
    let [g00, dg0, g01, dg1, fy, _] = *params;
    for (i, &f) in fx.iter().enumerate() {
        let top = g00 + f * dg0;
        let bot = g01 + f * dg1;
        let gain = top + fy * (bot - top);
        let v = &mut row[i * stride];
        *v = clamp_finite_sample(*v * gain);
    }
}

fn fill_gain_map_h_spans(
    gm: &GainMapOpcode,
    col_start: usize,
    fx_out: &mut [f32],
    spans_out: &mut [GainMapHSpan],
    inv_w: f64,
    inv_sh: f64,
) -> usize {
    let mh = gm.map_points_h as usize;
    let col_pitch = gm.area.col_pitch as usize;
    let max_h = (mh - 1) as f64;
    let mut n_spans = 0usize;
    for (i, fx_slot) in fx_out.iter_mut().enumerate() {
        let dx = ((col_start + i) * col_pitch) as u32;
        let rel_h = f64::from(dx) * inv_w;
        let gx = if mh > 1 {
            clamp_coord((rel_h - gm.map_origin_h) * inv_sh, max_h)
        } else {
            0.0
        };
        let h0 = gx.floor() as usize;
        let h1 = (h0 + 1).min(mh - 1);
        *fx_slot = (gx - h0 as f64) as f32;
        if n_spans > 0 && spans_out[n_spans - 1].h0 == h0 {
            spans_out[n_spans - 1].end = i + 1;
        } else {
            spans_out[n_spans] = GainMapHSpan {
                h0,
                h1,
                start: i,
                end: i + 1,
            };
            n_spans += 1;
        }
    }
    n_spans
}

fn apply_gain_map_strip(
    img: &mut OpcodeImage,
    gm: &GainMapOpcode,
    col_start: usize,
    fx: &[f32],
    spans: &[GainMapHSpan],
    v_scales: (f64, f64),
    simd_enabled: bool,
) {
    let (inv_h, inv_sv) = v_scales;
    let w = img.width as usize;
    let planes = img.planes as usize;
    let mv = gm.map_points_v as usize;
    let mh = gm.map_points_h as usize;
    let mp = gm.map_planes as usize;
    let col_pitch = gm.area.col_pitch as usize;
    let stride = col_pitch.saturating_mul(planes);
    let left_base =
        (gm.area.left as usize + col_start * col_pitch) * planes + gm.area.plane as usize;
    let area_planes = gm.area.planes as usize;
    let max_v = (mv - 1) as f64;

    for y in (gm.area.top..gm.area.bottom).step_by(gm.area.row_pitch as usize) {
        let rel_v = f64::from(y - gm.area.top) * inv_h;
        let gy = if mv > 1 {
            clamp_coord((rel_v - gm.map_origin_v) * inv_sv, max_v)
        } else {
            0.0
        };
        let v0 = gy.floor() as usize;
        let v1 = (v0 + 1).min(mv - 1);
        let fy = (gy - v0 as f64) as f32;
        let row_base = (y as usize) * w * planes + left_base;
        let gr0 = v0 * mh * mp;
        let gr1 = v1 * mh * mp;

        for sp in spans {
            let span_fx = &fx[sp.start..sp.end];
            let span_base = row_base + sp.start * stride;
            let span_len = (sp.end - sp.start - 1) * stride + 1;
            for dp in 0..area_planes {
                let gp = if mp == 1 { 0 } else { dp };
                let g00 = gm.gains[gr0 + sp.h0 * mp + gp];
                let g10 = gm.gains[gr0 + sp.h1 * mp + gp];
                let g01 = gm.gains[gr1 + sp.h0 * mp + gp];
                let g11 = gm.gains[gr1 + sp.h1 * mp + gp];
                let params = [g00, g10 - g00, g01, g11 - g01, fy, MAX_OPCODE_SAMPLE];
                let off = span_base + dp;
                apply_gain_map_span_slice(
                    &mut img.data[off..off + span_len],
                    span_fx,
                    &params,
                    stride,
                    simd_enabled,
                );
            }
        }
    }
}

fn apply_gain_map(
    img: &mut OpcodeImage,
    gm: &GainMapOpcode,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<()> {
    validate_gain_map_layout(gm, img.width, img.height, img.planes)?;

    if gm.gains.iter().any(|&g| !g.is_finite() || g < 0.0) {
        return Err(ImgError::malformed(
            "DNG GainMap gains must be finite and >= 0.0",
            None,
        ));
    }

    let mv = gm.map_points_v as usize;
    let mh = gm.map_points_h as usize;
    let area_h = gm.area.bottom - gm.area.top;
    let area_w = gm.area.right - gm.area.left;
    let n_cols = gm.area.sampled_cols() as usize;
    if n_cols == 0 || area_h == 0 {
        return Ok(());
    }
    let inv_h = if area_h > 1 {
        1.0 / f64::from(area_h - 1)
    } else {
        0.0
    };
    let inv_w = if area_w > 1 {
        1.0 / f64::from(area_w - 1)
    } else {
        0.0
    };
    let inv_sv = if mv > 1 { 1.0 / gm.map_spacing_v } else { 0.0 };
    let inv_sh = if mh > 1 { 1.0 / gm.map_spacing_h } else { 0.0 };

    // Because `gx` is monotonically non-decreasing in `x`, there are at most `mh.min(n_cols)` spans.
    let max_spans = mh.min(n_cols);
    let img_bytes = (img.data.len() as u64).saturating_mul(4);
    let scratch_bytes = (n_cols as u64).saturating_mul(4).saturating_add(
        (max_spans as u64).saturating_mul(core::mem::size_of::<GainMapHSpan>() as u64),
    );
    let zero_span = GainMapHSpan {
        h0: 0,
        h1: 0,
        start: 0,
        end: 0,
    };

    if n_cols <= 65_536
        && img_bytes.saturating_add(scratch_bytes) <= budget.max_live_bytes
        && let Ok(mut fx) = try_alloc_vec_filled(n_cols, 0.0_f32, budget)
        && let Ok(mut spans) = try_alloc_vec_filled(max_spans, zero_span, budget)
    {
        let n_spans = fill_gain_map_h_spans(gm, 0, &mut fx, &mut spans, inv_w, inv_sh);
        apply_gain_map_strip(
            img,
            gm,
            0,
            &fx,
            &spans[..n_spans],
            (inv_h, inv_sv),
            simd_enabled,
        );
        return Ok(());
    }

    // Zero-heap fallback for tight budgets or very wide rows.
    const TILE_COLS: usize = 256;
    let mut fx = [0.0_f32; TILE_COLS];
    let mut spans = [zero_span; TILE_COLS];
    let mut col_start = 0usize;
    while col_start < n_cols {
        let tc = (n_cols - col_start).min(TILE_COLS);
        let n_spans = fill_gain_map_h_spans(
            gm,
            col_start,
            &mut fx[..tc],
            &mut spans[..tc],
            inv_w,
            inv_sh,
        );
        apply_gain_map_strip(
            img,
            gm,
            col_start,
            &fx[..tc],
            &spans[..n_spans],
            (inv_h, inv_sv),
            simd_enabled,
        );
        col_start += tc;
    }
    Ok(())
}

fn apply_row_op(
    img: &mut OpcodeImage,
    area: OpcodeAreaSpec,
    vals: &[f32],
    is_scale: bool,
) -> ImgResult<()> {
    area.validate_for_image(img.width, img.height, img.planes)?;
    let expected = area.sampled_rows() as usize;
    if vals.len() != expected {
        return Err(ImgError::malformed_bounds(
            "DNG per-row opcode length mismatch",
            None,
            expected as u64,
            vals.len() as u64,
        ));
    }
    let w = img.width as usize;
    let planes = img.planes as usize;
    for (ri, y) in (area.top as usize..area.bottom as usize)
        .step_by(area.row_pitch as usize)
        .enumerate()
    {
        let k = vals[ri];
        if !k.is_finite() {
            return Err(ImgError::malformed(
                "DNG per-row opcode contains non-finite value",
                None,
            ));
        }
        let row_off = y * w * planes;
        for x in (area.left as usize..area.right as usize).step_by(area.col_pitch as usize) {
            let base = row_off + x * planes + area.plane as usize;
            for v in &mut img.data[base..base + area.planes as usize] {
                *v = clamp_finite_sample(if is_scale { *v * k } else { *v + k });
            }
        }
    }
    Ok(())
}

fn apply_col_op(
    img: &mut OpcodeImage,
    area: OpcodeAreaSpec,
    vals: &[f32],
    is_scale: bool,
) -> ImgResult<()> {
    area.validate_for_image(img.width, img.height, img.planes)?;
    let expected = area.sampled_cols() as usize;
    if vals.len() != expected {
        return Err(ImgError::malformed_bounds(
            "DNG per-column opcode length mismatch",
            None,
            expected as u64,
            vals.len() as u64,
        ));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(ImgError::malformed(
            "DNG per-column opcode contains non-finite value",
            None,
        ));
    }
    let w = img.width as usize;
    let planes = img.planes as usize;
    for y in (area.top as usize..area.bottom as usize).step_by(area.row_pitch as usize) {
        let row_off = y * w * planes;
        for (ci, x) in (area.left as usize..area.right as usize)
            .step_by(area.col_pitch as usize)
            .enumerate()
        {
            let k = vals[ci];
            let base = row_off + x * planes + area.plane as usize;
            for v in &mut img.data[base..base + area.planes as usize] {
                *v = clamp_finite_sample(if is_scale { *v * k } else { *v + k });
            }
        }
    }
    Ok(())
}

#[inline]
fn clamp_finite_sample(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, MAX_OPCODE_SAMPLE)
    }
}
