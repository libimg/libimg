//! Strict, budget-gated ICC.1 v2/v4 binary profile parser and ICC.1 v4.4 matrix-shaper encoder.
//!
//! References: ICC.1:2022 (v4.4) §7 (header & tag table), §9 (tag definitions),
//! §10 (`cicpType`, `curveType`, `lut8Type`, `lut16Type`, `lutAtoBType`, `lutBtoAType`,
//! `multiLocalizedUnicodeType`, `parametricCurveType`, `s15Fixed16ArrayType`, `XYZType`),
//! and ICC.1:2001-04 (v2.4) for legacy v2 profiles.

use std::sync::Arc;

use libimg_core::{Cicp, ImgError, ImgResult, ResourceBudget};

use super::curve::{ParametricCurve, ToneCurve};
use super::math::{CicpTransfer, D50_S15, decode_s15_fixed16, encode_s15_fixed16, is_mat3_finite};
use super::{
    ICC_HEADER_LEN, LiveBudget, MAX_ICC_CLUT_SAMPLES, MAX_ICC_TAGS, MAX_ICC_TRC_ENTRIES,
    ProfileColorSpace, RenderingIntent,
};

/// Minimum length of an ICC profile with header (128 B) + tag count (4 B).
const ICC_MIN_PROFILE_LEN: usize = ICC_HEADER_LEN + 4;
/// Byte size of one ICC tag table entry (`signature`, `offset`, `size`).
const ICC_TAG_ENTRY_LEN: usize = 12;
/// Fixed header size of `lutAtoBType` (`mAB `) and `lutBtoAType` (`mBA `).
const MAB_HEADER_LEN: usize = 32;
/// Maximum input/output channels supported for RGB/Gray/CMYK <-> PCS (XYZ/Lab) LUTs.
pub(super) const MAX_LUT_CHANNELS: usize = 4;
/// Fallback `curv` entry count when encoding non-parametric CICP transfer functions (e.g. PQ/HLG).
const CICP_FALLBACK_CURV_LEN: usize = 1024;

/// ICC Profile Connection Space (ICC.1:2022 §7.2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PcsSpace {
    Xyz,
    Lab,
}

/// Compact, budget-checked 1D/ND LUT sample storage (`u8` or `u16`).
#[derive(Debug, Clone)]
pub(super) enum LutStore {
    U8(Arc<Vec<u8>>),
    U16(Arc<Vec<u16>>),
}

impl LutStore {
    #[inline]
    pub(super) fn sample_norm(&self, idx: usize) -> f32 {
        match self {
            Self::U8(v) => f32::from(v[idx]) * (1.0 / 255.0),
            Self::U16(v) => f32::from(v[idx]) * (1.0 / 65535.0),
        }
    }
}

/// Parsed `lut8Type` (`mft1`) or `lut16Type` (`mft2`) tag (ICC.1:2022 §10.10–10.11).
#[derive(Debug, Clone)]
pub(super) struct LegacyLut {
    pub is_lut16: bool,
    pub in_channels: usize,
    pub out_channels: usize,
    pub grid_points: usize,
    pub matrix: [[f64; 3]; 3],
    pub num_in_entries: usize,
    pub num_out_entries: usize,
    pub input_table: LutStore,
    pub clut: LutStore,
    pub output_table: LutStore,
}

/// Parsed `mAB ` / `mBA ` CLUT element.
#[derive(Debug, Clone)]
pub(super) struct MultiClut {
    pub grid: [usize; MAX_LUT_CHANNELS],
    pub store: LutStore,
}

/// Parsed `lutAtoBType` (`mAB `) or `lutBtoAType` (`mBA `) tag (ICC.1:2022 §10.12–10.13).
#[derive(Debug, Clone)]
pub(super) struct MultiLut {
    pub in_channels: usize,
    pub out_channels: usize,
    pub b_curves: Vec<Arc<ToneCurve>>,
    pub matrix: Option<([[f64; 3]; 3], [f64; 3])>,
    pub m_curves: Option<Vec<Arc<ToneCurve>>>,
    pub clut: Option<MultiClut>,
    pub a_curves: Option<Vec<Arc<ToneCurve>>>,
}

/// Parsed `A2B*` or `B2A*` LUT tag.
#[derive(Debug, Clone)]
pub(super) enum LutTag {
    Legacy(LegacyLut),
    Multi(MultiLut),
}

impl LutTag {
    /// Returns `true` when `PCS == Lab` uses legacy ICC v2 16-bit Lab encoding (`lut16Type`).
    #[inline]
    pub(super) const fn uses_v2_lab_encoding(&self) -> bool {
        matches!(self, Self::Legacy(l) if l.is_lut16)
    }
}

/// Validated internal representation of an ICC v2/v4 or built-in/CICP profile.
#[derive(Debug, Clone)]
pub(super) struct ParsedProfile {
    pub major_version: u8,
    pub color_space: ProfileColorSpace,
    pub pcs: PcsSpace,
    pub rendering_intent: RenderingIntent,
    /// Header PCS illuminant XYZ (bytes 68..80, nominally D50).
    pub illuminant: [f64; 3],
    /// `wtpt` media white point tag, if present.
    pub media_white_point: Option<[f64; 3]>,
    /// `chad` chromatic adaptation `3×3` matrix tag (actual illuminant -> PCS D50), if present.
    pub chad: Option<[[f64; 3]; 3]>,
    pub red_colorant: Option<[f64; 3]>,
    pub green_colorant: Option<[f64; 3]>,
    pub blue_colorant: Option<[f64; 3]>,
    pub red_trc: Option<Arc<ToneCurve>>,
    pub green_trc: Option<Arc<ToneCurve>>,
    pub blue_trc: Option<Arc<ToneCurve>>,
    pub gray_trc: Option<Arc<ToneCurve>>,
    pub cicp: Option<Cicp>,
    /// `[A2B0 (perceptual), A2B1 (colorimetric), A2B2 (saturation)]`.
    pub a_to_b: [Option<Arc<LutTag>>; 3],
    /// `[B2A0 (perceptual), B2A1 (colorimetric), B2A2 (saturation)]`.
    pub b_to_a: [Option<Arc<LutTag>>; 3],
    /// Short ASCII description used only when encoding built-in/parametric profiles.
    pub description: &'static str,
}

impl ParsedProfile {
    pub(super) fn has_lut(&self) -> bool {
        self.a_to_b.iter().any(Option::is_some) || self.b_to_a.iter().any(Option::is_some)
    }

    pub(super) fn is_matrix_shaper(&self) -> bool {
        match self.color_space {
            ProfileColorSpace::Rgb => {
                self.pcs == PcsSpace::Xyz
                    && self.red_colorant.is_some()
                    && self.green_colorant.is_some()
                    && self.blue_colorant.is_some()
                    && self.red_trc.is_some()
                    && self.green_trc.is_some()
                    && self.blue_trc.is_some()
            }
            ProfileColorSpace::Gray => self.gray_trc.is_some(),
            ProfileColorSpace::Cmyk => false,
        }
    }

    pub(super) fn effective_cicp_transfer(&self) -> Option<CicpTransfer> {
        self.cicp
            .and_then(|c| CicpTransfer::from_code(c.transfer_characteristics))
    }

    pub(super) fn select_a_to_b(&self, intent: RenderingIntent) -> Option<&Arc<LutTag>> {
        select_lut_for_intent(&self.a_to_b, intent)
    }

    pub(super) fn select_b_to_a(&self, intent: RenderingIntent) -> Option<&Arc<LutTag>> {
        select_lut_for_intent(&self.b_to_a, intent)
    }
}

fn select_lut_for_intent(
    luts: &[Option<Arc<LutTag>>; 3],
    intent: RenderingIntent,
) -> Option<&Arc<LutTag>> {
    let order = match intent {
        RenderingIntent::Perceptual => [0, 1, 2],
        RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric => [1, 0, 2],
        RenderingIntent::Saturation => [2, 0, 1],
    };
    for idx in order {
        if let Some(ref lut) = luts[idx] {
            return Some(lut);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct TagSpan {
    offset: usize,
    size: usize,
}

#[derive(Default)]
struct KnownTags {
    wtpt: Option<TagSpan>,
    chad: Option<TagSpan>,
    r_xyz: Option<TagSpan>,
    g_xyz: Option<TagSpan>,
    b_xyz: Option<TagSpan>,
    r_trc: Option<TagSpan>,
    g_trc: Option<TagSpan>,
    b_trc: Option<TagSpan>,
    k_trc: Option<TagSpan>,
    cicp: Option<TagSpan>,
    a_to_b: [Option<TagSpan>; 3],
    b_to_a: [Option<TagSpan>; 3],
}

/// Parse and validate a raw ICC v2/v4 profile under `budget` and `live`.
///
/// The caller must already have checked `bytes.len()` against `max_metadata_bytes` and
/// charged `bytes.len()` into `live` for the retained raw `Arc<[u8]>`.
pub(super) fn parse_icc_profile(
    bytes: &[u8],
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<ParsedProfile> {
    let declared_size = validate_header_bounds(bytes)?;
    let data = &bytes[..declared_size];

    let major_version = data[8];
    if major_version != 2 && major_version != 4 {
        return Err(ImgError::unsupported(
            format!("unsupported ICC profile major version {major_version} (expected 2 or 4)"),
            Some(8),
        ));
    }

    let device_class = read_sig(data, 12);
    match &device_class {
        b"scnr" | b"mntr" | b"prtr" | b"spac" | b"abst" => {}
        b"link" | b"nmcl" => {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported ICC profile/device class '{}'",
                    fmt_sig(device_class)
                ),
                Some(12),
            ));
        }
        _ => {
            return Err(ImgError::malformed(
                format!(
                    "invalid ICC profile/device class '{}'",
                    fmt_sig(device_class)
                ),
                Some(12),
            ));
        }
    }

    let color_space_sig = read_sig(data, 16);
    let color_space = match &color_space_sig {
        b"RGB " => ProfileColorSpace::Rgb,
        b"GRAY" => ProfileColorSpace::Gray,
        b"CMYK" => ProfileColorSpace::Cmyk,
        b"XYZ " | b"Lab " | b"Luv " | b"YCbr" | b"Yxy " | b"HSV " | b"HLS " | b"CMY " | b"2CLR"
        | b"3CLR" | b"4CLR" | b"5CLR" | b"6CLR" | b"7CLR" | b"8CLR" | b"9CLR" | b"ACLR"
        | b"BCLR" | b"CCLR" | b"DCLR" | b"ECLR" | b"FCLR" => {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported ICC data color space '{}' (only RGB, Gray, and CMYK are supported)",
                    fmt_sig(color_space_sig)
                ),
                Some(16),
            ));
        }
        _ => {
            return Err(ImgError::malformed(
                format!(
                    "invalid ICC data color space signature '{}'",
                    fmt_sig(color_space_sig)
                ),
                Some(16),
            ));
        }
    };

    let pcs_sig = read_sig(data, 20);
    let pcs = match &pcs_sig {
        b"XYZ " => PcsSpace::Xyz,
        b"Lab " => PcsSpace::Lab,
        _ => {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported ICC PCS signature '{}' (expected XYZ or Lab)",
                    fmt_sig(pcs_sig)
                ),
                Some(20),
            ));
        }
    };

    let raw_intent = read_u32_be(data, 64);
    let rendering_intent = RenderingIntent::from_icc_u32(raw_intent).ok_or_else(|| {
        ImgError::malformed_bounds(
            "invalid ICC header rendering intent",
            Some(64),
            3,
            u64::from(raw_intent),
        )
    })?;

    let illuminant = read_xyz_raw(data, 68);
    if !illuminant.iter().all(|v| v.is_finite())
        || illuminant[0] <= 0.0
        || illuminant[1] <= 0.0
        || illuminant[2] <= 0.0
    {
        return Err(ImgError::malformed(
            "ICC header PCS illuminant must have strictly positive finite XYZ components",
            Some(68),
        ));
    }

    let known = parse_tag_table(data, budget, live)?;

    let media_white_point = known
        .wtpt
        .map(|s| parse_xyz_tag(data, s, "wtpt"))
        .transpose()?;
    if let Some(wp) = media_white_point
        && (wp[0] < 0.0 || wp[1] <= 0.0 || wp[2] < 0.0)
    {
        return Err(ImgError::malformed(
            "ICC wtpt tag must have non-negative X/Z and positive Y",
            known.wtpt.map(|s| s.offset as u64),
        ));
    }

    let chad = known.chad.map(|s| parse_chad_tag(data, s)).transpose()?;
    let red_colorant = known
        .r_xyz
        .map(|s| parse_xyz_tag(data, s, "rXYZ"))
        .transpose()?;
    let green_colorant = known
        .g_xyz
        .map(|s| parse_xyz_tag(data, s, "gXYZ"))
        .transpose()?;
    let blue_colorant = known
        .b_xyz
        .map(|s| parse_xyz_tag(data, s, "bXYZ"))
        .transpose()?;

    // Deduplicate shared `(offset, size)` TRC tags (e.g. symmetric rTRC/gTRC/bTRC).
    let mut trc_cache: [Option<(usize, usize, Arc<ToneCurve>)>; 4] = [None, None, None, None];
    let red_trc = parse_cached_trc(data, known.r_trc, &mut trc_cache, budget, live)?;
    let green_trc = parse_cached_trc(data, known.g_trc, &mut trc_cache, budget, live)?;
    let blue_trc = parse_cached_trc(data, known.b_trc, &mut trc_cache, budget, live)?;
    let gray_trc = parse_cached_trc(data, known.k_trc, &mut trc_cache, budget, live)?;

    let cicp = known.cicp.map(|s| parse_cicp_tag(data, s)).transpose()?;

    // Deduplicate shared `(offset, size)` LUT tags across rendering intents.
    let dev_ch = color_space.channels();
    let mut a2b_cache: [Option<(usize, usize, Arc<LutTag>)>; 3] = [None, None, None];
    let mut a_to_b: [Option<Arc<LutTag>>; 3] = [None, None, None];
    let a2b_spec = LutExpect {
        is_a_to_b: true,
        in_ch: dev_ch,
        out_ch: 3,
    };
    for (i, slot) in a_to_b.iter_mut().enumerate() {
        *slot = parse_cached_lut(
            data,
            known.a_to_b[i],
            a2b_spec,
            &mut a2b_cache,
            budget,
            live,
        )?;
    }

    let mut b2a_cache: [Option<(usize, usize, Arc<LutTag>)>; 3] = [None, None, None];
    let mut b_to_a: [Option<Arc<LutTag>>; 3] = [None, None, None];
    let b2a_spec = LutExpect {
        is_a_to_b: false,
        in_ch: 3,
        out_ch: dev_ch,
    };
    for (i, slot) in b_to_a.iter_mut().enumerate() {
        *slot = parse_cached_lut(
            data,
            known.b_to_a[i],
            b2a_spec,
            &mut b2a_cache,
            budget,
            live,
        )?;
    }

    let profile = ParsedProfile {
        major_version,
        color_space,
        pcs,
        rendering_intent,
        illuminant,
        media_white_point,
        chad,
        red_colorant,
        green_colorant,
        blue_colorant,
        red_trc,
        green_trc,
        blue_trc,
        gray_trc,
        cicp,
        a_to_b,
        b_to_a,
        description: "ICC Profile",
    };

    // Ensure the profile actually carries usable color-transform data for its color space.
    if !profile.is_matrix_shaper() && !profile.has_lut() {
        return Err(ImgError::malformed(
            format!(
                "ICC {color_space:?} profile is missing required matrix/TRC or A2B/B2A LUT tags"
            ),
            Some(ICC_HEADER_LEN as u64),
        ));
    }

    Ok(profile)
}

fn validate_header_bounds(bytes: &[u8]) -> ImgResult<usize> {
    if bytes.len() < ICC_MIN_PROFILE_LEN {
        return Err(ImgError::malformed(
            format!(
                "ICC profile truncated: {} bytes (minimum {ICC_MIN_PROFILE_LEN})",
                bytes.len()
            ),
            Some(0),
        ));
    }
    if &bytes[36..40] != b"acsp" {
        return Err(ImgError::malformed(
            "ICC profile missing 'acsp' signature at offset 36",
            Some(36),
        ));
    }
    let declared_u32 = read_u32_be(bytes, 0);
    let declared_size = usize::try_from(declared_u32).map_err(|_| {
        ImgError::overflow("icc_declared_size", Some(u64::from(declared_u32)), None)
    })?;
    if declared_size < ICC_MIN_PROFILE_LEN || declared_size > bytes.len() {
        return Err(ImgError::malformed(
            format!(
                "ICC profile declared size {declared_size} does not fit buffer length {}",
                bytes.len()
            ),
            Some(0),
        ));
    }
    Ok(declared_size)
}

fn parse_tag_table(
    data: &[u8],
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<KnownTags> {
    let tag_count_u32 = read_u32_be(data, ICC_HEADER_LEN);
    budget.check_ifd_entries(tag_count_u32)?;
    if tag_count_u32 > MAX_ICC_TAGS {
        return Err(ImgError::malformed_bounds(
            "ICC tag count exceeds maximum",
            Some(ICC_HEADER_LEN as u64),
            u64::from(MAX_ICC_TAGS),
            u64::from(tag_count_u32),
        ));
    }
    let tag_count = tag_count_u32 as usize;
    let table_bytes = tag_count
        .checked_mul(ICC_TAG_ENTRY_LEN)
        .ok_or_else(|| ImgError::overflow("icc_tag_table_bytes", Some(tag_count as u64), None))?;
    let table_end = ICC_MIN_PROFILE_LEN
        .checked_add(table_bytes)
        .ok_or_else(|| ImgError::overflow("icc_tag_table_end", Some(table_bytes as u64), None))?;
    if table_end > data.len() {
        return Err(ImgError::malformed_bounds(
            "ICC tag table extends past declared profile size",
            Some(ICC_HEADER_LEN as u64),
            data.len() as u64,
            table_end as u64,
        ));
    }

    let mut sigs = live.alloc_vec::<u32>(tag_count)?;
    let mut ranges = live.alloc_vec::<(usize, usize)>(tag_count)?;
    let mut known = KnownTags::default();

    for i in 0..tag_count {
        let entry_off = ICC_MIN_PROFILE_LEN + i * ICC_TAG_ENTRY_LEN;
        let sig = read_sig(data, entry_off);
        let offset_u32 = read_u32_be(data, entry_off + 4);
        let size_u32 = read_u32_be(data, entry_off + 8);
        let offset = offset_u32 as usize;
        let size = size_u32 as usize;

        budget.check_chunk_bytes(u64::from(size_u32))?;
        if offset < table_end {
            return Err(ImgError::malformed(
                format!(
                    "ICC tag '{}' offset {offset} overlaps header/tag table (ends at {table_end})",
                    fmt_sig(sig)
                ),
                Some(entry_off as u64),
            ));
        }
        let end = offset.checked_add(size).ok_or_else(|| {
            ImgError::overflow(
                "icc_tag_end",
                Some(u64::from(offset_u32)),
                Some(u64::from(size_u32)),
            )
        })?;
        if end > data.len() {
            return Err(ImgError::malformed_bounds(
                format!(
                    "ICC tag '{}' extends past declared profile size",
                    fmt_sig(sig)
                ),
                Some(entry_off as u64),
                data.len() as u64,
                end as u64,
            ));
        }

        sigs.push(u32::from_be_bytes(sig));
        ranges.push((offset, end));
        let span = TagSpan { offset, size };
        match &sig {
            b"wtpt" => known.wtpt = Some(span),
            b"chad" => known.chad = Some(span),
            b"rXYZ" => known.r_xyz = Some(span),
            b"gXYZ" => known.g_xyz = Some(span),
            b"bXYZ" => known.b_xyz = Some(span),
            b"rTRC" => known.r_trc = Some(span),
            b"gTRC" => known.g_trc = Some(span),
            b"bTRC" => known.b_trc = Some(span),
            b"kTRC" => known.k_trc = Some(span),
            b"cicp" => known.cicp = Some(span),
            b"A2B0" => known.a_to_b[0] = Some(span),
            b"A2B1" => known.a_to_b[1] = Some(span),
            b"A2B2" => known.a_to_b[2] = Some(span),
            b"B2A0" => known.b_to_a[0] = Some(span),
            b"B2A1" => known.b_to_a[1] = Some(span),
            b"B2A2" => known.b_to_a[2] = Some(span),
            _ => {}
        }
    }

    // ICC.1 §7.3.1: every tag signature in the tag table must be unique (O(n log n)).
    libimg_core::sort_unstable_compact(&mut sigs);
    for pair in sigs.windows(2) {
        if pair[0] == pair[1] {
            let dup = pair[0].to_be_bytes();
            return Err(ImgError::malformed(
                format!("duplicate ICC tag signature '{}'", fmt_sig(dup)),
                Some(ICC_MIN_PROFILE_LEN as u64),
            ));
        }
    }
    // ICC.1 §7.3.1: distinct tags may share an identical `(offset, size)` element, but must not
    // partially overlap one another (O(n log n)).
    libimg_core::sort_unstable_compact(&mut ranges);
    let mut prev: Option<(usize, usize)> = None;
    for &(start, end) in &ranges {
        if let Some((ps, pe)) = prev
            && start < pe
            && !(start == ps && end == pe)
        {
            return Err(ImgError::malformed(
                format!(
                    "ICC tag data elements partially overlap: [{ps}, {pe}) and [{start}, {end})"
                ),
                Some(start as u64),
            ));
        }
        prev = Some((start, end));
    }
    let tmp_bytes = (tag_count * (size_of::<u32>() + size_of::<(usize, usize)>())) as u64;
    drop(sigs);
    drop(ranges);
    live.release(tmp_bytes);

    Ok(known)
}

fn parse_xyz_tag(data: &[u8], span: TagSpan, label: &str) -> ImgResult<[f64; 3]> {
    let slice = &data[span.offset..span.offset + span.size];
    if slice.len() < 20 {
        return Err(ImgError::malformed_bounds(
            format!("ICC {label} XYZType tag truncated"),
            Some(span.offset as u64),
            20,
            slice.len() as u64,
        ));
    }
    if &slice[0..4] != b"XYZ " {
        return Err(ImgError::malformed(
            format!(
                "ICC {label} tag expected 'XYZ ' type, got '{}'",
                fmt_sig(read_sig(slice, 0))
            ),
            Some(span.offset as u64),
        ));
    }
    Ok(read_xyz_raw(slice, 8))
}

fn parse_chad_tag(data: &[u8], span: TagSpan) -> ImgResult<[[f64; 3]; 3]> {
    let slice = &data[span.offset..span.offset + span.size];
    if slice.len() < 44 {
        return Err(ImgError::malformed_bounds(
            "ICC chad sf32 tag truncated",
            Some(span.offset as u64),
            44,
            slice.len() as u64,
        ));
    }
    if &slice[0..4] != b"sf32" {
        return Err(ImgError::malformed(
            format!(
                "ICC chad tag expected 'sf32' type, got '{}'",
                fmt_sig(read_sig(slice, 0))
            ),
            Some(span.offset as u64),
        ));
    }
    let m = read_mat3_s15(slice, 8);
    if !is_mat3_finite(&m) {
        return Err(ImgError::malformed(
            "ICC chad matrix contains non-finite entries",
            Some(span.offset as u64),
        ));
    }
    Ok(m)
}

fn parse_cicp_tag(data: &[u8], span: TagSpan) -> ImgResult<Cicp> {
    let slice = &data[span.offset..span.offset + span.size];
    if slice.len() < 12 {
        return Err(ImgError::malformed_bounds(
            "ICC cicp tag truncated",
            Some(span.offset as u64),
            12,
            slice.len() as u64,
        ));
    }
    if &slice[0..4] != b"cicp" {
        return Err(ImgError::malformed(
            format!(
                "ICC cicp tag expected 'cicp' type, got '{}'",
                fmt_sig(read_sig(slice, 0))
            ),
            Some(span.offset as u64),
        ));
    }
    let full_range_byte = slice[11];
    if full_range_byte > 1 {
        return Err(ImgError::malformed_bounds(
            "ICC cicp video_full_range_flag must be 0 or 1",
            Some((span.offset + 11) as u64),
            1,
            u64::from(full_range_byte),
        ));
    }
    Ok(Cicp {
        color_primaries: slice[8],
        transfer_characteristics: slice[9],
        matrix_coefficients: slice[10],
        full_range: full_range_byte == 1,
    })
}

fn parse_cached_trc(
    data: &[u8],
    span: Option<TagSpan>,
    cache: &mut [Option<(usize, usize, Arc<ToneCurve>)>; 4],
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Option<Arc<ToneCurve>>> {
    let Some(span) = span else {
        return Ok(None);
    };
    for entry in cache.iter().flatten() {
        if entry.0 == span.offset && entry.1 == span.size {
            return Ok(Some(Arc::clone(&entry.2)));
        }
    }
    let slice = &data[span.offset..span.offset + span.size];
    let (curve, _) = parse_curve_element(slice, span.offset as u64, budget, live)?;
    let arc = Arc::new(curve);
    if let Some(slot) = cache.iter_mut().find(|s| s.is_none()) {
        *slot = Some((span.offset, span.size, Arc::clone(&arc)));
    }
    Ok(Some(arc))
}

/// Parse a single `curv` or `para` element, returning `(curve, unpadded_byte_len)`.
fn parse_curve_element(
    slice: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(ToneCurve, usize)> {
    if slice.len() < 12 {
        return Err(ImgError::malformed_bounds(
            "ICC curve element truncated",
            Some(base_offset),
            12,
            slice.len() as u64,
        ));
    }
    let sig = read_sig(slice, 0);
    match &sig {
        b"curv" => {
            let count_u64 = u64::from(read_u32_be(slice, 8));
            let payload_bytes = count_u64
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("icc_curv_bytes", Some(count_u64), Some(2)))?;
            budget.check_metadata_bytes(payload_bytes)?;
            budget.check_alloc_bytes(payload_bytes)?;
            if count_u64 > MAX_ICC_TRC_ENTRIES {
                return Err(ImgError::malformed_bounds(
                    "ICC curv entry count exceeds maximum",
                    Some(base_offset + 8),
                    MAX_ICC_TRC_ENTRIES,
                    count_u64,
                ));
            }
            let count = count_u64 as usize;
            let total_len = 12usize
                .checked_add(count * 2)
                .ok_or_else(|| ImgError::overflow("icc_curv_len", Some(count_u64), None))?;
            if total_len > slice.len() {
                return Err(ImgError::malformed_bounds(
                    "ICC curv payload truncated",
                    Some(base_offset),
                    slice.len() as u64,
                    total_len as u64,
                ));
            }
            let curve = match count {
                0 => ToneCurve::Identity,
                1 => ToneCurve::GammaU8Fixed8(read_u16_be(slice, 12)),
                _ => {
                    let mut tbl = live.alloc_vec::<u16>(count)?;
                    for i in 0..count {
                        tbl.push(read_u16_be(slice, 12 + i * 2));
                    }
                    ToneCurve::Table(Arc::new(tbl))
                }
            };
            Ok((curve, total_len))
        }
        b"para" => {
            let fn_type = read_u16_be(slice, 8);
            let param_count = match fn_type {
                0 => 1usize,
                1 => 3,
                2 => 4,
                3 => 5,
                4 => 7,
                _ => {
                    return Err(ImgError::malformed_bounds(
                        "unsupported ICC parametricCurveType function type",
                        Some(base_offset + 8),
                        4,
                        u64::from(fn_type),
                    ));
                }
            };
            let total_len = 12 + param_count * 4;
            if total_len > slice.len() {
                return Err(ImgError::malformed_bounds(
                    "ICC para payload truncated",
                    Some(base_offset),
                    slice.len() as u64,
                    total_len as u64,
                ));
            }
            let mut p = [0.0f64; 7];
            for (i, slot) in p.iter_mut().enumerate().take(param_count) {
                *slot = read_s15(slice, 12 + i * 4);
            }
            let para = match fn_type {
                0 => ParametricCurve::Type0 { g: p[0] },
                1 => ParametricCurve::Type1 {
                    g: p[0],
                    a: p[1],
                    b: p[2],
                },
                2 => ParametricCurve::Type2 {
                    g: p[0],
                    a: p[1],
                    b: p[2],
                    c: p[3],
                },
                3 => ParametricCurve::Type3 {
                    g: p[0],
                    a: p[1],
                    b: p[2],
                    c: p[3],
                    d: p[4],
                },
                _ => ParametricCurve::Type4 {
                    g: p[0],
                    a: p[1],
                    b: p[2],
                    c: p[3],
                    d: p[4],
                    e: p[5],
                    f: p[6],
                },
            };
            Ok((ToneCurve::Parametric(para), total_len))
        }
        _ => Err(ImgError::malformed(
            format!(
                "ICC curve expected 'curv' or 'para' type, got '{}'",
                fmt_sig(sig)
            ),
            Some(base_offset),
        )),
    }
}

#[derive(Clone, Copy)]
struct LutExpect {
    is_a_to_b: bool,
    in_ch: usize,
    out_ch: usize,
}

fn parse_cached_lut(
    data: &[u8],
    span: Option<TagSpan>,
    expect: LutExpect,
    cache: &mut [Option<(usize, usize, Arc<LutTag>)>; 3],
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Option<Arc<LutTag>>> {
    let Some(span) = span else {
        return Ok(None);
    };
    for entry in cache.iter().flatten() {
        if entry.0 == span.offset && entry.1 == span.size {
            return Ok(Some(Arc::clone(&entry.2)));
        }
    }
    let slice = &data[span.offset..span.offset + span.size];
    let lut = parse_lut_tag(slice, span.offset as u64, expect, budget, live)?;
    let arc = Arc::new(lut);
    if let Some(slot) = cache.iter_mut().find(|s| s.is_none()) {
        *slot = Some((span.offset, span.size, Arc::clone(&arc)));
    }
    Ok(Some(arc))
}

fn parse_lut_tag(
    slice: &[u8],
    base_offset: u64,
    expect: LutExpect,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<LutTag> {
    if slice.len() < 8 {
        return Err(ImgError::malformed_bounds(
            "ICC LUT tag truncated",
            Some(base_offset),
            8,
            slice.len() as u64,
        ));
    }
    let sig = read_sig(slice, 0);
    match &sig {
        b"mft1" => {
            parse_legacy_lut(slice, base_offset, false, expect, budget, live).map(LutTag::Legacy)
        }
        b"mft2" => {
            parse_legacy_lut(slice, base_offset, true, expect, budget, live).map(LutTag::Legacy)
        }
        b"mAB " if expect.is_a_to_b => {
            parse_multi_lut(slice, base_offset, expect, budget, live).map(LutTag::Multi)
        }
        b"mBA " if !expect.is_a_to_b => {
            parse_multi_lut(slice, base_offset, expect, budget, live).map(LutTag::Multi)
        }
        _ => Err(ImgError::malformed(
            format!(
                "unexpected ICC {} LUT tag type '{}'",
                if expect.is_a_to_b { "A2B" } else { "B2A" },
                fmt_sig(sig)
            ),
            Some(base_offset),
        )),
    }
}

fn validate_lut_channels(
    in_ch: usize,
    out_ch: usize,
    expect: LutExpect,
    base_offset: u64,
) -> ImgResult<()> {
    if in_ch != expect.in_ch || out_ch != expect.out_ch {
        return Err(ImgError::malformed(
            format!(
                "ICC LUT channel mismatch: got {in_ch}->{out_ch}, expected {}->{}",
                expect.in_ch, expect.out_ch
            ),
            Some(base_offset + 8),
        ));
    }
    Ok(())
}

fn check_clut_samples(
    grid: &[usize],
    out_ch: usize,
    elem_size: u64,
    offset: u64,
    budget: &ResourceBudget,
) -> ImgResult<usize> {
    let mut nodes = 1u64;
    for &g in grid {
        if g == 0 {
            return Err(ImgError::malformed(
                "ICC CLUT grid point count must be >= 1",
                Some(offset),
            ));
        }
        nodes = nodes
            .checked_mul(g as u64)
            .ok_or_else(|| ImgError::overflow("icc_clut_nodes", Some(nodes), Some(g as u64)))?;
    }
    let samples = nodes
        .checked_mul(out_ch as u64)
        .ok_or_else(|| ImgError::overflow("icc_clut_samples", Some(nodes), Some(out_ch as u64)))?;
    let raw_bytes = samples
        .checked_mul(elem_size)
        .ok_or_else(|| ImgError::overflow("icc_clut_bytes", Some(samples), Some(elem_size)))?;
    let f32_bytes = samples
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("icc_clut_f32_bytes", Some(samples), Some(4)))?;
    budget.check_metadata_bytes(raw_bytes)?;
    budget.check_chunk_bytes(raw_bytes)?;
    budget.check_alloc_bytes(f32_bytes)?;
    if samples > MAX_ICC_CLUT_SAMPLES {
        return Err(ImgError::malformed_bounds(
            "ICC CLUT sample count exceeds maximum",
            Some(offset),
            MAX_ICC_CLUT_SAMPLES,
            samples,
        ));
    }
    usize::try_from(samples)
        .map_err(|_| ImgError::overflow("icc_clut_samples_usize", Some(samples), None))
}

fn parse_legacy_lut(
    slice: &[u8],
    base_offset: u64,
    is_lut16: bool,
    expect: LutExpect,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<LegacyLut> {
    let header_len = if is_lut16 { 52usize } else { 48usize };
    if slice.len() < header_len {
        return Err(ImgError::malformed_bounds(
            "ICC lut8/lut16 header truncated",
            Some(base_offset),
            header_len as u64,
            slice.len() as u64,
        ));
    }
    let in_channels = usize::from(slice[8]);
    let out_channels = usize::from(slice[9]);
    let grid_points = usize::from(slice[10]);
    validate_lut_channels(in_channels, out_channels, expect, base_offset)?;
    let matrix = read_mat3_s15(slice, 12);

    let (num_in_entries, num_out_entries, elem_size) = if is_lut16 {
        let ni = usize::from(read_u16_be(slice, 48));
        let no = usize::from(read_u16_be(slice, 50));
        if !(2..=4096).contains(&ni) || !(2..=4096).contains(&no) {
            return Err(ImgError::malformed(
                format!("ICC lut16 table entry count out of range 2..=4096 (in={ni}, out={no})"),
                Some(base_offset + 48),
            ));
        }
        (ni, no, 2usize)
    } else {
        (256usize, 256usize, 1usize)
    };

    let grid_arr = [grid_points; MAX_LUT_CHANNELS];
    let clut_samples = check_clut_samples(
        &grid_arr[..in_channels],
        out_channels,
        elem_size as u64,
        base_offset + 10,
        budget,
    )?;

    let in_samples = in_channels
        .checked_mul(num_in_entries)
        .ok_or_else(|| ImgError::overflow("icc_lut_in_samples", None, None))?;
    let out_samples = out_channels
        .checked_mul(num_out_entries)
        .ok_or_else(|| ImgError::overflow("icc_lut_out_samples", None, None))?;

    let in_bytes = in_samples
        .checked_mul(elem_size)
        .ok_or_else(|| ImgError::overflow("icc_lut_in_bytes", None, None))?;
    let clut_bytes = clut_samples
        .checked_mul(elem_size)
        .ok_or_else(|| ImgError::overflow("icc_lut_clut_bytes", None, None))?;
    let out_bytes = out_samples
        .checked_mul(elem_size)
        .ok_or_else(|| ImgError::overflow("icc_lut_out_bytes", None, None))?;
    let total_bytes = header_len
        .checked_add(in_bytes)
        .and_then(|v| v.checked_add(clut_bytes))
        .and_then(|v| v.checked_add(out_bytes))
        .ok_or_else(|| ImgError::overflow("icc_lut_total_bytes", None, None))?;

    budget.check_metadata_bytes(total_bytes as u64)?;
    if total_bytes > slice.len() {
        return Err(ImgError::malformed_bounds(
            "ICC lut8/lut16 payload truncated",
            Some(base_offset),
            slice.len() as u64,
            total_bytes as u64,
        ));
    }

    let in_off = header_len;
    let clut_off = in_off + in_bytes;
    let out_off = clut_off + clut_bytes;

    let input_table = read_lut_store(&slice[in_off..clut_off], is_lut16, live)?;
    let clut = read_lut_store(&slice[clut_off..out_off], is_lut16, live)?;
    let output_table = read_lut_store(&slice[out_off..total_bytes], is_lut16, live)?;

    Ok(LegacyLut {
        is_lut16,
        in_channels,
        out_channels,
        grid_points,
        matrix,
        num_in_entries,
        num_out_entries,
        input_table,
        clut,
        output_table,
    })
}

fn parse_multi_lut(
    slice: &[u8],
    base_offset: u64,
    expect: LutExpect,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<MultiLut> {
    if slice.len() < MAB_HEADER_LEN {
        return Err(ImgError::malformed_bounds(
            "ICC mAB/mBA header truncated",
            Some(base_offset),
            MAB_HEADER_LEN as u64,
            slice.len() as u64,
        ));
    }
    let in_channels = usize::from(slice[8]);
    let out_channels = usize::from(slice[9]);
    validate_lut_channels(in_channels, out_channels, expect, base_offset)?;

    let off_b = read_u32_be(slice, 12) as usize;
    let off_matrix = read_u32_be(slice, 16) as usize;
    let off_m = read_u32_be(slice, 20) as usize;
    let off_clut = read_u32_be(slice, 24) as usize;
    let off_a = read_u32_be(slice, 28) as usize;

    // ICC.1 §10.12–10.13 required/paired element combinations.
    if off_b == 0 {
        return Err(ImgError::malformed(
            "ICC mAB/mBA tag is missing required B curves",
            Some(base_offset + 12),
        ));
    }
    if (off_matrix == 0) != (off_m == 0) {
        return Err(ImgError::malformed(
            "ICC mAB/mBA matrix and M curves must both be present or both be absent",
            Some(base_offset + 16),
        ));
    }
    if (off_clut == 0) != (off_a == 0) {
        return Err(ImgError::malformed(
            "ICC mAB/mBA CLUT and A curves must both be present or both be absent",
            Some(base_offset + 24),
        ));
    }
    if off_clut == 0 && in_channels != out_channels {
        return Err(ImgError::malformed(
            format!(
                "ICC mAB/mBA without CLUT requires equal input/output channels (got {in_channels}->{out_channels})"
            ),
            Some(base_offset + 8),
        ));
    }

    for (label, off, field_pos) in [
        ("B curves", off_b, 12u64),
        ("matrix", off_matrix, 16),
        ("M curves", off_m, 20),
        ("CLUT", off_clut, 24),
        ("A curves", off_a, 28),
    ] {
        if off != 0 && (off < MAB_HEADER_LEN || off >= slice.len()) {
            return Err(ImgError::malformed(
                format!(
                    "ICC mAB/mBA {label} offset {off} is outside valid payload [{MAB_HEADER_LEN}, {})",
                    slice.len()
                ),
                Some(base_offset + field_pos),
            ));
        }
    }

    let (bm_count, a_count) = if expect.is_a_to_b {
        (out_channels, in_channels)
    } else {
        (in_channels, out_channels)
    };
    if off_matrix != 0 && bm_count != 3 {
        return Err(ImgError::malformed(
            format!("ICC mAB/mBA matrix requires 3 PCS channels, got {bm_count}"),
            Some(base_offset + 16),
        ));
    }

    let mut spans: [Option<(usize, usize)>; 5] = [None; 5];

    let (b_curves, b_end) =
        parse_curve_sequence(slice, off_b, bm_count, base_offset, budget, live)?;
    spans[0] = Some((off_b, b_end));

    let matrix = if off_matrix != 0 {
        let end = off_matrix
            .checked_add(48)
            .ok_or_else(|| ImgError::overflow("icc_mab_matrix_end", None, None))?;
        if end > slice.len() {
            return Err(ImgError::malformed_bounds(
                "ICC mAB/mBA matrix truncated",
                Some(base_offset + off_matrix as u64),
                slice.len() as u64,
                end as u64,
            ));
        }
        spans[1] = Some((off_matrix, end));
        let m = read_mat3_s15(slice, off_matrix);
        let bias = [
            read_s15(slice, off_matrix + 36),
            read_s15(slice, off_matrix + 40),
            read_s15(slice, off_matrix + 44),
        ];
        Some((m, bias))
    } else {
        None
    };

    let m_curves = if off_m != 0 {
        let (curves, end) =
            parse_curve_sequence(slice, off_m, bm_count, base_offset, budget, live)?;
        spans[2] = Some((off_m, end));
        Some(curves)
    } else {
        None
    };

    let clut = if off_clut != 0 {
        let (c, end) = parse_multi_clut(
            slice,
            off_clut,
            in_channels,
            out_channels,
            base_offset,
            budget,
            live,
        )?;
        spans[3] = Some((off_clut, end));
        Some(c)
    } else {
        None
    };

    let a_curves = if off_a != 0 {
        let (curves, end) = parse_curve_sequence(slice, off_a, a_count, base_offset, budget, live)?;
        spans[4] = Some((off_a, end));
        Some(curves)
    } else {
        None
    };

    // Reject partially overlapping sub-elements (exact identical sharing is permitted only
    // between curve arrays: indices 0, 2, 4).
    for i in 0..spans.len() {
        let Some((s1, e1)) = spans[i] else { continue };
        for (j, slot) in spans.iter().enumerate().skip(i + 1) {
            let Some((s2, e2)) = *slot else { continue };
            let overlaps = s1 < e2 && s2 < e1;
            if overlaps {
                let both_curves = matches!(i, 0 | 2 | 4) && matches!(j, 0 | 2 | 4);
                if !(both_curves && s1 == s2 && e1 == e2) {
                    return Err(ImgError::malformed(
                        format!("ICC mAB/mBA sub-elements overlap: [{s1}, {e1}) and [{s2}, {e2})"),
                        Some(base_offset + s2 as u64),
                    ));
                }
            }
        }
    }

    Ok(MultiLut {
        in_channels,
        out_channels,
        b_curves,
        matrix,
        m_curves,
        clut,
        a_curves,
    })
}

fn parse_curve_sequence(
    slice: &[u8],
    start: usize,
    count: usize,
    base_offset: u64,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(Vec<Arc<ToneCurve>>, usize)> {
    let mut curves = live.alloc_vec::<Arc<ToneCurve>>(count)?;
    let mut cursor = start;
    for i in 0..count {
        if cursor >= slice.len() {
            return Err(ImgError::malformed(
                "ICC mAB/mBA curve sequence truncated",
                Some(base_offset + cursor as u64),
            ));
        }
        let (curve, len) =
            parse_curve_element(&slice[cursor..], base_offset + cursor as u64, budget, live)?;
        curves.push(Arc::new(curve));
        let next = cursor
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("icc_curve_seq_next", None, None))?;
        cursor = if i + 1 < count {
            // ICC.1 §10.12: each curve in a sequence is padded to a 4-byte boundary.
            let padded_len = (len + 3) & !3;
            cursor
                .checked_add(padded_len)
                .ok_or_else(|| ImgError::overflow("icc_curve_seq_pad", None, None))?
        } else {
            next
        };
        if cursor > slice.len() {
            return Err(ImgError::malformed(
                "ICC mAB/mBA curve padding extends past tag end",
                Some(base_offset + cursor as u64),
            ));
        }
    }
    Ok((curves, cursor))
}

fn parse_multi_clut(
    slice: &[u8],
    off_clut: usize,
    in_channels: usize,
    out_channels: usize,
    base_offset: u64,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(MultiClut, usize)> {
    let hdr_end = off_clut
        .checked_add(20)
        .ok_or_else(|| ImgError::overflow("icc_mab_clut_hdr", None, None))?;
    if hdr_end > slice.len() {
        return Err(ImgError::malformed_bounds(
            "ICC mAB/mBA CLUT header truncated",
            Some(base_offset + off_clut as u64),
            slice.len() as u64,
            hdr_end as u64,
        ));
    }
    let mut grid = [1usize; MAX_LUT_CHANNELS];
    for (i, slot) in grid.iter_mut().enumerate().take(in_channels) {
        *slot = usize::from(slice[off_clut + i]);
    }
    let precision = slice[off_clut + 16];
    let is_u16 = match precision {
        1 => false,
        2 => true,
        _ => {
            return Err(ImgError::malformed(
                format!("ICC mAB/mBA CLUT precision must be 1 or 2, got {precision}"),
                Some(base_offset + (off_clut + 16) as u64),
            ));
        }
    };
    let elem_size = usize::from(precision);
    let samples = check_clut_samples(
        &grid[..in_channels],
        out_channels,
        elem_size as u64,
        base_offset + off_clut as u64,
        budget,
    )?;
    let data_bytes = samples
        .checked_mul(elem_size)
        .ok_or_else(|| ImgError::overflow("icc_mab_clut_bytes", None, None))?;
    let end = hdr_end
        .checked_add(data_bytes)
        .ok_or_else(|| ImgError::overflow("icc_mab_clut_end", None, None))?;
    if end > slice.len() {
        return Err(ImgError::malformed_bounds(
            "ICC mAB/mBA CLUT payload truncated",
            Some(base_offset + off_clut as u64),
            slice.len() as u64,
            end as u64,
        ));
    }
    let store = read_lut_store(&slice[hdr_end..end], is_u16, live)?;
    Ok((MultiClut { grid, store }, end))
}

fn read_lut_store(raw: &[u8], is_u16: bool, live: &mut LiveBudget<'_>) -> ImgResult<LutStore> {
    if is_u16 {
        let count = raw.len() / 2;
        let mut out = live.alloc_vec::<u16>(count)?;
        for pair in raw.as_chunks::<2>().0 {
            out.push(u16::from_be_bytes(*pair));
        }
        Ok(LutStore::U16(Arc::new(out)))
    } else {
        let mut out = live.alloc_vec::<u8>(raw.len())?;
        out.extend_from_slice(raw);
        Ok(LutStore::U8(Arc::new(out)))
    }
}

/// Encode a built-in or parametric RGB matrix-shaper [`ParsedProfile`] as a valid
/// ICC.1:2022 v4.4 (`0x04400000`) display (`mntr`) profile.
pub(super) fn encode_matrix_shaper_profile(profile: &ParsedProfile) -> ImgResult<Vec<u8>> {
    let (Some(r_xyz), Some(g_xyz), Some(b_xyz)) = (
        profile.red_colorant,
        profile.green_colorant,
        profile.blue_colorant,
    ) else {
        return Err(ImgError::unsupported(
            "cannot encode ICC profile without RGB colorant tags",
            None,
        ));
    };
    let (Some(r_trc), Some(g_trc), Some(b_trc)) =
        (&profile.red_trc, &profile.green_trc, &profile.blue_trc)
    else {
        return Err(ImgError::unsupported(
            "cannot encode ICC profile without RGB TRC tags",
            None,
        ));
    };

    let wtpt = profile.media_white_point.unwrap_or(profile.illuminant);
    let desc_bytes = encode_mluc_ascii(profile.description)?;
    let cprt_bytes = encode_mluc_ascii("Public domain / MIT OR Apache-2.0")?;
    let wtpt_bytes = encode_xyz_tag(wtpt)?;
    let r_xyz_bytes = encode_xyz_tag(r_xyz)?;
    let g_xyz_bytes = encode_xyz_tag(g_xyz)?;
    let b_xyz_bytes = encode_xyz_tag(b_xyz)?;
    let chad_bytes = profile.chad.map(encode_chad_tag).transpose()?;
    let cicp_bytes = profile.cicp.map(encode_cicp_tag);

    let r_trc_bytes = encode_curve_tag(r_trc)?;
    let symmetric_trc = r_trc == g_trc && g_trc == b_trc;
    let g_trc_bytes = if symmetric_trc {
        None
    } else {
        Some(encode_curve_tag(g_trc)?)
    };
    let b_trc_bytes = if symmetric_trc {
        None
    } else {
        Some(encode_curve_tag(b_trc)?)
    };

    // Tag count: desc, cprt, wtpt, rXYZ, gXYZ, bXYZ, rTRC, gTRC, bTRC (+ optional chad, cicp).
    let tag_count = 9usize + usize::from(chad_bytes.is_some()) + usize::from(cicp_bytes.is_some());
    let table_end = ICC_MIN_PROFILE_LEN + tag_count * ICC_TAG_ENTRY_LEN;

    let mut payload = Vec::new();
    let mut entries: [([u8; 4], u32, u32); 11] = [([0; 4], 0, 0); 11];
    let mut n_entries = 0usize;

    let mut push_tag = |sig: [u8; 4], bytes: &[u8]| -> ImgResult<(u32, u32)> {
        let off = table_end + payload.len();
        let size = bytes.len();
        let pad = (4 - (size & 3)) & 3;
        payload
            .try_reserve_exact(size + pad)
            .map_err(|_| ImgError::overflow("icc_encode_alloc", Some((size + pad) as u64), None))?;
        payload.extend_from_slice(bytes);
        payload.extend(std::iter::repeat_n(0, pad));
        let off_u32 = u32::try_from(off)
            .map_err(|_| ImgError::overflow("icc_encode_offset", Some(off as u64), None))?;
        let size_u32 = u32::try_from(size)
            .map_err(|_| ImgError::overflow("icc_encode_size", Some(size as u64), None))?;
        entries[n_entries] = (sig, off_u32, size_u32);
        n_entries += 1;
        Ok((off_u32, size_u32))
    };

    push_tag(*b"desc", &desc_bytes)?;
    push_tag(*b"cprt", &cprt_bytes)?;
    push_tag(*b"wtpt", &wtpt_bytes)?;
    if let Some(ref chad) = chad_bytes {
        push_tag(*b"chad", chad)?;
    }
    push_tag(*b"rXYZ", &r_xyz_bytes)?;
    push_tag(*b"gXYZ", &g_xyz_bytes)?;
    push_tag(*b"bXYZ", &b_xyz_bytes)?;
    let (r_trc_off, r_trc_size) = push_tag(*b"rTRC", &r_trc_bytes)?;
    if let (Some(gt), Some(bt)) = (&g_trc_bytes, &b_trc_bytes) {
        push_tag(*b"gTRC", gt)?;
        push_tag(*b"bTRC", bt)?;
    }
    if let Some(ref cicp) = cicp_bytes {
        push_tag(*b"cicp", cicp)?;
    }
    if symmetric_trc {
        entries[n_entries] = (*b"gTRC", r_trc_off, r_trc_size);
        n_entries += 1;
        entries[n_entries] = (*b"bTRC", r_trc_off, r_trc_size);
        n_entries += 1;
    }

    let total_len = table_end + payload.len();
    let total_u32 = u32::try_from(total_len)
        .map_err(|_| ImgError::overflow("icc_encode_total_len", Some(total_len as u64), None))?;

    let mut out = Vec::new();
    out.try_reserve_exact(total_len)
        .map_err(|_| ImgError::overflow("icc_encode_out_alloc", Some(total_len as u64), None))?;

    let mut header = [0u8; ICC_HEADER_LEN];
    header[0..4].copy_from_slice(&total_u32.to_be_bytes());
    // ICC.1:2022 version 4.4.0.0 (supports `cicp` tag).
    header[8..12].copy_from_slice(&0x0440_0000u32.to_be_bytes());
    header[12..16].copy_from_slice(b"mntr");
    header[16..20].copy_from_slice(b"RGB ");
    header[20..24].copy_from_slice(b"XYZ ");
    // Deterministic creation date: 2026-01-01 00:00:00 UTC.
    header[24..26].copy_from_slice(&2026u16.to_be_bytes());
    header[26..28].copy_from_slice(&1u16.to_be_bytes());
    header[28..30].copy_from_slice(&1u16.to_be_bytes());
    header[36..40].copy_from_slice(b"acsp");
    header[64..68].copy_from_slice(&(profile.rendering_intent as u32).to_be_bytes());
    header[68..72].copy_from_slice(&D50_S15[0].to_be_bytes());
    header[72..76].copy_from_slice(&D50_S15[1].to_be_bytes());
    header[76..80].copy_from_slice(&D50_S15[2].to_be_bytes());

    out.extend_from_slice(&header);
    out.extend_from_slice(&(n_entries as u32).to_be_bytes());
    for &(sig, off, size) in &entries[..n_entries] {
        out.extend_from_slice(&sig);
        out.extend_from_slice(&off.to_be_bytes());
        out.extend_from_slice(&size.to_be_bytes());
    }
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Build a fallback [`ToneCurve`] matching a [`CicpTransfer`] (exact parametric when possible,
/// otherwise a 1024-entry `curv` table so legacy ICC readers without `cicp` still decode it).
pub(super) fn fallback_curve_for_cicp(tc: CicpTransfer) -> ImgResult<ToneCurve> {
    match tc {
        CicpTransfer::Linear => Ok(ToneCurve::Identity),
        CicpTransfer::Srgb => Ok(ToneCurve::Parametric(ParametricCurve::SRGB)),
        CicpTransfer::Bt470M => Ok(ToneCurve::Parametric(ParametricCurve::Type0 { g: 2.2 })),
        CicpTransfer::Bt470Bg => Ok(ToneCurve::Parametric(ParametricCurve::Type0 { g: 2.8 })),
        CicpTransfer::Bt709
        | CicpTransfer::Bt601
        | CicpTransfer::Iec61966_2_4
        | CicpTransfer::Bt1361
        | CicpTransfer::Bt2020_10
        | CicpTransfer::Bt2020_12 => Ok(ToneCurve::Parametric(ParametricCurve::BT2020)),
        CicpTransfer::Smpte240 => Ok(ToneCurve::Parametric(ParametricCurve::Type3 {
            g: 1.0 / 0.45,
            a: 1.0 / 1.1115,
            b: 0.1115 / 1.1115,
            c: 1.0 / 4.0,
            d: 4.0 * 0.0228,
        })),
        _ => {
            let mut tbl = Vec::new();
            tbl.try_reserve_exact(CICP_FALLBACK_CURV_LEN).map_err(|_| {
                ImgError::overflow(
                    "icc_cicp_fallback_curv",
                    Some(CICP_FALLBACK_CURV_LEN as u64),
                    None,
                )
            })?;
            let denom = (CICP_FALLBACK_CURV_LEN - 1) as f64;
            for i in 0..CICP_FALLBACK_CURV_LEN {
                let y = tc.to_linear((i as f64) / denom).clamp(0.0, 1.0);
                tbl.push((y * 65535.0).round() as u16);
            }
            Ok(ToneCurve::Table(Arc::new(tbl)))
        }
    }
}

fn encode_xyz_tag(xyz: [f64; 3]) -> ImgResult<[u8; 20]> {
    let mut buf = [0u8; 20];
    buf[0..4].copy_from_slice(b"XYZ ");
    buf[8..12].copy_from_slice(&encode_s15_fixed16(xyz[0])?.to_be_bytes());
    buf[12..16].copy_from_slice(&encode_s15_fixed16(xyz[1])?.to_be_bytes());
    buf[16..20].copy_from_slice(&encode_s15_fixed16(xyz[2])?.to_be_bytes());
    Ok(buf)
}

fn encode_chad_tag(m: [[f64; 3]; 3]) -> ImgResult<[u8; 44]> {
    let mut buf = [0u8; 44];
    buf[0..4].copy_from_slice(b"sf32");
    for (r, row) in m.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            let off = 8 + (r * 3 + c) * 4;
            buf[off..off + 4].copy_from_slice(&encode_s15_fixed16(val)?.to_be_bytes());
        }
    }
    Ok(buf)
}

fn encode_cicp_tag(cicp: Cicp) -> [u8; 12] {
    let mut buf = [0u8; 12];
    buf[0..4].copy_from_slice(b"cicp");
    buf[8] = cicp.color_primaries;
    buf[9] = cicp.transfer_characteristics;
    buf[10] = cicp.matrix_coefficients;
    buf[11] = u8::from(cicp.full_range);
    buf
}

fn encode_mluc_ascii(text: &str) -> ImgResult<Vec<u8>> {
    let str_bytes = text.len() * 2;
    let total = 28 + str_bytes;
    let mut buf = Vec::new();
    buf.try_reserve_exact(total)
        .map_err(|_| ImgError::overflow("icc_encode_mluc", Some(total as u64), None))?;
    buf.extend_from_slice(b"mluc");
    buf.extend_from_slice(&0u32.to_be_bytes()); // reserved
    buf.extend_from_slice(&1u32.to_be_bytes()); // 1 record
    buf.extend_from_slice(&12u32.to_be_bytes()); // record size
    buf.extend_from_slice(b"enUS");
    buf.extend_from_slice(&(str_bytes as u32).to_be_bytes());
    buf.extend_from_slice(&28u32.to_be_bytes()); // string offset
    for b in text.bytes() {
        buf.push(0);
        buf.push(if b.is_ascii() { b } else { b'?' });
    }
    Ok(buf)
}

fn encode_curve_tag(curve: &ToneCurve) -> ImgResult<Vec<u8>> {
    let mut buf = Vec::new();
    match curve {
        ToneCurve::Identity => {
            buf.try_reserve_exact(12)
                .map_err(|_| ImgError::overflow("icc_encode_curv", Some(12), None))?;
            buf.extend_from_slice(b"curv");
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
        }
        ToneCurve::GammaU8Fixed8(raw) => {
            buf.try_reserve_exact(14)
                .map_err(|_| ImgError::overflow("icc_encode_curv", Some(14), None))?;
            buf.extend_from_slice(b"curv");
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&1u32.to_be_bytes());
            buf.extend_from_slice(&raw.to_be_bytes());
        }
        ToneCurve::Table(tbl) => {
            let total = 12 + tbl.len() * 2;
            buf.try_reserve_exact(total)
                .map_err(|_| ImgError::overflow("icc_encode_curv", Some(total as u64), None))?;
            buf.extend_from_slice(b"curv");
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&(tbl.len() as u32).to_be_bytes());
            for &v in tbl.iter() {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        }
        ToneCurve::Parametric(p) => {
            let (fn_type, count, params) = p.to_raw_params();
            let total = 12 + count * 4;
            buf.try_reserve_exact(total)
                .map_err(|_| ImgError::overflow("icc_encode_para", Some(total as u64), None))?;
            buf.extend_from_slice(b"para");
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&fn_type.to_be_bytes());
            buf.extend_from_slice(&0u16.to_be_bytes());
            for &val in &params[..count] {
                buf.extend_from_slice(&encode_s15_fixed16(val)?.to_be_bytes());
            }
        }
    }
    Ok(buf)
}

#[inline]
fn read_sig(data: &[u8], off: usize) -> [u8; 4] {
    [data[off], data[off + 1], data[off + 2], data[off + 3]]
}

#[inline]
fn read_u16_be(data: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([data[off], data[off + 1]])
}

#[inline]
fn read_u32_be(data: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn read_s15(data: &[u8], off: usize) -> f64 {
    decode_s15_fixed16([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline]
fn read_xyz_raw(data: &[u8], off: usize) -> [f64; 3] {
    [
        read_s15(data, off),
        read_s15(data, off + 4),
        read_s15(data, off + 8),
    ]
}

fn read_mat3_s15(data: &[u8], off: usize) -> [[f64; 3]; 3] {
    [
        read_xyz_raw(data, off),
        read_xyz_raw(data, off + 12),
        read_xyz_raw(data, off + 24),
    ]
}

fn fmt_sig(sig: [u8; 4]) -> String {
    let mut s = String::new();
    for b in sig {
        if b.is_ascii_graphic() || b == b' ' {
            s.push(b as char);
        } else {
            s.push('.');
        }
    }
    s
}
