//! Clean-room AVIF (ISOBMFF + AV1), animated AVIF (`avis`), and ISO/IEC 23001-17 `unci`
//! decoder and encoder.
//!
//! - **Demux**: zero-unsafe ISOBMFF parser covering `ftyp`, `meta`, `pitm`, `idat`, `iinf`/`infe`,
//!   `iloc` (v0/v1/v2, file & `idat` extents), `iprp`/`ipco`/`ipma` (`ispe`, `av1C`, `colr`
//!   `nclx`/`prof`/`rICC`, `auxC`, `pixi`, `irot`, `imir`, `cmpd`, `uncC`, `cmpC`), `iref`
//!   (`dimg`, `auxl`, `prem`), `grid` (`ImageGrid`) derived items, and `moov`/`trak` image
//!   sequences (`mvhd`, `tkhd`, `tref`, `edts`/`elst`, `mdhd`, `hdlr`, `stsd`/`av01`/`auxi`,
//!   `stts`, `stsc`, `stsz`, `stco`/`co64`), with `CycleGuard` + active-stack cycle rejection
//!   (`B7`) and AV1 `OBU_SEQUENCE_HEADER` dimension/budget pre-checks before decoding.
//! - **Decode**: `fabric_av1` (pure Rust, 8/10-bit, `4:2:0`/`4:4:4`/monochrome), converting YUV
//!   (Identity/GBR, BT.709, BT.601, BT.2020 NCL, FCC, SMPTE 240M, YCgCo; full & limited range)
//!   and composing `auxl` alpha items/tracks (straight or premultiplied via `prem`), plus
//!   uncompressed ISO/IEC 23001-17 `unci` items (8/16-bit `Gray`/`GrayAlpha`/`Rgb`/`Rgba`).
//! - **Encode**: `ravif` (`default-features = false`, pure Rust `rav1e` + `avif-serialize`,
//!   no `nasm`/`cc`/threading, `wasm32`-clean) for still AVIF and all-intra `avis`/`msf1`
//!   sequences with optional alpha track and shared-offset `meta`/`pitm` primary item.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use fabric_av1::{Av1Error, Decoder, Picture, read_av1c};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier,
    TransferFn,
};
use libimg_io::{CycleGuard, SafeCursor};
use ravif::{
    AlphaColorMode, BitDepth as RavifBitDepth, ColorModel, Encoder, Img, MatrixCoefficients,
    PixelRange, RGB8, RGBA8,
};

use crate::exif::{copy_exif_bounded, prepare_exif_for_encode, unwrap_heif_exif};
use crate::gainmap::{
    AVIF_GAIN_MAP_AUX_URN, GainMap, GainMapImageFormat, GainMapKind, parse_iso_21496_1,
    xmp_indicates_gain_map,
};
use crate::preflight::{self, has_avis_brand, is_avif_brand};
use crate::sequence::{ImageFrame, ImageSequence, LoopCount, validate_encode_sequence};
use crate::{ContainerKind, DecodedImage};

const ALPHA_URN_CICP: &str = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";
const ALPHA_URN_HEVC: &str = "urn:mpeg:hevc:2015:auxid:1";
const OBU_SEQUENCE_HEADER: u8 = 1;

/// Target AV1 bit depth for [`encode_avif_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AvifBitDepth {
    /// 8-bit AV1 (`0..=255`).
    #[default]
    Eight,
    /// 10-bit AV1 (`0..=1023`).
    Ten,
}

/// Options controlling [`encode_avif_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvifEncodeOptions {
    /// Color quality in `1.0..=100.0` (default `85.0`).
    pub quality: f32,
    /// Alpha quality in `1.0..=100.0` (default `90.0`).
    pub alpha_quality: f32,
    /// Encoder speed preset in `1..=10` (`10` fastest, default `8`).
    pub speed: u8,
    /// Output AV1 bit depth (default [`AvifBitDepth::Eight`]).
    pub bit_depth: AvifBitDepth,
}

impl Default for AvifEncodeOptions {
    fn default() -> Self {
        Self {
            quality: 85.0,
            alpha_quality: 90.0,
            speed: 8,
            bit_depth: AvifBitDepth::Eight,
        }
    }
}

#[derive(Clone, Copy)]
struct ItemExtent {
    offset: u64,
    length: u64,
}

#[derive(Clone)]
struct ItemLocation {
    construction_method: u8,
    extents: Vec<ItemExtent>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NclxColor {
    primaries: u16,
    transfer: u16,
    matrix: u16,
    full_range: bool,
}

#[derive(Clone)]
enum ItemProperty<'a> {
    Ispe { width: u32, height: u32 },
    Av1C(&'a [u8]),
    ColrNclx(NclxColor),
    ColrIcc(&'a [u8]),
    AuxC(&'a str),
    Pixi(u8),
    Irot(u8),
    Imir(u8),
    Cmpd(&'a [u8]),
    UncC(&'a [u8]),
    CmpC,
    KnownDescriptive,
    Unknown([u8; 4]),
}

#[derive(Clone, Copy)]
struct PropAssoc {
    essential: bool,
    index: u16,
}

#[derive(Default)]
struct AvifMeta<'a> {
    primary_item_id: Option<u32>,
    idat: Option<&'a [u8]>,
    item_types: BTreeMap<u32, [u8; 4]>,
    locations: BTreeMap<u32, ItemLocation>,
    properties: Vec<ItemProperty<'a>>,
    associations: BTreeMap<u32, Vec<PropAssoc>>,
    dimg: BTreeMap<u32, Vec<u32>>,
    auxl: Vec<(u32, u32)>,
    cdsc: Vec<(u32, u32)>,
    prem: HashSet<(u32, u32)>,
    metadata_bytes: u64,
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

#[derive(Default)]
struct ResolvedProps<'a> {
    ispe: Option<(u32, u32)>,
    av1c: Option<&'a [u8]>,
    nclx: Option<NclxColor>,
    icc: Option<&'a [u8]>,
    max_pixi_bits: Option<u8>,
    cmpd: Option<&'a [u8]>,
    uncc: Option<&'a [u8]>,
    has_cmpc: bool,
    transforms: Vec<Transform>,
}

#[derive(Clone, Copy)]
enum Transform {
    /// Counter-clockwise rotation in 90-degree steps (`0..=3`).
    Rotate(u8),
    /// Mirror axis: `0` = vertical flip (top/bottom), `1` = horizontal flip (left/right).
    Mirror(u8),
}

const RATIO_CHECK_MIN_BYTES: u64 = 64 * 1024;

fn check_ratio(budget: &ResourceBudget, compressed_len: u64, decompressed: u64) -> ImgResult<()> {
    if decompressed > RATIO_CHECK_MIN_BYTES {
        budget.check_decompressed_ratio(compressed_len, decompressed)?;
    }
    Ok(())
}

fn remaining_budget(budget: &ResourceBudget, held_bytes: u64) -> ImgResult<ResourceBudget> {
    let remaining = budget.max_live_bytes.saturating_sub(held_bytes);
    if remaining == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            held_bytes.saturating_add(1),
        ));
    }
    let mut child = budget.clone();
    child.max_live_bytes = remaining;
    Ok(child)
}

fn add_ifd_entries(total: &mut u32, delta: u32, budget: &ResourceBudget) -> ImgResult<()> {
    *total = total.checked_add(delta).ok_or_else(|| {
        ImgError::budget_exceeded(
            BudgetKind::IfdEntries,
            u64::from(budget.max_ifd_entries),
            u64::from(u32::MAX),
        )
    })?;
    budget.check_ifd_entries(*total)
}

enum RasterSamples {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl RasterSamples {
    fn byte_len(&self) -> u64 {
        match self {
            Self::U8(v) => v.len() as u64,
            Self::U16(v) => (v.len() as u64).saturating_mul(2),
        }
    }
}

struct DecodeCtx<'a> {
    src: &'a [u8],
    meta: &'a AvifMeta<'a>,
    active: HashSet<u32>,
    tile_steps: u64,
}

struct DecodedRgb {
    width: u32,
    height: u32,
    bit_depth: u8,
    samples: RasterSamples,
    tile_grid: Option<(u32, u32)>,
    tile_shape: Option<(u32, u32)>,
    nclx: Option<NclxColor>,
    icc: Option<Arc<[u8]>>,
}

struct DecodedAlpha {
    width: u32,
    height: u32,
    bit_depth: u8,
    samples: RasterSamples,
}

fn validate_avif_preflight(src: &[u8], report: &preflight::PreflightReport) -> ImgResult<()> {
    if report.container != ContainerKind::Isobmff {
        return Err(ImgError::malformed(
            format!(
                "expected ISOBMFF/AVIF container, got {:?}",
                report.container
            ),
            Some(0),
        ));
    }
    if !is_avif_brand(src) {
        return Err(ImgError::unsupported(
            "ISOBMFF container does not advertise an AVIF/unci brand (avif/avis/mif1/msf1/unif)",
            Some(0),
        ));
    }
    Ok(())
}

fn preflight_avif_input(
    src: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<preflight::PreflightReport> {
    let report = preflight::check_container_preflight(src, budget)?;
    validate_avif_preflight(src, &report)?;
    Ok(report)
}

/// Decode a still AVIF image (including `auxl` alpha, `grid` derived items, and ISO/IEC 23001-17
/// `unci` uncompressed items) or the primary/first frame of an animated AVIF (`avis`) under
/// [`ResourceBudget`].
///
/// Outputs `RGB8`/`RGBA8` for 8-bit AV1 streams, interleaved `U16` (`BitDepth` 10, values
/// `0..=1023`) `Rgb`/`Rgba` for 10-bit AV1 streams, and interleaved 8- or 16-bit
/// `Gray`/`GrayAlpha`/`Rgb`/`Rgba` for `unci` items. When an `avis` container has no `meta`/`pitm`
/// primary item, frame 0 of its `moov`/`trak` sequence is decoded.
pub fn decode_avif(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_avif_preflighted(src, budget, &report)
}

pub(crate) fn decode_avif_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    validate_avif_preflight(src, report)?;
    let container = parse_avif_container_parts(src, budget)?;
    if let Some(ref meta) = container.meta
        && let Some(pitm_id) = meta.primary_item_id
    {
        return decode_avif_primary(src, meta, pitm_id, report.frames.max(1), budget);
    }
    if let Some((moov_body, moov_off)) = container.moov {
        let moov = parse_moov_box(moov_body, moov_off, src.len() as u64, budget)?;
        let mut seq = decode_avis_tracks(src, &moov, budget, Some(1))?;
        return Ok(seq.frames.swap_remove(0).image);
    }
    if container.meta.is_some() {
        Err(ImgError::malformed(
            "AVIF meta box missing pitm primary item",
            None,
        ))
    } else {
        Err(ImgError::malformed(
            "AVIF container missing top-level meta box",
            None,
        ))
    }
}

/// Decode all frames of an animated AVIF (`avis` / `moov` / `trak`) container — or a still
/// AVIF / `unci` primary item as a 1-frame [`LoopCount::ONCE`] sequence — under `budget`.
///
/// Validates `stts`, `stsc`, `stsz`, `stco`/`co64`, `elst`, `tkhd`, `mdhd`, `max_frames`,
/// sample bounds, and cumulative live-byte / decompression-ratio budgets before decoding frames.
pub fn decode_avif_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<ImageSequence> {
    let _ = preflight_avif_input(src, budget)?;
    let container = parse_avif_container_parts(src, budget)?;
    let is_seq_brand = has_avis_brand(src);
    if let Some((moov_body, moov_off)) = container.moov {
        let moov = parse_moov_box(moov_body, moov_off, src.len() as u64, budget)?;
        let has_still = container
            .meta
            .as_ref()
            .is_some_and(|m| m.primary_item_id.is_some());
        let has_visual = moov
            .tracks
            .iter()
            .any(|t| matches!(t.handler_type.as_ref(), Some(b"pict" | b"vide")));
        if has_visual || is_seq_brand || !has_still {
            return decode_avis_tracks(src, &moov, budget, None);
        }
    }
    if let Some(ref meta) = container.meta
        && let Some(pitm_id) = meta.primary_item_id
    {
        let img = decode_avif_primary(src, meta, pitm_id, 1, budget)?;
        return Ok(ImageSequence::from_frames(vec![ImageFrame::new(img)])?
            .with_loop_count(LoopCount::ONCE));
    }
    if is_seq_brand {
        Err(ImgError::malformed(
            "animated AVIF container missing moov box",
            None,
        ))
    } else if container.meta.is_some() {
        Err(ImgError::malformed(
            "AVIF meta box missing pitm primary item",
            None,
        ))
    } else {
        Err(ImgError::malformed(
            "AVIF container missing top-level meta box",
            None,
        ))
    }
}

fn decode_optional_alpha_item(
    ctx: &mut DecodeCtx<'_>,
    primary_id: u32,
    expected_dims: (u32, u32),
    held_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<(Option<DecodedAlpha>, bool)> {
    let Some(aid) = find_alpha_item(ctx.meta, primary_id)? else {
        return Ok((None, false));
    };
    if aid == primary_id {
        return Err(ImgError::CycleDetected {
            offset: 0,
            step: 1,
            depth: 1,
            limit: Some(u64::from(budget.max_recursion_depth)),
        });
    }
    let alpha_budget = remaining_budget(budget, held_bytes)?;
    ctx.active.clear();
    let a = decode_alpha_item(ctx, aid, &alpha_budget, 0)?;
    if (a.width, a.height) != expected_dims {
        return Err(ImgError::malformed(
            format!(
                "AVIF alpha item dimensions {}x{} do not match primary {}x{}",
                a.width, a.height, expected_dims.0, expected_dims.1
            ),
            None,
        ));
    }
    Ok((Some(a), ctx.meta.prem.contains(&(primary_id, aid))))
}

fn item_has_transform(meta: &AvifMeta<'_>, item_id: u32) -> bool {
    meta.associations.get(&item_id).is_some_and(|assocs| {
        assocs.iter().any(|a| {
            a.index > 0
                && matches!(
                    meta.properties.get(usize::from(a.index) - 1),
                    Some(ItemProperty::Irot(_) | ItemProperty::Imir(_))
                )
        })
    })
}

fn decode_avif_primary(
    src: &[u8],
    meta: &AvifMeta<'_>,
    pitm_id: u32,
    frame_count: u32,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    // When `pitm` is an ISO 21496-1 `tmap` derived item, decode its base SDR/HDR item (`dimg[0]`)
    // and attach the `tmap` + gain-map item (`dimg[1]`) as `DecodedImage::gain_map`.
    let (primary_id, explicit_tmap_id) = if meta.item_types.get(&pitm_id) == Some(b"tmap") {
        let refs = meta.dimg.get(&pitm_id).ok_or_else(|| {
            ImgError::malformed("AVIF tmap primary item missing dimg references", None)
        })?;
        if refs.len() < 2 || refs[0] == pitm_id || refs[1] == pitm_id || refs[0] == refs[1] {
            return Err(ImgError::malformed(
                "AVIF tmap item requires two distinct dimg references (base, gain map)",
                None,
            ));
        }
        (refs[0], Some(pitm_id))
    } else {
        (pitm_id, None)
    };

    let mut ctx = DecodeCtx {
        src,
        meta,
        active: HashSet::new(),
        tile_steps: 0,
    };

    if meta.item_types.get(&primary_id) == Some(b"unci") {
        return decode_unci_primary(
            &mut ctx,
            primary_id,
            pitm_id,
            explicit_tmap_id,
            frame_count,
            budget,
        );
    }

    let color = decode_rgb_item(&mut ctx, primary_id, budget, 0, None)?;
    let color_bytes = color.samples.byte_len();
    let (alpha, is_premultiplied) = decode_optional_alpha_item(
        &mut ctx,
        primary_id,
        (color.width, color.height),
        color_bytes,
        budget,
    )?;

    let mut spec = build_rgb_spec(&color, alpha.is_some(), is_premultiplied, frame_count)?;
    let icc_bytes = spec
        .color
        .icc_profile
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let (orientation, exif) = extract_avif_exif(src, meta, primary_id, pitm_id, icc_bytes, budget)?;
    let exif_bytes = exif.as_ref().map_or(0u64, |b| b.len() as u64);
    // `decode_rgb_item` already applies `irot`/`imir` to pixels; normalize `spec.orientation`
    // to `Normal` (preserving raw `spec.exif`) so `auto_orient()` cannot double-rotate an AVIF
    // that also carries a stale non-1 EXIF Orientation tag.
    spec.orientation = if item_has_transform(meta, primary_id) {
        Some(Orientation::Normal)
    } else {
        orientation
    };
    spec.exif = exif;
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    let out_bytes = out_len as u64;
    check_ratio(budget, src.len() as u64, out_bytes)?;
    let caps = build_avif_caps(
        color.tile_grid,
        color.tile_shape,
        color.bit_depth,
        out_bytes,
    );
    let data = compose_rgb_alpha(color, alpha, out_len, budget)?;
    let prior_meta = icc_bytes.saturating_add(exif_bytes);
    let gain_map = extract_avif_gain_map(
        src,
        meta,
        primary_id,
        explicit_tmap_id,
        prior_meta,
        out_bytes,
        budget,
    )?;
    spec.has_gain_map = gain_map.is_some();
    let mut decoded = DecodedImage::new(spec, caps, data)?;
    decoded.gain_map = gain_map;
    Ok(decoded)
}

fn build_rgb_spec(
    color: &DecodedRgb,
    has_alpha: bool,
    is_premultiplied: bool,
    frame_count: u32,
) -> ImgResult<ImageSpec> {
    let layout = if has_alpha {
        ChannelLayout::Rgba
    } else {
        ChannelLayout::Rgb
    };
    let format = if color.bit_depth == 8 {
        if has_alpha {
            PixelFormat::RGBA8
        } else {
            PixelFormat::RGB8
        }
    } else {
        PixelFormat::new(
            layout,
            SampleType::U16,
            BitDepth::new(color.bit_depth)?,
            false,
        )?
    };
    let mut spec = ImageSpec::new(color.width, color.height, format)?;
    spec.frame_count = frame_count.max(1);
    let alpha_mode = if !has_alpha {
        AlphaMode::Opaque
    } else if is_premultiplied {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };
    spec.color = build_color_info(color.nclx, color.icc.clone(), alpha_mode);
    Ok(spec)
}

fn build_avif_caps(
    tile_grid: Option<(u32, u32)>,
    tile_shape: Option<(u32, u32)>,
    bit_depth: u8,
    out_bytes: u64,
) -> DecodeCapabilities {
    let mut caps = DecodeCapabilities {
        seek_tier: if tile_grid.is_some() {
            SeekTier::TierATile2D
        } else {
            SeekTier::TierCMinusMultiPass
        },
        tile_shape,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: bit_depth,
        min_working_set_bytes: out_bytes,
        ..DecodeCapabilities::default()
    };
    if let Some((cols, rows)) = tile_grid {
        caps = caps.with_normalized_tile_grid(cols, rows);
    }
    caps
}

fn scale_alpha_u16(val: u16, src_max: u64, dst_max: u64) -> u16 {
    if src_max == dst_max {
        val
    } else {
        ((u64::from(val) * dst_max + src_max / 2) / src_max) as u16
    }
}

fn compose_rgb_alpha(
    color: DecodedRgb,
    alpha: Option<DecodedAlpha>,
    out_len: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    compose_raster_with_alpha(color.samples, 3, color.bit_depth, alpha, out_len, budget)
}

fn build_color_info(
    nclx: Option<NclxColor>,
    icc_profile: Option<Arc<[u8]>>,
    alpha: AlphaMode,
) -> ColorInfo {
    build_color_info_with_range(nclx, icc_profile, alpha, false)
}

fn build_color_info_with_range(
    nclx: Option<NclxColor>,
    icc_profile: Option<Arc<[u8]>>,
    alpha: AlphaMode,
    preserve_range: bool,
) -> ColorInfo {
    if let Some(n) = nclx
        && let (Ok(cp), Ok(tc)) = (u8::try_from(n.primaries), u8::try_from(n.transfer))
    {
        // AV1 pixels are converted to full-range RGB (Identity matrix); raw `unci` samples
        // preserve the signaled `full_range` flag without rescaling.
        let cicp = Cicp {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: 0,
            full_range: if preserve_range { n.full_range } else { true },
        };
        return ColorInfo {
            primaries: cicp.to_primaries(),
            transfer: cicp.to_transfer_fn(),
            alpha,
            cicp: Some(cicp),
            icc_profile,
        };
    }
    ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Srgb,
        alpha,
        cicp: None,
        icc_profile,
    }
}

struct BoxHeader<'a> {
    offset: u64,
    fourcc: [u8; 4],
    body: &'a [u8],
    body_offset: u64,
}

fn next_box<'a>(cur: &mut SafeCursor<'a>, guard: &mut CycleGuard) -> ImgResult<BoxHeader<'a>> {
    let offset = cur.stream_offset();
    let size32 = cur.read_u32_be()?;
    let fourcc = cur.read_array::<4>()?;
    let (box_size, header_bytes) = if size32 == 1 {
        (cur.read_u64_be()?, 16u64)
    } else if size32 == 0 {
        let rem = (cur.remaining() as u64)
            .checked_add(8)
            .ok_or_else(|| ImgError::overflow("avif_eof_box_size", None, None))?;
        (rem, 8u64)
    } else {
        (u64::from(size32), 8u64)
    };
    let _end = guard.enter_box(offset, box_size, header_bytes)?;
    let body_u64 = box_size - header_bytes;
    let body_len = match usize::try_from(body_u64) {
        Ok(n) => n,
        Err(_) => {
            guard.leave();
            return Err(ImgError::overflow(
                "avif_box_body_usize",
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
    })
}

struct AvifContainer<'a> {
    meta: Option<AvifMeta<'a>>,
    moov: Option<(&'a [u8], u64)>,
}

fn parse_avif_container<'a>(src: &'a [u8], budget: &ResourceBudget) -> ImgResult<AvifMeta<'a>> {
    parse_avif_container_parts(src, budget)?
        .meta
        .ok_or_else(|| ImgError::malformed("AVIF container missing top-level meta box", None))
}

fn parse_avif_container_parts<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<AvifContainer<'a>> {
    let mut cur = SafeCursor::new(src);
    let mut guard = CycleGuard::from_budget(budget);
    let mut found_meta = None;
    let mut found_moov = None;

    while !cur.is_empty() {
        let bx = next_box(&mut cur, &mut guard)?;
        if &bx.fourcc == b"meta" && found_meta.is_none() {
            let mut meta = AvifMeta::default();
            let res = parse_meta_box(bx.body, bx.body_offset, budget, &mut guard, &mut meta);
            guard.leave();
            res?;
            found_meta = Some(meta);
        } else if &bx.fourcc == b"moov" {
            guard.leave();
            if found_moov.is_some() {
                return Err(ImgError::malformed(
                    "duplicate top-level moov box in AVIF container",
                    Some(bx.offset),
                ));
            }
            found_moov = Some((bx.body, bx.body_offset));
        } else {
            guard.leave();
        }
    }

    Ok(AvifContainer {
        meta: found_meta,
        moov: found_moov,
    })
}

fn parse_meta_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let _version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;

    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"pitm" => parse_pitm(bx.body, bx.body_offset, meta),
            b"idat" => {
                meta.idat = Some(bx.body);
                Ok(())
            }
            b"iinf" => parse_iinf(bx.body, bx.body_offset, budget, guard, meta),
            b"iloc" => parse_iloc(bx.body, bx.body_offset, budget, meta),
            b"iprp" => parse_iprp(bx.body, bx.body_offset, budget, guard, meta),
            b"iref" => parse_iref(bx.body, bx.body_offset, budget, guard, meta),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_pitm(body: &[u8], base_offset: u64, meta: &mut AvifMeta<'_>) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let id = match version {
        0 => u32::from(cur.read_u16_be()?),
        1 => cur.read_u32_be()?,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF pitm version {other}"),
                Some(base_offset),
            ));
        }
    };
    meta.primary_item_id = Some(id);
    Ok(())
}

fn parse_iinf(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iinf {
        return Err(ImgError::malformed(
            "duplicate AVIF iinf box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iinf = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let count = if version == 0 {
        u32::from(cur.read_u16_be()?)
    } else {
        cur.read_u32_be()?
    };
    add_ifd_entries(&mut meta.total_iinf_items, count, budget)?;

    let mut seen = 0u32;
    while !cur.is_empty() && seen < count {
        let bx = next_box(&mut cur, guard)?;
        if &bx.fourcc == b"infe" {
            let mut ic = SafeCursor::with_base_offset(bx.body, bx.body_offset);
            let res = (|| -> ImgResult<()> {
                let iv = ic.read_u8()?;
                let _iflags = ic.read_array::<3>()?;
                if iv == 2 || iv == 3 {
                    let item_id = if iv == 2 {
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

fn read_sized_be(cur: &mut SafeCursor<'_>, size: u8) -> ImgResult<u64> {
    match size {
        0 => Ok(0),
        4 => Ok(u64::from(cur.read_u32_be()?)),
        8 => cur.read_u64_be(),
        other => Err(ImgError::malformed(
            format!("invalid AVIF iloc field size {other}"),
            Some(cur.stream_offset()),
        )),
    }
}

fn parse_iloc(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iloc {
        return Err(ImgError::malformed(
            "duplicate AVIF iloc box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iloc = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let s1 = cur.read_u8()?;
    let s2 = cur.read_u8()?;
    let offset_size = s1 >> 4;
    let length_size = s1 & 0x0F;
    let base_offset_size = s2 >> 4;
    let index_size = if version == 1 || version == 2 {
        s2 & 0x0F
    } else {
        0
    };
    let item_count = match version {
        0 | 1 => u32::from(cur.read_u16_be()?),
        2 => cur.read_u32_be()?,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF iloc version {other}"),
                Some(base_offset),
            ));
        }
    };
    add_ifd_entries(&mut meta.total_iloc_items, item_count, budget)?;
    for _ in 0..item_count {
        let item_id = if version < 2 {
            u32::from(cur.read_u16_be()?)
        } else {
            cur.read_u32_be()?
        };
        let construction_method = if version == 1 || version == 2 {
            (cur.read_u16_be()? & 0x0F) as u8
        } else {
            0
        };
        let data_ref_idx = cur.read_u16_be()?;
        if data_ref_idx != 0 {
            return Err(ImgError::unsupported(
                format!("AVIF external iloc data_reference_index {data_ref_idx} is unsupported"),
                Some(cur.stream_offset()),
            ));
        }
        let item_base = read_sized_be(&mut cur, base_offset_size)?;
        let ext_count = cur.read_u16_be()?;
        add_ifd_entries(&mut meta.total_iloc_extents, u32::from(ext_count), budget)?;
        let ext_storage = u64::from(meta.total_iloc_extents)
            .saturating_mul(std::mem::size_of::<ItemExtent>() as u64);
        budget.check_alloc_bytes(ext_storage)?;
        let mut extents = Vec::with_capacity(usize::from(ext_count));
        for _ in 0..ext_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _ = read_sized_be(&mut cur, index_size)?;
            }
            let ext_off = read_sized_be(&mut cur, offset_size)?;
            let ext_len = read_sized_be(&mut cur, length_size)?;
            let abs_off = item_base.checked_add(ext_off).ok_or_else(|| {
                ImgError::overflow("avif_iloc_offset", Some(item_base), Some(ext_off))
            })?;
            let _ = abs_off
                .checked_add(ext_len)
                .ok_or_else(|| ImgError::overflow("avif_iloc_end", Some(abs_off), Some(ext_len)))?;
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
    meta: &mut AvifMeta<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"ipco" => parse_ipco(bx.body, bx.body_offset, budget, guard, meta),
            b"ipma" => parse_ipma(bx.body, bx.body_offset, budget, meta),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_ipco<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let prop_res = (|| -> ImgResult<ItemProperty<'a>> {
            match &bx.fourcc {
                b"ispe" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    pc.skip(4)?; // FullBox version + flags
                    let width = pc.read_u32_be()?;
                    let height = pc.read_u32_be()?;
                    if width == 0 || height == 0 {
                        return Err(ImgError::malformed(
                            "AVIF ispe has zero dimension",
                            Some(bx.offset),
                        ));
                    }
                    budget.check_dimensions(width, height)?;
                    Ok(ItemProperty::Ispe { width, height })
                }
                b"av1C" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF av1C property",
                            Some(bx.offset),
                        ));
                    }
                    Ok(ItemProperty::Av1C(bx.body))
                }
                b"colr" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    let kind = pc.read_array::<4>()?;
                    match &kind {
                        b"nclx" => {
                            let primaries = pc.read_u16_be()?;
                            let transfer = pc.read_u16_be()?;
                            let matrix = pc.read_u16_be()?;
                            let flags = pc.read_u8()?;
                            Ok(ItemProperty::ColrNclx(NclxColor {
                                primaries,
                                transfer,
                                matrix,
                                full_range: (flags & 0x80) != 0,
                            }))
                        }
                        b"prof" | b"rICC" => {
                            let icc = &bx.body[4..];
                            meta.metadata_bytes =
                                meta.metadata_bytes.saturating_add(icc.len() as u64);
                            budget.check_metadata_bytes(meta.metadata_bytes)?;
                            Ok(ItemProperty::ColrIcc(icc))
                        }
                        _ => Ok(ItemProperty::KnownDescriptive),
                    }
                }
                b"auxC" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF auxC property",
                            Some(bx.offset),
                        ));
                    }
                    let rest = &bx.body[4..];
                    meta.metadata_bytes = meta.metadata_bytes.saturating_add(rest.len() as u64);
                    budget.check_metadata_bytes(meta.metadata_bytes)?;
                    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                    let urn = std::str::from_utf8(&rest[..nul]).map_err(|_| {
                        ImgError::malformed("invalid UTF-8 in AVIF auxC URN", Some(bx.offset))
                    })?;
                    Ok(ItemProperty::AuxC(urn))
                }
                b"pixi" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    pc.skip(4)?;
                    let n = usize::from(pc.read_u8()?);
                    let bits = pc.read_bytes(n)?;
                    let max_b = bits.iter().copied().max().unwrap_or(8);
                    Ok(ItemProperty::Pixi(max_b))
                }
                b"irot" => {
                    let &b = bx.body.first().ok_or_else(|| {
                        ImgError::malformed("truncated AVIF irot property", Some(bx.offset))
                    })?;
                    Ok(ItemProperty::Irot(b & 0x03))
                }
                b"imir" => {
                    let &b = bx.body.first().ok_or_else(|| {
                        ImgError::malformed("truncated AVIF imir property", Some(bx.offset))
                    })?;
                    Ok(ItemProperty::Imir(b & 0x01))
                }
                b"cmpd" => Ok(ItemProperty::Cmpd(bx.body)),
                b"uncC" => Ok(ItemProperty::UncC(bx.body)),
                b"cmpC" => Ok(ItemProperty::CmpC),
                b"pasp" | b"clli" | b"mdcv" | b"lsel" | b"a1op" | b"a1lx" => {
                    Ok(ItemProperty::KnownDescriptive)
                }
                other => Ok(ItemProperty::Unknown(*other)),
            }
        })();
        guard.leave();
        meta.properties.push(prop_res?);
        budget.check_ifd_entries(u32::try_from(meta.properties.len()).unwrap_or(u32::MAX))?;
    }
    Ok(())
}

fn parse_ipma(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let flags_b = cur.read_array::<3>()?;
    let wide_index = (flags_b[2] & 1) != 0;
    let entry_count = cur.read_u32_be()?;
    add_ifd_entries(&mut meta.total_ipma_entries, entry_count, budget)?;
    for _ in 0..entry_count {
        let item_id = if version < 1 {
            u32::from(cur.read_u16_be()?)
        } else {
            cur.read_u32_be()?
        };
        let assoc_count = cur.read_u8()?;
        add_ifd_entries(&mut meta.total_ipma_assocs, u32::from(assoc_count), budget)?;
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
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iref {
        return Err(ImgError::malformed(
            "duplicate AVIF iref box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iref = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    if version > 1 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF iref version {version}"),
            Some(base_offset),
        ));
    }
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            let mut rc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
            let from_id = if version == 0 {
                u32::from(rc.read_u16_be()?)
            } else {
                rc.read_u32_be()?
            };
            let ref_count = rc.read_u16_be()?;
            add_ifd_entries(&mut meta.total_iref_refs, u32::from(ref_count), budget)?;
            for _ in 0..ref_count {
                let to_id = if version == 0 {
                    u32::from(rc.read_u16_be()?)
                } else {
                    rc.read_u32_be()?
                };
                if from_id == to_id {
                    return Err(ImgError::CycleDetected {
                        offset: bx.offset,
                        step: guard.steps(),
                        depth: guard.depth(),
                        limit: Some(u64::from(budget.max_recursion_depth)),
                    });
                }
                match &bx.fourcc {
                    b"dimg" => meta.dimg.entry(from_id).or_default().push(to_id),
                    b"auxl" => meta.auxl.push((from_id, to_id)),
                    b"cdsc" => meta.cdsc.push((from_id, to_id)),
                    b"prem" => {
                        meta.prem.insert((from_id, to_id));
                    }
                    _ => {}
                }
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(())
}

fn resolve_item_props<'a>(meta: &'a AvifMeta<'a>, item_id: u32) -> ImgResult<ResolvedProps<'a>> {
    let mut out = ResolvedProps::default();
    let Some(assocs) = meta.associations.get(&item_id) else {
        return Ok(out);
    };
    let mut saw_irot = false;
    let mut saw_imir = false;
    for assoc in assocs {
        let idx = usize::from(assoc.index) - 1;
        let prop = meta.properties.get(idx).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF ipma property index out of range",
                None,
                meta.properties.len() as u64,
                u64::from(assoc.index),
            )
        })?;
        match prop {
            ItemProperty::Ispe { width, height } => out.ispe = Some((*width, *height)),
            ItemProperty::Av1C(bytes) => out.av1c = Some(bytes),
            ItemProperty::ColrNclx(n) => out.nclx = Some(*n),
            ItemProperty::ColrIcc(bytes) => out.icc = Some(bytes),
            ItemProperty::Cmpd(raw) => {
                if out.cmpd.is_some() {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple cmpd properties"),
                        None,
                    ));
                }
                out.cmpd = Some(raw);
            }
            ItemProperty::UncC(raw) => {
                if out.uncc.is_some() {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple uncC properties"),
                        None,
                    ));
                }
                out.uncc = Some(raw);
            }
            ItemProperty::CmpC => {
                if assoc.essential {
                    return Err(ImgError::unsupported(
                        "unsupported essential ISOBMFF cmpC compression property",
                        None,
                    ));
                }
                out.has_cmpc = true;
            }
            ItemProperty::AuxC(_) | ItemProperty::KnownDescriptive => {}
            ItemProperty::Pixi(b) => out.max_pixi_bits = Some(*b),
            ItemProperty::Irot(angle) => {
                if saw_irot {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple irot properties"),
                        None,
                    ));
                }
                saw_irot = true;
                out.transforms.push(Transform::Rotate(*angle));
            }
            ItemProperty::Imir(axis) => {
                if saw_imir {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple imir properties"),
                        None,
                    ));
                }
                saw_imir = true;
                out.transforms.push(Transform::Mirror(*axis));
            }
            ItemProperty::Unknown(fourcc) if assoc.essential => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported essential AVIF item property `{}`",
                        String::from_utf8_lossy(fourcc)
                    ),
                    None,
                ));
            }
            ItemProperty::Unknown(_) => {}
        }
    }
    Ok(out)
}

fn item_aux_type<'a>(meta: &'a AvifMeta<'a>, item_id: u32) -> ImgResult<Option<&'a str>> {
    let Some(assocs) = meta.associations.get(&item_id) else {
        return Ok(None);
    };
    let mut aux_type = None;
    for assoc in assocs {
        let idx = usize::from(assoc.index) - 1;
        let prop = meta.properties.get(idx).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF ipma property index out of range",
                None,
                meta.properties.len() as u64,
                u64::from(assoc.index),
            )
        })?;
        if let ItemProperty::AuxC(urn) = prop {
            aux_type = Some(*urn);
        }
    }
    Ok(aux_type)
}

fn find_alpha_item(meta: &AvifMeta<'_>, primary_id: u32) -> ImgResult<Option<u32>> {
    for &(from_id, to_id) in &meta.auxl {
        if to_id != primary_id {
            continue;
        }
        // Inspect only `auxC` here so unrelated auxiliary items (e.g. gain/depth maps)
        // with essential unknown properties do not abort decoding the primary image.
        if matches!(
            item_aux_type(meta, from_id)?,
            Some(ALPHA_URN_CICP | ALPHA_URN_HEVC)
        ) {
            return Ok(Some(from_id));
        }
    }
    Ok(None)
}

fn read_item_data<'a>(
    src: &'a [u8],
    meta: &AvifMeta<'a>,
    item_id: u32,
    budget: &ResourceBudget,
) -> ImgResult<Cow<'a, [u8]>> {
    let loc = meta.locations.get(&item_id).ok_or_else(|| {
        ImgError::malformed(format!("AVIF item {item_id} missing iloc entry"), None)
    })?;
    let backing = match loc.construction_method {
        0 => src,
        1 => meta.idat.ok_or_else(|| {
            ImgError::malformed(
                format!("AVIF item {item_id} uses idat construction without idat box"),
                None,
            )
        })?,
        other => {
            return Err(ImgError::unsupported(
                format!("AVIF iloc construction_method {other} is unsupported"),
                None,
            ));
        }
    };
    if loc.extents.is_empty() {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} has zero iloc extents"),
            None,
        ));
    }

    let resolve_extent = |ext: ItemExtent| -> ImgResult<&'a [u8]> {
        let start = usize::try_from(ext.offset)
            .map_err(|_| ImgError::overflow("avif_extent_start", Some(ext.offset), None))?;
        if start > backing.len() {
            return Err(ImgError::malformed_bounds(
                "AVIF iloc extent offset exceeds container length",
                Some(ext.offset),
                backing.len() as u64,
                ext.offset,
            ));
        }
        let len = if ext.length == 0 {
            backing.len() - start
        } else {
            usize::try_from(ext.length)
                .map_err(|_| ImgError::overflow("avif_extent_len", Some(ext.length), None))?
        };
        let end = start.checked_add(len).ok_or_else(|| {
            ImgError::overflow("avif_extent_end", Some(start as u64), Some(len as u64))
        })?;
        backing.get(start..end).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF iloc extent extends past container length",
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
                "avif_item_total_bytes",
                Some(total),
                Some(slice.len() as u64),
            )
        })?;
    }
    budget.check_chunk_bytes(total)?;
    budget.check_alloc_bytes(total)?;
    check_ratio(budget, src.len() as u64, total)?;
    let cap = usize::try_from(total)
        .map_err(|_| ImgError::overflow("avif_item_total_usize", Some(total), None))?;
    let mut buf = Vec::with_capacity(cap);
    for &ext in &loc.extents {
        buf.extend_from_slice(resolve_extent(ext)?);
    }
    Ok(Cow::Owned(buf))
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, n: u32) -> Option<u32> {
        let mut val = 0u32;
        for _ in 0..n {
            let byte = *self.data.get(self.bit_pos >> 3)?;
            let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
            val = (val << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Some(val)
    }

    fn flag(&mut self) -> Option<bool> {
        self.read_bits(1).map(|v| v != 0)
    }

    fn skip_uvlc(&mut self) -> Option<()> {
        let mut zeros = 0u32;
        while !self.flag()? {
            zeros += 1;
            if zeros > 64 {
                return None;
            }
        }
        if zeros < 32 {
            let _ = self.read_bits(zeros)?;
        }
        Some(())
    }
}

fn read_leb128(data: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u64;
    for i in 0..8 {
        let &b = data.get(i)?;
        value |= u64::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

/// Parse `max_frame_width` and `max_frame_height` from an AV1 `OBU_SEQUENCE_HEADER` payload
/// (AV1 bitstream spec §5.5.1) so oversized frames are rejected before `fabric_av1` allocates.
fn parse_av1_seq_header_dims(payload: &[u8]) -> ImgResult<(u32, u32)> {
    let mut r = BitReader::new(payload);
    let dims = (|| -> Option<(u32, u32)> {
        let _profile = r.read_bits(3)?;
        let _still_picture = r.flag()?;
        let reduced = r.flag()?;
        if reduced {
            let _level = r.read_bits(5)?;
        } else {
            let mut decoder_model_info_present = false;
            if r.flag()? {
                let _ = r.read_bits(32)?;
                let _ = r.read_bits(32)?;
                if r.flag()? {
                    r.skip_uvlc()?;
                }
                decoder_model_info_present = r.flag()?;
            }
            let mut buffer_delay_len = 0u32;
            if decoder_model_info_present {
                buffer_delay_len = r.read_bits(5)? + 1;
                let _ = r.read_bits(32)?;
                let _ = r.read_bits(5)?;
                let _ = r.read_bits(5)?;
            }
            let init_display_delay = r.flag()?;
            let op_count = r.read_bits(5)? + 1;
            for _ in 0..op_count {
                let _idc = r.read_bits(12)?;
                let level = r.read_bits(5)?;
                if level > 7 {
                    let _tier = r.read_bits(1)?;
                }
                if decoder_model_info_present && r.flag()? {
                    let _ = r.read_bits(buffer_delay_len)?;
                    let _ = r.read_bits(buffer_delay_len)?;
                    let _ = r.read_bits(1)?;
                }
                if init_display_delay && r.flag()? {
                    let _ = r.read_bits(4)?;
                }
            }
        }
        let w_bits = r.read_bits(4)? + 1;
        let h_bits = r.read_bits(4)? + 1;
        let max_w = r.read_bits(w_bits)?.checked_add(1)?;
        let max_h = r.read_bits(h_bits)?.checked_add(1)?;
        Some((max_w, max_h))
    })();
    dims.ok_or_else(|| ImgError::malformed("truncated AV1 sequence header OBU", None))
}

fn precheck_av1_obus(
    obus: &[u8],
    bytes_per_pixel: u64,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<Option<u64>> {
    let mut pos = 0usize;
    let mut seq_max_px: Option<u64> = None;
    while pos < obus.len() {
        let header = obus[pos];
        if (header & 0x80) != 0 {
            return Err(ImgError::malformed(
                "AV1 OBU forbidden bit is set",
                Some(pos as u64),
            ));
        }
        let kind = (header >> 3) & 0x0F;
        let has_ext = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        let mut at = pos + 1;
        if has_ext {
            if at >= obus.len() {
                return Err(ImgError::malformed(
                    "truncated AV1 OBU extension header",
                    Some(pos as u64),
                ));
            }
            at += 1;
        }
        let size = if has_size {
            let (sz, n) = read_leb128(&obus[at..]).ok_or_else(|| {
                ImgError::malformed("truncated AV1 OBU leb128 size", Some(at as u64))
            })?;
            at += n;
            usize::try_from(sz).map_err(|_| ImgError::overflow("av1_obu_size", Some(sz), None))?
        } else {
            obus.len() - at
        };
        let end = at
            .checked_add(size)
            .ok_or_else(|| ImgError::overflow("av1_obu_end", Some(at as u64), Some(size as u64)))?;
        if end > obus.len() {
            return Err(ImgError::malformed_bounds(
                "truncated AV1 OBU payload",
                Some(pos as u64),
                end as u64,
                obus.len() as u64,
            ));
        }
        if kind == OBU_SEQUENCE_HEADER {
            let (max_w, max_h) = parse_av1_seq_header_dims(&obus[at..end])?;
            let px = budget.check_dimensions(max_w, max_h)?;
            let est = px.checked_mul(bytes_per_pixel).ok_or_else(|| {
                ImgError::overflow("av1_seq_live_bytes", Some(px), Some(bytes_per_pixel))
            })?;
            budget.check_alloc_bytes(est)?;
            check_ratio(budget, src_len, est)?;
            seq_max_px = seq_max_px.max(Some(px));
        }
        pos = end;
    }
    Ok(seq_max_px)
}

fn map_av1_error(err: Av1Error) -> ImgError {
    match err {
        Av1Error::Unsupported(msg) => ImgError::unsupported(format!("AV1 decode: {msg}"), None),
        Av1Error::TooLarge { width, height } => ImgError::malformed(
            format!("AV1 frame {width}x{height} exceeds decoder limit"),
            None,
        ),
        other => ImgError::malformed(format!("AV1 decode failed: {other}"), None),
    }
}

fn decode_av01_picture(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    channels: u64,
    budget: &ResourceBudget,
) -> ImgResult<Picture> {
    let src_len = src.len() as u64;
    let payload = read_item_data(src, meta, item_id, budget)?;
    let mut high_bd = props.max_pixi_bits.is_some_and(|b| b > 8);
    let mut saw_seq = false;
    if let Some(av1c) = props.av1c {
        let cfg = read_av1c(av1c).map_err(map_av1_error)?;
        if cfg.bit_depth > 8 {
            high_bd = true;
        }
        let bpp = channels * if high_bd { 2 } else { 1 };
        if !cfg.config_obus.is_empty() {
            saw_seq |= precheck_av1_obus(cfg.config_obus, bpp, src_len, budget)?.is_some();
        }
    }
    let bpp = channels * if high_bd { 2 } else { 1 };
    if let Some((iw, ih)) = props.ispe {
        let px = budget.check_dimensions(iw, ih)?;
        let est = px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("avif_ispe_bytes", Some(px), Some(bpp)))?;
        budget.check_alloc_bytes(est)?;
        check_ratio(budget, src_len, est)?;
    }
    saw_seq |= precheck_av1_obus(&payload, bpp, src_len, budget)?.is_some();
    if !saw_seq {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} contains no AV1 sequence header OBU"),
            None,
        ));
    }

    let mut decoder = match props.av1c {
        Some(av1c) => Decoder::from_av1c(av1c).map_err(map_av1_error)?,
        None => Decoder::new(),
    };
    let mut pics = decoder.decode(&payload).map_err(map_av1_error)?;
    if pics.is_empty() {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} decoded zero AV1 frames"),
            None,
        ));
    }
    let pic = pics.swap_remove(0);
    if !matches!(pic.bit_depth, 8 | 10) {
        return Err(ImgError::unsupported(
            format!("unsupported AV1 bit depth {}", pic.bit_depth),
            None,
        ));
    }
    let pw = u32::try_from(pic.width)
        .map_err(|_| ImgError::overflow("avif_pic_width", Some(pic.width as u64), None))?;
    let ph = u32::try_from(pic.height)
        .map_err(|_| ImgError::overflow("avif_pic_height", Some(pic.height as u64), None))?;
    if pw == 0 || ph == 0 {
        return Err(ImgError::malformed("AV1 decoded zero-sized frame", None));
    }
    if let Some((iw, ih)) = props.ispe
        && (iw != pw || ih != ph)
    {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} ispe {iw}x{ih} mismatches decoded AV1 frame {pw}x{ph}"),
            None,
        ));
    }
    let px = budget.check_dimensions(pw, ph)?;
    let actual_bpp = channels * if pic.bit_depth > 8 { 2 } else { 1 };
    let est = px
        .checked_mul(actual_bpp)
        .ok_or_else(|| ImgError::overflow("avif_pic_bytes", Some(px), Some(actual_bpp)))?;
    budget.check_alloc_bytes(est)?;
    check_ratio(budget, src_len, est)?;
    Ok(pic)
}

struct GridSpec {
    rows: u32,
    cols: u32,
    out_w: u32,
    out_h: u32,
}

fn parse_grid_descriptor(data: &[u8], budget: &ResourceBudget) -> ImgResult<GridSpec> {
    let mut cur = SafeCursor::new(data);
    let version = cur.read_u8()?;
    if version != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported AVIF ImageGrid version {version}"),
            Some(0),
        ));
    }
    let flags = cur.read_u8()?;
    let rows = u32::from(cur.read_u8()?) + 1;
    let cols = u32::from(cur.read_u8()?) + 1;
    let (out_w, out_h) = if (flags & 1) != 0 {
        (cur.read_u32_be()?, cur.read_u32_be()?)
    } else {
        (u32::from(cur.read_u16_be()?), u32::from(cur.read_u16_be()?))
    };
    if out_w == 0 || out_h == 0 {
        return Err(ImgError::malformed(
            "AVIF ImageGrid has zero output dimension",
            Some(4),
        ));
    }
    budget.check_dimensions(out_w, out_h)?;
    let tile_count = rows * cols;
    budget.check_ifd_entries(tile_count)?;
    if u64::from(tile_count) > budget.max_tile_count {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TileCount,
            budget.max_tile_count,
            u64::from(tile_count),
        ));
    }
    Ok(GridSpec {
        rows,
        cols,
        out_w,
        out_h,
    })
}

fn enter_item(
    item_id: u32,
    active: &mut HashSet<u32>,
    depth: u32,
    tile_steps: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    *tile_steps = tile_steps.saturating_add(1);
    if *tile_steps > budget.max_tile_count {
        return Err(ImgError::budget_exceeded(
            BudgetKind::TileCount,
            budget.max_tile_count,
            *tile_steps,
        ));
    }
    if depth > budget.max_recursion_depth {
        return Err(ImgError::budget_exceeded(
            BudgetKind::RecursionDepth,
            u64::from(budget.max_recursion_depth),
            u64::from(depth),
        ));
    }
    if !active.insert(item_id) {
        return Err(ImgError::CycleDetected {
            offset: 0,
            step: *tile_steps,
            depth,
            limit: Some(u64::from(budget.max_recursion_depth)),
        });
    }
    Ok(())
}

fn grid_canvas_bytes(grid: &GridSpec, channels: u64, elem_bytes: u64) -> ImgResult<(u64, u64)> {
    let samples = u64::from(grid.out_w)
        .checked_mul(u64::from(grid.out_h))
        .and_then(|px| px.checked_mul(channels))
        .ok_or_else(|| {
            ImgError::overflow(
                "avif_grid_samples",
                Some(u64::from(grid.out_w)),
                Some(u64::from(grid.out_h)),
            )
        })?;
    let bytes = samples.checked_mul(elem_bytes).ok_or_else(|| {
        ImgError::overflow("avif_grid_canvas_bytes", Some(samples), Some(elem_bytes))
    })?;
    Ok((samples, bytes))
}

fn alloc_grid_canvas(
    grid: &GridSpec,
    channels: u64,
    bit_depth: u8,
    tile_bytes: u64,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<(RasterSamples, u64)> {
    let elem = if bit_depth > 8 { 2u64 } else { 1u64 };
    let (samples, canvas_bytes) = grid_canvas_bytes(grid, channels, elem)?;
    let peak = canvas_bytes.checked_add(tile_bytes).ok_or_else(|| {
        ImgError::overflow("avif_grid_peak_bytes", Some(canvas_bytes), Some(tile_bytes))
    })?;
    budget.check_alloc_bytes(peak)?;
    check_ratio(budget, src_len, canvas_bytes)?;
    let n = usize::try_from(samples)
        .map_err(|_| ImgError::overflow("avif_grid_samples_usize", Some(samples), None))?;
    let buf = if bit_depth == 8 {
        RasterSamples::U8(vec![0u8; n])
    } else {
        RasterSamples::U16(vec![0u16; n])
    };
    Ok((buf, canvas_bytes))
}

fn decode_rgb_item(
    ctx: &mut DecodeCtx<'_>,
    item_id: u32,
    budget: &ResourceBudget,
    depth: u32,
    inherited_nclx: Option<NclxColor>,
) -> ImgResult<DecodedRgb> {
    enter_item(item_id, &mut ctx.active, depth, &mut ctx.tile_steps, budget)?;
    let res = (|| -> ImgResult<DecodedRgb> {
        let src = ctx.src;
        let meta = ctx.meta;
        let item_type = meta.item_types.get(&item_id).copied().ok_or_else(|| {
            ImgError::malformed(format!("AVIF item {item_id} missing infe type"), None)
        })?;
        let props = resolve_item_props(meta, item_id)?;
        let effective_nclx = props.nclx.or(inherited_nclx);
        let mut decoded = match &item_type {
            b"av01" => {
                let pic = decode_av01_picture(src, meta, item_id, &props, 3, budget)?;
                let samples = picture_to_rgb(&pic, effective_nclx)?;
                DecodedRgb {
                    width: pic.width as u32,
                    height: pic.height as u32,
                    bit_depth: pic.bit_depth,
                    samples,
                    tile_grid: None,
                    tile_shape: None,
                    nclx: effective_nclx,
                    icc: props.icc.map(Arc::from),
                }
            }
            b"unci" => decode_unci_rgb(src, meta, item_id, &props, effective_nclx, budget)?,
            b"grid" => {
                let grid = {
                    let desc = read_item_data(src, meta, item_id, budget)?;
                    parse_grid_descriptor(&desc, budget)?
                };
                let (_, min_canvas) = grid_canvas_bytes(&grid, 3, 1)?;
                budget.check_alloc_bytes(min_canvas)?;
                check_ratio(budget, src.len() as u64, min_canvas)?;
                let tiles = meta.dimg.get(&item_id).ok_or_else(|| {
                    ImgError::malformed(
                        format!("AVIF grid item {item_id} missing dimg references"),
                        None,
                    )
                })?;
                let expected = (grid.rows * grid.cols) as usize;
                if tiles.len() != expected {
                    return Err(ImgError::malformed_bounds(
                        "AVIF grid dimg tile count mismatch",
                        None,
                        expected as u64,
                        tiles.len() as u64,
                    ));
                }
                let mut canvas: Option<(u8, u32, u32, RasterSamples)> = None;
                let mut held_canvas_bytes = 0u64;
                let mut first_nclx = None;
                let mut first_icc = None;
                for (idx, &tid) in tiles.iter().enumerate() {
                    let tile = if held_canvas_bytes > 0 {
                        let child_budget = remaining_budget(budget, held_canvas_bytes)?;
                        decode_rgb_item(ctx, tid, &child_budget, depth + 1, effective_nclx)?
                    } else {
                        decode_rgb_item(ctx, tid, budget, depth + 1, effective_nclx)?
                    };
                    let (bd, tw, th, dst) = match &mut canvas {
                        None => {
                            validate_grid_coverage(&grid, tile.width, tile.height)?;
                            let (buf, cb) = alloc_grid_canvas(
                                &grid,
                                3,
                                tile.bit_depth,
                                tile.samples.byte_len(),
                                src.len() as u64,
                                budget,
                            )?;
                            held_canvas_bytes = cb;
                            first_nclx = tile.nclx;
                            first_icc = tile.icc;
                            canvas.insert((tile.bit_depth, tile.width, tile.height, buf))
                        }
                        Some(c) => {
                            if tile.width != c.1 || tile.height != c.2 {
                                return Err(ImgError::malformed(
                                    format!(
                                        "AVIF grid tile {tid} size {}x{} mismatches {}x{}",
                                        tile.width, tile.height, c.1, c.2
                                    ),
                                    None,
                                ));
                            }
                            if tile.bit_depth != c.0 {
                                return Err(ImgError::malformed(
                                    format!(
                                        "AVIF grid tile {tid} bit depth {} mismatches {}",
                                        tile.bit_depth, c.0
                                    ),
                                    None,
                                ));
                            }
                            c
                        }
                    };
                    let _ = bd;
                    let r = (idx as u32) / grid.cols;
                    let c = (idx as u32) % grid.cols;
                    blit_tile(
                        dst,
                        (grid.out_w, grid.out_h),
                        &tile.samples,
                        (*tw, *th),
                        (c.saturating_mul(*tw), r.saturating_mul(*th)),
                        3,
                    );
                }
                let (bd, tw, th, samples) = canvas
                    .ok_or_else(|| ImgError::malformed("AVIF grid has no decoded tiles", None))?;
                DecodedRgb {
                    width: grid.out_w,
                    height: grid.out_h,
                    bit_depth: bd,
                    samples,
                    tile_grid: Some((grid.cols, grid.rows)),
                    tile_shape: Some((tw, th)),
                    nclx: props.nclx.or(first_nclx),
                    icc: props.icc.map(Arc::from).or(first_icc),
                }
            }
            other => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported AVIF primary item type `{}`",
                        String::from_utf8_lossy(other)
                    ),
                    None,
                ));
            }
        };
        if !props.transforms.is_empty() {
            let (nw, nh, ns) = apply_transforms(
                decoded.width,
                decoded.height,
                3,
                decoded.samples,
                &props.transforms,
                budget,
            )?;
            decoded.width = nw;
            decoded.height = nh;
            decoded.samples = ns;
        }
        Ok(decoded)
    })();
    ctx.active.remove(&item_id);
    res
}

fn decode_alpha_item(
    ctx: &mut DecodeCtx<'_>,
    item_id: u32,
    budget: &ResourceBudget,
    depth: u32,
) -> ImgResult<DecodedAlpha> {
    enter_item(item_id, &mut ctx.active, depth, &mut ctx.tile_steps, budget)?;
    let res = (|| -> ImgResult<DecodedAlpha> {
        let src = ctx.src;
        let meta = ctx.meta;
        let item_type = meta.item_types.get(&item_id).copied().ok_or_else(|| {
            ImgError::malformed(format!("AVIF alpha item {item_id} missing infe type"), None)
        })?;
        let props = resolve_item_props(meta, item_id)?;
        let mut decoded = match &item_type {
            b"av01" => {
                let pic = decode_av01_picture(src, meta, item_id, &props, 1, budget)?;
                let full_range = props.nclx.map_or(pic.full_range, |n| n.full_range);
                let samples = picture_to_alpha(&pic, full_range);
                DecodedAlpha {
                    width: pic.width as u32,
                    height: pic.height as u32,
                    bit_depth: pic.bit_depth,
                    samples,
                }
            }
            b"unci" => decode_unci_alpha(src, meta, item_id, &props, budget)?,
            b"grid" => {
                let grid = {
                    let desc = read_item_data(src, meta, item_id, budget)?;
                    parse_grid_descriptor(&desc, budget)?
                };
                let (_, min_canvas) = grid_canvas_bytes(&grid, 1, 1)?;
                budget.check_alloc_bytes(min_canvas)?;
                check_ratio(budget, src.len() as u64, min_canvas)?;
                let tiles = meta.dimg.get(&item_id).ok_or_else(|| {
                    ImgError::malformed(
                        format!("AVIF alpha grid item {item_id} missing dimg references"),
                        None,
                    )
                })?;
                let expected = (grid.rows * grid.cols) as usize;
                if tiles.len() != expected {
                    return Err(ImgError::malformed_bounds(
                        "AVIF alpha grid dimg tile count mismatch",
                        None,
                        expected as u64,
                        tiles.len() as u64,
                    ));
                }
                let mut canvas: Option<(u8, u32, u32, RasterSamples)> = None;
                let mut held_canvas_bytes = 0u64;
                for (idx, &tid) in tiles.iter().enumerate() {
                    let tile = if held_canvas_bytes > 0 {
                        let child_budget = remaining_budget(budget, held_canvas_bytes)?;
                        decode_alpha_item(ctx, tid, &child_budget, depth + 1)?
                    } else {
                        decode_alpha_item(ctx, tid, budget, depth + 1)?
                    };
                    let (_, tw, th, dst) = match &mut canvas {
                        None => {
                            validate_grid_coverage(&grid, tile.width, tile.height)?;
                            let (buf, cb) = alloc_grid_canvas(
                                &grid,
                                1,
                                tile.bit_depth,
                                tile.samples.byte_len(),
                                src.len() as u64,
                                budget,
                            )?;
                            held_canvas_bytes = cb;
                            canvas.insert((tile.bit_depth, tile.width, tile.height, buf))
                        }
                        Some(c) => {
                            if tile.width != c.1 || tile.height != c.2 || tile.bit_depth != c.0 {
                                return Err(ImgError::malformed(
                                    format!("AVIF alpha grid tile {tid} shape/depth mismatch"),
                                    None,
                                ));
                            }
                            c
                        }
                    };
                    let r = (idx as u32) / grid.cols;
                    let c = (idx as u32) % grid.cols;
                    blit_tile(
                        dst,
                        (grid.out_w, grid.out_h),
                        &tile.samples,
                        (*tw, *th),
                        (c.saturating_mul(*tw), r.saturating_mul(*th)),
                        1,
                    );
                }
                let (bd, _, _, samples) = canvas.ok_or_else(|| {
                    ImgError::malformed("AVIF alpha grid has no decoded tiles", None)
                })?;
                DecodedAlpha {
                    width: grid.out_w,
                    height: grid.out_h,
                    bit_depth: bd,
                    samples,
                }
            }
            other => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported AVIF alpha item type `{}`",
                        String::from_utf8_lossy(other)
                    ),
                    None,
                ));
            }
        };
        if !props.transforms.is_empty() {
            let (nw, nh, ns) = apply_transforms(
                decoded.width,
                decoded.height,
                1,
                decoded.samples,
                &props.transforms,
                budget,
            )?;
            decoded.width = nw;
            decoded.height = nh;
            decoded.samples = ns;
        }
        Ok(decoded)
    })();
    ctx.active.remove(&item_id);
    res
}

fn validate_grid_coverage(grid: &GridSpec, tw: u32, th: u32) -> ImgResult<()> {
    let total_w = u64::from(grid.cols) * u64::from(tw);
    let total_h = u64::from(grid.rows) * u64::from(th);
    if total_w < u64::from(grid.out_w) || total_h < u64::from(grid.out_h) {
        return Err(ImgError::malformed(
            format!(
                "AVIF grid tiles cover {total_w}x{total_h}, smaller than output {}x{}",
                grid.out_w, grid.out_h
            ),
            None,
        ));
    }
    Ok(())
}

fn blit_slice<T: Copy>(
    dst: &mut [T],
    dst_dims: (u32, u32),
    src: &[T],
    src_dims: (u32, u32),
    origin: (u32, u32),
    ch: usize,
) {
    let (dw, dh) = (dst_dims.0 as usize, dst_dims.1 as usize);
    let (sw, sh) = (src_dims.0 as usize, src_dims.1 as usize);
    let (ox, oy) = (origin.0 as usize, origin.1 as usize);
    if ox >= dw || oy >= dh {
        return;
    }
    let copy_w = sw.min(dw - ox);
    let copy_h = sh.min(dh - oy);
    for y in 0..copy_h {
        let s_off = y * sw * ch;
        let d_off = ((oy + y) * dw + ox) * ch;
        dst[d_off..d_off + copy_w * ch].copy_from_slice(&src[s_off..s_off + copy_w * ch]);
    }
}

fn blit_tile(
    dst: &mut RasterSamples,
    dst_dims: (u32, u32),
    src: &RasterSamples,
    src_dims: (u32, u32),
    origin: (u32, u32),
    ch: usize,
) {
    match (dst, src) {
        (RasterSamples::U8(d), RasterSamples::U8(s)) => {
            blit_slice(d, dst_dims, s, src_dims, origin, ch);
        }
        (RasterSamples::U16(d), RasterSamples::U16(s)) => {
            blit_slice(d, dst_dims, s, src_dims, origin, ch);
        }
        _ => {}
    }
}

fn transform_vec<T: Copy + Default>(
    w: usize,
    h: usize,
    ch: usize,
    src: Vec<T>,
    t: Transform,
) -> (usize, usize, Vec<T>) {
    match t {
        Transform::Rotate(0) => (w, h, src),
        Transform::Rotate(angle) => {
            let (nw, nh) = if angle == 2 { (w, h) } else { (h, w) };
            let mut dst = vec![T::default(); nw * nh * ch];
            for y in 0..h {
                for x in 0..w {
                    let (dx, dy) = match angle {
                        1 => (y, w - 1 - x),         // 90 CCW
                        2 => (w - 1 - x, h - 1 - y), // 180
                        _ => (h - 1 - y, x),         // 270 CCW
                    };
                    let so = (y * w + x) * ch;
                    let doff = (dy * nw + dx) * ch;
                    dst[doff..doff + ch].copy_from_slice(&src[so..so + ch]);
                }
            }
            (nw, nh, dst)
        }
        Transform::Mirror(axis) => {
            let mut dst = vec![T::default(); w * h * ch];
            for y in 0..h {
                for x in 0..w {
                    let (dx, dy) = if axis == 0 {
                        (x, h - 1 - y)
                    } else {
                        (w - 1 - x, y)
                    };
                    let so = (y * w + x) * ch;
                    let doff = (dy * w + dx) * ch;
                    dst[doff..doff + ch].copy_from_slice(&src[so..so + ch]);
                }
            }
            (w, h, dst)
        }
    }
}

fn apply_transforms(
    mut w: u32,
    mut h: u32,
    ch: usize,
    mut samples: RasterSamples,
    transforms: &[Transform],
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, RasterSamples)> {
    let buf_bytes = samples.byte_len();
    let peak = buf_bytes
        .checked_mul(2)
        .ok_or_else(|| ImgError::overflow("avif_transform_peak_bytes", Some(buf_bytes), Some(2)))?;
    budget.check_alloc_bytes(peak)?;
    for &t in transforms {
        if matches!(t, Transform::Rotate(1 | 3)) {
            budget.check_dimensions(h, w)?;
        }
        samples = match samples {
            RasterSamples::U8(v) => {
                let (nw, nh, nv) = transform_vec(w as usize, h as usize, ch, v, t);
                w = nw as u32;
                h = nh as u32;
                RasterSamples::U8(nv)
            }
            RasterSamples::U16(v) => {
                let (nw, nh, nv) = transform_vec(w as usize, h as usize, ch, v, t);
                w = nw as u32;
                h = nh as u32;
                RasterSamples::U16(nv)
            }
        };
    }
    Ok((w, h, samples))
}

#[derive(Clone, Copy)]
enum YuvMatrix {
    Identity,
    YCgCo,
    KrKb { kr: f32, kb: f32 },
}

fn select_yuv_matrix(mc: u8) -> YuvMatrix {
    match mc {
        0 => YuvMatrix::Identity,
        1 => YuvMatrix::KrKb {
            kr: 0.2126,
            kb: 0.0722,
        }, // BT.709
        4 => YuvMatrix::KrKb { kr: 0.30, kb: 0.11 }, // FCC
        7 => YuvMatrix::KrKb {
            kr: 0.212,
            kb: 0.087,
        }, // SMPTE 240M
        8 => YuvMatrix::YCgCo,
        9 => YuvMatrix::KrKb {
            kr: 0.2627,
            kb: 0.0593,
        }, // BT.2020 NCL
        // 5 (BT.470BG), 6 (BT.601), 2 (Unspecified), and fallback.
        _ => YuvMatrix::KrKb {
            kr: 0.299,
            kb: 0.114,
        },
    }
}

fn picture_to_rgb(pic: &Picture, nclx: Option<NclxColor>) -> ImgResult<RasterSamples> {
    let mc = match nclx {
        Some(n) if n.matrix != 2 && n.matrix <= 255 => n.matrix as u8,
        _ => pic.matrix_coefficients,
    };
    let full_range = nclx.map_or(pic.full_range, |n| n.full_range);
    let matrix = select_yuv_matrix(mc);

    if matches!(matrix, YuvMatrix::Identity)
        && !pic.monochrome
        && (pic.subsampling_x || pic.subsampling_y)
    {
        return Err(ImgError::malformed(
            "AVIF Identity (GBR) matrix requires 4:4:4 chroma without subsampling",
            None,
        ));
    }

    let bd = u32::from(pic.bit_depth);
    let shift = bd - 8;
    let max_val = ((1u32 << bd) - 1) as f32;
    let (y_off, y_scale, c_mid, c_scale) = if full_range {
        (
            0.0f32,
            1.0 / max_val,
            (128u32 << shift) as f32,
            1.0 / max_val,
        )
    } else {
        (
            (16u32 << shift) as f32,
            1.0 / ((219u32 << shift) as f32),
            (128u32 << shift) as f32,
            1.0 / ((224u32 << shift) as f32),
        )
    };

    let (sx, sy) = (
        usize::from(pic.subsampling_x),
        usize::from(pic.subsampling_y),
    );
    let w = pic.width;
    let h = pic.height;

    let convert_px = |row: usize, x: usize| -> [f32; 3] {
        let yr = f32::from(pic.y.get(row * pic.y_stride + x));
        let yn = (yr - y_off) * y_scale;
        if pic.monochrome {
            return [yn, yn, yn];
        }
        let ci = (row >> sy) * pic.uv_stride + (x >> sx);
        let ur = f32::from(pic.u.get(ci));
        let vr = f32::from(pic.v.get(ci));
        match matrix {
            YuvMatrix::Identity => {
                // H.273 MC=0 / AV1 §6.4.2 stores G in Y, B in U, R in V.
                let g = yn;
                let b = (ur - y_off) * y_scale;
                let r = (vr - y_off) * y_scale;
                [r, g, b]
            }
            YuvMatrix::YCgCo => {
                let cg = (ur - c_mid) * c_scale;
                let co = (vr - c_mid) * c_scale;
                let t = yn - cg;
                [t + co, yn + cg, t - co]
            }
            YuvMatrix::KrKb { kr, kb } => {
                let kg = 1.0 - kr - kb;
                let cb = (ur - c_mid) * c_scale;
                let cr = (vr - c_mid) * c_scale;
                let r = yn + 2.0 * (1.0 - kr) * cr;
                let b = yn + 2.0 * (1.0 - kb) * cb;
                let g = yn - (2.0 * kb * (1.0 - kb) / kg) * cb - (2.0 * kr * (1.0 - kr) / kg) * cr;
                [r, g, b]
            }
        }
    };

    if pic.bit_depth == 8 {
        let mut out = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            for x in 0..w {
                let [r, g, b] = convert_px(row, x);
                out.push((r.clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((g.clamp(0.0, 1.0) * 255.0).round() as u8);
                out.push((b.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        Ok(RasterSamples::U8(out))
    } else {
        let mut out = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            for x in 0..w {
                let [r, g, b] = convert_px(row, x);
                out.push((r.clamp(0.0, 1.0) * max_val).round() as u16);
                out.push((g.clamp(0.0, 1.0) * max_val).round() as u16);
                out.push((b.clamp(0.0, 1.0) * max_val).round() as u16);
            }
        }
        Ok(RasterSamples::U16(out))
    }
}

fn picture_to_alpha(pic: &Picture, full_range: bool) -> RasterSamples {
    let bd = u32::from(pic.bit_depth);
    let shift = bd - 8;
    let max_u16 = ((1u32 << bd) - 1) as u16;
    let max_f = f32::from(max_u16);
    let (y_off, y_scale) = if full_range {
        (0.0f32, 1.0 / max_f)
    } else {
        ((16u32 << shift) as f32, 1.0 / ((219u32 << shift) as f32))
    };
    let w = pic.width;
    let h = pic.height;
    if pic.bit_depth == 8 {
        let mut out = Vec::with_capacity(w * h);
        for row in 0..h {
            let base = row * pic.y_stride;
            for x in 0..w {
                let v = pic.y.get(base + x);
                if full_range {
                    out.push(v.min(255) as u8);
                } else {
                    let n = ((f32::from(v) - y_off) * y_scale).clamp(0.0, 1.0);
                    out.push((n * 255.0).round() as u8);
                }
            }
        }
        RasterSamples::U8(out)
    } else {
        let mut out = Vec::with_capacity(w * h);
        for row in 0..h {
            let base = row * pic.y_stride;
            for x in 0..w {
                let v = pic.y.get(base + x);
                if full_range {
                    out.push(v.min(max_u16));
                } else {
                    let n = ((f32::from(v) - y_off) * y_scale).clamp(0.0, 1.0);
                    out.push((n * max_f).round() as u16);
                }
            }
        }
        RasterSamples::U16(out)
    }
}

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as AVIF using
/// default [`AvifEncodeOptions`] (8-bit for `U8`, 10-bit for `U16`).
pub fn encode_avif(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    let mut opts = AvifEncodeOptions::default();
    if spec.format.sample_type == SampleType::U16 {
        opts.bit_depth = AvifBitDepth::Ten;
    }
    encode_avif_with_options(spec, data, opts)
}

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as AVIF with
/// explicit [`AvifEncodeOptions`].
pub fn encode_avif_with_options(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_avif_with_gain_map(spec, data, opts, None)
}

/// Encode an AVIF image while preserving an optional unmodified AV1 [`GainMap`] (`tmap` and/or
/// `urn:com:photo:aux:hdrgainmap` auxiliary item), `spec.color.icc_profile` (`colr prof`), and
/// `spec.exif` / `spec.orientation` (`Exif` item).
pub fn encode_avif_with_gain_map(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "AVIF encoder requires non-zero dimensions",
            None,
        ));
    }
    validate_avif_encode_options(opts)?;
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "AVIF encoder requires interleaved pixels",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "AVIF encoder input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    if let Some(gm) = gain_map
        && gm.image_format == GainMapImageFormat::Av1
        && let Some(ref iso) = gm.iso_21496
    {
        let _ = parse_iso_21496_1(iso)?;
    }

    let w = spec.width as usize;
    let h = spec.height as usize;
    let ravif_bd = match opts.bit_depth {
        AvifBitDepth::Eight => RavifBitDepth::Eight,
        AvifBitDepth::Ten => RavifBitDepth::Ten,
    };
    let exif = prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)?;
    let mut enc = Encoder::new()
        .with_quality(opts.quality)
        .with_alpha_quality(opts.alpha_quality)
        .with_speed(opts.speed)
        .with_bit_depth(ravif_bd)
        .with_internal_color_model(ColorModel::YCbCr)
        .with_alpha_color_mode(AlphaColorMode::UnassociatedClean)
        .with_num_threads(Some(1));
    if let Some(exif_bytes) = exif {
        enc = enc.with_exif(exif_bytes);
    }

    let map_err = |e: ravif::Error| ImgError::malformed(format!("AVIF encode failed: {e}"), None);

    let avif_file = match (spec.format.sample_type, spec.format.layout) {
        (SampleType::U8, ChannelLayout::Gray) => {
            let px: Vec<RGB8> = data.iter().map(|&g| RGB8::new(g, g, g)).collect();
            Ok(enc
                .encode_rgb(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            let px: Vec<RGB8> = data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| RGB8::new(p[0], p[1], p[2]))
                .collect();
            Ok(enc
                .encode_rgb(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            let px: Vec<RGBA8> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| RGBA8::new(p[0], p[0], p[0], p[1]))
                .collect();
            Ok(enc
                .encode_rgba(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            let px: Vec<RGBA8> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| RGBA8::new(p[0], p[1], p[2], p[3]))
                .collect();
            Ok(enc
                .encode_rgba(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U16, layout) => {
            if !matches!(
                layout,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            ) {
                return Err(ImgError::unsupported(
                    format!("AVIF encoder does not support U16 layout {layout:?}"),
                    None,
                ));
            }
            let bits = u32::from(spec.format.bit_depth.bits().clamp(1, 16));
            let src_max = (1u32 << bits) - 1;
            if opts.bit_depth == AvifBitDepth::Eight {
                let u8_data: Vec<u8> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| {
                        let v = u32::from(u16::from_ne_bytes([b[0], b[1]])).min(src_max);
                        ((v * 255 + src_max / 2) / src_max) as u8
                    })
                    .collect();
                let u8_fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false)?;
                let mut u8_spec = ImageSpec::new(spec.width, spec.height, u8_fmt)?;
                u8_spec.color = spec.color.clone();
                u8_spec.orientation = spec.orientation;
                u8_spec.exif = spec.exif.clone();
                return encode_avif_with_gain_map(&u8_spec, &u8_data, opts, gain_map);
            }
            let to10 = |b: &[u8]| -> u16 {
                let v = u32::from(u16::from_ne_bytes([b[0], b[1]])).min(src_max);
                if src_max == 1023 {
                    v as u16
                } else {
                    ((v * 1023 + src_max / 2) / src_max) as u16
                }
            };
            let px_count = w * h;
            let mut planes = Vec::with_capacity(px_count);
            // Encode 10-bit RGB directly in full-range GBR (`MatrixCoefficients::Identity`)
            // to preserve full 10-bit precision without YCbCr rounding loss.
            let alpha = match layout {
                ChannelLayout::Gray => {
                    for p in data.as_chunks::<2>().0 {
                        let g = to10(p);
                        planes.push([g, g, g]);
                    }
                    None
                }
                ChannelLayout::GrayAlpha => {
                    let mut a_vec = Vec::with_capacity(px_count);
                    for p in data.as_chunks::<4>().0 {
                        let g = to10(&p[0..2]);
                        planes.push([g, g, g]);
                        a_vec.push(to10(&p[2..4]));
                    }
                    Some(a_vec)
                }
                ChannelLayout::Rgb => {
                    for p in data.as_chunks::<6>().0 {
                        let (r, g, b) = (to10(&p[0..2]), to10(&p[2..4]), to10(&p[4..6]));
                        planes.push([g, b, r]);
                    }
                    None
                }
                ChannelLayout::Rgba => {
                    let mut a_vec = Vec::with_capacity(px_count);
                    for p in data.as_chunks::<8>().0 {
                        let (r, g, b) = (to10(&p[0..2]), to10(&p[2..4]), to10(&p[4..6]));
                        planes.push([g, b, r]);
                        a_vec.push(to10(&p[6..8]));
                    }
                    Some(a_vec)
                }
                other => {
                    return Err(ImgError::unsupported(
                        format!("AVIF encoder does not support U16 layout {other:?}"),
                        None,
                    ));
                }
            };
            let encoded = enc
                .encode_raw_planes_10_bit(
                    w,
                    h,
                    planes,
                    alpha,
                    PixelRange::Full,
                    MatrixCoefficients::Identity,
                )
                .map_err(map_err)?;
            Ok(encoded.avif_file)
        }
        (st, layout) => Err(ImgError::unsupported(
            format!("AVIF encoder does not support {st:?} {layout:?}"),
            None,
        )),
    }?;

    let icc = spec.color.icc_profile.as_deref().filter(|b| !b.is_empty());
    let av1_gm = gain_map.filter(|gm| gm.image_format == GainMapImageFormat::Av1);
    if icc.is_none() && av1_gm.is_none() {
        return Ok(avif_file);
    }
    remux_avif_extras(&avif_file, icc, av1_gm, spec.width, spec.height)
}

/// Compute the total byte length of an AVIF item's `iloc` extents without allocating.
fn avif_item_byte_len(src: &[u8], meta: &AvifMeta<'_>, item_id: u32) -> ImgResult<u64> {
    let loc = meta.locations.get(&item_id).ok_or_else(|| {
        ImgError::malformed(format!("AVIF item {item_id} missing iloc entry"), None)
    })?;
    let backing_len = match loc.construction_method {
        0 => src.len() as u64,
        1 => meta
            .idat
            .ok_or_else(|| {
                ImgError::malformed(
                    format!("AVIF item {item_id} uses idat construction without idat box"),
                    None,
                )
            })?
            .len() as u64,
        other => {
            return Err(ImgError::unsupported(
                format!("AVIF iloc construction_method {other} is unsupported"),
                None,
            ));
        }
    };
    if loc.extents.is_empty() {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} has zero iloc extents"),
            None,
        ));
    }
    let mut total = 0u64;
    for ext in &loc.extents {
        if ext.offset > backing_len {
            return Err(ImgError::malformed_bounds(
                "AVIF iloc extent offset exceeds container length",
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
        let end = ext
            .offset
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("avif_extent_end", Some(ext.offset), Some(len)))?;
        if end > backing_len {
            return Err(ImgError::malformed_bounds(
                "AVIF iloc extent extends past container length",
                Some(ext.offset),
                end,
                backing_len,
            ));
        }
        total = total
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("avif_item_len", Some(total), Some(len)))?;
    }
    Ok(total)
}

fn extract_avif_exif(
    src: &[u8],
    meta: &AvifMeta<'_>,
    primary_id: u32,
    pitm_id: u32,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<crate::exif::ParsedExif> {
    let exif_id = meta
        .cdsc
        .iter()
        .find_map(|&(from_id, to_id)| {
            ((to_id == primary_id || to_id == pitm_id)
                && meta.item_types.get(&from_id) == Some(b"Exif"))
            .then_some(from_id)
        })
        .or_else(|| {
            meta.item_types.iter().find_map(|(&id, ty)| {
                (ty == b"Exif" && !meta.cdsc.iter().any(|&(f, _)| f == id)).then_some(id)
            })
        });
    let Some(id) = exif_id else {
        return Ok((None, None));
    };
    let raw_len = avif_item_byte_len(src, meta, id)?;
    let total_meta = prior_meta_bytes
        .checked_add(raw_len)
        .ok_or_else(|| ImgError::overflow("avif_exif_meta_bytes", None, None))?;
    budget.check_metadata_bytes(total_meta)?;
    budget.check_alloc_bytes(raw_len)?;
    let raw = read_item_data(src, meta, id, budget)?;
    let tiff = unwrap_heif_exif(&raw)?;
    copy_exif_bounded(tiff, prior_meta_bytes, budget)
}

fn extract_avif_gain_map(
    src: &[u8],
    meta: &AvifMeta<'_>,
    primary_id: u32,
    explicit_tmap_id: Option<u32>,
    prior_meta_bytes: u64,
    primary_live_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Option<GainMap>> {
    // 1. Prefer an ISO 21496-1 `tmap` item referencing `(primary_id, gm_id)`.
    let tmap_pair = if let Some(tid) = explicit_tmap_id {
        let refs = meta
            .dimg
            .get(&tid)
            .ok_or_else(|| ImgError::malformed("AVIF tmap item missing dimg references", None))?;
        Some((tid, refs[1]))
    } else {
        meta.item_types.iter().find_map(|(&id, ty)| {
            if ty != b"tmap" {
                return None;
            }
            let refs = meta.dimg.get(&id)?;
            if refs.len() >= 2 && refs[0] == primary_id && refs[1] != primary_id && refs[1] != id {
                Some((id, refs[1]))
            } else {
                None
            }
        })
    };

    let (tmap_id, gm_id) = if let Some((tid, gid)) = tmap_pair {
        (Some(tid), gid)
    } else {
        // 2. Fall back to `auxl` item with `urn:com:photo:aux:hdrgainmap`.
        let mut found = None;
        for &(from_id, to_id) in &meta.auxl {
            if to_id != primary_id || from_id == primary_id {
                continue;
            }
            if item_aux_type(meta, from_id)? == Some(AVIF_GAIN_MAP_AUX_URN) {
                found = Some(from_id);
                break;
            }
        }
        let Some(gid) = found else {
            return Ok(None);
        };
        (None, gid)
    };

    if meta.item_types.get(&gm_id) != Some(b"av01") {
        return Ok(None);
    }

    // Inspect `ispe` and `av1C` without failing on unrelated unknown properties.
    let mut dims: Option<(u32, u32)> = None;
    let mut av1c_slice: Option<&[u8]> = None;
    if let Some(assocs) = meta.associations.get(&gm_id) {
        for a in assocs {
            if a.index == 0 {
                continue;
            }
            if let Some(prop) = meta.properties.get(usize::from(a.index) - 1) {
                match prop {
                    ItemProperty::Ispe { width, height } => {
                        budget.check_dimensions(*width, *height)?;
                        dims = Some((*width, *height));
                    }
                    ItemProperty::Av1C(bytes) => av1c_slice = Some(bytes),
                    _ => {}
                }
            }
        }
    }

    let mut meta_acc = prior_meta_bytes;
    if let Some(av1c) = av1c_slice {
        meta_acc = meta_acc
            .checked_add(av1c.len() as u64)
            .ok_or_else(|| ImgError::overflow("avif_gm_meta_bytes", None, None))?;
        budget.check_metadata_bytes(meta_acc)?;
    }

    let iso_21496 = if let Some(tid) = tmap_id {
        let tlen = avif_item_byte_len(src, meta, tid)?;
        meta_acc = meta_acc
            .checked_add(tlen)
            .ok_or_else(|| ImgError::overflow("avif_tmap_meta_bytes", None, None))?;
        budget.check_metadata_bytes(meta_acc)?;
        let live_with_tmap = primary_live_bytes
            .checked_add(meta_acc.saturating_sub(prior_meta_bytes))
            .ok_or_else(|| ImgError::overflow("avif_tmap_live_bytes", None, None))?;
        budget.check_alloc_bytes(live_with_tmap)?;
        let raw = read_item_data(src, meta, tid, budget)?;
        if raw.is_empty() {
            return Err(ImgError::malformed("empty AVIF tmap item payload", None));
        }
        if raw[0] != 0 {
            return Err(ImgError::unsupported(
                format!("unsupported AVIF tmap version {}", raw[0]),
                None,
            ));
        }
        let body = &raw[1..];
        let _ = parse_iso_21496_1(body)?;
        Some(Arc::<[u8]>::from(body))
    } else {
        None
    };

    // Optional XMP `mime` item attached to `gm_id` (or `tmap_id`) via `cdsc`.
    // Deduplicate `from_id` and accumulate scanned bytes across non-matching `mime` items so
    // repeated `cdsc` references cannot amplify reads/scans past `max_metadata_bytes`.
    let mut xmp: Option<Arc<[u8]>> = None;
    let mut scanned_meta = meta_acc;
    let mut seen_mime = HashSet::new();
    for &(from_id, to_id) in &meta.cdsc {
        if (to_id == gm_id || Some(to_id) == tmap_id)
            && meta.item_types.get(&from_id) == Some(b"mime")
            && seen_mime.insert(from_id)
        {
            let xlen = avif_item_byte_len(src, meta, from_id)?;
            let next_scanned = scanned_meta
                .checked_add(xlen)
                .ok_or_else(|| ImgError::overflow("avif_gm_xmp_meta_bytes", None, None))?;
            budget.check_metadata_bytes(next_scanned)?;
            scanned_meta = next_scanned;
            let next_meta = meta_acc
                .checked_add(xlen)
                .ok_or_else(|| ImgError::overflow("avif_gm_xmp_meta_bytes", None, None))?;
            let live_with_xmp = primary_live_bytes
                .checked_add(next_meta.saturating_sub(prior_meta_bytes))
                .ok_or_else(|| ImgError::overflow("avif_gm_xmp_live_bytes", None, None))?;
            budget.check_alloc_bytes(live_with_xmp)?;
            let raw = read_item_data(src, meta, from_id, budget)?;
            if xmp_indicates_gain_map(&raw) {
                meta_acc = next_meta;
                xmp = Some(Arc::from(raw.as_ref()));
                break;
            }
        }
    }

    let gm_len = avif_item_byte_len(src, meta, gm_id)?;
    budget.check_chunk_bytes(gm_len)?;
    let gm_meta_only = meta_acc.saturating_sub(prior_meta_bytes);
    let total_live = primary_live_bytes
        .checked_add(gm_len)
        .and_then(|v| v.checked_add(gm_meta_only))
        .ok_or_else(|| ImgError::overflow("avif_gm_live_bytes", None, None))?;
    budget.check_alloc_bytes(total_live)?;
    let gm_raw = read_item_data(src, meta, gm_id, budget)?;

    let kind = if iso_21496.is_some() {
        GainMapKind::Iso21496
    } else if xmp.is_some() {
        GainMapKind::UltraHdrXmp
    } else {
        GainMapKind::Auxiliary
    };
    Ok(Some(GainMap {
        kind,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(gm_raw.as_ref()),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        iso_21496,
        xmp,
        primary_xmp: None,
        av1c: av1c_slice.map(Arc::from),
    }))
}

fn push_bmff_box(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) -> ImgResult<()> {
    let size = u32::try_from(payload.len().saturating_add(8))
        .map_err(|_| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    Ok(())
}

fn build_bmff_box(fourcc: &[u8; 4], payload: &[u8]) -> ImgResult<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + payload.len());
    push_bmff_box(&mut out, fourcc, payload)?;
    Ok(out)
}

fn build_full_box(
    fourcc: &[u8; 4],
    version: u8,
    flags: [u8; 3],
    payload: &[u8],
) -> ImgResult<Vec<u8>> {
    let size = u32::try_from(payload.len().saturating_add(12))
        .map_err(|_| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.push(version);
    out.extend_from_slice(&flags);
    out.extend_from_slice(payload);
    Ok(out)
}

fn build_infe_v2(
    item_id: u16,
    flags: [u8; 3],
    item_type: &[u8; 4],
    content_type: Option<&[u8]>,
) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(16 + content_type.map_or(0, <[u8]>::len));
    body.push(2); // version 2
    body.extend_from_slice(&flags);
    body.extend_from_slice(&item_id.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes()); // protection index
    body.extend_from_slice(item_type);
    body.push(0); // empty item_name
    if let Some(ct) = content_type {
        body.extend_from_slice(ct);
        body.push(0);
    }
    build_bmff_box(b"infe", &body)
}

fn build_iref_entry_v0(typ: &[u8; 4], from_id: u16, to_ids: &[u16]) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(4 + to_ids.len() * 2);
    body.extend_from_slice(&from_id.to_be_bytes());
    body.extend_from_slice(&(to_ids.len() as u16).to_be_bytes());
    for &to in to_ids {
        body.extend_from_slice(&to.to_be_bytes());
    }
    build_bmff_box(typ, &body)
}

fn split_simple_boxes(buf: &[u8]) -> ImgResult<Vec<([u8; 4], usize, usize)>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        if buf.len() - pos < 8 {
            return Err(ImgError::malformed(
                "truncated ISOBMFF box header during AVIF remux",
                Some(pos as u64),
            ));
        }
        let size =
            u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let fourcc = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        if size < 8 || size > buf.len() - pos {
            return Err(ImgError::malformed(
                "invalid ISOBMFF box size during AVIF remux",
                Some(pos as u64),
            ));
        }
        out.push((fourcc, pos, pos + size));
        pos += size;
    }
    Ok(out)
}

/// Losslessly inject `colr prof` ICC and/or an unmodified AV1 [`GainMap`] (`auxl` + optional
/// `tmap` + optional XMP `mime`) into a freshly serialized `ravif` (`avif-serialize`) ISOBMFF
/// container, rewriting `iloc` v0 file offsets to match the new `mdat` start.
fn remux_avif_extras(
    src: &[u8],
    icc: Option<&[u8]>,
    gain_map: Option<&GainMap>,
    primary_w: u32,
    primary_h: u32,
) -> ImgResult<Vec<u8>> {
    let top = split_simple_boxes(src)?;
    let find = |list: &[([u8; 4], usize, usize)], tag: &[u8; 4]| {
        list.iter()
            .find(|(f, _, _)| f == tag)
            .map(|&(_, s, e)| (s, e))
    };
    let (ftyp_s, ftyp_e) =
        find(&top, b"ftyp").ok_or_else(|| ImgError::malformed("AVIF remux missing ftyp", None))?;
    let (meta_s, meta_e) =
        find(&top, b"meta").ok_or_else(|| ImgError::malformed("AVIF remux missing meta", None))?;
    let (mdat_s, mdat_e) =
        find(&top, b"mdat").ok_or_else(|| ImgError::malformed("AVIF remux missing mdat", None))?;
    if meta_e - meta_s < 12 {
        return Err(ImgError::malformed("AVIF remux truncated meta", None));
    }
    let meta_children_buf = &src[meta_s + 12..meta_e];
    let mboxes = split_simple_boxes(meta_children_buf)?;

    let (hdlr_s, hdlr_e) = find(&mboxes, b"hdlr")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing hdlr", None))?;
    let (iinf_s, iinf_e) = find(&mboxes, b"iinf")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing iinf", None))?;
    let (pitm_s, pitm_e) = find(&mboxes, b"pitm")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing pitm", None))?;
    let (iloc_s, iloc_e) = find(&mboxes, b"iloc")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing iloc", None))?;
    let (iprp_s, iprp_e) = find(&mboxes, b"iprp")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing iprp", None))?;
    let iref_span = find(&mboxes, b"iref");

    let pitm_box = &meta_children_buf[pitm_s..pitm_e];
    if pitm_box.len() < 14 || pitm_box[8] != 0 {
        return Err(ImgError::malformed("AVIF remux expects pitm v0", None));
    }
    let primary_id = u16::from_be_bytes([pitm_box[12], pitm_box[13]]);

    // Parse iinf v0.
    let iinf_box = &meta_children_buf[iinf_s..iinf_e];
    if iinf_box.len() < 14 || iinf_box[8] != 0 {
        return Err(ImgError::malformed("AVIF remux expects iinf v0", None));
    }
    let mut iinf_count = u16::from_be_bytes([iinf_box[12], iinf_box[13]]);
    let mut iinf_entries = iinf_box[14..].to_vec();

    // Parse iloc v0 (offset_size=4, length_size=4, base_offset_size=0).
    let iloc_box = &meta_children_buf[iloc_s..iloc_e];
    if iloc_box.len() < 16 || iloc_box[8] != 0 || iloc_box[12] != 0x44 || iloc_box[13] != 0 {
        return Err(ImgError::malformed(
            "AVIF remux expects iloc v0 (4/4/0)",
            None,
        ));
    }
    let mut ic = SafeCursor::new(&iloc_box[14..]);
    let iloc_count = ic.read_u16_be()?;
    type IlocEntry = (u16, u16, Vec<(u32, u32)>);
    let mut existing_iloc: Vec<IlocEntry> = Vec::with_capacity(iloc_count as usize);
    let mut max_item_id = primary_id;
    for _ in 0..iloc_count {
        let id = ic.read_u16_be()?;
        max_item_id = max_item_id.max(id);
        let dref = ic.read_u16_be()?;
        let ext_count = ic.read_u16_be()?;
        let mut exts = Vec::with_capacity(ext_count as usize);
        for _ in 0..ext_count {
            exts.push((ic.read_u32_be()?, ic.read_u32_be()?));
        }
        existing_iloc.push((id, dref, exts));
    }

    // Parse iprp -> ipco + ipma v0 (flags=0).
    let iprp_body = &meta_children_buf[iprp_s + 8..iprp_e];
    let pboxes = split_simple_boxes(iprp_body)?;
    let (ipco_s, ipco_e) = find(&pboxes, b"ipco")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing ipco", None))?;
    let (ipma_s, ipma_e) = find(&pboxes, b"ipma")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing ipma", None))?;
    let mut ipco_body = iprp_body[ipco_s + 8..ipco_e].to_vec();
    let mut prop_count = split_simple_boxes(&ipco_body)?.len();

    let ipma_box = &iprp_body[ipma_s..ipma_e];
    if ipma_box.len() < 16 || ipma_box[8..12] != [0, 0, 0, 0] {
        return Err(ImgError::malformed(
            "AVIF remux expects ipma v0 flags 0",
            None,
        ));
    }
    let mut pc = SafeCursor::new(&ipma_box[12..]);
    let ipma_count = pc.read_u32_be()?;
    let mut ipma_entries: Vec<(u16, Vec<u8>)> = Vec::with_capacity(ipma_count as usize + 2);
    for _ in 0..ipma_count {
        let id = pc.read_u16_be()?;
        let ac = pc.read_u8()? as usize;
        ipma_entries.push((id, pc.read_bytes(ac)?.to_vec()));
    }

    let mut iref_entries = match iref_span {
        Some((s, e)) => {
            let b = &meta_children_buf[s..e];
            if b.len() < 12 || b[8] != 0 {
                return Err(ImgError::malformed("AVIF remux expects iref v0", None));
            }
            b[12..].to_vec()
        }
        None => Vec::new(),
    };

    let push_prop = |ipco: &mut Vec<u8>,
                     count: &mut usize,
                     fourcc: &[u8; 4],
                     payload: &[u8]|
     -> ImgResult<u8> {
        push_bmff_box(ipco, fourcc, payload)?;
        *count += 1;
        if *count > 127 {
            return Err(ImgError::overflow(
                "avif_ipma_prop_index",
                Some(*count as u64),
                None,
            ));
        }
        Ok(*count as u8)
    };

    if let Some(icc_bytes) = icc {
        let mut colr = Vec::with_capacity(4 + icc_bytes.len());
        colr.extend_from_slice(b"prof");
        colr.extend_from_slice(icc_bytes);
        let idx = push_prop(&mut ipco_body, &mut prop_count, b"colr", &colr)?;
        if let Some((_, props)) = ipma_entries.iter_mut().find(|(id, _)| *id == primary_id) {
            props.push(idx);
        } else {
            ipma_entries.push((primary_id, vec![idx]));
        }
    }

    let mut extra_mdat = Vec::new();
    let mut new_iloc: Vec<(u16, u32, u32)> = Vec::new();
    let mut next_id = max_item_id;

    if let Some(gm) = gain_map {
        if gm.image_data.is_empty() {
            return Err(ImgError::malformed(
                "AVIF gain-map image_data must be non-empty",
                None,
            ));
        }
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("avif_item_id", None, None))?;
        let gm_id = next_id;
        iinf_entries.extend_from_slice(&build_infe_v2(gm_id, [0, 0, 1], b"av01", None)?);
        iinf_count = iinf_count
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("avif_iinf_count", None, None))?;

        let mut gm_props = Vec::with_capacity(3);
        if let (Some(gw), Some(gh)) = (gm.width, gm.height)
            && gw > 0
            && gh > 0
        {
            let mut ispe = Vec::with_capacity(12);
            ispe.extend_from_slice(&[0, 0, 0, 0]);
            ispe.extend_from_slice(&gw.to_be_bytes());
            ispe.extend_from_slice(&gh.to_be_bytes());
            gm_props.push(push_prop(&mut ipco_body, &mut prop_count, b"ispe", &ispe)?);
        }
        if let Some(ref av1c) = gm.av1c
            && av1c.len() >= 4
        {
            let idx = push_prop(&mut ipco_body, &mut prop_count, b"av1C", av1c)?;
            gm_props.push(idx | 0x80);
        }
        let mut auxc = Vec::with_capacity(5 + AVIF_GAIN_MAP_AUX_URN.len());
        auxc.extend_from_slice(&[0, 0, 0, 0]);
        auxc.extend_from_slice(AVIF_GAIN_MAP_AUX_URN.as_bytes());
        auxc.push(0);
        gm_props.push(push_prop(&mut ipco_body, &mut prop_count, b"auxC", &auxc)?);
        ipma_entries.push((gm_id, gm_props));
        iref_entries.extend_from_slice(&build_iref_entry_v0(b"auxl", gm_id, &[primary_id])?);

        let gm_rel = u32::try_from(extra_mdat.len())
            .map_err(|_| ImgError::overflow("avif_gm_offset", None, None))?;
        let gm_len = u32::try_from(gm.image_data.len())
            .map_err(|_| ImgError::overflow("avif_gm_len", None, None))?;
        extra_mdat.extend_from_slice(&gm.image_data);
        new_iloc.push((gm_id, gm_rel, gm_len));

        if let Some(ref iso) = gm.iso_21496 {
            next_id = next_id
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_item_id", None, None))?;
            let tmap_id = next_id;
            iinf_entries.extend_from_slice(&build_infe_v2(tmap_id, [0, 0, 0], b"tmap", None)?);
            iinf_count = iinf_count
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_iinf_count", None, None))?;
            let mut ispe = Vec::with_capacity(12);
            ispe.extend_from_slice(&[0, 0, 0, 0]);
            ispe.extend_from_slice(&primary_w.to_be_bytes());
            ispe.extend_from_slice(&primary_h.to_be_bytes());
            let ispe_idx = push_prop(&mut ipco_body, &mut prop_count, b"ispe", &ispe)?;
            ipma_entries.push((tmap_id, vec![ispe_idx]));
            iref_entries.extend_from_slice(&build_iref_entry_v0(
                b"dimg",
                tmap_id,
                &[primary_id, gm_id],
            )?);
            let t_rel = u32::try_from(extra_mdat.len())
                .map_err(|_| ImgError::overflow("avif_tmap_offset", None, None))?;
            let t_len = u32::try_from(iso.len().saturating_add(1))
                .map_err(|_| ImgError::overflow("avif_tmap_len", None, None))?;
            extra_mdat.push(0); // tmap version 0
            extra_mdat.extend_from_slice(iso);
            new_iloc.push((tmap_id, t_rel, t_len));
        }

        if let Some(ref xmp) = gm.xmp
            && !xmp.is_empty()
        {
            next_id = next_id
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_item_id", None, None))?;
            let xmp_id = next_id;
            iinf_entries.extend_from_slice(&build_infe_v2(
                xmp_id,
                [0, 0, 0],
                b"mime",
                Some(b"application/rdf+xml"),
            )?);
            iinf_count = iinf_count
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_iinf_count", None, None))?;
            iref_entries.extend_from_slice(&build_iref_entry_v0(b"cdsc", xmp_id, &[gm_id])?);
            let x_rel = u32::try_from(extra_mdat.len())
                .map_err(|_| ImgError::overflow("avif_xmp_offset", None, None))?;
            let x_len = u32::try_from(xmp.len())
                .map_err(|_| ImgError::overflow("avif_xmp_len", None, None))?;
            extra_mdat.extend_from_slice(xmp);
            new_iloc.push((xmp_id, x_rel, x_len));
        }
    }

    // Serialize updated iinf, iprp, iref.
    let mut iinf_payload = Vec::with_capacity(6 + iinf_entries.len());
    iinf_payload.extend_from_slice(&[0, 0, 0, 0]);
    iinf_payload.extend_from_slice(&iinf_count.to_be_bytes());
    iinf_payload.extend_from_slice(&iinf_entries);
    let new_iinf = build_bmff_box(b"iinf", &iinf_payload)?;

    let mut ipma_payload = Vec::with_capacity(32);
    ipma_payload.extend_from_slice(&[0, 0, 0, 0]);
    ipma_payload.extend_from_slice(&(ipma_entries.len() as u32).to_be_bytes());
    for (id, props) in &ipma_entries {
        ipma_payload.extend_from_slice(&id.to_be_bytes());
        ipma_payload.push(props.len() as u8);
        ipma_payload.extend_from_slice(props);
    }
    let mut iprp_payload = Vec::with_capacity(16 + ipco_body.len() + ipma_payload.len());
    push_bmff_box(&mut iprp_payload, b"ipco", &ipco_body)?;
    push_bmff_box(&mut iprp_payload, b"ipma", &ipma_payload)?;
    let new_iprp = build_bmff_box(b"iprp", &iprp_payload)?;

    let new_iref = if !iref_entries.is_empty() || iref_span.is_some() {
        let mut p = Vec::with_capacity(4 + iref_entries.len());
        p.extend_from_slice(&[0, 0, 0, 0]);
        p.extend_from_slice(&iref_entries);
        build_bmff_box(b"iref", &p)?
    } else {
        Vec::new()
    };

    let total_iloc_items = u16::try_from(existing_iloc.len() + new_iloc.len())
        .map_err(|_| ImgError::overflow("avif_iloc_count", None, None))?;
    let existing_iloc_bytes: usize = existing_iloc
        .iter()
        .map(|(_, _, exts)| 6 + exts.len() * 8)
        .sum();
    let new_iloc_box_len = 16 + existing_iloc_bytes + new_iloc.len() * 14;

    let ftyp_box = &src[ftyp_s..ftyp_e];
    let hdlr_box = &meta_children_buf[hdlr_s..hdlr_e];
    let new_meta_len = 12
        + hdlr_box.len()
        + new_iinf.len()
        + pitm_box.len()
        + new_iloc_box_len
        + new_iprp.len()
        + new_iref.len();

    let old_mdat_start = (mdat_s + 8) as u64;
    let old_mdat_payload = &src[mdat_s + 8..mdat_e];
    let new_mdat_start = (ftyp_box.len() as u64)
        .checked_add(new_meta_len as u64)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ImgError::overflow("avif_mdat_start", None, None))?;
    let extra_base = new_mdat_start
        .checked_add(old_mdat_payload.len() as u64)
        .ok_or_else(|| ImgError::overflow("avif_extra_mdat_base", None, None))?;
    let new_mdat_box_len = u32::try_from(
        8u64.saturating_add(old_mdat_payload.len() as u64)
            .saturating_add(extra_mdat.len() as u64),
    )
    .map_err(|_| ImgError::overflow("avif_mdat_size", None, None))?;

    let mut iloc_payload = Vec::with_capacity(new_iloc_box_len - 8);
    iloc_payload.extend_from_slice(&[0, 0, 0, 0, 0x44, 0x00]);
    iloc_payload.extend_from_slice(&total_iloc_items.to_be_bytes());
    for (id, dref, exts) in &existing_iloc {
        iloc_payload.extend_from_slice(&id.to_be_bytes());
        iloc_payload.extend_from_slice(&dref.to_be_bytes());
        iloc_payload.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        for &(off, len) in exts {
            let rel = u64::from(off).checked_sub(old_mdat_start).ok_or_else(|| {
                ImgError::malformed("AVIF remux iloc extent precedes mdat", Some(u64::from(off)))
            })?;
            let shifted = u32::try_from(new_mdat_start + rel)
                .map_err(|_| ImgError::overflow("avif_iloc_offset", None, None))?;
            iloc_payload.extend_from_slice(&shifted.to_be_bytes());
            iloc_payload.extend_from_slice(&len.to_be_bytes());
        }
    }
    for &(id, rel, len) in &new_iloc {
        iloc_payload.extend_from_slice(&id.to_be_bytes());
        iloc_payload.extend_from_slice(&0u16.to_be_bytes());
        iloc_payload.extend_from_slice(&1u16.to_be_bytes());
        let off = u32::try_from(extra_base + u64::from(rel))
            .map_err(|_| ImgError::overflow("avif_iloc_offset", None, None))?;
        iloc_payload.extend_from_slice(&off.to_be_bytes());
        iloc_payload.extend_from_slice(&len.to_be_bytes());
    }
    let new_iloc_box = build_bmff_box(b"iloc", &iloc_payload)?;

    let new_meta_size = u32::try_from(new_meta_len)
        .map_err(|_| ImgError::overflow("avif_meta_size", None, None))?;
    let total_len = ftyp_box.len() + new_meta_len + new_mdat_box_len as usize;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(ftyp_box);
    out.extend_from_slice(&new_meta_size.to_be_bytes());
    out.extend_from_slice(b"meta");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(hdlr_box);
    out.extend_from_slice(&new_iinf);
    out.extend_from_slice(pitm_box);
    out.extend_from_slice(&new_iloc_box);
    out.extend_from_slice(&new_iprp);
    out.extend_from_slice(&new_iref);
    out.extend_from_slice(&new_mdat_box_len.to_be_bytes());
    out.extend_from_slice(b"mdat");
    out.extend_from_slice(old_mdat_payload);
    out.extend_from_slice(&extra_mdat);
    Ok(out)
}

fn validate_avif_encode_options(opts: AvifEncodeOptions) -> ImgResult<()> {
    if !opts.quality.is_finite() || !(1.0..=100.0).contains(&opts.quality) {
        return Err(ImgError::malformed(
            format!(
                "AVIF quality {} must be finite in 1.0..=100.0",
                opts.quality
            ),
            None,
        ));
    }
    if !opts.alpha_quality.is_finite() || !(1.0..=100.0).contains(&opts.alpha_quality) {
        return Err(ImgError::malformed(
            format!(
                "AVIF alpha_quality {} must be finite in 1.0..=100.0",
                opts.alpha_quality
            ),
            None,
        ));
    }
    if !(1..=10).contains(&opts.speed) {
        return Err(ImgError::malformed_bounds(
            "AVIF speed must be in 1..=10",
            None,
            10,
            u64::from(opts.speed),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ISO/IEC 23001-17 uncompressed ISOBMFF (`unci` + `uncC` + `cmpd`) decoder
// ---------------------------------------------------------------------------

const UNCI_COMP_MONO: u16 = 0;
const UNCI_COMP_RED: u16 = 4;
const UNCI_COMP_GREEN: u16 = 5;
const UNCI_COMP_BLUE: u16 = 6;
const UNCI_COMP_ALPHA: u16 = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnciInterleave {
    Component,
    Pixel,
    Row,
    TileComponent,
}

#[derive(Clone, Copy)]
struct UnciConfig {
    layout: ChannelLayout,
    alpha_only: bool,
    channels: usize,
    dst_channel: [usize; 4],
    bit_depth: u8,
    little_endian: bool,
    interleave: UnciInterleave,
    pixel_size: u64,
    row_align_size: u64,
    tile_align_size: u64,
    tile_cols: u32,
    tile_rows: u32,
}

#[derive(Clone, Copy)]
struct UnciStrides {
    tile_w: usize,
    tile_h: usize,
    px_stride: usize,
    row_stride: usize,
    plane_stride: usize,
    tile_stride: usize,
    required_bytes: u64,
}

struct DecodedUnci {
    width: u32,
    height: u32,
    layout: ChannelLayout,
    bit_depth: u8,
    samples: RasterSamples,
    tile_grid: Option<(u32, u32)>,
    tile_shape: Option<(u32, u32)>,
}

fn check_table_remaining(
    count: u32,
    stride: u64,
    extra: u64,
    remaining: usize,
    label: &'static str,
    offset: Option<u64>,
) -> ImgResult<()> {
    let needed = u64::from(count)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(extra))
        .ok_or_else(|| ImgError::overflow(label, Some(u64::from(count)), Some(stride)))?;
    if needed > remaining as u64 {
        return Err(ImgError::malformed_bounds(
            label,
            offset,
            needed,
            remaining as u64,
        ));
    }
    Ok(())
}

fn align_up_u64(val: u64, align: u64, label: &'static str) -> ImgResult<u64> {
    if align <= 1 {
        return Ok(val);
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| ImgError::overflow(label, Some(val), Some(align)))
    }
}

fn parse_cmpd(raw: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u16>> {
    let mut cur = SafeCursor::new(raw);
    let count = cur.read_u32_be()?;
    budget.check_ifd_entries(count)?;
    check_table_remaining(
        count,
        2,
        0,
        cur.remaining(),
        "truncated ISOBMFF cmpd box",
        None,
    )?;
    budget.check_alloc_bytes(u64::from(count) * size_of::<u16>() as u64)?;
    let mut types = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let comp_type = cur.read_u16_be()?;
        if comp_type >= 0x8000 {
            let rest = cur.remaining_slice();
            let nul = rest.iter().position(|&b| b == 0).ok_or_else(|| {
                ImgError::malformed("unterminated component_type_uri in cmpd box", None)
            })?;
            std::str::from_utf8(&rest[..nul]).map_err(|_| {
                ImgError::malformed("invalid UTF-8 component_type_uri in cmpd box", None)
            })?;
            cur.skip(nul + 1)?;
        }
        types.push(comp_type);
    }
    Ok(types)
}

fn map_unci_components(
    comp_types: &[u16],
    allow_alpha_only: bool,
) -> ImgResult<(ChannelLayout, bool, [usize; 4])> {
    let mut mask = 0u8;
    for &ct in comp_types {
        let bit = match ct {
            UNCI_COMP_MONO => 1 << 0,
            UNCI_COMP_RED => 1 << 1,
            UNCI_COMP_GREEN => 1 << 2,
            UNCI_COMP_BLUE => 1 << 3,
            UNCI_COMP_ALPHA => 1 << 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported unci component type {other}"),
                    None,
                ));
            }
        };
        if (mask & bit) != 0 {
            return Err(ImgError::malformed(
                format!("duplicate unci component type {ct}"),
                None,
            ));
        }
        mask |= bit;
    }
    let (layout, alpha_only) = match mask {
        0b00001 => (ChannelLayout::Gray, false),
        0b10000 if allow_alpha_only => (ChannelLayout::Gray, true),
        0b10001 => (ChannelLayout::GrayAlpha, false),
        0b01110 => (ChannelLayout::Rgb, false),
        0b11110 => (ChannelLayout::Rgba, false),
        _ => {
            return Err(ImgError::unsupported(
                format!("unsupported unci component combination {comp_types:?}"),
                None,
            ));
        }
    };
    let mut dst_channel = [0usize; 4];
    for (idx, &ct) in comp_types.iter().enumerate() {
        dst_channel[idx] = match (layout, ct) {
            (ChannelLayout::Gray, UNCI_COMP_MONO | UNCI_COMP_ALPHA) => 0,
            (ChannelLayout::GrayAlpha, UNCI_COMP_MONO) => 0,
            (ChannelLayout::GrayAlpha, UNCI_COMP_ALPHA) => 1,
            (ChannelLayout::Rgb | ChannelLayout::Rgba, UNCI_COMP_RED) => 0,
            (ChannelLayout::Rgb | ChannelLayout::Rgba, UNCI_COMP_GREEN) => 1,
            (ChannelLayout::Rgb | ChannelLayout::Rgba, UNCI_COMP_BLUE) => 2,
            (ChannelLayout::Rgba, UNCI_COMP_ALPHA) => 3,
            _ => {
                return Err(ImgError::unsupported(
                    format!("unsupported unci component type {ct}"),
                    None,
                ));
            }
        };
    }
    Ok((layout, alpha_only, dst_channel))
}

fn parse_uncc(
    raw: &[u8],
    cmpd_raw: Option<&[u8]>,
    allow_alpha_only: bool,
    budget: &ResourceBudget,
) -> ImgResult<UnciConfig> {
    let mut cur = SafeCursor::new(raw);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let profile = cur.read_array::<4>()?;
    match version {
        1 => {
            let (layout, channels, dst_channel) = match &profile {
                b"rgb3" => (ChannelLayout::Rgb, 3, [0, 1, 2, 0]),
                b"rgba" => (ChannelLayout::Rgba, 4, [0, 1, 2, 3]),
                b"abgr" => (ChannelLayout::Rgba, 4, [3, 2, 1, 0]),
                _ => {
                    return Err(ImgError::unsupported(
                        format!(
                            "unsupported uncC v1 profile `{}`",
                            String::from_utf8_lossy(&profile)
                        ),
                        None,
                    ));
                }
            };
            Ok(UnciConfig {
                layout,
                alpha_only: false,
                channels,
                dst_channel,
                bit_depth: 8,
                little_endian: false,
                interleave: UnciInterleave::Pixel,
                pixel_size: 0,
                row_align_size: 0,
                tile_align_size: 0,
                tile_cols: 1,
                tile_rows: 1,
            })
        }
        0 => {
            let count = cur.read_u32_be()?;
            budget.check_ifd_entries(count)?;
            check_table_remaining(
                count,
                5,
                24,
                cur.remaining(),
                "truncated ISOBMFF uncC box",
                None,
            )?;
            if count == 0 {
                return Err(ImgError::malformed("uncC v0 box has zero components", None));
            }
            if count > 4 {
                return Err(ImgError::unsupported(
                    format!("unsupported unci component count {count} (max 4)"),
                    None,
                ));
            }
            let cmpd_bytes = cmpd_raw.ok_or_else(|| {
                ImgError::malformed("unci item with uncC v0 missing cmpd property", None)
            })?;
            let cmpd = parse_cmpd(cmpd_bytes, budget)?;
            let mut comp_types = [0u16; 4];
            let mut bit_depth: Option<u8> = None;
            let channels = count as usize;
            for slot in &mut comp_types[..channels] {
                let comp_idx = cur.read_u16_be()?;
                let bd_minus_one = cur.read_u8()?;
                let comp_format = cur.read_u8()?;
                let comp_align = cur.read_u8()?;
                let &ct = cmpd.get(usize::from(comp_idx)).ok_or_else(|| {
                    ImgError::malformed_bounds(
                        "uncC component_index out of range for cmpd",
                        None,
                        cmpd.len() as u64,
                        u64::from(comp_idx),
                    )
                })?;
                if comp_format != 0 {
                    return Err(ImgError::unsupported(
                        format!("unsupported unci component_format {comp_format}"),
                        None,
                    ));
                }
                let bd = u16::from(bd_minus_one) + 1;
                if !matches!(bd, 8 | 16) {
                    return Err(ImgError::unsupported(
                        format!("unsupported unci component bit depth {bd}"),
                        None,
                    ));
                }
                let bd_u8 = bd as u8;
                if let Some(prev) = bit_depth
                    && prev != bd_u8
                {
                    return Err(ImgError::unsupported(
                        format!("unsupported mixed unci component bit depths ({prev} and {bd_u8})"),
                        None,
                    ));
                }
                bit_depth = Some(bd_u8);
                let sample_bytes = bd_u8 / 8;
                if comp_align != 0 {
                    if comp_align < sample_bytes {
                        return Err(ImgError::malformed_bounds(
                            "uncC component_align_size smaller than component width",
                            None,
                            u64::from(sample_bytes),
                            u64::from(comp_align),
                        ));
                    }
                    if comp_align != sample_bytes {
                        return Err(ImgError::unsupported(
                            format!(
                                "unsupported unci component_align_size {comp_align} for {bd_u8}-bit sample"
                            ),
                            None,
                        ));
                    }
                }
                *slot = ct;
            }
            let sampling_type = cur.read_u8()?;
            let interleave_raw = cur.read_u8()?;
            let block_size = cur.read_u8()?;
            let bit_flags = cur.read_u8()?;
            let pixel_size = u64::from(cur.read_u32_be()?);
            let row_align_size = u64::from(cur.read_u32_be()?);
            let tile_align_size = u64::from(cur.read_u32_be()?);
            let cols_u64 = u64::from(cur.read_u32_be()?) + 1;
            let rows_u64 = u64::from(cur.read_u32_be()?) + 1;
            let tiles = cols_u64.checked_mul(rows_u64).ok_or_else(|| {
                ImgError::overflow("uncc_tile_count", Some(cols_u64), Some(rows_u64))
            })?;
            budget.check_tile_count(tiles)?;
            let tile_cols = u32::try_from(cols_u64)
                .map_err(|_| ImgError::overflow("uncc_tile_cols", Some(cols_u64), None))?;
            let tile_rows = u32::try_from(rows_u64)
                .map_err(|_| ImgError::overflow("uncc_tile_rows", Some(rows_u64), None))?;
            if sampling_type != 0 {
                return Err(ImgError::unsupported(
                    format!("unsupported unci sampling_type {sampling_type}"),
                    None,
                ));
            }
            if block_size != 0 {
                return Err(ImgError::unsupported(
                    format!("unsupported unci block_size {block_size}"),
                    None,
                ));
            }
            let interleave = match interleave_raw {
                0 => UnciInterleave::Component,
                1 => UnciInterleave::Pixel,
                3 => UnciInterleave::Row,
                4 => UnciInterleave::TileComponent,
                other => {
                    return Err(ImgError::unsupported(
                        format!("unsupported unci interleave_type {other}"),
                        None,
                    ));
                }
            };
            let (layout, alpha_only, dst_channel) =
                map_unci_components(&comp_types[..channels], allow_alpha_only)?;
            Ok(UnciConfig {
                layout,
                alpha_only,
                channels,
                dst_channel,
                bit_depth: bit_depth.unwrap_or(8),
                little_endian: (bit_flags & 0x80) != 0,
                interleave,
                pixel_size,
                row_align_size,
                tile_align_size,
                tile_cols,
                tile_rows,
            })
        }
        other => Err(ImgError::unsupported(
            format!("unsupported uncC box version {other}"),
            None,
        )),
    }
}

fn compute_unci_strides(width: u32, height: u32, cfg: &UnciConfig) -> ImgResult<UnciStrides> {
    if !width.is_multiple_of(cfg.tile_cols) || !height.is_multiple_of(cfg.tile_rows) {
        return Err(ImgError::malformed(
            format!(
                "unci dimensions {width}x{height} are not divisible by tile grid {}x{}",
                cfg.tile_cols, cfg.tile_rows
            ),
            None,
        ));
    }
    let tw = u64::from(width / cfg.tile_cols);
    let th = u64::from(height / cfg.tile_rows);
    let num_tiles = u64::from(cfg.tile_cols)
        .checked_mul(u64::from(cfg.tile_rows))
        .ok_or_else(|| ImgError::overflow("unci_num_tiles", None, None))?;
    let sb = u64::from(cfg.bit_depth / 8);
    let nc = cfg.channels as u64;
    let mul = |a: u64, b: u64, label: &'static str| {
        a.checked_mul(b)
            .ok_or_else(|| ImgError::overflow(label, Some(a), Some(b)))
    };
    let (px_stride, row_stride, plane_stride, tile_stride, required_bytes) = match cfg.interleave {
        UnciInterleave::Pixel => {
            let min_px = nc * sb;
            let px_s = if cfg.pixel_size == 0 {
                min_px
            } else if cfg.pixel_size < min_px {
                return Err(ImgError::malformed_bounds(
                    "uncC pixel_size smaller than packed pixel bytes",
                    None,
                    min_px,
                    cfg.pixel_size,
                ));
            } else {
                cfg.pixel_size
            };
            let row_s = align_up_u64(
                mul(tw, px_s, "unci_row_bytes")?,
                cfg.row_align_size,
                "unci_row_align",
            )?;
            let tile_s = align_up_u64(
                mul(th, row_s, "unci_tile_bytes")?,
                cfg.tile_align_size,
                "unci_tile_align",
            )?;
            let req = mul(num_tiles, tile_s, "unci_required_bytes")?;
            (px_s, row_s, 0, tile_s, req)
        }
        UnciInterleave::Component | UnciInterleave::TileComponent | UnciInterleave::Row => {
            if cfg.pixel_size != 0 {
                return Err(ImgError::malformed(
                    "uncC pixel_size must be 0 for non-pixel interleave modes",
                    None,
                ));
            }
            let row_s = align_up_u64(
                mul(tw, sb, "unci_row_bytes")?,
                cfg.row_align_size,
                "unci_row_align",
            )?;
            if cfg.interleave == UnciInterleave::Component {
                let tile_s = align_up_u64(
                    mul(th, row_s, "unci_tile_bytes")?,
                    cfg.tile_align_size,
                    "unci_tile_align",
                )?;
                let plane_s = mul(num_tiles, tile_s, "unci_plane_bytes")?;
                let req = mul(nc, plane_s, "unci_required_bytes")?;
                (sb, row_s, plane_s, tile_s, req)
            } else if cfg.interleave == UnciInterleave::TileComponent {
                let plane_s = mul(th, row_s, "unci_plane_bytes")?;
                let tile_s = align_up_u64(
                    mul(nc, plane_s, "unci_tile_bytes")?,
                    cfg.tile_align_size,
                    "unci_tile_align",
                )?;
                let req = mul(num_tiles, tile_s, "unci_required_bytes")?;
                (sb, row_s, plane_s, tile_s, req)
            } else {
                let row_group = mul(nc, row_s, "unci_row_group_bytes")?;
                let tile_s = align_up_u64(
                    mul(th, row_group, "unci_tile_bytes")?,
                    cfg.tile_align_size,
                    "unci_tile_align",
                )?;
                let req = mul(num_tiles, tile_s, "unci_required_bytes")?;
                (sb, row_s, row_group, tile_s, req)
            }
        }
    };
    let to_usize = |v: u64, label: &'static str| {
        usize::try_from(v).map_err(|_| ImgError::overflow(label, Some(v), None))
    };
    Ok(UnciStrides {
        tile_w: to_usize(tw, "unci_tile_w")?,
        tile_h: to_usize(th, "unci_tile_h")?,
        px_stride: to_usize(px_stride, "unci_px_stride")?,
        row_stride: to_usize(row_stride, "unci_row_stride")?,
        plane_stride: to_usize(plane_stride, "unci_plane_stride")?,
        tile_stride: to_usize(tile_stride, "unci_tile_stride")?,
        required_bytes,
    })
}

fn unpack_unci_samples<T: Copy + Default>(
    payload: &[u8],
    width: usize,
    cfg: &UnciConfig,
    st: &UnciStrides,
    out: &mut [T],
    read_sample: impl Fn(&[u8], usize) -> T,
) {
    let nc = cfg.channels;
    let sb = usize::from(cfg.bit_depth / 8);
    let cols = cfg.tile_cols as usize;
    let rows = cfg.tile_rows as usize;
    for ty in 0..rows {
        for tx in 0..cols {
            let t = ty * cols + tx;
            let base_y = ty * st.tile_h;
            let base_x = tx * st.tile_w;
            match cfg.interleave {
                UnciInterleave::Pixel => {
                    let tile_off = t * st.tile_stride;
                    for ry in 0..st.tile_h {
                        let row_off = tile_off + ry * st.row_stride;
                        let dst_row = ((base_y + ry) * width + base_x) * nc;
                        for rx in 0..st.tile_w {
                            let px_off = row_off + rx * st.px_stride;
                            let dst_px = dst_row + rx * nc;
                            for (c, &dc) in cfg.dst_channel[..nc].iter().enumerate() {
                                out[dst_px + dc] = read_sample(payload, px_off + c * sb);
                            }
                        }
                    }
                }
                UnciInterleave::Component | UnciInterleave::TileComponent => {
                    for (c, &dc) in cfg.dst_channel[..nc].iter().enumerate() {
                        let plane_off = c * st.plane_stride + t * st.tile_stride;
                        for ry in 0..st.tile_h {
                            let row_off = plane_off + ry * st.row_stride;
                            let dst_row = ((base_y + ry) * width + base_x) * nc;
                            for rx in 0..st.tile_w {
                                out[dst_row + rx * nc + dc] =
                                    read_sample(payload, row_off + rx * sb);
                            }
                        }
                    }
                }
                UnciInterleave::Row => {
                    let tile_off = t * st.tile_stride;
                    for ry in 0..st.tile_h {
                        let group_off = tile_off + ry * st.plane_stride;
                        let dst_row = ((base_y + ry) * width + base_x) * nc;
                        for (c, &dc) in cfg.dst_channel[..nc].iter().enumerate() {
                            let row_off = group_off + c * st.row_stride;
                            for rx in 0..st.tile_w {
                                out[dst_row + rx * nc + dc] =
                                    read_sample(payload, row_off + rx * sb);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn decode_unci_raw(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    allow_alpha_only: bool,
    budget: &ResourceBudget,
) -> ImgResult<DecodedUnci> {
    if props.has_cmpc {
        return Err(ImgError::unsupported(
            "compressed unci items (cmpC) are unsupported",
            None,
        ));
    }
    let (width, height) = props.ispe.ok_or_else(|| {
        ImgError::malformed(format!("unci item {item_id} missing ispe property"), None)
    })?;
    let uncc_raw = props.uncc.ok_or_else(|| {
        ImgError::malformed(format!("unci item {item_id} missing uncC property"), None)
    })?;
    let cfg = parse_uncc(uncc_raw, props.cmpd, allow_alpha_only, budget)?;
    if allow_alpha_only && cfg.channels != 1 {
        return Err(ImgError::unsupported(
            format!(
                "unci alpha item {item_id} must be single-component, got {:?}",
                cfg.layout
            ),
            None,
        ));
    }
    debug_assert!(!cfg.alpha_only || allow_alpha_only);

    let px = budget.check_dimensions(width, height)?;
    let sample_count = px.checked_mul(cfg.channels as u64).ok_or_else(|| {
        ImgError::overflow("unci_sample_count", Some(px), Some(cfg.channels as u64))
    })?;
    let sb = u64::from(cfg.bit_depth / 8);
    let out_bytes = sample_count
        .checked_mul(sb)
        .ok_or_else(|| ImgError::overflow("unci_out_bytes", Some(sample_count), Some(sb)))?;
    budget.check_alloc_bytes(out_bytes)?;
    check_ratio(budget, src.len() as u64, out_bytes)?;

    let st = compute_unci_strides(width, height, &cfg)?;
    let item_len = avif_item_byte_len(src, meta, item_id)?;
    if item_len < st.required_bytes {
        return Err(ImgError::malformed_bounds(
            "unci item payload shorter than uncC layout requires",
            None,
            st.required_bytes,
            item_len,
        ));
    }
    check_ratio(budget, src.len() as u64, st.required_bytes)?;

    let payload = read_item_data(src, meta, item_id, budget)?;
    if (payload.len() as u64) < st.required_bytes {
        return Err(ImgError::malformed_bounds(
            "unci item payload shorter than uncC layout requires",
            None,
            st.required_bytes,
            payload.len() as u64,
        ));
    }
    if matches!(payload, Cow::Owned(_)) {
        let peak = (payload.len() as u64)
            .checked_add(out_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "unci_decode_peak_bytes",
                    Some(payload.len() as u64),
                    Some(out_bytes),
                )
            })?;
        budget.check_alloc_bytes(peak)?;
    }

    let n_samples = usize::try_from(sample_count)
        .map_err(|_| ImgError::overflow("unci_samples_usize", Some(sample_count), None))?;
    let samples = if cfg.bit_depth == 8 {
        let mut out = vec![0u8; n_samples];
        unpack_unci_samples(&payload, width as usize, &cfg, &st, &mut out, |b, off| {
            b[off]
        });
        RasterSamples::U8(out)
    } else {
        let mut out = vec![0u16; n_samples];
        if cfg.little_endian {
            unpack_unci_samples(&payload, width as usize, &cfg, &st, &mut out, |b, off| {
                u16::from_le_bytes([b[off], b[off + 1]])
            });
        } else {
            unpack_unci_samples(&payload, width as usize, &cfg, &st, &mut out, |b, off| {
                u16::from_be_bytes([b[off], b[off + 1]])
            });
        }
        RasterSamples::U16(out)
    };
    let (tile_grid, tile_shape) = if cfg.tile_cols > 1 || cfg.tile_rows > 1 {
        (
            Some((cfg.tile_cols, cfg.tile_rows)),
            Some((width / cfg.tile_cols, height / cfg.tile_rows)),
        )
    } else {
        (None, None)
    };
    Ok(DecodedUnci {
        width,
        height,
        layout: cfg.layout,
        bit_depth: cfg.bit_depth,
        samples,
        tile_grid,
        tile_shape,
    })
}

fn decode_unci_rgb(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    nclx: Option<NclxColor>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedRgb> {
    let raw = decode_unci_raw(src, meta, item_id, props, false, budget)?;
    let samples = match raw.layout {
        ChannelLayout::Rgb => raw.samples,
        ChannelLayout::Gray => {
            let gray_bytes = raw.samples.byte_len();
            let rgb_bytes = gray_bytes
                .checked_mul(3)
                .ok_or_else(|| ImgError::overflow("unci_gray_to_rgb", Some(gray_bytes), Some(3)))?;
            let peak = gray_bytes.checked_add(rgb_bytes).ok_or_else(|| {
                ImgError::overflow("unci_gray_to_rgb_peak", Some(gray_bytes), Some(rgb_bytes))
            })?;
            budget.check_alloc_bytes(peak)?;
            check_ratio(budget, src.len() as u64, rgb_bytes)?;
            let rgb_usize = usize::try_from(rgb_bytes)
                .map_err(|_| ImgError::overflow("unci_gray_to_rgb_usize", Some(rgb_bytes), None))?;
            match raw.samples {
                RasterSamples::U8(v) => {
                    let mut out = Vec::with_capacity(rgb_usize);
                    for g in v {
                        out.extend_from_slice(&[g, g, g]);
                    }
                    RasterSamples::U8(out)
                }
                RasterSamples::U16(v) => {
                    let mut out = Vec::with_capacity(rgb_usize / 2);
                    for g in v {
                        out.extend_from_slice(&[g, g, g]);
                    }
                    RasterSamples::U16(out)
                }
            }
        }
        other => {
            return Err(ImgError::unsupported(
                format!(
                    "unci grid tile {item_id} with embedded alpha ({other:?}) is unsupported; use an auxl alpha item"
                ),
                None,
            ));
        }
    };
    Ok(DecodedRgb {
        width: raw.width,
        height: raw.height,
        bit_depth: raw.bit_depth,
        samples,
        tile_grid: raw.tile_grid,
        tile_shape: raw.tile_shape,
        nclx,
        icc: props.icc.map(Arc::from),
    })
}

fn decode_unci_alpha(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedAlpha> {
    let raw = decode_unci_raw(src, meta, item_id, props, true, budget)?;
    Ok(DecodedAlpha {
        width: raw.width,
        height: raw.height,
        bit_depth: raw.bit_depth,
        samples: raw.samples,
    })
}

fn compose_raster_with_alpha(
    samples: RasterSamples,
    channels: usize,
    bit_depth: u8,
    alpha: Option<DecodedAlpha>,
    out_len: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let src_bytes = samples.byte_len();
    let out_bytes = out_len as u64;
    let peak_live = match (&samples, &alpha) {
        (RasterSamples::U8(_), None) => out_bytes,
        (_, alpha_opt) => {
            let alpha_bytes = alpha_opt.as_ref().map_or(0, |a| a.samples.byte_len());
            src_bytes
                .checked_add(alpha_bytes)
                .and_then(|s| s.checked_add(out_bytes))
                .ok_or_else(|| {
                    ImgError::overflow("unci_compose_peak_bytes", Some(src_bytes), Some(out_bytes))
                })?
        }
    };
    budget.check_alloc_bytes(peak_live)?;
    match (samples, alpha) {
        (RasterSamples::U8(v), None) => Ok(v),
        (RasterSamples::U8(v), Some(a)) => {
            let px_count = v.len() / channels;
            let mut out = Vec::with_capacity(out_len);
            let amax = (1u64 << a.bit_depth) - 1;
            for i in 0..px_count {
                out.extend_from_slice(&v[i * channels..(i + 1) * channels]);
                let av = match &a.samples {
                    RasterSamples::U8(ab) => ab[i],
                    RasterSamples::U16(aw) => scale_alpha_u16(aw[i], amax, 255) as u8,
                };
                out.push(av);
            }
            Ok(out)
        }
        (RasterSamples::U16(v), None) => {
            let mut out = Vec::with_capacity(out_len);
            for s in v {
                out.extend_from_slice(&s.to_ne_bytes());
            }
            Ok(out)
        }
        (RasterSamples::U16(v), Some(a)) => {
            let px_count = v.len() / channels;
            let cmax = (1u64 << bit_depth) - 1;
            let amax = (1u64 << a.bit_depth) - 1;
            let mut out = Vec::with_capacity(out_len);
            for i in 0..px_count {
                for &s in &v[i * channels..(i + 1) * channels] {
                    out.extend_from_slice(&s.to_ne_bytes());
                }
                let av = match &a.samples {
                    RasterSamples::U8(ab) => scale_alpha_u16(u16::from(ab[i]), 255, cmax),
                    RasterSamples::U16(aw) => scale_alpha_u16(aw[i], amax, cmax),
                };
                out.extend_from_slice(&av.to_ne_bytes());
            }
            Ok(out)
        }
    }
}

fn decode_unci_primary(
    ctx: &mut DecodeCtx<'_>,
    primary_id: u32,
    pitm_id: u32,
    explicit_tmap_id: Option<u32>,
    frame_count: u32,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let src = ctx.src;
    let meta = ctx.meta;
    let props = resolve_item_props(meta, primary_id)?;
    let mut raw = decode_unci_raw(src, meta, primary_id, &props, false, budget)?;
    let base_ch = usize::from(raw.layout.channel_count());
    if !props.transforms.is_empty() {
        let (nw, nh, ns) = apply_transforms(
            raw.width,
            raw.height,
            base_ch,
            raw.samples,
            &props.transforms,
            budget,
        )?;
        raw.width = nw;
        raw.height = nh;
        raw.samples = ns;
    }

    let embedded_alpha = matches!(raw.layout, ChannelLayout::GrayAlpha | ChannelLayout::Rgba);
    let (alpha, is_premultiplied) = if embedded_alpha {
        if find_alpha_item(meta, primary_id)?.is_some() {
            return Err(ImgError::malformed(
                format!("unci item {primary_id} has both embedded alpha and an auxl alpha item"),
                None,
            ));
        }
        (None, false)
    } else {
        decode_optional_alpha_item(
            ctx,
            primary_id,
            (raw.width, raw.height),
            raw.samples.byte_len(),
            budget,
        )?
    };

    let out_layout = match (raw.layout, alpha.is_some()) {
        (ChannelLayout::Gray, true) => ChannelLayout::GrayAlpha,
        (ChannelLayout::Rgb, true) => ChannelLayout::Rgba,
        (layout, _) => layout,
    };
    let sample_type = if raw.bit_depth == 8 {
        SampleType::U8
    } else {
        SampleType::U16
    };
    let format = PixelFormat::new(
        out_layout,
        sample_type,
        BitDepth::new(raw.bit_depth)?,
        false,
    )?;
    let mut spec = ImageSpec::new(raw.width, raw.height, format)?;
    spec.frame_count = frame_count.max(1);
    let alpha_mode = if !embedded_alpha && alpha.is_none() {
        AlphaMode::Opaque
    } else if is_premultiplied {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };
    spec.color =
        build_color_info_with_range(props.nclx, props.icc.map(Arc::from), alpha_mode, true);
    let icc_bytes = spec
        .color
        .icc_profile
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let (orientation, exif) = extract_avif_exif(src, meta, primary_id, pitm_id, icc_bytes, budget)?;
    let exif_bytes = exif.as_ref().map_or(0u64, |b| b.len() as u64);
    spec.orientation = if item_has_transform(meta, primary_id) {
        Some(Orientation::Normal)
    } else {
        orientation
    };
    spec.exif = exif;
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    let out_bytes = out_len as u64;
    check_ratio(budget, src.len() as u64, out_bytes)?;
    let caps = build_avif_caps(raw.tile_grid, raw.tile_shape, raw.bit_depth, out_bytes);
    let data =
        compose_raster_with_alpha(raw.samples, base_ch, raw.bit_depth, alpha, out_len, budget)?;
    let prior_meta = icc_bytes.saturating_add(exif_bytes);
    let gain_map = extract_avif_gain_map(
        src,
        meta,
        primary_id,
        explicit_tmap_id,
        prior_meta,
        out_bytes,
        budget,
    )?;
    spec.has_gain_map = gain_map.is_some();
    let mut decoded = DecodedImage::new(spec, caps, data)?;
    decoded.gain_map = gain_map;
    Ok(decoded)
}

// ---------------------------------------------------------------------------
// Animated AVIF (`avis` / `moov` / `trak`) decoder & encoder
// ---------------------------------------------------------------------------

const AVIS_TIMESCALE_MS: u32 = 1000;
const MAX_ZERO_DURATION_ELST_LOOPS: u32 = 1024;
const ISOBMFF_IDENTITY_MATRIX: [u8; 36] = [
    0x00, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x01, 0x00, 0x00, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0x40, 0x00, 0x00, 0x00,
];

#[derive(Default)]
struct AvisMoov<'a> {
    timescale: Option<u32>,
    duration: u64,
    duration_indefinite: bool,
    has_mvex: bool,
    tracks: Vec<AvisTrack<'a>>,
}

#[derive(Clone, Copy)]
struct ElstEntry {
    segment_duration: u64,
    media_time: i64,
}

struct AvisElst {
    repeat: bool,
    entries: Vec<ElstEntry>,
}

struct Av01SampleEntry<'a> {
    width: u32,
    height: u32,
    av1c: Option<&'a [u8]>,
    high_bd: bool,
    nclx: Option<NclxColor>,
    icc: Option<&'a [u8]>,
    aux_urn: Option<&'a str>,
}

enum TrackSampleEntry<'a> {
    Av01(Av01SampleEntry<'a>),
    Other([u8; 4]),
}

struct SttsTable {
    entries: Vec<(u32, u32)>,
    total_samples: u32,
    total_duration: u64,
}

#[derive(Clone, Copy)]
struct StscEntry {
    first_chunk: u32,
    samples_per_chunk: u32,
    sample_desc_index: u32,
}

enum StszTable {
    Constant { size: u32, count: u32 },
    Variable(Vec<u32>),
}

impl StszTable {
    fn count(&self) -> u32 {
        match self {
            Self::Constant { count, .. } => *count,
            Self::Variable(v) => v.len() as u32,
        }
    }

    fn size_at(&self, idx: usize) -> u32 {
        match self {
            Self::Constant { size, .. } => *size,
            Self::Variable(v) => v[idx],
        }
    }
}

#[derive(Default)]
struct AvisTrack<'a> {
    track_id: Option<u32>,
    enabled: bool,
    tkhd_duration: u64,
    tkhd_indefinite: bool,
    handler_type: Option<[u8; 4]>,
    media_timescale: Option<u32>,
    media_duration: u64,
    tref_auxl: Vec<u32>,
    tref_prem: Vec<u32>,
    total_tref: u32,
    elst: Option<AvisElst>,
    stsd: Option<Vec<TrackSampleEntry<'a>>>,
    stts: Option<SttsTable>,
    stsc: Option<Vec<StscEntry>>,
    stsz: Option<StszTable>,
    chunk_offsets: Option<Vec<u64>>,
}

#[derive(Clone, Copy)]
struct ResolvedSample {
    offset: usize,
    len: usize,
    desc_idx: usize,
    delay_ms: u32,
}

struct MoovParseCtx<'b> {
    src_len: u64,
    budget: &'b ResourceBudget,
    metadata_bytes: u64,
    table_bytes: u64,
}

impl MoovParseCtx<'_> {
    fn charge_table(&mut self, count: u32, elem_size: usize, label: &'static str) -> ImgResult<()> {
        let bytes = u64::from(count)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| {
                ImgError::overflow(label, Some(u64::from(count)), Some(elem_size as u64))
            })?;
        let next = self
            .table_bytes
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow(label, Some(self.table_bytes), Some(bytes)))?;
        self.budget.check_alloc_bytes(next)?;
        self.table_bytes = next;
        Ok(())
    }
}

fn parse_moov_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<AvisMoov<'a>> {
    let mut guard = CycleGuard::from_budget(budget);
    let moov_start = base_offset.saturating_sub(8);
    let moov_size = (body.len() as u64)
        .checked_add(8)
        .ok_or_else(|| ImgError::overflow("avis_moov_size", Some(body.len() as u64), Some(8)))?;
    let _ = guard.enter_box(moov_start, moov_size, 8)?;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let mut moov = AvisMoov::default();
    let mut pctx = MoovParseCtx {
        src_len,
        budget,
        metadata_bytes: 0,
        table_bytes: 0,
    };
    let mut seen_ids = HashSet::new();

    let res = (|| -> ImgResult<()> {
        while !cur.is_empty() {
            let bx = next_box(&mut cur, &mut guard)?;
            let inner = match &bx.fourcc {
                b"mvhd" => {
                    let (ts, dur, indef) = parse_mvhd_or_mdhd(bx.body, bx.body_offset, "mvhd")?;
                    moov.timescale = Some(ts);
                    moov.duration = dur;
                    moov.duration_indefinite = indef;
                    Ok(())
                }
                b"mvex" => {
                    moov.has_mvex = true;
                    Ok(())
                }
                b"trak" => {
                    let mut track = AvisTrack::default();
                    parse_trak_box(bx.body, bx.body_offset, &mut pctx, &mut guard, &mut track)?;
                    let tid = track.track_id.ok_or_else(|| {
                        ImgError::malformed("AVIF trak missing tkhd box", Some(bx.offset))
                    })?;
                    if !seen_ids.insert(tid) {
                        return Err(ImgError::malformed(
                            format!("duplicate AVIF track_id {tid} in moov"),
                            Some(bx.offset),
                        ));
                    }
                    moov.tracks.push(track);
                    budget.check_ifd_entries(u32::try_from(moov.tracks.len()).unwrap_or(u32::MAX))
                }
                _ => Ok(()),
            };
            guard.leave();
            inner?;
        }
        Ok(())
    })();
    guard.leave();
    res?;
    Ok(moov)
}

// ISO/IEC 14496-12 §§8.2.2.3/8.3.2.3 use all-1s for indeterminate duration;
// some muxers also write INT64_MAX in v1 tkhd for infinite repeat.
fn is_indefinite_bmff_duration(version: u8, duration: u64) -> bool {
    match version {
        0 => duration == u64::from(u32::MAX),
        1 => duration == u64::MAX || duration == i64::MAX as u64,
        _ => false,
    }
}

fn parse_mvhd_or_mdhd(body: &[u8], base_offset: u64, label: &str) -> ImgResult<(u32, u64, bool)> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    let (timescale, duration) = match version {
        0 => {
            cur.skip(8)?;
            (cur.read_u32_be()?, u64::from(cur.read_u32_be()?))
        }
        1 => {
            cur.skip(16)?;
            (cur.read_u32_be()?, cur.read_u64_be()?)
        }
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF {label} version {other}"),
                Some(base_offset),
            ));
        }
    };
    if timescale == 0 {
        return Err(ImgError::malformed(
            format!("AVIF {label} has zero timescale"),
            Some(base_offset),
        ));
    }
    Ok((
        timescale,
        duration,
        is_indefinite_bmff_duration(version, duration),
    ))
}

fn parse_trak_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"tkhd" => parse_tkhd(bx.body, bx.body_offset, pctx.budget, track),
            b"tref" => parse_tref(bx.body, bx.body_offset, pctx, guard, track),
            b"edts" => parse_edts(bx.body, bx.body_offset, pctx, guard, track),
            b"mdia" => parse_mdia(bx.body, bx.body_offset, pctx, guard, track),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_tkhd(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    track: &mut AvisTrack<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let flags = cur.read_array::<3>()?;
    let (track_id, duration) = match version {
        0 => {
            cur.skip(8)?;
            let id = cur.read_u32_be()?;
            cur.skip(4)?;
            (id, u64::from(cur.read_u32_be()?))
        }
        1 => {
            cur.skip(16)?;
            let id = cur.read_u32_be()?;
            cur.skip(4)?;
            (id, cur.read_u64_be()?)
        }
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF tkhd version {other}"),
                Some(base_offset),
            ));
        }
    };
    if track_id == 0 {
        return Err(ImgError::malformed(
            "AVIF tkhd has zero track_id",
            Some(base_offset),
        ));
    }
    cur.skip(52)?;
    let w = cur.read_u32_be()? >> 16;
    let h = cur.read_u32_be()? >> 16;
    if w > 0 && h > 0 {
        budget.check_dimensions(w, h)?;
    }
    track.track_id = Some(track_id);
    track.enabled = (flags[2] & 0x01) != 0;
    track.tkhd_duration = duration;
    track.tkhd_indefinite = is_indefinite_bmff_duration(version, duration);
    Ok(())
}

fn parse_tref(
    body: &[u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            if matches!(&bx.fourcc, b"auxl" | b"prem") {
                if !bx.body.len().is_multiple_of(4) {
                    return Err(ImgError::malformed(
                        "AVIF tref entry length is not a multiple of 4",
                        Some(bx.offset),
                    ));
                }
                let count = u32::try_from(bx.body.len() / 4).unwrap_or(u32::MAX);
                add_ifd_entries(&mut track.total_tref, count, pctx.budget)?;
                pctx.charge_table(count, size_of::<u32>(), "avis_tref_bytes")?;
                let mut rc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                let dst = if &bx.fourcc == b"auxl" {
                    &mut track.tref_auxl
                } else {
                    &mut track.tref_prem
                };
                for _ in 0..count {
                    dst.push(rc.read_u32_be()?);
                }
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_edts(
    body: &[u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = if &bx.fourcc == b"elst" {
            parse_elst(bx.body, bx.body_offset, pctx).map(|e| track.elst = Some(e))
        } else {
            Ok(())
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_elst(body: &[u8], base_offset: u64, pctx: &mut MoovParseCtx<'_>) -> ImgResult<AvisElst> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let flags = cur.read_array::<3>()?;
    let count = cur.read_u32_be()?;
    pctx.budget.check_ifd_entries(count)?;
    let stride = match version {
        0 => 12u64,
        1 => 20u64,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF elst version {other}"),
                Some(base_offset),
            ));
        }
    };
    check_table_remaining(
        count,
        stride,
        0,
        cur.remaining(),
        "truncated AVIF elst box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<ElstEntry>(), "avis_elst_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let (segment_duration, media_time) = if version == 1 {
            (cur.read_u64_be()?, cur.read_u64_be()? as i64)
        } else {
            (
                u64::from(cur.read_u32_be()?),
                i64::from(cur.read_u32_be()? as i32),
            )
        };
        cur.skip(4)?; // media_rate_integer + media_rate_fraction
        entries.push(ElstEntry {
            segment_duration,
            media_time,
        });
    }
    Ok(AvisElst {
        repeat: (flags[2] & 0x01) != 0,
        entries,
    })
}

fn parse_mdia<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"mdhd" => parse_mvhd_or_mdhd(bx.body, bx.body_offset, "mdhd").map(|(ts, dur, _)| {
                track.media_timescale = Some(ts);
                track.media_duration = dur;
            }),
            b"hdlr" => {
                let mut hc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                hc.skip(8)
                    .and_then(|()| hc.read_array::<4>())
                    .map(|ht| track.handler_type = Some(ht))
            }
            b"minf" => parse_minf(bx.body, bx.body_offset, pctx, guard, track),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_minf<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = if &bx.fourcc == b"stbl" {
            parse_stbl(bx.body, bx.body_offset, pctx, guard, track)
        } else {
            Ok(())
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_stbl<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
    track: &mut AvisTrack<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            match &bx.fourcc {
                b"stsd" => {
                    if track.stsd.is_some() {
                        return Err(ImgError::malformed("duplicate stsd box", Some(bx.offset)));
                    }
                    track.stsd = Some(parse_stsd(bx.body, bx.body_offset, pctx, guard)?);
                }
                b"stts" => {
                    if track.stts.is_some() {
                        return Err(ImgError::malformed("duplicate stts box", Some(bx.offset)));
                    }
                    track.stts = Some(parse_stts(bx.body, bx.body_offset, pctx)?);
                }
                b"stsc" => {
                    if track.stsc.is_some() {
                        return Err(ImgError::malformed("duplicate stsc box", Some(bx.offset)));
                    }
                    track.stsc = Some(parse_stsc(bx.body, bx.body_offset, pctx)?);
                }
                b"stsz" => {
                    if track.stsz.is_some() {
                        return Err(ImgError::malformed("duplicate stsz box", Some(bx.offset)));
                    }
                    track.stsz = Some(parse_stsz(bx.body, bx.body_offset, pctx)?);
                }
                b"stco" | b"co64" => {
                    if track.chunk_offsets.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate stco/co64 box",
                            Some(bx.offset),
                        ));
                    }
                    track.chunk_offsets = Some(parse_chunk_offsets(
                        bx.body,
                        bx.body_offset,
                        &bx.fourcc == b"co64",
                        pctx,
                    )?);
                }
                _ => {}
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_stsd<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
) -> ImgResult<Vec<TrackSampleEntry<'a>>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    cur.skip(4)?;
    let count = cur.read_u32_be()?;
    pctx.budget.check_ifd_entries(count)?;
    check_table_remaining(
        count,
        8,
        0,
        cur.remaining(),
        "truncated AVIF stsd box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<TrackSampleEntry<'_>>(), "avis_stsd_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let bx = next_box(&mut cur, guard)?;
        let res = if &bx.fourcc == b"av01" {
            parse_av01_sample_entry(bx.body, bx.body_offset, pctx, guard)
                .map(TrackSampleEntry::Av01)
        } else {
            Ok(TrackSampleEntry::Other(bx.fourcc))
        };
        guard.leave();
        entries.push(res?);
    }
    Ok(entries)
}

fn parse_av01_sample_entry<'a>(
    body: &'a [u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
    guard: &mut CycleGuard,
) -> ImgResult<Av01SampleEntry<'a>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    cur.skip(24)?;
    let width = u32::from(cur.read_u16_be()?);
    let height = u32::from(cur.read_u16_be()?);
    cur.skip(50)?;
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "AVIF av01 sample entry has zero dimension",
            Some(base_offset),
        ));
    }
    pctx.budget.check_dimensions(width, height)?;
    let mut entry = Av01SampleEntry {
        width,
        height,
        av1c: None,
        high_bd: false,
        nclx: None,
        icc: None,
        aux_urn: None,
    };
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            match &bx.fourcc {
                b"av1C" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF av1C box in stsd",
                            Some(bx.offset),
                        ));
                    }
                    if entry.av1c.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate AVIF av1C box in stsd",
                            Some(bx.offset),
                        ));
                    }
                    let cfg = read_av1c(bx.body).map_err(map_av1_error)?;
                    entry.high_bd = cfg.bit_depth > 8;
                    entry.av1c = Some(bx.body);
                }
                b"colr" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    match &pc.read_array::<4>()? {
                        b"nclx" => {
                            let primaries = pc.read_u16_be()?;
                            let transfer = pc.read_u16_be()?;
                            let matrix = pc.read_u16_be()?;
                            let flags = pc.read_u8()?;
                            entry.nclx = Some(NclxColor {
                                primaries,
                                transfer,
                                matrix,
                                full_range: (flags & 0x80) != 0,
                            });
                        }
                        b"prof" | b"rICC" => {
                            let icc = &bx.body[4..];
                            pctx.metadata_bytes =
                                pctx.metadata_bytes.saturating_add(icc.len() as u64);
                            pctx.budget.check_metadata_bytes(pctx.metadata_bytes)?;
                            entry.icc = Some(icc);
                        }
                        _ => {}
                    }
                }
                b"auxi" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF auxi box",
                            Some(bx.offset),
                        ));
                    }
                    let rest = &bx.body[4..];
                    pctx.metadata_bytes = pctx.metadata_bytes.saturating_add(rest.len() as u64);
                    pctx.budget.check_metadata_bytes(pctx.metadata_bytes)?;
                    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                    let urn = std::str::from_utf8(&rest[..nul]).map_err(|_| {
                        ImgError::malformed("invalid UTF-8 in AVIF auxi URN", Some(bx.offset))
                    })?;
                    entry.aux_urn = Some(urn);
                }
                _ => {}
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(entry)
}

fn parse_stts(body: &[u8], base_offset: u64, pctx: &mut MoovParseCtx<'_>) -> ImgResult<SttsTable> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stts version {version}"),
            Some(base_offset),
        ));
    }
    let count = cur.read_u32_be()?;
    if count > 0 {
        pctx.budget.check_frames(count)?;
    }
    check_table_remaining(
        count,
        8,
        0,
        cur.remaining(),
        "truncated AVIF stts box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<(u32, u32)>(), "avis_stts_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut total_samples = 0u32;
    let mut total_duration = 0u64;
    for _ in 0..count {
        let sc = cur.read_u32_be()?;
        let delta = cur.read_u32_be()?;
        total_samples = total_samples.checked_add(sc).ok_or_else(|| {
            ImgError::overflow(
                "avis_stts_sample_count",
                Some(u64::from(total_samples)),
                Some(u64::from(sc)),
            )
        })?;
        if total_samples > 0 {
            pctx.budget.check_frames(total_samples)?;
        }
        let run_dur = u64::from(sc) * u64::from(delta);
        total_duration = total_duration.checked_add(run_dur).ok_or_else(|| {
            ImgError::overflow("avis_stts_duration", Some(total_duration), Some(run_dur))
        })?;
        if sc > 0 {
            entries.push((sc, delta));
        }
    }
    Ok(SttsTable {
        entries,
        total_samples,
        total_duration,
    })
}

fn parse_stsc(
    body: &[u8],
    base_offset: u64,
    pctx: &mut MoovParseCtx<'_>,
) -> ImgResult<Vec<StscEntry>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stsc version {version}"),
            Some(base_offset),
        ));
    }
    let count = cur.read_u32_be()?;
    if count > 0 {
        pctx.budget.check_frames(count)?;
    }
    check_table_remaining(
        count,
        12,
        0,
        cur.remaining(),
        "truncated AVIF stsc box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<StscEntry>(), "avis_stsc_bytes")?;
    let mut entries = Vec::with_capacity(count as usize);
    let mut prev_first = 0u32;
    for i in 0..count {
        let first_chunk = cur.read_u32_be()?;
        let samples_per_chunk = cur.read_u32_be()?;
        let sample_desc_index = cur.read_u32_be()?;
        if (i == 0 && first_chunk != 1)
            || first_chunk <= prev_first
            || samples_per_chunk == 0
            || sample_desc_index == 0
        {
            return Err(ImgError::malformed(
                "invalid AVIF stsc entry (non-monotonic first_chunk or zero count/index)",
                Some(base_offset),
            ));
        }
        prev_first = first_chunk;
        entries.push(StscEntry {
            first_chunk,
            samples_per_chunk,
            sample_desc_index,
        });
    }
    Ok(entries)
}

fn parse_stsz(body: &[u8], base_offset: u64, pctx: &mut MoovParseCtx<'_>) -> ImgResult<StszTable> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stsz version {version}"),
            Some(base_offset),
        ));
    }
    let sample_size = cur.read_u32_be()?;
    let sample_count = cur.read_u32_be()?;
    if sample_count > 0 {
        pctx.budget.check_frames(sample_count)?;
    }
    if sample_size != 0 {
        if sample_count > 0 && u64::from(sample_size) > pctx.src_len {
            return Err(ImgError::malformed_bounds(
                "AVIF stsz sample_size exceeds container length",
                Some(base_offset),
                pctx.src_len,
                u64::from(sample_size),
            ));
        }
        return Ok(StszTable::Constant {
            size: sample_size,
            count: sample_count,
        });
    }
    check_table_remaining(
        sample_count,
        4,
        0,
        cur.remaining(),
        "truncated AVIF stsz box",
        Some(base_offset),
    )?;
    pctx.charge_table(sample_count, size_of::<u32>(), "avis_stsz_bytes")?;
    let mut sizes = Vec::with_capacity(sample_count as usize);
    for _ in 0..sample_count {
        let sz = cur.read_u32_be()?;
        if sz == 0 {
            return Err(ImgError::malformed(
                "AVIF stsz contains zero-byte sample",
                Some(base_offset),
            ));
        }
        if u64::from(sz) > pctx.src_len {
            return Err(ImgError::malformed_bounds(
                "AVIF stsz entry_size exceeds container length",
                Some(base_offset),
                pctx.src_len,
                u64::from(sz),
            ));
        }
        sizes.push(sz);
    }
    Ok(StszTable::Variable(sizes))
}

fn parse_chunk_offsets(
    body: &[u8],
    base_offset: u64,
    is_64: bool,
    pctx: &mut MoovParseCtx<'_>,
) -> ImgResult<Vec<u64>> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    cur.skip(3)?;
    if version != 0 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF stco/co64 version {version}"),
            Some(base_offset),
        ));
    }
    let count = cur.read_u32_be()?;
    if count > 0 {
        pctx.budget.check_frames(count)?;
    }
    let stride = if is_64 { 8u64 } else { 4u64 };
    check_table_remaining(
        count,
        stride,
        0,
        cur.remaining(),
        "truncated AVIF stco/co64 box",
        Some(base_offset),
    )?;
    pctx.charge_table(count, size_of::<u64>(), "avis_chunk_offsets_bytes")?;
    let mut offsets = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let off = if is_64 {
            cur.read_u64_be()?
        } else {
            u64::from(cur.read_u32_be()?)
        };
        if off > pctx.src_len {
            return Err(ImgError::malformed_bounds(
                "AVIF chunk offset exceeds container length",
                Some(base_offset),
                pctx.src_len,
                off,
            ));
        }
        offsets.push(off);
    }
    Ok(offsets)
}

fn resolve_track_samples<'a>(
    track: &'a AvisTrack<'a>,
    has_mvex: bool,
    src_len: u64,
    budget: &ResourceBudget,
) -> ImgResult<(&'a [TrackSampleEntry<'a>], Vec<ResolvedSample>, u64)> {
    let timescale = track
        .media_timescale
        .ok_or_else(|| ImgError::malformed("AVIF track missing mdhd box", None))?;
    let stsd = track
        .stsd
        .as_deref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stsd box", None))?;
    let SttsTable {
        entries: stts,
        total_samples: stts_total,
        total_duration: stts_duration,
    } = track
        .stts
        .as_ref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stts box", None))?;
    let stsc = track
        .stsc
        .as_deref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stsc box", None))?;
    let stsz = track
        .stsz
        .as_ref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stsz box", None))?;
    let chunks = track
        .chunk_offsets
        .as_deref()
        .ok_or_else(|| ImgError::malformed("AVIF track missing stco/co64 box", None))?;

    let sample_count = stsz.count();
    if sample_count == 0 {
        return if has_mvex {
            Err(ImgError::unsupported(
                "fragmented ISOBMFF/AVIF sequences (mvex/moof) are unsupported",
                None,
            ))
        } else {
            Err(ImgError::malformed(
                "AVIF track contains zero samples",
                None,
            ))
        };
    }
    budget.check_frames(sample_count)?;
    if *stts_total != sample_count {
        return Err(ImgError::malformed_bounds(
            "AVIF stts sample count does not match stsz",
            None,
            u64::from(sample_count),
            u64::from(*stts_total),
        ));
    }
    if stsc.is_empty() || chunks.is_empty() {
        return Err(ImgError::malformed(
            "AVIF track has empty stsc or stco/co64 table",
            None,
        ));
    }
    let num_chunks = chunks.len() as u64;
    let mut mapped_samples = 0u64;
    for (idx, run) in stsc.iter().enumerate() {
        if u64::from(run.first_chunk) > num_chunks {
            return Err(ImgError::malformed_bounds(
                "AVIF stsc first_chunk exceeds chunk table length",
                None,
                num_chunks,
                u64::from(run.first_chunk),
            ));
        }
        let desc_idx = (run.sample_desc_index - 1) as usize;
        match stsd.get(desc_idx) {
            Some(TrackSampleEntry::Av01(_)) => {}
            Some(TrackSampleEntry::Other(fourcc)) => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported AVIF track sample entry `{}`",
                        String::from_utf8_lossy(fourcc)
                    ),
                    None,
                ));
            }
            None => {
                return Err(ImgError::malformed_bounds(
                    "AVIF stsc sample_description_index out of range",
                    None,
                    stsd.len() as u64,
                    u64::from(run.sample_desc_index),
                ));
            }
        }
        let end_chunk = stsc
            .get(idx + 1)
            .map_or(num_chunks + 1, |next| u64::from(next.first_chunk));
        let span = end_chunk - u64::from(run.first_chunk);
        let run_samples = span
            .checked_mul(u64::from(run.samples_per_chunk))
            .ok_or_else(|| {
                ImgError::overflow(
                    "avis_stsc_run_samples",
                    Some(span),
                    Some(u64::from(run.samples_per_chunk)),
                )
            })?;
        mapped_samples = mapped_samples.checked_add(run_samples).ok_or_else(|| {
            ImgError::overflow(
                "avis_stsc_total_samples",
                Some(mapped_samples),
                Some(run_samples),
            )
        })?;
    }
    if mapped_samples != u64::from(sample_count) {
        return Err(ImgError::malformed_bounds(
            "AVIF stsc/stco sample count does not match stsz",
            None,
            u64::from(sample_count),
            mapped_samples,
        ));
    }

    let table_bytes = u64::from(sample_count)
        .checked_mul(std::mem::size_of::<ResolvedSample>() as u64)
        .ok_or_else(|| ImgError::overflow("avis_sample_table_bytes", None, None))?;
    budget.check_alloc_bytes(table_bytes)?;
    let mut samples = Vec::with_capacity(sample_count as usize);
    let mut stsc_idx = 0usize;
    let mut stts_idx = 0usize;
    let mut stts_rem = stts[0].0;
    let ts_u128 = u128::from(timescale);

    for (c_idx, &chunk_off) in chunks.iter().enumerate() {
        let chunk_num = (c_idx + 1) as u32;
        if stsc_idx + 1 < stsc.len() && stsc[stsc_idx + 1].first_chunk == chunk_num {
            stsc_idx += 1;
        }
        let run = stsc[stsc_idx];
        let desc_idx = (run.sample_desc_index - 1) as usize;
        let mut cursor = chunk_off;
        for _ in 0..run.samples_per_chunk {
            let s_idx = samples.len();
            let sz = u64::from(stsz.size_at(s_idx));
            let end = cursor
                .checked_add(sz)
                .ok_or_else(|| ImgError::overflow("avis_sample_end", Some(cursor), Some(sz)))?;
            if end > src_len {
                return Err(ImgError::malformed_bounds(
                    "AVIF sample extends past end of container",
                    Some(cursor),
                    src_len,
                    end,
                ));
            }
            budget.check_chunk_bytes(sz)?;
            while stts_rem == 0 {
                stts_idx += 1;
                stts_rem = stts[stts_idx].0;
            }
            let delta = stts[stts_idx].1;
            stts_rem -= 1;
            let ms_u128 = (u128::from(delta) * 1000 + ts_u128 / 2) / ts_u128;
            let delay_ms = u32::try_from(ms_u128).map_err(|_| {
                ImgError::overflow(
                    "avis_sample_delay_ms",
                    Some(u64::from(delta)),
                    Some(u64::from(timescale)),
                )
            })?;
            samples.push(ResolvedSample {
                offset: usize::try_from(cursor)
                    .map_err(|_| ImgError::overflow("avis_sample_offset", Some(cursor), None))?,
                len: usize::try_from(sz)
                    .map_err(|_| ImgError::overflow("avis_sample_len", Some(sz), None))?,
                desc_idx,
                delay_ms,
            });
            cursor = end;
        }
    }
    Ok((stsd, samples, *stts_duration))
}

fn av01_entry<'a>(
    stsd: &'a [TrackSampleEntry<'a>],
    desc_idx: usize,
) -> ImgResult<&'a Av01SampleEntry<'a>> {
    match stsd.get(desc_idx) {
        Some(TrackSampleEntry::Av01(e)) => Ok(e),
        _ => Err(ImgError::malformed(
            "AVIF sample description is not av01",
            None,
        )),
    }
}

fn track_has_av01(track: &AvisTrack<'_>) -> bool {
    track
        .stsd
        .as_ref()
        .is_some_and(|v| v.iter().any(|e| matches!(e, TrackSampleEntry::Av01(_))))
}

fn select_color_track<'a>(moov: &'a AvisMoov<'a>) -> ImgResult<&'a AvisTrack<'a>> {
    let rank = |t: &AvisTrack<'_>| -> Option<u8> {
        let is_pict = match t.handler_type.as_ref() {
            Some(b"pict") => true,
            Some(b"vide") => false,
            _ => return None,
        };
        let av01 = track_has_av01(t);
        Some(
            (if av01 { 0 } else { 4 })
                + (if is_pict { 0 } else { 2 })
                + (if t.enabled { 0 } else { 1 }),
        )
    };
    let best = moov
        .tracks
        .iter()
        .filter_map(|t| rank(t).map(|r| (r, t)))
        .min_by_key(|&(r, _)| r)
        .map(|(_, t)| t)
        .ok_or_else(|| {
            ImgError::malformed("animated AVIF moov contains no pict/vide track", None)
        })?;
    if !track_has_av01(best)
        && let Some(stsd) = &best.stsd
        && let Some(TrackSampleEntry::Other(fourcc)) = stsd.first()
    {
        return Err(ImgError::unsupported(
            format!(
                "unsupported AVIF track sample entry `{}`",
                String::from_utf8_lossy(fourcc)
            ),
            None,
        ));
    }
    Ok(best)
}

fn find_alpha_track<'a>(moov: &'a AvisMoov<'a>, color_track_id: u32) -> Option<&'a AvisTrack<'a>> {
    moov.tracks.iter().find(|t| {
        t.handler_type.as_ref() == Some(b"auxv")
            && t.tref_auxl.contains(&color_track_id)
            && t.stsd.as_ref().is_some_and(|entries| {
                entries.iter().any(|e| {
                    matches!(
                        e,
                        TrackSampleEntry::Av01(a)
                            if matches!(a.aux_urn, Some(ALPHA_URN_CICP | ALPHA_URN_HEVC))
                    )
                })
            })
    })
}

fn derive_avis_loop_count(
    moov: &AvisMoov<'_>,
    track: &AvisTrack<'_>,
    stts_duration: u64,
) -> LoopCount {
    let Some(ref elst) = track.elst else {
        return LoopCount::Infinite;
    };
    if elst.entries.is_empty() {
        return LoopCount::Infinite;
    }
    let active = elst.entries.iter().filter(|e| e.media_time >= 0).count() as u128;
    if !elst.repeat {
        if active == 0 {
            return LoopCount::ONCE;
        }
        return LoopCount::Finite(u32::try_from(active).unwrap_or(u32::MAX));
    }
    let seg_sum: u128 = elst.entries.iter().fold(0u128, |acc, e| {
        acc.saturating_add(u128::from(e.segment_duration))
    });
    if seg_sum == 0 {
        return LoopCount::Infinite;
    }
    // Prefer the track's own tkhd duration (ISO/IEC 14496-12 §8.3.2.2) over
    // mvhd, since some muxers keep mvhd at a single-pass duration.
    let (track_dur, indefinite) = if track.tkhd_duration > 0 {
        (track.tkhd_duration, track.tkhd_indefinite)
    } else {
        (moov.duration, moov.duration_indefinite)
    };
    if track_dur == 0 || indefinite {
        return LoopCount::Infinite;
    }
    let movie_dur = u128::from(track_dur);
    let plays = if movie_dur > seg_sum {
        let reps = (movie_dur.saturating_add(seg_sum / 2)) / seg_sum;
        reps.saturating_mul(active.max(1))
    } else if elst.entries.len() == 1
        && let (Some(mvhd_ts), Some(mdhd_ts)) = (moov.timescale, track.media_timescale)
    {
        let media_dur = if stts_duration > 0 {
            stts_duration
        } else {
            track.media_duration
        };
        let denom = u128::from(media_dur) * u128::from(mvhd_ts);
        let numer = seg_sum * u128::from(mdhd_ts);
        if denom > 0 && numer > denom {
            (numer.saturating_add(denom / 2)) / denom
        } else {
            1
        }
    } else {
        active.max(1)
    };
    LoopCount::Finite(u32::try_from(plays.max(1)).unwrap_or(u32::MAX))
}

#[derive(Default)]
struct TrackAv1Decoder {
    desc_idx: Option<usize>,
    cfg_seq_max_px: Option<u64>,
    seq_max_px: Option<u64>,
    saw_high_bd: bool,
    decoder: Option<Decoder>,
}

impl TrackAv1Decoder {
    fn decode_sample(
        &mut self,
        payload: &[u8],
        desc_idx: usize,
        entry: &Av01SampleEntry<'_>,
        channels: u64,
        src_len: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Picture> {
        let same_desc = self.desc_idx == Some(desc_idx);
        let high_bd = entry.high_bd || (same_desc && self.saw_high_bd);
        let bpp = channels * if high_bd { 2 } else { 1 };
        let px = budget.check_dimensions(entry.width, entry.height)?;
        let est = px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("avis_frame_est_bytes", Some(px), Some(bpp)))?;
        budget.check_alloc_bytes(est)?;
        check_ratio(budget, src_len, est)?;

        if !same_desc {
            self.decoder = None;
            self.desc_idx = None;
            self.saw_high_bd = entry.high_bd;
            let mut cfg_seq_max_px = None;
            let dec = match entry.av1c {
                Some(av1c) => {
                    let cfg = read_av1c(av1c).map_err(map_av1_error)?;
                    if !cfg.config_obus.is_empty() {
                        cfg_seq_max_px = precheck_av1_obus(cfg.config_obus, bpp, src_len, budget)?;
                    }
                    Decoder::from_av1c(av1c).map_err(map_av1_error)?
                }
                None => Decoder::new(),
            };
            self.desc_idx = Some(desc_idx);
            self.cfg_seq_max_px = cfg_seq_max_px;
            self.seq_max_px = cfg_seq_max_px;
            self.decoder = Some(dec);
        }

        let payload_seq_px = precheck_av1_obus(payload, bpp, src_len, budget)?;
        let has_seq = payload_seq_px.is_some();
        self.seq_max_px = self.seq_max_px.max(payload_seq_px);
        let Some(seq_px) = self.seq_max_px else {
            return Err(ImgError::malformed(
                "AVIF track sample contains no AV1 sequence header OBU",
                None,
            ));
        };
        let seq_est = seq_px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("av1_seq_live_bytes", Some(seq_px), Some(bpp)))?;
        budget.check_alloc_bytes(seq_est)?;
        check_ratio(budget, src_len, seq_est)?;

        let dec = self
            .decoder
            .as_mut()
            .ok_or_else(|| ImgError::malformed("AV1 track decoder not initialized", None))?;
        let mut pics = match dec.decode(payload) {
            Ok(p) => p,
            Err(err) if has_seq => {
                self.decoder = None;
                let mut fresh = match entry.av1c {
                    Some(av1c) => Decoder::from_av1c(av1c).map_err(map_av1_error)?,
                    None => Decoder::new(),
                };
                let retried = fresh.decode(payload).map_err(|_| map_av1_error(err))?;
                self.seq_max_px = self.cfg_seq_max_px.max(payload_seq_px);
                self.decoder = Some(fresh);
                retried
            }
            Err(err) => return Err(map_av1_error(err)),
        };
        if pics.is_empty() {
            return Err(ImgError::malformed(
                "AVIF track sample decoded zero AV1 frames",
                None,
            ));
        }
        let pic = pics.swap_remove(0);
        if !matches!(pic.bit_depth, 8 | 10) {
            return Err(ImgError::unsupported(
                format!("unsupported AV1 bit depth {}", pic.bit_depth),
                None,
            ));
        }
        let pw = u32::try_from(pic.width)
            .map_err(|_| ImgError::overflow("avis_pic_width", Some(pic.width as u64), None))?;
        let ph = u32::try_from(pic.height)
            .map_err(|_| ImgError::overflow("avis_pic_height", Some(pic.height as u64), None))?;
        if pw != entry.width || ph != entry.height {
            return Err(ImgError::malformed(
                format!(
                    "AVIF track sample entry {}x{} mismatches decoded AV1 frame {pw}x{ph}",
                    entry.width, entry.height
                ),
                None,
            ));
        }
        if pic.bit_depth > 8 {
            self.saw_high_bd = true;
        }
        let actual_bpp = channels * if pic.bit_depth > 8 { 2 } else { 1 };
        let actual_est = px
            .checked_mul(actual_bpp)
            .ok_or_else(|| ImgError::overflow("avis_pic_bytes", Some(px), Some(actual_bpp)))?;
        budget.check_alloc_bytes(actual_est)?;
        check_ratio(budget, src_len, actual_est)?;
        Ok(pic)
    }
}

fn decode_avis_tracks(
    src: &[u8],
    moov: &AvisMoov<'_>,
    budget: &ResourceBudget,
    sample_limit: Option<usize>,
) -> ImgResult<ImageSequence> {
    let src_len = src.len() as u64;
    let color_track = select_color_track(moov)?;
    let color_id = color_track
        .track_id
        .ok_or_else(|| ImgError::malformed("AVIF color track missing track_id", None))?;
    let (color_stsd, color_samples, stts_duration) =
        resolve_track_samples(color_track, moov.has_mvex, src_len, budget)?;

    let alpha_info = if let Some(alpha_track) = find_alpha_track(moov, color_id) {
        let alpha_id = alpha_track
            .track_id
            .ok_or_else(|| ImgError::malformed("AVIF alpha track missing track_id", None))?;
        if alpha_id == color_id {
            return Err(ImgError::CycleDetected {
                offset: 0,
                step: 1,
                depth: 1,
                limit: Some(u64::from(budget.max_recursion_depth)),
            });
        }
        let (alpha_stsd, alpha_samples, _) =
            resolve_track_samples(alpha_track, moov.has_mvex, src_len, budget)?;
        if alpha_samples.len() != color_samples.len() {
            return Err(ImgError::malformed_bounds(
                "AVIF alpha track sample count does not match color track",
                None,
                color_samples.len() as u64,
                alpha_samples.len() as u64,
            ));
        }
        let prem = color_track.tref_prem.contains(&alpha_id);
        Some((alpha_stsd, alpha_samples, prem))
    } else {
        None
    };

    let total_frames = color_samples.len() as u32;
    let decode_count = sample_limit.map_or(color_samples.len(), |l| l.min(color_samples.len()));
    let has_alpha = alpha_info.is_some();
    let out_ch = if has_alpha { 4u64 } else { 3u64 };

    // Pre-check cumulative sample payload bytes (guarding against aliased stco/co64
    // offsets and repeated av1C config OBUs), output bytes, and decompression ratio
    // BEFORE scanning or decoding any frame.
    let mut est_sample_bytes = 0u64;
    let mut prev_color_desc = None;
    let mut prev_alpha_desc = None;
    let mut est_total = 0u64;
    let charge_sample = |acc: &mut u64, len: u64| -> ImgResult<()> {
        let next = acc
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("avis_total_sample_bytes", Some(*acc), Some(len)))?;
        budget.check_bytes_read(next)?;
        check_ratio(budget, src_len, next)?;
        *acc = next;
        Ok(())
    };
    for (i, cs) in color_samples[..decode_count].iter().enumerate() {
        let ce = av01_entry(color_stsd, cs.desc_idx)?;
        if prev_color_desc != Some(cs.desc_idx) {
            if let Some(av1c) = ce.av1c {
                budget.check_chunk_bytes(av1c.len() as u64)?;
                charge_sample(&mut est_sample_bytes, av1c.len() as u64)?;
            }
            prev_color_desc = Some(cs.desc_idx);
        }
        charge_sample(&mut est_sample_bytes, cs.len as u64)?;
        if let Some((alpha_stsd, ref alpha_samples, _)) = alpha_info {
            let asamp = alpha_samples[i];
            let ae = av01_entry(alpha_stsd, asamp.desc_idx)?;
            if !matches!(ae.aux_urn, Some(ALPHA_URN_CICP | ALPHA_URN_HEVC)) {
                return Err(ImgError::malformed(
                    "AVIF alpha track sample references non-alpha sample entry",
                    None,
                ));
            }
            if (ae.width, ae.height) != (ce.width, ce.height) {
                return Err(ImgError::malformed(
                    format!(
                        "AVIF alpha track dimensions {}x{} do not match color {}x{}",
                        ae.width, ae.height, ce.width, ce.height
                    ),
                    None,
                ));
            }
            if prev_alpha_desc != Some(asamp.desc_idx) {
                if let Some(av1c) = ae.av1c {
                    budget.check_chunk_bytes(av1c.len() as u64)?;
                    charge_sample(&mut est_sample_bytes, av1c.len() as u64)?;
                }
                prev_alpha_desc = Some(asamp.desc_idx);
            }
            charge_sample(&mut est_sample_bytes, asamp.len as u64)?;
        }
        let px = budget.check_dimensions(ce.width, ce.height)?;
        let bpp = out_ch * if ce.high_bd { 2 } else { 1 };
        let frame_bytes = px
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("avis_frame_bytes", Some(px), Some(bpp)))?;
        est_total = est_total.checked_add(frame_bytes).ok_or_else(|| {
            ImgError::overflow("avis_total_frame_bytes", Some(est_total), Some(frame_bytes))
        })?;
        budget.check_alloc_bytes(est_total)?;
        check_ratio(budget, src_len, est_total)?;
    }

    let icc_cache_bytes = (color_stsd.len() as u64)
        .checked_mul(size_of::<Option<Arc<[u8]>>>() as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "avis_icc_cache_bytes",
                Some(color_stsd.len() as u64),
                Some(size_of::<Option<Arc<[u8]>>>() as u64),
            )
        })?;
    budget.check_alloc_bytes(icc_cache_bytes)?;
    let mut icc_cache: Vec<Option<Arc<[u8]>>> = vec![None; color_stsd.len()];
    let mut held_bytes = 0u64;
    let mut held_pixels = 0u64;
    let mut color_dec = TrackAv1Decoder::default();
    let mut alpha_dec = TrackAv1Decoder::default();
    let mut frames = Vec::with_capacity(decode_count);

    for (i, cs) in color_samples[..decode_count].iter().enumerate() {
        let ce = av01_entry(color_stsd, cs.desc_idx)?;
        let icc = if let Some(raw_icc) = ce.icc.filter(|b| !b.is_empty()) {
            if icc_cache[cs.desc_idx].is_none() {
                let next_held = held_bytes
                    .checked_add(raw_icc.len() as u64)
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "avis_icc_held_bytes",
                            Some(held_bytes),
                            Some(raw_icc.len() as u64),
                        )
                    })?;
                budget.check_alloc_bytes(next_held)?;
                held_bytes = next_held;
                icc_cache[cs.desc_idx] = Some(Arc::from(raw_icc));
            }
            icc_cache[cs.desc_idx].clone()
        } else {
            None
        };

        let frame_budget = if held_bytes > 0 {
            remaining_budget(budget, held_bytes)?
        } else {
            budget.clone()
        };
        let c_payload = &src[cs.offset..cs.offset + cs.len];
        let c_pic =
            color_dec.decode_sample(c_payload, cs.desc_idx, ce, 3, src_len, &frame_budget)?;
        let c_samples = picture_to_rgb(&c_pic, ce.nclx)?;
        let color = DecodedRgb {
            width: c_pic.width as u32,
            height: c_pic.height as u32,
            bit_depth: c_pic.bit_depth,
            samples: c_samples,
            tile_grid: None,
            tile_shape: None,
            nclx: ce.nclx,
            icc,
        };
        drop(c_pic);

        let (alpha, is_prem) = if let Some((alpha_stsd, ref alpha_samples, prem)) = alpha_info {
            let asamp = alpha_samples[i];
            let ae = av01_entry(alpha_stsd, asamp.desc_idx)?;
            let alpha_budget = remaining_budget(&frame_budget, color.samples.byte_len())?;
            let a_payload = &src[asamp.offset..asamp.offset + asamp.len];
            let a_pic = alpha_dec.decode_sample(
                a_payload,
                asamp.desc_idx,
                ae,
                1,
                src_len,
                &alpha_budget,
            )?;
            let full_range = ae.nclx.map_or(a_pic.full_range, |n| n.full_range);
            let a_samples = picture_to_alpha(&a_pic, full_range);
            (
                Some(DecodedAlpha {
                    width: a_pic.width as u32,
                    height: a_pic.height as u32,
                    bit_depth: a_pic.bit_depth,
                    samples: a_samples,
                }),
                prem,
            )
        } else {
            (None, false)
        };

        let spec = build_rgb_spec(&color, alpha.is_some(), is_prem, total_frames)?;
        frame_budget.check_spec(&spec)?;
        let out_len = spec.buffer_bytes()?;
        let out_bytes = out_len as u64;
        let next_pixels = held_pixels.checked_add(out_bytes).ok_or_else(|| {
            ImgError::overflow("avis_cumulative_pixels", Some(held_pixels), Some(out_bytes))
        })?;
        check_ratio(budget, src_len, next_pixels)?;
        let caps = build_avif_caps(None, None, color.bit_depth, out_bytes);
        let data = compose_rgb_alpha(color, alpha, out_len, &frame_budget)?;
        held_bytes = held_bytes.checked_add(out_bytes).ok_or_else(|| {
            ImgError::overflow("avis_cumulative_bytes", Some(held_bytes), Some(out_bytes))
        })?;
        held_pixels = next_pixels;
        let decoded = DecodedImage::new(spec, caps, data)?;
        frames.push(ImageFrame::new(decoded).with_delay_ms(cs.delay_ms));
    }

    let loop_count = derive_avis_loop_count(moov, color_track, stts_duration);
    Ok(ImageSequence::from_frames(frames)?.with_loop_count(loop_count))
}

#[derive(Clone, PartialEq, Eq)]
struct EncodedSampleDesc {
    av1c: Vec<u8>,
    nclx: Option<NclxColor>,
}

struct EncodedFrameParts {
    color_obu: Vec<u8>,
    color_desc: EncodedSampleDesc,
    alpha: Option<(Vec<u8>, EncodedSampleDesc)>,
    delay_ms: u32,
}

struct EncodedTrackPlan<'a> {
    track_id: u32,
    width: u16,
    height: u16,
    is_alpha: bool,
    descs: &'a [EncodedSampleDesc],
    icc: Option<&'a [u8]>,
    sample_sizes: &'a [u32],
    sample_descs: &'a [u32],
    delays: &'a [u32],
    media_duration: u64,
    movie_duration: u64,
    elst_box: Option<&'a [u8]>,
    data_offset: u32,
}

fn default_avif_sequence_options(sequence: &ImageSequence) -> AvifEncodeOptions {
    let mut opts = AvifEncodeOptions::default();
    if sequence
        .frames
        .iter()
        .any(|f| f.image.spec.format.sample_type == SampleType::U16)
    {
        opts.bit_depth = AvifBitDepth::Ten;
    }
    opts
}

/// Encode an [`ImageSequence`] as an all-intra animated AVIF (`avis`/`msf1`) container using
/// default [`AvifEncodeOptions`] (8-bit for `U8`, 10-bit when any frame is `U16`) and
/// [`ResourceBudget::default()`].
pub fn encode_avif_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(
        sequence,
        default_avif_sequence_options(sequence),
        &ResourceBudget::default(),
    )
}

/// Encode an [`ImageSequence`] as an all-intra animated AVIF (`avis`/`msf1`) container using
/// `opts` and [`ResourceBudget::default()`].
pub fn encode_avif_frames_with_options(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(sequence, opts, &ResourceBudget::default())
}

pub(crate) fn encode_avif_frames_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(sequence, default_avif_sequence_options(sequence), budget)
}

fn extract_still_av1_parts(
    still: &[u8],
    delay_ms: u32,
    budget: &ResourceBudget,
) -> ImgResult<EncodedFrameParts> {
    let meta = parse_avif_container(still, budget)?;
    let pitm = meta
        .primary_item_id
        .ok_or_else(|| ImgError::malformed("encoded AVIF frame missing pitm", None))?;
    let c_props = resolve_item_props(&meta, pitm)?;
    let c_av1c = c_props
        .av1c
        .ok_or_else(|| ImgError::malformed("encoded AVIF frame missing av1C", None))?
        .to_vec();
    let color_obu = read_item_data(still, &meta, pitm, budget)?.into_owned();
    let alpha = if let Some(aid) = find_alpha_item(&meta, pitm)? {
        let a_props = resolve_item_props(&meta, aid)?;
        let a_av1c = a_props
            .av1c
            .ok_or_else(|| ImgError::malformed("encoded AVIF alpha frame missing av1C", None))?
            .to_vec();
        let a_obu = read_item_data(still, &meta, aid, budget)?.into_owned();
        Some((
            a_obu,
            EncodedSampleDesc {
                av1c: a_av1c,
                nclx: a_props.nclx,
            },
        ))
    } else {
        None
    };
    Ok(EncodedFrameParts {
        color_obu,
        color_desc: EncodedSampleDesc {
            av1c: c_av1c,
            nclx: c_props.nclx,
        },
        alpha,
        delay_ms,
    })
}

fn encode_opaque_alpha_sample(
    width: usize,
    height: usize,
    bit_depth: AvifBitDepth,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<u8>, EncodedSampleDesc)> {
    let px_count = width * height;
    let map_err = |e: ravif::Error| ImgError::malformed(format!("AVIF encode failed: {e}"), None);
    let enc = Encoder::new()
        .with_quality(50.0)
        .with_alpha_quality(100.0)
        .with_speed(10)
        .with_num_threads(Some(1));
    let still = match bit_depth {
        AvifBitDepth::Eight => {
            enc.with_bit_depth(RavifBitDepth::Eight)
                .encode_raw_planes_8_bit(
                    width,
                    height,
                    std::iter::repeat_n([0u8, 0, 0], px_count),
                    Some(std::iter::repeat_n(255u8, px_count)),
                    PixelRange::Full,
                    MatrixCoefficients::Identity,
                )
                .map_err(map_err)?
                .avif_file
        }
        AvifBitDepth::Ten => {
            enc.with_bit_depth(RavifBitDepth::Ten)
                .encode_raw_planes_10_bit(
                    width,
                    height,
                    std::iter::repeat_n([0u16, 0, 0], px_count),
                    Some(std::iter::repeat_n(1023u16, px_count)),
                    PixelRange::Full,
                    MatrixCoefficients::Identity,
                )
                .map_err(map_err)?
                .avif_file
        }
    };
    let parts = extract_still_av1_parts(&still, 0, budget)?;
    parts
        .alpha
        .ok_or_else(|| ImgError::malformed("encoded opaque AVIF alpha item missing", None))
}

fn build_colr_nclx(n: NclxColor) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&n.primaries.to_be_bytes());
    body.extend_from_slice(&n.transfer.to_be_bytes());
    body.extend_from_slice(&n.matrix.to_be_bytes());
    body.push(if n.full_range { 0x80 } else { 0x00 });
    build_bmff_box(b"colr", &body)
}

fn build_colr_prof(icc: &[u8]) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(4 + icc.len());
    body.extend_from_slice(b"prof");
    body.extend_from_slice(icc);
    build_bmff_box(b"colr", &body)
}

fn build_hdlr(handler: &[u8; 4]) -> ImgResult<Vec<u8>> {
    let mut body = [0u8; 21];
    body[4..8].copy_from_slice(handler);
    build_full_box(b"hdlr", 0, [0, 0, 0], &body)
}

fn build_elst_and_duration(
    loop_count: LoopCount,
    media_duration: u64,
    budget: &ResourceBudget,
) -> ImgResult<(Option<Vec<u8>>, u64)> {
    let (repeat_flag, entry_count, seg_dur, movie_dur) = match loop_count {
        // ISO/IEC 14496-12 §§8.2.2.3/8.3.2.3/8.6.6.3: repeat a single-pass
        // edit segment against an all-1s indeterminate v1 mvhd/tkhd duration.
        LoopCount::Infinite if media_duration > 0 => (1u8, 1u32, media_duration, u64::MAX),
        LoopCount::Infinite => return Ok((None, 0u64)),
        LoopCount::Finite(1) => (0u8, 1u32, media_duration, media_duration),
        LoopCount::Finite(n) if media_duration > 0 => {
            let total = media_duration
                .checked_mul(u64::from(n))
                .filter(|&d| !is_indefinite_bmff_duration(1, d))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "avis_movie_duration",
                        Some(media_duration),
                        Some(u64::from(n)),
                    )
                })?;
            (1u8, 1u32, media_duration, total)
        }
        LoopCount::Finite(n) if n <= MAX_ZERO_DURATION_ELST_LOOPS => {
            budget.check_ifd_entries(n)?;
            (0u8, n, 0u64, 0u64)
        }
        LoopCount::Finite(n) => {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF cannot encode LoopCount::Finite({n}) with zero total duration (max {MAX_ZERO_DURATION_ELST_LOOPS})"
                ),
                None,
            ));
        }
    };
    let mut body = Vec::with_capacity(4 + (entry_count as usize) * 20);
    body.extend_from_slice(&entry_count.to_be_bytes());
    for _ in 0..entry_count {
        body.extend_from_slice(&seg_dur.to_be_bytes());
        body.extend_from_slice(&0i64.to_be_bytes());
        body.extend_from_slice(&1i16.to_be_bytes());
        body.extend_from_slice(&0i16.to_be_bytes());
    }
    Ok((
        Some(build_full_box(b"elst", 1, [0, 0, repeat_flag], &body)?),
        movie_dur,
    ))
}

struct AvisPrimaryMeta<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_desc: &'a EncodedSampleDesc,
    color_extent: (u32, u32),
    alpha: Option<(&'a EncodedSampleDesc, (u32, u32))>,
    icc: Option<&'a [u8]>,
}

fn build_avis_meta(p: &AvisPrimaryMeta<'_>) -> ImgResult<Vec<u8>> {
    let mut meta = Vec::new();
    meta.extend_from_slice(&build_hdlr(b"pict")?);
    meta.extend_from_slice(&build_full_box(b"pitm", 0, [0, 0, 0], &1u16.to_be_bytes())?);

    let item_count: u16 = if p.alpha.is_some() { 2 } else { 1 };
    let mut iinf = Vec::new();
    iinf.extend_from_slice(&item_count.to_be_bytes());
    iinf.extend_from_slice(&build_infe_v2(1, [0, 0, 0], b"av01", None)?);
    if p.alpha.is_some() {
        iinf.extend_from_slice(&build_infe_v2(2, [0, 0, 1], b"av01", None)?);
    }
    meta.extend_from_slice(&build_full_box(b"iinf", 0, [0, 0, 0], &iinf)?);

    if p.alpha.is_some() {
        let auxl = build_iref_entry_v0(b"auxl", 2, &[1])?;
        meta.extend_from_slice(&build_full_box(b"iref", 0, [0, 0, 0], &auxl)?);
    }

    let mut ipco = Vec::new();
    let mut next_idx = 1u8;
    let mut push_prop = |bx: Vec<u8>| -> u8 {
        let idx = next_idx;
        next_idx += 1;
        ipco.extend_from_slice(&bx);
        idx
    };
    let mut ispe_body = [0u8; 8];
    ispe_body[0..4].copy_from_slice(&p.width.to_be_bytes());
    ispe_body[4..8].copy_from_slice(&p.height.to_be_bytes());
    let ispe_idx = push_prop(build_full_box(b"ispe", 0, [0, 0, 0], &ispe_body)?);
    let c_pixi_idx = push_prop(build_full_box(
        b"pixi",
        0,
        [0, 0, 0],
        &[3, p.bit_depth, p.bit_depth, p.bit_depth],
    )?);
    let c_av1c_idx = push_prop(build_bmff_box(b"av1C", &p.color_desc.av1c)?);
    let mut c_assocs = vec![ispe_idx, c_pixi_idx, 0x80 | c_av1c_idx];
    if let Some(nclx) = p.color_desc.nclx {
        c_assocs.push(push_prop(build_colr_nclx(nclx)?));
    }
    if let Some(icc) = p.icc {
        c_assocs.push(push_prop(build_colr_prof(icc)?));
    }
    let a_assocs = if let Some((a_desc, _)) = p.alpha {
        let a_pixi_idx = push_prop(build_full_box(b"pixi", 0, [0, 0, 0], &[1, p.bit_depth])?);
        let a_av1c_idx = push_prop(build_bmff_box(b"av1C", &a_desc.av1c)?);
        let mut auxc = Vec::with_capacity(ALPHA_URN_CICP.len() + 1);
        auxc.extend_from_slice(ALPHA_URN_CICP.as_bytes());
        auxc.push(0);
        let auxc_idx = push_prop(build_full_box(b"auxC", 0, [0, 0, 0], &auxc)?);
        Some(vec![
            ispe_idx,
            a_pixi_idx,
            0x80 | a_av1c_idx,
            0x80 | auxc_idx,
        ])
    } else {
        None
    };

    let mut ipma = Vec::new();
    ipma.extend_from_slice(&u32::from(item_count).to_be_bytes());
    ipma.extend_from_slice(&1u16.to_be_bytes());
    ipma.push(c_assocs.len() as u8);
    ipma.extend_from_slice(&c_assocs);
    if let Some(aa) = a_assocs {
        ipma.extend_from_slice(&2u16.to_be_bytes());
        ipma.push(aa.len() as u8);
        ipma.extend_from_slice(&aa);
    }
    let mut iprp = build_bmff_box(b"ipco", &ipco)?;
    iprp.extend_from_slice(&build_full_box(b"ipma", 0, [0, 0, 0], &ipma)?);
    meta.extend_from_slice(&build_bmff_box(b"iprp", &iprp)?);

    let mut iloc = Vec::with_capacity(4 + usize::from(item_count) * 14);
    iloc.extend_from_slice(&[0x44, 0x00]);
    iloc.extend_from_slice(&item_count.to_be_bytes());
    for (id, (off, len)) in
        std::iter::once((1u16, p.color_extent)).chain(p.alpha.map(|(_, ext)| (2u16, ext)))
    {
        iloc.extend_from_slice(&id.to_be_bytes());
        iloc.extend_from_slice(&0u16.to_be_bytes());
        iloc.extend_from_slice(&1u16.to_be_bytes());
        iloc.extend_from_slice(&off.to_be_bytes());
        iloc.extend_from_slice(&len.to_be_bytes());
    }
    meta.extend_from_slice(&build_full_box(b"iloc", 0, [0, 0, 0], &iloc)?);
    build_full_box(b"meta", 0, [0, 0, 0], &meta)
}

fn build_avis_trak(plan: &EncodedTrackPlan<'_>) -> ImgResult<Vec<u8>> {
    let mut tkhd = Vec::with_capacity(92);
    tkhd.extend_from_slice(&[0u8; 16]);
    tkhd.extend_from_slice(&plan.track_id.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&plan.movie_duration.to_be_bytes());
    tkhd.extend_from_slice(&[0u8; 16]);
    tkhd.extend_from_slice(&ISOBMFF_IDENTITY_MATRIX);
    tkhd.extend_from_slice(&(u32::from(plan.width) << 16).to_be_bytes());
    tkhd.extend_from_slice(&(u32::from(plan.height) << 16).to_be_bytes());

    let mut trak = build_full_box(b"tkhd", 1, [0, 0, 1], &tkhd)?;
    if plan.is_alpha {
        let auxl = build_bmff_box(b"auxl", &1u32.to_be_bytes())?;
        trak.extend_from_slice(&build_bmff_box(b"tref", &auxl)?);
    }
    if let Some(elst) = plan.elst_box {
        trak.extend_from_slice(&build_bmff_box(b"edts", elst)?);
    }

    let mut mdhd = Vec::with_capacity(32);
    mdhd.extend_from_slice(&[0u8; 16]);
    mdhd.extend_from_slice(&AVIS_TIMESCALE_MS.to_be_bytes());
    mdhd.extend_from_slice(&plan.media_duration.to_be_bytes());
    mdhd.extend_from_slice(&0x55c4u16.to_be_bytes()); // `und`
    mdhd.extend_from_slice(&0u16.to_be_bytes());

    let ccst = build_full_box(b"ccst", 0, [0, 0, 0], &[0xC0, 0, 0, 0])?;
    let mut stsd = Vec::new();
    stsd.extend_from_slice(&(plan.descs.len() as u32).to_be_bytes());
    for desc in plan.descs {
        let mut vse = vec![0u8; 78];
        vse[6..8].copy_from_slice(&1u16.to_be_bytes());
        vse[24..26].copy_from_slice(&plan.width.to_be_bytes());
        vse[26..28].copy_from_slice(&plan.height.to_be_bytes());
        vse[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        vse[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        vse[40..42].copy_from_slice(&1u16.to_be_bytes());
        vse[74..76].copy_from_slice(&0x0018u16.to_be_bytes());
        vse[76..78].copy_from_slice(&0xffffu16.to_be_bytes());
        push_bmff_box(&mut vse, b"av1C", &desc.av1c)?;
        if let Some(nclx) = desc.nclx {
            vse.extend_from_slice(&build_colr_nclx(nclx)?);
        }
        if let Some(icc) = plan.icc {
            vse.extend_from_slice(&build_colr_prof(icc)?);
        }
        if plan.is_alpha {
            let mut auxi = Vec::with_capacity(ALPHA_URN_CICP.len() + 1);
            auxi.extend_from_slice(ALPHA_URN_CICP.as_bytes());
            auxi.push(0);
            vse.extend_from_slice(&build_full_box(b"auxi", 0, [0, 0, 0], &auxi)?);
        }
        vse.extend_from_slice(&ccst);
        push_bmff_box(&mut stsd, b"av01", &vse)?;
    }

    let mut stts_runs: Vec<(u32, u32)> = Vec::new();
    for &d in plan.delays {
        if let Some(last) = stts_runs.last_mut()
            && last.1 == d
        {
            last.0 += 1;
        } else {
            stts_runs.push((1, d));
        }
    }
    let mut stts = Vec::with_capacity(4 + stts_runs.len() * 8);
    stts.extend_from_slice(&(stts_runs.len() as u32).to_be_bytes());
    for (cnt, delta) in stts_runs {
        stts.extend_from_slice(&cnt.to_be_bytes());
        stts.extend_from_slice(&delta.to_be_bytes());
    }

    // Group contiguous samples sharing a sample description into one chunk each.
    let mut stsc_runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut chunk_offsets: Vec<u32> = Vec::new();
    let mut rel_off = 0u32;
    for (&sz, &desc_idx) in plan.sample_sizes.iter().zip(plan.sample_descs.iter()) {
        if let Some(last) = stsc_runs.last_mut()
            && last.2 == desc_idx
        {
            last.1 += 1;
        } else {
            let chunk_num = (chunk_offsets.len() + 1) as u32;
            let abs_off = plan.data_offset.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow(
                    "avis_chunk_offset",
                    Some(u64::from(plan.data_offset)),
                    Some(u64::from(rel_off)),
                )
            })?;
            chunk_offsets.push(abs_off);
            stsc_runs.push((chunk_num, 1, desc_idx));
        }
        rel_off = rel_off.checked_add(sz).ok_or_else(|| {
            ImgError::overflow(
                "avis_track_bytes",
                Some(u64::from(rel_off)),
                Some(u64::from(sz)),
            )
        })?;
    }
    let mut stsc = Vec::with_capacity(4 + stsc_runs.len() * 12);
    stsc.extend_from_slice(&(stsc_runs.len() as u32).to_be_bytes());
    for (fc, spc, sdi) in stsc_runs {
        stsc.extend_from_slice(&fc.to_be_bytes());
        stsc.extend_from_slice(&spc.to_be_bytes());
        stsc.extend_from_slice(&sdi.to_be_bytes());
    }

    let mut stsz = Vec::with_capacity(8 + plan.sample_sizes.len() * 4);
    stsz.extend_from_slice(&0u32.to_be_bytes());
    stsz.extend_from_slice(&(plan.sample_sizes.len() as u32).to_be_bytes());
    for &sz in plan.sample_sizes {
        stsz.extend_from_slice(&sz.to_be_bytes());
    }

    let mut stco = Vec::with_capacity(4 + chunk_offsets.len() * 4);
    stco.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
    for off in chunk_offsets {
        stco.extend_from_slice(&off.to_be_bytes());
    }

    let mut stbl = build_full_box(b"stsd", 0, [0, 0, 0], &stsd)?;
    stbl.extend_from_slice(&build_full_box(b"stts", 0, [0, 0, 0], &stts)?);
    stbl.extend_from_slice(&build_full_box(b"stsc", 0, [0, 0, 0], &stsc)?);
    stbl.extend_from_slice(&build_full_box(b"stsz", 0, [0, 0, 0], &stsz)?);
    stbl.extend_from_slice(&build_full_box(b"stco", 0, [0, 0, 0], &stco)?);

    let url = build_full_box(b"url ", 0, [0, 0, 1], &[])?;
    let mut dref_body = Vec::with_capacity(4 + url.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    let dinf = build_bmff_box(b"dinf", &build_full_box(b"dref", 0, [0, 0, 0], &dref_body)?)?;

    let mut minf = if plan.is_alpha {
        build_full_box(b"nmhd", 0, [0, 0, 0], &[])?
    } else {
        build_full_box(b"vmhd", 0, [0, 0, 1], &[0u8; 8])?
    };
    minf.extend_from_slice(&dinf);
    minf.extend_from_slice(&build_bmff_box(b"stbl", &stbl)?);

    let mut mdia = build_full_box(b"mdhd", 1, [0, 0, 0], &mdhd)?;
    mdia.extend_from_slice(&build_hdlr(if plan.is_alpha { b"auxv" } else { b"pict" })?);
    mdia.extend_from_slice(&build_bmff_box(b"minf", &minf)?);
    trak.extend_from_slice(&build_bmff_box(b"mdia", &mdia)?);
    build_bmff_box(b"trak", &trak)
}

fn build_avis_moov(
    movie_duration: u64,
    color_plan: &EncodedTrackPlan<'_>,
    alpha_plan: Option<&EncodedTrackPlan<'_>>,
) -> ImgResult<Vec<u8>> {
    let mut mvhd = Vec::with_capacity(108);
    mvhd.extend_from_slice(&[0u8; 16]);
    mvhd.extend_from_slice(&AVIS_TIMESCALE_MS.to_be_bytes());
    mvhd.extend_from_slice(&movie_duration.to_be_bytes());
    mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd.extend_from_slice(&[0u8; 12]);
    mvhd.extend_from_slice(&ISOBMFF_IDENTITY_MATRIX);
    mvhd.extend_from_slice(&[0u8; 24]);
    let next_id: u32 = if alpha_plan.is_some() { 3 } else { 2 };
    mvhd.extend_from_slice(&next_id.to_be_bytes());

    let mut moov = build_full_box(b"mvhd", 1, [0, 0, 0], &mvhd)?;
    moov.extend_from_slice(&build_avis_trak(color_plan)?);
    if let Some(ap) = alpha_plan {
        moov.extend_from_slice(&build_avis_trak(ap)?);
    }
    build_bmff_box(b"moov", &moov)
}

fn intern_sample_desc(descs: &mut Vec<EncodedSampleDesc>, desc: &EncodedSampleDesc) -> u32 {
    if let Some(pos) = descs.iter().position(|d| d == desc) {
        (pos + 1) as u32
    } else {
        descs.push(desc.clone());
        descs.len() as u32
    }
}

fn encode_avif_frames_inner(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    validate_encode_sequence(sequence, budget)?;
    validate_avif_encode_options(opts)?;
    let (Ok(w16), Ok(h16)) = (
        u16::try_from(sequence.width),
        u16::try_from(sequence.height),
    ) else {
        return Err(ImgError::unsupported(
            format!(
                "animated AVIF dimensions {}x{} exceed 65535",
                sequence.width, sequence.height
            ),
            None,
        ));
    };

    let mut media_duration = 0u64;
    for (idx, frame) in sequence.frames.iter().enumerate() {
        let spec = &frame.image.spec;
        if frame.x_offset != 0
            || frame.y_offset != 0
            || spec.width != sequence.width
            || spec.height != sequence.height
        {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF encoder requires full-canvas frames at offset (0, 0) (frame {idx})"
                ),
                None,
            ));
        }
        if spec.format.is_planar
            || !matches!(spec.format.sample_type, SampleType::U8 | SampleType::U16)
            || !matches!(
                spec.format.layout,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            )
        {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF encoder does not support frame {idx} format {:?}",
                    spec.format
                ),
                None,
            ));
        }
        media_duration = media_duration
            .checked_add(u64::from(frame.delay_ms))
            .ok_or_else(|| {
                ImgError::overflow(
                    "avis_media_duration",
                    Some(media_duration),
                    Some(u64::from(frame.delay_ms)),
                )
            })?;
    }

    let (elst_box, movie_duration) =
        build_elst_and_duration(sequence.loop_count, media_duration, budget)?;
    let icc = sequence.frames[0]
        .image
        .spec
        .color
        .icc_profile
        .as_deref()
        .filter(|b| !b.is_empty());
    if let Some(icc_bytes) = icc {
        budget.check_metadata_bytes(icc_bytes.len() as u64)?;
    }

    let mut encoded = Vec::with_capacity(sequence.frames.len());
    let mut mdat_bytes = 0u64;
    for frame in &sequence.frames {
        let bare_spec = ImageSpec::new(
            frame.image.spec.width,
            frame.image.spec.height,
            frame.image.spec.format,
        )?;
        let still = encode_avif_with_options(&bare_spec, &frame.image.data, opts)?;
        let parts = extract_still_av1_parts(&still, frame.delay_ms, budget)?;
        let frame_bytes = (parts.color_obu.len() as u64)
            .saturating_add(parts.alpha.as_ref().map_or(0, |(a, _)| a.len() as u64));
        mdat_bytes = mdat_bytes.checked_add(frame_bytes).ok_or_else(|| {
            ImgError::overflow("avis_mdat_bytes", Some(mdat_bytes), Some(frame_bytes))
        })?;
        budget.check_alloc_bytes(mdat_bytes)?;
        encoded.push(parts);
    }

    let has_alpha = encoded.iter().any(|f| f.alpha.is_some());
    if has_alpha && encoded.iter().any(|f| f.alpha.is_none()) {
        let opaque = encode_opaque_alpha_sample(
            sequence.width as usize,
            sequence.height as usize,
            opts.bit_depth,
            budget,
        )?;
        for f in &mut encoded {
            if f.alpha.is_none() {
                mdat_bytes = mdat_bytes
                    .checked_add(opaque.0.len() as u64)
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "avis_mdat_bytes",
                            Some(mdat_bytes),
                            Some(opaque.0.len() as u64),
                        )
                    })?;
                budget.check_alloc_bytes(mdat_bytes)?;
                f.alpha = Some(opaque.clone());
            }
        }
    }

    let mut color_descs = Vec::new();
    let mut color_sizes = Vec::with_capacity(encoded.len());
    let mut color_desc_ids = Vec::with_capacity(encoded.len());
    let mut delays = Vec::with_capacity(encoded.len());
    let mut color_total = 0u32;
    let mut alpha_descs = Vec::new();
    let mut alpha_sizes = Vec::new();
    let mut alpha_desc_ids = Vec::new();
    if has_alpha {
        alpha_sizes.reserve(encoded.len());
        alpha_desc_ids.reserve(encoded.len());
    }
    for f in &encoded {
        let csz = u32::try_from(f.color_obu.len()).map_err(|_| {
            ImgError::overflow("avis_sample_size", Some(f.color_obu.len() as u64), None)
        })?;
        color_total = color_total.checked_add(csz).ok_or_else(|| {
            ImgError::overflow(
                "avis_color_total",
                Some(u64::from(color_total)),
                Some(u64::from(csz)),
            )
        })?;
        color_sizes.push(csz);
        color_desc_ids.push(intern_sample_desc(&mut color_descs, &f.color_desc));
        delays.push(f.delay_ms);
        if let Some((ref a_obu, ref a_desc)) = f.alpha {
            let asz = u32::try_from(a_obu.len()).map_err(|_| {
                ImgError::overflow("avis_alpha_size", Some(a_obu.len() as u64), None)
            })?;
            alpha_sizes.push(asz);
            alpha_desc_ids.push(intern_sample_desc(&mut alpha_descs, a_desc));
        }
    }
    let total_meta = icc
        .map_or(0u64, |b| {
            (b.len() as u64).saturating_mul((1 + color_descs.len()) as u64)
        })
        .saturating_add(if has_alpha {
            ((ALPHA_URN_CICP.len() + 1) as u64).saturating_mul((1 + alpha_descs.len()) as u64)
        } else {
            0
        });
    if total_meta > 0 {
        budget.check_metadata_bytes(total_meta)?;
    }

    let bit_depth = match opts.bit_depth {
        AvifBitDepth::Eight => 8u8,
        AvifBitDepth::Ten => 10u8,
    };
    // AVIF Baseline Profile (MA1B): 8-bit, Main profile (0), level <= 5.1 (13), Main tier (0).
    let is_ma1b = bit_depth == 8
        && color_descs.iter().chain(alpha_descs.iter()).all(|d| {
            matches!(
                (d.av1c.get(1), d.av1c.get(2)),
                (Some(&b1), Some(&b2)) if (b1 >> 5) == 0 && (b1 & 0x1F) <= 13 && (b2 & 0x80) == 0
            )
        });
    let mut ftyp_body = Vec::with_capacity(32);
    ftyp_body.extend_from_slice(b"avis");
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    for brand in [
        b"avis",
        b"msf1",
        b"avif",
        b"mif1",
        b"miaf",
        if is_ma1b { b"MA1B" } else { b"MA1A" },
    ] {
        ftyp_body.extend_from_slice(brand);
    }
    let ftyp = build_bmff_box(b"ftyp", &ftyp_body)?;

    let assemble_headers = |color_off: u32, alpha_off: u32| -> ImgResult<(Vec<u8>, Vec<u8>)> {
        let primary = AvisPrimaryMeta {
            width: sequence.width,
            height: sequence.height,
            bit_depth,
            color_desc: &encoded[0].color_desc,
            color_extent: (color_off, color_sizes[0]),
            alpha: encoded[0]
                .alpha
                .as_ref()
                .map(|(_, d)| (d, (alpha_off, alpha_sizes[0]))),
            icc,
        };
        let meta = build_avis_meta(&primary)?;
        let color_plan = EncodedTrackPlan {
            track_id: 1,
            width: w16,
            height: h16,
            is_alpha: false,
            descs: &color_descs,
            icc,
            sample_sizes: &color_sizes,
            sample_descs: &color_desc_ids,
            delays: &delays,
            media_duration,
            movie_duration,
            elst_box: elst_box.as_deref(),
            data_offset: color_off,
        };
        let alpha_plan = has_alpha.then_some(EncodedTrackPlan {
            track_id: 2,
            width: w16,
            height: h16,
            is_alpha: true,
            descs: &alpha_descs,
            icc: None,
            sample_sizes: &alpha_sizes,
            sample_descs: &alpha_desc_ids,
            delays: &delays,
            media_duration,
            movie_duration,
            elst_box: elst_box.as_deref(),
            data_offset: alpha_off,
        });
        let moov = build_avis_moov(movie_duration, &color_plan, alpha_plan.as_ref())?;
        Ok((meta, moov))
    };

    let (draft_meta_len, draft_moov_len) = {
        let (draft_meta, draft_moov) = assemble_headers(0, 0)?;
        (draft_meta.len(), draft_moov.len())
    };
    let mdat_data_off_u64 = (ftyp.len() as u64)
        .checked_add(draft_meta_len as u64)
        .and_then(|v| v.checked_add(draft_moov_len as u64))
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ImgError::overflow("avis_header_size", None, None))?;
    let total_len_u64 = mdat_data_off_u64.checked_add(mdat_bytes).ok_or_else(|| {
        ImgError::overflow("avis_total_size", Some(mdat_data_off_u64), Some(mdat_bytes))
    })?;
    let _ = u32::try_from(total_len_u64)
        .map_err(|_| ImgError::overflow("avis_total_size_u32", Some(total_len_u64), None))?;
    let peak_len_u64 = total_len_u64.checked_add(mdat_bytes).ok_or_else(|| {
        ImgError::overflow(
            "avis_encode_peak_bytes",
            Some(total_len_u64),
            Some(mdat_bytes),
        )
    })?;
    budget.check_alloc_bytes(peak_len_u64)?;

    let color_off = mdat_data_off_u64 as u32;
    let alpha_off = color_off + color_total;
    let (meta, moov) = assemble_headers(color_off, alpha_off)?;
    debug_assert_eq!(meta.len(), draft_meta_len);
    debug_assert_eq!(moov.len(), draft_moov_len);

    let mdat_box_len = (mdat_bytes + 8) as u32;
    let mut out = Vec::with_capacity(total_len_u64 as usize);
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&meta);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&mdat_box_len.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for f in &encoded {
        out.extend_from_slice(&f.color_obu);
    }
    if has_alpha {
        for f in &encoded {
            if let Some((ref a_obu, _)) = f.alpha {
                out.extend_from_slice(a_obu);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use fabric_av1::Samples;

    use super::*;

    #[test]
    fn yuv_420_bt709_limited_and_bt601_full_and_mono_and_10bit() {
        // 2x2 4:2:0 8-bit limited-range BT.709 neutral gray (Y=126, U=128, V=128)
        // and pure black (Y=16) / white (Y=235).
        let pic_420 = Picture {
            width: 2,
            height: 2,
            bit_depth: 8,
            subsampling_x: true,
            subsampling_y: true,
            monochrome: false,
            y: Samples::Eight(vec![16, 235, 126, 16]),
            u: Samples::Eight(vec![128]),
            v: Samples::Eight(vec![128]),
            y_stride: 2,
            uv_stride: 1,
            matrix_coefficients: 1,
            full_range: false,
        };
        let RasterSamples::U8(rgb) = picture_to_rgb(&pic_420, None).unwrap() else {
            panic!("expected U8");
        };
        assert_eq!(&rgb[0..3], &[0, 0, 0]);
        assert_eq!(&rgb[3..6], &[255, 255, 255]);
        assert_eq!(rgb[6], rgb[7]);
        assert_eq!(rgb[7], rgb[8]);
        assert!((i32::from(rgb[6]) - 128).abs() <= 1);

        // 2x2 4:2:0 8-bit full-range BT.601 pure red (Y=76, Cb=85, Cr=255) overridden by nclx.
        let pic_red = Picture {
            width: 2,
            height: 2,
            bit_depth: 8,
            subsampling_x: true,
            subsampling_y: true,
            monochrome: false,
            y: Samples::Eight(vec![76, 76, 76, 76]),
            u: Samples::Eight(vec![85]),
            v: Samples::Eight(vec![255]),
            y_stride: 2,
            uv_stride: 1,
            matrix_coefficients: 2,
            full_range: false,
        };
        let nclx_601 = NclxColor {
            primaries: 1,
            transfer: 13,
            matrix: 6,
            full_range: true,
        };
        let RasterSamples::U8(red) = picture_to_rgb(&pic_red, Some(nclx_601)).unwrap() else {
            panic!("expected U8");
        };
        for px in red.as_chunks::<3>().0 {
            assert!(px[0] >= 253 && px[1] <= 2 && px[2] <= 2, "got {px:?}");
        }

        // Identity matrix on 4:2:0 must be rejected.
        let nclx_id = NclxColor {
            primaries: 1,
            transfer: 13,
            matrix: 0,
            full_range: true,
        };
        assert!(picture_to_rgb(&pic_420, Some(nclx_id)).is_err());

        // 10-bit monochrome limited-range (64 -> 0, 940 -> 1023).
        let pic_mono10 = Picture {
            width: 2,
            height: 1,
            bit_depth: 10,
            subsampling_x: true,
            subsampling_y: true,
            monochrome: true,
            y: Samples::High(vec![64, 940]),
            u: Samples::High(Vec::new()),
            v: Samples::High(Vec::new()),
            y_stride: 2,
            uv_stride: 0,
            matrix_coefficients: 2,
            full_range: false,
        };
        let RasterSamples::U16(mono) = picture_to_rgb(&pic_mono10, None).unwrap() else {
            panic!("expected U16");
        };
        assert_eq!(mono, vec![0, 0, 0, 1023, 1023, 1023]);

        // 10-bit 4:4:4 Identity (GBR -> RGB).
        let pic_gbr10 = Picture {
            width: 1,
            height: 1,
            bit_depth: 10,
            subsampling_x: false,
            subsampling_y: false,
            monochrome: false,
            y: Samples::High(vec![500]), // G
            u: Samples::High(vec![100]), // B
            v: Samples::High(vec![900]), // R
            y_stride: 1,
            uv_stride: 1,
            matrix_coefficients: 0,
            full_range: true,
        };
        let RasterSamples::U16(gbr) = picture_to_rgb(&pic_gbr10, None).unwrap() else {
            panic!("expected U16");
        };
        assert_eq!(gbr, vec![900, 500, 100]);

        // 10-bit limited-range alpha scaling.
        let RasterSamples::U16(a10) = picture_to_alpha(&pic_mono10, false) else {
            panic!("expected U16 alpha");
        };
        assert_eq!(a10, vec![0, 1023]);
    }
}
