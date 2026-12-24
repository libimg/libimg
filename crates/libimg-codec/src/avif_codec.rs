//! Clean-room AVIF (ISOBMFF + AV1) decoder and encoder.
//!
//! - **Demux**: zero-unsafe ISOBMFF parser covering `ftyp`, `meta`, `pitm`, `idat`, `iinf`/`infe`,
//!   `iloc` (v0/v1/v2, file & `idat` extents), `iprp`/`ipco`/`ipma` (`ispe`, `av1C`, `colr`
//!   `nclx`/`prof`/`rICC`, `auxC`, `pixi`, `irot`, `imir`), `iref` (`dimg`, `auxl`, `prem`),
//!   and `grid` (`ImageGrid`) derived items, with `CycleGuard` + active-stack cycle rejection
//!   (`B7`) and AV1 `OBU_SEQUENCE_HEADER` dimension/budget pre-checks before decoding.
//! - **Decode**: `fabric_av1` (pure Rust, 8/10-bit, `4:2:0`/`4:4:4`/monochrome), converting YUV
//!   (Identity/GBR, BT.709, BT.601, BT.2020 NCL, FCC, SMPTE 240M, YCgCo; full & limited range)
//!   and composing `auxl` alpha items (straight or premultiplied via `prem`).
//! - **Encode**: `ravif` (`default-features = false`, pure Rust `rav1e` + `avif-serialize`,
//!   no `nasm`/`cc`/threading, `wasm32`-clean).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use fabric_av1::{Av1Error, Decoder, Picture, read_av1c};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use libimg_io::{CycleGuard, SafeCursor};
use ravif::{
    AlphaColorMode, BitDepth as RavifBitDepth, ColorModel, Encoder, Img, MatrixCoefficients,
    PixelRange, RGB8, RGBA8,
};

use crate::preflight::{self, is_avif_brand};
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

#[derive(Clone, Copy, Debug)]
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

/// Decode a still AVIF image (including `auxl` alpha and `grid` derived items) under
/// [`ResourceBudget`].
///
/// Outputs `RGB8`/`RGBA8` for 8-bit AV1 streams and interleaved `U16` (`BitDepth` 10, values
/// `0..=1023`) `Rgb`/`Rgba` for 10-bit AV1 streams.
pub fn decode_avif(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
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
            "ISOBMFF container does not advertise an AVIF brand (avif/avis/mif1)",
            Some(0),
        ));
    }

    let meta = parse_avif_container(src, budget)?;
    let primary_id = meta
        .primary_item_id
        .ok_or_else(|| ImgError::malformed("AVIF meta box missing pitm primary item", None))?;

    let mut ctx = DecodeCtx {
        src,
        meta: &meta,
        active: HashSet::new(),
        tile_steps: 0,
    };
    let color = decode_rgb_item(&mut ctx, primary_id, budget, 0, None)?;
    let color_bytes = color.samples.byte_len();

    let alpha_id = find_alpha_item(&meta, primary_id)?;
    let (alpha, is_premultiplied) = if let Some(aid) = alpha_id {
        if aid == primary_id {
            return Err(ImgError::CycleDetected {
                offset: 0,
                step: 1,
                depth: 1,
                limit: Some(u64::from(budget.max_recursion_depth)),
            });
        }
        let alpha_budget = remaining_budget(budget, color_bytes)?;
        ctx.active.clear();
        let a = decode_alpha_item(&mut ctx, aid, &alpha_budget, 0)?;
        if a.width != color.width || a.height != color.height {
            return Err(ImgError::malformed(
                format!(
                    "AVIF alpha item dimensions {}x{} do not match primary {}x{}",
                    a.width, a.height, color.width, color.height
                ),
                None,
            ));
        }
        (Some(a), meta.prem.contains(&(primary_id, aid)))
    } else {
        (None, false)
    };

    let has_alpha = alpha.is_some();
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
    let alpha_mode = if !has_alpha {
        AlphaMode::Opaque
    } else if is_premultiplied {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };
    spec.color = build_color_info(color.nclx, color.icc, alpha_mode);
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    let out_bytes = out_len as u64;
    check_ratio(budget, src.len() as u64, out_bytes)?;
    let peak_live = match (&color.samples, &alpha) {
        (RasterSamples::U8(_), None) => out_bytes,
        (_, alpha_opt) => {
            let alpha_bytes = alpha_opt.as_ref().map_or(0, |a| a.samples.byte_len());
            color_bytes
                .checked_add(alpha_bytes)
                .and_then(|s| s.checked_add(out_bytes))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "avif_compose_peak_bytes",
                        Some(color_bytes),
                        Some(out_bytes),
                    )
                })?
        }
    };
    budget.check_alloc_bytes(peak_live)?;

    let px_count = (color.width as usize) * (color.height as usize);
    let data = match (color.samples, alpha) {
        (RasterSamples::U8(rgb), None) => rgb,
        (RasterSamples::U8(rgb), Some(a)) => {
            let mut out = Vec::with_capacity(out_len);
            match a.samples {
                RasterSamples::U8(ab) => {
                    for i in 0..px_count {
                        out.extend_from_slice(&[rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], ab[i]]);
                    }
                }
                RasterSamples::U16(aw) => {
                    let amax = (1u32 << a.bit_depth) - 1;
                    for i in 0..px_count {
                        let av = ((u32::from(aw[i]) * 255 + amax / 2) / amax) as u8;
                        out.extend_from_slice(&[rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], av]);
                    }
                }
            }
            out
        }
        (RasterSamples::U16(rgb), None) => {
            let mut out = Vec::with_capacity(out_len);
            for v in rgb {
                out.extend_from_slice(&v.to_ne_bytes());
            }
            out
        }
        (RasterSamples::U16(rgb), Some(a)) => {
            let cmax = (1u32 << color.bit_depth) - 1;
            let mut out = Vec::with_capacity(out_len);
            match a.samples {
                RasterSamples::U8(ab) => {
                    for i in 0..px_count {
                        let av = ((u32::from(ab[i]) * cmax + 127) / 255) as u16;
                        for v in [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], av] {
                            out.extend_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
                RasterSamples::U16(aw) => {
                    let amax = (1u32 << a.bit_depth) - 1;
                    for i in 0..px_count {
                        let av = if amax == cmax {
                            aw[i]
                        } else {
                            ((u32::from(aw[i]) * cmax + amax / 2) / amax) as u16
                        };
                        for v in [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], av] {
                            out.extend_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
            }
            out
        }
    };

    let mut caps = DecodeCapabilities {
        seek_tier: if color.tile_grid.is_some() {
            SeekTier::TierATile2D
        } else {
            SeekTier::TierCMinusMultiPass
        },
        tile_shape: color.tile_shape,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: color.bit_depth,
        min_working_set_bytes: out_len as u64,
        ..DecodeCapabilities::default()
    };
    if let Some((cols, rows)) = color.tile_grid {
        caps = caps.with_normalized_tile_grid(cols, rows);
    }
    DecodedImage::new(spec, caps, data)
}

fn build_color_info(
    nclx: Option<NclxColor>,
    icc_profile: Option<Arc<[u8]>>,
    alpha: AlphaMode,
) -> ColorInfo {
    if let Some(n) = nclx
        && let (Ok(cp), Ok(tc)) = (u8::try_from(n.primaries), u8::try_from(n.transfer))
    {
        // Pixels have already been converted to full-range RGB (Identity matrix).
        let cicp = Cicp {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: 0,
            full_range: true,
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

fn parse_avif_container<'a>(src: &'a [u8], budget: &ResourceBudget) -> ImgResult<AvifMeta<'a>> {
    let mut cur = SafeCursor::new(src);
    let mut guard = CycleGuard::from_budget(budget);
    let mut found_meta = None;

    while !cur.is_empty() {
        let bx = next_box(&mut cur, &mut guard)?;
        if &bx.fourcc == b"meta" && found_meta.is_none() {
            let mut meta = AvifMeta::default();
            let res = parse_meta_box(bx.body, bx.body_offset, budget, &mut guard, &mut meta);
            guard.leave();
            res?;
            found_meta = Some(meta);
        } else {
            guard.leave();
        }
    }

    found_meta.ok_or_else(|| ImgError::malformed("AVIF container missing top-level meta box", None))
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
) -> ImgResult<bool> {
    let mut pos = 0usize;
    let mut saw_seq = false;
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
            saw_seq = true;
        }
        pos = end;
    }
    Ok(saw_seq)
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
            saw_seq |= precheck_av1_obus(cfg.config_obus, bpp, src_len, budget)?;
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
    saw_seq |= precheck_av1_obus(&payload, bpp, src_len, budget)?;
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
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "AVIF encoder requires non-zero dimensions",
            None,
        ));
    }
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

    let w = spec.width as usize;
    let h = spec.height as usize;
    let ravif_bd = match opts.bit_depth {
        AvifBitDepth::Eight => RavifBitDepth::Eight,
        AvifBitDepth::Ten => RavifBitDepth::Ten,
    };
    let enc = Encoder::new()
        .with_quality(opts.quality)
        .with_alpha_quality(opts.alpha_quality)
        .with_speed(opts.speed)
        .with_bit_depth(ravif_bd)
        .with_internal_color_model(ColorModel::YCbCr)
        .with_alpha_color_mode(AlphaColorMode::UnassociatedClean)
        .with_num_threads(Some(1));

    let map_err = |e: ravif::Error| ImgError::malformed(format!("AVIF encode failed: {e}"), None);

    match (spec.format.sample_type, spec.format.layout) {
        (SampleType::U8, ChannelLayout::Gray) => {
            let px: Vec<RGB8> = data.iter().map(|&g| RGB8::new(g, g, g)).collect();
            Ok(enc
                .encode_rgb(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            let px: Vec<RGB8> = data
                .chunks_exact(3)
                .map(|p| RGB8::new(p[0], p[1], p[2]))
                .collect();
            Ok(enc
                .encode_rgb(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            let px: Vec<RGBA8> = data
                .chunks_exact(2)
                .map(|p| RGBA8::new(p[0], p[0], p[0], p[1]))
                .collect();
            Ok(enc
                .encode_rgba(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            let px: Vec<RGBA8> = data
                .chunks_exact(4)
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
                    .chunks_exact(2)
                    .map(|b| {
                        let v = u32::from(u16::from_ne_bytes([b[0], b[1]])).min(src_max);
                        ((v * 255 + src_max / 2) / src_max) as u8
                    })
                    .collect();
                let u8_fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false)?;
                let u8_spec = ImageSpec::new(spec.width, spec.height, u8_fmt)?;
                return encode_avif_with_options(&u8_spec, &u8_data, opts);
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
                    for p in data.chunks_exact(2) {
                        let g = to10(p);
                        planes.push([g, g, g]);
                    }
                    None
                }
                ChannelLayout::GrayAlpha => {
                    let mut a_vec = Vec::with_capacity(px_count);
                    for p in data.chunks_exact(4) {
                        let g = to10(&p[0..2]);
                        planes.push([g, g, g]);
                        a_vec.push(to10(&p[2..4]));
                    }
                    Some(a_vec)
                }
                ChannelLayout::Rgb => {
                    for p in data.chunks_exact(6) {
                        let (r, g, b) = (to10(&p[0..2]), to10(&p[2..4]), to10(&p[4..6]));
                        planes.push([g, b, r]);
                    }
                    None
                }
                ChannelLayout::Rgba => {
                    let mut a_vec = Vec::with_capacity(px_count);
                    for p in data.chunks_exact(8) {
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
    }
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
        for px in red.chunks_exact(3) {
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
