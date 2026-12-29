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
//! - **Decode**: clean-room, pure-Rust, zero-dependency in-house AV1 OBU decoder (`av1_dec`,
//!   AV1 v1.0.0-errata1; 8/10/12-bit, `4:0:0`/`4:2:0`/`4:2:2`/`4:4:4`, intra & inter), converting YUV
//!   (Identity/GBR, BT.709, BT.601, BT.2020 NCL, FCC, SMPTE 240M, YCgCo; full & limited range)
//!   and composing `auxl` alpha items/tracks (straight or premultiplied via `prem`), plus
//!   uncompressed ISO/IEC 23001-17 `unci` items (8/16-bit `Gray`/`GrayAlpha`/`Rgb`/`Rgba`).
//! - **Encode**: clean-room, pure-Rust, zero-dependency in-house AV1 all-intra OBU encoder
//!   (`av1_enc`, AV1 v1.0.0-errata1) and direct ISOBMFF muxer (AVIF v1.1.0, `wasm32`-clean)
//!   for still AVIF and all-intra `avis`/`msf1` sequences with optional alpha track and
//!   shared-offset `meta`/`pitm` primary item.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, Cicp, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, Orientation, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier,
    TransferFn,
};
use libimg_io::isobmff::{
    self, ColrBox, IsobmffMeta as AvifMeta, ItemProperty, NclxColor,
    add_entry_count as add_ifd_entries, next_box,
};
use libimg_io::{CycleGuard, SafeCursor};

use crate::exif::{copy_exif_bounded, prepare_exif_for_encode, unwrap_heif_exif};
use crate::gainmap::{
    AVIF_GAIN_MAP_AUX_URN, GainMap, GainMapImageFormat, GainMapKind, parse_iso_21496_1,
    xmp_indicates_gain_map,
};
use crate::preflight::{self, has_avis_brand, is_avif_brand};
use crate::sequence::{ImageFrame, ImageSequence, LoopCount, validate_encode_sequence};
use crate::{ContainerKind, DecodedImage};

mod av1_common;
mod av1_dec;
mod av1_enc;
mod av1_tables;
mod avis;
mod encode;
mod meta;
mod unci;

use av1_dec::{Decoder, Picture, read_av1c};

use avis::{
    AVIS_TIMESCALE_MS, ISOBMFF_IDENTITY_MATRIX, MAX_ZERO_DURATION_ELST_LOOPS, decode_avis_tracks,
    is_indefinite_bmff_duration, parse_moov_box,
};
pub(crate) use encode::encode_avif_frames_with_budget;
#[cfg(not(target_arch = "wasm32"))]
pub use encode::{
    AvifBandExecutor, AvifBandSlot, AvifBandTask, AvifEncodeExec, AvifTileGrid,
    encode_avif_with_bands, encode_avif_with_simd,
};
pub use encode::{
    encode_avif, encode_avif_frames, encode_avif_frames_with_options, encode_avif_with_budget,
    encode_avif_with_gain_map, encode_avif_with_options,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use encode::{encode_avif_frames_with_bands, encode_avif_with_xmp_and_budget};
#[cfg(test)]
use meta::parse_avif_container;
use meta::{
    avif_item_byte_len, extract_avif_exif, extract_avif_gain_map, find_alpha_item,
    parse_avif_container_parts, read_item_data, resolve_item_props,
};
use unci::{
    check_table_remaining, compose_raster_with_alpha, decode_unci_alpha, decode_unci_primary,
    decode_unci_rgb,
};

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
    active: HashSet<u64>,
    tile_steps: u64,
    simd: bool,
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
/// Outputs `RGB8`/`RGBA8` for 8-bit AV1 streams, interleaved `U16` (`BitDepth` 10 or 12, values
/// `0..=1023` or `0..=4095`) `Rgb`/`Rgba` for 10/12-bit AV1 streams, and interleaved 8- or 16-bit
/// `Gray`/`GrayAlpha`/`Rgb`/`Rgba` for `unci` items. When an `avis` container has no `meta`/`pitm`
/// primary item, frame 0 of its `moov`/`trak` sequence is decoded.
pub fn decode_avif(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_avif_preflighted(src, budget, &report, false)
}

pub(crate) fn decode_avif_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    validate_avif_preflight(src, report)?;
    let container = parse_avif_container_parts(src, budget)?;
    if let Some(ref meta) = container.meta
        && let Some(pitm_id) = meta.primary_item_id
    {
        return decode_avif_primary(
            src,
            meta,
            pitm_id,
            report.frames.max(1),
            budget,
            simd_enabled,
        );
    }
    if let Some((moov_body, moov_off)) = container.moov {
        let moov = parse_moov_box(moov_body, moov_off, src.len() as u64, budget)?;
        let mut seq = decode_avis_tracks(src, &moov, budget, Some(1), simd_enabled)?;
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
    decode_avif_frames_with_simd(src, budget, false)
}

pub(crate) fn decode_avif_frames_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<ImageSequence> {
    decode_avif_frames_impl(
        src,
        budget,
        simd_enabled,
        #[cfg(not(target_arch = "wasm32"))]
        None,
    )
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_avif_frames_with_bands(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &crate::sequence::SequenceBandExecutor<'_>)>,
) -> ImgResult<ImageSequence> {
    decode_avif_frames_impl(src, budget, simd_enabled, parallel)
}

fn decode_avif_frames_impl(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    #[cfg(not(target_arch = "wasm32"))] parallel: Option<(
        usize,
        &crate::sequence::SequenceBandExecutor<'_>,
    )>,
) -> ImgResult<ImageSequence> {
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
            #[cfg(not(target_arch = "wasm32"))]
            {
                return avis::decode_avis_tracks_with_bands(
                    src,
                    &moov,
                    budget,
                    None,
                    simd_enabled,
                    parallel,
                );
            }
            #[cfg(target_arch = "wasm32")]
            {
                return decode_avis_tracks(src, &moov, budget, None, simd_enabled);
            }
        }
    }
    if let Some(ref meta) = container.meta
        && let Some(pitm_id) = meta.primary_item_id
    {
        let img = decode_avif_primary(src, meta, pitm_id, 1, budget, simd_enabled)?;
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
    simd_enabled: bool,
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

    #[cfg(feature = "simd")]
    let simd = simd_enabled && libimg_simd::has_hw_av1();
    #[cfg(not(feature = "simd"))]
    let simd = {
        let _ = simd_enabled;
        false
    };
    let mut ctx = DecodeCtx {
        src,
        meta,
        active: HashSet::new(),
        tile_steps: 0,
        simd,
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
/// (AV1 bitstream spec §5.5.1) so oversized frames are rejected before `av1_dec` allocates.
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

fn decode_av01_picture(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    channels: u64,
    budget: &ResourceBudget,
    simd: bool,
) -> ImgResult<Picture> {
    let src_len = src.len() as u64;
    let payload = read_item_data(src, meta, item_id, budget)?;
    let mut high_bd = props.max_pixi_bits.is_some_and(|b| b > 8);
    let mut saw_seq = false;
    if let Some(av1c) = props.av1c {
        let cfg = read_av1c(av1c)?;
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
        Some(av1c) => Decoder::from_av1c(av1c, budget)?,
        None => Decoder::new(),
    };
    decoder.set_simd(simd);
    let mut pics = decoder.decode(&payload, budget, false)?;
    if pics.is_empty() {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} decoded zero AV1 frames"),
            None,
        ));
    }
    let pic = pics.swap_remove(0);
    if !matches!(pic.bit_depth, 8 | 10 | 12) {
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

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use encode::encode_av1_gain_map_item;

/// Decode a raw AV1 (`av01`) gain-map item payload (with optional `av1C` and
/// expected `ispe` dimensions) into a `Gray` or `Rgb` (`U8`/`U16`) [`DecodedImage`]
/// under `budget`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_av1_gain_map_item(
    payload: &[u8],
    av1c: Option<&[u8]>,
    expected_w: Option<u32>,
    expected_h: Option<u32>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    budget.validate()?;
    if payload.is_empty() {
        return Err(ImgError::malformed(
            "empty AVIF gain-map AV1 item payload",
            None,
        ));
    }
    let src_len = payload.len() as u64;
    budget.check_chunk_bytes(src_len)?;
    let mut high_bd = false;
    let mut mono_hint = false;
    let mut saw_seq = false;
    if let Some(cfg_bytes) = av1c {
        let cfg = read_av1c(cfg_bytes)?;
        if cfg.bit_depth > 8 {
            high_bd = true;
        }
        mono_hint = cfg_bytes.len() >= 3 && (cfg_bytes[2] & 0x10) != 0;
        let bpp = (if mono_hint { 1u64 } else { 3u64 }) * if high_bd { 2 } else { 1 };
        if !cfg.config_obus.is_empty() {
            saw_seq |= precheck_av1_obus(cfg.config_obus, bpp, src_len, budget)?.is_some();
        }
    }
    let bpp = (if mono_hint { 1u64 } else { 3u64 }) * if high_bd { 2 } else { 1 };
    if let (Some(iw), Some(ih)) = (expected_w, expected_h) {
        let px = budget.check_dimensions(iw, ih)?;
        let est = px
            .checked_mul(if high_bd { 2 } else { 1 })
            .ok_or_else(|| ImgError::overflow("avif_gm_ispe_bytes", Some(px), None))?;
        budget.check_alloc_bytes(est)?;
        check_ratio(budget, src_len, est)?;
    }
    saw_seq |= precheck_av1_obus(payload, bpp, src_len, budget)?.is_some();
    if !saw_seq {
        return Err(ImgError::malformed(
            "AVIF gain-map item contains no AV1 sequence header OBU",
            None,
        ));
    }
    let mut decoder = match av1c {
        Some(cfg_bytes) => Decoder::from_av1c(cfg_bytes, budget)?,
        None => Decoder::new(),
    };
    let mut pics = decoder.decode(payload, budget, false)?;
    if pics.is_empty() {
        return Err(ImgError::malformed(
            "AVIF gain-map item decoded zero AV1 frames",
            None,
        ));
    }
    let pic = pics.swap_remove(0);
    if !matches!(pic.bit_depth, 8 | 10 | 12) {
        return Err(ImgError::unsupported(
            format!("unsupported AV1 gain-map bit depth {}", pic.bit_depth),
            None,
        ));
    }
    let pw = u32::try_from(pic.width)
        .map_err(|_| ImgError::overflow("avif_gm_width", Some(pic.width as u64), None))?;
    let ph = u32::try_from(pic.height)
        .map_err(|_| ImgError::overflow("avif_gm_height", Some(pic.height as u64), None))?;
    if pw == 0 || ph == 0 {
        return Err(ImgError::malformed(
            "AV1 gain-map decoded zero-sized frame",
            None,
        ));
    }
    if let (Some(iw), Some(ih)) = (expected_w, expected_h)
        && (iw != pw || ih != ph)
    {
        return Err(ImgError::malformed(
            format!("AVIF gain-map ispe {iw}x{ih} mismatches decoded AV1 frame {pw}x{ph}"),
            None,
        ));
    }
    let px = budget.check_dimensions(pw, ph)?;
    let is_mono = pic.monochrome;
    let bd = pic.bit_depth;
    let channels = if is_mono { 1u64 } else { 3u64 };
    let actual_bpp = channels * if bd > 8 { 2 } else { 1 };
    let est = px
        .checked_mul(actual_bpp)
        .ok_or_else(|| ImgError::overflow("avif_gm_bytes", Some(px), Some(actual_bpp)))?;
    budget.check_alloc_bytes(est)?;
    check_ratio(budget, src_len, est)?;

    let (layout, samples) = if is_mono {
        let full = pic.full_range;
        (ChannelLayout::Gray, picture_to_alpha(&pic, full))
    } else {
        (
            ChannelLayout::Rgb,
            picture_into_rgb_with_simd(pic, None, false)?,
        )
    };
    let (sample_type, bit_depth, data) = match samples {
        RasterSamples::U8(v) => (SampleType::U8, BitDepth::B8, v),
        RasterSamples::U16(v) => {
            let max_in = (1u32 << bd) - 1;
            let byte_len = v
                .len()
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("avif_gm_u16_bytes", None, None))?;
            let peak = (byte_len as u64)
                .checked_mul(2)
                .ok_or_else(|| ImgError::overflow("avif_gm_u16_peak", None, None))?;
            budget.check_alloc_bytes(peak)?;
            let mut out = Vec::new();
            out.try_reserve_exact(byte_len).map_err(|_| {
                ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    budget.max_live_bytes,
                    byte_len as u64,
                )
            })?;
            for s in v {
                let scaled = ((u32::from(s).min(max_in) * 65_535 + max_in / 2) / max_in) as u16;
                out.extend_from_slice(&scaled.to_ne_bytes());
            }
            (SampleType::U16, BitDepth::B16, out)
        }
    };
    let fmt = PixelFormat::new(layout, sample_type, bit_depth, false)?;
    let mut spec = ImageSpec::new(pw, ph, fmt)?;
    spec.color.transfer = TransferFn::Linear;
    spec.color.alpha = AlphaMode::Opaque;
    DecodedImage::new(spec, DecodeCapabilities::default(), data)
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
    active: &mut HashSet<u64>,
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
    if !active.insert(u64::from(item_id)) {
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
                let pic = decode_av01_picture(src, meta, item_id, &props, 3, budget, ctx.simd)?;
                let (width, height, bit_depth) =
                    (pic.width as u32, pic.height as u32, pic.bit_depth);
                let samples = picture_into_rgb_with_simd(pic, effective_nclx, ctx.simd)?;
                DecodedRgb {
                    width,
                    height,
                    bit_depth,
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
    ctx.active.remove(&u64::from(item_id));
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
                let pic = decode_av01_picture(src, meta, item_id, &props, 1, budget, ctx.simd)?;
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
    ctx.active.remove(&u64::from(item_id));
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

#[cfg(test)]
fn picture_to_rgb(pic: &Picture, nclx: Option<NclxColor>) -> ImgResult<RasterSamples> {
    picture_to_rgb_with_simd(pic, nclx, false)
}

fn picture_into_rgb_with_simd(
    mut pic: Picture,
    nclx: Option<NclxColor>,
    simd: bool,
) -> ImgResult<RasterSamples> {
    #[cfg(not(feature = "simd"))]
    let _ = simd;
    let w = pic.width;
    let h = pic.height;
    let y_stride = pic.y_stride;
    let packed_pw = pic.packed_pw;
    let can_inplace = if packed_pw != 0 {
        !pic.subsampling_x && !pic.subsampling_y && w <= packed_pw && y_stride == packed_pw * 3
    } else {
        // For every `k < row`, `k * y_stride + w <= row * 3 * w - 2 * w`, so writing
        // `dst[row * 3 * w..]` bottom-to-top never clobbers any earlier source row.
        y_stride <= w.saturating_mul(3)
    };
    if pic.bit_depth == 8 && !pic.monochrome && w > 0 && h > 0 && can_inplace {
        let mc = match nclx {
            Some(n) if n.matrix != 2 && n.matrix <= 255 => n.matrix as u8,
            _ => pic.matrix_coefficients,
        };
        let full_range = nclx.map_or(pic.full_range, |n| n.full_range);
        if let YuvMatrix::KrKb { kr, kb } = select_yuv_matrix(mc)
            && matches!(
                (&pic.y, &pic.u, &pic.v),
                (
                    av1_dec::Samples::Eight(_),
                    av1_dec::Samples::Eight(_),
                    av1_dec::Samples::Eight(_),
                )
            )
        {
            let (y_off, y_scale, c_mid, c_scale) = if full_range {
                (0.0f32, 1.0 / 255.0, 128.0f32, 1.0 / 255.0)
            } else {
                (16.0f32, 1.0 / 219.0, 128.0f32, 1.0 / 224.0)
            };
            let kg = 1.0 - kr - kb;
            let k_rcr = 2.0 * (1.0 - kr);
            let k_bcb = 2.0 * (1.0 - kb);
            let k_gcb = 2.0 * kb * (1.0 - kb) / kg;
            let k_gcr = 2.0 * kr * (1.0 - kr) / kg;
            let (sx, sy) = (
                usize::from(pic.subsampling_x),
                usize::from(pic.subsampling_y),
            );
            let uv_w = (w + sx) >> sx;
            let uv_stride = pic.uv_stride;
            let (
                av1_dec::Samples::Eight(mut buf),
                av1_dec::Samples::Eight(up),
                av1_dec::Samples::Eight(vp),
            ) = (
                core::mem::replace(&mut pic.y, av1_dec::Samples::Eight(Vec::new())),
                &pic.u,
                &pic.v,
            )
            else {
                unreachable!();
            };
            let need = w * h * 3;
            let scratch_len = if packed_pw != 0 { w * 3 } else { w };
            if packed_pw == 0 && buf.len() < need {
                buf.reserve_exact(need - buf.len());
                buf.resize(need, 0);
            }
            let mut stack_row = [0u8; 4096];
            let mut heap_row = if scratch_len > stack_row.len() {
                vec![0u8; scratch_len]
            } else {
                Vec::new()
            };
            let scratch = if scratch_len > stack_row.len() {
                &mut heap_row[..scratch_len]
            } else {
                &mut stack_row[..scratch_len]
            };
            type RowConv<'a> = &'a mut dyn FnMut(&[u8], &[u8], &[u8], &mut [[u8; 3]]);
            let mut run_rows = |conv: RowConv<'_>| {
                if packed_pw != 0 {
                    // Row-interleaved 4:4:4 `[Y | U | V]` per row (`3 * w <= 3 * packed_pw`):
                    // convert top-to-bottom with zero allocation; once `dst_end <= src`,
                    // write directly into the compacted prefix with no scratch copy.
                    let row_rgb = w * 3;
                    for row in 0..h {
                        let src = row * y_stride;
                        let dst_start = row * row_rgb;
                        let dst_end = dst_start + row_rgb;
                        if dst_end <= src {
                            let (head, tail) = buf.split_at_mut(src);
                            let dst = head[dst_start..dst_end].as_chunks_mut::<3>().0;
                            conv(
                                &tail[..w],
                                &tail[packed_pw..packed_pw + w],
                                &tail[2 * packed_pw..2 * packed_pw + w],
                                dst,
                            );
                        } else {
                            let s = &buf[src..src + y_stride];
                            conv(
                                &s[..w],
                                &s[packed_pw..packed_pw + w],
                                &s[2 * packed_pw..2 * packed_pw + w],
                                scratch.as_chunks_mut::<3>().0,
                            );
                            buf[dst_start..dst_end].copy_from_slice(scratch);
                        }
                    }
                    return;
                }
                for row in (0..h).rev() {
                    let src_start = row * y_stride;
                    let src_end = src_start + w;
                    let dst_start = row * w * 3;
                    let uv_base = (row >> sy) * uv_stride;
                    let u_row = &up[uv_base..uv_base + uv_w];
                    let v_row = &vp[uv_base..uv_base + uv_w];
                    if src_end <= dst_start {
                        let (head, tail) = buf.split_at_mut(dst_start);
                        let y_row = &head[src_start..src_end];
                        let dst = tail[..w * 3].as_chunks_mut::<3>().0;
                        conv(y_row, u_row, v_row, dst);
                    } else {
                        scratch.copy_from_slice(&buf[src_start..src_end]);
                        let dst = buf[dst_start..dst_start + w * 3].as_chunks_mut::<3>().0;
                        conv(scratch, u_row, v_row, dst);
                    }
                }
            };
            #[cfg(feature = "simd")]
            if simd {
                let params = libimg_simd::Av1Yuv8Params {
                    y_off,
                    y_scale,
                    c_mid,
                    c_scale,
                    k_rcr,
                    k_bcb,
                    k_gcb,
                    k_gcr,
                };
                let sx1 = sx == 1;
                run_rows(&mut |yr, ur, vr, dst| {
                    libimg_simd::av1_yuv8_to_rgb_row(yr, ur, vr, dst, sx1, &params);
                });
                buf.truncate(need);
                return Ok(RasterSamples::U8(buf));
            }
            let luts = Yuv8Luts::new(
                (y_off, y_scale, c_mid, c_scale),
                (k_rcr, k_bcb, k_gcb, k_gcr),
            );
            let sx1 = sx == 1;
            run_rows(&mut |yr, ur, vr, dst| {
                luts.convert_row(yr, ur, vr, dst, sx1, uv_w);
            });
            buf.truncate(need);
            return Ok(RasterSamples::U8(buf));
        }
    }
    picture_to_rgb_with_simd(&pic, nclx, simd)
}

struct Yuv8Luts {
    y: [f32; 256],
    r_cr: [f32; 256],
    b_cb: [f32; 256],
    g_cb: [f32; 256],
    g_cr: [f32; 256],
    #[cfg(not(target_arch = "wasm32"))]
    range: (f32, f32, f32, f32),
    #[cfg(not(target_arch = "wasm32"))]
    k: (f32, f32, f32, f32),
}

impl Yuv8Luts {
    fn new(range: (f32, f32, f32, f32), k: (f32, f32, f32, f32)) -> Self {
        let (y_off, y_scale, c_mid, c_scale) = range;
        let (k_rcr, k_bcb, k_gcb, k_gcr) = k;
        let mut s = Self {
            y: [0.0; 256],
            r_cr: [0.0; 256],
            b_cb: [0.0; 256],
            g_cb: [0.0; 256],
            g_cr: [0.0; 256],
            #[cfg(not(target_arch = "wasm32"))]
            range,
            #[cfg(not(target_arch = "wasm32"))]
            k,
        };
        for i in 0..256 {
            let fi = i as f32;
            let c = (fi - c_mid) * c_scale;
            s.y[i] = (fi - y_off) * y_scale;
            s.r_cr[i] = k_rcr * c;
            s.b_cb[i] = k_bcb * c;
            s.g_cb[i] = k_gcb * c;
            s.g_cr[i] = k_gcr * c;
        }
        s
    }

    // Bit-exact `(v.clamp(0.0, 1.0) * 255.0).round() as u8` without `libm::roundf`
    // or `f64` widening: `s >= 0.5` maps `NaN`, negatives, and `0.5 - 1 ULP`
    // (`0x3effffff`, the sole `f32` where `trunc(s + 0.5) != round(s)`) to `0.0`.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn to_u8(v: f32) -> u8 {
        let s = v * 255.0;
        let s = if s >= 0.5 { s } else { 0.0 };
        let s = if s < 255.0 { s } else { 255.0 };
        (s + 0.5) as u8
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline(never)]
    fn convert_444_64_bt601_pc(
        y: &[u8; 64],
        u: &[u8; 64],
        v: &[u8; 64],
        out: &mut [u32; 64],
    ) -> bool {
        // Pure-i16 BT.601 full-range fast path (avoids SSE2 i32 multiply
        // emulation). Exhaustively verified bit-exact against `to_u8` across
        // all 256^3 (y, u, v) triples: R has 0 misses, B differs only at
        // `u == 3`, and all 27 G boundary (u, v) pairs satisfy
        // `((g_hi + 1) & 0xFF) < 2` (recomputed with exact Q23 below, falling
        // back to f32 only for `u == 3` or `(u, v) == (78, 178)`).
        #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
        fn mulhi(a: i16, b: i16) -> i16 {
            ((i32::from(a) * i32::from(b)) >> 16) as i16
        }
        let mut r_buf = [0u8; 64];
        let mut g_buf = [0u8; 64];
        let mut b_buf = [0u8; 64];
        let mut e_buf = [0u8; 64];
        for i in 0..64 {
            let yi = i16::from(y[i]);
            let du = i16::from(u[i]) - 128;
            let dv = i16::from(v[i]) - 128;
            let du2 = du + du;
            let dv2 = dv + dv;
            let yi2 = yi + yi + 1;
            let rv = (yi2 + dv2 + mulhi(dv2, 26_345)) >> 1;
            let bv = (yi2 + du2 + du2 + mulhi(du2, -14_942)) >> 1;
            let g_lo = (46 * dv - 25 * du) >> 8;
            let g_hi = 128 - 88 * du + 73 * dv + g_lo;
            let gv = yi - dv + (g_hi >> 8);
            e_buf[i] = u8::from(((g_hi + 1) & 0xFF) < 2) | u8::from(du == -125);
            r_buf[i] = rv.clamp(0, 255) as u8;
            g_buf[i] = gv.clamp(0, 255) as u8;
            b_buf[i] = bv.clamp(0, 255) as u8;
        }
        let (ec, _) = e_buf.as_chunks::<8>();
        for (ci, &chunk) in ec.iter().enumerate() {
            let mut m = u64::from_le_bytes(chunk);
            while m != 0 {
                let lane = (m.trailing_zeros() >> 3) as usize;
                m &= !(0xFFu64 << (lane * 8));
                let i = ci * 8 + lane;
                let ui = u[i];
                let vi = v[i];
                if ui == 3 || (ui == 78 && vi == 178) {
                    return false;
                }
                let du = i32::from(ui) - 128;
                let dv = i32::from(vi) - 128;
                let go = (-du * 2_886_824 - dv * 5_990_610 + (1 << 22)) >> 23;
                g_buf[i] = (i32::from(y[i]) + go).clamp(0, 255) as u8;
            }
        }
        for i in 0..64 {
            out[i] = u32::from(r_buf[i]) | (u32::from(g_buf[i]) << 8) | (u32::from(b_buf[i]) << 16);
        }
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline(never)]
    fn convert_444_64_rgbx(
        y: &[u8; 64],
        u: &[u8; 64],
        v: &[u8; 64],
        range: (f32, f32, f32, f32),
        k: (f32, f32, f32, f32),
        out: &mut [u32; 64],
    ) {
        let (y_off, y_scale, c_mid, c_scale) = range;
        let (k_rcr, k_bcb, k_gcb, k_gcr) = k;
        for i in 0..64 {
            let yn = (f32::from(y[i]) - y_off) * y_scale;
            let cb = (f32::from(u[i]) - c_mid) * c_scale;
            let cr = (f32::from(v[i]) - c_mid) * c_scale;
            let r = u32::from(Self::to_u8(yn + k_rcr * cr));
            let g = u32::from(Self::to_u8(yn - k_gcb * cb - k_gcr * cr));
            let b = u32::from(Self::to_u8(yn + k_bcb * cb));
            out[i] = r | (g << 8) | (b << 16);
        }
    }

    fn convert_row(
        &self,
        y_row: &[u8],
        u_row: &[u8],
        v_row: &[u8],
        dst: &mut [[u8; 3]],
        sx1: bool,
        uv_w: usize,
    ) {
        if sx1 {
            let (y_pairs, y_tail) = y_row.as_chunks::<2>();
            let (d_pairs, d_tail) = dst.as_chunks_mut::<2>();
            for (((dp, &[y0, y1]), &u), &v) in d_pairs.iter_mut().zip(y_pairs).zip(u_row).zip(v_row)
            {
                let r_cr = self.r_cr[usize::from(v)];
                let b_cb = self.b_cb[usize::from(u)];
                let g_cb = self.g_cb[usize::from(u)];
                let g_cr = self.g_cr[usize::from(v)];
                let yn0 = self.y[usize::from(y0)];
                let yn1 = self.y[usize::from(y1)];
                dp[0] = [
                    Self::to_u8(yn0 + r_cr),
                    Self::to_u8(yn0 - g_cb - g_cr),
                    Self::to_u8(yn0 + b_cb),
                ];
                dp[1] = [
                    Self::to_u8(yn1 + r_cr),
                    Self::to_u8(yn1 - g_cb - g_cr),
                    Self::to_u8(yn1 + b_cb),
                ];
            }
            if let (Some(dp), Some(&y0)) = (d_tail.first_mut(), y_tail.first()) {
                let u = usize::from(u_row[uv_w - 1]);
                let v = usize::from(v_row[uv_w - 1]);
                let yn0 = self.y[usize::from(y0)];
                *dp = [
                    Self::to_u8(yn0 + self.r_cr[v]),
                    Self::to_u8(yn0 - self.g_cb[u] - self.g_cr[v]),
                    Self::to_u8(yn0 + self.b_cb[u]),
                ];
            }
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            let (dst, y_row, u_row, v_row) = {
                let n = dst.len().min(y_row.len()).min(u_row.len()).min(v_row.len());
                let (dc, dr) = dst[..n].as_chunks_mut::<64>();
                let (yc, yr) = y_row[..n].as_chunks::<64>();
                let (uc, ur) = u_row[..n].as_chunks::<64>();
                let (vc, vr) = v_row[..n].as_chunks::<64>();
                const KR: f32 = 0.299;
                const KB: f32 = 0.114;
                const KG: f32 = 1.0 - KR - KB;
                const INV: f32 = 1.0 / 255.0;
                let is_bt601_pc = self.range.0 == 0.0
                    && self.range.2 == 128.0
                    && self.range.1.to_bits() == INV.to_bits()
                    && self.range.3.to_bits() == INV.to_bits()
                    && self.k.0.to_bits() == (2.0 * (1.0 - KR)).to_bits()
                    && self.k.1.to_bits() == (2.0 * (1.0 - KB)).to_bits()
                    && self.k.2.to_bits() == (2.0 * KB * (1.0 - KB) / KG).to_bits()
                    && self.k.3.to_bits() == (2.0 * KR * (1.0 - KR) / KG).to_bits();
                let mut rgbx = [0u32; 64];
                for (((d64, y64), u64s), v64) in dc.iter_mut().zip(yc).zip(uc).zip(vc) {
                    if !is_bt601_pc || !Self::convert_444_64_bt601_pc(y64, u64s, v64, &mut rgbx) {
                        Self::convert_444_64_rgbx(y64, u64s, v64, self.range, self.k, &mut rgbx);
                    }
                    let flat = d64.as_flattened_mut();
                    for i in 0..31 {
                        let p = u64::from(rgbx[2 * i]) | (u64::from(rgbx[2 * i + 1]) << 24);
                        flat[i * 6..i * 6 + 8].copy_from_slice(&p.to_le_bytes());
                    }
                    let p = u64::from(rgbx[62]) | (u64::from(rgbx[63]) << 24);
                    flat[186..192].copy_from_slice(&p.to_le_bytes()[..6]);
                }
                (dr, yr, ur, vr)
            };
            for (((dp, &y0), &u), &v) in dst.iter_mut().zip(y_row).zip(u_row).zip(v_row) {
                let yn0 = self.y[usize::from(y0)];
                let ui = usize::from(u);
                let vi = usize::from(v);
                *dp = [
                    Self::to_u8(yn0 + self.r_cr[vi]),
                    Self::to_u8(yn0 - self.g_cb[ui] - self.g_cr[vi]),
                    Self::to_u8(yn0 + self.b_cb[ui]),
                ];
            }
        }
    }
}

fn picture_to_rgb_with_simd(
    pic: &Picture,
    nclx: Option<NclxColor>,
    simd: bool,
) -> ImgResult<RasterSamples> {
    #[cfg(not(feature = "simd"))]
    let _ = simd;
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
        let (ur, vr) = if pic.packed_pw != 0 {
            (
                f32::from(pic.y.get(pic.packed_pw + ci)),
                f32::from(pic.y.get(2 * pic.packed_pw + ci)),
            )
        } else {
            (f32::from(pic.u.get(ci)), f32::from(pic.v.get(ci)))
        };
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
        if !pic.monochrome
            && let YuvMatrix::KrKb { kr, kb } = matrix
            && let (
                av1_dec::Samples::Eight(yp),
                av1_dec::Samples::Eight(up_raw),
                av1_dec::Samples::Eight(vp_raw),
            ) = (&pic.y, &pic.u, &pic.v)
        {
            let (up, vp): (&[u8], &[u8]) = if pic.packed_pw != 0 {
                (&yp[pic.packed_pw..], &yp[2 * pic.packed_pw..])
            } else {
                (up_raw.as_slice(), vp_raw.as_slice())
            };
            let kg = 1.0 - kr - kb;
            let k_rcr = 2.0 * (1.0 - kr);
            let k_bcb = 2.0 * (1.0 - kb);
            let k_gcb = 2.0 * kb * (1.0 - kb) / kg;
            let k_gcr = 2.0 * kr * (1.0 - kr) / kg;
            #[cfg(feature = "simd")]
            if simd {
                let params = libimg_simd::Av1Yuv8Params {
                    y_off,
                    y_scale,
                    c_mid,
                    c_scale,
                    k_rcr,
                    k_bcb,
                    k_gcb,
                    k_gcr,
                };
                let mut out = vec![0u8; w * h * 3];
                let out_px = out.as_chunks_mut::<3>().0;
                let uv_w = (w + sx) >> sx;
                let sx1 = sx == 1;
                for row in 0..h {
                    let y_row = &yp[row * pic.y_stride..row * pic.y_stride + w];
                    let uv_base = (row >> sy) * pic.uv_stride;
                    let u_row = &up[uv_base..uv_base + uv_w];
                    let v_row = &vp[uv_base..uv_base + uv_w];
                    let dst = &mut out_px[row * w..(row + 1) * w];
                    libimg_simd::av1_yuv8_to_rgb_row(y_row, u_row, v_row, dst, sx1, &params);
                }
                return Ok(RasterSamples::U8(out));
            }
            let luts = Yuv8Luts::new(
                (y_off, y_scale, c_mid, c_scale),
                (k_rcr, k_bcb, k_gcb, k_gcr),
            );
            let mut out = vec![0u8; w * h * 3];
            let out_px = out.as_chunks_mut::<3>().0;
            let uv_w = (w + sx) >> sx;
            let sx1 = sx == 1;
            for row in 0..h {
                let y_row = &yp[row * pic.y_stride..row * pic.y_stride + w];
                let uv_base = (row >> sy) * pic.uv_stride;
                let u_row = &up[uv_base..uv_base + uv_w];
                let v_row = &vp[uv_base..uv_base + uv_w];
                let dst = &mut out_px[row * w..(row + 1) * w];
                luts.convert_row(y_row, u_row, v_row, dst, sx1, uv_w);
            }
            return Ok(RasterSamples::U8(out));
        }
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
        #[cfg(feature = "simd")]
        if simd
            && !pic.monochrome
            && let YuvMatrix::KrKb { kr, kb } = matrix
            && let (
                av1_dec::Samples::High(yp),
                av1_dec::Samples::High(up_raw),
                av1_dec::Samples::High(vp_raw),
            ) = (&pic.y, &pic.u, &pic.v)
        {
            let (up, vp): (&[u16], &[u16]) = if pic.packed_pw != 0 {
                (&yp[pic.packed_pw..], &yp[2 * pic.packed_pw..])
            } else {
                (up_raw.as_slice(), vp_raw.as_slice())
            };
            let kg = 1.0 - kr - kb;
            let params = libimg_simd::Av1Yuv8Params {
                y_off,
                y_scale,
                c_mid,
                c_scale,
                k_rcr: 2.0 * (1.0 - kr),
                k_bcb: 2.0 * (1.0 - kb),
                k_gcb: 2.0 * kb * (1.0 - kb) / kg,
                k_gcr: 2.0 * kr * (1.0 - kr) / kg,
            };
            let max_u16 = ((1u32 << bd) - 1) as u16;
            let mut out = vec![0u16; w * h * 3];
            let out_px = out.as_chunks_mut::<3>().0;
            let uv_w = (w + sx) >> sx;
            let sx1 = sx == 1;
            for row in 0..h {
                let y_row = &yp[row * pic.y_stride..row * pic.y_stride + w];
                let uv_base = (row >> sy) * pic.uv_stride;
                let u_row = &up[uv_base..uv_base + uv_w];
                let v_row = &vp[uv_base..uv_base + uv_w];
                let dst = &mut out_px[row * w..(row + 1) * w];
                libimg_simd::av1_yuv16_to_rgb_row(y_row, u_row, v_row, dst, sx1, &params, max_u16);
            }
            return Ok(RasterSamples::U16(out));
        }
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

#[cfg(test)]
mod tests {
    use super::av1_dec::Samples;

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
            packed_pw: 0,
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
            packed_pw: 0,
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
            packed_pw: 0,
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
            packed_pw: 0,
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
