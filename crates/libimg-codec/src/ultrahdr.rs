//! Clean-room, zero-`unsafe` ISO/TS 21496-1 UltraHDR gain-map metadata codec,
//! Adobe `hdrgm:` XMP fallback parser/serializer, gain-map computation,
//! JPEG/AVIF/JXL container encode/decode helpers, and linear HDR reconstruction.
//!
//! Gated to `not(target_arch = "wasm32")` so `minimal` and `web_default` WASM
//! bundles remain byte-identical (`+0 B`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
#[cfg(any(feature = "jpeg_encode", feature = "avif", feature = "jxl"))]
use std::sync::Arc;

use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec,
    ImgError, ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};
use serde::{Deserialize, Serialize};

use crate::DecodedImage;
#[cfg(any(feature = "jpeg_encode", feature = "avif", feature = "jxl"))]
use crate::gainmap::GainMapKind;
use crate::gainmap::{
    GainMap, GainMapImageFormat, Iso21496Channel, Iso21496Metadata, parse_iso_21496_1,
};

/// Maximum permitted ISO/TS 21496-1 HDR headroom in `log2` stops (`2^32`).
pub const MAX_GAIN_MAP_HEADROOM_LOG2: f64 = 32.0;
/// Maximum permitted `|gain_map_min|` and `|gain_map_max|` in `log2` stops.
pub const MAX_GAIN_MAP_LOG2_ABS: f64 = 32.0;
/// Minimum permitted gain-map `gamma` exponent.
pub const MIN_GAIN_MAP_GAMMA: f64 = 1e-3;
/// Maximum permitted gain-map `gamma` exponent.
pub const MAX_GAIN_MAP_GAMMA: f64 = 100.0;
/// Maximum permitted linear `base_offset` / `alternate_offset`.
pub const MAX_GAIN_MAP_OFFSET: f64 = 1024.0;
/// Default linear offset (`1 / 64`) per Adobe `hdrgm` 1.0 and UltraHDR v1.
pub const DEFAULT_GAIN_MAP_OFFSET: f32 = 1.0 / 64.0;
/// Maximum permitted `scale_factor` when downsampling in [`compute_gain_map`].
pub const MAX_GAIN_MAP_SCALE_FACTOR: u32 = 64;
/// Maximum XMP packet size accepted by [`parse_hdrgm_xmp`] (16 MiB).
pub const MAX_HDRGM_XMP_BYTES: u64 = 16 * 1024 * 1024;

const HDRGM_NS: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";
const RDF_NS: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const MAX_XML_NODES: usize = 65_536;
const MAX_XML_DEPTH: usize = 64;
const MAX_XML_ATTRS_PER_ELEM: usize = 4_096;
const MAX_XML_NS_BINDINGS: usize = 16_384;
const RATIONAL_DENOM: u32 = 1_000_000;
const SDR_REF_WHITE_NITS: f32 = 203.0;
const PQ_PEAK_NITS: f32 = 10_000.0;
const HLG_REF_PEAK_NITS: f32 = 1_000.0;
#[cfg(feature = "jpeg_encode")]
const JPEG_MAX_SEG_PAYLOAD: usize = 65_533;

/// Per-channel floating-point parameters of a validated ISO/TS 21496-1 or
/// `hdrgm:` gain map.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GainMapChannelParams {
    /// Minimum `log2` gain value (`<= gain_map_max`).
    pub gain_map_min: f32,
    /// Maximum `log2` gain value (`>= gain_map_min`).
    pub gain_map_max: f32,
    /// Encoding gamma exponent (`MIN_GAIN_MAP_GAMMA..=MAX_GAIN_MAP_GAMMA`).
    pub gamma: f32,
    /// Linear offset added to the base rendition (`0.0..=MAX_GAIN_MAP_OFFSET`).
    pub base_offset: f32,
    /// Linear offset subtracted to yield the alternate rendition (`0.0..=MAX_GAIN_MAP_OFFSET`).
    pub alternate_offset: f32,
}

impl Default for GainMapChannelParams {
    fn default() -> Self {
        Self {
            gain_map_min: 0.0,
            gain_map_max: 0.0,
            gamma: 1.0,
            base_offset: DEFAULT_GAIN_MAP_OFFSET,
            alternate_offset: DEFAULT_GAIN_MAP_OFFSET,
        }
    }
}

/// Validated, numerically bounded ISO/TS 21496-1 / UltraHDR gain-map parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GainMapParams {
    /// `true` when the 3 RGB channels carry distinct parameters; `false` when
    /// `channels[0]` is replicated identically across all 3 channels.
    pub is_multichannel: bool,
    /// `true` to apply the gain map in the base image's linear color space;
    /// `false` to apply in the alternate image's linear color space.
    pub use_base_color_space: bool,
    /// `log2` HDR headroom of the base rendition (`0.0` for SDR).
    pub base_hdr_headroom: f32,
    /// `log2` HDR headroom of the alternate rendition (e.g. `2.0` for 4× SDR).
    pub alternate_hdr_headroom: f32,
    /// Per-channel parameters (for single-channel maps, `channels[0]` is used).
    pub channels: [GainMapChannelParams; 3],
    /// `true` only for Adobe `hdrgm:` XMP packets with `BaseRenditionIsHDR="True"`,
    /// where stored `log_boost` is positive `log2(HDR / SDR)` and must be negated
    /// when mapping from the HDR base toward the SDR alternate.
    pub negate_log_boost: bool,
}

impl GainMapParams {
    /// Construct a single-channel SDR-base (or forward ISO 21496-1) parameter set.
    pub const fn single_channel(
        base_hdr_headroom: f32,
        alternate_hdr_headroom: f32,
        use_base_color_space: bool,
        ch: GainMapChannelParams,
    ) -> Self {
        Self {
            is_multichannel: false,
            use_base_color_space,
            base_hdr_headroom,
            alternate_hdr_headroom,
            channels: [ch, ch, ch],
            negate_log_boost: false,
        }
    }

    /// Construct a 3-channel RGB ISO 21496-1 parameter set.
    pub const fn multichannel(
        base_hdr_headroom: f32,
        alternate_hdr_headroom: f32,
        use_base_color_space: bool,
        channels: [GainMapChannelParams; 3],
    ) -> Self {
        Self {
            is_multichannel: true,
            use_base_color_space,
            base_hdr_headroom,
            alternate_hdr_headroom,
            channels,
            negate_log_boost: false,
        }
    }

    /// Validate all fields against `NaN`/`Inf`, extreme exponents, and inverted ranges.
    pub fn validate(&self) -> ImgResult<()> {
        check_headroom(f64::from(self.base_hdr_headroom), "base_hdr_headroom")?;
        check_headroom(
            f64::from(self.alternate_hdr_headroom),
            "alternate_hdr_headroom",
        )?;
        let count = if self.is_multichannel { 3 } else { 1 };
        for (i, ch) in self.channels.iter().enumerate().take(count) {
            check_channel_f64(
                i,
                f64::from(ch.gain_map_min),
                f64::from(ch.gain_map_max),
                f64::from(ch.gamma),
                f64::from(ch.base_offset),
                f64::from(ch.alternate_offset),
            )?;
        }
        Ok(())
    }

    /// Convert parsed [`Iso21496Metadata`] into strictly bounded [`GainMapParams`].
    pub fn from_iso_21496(meta: &Iso21496Metadata) -> ImgResult<Self> {
        if meta.minimum_version != 0 {
            return Err(ImgError::unsupported(
                format!(
                    "unsupported ISO 21496-1 minimum_version {}",
                    meta.minimum_version
                ),
                None,
            ));
        }
        let expected_ch = if meta.is_multichannel { 3 } else { 1 };
        if meta.channels.len() != expected_ch {
            return Err(ImgError::malformed_bounds(
                "ISO 21496-1 channel count mismatches is_multichannel flag",
                None,
                expected_ch as u64,
                meta.channels.len() as u64,
            ));
        }
        let h_base = urat_to_f64(
            meta.base_hdr_headroom_n,
            meta.base_hdr_headroom_d,
            "base_hdr_headroom",
        )?;
        let h_alt = urat_to_f64(
            meta.alternate_hdr_headroom_n,
            meta.alternate_hdr_headroom_d,
            "alternate_hdr_headroom",
        )?;
        check_headroom(h_base, "base_hdr_headroom")?;
        check_headroom(h_alt, "alternate_hdr_headroom")?;

        let mut out = [GainMapChannelParams::default(); 3];
        for (i, c) in meta.channels.iter().enumerate() {
            let gmin = srat_to_f64(c.gain_map_min_n, c.gain_map_min_d, "gain_map_min")?;
            let gmax = srat_to_f64(c.gain_map_max_n, c.gain_map_max_d, "gain_map_max")?;
            let gamma = urat_to_f64(c.gamma_n, c.gamma_d, "gamma")?;
            let boff = srat_to_f64(c.base_offset_n, c.base_offset_d, "base_offset")?;
            let aoff = srat_to_f64(
                c.alternate_offset_n,
                c.alternate_offset_d,
                "alternate_offset",
            )?;
            check_channel_f64(i, gmin, gmax, gamma, boff, aoff)?;
            out[i] = GainMapChannelParams {
                gain_map_min: gmin as f32,
                gain_map_max: gmax as f32,
                gamma: gamma as f32,
                base_offset: boff as f32,
                alternate_offset: aoff as f32,
            };
        }
        if !meta.is_multichannel {
            out[1] = out[0];
            out[2] = out[0];
        }
        Ok(Self {
            is_multichannel: meta.is_multichannel,
            use_base_color_space: meta.use_base_color_space,
            base_hdr_headroom: h_base as f32,
            alternate_hdr_headroom: h_alt as f32,
            channels: out,
            negate_log_boost: false,
        })
    }

    /// Convert validated [`GainMapParams`] into reduced-rational [`Iso21496Metadata`].
    ///
    /// Rejects `negate_log_boost == true` because ISO/TS 21496-1 requires
    /// forward `gain_map_min <= gain_map_max` encoded directly in the gain map.
    pub fn to_iso_21496(&self) -> ImgResult<Iso21496Metadata> {
        self.validate()?;
        if self.negate_log_boost {
            return Err(ImgError::unsupported(
                "cannot directly serialize hdrgm BaseRenditionIsHDR=True negated gain map as ISO 21496-1 without re-encoding gain-map samples",
                None,
            ));
        }
        let (base_hdr_headroom_n, base_hdr_headroom_d) =
            f64_to_urat(f64::from(self.base_hdr_headroom), "base_hdr_headroom")?;
        let (alternate_hdr_headroom_n, alternate_hdr_headroom_d) = f64_to_urat(
            f64::from(self.alternate_hdr_headroom),
            "alternate_hdr_headroom",
        )?;
        let count = if self.is_multichannel { 3 } else { 1 };
        let mut channels = Vec::with_capacity(count);
        for ch in &self.channels[..count] {
            let (gain_map_min_n, gain_map_min_d) =
                f64_to_srat(f64::from(ch.gain_map_min), "gain_map_min")?;
            let (gain_map_max_n, gain_map_max_d) =
                f64_to_srat(f64::from(ch.gain_map_max), "gain_map_max")?;
            let (gamma_n, gamma_d) = f64_to_urat(f64::from(ch.gamma), "gamma")?;
            let (base_offset_n, base_offset_d) =
                f64_to_srat(f64::from(ch.base_offset), "base_offset")?;
            let (alternate_offset_n, alternate_offset_d) =
                f64_to_srat(f64::from(ch.alternate_offset), "alternate_offset")?;
            channels.push(Iso21496Channel {
                gain_map_min_n,
                gain_map_min_d,
                gain_map_max_n,
                gain_map_max_d,
                gamma_n,
                gamma_d,
                base_offset_n,
                base_offset_d,
                alternate_offset_n,
                alternate_offset_d,
            });
        }
        Ok(Iso21496Metadata {
            minimum_version: 0,
            writer_version: 0,
            is_multichannel: self.is_multichannel,
            use_base_color_space: self.use_base_color_space,
            base_hdr_headroom_n,
            base_hdr_headroom_d,
            alternate_hdr_headroom_n,
            alternate_hdr_headroom_d,
            channels,
        })
    }

    /// Compute the ISO/TS 21496-1 interpolation weight `w in [0, 1]` for a
    /// target display HDR headroom (in `log2` stops).
    pub fn weight_for_headroom(&self, target_headroom_log2: f32) -> ImgResult<f32> {
        self.validate()?;
        check_headroom(f64::from(target_headroom_log2), "target_headroom_log2")?;
        let hb = f64::from(self.base_hdr_headroom);
        let ha = f64::from(self.alternate_hdr_headroom);
        let ht = f64::from(target_headroom_log2);
        let denom = ha - hb;
        if denom.abs() <= 1e-9 {
            return Ok(0.0);
        }
        Ok(((ht - hb) / denom).clamp(0.0, 1.0) as f32)
    }

    #[inline]
    fn channel(&self, c: usize) -> GainMapChannelParams {
        if self.is_multichannel {
            self.channels[c]
        } else {
            self.channels[0]
        }
    }
}

fn check_headroom(v: f64, name: &str) -> ImgResult<()> {
    if !v.is_finite() || !(0.0..=MAX_GAIN_MAP_HEADROOM_LOG2).contains(&v) {
        return Err(ImgError::malformed(
            format!("gain-map {name} must be finite in 0..={MAX_GAIN_MAP_HEADROOM_LOG2}, got {v}"),
            None,
        ));
    }
    Ok(())
}

fn check_channel_f64(
    idx: usize,
    gmin: f64,
    gmax: f64,
    gamma: f64,
    boff: f64,
    aoff: f64,
) -> ImgResult<()> {
    if !gmin.is_finite() || gmin.abs() > MAX_GAIN_MAP_LOG2_ABS {
        return Err(ImgError::malformed(
            format!("gain-map channel {idx} gain_map_min out of bounds: {gmin}"),
            None,
        ));
    }
    if !gmax.is_finite() || gmax.abs() > MAX_GAIN_MAP_LOG2_ABS {
        return Err(ImgError::malformed(
            format!("gain-map channel {idx} gain_map_max out of bounds: {gmax}"),
            None,
        ));
    }
    if gmin > gmax {
        return Err(ImgError::malformed(
            format!("gain-map channel {idx} gain_map_min ({gmin}) > gain_map_max ({gmax})"),
            None,
        ));
    }
    if !gamma.is_finite() || !(MIN_GAIN_MAP_GAMMA..=MAX_GAIN_MAP_GAMMA).contains(&gamma) {
        return Err(ImgError::malformed(
            format!(
                "gain-map channel {idx} gamma must be in {MIN_GAIN_MAP_GAMMA}..={MAX_GAIN_MAP_GAMMA}, got {gamma}"
            ),
            None,
        ));
    }
    if !boff.is_finite() || !(0.0..=MAX_GAIN_MAP_OFFSET).contains(&boff) {
        return Err(ImgError::malformed(
            format!("gain-map channel {idx} base_offset out of bounds: {boff}"),
            None,
        ));
    }
    if !aoff.is_finite() || !(0.0..=MAX_GAIN_MAP_OFFSET).contains(&aoff) {
        return Err(ImgError::malformed(
            format!("gain-map channel {idx} alternate_offset out of bounds: {aoff}"),
            None,
        ));
    }
    Ok(())
}

fn urat_to_f64(n: u32, d: u32, name: &str) -> ImgResult<f64> {
    if d == 0 {
        return Err(ImgError::malformed(
            format!("ISO 21496-1 {name} denominator must be non-zero"),
            None,
        ));
    }
    Ok(f64::from(n) / f64::from(d))
}

fn srat_to_f64(n: i32, d: u32, name: &str) -> ImgResult<f64> {
    if d == 0 {
        return Err(ImgError::malformed(
            format!("ISO 21496-1 {name} denominator must be non-zero"),
            None,
        ));
    }
    Ok(f64::from(n) / f64::from(d))
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn f64_to_urat(v: f64, name: &str) -> ImgResult<(u32, u32)> {
    let scaled = (v * f64::from(RATIONAL_DENOM)).round();
    if !scaled.is_finite() || scaled < 0.0 || scaled > f64::from(u32::MAX) {
        return Err(ImgError::malformed(
            format!("ISO 21496-1 {name} cannot be represented as u32 rational: {v}"),
            None,
        ));
    }
    let n = scaled as u32;
    let g = gcd_u32(n, RATIONAL_DENOM);
    Ok((n / g, RATIONAL_DENOM / g))
}

fn f64_to_srat(v: f64, name: &str) -> ImgResult<(i32, u32)> {
    let scaled = (v * f64::from(RATIONAL_DENOM)).round();
    if !scaled.is_finite() || scaled < f64::from(i32::MIN + 1) || scaled > f64::from(i32::MAX) {
        return Err(ImgError::malformed(
            format!("ISO 21496-1 {name} cannot be represented as i32 rational: {v}"),
            None,
        ));
    }
    let n = scaled as i32;
    let g = gcd_u32(n.unsigned_abs(), RATIONAL_DENOM);
    Ok((n / (g as i32), RATIONAL_DENOM / g))
}

/// Serialize validated [`Iso21496Metadata`] into the ISO/TS 21496-1 version-0
/// binary payload (61 bytes single-channel, 141 bytes multichannel), starting
/// at `minimum_version: u16` (without JPEG APP2 URN or AVIF `tmap` version byte).
pub fn encode_iso_21496_1(meta: &Iso21496Metadata) -> ImgResult<Vec<u8>> {
    let _ = GainMapParams::from_iso_21496(meta)?;
    let mut out = Vec::with_capacity(21 + meta.channels.len() * 40);
    out.extend_from_slice(&meta.minimum_version.to_be_bytes());
    out.extend_from_slice(&meta.writer_version.to_be_bytes());
    let flags = (if meta.is_multichannel { 0x80u8 } else { 0 })
        | (if meta.use_base_color_space { 0x40u8 } else { 0 });
    out.push(flags);
    out.extend_from_slice(&meta.base_hdr_headroom_n.to_be_bytes());
    out.extend_from_slice(&meta.base_hdr_headroom_d.to_be_bytes());
    out.extend_from_slice(&meta.alternate_hdr_headroom_n.to_be_bytes());
    out.extend_from_slice(&meta.alternate_hdr_headroom_d.to_be_bytes());
    for c in &meta.channels {
        out.extend_from_slice(&(c.gain_map_min_n as u32).to_be_bytes());
        out.extend_from_slice(&c.gain_map_min_d.to_be_bytes());
        out.extend_from_slice(&(c.gain_map_max_n as u32).to_be_bytes());
        out.extend_from_slice(&c.gain_map_max_d.to_be_bytes());
        out.extend_from_slice(&c.gamma_n.to_be_bytes());
        out.extend_from_slice(&c.gamma_d.to_be_bytes());
        out.extend_from_slice(&(c.base_offset_n as u32).to_be_bytes());
        out.extend_from_slice(&c.base_offset_d.to_be_bytes());
        out.extend_from_slice(&(c.alternate_offset_n as u32).to_be_bytes());
        out.extend_from_slice(&c.alternate_offset_d.to_be_bytes());
    }
    Ok(out)
}

/// Parsed JPEG XL `jhgm` (version 0) HDR gain-map box view.
#[cfg(feature = "jxl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JxlJhgmBox<'a> {
    /// Raw ISO/TS 21496-1 binary metadata bytes.
    pub iso_21496: &'a [u8],
    /// Optional serialized JXL `ColourEncoding` for the alternate rendition.
    pub color_encoding: &'a [u8],
    /// Optional alternate-rendition ICC profile bytes.
    pub alt_icc: &'a [u8],
    /// Bare `0xFF 0x0A` JPEG XL gain-map codestream.
    pub codestream: &'a [u8],
}

/// Parse and strictly validate a JPEG XL `jhgm` (version 0) box payload under `budget`.
#[cfg(feature = "jxl")]
pub fn parse_jxl_jhgm_box<'a>(
    payload: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<JxlJhgmBox<'a>> {
    budget.validate()?;
    let (b, _) = crate::jxl_codec::parse_jhgm_box(payload, 0, 0, budget)?;
    let meta = parse_iso_21496_1(b.iso_21496)?;
    let _ = GainMapParams::from_iso_21496(&meta)?;
    let _ = crate::preflight::preflight_jxl(b.codestream, true, budget)?;
    Ok(JxlJhgmBox {
        iso_21496: b.iso_21496,
        color_encoding: b.color_encoding,
        alt_icc: b.alt_icc,
        codestream: b.codestream,
    })
}

/// Serialize a JPEG XL `jhgm` (version 0) box payload under `budget`.
#[cfg(feature = "jxl")]
pub fn encode_jxl_jhgm_box(jhgm: JxlJhgmBox<'_>, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    let meta = parse_iso_21496_1(jhgm.iso_21496)?;
    let _ = GainMapParams::from_iso_21496(&meta)?;
    let _ = crate::preflight::preflight_jxl(jhgm.codestream, true, budget)?;
    crate::jxl_codec::encode_jhgm_box(
        jhgm.iso_21496,
        jhgm.color_encoding,
        jhgm.alt_icc,
        jhgm.codestream,
        budget,
    )
}

// ============================================================================
// Bounded, zero-clone Adobe `hdrgm:` 1.0 XMP fallback parser & serializer
// ============================================================================

fn err_preview(s: &str) -> String {
    const MAX_CHARS: usize = 64;
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i == MAX_CHARS {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NsKind {
    Hdrgm,
    Rdf,
    Other,
}

fn classify_ns(uri: &str) -> NsKind {
    if uri == HDRGM_NS {
        NsKind::Hdrgm
    } else if uri == RDF_NS {
        NsKind::Rdf
    } else {
        NsKind::Other
    }
}

fn resolve_ns(prefix: &str, map: &BTreeMap<&str, NsKind>) -> NsKind {
    if let Some(&k) = map.get(prefix) {
        return k;
    }
    match prefix {
        "hdrgm" => NsKind::Hdrgm,
        "rdf" => NsKind::Rdf,
        _ => NsKind::Other,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HdrgmField {
    Version,
    GainMapMin,
    GainMapMax,
    Gamma,
    OffsetSdr,
    OffsetHdr,
    HdrCapacityMin,
    HdrCapacityMax,
    BaseRenditionIsHdr,
}

impl HdrgmField {
    fn from_local(local: &str) -> Option<Self> {
        match local {
            "Version" => Some(Self::Version),
            "GainMapMin" => Some(Self::GainMapMin),
            "GainMapMax" => Some(Self::GainMapMax),
            "Gamma" => Some(Self::Gamma),
            "OffsetSDR" => Some(Self::OffsetSdr),
            "OffsetHDR" => Some(Self::OffsetHdr),
            "HDRCapacityMin" => Some(Self::HdrCapacityMin),
            "HDRCapacityMax" => Some(Self::HdrCapacityMax),
            "BaseRenditionIsHDR" => Some(Self::BaseRenditionIsHdr),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum ChannelVal {
    One(f64),
    Three([f64; 3]),
}

impl ChannelVal {
    fn is_multi(self) -> bool {
        matches!(self, Self::Three(_))
    }

    fn expand(self) -> [f64; 3] {
        match self {
            Self::One(v) => [v, v, v],
            Self::Three(v) => v,
        }
    }
}

#[derive(Default)]
struct HdrgmAccum {
    version: Option<bool>,
    gain_map_min: Option<ChannelVal>,
    gain_map_max: Option<ChannelVal>,
    gamma: Option<ChannelVal>,
    offset_sdr: Option<ChannelVal>,
    offset_hdr: Option<ChannelVal>,
    hdr_cap_min: Option<f64>,
    hdr_cap_max: Option<f64>,
    base_is_hdr: Option<bool>,
}

fn parse_xmp_f64(raw: &str, field: &str) -> ImgResult<f64> {
    let t = raw.trim();
    if t.is_empty() || t.len() > 64 || t.contains('&') {
        return Err(ImgError::malformed(
            format!("invalid hdrgm:{field} float '{}'", err_preview(t)),
            None,
        ));
    }
    let v = t.parse::<f64>().map_err(|_| {
        ImgError::malformed(
            format!("invalid hdrgm:{field} float '{}'", err_preview(t)),
            None,
        )
    })?;
    if !v.is_finite() {
        return Err(ImgError::malformed(
            format!("non-finite hdrgm:{field} float '{}'", err_preview(t)),
            None,
        ));
    }
    Ok(v)
}

impl HdrgmAccum {
    fn set_scalar(&mut self, field: HdrgmField, raw: &str) -> ImgResult<()> {
        let t = raw.trim();
        match field {
            HdrgmField::Version => {
                if t != "1.0" && t != "1" {
                    return Err(ImgError::unsupported(
                        format!("unsupported hdrgm:Version '{}'", err_preview(t)),
                        None,
                    ));
                }
                self.version = Some(true);
            }
            HdrgmField::GainMapMin => {
                self.gain_map_min = Some(ChannelVal::One(parse_xmp_f64(t, "GainMapMin")?));
            }
            HdrgmField::GainMapMax => {
                self.gain_map_max = Some(ChannelVal::One(parse_xmp_f64(t, "GainMapMax")?));
            }
            HdrgmField::Gamma => {
                self.gamma = Some(ChannelVal::One(parse_xmp_f64(t, "Gamma")?));
            }
            HdrgmField::OffsetSdr => {
                self.offset_sdr = Some(ChannelVal::One(parse_xmp_f64(t, "OffsetSDR")?));
            }
            HdrgmField::OffsetHdr => {
                self.offset_hdr = Some(ChannelVal::One(parse_xmp_f64(t, "OffsetHDR")?));
            }
            HdrgmField::HdrCapacityMin => {
                self.hdr_cap_min = Some(parse_xmp_f64(t, "HDRCapacityMin")?);
            }
            HdrgmField::HdrCapacityMax => {
                self.hdr_cap_max = Some(parse_xmp_f64(t, "HDRCapacityMax")?);
            }
            HdrgmField::BaseRenditionIsHdr => {
                if t.eq_ignore_ascii_case("true") {
                    self.base_is_hdr = Some(true);
                } else if t.eq_ignore_ascii_case("false") {
                    self.base_is_hdr = Some(false);
                } else {
                    return Err(ImgError::malformed(
                        format!("invalid hdrgm:BaseRenditionIsHDR '{}'", err_preview(t)),
                        None,
                    ));
                }
            }
        }
        Ok(())
    }

    fn set_seq(&mut self, field: HdrgmField, vals: &[f64]) -> ImgResult<()> {
        let cv = match vals {
            [a] => ChannelVal::One(*a),
            [a, b, c] => ChannelVal::Three([*a, *b, *c]),
            _ => {
                return Err(ImgError::malformed(
                    format!(
                        "hdrgm rdf:Seq must contain 1 or 3 items, got {}",
                        vals.len()
                    ),
                    None,
                ));
            }
        };
        match field {
            HdrgmField::GainMapMin => self.gain_map_min = Some(cv),
            HdrgmField::GainMapMax => self.gain_map_max = Some(cv),
            HdrgmField::Gamma => self.gamma = Some(cv),
            HdrgmField::OffsetSdr => self.offset_sdr = Some(cv),
            HdrgmField::OffsetHdr => self.offset_hdr = Some(cv),
            _ => {
                return Err(ImgError::malformed(
                    "unexpected rdf:Seq on scalar hdrgm field",
                    None,
                ));
            }
        }
        Ok(())
    }

    fn finish(self) -> ImgResult<GainMapParams> {
        if self.version.is_none() {
            return Err(ImgError::malformed("hdrgm XMP missing hdrgm:Version", None));
        }
        let Some(gmax_v) = self.gain_map_max else {
            return Err(ImgError::malformed(
                "hdrgm XMP missing required hdrgm:GainMapMax",
                None,
            ));
        };
        let Some(cap_max) = self.hdr_cap_max else {
            return Err(ImgError::malformed(
                "hdrgm XMP missing required hdrgm:HDRCapacityMax",
                None,
            ));
        };
        let cap_min = self.hdr_cap_min.unwrap_or(0.0);
        check_headroom(cap_min, "HDRCapacityMin")?;
        check_headroom(cap_max, "HDRCapacityMax")?;
        if cap_min > cap_max {
            return Err(ImgError::malformed(
                format!("hdrgm:HDRCapacityMin ({cap_min}) > HDRCapacityMax ({cap_max})"),
                None,
            ));
        }
        let gmin_v = self.gain_map_min.unwrap_or(ChannelVal::One(0.0));
        let gamma_v = self.gamma.unwrap_or(ChannelVal::One(1.0));
        let def_off = f64::from(DEFAULT_GAIN_MAP_OFFSET);
        let osdr_v = self.offset_sdr.unwrap_or(ChannelVal::One(def_off));
        let ohdr_v = self.offset_hdr.unwrap_or(ChannelVal::One(def_off));
        let is_multichannel = gmin_v.is_multi()
            || gmax_v.is_multi()
            || gamma_v.is_multi()
            || osdr_v.is_multi()
            || ohdr_v.is_multi();
        let gmin = gmin_v.expand();
        let gmax = gmax_v.expand();
        let gamma = gamma_v.expand();
        let osdr = osdr_v.expand();
        let ohdr = ohdr_v.expand();
        let base_is_hdr = self.base_is_hdr.unwrap_or(false);
        let (h_base, h_alt, boff, aoff) = if base_is_hdr {
            (cap_max, cap_min, ohdr, osdr)
        } else {
            (cap_min, cap_max, osdr, ohdr)
        };
        let mut channels = [GainMapChannelParams::default(); 3];
        for i in 0..3 {
            check_channel_f64(i, gmin[i], gmax[i], gamma[i], boff[i], aoff[i])?;
            channels[i] = GainMapChannelParams {
                gain_map_min: gmin[i] as f32,
                gain_map_max: gmax[i] as f32,
                gamma: gamma[i] as f32,
                base_offset: boff[i] as f32,
                alternate_offset: aoff[i] as f32,
            };
        }
        Ok(GainMapParams {
            is_multichannel,
            use_base_color_space: true,
            base_hdr_headroom: h_base as f32,
            alternate_hdr_headroom: h_alt as f32,
            channels,
            negate_log_boost: base_is_hdr,
        })
    }
}

fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && is_xml_ws(bytes[*pos]) {
        *pos += 1;
    }
}

fn read_xml_name<'a>(s: &'a str, pos: &mut usize) -> ImgResult<&'a str> {
    let b = s.as_bytes();
    let start = *pos;
    while *pos < b.len() {
        let c = b[*pos];
        if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.' | b':') {
            *pos += 1;
        } else {
            break;
        }
    }
    if *pos == start {
        return Err(ImgError::malformed(
            "expected XML name in hdrgm XMP",
            Some(start as u64),
        ));
    }
    let name = &s[start..*pos];
    if name.starts_with(':') || name.ends_with(':') || name.matches(':').count() > 1 {
        return Err(ImgError::malformed(
            format!("invalid XML QName '{}' in hdrgm XMP", err_preview(name)),
            Some(start as u64),
        ));
    }
    Ok(name)
}

fn split_qname(qname: &str) -> (&str, &str) {
    match qname.split_once(':') {
        Some((p, l)) => (p, l),
        None => ("", qname),
    }
}

struct ActiveField {
    field: HdrgmField,
    depth: usize,
    in_seq_depth: Option<usize>,
    in_li_depth: Option<usize>,
    seq_vals: [f64; 4],
    seq_len: usize,
    saw_seq: bool,
    saw_text: bool,
    text_buf: String,
}

fn pop_ns_scope<'a>(
    depth: usize,
    ns_map: &mut BTreeMap<&'a str, NsKind>,
    undo: &mut Vec<(usize, &'a str, Option<NsKind>)>,
) {
    while let Some(&(d, _, _)) = undo.last() {
        if d != depth {
            break;
        }
        if let Some((_, prefix, prev)) = undo.pop() {
            match prev {
                Some(k) => {
                    ns_map.insert(prefix, k);
                }
                None => {
                    ns_map.remove(prefix);
                }
            }
        }
    }
}

#[inline]
fn check_hdrgm_xmp_scratch(
    ns_len: usize,
    undo_len: usize,
    pending_len: usize,
    open_len: usize,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    // Charge live entries conservatively (including BTreeMap node overhead of ~2x slot size).
    const NS_ENTRY_BYTES: u64 = (core::mem::size_of::<(&str, NsKind)>() as u64) * 2;
    const UNDO_ENTRY_BYTES: u64 = core::mem::size_of::<(usize, &str, Option<NsKind>)>() as u64;
    const ATTR_ENTRY_BYTES: u64 = core::mem::size_of::<(&str, &str)>() as u64;
    const TAG_ENTRY_BYTES: u64 = core::mem::size_of::<&str>() as u64;
    let total = (ns_len as u64)
        .saturating_mul(NS_ENTRY_BYTES)
        .saturating_add((undo_len as u64).saturating_mul(UNDO_ENTRY_BYTES))
        .saturating_add((pending_len as u64).saturating_mul(ATTR_ENTRY_BYTES))
        .saturating_add((open_len as u64).saturating_mul(TAG_ENTRY_BYTES));
    budget.check_alloc_bytes(total)
}

#[inline]
fn try_reserve_one<T>(v: &mut Vec<T>, budget: &ResourceBudget) -> ImgResult<()> {
    if v.len() == v.capacity() {
        v.try_reserve(1).map_err(|_| {
            let need = (v.len() as u64)
                .saturating_add(1)
                .saturating_mul(core::mem::size_of::<T>() as u64);
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, need)
        })?;
    }
    Ok(())
}

/// Parse an Adobe `hdrgm:` 1.0 / UltraHDR XMP packet into validated [`GainMapParams`].
///
/// Rejects DTD/entity declarations (`<!DOCTYPE`, `<!ENTITY`), non-UTF-8 bytes,
/// excessive depth/node/attribute/namespace counts, `NaN`/`Inf`, and out-of-range
/// parameters. Uses a single-pass undo-log namespace map (zero per-element map
/// cloning, strictly `O(n log k)`).
pub fn parse_hdrgm_xmp(xmp: &[u8], budget: &ResourceBudget) -> ImgResult<GainMapParams> {
    budget.validate()?;
    let len_u64 = xmp.len() as u64;
    if len_u64 > MAX_HDRGM_XMP_BYTES {
        return Err(ImgError::malformed_bounds(
            "hdrgm XMP exceeds maximum packet size",
            None,
            MAX_HDRGM_XMP_BYTES,
            len_u64,
        ));
    }
    budget.check_metadata_bytes(len_u64)?;
    let s = core::str::from_utf8(xmp)
        .map_err(|_| ImgError::malformed("hdrgm XMP is not valid UTF-8", None))?;
    let bytes = s.as_bytes();

    let mut pos = 0usize;
    let mut nodes = 0usize;
    let mut depth = 0usize;
    let mut total_ns = 0usize;
    let mut ns_map: BTreeMap<&str, NsKind> = BTreeMap::new();
    let mut undo: Vec<(usize, &str, Option<NsKind>)> = Vec::new();
    let mut open_tags: Vec<&str> = Vec::new();
    let mut pending_attrs: Vec<(&str, &str)> = Vec::new();
    let mut active: Option<ActiveField> = None;
    let mut acc = HdrgmAccum::default();

    while pos < bytes.len() {
        if bytes[pos] != b'<' {
            let start = pos;
            while pos < bytes.len() && bytes[pos] != b'<' {
                pos += 1;
            }
            if let Some(ref mut af) = active {
                let capture = af.in_li_depth == Some(depth) || (!af.saw_seq && af.depth == depth);
                if capture {
                    let chunk = &s[start..pos];
                    if !chunk.trim().is_empty() {
                        if af.text_buf.len().saturating_add(chunk.len()) > 128 {
                            return Err(ImgError::malformed(
                                "hdrgm XMP scalar text exceeds 128 bytes",
                                Some(start as u64),
                            ));
                        }
                        af.text_buf.push_str(chunk);
                        af.saw_text = true;
                    }
                }
            }
            continue;
        }

        if s[pos..].starts_with("<!--") {
            let Some(rel) = s[pos + 4..].find("-->") else {
                return Err(ImgError::malformed(
                    "unterminated XML comment in hdrgm XMP",
                    Some(pos as u64),
                ));
            };
            pos += 4 + rel + 3;
            continue;
        }
        if s[pos..].starts_with("<![CDATA[") {
            let Some(rel) = s[pos + 9..].find("]]>") else {
                return Err(ImgError::malformed(
                    "unterminated CDATA in hdrgm XMP",
                    Some(pos as u64),
                ));
            };
            pos += 9 + rel + 3;
            continue;
        }
        if s[pos..].starts_with("<!") {
            return Err(ImgError::malformed(
                "DTD/ENTITY declarations are forbidden in hdrgm XMP",
                Some(pos as u64),
            ));
        }
        if s[pos..].starts_with("<?") {
            let Some(rel) = s[pos + 2..].find("?>") else {
                return Err(ImgError::malformed(
                    "unterminated processing instruction in hdrgm XMP",
                    Some(pos as u64),
                ));
            };
            pos += 2 + rel + 2;
            continue;
        }
        if s[pos..].starts_with("</") {
            pos += 2;
            let name = read_xml_name(s, &mut pos)?;
            skip_ws(bytes, &mut pos);
            if pos >= bytes.len() || bytes[pos] != b'>' {
                return Err(ImgError::malformed(
                    "malformed closing tag in hdrgm XMP",
                    Some(pos as u64),
                ));
            }
            pos += 1;
            let Some(expected) = open_tags.pop() else {
                return Err(ImgError::malformed(
                    "unexpected closing tag in hdrgm XMP",
                    Some(pos as u64),
                ));
            };
            if expected != name {
                return Err(ImgError::malformed(
                    format!(
                        "mismatched closing tag '{}' (expected '{}') in hdrgm XMP",
                        err_preview(name),
                        err_preview(expected)
                    ),
                    Some(pos as u64),
                ));
            }
            if let Some(mut af) = active.take() {
                if af.in_li_depth == Some(depth) {
                    if af.seq_len >= 3 {
                        return Err(ImgError::malformed(
                            "hdrgm rdf:Seq contains more than 3 items",
                            Some(pos as u64),
                        ));
                    }
                    let v = parse_xmp_f64(&af.text_buf, "li")?;
                    af.seq_vals[af.seq_len] = v;
                    af.seq_len += 1;
                    af.text_buf.clear();
                    af.saw_text = false;
                    af.in_li_depth = None;
                    active = Some(af);
                } else if af.in_seq_depth == Some(depth) {
                    af.in_seq_depth = None;
                    active = Some(af);
                } else if af.depth == depth {
                    if af.saw_seq {
                        acc.set_seq(af.field, &af.seq_vals[..af.seq_len])?;
                    } else if af.saw_text {
                        acc.set_scalar(af.field, &af.text_buf)?;
                    }
                } else {
                    active = Some(af);
                }
            }
            pop_ns_scope(depth, &mut ns_map, &mut undo);
            depth -= 1;
            continue;
        }

        // Opening tag.
        nodes += 1;
        if nodes > MAX_XML_NODES {
            return Err(ImgError::malformed(
                "hdrgm XMP exceeds maximum XML node count",
                Some(pos as u64),
            ));
        }
        let elem_depth = depth + 1;
        if elem_depth > MAX_XML_DEPTH {
            return Err(ImgError::malformed(
                "hdrgm XMP exceeds maximum XML nesting depth",
                Some(pos as u64),
            ));
        }
        pos += 1;
        let elem_name = read_xml_name(s, &mut pos)?;
        pending_attrs.clear();
        let mut attr_count = 0usize;
        let mut self_close = false;
        loop {
            skip_ws(bytes, &mut pos);
            if pos >= bytes.len() {
                return Err(ImgError::malformed(
                    "unterminated opening tag in hdrgm XMP",
                    Some(pos as u64),
                ));
            }
            if bytes[pos] == b'>' {
                pos += 1;
                break;
            }
            if s[pos..].starts_with("/>") {
                pos += 2;
                self_close = true;
                break;
            }
            attr_count += 1;
            if attr_count > MAX_XML_ATTRS_PER_ELEM {
                return Err(ImgError::malformed(
                    "hdrgm XMP element exceeds maximum attribute count",
                    Some(pos as u64),
                ));
            }
            let aname = read_xml_name(s, &mut pos)?;
            skip_ws(bytes, &mut pos);
            if pos >= bytes.len() || bytes[pos] != b'=' {
                return Err(ImgError::malformed(
                    "expected '=' after XML attribute name in hdrgm XMP",
                    Some(pos as u64),
                ));
            }
            pos += 1;
            skip_ws(bytes, &mut pos);
            if pos >= bytes.len() || (bytes[pos] != b'"' && bytes[pos] != b'\'') {
                return Err(ImgError::malformed(
                    "expected quoted XML attribute value in hdrgm XMP",
                    Some(pos as u64),
                ));
            }
            let quote = bytes[pos];
            pos += 1;
            let vstart = pos;
            while pos < bytes.len() && bytes[pos] != quote {
                if bytes[pos] == b'<' {
                    return Err(ImgError::malformed(
                        "unescaped '<' in hdrgm XMP attribute value",
                        Some(pos as u64),
                    ));
                }
                pos += 1;
            }
            if pos >= bytes.len() {
                return Err(ImgError::malformed(
                    "unterminated XML attribute value in hdrgm XMP",
                    Some(vstart as u64),
                ));
            }
            let aval = &s[vstart..pos];
            pos += 1;

            if aname == "xmlns" || aname.starts_with("xmlns:") {
                total_ns += 1;
                if total_ns > MAX_XML_NS_BINDINGS {
                    return Err(ImgError::malformed(
                        "hdrgm XMP exceeds maximum xmlns binding count",
                        Some(vstart as u64),
                    ));
                }
                let pfx = if aname == "xmlns" { "" } else { &aname[6..] };
                let next_ns = ns_map.len() + usize::from(!ns_map.contains_key(pfx));
                check_hdrgm_xmp_scratch(
                    next_ns,
                    undo.len() + 1,
                    pending_attrs.len(),
                    open_tags.len(),
                    budget,
                )?;
                try_reserve_one(&mut undo, budget)?;
                let prev = ns_map.insert(pfx, classify_ns(aval));
                undo.push((elem_depth, pfx, prev));
            } else {
                // Only buffer attributes whose local name can possibly be an hdrgm field.
                let (_, local) = split_qname(aname);
                if HdrgmField::from_local(local).is_some() {
                    check_hdrgm_xmp_scratch(
                        ns_map.len(),
                        undo.len(),
                        pending_attrs.len() + 1,
                        open_tags.len(),
                        budget,
                    )?;
                    try_reserve_one(&mut pending_attrs, budget)?;
                    pending_attrs.push((aname, aval));
                }
            }
        }

        for &(aname, aval) in &pending_attrs {
            let (pfx, local) = split_qname(aname);
            if !pfx.is_empty()
                && resolve_ns(pfx, &ns_map) == NsKind::Hdrgm
                && let Some(field) = HdrgmField::from_local(local)
            {
                acc.set_scalar(field, aval)?;
            }
        }

        if self_close {
            pop_ns_scope(elem_depth, &mut ns_map, &mut undo);
        } else {
            let (epfx, elocal) = split_qname(elem_name);
            let ens = resolve_ns(epfx, &ns_map);
            if let Some(ref mut af) = active {
                if ens == NsKind::Rdf
                    && elocal == "Seq"
                    && elem_depth == af.depth + 1
                    && !af.saw_seq
                {
                    af.saw_seq = true;
                    af.in_seq_depth = Some(elem_depth);
                    af.text_buf.clear();
                    af.saw_text = false;
                } else if ens == NsKind::Rdf
                    && elocal == "li"
                    && af.in_seq_depth.is_some_and(|sd| elem_depth == sd + 1)
                {
                    af.in_li_depth = Some(elem_depth);
                    af.text_buf.clear();
                    af.saw_text = false;
                }
            } else if ens == NsKind::Hdrgm
                && let Some(field) = HdrgmField::from_local(elocal)
            {
                active = Some(ActiveField {
                    field,
                    depth: elem_depth,
                    in_seq_depth: None,
                    in_li_depth: None,
                    seq_vals: [0.0; 4],
                    seq_len: 0,
                    saw_seq: false,
                    saw_text: false,
                    text_buf: String::new(),
                });
            }
            check_hdrgm_xmp_scratch(
                ns_map.len(),
                undo.len(),
                pending_attrs.len(),
                open_tags.len() + 1,
                budget,
            )?;
            try_reserve_one(&mut open_tags, budget)?;
            open_tags.push(elem_name);
            depth = elem_depth;
        }
    }

    if !open_tags.is_empty() {
        return Err(ImgError::malformed(
            "unclosed XML element in hdrgm XMP",
            Some(bytes.len() as u64),
        ));
    }
    acc.finish()
}

/// Serialize validated [`GainMapParams`] into an Adobe `hdrgm:` 1.0 XMP packet
/// (without the JPEG `APP1` `http://ns.adobe.com/xap/1.0/\0` prefix).
///
/// Note: Adobe `hdrgm:` 1.0 has no field for [`GainMapParams::use_base_color_space`],
/// so parsers always treat standalone `hdrgm:` XMP as `use_base_color_space = true`.
/// When paired with ISO/TS 21496-1 metadata (e.g. [`UltraHdrMetadataMode::Iso21496AndXmp`]),
/// the ISO payload preserves `use_base_color_space = false` and takes precedence;
/// [`UltraHdrMetadataMode::XmpOnly`] rejects `use_base_color_space = false` explicitly.
pub fn encode_hdrgm_xmp(params: &GainMapParams) -> ImgResult<Vec<u8>> {
    params.validate()?;
    let (cap_min, cap_max, base_is_hdr) = if params.negate_log_boost {
        if params.alternate_hdr_headroom > params.base_hdr_headroom {
            return Err(ImgError::malformed(
                "negated hdrgm gain map requires base_hdr_headroom >= alternate_hdr_headroom",
                None,
            ));
        }
        (
            params.alternate_hdr_headroom,
            params.base_hdr_headroom,
            true,
        )
    } else {
        if params.base_hdr_headroom > params.alternate_hdr_headroom {
            return Err(ImgError::unsupported(
                "hdrgm XMP requires base_hdr_headroom <= alternate_hdr_headroom for forward gain maps",
                None,
            ));
        }
        (
            params.base_hdr_headroom,
            params.alternate_hdr_headroom,
            false,
        )
    };
    let mut s = String::with_capacity(768);
    s.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"");
    s.push_str(RDF_NS);
    s.push_str("\"><rdf:Description rdf:about=\"\" xmlns:hdrgm=\"");
    s.push_str(HDRGM_NS);
    let _ = write!(
        s,
        "\" hdrgm:Version=\"1.0\" hdrgm:BaseRenditionIsHDR=\"{}\" hdrgm:HDRCapacityMin=\"{cap_min:.6}\" hdrgm:HDRCapacityMax=\"{cap_max:.6}\"",
        if base_is_hdr { "True" } else { "False" }
    );
    if !params.is_multichannel {
        let c = params.channels[0];
        let (osdr, ohdr) = if base_is_hdr {
            (c.alternate_offset, c.base_offset)
        } else {
            (c.base_offset, c.alternate_offset)
        };
        let _ = write!(
            s,
            " hdrgm:GainMapMin=\"{:.6}\" hdrgm:GainMapMax=\"{:.6}\" hdrgm:Gamma=\"{:.6}\" hdrgm:OffsetSDR=\"{osdr:.6}\" hdrgm:OffsetHDR=\"{ohdr:.6}\"/>",
            c.gain_map_min, c.gain_map_max, c.gamma
        );
    } else {
        s.push('>');
        let write_seq = |out: &mut String, tag: &str, vals: [f32; 3]| {
            let _ = write!(
                out,
                "<hdrgm:{tag}><rdf:Seq><rdf:li>{:.6}</rdf:li><rdf:li>{:.6}</rdf:li><rdf:li>{:.6}</rdf:li></rdf:Seq></hdrgm:{tag}>",
                vals[0], vals[1], vals[2]
            );
        };
        let ch = params.channels;
        write_seq(
            &mut s,
            "GainMapMin",
            [ch[0].gain_map_min, ch[1].gain_map_min, ch[2].gain_map_min],
        );
        write_seq(
            &mut s,
            "GainMapMax",
            [ch[0].gain_map_max, ch[1].gain_map_max, ch[2].gain_map_max],
        );
        write_seq(&mut s, "Gamma", [ch[0].gamma, ch[1].gamma, ch[2].gamma]);
        let (osdr, ohdr) = if base_is_hdr {
            (
                [
                    ch[0].alternate_offset,
                    ch[1].alternate_offset,
                    ch[2].alternate_offset,
                ],
                [ch[0].base_offset, ch[1].base_offset, ch[2].base_offset],
            )
        } else {
            (
                [ch[0].base_offset, ch[1].base_offset, ch[2].base_offset],
                [
                    ch[0].alternate_offset,
                    ch[1].alternate_offset,
                    ch[2].alternate_offset,
                ],
            )
        };
        write_seq(&mut s, "OffsetSDR", osdr);
        write_seq(&mut s, "OffsetHDR", ohdr);
        s.push_str("</rdf:Description>");
    }
    s.push_str("</rdf:RDF></x:xmpmeta>");
    Ok(s.into_bytes())
}

#[cfg(feature = "jpeg_encode")]
fn encode_ultrahdr_primary_xmp(secondary_len: usize) -> Vec<u8> {
    format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"{RDF_NS}\">\
<rdf:Description rdf:about=\"\" xmlns:hdrgm=\"{HDRGM_NS}\" \
xmlns:Container=\"http://ns.google.com/photos/1.0/container/\" \
xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\" \
hdrgm:Version=\"1.0\"><Container:Directory><rdf:Seq>\
<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"Primary\" Item:Mime=\"image/jpeg\"/></rdf:li>\
<rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"{secondary_len}\"/></rdf:li>\
</rdf:Seq></Container:Directory></rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    .into_bytes()
}

/// Resolve and strictly validate [`GainMapParams`] from a [`GainMap`], preferring
/// ISO/TS 21496-1 binary metadata and falling back to `hdrgm:` XMP.
pub fn resolve_gain_map_params(gm: &GainMap, budget: &ResourceBudget) -> ImgResult<GainMapParams> {
    budget.validate()?;
    if let Some(ref iso) = gm.iso_21496 {
        budget.check_metadata_bytes(iso.len() as u64)?;
        let meta = parse_iso_21496_1(iso)?;
        return GainMapParams::from_iso_21496(&meta);
    }
    if let Some(ref xmp) = gm.xmp {
        return parse_hdrgm_xmp(xmp, budget);
    }
    if let Some(ref pxmp) = gm.primary_xmp {
        return parse_hdrgm_xmp(pxmp, budget);
    }
    Err(ImgError::malformed(
        "gain map carries neither ISO 21496-1 binary metadata nor hdrgm XMP",
        None,
    ))
}

// ============================================================================
// Pixel conversion, EOTFs, and D65 primaries conversion
// ============================================================================

fn alloc_vec_zeroed<T: Copy>(len: usize, fill: T, budget: &ResourceBudget) -> ImgResult<Vec<T>> {
    let bytes = (len as u64)
        .checked_mul(core::mem::size_of::<T>() as u64)
        .ok_or_else(|| ImgError::overflow("ultrahdr_alloc", Some(len as u64), None))?;
    budget.check_alloc_bytes(bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    v.resize(len, fill);
    Ok(v)
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
fn srgb_eotf(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        0.0
    } else if x <= 0.04045 {
        x * (1.0 / 12.92)
    } else {
        ((x + 0.055) * (1.0 / 1.055)).powf(2.4)
    }
}

#[inline]
fn pq_eotf_sdr_rel(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 4096.0 * 128.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 4096.0 * 32.0;
    const C3: f32 = 2392.0 / 4096.0 * 32.0;
    let vp = x.min(1.0).powf(1.0 / M2);
    let num = (vp - C1).max(0.0);
    let den = (C2 - C3 * vp).max(1e-12);
    (num / den).powf(1.0 / M1) * (PQ_PEAK_NITS / SDR_REF_WHITE_NITS)
}

#[inline]
fn hlg_inv_oetf(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    const A: f32 = 0.178_832_77;
    const B: f32 = 1.0 - 4.0 * A;
    const C: f32 = 0.559_910_7;
    let v = x.min(1.0);
    if v <= 0.5 {
        (v * v) * (1.0 / 3.0)
    } else {
        (((v - C) / A).exp() + B) * (1.0 / 12.0)
    }
}

/// Transfer functions supported by gain-map linearization, narrowed at the
/// [`PixelReader::new`] boundary so `TransferFn::Custom(_)` can never silently
/// fall back to sRGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SupportedTransfer {
    Linear,
    Srgb,
    Gamma22,
    Gamma24,
    Pq,
    Hlg,
}

impl SupportedTransfer {
    fn from_transfer(transfer: TransferFn, label: &str) -> ImgResult<Self> {
        match transfer {
            TransferFn::Linear => Ok(Self::Linear),
            TransferFn::Srgb | TransferFn::Unspecified => Ok(Self::Srgb),
            TransferFn::Gamma22 => Ok(Self::Gamma22),
            TransferFn::Gamma24 => Ok(Self::Gamma24),
            TransferFn::Pq => Ok(Self::Pq),
            TransferFn::Hlg => Ok(Self::Hlg),
            TransferFn::Custom(_) => Err(ImgError::unsupported(
                format!("{label} image has unsupported transfer {transfer:?}"),
                None,
            )),
        }
    }
}

#[inline]
fn linearize_rgb(rgb: [f32; 3], transfer: SupportedTransfer) -> [f32; 3] {
    match transfer {
        SupportedTransfer::Linear => rgb.map(|v| if v.is_finite() && v > 0.0 { v } else { 0.0 }),
        SupportedTransfer::Srgb => rgb.map(srgb_eotf),
        SupportedTransfer::Gamma22 => rgb.map(|v| {
            if v.is_finite() && v > 0.0 {
                v.powf(2.2)
            } else {
                0.0
            }
        }),
        SupportedTransfer::Gamma24 => rgb.map(|v| {
            if v.is_finite() && v > 0.0 {
                v.powf(2.4)
            } else {
                0.0
            }
        }),
        SupportedTransfer::Pq => rgb.map(pq_eotf_sdr_rel),
        SupportedTransfer::Hlg => {
            let sr = hlg_inv_oetf(rgb[0]);
            let sg = hlg_inv_oetf(rgb[1]);
            let sb = hlg_inv_oetf(rgb[2]);
            let ys = 0.2627 * sr + 0.6780 * sg + 0.0593 * sb;
            let gain = if ys > 0.0 {
                ys.powf(0.2) * (HLG_REF_PEAK_NITS / SDR_REF_WHITE_NITS)
            } else {
                0.0
            };
            [sr * gain, sg * gain, sb * gain]
        }
    }
}

fn primaries_to_xyz_d65(p: Primaries) -> Option<[[f64; 3]; 3]> {
    match p {
        Primaries::Srgb | Primaries::Unspecified => Some([
            [0.412_390_8, 0.357_584_3, 0.180_480_8],
            [0.212_639_0, 0.715_168_7, 0.072_192_3],
            [0.019_330_8, 0.119_194_8, 0.950_532_2],
        ]),
        Primaries::DisplayP3 => Some([
            [0.486_570_9, 0.265_667_7, 0.198_217_3],
            [0.228_974_6, 0.691_738_5, 0.079_286_9],
            [0.0, 0.045_113_4, 1.043_944_4],
        ]),
        Primaries::Rec2020 => Some([
            [0.636_958_0, 0.144_616_9, 0.168_881_0],
            [0.262_700_2, 0.677_998_1, 0.059_301_7],
            [0.0, 0.028_072_7, 1.060_985_1],
        ]),
        _ => None,
    }
}

fn xyz_d65_to_primaries(p: Primaries) -> Option<[[f64; 3]; 3]> {
    match p {
        Primaries::Srgb | Primaries::Unspecified => Some([
            [3.240_969_9, -1.537_383_2, -0.498_610_8],
            [-0.969_243_6, 1.875_967_5, 0.041_555_1],
            [0.055_630_1, -0.203_977_0, 1.056_971_5],
        ]),
        Primaries::DisplayP3 => Some([
            [2.493_496_9, -0.931_383_6, -0.402_710_8],
            [-0.829_489_0, 1.762_664_1, 0.023_624_7],
            [0.035_845_8, -0.076_172_4, 0.956_884_5],
        ]),
        Primaries::Rec2020 => Some([
            [1.716_651_2, -0.355_670_8, -0.253_366_3],
            [-0.666_684_4, 1.616_481_2, 0.015_768_5],
            [0.017_639_9, -0.042_770_6, 0.942_103_1],
        ]),
        _ => None,
    }
}

fn primaries_matrix(src: Primaries, dst: Primaries) -> ImgResult<Option<[[f32; 3]; 3]>> {
    let norm = |p| match p {
        Primaries::Unspecified => Primaries::Srgb,
        other => other,
    };
    let s = norm(src);
    let d = norm(dst);
    if s == d {
        return Ok(None);
    }
    let (Some(a), Some(b)) = (xyz_d65_to_primaries(d), primaries_to_xyz_d65(s)) else {
        return Err(ImgError::unsupported(
            format!("unsupported gain-map primaries conversion {s:?} -> {d:?}"),
            None,
        ));
    };
    let mut m = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = (a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]) as f32;
        }
    }
    Ok(Some(m))
}

#[derive(Clone, Copy)]
struct PixelReader<'a> {
    data: &'a [u8],
    width: usize,
    layout: ChannelLayout,
    sample_type: SampleType,
    channels: usize,
    bps: usize,
    premul: bool,
    transfer: SupportedTransfer,
    u16_inv: f32,
}

impl<'a> PixelReader<'a> {
    fn new(img: &'a DecodedImage, label: &str) -> ImgResult<Self> {
        img.spec.format.validate()?;
        if img.spec.width == 0 || img.spec.height == 0 {
            return Err(ImgError::malformed(
                format!("{label} image dimensions must be positive"),
                None,
            ));
        }
        if img.spec.format.is_planar {
            return Err(ImgError::unsupported(
                format!("{label} image must be interleaved"),
                None,
            ));
        }
        let channels = match img.spec.format.layout {
            ChannelLayout::Gray => 1,
            ChannelLayout::GrayAlpha => 2,
            ChannelLayout::Rgb => 3,
            ChannelLayout::Rgba => 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("{label} image layout {other:?} is not supported"),
                    None,
                ));
            }
        };
        let expected = img.spec.buffer_bytes()?;
        if img.data.len() != expected {
            return Err(ImgError::malformed_bounds(
                format!("{label} image buffer length mismatch"),
                None,
                expected as u64,
                img.data.len() as u64,
            ));
        }
        let transfer = SupportedTransfer::from_transfer(img.spec.color.transfer, label)?;
        let u16_inv = match img.spec.format.bit_depth {
            BitDepth::B10 => 1.0 / 1023.0,
            BitDepth::B12 => 1.0 / 4095.0,
            BitDepth::B14 => 1.0 / 16_383.0,
            _ => 1.0 / 65_535.0,
        };
        Ok(Self {
            data: &img.data,
            width: img.spec.width as usize,
            layout: img.spec.format.layout,
            sample_type: img.spec.format.sample_type,
            channels,
            bps: img.spec.format.sample_type.byte_size(),
            premul: img.spec.color.alpha == AlphaMode::Premultiplied,
            transfer,
            u16_inv,
        })
    }

    #[inline]
    fn read_sample(&self, off: usize) -> f32 {
        match self.sample_type {
            SampleType::U8 => f32::from(self.data[off]) * (1.0 / 255.0),
            SampleType::U16 => {
                f32::from(u16::from_ne_bytes([self.data[off], self.data[off + 1]])) * self.u16_inv
            }
            SampleType::F16 => {
                f16_bits_to_f32(u16::from_ne_bytes([self.data[off], self.data[off + 1]]))
            }
            SampleType::F32 => f32::from_ne_bytes([
                self.data[off],
                self.data[off + 1],
                self.data[off + 2],
                self.data[off + 3],
            ]),
        }
    }

    #[inline]
    fn read_raw_rgba(&self, x: usize, y: usize) -> [f32; 4] {
        let base = (y * self.width + x) * self.channels * self.bps;
        match self.layout {
            ChannelLayout::Gray => {
                let v = self.read_sample(base);
                [v, v, v, 1.0]
            }
            ChannelLayout::GrayAlpha => {
                let v = self.read_sample(base);
                let a = self.read_sample(base + self.bps);
                [v, v, v, a]
            }
            ChannelLayout::Rgb => [
                self.read_sample(base),
                self.read_sample(base + self.bps),
                self.read_sample(base + 2 * self.bps),
                1.0,
            ],
            _ => [
                self.read_sample(base),
                self.read_sample(base + self.bps),
                self.read_sample(base + 2 * self.bps),
                self.read_sample(base + 3 * self.bps),
            ],
        }
    }

    #[inline]
    fn read_linear_rgba(&self, x: usize, y: usize, srgb_u8_lut: Option<&[f32; 256]>) -> [f32; 4] {
        if let Some(lut) = srgb_u8_lut
            && self.sample_type == SampleType::U8
            && !self.premul
            && self.transfer == SupportedTransfer::Srgb
        {
            let base = (y * self.width + x) * self.channels;
            return match self.layout {
                ChannelLayout::Gray => {
                    let v = lut[self.data[base] as usize];
                    [v, v, v, 1.0]
                }
                ChannelLayout::GrayAlpha => {
                    let v = lut[self.data[base] as usize];
                    [v, v, v, f32::from(self.data[base + 1]) * (1.0 / 255.0)]
                }
                ChannelLayout::Rgb => [
                    lut[self.data[base] as usize],
                    lut[self.data[base + 1] as usize],
                    lut[self.data[base + 2] as usize],
                    1.0,
                ],
                _ => [
                    lut[self.data[base] as usize],
                    lut[self.data[base + 1] as usize],
                    lut[self.data[base + 2] as usize],
                    f32::from(self.data[base + 3]) * (1.0 / 255.0),
                ],
            };
        }
        let raw = self.read_raw_rgba(x, y);
        let a = if raw[3].is_finite() {
            raw[3].clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut rgb = [raw[0], raw[1], raw[2]];
        if self.premul {
            if a > 0.0 {
                let inv = 1.0 / a;
                rgb = [rgb[0] * inv, rgb[1] * inv, rgb[2] * inv];
            } else {
                rgb = [0.0, 0.0, 0.0];
            }
        }
        let lin = linearize_rgb(rgb, self.transfer);
        [lin[0], lin[1], lin[2], a]
    }
}

fn build_srgb_u8_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = srgb_eotf((i as f32) * (1.0 / 255.0));
    }
    lut
}

// ============================================================================
// Gain-map computation (base SDR + alternate HDR -> Gray8/Rgb8 + GainMapParams)
// ============================================================================

/// Options controlling [`compute_gain_map`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GainMapComputeOptions {
    /// Integer downsampling factor (`1..=MAX_GAIN_MAP_SCALE_FACTOR`, default `2`).
    pub scale_factor: u32,
    /// Emit a 3-channel `Rgb8` gain map (`true`) or luminance `Gray8` (`false`, default).
    pub multichannel: bool,
    /// Gain-map encoding gamma (default `1.0`).
    pub gamma: f32,
    /// Linear offset added to base rendition (default `1 / 64`). Values below
    /// `1e-6` are floored to `1e-6` during [`compute_gain_map`] and recorded as
    /// the floored value in the returned [`GainMapChannelParams`].
    pub base_offset: f32,
    /// Linear offset added to alternate rendition (default `1 / 64`). Values
    /// below `1e-6` are floored to `1e-6` during [`compute_gain_map`] and
    /// recorded as the floored value in the returned [`GainMapChannelParams`].
    pub alternate_offset: f32,
    /// `log2` HDR headroom of the base rendition (default `0.0`).
    pub base_hdr_headroom: f32,
    /// Optional explicit `log2` HDR headroom of the alternate rendition; when
    /// `None`, derived from `max(base_hdr_headroom, max_c(gain_map_max))`.
    pub alternate_hdr_headroom: Option<f32>,
    /// Apply/compute in the base image's primaries (`true`, default) or alternate's.
    pub use_base_color_space: bool,
}

impl Default for GainMapComputeOptions {
    fn default() -> Self {
        Self {
            scale_factor: 2,
            multichannel: false,
            gamma: 1.0,
            base_offset: DEFAULT_GAIN_MAP_OFFSET,
            alternate_offset: DEFAULT_GAIN_MAP_OFFSET,
            base_hdr_headroom: 0.0,
            alternate_hdr_headroom: None,
            use_base_color_space: true,
        }
    }
}

/// Output of [`compute_gain_map`]: an 8-bit `Gray8` or `Rgb8` gain-map image and
/// its matching validated [`GainMapParams`].
#[derive(Debug, Clone)]
pub struct ComputedGainMap {
    /// Encoded `Gray8` (single-channel) or `Rgb8` (multichannel) gain-map raster.
    pub image: DecodedImage,
    /// Validated ISO/TS 21496-1 parameters describing `image`.
    pub params: GainMapParams,
}

/// Compute an ISO/TS 21496-1 gain map and metadata from a base (typically SDR)
/// and alternate (typically HDR) [`DecodedImage`] of identical dimensions.
pub fn compute_gain_map(
    base: &DecodedImage,
    alternate: &DecodedImage,
    opts: &GainMapComputeOptions,
    budget: &ResourceBudget,
) -> ImgResult<ComputedGainMap> {
    budget.validate()?;
    if opts.scale_factor == 0 || opts.scale_factor > MAX_GAIN_MAP_SCALE_FACTOR {
        return Err(ImgError::malformed(
            format!(
                "gain-map scale_factor must be in 1..={MAX_GAIN_MAP_SCALE_FACTOR}, got {}",
                opts.scale_factor
            ),
            None,
        ));
    }
    check_headroom(f64::from(opts.base_hdr_headroom), "base_hdr_headroom")?;
    if let Some(ha) = opts.alternate_hdr_headroom {
        check_headroom(f64::from(ha), "alternate_hdr_headroom")?;
    }
    check_channel_f64(
        0,
        0.0,
        0.0,
        f64::from(opts.gamma),
        f64::from(opts.base_offset),
        f64::from(opts.alternate_offset),
    )?;

    let br = PixelReader::new(base, "base")?;
    let ar = PixelReader::new(alternate, "alternate")?;
    if base.spec.width != alternate.spec.width || base.spec.height != alternate.spec.height {
        return Err(ImgError::malformed(
            format!(
                "base ({}x{}) and alternate ({}x{}) dimensions must match",
                base.spec.width, base.spec.height, alternate.spec.width, alternate.spec.height
            ),
            None,
        ));
    }
    let _ = budget.check_dimensions(base.spec.width, base.spec.height)?;

    let (base_mat, alt_mat) = if opts.use_base_color_space {
        (
            None,
            primaries_matrix(alternate.spec.color.primaries, base.spec.color.primaries)?,
        )
    } else {
        (
            primaries_matrix(base.spec.color.primaries, alternate.spec.color.primaries)?,
            None,
        )
    };

    let bw = base.spec.width as usize;
    let bh = base.spec.height as usize;
    let sf = opts.scale_factor as usize;
    let gw = bw.div_ceil(sf);
    let gh = bh.div_ceil(sf);
    let nch = if opts.multichannel { 3usize } else { 1usize };
    let gm_samples = gw
        .checked_mul(gh)
        .and_then(|v| v.checked_mul(nch))
        .ok_or_else(|| ImgError::overflow("gain_map_samples", None, None))?;
    // Both `log_gains` (`f32`) and `out` (`u8`) are live simultaneously.
    let peak = (gm_samples as u64)
        .checked_mul(5)
        .ok_or_else(|| ImgError::overflow("gain_map_peak_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;
    let mut log_gains = alloc_vec_zeroed(gm_samples, 0.0f32, budget)?;

    let srgb_lut = build_srgb_u8_lut();
    let kb = opts.base_offset.max(1e-6);
    let ka = opts.alternate_offset.max(1e-6);
    let lim = MAX_GAIN_MAP_LOG2_ABS as f32;
    let mut gmin = [f32::INFINITY; 3];
    let mut gmax = [f32::NEG_INFINITY; 3];

    let apply_mat = |m: Option<[[f32; 3]; 3]>, v: [f32; 3]| -> [f32; 3] {
        match m {
            None => v,
            Some(mat) => [
                (mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2]).max(0.0),
                (mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2]).max(0.0),
                (mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2]).max(0.0),
            ],
        }
    };

    for gy in 0..gh {
        let y0 = gy * sf;
        let y1 = (y0 + sf).min(bh);
        for gx in 0..gw {
            let x0 = gx * sf;
            let x1 = (x0 + sf).min(bw);
            let mut bsum = [0.0f64; 3];
            let mut asum = [0.0f64; 3];
            let cnt = ((y1 - y0) * (x1 - x0)) as f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let bp = br.read_linear_rgba(x, y, Some(&srgb_lut));
                    let ap = ar.read_linear_rgba(x, y, Some(&srgb_lut));
                    bsum[0] += f64::from(bp[0]);
                    bsum[1] += f64::from(bp[1]);
                    bsum[2] += f64::from(bp[2]);
                    asum[0] += f64::from(ap[0]);
                    asum[1] += f64::from(ap[1]);
                    asum[2] += f64::from(ap[2]);
                }
            }
            let inv = 1.0 / cnt;
            let b_rgb = apply_mat(
                base_mat,
                [
                    (bsum[0] * inv) as f32,
                    (bsum[1] * inv) as f32,
                    (bsum[2] * inv) as f32,
                ],
            );
            let a_rgb = apply_mat(
                alt_mat,
                [
                    (asum[0] * inv) as f32,
                    (asum[1] * inv) as f32,
                    (asum[2] * inv) as f32,
                ],
            );
            let idx = (gy * gw + gx) * nch;
            if nch == 1 {
                let by = 0.2126 * b_rgb[0] + 0.7152 * b_rgb[1] + 0.0722 * b_rgb[2];
                let ay = 0.2126 * a_rgb[0] + 0.7152 * a_rgb[1] + 0.0722 * a_rgb[2];
                let lg = ((ay + ka) / (by + kb)).log2();
                let lg = if lg.is_finite() {
                    lg.clamp(-lim, lim)
                } else {
                    0.0
                };
                log_gains[idx] = lg;
                gmin[0] = gmin[0].min(lg);
                gmax[0] = gmax[0].max(lg);
            } else {
                for c in 0..3 {
                    let lg = ((a_rgb[c] + ka) / (b_rgb[c] + kb)).log2();
                    let lg = if lg.is_finite() {
                        lg.clamp(-lim, lim)
                    } else {
                        0.0
                    };
                    log_gains[idx + c] = lg;
                    gmin[c] = gmin[c].min(lg);
                    gmax[c] = gmax[c].max(lg);
                }
            }
        }
    }

    let mut out = alloc_vec_zeroed(gm_samples, 0u8, budget)?;
    let mut channels = [GainMapChannelParams::default(); 3];
    let mut peak_max = opts.base_hdr_headroom;
    for c in 0..nch {
        let lo = if gmin[c].is_finite() { gmin[c] } else { 0.0 };
        let hi = if gmax[c].is_finite() {
            gmax[c].max(lo)
        } else {
            lo
        };
        channels[c] = GainMapChannelParams {
            gain_map_min: lo,
            gain_map_max: hi,
            gamma: opts.gamma,
            base_offset: kb,
            alternate_offset: ka,
        };
        peak_max = peak_max.max(hi.max(0.0));
    }
    if nch == 1 {
        channels[1] = channels[0];
        channels[2] = channels[0];
    }

    let unit_gamma = (opts.gamma - 1.0).abs() <= 1e-6;
    for i in 0..(gw * gh) {
        for c in 0..nch {
            let ch = channels[c];
            let span = ch.gain_map_max - ch.gain_map_min;
            let u = if span > 1e-9 {
                ((log_gains[i * nch + c] - ch.gain_map_min) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let enc = if unit_gamma { u } else { u.powf(opts.gamma) };
            out[i * nch + c] = (enc.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    let alt_headroom = opts
        .alternate_hdr_headroom
        .unwrap_or_else(|| peak_max.clamp(0.0, MAX_GAIN_MAP_HEADROOM_LOG2 as f32));
    let params = GainMapParams {
        is_multichannel: opts.multichannel,
        use_base_color_space: opts.use_base_color_space,
        base_hdr_headroom: opts.base_hdr_headroom,
        alternate_hdr_headroom: alt_headroom,
        channels,
        negate_log_boost: false,
    };
    params.validate()?;

    let layout = if opts.multichannel {
        ChannelLayout::Rgb
    } else {
        ChannelLayout::Gray
    };
    let fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false)?;
    let mut spec = ImageSpec::new(gw as u32, gh as u32, fmt)?;
    spec.color.transfer = TransferFn::Linear;
    spec.color.alpha = AlphaMode::Opaque;
    let image = DecodedImage::new(spec, DecodeCapabilities::default(), out)?;
    Ok(ComputedGainMap { image, params })
}

// ============================================================================
// Container encode / decode helpers (JPEG, AVIF, JXL)
// ============================================================================

/// Metadata signaling mode for UltraHDR JPEG encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UltraHdrMetadataMode {
    /// Emit both ISO/TS 21496-1 `APP2` and legacy Adobe `hdrgm:` / `Container:Directory`
    /// `APP1` XMP (default, maximum compatibility).
    #[default]
    Iso21496AndXmp,
    /// Emit only ISO/TS 21496-1 `APP2` binary metadata.
    Iso21496Only,
    /// Emit only legacy Adobe `hdrgm:` / `Container:Directory` `APP1` XMP.
    ///
    /// Rejects `use_base_color_space = false` because Adobe `hdrgm:` 1.0 cannot
    /// signal alternate-color-space gain-map application.
    XmpOnly,
}

/// Decode the secondary encoded bitstream of a [`GainMap`] into a [`DecodedImage`]
/// under `budget`.
pub fn decode_gain_map_image(gm: &GainMap, budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    budget.validate()?;
    match gm.image_format {
        GainMapImageFormat::Jpeg => {
            #[cfg(feature = "jpeg")]
            {
                crate::jpeg_codec::decode_jpeg(&gm.image_data, budget)
            }
            #[cfg(not(feature = "jpeg"))]
            {
                Err(ImgError::unsupported(
                    "decoding JPEG gain map requires the `jpeg` feature",
                    None,
                ))
            }
        }
        GainMapImageFormat::Av1 => {
            #[cfg(feature = "avif")]
            {
                crate::avif_codec::decode_av1_gain_map_item(
                    &gm.image_data,
                    gm.av1c.as_deref(),
                    gm.width,
                    gm.height,
                    budget,
                )
            }
            #[cfg(not(feature = "avif"))]
            {
                Err(ImgError::unsupported(
                    "decoding AV1 gain map requires the `avif` feature",
                    None,
                ))
            }
        }
        GainMapImageFormat::Jxl => {
            #[cfg(feature = "jxl")]
            {
                crate::jxl_codec::decode_jxl(&gm.image_data, budget)
            }
            #[cfg(not(feature = "jxl"))]
            {
                Err(ImgError::unsupported(
                    "decoding JXL gain map requires the `jxl` feature",
                    None,
                ))
            }
        }
    }
}

#[cfg(feature = "jpeg_encode")]
fn inject_jpeg_gain_map_markers(
    raw_jpeg: &[u8],
    iso: Option<&[u8]>,
    xmp: Option<&[u8]>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    use crate::gainmap::{ISO_21496_1_URN, JPEG_XMP_PREFIX};
    if raw_jpeg.len() < 4 || raw_jpeg[0] != 0xFF || raw_jpeg[1] != 0xD8 {
        return Err(ImgError::malformed(
            "encoded gain-map JPEG missing SOI marker",
            None,
        ));
    }
    // Insert right after SOI + optional leading APP0 JFIF marker.
    let mut insert_at = 2usize;
    if raw_jpeg.len() >= 6 && raw_jpeg[2] == 0xFF && raw_jpeg[3] == 0xE0 {
        let seg_len = usize::from(u16::from_be_bytes([raw_jpeg[4], raw_jpeg[5]]));
        if seg_len >= 2 && 4 + seg_len <= raw_jpeg.len() {
            insert_at = 4 + seg_len;
        }
    }
    let iso_seg = match iso {
        Some(b) => {
            let p = ISO_21496_1_URN.len() + b.len();
            if p > JPEG_MAX_SEG_PAYLOAD {
                return Err(ImgError::malformed_bounds(
                    "ISO 21496-1 payload exceeds JPEG APP2 limit",
                    None,
                    JPEG_MAX_SEG_PAYLOAD as u64,
                    p as u64,
                ));
            }
            4 + p
        }
        None => 0,
    };
    let xmp_seg = match xmp {
        Some(b) => {
            let p = JPEG_XMP_PREFIX.len() + b.len();
            if p > JPEG_MAX_SEG_PAYLOAD {
                return Err(ImgError::malformed_bounds(
                    "hdrgm XMP payload exceeds JPEG APP1 limit",
                    None,
                    JPEG_MAX_SEG_PAYLOAD as u64,
                    p as u64,
                ));
            }
            4 + p
        }
        None => 0,
    };
    let total = raw_jpeg
        .len()
        .checked_add(iso_seg)
        .and_then(|v| v.checked_add(xmp_seg))
        .ok_or_else(|| ImgError::overflow("ultrahdr_jpeg_sec_len", None, None))?;
    let peak = (total as u64)
        .checked_add(raw_jpeg.len() as u64)
        .ok_or_else(|| ImgError::overflow("ultrahdr_jpeg_sec_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, total as u64)
    })?;
    out.extend_from_slice(&raw_jpeg[..insert_at]);
    if let Some(b) = xmp {
        let len = (2 + JPEG_XMP_PREFIX.len() + b.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(JPEG_XMP_PREFIX);
        out.extend_from_slice(b);
    }
    if let Some(b) = iso {
        let len = (2 + ISO_21496_1_URN.len() + b.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xE2]);
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(ISO_21496_1_URN);
        out.extend_from_slice(b);
    }
    out.extend_from_slice(&raw_jpeg[insert_at..]);
    Ok(out)
}

/// Options controlling [`encode_ultrahdr_jpeg`].
#[cfg(feature = "jpeg_encode")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UltraHdrJpegOptions {
    /// Encoding options for the primary SDR/base JPEG.
    pub base: crate::jpeg_codec::JpegEncodeOptions,
    /// Encoding options for the secondary gain-map JPEG.
    pub gain_map: crate::jpeg_codec::JpegEncodeOptions,
    /// Metadata signaling mode (`APP2` ISO 21496-1, `APP1` XMP, or both).
    pub metadata: UltraHdrMetadataMode,
}

/// Encode a `Gray8`/`Rgb8` gain-map image and [`GainMapParams`] into a JPEG
/// [`GainMap`] ready for [`crate::encode_jpeg_with_budget`].
#[cfg(feature = "jpeg_encode")]
pub fn encode_gain_map_jpeg(
    gm_image: &DecodedImage,
    params: &GainMapParams,
    opts: crate::jpeg_codec::JpegEncodeOptions,
    mode: UltraHdrMetadataMode,
    budget: &ResourceBudget,
) -> ImgResult<GainMap> {
    budget.validate()?;
    params.validate()?;
    if mode == UltraHdrMetadataMode::XmpOnly && !params.use_base_color_space {
        return Err(ImgError::unsupported(
            "Adobe hdrgm 1.0 XMP cannot encode use_base_color_space = false; use Iso21496AndXmp or Iso21496Only",
            None,
        ));
    }
    let want_iso = matches!(
        mode,
        UltraHdrMetadataMode::Iso21496AndXmp | UltraHdrMetadataMode::Iso21496Only
    );
    let want_xmp = matches!(
        mode,
        UltraHdrMetadataMode::Iso21496AndXmp | UltraHdrMetadataMode::XmpOnly
    );
    let iso = if want_iso {
        Some(encode_iso_21496_1(&params.to_iso_21496()?)?)
    } else {
        None
    };
    let xmp = if want_xmp {
        Some(encode_hdrgm_xmp(params)?)
    } else {
        None
    };
    let raw_sec = crate::jpeg_codec::encode_jpeg_with_budget(
        &gm_image.spec,
        &gm_image.data,
        opts,
        None,
        budget,
    )?;
    let sec = inject_jpeg_gain_map_markers(&raw_sec, iso.as_deref(), xmp.as_deref(), budget)?;
    drop(raw_sec);
    let primary_xmp = want_xmp.then(|| encode_ultrahdr_primary_xmp(sec.len()));
    let meta_bytes = (iso.as_deref().map_or(0, <[u8]>::len) as u64)
        .saturating_add(xmp.as_deref().map_or(0, <[u8]>::len) as u64)
        .saturating_add(primary_xmp.as_deref().map_or(0, <[u8]>::len) as u64);
    budget.check_metadata_bytes(meta_bytes)?;
    Ok(GainMap {
        kind: if want_iso {
            GainMapKind::Iso21496
        } else {
            GainMapKind::UltraHdrXmp
        },
        image_format: GainMapImageFormat::Jpeg,
        image_data: Arc::from(sec),
        width: Some(gm_image.spec.width),
        height: Some(gm_image.spec.height),
        iso_21496: iso.map(Arc::from),
        xmp: xmp.map(Arc::from),
        primary_xmp: primary_xmp.map(Arc::from),
        av1c: None,
    })
}

/// Encode a base image and [`ComputedGainMap`] into a complete UltraHDR JPEG
/// (`APP2` ISO/TS 21496-1 + `MPF\0` + optional `APP1` `hdrgm:` XMP).
#[cfg(feature = "jpeg_encode")]
pub fn encode_ultrahdr_jpeg(
    base: &DecodedImage,
    gain_map: &ComputedGainMap,
    opts: UltraHdrJpegOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let gm = encode_gain_map_jpeg(
        &gain_map.image,
        &gain_map.params,
        opts.gain_map,
        opts.metadata,
        budget,
    )?;
    crate::jpeg_codec::encode_jpeg_with_budget(&base.spec, &base.data, opts.base, Some(&gm), budget)
}

/// Options controlling [`encode_ultrahdr_avif`].
#[cfg(feature = "avif")]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UltraHdrAvifOptions {
    /// Encoding options for the primary base AV1 item.
    pub base: crate::avif_codec::AvifEncodeOptions,
    /// Encoding options for the secondary gain-map AV1 item.
    pub gain_map: crate::avif_codec::AvifEncodeOptions,
    /// Also attach an Adobe `hdrgm:` XMP `mime` item alongside `tmap`.
    pub include_xmp: bool,
}

/// Encode a `Gray`/`Rgb` (`U8`/`U16`) gain-map image and [`GainMapParams`] into
/// an AV1 [`GainMap`] ready for [`crate::encode_avif_with_budget`] (`tmap` + `auxl`).
#[cfg(feature = "avif")]
pub fn encode_gain_map_avif(
    gm_image: &DecodedImage,
    params: &GainMapParams,
    opts: crate::avif_codec::AvifEncodeOptions,
    include_xmp: bool,
    budget: &ResourceBudget,
) -> ImgResult<GainMap> {
    budget.validate()?;
    let iso = encode_iso_21496_1(&params.to_iso_21496()?)?;
    let xmp = if include_xmp {
        Some(encode_hdrgm_xmp(params)?)
    } else {
        None
    };
    let meta_bytes = (iso.len() as u64)
        .saturating_add(xmp.as_deref().map_or(0, <[u8]>::len) as u64)
        .saturating_add(4);
    budget.check_metadata_bytes(meta_bytes)?;
    let (obu, av1c) =
        crate::avif_codec::encode_av1_gain_map_item(&gm_image.spec, &gm_image.data, opts, budget)?;
    Ok(GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(obu),
        width: Some(gm_image.spec.width),
        height: Some(gm_image.spec.height),
        iso_21496: Some(Arc::from(iso)),
        xmp: xmp.map(Arc::from),
        primary_xmp: None,
        av1c: Some(Arc::from(av1c.as_slice())),
    })
}

/// Encode a base image and [`ComputedGainMap`] into a complete ISO/TS 21496-1
/// AVIF container (`tmap` derived item + `urn:com:photo:aux:hdrgainmap` auxiliary).
#[cfg(feature = "avif")]
pub fn encode_ultrahdr_avif(
    base: &DecodedImage,
    gain_map: &ComputedGainMap,
    opts: UltraHdrAvifOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let gm = encode_gain_map_avif(
        &gain_map.image,
        &gain_map.params,
        opts.gain_map,
        opts.include_xmp,
        budget,
    )?;
    crate::avif_codec::encode_avif_with_budget(&base.spec, &base.data, opts.base, Some(&gm), budget)
}

/// Encode a `Gray`/`Rgb` (`U8`/`U16`) gain-map image and [`GainMapParams`] into
/// a bare-codestream JXL [`GainMap`] ready for [`crate::encode_jxl_with_gain_map`].
#[cfg(feature = "jxl")]
pub fn encode_gain_map_jxl(
    gm_image: &DecodedImage,
    params: &GainMapParams,
    budget: &ResourceBudget,
) -> ImgResult<GainMap> {
    budget.validate()?;
    let iso = encode_iso_21496_1(&params.to_iso_21496()?)?;
    budget.check_metadata_bytes(iso.len() as u64)?;
    let mut bare_spec = gm_image.spec.clone();
    bare_spec.exif = None;
    let codestream = crate::jxl_codec::encode_jxl_with_budget(&bare_spec, &gm_image.data, budget)?;
    Ok(GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Jxl,
        image_data: Arc::from(codestream),
        width: Some(gm_image.spec.width),
        height: Some(gm_image.spec.height),
        iso_21496: Some(Arc::from(iso)),
        xmp: None,
        primary_xmp: None,
        av1c: None,
    })
}

/// Encode a base image and [`ComputedGainMap`] into a complete ISO/IEC 18181-2
/// JPEG XL container carrying a `jhgm` (version 0) ISO/TS 21496-1 gain-map box.
#[cfg(feature = "jxl")]
pub fn encode_ultrahdr_jxl(
    base: &DecodedImage,
    gain_map: &ComputedGainMap,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let gm = encode_gain_map_jxl(&gain_map.image, &gain_map.params, budget)?;
    crate::jxl_codec::encode_jxl_with_gain_map(&base.spec, &base.data, Some(&gm), budget)
}

// ============================================================================
// Linear HDR reconstruction (ISO/TS 21496-1 §7.4)
// ============================================================================

/// Options controlling [`reconstruct_hdr_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrReconstructOptions {
    /// Target display HDR headroom in `log2` stops (`0.0` = SDR base;
    /// `params.alternate_hdr_headroom` = full alternate HDR).
    pub target_headroom_log2: f32,
    /// Optional alternate-rendition primaries used when
    /// `params.use_base_color_space == false`.
    pub alternate_primaries: Option<Primaries>,
}

#[derive(Clone, Copy, Default)]
struct BilinTap {
    i0: usize,
    i1: usize,
    t: f32,
}

fn build_bilin_taps(
    dst_len: usize,
    src_len: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<BilinTap>> {
    let mut taps = alloc_vec_zeroed(dst_len, BilinTap::default(), budget)?;
    let scale = (src_len as f64) / (dst_len as f64);
    let max_idx = src_len - 1;
    for (d, slot) in taps.iter_mut().enumerate() {
        let coord = (((d as f64) + 0.5) * scale - 0.5).clamp(0.0, max_idx as f64);
        let i0 = (coord.floor() as usize).min(max_idx);
        let i1 = (i0 + 1).min(max_idx);
        let t = (coord - (i0 as f64)) as f32;
        *slot = BilinTap { i0, i1, t };
    }
    Ok(taps)
}

#[inline]
fn decode_log_boost_sample(norm: f32, ch: GainMapChannelParams, inv_gamma: f32) -> f32 {
    let g = if norm.is_finite() {
        norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rec = if (inv_gamma - 1.0).abs() <= 1e-6 {
        g
    } else {
        g.powf(inv_gamma)
    };
    ch.gain_map_min * (1.0 - rec) + ch.gain_map_max * rec
}

fn build_log_boost_u8_lut(params: &GainMapParams) -> [[f32; 256]; 3] {
    let mut lut = [[0.0f32; 256]; 3];
    for (c, plane) in lut.iter_mut().enumerate() {
        let ch = params.channel(c);
        let inv_g = 1.0 / ch.gamma;
        for (i, slot) in plane.iter_mut().enumerate() {
            *slot = decode_log_boost_sample((i as f32) * (1.0 / 255.0), ch, inv_g);
        }
    }
    lut
}

#[inline]
fn sample_gm_log_boost(
    gr: &PixelReader<'_>,
    x: usize,
    y: usize,
    c: usize,
    params: &GainMapParams,
    u8_lut: &[[f32; 256]; 3],
) -> f32 {
    let lane = if gr.channels >= 3 { c } else { 0 };
    if gr.sample_type == SampleType::U8 {
        let v = gr.data[(y * gr.width + x) * gr.channels + lane];
        return u8_lut[c][v as usize];
    }
    let off = ((y * gr.width + x) * gr.channels + lane) * gr.bps;
    let ch = params.channel(c);
    decode_log_boost_sample(gr.read_sample(off), ch, 1.0 / ch.gamma)
}

#[inline]
fn sample_gm_bilin(
    gr: &PixelReader<'_>,
    tx: BilinTap,
    ty: BilinTap,
    c: usize,
    params: &GainMapParams,
    u8_lut: &[[f32; 256]; 3],
) -> f32 {
    let v00 = sample_gm_log_boost(gr, tx.i0, ty.i0, c, params, u8_lut);
    if tx.i0 == tx.i1 && ty.i0 == ty.i1 {
        return v00;
    }
    let v10 = sample_gm_log_boost(gr, tx.i1, ty.i0, c, params, u8_lut);
    let v01 = sample_gm_log_boost(gr, tx.i0, ty.i1, c, params, u8_lut);
    let v11 = sample_gm_log_boost(gr, tx.i1, ty.i1, c, params, u8_lut);
    let top = v00 + (v10 - v00) * tx.t;
    let bot = v01 + (v11 - v01) * tx.t;
    top + (bot - top) * ty.t
}

/// Apply a decoded gain-map raster and [`GainMapParams`] in place to a
/// straight-alpha linear `RGBA_F32` buffer (compatible with `ImageIR` /
/// `ImageViewF32`) at `target_headroom_log2` under `budget`.
pub fn apply_gain_map_rgba_f32(
    dims: (u32, u32),
    base_linear_rgba: &mut [[f32; 4]],
    gain_map_image: &DecodedImage,
    params: &GainMapParams,
    target_headroom_log2: f32,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    let (bw_u32, bh_u32) = dims;
    let px = budget.check_dimensions(bw_u32, bh_u32)?;
    if base_linear_rgba.len() as u64 != px {
        return Err(ImgError::malformed_bounds(
            "apply_gain_map_rgba_f32 buffer length mismatch",
            None,
            px,
            base_linear_rgba.len() as u64,
        ));
    }
    let w = params.weight_for_headroom(target_headroom_log2)?;
    let gr = PixelReader::new(gain_map_image, "gain_map")?;
    let _ = budget.check_dimensions(gain_map_image.spec.width, gain_map_image.spec.height)?;
    if w == 0.0 {
        for p in base_linear_rgba.iter_mut() {
            for c in &mut p[..3] {
                *c = if c.is_finite() && *c > 0.0 { *c } else { 0.0 };
            }
        }
        return Ok(());
    }

    let bw = bw_u32 as usize;
    let bh = bh_u32 as usize;
    let gw = gain_map_image.spec.width as usize;
    let gh = gain_map_image.spec.height as usize;
    let tap_bytes = ((bw + bh) as u64)
        .checked_mul(core::mem::size_of::<BilinTap>() as u64)
        .ok_or_else(|| ImgError::overflow("ultrahdr_tap_bytes", None, None))?;
    budget.check_alloc_bytes(tap_bytes)?;
    let x_taps = build_bilin_taps(bw, gw, budget)?;
    let y_taps = build_bilin_taps(bh, gh, budget)?;
    let u8_lut = build_log_boost_u8_lut(params);
    let signed_w = if params.negate_log_boost { -w } else { w };
    let multi = params.is_multichannel || gr.channels >= 3;
    let chs = [params.channel(0), params.channel(1), params.channel(2)];

    for (y, &ty) in y_taps.iter().enumerate() {
        let row = &mut base_linear_rgba[y * bw..(y + 1) * bw];
        if !multi {
            let kb = chs[0].base_offset;
            let ka = chs[0].alternate_offset;
            for (px_out, &tx) in row.iter_mut().zip(&x_taps) {
                let lb = sample_gm_bilin(&gr, tx, ty, 0, params, &u8_lut);
                let boost = (lb * signed_w).exp2();
                for c in &mut px_out[..3] {
                    let b = if c.is_finite() && *c > 0.0 { *c } else { 0.0 };
                    let v = (b + kb) * boost - ka;
                    *c = if v.is_finite() { v.max(0.0) } else { f32::MAX };
                }
            }
        } else {
            for (px_out, &tx) in row.iter_mut().zip(&x_taps) {
                for c in 0..3 {
                    let lb = sample_gm_bilin(&gr, tx, ty, c, params, &u8_lut);
                    let boost = (lb * signed_w).exp2();
                    let raw = px_out[c];
                    let b = if raw.is_finite() && raw > 0.0 {
                        raw
                    } else {
                        0.0
                    };
                    let v = (b + chs[c].base_offset) * boost - chs[c].alternate_offset;
                    px_out[c] = if v.is_finite() { v.max(0.0) } else { f32::MAX };
                }
            }
        }
    }
    Ok(())
}

/// Reconstruct a linear `RGBA_F32` HDR [`DecodedImage`] from a base image carrying
/// an attached [`GainMap`] (JPEG, AVIF, or JXL) at `target_headroom_log2`.
pub fn reconstruct_hdr(
    base: &DecodedImage,
    target_headroom_log2: f32,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    reconstruct_hdr_with_options(
        base,
        &HdrReconstructOptions {
            target_headroom_log2,
            alternate_primaries: None,
        },
        budget,
    )
}

/// Reconstruct a linear `RGBA_F32` HDR [`DecodedImage`] from a base image carrying
/// an attached [`GainMap`] with explicit [`HdrReconstructOptions`] and `budget`.
pub fn reconstruct_hdr_with_options(
    base: &DecodedImage,
    opts: &HdrReconstructOptions,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    budget.validate()?;
    let Some(ref gm) = base.gain_map else {
        return Err(ImgError::malformed(
            "reconstruct_hdr requires a DecodedImage with an attached GainMap",
            None,
        ));
    };
    let params = resolve_gain_map_params(gm, budget)?;
    let w = params.weight_for_headroom(opts.target_headroom_log2)?;
    let br = PixelReader::new(base, "base")?;
    let bw_u32 = base.spec.width;
    let bh_u32 = base.spec.height;
    let px = budget.check_dimensions(bw_u32, bh_u32)?;
    let out_bytes_u64 = px
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("ultrahdr_out_bytes", Some(px), Some(16)))?;
    budget.check_alloc_bytes(out_bytes_u64)?;
    let out_bytes = usize::try_from(out_bytes_u64)
        .map_err(|_| ImgError::overflow("ultrahdr_out_usize", Some(out_bytes_u64), None))?;

    let (out_primaries, cs_mat) = if !params.use_base_color_space
        && let Some(alt_p) = opts.alternate_primaries
    {
        (alt_p, primaries_matrix(base.spec.color.primaries, alt_p)?)
    } else {
        (base.spec.color.primaries, None)
    };

    let gm_img = if w > 0.0 {
        Some(decode_gain_map_image(gm, budget)?)
    } else {
        None
    };

    let bw = bw_u32 as usize;
    let bh = bh_u32 as usize;
    let gm_held = gm_img.as_ref().map_or(0u64, |g| g.data.len() as u64);
    let tap_bytes = if gm_img.is_some() {
        ((bw + bh) as u64)
            .checked_mul(core::mem::size_of::<BilinTap>() as u64)
            .ok_or_else(|| ImgError::overflow("ultrahdr_tap_bytes", None, None))?
    } else {
        0
    };
    let peak = out_bytes_u64
        .checked_add(gm_held)
        .and_then(|v| v.checked_add(tap_bytes))
        .ok_or_else(|| ImgError::overflow("ultrahdr_reconstruct_peak", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut out = alloc_vec_zeroed(out_bytes, 0u8, budget)?;
    let srgb_lut = build_srgb_u8_lut();
    let has_alpha = matches!(
        base.spec.format.layout,
        ChannelLayout::GrayAlpha | ChannelLayout::Rgba
    );

    if let Some(ref gimg) = gm_img {
        let gr = PixelReader::new(gimg, "gain_map")?;
        let x_taps = build_bilin_taps(bw, gimg.spec.width as usize, budget)?;
        let y_taps = build_bilin_taps(bh, gimg.spec.height as usize, budget)?;
        let u8_lut = build_log_boost_u8_lut(&params);
        let signed_w = if params.negate_log_boost { -w } else { w };
        let multi = params.is_multichannel || gr.channels >= 3;
        let chs = [params.channel(0), params.channel(1), params.channel(2)];

        for (y, &ty) in y_taps.iter().enumerate() {
            let row_out = &mut out[y * bw * 16..(y + 1) * bw * 16];
            for (x, &tx) in x_taps.iter().enumerate() {
                let mut p = br.read_linear_rgba(x, y, Some(&srgb_lut));
                if let Some(m) = cs_mat {
                    let (r, g, b) = (p[0], p[1], p[2]);
                    p[0] = (m[0][0] * r + m[0][1] * g + m[0][2] * b).max(0.0);
                    p[1] = (m[1][0] * r + m[1][1] * g + m[1][2] * b).max(0.0);
                    p[2] = (m[2][0] * r + m[2][1] * g + m[2][2] * b).max(0.0);
                }
                if !multi {
                    let lb = sample_gm_bilin(&gr, tx, ty, 0, &params, &u8_lut);
                    let boost = (lb * signed_w).exp2();
                    let kb = chs[0].base_offset;
                    let ka = chs[0].alternate_offset;
                    for c in &mut p[..3] {
                        let v = (*c + kb) * boost - ka;
                        *c = if v.is_finite() { v.max(0.0) } else { f32::MAX };
                    }
                } else {
                    for c in 0..3 {
                        let lb = sample_gm_bilin(&gr, tx, ty, c, &params, &u8_lut);
                        let boost = (lb * signed_w).exp2();
                        let v = (p[c] + chs[c].base_offset) * boost - chs[c].alternate_offset;
                        p[c] = if v.is_finite() { v.max(0.0) } else { f32::MAX };
                    }
                }
                let dst = &mut row_out[x * 16..x * 16 + 16];
                dst[0..4].copy_from_slice(&p[0].to_ne_bytes());
                dst[4..8].copy_from_slice(&p[1].to_ne_bytes());
                dst[8..12].copy_from_slice(&p[2].to_ne_bytes());
                dst[12..16].copy_from_slice(&p[3].to_ne_bytes());
            }
        }
    } else {
        for y in 0..bh {
            let row_out = &mut out[y * bw * 16..(y + 1) * bw * 16];
            for x in 0..bw {
                let mut p = br.read_linear_rgba(x, y, Some(&srgb_lut));
                if let Some(m) = cs_mat {
                    let (r, g, b) = (p[0], p[1], p[2]);
                    p[0] = (m[0][0] * r + m[0][1] * g + m[0][2] * b).max(0.0);
                    p[1] = (m[1][0] * r + m[1][1] * g + m[1][2] * b).max(0.0);
                    p[2] = (m[2][0] * r + m[2][1] * g + m[2][2] * b).max(0.0);
                }
                let dst = &mut row_out[x * 16..x * 16 + 16];
                dst[0..4].copy_from_slice(&p[0].to_ne_bytes());
                dst[4..8].copy_from_slice(&p[1].to_ne_bytes());
                dst[8..12].copy_from_slice(&p[2].to_ne_bytes());
                dst[12..16].copy_from_slice(&p[3].to_ne_bytes());
            }
        }
    }

    let mut spec = ImageSpec::new(bw_u32, bh_u32, PixelFormat::RGBA_F32)?;
    spec.color = ColorInfo {
        primaries: out_primaries,
        transfer: TransferFn::Linear,
        alpha: if has_alpha {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        cicp: None,
        icc_profile: None,
    };
    spec.orientation = base.spec.orientation;
    spec.exif = base.spec.exif.clone();
    spec.has_gain_map = false;
    DecodedImage::new(spec, base.capabilities, out)
}
