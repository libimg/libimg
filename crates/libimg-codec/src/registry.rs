//! Static, zero-allocation [`CodecDescriptor`] registry and [`CodecCapabilities`]
//! unifying built-in [`CodecFormat`] metadata, probing, preflight, decode, encode,
//! sequence, and streaming dispatch with [`CodecPlugin`].
//!
//! All built-in formats are declared once in the `define_formats!` table below.
//! To keep `wasm32` `minimal` LTO tree-shaking tight, the macro emits **separate**
//! metadata (`FORMAT_DESCRIPTORS`) and operation dispatch tables/functions
//! (decode, encode, sequence, stream, preflight) gated by `#[cfg(feature = "...")]`,
//! so callers that only inspect metadata or decode still images never pull in
//! disabled codecs, multi-frame sequence codecs, or streaming adapters. All
//! codec entropy inner loops remain direct and monomorphized.

use std::fmt;
use std::io::Write;
use std::ops::{BitAnd, BitOr, BitOrAssign};

use libimg_core::{
    BitDepth, ChannelLayout, CodecInfo, CodecOrigin, DecodeCapabilities, FormatProbe, ImageSpec,
    ImgError, ImgResult, PixelFormat, ResourceBudget, SampleType, SeekTier,
};

use crate::preflight::{self, ContainerKind, PreflightHints, PreflightReport, is_avif_brand};
use crate::sequence::ImageSequence;
use crate::sink::RowSink;
use crate::stream::StreamEncoderSink;
use crate::{CodecFormat, CodecPlugin, DecodedImage, GainMap, PreflightedBytes};

/// Compact, zero-dependency capability bitflags shared by built-in
/// [`CodecDescriptor`] entries and runtime [`CodecPlugin`] implementations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CodecCapabilities(u32);

impl CodecCapabilities {
    pub const NONE: Self = Self(0);
    pub const DECODE: Self = Self(1 << 0);
    pub const ENCODE: Self = Self(1 << 1);
    pub const SEQUENCE_DECODE: Self = Self(1 << 2);
    pub const SEQUENCE_ENCODE: Self = Self(1 << 3);
    pub const ANIMATED: Self = Self(1 << 4);
    pub const HDR: Self = Self(1 << 5);
    pub const RAW_MOSAIC: Self = Self(1 << 6);
    pub const STREAMING: Self = Self(1 << 7);
    pub const STREAM_DECODE: Self = Self(1 << 8);
    pub const STREAM_ENCODE: Self = Self(1 << 9);
    pub const SEEKABLE_STREAM_DECODE: Self = Self(1 << 10);
    pub const ALPHA: Self = Self(1 << 11);
    pub const ICC: Self = Self(1 << 12);
    pub const EXIF: Self = Self(1 << 13);
    pub const XMP: Self = Self(1 << 14);
    pub const GAIN_MAP: Self = Self(1 << 15);
    pub const SIMD_DECODE: Self = Self(1 << 16);
    pub const ROI: Self = Self(1 << 17);

    const ALL_BITS: u32 = (1 << 18) - 1;
    const RUNTIME_OPS_BITS: u32 = Self::DECODE.0
        | Self::ENCODE.0
        | Self::SEQUENCE_DECODE.0
        | Self::SEQUENCE_ENCODE.0
        | Self::STREAM_DECODE.0
        | Self::STREAM_ENCODE.0
        | Self::SEEKABLE_STREAM_DECODE.0
        | Self::SIMD_DECODE.0;

    /// Raw bit representation.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Construct from raw bits, masking off unknown bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL_BITS)
    }

    /// Return `true` when no capability flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Return `true` when every flag in `other` is set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// `const`-compatible bitwise union.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Derive baseline [`CodecCapabilities`] from `CodecInfo` / plugin manifest fields.
    #[inline]
    pub const fn from_decode_caps(
        can_decode: bool,
        can_encode: bool,
        caps: &DecodeCapabilities,
    ) -> Self {
        let mut bits = 0u32;
        if can_decode {
            bits |= Self::DECODE.0;
        }
        if can_encode {
            bits |= Self::ENCODE.0;
        }
        if caps.supports_streaming {
            bits |= Self::STREAMING.0;
        }
        if caps.supports_roi {
            bits |= Self::ROI.0;
        }
        Self(bits)
    }

    #[inline]
    const fn active_for(self, enabled: bool, encode_enabled: bool, simd_enabled: bool) -> Self {
        if !enabled {
            return Self(self.0 & !Self::RUNTIME_OPS_BITS);
        }
        let mut bits = self.0;
        if !encode_enabled {
            bits &= !(Self::ENCODE.0 | Self::SEQUENCE_ENCODE.0 | Self::STREAM_ENCODE.0);
        }
        if !simd_enabled {
            bits &= !Self::SIMD_DECODE.0;
        }
        Self(bits)
    }
}

impl BitOr for CodecCapabilities {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for CodecCapabilities {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for CodecCapabilities {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl fmt::Debug for CodecCapabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const NAMES: &[(CodecCapabilities, &str)] = &[
            (CodecCapabilities::DECODE, "DECODE"),
            (CodecCapabilities::ENCODE, "ENCODE"),
            (CodecCapabilities::SEQUENCE_DECODE, "SEQUENCE_DECODE"),
            (CodecCapabilities::SEQUENCE_ENCODE, "SEQUENCE_ENCODE"),
            (CodecCapabilities::ANIMATED, "ANIMATED"),
            (CodecCapabilities::HDR, "HDR"),
            (CodecCapabilities::RAW_MOSAIC, "RAW_MOSAIC"),
            (CodecCapabilities::STREAMING, "STREAMING"),
            (CodecCapabilities::STREAM_DECODE, "STREAM_DECODE"),
            (CodecCapabilities::STREAM_ENCODE, "STREAM_ENCODE"),
            (
                CodecCapabilities::SEEKABLE_STREAM_DECODE,
                "SEEKABLE_STREAM_DECODE",
            ),
            (CodecCapabilities::ALPHA, "ALPHA"),
            (CodecCapabilities::ICC, "ICC"),
            (CodecCapabilities::EXIF, "EXIF"),
            (CodecCapabilities::XMP, "XMP"),
            (CodecCapabilities::GAIN_MAP, "GAIN_MAP"),
            (CodecCapabilities::SIMD_DECODE, "SIMD_DECODE"),
            (CodecCapabilities::ROI, "ROI"),
        ];
        f.write_str("CodecCapabilities(")?;
        let mut first = true;
        for &(flag, name) in NAMES {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("NONE")?;
        }
        f.write_str(")")
    }
}

/// Declarative pixel-format acceptance and conversion policy for built-in encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EncodePixelPolicy {
    /// Interleaved `RGBA8` only (e.g. GIF).
    Rgba8Only,
    /// Interleaved `RGB8` or `RGBA8` (e.g. QOI).
    RgbOrRgba8,
    /// Interleaved `U8` in `Gray`/`GrayAlpha`/`Rgb`/`Rgba`.
    AnyInterleaved8,
    /// Interleaved `U8` or `U16` in `Gray`/`GrayAlpha`/`Rgb`/`Rgba`.
    AnyInterleaved8Or16 { full_range_u16: bool },
    /// Interleaved `U8`/`U16` (all 4 standard layouts) or `F32` (`Gray`/`Rgb`/`Rgba`).
    Interleaved8Or16OrF32,
    /// Interleaved `F32` (and optionally `F16`) in `Rgb`/`Rgba` (linear HDR).
    FloatRgbOrRgba { allow_f16: bool },
    /// Interleaved `RGBA16` only (full-range `B16`, e.g. farbfeld).
    Rgba16Only,
    /// Interleaved `RGBA` in `(U8, B8)`, `(F16, B16)`, or `(F32, B32)` (e.g. DDS).
    Rgba8OrFloat,
    /// Interleaved `(U8, B8)` in `Gray`/`Rgb`/`Rgba` (e.g. JPEG).
    GrayRgbOrRgba8,
    /// No automatic caller-side pixel conversion (RAW/DNG/decode-only formats).
    Passthrough,
}

impl EncodePixelPolicy {
    /// Return `true` when `fmt` can be passed to the encoder without converting
    /// sample type or channel layout (sub-16-bit `U16` scaling is checked
    /// separately via [`Self::requires_full_range_u16`]).
    pub const fn accepts(self, fmt: PixelFormat) -> bool {
        if matches!(self, Self::Passthrough) {
            return true;
        }
        if fmt.is_planar {
            return false;
        }
        let is_std4 = matches!(
            fmt.layout,
            ChannelLayout::Gray
                | ChannelLayout::GrayAlpha
                | ChannelLayout::Rgb
                | ChannelLayout::Rgba
        );
        let is_rgb_rgba = matches!(fmt.layout, ChannelLayout::Rgb | ChannelLayout::Rgba);
        match self {
            Self::Rgba8Only => {
                matches!(fmt.sample_type, SampleType::U8)
                    && matches!(fmt.layout, ChannelLayout::Rgba)
            }
            Self::RgbOrRgba8 => matches!(fmt.sample_type, SampleType::U8) && is_rgb_rgba,
            Self::AnyInterleaved8 => matches!(fmt.sample_type, SampleType::U8) && is_std4,
            Self::AnyInterleaved8Or16 { .. } => {
                matches!(fmt.sample_type, SampleType::U8 | SampleType::U16) && is_std4
            }
            Self::Interleaved8Or16OrF32 => match fmt.sample_type {
                SampleType::U8 | SampleType::U16 => is_std4,
                SampleType::F32 => matches!(
                    fmt.layout,
                    ChannelLayout::Gray | ChannelLayout::Rgb | ChannelLayout::Rgba
                ),
                SampleType::F16 => false,
            },
            Self::FloatRgbOrRgba { allow_f16 } => {
                is_rgb_rgba
                    && (matches!(fmt.sample_type, SampleType::F32)
                        || (allow_f16 && matches!(fmt.sample_type, SampleType::F16)))
            }
            Self::Rgba16Only => {
                matches!(fmt.sample_type, SampleType::U16)
                    && matches!(fmt.layout, ChannelLayout::Rgba)
            }
            Self::Rgba8OrFloat => {
                matches!(fmt.layout, ChannelLayout::Rgba)
                    && matches!(
                        (fmt.sample_type, fmt.bit_depth),
                        (SampleType::U8, BitDepth::B8)
                            | (SampleType::F16, BitDepth::B16)
                            | (SampleType::F32, BitDepth::B32)
                    )
            }
            Self::GrayRgbOrRgba8 => {
                matches!(fmt.sample_type, SampleType::U8)
                    && matches!(fmt.bit_depth, BitDepth::B8)
                    && matches!(
                        fmt.layout,
                        ChannelLayout::Gray | ChannelLayout::Rgb | ChannelLayout::Rgba
                    )
            }
            Self::Passthrough => true,
        }
    }

    /// Return `true` when sub-16-bit `U16` samples (e.g. 10-bit `0..=1023`) must
    /// be scaled to full-range `BitDepth::B16` (`0..=65535`) before encoding.
    #[inline]
    pub const fn requires_full_range_u16(self) -> bool {
        matches!(
            self,
            Self::AnyInterleaved8Or16 {
                full_range_u16: true
            } | Self::Interleaved8Or16OrF32
                | Self::Rgba16Only
        )
    }

    /// Return the target [`PixelFormat`] to convert `src` into when
    /// `!self.accepts(src)`.
    #[inline]
    pub const fn fallback_format(self, src: PixelFormat) -> PixelFormat {
        match self {
            Self::FloatRgbOrRgba { .. } => PixelFormat::RGBA_F32,
            Self::Rgba16Only => PixelFormat::RGBA16,
            Self::Rgba8OrFloat if matches!(src.sample_type, SampleType::F32) => {
                PixelFormat::RGBA_F32
            }
            Self::GrayRgbOrRgba8
                if matches!(src.layout, ChannelLayout::Gray | ChannelLayout::GrayAlpha) =>
            {
                PixelFormat::GRAY8
            }
            Self::GrayRgbOrRgba8 => PixelFormat::RGB8,
            _ => PixelFormat::RGBA8,
        }
    }
}

/// Static, zero-allocation descriptor for a built-in [`CodecFormat`].
///
/// Operation entrypoints are exposed as methods backed by separate static
/// dispatch tables generated from the same single format table so unused
/// subsystems (such as multi-frame sequence or streaming decode) are
/// dead-code-eliminated under `wasm32` LTO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecDescriptor {
    pub format: CodecFormat,
    pub id: &'static str,
    pub display_name: &'static str,
    pub mime_type: &'static str,
    pub container: ContainerKind,
    /// Filename extensions recognized by [`CodecFormat::from_extension`].
    pub extensions: &'static [&'static str],
    /// Extensions advertised in [`FormatProbe`] via [`Self::to_codec_info`].
    pub probe_extensions: &'static [&'static str],
    /// Additional registry ID aliases recognized by [`CodecFormat::from_id`].
    pub id_aliases: &'static [&'static str],
    pub magic_offset: u64,
    pub magic_bytes: &'static [u8],
    pub magic_mask: Option<&'static [u8]>,
    pub priority: i32,
    pub decode_capabilities: DecodeCapabilities,
    /// Intrinsic format capabilities independent of active Cargo feature flags.
    pub format_capabilities: CodecCapabilities,
    /// Active capabilities gated by `libimg-codec`'s enabled Cargo features.
    pub capabilities: CodecCapabilities,
    pub encode_policy: EncodePixelPolicy,
    /// `true` when this format's Cargo feature is enabled in `libimg-codec`.
    pub enabled: bool,
    /// `true` when this format may be selected by generic `CodecRegistry::probe_bytes`
    /// fallback (false for `Raw`, whose `II*\0` magic overlaps TIFF/DNG).
    pub allow_magic_probe_fallback: bool,
    /// `true` when `ContainerKind` routing should inspect this descriptor before
    /// falling back to `CodecRegistry::probe_bytes` (shared TIFF, footer-sniffed
    /// TGA, multi-magic HDR, multi-brand ISOBMFF/AVIF, non-TIFF camera RAW).
    pub direct_container_route: bool,
}

const fn dcaps(
    seek_tier: SeekTier,
    supports_roi: bool,
    supports_streaming: bool,
    max_bit_depth: u8,
    shrink_scales: u8,
) -> DecodeCapabilities {
    DecodeCapabilities {
        seek_tier,
        tile_grid: None,
        tile_shape: None,
        supports_roi,
        supports_streaming,
        max_bit_depth,
        subband_parallelism: 1,
        shrink_scales,
        sparse_zero_tiles: false,
        early_abort_scanline: true,
        min_working_set_bytes: 0,
    }
}

type DecodeFn = fn(&[u8], &ResourceBudget) -> ImgResult<DecodedImage>;
type DecodePreflightedFn =
    fn(&[u8], &ResourceBudget, &PreflightReport, PreflightHints, bool) -> ImgResult<DecodedImage>;
type EncodeSliceFn = fn(&ImageSpec, &[u8], Option<&GainMap>, &ResourceBudget) -> ImgResult<Vec<u8>>;
type DecodeSeqFn = fn(&[u8], &ResourceBudget, bool) -> ImgResult<ImageSequence>;
type EncodeSeqFn = fn(&ImageSequence, &ResourceBudget) -> ImgResult<Vec<u8>>;
type PreflightFn =
    fn(&[u8], bool, &ResourceBudget, Option<&mut PreflightHints>) -> ImgResult<PreflightReport>;
type ContainerMatchFn = fn(ContainerKind, &[u8]) -> bool;
type StreamSeqCheckFn = fn(&[u8]) -> bool;
type StreamWireLenFn = fn(Option<&[u8]>, &PreflightReport, u64) -> ImgResult<()>;
type StreamBudgetFn =
    fn(&ImageSpec, &DecodeCapabilities, Option<u64>, &ResourceBudget) -> ImgResult<()>;

// --- Thin per-format container/stream/preflight adapters (zero entropy overhead) ---

/// Byte offset of the `interlace` field inside a validated PNG header
/// (`8` sig + `4` len + `4` `"IHDR"` + `4` width + `4` height + `4` depth/color/comp/filter).
#[cfg(feature = "png")]
const PNG_IHDR_INTERLACE_OFFSET: usize = 28;

#[cfg(feature = "png")]
fn png_can_stream_seq(head: &[u8]) -> bool {
    head.get(PNG_IHDR_INTERLACE_OFFSET) != Some(&1)
}

#[cfg(any(feature = "pnm", feature = "qoi", feature = "farbfeld"))]
fn always_stream_seq(_head: &[u8]) -> bool {
    true
}

#[cfg(feature = "pnm")]
fn pnm_check_wire_len(
    magic: Option<&[u8]>,
    preflight: &PreflightReport,
    total_len: u64,
) -> ImgResult<()> {
    let min_wire_bytes = match magic {
        Some(b"P5" | b"P6" | b"P7") => Some(preflight.estimated_live_bytes),
        Some(b"P4") => match (preflight.width, preflight.height) {
            (Some(w), Some(h)) => Some(
                u64::from(w)
                    .div_ceil(8)
                    .checked_mul(u64::from(h))
                    .ok_or_else(|| {
                        ImgError::overflow("p4_wire_bytes", Some(u64::from(w)), Some(u64::from(h)))
                    })?,
            ),
            _ => None,
        },
        _ => None,
    };
    if let Some(min_wire) = min_wire_bytes {
        let data_offset = preflight.metadata_bytes;
        let available = total_len.saturating_sub(data_offset);
        if available < min_wire {
            return Err(ImgError::malformed_bounds(
                "truncated PNM/PAM raster payload",
                Some(data_offset),
                min_wire,
                available,
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "qoi")]
fn qoi_check_wire_len(
    _magic: Option<&[u8]>,
    preflight: &PreflightReport,
    total_len: u64,
) -> ImgResult<()> {
    if let (Some(w), Some(h)) = (preflight.width, preflight.height) {
        // QOI has a 14-byte header, 8-byte end marker, and QOI_OP_RUN encodes
        // at most 62 pixels per byte.
        const QOI_OVERHEAD_BYTES: u64 = 14 + 8;
        const QOI_MAX_RUN_PIXELS: u64 = 62;
        let pixels = u64::from(w).checked_mul(u64::from(h)).ok_or_else(|| {
            ImgError::overflow(
                "qoi_min_wire_pixels",
                Some(u64::from(w)),
                Some(u64::from(h)),
            )
        })?;
        let min_wire = QOI_OVERHEAD_BYTES + pixels.div_ceil(QOI_MAX_RUN_PIXELS);
        if total_len < min_wire {
            return Err(ImgError::malformed_bounds(
                "truncated QOI stream",
                Some(total_len),
                min_wire,
                total_len,
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "farbfeld")]
fn farbfeld_check_wire_len(
    _magic: Option<&[u8]>,
    preflight: &PreflightReport,
    total_len: u64,
) -> ImgResult<()> {
    if preflight.width.is_some() {
        const FARBFELD_HEADER_BYTES: u64 = 16;
        let expected = preflight.estimated_live_bytes;
        let available = total_len.saturating_sub(FARBFELD_HEADER_BYTES);
        if total_len < FARBFELD_HEADER_BYTES || available < expected {
            return Err(ImgError::malformed_bounds(
                "truncated farbfeld pixel payload",
                Some(FARBFELD_HEADER_BYTES),
                expected,
                available,
            ));
        }
        if available > expected {
            return Err(ImgError::malformed_bounds(
                "trailing bytes after farbfeld pixel payload",
                Some(FARBFELD_HEADER_BYTES.saturating_add(expected)),
                expected,
                available,
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "png")]
fn png_check_stream_budget(
    spec: &ImageSpec,
    _capabilities: &DecodeCapabilities,
    known_len: Option<u64>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let out_bytes_u64 = spec.buffer_bytes()? as u64;
    let row_bytes = spec.row_bytes()?;
    let total_frame_bytes = out_bytes_u64
        .checked_mul(u64::from(spec.frame_count.max(1)))
        .ok_or_else(|| {
            ImgError::overflow(
                "png_total_frame_bytes",
                Some(out_bytes_u64),
                Some(u64::from(spec.frame_count)),
            )
        })?;
    budget.check_alloc_bytes(total_frame_bytes)?;
    let peak_with_scratch = out_bytes_u64
        .checked_add((row_bytes as u64).saturating_mul(4))
        .ok_or_else(|| ImgError::overflow("png_peak_bytes", Some(out_bytes_u64), None))?;
    budget.check_alloc_bytes(peak_with_scratch)?;
    if out_bytes_u64 > 64 * 1024 {
        let upper_compressed = known_len
            .unwrap_or(budget.max_bytes_read)
            .min(budget.max_bytes_read)
            .max(1);
        budget.check_decompressed_ratio(upper_compressed, out_bytes_u64)?;
    }
    Ok(())
}

#[cfg(feature = "tiff")]
fn tiff_check_stream_budget(
    spec: &ImageSpec,
    capabilities: &DecodeCapabilities,
    _known_len: Option<u64>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let out_bytes_u64 = spec.buffer_bytes()? as u64;
    // TiffStripDecoder retains one decoded strip buffer while filling `out`.
    let peak_with_strip = out_bytes_u64
        .checked_add(capabilities.min_working_set_bytes)
        .ok_or_else(|| {
            ImgError::overflow(
                "tiff_stream_peak_bytes",
                Some(out_bytes_u64),
                Some(capabilities.min_working_set_bytes),
            )
        })?;
    budget.check_alloc_bytes(peak_with_strip)
}

fn match_raw_container(container: ContainerKind, src: &[u8]) -> bool {
    #[cfg(feature = "raw")]
    {
        container == ContainerKind::Raw
            || (container == ContainerKind::Tiff && libimg_raw::looks_like_camera_raw(src))
    }
    #[cfg(not(feature = "raw"))]
    {
        let _ = (container, src);
        false
    }
}

fn match_dng_container(container: ContainerKind, src: &[u8]) -> bool {
    #[cfg(feature = "dng")]
    {
        container == ContainerKind::Tiff && libimg_raw::looks_like_dng(src)
    }
    #[cfg(not(feature = "dng"))]
    {
        let _ = (container, src);
        false
    }
}

fn match_avif_container(container: ContainerKind, src: &[u8]) -> bool {
    container == ContainerKind::Isobmff && is_avif_brand(src)
}

#[cfg(feature = "raw")]
fn decode_raw_entry(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    if libimg_raw::has_non_tiff_camera_raw_magic(src) || libimg_raw::looks_like_camera_raw(src) {
        crate::raw_codec::decode_camera_raw(src, budget)
    } else {
        Err(ImgError::unsupported(
            "headerless RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer (expected CR2/CR3/NEF/ARW/ORF/RW2/RAF container)",
            None,
        ))
    }
}

#[cfg(feature = "raw")]
fn decode_raw_preflighted_entry(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    hints: PreflightHints,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    if hints.tiff_is_camera_raw
        || libimg_raw::has_non_tiff_camera_raw_magic(src)
        || (report.container != ContainerKind::Tiff && libimg_raw::looks_like_camera_raw(src))
    {
        crate::raw_codec::decode_camera_raw_preflighted(src, budget, report, simd_enabled)
    } else {
        Err(ImgError::unsupported(
            "headerless RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer (expected CR2/CR3/NEF/ARW/ORF/RW2/RAF container)",
            None,
        ))
    }
}

#[cfg(feature = "avif")]
fn encode_avif_entry(
    spec: &ImageSpec,
    data: &[u8],
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let mut opts = crate::avif_codec::AvifEncodeOptions::default();
    if spec.format.sample_type == SampleType::U16 {
        opts.bit_depth = crate::avif_codec::AvifBitDepth::Ten;
    }
    crate::avif_codec::encode_avif_with_budget(spec, data, opts, gain_map, budget)
}

#[cfg(feature = "jpeg_encode")]
fn encode_jpeg_entry(
    spec: &ImageSpec,
    data: &[u8],
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    crate::jpeg_codec::encode_jpeg_with_budget(
        spec,
        data,
        crate::jpeg_codec::JpegEncodeOptions::default(),
        gain_map.filter(|gm| gm.image_format == crate::GainMapImageFormat::Jpeg),
        budget,
    )
}

macro_rules! caps {
    ($($flag:ident)|+) => {
        CodecCapabilities::NONE $(.union(CodecCapabilities::$flag))+
    };
}

macro_rules! cfg_opt {
    ($feat:literal, $expr:expr) => {{
        #[cfg(feature = $feat)]
        {
            Some($expr)
        }
        #[cfg(not(feature = $feat))]
        {
            None
        }
    }};
}

macro_rules! emit_feature_macro {
    ($d:tt, $(($variant:ident, $feat:literal)),* $(,)?) => {
        /// Evaluate `cfg!(feature = "<format>")` for a [`CodecFormat`] in the
        /// **calling** crate (preserving Cargo feature-profile isolation under
        /// workspace feature unification, e.g. in `libimg-wasm`).
        ///
        /// Calling crates must declare all 19 format feature names (including
        /// `jxl` when `libimg-codec/jxl` is enabled) in their own `Cargo.toml`
        /// (`[features]`) to avoid `unexpected_cfgs` warnings.
        #[macro_export]
        macro_rules! codec_feature_enabled {
            ($d format:expr) => {
                match $d format {
                    $($crate::CodecFormat::$variant => cfg!(feature = $feat),)*
                }
            };
        }
    };
}

macro_rules! count_formats {
    ($($(#[$attr:meta])* $variant:ident),* $(,)?) => {
        [$($(#[$attr])* { let _ = CodecFormat::$variant; }),*].len()
    };
}

macro_rules! define_formats {
    (@dollar($d:tt); $(
        $(#[$attr:meta])*
        $variant:ident {
            feature: $feat:literal,
            encode_enabled: $enc_enabled:expr,
            id: $id:literal,
            display_name: $display:literal,
            mime_type: $mime:literal,
            container: $container:expr,
            extensions: $exts:expr,
            probe_extensions: $probe_exts:expr,
            id_aliases: $aliases:expr,
            magic_offset: $magic_off:expr,
            magic_bytes: $magic:expr,
            magic_mask: $mask:expr,
            priority: $priority:expr,
            decode_caps: $dcaps:expr,
            caps: $caps:expr,
            encode_policy: $enc_policy:expr,
            allow_magic_probe_fallback: $allow_fallback:expr,
            direct_container_route: $direct_route:expr,
            container_match: $container_match:expr,
            preflight: $preflight:expr,
            decode: $decode:expr,
            decode_preflighted: $decode_pf:expr,
            decode_err: $decode_err:expr,
            encode: $encode:expr,
            encode_err: $encode_err:expr,
            decode_seq: $decode_seq:expr,
            decode_seq_err: $decode_seq_err:expr,
            encode_seq: $encode_seq:expr,
            stream_seq_check: $stream_seq:expr,
            stream_wire_len: $stream_wire:expr,
            stream_budget: $stream_budget:expr,
            $(stream_encode: |$w:ident| $stream_enc:expr,)?
        }
    ),* $(,)?) => {
        const FORMAT_COUNT: usize = count_formats!($($(#[$attr])* $variant),*);

        /// Tiny `const` tables so hot/WASM-minimal lookups (`id`, `from_id`,
        /// `from_extension`, `preflight`, `resolve_container_format`) do not
        /// retain unused `display_name`/`mime_type`/`magic` metadata from
        /// [`FORMAT_DESCRIPTORS`] under LTO.
        pub(crate) const FORMAT_IDS: [&str; FORMAT_COUNT] = [$($(#[$attr])* $id),*];
        pub(crate) const FORMAT_LIST: [CodecFormat; FORMAT_COUNT] = [$($(#[$attr])* CodecFormat::$variant),*];
        const FORMAT_ENABLED: [bool; FORMAT_COUNT] = [$($(#[$attr])* cfg!(feature = $feat)),*];
        const FORMAT_CONTAINERS: [ContainerKind; FORMAT_COUNT] = [$($(#[$attr])* $container),*];
        const FORMAT_EXTENSIONS: [&[&str]; FORMAT_COUNT] = [$($(#[$attr])* $exts),*];
        const FORMAT_ALIASES: [&[&str]; FORMAT_COUNT] = [$($(#[$attr])* $aliases),*];

        const FORMAT_DESCRIPTOR_CONST: [CodecDescriptor; FORMAT_COUNT] = [
            $(
                $(#[$attr])*
                CodecDescriptor {
                    format: CodecFormat::$variant,
                    id: $id,
                    display_name: $display,
                    mime_type: $mime,
                    container: $container,
                    extensions: $exts,
                    probe_extensions: $probe_exts,
                    id_aliases: $aliases,
                    magic_offset: $magic_off,
                    magic_bytes: $magic,
                    magic_mask: $mask,
                    priority: $priority,
                    decode_capabilities: $dcaps,
                    format_capabilities: $caps,
                    capabilities: ($caps).active_for(
                        cfg!(feature = $feat),
                        $enc_enabled,
                        cfg!(feature = "simd"),
                    ),
                    encode_policy: $enc_policy,
                    enabled: cfg!(feature = $feat),
                    allow_magic_probe_fallback: $allow_fallback,
                    direct_container_route: $direct_route,
                },
            )*
        ];

        const _: () = {
            let mut i = 0usize;
            while i < FORMAT_COUNT {
                assert!(FORMAT_DESCRIPTOR_CONST[i].format as usize == i);
                i += 1;
            }
        };

        static FORMAT_DESCRIPTOR_TABLE: [CodecDescriptor; FORMAT_COUNT] = FORMAT_DESCRIPTOR_CONST;

        /// Static, zero-allocation registry of all built-in [`CodecDescriptor`]
        /// entries, indexed by `CodecFormat as usize`.
        pub static FORMAT_DESCRIPTORS: &[CodecDescriptor] = &FORMAT_DESCRIPTOR_TABLE;

        #[inline]
        fn dispatch_container_match(
            format: CodecFormat,
            container: ContainerKind,
            head: &[u8],
        ) -> bool {
            match format {
                $($(#[$attr])* CodecFormat::$variant => {
                    let custom: Option<ContainerMatchFn> = $container_match;
                    match custom {
                        Some(f) => f(container, head),
                        None => $container == container,
                    }
                },)*
            }
        }

        #[inline]
        fn dispatch_preflight(
            format: CodecFormat,
            src: &[u8],
            is_complete: bool,
            budget: &ResourceBudget,
            hints: Option<&mut PreflightHints>,
        ) -> ImgResult<PreflightReport> {
            match format {
                $($(#[$attr])* CodecFormat::$variant => {
                    let f: PreflightFn = $preflight;
                    f(src, is_complete, budget, hints)
                },)*
            }
        }

        #[inline]
        pub(crate) fn dispatch_decode(
            format: CodecFormat,
            src: &[u8],
            budget: &ResourceBudget,
        ) -> ImgResult<DecodedImage> {
            match format {
                $($(#[$attr])* CodecFormat::$variant => {
                    let f: Option<DecodeFn> = $decode;
                    match f {
                        Some(f) => f(src, budget),
                        None => Err(disabled_or_reason(format, $decode_err)),
                    }
                },)*
            }
        }

        #[inline]
        pub(crate) fn dispatch_decode_preflighted(
            format: CodecFormat,
            src: &[u8],
            budget: &ResourceBudget,
            report: &PreflightReport,
            hints: PreflightHints,
            simd_enabled: bool,
        ) -> ImgResult<DecodedImage> {
            match format {
                $($(#[$attr])* CodecFormat::$variant => {
                    let f: Option<DecodePreflightedFn> = $decode_pf;
                    match f {
                        Some(f) => f(src, budget, report, hints, simd_enabled),
                        None => Err(disabled_or_reason(format, $decode_err)),
                    }
                },)*
            }
        }

        #[inline]
        pub(crate) fn dispatch_encode(
            format: CodecFormat,
            spec: &ImageSpec,
            data: &[u8],
            gain_map: Option<&GainMap>,
            budget: &ResourceBudget,
        ) -> ImgResult<Vec<u8>> {
            match format {
                $($(#[$attr])* CodecFormat::$variant => {
                    let f: Option<EncodeSliceFn> = $encode;
                    match f {
                        Some(f) => f(spec, data, gain_map, budget),
                        None => Err(disabled_or_reason(format, $encode_err)),
                    }
                },)*
            }
        }

        static DECODE_SEQ_OPS: [Option<DecodeSeqFn>; FORMAT_COUNT] = [$($(#[$attr])* $decode_seq),*];
        static DECODE_SEQ_ERRS: [Option<&str>; FORMAT_COUNT] = [$($(#[$attr])* $decode_seq_err),*];
        static ENCODE_SEQ_OPS: [Option<EncodeSeqFn>; FORMAT_COUNT] = [$($(#[$attr])* $encode_seq),*];
        static STREAM_SEQ_CHECKS: [Option<StreamSeqCheckFn>; FORMAT_COUNT] = [$($(#[$attr])* $stream_seq),*];
        static STREAM_WIRE_LEN_OPS: [Option<StreamWireLenFn>; FORMAT_COUNT] = [$($(#[$attr])* $stream_wire),*];
        static STREAM_BUDGET_OPS: [Option<StreamBudgetFn>; FORMAT_COUNT] = [$($(#[$attr])* $stream_budget),*];

        pub(crate) fn open_stream_encoder<W: Write + 'static>(
            writer: W,
            format: CodecFormat,
        ) -> ImgResult<StreamEncoderSink<W>> {
            let _ = &writer;
            match format {
                $($(
                    #[cfg(feature = $feat)]
                    CodecFormat::$variant => {
                        let $w = writer;
                        Ok($stream_enc)
                    }
                )?)*
                other => Err(ImgError::unsupported(
                    format!("streaming encode is not supported for format `{}`", other.id()),
                    None,
                )),
            }
        }

        #[cfg(feature = "jxl")]
        emit_feature_macro!($d, $(($variant, $feat)),*);
        #[cfg(not(feature = "jxl"))]
        emit_feature_macro!(
            $d,
            (Pnm, "pnm"),
            (Qoi, "qoi"),
            (Png, "png"),
            (Jpeg, "jpeg"),
            (Raw, "raw"),
            (Dng, "dng"),
            (Tiff, "tiff"),
            (Webp, "webp"),
            (Exr, "exr"),
            (Gif, "gif"),
            (Bmp, "bmp"),
            (Tga, "tga"),
            (Hdr, "hdr"),
            (Ico, "ico"),
            (Avif, "avif"),
            (Farbfeld, "farbfeld"),
            (Dds, "dds"),
            (Psd, "psd"),
        );
    };
}

// Single source of truth for all built-in `CodecFormat` families.
// Order MUST match `CodecFormat` discriminants (enforced at compile time above),
// and keeps `Raw` -> `Dng` -> `Tiff` so shared `ContainerKind::Tiff` routing
// checks vendor camera RAW before DNG before generic TIFF.
define_formats! {
    @dollar($);
    Pnm {
        feature: "pnm",
        encode_enabled: cfg!(feature = "pnm"),
        id: "pnm",
        display_name: "PNM / PAM (P5, P6, P7)",
        mime_type: "image/x-portable-anymap",
        container: ContainerKind::Pnm,
        extensions: &["pnm", "pam", "ppm", "pgm", "pbm"],
        probe_extensions: &["pnm", "pgm", "ppm", "pam"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: &[b'P', 0x30],
        magic_mask: Some(&[0xFF, 0xF8]), // matches 'P' + '0'..'7'
        priority: 80,
        decode_caps: dcaps(SeekTier::TierBStrip1D, true, true, 16, 1),
        caps: caps!(DECODE | ENCODE | STREAMING | STREAM_DECODE | STREAM_ENCODE | ALPHA | ROI),
        encode_policy: EncodePixelPolicy::AnyInterleaved8Or16 { full_range_u16: true },
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_pnm(s, c, b),
        decode: cfg_opt!("pnm", crate::pnm::decode_pnm),
        decode_preflighted: cfg_opt!("pnm", |s, b, _, _, _| crate::pnm::decode_pnm_preflighted(s, b)),
        decode_err: None,
        encode: cfg_opt!("pnm", |sp, d, _, _| crate::pnm::encode_pnm(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: cfg_opt!("pnm", always_stream_seq),
        stream_wire_len: cfg_opt!("pnm", pnm_check_wire_len),
        stream_budget: None,
        stream_encode: |w| StreamEncoderSink::Pnm(crate::stream::PnmStreamSink::new(w, false)),
    },
    Qoi {
        feature: "qoi",
        encode_enabled: cfg!(feature = "qoi"),
        id: "qoi",
        display_name: "QOI (Quite OK Image)",
        mime_type: "image/qoi",
        container: ContainerKind::Qoi,
        extensions: &["qoi"],
        probe_extensions: &["qoi"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"qoif",
        magic_mask: None,
        priority: 90,
        decode_caps: dcaps(SeekTier::TierCSequential, false, true, 8, 1),
        caps: caps!(DECODE | ENCODE | STREAMING | STREAM_DECODE | STREAM_ENCODE | ALPHA),
        encode_policy: EncodePixelPolicy::RgbOrRgba8,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_qoi(s, c, b),
        decode: cfg_opt!("qoi", crate::qoi::decode_qoi),
        decode_preflighted: cfg_opt!("qoi", |s, b, _, _, _| crate::qoi::decode_qoi_preflighted(s, b)),
        decode_err: None,
        encode: cfg_opt!("qoi", |sp, d, _, _| crate::qoi::encode_qoi(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: cfg_opt!("qoi", always_stream_seq),
        stream_wire_len: cfg_opt!("qoi", qoi_check_wire_len),
        stream_budget: None,
        stream_encode: |w| StreamEncoderSink::Qoi(Box::new(crate::stream::QoiStreamSink::new(w))),
    },
    Png {
        feature: "png",
        encode_enabled: cfg!(feature = "png"),
        id: "png",
        display_name: "PNG (Portable Network Graphics)",
        mime_type: "image/png",
        container: ContainerKind::Png,
        extensions: &["png", "apng"],
        probe_extensions: &["png", "apng"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        magic_mask: None,
        priority: 100,
        decode_caps: dcaps(SeekTier::TierCSequential, false, true, 16, 1),
        caps: caps!(
            DECODE | ENCODE | SEQUENCE_DECODE | SEQUENCE_ENCODE | ANIMATED
            | STREAMING | STREAM_DECODE | STREAM_ENCODE | ALPHA | ICC | EXIF | SIMD_DECODE
        ),
        encode_policy: EncodePixelPolicy::AnyInterleaved8Or16 { full_range_u16: true },
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: preflight::preflight_png_dispatch,
        decode: cfg_opt!("png", crate::png_codec::decode_png),
        decode_preflighted: cfg_opt!(
            "png",
            |s, b, r, h, simd| crate::png_codec::decode_png_preflighted(s, b, r, h.png, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("png", |sp, d, _, _| crate::png_codec::encode_png(sp, d)),
        encode_err: None,
        decode_seq: cfg_opt!("png", crate::png_codec::decode_png_frames_with_simd),
        decode_seq_err: None,
        encode_seq: cfg_opt!("png", crate::png_codec::encode_png_frames_with_budget),
        stream_seq_check: cfg_opt!("png", png_can_stream_seq),
        stream_wire_len: None,
        stream_budget: cfg_opt!("png", png_check_stream_budget),
        stream_encode: |w| StreamEncoderSink::Png(crate::stream::PngStreamSink::new(w)),
    },
    Jpeg {
        feature: "jpeg",
        encode_enabled: cfg!(feature = "jpeg_encode"),
        id: "jpeg",
        display_name: "JPEG (JFIF / Exif)",
        mime_type: "image/jpeg",
        container: ContainerKind::Jpeg,
        extensions: &["jpg", "jpeg"],
        probe_extensions: &["jpg", "jpeg"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: &[0xFF, 0xD8, 0xFF],
        magic_mask: None,
        priority: 100,
        decode_caps: dcaps(SeekTier::TierBMinusRestartScan, false, true, 8, 4),
        caps: caps!(DECODE | ENCODE | STREAMING | ICC | EXIF | XMP | GAIN_MAP | SIMD_DECODE),
        encode_policy: EncodePixelPolicy::GrayRgbOrRgba8,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: preflight::preflight_jpeg_dispatch,
        decode: cfg_opt!("jpeg", crate::jpeg_codec::decode_jpeg),
        decode_preflighted: cfg_opt!(
            "jpeg",
            |s, b, r, h, simd| crate::jpeg_codec::decode_jpeg_preflighted(s, b, r, h.jpeg, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("jpeg_encode", encode_jpeg_entry),
        encode_err: Some("JPEG encoding is not enabled in built-in clean-room codecs"),
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Raw {
        feature: "raw",
        encode_enabled: false,
        id: "raw",
        display_name: "Camera RAW (CR2/CR3/NEF/ARW/ORF/RW2/RAF/PEF/SRW/RWL/3FR/MOS/ERF/MRW) & Bayer Unpack",
        mime_type: "image/x-raw",
        container: ContainerKind::Raw,
        extensions: &[
            "cr2", "cr3", "nef", "arw", "orf", "rw2", "raf", "pef", "srw", "rwl", "3fr", "mos",
            "erf", "mrw",
        ],
        probe_extensions: &[
            "raw", "cfa", "dng", "cr2", "cr3", "nef", "arw", "orf", "rw2", "raf", "pef", "srw",
            "rwl", "3fr", "mos", "erf", "mrw",
        ],
        id_aliases: &["bayer"],
        magic_offset: 0,
        magic_bytes: b"II\x2A\x00",
        magic_mask: None,
        priority: 60,
        decode_caps: dcaps(SeekTier::TierBStrip1D, true, true, 16, 1),
        caps: caps!(DECODE | HDR | RAW_MOSAIC | STREAMING | EXIF | SIMD_DECODE | ROI),
        encode_policy: EncodePixelPolicy::Passthrough,
        allow_magic_probe_fallback: false,
        direct_container_route: true,
        container_match: Some(match_raw_container),
        preflight: preflight::preflight_raw_dispatch,
        decode: cfg_opt!("raw", decode_raw_entry),
        decode_preflighted: cfg_opt!("raw", decode_raw_preflighted_entry),
        decode_err: Some("RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer"),
        encode: None,
        encode_err: Some("use pack_raw_bayer(spec, data, pack) with explicit RawPackFormat"),
        decode_seq: None,
        decode_seq_err: Some(
            "multi-frame decode_frames does not support camera RAW containers; use decode_camera_raw",
        ),
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Dng {
        feature: "dng",
        encode_enabled: cfg!(feature = "dng"),
        id: "dng",
        display_name: "DNG (Digital Negative Bayer CFA)",
        mime_type: "image/x-adobe-dng",
        container: ContainerKind::Tiff,
        extensions: &["dng"],
        probe_extensions: &["dng"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"II\x2A\x00",
        magic_mask: None,
        priority: 90,
        decode_caps: dcaps(SeekTier::TierATile2D, true, false, 32, 1),
        caps: caps!(DECODE | ENCODE | HDR | RAW_MOSAIC | EXIF | SIMD_DECODE | ROI),
        encode_policy: EncodePixelPolicy::Passthrough,
        allow_magic_probe_fallback: true,
        direct_container_route: true,
        container_match: Some(match_dng_container),
        preflight: preflight::preflight_tiff_dispatch,
        decode: cfg_opt!("dng", crate::dng_codec::decode_dng),
        decode_preflighted: cfg_opt!(
            "dng",
            |s, b, r, _, simd| crate::dng_codec::decode_dng_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("dng", |sp, d, _, _| crate::dng_codec::encode_dng(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: Some(
            "multi-frame decode_frames does not support DNG containers; use decode_dng",
        ),
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Tiff {
        feature: "tiff",
        encode_enabled: cfg!(feature = "tiff"),
        id: "tiff",
        display_name: "TIFF / BigTIFF",
        mime_type: "image/tiff",
        container: ContainerKind::Tiff,
        extensions: &["tif", "tiff"],
        probe_extensions: &["tif", "tiff"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"II\x2A\x00",
        magic_mask: None,
        priority: 95,
        decode_caps: dcaps(SeekTier::TierBStrip1D, true, true, 32, 1),
        caps: caps!(
            DECODE | ENCODE | SEQUENCE_DECODE | SEQUENCE_ENCODE | HDR
            | STREAMING | SEEKABLE_STREAM_DECODE | ALPHA | ICC | EXIF | SIMD_DECODE | ROI
        ),
        encode_policy: EncodePixelPolicy::Interleaved8Or16OrF32,
        allow_magic_probe_fallback: true,
        direct_container_route: true,
        container_match: None,
        preflight: preflight::preflight_tiff_dispatch,
        decode: cfg_opt!("tiff", crate::tiff_codec::decode_tiff),
        decode_preflighted: cfg_opt!(
            "tiff",
            |s, b, r, _, simd| crate::tiff_codec::decode_tiff_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("tiff", |sp, d, _, _| crate::tiff_codec::encode_tiff(sp, d)),
        encode_err: None,
        decode_seq: cfg_opt!("tiff", |s, b, _| crate::tiff_codec::decode_tiff_frames(s, b)),
        decode_seq_err: None,
        encode_seq: cfg_opt!("tiff", crate::tiff_codec::encode_tiff_sequence_with_budget),
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: cfg_opt!("tiff", tiff_check_stream_budget),
    },
    Webp {
        feature: "webp",
        encode_enabled: cfg!(feature = "webp"),
        id: "webp",
        display_name: "WebP (VP8 / VP8L / VP8X)",
        mime_type: "image/webp",
        container: ContainerKind::Webp,
        extensions: &["webp"],
        probe_extensions: &["webp"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"RIFF\0\0\0\0WEBP",
        magic_mask: Some(&[
            0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
        ]),
        priority: 95,
        decode_caps: dcaps(SeekTier::TierCSequential, false, false, 8, 1),
        caps: caps!(
            DECODE | ENCODE | SEQUENCE_DECODE | SEQUENCE_ENCODE | ANIMATED
            | ALPHA | ICC | EXIF | XMP | SIMD_DECODE
        ),
        encode_policy: EncodePixelPolicy::AnyInterleaved8,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_webp(s, c, b),
        decode: cfg_opt!("webp", crate::webp_codec::decode_webp),
        decode_preflighted: cfg_opt!(
            "webp",
            |s, b, r, _, simd| crate::webp_codec::decode_webp_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("webp", |sp, d, _, _| crate::webp_codec::encode_webp(sp, d)),
        encode_err: None,
        decode_seq: cfg_opt!("webp", crate::webp_codec::decode_webp_sequence_with_simd),
        decode_seq_err: None,
        encode_seq: cfg_opt!("webp", crate::webp_codec::encode_webp_frames_with_budget),
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Exr {
        feature: "exr",
        encode_enabled: cfg!(feature = "exr"),
        id: "exr",
        display_name: "OpenEXR (HDR f16/f32)",
        mime_type: "image/x-exr",
        container: ContainerKind::OpenExr,
        extensions: &["exr"],
        probe_extensions: &["exr"],
        id_aliases: &["openexr"],
        magic_offset: 0,
        magic_bytes: &[0x76, 0x2F, 0x31, 0x01],
        magic_mask: None,
        priority: 95,
        decode_caps: dcaps(SeekTier::TierBStrip1D, false, false, 32, 1),
        caps: caps!(DECODE | ENCODE | HDR | ALPHA | SIMD_DECODE),
        encode_policy: EncodePixelPolicy::FloatRgbOrRgba { allow_f16: true },
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_openexr(s, c, b),
        decode: cfg_opt!("exr", crate::exr_codec::decode_exr),
        decode_preflighted: cfg_opt!(
            "exr",
            |s, b, r, _, simd| crate::exr_codec::decode_exr_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("exr", |sp, d, _, _| crate::exr_codec::encode_exr(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Gif {
        feature: "gif",
        encode_enabled: cfg!(feature = "gif"),
        id: "gif",
        display_name: "GIF (87a / 89a)",
        mime_type: "image/gif",
        container: ContainerKind::Gif,
        extensions: &["gif"],
        probe_extensions: &["gif"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"GIF8",
        magic_mask: None,
        priority: 90,
        decode_caps: dcaps(SeekTier::TierCSequential, false, true, 8, 1),
        caps: caps!(DECODE | ENCODE | SEQUENCE_DECODE | SEQUENCE_ENCODE | ANIMATED | STREAMING | ALPHA),
        encode_policy: EncodePixelPolicy::Rgba8Only,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_gif(s, c, b),
        decode: cfg_opt!("gif", crate::gif_codec::decode_gif),
        decode_preflighted: cfg_opt!(
            "gif",
            |s, b, r, _, _| crate::gif_codec::decode_gif_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: cfg_opt!("gif", |sp, d, _, _| crate::gif_codec::encode_gif(sp, d)),
        encode_err: None,
        decode_seq: cfg_opt!("gif", |s, b, _| crate::gif_codec::decode_gif_sequence(s, b)),
        decode_seq_err: None,
        encode_seq: cfg_opt!("gif", crate::gif_codec::encode_gif_sequence),
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Bmp {
        feature: "bmp",
        encode_enabled: cfg!(feature = "bmp"),
        id: "bmp",
        display_name: "BMP (Windows / OS/2 DIB)",
        mime_type: "image/bmp",
        container: ContainerKind::Bmp,
        extensions: &["bmp", "dib"],
        probe_extensions: &["bmp", "dib"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"BM",
        magic_mask: None,
        priority: 85,
        decode_caps: dcaps(SeekTier::TierBStrip1D, false, false, 8, 1),
        caps: caps!(DECODE | ENCODE | ALPHA),
        encode_policy: EncodePixelPolicy::AnyInterleaved8,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_bmp(s, c, b),
        decode: cfg_opt!("bmp", crate::bmp_codec::decode_bmp),
        decode_preflighted: cfg_opt!(
            "bmp",
            |s, b, r, _, _| crate::bmp_codec::decode_bmp_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: cfg_opt!("bmp", |sp, d, _, _| crate::bmp_codec::encode_bmp(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Tga {
        feature: "tga",
        encode_enabled: cfg!(feature = "tga"),
        id: "tga",
        display_name: "TGA (Truevision Targa)",
        mime_type: "image/x-tga",
        container: ContainerKind::Tga,
        extensions: &["tga", "targa"],
        probe_extensions: &["tga", "targa"],
        id_aliases: &[],
        magic_offset: 0,
        // TGA 2.0 signature lives in the trailing footer (sniffed by `sniff_container`);
        // storing it here satisfies `FormatProbe` without false-matching arbitrary headers.
        magic_bytes: b"TRUEVISION-XFILE.\0",
        magic_mask: None,
        priority: 50,
        decode_caps: dcaps(SeekTier::TierBStrip1D, false, false, 8, 1),
        caps: caps!(DECODE | ENCODE | ALPHA),
        encode_policy: EncodePixelPolicy::AnyInterleaved8,
        allow_magic_probe_fallback: true,
        direct_container_route: true,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_tga(s, c, b),
        decode: cfg_opt!("tga", crate::tga_codec::decode_tga),
        decode_preflighted: cfg_opt!(
            "tga",
            |s, b, r, _, _| crate::tga_codec::decode_tga_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: cfg_opt!("tga", |sp, d, _, _| crate::tga_codec::encode_tga(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Hdr {
        feature: "hdr",
        encode_enabled: cfg!(feature = "hdr"),
        id: "hdr",
        display_name: "Radiance HDR (RGBE / XYZE)",
        mime_type: "image/vnd.radiance",
        container: ContainerKind::Hdr,
        extensions: &["hdr", "rgbe", "pic"],
        probe_extensions: &["hdr", "rgbe", "pic"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"#?RADIANCE",
        magic_mask: None,
        priority: 90,
        decode_caps: dcaps(SeekTier::TierCSequential, false, true, 32, 1),
        caps: caps!(DECODE | ENCODE | HDR | STREAMING),
        encode_policy: EncodePixelPolicy::FloatRgbOrRgba { allow_f16: false },
        allow_magic_probe_fallback: true,
        direct_container_route: true,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_hdr(s, c, b),
        decode: cfg_opt!("hdr", crate::hdr_codec::decode_hdr),
        decode_preflighted: cfg_opt!(
            "hdr",
            |s, b, r, _, _| crate::hdr_codec::decode_hdr_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: cfg_opt!("hdr", |sp, d, _, _| crate::hdr_codec::encode_hdr(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Ico {
        feature: "ico",
        encode_enabled: cfg!(feature = "ico"),
        id: "ico",
        display_name: "ICO (Windows Icon)",
        mime_type: "image/vnd.microsoft.icon",
        container: ContainerKind::Ico,
        extensions: &["ico"],
        probe_extensions: &["ico"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: &[0x00, 0x00, 0x01, 0x00],
        magic_mask: None,
        priority: 85,
        decode_caps: dcaps(SeekTier::TierBStrip1D, false, false, 8, 1),
        caps: caps!(DECODE | ENCODE | ALPHA | SIMD_DECODE),
        encode_policy: EncodePixelPolicy::AnyInterleaved8,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_ico(s, c, b),
        decode: cfg_opt!("ico", crate::ico_codec::decode_ico),
        decode_preflighted: cfg_opt!(
            "ico",
            |s, b, r, _, simd| crate::ico_codec::decode_ico_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("ico", |sp, d, _, _| crate::ico_codec::encode_ico(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Avif {
        feature: "avif",
        encode_enabled: cfg!(feature = "avif"),
        id: "avif",
        display_name: "AVIF (AV1 Image File Format)",
        mime_type: "image/avif",
        container: ContainerKind::Isobmff,
        extensions: &["avif"],
        probe_extensions: &["avif"],
        id_aliases: &[],
        magic_offset: 4,
        magic_bytes: b"ftypavif",
        magic_mask: None,
        priority: 95,
        decode_caps: dcaps(SeekTier::TierCMinusMultiPass, false, false, 10, 1),
        caps: caps!(
            DECODE | ENCODE | SEQUENCE_DECODE | SEQUENCE_ENCODE | ANIMATED | HDR
            | ALPHA | ICC | EXIF | XMP | GAIN_MAP | SIMD_DECODE
        ),
        encode_policy: EncodePixelPolicy::AnyInterleaved8Or16 { full_range_u16: false },
        allow_magic_probe_fallback: true,
        direct_container_route: true,
        container_match: Some(match_avif_container),
        preflight: |s, c, b, _| preflight::preflight_isobmff(s, c, b),
        decode: cfg_opt!("avif", crate::avif_codec::decode_avif),
        decode_preflighted: cfg_opt!(
            "avif",
            |s, b, r, _, simd| crate::avif_codec::decode_avif_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        encode: cfg_opt!("avif", encode_avif_entry),
        encode_err: None,
        decode_seq: cfg_opt!("avif", crate::avif_codec::decode_avif_frames_with_simd),
        decode_seq_err: None,
        encode_seq: cfg_opt!("avif", crate::avif_codec::encode_avif_frames_with_budget),
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Farbfeld {
        feature: "farbfeld",
        encode_enabled: cfg!(feature = "farbfeld"),
        id: "farbfeld",
        display_name: "farbfeld",
        mime_type: "image/x-farbfeld",
        container: ContainerKind::Farbfeld,
        extensions: &["ff"],
        probe_extensions: &["ff"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"farbfeld",
        magic_mask: None,
        priority: 85,
        decode_caps: dcaps(SeekTier::TierBStrip1D, false, true, 16, 1),
        caps: caps!(DECODE | ENCODE | STREAMING | STREAM_DECODE | ALPHA),
        encode_policy: EncodePixelPolicy::Rgba16Only,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_farbfeld(s, c, b),
        decode: cfg_opt!("farbfeld", crate::farbfeld::decode_farbfeld),
        decode_preflighted: cfg_opt!(
            "farbfeld",
            |s, b, r, _, _| crate::farbfeld::decode_farbfeld_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: cfg_opt!("farbfeld", |sp, d, _, _| crate::farbfeld::encode_farbfeld(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: cfg_opt!("farbfeld", always_stream_seq),
        stream_wire_len: cfg_opt!("farbfeld", farbfeld_check_wire_len),
        stream_budget: None,
    },
    Dds {
        feature: "dds",
        encode_enabled: cfg!(feature = "dds"),
        id: "dds",
        display_name: "DirectDraw Surface (DDS)",
        mime_type: "image/vnd-ms.dds",
        container: ContainerKind::Dds,
        extensions: &["dds"],
        probe_extensions: &["dds"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"DDS ",
        magic_mask: None,
        priority: 85,
        decode_caps: dcaps(SeekTier::TierATile2D, false, false, 32, 1),
        caps: caps!(DECODE | ENCODE | HDR | ALPHA),
        encode_policy: EncodePixelPolicy::Rgba8OrFloat,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_dds(s, c, b),
        decode: cfg_opt!("dds", crate::dds::decode_dds),
        decode_preflighted: cfg_opt!(
            "dds",
            |s, b, r, _, _| crate::dds::decode_dds_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: cfg_opt!("dds", |sp, d, _, _| crate::dds::encode_dds(sp, d)),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    Psd {
        feature: "psd",
        encode_enabled: false,
        id: "psd",
        display_name: "Adobe Photoshop (PSD / PSB)",
        mime_type: "image/vnd.adobe.photoshop",
        container: ContainerKind::Psd,
        extensions: &["psd", "psb"],
        probe_extensions: &["psd", "psb"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: b"8BPS",
        magic_mask: None,
        priority: 85,
        decode_caps: dcaps(SeekTier::TierCMinusMultiPass, false, false, 32, 1),
        caps: caps!(DECODE | HDR | ALPHA | ICC | EXIF),
        encode_policy: EncodePixelPolicy::Passthrough,
        allow_magic_probe_fallback: true,
        direct_container_route: false,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_psd(s, c, b),
        decode: cfg_opt!("psd", crate::psd::decode_psd),
        decode_preflighted: cfg_opt!(
            "psd",
            |s, b, r, _, _| crate::psd::decode_psd_preflighted(s, b, r)
        ),
        decode_err: None,
        encode: None,
        encode_err: Some("PSD/PSB encoding is not supported in built-in clean-room codecs"),
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
    #[cfg(feature = "jxl")]
    Jxl {
        feature: "jxl",
        encode_enabled: cfg!(feature = "jxl"),
        id: "jxl",
        display_name: "JPEG XL (ISO/IEC 18181-1/2 Modular)",
        mime_type: "image/jxl",
        container: ContainerKind::Jxl,
        extensions: &["jxl"],
        probe_extensions: &["jxl"],
        id_aliases: &[],
        magic_offset: 0,
        magic_bytes: &[0xFF, 0x0A],
        magic_mask: None,
        priority: 95,
        decode_caps: dcaps(SeekTier::TierCMinusMultiPass, false, false, 16, 1),
        caps: caps!(DECODE | ENCODE | HDR | ALPHA | ICC | EXIF | SIMD_DECODE),
        encode_policy: EncodePixelPolicy::AnyInterleaved8Or16 { full_range_u16: true },
        allow_magic_probe_fallback: true,
        direct_container_route: true,
        container_match: None,
        preflight: |s, c, b, _| preflight::preflight_jxl(s, c, b),
        decode: cfg_opt!("jxl", crate::jxl_codec::decode_jxl),
        decode_preflighted: cfg_opt!(
            "jxl",
            |s, b, r, _, simd| crate::jxl_codec::decode_jxl_preflighted(s, b, r, simd)
        ),
        decode_err: None,
        // Forward optional `GainMap` payloads so JXL encoding can wrap a `jhgm`
        // ISO 21496-1 HDR gain-map box when present (while keeping bare
        // codestream output unchanged when `gain_map` is `None`).
        encode: cfg_opt!("jxl", crate::jxl_codec::encode_jxl_dispatch),
        encode_err: None,
        decode_seq: None,
        decode_seq_err: None,
        encode_seq: None,
        stream_seq_check: None,
        stream_wire_len: None,
        stream_budget: None,
    },
}

const _: () = {
    // Guarantees `define_formats!` exhaustively covers every `CodecFormat` variant.
    let _ = codec_feature_enabled!(CodecFormat::Png);
};

#[inline]
pub(crate) const fn descriptor_for(format: CodecFormat) -> &'static CodecDescriptor {
    &FORMAT_DESCRIPTOR_TABLE[format as usize]
}

#[inline]
pub(crate) const fn all_descriptors() -> &'static [CodecDescriptor] {
    &FORMAT_DESCRIPTOR_TABLE
}

fn disabled_or_reason(format: CodecFormat, reason: Option<&'static str>) -> ImgError {
    match reason {
        Some(msg) => ImgError::unsupported(msg, None),
        None => ImgError::unsupported(
            format!("codec feature `{}` is not enabled", format.id()),
            None,
        ),
    }
}

impl CodecDescriptor {
    /// Return `true` when this format's Cargo feature is enabled in `libimg-codec`.
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Return `true` when still-image decoding is compiled in.
    #[inline]
    pub const fn can_decode(&self) -> bool {
        self.capabilities.contains(CodecCapabilities::DECODE)
    }

    /// Return `true` when still-image encoding is compiled in.
    #[inline]
    pub const fn can_encode(&self) -> bool {
        self.capabilities.contains(CodecCapabilities::ENCODE)
    }

    /// Return `true` when multi-frame/multi-page decoding is compiled in.
    #[inline]
    pub const fn can_decode_sequence(&self) -> bool {
        self.capabilities
            .contains(CodecCapabilities::SEQUENCE_DECODE)
    }

    /// Return `true` when multi-frame/multi-page encoding is compiled in.
    #[inline]
    pub const fn can_encode_sequence(&self) -> bool {
        self.capabilities
            .contains(CodecCapabilities::SEQUENCE_ENCODE)
    }

    /// Return `true` when this descriptor has an opt-in SIMD decode path compiled in.
    #[inline]
    pub const fn supports_simd_decode(&self) -> bool {
        self.capabilities.contains(CodecCapabilities::SIMD_DECODE)
    }

    /// Return `true` when `head` matches this descriptor's declarative magic bytes
    /// (with optional `magic_mask`) without allocating or overflowing.
    pub fn matches_magic(&self, head: &[u8]) -> bool {
        if self.magic_bytes.is_empty() {
            return false;
        }
        let Ok(start) = usize::try_from(self.magic_offset) else {
            return false;
        };
        let Some(end) = start.checked_add(self.magic_bytes.len()) else {
            return false;
        };
        let Some(slice) = head.get(start..end) else {
            return false;
        };
        match self.magic_mask {
            Some(mask) if mask.len() == self.magic_bytes.len() => slice
                .iter()
                .zip(self.magic_bytes.iter())
                .zip(mask.iter())
                .all(|((&b, &m), &k)| (b & k) == (m & k)),
            Some(_) => false,
            None => slice == self.magic_bytes,
        }
    }

    /// Return `true` when this descriptor handles the sniffed `container` and
    /// header/container slice `head` (disambiguating shared containers such as
    /// TIFF/DNG/vendor RAW and ISOBMFF/AVIF).
    #[inline]
    pub fn matches_container(&self, container: ContainerKind, head: &[u8]) -> bool {
        dispatch_container_match(self.format, container, head)
    }

    /// Fast, side-effect-free probe returning `true` when this format recognizes `head`.
    #[inline]
    pub fn probe(&self, head: &[u8]) -> bool {
        let container = preflight::sniff_container(head);
        self.matches_container(container, head)
    }

    /// Materialize a [`CodecInfo`] entry for [`libimg_core::CodecRegistry`].
    pub fn to_codec_info(&self) -> ImgResult<CodecInfo> {
        Ok(CodecInfo {
            id: self.id.to_owned(),
            display_name: self.display_name.to_owned(),
            probe: FormatProbe::new(
                self.id,
                self.mime_type,
                self.probe_extensions
                    .iter()
                    .map(|&s| s.to_owned())
                    .collect(),
                self.magic_offset,
                self.magic_bytes.to_vec(),
                self.magic_mask.map(|m| m.to_vec()),
            )?,
            capabilities: self.decode_capabilities,
            can_decode: self.can_decode(),
            can_encode: self.can_encode(),
            priority: self.priority,
            origin: CodecOrigin::Builtin,
        })
    }

    /// Run `B1–B10` container preflight on `src` under `budget`.
    #[inline]
    pub fn preflight(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport> {
        preflight::check_container_preflight(src, budget)
    }

    /// Decode `src` using this built-in format under `budget`.
    #[inline]
    pub fn decode(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
        dispatch_decode(self.format, src, budget)
    }

    /// Decode an already-preflighted [`PreflightedBytes`] token without re-running
    /// `B1–B10` preflight, forwarding `simd_enabled` where supported.
    #[inline]
    pub fn decode_preflighted(
        &self,
        checked: PreflightedBytes<'_>,
        simd_enabled: bool,
    ) -> ImgResult<DecodedImage> {
        dispatch_decode_preflighted(
            self.format,
            checked.src,
            checked.budget,
            &checked.report,
            checked.hints,
            simd_enabled,
        )
    }

    /// Decode `src` into a monomorphized [`RowSink`], using bounded-memory
    /// sequential row streaming when supported for this format and header, and
    /// falling back to still decode + row emission otherwise.
    pub fn decode_into_rows<S: RowSink>(
        &self,
        src: &[u8],
        budget: &ResourceBudget,
        sink: &mut S,
    ) -> ImgResult<()> {
        if self.can_stream_sequential(src) && self.probe(src) {
            if STREAM_WIRE_LEN_OPS[self.format as usize].is_some() {
                let report = preflight::check_container_preflight(src, budget)?;
                self.check_stream_wire_len(src.get(..2), &report, src.len() as u64)?;
            }
            let mut decoder = crate::stream::open_stream_decoder(src, budget)?;
            return crate::sink::decode_rows_into(&mut decoder, sink, budget);
        }
        let img = self.decode(src, budget)?;
        let row_bytes = img.spec.row_bytes()?;
        sink.begin(&img.spec, &img.capabilities, budget)?;
        for y in 0..img.spec.height {
            let start = (y as usize) * row_bytes;
            let row = &img.data[start..start + row_bytes];
            if let Some(dst) = sink.row_mut(y) {
                if dst.len() != row_bytes {
                    return Err(ImgError::malformed_bounds(
                        "RowSink::row_mut byte length mismatch",
                        None,
                        row_bytes as u64,
                        dst.len() as u64,
                    ));
                }
                dst.copy_from_slice(row);
                sink.commit_row(y)?;
            } else {
                sink.write_row(y, row)?;
            }
        }
        sink.finish()
    }

    /// Encode `image` under [`ResourceBudget::default()`].
    #[inline]
    pub fn encode(&self, image: &DecodedImage) -> ImgResult<Vec<u8>> {
        self.encode_with_budget(image, &ResourceBudget::default())
    }

    /// Encode `image` under `budget` (forwarded to budget-aware encoders such as
    /// JPEG and AVIF).
    #[inline]
    pub fn encode_with_budget(
        &self,
        image: &DecodedImage,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        self.encode_slice_with_budget(&image.spec, &image.data, image.gain_map.as_ref(), budget)
    }

    /// Encode borrowed pixel bytes `(spec, data)` directly without cloning into a
    /// [`DecodedImage`].
    #[inline]
    pub fn encode_slice_with_budget(
        &self,
        spec: &ImageSpec,
        data: &[u8],
        gain_map: Option<&GainMap>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        dispatch_encode(self.format, spec, data, gain_map, budget)
    }

    /// Decode all frames or pages from `src` under `budget`.
    #[inline]
    pub fn decode_sequence(
        &self,
        src: &[u8],
        budget: &ResourceBudget,
        simd_enabled: bool,
    ) -> ImgResult<ImageSequence> {
        budget.validate()?;
        if src.is_empty() {
            return Err(ImgError::malformed("empty input buffer", Some(0)));
        }
        budget.check_bytes_read(src.len() as u64)?;
        let idx = self.format as usize;
        if let Some(f) = DECODE_SEQ_OPS[idx] {
            return f(src, budget, simd_enabled);
        }
        if let Some(msg) = DECODE_SEQ_ERRS[idx] {
            return Err(ImgError::unsupported(msg, Some(0)));
        }
        Err(ImgError::unsupported(
            format!(
                "multi-frame decode_frames does not support container {:?} (or its codec feature is disabled)",
                self.container
            ),
            Some(0),
        ))
    }

    /// Encode a pre-validated [`ImageSequence`] under `budget`.
    #[inline]
    pub(crate) fn encode_sequence_validated(
        &self,
        sequence: &ImageSequence,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        match ENCODE_SEQ_OPS[self.format as usize] {
            Some(f) => f(sequence, budget),
            None => Err(ImgError::unsupported(
                format!(
                    "multi-frame encode_frames does not support format `{}` (or its codec feature is disabled)",
                    self.id
                ),
                None,
            )),
        }
    }

    /// Validate and encode an [`ImageSequence`] under `budget`.
    #[inline]
    pub fn encode_sequence(
        &self,
        sequence: &ImageSequence,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        crate::sequence::validate_encode_sequence(sequence, budget)?;
        self.encode_sequence_validated(sequence, budget)
    }

    /// Return `true` when this format supports single-pass sequential row
    /// streaming (`Read` without `Seek`) for the validated header prefix `head`.
    #[inline]
    pub fn can_stream_sequential(&self, head: &[u8]) -> bool {
        STREAM_SEQ_CHECKS[self.format as usize].is_some_and(|f| f(head))
    }

    /// Validate a known total stream byte length against format-specific wire
    /// bounds before allocating a full output frame buffer.
    #[inline]
    pub fn check_stream_wire_len(
        &self,
        magic: Option<&[u8]>,
        preflight: &PreflightReport,
        total_len: u64,
    ) -> ImgResult<()> {
        match STREAM_WIRE_LEN_OPS[self.format as usize] {
            Some(f) => f(magic, preflight, total_len),
            None => Ok(()),
        }
    }

    /// Enforce format-specific peak-memory/scratch and ratio bounds before
    /// collecting a streaming [`crate::stream::RowDecoder`] into a full frame.
    #[inline]
    pub fn check_stream_collect_budget(
        &self,
        spec: &ImageSpec,
        capabilities: &DecodeCapabilities,
        known_len: Option<u64>,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        match STREAM_BUDGET_OPS[self.format as usize] {
            Some(f) => f(spec, capabilities, known_len, budget),
            None => Ok(()),
        }
    }
}

impl CodecPlugin for CodecDescriptor {
    #[inline]
    fn capabilities(&self) -> CodecCapabilities {
        self.capabilities
    }

    #[inline]
    fn probe(&self, head: &[u8]) -> bool {
        self.can_decode() && CodecDescriptor::probe(self, head)
    }

    #[inline]
    fn preflight(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<PreflightReport> {
        CodecDescriptor::preflight(self, src, budget)
    }

    #[inline]
    fn decode(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
        CodecDescriptor::decode(self, src, budget)
    }

    #[inline]
    fn encode(&self, image: &DecodedImage, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        CodecDescriptor::encode_with_budget(self, image, budget)
    }
}

/// Look up a [`CodecFormat`] by filename extension (case-insensitive, zero-allocation,
/// with or without a single leading `.`).
pub(crate) fn format_from_extension(ext: &str) -> Option<CodecFormat> {
    let ext = ext.strip_prefix('.').unwrap_or(ext);
    for (idx, exts) in FORMAT_EXTENSIONS.iter().enumerate() {
        if exts.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
            return Some(FORMAT_LIST[idx]);
        }
    }
    None
}

/// Look up a [`CodecFormat`] by canonical ID, extension (without leading `.`),
/// or alias (case-insensitive, zero-allocation).
pub(crate) fn format_from_id(id: &str) -> Option<CodecFormat> {
    if id.starts_with('.') {
        return None;
    }
    if let Some(fmt) = format_from_extension(id) {
        return Some(fmt);
    }
    for (idx, &fmt_id) in FORMAT_IDS.iter().enumerate() {
        if fmt_id.eq_ignore_ascii_case(id)
            || FORMAT_ALIASES[idx]
                .iter()
                .any(|a| a.eq_ignore_ascii_case(id))
        {
            return Some(FORMAT_LIST[idx]);
        }
    }
    None
}

/// Resolve the first **enabled** built-in [`CodecFormat`] matching `(container, src)`.
///
/// Shared `ContainerKind::Tiff` inputs are checked in descriptor order:
/// vendor camera RAW -> DNG -> generic TIFF.
#[inline]
pub fn resolve_container_format(container: ContainerKind, src: &[u8]) -> Option<CodecFormat> {
    for (idx, &fmt) in FORMAT_LIST.iter().enumerate() {
        if FORMAT_ENABLED[idx] && dispatch_container_match(fmt, container, src) {
            return Some(fmt);
        }
    }
    None
}

/// Resolve the first **enabled** built-in [`CodecFormat`] for an already-preflighted
/// buffer, reusing `hints.tiff_is_camera_raw` to avoid re-scanning TIFF headers.
#[inline]
pub(crate) fn resolve_preflighted_format(checked: &PreflightedBytes<'_>) -> Option<CodecFormat> {
    let container = checked.report.container;
    for (idx, &fmt) in FORMAT_LIST.iter().enumerate() {
        if !FORMAT_ENABLED[idx] {
            continue;
        }
        #[cfg(feature = "raw")]
        if fmt == CodecFormat::Raw && container == ContainerKind::Tiff {
            if checked.hints.tiff_is_camera_raw {
                return Some(CodecFormat::Raw);
            }
            continue;
        }
        if dispatch_container_match(fmt, container, checked.src) {
            return Some(fmt);
        }
    }
    None
}

/// Iterate built-in descriptors marked `direct_container_route` that match
/// `(container, src)` in priority order (used by `ImgContext` before falling
/// back to `CodecRegistry::probe_bytes`).
pub fn direct_container_candidates(
    container: ContainerKind,
    src: &[u8],
) -> impl Iterator<Item = &'static CodecDescriptor> + '_ {
    FORMAT_DESCRIPTOR_TABLE
        .iter()
        .filter(move |desc| desc.direct_container_route && desc.matches_container(container, src))
}

/// Return the built-in [`CodecFormat`] intrinsically supporting multi-frame or
/// multi-page sequence decoding for `container` (independent of Cargo feature flags).
#[inline]
pub fn sequence_format_for_container(container: ContainerKind) -> Option<CodecFormat> {
    FORMAT_DESCRIPTOR_TABLE
        .iter()
        .find(|desc| {
            desc.container == container
                && desc
                    .format_capabilities
                    .contains(CodecCapabilities::SEQUENCE_DECODE)
        })
        .map(|desc| desc.format)
}

/// Return the enabled built-in [`CodecFormat`] supporting single-pass sequential
/// row streaming for `(container, head)`.
#[inline]
pub fn sequential_stream_format_for(container: ContainerKind, head: &[u8]) -> Option<CodecFormat> {
    FORMAT_DESCRIPTOR_TABLE
        .iter()
        .find(|desc| {
            desc.container == container
                && desc.capabilities.contains(CodecCapabilities::STREAM_DECODE)
                && desc.can_stream_sequential(head)
        })
        .map(|desc| desc.format)
}

/// Dispatch `B1–B10` container preflight for any container backed by a built-in
/// [`CodecDescriptor`]. Returns `None` for non-built-in containers (`Jxl`, `Unknown`).
#[inline]
pub(crate) fn preflight_for_container(
    container: ContainerKind,
    src: &[u8],
    is_complete: bool,
    budget: &ResourceBudget,
    hints: Option<&mut PreflightHints>,
) -> Option<ImgResult<PreflightReport>> {
    let idx = FORMAT_CONTAINERS.iter().position(|&c| c == container)?;
    #[cfg(not(feature = "jxl"))]
    return Some(dispatch_preflight(
        FORMAT_LIST[idx],
        src,
        is_complete,
        budget,
        hints,
    ));
    #[cfg(feature = "jxl")]
    {
        let res = dispatch_preflight(FORMAT_LIST[idx], src, is_complete, budget, hints);
        let res = if container == ContainerKind::Jxl {
            res.and_then(|r| {
                crate::jxl_codec::annotate_jxl_preflight_jhgm(src, is_complete, budget, r)
            })
        } else {
            res
        };
        Some(res)
    }
}
