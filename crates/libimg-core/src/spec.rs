use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{ImgError, ImgResult};

/// Canonical `64x64` tile edge length shared across I/O, store, and IR seams.
pub const CANONICAL_TILE_EDGE: u32 = 64;

/// Underlying scalar representation per channel sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleType {
    U8,
    U16,
    F16,
    F32,
}

impl SampleType {
    /// Number of bytes occupied by a single channel sample.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Storage bit depth of this sample type.
    #[inline]
    pub const fn bit_depth(self) -> BitDepth {
        match self {
            Self::U8 => BitDepth::B8,
            Self::U16 | Self::F16 => BitDepth::B16,
            Self::F32 => BitDepth::B32,
        }
    }

    /// Returns `true` for IEEE floating-point sample types (`F16`, `F32`).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32)
    }
}

/// Validated sample bit depth (supporting packed 10/12/14-bit inside 16-bit containers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct BitDepth(u8);

impl<'de> Deserialize<'de> for BitDepth {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = u8::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

impl BitDepth {
    pub const B1: Self = Self(1);
    pub const B8: Self = Self(8);
    pub const B10: Self = Self(10);
    pub const B12: Self = Self(12);
    pub const B14: Self = Self(14);
    pub const B16: Self = Self(16);
    pub const B32: Self = Self(32);

    /// Construct a validated bit depth in `1..=32`.
    pub fn new(bits: u8) -> ImgResult<Self> {
        if (1..=32).contains(&bits) {
            Ok(Self(bits))
        } else {
            Err(ImgError::malformed_bounds(
                "bit depth out of supported range 1..=32",
                None,
                32,
                u64::from(bits),
            ))
        }
    }

    /// Return the bit count as `u8`.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// CFA mosaic arrangement for native single-channel sensor data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CfaPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
    XTrans6x6,
    FourColor,
}

/// Semantic channel layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelLayout {
    Gray,
    GrayAlpha,
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    Cmyk,
    YCbCr,
    Cfa { pattern: CfaPattern },
    Custom { channels: u16 },
}

impl ChannelLayout {
    /// Construct a validated custom channel layout (`channels >= 1`).
    pub fn custom(channels: u16) -> ImgResult<Self> {
        if channels == 0 {
            return Err(ImgError::malformed(
                "custom channel layout must have at least 1 channel",
                None,
            ));
        }
        Ok(Self::Custom { channels })
    }

    /// Total number of channels in this layout.
    #[inline]
    pub const fn channel_count(self) -> u16 {
        match self {
            Self::Gray | Self::Cfa { .. } => 1,
            Self::GrayAlpha => 2,
            Self::Rgb | Self::Bgr | Self::YCbCr => 3,
            Self::Rgba | Self::Bgra | Self::Cmyk => 4,
            Self::Custom { channels } => channels,
        }
    }

    /// Whether this layout includes an explicit alpha channel.
    #[inline]
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::GrayAlpha | Self::Rgba | Self::Bgra)
    }
}

/// Complete pixel format descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct PixelFormat {
    pub layout: ChannelLayout,
    pub sample_type: SampleType,
    pub bit_depth: BitDepth,
    pub is_planar: bool,
}

impl<'de> Deserialize<'de> for PixelFormat {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawPixelFormat {
            layout: ChannelLayout,
            sample_type: SampleType,
            bit_depth: BitDepth,
            is_planar: bool,
        }
        let raw = RawPixelFormat::deserialize(deserializer)?;
        Self::new(raw.layout, raw.sample_type, raw.bit_depth, raw.is_planar)
            .map_err(serde::de::Error::custom)
    }
}

impl PixelFormat {
    pub const GRAY8: Self = Self {
        layout: ChannelLayout::Gray,
        sample_type: SampleType::U8,
        bit_depth: BitDepth::B8,
        is_planar: false,
    };

    pub const GRAY16: Self = Self {
        layout: ChannelLayout::Gray,
        sample_type: SampleType::U16,
        bit_depth: BitDepth::B16,
        is_planar: false,
    };

    pub const RGB8: Self = Self {
        layout: ChannelLayout::Rgb,
        sample_type: SampleType::U8,
        bit_depth: BitDepth::B8,
        is_planar: false,
    };

    pub const RGBA8: Self = Self {
        layout: ChannelLayout::Rgba,
        sample_type: SampleType::U8,
        bit_depth: BitDepth::B8,
        is_planar: false,
    };

    pub const RGBA16: Self = Self {
        layout: ChannelLayout::Rgba,
        sample_type: SampleType::U16,
        bit_depth: BitDepth::B16,
        is_planar: false,
    };

    pub const RGBA_F16: Self = Self {
        layout: ChannelLayout::Rgba,
        sample_type: SampleType::F16,
        bit_depth: BitDepth::B16,
        is_planar: false,
    };

    pub const RGBA_F32: Self = Self {
        layout: ChannelLayout::Rgba,
        sample_type: SampleType::F32,
        bit_depth: BitDepth::B32,
        is_planar: false,
    };

    /// Construct a validated [`PixelFormat`], ensuring `bit_depth <= sample_type.bit_depth()`
    /// and non-zero channel count.
    pub fn new(
        layout: ChannelLayout,
        sample_type: SampleType,
        bit_depth: BitDepth,
        is_planar: bool,
    ) -> ImgResult<Self> {
        let fmt = Self {
            layout,
            sample_type,
            bit_depth,
            is_planar,
        };
        fmt.validate()?;
        Ok(fmt)
    }

    /// Validate channel count and bit-depth-vs-container-type invariants.
    pub fn validate(&self) -> ImgResult<()> {
        if self.channel_count() == 0 {
            return Err(ImgError::malformed(
                "pixel format requires at least 1 channel",
                None,
            ));
        }
        let max_bits = self.sample_type.bit_depth().bits();
        if self.bit_depth.bits() == 0 || self.bit_depth.bits() > max_bits {
            return Err(ImgError::malformed_bounds(
                "bit depth out of range for container sample type",
                None,
                u64::from(max_bits),
                u64::from(self.bit_depth.bits()),
            ));
        }
        Ok(())
    }

    /// Number of channels.
    #[inline]
    pub const fn channel_count(&self) -> u16 {
        self.layout.channel_count()
    }

    /// Storage bytes per single channel sample.
    #[inline]
    pub const fn bytes_per_sample(&self) -> usize {
        self.sample_type.byte_size()
    }

    /// Checked total storage bytes per pixel across all channels.
    pub fn bytes_per_pixel(&self) -> ImgResult<usize> {
        self.validate()?;
        let channels = usize::from(self.channel_count());
        channels
            .checked_mul(self.bytes_per_sample())
            .ok_or_else(|| {
                ImgError::overflow(
                    "bytes_per_pixel",
                    Some(channels as u64),
                    Some(self.bytes_per_sample() as u64),
                )
            })
    }
}

/// Color gamut primaries (aligned with ITU-T H.273 / CICP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Primaries {
    #[default]
    Srgb,
    DisplayP3,
    Rec2020,
    AdobeRgb,
    ProPhotoRgb,
    Xyz,
    Unspecified,
    Custom(u8),
}

/// Electro-optical transfer function (aligned with ITU-T H.273 / CICP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransferFn {
    #[default]
    Srgb,
    Linear,
    Pq,
    Hlg,
    Gamma22,
    Gamma24,
    Unspecified,
    Custom(u8),
}

/// Alpha channel interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    #[default]
    Straight,
    Premultiplied,
    Opaque,
}

/// Coding-Independent Code Points (ITU-T H.273 / ISO/IEC 23091-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Cicp {
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
}

impl Cicp {
    pub const SRGB: Self = Self {
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };

    pub const DISPLAY_P3: Self = Self {
        color_primaries: 12,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        full_range: true,
    };

    pub const REC2020_PQ: Self = Self {
        color_primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 0,
        full_range: true,
    };

    pub const REC2020_HLG: Self = Self {
        color_primaries: 9,
        transfer_characteristics: 18,
        matrix_coefficients: 0,
        full_range: true,
    };

    /// Map CICP color primaries code to [`Primaries`].
    pub const fn to_primaries(self) -> Primaries {
        match self.color_primaries {
            1 => Primaries::Srgb,
            2 => Primaries::Unspecified,
            9 => Primaries::Rec2020,
            12 => Primaries::DisplayP3,
            other => Primaries::Custom(other),
        }
    }

    /// Map CICP transfer characteristics code to [`TransferFn`].
    pub const fn to_transfer_fn(self) -> TransferFn {
        match self.transfer_characteristics {
            1 => TransferFn::Srgb,
            2 => TransferFn::Unspecified,
            4 => TransferFn::Gamma22,
            8 => TransferFn::Linear,
            13 => TransferFn::Srgb,
            16 => TransferFn::Pq,
            18 => TransferFn::Hlg,
            other => TransferFn::Custom(other),
        }
    }
}

mod serde_opt_arc_bytes {
    use super::*;

    pub fn serialize<S>(val: &Option<Arc<[u8]>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match val {
            Some(bytes) => serializer.serialize_some(bytes.as_ref()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<Arc<[u8]>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt: Option<Vec<u8>> = Option::deserialize(deserializer)?;
        Ok(opt.map(Arc::from))
    }
}

/// Colorimetry, alpha semantics, CICP, and optional embedded ICC profile.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ColorInfo {
    pub primaries: Primaries,
    pub transfer: TransferFn,
    pub alpha: AlphaMode,
    pub cicp: Option<Cicp>,
    #[serde(with = "serde_opt_arc_bytes", default)]
    pub icc_profile: Option<Arc<[u8]>>,
}

impl ColorInfo {
    /// Standard sRGB with straight alpha.
    pub fn srgb() -> Self {
        Self {
            primaries: Primaries::Srgb,
            transfer: TransferFn::Srgb,
            alpha: AlphaMode::Straight,
            cicp: Some(Cicp::SRGB),
            icc_profile: None,
        }
    }

    /// Build [`ColorInfo`] from a CICP descriptor and alpha mode.
    pub fn from_cicp(cicp: Cicp, alpha: AlphaMode) -> Self {
        Self {
            primaries: cicp.to_primaries(),
            transfer: cicp.to_transfer_fn(),
            alpha,
            cicp: Some(cicp),
            icc_profile: None,
        }
    }
}

/// Validated tile grid dimensions (non-zero tile width and height).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileGridSpec {
    pub tile_width: u32,
    pub tile_height: u32,
}

impl Default for TileGridSpec {
    fn default() -> Self {
        Self {
            tile_width: CANONICAL_TILE_EDGE,
            tile_height: CANONICAL_TILE_EDGE,
        }
    }
}

impl TileGridSpec {
    /// Construct a validated [`TileGridSpec`] requiring `tile_width > 0` and `tile_height > 0`.
    pub fn new(tile_width: u32, tile_height: u32) -> ImgResult<Self> {
        if tile_width == 0 || tile_height == 0 {
            return Err(ImgError::malformed(
                "tile dimensions must be strictly positive",
                None,
            ));
        }
        Ok(Self {
            tile_width,
            tile_height,
        })
    }

    /// Compute `(cols, rows)` needed to cover `(width, height)` with overflow-safe ceiling division.
    pub fn grid_dims(&self, width: u32, height: u32) -> ImgResult<(u32, u32)> {
        if self.tile_width == 0 || self.tile_height == 0 {
            return Err(ImgError::malformed(
                "tile dimensions must be strictly positive",
                None,
            ));
        }
        let cols = width.div_ceil(self.tile_width);
        let rows = height.div_ceil(self.tile_height);
        Ok((cols, rows))
    }

    /// Compute total tile count `cols * rows` with checked `u64` multiplication.
    pub fn tile_count(&self, width: u32, height: u32) -> ImgResult<u64> {
        let (cols, rows) = self.grid_dims(width, height)?;
        u64::from(cols).checked_mul(u64::from(rows)).ok_or_else(|| {
            ImgError::overflow("tile_count", Some(u64::from(cols)), Some(u64::from(rows)))
        })
    }
}

/// EXIF / TIFF `Orientation` tag (`0x0112`, values `1..=8`) representing the D4 dihedral
/// transform required to display a coded raster upright (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Orientation {
    /// Tag `1`: row 0 is top, column 0 is left (identity).
    #[default]
    Normal = 1,
    /// Tag `2`: row 0 is top, column 0 is right (flip horizontally).
    FlipHorizontal = 2,
    /// Tag `3`: row 0 is bottom, column 0 is right (rotate 180°).
    Rotate180 = 3,
    /// Tag `4`: row 0 is bottom, column 0 is left (flip vertically).
    FlipVertical = 4,
    /// Tag `5`: row 0 is left, column 0 is top (transpose across the main diagonal).
    Transpose = 5,
    /// Tag `6`: row 0 is right, column 0 is top (rotate 90° clockwise to display upright).
    Rotate90 = 6,
    /// Tag `7`: row 0 is right, column 0 is bottom (transverse across the anti-diagonal).
    Transverse = 7,
    /// Tag `8`: row 0 is left, column 0 is bottom (rotate 270° clockwise to display upright).
    Rotate270 = 8,
}

impl Orientation {
    /// Parse a raw EXIF/TIFF orientation tag value (`1..=8`), returning `None` for `0` or `> 8`.
    #[inline]
    pub const fn from_exif(value: u16) -> Option<Self> {
        match value {
            1 => Some(Self::Normal),
            2 => Some(Self::FlipHorizontal),
            3 => Some(Self::Rotate180),
            4 => Some(Self::FlipVertical),
            5 => Some(Self::Transpose),
            6 => Some(Self::Rotate90),
            7 => Some(Self::Transverse),
            8 => Some(Self::Rotate270),
            _ => None,
        }
    }

    /// Return the numeric EXIF/TIFF tag value in `1..=8`.
    #[inline]
    pub const fn to_exif(self) -> u16 {
        self as u16
    }

    /// Returns `true` when this orientation is [`Self::Normal`] (no pixel transform needed).
    #[inline]
    pub const fn is_identity(self) -> bool {
        matches!(self, Self::Normal)
    }

    /// Returns `true` when applying this orientation swaps image width and height (`5..=8`).
    #[inline]
    pub const fn swaps_dimensions(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270
        )
    }

    /// Return `(width, height)` after applying this orientation to a coded raster.
    #[inline]
    pub const fn oriented_dims(self, width: u32, height: u32) -> (u32, u32) {
        if self.swaps_dimensions() {
            (height, width)
        } else {
            (width, height)
        }
    }

    /// Return the D4 group inverse such that applying `self` then `self.inverse()` is identity.
    #[inline]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Rotate90 => Self::Rotate270,
            Self::Rotate270 => Self::Rotate90,
            other => other,
        }
    }
}

/// Complete specification of an image or raster plane group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageSpec {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub color: ColorInfo,
    pub tile_grid: Option<TileGridSpec>,
    pub frame_count: u32,
    pub has_gain_map: bool,
    /// Optional EXIF/TIFF display orientation (`1..=8`) for the coded raster.
    #[serde(default)]
    pub orientation: Option<Orientation>,
    /// Optional raw TIFF-header EXIF metadata payload (without JPEG `Exif\0\0` or HEIF 4-byte
    /// offset preamble).
    #[serde(with = "serde_opt_arc_bytes", default)]
    pub exif: Option<Arc<[u8]>>,
}

impl ImageSpec {
    /// Construct a validated [`ImageSpec`] with default sRGB color and single frame.
    pub fn new(width: u32, height: u32, format: PixelFormat) -> ImgResult<Self> {
        if width == 0 || height == 0 {
            return Err(ImgError::malformed(
                "image dimensions must be strictly positive",
                None,
            ));
        }
        let _ = format.bytes_per_pixel()?;
        Ok(Self {
            width,
            height,
            format,
            color: ColorInfo::srgb(),
            tile_grid: None,
            frame_count: 1,
            has_gain_map: false,
            orientation: None,
            exif: None,
        })
    }

    /// Checked total pixel count (`width * height`) in `u64`.
    pub fn pixel_count(&self) -> ImgResult<u64> {
        u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .ok_or_else(|| {
                ImgError::overflow(
                    "pixel_count",
                    Some(u64::from(self.width)),
                    Some(u64::from(self.height)),
                )
            })
    }

    /// Checked byte stride for a single full-width row (`width * bytes_per_pixel`).
    pub fn row_bytes(&self) -> ImgResult<usize> {
        let bpp = self.format.bytes_per_pixel()? as u64;
        let row_u64 = u64::from(self.width).checked_mul(bpp).ok_or_else(|| {
            ImgError::overflow("row_bytes", Some(u64::from(self.width)), Some(bpp))
        })?;
        usize::try_from(row_u64)
            .map_err(|_| ImgError::overflow("row_bytes_usize", Some(row_u64), None))
    }

    /// Checked total buffer byte size in `u64` (safe on 32-bit platforms before `usize` narrowing).
    pub fn buffer_bytes_u64(&self) -> ImgResult<u64> {
        let pixels = self.pixel_count()?;
        let bpp = self.format.bytes_per_pixel()? as u64;
        pixels
            .checked_mul(bpp)
            .ok_or_else(|| ImgError::overflow("buffer_bytes", Some(pixels), Some(bpp)))
    }

    /// Checked total buffer byte size as `usize`.
    pub fn buffer_bytes(&self) -> ImgResult<usize> {
        let total_u64 = self.buffer_bytes_u64()?;
        usize::try_from(total_u64)
            .map_err(|_| ImgError::overflow("buffer_bytes_usize", Some(total_u64), None))
    }

    /// Checked tile count if `tile_grid` is configured.
    pub fn tile_count(&self) -> ImgResult<Option<u64>> {
        self.tile_grid
            .as_ref()
            .map(|grid| grid.tile_count(self.width, self.height))
            .transpose()
    }
}

// Appended at EOF so `wasm32` panic-location line numbers and codegen in
// `minimal` and `web_default` builds remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
impl PixelFormat {
    /// Interleaved 8-bit CMYK (`4` bytes/pixel, `PhotometricInterpretation = 5` in TIFF).
    pub const CMYK8: Self = Self {
        layout: ChannelLayout::Cmyk,
        sample_type: SampleType::U8,
        bit_depth: BitDepth::B8,
        is_planar: false,
    };

    /// Interleaved 16-bit CMYK (`8` bytes/pixel, native-endian `u16` samples).
    pub const CMYK16: Self = Self {
        layout: ChannelLayout::Cmyk,
        sample_type: SampleType::U16,
        bit_depth: BitDepth::B16,
        is_planar: false,
    };
}

#[cfg(not(target_arch = "wasm32"))]
impl Orientation {
    /// Map a coordinate `(ox, oy)` in the upright (oriented) raster back to its
    /// corresponding `(sx, sy)` coordinate in the coded `src_w × src_h` raster.
    ///
    /// Callers must ensure `ox < ow` and `oy < oh` where
    /// `(ow, oh) = self.oriented_dims(src_w, src_h)`.
    #[inline]
    pub const fn map_oriented_to_source(
        self,
        ox: usize,
        oy: usize,
        src_w: usize,
        src_h: usize,
    ) -> (usize, usize) {
        match self {
            Self::Normal => (ox, oy),
            Self::FlipHorizontal => (src_w - 1 - ox, oy),
            Self::Rotate180 => (src_w - 1 - ox, src_h - 1 - oy),
            Self::FlipVertical => (ox, src_h - 1 - oy),
            Self::Transpose => (oy, ox),
            Self::Rotate90 => (oy, src_h - 1 - ox),
            Self::Transverse => (src_w - 1 - oy, src_h - 1 - ox),
            Self::Rotate270 => (src_w - 1 - oy, ox),
        }
    }
}
