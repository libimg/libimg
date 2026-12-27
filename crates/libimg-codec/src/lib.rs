#![forbid(unsafe_code)]

//! Clean-room image decoders/encoders (`PNM`/`PAM`, `QOI`, `PNG`, `JPEG`, packed `RAW` Bayer,
//! `DNG`, `TIFF`, `WebP`, `OpenEXR`, `GIF`, `BMP`, `TGA`, `HDR`, `ICO`, `AVIF`, `farbfeld`,
//! `DDS`, `PSD`/`PSB`) and `B1–B10` adversarial container preflight guards for `libimg`.

#[cfg(feature = "avif")]
pub mod avif_codec;
#[cfg(feature = "bmp")]
pub mod bmp_codec;
#[cfg(feature = "dds")]
pub mod dds;
#[cfg(feature = "dng")]
pub mod dng_codec;
pub mod exif;
#[cfg(feature = "exr")]
pub mod exr_codec;
#[cfg(feature = "farbfeld")]
pub mod farbfeld;
pub mod gainmap;
#[cfg(feature = "gif")]
pub mod gif_codec;
#[cfg(feature = "hdr")]
pub mod hdr_codec;
#[cfg(feature = "ico")]
pub mod ico_codec;
#[cfg(feature = "jpeg")]
pub mod jpeg_codec;
pub mod plugin;
#[cfg(feature = "png")]
pub mod png_codec;
#[cfg(feature = "pnm")]
pub mod pnm;
#[cfg(not(feature = "pnm"))]
mod pnm;
pub mod preflight;
#[cfg(feature = "psd")]
pub mod psd;
#[cfg(feature = "qoi")]
pub mod qoi;
#[cfg(feature = "raw")]
pub mod raw_codec;
#[cfg(feature = "raw")]
pub mod raw_unpack;
pub mod sequence;
pub mod stream;
#[cfg(feature = "tga")]
pub mod tga_codec;
#[cfg(feature = "tiff")]
pub mod tiff_codec;
#[cfg(feature = "webp")]
pub mod webp_codec;

use std::path::Path;

use libimg_core::{
    BitDepth, ChannelLayout, CodecRegistry, DecodeCapabilities, ImageSpec, ImgError, ImgResult,
    Orientation, PixelFormat, ResourceBudget, SampleType,
};
#[cfg(any(
    feature = "png",
    feature = "jpeg",
    feature = "pnm",
    feature = "qoi",
    feature = "raw",
    feature = "tiff",
    feature = "webp",
    feature = "exr",
    feature = "gif",
    feature = "dng",
    feature = "bmp",
    feature = "tga",
    feature = "hdr",
    feature = "ico",
    feature = "avif",
    feature = "farbfeld",
    feature = "dds",
    feature = "psd"
))]
use libimg_core::{CodecInfo, CodecOrigin, FormatProbe, SeekTier};
use serde::{Deserialize, Serialize};

#[cfg(feature = "avif")]
pub use avif_codec::{
    AvifBitDepth, AvifEncodeOptions, decode_avif, decode_avif_frames, encode_avif,
    encode_avif_frames, encode_avif_frames_with_options, encode_avif_with_budget,
    encode_avif_with_gain_map, encode_avif_with_options,
};
#[cfg(feature = "bmp")]
pub use bmp_codec::{decode_bmp, encode_bmp};
#[cfg(feature = "dds")]
pub use dds::{decode_dds, encode_dds};
#[cfg(feature = "dng")]
pub use dng_codec::{decode_dng, develop_dng, encode_dng};
pub use exif::{
    build_minimal_exif_orientation, parse_exif_orientation, set_exif_orientation,
    strip_exif_prefix, unwrap_heif_exif,
};

#[cfg(feature = "exr")]
pub use exr_codec::{
    ExrCompression, ExrEncodeOptions, decode_exr, encode_exr, encode_exr_with_options,
};
#[cfg(feature = "farbfeld")]
pub use farbfeld::{decode_farbfeld, encode_farbfeld};
pub use gainmap::{
    GainMap, GainMapImageFormat, GainMapKind, Iso21496Channel, Iso21496Metadata, parse_iso_21496_1,
};
#[cfg(feature = "gif")]
pub use gif_codec::{
    GifDecodedFrame, GifDisposal, GifFrameInput, decode_gif, decode_gif_frames, encode_gif,
    encode_gif_frames,
};
#[cfg(feature = "hdr")]
pub use hdr_codec::{decode_hdr, encode_hdr};
#[cfg(feature = "ico")]
pub use ico_codec::{
    IcoEntryInput, IcoPayloadFormat, decode_ico, decode_ico_entries, encode_ico, encode_ico_entries,
};
#[cfg(feature = "jpeg")]
pub use jpeg_codec::{
    JPEG_ICC_MAX_CHUNK_BYTES, JPEG_ICC_MAX_TOTAL_BYTES, JpegMetadata, decode_jpeg, embed_jpeg_icc,
    embed_jpeg_metadata,
};
#[cfg(feature = "jpeg_encode")]
pub use jpeg_codec::{
    JpegEncodeOptions, JpegSubsampling, encode_jpeg, encode_jpeg_with_budget,
    encode_jpeg_with_options,
};
pub use plugin::{CodecPlugin, validate_plugin_image, validate_plugin_preflight};
#[cfg(feature = "png")]
pub use png_codec::{decode_png, decode_png_frames, encode_png, encode_png_frames};
#[cfg(feature = "pnm")]
pub use pnm::{PnmKind, decode_pnm, encode_pam, encode_pnm};
pub use preflight::{
    ContainerKind, PREFLIGHT_HEADER_WINDOW, PreflightReport, check_container_prefix_preflight,
    check_container_preflight, check_source_preflight, is_avif_brand, sniff_container,
};
#[cfg(feature = "psd")]
pub use psd::decode_psd;
#[cfg(feature = "qoi")]
pub use qoi::{decode_qoi, encode_qoi};
#[cfg(feature = "raw")]
pub use raw_codec::{
    decode_camera_raw, decode_camera_raw_with_profile, decode_camera_raw_with_registry,
    develop_camera_raw,
};
#[cfg(feature = "raw")]
pub use raw_unpack::{RawPackFormat, RawUnpackParams, pack_raw_bayer, unpack_raw_bayer};
pub use sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, decode_frames,
    decode_frames_source, encode_frames, encode_frames_with_budget,
};
#[cfg(feature = "tga")]
pub use tga_codec::{decode_tga, encode_tga};
#[cfg(feature = "tiff")]
pub use tiff_codec::{
    TiffCompression, TiffEncodeOptions, decode_tiff, decode_tiff_frames, decode_tiff_pages,
    encode_tiff, encode_tiff_frames, encode_tiff_frames_with_options, encode_tiff_pages,
    encode_tiff_pages_with_options, encode_tiff_with_options,
};
#[cfg(feature = "webp")]
pub use webp_codec::{decode_webp, decode_webp_frames, encode_webp, encode_webp_frames};

/// Built-in image codec family supported by `libimg-codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodecFormat {
    Pnm,
    Qoi,
    Png,
    Jpeg,
    Raw,
    Dng,
    Tiff,
    Webp,
    Exr,
    Gif,
    Bmp,
    Tga,
    Hdr,
    Ico,
    Avif,
    Farbfeld,
    Dds,
    Psd,
}

impl CodecFormat {
    /// Canonical codec registry identifier.
    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Pnm => "pnm",
            Self::Qoi => "qoi",
            Self::Png => "png",
            Self::Jpeg => "jpeg",
            Self::Raw => "raw",
            Self::Dng => "dng",
            Self::Tiff => "tiff",
            Self::Webp => "webp",
            Self::Exr => "exr",
            Self::Gif => "gif",
            Self::Bmp => "bmp",
            Self::Tga => "tga",
            Self::Hdr => "hdr",
            Self::Ico => "ico",
            Self::Avif => "avif",
            Self::Farbfeld => "farbfeld",
            Self::Dds => "dds",
            Self::Psd => "psd",
        }
    }

    /// Map a registry codec ID string to [`CodecFormat`].
    pub fn from_id(id: &str) -> Option<Self> {
        if id.starts_with('.') {
            return None;
        }
        Self::from_extension(id).or_else(|| match id.to_ascii_lowercase().as_str() {
            "raw" | "bayer" => Some(Self::Raw),
            "openexr" => Some(Self::Exr),
            "farbfeld" => Some(Self::Farbfeld),
            _ => None,
        })
    }

    /// Map a filename extension (case-insensitive, with or without a single leading `.`)
    /// to [`CodecFormat`].
    ///
    /// Headerless Bayer RAW (`.raw`) is intentionally excluded because it requires explicit
    /// `RawUnpackParams` / `RawPackFormat`; use [`Self::from_id`] for registry IDs.
    pub fn from_extension(ext: &str) -> Option<Self> {
        let ext = ext.strip_prefix('.').unwrap_or(ext);
        match ext.to_ascii_lowercase().as_str() {
            "png" | "apng" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpeg),
            "webp" => Some(Self::Webp),
            "gif" => Some(Self::Gif),
            "qoi" => Some(Self::Qoi),
            "pnm" | "pam" | "ppm" | "pgm" | "pbm" => Some(Self::Pnm),
            "tiff" | "tif" => Some(Self::Tiff),
            "exr" => Some(Self::Exr),
            "dng" => Some(Self::Dng),
            "bmp" | "dib" => Some(Self::Bmp),
            "tga" | "targa" => Some(Self::Tga),
            "hdr" | "rgbe" | "pic" => Some(Self::Hdr),
            "ico" => Some(Self::Ico),
            "avif" => Some(Self::Avif),
            "ff" => Some(Self::Farbfeld),
            "dds" => Some(Self::Dds),
            "psd" | "psb" => Some(Self::Psd),
            "cr2" | "nef" | "arw" | "orf" | "rw2" | "raf" => Some(Self::Raw),
            _ => None,
        }
    }

    /// Infer [`CodecFormat`] from `path`'s file extension without touching the filesystem.
    ///
    /// Returns [`ImgError::UnsupportedFeature`] when `path` has no extension, a non-UTF-8
    /// extension, or an unrecognized extension.
    pub fn from_path(path: impl AsRef<Path>) -> ImgResult<Self> {
        let path = path.as_ref();
        let Some(ext_os) = path.extension() else {
            return Err(ImgError::unsupported(
                format!(
                    "path `{}` has no file extension; specify a CodecFormat explicitly",
                    path.display()
                ),
                None,
            ));
        };
        let Some(ext) = ext_os.to_str() else {
            return Err(ImgError::unsupported(
                format!("path `{}` has a non-UTF-8 file extension", path.display()),
                None,
            ));
        };
        Self::from_extension(ext).ok_or_else(|| {
            ImgError::unsupported(format!("unsupported image file extension `.{ext}`"), None)
        })
    }
}

/// Owned decoded pixel raster paired with validated [`ImageSpec`] and [`DecodeCapabilities`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub spec: ImageSpec,
    pub capabilities: DecodeCapabilities,
    pub data: Vec<u8>,
    /// Optional preserved ISO 21496-1 / UltraHDR gain-map payload (JPEG MPF or AVIF `tmap`/`auxl`).
    pub gain_map: Option<GainMap>,
}

impl DecodedImage {
    /// Construct a validated [`DecodedImage`] checking exact `spec.buffer_bytes() == data.len()`.
    pub fn new(
        spec: ImageSpec,
        capabilities: DecodeCapabilities,
        data: Vec<u8>,
    ) -> ImgResult<Self> {
        let expected = spec.buffer_bytes()?;
        if data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "decoded pixel buffer byte length mismatch",
                None,
                expected as u64,
                data.len() as u64,
            ));
        }
        Ok(Self {
            spec,
            capabilities,
            data,
            gain_map: None,
        })
    }

    /// Attach or replace the preserved [`GainMap`] payload, updating [`ImageSpec::has_gain_map`].
    #[inline]
    pub fn with_gain_map(mut self, gain_map: Option<GainMap>) -> Self {
        self.spec.has_gain_map = gain_map.is_some();
        self.gain_map = gain_map;
        self
    }

    /// Image width in pixels.
    #[inline]
    pub const fn width(&self) -> u32 {
        self.spec.width
    }

    /// Image height in pixels.
    #[inline]
    pub const fn height(&self) -> u32 {
        self.spec.height
    }

    /// Image `(width, height)` in pixels.
    #[inline]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.spec.width, self.spec.height)
    }

    /// Full [`PixelFormat`] descriptor (layout, sample type, bit depth, planarity).
    #[inline]
    pub const fn pixel_format(&self) -> PixelFormat {
        self.spec.format
    }

    /// Scalar [`SampleType`] stored per channel.
    #[inline]
    pub const fn sample_type(&self) -> SampleType {
        self.spec.format.sample_type
    }

    /// Semantic [`ChannelLayout`] of each pixel.
    #[inline]
    pub const fn channel_layout(&self) -> ChannelLayout {
        self.spec.format.layout
    }

    /// Validated per-sample [`BitDepth`].
    #[inline]
    pub const fn bit_depth(&self) -> BitDepth {
        self.spec.format.bit_depth
    }

    /// Returns `true` when channels are stored in planar rather than interleaved order.
    #[inline]
    pub const fn is_planar(&self) -> bool {
        self.spec.format.is_planar
    }

    /// Number of frames/pages recorded in [`ImageSpec::frame_count`].
    #[inline]
    pub const fn frame_count(&self) -> u32 {
        self.spec.frame_count
    }

    /// Borrow the raw native-endian pixel buffer bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Borrow the validated [`ImageSpec`].
    #[inline]
    pub const fn spec(&self) -> &ImageSpec {
        &self.spec
    }

    /// Borrow the [`DecodeCapabilities`] reported when this image was produced.
    #[inline]
    pub const fn capabilities(&self) -> &DecodeCapabilities {
        &self.capabilities
    }

    /// Borrow the raw TIFF-headered EXIF metadata blob, if present.
    #[inline]
    pub fn exif(&self) -> Option<&[u8]> {
        self.spec.exif.as_deref()
    }

    /// Return the parsed EXIF [`Orientation`] (`1..=8`), if present and valid.
    #[inline]
    pub const fn orientation(&self) -> Option<Orientation> {
        self.spec.orientation
    }

    /// Borrow the preserved ISO 21496-1 / UltraHDR [`GainMap`] payload, if present.
    #[inline]
    pub const fn gain_map(&self) -> Option<&GainMap> {
        self.gain_map.as_ref()
    }

    /// Decode native-endian `u16` sample vector when `spec.format.sample_type == SampleType::U16`.
    pub fn samples_u16(&self) -> ImgResult<Vec<u16>> {
        if self.spec.format.sample_type != SampleType::U16 {
            return Err(ImgError::unsupported(
                format!(
                    "samples_u16 requires SampleType::U16, got {:?}",
                    self.spec.format.sample_type
                ),
                None,
            ));
        }
        let mut out = Vec::with_capacity(self.data.len() / 2);
        for pair in self.data.as_chunks::<2>().0 {
            out.push(u16::from_ne_bytes([pair[0], pair[1]]));
        }
        Ok(out)
    }

    /// Decode native-endian `f32` sample vector when `spec.format.sample_type == SampleType::F32`.
    pub fn samples_f32(&self) -> ImgResult<Vec<f32>> {
        if self.spec.format.sample_type != SampleType::F32 {
            return Err(ImgError::unsupported(
                format!(
                    "samples_f32 requires SampleType::F32, got {:?}",
                    self.spec.format.sample_type
                ),
                None,
            ));
        }
        let mut out = Vec::with_capacity(self.data.len() / 4);
        for quad in self.data.as_chunks::<4>().0 {
            out.push(f32::from_ne_bytes([quad[0], quad[1], quad[2], quad[3]]));
        }
        Ok(out)
    }

    /// Convert interleaved `U8`/`U16` pixels (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) into normalized
    /// linear-range `[0.0, 1.0]` RGBA `f32` pixels (`Vec<[f32; 4]>`).
    pub fn to_rgba_f32(&self) -> ImgResult<Vec<[f32; 4]>> {
        if self.spec.format.is_planar {
            return Err(ImgError::unsupported(
                "to_rgba_f32 requires interleaved pixels",
                None,
            ));
        }
        let px_count = usize::try_from(self.spec.pixel_count()?)
            .map_err(|_| ImgError::overflow("decoded_px_count_usize", None, None))?;
        let mut out = Vec::with_capacity(px_count);

        match (self.spec.format.sample_type, self.spec.format.layout) {
            (SampleType::U8, ChannelLayout::Gray) => {
                for &v in &self.data {
                    let f = f32::from(v) / 255.0;
                    out.push([f, f, f, 1.0]);
                }
            }
            (SampleType::U8, ChannelLayout::GrayAlpha) => {
                for px in self.data.as_chunks::<2>().0 {
                    let g = f32::from(px[0]) / 255.0;
                    let a = f32::from(px[1]) / 255.0;
                    out.push([g, g, g, a]);
                }
            }
            (SampleType::U8, ChannelLayout::Rgb) => {
                for px in self.data.as_chunks::<3>().0 {
                    out.push([
                        f32::from(px[0]) / 255.0,
                        f32::from(px[1]) / 255.0,
                        f32::from(px[2]) / 255.0,
                        1.0,
                    ]);
                }
            }
            (SampleType::U8, ChannelLayout::Rgba) => {
                for px in self.data.as_chunks::<4>().0 {
                    out.push([
                        f32::from(px[0]) / 255.0,
                        f32::from(px[1]) / 255.0,
                        f32::from(px[2]) / 255.0,
                        f32::from(px[3]) / 255.0,
                    ]);
                }
            }
            (SampleType::U16, ChannelLayout::Gray) => {
                let scale =
                    f32::from((1u32 << self.spec.format.bit_depth.bits()).saturating_sub(1) as u16);
                for pair in self.data.as_chunks::<2>().0 {
                    let g = f32::from(u16::from_ne_bytes([pair[0], pair[1]])) / scale;
                    out.push([g, g, g, 1.0]);
                }
            }
            (SampleType::U16, ChannelLayout::GrayAlpha) => {
                let scale =
                    f32::from((1u32 << self.spec.format.bit_depth.bits()).saturating_sub(1) as u16);
                for chunk in self.data.as_chunks::<4>().0 {
                    let g = f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale;
                    let a = f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale;
                    out.push([g, g, g, a]);
                }
            }
            (SampleType::U16, ChannelLayout::Rgb) => {
                let scale =
                    f32::from((1u32 << self.spec.format.bit_depth.bits()).saturating_sub(1) as u16);
                for chunk in self.data.as_chunks::<6>().0 {
                    out.push([
                        f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[4], chunk[5]])) / scale,
                        1.0,
                    ]);
                }
            }
            (SampleType::U16, ChannelLayout::Rgba) => {
                let scale =
                    f32::from((1u32 << self.spec.format.bit_depth.bits()).saturating_sub(1) as u16);
                for chunk in self.data.as_chunks::<8>().0 {
                    out.push([
                        f32::from(u16::from_ne_bytes([chunk[0], chunk[1]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[2], chunk[3]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[4], chunk[5]])) / scale,
                        f32::from(u16::from_ne_bytes([chunk[6], chunk[7]])) / scale,
                    ]);
                }
            }
            (SampleType::F32, ChannelLayout::Rgb) => {
                for chunk in self.data.as_chunks::<12>().0 {
                    out.push([
                        f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                        f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                        f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                        1.0,
                    ]);
                }
            }
            (SampleType::F32, ChannelLayout::Rgba) => {
                for chunk in self.data.as_chunks::<16>().0 {
                    out.push([
                        f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                        f32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                        f32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                        f32::from_ne_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                    ]);
                }
            }
            (st, layout) => {
                return Err(ImgError::unsupported(
                    format!("to_rgba_f32 does not support {st:?} {layout:?}"),
                    None,
                ));
            }
        }
        Ok(out)
    }

    /// Reconstruct a [`DecodedImage`] with `target_spec` from normalized RGBA `f32` pixels.
    pub fn from_rgba_f32(
        target_spec: ImageSpec,
        capabilities: DecodeCapabilities,
        rgba: &[[f32; 4]],
    ) -> ImgResult<Self> {
        let px_count = usize::try_from(target_spec.pixel_count()?)
            .map_err(|_| ImgError::overflow("from_rgba_f32_px_usize", None, None))?;
        if rgba.len() != px_count {
            return Err(ImgError::malformed_bounds(
                "RGBA f32 slice length mismatch",
                None,
                px_count as u64,
                rgba.len() as u64,
            ));
        }

        let mut data = Vec::with_capacity(target_spec.buffer_bytes()?);
        let q8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
        let scale16 = if target_spec.format.sample_type == SampleType::U16 {
            let bits = target_spec.format.bit_depth.bits().min(16);
            ((1u32 << bits) - 1) as f32
        } else {
            0.0
        };
        let q16 = |v: f32| -> u16 { (v.clamp(0.0, 1.0) * scale16).round() as u16 };

        match (target_spec.format.sample_type, target_spec.format.layout) {
            (SampleType::U8, ChannelLayout::Gray) => {
                for p in rgba {
                    data.push(q8(p[0]));
                }
            }
            (SampleType::U8, ChannelLayout::GrayAlpha) => {
                for p in rgba {
                    data.push(q8(p[0]));
                    data.push(q8(p[3]));
                }
            }
            (SampleType::U8, ChannelLayout::Rgb) => {
                for p in rgba {
                    data.push(q8(p[0]));
                    data.push(q8(p[1]));
                    data.push(q8(p[2]));
                }
            }
            (SampleType::U8, ChannelLayout::Rgba) => {
                for p in rgba {
                    data.push(q8(p[0]));
                    data.push(q8(p[1]));
                    data.push(q8(p[2]));
                    data.push(q8(p[3]));
                }
            }
            (SampleType::U16, ChannelLayout::Gray) => {
                for p in rgba {
                    data.extend_from_slice(&q16(p[0]).to_ne_bytes());
                }
            }
            (SampleType::U16, ChannelLayout::GrayAlpha) => {
                for p in rgba {
                    data.extend_from_slice(&q16(p[0]).to_ne_bytes());
                    data.extend_from_slice(&q16(p[3]).to_ne_bytes());
                }
            }
            (SampleType::U16, ChannelLayout::Rgb) => {
                for p in rgba {
                    data.extend_from_slice(&q16(p[0]).to_ne_bytes());
                    data.extend_from_slice(&q16(p[1]).to_ne_bytes());
                    data.extend_from_slice(&q16(p[2]).to_ne_bytes());
                }
            }
            (SampleType::U16, ChannelLayout::Rgba) => {
                for p in rgba {
                    data.extend_from_slice(&q16(p[0]).to_ne_bytes());
                    data.extend_from_slice(&q16(p[1]).to_ne_bytes());
                    data.extend_from_slice(&q16(p[2]).to_ne_bytes());
                    data.extend_from_slice(&q16(p[3]).to_ne_bytes());
                }
            }
            (SampleType::F32, ChannelLayout::Rgb) => {
                for p in rgba {
                    for ch in &p[..3] {
                        data.extend_from_slice(&ch.to_ne_bytes());
                    }
                }
            }
            (SampleType::F32, ChannelLayout::Rgba) => {
                for p in rgba {
                    for ch in p {
                        data.extend_from_slice(&ch.to_ne_bytes());
                    }
                }
            }
            (st, layout) => {
                return Err(ImgError::unsupported(
                    format!("from_rgba_f32 does not support {st:?} {layout:?}"),
                    None,
                ));
            }
        }

        Self::new(target_spec, capabilities, data)
    }
}

/// Register all enabled built-in `libimg-codec` formats into `registry`.
pub fn register_builtin_codecs(registry: &mut CodecRegistry) -> ImgResult<()> {
    let _ = registry;
    #[cfg(feature = "png")]
    registry.register_or_replace(CodecInfo {
        id: "png".to_owned(),
        display_name: "PNG (Portable Network Graphics)".to_owned(),
        probe: FormatProbe::new(
            "png",
            "image/png",
            vec!["png".to_owned(), "apng".to_owned()],
            0,
            vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 16,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 100,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "jpeg")]
    registry.register_or_replace(CodecInfo {
        id: "jpeg".to_owned(),
        display_name: "JPEG (JFIF / Exif)".to_owned(),
        probe: FormatProbe::new(
            "jpeg",
            "image/jpeg",
            vec!["jpg".to_owned(), "jpeg".to_owned()],
            0,
            vec![0xFF, 0xD8, 0xFF],
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBMinusRestartScan,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 8,
            shrink_scales: 4,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: cfg!(feature = "jpeg_encode"),
        priority: 100,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "tiff")]
    registry.register_or_replace(CodecInfo {
        id: "tiff".to_owned(),
        display_name: "TIFF / BigTIFF".to_owned(),
        probe: FormatProbe::new(
            "tiff",
            "image/tiff",
            vec!["tif".to_owned(), "tiff".to_owned()],
            0,
            b"II\x2A\x00".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: 32,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 95,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "webp")]
    registry.register_or_replace(CodecInfo {
        id: "webp".to_owned(),
        display_name: "WebP (VP8 / VP8L / VP8X)".to_owned(),
        probe: FormatProbe::new(
            "webp",
            "image/webp",
            vec!["webp".to_owned()],
            0,
            b"RIFF\0\0\0\0WEBP".to_vec(),
            Some(vec![
                0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
            ]),
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 8,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 95,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "exr")]
    registry.register_or_replace(CodecInfo {
        id: "exr".to_owned(),
        display_name: "OpenEXR (HDR f16/f32)".to_owned(),
        probe: FormatProbe::new(
            "exr",
            "image/x-exr",
            vec!["exr".to_owned()],
            0,
            vec![0x76, 0x2F, 0x31, 0x01],
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 32,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 95,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "gif")]
    registry.register_or_replace(CodecInfo {
        id: "gif".to_owned(),
        display_name: "GIF (87a / 89a)".to_owned(),
        probe: FormatProbe::new(
            "gif",
            "image/gif",
            vec!["gif".to_owned()],
            0,
            b"GIF8".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 8,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 90,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "qoi")]
    registry.register_or_replace(CodecInfo {
        id: "qoi".to_owned(),
        display_name: "QOI (Quite OK Image)".to_owned(),
        probe: FormatProbe::new(
            "qoi",
            "image/qoi",
            vec!["qoi".to_owned()],
            0,
            b"qoif".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 8,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 90,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "pnm")]
    registry.register_or_replace(CodecInfo {
        id: "pnm".to_owned(),
        display_name: "PNM / PAM (P5, P6, P7)".to_owned(),
        probe: FormatProbe::new(
            "pnm",
            "image/x-portable-anymap",
            vec![
                "pnm".to_owned(),
                "pgm".to_owned(),
                "ppm".to_owned(),
                "pam".to_owned(),
            ],
            0,
            vec![b'P', 0x30],
            Some(vec![0xFF, 0xF8]), // matches 'P' + '0'..'7'
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: 16,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 80,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "raw")]
    registry.register_or_replace(CodecInfo {
        id: "raw".to_owned(),
        display_name: "Camera RAW (CR2/NEF/ARW/ORF/RW2/RAF) & Bayer Unpack".to_owned(),
        probe: FormatProbe::new(
            "raw",
            "image/x-raw",
            vec![
                "raw".to_owned(),
                "cfa".to_owned(),
                "dng".to_owned(),
                "cr2".to_owned(),
                "nef".to_owned(),
                "arw".to_owned(),
                "orf".to_owned(),
                "rw2".to_owned(),
                "raf".to_owned(),
            ],
            0,
            b"II\x2A\x00".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: 16,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: false,
        priority: 60,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "dng")]
    registry.register_or_replace(CodecInfo {
        id: "dng".to_owned(),
        display_name: "DNG (Digital Negative Bayer CFA)".to_owned(),
        probe: FormatProbe::new(
            "dng",
            "image/x-adobe-dng",
            vec!["dng".to_owned()],
            0,
            b"II\x2A\x00".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierATile2D,
            supports_roi: true,
            supports_streaming: false,
            max_bit_depth: 16,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 90,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "bmp")]
    registry.register_or_replace(CodecInfo {
        id: "bmp".to_owned(),
        display_name: "BMP (Windows / OS/2 DIB)".to_owned(),
        probe: FormatProbe::new(
            "bmp",
            "image/bmp",
            vec!["bmp".to_owned(), "dib".to_owned()],
            0,
            b"BM".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 8,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 85,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "tga")]
    registry.register_or_replace(CodecInfo {
        id: "tga".to_owned(),
        display_name: "TGA (Truevision Targa)".to_owned(),
        probe: FormatProbe::new(
            "tga",
            "image/x-tga",
            vec!["tga".to_owned(), "targa".to_owned()],
            0,
            // TGA 2.0 signature lives in the trailing footer (sniffed by `sniff_container`);
            // storing it here satisfies `FormatProbe` without false-matching arbitrary headers.
            b"TRUEVISION-XFILE.\0".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 8,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 50,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "hdr")]
    registry.register_or_replace(CodecInfo {
        id: "hdr".to_owned(),
        display_name: "Radiance HDR (RGBE / XYZE)".to_owned(),
        probe: FormatProbe::new(
            "hdr",
            "image/vnd.radiance",
            vec!["hdr".to_owned(), "rgbe".to_owned(), "pic".to_owned()],
            0,
            b"#?RADIANCE".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCSequential,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 32,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 90,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "ico")]
    registry.register_or_replace(CodecInfo {
        id: "ico".to_owned(),
        display_name: "ICO (Windows Icon)".to_owned(),
        probe: FormatProbe::new(
            "ico",
            "image/vnd.microsoft.icon",
            vec!["ico".to_owned()],
            0,
            vec![0x00, 0x00, 0x01, 0x00],
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 8,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 85,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "avif")]
    registry.register_or_replace(CodecInfo {
        id: "avif".to_owned(),
        display_name: "AVIF (AV1 Image File Format)".to_owned(),
        probe: FormatProbe::new(
            "avif",
            "image/avif",
            vec!["avif".to_owned()],
            4,
            b"ftypavif".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCMinusMultiPass,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 10,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 95,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "farbfeld")]
    registry.register_or_replace(CodecInfo {
        id: "farbfeld".to_owned(),
        display_name: "farbfeld".to_owned(),
        probe: FormatProbe::new(
            "farbfeld",
            "image/x-farbfeld",
            vec!["ff".to_owned()],
            0,
            b"farbfeld".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierBStrip1D,
            supports_roi: false,
            supports_streaming: true,
            max_bit_depth: 16,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 85,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "dds")]
    registry.register_or_replace(CodecInfo {
        id: "dds".to_owned(),
        display_name: "DirectDraw Surface (DDS)".to_owned(),
        probe: FormatProbe::new(
            "dds",
            "image/vnd-ms.dds",
            vec!["dds".to_owned()],
            0,
            b"DDS ".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierATile2D,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 32,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: true,
        priority: 85,
        origin: CodecOrigin::Builtin,
    })?;
    #[cfg(feature = "psd")]
    registry.register_or_replace(CodecInfo {
        id: "psd".to_owned(),
        display_name: "Adobe Photoshop (PSD / PSB)".to_owned(),
        probe: FormatProbe::new(
            "psd",
            "image/vnd.adobe.photoshop",
            vec!["psd".to_owned(), "psb".to_owned()],
            0,
            b"8BPS".to_vec(),
            None,
        )?,
        capabilities: DecodeCapabilities {
            seek_tier: SeekTier::TierCMinusMultiPass,
            supports_roi: false,
            supports_streaming: false,
            max_bit_depth: 32,
            ..DecodeCapabilities::default()
        },
        can_decode: true,
        can_encode: false,
        priority: 85,
        origin: CodecOrigin::Builtin,
    })?;

    Ok(())
}

/// Unforgeable proof that [`check_container_preflight`] succeeded on `(src, budget)`.
///
/// Both `src` and `budget` are stored as private shared borrows so callers (such as
/// `ImgContext::decode_bytes` and [`decode_auto`]) can inspect [`Self::report`] and then decode
/// via [`Self::decode_format`] without executing `B1–B10` preflight twice, while making it
/// impossible to substitute a different buffer or tighten the budget between preflight and decode.
#[derive(Debug)]
pub struct PreflightedBytes<'a> {
    src: &'a [u8],
    budget: &'a ResourceBudget,
    report: PreflightReport,
    hints: preflight::PreflightHints,
}

impl<'a> PreflightedBytes<'a> {
    /// Run complete `B1–B10` container preflight on `src` under `budget` and return a bound token.
    pub fn check(src: &'a [u8], budget: &'a ResourceBudget) -> ImgResult<Self> {
        let (report, hints) = preflight::check_container_preflight_with_hints(src, budget)?;
        Ok(Self {
            src,
            budget,
            report,
            hints,
        })
    }

    /// Return the validated [`PreflightReport`] produced for this input and budget.
    #[inline]
    pub fn report(&self) -> &PreflightReport {
        &self.report
    }

    /// Return `true` when `src` was identified during preflight as a TIFF-based vendor camera RAW.
    #[cfg(feature = "raw")]
    #[inline]
    pub fn is_tiff_camera_raw(&self) -> bool {
        self.hints.tiff_is_camera_raw
    }

    /// Decode the already-preflighted bytes using `format` without re-running
    /// [`check_container_preflight`].
    pub fn decode_format(self, format: CodecFormat) -> ImgResult<DecodedImage> {
        self.decode_format_with_simd(format, false)
    }

    /// Same as [`Self::decode_format`], forwarding `simd_enabled` to codecs that support opt-in
    /// isolated `libimg-simd` kernels (PNG, PNG-in-ICO, JPEG, WebP, OpenEXR, and AVIF when
    /// `libimg-codec/simd` is enabled, and DNG/camera RAW when `libimg-raw/simd` is enabled; falls
    /// back to the portable safe path otherwise).
    pub fn decode_format_with_simd(
        self,
        format: CodecFormat,
        simd_enabled: bool,
    ) -> ImgResult<DecodedImage> {
        let Self {
            src,
            budget,
            report,
            hints,
        } = self;
        let _ = (src, budget, &report, &hints, simd_enabled);
        match format {
            #[cfg(feature = "png")]
            CodecFormat::Png => {
                png_codec::decode_png_preflighted(src, budget, &report, hints.png, simd_enabled)
            }
            #[cfg(feature = "jpeg")]
            CodecFormat::Jpeg => {
                jpeg_codec::decode_jpeg_preflighted(src, budget, &report, hints.jpeg, simd_enabled)
            }
            #[cfg(feature = "qoi")]
            CodecFormat::Qoi => qoi::decode_qoi_preflighted(src, budget),
            #[cfg(feature = "pnm")]
            CodecFormat::Pnm => pnm::decode_pnm_preflighted(src, budget),
            #[cfg(feature = "tiff")]
            CodecFormat::Tiff => tiff_codec::decode_tiff_preflighted(src, budget, &report),
            #[cfg(feature = "webp")]
            CodecFormat::Webp => {
                webp_codec::decode_webp_preflighted(src, budget, &report, simd_enabled)
            }
            #[cfg(feature = "exr")]
            CodecFormat::Exr => {
                exr_codec::decode_exr_preflighted(src, budget, &report, simd_enabled)
            }
            #[cfg(feature = "gif")]
            CodecFormat::Gif => gif_codec::decode_gif_preflighted(src, budget, &report),
            #[cfg(feature = "dng")]
            CodecFormat::Dng => {
                dng_codec::decode_dng_preflighted(src, budget, &report, simd_enabled)
            }
            #[cfg(feature = "bmp")]
            CodecFormat::Bmp => bmp_codec::decode_bmp_preflighted(src, budget, &report),
            #[cfg(feature = "tga")]
            CodecFormat::Tga => tga_codec::decode_tga_preflighted(src, budget, &report),
            #[cfg(feature = "hdr")]
            CodecFormat::Hdr => hdr_codec::decode_hdr_preflighted(src, budget, &report),
            #[cfg(feature = "ico")]
            CodecFormat::Ico => {
                ico_codec::decode_ico_preflighted(src, budget, &report, simd_enabled)
            }
            #[cfg(feature = "avif")]
            CodecFormat::Avif => {
                avif_codec::decode_avif_preflighted(src, budget, &report, simd_enabled)
            }
            #[cfg(feature = "farbfeld")]
            CodecFormat::Farbfeld => farbfeld::decode_farbfeld_preflighted(src, budget, &report),
            #[cfg(feature = "dds")]
            CodecFormat::Dds => dds::decode_dds_preflighted(src, budget, &report),
            #[cfg(feature = "psd")]
            CodecFormat::Psd => psd::decode_psd_preflighted(src, budget, &report),
            #[cfg(feature = "raw")]
            CodecFormat::Raw => {
                if hints.tiff_is_camera_raw
                    || libimg_raw::has_non_tiff_camera_raw_magic(src)
                    || (report.container != ContainerKind::Tiff
                        && libimg_raw::looks_like_camera_raw(src))
                {
                    raw_codec::decode_camera_raw_preflighted(src, budget, &report, simd_enabled)
                } else {
                    Err(ImgError::unsupported(
                        "headerless RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer (expected CR2/NEF/ARW/ORF/RW2/RAF container)",
                        None,
                    ))
                }
            }
            #[cfg(not(feature = "raw"))]
            CodecFormat::Raw => Err(ImgError::unsupported(
                "RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer",
                None,
            )),
            #[cfg(not(all(
                feature = "png",
                feature = "jpeg",
                feature = "qoi",
                feature = "pnm",
                feature = "tiff",
                feature = "webp",
                feature = "exr",
                feature = "gif",
                feature = "dng",
                feature = "bmp",
                feature = "tga",
                feature = "hdr",
                feature = "ico",
                feature = "avif",
                feature = "farbfeld",
                feature = "dds",
                feature = "psd",
            )))]
            other => Err(ImgError::unsupported(
                format!("codec feature `{}` is not enabled", other.id()),
                None,
            )),
        }
    }
}

/// Decode bytes by probing container magic and enforcing `budget` before allocation.
pub fn decode_auto(src: &[u8], budget: &ResourceBudget) -> ImgResult<(CodecFormat, DecodedImage)> {
    let checked = PreflightedBytes::check(src, budget)?;
    let container = checked.report.container;
    let fmt = match container {
        #[cfg(feature = "png")]
        ContainerKind::Png => Some(CodecFormat::Png),
        #[cfg(feature = "jpeg")]
        ContainerKind::Jpeg => Some(CodecFormat::Jpeg),
        #[cfg(feature = "qoi")]
        ContainerKind::Qoi => Some(CodecFormat::Qoi),
        #[cfg(feature = "pnm")]
        ContainerKind::Pnm => Some(CodecFormat::Pnm),
        #[cfg(any(feature = "tiff", feature = "dng", feature = "raw"))]
        ContainerKind::Tiff => {
            // Check vendor RAW before `looks_like_dng`: `looks_like_camera_raw` already yields
            // `false` when `DNGVersion` (50706) is present, whereas `looks_like_dng` also matches
            // generic `PhotometricInterpretation == 32803` (CFA) TIFFs without `DNGVersion`.
            #[cfg(feature = "raw")]
            if checked.hints.tiff_is_camera_raw {
                return Ok((CodecFormat::Raw, checked.decode_format(CodecFormat::Raw)?));
            }
            #[cfg(feature = "dng")]
            if libimg_raw::looks_like_dng(src) {
                return Ok((CodecFormat::Dng, checked.decode_format(CodecFormat::Dng)?));
            }
            #[cfg(feature = "tiff")]
            {
                Some(CodecFormat::Tiff)
            }
            #[cfg(not(feature = "tiff"))]
            return Err(ImgError::unsupported(
                "TIFF input is not a supported DNG/camera RAW container and the `tiff` codec feature is disabled",
                Some(0),
            ));
        }
        #[cfg(feature = "webp")]
        ContainerKind::Webp => Some(CodecFormat::Webp),
        #[cfg(feature = "exr")]
        ContainerKind::OpenExr => Some(CodecFormat::Exr),
        #[cfg(feature = "gif")]
        ContainerKind::Gif => Some(CodecFormat::Gif),
        #[cfg(feature = "bmp")]
        ContainerKind::Bmp => Some(CodecFormat::Bmp),
        #[cfg(feature = "tga")]
        ContainerKind::Tga => Some(CodecFormat::Tga),
        #[cfg(feature = "hdr")]
        ContainerKind::Hdr => Some(CodecFormat::Hdr),
        #[cfg(feature = "ico")]
        ContainerKind::Ico => Some(CodecFormat::Ico),
        #[cfg(feature = "avif")]
        ContainerKind::Isobmff if is_avif_brand(src) => Some(CodecFormat::Avif),
        #[cfg(feature = "farbfeld")]
        ContainerKind::Farbfeld => Some(CodecFormat::Farbfeld),
        #[cfg(feature = "dds")]
        ContainerKind::Dds => Some(CodecFormat::Dds),
        #[cfg(feature = "psd")]
        ContainerKind::Psd => Some(CodecFormat::Psd),
        #[cfg(feature = "raw")]
        ContainerKind::Raw => Some(CodecFormat::Raw),
        _ => None,
    };
    match fmt {
        Some(fmt) => Ok((fmt, checked.decode_format(fmt)?)),
        None => Err(ImgError::unsupported(
            format!("no built-in enabled decoder for detected container {container:?}"),
            Some(0),
        )),
    }
}

/// Decode `src` explicitly using the requested built-in [`CodecFormat`] under `budget`.
pub fn decode_format(
    src: &[u8],
    format: CodecFormat,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let _ = (src, budget);
    match format {
        #[cfg(feature = "png")]
        CodecFormat::Png => decode_png(src, budget),
        #[cfg(feature = "jpeg")]
        CodecFormat::Jpeg => decode_jpeg(src, budget),
        #[cfg(feature = "qoi")]
        CodecFormat::Qoi => decode_qoi(src, budget),
        #[cfg(feature = "pnm")]
        CodecFormat::Pnm => decode_pnm(src, budget),
        #[cfg(feature = "tiff")]
        CodecFormat::Tiff => decode_tiff(src, budget),
        #[cfg(feature = "webp")]
        CodecFormat::Webp => decode_webp(src, budget),
        #[cfg(feature = "exr")]
        CodecFormat::Exr => decode_exr(src, budget),
        #[cfg(feature = "gif")]
        CodecFormat::Gif => decode_gif(src, budget),
        #[cfg(feature = "dng")]
        CodecFormat::Dng => decode_dng(src, budget),
        #[cfg(feature = "bmp")]
        CodecFormat::Bmp => decode_bmp(src, budget),
        #[cfg(feature = "tga")]
        CodecFormat::Tga => decode_tga(src, budget),
        #[cfg(feature = "hdr")]
        CodecFormat::Hdr => decode_hdr(src, budget),
        #[cfg(feature = "ico")]
        CodecFormat::Ico => decode_ico(src, budget),
        #[cfg(feature = "avif")]
        CodecFormat::Avif => decode_avif(src, budget),
        #[cfg(feature = "farbfeld")]
        CodecFormat::Farbfeld => decode_farbfeld(src, budget),
        #[cfg(feature = "dds")]
        CodecFormat::Dds => decode_dds(src, budget),
        #[cfg(feature = "psd")]
        CodecFormat::Psd => decode_psd(src, budget),
        #[cfg(feature = "raw")]
        CodecFormat::Raw => {
            if libimg_raw::has_non_tiff_camera_raw_magic(src)
                || libimg_raw::looks_like_camera_raw(src)
            {
                decode_camera_raw(src, budget)
            } else {
                Err(ImgError::unsupported(
                    "headerless RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer (expected CR2/NEF/ARW/ORF/RW2/RAF container)",
                    None,
                ))
            }
        }
        #[cfg(not(feature = "raw"))]
        CodecFormat::Raw => Err(ImgError::unsupported(
            "RAW Bayer decode requires explicit RawUnpackParams via unpack_raw_bayer",
            None,
        )),
        #[cfg(not(all(
            feature = "png",
            feature = "jpeg",
            feature = "qoi",
            feature = "pnm",
            feature = "tiff",
            feature = "webp",
            feature = "exr",
            feature = "gif",
            feature = "dng",
            feature = "bmp",
            feature = "tga",
            feature = "hdr",
            feature = "ico",
            feature = "avif",
            feature = "farbfeld",
            feature = "dds",
            feature = "psd",
        )))]
        other => Err(ImgError::unsupported(
            format!("codec feature `{}` is not enabled", other.id()),
            None,
        )),
    }
}

/// Encode `image` into the requested built-in [`CodecFormat`].
pub fn encode_format(image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>> {
    let _ = image;
    match format {
        #[cfg(feature = "png")]
        CodecFormat::Png => encode_png(&image.spec, &image.data),
        #[cfg(feature = "qoi")]
        CodecFormat::Qoi => encode_qoi(&image.spec, &image.data),
        #[cfg(feature = "pnm")]
        CodecFormat::Pnm => encode_pnm(&image.spec, &image.data),
        #[cfg(feature = "tiff")]
        CodecFormat::Tiff => encode_tiff(&image.spec, &image.data),
        #[cfg(feature = "webp")]
        CodecFormat::Webp => encode_webp(&image.spec, &image.data),
        #[cfg(feature = "exr")]
        CodecFormat::Exr => encode_exr(&image.spec, &image.data),
        #[cfg(feature = "gif")]
        CodecFormat::Gif => encode_gif(&image.spec, &image.data),
        #[cfg(feature = "dng")]
        CodecFormat::Dng => encode_dng(&image.spec, &image.data),
        #[cfg(feature = "bmp")]
        CodecFormat::Bmp => encode_bmp(&image.spec, &image.data),
        #[cfg(feature = "tga")]
        CodecFormat::Tga => encode_tga(&image.spec, &image.data),
        #[cfg(feature = "hdr")]
        CodecFormat::Hdr => encode_hdr(&image.spec, &image.data),
        #[cfg(feature = "ico")]
        CodecFormat::Ico => encode_ico(&image.spec, &image.data),
        #[cfg(feature = "avif")]
        CodecFormat::Avif => {
            let mut opts = AvifEncodeOptions::default();
            if image.spec.format.sample_type == SampleType::U16 {
                opts.bit_depth = AvifBitDepth::Ten;
            }
            encode_avif_with_gain_map(&image.spec, &image.data, opts, image.gain_map.as_ref())
        }
        #[cfg(feature = "farbfeld")]
        CodecFormat::Farbfeld => encode_farbfeld(&image.spec, &image.data),
        #[cfg(feature = "dds")]
        CodecFormat::Dds => encode_dds(&image.spec, &image.data),
        #[cfg(feature = "jpeg_encode")]
        CodecFormat::Jpeg => encode_jpeg_with_budget(
            &image.spec,
            &image.data,
            JpegEncodeOptions::default(),
            image
                .gain_map
                .as_ref()
                .filter(|gm| gm.image_format == GainMapImageFormat::Jpeg),
            &ResourceBudget::default(),
        ),
        #[cfg(not(feature = "jpeg_encode"))]
        CodecFormat::Jpeg => Err(ImgError::unsupported(
            "JPEG encoding is not enabled in built-in clean-room codecs",
            None,
        )),
        CodecFormat::Psd => Err(ImgError::unsupported(
            "PSD/PSB encoding is not supported in built-in clean-room codecs",
            None,
        )),
        CodecFormat::Raw => Err(ImgError::unsupported(
            "use pack_raw_bayer(spec, data, pack) with explicit RawPackFormat",
            None,
        )),
        #[allow(unreachable_patterns)]
        other => Err(ImgError::unsupported(
            format!("codec feature `{}` is not enabled", other.id()),
            None,
        )),
    }
}
