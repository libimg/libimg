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
#[cfg(feature = "jxl")]
pub mod jxl_codec;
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
pub mod registry;
pub mod sequence;
pub mod sink;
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
#[cfg(feature = "jxl")]
pub use jxl_codec::{
    JXL_CODESTREAM_MAGIC, JXL_CONTAINER_MAGIC, decode_jxl, encode_jxl, encode_jxl_with_budget,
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
pub use registry::{
    CodecCapabilities, CodecDescriptor, EncodePixelPolicy, FORMAT_DESCRIPTORS,
    direct_container_candidates, resolve_container_format, sequence_format_for_container,
    sequential_stream_format_for,
};
pub use sequence::{
    FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount, decode_frames,
    decode_frames_source, encode_frames, encode_frames_with_budget,
};
pub use sink::{ImageBufferSink, RowSink, StreamSinkAdapter, TileRect, TileSink, decode_rows_into};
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
    #[cfg(feature = "jxl")]
    Jxl,
}

impl CodecFormat {
    /// Return the static [`CodecDescriptor`] for this built-in format (O(1), zero-allocation).
    #[inline]
    pub const fn as_descriptor(self) -> &'static CodecDescriptor {
        registry::descriptor_for(self)
    }

    /// Return the static slice of all built-in [`CodecFormat`] variants in
    /// [`FORMAT_DESCRIPTORS`] order (without retaining full descriptor metadata
    /// strings in size-constrained builds).
    #[inline]
    pub const fn all() -> &'static [Self] {
        &registry::FORMAT_LIST
    }

    /// Return the static slice of all built-in [`CodecDescriptor`] entries
    /// (identical to [`FORMAT_DESCRIPTORS`]).
    #[inline]
    pub const fn all_descriptors() -> &'static [CodecDescriptor] {
        registry::all_descriptors()
    }

    /// Canonical codec registry identifier.
    #[inline]
    pub const fn id(self) -> &'static str {
        registry::FORMAT_IDS[self as usize]
    }

    /// Map a registry codec ID string to [`CodecFormat`].
    #[inline]
    pub fn from_id(id: &str) -> Option<Self> {
        registry::format_from_id(id)
    }

    /// Map a filename extension (case-insensitive, with or without a single leading `.`)
    /// to [`CodecFormat`].
    ///
    /// Headerless Bayer RAW (`.raw`) is intentionally excluded because it requires explicit
    /// `RawUnpackParams` / `RawPackFormat`; use [`Self::from_id`] for registry IDs.
    #[inline]
    pub fn from_extension(ext: &str) -> Option<Self> {
        registry::format_from_extension(ext)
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
    for desc in FORMAT_DESCRIPTORS {
        if desc.enabled {
            registry.register_or_replace(desc.to_codec_info()?)?;
        }
    }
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
    pub(crate) src: &'a [u8],
    pub(crate) budget: &'a ResourceBudget,
    pub(crate) report: PreflightReport,
    pub(crate) hints: preflight::PreflightHints,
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

    /// Resolve the first enabled built-in [`CodecFormat`] matching this preflighted
    /// container, reusing preflight hints without re-scanning TIFF headers.
    #[inline]
    pub fn resolve_format(&self) -> Option<CodecFormat> {
        registry::resolve_preflighted_format(self)
    }

    /// Decode the already-preflighted bytes using `format` without re-running
    /// [`check_container_preflight`].
    #[inline]
    pub fn decode_format(self, format: CodecFormat) -> ImgResult<DecodedImage> {
        self.decode_format_with_simd(format, false)
    }

    /// Same as [`Self::decode_format`], forwarding `simd_enabled` to codecs that support opt-in
    /// isolated `libimg-simd` kernels (PNG, PNG-in-ICO, JPEG, WebP, OpenEXR, and AVIF when
    /// `libimg-codec/simd` is enabled, and DNG/camera RAW when `libimg-raw/simd` is enabled; falls
    /// back to the portable safe path otherwise).
    #[inline]
    pub fn decode_format_with_simd(
        self,
        format: CodecFormat,
        simd_enabled: bool,
    ) -> ImgResult<DecodedImage> {
        registry::dispatch_decode_preflighted(
            format,
            self.src,
            self.budget,
            &self.report,
            self.hints,
            simd_enabled,
        )
    }
}

/// Decode bytes by probing container magic and enforcing `budget` before allocation.
pub fn decode_auto(src: &[u8], budget: &ResourceBudget) -> ImgResult<(CodecFormat, DecodedImage)> {
    let checked = PreflightedBytes::check(src, budget)?;
    let container = checked.report.container;
    if let Some(fmt) = checked.resolve_format() {
        return Ok((fmt, checked.decode_format(fmt)?));
    }
    #[cfg(all(any(feature = "dng", feature = "raw"), not(feature = "tiff")))]
    if container == ContainerKind::Tiff {
        return Err(ImgError::unsupported(
            "TIFF input is not a supported DNG/camera RAW container and the `tiff` codec feature is disabled",
            Some(0),
        ));
    }
    Err(ImgError::unsupported(
        format!("no built-in enabled decoder for detected container {container:?}"),
        Some(0),
    ))
}

/// Decode `src` explicitly using the requested built-in [`CodecFormat`] under `budget`.
#[inline]
pub fn decode_format(
    src: &[u8],
    format: CodecFormat,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    registry::dispatch_decode(format, src, budget)
}

/// Encode `image` into the requested built-in [`CodecFormat`].
#[inline]
pub fn encode_format(image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>> {
    encode_format_with_budget(image, format, &ResourceBudget::default())
}

/// Encode `image` into the requested built-in [`CodecFormat`], forwarding `budget`
/// to budget-aware encoders (such as JPEG and AVIF).
#[inline]
pub fn encode_format_with_budget(
    image: &DecodedImage,
    format: CodecFormat,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_slice_with_budget(
        &image.spec,
        &image.data,
        image.gain_map.as_ref(),
        format,
        budget,
    )
}

/// Encode borrowed pixel bytes `(spec, data)` into `format` under `budget`
/// without cloning into a [`DecodedImage`].
#[inline]
pub fn encode_slice_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    gain_map: Option<&GainMap>,
    format: CodecFormat,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    registry::dispatch_encode(format, spec, data, gain_map, budget)
}

// Appended at the end of `lib.rs` so `wasm32` panic-location line numbers in
// `minimal` and `web_default` builds remain byte-identical (`+0 B`).
#[cfg(feature = "exr")]
pub use exr_codec::{
    DEFAULT_DWA_COMPRESSION_LEVEL, ExrDwaAcCompression, ExrDwaOptions, MAX_DWA_COMPRESSION_LEVEL,
    encode_exr_dwa_with_budget, encode_exr_with_budget,
};
#[cfg(feature = "jxl")]
pub use jxl_codec::encode_jxl_with_gain_map;
#[cfg(not(target_arch = "wasm32"))]
pub mod ultrahdr;
#[cfg(all(feature = "jpeg", not(target_arch = "wasm32")))]
pub use jpeg_codec::{
    JpegScale, JpegScaledDecodeOptions, decode_jpeg_scaled, decode_jpeg_scaled_with_simd,
};
#[cfg(feature = "tiff")]
pub use tiff_codec::{
    TiffCmykOptions, TiffInkSet, encode_tiff_cmyk_with_budget, encode_tiff_with_budget,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ultrahdr::{
    ComputedGainMap, DEFAULT_GAIN_MAP_OFFSET, GainMapChannelParams, GainMapComputeOptions,
    GainMapParams, HdrReconstructOptions, MAX_GAIN_MAP_GAMMA, MAX_GAIN_MAP_HEADROOM_LOG2,
    MAX_GAIN_MAP_LOG2_ABS, MAX_GAIN_MAP_OFFSET, MAX_GAIN_MAP_SCALE_FACTOR, MAX_HDRGM_XMP_BYTES,
    MIN_GAIN_MAP_GAMMA, UltraHdrMetadataMode, apply_gain_map_rgba_f32, compute_gain_map,
    decode_gain_map_image, encode_hdrgm_xmp, encode_iso_21496_1, parse_hdrgm_xmp, reconstruct_hdr,
    reconstruct_hdr_with_options, resolve_gain_map_params,
};
#[cfg(all(feature = "jxl", not(target_arch = "wasm32")))]
pub use ultrahdr::{
    JxlJhgmBox, encode_gain_map_jxl, encode_jxl_jhgm_box, encode_ultrahdr_jxl, parse_jxl_jhgm_box,
};
#[cfg(all(feature = "avif", not(target_arch = "wasm32")))]
pub use ultrahdr::{UltraHdrAvifOptions, encode_gain_map_avif, encode_ultrahdr_avif};
#[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
pub use ultrahdr::{UltraHdrJpegOptions, encode_gain_map_jpeg, encode_ultrahdr_jpeg};
#[cfg(not(target_arch = "wasm32"))]
pub mod metadata;
#[cfg(not(target_arch = "wasm32"))]
pub use metadata::{
    ExifScrubReport, apply_metadata_policy, encode_format_with_policy,
    encode_format_with_policy_and_xmp, encode_slice_with_policy, scrub_exif,
    scrub_exif_with_report, scrub_gain_map,
};
#[cfg(not(target_arch = "wasm32"))]
pub mod probe_meta;
#[cfg(all(feature = "avif", not(target_arch = "wasm32")))]
pub use avif_codec::{
    AvifBandExecutor, AvifBandSlot, AvifBandTask, AvifEncodeExec, AvifTileGrid,
    encode_avif_with_bands, encode_avif_with_simd,
};
#[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
pub use jpeg_codec::{
    JpegBandExecutor, JpegBandSlot, JpegBandTask, JpegProgressiveOptions, encode_jpeg_progressive,
    encode_jpeg_progressive_with_budget, encode_jpeg_progressive_with_simd, encode_jpeg_with_bands,
    encode_jpeg_with_simd,
};
#[cfg(all(feature = "jxl", not(target_arch = "wasm32")))]
pub use jxl_codec::{JxlBandExecutor, JxlBandTask, decode_jxl_with_bands, decode_jxl_with_simd};
#[cfg(all(feature = "png", not(target_arch = "wasm32")))]
pub use png_codec::encode_png_with_simd;
#[cfg(not(target_arch = "wasm32"))]
pub use probe_meta::{
    ContainerMetadata, ExifGps, ExifSummary, MetadataProbeOptions, XmpSummary, parse_exif_summary,
    parse_xmp_summary, probe_container_metadata, probe_container_metadata_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use sequence::{
    SequenceBandExecutor, SequenceBandSlot, SequenceBandTask, decode_frames_with_bands,
    encode_frames_with_bands, encode_frames_with_simd,
};
#[cfg(all(feature = "webp", not(target_arch = "wasm32")))]
pub use webp_codec::{
    WebpBandExecutor, WebpBandTask, WebpLossyOptions, WebpTokenPartitions, decode_webp_with_bands,
    encode_webp_frames_delta, encode_webp_lossy, encode_webp_lossy_with_budget,
    encode_webp_lossy_with_partitions, encode_webp_lossy_with_simd,
};
